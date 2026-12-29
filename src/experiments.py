"""Bilimsel geçerlilik için ek deneyler.

1. Ablation: türetilmiş özelliklerin tek tek ve birlikte katkısı.
2. Kural tabanlı karşılaştırma: veri setinin arıza üretim kuralları
   (HDF, PWF, OSF) ile yazılmış, öğrenme içermeyen bir sınıflandırıcı.
3. Dağılım kayması: bir ürün tipini eğitimden tamamen çıkarıp o tipte test.
4. İstatistiksel testler: tekrarlı CV ile eşleştirilmiş karşılaştırmalar,
   test kümesinde McNemar testi ve bootstrap güven aralıkları.

Bütün model seçimleri tune_model.py'de verilmiştir; burada yalnızca
final modelin hiperparametreleri yeniden kullanılır, test kümesine göre
yeni bir seçim yapılmaz.

Çalıştırma: python src/experiments.py [ablation|rules|shift|stats|all]
"""

import json
import sys
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from statsmodels.stats.contingency_tables import mcnemar
from xgboost import XGBClassifier

import train_models
from features import ENGINEERED_FEATURES, add_engineered_features
from prepare_data import FEATURES, TARGET
from train_models import MODELS, REPORTS, ROOT, SEED, build_pipeline
from tune_model import CV

OUT = REPORTS / "experiments"
BASE = FEATURES[1:]


def load():
    df = pd.read_csv(ROOT / "data" / "raw" / "ai4i2020.csv")
    split = json.loads((REPORTS / "split_indices.json").read_text("utf-8"))
    dev = split["train"] + split["validation"]
    return df, dev, split["test"]


def final_params():
    metadata = json.loads((MODELS / "metadata.json").read_text("utf-8"))
    model = joblib.load(MODELS / metadata["artifact"])
    return metadata, model, model.named_steps["model"].get_params()


def scores(y, pred):
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "false_positive": int(((pred == 1) & (y == 0)).sum()),
        "false_negative": int(((pred == 0) & (y == 1)).sum()),
    }


# ---------------------------------------------------------------- 1
def pipeline_with(columns, params):
    """Final RF ayarlarıyla, verilen sayısal sütunları kullanan pipeline.

    Türetme adımı her zaman çalışır; kullanılmayan türetilmiş sütunlar
    ColumnTransformer tarafından seçilmez.
    """
    train_models.FEATURE_SETS["custom"] = columns
    pipeline = build_pipeline(RandomForestClassifier(**params), "custom")
    return Pipeline([("feature_engineering",
                      FunctionTransformer(add_engineered_features))]
                    + pipeline.steps)


def ablation(df, dev, params):
    X, y = df.loc[dev, FEATURES], df.loc[dev, TARGET]
    configs = {"ham (6 girdi)": []}
    for f in ENGINEERED_FEATURES:
        configs[f"ham + {f}"] = [f]
    for pair in combinations(ENGINEERED_FEATURES, 2):
        configs["ham + " + " + ".join(pair)] = list(pair)
    configs["ham + üçü (final)"] = ENGINEERED_FEATURES
    rows = []
    for name, extra in configs.items():
        print("ablation:", name, flush=True)
        result = cross_validate(pipeline_with(BASE + extra, params), X, y,
                                cv=CV, scoring=["f1", "recall", "precision"])
        rows.append({
            "configuration": name,
            "f1_mean": result["test_f1"].mean(),
            "f1_std": result["test_f1"].std(),
            "recall_mean": result["test_recall"].mean(),
            "precision_mean": result["test_precision"].mean(),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ablation.csv", index=False, encoding="utf-8-sig")
    return table


# ---------------------------------------------------------------- 2
def rule_predictions(frame):
    """AI4I arıza üretim kuralları (veri setindeki HDF/PWF/OSF
    etiketleriyle 10.000 kayıtta birebir örtüştüğü doğrulanmıştır)."""
    f = add_engineered_features(frame)
    hdf = (f["Temperature difference [K]"] < 8.6) & (
        f["Rotational speed [rpm]"] < 1380)
    pwf = (f["Power [W]"] < 3500) | (f["Power [W]"] > 9000)
    limit = f["Type"].map({"L": 11000, "M": 12000, "H": 13000})
    osf = f["Strain [min Nm]"] > limit
    return (hdf | pwf | osf).astype(int).to_numpy()


def rules(df, dev, test, metadata, model):
    labels = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    f = add_engineered_features(df[FEATURES])
    agreement = {
        "HDF": float((((f["Temperature difference [K]"] < 8.6)
                       & (f["Rotational speed [rpm]"] < 1380))
                      == df["HDF"].astype(bool)).mean()),
        "PWF": float((((f["Power [W]"] < 3500) | (f["Power [W]"] > 9000))
                      == df["PWF"].astype(bool)).mean()),
        "OSF": float(((f["Strain [min Nm]"] > f["Type"].map(
            {"L": 11000, "M": 12000, "H": 13000}))
            == df["OSF"].astype(bool)).mean()),
    }

    rows = []
    for split_name, index in [("geliştirme", dev), ("test", test)]:
        X, y = df.loc[index, FEATURES], df.loc[index, TARGET].to_numpy()
        rows.append({"split": split_name, "method": "kural tabanlı",
                     **scores(y, rule_predictions(X))})
        proba = model.predict_proba(X)[:, 1]
        if split_name == "test":
            rows.append({"split": split_name, "method": "final RF",
                         **scores(y, (proba >= metadata["decision_threshold"])
                                  .astype(int))})

    # Kuralların açıklayamadığı arızalar (TWF, RNF, etiketsiz).
    t = df.loc[test]
    explained = t[["HDF", "PWF", "OSF"]].sum(axis=1) > 0
    unexplained = t[(t[TARGET] == 1) & ~explained]
    proba = model.predict_proba(t[FEATURES])[:, 1]
    caught = proba >= metadata["decision_threshold"]
    breakdown = {
        "test_failures": int((t[TARGET] == 1).sum()),
        "rule_explainable_failures": int(((t[TARGET] == 1) & explained).sum()),
        "unexplained_failures": int(len(unexplained)),
        "unexplained_by_mode": {
            m: int(unexplained[m].sum()) for m in ["TWF", "RNF"]},
        "unexplained_without_mode": int(
            (unexplained[labels].sum(axis=1) == 0).sum()),
        "model_caught_explainable": int(
            (caught & (t[TARGET] == 1).to_numpy() & explained.to_numpy()).sum()),
        "model_caught_unexplained": int(
            (caught & (t[TARGET] == 1).to_numpy() & ~explained.to_numpy()).sum()),
        "rule_label_agreement_full_dataset": agreement,
    }
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "rule_baseline.csv", index=False, encoding="utf-8-sig")
    (OUT / "rule_baseline_breakdown.json").write_text(
        json.dumps(breakdown, indent=2, ensure_ascii=False), "utf-8")
    return table, breakdown


# ---------------------------------------------------------------- 3
def shift(df, dev, test, metadata, params):
    """Bir tipi eğitimden çıkar, yalnızca o tipte test et; aynı test
    kayıtlarında tüm tiplerle eğitilmiş modelle karşılaştır."""
    threshold = metadata["decision_threshold"]
    rows = []
    dev_df, test_df = df.loc[dev], df.loc[test]
    full = build_pipeline(RandomForestClassifier(**params))
    full.fit(dev_df[FEATURES], dev_df[TARGET])
    for held_out in ["L", "M", "H"]:
        train = dev_df[dev_df["Type"] != held_out]
        evaluate = test_df[test_df["Type"] == held_out]
        y = evaluate[TARGET].to_numpy()
        shifted = build_pipeline(RandomForestClassifier(**params))
        shifted.fit(train[FEATURES], train[TARGET])
        for name, model in [("tüm tiplerle eğitim", full),
                            (f"{held_out} hariç eğitim", shifted)]:
            pred = (model.predict_proba(evaluate[FEATURES])[:, 1]
                    >= threshold).astype(int)
            rows.append({"test_type": held_out, "training": name,
                         "test_rows": len(evaluate),
                         "test_failures": int(y.sum()), **scores(y, pred)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "type_shift.csv", index=False, encoding="utf-8-sig")
    return table


# ---------------------------------------------------------------- 4
def corrected_t_test(a, b, n_train, n_test):
    """Nadeau ve Bengio (2003) düzeltilmiş tekrarlı-örneklem t testi."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = np.var(d, ddof=1) * (1 / k + n_test / n_train)
    t = d.mean() / np.sqrt(var)
    p = 2 * sps.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def bootstrap_ci(y, pred, metric, n=2000):
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        values.append(metric(y[i], pred[i]))
    return [float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5))]


def statistics(df, dev, test, metadata, model, params):
    X, y = df.loc[dev, FEATURES], df.loc[dev, TARGET]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    search = pd.read_csv(REPORTS / "cv_hyperparameter_search.csv")
    xgb_params = json.loads(
        search.loc[search["algorithm"] == "xgboost", "best_params"].iloc[0])
    candidates = {
        "RF final (türetilmiş)": build_pipeline(RandomForestClassifier(**params)),
        "RF aynı ayar (ham)": build_pipeline(
            RandomForestClassifier(**params), "base"),
        "XGBoost en iyi (türetilmiş)": build_pipeline(XGBClassifier(
            eval_metric="logloss", random_state=SEED, n_jobs=-1,
            **xgb_params)),
    }
    fold_f1 = {}
    for name, pipeline in candidates.items():
        print("tekrarli CV:", name, flush=True)
        fold_f1[name] = cross_validate(pipeline, X, y, cv=cv,
                                       scoring="f1")["test_score"]
    pd.DataFrame(fold_f1).to_csv(OUT / "repeated_cv_fold_f1.csv",
                                 index=False, encoding="utf-8-sig")
    n_test = len(X) // 5
    n_train = len(X) - n_test
    reference = "RF final (türetilmiş)"
    comparisons = []
    for other in [c for c in candidates if c != reference]:
        t, p = corrected_t_test(fold_f1[reference], fold_f1[other],
                                n_train, n_test)
        w = sps.wilcoxon(fold_f1[reference], fold_f1[other])
        comparisons.append({
            "comparison": f"{reference} vs {other}",
            "mean_f1_a": float(np.mean(fold_f1[reference])),
            "mean_f1_b": float(np.mean(fold_f1[other])),
            "mean_difference": float(np.mean(fold_f1[reference])
                                     - np.mean(fold_f1[other])),
            "corrected_t": t, "corrected_t_p": p,
            "wilcoxon_p": float(w.pvalue),
            "folds_a_better": int(np.sum(np.asarray(fold_f1[reference])
                                         > np.asarray(fold_f1[other]))),
            "folds": len(fold_f1[reference]),
        })

    # Test kümesi: ara rapor modeli (eşik 0.5) ile final model, McNemar.
    Xt, yt = df.loc[test, FEATURES], df.loc[test, TARGET].to_numpy()
    interim = joblib.load(MODELS / "model_v20261113T162246923567Z.joblib")
    pred_interim = (interim.predict_proba(Xt)[:, 1] >= 0.5).astype(int)
    pred_final = (model.predict_proba(Xt)[:, 1]
                  >= metadata["decision_threshold"]).astype(int)
    a_ok, b_ok = pred_interim == yt, pred_final == yt
    table = [[int((a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())],
             [int((~a_ok & b_ok).sum()), int((~a_ok & ~b_ok).sum())]]
    mc = mcnemar(table, exact=True)
    test_result = {
        "mcnemar_table_[interim_correct][final_correct]": table,
        "mcnemar_p": float(mc.pvalue),
        "interim": {**scores(yt, pred_interim),
                    "f1_95ci": bootstrap_ci(yt, pred_interim, f1_score)},
        "final": {**scores(yt, pred_final),
                  "f1_95ci": bootstrap_ci(yt, pred_final, f1_score),
                  "recall_95ci": bootstrap_ci(yt, pred_final, recall_score),
                  "precision_95ci": bootstrap_ci(
                      yt, pred_final,
                      lambda a, b: precision_score(a, b, zero_division=0))},
    }
    result = {"repeated_cv": "5x5 stratified, development set (8000)",
              "comparisons": comparisons, "test_set": test_result}
    (OUT / "statistical_tests.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), "utf-8")
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    df, dev, test = load()
    metadata, model, params = final_params()
    pd.set_option("display.width", 200)
    if which in ("ablation", "all"):
        print(ablation(df, dev, params).to_string(index=False))
    if which in ("rules", "all"):
        table, breakdown = rules(df, dev, test, metadata, model)
        print(table.to_string(index=False))
        print(json.dumps(breakdown, indent=2, ensure_ascii=False))
    if which in ("shift", "all"):
        print(shift(df, dev, test, metadata, params).to_string(index=False))
    if which in ("stats", "all"):
        print(json.dumps(statistics(df, dev, test, metadata, model, params),
                         indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
