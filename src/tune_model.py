"""Final model: çapraz doğrulama, dengesizlik karşılaştırması,
hiperparametre araması ve karar eşiği seçimi.

Bütün kararlar geliştirme kümesinde (eğitim + doğrulama = 8.000 kayıt)
5 katlı stratified çapraz doğrulamayla verilir. Test kümesi yalnızca en
sonda, seçilen model ve eşikle bir kez değerlendirilir.

Çalıştırma: python src/tune_model.py
"""

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    precision_recall_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from xgboost import XGBClassifier

from features import ENGINEERED_FEATURES
from prepare_data import FEATURES, TARGET
from train_models import (
    MODELS,
    REPORTS,
    ROOT,
    SEED,
    build_pipeline,
    evaluate,
    save_json,
)


CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}
SEARCH_ITERATIONS = 20
# Uyari bandinin alt siniri. cv_threshold_analysis.csv'de 0.3, recall'u
# 0.823'ten 0.838'e cikarir; bu bant "Warning" olarak raporlanir.
WARNING_THRESHOLD = 0.3


def with_smote(pipeline):
    """SMOTE'u ön işlemeden sonra, modelden önce ekler.

    imblearn Pipeline'ı SMOTE'u yalnızca fit sırasında ve her katın
    kendi eğitim parçasında uygular; doğrulama parçasına dokunmaz.
    """
    steps = list(pipeline.steps)
    steps.insert(-1, ("smote", SMOTE(random_state=SEED)))
    return ImbPipeline(steps)


def imbalance_candidates(scale_pos_weight):
    rf = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2,
        random_state=SEED, n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", random_state=SEED, n_jobs=-1,
    )
    return {
        "random_forest | yok": build_pipeline(clone(rf)),
        "random_forest | class_weight": build_pipeline(
            clone(rf).set_params(class_weight="balanced")
        ),
        "random_forest | SMOTE": with_smote(build_pipeline(clone(rf))),
        "xgboost | yok": build_pipeline(clone(xgb)),
        "xgboost | scale_pos_weight": build_pipeline(
            clone(xgb).set_params(scale_pos_weight=scale_pos_weight)
        ),
        "xgboost | SMOTE": with_smote(build_pipeline(clone(xgb))),
    }


def summarize_cv(name, scores):
    row = {"configuration": name}
    for metric in SCORING:
        values = scores[f"test_{metric}"]
        row[f"{metric}_mean"] = float(np.mean(values))
        row[f"{metric}_std"] = float(np.std(values))
    return row


def main():
    df = pd.read_csv(ROOT / "data" / "raw" / "ai4i2020.csv")
    split = json.loads(
        (REPORTS / "split_indices.json").read_text(encoding="utf-8")
    )
    dev_index = split["train"] + split["validation"]
    X_dev, y_dev = df.loc[dev_index, FEATURES], df.loc[dev_index, TARGET]
    X_test, y_test = (
        df.loc[split["test"], FEATURES],
        df.loc[split["test"], TARGET],
    )
    scale_pos_weight = float((y_dev == 0).sum() / (y_dev == 1).sum())

    # 1) Dengesizlik yöntemleri, varsayılan parametrelerle, 5 katlı CV.
    rows = []
    for name, pipeline in imbalance_candidates(scale_pos_weight).items():
        print(f"CV: {name}", flush=True)
        scores = cross_validate(pipeline, X_dev, y_dev, cv=CV,
                                scoring=SCORING, n_jobs=1)
        rows.append(summarize_cv(name, scores))
    imbalance = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    imbalance.to_csv(REPORTS / "cv_imbalance_comparison.csv",
                     index=False, encoding="utf-8-sig")

    # 2) Her algoritmanın en iyi dengesizlik ayarı üzerinde
    #    kontrollü rastgele hiperparametre araması.
    searches = {
        "random_forest": (
            build_pipeline(RandomForestClassifier(
                class_weight="balanced", random_state=SEED, n_jobs=-1,
            )),
            {
                "model__n_estimators": randint(150, 500),
                "model__max_depth": [None, 8, 12, 16, 24],
                "model__min_samples_leaf": randint(1, 6),
                "model__max_features": ["sqrt", 0.5, 0.8],
                "model__class_weight": [None, "balanced",
                                        "balanced_subsample"],
            },
        ),
        "xgboost": (
            build_pipeline(XGBClassifier(
                eval_metric="logloss", random_state=SEED, n_jobs=-1,
            )),
            {
                "model__n_estimators": randint(150, 600),
                "model__max_depth": randint(3, 8),
                "model__learning_rate": uniform(0.02, 0.18),
                "model__subsample": uniform(0.7, 0.3),
                "model__colsample_bytree": uniform(0.6, 0.4),
                "model__min_child_weight": randint(1, 6),
                "model__scale_pos_weight": [1.0, 5.0, scale_pos_weight],
            },
        ),
    }
    search_rows = []
    best = {}
    for name, (pipeline, space) in searches.items():
        print(f"Hiperparametre aramasi: {name}", flush=True)
        search = RandomizedSearchCV(
            pipeline, space, n_iter=SEARCH_ITERATIONS, scoring=SCORING,
            refit="f1", cv=CV, random_state=SEED, n_jobs=1,
        )
        search.fit(X_dev, y_dev)
        i = search.best_index_
        results = search.cv_results_
        search_rows.append({
            "algorithm": name,
            "best_params": json.dumps(
                {k.replace("model__", ""): v
                 for k, v in search.best_params_.items()},
                default=float,
            ),
            **{
                f"{m}_mean": float(results[f"mean_test_{m}"][i])
                for m in SCORING
            },
            **{
                f"{m}_std": float(results[f"std_test_{m}"][i])
                for m in SCORING
            },
        })
        best[name] = search
    search_table = pd.DataFrame(search_rows).sort_values(
        "f1_mean", ascending=False)
    search_table.to_csv(REPORTS / "cv_hyperparameter_search.csv",
                        index=False, encoding="utf-8-sig")

    best_name = str(search_table.iloc[0]["algorithm"])
    best_pipeline = best[best_name].best_estimator_

    # 3) Karar eşiği: katlar dışı (out-of-fold) olasılıklarla seçilir.
    print("Esik secimi (out-of-fold)", flush=True)
    oof = cross_val_predict(clone(best_pipeline), X_dev, y_dev, cv=CV,
                            method="predict_proba", n_jobs=1)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_dev, oof)
    f1_values = (2 * precision[:-1] * recall[:-1]
                 / np.clip(precision[:-1] + recall[:-1], 1e-12, None))
    threshold = float(thresholds[int(np.argmax(f1_values))])
    threshold = round(threshold, 3)

    threshold_rows = []
    for t in sorted({0.3, 0.4, 0.5, 0.6, threshold}):
        pred = (oof >= t).astype(int)
        tp = int(((pred == 1) & (y_dev == 1)).sum())
        fp = int(((pred == 1) & (y_dev == 0)).sum())
        fn = int(((pred == 0) & (y_dev == 1)).sum())
        threshold_rows.append({
            "threshold": t,
            "selected": t == threshold,
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "f1": float(f1_score(y_dev, pred)),
            "false_positive": fp,
            "false_negative": fn,
        })
    pd.DataFrame(threshold_rows).to_csv(
        REPORTS / "cv_threshold_analysis.csv",
        index=False, encoding="utf-8-sig")

    plt.figure(figsize=(6, 4.5))
    plt.plot(recall, precision, label=best_name)
    chosen = next(r for r in threshold_rows if r["selected"])
    plt.scatter([chosen["recall"]], [chosen["precision"]], color="red",
                zorder=3, label=f"Secilen esik = {threshold}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall egrisi (5 katli CV, out-of-fold)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / "figures" / "precision_recall_curve.png", dpi=160)
    plt.close()

    # 4) Final model zaten bütün geliştirme kümesinde yeniden eğitildi
    #    (RandomizedSearchCV refit). Test bir kez, seçilen eşikle.
    test_metrics, predictions, probabilities = evaluate(
        best_pipeline, X_test, y_test, threshold=threshold)

    version = datetime.now(timezone.utc).strftime("v%Y%m%dT%H%M%S%fZ")
    artifact_name = f"model_{version}.joblib"
    joblib.dump(best_pipeline, MODELS / artifact_name)

    csv_path = ROOT / "data" / "raw" / "ai4i2020.csv"
    metadata = {
        "model_name": f"{best_name}__engineered__tuned",
        "model_version": version,
        "artifact": artifact_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "decision_threshold": threshold,
        "warning_threshold": WARNING_THRESHOLD,
        "warning_threshold_rule": (
            "Out-of-fold analysis (reports/cv_threshold_analysis.csv): "
            "probabilities in [warning_threshold, decision_threshold) "
            "are reported as Warning to reduce missed failures"
        ),
        "selection_rule": (
            "5-fold stratified CV on development set (train+validation): "
            "highest mean F1 after randomized search; threshold maximizes "
            "out-of-fold F1"
        ),
        "features": FEATURES,
        "feature_set": "engineered",
        "engineered_features": ENGINEERED_FEATURES,
        "target": TARGET,
        "split_sizes": {"development": len(X_dev), "test": len(X_test)},
        "data_sha256": sha256(csv_path.read_bytes()).hexdigest(),
        "estimator_parameters": (
            best_pipeline.named_steps["model"].get_params()
        ),
        "cv_f1_mean": float(search_table.iloc[0]["f1_mean"]),
        "cv_f1_std": float(search_table.iloc[0]["f1_std"]),
        "test_metrics": test_metrics,
    }
    save_json(MODELS / "metadata.json", metadata)
    save_json(REPORTS / "test_metrics.json", test_metrics)

    test_output = X_test.copy()
    test_output.insert(0, "source_row_index", X_test.index)
    test_output["actual"] = y_test.to_numpy()
    test_output["prediction"] = predictions
    test_output["probability"] = probabilities
    test_output["error_type"] = [
        "FN" if a == 1 and p == 0 else "FP" if a == 0 and p == 1
        else "correct"
        for a, p in zip(y_test, predictions)
    ]
    test_output.to_csv(REPORTS / "test_predictions.csv", index=False,
                       encoding="utf-8-sig")

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=[0, 1],
        display_labels=["Normal", "Failure"], cmap="Blues",
        colorbar=False,
    )
    plt.title(f"Test Confusion Matrix - {best_name} (esik {threshold})")
    plt.tight_layout()
    plt.savefig(REPORTS / "test_confusion_matrix.png", dpi=160)
    plt.close()

    pd.set_option("display.width", 200)
    print("\nDENGESIZLIK KARSILASTIRMASI (CV F1):")
    print(imbalance[["configuration", "f1_mean", "f1_std",
                     "recall_mean", "precision_mean"]].to_string(index=False))
    print("\nHIPERPARAMETRE ARAMASI:")
    print(search_table[["algorithm", "f1_mean", "f1_std",
                        "best_params"]].to_string(index=False))
    print("\nESIK ANALIZI (out-of-fold):")
    print(pd.DataFrame(threshold_rows).to_string(index=False))
    print(f"\nSecilen: {best_name}, esik {threshold}")
    print("\nTEST SONUCLARI:")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
