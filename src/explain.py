"""SHAP ile açıklanabilirlik.

Tek tahmin için (API) ve test kümesinin geneli için (rapor grafikleri)
değişken katkılarını hesaplar.

Kayıtlı pipeline iki parçaya ayrılır: dönüşüm adımları (türetilmiş
özellikler + ölçekleme/kodlama) ve ağaç tabanlı model. TreeExplainer
modelin olasılık çıktısını açıklar; böylece

    base_value + katkıların toplamı = API'nin döndürdüğü olasılık

eşitliği sağlanır ve test edilir.

Rapor grafikleri için çalıştırma: python src/explain.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap


ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "Type": "Ürün tipi",
    "Air temperature [K]": "Hava sıcaklığı",
    "Process temperature [K]": "İşlem sıcaklığı",
    "Rotational speed [rpm]": "Dönme hızı",
    "Torque [Nm]": "Tork",
    "Tool wear [min]": "Takım aşınması",
    "Power [W]": "Güç (türetilmiş)",
    "Temperature difference [K]": "Sıcaklık farkı (türetilmiş)",
    "Strain [min Nm]": "Zorlanma (türetilmiş)",
}


def _source_feature(transformed_name: str) -> str:
    """'numeric__Torque [Nm]' -> 'Torque [Nm]', 'category__Type_L' -> 'Type'."""
    block, name = transformed_name.split("__", 1)
    return "Type" if block == "category" else name


class Explainer:
    def __init__(self, pipeline):
        self.transform = pipeline[:-1]
        model = pipeline[-1]
        self.explainer = shap.TreeExplainer(
            model, model_output="raw",
        )
        names = self.transform[-1].get_feature_names_out()
        self.source_features = [_source_feature(n) for n in names]
        self.ordered_features = list(dict.fromkeys(self.source_features))

    def _class1_values(self, transformed):
        values = self.explainer.shap_values(transformed, check_additivity=False)
        values = np.asarray(values)
        # Yeni SHAP sürümleri ikili sınıflandırmada (n, özellik, sınıf) döndürür.
        if values.ndim == 3:
            values = values[:, :, 1]
        base = np.atleast_1d(self.explainer.expected_value)
        base_value = float(base[1] if base.size > 1 else base[0])
        return values, base_value

    def contributions(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """Ham girdi satırları için, kaynak değişken bazında SHAP katkıları.

        Ürün tipinin one-hot sütunlarının katkıları 'Type' altında toplanır.
        """
        transformed = self.transform.transform(frame)
        values, base_value = self._class1_values(transformed)
        per_column = pd.DataFrame(values, columns=self.source_features)
        grouped = per_column.T.groupby(level=0).sum().T
        return grouped[self.ordered_features], base_value

    def explain_one(self, frame: pd.DataFrame) -> dict:
        grouped, base_value = self.contributions(frame)
        engineered = self.transform[0].transform(frame) \
            if "feature_engineering" in self.transform.named_steps else frame
        row = grouped.iloc[0]
        items = [
            {
                "feature": feature,
                "label": LABELS.get(feature, feature),
                "value": (
                    engineered.iloc[0][feature]
                    if feature == "Type"
                    else round(float(engineered.iloc[0][feature]), 4)
                ),
                "contribution": float(row[feature]),
            }
            for feature in grouped.columns
        ]
        items.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        return {
            "method": "SHAP TreeExplainer",
            "base_value": base_value,
            "contributions": items,
        }


def main():
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from prepare_data import FEATURES

    metadata = json.loads(
        (ROOT / "models" / "metadata.json").read_text(encoding="utf-8")
    )
    pipeline = joblib.load(ROOT / "models" / metadata["artifact"])
    explainer = Explainer(pipeline)

    df = pd.read_csv(ROOT / "data" / "raw" / "ai4i2020.csv")
    split = json.loads(
        (ROOT / "reports" / "split_indices.json").read_text(encoding="utf-8")
    )
    X_test = df.loc[split["test"], FEATURES]

    grouped, base_value = explainer.contributions(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    max_error = float(np.max(np.abs(
        base_value + grouped.sum(axis=1).to_numpy() - probabilities
    )))

    labels = [LABELS[c] for c in grouped.columns]
    importance = grouped.abs().mean().sort_values()
    importance.to_frame("mean_abs_shap").to_csv(
        ROOT / "reports" / "shap_global_importance.csv",
        encoding="utf-8-sig",
    )

    figures = ROOT / "reports" / "figures"
    plt.figure(figsize=(7, 4.5))
    plt.barh([LABELS[i] for i in importance.index], importance.to_numpy())
    plt.xlabel("Ortalama |SHAP| (arıza olasılığına etkisi)")
    plt.title("Global değişken önemi (test kümesi)")
    plt.tight_layout()
    plt.savefig(figures / "shap_global_importance.png", dpi=160)
    plt.close()

    engineered = pipeline[0].transform(X_test)
    display = engineered[grouped.columns].copy()
    display["Type"] = display["Type"].map({"L": 0, "M": 1, "H": 2})
    shap.summary_plot(
        grouped.to_numpy(), display.to_numpy(), feature_names=labels,
        show=False,
    )
    plt.title("SHAP özet grafiği (test kümesi)")
    plt.tight_layout()
    plt.savefig(figures / "shap_summary.png", dpi=160)
    plt.close()

    print("Global onem (ortalama |SHAP|):")
    print(importance.sort_values(ascending=False).to_string())
    print(f"\nToplamsallik kontrolu, en buyuk sapma: {max_error:.2e}")


if __name__ == "__main__":
    main()
