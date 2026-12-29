import pandas as pd
import pytest

from experiments import ROOT, rule_predictions
from prepare_data import FEATURES


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(ROOT / "data" / "raw" / "ai4i2020.csv")


def test_rules_reproduce_rule_based_failure_labels(data):
    # HDF, PWF ve OSF etiketleri veri setinde deterministik kurallarla
    # üretilmiştir; kural tabanlı sınıflandırıcı bunları birebir bulmalıdır.
    rule = rule_predictions(data[FEATURES]) == 1
    labelled = data[["HDF", "PWF", "OSF"]].sum(axis=1) > 0
    assert (rule == labelled).all()


def test_rules_never_fire_on_rows_without_failure(data):
    rule = rule_predictions(data[FEATURES]) == 1
    assert not (rule & (data["Machine failure"] == 0)).any()
