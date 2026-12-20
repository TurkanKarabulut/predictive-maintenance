from math import pi

import pandas as pd
import pytest

from features import ENGINEERED_FEATURES, add_engineered_features


def sample_frame():
    return pd.DataFrame([{
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 10,
    }])


def test_engineered_features_values():
    result = add_engineered_features(sample_frame()).iloc[0]

    assert result["Power [W]"] == pytest.approx(42.8 * 1551 * 2 * pi / 60)
    assert result["Temperature difference [K]"] == pytest.approx(10.5)
    assert result["Strain [min Nm]"] == pytest.approx(428.0)


def test_engineered_features_do_not_modify_input():
    frame = sample_frame()
    add_engineered_features(frame)

    assert not set(ENGINEERED_FEATURES) & set(frame.columns)
