"""Ham AI4I girdilerinden türetilmiş özellikler.

Türetilmiş özellikler, veri setinin resmi açıklamasındaki arıza
mekanizmalarına dayanır (UCI AI4I 2020 sayfası):

- Güç arızası (PWF): güç = tork x açısal hız
- Isı dağıtım arızası (HDF): işlem ve hava sıcaklığı farkı
- Aşırı zorlanma arızası (OSF): takım aşınması x tork

Bu dönüşüm öğrenilen bir parametre içermez; yalnızca satır bazında
hesaplanır. Bu nedenle veri sızıntısı oluşturmaz ve model
pipeline'ının ilk adımı olarak eğitimde ve API'de aynı şekilde çalışır.
"""

from math import pi

import pandas as pd


ENGINEERED_FEATURES = [
    "Power [W]",
    "Temperature difference [K]",
    "Strain [min Nm]",
]


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    angular_speed = result["Rotational speed [rpm]"] * 2 * pi / 60
    result["Power [W]"] = result["Torque [Nm]"] * angular_speed
    result["Temperature difference [K]"] = (
        result["Process temperature [K]"]
        - result["Air temperature [K]"]
    )
    result["Strain [min Nm]"] = (
        result["Tool wear [min]"] * result["Torque [Nm]"]
    )
    return result
