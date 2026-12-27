import pandas as pd
from transform import transform

entrada = pd.DataFrame({
    "time": ["2024-01-01T00:00", "2024-01-01T01:00", "2024-01-01T02:00"],
    "precipitation": [2.5, 0.0, None],
    "wind_direction_10m": [359, 180, 90],
})

def test_time():
    salida = transform(entrada)
    assert salida["time"].tolist() == [pd.Timestamp("2024-01-01 00:00"), pd.Timestamp("2024-01-01 01:00")]

def test_precipitation():
    salida = transform(entrada)
    assert salida["precipitation"].tolist() == [1, 0]

def test_wind_direction():
    salida = transform(entrada)
    assert salida['wind_direction_10m'].tolist() == [6.27, 3.14]

def test_is_none():
    entrada = None
    salida = transform(entrada)
    assert salida is None