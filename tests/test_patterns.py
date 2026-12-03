import numpy as np
import pandas as pd

from missinglens.patterns import (
    detect_block,
    detect_comissingness,
    detect_mar,
    detect_seasonal,
    detect_trend,
)


def test_detect_trend_positive():
    rng = np.random.default_rng(42)
    n = 400
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    probs = np.linspace(0.02, 0.70, n)
    missing = rng.random(n) < probs
    df = pd.DataFrame({"date": dates, "x": np.where(missing, np.nan, rng.normal(size=n))})
    res = detect_trend(df["x"].isna(), time_series=df["date"])
    assert res.detected is True
    assert res.p_value < 0.05


def test_detect_seasonal_with_time_col():
    rng = np.random.default_rng(7)
    n = 600
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    # Missingness much higher on weekends
    is_weekend = dates.dayofweek >= 5
    probs = np.where(is_weekend, 0.65, 0.05)
    missing = rng.random(n) < probs
    res = detect_seasonal(pd.Series(missing), time_series=pd.Series(dates))
    assert res.detected is True
    assert res.p_value < 0.05


def test_detect_seasonal_without_time_col_returns_false():
    s = pd.Series([True, False] * 50)
    res = detect_seasonal(s, time_series=None)
    assert res.detected is False


def test_detect_block_gap():
    s = pd.Series([False] * 20 + [True] * 15 + [False] * 20)
    res = detect_block(s)
    assert res.detected is True
    assert res.evidence["longest_gap"] == 15
    assert res.evidence["block_count"] >= 1


def test_detect_comissingness():
    rng = np.random.default_rng(123)
    m1 = pd.Series(rng.random(200) < 0.3)
    m2 = m1.copy()
    m3 = pd.Series(rng.random(200) < 0.3)
    ind = pd.DataFrame({"a": m1.astype(int), "b": m2.astype(int), "c": m3.astype(int)})
    res = detect_comissingness("a", ind)
    assert res.detected is True
    assert "b" in res.evidence["partners"]


def test_detect_mar_with_fully_observed_driver():
    rng = np.random.default_rng(99)
    n = 400
    driver = rng.normal(0, 1, size=n)
    noise = rng.normal(0, 1, size=n)
    missing = driver > 0.8
    df = pd.DataFrame(
        {
            "driver": driver,
            "noise": noise,
            "target": np.where(missing, np.nan, rng.normal(size=n)),
        }
    )
    res = detect_mar("target", df)
    assert res.detected is True
    assert "driver" in res.evidence["drivers"]
