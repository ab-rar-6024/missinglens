"""Real-data loaders for smoke tests and amputation experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml


def load_titanic() -> pd.DataFrame:
    df = fetch_openml("titanic", version=1, as_frame=True, parser="auto").frame
    return df


def load_pima_diabetes() -> pd.DataFrame:
    df = fetch_openml("diabetes", version=1, as_frame=True, parser="auto").frame
    zero_as_missing = ["plas", "pres", "skin", "insu", "mass"]
    for col in zero_as_missing:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace(0, np.nan)
    return df


def load_adult() -> pd.DataFrame:
    df = fetch_openml("adult", version=2, as_frame=True, parser="auto").frame
    return df.replace("?", np.nan)


def load_ames_housing() -> pd.DataFrame:
    return fetch_openml("house_prices", version=1, as_frame=True, parser="auto").frame


def load_air_quality() -> pd.DataFrame:
    # UCI Air Quality via OpenML or fallback
    df = fetch_openml(data_id=43977, as_frame=True, parser="auto").frame
    return df.replace(-200, np.nan).replace(-200.0, np.nan)


def load_beijing_pm25() -> pd.DataFrame:
    # PRSA Beijing PM2.5 dataset on OpenML
    df = fetch_openml(data_id=43979, as_frame=True, parser="auto").frame
    return df
