"""Real-data loaders for smoke tests and amputation experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml


def load_titanic() -> pd.DataFrame:
    import seaborn as sns

    return sns.load_dataset("titanic")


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
    import io
    import urllib.request
    import zipfile

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00360/AirQualityUCI.zip"
    with urllib.request.urlopen(url, timeout=30) as resp:
        with zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
            with zf.open("AirQualityUCI.csv") as f:
                df = pd.read_csv(f, sep=";", decimal=",")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if "Date" in df.columns and "Time" in df.columns:
        time_str = df["Time"].astype(str).str.replace(".", ":", regex=False)
        df["datetime"] = pd.to_datetime(
            df["Date"].astype(str) + " " + time_str,
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce",
        )
    return df.replace(-200, np.nan).replace(-200.0, np.nan)


def load_beijing_pm25() -> pd.DataFrame:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00381/PRSA_data_2010.1.1-2014.12.31.csv"
    df = pd.read_csv(url)
    if {"year", "month", "day", "hour"}.issubset(df.columns):
        df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]], errors="coerce")
    return df
