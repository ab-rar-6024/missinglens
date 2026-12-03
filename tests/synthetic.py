"""Synthetic missingness dataset generator and amputation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticDataset:
    """A synthetic DataFrame with ground-truth pattern labels per column."""

    df: pd.DataFrame
    time_col: str | None
    ground_truth: dict[str, str]  # col -> expected pattern


def make_complete_dataframe(
    n_rows: int = 1000,
    seed: int = 42,
    include_time: bool = True,
) -> pd.DataFrame:
    """Generate a complete mixed-dtype DataFrame with no missing values."""
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {
        "num_a": rng.normal(50.0, 10.0, size=n_rows),
        "num_b": rng.normal(0.0, 1.0, size=n_rows),
        "num_skew": rng.exponential(2.0, size=n_rows),
        "cat_a": rng.choice(["low", "mid", "high"], size=n_rows, p=[0.5, 0.3, 0.2]),
        "flag": rng.choice([True, False], size=n_rows),
    }
    if include_time:
        data["date"] = pd.date_range("2024-01-01", periods=n_rows, freq="h")
    return pd.DataFrame(data)


def inject_pattern(
    df: pd.DataFrame,
    target_col: str,
    pattern: str,
    rate: float = 0.20,
    seed: int = 42,
    time_col: str | None = "date",
    driver_col: str = "num_a",
    partner_col: str = "num_b",
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Inject a known missingness pattern into `target_col` of a complete DataFrame."""
    rng = np.random.default_rng(seed)
    out = df.copy(deep=True)
    n = len(out)
    truth: dict[str, str] = {}

    if pattern == "MCAR":
        mask = rng.random(n) < rate
    elif pattern == "TREND":
        lo = max(0.01, rate * 0.1)
        hi = min(0.95, rate * 1.9)
        probs = np.linspace(lo, hi, n)
        mask = rng.random(n) < probs
    elif pattern == "SEASONAL":
        if time_col and time_col in out.columns:
            hours = pd.to_datetime(out[time_col]).dt.hour
            is_peak = (hours >= 8) & (hours <= 16)
            probs = np.where(is_peak, min(0.95, rate * 2.2), max(0.01, rate * 0.2))
        else:
            probs = np.full(n, rate)
        mask = rng.random(n) < probs
    elif pattern == "BLOCK":
        mask = np.zeros(n, dtype=bool)
        block_len = max(5, min(n // 2, int(n * rate)))
        start = max(0, n // 3)
        mask[start : start + block_len] = True
    elif pattern == "MAR":
        if driver_col in out.columns and pd.api.types.is_numeric_dtype(out[driver_col]):
            thresh = np.quantile(out[driver_col].to_numpy(), 1.0 - rate)
            mask = out[driver_col].to_numpy() >= thresh
        else:
            mask = rng.random(n) < rate
    elif pattern == "MNAR":
        if pd.api.types.is_numeric_dtype(out[target_col]):
            thresh = np.quantile(out[target_col].to_numpy(), 1.0 - rate)
            mask = out[target_col].to_numpy() >= thresh
        else:
            mask = rng.random(n) < rate
    elif pattern == "CO-MISSING":
        mask = rng.random(n) < rate
        if partner_col in out.columns:
            out.loc[mask, partner_col] = np.nan
            truth[partner_col] = "CO-MISSING"
    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    out.loc[mask, target_col] = np.nan
    truth[target_col] = pattern
    return out, truth


def generate_synthetic_suite(
    n_rows: int = 1000,
    rate: float = 0.20,
    seed: int = 42,
) -> list[SyntheticDataset]:
    """Generate one SyntheticDataset per supported pattern."""
    patterns = ["MCAR", "TREND", "SEASONAL", "BLOCK", "MAR", "CO-MISSING"]
    suite: list[SyntheticDataset] = []
    for i, pat in enumerate(patterns):
        base = make_complete_dataframe(n_rows=n_rows, seed=seed + i, include_time=True)
        df_inj, truth = inject_pattern(
            base,
            target_col="num_b" if pat != "CO-MISSING" else "num_a",
            pattern=pat,
            rate=rate,
            seed=seed + i,
            time_col="date",
            driver_col="num_a",
            partner_col="num_b",
        )
        suite.append(SyntheticDataset(df=df_inj, time_col="date", ground_truth=truth))
    return suite
