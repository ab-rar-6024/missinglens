"""Column-level missingness and dtype analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ColumnInfo:
    """Summary metadata for a single DataFrame column."""

    name: str
    dtype_class: str  # numeric | categorical | boolean | datetime | text/id
    missing_count: int
    total_count: int
    missing_pct: float
    is_constant: bool
    is_symmetric: bool


@dataclass
class AnalysisResult:
    """Result of analyzing all columns in a DataFrame."""

    columns: dict[str, ColumnInfo]
    indicator_matrix: pd.DataFrame
    time_col: str | None = None


def _classify_dtype(series: pd.Series, name: str) -> str:
    """Classify a pandas Series into one of the five missinglens dtype classes."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"

    non_null = series.dropna()
    if len(non_null) == 0:
        return "text/id" if "id" in name.lower() else "categorical"

    # Check if object column is actually boolean
    unique_vals = set(non_null.unique())
    if unique_vals.issubset({True, False, "True", "False", "true", "false"}):
        return "boolean"

    n_unique = non_null.nunique()
    avg_len = non_null.astype(str).str.len().mean()
    lower_name = name.lower()
    if "id" in lower_name or (n_unique / max(len(non_null), 1) > 0.8 and len(non_null) > 10):
        return "text/id"
    if avg_len > 30:
        return "text/id"
    return "categorical"


def _check_symmetry(series: pd.Series, dtype_class: str) -> bool:
    """Return True if a numeric series is roughly symmetric (|skew| <= 0.5)."""
    if dtype_class != "numeric":
        return False
    non_null = series.dropna()
    if len(non_null) < 8 or non_null.nunique() <= 1:
        return True
    skew = float(non_null.skew())
    return bool(np.isfinite(skew) and abs(skew) <= 0.5)


def analyze_columns(df: pd.DataFrame, time_col: str | None = None) -> AnalysisResult:
    """Analyze missingness, dtype class, and build the missing-indicator matrix."""
    if df.empty or len(df.columns) == 0:
        return AnalysisResult(
            columns={},
            indicator_matrix=pd.DataFrame(index=df.index),
            time_col=time_col,
        )

    indicator_matrix = df.isna().astype(np.int8)
    total_count = len(df)
    columns: dict[str, ColumnInfo] = {}

    for col in df.columns:
        s = df[col]
        dtype_class = _classify_dtype(s, str(col))
        missing_count = int(indicator_matrix[col].sum())
        missing_pct = (missing_count / total_count * 100.0) if total_count > 0 else 0.0
        non_null = s.dropna()
        is_constant = non_null.nunique() <= 1
        is_symmetric = _check_symmetry(s, dtype_class)
        columns[str(col)] = ColumnInfo(
            name=str(col),
            dtype_class=dtype_class,
            missing_count=missing_count,
            total_count=total_count,
            missing_pct=missing_pct,
            is_constant=is_constant,
            is_symmetric=is_symmetric,
        )

    return AnalysisResult(columns=columns, indicator_matrix=indicator_matrix, time_col=time_col)
