"""Pure-function missingness pattern detectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from missinglens.config import DEFAULT_CONFIG, ThresholdConfig


@dataclass(frozen=True)
class PatternResult:
    """Result of a single missingness pattern detector."""

    detected: bool
    statistic: float
    p_value: float
    evidence: dict[str, Any] = field(default_factory=dict)


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Return Benjamini-Hochberg FDR-adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=float)[order]
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / (i + 1)
        prev = min(prev, val)
        adj[i] = min(prev, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out.tolist()


def _has_enough_data(missing_mask: pd.Series, config: ThresholdConfig) -> bool:
    n = len(missing_mask)
    n_miss = int(missing_mask.sum())
    n_obs = n - n_miss
    return (
        n >= config.min_samples
        and n_miss >= config.min_missing_for_test
        and n_obs >= config.min_missing_for_test
    )


def detect_trend(
    missing_mask: pd.Series,
    time_series: pd.Series | None = None,
    config: ThresholdConfig = DEFAULT_CONFIG,
) -> PatternResult:
    """Detect monotonic trend in missing rate over time or row order."""
    if not _has_enough_data(missing_mask, config):
        return PatternResult(False, 0.0, 1.0, {"reason": "insufficient_samples"})

    mask = missing_mask.astype(float).reset_index(drop=True)
    if time_series is not None:
        ts = pd.to_datetime(time_series, errors="coerce")
        valid = ts.notna()
        if valid.sum() >= config.min_samples:
            order = ts[valid].argsort(kind="mergesort")
            mask = mask.iloc[valid.to_numpy().nonzero()[0][order]].reset_index(drop=True)

    arr = mask.to_numpy(dtype=float)
    if np.std(arr) == 0:
        return PatternResult(False, 0.0, 1.0, {"method": "point_biserial"})

    idx = np.arange(len(arr), dtype=float)
    r_val, p_val = stats.pearsonr(idx, arr)
    r_val = float(r_val) if np.isfinite(r_val) else 0.0
    p_val = float(p_val) if np.isfinite(p_val) else 1.0
    detected = p_val < config.alpha
    return PatternResult(
        detected=detected,
        statistic=r_val,
        p_value=p_val,
        evidence={
            "method": "point_biserial",
            "direction": "increasing" if r_val > 0 else "decreasing",
        },
    )


def detect_seasonal(
    missing_mask: pd.Series,
    time_series: pd.Series | None = None,
    config: ThresholdConfig = DEFAULT_CONFIG,
) -> PatternResult:
    """Detect seasonal missingness by hour, weekday, or month (requires time_col)."""
    if time_series is None or not _has_enough_data(missing_mask, config):
        return PatternResult(False, 0.0, 1.0, {"reason": "no_time_col_or_insufficient_samples"})

    ts = pd.to_datetime(time_series, errors="coerce")
    valid = ts.notna()
    if valid.sum() < config.min_samples:
        return PatternResult(False, 0.0, 1.0, {"reason": "invalid_timestamps"})

    ts_v = ts[valid]
    miss_v = missing_mask[valid].astype(int)

    candidates = {
        "hour": ts_v.dt.hour,
        "weekday": ts_v.dt.dayofweek,
        "month": ts_v.dt.month,
    }

    best_unit = None
    best_stat = 0.0
    best_p = 1.0

    for unit, groups in candidates.items():
        if groups.nunique() < 2:
            continue
        table = pd.crosstab(groups, miss_v)
        if table.shape[1] < 2 or table.shape[0] < 2:
            continue
        chi2, p_val, _, _ = stats.chi2_contingency(table)
        if np.isfinite(p_val) and p_val < best_p:
            best_p = float(p_val)
            best_stat = float(chi2)
            best_unit = unit

    detected = best_unit is not None and best_p < config.alpha
    return PatternResult(
        detected=detected,
        statistic=best_stat,
        p_value=best_p,
        evidence={"unit": best_unit},
    )


def detect_block(
    missing_mask: pd.Series,
    config: ThresholdConfig = DEFAULT_CONFIG,
) -> PatternResult:
    """Detect contiguous blocks (runs) of missing values."""
    arr = missing_mask.to_numpy(dtype=bool)
    if len(arr) == 0 or not arr.any():
        return PatternResult(False, 0.0, 1.0, {"longest_gap": 0, "block_count": 0, "blocks": []})

    padded = np.concatenate(([False], arr, [False]))
    diffs = np.diff(padded.astype(int))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1
    lengths = ends - starts + 1

    long_idx = np.where(lengths >= config.block_min_length)[0]
    blocks = [(int(starts[i]), int(ends[i])) for i in long_idx]
    longest_gap = int(lengths.max()) if len(lengths) > 0 else 0
    block_count = len(blocks)

    # Expected longest random run under Bernoulli(p): ~ log(n) / -log(p)
    p = float(arr.mean())
    n = len(arr)
    if 0.0 < p < 1.0:
        expected_random_run = np.log(max(n, 2)) / max(-np.log(p), 1e-3)
    else:
        expected_random_run = float(n)
    min_required = max(config.block_min_length, int(np.ceil(expected_random_run * 1.8)) + 2)
    detected = longest_gap >= min_required

    return PatternResult(
        detected=detected,
        statistic=float(longest_gap),
        p_value=0.0 if detected else 1.0,
        evidence={"longest_gap": longest_gap, "block_count": block_count, "blocks": blocks[:10]},
    )


def detect_comissingness(
    col: str,
    indicator_matrix: pd.DataFrame,
    config: ThresholdConfig = DEFAULT_CONFIG,
) -> PatternResult:
    """Detect correlation between missingness indicator of `col` and other columns."""
    if col not in indicator_matrix.columns or len(indicator_matrix) < config.min_samples:
        return PatternResult(False, 0.0, 1.0, {"partners": []})

    target = indicator_matrix[col].to_numpy(dtype=float)
    if np.std(target) == 0:
        return PatternResult(False, 0.0, 1.0, {"partners": []})

    partners: list[str] = []
    max_corr = 0.0
    min_p = 1.0

    for other in indicator_matrix.columns:
        if other == col:
            continue
        other_arr = indicator_matrix[other].to_numpy(dtype=float)
        if np.std(other_arr) == 0:
            continue
        r, p_val = stats.pearsonr(target, other_arr)
        if np.isfinite(r) and np.isfinite(p_val):
            if abs(r) >= config.comissing_corr_threshold and p_val < config.alpha:
                partners.append(str(other))
                if abs(r) > max_corr:
                    max_corr = float(abs(r))
                    min_p = float(p_val)

    return PatternResult(
        detected=len(partners) > 0,
        statistic=max_corr,
        p_value=min_p,
        evidence={"partners": partners},
    )


def _compute_mar_cv_auc(
    missing_mask: pd.Series,
    df: pd.DataFrame,
    col: str,
) -> float:
    """Fit a shallow decision tree on other columns to predict missingness of `col`."""
    n_miss = int(missing_mask.sum())
    n_obs = len(missing_mask) - n_miss
    if min(n_miss, n_obs) < 10:
        return 0.5

    other_cols = [c for c in df.columns if c != col]
    if not other_cols:
        return 0.5

    X_parts: list[pd.DataFrame] = []
    num_cols = [c for c in other_cols if pd.api.types.is_numeric_dtype(df[c])]
    if num_cols:
        X_num = df[num_cols].copy()
        X_num = X_num.fillna(X_num.median(numeric_only=True))
        X_parts.append(X_num)

    cat_cols = [
        c
        for c in other_cols
        if c not in num_cols and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    if cat_cols:
        X_cat = df[cat_cols].astype(str).fillna("__MISSING__")
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_cat_enc = pd.DataFrame(enc.fit_transform(X_cat), columns=cat_cols, index=df.index)
        X_parts.append(X_cat_enc)

    if not X_parts:
        return 0.5

    X = pd.concat(X_parts, axis=1)
    y = missing_mask.astype(int).to_numpy()
    n_splits = min(3, min(n_miss, n_obs))
    if n_splits < 2:
        return 0.5

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42)
    try:
        scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
        return float(np.nanmean(scores))
    except Exception:
        return 0.5


def detect_mar(
    col: str,
    df: pd.DataFrame,
    config: ThresholdConfig = DEFAULT_CONFIG,
) -> PatternResult:
    """Detect MAR by testing missingness of `col` against ALL other columns."""
    if col not in df.columns:
        return PatternResult(False, 0.0, 1.0, {"drivers": [], "cv_auc": 0.5})

    if len(df) > 50_000:
        df = df.sample(n=50_000, random_state=42)

    missing_mask = df[col].isna()
    if not _has_enough_data(missing_mask, config):
        return PatternResult(False, 0.0, 1.0, {"drivers": [], "cv_auc": 0.5})

    tested_cols: list[str] = []
    raw_pvals: list[float] = []

    for other in df.columns:
        if other == col:
            continue
        s = df[other]
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        valid = s.notna()
        if valid.sum() < config.min_samples:
            continue

        s_v = s[valid]
        m_v = missing_mask[valid]
        if m_v.nunique() < 2:
            continue

        if pd.api.types.is_numeric_dtype(s_v) and not pd.api.types.is_bool_dtype(s_v):
            g1 = s_v[m_v]
            g0 = s_v[~m_v]
            if len(g1) >= 3 and len(g0) >= 3 and (g1.nunique() > 1 or g0.nunique() > 1):
                _, p_val = stats.mannwhitneyu(g1, g0, alternative="two-sided")
                if np.isfinite(p_val):
                    tested_cols.append(str(other))
                    raw_pvals.append(float(p_val))
        else:
            if s_v.nunique() <= 50:
                table = pd.crosstab(s_v.astype(str), m_v.astype(int))
                if table.shape[0] >= 2 and table.shape[1] >= 2:
                    _, p_val, _, _ = stats.chi2_contingency(table)
                    if np.isfinite(p_val):
                        tested_cols.append(str(other))
                        raw_pvals.append(float(p_val))

    adj_pvals = _benjamini_hochberg(raw_pvals)
    drivers = [c for c, p in zip(tested_cols, adj_pvals) if p < config.alpha]
    min_p = min(adj_pvals) if adj_pvals else 1.0
    cv_auc = _compute_mar_cv_auc(missing_mask, df, col)

    detected = len(drivers) > 0 or cv_auc >= config.mar_auc_threshold
    return PatternResult(
        detected=detected,
        statistic=cv_auc,
        p_value=float(min_p),
        evidence={"drivers": drivers, "cv_auc": round(cv_auc, 4)},
    )


def detect_all_patterns(
    col: str,
    df: pd.DataFrame,
    indicator_matrix: pd.DataFrame,
    time_col: str | None = None,
    config: ThresholdConfig = DEFAULT_CONFIG,
) -> tuple[str, dict[str, PatternResult]]:
    """Run all pattern detectors for `col` and return (primary_pattern, results_dict)."""
    missing_mask = df[col].isna()
    time_series = df[time_col] if time_col and time_col in df.columns else None

    trend = detect_trend(missing_mask, time_series=time_series, config=config)
    seasonal = detect_seasonal(missing_mask, time_series=time_series, config=config)
    block = detect_block(missing_mask, config=config)
    comissing = detect_comissingness(col, indicator_matrix, config=config)
    mar = detect_mar(col, df, config=config)

    results = {
        "TREND": trend,
        "SEASONAL": seasonal,
        "BLOCK": block,
        "CO-MISSING": comissing,
        "MAR": mar,
    }

    # Apply BH-FDR across the p-value-based detectors (TREND, SEASONAL, CO-MISSING, MAR)
    pval_names = ["TREND", "SEASONAL", "CO-MISSING", "MAR"]
    raw_pvals = [results[name].p_value for name in pval_names]
    adj_pvals = _benjamini_hochberg(raw_pvals)
    for name, adj_p in zip(pval_names, adj_pvals):
        res = results[name]
        if res.detected and adj_p >= config.alpha:
            # Keep MAR if CV-AUC is strongly above threshold on sufficient sample size
            if name == "MAR" and len(df) >= 300 and res.statistic >= config.mar_auc_threshold:
                continue
            results[name] = PatternResult(False, res.statistic, float(adj_p), res.evidence)
    if results["TREND"].detected and abs(results["TREND"].statistic) >= 0.70:
        return "TREND", results

    # Strong monotonic trend takes precedence over incidental tail blocks
    if results["TREND"].detected and abs(results["TREND"].statistic) >= 0.05:
        return "TREND", results

    # Priority order when multiple patterns are detected
    for name in ("BLOCK", "SEASONAL", "TREND", "CO-MISSING", "MAR"):
        if results[name].detected:
            return name, results

    return "MCAR", results
