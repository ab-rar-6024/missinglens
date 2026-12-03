import numpy as np
import pandas as pd
import pytest

import missinglens as ml
from missinglens.recommender import recommend
from scripts.calibrate import evaluate_config
from tests.synthetic import inject_pattern


def test_detection_accuracy_and_mcar_fpr():
    macro_recall, mcar_fpr, per_pat = evaluate_config(ml.report.DEFAULT_CONFIG)
    assert mcar_fpr <= 0.05, f"MCAR FPR too high: {mcar_fpr}"
    assert macro_recall >= 0.85, f"Macro recall too low: {macro_recall} ({per_pat})"


@pytest.mark.parametrize(
    "pattern,dtype_class,rate,is_sym,expected",
    [
        ("MCAR", "numeric", 75.0, True, "drop_column"),
        ("MCAR", "numeric", 10.0, True, "mean"),
        ("MCAR", "numeric", 10.0, False, "median"),
        ("TREND", "numeric", 15.0, False, "interpolate"),
        ("MAR", "numeric", 15.0, False, "knn"),
        ("CO-MISSING", "numeric", 15.0, False, "iterative"),
        ("MCAR", "categorical", 10.0, False, "mode"),
        ("MAR", "categorical", 10.0, False, "unknown_category"),
        ("MNAR", "numeric", 15.0, False, "flag_and_impute"),
        ("BLOCK", "numeric", 15.0, False, "interpolate_short_flag_long"),
        ("MCAR", "datetime", 10.0, False, "do_not_impute"),
        ("MCAR", "text/id", 10.0, False, "do_not_impute"),
    ],
)
def test_recommendation_table_100_pct(pattern, dtype_class, rate, is_sym, expected):
    rec = recommend(
        dtype_class=dtype_class,
        missing_pct=rate,
        pattern=pattern,
        drivers=["driver_a"] if pattern == "MAR" else [],
        has_time_col=True,
        is_symmetric=is_sym,
    )
    assert rec.method == expected


def test_downstream_rmse_beats_mean_on_mar():
    rng = np.random.default_rng(42)
    n = 500
    x = rng.normal(0, 1, size=n)
    y_true = 3.0 * x + rng.normal(0, 0.2, size=n)
    df_complete = pd.DataFrame({"x": x, "y": y_true})
    df_inj, _ = inject_pattern(
        df_complete, target_col="y", pattern="MAR", rate=0.20, seed=42, driver_col="x"
    )
    miss_mask = df_inj["y"].isna()

    report = ml.analyze(df_inj)
    df_clean, _ = report.apply()

    rmse_rec = float(np.sqrt(np.mean((df_clean.loc[miss_mask, "y"] - y_true[miss_mask]) ** 2)))
    mean_fill = df_inj["y"].fillna(df_inj["y"].mean())
    rmse_mean = float(np.sqrt(np.mean((mean_fill.loc[miss_mask] - y_true[miss_mask]) ** 2)))
    assert rmse_rec < rmse_mean
