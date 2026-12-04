import numpy as np
import pandas as pd
import pytest

import missinglens as ml
from missinglens.patterns import detect_mar
from missinglens.recommender import recommend
from scripts.evaluate import wilson_ci
from tests.synthetic import generate_synthetic_suite, inject_pattern, make_complete_dataframe


def test_per_pattern_recall_and_mcar_fpr_well_powered():
    seeds = range(2000, 2020)
    hits: dict[str, int] = {}
    tot: dict[str, int] = {}
    mcar_fp = 0
    mcar_tot = 0

    for s in seeds:
        for item in generate_synthetic_suite(n_rows=1000, rate=0.20, seed=s):
            rep = ml.analyze(item.df, time_col=item.time_col)
            summ = rep.summary().set_index("column")
            for col, exp in item.ground_truth.items():
                pred = str(summ.loc[col, "pattern"])
                if exp == "MCAR":
                    mcar_tot += 1
                    if pred != "MCAR":
                        mcar_fp += 1
                else:
                    tot[exp] = tot.get(exp, 0) + 1
                    if pred == exp:
                        hits[exp] = hits.get(exp, 0) + 1

    assert mcar_fp / mcar_tot <= 0.05, f"MCAR FPR too high: {mcar_fp}/{mcar_tot}"
    for pat, n in tot.items():
        k = hits.get(pat, 0)
        lo, _ = wilson_ci(k, n)
        assert k / n >= 0.90, f"{pat} recall {k}/{n} < 0.90"
        assert lo >= 0.70, f"{pat} Wilson lower bound {lo:.3f} < 0.70"


def test_mar_subsampling_consistent_on_100k():
    base = make_complete_dataframe(n_rows=100_000, seed=77, include_time=False)
    df_mar, _ = inject_pattern(base, target_col="num_b", pattern="MAR", rate=0.20, seed=77)
    res_subsampled = detect_mar("num_b", df_mar)
    res_unsampled = detect_mar("num_b", df_mar.iloc[:40_000])
    assert res_subsampled.detected is True
    assert res_unsampled.detected is True
    assert "num_a" in res_subsampled.evidence["drivers"]


def test_low_power_confidence_downgrade():
    rec = recommend(
        dtype_class="numeric",
        missing_pct=4.0,
        pattern="MCAR",
        drivers=[],
        has_time_col=False,
        is_symmetric=True,
        missing_count=8,
        total_count=200,
    )
    assert rec.confidence == "low"
    assert "Low-power regime" in rec.reason


def test_real_data_complete_columns_mcar_fpr():
    rng = np.random.default_rng(123)
    # Realistic complete columns (skewed income-like + categorical)
    n = 1000
    base = pd.DataFrame(
        {
            "age": rng.integers(18, 80, size=n).astype(float),
            "income": rng.lognormal(10.5, 0.8, size=n),
            "region": rng.choice(["N", "S", "E", "W"], size=n),
        }
    )
    fp = 0
    trials = 20
    for s in range(trials):
        df_mcar, _ = inject_pattern(base, target_col="income", pattern="MCAR", rate=0.15, seed=s)
        pat = ml.analyze(df_mcar).summary().set_index("column").loc["income", "pattern"]
        if pat not in ("MCAR", "no pattern detected (low power)"):
            fp += 1
    assert fp / trials <= 0.05, f"Real-like MCAR FPR too high: {fp}/{trials}"


def test_bucket_free_trend_on_sparse_series():
    rng = np.random.default_rng(123)
    n = 1000
    probs = np.linspace(0.005, 0.095, n)
    df = pd.DataFrame({"x": np.where(rng.random(n) < probs, np.nan, rng.normal(size=n))})
    pat = ml.analyze(df).summary().set_index("column").loc["x", "pattern"]
    assert pat == "TREND"


def test_power_based_low_power_verdict():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"x": np.where(rng.random(200) < 0.05, np.nan, rng.normal(size=200))})
    s = ml.analyze(df).summary().set_index("column").loc["x"]
    assert s["pattern"] == "no pattern detected (low power)"
    assert s["confidence"] == "low"


def test_structural_not_applicable_heuristic():
    rec = recommend(
        dtype_class="categorical",
        missing_pct=85.0,
        pattern="MAR",
        drivers=["PoolArea"],
        has_time_col=False,
    )
    assert rec.method == "recode_not_applicable"
    assert "domain knowledge" in rec.reason.lower()


def test_power_table_and_low_power_trend():
    from missinglens.config import POWER_TABLE, estimate_detection_power

    assert len(POWER_TABLE) >= 5
    assert estimate_detection_power(1000, 50) < 0.80
    assert estimate_detection_power(1000, 100) >= 0.80
    rng = np.random.default_rng(7)
    n = 1000
    probs = np.linspace(0.002, 0.038, n)  # ~20 missing values -> low power
    df = pd.DataFrame({"x": np.where(rng.random(n) < probs, np.nan, rng.normal(size=n))})
    s = ml.analyze(df).summary().set_index("column").loc["x"]
    if s["pattern"] != "TREND":
        assert s["pattern"] == "no pattern detected (low power)"
        assert s["confidence"] == "low"


def test_trend_at_10k_rate_005_not_stolen():
    base = make_complete_dataframe(n_rows=10_000, seed=2000, include_time=True)
    df_t, _ = inject_pattern(base, target_col="num_b", pattern="TREND", rate=0.05, seed=2000)
    pat = ml.analyze(df_t, time_col="date").summary().set_index("column").loc["num_b", "pattern"]
    assert pat == "TREND"


def test_block_without_trend_is_block():
    base = make_complete_dataframe(n_rows=1000, seed=42, include_time=True)
    df_b, _ = inject_pattern(base, target_col="num_b", pattern="BLOCK", rate=0.20, seed=42)
    pat = ml.analyze(df_b, time_col="date").summary().set_index("column").loc["num_b", "pattern"]
    assert pat == "BLOCK"


def test_trend_and_block_both_detected():
    rng = np.random.default_rng(7)
    n = 1000
    probs = np.linspace(0.02, 0.40, n)
    mask = rng.random(n) < probs
    mask[400:480] = True
    df = pd.DataFrame({"x": np.where(mask, np.nan, rng.normal(size=n))})
    rep = ml.analyze(df)
    details = rep._pattern_details["x"]
    assert details["TREND"].detected is True
    assert details["BLOCK"].detected is True


def test_exact_comissing_group_structural_actions():
    rng = np.random.default_rng(42)
    n = 200
    miss = rng.random(n) < 0.15
    df = pd.DataFrame(
        {
            "g_cat": np.where(miss, None, rng.choice(["A", "B"], size=n)),
            "g_num": np.where(miss, np.nan, rng.normal(2000, 10, size=n)),
            "other": rng.normal(0, 1, size=n),
        }
    )
    rep = ml.analyze(df)
    s = rep.summary().set_index("column")
    assert s.loc["g_cat", "recommendation"] == "recode_not_applicable"
    assert s.loc["g_num", "recommendation"] == "flag_only"
    df_clean, _ = rep.apply()
    assert "g_num_was_missing" in df_clean.columns
    assert df_clean["g_num"].isna().sum() == int(miss.sum())


def test_insufficient_observed_rows_verdict():
    df = pd.DataFrame({"x": [np.nan] * 95 + [1.0, 2.0, 3.0, 4.0, 5.0]})
    s = ml.analyze(df).summary().set_index("column").loc["x"]
    assert s["pattern"] == "insufficient data"
    assert s["confidence"] == "low"
    assert s["recommendation"] == "drop_column"


def test_time_series_block_not_overridden_by_exact_comissing():
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "s1": rng.normal(size=n),
            "s2": rng.normal(size=n),
        }
    )
    df.loc[50:75, ["s1", "s2"]] = np.nan
    s = ml.analyze(df, time_col="date").summary().set_index("column")
    assert s.loc["s1", "pattern"] == "BLOCK"
    assert s.loc["s1", "recommendation"] == "interpolate_short_flag_long"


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
