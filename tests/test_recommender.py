from missinglens.recommender import recommend


def test_recommend_drop_high_missing():
    rec = recommend(
        dtype_class="numeric",
        missing_pct=75.0,
        pattern="MCAR",
        drivers=[],
        has_time_col=False,
    )
    assert rec.method == "drop_column"
    assert rec.confidence == "high"


def test_recommend_numeric_mcar_symmetric_vs_skewed():
    rec_sym = recommend(
        dtype_class="numeric",
        missing_pct=10.0,
        pattern="MCAR",
        drivers=[],
        has_time_col=False,
        is_symmetric=True,
    )
    assert rec_sym.method == "mean"

    rec_skew = recommend(
        dtype_class="numeric",
        missing_pct=10.0,
        pattern="MCAR",
        drivers=[],
        has_time_col=False,
        is_symmetric=False,
    )
    assert rec_skew.method == "median"


def test_recommend_numeric_trend_and_mar():
    rec_trend = recommend(
        dtype_class="numeric",
        missing_pct=15.0,
        pattern="TREND",
        drivers=[],
        has_time_col=True,
    )
    assert rec_trend.method in ("interpolate", "ffill")

    rec_mar = recommend(
        dtype_class="numeric",
        missing_pct=15.0,
        pattern="MAR",
        drivers=["age"],
        has_time_col=False,
    )
    assert rec_mar.method in ("knn", "iterative")
    assert rec_mar.drivers == ["age"]


def test_recommend_categorical_and_mnar_and_non_imputable():
    rec_cat_mcar = recommend("categorical", 10.0, "MCAR", [], False)
    assert rec_cat_mcar.method == "mode"

    rec_cat_mar = recommend("categorical", 10.0, "MAR", ["x"], False)
    assert rec_cat_mar.method == "unknown_category"

    rec_mnar = recommend("numeric", 15.0, "MNAR", [], False)
    assert rec_mnar.method == "flag_and_impute"

    for dt in ("datetime", "text/id"):
        rec_dt = recommend(dt, 15.0, "MCAR", [], False)
        assert rec_dt.method == "do_not_impute"
