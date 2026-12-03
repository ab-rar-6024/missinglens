import numpy as np
import pandas as pd
import pytest

from missinglens.analyzer import analyze_columns


def test_analyzer_basic_dtypes_and_missing_pct():
    df = pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0],
            "cat": pd.Categorical(["a", "b", None, "a"]),
            "flag": [True, False, None, True],
            "dt": pd.to_datetime(["2024-01-01", None, "2024-01-03", "2024-01-04"]),
            "user_id": ["id_1", "id_2", "id_3", None],
            "notes": [
                "long free text description one",
                "another long free text description two",
                None,
                "fourth long free text description",
            ],
        }
    )
    res = analyze_columns(df)
    assert res.columns["num"].dtype_class == "numeric"
    assert res.columns["num"].missing_pct == pytest.approx(25.0)
    assert res.columns["cat"].dtype_class == "categorical"
    assert res.columns["flag"].dtype_class == "boolean"
    assert res.columns["dt"].dtype_class == "datetime"
    assert res.columns["user_id"].dtype_class == "text/id"
    assert res.columns["notes"].dtype_class == "text/id"
    assert res.indicator_matrix.shape == (4, 6)
    assert res.indicator_matrix["num"].tolist() == [0, 0, 1, 0]


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame(),
        pd.DataFrame({"a": [np.nan, np.nan, np.nan]}),
        pd.DataFrame({"a": [1, 2, 3]}),
        pd.DataFrame({"a": [1]}),
        pd.DataFrame({"a": [5.0, 5.0, 5.0, np.nan]}),
        pd.DataFrame({"mixed": [1, "two", 3.0, None]}),
    ],
)
def test_analyzer_edge_cases_never_crash(df):
    res = analyze_columns(df)
    assert res is not None
    assert res.indicator_matrix.shape[0] == len(df)
