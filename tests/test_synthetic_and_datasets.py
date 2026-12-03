import pytest

from tests.synthetic import generate_synthetic_suite, inject_pattern, make_complete_dataframe


@pytest.mark.parametrize("n_rows", [100, 1000])
@pytest.mark.parametrize("rate", [0.05, 0.20, 0.50])
def test_synthetic_suite_shapes_and_labels(n_rows, rate):
    suite = generate_synthetic_suite(n_rows=n_rows, rate=rate, seed=42)
    assert len(suite) == 6
    for item in suite:
        assert len(item.df) == n_rows
        for col, pat in item.ground_truth.items():
            assert item.df[col].isna().sum() > 0
            assert pat in {"MCAR", "TREND", "SEASONAL", "BLOCK", "MAR", "CO-MISSING"}


def test_amputation_on_complete_frame():
    df = make_complete_dataframe(n_rows=200, seed=7)
    amp, truth = inject_pattern(df, target_col="num_b", pattern="MAR", rate=0.25, seed=7)
    assert truth == {"num_b": "MAR"}
    assert 0.10 <= amp["num_b"].isna().mean() <= 0.45
