import numpy as np
import pandas as pd
from typer.testing import CliRunner

import missinglens as ml
from missinglens.cli import app


def test_public_api_and_apply_no_mutation(tmp_path):
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "income": np.where(rng.random(n) < 0.1, np.nan, rng.normal(50000, 10000, n)),
            "city": np.where(rng.random(n) < 0.1, None, rng.choice(["NYC", "LA", "CHI"], n)),
        }
    )
    df_orig = df.copy(deep=True)
    report = ml.analyze(df, time_col="date")

    summary = report.summary()
    assert list(summary.columns) == [
        "column",
        "missing_pct",
        "pattern",
        "dtype",
        "recommendation",
        "confidence",
    ]
    assert isinstance(report.explain("income"), str)
    d = report.to_dict()
    assert "columns" in d

    html_path = tmp_path / "r.html"
    report.to_html(str(html_path))
    assert html_path.exists() and "income" in html_path.read_text(encoding="utf-8")

    df_clean, log = report.apply()
    assert df.equals(df_orig)
    assert df_clean["income"].isna().sum() == 0
    assert isinstance(log, list) and len(log) > 0


def test_cli_csv_to_html(tmp_path):
    csv_path = tmp_path / "data.csv"
    out_path = tmp_path / "report.html"
    pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=50, freq="D"),
            "val": [np.nan if i % 5 == 0 else float(i) for i in range(50)],
        }
    ).to_csv(csv_path, index=False)

    runner = CliRunner()
    result = runner.invoke(app, [str(csv_path), "--time-col", "date", "--out", str(out_path)])
    assert result.exit_code == 0
    assert out_path.exists()
