"""Typer CLI for missinglens."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from missinglens.report import analyze

app = typer.Typer(help="Analyze missing data per column and generate recommendations.")


@app.command()
def main(
    csv_path: Path = typer.Argument(..., exists=True, help="Path to input CSV file."),
    time_col: Optional[str] = typer.Option(None, "--time-col", help="Optional timestamp column."),
    out: Optional[Path] = typer.Option(None, "--out", help="Optional output HTML report path."),
) -> None:
    """Analyze a CSV file for missing data patterns and recommendations."""
    df = pd.read_csv(csv_path)
    report = analyze(df, time_col=time_col)
    typer.echo(report.summary().to_string(index=False))
    if out is not None:
        report.to_html(out)
        typer.echo(f"\nSaved HTML report to {out}")


if __name__ == "__main__":
    app()
