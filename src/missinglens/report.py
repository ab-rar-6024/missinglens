"""Report generation and public `analyze()` entry point."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from missinglens.analyzer import AnalysisResult, analyze_columns
from missinglens.apply import apply_recommendations
from missinglens.config import DEFAULT_CONFIG, ThresholdConfig, estimate_detection_power
from missinglens.patterns import PatternResult, detect_all_patterns
from missinglens.recommender import Recommendation, recommend


class MissingReport:
    """Interactive report for per-column missingness analysis and recommendations."""

    def __init__(
        self,
        df: pd.DataFrame,
        analysis: AnalysisResult,
        patterns: dict[str, str],
        pattern_details: dict[str, dict[str, PatternResult]],
        recommendations: dict[str, Recommendation],
        time_col: str | None = None,
        config: ThresholdConfig = DEFAULT_CONFIG,
    ) -> None:
        self._df = df
        self._analysis = analysis
        self._patterns = patterns
        self._pattern_details = pattern_details
        self._recommendations = recommendations
        self._time_col = time_col
        self._config = config

    def summary(self) -> pd.DataFrame:
        """Return a summary DataFrame with one row per column."""
        rows = []
        for col, info in self._analysis.columns.items():
            rec = self._recommendations[col]
            rows.append(
                {
                    "column": col,
                    "missing_pct": round(info.missing_pct, 2),
                    "pattern": self._patterns[col],
                    "dtype": info.dtype_class,
                    "recommendation": rec.method,
                    "confidence": rec.confidence,
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "column",
                "missing_pct",
                "pattern",
                "dtype",
                "recommendation",
                "confidence",
            ],
        )

    def explain(self, column: str) -> str:
        """Return plain-English reasoning for one column."""
        if column not in self._analysis.columns:
            raise KeyError(f"Column '{column}' not found in report.")
        info = self._analysis.columns[column]
        rec = self._recommendations[column]
        pat = self._patterns[column]
        return (
            f"Column '{column}' ({info.dtype_class}): {info.missing_pct:.1f}% missing "
            f"({info.missing_count}/{info.total_count}). Detected pattern: {pat}. "
            f"Recommendation: {rec.method} (confidence: {rec.confidence}). {rec.reason}"
        )

    def plot(self, column: str):
        """Plot missing rate over time/order for `column` (requires matplotlib)."""
        if column not in self._df.columns:
            raise KeyError(f"Column '{column}' not found in DataFrame.")
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "matplotlib is required for report.plot(). "
                "Install with `pip install missinglens[plot]`."
            ) from exc

        mask = self._df[column].isna().astype(float).to_numpy()
        n_buckets = min(20, max(5, len(mask) // 20))
        buckets = np.array_split(mask, n_buckets)
        rates = [float(b.mean()) * 100.0 for b in buckets if len(b) > 0]

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(range(1, len(rates) + 1), rates, marker="o")
        ax.set_title(f"Missingness over buckets: {column} ({self._patterns[column]})")
        ax.set_xlabel("Bucket")
        ax.set_ylabel("Missing %")
        ax.set_ylim(0, 105)
        fig.tight_layout()
        return fig

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-compatible dictionary."""
        cols = {}
        for col, info in self._analysis.columns.items():
            rec = self._recommendations[col]
            cols[col] = {
                "dtype": info.dtype_class,
                "missing_count": info.missing_count,
                "total_count": info.total_count,
                "missing_pct": round(info.missing_pct, 4),
                "pattern": self._patterns[col],
                "recommendation": rec.method,
                "confidence": rec.confidence,
                "reason": rec.reason,
                "drivers": rec.drivers,
            }
        return {"time_col": self._time_col, "columns": cols}

    def to_html(self, path: str | Path) -> Path:
        """Write a self-contained HTML report to `path`."""
        summary_df = self.summary()
        rows_html = []
        for _, row in summary_df.iterrows():
            col = str(row["column"])
            reason = html.escape(self._recommendations[col].reason)
            rows_html.append(
                f"<tr><td>{html.escape(col)}</td>"
                f"<td>{row['missing_pct']:.2f}%</td>"
                f"<td>{html.escape(str(row['pattern']))}</td>"
                f"<td>{html.escape(str(row['dtype']))}</td>"
                f"<td>{html.escape(str(row['recommendation']))}</td>"
                f"<td>{html.escape(str(row['confidence']))}</td>"
                f"<td>{reason}</td></tr>"
            )
        doc = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<title>missinglens Report</title>"
            "<style>body{font-family:system-ui,sans-serif;margin:2rem;}"
            "table{border-collapse:collapse;width:100%;}"
            "th,td{border:1px solid #ddd;padding:8px;text-align:left;}"
            "th{background:#f4f4f4;}</style></head><body>"
            "<h1>missinglens Report</h1>"
            "<table><thead><tr><th>Column</th><th>Missing %</th><th>Pattern</th>"
            "<th>Dtype</th><th>Recommendation</th><th>Confidence</th><th>Reason</th>"
            "</tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table></body></html>"
        )
        out_path = Path(path)
        out_path.write_text(doc, encoding="utf-8")
        return out_path

    def apply(self) -> tuple[pd.DataFrame, list[str]]:
        """Apply recommendations to a copy of the DataFrame and return (df_clean, log)."""
        return apply_recommendations(
            self._df,
            self._recommendations,
            time_col=self._time_col,
            config=self._config,
        )


def analyze(
    df: pd.DataFrame,
    time_col: str | None = None,
    config: ThresholdConfig = DEFAULT_CONFIG,
) -> MissingReport:
    """Analyze missing data per column and return a MissingReport."""
    analysis = analyze_columns(df, time_col=time_col)
    patterns: dict[str, str] = {}
    pattern_details: dict[str, dict[str, PatternResult]] = {}
    recommendations: dict[str, Recommendation] = {}

    for col, info in analysis.columns.items():
        if info.missing_count == 0:
            pat = "NONE"
            details: dict[str, PatternResult] = {}
            drivers: list[str] = []
            is_exact_comissing = False
            partners: list[str] = []
        else:
            pat, details = detect_all_patterns(
                col,
                df,
                analysis.indicator_matrix,
                time_col=time_col,
                config=config,
            )
            observed_count = info.total_count - info.missing_count
            if pat == "MCAR" and observed_count < config.min_missing_for_test:
                pat = "insufficient data"
            else:
                low_pwr = estimate_detection_power(info.total_count, info.missing_count) < 0.80
                if pat == "MCAR" and low_pwr:
                    pat = "no pattern detected (low power)"
            drivers = details.get("MAR", PatternResult(False, 0.0, 1.0)).evidence.get("drivers", [])
            comiss_ev = details.get("CO-MISSING", PatternResult(False, 0.0, 1.0)).evidence
            is_exact_comissing = bool(comiss_ev.get("exact_group", False))
            partners = comiss_ev.get("partners", [])

        patterns[col] = pat
        pattern_details[col] = details
        recommendations[col] = recommend(
            dtype_class=info.dtype_class,
            missing_pct=info.missing_pct,
            pattern=pat,
            drivers=drivers,
            has_time_col=time_col is not None,
            is_symmetric=info.is_symmetric,
            missing_count=info.missing_count,
            total_count=info.total_count,
            is_exact_comissing=is_exact_comissing,
            partners=partners,
            config=config,
        )

    return MissingReport(
        df=df,
        analysis=analysis,
        patterns=patterns,
        pattern_details=pattern_details,
        recommendations=recommendations,
        time_col=time_col,
        config=config,
    )
