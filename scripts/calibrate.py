"""Calibrate missinglens thresholds on the synthetic missingness grid."""

from __future__ import annotations

from pathlib import Path

from missinglens.config import ThresholdConfig
from missinglens.report import analyze
from tests.synthetic import generate_synthetic_suite


def evaluate_config(cfg: ThresholdConfig) -> tuple[float, float, dict[str, float]]:
    """Return (macro_recall, mcar_fpr, per_pattern_recall) on the synthetic grid."""
    counts: dict[str, int] = {}
    hits: dict[str, int] = {}
    mcar_total = 0
    mcar_fp = 0

    for n_rows in (200, 1000):
        for rate in (0.05, 0.20, 0.50):
            suite = generate_synthetic_suite(n_rows=n_rows, rate=rate, seed=42)
            for item in suite:
                report = analyze(item.df, time_col=item.time_col, config=cfg)
                summary = report.summary().set_index("column")
                for col, expected in item.ground_truth.items():
                    pred = str(summary.loc[col, "pattern"])
                    if expected == "MCAR":
                        mcar_total += 1
                        if pred != "MCAR":
                            mcar_fp += 1
                    else:
                        counts[expected] = counts.get(expected, 0) + 1
                        if pred == expected:
                            hits[expected] = hits.get(expected, 0) + 1

    per_pat = {k: hits.get(k, 0) / v for k, v in counts.items()}
    macro_recall = sum(per_pat.values()) / max(len(per_pat), 1)
    mcar_fpr = mcar_fp / max(mcar_total, 1)
    return macro_recall, mcar_fpr, per_pat


def main() -> None:
    candidates = [
        ThresholdConfig(alpha=a, trend_rho_threshold=tr, mar_auc_threshold=auc)
        for a in (0.01, 0.05)
        for tr in (0.25, 0.30, 0.40)
        for auc in (0.60, 0.65, 0.70)
    ]

    rows = []
    best_cfg = candidates[0]
    best_score = -1.0

    for cfg in candidates:
        recall, fpr, per_pat = evaluate_config(cfg)
        rows.append((cfg, recall, fpr, per_pat))
        if fpr <= 0.05 and recall > best_score:
            best_score = recall
            best_cfg = cfg

    if best_score < 0:
        # Fallback to lowest FPR
        rows.sort(key=lambda r: (r[2], -r[1]))
        best_cfg, best_score, _, _ = rows[0]

    docs_dir = Path("docs")
    docs_dir.mkdir(exist_ok=True)
    lines = [
        "# Calibration Results",
        "",
        f"Selected config: `alpha={best_cfg.alpha}`, "
        f"`trend_rho_threshold={best_cfg.trend_rho_threshold}`, "
        f"`mar_auc_threshold={best_cfg.mar_auc_threshold}`",
        "",
        "| alpha | trend_rho | mar_auc | Macro Recall | MCAR FPR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for cfg, recall, fpr, _ in rows[:10]:
        lines.append(
            f"| {cfg.alpha} | {cfg.trend_rho_threshold} | {cfg.mar_auc_threshold} | "
            f"{recall:.3f} | {fpr:.3f} |"
        )
    (docs_dir / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Best config: {best_cfg} -> recall={best_score:.3f}")


if __name__ == "__main__":
    main()
