"""50-seed held-out evaluation with 95% Wilson confidence intervals."""

from __future__ import annotations

import math
from pathlib import Path

from missinglens.config import DEFAULT_CONFIG
from missinglens.report import analyze
from tests.synthetic import generate_synthetic_suite


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return (low, high) 95% Wilson score interval for k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def run_held_out(seeds: range = range(1000, 1050)) -> list[str]:
    lines = [
        "# Held-Out Evaluation (50 Seeds: 1000-1049)",
        "",
        "| n_rows | rate | Pattern | Hits / N | Rate | 95% Wilson CI | Wrong-Confident |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for n_rows in (200, 1000, 10000):
        mcar_fp = 0
        mcar_tot = 0
        for rate in (0.02, 0.05, 0.10, 0.20):
            hits: dict[str, int] = {}
            tot: dict[str, int] = {}
            wrong_conf: dict[str, int] = {}
            for s in seeds:
                for item in generate_synthetic_suite(n_rows=n_rows, rate=rate, seed=s):
                    rep = analyze(item.df, time_col=item.time_col, config=DEFAULT_CONFIG)
                    summ = rep.summary().set_index("column")
                    for col, exp in item.ground_truth.items():
                        pred = str(summ.loc[col, "pattern"])
                        conf = str(summ.loc[col, "confidence"])
                        if exp == "MCAR":
                            mcar_tot += 1
                            if pred not in ("MCAR", "no pattern detected (low power)"):
                                mcar_fp += 1
                        else:
                            tot[exp] = tot.get(exp, 0) + 1
                            if pred == exp:
                                hits[exp] = hits.get(exp, 0) + 1
                            elif conf != "low":
                                wrong_conf[exp] = wrong_conf.get(exp, 0) + 1
            for pat in sorted(tot):
                k, n = hits.get(pat, 0), tot[pat]
                wc = wrong_conf.get(pat, 0)
                lo, hi = wilson_ci(k, n)
                lines.append(
                    f"| {n_rows} | {rate:.2f} | {pat} | {k}/{n} | {k/n:.3f} | "
                    f"[{lo:.3f}, {hi:.3f}] | {wc}/{n} |"
                )
        lo, hi = wilson_ci(mcar_fp, mcar_tot)
        lines.append(
            f"| {n_rows} | all | MCAR_FPR | {mcar_fp}/{mcar_tot} | "
            f"{mcar_fp/mcar_tot:.3f} | [{lo:.3f}, {hi:.3f}] | {mcar_fp}/{mcar_tot} |"
        )
    return lines


if __name__ == "__main__":
    lines = run_held_out()
    Path("docs/evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote docs/evaluation.md")
