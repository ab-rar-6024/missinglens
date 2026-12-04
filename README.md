# missinglens

Analyze missing data per column: how much is missing, what pattern the missingness follows, and what to do about it for that column's dtype.

## Install

```bash
pip install --pre missinglens
# Optional plotting support:
pip install --pre "missinglens[plot]"
```

## Quick Start

```python
import missinglens as ml

report = ml.analyze(df, time_col="date")  # time_col optional
print(report.summary())
print(report.explain("income"))
report.to_html("report.html")
df_clean, log = report.apply()  # does not mutate input df
```

CLI:

```bash
missinglens data.csv --time-col date --out report.html
```

## Supported Patterns

| Pattern | Detection Method | Default Recommendation (Numeric) |
| --- | --- | --- |
| `TREND` | Spearman correlation over adaptive time/row buckets | `interpolate` |
| `SEASONAL` | Chi-square across hour/weekday/month (`time_col` required) | `interpolate` |
| `BLOCK` | Run-length encoding vs Bernoulli null expectation | `interpolate_short_flag_long` |
| `MAR` | Mann-Whitney / Chi-square (BH-FDR) + shallow tree CV-AUC | `knn` (using driver columns) |
| `CO-MISSING` | Pearson correlation of missingness indicators | `iterative` |
| `MCAR` | Default when no structured pattern is significant | `mean` (symmetric) / `median` (skewed) |

## When to Trust the Verdict

- **High/Medium confidence (`missing_count >= 15`, `n >= 100`)**: Statistical tests have sufficient power; `MCAR` means no structured pattern was found despite adequate sample size.
- **Low confidence (`"no pattern detected (low power)"`)**: Triggered when `missing_count < 15` or `n < 100`. A lack of detected pattern here does **not** prove MCAR—treat the verdict as exploratory.
- **Domain semantics**: Real-world "not applicable" missingness (e.g., `PoolQC` in Ames Housing when a house has no pool) may appear as `MCAR` or `MAR` statistically; domain knowledge should override automated imputation.

## Calibration & Held-Out Evaluation

- Full 50-seed held-out evaluation (`n in {200, 1000, 10000}`, `rate in {0.02, 0.05, 0.10, 0.20}`) with 95% Wilson CIs is in [docs/evaluation.md](docs/evaluation.md).
- **`missingly` (`0.3.0`) Comparison** (10 held-out `n=1000, rate=0.20` datasets):
  - `MAR` driven by a fully observed column: `missinglens` detected `10/10`; `missingly.mar_mnar_test(X, Y)` returned `[]` (`0/10`).
  - `TREND`: `missinglens` detected `10/10`; `missingly.miss_ts_summary` reports gap counts/lengths only (no trend test).
  - `SEASONAL`: `missinglens` detected `10/10`; `missingly` has no seasonal detector.
- **Performance (1M × 50)**: `31.99s`, `128.8 MB` tracemalloc peak (down from `260.38s` before 50k subsampling in `detect_mar`).

## Limitations

- `SEASONAL` detection requires `time_col` to be provided.
- `MNAR` cannot be proven from observed data alone; when suspected, use `flag_and_impute`.
- Low-sample regimes (`missing_count < 15` or `n < 100`) have low statistical power.
- `POWER_TABLE` was calibrated on synthetic trends and may overestimate power for weaker real-world trends.
- `TREND` is a significance test and may flag tiny effects at very large `n`.
- Patterns are chosen by fixed precedence (`BLOCK`, `TREND`, `SEASONAL`, `CO-MISSING`, `MAR`) and only the first is reported in `summary()`.
- All accuracy numbers come from synthetic data.
- In the fresh-seed evaluation (`3000..3049`, [docs/evaluation_final.md](docs/evaluation_final.md)), wrong-but-confident verdicts exceeded 5% in 3 regimes: `n=200, rate=0.20, MAR` (`3/50`, 6.0%), `n=200, rate=0.20, TREND` (`4/50`, 8.0%), and `n=10000, rate=0.10, CO-MISSING` (`6/100`, 6.0%).
