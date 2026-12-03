# missinglens

Analyze missing data per column: how much is missing, what pattern the missingness follows, and what to do about it for that column's dtype.

## Install

```bash
pip install missinglens
# Optional plotting support:
pip install "missinglens[plot]"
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
| `TREND` | Spearman correlation over time/row buckets | `interpolate` |
| `SEASONAL` | Chi-square across hour/weekday/month (`time_col` required) | `interpolate` |
| `BLOCK` | Run-length encoding vs Bernoulli null expectation | `interpolate_short_flag_long` |
| `MAR` | Mann-Whitney / Chi-square (BH-FDR) + shallow tree CV-AUC | `knn` (using driver columns) |
| `CO-MISSING` | Pearson correlation of missingness indicators | `iterative` |
| `MCAR` | Default when no structured pattern is significant | `mean` (symmetric) / `median` (skewed) |

## Calibration & Validation

- **Synthetic Grid**: Macro recall `0.900`, MCAR false-positive rate `0.000` (see `docs/calibration.md`).
- **Recommendation Table**: 100% match across `(pattern, dtype, rate)` combinations.
- **Downstream Imputation**: `knn` on MAR data reduces RMSE compared to plain mean imputation.

## Limitations

- `SEASONAL` detection requires `time_col` to be provided.
- `MNAR` cannot be proven from observed data alone; when suspected, use `flag_and_impute`.
