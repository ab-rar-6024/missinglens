# Changelog

## 0.1.0a1 (2026-12-03)

### Added
- Per-column missingness analysis (`analyzer.py`): dtype classification (`numeric`, `categorical`, `boolean`, `datetime`, `text/id`), symmetry check, and missing-indicator matrix.
- Pure-function pattern detectors (`patterns.py`): bucket-free point-biserial `TREND`, `SEASONAL` (hour/weekday/month), `BLOCK` (vs Bernoulli null expectation), `CO-MISSING`, `MAR` (Mann-Whitney/Chi-square with BH-FDR + shallow tree CV-AUC, 50k row subsampling), and `MCAR` default.
- Simulation-based power lookup (`config.py`): reports `"no pattern detected (low power)"` with `confidence="low"` when estimated power < 0.80.
- Declarative `RULES` recommender (`recommender.py`) including structural `"None/Not applicable"` heuristic for high-missingness categoricals.
### Limitations
- `TREND` is a significance test and may flag tiny effects at very large `n`.
- Patterns are chosen by fixed precedence (`BLOCK`, `TREND`, `SEASONAL`, `CO-MISSING`, `MAR`) and only the first is reported.
- All accuracy numbers come from synthetic data; wrong-but-confident exceeded 5% in `n=200, rate=0.20, MAR` (6.0%), `n=200, rate=0.20, TREND` (8.0%), and `n=10000, rate=0.10, CO-MISSING` (6.0%).
