# Changelog

## 0.1.0a1 (2026-12-03)

### Added
- Per-column missingness analysis (`analyzer.py`): dtype classification (`numeric`, `categorical`, `boolean`, `datetime`, `text/id`), symmetry check, and missing-indicator matrix.
- Pure-function pattern detectors (`patterns.py`): bucket-free point-biserial `TREND`, `SEASONAL` (hour/weekday/month), `BLOCK` (vs Bernoulli null expectation), `CO-MISSING`, `MAR` (Mann-Whitney/Chi-square with BH-FDR + shallow tree CV-AUC, 50k row subsampling), and `MCAR` default.
- Simulation-based power lookup (`config.py`): reports `"no pattern detected (low power)"` with `confidence="low"` when estimated power < 0.80.
- Declarative `RULES` recommender (`recommender.py`) including structural `"None/Not applicable"` heuristic for high-missingness categoricals.
- Non-mutating `apply()` using `scikit-learn` & `pandas`, HTML/dict/plot `MissingReport`, and Typer CLI.
