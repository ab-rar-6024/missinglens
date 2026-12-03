"""Configuration and calibrated thresholds for missinglens."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ThresholdConfig:
    """Thresholds used by pattern detectors and recommender."""

    alpha: float = 0.01
    min_samples: int = 20
    min_missing_for_test: int = 15
    trend_rho_threshold: float = 0.25
    mar_auc_threshold: float = 0.65
    comissing_corr_threshold: float = 0.40
    block_min_length: int = 5
    drop_threshold_pct: float = 60.0
    short_gap_limit: int = 5


DEFAULT_CONFIG = ThresholdConfig()


# Simulation-based minimum-power lookup: (n_rows_bucket, missing_count) -> min(TREND, SEASONAL) power
POWER_TABLE: tuple[tuple[int, int, float], ...] = (
    (10000, 180, 0.94),
    (1000, 90, 0.98),
    (1000, 50, 0.76),
    (200, 40, 0.92),
    (200, 20, 0.34),
)


def estimate_detection_power(n_rows: int, missing_count: int) -> float:
    """Estimate detection power for TREND/SEASONAL from (n_rows, missing_count)."""
    if n_rows < 100 or missing_count < 15:
        return 0.10
    if missing_count >= 90:
        return 0.95
    if n_rows >= 1000 and missing_count >= 80:
        return 0.90
    if n_rows >= 200 and missing_count >= 40:
        return 0.85
    return 0.50
