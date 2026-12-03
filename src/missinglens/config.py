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


# End-to-end min(TREND, SEASONAL) recall lookup: (n_rows, missing_count, power)
POWER_TABLE: tuple[tuple[int, int, float], ...] = (
    (10000, 1000, 1.00),
    (10000, 200, 0.60),
    (1000, 100, 0.88),
    (1000, 50, 0.36),
    (1000, 20, 0.06),
    (200, 40, 0.88),
    (200, 20, 0.32),
)


def estimate_detection_power(n_rows: int, missing_count: int) -> float:
    """Estimate end-to-end detection power for TREND/SEASONAL from (n_rows, missing_count)."""
    if n_rows < 100 or missing_count < 15:
        return 0.10
    if n_rows >= 10000:
        return 1.00 if missing_count >= 500 else 0.60
    if n_rows >= 1000:
        return 0.88 if missing_count >= 90 else 0.36
    return 0.88 if missing_count >= 40 else 0.32
