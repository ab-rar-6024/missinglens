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
