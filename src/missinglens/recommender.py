"""Data-driven recommendation rules for missing data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from missinglens.config import DEFAULT_CONFIG, ThresholdConfig, estimate_detection_power


@dataclass(frozen=True)
class Recommendation:
    """Actionable imputation or handling recommendation for one column."""

    method: str
    confidence: str  # low | medium | high
    reason: str
    drivers: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Rule:
    """Declarative rule mapping column characteristics to a recommendation."""

    name: str
    predicate: Callable[[dict], bool]
    method: str
    confidence: str
    reason_template: str


def _format_drivers(drivers: list[str]) -> str:
    return ", ".join(drivers[:3]) if drivers else "other observed columns"


RULES: tuple[Rule, ...] = (
    Rule(
        name="no_missing",
        predicate=lambda ctx: ctx["missing_pct"] == 0.0,
        method="none",
        confidence="high",
        reason_template="Column has no missing values.",
    ),
    Rule(
        name="exact_comissing_categorical",
        predicate=lambda ctx: (
            ctx["dtype_class"] == "categorical"
            and ctx["is_exact_comissing"]
            and not (ctx["has_time_col"] and ctx["pattern"] == "BLOCK")
        ),
        method="recode_not_applicable",
        confidence="medium",
        reason_template=(
            "Categorical column is missing on the exact same rows as {partners_str}; "
            "likely structural 'Not applicable'. Recode NA to 'None/Not applicable' "
            "(domain knowledge needed to confirm)."
        ),
    ),
    Rule(
        name="exact_comissing_numeric",
        predicate=lambda ctx: (
            ctx["dtype_class"] == "numeric"
            and ctx["is_exact_comissing"]
            and not (ctx["has_time_col"] and ctx["pattern"] == "BLOCK")
        ),
        method="flag_only",
        confidence="medium",
        reason_template=(
            "Numeric column is missing on the exact same rows as {partners_str}; "
            "the value probably does not exist. Flag only, do not impute "
            "(domain knowledge needed to confirm)."
        ),
    ),
    Rule(
        name="structural_not_applicable",
        predicate=lambda ctx: (
            ctx["dtype_class"] == "categorical"
            and ctx["missing_pct"] > ctx["drop_threshold_pct"]
            and (ctx["pattern"] in ("MAR", "CO-MISSING") or len(ctx["drivers"]) > 0)
        ),
        method="recode_not_applicable",
        confidence="medium",
        reason_template=(
            "High missingness ({missing_pct:.1f}%) in categorical column explained by "
            "{drivers_str} ({pattern}); likely structural 'Not applicable'. Recode NA to "
            "'None/Not applicable' (domain knowledge needed to confirm)."
        ),
    ),
    Rule(
        name="drop_high_missing_categorical",
        predicate=lambda ctx: (
            ctx["dtype_class"] == "categorical"
            and ctx["missing_pct"] > ctx["drop_threshold_pct"]
        ),
        method="drop_column",
        confidence="high",
        reason_template=(
            "More than {drop_threshold_pct:.0f}% ({missing_pct:.1f}%) of values are missing; "
            "imputation would be unreliable. Note: missingness may be structural "
            "('Not applicable') and needs domain confirmation."
        ),
    ),
    Rule(
        name="drop_high_missing",
        predicate=lambda ctx: ctx["missing_pct"] > ctx["drop_threshold_pct"],
        method="drop_column",
        confidence="high",
        reason_template=(
            "More than {drop_threshold_pct:.0f}% ({missing_pct:.1f}%) of values are missing; "
            "imputation would be unreliable."
        ),
    ),
    Rule(
        name="non_imputable_dtype",
        predicate=lambda ctx: ctx["dtype_class"] in ("datetime", "text/id"),
        method="do_not_impute",
        confidence="high",
        reason_template=(
            "Column dtype is '{dtype_class}'; fabricating timestamps, IDs, or free text "
            "introduces artificial records."
        ),
    ),
    Rule(
        name="suspected_mnar",
        predicate=lambda ctx: ctx["pattern"] == "MNAR",
        method="flag_and_impute",
        confidence="medium",
        reason_template=(
            "Suspected MNAR missingness: add a '<col>_was_missing' indicator flag before "
            "imputing so downstream models retain the missingness signal."
        ),
    ),
    Rule(
        name="block_time_series",
        predicate=lambda ctx: ctx["pattern"] == "BLOCK" and ctx["dtype_class"] == "numeric",
        method="interpolate_short_flag_long",
        confidence="medium",
        reason_template=(
            "Contiguous block gaps detected; interpolate short gaps and flag long outages."
        ),
    ),
    Rule(
        name="numeric_trend_or_seasonal",
        predicate=lambda ctx: (
            ctx["dtype_class"] == "numeric"
            and ctx["pattern"] in ("TREND", "SEASONAL")
        ),
        method="interpolate",
        confidence="high",
        reason_template=(
            "Numeric column exhibits {pattern} missingness over time/order; "
            "time-aware interpolation preserves local trajectory."
        ),
    ),
    Rule(
        name="numeric_mar",
        predicate=lambda ctx: ctx["dtype_class"] == "numeric" and ctx["pattern"] == "MAR",
        method="knn",
        confidence="high",
        reason_template=(
            "Numeric column is MAR driven by {drivers_str}; KNN imputation leverages "
            "these correlated predictors."
        ),
    ),
    Rule(
        name="numeric_comissing",
        predicate=lambda ctx: ctx["dtype_class"] == "numeric" and ctx["pattern"] == "CO-MISSING",
        method="iterative",
        confidence="medium",
        reason_template=(
            "Numeric column is co-missing with other columns; iterative multivariate "
            "imputation models joint relationships."
        ),
    ),
    Rule(
        name="numeric_mcar_symmetric",
        predicate=lambda ctx: ctx["dtype_class"] == "numeric" and ctx["is_symmetric"],
        method="mean",
        confidence="high",
        reason_template=(
            "Numeric column is MCAR and roughly symmetric; mean imputation is unbiased."
        ),
    ),
    Rule(
        name="numeric_mcar_skewed",
        predicate=lambda ctx: ctx["dtype_class"] == "numeric",
        method="median",
        confidence="high",
        reason_template=(
            "Numeric column is MCAR and skewed; median imputation is robust to outliers."
        ),
    ),
    Rule(
        name="categorical_informative",
        predicate=lambda ctx: (
            ctx["dtype_class"] in ("categorical", "boolean")
            and ctx["pattern"] in ("MAR", "TREND", "SEASONAL", "BLOCK", "CO-MISSING")
        ),
        method="unknown_category",
        confidence="medium",
        reason_template=(
            "Informative ({pattern}) missingness in {dtype_class} column; "
            "assigning 'Unknown' preserves the missingness signal."
        ),
    ),
    Rule(
        name="categorical_mcar",
        predicate=lambda ctx: ctx["dtype_class"] in ("categorical", "boolean"),
        method="mode",
        confidence="high",
        reason_template=(
            "{dtype_class} column is MCAR; mode imputation fills with the most frequent value."
        ),
    ),
)


def recommend(
    dtype_class: str,
    missing_pct: float,
    pattern: str,
    drivers: list[str],
    has_time_col: bool,
    is_symmetric: bool = False,
    missing_count: int | None = None,
    total_count: int | None = None,
    is_exact_comissing: bool = False,
    partners: list[str] | None = None,
    config: ThresholdConfig = DEFAULT_CONFIG,
) -> Recommendation:
    """Evaluate the declarative RULES table and return the first matching Recommendation."""
    ctx = {
        "dtype_class": dtype_class,
        "missing_pct": missing_pct,
        "pattern": pattern,
        "drivers": drivers,
        "drivers_str": _format_drivers(drivers),
        "partners_str": _format_drivers(partners or []),
        "has_time_col": has_time_col,
        "is_symmetric": is_symmetric,
        "is_exact_comissing": is_exact_comissing,
        "drop_threshold_pct": config.drop_threshold_pct,
    }
    low_power = (
        pattern == "insufficient data"
        or (
            missing_count is not None
            and total_count is not None
            and estimate_detection_power(total_count, missing_count) < 0.80
            and missing_pct <= config.drop_threshold_pct
        )
    )
    for rule in RULES:
        if rule.predicate(ctx):
            is_downgraded = low_power and (
                rule.method not in ("none", "do_not_impute") or pattern == "insufficient data"
            )
            conf = "low" if is_downgraded else rule.confidence
            reason = rule.reason_template.format(**ctx)
            if low_power and rule.method not in ("none", "do_not_impute"):
                reason += f" (Low-power regime: only {missing_count} missing values.)"
            return Recommendation(
                method=rule.method,
                confidence=conf,
                reason=reason,
                drivers=list(drivers),
            )
    return Recommendation(
        method="do_not_impute",
        confidence="low",
        reason="No matching rule; leaving column unchanged.",
        drivers=list(drivers),
    )
