"""Apply missingness recommendations without mutating the input DataFrame."""

from __future__ import annotations

import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer

from missinglens.config import DEFAULT_CONFIG, ThresholdConfig
from missinglens.recommender import Recommendation


def apply_recommendations(
    df: pd.DataFrame,
    recommendations: dict[str, Recommendation],
    time_col: str | None = None,
    config: ThresholdConfig = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (df_clean, log) after applying recommendations. Never mutates `df`."""
    out = df.copy(deep=True)
    log: list[str] = []

    numeric_cols = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c])]

    for col, rec in recommendations.items():
        if col not in out.columns or rec.method in ("none", "do_not_impute"):
            continue

        if rec.method == "drop_column":
            out = out.drop(columns=[col])
            log.append(f"Dropped '{col}' ({rec.reason})")
            continue

        if rec.method == "mean":
            imp = SimpleImputer(strategy="mean")
            out[[col]] = imp.fit_transform(out[[col]])
            log.append(f"Imputed '{col}' with mean.")
        elif rec.method == "median":
            imp = SimpleImputer(strategy="median")
            out[[col]] = imp.fit_transform(out[[col]])
            log.append(f"Imputed '{col}' with median.")
        elif rec.method == "mode":
            imp = SimpleImputer(strategy="most_frequent")
            out[[col]] = imp.fit_transform(out[[col]])
            log.append(f"Imputed '{col}' with mode.")
        elif rec.method in ("unknown_category", "recode_not_applicable"):
            fill_val = "None/Not applicable" if rec.method == "recode_not_applicable" else "Unknown"
            if isinstance(out[col].dtype, pd.CategoricalDtype):
                if fill_val not in out[col].cat.categories:
                    out[col] = out[col].cat.add_categories([fill_val])
            out[col] = out[col].fillna(fill_val)
            log.append(f"Filled '{col}' missing values with '{fill_val}'.")
        elif rec.method in ("interpolate", "interpolate_short_flag_long"):
            limit = config.short_gap_limit if rec.method == "interpolate_short_flag_long" else None
            if rec.method == "interpolate_short_flag_long":
                out[f"{col}_was_missing"] = out[col].isna().astype(int)
            out[col] = out[col].interpolate(method="linear", limit=limit, limit_direction="both")
            if out[col].isna().any():
                imp = SimpleImputer(strategy="median")
                out[[col]] = imp.fit_transform(out[[col]])
            log.append(f"Interpolated '{col}' ({rec.method}).")
        elif rec.method == "knn":
            use_cols = [c for c in ([col] + rec.drivers) if c in numeric_cols]
            if len(use_cols) < 2:
                use_cols = numeric_cols
            if len(use_cols) >= 2:
                imp = KNNImputer(n_neighbors=5)
                imputed = imp.fit_transform(out[use_cols])
                out[col] = imputed[:, use_cols.index(col)]
                log.append(f"Imputed '{col}' with KNNImputer using {use_cols}.")
            else:
                imp = SimpleImputer(strategy="median")
                out[[col]] = imp.fit_transform(out[[col]])
                log.append(f"Imputed '{col}' with median fallback.")
        elif rec.method == "iterative":
            use_cols = numeric_cols if len(numeric_cols) >= 2 else [col]
            if len(use_cols) >= 2:
                imp = IterativeImputer(random_state=42, max_iter=10)
                imputed = imp.fit_transform(out[use_cols])
                out[col] = imputed[:, use_cols.index(col)]
                log.append(f"Imputed '{col}' with IterativeImputer.")
            else:
                imp = SimpleImputer(strategy="median")
                out[[col]] = imp.fit_transform(out[[col]])
                log.append(f"Imputed '{col}' with median fallback.")
        elif rec.method == "flag_only":
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
            log.append(f"Added '{col}_was_missing' flag without imputing '{col}'.")
        elif rec.method == "flag_and_impute":
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
            if pd.api.types.is_numeric_dtype(out[col]):
                imp = SimpleImputer(strategy="median")
                out[[col]] = imp.fit_transform(out[[col]])
            else:
                imp = SimpleImputer(strategy="most_frequent")
                out[[col]] = imp.fit_transform(out[[col]])
            log.append(f"Added '{col}_was_missing' flag and imputed '{col}'.")

    return out, log
