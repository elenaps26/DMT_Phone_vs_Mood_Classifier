"""Features to add after the advanced daily imputation step.

This stage is for variables that need a cleaned daily series before they are
meaningful. The main example is `high_activity_day`:

- it depends on the user's historical activity distribution,
- it should not be computed on a sparsely missing activity series,
- and it must be based on *past* activity only to avoid future leakage.

The latest feedback did not require `high_activity_day` in the corrected
19-feature classifier list, so this module keeps it separate and clearly
optional.
"""

from __future__ import annotations

import pandas as pd


OPTIONAL_POST_IMPUTATION_FEATURES = [
    "high_activity_day",
]


def add_post_imputation_features(
    daily_imputed: pd.DataFrame,
    min_history_days: int = 7,
    quantile: float = 0.75,
) -> pd.DataFrame:
    """Add optional post-imputation features.

    `high_activity_day` is defined relative to each user's *past* activity.
    This version is safer than a global threshold because it personalizes the
    flag and avoids future leakage.
    """

    if "activity" not in daily_imputed.columns:
        raise KeyError("Missing required column: 'activity'")

    out = daily_imputed.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["id", "date"])

    def past_quantile(series: pd.Series) -> pd.Series:
        return series.shift(1).expanding(min_periods=min_history_days).quantile(quantile)

    out["activity_q75_past"] = out.groupby("id")["activity"].transform(past_quantile)
    out["high_activity_day"] = pd.NA

    valid = out["activity"].notna() & out["activity_q75_past"].notna()
    out.loc[valid, "high_activity_day"] = (
        out.loc[valid, "activity"] > out.loc[valid, "activity_q75_past"]
    ).astype(int)

    return out.drop(columns=["activity_q75_past"])

