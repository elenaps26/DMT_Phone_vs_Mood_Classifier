"""Features to add immediately after the long-to-wide daily pivot.

This stage is the right place for variables that must reflect the *observed*
same-day records before later zero-filling or imputation changes their meaning.
That matters most for:

- `mood_within_day_std`: should come from the raw within-day mood entries, not
  from an already-imputed daily mood series.
- `app_diversity`: should count genuinely observed app-category use, not
  categories that became zero because of a later fill rule.

`is_weekend` is still added here because it is useful for descriptive analysis,
but the next-day classifier should later use `target_is_weekend` instead.
"""

from __future__ import annotations

import pandas as pd


APP_COLUMNS = [
    "appCat.builtin",
    "appCat.communication",
    "appCat.entertainment",
    "appCat.finance",
    "appCat.game",
    "appCat.office",
    "appCat.other",
    "appCat.social",
    "appCat.travel",
    "appCat.unknown",
    "appCat.utilities",
    "appCat.weather",
]

RECOMMENDED_POST_PIVOT_FEATURES = [
    "weekday_num",
    "mood_within_day_std",
    "app_diversity",
]

ANALYSIS_ONLY_POST_PIVOT_FEATURES = [
    "is_weekend",
    "phone_free_day",
]


def _require_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def _daily_mood_std_from_long(raw_long: pd.DataFrame) -> pd.DataFrame:
    """Aggregate within-day mood variability from the raw long table.

    Relevance:
    - Captures instability within the day rather than the average mood level.
    - The feedback you received flagged it as worth keeping for the classifier.
    - It must be built from the raw repeated mood records before daily
      imputation; otherwise it becomes an artifact of the fill method.
    """

    _require_columns(raw_long, ["id", "time", "variable", "value"])

    mood_rows = raw_long.loc[raw_long["variable"] == "mood", ["id", "time", "value"]].copy()
    mood_rows["time"] = pd.to_datetime(mood_rows["time"])
    mood_rows["date"] = mood_rows["time"].dt.normalize()

    counts = mood_rows.groupby(["id", "date"])["value"].transform("count")
    mood_rows["mood_within_day_std"] = mood_rows.groupby(["id", "date"])["value"].transform("std")
    mood_rows.loc[counts < 2, "mood_within_day_std"] = pd.NA

    return (
        mood_rows[["id", "date", "mood_within_day_std"]]
        .drop_duplicates(subset=["id", "date"])
        .reset_index(drop=True)
    )


def add_post_pivot_features(
    daily_wide: pd.DataFrame,
    raw_long: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add post-pivot features before any zero-fill or imputation.

    Parameters
    ----------
    daily_wide:
        One row per user-date after the long-to-wide daily pivot.
    raw_long:
        Optional raw long-format table. Provide it if you want this helper to
        recompute `mood_within_day_std` from the repeated mood entries.
    """

    _require_columns(daily_wide, ["id", "date", "screen", "call", "sms"] + APP_COLUMNS)

    out = daily_wide.copy()
    out["date"] = pd.to_datetime(out["date"])

    # Descriptive calendar context. Useful for tables/plots, but the final
    # next-day classifier should later switch from `is_weekend` to
    # `target_is_weekend`, because the target day matters more than "today".
    out["weekday_num"] = out["date"].dt.weekday
    out["is_weekend"] = out["weekday_num"].isin([5, 6]).astype(int)

    # Count the number of app categories with observed positive use.
    # This is more defensible before imputation, because later fills can turn
    # "unknown or missing" into apparent non-use.
    out["app_diversity"] = out[APP_COLUMNS].fillna(0).gt(0).sum(axis=1)

    # Conservative analysis-only flag. It is informative for EDA, but it is not
    # recommended for the final classifier because missing screen/app logging can
    # masquerade as a truly phone-free day.
    observed_usage = out[APP_COLUMNS + ["call", "sms", "screen"]]
    fully_observed = observed_usage.notna().all(axis=1)
    no_use = (
        out[APP_COLUMNS].fillna(0).eq(0).all(axis=1)
        & out["call"].fillna(0).eq(0)
        & out["sms"].fillna(0).eq(0)
        & out["screen"].fillna(0).eq(0)
    )
    out["phone_free_day"] = pd.NA
    out.loc[fully_observed, "phone_free_day"] = no_use.loc[fully_observed].astype(int)

    if raw_long is not None:
        mood_std = _daily_mood_std_from_long(raw_long)
        out = out.drop(columns=["mood_within_day_std"], errors="ignore").merge(
            mood_std,
            on=["id", "date"],
            how="left",
        )
    elif "mood_within_day_std" not in out.columns:
        # Leave the column explicit so later stages know it belongs here.
        out["mood_within_day_std"] = pd.NA

    return out

