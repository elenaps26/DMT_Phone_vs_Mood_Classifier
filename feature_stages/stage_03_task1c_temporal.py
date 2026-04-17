"""Task 1C feature engineering for the final next-day classification table.

This stage should run on the cleaned one-row-per-user-day table *after*
imputation, because it creates temporal features and the next-day target.

The current "final" feature set follows the stronger `FINAL2` challenger that
performed best in the later RF comparison. In practice that means we now favor:

- strong mood history and user-baseline features
- raw valence plus rolling/user-baseline valence summaries
- broader behavior context such as `appCat.other` and `entertainment_total`
- the target day's weekend indicator (`target_is_weekend`)

The rolling features remain calendar-based and gap-aware: they use the
previous five calendar days on a full daily panel, rather than the previous
five observed rows. That is still the more defensible longitudinal setup.
"""

from __future__ import annotations

import pandas as pd


FINAL_CLASSIFIER_FEATURES = [
    "mood",
    "mood_roll5_mean",
    "mood_user_mean_past",
    "mood_lag1",
    "mood_lag2",
    "mood_roll5_std",
    "mood_user_std_past",
    "circumplex.valence",
    "circumplex.valence_roll5_mean",
    "valence_user_mean_past",
    "activity",
    "activity_user_mean_past",
    "screen",
    "app_diversity",
    "appCat.other",
    "entertainment_total",
    "appCat.office",
    "target_is_weekend",
]

DROPPED_AFTER_FEEDBACK = {
    "circumplex.valence_lag1": "Weaker than the retained valence summaries after the broader retest.",
    "activity_lag1": "Weaker than the retained activity baseline features after the broader retest.",
    "is_weekend": "Use the target day's weekend indicator instead.",
    "valence_delta1": "Weak incremental signal in the next-day frame.",
    "activity_delta1": "Weak incremental signal in the next-day frame.",
    "screen_delta1": "Weak incremental signal in the next-day frame.",
    "activity_missing": "Did not add value beyond the core predictors.",
    "screen_missing": "Constant after the current preprocessing.",
    "valence_missing": "Constant after the current preprocessing.",
    "activity_dev_from_user_mean": "Low signal and higher missingness.",
    "screen_dev_from_user_mean": "Low signal.",
    "circumplex.arousal": "Dropped in the next-day frame after retesting.",
    "mood_trend": "Useful descriptively, but weaker than the baseline history features.",
    "mood_within_day_std": "Did not outperform the stronger user-baseline features.",
    "mood_dev_from_user_mean": "Superseded by mood_user_mean_past in the stronger model.",
    "valence_dev_from_user_mean": "Superseded by valence_user_mean_past in the stronger model.",
    "activity_roll5_mean": "Superseded by activity_user_mean_past in the stronger model.",
    "appCat.entertainment": "Broader entertainment_total performed better in the challenger set.",
}


def _calendar_rollings(group: pd.DataFrame) -> pd.DataFrame:
    """Compute gap-aware rolling features on a full daily calendar."""

    group = group.sort_values("date").copy()
    full_dates = pd.date_range(group["date"].min(), group["date"].max(), freq="D")

    expanded = (
        group.set_index("date")
        .reindex(full_dates)
        .rename_axis("date")
        .reset_index()
    )
    expanded["id"] = group["id"].iloc[0]

    expanded["mood_roll5_mean"] = expanded["mood"].shift(1).rolling(window=5, min_periods=2).mean()
    expanded["mood_roll5_std"] = expanded["mood"].shift(1).rolling(window=5, min_periods=2).std()
    expanded["circumplex.valence_roll5_mean"] = (
        expanded["circumplex.valence"].shift(1).rolling(window=5, min_periods=2).mean()
    )
    expanded["activity_roll5_mean"] = (
        expanded["activity"].shift(1).rolling(window=5, min_periods=2).mean()
    )

    keep_cols = [
        "id",
        "date",
        "mood_roll5_mean",
        "mood_roll5_std",
        "circumplex.valence_roll5_mean",
        "activity_roll5_mean",
    ]
    return expanded.loc[expanded["date"].isin(group["date"]), keep_cols].reset_index(drop=True)


def _add_gap_aware_lags(out: pd.DataFrame) -> pd.DataFrame:
    out = out.sort_values(["id", "date"]).copy()
    grouped = out.groupby("id", group_keys=False)

    out["prev_date"] = grouped["date"].shift(1)
    out["prev2_date"] = grouped["date"].shift(2)

    out["mood_lag1"] = grouped["mood"].shift(1)
    out["mood_lag2"] = grouped["mood"].shift(2)

    gap1 = (out["date"] - out["prev_date"]).dt.days
    gap2 = (out["prev_date"] - out["prev2_date"]).dt.days

    out.loc[gap1 != 1, "mood_lag1"] = pd.NA
    out.loc[(gap1 != 1) | (gap2 != 1), "mood_lag2"] = pd.NA

    # Direction of change from the true previous day only.
    out["mood_trend"] = pd.NA
    valid_trend = out["mood"].notna() & out["mood_lag1"].notna()
    out.loc[valid_trend, "mood_trend"] = (
        out.loc[valid_trend, "mood"] - out.loc[valid_trend, "mood_lag1"]
    )

    return out.drop(columns=["prev_date", "prev2_date"])


def _add_user_relative_features(out: pd.DataFrame) -> pd.DataFrame:
    grouped = out.groupby("id", group_keys=False)

    def past_mean(series: pd.Series) -> pd.Series:
        return series.shift(1).expanding(min_periods=3).mean()

    def past_std(series: pd.Series) -> pd.Series:
        return series.shift(1).expanding(min_periods=5).std()

    out["mood_user_mean_past"] = grouped["mood"].transform(past_mean)
    out["mood_user_std_past"] = grouped["mood"].transform(past_std)
    out["valence_user_mean_past"] = grouped["circumplex.valence"].transform(past_mean)
    out["activity_user_mean_past"] = grouped["activity"].transform(past_mean)

    # These features retain person-specific context without using future rows.
    out["mood_dev_from_user_mean"] = out["mood"] - out["mood_user_mean_past"]
    out["valence_dev_from_user_mean"] = out["circumplex.valence"] - out["valence_user_mean_past"]

    return out


def add_target_columns(out: pd.DataFrame) -> pd.DataFrame:
    """Add the true next-day target columns after temporal features exist."""

    out = out.sort_values(["id", "date"]).copy()
    grouped = out.groupby("id", group_keys=False)

    out["target_date"] = grouped["date"].shift(-1)
    out["mood_next"] = grouped["mood"].shift(-1)
    out["gap_to_target"] = (out["target_date"] - out["date"]).dt.days
    out["target_is_weekend"] = out["target_date"].dt.weekday.isin([5, 6]).astype("Int64")

    return out


def add_task1c_temporal_features(daily_imputed: pd.DataFrame) -> pd.DataFrame:
    """Add the corrected Task 1C feature set to the cleaned daily panel."""

    required = [
        "id",
        "date",
        "mood",
        "mood_within_day_std",
        "circumplex.valence",
        "activity",
        "screen",
        "app_diversity",
        "appCat.entertainment",
        "appCat.game",
        "appCat.other",
        "appCat.office",
    ]
    missing = [col for col in required if col not in daily_imputed.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    out = daily_imputed.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["id", "date"])

    rolling = pd.concat(
        [_calendar_rollings(group) for _, group in out.groupby("id", sort=False)],
        ignore_index=True,
    )
    out = out.merge(rolling, on=["id", "date"], how="left")

    out = _add_gap_aware_lags(out)
    out = _add_user_relative_features(out)
    out["entertainment_total"] = out["appCat.entertainment"] + out["appCat.game"]
    out = add_target_columns(out)

    return out
