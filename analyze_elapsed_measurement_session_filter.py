from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from feature_stages.stage_01_post_pivot import APP_COLUMNS, add_post_pivot_features
from feature_stages.stage_03_task1c_temporal import (
    FINAL_CLASSIFIER_FEATURES,
    add_task1c_temporal_features,
)


RAW_PATH = Path("data/dataset_mood_smartphone.csv")
OUTPUT_SUMMARY_PATH = Path("output/elapsed_measurement_session_filter_summary.csv")
OUTPUT_BY_CATEGORY_PATH = Path("output/elapsed_measurement_session_filter_by_category.csv")
OUTPUT_FILTERED_DATASET_PATH = Path("data/6final_classification_dataset_elapsed_time_filter.csv")
SPLIT_DATE = pd.Timestamp("2014-04-30")
SCREEN_MIN = 600

VARS_MEAN = [
    "mood",
    "circumplex.arousal",
    "circumplex.valence",
    "activity",
]
VARS_SUM = [
    "screen",
    *APP_COLUMNS,
]
VARS_COUNT = [
    "call",
    "sms",
]
VARS_INTERPOLATE = [
    "circumplex.arousal",
    "circumplex.valence",
    "activity",
    "screen",
    *APP_COLUMNS,
]

VALID_RANGES = {
    "mood": (1, 10),
    "circumplex.arousal": (-2, 2),
    "circumplex.valence": (-2, 2),
    "activity": (0, 1),
    "screen": (0, None),
    "call": (1, 1),
    "sms": (1, 1),
    "appCat.builtin": (0, None),
    "appCat.communication": (0, None),
    "appCat.entertainment": (0, None),
    "appCat.finance": (0, None),
    "appCat.game": (0, None),
    "appCat.office": (0, None),
    "appCat.other": (0, None),
    "appCat.social": (0, None),
    "appCat.travel": (0, None),
    "appCat.unknown": (0, None),
    "appCat.utilities": (0, None),
    "appCat.weather": (0, None),
}


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "rf",
                RandomForestClassifier(
                    random_state=42,
                    class_weight="balanced",
                    n_estimators=400,
                    max_depth=10,
                    min_samples_leaf=2,
                    n_jobs=1,
                ),
            ),
        ]
    )


def pivot_group(df: pd.DataFrame, variables: list[str], agg_func: str) -> pd.DataFrame:
    sub = df[df["variable"].isin(variables)]
    if agg_func == "count":
        return (
            sub.groupby(["id", "date", "variable"])
            .size()
            .unstack("variable")
            .reset_index()
        )
    return (
        sub.groupby(["id", "date", "variable"])["value"]
        .agg(agg_func)
        .unstack("variable")
        .reset_index()
    )


def clean_raw_long(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    out["time"] = pd.to_datetime(out["time"])
    out["date"] = out["time"].dt.normalize()
    out = out.dropna(subset=["value"]).copy()

    keep_mask = pd.Series(True, index=out.index)
    for var, (lo, hi) in VALID_RANGES.items():
        submask = out["variable"] == var
        if lo is not None:
            keep_mask &= ~(submask & (out["value"] < lo))
        if hi is not None:
            keep_mask &= ~(submask & (out["value"] > hi))
    out = out[keep_mask].copy()

    out = out.drop_duplicates(subset=["id", "time", "variable", "value"])
    out = (
        out.groupby(["id", "time", "variable"], as_index=False)["value"]
        .mean()
    )
    out["date"] = pd.to_datetime(out["time"]).dt.normalize()
    return out


def apply_elapsed_measurement_filter(raw_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    measurement_times = (
        raw_clean[["id", "time"]]
        .drop_duplicates()
        .sort_values(["id", "time"])
        .copy()
    )
    measurement_times["seconds_since_prev_measurement"] = (
        measurement_times.groupby("id")["time"].diff().dt.total_seconds()
    )

    daily_screen = (
        raw_clean[raw_clean["variable"] == "screen"]
        .groupby(["id", "date"])["value"]
        .sum()
    )

    filtered = raw_clean.copy()
    rows = []
    for cat in APP_COLUMNS:
        cat_df = filtered[filtered["variable"] == cat].copy()
        cat_df["raw_index"] = cat_df.index
        cat_df = cat_df.merge(
            measurement_times,
            on=["id", "time"],
            how="left",
        )
        cat_df["daily_screen"] = cat_df.apply(
            lambda r: daily_screen.get((r["id"], r["date"]), 0),
            axis=1,
        )
        suspicious = (
            cat_df["seconds_since_prev_measurement"].notna()
            & (cat_df["value"] > cat_df["seconds_since_prev_measurement"])
            & (cat_df["daily_screen"] < SCREEN_MIN)
        )
        rows.append(
            {
                "variable": cat,
                "flagged_sessions": int(suspicious.sum()),
                "mean_value_flagged": cat_df.loc[suspicious, "value"].mean(),
                "mean_elapsed_seconds": cat_df.loc[suspicious, "seconds_since_prev_measurement"].mean(),
            }
        )
        filtered = filtered.drop(cat_df.loc[suspicious, "raw_index"])

    return filtered, pd.DataFrame(rows)


def build_daily_panel(raw_clean: pd.DataFrame) -> pd.DataFrame:
    daily = (
        pivot_group(raw_clean, VARS_MEAN, "mean")
        .merge(pivot_group(raw_clean, VARS_SUM, "sum"), on=["id", "date"], how="outer")
        .merge(pivot_group(raw_clean, VARS_COUNT, "count"), on=["id", "date"], how="outer")
    )
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values(["id", "date"]).reset_index(drop=True)
    daily = add_post_pivot_features(daily, raw_long=raw_clean)

    for var in ["call", "sms"]:
        if var in daily.columns:
            daily[var] = daily[var].fillna(0)

    active = daily["mood"].notna() | daily["screen"].notna()
    for var in VARS_SUM:
        if var in daily.columns:
            daily.loc[active & daily[var].isna(), var] = 0

    daily = daily.dropna(subset=["mood"]).copy()
    for _, group_idx in daily.groupby("id").groups.items():
        for var in VARS_INTERPOLATE:
            daily.loc[group_idx, var] = (
                daily.loc[group_idx, var]
                .interpolate(method="linear", limit=2, limit_direction="forward")
            )
    return daily


def build_final_dataset_from_daily(daily: pd.DataFrame) -> pd.DataFrame:
    out = add_task1c_temporal_features(daily)
    out = out.dropna(subset=["mood_next"]).copy()
    out = out[out["gap_to_target"] == 1].copy()

    train_mask = out["target_date"] <= SPLIT_DATE
    p33 = out.loc[train_mask, "mood_next"].quantile(1 / 3)
    p67 = out.loc[train_mask, "mood_next"].quantile(2 / 3)

    def bin_mood(value: float) -> str:
        if value <= p33:
            return "low"
        if value <= p67:
            return "medium"
        return "high"

    out["mood_next_class"] = out["mood_next"].apply(bin_mood)
    out["set"] = out["target_date"].le(SPLIT_DATE).map({True: "train", False: "test"})

    keep_cols = [
        "id",
        "date",
        "target_date",
        "set",
        "mood_next",
        "mood_next_class",
        "gap_to_target",
    ] + FINAL_CLASSIFIER_FEATURES
    return out[keep_cols].copy()


def score_dataset(df: pd.DataFrame) -> float:
    train_mask = df["set"] == "train"
    test_mask = df["set"] == "test"
    X_train = df.loc[train_mask, FINAL_CLASSIFIER_FEATURES].apply(pd.to_numeric, errors="coerce")
    X_test = df.loc[test_mask, FINAL_CLASSIFIER_FEATURES].apply(pd.to_numeric, errors="coerce")
    pipe = make_pipeline()
    pipe.fit(X_train, df.loc[train_mask, "mood_next_class"])
    pred = pipe.predict(X_test)
    return f1_score(df.loc[test_mask, "mood_next_class"], pred, average="weighted")


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    raw_clean = clean_raw_long(raw)
    filtered_raw, by_cat = apply_elapsed_measurement_filter(raw_clean)

    baseline_daily = build_daily_panel(raw_clean)
    filtered_daily = build_daily_panel(filtered_raw)

    baseline_final = build_final_dataset_from_daily(baseline_daily)
    filtered_final = build_final_dataset_from_daily(filtered_daily)
    filtered_final.to_csv(OUTPUT_FILTERED_DATASET_PATH, index=False)

    baseline_f1 = score_dataset(baseline_final)
    filtered_f1 = score_dataset(filtered_final)

    baseline_app_rows = raw_clean["variable"].isin(APP_COLUMNS).sum()
    filtered_app_rows = filtered_raw["variable"].isin(APP_COLUMNS).sum()
    flagged_rows = baseline_app_rows - filtered_app_rows

    flagged_days = (
        raw_clean.loc[
            raw_clean.index.difference(filtered_raw.index.intersection(raw_clean.index)),
            ["id", "date"],
        ]
        .drop_duplicates()
    )

    summary = pd.DataFrame(
        [
            {
                "metric": "app_session_rows_before",
                "value": int(baseline_app_rows),
            },
            {
                "metric": "app_session_rows_after",
                "value": int(filtered_app_rows),
            },
            {
                "metric": "flagged_sessions_removed",
                "value": int(flagged_rows),
            },
            {
                "metric": "user_days_affected",
                "value": int(len(flagged_days)),
            },
            {
                "metric": "baseline_final_rows",
                "value": int(len(baseline_final)),
            },
            {
                "metric": "filtered_final_rows",
                "value": int(len(filtered_final)),
            },
            {
                "metric": "baseline_weighted_f1",
                "value": round(baseline_f1, 3),
            },
            {
                "metric": "filtered_weighted_f1",
                "value": round(filtered_f1, 3),
            },
            {
                "metric": "delta_weighted_f1",
                "value": round(filtered_f1 - baseline_f1, 3),
            },
        ]
    )

    by_cat = by_cat.sort_values("flagged_sessions", ascending=False).reset_index(drop=True)
    summary.to_csv(OUTPUT_SUMMARY_PATH, index=False)
    by_cat.to_csv(OUTPUT_BY_CATEGORY_PATH, index=False)

    print(f"Saved summary: {OUTPUT_SUMMARY_PATH}")
    print(f"Saved by-category counts: {OUTPUT_BY_CATEGORY_PATH}")
    print(f"Saved filtered final dataset: {OUTPUT_FILTERED_DATASET_PATH}")
    print()
    print(summary.to_string(index=False))
    print()
    print("Flagged sessions by category:")
    print(by_cat.to_string(index=False))


if __name__ == "__main__":
    main()
