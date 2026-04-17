from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy import stats

from feature_stages.stage_03_task1c_temporal import (
    DROPPED_AFTER_FEEDBACK,
    FINAL_CLASSIFIER_FEATURES,
    add_task1c_temporal_features,
)


INPUT_PATH = Path("data/5daily_features.csv")
FALLBACK_INPUT_PATH = Path("data/4daily_imputed_advanced.csv")
OUTPUT_PATH = Path("output/next_day_feature_correlations.csv")
OUTPUT_TOP_PATH = Path("output/next_day_feature_correlations_top20.csv")
SPLIT_DATE = pd.Timestamp("2014-04-30")

EXCLUDE_COLS = {
    "id",
    "date",
    "target_date",
    "mood_next",
    "mood_next_class",
    "set",
    "gap_to_target",
}


def augment_generated_features(df: pd.DataFrame) -> pd.DataFrame:
    """Recreate the legacy/exploratory features that were generated in earlier iterations.

    The goal here is not to endorse all of them for the final model, but to
    compare every feature family we created over the course of the project
    against the true next-day target.
    """

    out = df.sort_values(["id", "date"]).copy()
    grouped = out.groupby("id", group_keys=False)

    out["prev_date"] = grouped["date"].shift(1)
    out["prev2_date"] = grouped["date"].shift(2)
    gap1 = (out["date"] - out["prev_date"]).dt.days
    gap2 = (out["prev_date"] - out["prev2_date"]).dt.days

    # Legacy Task 1C variants.
    out["entertainment_total"] = out["appCat.entertainment"] + out["appCat.game"]
    out["circumplex.valence_lag1"] = grouped["circumplex.valence"].shift(1)
    out.loc[gap1 != 1, "circumplex.valence_lag1"] = pd.NA
    out["activity_lag1"] = grouped["activity"].shift(1)
    out.loc[gap1 != 1, "activity_lag1"] = pd.NA

    # Legacy delta / missingness / personalized features from the older final-prep script.
    out["valence_delta1"] = out["circumplex.valence"] - grouped["circumplex.valence"].shift(1)
    out["activity_delta1"] = out["activity"] - grouped["activity"].shift(1)
    out["screen_delta1"] = out["screen"] - grouped["screen"].shift(1)

    out["activity_missing"] = out["activity"].isna().astype(int)
    out["screen_missing"] = out["screen"].isna().astype(int)
    out["valence_missing"] = out["circumplex.valence"].isna().astype(int)

    def past_mean(series: pd.Series) -> pd.Series:
        return series.shift(1).expanding(min_periods=3).mean()

    def past_std(series: pd.Series) -> pd.Series:
        return series.shift(1).expanding(min_periods=5).std()

    out["mood_user_mean_past"] = grouped["mood"].transform(past_mean)
    out["valence_user_mean_past"] = grouped["circumplex.valence"].transform(past_mean)
    out["activity_user_mean_past"] = grouped["activity"].transform(past_mean)
    out["screen_user_mean_past"] = grouped["screen"].transform(past_mean)

    out["activity_dev_from_user_mean"] = out["activity"] - out["activity_user_mean_past"]
    out["screen_dev_from_user_mean"] = out["screen"] - out["screen_user_mean_past"]

    out["mood_z_from_user_mean"] = (
        (out["mood"] - out["mood_user_mean_past"]) / out["mood_user_std_past"]
    )

    return out.drop(columns=["prev_date", "prev2_date"])


def load_feature_table() -> pd.DataFrame:
    if INPUT_PATH.exists():
        df = pd.read_csv(INPUT_PATH, parse_dates=["date", "target_date"])
    else:
        df = pd.read_csv(FALLBACK_INPUT_PATH, parse_dates=["date"])
        df = add_task1c_temporal_features(df)

    if "target_date" not in df.columns or "mood_next" not in df.columns:
        df = add_task1c_temporal_features(df)

    df = augment_generated_features(df)
    df = df.dropna(subset=["mood_next"]).copy()
    df = df[df["gap_to_target"] == 1].copy()
    df["set"] = df["target_date"].le(SPLIT_DATE).map({True: "train", False: "test"})
    return df.sort_values(["id", "date"]).reset_index(drop=True)


def candidate_features(df: pd.DataFrame) -> list[str]:
    features = []
    for col in df.columns:
        if col in EXCLUDE_COLS:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        features.append(col)
    return features


def safe_spearman(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    pair = pd.concat([x, y], axis=1).apply(pd.to_numeric, errors="coerce").dropna()
    n = len(pair)
    if n < 3:
        return float("nan"), float("nan"), n
    if pair.iloc[:, 0].nunique(dropna=True) < 2 or pair.iloc[:, 1].nunique(dropna=True) < 2:
        return float("nan"), float("nan"), n
    r, p = stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
    return float(r), float(p), n


def build_correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    train_df = df[df["set"] == "train"].copy()
    all_df = df.copy()
    legacy_only = {
        "entertainment_total",
        "circumplex.valence_lag1",
        "activity_lag1",
        "valence_delta1",
        "activity_delta1",
        "screen_delta1",
        "activity_missing",
        "screen_missing",
        "valence_missing",
        "mood_user_mean_past",
        "valence_user_mean_past",
        "activity_user_mean_past",
        "screen_user_mean_past",
        "activity_dev_from_user_mean",
        "screen_dev_from_user_mean",
        "mood_z_from_user_mean",
    }

    for col in candidate_features(df):
        r_train, p_train, n_train = safe_spearman(train_df[col], train_df["mood_next"])
        r_all, p_all, n_all = safe_spearman(all_df[col], all_df["mood_next"])
        if col in FINAL_CLASSIFIER_FEATURES:
            generation_status = "final_current"
        elif col in legacy_only or col in DROPPED_AFTER_FEEDBACK:
            generation_status = "legacy_or_dropped"
        else:
            generation_status = "other_generated"
        rows.append(
            {
                "feature": col,
                "generation_status": generation_status,
                "in_final_classifier": col in FINAL_CLASSIFIER_FEATURES,
                "dropped_note": DROPPED_AFTER_FEEDBACK.get(col, ""),
                "non_missing_train": int(train_df[col].notna().sum()),
                "non_missing_all": int(all_df[col].notna().sum()),
                "spearman_r_train": r_train,
                "p_value_train": p_train,
                "n_pairs_train": n_train,
                "abs_r_train": abs(r_train) if pd.notna(r_train) else float("nan"),
                "spearman_r_all": r_all,
                "p_value_all": p_all,
                "n_pairs_all": n_all,
                "abs_r_all": abs(r_all) if pd.notna(r_all) else float("nan"),
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values(
        ["in_final_classifier", "abs_r_train", "feature"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def main() -> None:
    df = load_feature_table()
    results = build_correlation_table(df)
    results.to_csv(OUTPUT_PATH, index=False)

    top20 = (
        results.sort_values("abs_r_train", ascending=False)
        .head(20)
        .copy()
    )
    top20.to_csv(OUTPUT_TOP_PATH, index=False)

    print(f"Saved full table: {OUTPUT_PATH}")
    print(f"Saved top-20 table: {OUTPUT_TOP_PATH}")
    print()
    print(f"Rows used (true next-day only): {len(df)}")
    print(f"Train/Test rows: {(df['set'] == 'train').sum()} / {(df['set'] == 'test').sum()}")
    print()
    print("Top 20 features by |Spearman r| with next-day mood on the training period:")
    display_cols = [
        "feature",
        "generation_status",
        "in_final_classifier",
        "spearman_r_train",
        "p_value_train",
        "n_pairs_train",
        "dropped_note",
    ]
    print(top20[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
