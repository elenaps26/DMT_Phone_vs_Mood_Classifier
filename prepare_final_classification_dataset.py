import pandas as pd


INPUT_PATH = "data/5daily_features.csv"
OUTPUT_PATH = "data/6final_classification_dataset.csv"
SPLIT_DATE = pd.Timestamp("2014-04-30")


BASE_FEATURES = [
    "mood",
    "mood_lag1",
    "mood_lag2",
    "mood_roll5_mean",
    "mood_roll5_std",
    "circumplex.valence",
    "circumplex.valence_lag1",
    "circumplex.valence_roll5_mean",
    "activity",
    "activity_lag1",
    "activity_roll5_mean",
    "screen",
    "app_diversity",
    "entertainment_total",
    "appCat.office",
    "is_weekend",
]


def add_safe_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["id", "date"]).copy()

    grouped = df.groupby("id", group_keys=False)

    # One-day change features often help more than raw levels alone.
    df["valence_delta1"] = df["circumplex.valence"] - grouped["circumplex.valence"].shift(1)
    df["activity_delta1"] = df["activity"] - grouped["activity"].shift(1)
    df["screen_delta1"] = df["screen"] - grouped["screen"].shift(1)

    # Missingness can itself be predictive in smartphone sensing data.
    df["activity_missing"] = df["activity"].isna().astype(int)
    df["screen_missing"] = df["screen"].isna().astype(int)
    df["valence_missing"] = df["circumplex.valence"].isna().astype(int)

    # User-centered deviations must use only past information to avoid leakage.
    def past_expanding_mean(series: pd.Series) -> pd.Series:
        return series.shift(1).expanding(min_periods=3).mean()

    def past_expanding_std(series: pd.Series) -> pd.Series:
        return series.shift(1).expanding(min_periods=5).std()

    df["mood_user_mean_past"] = grouped["mood"].transform(past_expanding_mean)
    df["mood_user_std_past"] = grouped["mood"].transform(past_expanding_std)
    df["valence_user_mean_past"] = grouped["circumplex.valence"].transform(past_expanding_mean)
    df["activity_user_mean_past"] = grouped["activity"].transform(past_expanding_mean)
    df["screen_user_mean_past"] = grouped["screen"].transform(past_expanding_mean)

    df["mood_dev_from_user_mean"] = df["mood"] - df["mood_user_mean_past"]
    df["valence_dev_from_user_mean"] = (
        df["circumplex.valence"] - df["valence_user_mean_past"]
    )
    df["activity_dev_from_user_mean"] = df["activity"] - df["activity_user_mean_past"]
    df["screen_dev_from_user_mean"] = df["screen"] - df["screen_user_mean_past"]

    # Relative-to-baseline mood can be informative when users differ strongly in baseline level.
    df["mood_z_from_user_mean"] = (
        (df["mood"] - df["mood_user_mean_past"]) / df["mood_user_std_past"]
    )

    # Rebuild high_activity_day from past data only.
    # This keeps the feature while avoiding future leakage from full-series thresholds.
    def past_expanding_q75(series: pd.Series) -> pd.Series:
        return series.shift(1).expanding(min_periods=7).quantile(0.75)

    df["activity_p75_past"] = grouped["activity"].transform(past_expanding_q75)
    df["high_activity_day"] = (
        df["activity"].notna() & df["activity_p75_past"].notna() & (df["activity"] >= df["activity_p75_past"])
    ).astype("Int64")
    df.loc[df["activity"].isna() | df["activity_p75_past"].isna(), "high_activity_day"] = pd.NA

    return df


def build_final_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH, parse_dates=["date"]).sort_values(["id", "date"])
    df = add_safe_engineered_features(df)

    df["target_date"] = df.groupby("id")["date"].shift(-1)
    df["mood_next"] = df.groupby("id")["mood"].shift(-1)
    df["gap_to_target"] = (df["target_date"] - df["date"]).dt.days

    # Keep only true next-day rows so the task matches the assignment exactly.
    df = df.dropna(subset=["mood_next"]).copy()
    df = df[df["gap_to_target"] == 1].copy()

    train_mask = df["target_date"] <= SPLIT_DATE
    p33 = df.loc[train_mask, "mood_next"].quantile(1 / 3)
    p67 = df.loc[train_mask, "mood_next"].quantile(2 / 3)

    def bin_mood(value: float) -> str:
        if value <= p33:
            return "low"
        if value <= p67:
            return "medium"
        return "high"

    df["mood_next_class"] = df["mood_next"].apply(bin_mood)
    df["set"] = df["target_date"].le(SPLIT_DATE).map({True: "train", False: "test"})

    final_features = BASE_FEATURES + [
        "valence_delta1",
        "activity_delta1",
        "screen_delta1",
        "activity_missing",
        "screen_missing",
        "valence_missing",
        "mood_user_mean_past",
        "mood_user_std_past",
        "mood_dev_from_user_mean",
        "mood_z_from_user_mean",
        "valence_dev_from_user_mean",
        "activity_dev_from_user_mean",
        "screen_dev_from_user_mean",
        "high_activity_day",
    ]

    keep_cols = [
        "id",
        "date",
        "target_date",
        "set",
        "mood_next",
        "mood_next_class",
        "gap_to_target",
    ] + final_features

    final_df = df[keep_cols].copy()
    final_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved: {OUTPUT_PATH}")
    print(f"Rows: {len(final_df)}")
    print(f"Train/Test: {(final_df['set'] == 'train').sum()} / {(final_df['set'] == 'test').sum()}")
    print(f"Features: {len(final_features)}")
    print("Feature list:")
    for feature in final_features:
        print(f" - {feature}")

    return final_df


if __name__ == "__main__":
    build_final_dataset()
