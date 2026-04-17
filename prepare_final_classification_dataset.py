from pathlib import Path

import pandas as pd

from feature_stages.stage_03_task1c_temporal import (
    FINAL_CLASSIFIER_FEATURES,
    add_task1c_temporal_features,
)


INPUT_PATH = Path("data/4daily_imputed_advanced.csv")
OUTPUT_PATH = Path("data/6final_classification_dataset.csv")
SPLIT_DATE = pd.Timestamp("2014-04-30")


def build_final_dataset() -> pd.DataFrame:
    """Build the corrected next-day classification dataset from the shared stage helpers."""

    df = pd.read_csv(INPUT_PATH, parse_dates=["date"]).sort_values(["id", "date"])
    df = add_task1c_temporal_features(df)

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

    keep_cols = [
        "id",
        "date",
        "target_date",
        "set",
        "mood_next",
        "mood_next_class",
        "gap_to_target",
    ] + FINAL_CLASSIFIER_FEATURES

    final_df = df[keep_cols].copy()
    final_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved: {OUTPUT_PATH}")
    print(f"Input source: {INPUT_PATH}")
    print(f"Rows: {len(final_df)}")
    print(
        f"Train/Test: {(final_df['set'] == 'train').sum()} / "
        f"{(final_df['set'] == 'test').sum()}"
    )
    print(f"Features: {len(FINAL_CLASSIFIER_FEATURES)}")
    print("Feature list:")
    for feature in FINAL_CLASSIFIER_FEATURES:
        print(f" - {feature}")

    return final_df


if __name__ == "__main__":
    build_final_dataset()
