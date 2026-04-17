"""Prepare standardized daily inputs for the LSTM classification/regression work.

This script builds a sequence-model dataset from the cleaned daily table rather
than from the RF feature table. The result is appropriate for:

- LSTM classification: use `mood_next_class` as the target
- LSTM regression: use `mood_next` as the target

The standardized inputs are saved in separate files for:

- overall train-only standardization
- per-person train-only standardization

Why a separate dataset?
-----------------------
Sequence models should consume the raw daily measurements, not the RF's
hand-crafted lag/rolling columns. The train/test split and target definition
still match the next-day prediction task, but the input representation is
different.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from feature_stages.lstm_standardization import (
    DEFAULT_LSTM_FEATURES,
    save_standardized_lstm_dataset,
)


INPUT_PATH = Path("data/4daily_imputed_advanced.csv")
OUTPUT_OVERALL_PATH = Path("data/8lstm_sequence_dataset_standardized_overall.csv")
OUTPUT_PER_PERSON_PATH = Path("data/8lstm_sequence_dataset_standardized_per_person.csv")
SPLIT_DATE = pd.Timestamp("2014-04-30")


def build_lstm_base_dataset() -> pd.DataFrame:
    """Build the raw daily table with a true next-day target and train/test split."""

    df = pd.read_csv(INPUT_PATH, parse_dates=["date"]).sort_values(["id", "date"]).copy()

    grouped = df.groupby("id", group_keys=False)
    df["target_date"] = grouped["date"].shift(-1)
    df["mood_next"] = grouped["mood"].shift(-1)
    df["gap_to_target"] = (df["target_date"] - df["date"]).dt.days

    # Sequence models should still predict only true next-day observations.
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

    # Keep the raw LSTM inputs and the target metadata together.
    keep_cols = [
        "id",
        "date",
        "target_date",
        "set",
        "mood_next",
        "mood_next_class",
        "gap_to_target",
    ] + DEFAULT_LSTM_FEATURES
    return df[keep_cols].copy()


def main() -> None:
    base_df = build_lstm_base_dataset()
    base_path = Path("data/8lstm_sequence_dataset_raw.csv")
    base_df.to_csv(base_path, index=False)

    overall_df, overall_spec = save_standardized_lstm_dataset(
        input_path=base_path,
        output_path=OUTPUT_OVERALL_PATH,
        features=DEFAULT_LSTM_FEATURES,
        method="overall",
    )
    per_person_df, per_person_spec = save_standardized_lstm_dataset(
        input_path=base_path,
        output_path=OUTPUT_PER_PERSON_PATH,
        features=DEFAULT_LSTM_FEATURES,
        method="per_person",
    )

    print(f"Saved raw LSTM dataset: {base_path}")
    print(f"Saved overall-standardized LSTM dataset: {OUTPUT_OVERALL_PATH}")
    print(f"Saved per-person-standardized LSTM dataset: {OUTPUT_PER_PERSON_PATH}")
    print()
    print(f"Rows: {len(base_df)}")
    print(f"Train/Test rows: {(base_df['set'] == 'train').sum()} / {(base_df['set'] == 'test').sum()}")
    print(f"Input features: {len(DEFAULT_LSTM_FEATURES)}")
    print("Features:")
    for feature in DEFAULT_LSTM_FEATURES:
        print(f" - {feature}")
    print()
    print("Scaled columns written:")
    print(", ".join(overall_spec.scaled_features))
    print()
    print(
        "Use the same standardized input dataset for temporal regression, "
        "but switch the target from `mood_next_class` to `mood_next`."
    )


if __name__ == "__main__":
    main()
