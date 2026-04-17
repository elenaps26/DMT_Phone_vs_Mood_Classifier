from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline


BASE_DATA_PATH = Path("data/6final_classification_dataset.csv")
SOURCE_PATH = Path("data/4daily_imputed_advanced.csv")
OUTPUT_DATA_PATH = Path("data/6final_classification_dataset_gapaware_rolling.csv")
OUTPUT_SUMMARY_PATH = Path("output/gap_aware_rolling_comparison.csv")


BASE_19 = [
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
    "valence_delta1",
    "activity_delta1",
    "high_activity_day",
]

BEST_NONPERSONAL_21 = BASE_19 + [
    "valence_dev_from_user_mean",
    "screen_delta1",
]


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


def build_gap_aware_rollings(source: pd.DataFrame) -> pd.DataFrame:
    out = []
    for user_id, group in source.sort_values(["id", "date"]).groupby("id"):
        group = group.sort_values("date").copy()
        full_index = pd.date_range(group["date"].min(), group["date"].max(), freq="D")
        expanded = (
            group.set_index("date")
            .reindex(full_index)
            .rename_axis("date")
            .reset_index()
        )
        expanded["id"] = user_id

        expanded["mood_roll5_mean_gapaware"] = (
            expanded["mood"].shift(1).rolling(window=5, min_periods=2).mean()
        )
        expanded["mood_roll5_std_gapaware"] = (
            expanded["mood"].shift(1).rolling(window=5, min_periods=2).std()
        )
        expanded["circumplex.valence_roll5_mean_gapaware"] = (
            expanded["circumplex.valence"].shift(1).rolling(window=5, min_periods=2).mean()
        )
        expanded["activity_roll5_mean_gapaware"] = (
            expanded["activity"].shift(1).rolling(window=5, min_periods=2).mean()
        )

        # Keep only dates that existed in the original observed user-day table.
        keep_dates = set(group["date"])
        expanded = expanded[expanded["date"].isin(keep_dates)][
            [
                "id",
                "date",
                "mood_roll5_mean_gapaware",
                "mood_roll5_std_gapaware",
                "circumplex.valence_roll5_mean_gapaware",
                "activity_roll5_mean_gapaware",
            ]
        ]
        out.append(expanded)

    return pd.concat(out, ignore_index=True)


def score_dataset(df: pd.DataFrame, features: list[str]) -> float:
    train_mask = df["set"] == "train"
    test_mask = df["set"] == "test"
    pipe = make_pipeline()
    pipe.fit(df.loc[train_mask, features], df.loc[train_mask, "mood_next_class"])
    pred = pipe.predict(df.loc[test_mask, features])
    return f1_score(df.loc[test_mask, "mood_next_class"], pred, average="weighted")


def main() -> None:
    base = pd.read_csv(BASE_DATA_PATH, parse_dates=["date", "target_date"])
    source = pd.read_csv(SOURCE_PATH, parse_dates=["date"])

    gap_rollings = build_gap_aware_rollings(source)
    merged = base.merge(gap_rollings, on=["id", "date"], how="left")

    gapaware = merged.copy()
    gapaware["mood_roll5_mean"] = gapaware["mood_roll5_mean_gapaware"]
    gapaware["mood_roll5_std"] = gapaware["mood_roll5_std_gapaware"]
    gapaware["circumplex.valence_roll5_mean"] = gapaware["circumplex.valence_roll5_mean_gapaware"]
    gapaware["activity_roll5_mean"] = gapaware["activity_roll5_mean_gapaware"]

    drop_cols = [
        "mood_roll5_mean_gapaware",
        "mood_roll5_std_gapaware",
        "circumplex.valence_roll5_mean_gapaware",
        "activity_roll5_mean_gapaware",
    ]
    gapaware = gapaware.drop(columns=drop_cols)
    gapaware.to_csv(OUTPUT_DATA_PATH, index=False)

    rolling_cols = [
        "mood_roll5_mean",
        "mood_roll5_std",
        "circumplex.valence_roll5_mean",
        "activity_roll5_mean",
    ]
    summary_rows = []

    for col in rolling_cols:
        summary_rows.append(
            {
                "type": "missingness",
                "configuration": "current",
                "feature_set": col,
                "value": round(base[col].isna().mean() * 100, 2),
            }
        )
        summary_rows.append(
            {
                "type": "missingness",
                "configuration": "gapaware",
                "feature_set": col,
                "value": round(gapaware[col].isna().mean() * 100, 2),
            }
        )

    feature_sets = {
        "full_30": [c for c in base.columns if c not in {"id", "date", "target_date", "set", "mood_next", "mood_next_class", "gap_to_target"}],
        "base_19": BASE_19,
        "best_nonpersonal_21": BEST_NONPERSONAL_21,
    }

    for name, features in feature_sets.items():
        summary_rows.append(
            {
                "type": "weighted_f1_test",
                "configuration": "current",
                "feature_set": name,
                "value": round(score_dataset(base, features), 3),
            }
        )
        summary_rows.append(
            {
                "type": "weighted_f1_test",
                "configuration": "gapaware",
                "feature_set": name,
                "value": round(score_dataset(gapaware, features), 3),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_SUMMARY_PATH, index=False)

    print(f"Saved gap-aware dataset: {OUTPUT_DATA_PATH}")
    print(f"Saved comparison summary: {OUTPUT_SUMMARY_PATH}")
    print()
    print("Rolling-feature missingness comparison (% NaN):")
    print(
        summary[summary["type"] == "missingness"]
        .pivot(index="feature_set", columns="configuration", values="value")
        .to_string()
    )
    print()
    print("RF weighted F1 comparison:")
    print(
        summary[summary["type"] == "weighted_f1_test"]
        .pivot(index="feature_set", columns="configuration", values="value")
        .to_string()
    )


if __name__ == "__main__":
    main()
