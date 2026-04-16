import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline


DATA_PATH = "data/6final_classification_dataset.csv"
RESULTS_PATH = "output/feature_selection_forward_results.csv"
BEST_FEATURES_PATH = "output/best_feature_set.txt"
BEST_DATASET_PATH = "data/7final_classification_best_features.csv"

# Start from the strongest, most interpretable core.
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
    "valence_delta1",
    "activity_delta1",
    "high_activity_day",
]


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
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


def rank_candidate_features(train_df: pd.DataFrame, excluded: set[str]) -> list[str]:
    candidates = [c for c in train_df.columns if c not in excluded]
    scored = []

    for feature in candidates:
        sub = train_df[[feature, "mood_next"]].dropna()
        if len(sub) < 30:
            continue
        r, _ = spearmanr(sub[feature], sub["mood_next"])
        scored.append((feature, abs(r), r))

    ranking = (
        pd.DataFrame(scored, columns=["feature", "abs_r", "r"])
        .sort_values(["abs_r", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )

    print("Candidate ranking by training Spearman with next-day mood:")
    print(ranking.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return ranking["feature"].tolist()


def evaluate_features(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
) -> tuple[float, float]:
    pipeline = make_pipeline()
    pipeline.fit(train_df[features], train_df["mood_next_class"])

    valid_pred = pipeline.predict(valid_df[features])
    test_pred = pipeline.predict(test_df[features])

    valid_f1 = f1_score(valid_df["mood_next_class"], valid_pred, average="weighted")
    test_f1 = f1_score(test_df["mood_next_class"], test_pred, average="weighted")
    return valid_f1, test_f1


def main() -> None:
    df = pd.read_csv(DATA_PATH, parse_dates=["date", "target_date"])

    train_all = df[df["set"] == "train"].sort_values(["target_date", "id"]).reset_index(drop=True)
    test_df = df[df["set"] == "test"].sort_values(["target_date", "id"]).reset_index(drop=True)

    # Keep the final test set untouched. Use the tail of the training period as validation.
    cutoff = train_all["target_date"].quantile(0.8)
    train_df = train_all[train_all["target_date"] <= cutoff].copy()
    valid_df = train_all[train_all["target_date"] > cutoff].copy()

    print(f"Train rows      : {len(train_df)}")
    print(f"Validation rows : {len(valid_df)}")
    print(f"Test rows       : {len(test_df)}")
    print(f"Validation starts after: {cutoff.date()}")
    print()

    excluded = {
        "id",
        "date",
        "target_date",
        "set",
        "mood_next",
        "mood_next_class",
        "gap_to_target",
        *BASE_FEATURES,
    }
    ranking = rank_candidate_features(train_df, excluded)
    print()

    selected = BASE_FEATURES.copy()
    base_valid_f1, base_test_f1 = evaluate_features(train_df, valid_df, test_df, selected)
    print(f"Base feature count: {len(selected)}")
    print(f"Base validation weighted F1: {base_valid_f1:.3f}")
    print(f"Base test weighted F1      : {base_test_f1:.3f}")
    print()

    rows = []
    current_best_valid = base_valid_f1

    for feature in ranking:
        trial_features = selected + [feature]
        valid_f1, test_f1 = evaluate_features(train_df, valid_df, test_df, trial_features)
        improved = valid_f1 > current_best_valid
        accepted_features = trial_features if improved else selected
        rows.append(
            {
                "added_feature": feature,
                "feature_count": len(trial_features),
                "validation_f1": round(valid_f1, 3),
                "test_f1": round(test_f1, 3),
                "improved_validation": improved,
                "selected_feature_count_after_step": len(accepted_features),
                "selected_features_after_step": ", ".join(accepted_features),
            }
        )
        if improved:
            selected = trial_features
            current_best_valid = valid_f1

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_PATH, index=False)
    print("Incremental addition results:")
    print(results.to_string(index=False))
    print()

    final_valid_f1, final_test_f1 = evaluate_features(train_df, valid_df, test_df, selected)
    best_dataset = df[
        [
            "id",
            "date",
            "target_date",
            "set",
            "mood_next",
            "mood_next_class",
            "gap_to_target",
            *selected,
        ]
    ].copy()
    best_dataset.to_csv(BEST_DATASET_PATH, index=False)

    with open(BEST_FEATURES_PATH, "w", encoding="utf-8") as f:
        f.write("Best selected feature set\n")
        f.write("=========================\n")
        for feature in selected:
            f.write(f"{feature}\n")
        f.write("\n")
        f.write(f"Validation weighted F1: {final_valid_f1:.3f}\n")
        f.write(f"Test weighted F1: {final_test_f1:.3f}\n")

    print("Selected feature set:")
    for feature in selected:
        print(f" - {feature}")
    print()
    print(f"Final validation weighted F1: {final_valid_f1:.3f}")
    print(f"Final test weighted F1      : {final_test_f1:.3f}")
    print(f"Saved forward-selection table: {RESULTS_PATH}")
    print(f"Saved best feature list     : {BEST_FEATURES_PATH}")
    print(f"Saved best-feature dataset  : {BEST_DATASET_PATH}")


if __name__ == "__main__":
    main()
