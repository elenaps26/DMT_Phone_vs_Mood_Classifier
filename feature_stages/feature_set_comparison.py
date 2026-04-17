"""Small helpers for switching between the current final feature set and FINAL2."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from .final2_feature_set import FINAL2_FEATURES, add_final2_candidate_features
from .stage_03_task1c_temporal import FINAL_CLASSIFIER_FEATURES


FeatureSetName = Literal["final", "final2"]


def get_feature_set(name: FeatureSetName) -> list[str]:
    """Return the selected feature list by name."""
    if name == "final":
        return FINAL_CLASSIFIER_FEATURES.copy()
    if name == "final2":
        return FINAL2_FEATURES.copy()
    raise ValueError("name must be 'final' or 'final2'")


def prepare_feature_split(
    daily: pd.DataFrame,
    feature_set: FeatureSetName = "final",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str], pd.DataFrame]:
    """Prepare train/test matrices for one of the supported feature sets.

    Expected input:
    - `daily` already contains `set` and the target columns produced by the
      final next-day classification pipeline.
    """
    work = add_final2_candidate_features(daily.copy())
    features = get_feature_set(feature_set)

    train_mask = work["set"] == "train"
    test_mask = work["set"] == "test"

    X_train = work.loc[train_mask, features].apply(pd.to_numeric, errors="coerce")
    X_test = work.loc[test_mask, features].apply(pd.to_numeric, errors="coerce")
    y_train = work.loc[train_mask, "mood_next_class"]
    y_test = work.loc[test_mask, "mood_next_class"]

    return X_train, X_test, y_train, y_test, features, work


def quick_rf_compare(
    daily: pd.DataFrame,
    feature_set: FeatureSetName = "final",
    *,
    random_state: int = 42,
) -> dict[str, object]:
    """Fit one simple RF and return the weighted-F1 result for quick comparison.

    This is intentionally lightweight so you can compare `final` vs `final2`
    without rerunning a full grid search every time.
    """
    X_train, X_test, y_train, y_test, features, _ = prepare_feature_split(daily, feature_set)

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    random_state=random_state,
                    class_weight="balanced",
                    n_estimators=200,
                    max_depth=None,
                    min_samples_leaf=2,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    return {
        "feature_set": feature_set,
        "n_features": len(features),
        "features": features,
        "weighted_f1": f1_score(y_test, pred, average="weighted"),
        "model": pipe,
    }
