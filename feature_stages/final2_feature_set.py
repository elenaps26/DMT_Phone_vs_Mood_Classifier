"""Compatibility helpers for the former FINAL2 challenger feature set.

`FINAL2` used to be a separate, more performance-oriented alternative.
That challenger is now the main final feature set in the shared stage-3
pipeline, so this module keeps a stable import surface for notebook cells and
older scripts that still reference `FINAL2_FEATURES`.
"""

from __future__ import annotations

import pandas as pd

from .stage_03_task1c_temporal import FINAL_CLASSIFIER_FEATURES


FINAL2_FEATURES = FINAL_CLASSIFIER_FEATURES.copy()


def add_final2_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the extra generated features required by FINAL2 if they are missing.

    Expected input:
    - a daily one-row-per-user-date table that already contains the shared
      stage-3 Task 1C features
    """

    out = df.sort_values(["id", "date"]).copy()
    grouped = out.groupby("id", group_keys=False)

    def past_mean(series: pd.Series) -> pd.Series:
        return series.shift(1).expanding(min_periods=3).mean()

    if "entertainment_total" not in out.columns and {"appCat.entertainment", "appCat.game"}.issubset(out.columns):
        out["entertainment_total"] = out["appCat.entertainment"] + out["appCat.game"]

    if "mood_user_mean_past" not in out.columns:
        out["mood_user_mean_past"] = grouped["mood"].transform(past_mean)

    if "valence_user_mean_past" not in out.columns:
        out["valence_user_mean_past"] = grouped["circumplex.valence"].transform(past_mean)

    if "activity_user_mean_past" not in out.columns:
        out["activity_user_mean_past"] = grouped["activity"].transform(past_mean)

    return out
