"""Train-only standardization helpers for sequence models such as the LSTM.

Why this exists
---------------
Tree models such as Random Forest do not usually benefit from scaling, but
sequence models are scale-sensitive. Standardizing the LSTM inputs is therefore
good practice, as long as the statistics are estimated on the training period
only.

This module intentionally keeps the scaling logic separate from the RF /
tabular-classification pipeline:

- LSTM / GRU classification: standardize the continuous sequence inputs.
- LSTM / GRU regression: usually use the same standardized input dataset.
- RF / tree-based regression or classification: keep raw values.

Two scaling strategies are supported:

1. `overall`:
   Fit one mean/std per feature on the full training set.
   This preserves between-person differences.

2. `per_person`:
   Fit one mean/std per feature per user using that user's training-period rows
   only. This focuses the model on within-person deviations from baseline.

Literature-oriented recommendation
----------------------------------
For this assignment, start with `overall` scaling as the main LSTM setting
because it is simple, common, and easy to explain. Then optionally compare
against `per_person` scaling as a robustness check if you want to emphasize the
within-subject prediction perspective.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


APP_COLUMNS = [
    "appCat.builtin",
    "appCat.communication",
    "appCat.entertainment",
    "appCat.finance",
    "appCat.game",
    "appCat.office",
    "appCat.other",
    "appCat.social",
    "appCat.travel",
    "appCat.unknown",
    "appCat.utilities",
    "appCat.weather",
]

DEFAULT_LSTM_FEATURES = [
    "mood",
    "circumplex.arousal",
    "circumplex.valence",
    "activity",
    "screen",
    *APP_COLUMNS,
    "call",
    "sms",
    "weekday_num",
    "is_weekend",
]

DEFAULT_BINARY_FEATURES = [
    "is_weekend",
]

DEFAULT_ID_COL = "id"
DEFAULT_SET_COL = "set"
DEFAULT_TRAIN_LABEL = "train"


@dataclass
class LSTMScalerSpec:
    """Metadata needed to reapply the chosen LSTM scaling scheme."""

    method: str
    features: list[str]
    scaled_features: list[str]
    binary_features: list[str]
    id_col: str = DEFAULT_ID_COL
    set_col: str = DEFAULT_SET_COL


def _safe_scale(
    series: pd.Series,
    mean: float | pd.Series,
    std: float | pd.Series,
) -> pd.Series:
    """Scale while protecting against zero or missing standard deviations."""

    if isinstance(std, pd.Series):
        safe_std = std.where(std.notna() & (std != 0), 1.0)
        return (series - mean) / safe_std

    if pd.isna(std) or std == 0:
        return series - mean
    return (series - mean) / std


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def standardize_lstm_dataframe(
    df: pd.DataFrame,
    *,
    features: list[str] | None = None,
    binary_features: list[str] | None = None,
    method: str = "overall",
    id_col: str = DEFAULT_ID_COL,
    set_col: str = DEFAULT_SET_COL,
    train_label: str = DEFAULT_TRAIN_LABEL,
) -> tuple[pd.DataFrame, LSTMScalerSpec]:
    """Standardize continuous LSTM inputs using training-period statistics only.

    Parameters
    ----------
    df:
        Daily panel that already contains a train/test indicator.
    features:
        Candidate LSTM input columns. Defaults to the 21 raw daily features used
        in the notebook.
    binary_features:
        Features that should be left in their original 0/1 form.
    method:
        Either `overall` or `per_person`.

    Returns
    -------
    standardized_df, scaler_spec
        The returned dataframe contains `{feature}_std` columns and leaves the
        original raw columns untouched.
    """

    if features is None:
        features = DEFAULT_LSTM_FEATURES.copy()
    if binary_features is None:
        binary_features = DEFAULT_BINARY_FEATURES.copy()

    _require_columns(df, [id_col, set_col] + features)

    out = df.copy()
    train_mask = out[set_col] == train_label
    continuous_features = [col for col in features if col not in binary_features]

    if method not in {"overall", "per_person"}:
        raise ValueError("method must be either 'overall' or 'per_person'")

    if method == "overall":
        for col in continuous_features:
            mean = out.loc[train_mask, col].mean()
            std = out.loc[train_mask, col].std()
            out[f"{col}_std"] = _safe_scale(out[col], mean, std)

    if method == "per_person":
        for col in continuous_features:
            stats = (
                out.loc[train_mask, [id_col, col]]
                .groupby(id_col)[col]
                .agg(["mean", "std"])
                .rename(columns={"mean": f"{col}_mean_train", "std": f"{col}_std_train"})
            )
            global_mean = out.loc[train_mask, col].mean()
            global_std = out.loc[train_mask, col].std()

            out = out.merge(stats, left_on=id_col, right_index=True, how="left")
            out[f"{col}_mean_train"] = out[f"{col}_mean_train"].fillna(global_mean)
            out[f"{col}_std_train"] = out[f"{col}_std_train"].fillna(global_std)
            out[f"{col}_std"] = _safe_scale(
                out[col],
                out[f"{col}_mean_train"],
                out[f"{col}_std_train"],
            )
            out = out.drop(columns=[f"{col}_mean_train", f"{col}_std_train"])

    for col in binary_features:
        out[f"{col}_std"] = out[col]

    scaler_spec = LSTMScalerSpec(
        method=method,
        features=features,
        scaled_features=[f"{col}_std" for col in features],
        binary_features=binary_features,
        id_col=id_col,
        set_col=set_col,
    )
    return out, scaler_spec


def save_standardized_lstm_dataset(
    input_path: str | Path,
    output_path: str | Path,
    *,
    features: list[str] | None = None,
    binary_features: list[str] | None = None,
    method: str = "overall",
    id_col: str = DEFAULT_ID_COL,
    set_col: str = DEFAULT_SET_COL,
    train_label: str = DEFAULT_TRAIN_LABEL,
    parse_dates: list[str] | None = None,
) -> tuple[pd.DataFrame, LSTMScalerSpec]:
    """Load, standardize, and save an LSTM-ready daily dataset."""

    if parse_dates is None:
        parse_dates = ["date", "target_date"]

    df = pd.read_csv(input_path, parse_dates=parse_dates)
    standardized, spec = standardize_lstm_dataframe(
        df,
        features=features,
        binary_features=binary_features,
        method=method,
        id_col=id_col,
        set_col=set_col,
        train_label=train_label,
    )
    standardized.to_csv(output_path, index=False)
    return standardized, spec
