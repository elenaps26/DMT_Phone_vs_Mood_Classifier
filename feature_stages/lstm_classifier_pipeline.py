"""Helpers for a cleaner LSTM classifier pipeline.

This module keeps the sequence-model classification logic out of the notebook
so the LSTM experiment is easier to reason about and modify. Compared with the
older notebook cell, this version:

- supports a compact feature set as the main default
- adds missingness indicators for key sensor variables
- imputes with train-only medians instead of a global fillna(0)
- standardizes with the shared LSTM scaling helper
- keeps only consecutive-calendar-day windows when requested
- creates an explicit temporal validation split from the training sequences
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

from .lstm_standardization import DEFAULT_LSTM_FEATURES, standardize_lstm_dataframe


COMPACT_LSTM_FEATURES = [
    "mood",
    "circumplex.arousal",
    "circumplex.valence",
    "activity",
    "screen",
    "appCat.other",
    "appCat.entertainment",
    "appCat.office",
    "is_weekend",
]

DEFAULT_MISSINGNESS_BASES = [
    "activity",
    "screen",
    "circumplex.valence",
]


@dataclass
class LSTMClassifierData:
    daily: pd.DataFrame
    features: list[str]
    scaled_features: list[str]
    binary_features: list[str]
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_target_dates: np.ndarray
    val_target_dates: np.ndarray
    test_target_dates: np.ndarray


class MoodSequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index]


class MoodLSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
        n_classes: int = 3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        return self.fc(self.dropout(h_n[-1]))


def _label_to_int(label: str) -> int:
    return {"low": 0, "medium": 1, "high": 2}[label]


def _resolve_feature_list(feature_set: str) -> list[str]:
    if feature_set == "compact":
        return COMPACT_LSTM_FEATURES.copy()
    if feature_set == "full":
        return DEFAULT_LSTM_FEATURES.copy()
    raise ValueError("feature_set must be 'compact' or 'full'")


def _add_missingness_indicators(
    daily: pd.DataFrame,
    *,
    bases: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    out = daily.copy()
    indicators: list[str] = []
    for base in bases:
        if base not in out.columns:
            continue
        col = f"{base}_missing"
        out[col] = out[base].isna().astype(int)
        indicators.append(col)
    return out, indicators


def _impute_with_train_medians(
    daily: pd.DataFrame,
    *,
    features: list[str],
    binary_features: list[str],
) -> pd.DataFrame:
    out = daily.copy()
    train_mask = out["set"] == "train"
    for col in features:
        if col in binary_features:
            continue
        median = out.loc[train_mask, col].median()
        out[col] = out[col].fillna(median)
    return out


def _build_sequences(
    daily: pd.DataFrame,
    *,
    scaled_features: list[str],
    seq_len: int,
    require_consecutive: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_seqs: list[np.ndarray] = []
    y_labels: list[int] = []
    target_dates: list[np.datetime64] = []
    split_labels: list[str] = []

    for _, group in daily.groupby("id", sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        feature_values = group[scaled_features].values.astype(np.float32)
        labels = group["mood_next_class"].map(_label_to_int).values
        splits = group["set"].values
        dates = group["date"].values.astype("datetime64[D]")
        targets = group["target_date"].values

        for i in range(seq_len - 1, len(group)):
            start = i - seq_len + 1
            end = i + 1
            if require_consecutive:
                deltas = np.diff(dates[start:end]).astype("timedelta64[D]").astype(int)
                if len(deltas) and not np.all(deltas == 1):
                    continue

            X_seqs.append(feature_values[start:end])
            y_labels.append(labels[i])
            target_dates.append(targets[i])
            split_labels.append(splits[i])

    return (
        np.array(X_seqs, dtype=np.float32),
        np.array(y_labels, dtype=np.int64),
        np.array(target_dates),
        np.array(split_labels),
    )


def prepare_lstm_classifier_data(
    daily: pd.DataFrame,
    *,
    feature_set: str = "compact",
    seq_len: int = 7,
    scaling_method: str = "overall",
    add_missingness: bool = True,
    require_consecutive: bool = True,
    validation_fraction: float = 0.2,
) -> LSTMClassifierData:
    """Prepare standardized LSTM classification sequences."""

    out = daily.sort_values(["id", "date"]).reset_index(drop=True).copy()
    features = _resolve_feature_list(feature_set)
    binary_features = ["is_weekend"] if "is_weekend" in features else []

    if add_missingness:
        out, indicators = _add_missingness_indicators(out, bases=DEFAULT_MISSINGNESS_BASES)
        for indicator in indicators:
            base = indicator.removesuffix("_missing")
            if base in features and indicator not in features:
                features.append(indicator)
                binary_features.append(indicator)

    out = _impute_with_train_medians(out, features=features, binary_features=binary_features)
    out, spec = standardize_lstm_dataframe(
        out,
        features=features,
        binary_features=binary_features,
        method=scaling_method,
    )

    X_all, y_all, target_dates, split_labels = _build_sequences(
        out,
        scaled_features=spec.scaled_features,
        seq_len=seq_len,
        require_consecutive=require_consecutive,
    )

    train_mask = split_labels == "train"
    test_mask = split_labels == "test"

    X_train_all = X_all[train_mask]
    y_train_all = y_all[train_mask]
    d_train_all = target_dates[train_mask]

    X_test = X_all[test_mask]
    y_test = y_all[test_mask]
    d_test = target_dates[test_mask]

    order = np.argsort(d_train_all.astype("datetime64[ns]"))
    X_train_all = X_train_all[order]
    y_train_all = y_train_all[order]
    d_train_all = d_train_all[order]

    n_train = len(X_train_all)
    n_val = max(1, int(round(n_train * validation_fraction)))
    if n_train - n_val < 1:
        n_val = max(1, n_train - 1)
    split_idx = n_train - n_val

    X_train = X_train_all[:split_idx]
    y_train = y_train_all[:split_idx]
    d_train = d_train_all[:split_idx]

    X_val = X_train_all[split_idx:]
    y_val = y_train_all[split_idx:]
    d_val = d_train_all[split_idx:]

    return LSTMClassifierData(
        daily=out,
        features=features,
        scaled_features=spec.scaled_features,
        binary_features=binary_features,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_target_dates=d_train,
        val_target_dates=d_val,
        test_target_dates=d_test,
    )


def build_lstm_dataloaders(
    data: LSTMClassifierData,
    *,
    train_batch_size: int = 32,
    eval_batch_size: int = 64,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_loader = DataLoader(
        MoodSequenceDataset(data.X_train, data.y_train),
        batch_size=train_batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        MoodSequenceDataset(data.X_val, data.y_val),
        batch_size=eval_batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        MoodSequenceDataset(data.X_test, data.y_test),
        batch_size=eval_batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader


def train_lstm_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    y_train: np.ndarray,
    epochs: int = 100,
    patience: int = 15,
    lr: float = 1e-3,
    device: str | None = None,
) -> tuple[nn.Module, dict[str, list[float] | float]]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)

    counts = np.bincount(y_train, minlength=3)
    weights = torch.tensor(len(y_train) / (3 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state = None
    patience_count = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(xb)
            train_n += len(xb)

        train_loss = train_loss_sum / max(train_n, 1)
        train_losses.append(train_loss)

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                loss = criterion(model(xb), yb)
                val_loss_sum += loss.item() * len(xb)
                val_n += len(xb)

        val_loss = val_loss_sum / max(val_n, 1)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to(device)

    return model, {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
    }


def evaluate_lstm_classifier(
    model: nn.Module,
    test_loader: DataLoader,
    *,
    class_names: list[str] | None = None,
    device: str | None = None,
) -> dict[str, object]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if class_names is None:
        class_names = ["low", "medium", "high"]

    model = model.to(device)
    model.eval()

    preds: list[int] = []
    actuals: list[int] = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            pred = logits.argmax(dim=1).cpu().numpy()
            preds.extend(pred.tolist())
            actuals.extend(yb.numpy().tolist())

    y_true = np.array(actuals)
    y_pred = np.array(preds)
    return {
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=class_names,
            zero_division=0,
        ),
        "y_true": y_true,
        "y_pred": y_pred,
    }
