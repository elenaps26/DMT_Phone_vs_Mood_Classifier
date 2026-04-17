"""Helpers for a cleaner LSTM regressor pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset

from .lstm_classifier_pipeline import (
    COMPACT_LSTM_FEATURES,
    DEFAULT_MISSINGNESS_BASES,
    _add_missingness_indicators,
    _impute_with_train_medians,
    _resolve_feature_list,
)
from .lstm_standardization import DEFAULT_LSTM_FEATURES, standardize_lstm_dataframe


@dataclass
class LSTMRegressorData:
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
    y_persist_test: np.ndarray
    train_target_dates: np.ndarray
    val_target_dates: np.ndarray
    test_target_dates: np.ndarray


class MoodRegressionSequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index]


class MoodLSTMRegressor(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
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
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        return self.fc(self.dropout(h_n[-1]))


def _build_regression_sequences(
    daily: pd.DataFrame,
    *,
    scaled_features: list[str],
    seq_len: int,
    require_consecutive: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_seqs: list[np.ndarray] = []
    y_values: list[float] = []
    y_persist: list[float] = []
    target_dates: list[np.datetime64] = []
    split_labels: list[str] = []

    for _, group in daily.groupby("id", sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        feature_values = group[scaled_features].values.astype(np.float32)
        targets = group["mood_next"].values.astype(np.float32)
        splits = group["set"].values
        dates = group["date"].values.astype("datetime64[D]")
        target_date_values = group["target_date"].values

        for i in range(seq_len - 1, len(group)):
            start = i - seq_len + 1
            end = i + 1
            if require_consecutive:
                deltas = np.diff(dates[start:end]).astype("timedelta64[D]").astype(int)
                if len(deltas) and not np.all(deltas == 1):
                    continue

            X_seqs.append(feature_values[start:end])
            y_values.append(float(targets[i]))
            y_persist.append(float(group.loc[i, "mood"]))
            target_dates.append(target_date_values[i])
            split_labels.append(splits[i])

    return (
        np.array(X_seqs, dtype=np.float32),
        np.array(y_values, dtype=np.float32),
        np.array(y_persist, dtype=np.float32),
        np.array(target_dates),
        np.array(split_labels),
    )


def prepare_lstm_regressor_data(
    daily: pd.DataFrame,
    *,
    feature_set: str = "compact",
    seq_len: int = 7,
    scaling_method: str = "overall",
    add_missingness: bool = True,
    require_consecutive: bool = True,
    validation_fraction: float = 0.2,
) -> LSTMRegressorData:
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

    X_all, y_all, y_persist_all, target_dates, split_labels = _build_regression_sequences(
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
    y_persist_test = y_persist_all[test_mask]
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

    return LSTMRegressorData(
        daily=out,
        features=features,
        scaled_features=spec.scaled_features,
        binary_features=binary_features,
        X_train=X_train_all[:split_idx],
        y_train=y_train_all[:split_idx],
        X_val=X_train_all[split_idx:],
        y_val=y_train_all[split_idx:],
        X_test=X_test,
        y_test=y_test,
        y_persist_test=y_persist_test,
        train_target_dates=d_train_all[:split_idx],
        val_target_dates=d_train_all[split_idx:],
        test_target_dates=d_test,
    )


def build_lstm_regression_dataloaders(
    data: LSTMRegressorData,
    *,
    train_batch_size: int = 32,
    eval_batch_size: int = 64,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_loader = DataLoader(
        MoodRegressionSequenceDataset(data.X_train, data.y_train),
        batch_size=train_batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        MoodRegressionSequenceDataset(data.X_val, data.y_val),
        batch_size=eval_batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        MoodRegressionSequenceDataset(data.X_test, data.y_test),
        batch_size=eval_batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader


def train_lstm_regressor(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int = 100,
    patience: int = 15,
    lr: float = 1e-3,
    device: str | None = None,
) -> tuple[nn.Module, dict[str, list[float] | float]]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state = None
    patience_count = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    for _ in range(epochs):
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


def evaluate_lstm_regressor(
    model: nn.Module,
    test_loader: DataLoader,
    *,
    device: str | None = None,
) -> dict[str, object]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()

    preds: list[float] = []
    actuals: list[float] = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            out = model(xb).cpu().squeeze()
            preds.extend(out.tolist() if out.ndim > 0 else [float(out.item())])
            actuals.extend(yb.squeeze().tolist() if yb.squeeze().ndim > 0 else [float(yb.item())])

    y_true = np.array(actuals, dtype=float)
    y_pred = np.array(preds, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "y_true": y_true,
        "y_pred": y_pred,
    }
