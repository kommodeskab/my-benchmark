"""Downstream regression models for audio representation benchmarking."""

from abc import ABC, abstractmethod

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn

from audio_benchmark.utils import (
    TorchMLP,
    TorchTransformerEncoder,
    fit_feature_scaler,
    predict_torch_model,
    resolve_device,
    train_torch_model,
    transform_features_numpy,
)


def _standardize_targets(y: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Standardize 1D regression targets and return (normalized, mean, std)."""
    y_flat = y.detach().to(dtype=torch.float32).ravel()
    y_mean = float(y_flat.mean().item())
    raw_std = float(y_flat.std().item()) if y_flat.numel() > 1 else 0.0
    y_std = raw_std if raw_std > 1e-8 else 1.0
    return (y_flat - y_mean) / y_std, y_mean, y_std


class BaseRegressor(ABC):
    """Abstract base class for downstream benchmark regressors."""

    @abstractmethod
    def fit(self, X: torch.Tensor, y: torch.Tensor) -> "BaseRegressor":
        """Train the regressor on representation features X and continuous targets y.

        Args:
            X: Input feature representations of shape (N, C) or (N, T', C').
            y: Target continuous values of shape (N,).

        Returns:
            BaseRegressor: Fitted regressor instance.
        """

    @abstractmethod
    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict continuous targets for features X.

        Args:
            X: Input feature representations of shape (N, C) or (N, T', C').

        Returns:
            torch.Tensor: Predicted continuous targets of shape (N,).
        """

    def evaluate(self, X_test: torch.Tensor, y_test: torch.Tensor) -> dict[str, float]:
        """Evaluate predictions against ground truth targets.

        Args:
            X_test: Test feature representations.
            y_test: Ground truth continuous targets.

        Returns:
            dict[str, float]: Dictionary containing 'mse', 'rmse', 'mae', 'r2', and 'pearson_r'.
        """
        y_test_np = y_test.detach().cpu().numpy().ravel()
        y_pred = self.predict(X_test).detach().cpu().numpy().ravel()

        mse = float(mean_squared_error(y_test_np, y_pred))
        std_true = np.std(y_test_np)
        std_pred = np.std(y_pred)
        corr = (
            float(np.corrcoef(y_test_np, y_pred)[0, 1])
            if std_true > 1e-8 and std_pred > 1e-8
            else 0.0
        )

        return {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(y_test_np, y_pred)),
            "r2": float(r2_score(y_test_np, y_pred)),
            "pearson_r": corr,
        }


class LinearBenchmarkRegressor(BaseRegressor):
    """Linear / Ridge downstream regressor.

    Args:
        alpha: Regularization strength for Ridge regression (larger values specify stronger regularization).
        random_state: Seed used by the random number generator.
        normalize_features: Whether to standardize input features to zero mean and unit variance.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        random_state: int | None = 42,
        normalize_features: bool = True,
    ):
        self.alpha = alpha
        self.random_state = random_state
        self.normalize_features = normalize_features
        self.scaler: StandardScaler | None = None
        self.model = Ridge(alpha=alpha, random_state=random_state, copy_X=False)

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> "LinearBenchmarkRegressor":
        """Fit the linear regressor on features X and targets y.

        Args:
            X: Input feature matrix of shape (N, C).
            y: Target continuous values of shape (N,).

        Returns:
            LinearBenchmarkRegressor: Fitted regressor instance.
        """
        self.scaler = fit_feature_scaler(X) if self.normalize_features else None
        X_np = transform_features_numpy(X, self.scaler)
        if self.scaler is None:
            # copy_X=False mutates X_np in place; copy only when not already materialized by scaler.
            X_np = X_np.copy()
        y_np = y.detach().cpu().numpy().ravel()
        self.model.fit(X_np, y_np)
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict continuous targets for features X.

        Args:
            X: Input feature matrix of shape (N, C).

        Returns:
            torch.Tensor: Predicted continuous targets of shape (N,).
        """
        X_np = transform_features_numpy(X, self.scaler)
        return torch.as_tensor(self.model.predict(X_np))


class KNNBenchmarkRegressor(BaseRegressor):
    """K-Nearest Neighbors downstream regressor.

    Args:
        n_neighbors: Number of nearest neighbors to query.
        metric: Distance metric to use for neighbor search (default: 'cosine').
        weights: Weight function used in prediction ('uniform' or 'distance').
        normalize_features: Whether to standardize input features to zero mean and unit variance.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: str = "cosine",
        weights: str = "uniform",
        normalize_features: bool = True,
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.normalize_features = normalize_features
        self.scaler: StandardScaler | None = None
        self.model = KNeighborsRegressor(
            n_neighbors=n_neighbors, metric=metric, weights=weights
        )

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> "KNNBenchmarkRegressor":
        """Fit the KNN regressor on features X and targets y.

        Args:
            X: Input feature matrix of shape (N, C).
            y: Target continuous values of shape (N,).

        Returns:
            KNNBenchmarkRegressor: Fitted regressor instance.
        """
        self.scaler = fit_feature_scaler(X) if self.normalize_features else None
        X_np = transform_features_numpy(X, self.scaler)
        y_np = y.detach().cpu().numpy().ravel()
        self.model.n_neighbors = min(self.n_neighbors, len(X_np))
        self.model.fit(X_np, y_np)
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict continuous targets for features X.

        Args:
            X: Input feature matrix of shape (N, C).

        Returns:
            torch.Tensor: Predicted continuous targets of shape (N,).
        """
        X_np = transform_features_numpy(X, self.scaler)
        return torch.as_tensor(self.model.predict(X_np))


class MLPBenchmarkRegressor(BaseRegressor):
    """Multi-Layer Perceptron downstream regressor.

    Args:
        hidden_dim: Number of units in each hidden layer (default: 1024).
        num_layers: Number of hidden layers (default: 1).
        dropout: Dropout probability applied after each hidden layer.
        lr: Learning rate for Adam optimizer.
        epochs: Number of training epochs.
        batch_size: Batch size for training DataLoader.
        weight_decay: L2 penalty for Adam optimizer.
        device: Device to use for training and inference ('auto', 'cpu', 'cuda').
        show_progress: Whether to display a tqdm progress bar during training.
        normalize_features: Whether to standardize input features to zero mean and unit variance.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_layers: int = 1,
        dropout: float = 0.1,
        lr: float = 1e-3,
        epochs: int = 35,
        batch_size: int = 32,
        weight_decay: float = 1e-4,
        device: str | torch.device = "auto",
        show_progress: bool = True,
        normalize_features: bool = True,
    ):
        if num_layers < 0:
            raise ValueError(f"num_layers must be non-negative, got {num_layers}.")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.device = resolve_device(device)
        self.show_progress = show_progress
        self.normalize_features = normalize_features
        self.scaler: StandardScaler | None = None
        self.model: TorchMLP | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> "MLPBenchmarkRegressor":
        """Train the MLP regressor on features X and targets y.

        Args:
            X: Input feature representations of shape (N, C).
            y: Target continuous values of shape (N,).

        Returns:
            MLPBenchmarkRegressor: Fitted regressor instance.
        """
        X_t = X.detach()
        self.scaler = fit_feature_scaler(X_t) if self.normalize_features else None
        y_norm, self.y_mean, self.y_std = _standardize_targets(y)

        self.model = TorchMLP(
            in_dim=X_t.shape[1],
            out_dim=1,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            num_layers=self.num_layers,
            squeeze_output=True,
        ).to(self.device)

        train_torch_model(
            model=self.model,
            X=X_t,
            y=y_norm,
            criterion=nn.MSELoss(),
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            device=self.device,
            show_progress=self.show_progress,
            desc="Training MLPRegressor",
            scaler=self.scaler,
        )
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict continuous targets for features X.

        Args:
            X: Input feature representations of shape (N, C).

        Returns:
            torch.Tensor: Predicted continuous targets of shape (N,).

        Raises:
            RuntimeError: If the regressor has not been fitted yet.
        """
        if self.model is None:
            raise RuntimeError("Regressor has not been fitted yet.")
        preds = predict_torch_model(
            model=self.model,
            X=X.detach(),
            batch_size=self.batch_size,
            device=self.device,
            scaler=self.scaler,
        )
        return preds * self.y_std + self.y_mean


class TransformerBenchmarkRegressor(BaseRegressor):
    """Non-causal Transformer downstream regressor.

    Attends bidirectional across all features in the representation sequence
    without pooling before the transformer.

    Args:
        d_model: Transformer hidden dimension (must be divisible by nhead).
        nhead: Number of parallel attention heads.
        num_layers: Number of transformer encoder layers.
        dim_feedforward: Dimension of the feedforward network layer.
        dropout: Dropout probability.
        aggregation: Sequence pooling method ('cls' or 'mean').
        lr: Learning rate for Adam optimizer.
        epochs: Number of training epochs.
        batch_size: Batch size for training DataLoader.
        weight_decay: L2 penalty for Adam optimizer.
        device: Device to use for training and inference ('auto', 'cpu', 'cuda').
        show_progress: Whether to display a tqdm progress bar during training.
        normalize_features: Whether to standardize input features to zero mean and unit variance.
    """

    accepts_sequence: bool = True

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        aggregation: str = "cls",
        lr: float = 1e-3,
        epochs: int = 30,
        batch_size: int = 16,
        weight_decay: float = 1e-4,
        device: str | torch.device = "auto",
        show_progress: bool = True,
        normalize_features: bool = True,
    ):
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})."
            )
        if aggregation not in ("cls", "mean"):
            raise ValueError(
                f"aggregation must be 'cls' or 'mean', got '{aggregation}'."
            )

        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.aggregation = aggregation
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.device = resolve_device(device)
        self.show_progress = show_progress
        self.normalize_features = normalize_features
        self.scaler: StandardScaler | None = None
        self.model: TorchTransformerEncoder | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> "TransformerBenchmarkRegressor":
        """Train the transformer regressor on representation sequences X and targets y.

        Args:
            X: Input sequence representations of shape (N, T', C') or (N, C').
            y: Target continuous values of shape (N,).

        Returns:
            TransformerBenchmarkRegressor: Fitted regressor instance.
        """
        X_t = X.detach()
        if X_t.ndim == 2:
            X_t = X_t.unsqueeze(1)
        self.scaler = fit_feature_scaler(X_t) if self.normalize_features else None
        y_norm, self.y_mean, self.y_std = _standardize_targets(y)

        self.model = TorchTransformerEncoder(
            in_dim=X_t.shape[-1],
            out_dim=1,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            aggregation=self.aggregation,
            squeeze_output=True,
        ).to(self.device)

        train_torch_model(
            model=self.model,
            X=X_t,
            y=y_norm,
            criterion=nn.MSELoss(),
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            device=self.device,
            show_progress=self.show_progress,
            desc="Training TransformerRegressor",
            scaler=self.scaler,
        )
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict continuous targets for representations X.

        Args:
            X: Input sequence representations of shape (N, T', C') or (N, C').

        Returns:
            torch.Tensor: Predicted continuous targets of shape (N,).

        Raises:
            RuntimeError: If the regressor has not been fitted yet.
        """
        if self.model is None:
            raise RuntimeError("Regressor has not been fitted yet.")
        X_t = X.detach()
        if X_t.ndim == 2:
            X_t = X_t.unsqueeze(1)
        preds = predict_torch_model(
            model=self.model,
            X=X_t,
            batch_size=self.batch_size,
            device=self.device,
            scaler=self.scaler,
        )
        return preds * self.y_std + self.y_mean
