"""Downstream classification models for audio representation benchmarking."""

from abc import ABC, abstractmethod
from typing import Self

import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from torch import nn

from audio_benchmark.utils import (
    TorchMLP,
    TorchTransformerEncoder,
    as_sequence,
    fit_feature_scaler,
    predict_torch_model,
    resolve_device,
    train_torch_model,
    transform_features_numpy,
)


class BaseClassifier(ABC):
    """Abstract base class for downstream benchmark classifiers.

    Attributes:
        accepts_sequence: If True, the task passes unpooled sequences of shape
            (N, T', C') to ``fit``/``predict``. If False, features are pooled to (N, C) first.
    """

    accepts_sequence: bool = False

    @abstractmethod
    def fit(self, X: torch.Tensor, y: torch.Tensor) -> Self:
        """Train the classifier on representation features X and labels y.

        Args:
            X: Input feature representations of shape (N, C) or (N, T', C').
            y: Integer class labels of shape (N,), encoded as 0..num_classes-1.

        Returns:
            The fitted classifier instance.
        """

    @abstractmethod
    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class labels for features X.

        Args:
            X: Input feature representations of shape (N, C) or (N, T', C').

        Returns:
            torch.Tensor: Predicted class labels of shape (N,).
        """

    @abstractmethod
    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class probabilities for features X.

        Args:
            X: Input feature representations of shape (N, C) or (N, T', C').

        Returns:
            torch.Tensor: Class probabilities of shape (N, num_classes); rows sum to one.
        """

    def evaluate(self, X_test: torch.Tensor, y_test: torch.Tensor) -> dict[str, float]:
        """Evaluate predictions against ground truth labels.

        Args:
            X_test: Test feature representations.
            y_test: Ground truth class labels.

        Returns:
            dict[str, float]: Dictionary containing 'accuracy', 'macro_f1', and 'micro_f1'.
        """
        y_test_np = y_test.detach().cpu().numpy()
        y_pred = self.predict(X_test).detach().cpu().numpy()

        return {
            "accuracy": float(accuracy_score(y_test_np, y_pred)),
            "macro_f1": float(
                f1_score(y_test_np, y_pred, average="macro", zero_division=0)
            ),
            "micro_f1": float(
                f1_score(y_test_np, y_pred, average="micro", zero_division=0)
            ),
        }


class RidgeBenchmarkClassifier(BaseClassifier):
    """Ridge downstream classifier (scikit-learn ``RidgeClassifier``).

    Args:
        random_state: Seed passed to ``RidgeClassifier``. Only used by the 'sag'/'saga'
            solvers, which the default 'auto' solver does not select for dense inputs.
        normalize_features: Whether to standardize input features to zero mean and unit variance.
    """

    def __init__(
        self,
        random_state: int | None = 42,
        normalize_features: bool = True,
    ):
        self.random_state = random_state
        self.normalize_features = normalize_features
        self.scaler: StandardScaler | None = None
        self.model = RidgeClassifier(random_state=random_state, copy_X=False)

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> Self:
        """Fit the ridge classifier on features X and labels y.

        Args:
            X: Input feature matrix of shape (N, C).
            y: Target class labels of shape (N,).

        Returns:
            The fitted classifier instance.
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
        """Predict class labels for features X.

        Args:
            X: Input feature matrix of shape (N, C).

        Returns:
            torch.Tensor: Predicted class labels of shape (N,).
        """
        X_np = transform_features_numpy(X, self.scaler)
        return torch.as_tensor(self.model.predict(X_np))

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class scores for features X, normalized with a softmax.

        ``RidgeClassifier`` has no probabilistic model; the softmax of its decision
        function gives scores that sum to one but are not calibrated probabilities.

        Args:
            X: Input feature matrix of shape (N, C).

        Returns:
            torch.Tensor: Class scores of shape (N, num_classes), columns ordered by sorted class label.
        """
        X_np = transform_features_numpy(X, self.scaler)
        scores = torch.as_tensor(self.model.decision_function(X_np))
        if scores.ndim == 1:
            # Binary RidgeClassifier returns one score per sample for the positive class.
            scores = torch.stack([-scores, scores], dim=1)
        return torch.softmax(scores, dim=1)


class LogisticBenchmarkClassifier(BaseClassifier):
    """Logistic regression downstream classifier (scikit-learn ``LogisticRegression``).

    Args:
        C: Inverse regularization strength (smaller values specify stronger regularization).
        max_iter: Maximum number of solver iterations.
        random_state: Seed passed to ``LogisticRegression``.
        normalize_features: Whether to standardize input features to zero mean and unit variance.
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        random_state: int | None = 42,
        normalize_features: bool = True,
    ):
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.normalize_features = normalize_features
        self.scaler: StandardScaler | None = None
        self.model = LogisticRegression(
            C=C, max_iter=max_iter, random_state=random_state
        )

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> Self:
        """Fit the logistic regression classifier on features X and labels y.

        Args:
            X: Input feature matrix of shape (N, C).
            y: Target class labels of shape (N,).

        Returns:
            The fitted classifier instance.
        """
        self.scaler = fit_feature_scaler(X) if self.normalize_features else None
        X_np = transform_features_numpy(X, self.scaler)
        y_np = y.detach().cpu().numpy().ravel()
        self.model.fit(X_np, y_np)
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class labels for features X.

        Args:
            X: Input feature matrix of shape (N, C).

        Returns:
            torch.Tensor: Predicted class labels of shape (N,).
        """
        X_np = transform_features_numpy(X, self.scaler)
        return torch.as_tensor(self.model.predict(X_np))

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class probabilities for features X.

        Args:
            X: Input feature matrix of shape (N, C).

        Returns:
            torch.Tensor: Class probabilities of shape (N, num_classes), columns ordered by sorted class label.
        """
        X_np = transform_features_numpy(X, self.scaler)
        return torch.as_tensor(self.model.predict_proba(X_np))


class KNNBenchmarkClassifier(BaseClassifier):
    """K-Nearest Neighbors downstream classifier.

    Args:
        n_neighbors: Number of nearest neighbors to query.
        metric: Distance metric to use for neighbor search (default: 'minkowski').
        weights: Weight function used in prediction ('uniform' or 'distance').
        normalize_features: Whether to standardize input features to zero mean and unit variance.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: str = "minkowski",
        weights: str = "uniform",
        normalize_features: bool = True,
    ):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.normalize_features = normalize_features
        self.scaler: StandardScaler | None = None
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors, metric=metric, weights=weights
        )

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> Self:
        """Fit the KNN classifier on features X and labels y.

        Args:
            X: Input feature matrix of shape (N, C).
            y: Target class labels of shape (N,).

        Returns:
            The fitted classifier instance.

        Raises:
            ValueError: If there are fewer training samples than n_neighbors.
        """
        if X.shape[0] < self.n_neighbors:
            raise ValueError(
                f"KNNBenchmarkClassifier needs at least n_neighbors={self.n_neighbors} "
                f"training samples, got {X.shape[0]}."
            )
        self.scaler = fit_feature_scaler(X) if self.normalize_features else None
        X_np = transform_features_numpy(X, self.scaler)
        y_np = y.detach().cpu().numpy().ravel()
        self.model.fit(X_np, y_np)
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class labels for features X.

        Args:
            X: Input feature matrix of shape (N, C).

        Returns:
            torch.Tensor: Predicted class labels of shape (N,).
        """
        X_np = transform_features_numpy(X, self.scaler)
        return torch.as_tensor(self.model.predict(X_np))

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class probabilities (neighbor vote fractions) for features X.

        Args:
            X: Input feature matrix of shape (N, C).

        Returns:
            torch.Tensor: Class probabilities of shape (N, num_classes), columns ordered by sorted class label.
        """
        X_np = transform_features_numpy(X, self.scaler)
        return torch.as_tensor(self.model.predict_proba(X_np))


class MLPBenchmarkClassifier(BaseClassifier):
    """Multi-Layer Perceptron downstream classifier.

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
        epochs: int = 30,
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

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> Self:
        """Train the MLP classifier on features X and labels y.

        Args:
            X: Input feature representations of shape (N, C).
            y: Integer class labels of shape (N,), encoded as 0..num_classes-1.

        Returns:
            The fitted classifier instance.
        """
        X_t = X.detach()
        y_t = y.detach().to(dtype=torch.long)
        self.scaler = fit_feature_scaler(X_t) if self.normalize_features else None

        self.model = TorchMLP(
            in_dim=X_t.shape[1],
            out_dim=int(y_t.max().item()) + 1,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            num_layers=self.num_layers,
        ).to(self.device)

        train_torch_model(
            model=self.model,
            X=X_t,
            y=y_t,
            criterion=nn.CrossEntropyLoss(),
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            device=self.device,
            show_progress=self.show_progress,
            desc="Training MLPBenchmarkClassifier",
            scaler=self.scaler,
        )
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class labels for features X.

        Args:
            X: Input feature representations of shape (N, C).

        Returns:
            torch.Tensor: Predicted class labels of shape (N,).

        Raises:
            RuntimeError: If the classifier has not been fitted yet.
        """
        if X.shape[0] == 0:
            return torch.empty(0, dtype=torch.long)
        return self._logits(X).argmax(dim=-1)

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class probabilities (softmax of the logits) for features X.

        Args:
            X: Input feature representations of shape (N, C).

        Returns:
            torch.Tensor: Class probabilities of shape (N, num_classes).

        Raises:
            RuntimeError: If the classifier has not been fitted yet.
        """
        return torch.softmax(self._logits(X), dim=-1)

    def _logits(self, X: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("Classifier has not been fitted yet.")
        return predict_torch_model(
            model=self.model,
            X=X.detach(),
            batch_size=self.batch_size,
            device=self.device,
            scaler=self.scaler,
        )


class TransformerBenchmarkClassifier(BaseClassifier):
    """Non-causal Transformer downstream classifier.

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
        epochs: int = 25,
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

    def fit(self, X: torch.Tensor, y: torch.Tensor) -> Self:
        """Train the transformer classifier on representation sequences X and labels y.

        Args:
            X: Input sequence representations of shape (N, T', C') or (N, C').
            y: Integer class labels of shape (N,), encoded as 0..num_classes-1.

        Returns:
            The fitted classifier instance.
        """
        X_t = as_sequence(X.detach())
        y_t = y.detach().to(dtype=torch.long)
        self.scaler = fit_feature_scaler(X_t) if self.normalize_features else None

        self.model = TorchTransformerEncoder(
            in_dim=X_t.shape[-1],
            out_dim=int(y_t.max().item()) + 1,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            aggregation=self.aggregation,
        ).to(self.device)

        train_torch_model(
            model=self.model,
            X=X_t,
            y=y_t,
            criterion=nn.CrossEntropyLoss(),
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            device=self.device,
            show_progress=self.show_progress,
            desc="Training TransformerBenchmarkClassifier",
            scaler=self.scaler,
        )
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class labels for representations X.

        Args:
            X: Input sequence representations of shape (N, T', C') or (N, C').

        Returns:
            torch.Tensor: Predicted class labels of shape (N,).

        Raises:
            RuntimeError: If the classifier has not been fitted yet.
        """
        if X.shape[0] == 0:
            return torch.empty(0, dtype=torch.long)
        return self._logits(X).argmax(dim=-1)

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        """Predict class probabilities (softmax of the logits) for representations X.

        Args:
            X: Input sequence representations of shape (N, T', C') or (N, C').

        Returns:
            torch.Tensor: Class probabilities of shape (N, num_classes).

        Raises:
            RuntimeError: If the classifier has not been fitted yet.
        """
        return torch.softmax(self._logits(X), dim=-1)

    def _logits(self, X: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("Classifier has not been fitted yet.")
        return predict_torch_model(
            model=self.model,
            X=as_sequence(X.detach()),
            batch_size=self.batch_size,
            device=self.device,
            scaler=self.scaler,
        )
