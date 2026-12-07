"""Base task interface and evaluation helpers shared by the benchmark tasks."""

import time
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset

from audio_benchmark.classifiers.models import BaseClassifier
from audio_benchmark.dataset import get_metadata
from audio_benchmark.exceptions import TaskError
from audio_benchmark.regressors.models import BaseRegressor
from audio_benchmark.utils import (
    DEFAULT_CHUNK_BYTES,
    compute_chunk_size,
    pool_sequence_tensor,
)


def normalize_metric(value: float, baseline: float, best: float) -> float:
    """Normalize a raw metric value so the baseline scores 0 and the best possible value 1.

    Computes (value - baseline) / (best - baseline). The result is not clamped: values
    worse than the baseline are negative. Passing best < baseline handles metrics where
    lower is better (e.g. token error rate).

    Args:
        value: Raw metric value.
        baseline: Value of the task's trivial baseline predictor on the same test split.
        best: Best possible metric value.

    Returns:
        float: Normalized metric value (0 = baseline, 1 = best possible).

    Raises:
        TaskError: If the baseline already attains the best possible value.
    """
    if baseline == best:
        raise TaskError(
            f"Cannot normalize the metric: the baseline already attains the best "
            f"possible value ({best})."
        )
    return float((float(value) - baseline) / (best - baseline))


def majority_class_accuracy(y_train: torch.Tensor, y_test: torch.Tensor) -> float:
    """Return the test accuracy of a predictor that always outputs the most common train class.

    Args:
        y_train: Encoded training labels.
        y_test: Encoded test labels.

    Returns:
        float: Fraction of test labels equal to the majority training class.
    """
    majority = torch.bincount(y_train).argmax()
    return float((y_test == majority).float().mean())


def mean_predictor_r2(y_train: torch.Tensor, y_test: torch.Tensor) -> float:
    """Return the test R^2 of a predictor that always outputs the training mean.

    Args:
        y_train: Training targets.
        y_test: Test targets.

    Returns:
        float: R^2 of the constant prediction on the test targets.
    """
    prediction = np.full(len(y_test), float(y_train.mean()))
    return float(r2_score(y_test.numpy(), prediction))


def apply_pooling(
    representations: torch.Tensor,
    pooling: str,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> torch.Tensor:
    """Pool representations of shape (N, T', C') over time into (N, C').

    Inputs larger than ``chunk_bytes`` are pooled in sample-wise chunks so that large
    memory-mapped representations are not paged into RAM all at once.

    Args:
        representations: Tensor of shape (N, T', C').
        pooling: Pooling mode ('mean', 'max', 'first', 'last').
        chunk_bytes: Size threshold in bytes above which chunked pooling is used.

    Returns:
        torch.Tensor: Pooled tensor of shape (N, C').

    Raises:
        ValueError: If pooling is unsupported or chunk_bytes is not positive.
    """
    num_samples = representations.shape[0]
    num_channels = representations.shape[2]
    chunk_size = compute_chunk_size(
        num_samples,
        representations.shape[1] * num_channels,
        representations.element_size(),
        chunk_bytes,
    )
    total_bytes = representations.numel() * representations.element_size()
    if total_bytes <= chunk_bytes or num_samples <= 1:
        return pool_sequence_tensor(representations, pooling)

    pooled = torch.empty(
        (num_samples, num_channels),
        dtype=representations.dtype,
        device=representations.device,
    )
    for start in range(0, num_samples, chunk_size):
        end = min(start + chunk_size, num_samples)
        pooled[start:end] = pool_sequence_tensor(representations[start:end], pooling)
    return pooled


def select_clip_features(
    model: BaseClassifier | BaseRegressor,
    representations: torch.Tensor,
    pooling: str,
) -> tuple[torch.Tensor, str]:
    """Return the clip-level features to feed a downstream model, and the pooling used.

    Models with ``accepts_sequence=True`` receive the unpooled sequences. Otherwise
    representations of shape (N, T', C') are pooled to (N, C'); representations that
    were already pooled during extraction (2D) are returned unchanged.

    Args:
        model: Downstream classifier or regressor.
        representations: Tensor of shape (N, T', C') or pre-pooled (N, C').
        pooling: Pooling mode ('mean', 'max', 'first', 'last').

    Returns:
        tuple[torch.Tensor, str]: Features and the name of the pooling applied.
    """
    if model.accepts_sequence:
        return representations, "none (transformer)"
    if representations.ndim == 2:
        return representations, pooling
    return apply_pooling(representations, pooling), pooling


def fit_and_evaluate(
    model: BaseClassifier | BaseRegressor,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Fit a downstream model, then evaluate it on the test and train splits.

    Args:
        model: Downstream classifier or regressor.
        X_train: Training features.
        y_train: Training targets.
        X_test: Test features.
        y_test: Test targets.

    Returns:
        tuple[dict[str, float], dict[str, float], float]: Test metrics, train metrics,
            and training time in seconds.
    """
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = float(time.perf_counter() - start_time)
    test_metrics = model.evaluate(X_test, y_test)
    train_metrics = model.evaluate(X_train, y_train)
    return test_metrics, train_metrics, training_time


def fit_label_encoder(labels: list[Any], task_label: str) -> LabelEncoder:
    """Fit a LabelEncoder and check that at least 2 distinct classes exist.

    Args:
        labels: Raw labels to fit on.
        task_label: Task name used in error messages.

    Returns:
        LabelEncoder: Fitted label encoder.

    Raises:
        TaskError: If fewer than 2 distinct classes exist.
    """
    encoder = LabelEncoder()
    encoder.fit(labels)
    num_classes = len(encoder.classes_)
    if num_classes < 2:
        raise TaskError(
            f"{task_label} requires at least 2 distinct classes, but found {num_classes}."
        )
    return encoder


def encode_classification_labels(
    train_labels: list[Any],
    test_labels: list[Any],
    task_label: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode raw train and test labels as integer class tensors.

    The encoder is fitted on the union of train and test labels.

    Args:
        train_labels: Raw training labels.
        test_labels: Raw test labels.
        task_label: Task name used in error messages.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Encoded y_train and y_test.

    Raises:
        TaskError: If fewer than 2 distinct classes exist, or if the train and test
            labels do not contain exactly the same classes.
    """
    missing_in_train = set(test_labels) - set(train_labels)
    if missing_in_train:
        raise TaskError(
            f"{task_label} test labels contain classes that do not occur in the "
            f"training labels: {sorted(missing_in_train, key=str)}."
        )
    missing_in_test = set(train_labels) - set(test_labels)
    if missing_in_test:
        raise TaskError(
            f"{task_label} training labels contain classes that do not occur in the "
            f"test labels: {sorted(missing_in_test, key=str)}."
        )
    encoder = fit_label_encoder(train_labels + test_labels, task_label)
    y_train = torch.as_tensor(encoder.transform(train_labels), dtype=torch.long)
    y_test = torch.as_tensor(encoder.transform(test_labels), dtype=torch.long)
    return y_train, y_test


def compute_classification_baseline(
    train_labels: list[Any],
    test_labels: list[Any],
    encoder: LabelEncoder,
    metric: str,
) -> tuple[Counter[Any], dict[str, Any]]:
    """Compute metrics of a majority-class predictor.

    Args:
        train_labels: Raw training labels; the majority class is taken from these.
        test_labels: Raw test labels the baseline is scored on.
        encoder: Label encoder fitted on all labels.
        metric: Name of the task's main metric.

    Returns:
        tuple[Counter, dict[str, Any]]: Training label counts and baseline metrics.
    """
    train_counts = Counter(train_labels)
    majority_raw = train_counts.most_common(1)[0][0]
    y_test = encoder.transform(test_labels)
    y_pred_baseline = np.full_like(y_test, encoder.transform([majority_raw])[0])

    baseline_accuracy = float(accuracy_score(y_test, y_pred_baseline))
    baseline_metrics = {
        "majority_class": str(majority_raw),
        "baseline_strategy": "majority_class",
        "baseline_metric": metric,
        "baseline_value": baseline_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "baseline_macro_f1": float(
            f1_score(y_test, y_pred_baseline, average="macro", zero_division=0)
        ),
        "baseline_micro_f1": float(
            f1_score(y_test, y_pred_baseline, average="micro", zero_division=0)
        ),
        "chance_level": float(1.0 / len(encoder.classes_)),
    }
    return train_counts, baseline_metrics


def compute_regression_baseline(
    y_train: np.ndarray,
    y_test: np.ndarray,
    metric: str,
) -> dict[str, Any]:
    """Compute metrics of a predictor that always outputs the training mean.

    Args:
        y_train: Training targets.
        y_test: Test targets the baseline is scored on.
        metric: Name of the task's main metric.

    Returns:
        dict[str, Any]: Baseline metrics.
    """
    train_mean = float(np.mean(y_train))
    y_pred_baseline = np.full_like(y_test, train_mean)
    baseline_mse = float(mean_squared_error(y_test, y_pred_baseline))
    baseline_r2 = float(r2_score(y_test, y_pred_baseline))
    return {
        "baseline_strategy": "mean_predictor",
        "baseline_metric": metric,
        "baseline_value": baseline_r2,
        "baseline_r2": baseline_r2,
        "baseline_mse": baseline_mse,
        "baseline_rmse": float(np.sqrt(baseline_mse)),
        "baseline_mae": float(mean_absolute_error(y_test, y_pred_baseline)),
    }


class BaseTask(ABC):
    """Abstract base class for benchmark tasks.

    Attributes:
        name: Identifier of the task, reported in benchmark results.
        metric: Name of the main metric reported as ``value``.
        m_max: Best possible value of the main metric (used for normalization).
    """

    metric: str
    m_max: float

    def __init__(self, name: str):
        """Initialize the task.

        Args:
            name: Identifier of the task.
        """
        self.name = name

    @abstractmethod
    def validate_dataset(self, dataset: Dataset) -> None:
        """Check that a dataset has the format and metadata this task needs.

        Args:
            dataset: Dataset to validate.

        Raises:
            InvalidDatasetError: If the dataset does not satisfy the task requirements.
        """

    @abstractmethod
    def evaluate(
        self,
        train_representations: torch.Tensor,
        train_metadata: list[dict[str, Any]],
        test_representations: torch.Tensor,
        test_metadata: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Train a downstream model on train representations and score it on test ones.

        Args:
            train_representations: Tensor of shape (N_train, T', C'), or (N_train, C')
                if pooled during extraction.
            train_metadata: Metadata dict for each train sample.
            test_representations: Tensor of shape (N_test, T', C'), or (N_test, C')
                if pooled during extraction.
            test_metadata: Metadata dict for each test sample.

        Returns:
            dict[str, Any]: Metrics, including 'value' (the main metric) and
                'normalized_value' (the main metric mapped to [0, 1]).
        """

    @abstractmethod
    def examine_data(
        self,
        dataset: Dataset,
        testset: Dataset | None = None,
    ) -> dict[str, Any]:
        """Summarize a dataset for this task and compute a trivial baseline.

        Args:
            dataset: Training dataset.
            testset: Optional test dataset. If None, the baseline is scored on the
                training dataset.

        Returns:
            dict[str, Any]: Dataset statistics and baseline metrics.
        """

    def get_extraction_pooling(self) -> str | None:
        """Return the pooling mode to apply during extraction, if any.

        Pooling during extraction avoids storing full sequences when the task only
        needs clip-level features.

        Returns:
            str | None: Pooling mode, or None if the task needs full sequences.
        """
        return None

    def _load_examine_metadata(
        self,
        dataset: Dataset,
        testset: Dataset | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Validate the datasets and return their metadata (test falls back to train)."""
        if not isinstance(dataset, Dataset):
            raise TypeError(
                f"dataset must be an instance of Dataset, got {type(dataset).__name__}."
            )
        if testset is not None and not isinstance(testset, Dataset):
            raise TypeError(
                f"testset must be an instance of Dataset, got {type(testset).__name__}."
            )
        self.validate_dataset(dataset)
        if testset is not None:
            self.validate_dataset(testset)

        train_metadata = self.extract_metadata(dataset)
        test_metadata = (
            self.extract_metadata(testset) if testset is not None else train_metadata
        )
        return train_metadata, test_metadata

    @staticmethod
    def _validate_split_lengths(
        representations: Any,
        metadata: list[dict[str, Any]],
        split_name: str,
    ) -> None:
        """Check that representations and metadata are non-empty and equally long."""
        if len(representations) != len(metadata):
            raise TaskError(
                f"Length mismatch: {len(representations)} {split_name} representations vs "
                f"{len(metadata)} {split_name} metadata entries."
            )
        if len(representations) == 0:
            raise TaskError(f"No {split_name} representations provided for evaluation.")

    @staticmethod
    def extract_metadata(dataset: Dataset) -> list[dict[str, Any]]:
        """Return the metadata dict of every sample in a dataset.

        Uses stored metadata columns when the dataset provides them (see
        ``audio_benchmark.dataset.get_metadata``), otherwise loads every item.

        Args:
            dataset: Dataset whose items contain a 'metadata' dict.

        Returns:
            list[dict[str, Any]]: Metadata dicts in dataset order.
        """
        return get_metadata(dataset)
