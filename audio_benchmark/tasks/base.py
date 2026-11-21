"""Base interface and shared evaluation helpers for benchmark tasks."""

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

from audio_benchmark.exceptions import TaskError
from audio_benchmark.utils import (
    DEFAULT_CHUNK_BYTES,
    SUPPORTED_POOLING_MODES,
    compute_chunk_size,
    pool_sequence_tensor,
)


def fit_label_encoder(labels: list[Any], task_label: str) -> LabelEncoder:
    """Fit a LabelEncoder and verify that at least 2 distinct classes exist.

    Args:
        labels: Combined raw labels to fit on.
        task_label: Human-readable task name prefix used in error messages.

    Returns:
        LabelEncoder: Fitted scikit-learn LabelEncoder instance.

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
) -> tuple[LabelEncoder, torch.Tensor, torch.Tensor]:
    """Fit a LabelEncoder across train and test labels and return integer tensors.

    Args:
        train_labels: Raw training labels.
        test_labels: Raw test labels.
        task_label: Human-readable task name prefix used in error messages.

    Returns:
        tuple[LabelEncoder, torch.Tensor, torch.Tensor]: Fitted encoder, y_train, y_test.

    Raises:
        TaskError: If fewer than 2 distinct classes exist.
    """
    encoder = fit_label_encoder(train_labels + test_labels, task_label)
    y_train = torch.as_tensor(encoder.transform(train_labels), dtype=torch.long)
    y_test = torch.as_tensor(encoder.transform(test_labels), dtype=torch.long)
    return encoder, y_train, y_test


def compute_classification_baseline(
    train_labels: list[Any],
    test_labels: list[Any],
    encoder: LabelEncoder,
    metric: str,
    m_min: float,
    m_max: float,
) -> tuple[Counter[Any], dict[str, Any]]:
    """Compute majority-class baseline metrics for classification tasks."""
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
        "baseline_normalized_value": BaseTask.normalize_metric(
            baseline_accuracy, m_min, m_max
        ),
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
    m_min: float,
    m_max: float,
) -> dict[str, Any]:
    """Compute mean-predictor baseline metrics for regression tasks."""
    train_mean = float(np.mean(y_train))
    y_pred_baseline = np.full_like(y_test, train_mean)
    baseline_mse = float(mean_squared_error(y_test, y_pred_baseline))
    try:
        baseline_r2 = float(r2_score(y_test, y_pred_baseline))
    except (ValueError, ZeroDivisionError):
        baseline_r2 = 0.0

    return {
        "baseline_strategy": "mean_predictor",
        "baseline_metric": metric,
        "baseline_value": baseline_r2,
        "baseline_normalized_value": BaseTask.normalize_metric(
            baseline_r2, m_min, m_max
        ),
        "baseline_r2": baseline_r2,
        "baseline_mse": baseline_mse,
        "baseline_rmse": float(np.sqrt(baseline_mse)),
        "baseline_mae": float(mean_absolute_error(y_test, y_pred_baseline)),
    }


class BaseTask(ABC):
    """Abstract base class for benchmark tasks."""

    def __init__(self, name: str):
        """Initialize base task.

        Args:
            name: Identifier for the task.
        """
        self.name = name

    @abstractmethod
    def validate_dataset(self, dataset: Dataset) -> None:
        """Validate that the dataset contains necessary metadata and format for this task.

        Args:
            dataset: PyTorch dataset.

        Raises:
            InvalidDatasetError: If dataset does not satisfy task requirements.
        """

    @abstractmethod
    def evaluate(
        self,
        train_representations: torch.Tensor,
        train_metadata: list[dict[str, Any]],
        test_representations: torch.Tensor,
        test_metadata: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Evaluate representations on this task using explicit train and test sets.

        Args:
            train_representations: Tensor of shape (N_train, T', C').
            train_metadata: List of metadata dicts corresponding to each train sample.
            test_representations: Tensor of shape (N_test, T', C').
            test_metadata: List of metadata dicts corresponding to each test sample.

        Returns:
            dict[str, Any]: Dictionary containing evaluation metrics.
        """

    @abstractmethod
    def examine_data(
        self,
        dataset: Dataset,
        testset: Dataset | None = None,
    ) -> dict[str, Any]:
        """Examine the dataset in the context of this task.

        Returns dataset characteristics (such as sample counts, class or target
        statistics) and expected baseline metric performance.

        Args:
            dataset: PyTorch dataset for training.
            testset: Optional PyTorch dataset for testing.

        Returns:
            dict[str, Any]: Summary statistics and baseline metrics.
        """

    def get_extraction_pooling(self) -> str | None:
        """Return temporal pooling mode if representations can be pre-pooled during extraction.

        Returns:
            str | None: Pooling mode ('mean', 'max', 'first', 'last') or None if the task
                requires full sequence representations.
        """
        return None

    def _load_examine_metadata(
        self,
        dataset: Dataset,
        testset: Dataset | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Validate dataset/testset types and extract metadata lists for examine_data."""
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
        """Verify that representations and metadata are non-empty and equal in length."""
        if len(representations) != len(metadata):
            raise TaskError(
                f"Length mismatch: {len(representations)} {split_name} representations vs "
                f"{len(metadata)} {split_name} metadata entries."
            )
        if len(representations) == 0:
            raise TaskError(f"No {split_name} representations provided for evaluation.")

    @staticmethod
    def extract_metadata(dataset: Dataset) -> list[dict[str, Any]]:
        """Extract metadata dictionaries from each sample in the dataset.

        Args:
            dataset: PyTorch dataset.

        Returns:
            list[dict[str, Any]]: List of metadata dictionaries.
        """
        return [dataset[idx]["metadata"] for idx in range(len(dataset))]

    @staticmethod
    def normalize_metric(value: float, m_min: float, m_max: float) -> float:
        """Normalize a raw metric value to [0, 1] using theoretical worst/best bounds.

        Computes M_hat = (M - M^min) / (M^max - M^min), clamped to [0.0, 1.0],
        where M^min is the worst possible value and M^max is the best possible value.

        Args:
            value: Raw metric value M.
            m_min: Worst possible metric bound M^min.
            m_max: Best possible metric bound M^max.

        Returns:
            float: Normalized metric value in [0.0, 1.0].
        """
        normalized = (float(value) - m_min) / (m_max - m_min)
        return float(min(max(normalized, 0.0), 1.0))

    @staticmethod
    def apply_pooling(
        representations: torch.Tensor,
        pooling: str,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> torch.Tensor:
        """Apply temporal pooling across representations of shape (N, T', C').

        When the input tensor exceeds ``chunk_bytes`` in size, pooling is performed in
        sample-wise chunks to avoid paging large memory-mapped representations into RAM
        all at once.

        Args:
            representations: Tensor of shape (N, T', C').
            pooling: Pooling mode ('mean', 'max', 'first', 'last').
            chunk_bytes: Byte threshold above which chunked pooling is used (default: 64 MiB).

        Returns:
            torch.Tensor: Pooled 2D feature matrix of shape (N, C').

        Raises:
            ValueError: If pooling method is unsupported or chunk_bytes is not positive.
        """
        if pooling not in SUPPORTED_POOLING_MODES:
            raise ValueError(
                f"Unknown pooling method '{pooling}'. Choose from 'mean', 'max', 'first', 'last'."
            )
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
            pooled[start:end] = pool_sequence_tensor(
                representations[start:end], pooling
            )
        return pooled
