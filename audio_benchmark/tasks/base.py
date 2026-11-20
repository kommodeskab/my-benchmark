"""Base interface for benchmark tasks."""

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch.utils.data import Dataset

_POOLING_CHUNK_BYTES = 64 * 1024 * 1024


def _pool_slice(representations: torch.Tensor, pooling: str) -> torch.Tensor:
    """Apply pooling to a single tensor slice of shape (B, T', C')."""
    if pooling == "mean":
        return representations.mean(dim=1)
    if pooling == "max":
        return representations.amax(dim=1)
    if pooling == "first":
        return representations[:, 0, :]
    if pooling == "last":
        return representations[:, -1, :]
    raise ValueError(
        f"Unknown pooling method '{pooling}'. Choose from 'mean', 'max', 'first', 'last'."
    )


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
        chunk_bytes: int = _POOLING_CHUNK_BYTES,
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
        if pooling not in ("mean", "max", "first", "last"):
            raise ValueError(
                f"Unknown pooling method '{pooling}'. Choose from 'mean', 'max', 'first', 'last'."
            )
        if (
            isinstance(chunk_bytes, bool)
            or not isinstance(chunk_bytes, int)
            or chunk_bytes <= 0
        ):
            raise ValueError(
                f"chunk_bytes must be a positive integer, got {chunk_bytes!r}."
            )

        total_bytes = representations.numel() * representations.element_size()
        if total_bytes <= chunk_bytes or representations.shape[0] <= 1:
            return _pool_slice(representations, pooling)

        num_samples = representations.shape[0]
        num_channels = representations.shape[2]
        bytes_per_sample = (
            representations.shape[1] * num_channels * representations.element_size()
        )
        chunk_size = (
            max(1, chunk_bytes // bytes_per_sample)
            if bytes_per_sample > 0
            else num_samples
        )

        pooled = torch.empty(
            (num_samples, num_channels),
            dtype=representations.dtype,
            device=representations.device,
        )
        for start in range(0, num_samples, chunk_size):
            end = min(start + chunk_size, num_samples)
            pooled[start:end] = _pool_slice(representations[start:end], pooling)
        return pooled
