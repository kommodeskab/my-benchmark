"""Shared split preparation helper for pre-defined benchmarks."""

from collections.abc import Sequence
from typing import Any

from torch.utils.data import Dataset

from audio_benchmark.dataset import (
    BaseDataset,
    deterministic_random_subset,
    stratified_subset,
)


def global_labels(metadata: list[dict[str, Any]], label_key: str) -> list[list[Any]]:
    """Return each clip's single class label as a one-element list.

    Args:
        metadata: Metadata dict of every clip.
        label_key: Metadata key holding the clip label.

    Returns:
        list[list[Any]]: One list with the clip label per clip.
    """
    return [[meta[label_key]] for meta in metadata]


def _subset(
    dataset: Dataset,
    labels: Sequence[Sequence[Any]] | None,
    max_size: int | None,
    seed: int,
) -> Dataset:
    if labels is None:
        return deterministic_random_subset(dataset, max_size=max_size, seed=seed)
    return stratified_subset(dataset, labels, max_size=max_size, seed=seed)


def prepare_benchmark_datasets(
    train_dataset: Dataset,
    test_dataset: Dataset,
    sample_rate: int,
    length: int | None,
    normalize: bool,
    limit_train_size: int | None,
    limit_test_size: int | None,
    seed: int,
    train_labels: Sequence[Sequence[Any]] | None = None,
    test_labels: Sequence[Sequence[Any]] | None = None,
) -> tuple[BaseDataset, BaseDataset]:
    """Deterministically subset and wrap train/test splits with BaseDataset.

    Args:
        train_dataset: Raw training split dataset.
        test_dataset: Raw validation or test split dataset.
        sample_rate: Target audio sampling rate in Hz.
        length: Fixed audio length in samples (crop/pad), or None to keep clip lengths.
        normalize: Whether to normalize waveforms to zero mean and unit variance.
        limit_train_size: Optional cap on training samples.
        limit_test_size: Optional cap on test samples.
        seed: Random seed for deterministic subsetting.
        train_labels: Optional list of class labels per sample of ``train_dataset`` (one
            label for global classification, one per frame for frame-wise classification).
            If given, the training subset is class-stratified instead of uniformly random.
        test_labels: Optional class labels per sample of ``test_dataset``, used like
            ``train_labels``.

    Returns:
        tuple[BaseDataset, BaseDataset]: Wrapped (train_dataset, test_dataset).
    """
    train_sub = _subset(train_dataset, train_labels, limit_train_size, seed)
    test_sub = _subset(test_dataset, test_labels, limit_test_size, seed)
    return (
        BaseDataset(
            dataset=train_sub,
            sample_rate=sample_rate,
            length=length,
            normalize=normalize,
        ),
        BaseDataset(
            dataset=test_sub,
            sample_rate=sample_rate,
            length=length,
            normalize=normalize,
        ),
    )
