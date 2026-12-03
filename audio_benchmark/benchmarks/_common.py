"""Shared split preparation helper for pre-defined benchmarks."""

from torch.utils.data import Dataset

from audio_benchmark.dataset import BaseDataset, deterministic_random_subset


def prepare_benchmark_datasets(
    train_dataset: Dataset,
    test_dataset: Dataset,
    train_name: str,
    test_name: str,
    sample_rate: int,
    length: int | None,
    normalize: bool,
    max_size: int | None,
    seed: int,
) -> tuple[BaseDataset, BaseDataset]:
    """Deterministically subset and wrap train/test splits with BaseDataset.

    When ``max_size`` is set, the subset parameters are appended to both split names so
    that representations of different subsets never share a cache entry.

    Args:
        train_dataset: Raw training split dataset.
        test_dataset: Raw validation or test split dataset.
        train_name: Name of the full training split.
        test_name: Name of the full test/validation split.
        sample_rate: Target audio sampling rate in Hz.
        length: Fixed audio length in samples (crop/pad), or None to keep clip lengths.
        normalize: Whether to normalize waveforms to zero mean and unit variance.
        max_size: Optional cap on samples per split.
        seed: Random seed for deterministic subsetting.

    Returns:
        tuple[BaseDataset, BaseDataset]: Wrapped (train_dataset, test_dataset).
    """
    if max_size is not None:
        suffix = f" (max_size={max_size}, seed={seed})"
        train_name += suffix
        test_name += suffix
    train_sub = deterministic_random_subset(train_dataset, max_size=max_size, seed=seed)
    test_sub = deterministic_random_subset(test_dataset, max_size=max_size, seed=seed)
    return (
        BaseDataset(
            dataset=train_sub,
            dataset_name=train_name,
            sample_rate=sample_rate,
            length=length,
            normalize=normalize,
        ),
        BaseDataset(
            dataset=test_sub,
            dataset_name=test_name,
            sample_rate=sample_rate,
            length=length,
            normalize=normalize,
        ),
    )
