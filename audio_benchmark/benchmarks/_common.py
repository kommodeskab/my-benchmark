"""Shared split preparation helper for pre-defined benchmarks."""

from torch.utils.data import Dataset

from audio_benchmark.dataset import BaseDataset, deterministic_random_subset


def prepare_benchmark_datasets(
    train_dataset: Dataset,
    test_dataset: Dataset,
    sample_rate: int,
    length: int | None,
    normalize: bool,
    max_size: int | None,
    seed: int,
) -> tuple[BaseDataset, BaseDataset]:
    """Deterministically subset and wrap train/test splits with BaseDataset.

    Args:
        train_dataset: Raw training split dataset.
        test_dataset: Raw validation or test split dataset.
        sample_rate: Target audio sampling rate in Hz.
        length: Fixed audio length in samples (crop/pad), or None to keep clip lengths.
        normalize: Whether to normalize waveforms to zero mean and unit variance.
        max_size: Optional cap on samples per split.
        seed: Random seed for deterministic subsetting.

    Returns:
        tuple[BaseDataset, BaseDataset]: Wrapped (train_dataset, test_dataset).
    """
    train_sub = deterministic_random_subset(train_dataset, max_size=max_size, seed=seed)
    test_sub = deterministic_random_subset(test_dataset, max_size=max_size, seed=seed)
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
