"""Shared split preparation helper for pre-defined benchmarks."""

from torch.utils.data import Dataset

from audio_benchmark.dataset import BaseDataset, deterministic_random_subset


def prepare_benchmark_datasets(
    train_dataset: Dataset,
    test_dataset: Dataset,
    train_name: str,
    test_name: str,
    sample_rate: int = 16000,
    length: int | None = None,
    normalize: bool = True,
    max_size: int | None = None,
    seed: int = 42,
) -> tuple[BaseDataset, BaseDataset]:
    """Deterministically subset and wrap train/test splits with BaseDataset.

    Args:
        train_dataset: Raw training split dataset.
        test_dataset: Raw validation or test split dataset.
        train_name: Explicit dataset name for the training split.
        test_name: Explicit dataset name for the test/validation split.
        sample_rate: Target audio sampling rate in Hz. Defaults to 16000.
        length: Optional fixed audio length in samples. Defaults to None.
        normalize: Whether to normalize waveforms. Defaults to True.
        max_size: Optional cap on samples per split. Defaults to None.
        seed: Random seed for deterministic subsetting. Defaults to 42.

    Returns:
        tuple[BaseDataset, BaseDataset]: Wrapped (train_dataset, test_dataset).
    """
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
