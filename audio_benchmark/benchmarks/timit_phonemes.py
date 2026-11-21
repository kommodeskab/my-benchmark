"""Pre-defined TIMIT phoneme sequence modeling benchmark."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import prepare_benchmark_datasets
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.timit import TIMITDataset
from audio_benchmark.tasks.sequence_modeling import SequenceModelingTask
from audio_benchmark.tasks.sequence_models import TransformerDecoderProbe


class TIMITPhonemeSequenceModelingBenchmark(AudioBenchmark):
    """Pre-defined TIMIT phoneme sequence modeling benchmark.

    Evaluates audio representation models on predicting variable-length phoneme
    sequences using an autoregressive Transformer decoder probe on the TIMIT
    training and test splits. Audio samples are resampled to 16 kHz without
    fixed-length trimming via BaseDataset.

    Args:
        max_size: Optional maximum number of samples to evaluate on for each split.
            If provided, a deterministic random permutation (seed=seed) is used.
        seed: Random seed used for deterministic subset sampling when max_size is set. Defaults to 42.
        data_dir: Directory where TIMIT data is cached.
        cache_dir: Directory path for caching representations. Defaults to ".benchmark_cache".
        enable_cache: Whether to cache extracted representations. Defaults to True.

    Raises:
        ValueError: If max_size is non-positive.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        max_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
        cache_dir: str | Path = ".benchmark_cache",
        enable_cache: bool = True,
    ) -> None:
        """Initialize TIMITPhonemeSequenceModelingBenchmark."""
        validate_subset_args(max_size, seed)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=TIMITDataset(split="train", data_dir=data_dir),
            test_dataset=TIMITDataset(split="test", data_dir=data_dir),
            train_name="TIMIT train (phonemes)",
            test_name="TIMIT test (phonemes)",
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            dataset=train_ds,
            testset=test_ds,
            task=SequenceModelingTask(
                probe=TransformerDecoderProbe(),
                target_key="phonemes",
            ),
            dataset_name=train_ds.dataset_name,
            testset_name=test_ds.dataset_name,
            cache_dir=cache_dir,
            enable_cache=enable_cache,
        )
