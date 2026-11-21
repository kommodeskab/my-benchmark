"""Pre-defined TIMIT speech duration regression benchmark."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import prepare_benchmark_datasets
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.timit import TIMITDataset
from audio_benchmark.regressors.models import TransformerBenchmarkRegressor
from audio_benchmark.tasks.regression import RegressionTask


class TIMITSpeechDurationRegressionBenchmark(AudioBenchmark):
    """Pre-defined TIMIT continuous speech duration regression benchmark.

    Evaluates audio representation models on predicting speech duration using
    a global regression task with a Transformer regressor head on the TIMIT
    training and test splits. Audio samples are resampled to 16 kHz and padded
    or cropped to 48,000 samples (3.0 seconds) via BaseDataset.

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
        """Initialize TIMITSpeechDurationRegressionBenchmark."""
        validate_subset_args(max_size, seed)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=TIMITDataset(split="train", data_dir=data_dir),
            test_dataset=TIMITDataset(split="test", data_dir=data_dir),
            train_name="TIMIT train (speech_duration)",
            test_name="TIMIT test (speech_duration)",
            length=48000,
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            dataset=train_ds,
            testset=test_ds,
            task=RegressionTask(
                regressor=TransformerBenchmarkRegressor(),
                target_key="speech_duration",
            ),
            dataset_name=train_ds.dataset_name,
            testset_name=test_ds.dataset_name,
            cache_dir=cache_dir,
            enable_cache=enable_cache,
        )
