"""Pre-defined PTDB-TUG pitch and voice activity classification benchmarks."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import prepare_benchmark_datasets
from audio_benchmark.classifiers.models import RidgeBenchmarkClassifier
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.ptdb import PTDBTUGDataset
from audio_benchmark.tasks.frame_classification import FrameClassificationTask


class PTDBPitchClassificationBenchmark(AudioBenchmark):
    """PTDB-TUG frame-level pitch classification benchmark.

    - Data: PTDB-TUG (Hugging Face "gilkeyio/ptdb-tug"), 80/20 random train/validation
      split with a fixed split seed of 42. Each clip is trimmed to its voiced region plus
      10 annotation frames on each side, so clips contain little silence.
    - Audio: resampled to 16 kHz and normalized to zero mean and unit variance; clips keep
      their own length.
    - Task: ``FrameClassificationTask`` on ``cents_class`` (10 equal-width cents bins over
      55-550 Hz, one label per 10 ms frame) with a ``RidgeBenchmarkClassifier`` head.
      Unvoiced frames (class 0) are excluded from both training and scoring via
      ``ignore_label=0``. Main metric: frame accuracy.

    Args:
        max_size: Optional cap on the number of samples per split. The subset is a
            deterministic random permutation drawn with ``seed``.
        seed: Seed for subset sampling when ``max_size`` is set. Defaults to 42.
        data_dir: Hugging Face cache directory. If None, the default Hugging Face cache is used.
        cache_dir: Directory for caching representations. Defaults to ".benchmark_cache".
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
        """Initialize PTDBPitchClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(max_size, seed)
        train_ds, val_ds = prepare_benchmark_datasets(
            train_dataset=PTDBTUGDataset(split="train", data_dir=data_dir, seed=42),
            test_dataset=PTDBTUGDataset(split="val", data_dir=data_dir, seed=42),
            train_name="PTDB-TUG train",
            test_name="PTDB-TUG val",
            sample_rate=16000,
            length=None,
            normalize=True,
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=val_ds,
            task=FrameClassificationTask(
                classifier=RidgeBenchmarkClassifier(),
                label_key="cents_class",
                ignore_label=0,
            ),
            train_name=train_ds.dataset_name,
            test_name=val_ds.dataset_name,
            cache_dir=cache_dir,
            enable_cache=enable_cache,
        )


class PTDBVoiceActivityClassificationBenchmark(AudioBenchmark):
    """PTDB-TUG frame-level voice activity classification benchmark.

    - Data: PTDB-TUG (Hugging Face "gilkeyio/ptdb-tug"), 80/20 random train/validation
      split with a fixed split seed of 42. Each clip is trimmed to its voiced region plus
      10 annotation frames on each side, so clips contain little silence.
    - Audio: resampled to 16 kHz and normalized to zero mean and unit variance; clips keep
      their own length.
    - Task: ``FrameClassificationTask`` on ``voice_activity`` (voiced/unvoiced, one label
      per 10 ms frame) with a ``RidgeBenchmarkClassifier`` head. Main metric: frame
      accuracy.

    Args:
        max_size: Optional cap on the number of samples per split. The subset is a
            deterministic random permutation drawn with ``seed``.
        seed: Seed for subset sampling when ``max_size`` is set. Defaults to 42.
        data_dir: Hugging Face cache directory. If None, the default Hugging Face cache is used.
        cache_dir: Directory for caching representations. Defaults to ".benchmark_cache".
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
        """Initialize PTDBVoiceActivityClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(max_size, seed)
        train_ds, val_ds = prepare_benchmark_datasets(
            train_dataset=PTDBTUGDataset(split="train", data_dir=data_dir, seed=42),
            test_dataset=PTDBTUGDataset(split="val", data_dir=data_dir, seed=42),
            train_name="PTDB-TUG train",
            test_name="PTDB-TUG val",
            sample_rate=16000,
            length=None,
            normalize=True,
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=val_ds,
            task=FrameClassificationTask(
                classifier=RidgeBenchmarkClassifier(),
                label_key="voice_activity",
            ),
            train_name=train_ds.dataset_name,
            test_name=val_ds.dataset_name,
            cache_dir=cache_dir,
            enable_cache=enable_cache,
        )
