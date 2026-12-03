"""Pre-defined CREMA-D emotion classification benchmark."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import prepare_benchmark_datasets
from audio_benchmark.classifiers.models import RidgeBenchmarkClassifier
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.cremad import CREMADDataset
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


class CREMADClassificationBenchmark(AudioBenchmark):
    """CREMA-D 6-class emotion classification benchmark.

    - Data: CREMA-D (Hugging Face "AbstractTTS/CREMA-D"), 80/20 random train/validation
      split with a fixed split seed of 42.
    - Audio: resampled to 16 kHz, cropped or zero-padded to 48,000 samples (3 s), and
      normalized to zero mean and unit variance.
    - Task: ``GlobalClassificationTask`` on ``major_emotion`` with mean pooling and a
      ``RidgeBenchmarkClassifier`` head. Main metric: accuracy.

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
        """Initialize CREMADClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(max_size, seed)
        train_ds, val_ds = prepare_benchmark_datasets(
            train_dataset=CREMADDataset(split="train", data_dir=data_dir, seed=42),
            test_dataset=CREMADDataset(split="val", data_dir=data_dir, seed=42),
            train_name="CREMA-D train",
            test_name="CREMA-D val",
            sample_rate=16000,
            length=48000,
            normalize=True,
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=val_ds,
            task=GlobalClassificationTask(classifier=RidgeBenchmarkClassifier()),
            train_name=train_ds.dataset_name,
            test_name=val_ds.dataset_name,
            cache_dir=cache_dir,
            enable_cache=enable_cache,
        )
