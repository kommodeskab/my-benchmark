"""Pre-defined Speech Commands classification benchmark."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import prepare_benchmark_datasets
from audio_benchmark.classifiers.models import RidgeBenchmarkClassifier
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.speechcommands import SpeechCommandsDataset
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


class SpeechCommandsClassificationBenchmark(AudioBenchmark):
    """Speech Commands 35-class spoken command classification benchmark.

    - Data: Speech Commands v0.02 via ``torchaudio.datasets.SPEECHCOMMANDS``, official
      training and validation split lists.
    - Audio: resampled to 16 kHz, cropped or zero-padded to 16,000 samples (1 s), and
      normalized to zero mean and unit variance.
    - Task: ``GlobalClassificationTask`` on the command word with mean pooling and a
      ``RidgeBenchmarkClassifier`` head. Main metric: accuracy.

    Args:
        max_size: Optional cap on the number of samples per split. The subset is a
            deterministic random permutation drawn with ``seed``.
        seed: Seed for subset sampling when ``max_size`` is set. Defaults to 42.
        data_dir: Root directory where Speech Commands is stored or downloaded to.
            Defaults to "./data".
        cache_dir: Directory for caching representations. Defaults to ".benchmark_cache".
        enable_cache: Whether to cache extracted representations. Defaults to True.
        download: Whether to download data files if not present. Defaults to True.

    Raises:
        ValueError: If max_size is non-positive.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        max_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path = "./data",
        cache_dir: str | Path = ".benchmark_cache",
        enable_cache: bool = True,
        download: bool = True,
    ) -> None:
        """Initialize SpeechCommandsClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(max_size, seed)
        train_ds, val_ds = prepare_benchmark_datasets(
            train_dataset=SpeechCommandsDataset(
                split="train", data_dir=data_dir, download=download
            ),
            test_dataset=SpeechCommandsDataset(
                split="val", data_dir=data_dir, download=download
            ),
            train_name="Speech Commands train",
            test_name="Speech Commands val",
            sample_rate=16000,
            length=16000,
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
