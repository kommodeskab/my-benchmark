"""Pre-defined VCTK gender classification benchmark."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import prepare_benchmark_datasets
from audio_benchmark.classifiers.models import RidgeBenchmarkClassifier
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.vctk import VCTKDataset
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


class VCTKGenderClassificationBenchmark(AudioBenchmark):
    """VCTK speaker gender classification benchmark.

    - Data: VCTK (Hugging Face "badayvedat/VCTK"), its "train" and "validation" splits.
    - Audio: resampled to 16 kHz, cropped or zero-padded to 48,000 samples (3 s), and
      normalized to zero mean and unit variance.
    - Task: ``GlobalClassificationTask`` on the ``gender`` string with mean pooling and a
      ``RidgeBenchmarkClassifier`` head. Main metric: accuracy.

    Args:
        max_size: Optional cap on the number of samples per split. The subset is a
            deterministic random permutation drawn with ``seed``.
        seed: Seed for subset sampling when ``max_size`` is set. Defaults to 42.
        data_dir: Hugging Face download directory for the raw dataset. If None, the
            Hugging Face default is used.

    Raises:
        ValueError: If max_size is non-positive.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        max_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize VCTKGenderClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(max_size, seed)
        train_ds, val_ds = prepare_benchmark_datasets(
            train_dataset=VCTKDataset(split="train", data_dir=data_dir),
            test_dataset=VCTKDataset(split="val", data_dir=data_dir),
            sample_rate=16000,
            length=48000,
            normalize=True,
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=val_ds,
            task=GlobalClassificationTask(
                classifier=RidgeBenchmarkClassifier(),
                label_key="gender",
            ),
        )
