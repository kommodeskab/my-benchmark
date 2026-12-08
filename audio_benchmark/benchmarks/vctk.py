"""Pre-defined VCTK gender classification benchmark."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import (
    global_labels,
    prepare_benchmark_datasets,
)
from audio_benchmark.classifiers.models import RidgeBenchmarkClassifier
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.vctk import VCTKDataset
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


class VCTKGenderClassificationBenchmark(AudioBenchmark):
    """VCTK speaker gender classification benchmark.

    - Data: VCTK (Hugging Face "Andemand11/VCTK"), a gender-balanced subset with
      2,048 clips in each of its "train" and "test" splits (1,024 female and 1,024 male
      clips each; the splits have disjoint speakers, about 55 per split).
    - Audio: 16 kHz, cropped or zero-padded to 48,000 samples (3 s), and
      normalized to zero mean and unit variance.
    - Task: ``GlobalClassificationTask`` on the ``gender`` string with mean pooling and a
      ``RidgeBenchmarkClassifier`` head. Main metric: accuracy.

    Args:
        limit_train_size: Optional cap on the number of training samples. Defaults to 64; None uses the full split. The subset is a
            class-stratified selection drawn with ``seed``: every class occurs at least
            once and the class distribution follows the full split.
        limit_test_size: Optional cap on the number of test samples, sampled like the
            training subset. If None, the full test split is used.
        seed: Seed for subset sampling when a size limit is set. Defaults to 42.
        data_dir: Hugging Face download directory for the raw dataset. If None, the
            Hugging Face default is used.

    Raises:
        ValueError: If limit_train_size or limit_test_size is non-positive, or smaller than the number
            of classes.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        limit_train_size: int | None = 64,
        limit_test_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize VCTKGenderClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        train_data = VCTKDataset(split="train", data_dir=data_dir)
        test_data = VCTKDataset(split="test", data_dir=data_dir)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=train_data,
            test_dataset=test_data,
            sample_rate=16000,
            length=48000,
            normalize=True,
            limit_train_size=limit_train_size,
            limit_test_size=limit_test_size,
            seed=seed,
            train_labels=global_labels(train_data.metadata, "gender"),
            test_labels=global_labels(test_data.metadata, "gender"),
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=GlobalClassificationTask(
                classifier=RidgeBenchmarkClassifier(),
                label_key="gender",
            ),
        )
