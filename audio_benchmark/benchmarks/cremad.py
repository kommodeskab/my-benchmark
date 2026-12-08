"""Pre-defined CREMA-D emotion classification benchmark."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import (
    global_labels,
    prepare_benchmark_datasets,
)
from audio_benchmark.classifiers.models import RidgeBenchmarkClassifier
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.cremad import CREMADDataset
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


class CREMADClassificationBenchmark(AudioBenchmark):
    """CREMA-D 6-class emotion classification benchmark.

    - Data: CREMA-D (Hugging Face "Andemand11/CREMA-D"), fixed actor-independent ~80/20
      train/test split with matched gender ratios.
    - Audio: 16 kHz, cropped or zero-padded to 48,000 samples (3 s), and
      normalized to zero mean and unit variance.
    - Task: ``GlobalClassificationTask`` on the emotion ``label`` with mean pooling and a
      ``RidgeBenchmarkClassifier`` head. Main metric: accuracy.

    Args:
        limit_train_size: Optional cap on the number of training samples. Defaults to 256; None uses the full split. The subset is a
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
        limit_train_size: int | None = 256,
        limit_test_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize CREMADClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        train_data = CREMADDataset(split="train", data_dir=data_dir)
        test_data = CREMADDataset(split="test", data_dir=data_dir)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=train_data,
            test_dataset=test_data,
            sample_rate=16000,
            length=48000,
            normalize=True,
            limit_train_size=limit_train_size,
            limit_test_size=limit_test_size,
            seed=seed,
            train_labels=global_labels(train_data.metadata, "label"),
            test_labels=global_labels(test_data.metadata, "label"),
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=GlobalClassificationTask(
                classifier=RidgeBenchmarkClassifier(),
                label_key="label",
            ),
        )
