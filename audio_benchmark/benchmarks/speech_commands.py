"""Pre-defined Speech Commands classification benchmark."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import (
    global_labels,
    prepare_benchmark_datasets,
)
from audio_benchmark.classifiers.models import RidgeBenchmarkClassifier
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.speechcommands import SpeechCommandsDataset
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


class SpeechCommandsClassificationBenchmark(AudioBenchmark):
    """Speech Commands 35-class spoken command classification benchmark.

    - Data: Speech Commands v0.02 (Hugging Face "Andemand11/SpeechCommands"), official
      training and test splits (speaker-disjoint).
    - Audio: 16 kHz, cropped or zero-padded to 16,000 samples (1 s), and
      normalized to zero mean and unit variance.
    - Task: ``GlobalClassificationTask`` on the command ``label`` (index into ``SPEECHCOMMANDS_LABELS``) with mean pooling and a
      ``RidgeBenchmarkClassifier`` head. Main metric: accuracy.

    Args:
        limit_train_size: Optional cap on the number of training samples. Defaults to 1024; None uses the full split. The subset is a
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
        limit_train_size: int | None = 1024,
        limit_test_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize SpeechCommandsClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        train_data = SpeechCommandsDataset(split="train", data_dir=data_dir)
        test_data = SpeechCommandsDataset(split="test", data_dir=data_dir)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=train_data,
            test_dataset=test_data,
            sample_rate=16000,
            length=16000,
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
