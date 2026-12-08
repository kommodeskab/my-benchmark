"""Pre-defined PTDB-TUG pitch and voice activity classification benchmarks."""

from pathlib import Path
from typing import Any

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import prepare_benchmark_datasets
from audio_benchmark.classifiers.models import RidgeBenchmarkClassifier
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.ptdb import PTDBTUGDataset
from audio_benchmark.tasks.frame_classification import FrameClassificationTask


def _pitch_class_labels(metadata: list[dict[str, Any]]) -> list[list[int]]:
    """Return the voiced pitch class of every frame of every clip (unvoiced excluded)."""
    return [meta["cents_class"][meta["cents_class"] > 0].tolist() for meta in metadata]


def _voice_activity_labels(metadata: list[dict[str, Any]]) -> list[list[int]]:
    """Return the voiced (1) / unvoiced (0) label of every frame of every clip."""
    return [(meta["voice_activity"] > 0).long().tolist() for meta in metadata]


class PTDBPitchClassificationBenchmark(AudioBenchmark):
    """PTDB-TUG frame-level pitch classification benchmark.

    - Data: PTDB-TUG (Hugging Face "Andemand11/PTDB-TUG"), fixed
      speaker-disjoint split (16 train speakers, 4 test speakers). Each clip is trimmed to its voiced region plus
      10 annotation frames on each side, so clips contain little silence.
    - Audio: 16 kHz and normalized to zero mean and unit variance; clips keep
      their own length.
    - Task: ``FrameClassificationTask`` on ``cents_class`` (12 equal-frequency pitch bins,
      one label per 10 ms frame) with a ``RidgeBenchmarkClassifier`` head.
      Unvoiced frames (class 0) are excluded from both training and scoring via
      ``ignore_label=0``. Main metric: frame accuracy.

    Args:
        limit_train_size: Optional cap on the number of training samples. Defaults to 64; None uses the full split. The subset is a
            class-stratified selection drawn with ``seed`` over the per-frame pitch classes:
            every class occurs at least once and the frame class distribution follows the
            full split.
        limit_test_size: Optional cap on the number of test samples, sampled like the
            training subset. If None, the full test split is used.
        seed: Seed for subset sampling when a size limit is set. Defaults to 42.
        data_dir: Hugging Face download directory for the raw dataset. If None, the
            Hugging Face default is used.

    Raises:
        ValueError: If limit_train_size or limit_test_size is non-positive, or too small
            to keep every class.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        limit_train_size: int | None = 64,
        limit_test_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize PTDBPitchClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        train_data = PTDBTUGDataset(split="train", data_dir=data_dir)
        test_data = PTDBTUGDataset(split="test", data_dir=data_dir)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=train_data,
            test_dataset=test_data,
            sample_rate=16000,
            length=None,
            normalize=True,
            limit_train_size=limit_train_size,
            limit_test_size=limit_test_size,
            seed=seed,
            train_labels=_pitch_class_labels(train_data.metadata),
            test_labels=_pitch_class_labels(test_data.metadata),
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=FrameClassificationTask(
                classifier=RidgeBenchmarkClassifier(),
                label_key="cents_class",
                ignore_label=0,
            ),
        )


class PTDBVoiceActivityClassificationBenchmark(AudioBenchmark):
    """PTDB-TUG frame-level voice activity classification benchmark.

    - Data: PTDB-TUG (Hugging Face "Andemand11/PTDB-TUG"), fixed
      speaker-disjoint split (16 train speakers, 4 test speakers). Each clip is trimmed to its voiced region plus
      10 annotation frames on each side, so clips contain little silence.
    - Audio: 16 kHz and normalized to zero mean and unit variance; clips keep
      their own length.
    - Task: ``FrameClassificationTask`` on ``voice_activity`` (voiced/unvoiced, one label
      per 10 ms frame) with a ``RidgeBenchmarkClassifier`` head. Main metric: frame
      accuracy.

    Args:
        limit_train_size: Optional cap on the number of training samples. Defaults to 16; None uses the full split. The subset is a
            class-stratified selection drawn with ``seed`` over the per-frame voiced and
            unvoiced labels, so the frame class distribution follows the full split.
        limit_test_size: Optional cap on the number of test samples, sampled like the
            training subset. If None, the full test split is used.
        seed: Seed for subset sampling when a size limit is set. Defaults to 42.
        data_dir: Hugging Face download directory for the raw dataset. If None, the
            Hugging Face default is used.

    Raises:
        ValueError: If limit_train_size or limit_test_size is non-positive, or too small
            to keep every class.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        limit_train_size: int | None = 16,
        limit_test_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize PTDBVoiceActivityClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        train_data = PTDBTUGDataset(split="train", data_dir=data_dir)
        test_data = PTDBTUGDataset(split="test", data_dir=data_dir)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=train_data,
            test_dataset=test_data,
            sample_rate=16000,
            length=None,
            normalize=True,
            limit_train_size=limit_train_size,
            limit_test_size=limit_test_size,
            seed=seed,
            train_labels=_voice_activity_labels(train_data.metadata),
            test_labels=_voice_activity_labels(test_data.metadata),
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=FrameClassificationTask(
                classifier=RidgeBenchmarkClassifier(),
                label_key="voice_activity",
            ),
        )
