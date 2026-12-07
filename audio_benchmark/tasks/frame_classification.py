"""Frame-level audio classification task."""

from typing import Any

import torch
from torch.utils.data import Dataset

from audio_benchmark.classifiers.models import BaseClassifier
from audio_benchmark.dataset import parse_dataset_item, validate_dataset
from audio_benchmark.exceptions import InvalidDatasetError, TaskError
from audio_benchmark.tasks.base import (
    BaseTask,
    compute_classification_baseline,
    encode_classification_labels,
    fit_and_evaluate,
    fit_label_encoder,
    majority_class_accuracy,
    normalize_metric,
)
from audio_benchmark.tasks.frame_alignment import (
    build_frame_features,
    parse_frame_targets,
)


class FrameClassificationTask(BaseTask):
    """Frame-level classification: predict a label for every frame of a clip.

    Each clip's representations are linearly interpolated to the number of frame
    labels in its metadata, so labels can have any frame rate. The labels themselves
    are never resampled.
    """

    metric = "accuracy"
    m_max = 1.0

    def __init__(
        self,
        classifier: BaseClassifier,
        name: str = "frame_classification",
        label_key: str = "frame_labels",
        ignore_label: Any | None = None,
    ):
        """Initialize the FrameClassificationTask.

        Args:
            classifier: Downstream classifier applied to individual frames.
            name: Identifier of the task.
            label_key: Metadata key holding the per-frame labels (1D torch.Tensor or list).
            ignore_label: Optional label whose frames are excluded from training and
                evaluation (e.g. 0 for unvoiced frames).

        Raises:
            TypeError: If classifier is not a BaseClassifier.
        """
        super().__init__(name=name)
        if not isinstance(classifier, BaseClassifier):
            raise TypeError(
                f"classifier must be an instantiated BaseClassifier instance, got {type(classifier).__name__}."
            )
        self.classifier = classifier
        self.label_key = label_key
        self.ignore_label = ignore_label

    def validate_dataset(self, dataset: Dataset) -> None:
        """Check that dataset items contain valid per-frame labels.

        Args:
            dataset: Dataset to validate.

        Raises:
            InvalidDatasetError: If items are malformed or labels are missing or invalid.
        """
        validate_dataset(dataset, required_metadata_keys=[self.label_key])
        parsed = parse_dataset_item(dataset[0])
        parse_frame_targets(parsed["metadata"][self.label_key], key_name=self.label_key)

    def _parse_clip_labels(
        self, meta: dict[str, Any], idx: int, prefix: str
    ) -> list[Any]:
        """Return the frame labels of one clip."""
        if self.label_key not in meta:
            raise InvalidDatasetError(
                f"{prefix} at index {idx} metadata does not contain '{self.label_key}'."
            )
        return parse_frame_targets(meta[self.label_key], key_name=self.label_key)

    def _prepare_split(
        self,
        representations: torch.Tensor,
        metadata: list[dict[str, Any]],
        split_name: str,
    ) -> tuple[torch.Tensor, list[Any]]:
        """Build frame features and flat labels for a split, dropping ignored frames."""
        self._validate_split_lengths(representations, metadata, split_name)
        prefix = f"{split_name.capitalize()} sample"

        clips: list[tuple[int, int, list[bool] | None]] = []
        flat_labels: list[Any] = []
        for idx, meta in enumerate(metadata):
            labels = self._parse_clip_labels(meta, idx, prefix)
            num_targets = len(labels)
            keep: list[bool] | None = None
            if self.ignore_label is not None:
                keep = [lbl != self.ignore_label for lbl in labels]
                if not any(keep):
                    continue
                labels = [lbl for lbl, k in zip(labels, keep, strict=True) if k]
            clips.append((idx, num_targets, keep))
            flat_labels.extend(labels)

        if not flat_labels:
            raise TaskError(
                f"No valid frames remaining after filtering ignore_label={self.ignore_label!r}."
            )
        X = build_frame_features(representations, metadata, clips, len(flat_labels))
        return X, flat_labels

    def _flat_labels(self, metadata: list[dict[str, Any]], prefix: str) -> list[Any]:
        """Return all frame labels of a split, without ignored frames."""
        labels = [
            lbl
            for idx, meta in enumerate(metadata)
            for lbl in self._parse_clip_labels(meta, idx, prefix)
            if self.ignore_label is None or lbl != self.ignore_label
        ]
        if not labels:
            raise TaskError(
                f"No valid frames remaining after filtering ignore_label={self.ignore_label!r}."
            )
        return labels

    def evaluate(
        self,
        train_representations: torch.Tensor,
        train_metadata: list[dict[str, Any]],
        test_representations: torch.Tensor,
        test_metadata: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Train the classifier on aligned frame features and score it on the test split.

        Args:
            train_representations: Tensor of shape (N_train, T', C').
            train_metadata: Metadata dict for each train clip.
            test_representations: Tensor of shape (N_test, T', C').
            test_metadata: Metadata dict for each test clip.

        Returns:
            dict[str, Any]: Frame-level classification metrics.

        Raises:
            TaskError: If inputs are inconsistent, no frames remain after filtering,
                fewer than 2 classes exist, or train and test do not contain the same
                classes.
        """
        X_train, train_labels = self._prepare_split(
            train_representations, train_metadata, "train"
        )
        X_test, test_labels = self._prepare_split(
            test_representations, test_metadata, "test"
        )
        y_train, y_test = encode_classification_labels(
            train_labels, test_labels, "Frame classification"
        )
        metrics, train_metrics, training_time = fit_and_evaluate(
            self.classifier, X_train, y_train, X_test, y_test
        )
        value = float(metrics[self.metric])
        baseline_value = majority_class_accuracy(y_train, y_test)

        return {
            "task": self.name,
            "classifier": self.classifier.__class__.__name__,
            "value": value,
            "baseline_value": baseline_value,
            "normalized_value": normalize_metric(value, baseline_value, self.m_max),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "micro_f1": metrics["micro_f1"],
            "train_accuracy": train_metrics["accuracy"],
            "training_time": training_time,
        }

    def examine_data(
        self,
        dataset: Dataset,
        testset: Dataset | None = None,
    ) -> dict[str, Any]:
        """Summarize clip/frame counts and class distribution, with a majority-class baseline.

        Args:
            dataset: Training dataset.
            testset: Optional test dataset. If None, the baseline is scored on the
                training dataset.

        Returns:
            dict[str, Any]: Dataset statistics and baseline metrics. 'frame_length' is
                the number of frame labels in the first training clip.
        """
        train_metadata, test_metadata = self._load_examine_metadata(dataset, testset)
        train_labels = self._flat_labels(train_metadata, "Train sample")
        test_labels = (
            self._flat_labels(test_metadata, "Test sample")
            if testset is not None
            else train_labels
        )
        encoder = fit_label_encoder(train_labels + test_labels, "Frame classification")
        train_counts, baseline = compute_classification_baseline(
            train_labels, test_labels, encoder, self.metric
        )
        frame_length = len(
            self._parse_clip_labels(train_metadata[0], 0, "Train sample")
        )
        classes = [str(c) for c in encoder.classes_]
        num_test_clips = len(test_metadata) if testset is not None else 0
        num_test_frames = len(test_labels) if testset is not None else 0

        return {
            "task": self.name,
            "total_clips": len(train_metadata) + num_test_clips,
            "train_clips": len(train_metadata),
            "test_clips": num_test_clips,
            "frame_length": frame_length,
            "total_frames": len(train_labels) + num_test_frames,
            "train_frames": len(train_labels),
            "test_frames": num_test_frames,
            "num_classes": len(classes),
            "classes": classes,
            "class_counts": {str(c): int(cnt) for c, cnt in train_counts.items()},
            **baseline,
        }
