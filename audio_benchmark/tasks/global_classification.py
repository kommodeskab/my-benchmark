"""Clip-level audio classification task."""

from typing import Any

import torch
from torch.utils.data import Dataset

from audio_benchmark.classifiers.models import BaseClassifier
from audio_benchmark.dataset import validate_dataset
from audio_benchmark.exceptions import InvalidDatasetError
from audio_benchmark.tasks.base import (
    BaseTask,
    compute_classification_baseline,
    encode_classification_labels,
    fit_and_evaluate,
    fit_label_encoder,
    majority_class_accuracy,
    normalize_metric,
    select_clip_features,
)
from audio_benchmark.utils import validate_pooling


class GlobalClassificationTask(BaseTask):
    """Clip-level classification: predict one label per audio clip.

    Representations are pooled over time to clip-level features (N, C') before
    classification, unless the classifier accepts full sequences.
    """

    metric = "accuracy"
    m_max = 1.0

    def __init__(
        self,
        classifier: BaseClassifier,
        name: str = "global_classification",
        label_key: str = "label",
        pooling: str = "mean",
    ):
        """Initialize the GlobalClassificationTask.

        Args:
            classifier: Downstream classifier.
            name: Identifier of the task.
            label_key: Metadata key holding the clip label.
            pooling: Temporal pooling: 'mean', 'max', 'first' or 'last'. Ignored for
                classifiers that accept full sequences.

        Raises:
            TypeError: If classifier is not a BaseClassifier.
            ValueError: If pooling is not supported.
        """
        super().__init__(name=name)
        if not isinstance(classifier, BaseClassifier):
            raise TypeError(
                f"classifier must be an instantiated BaseClassifier instance, got {type(classifier).__name__}."
            )
        validate_pooling(pooling)
        self.classifier = classifier
        self.label_key = label_key
        self.pooling = pooling

    def validate_dataset(self, dataset: Dataset) -> None:
        """Check that dataset items contain the label key.

        Args:
            dataset: Dataset to validate.

        Raises:
            InvalidDatasetError: If items are malformed or the label key is missing.
        """
        validate_dataset(dataset, required_metadata_keys=[self.label_key])

    def get_extraction_pooling(self) -> str | None:
        """Return the pooling mode, or None if the classifier needs full sequences.

        Returns:
            str | None: Pooling mode to apply during extraction.
        """
        if self.classifier.accepts_sequence:
            return None
        return self.pooling

    def _extract_split_labels(
        self,
        representations: torch.Tensor,
        metadata: list[dict[str, Any]],
        split_name: str,
    ) -> list[Any]:
        """Check split lengths and return the raw labels of a split."""
        self._validate_split_lengths(representations, metadata, split_name)
        labels: list[Any] = []
        for idx, meta in enumerate(metadata):
            if self.label_key not in meta:
                raise InvalidDatasetError(
                    f"{split_name.capitalize()} sample at index {idx} metadata does not contain label key '{self.label_key}'."
                )
            labels.append(meta[self.label_key])
        return labels

    def evaluate(
        self,
        train_representations: torch.Tensor,
        train_metadata: list[dict[str, Any]],
        test_representations: torch.Tensor,
        test_metadata: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Train the classifier on clip features and score it on the test split.

        Args:
            train_representations: Tensor of shape (N_train, T', C'), or (N_train, C')
                if pooled during extraction.
            train_metadata: Metadata dict for each train clip.
            test_representations: Tensor of shape (N_test, T', C'), or (N_test, C')
                if pooled during extraction.
            test_metadata: Metadata dict for each test clip.

        Returns:
            dict[str, Any]: Classification metrics.

        Raises:
            TaskError: If inputs are inconsistent, fewer than 2 classes exist, or
                train and test do not contain the same classes.
            InvalidDatasetError: If a label is missing.
        """
        train_labels = self._extract_split_labels(
            train_representations, train_metadata, "train"
        )
        test_labels = self._extract_split_labels(
            test_representations, test_metadata, "test"
        )
        y_train, y_test = encode_classification_labels(
            train_labels, test_labels, "Global classification"
        )
        X_train, pooling_name = select_clip_features(
            self.classifier, train_representations, self.pooling
        )
        X_test, _ = select_clip_features(
            self.classifier, test_representations, self.pooling
        )
        metrics, train_metrics, training_time = fit_and_evaluate(
            self.classifier, X_train, y_train, X_test, y_test
        )
        value = float(metrics[self.metric])
        baseline_value = majority_class_accuracy(y_train, y_test)

        return {
            "task": self.name,
            "classifier": self.classifier.__class__.__name__,
            "pooling": pooling_name,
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
        """Summarize the class distribution, with a majority-class baseline.

        Args:
            dataset: Training dataset.
            testset: Optional test dataset. If None, the baseline is scored on the
                training dataset.

        Returns:
            dict[str, Any]: Dataset statistics and baseline metrics.
        """
        train_metadata, test_metadata = self._load_examine_metadata(dataset, testset)
        train_labels = [m[self.label_key] for m in train_metadata]
        test_labels = [m[self.label_key] for m in test_metadata]
        encoder = fit_label_encoder(train_labels + test_labels, "Global classification")
        train_counts, baseline = compute_classification_baseline(
            train_labels, test_labels, encoder, self.metric
        )
        classes = [str(c) for c in encoder.classes_]
        num_test = len(test_metadata) if testset is not None else 0

        return {
            "task": self.name,
            "total_samples": len(train_metadata) + num_test,
            "train_samples": len(train_metadata),
            "test_samples": num_test,
            "num_classes": len(classes),
            "classes": classes,
            "class_counts": {str(c): int(train_counts[c]) for c in encoder.classes_},
            **baseline,
        }
