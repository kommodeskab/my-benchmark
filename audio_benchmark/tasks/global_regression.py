"""Clip-level audio regression task."""

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from audio_benchmark.dataset import validate_dataset
from audio_benchmark.exceptions import InvalidDatasetError
from audio_benchmark.regressors.models import BaseRegressor
from audio_benchmark.tasks.base import (
    BaseTask,
    compute_regression_baseline,
    fit_and_evaluate,
    mean_predictor_r2,
    normalize_metric,
    select_clip_features,
)
from audio_benchmark.utils import validate_pooling


class GlobalRegressionTask(BaseTask):
    """Clip-level regression: predict one continuous target per audio clip.

    Representations are pooled over time to clip-level features (N, C') before
    regression, unless the regressor accepts full sequences.
    """

    metric = "r2"
    m_max = 1.0

    def __init__(
        self,
        regressor: BaseRegressor,
        name: str = "regression",
        target_key: str = "target",
        pooling: str = "mean",
    ):
        """Initialize the GlobalRegressionTask.

        Args:
            regressor: Downstream regressor.
            name: Identifier of the task.
            target_key: Metadata key holding the numeric clip target.
            pooling: Temporal pooling: 'mean', 'max', 'first' or 'last'. Ignored for
                regressors that accept full sequences.

        Raises:
            TypeError: If regressor is not a BaseRegressor.
            ValueError: If pooling is not supported.
        """
        super().__init__(name=name)
        if not isinstance(regressor, BaseRegressor):
            raise TypeError(
                f"regressor must be an instantiated BaseRegressor instance, got {type(regressor).__name__}."
            )
        validate_pooling(pooling)
        self.regressor = regressor
        self.target_key = target_key
        self.pooling = pooling

    def validate_dataset(self, dataset: Dataset) -> None:
        """Check that dataset items contain the target key.

        Args:
            dataset: Dataset to validate.

        Raises:
            InvalidDatasetError: If items are malformed or the target key is missing.
        """
        validate_dataset(dataset, required_metadata_keys=[self.target_key])

    def get_extraction_pooling(self) -> str | None:
        """Return the pooling mode, or None if the regressor needs full sequences.

        Returns:
            str | None: Pooling mode to apply during extraction.
        """
        if self.regressor.accepts_sequence:
            return None
        return self.pooling

    def _extract_targets(
        self, metadata: list[dict[str, Any]], prefix: str
    ) -> list[float]:
        """Return the targets of a split as floats."""
        targets: list[float] = []
        for idx, meta in enumerate(metadata):
            if self.target_key not in meta:
                raise InvalidDatasetError(
                    f"{prefix} at index {idx} metadata does not contain target key '{self.target_key}'."
                )
            try:
                targets.append(float(meta[self.target_key]))
            except (ValueError, TypeError) as e:
                raise InvalidDatasetError(
                    f"{prefix} at index {idx} target '{meta[self.target_key]}' cannot be converted to float: {e}"
                ) from e
        return targets

    def _extract_split_targets(
        self,
        representations: torch.Tensor,
        metadata: list[dict[str, Any]],
        split_name: str,
    ) -> torch.Tensor:
        """Check split lengths and return the targets of a split as a float32 tensor."""
        self._validate_split_lengths(representations, metadata, split_name)
        targets = self._extract_targets(metadata, f"{split_name.capitalize()} sample")
        return torch.as_tensor(targets, dtype=torch.float32)

    def evaluate(
        self,
        train_representations: torch.Tensor,
        train_metadata: list[dict[str, Any]],
        test_representations: torch.Tensor,
        test_metadata: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Train the regressor on clip features and score it on the test split.

        Args:
            train_representations: Tensor of shape (N_train, T', C'), or (N_train, C')
                if pooled during extraction.
            train_metadata: Metadata dict for each train clip.
            test_representations: Tensor of shape (N_test, T', C'), or (N_test, C')
                if pooled during extraction.
            test_metadata: Metadata dict for each test clip.

        Returns:
            dict[str, Any]: Regression metrics.

        Raises:
            TaskError: If representations and metadata are inconsistent.
            InvalidDatasetError: If a target is missing or not numeric.
        """
        y_train = self._extract_split_targets(
            train_representations, train_metadata, "train"
        )
        y_test = self._extract_split_targets(
            test_representations, test_metadata, "test"
        )
        X_train, pooling_name = select_clip_features(
            self.regressor, train_representations, self.pooling
        )
        X_test, _ = select_clip_features(
            self.regressor, test_representations, self.pooling
        )
        metrics, train_metrics, training_time = fit_and_evaluate(
            self.regressor, X_train, y_train, X_test, y_test
        )
        value = float(metrics[self.metric])
        baseline_value = mean_predictor_r2(y_train, y_test)

        return {
            "task": self.name,
            "regressor": self.regressor.__class__.__name__,
            "pooling": pooling_name,
            "value": value,
            "baseline_value": baseline_value,
            "normalized_value": normalize_metric(value, baseline_value, self.m_max),
            "mse": metrics["mse"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
            "pearson_r": metrics["pearson_r"],
            "train_mse": train_metrics["mse"],
            "train_r2": train_metrics["r2"],
            "training_time": training_time,
        }

    def examine_data(
        self,
        dataset: Dataset,
        testset: Dataset | None = None,
    ) -> dict[str, Any]:
        """Summarize the target distribution, with a mean-predictor baseline.

        Args:
            dataset: Training dataset.
            testset: Optional test dataset. If None, the baseline is scored on the
                training dataset.

        Returns:
            dict[str, Any]: Dataset statistics (target statistics cover the training
                split only) and baseline metrics.
        """
        train_metadata, test_metadata = self._load_examine_metadata(dataset, testset)
        y_train = np.array(
            self._extract_targets(train_metadata, "Train sample"), dtype=np.float32
        )
        y_test = (
            np.array(
                self._extract_targets(test_metadata, "Test sample"), dtype=np.float32
            )
            if testset is not None
            else y_train
        )
        baseline = compute_regression_baseline(y_train, y_test, self.metric)
        num_test = len(test_metadata) if testset is not None else 0

        return {
            "task": self.name,
            "total_samples": len(train_metadata) + num_test,
            "train_samples": len(train_metadata),
            "test_samples": num_test,
            "target_key": self.target_key,
            "target_min": float(np.min(y_train)),
            "target_max": float(np.max(y_train)),
            "target_mean": float(np.mean(y_train)),
            "target_std": float(np.std(y_train)),
            **baseline,
        }
