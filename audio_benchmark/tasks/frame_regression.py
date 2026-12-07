"""Frame-level audio regression task."""

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from audio_benchmark.dataset import parse_dataset_item, validate_dataset
from audio_benchmark.exceptions import InvalidDatasetError
from audio_benchmark.regressors.models import BaseRegressor
from audio_benchmark.tasks.base import (
    BaseTask,
    compute_regression_baseline,
    fit_and_evaluate,
    mean_predictor_r2,
    normalize_metric,
)
from audio_benchmark.tasks.frame_alignment import (
    build_frame_features,
    parse_frame_targets,
)


class FrameRegressionTask(BaseTask):
    """Frame-level regression: predict a continuous target for every frame of a clip.

    Each clip's representations are linearly interpolated to the number of frame
    targets in its metadata, so targets can have any frame rate. The targets
    themselves are never resampled.
    """

    metric = "r2"
    m_max = 1.0

    def __init__(
        self,
        regressor: BaseRegressor,
        name: str = "frame_regression",
        target_key: str = "frame_targets",
    ):
        """Initialize the FrameRegressionTask.

        Args:
            regressor: Downstream regressor applied to individual frames.
            name: Identifier of the task.
            target_key: Metadata key holding the per-frame targets (1D torch.Tensor or list).

        Raises:
            TypeError: If regressor is not a BaseRegressor.
        """
        super().__init__(name=name)
        if not isinstance(regressor, BaseRegressor):
            raise TypeError(
                f"regressor must be an instantiated BaseRegressor instance, got {type(regressor).__name__}."
            )
        self.regressor = regressor
        self.target_key = target_key

    def validate_dataset(self, dataset: Dataset) -> None:
        """Check that dataset items contain valid numeric per-frame targets.

        Args:
            dataset: Dataset to validate.

        Raises:
            InvalidDatasetError: If items are malformed or targets are missing or invalid.
        """
        validate_dataset(dataset, required_metadata_keys=[self.target_key])
        parsed = parse_dataset_item(dataset[0])
        self._parse_clip_targets(parsed["metadata"], 0, "Sample")

    def _parse_clip_targets(
        self, meta: dict[str, Any], idx: int, prefix: str
    ) -> list[float]:
        """Return the frame targets of one clip as floats."""
        if self.target_key not in meta:
            raise InvalidDatasetError(
                f"{prefix} at index {idx} metadata does not contain '{self.target_key}'."
            )
        raw_targets = parse_frame_targets(
            meta[self.target_key], key_name=self.target_key
        )
        try:
            return [float(t) for t in raw_targets]
        except (ValueError, TypeError) as e:
            raise InvalidDatasetError(
                f"{prefix} at index {idx} frame target in '{self.target_key}' "
                f"cannot be converted to float: {e}"
            ) from e

    def _flat_targets(self, metadata: list[dict[str, Any]], prefix: str) -> list[float]:
        """Return all frame targets of a split as one flat list."""
        return [
            t
            for idx, meta in enumerate(metadata)
            for t in self._parse_clip_targets(meta, idx, prefix)
        ]

    def _prepare_split(
        self,
        representations: torch.Tensor,
        metadata: list[dict[str, Any]],
        split_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build frame features and flat float32 targets for a split."""
        self._validate_split_lengths(representations, metadata, split_name)
        prefix = f"{split_name.capitalize()} sample"

        clips: list[tuple[int, int, list[bool] | None]] = []
        flat_targets: list[float] = []
        for idx, meta in enumerate(metadata):
            targets = self._parse_clip_targets(meta, idx, prefix)
            clips.append((idx, len(targets), None))
            flat_targets.extend(targets)

        X = build_frame_features(representations, metadata, clips, len(flat_targets))
        return X, torch.as_tensor(flat_targets, dtype=torch.float32)

    def evaluate(
        self,
        train_representations: torch.Tensor,
        train_metadata: list[dict[str, Any]],
        test_representations: torch.Tensor,
        test_metadata: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Train the regressor on aligned frame features and score it on the test split.

        Args:
            train_representations: Tensor of shape (N_train, T', C').
            train_metadata: Metadata dict for each train clip.
            test_representations: Tensor of shape (N_test, T', C').
            test_metadata: Metadata dict for each test clip.

        Returns:
            dict[str, Any]: Frame-level regression metrics.

        Raises:
            TaskError: If representations and metadata are inconsistent.
            InvalidDatasetError: If frame targets are missing or invalid.
        """
        X_train, y_train = self._prepare_split(
            train_representations, train_metadata, "train"
        )
        X_test, y_test = self._prepare_split(
            test_representations, test_metadata, "test"
        )
        metrics, train_metrics, training_time = fit_and_evaluate(
            self.regressor, X_train, y_train, X_test, y_test
        )
        value = float(metrics[self.metric])
        baseline_value = mean_predictor_r2(y_train, y_test)

        return {
            "task": self.name,
            "regressor": self.regressor.__class__.__name__,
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
        """Summarize clip/frame counts and target statistics, with a mean-predictor baseline.

        Args:
            dataset: Training dataset.
            testset: Optional test dataset. If None, the baseline is scored on the
                training dataset.

        Returns:
            dict[str, Any]: Dataset statistics and baseline metrics. Target statistics
                cover train and test frames. 'frame_length' is the number of frame
                targets in the first training clip.
        """
        train_metadata, test_metadata = self._load_examine_metadata(dataset, testset)
        train_targets = self._flat_targets(train_metadata, "Train sample")
        test_targets = (
            self._flat_targets(test_metadata, "Test sample")
            if testset is not None
            else train_targets
        )
        train_targets_np = np.array(train_targets, dtype=np.float32)
        test_targets_np = np.array(test_targets, dtype=np.float32)
        all_targets = (
            np.concatenate([train_targets_np, test_targets_np])
            if testset is not None
            else train_targets_np
        )
        baseline = compute_regression_baseline(
            train_targets_np, test_targets_np, self.metric
        )
        frame_length = len(
            self._parse_clip_targets(train_metadata[0], 0, "Train sample")
        )
        num_test_clips = len(test_metadata) if testset is not None else 0
        num_test_frames = len(test_targets) if testset is not None else 0

        return {
            "task": self.name,
            "total_clips": len(train_metadata) + num_test_clips,
            "train_clips": len(train_metadata),
            "test_clips": num_test_clips,
            "frame_length": frame_length,
            "total_frames": len(train_targets) + num_test_frames,
            "train_frames": len(train_targets),
            "test_frames": num_test_frames,
            "target_key": self.target_key,
            "target_min": float(np.min(all_targets)),
            "target_max": float(np.max(all_targets)),
            "target_mean": float(np.mean(all_targets)),
            "target_std": float(np.std(all_targets)),
            **baseline,
        }
