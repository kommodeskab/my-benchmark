"""Tests for FrameRegressionTask."""

import pytest
import torch
from helpers import MetadataDataset

from audio_benchmark import (
    KNNBenchmarkRegressor,
    MLPBenchmarkRegressor,
    RidgeBenchmarkRegressor,
)
from audio_benchmark.exceptions import InvalidDatasetError
from audio_benchmark.tasks.frame_regression import FrameRegressionTask


def test_frame_regression_with_regressors():
    task_linear = FrameRegressionTask(regressor=RidgeBenchmarkRegressor())
    task_knn = FrameRegressionTask(regressor=KNNBenchmarkRegressor())
    task_mlp = FrameRegressionTask(
        regressor=MLPBenchmarkRegressor(epochs=1, device="cpu"),
    )

    train_reps = torch.randn(6, 4, 8)
    train_meta = [
        {"frame_targets": [float(i * 2 + j * 0.1) for j in range(16)]} for i in range(6)
    ]
    test_reps = torch.randn(2, 4, 8)
    test_meta = [
        {"frame_targets": [float(i * 2 + j * 0.1) for j in range(16)]} for i in range(2)
    ]

    info = task_linear.examine_data(
        MetadataDataset(train_meta, audio_length=16),
        MetadataDataset(test_meta, audio_length=16),
    )
    assert info["train_clips"] == 6
    assert info["test_clips"] == 2
    assert info["frame_length"] == 16
    assert info["total_frames"] == 8 * 16
    assert info["train_frames"] == 6 * 16
    assert info["test_frames"] == 2 * 16
    assert info["baseline_strategy"] == "mean_predictor"
    assert info["baseline_metric"] == "r2"
    assert "baseline_value" in info

    for task in (task_linear, task_knn, task_mlp):
        res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
        assert res["value"] == res["r2"]
        assert res["training_time"] >= 0.0


def test_frame_regression_dataset_validation():
    task = FrameRegressionTask(regressor=RidgeBenchmarkRegressor())
    # Targets may have any length relative to the audio, as a list or a 1D tensor.
    task.validate_dataset(MetadataDataset([{"frame_targets": [1.0] * 40}] * 2, 100))
    task.validate_dataset(
        MetadataDataset([{"frame_targets": torch.tensor([1.5, 3.2])}] * 2)
    )

    with pytest.raises(
        InvalidDatasetError, match="must be a flat torch.Tensor or list"
    ):
        task.validate_dataset(
            MetadataDataset([{"frame_targets": {0: 1.5, 50: 3.2}}] * 2)
        )
    with pytest.raises(InvalidDatasetError, match="must not be empty"):
        task.validate_dataset(MetadataDataset([{"frame_targets": []}] * 2))
    with pytest.raises(InvalidDatasetError):
        task.validate_dataset(MetadataDataset([{"frame_targets": ["a", "b"]}] * 2))


def test_frame_regression_variable_length_and_tensor():
    task = FrameRegressionTask(regressor=RidgeBenchmarkRegressor())

    train_reps = torch.randn(4, 6, 8)
    train_meta = [
        {"frame_targets": [1.0, 2.0, 3.0], "audio_length": 60},  # K=3
        {"frame_targets": [0.5, 1.5, 2.5, 3.5, 4.5], "audio_length": 60},  # K=5
        {
            "frame_targets": torch.tensor([1.2, 2.4]),
            "audio_length": 60,
        },  # flat tensor K=2
        {
            "frame_targets": [float(i * 0.1) for i in range(12)],
            "audio_length": 60,
        },  # K=12
    ]
    test_reps = torch.randn(2, 6, 8)
    test_meta = [
        {
            "frame_targets": torch.tensor([0.8, 1.6]),
            "audio_length": 60,
        },  # flat tensor K=2
        {"frame_targets": [0.1, 0.2, 0.3, 0.4], "audio_length": 60},  # K=4
    ]

    res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
    assert "mse" in res
    assert "r2" in res
    assert "training_time" in res

    info = task.examine_data(
        MetadataDataset(train_meta, audio_length=60),
        MetadataDataset(test_meta, audio_length=60),
    )
    assert info["train_clips"] == 4
    assert info["test_clips"] == 2
    assert info["train_frames"] == 22
    assert info["test_frames"] == 6
    assert info["total_frames"] == 28


def test_frame_regression_rejects_dict():
    task = FrameRegressionTask(regressor=RidgeBenchmarkRegressor())
    with pytest.raises(
        InvalidDatasetError, match="must be a flat torch.Tensor or list"
    ):
        task.evaluate(
            torch.randn(1, 4, 8),
            [{"frame_targets": {0: 1.0, 10: 2.0}}],
            torch.randn(1, 4, 8),
            [{"frame_targets": [1.0, 2.0]}],
        )


def test_frame_regression_slices_to_rep_length():
    """Verify trailing padded frames beyond rep_length are ignored before interpolation."""
    task = FrameRegressionTask(regressor=KNNBenchmarkRegressor(n_neighbors=1))

    train_reps = torch.tensor(
        [
            [[1.0, 1.0], [5.0, 5.0], [999.0, 999.0], [999.0, 999.0]],
            [[1.0, 1.0], [1.0, 1.0], [5.0, 5.0], [5.0, 5.0]],
        ],
        dtype=torch.float32,
    )
    train_meta = [
        {"frame_targets": [1.0, 5.0], "rep_length": 2},
        {"frame_targets": [1.0, 1.0, 5.0, 5.0], "rep_length": 4},
    ]

    test_reps = torch.tensor(
        [[[1.0, 1.0], [5.0, 5.0], [-999.0, -999.0], [999.0, 999.0]]],
        dtype=torch.float32,
    )
    test_meta = [{"frame_targets": [1.0, 5.0], "rep_length": 2}]

    res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
    assert res["mse"] == pytest.approx(0.0, abs=1e-6)
