"""Tests for task.examine_data(): dataset statistics and trivial baselines."""

import pytest
from helpers import MetadataDataset

from audio_benchmark import (
    CTCSequenceProbe,
    FrameClassificationTask,
    FrameRegressionTask,
    GenerativeWaveformTask,
    GlobalClassificationTask,
    GlobalRegressionTask,
    KNNBenchmarkClassifier,
    RidgeBenchmarkRegressor,
    SequenceModelingTask,
    TransformerWaveformProbe,
)
from audio_benchmark.exceptions import InvalidDatasetError, TaskError


def test_global_classification_examine_data():
    train_samples = [{"label": "cat"} for _ in range(7)] + [
        {"label": "dog"} for _ in range(3)
    ]
    test_samples = [{"label": "cat"} for _ in range(2)] + [
        {"label": "dog"} for _ in range(1)
    ]
    ds_train = MetadataDataset(train_samples)
    ds_test = MetadataDataset(test_samples)

    task = GlobalClassificationTask(
        classifier=KNNBenchmarkClassifier(),
    )
    info = task.examine_data(ds_train, ds_test)

    assert info["task"] == "global_classification"
    assert info["total_samples"] == 13
    assert info["train_samples"] == 10
    assert info["test_samples"] == 3
    assert info["num_classes"] == 2
    assert set(info["classes"]) == {"cat", "dog"}
    assert info["class_counts"] == {"cat": 7, "dog": 3}
    assert info["majority_class"] == "cat"
    assert info["baseline_strategy"] == "majority_class"
    assert info["baseline_metric"] == "accuracy"
    assert 0.0 <= info["baseline_value"] <= 1.0
    assert info["baseline_accuracy"] == info["baseline_value"]
    assert info["chance_level"] == 0.5


def test_global_classification_examine_data_error_cases():
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    # Single class dataset
    single_class_ds = MetadataDataset([{"label": "a"} for _ in range(5)])
    with pytest.raises(TaskError, match="requires at least 2 distinct classes"):
        task.examine_data(single_class_ds)

    # Missing label key
    missing_key_ds = MetadataDataset([{"wrong": 1} for _ in range(5)])
    with pytest.raises(InvalidDatasetError, match="missing required key"):
        task.examine_data(missing_key_ds)


def test_regression_examine_data():
    train_samples = [{"target": t} for t in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]
    test_samples = [{"target": t} for t in [7.0, 8.0]]
    ds_train = MetadataDataset(train_samples)
    ds_test = MetadataDataset(test_samples)

    task = GlobalRegressionTask(
        regressor=RidgeBenchmarkRegressor(),
    )
    info = task.examine_data(ds_train, ds_test)

    assert info["task"] == "regression"
    assert info["total_samples"] == 8
    assert info["train_samples"] == 6
    assert info["test_samples"] == 2
    assert info["target_key"] == "target"
    assert info["target_min"] == 1.0
    assert info["target_max"] == 6.0
    assert info["target_mean"] == 3.5
    assert info["baseline_strategy"] == "mean_predictor"
    assert info["baseline_metric"] == "r2"
    assert "baseline_value" in info
    assert "baseline_mse" in info
    assert "baseline_rmse" in info
    assert "baseline_mae" in info


def test_regression_examine_data_single_split():
    samples = [{"target": float(i)} for i in range(10)]
    ds = MetadataDataset(samples)

    task = GlobalRegressionTask(regressor=RidgeBenchmarkRegressor())
    info = task.examine_data(ds)

    assert info["baseline_metric"] == "r2"
    assert info["baseline_value"] == info["baseline_r2"]


def test_regression_examine_data_invalid_target():
    task = GlobalRegressionTask(regressor=RidgeBenchmarkRegressor())
    bad_ds = MetadataDataset([{"target": "invalid_number"} for _ in range(5)])
    with pytest.raises(InvalidDatasetError, match="cannot be converted to float"):
        task.examine_data(bad_ds)


def test_frame_classification_examine_data():
    train_samples = [
        {"frame_labels": [0 if j < 10 else 1 for j in range(16)]} for _ in range(6)
    ]
    test_samples = [
        {"frame_labels": [0 if j < 10 else 1 for j in range(16)]} for _ in range(2)
    ]
    ds_train = MetadataDataset(train_samples, audio_length=16)
    ds_test = MetadataDataset(test_samples, audio_length=16)

    task = FrameClassificationTask(classifier=KNNBenchmarkClassifier())
    info = task.examine_data(ds_train, ds_test)

    assert info["task"] == "frame_classification"
    assert info["total_clips"] == 8
    assert info["train_clips"] == 6
    assert info["test_clips"] == 2
    assert info["frame_length"] == 16
    assert info["total_frames"] == 8 * 16
    assert info["train_frames"] == 6 * 16
    assert info["test_frames"] == 2 * 16
    assert info["num_classes"] == 2
    assert info["majority_class"] == "0"
    assert info["baseline_strategy"] == "majority_class"
    assert info["baseline_metric"] == "accuracy"
    assert 0.0 <= info["baseline_value"] <= 1.0


def test_frame_regression_examine_data():
    train_samples = [
        {"frame_targets": [float(i + j * 0.1) for j in range(10)]} for i in range(4)
    ]
    test_samples = [
        {"frame_targets": [float(i + j * 0.1) for j in range(10)]} for i in range(2)
    ]
    ds_train = MetadataDataset(train_samples, audio_length=10)
    ds_test = MetadataDataset(test_samples, audio_length=10)

    task = FrameRegressionTask(
        regressor=RidgeBenchmarkRegressor(),
    )
    info = task.examine_data(ds_train, ds_test)

    assert info["task"] == "frame_regression"
    assert info["total_clips"] == 6
    assert info["train_clips"] == 4
    assert info["test_clips"] == 2
    assert info["frame_length"] == 10
    assert info["total_frames"] == 60
    assert info["train_frames"] == 40
    assert info["test_frames"] == 20
    assert info["baseline_strategy"] == "mean_predictor"
    assert info["baseline_metric"] == "r2"
    assert info["baseline_value"] == info["baseline_r2"]


def test_sequence_modeling_examine_data():
    train_samples = [
        {"tokens": ["hello", "world"]},
        {"tokens": ["foo", "bar", "baz"]},
    ]
    test_samples = [
        {"tokens": ["hello", "foo"]},
        {"tokens": ["world"]},
    ]
    ds_train = MetadataDataset(train_samples)
    ds_test = MetadataDataset(test_samples)

    task = SequenceModelingTask(probe=CTCSequenceProbe())
    info = task.examine_data(ds_train, ds_test)

    assert info["task"] == "sequence_modeling"
    assert info["total_clips"] == 4
    assert info["train_clips"] == 2
    assert info["test_clips"] == 2
    assert info["vocab_size"] == 5
    assert set(info["vocabulary"]) == {"hello", "world", "foo", "bar", "baz"}
    assert info["min_sequence_length"] == 1
    assert info["max_sequence_length"] == 3
    assert info["baseline_strategy"] == "empty_sequence"
    assert info["baseline_metric"] == "token_error_rate"
    assert info["baseline_value"] == 1.0
    assert info["baseline_token_error_rate"] == 1.0
    assert info["baseline_sequence_accuracy"] == 0.0


def test_generative_waveform_examine_data():
    import torch

    train_samples = [{"target_waveform": torch.randn(1, 320)} for _ in range(4)]
    test_samples = [{"target_waveform": torch.randn(1, 320)} for _ in range(2)]
    ds_train = MetadataDataset(train_samples, audio_length=320)
    ds_test = MetadataDataset(test_samples, audio_length=320)

    task = GenerativeWaveformTask(
        probe=TransformerWaveformProbe(
            d_model=8,
            nhead=2,
            num_layers=1,
            dim_feedforward=16,
            epochs=1,
            device="cpu",
        ),
    )
    info = task.examine_data(ds_train, ds_test)

    assert info["task"] == "generative_waveform"
    assert info["total_clips"] == 6
    assert info["train_clips"] == 4
    assert info["test_clips"] == 2
    assert info["target_key"] == "target_waveform"
    assert info["min_waveform_length"] == 320
    assert info["max_waveform_length"] == 320
    assert info["mean_waveform_length"] == 320.0
    assert info["baseline_strategy"] == "silence"
    assert info["baseline_metric"] == "snr"
    assert info["baseline_value"] == pytest.approx(0.0, abs=1e-5)
    assert info["baseline_snr"] == info["baseline_value"]
    assert info["baseline_si_snr"] == pytest.approx(0.0, abs=1e-5)
