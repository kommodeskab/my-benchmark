"""Tests for FrameClassificationTask."""

import pytest
import torch
from helpers import MetadataDataset

from audio_benchmark import (
    KNNBenchmarkClassifier,
    LogisticBenchmarkClassifier,
    MLPBenchmarkClassifier,
)
from audio_benchmark.exceptions import InvalidDatasetError, TaskError
from audio_benchmark.tasks.frame_classification import FrameClassificationTask


def test_frame_classification_with_knn_and_mlp():
    task_linear = FrameClassificationTask(classifier=LogisticBenchmarkClassifier())
    task_knn = FrameClassificationTask(classifier=KNNBenchmarkClassifier())
    task_mlp = FrameClassificationTask(
        classifier=MLPBenchmarkClassifier(epochs=1, device="cpu"),
    )

    # 6 train clips, 2 test clips, each representation sequence length 4, dim 8
    train_reps = torch.randn(6, 4, 8)
    train_meta = [{"frame_labels": [i % 2] * 16} for i in range(6)]
    test_reps = torch.randn(2, 4, 8)
    test_meta = [{"frame_labels": [i % 2] * 16} for i in range(2)]

    info = task_knn.examine_data(
        MetadataDataset(train_meta, audio_length=16),
        MetadataDataset(test_meta, audio_length=16),
    )
    assert info["train_clips"] == 6
    assert info["test_clips"] == 2
    assert info["frame_length"] == 16
    assert info["total_frames"] == 8 * 16
    assert info["train_frames"] == 6 * 16
    assert info["test_frames"] == 2 * 16
    assert info["baseline_strategy"] == "majority_class"
    assert info["baseline_metric"] == "accuracy"
    assert 0.0 <= info["baseline_value"] <= 1.0

    for task in (task_linear, task_knn, task_mlp):
        res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
        assert 0.0 <= res["accuracy"] <= 1.0
        assert res["training_time"] >= 0.0


def test_frame_classification_dataset_validation():
    task = FrameClassificationTask(classifier=KNNBenchmarkClassifier())
    # Labels may have any length relative to the audio, as a list or a 1D tensor.
    task.validate_dataset(MetadataDataset([{"frame_labels": [0] * 50}] * 2, 100))
    task.validate_dataset(MetadataDataset([{"frame_labels": torch.tensor([0, 1])}] * 2))

    with pytest.raises(
        InvalidDatasetError, match="must be a flat torch.Tensor or list"
    ):
        task.validate_dataset(MetadataDataset([{"frame_labels": {0: 0, 50: 1}}] * 2))
    with pytest.raises(InvalidDatasetError, match="must not be empty"):
        task.validate_dataset(MetadataDataset([{"frame_labels": []}] * 2))
    with pytest.raises(InvalidDatasetError):
        task.validate_dataset(MetadataDataset([{"other": [0, 1]}] * 2))


def test_frame_classification_variable_length_and_tensor():
    task = FrameClassificationTask(classifier=KNNBenchmarkClassifier())

    # Clips with varying target counts: clip 0 has 3 targets, clip 1 has 5 targets, clip 2 has flat tensor
    train_reps = torch.randn(4, 6, 8)
    train_meta = [
        {"frame_labels": [0, 1, 0], "audio_length": 60},  # K=3 (downsample 6 -> 3)
        {
            "frame_labels": [1, 0, 1, 0, 1],
            "audio_length": 60,
        },  # K=5 (downsample 6 -> 5)
        {
            "frame_labels": torch.tensor([0, 1]),
            "audio_length": 60,
        },  # flat tensor K=2 (downsample 6 -> 2)
        {"frame_labels": [0] * 12, "audio_length": 60},  # K=12 (upsample 6 -> 12)
    ]
    test_reps = torch.randn(2, 6, 8)
    test_meta = [
        {"frame_labels": torch.tensor([1, 0]), "audio_length": 60},  # flat tensor K=2
        {"frame_labels": [1, 1, 0, 0], "audio_length": 60},  # K=4
    ]

    res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
    assert 0.0 <= res["accuracy"] <= 1.0
    assert "training_time" in res

    # Verify examine_data computes correct stats on variable length / tensor targets
    info = task.examine_data(
        MetadataDataset(train_meta, audio_length=60),
        MetadataDataset(test_meta, audio_length=60),
    )
    assert info["train_clips"] == 4
    assert info["test_clips"] == 2
    # Total train frames: 3 + 5 + 2 + 12 = 22
    assert info["train_frames"] == 22
    # Total test frames: 2 + 4 = 6
    assert info["test_frames"] == 6
    assert info["total_frames"] == 28
    assert info["num_classes"] == 2


def test_frame_classification_rejects_dict():
    task = FrameClassificationTask(classifier=KNNBenchmarkClassifier())
    with pytest.raises(
        InvalidDatasetError, match="must be a flat torch.Tensor or list"
    ):
        task.evaluate(
            torch.randn(1, 4, 8),
            [{"frame_labels": {0: 0, 10: 1}}],
            torch.randn(1, 4, 8),
            [{"frame_labels": [0, 1]}],
        )


def test_frame_classification_slices_to_rep_length():
    """Verify trailing padded frames beyond rep_length are ignored before interpolation."""
    task = FrameClassificationTask(classifier=KNNBenchmarkClassifier(n_neighbors=1))

    # Sample 0 has rep_length=2 (valid frames: [0.0], [10.0]; padded frames: [999.0, 999.0])
    # Sample 1 has rep_length=4 (valid frames: [0.0], [0.0], [10.0], [10.0])
    train_reps = torch.tensor(
        [
            [[0.0, 0.0], [10.0, 10.0], [999.0, 999.0], [999.0, 999.0]],
            [[0.0, 0.0], [0.0, 0.0], [10.0, 10.0], [10.0, 10.0]],
        ],
        dtype=torch.float32,
    )
    train_meta = [
        {"frame_labels": [0, 1], "rep_length": 2},
        {"frame_labels": [0, 0, 1, 1], "rep_length": 4},
    ]

    # Test sample has rep_length=2 with huge corrupt values in the padded tail
    test_reps = torch.tensor(
        [[[0.0, 0.0], [10.0, 10.0], [-999.0, -999.0], [999.0, 999.0]]],
        dtype=torch.float32,
    )
    test_meta = [{"frame_labels": [0, 1], "rep_length": 2}]

    res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
    assert res["accuracy"] == 1.0


def test_frame_classification_ignore_label():
    """Verify ignore_label excludes specified frames from training, evaluation, and examine_data."""
    task = FrameClassificationTask(
        classifier=KNNBenchmarkClassifier(n_neighbors=1),
        ignore_label=0,
    )

    # Frame 0 is class 0 (ignored with noisy features), Frame 1 is class 1, Frame 2 is class 2
    train_reps = torch.tensor(
        [
            [[999.0, -999.0], [1.0, 1.0], [10.0, 10.0]],
            [[-888.0, 888.0], [1.0, 1.0], [10.0, 10.0]],
        ],
        dtype=torch.float32,
    )
    train_meta = [
        {"frame_labels": [0, 1, 2]},
        {"frame_labels": [0, 1, 2]},
    ]
    test_reps = torch.tensor(
        [[[555.0, 555.0], [1.0, 1.0], [10.0, 10.0]]],
        dtype=torch.float32,
    )
    test_meta = [{"frame_labels": [0, 1, 2]}]

    res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
    assert res["accuracy"] == 1.0

    info = task.examine_data(
        MetadataDataset(train_meta, audio_length=30),
        MetadataDataset(test_meta, audio_length=30),
    )
    assert info["num_classes"] == 2
    assert "0" not in info["classes"]
    assert info["train_frames"] == 4
    assert info["test_frames"] == 2

    # Clip 0 is completely ignored; clip 1 & 2 carry valid frames; examine_data with testset=None
    mixed_reps = torch.tensor(
        [
            [[999.0, 999.0], [999.0, 999.0], [999.0, 999.0]],
            [[1.0, 1.0], [10.0, 10.0], [999.0, 999.0]],
            [[1.0, 1.0], [10.0, 10.0], [999.0, 999.0]],
        ],
        dtype=torch.float32,
    )
    mixed_meta = [
        {"frame_labels": [0, 0, 0]},
        {"frame_labels": [1, 2, 0]},
        {"frame_labels": [1, 2, 0]},
    ]
    res_mixed = task.evaluate(mixed_reps, mixed_meta, test_reps, test_meta)
    assert res_mixed["accuracy"] == 1.0
    info_single = task.examine_data(MetadataDataset(mixed_meta, audio_length=30))
    assert info_single["train_frames"] == 4
    assert info_single["test_frames"] == 0


def test_frame_classification_requires_same_classes_in_train_and_test():
    task = FrameClassificationTask(
        classifier=KNNBenchmarkClassifier(), label_key="frame_labels"
    )
    train_meta = [{"frame_labels": [0, 1, 2, 0]} for _ in range(3)]
    test_meta = [{"frame_labels": [0, 1, 0, 1]} for _ in range(2)]

    with pytest.raises(TaskError, match=r"do not occur in the test labels: \[2\]"):
        task.evaluate(torch.randn(3, 4, 8), train_meta, torch.randn(2, 4, 8), test_meta)
