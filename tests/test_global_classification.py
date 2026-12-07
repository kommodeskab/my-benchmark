"""Tests for GlobalClassificationTask."""

import pytest
import torch
from helpers import MetadataDataset

from audio_benchmark.classifiers import (
    KNNBenchmarkClassifier,
    LogisticBenchmarkClassifier,
    MLPBenchmarkClassifier,
    TransformerBenchmarkClassifier,
)
from audio_benchmark.exceptions import InvalidDatasetError, TaskError
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


def test_global_classification_with_different_classifiers():
    task_linear = GlobalClassificationTask(classifier=LogisticBenchmarkClassifier())
    task_knn = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())
    task_mlp = GlobalClassificationTask(
        classifier=MLPBenchmarkClassifier(epochs=1, device="cpu"),
    )

    train_reps = torch.randn(12, 4, 16)
    train_meta = [{"label": f"cls_{i % 2}"} for i in range(12)]
    test_reps = torch.randn(4, 4, 16)
    test_meta = [{"label": f"cls_{i % 2}"} for i in range(4)]

    # Test examine_data provides dataset statistics and baseline metric
    info = task_knn.examine_data(
        MetadataDataset(train_meta), MetadataDataset(test_meta)
    )
    assert info["num_classes"] == 2
    assert info["train_samples"] == 12
    assert info["test_samples"] == 4
    assert info["baseline_strategy"] == "majority_class"
    assert info["baseline_metric"] == "accuracy"
    assert 0.0 <= info["baseline_value"] <= 1.0
    assert info["chance_level"] == 0.5
    assert set(info["classes"]) == {"cls_0", "cls_1"}

    for task in (task_linear, task_knn, task_mlp):
        res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
        assert 0.0 <= res["accuracy"] <= 1.0
        assert "macro_f1" in res
        assert "training_time" in res
        assert res["training_time"] >= 0.0


def test_global_classification_with_transformer():
    task_tf = GlobalClassificationTask(
        classifier=TransformerBenchmarkClassifier(
            d_model=16,
            nhead=2,
            num_layers=1,
            dim_feedforward=32,
            epochs=1,
            device="cpu",
        ),
    )

    train_reps = torch.randn(12, 4, 16)
    train_meta = [{"label": f"cls_{i % 2}"} for i in range(12)]
    test_reps = torch.randn(4, 4, 16)
    test_meta = [{"label": f"cls_{i % 2}"} for i in range(4)]

    res = task_tf.evaluate(train_reps, train_meta, test_reps, test_meta)
    assert res["classifier"] == "TransformerBenchmarkClassifier"
    assert res["pooling"] == "none (transformer)"
    assert 0.0 <= res["accuracy"] <= 1.0
    assert "training_time" in res
    assert res["training_time"] > 0.0


def test_global_classification_pooling_modes():
    train_reps = torch.randn(8, 6, 8)
    train_meta = [{"label": i % 2} for i in range(8)]
    test_reps = torch.randn(4, 6, 8)
    test_meta = [{"label": i % 2} for i in range(4)]

    for pool in ["mean", "max", "first", "last"]:
        task = GlobalClassificationTask(
            classifier=KNNBenchmarkClassifier(), pooling=pool
        )
        res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
        assert res["pooling"] == pool
        assert 0.0 <= res["accuracy"] <= 1.0


def test_global_classification_missing_label_raises():
    task = GlobalClassificationTask(
        classifier=KNNBenchmarkClassifier(), label_key="target_label"
    )
    train_reps = torch.randn(4, 4, 8)
    train_meta = [{"wrong_key": 1} for _ in range(4)]
    test_reps = torch.randn(2, 4, 8)
    test_meta = [{"wrong_key": 1} for _ in range(2)]

    with pytest.raises(InvalidDatasetError, match="does not contain label key"):
        task.evaluate(train_reps, train_meta, test_reps, test_meta)


def test_global_classification_single_class_raises():
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())
    train_reps = torch.randn(4, 4, 8)
    train_meta = [{"label": 0} for _ in range(4)]
    test_reps = torch.randn(2, 4, 8)
    test_meta = [{"label": 0} for _ in range(2)]

    with pytest.raises(TaskError, match="requires at least 2 distinct classes"):
        task.evaluate(train_reps, train_meta, test_reps, test_meta)


@pytest.mark.parametrize(
    ("train_labels", "test_labels", "match"),
    [
        ([0, 1, 0, 1], [0, 2], r"do not occur in the training labels: \[2\]"),
        ([0, 1, 2, 0], [0, 1], r"do not occur in the test labels: \[2\]"),
    ],
)
def test_global_classification_requires_same_classes_in_train_and_test(
    train_labels, test_labels, match
):
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())
    train_meta = [{"label": label} for label in train_labels]
    test_meta = [{"label": label} for label in test_labels]

    with pytest.raises(TaskError, match=match):
        task.evaluate(
            torch.randn(len(train_meta), 4, 8),
            train_meta,
            torch.randn(len(test_meta), 4, 8),
            test_meta,
        )


@pytest.mark.parametrize("pooling", ["mean", "max", "first", "last"])
def test_apply_pooling_chunked_matches_unchunked(pooling):
    from audio_benchmark.tasks.base import apply_pooling

    reps = torch.randn(17, 10, 8, dtype=torch.float16)
    expected = apply_pooling(reps, pooling, chunk_bytes=10**9)
    # 160 bytes/sample -> chunk_bytes=400 processes 2 samples per chunk
    chunked = apply_pooling(reps, pooling, chunk_bytes=400)
    assert chunked.dtype == reps.dtype
    assert chunked.shape == (17, 8)
    assert torch.equal(chunked, expected)


def test_apply_pooling_invalid_chunk_bytes_raises():
    from audio_benchmark.tasks.base import apply_pooling

    reps = torch.randn(4, 5, 6)
    with pytest.raises(ValueError, match="chunk_bytes must be a positive integer"):
        apply_pooling(reps, "mean", chunk_bytes=0)
