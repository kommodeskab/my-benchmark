"""Tests for GlobalClassificationTask."""

import pytest
import torch
from torch.utils.data import Dataset

from audio_benchmark.classifiers import (
    KNNBenchmarkClassifier,
    LinearBenchmarkClassifier,
    MLPBenchmarkClassifier,
    TransformerBenchmarkClassifier,
)
from audio_benchmark.exceptions import InvalidDatasetError, TaskError
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


class SimpleDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return {
            "waveform": torch.randn(1, 160),
            "sample_rate": 16000,
            "metadata": self.samples[idx],
        }


def test_global_classification_with_different_classifiers():
    task_linear = GlobalClassificationTask(classifier=LinearBenchmarkClassifier())
    task_knn = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())
    task_mlp = GlobalClassificationTask(
        classifier=MLPBenchmarkClassifier(epochs=1, device="cpu"),
    )

    train_reps = torch.randn(12, 4, 16)
    train_meta = [{"label": f"cls_{i % 2}"} for i in range(12)]
    test_reps = torch.randn(4, 4, 16)
    test_meta = [{"label": f"cls_{i % 2}"} for i in range(4)]

    # Test examine_data provides dataset statistics and baseline metric
    info = task_knn.examine_data(SimpleDataset(train_meta), SimpleDataset(test_meta))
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
        assert "num_classes" not in res
        assert "train_samples" not in res
        assert "test_samples" not in res
        assert "classes" not in res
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
    assert "train_samples" not in res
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


def test_global_classification_string_classifier_raises():
    with pytest.raises(
        TypeError,
        match=r"classifier must be an instantiated BaseClassifier instance, got str",
    ):
        GlobalClassificationTask(classifier="knn")


def test_global_classification_none_or_missing_classifier_raises():
    with pytest.raises(
        TypeError,
        match=r"classifier must be an instantiated BaseClassifier instance, got NoneType",
    ):
        GlobalClassificationTask(classifier=None)
    with pytest.raises(TypeError):
        GlobalClassificationTask()


@pytest.mark.parametrize("pooling", ["mean", "max", "first", "last"])
def test_apply_pooling_chunked_matches_unchunked(pooling):
    from audio_benchmark.tasks.base import BaseTask

    reps = torch.randn(17, 10, 8, dtype=torch.float16)
    expected = BaseTask.apply_pooling(reps, pooling, chunk_bytes=10**9)
    # 160 bytes/sample -> chunk_bytes=400 processes 2 samples per chunk
    chunked = BaseTask.apply_pooling(reps, pooling, chunk_bytes=400)
    assert chunked.dtype == reps.dtype
    assert chunked.shape == (17, 8)
    assert torch.equal(chunked, expected)


def test_apply_pooling_invalid_chunk_bytes_raises():
    from audio_benchmark.tasks.base import BaseTask

    reps = torch.randn(4, 5, 6)
    with pytest.raises(ValueError, match="chunk_bytes must be a positive integer"):
        BaseTask.apply_pooling(reps, "mean", chunk_bytes=0)
