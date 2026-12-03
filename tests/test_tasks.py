"""Behaviour shared by every task: head validation, metric reporting, end-to-end runs."""

import pytest

from audio_benchmark import (
    AudioBenchmark,
    CTCSequenceProbe,
    DummyAudioDataset,
    DummyAudioModel,
    FrameClassificationTask,
    FrameRegressionTask,
    GlobalClassificationTask,
    GlobalRegressionTask,
    KNNBenchmarkClassifier,
    RidgeBenchmarkClassifier,
    RidgeBenchmarkRegressor,
    SequenceModelingTask,
    TransformerDecoderProbe,
)
from audio_benchmark.tasks.base import normalize_metric

TASK_FACTORIES = {
    "global_classification": lambda: GlobalClassificationTask(
        classifier=KNNBenchmarkClassifier(n_neighbors=3)
    ),
    "global_regression": lambda: GlobalRegressionTask(
        regressor=RidgeBenchmarkRegressor()
    ),
    "frame_classification": lambda: FrameClassificationTask(
        classifier=RidgeBenchmarkClassifier()
    ),
    "frame_regression": lambda: FrameRegressionTask(
        regressor=RidgeBenchmarkRegressor()
    ),
    "sequence_ctc": lambda: SequenceModelingTask(
        probe=CTCSequenceProbe(epochs=1, batch_size=4, device="cpu")
    ),
    "sequence_transformer": lambda: SequenceModelingTask(
        probe=TransformerDecoderProbe(
            d_model=16,
            nhead=2,
            num_layers=1,
            dim_feedforward=32,
            epochs=1,
            batch_size=4,
            device="cpu",
        )
    ),
}


@pytest.mark.parametrize(
    "task_cls, head_arg, match",
    [
        (GlobalClassificationTask, "classifier", "BaseClassifier instance, got str"),
        (FrameClassificationTask, "classifier", "BaseClassifier instance, got str"),
        (GlobalRegressionTask, "regressor", "BaseRegressor instance, got str"),
        (FrameRegressionTask, "regressor", "BaseRegressor instance, got str"),
        (SequenceModelingTask, "probe", "BaseSequenceProbe, got str"),
    ],
)
def test_task_rejects_non_head_objects(task_cls, head_arg, match):
    with pytest.raises(TypeError, match=match):
        task_cls(**{head_arg: "knn"})
    with pytest.raises(TypeError, match="got NoneType"):
        task_cls(**{head_arg: None})


def test_normalize_metric_clips_and_supports_inverted_range():
    assert normalize_metric(0.85, 0.0, 1.0) == pytest.approx(0.85)
    assert normalize_metric(-0.5, 0.0, 1.0) == 0.0
    assert normalize_metric(1.2, 0.0, 1.0) == 1.0

    # Token error rate: lower is better, so the range is inverted.
    assert normalize_metric(0.2, 1.0, 0.0) == pytest.approx(0.8)
    assert normalize_metric(0.0, 1.0, 0.0) == 1.0
    assert normalize_metric(1.5, 1.0, 0.0) == 0.0


@pytest.mark.parametrize("task_key", list(TASK_FACTORIES))
def test_benchmark_runs_every_task_end_to_end(tmp_path, task_key):
    task = TASK_FACTORIES[task_key]()
    benchmark = AudioBenchmark(
        train_dataset=DummyAudioDataset(num_samples=8, audio_length=640, num_classes=2),
        test_dataset=DummyAudioDataset(
            num_samples=4, audio_length=640, num_classes=2, seed=1
        ),
        task=task,
        train_name="dummy_train",
        test_name="dummy_test",
        cache_dir=tmp_path,
    )
    model = DummyAudioModel(representation_dim=16)

    results = benchmark.run(model=model, model_name="dummy", device="cpu")

    assert [r.representation_index for r in results] == [0, 1]
    for result in results:
        assert result.task_name == task.name
        assert result.dataset_name == "dummy_train"
        assert result.value == result.metrics[task.metric]
        assert result.normalized_value == pytest.approx(
            normalize_metric(result.value, task.m_min, task.m_max)
        )
        assert not result.cached

    rerun = benchmark.run(model=model, model_name="dummy", device="cpu")
    assert all(r.cached for r in rerun)
