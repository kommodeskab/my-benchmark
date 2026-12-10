"""Behaviour shared by every task: head validation, metric reporting, end-to-end runs."""

import pytest
import torch

from audio_benchmark import (
    AudioBenchmark,
    CTCSequenceProbe,
    DummyAudioDataset,
    DummyAudioModel,
    FrameClassificationTask,
    FrameRegressionTask,
    GenerativeWaveformTask,
    GlobalClassificationTask,
    GlobalRegressionTask,
    KNNBenchmarkClassifier,
    RidgeBenchmarkClassifier,
    RidgeBenchmarkRegressor,
    SequenceModelingTask,
    TransformerDecoderProbe,
    TransformerWaveformProbe,
)
from audio_benchmark.exceptions import TaskError
from audio_benchmark.tasks.base import (
    majority_class_accuracy,
    mean_predictor_r2,
    normalize_metric,
)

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
    "generative_waveform": lambda: GenerativeWaveformTask(
        probe=TransformerWaveformProbe(
            d_model=16,
            nhead=2,
            num_layers=1,
            dim_feedforward=32,
            stride=160,
            kernel_size=320,
            epochs=1,
            batch_size=4,
            device="cpu",
            show_progress=False,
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
        (GenerativeWaveformTask, "probe", "BaseWaveformProbe, got str"),
    ],
)
def test_task_rejects_non_head_objects(task_cls, head_arg, match):
    with pytest.raises(TypeError, match=match):
        task_cls(**{head_arg: "knn"})
    with pytest.raises(TypeError, match="got NoneType"):
        task_cls(**{head_arg: None})


def test_normalize_metric_is_anchored_at_baseline_and_unclamped():
    assert normalize_metric(0.5, 0.5, 1.0) == 0.0
    assert normalize_metric(1.0, 0.5, 1.0) == 1.0
    assert normalize_metric(0.75, 0.5, 1.0) == pytest.approx(0.5)
    assert normalize_metric(0.4, 0.5, 1.0) == pytest.approx(-0.2)
    assert normalize_metric(-0.5, 0.0, 1.0) == pytest.approx(-0.5)

    # Token error rate: lower is better, so best < baseline.
    assert normalize_metric(0.2, 1.0, 0.0) == pytest.approx(0.8)
    assert normalize_metric(1.5, 1.0, 0.0) == pytest.approx(-0.5)

    with pytest.raises(TaskError, match="baseline already attains"):
        normalize_metric(0.9, 1.0, 1.0)


def test_baseline_predictors():
    y_train = torch.tensor([0, 0, 1, 2])
    y_test = torch.tensor([0, 1, 0, 0, 2])
    assert majority_class_accuracy(y_train, y_test) == pytest.approx(0.6)

    targets = torch.tensor([1.0, 2.0, 3.0])
    assert mean_predictor_r2(targets, targets) == pytest.approx(0.0)
    assert mean_predictor_r2(targets, targets + 1.0) < 0.0


@pytest.mark.parametrize("task_key", list(TASK_FACTORIES))
def test_benchmark_runs_every_task_end_to_end(task_key):
    task = TASK_FACTORIES[task_key]()
    benchmark = AudioBenchmark(
        train_dataset=DummyAudioDataset(num_samples=8, audio_length=640, num_classes=2),
        test_dataset=DummyAudioDataset(
            num_samples=4, audio_length=640, num_classes=2, seed=1
        ),
        task=task,
    )
    model = DummyAudioModel(representation_dim=16)

    results = benchmark.run(model=model, model_name="dummy", device="cpu")

    assert [r.representation_index for r in results] == [0, 1]
    for result in results:
        assert result.task_name == task.name
        assert result.value == result.metrics[task.metric]
        assert result.normalized_value == pytest.approx(
            normalize_metric(result.value, result.metrics["baseline_value"], task.m_max)
        )
