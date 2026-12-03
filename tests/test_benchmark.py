"""End-to-end tests for AudioBenchmark and BenchmarkResult."""

import pytest
import torch
from helpers import MultiRepModel
from torch.utils.data import Dataset

from audio_benchmark import (
    AudioBenchmark,
    BaseDataset,
    BenchmarkResult,
    DummyAudioDataset,
    DummyAudioModel,
    GlobalClassificationTask,
    KNNBenchmarkClassifier,
    LogisticBenchmarkClassifier,
    TransformerBenchmarkClassifier,
    extract_representations,
)
from audio_benchmark.exceptions import (
    InvalidDatasetError,
    InvalidModelError,
    InvalidModelOutputError,
)


class VariableLengthDataset(Dataset):
    def __init__(self, lengths: list[int]):
        self.lengths = lengths
        # Unrelated attribute that must not be mistaken for a fixed audio length.
        self.length = len(lengths)

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, idx):
        return {
            "waveform": torch.ones(1, self.lengths[idx]),
            "sample_rate": 16000,
            "metadata": {"label": idx % 2},
        }


def make_benchmark(task=None, train_dataset=None, test_dataset=None):
    return AudioBenchmark(
        train_dataset=train_dataset
        or DummyAudioDataset(num_samples=12, audio_length=320, num_classes=3),
        test_dataset=test_dataset
        or DummyAudioDataset(num_samples=6, audio_length=320, num_classes=3, seed=1),
        task=task or GlobalClassificationTask(classifier=KNNBenchmarkClassifier()),
    )


def run(benchmark, model, model_name="m", **run_args):
    return benchmark.run(
        model=model,
        model_name=model_name,
        batch_size=4,
        device="cpu",
        show_progress=False,
        **run_args,
    )


def spy_extraction_pooling(monkeypatch):
    """Record the pooling mode passed to every extract_representations call."""
    calls = []

    def spy(**args):
        calls.append(args["pooling"])
        return extract_representations(**args)

    monkeypatch.setattr("audio_benchmark.benchmark.extract_representations", spy)
    return calls


def test_benchmark_evaluates_every_representation_with_its_own_shape():
    results = run(make_benchmark(), MultiRepModel(), "v1")

    assert [r.representation_index for r in results] == [0, 1]
    assert all(r.model_name == "v1" for r in results)
    assert [r.representations_shape[0] for r in results] == [12, 12]
    assert [r.representations_shape[2] for r in results] == [8, 12]
    assert results[0].representations_shape[1] > results[1].representations_shape[1]


def test_benchmark_rejects_invalid_arguments():
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    with pytest.raises(InvalidDatasetError):
        AudioBenchmark(dataset, None, task)
    with pytest.raises(TypeError, match="task must be an instance of BaseTask"):
        AudioBenchmark(dataset, dataset, "global_classification")
    with pytest.raises(InvalidModelError, match="model must be a torch.nn.Module"):
        make_benchmark().run(model=None, model_name="m")


def test_benchmark_prepools_fixed_length_data_only_for_pooled_heads(monkeypatch):
    def fixed_length(num_samples):
        return BaseDataset(
            DummyAudioDataset(num_samples=num_samples, audio_length=320, num_classes=2),
            sample_rate=16000,
            length=320,
        )

    train, test = fixed_length(8), fixed_length(4)
    model = DummyAudioModel(representation_dim=16)
    calls = spy_extraction_pooling(monkeypatch)

    run(make_benchmark(train_dataset=train, test_dataset=test), model)
    assert calls == ["mean", "mean"]

    calls.clear()
    sequence_task = GlobalClassificationTask(
        classifier=TransformerBenchmarkClassifier(epochs=1, show_progress=False)
    )
    results = run(
        make_benchmark(task=sequence_task, train_dataset=train, test_dataset=test),
        model,
    )
    assert calls == [None, None]
    assert len(results[0].representations_shape) == 3


def test_benchmark_does_not_prepool_variable_length_data(monkeypatch):
    calls = spy_extraction_pooling(monkeypatch)
    benchmark = make_benchmark(
        task=GlobalClassificationTask(classifier=LogisticBenchmarkClassifier()),
        train_dataset=VariableLengthDataset([160, 160, 640, 640]),
        test_dataset=VariableLengthDataset([160, 640]),
    )
    run(benchmark, DummyAudioModel(representation_dim=8))
    assert calls == [None, None]


def test_benchmark_pooling_first_reports_max_temporal_shape():
    train = VariableLengthDataset([160, 160, 640, 640])
    model = DummyAudioModel(representation_dim=8)
    benchmark = make_benchmark(
        task=GlobalClassificationTask(
            classifier=KNNBenchmarkClassifier(n_neighbors=1), pooling="first"
        ),
        train_dataset=train,
        test_dataset=VariableLengthDataset([160, 640]),
    )
    results = run(benchmark, model)

    full, _ = extract_representations(
        model=model, dataset=train, batch_size=4, device="cpu", show_progress=False
    )
    assert [r.representations_shape for r in results] == [tuple(f.shape) for f in full]


def test_benchmark_rejects_different_representation_counts(monkeypatch):
    counts = iter([1, 2])

    def fake_extract(model, dataset, **_):
        reps = [torch.randn(len(dataset), 10, 16) for _ in range(next(counts))]
        return reps, [{"label": 0, "rep_lengths": [10] * len(reps)}] * len(dataset)

    monkeypatch.setattr(
        "audio_benchmark.benchmark.extract_representations", fake_extract
    )
    benchmark = make_benchmark()
    with pytest.raises(InvalidModelOutputError, match=r"\(1\) does not match .* \(2\)"):
        run(benchmark, DummyAudioModel())


def test_benchmark_result_print_summary(capsys):
    result = BenchmarkResult(
        model_name="model_a",
        task_name="custom_task",
        metrics={"custom_score": 0.95, "value": 0.95, "normalized_value": 0.95},
        representations_shape=(10, 20, 64),
        representation_index=0,
    )
    result.print_summary()
    out = capsys.readouterr().out
    assert "Main Metric (value): 0.9500" in out
    assert "custom_score" in out
