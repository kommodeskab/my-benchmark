"""End-to-end tests for AudioBenchmark and BenchmarkResult."""

import pytest
import torch
from helpers import MultiRepModel
from torch import nn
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


def make_benchmark(
    tmp_path,
    task=None,
    train_dataset=None,
    test_dataset=None,
    enable_cache=True,
):
    return AudioBenchmark(
        train_dataset=train_dataset
        or DummyAudioDataset(num_samples=12, audio_length=320, num_classes=3),
        test_dataset=test_dataset
        or DummyAudioDataset(num_samples=6, audio_length=320, num_classes=3, seed=1),
        task=task or GlobalClassificationTask(classifier=KNNBenchmarkClassifier()),
        train_name="train",
        test_name="test",
        cache_dir=tmp_path,
        enable_cache=enable_cache,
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


def test_benchmark_caches_representations_per_model_name(tmp_path):
    benchmark = make_benchmark(tmp_path)
    model = DummyAudioModel(representation_dim=16)

    first = run(benchmark, model, "v1")
    assert [r.representation_index for r in first] == [0, 1]
    assert first[0].model_name == "v1"
    assert first[0].representations_shape[0] == 12
    assert not first[0].cached

    cached = run(benchmark, model, "v1")
    assert all(r.cached for r in cached)
    assert [r.metrics["accuracy"] for r in cached] == [
        r.metrics["accuracy"] for r in first
    ]

    assert not run(benchmark, model, "v1", force_recompute=True)[0].cached
    assert not run(benchmark, DummyAudioModel(representation_dim=16), "v2")[0].cached


def test_benchmark_evaluates_every_representation_with_its_own_shape(tmp_path):
    results = run(make_benchmark(tmp_path), MultiRepModel())

    assert len(results) == 2
    assert [r.representations_shape[2] for r in results] == [8, 12]
    assert results[0].representations_shape[1] > results[1].representations_shape[1]


def test_benchmark_without_cache_creates_no_cache_dir(tmp_path):
    benchmark = make_benchmark(tmp_path / "cache", enable_cache=False)
    run(benchmark, DummyAudioModel(representation_dim=8))
    assert not (tmp_path / "cache").exists()


def test_benchmark_rejects_invalid_arguments(tmp_path):
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    with pytest.raises(InvalidDatasetError):
        AudioBenchmark(dataset, None, task, "train", "test")
    with pytest.raises(TypeError, match="task must be an instance of BaseTask"):
        AudioBenchmark(dataset, dataset, "global_classification", "train", "test")
    with pytest.raises(InvalidModelError, match="model must be a torch.nn.Module"):
        make_benchmark(tmp_path, enable_cache=False).run(model=None, model_name="m")


@pytest.mark.parametrize(
    ("train_name", "test_name", "match"),
    [
        ("", "test", "train_name must be a non-empty string"),
        ("train", "  ", "test_name must be a non-empty string"),
        ("same", "same", "must differ"),
    ],
)
def test_benchmark_rejects_invalid_split_names(train_name, test_name, match):
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())
    with pytest.raises(ValueError, match=match):
        AudioBenchmark(dataset, dataset, task, train_name, test_name)


def test_benchmark_dtype_is_part_of_the_cache_key(tmp_path):
    benchmark = make_benchmark(tmp_path)
    model = DummyAudioModel(representation_dim=16)

    assert not run(benchmark, model)[0].cached
    assert benchmark.cache.load_manifest("m", "train")["dtype"] == "float16"
    assert run(benchmark, model)[0].cached

    assert not run(benchmark, model, dtype="float32")[0].cached
    assert benchmark.cache.load_manifest("m", "train")["dtype"] == "float32"


def test_benchmark_prepools_fixed_length_data_only_for_pooled_heads(tmp_path):
    def fixed_length(num_samples, name):
        return BaseDataset(
            DummyAudioDataset(num_samples=num_samples, audio_length=320, num_classes=2),
            dataset_name=name,
            sample_rate=16000,
            length=320,
        )

    train, test = fixed_length(8, "fixed_train"), fixed_length(4, "fixed_test")
    model = DummyAudioModel(representation_dim=16)
    pooled = make_benchmark(tmp_path, train_dataset=train, test_dataset=test)
    sequence = make_benchmark(
        tmp_path,
        task=GlobalClassificationTask(
            classifier=TransformerBenchmarkClassifier(epochs=1, show_progress=False)
        ),
        train_dataset=train,
        test_dataset=test,
    )

    run(pooled, model)
    manifest = pooled.cache.load_manifest("m", "train")
    assert manifest["pooling"] == "mean"
    assert len(manifest["shapes"][0]) == 2

    # A sequence head must not reuse the pre-pooled cache, and vice versa: pooling
    # float16-stored sequences gives different numbers than pooling before the cast.
    assert not run(sequence, model)[0].cached
    manifest = sequence.cache.load_manifest("m", "train")
    assert manifest["pooling"] is None
    assert len(manifest["shapes"][0]) == 3
    assert not run(pooled, model)[0].cached


def test_benchmark_does_not_prepool_variable_length_data(tmp_path):
    class ConstantModel(nn.Module):
        def forward(self, x):
            return [x.unfold(-1, 16, 16).mean(-1).repeat(1, 4, 1)]

    train = VariableLengthDataset([160, 160, 640, 640])
    model = ConstantModel()
    benchmark = make_benchmark(
        tmp_path,
        task=GlobalClassificationTask(classifier=LogisticBenchmarkClassifier()),
        train_dataset=train,
        test_dataset=VariableLengthDataset([160, 640]),
    )
    run(benchmark, model)

    assert benchmark.cache.load_manifest("m", "train")["pooling"] is None
    cached = benchmark.cache.load_representation("m", "train", 0)
    full, _ = extract_representations(
        model=model, dataset=train, batch_size=2, device="cpu", show_progress=False
    )
    assert torch.allclose(cached.mean(dim=1), full[0].mean(dim=1))


def test_benchmark_pooling_first_reports_max_temporal_shape(tmp_path):
    train = VariableLengthDataset([160, 160, 640, 640])
    model = DummyAudioModel(representation_dim=8)
    benchmark = make_benchmark(
        tmp_path,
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


def test_benchmark_rejects_different_representation_counts(monkeypatch, tmp_path):
    counts = iter([1, 2])

    def fake_extract(model, dataset, **_):
        reps = [torch.randn(len(dataset), 10, 16) for _ in range(next(counts))]
        return reps, [{"label": 0, "rep_lengths": [10] * len(reps)}] * len(dataset)

    monkeypatch.setattr(
        "audio_benchmark.benchmark.extract_representations", fake_extract
    )
    benchmark = make_benchmark(tmp_path, enable_cache=False)
    with pytest.raises(InvalidModelOutputError, match=r"\(1\) does not match .* \(2\)"):
        run(benchmark, DummyAudioModel())


def test_benchmark_result_print_summary(capsys):
    result = BenchmarkResult(
        model_name="model_a",
        dataset_name="dataset_a",
        task_name="custom_task",
        metrics={"custom_score": 0.95, "value": 0.95, "normalized_value": 0.95},
        cached=False,
        representations_shape=(10, 20, 64),
        representation_index=0,
    )
    result.print_summary()
    out = capsys.readouterr().out
    assert "Main Metric (value): 0.9500" in out
    assert "custom_score" in out
