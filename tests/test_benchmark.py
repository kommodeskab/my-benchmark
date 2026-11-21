"""End-to-end integration tests for AudioBenchmark."""

import pytest

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.classifiers import KNNBenchmarkClassifier, MLPBenchmarkClassifier
from audio_benchmark.dummy import DummyAudioDataset, DummyAudioModel
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


def test_benchmark_end_to_end_dummy(tmp_path):
    # Tiny dataset and short audio length for near-instant execution
    train_dataset = DummyAudioDataset(num_samples=12, audio_length=320, num_classes=3)
    test_dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=3)
    model = DummyAudioModel(representation_dim=16)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    benchmark = AudioBenchmark(
        dataset=train_dataset,
        testset=test_dataset,
        task=task,
        dataset_name="dummy_audio",
        cache_dir=tmp_path,
        enable_cache=True,
    )

    # 1. First run: should compute and cache representations
    results1 = benchmark.run(
        model=model,
        model_name="dummy_encoder_v1",
        batch_size=4,
        device="cpu",
    )

    assert isinstance(results1, list)
    assert len(results1) == 2
    assert results1[0].model_name == "dummy_encoder_v1"
    assert results1[0].representation_index == 0
    assert results1[1].representation_index == 1
    assert not results1[0].cached
    assert results1[0].representations_shape[0] == 12
    assert "accuracy" in results1[0].metrics

    # 2. Second run: should hit cache
    results2 = benchmark.run(
        model=model,
        model_name="dummy_encoder_v1",
        batch_size=4,
        device="cpu",
    )

    assert results2[0].cached
    assert results2[0].metrics["accuracy"] == results1[0].metrics["accuracy"]

    # 3. Third run with force_recompute=True: should bypass cache
    results3 = benchmark.run(
        model=model,
        model_name="dummy_encoder_v1",
        batch_size=4,
        device="cpu",
        force_recompute=True,
    )

    assert not results3[0].cached

    # 4. Reuse benchmark instance with a different model
    model2 = DummyAudioModel(representation_dim=16)
    results4 = benchmark.run(
        model=model2,
        model_name="dummy_encoder_v2",
        batch_size=4,
        device="cpu",
    )

    assert results4[0].model_name == "dummy_encoder_v2"
    assert not results4[0].cached
    assert "accuracy" in results4[0].metrics


def test_benchmark_requires_testset(tmp_path):
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    with pytest.raises(TypeError):
        AudioBenchmark(
            dataset=dataset,
            task=task,
            dataset_name="dummy_audio",
            cache_dir=tmp_path,
            enable_cache=False,
        )

    with pytest.raises(TypeError, match="testset must be an instantiated Dataset"):
        AudioBenchmark(
            dataset=dataset,
            testset=None,
            task=task,
            dataset_name="dummy_audio",
            cache_dir=tmp_path,
            enable_cache=False,
        )


def test_benchmark_requires_dataset_name(tmp_path):
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    testset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    with pytest.raises(TypeError):
        AudioBenchmark(
            dataset=dataset,
            testset=testset,
            task=task,
            cache_dir=tmp_path,
            enable_cache=False,
        )

    with pytest.raises(ValueError, match="dataset_name must be a non-empty string"):
        AudioBenchmark(
            dataset=dataset,
            testset=testset,
            task=task,
            dataset_name="",
            cache_dir=tmp_path,
            enable_cache=False,
        )


def test_benchmark_requires_base_task(tmp_path):
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    testset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)

    # Passing string instead of BaseTask must raise TypeError
    with pytest.raises(TypeError, match="task must be an instance of BaseTask"):
        AudioBenchmark(
            dataset=dataset,
            testset=testset,
            task="global_classification",
            dataset_name="dummy_audio",
            cache_dir=tmp_path,
            enable_cache=False,
        )


def test_benchmark_with_custom_task_instance(tmp_path):
    dataset = DummyAudioDataset(num_samples=10, audio_length=320, num_classes=2)
    testset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)

    task = GlobalClassificationTask(
        classifier=MLPBenchmarkClassifier(epochs=1, device="cpu"),
    )

    benchmark = AudioBenchmark(
        dataset=dataset,
        testset=testset,
        task=task,
        dataset_name="dummy_audio",
        cache_dir=tmp_path,
        enable_cache=False,
    )

    results = benchmark.run(
        model=model,
        model_name="dummy_mlp_test",
        batch_size=5,
        device="cpu",
    )

    assert isinstance(results, list)
    assert results[0].metrics["classifier"] == "MLPBenchmarkClassifier"
    assert "accuracy" in results[0].metrics


def test_benchmark_show_progress_in_run(tmp_path):
    dataset = DummyAudioDataset(num_samples=8, audio_length=320, num_classes=2)
    testset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    benchmark = AudioBenchmark(
        dataset=dataset,
        testset=testset,
        task=task,
        dataset_name="dummy_audio",
        cache_dir=tmp_path,
        enable_cache=False,
    )
    assert not hasattr(benchmark, "show_progress")

    results = benchmark.run(
        model=model,
        model_name="dummy_progress_test",
        batch_size=4,
        device="cpu",
        show_progress=False,
    )
    assert isinstance(results, list)
    assert "accuracy" in results[0].metrics


def test_benchmark_run_requires_model(tmp_path):
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    testset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    benchmark = AudioBenchmark(
        dataset=dataset,
        testset=testset,
        task=task,
        dataset_name="dummy_audio",
        cache_dir=tmp_path,
        enable_cache=False,
    )

    with pytest.raises(TypeError):
        benchmark.run(model_name="dummy")

    with pytest.raises(
        TypeError, match="model must be an instantiated torch.nn.Module"
    ):
        benchmark.run(model=None, model_name="dummy")


def test_benchmark_run_rejects_dataset_args(tmp_path):
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    testset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    benchmark = AudioBenchmark(
        dataset=dataset,
        testset=testset,
        task=task,
        dataset_name="dummy_audio",
        cache_dir=tmp_path,
        enable_cache=False,
    )

    with pytest.raises(TypeError):
        benchmark.run(model=model, model_name="dummy", dataset=dataset)


def test_benchmark_run_dtype_default_and_override(tmp_path):
    train_dataset = DummyAudioDataset(num_samples=8, audio_length=320, num_classes=2)
    test_dataset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)
    task = GlobalClassificationTask(classifier=KNNBenchmarkClassifier())

    benchmark = AudioBenchmark(
        dataset=train_dataset,
        testset=test_dataset,
        task=task,
        dataset_name="dummy_audio",
        cache_dir=tmp_path,
        enable_cache=True,
    )

    res_default = benchmark.run(
        model=model,
        model_name="m_dtype",
        batch_size=4,
        device="cpu",
        show_progress=False,
    )
    assert not res_default[0].cached
    assert benchmark.cache.has("m_dtype", "dummy_audio_train", dtype="float16")

    res_hit = benchmark.run(
        model=model,
        model_name="m_dtype",
        batch_size=4,
        device="cpu",
        show_progress=False,
    )
    assert res_hit[0].cached

    res_fp32 = benchmark.run(
        model=model,
        model_name="m_dtype",
        batch_size=4,
        device="cpu",
        show_progress=False,
        dtype="float32",
    )
    assert not res_fp32[0].cached
    assert benchmark.cache.has("m_dtype", "dummy_audio_train", dtype="float32")


def test_benchmark_prepools_fixed_length_and_invalidates_for_sequence_head(tmp_path):
    from audio_benchmark.classifiers import TransformerBenchmarkClassifier
    from audio_benchmark.dataset import BaseDataset

    train_ds = BaseDataset(
        DummyAudioDataset(num_samples=8, audio_length=320, num_classes=2),
        dataset_name="fixed_train",
        sample_rate=16000,
        length=320,
    )
    test_ds = BaseDataset(
        DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2),
        dataset_name="fixed_test",
        sample_rate=16000,
        length=320,
    )
    model = DummyAudioModel(representation_dim=16)

    pooled_bench = AudioBenchmark(
        dataset=train_ds,
        testset=test_ds,
        task=GlobalClassificationTask(classifier=KNNBenchmarkClassifier()),
        dataset_name="fixed_ds",
        cache_dir=tmp_path,
        enable_cache=True,
    )
    pooled_res = pooled_bench.run(
        model=model,
        model_name="m_pool",
        batch_size=4,
        device="cpu",
        show_progress=False,
    )
    assert len(pooled_res[0].representations_shape) == 3
    manifest = pooled_bench.cache.load_manifest("m_pool", "fixed_ds_train")
    assert manifest["pooling"] == "mean"
    assert len(manifest["shapes"][0]) == 2

    # Sequence head must not hit the 2D pre-pooled cache
    seq_bench = AudioBenchmark(
        dataset=train_ds,
        testset=test_ds,
        task=GlobalClassificationTask(
            classifier=TransformerBenchmarkClassifier(epochs=1, show_progress=False)
        ),
        dataset_name="fixed_ds",
        cache_dir=tmp_path,
        enable_cache=True,
    )
    seq_res = seq_bench.run(
        model=model,
        model_name="m_pool",
        batch_size=4,
        device="cpu",
        show_progress=False,
    )
    assert not seq_res[0].cached
    manifest_after = seq_bench.cache.load_manifest("m_pool", "fixed_ds_train")
    assert manifest_after["pooling"] is None
    assert len(manifest_after["shapes"][0]) == 3

    # A pooled head should reuse the unpooled 3D cache without recomputing
    pooled_again = pooled_bench.run(
        model=model,
        model_name="m_pool",
        batch_size=4,
        device="cpu",
        show_progress=False,
    )
    assert pooled_again[0].cached


def test_benchmark_does_not_prepool_custom_dataset_with_unrelated_length_attr(tmp_path):
    import torch
    from torch import nn
    from torch.utils.data import Dataset

    from audio_benchmark.classifiers import LinearBenchmarkClassifier
    from audio_benchmark.extractor import extract_representations

    class _CustomVarLenDataset(Dataset):
        def __init__(self, lengths):
            self.lengths = lengths
            self.length = len(lengths)

        def __len__(self):
            return len(self.lengths)

        def __getitem__(self, idx):
            return {
                "waveform": torch.ones(1, self.lengths[idx]),
                "sample_rate": 16000,
                "metadata": {"label": idx % 2},
            }

    class _ConstModel(nn.Module):
        def forward(self, x):
            return [x.unfold(-1, 16, 16).mean(-1).repeat(1, 4, 1)]

    train_ds = _CustomVarLenDataset([160, 160, 640, 640])
    test_ds = _CustomVarLenDataset([160, 640])
    model = _ConstModel()
    bench = AudioBenchmark(
        dataset=train_ds,
        testset=test_ds,
        task=GlobalClassificationTask(
            classifier=LinearBenchmarkClassifier(), pooling="mean"
        ),
        dataset_name="custom_varlen",
        cache_dir=tmp_path,
        enable_cache=True,
    )
    bench.run(
        model=model,
        model_name="const_m",
        batch_size=2,
        device="cpu",
        show_progress=False,
    )

    manifest = bench.cache.load_manifest("const_m", "custom_varlen_train")
    assert manifest["pooling"] is None
    cached_rep = bench.cache.load_representation("const_m", "custom_varlen_train", 0)
    full_reps, _ = extract_representations(
        model=model, dataset=train_ds, batch_size=2, device="cpu", show_progress=False
    )
    assert torch.allclose(cached_rep.mean(dim=1), full_reps[0].mean(dim=1))


def test_benchmark_pooling_first_reports_max_temporal_shape(tmp_path):
    import torch
    from torch.utils.data import Dataset

    from audio_benchmark.extractor import extract_representations

    class _VarLenDataset(Dataset):
        def __init__(self, lengths):
            self.lengths = lengths

        def __len__(self):
            return len(self.lengths)

        def __getitem__(self, idx):
            return {
                "waveform": torch.randn(1, self.lengths[idx]),
                "sample_rate": 16000,
                "metadata": {"label": idx % 2},
            }

    train_ds = _VarLenDataset([160, 160, 640, 640])
    test_ds = _VarLenDataset([160, 640])
    model = DummyAudioModel(representation_dim=8)
    bench = AudioBenchmark(
        dataset=train_ds,
        testset=test_ds,
        task=GlobalClassificationTask(
            classifier=KNNBenchmarkClassifier(n_neighbors=1), pooling="first"
        ),
        dataset_name="var_first",
        cache_dir=tmp_path,
        enable_cache=True,
    )
    res = bench.run(
        model=model, model_name="dm", batch_size=2, device="cpu", show_progress=False
    )
    full_reps, _ = extract_representations(
        model=model, dataset=train_ds, batch_size=2, device="cpu", show_progress=False
    )
    assert res[0].representations_shape == tuple(full_reps[0].shape)
    assert res[1].representations_shape == tuple(full_reps[1].shape)
