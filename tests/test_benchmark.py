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
