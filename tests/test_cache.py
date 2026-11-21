"""Tests for representation caching mechanism."""

import pytest
import torch

from audio_benchmark.cache import RepresentationCache


def test_cache_save_and_load(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    model_name = "test_model_v1"
    dataset_name = "test_dataset"

    assert not cache.has(model_name, dataset_name)

    reps = [torch.randn(20, 15, 64), torch.randn(20, 10, 32)]
    metadata = [{"label": i % 3, "sample_id": i} for i in range(20)]

    saved_path = cache.save(model_name, dataset_name, reps, metadata)
    assert saved_path.exists()
    assert cache.has(model_name, dataset_name)

    loaded_reps, loaded_meta = cache.load(model_name, dataset_name)
    assert isinstance(loaded_reps, list)
    assert len(loaded_reps) == 2
    assert loaded_reps[0].dtype == torch.float16
    assert loaded_reps[1].dtype == torch.float16
    assert torch.allclose(reps[0].to(torch.float16), loaded_reps[0])
    assert torch.allclose(reps[1].to(torch.float16), loaded_reps[1])
    assert len(loaded_meta) == 20
    assert loaded_meta[5]["label"] == metadata[5]["label"]


def test_cache_load_nonexistent_raises(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        cache.load("non_existent_model", "non_existent_dataset")


def test_cache_clear(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    reps = [torch.randn(5, 10, 32)]
    meta = [{"label": 0} for _ in range(5)]

    cache.save("model1", "dataA", reps, meta)
    cache.save("model1", "dataB", reps, meta)
    cache.save("model2", "dataA", reps, meta)

    assert cache.has("model1", "dataA")
    assert cache.has("model1", "dataB")
    assert cache.has("model2", "dataA")

    # Clear specific dataset
    cache.clear("model1", "dataA")
    assert not cache.has("model1", "dataA")
    assert cache.has("model1", "dataB")

    # Clear specific model
    cache.clear("model1")
    assert not cache.has("model1", "dataB")
    assert cache.has("model2", "dataA")

    # Clear all
    cache.clear()
    assert not cache.has("model2", "dataA")


def test_cache_memmap_files_and_manifest(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    model_name = "encoder_large"
    dataset_name = "audio_set_10k"

    reps = [torch.randn(15, 8, 32), torch.randn(15, 4, 16)]
    meta = [{"idx": i} for i in range(15)]

    entry_dir = cache.save(model_name, dataset_name, reps, meta)
    assert entry_dir.is_dir()
    assert (entry_dir / "representations_0.npy").is_file()
    assert (entry_dir / "representations_1.npy").is_file()
    assert (entry_dir / "metadata.pt").is_file()
    assert (entry_dir / "manifest.json").is_file()

    # Load and verify it is backed by memory-mapping
    loaded_reps, loaded_meta = cache.load(model_name, dataset_name)
    assert isinstance(loaded_reps, list)
    assert len(loaded_reps) == 2
    assert loaded_reps[0].shape == (15, 8, 32)
    assert loaded_reps[1].shape == (15, 4, 16)
    assert loaded_reps[0].dtype == torch.float16
    assert loaded_reps[1].dtype == torch.float16
    assert len(loaded_meta) == 15
    assert torch.allclose(reps[0].to(torch.float16), loaded_reps[0])
    assert torch.allclose(reps[1].to(torch.float16), loaded_reps[1])

    # Test copy-on-write behavior (modifying loaded tensor does not corrupt disk)
    loaded_reps[0][0, 0, 0] = 999.0
    fresh_reps, _ = cache.load(model_name, dataset_name)
    assert fresh_reps[0][0, 0, 0] != 999.0


@pytest.mark.parametrize(
    ("dtype_arg", "expected_torch_dtype", "expected_str"),
    [
        ("float16", torch.float16, "float16"),
        (torch.float32, torch.float32, "float32"),
        ("float64", torch.float64, "float64"),
    ],
)
def test_cache_dtype_variants_and_has_check(
    tmp_path, dtype_arg, expected_torch_dtype, expected_str
):
    cache = RepresentationCache(cache_dir=tmp_path)
    reps = [torch.randn(4, 6, 8)]
    meta = [{"idx": i} for i in range(4)]

    cache.save("m", "d", reps, meta, dtype=dtype_arg)
    assert cache.has("m", "d", dtype=expected_str)
    other_dtype = "float32" if expected_str != "float32" else "float16"
    assert not cache.has("m", "d", dtype=other_dtype)

    loaded_reps, _ = cache.load("m", "d")
    assert loaded_reps[0].dtype == expected_torch_dtype
    assert torch.allclose(reps[0].to(expected_torch_dtype), loaded_reps[0])


def test_cache_invalid_dtype_raises(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    with pytest.raises(ValueError, match="Unsupported feature dtype"):
        cache.save("m", "d", [torch.randn(2, 3, 4)], [{"idx": 0}], dtype="int32")


def test_cache_load_single_representation_and_manifest(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    reps = [torch.randn(5, 8), torch.randn(5, 16)]
    meta = [{"idx": i} for i in range(5)]

    cache.save("m", "d", reps, meta, dtype="float16", pooling="mean")
    manifest = cache.load_manifest("m", "d")
    assert manifest["pooling"] == "mean"
    assert manifest["num_representations"] == 2

    loaded_meta = cache.load_metadata("m", "d")
    assert len(loaded_meta) == 5

    rep1 = cache.load_representation("m", "d", 1)
    assert rep1.shape == (5, 16)
    assert torch.allclose(rep1, reps[1].to(torch.float16))


def test_cache_has_does_not_create_empty_model_directory(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    assert not cache.has("ghost_model", "ghost_dataset")
    assert not (tmp_path / "ghost_model").exists()


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        '{"num_representations": null}',
        '{"num_representations": 0}',
        '{"num_representations": -1}',
        '{"num_representations": true}',
    ],
)
def test_cache_has_handles_malformed_manifests(tmp_path, content):
    cache = RepresentationCache(cache_dir=tmp_path)
    entry_dir = cache.get_cache_path("bad_model", "bad_ds")
    entry_dir.mkdir(parents=True)
    (entry_dir / "metadata.pt").write_bytes(b"placeholder")
    (entry_dir / "manifest.json").write_text(content, encoding="utf-8")
    assert not cache.has("bad_model", "bad_ds")
