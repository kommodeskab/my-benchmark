"""Tests for the on-disk representation cache."""

import numpy as np
import pytest
import torch

from audio_benchmark.cache import RepresentationCache


def _write_entry(
    cache: RepresentationCache,
    model_name: str,
    dataset_name: str,
    reps: list[torch.Tensor],
    dtype: str = "float16",
    pooling: str | None = None,
) -> None:
    """Write an entry the same way AudioBenchmark does: stage files, then commit."""
    temp_dir = cache.prepare_temp_dir(model_name, dataset_name)
    for i, rep in enumerate(reps):
        np.save(temp_dir / f"representations_{i}.npy", rep.numpy().astype(dtype))
    cache.commit_temp_dir(
        temp_dir=temp_dir,
        model_name=model_name,
        dataset_name=dataset_name,
        metadata=[{"idx": i} for i in range(reps[0].shape[0])],
        representations_shapes=[tuple(rep.shape) for rep in reps],
        dtype=dtype,
        pooling=pooling,
    )


def test_cache_roundtrip_is_memory_mapped_and_copy_on_write(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    reps = [torch.randn(15, 8, 32), torch.randn(15, 4, 16)]
    _write_entry(cache, "m", "d", reps)

    assert cache.has("m", "d", dtype="float16", pooling=None, num_samples=15)
    manifest = cache.load_manifest("m", "d")
    assert manifest["num_representations"] == 2
    assert manifest["shapes"] == [[15, 8, 32], [15, 4, 16]]
    assert len(cache.load_metadata("m", "d")) == 15

    loaded = cache.load_representation("m", "d", 1)
    assert loaded.dtype == torch.float16
    assert torch.equal(loaded, reps[1].to(torch.float16))

    loaded[0, 0, 0] = 999.0
    assert cache.load_representation("m", "d", 1)[0, 0, 0] != 999.0


def test_cache_has_requires_matching_dtype_pooling_and_num_samples(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    _write_entry(cache, "m", "d", [torch.randn(4, 8)], dtype="float32", pooling="mean")

    assert cache.has("m", "d", dtype="float32", pooling="mean", num_samples=4)
    assert not cache.has("m", "d", dtype="float16", pooling="mean", num_samples=4)
    assert not cache.has("m", "d", dtype="float32", pooling=None, num_samples=4)
    assert not cache.has("m", "d", dtype="float32", pooling="mean", num_samples=5)
    assert not cache.has("other", "d", dtype="float32", pooling="mean", num_samples=4)


def test_cache_has_is_false_when_a_representation_file_is_missing(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    _write_entry(cache, "m", "d", [torch.randn(4, 3, 8), torch.randn(4, 2, 8)])
    (cache.entry_dir("m", "d") / "representations_1.npy").unlink()
    assert not cache.has("m", "d", dtype="float16", pooling=None, num_samples=4)


def test_cache_clear(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path)
    reps = [torch.randn(5, 10, 32)]
    for model_name, dataset_name in (("m1", "a"), ("m1", "b"), ("m2", "a")):
        _write_entry(cache, model_name, dataset_name, reps)

    def has(model_name: str, dataset_name: str) -> bool:
        return cache.has(
            model_name, dataset_name, dtype="float16", pooling=None, num_samples=5
        )

    with pytest.raises(ValueError, match="requires model_name"):
        cache.clear(dataset_name="a")
    assert has("m1", "a") and has("m2", "a")

    cache.clear("m1", "a")
    assert not has("m1", "a")
    assert has("m1", "b")

    cache.clear("m1")
    assert not has("m1", "b")
    assert has("m2", "a")

    cache.clear()
    assert not tmp_path.exists()


def test_cache_does_not_create_directories_until_written(tmp_path):
    cache = RepresentationCache(cache_dir=tmp_path / "cache")
    assert not cache.has("m", "d", dtype="float16", pooling=None, num_samples=1)
    assert not (tmp_path / "cache").exists()
