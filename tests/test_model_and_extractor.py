"""Tests for model output validation and representation extraction."""

import pytest
import torch
from torch import nn

from audio_benchmark.dummy import DummyAudioDataset, DummyAudioModel
from audio_benchmark.exceptions import (
    InvalidDatasetError,
    InvalidModelError,
    InvalidModelOutputError,
)
from audio_benchmark.extractor import extract_representations
from audio_benchmark.tasks.base import apply_pooling


class LambdaModel(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def extract(model, dataset, **extract_args):
    return extract_representations(
        model=model,
        dataset=dataset,
        batch_size=2,
        device="cpu",
        show_progress=False,
        **extract_args,
    )


def test_extract_representations_writes_one_memmap_per_representation(tmp_path):
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)

    reps, metadata = extract(model, dataset, mmap_dir=tmp_path)

    assert [r.shape[0] for r in reps] == [6, 6]
    assert [r.shape[2] for r in reps] == [32, 16]
    assert (tmp_path / "representations_0.npy").is_file()
    assert (tmp_path / "representations_1.npy").is_file()
    assert len(metadata) == 6
    assert metadata[0]["label"] in [0, 1]
    assert metadata[0]["rep_lengths"] == [r.shape[1] for r in reps]


def test_extract_representations_grows_memmap_for_longer_later_batches(tmp_path):
    class VariableLengthDataset(torch.utils.data.Dataset):
        lengths = (160, 240, 480, 640)

        def __len__(self):
            return len(self.lengths)

        def __getitem__(self, idx):
            return {
                "waveform": torch.randn(1, self.lengths[idx]),
                "sample_rate": 16000,
                "metadata": {"tokens": ["a", "b"]},
            }

    model = DummyAudioModel(representation_dim=16)
    reps, metadata = extract(model, VariableLengthDataset(), mmap_dir=tmp_path)

    full_lengths = [out.shape[2] for out in model(torch.randn(1, 1, 640))]
    assert reps[0].shape == (4, full_lengths[0], 32)
    assert reps[1].shape == (4, full_lengths[1], 16)
    assert reps[0].dtype == torch.float16
    valid_lengths = [m["rep_lengths"][1] for m in metadata]
    assert valid_lengths == sorted(valid_lengths)
    assert valid_lengths[0] < valid_lengths[-1] == full_lengths[1]


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_extract_representations_dtypes(tmp_path, dtype):
    dataset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    reps, _ = extract(DummyAudioModel(representation_dim=16), dataset, dtype=dtype)
    assert all(r.dtype == getattr(torch, dtype) for r in reps)


def test_extract_representations_batch_pooling_matches_full_pooling(tmp_path):
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)

    full_reps, full_meta = extract(model, dataset)
    pooled_reps, pooled_meta = extract(
        model, dataset, mmap_dir=tmp_path, pooling="mean"
    )

    for full, pooled in zip(full_reps, pooled_reps, strict=True):
        assert pooled.ndim == 2
        assert torch.allclose(pooled, apply_pooling(full, "mean"), rtol=1e-3, atol=1e-3)
    assert pooled_meta[0]["rep_lengths"] == full_meta[0]["rep_lengths"]


@pytest.mark.parametrize(
    ("dtype", "pooling", "match"),
    [
        ("bfloat16", None, "Unsupported feature dtype"),
        (" float32", None, "Unsupported feature dtype"),
        (torch.float32, None, "Unsupported feature dtype"),
        ("float16", "sum", "Unknown pooling method"),
    ],
)
def test_extract_representations_rejects_invalid_arguments(dtype, pooling, match):
    dataset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    with pytest.raises(ValueError, match=match):
        extract(DummyAudioModel(), dataset, dtype=dtype, pooling=pooling)


def test_extract_representations_rejects_invalid_inputs():
    dataset = DummyAudioDataset(num_samples=2, audio_length=320)
    with pytest.raises(InvalidModelError, match="instance of torch.nn.Module"):
        extract("not_a_model", dataset)
    with pytest.raises(InvalidDatasetError, match="Dataset is empty"):
        extract(DummyAudioModel(), DummyAudioDataset(num_samples=0, audio_length=320))


@pytest.mark.parametrize(
    ("forward", "match"),
    [
        (
            lambda x: torch.randn(x.shape[0], 10, 64),
            "must return a list of torch.Tensor",
        ),
        (lambda x: [], "non-empty list"),
        (lambda x: [torch.randn(x.shape[0], 64)], r"must be 3-dimensional"),
        (lambda x: [torch.randn(1, 10, 64)], "batch dimension"),
        (lambda x: [torch.empty(x.shape[0], 8, 0)], "non-zero feature and temporal"),
        (lambda x: [torch.empty(x.shape[0], 0, 5)], "non-zero feature and temporal"),
    ],
)
def test_extract_representations_rejects_invalid_model_outputs(forward, match):
    dataset = DummyAudioDataset(num_samples=4, audio_length=320)
    with pytest.raises(InvalidModelOutputError, match=match):
        extract(LambdaModel(forward), dataset)


def test_extract_representations_rejects_changing_feature_dims():
    calls = iter([8, 12])
    model = LambdaModel(lambda x: [torch.randn(x.shape[0], next(calls), 5)])
    dataset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    with pytest.raises(InvalidModelOutputError, match="Inconsistent feature dimension"):
        extract(model, dataset)
