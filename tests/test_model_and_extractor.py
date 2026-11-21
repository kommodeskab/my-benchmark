"""Tests for representation model validation and feature extraction."""

import pytest
import torch
from torch import nn

from audio_benchmark.dummy import DummyAudioDataset, DummyAudioModel
from audio_benchmark.exceptions import InvalidModelError, InvalidModelOutputError
from audio_benchmark.extractor import extract_representations


class BareTensorModel(nn.Module):
    """Outputs a bare torch.Tensor instead of required list of tensors."""

    def forward(self, x):
        return torch.randn(x.shape[0], 10, 64)


class EmptyListModel(nn.Module):
    """Outputs an empty list."""

    def forward(self, x):
        return []


class Invalid2DModel(nn.Module):
    """Outputs (B, C) inside list instead of required (B, T', C')."""

    def forward(self, x):
        return [torch.randn(x.shape[0], 64)]


class InvalidBatchModel(nn.Module):
    """Returns wrong batch dimension inside list."""

    def forward(self, x):
        return [torch.randn(1, 10, 64)]


def test_dummy_model_shapes():
    model = DummyAudioModel(in_channels=1, representation_dim=32)
    dummy_input = torch.randn(2, 1, 320)
    output = model(dummy_input)

    assert isinstance(output, list)
    assert len(output) == 2
    assert output[0].ndim == 3
    assert output[0].shape[0] == 2
    assert output[0].shape[1] == 32
    assert output[0].shape[2] > 0

    assert output[1].ndim == 3
    assert output[1].shape[0] == 2
    assert output[1].shape[1] == 32
    assert output[1].shape[2] > 0


def test_extract_representations_success():
    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)

    representations, metadata = extract_representations(
        model=model,
        dataset=dataset,
        batch_size=3,
        device="cpu",
    )

    assert isinstance(representations, list)
    assert len(representations) == 2
    assert representations[0].shape[0] == 6
    assert representations[0].shape[2] == 32
    assert representations[1].shape[0] == 6
    assert representations[1].shape[2] == 16
    assert len(metadata) == 6
    assert metadata[0]["label"] in [0, 1]
    assert "rep_lengths" in metadata[0]
    assert len(metadata[0]["rep_lengths"]) == 2


def test_extract_representations_rejects_non_module():
    dataset = DummyAudioDataset(num_samples=2, audio_length=320)
    with pytest.raises(InvalidModelError, match="instance of torch.nn.Module"):
        extract_representations(model="not_a_model", dataset=dataset)


def test_extract_representations_rejects_bare_tensor():
    dataset = DummyAudioDataset(num_samples=4, audio_length=320)
    bad_model = BareTensorModel()
    with pytest.raises(
        InvalidModelOutputError,
        match="must return a list of torch.Tensor",
    ):
        extract_representations(model=bad_model, dataset=dataset, batch_size=2)


def test_extract_representations_rejects_empty_list():
    dataset = DummyAudioDataset(num_samples=4, audio_length=320)
    bad_model = EmptyListModel()
    with pytest.raises(
        InvalidModelOutputError,
        match="non-empty list",
    ):
        extract_representations(model=bad_model, dataset=dataset, batch_size=2)


def test_extract_representations_rejects_invalid_output_dimensions():
    dataset = DummyAudioDataset(num_samples=4, audio_length=320)
    bad_model = Invalid2DModel()
    with pytest.raises(
        InvalidModelOutputError,
        match="must be 3-dimensional with shape \\(B, C', T'\\)",
    ):
        extract_representations(model=bad_model, dataset=dataset, batch_size=2)


def test_extract_representations_rejects_batch_dimension_mismatch():
    dataset = DummyAudioDataset(num_samples=4, audio_length=320)
    bad_model = InvalidBatchModel()
    with pytest.raises(InvalidModelOutputError, match="batch dimension"):
        extract_representations(model=bad_model, dataset=dataset, batch_size=2)


def test_extract_representations_streaming_mmap(tmp_path):
    dataset = DummyAudioDataset(num_samples=8, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)
    mmap_file = tmp_path / "streaming_reps.npy"

    reps, metadata = extract_representations(
        model=model,
        dataset=dataset,
        batch_size=2,
        device="cpu",
        mmap_path=mmap_file,
    )

    assert (tmp_path / "streaming_reps_0.npy").is_file()
    assert (tmp_path / "streaming_reps_1.npy").is_file()
    assert isinstance(reps, list)
    assert len(reps) == 2
    assert reps[0].shape[0] == 8
    assert reps[0].shape[2] == 32
    assert reps[1].shape[0] == 8
    assert reps[1].shape[2] == 16
    assert len(metadata) == 8


def test_extract_representations_empty_dataset():
    empty_dataset = DummyAudioDataset(num_samples=0, audio_length=320)
    model = DummyAudioModel(representation_dim=16)

    from audio_benchmark.exceptions import InvalidDatasetError

    with pytest.raises(InvalidDatasetError, match="Dataset is empty"):
        extract_representations(
            model=model,
            dataset=empty_dataset,
            batch_size=2,
            device="cpu",
        )


def test_extract_representations_progress_bar(monkeypatch):
    calls = []

    def mock_tqdm(iterable, *args, **kwargs):
        calls.append((args, kwargs))
        return iterable

    monkeypatch.setattr("audio_benchmark.extractor.tqdm", mock_tqdm)

    dataset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)

    # 1. Default show_progress=True
    extract_representations(model=model, dataset=dataset, batch_size=2, device="cpu")
    assert len(calls) == 1
    assert calls[0][1].get("desc") == "Extracting features"
    assert calls[0][1].get("disable") is False

    # 2. Explicit show_progress=False
    extract_representations(
        model=model, dataset=dataset, batch_size=2, device="cpu", show_progress=False
    )
    assert len(calls) == 2
    assert calls[1][1].get("disable") is True


def test_extract_representations_variable_length_batches_expands_memmap(tmp_path):
    """Verify memmap grows when a later batch has longer audio than the first batch."""

    class _VarLenDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.lengths = [160, 240, 480, 640]

        def __len__(self):
            return len(self.lengths)

        def __getitem__(self, idx):
            return {
                "waveform": torch.randn(1, self.lengths[idx]),
                "sample_rate": 16000,
                "metadata": {"tokens": ["a", "b"]},
            }

    dataset = _VarLenDataset()
    model = DummyAudioModel(representation_dim=16)
    mmap_file = tmp_path / "var_len_reps.npy"

    reps, metadata = extract_representations(
        model=model,
        dataset=dataset,
        batch_size=2,
        device="cpu",
        mmap_path=mmap_file,
        show_progress=False,
    )

    expected_max_t_0 = model(torch.randn(1, 1, 640))[0].shape[2]
    expected_max_t_1 = model(torch.randn(1, 1, 640))[1].shape[2]
    assert isinstance(reps, list)
    assert len(reps) == 2
    assert reps[0].shape == (4, expected_max_t_0, 32)
    assert reps[1].shape == (4, expected_max_t_1, 16)
    assert all("rep_lengths" in m for m in metadata)
    assert all("rep_length" in m for m in metadata)
    assert metadata[0]["rep_lengths"][1] < metadata[1]["rep_lengths"][1]
    assert metadata[2]["rep_lengths"][1] < metadata[3]["rep_lengths"][1]
    assert metadata[3]["rep_lengths"][1] == expected_max_t_1
    assert reps[0].dtype == torch.float16
    assert reps[1].dtype == torch.float16


@pytest.mark.parametrize(
    ("dtype_arg", "expected_torch_dtype"),
    [
        ("float16", torch.float16),
        ("float32", torch.float32),
        (torch.float64, torch.float64),
    ],
)
def test_extract_representations_dtypes(tmp_path, dtype_arg, expected_torch_dtype):
    dataset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)

    reps, _ = extract_representations(
        model=model,
        dataset=dataset,
        batch_size=2,
        device="cpu",
        mmap_path=tmp_path / "reps.npy",
        show_progress=False,
        dtype=dtype_arg,
    )
    assert reps[0].dtype == expected_torch_dtype
    assert reps[1].dtype == expected_torch_dtype


def test_extract_representations_rejects_invalid_dtype():
    dataset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)

    with pytest.raises(ValueError, match="Unsupported feature dtype"):
        extract_representations(
            model=model,
            dataset=dataset,
            batch_size=2,
            device="cpu",
            dtype="bfloat16",
        )


def test_extract_representations_with_pooling_matches_full_pooling(tmp_path):
    from audio_benchmark.tasks.base import BaseTask

    dataset = DummyAudioDataset(num_samples=6, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)

    full_reps, full_meta = extract_representations(
        model=model,
        dataset=dataset,
        batch_size=2,
        device="cpu",
        show_progress=False,
    )
    pooled_reps, pooled_meta = extract_representations(
        model=model,
        dataset=dataset,
        batch_size=2,
        device="cpu",
        mmap_path=tmp_path / "pooled.npy",
        show_progress=False,
        pooling="mean",
    )

    assert len(pooled_reps) == len(full_reps)
    for full_r, pooled_r in zip(full_reps, pooled_reps, strict=True):
        assert pooled_r.ndim == 2
        assert torch.allclose(
            pooled_r, BaseTask.apply_pooling(full_r, "mean"), rtol=1e-3, atol=1e-3
        )
    assert pooled_meta[0]["rep_lengths"] == full_meta[0]["rep_lengths"]


def test_extract_representations_rejects_invalid_pooling():
    dataset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    model = DummyAudioModel(representation_dim=16)

    with pytest.raises(ValueError, match="Unknown pooling method"):
        extract_representations(
            model=model,
            dataset=dataset,
            batch_size=2,
            device="cpu",
            pooling="sum",
        )


def test_extract_representations_rejects_inconsistent_channel_dim():
    class _ChangingChannelModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            channels = 8 if self.calls == 1 else 12
            return [torch.randn(x.shape[0], channels, 5)]

    dataset = DummyAudioDataset(num_samples=4, audio_length=320, num_classes=2)
    with pytest.raises(InvalidModelOutputError, match="Inconsistent feature dimension"):
        extract_representations(
            model=_ChangingChannelModel(),
            dataset=dataset,
            batch_size=2,
            device="cpu",
            show_progress=False,
        )


@pytest.mark.parametrize("bad_shape", [(8, 0), (0, 5)])
def test_extract_representations_rejects_zero_sized_dimensions(bad_shape):
    class _ZeroDimModel(nn.Module):
        def forward(self, x):
            return [torch.empty(x.shape[0], bad_shape[0], bad_shape[1])]

    dataset = DummyAudioDataset(num_samples=2, audio_length=320, num_classes=2)
    with pytest.raises(
        InvalidModelOutputError, match="non-zero feature and temporal dimensions"
    ):
        extract_representations(
            model=_ZeroDimModel(),
            dataset=dataset,
            batch_size=2,
            device="cpu",
            show_progress=False,
        )
