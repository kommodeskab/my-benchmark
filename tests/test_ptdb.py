"""Tests for the PTDB-TUG dataset wrapper (Hugging Face loading is mocked)."""

import math
from unittest.mock import patch

import pytest
import torch
from datasets import Audio
from helpers import make_hf_dataset

from audio_benchmark.datasets import PTDBTUGDataset


def _stored_pitch_columns(f0_hz: list[float], voicing: list[float]):
    """Mimic the Hub columns: cents (-inf unvoiced) and a 3-bin pitch class (0 unvoiced)."""
    cents = [
        1200.0 * math.log2(min(max(f, 55.0), 550.0) / 55.0) if v > 0 else -math.inf
        for f, v in zip(f0_hz, voicing)
    ]
    classes = [
        0 if c == -math.inf else 1 + int(c >= 1000) + int(c >= 2000) for c in cents
    ]
    return cents, classes


def _ptdb_hf(f0_hz: list[list[float]], voicing: list[list[float]]):
    audio_len = max(len(f) for f in f0_hz) * 160
    stored = [_stored_pitch_columns(f, v) for f, v in zip(f0_hz, voicing)]
    return make_hf_dataset(
        {
            "f0_hz": f0_hz,
            "voicing": voicing,
            "cents": [c for c, _ in stored],
            "cents_class": [k for _, k in stored],
        },
        num_audio_samples=audio_len,
    )


def _default_ptdb_hf(size: int = 10):
    num_frames = 100
    voiced = [1.0 if 20 <= f <= 80 else 0.0 for f in range(num_frames)]
    f0 = [100.0 + (f % 50) * 5.0 if v else 0.0 for f, v in enumerate(voiced)]
    return _ptdb_hf([f0] * size, [voiced] * size)


def _load(hf, split: str = "train"):
    with patch("audio_benchmark.datasets.ptdb.load_dataset") as load:
        load.return_value = hf
        return PTDBTUGDataset(split=split)


class TestPTDBTUGDataset:
    """Tests for PTDBTUGDataset."""

    def test_invalid_split_raises(self) -> None:
        with pytest.raises(ValueError, match="split must be 'train' or 'test'"):
            PTDBTUGDataset(split="val")  # type: ignore[arg-type]

    def test_loads_split_from_hub_repo(self) -> None:
        with patch("audio_benchmark.datasets.ptdb.load_dataset") as load:
            load.return_value = _default_ptdb_hf()
            PTDBTUGDataset(split="test", data_dir="/custom/hf_data")
        load.assert_called_once_with(
            "Andemand11/PTDB-TUG", split="test", cache_dir="/custom/hf_data"
        )

    def test_output_schema(self) -> None:
        train_ds = _load(_default_ptdb_hf())

        item = train_ds[0]
        assert item["waveform"].ndim == 2 and item["waveform"].shape[0] == 1
        assert item["sample_rate"] == 16000

        meta = item["metadata"]
        assert set(meta) == {"f0_values", "voice_activity", "cents", "cents_class"}
        for target in meta.values():
            assert isinstance(target, torch.Tensor)
            assert target.ndim == 1
            assert len(target) > 0

        classes = meta["cents_class"]
        assert classes.dtype == torch.long
        assert (classes >= 0).all()
        assert (classes <= 12).all()

        unvoiced_mask = meta["voice_activity"] == 0.0
        assert (classes[unvoiced_mask] == 0).all()
        assert torch.isneginf(meta["cents"][unvoiced_mask]).all()

    def test_stored_pitch_columns_pass_through_trimmed(self) -> None:
        f0 = [0.0] * 40 + [100.0, 200.0, 300.0] + [0.0] * 40
        voicing = [0.0] * 40 + [1.0] * 3 + [0.0] * 40
        ds = _load(_ptdb_hf([f0], [voicing]))
        cents, classes = _stored_pitch_columns(f0, voicing)

        meta = ds[0]["metadata"]
        # Voiced frames 40..42 plus 10 padding frames on each side: frames 30..52.
        assert torch.equal(meta["cents"], torch.tensor(cents[30:53]))
        assert meta["cents_class"].tolist() == classes[30:53]
        assert ds[0]["waveform"].shape[-1] == 23 * 160

    def test_metadata_matches_items_without_decoding_audio(self) -> None:
        train_ds = _load(_default_ptdb_hf(size=3))
        with patch.object(Audio, "decode_example") as decode:
            metadata = train_ds.metadata
        decode.assert_not_called()

        for idx, meta in enumerate(metadata):
            expected = train_ds[idx]["metadata"]
            assert meta.keys() == expected.keys()
            for key in meta:
                assert torch.equal(meta[key], expected[key])

    def test_all_unvoiced_silent_clip(self) -> None:
        ds = _load(_ptdb_hf([[0.0] * 50] * 5, [[0.0] * 50] * 5))
        meta = ds[0]["metadata"]

        assert (meta["voice_activity"] == 0.0).all()
        assert (meta["cents_class"] == 0).all()
        assert torch.isneginf(meta["cents"]).all()

    def test_single_voiced_frame(self) -> None:
        f0 = [0.0] * 50
        f0[25] = 220.0
        voicing = [0.0] * 50
        voicing[25] = 1.0
        ds = _load(_ptdb_hf([f0] * 5, [voicing] * 5))

        assert (ds[0]["metadata"]["cents_class"] > 0).sum() == 1
