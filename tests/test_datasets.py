"""Tests for the CREMA-D, VCTK, Speech Commands and TIMIT dataset wrappers (Hugging Face loading is patched)."""

from unittest.mock import patch

import pytest
from datasets import Audio
from helpers import make_hf_dataset

from audio_benchmark.dataset import BaseDataset, get_metadata, parse_dataset_item
from audio_benchmark.datasets import (
    CREMADDataset,
    SpeechCommandsDataset,
    TIMITDataset,
    VCTKDataset,
)

CLASSIFICATION_CASES = [
    (CREMADDataset, "cremad", "Andemand11/CREMA-D", "label", ["anger", "sad"], "test"),
    (VCTKDataset, "vctk", "Andemand11/VCTK", "gender", ["F", "M"], "test"),
    (
        SpeechCommandsDataset,
        "speechcommands",
        "Andemand11/SpeechCommands",
        "label",
        None,
        "test",
    ),
]
IDS = [case[0].__name__ for case in CLASSIFICATION_CASES]


def _build(case, split: str = "train", data_dir=None):
    cls, module, _, key, names, _ = case
    values = names * 2 if names else ["bed", "cat", "bed", "cat"]
    hf = make_hf_dataset({}, {key: values})
    with patch(f"audio_benchmark.datasets.{module}.load_dataset") as load:
        load.return_value = hf
        dataset = cls(split=split, data_dir=data_dir)
    return dataset, load, values


@pytest.mark.parametrize("case", CLASSIFICATION_CASES, ids=IDS)
def test_loads_split_from_hub_repo(case):
    _, load, _ = _build(case, split=case[5], data_dir="/cache")
    load.assert_called_once_with(case[2], split=case[5], cache_dir="/cache")


@pytest.mark.parametrize("case", CLASSIFICATION_CASES, ids=IDS)
def test_invalid_split_raises(case):
    with pytest.raises(ValueError, match="split must be"):
        case[0](split="unknown")


@pytest.mark.parametrize("case", CLASSIFICATION_CASES, ids=IDS)
def test_item_schema_and_metadata_match(case):
    dataset, _, values = _build(case)
    key = case[3]

    assert len(dataset) == 4
    for idx in range(4):
        parsed = parse_dataset_item(dataset[idx])
        assert parsed["sample_rate"] == 16000
        assert parsed["waveform"].shape == (1, 160)
        assert parsed["metadata"] == dataset.metadata[idx]
    if case[4] is not None:
        assert [m[key] for m in dataset.metadata] == values
    assert get_metadata(dataset) is dataset.metadata


@pytest.mark.parametrize("case", CLASSIFICATION_CASES, ids=IDS)
def test_metadata_does_not_decode_audio(case):
    dataset, _, _ = _build(case)
    with patch.object(Audio, "decode_example") as decode:
        _ = dataset.metadata
    decode.assert_not_called()


@pytest.mark.parametrize("case", CLASSIFICATION_CASES, ids=IDS)
def test_base_dataset_wrapping_exposes_metadata_without_audio(case):
    dataset, _, _ = _build(case)
    wrapped = BaseDataset(dataset=dataset, sample_rate=16000, length=300)

    assert wrapped[0]["waveform"].shape == (1, 300)
    assert get_metadata(wrapped) == dataset.metadata


def test_speech_commands_label_is_class_index():
    hf = make_hf_dataset({}, {"label": ["a", "b", "a"]})
    with patch("audio_benchmark.datasets.speechcommands.load_dataset") as load:
        load.return_value = hf
        dataset = SpeechCommandsDataset(split="train")
    assert dataset.metadata == [{"label": 0}, {"label": 1}, {"label": 0}]


def _timit_hf(size: int = 3):
    words = {
        "text": ["she", "had", "your"],
        "start": [1600, 4800, 8000],
        "end": [4800, 8000, 16000],
    }
    return make_hf_dataset(
        {
            "dialect_region": ["DR1"] * size,
            "speaker_id": [f"SPK{i:02d}" for i in range(size)],
            "words": [words] * size,
            "phonemes": [{"text": ["sh", "iy", "hh"], "start": [0] * 3, "end": [1] * 3}]
            * size,
        }
    )


class TestTIMITDataset:
    def test_invalid_split_raises(self):
        with pytest.raises(ValueError, match="split must be 'train' or 'test'"):
            TIMITDataset(split="val")

    def test_metadata_matches_items_without_decoding_audio(self):
        with patch("audio_benchmark.datasets.timit.load_dataset") as load:
            load.return_value = _timit_hf()
            timit = TIMITDataset(split="train", data_dir="/data/timit")
        load.assert_called_once_with(
            "Andemand11/TIMIT", split="train", cache_dir="/data/timit"
        )

        with patch.object(Audio, "decode_example") as decode:
            metadata = timit.metadata
        decode.assert_not_called()

        assert metadata == [timit[i]["metadata"] for i in range(3)]
        assert metadata[0]["speech_start"] == 1600 / 16000
        assert metadata[0]["speech_end"] == 1.0
        assert metadata[0]["speech_duration"] == (16000 - 1600) / 16000
        assert metadata[1]["speaker_id"] == "SPK01"
