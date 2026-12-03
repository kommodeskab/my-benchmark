"""Configuration and subsetting tests for the predefined benchmarks (datasets are mocked)."""

from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import Dataset

from audio_benchmark import (
    BaseDataset,
    CREMADClassificationBenchmark,
    DummyAudioModel,
    FrameClassificationTask,
    GlobalClassificationTask,
    GlobalRegressionTask,
    PTDBPitchClassificationBenchmark,
    PTDBVoiceActivityClassificationBenchmark,
    RidgeBenchmarkClassifier,
    SequenceModelingTask,
    SpeechCommandsClassificationBenchmark,
    TIMITPhonemeSequenceModelingBenchmark,
    TIMITSpeechDurationRegressionBenchmark,
    TIMITTextSequenceModelingBenchmark,
    TransformerBenchmarkRegressor,
    TransformerDecoderProbe,
    VCTKGenderClassificationBenchmark,
)


class MockDataset(Dataset):
    """8 kHz clips of varying length whose metadata holds every key any benchmark reads."""

    def __init__(self, size: int):
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, Any]:
        num_frames = 20 + 5 * (idx % 3)
        return {
            "waveform": torch.randn(1, num_frames * 80),
            "sample_rate": 8000,
            "metadata": {
                "label": idx % 3,
                "gender": ["F", "M"][idx % 2],
                "speech_duration": 0.5 + 0.1 * idx,
                "phonemes": ["sh", "iy", "hh"][: 1 + idx % 3],
                "text": ["she", "had"],
                "cents_class": [(idx + f) % 4 for f in range(num_frames)],
                "voice_activity": [(idx + f) % 2 for f in range(num_frames)],
            },
        }


@dataclass
class Spec:
    benchmark: type
    dataset_patch: str
    task: type
    head_attr: str
    head: type
    key_attr: str
    key: str
    length: int | None
    ignore_label: int | None = None


SPECS = [
    Spec(
        SpeechCommandsClassificationBenchmark,
        "speech_commands.SpeechCommandsDataset",
        GlobalClassificationTask,
        "classifier",
        RidgeBenchmarkClassifier,
        "label_key",
        "label",
        16000,
    ),
    Spec(
        CREMADClassificationBenchmark,
        "cremad.CREMADDataset",
        GlobalClassificationTask,
        "classifier",
        RidgeBenchmarkClassifier,
        "label_key",
        "label",
        48000,
    ),
    Spec(
        VCTKGenderClassificationBenchmark,
        "vctk.VCTKDataset",
        GlobalClassificationTask,
        "classifier",
        RidgeBenchmarkClassifier,
        "label_key",
        "gender",
        48000,
    ),
    Spec(
        TIMITSpeechDurationRegressionBenchmark,
        "timit.TIMITDataset",
        GlobalRegressionTask,
        "regressor",
        TransformerBenchmarkRegressor,
        "target_key",
        "speech_duration",
        48000,
    ),
    Spec(
        TIMITPhonemeSequenceModelingBenchmark,
        "timit.TIMITDataset",
        SequenceModelingTask,
        "probe",
        TransformerDecoderProbe,
        "target_key",
        "phonemes",
        None,
    ),
    Spec(
        TIMITTextSequenceModelingBenchmark,
        "timit.TIMITDataset",
        SequenceModelingTask,
        "probe",
        TransformerDecoderProbe,
        "target_key",
        "text",
        None,
    ),
    Spec(
        PTDBPitchClassificationBenchmark,
        "ptdb.PTDBTUGDataset",
        FrameClassificationTask,
        "classifier",
        RidgeBenchmarkClassifier,
        "label_key",
        "cents_class",
        None,
        ignore_label=0,
    ),
    Spec(
        PTDBVoiceActivityClassificationBenchmark,
        "ptdb.PTDBTUGDataset",
        FrameClassificationTask,
        "classifier",
        RidgeBenchmarkClassifier,
        "label_key",
        "voice_activity",
        None,
    ),
]
IDS = [spec.benchmark.__name__ for spec in SPECS]
CHEAP_SPECS = [spec for spec in SPECS if spec.head is RidgeBenchmarkClassifier]


def build(spec: Spec, train_size=10, test_size=6, **benchmark_args):
    with patch(f"audio_benchmark.benchmarks.{spec.dataset_patch}") as dataset_cls:
        dataset_cls.side_effect = [MockDataset(train_size), MockDataset(test_size)]
        return spec.benchmark(**benchmark_args)


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_benchmark_configuration(spec):
    benchmark = build(spec)

    for split in (benchmark.train_dataset, benchmark.test_dataset):
        assert isinstance(split, BaseDataset)
        assert split.sample_rate == 16000
        assert split.length == spec.length
        assert split.normalize is True
    if spec.length is not None:
        assert benchmark.train_dataset[0]["waveform"].shape == (1, spec.length)

    assert type(benchmark.task) is spec.task
    assert type(getattr(benchmark.task, spec.head_attr)) is spec.head
    assert getattr(benchmark.task, spec.key_attr) == spec.key
    assert getattr(benchmark.task, "ignore_label", None) == spec.ignore_label


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_benchmark_max_size_subsets_deterministically(spec):
    first = build(spec, max_size=4, seed=7)
    second = build(spec, max_size=4, seed=7)

    assert len(first.train_dataset) == len(first.test_dataset) == 4
    assert first.train_dataset.dataset.indices == second.train_dataset.dataset.indices


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_benchmark_rejects_invalid_subset_args_before_loading_data(spec):
    with pytest.raises(ValueError, match="max_size must be a positive integer"):
        spec.benchmark(max_size=0)
    with pytest.raises(TypeError, match="seed must be an integer"):
        spec.benchmark(seed="42")


@pytest.mark.parametrize(
    "spec", CHEAP_SPECS, ids=[s.benchmark.__name__ for s in CHEAP_SPECS]
)
def test_benchmark_runs_end_to_end(spec):
    benchmark = build(spec, train_size=12, test_size=6)
    results = benchmark.run(
        model=DummyAudioModel(representation_dim=16),
        model_name="dummy",
        batch_size=4,
        device="cpu",
        show_progress=False,
    )
    assert [r.representation_index for r in results] == [0, 1]
    assert all(0.0 <= r.value <= 1.0 for r in results)
