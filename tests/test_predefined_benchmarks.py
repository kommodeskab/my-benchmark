"""Configuration and subsetting tests for the predefined benchmarks (datasets are mocked)."""

from collections import Counter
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
    GenerativeWaveformTask,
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
    TransformerWaveformProbe,
    VCTKGenderClassificationBenchmark,
    VCTKReconstructionBenchmark,
)
from audio_benchmark.dataset import get_metadata


class MockDataset(Dataset):
    """8 kHz clips of varying length whose metadata holds every key any benchmark reads."""

    def __init__(self, size: int):
        self.size = size

    @property
    def metadata(self) -> list[dict[str, Any]]:
        return [
            {
                "label": i % 3,
                "gender": ["F", "M"][i % 2],
                "cents_class": torch.tensor([(i + f) % 4 for f in range(20)]),
                "voice_activity": torch.tensor([float((i + f) % 2) for f in range(20)]),
            }
            for i in range(self.size)
        ]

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
                "characters": list("she had"),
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
    key: str | None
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
        VCTKReconstructionBenchmark,
        "vctk.VCTKDataset",
        GenerativeWaveformTask,
        "probe",
        TransformerWaveformProbe,
        "target_key",
        "target_waveform",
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
        128000,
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
        "characters",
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
FULL_SPLIT_BENCHMARKS = (
    TIMITPhonemeSequenceModelingBenchmark,
    TIMITTextSequenceModelingBenchmark,
)
LIMITABLE_SPECS = [s for s in SPECS if s.benchmark not in FULL_SPLIT_BENCHMARKS]
LIMITABLE_IDS = [s.benchmark.__name__ for s in LIMITABLE_SPECS]


def build(spec: Spec, train_size=10, test_size=6, **benchmark_args):
    with patch(f"audio_benchmark.benchmarks.{spec.dataset_patch}") as dataset_cls:
        dataset_cls.side_effect = [MockDataset(train_size), MockDataset(test_size)]
        return spec.benchmark(**benchmark_args)


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_benchmark_configuration(spec):
    benchmark = build(spec)

    for split in (benchmark.train_dataset, benchmark.test_dataset):
        base_split = split if isinstance(split, BaseDataset) else split.dataset
        assert isinstance(base_split, BaseDataset)
        assert base_split.sample_rate == 16000
        assert base_split.length == spec.length
        assert base_split.normalize is True
    if spec.length is not None:
        assert benchmark.train_dataset[0]["waveform"].shape == (1, spec.length)

    assert type(benchmark.task) is spec.task
    assert type(getattr(benchmark.task, spec.head_attr)) is spec.head
    assert getattr(benchmark.task, spec.key_attr) == spec.key
    assert getattr(benchmark.task, "ignore_label", None) == spec.ignore_label


@pytest.mark.parametrize("spec", LIMITABLE_SPECS, ids=LIMITABLE_IDS)
def test_benchmark_size_limits_are_independent_and_deterministic(spec):
    first = build(spec, limit_train_size=4, limit_test_size=3, seed=7)
    second = build(spec, limit_train_size=4, limit_test_size=3, seed=7)
    train_only = build(spec, limit_train_size=4)

    assert (len(first.train_dataset), len(first.test_dataset)) == (4, 3)
    first_train = (
        first.train_dataset
        if isinstance(first.train_dataset, BaseDataset)
        else first.train_dataset.dataset
    )
    second_train = (
        second.train_dataset
        if isinstance(second.train_dataset, BaseDataset)
        else second.train_dataset.dataset
    )
    first_test = (
        first.test_dataset
        if isinstance(first.test_dataset, BaseDataset)
        else first.test_dataset.dataset
    )
    second_test = (
        second.test_dataset
        if isinstance(second.test_dataset, BaseDataset)
        else second.test_dataset.dataset
    )
    assert first_train.dataset.indices == second_train.dataset.indices
    assert first_test.dataset.indices == second_test.dataset.indices
    assert (len(train_only.train_dataset), len(train_only.test_dataset)) == (4, 6)


@pytest.mark.parametrize("spec", LIMITABLE_SPECS, ids=LIMITABLE_IDS)
def test_benchmark_rejects_invalid_subset_args_before_loading_data(spec):
    with pytest.raises(ValueError, match="limit_train_size must be a positive integer"):
        spec.benchmark(limit_train_size=0)
    with pytest.raises(ValueError, match="limit_test_size must be a positive integer"):
        spec.benchmark(limit_test_size=0)
    with pytest.raises(TypeError, match="seed must be an integer"):
        spec.benchmark(seed="42")


@pytest.mark.parametrize("benchmark", FULL_SPLIT_BENCHMARKS)
def test_sequence_benchmarks_always_use_full_splits(benchmark):
    spec = next(s for s in SPECS if s.benchmark is benchmark)
    with pytest.raises(TypeError, match="limit_train_size"):
        spec.benchmark(limit_train_size=4)

    full = build(spec, train_size=10, test_size=6)
    assert (len(full.train_dataset), len(full.test_dataset)) == (10, 6)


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


@pytest.mark.parametrize(
    "spec",
    [s for s in SPECS if s.key in ("label", "gender")],
    ids=lambda s: s.benchmark.__name__,
)
def test_classification_benchmarks_subset_is_stratified(spec):
    benchmark = build(spec, train_size=30, test_size=30, limit_train_size=9, seed=1)

    labels = [m[spec.key] for m in get_metadata(benchmark.train_dataset)]
    counts = Counter(labels)
    assert len(labels) == 9
    assert max(counts.values()) - min(counts.values()) <= 1


def test_ptdb_frame_labels():
    from audio_benchmark.benchmarks.ptdb import (
        _pitch_class_labels,
        _voice_activity_labels,
    )

    metadata = [
        {
            "cents_class": torch.tensor([0, 3, 3, 12, 0]),
            "voice_activity": torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]),
        },
        {
            "cents_class": torch.tensor([1, 1, 1]),
            "voice_activity": torch.tensor([1.0, 1.0, 1.0]),
        },
    ]

    assert _pitch_class_labels(metadata) == [[3, 3, 12], [1, 1, 1]]
    assert _voice_activity_labels(metadata) == [[0, 1, 1, 1, 0], [1, 1, 1]]


def test_text_benchmark_uses_space_as_word_delimiter():
    spec = next(s for s in SPECS if s.benchmark is TIMITTextSequenceModelingBenchmark)
    benchmark = build(spec)
    assert benchmark.task.word_delimiter == " "


def test_speech_commands_uses_official_train_and_test_splits():
    with patch(
        "audio_benchmark.benchmarks.speech_commands.SpeechCommandsDataset"
    ) as dataset_cls:
        dataset_cls.side_effect = [MockDataset(10), MockDataset(6)]
        SpeechCommandsClassificationBenchmark()
    assert [c.kwargs["split"] for c in dataset_cls.call_args_list] == ["train", "test"]


@pytest.mark.parametrize("benchmark_cls", FULL_SPLIT_BENCHMARKS)
def test_sequence_benchmarks_reject_invalid_seed_before_loading_data(benchmark_cls):
    with (
        patch("audio_benchmark.benchmarks.timit.TIMITDataset") as dataset_cls,
        pytest.raises(TypeError, match="seed must be an integer"),
    ):
        benchmark_cls(seed="x")  # type: ignore[arg-type]
    dataset_cls.assert_not_called()


def test_vctk_reconstruction_rejects_invalid_epochs_before_loading_data():
    for bad_epochs in (0, -3, True):
        with (
            patch("audio_benchmark.benchmarks.vctk.VCTKDataset") as dataset_cls,
            pytest.raises(ValueError, match="epochs must be a positive integer"),
        ):
            VCTKReconstructionBenchmark(epochs=bad_epochs)
        dataset_cls.assert_not_called()


def test_vctk_reconstruction_uses_full_splits_and_default_probe_config():
    spec = next(s for s in SPECS if s.benchmark is VCTKReconstructionBenchmark)
    benchmark = build(spec, train_size=80, test_size=70)

    assert len(benchmark.train_dataset) == 80
    assert len(benchmark.test_dataset) == 70

    probe = benchmark.task.probe
    assert isinstance(probe, TransformerWaveformProbe)
    assert probe.d_model == 256
    assert probe.nhead == 4
    assert probe.num_layers == 4
    assert probe.dim_feedforward == 1024
    assert probe.dropout == 0.1
    assert probe.stride == 320
    assert probe.kernel_size == 640
    assert probe.epochs == 50
    assert probe.batch_size == 32
    assert probe.lr == 3e-4

    sample = benchmark.train_dataset[0]
    assert torch.equal(sample["metadata"]["target_waveform"], sample["waveform"])

    small_benchmark = build(spec, train_size=4, test_size=2)
    info = small_benchmark.task.examine_data(
        small_benchmark.train_dataset, small_benchmark.test_dataset
    )
    assert info["target_key"] == "target_waveform"
    assert info["min_waveform_length"] == 48000
    assert info["max_waveform_length"] == 48000
