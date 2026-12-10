"""Tests for GenerativeWaveformTask, TransformerWaveformProbe, and waveform metrics."""

from typing import Any

import pytest
import torch
from torch.utils.data import Dataset

from audio_benchmark import (
    AudioBenchmark,
    BaseWaveformProbe,
    DummyAudioDataset,
    DummyAudioModel,
    GenerativeWaveformTask,
    TransformerWaveformProbe,
    compute_si_snr,
    compute_snr,
)
from audio_benchmark.exceptions import InvalidDatasetError
from audio_benchmark.tasks.base import normalize_metric
from audio_benchmark.tasks.waveform_utils import (
    compute_waveform_metrics,
    validate_waveform_tensor,
)


class _PairedWaveformDataset(Dataset):
    """Dataset returning distinct input and clean target waveforms."""

    def __init__(
        self,
        num_samples: int = 4,
        lengths: tuple[int, ...] | None = None,
        clean_value_offset: float = 0.0,
    ) -> None:
        self.num_samples = num_samples
        self.lengths = lengths or tuple(320 + 80 * i for i in range(num_samples))
        self.clean_value_offset = clean_value_offset

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        length = self.lengths[idx]
        t = torch.linspace(0.0, 1.0, length)
        clean = torch.sin(
            2.0 * torch.pi * (2 + idx) * t + self.clean_value_offset
        ).unsqueeze(0)
        noisy = clean + 0.5 * torch.cos(2.0 * torch.pi * 11.0 * t).unsqueeze(0)
        return {
            "waveform": noisy,
            "sample_rate": 16000,
            "metadata": {"clean_waveform": clean},
        }


class _DeterministicProbe(BaseWaveformProbe):
    """Fixed waveform probe returning pre-configured predictions and recording inputs."""

    def __init__(self, predictions: list[torch.Tensor]) -> None:
        self.predictions = predictions
        self.fit_X: list[torch.Tensor] = []
        self.fit_targets: list[torch.Tensor] = []
        self.predict_X: list[torch.Tensor] = []
        self.predict_lengths: list[int] = []

    def fit(
        self, X: list[torch.Tensor], targets: list[torch.Tensor]
    ) -> "_DeterministicProbe":
        self.fit_X = X
        self.fit_targets = targets
        return self

    def predict(
        self, X: list[torch.Tensor], target_lengths: list[int]
    ) -> list[torch.Tensor]:
        self.predict_X = X
        self.predict_lengths = target_lengths
        return [
            pred[:, :t_len].clone()
            for pred, t_len in zip(self.predictions, target_lengths, strict=True)
        ]


def test_snr_and_si_snr_mathematical_invariants():
    target = torch.sin(torch.linspace(0.0, 4.0 * torch.pi, 200)).unsqueeze(0)
    assert float(compute_snr(target, target).item()) > 70.0
    assert float(compute_si_snr(target, target).item()) > 70.0

    silence = torch.zeros_like(target)
    assert float(compute_snr(target, silence).item()) == pytest.approx(0.0, abs=1e-5)
    assert float(compute_si_snr(target, silence).item()) == pytest.approx(0.0, abs=1e-5)

    # Orthogonal signal and noise where noise power = signal power / 10 -> 10.0 dB SNR.
    t_vec = torch.arange(1000, dtype=torch.float32) * (2.0 * torch.pi / 1000.0)
    sig = torch.sin(t_vec).unsqueeze(0)
    noise = torch.cos(t_vec).unsqueeze(0) / (10.0**0.5)
    estimate = sig + noise
    assert float(compute_snr(sig, estimate).item()) == pytest.approx(10.0, abs=1e-4)

    # Scale invariance: scaling estimate changes SNR but preserves SI-SNR.
    si_snr_orig = float(compute_si_snr(sig, estimate).item())
    si_snr_scaled = float(compute_si_snr(sig, 5.0 * estimate).item())
    snr_orig = float(compute_snr(sig, estimate).item())
    snr_scaled = float(compute_snr(sig, 5.0 * estimate).item())
    assert si_snr_scaled == pytest.approx(si_snr_orig, abs=1e-5)
    assert snr_scaled != pytest.approx(snr_orig, abs=1e-2)


@pytest.mark.parametrize("metric_fn", [compute_snr, compute_si_snr])
def test_snr_metrics_validation_errors(metric_fn):
    valid = torch.randn(1, 32)
    with pytest.raises(TypeError, match="torch.Tensor"):
        metric_fn([1.0, 2.0], valid)
    with pytest.raises(TypeError, match="torch.Tensor"):
        metric_fn(valid, [1.0, 2.0])
    with pytest.raises(ValueError, match="same shape"):
        metric_fn(valid, torch.randn(1, 16))
    with pytest.raises(ValueError, match="non-empty"):
        metric_fn(torch.empty(1, 0), torch.empty(1, 0))
    with pytest.raises(ValueError, match="non-empty"):
        metric_fn(torch.tensor(1.0), torch.tensor(1.0))
    for bad_eps in (0.0, -1e-6, float("inf"), True):
        with pytest.raises(ValueError, match="eps"):
            metric_fn(valid, valid, eps=bad_eps)


def test_transformer_waveform_probe_parameter_validation():
    with pytest.raises(ValueError, match="divisible by nhead"):
        TransformerWaveformProbe(d_model=10, nhead=4)
    with pytest.raises(ValueError, match="kernel_size"):
        TransformerWaveformProbe(stride=160, kernel_size=80)
    with pytest.raises(ValueError, match="even"):
        TransformerWaveformProbe(stride=160, kernel_size=161)
    with pytest.raises(ValueError, match="epochs must be a positive integer"):
        TransformerWaveformProbe(epochs=0)
    with pytest.raises(ValueError, match="stride must be a positive integer"):
        TransformerWaveformProbe(stride=0, kernel_size=320)
    with pytest.raises(TypeError, match="epochs must be an integer"):
        TransformerWaveformProbe(epochs=True)
    with pytest.raises(TypeError, match="seed must be an integer"):
        TransformerWaveformProbe(seed=False)
    with pytest.raises(TypeError, match="seed must be an integer"):
        TransformerWaveformProbe(seed=1.5)  # type: ignore[arg-type]


def test_transformer_waveform_probe_length_matching_and_edge_cases():
    stride = 160
    probe = TransformerWaveformProbe(
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        stride=stride,
        kernel_size=320,
        epochs=1,
        batch_size=3,
        seed=7,
        device="cpu",
        show_progress=False,
    )

    # Target lengths: divisible, non-divisible, and T=1 edge case;
    # representation lengths shorter than, equal to, and longer than ceil(T / stride).
    target_lengths = [160, 320, 405, 777, 1]
    rep_lengths = [1, 2, 1, 10, 1]
    train_reps = [torch.randn(t_rep, 8) for t_rep in rep_lengths]
    train_targets = [torch.randn(1, t_len) for t_len in target_lengths]

    probe.fit(train_reps, train_targets)

    test_target_lengths = [1, 160, 405, 777]
    test_reps = [
        torch.randn(1, 8),  # T'=1, L_in=1
        torch.randn(5, 8),  # > L_in=1
        torch.randn(3, 8),  # == ceil(405/160)=3
        torch.randn(2, 8),  # < ceil(777/160)=5
    ]
    preds = probe.predict(test_reps, test_target_lengths)

    assert len(preds) == len(test_target_lengths)
    for pred, expected_len in zip(preds, test_target_lengths, strict=True):
        assert pred.shape == (1, expected_len)
        assert pred.dtype == torch.float32


def _fit_waveform_probe(seed: int) -> TransformerWaveformProbe:
    reps = [
        torch.randn(4, 8, generator=torch.Generator().manual_seed(i)) for i in range(4)
    ]
    targets = [
        torch.randn(1, 320, generator=torch.Generator().manual_seed(10 + i))
        for i in range(4)
    ]
    probe = TransformerWaveformProbe(
        d_model=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        stride=160,
        kernel_size=320,
        epochs=2,
        batch_size=2,
        seed=seed,
        device="cpu",
        show_progress=False,
    )
    return probe.fit(reps, targets)


def test_transformer_waveform_probe_reproducibility_with_seed():
    first = _fit_waveform_probe(123)
    same_seed = _fit_waveform_probe(123)
    other_seed = _fit_waveform_probe(456)

    params = lambda p: list(p.model.parameters())  # type: ignore[union-attr]
    assert all(torch.equal(a, b) for a, b in zip(params(first), params(same_seed)))
    assert not all(torch.equal(a, b) for a, b in zip(params(first), params(other_seed)))

    test_reps = [torch.randn(3, 8, generator=torch.Generator().manual_seed(99))]
    assert torch.equal(
        first.predict(test_reps, [300])[0],
        same_seed.predict(test_reps, [300])[0],
    )


def test_transformer_waveform_probe_learns_synthetic_reconstruction():
    stride = 16
    num_frames = 10
    num_samples = stride * num_frames
    reps: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []

    for i in range(12):
        freq = 1.0 + (i % 3)
        phase = 0.2 * i
        t = torch.arange(num_samples, dtype=torch.float32) / num_samples
        wave = torch.sin(2.0 * torch.pi * freq * t + phase)
        targets.append(wave.unsqueeze(0))
        reps.append(wave.view(num_frames, stride))

    probe = TransformerWaveformProbe(
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        stride=stride,
        kernel_size=32,
        epochs=20,
        batch_size=4,
        lr=1e-2,
        seed=0,
        device="cpu",
        show_progress=False,
    )
    probe.fit(reps[:8], targets[:8])
    preds = probe.predict(reps[8:], [num_samples] * 4)
    snr, _ = compute_waveform_metrics(targets[8:], preds)
    assert snr > 3.0


def test_generative_waveform_task_end_to_end_self_reconstruction():
    task = GenerativeWaveformTask(
        probe=TransformerWaveformProbe(
            d_model=16,
            nhead=2,
            num_layers=1,
            dim_feedforward=32,
            stride=160,
            kernel_size=320,
            epochs=2,
            batch_size=4,
            device="cpu",
            show_progress=False,
        )
    )
    assert task.target_key == "target_waveform"

    for bad_key in ("", None):
        with pytest.raises(ValueError, match="target_key must be a non-empty string"):
            GenerativeWaveformTask(probe=task.probe, target_key=bad_key)  # type: ignore[arg-type]

    benchmark = AudioBenchmark(
        train_dataset=DummyAudioDataset(num_samples=6, audio_length=480, num_classes=2),
        test_dataset=DummyAudioDataset(
            num_samples=4, audio_length=480, num_classes=2, seed=1
        ),
        task=task,
    )
    results = benchmark.run(
        model=DummyAudioModel(representation_dim=16),
        model_name="dummy",
        batch_size=2,
        device="cpu",
        show_progress=False,
        dtype="float16",
    )

    assert len(results) == 2
    for res in results:
        assert res.value == res.metrics["snr"]
        assert "si_snr" in res.metrics
        assert res.metrics["baseline_value"] == pytest.approx(0.0, abs=1e-5)
        assert res.normalized_value == pytest.approx(
            normalize_metric(res.value, res.metrics["baseline_value"], 30.0)
        )


def test_generative_waveform_task_paired_generation_validation_and_scoring():
    probe = _DeterministicProbe([])
    task = GenerativeWaveformTask(probe=probe, target_key="clean_waveform")

    class _BadPairedDataset(Dataset):
        def __init__(self, metadata: dict[str, Any]) -> None:
            self._meta = metadata

        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return {
                "waveform": torch.randn(1, 160),
                "sample_rate": 16000,
                "metadata": self._meta,
            }

    for bad_meta in (
        {"other": torch.randn(1, 160)},
        {"clean_waveform": torch.randn(100)},
        {"clean_waveform": torch.randn(2, 100)},
        {"clean_waveform": [0.1] * 100},
        {"clean_waveform": torch.randint(0, 10, (1, 100))},
    ):
        with pytest.raises(InvalidDatasetError):
            task.validate_dataset(_BadPairedDataset(bad_meta))

    train_ds = _PairedWaveformDataset(num_samples=2)
    test_ds = _PairedWaveformDataset(num_samples=2, clean_value_offset=0.3)
    train_meta = [train_ds[i]["metadata"] for i in range(len(train_ds))]
    test_meta_clean = [test_ds[i]["metadata"] for i in range(len(test_ds))]
    test_cleans = [m["clean_waveform"] for m in test_meta_clean]
    test_inputs = [test_ds[i]["waveform"] for i in range(len(test_ds))]

    train_reps = torch.randn(2, 6, 8)
    test_reps = torch.randn(2, 6, 8)

    clean_task = GenerativeWaveformTask(
        probe=_DeterministicProbe(test_cleans),
        target_key="clean_waveform",
    )
    clean_res = clean_task.evaluate(train_reps, train_meta, test_reps, test_meta_clean)

    input_task = GenerativeWaveformTask(
        probe=_DeterministicProbe(test_inputs),
        target_key="clean_waveform",
    )
    input_res = input_task.evaluate(train_reps, train_meta, test_reps, test_meta_clean)

    assert clean_res["snr"] > 70.0
    assert clean_res["snr"] > input_res["snr"]


def test_generative_waveform_task_rep_length_slicing_and_exact_metrics():
    train_targets = [
        torch.sin(torch.linspace(0.0, 2.0 * torch.pi, 160)).unsqueeze(0)
        for _ in range(2)
    ]
    test_targets = [
        torch.sin(torch.linspace(0.0, 2.0 * torch.pi, 160)).unsqueeze(0),
        torch.cos(torch.linspace(0.0, 2.0 * torch.pi, 240)).unsqueeze(0),
    ]
    preds = [
        test_targets[0]
        + 0.1 * torch.cos(torch.linspace(0.0, 2.0 * torch.pi, 160)).unsqueeze(0),
        test_targets[1] * 0.8,
    ]
    probe = _DeterministicProbe(preds)
    task = GenerativeWaveformTask(probe=probe)

    train_reps = torch.randn(2, 12, 8)
    train_meta = [
        {"target_waveform": train_targets[0], "rep_length": 5},
        {"target_waveform": train_targets[1], "rep_length": 9},
    ]
    test_reps = torch.randn(2, 12, 8)
    test_meta = [
        {"target_waveform": test_targets[0], "rep_length": 4},
        {"target_waveform": test_targets[1], "rep_length": 11},
    ]

    res = task.evaluate(train_reps, train_meta, test_reps, test_meta)

    assert [x.shape for x in probe.fit_X] == [(5, 8), (9, 8)]
    assert [x.shape for x in probe.predict_X] == [(4, 8), (11, 8)]
    assert probe.predict_lengths == [160, 240]

    expected_snr, expected_si_snr = compute_waveform_metrics(test_targets, preds)
    expected_base_snr, expected_base_si_snr = compute_waveform_metrics(
        test_targets, [torch.zeros_like(t) for t in test_targets]
    )
    assert res["snr"] == pytest.approx(expected_snr)
    assert res["si_snr"] == pytest.approx(expected_si_snr)
    assert res["baseline_value"] == pytest.approx(expected_base_snr)
    assert res["baseline_si_snr"] == pytest.approx(expected_base_si_snr)
    assert res["normalized_value"] == pytest.approx(
        normalize_metric(expected_snr, expected_base_snr, 30.0)
    )


def test_generative_waveform_examine_data_default_and_custom_key():
    default_task = GenerativeWaveformTask(
        probe=TransformerWaveformProbe(
            d_model=8, nhead=2, num_layers=1, dim_feedforward=16, epochs=1, device="cpu"
        )
    )

    class _VarLenTargetDataset(Dataset):
        def __init__(self, lengths: tuple[int, ...]) -> None:
            self.lengths = lengths

        def __len__(self) -> int:
            return len(self.lengths)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            waveform = torch.randn(1, self.lengths[idx])
            return {
                "waveform": waveform,
                "sample_rate": 16000,
                "metadata": {"target_waveform": waveform},
            }

    train_default = _VarLenTargetDataset((160, 320))
    test_default = _VarLenTargetDataset((240, 480))

    single_info = default_task.examine_data(train_default)
    assert single_info["task"] == "generative_waveform"
    assert single_info["total_clips"] == 2
    assert single_info["train_clips"] == 2
    assert single_info["test_clips"] == 0
    assert single_info["target_key"] == "target_waveform"
    assert single_info["min_waveform_length"] == 160
    assert single_info["max_waveform_length"] == 320
    assert single_info["mean_waveform_length"] == pytest.approx(240.0)
    assert single_info["baseline_strategy"] == "silence"
    assert single_info["baseline_metric"] == "snr"
    assert single_info["baseline_value"] == pytest.approx(0.0, abs=1e-5)

    split_info = default_task.examine_data(train_default, test_default)
    assert split_info["total_clips"] == 4
    assert split_info["train_clips"] == 2
    assert split_info["test_clips"] == 2
    assert split_info["min_waveform_length"] == 160
    assert split_info["max_waveform_length"] == 480
    assert split_info["mean_waveform_length"] == pytest.approx(300.0)

    paired_task = GenerativeWaveformTask(
        probe=TransformerWaveformProbe(
            d_model=8, nhead=2, num_layers=1, dim_feedforward=16, epochs=1, device="cpu"
        ),
        target_key="clean_waveform",
    )
    train_paired = _PairedWaveformDataset(lengths=(200, 400))
    test_paired = _PairedWaveformDataset(lengths=(300,))

    paired_single = paired_task.examine_data(train_paired)
    assert paired_single["target_key"] == "clean_waveform"
    assert paired_single["total_clips"] == 2
    assert paired_single["test_clips"] == 0
    assert paired_single["min_waveform_length"] == 200
    assert paired_single["max_waveform_length"] == 400

    paired_split = paired_task.examine_data(train_paired, test_paired)
    assert paired_split["total_clips"] == 3
    assert paired_split["train_clips"] == 2
    assert paired_split["test_clips"] == 1
    assert paired_split["mean_waveform_length"] == pytest.approx(300.0)
    assert paired_split["baseline_snr"] == paired_split["baseline_value"]
    assert paired_split["baseline_si_snr"] == pytest.approx(0.0, abs=1e-5)

    # Sanity-check validate_waveform_tensor helper directly as well.
    valid = torch.randn(1, 10)
    assert validate_waveform_tensor(valid) is valid
