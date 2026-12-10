"""Generative waveform prediction task from audio representations."""

import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from audio_benchmark.dataset import parse_dataset_item, validate_dataset
from audio_benchmark.exceptions import InvalidDatasetError
from audio_benchmark.tasks.base import BaseTask, normalize_metric
from audio_benchmark.tasks.waveform_models import BaseWaveformProbe
from audio_benchmark.tasks.waveform_utils import (
    compute_waveform_metrics,
    validate_waveform_tensor,
)


class GenerativeWaveformTask(BaseTask):
    """Predict raw audio waveforms from extracted representations.

    Trains a downstream ``BaseWaveformProbe`` to predict a target waveform stored
    under ``metadata[target_key]`` (e.g. a reconstructed input waveform or a clean
    reference in speech enhancement).
    """

    metric = "snr"
    m_max = 30.0

    def __init__(
        self,
        probe: BaseWaveformProbe,
        name: str = "generative_waveform",
        target_key: str = "target_waveform",
    ) -> None:
        """Initialize the GenerativeWaveformTask.

        Args:
            probe: Downstream waveform probe used to predict waveforms from representations.
            name: Identifier of the task, reported in benchmark results.
            target_key: Metadata key holding target waveforms of shape ``(1, T)``.
                Defaults to ``"target_waveform"``.

        Raises:
            TypeError: If ``probe`` is not an instance of ``BaseWaveformProbe``.
            ValueError: If ``target_key`` is not a non-empty string.
        """
        super().__init__(name=name)
        if not isinstance(probe, BaseWaveformProbe):
            raise TypeError(
                f"probe must be an instance of BaseWaveformProbe, got {type(probe).__name__}."
            )
        if not isinstance(target_key, str) or target_key == "":
            raise ValueError(
                f"target_key must be a non-empty string, got {target_key!r}."
            )
        self.probe = probe
        self.target_key = target_key

    def validate_dataset(self, dataset: Dataset) -> None:
        """Check that the dataset has valid items and valid target waveforms.

        Args:
            dataset: Dataset to validate.

        Raises:
            InvalidDatasetError: If items are malformed, ``target_key`` is missing
                from metadata, or target waveforms are invalid.
        """
        validate_dataset(dataset, required_metadata_keys=[self.target_key])
        for idx in range(min(len(dataset), 5)):  # type: ignore[arg-type]
            parsed = parse_dataset_item(dataset[idx])
            validate_waveform_tensor(
                parsed["metadata"][self.target_key],
                label=f"Sample at index {idx} metadata['{self.target_key}']",
            )

    def _extract_targets(
        self,
        metadata: list[dict[str, Any]],
        split_name: str,
    ) -> list[torch.Tensor]:
        """Extract and validate target waveform tensors from split metadata."""
        prefix = split_name.capitalize()
        targets: list[torch.Tensor] = []
        for idx, meta in enumerate(metadata):
            if self.target_key not in meta:
                raise InvalidDatasetError(
                    f"{prefix} sample at index {idx} metadata does not contain '{self.target_key}'."
                )
            targets.append(
                validate_waveform_tensor(
                    meta[self.target_key],
                    label=f"{prefix} sample {idx} '{self.target_key}'",
                )
            )
        return targets

    @staticmethod
    def _slice_representations(
        representations: torch.Tensor,
        metadata: list[dict[str, Any]],
    ) -> list[torch.Tensor]:
        """Slice padded batch representations to each clip's unpadded ``rep_length``."""
        return [
            representations[i][: int(meta["rep_length"])]
            if "rep_length" in meta
            else representations[i]
            for i, meta in enumerate(metadata)
        ]

    def evaluate(
        self,
        train_representations: torch.Tensor,
        train_metadata: list[dict[str, Any]],
        test_representations: torch.Tensor,
        test_metadata: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Train the waveform probe on train representations and evaluate on test clips.

        Args:
            train_representations: Tensor of shape ``(N_train, T', C')`` or sequence of
                per-clip 2D tensors.
            train_metadata: Metadata dict for each train clip.
            test_representations: Tensor of shape ``(N_test, T', C')`` or sequence of
                per-clip 2D tensors.
            test_metadata: Metadata dict for each test clip.

        Returns:
            dict[str, Any]: Waveform prediction metrics including ``snr``, ``si_snr``,
                ``value``, ``baseline_value``, ``baseline_si_snr``, ``normalized_value``,
                ``main_metric``, and ``training_time``.

        Raises:
            TaskError: If representations and metadata lengths mismatch or are empty,
                or if the silence baseline already achieves ``m_max``.
            InvalidDatasetError: If target waveforms are missing or invalid.
        """
        self._validate_split_lengths(train_representations, train_metadata, "train")
        self._validate_split_lengths(test_representations, test_metadata, "test")

        train_targets = self._extract_targets(train_metadata, "train")
        test_targets = self._extract_targets(test_metadata, "test")

        train_reps = self._slice_representations(train_representations, train_metadata)
        test_reps = self._slice_representations(test_representations, test_metadata)

        start_time = time.perf_counter()
        self.probe.fit(train_reps, train_targets)
        training_time = float(time.perf_counter() - start_time)

        pred_waveforms = self.probe.predict(
            test_reps,
            [t.shape[-1] for t in test_targets],
        )
        snr, si_snr = compute_waveform_metrics(test_targets, pred_waveforms)
        zeros = [torch.zeros_like(t) for t in test_targets]
        baseline_snr, baseline_si_snr = compute_waveform_metrics(test_targets, zeros)

        return {
            "task": self.name,
            "probe": type(self.probe).__name__,
            "snr": snr,
            "si_snr": si_snr,
            "value": snr,
            "baseline_value": baseline_snr,
            "baseline_si_snr": baseline_si_snr,
            "normalized_value": normalize_metric(snr, baseline_snr, self.m_max),
            "main_metric": self.metric,
            "training_time": training_time,
        }

    def examine_data(
        self,
        dataset: Dataset,
        testset: Dataset | None = None,
    ) -> dict[str, Any]:
        """Summarize target waveform lengths and compute a silence-baseline score.

        Args:
            dataset: Training dataset.
            testset: Optional test dataset. If ``None``, the silence baseline is scored
                on ``dataset``.

        Returns:
            dict[str, Any]: Dataset clip counts, waveform length statistics, and
                silence-baseline SNR / SI-SNR metrics.

        Raises:
            TypeError: If ``dataset`` or ``testset`` is not a ``Dataset`` instance.
            InvalidDatasetError: If validation fails or target waveforms are invalid.
        """
        train_metadata, test_metadata = self._load_examine_metadata(dataset, testset)
        train_targets = self._extract_targets(train_metadata, "train")
        test_targets = (
            self._extract_targets(test_metadata, "test")
            if testset is not None
            else train_targets
        )
        all_targets = (
            train_targets + test_targets if testset is not None else train_targets
        )

        zeros = [torch.zeros_like(t) for t in test_targets]
        baseline_snr, baseline_si_snr = compute_waveform_metrics(test_targets, zeros)
        lengths = [int(t.shape[-1]) for t in all_targets]

        return {
            "task": self.name,
            "total_clips": len(all_targets),
            "train_clips": len(train_targets),
            "test_clips": len(test_targets) if testset is not None else 0,
            "target_key": self.target_key,
            "min_waveform_length": min(lengths),
            "max_waveform_length": max(lengths),
            "mean_waveform_length": float(np.mean(lengths)),
            "baseline_strategy": "silence",
            "baseline_metric": self.metric,
            "baseline_value": baseline_snr,
            "baseline_snr": baseline_snr,
            "baseline_si_snr": baseline_si_snr,
        }
