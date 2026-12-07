"""PTDB-TUG dataset implementation for pitch tracking and VAD benchmarks."""

from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

# Upper f0 bound; f0 values are clamped to it.
F0_MAX_HZ = 550.0
# Hop between consecutive annotation frames.
FRAME_STRIDE_MS = 10.0
# Unvoiced frames kept on each side of the voiced region when trimming a clip.
VOICED_PADDING_FRAMES = 10


class PTDBTUGDataset(Dataset):
    """PTDB-TUG audio dataset for pitch tracking and voice activity benchmarks.

    Loads the 16 kHz re-hosted PTDB-TUG dataset from Hugging Face ("Andemand11/PTDB-TUG")
    with fixed train (16 speakers) and test (4 speakers: F01, F02, M04, M05) splits, so the
    splits are speaker-disjoint and the test split holds 944 of the 4,718 utterances.

    Each clip is trimmed to its voiced region plus ``VOICED_PADDING_FRAMES`` frames on
    each side. Targets are stored on the Hub per 10 ms annotation frame: voice activity
    (0/1), f0 in Hz, pitch ``cents = 1200 * log2(f0 / 55 Hz)`` with f0 clamped to
    55-550 Hz (-inf when unvoiced), and a pitch class (0 = unvoiced, 1..12 = equal-frequency
    pitch bins whose edges are quantiles of the voiced cents of the full train split).

    Args:
        split: Dataset split to load ('train' or 'test').
        data_dir: Directory where Hugging Face stores the downloaded dataset. If None, the Hugging Face default location is used.

    Attributes:
        metadata: Metadata dict of every sample, read from stored columns without
            decoding audio.

    Raises:
        ValueError: If split is not 'train' or 'test'.
    """

    def __init__(
        self,
        split: Literal["train", "test"],
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize PTDBTUGDataset."""
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        super().__init__()
        self.dataset = load_dataset(
            "Andemand11/PTDB-TUG",
            split=split,
            cache_dir=None if data_dir is None else str(data_dir),
        )

    @cached_property
    def metadata(self) -> list[dict[str, Any]]:
        """Metadata dict of every sample, read without decoding audio."""
        columns = self.dataset.select_columns(
            ["f0_hz", "voicing", "cents", "cents_class"]
        )
        return [self._frame_targets(row)[2] for row in columns]

    def __len__(self) -> int:
        """Return the number of samples in the split.

        Returns:
            int: Number of samples.
        """
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get sample at index idx.

        Args:
            idx: Sample index.

        Returns:
            dict[str, Any]: Dictionary containing:
                - "waveform": torch.Tensor of shape (1, T).
                - "sample_rate": Audio sample rate as int.
                - "metadata": Metadata dictionary with keys 'f0_values',
                  'voice_activity', 'cents', and 'cents_class'.
        """
        item = self.dataset[idx]
        waveform = torch.as_tensor(
            item["audio"]["array"], dtype=torch.float32
        ).unsqueeze(0)
        sample_rate = int(item["audio"]["sampling_rate"])
        start_index, end_index, metadata = self._frame_targets(item)

        stride_samples = int(FRAME_STRIDE_MS / 1000.0 * sample_rate)
        start_sample = start_index * stride_samples
        end_sample = min(waveform.shape[-1], (end_index + 1) * stride_samples)

        return {
            "waveform": waveform[:, start_sample:end_sample],
            "sample_rate": sample_rate,
            "metadata": metadata,
        }

    @staticmethod
    def _frame_targets(row: dict[str, Any]) -> tuple[int, int, dict[str, Any]]:
        """Trim the stored frame targets of a clip to its voiced region.

        Args:
            row: Raw row with the per-frame columns 'f0_hz', 'voicing', 'cents' and
                'cents_class'.

        Returns:
            tuple[int, int, dict[str, Any]]: First and last kept frame index, and the
                metadata of the kept frames.
        """
        voice_activity = torch.as_tensor(row["voicing"], dtype=torch.float32)
        non_zero_indices = torch.nonzero(voice_activity, as_tuple=False).flatten()
        if len(non_zero_indices) == 0:
            start_index = 0
            end_index = len(voice_activity) - 1
        else:
            start_index = max(
                int(non_zero_indices[0].item()) - VOICED_PADDING_FRAMES, 0
            )
            end_index = min(
                int(non_zero_indices[-1].item()) + VOICED_PADDING_FRAMES,
                len(voice_activity) - 1,
            )

        kept = slice(start_index, end_index + 1)
        f0_values = torch.clamp(
            torch.as_tensor(row["f0_hz"], dtype=torch.float32), min=0.0, max=F0_MAX_HZ
        )
        metadata = {
            "f0_values": f0_values[kept],
            "voice_activity": voice_activity[kept],
            "cents": torch.as_tensor(row["cents"], dtype=torch.float32)[kept],
            "cents_class": torch.as_tensor(row["cents_class"], dtype=torch.long)[kept],
        }
        return start_index, end_index, metadata
