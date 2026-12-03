"""PTDB-TUG dataset implementation for pitch tracking and VAD benchmarks."""

import math
from pathlib import Path
from typing import Any, Literal

import torch
from datasets import load_dataset
from torch.utils.data import Dataset, random_split

# Approximate f0 range of human speech, used for clamping and cents binning.
F0_MIN_HZ = 55.0
F0_MAX_HZ = 550.0
# Hop between consecutive f0/voicing annotation frames.
FRAME_STRIDE_MS = 10.0
# Unvoiced frames kept on each side of the voiced region when trimming a clip.
VOICED_PADDING_FRAMES = 10


class PTDBTUGDataset(Dataset):
    """PTDB-TUG audio dataset for pitch tracking and voice activity benchmarks.

    Loads the PTDB-TUG dataset from Hugging Face ("gilkeyio/ptdb-tug") and provides
    deterministic 80/20 train and validation splits of its single "train" split.

    Each clip is trimmed to its voiced region plus ``VOICED_PADDING_FRAMES`` frames on
    each side. Targets are given per 10 ms annotation frame: voice activity (0/1), f0 in
    Hz, pitch in cents above 55 Hz (-inf when unvoiced), and a pitch class (0 = unvoiced,
    1..num_bins = equal-width cents bins over 55-550 Hz).

    Args:
        split: Dataset split to load ('train' or 'val').
        num_bins: Number of voiced pitch bins for cents-based classification. Defaults to 10.
        data_dir: Directory where Hugging Face stores the downloaded dataset. If None, the Hugging Face default location is used.
        seed: Random seed used for deterministic 80/20 train/val split. Defaults to 42.

    Raises:
        ValueError: If split is not 'train' or 'val', or if num_bins is not positive.
    """

    def __init__(
        self,
        split: Literal["train", "val"],
        num_bins: int = 10,
        data_dir: str | Path | None = None,
        seed: int = 42,
    ) -> None:
        """Initialize PTDBTUGDataset."""
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins <= 0:
            raise ValueError(f"num_bins must be a positive integer, got {num_bins!r}")

        super().__init__()
        self.num_bins = num_bins
        max_cents = 1200.0 * math.log2(F0_MAX_HZ / F0_MIN_HZ)
        self.bin_width = max_cents / float(num_bins)

        full_dataset = load_dataset(
            "gilkeyio/ptdb-tug",
            cache_dir=None if data_dir is None else str(data_dir),
            split="train",
        )

        generator = torch.Generator().manual_seed(seed)
        trainset, valset = random_split(full_dataset, [0.8, 0.2], generator=generator)

        self.dataset = trainset if split == "train" else valset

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
                  'voice_activity', 'cents', 'cents_class', and 'audio_length'.
        """
        item = self.dataset[idx]
        waveform = torch.as_tensor(
            item["mic_audio"]["array"], dtype=torch.float32
        ).unsqueeze(0)
        sample_rate = int(item["mic_audio"]["sampling_rate"])
        f0_data = torch.as_tensor(item["f0_data"], dtype=torch.float32)

        voice_activity = f0_data[:, 1]
        f0_values = torch.clamp(f0_data[:, 0], min=0.0, max=F0_MAX_HZ)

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

        stride_samples = int(FRAME_STRIDE_MS / 1000.0 * sample_rate)
        start_sample = start_index * stride_samples
        end_sample = min(waveform.shape[-1], (end_index + 1) * stride_samples)

        waveform = waveform[:, start_sample:end_sample]
        voice_activity = voice_activity[start_index : end_index + 1]
        f0_values = f0_values[start_index : end_index + 1]

        is_voiced = voice_activity > 0.0
        f0_voiced = torch.clamp(f0_values, min=F0_MIN_HZ, max=F0_MAX_HZ)
        cents_voiced = 1200.0 * torch.log2(f0_voiced / F0_MIN_HZ)

        cents = torch.where(
            is_voiced, cents_voiced, torch.full_like(f0_values, float("-inf"))
        )
        voiced_bins = (
            torch.clamp(
                (cents_voiced / self.bin_width).long(),
                min=0,
                max=self.num_bins - 1,
            )
            + 1
        )
        cents_class = torch.where(is_voiced, voiced_bins, torch.zeros_like(voiced_bins))

        metadata = {
            "f0_values": f0_values,
            "voice_activity": voice_activity,
            "cents": cents,
            "cents_class": cents_class,
            "audio_length": waveform.shape[-1],
        }

        return {
            "waveform": waveform,
            "sample_rate": sample_rate,
            "metadata": metadata,
        }
