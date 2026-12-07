"""TIMIT dataset implementation for audio benchmark."""

from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import torch
from datasets import load_dataset
from torch.utils.data import Dataset


class TIMITDataset(Dataset):
    """TIMIT acoustic-phonetic continuous speech corpus dataset.

    Loads the TIMIT dataset from Hugging Face ("Andemand11/TIMIT") with speaker,
    dialect, phonetic, and speech segment metadata. ``speech_start``/``speech_end`` are
    the first word onset and last word offset in seconds, and ``speech_duration`` is
    their difference.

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
        """Initialize TIMITDataset."""
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        super().__init__()
        self.dataset = load_dataset(
            "Andemand11/TIMIT",
            split=split,
            cache_dir=None if data_dir is None else str(data_dir),
        )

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
                - "metadata": Metadata dictionary containing 'dialect_region', 'speaker_id',
                  'text', 'phonemes', 'speech_start', 'speech_end', and 'speech_duration'.
        """
        sample = self.dataset[idx]
        waveform = torch.as_tensor(
            sample["audio"]["array"], dtype=torch.float32
        ).unsqueeze(0)
        sample_rate = int(sample["audio"]["sampling_rate"])
        return {
            "waveform": waveform,
            "sample_rate": sample_rate,
            "metadata": self._build_metadata(sample, sample_rate),
        }

    @cached_property
    def metadata(self) -> list[dict[str, Any]]:
        """Metadata dict of every sample, read without decoding audio."""
        sample_rate = self.dataset.features["audio"].sampling_rate
        columns = self.dataset.select_columns(
            ["dialect_region", "speaker_id", "words", "phonemes"]
        )
        return [self._build_metadata(row, sample_rate) for row in columns]

    @staticmethod
    def _build_metadata(sample: dict[str, Any], sample_rate: int) -> dict[str, Any]:
        """Build the metadata dict of a raw sample; word timings are in samples."""
        words = sample["words"]
        speech_start = float(words["start"][0]) / sample_rate
        speech_end = float(words["end"][-1]) / sample_rate
        return {
            "dialect_region": sample["dialect_region"],
            "speaker_id": sample["speaker_id"],
            "text": words["text"],
            "phonemes": sample["phonemes"]["text"],
            "speech_start": speech_start,
            "speech_end": speech_end,
            "speech_duration": speech_end - speech_start,
        }
