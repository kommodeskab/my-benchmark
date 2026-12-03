"""TIMIT dataset implementation for audio benchmark."""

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

        words = sample["words"]
        speech_start = float(words["start"][0]) / sample_rate
        speech_end = float(words["end"][-1]) / sample_rate

        metadata = {
            "dialect_region": sample["dialect_region"],
            "speaker_id": sample["speaker_id"],
            "text": words["text"],
            "phonemes": sample["phonemes"]["text"],
            "speech_start": speech_start,
            "speech_end": speech_end,
            "speech_duration": speech_end - speech_start,
        }

        return {
            "waveform": waveform,
            "sample_rate": sample_rate,
            "metadata": metadata,
        }
