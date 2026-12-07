"""TIMIT dataset implementation for audio benchmark."""

from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

_METADATA_COLUMNS = ["phonemes", "characters", "speech_duration"]


class TIMITDataset(Dataset):
    """TIMIT acoustic-phonetic continuous speech corpus dataset.

    Loads the re-hosted TIMIT dataset from the private Hugging Face repository
    "Andemand11/TIMIT" (a Hugging Face token with access is required, e.g. via the
    ``HF_TOKEN`` environment variable). The standard train (3,696 utterances, 462
    speakers) and test (1,344 utterances, 168 speakers) splits are used, without the SA
    sentences. The metadata holds ``phonemes`` (speech-only phone sequence: the 61 TIMIT
    labels folded to the 39 classes of Lee & Hon (1989), with silence, closures and the
    glottal stop removed), ``characters`` (the sentence as single characters: lowercase
    letters, apostrophe and space), and ``speech_duration`` (seconds from the first word
    onset to the last word offset).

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

    @cached_property
    def metadata(self) -> list[dict[str, Any]]:
        """Metadata dict of every sample, read without decoding audio."""
        return list(self.dataset.select_columns(_METADATA_COLUMNS))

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
                - "metadata": Metadata dictionary with keys 'phonemes', 'characters'
                  and 'speech_duration'.
        """
        sample = self.dataset[idx]
        waveform = torch.as_tensor(
            sample["audio"]["array"], dtype=torch.float32
        ).unsqueeze(0)
        return {
            "waveform": waveform,
            "sample_rate": int(sample["audio"]["sampling_rate"]),
            "metadata": self.metadata[idx],
        }
