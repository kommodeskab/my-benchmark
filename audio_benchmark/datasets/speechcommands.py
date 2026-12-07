"""Speech Commands dataset implementation for audio benchmark."""

from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

SPEECHCOMMANDS_LABELS: tuple[str, ...] = (
    "backward",
    "bed",
    "bird",
    "cat",
    "dog",
    "down",
    "eight",
    "five",
    "follow",
    "forward",
    "four",
    "go",
    "happy",
    "house",
    "learn",
    "left",
    "marvin",
    "nine",
    "no",
    "off",
    "on",
    "one",
    "right",
    "seven",
    "sheila",
    "six",
    "stop",
    "three",
    "tree",
    "two",
    "up",
    "visual",
    "wow",
    "yes",
    "zero",
)


class SpeechCommandsDataset(Dataset):
    """Speech Commands v0.02 keyword spotting dataset.

    Loads the re-hosted Speech Commands dataset from Hugging Face
    ("Andemand11/SpeechCommands") with the official train, validation and test splits.
    The label is the index of the spoken word in ``SPEECHCOMMANDS_LABELS`` (35 words).

    Args:
        split: Dataset split to load ('train', 'val', or 'test').
        data_dir: Directory where Hugging Face stores the downloaded dataset. If None, the Hugging Face default location is used.

    Attributes:
        metadata: Metadata dict of every sample, read from stored columns without
            decoding audio.

    Raises:
        ValueError: If split is not 'train', 'val', or 'test'.
    """

    def __init__(
        self,
        split: Literal["train", "val", "test"],
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize SpeechCommandsDataset."""
        if split not in ("train", "val", "test"):
            raise ValueError(
                f"split must be one of ['train', 'val', 'test'], got {split!r}"
            )

        super().__init__()
        self.dataset = load_dataset(
            "Andemand11/SpeechCommands",
            split=split,
            cache_dir=None if data_dir is None else str(data_dir),
        )

    @cached_property
    def metadata(self) -> list[dict[str, Any]]:
        """Metadata dict of every sample, read without decoding audio."""
        return [{"label": label} for label in self.dataset["label"]]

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
                - "metadata": Metadata dictionary with the key 'label'.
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
