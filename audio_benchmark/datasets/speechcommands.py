"""Speech Commands dataset implementation for audio benchmark."""

import os
from pathlib import Path
from typing import Any, Literal

import torchaudio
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

_SPLIT_TO_SUBSET: dict[str, str] = {
    "train": "training",
    "val": "validation",
    "test": "testing",
}
_LABEL_TO_INDEX: dict[str, int] = {
    label: index for index, label in enumerate(SPEECHCOMMANDS_LABELS)
}


class SpeechCommandsDataset(Dataset):
    """Speech Commands dataset for spoken command classification benchmarking.

    Uses ``torchaudio.datasets.SPEECHCOMMANDS`` (v0.02, official split lists) to load
    35 spoken command words. The label is the index of the word in ``SPEECHCOMMANDS_LABELS``.

    Args:
        split: Dataset split to load ('train', 'val', or 'test').
        data_dir: Root directory of the torchaudio dataset. Created if it does not exist.
        download: Whether to download dataset files if not already present. Defaults to True.

    Raises:
        ValueError: If split is not 'train', 'val', or 'test'.
    """

    def __init__(
        self,
        split: Literal["train", "val", "test"],
        data_dir: str | Path,
        download: bool = True,
    ) -> None:
        """Initialize SpeechCommandsDataset."""
        if split not in _SPLIT_TO_SUBSET:
            raise ValueError(
                f"split must be one of {list(_SPLIT_TO_SUBSET)}, got {split!r}"
            )

        super().__init__()
        os.makedirs(data_dir, exist_ok=True)
        self.dataset = torchaudio.datasets.SPEECHCOMMANDS(
            root=str(data_dir),
            subset=_SPLIT_TO_SUBSET[split],
            download=download,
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
                - "metadata": Metadata dictionary with keys 'label', 'text', 'speaker_id',
                  and 'utterance_number'.
        """
        waveform, sample_rate, label_string, speaker_id, utterance_number = (
            self.dataset[idx]
        )
        label = _LABEL_TO_INDEX[label_string]

        return {
            "waveform": waveform,
            "sample_rate": int(sample_rate),
            "metadata": {
                "label": label,
                "text": label_string,
                "speaker_id": speaker_id,
                "utterance_number": utterance_number,
            },
        }
