"""CREMA-D dataset implementation for audio benchmark."""

from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import torch
from datasets import load_dataset
from torch.utils.data import Dataset


class CREMADDataset(Dataset):
    """CREMA-D audio dataset for emotion recognition benchmarking.

    Loads the 16 kHz re-hosted CREMA-D dataset from Hugging Face ("Andemand11/CREMA-D"),
    which has fixed actor-independent, gender-balanced train (~80%) and validation (~20%)
    splits. The label is the emotion name (anger, disgust, fear, happy, neutral, sad).

    Args:
        split: Dataset split to load ('train' or 'val').
        data_dir: Directory where Hugging Face stores the downloaded dataset. If None, the Hugging Face default location is used.

    Attributes:
        metadata: Metadata dict of every sample, read from stored columns without
            decoding audio.

    Raises:
        ValueError: If split is not 'train' or 'val'.
    """

    def __init__(
        self,
        split: Literal["train", "val"],
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize CREMADDataset."""
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")

        super().__init__()
        self.dataset = load_dataset(
            "Andemand11/CREMA-D",
            split=split,
            cache_dir=None if data_dir is None else str(data_dir),
        )

    @cached_property
    def metadata(self) -> list[dict[str, Any]]:
        """Metadata dict of every sample, read without decoding audio."""
        names = self.dataset.features["label"].int2str(self.dataset["label"])
        return [{"label": name} for name in names]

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
