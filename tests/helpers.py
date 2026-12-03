"""Shared test helpers."""

from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset


class MetadataDataset(Dataset):
    """Dataset returning random audio of a fixed length with the given metadata."""

    def __init__(self, metadata: list[dict[str, Any]], audio_length: int = 160):
        self.metadata = metadata
        self.audio_length = audio_length

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "waveform": torch.randn(1, self.audio_length),
            "sample_rate": 16000,
            "metadata": self.metadata[idx],
        }


class MultiRepModel(nn.Module):
    """Model returning two representations with different channel and time dims."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 8, kernel_size=4, stride=4)
        self.conv2 = nn.Conv1d(8, 12, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h1 = self.conv1(x)
        return [h1, self.conv2(h1)]
