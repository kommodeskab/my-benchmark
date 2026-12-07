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


def make_hf_dataset(
    columns: dict[str, list[Any]],
    class_columns: dict[str, list[str]] | None = None,
    num_audio_samples: int = 160,
):
    """Build an in-memory Hugging Face dataset with a 16 kHz ``audio`` column.

    Args:
        columns: Plain columns, keyed by name, with one entry per row.
        class_columns: ClassLabel columns, keyed by name, holding one class name per row.
        num_audio_samples: Number of samples of each generated clip.
    """
    from datasets import Audio, ClassLabel, Dataset, Features, concatenate_datasets

    class_columns = class_columns or {}
    num_rows = len((columns | class_columns).popitem()[1])
    plain = Dataset.from_dict(columns) if columns else None
    classes = {}
    features = {}
    for name, values in class_columns.items():
        names = sorted(set(values))
        features[name] = ClassLabel(names=names)
        classes[name] = [names.index(v) for v in values]
    parts = [
        Dataset.from_dict(
            {
                "audio": [
                    {
                        "array": torch.randn(num_audio_samples).numpy(),
                        "sampling_rate": 16000,
                    }
                    for _ in range(num_rows)
                ]
            },
            features=Features({"audio": Audio(sampling_rate=16000)}),
        )
    ]
    if plain is not None:
        parts.append(plain)
    if classes:
        parts.append(Dataset.from_dict(classes, features=Features(features)))
    return concatenate_datasets(parts, axis=1)
