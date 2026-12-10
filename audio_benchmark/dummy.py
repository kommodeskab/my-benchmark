"""Dummy audio dataset and representation learning model for demonstration and testing."""

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


class DummyAudioDataset(Dataset):
    """Synthetic audio dataset for testing and demonstration.

    Generates noisy sine waves with one frequency per class. Metadata holds a
    clip ``label`` and ``target`` (the frequency), frame-level ``frame_labels``
    and ``frame_targets`` at 100 frames per second of 16 kHz audio
    (``audio_length // 160`` frames), a ``tokens`` sequence, and ``target_waveform``.

    Args:
        num_samples: Number of synthetic audio samples to generate.
        audio_length: Number of raw waveform points per sample (length T).
        num_classes: Number of distinct classes / categories.
        sample_rate: Audio sampling rate in Hz.
        seed: Random seed for reproducible synthetic generation.
    """

    def __init__(
        self,
        num_samples: int = 100,
        audio_length: int = 16000,
        num_classes: int = 5,
        sample_rate: int = 16000,
        seed: int = 42,
    ):
        super().__init__()
        rng = np.random.default_rng(seed)
        labels = [int(i % num_classes) for i in range(num_samples)]
        rng.shuffle(labels)

        self.data: list[dict[str, Any]] = []
        t = np.linspace(
            0,
            audio_length / sample_rate,
            audio_length,
            endpoint=False,
            dtype=np.float32,
        )

        num_frames = audio_length // 160
        frame_times = np.arange(num_frames, dtype=np.float64) * 160 / sample_rate

        for idx, label in enumerate(labels):
            freq = 200.0 * (label + 1)
            signal = np.sin(2 * np.pi * freq * t) + 0.1 * rng.standard_normal(
                audio_length
            ).astype(np.float32)
            audio_tensor = torch.from_numpy(signal).unsqueeze(0)

            frame_labels = [label] * (num_frames // 2) + [(label + 1) % num_classes] * (
                num_frames - num_frames // 2
            )
            frame_targets = (
                float(freq) + 10.0 * np.sin(4 * np.pi * frame_times)
            ).tolist()

            seq_len = 2 + (idx % 3)
            tokens = [f"ph_{(label + k) % num_classes}" for k in range(seq_len)]

            metadata = {
                "label": label,
                "target": float(freq),
                "frame_labels": frame_labels,
                "frame_targets": frame_targets,
                "tokens": tokens,
                "target_waveform": audio_tensor,
            }
            self.data.append(
                {
                    "waveform": audio_tensor,
                    "sample_rate": sample_rate,
                    "metadata": metadata,
                }
            )

    def __len__(self) -> int:
        """Return the number of samples.

        Returns:
            int: Number of samples.
        """
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return the sample at index idx.

        Args:
            idx: Sample index.

        Returns:
            dict[str, Any]: Dict with 'waveform' (1, T), 'sample_rate' and 'metadata'.
        """
        return self.data[idx]


class DummyAudioModel(nn.Module):
    """Dummy representation learning model.

    Maps audio of shape (B, 1, T) to a list of two representations of shape (B, C_i, T_i)
    using two strided 1D convolutions.

    Args:
        representation_dim: Feature dimension of the second representation.
    """

    def __init__(self, representation_dim: int = 64):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=16, stride=16, padding=4),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(32, representation_dim, kernel_size=8, stride=2, padding=3),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass.

        Args:
            x: Audio tensor of shape (B, 1, T).

        Returns:
            list[torch.Tensor]: List of audio representations with sequence length last:
                - Rep 0: shape (B, 32, T_0)
                - Rep 1: shape (B, representation_dim, T_1)
        """
        feat1 = self.conv1(x)
        feat2 = self.conv2(feat1)
        return [feat1, feat2]
