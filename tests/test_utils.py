"""Tests for utility functions and model training state preservation."""

import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import Dataset

from audio_benchmark.classifiers import TransformerBenchmarkClassifier
from audio_benchmark.extractor import extract_representations
from audio_benchmark.regressors import TransformerBenchmarkRegressor
from audio_benchmark.utils import (
    TorchMLP,
    fit_feature_scaler,
    predict_torch_model,
    resolve_device,
    transform_features_numpy,
)


class SimpleAudioDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, idx):
        return {
            "waveform": torch.randn(1, 160),
            "sample_rate": 16000,
            "metadata": {"label": idx},
        }


class SimpleAudioModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 8, kernel_size=3, padding=1)

    def forward(self, x):
        return [self.conv(x)]


def test_resolve_device():
    dev_auto = resolve_device("auto")
    expected = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev_auto == expected

    # Explicit string
    dev_cpu = resolve_device("cpu")
    assert dev_cpu == torch.device("cpu")

    # torch.device instance
    d = torch.device("cpu")
    assert resolve_device(d) == d


def test_extractor_preserves_model_training_mode():
    model = SimpleAudioModel()
    dataset = SimpleAudioDataset()

    # 1. Model was originally in training mode
    model.train()
    assert model.training is True
    _reps, _meta = extract_representations(model, dataset, batch_size=2, device="cpu")
    # Must restore to training mode
    assert model.training is True

    # 2. Model was originally in eval mode
    model.eval()
    assert model.training is False
    _reps, _meta = extract_representations(model, dataset, batch_size=2, device="cpu")
    # Must remain in eval mode
    assert model.training is False


def test_chunked_feature_scaler_matches_sklearn_2d_and_3d():
    torch.manual_seed(0)
    x_3d = torch.randn(11, 5, 6, dtype=torch.float32) * 10.0 + 3.0
    x_3d[:, :, 2] = 7.0  # constant feature

    expected_scaler = StandardScaler().fit(x_3d.numpy().reshape(-1, 6))
    expected_out = expected_scaler.transform(x_3d.numpy().reshape(-1, 6)).reshape(
        11, 5, 6
    )

    chunked_scaler = fit_feature_scaler(x_3d, chunk_bytes=200)
    chunked_out = transform_features_numpy(x_3d, chunked_scaler, chunk_bytes=200)

    assert np.allclose(chunked_scaler.mean_, expected_scaler.mean_, atol=1e-5)
    assert np.allclose(chunked_scaler.scale_, expected_scaler.scale_, atol=1e-5)
    assert np.allclose(chunked_out, expected_out, atol=1e-5)

    with pytest.raises(ValueError, match="empty input"):
        fit_feature_scaler(torch.empty(0, 6))
    with pytest.raises(ValueError, match="empty input"):
        fit_feature_scaler(torch.empty(4, 0, 6))
    with pytest.raises(ValueError, match="chunk_bytes must be a positive integer"):
        fit_feature_scaler(x_3d, chunk_bytes=0)
    with pytest.raises(ValueError, match="aggregation must be"):
        TransformerBenchmarkClassifier(aggregation="sum")
    with pytest.raises(ValueError, match="aggregation must be"):
        TransformerBenchmarkRegressor(aggregation="sum")


def test_predict_torch_model_batched_matches_full_with_scaler():
    torch.manual_seed(1)
    x_f16 = (torch.randn(13, 8) * 5.0 + 2.0).to(torch.float16)
    scaler = fit_feature_scaler(x_f16)
    net = TorchMLP(in_dim=8, out_dim=3, hidden_dim=16, num_layers=1)

    batched = predict_torch_model(
        net, x_f16, batch_size=4, device=torch.device("cpu"), scaler=scaler
    )
    full = predict_torch_model(
        net, x_f16, batch_size=100, device=torch.device("cpu"), scaler=scaler
    )
    assert batched.shape == (13, 3)
    assert torch.allclose(batched, full, atol=1e-6)
