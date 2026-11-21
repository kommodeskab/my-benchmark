"""General utility functions and shared neural blocks for the audio benchmark suite."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024

_SUPPORTED_FEATURE_DTYPES: dict[Any, np.dtype[Any]] = {
    "float16": np.dtype(np.float16),
    torch.float16: np.dtype(np.float16),
    np.float16: np.dtype(np.float16),
    np.dtype(np.float16): np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    torch.float32: np.dtype(np.float32),
    np.float32: np.dtype(np.float32),
    np.dtype(np.float32): np.dtype(np.float32),
    "float64": np.dtype(np.float64),
    torch.float64: np.dtype(np.float64),
    np.float64: np.dtype(np.float64),
    np.dtype(np.float64): np.dtype(np.float64),
}

_NUMPY_TO_TORCH_DTYPE: dict[np.dtype[Any], torch.dtype] = {
    np.dtype(np.float16): torch.float16,
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float64): torch.float64,
}


def resolve_feature_dtype(
    dtype: str | torch.dtype | np.dtype[Any] = "float16",
) -> np.dtype[Any]:
    """Resolve a feature storage dtype specification to a supported NumPy dtype.

    Args:
        dtype: Target floating-point dtype ('float16', 'float32', 'float64', or corresponding
            torch.dtype / numpy.dtype). Defaults to 'float16'.

    Returns:
        np.dtype: Resolved NumPy dtype (whose `.name` is 'float16', 'float32', or 'float64').

    Raises:
        ValueError: If dtype is not one of the supported floating-point dtypes.
    """
    key: Any = dtype.strip().lower() if isinstance(dtype, str) else dtype
    try:
        resolved = _SUPPORTED_FEATURE_DTYPES.get(key)
    except TypeError:
        resolved = None
    if resolved is None:
        raise ValueError(
            f"Unsupported feature dtype {dtype!r}. Supported dtypes are: 'float16', 'float32', 'float64'."
        )
    return resolved


def resolve_torch_dtype(
    dtype: str | torch.dtype | np.dtype[Any] = "float16",
) -> torch.dtype:
    """Resolve a feature storage dtype specification to its matching PyTorch dtype.

    Args:
        dtype: Target floating-point dtype ('float16', 'float32', 'float64', or corresponding
            torch.dtype / numpy.dtype). Defaults to 'float16'.

    Returns:
        torch.dtype: Matching PyTorch floating-point dtype.

    Raises:
        ValueError: If dtype is not one of the supported floating-point dtypes.
    """
    return _NUMPY_TO_TORCH_DTYPE[resolve_feature_dtype(dtype)]


SUPPORTED_POOLING_MODES: tuple[str, ...] = ("mean", "max", "first", "last")


def pool_sequence_tensor(
    representations: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    """Pool a 3D representation tensor (B, T', C') along the temporal dimension.

    Args:
        representations: Tensor of shape (B, T', C').
        pooling: Pooling mode ('mean', 'max', 'first', 'last').

    Returns:
        torch.Tensor: Pooled 2D tensor of shape (B, C').

    Raises:
        ValueError: If pooling is not one of the supported modes.
    """
    if pooling == "mean":
        return representations.mean(dim=1)
    if pooling == "max":
        return representations.amax(dim=1)
    if pooling == "first":
        return representations[:, 0, :]
    if pooling == "last":
        return representations[:, -1, :]
    raise ValueError(
        f"Unknown pooling method '{pooling}'. Choose from 'mean', 'max', 'first', 'last'."
    )


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """Resolve a device specification to a concrete torch.device.

    If 'auto' or None, resolves to 'cuda' when available, otherwise 'cpu'.

    Args:
        device: Device string (e.g. 'auto', 'cpu', 'cuda') or torch.device instance.

    Returns:
        torch.device: Resolved PyTorch device object.
    """
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def compute_chunk_size(
    num_samples: int,
    elements_per_sample: int,
    element_bytes: int,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> int:
    """Compute a positive sample chunk size bounded by ``chunk_bytes``.

    Args:
        num_samples: Total number of samples.
        elements_per_sample: Number of scalar elements per sample.
        element_bytes: Size of each scalar element in bytes.
        chunk_bytes: Positive byte budget per chunk (default: 64 MiB).

    Returns:
        int: Positive number of samples to process per chunk.

    Raises:
        ValueError: If ``chunk_bytes`` is not a positive integer.
    """
    if (
        isinstance(chunk_bytes, bool)
        or not isinstance(chunk_bytes, int)
        or chunk_bytes <= 0
    ):
        raise ValueError(
            f"chunk_bytes must be a positive integer, got {chunk_bytes!r}."
        )
    bytes_per_sample = elements_per_sample * element_bytes
    if bytes_per_sample <= 0:
        return max(1, num_samples)
    return max(1, chunk_bytes // bytes_per_sample)


def fit_feature_scaler(
    X: torch.Tensor,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> StandardScaler:
    """Fit a StandardScaler across the last feature dimension in bounded memory chunks.

    Supports both 2D ``(N, C)`` and 3D ``(N, T, C)`` tensors without copying the full
    tensor into RAM at once.

    Args:
        X: Feature tensor of shape (N, C) or (N, T, C).
        chunk_bytes: Approximate byte budget per chunk (default: 64 MiB).

    Returns:
        StandardScaler: Fitted scikit-learn StandardScaler instance.

    Raises:
        ValueError: If ``X`` is empty or ``chunk_bytes`` is not a positive integer.
    """
    num_samples = X.shape[0]
    if num_samples == 0 or X.numel() == 0:
        raise ValueError("Cannot fit feature scaler on empty input.")
    feature_dim = X.shape[-1]
    elements_per_sample = X.numel() // num_samples
    chunk_size = compute_chunk_size(
        num_samples, elements_per_sample, X.element_size(), chunk_bytes
    )

    scaler = StandardScaler()
    for start in range(0, num_samples, chunk_size):
        chunk_np = (
            X[start : start + chunk_size]
            .detach()
            .cpu()
            .numpy()
            .reshape(-1, feature_dim)
        )
        scaler.partial_fit(chunk_np)
    return scaler


def transform_features_numpy(
    X: torch.Tensor,
    scaler: StandardScaler | None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> np.ndarray:
    """Convert features to a NumPy array, applying an optional scaler in float32 chunks.

    Args:
        X: Feature tensor of shape (N, C) or (N, T, C).
        scaler: Optional fitted StandardScaler. If None, returns the raw NumPy view.
        chunk_bytes: Approximate byte budget per chunk (default: 64 MiB).

    Returns:
        np.ndarray: NumPy feature array (float32 when scaled).

    Raises:
        ValueError: If ``chunk_bytes`` is not a positive integer.
    """
    if scaler is None:
        return X.detach().cpu().numpy()

    num_samples = X.shape[0]
    elements_per_sample = X.numel() // max(1, num_samples)
    chunk_size = compute_chunk_size(num_samples, elements_per_sample, 4, chunk_bytes)
    mean = np.asarray(scaler.mean_, dtype=np.float32)
    scale = np.asarray(scaler.scale_, dtype=np.float32)

    out = np.empty(tuple(X.shape), dtype=np.float32)
    for start in range(0, num_samples, chunk_size):
        end = min(start + chunk_size, num_samples)
        chunk = X[start:end].detach().cpu().numpy().astype(np.float32, copy=False)
        out[start:end] = (chunk - mean) / scale
    return out


def _scaler_tensors(
    scaler: StandardScaler | None,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Convert a fitted StandardScaler's mean and scale to float32 device tensors."""
    if scaler is None:
        return None, None
    mean_t = torch.as_tensor(scaler.mean_, dtype=torch.float32, device=device)
    scale_t = torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device)
    return mean_t, scale_t


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding.

    Args:
        d_model: Embedding / feature dimension.
        max_len: Maximum supported sequence length.
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.register_buffer("pe", self._create_pe(max_len, d_model))

    @staticmethod
    def _create_pe(
        max_len: int, d_model: int, device: torch.device | None = None
    ) -> torch.Tensor:
        pe = torch.zeros(max_len, d_model, device=device)
        position = torch.arange(0, max_len, dtype=torch.float, device=device).unsqueeze(
            1
        )
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass adding positional encoding to input tensor.

        Args:
            x: Input tensor of shape (B, T, d_model).

        Returns:
            torch.Tensor: Position-encoded tensor of shape (B, T, d_model).
        """
        if x.size(1) > self.pe.size(1):
            new_len = max(x.size(1), self.pe.size(1) * 2)
            self.pe = self._create_pe(new_len, self.pe.size(-1), x.device)

        return x + self.pe[:, : x.size(1), :]


class TorchMLP(nn.Module):
    """Shared Multi-Layer Perceptron backbone for downstream classification and regression.

    Args:
        in_dim: Input feature dimension.
        out_dim: Output dimension (number of classes or 1 for scalar regression).
        hidden_dim: Number of hidden units per layer.
        dropout: Dropout probability applied after each hidden layer.
        num_layers: Number of hidden layers (0 yields a single linear layer).
        squeeze_output: If True, squeezes the trailing output dimension.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
        num_layers: int = 1,
        squeeze_output: bool = False,
    ):
        super().__init__()
        if num_layers < 0:
            raise ValueError(f"num_layers must be non-negative, got {num_layers}.")
        self.num_layers = num_layers
        self.squeeze_output = squeeze_output
        layers: list[nn.Module] = []
        cur_dim = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(cur_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            cur_dim = hidden_dim
        layers.append(nn.Linear(cur_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, in_dim).

        Returns:
            torch.Tensor: Output tensor of shape (B, out_dim) or (B,) when squeezed.
        """
        out = self.net(x)
        return out.squeeze(-1) if self.squeeze_output else out


class TorchTransformerEncoder(nn.Module):
    """Shared non-causal Transformer Encoder for sequence classification and regression.

    Args:
        in_dim: Input feature dimension per frame.
        out_dim: Output dimension (number of classes or 1 for scalar regression).
        d_model: Transformer hidden embedding dimension.
        nhead: Number of parallel attention heads.
        num_layers: Number of transformer encoder layers.
        dim_feedforward: Dimension of the feedforward network layer.
        dropout: Dropout probability.
        aggregation: Aggregation strategy over time ('cls' or 'mean').
        squeeze_output: If True, squeezes the trailing output dimension.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        aggregation: str = "cls",
        squeeze_output: bool = False,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})."
            )
        if aggregation not in ("cls", "mean"):
            raise ValueError(
                f"aggregation must be 'cls' or 'mean', got '{aggregation}'."
            )
        self.aggregation = aggregation
        self.d_model = d_model
        self.squeeze_output = squeeze_output
        self.proj: nn.Module = (
            nn.Linear(in_dim, d_model) if in_dim != d_model else nn.Identity()
        )
        if aggregation == "cls":
            self.cls_token: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, 1, d_model)
            )
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        else:
            self.cls_token = None

        self.pos_encoder = PositionalEncoding(d_model=d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input sequence tensor of shape (B, T, in_dim).

        Returns:
            torch.Tensor: Output tensor of shape (B, out_dim) or (B,) when squeezed.
        """
        h = self.proj(x)
        if self.aggregation == "cls" and self.cls_token is not None:
            cls = self.cls_token.expand(x.size(0), -1, -1)
            h = torch.cat([cls, h], dim=1)
        h = self.pos_encoder(h)
        out = self.encoder(h)
        rep = out[:, 0] if self.aggregation == "cls" else out.mean(dim=1)
        logits = self.head(rep)
        return logits.squeeze(-1) if self.squeeze_output else logits


def train_torch_model(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    show_progress: bool = True,
    desc: str = "Training",
    scaler: StandardScaler | None = None,
) -> None:
    """Train a PyTorch module using mini-batch gradient descent.

    Converts each mini-batch to float32 on ``device`` and optionally applies
    per-feature standardization on the fly so large memory-mapped feature tensors
    do not need to be copied into float32/float64 host RAM.

    Args:
        model: PyTorch module to train.
        X: Feature tensor.
        y: Target tensor.
        criterion: Loss function.
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        lr: Learning rate for Adam optimizer.
        weight_decay: L2 penalty for Adam optimizer.
        device: Device to place tensors on.
        show_progress: Whether to display a tqdm progress bar.
        desc: Description text for the tqdm progress bar.
        scaler: Optional fitted StandardScaler applied per mini-batch.
    """
    dataset = TensorDataset(X, y)
    effective_bs = max(1, min(batch_size, len(dataset)))
    loader = DataLoader(dataset, batch_size=effective_bs, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    mean_t, scale_t = _scaler_tensors(scaler, device)

    model.train()
    epoch_iter = tqdm(
        range(epochs),
        desc=desc,
        disable=not show_progress,
        leave=False,
    )
    for _ in epoch_iter:
        running_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device=device, dtype=torch.float32)
            if mean_t is not None and scale_t is not None:
                batch_x = (batch_x - mean_t) / scale_t
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
        epoch_iter.set_postfix({"loss": f"{running_loss / max(1, len(loader)):.4f}"})


def predict_torch_model(
    model: nn.Module,
    X: torch.Tensor,
    batch_size: int,
    device: torch.device,
    scaler: StandardScaler | None = None,
) -> torch.Tensor:
    """Run batched inference on a PyTorch module with optional per-batch scaling.

    Args:
        model: Fitted PyTorch module.
        X: Feature tensor of shape (N, ...).
        batch_size: Mini-batch size for inference.
        device: Device on which to evaluate the model.
        scaler: Optional fitted StandardScaler applied per mini-batch.

    Returns:
        torch.Tensor: Concatenated model outputs on CPU.
    """
    mean_t, scale_t = _scaler_tensors(scaler, device)
    step = max(1, batch_size)
    outputs: list[torch.Tensor] = []

    model.eval()
    with torch.inference_mode():
        for start in range(0, X.shape[0], step):
            batch_x = (
                X[start : start + step].detach().to(device=device, dtype=torch.float32)
            )
            if mean_t is not None and scale_t is not None:
                batch_x = (batch_x - mean_t) / scale_t
            outputs.append(model(batch_x).cpu())

    return torch.cat(outputs, dim=0) if outputs else torch.empty(0)
