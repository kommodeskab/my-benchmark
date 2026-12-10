"""Waveform probes for reconstructing raw audio waveforms from representations."""

import math
from abc import ABC, abstractmethod
from functools import partial
from typing import Any, Self

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from audio_benchmark.utils import PositionalEncoding, resolve_device


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _resample_representation(rep: torch.Tensor, target_frames: int) -> torch.Tensor:
    """Resample a 2D representation sequence (T', C') to ``target_frames`` in float32.

    Args:
        rep: Representation tensor of shape (T', C').
        target_frames: Desired number of temporal frames.

    Returns:
        torch.Tensor: Float32 representation tensor of shape (target_frames, C').
    """
    rep_f32 = rep.to(torch.float32)
    if rep_f32.shape[0] == target_frames:
        return rep_f32
    return (
        F.interpolate(
            rep_f32.transpose(0, 1).unsqueeze(0),
            size=target_frames,
            mode="linear",
            align_corners=False,
        )
        .squeeze(0)
        .transpose(0, 1)
    )


def _collate_waveform_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate variable-length representations and target waveforms into a padded batch.

    Each representation is linearly resampled to ``ceil(T_i / stride)`` frames so the
    transposed-convolution decoder produces at least ``T_i`` samples.

    Args:
        batch: List of ``(rep, target)`` pairs with shapes ``(T'_i, C')`` and ``(1, T_i)``.
        stride: Decoder upsampling stride in audio samples per frame.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            - padded_reps: Float32 tensor of shape ``(B, max_L, C')``.
            - src_key_padding_mask: Bool tensor of shape ``(B, max_L)``, True for padded frames.
            - padded_targets: Float32 tensor of shape ``(B, max_T)``.
            - target_lengths: Long tensor of shape ``(B,)`` with original lengths ``T_i``.
    """
    resampled_reps: list[torch.Tensor] = []
    target_1d: list[torch.Tensor] = []
    for rep, target in batch:
        t_len = target.shape[-1]
        n_frames = math.ceil(t_len / stride)
        resampled_reps.append(_resample_representation(rep, n_frames))
        target_1d.append(target.squeeze(0).to(torch.float32))

    padded_reps = nn.utils.rnn.pad_sequence(resampled_reps, batch_first=True)
    rep_lengths = torch.tensor([r.shape[0] for r in resampled_reps], dtype=torch.long)
    src_key_padding_mask = torch.arange(padded_reps.shape[1]).unsqueeze(
        0
    ) >= rep_lengths.unsqueeze(1)

    padded_targets = nn.utils.rnn.pad_sequence(target_1d, batch_first=True)
    target_lengths = torch.tensor([t.shape[0] for t in target_1d], dtype=torch.long)
    return padded_reps, src_key_padding_mask, padded_targets, target_lengths


def _masked_snr_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    lengths: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute negative mean SNR (in dB) over unpadded sample positions.

    Args:
        preds: Predicted waveforms of shape ``(B, L_out)`` with ``L_out >= max_T``.
        targets: Target waveforms of shape ``(B, max_T)``.
        lengths: Valid sample lengths of shape ``(B,)``.
        eps: Small constant for numerical stability.

    Returns:
        torch.Tensor: Scalar mean negative SNR loss.
    """
    preds_trimmed = preds[:, : targets.shape[1]]
    mask = (
        torch.arange(targets.shape[1], device=preds.device).unsqueeze(0)
        < lengths.unsqueeze(1)
    ).to(preds.dtype)
    signal_power = (targets * mask).pow(2).sum(dim=-1)
    noise_power = ((targets - preds_trimmed) * mask).pow(2).sum(dim=-1)
    snr = 10.0 * torch.log10((signal_power + eps) / (noise_power + eps))
    return -snr.mean()


class BaseWaveformProbe(ABC):
    """Abstract base class for downstream probes that reconstruct audio waveforms."""

    @abstractmethod
    def fit(self, X: list[torch.Tensor], targets: list[torch.Tensor]) -> Self:
        """Fit the probe on representation sequences and target waveforms.

        Args:
            X: List of 2D representation tensors of shape ``(T'_i, C')``.
            targets: List of 2D target waveform tensors of shape ``(1, T_i)``.

        Returns:
            Self: The fitted probe instance.
        """

    @abstractmethod
    def predict(
        self,
        X: list[torch.Tensor],
        target_lengths: list[int],
    ) -> list[torch.Tensor]:
        """Predict waveforms of the requested sample lengths from representations.

        Args:
            X: List of 2D representation tensors of shape ``(T'_i, C')``.
            target_lengths: Target waveform lengths ``T_i`` in samples, one per clip.

        Returns:
            list[torch.Tensor]: Predicted 2D waveform tensors of shape ``(1, T_i)``.
        """


class _TorchTransformerWaveformDecoder(nn.Module):
    """Transformer encoder followed by a 1D transposed convolution upsampler."""

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        stride: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        padding = (kernel_size - stride) // 2
        self.input_proj: nn.Module = (
            nn.Linear(in_dim, d_model) if in_dim != d_model else nn.Identity()
        )
        self.pos_encoder = PositionalEncoding(d_model=d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.deconv = nn.ConvTranspose1d(
            d_model,
            1,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.pos_encoder(self.input_proj(x))
        mask_arg = (
            src_key_padding_mask
            if (src_key_padding_mask is not None and src_key_padding_mask.any())
            else None
        )
        h = self.encoder(h, src_key_padding_mask=mask_arg)
        if mask_arg is not None:
            # Zero padded frames so overlapping ConvTranspose1d kernels cannot read them.
            h = h.masked_fill(mask_arg.unsqueeze(-1), 0.0)
        return self.deconv(h.transpose(1, 2))


class TransformerWaveformProbe(BaseWaveformProbe):
    """Non-causal Transformer + ConvTranspose1d probe trained with masked SNR loss.

    Representations are linearly resampled to match the decoder's frame rate
    ``ceil(T_i / stride)``, contextualized by a Transformer encoder, and upsampled
    back to raw waveform samples with a 1D transposed convolution.
    """

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        stride: int = 320,
        kernel_size: int = 640,
        epochs: int = 25,
        batch_size: int = 16,
        lr: float = 1e-3,
        seed: int = 42,
        device: str | torch.device = "auto",
        show_progress: bool = True,
    ) -> None:
        """Initialize the Transformer waveform probe.

        Args:
            d_model: Hidden dimension of the Transformer encoder (divisible by ``nhead``).
            nhead: Number of attention heads.
            num_layers: Number of Transformer encoder layers.
            dim_feedforward: Hidden dimension of the feedforward layers.
            dropout: Dropout probability in ``[0.0, 1.0)``.
            stride: Upsampling stride in audio samples per frame.
            kernel_size: Transposed-convolution kernel size (``>= stride`` and
                ``kernel_size - stride`` even).
            epochs: Number of training epochs.
            batch_size: Mini-batch size for training and prediction.
            lr: Adam optimizer learning rate.
            seed: Seed for the global torch RNG, set at the start of ``fit``.
            device: Device to run on ('auto', 'cpu', 'cuda', ...).
            show_progress: Whether to display a tqdm progress bar during training.

        Raises:
            TypeError: If parameter types are invalid (including booleans passed as ints).
            ValueError: If parameter values are out of their valid ranges or incompatible.
        """
        self.d_model = _validate_positive_int(d_model, "d_model")
        self.nhead = _validate_positive_int(nhead, "nhead")
        self.num_layers = _validate_positive_int(num_layers, "num_layers")
        self.dim_feedforward = _validate_positive_int(
            dim_feedforward, "dim_feedforward"
        )
        self.stride = _validate_positive_int(stride, "stride")
        self.kernel_size = _validate_positive_int(kernel_size, "kernel_size")
        self.epochs = _validate_positive_int(epochs, "epochs")
        self.batch_size = _validate_positive_int(batch_size, "batch_size")

        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})."
            )
        if self.kernel_size < self.stride:
            raise ValueError(
                f"kernel_size ({self.kernel_size}) must be >= stride ({self.stride})."
            )
        if (self.kernel_size - self.stride) % 2 != 0:
            raise ValueError(
                f"kernel_size - stride ({self.kernel_size - self.stride}) must be even."
            )

        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError(f"dropout must be a float, got {dropout!r}.")
        dropout_f = float(dropout)
        if not (0.0 <= dropout_f < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout!r}.")
        self.dropout = dropout_f

        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise TypeError(f"lr must be a float, got {lr!r}.")
        lr_f = float(lr)
        if not (math.isfinite(lr_f) and lr_f > 0.0):
            raise ValueError(f"lr must be a finite positive number, got {lr!r}.")
        self.lr = lr_f

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an integer, got {seed!r}.")
        self.seed = seed

        if not isinstance(show_progress, bool):
            raise TypeError(
                f"show_progress must be a boolean, got {type(show_progress).__name__}."
            )
        self.show_progress = show_progress

        self.device = resolve_device(device)
        self.model: _TorchTransformerWaveformDecoder | None = None
        self.in_dim: int | None = None

    def fit(self, X: list[torch.Tensor], targets: list[torch.Tensor]) -> Self:
        """Fit the Transformer waveform probe on representations and target waveforms.

        Args:
            X: List of 2D representation tensors of shape ``(T'_i, C')``.
            targets: List of 2D floating-point waveform tensors of shape ``(1, T_i)``.

        Returns:
            Self: The fitted probe instance.

        Raises:
            TypeError: If any element of ``X`` or ``targets`` is not a ``torch.Tensor``.
            ValueError: If inputs are empty, mismatched in length, have invalid shapes
                or feature dimensions, or target waveforms are not floating-point.
        """
        if not X:
            raise ValueError("Cannot fit TransformerWaveformProbe on empty input.")
        if len(X) != len(targets):
            raise ValueError(
                f"Length mismatch: {len(X)} representations vs {len(targets)} target waveforms."
            )

        first = X[0]
        if not isinstance(first, torch.Tensor):
            raise TypeError(
                f"Representation at index 0 must be a torch.Tensor, got {type(first).__name__}."
            )
        if first.ndim != 2 or first.shape[0] <= 0 or first.shape[1] <= 0:
            raise ValueError(
                f"Representation at index 0 must be a 2D tensor with shape (T', C') "
                f"where T' > 0 and C' > 0, got {tuple(first.shape)}."
            )
        in_dim = int(first.shape[1])

        for idx, (x, y) in enumerate(zip(X, targets, strict=True)):
            if not isinstance(x, torch.Tensor):
                raise TypeError(
                    f"Representation at index {idx} must be a torch.Tensor, got {type(x).__name__}."
                )
            if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] != in_dim:
                raise ValueError(
                    f"Representation at index {idx} must be a 2D tensor with shape "
                    f"(T', {in_dim}) and T' > 0, got {tuple(x.shape)}."
                )
            if not isinstance(y, torch.Tensor):
                raise TypeError(
                    f"Target waveform at index {idx} must be a torch.Tensor, got {type(y).__name__}."
                )
            if not torch.is_floating_point(y):
                raise ValueError(
                    f"Target waveform at index {idx} must be a floating-point tensor, "
                    f"got dtype {y.dtype}."
                )
            if y.ndim != 2 or y.shape[0] != 1 or y.shape[1] <= 0:
                raise ValueError(
                    f"Target waveform at index {idx} must have shape (1, T) with T > 0, "
                    f"got {tuple(y.shape)}."
                )

        torch.manual_seed(self.seed)
        self.in_dim = in_dim
        self.model = _TorchTransformerWaveformDecoder(
            in_dim=in_dim,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            stride=self.stride,
            kernel_size=self.kernel_size,
        ).to(self.device)

        pairs = list(zip(X, targets, strict=True))
        loader = DataLoader(
            pairs,  # type: ignore[arg-type]
            batch_size=min(self.batch_size, len(pairs)),
            shuffle=True,
            collate_fn=partial(_collate_waveform_batch, stride=self.stride),
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        pbar = tqdm(
            range(self.epochs),
            desc="Training Transformer Waveform Probe",
            disable=not self.show_progress,
            leave=False,
        )
        for _ in pbar:
            total_loss = 0.0
            for (
                batch_reps,
                src_key_padding_mask,
                batch_targets,
                target_lengths,
            ) in loader:
                optimizer.zero_grad()
                preds = self.model(
                    batch_reps.to(self.device),
                    src_key_padding_mask=src_key_padding_mask.to(self.device),
                ).squeeze(1)
                loss = _masked_snr_loss(
                    preds,
                    batch_targets.to(self.device),
                    target_lengths.to(self.device),
                )
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
            pbar.set_postfix(loss=f"{total_loss / max(1, len(loader)):.4f}")

        return self

    def predict(
        self,
        X: list[torch.Tensor],
        target_lengths: list[int],
    ) -> list[torch.Tensor]:
        """Reconstruct waveforms of the requested lengths from representation sequences.

        Args:
            X: List of 2D representation tensors of shape ``(T'_i, C')``.
            target_lengths: Positive integer target waveform lengths ``T_i`` in samples.

        Returns:
            list[torch.Tensor]: Predicted float32 CPU waveforms of shape ``(1, T_i)``.

        Raises:
            RuntimeError: If the probe has not been fitted yet.
            TypeError: If representations or target lengths have invalid types.
            ValueError: If lengths mismatch, representations have wrong shape/feature dim,
                or target lengths are not positive.
        """
        if self.model is None or self.in_dim is None:
            raise RuntimeError("TransformerWaveformProbe has not been fitted yet.")
        if len(X) != len(target_lengths):
            raise ValueError(
                f"Length mismatch: {len(X)} representations vs {len(target_lengths)} target lengths."
            )

        for idx, (x, t_len) in enumerate(zip(X, target_lengths, strict=True)):
            if not isinstance(x, torch.Tensor):
                raise TypeError(
                    f"Representation at index {idx} must be a torch.Tensor, got {type(x).__name__}."
                )
            if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] != self.in_dim:
                raise ValueError(
                    f"Representation at index {idx} must be a 2D tensor with shape "
                    f"(T', {self.in_dim}) and T' > 0, got {tuple(x.shape)}."
                )
            if isinstance(t_len, bool) or not isinstance(t_len, int):
                raise TypeError(
                    f"target_lengths[{idx}] must be an integer, got {t_len!r}."
                )
            if t_len <= 0:
                raise ValueError(
                    f"target_lengths[{idx}] must be a positive integer, got {t_len!r}."
                )

        if not X:
            return []

        self.model.eval()
        outputs: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(X), self.batch_size):
                batch_reps = X[start : start + self.batch_size]
                batch_lengths = target_lengths[start : start + self.batch_size]
                resampled = [
                    _resample_representation(rep, math.ceil(t_len / self.stride))
                    for rep, t_len in zip(batch_reps, batch_lengths, strict=True)
                ]
                padded_reps = nn.utils.rnn.pad_sequence(resampled, batch_first=True)
                rep_lengths = torch.tensor(
                    [r.shape[0] for r in resampled], dtype=torch.long
                )
                src_key_padding_mask = torch.arange(padded_reps.shape[1]).unsqueeze(
                    0
                ) >= rep_lengths.unsqueeze(1)
                pred_batch = self.model(
                    padded_reps.to(self.device),
                    src_key_padding_mask=src_key_padding_mask.to(self.device),
                )
                for j, t_len in enumerate(batch_lengths):
                    outputs.append(pred_batch[j, :, :t_len].to(torch.float32).cpu())
        return outputs
