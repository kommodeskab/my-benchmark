"""Waveform validation and signal-level evaluation metrics for generative audio tasks."""

import math
from collections.abc import Sequence
from typing import Any

import torch

from audio_benchmark.exceptions import InvalidDatasetError


def validate_waveform_tensor(waveform: Any, label: str = "waveform") -> torch.Tensor:
    """Validate that an object is a floating-point 2D waveform tensor of shape (1, T).

    Args:
        waveform: Candidate waveform object to validate.
        label: Descriptive name used in error messages. Defaults to ``"waveform"``.

    Returns:
        torch.Tensor: The validated waveform tensor, unchanged.

    Raises:
        InvalidDatasetError: If ``waveform`` is not a ``torch.Tensor``, does not have
            shape ``(1, T)`` with ``T > 0``, or does not have a floating-point dtype.
    """
    if not isinstance(waveform, torch.Tensor):
        raise InvalidDatasetError(
            f"{label} must be a torch.Tensor with shape (1, T), "
            f"got {type(waveform).__name__}."
        )
    if waveform.ndim != 2 or waveform.shape[0] != 1:
        raise InvalidDatasetError(
            f"{label} must have 2D shape (1, T), got shape {tuple(waveform.shape)}."
        )
    if waveform.shape[1] <= 0:
        raise InvalidDatasetError(
            f"{label} must have a positive sample count (T > 0), "
            f"got shape {tuple(waveform.shape)}."
        )
    if not waveform.is_floating_point():
        raise InvalidDatasetError(
            f"{label} must have a floating-point dtype, got {waveform.dtype}."
        )
    return waveform


def _validate_waveform_pair(
    target: Any,
    estimate: Any,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate target/estimate tensors and epsilon for SNR metric computation."""
    if not isinstance(target, torch.Tensor):
        raise TypeError(f"target must be a torch.Tensor, got {type(target).__name__}.")
    if not isinstance(estimate, torch.Tensor):
        raise TypeError(
            f"estimate must be a torch.Tensor, got {type(estimate).__name__}."
        )
    if target.shape != estimate.shape:
        raise ValueError(
            f"target and estimate must have the same shape, "
            f"got {tuple(target.shape)} and {tuple(estimate.shape)}."
        )
    if target.ndim == 0 or target.numel() == 0 or target.shape[-1] == 0:
        raise ValueError(
            f"target and estimate must be non-empty with a non-zero last dimension, "
            f"got shape {tuple(target.shape)}."
        )
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not (eps > 0)
        or math.isinf(eps)
    ):
        raise ValueError(f"eps must be a positive finite number, got {eps!r}.")
    return target.to(torch.float32), estimate.to(torch.float32)


def compute_snr(
    target: torch.Tensor,
    estimate: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute Signal-to-Noise Ratio (SNR) in dB along the last dimension.

    Args:
        target: Reference waveform tensor of shape ``(..., T)`` with ``T > 0``.
        estimate: Estimated waveform tensor matching the shape of ``target``.
        eps: Positive stability constant added to signal and noise powers.

    Returns:
        torch.Tensor: SNR values in dB with shape ``target.shape[:-1]``.

    Raises:
        TypeError: If ``target`` or ``estimate`` is not a ``torch.Tensor``.
        ValueError: If shapes do not match, tensors are empty or have zero last
            dimension, or ``eps`` is not a positive finite number.
    """
    t, e = _validate_waveform_pair(target, estimate, eps)
    signal_power = t.pow(2).sum(dim=-1)
    noise_power = (t - e).pow(2).sum(dim=-1)
    return 10.0 * torch.log10((signal_power + eps) / (noise_power + eps))


def compute_si_snr(
    target: torch.Tensor,
    estimate: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute Scale-Invariant Signal-to-Noise Ratio (SI-SNR) in dB along the last dimension.

    Args:
        target: Reference waveform tensor of shape ``(..., T)`` with ``T > 0``.
        estimate: Estimated waveform tensor matching the shape of ``target``.
        eps: Positive stability constant for division and logarithm stability.

    Returns:
        torch.Tensor: SI-SNR values in dB with shape ``target.shape[:-1]``.

    Raises:
        TypeError: If ``target`` or ``estimate`` is not a ``torch.Tensor``.
        ValueError: If shapes do not match, tensors are empty or have zero last
            dimension, or ``eps`` is not a positive finite number.
    """
    t, e = _validate_waveform_pair(target, estimate, eps)
    t = t - t.mean(dim=-1, keepdim=True)
    e = e - e.mean(dim=-1, keepdim=True)
    alpha = (e * t).sum(dim=-1, keepdim=True) / (
        t.pow(2).sum(dim=-1, keepdim=True) + eps
    )
    s_target = alpha * t
    e_noise = e - s_target
    return 10.0 * torch.log10(
        (s_target.pow(2).sum(dim=-1) + eps) / (e_noise.pow(2).sum(dim=-1) + eps)
    )


def compute_waveform_metrics(
    targets: Sequence[torch.Tensor],
    predictions: Sequence[torch.Tensor],
    eps: float = 1e-8,
) -> tuple[float, float]:
    """Compute mean per-clip SNR and SI-SNR across a sequence of waveform pairs.

    Args:
        targets: Non-empty sequence of reference waveforms, each of shape ``(1, T)``.
        predictions: Sequence of predicted waveforms matching ``targets`` in length
            and per-clip shapes.
        eps: Positive stability constant passed to SNR and SI-SNR computations.

    Returns:
        tuple[float, float]: ``(mean_snr, mean_si_snr)`` in dB as Python floats.

    Raises:
        TypeError: If any target or prediction is not a ``torch.Tensor``.
        ValueError: If ``targets`` is empty, sequence lengths differ, any tensor does
            not have 2D shape ``(1, T)`` with ``T > 0``, shapes in a pair differ, or
            ``eps`` is not a positive finite number.
    """
    if len(targets) == 0:
        raise ValueError("targets must not be empty.")
    if len(targets) != len(predictions):
        raise ValueError(
            f"targets and predictions must have the same length, "
            f"got {len(targets)} and {len(predictions)}."
        )

    snr_total = 0.0
    si_snr_total = 0.0
    for idx, (target, pred) in enumerate(zip(targets, predictions)):
        if not isinstance(target, torch.Tensor):
            raise TypeError(
                f"targets[{idx}] must be a torch.Tensor, got {type(target).__name__}."
            )
        if not isinstance(pred, torch.Tensor):
            raise TypeError(
                f"predictions[{idx}] must be a torch.Tensor, got {type(pred).__name__}."
            )
        if target.ndim != 2 or target.shape[0] != 1 or target.shape[1] <= 0:
            raise ValueError(
                f"targets[{idx}] must have 2D shape (1, T) with T > 0, "
                f"got shape {tuple(target.shape)}."
            )
        if pred.ndim != 2 or pred.shape[0] != 1 or pred.shape[1] <= 0:
            raise ValueError(
                f"predictions[{idx}] must have 2D shape (1, T) with T > 0, "
                f"got shape {tuple(pred.shape)}."
            )
        if target.shape != pred.shape:
            raise ValueError(
                f"targets[{idx}] and predictions[{idx}] must have matching shapes, "
                f"got {tuple(target.shape)} and {tuple(pred.shape)}."
            )
        snr_total += compute_snr(target, pred, eps=eps).item()
        si_snr_total += compute_si_snr(target, pred, eps=eps).item()

    count = len(targets)
    return float(snr_total / count), float(si_snr_total / count)
