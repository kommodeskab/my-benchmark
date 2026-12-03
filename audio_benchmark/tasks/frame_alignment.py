"""Alignment of representation frames to per-frame targets for frame-level tasks."""

from typing import Any

import torch
import torch.nn.functional as F

from audio_benchmark.exceptions import InvalidDatasetError


def parse_frame_targets(raw_target: Any, key_name: str) -> list[Any]:
    """Validate per-frame targets and return them as a list.

    Targets must be a non-empty 1D torch.Tensor or list, assumed equally spaced in time.

    Args:
        raw_target: Per-frame targets from sample metadata.
        key_name: Metadata key the targets came from, used in error messages.

    Returns:
        list[Any]: Target values.

    Raises:
        InvalidDatasetError: If raw_target is not a 1D torch.Tensor or list, or is empty.
    """
    if isinstance(raw_target, torch.Tensor):
        if raw_target.ndim != 1:
            raise InvalidDatasetError(
                f"Target tensor in '{key_name}' must be 1D (flat), got shape {tuple(raw_target.shape)}."
            )
        raw_target = raw_target.tolist()
    elif not isinstance(raw_target, list):
        raise InvalidDatasetError(
            f"Metadata key '{key_name}' must be a flat torch.Tensor or list, got {type(raw_target).__name__}."
        )

    if not raw_target:
        raise InvalidDatasetError(
            f"Target sequence in '{key_name}' must not be empty (K >= 1)."
        )
    return raw_target


def align_features_to_targets(
    representations: torch.Tensor,
    target_len: int,
) -> torch.Tensor:
    """Resample representation frames to the number of targets by linear interpolation.

    Args:
        representations: Feature tensor of shape (T', C).
        target_len: Number of target frames T (positive integer).

    Returns:
        torch.Tensor: Feature tensor of shape (T, C).

    Raises:
        TypeError: If representations is not a torch.Tensor.
        ValueError: If representations is not 2D or has no frames, or if target_len
            is not a positive integer.
    """
    if not isinstance(representations, torch.Tensor):
        raise TypeError(
            f"representations must be a torch.Tensor, got {type(representations).__name__}."
        )
    if representations.ndim != 2:
        raise ValueError(
            f"representations must have shape (T', C) with ndim=2, got shape {tuple(representations.shape)}."
        )
    if representations.shape[0] == 0:
        raise ValueError("representations cannot have temporal length 0.")
    if (
        isinstance(target_len, bool)
        or not isinstance(target_len, int)
        or target_len <= 0
    ):
        raise ValueError(f"target_len must be a positive integer, got {target_len!r}.")

    if representations.shape[0] == target_len:
        return representations

    x = representations.T.unsqueeze(0)
    return (
        F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        .squeeze(0)
        .T
    )


def build_frame_features(
    representations: torch.Tensor,
    metadata: list[dict[str, Any]],
    clips: list[tuple[int, int, list[bool] | None]],
    num_frames: int,
) -> torch.Tensor:
    """Align each clip's representations to its targets and stack the kept frames.

    Args:
        representations: Tensor of shape (N, T', C'), padded along T'.
        metadata: Metadata dict per clip; an optional 'rep_length' entry gives the
            number of valid (unpadded) frames.
        clips: One (clip_index, num_targets, keep_mask) tuple per clip to include.
            keep_mask selects which aligned frames to keep, or is None to keep all.
        num_frames: Total number of kept frames over all clips.

    Returns:
        torch.Tensor: Frame features of shape (num_frames, C').
    """
    # Filled in place instead of torch.cat to avoid doubling peak memory.
    X: torch.Tensor | None = None
    offset = 0
    for idx, target_len, keep in clips:
        clip_reps = representations[idx]
        if "rep_length" in metadata[idx]:
            clip_reps = clip_reps[: int(metadata[idx]["rep_length"])]
        aligned = align_features_to_targets(clip_reps, target_len=target_len)
        if keep is not None:
            aligned = aligned[
                torch.tensor(keep, dtype=torch.bool, device=aligned.device)
            ]
        if X is None:
            X = torch.empty(
                (num_frames, aligned.shape[-1]),
                dtype=aligned.dtype,
                device=aligned.device,
            )
        end = offset + aligned.shape[0]
        X[offset:end] = aligned
        offset = end

    assert X is not None
    return X
