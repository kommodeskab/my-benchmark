"""Extraction of model representations into memory-mapped arrays on disk."""

import math
import os
import tempfile
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from audio_benchmark.dataset import collate_audio_batch, validate_dataset
from audio_benchmark.exceptions import InvalidModelError, InvalidModelOutputError
from audio_benchmark.utils import (
    DEFAULT_CHUNK_BYTES,
    compute_chunk_size,
    pool_sequence_tensor,
    resolve_device,
    resolve_feature_dtype,
    validate_pooling,
)


def _close_memmap(mm: np.memmap | None) -> None:
    """Close the underlying mmap handle of a NumPy memmap if still open."""
    if mm is not None and getattr(mm, "_mmap", None) is not None:
        mm._mmap.close()


def _cleanup_temp_file(path_to_delete: Path) -> None:
    """Delete a temporary memory-mapped file if it still exists."""
    try:
        path_to_delete.unlink(missing_ok=True)
    except OSError:
        pass


def _advise_dontneed(paths: list[Path]) -> None:
    """Hint the OS kernel to drop freshly written memmap pages from the page cache."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    for target_path in paths:
        try:
            with open(target_path, "rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _validate_model_output(
    output: Any, batch_size: int, expected_feature_dims: list[int] | None
) -> None:
    """Check that the model returned a non-empty list of (B, C_i, T_i) tensors.

    ``expected_feature_dims`` holds the feature dimensions C_i seen in the first batch, or
    None for the first batch. Later batches must return the same number of
    representations with the same feature dimensions.
    """
    if not isinstance(output, list):
        raise InvalidModelOutputError(
            f"Model must return a list of torch.Tensor, but returned {type(output).__name__}."
        )
    if len(output) == 0:
        raise InvalidModelOutputError(
            "Model must return a non-empty list of torch.Tensor."
        )
    if expected_feature_dims is not None and len(output) != len(expected_feature_dims):
        raise InvalidModelOutputError(
            f"Inconsistent number of representations returned across batches: "
            f"expected {len(expected_feature_dims)}, got {len(output)}."
        )
    for rep_idx, rep_tensor in enumerate(output):
        if not isinstance(rep_tensor, torch.Tensor):
            raise InvalidModelOutputError(
                f"Representation at index {rep_idx} must be a torch.Tensor, "
                f"but got {type(rep_tensor).__name__}."
            )
        if rep_tensor.ndim != 3:
            raise InvalidModelOutputError(
                f"Representation at index {rep_idx} must be 3-dimensional with shape (B, C', T'), "
                f"got shape {tuple(rep_tensor.shape)} (batch_size={batch_size})."
            )
        if rep_tensor.shape[0] != batch_size:
            raise InvalidModelOutputError(
                f"Representation at index {rep_idx} batch dimension ({rep_tensor.shape[0]}) does not match "
                f"input batch size ({batch_size})."
            )
        if rep_tensor.shape[1] == 0 or rep_tensor.shape[2] == 0:
            raise InvalidModelOutputError(
                f"Representation at index {rep_idx} must have non-zero feature and temporal dimensions, "
                f"got shape {tuple(rep_tensor.shape)}."
            )
        if (
            expected_feature_dims is not None
            and rep_tensor.shape[1] != expected_feature_dims[rep_idx]
        ):
            raise InvalidModelOutputError(
                f"Inconsistent feature dimension at representation index {rep_idx}: "
                f"expected {expected_feature_dims[rep_idx]}, got {rep_tensor.shape[1]}."
            )


def _create_mmap_paths(mmap_dir: str | Path | None, num_reps: int) -> list[Path]:
    """Return one `.npy` path per representation, using temporary files if mmap_dir is None."""
    if mmap_dir is None:
        paths: list[Path] = []
        for _ in range(num_reps):
            with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tmp:
                paths.append(Path(tmp.name))
        return paths

    mmap_dir = Path(mmap_dir)
    mmap_dir.mkdir(parents=True, exist_ok=True)
    return [mmap_dir / f"representations_{i}.npy" for i in range(num_reps)]


def _resize_memmap(
    mm: np.memmap,
    target_path: Path,
    cursor: int,
    total_samples: int,
    new_t: int,
    feature_dim: int,
    np_dtype: np.dtype[Any],
) -> np.memmap:
    """Grow a 3D memmap along the time axis, copying the first ``cursor`` rows in chunks.

    The new file is zero-initialized, so the added time steps act as zero padding.
    """
    old_t = mm.shape[1]
    mm.flush()
    resized_path = target_path.with_name(f"{target_path.name}.resize")
    new_mm: np.memmap | None = None
    try:
        new_mm = np.lib.format.open_memmap(
            resized_path,
            mode="w+",
            dtype=np_dtype,
            shape=(total_samples, new_t, feature_dim),
        )

        chunk_size = compute_chunk_size(
            cursor, new_t * feature_dim, np_dtype.itemsize, DEFAULT_CHUNK_BYTES
        )
        for start in range(0, cursor, chunk_size):
            end = min(start + chunk_size, cursor)
            new_mm[start:end, :old_t, :] = mm[start:end]

        new_mm.flush()
        # Close underlying mmap handles before replace for cross-platform safety (e.g. Windows).
        _close_memmap(mm)
        _close_memmap(new_mm)
        del mm, new_mm
        new_mm = None
        resized_path.replace(target_path)
    except BaseException:
        _close_memmap(new_mm)
        _cleanup_temp_file(resized_path)
        raise
    return np.lib.format.open_memmap(
        target_path,
        mode="r+",
        dtype=np_dtype,
        shape=(total_samples, new_t, feature_dim),
    )


def extract_representations(
    model: torch.nn.Module,
    dataset: Dataset,
    batch_size: int = 16,
    device: str | torch.device = "auto",
    mmap_dir: str | Path | None = None,
    show_progress: bool = True,
    dtype: str = "float16",
    pooling: str | None = None,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Extract model representations for every sample of a dataset.

    Representations are streamed batch by batch into memory-mapped ``.npy`` files, so the
    dataset does not have to fit in RAM. The model must return a list of tensors of shape
    (B, C_i, T_i); each is stored as (N, T_i, C_i), or as (N, C_i) if ``pooling`` is set.
    Sequences shorter than the longest one are zero-padded along time.

    Each returned metadata dict is the sample's metadata plus ``audio_length`` (number of
    audio samples in the batch input) and ``rep_lengths`` (number of valid frames per
    representation).

    Args:
        model: Module mapping audio of shape (B, 1, T) to a list of tensors (B, C_i, T_i).
            It is moved to ``device`` and left there; its training mode is restored.
        dataset: Dataset returning dicts with 'waveform', 'sample_rate' and 'metadata'.
        batch_size: Batch size for inference.
        device: Device to run inference on ('auto', 'cpu', 'cuda', ...).
        mmap_dir: Directory for the ``representations_<i>.npy`` files. If None, temporary
            files are used and deleted once the returned tensors are garbage collected.
        show_progress: Whether to display a progress bar.
        dtype: Storage dtype: 'float16', 'float32' or 'float64'.
        pooling: Optional temporal pooling ('mean', 'max', 'first', 'last') applied per batch.

    Returns:
        tuple[list[torch.Tensor], list[dict[str, Any]]]: Memory-mapped representations, one
            per model output, and the per-sample metadata (length N).

    Raises:
        InvalidModelError: If model is not a torch.nn.Module.
        InvalidModelOutputError: If the model output is not a non-empty list of
            (B, C_i, T_i) tensors, or is inconsistent across batches.
        InvalidDatasetError: If the dataset is invalid.
        ValueError: If dtype or pooling is unsupported.
    """
    np_dtype = resolve_feature_dtype(dtype)
    torch_dtype = getattr(torch, np_dtype.name)
    if pooling is not None:
        validate_pooling(pooling)
    if not isinstance(model, torch.nn.Module):
        raise InvalidModelError(
            f"Expected model to be an instance of torch.nn.Module, got {type(model).__name__}."
        )

    validate_dataset(dataset)
    total_samples = len(dataset)

    target_device = resolve_device(device)
    if show_progress:
        print(f"Extracting representations on device: {target_device}")
    model = model.to(target_device)
    prev_training_mode = model.training
    model.eval()

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_audio_batch,
    )

    metadata_list: list[dict[str, Any]] = []
    mmap_paths: list[Path] = []
    mms: list[np.memmap] = []
    time_dims: list[int] = []
    feature_dims: list[int] | None = None
    cursor = 0

    try:
        with torch.inference_mode():
            for audio_batch, meta_batch in tqdm(
                dataloader, desc="Extracting features", disable=not show_progress
            ):
                audio_batch = audio_batch.to(target_device)
                output = model(audio_batch)
                _validate_model_output(output, audio_batch.shape[0], feature_dims)
                output = [rep.transpose(1, 2) for rep in output]

                if feature_dims is None:
                    feature_dims = [rep.shape[2] for rep in output]
                    time_dims = [rep.shape[1] for rep in output]
                    mmap_paths = _create_mmap_paths(mmap_dir, len(output))
                    for path, t, c in zip(mmap_paths, time_dims, feature_dims):
                        shape = (
                            (total_samples, c)
                            if pooling is not None
                            else (total_samples, t, c)
                        )
                        mms.append(
                            np.lib.format.open_memmap(
                                path, mode="w+", dtype=np_dtype, shape=shape
                            )
                        )

                # Valid frames are estimated from the fraction of the padded batch input
                # that is real audio, since the model only sees the padded batch.
                max_audio_len = audio_batch.shape[-1]
                batch_time_dims = [rep.shape[1] for rep in output]
                for meta in meta_batch:
                    audio_len = meta["audio_length"]
                    if audio_len < max_audio_len:
                        scale = audio_len / max_audio_len
                        meta["rep_lengths"] = [
                            max(1, min(t, math.ceil(scale * t)))
                            for t in batch_time_dims
                        ]
                    else:
                        meta["rep_lengths"] = list(batch_time_dims)

                end = cursor + audio_batch.shape[0]
                for rep_idx, rep in enumerate(output):
                    if pooling is not None:
                        rep = pool_sequence_tensor(rep, pooling)
                        mms[rep_idx][cursor:end] = (
                            rep.detach().to(device="cpu", dtype=torch_dtype).numpy()
                        )
                        continue

                    if rep.shape[1] > time_dims[rep_idx]:
                        mms[rep_idx] = _resize_memmap(
                            mm=mms[rep_idx],
                            target_path=mmap_paths[rep_idx],
                            cursor=cursor,
                            total_samples=total_samples,
                            new_t=rep.shape[1],
                            feature_dim=feature_dims[rep_idx],
                            np_dtype=np_dtype,
                        )
                        time_dims[rep_idx] = rep.shape[1]

                    # Shorter sequences leave the zero-initialized tail as padding.
                    mms[rep_idx][cursor:end, : rep.shape[1]] = (
                        rep.detach().to(device="cpu", dtype=torch_dtype).numpy()
                    )

                cursor = end
                metadata_list.extend(meta_batch)
    except BaseException:
        for mm in mms:
            _close_memmap(mm)
        del mms
        if mmap_dir is None:
            for path in mmap_paths:
                _cleanup_temp_file(path)
        raise
    finally:
        model.train(prev_training_mode)

    for mm in mms:
        mm.flush()
        _close_memmap(mm)
    del mms

    _advise_dontneed(mmap_paths)

    representations: list[torch.Tensor] = []
    for path in mmap_paths:
        rep_tensor = torch.from_numpy(np.lib.format.open_memmap(path, mode="c"))
        if mmap_dir is None:
            weakref.finalize(rep_tensor, _cleanup_temp_file, path)
        representations.append(rep_tensor)

    return representations, metadata_list
