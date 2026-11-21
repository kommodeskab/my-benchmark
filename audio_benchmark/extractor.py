"""Feature extraction logic using streaming memory-mapped representations."""

from __future__ import annotations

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
    SUPPORTED_POOLING_MODES,
    compute_chunk_size,
    pool_sequence_tensor,
    resolve_device,
    resolve_feature_dtype,
    resolve_torch_dtype,
)


def _close_memmap(mm: np.memmap | None) -> None:
    """Close the underlying mmap handle of a NumPy memmap if still open."""
    if mm is not None and getattr(mm, "_mmap", None) is not None:
        mm._mmap.close()


def _cleanup_temp_file(path_to_delete: Path) -> None:
    """Safely unlink a temporary memory-mapped file."""
    if path_to_delete.exists():
        try:
            path_to_delete.unlink()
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


def _validate_model_output(output: Any, batch_size: int) -> None:
    """Validate that model output is a non-empty list of 3D tensors with matching batch size."""
    if not isinstance(output, list):
        raise InvalidModelOutputError(
            f"Model must return a list of torch.Tensor, but returned {type(output).__name__}."
        )
    if len(output) == 0:
        raise InvalidModelOutputError(
            "Model must return a non-empty list of torch.Tensor."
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


def _resolve_mmap_paths(
    mmap_path: str | Path | None, num_reps: int
) -> tuple[list[Path], bool]:
    """Create or resolve target `.npy` paths for each representation tensor."""
    if mmap_path is None:
        paths: list[Path] = []
        for _ in range(num_reps):
            with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tmp:
                paths.append(Path(tmp.name))
        return paths, True

    mmap_base = Path(mmap_path)
    mmap_base.parent.mkdir(parents=True, exist_ok=True)
    if mmap_base.suffix == ".npy":
        return [
            mmap_base.parent / f"{mmap_base.stem}_{i}.npy" for i in range(num_reps)
        ], False

    mmap_base.mkdir(parents=True, exist_ok=True)
    return [mmap_base / f"representations_{i}.npy" for i in range(num_reps)], False


def _resize_memmap(
    mm: np.memmap,
    target_path: Path,
    cursor: int,
    total_samples: int,
    new_t: int,
    c_prime: int,
    np_dtype: np.dtype[Any],
) -> np.memmap:
    """Expand a 3D memmap along the temporal axis in bounded chunks."""
    old_t = mm.shape[1]
    mm.flush()
    resized_path = target_path.with_name(f"{target_path.name}.resize")
    new_mm: np.memmap | None = None
    try:
        new_mm = np.lib.format.open_memmap(
            resized_path,
            mode="w+",
            dtype=np_dtype,
            shape=(total_samples, new_t, c_prime),
        )

        chunk_size = compute_chunk_size(
            cursor, new_t * c_prime, np_dtype.itemsize, DEFAULT_CHUNK_BYTES
        )
        for start in range(0, cursor, chunk_size):
            end = min(start + chunk_size, cursor)
            new_mm[start:end, :old_t, :] = mm[start:end]
            new_mm[start:end, old_t:, :] = 0.0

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
        shape=(total_samples, new_t, c_prime),
    )


def extract_representations(
    model: torch.nn.Module,
    dataset: Dataset,
    batch_size: int = 16,
    device: str | torch.device = "auto",
    num_workers: int = 0,
    mmap_path: str | Path | None = None,
    show_progress: bool = True,
    dtype: str | torch.dtype | np.dtype[Any] = "float16",
    pooling: str | None = None,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Extract representations from a dataset using a PyTorch representation model.

    To support arbitrarily large datasets without host RAM exhaustion, representations
    are streamed directly into memory-mapped arrays on disk as each batch finishes.
    The model returns a list of representation tensors of shape (B, C_i, T_i) with
    sequence length last, which are transposed and returned as a list of memory-mapped
    tensors of shape (N, T_i, C_i) (or (N, C_i) when ``pooling`` is specified).

    Args:
        model: PyTorch module mapping audio (B, 1, T) to a list of representations (B, C_i, T_i).
        dataset: Dataset supplying audio samples and metadata.
        batch_size: Batch size for inference.
        device: Device to run inference on ('auto', 'cpu', 'cuda', etc.).
        num_workers: Number of workers for DataLoader.
        mmap_path: Optional explicit filesystem path or directory for the memory-mapped `.npy` files.
            If None, temporary files are automatically created and cleaned up.
        show_progress: Whether to display a tqdm progress bar during feature extraction.
        dtype: Storage dtype for extracted representations ('float16', 'float32', 'float64',
            or corresponding torch.dtype / numpy.dtype). Defaults to 'float16'.
        pooling: Optional temporal pooling mode ('mean', 'max', 'first', 'last') applied per batch
            before storing representations, reducing disk and memory usage to (N, C_i).

    Returns:
        tuple[list[torch.Tensor], list[dict[str, Any]]]:
            - representations: List of memory-mapped Tensors of shape (N, T_i, C_i) or (N, C_i).
            - metadata: List of metadata dicts of length N.

    Raises:
        InvalidModelError: If model is not a torch.nn.Module.
        InvalidModelOutputError: If model output is not a non-empty list of 3D torch.Tensor objects
            with shape (B, C', T') or if batch/channel dimensions mismatch.
        ValueError: If dtype or pooling is unsupported.
    """
    np_dtype = resolve_feature_dtype(dtype)
    torch_dtype = resolve_torch_dtype(np_dtype)
    if pooling is not None and pooling not in SUPPORTED_POOLING_MODES:
        raise ValueError(
            f"Unknown pooling method '{pooling}'. Choose from 'mean', 'max', 'first', 'last'."
        )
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
        num_workers=num_workers,
        collate_fn=collate_audio_batch,
    )

    metadata_list: list[dict[str, Any]] = []
    is_temp_mmap = False
    target_mmap_paths: list[Path] = []
    mms: list[np.memmap] = []
    t_primes: list[int] = []
    c_primes: list[int] = []
    cursor = 0

    progress_bar = tqdm(
        dataloader,
        desc="Extracting features",
        disable=not show_progress,
    )

    try:
        with torch.inference_mode():
            for audio_batch, meta_batch in progress_bar:
                audio_batch = audio_batch.to(target_device)
                output = model(audio_batch)
                batch_size_actual = audio_batch.shape[0]
                _validate_model_output(output, batch_size_actual)

                # Transpose (B, C_i, T_i) -> (B, T_i, C_i) for downstream tasks
                output = [rep.transpose(1, 2) for rep in output]

                if not mms:
                    target_mmap_paths, is_temp_mmap = _resolve_mmap_paths(
                        mmap_path, len(output)
                    )
                    for rep_idx, rep_tensor in enumerate(output):
                        t_init, c_init = rep_tensor.shape[1], rep_tensor.shape[2]
                        t_primes.append(t_init)
                        c_primes.append(c_init)
                        mm_shape = (
                            (total_samples, c_init)
                            if pooling is not None
                            else (total_samples, t_init, c_init)
                        )
                        mms.append(
                            np.lib.format.open_memmap(
                                target_mmap_paths[rep_idx],
                                mode="w+",
                                dtype=np_dtype,
                                shape=mm_shape,
                            )
                        )
                elif len(output) != len(mms):
                    raise InvalidModelOutputError(
                        f"Inconsistent number of representations returned across batches: "
                        f"expected {len(mms)}, got {len(output)}."
                    )

                max_audio_len = audio_batch.shape[-1]
                curr_ts = [rep.shape[1] for rep in output]
                for meta in meta_batch:
                    audio_len = meta.get("audio_length", max_audio_len)
                    if max_audio_len > 0 and audio_len < max_audio_len:
                        scale = audio_len / max_audio_len
                        rep_lengths = [
                            max(1, min(t, math.ceil(scale * t))) for t in curr_ts
                        ]
                    else:
                        rep_lengths = list(curr_ts)
                    meta["rep_lengths"] = rep_lengths
                    meta["rep_length"] = rep_lengths[0]

                end = cursor + batch_size_actual
                for rep_idx, rep_tensor in enumerate(output):
                    current_t, current_c = rep_tensor.shape[1], rep_tensor.shape[2]
                    c_prime = c_primes[rep_idx]
                    if current_c != c_prime:
                        raise InvalidModelOutputError(
                            f"Inconsistent feature dimension at representation index {rep_idx}: "
                            f"expected {c_prime}, got {current_c}."
                        )

                    if pooling is not None:
                        pooled_tensor = pool_sequence_tensor(rep_tensor, pooling)
                        mms[rep_idx][cursor:end] = (
                            pooled_tensor.detach()
                            .to(device="cpu", dtype=torch_dtype)
                            .numpy()
                        )
                        continue

                    if current_t > t_primes[rep_idx]:
                        mms[rep_idx] = _resize_memmap(
                            mm=mms[rep_idx],
                            target_path=target_mmap_paths[rep_idx],
                            cursor=cursor,
                            total_samples=total_samples,
                            new_t=current_t,
                            c_prime=c_prime,
                            np_dtype=np_dtype,
                        )
                        t_primes[rep_idx] = current_t

                    out_np = (
                        rep_tensor.detach().to(device="cpu", dtype=torch_dtype).numpy()
                    )
                    if current_t == t_primes[rep_idx]:
                        mms[rep_idx][cursor:end] = out_np
                    else:
                        mms[rep_idx][cursor:end, :current_t, :] = out_np
                        mms[rep_idx][cursor:end, current_t:, :] = 0.0

                cursor = end
                metadata_list.extend(meta_batch)
    except BaseException:
        for mm in mms:
            _close_memmap(mm)
        del mms
        if is_temp_mmap:
            for path in target_mmap_paths:
                _cleanup_temp_file(path)
        raise
    finally:
        model.train(prev_training_mode)

    for mm in mms:
        mm.flush()
        _close_memmap(mm)
    del mms

    _advise_dontneed(target_mmap_paths)

    representations_list: list[torch.Tensor] = []
    for target_path in target_mmap_paths:
        mm_read = np.lib.format.open_memmap(target_path, mode="c")
        rep_tensor = torch.from_numpy(mm_read)
        if is_temp_mmap:
            weakref.finalize(rep_tensor, _cleanup_temp_file, target_path)
        representations_list.append(rep_tensor)

    return representations_list, metadata_list
