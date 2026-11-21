"""Representation caching system using memory-mapped storage for scalable audio benchmarks."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audio_benchmark.utils import (
    DEFAULT_CHUNK_BYTES,
    compute_chunk_size,
    resolve_feature_dtype,
    resolve_torch_dtype,
)


def sanitize_filename(name: str) -> str:
    """Sanitize strings for safe filesystem usage."""
    return re.sub(r"[^\w\-.]", "_", name.strip())


class RepresentationCache:
    """Caches and retrieves representations for a (model_name, dataset_name) pair using memory-mapping.

    Storage structure:
    `cache_dir/<safe_model>/<safe_dataset>/`
        - `representations_0.npy`, `representations_1.npy`, ...: Memory-mapped NumPy arrays of shape (N, T_i, D_i).
        - `metadata.pt`: PyTorch serialized list of metadata dicts.
        - `manifest.json`: JSON metadata with shapes, dtypes, and configuration info.
    """

    def __init__(self, cache_dir: str | Path = ".benchmark_cache"):
        """Initialize the cache.

        Args:
            cache_dir: Directory where cached representations are stored.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, model_name: str, dataset_name: str) -> Path:
        """Get the directory path for a cached representation entry."""
        return (
            self.cache_dir
            / sanitize_filename(model_name)
            / sanitize_filename(dataset_name)
        )

    def get_memmap_path(
        self, model_name: str, dataset_name: str, representation_index: int = 0
    ) -> Path:
        """Get the filesystem path for a memory-mapped representation file at a given index.

        Args:
            model_name: Name of the representation learning model.
            dataset_name: Name of the dataset.
            representation_index: Index of the representation tensor in the list.

        Returns:
            Path: Path to the representations_{index}.npy file.
        """
        return (
            self.get_cache_path(model_name, dataset_name)
            / f"representations_{representation_index}.npy"
        )

    def get_metadata_path(self, model_name: str, dataset_name: str) -> Path:
        """Get the filesystem path for the serialized metadata file."""
        return self.get_cache_path(model_name, dataset_name) / "metadata.pt"

    def get_manifest_path(self, model_name: str, dataset_name: str) -> Path:
        """Get the filesystem path for the manifest JSON file."""
        return self.get_cache_path(model_name, dataset_name) / "manifest.json"

    def prepare_temp_dir(self, model_name: str, dataset_name: str) -> Path:
        """Create and return a clean temporary directory for staging a cache entry.

        Args:
            model_name: Name of the representation learning model.
            dataset_name: Name of the dataset.

        Returns:
            Path: Fresh temporary directory alongside the target cache entry path.
        """
        entry_dir = self.get_cache_path(model_name, dataset_name)
        temp_dir = entry_dir.with_name(f"{entry_dir.name}.tmp")
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
        return temp_dir

    def has(
        self,
        model_name: str,
        dataset_name: str,
        dtype: str | torch.dtype | np.dtype[Any] | None = None,
    ) -> bool:
        """Check if cached representations exist.

        Args:
            model_name: Name of the representation learning model.
            dataset_name: Name of the dataset.
            dtype: Optional expected storage dtype. If provided, returns True only if
                the cached manifest dtype matches.

        Returns:
            bool: True if complete cached representations exist.
        """
        expected_dtype: str | None = (
            resolve_feature_dtype(dtype).name if dtype is not None else None
        )

        metadata_file = self.get_metadata_path(model_name, dataset_name)
        manifest_file = self.get_manifest_path(model_name, dataset_name)
        if not (metadata_file.is_file() and manifest_file.is_file()):
            return False

        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            if not isinstance(manifest, dict):
                return False
            if expected_dtype is not None and manifest.get("dtype") != expected_dtype:
                return False
            num_reps = manifest.get("num_representations", 1)
            if (
                isinstance(num_reps, bool)
                or not isinstance(num_reps, int)
                or num_reps <= 0
            ):
                return False
            return all(
                self.get_memmap_path(model_name, dataset_name, i).is_file()
                for i in range(num_reps)
            )
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            return False

    def load_manifest(self, model_name: str, dataset_name: str) -> dict[str, Any]:
        """Load the manifest JSON dictionary for a cached representation entry.

        Args:
            model_name: Name of the representation learning model.
            dataset_name: Name of the dataset.

        Returns:
            dict[str, Any]: Manifest metadata dictionary.

        Raises:
            FileNotFoundError: If no cache manifest exists for the given model and dataset.
        """
        manifest_file = self.get_manifest_path(model_name, dataset_name)
        if not manifest_file.is_file():
            entry_dir = self.get_cache_path(model_name, dataset_name)
            raise FileNotFoundError(
                f"No cached manifest found for model='{model_name}' and dataset='{dataset_name}' at {entry_dir}"
            )
        with open(manifest_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_metadata(self, model_name: str, dataset_name: str) -> list[dict[str, Any]]:
        """Load the serialized metadata list for a cached representation entry.

        Args:
            model_name: Name of the representation learning model.
            dataset_name: Name of the dataset.

        Returns:
            list[dict[str, Any]]: List of sample metadata dicts.

        Raises:
            FileNotFoundError: If no metadata cache exists for the given model and dataset.
        """
        metadata_file = self.get_metadata_path(model_name, dataset_name)
        if not metadata_file.is_file():
            entry_dir = self.get_cache_path(model_name, dataset_name)
            raise FileNotFoundError(
                f"No cached metadata found for model='{model_name}' and dataset='{dataset_name}' at {entry_dir}"
            )
        return torch.load(metadata_file, weights_only=False)

    def load_representation(
        self,
        model_name: str,
        dataset_name: str,
        representation_index: int = 0,
    ) -> torch.Tensor:
        """Load a single cached representation tensor via memory-mapping.

        Args:
            model_name: Name of the representation learning model.
            dataset_name: Name of the dataset.
            representation_index: Index of the representation in the model's output list.

        Returns:
            torch.Tensor: Memory-mapped representation tensor.

        Raises:
            FileNotFoundError: If the requested representation memmap file does not exist.
        """
        memmap_file = self.get_memmap_path(
            model_name, dataset_name, representation_index
        )
        if not memmap_file.is_file():
            raise FileNotFoundError(
                f"No cached representation {representation_index} found for model='{model_name}' "
                f"and dataset='{dataset_name}' at {memmap_file}"
            )
        mm = np.lib.format.open_memmap(memmap_file, mode="c")
        return torch.from_numpy(mm)

    def load(
        self, model_name: str, dataset_name: str
    ) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
        """Load cached representations and metadata using memory-mapping.

        Args:
            model_name: Name of the representation learning model.
            dataset_name: Name of the dataset.

        Returns:
            tuple[list[torch.Tensor], list[dict[str, Any]]]:
                - representations: List of memory-mapped tensors of shape (N, T_i, D_i).
                - metadata: List of sample metadata dicts.

        Raises:
            FileNotFoundError: If no cache exists for the given model and dataset.
        """
        if not self.has(model_name, dataset_name):
            entry_dir = self.get_cache_path(model_name, dataset_name)
            raise FileNotFoundError(
                f"No cached representations found for model='{model_name}' and dataset='{dataset_name}' at {entry_dir}"
            )

        manifest = self.load_manifest(model_name, dataset_name)
        num_reps = int(manifest.get("num_representations", 1))
        representations = [
            self.load_representation(model_name, dataset_name, i)
            for i in range(num_reps)
        ]
        metadata = self.load_metadata(model_name, dataset_name)
        return representations, metadata

    def save(
        self,
        model_name: str,
        dataset_name: str,
        representations: list[torch.Tensor],
        metadata: list[dict[str, Any]],
        dtype: str | torch.dtype | np.dtype[Any] = "float16",
        pooling: str | None = None,
    ) -> Path:
        """Save representations and metadata to disk using memory-mapped format.

        Args:
            model_name: Name of the representation learning model.
            dataset_name: Name of the dataset.
            representations: List of tensors of shape (N, T_i, D_i) or (N, D_i).
            metadata: List of metadata dicts corresponding to each sample.
            dtype: Storage dtype for cached representations ('float16', 'float32', 'float64',
                or corresponding torch.dtype / numpy.dtype). Defaults to 'float16'.
            pooling: Optional pooling mode applied before caching (e.g. 'mean'), or None.

        Returns:
            Path: The directory path of the saved cache entry.

        Raises:
            TypeError: If representations is not a list.
            ValueError: If dtype is not a supported floating-point dtype.
        """
        np_dtype = resolve_feature_dtype(dtype)
        torch_dtype = resolve_torch_dtype(np_dtype)
        if not isinstance(representations, list):
            raise TypeError(
                f"Expected representations to be a list of torch.Tensor, got {type(representations).__name__}."
            )

        temp_dir = self.prepare_temp_dir(model_name, dataset_name)
        try:
            shapes: list[tuple[int, ...]] = []
            for i, rep in enumerate(representations):
                mmap_path = temp_dir / f"representations_{i}.npy"
                reps_shape = tuple(rep.shape)
                shapes.append(reps_shape)
                mm = np.lib.format.open_memmap(
                    mmap_path,
                    mode="w+",
                    dtype=np_dtype,
                    shape=reps_shape,
                )
                try:
                    num_samples = reps_shape[0] if reps_shape else 0
                    elements_per_sample = rep.numel() // max(1, num_samples)
                    chunk_size = compute_chunk_size(
                        num_samples,
                        elements_per_sample,
                        np_dtype.itemsize,
                        DEFAULT_CHUNK_BYTES,
                    )
                    for start in range(0, num_samples, chunk_size):
                        end = min(start + chunk_size, num_samples)
                        mm[start:end] = (
                            rep[start:end]
                            .detach()
                            .to(device="cpu", dtype=torch_dtype)
                            .numpy()
                        )
                    mm.flush()
                finally:
                    if getattr(mm, "_mmap", None) is not None:
                        mm._mmap.close()
                    del mm

            return self.commit_temp_dir(
                temp_dir=temp_dir,
                model_name=model_name,
                dataset_name=dataset_name,
                metadata=metadata,
                representations_shapes=shapes,
                dtype=np_dtype.name,
                pooling=pooling,
            )
        except BaseException:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
            raise

    def commit_temp_dir(
        self,
        temp_dir: Path,
        model_name: str,
        dataset_name: str,
        metadata: list[dict[str, Any]],
        representations_shapes: list[tuple[int, ...]],
        dtype: str | torch.dtype | np.dtype[Any] = "float16",
        pooling: str | None = None,
    ) -> Path:
        """Commit a prepared temp directory to the permanent cache entry directory.

        Args:
            temp_dir: Temporary directory containing the prepared memory-mapped files.
            model_name: Name of the representation model.
            dataset_name: Name of the dataset.
            metadata: List of metadata dictionaries.
            representations_shapes: List of shape tuples for each representation.
            dtype: Storage dtype of the prepared memory-mapped files. Defaults to 'float16'.
            pooling: Optional pooling mode applied to the cached tensors, or None.

        Returns:
            Path: Path to the committed entry directory.

        Raises:
            ValueError: If dtype is not a supported floating-point dtype.
        """
        dtype_name = resolve_feature_dtype(dtype).name
        entry_dir = self.get_cache_path(model_name, dataset_name)
        entry_dir.parent.mkdir(parents=True, exist_ok=True)

        torch.save(metadata, temp_dir / "metadata.pt")
        manifest = {
            "model_name": model_name,
            "dataset_name": dataset_name,
            "num_samples": (
                representations_shapes[0][0] if representations_shapes else 0
            ),
            "num_representations": len(representations_shapes),
            "shapes": [list(s) for s in representations_shapes],
            "dtype": dtype_name,
            "pooling": pooling,
            "storage_format": "memmap_npy",
        }
        with open(temp_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        if entry_dir.exists():
            shutil.rmtree(entry_dir)
        temp_dir.replace(entry_dir)
        return entry_dir

    def clear(
        self, model_name: str | None = None, dataset_name: str | None = None
    ) -> None:
        """Clear cache files.

        Args:
            model_name: If specified, clear only for this model.
            dataset_name: If specified (along with model_name), clear only this entry.
        """
        if model_name is not None and dataset_name is not None:
            target = self.get_cache_path(model_name, dataset_name)
            if target.exists():
                shutil.rmtree(target)
        elif model_name is not None:
            model_dir = self.cache_dir / sanitize_filename(model_name)
            if model_dir.exists():
                shutil.rmtree(model_dir)
        elif self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
