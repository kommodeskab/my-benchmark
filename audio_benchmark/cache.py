"""On-disk cache of extracted representations stored as memory-mapped NumPy arrays."""

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _sanitize_filename(name: str) -> str:
    """Replace characters that are unsafe in file names with underscores."""
    return re.sub(r"[^\w\-.]", "_", name)


class RepresentationCache:
    """Cache of representations for (model_name, dataset_name) pairs.

    Each entry is stored in ``cache_dir/<model_name>/<dataset_name>/`` and contains:
        - ``representations_<i>.npy``: Memory-mapped array of shape (N, T_i, C_i) or (N, C_i).
        - ``metadata.pt``: List of per-sample metadata dicts.
        - ``manifest.json``: Shapes, dtype, pooling mode and sample count of the entry.

    Args:
        cache_dir: Root directory of the cache. Created when the first entry is written.
    """

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)

    def entry_dir(self, model_name: str, dataset_name: str) -> Path:
        """Return the directory of a cache entry.

        Args:
            model_name: Name of the representation model.
            dataset_name: Name of the dataset split.

        Returns:
            Path: Directory of the entry (it may not exist).
        """
        return (
            self.cache_dir
            / _sanitize_filename(model_name)
            / _sanitize_filename(dataset_name)
        )

    def _representation_path(
        self, model_name: str, dataset_name: str, representation_index: int
    ) -> Path:
        return (
            self.entry_dir(model_name, dataset_name)
            / f"representations_{representation_index}.npy"
        )

    def prepare_temp_dir(self, model_name: str, dataset_name: str) -> Path:
        """Create an empty staging directory next to the target entry directory.

        Args:
            model_name: Name of the representation model.
            dataset_name: Name of the dataset split.

        Returns:
            Path: Empty temporary directory to write the entry's files into.
        """
        entry_dir = self.entry_dir(model_name, dataset_name)
        temp_dir = entry_dir.with_name(f"{entry_dir.name}.tmp")
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True)
        return temp_dir

    def commit_temp_dir(
        self,
        temp_dir: Path,
        model_name: str,
        dataset_name: str,
        metadata: list[dict[str, Any]],
        representations_shapes: list[tuple[int, ...]],
        dtype: str,
        pooling: str | None,
    ) -> Path:
        """Write metadata and manifest into a staging directory and move it into place.

        Args:
            temp_dir: Staging directory containing ``representations_<i>.npy`` files.
            model_name: Name of the representation model.
            dataset_name: Name of the dataset split.
            metadata: Per-sample metadata dicts.
            representations_shapes: Shape of each representation array.
            dtype: Storage dtype name of the arrays ('float16', 'float32' or 'float64').
            pooling: Pooling mode applied before storing, or None for unpooled sequences.

        Returns:
            Path: Directory of the committed entry.
        """
        torch.save(metadata, temp_dir / "metadata.pt")
        manifest = {
            "model_name": model_name,
            "dataset_name": dataset_name,
            "num_samples": representations_shapes[0][0],
            "num_representations": len(representations_shapes),
            "shapes": [list(s) for s in representations_shapes],
            "dtype": dtype,
            "pooling": pooling,
        }
        with open(temp_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        entry_dir = self.entry_dir(model_name, dataset_name)
        if entry_dir.exists():
            shutil.rmtree(entry_dir)
        temp_dir.replace(entry_dir)
        return entry_dir

    def has(
        self,
        model_name: str,
        dataset_name: str,
        dtype: str,
        pooling: str | None,
        num_samples: int,
    ) -> bool:
        """Check whether a complete entry with the given configuration exists.

        Args:
            model_name: Name of the representation model.
            dataset_name: Name of the dataset split.
            dtype: Required storage dtype name.
            pooling: Required pooling mode, or None for unpooled sequences.
            num_samples: Required number of samples.

        Returns:
            bool: True if the entry exists and matches dtype, pooling and sample count.
        """
        entry_dir = self.entry_dir(model_name, dataset_name)
        manifest_file = entry_dir / "manifest.json"
        if not (manifest_file.is_file() and (entry_dir / "metadata.pt").is_file()):
            return False
        manifest = self.load_manifest(model_name, dataset_name)
        return (
            manifest.get("dtype") == dtype
            and manifest.get("pooling") == pooling
            and manifest.get("num_samples") == num_samples
            and all(
                self._representation_path(model_name, dataset_name, i).is_file()
                for i in range(manifest["num_representations"])
            )
        )

    def load_manifest(self, model_name: str, dataset_name: str) -> dict[str, Any]:
        """Load the manifest of a cache entry.

        Args:
            model_name: Name of the representation model.
            dataset_name: Name of the dataset split.

        Returns:
            dict[str, Any]: Manifest contents.
        """
        manifest_file = self.entry_dir(model_name, dataset_name) / "manifest.json"
        with open(manifest_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_metadata(self, model_name: str, dataset_name: str) -> list[dict[str, Any]]:
        """Load the per-sample metadata of a cache entry.

        Args:
            model_name: Name of the representation model.
            dataset_name: Name of the dataset split.

        Returns:
            list[dict[str, Any]]: Per-sample metadata dicts.
        """
        metadata_file = self.entry_dir(model_name, dataset_name) / "metadata.pt"
        return torch.load(metadata_file, weights_only=False)

    def load_representation(
        self, model_name: str, dataset_name: str, representation_index: int
    ) -> torch.Tensor:
        """Load one cached representation as a memory-mapped tensor.

        Args:
            model_name: Name of the representation model.
            dataset_name: Name of the dataset split.
            representation_index: Index of the representation in the model's output list.

        Returns:
            torch.Tensor: Copy-on-write memory-mapped tensor.
        """
        path = self._representation_path(model_name, dataset_name, representation_index)
        return torch.from_numpy(np.lib.format.open_memmap(path, mode="c"))

    def clear(
        self, model_name: str | None = None, dataset_name: str | None = None
    ) -> None:
        """Delete cache entries.

        With no arguments the whole cache is deleted. With ``model_name`` all entries of that
        model are deleted, and with both arguments only that single entry.

        Args:
            model_name: Model whose entries to delete.
            dataset_name: Dataset split to delete. Requires ``model_name``.

        Raises:
            ValueError: If dataset_name is given without model_name.
        """
        if dataset_name is not None and model_name is None:
            raise ValueError("dataset_name requires model_name to be specified.")
        if model_name is None:
            target = self.cache_dir
        elif dataset_name is None:
            target = self.cache_dir / _sanitize_filename(model_name)
        else:
            target = self.entry_dir(model_name, dataset_name)
        if target.exists():
            shutil.rmtree(target)
