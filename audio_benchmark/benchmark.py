"""Main Audio Representation Benchmark suite runner."""

import copy
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from audio_benchmark.cache import RepresentationCache
from audio_benchmark.exceptions import InvalidModelOutputError
from audio_benchmark.extractor import extract_representations
from audio_benchmark.tasks.base import BaseTask
from audio_benchmark.utils import resolve_feature_dtype


@dataclass
class BenchmarkResult:
    """Stores the outcome of a benchmark execution.

    Attributes:
        model_name: Identifier of the representation model.
        dataset_name: Identifier of the dataset.
        task_name: Identifier of the executed benchmark task.
        metrics: Dictionary of metric names and numeric results.
        cached: Whether representations were retrieved from cache.
        representations_shape: Shape tuple of the extracted representations (N, T_i, D_i).
        representation_index: Index of the evaluated representation in the model's output list.
    """

    model_name: str
    dataset_name: str
    task_name: str
    metrics: dict[str, Any]
    cached: bool
    representations_shape: tuple[int, ...]
    representation_index: int = 0

    @property
    def value(self) -> Any:
        """Primary result metric value for the benchmark task."""
        return self.metrics.get("value")

    @property
    def normalized_value(self) -> Any:
        """Normalized primary result metric value in [0, 1] for the benchmark task."""
        return self.metrics.get("normalized_value")

    def print_summary(self) -> None:
        """Log a formatted summary table to stdout."""
        print("-------------------- Benchmark Results --------------------")
        print(f"  Model:           {self.model_name}")
        print(f"  Dataset:         {self.dataset_name}")
        print(f"  Task:            {self.task_name}")
        print(f"  Rep Index:       {self.representation_index}")
        print(f"  Cached Reps:     {self.cached}")
        print(f"  Rep Shape:       {self.representations_shape}")
        if "value" in self.metrics:
            val = self.metrics["value"]
            val_str = f"{val:.4f}" if isinstance(val, float) else str(val)
            print(f"  Main Metric (value): {val_str}")
        if "normalized_value" in self.metrics:
            norm_val = self.metrics["normalized_value"]
            norm_str = (
                f"{norm_val:.4f}" if isinstance(norm_val, float) else str(norm_val)
            )
            print(f"  Normalized Metric (normalized_value): {norm_str}")
        print("  Metrics:")
        for k, v in self.metrics.items():
            if k in ("value", "normalized_value"):
                continue
            if isinstance(v, float):
                print(f"    {k:20s}: {v:.4f}")
            else:
                print(f"    {k:20s}: {v}")
        print("-----------------------------------------------------------")


class AudioBenchmark:
    """Benchmark suite for evaluating audio representation learning models."""

    def __init__(
        self,
        dataset: Dataset,
        testset: Dataset,
        task: BaseTask,
        dataset_name: str,
        testset_name: str | None = None,
        cache_dir: str | Path = ".benchmark_cache",
        enable_cache: bool = True,
    ) -> None:
        """Initialize the benchmark suite with datasets, task, and cache settings.

        Args:
            dataset: Audio dataset returning samples and metadata for training.
            testset: Audio dataset returning samples and metadata for testing.
            task: Task to evaluate on (must be an instance of BaseTask).
            dataset_name: Explicit name for the dataset.
            testset_name: Optional explicit name for the test dataset. If not provided,
                defaults to f"{dataset_name}_test" (with train dataset as f"{dataset_name}_train").
            cache_dir: Filesystem directory for caching representations.
            enable_cache: Whether to use caching for computed representations.

        Raises:
            TypeError: If task is not an instance of BaseTask, or if dataset/testset is None.
            ValueError: If dataset_name is not a non-empty string.
        """
        if dataset is None:
            raise TypeError(
                "dataset must be an instantiated Dataset instance, got None. "
                "AudioBenchmark requires both dataset and testset to be explicitly passed."
            )
        if testset is None:
            raise TypeError(
                "testset must be an instantiated Dataset instance, got None. "
                "AudioBenchmark requires both dataset and testset to be explicitly passed."
            )
        if not isinstance(task, BaseTask):
            raise TypeError(
                f"task must be an instance of BaseTask, got {type(task).__name__}."
            )
        if not isinstance(dataset_name, str) or not dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string.")

        dataset_name = dataset_name.strip()
        if testset_name is not None and testset_name.strip():
            resolved_dataset_name = dataset_name
            resolved_testset_name = testset_name.strip()
        else:
            resolved_dataset_name = f"{dataset_name}_train"
            resolved_testset_name = f"{dataset_name}_test"

        task.validate_dataset(dataset)
        task.validate_dataset(testset)

        self.dataset = dataset
        self.testset = testset
        self.task = task
        self.dataset_name = dataset_name
        self.testset_name = testset_name
        self.resolved_dataset_name = resolved_dataset_name
        self.resolved_testset_name = resolved_testset_name
        self.cache_dir = Path(cache_dir)
        self.enable_cache = enable_cache
        self.cache = RepresentationCache(cache_dir=self.cache_dir)

    def _get_representations(
        self,
        model: torch.nn.Module,
        model_name: str,
        dataset: Dataset,
        resolved_name: str,
        batch_size: int,
        device: str | torch.device,
        force_recompute: bool,
        show_progress: bool,
        dtype: str | torch.dtype | np.dtype[Any] = "float16",
    ) -> tuple[list[torch.Tensor], list[dict[str, Any]], bool]:
        """Load or extract representations for a dataset."""
        dtype_name = resolve_feature_dtype(dtype).name
        cached = False
        if (
            self.enable_cache
            and not force_recompute
            and self.cache.has(model_name, resolved_name, dtype=dtype_name)
        ):
            representations, metadata = self.cache.load(model_name, resolved_name)
            cached = True
        else:
            if self.enable_cache:
                entry_dir = self.cache.get_cache_path(model_name, resolved_name)
                temp_dir = entry_dir.with_name(f"{entry_dir.name}.tmp")
                if temp_dir.exists():
                    shutil.rmtree(temp_dir)
                temp_dir.mkdir(parents=True, exist_ok=True)
                mmap_path = temp_dir / "representations.npy"

                representations, metadata = extract_representations(
                    model=model,
                    dataset=dataset,
                    batch_size=batch_size,
                    device=device,
                    mmap_path=mmap_path,
                    show_progress=show_progress,
                    dtype=dtype_name,
                )

                self.cache.commit_temp_dir(
                    temp_dir=temp_dir,
                    model_name=model_name,
                    dataset_name=resolved_name,
                    metadata=metadata,
                    representations_shapes=[
                        tuple(rep.shape) for rep in representations
                    ],
                    dtype=dtype_name,
                )
            else:
                representations, metadata = extract_representations(
                    model=model,
                    dataset=dataset,
                    batch_size=batch_size,
                    device=device,
                    mmap_path=None,
                    show_progress=show_progress,
                    dtype=dtype_name,
                )
        return representations, metadata, cached

    @staticmethod
    def _prepare_metadata_for_rep(
        metadata: list[dict[str, Any]],
        rep_idx: int,
        default_t: int,
    ) -> list[dict[str, Any]]:
        """Slice metadata rep_length for a specific representation index.

        Args:
            metadata: List of metadata dictionaries for the dataset.
            rep_idx: Index of representation in the model's output list.
            default_t: Fallback temporal sequence length if rep_length is missing.

        Returns:
            list[dict[str, Any]]: Shallow-copied metadata list with rep_length set for rep_idx.
        """
        prepared: list[dict[str, Any]] = []
        for meta in metadata:
            meta_copy = dict(meta)
            if "rep_lengths" in meta and rep_idx < len(meta["rep_lengths"]):
                meta_copy["rep_length"] = meta["rep_lengths"][rep_idx]
            elif "rep_length" not in meta_copy:
                meta_copy["rep_length"] = default_t
            prepared.append(meta_copy)
        return prepared

    def run(
        self,
        model: torch.nn.Module,
        model_name: str,
        batch_size: int = 16,
        device: str | torch.device = "auto",
        force_recompute: bool = False,
        show_progress: bool = True,
        dtype: str | torch.dtype | np.dtype[Any] = "float16",
    ) -> list[BenchmarkResult]:
        """Run representation extraction and benchmark evaluation for a model on train and test datasets.

        Args:
            model: PyTorch representation learning model mapping (B, 1, T) to a list of (B, C_i, T_i).
            model_name: User-specified identifier for the representation model.
            batch_size: Batch size for representation extraction.
            device: Device to run representation model on ('auto', 'cpu', 'cuda', etc.).
            force_recompute: If True, bypass cache and recompute representations.
            show_progress: Whether to display a tqdm progress bar during feature extraction.
            dtype: Storage dtype for extracted representations ('float16', 'float32', 'float64',
                or corresponding torch.dtype / numpy.dtype). Defaults to 'float16'.

        Returns:
            list[BenchmarkResult]: A list of benchmark results, one for each representation in the model output list.

        Raises:
            TypeError: If model is None.
            InvalidModelOutputError: If number of representations differs between train and test splits.
            ValueError: If dtype is not a supported floating-point dtype.
        """
        if model is None:
            raise TypeError(
                "model must be an instantiated torch.nn.Module instance, got None."
            )
        dtype_name = resolve_feature_dtype(dtype).name

        train_reps, train_meta, train_cached = self._get_representations(
            model=model,
            model_name=model_name,
            dataset=self.dataset,
            resolved_name=self.resolved_dataset_name,
            batch_size=batch_size,
            device=device,
            force_recompute=force_recompute,
            show_progress=show_progress,
            dtype=dtype_name,
        )

        test_reps, test_meta, test_cached = self._get_representations(
            model=model,
            model_name=model_name,
            dataset=self.testset,
            resolved_name=self.resolved_testset_name,
            batch_size=batch_size,
            device=device,
            force_recompute=force_recompute,
            show_progress=show_progress,
            dtype=dtype_name,
        )

        if len(train_reps) != len(test_reps):
            raise InvalidModelOutputError(
                f"Number of train representations ({len(train_reps)}) does not match "
                f"test representations ({len(test_reps)})."
            )

        cached = train_cached and test_cached
        results: list[BenchmarkResult] = []

        for rep_idx in range(len(train_reps)):
            train_meta_i = self._prepare_metadata_for_rep(
                train_meta, rep_idx, train_reps[rep_idx].shape[1]
            )
            test_meta_i = self._prepare_metadata_for_rep(
                test_meta, rep_idx, test_reps[rep_idx].shape[1]
            )

            task_clone = copy.deepcopy(self.task)
            metrics = task_clone.evaluate(
                train_representations=train_reps[rep_idx],
                train_metadata=train_meta_i,
                test_representations=test_reps[rep_idx],
                test_metadata=test_meta_i,
            )

            result = BenchmarkResult(
                model_name=model_name,
                dataset_name=self.resolved_dataset_name,
                task_name=self.task.name,
                metrics=metrics,
                cached=cached,
                representations_shape=tuple(train_reps[rep_idx].shape),
                representation_index=rep_idx,
            )
            results.append(result)

        return results

    def clear_cache(
        self, model_name: str | None = None, dataset_name: str | None = None
    ) -> None:
        """Clear cached representations.

        Args:
            model_name: Optional model name to filter which cache entries to delete.
            dataset_name: Optional dataset name to filter which cache entries to delete.
        """
        self.cache.clear(model_name=model_name, dataset_name=dataset_name)
