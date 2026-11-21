"""Main Audio Representation Benchmark suite runner."""

import copy
import gc
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from audio_benchmark.cache import RepresentationCache
from audio_benchmark.dataset import BaseDataset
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
        for key, label in (
            ("value", "Main Metric (value)"),
            ("normalized_value", "Normalized Metric (normalized_value)"),
        ):
            if key in self.metrics:
                val = self.metrics[key]
                formatted = f"{val:.4f}" if isinstance(val, float) else str(val)
                print(f"  {label}: {formatted}")
        print("  Metrics:")
        for k, v in self.metrics.items():
            if k in ("value", "normalized_value"):
                continue
            formatted = f"{v:.4f}" if isinstance(v, float) else str(v)
            print(f"    {k:20s}: {formatted}")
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

    def _resolve_extraction_pooling(self) -> str | None:
        """Return task pooling mode when per-batch pooling during extraction is exact."""
        pooling = self.task.get_extraction_pooling()
        if pooling is None:
            return None
        has_fixed_length = (
            isinstance(self.dataset, BaseDataset)
            and self.dataset.length is not None
            and isinstance(self.testset, BaseDataset)
            and self.testset.length is not None
        )
        return pooling if pooling == "first" or has_fixed_length else None

    def _ensure_cached_representations(
        self,
        model: torch.nn.Module,
        model_name: str,
        dataset: Dataset,
        resolved_name: str,
        batch_size: int,
        device: str | torch.device,
        force_recompute: bool,
        show_progress: bool,
        dtype_name: str,
        desired_pooling: str | None,
    ) -> tuple[int, list[dict[str, Any]], bool]:
        """Ensure representations are cached on disk without keeping all layer tensors open."""
        if not force_recompute and self.cache.has(
            model_name, resolved_name, dtype=dtype_name
        ):
            manifest = self.cache.load_manifest(model_name, resolved_name)
            cached_pooling = manifest.get("pooling")
            if cached_pooling is None or cached_pooling == desired_pooling:
                metadata = self.cache.load_metadata(model_name, resolved_name)
                return int(manifest.get("num_representations", 1)), metadata, True

        temp_dir = self.cache.prepare_temp_dir(model_name, resolved_name)
        try:
            representations, metadata = extract_representations(
                model=model,
                dataset=dataset,
                batch_size=batch_size,
                device=device,
                mmap_path=temp_dir / "representations.npy",
                show_progress=show_progress,
                dtype=dtype_name,
                pooling=desired_pooling,
            )
            shapes = [tuple(rep.shape) for rep in representations]
            del representations
            gc.collect()

            self.cache.commit_temp_dir(
                temp_dir=temp_dir,
                model_name=model_name,
                dataset_name=resolved_name,
                metadata=metadata,
                representations_shapes=shapes,
                dtype=dtype_name,
                pooling=desired_pooling,
            )
            return len(shapes), metadata, False
        except BaseException:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
            raise

    @staticmethod
    def _resolve_representation_shape(
        rep: torch.Tensor,
        metadata: list[dict[str, Any]],
        rep_idx: int,
    ) -> tuple[int, ...]:
        """Return the unpooled 3D shape (N, T_i, D_i) when a representation was pre-pooled."""
        if rep.ndim == 2 and metadata:
            rep_lengths = [
                int(meta["rep_lengths"][rep_idx])
                for meta in metadata
                if "rep_lengths" in meta and rep_idx < len(meta["rep_lengths"])
            ]
            if rep_lengths:
                return (int(rep.shape[0]), max(rep_lengths), int(rep.shape[1]))
        return tuple(rep.shape)

    @staticmethod
    def _prepare_metadata_for_rep(
        metadata: list[dict[str, Any]],
        rep_idx: int,
        default_t: int,
    ) -> list[dict[str, Any]]:
        """Slice metadata rep_length for a specific representation index."""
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
        desired_pooling = self._resolve_extraction_pooling()

        train_reps: list[torch.Tensor] = []
        test_reps: list[torch.Tensor] = []

        if self.enable_cache:
            num_train_reps, train_meta, train_cached = (
                self._ensure_cached_representations(
                    model=model,
                    model_name=model_name,
                    dataset=self.dataset,
                    resolved_name=self.resolved_dataset_name,
                    batch_size=batch_size,
                    device=device,
                    force_recompute=force_recompute,
                    show_progress=show_progress,
                    dtype_name=dtype_name,
                    desired_pooling=desired_pooling,
                )
            )
            num_test_reps, test_meta, test_cached = self._ensure_cached_representations(
                model=model,
                model_name=model_name,
                dataset=self.testset,
                resolved_name=self.resolved_testset_name,
                batch_size=batch_size,
                device=device,
                force_recompute=force_recompute,
                show_progress=show_progress,
                dtype_name=dtype_name,
                desired_pooling=desired_pooling,
            )
            cached = train_cached and test_cached
        else:
            train_reps, train_meta = extract_representations(
                model=model,
                dataset=self.dataset,
                batch_size=batch_size,
                device=device,
                mmap_path=None,
                show_progress=show_progress,
                dtype=dtype_name,
                pooling=desired_pooling,
            )
            test_reps, test_meta = extract_representations(
                model=model,
                dataset=self.testset,
                batch_size=batch_size,
                device=device,
                mmap_path=None,
                show_progress=show_progress,
                dtype=dtype_name,
                pooling=desired_pooling,
            )
            num_train_reps = len(train_reps)
            num_test_reps = len(test_reps)
            cached = False

        if num_train_reps != num_test_reps:
            raise InvalidModelOutputError(
                f"Number of train representations ({num_train_reps}) does not match "
                f"test representations ({num_test_reps})."
            )

        results: list[BenchmarkResult] = []
        for rep_idx in range(num_train_reps):
            if self.enable_cache:
                train_rep = self.cache.load_representation(
                    model_name, self.resolved_dataset_name, rep_idx
                )
                test_rep = self.cache.load_representation(
                    model_name, self.resolved_testset_name, rep_idx
                )
            else:
                train_rep = train_reps.pop(0)
                test_rep = test_reps.pop(0)

            rep_shape = self._resolve_representation_shape(
                train_rep, train_meta, rep_idx
            )
            test_shape = self._resolve_representation_shape(
                test_rep, test_meta, rep_idx
            )

            task_clone = copy.deepcopy(self.task)
            metrics = task_clone.evaluate(
                train_representations=train_rep,
                train_metadata=self._prepare_metadata_for_rep(
                    train_meta, rep_idx, rep_shape[1]
                ),
                test_representations=test_rep,
                test_metadata=self._prepare_metadata_for_rep(
                    test_meta, rep_idx, test_shape[1]
                ),
            )

            del train_rep, test_rep
            gc.collect()

            results.append(
                BenchmarkResult(
                    model_name=model_name,
                    dataset_name=self.resolved_dataset_name,
                    task_name=self.task.name,
                    metrics=metrics,
                    cached=cached,
                    representations_shape=rep_shape,
                    representation_index=rep_idx,
                )
            )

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
