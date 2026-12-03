"""Benchmark runner: extract representations, then fit and score a downstream task."""

import copy
import gc
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from audio_benchmark.cache import RepresentationCache
from audio_benchmark.dataset import BaseDataset
from audio_benchmark.exceptions import InvalidModelError, InvalidModelOutputError
from audio_benchmark.extractor import extract_representations
from audio_benchmark.tasks.base import BaseTask
from audio_benchmark.utils import resolve_feature_dtype


@dataclass
class BenchmarkResult:
    """Outcome of evaluating one model representation on a benchmark.

    Attributes:
        model_name: Identifier of the representation model.
        dataset_name: Name of the training split the head was fitted on.
        task_name: Identifier of the executed benchmark task.
        metrics: Metric names mapped to their values. Always contains "value" (the task's
            main metric) and "normalized_value" (main metric mapped to [0, 1], higher is better).
        cached: Whether the representations of both splits were loaded from the cache.
        representations_shape: Unpooled shape (N, T_i, C_i) of the training representations.
        representation_index: Index of the evaluated representation in the model's output list.
    """

    model_name: str
    dataset_name: str
    task_name: str
    metrics: dict[str, Any]
    cached: bool
    representations_shape: tuple[int, ...]
    representation_index: int

    @property
    def value(self) -> Any:
        """Main metric value of the task."""
        return self.metrics["value"]

    @property
    def normalized_value(self) -> Any:
        """Main metric value mapped to [0, 1], where higher is better."""
        return self.metrics["normalized_value"]

    def print_summary(self) -> None:
        """Print a formatted summary of the result to stdout."""

        def fmt(v: Any) -> str:
            return f"{v:.4f}" if isinstance(v, float) else str(v)

        print("-------------------- Benchmark Results --------------------")
        print(f"  Model:           {self.model_name}")
        print(f"  Dataset:         {self.dataset_name}")
        print(f"  Task:            {self.task_name}")
        print(f"  Rep Index:       {self.representation_index}")
        print(f"  Cached Reps:     {self.cached}")
        print(f"  Rep Shape:       {self.representations_shape}")
        print(f"  Main Metric (value): {fmt(self.value)}")
        print(f"  Normalized Metric (normalized_value): {fmt(self.normalized_value)}")
        print("  Metrics:")
        for k, v in self.metrics.items():
            if k not in ("value", "normalized_value"):
                print(f"    {k:20s}: {fmt(v)}")
        print("-----------------------------------------------------------")


class AudioBenchmark:
    """Evaluate audio representation models on a downstream task.

    For each model, representations of the train and test splits are extracted (and optionally
    cached on disk). The task's downstream head is then fitted and scored once per
    representation the model returns.

    Args:
        train_dataset: Dataset the downstream head is fitted on.
        test_dataset: Dataset the downstream head is scored on.
        task: Downstream task to evaluate.
        train_name: Name of the training split. Used as cache key and reported in results.
        test_name: Name of the test split. Used as cache key.
        cache_dir: Directory for cached representations.
        enable_cache: Whether to cache extracted representations in ``cache_dir``.

    Raises:
        TypeError: If task is not a BaseTask instance.
        ValueError: If train_name or test_name is not a non-empty string, or if they are equal.
        InvalidDatasetError: If either dataset does not satisfy the task's requirements.
    """

    def __init__(
        self,
        train_dataset: Dataset,
        test_dataset: Dataset,
        task: BaseTask,
        train_name: str,
        test_name: str,
        cache_dir: str | Path = ".benchmark_cache",
        enable_cache: bool = True,
    ) -> None:
        if not isinstance(task, BaseTask):
            raise TypeError(
                f"task must be an instance of BaseTask, got {type(task).__name__}."
            )
        for arg_name, name in (("train_name", train_name), ("test_name", test_name)):
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"{arg_name} must be a non-empty string, got {name!r}."
                )
        if train_name == test_name:
            raise ValueError(
                f"train_name and test_name must differ, both are {train_name!r}."
            )
        task.validate_dataset(train_dataset)
        task.validate_dataset(test_dataset)

        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.task = task
        self.train_name = train_name
        self.test_name = test_name
        self.cache = RepresentationCache(cache_dir) if enable_cache else None

    def _extraction_pooling(self) -> str | None:
        """Return the task's pooling mode if it can be applied per batch during extraction.

        Pooling per batch is only exact when zero-padding within a batch cannot affect the
        result: either every clip has the same length, or only the first frame is used.
        """
        pooling = self.task.get_extraction_pooling()
        if pooling is None:
            return None
        has_fixed_length = all(
            isinstance(ds, BaseDataset) and ds.length is not None
            for ds in (self.train_dataset, self.test_dataset)
        )
        return pooling if pooling == "first" or has_fixed_length else None

    @staticmethod
    def _extract_to_cache(
        cache: RepresentationCache,
        model: torch.nn.Module,
        model_name: str,
        dataset: Dataset,
        split_name: str,
        batch_size: int,
        device: str | torch.device,
        force_recompute: bool,
        show_progress: bool,
        dtype: str,
        pooling: str | None,
    ) -> tuple[int, list[dict[str, Any]], bool]:
        """Extract representations into the cache unless a matching entry exists.

        Returns:
            tuple[int, list[dict[str, Any]], bool]: Number of representations, per-sample
                metadata, and whether the entry was already cached.
        """
        if not force_recompute and cache.has(
            model_name,
            split_name,
            dtype=dtype,
            pooling=pooling,
            num_samples=len(dataset),
        ):
            manifest = cache.load_manifest(model_name, split_name)
            metadata = cache.load_metadata(model_name, split_name)
            return manifest["num_representations"], metadata, True

        temp_dir = cache.prepare_temp_dir(model_name, split_name)
        try:
            representations, metadata = extract_representations(
                model=model,
                dataset=dataset,
                batch_size=batch_size,
                device=device,
                mmap_dir=temp_dir,
                show_progress=show_progress,
                dtype=dtype,
                pooling=pooling,
            )
            shapes = [tuple(rep.shape) for rep in representations]
            del representations
            gc.collect()

            cache.commit_temp_dir(
                temp_dir=temp_dir,
                model_name=model_name,
                dataset_name=split_name,
                metadata=metadata,
                representations_shapes=shapes,
                dtype=dtype,
                pooling=pooling,
            )
            return len(shapes), metadata, False
        except BaseException:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
            raise

    def run(
        self,
        model: torch.nn.Module,
        model_name: str,
        batch_size: int = 16,
        device: str | torch.device = "auto",
        force_recompute: bool = False,
        show_progress: bool = True,
        dtype: str = "float16",
    ) -> list[BenchmarkResult]:
        """Extract representations for both splits and evaluate the task on each of them.

        Cached representations are keyed by ``model_name`` and split name. Reusing a
        ``model_name`` after changing the model's weights returns stale representations
        unless ``force_recompute`` is True.

        Args:
            model: Module mapping audio of shape (B, 1, T) to a list of tensors (B, C_i, T_i).
            model_name: Identifier of the model, used as cache key.
            batch_size: Batch size for representation extraction.
            device: Device for extraction ('auto', 'cpu', 'cuda', ...). The model is moved there.
            force_recompute: If True, ignore cached representations and extract again.
            show_progress: Whether to display progress bars.
            dtype: Storage dtype of the representations: 'float16', 'float32' or 'float64'.

        Returns:
            list[BenchmarkResult]: One result per representation returned by the model.

        Raises:
            InvalidModelError: If model is not a torch.nn.Module.
            InvalidModelOutputError: If the model returns a different number of
                representations for the train and test splits.
            ValueError: If dtype is not supported.
        """
        if not isinstance(model, torch.nn.Module):
            raise InvalidModelError(
                f"model must be a torch.nn.Module, got {type(model).__name__}."
            )
        resolve_feature_dtype(dtype)
        pooling = self._extraction_pooling()

        if self.cache is None:
            train_reps, train_meta = extract_representations(
                model=model,
                dataset=self.train_dataset,
                batch_size=batch_size,
                device=device,
                mmap_dir=None,
                show_progress=show_progress,
                dtype=dtype,
                pooling=pooling,
            )
            test_reps, test_meta = extract_representations(
                model=model,
                dataset=self.test_dataset,
                batch_size=batch_size,
                device=device,
                mmap_dir=None,
                show_progress=show_progress,
                dtype=dtype,
                pooling=pooling,
            )
            num_train_reps, num_test_reps = len(train_reps), len(test_reps)
            cached = False
        else:
            num_train_reps, train_meta, train_cached = self._extract_to_cache(
                cache=self.cache,
                model=model,
                model_name=model_name,
                dataset=self.train_dataset,
                split_name=self.train_name,
                batch_size=batch_size,
                device=device,
                force_recompute=force_recompute,
                show_progress=show_progress,
                dtype=dtype,
                pooling=pooling,
            )
            num_test_reps, test_meta, test_cached = self._extract_to_cache(
                cache=self.cache,
                model=model,
                model_name=model_name,
                dataset=self.test_dataset,
                split_name=self.test_name,
                batch_size=batch_size,
                device=device,
                force_recompute=force_recompute,
                show_progress=show_progress,
                dtype=dtype,
                pooling=pooling,
            )
            cached = train_cached and test_cached

        if num_train_reps != num_test_reps:
            raise InvalidModelOutputError(
                f"Number of train representations ({num_train_reps}) does not match "
                f"test representations ({num_test_reps})."
            )

        results: list[BenchmarkResult] = []
        for rep_idx in range(num_train_reps):
            if self.cache is None:
                train_rep = train_reps.pop(0)
                test_rep = test_reps.pop(0)
            else:
                train_rep = self.cache.load_representation(
                    model_name, self.train_name, rep_idx
                )
                test_rep = self.cache.load_representation(
                    model_name, self.test_name, rep_idx
                )

            if train_rep.ndim == 2:
                rep_shape = (
                    train_rep.shape[0],
                    max(meta["rep_lengths"][rep_idx] for meta in train_meta),
                    train_rep.shape[1],
                )
            else:
                rep_shape = tuple(train_rep.shape)

            task = copy.deepcopy(self.task)
            metrics = task.evaluate(
                train_representations=train_rep,
                train_metadata=_metadata_for_representation(train_meta, rep_idx),
                test_representations=test_rep,
                test_metadata=_metadata_for_representation(test_meta, rep_idx),
            )

            del train_rep, test_rep
            gc.collect()

            results.append(
                BenchmarkResult(
                    model_name=model_name,
                    dataset_name=self.train_name,
                    task_name=self.task.name,
                    metrics=metrics,
                    cached=cached,
                    representations_shape=rep_shape,
                    representation_index=rep_idx,
                )
            )

        return results


def _metadata_for_representation(
    metadata: list[dict[str, Any]], rep_idx: int
) -> list[dict[str, Any]]:
    """Copy metadata and set ``rep_length`` to the valid frame count of one representation."""
    return [{**meta, "rep_length": meta["rep_lengths"][rep_idx]} for meta in metadata]
