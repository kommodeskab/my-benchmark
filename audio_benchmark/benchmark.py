"""Benchmark runner: extract representations, then fit and score a downstream task."""

import copy
import gc
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import Dataset

from audio_benchmark.dataset import BaseDataset
from audio_benchmark.exceptions import InvalidModelError, InvalidModelOutputError
from audio_benchmark.extractor import extract_representations
from audio_benchmark.tasks.base import BaseTask


@dataclass
class BenchmarkResult:
    """Outcome of evaluating one model representation on a benchmark.

    Attributes:
        model_name: Identifier of the representation model.
        task_name: Identifier of the executed benchmark task.
        metrics: Metric names mapped to their values. Always contains "value" (the task's
            main metric) and "normalized_value" (main metric rescaled so the trivial baseline scores 0
            and the best possible value scores 1; negative if worse than the baseline).
        representations_shape: Unpooled shape (N, T_i, C_i) of the training representations.
        representation_index: Index of the evaluated representation in the model's output list.
    """

    model_name: str
    task_name: str
    metrics: dict[str, Any]
    representations_shape: tuple[int, ...]
    representation_index: int

    @property
    def value(self) -> Any:
        """Main metric value of the task."""
        return self.metrics["value"]

    @property
    def normalized_value(self) -> Any:
        """Main metric rescaled so the baseline scores 0 and the best possible value 1 (not clamped)."""
        return self.metrics["normalized_value"]

    def print_summary(self) -> None:
        """Print a formatted summary of the result to stdout."""

        def fmt(v: Any) -> str:
            return f"{v:.4f}" if isinstance(v, float) else str(v)

        print("-------------------- Benchmark Results --------------------")
        print(f"  Model:           {self.model_name}")
        print(f"  Task:            {self.task_name}")
        print(f"  Rep Index:       {self.representation_index}")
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

    For each model, representations of the train and test splits are extracted. The task's
    downstream head is then fitted and scored once per representation the model returns.

    Args:
        train_dataset: Dataset the downstream head is fitted on.
        test_dataset: Dataset the downstream head is scored on.
        task: Downstream task to evaluate.

    Raises:
        TypeError: If task is not a BaseTask instance.
        InvalidDatasetError: If either dataset does not satisfy the task's requirements.
    """

    def __init__(
        self,
        train_dataset: Dataset,
        test_dataset: Dataset,
        task: BaseTask,
    ) -> None:
        if not isinstance(task, BaseTask):
            raise TypeError(
                f"task must be an instance of BaseTask, got {type(task).__name__}."
            )
        task.validate_dataset(train_dataset)
        task.validate_dataset(test_dataset)

        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.task = task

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

    def run(
        self,
        model: torch.nn.Module,
        model_name: str,
        batch_size: int = 16,
        device: str | torch.device = "auto",
        show_progress: bool = True,
        dtype: str = "float16",
    ) -> list[BenchmarkResult]:
        """Extract representations for both splits and evaluate the task on each of them.

        Args:
            model: Module mapping audio of shape (B, 1, T) to a list of tensors (B, C_i, T_i).
            model_name: Identifier of the model, reported in the results.
            batch_size: Batch size for representation extraction.
            device: Device for extraction ('auto', 'cpu', 'cuda', ...). The model is moved there.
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
        pooling = self._extraction_pooling()

        train_reps, train_meta = extract_representations(
            model=model,
            dataset=self.train_dataset,
            batch_size=batch_size,
            device=device,
            show_progress=show_progress,
            dtype=dtype,
            pooling=pooling,
        )
        test_reps, test_meta = extract_representations(
            model=model,
            dataset=self.test_dataset,
            batch_size=batch_size,
            device=device,
            show_progress=show_progress,
            dtype=dtype,
            pooling=pooling,
        )
        if len(train_reps) != len(test_reps):
            raise InvalidModelOutputError(
                f"Number of train representations ({len(train_reps)}) does not match "
                f"test representations ({len(test_reps)})."
            )

        results: list[BenchmarkResult] = []
        for rep_idx in range(len(train_reps)):
            train_rep = train_reps.pop(0)
            test_rep = test_reps.pop(0)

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
                    task_name=self.task.name,
                    metrics=metrics,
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
