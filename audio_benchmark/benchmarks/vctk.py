"""Pre-defined VCTK gender classification benchmark."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import prepare_benchmark_datasets
from audio_benchmark.classifiers.models import LinearBenchmarkClassifier
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.vctk import VCTKDataset
from audio_benchmark.tasks.global_classification import GlobalClassificationTask


class VCTKGenderClassificationBenchmark(AudioBenchmark):
    """Pre-defined VCTK speaker gender classification benchmark.

    Evaluates audio representation models on binary gender classification
    using a global classification task with a Ridge linear classifier head on
    the VCTK training and validation splits. Audio samples are resampled to 16 kHz
    and padded or cropped to 48,000 samples (3.0 seconds) via BaseDataset.

    Args:
        max_size: Optional maximum number of samples to evaluate on for each split.
            If provided, a deterministic random permutation (seed=seed) is used.
        seed: Random seed used for deterministic subset sampling when max_size is set. Defaults to 42.
        data_dir: Directory where VCTK data is cached.
        cache_dir: Directory path for caching representations. Defaults to ".benchmark_cache".
        enable_cache: Whether to cache extracted representations. Defaults to True.

    Raises:
        ValueError: If max_size is non-positive.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        max_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
        cache_dir: str | Path = ".benchmark_cache",
        enable_cache: bool = True,
    ) -> None:
        """Initialize VCTKGenderClassificationBenchmark."""
        validate_subset_args(max_size, seed)
        train_ds, val_ds = prepare_benchmark_datasets(
            train_dataset=VCTKDataset(split="train", data_dir=data_dir),
            test_dataset=VCTKDataset(split="val", data_dir=data_dir),
            train_name="VCTK train",
            test_name="VCTK val",
            length=48000,
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            dataset=train_ds,
            testset=val_ds,
            task=GlobalClassificationTask(
                classifier=LinearBenchmarkClassifier(model_type="ridge"),
                label_key="gender",
            ),
            dataset_name=train_ds.dataset_name,
            testset_name=val_ds.dataset_name,
            cache_dir=cache_dir,
            enable_cache=enable_cache,
        )
