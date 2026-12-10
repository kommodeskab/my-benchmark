"""Pre-defined VCTK benchmarks: gender classification and waveform reconstruction."""

from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import (
    global_labels,
    prepare_benchmark_datasets,
)
from audio_benchmark.classifiers.models import RidgeBenchmarkClassifier
from audio_benchmark.dataset import BaseDataset, validate_subset_args
from audio_benchmark.datasets.vctk import VCTKDataset
from audio_benchmark.tasks.generative_waveform import GenerativeWaveformTask
from audio_benchmark.tasks.global_classification import GlobalClassificationTask
from audio_benchmark.tasks.waveform_models import TransformerWaveformProbe


class VCTKGenderClassificationBenchmark(AudioBenchmark):
    """VCTK speaker gender classification benchmark.

    - Data: VCTK (Hugging Face "Andemand11/VCTK"), a gender-balanced subset with
      2,048 clips in each of its "train" and "test" splits (1,024 female and 1,024 male
      clips each; the splits have disjoint speakers, about 55 per split).
    - Audio: 16 kHz, cropped or zero-padded to 48,000 samples (3 s), and
      normalized to zero mean and unit variance.
    - Task: ``GlobalClassificationTask`` on the ``gender`` string with mean pooling and a
      ``RidgeBenchmarkClassifier`` head. Main metric: accuracy.

    Args:
        limit_train_size: Optional cap on the number of training samples. Defaults to 64; None uses the full split. The subset is a
            class-stratified selection drawn with ``seed``: every class occurs at least
            once and the class distribution follows the full split.
        limit_test_size: Optional cap on the number of test samples, sampled like the
            training subset. If None, the full test split is used.
        seed: Seed for subset sampling when a size limit is set. Defaults to 42.
        data_dir: Hugging Face download directory for the raw dataset. If None, the
            Hugging Face default is used.

    Raises:
        ValueError: If limit_train_size or limit_test_size is non-positive, or smaller than the number
            of classes.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        limit_train_size: int | None = 64,
        limit_test_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize VCTKGenderClassificationBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        train_data = VCTKDataset(split="train", data_dir=data_dir)
        test_data = VCTKDataset(split="test", data_dir=data_dir)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=train_data,
            test_dataset=test_data,
            sample_rate=16000,
            length=48000,
            normalize=True,
            limit_train_size=limit_train_size,
            limit_test_size=limit_test_size,
            seed=seed,
            train_labels=global_labels(train_data.metadata, "gender"),
            test_labels=global_labels(test_data.metadata, "gender"),
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=GlobalClassificationTask(
                classifier=RidgeBenchmarkClassifier(),
                label_key="gender",
            ),
        )


class _WaveformTargetDataset(Dataset):
    """Wrap a BaseDataset and expose each processed waveform under metadata['target_waveform']."""

    def __init__(self, dataset: BaseDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.dataset[idx]
        return {
            "waveform": item["waveform"],
            "sample_rate": item["sample_rate"],
            "metadata": {**item["metadata"], "target_waveform": item["waveform"]},
        }


class VCTKReconstructionBenchmark(AudioBenchmark):
    """VCTK waveform reconstruction benchmark.

    - Data: VCTK (Hugging Face "Andemand11/VCTK"), a gender-balanced subset with
      2,048 clips in each of its "train" and "test" splits (disjoint speakers, about 55
      per split).
    - Audio: 16 kHz, cropped or zero-padded to 48,000 samples (3 s), and
      normalized to zero mean and unit variance.
    - Task: ``GenerativeWaveformTask`` reconstructing each clip's input waveform with a
      ``TransformerWaveformProbe`` (non-causal Transformer encoder followed by a 1D
      transposed convolution upsampler). Main metric: SNR (dB).

    The full train and test splits are used by default. When ``limit_train_size`` or
    ``limit_test_size`` is set, uniform random subsets are drawn with ``seed``. The
    probe seeds torch's global random number generator with ``seed`` when it is fitted.

    Args:
        limit_train_size: Optional cap on the number of training samples. If None
            (default), the full train split is used.
        limit_test_size: Optional cap on the number of test samples. If None (default),
            the full test split is used.
        epochs: Number of probe training epochs. Defaults to 50.
        seed: Seed for optional subset sampling and the probe's weight initialization,
            dropout, and batch shuffling. Defaults to 42.
        data_dir: Hugging Face download directory for the raw dataset. If None, the
            Hugging Face default is used.

    Raises:
        ValueError: If limit_train_size, limit_test_size, or epochs is not a positive
            integer.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        limit_train_size: int | None = None,
        limit_test_size: int | None = None,
        epochs: int = 50,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize VCTKReconstructionBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
        train_data = VCTKDataset(split="train", data_dir=data_dir)
        test_data = VCTKDataset(split="test", data_dir=data_dir)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=train_data,
            test_dataset=test_data,
            sample_rate=16000,
            length=48000,
            normalize=True,
            limit_train_size=limit_train_size,
            limit_test_size=limit_test_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=_WaveformTargetDataset(train_ds),
            test_dataset=_WaveformTargetDataset(test_ds),
            task=GenerativeWaveformTask(
                probe=TransformerWaveformProbe(
                    d_model=256,
                    nhead=4,
                    num_layers=4,
                    dim_feedforward=1024,
                    dropout=0.1,
                    stride=320,
                    kernel_size=640,
                    epochs=epochs,
                    batch_size=32,
                    lr=3e-4,
                    seed=seed,
                ),
                target_key="target_waveform",
            ),
        )
