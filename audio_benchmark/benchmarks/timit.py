"""Pre-defined TIMIT benchmarks: speech duration regression and phoneme/word sequence modeling."""

from pathlib import Path

from audio_benchmark.benchmark import AudioBenchmark
from audio_benchmark.benchmarks._common import prepare_benchmark_datasets
from audio_benchmark.dataset import validate_subset_args
from audio_benchmark.datasets.timit import TIMITDataset
from audio_benchmark.regressors.models import TransformerBenchmarkRegressor
from audio_benchmark.tasks.global_regression import GlobalRegressionTask
from audio_benchmark.tasks.sequence_modeling import SequenceModelingTask
from audio_benchmark.tasks.sequence_models import TransformerDecoderProbe


class TIMITSpeechDurationRegressionBenchmark(AudioBenchmark):
    """TIMIT speech duration regression benchmark.

    - Data: TIMIT (Hugging Face "Andemand11/TIMIT"), its "train" and "test" splits.
    - Audio: resampled to 16 kHz, cropped or zero-padded to 48,000 samples (3 s), and
      normalized to zero mean and unit variance.
    - Task: ``GlobalRegressionTask`` on ``speech_duration`` (seconds from the first word
      onset to the last word offset) with a ``TransformerBenchmarkRegressor`` head on the
      unpooled sequence. Main metric: R^2.

    The target is computed on the full utterance, so it can exceed the 3 s audio window
    the model sees.

    The Transformer head is initialized and trained with torch's global random number
    generator and is not seeded by this benchmark. Call ``torch.manual_seed`` before
    ``run`` for reproducible results.

    Args:
        max_size: Optional cap on the number of samples per split. The subset is a
            deterministic random permutation drawn with ``seed``.
        seed: Seed for subset sampling when ``max_size`` is set. Defaults to 42.
        data_dir: Hugging Face cache directory. If None, the default Hugging Face cache is used.
        cache_dir: Directory for caching representations. Defaults to ".benchmark_cache".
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
        """Initialize TIMITSpeechDurationRegressionBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(max_size, seed)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=TIMITDataset(split="train", data_dir=data_dir),
            test_dataset=TIMITDataset(split="test", data_dir=data_dir),
            train_name="TIMIT train (speech_duration)",
            test_name="TIMIT test (speech_duration)",
            sample_rate=16000,
            length=48000,
            normalize=True,
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=GlobalRegressionTask(
                regressor=TransformerBenchmarkRegressor(),
                target_key="speech_duration",
            ),
            train_name=train_ds.dataset_name,
            test_name=test_ds.dataset_name,
            cache_dir=cache_dir,
            enable_cache=enable_cache,
        )


class TIMITPhonemeSequenceModelingBenchmark(AudioBenchmark):
    """TIMIT phoneme sequence modeling benchmark.

    - Data: TIMIT (Hugging Face "Andemand11/TIMIT"), its "train" and "test" splits.
    - Audio: resampled to 16 kHz and normalized to zero mean and unit variance; clips keep
      their full length.
    - Task: ``SequenceModelingTask`` on ``phonemes`` (phoneme label sequence) with a
      ``TransformerDecoderProbe`` (autoregressive Transformer decoder, greedy decoding).
      Main metric: token error rate (lower is better).

    The Transformer decoder head is initialized and trained with torch's global random number
    generator and is not seeded by this benchmark. Call ``torch.manual_seed`` before
    ``run`` for reproducible results.

    Args:
        max_size: Optional cap on the number of samples per split. The subset is a
            deterministic random permutation drawn with ``seed``.
        seed: Seed for subset sampling when ``max_size`` is set. Defaults to 42.
        data_dir: Hugging Face cache directory. If None, the default Hugging Face cache is used.
        cache_dir: Directory for caching representations. Defaults to ".benchmark_cache".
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
        """Initialize TIMITPhonemeSequenceModelingBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(max_size, seed)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=TIMITDataset(split="train", data_dir=data_dir),
            test_dataset=TIMITDataset(split="test", data_dir=data_dir),
            train_name="TIMIT train (phonemes)",
            test_name="TIMIT test (phonemes)",
            sample_rate=16000,
            length=None,
            normalize=True,
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=SequenceModelingTask(
                probe=TransformerDecoderProbe(),
                target_key="phonemes",
            ),
            train_name=train_ds.dataset_name,
            test_name=test_ds.dataset_name,
            cache_dir=cache_dir,
            enable_cache=enable_cache,
        )


class TIMITTextSequenceModelingBenchmark(AudioBenchmark):
    """TIMIT word sequence modeling benchmark.

    - Data: TIMIT (Hugging Face "Andemand11/TIMIT"), its "train" and "test" splits.
    - Audio: resampled to 16 kHz and normalized to zero mean and unit variance; clips keep
      their full length.
    - Task: ``SequenceModelingTask`` on ``text`` (word sequence) with a
      ``TransformerDecoderProbe`` (autoregressive Transformer decoder, greedy decoding).
      Main metric: token error rate (lower is better).

    The Transformer decoder head is initialized and trained with torch's global random number
    generator and is not seeded by this benchmark. Call ``torch.manual_seed`` before
    ``run`` for reproducible results.

    Args:
        max_size: Optional cap on the number of samples per split. The subset is a
            deterministic random permutation drawn with ``seed``.
        seed: Seed for subset sampling when ``max_size`` is set. Defaults to 42.
        data_dir: Hugging Face cache directory. If None, the default Hugging Face cache is used.
        cache_dir: Directory for caching representations. Defaults to ".benchmark_cache".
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
        """Initialize TIMITTextSequenceModelingBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(max_size, seed)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=TIMITDataset(split="train", data_dir=data_dir),
            test_dataset=TIMITDataset(split="test", data_dir=data_dir),
            train_name="TIMIT train (text)",
            test_name="TIMIT test (text)",
            sample_rate=16000,
            length=None,
            normalize=True,
            max_size=max_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=SequenceModelingTask(
                probe=TransformerDecoderProbe(),
                target_key="text",
            ),
            train_name=train_ds.dataset_name,
            test_name=test_ds.dataset_name,
            cache_dir=cache_dir,
            enable_cache=enable_cache,
        )
