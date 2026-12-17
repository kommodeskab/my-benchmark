"""Pre-defined TIMIT benchmarks: speech duration regression and phoneme/text sequence modeling."""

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

    - Data: TIMIT (private Hugging Face repo "Andemand11/TIMIT"; a Hugging Face token with
      access is required), standard train (3,696 clips) and test (1,344 clips) splits
      without the SA sentences.
    - Audio: 16 kHz, normalized to zero mean and unit variance and zero-padded to
      128,000 samples (8 s, longer than every TIMIT clip, so nothing is cropped).
    - Task: ``GlobalRegressionTask`` on ``speech_duration`` (seconds from the first word
      onset to the last word offset) with a ``TransformerBenchmarkRegressor`` head on the
      unpooled sequence. Main metric: R^2.

    The Transformer head is initialized and trained with torch's global random number
    generator and is not seeded by this benchmark. Call ``torch.manual_seed`` before
    ``run`` for reproducible results.

    Args:
        limit_train_size: Optional cap on the number of training samples. Defaults to 256; None uses the full split. The subset is a
            deterministic random permutation drawn with ``seed``.
        limit_test_size: Optional cap on the number of test samples, sampled like the
            training subset. If None, the full test split is used.
        seed: Seed for subset sampling when a size limit is set. Defaults to 42.
        data_dir: Hugging Face download directory for the raw dataset. If None, the
            Hugging Face default is used.

    Raises:
        ValueError: If limit_train_size or limit_test_size is non-positive.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        limit_train_size: int | None = 256,
        limit_test_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize TIMITSpeechDurationRegressionBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=TIMITDataset(split="train", data_dir=data_dir),
            test_dataset=TIMITDataset(split="test", data_dir=data_dir),
            sample_rate=16000,
            length=128000,
            normalize=True,
            limit_train_size=limit_train_size,
            limit_test_size=limit_test_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=GlobalRegressionTask(
                regressor=TransformerBenchmarkRegressor(),
                target_key="speech_duration",
            ),
        )


class TIMITPhonemeSequenceModelingBenchmark(AudioBenchmark):
    """TIMIT phoneme sequence modeling benchmark.

    - Data: TIMIT (private Hugging Face repo "Andemand11/TIMIT"; a Hugging Face token with
      access is required), standard train (3,696 clips) and test (1,344 clips) splits
      without the SA sentences.
    - Audio: 16 kHz and normalized to zero mean and unit variance; clips keep
      their full length.
    - Task: ``SequenceModelingTask`` on ``phonemes`` (the 61 TIMIT labels folded to the 39
      classes of Lee & Hon (1989), with silence, closures and the glottal stop removed, so
      only 38 speech phones remain) with a ``TransformerDecoderProbe`` (autoregressive
      Transformer decoder, greedy decoding). Main metric: phoneme error rate (lower is
      better).

    By default the full train and test splits are used. The probe seeds torch's global
    random number generator with ``seed`` when it is fitted.

    Args:
        epochs: Number of probe training epochs. Defaults to 80.
        limit_train_size: Optional cap on the number of training samples. If None, the
            full train split is used. The subset is a deterministic random permutation
            drawn with ``seed``.
        limit_test_size: Optional cap on the number of test samples, sampled like the
            training subset. If None, the full test split is used.
        seed: Seed for subset sampling and for the probe's weight initialization, dropout
            and batch shuffling. Defaults to 42.
        data_dir: Hugging Face download directory for the raw dataset. If None, the
            Hugging Face default is used.

    Raises:
        ValueError: If limit_train_size or limit_test_size is non-positive.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        epochs: int = 80,
        limit_train_size: int | None = None,
        limit_test_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize TIMITPhonemeSequenceModelingBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=TIMITDataset(split="train", data_dir=data_dir),
            test_dataset=TIMITDataset(split="test", data_dir=data_dir),
            sample_rate=16000,
            length=None,
            normalize=True,
            limit_train_size=limit_train_size,
            limit_test_size=limit_test_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=SequenceModelingTask(
                probe=TransformerDecoderProbe(
                    d_model=256,
                    nhead=4,
                    num_layers=4,
                    dim_feedforward=1024,
                    dropout=0.1,
                    epochs=epochs,
                    batch_size=32,
                    lr=3e-4,
                    seed=seed,
                ),
                target_key="phonemes",
            ),
        )


class TIMITTextSequenceModelingBenchmark(AudioBenchmark):
    """TIMIT text (character sequence) modeling benchmark.

    - Data: TIMIT (private Hugging Face repo "Andemand11/TIMIT"; a Hugging Face token with
      access is required), standard train (3,696 clips) and test (1,344 clips) splits
      without the SA sentences.
    - Audio: 16 kHz and normalized to zero mean and unit variance; clips keep
      their full length.
    - Task: ``SequenceModelingTask`` on ``characters`` (the sentence as single characters:
      lowercase letters, apostrophe and space) with a ``TransformerDecoderProbe``
      (autoregressive Transformer decoder, greedy decoding). Main metric: character error
      rate (lower is better); the word error rate is reported as ``word_error_rate`` in
      the result metrics.

    By default the full train and test splits are used. The probe seeds torch's global
    random number generator with ``seed`` when it is fitted.

    Args:
        epochs: Number of probe training epochs. Defaults to 80.
        limit_train_size: Optional cap on the number of training samples. If None, the
            full train split is used. The subset is a deterministic random permutation
            drawn with ``seed``.
        limit_test_size: Optional cap on the number of test samples, sampled like the
            training subset. If None, the full test split is used.
        seed: Seed for subset sampling and for the probe's weight initialization, dropout
            and batch shuffling. Defaults to 42.
        data_dir: Hugging Face download directory for the raw dataset. If None, the
            Hugging Face default is used.

    Raises:
        ValueError: If limit_train_size or limit_test_size is non-positive.
        TypeError: If seed is not an integer.
    """

    def __init__(
        self,
        epochs: int = 80,
        limit_train_size: int | None = None,
        limit_test_size: int | None = None,
        seed: int = 42,
        data_dir: str | Path | None = None,
    ) -> None:
        """Initialize TIMITTextSequenceModelingBenchmark."""
        # Validate before loading the datasets, which may trigger a download.
        validate_subset_args(limit_train_size, limit_test_size, seed)
        train_ds, test_ds = prepare_benchmark_datasets(
            train_dataset=TIMITDataset(split="train", data_dir=data_dir),
            test_dataset=TIMITDataset(split="test", data_dir=data_dir),
            sample_rate=16000,
            length=None,
            normalize=True,
            limit_train_size=limit_train_size,
            limit_test_size=limit_test_size,
            seed=seed,
        )
        super().__init__(
            train_dataset=train_ds,
            test_dataset=test_ds,
            task=SequenceModelingTask(
                probe=TransformerDecoderProbe(
                    d_model=256,
                    nhead=4,
                    num_layers=4,
                    dim_feedforward=1024,
                    dropout=0.1,
                    epochs=epochs,
                    batch_size=32,
                    lr=3e-4,
                    seed=seed,
                ),
                target_key="characters",
                word_delimiter=" ",
            ),
        )
