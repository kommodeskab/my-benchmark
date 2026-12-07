"""Token sequence prediction task (e.g. phoneme or word recognition)."""

import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from audio_benchmark.dataset import parse_dataset_item, validate_dataset
from audio_benchmark.exceptions import InvalidDatasetError, TaskError
from audio_benchmark.tasks.base import BaseTask, normalize_metric
from audio_benchmark.tasks.sequence_models import BaseSequenceProbe
from audio_benchmark.tasks.sequence_utils import (
    Vocabulary,
    compute_token_error_rate,
    split_words,
)


class SequenceModelingTask(BaseTask):
    """Predict a variable-length token sequence (e.g. phonemes or words) per audio clip.

    A sequence probe (e.g. `CTCSequenceProbe` or `TransformerDecoderProbe`) is trained
    on the full, unpooled representation sequences. The main metric is the token error
    rate. If ``word_delimiter`` is given, the tokens are characters and the word error
    rate is reported in addition.
    """

    metric = "token_error_rate"
    m_max = 0.0

    def __init__(
        self,
        probe: BaseSequenceProbe,
        name: str = "sequence_modeling",
        target_key: str = "tokens",
        word_delimiter: str | None = None,
    ):
        """Initialize the SequenceModelingTask.

        Args:
            probe: Downstream sequence probe.
            name: Identifier of the task.
            target_key: Metadata key holding the list of target tokens.
            word_delimiter: If set, the tokens are strings (e.g. characters) that join
                into text in which this delimiter (e.g. " ") separates words, and the
                word error rate is reported in addition to the token error rate.

        Raises:
            TypeError: If probe is not an instance of BaseSequenceProbe.
            ValueError: If word_delimiter is not None and not a non-empty string.
        """
        super().__init__(name=name)
        if not isinstance(probe, BaseSequenceProbe):
            raise TypeError(
                f"probe must be an instance of BaseSequenceProbe, got {type(probe).__name__}."
            )
        if word_delimiter is not None and (
            not isinstance(word_delimiter, str) or word_delimiter == ""
        ):
            raise ValueError(
                f"word_delimiter must be a non-empty string or None, got {word_delimiter!r}."
            )
        self.probe = probe
        self.target_key = target_key
        self.word_delimiter = word_delimiter

    def validate_dataset(self, dataset: Dataset) -> None:
        """Check that dataset items contain a non-empty list of target tokens.

        Args:
            dataset: Dataset to validate.

        Raises:
            InvalidDatasetError: If items are malformed or the tokens are missing or invalid.
        """
        validate_dataset(dataset, required_metadata_keys=[self.target_key])

        parsed = parse_dataset_item(dataset[0])
        seq = parsed["metadata"][self.target_key]
        if not isinstance(seq, list):
            raise InvalidDatasetError(
                f"Metadata key '{self.target_key}' must be a list of tokens, "
                f"got {type(seq).__name__}."
            )
        if len(seq) == 0:
            raise InvalidDatasetError(
                f"Sample at index 0 has empty sequence for key '{self.target_key}'."
            )

    def _extract_sequences(
        self, metadata: list[dict[str, Any]], prefix: str
    ) -> list[list[Any]]:
        """Return the token sequences of a split."""
        sequences: list[list[Any]] = []
        for idx, meta in enumerate(metadata):
            if self.target_key not in meta:
                raise InvalidDatasetError(
                    f"{prefix} at index {idx} metadata does not contain '{self.target_key}'."
                )
            seq = meta[self.target_key]
            if not isinstance(seq, list):
                raise InvalidDatasetError(
                    f"Target for {prefix.lower()} {idx} must be a list of tokens, got {type(seq).__name__}."
                )
            sequences.append(seq)
        return sequences

    def _prepare_split(
        self,
        representations: torch.Tensor,
        metadata: list[dict[str, Any]],
        split_name: str,
    ) -> tuple[list[torch.Tensor], list[list[Any]]]:
        """Return unpadded per-clip representation views and token sequences."""
        self._validate_split_lengths(representations, metadata, split_name)
        prefix = f"{split_name.capitalize()} sample"
        targets = self._extract_sequences(metadata, prefix)
        # Keep zero-copy views into memory-mapped tensors; probes cast per mini-batch to float32.
        reps = [
            representations[i][: int(meta["rep_length"])]
            if "rep_length" in meta
            else representations[i]
            for i, meta in enumerate(metadata)
        ]
        return reps, targets

    def evaluate(
        self,
        train_representations: torch.Tensor,
        train_metadata: list[dict[str, Any]],
        test_representations: torch.Tensor,
        test_metadata: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Train the probe on train sequences and score it on the test split.

        The vocabulary is built from the train and test token sequences.

        Args:
            train_representations: Tensor of shape (N_train, T', C').
            train_metadata: Metadata dict for each train clip.
            test_representations: Tensor of shape (N_test, T', C').
            test_metadata: Metadata dict for each test clip.

        Returns:
            dict[str, Any]: Token error rate, word error rate (only if ``word_delimiter``
                is set), sequence accuracy and related metrics.

        Raises:
            TaskError: If inputs are inconsistent or the vocabulary is empty.
            InvalidDatasetError: If token sequences are missing or not lists.
        """
        train_reps, raw_train_targets = self._prepare_split(
            train_representations, train_metadata, "train"
        )
        test_reps, raw_test_targets = self._prepare_split(
            test_representations, test_metadata, "test"
        )

        vocab = Vocabulary(raw_train_targets + raw_test_targets)
        vocab_size = len(vocab)
        if vocab_size < 1:
            raise TaskError("Target vocabulary is empty.")

        encoded_train_targets = [vocab.encode(seq) for seq in raw_train_targets]

        start_time = time.perf_counter()
        self.probe.fit(train_reps, encoded_train_targets, vocab_size=vocab_size)
        training_time = float(time.perf_counter() - start_time)

        pred_id_sequences = self.probe.predict(test_reps)
        pred_tokens = [vocab.decode(ids) for ids in pred_id_sequences]

        ter, seq_acc = compute_token_error_rate(raw_test_targets, pred_tokens)
        baseline_ter, _ = compute_token_error_rate(
            raw_test_targets, [[] for _ in raw_test_targets]
        )
        word_metrics: dict[str, Any] = {}
        if self.word_delimiter is not None:
            word_metrics["word_error_rate"], _ = compute_token_error_rate(
                [split_words(seq, self.word_delimiter) for seq in raw_test_targets],
                [split_words(seq, self.word_delimiter) for seq in pred_tokens],
            )

        return {
            "task": self.name,
            "probe": type(self.probe).__name__,
            "token_error_rate": ter,
            **word_metrics,
            "sequence_accuracy": seq_acc,
            "value": ter,
            "baseline_value": baseline_ter,
            "normalized_value": normalize_metric(ter, baseline_ter, self.m_max),
            "main_metric": self.metric,
            "training_time": training_time,
        }

    def examine_data(
        self,
        dataset: Dataset,
        testset: Dataset | None = None,
    ) -> dict[str, Any]:
        """Summarize vocabulary and sequence lengths, with an empty-prediction baseline.

        Args:
            dataset: Training dataset.
            testset: Optional test dataset. If None, the baseline is scored on the
                training dataset.

        Returns:
            dict[str, Any]: Dataset statistics and baseline metrics.

        Raises:
            TaskError: If the vocabulary is empty.
        """
        train_metadata, test_metadata = self._load_examine_metadata(dataset, testset)
        raw_train_targets = self._extract_sequences(train_metadata, "Train sample")
        raw_test_targets = (
            self._extract_sequences(test_metadata, "Test sample")
            if testset is not None
            else raw_train_targets
        )
        all_targets = (
            raw_train_targets + raw_test_targets
            if testset is not None
            else raw_train_targets
        )

        vocab = Vocabulary(all_targets)
        vocab_size = len(vocab)
        if vocab_size < 1:
            raise TaskError("Target vocabulary is empty.")

        seq_lengths = [len(seq) for seq in all_targets]
        pred_empty = [[] for _ in raw_test_targets]
        baseline_ter, baseline_seq_acc = compute_token_error_rate(
            raw_test_targets, pred_empty
        )

        return {
            "task": self.name,
            "total_clips": len(all_targets),
            "train_clips": len(train_metadata),
            "test_clips": len(test_metadata) if testset is not None else 0,
            "vocab_size": int(vocab_size),
            "vocabulary": list(vocab.tokens),
            "target_key": self.target_key,
            "min_sequence_length": min(seq_lengths),
            "max_sequence_length": max(seq_lengths),
            "mean_sequence_length": float(np.mean(seq_lengths)),
            "baseline_strategy": "empty_sequence",
            "baseline_metric": self.metric,
            "baseline_value": baseline_ter,
            "baseline_token_error_rate": baseline_ter,
            "baseline_sequence_accuracy": baseline_seq_acc,
        }
