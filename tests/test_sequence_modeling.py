"""Tests for SequenceModelingTask, CTC probe, Transformer Decoder probe, and sequence utilities."""

import pytest
import torch
from helpers import MetadataDataset

from audio_benchmark import (
    BaseSequenceProbe,
    CTCSequenceProbe,
    SequenceModelingTask,
    TransformerDecoderProbe,
    compute_token_error_rate,
)
from audio_benchmark.exceptions import InvalidDatasetError
from audio_benchmark.tasks.sequence_utils import (
    Vocabulary,
    levenshtein_distance,
    split_words,
)


def test_levenshtein_distance():
    # Identity
    assert levenshtein_distance([], []) == 0
    assert levenshtein_distance(["a", "b"], ["a", "b"]) == 0

    # Insertions & deletions
    assert levenshtein_distance([], ["a", "b"]) == 2
    assert levenshtein_distance(["a", "b"], []) == 2
    assert levenshtein_distance(["a"], ["a", "b"]) == 1

    # Substitutions
    assert levenshtein_distance(["a", "b"], ["a", "c"]) == 1

    # Classic kitten -> sitting (3 edits: k->s, e->i, +g)
    assert levenshtein_distance(list("kitten"), list("sitting")) == 3


def test_compute_token_error_rate():
    refs = [["a", "b", "c"], ["d", "e"]]
    hyps = [["a", "b", "c"], ["d", "e"]]
    ter, acc = compute_token_error_rate(refs, hyps)
    assert ter == 0.0
    assert acc == 1.0

    # 1 error in 5 tokens total (edit distance 1 on second sequence)
    hyps_with_error = [["a", "b", "c"], ["d", "f"]]
    ter, acc = compute_token_error_rate(refs, hyps_with_error)
    assert pytest.approx(ter) == 1.0 / 5.0
    assert acc == 0.5


def test_vocabulary_encoding_decoding():
    sequences = [["ph_0", "ph_1"], ["ph_1", "ph_2"]]
    vocab = Vocabulary(sequences)

    assert len(vocab) == 3
    encoded = vocab.encode(["ph_0", "ph_2"])
    assert len(encoded) == 2
    decoded = vocab.decode(encoded)
    assert decoded == ["ph_0", "ph_2"]


@pytest.mark.parametrize(
    "metadata, match",
    [
        ({"id": 0}, "missing required key"),
        ({"tokens": 123}, "must be a list of tokens"),
        ({"tokens": []}, "empty sequence"),
    ],
)
def test_dataset_validation_rejects_invalid_tokens(metadata, match):
    task = SequenceModelingTask(probe=CTCSequenceProbe())
    with pytest.raises(InvalidDatasetError, match=match):
        task.validate_dataset(MetadataDataset([metadata] * 4))


def test_sequence_modeling_ctc():
    probe = CTCSequenceProbe(
        epochs=1,
        batch_size=4,
        device="cpu",
    )
    task = SequenceModelingTask(probe=probe)

    train_reps = torch.randn(6, 10, 16)
    train_meta = [
        {"tokens": [f"tok_{(i + k) % 3}" for k in range(2 + (i % 2))]} for i in range(6)
    ]
    test_reps = torch.randn(2, 10, 16)
    test_meta = [
        {"tokens": [f"tok_{(i + k) % 3}" for k in range(2 + (i % 2))]} for i in range(2)
    ]

    # Test examine_data
    info = task.examine_data(MetadataDataset(train_meta), MetadataDataset(test_meta))
    assert info["train_clips"] == 6
    assert info["test_clips"] == 2
    assert info["vocab_size"] == 3
    assert info["baseline_strategy"] == "empty_sequence"
    assert info["baseline_metric"] == "token_error_rate"
    assert info["baseline_value"] == 1.0
    assert info["baseline_token_error_rate"] == 1.0
    assert info["baseline_sequence_accuracy"] == 0.0

    res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
    assert res["task"] == "sequence_modeling"
    assert res["probe"] == "CTCSequenceProbe"
    assert 0.0 <= res["sequence_accuracy"] <= 1.0
    assert res["token_error_rate"] >= 0.0
    assert "training_time" in res
    assert res["training_time"] >= 0.0


def test_sequence_modeling_transformer():
    probe = TransformerDecoderProbe(
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        epochs=1,
        batch_size=4,
        device="cpu",
    )
    task = SequenceModelingTask(probe=probe)

    train_reps = torch.randn(6, 10, 16)
    train_meta = [
        {"tokens": [f"tok_{(i + k) % 3}" for k in range(2 + (i % 2))]} for i in range(6)
    ]
    test_reps = torch.randn(2, 10, 16)
    test_meta = [
        {"tokens": [f"tok_{(i + k) % 3}" for k in range(2 + (i % 2))]} for i in range(2)
    ]

    res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
    assert res["task"] == "sequence_modeling"
    assert res["probe"] == "TransformerDecoderProbe"
    assert 0.0 <= res["sequence_accuracy"] <= 1.0
    assert res["token_error_rate"] >= 0.0
    assert "training_time" in res
    assert res["training_time"] >= 0.0


def test_sequence_probes_variable_length_representations():
    """Verify dynamic per-batch zero-padding and masking for variable-length representations."""
    train_reps = [
        torch.randn(5, 16),
        torch.randn(12, 16),
        torch.randn(8, 16),
        torch.randn(15, 16),
    ]
    targets = [[0, 1], [1, 2, 0], [2], [0, 1, 2]]
    test_reps = [torch.randn(6, 16), torch.randn(14, 16)]

    tf_probe = TransformerDecoderProbe(
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        epochs=1,
        batch_size=2,
        device="cpu",
        show_progress=False,
    )
    tf_probe.fit(train_reps, targets, vocab_size=3)
    tf_preds = tf_probe.predict(test_reps)
    assert len(tf_preds) == 2

    ctc_probe = CTCSequenceProbe(
        epochs=1,
        batch_size=2,
        device="cpu",
        show_progress=False,
    )
    ctc_probe.fit(train_reps, targets, vocab_size=3)
    ctc_preds = ctc_probe.predict(test_reps)
    assert len(ctc_preds) == 2


def test_sequence_modeling_task_with_rep_length_slicing():
    """Verify SequenceModelingTask slices representations to rep_length before probe fitting."""
    probe = TransformerDecoderProbe(
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        epochs=1,
        batch_size=2,
        device="cpu",
        show_progress=False,
    )
    task = SequenceModelingTask(probe=probe)

    train_reps = torch.randn(4, 20, 16)
    train_meta = [
        {"tokens": ["a", "b"], "rep_length": 6},
        {"tokens": ["b", "c"], "rep_length": 14},
        {"tokens": ["a"], "rep_length": 9},
        {"tokens": ["c", "a"], "rep_length": 20},
    ]
    test_reps = torch.randn(2, 20, 16)
    test_meta = [
        {"tokens": ["a", "b"], "rep_length": 8},
        {"tokens": ["b", "c"], "rep_length": 18},
    ]

    res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
    assert res["task"] == "sequence_modeling"
    assert res["probe"] == "TransformerDecoderProbe"
    assert 0.0 <= res["sequence_accuracy"] <= 1.0


def test_sequence_modeling_accepts_float16_and_validates_lengths():
    from audio_benchmark.exceptions import TaskError

    train_reps = torch.randn(4, 12, 8, dtype=torch.float16)
    train_meta = [{"tokens": ["a", "b"], "rep_length": 6 + i} for i in range(4)]
    test_reps = torch.randn(2, 12, 8, dtype=torch.float16)
    test_meta = [{"tokens": ["a", "b"], "rep_length": 8} for _ in range(2)]

    for probe in (
        CTCSequenceProbe(epochs=1, batch_size=2, device="cpu", show_progress=False),
        TransformerDecoderProbe(
            d_model=8,
            nhead=2,
            num_layers=1,
            dim_feedforward=16,
            epochs=1,
            batch_size=2,
            device="cpu",
            show_progress=False,
        ),
    ):
        task = SequenceModelingTask(probe=probe)
        res = task.evaluate(train_reps, train_meta, test_reps, test_meta)
        assert res["token_error_rate"] >= 0.0

    with pytest.raises(TaskError, match="Length mismatch"):
        SequenceModelingTask(probe=CTCSequenceProbe(epochs=1, device="cpu")).evaluate(
            train_reps, train_meta[:2], test_reps, test_meta
        )


def test_sequence_modeling_accepts_list_of_2d_tensors_and_validates_probes():
    train_list = [torch.randn(5, 8), torch.randn(9, 8)]
    train_meta = [{"tokens": ["a", "b"]}, {"tokens": ["b"]}]
    test_list = [torch.randn(6, 8)]
    test_meta = [{"tokens": ["a"]}]

    task = SequenceModelingTask(
        probe=CTCSequenceProbe(
            epochs=1, batch_size=2, device="cpu", show_progress=False
        )
    )
    res = task.evaluate(train_list, train_meta, test_list, test_meta)
    assert res["token_error_rate"] >= 0.0

    with pytest.raises(ValueError, match="divisible by nhead"):
        TransformerDecoderProbe(d_model=10, nhead=4)

    with pytest.raises(ValueError, match="Length mismatch"):
        CTCSequenceProbe(epochs=1, device="cpu").fit(train_list, [[0]], vocab_size=2)


def test_split_words_joins_characters_and_drops_empty_words():
    assert split_words(list("ab  cd "), " ") == ["ab", "cd"]
    assert split_words([], " ") == []


class _FixedPredictionProbe(BaseSequenceProbe):
    def __init__(self, predictions):
        self.predictions = predictions

    def fit(self, X, y, vocab_size):
        pass

    def predict(self, X):
        return self.predictions


def test_word_error_rate_is_reported_next_to_character_error_rate():
    # Vocabulary (sorted): " "=0, a=1, b=2, c=3, d=4, x=5. Prediction "ab cx" for "ab cd".
    task = SequenceModelingTask(
        probe=_FixedPredictionProbe([[1, 2, 0, 3, 5]]),
        target_key="characters",
        word_delimiter=" ",
    )
    train_meta = [{"characters": list("ab cx")}]
    test_meta = [{"characters": list("ab cd")}]

    res = task.evaluate(
        torch.randn(1, 4, 8), train_meta, torch.randn(1, 4, 8), test_meta
    )

    assert res["token_error_rate"] == pytest.approx(1 / 5)
    assert res["word_error_rate"] == pytest.approx(1 / 2)


def test_word_error_rate_absent_without_delimiter_and_invalid_delimiter_raises():
    probe = _FixedPredictionProbe([[0]])
    task = SequenceModelingTask(probe=probe, target_key="characters")
    meta = [{"characters": ["a"]}]
    res = task.evaluate(torch.randn(1, 4, 8), meta, torch.randn(1, 4, 8), meta)
    assert "word_error_rate" not in res

    with pytest.raises(ValueError, match="word_delimiter must be a non-empty string"):
        SequenceModelingTask(probe=probe, word_delimiter="")


def _fit_decoder_probe(seed: int) -> TransformerDecoderProbe:
    reps = [
        torch.randn(6, 8, generator=torch.Generator().manual_seed(i)) for i in range(4)
    ]
    targets = [[0, 1, 2], [2, 1], [0, 0, 1], [1, 2, 0]]
    probe = TransformerDecoderProbe(
        d_model=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        epochs=2,
        batch_size=2,
        seed=seed,
        device="cpu",
        show_progress=False,
    )
    return probe.fit(reps, targets, vocab_size=3)


def test_transformer_decoder_probe_fit_is_seeded():
    first, same_seed, other_seed = (
        _fit_decoder_probe(0),
        _fit_decoder_probe(0),
        _fit_decoder_probe(1),
    )
    params = lambda p: list(p.model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(params(first), params(same_seed)))
    assert not all(torch.equal(a, b) for a, b in zip(params(first), params(other_seed)))


def test_transformer_decoder_probe_rejects_non_integer_seed():
    with pytest.raises(TypeError, match="seed must be an integer"):
        TransformerDecoderProbe(seed=1.0)
