"""Utilities for sequence modeling: edit distance metrics and vocabulary mapping."""

from collections.abc import Sequence
from typing import Any


def levenshtein_distance(ref: Sequence[Any], hyp: Sequence[Any]) -> int:
    """Compute the Levenshtein (edit) distance between reference and hypothesis sequences.

    Returns the minimum number of insertions, deletions, and substitutions
    required to transform hyp into ref.

    Args:
        ref: Ground truth reference token sequence.
        hyp: Predicted hypothesis token sequence.

    Returns:
        int: Total edit distance.
    """
    dp = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        prev, dp[0] = dp[0], i
        for j, h in enumerate(hyp, start=1):
            prev, dp[j] = (
                dp[j],
                prev if r == h else 1 + min(prev, dp[j], dp[j - 1]),
            )
    return dp[-1]


def compute_token_error_rate(
    references: Sequence[Sequence[Any]],
    hypotheses: Sequence[Sequence[Any]],
) -> tuple[float, float]:
    """Compute the token error rate and the exact-match sequence accuracy.

    The token error rate is the total edit distance divided by the total reference
    length (e.g. phoneme or word error rate).

    Args:
        references: Collection of ground truth reference token sequences.
        hypotheses: Collection of predicted hypothesis token sequences.

    Returns:
        tuple[float, float]: (token_error_rate, sequence_accuracy)
    """
    total_errors = sum(
        levenshtein_distance(ref, hyp)
        for ref, hyp in zip(references, hypotheses, strict=True)
    )
    total_ref_len = sum(len(ref) for ref in references)
    exact_matches = sum(
        list(ref) == list(hyp) for ref, hyp in zip(references, hypotheses, strict=True)
    )
    ter = float(total_errors / max(1, total_ref_len))
    acc = float(exact_matches / max(1, len(references)))
    return ter, acc


def split_words(tokens: Sequence[str], delimiter: str) -> list[str]:
    """Join character tokens and split the result into words.

    Args:
        tokens: Sequence of string tokens (e.g. characters including the delimiter).
        delimiter: String separating words in the joined tokens (e.g. a space).

    Returns:
        list[str]: Non-empty words.
    """
    return [word for word in "".join(tokens).split(delimiter) if word]


class Vocabulary:
    """Mapping between raw tokens and contiguous integer IDs (sorted token order)."""

    def __init__(self, sequences: Sequence[Sequence[Any]]):
        """Build the vocabulary from all tokens in the given sequences.

        Args:
            sequences: Token sequences used to build the vocabulary.
        """
        self.tokens: list[Any] = sorted({tok for seq in sequences for tok in seq})
        self.token_to_id: dict[Any, int] = {
            tok: idx for idx, tok in enumerate(self.tokens)
        }

    def __len__(self) -> int:
        """Return the number of distinct tokens."""
        return len(self.tokens)

    def encode(self, sequence: Sequence[Any]) -> list[int]:
        """Convert a sequence of raw tokens to integer IDs.

        Args:
            sequence: Sequence of raw tokens.

        Returns:
            list[int]: List of corresponding token integer IDs.
        """
        return [self.token_to_id[tok] for tok in sequence]

    def decode(self, indices: Sequence[int]) -> list[Any]:
        """Convert a sequence of integer IDs back to raw tokens.

        Args:
            indices: Sequence of integer token IDs.

        Returns:
            list[Any]: List of corresponding original tokens.

        Raises:
            ValueError: If an ID is outside [0, vocabulary size).
        """
        for idx in indices:
            if not 0 <= idx < len(self.tokens):
                raise ValueError(
                    f"Token ID {idx} is out of range for a vocabulary of size {len(self.tokens)}."
                )
        return [self.tokens[idx] for idx in indices]
