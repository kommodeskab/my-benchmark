"""CTC and Transformer-decoder probes for predicting token sequences."""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Self

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from audio_benchmark.utils import PositionalEncoding, resolve_device

BLANK_ID = 0


def _pad_representation_batch(
    reps: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    """Zero-pad variable-length (T'_i, C') tensors to the longest sequence in the batch.

    Args:
        reps: Sequence of 2D tensors of shape (T'_i, C').

    Returns:
        tuple[torch.Tensor, list[int], torch.Tensor]:
            - padded_reps: Tensor of shape (B, max_T', C').
            - lengths: List of unpadded sequence lengths T'_i.
            - memory_key_padding_mask: Boolean tensor of shape (B, max_T') where True indicates padded positions.
    """
    lengths = [int(r.shape[0]) for r in reps]
    max_len = max(lengths)
    stacked = nn.utils.rnn.pad_sequence(
        [r.to(torch.float32) for r in reps], batch_first=True
    )
    memory_key_padding_mask = torch.arange(max_len).unsqueeze(0) >= torch.tensor(
        lengths
    ).unsqueeze(1)
    return stacked, lengths, memory_key_padding_mask


class BaseSequenceProbe(ABC):
    """Abstract base class for downstream sequence probes."""

    @abstractmethod
    def fit(
        self,
        X: list[torch.Tensor],
        targets: list[list[int]],
        vocab_size: int,
    ) -> Self:
        """Fit the probe on representation sequences and integer token targets.

        Args:
            X: List of 2D representation tensors of shape (T'_i, C').
            targets: List of target token ID sequences, with IDs in [0, vocab_size).
            vocab_size: Number of distinct tokens.

        Returns:
            Self: The fitted probe.
        """

    @abstractmethod
    def predict(self, X: list[torch.Tensor]) -> list[list[int]]:
        """Predict token ID sequences from representation features X.

        Args:
            X: List of 2D representation tensors of shape (T'_i, C').

        Returns:
            list[list[int]]: Predicted token ID sequences, one per sample.
        """


class _TorchCTCProbe(nn.Module):
    """Linear projection to CTC classes: the blank (BLANK_ID) followed by token IDs shifted by 1."""

    def __init__(self, in_dim: int, vocab_size: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, vocab_size + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.linear(x)
        log_probs = nn.functional.log_softmax(logits, dim=-1)
        # nn.CTCLoss expects (T, B, C).
        return log_probs.transpose(0, 1)

    def greedy_decode(self, x: torch.Tensor, lengths: Sequence[int]) -> list[list[int]]:
        self.eval()
        with torch.inference_mode():
            preds = self.linear(x).argmax(dim=-1).cpu().numpy()

        decoded_batch: list[list[int]] = []
        for seq, length in zip(preds, lengths, strict=True):
            collapsed: list[int] = []
            prev_token = None
            for tok in seq[:length]:
                if tok != prev_token:
                    if tok != BLANK_ID:
                        collapsed.append(int(tok - 1))
                    prev_token = tok
            decoded_batch.append(collapsed)
        return decoded_batch


def _collate_ctc_batch(
    batch: list[tuple[torch.Tensor, list[int]]],
) -> tuple[torch.Tensor, list[int], list[list[int]]]:
    """Collate batch for CTC training with dynamic representation zero-padding."""
    reps, lengths, _ = _pad_representation_batch([x[0] for x in batch])
    targets = [x[1] for x in batch]
    return reps, lengths, targets


class CTCSequenceProbe(BaseSequenceProbe):
    """Linear projection trained with Connectionist Temporal Classification (CTC) loss.

    Weight initialization and batch shuffling use the global torch RNG.
    """

    def __init__(
        self,
        epochs: int = 25,
        batch_size: int = 16,
        lr: float = 1e-3,
        device: str | torch.device = "auto",
        show_progress: bool = True,
    ):
        """Initialize the CTC probe.

        Args:
            epochs: Number of training epochs.
            batch_size: Batch size for training and prediction.
            lr: Adam learning rate.
            device: Device to train on ('auto', 'cpu', 'cuda', ...).
            show_progress: Whether to show a progress bar during training.
        """
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = resolve_device(device)
        self.show_progress = show_progress
        self.model: _TorchCTCProbe | None = None

    def fit(
        self,
        X: list[torch.Tensor],
        targets: list[list[int]],
        vocab_size: int,
    ) -> Self:
        """Fit the CTC probe on representation sequences and token targets.

        Args:
            X: List of 2D representation tensors of shape (T'_i, C').
            targets: List of target token ID sequences, with IDs in [0, vocab_size).
            vocab_size: Number of distinct tokens.

        Returns:
            Self: The fitted probe.

        Raises:
            ValueError: If X is empty or X and targets differ in length.
        """
        if not X:
            raise ValueError("Cannot fit CTCSequenceProbe on empty input.")
        if len(X) != len(targets):
            raise ValueError(
                f"Length mismatch: {len(X)} representations vs {len(targets)} target sequences."
            )
        in_dim = X[0].shape[-1]
        self.model = _TorchCTCProbe(in_dim=in_dim, vocab_size=vocab_size).to(
            self.device
        )

        pairs = list(zip(X, targets, strict=True))
        loader = DataLoader(
            pairs,  # type: ignore[arg-type]
            batch_size=max(1, min(self.batch_size, len(pairs))),
            shuffle=True,
            collate_fn=_collate_ctc_batch,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)

        self.model.train()
        pbar = tqdm(
            range(self.epochs),
            desc="Training CTC Probe",
            disable=not self.show_progress,
            leave=False,
        )
        for _ in pbar:
            total_loss = 0.0
            for batch_reps, rep_lengths, batch_targets in loader:
                batch_reps = batch_reps.to(self.device)
                # Token IDs are shifted by 1 to make room for the blank class.
                shifted_targets = [[tok + 1 for tok in seq] for seq in batch_targets]
                flat_targets = torch.tensor(
                    [tok for seq in shifted_targets for tok in seq],
                    dtype=torch.long,
                )
                input_lengths = torch.tensor(rep_lengths, dtype=torch.long)
                target_lengths = torch.tensor(
                    [len(seq) for seq in shifted_targets], dtype=torch.long
                )

                optimizer.zero_grad()
                log_probs = self.model(batch_reps)
                loss = criterion(log_probs, flat_targets, input_lengths, target_lengths)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
            pbar.set_postfix(loss=f"{total_loss / max(1, len(loader)):.4f}")

        return self

    def predict(self, X: list[torch.Tensor]) -> list[list[int]]:
        """Predict token ID sequences by greedy CTC decoding.

        Args:
            X: List of 2D representation tensors of shape (T'_i, C').

        Returns:
            list[list[int]]: Predicted token ID sequences.

        Raises:
            RuntimeError: If the probe has not been fitted.
        """
        if self.model is None:
            raise RuntimeError("CTCSequenceProbe has not been fitted yet.")
        if not X:
            return []
        results: list[list[int]] = []
        step = max(1, self.batch_size)
        for start in range(0, len(X), step):
            padded_reps, lengths, _ = _pad_representation_batch(X[start : start + step])
            results.extend(
                self.model.greedy_decode(padded_reps.to(self.device), lengths=lengths)
            )
        return results


class _TorchTransformerDecoder(nn.Module):
    """Autoregressive Transformer decoder cross-attending to representation sequences.

    Token IDs are shifted by NUM_SPECIAL to make room for the PAD, SOS and EOS tokens.
    """

    PAD_ID = 0
    SOS_ID = 1
    EOS_ID = 2
    NUM_SPECIAL = 3

    def __init__(
        self,
        in_dim: int,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
    ):
        super().__init__()
        self.total_tokens = vocab_size + self.NUM_SPECIAL
        self.d_model = d_model

        self.memory_proj = (
            nn.Linear(in_dim, d_model) if in_dim != d_model else nn.Identity()
        )
        self.token_embedding = nn.Embedding(
            self.total_tokens, d_model, padding_idx=self.PAD_ID
        )
        self.pos_encoder = PositionalEncoding(d_model=d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, self.total_tokens)

    def forward(
        self,
        memory: torch.Tensor,
        tgt: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(1), device=tgt.device, dtype=torch.bool
        )
        proj_memory = self.pos_encoder(self.memory_proj(memory))
        tgt_embed = self.pos_encoder(
            self.token_embedding(tgt) * math.sqrt(self.d_model)
        )
        out = self.decoder(
            tgt=tgt_embed,
            memory=proj_memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.output_proj(out)

    def generate(
        self,
        memory: torch.Tensor,
        max_len: int,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> list[list[int]]:
        self.eval()
        device = memory.device
        batch_size = memory.size(0)

        generated = torch.full(
            (batch_size, 1), self.SOS_ID, dtype=torch.long, device=device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        with torch.inference_mode():
            for _ in range(max_len):
                logits = self.forward(
                    memory=memory,
                    tgt=generated,
                    memory_key_padding_mask=memory_key_padding_mask,
                )
                next_tokens = logits[:, -1, :].argmax(dim=-1)
                finished = finished | (next_tokens == self.EOS_ID)
                generated = torch.cat([generated, next_tokens.unsqueeze(1)], dim=1)
                if finished.all():
                    break

        decoded_batch: list[list[int]] = []
        for seq in generated.cpu().numpy():
            toks: list[int] = []
            for tok in seq[1:]:
                if tok == self.EOS_ID:
                    break
                if tok >= self.NUM_SPECIAL:
                    toks.append(int(tok - self.NUM_SPECIAL))
            decoded_batch.append(toks)
        return decoded_batch


def _collate_transformer_batch(
    batch: list[tuple[torch.Tensor, list[int]]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate padded representations, teacher-forcing inputs, targets and padding masks."""
    reps, _, memory_padding_mask = _pad_representation_batch(
        [item[0] for item in batch]
    )
    targets = [item[1] for item in batch]

    max_len = max(len(t) for t in targets)
    batch_size = len(batch)
    pad_id = _TorchTransformerDecoder.PAD_ID
    sos_id = _TorchTransformerDecoder.SOS_ID
    eos_id = _TorchTransformerDecoder.EOS_ID
    num_special = _TorchTransformerDecoder.NUM_SPECIAL

    dec_input = torch.full((batch_size, max_len + 1), pad_id, dtype=torch.long)
    dec_target = torch.full((batch_size, max_len + 1), pad_id, dtype=torch.long)
    padding_mask = torch.zeros((batch_size, max_len + 1), dtype=torch.bool)

    for i, seq in enumerate(targets):
        shifted_seq = torch.tensor([tok + num_special for tok in seq], dtype=torch.long)
        seq_len = len(shifted_seq)
        dec_input[i, 0] = sos_id
        if seq_len > 0:
            dec_input[i, 1 : seq_len + 1] = shifted_seq
            dec_target[i, :seq_len] = shifted_seq
        dec_target[i, seq_len] = eos_id
        padding_mask[i, seq_len + 1 :] = True

    return reps, dec_input, dec_target, padding_mask, memory_padding_mask


class TransformerDecoderProbe(BaseSequenceProbe):
    """Autoregressive Transformer decoder probe that cross-attends to the representations.

    Trained with teacher forcing and decoded greedily. Sinusoidal positional encodings are
    added to both the representation sequence and the target embeddings. ``fit`` seeds
    the global torch RNG with ``seed`` (weight initialization, dropout and batch
    shuffling), so repeated fits on the same data give the same probe.
    """

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        epochs: int = 25,
        batch_size: int = 16,
        lr: float = 1e-3,
        seed: int = 42,
        device: str | torch.device = "auto",
        show_progress: bool = True,
    ):
        """Initialize the Transformer decoder probe.

        Args:
            d_model: Decoder embedding and hidden dimension.
            nhead: Number of attention heads.
            num_layers: Number of decoder layers.
            dim_feedforward: Hidden dimension of the feedforward layers.
            dropout: Dropout probability.
            epochs: Number of training epochs.
            batch_size: Batch size for training and prediction.
            lr: Adam learning rate.
            seed: Seed for the global torch RNG, set at the start of ``fit``.
            device: Device to train on ('auto', 'cpu', 'cuda', ...).
            show_progress: Whether to show a progress bar during training.

        Raises:
            ValueError: If d_model is not divisible by nhead.
            TypeError: If seed is not an integer.
        """
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an integer, got {seed!r}")
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})."
            )
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = resolve_device(device)
        self.show_progress = show_progress
        self.model: _TorchTransformerDecoder | None = None
        self.max_gen_len: int | None = None

    def fit(
        self,
        X: list[torch.Tensor],
        targets: list[list[int]],
        vocab_size: int,
    ) -> Self:
        """Fit the decoder on representation sequences and token targets.

        Args:
            X: List of 2D representation tensors of shape (T'_i, C').
            targets: List of target token ID sequences, with IDs in [0, vocab_size).
            vocab_size: Number of distinct tokens.

        Returns:
            Self: The fitted probe.

        Raises:
            ValueError: If X is empty or X and targets differ in length.
        """
        if not X:
            raise ValueError("Cannot fit TransformerDecoderProbe on empty input.")
        if len(X) != len(targets):
            raise ValueError(
                f"Length mismatch: {len(X)} representations vs {len(targets)} target sequences."
            )
        torch.manual_seed(self.seed)
        in_dim = X[0].shape[-1]
        self.model = _TorchTransformerDecoder(
            in_dim=in_dim,
            vocab_size=vocab_size,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
        ).to(self.device)

        self.max_gen_len = max(len(t) for t in targets) + 15

        pairs = list(zip(X, targets, strict=True))
        loader = DataLoader(
            pairs,  # type: ignore[arg-type]
            batch_size=max(1, min(self.batch_size, len(pairs))),
            shuffle=True,
            collate_fn=_collate_transformer_batch,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss(ignore_index=_TorchTransformerDecoder.PAD_ID)

        self.model.train()
        pbar = tqdm(
            range(self.epochs),
            desc="Training Transformer Probe",
            disable=not self.show_progress,
            leave=False,
        )
        for _ in pbar:
            total_loss = 0.0
            for (
                batch_reps,
                dec_in,
                dec_tgt,
                padding_mask,
                memory_padding_mask,
            ) in loader:
                optimizer.zero_grad()
                logits = self.model(
                    memory=batch_reps.to(self.device),
                    tgt=dec_in.to(self.device),
                    tgt_key_padding_mask=padding_mask.to(self.device),
                    memory_key_padding_mask=memory_padding_mask.to(self.device),
                )
                loss = criterion(
                    logits.reshape(-1, self.model.total_tokens),
                    dec_tgt.to(self.device).reshape(-1),
                )
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
            pbar.set_postfix(loss=f"{total_loss / max(1, len(loader)):.4f}")

        return self

    def predict(self, X: list[torch.Tensor]) -> list[list[int]]:
        """Predict token ID sequences by greedy autoregressive decoding.

        Decoding stops at EOS or after the longest training sequence length + 15 tokens.

        Args:
            X: List of 2D representation tensors of shape (T'_i, C').

        Returns:
            list[list[int]]: Predicted token ID sequences.

        Raises:
            RuntimeError: If the probe has not been fitted.
        """
        if self.model is None or self.max_gen_len is None:
            raise RuntimeError("TransformerDecoderProbe has not been fitted yet.")
        if not X:
            return []
        results: list[list[int]] = []
        step = max(1, self.batch_size)
        for start in range(0, len(X), step):
            padded_reps, _, memory_padding_mask = _pad_representation_batch(
                X[start : start + step]
            )
            results.extend(
                self.model.generate(
                    padded_reps.to(self.device),
                    max_len=self.max_gen_len,
                    memory_key_padding_mask=memory_padding_mask.to(self.device),
                )
            )
        return results
