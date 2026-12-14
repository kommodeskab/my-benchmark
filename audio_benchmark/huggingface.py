"""Pretrained Hugging Face speech encoders (wav2vec 2.0, HuBERT, WavLM) as baseline models."""

import torch
from torch import nn
from transformers import AutoModel


class HuggingFaceSpeechEncoder(nn.Module):
    """Frozen pretrained speech encoder exposing selected transformer layers as representations.

    Wraps any Hugging Face speech encoder that takes a raw 16 kHz waveform and returns hidden
    states, such as wav2vec 2.0 (``facebook/wav2vec2-base``), HuBERT
    (``facebook/hubert-base-ls960``) or WavLM (``microsoft/wavlm-base-plus``). Inputs are
    expected to be 16 kHz and already normalized to zero mean and unit variance, which is what
    the pre-defined benchmarks produce. Parameters are frozen.

    Args:
        model_id: Hugging Face model id or local path of the checkpoint.
        layers: Indices into the encoder's hidden states to return, one representation each.
            Index 0 is the output of the feature projection / positional embedding stage and
            index ``num_hidden_layers`` is the last transformer layer.
        data_dir: Download directory for the weights. If None, the Hugging Face default is used.

    Raises:
        TypeError: If ``layers`` contains a non-integer.
        ValueError: If ``layers`` is empty or contains an index outside
            ``[0, num_hidden_layers]``.
    """

    def __init__(
        self,
        model_id: str,
        layers: list[int],
        data_dir: str | None = None,
    ) -> None:
        """Initialize HuggingFaceSpeechEncoder."""
        super().__init__()
        if len(layers) == 0:
            raise ValueError("layers must be a non-empty list of layer indices.")
        self.model = AutoModel.from_pretrained(model_id, cache_dir=data_dir)
        num_states = self.model.config.num_hidden_layers + 1
        for layer in layers:
            if isinstance(layer, bool) or not isinstance(layer, int):
                raise TypeError(f"layers must contain integers, got {layer!r}.")
            if not 0 <= layer < num_states:
                raise ValueError(
                    f"Layer index {layer} is out of range for {model_id} "
                    f"(valid indices: 0 to {num_states - 1})."
                )
        self.layers = list(layers)
        self.model.requires_grad_(False)
        self.model.eval()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Compute the selected hidden states.

        Args:
            x: Audio tensor of shape (B, 1, T) sampled at 16 kHz.

        Returns:
            list[torch.Tensor]: One tensor of shape (B, C, T') per entry of ``layers``.

        Raises:
            ValueError: If ``x`` does not have shape (B, 1, T).
        """
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(f"x must have shape (B, 1, T), got {tuple(x.shape)}.")
        hidden_states = self.model(x[:, 0], output_hidden_states=True).hidden_states
        return [hidden_states[layer].transpose(1, 2) for layer in self.layers]
