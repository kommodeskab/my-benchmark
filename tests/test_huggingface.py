import pytest
import torch
from transformers import HubertConfig, HubertModel

from audio_benchmark import DummyAudioDataset, HuggingFaceSpeechEncoder
from audio_benchmark.extractor import extract_representations


@pytest.fixture
def tiny_checkpoint(tmp_path) -> str:
    config = HubertConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8, 8),
        conv_kernel=(10, 3),
        conv_stride=(5, 2),
        num_feat_extract_layers=2,
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2,
    )
    HubertModel(config).save_pretrained(tmp_path)
    return str(tmp_path)


def test_encoder_returns_selected_layers_and_is_frozen(tiny_checkpoint: str) -> None:
    encoder = HuggingFaceSpeechEncoder(tiny_checkpoint, layers=[0, 2])
    assert not any(p.requires_grad for p in encoder.parameters())
    out = encoder(torch.randn(3, 1, 4000))
    assert len(out) == 2
    assert all(r.shape[:2] == (3, 16) for r in out)


def test_encoder_works_with_extract_representations(tiny_checkpoint: str) -> None:
    encoder = HuggingFaceSpeechEncoder(tiny_checkpoint, layers=[2])
    dataset = DummyAudioDataset(num_samples=4, audio_length=4000)
    reps, metadata = extract_representations(
        encoder, dataset, batch_size=2, device="cpu", show_progress=False
    )
    assert reps[0].shape[0] == 4 and reps[0].shape[2] == 16
    assert len(metadata) == 4


def test_encoder_rejects_invalid_layers_and_input(tiny_checkpoint: str) -> None:
    with pytest.raises(ValueError):
        HuggingFaceSpeechEncoder(tiny_checkpoint, layers=[])
    with pytest.raises(ValueError):
        HuggingFaceSpeechEncoder(tiny_checkpoint, layers=[3])
    encoder = HuggingFaceSpeechEncoder(tiny_checkpoint, layers=[1])
    with pytest.raises(ValueError):
        encoder(torch.randn(2, 4000))
