"""Tests for dataset validation and utilities."""

from collections import Counter

import pytest
import torch
from helpers import MetadataDataset
from torch.utils.data import Dataset, Subset

from audio_benchmark.dataset import (
    BaseDataset,
    collate_audio_batch,
    deterministic_random_subset,
    get_metadata,
    parse_dataset_item,
    stratified_subset,
    validate_dataset,
)
from audio_benchmark.exceptions import InvalidDatasetError


def make_item(**overrides):
    item = {
        "waveform": torch.randn(1, 800),
        "sample_rate": 16000,
        "metadata": {"label": 0},
    }
    item.update(overrides)
    return item


def test_parse_dataset_item_accepts_valid_item():
    item = make_item()
    assert parse_dataset_item(item) is item


@pytest.mark.parametrize(
    ("item", "match"),
    [
        ((torch.randn(1, 800), {"label": 0}), "must return a dict with keys"),
        ({"waveform": torch.randn(1, 800), "metadata": {}}, "missing required key"),
        ({"sample_rate": 16000, "metadata": {}}, "missing required key"),
        (
            {"waveform": torch.randn(1, 800), "sample_rate": 16000},
            "missing required key",
        ),
        (make_item(waveform=[0.1, 0.2]), "must be a torch.Tensor"),
        (make_item(waveform=torch.randn(800)), r"shape \(1, T\)"),
        (make_item(waveform=torch.randn(3, 800)), r"shape \(1, T\)"),
        (make_item(sample_rate="16000"), "positive integer"),
        (make_item(sample_rate=16000.0), "positive integer"),
        (make_item(metadata="not_a_dict"), "must be a dict"),
    ],
)
def test_parse_dataset_item_rejects_invalid_items(item, match):
    with pytest.raises(InvalidDatasetError, match=match):
        parse_dataset_item(item)


def test_validate_dataset_checks_metadata_keys_and_emptiness():
    dataset = MetadataDataset([{"label": i % 2} for i in range(10)])
    validate_dataset(dataset, required_metadata_keys=["label"])

    with pytest.raises(InvalidDatasetError, match="missing required key"):
        validate_dataset(dataset, required_metadata_keys=["non_existent_key"])
    with pytest.raises(InvalidDatasetError, match="len == 0"):
        validate_dataset(MetadataDataset([]))


def test_collate_audio_batch_variable_length_padding():
    batch = [
        {
            "waveform": torch.randn(1, 500),
            "sample_rate": 16000,
            "metadata": {"label": 0},
        },
        {
            "waveform": torch.randn(1, 1200),
            "sample_rate": 16000,
            "metadata": {"label": 1},
        },
    ]
    audio_batch, _meta_batch = collate_audio_batch(batch)
    assert audio_batch.shape == (2, 1, 1200)
    # Check that the first audio was padded with zeros
    assert torch.all(audio_batch[0, 0, 500:] == 0.0)


class RichMetadataDataset(Dataset):
    """Synthetic dataset with allowed metadata types for testing BaseDataset."""

    def __init__(self, audio_length: int = 16000, sample_rate: int = 16000):
        self.audio_length = audio_length
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx: int):
        return {
            "waveform": torch.ones(1, self.audio_length) * (idx + 1),
            "sample_rate": self.sample_rate,
            "metadata": {
                "label": idx,
                "tokens": ["word_a", "word_b", "word_c"],
                "target": 42.0,
                "frame_targets": [1.5 * (idx + 1)] * self.audio_length,
                "frame_labels": [idx] * self.audio_length,
            },
        }


def test_base_dataset_resample_only():
    raw_ds = RichMetadataDataset(audio_length=16000, sample_rate=16000)
    wrapped = BaseDataset(raw_ds, sample_rate=8000, length=None)
    assert len(wrapped) == 3

    item = wrapped[0]
    assert item["waveform"].shape == (1, 8000)
    assert item["sample_rate"] == 8000
    # Uniform sequence targets remain unchanged per R4
    assert len(item["metadata"]["frame_targets"]) == 16000
    assert len(item["metadata"]["frame_labels"]) == 16000
    # tokens, label, and target should not be cropped or modified
    assert item["metadata"]["tokens"] == ["word_a", "word_b", "word_c"]
    assert item["metadata"]["label"] == 0
    assert item["metadata"]["target"] == 42.0


def test_base_dataset_crop_waveform_and_metadata():
    raw_ds = RichMetadataDataset(audio_length=20000, sample_rate=16000)
    wrapped = BaseDataset(raw_ds, sample_rate=16000, length=16000)

    item = wrapped[0]
    assert item["waveform"].shape == (1, 16000)
    assert item["sample_rate"] == 16000
    assert len(item["metadata"]["frame_targets"]) == 16000
    assert len(item["metadata"]["frame_labels"]) == 16000
    # tokens, label, target must not be cropped
    assert item["metadata"]["tokens"] == ["word_a", "word_b", "word_c"]
    assert item["metadata"]["label"] == 0


def test_base_dataset_pad_waveform_and_metadata():
    raw_ds = RichMetadataDataset(audio_length=10000, sample_rate=16000)
    wrapped = BaseDataset(raw_ds, sample_rate=16000, length=16000)

    item = wrapped[0]
    assert item["waveform"].shape == (1, 16000)
    assert torch.all(item["waveform"][0, 10000:] == 0.0)
    assert len(item["metadata"]["frame_targets"]) == 16000
    assert len(item["metadata"]["frame_labels"]) == 16000
    # verify zero padding in metadata
    assert item["metadata"]["frame_targets"][10000:] == [0.0] * 6000
    assert item["metadata"]["frame_labels"][10000:] == [0] * 6000
    # tokens and label must remain unpadded / uncropped
    assert item["metadata"]["tokens"] == ["word_a", "word_b", "word_c"]
    assert item["metadata"]["label"] == 0


def test_base_dataset_resample_and_crop():
    raw_ds = RichMetadataDataset(audio_length=24000, sample_rate=16000)
    wrapped = BaseDataset(raw_ds, sample_rate=8000, length=4000)

    item = wrapped[0]
    assert item["waveform"].shape == (1, 4000)
    assert item["sample_rate"] == 8000
    # Resample leaves uniform sequence at 24000; cropping from 12000 to 4000 retains 1/3 (8000)
    assert len(item["metadata"]["frame_targets"]) == 8000
    assert len(item["metadata"]["frame_labels"]) == 8000
    assert item["metadata"]["tokens"] == ["word_a", "word_b", "word_c"]


def test_base_dataset_dictionary_targets_resample_crop_pad():
    class DictTargetDataset(Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return {
                "waveform": torch.randn(1, 16000),
                "sample_rate": 16000,
                "metadata": {
                    "frame_targets": {0: 1.0, 8000: 2.0, 12000: 3.0},
                    "frame_labels": {0: 0, 8000: 1, 12000: 2},
                },
            }

    ds = DictTargetDataset()
    # Resample from 16000 to 8000: timestamps scaled by 0.5
    resampled = BaseDataset(ds, sample_rate=8000, length=None)
    item = resampled[0]
    assert item["waveform"].shape == (1, 8000)
    assert item["metadata"]["frame_targets"] == {0: 1.0, 4000: 2.0, 6000: 3.0}
    assert item["metadata"]["frame_labels"] == {0: 0, 4000: 1, 6000: 2}

    # Crop to length 5000: timestamps >= 5000 are dropped
    cropped = BaseDataset(ds, sample_rate=8000, length=5000)
    item_cropped = cropped[0]
    assert item_cropped["waveform"].shape == (1, 5000)
    assert item_cropped["metadata"]["frame_targets"] == {0: 1.0, 4000: 2.0}
    assert item_cropped["metadata"]["frame_labels"] == {0: 0, 4000: 1}

    # Pad to length 10000: all timestamps remain
    padded = BaseDataset(ds, sample_rate=8000, length=10000)
    item_padded = padded[0]
    assert item_padded["waveform"].shape == (1, 10000)
    assert item_padded["metadata"]["frame_targets"] == {0: 1.0, 4000: 2.0, 6000: 3.0}
    assert item_padded["metadata"]["frame_labels"] == {0: 0, 4000: 1, 6000: 2}


def test_base_dataset_tensor_metadata():
    class TensorFrameDataset(Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return {
                "waveform": torch.ones(1, 800),
                "sample_rate": 16000,
                "metadata": {
                    "frame_targets": torch.ones(800, dtype=torch.float32),
                    "tokens": ["tok"],
                },
            }

    ds = TensorFrameDataset()
    wrapped = BaseDataset(ds, sample_rate=16000, length=400)
    with pytest.raises(InvalidDatasetError, match="must be a list or dict"):
        _ = wrapped[0]


def test_base_dataset_validation_errors():
    ds = MetadataDataset([{"label": 0}] * 4)

    with pytest.raises(ValueError, match="sample_rate must be a positive integer"):
        BaseDataset(ds, sample_rate=-16000)

    with pytest.raises(ValueError, match="length must be a positive integer"):
        BaseDataset(ds, sample_rate=16000, length=0)

    with pytest.raises(TypeError, match="normalize must be a boolean"):
        BaseDataset(ds, sample_rate=16000, normalize="invalid")  # type: ignore

    with pytest.raises(InvalidDatasetError, match="must implement __len__"):
        BaseDataset(object(), sample_rate=16000)


def test_base_dataset_rejects_1d_waveform():
    class OneDWaveformDataset(Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return {
                "waveform": torch.randn(1600),  # 1D waveform not allowed
                "sample_rate": 16000,
                "metadata": {"label": 0},
            }

    wrapped = BaseDataset(OneDWaveformDataset(), sample_rate=16000)
    with pytest.raises(InvalidDatasetError, match="shape \\(1, T\\)"):
        _ = wrapped[0]


def test_base_dataset_task_compatibility():
    from audio_benchmark.dummy import DummyAudioDataset
    from audio_benchmark.regressors.models import RidgeBenchmarkRegressor
    from audio_benchmark.tasks.frame_regression import FrameRegressionTask

    dummy_ds = DummyAudioDataset(num_samples=4, audio_length=16000, sample_rate=16000)
    wrapped = BaseDataset(dummy_ds, sample_rate=8000, length=8000)

    task = FrameRegressionTask(regressor=RidgeBenchmarkRegressor())
    task.validate_dataset(wrapped)

    batch = [wrapped[0], wrapped[1]]
    batched_audio, metadatas = collate_audio_batch(batch)
    assert batched_audio.shape == (2, 1, 8000)
    assert len(metadatas) == 2


def test_base_dataset_normalization():
    class ArbitraryWaveformDataset(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            # Unnormalized audio with non-zero mean and non-unit variance
            t = torch.arange(2000, dtype=torch.float32).unsqueeze(0)
            return {
                "waveform": t + 150.0,
                "sample_rate": 16000,
                "metadata": {"label": idx},
            }

    raw_ds = ArbitraryWaveformDataset()

    item_default = BaseDataset(raw_ds, sample_rate=16000)[0]
    assert torch.isclose(item_default["waveform"].mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(item_default["waveform"].std(), torch.tensor(1.0), atol=1e-5)

    # Explicit normalize=False
    wrapped_false = BaseDataset(raw_ds, sample_rate=16000, normalize=False)
    item_false = wrapped_false[0]
    assert not torch.isclose(
        item_false["waveform"].mean(), torch.tensor(0.0), atol=1e-5
    )
    assert not torch.isclose(item_false["waveform"].std(), torch.tensor(1.0), atol=1e-5)

    # All-zero waveform does not produce NaNs when normalized
    class ZeroWaveformDataset(Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return {
                "waveform": torch.zeros((1, 1600), dtype=torch.float32),
                "sample_rate": 16000,
                "metadata": {"label": 0},
            }

    wrapped_zero = BaseDataset(
        ZeroWaveformDataset(),
        sample_rate=16000,
        normalize=True,
    )
    item_zero = wrapped_zero[0]
    assert not torch.isnan(item_zero["waveform"]).any()
    assert torch.all(item_zero["waveform"] == 0.0)


class TestGetMetadata:
    class StoredMetadataDataset(MetadataDataset):
        def __init__(self, metadata):
            super().__init__(metadata)
            self.metadata = metadata
            self.loaded = 0

        def __getitem__(self, idx):
            self.loaded += 1
            return super().__getitem__(idx)

    def test_uses_stored_metadata_through_wrappers_without_loading_items(self):
        stored = [{"label": i} for i in range(10)]
        raw = self.StoredMetadataDataset(stored)
        subset = Subset(raw, [3, 1, 7])

        assert get_metadata(raw) is stored
        assert get_metadata(BaseDataset(subset, sample_rate=16000)) == [
            {"label": 3},
            {"label": 1},
            {"label": 7},
        ]
        assert raw.loaded == 0

    def test_nested_base_dataset_with_frame_metadata_loads_items(self):
        raw = self.StoredMetadataDataset([{"frame_labels": [0, 1, 0]}] * 2)
        nested = Subset(BaseDataset(raw, sample_rate=16000, length=100), [0, 1])

        assert get_metadata(nested)[0]["audio_length"] == 100
        assert raw.loaded == 2

    def test_falls_back_to_loading_items(self):
        dataset = MetadataDataset([{"label": 0}, {"label": 1}])
        assert get_metadata(dataset) == [{"label": 0}, {"label": 1}]

    def test_base_dataset_with_frame_metadata_loads_items(self):
        stored = [{"frame_labels": [0, 1, 0]}] * 2
        raw = self.StoredMetadataDataset(stored)
        wrapped = BaseDataset(raw, sample_rate=16000, length=100)

        metadata = get_metadata(wrapped)

        assert raw.loaded == 2
        assert metadata[0]["audio_length"] == 100


def _proportions(labels, indices):
    counts = Counter(label for i in indices for label in labels[i])
    total = sum(counts.values())
    return {c: n / total for c, n in counts.items()}


class TestStratifiedSubset:
    GLOBAL_LABELS = [["a"]] * 60 + [["b"]] * 30 + [["c"]] * 10

    def test_global_labels_preserve_class_distribution(self):
        subset = stratified_subset(list(range(100)), self.GLOBAL_LABELS, max_size=20)

        counts = Counter(self.GLOBAL_LABELS[i][0] for i in subset.indices)
        assert counts == {"a": 12, "b": 6, "c": 2}

    def test_frame_labels_match_full_class_distribution(self):
        generator = torch.Generator().manual_seed(0)
        weights = torch.tensor([0.6, 0.3, 0.1])
        labels = [
            torch.multinomial(weights, 40, True, generator=generator).tolist()
            for _ in range(200)
        ]
        full = _proportions(labels, range(200))

        subset = stratified_subset(list(range(200)), labels, max_size=20, seed=0)

        chosen = _proportions(labels, subset.indices)
        assert len(subset) == len(set(subset.indices)) == 20
        assert sum(abs(chosen[c] - full[c]) for c in full) / 2 < 0.02

    def test_global_labels_keep_every_class_from_num_classes_upwards(self):
        labels = [[c] for c in range(35) for _ in range(10 + 30 * (c == 0))]
        data = list(range(len(labels)))

        at_limit = stratified_subset(data, labels, max_size=35)
        assert sorted(labels[i][0] for i in at_limit.indices) == list(range(35))
        with pytest.raises(ValueError, match="too small to keep every class"):
            stratified_subset(data, labels, max_size=34)

    def test_rare_classes_get_one_sample_rest_proportional(self):
        labels = [["a"]] * 90 + [["b"]] * 9 + [["c"]]
        subset = stratified_subset(list(range(100)), labels, max_size=10)
        assert Counter(labels[i][0] for i in subset.indices) == {"a": 8, "b": 1, "c": 1}

    def test_frame_labels_cover_a_rare_class_when_a_cover_fits(self):
        labels = [[0] * 10 + [1] * 5 for _ in range(50)]
        labels[7] = labels[7] + [2]
        subset = stratified_subset(list(range(50)), labels, max_size=3, seed=0)
        assert 7 in subset.indices

    def test_frame_labels_raise_when_no_cover_fits(self):
        labels = [[9] for _ in range(50)]
        labels[3], labels[7], labels[11] = [0], [1], [2]
        with pytest.raises(ValueError, match="too small to keep every class"):
            stratified_subset(list(range(50)), labels, max_size=2, seed=0)

    def test_is_deterministic_per_seed(self):
        data = list(range(100))
        first = stratified_subset(data, self.GLOBAL_LABELS, max_size=20, seed=1)
        assert (
            first.indices == stratified_subset(data, self.GLOBAL_LABELS, 20, 1).indices
        )
        assert (
            first.indices != stratified_subset(data, self.GLOBAL_LABELS, 20, 2).indices
        )

    def test_returns_dataset_unchanged_when_not_smaller(self):
        data = list(range(100))
        assert stratified_subset(data, self.GLOBAL_LABELS, max_size=None) is data
        assert stratified_subset(data, self.GLOBAL_LABELS, max_size=100) is data

    def test_rejects_label_length_mismatch_and_empty_labels(self):
        with pytest.raises(ValueError, match="one entry per dataset item"):
            stratified_subset(list(range(100)), [["a"]], max_size=10)
        with pytest.raises(ValueError, match="contain no class labels"):
            stratified_subset(list(range(4)), [[], [], [], []], max_size=2)


def test_deterministic_random_subset():
    data = list(range(50))

    first = deterministic_random_subset(data, max_size=10, seed=3)
    assert first.indices == deterministic_random_subset(data, 10, 3).indices
    assert first.indices != deterministic_random_subset(data, 10, 4).indices
    assert len(set(first.indices)) == 10
    assert deterministic_random_subset(data, max_size=None) is data
    assert deterministic_random_subset(data, max_size=50) is data
