"""Dataset utilities and validation for the audio benchmark suite."""

from collections.abc import Sequence
from typing import Any

import torch
import torchaudio.functional
from torch.utils.data import Dataset, Subset

from audio_benchmark.exceptions import InvalidDatasetError

_FRAME_PAD_VALUES: dict[str, int | float] = {"frame_targets": 0.0, "frame_labels": 0}
_NUM_SAMPLES_TO_VALIDATE = 5
_CANDIDATE_POOL_SIZE = 30


def _validate_size_limit(name: str, value: int | None) -> None:
    """Raise ValueError if ``value`` is neither None nor a positive integer."""
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_seed(seed: int) -> None:
    """Raise TypeError if ``seed`` is not an integer."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {seed!r}")


def validate_subset_args(
    limit_train_size: int | None, limit_test_size: int | None, seed: int
) -> None:
    """Validate the size limits and seed of a benchmark for deterministic subsetting.

    Args:
        limit_train_size: Optional positive integer cap on training samples.
        limit_test_size: Optional positive integer cap on test samples.
        seed: Integer random seed.

    Raises:
        ValueError: If a size limit is provided and is not a positive integer.
        TypeError: If seed is not an integer.
    """
    _validate_size_limit("limit_train_size", limit_train_size)
    _validate_size_limit("limit_test_size", limit_test_size)
    _validate_seed(seed)


def deterministic_random_subset(
    dataset: Any,
    max_size: int | None,
    seed: int = 42,
) -> Any:
    """Return a deterministic random subset of a dataset if max_size is provided.

    If max_size is None or greater than or equal to the dataset length, the original
    dataset is returned unchanged. Otherwise, a PyTorch `Subset` indexed by a
    deterministic random permutation generated using the specified seed is returned.

    Args:
        dataset: Underlying PyTorch-compatible dataset implementing `__len__`.
        max_size: Maximum number of samples to retain, or None for the full dataset.
        seed: Random seed for the deterministic permutation. Defaults to 42.

    Returns:
        Subset | Any: Random subset if max_size is specified and smaller than dataset,
            otherwise the original dataset.

    Raises:
        ValueError: If max_size is not a positive integer.
        TypeError: If seed is not an integer.
    """
    _validate_size_limit("max_size", max_size)
    _validate_seed(seed)
    if max_size is None:
        return dataset

    dataset_len = len(dataset)
    if max_size >= dataset_len:
        return dataset

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_len, generator=generator)[:max_size].tolist()
    return Subset(dataset, indices)


def _count_matrix(labels: Sequence[Sequence[Any]]) -> torch.Tensor:
    """Return the (num_samples, num_classes) matrix of class label counts per sample."""
    class_index: dict[Any, int] = {}
    for sample_labels in labels:
        for label in sample_labels:
            class_index.setdefault(label, len(class_index))
    counts = torch.zeros(len(labels), len(class_index), dtype=torch.float64)
    for idx, sample_labels in enumerate(labels):
        for label in sample_labels:
            counts[idx, class_index[label]] += 1
    return counts


def stratified_subset(
    dataset: Any,
    labels: Sequence[Sequence[Any]],
    max_size: int | None,
    seed: int = 42,
) -> Any:
    """Return a deterministic class-stratified subset of a dataset if max_size is provided.

    Every sample has a list of class labels: one label for global classification, one
    per frame for frame-wise classification. The subset is built greedily. At every step,
    ``_CANDIDATE_POOL_SIZE`` unselected samples are drawn at random and the one that
    brings the subset's overall class distribution closest to that of the full dataset
    (total variation distance) is added. Until every class is covered, only samples that
    add the most not-yet-covered classes are eligible, so the subset contains every class
    whenever the greedy cover fits in ``max_size``.

    If max_size is None or greater than or equal to the dataset length, the original
    dataset is returned unchanged.

    Args:
        dataset: Underlying PyTorch-compatible dataset implementing `__len__`.
        labels: One list of hashable class labels per dataset item, in dataset order.
        max_size: Maximum number of samples to retain, or None for the full dataset.
        seed: Random seed for the deterministic sampling. Defaults to 42.

    Returns:
        Subset | Any: Stratified subset if max_size is specified and smaller than the
            dataset, otherwise the original dataset.

    Raises:
        ValueError: If max_size is not a positive integer, if ``labels`` does not have
            one entry per dataset item or contains no class labels, or if max_size is
            too small to keep every class.
        TypeError: If seed is not an integer.
    """
    _validate_size_limit("max_size", max_size)
    _validate_seed(seed)
    dataset_len = len(dataset)
    if len(labels) != dataset_len:
        raise ValueError(
            f"labels must have one entry per dataset item ({dataset_len}), got {len(labels)}."
        )
    if max_size is None or max_size >= dataset_len:
        return dataset

    counts = _count_matrix(labels)
    if counts.sum() == 0:
        raise ValueError("labels contain no class labels.")

    present = counts > 0
    target = counts.sum(0) / counts.sum()
    uncovered = torch.ones_like(target, dtype=torch.bool)
    generator = torch.Generator().manual_seed(seed)
    remaining = torch.arange(dataset_len)
    num_remaining = dataset_len
    selected_total = torch.zeros_like(target)
    selected: list[int] = []
    for _ in range(max_size):
        if uncovered.any():
            gain = (present[remaining[:num_remaining]] & uncovered).sum(1)
            eligible = (gain == gain.max()).nonzero().flatten()
            pool = eligible[
                torch.randint(
                    len(eligible), (_CANDIDATE_POOL_SIZE,), generator=generator
                )
            ]
        else:
            pool = torch.randint(
                num_remaining, (_CANDIDATE_POOL_SIZE,), generator=generator
            )
        candidate_totals = selected_total + counts[remaining[pool]]
        distribution = candidate_totals / candidate_totals.sum(1, keepdim=True).clamp(
            min=1.0
        )
        best = int(pool[(distribution - target).abs().sum(1).argmin()])
        chosen = int(remaining[best])
        selected.append(chosen)
        selected_total += counts[chosen]
        uncovered &= ~present[chosen]
        remaining[best] = remaining[num_remaining - 1]
        num_remaining -= 1

    if uncovered.any():
        raise ValueError(
            f"max_size={max_size} is too small to keep every class: "
            f"{int(uncovered.sum())} of {len(target)} classes would be missing from the subset."
        )
    order = torch.randperm(len(selected), generator=generator).tolist()
    return Subset(dataset, [selected[i] for i in order])


def get_metadata(dataset: Any) -> list[dict[str, Any]]:
    """Return the metadata dict of every sample, without loading audio where possible.

    Datasets that expose a ``metadata`` list (built from stored columns) are read
    directly, and ``Subset`` and ``BaseDataset`` wrappers are looked through. For any other
    dataset, every item is loaded. The fast path returns the raw dataset metadata, so it
    lacks the ``audio_length`` key that ``BaseDataset`` adds, and ``BaseDataset`` wrappers
    around frame-level metadata always load every item because cropping and padding
    change that metadata.

    Args:
        dataset: Dataset whose items contain a 'metadata' dict.

    Returns:
        list[dict[str, Any]]: Metadata dicts in dataset order.
    """
    stored = _stored_metadata(dataset)
    if stored is None:
        return [dataset[idx]["metadata"] for idx in range(len(dataset))]
    return stored


def _stored_metadata(dataset: Any) -> list[dict[str, Any]] | None:
    """Return metadata stored on a dataset or its wrapped datasets, or None if unavailable.

    Metadata is unavailable if no wrapped dataset stores it, or if a ``BaseDataset`` would
    crop or pad it (frame-level keys), since the stored metadata is then not what the
    wrapper returns.
    """
    if isinstance(dataset, BaseDataset):
        inner = _stored_metadata(dataset.dataset)
        if inner and any(key in inner[0] for key in _FRAME_PAD_VALUES):
            return None
        return inner
    if isinstance(dataset, Subset):
        parent = _stored_metadata(dataset.dataset)
        return None if parent is None else [parent[i] for i in dataset.indices]
    return getattr(dataset, "metadata", None)


def parse_dataset_item(item: Any) -> dict[str, Any]:
    """Parse and validate an individual item returned by an audio dataset.

    All datasets supplied to the benchmark suite must return a dictionary with
    exactly three keys: "waveform", "sample_rate", and "metadata":
      - "waveform": torch.Tensor of shape (1, T)
      - "sample_rate": positive int
      - "metadata": dict containing sample metadata and task targets

    Args:
        item: The object returned by dataset[idx].

    Returns:
        dict[str, Any]: Validated dataset item dictionary.

    Raises:
        InvalidDatasetError: If item is not a dict, missing required keys,
            or contains invalid waveforms, sample_rate, or metadata.
    """
    if not isinstance(item, dict):
        raise InvalidDatasetError(
            f"Dataset __getitem__ must return a dict with keys 'waveform', 'sample_rate', and 'metadata', "
            f"but returned {type(item).__name__}."
        )

    required_keys = ("waveform", "sample_rate", "metadata")
    missing_keys = [k for k in required_keys if k not in item]
    if missing_keys:
        raise InvalidDatasetError(
            f"Dataset item is missing required key(s): {missing_keys}. "
            f"Expected keys: ['waveform', 'sample_rate', 'metadata']."
        )

    waveform = item["waveform"]
    sample_rate = item["sample_rate"]
    metadata = item["metadata"]

    if not isinstance(waveform, torch.Tensor):
        raise InvalidDatasetError(
            f"Dataset item['waveform'] must be a torch.Tensor, but got {type(waveform).__name__}."
        )
    if waveform.ndim != 2 or waveform.shape[0] != 1:
        raise InvalidDatasetError(
            f"Waveform must have shape (1, T), but got shape {tuple(waveform.shape)}."
        )
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate <= 0
    ):
        raise InvalidDatasetError(
            f"Dataset item['sample_rate'] must be a positive integer, but got {sample_rate!r}."
        )
    if not isinstance(metadata, dict):
        raise InvalidDatasetError(
            f"Dataset item['metadata'] must be a dict, but got {type(metadata).__name__}."
        )

    return item


def validate_dataset(
    dataset: Any,
    required_metadata_keys: Sequence[str] | None = None,
) -> None:
    """Validate that a dataset satisfies the benchmark requirements.

    Checks that the dataset is non-empty and that its first few items are well-formed
    (see ``parse_dataset_item``) and contain the required metadata keys.

    Args:
        dataset: The PyTorch-like dataset object.
        required_metadata_keys: Optional list of keys that must exist in metadata
            (e.g., ['label'] for classification, ['target'] for regression).

    Raises:
        InvalidDatasetError: If validation fails.
    """
    if not hasattr(dataset, "__len__"):
        raise InvalidDatasetError("Dataset must implement `__len__`.")
    if not hasattr(dataset, "__getitem__"):
        raise InvalidDatasetError("Dataset must implement `__getitem__`.")

    length = len(dataset)
    if length == 0:
        raise InvalidDatasetError("Dataset is empty (len == 0).")

    for idx in range(min(length, _NUM_SAMPLES_TO_VALIDATE)):
        try:
            item = dataset[idx]
        except Exception as e:
            raise InvalidDatasetError(
                f"Failed to access sample at index {idx} in dataset: {e}"
            ) from e

        parsed = parse_dataset_item(item)
        metadata = parsed["metadata"]

        if required_metadata_keys:
            missing_keys = [k for k in required_metadata_keys if k not in metadata]
            if missing_keys:
                raise InvalidDatasetError(
                    f"Sample at index {idx} metadata is missing required key(s): {missing_keys}. "
                    f"Available metadata keys: {list(metadata.keys())}."
                )


def collate_audio_batch(
    batch: Sequence[Any],
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Collate dataset items into a zero-padded audio batch and a list of metadata dicts.

    Each metadata dict is copied and gets ``audio_length``, the number of audio samples of
    the item's waveform before batch padding.

    Args:
        batch: List of items from dataset.

    Returns:
        tuple[torch.Tensor, list[dict[str, Any]]]: Batched audio (B, 1, max_T) and metadata dicts.
    """
    parsed_items = [parse_dataset_item(item) for item in batch]
    audios = [item["waveform"] for item in parsed_items]
    metadatas = [
        {**item["metadata"], "audio_length": item["waveform"].shape[-1]}
        for item in parsed_items
    ]
    max_len = max(audio.shape[-1] for audio in audios)
    padded_audios = [
        torch.nn.functional.pad(a, (0, max_len - a.shape[-1])) for a in audios
    ]
    return torch.stack(padded_audios, dim=0), metadatas


class BaseDataset(Dataset):
    """Dataset wrapper that resamples, normalizes, and crops or pads audio.

    Wraps a dataset returning dicts with 'waveform' of shape (1, T), 'sample_rate' and
    'metadata'. Each item is processed in this order:

    1. Resample to ``sample_rate``.
    2. Crop to ``length`` samples if longer.
    3. Normalize to zero mean and unit variance (if ``normalize``).
    4. Zero-pad to ``length`` samples if shorter.

    Frame-level metadata ('frame_labels', 'frame_targets') is cropped or padded along with
    the audio. Lists keep their frame rate; dicts keyed by sample index are rescaled on
    resampling and entries beyond ``length`` are dropped. The processed metadata includes
    ``audio_length``, the waveform length after padding.

    Args:
        dataset: Underlying PyTorch-compatible dataset.
        sample_rate: Target audio sampling rate in Hz.
        length: Target audio length in samples. If None, audio is resampled without padding or cropping.
        normalize: Whether to normalize audio samples to mean 0 and standard deviation 1. Defaults to True.

    Raises:
        TypeError: If normalize is not a boolean.
        ValueError: If sample_rate or length is not a positive integer.
        InvalidDatasetError: If dataset does not implement __len__ and __getitem__.
    """

    def __init__(
        self,
        dataset: Any,
        sample_rate: int,
        length: int | None = None,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        if not (hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__")):
            raise InvalidDatasetError(
                f"Wrapped dataset must implement __len__ and __getitem__, got {type(dataset).__name__}."
            )
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
        ):
            raise ValueError(
                f"sample_rate must be a positive integer, got {sample_rate}."
            )
        if length is not None and (
            isinstance(length, bool) or not isinstance(length, int) or length <= 0
        ):
            raise ValueError(f"length must be a positive integer, got {length}.")
        if not isinstance(normalize, bool):
            raise TypeError(
                f"normalize must be a boolean, got {type(normalize).__name__}."
            )

        self.dataset = dataset
        self.sample_rate = sample_rate
        self.length = length
        self.normalize = normalize

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns:
            int: Total number of samples.
        """
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return the processed sample at index idx.

        Args:
            idx: Integer index of the sample.

        Returns:
            dict[str, Any]: Dictionary containing 'waveform', 'sample_rate', and 'metadata'.

        Raises:
            InvalidDatasetError: If item structure or types are invalid.
        """
        return self.process_item(self.dataset[idx])

    @staticmethod
    def _validate_frame_metadata(metadata: dict[str, Any]) -> list[str]:
        """Validate present frame-level metadata keys and return those found."""
        present_keys: list[str] = []
        for key in _FRAME_PAD_VALUES:
            if key not in metadata:
                continue
            val = metadata[key]
            if isinstance(val, dict):
                for k in val:
                    if isinstance(k, bool) or not isinstance(k, int):
                        raise InvalidDatasetError(
                            f"Timestamp key {k!r} in '{key}' must be an integer, got {type(k).__name__}."
                        )
            elif not isinstance(val, list):
                raise InvalidDatasetError(
                    f"Metadata key '{key}' must be a list or dict[int, Any], got {type(val).__name__}."
                )
            present_keys.append(key)
        return present_keys

    def process_item(self, item: dict[str, Any]) -> dict[str, Any]:
        """Process an individual raw dataset sample.

        Resamples waveform audio to `self.sample_rate`, adjusts frame metadata,
        and pads or crops waveform and frame metadata to `self.length`.

        Args:
            item: Raw dataset sample dictionary containing 'waveform', 'sample_rate', and 'metadata'.

        Returns:
            dict[str, Any]: Processed sample dictionary with keys 'waveform', 'sample_rate', and 'metadata'.

        Raises:
            InvalidDatasetError: If item structure, waveform shape, or metadata keys are invalid.
        """
        parsed = parse_dataset_item(item)
        waveform = parsed["waveform"]
        orig_sr = parsed["sample_rate"]
        metadata = dict(parsed["metadata"])
        frame_keys = self._validate_frame_metadata(metadata)

        if orig_sr != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=orig_sr, new_freq=self.sample_rate
            )
            ratio = self.sample_rate / orig_sr
            for key in frame_keys:
                val = metadata[key]
                if isinstance(val, dict):
                    metadata[key] = {round(k * ratio): v for k, v in val.items()}

        if self.length is not None and waveform.shape[-1] > self.length:
            cur_len = waveform.shape[-1]
            waveform = waveform[..., : self.length]
            for key in frame_keys:
                val = metadata[key]
                if isinstance(val, dict):
                    metadata[key] = {k: v for k, v in val.items() if k < self.length}
                else:
                    keep_len = (
                        self.length
                        if len(val) == cur_len
                        else max(1, round(len(val) * self.length / cur_len))
                    )
                    metadata[key] = val[:keep_len]

        if self.normalize:
            waveform = (waveform - waveform.mean()) / (waveform.std() + 1e-8)

        if self.length is not None and waveform.shape[-1] < self.length:
            cur_len = waveform.shape[-1]
            pad_amount = self.length - cur_len
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount), value=0.0)
            for key in frame_keys:
                val = metadata[key]
                if isinstance(val, list):
                    target_pad = (
                        pad_amount
                        if len(val) == cur_len
                        else round(len(val) * self.length / cur_len) - len(val)
                    )
                    if target_pad > 0:
                        metadata[key] = val + [_FRAME_PAD_VALUES[key]] * target_pad

        metadata["audio_length"] = waveform.shape[-1]
        return {
            "waveform": waveform,
            "sample_rate": self.sample_rate,
            "metadata": metadata,
        }
