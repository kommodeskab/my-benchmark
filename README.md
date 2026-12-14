# audio-benchmark

Evaluate frozen audio representations on downstream tasks with lightweight probes.

## Install

```bash
pip install git+https://github.com/kommodeskab/my-benchmark.git
```

For development: clone the repo, then `uv sync`. Requires Python ≥ 3.11.

## Your model

Any `torch.nn.Module` that maps mono audio `(B, 1, T)` to a **list** of representations, each
of shape `(B, C_i, T_i)` (channels first). Every representation in the list is evaluated
separately, e.g. one per layer.

```python
import torch
from torch import nn


class MyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=400, stride=160)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h1 = torch.relu(self.conv1(x))
        h2 = torch.relu(self.conv2(h1))
        return [h1, h2]
```

### Pretrained baselines

`HuggingFaceSpeechEncoder` wraps open-source wav2vec 2.0, HuBERT and WavLM checkpoints from the Hugging Face Hub
(frozen, 16 kHz input) and returns the hidden states of the layers you choose, one representation per layer:

```python
from audio_benchmark import HuggingFaceSpeechEncoder

model = HuggingFaceSpeechEncoder("facebook/hubert-base-ls960", layers=[3, 6, 9, 12])
# also e.g. "facebook/wav2vec2-base", "microsoft/wavlm-base-plus"
```

## Run a predefined benchmark

```python
from audio_benchmark import VCTKGenderClassificationBenchmark

benchmark = VCTKGenderClassificationBenchmark()
results = benchmark.run(model=MyEncoder(), model_name="my_encoder_v1")

for r in results:  # one result per representation
    print(r.representation_index, r.value, r.normalized_value)
```

Datasets are downloaded on first use from Hugging Face (`Andemand11/SpeechCommands`, `Andemand11/CREMA-D`, `Andemand11/VCTK`, `Andemand11/TIMIT`, `Andemand11/PTDB-TUG`), all stored at 16 kHz with only the metadata the benchmarks use. **`Andemand11/TIMIT` is a private repository** (TIMIT is licensed by the LDC): the TIMIT benchmarks need a Hugging Face token with access to it, e.g. `export HF_TOKEN=...` or `huggingface-cli login`. Labels are read from stored columns, so stratified subsetting and `examine_data` do not decode audio.

| Benchmark | Data (train / test) | Audio | Target | Head | `value` |
|---|---|---|---|---|---|
| `SpeechCommandsClassificationBenchmark` | Speech Commands (train 84,843 / test 11,005) | 1 s | 35 words | Ridge | accuracy |
| `CREMADClassificationBenchmark` | CREMA-D (actor-independent ~80/20) | 3 s | 6 emotions | Ridge | accuracy |
| `VCTKGenderClassificationBenchmark` | VCTK (subset: 2,048 train / 2,048 test, speaker-disjoint, 50/50 gender) | 3 s | gender | Ridge | accuracy |
| `VCTKReconstructionBenchmark` | VCTK (subset: 2,048 train / 2,048 test, speaker-disjoint) | 3 s | input waveform | Transformer + ConvTranspose1d | SNR (dB) |
| `TIMITSpeechDurationRegressionBenchmark` | TIMIT (train 3,696 / test 1,344, no SA sentences) | 8 s | speech duration | Transformer | R² |
| `TIMITPhonemeSequenceModelingBenchmark` | TIMIT (train 3,696 / test 1,344, no SA sentences) | full | 38 speech phonemes (Lee & Hon 39-phone folding, silence removed) | Transformer decoder | phoneme error rate |
| `TIMITTextSequenceModelingBenchmark` | TIMIT (train 3,696 / test 1,344, no SA sentences) | full | characters (a-z, apostrophe, space) | Transformer decoder | character error rate (word error rate in `metrics["word_error_rate"]`) |
| `PTDBPitchClassificationBenchmark` | PTDB-TUG (speaker-disjoint: 16 train / 4 test speakers) | full | one of 12 equal-frequency pitch bins per 10 ms frame (unvoiced ignored) | Ridge | frame accuracy |
| `PTDBVoiceActivityClassificationBenchmark` | PTDB-TUG (speaker-disjoint: 16 train / 4 test speakers) | full | voiced / unvoiced per 10 ms frame | Ridge | frame accuracy |

All audio is resampled to 16 kHz and normalized. Every benchmark except the two TIMIT sequence modeling
benchmarks (which always use the full splits and only take `epochs` and `seed` for the probe, and `data_dir`) takes `limit_train_size` and
`limit_test_size` (optional caps on the number of train / test samples; `None` keeps the full split,
so you can e.g. train on a small subset and still evaluate on the full test set), `seed` (subset
and probe seed, default 42) and `data_dir` (download location). The two TIMIT sequence benchmarks also take `epochs`
(probe training epochs, default 80), and `VCTKReconstructionBenchmark` uses the full splits by default (`limit_train_size=None`, `limit_test_size=None`) and takes `epochs` (default 50).

**Low-data default:** `limit_train_size` defaults to a small number of training samples (Speech Commands 1024,
CREMA-D 256, PTDB pitch 64, PTDB voice activity 16, TIMIT speech duration 256, VCTK gender 64), whereas `VCTKReconstructionBenchmark` defaults to the full 2,048 / 2,048 splits. These defaults
simulate a low-data environment, where models are tested on very little labeled data. Pass
`limit_train_size=None` to train on the full split. All classification benchmarks (global and
frame-wise) draw class-stratified subsets: every class occurs at least once and the class distribution follows
the full split (a limit too small to cover every class raises an error). `TIMITSpeechDurationRegressionBenchmark` and `VCTKReconstructionBenchmark` draw uniform
random subsets when size limits are set. Classification tasks raise a `TaskError` unless the train and test labels contain exactly the same
classes.

**Reproducibility:** the two TIMIT sequence probes and `VCTKReconstructionBenchmark` seed torch's global RNG with their `seed` argument (default 42) when
they are fitted. The TIMIT speech duration head is trained with torch's global RNG without seeding: call
`torch.manual_seed(...)` before `run` to get repeatable numbers.

## Build a custom benchmark

### 1. Dataset

`__getitem__` must return exactly this format. Inputs are validated, never converted.

```python
from torch.utils.data import Dataset


class MyDataset(Dataset):
    def __init__(self, items: list[tuple[torch.Tensor, int, str]]) -> None:
        self.items = items  # (waveform of shape (T,), sample_rate, label)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        audio, sample_rate, label = self.items[idx]
        return {
            "waveform": audio.unsqueeze(0),  # torch.Tensor of shape (1, T)
            "sample_rate": sample_rate,  # int
            "metadata": {"label": label},  # targets for the task
        }
```

Optionally wrap it in `BaseDataset` to resample, normalize, and crop/pad to a fixed length:

```python
from audio_benchmark import BaseDataset

train = BaseDataset(MyDataset(train_items), sample_rate=16000, length=16000)
test = BaseDataset(MyDataset(test_items), sample_rate=16000, length=16000)
```

### 2. Task

| Task | Metadata key (default) | Target | Head | `value` |
|---|---|---|---|---|
| `GlobalClassificationTask(classifier, label_key="label", pooling="mean")` | `label` | class label | `BaseClassifier` | accuracy |
| `GlobalRegressionTask(regressor, target_key="target", pooling="mean")` | `target` | float | `BaseRegressor` | R² |
| `FrameClassificationTask(classifier, label_key="frame_labels", ignore_label=None)` | `frame_labels` | list / 1D tensor of labels | `BaseClassifier` | accuracy |
| `FrameRegressionTask(regressor, target_key="frame_targets")` | `frame_targets` | list / 1D tensor of floats | `BaseRegressor` | R² |
| `SequenceModelingTask(probe, target_key="tokens")` | `tokens` | list of str or int | `BaseSequenceProbe` | token error rate |
| `GenerativeWaveformTask(probe, target_key="target_waveform")` | `target_waveform` | `(1, T)` waveform tensor | `BaseWaveformProbe` | SNR (dB) |

Frame tasks interpolate each clip's features to its number of frame labels, so labels can
be at any frame rate (e.g. 100 Hz). Don't use one label per audio sample.

Pooling (`mean`, `max`, `first`, `last`) is skipped for Transformer heads, which receive the
full sequence.

Built-in heads:
- Classifiers: `RidgeBenchmarkClassifier`, `LogisticBenchmarkClassifier`, `KNNBenchmarkClassifier`, `MLPBenchmarkClassifier`, `TransformerBenchmarkClassifier`
- Regressors: `RidgeBenchmarkRegressor`, `KNNBenchmarkRegressor`, `MLPBenchmarkRegressor`, `TransformerBenchmarkRegressor`
- Sequence probes: `CTCSequenceProbe`, `TransformerDecoderProbe`
- Waveform probes: `TransformerWaveformProbe`

### 3. Head (optional)

Subclass `BaseClassifier` and implement `fit`, `predict` and `predict_proba` (or subclass
`BaseRegressor` and implement `fit` and `predict`). `X` has shape `(N, C)` after pooling.

```python
from audio_benchmark import BaseClassifier


class NearestCentroidClassifier(BaseClassifier):
    def fit(self, X: torch.Tensor, y: torch.Tensor) -> "NearestCentroidClassifier":
        self.classes = torch.unique(y)
        self.centroids = torch.stack([X[y == c].float().mean(0) for c in self.classes])
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        return self.classes[torch.cdist(X.float(), self.centroids).argmin(1)]

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        return torch.softmax(-torch.cdist(X.float(), self.centroids), dim=1)
```

### 4. Run

```python
from audio_benchmark import AudioBenchmark, GlobalClassificationTask

benchmark = AudioBenchmark(
    train_dataset=train,
    test_dataset=test,
    task=GlobalClassificationTask(classifier=NearestCentroidClassifier()),
)
results = benchmark.run(model=MyEncoder(), model_name="my_encoder_v1")
print(benchmark.task.examine_data(train, test))  # dataset stats and a trivial baseline
```

## Results

`run()` returns one `BenchmarkResult` per representation:
- `value`: the task's main metric
- `normalized_value`: the main metric rescaled so that the task's trivial baseline scores 0 and the best possible value scores 1, `(value - baseline) / (best - baseline)`; it is not clamped, so it is negative when the model is worse than the baseline. The baseline is the majority-class predictor (classification), the training-mean predictor (regression, R²), the empty prediction (sequence error rates), or the silence prediction (0 dB, scaled against 30 dB for generative waveform tasks), scored on the same test split, and is reported as `baseline_value`.
- `metrics`: all metrics, including `training_time`
- `print_summary()`: prints everything

Representations are stored as float16 by default (`run(dtype="float32")` to change).

See `examples/quickstart.py` for every task type on synthetic data.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
```
