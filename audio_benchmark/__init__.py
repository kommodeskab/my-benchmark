"""Audio Representation Learning Benchmark Suite."""

from audio_benchmark.benchmark import AudioBenchmark, BenchmarkResult
from audio_benchmark.benchmarks import (
    CREMADClassificationBenchmark,
    PTDBPitchClassificationBenchmark,
    PTDBVoiceActivityClassificationBenchmark,
    SpeechCommandsClassificationBenchmark,
    TIMITPhonemeSequenceModelingBenchmark,
    TIMITSpeechDurationRegressionBenchmark,
    TIMITTextSequenceModelingBenchmark,
    VCTKGenderClassificationBenchmark,
)
from audio_benchmark.classifiers import (
    BaseClassifier,
    KNNBenchmarkClassifier,
    LogisticBenchmarkClassifier,
    MLPBenchmarkClassifier,
    RidgeBenchmarkClassifier,
    TransformerBenchmarkClassifier,
)
from audio_benchmark.dataset import BaseDataset, validate_dataset
from audio_benchmark.datasets import (
    CREMADDataset,
    PTDBTUGDataset,
    SpeechCommandsDataset,
    TIMITDataset,
    VCTKDataset,
)
from audio_benchmark.dummy import DummyAudioDataset, DummyAudioModel
from audio_benchmark.exceptions import (
    BenchmarkError,
    InvalidDatasetError,
    InvalidModelError,
    InvalidModelOutputError,
    TaskError,
)
from audio_benchmark.extractor import extract_representations
from audio_benchmark.regressors import (
    BaseRegressor,
    KNNBenchmarkRegressor,
    MLPBenchmarkRegressor,
    RidgeBenchmarkRegressor,
    TransformerBenchmarkRegressor,
)
from audio_benchmark.tasks import (
    BaseSequenceProbe,
    BaseTask,
    CTCSequenceProbe,
    FrameClassificationTask,
    FrameRegressionTask,
    GlobalClassificationTask,
    GlobalRegressionTask,
    SequenceModelingTask,
    TransformerDecoderProbe,
    compute_token_error_rate,
)

__all__ = [
    "AudioBenchmark",
    "BaseClassifier",
    "BaseDataset",
    "BaseRegressor",
    "BaseSequenceProbe",
    "BaseTask",
    "BenchmarkError",
    "BenchmarkResult",
    "CREMADClassificationBenchmark",
    "CREMADDataset",
    "CTCSequenceProbe",
    "DummyAudioDataset",
    "DummyAudioModel",
    "FrameClassificationTask",
    "FrameRegressionTask",
    "GlobalClassificationTask",
    "GlobalRegressionTask",
    "InvalidDatasetError",
    "InvalidModelError",
    "InvalidModelOutputError",
    "KNNBenchmarkClassifier",
    "KNNBenchmarkRegressor",
    "LogisticBenchmarkClassifier",
    "MLPBenchmarkClassifier",
    "MLPBenchmarkRegressor",
    "PTDBPitchClassificationBenchmark",
    "PTDBTUGDataset",
    "PTDBVoiceActivityClassificationBenchmark",
    "RidgeBenchmarkClassifier",
    "RidgeBenchmarkRegressor",
    "SequenceModelingTask",
    "SpeechCommandsClassificationBenchmark",
    "SpeechCommandsDataset",
    "TIMITDataset",
    "TIMITPhonemeSequenceModelingBenchmark",
    "TIMITSpeechDurationRegressionBenchmark",
    "TIMITTextSequenceModelingBenchmark",
    "TaskError",
    "TransformerBenchmarkClassifier",
    "TransformerBenchmarkRegressor",
    "TransformerDecoderProbe",
    "VCTKDataset",
    "VCTKGenderClassificationBenchmark",
    "compute_token_error_rate",
    "extract_representations",
    "validate_dataset",
]
