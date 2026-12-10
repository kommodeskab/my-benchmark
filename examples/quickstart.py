"""Run every task type on synthetic data with a small dummy encoder."""

import torch

from audio_benchmark import (
    AudioBenchmark,
    CTCSequenceProbe,
    DummyAudioDataset,
    DummyAudioModel,
    FrameClassificationTask,
    FrameRegressionTask,
    GenerativeWaveformTask,
    GlobalClassificationTask,
    GlobalRegressionTask,
    KNNBenchmarkClassifier,
    RidgeBenchmarkClassifier,
    RidgeBenchmarkRegressor,
    SequenceModelingTask,
    TransformerBenchmarkRegressor,
    TransformerDecoderProbe,
    TransformerWaveformProbe,
)


def main() -> None:
    torch.manual_seed(0)
    model = DummyAudioModel(representation_dim=64)
    train = DummyAudioDataset(num_samples=40, num_classes=4, seed=0)
    test = DummyAudioDataset(num_samples=16, num_classes=4, seed=1)

    tasks = [
        GlobalClassificationTask(classifier=RidgeBenchmarkClassifier()),
        GlobalClassificationTask(classifier=KNNBenchmarkClassifier(n_neighbors=3)),
        GlobalRegressionTask(regressor=RidgeBenchmarkRegressor()),
        GlobalRegressionTask(regressor=TransformerBenchmarkRegressor(epochs=10)),
        FrameClassificationTask(classifier=RidgeBenchmarkClassifier()),
        FrameRegressionTask(regressor=RidgeBenchmarkRegressor()),
        SequenceModelingTask(probe=CTCSequenceProbe(epochs=10)),
        SequenceModelingTask(probe=TransformerDecoderProbe(epochs=10)),
        GenerativeWaveformTask(probe=TransformerWaveformProbe(epochs=5)),
    ]

    for task in tasks:
        benchmark = AudioBenchmark(
            train_dataset=train,
            test_dataset=test,
            task=task,
        )
        results = benchmark.run(model=model, model_name="dummy", show_progress=False)
        for result in results:
            print(
                f"{result.task_name:22s} rep {result.representation_index}: "
                f"value={result.value:.4f}  normalized={result.normalized_value:.4f}"
            )

    results[0].print_summary()


if __name__ == "__main__":
    main()
