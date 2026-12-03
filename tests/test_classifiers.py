import pytest
import torch

from audio_benchmark.classifiers import (
    BaseClassifier,
    KNNBenchmarkClassifier,
    LogisticBenchmarkClassifier,
    MLPBenchmarkClassifier,
    RidgeBenchmarkClassifier,
    TransformerBenchmarkClassifier,
)


@pytest.fixture
def synthetic_data():
    torch.manual_seed(42)
    X = torch.randn(20, 8, dtype=torch.float32)
    y = torch.tensor([0] * 10 + [1] * 10, dtype=torch.long)
    X[y == 1] += 2.0
    perm = torch.randperm(20)
    X, y = X[perm], y[perm]
    return X[:14], y[:14], X[14:], y[14:]


def _all_classifiers(normalize_features: bool = True) -> list[BaseClassifier]:
    return [
        RidgeBenchmarkClassifier(normalize_features=normalize_features),
        LogisticBenchmarkClassifier(normalize_features=normalize_features),
        KNNBenchmarkClassifier(n_neighbors=3, normalize_features=normalize_features),
        MLPBenchmarkClassifier(
            hidden_dim=16,
            epochs=1,
            batch_size=8,
            device="cpu",
            show_progress=False,
            normalize_features=normalize_features,
        ),
        TransformerBenchmarkClassifier(
            d_model=16,
            nhead=2,
            num_layers=1,
            dim_feedforward=32,
            epochs=1,
            batch_size=4,
            device="cpu",
            show_progress=False,
            normalize_features=normalize_features,
        ),
    ]


@pytest.mark.parametrize("normalize_features", [True, False])
@pytest.mark.parametrize("index", range(5))
def test_classifier_protocol(synthetic_data, index: int, normalize_features: bool):
    X_train, y_train, X_test, y_test = synthetic_data
    clf = _all_classifiers(normalize_features)[index]

    assert clf.fit(X_train, y_train) is clf
    assert (clf.scaler is not None) == normalize_features

    preds = clf.predict(X_test)
    assert isinstance(preds, torch.Tensor)
    assert preds.shape == (len(X_test),)

    proba = clf.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert torch.allclose(proba.sum(dim=1).double(), torch.ones(len(X_test)).double())

    metrics = clf.evaluate(X_test, y_test)
    assert set(metrics) == {"accuracy", "macro_f1", "micro_f1"}


def test_transformer_classifier_accepts_sequences():
    torch.manual_seed(42)
    X = torch.randn(10, 6, 8, dtype=torch.float32)
    y = torch.tensor([0, 1] * 5, dtype=torch.long)
    for aggregation in ("cls", "mean"):
        clf = TransformerBenchmarkClassifier(
            d_model=16,
            nhead=2,
            num_layers=1,
            dim_feedforward=32,
            aggregation=aggregation,
            epochs=1,
            batch_size=4,
            device="cpu",
            show_progress=False,
        )
        assert clf.accepts_sequence is True
        clf.fit(X[:8], y[:8])
        assert clf.predict(X[8:]).shape == (2,)
        assert clf.predict_proba(X[8:]).shape == (2, 2)


def test_ridge_classifier_does_not_mutate_input(synthetic_data):
    X_train, y_train, _, _ = synthetic_data
    X_before = X_train.clone()
    for normalize_features in (True, False):
        clf = RidgeBenchmarkClassifier(normalize_features=normalize_features)
        assert clf.model.copy_X is False
        clf.fit(X_train, y_train)
        assert torch.equal(X_train, X_before)


def test_knn_classifier_rejects_too_few_samples(synthetic_data):
    X_train, y_train, _, _ = synthetic_data
    with pytest.raises(ValueError, match="at least n_neighbors=20"):
        KNNBenchmarkClassifier(n_neighbors=20).fit(X_train, y_train)


def test_mlp_classifier_num_layers(synthetic_data):
    X_train, y_train, X_test, _ = synthetic_data
    for num_layers in (0, 2):
        mlp = MLPBenchmarkClassifier(
            hidden_dim=32,
            num_layers=num_layers,
            epochs=1,
            batch_size=8,
            device="cpu",
            show_progress=False,
        )
        mlp.fit(X_train, y_train)
        assert mlp.predict(X_test).shape == (len(X_test),)

    with pytest.raises(ValueError, match="num_layers must be non-negative"):
        MLPBenchmarkClassifier(num_layers=-1, device="cpu")


def test_transformer_classifier_invalid_arguments():
    with pytest.raises(ValueError, match="must be divisible by nhead"):
        TransformerBenchmarkClassifier(d_model=10, nhead=4, device="cpu")
    with pytest.raises(ValueError, match="aggregation must be"):
        TransformerBenchmarkClassifier(aggregation="max", device="cpu")


def test_torch_classifiers_empty_predict_returns_empty_long_tensor(synthetic_data):
    X_train, y_train, _, _ = synthetic_data

    mlp = MLPBenchmarkClassifier(
        hidden_dim=16, epochs=1, batch_size=8, device="cpu", show_progress=False
    )
    mlp.fit(X_train, y_train)
    mlp_empty = mlp.predict(torch.empty(0, X_train.shape[1]))
    assert mlp_empty.shape == (0,)
    assert mlp_empty.dtype == torch.long

    tf = TransformerBenchmarkClassifier(
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        epochs=1,
        device="cpu",
        show_progress=False,
    )
    tf.fit(X_train, y_train)
    tf_empty = tf.predict(torch.empty(0, 4, X_train.shape[1]))
    assert tf_empty.shape == (0,)
    assert tf_empty.dtype == torch.long


def test_unfitted_torch_classifier_raises(synthetic_data):
    _, _, X_test, _ = synthetic_data
    with pytest.raises(RuntimeError, match="not been fitted"):
        MLPBenchmarkClassifier(device="cpu").predict(X_test)
