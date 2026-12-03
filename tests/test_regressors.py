import pytest
import torch

from audio_benchmark.regressors import (
    BaseRegressor,
    KNNBenchmarkRegressor,
    MLPBenchmarkRegressor,
    RidgeBenchmarkRegressor,
    TransformerBenchmarkRegressor,
)


@pytest.fixture
def synthetic_regression_data():
    torch.manual_seed(42)
    X = torch.randn(16, 8, dtype=torch.float32)
    weights = torch.randn(8, 1, dtype=torch.float32)
    y = (X @ weights).squeeze(-1)
    return X[:12], y[:12], X[12:], y[12:]


def _all_regressors(normalize_features: bool = True) -> list[BaseRegressor]:
    return [
        RidgeBenchmarkRegressor(normalize_features=normalize_features),
        KNNBenchmarkRegressor(n_neighbors=2, normalize_features=normalize_features),
        MLPBenchmarkRegressor(
            hidden_dim=16,
            epochs=1,
            batch_size=8,
            device="cpu",
            show_progress=False,
            normalize_features=normalize_features,
        ),
        TransformerBenchmarkRegressor(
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
@pytest.mark.parametrize("index", range(4))
def test_regressor_protocol(
    synthetic_regression_data, index: int, normalize_features: bool
):
    X_train, y_train, X_test, y_test = synthetic_regression_data
    reg = _all_regressors(normalize_features)[index]

    assert reg.fit(X_train, y_train) is reg
    assert (reg.scaler is not None) == normalize_features

    preds = reg.predict(X_test)
    assert isinstance(preds, torch.Tensor)
    assert preds.shape == (len(X_test),)

    metrics = reg.evaluate(X_test, y_test)
    assert set(metrics) == {"mse", "rmse", "mae", "r2", "pearson_r"}
    assert metrics["mse"] >= 0.0


def test_transformer_regressor_accepts_sequences():
    torch.manual_seed(42)
    X = torch.randn(10, 6, 8, dtype=torch.float32)
    y = torch.randn(10, dtype=torch.float32)
    for aggregation in ("cls", "mean"):
        reg = TransformerBenchmarkRegressor(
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
        assert reg.accepts_sequence is True
        reg.fit(X[:8], y[:8])
        assert reg.predict(X[8:]).shape == (2,)


def test_ridge_regressor_does_not_mutate_input(synthetic_regression_data):
    X_train, y_train, _, _ = synthetic_regression_data
    X_before = X_train.clone()
    for normalize_features in (True, False):
        reg = RidgeBenchmarkRegressor(normalize_features=normalize_features)
        assert reg.model.copy_X is False
        reg.fit(X_train, y_train)
        assert torch.equal(X_train, X_before)


def test_knn_regressor_rejects_too_few_samples(synthetic_regression_data):
    X_train, y_train, _, _ = synthetic_regression_data
    with pytest.raises(ValueError, match="at least n_neighbors=20"):
        KNNBenchmarkRegressor(n_neighbors=20).fit(X_train, y_train)


def test_mlp_regressor_num_layers(synthetic_regression_data):
    X_train, y_train, X_test, _ = synthetic_regression_data
    for num_layers in (0, 2):
        mlp = MLPBenchmarkRegressor(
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
        MLPBenchmarkRegressor(num_layers=-1, device="cpu")


def test_torch_regressors_restore_target_scale():
    torch.manual_seed(0)
    X = torch.randn(64, 4)
    y = 1000.0 + 50.0 * X[:, 0]
    reg = MLPBenchmarkRegressor(
        hidden_dim=32, epochs=50, batch_size=16, device="cpu", show_progress=False
    )
    reg.fit(X, y)
    preds = reg.predict(X)
    # Targets are standardized for training; predictions must be mapped back to target units.
    assert abs(float(preds.mean()) - 1000.0) < 25.0
