"""Datasets and the scikit-learn baseline surrogate."""

from __future__ import annotations

import time

import numpy as np
import pytest

import opencr
from opencr.inference import Observation, fit

pytest.importorskip("sklearn")

from opencr.ml import (  # noqa: E402
    NeuralNetwork,
    Surrogate,
    generate_dataset,
    manifest_digest,
    split_indices,
)

OUTPUTS = ["effective_rate:H(n=1)>H+", "effective_rate:H+>H(n=1)"]
BOUNDS = {"electron_temperature": (1.0, 30.0), "electron_density": (1e17, 1e20)}


@pytest.fixture(scope="module")
def model() -> opencr.Model:
    return opencr.load_model("hydrogen/atomic/basic", n_max=6)


@pytest.fixture(scope="module")
def dataset(model):
    base = opencr.Conditions(5.0, 1e18, densities={"H(n=1)": 1e18, "H+": 1e18})
    return generate_dataset(model, base, BOUNDS, OUTPUTS, samples=160, seed=3)


def test_dataset_provenance_and_split(model, dataset) -> None:
    assert dataset.attrs["manifest_sha256"] == manifest_digest(model)
    assert dataset.attrs["seed"] == 3 and dataset.attrs["solve_time"] > 0.0
    x = dataset["inputs"].values
    assert np.all(x >= dataset["low"].values) and np.all(x <= dataset["high"].values)
    counts = np.bincount(dataset["split"].values)
    assert counts.tolist() == [112, 24, 24]
    np.testing.assert_array_equal(split_indices(160, seed=4), dataset["split"].values)
    with pytest.raises(ValueError):
        split_indices(10, (0.5, 0.5))


def test_surrogate_errors_speed_and_domain(model, dataset) -> None:
    surrogate = Surrogate().fit(dataset)
    report = surrogate.evaluate(dataset)
    assert float(report["median_error"].max()) < 0.05
    assert report.attrs["speed_up"] > 1.0
    inside = surrogate.predict([[5.0, 1e18], [100.0, 1e18]])
    assert inside.in_domain.tolist() == [True, False]
    assert surrogate.provenance["model"] == model.name
    with pytest.raises(RuntimeError):
        Surrogate().predict([[5.0, 1e18]])


def test_surrogate_as_forward_model(dataset) -> None:
    surrogate = Surrogate().fit(dataset)
    truth = surrogate.forward(np.array([4.0, 2e18]))
    observations = [
        Observation(n, float(v), 0.05) for n, v in zip(OUTPUTS, truth, strict=True)
    ]
    best = fit(surrogate.forward, observations, BOUNDS)
    assert best.parameters["electron_temperature"] == pytest.approx(4.0, rel=0.05)


@pytest.mark.slow
def test_the_neural_network_on_the_dataset_of_the_gaussian_process(dataset) -> None:
    pytest.importorskip("jax")
    start = time.perf_counter()
    network = Surrogate(NeuralNetwork()).fit(dataset)
    assert time.perf_counter() - start < 60.0
    report = network.evaluate(dataset)
    assert float(report["median_error"].max()) < 0.02
    assert float(report["max_error"].max()) < 0.2
    # the test samples were not seen: the training ones have the smaller error
    assert float(network.evaluate(dataset, split=0)["median_error"].max()) < float(
        report["median_error"].max()
    )
    assert network.predict([[5.0, 1e18], [100.0, 1e18]]).in_domain.tolist() == [1, 0]
    again = Surrogate(NeuralNetwork()).fit(dataset)
    point = np.array([4.0, 2e18])
    np.testing.assert_allclose(again.forward(point), network.forward(point))


def test_the_neural_network_as_a_regressor() -> None:
    pytest.importorskip("jax")
    x = np.linspace(-1.0, 1.0, 40)[:, None] * [1.0, 0.0] + [0.0, 3.0]  # one constant
    y = np.sin(3.0 * x[:, 0])
    network = NeuralNetwork(hidden=(8,)).fit(x, y)
    assert network.predict(x).shape == y.shape
    np.testing.assert_allclose(network.predict(x), y, atol=1e-2)
    both = NeuralNetwork(hidden=(8,)).fit(x, np.column_stack([y, 2.0 - y]))
    assert both.predict(x[:3]).shape == (3, 2)
    assert [w.dtype for w, _ in both.layers] == [np.float64, np.float64]
    linear = NeuralNetwork(hidden=()).fit(x, 2.0 * x[:, 0] + 1.0)
    np.testing.assert_allclose(linear.predict(x), 2.0 * x[:, 0] + 1.0, atol=1e-4)
    assert linear.converged and not NeuralNetwork(iterations=2).fit(x, y).converged
    with pytest.raises(RuntimeError, match="fit"):
        NeuralNetwork().predict(x)
    with pytest.raises(ValueError, match="width"):
        NeuralNetwork(hidden=(8, 0))
