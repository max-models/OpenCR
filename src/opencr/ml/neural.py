"""A small neural network for `opencr.ml.Surrogate`, trained with JAX.

`NeuralNetwork` has the ``fit`` and ``predict`` of a scikit-learn regressor, so
it takes the place of the Gaussian process in a `Surrogate`, on the same
dataset, split and held-out errors::

    Surrogate(NeuralNetwork()).fit(dataset)

JAX gives the gradient of the loss and is imported only by ``fit`` (the
``jax`` extra); the trained network predicts with NumPy.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from methodcard import method
from scipy.optimize import minimize

__all__ = ["NeuralNetwork"]


def _forward(layers: Sequence[tuple[Any, Any]], x: Any, namespace: Any) -> Any:
    """The network's output, with ``namespace`` NumPy or ``jax.numpy``."""
    for weights, bias in layers[:-1]:
        x = namespace.tanh(x @ weights + bias)
    weights, bias = layers[-1]
    return x @ weights + bias


def _scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean and the standard deviation of every column (1 for a constant one)."""
    spread = values.std(axis=0)
    return values.mean(axis=0), np.where(spread > 0.0, spread, 1.0)


@method(
    equations={
        "network": r"\hat y = W_L\, h_{L-1} + b_L, \qquad h_l = \tanh(W_l h_{l-1} + b_l), \qquad h_0 = x",
        "loss": r"\mathcal L = \frac{1}{N M}\sum_{s,m} (\hat y_{sm} - y_{sm})^2 + \alpha \sum_l \lVert W_l\rVert^2",
    },
    assumptions=(
        r"inputs and outputs scaled to zero mean and unit variance over the training samples",
        r"all samples at once, by L-BFGS (SciPy) in float64 with the gradient from `jax.value_and_grad`; weights start as $\mathcal N(0, 1/n_\mathrm{in})$ from the seed",
    ),
)
class NeuralNetwork:
    """A fully connected network with ``tanh`` layers, a regressor for `Surrogate`.

    Args:
        hidden: The width of each hidden layer.
        weight_decay: The factor ``alpha`` of the squared weights in the loss.
        iterations: The limit of the L-BFGS iterations.
        seed: The seed of the first weights.

    Attributes:
        layers: The weights and the bias of each layer.
        loss: The loss at the end of `fit`.
        converged: Whether `fit` ended before its limit of iterations. A network that
            did not may still be good: the held-out errors tell.
    """

    def __init__(
        self,
        hidden: Sequence[int] = (32, 32),
        weight_decay: float = 1.0e-8,
        iterations: int = 3000,
        seed: int = 0,
    ) -> None:
        """Store the options; `fit` makes the weights."""
        if not all(width > 0 for width in hidden):
            raise ValueError("every hidden layer needs a width > 0")
        self.hidden = tuple(hidden)
        self.weight_decay = float(weight_decay)
        self.iterations = int(iterations)
        self.seed = seed
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []
        self.loss = float("nan")
        self.converged = False
        self._single = False
        self._x_scale = self._y_scale = (np.zeros(1), np.ones(1))

    def fit(self, x: np.ndarray, y: np.ndarray) -> NeuralNetwork:
        """Train on inputs ``(sample, input)`` and targets ``(sample,)`` or ``(sample, output)``."""
        try:
            import jax
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "NeuralNetwork.fit needs JAX: uv pip install 'opencr[jax]'"
            ) from error
        import jax.numpy as jnp
        from jax.flatten_util import ravel_pytree

        from opencr.backends.jax_backend import x64

        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        self._single = y.ndim == 1
        y = y.reshape(len(x), -1)
        self._x_scale, self._y_scale = _scale(x), _scale(y)
        x = (x - self._x_scale[0]) / self._x_scale[1]
        y = (y - self._y_scale[0]) / self._y_scale[1]
        widths = (x.shape[1], *self.hidden, y.shape[1])
        rng = np.random.default_rng(self.seed)
        start = [
            (rng.standard_normal((a, b)) / np.sqrt(a), np.zeros(b))
            for a, b in zip(widths[:-1], widths[1:], strict=True)
        ]
        with x64():
            flat, unflatten = ravel_pytree(start)

            @jax.jit
            def objective(parameters: Any) -> Any:
                def loss(parameters: Any) -> Any:
                    layers = unflatten(parameters)
                    error = _forward(layers, x, jnp) - y
                    size = sum(jnp.sum(weights**2) for weights, _ in layers)
                    return jnp.mean(error**2) + self.weight_decay * size

                return jax.value_and_grad(loss)(parameters)

            def host(parameters: np.ndarray) -> tuple[float, np.ndarray]:
                value, gradient = objective(parameters)
                return float(value), np.asarray(gradient)

            found = minimize(
                host,
                np.asarray(flat),
                jac=True,
                method="L-BFGS-B",
                options={
                    "maxiter": self.iterations,
                    "maxfun": 2 * self.iterations,
                    "ftol": 1.0e-12,
                    "gtol": 1.0e-9,
                },
            )
            self.layers = [
                (np.asarray(w), np.asarray(b)) for w, b in unflatten(found.x)
            ]
        self.loss = float(found.fun)
        self.converged = found.nit < self.iterations
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the outputs at ``x`` ``(sample, input)``, shaped as the targets of `fit`."""
        if not self.layers:
            raise RuntimeError("fit the network first")
        scaled = (np.asarray(x, dtype=float) - self._x_scale[0]) / self._x_scale[1]
        y = _forward(self.layers, scaled, np) * self._y_scale[1] + self._y_scale[0]
        return y[:, 0] if self._single else y
