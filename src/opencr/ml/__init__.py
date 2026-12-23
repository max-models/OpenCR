"""Optional machine-learning surrogates of the CR solver. Imports scikit-learn and JAX only when used.

* `generate_dataset`: solutions over sampled conditions, with
  provenance and a reproducible train/validation/test split;
* `Surrogate`: a scikit-learn baseline with held-out errors, speed-up
  and an out-of-domain flag. The solver stays the reference;
* `NeuralNetwork`: a small network trained with JAX, to put in a `Surrogate`
  instead of its Gaussian process.
"""

from opencr.ml.dataset import SPLITS, generate_dataset, manifest_digest, split_indices
from opencr.ml.neural import NeuralNetwork
from opencr.ml.surrogate import Prediction, Surrogate

__all__ = [
    "SPLITS",
    "NeuralNetwork",
    "Prediction",
    "Surrogate",
    "generate_dataset",
    "manifest_digest",
    "split_indices",
]
