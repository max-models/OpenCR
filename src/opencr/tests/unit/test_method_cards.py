"""The method cards of opencr: complete, seen by the docs, and checked."""

import pytest
from methodcard.testing import method_suite

pytest.importorskip("jax")  # the suite imports every module, the JAX backend too

TestMethodCards = method_suite("opencr")
