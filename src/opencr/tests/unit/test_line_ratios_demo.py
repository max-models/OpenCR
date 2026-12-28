"""The line ratio demo of the docs (docs/src/components)."""

import importlib.util
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import opencr
from opencr.data.hydrogen import einstein_a

DEMO = Path(__file__).parents[4] / "docs" / "src" / "components" / "line_ratios_demo.py"
pytestmark = pytest.mark.skipif(not DEMO.exists(), reason="needs the repository")

CHOICES = ("H-β / H-α", "H-γ / H-α", "H-γ / H-β")


def load():
    spec = importlib.util.spec_from_file_location("line_ratios_demo", DEMO)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo():
    return load()


def test_the_choices_are_those_of_the_page(demo) -> None:
    page = DEMO.parents[1] / "content/docs/getting-started/live-demo.mdx"
    assert tuple(demo.RATIOS) == CHOICES
    for ratio in CHOICES:
        assert f"'{ratio}'" in page.read_text(encoding="utf-8")


@pytest.mark.slow
@pytest.mark.parametrize("ratio", CHOICES)
@pytest.mark.parametrize(
    "temperature, ne, fraction", [(0.5, 1e16, 1e2), (3.0, 1e19, 1.0), (30, 1e21, 1e-4)]
)
def test_the_ratio_is_that_of_a_steady_state(
    demo, ratio, temperature, ne, fraction
) -> None:
    model = opencr.load_model("hydrogen/atomic/basic", n_max=30)
    conditions = opencr.Conditions(
        electron_temperature=temperature,
        electron_density=ne,
        densities={"H(n=1)": fraction * ne, "H+": ne},
    )
    emissivity = model.solve_steady_state(conditions).emission()["emissivity"]
    top, bottom = (float(emissivity.sel(line=line)) for line in demo.RATIOS[ratio])
    result = demo.run(ratio, temperature, ne, fraction)
    assert result["numbers"][ratio] == pytest.approx(top / bottom, rel=1e-10, abs=0.0)


def test_every_corner_is_finite_and_passes_through_the_marker(demo) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        corners = product(CHOICES, (0.5, 30.0), (1e16, 1e21), (1e-4, 1e2))
        for ratio, temperature, ne, fraction in corners:
            result = demo.run(ratio, temperature, ne, fraction)
            value = result["numbers"][ratio]
            for figure, at in zip(result["figure"], (temperature, ne), strict=True):
                line, marker = figure["data"]
                y = np.asarray(line["y"])
                assert np.all(np.isfinite(y) & (y > 0.0))
                assert marker["y"] == [value]
                assert line["y"][
                    int(np.argmin(np.abs(np.log(line["x"]) - np.log(at))))
                ] == (pytest.approx(value, rel=1e-10, abs=0.0))
            shares = [v for k, v in result["numbers"].items() if k != ratio]
            assert len(shares) == 2 and all(0.0 <= share <= 1.0 for share in shares)


@pytest.mark.parametrize("ratio", CHOICES)
def test_a_dense_plasma_in_saha_equilibrium_gives_the_boltzmann_ratio(
    demo, ratio
) -> None:
    temperature, ne = 1.0, 1e28
    # (2 pi m_e kT / h^2)^(3/2) at 1 eV, m^-3; H(n=1) and the proton: g = 2 and 1
    quantum_density = 3.0125e27
    fraction = ne * np.exp(13.598 / temperature) / quantum_density
    result = demo.run(ratio, temperature, ne, fraction)
    upper = [int(line[2]) for line in demo.RATIOS[ratio]]
    # g = 2 n^2 and E_n = -13.598 eV / n^2
    top, bottom = (
        n**2 * einstein_a(n, 2) * np.exp(13.598 / n**2 / temperature) for n in upper
    )
    assert result["numbers"][ratio] == pytest.approx(top / bottom, rel=1e-3)


@pytest.mark.slow
def test_a_new_neutral_fraction_needs_no_new_solve() -> None:
    demo = load()
    demo.run(electron_temperature=2.0, electron_density=3e18)
    # one set of rate coefficients per temperature, one reduction per point of the curves
    misses = demo._rates.cache_info().misses, demo._lines.cache_info().misses
    points = len(demo.TEMPERATURES), len(demo.DENSITIES)
    assert misses == (points[0] + 1, sum(points) + 1)
    demo.run(electron_temperature=2.0, electron_density=3e18, neutral_fraction=0.1)
    assert (demo._rates.cache_info().misses, demo._lines.cache_info().misses) == misses
