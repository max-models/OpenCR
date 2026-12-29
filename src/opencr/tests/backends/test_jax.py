"""The JAX backend against the reference: rates, AD Jacobians, vmapped reductions, gradients."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

import opencr
from opencr.backends.batched import batched_scan
from opencr.core import (
    ELECTRON_STATE,
    Conditions,
    Constant,
    Reaction,
    ReactionNetwork,
)
from opencr.core.conditions import RadiationTrapping
from opencr.data.hydrogen import hydrogen_levels
from opencr.kinetics.eedf import Generalized
from opencr.kinetics.effective import SingularSystemError

jax = pytest.importorskip("jax")
from opencr.backends.jax_backend import JaxModel, x64  # noqa: E402
from opencr.inference import propagate, sensitivities  # noqa: E402

E = ELECTRON_STATE


@pytest.fixture(scope="module")
def model() -> opencr.Model:
    return opencr.load_model("hydrogen/atomic/basic", n_max=5)


@pytest.fixture(scope="module")
def collisional() -> opencr.Model:
    # no Function rate: the JAX rates are then exactly the reference's
    return opencr.load_model(
        "hydrogen/atomic/basic", n_max=5, radiative_recombination_=False
    )


def test_rates_match_the_reference(model, collisional) -> None:
    conditions = Conditions(2.0, 1e18, escape={"A:2-1": 0.3})
    exact = JaxModel(collisional, conditions)
    for t in (0.7, 5.0, 60.0):
        reference = collisional.evaluator.coefficients(
            conditions.replace(electron_temperature=t)
        )
        assert np.asarray(exact.rates(t)) == pytest.approx(reference, rel=1e-10)
    batch = np.asarray(exact.rates(np.array([0.7, 5.0, 60.0])))
    assert batch.shape == (3, len(collisional.network.reactions))
    assert batch[1] == pytest.approx(np.asarray(exact.rates(5.0)), rel=1e-12)
    # a Function rate (radiative recombination) is tabulated: within 1e-3
    tabulated = JaxModel(model, conditions)
    reference = model.evaluator.coefficients(
        conditions.replace(electron_temperature=5.0)
    )
    assert np.asarray(tabulated.rates(5.0)) == pytest.approx(reference, rel=1e-3)
    with pytest.raises(ValueError, match="EEDF"):
        JaxModel(model, Conditions.from_eedf(Generalized(2.0, 2.0)))


def test_ion_cross_sections_use_the_ion_temperature() -> None:
    model = opencr.load_model("hydrogen/molecular/ions")
    conditions = Conditions(5.0, 1e18, ion_temperature=0.5, gas_temperature=0.05)
    names = [r.name for r in model.network.reactions]
    index = [
        names.index(name)
        for name in ("mutual_neutralization", "hminus_h_associative_detachment")
    ]
    reference = model.evaluator.coefficients(conditions)[index]
    rates = np.asarray(JaxModel(model, conditions).rates(5.0))[index]
    assert rates == pytest.approx(reference, rel=1e-10, abs=0.0)


@pytest.mark.slow
def test_ad_jacobian_matches_the_analytic_one(model) -> None:
    # quasi-neutral, every state evolving: the n_e terms are in the Jacobian
    conditions = Conditions(2.0, None, totals={"H": 1e19})
    jm = JaxModel(model, conditions)
    system = model.system(conditions.replace(electron_temperature=3.0))
    n = np.geomspace(1e10, 1e19, system.size)
    assert np.asarray(jm.rhs(n, 3.0)) == pytest.approx(system.rhs(n), rel=1e-6)
    analytic = system.jacobian(n).toarray()
    assert np.asarray(jm.jacobian(n, 3.0)) == pytest.approx(
        analytic, rel=1e-6, abs=1e-6 * np.abs(analytic).max()
    )
    # given n_e and prescribed drivers
    given = Conditions(2.0, 1e18, densities={"H(n=1)": 1e19, "H+": 1e18})
    jm = JaxModel(model, given)
    system = model.system(given)
    n = np.geomspace(1e10, 1e15, system.size)
    analytic = system.jacobian(n).toarray()
    assert np.asarray(jm.jacobian(n, 2.0, 1e18)) == pytest.approx(
        analytic, rel=1e-6, abs=1e-6 * np.abs(analytic).max()
    )
    # finite differences of the JAX rhs agree with the AD Jacobian
    step = 1e-6 * n
    numeric = np.column_stack(
        [
            (
                np.asarray(jm.rhs(n + h * e, 2.0, 1e18))
                - np.asarray(jm.rhs(n - h * e, 2.0, 1e18))
            )
            / (2 * h)
            for h, e in zip(step, np.eye(system.size), strict=True)
        ]
    )
    assert numeric == pytest.approx(
        analytic, rel=1e-4, abs=1e-5 * np.abs(analytic).max()
    )


def test_nonlinear_network_has_a_jacobian_but_no_reduction() -> None:
    (g, x), ion = hydrogen_levels(2)
    network = ReactionNetwork(
        [g, x, ion],
        [
            Reaction("exc", (E, g), (E, x), "excitation", Constant(value=1e-15)),
            Reaction("rad", (x,), (g,), "spontaneous_emission", Constant(value=1e8)),
            Reaction(
                "pair", (x, x), (g, ion, E), "penning_ionization", Constant(value=1e-16)
            ),
            Reaction(
                "rr", (E, ion), (g,), "radiative_recombination", Constant(value=1e-19)
            ),
        ],
    )
    model = opencr.Model(network)
    conditions = Conditions(2.0, None, totals={"H": 1e19})
    jm = JaxModel(model, conditions)
    system = model.system(conditions)
    n = np.array([1e19, 1e15, 1e17])
    assert np.asarray(jm.jacobian(n, 2.0)) == pytest.approx(
        system.jacobian(n).toarray(), rel=1e-10
    )
    with pytest.raises(ValueError, match="one heavy reactant"):
        jm.reduction(2.0, 1e18)
    with pytest.raises(ValueError, match="one heavy reactant"):
        jm.effective_rate("H(n=1)", "H+", 2.0, 1e18)


def test_vmapped_reduction_matches_the_batched_path(collisional) -> None:
    conditions = Conditions(1.0, 1e18)
    temperatures = np.array([1.0, 5.0, 30.0])
    densities = np.array([1e17, 1e20])
    grid_t, grid_n = np.meshgrid(temperatures, densities, indexing="ij")
    jm = JaxModel(collisional, conditions)
    reduction = jm.reduction(grid_t, grid_n)
    data = batched_scan(collisional, conditions, temperatures, densities)
    shape = (3, 2)
    assert reduction.effective.reshape(*shape, 2, 2) / grid_n[
        ..., None, None
    ] == pytest.approx(data["effective_rate"].values, rel=1e-8)
    assert reduction.pec.reshape(*shape, *reduction.pec.shape[1:]) == pytest.approx(
        data["pec"].values, rel=1e-8
    )
    assert (
        reduction.drivers == ("H(n=1)", "H+")
        and reduction.to_dataset()["pec"].ndim == 3
    )
    everything = Conditions(
        1.0, 1e18, densities={n: 1.0 for n in collisional.state_names}
    )
    with pytest.raises(ValueError, match="nothing to reduce"):
        JaxModel(collisional, everything).reduction(2.0, 1e18)


def test_singular_reduction_is_reported() -> None:
    (g, x), ion = hydrogen_levels(2)
    lossless = ReactionNetwork(
        [g, x, ion],
        [
            Reaction("exc", (E, g), (E, x), "excitation", Constant(value=1e-15)),
            Reaction(
                "rr", (E, ion), (g,), "radiative_recombination", Constant(value=1e-19)
            ),
        ],
    )
    jm = JaxModel(
        opencr.Model(lossless, drivers=("H(n=1)", "H+")), Conditions(1.0, 1e18)
    )
    with pytest.raises(SingularSystemError):
        jm.reduction(1.0, 1e18)


def test_gradient_of_an_effective_rate(collisional) -> None:
    jm = JaxModel(collisional, Conditions(1.0, 1e18))
    s_cr = jm.effective_rate("H(n=1)", "H+", 5.0, 1e18)
    reference = collisional.effective_rates(
        Conditions(5.0, 1e18, densities={"H(n=1)": 1.0, "H+": 1.0})
    ).effective_rate("H(n=1)", "H+")
    assert float(s_cr) == pytest.approx(reference, rel=1e-8)
    slopes = jax.grad(jm.effective_rate, argnums=(2, 3))
    with x64():
        gradient = slopes("H(n=1)", "H+", 5.0, 1e18)
    with pytest.raises(TypeError, match="x64"):
        slopes("H(n=1)", "H+", 5.0, 1e18)

    def at(t: float, n: float) -> float:
        return float(jm.effective_rate("H(n=1)", "H+", t, n))

    d_t = (at(5.0 * (1 + 1e-6), 1e18) - at(5.0 * (1 - 1e-6), 1e18)) / (1e-5)
    d_n = (at(5.0, 1e18 * (1 + 1e-6)) - at(5.0, 1e18 * (1 - 1e-6))) / (2e12)
    assert float(gradient[0]) == pytest.approx(d_t, rel=1e-5)
    assert float(gradient[1]) == pytest.approx(d_n, rel=1e-4)


@pytest.mark.slow
def test_the_backend_leaves_the_precision_of_the_process_alone() -> None:
    # in a process of its own: another test may have changed JAX's configuration
    script = """
import jax, jax.numpy as jnp, numpy as np, opencr
from opencr.backends.jax_backend import JaxModel
from opencr.inference import sensitivities
assert jnp.ones(2).dtype == jnp.float32
model = opencr.load_model("hydrogen/atomic/basic", n_max=3)
conditions = opencr.Conditions(5.0, 1e18, densities={"H(n=1)": 1e18, "H+": 1e18})
jm = JaxModel(model, conditions)
n = np.ones(jm.system.size)
for value in (jm.rates(5.0), jm.rhs(n, 5.0, 1e18), jm.jacobian(n, 5.0, 1e18),
              jm.effective_rate("H(n=1)", "H+", 5.0, 1e18),
              jm.reduction(5.0, 1e18).effective):
    assert not isinstance(value, jax.Array) and value.dtype == np.float64
assert np.all((jm.rates(5.0) * 2 > 0.0) == (model.evaluator.coefficients(conditions) > 0.0))
sensitivities(model, conditions, ["population:H(n=2)"], derivative="automatic")
assert jnp.ones(2).dtype == jnp.float32 and not jax.config.jax_enable_x64
"""
    environment = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    subprocess.run([sys.executable, "-c", script], check=True, env=environment)


# Sensitivities to the rates --------------------------------------------------------#
HYDROGEN = {"H(n=1)": 1e18, "H+": 1e18}
METAL_WALLS = {"Ar+": 1e5, "Ar(m)": 1e4, "Cu+": 1e5, "Cu++": 1e5}

#: model, its options, the conditions and the mode
STEADY_STATES = {
    "quasi-static": (
        "hydrogen/atomic/basic", {"n_max": 5},
        Conditions(5.0, 1e18, densities=HYDROGEN), "quasi-static",
    ),
    "closed": (
        "hydrogen/atomic/basic", {"n_max": 5},
        Conditions(2.0, 1e19, totals={"H": 1e19}), "full",
    ),
    "quasi-neutral": (
        "hydrogen/atomic/basic", {"n_max": 5},
        Conditions(1.5, None, totals={"H": 1e19}), "full",
    ),
    "nonlinear": (
        "argon/metastable", {"metal": "Cu", "wall_loss": METAL_WALLS},
        Conditions(3.0, 1e18, densities={"Ar": 1e20, "Cu": 1e18}), "quasi-static",
    ),
    # the prescribed ion counts in n_e, next to the evolving ones
    "quasi-neutral with a prescribed ion": (
        "argon/metastable", {"metal": "Cu", "wall_loss": METAL_WALLS},
        Conditions(3.0, None, densities={"Ar": 1e20, "Cu": 1e18, "Cu+": 1e18}),
        "quasi-static",
    ),
    "escape factor": (
        "hydrogen/atomic/basic", {"n_max": 5},
        Conditions(5.0, 1e18, densities=HYDROGEN, escape={"A:2-1": 0.1}),
        "quasi-static",
    ),
    "eedf": (
        "hydrogen/atomic/basic", {"n_max": 4},
        Conditions.from_eedf(
            Generalized(5.0, 2.0), electron_density=1e18, densities=HYDROGEN
        ),
        "quasi-static",
    ),
}  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize("case", STEADY_STATES)
def test_population_sensitivities_match_finite_differences(case) -> None:
    name, options, conditions, mode = STEADY_STATES[case]
    model = opencr.load_model(name, **options)
    outputs = [f"population:{state}" for state in model.state_names]
    automatic = sensitivities(
        model, conditions, outputs, mode=mode, derivative="automatic"
    )
    numeric = sensitivities(model, conditions, outputs, mode=mode, step=1e-3)
    assert automatic.dims == numeric.dims and automatic.attrs["mode"] == mode
    np.testing.assert_array_equal(automatic.reaction, numeric.reaction)
    # the central differences are off by step^2 / 6 times a third derivative of order
    # one (2e-7), and by the tolerance of the steady solve over the step
    np.testing.assert_allclose(automatic, numeric, rtol=0.0, atol=2e-7)
    assert np.abs(automatic).max() > 0.5
    for state in conditions.densities:  # a prescribed density does not move
        assert np.all(automatic.sel(output=f"population:{state}") == 0.0)


@pytest.mark.slow
def test_every_kind_of_quantity_has_its_sensitivities(model) -> None:
    conditions = Conditions(5.0, 1e18, densities=HYDROGEN)
    outputs = [
        "effective_rate:H(n=1)>H+",
        "effective_rate:H+>H(n=1)",
        "emissivity:A:3-2",
        "electron_cooling:H(n=1)",
        "ratio:emissivity:A:3-2/emissivity:A:4-2",
    ]
    automatic = sensitivities(model, conditions, outputs, derivative="automatic")
    numeric = sensitivities(model, conditions, outputs, step=1e-3)
    np.testing.assert_allclose(automatic, numeric, rtol=0.0, atol=2e-7)
    linear = propagate(model, conditions, outputs[:1], derivative="automatic")
    assert linear.relative == pytest.approx(
        propagate(model, conditions, outputs[:1], step=1e-3).relative, rel=1e-6
    )


def test_cooling_by_recombination_and_what_is_not_positive(model) -> None:
    # of an ion, radiative recombination is not counted; positive only when hot
    outputs = ["electron_cooling:H+"]
    hot = Conditions(1000.0, 1e18, densities=HYDROGEN)
    automatic = sensitivities(model, hot, outputs, derivative="automatic")
    numeric = sensitivities(model, hot, outputs, step=5e-4)
    np.testing.assert_allclose(automatic, numeric, rtol=0.0, atol=2e-7)
    cold = Conditions(1.0, 1e20, densities=HYDROGEN)
    assert np.all(np.isnan(sensitivities(model, cold, outputs, derivative="automatic")))
    with np.errstate(invalid="ignore"):
        assert np.all(np.isnan(sensitivities(model, cold, outputs)))


@pytest.mark.slow
def test_effective_rates_with_a_driver_as_the_partner() -> None:
    # Penning ionization of the prescribed Cu is a loss of Ar(m): its density counts
    argon = opencr.load_model(
        "argon/metastable", metal="Cu", wall_loss=METAL_WALLS, pooling=False
    )
    conditions = Conditions(3.0, 1e18, densities={"Ar": 1e20, "Cu": 1e20, "Cu+": 1e17})
    outputs = ["effective_rate:Ar>Cu+"]
    automatic = sensitivities(argon, conditions, outputs, derivative="automatic")
    numeric = sensitivities(argon, conditions, outputs, step=1e-3)
    assert float(automatic.sel(reaction="penning:Cu").item()) > 0.1
    np.testing.assert_allclose(automatic, numeric, rtol=0.0, atol=2e-7)


def test_an_empty_plasma_has_the_sensitivities_of_its_prescribed_states() -> None:
    argon = opencr.load_model("argon/metastable", metal="Cu", wall_loss=METAL_WALLS)
    empty = Conditions(3.0, None, densities={"Ar": 1e20, "Cu": 1e18})
    outputs = ["population:Ar", "population:Ar+"]
    assert argon.solve_steady_state(empty).population("Ar+") == 0.0
    s = sensitivities(argon, empty, outputs, derivative="automatic")
    assert np.all(s[0] == 0.0) and np.all(np.isnan(s[1]))


def test_a_two_level_atom_has_its_closed_form() -> None:
    # n_x = k_exc n_e n_g / (A + k_ion n_e)
    (g, x), ion = hydrogen_levels(2)
    a, k_exc, k_ion, ne = 3.0e8, 1.0e-15, 1.0e-13, 1.0e21
    network = ReactionNetwork(
        [g, x, ion],
        [
            Reaction("exc", (E, g), (E, x), "excitation", Constant(value=k_exc)),
            Reaction("rad", (x,), (g,), "spontaneous_emission", Constant(value=a)),
            Reaction("ion", (E, x), (E, E, ion), "ionization", Constant(value=k_ion)),
        ],
    )
    atom = opencr.Model(network, drivers=(g.name, ion.name))
    conditions = Conditions(1.0, ne, densities={g.name: 1e19, ion.name: 1e18})
    s = sensitivities(
        atom, conditions, [f"population:{x.name}"], derivative="automatic"
    )
    loss = a + k_ion * ne
    expected = [1.0, -a / loss, -k_ion * ne / loss]
    np.testing.assert_allclose(s.values[0], expected, rtol=1e-13)


def test_an_inverse_moves_with_its_forward_reaction_or_alone(model) -> None:
    conditions = Conditions(1.0, 1e21, densities=HYDROGEN)
    outputs = ["population:H(n=2)"]
    names = ["exc:1-2", "dex:2-1"]
    both = sensitivities(model, conditions, outputs, names, derivative="automatic")
    numeric = sensitivities(model, conditions, outputs, names, step=1e-3)
    np.testing.assert_allclose(both, numeric, rtol=0.0, atol=2e-7)
    assert float(both[0, 0]) > 0.1 and float(both[0, 1]) < -0.01


def test_what_automatic_sensitivities_refuse(model) -> None:
    conditions = Conditions(5.0, 1e18, densities=HYDROGEN)
    outputs = ["population:H(n=2)"]
    trapped = conditions.replace(trapping=RadiationTrapping(0.1))
    with pytest.raises(ValueError, match="trapping"):
        sensitivities(model, trapped, outputs, derivative="automatic")
    with pytest.raises(KeyError, match="nope"):
        sensitivities(model, conditions, outputs, ["nope"], derivative="automatic")
    with pytest.raises(ValueError, match="derivative"):
        sensitivities(model, conditions, outputs, derivative="exact")
    argon = opencr.load_model("argon/metastable", wall_loss={"Ar(m)": 1e4, "Ar+": 1e5})
    with pytest.raises(ValueError, match="one quasi-static"):
        sensitivities(
            argon,
            Conditions(3.0, 1e18, densities={"Ar": 1e20}),
            ["effective_rate:Ar>Ar"],
            derivative="automatic",
        )
    empty = sensitivities(model, conditions, outputs, [], derivative="automatic")
    assert empty.shape == (1, 0)
