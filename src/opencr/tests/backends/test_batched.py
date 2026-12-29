"""The batched cunumpy path against the per-point NumPy/SciPy reference."""

from __future__ import annotations

import cunumpy
import numpy as np
import pytest
from plasmacoll import CrossSection

import opencr
from opencr.backends import device
from opencr.backends.batched import BatchedQuasiStatic, batched_scan
from opencr.core import (
    ELECTRON_STATE,
    Arrhenius,
    Conditions,
    Constant,
    CrossSectionRate,
    DetailedBalance,
    Function,
    Reaction,
    ReactionNetwork,
    Tabulated,
)
from opencr.data.hydrogen import hydrogen_levels
from opencr.kinetics.eedf import Generalized
from opencr.kinetics.effective import SingularSystemError
from opencr.kinetics.rates import RateEvaluator

E = ELECTRON_STATE


@pytest.fixture(scope="module")
def model() -> opencr.Model:
    return opencr.load_model("hydrogen/atomic/basic", n_max=8)


def test_device() -> None:
    assert device() == ("gpu" if cunumpy.get_backend() == "cupy" else "cpu")


def test_batched_rates_match_the_per_point_evaluation() -> None:
    (g, x), ion = hydrogen_levels(2)
    network = ReactionNetwork(
        [g, x, ion],
        [
            Reaction(
                "exc", (E, g), (E, x), "excitation", Arrhenius(a=1e-14, b=0.5, c=10.2)
            ),
            Reaction(
                "rad",
                (x,),
                (g,),
                "spontaneous_emission",
                Constant(value=1e8),
                escape=0.5,
            ),
            Reaction(
                "ion",
                (E, g),
                (E, E, ion),
                "ionization",
                Tabulated(
                    temperatures=(1.0, 10.0, 100.0),
                    values=(1e-16, 1e-14, 2e-14),
                    threshold=13.6,
                ),
            ),
            Reaction(
                "rr",
                (E, ion),
                (g,),
                "radiative_recombination",
                Function(function=lambda t: 1e-19 / np.sqrt(t), label="rr"),
            ),
            Reaction(
                "gas",
                (g, x),
                (g, g),
                "quenching",
                Arrhenius(a=1e-16, depends_on="gas"),
            ),
        ],
    )
    model = opencr.Model(network)
    conditions = Conditions(1.0, 1e18, escape={"rad": 0.25})
    temperatures = np.geomspace(0.3, 300.0, 7)
    batched = model.evaluator.coefficients_batched(conditions, temperatures)
    k = np.asarray(cunumpy.to_numpy(batched))
    assert k.shape == (7, 5)
    for i, t in enumerate(temperatures):
        point = model.evaluator.coefficients(conditions.replace(electron_temperature=t))
        assert k[i] == pytest.approx(point, rel=1e-12)
    assert k[0, 1] == pytest.approx(0.25e8)
    assert model.evaluator.coefficients_scan(conditions, temperatures) == pytest.approx(
        k
    )
    with pytest.raises(ValueError, match="> 0"):
        model.evaluator.coefficients_batched(conditions, [1.0, -1.0])
    eedf = Conditions.from_eedf(Generalized(2.0, 2.0))
    with pytest.raises(ValueError, match="Maxwellian"):
        model.evaluator.coefficients_batched(eedf, temperatures)


def test_batched_cross_sections_use_their_own_temperature() -> None:
    (g, x), ion = hydrogen_levels(2)
    table = CrossSection([10.2, 12.0, 30.0, 300.0], [0.0, 1e-20, 5e-20, 2e-20])
    reactions = []
    for name, partner in (("electron", E), ("ion", ion), ("gas", g)):
        rate = CrossSectionRate(depends_on=name, cross_section=table, mass=8e-28)
        reactions += [
            Reaction(name, (partner, g), (partner, x), "excitation", rate),
            Reaction(
                f"{name}:back",
                (partner, x),
                (partner, g),
                "deexcitation",
                DetailedBalance(forward=name),
            ),
        ]
    evaluator = RateEvaluator(ReactionNetwork([g, x, ion], reactions))
    conditions = Conditions(1.0, 1e18, ion_temperature=2.0, gas_temperature=0.5)
    temperatures = np.array([0.7, 5.0, 60.0])
    k = evaluator.coefficients_scan(conditions, temperatures)
    for i, t in enumerate(temperatures):
        point = evaluator.coefficients(conditions.replace(electron_temperature=t))
        assert k[i] == pytest.approx(point, rel=1e-12, abs=0.0)
    # the same table: the rates of ions, gas and electrons agree only at equal temperatures
    same = Conditions(2.0, 1e18, ion_temperature=2.0, gas_temperature=2.0)
    equal = evaluator.coefficients_scan(same, np.array([2.0]))[0]
    assert equal[:2] == pytest.approx(equal[2:4], rel=1e-12, abs=0.0)
    assert k[:, 2] == pytest.approx(np.full(3, equal[2]), rel=1e-12, abs=0.0)


def test_batched_reduction_matches_the_reference(model) -> None:
    temperatures = np.array([1.0, 5.0, 30.0])
    densities = np.array([1e17, 1e20])
    data = batched_scan(model, Conditions(1.0, 1e18), temperatures, densities)
    assert data.attrs["device"] == device()
    assert data["effective_rate"].dims == (
        "electron_temperature",
        "electron_density",
        "target",
        "source",
    )
    for i, t in enumerate(temperatures):
        for j, n in enumerate(densities):
            conditions = Conditions(t, n, densities={"H(n=1)": 1e19, "H+": 1e18})
            reference = model.effective_rates(conditions)
            assert data["effective_rate"].values[i, j] == pytest.approx(
                reference.effective / n, rel=1e-9
            )
            assert data["population_coefficient"].values[i, j] == pytest.approx(
                reference.coefficients / n, rel=1e-9
            )
            pec = model.solve_steady_state(conditions).photon_emissivity_coefficients()
            assert data["pec"].values[i, j] == pytest.approx(pec.values, rel=1e-9)
            assert list(data["line"].values) == list(pec["line"].values)


def test_reduction_accessors(model) -> None:
    conditions = Conditions(1.0, 1e18, densities={"H(n=1)": 1e19, "H+": 1e18})
    reduction = BatchedQuasiStatic(model).run(conditions, [2.0, 20.0], 1e19)
    reference = model.effective_rates(
        conditions.replace(electron_temperature=20.0, electron_density=1e19)
    )
    assert reduction.effective_rate("H(n=1)", "H+")[1] == pytest.approx(
        reference.effective_rate("H(n=1)", "H+")
    )
    assert reduction.population_coefficient("H(n=3)", "H+")[1] == pytest.approx(
        reference.population_coefficient("H(n=3)", "H+")
    )
    assert reduction.rates.shape == (2, len(model.network.reactions))
    assert reduction.to_dataset()["pec"].shape == (2, 28, 2)


def test_structure_errors(model) -> None:
    (g, x), ion = hydrogen_levels(2)
    nonlinear = ReactionNetwork(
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
    with pytest.raises(ValueError, match="one heavy reactant"):
        BatchedQuasiStatic(opencr.Model(nonlinear))
    lossless = ReactionNetwork(
        [g, x, ion],
        [
            Reaction("exc", (E, g), (E, x), "excitation", Constant(value=1e-15)),
            Reaction(
                "rr", (E, ion), (g,), "radiative_recombination", Constant(value=1e-19)
            ),
        ],
    )
    batched = BatchedQuasiStatic(opencr.Model(lossless, drivers=("H(n=1)", "H+")))
    with pytest.raises(SingularSystemError, match="no loss process"):
        batched.run(Conditions(1.0, 1e18), 1.0, 1e18)
    with pytest.raises(ValueError, match="no drivers"):
        BatchedQuasiStatic(opencr.Model(lossless)).run(Conditions(1.0, 1e18), 1.0, 1e18)
    with pytest.raises(ValueError, match="> 0"):
        BatchedQuasiStatic(model).run(Conditions(1.0, 1e18), 1.0, 0.0)
    everything = Conditions(1.0, 1e18, densities={n: 1.0 for n in model.state_names})
    reduction = BatchedQuasiStatic(model).run(everything, [1.0, 2.0], 1e18)
    assert reduction.excited == () and reduction.coefficients.shape == (2, 0, 9)


def test_singular_matrix_is_reported(model, monkeypatch) -> None:
    def failing(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(cunumpy.linalg, "solve", failing)
    with pytest.raises(SingularSystemError, match="singular"):
        BatchedQuasiStatic(model).run(Conditions(1.0, 1e18), 1.0, 1e18)
