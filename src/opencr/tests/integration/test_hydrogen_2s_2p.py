"""The atomic hydrogen model with H(2s) and H(2p): its limits, data and backends."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_genlaguerre, gammaln

import opencr
from opencr.backends.batched import BatchedQuasiStatic, batched_scan
from opencr.core import Conditions, Constant, Reaction, ReactionNetwork
from opencr.core.conditions import RadiationTrapping
from opencr.data import check_network_data
from opencr.data.hydrogen import einstein_a, hydrogen_levels, share_to_2s
from opencr.kinetics.eedf import Generalized
from opencr.kinetics.effective import quasi_static

NAME = "hydrogen/atomic/2s-2p"
N_MAX = 8


@pytest.fixture(scope="module")
def model() -> opencr.Model:
    return opencr.load_model(NAME, n_max=N_MAX)


@pytest.fixture(scope="module")
def basic() -> opencr.Model:
    return opencr.load_model("hydrogen/atomic/basic", n_max=N_MAX)


def conditions(ne: float, te: float = 3.0, protons: float | None = None) -> Conditions:
    densities = {"H(n=1)": 1.0e18, "H+": ne if protons is None else protons}
    return Conditions(te, ne, densities=densities, ion_temperature=0.5)


def test_network(model, basic) -> None:
    names = model.network.state_names
    assert names[:4] == ("H(n=1)", "H(2s)", "H(2p)", "H(n=3)") and names[-1] == "H+"
    assert "H(n=2)" not in names and "H(n=2)" in basic.network.state_names
    assert model.network.problems() == [] and check_network_data(model.network) == []
    assert all(
        r.is_inverse or r.provenance is not None for r in model.network.reactions
    )
    decay = model.network.reaction("2hv:2s-1")
    assert decay.equation == "H(2s) -> H(n=1) + 2 hv"
    # 2 -> 1 emits from 2p only; the parts of m -> 2 add up to the bundled rate
    k = model.rate_coefficients(conditions(1e18))
    assert k["A:2p-1"] == pytest.approx(6.2649e8, rel=0.01)
    assert k["2hv:2s-1"] == pytest.approx(8.2294, rel=1e-4)
    for m in range(3, N_MAX + 1):
        assert k[f"A:{m}-2s"] + k[f"A:{m}-2p"] == pytest.approx(einstein_a(m, 2))


def test_strong_mixing_gives_the_bundled_populations(model, basic) -> None:
    case = conditions(1e18)
    network = model.network
    k = model.evaluator.coefficients(case)
    mixing = np.array([r.kind == "l_mixing" for r in network.reactions])
    split = quasi_static(network, np.where(mixing, 1e6 * k, k), case)
    n1 = np.array([case.densities[d] for d in split.drivers])
    split_n = dict(zip(split.excited, split.coefficients @ n1, strict=True))
    assert split_n["H(2p)"] == pytest.approx(3.0 * split_n["H(2s)"], rel=1e-3)
    # the same rates in a network bundled by hand, 2s and 2p with their weights 1/4, 3/4
    levels, ion = hydrogen_levels(N_MAX)
    share = {"H(2s)": 0.25, "H(2p)": 0.75}

    def bundle(states):
        return tuple(levels[1] if s.name in share else s for s in states)

    reactions, rates = [], []
    for reaction, rate, mixes in zip(network.reactions, k, mixing, strict=True):
        if mixes:
            continue
        for state in reaction.reactants:
            rate = rate * share.get(state.name, 1.0)
        ends = bundle(reaction.reactants), bundle(reaction.products)
        reactions.append(Reaction(reaction.name, *ends, "other", Constant(value=rate)))
        rates.append(rate)
    hand = quasi_static(
        ReactionNetwork([*levels, ion], reactions), np.array(rates), case
    )
    hand_n = dict(zip(hand.excited, hand.coefficients @ n1, strict=True))
    basic_n = basic.solve_steady_state(case).populations
    split_n["H(n=2)"] = split_n["H(2s)"] + split_n["H(2p)"]
    for n in range(2, N_MAX + 1):
        name = f"H(n={n})"
        assert split_n[name] == pytest.approx(hand_n[name], rel=1e-3), name
        assert split_n[name] == pytest.approx(basic_n[name], rel=0.10), name


@pytest.mark.parametrize("ne", [1e8, 1e13])
def test_the_metastable_at_low_density_has_its_analytic_balance(model, ne) -> None:
    # gains: excitation and cascades; losses: two photons, and mixing and electron
    # impact from 2s (2p -> 2s is 1e-6 of the gain: 2p decays at 6e8 1/s)
    case = conditions(ne, protons=ne)
    k = model.rate_coefficients(case)
    n1 = case.densities["H(n=1)"]
    upper: dict[int, float] = {}
    for m in range(N_MAX, 2, -1):
        lower = ["1", "2s", "2p", *map(str, range(3, m))]
        gain = ne * n1 * k[f"exc:1-{m}"] + ne * ne * k[f"rr:{m}"]
        gain += sum(n * k[f"A:{j}-{m}"] for j, n in upper.items())
        upper[m] = gain / sum(k[f"A:{m}-{low}"] for low in lower)
    gain = ne * n1 * k["exc:1-2s"] + ne * ne * k["rr:2s"]
    gain += sum(n * k[f"A:{m}-2s"] for m, n in upper.items())
    mixing = ne * (k["mix:2s-2p:e"] + k["mix:2s-2p:H+"])
    impact = k["ion:2s"] + k["dex:2s-1"]
    impact += sum(k[f"exc:2s-{m}"] for m in range(3, N_MAX + 1))
    expected = gain / (k["2hv:2s-1"] + mixing + ne * impact)
    solved = model.solve_steady_state(case).population("H(2s)")
    assert solved == pytest.approx(expected, rel=1e-3)
    # the two sides of the density where mixing takes over from the two photons
    assert (mixing > k["2hv:2s-1"]) == (ne > 1e10)


def _radial(n: int, l: int, r: float) -> float:  # noqa: E741
    """``r R_nl(r)`` of hydrogen, ``r`` in Bohr radii."""
    rho = 2.0 * r / n
    log_norm = 0.5 * (
        3 * np.log(2.0 / n) + gammaln(n - l) - np.log(2.0 * n) - gammaln(n + l + 1)
    )
    envelope = np.exp(log_norm - rho / 2.0 + l * np.log(rho))
    return r * envelope * eval_genlaguerre(n - l - 1, 2 * l + 1, rho)


@pytest.mark.parametrize("m", [3, 4, 7, 20, 60])
def test_the_share_of_2s_agrees_with_the_radial_integrals(m) -> None:
    def squared(lower: int, upper: int) -> float:
        # the wave functions of n = 2 end at about 80 Bohr radii
        value, _ = quad(
            lambda r: _radial(2, lower, r) * r * _radial(m, upper, r),
            1e-12, 90.0, limit=400, epsabs=1e-13, epsrel=1e-11,
        )  # fmt: skip
        return value**2

    to_2s = squared(0, 1)
    to_2p = squared(1, 0) + 2.0 * squared(1, 2)
    assert share_to_2s(m) == pytest.approx(to_2s / (to_2s + to_2p), rel=1e-8)


def test_the_share_of_2s_from_the_oscillator_strengths() -> None:
    # f(2s-3p) = 0.4349, f(2p-3s) = 0.0136, f(2p-3d) = 0.6958, weights 2 and 6
    to_2s, to_2p = 2 * 0.4349, 6 * (0.0136 + 0.6958)
    assert share_to_2s(3) == pytest.approx(to_2s / (to_2s + to_2p), rel=1e-3)
    with pytest.raises(ValueError, match="3"):
        share_to_2s(2)


def test_two_photons_are_no_line_and_are_not_trapped(model, basic) -> None:
    case = conditions(1e18).replace(trapping=RadiationTrapping(length=0.05))
    result = model.solve_steady_state(case)
    lines = result.emission()
    names = list(lines["line"].values)
    assert "A:2p-1" in names and "2hv:2s-1" not in names
    labels = dict(zip(names, lines["label"].values, strict=True))
    assert labels["A:2p-1"] == "Ly-α"
    assert (labels["A:3-2s"], labels["A:3-2p"]) == ("H-α (2s)", "H-α (2p)")
    k = dict(zip(model.evaluator.names, result.rates, strict=True))
    assert k["2hv:2s-1"] == pytest.approx(8.2294, rel=1e-4)
    # the absorption of Ly-α by 1s is that of the bundled line, so is its escape factor
    bundled = basic.solve_steady_state(case)
    trapped = dict(zip(basic.evaluator.names, bundled.rates, strict=True))
    assert k["A:2p-1"] < 0.5 * 6.2649e8
    assert k["A:2p-1"] == pytest.approx(4.0 / 3.0 * trapped["A:2-1"], rel=1e-3)


def test_the_protons_mix(model) -> None:
    few = model.solve_steady_state(conditions(1e16, protons=0.0))
    many = model.solve_steady_state(conditions(1e16, protons=1e16))
    assert many.population("H(2s)") < 0.1 * few.population("H(2s)")
    electrons = opencr.load_model(NAME, n_max=N_MAX, proton_mixing=False)
    alone = electrons.solve_steady_state(conditions(1e16, protons=0.0))
    assert few.population("H(2s)") == pytest.approx(alone.population("H(2s)"))
    # the 2s population per H(1s) needs the real H+ density, the ionization hardly
    real = model.effective_rates(conditions(1e16))
    placeholder = model.effective_rates(conditions(1e16, protons=1.0))
    pair = ("H(2s)", "H(n=1)")
    ratio = placeholder.population_coefficient(*pair) / real.population_coefficient(
        *pair
    )
    assert ratio > 10.0
    assert placeholder.effective_rate("H(n=1)", "H+") == pytest.approx(
        real.effective_rate("H(n=1)", "H+"), rel=0.01
    )


@pytest.mark.parametrize("ne", [1e19, None])
def test_a_closed_plasma_is_nonlinear_and_converges(model, basic, ne) -> None:
    case = Conditions(1.5, ne, totals={"H": 1e19}, ion_temperature=0.5)
    split = model.solve_steady_state(case, mode="full")
    bundled = basic.solve_steady_state(case, mode="full")
    assert split.report.converged
    assert sum(split.populations.values()) == pytest.approx(1e19, rel=1e-9)
    fraction, expected = (
        r.population("H+") / r.population("H(n=1)") for r in (split, bundled)
    )
    assert fraction == pytest.approx(expected, rel=0.01)


def test_mixing_with_a_non_maxwellian_distribution(model) -> None:
    # no threshold and no energy gap: the inverse is the forward rate over 3 for any EEDF
    case = Conditions.from_eedf(
        Generalized(2.0, 2.0),
        electron_density=1e18,
        densities={"H(n=1)": 1e18, "H+": 1e18},
    )
    k = model.rate_coefficients(case)
    assert all(np.isfinite(value) for value in k.values())
    assert k["mix:2p-2s:e"] == pytest.approx(k["mix:2s-2p:e"] / 3.0, rel=1e-6)
    assert model.solve_steady_state(case).population("H(2s)") > 0.0


def test_backends(model) -> None:
    with pytest.raises(ValueError, match="one heavy"):
        BatchedQuasiStatic(model)
    linear = opencr.load_model(NAME, n_max=N_MAX, proton_mixing=False)
    data = batched_scan(linear, Conditions(1.0, 1e18), [2.0, 5.0], [1e18])
    assert data.sizes["electron_temperature"] == 2
    # scans evaluate the proton mixing at the ion temperature
    case = conditions(1e18)
    scan = model.evaluator.coefficients_scan(case, np.array([3.0]))[0]
    point = model.evaluator.coefficients(case)
    assert scan == pytest.approx(point, rel=1e-10, abs=0.0)


def test_options() -> None:
    small = opencr.load_model(NAME, n_max=2)
    assert small.solve_steady_state(conditions(1e18)).population("H(2s)") > 0.0
    deuterium = opencr.load_model(NAME, n_max=3, isotope="D")
    assert deuterium.drivers == ("D(n=1)", "D+")
    assert deuterium.name == "d/atomic/2s-2p"
    # the cross section depends on the speed: deuterons of 1 eV mix as protons of 0.5 eV
    hydrogen = opencr.load_model(NAME, n_max=3)
    ratio = (
        hydrogen.network.reaction("mix:2s-2p:H+").rate.mass
        / deuterium.network.reaction("mix:2s-2p:D+").rate.mass
    )
    assert ratio == pytest.approx(0.5, rel=2e-3)
    warm = Conditions(3.0, 1e18, ion_temperature=1.0)
    light = hydrogen.rate_coefficients(warm.replace(ion_temperature=ratio))
    heavy = deuterium.rate_coefficients(warm)
    assert heavy["mix:2s-2p:D+"] == pytest.approx(light["mix:2s-2p:H+"], rel=2e-3)
    bare = opencr.load_model(
        NAME, n_max=3, deexcitation=False, three_body_recombination=False,
        radiative_recombination_=False,
    )  # fmt: skip
    kinds = {r.kind for r in bare.network.reactions}
    assert kinds == {
        "excitation", "spontaneous_emission", "ionization", "l_mixing",
        "two_photon_emission",
    }  # fmt: skip
