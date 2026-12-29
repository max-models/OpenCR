"""Atomic hydrogen resolved in the principal quantum number.

``hydrogen/atomic/basic``: the levels H(n=1..n_max) and the proton, with

* electron-impact excitation ``n -> m`` and ionization of every level (Janev,
  Reiter and Samm 2003, section 2.1, and Johnson 1972, through
  `plasmacoll.atomic_hydrogen`);
* spontaneous emission ``m -> n`` (Johnson's oscillator strengths);
* electron-impact de-excitation and three-body recombination by detailed
  balance, and radiative recombination (Janev, Reiter and Samm, eqs. 21-22),
  each of which can be switched off.

Above n = 24, where Johnson's excitation formula fails, the excitations
involving a level ``n > 24`` use the Maxwellian rate coefficients of Vriens
and Smeets (1980) (`plasmacoll.atomic_hydrogen.vriens_smeets_excitation_rate`),
so ``n_max`` can reach `MAX_LEVEL`.

``hydrogen/atomic/2s-2p`` (`atomic_hydrogen_2s_2p_network`): the same with
n = 2 split into the metastable 2s and 2p.

The drivers of the quasi-static solves are H(n=1) and H+.
"""

from __future__ import annotations

from dataclasses import replace

from methodcard import method
from plasma_params.units import to_unit
from plasmacoll.atomic_hydrogen import (
    JOHNSON_MAX_LEVEL,
    electron_mixing_fit,
    excitation_fit,
    ionization_fit,
    proton_mixing_cross_section,
    radiative_recombination_rate,
    subshell_excitation_fit,
    subshell_ionization_fit,
    transition_energy,
    vriens_smeets_excitation_rate,
)

from opencr.core.network import ReactionNetwork
from opencr.core.rates import Constant, CrossSectionRate, DetailedBalance, Function
from opencr.core.reactions import Reaction
from opencr.core.species import ELECTRON_STATE, State
from opencr.data.hydrogen import (
    EINSTEIN_A_PROVENANCE,
    IMPACT_PROVENANCE,
    MIXING_PROVENANCE,
    RADIATIVE_RECOMBINATION_PROVENANCE,
    TWO_PHOTON_PROVENANCE,
    TWO_PHOTON_RATE,
    VRIENS_SMEETS_PROVENANCE,
    einstein_a,
    hydrogen_levels,
    n2_subshells,
    radiative_recombination,
    share_to_2s,
)
from opencr.data.provenance import Provenance, Reference

__all__ = [
    "ASSUMPTIONS",
    "ASSUMPTIONS_2S_2P",
    "MAX_LEVEL",
    "atomic_hydrogen_2s_2p_network",
    "atomic_hydrogen_network",
]

#: The highest ``n_max`` (the Vriens-Smeets rates hold for any n; the limit
#: keeps the number of reactions, ~3 n_max^2 / 2, manageable).
MAX_LEVEL = 60

#: The assumptions of the model, listed in its manifest.
ASSUMPTIONS = (
    "States resolved in the principal quantum number n only; the l sub-states are "
    "statistically populated (fast l-mixing), which underestimates the 2s population "
    "at low density (`hydrogen/atomic/2s-2p` resolves 2s and 2p).",
    "Levels above n_max are omitted (no continuum lowering, no extrapolation to "
    "n -> infinity); effective recombination at low density depends on n_max.",
    "Electron collisions only: heavy-particle (proton, atom) excitation, ionization and "
    "l-mixing of the excited states are omitted.",
    "Two-photon decay of 2s and fine structure are omitted.",
    "Optically thin unless escape factors are given in the conditions.",
    "De-excitation and three-body recombination follow from excitation and ionization "
    "by detailed balance (Klein-Rosseland for de-excitation with any EEDF; Saha at the "
    "electron temperature, the effective one for a non-Maxwellian EEDF, for three-body "
    "recombination).",
    "Cross sections from Janev, Reiter and Samm (2003) section 2.1 and Johnson (1972): "
    "10-20% from the ground state, 20-50% near threshold between excited states.",
    "Excitations involving a level above n = 24 use the Maxwellian rate coefficients of "
    "Vriens and Smeets (1980) (about 20%; up to a factor 2 below Johnson's near "
    "threshold), evaluated at the effective temperature for a non-Maxwellian EEDF.",
)


#: The assumptions of the model with 2s and 2p, listed in its manifest.
ASSUMPTIONS_2S_2P = (
    "n = 2 is resolved in 2s and 2p; the l sub-states of every level n >= 3 are "
    "statistically populated (fast l-mixing).",
    ASSUMPTIONS[1],
    "Electron collisions only, except the mixing of 2s and 2p by protons (or deuterons): "
    "other heavy-particle excitation and ionization are omitted.",
    "2s and 2p have the same electron excitation cross sections to n >= 3, those of n = 2.",
    "2s is lost by two photons, mixing and electron impact only: its quenching by walls, by "
    "H and H2 and by electric fields is omitted, so its population is an upper limit where "
    "those are faster (low electron density).",
    "2s and 2p are degenerate (no fine structure or Lamb "
    "shift, except in the cut-off of the proton mixing).",
    "The proton mixing has no Debye cut-off: up to 2% too fast at 1e19 m^-3 and 16% at "
    "1e20 m^-3 (electrons of 1 to 5 eV).",
    *ASSUMPTIONS[4:],
)


class _VriensSmeets:
    """``K_VS(n -> m, T)``: a picklable callable for `Function`."""

    def __init__(self, n: int, m: int) -> None:
        self.n, self.m = n, m

    def __call__(self, temperature):
        return vriens_smeets_excitation_rate(self.n, self.m, temperature)


class _RadiativeRecombination:
    """``alpha_rr(n, T)``: a picklable callable for `Function`."""

    def __init__(self, n: int) -> None:
        self.n = n

    def __call__(self, temperature):
        return radiative_recombination(self.n, temperature)


class _SubshellRecombination:
    """``alpha_rr(2s or 2p, T)``: a picklable callable for `Function`."""

    def __init__(self, subshell: str) -> None:
        self.subshell = subshell

    def __call__(self, temperature):
        return radiative_recombination_rate(self.subshell, temperature)


def _impact_provenance(source: str) -> Provenance:
    """The provenance of an electron-impact fit, with its equation and table."""
    reference = IMPACT_PROVENANCE.reference
    return replace(
        IMPACT_PROVENANCE,
        reference=Reference(reference.citation, url=reference.url, detail=source),
    )


@method(
    equations={
        "excitation": r"e + \mathrm{H}(n) \to e + \mathrm{H}(m): \ \text{Janev-Reiter-Samm eqs. (4), (5); Johnson for } m \le 24; \ \text{Vriens-Smeets rate above}",
        "deexcitation": r"e + \mathrm{H}(m) \to e + \mathrm{H}(n): \ \text{detailed balance of the excitation}",
        "emission": r"\mathrm{H}(m) \to \mathrm{H}(n) + h\nu: \ A_{mn}",
        "ionization": r"e + \mathrm{H}(n) \to 2e + \mathrm{H}^+: \ \text{Janev-Reiter-Samm eq. (14) for } n \le 3, \ \text{Johnson above}",
        "recombination": r"2e + \mathrm{H}^+ \to e + \mathrm{H}(n): \ \text{Saha inverse of the ionization}; \qquad e + \mathrm{H}^+ \to \mathrm{H}(n) + h\nu: \ \alpha_n",
        "count": r"N_{\mathrm{reactions}} = \tfrac32\, n_{\max}(n_{\max} - 1) + 3 n_{\max}",
    },
    assumptions=(
        r"$2 \le n_{\max} \le 60$; drivers H(n=1) and H$^+$",
        r"$n$-bundled levels with statistically populated $l$ sub-states (underestimates 2s at low density, see `hydrogen/atomic/2s-2p`); no levels above $n_{\max}$, no continuum lowering",
        r"electron collisions only (no proton or atom impact, no $l$-mixing); no two-photon decay of 2s",
        r"cross sections tabulated by plasmacoll to 10$^4$ eV and held above; Vriens-Smeets rates are Maxwellian only (evaluated at $T_{\mathrm{eff}}$ for another EEDF)",
        r"`deexcitation`, `three_body_recombination` and `radiative_recombination_` switch their processes off",
    ),
    references=(
        "[Janev, Reiter and Samm, Jül-4105 (2003)](https://eirene.de/Documentation/report_4105.pdf), sect. 2.1",
        "[Johnson, Astrophys. J. 174, 227 (1972)](https://doi.org/10.1086/151486)",
        "[Vriens and Smeets, Phys. Rev. A 22, 940 (1980)](https://doi.org/10.1103/PhysRevA.22.940), eq. (17)",
        "[NIST Atomic Spectra Database](https://physics.nist.gov/asd)",
    ),
    components=(
        hydrogen_levels,
        einstein_a,
        radiative_recombination,
        CrossSectionRate,
        DetailedBalance,
        Function,
    ),
)
def atomic_hydrogen_network(
    n_max: int = 20,
    isotope: str = "H",
    deexcitation: bool = True,
    three_body_recombination: bool = True,
    radiative_recombination_: bool = True,
    max_energy: float = 1.0e4,
) -> ReactionNetwork:
    """Return the network of ``hydrogen/atomic/basic``.

    Args:
        n_max: The highest principal quantum number, at most `MAX_LEVEL`;
            above 24 the Vriens-Smeets rates take over from Johnson's formula.
        isotope: ``"H"`` or ``"D"`` (the same data; the species are renamed).
        deexcitation: Include electron-impact de-excitation.
        three_body_recombination: Include three-body recombination.
        radiative_recombination_: Include radiative recombination.
        max_energy: The last tabulated cross-section energy in eV, or a
            quantity such as ``"10 keV"``.
    """
    max_energy = to_unit(max_energy, "eV", "max_energy")
    if not 2 <= n_max <= MAX_LEVEL:
        raise ValueError(f"n_max must be in [2, {MAX_LEVEL}]")
    levels, ion = hydrogen_levels(n_max, isotope)
    e = ELECTRON_STATE
    reactions: list[Reaction] = []
    for lower in range(1, n_max + 1):
        for upper in range(lower + 1, n_max + 1):
            name = f"exc:{lower}-{upper}"
            low, up = levels[lower - 1], levels[upper - 1]
            if upper > JOHNSON_MAX_LEVEL:
                rate = Function(
                    function=_VriensSmeets(lower, upper),
                    label=f"Vriens-Smeets excitation {lower} -> {upper}",
                    threshold=transition_energy(lower, upper),
                )
                provenance = VRIENS_SMEETS_PROVENANCE
            else:
                fit = excitation_fit(lower, upper)
                rate = CrossSectionRate(cross_section=fit.cross_section(max_energy))
                provenance = _impact_provenance(fit.source)
            reactions.append(
                Reaction(name, (e, low), (e, up), "excitation", rate, provenance)
            )
            if deexcitation:
                reactions.append(
                    Reaction(
                        f"dex:{upper}-{lower}",
                        (e, up),
                        (e, low),
                        "deexcitation",
                        DetailedBalance(forward=name),
                    )
                )
            reactions.append(
                Reaction(
                    f"A:{upper}-{lower}",
                    (up,),
                    (low,),
                    "spontaneous_emission",
                    Constant(value=einstein_a(upper, lower)),
                    EINSTEIN_A_PROVENANCE,
                )
            )
    for n, level in enumerate(levels, start=1):
        fit = ionization_fit(n)
        provenance = _impact_provenance(fit.source)
        reactions.append(
            Reaction(
                f"ion:{n}",
                (e, level),
                (e, e, ion),
                "ionization",
                CrossSectionRate(cross_section=fit.cross_section(max_energy)),
                provenance,
            )
        )
        if three_body_recombination:
            reactions.append(
                Reaction(
                    f"rec3:{n}",
                    (e, e, ion),
                    (e, level),
                    "three_body_recombination",
                    DetailedBalance(forward=f"ion:{n}"),
                )
            )
        if radiative_recombination_:
            reactions.append(
                Reaction(
                    f"rr:{n}",
                    (e, ion),
                    (level,),
                    "radiative_recombination",
                    Function(
                        function=_RadiativeRecombination(n),
                        label=f"radiative recombination to n={n}",
                    ),
                    RADIATIVE_RECOMBINATION_PROVENANCE,
                )
            )
    return ReactionNetwork(
        [*levels, ion],
        reactions,
        name="hydrogen/atomic/basic"
        if isotope == "H"
        else f"{isotope.lower()}/atomic/basic",
        assumptions=ASSUMPTIONS,
    )


def _split_reaction(
    reaction: Reaction, n2: State, sub: State, share: float
) -> Reaction:
    """A reaction between H(n=2) and a level ``n >= 3``, for ``sub`` in place of H(n=2)."""

    def swap(states: tuple[State, ...]) -> tuple[State, ...]:
        return tuple(sub if state == n2 else state for state in states)

    kind, _, levels = reaction.name.partition(":")
    names = [sub.label if n == "2" else n for n in levels.split("-")]
    rate = reaction.rate
    if isinstance(rate, DetailedBalance):
        rate = DetailedBalance(forward=f"exc:{names[1]}-{names[0]}")
    elif isinstance(rate, Constant):
        rate = Constant(value=share * rate.value)
    return replace(
        reaction,
        name=f"{kind}:{'-'.join(names)}",
        reactants=swap(reaction.reactants),
        products=swap(reaction.products),
        rate=rate,
    )


@method(
    equations={
        "excitation": r"e + \mathrm{H}(1s) \to e + \mathrm{H}(2s), \mathrm{H}(2p): \ \text{Janev-Reiter-Samm eq. (4), table 1}; \qquad \sigma_{2s\to m} = \sigma_{2p\to m} = \sigma_{2\to m}",
        "ionization": r"e + \mathrm{H}(2s), \mathrm{H}(2p) \to 2e + \mathrm{H}^+: \ \text{eq. (14), table 3}",
        "mixing": r"X + \mathrm{H}(2s) \rightleftharpoons X + \mathrm{H}(2p), \quad X = e, \mathrm{H}^+, \qquad k_{2p\to2s} = \tfrac13 k_{2s\to2p}",
        "two_photon": r"\mathrm{H}(2s) \to \mathrm{H}(1s) + 2h\nu: \ A_{2\gamma} = 8.2294\ \mathrm{s^{-1}}",
        "emission": r"A_{2p,1} = \tfrac43 A_{21}, \qquad A_{m,2s} = b_{2s}(m)\,A_{m2}, \quad A_{m,2p} = \big(1 - b_{2s}(m)\big)A_{m2}",
    },
    assumptions=(
        r"everything between the levels $n \ne 2$ as in `hydrogen/atomic/basic`; the $l$ sub-states of $n \ge 3$ statistically populated",
        r"2s and 2p share the $n = 2$ total for the excitation to $n \ge 3$",
        r"the proton mixing at the ion temperature, proportional to the H$^+$ density, on which the 2s population then depends",
        r"with $k_{\mathrm{mix}} \gg A_{2p,1}$ the populations of 2s and 2p go to 1 : 3",
    ),
    references=(
        "[Janev, Reiter and Samm, Jül-4105 (2003)](https://eirene.de/Documentation/report_4105.pdf), sect. 2.1",
        "[Badnell et al., H, He-like recombination spectra IV (2021)](https://arxiv.org/abs/2108.09166)",
        "[Jentschura, Phys. Rev. A 69, 052118 (2004)](https://arxiv.org/abs/physics/0410057), eqs. (1), (32a)",
    ),
    components=(
        atomic_hydrogen_network,
        n2_subshells,
        share_to_2s,
        "plasmacoll.atomic_hydrogen.subshell_excitation_fit",
        "plasmacoll.atomic_hydrogen.subshell_ionization_fit",
        "plasmacoll.atomic_hydrogen.electron_mixing_fit",
        "plasmacoll.atomic_hydrogen.proton_mixing_cross_section",
    ),
)
def atomic_hydrogen_2s_2p_network(
    n_max: int = 20,
    isotope: str = "H",
    deexcitation: bool = True,
    three_body_recombination: bool = True,
    radiative_recombination_: bool = True,
    max_energy: float = 1.0e4,
    proton_mixing: bool = True,
) -> ReactionNetwork:
    """Return the network of ``hydrogen/atomic/2s-2p``.

    The network of `atomic_hydrogen_network` with H(n=2) split into the
    metastable H(2s) and H(2p). The mixing of the two goes both ways whatever
    ``deexcitation`` is.

    Args:
        n_max: The highest principal quantum number, at most `MAX_LEVEL`.
        isotope: ``"H"`` or ``"D"``; the proton mixing takes its reduced mass.
        deexcitation: Include electron-impact de-excitation.
        three_body_recombination: Include three-body recombination.
        radiative_recombination_: Include radiative recombination.
        max_energy: The last tabulated cross-section energy in eV, or a
            quantity such as ``"10 keV"``.
        proton_mixing: Include the mixing of 2s and 2p by H+. Without it the
            network is linear, as the batched backend needs.
    """
    max_energy = to_unit(max_energy, "eV", "max_energy")
    base = atomic_hydrogen_network(
        n_max,
        isotope,
        deexcitation,
        three_body_recombination,
        radiative_recombination_,
        max_energy,
    )
    e = ELECTRON_STATE
    ground, n2, ion = base.states[0], base.states[1], base.states[-1]
    s2, p2 = subshells = n2_subshells(isotope)
    reactions: list[Reaction] = []
    for reaction in base.reactions:
        states = (*reaction.reactants, *reaction.products)
        if n2 not in states:
            reactions.append(reaction)
        elif ground not in states and ion not in states:
            upper = max(s.quantum_numbers.get("n", 0) for s in states)
            share = share_to_2s(upper)
            reactions.append(_split_reaction(reaction, n2, s2, share))
            reactions.append(_split_reaction(reaction, n2, p2, 1.0 - share))

    def with_inverse(name: str, inverse: str, back: str, include: bool, *args) -> None:
        reactants, products, kind, rate, provenance = args
        reactions.append(Reaction(name, reactants, products, kind, rate, provenance))
        if include:
            balance = DetailedBalance(forward=name)
            reactions.append(Reaction(inverse, products, reactants, back, balance))

    for sub in subshells:
        fit = subshell_excitation_fit(sub.label)
        with_inverse(
            f"exc:1-{sub.label}", f"dex:{sub.label}-1", "deexcitation", deexcitation,
            (e, ground), (e, sub), "excitation",
            CrossSectionRate(cross_section=fit.cross_section(max_energy)),
            _impact_provenance(fit.source),
        )  # fmt: skip
        fit = subshell_ionization_fit(sub.label)
        with_inverse(
            f"ion:{sub.label}", f"rec3:{sub.label}", "three_body_recombination",
            three_body_recombination,
            (e, sub), (e, e, ion), "ionization",
            CrossSectionRate(cross_section=fit.cross_section(max_energy)),
            _impact_provenance(fit.source),
        )  # fmt: skip
        if radiative_recombination_:
            reactions.append(
                Reaction(
                    f"rr:{sub.label}",
                    (e, ion),
                    (sub,),
                    "radiative_recombination",
                    Function(
                        function=_SubshellRecombination(sub.label),
                        label=f"radiative recombination to {sub.label}",
                    ),
                    RADIATIVE_RECOMBINATION_PROVENANCE,
                )
            )
    reactions += [
        Reaction(
            "A:2p-1",
            (p2,),
            (ground,),
            "spontaneous_emission",
            Constant(value=n2.weight / p2.weight * einstein_a(2, 1)),
            EINSTEIN_A_PROVENANCE,
        ),
        Reaction(
            "2hv:2s-1",
            (s2,),
            (ground,),
            "two_photon_emission",
            Constant(value=TWO_PHOTON_RATE),
            TWO_PHOTON_PROVENANCE,
        ),
    ]
    fit = electron_mixing_fit()
    with_inverse(
        "mix:2s-2p:e", "mix:2p-2s:e", "l_mixing", True,
        (e, s2), (e, p2), "l_mixing",
        CrossSectionRate(cross_section=fit.cross_section(max_energy)),
        _impact_provenance(fit.source),
    )  # fmt: skip
    if proton_mixing:
        mass = ion.species.mass * s2.species.mass / (ion.species.mass + s2.species.mass)
        with_inverse(
            f"mix:2s-2p:{ion.name}", f"mix:2p-2s:{ion.name}", "l_mixing", True,
            (ion, s2), (ion, p2), "l_mixing",
            CrossSectionRate(
                depends_on="ion",
                cross_section=proton_mixing_cross_section(mass, max_energy),
                mass=mass,
            ),
            MIXING_PROVENANCE,
        )  # fmt: skip
    return ReactionNetwork(
        [ground, s2, p2, *base.states[2:]],
        reactions,
        name=f"{'hydrogen' if isotope == 'H' else isotope.lower()}/atomic/2s-2p",
        assumptions=ASSUMPTIONS_2S_2P,
    )
