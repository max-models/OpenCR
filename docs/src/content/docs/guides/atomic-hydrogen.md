---
title: Atomic hydrogen
description: The hydrogen/atomic/basic model — states, processes, data, options and limits.
---

`opencr.load_model("hydrogen/atomic/basic", n_max=20, isotope="H")` builds atomic hydrogen
resolved in the principal quantum number $n$.

## States

H($n$) for $n = 1 \ldots n_\mathrm{max}$ with energies $E_n = I_H (1 - 1/n^2)$,
$I_H = 13.598$ eV, and weights $g_n = 2n^2$; the proton H⁺ at $I_H$ with $g = 1$. The drivers
of the quasi-static solve are H($n$=1) and H⁺. `isotope="D"` names the species D and D⁺ with
the same data (the reduced-mass shift of 0.03% is neglected).

## Processes

| Reaction names | Process | Data |
| --- | --- | --- |
| `exc:n-m` | e + H($n$) → e + H($m$) | Janev, Reiter and Samm (2003) eqs. (4)–(5) for 1→2…5 and 2→3; Johnson (1972) otherwise |
| `dex:m-n` | e + H($m$) → e + H($n$) | detailed balance (Klein–Rosseland) |
| `ion:n` | e + H($n$) → 2e + H⁺ | Janev et al. eq. (14) for $n \le 3$, Johnson eq. (15) above |
| `rec3:n` | 2e + H⁺ → e + H($n$) | detailed balance (Saha) |
| `rr:n` | e + H⁺ → H($n$) + hν | Janev et al. eqs. (21) and (22) |
| `A:m-n` | H($m$) → H($n$) + hν | Johnson's oscillator strengths, within 1% of the exact values |

The fits are implemented in plasmacoll (`plasmacoll.atomic_hydrogen`), which the Monte Carlo
collisions use too. `deexcitation=False`, `three_body_recombination=False` and
`radiative_recombination_=False` switch the processes off, for example to model an ionizing
plasma.

## Limits

- $n_\mathrm{max} \le 60$. Johnson's excitation formula turns negative for $n \to n+1$ above
  $n = 24$, so the excitations involving a level above 24 use the Maxwellian rate coefficients of
  Vriens and Smeets (1980) (`plasmacoll.atomic_hydrogen.vriens_smeets_excitation_rate`), within a
  factor 2 of Johnson's below 24; with a non-Maxwellian EEDF they are evaluated at its effective
  temperature. Effective recombination at low density depends on $n_\mathrm{max}$ (the levels
  above it are missing, not extrapolated).
- The $l$ sub-states are assumed statistically populated. This needs fast $l$-mixing, which
  at low density fails for $n = 2$: the metastable 2s is then underestimated. The model below
  resolves it.
- Heavy-particle collisions with excited atoms (proton impact, which matters for high $n$ at
  high density) are not included. Molecular hydrogen is in [Molecular hydrogen](/OpenCR/guides/molecular-hydrogen/).
- The cross sections are uncertain by 10–20% from the ground state and 20–50% near threshold
  between excited states (the report's estimates); the effective coefficients inherit that.

## The metastable 2s

`opencr.load_model("hydrogen/atomic/2s-2p", n_max=20)` is the same model with $n = 2$ split into
H(2s) and H(2p). 2p decays in 1.6 ns, 2s only by two photons in 0.12 s, so 2s lives until a
collision moves it to 2p.

```python
import opencr

model = opencr.load_model("hydrogen/atomic/2s-2p")
conditions = opencr.Conditions(
    3.0, 1e18, densities={"H(n=1)": 1e18, "H+": 1e18}, ion_temperature=0.5
)
result = model.solve_steady_state(conditions)
print(result.population("H(2s)") / result.population("H(2p)"))  # 0.68, statistical 1/3
```

| Reaction names | Process | Data |
| --- | --- | --- |
| `exc:1-2s`, `exc:1-2p` | e + H(1s) → e + H(2s), H(2p) | Janev et al. eq. (4), table 1 |
| `exc:2s-m`, `exc:2p-m` | e + H(2s), H(2p) → e + H($m$) | the $n = 2$ total for both (an assumption) |
| `ion:2s`, `ion:2p` | e + H(2s), H(2p) → 2e + H⁺ | Janev et al. eq. (14), table 3 |
| `mix:2s-2p:e` | e + H(2s) → e + H(2p) | Janev et al. eq. (8), its misprinted exponent corrected |
| `mix:2s-2p:H+` | H⁺ + H(2s) → H⁺ + H(2p) | [Badnell et al. (2021)](https://arxiv.org/abs/2108.09166) |
| `2hv:2s-1` | H(2s) → H(1s) + 2hν | 8.229 s⁻¹, [Jentschura (2004)](https://arxiv.org/abs/physics/0410057) |
| `A:m-2s`, `A:m-2p` | H($m$) → H(2s), H(2p) + hν | the bundled rate, shared by the exact dipole integrals |

The mixing against the electron density, for H⁺ at the same density, T_e = 3 eV and
T_i = 0.5 eV (statistical populations give 1, `basic` is `hydrogen/atomic/basic`):

| $n_e$ [m⁻³] | 3 $n_{2s}/n_{2p}$ | Lyman-α against `basic` |
| --- | --- | --- |
| 1e8 | 9e7 | 0.73 |
| 1e10 | 5e7 | 0.83 |
| 1e16 | 105 | 1.00 |
| 1e18 | 2.0 | 1.00 |
| 1e20 | 1.01 | 1.00 |

- Protons of 0.5 eV mix 9 to 23 times faster than electrons of 1 to 10 eV, so the 2s population
  depends on the H⁺ density: give the real one. A placeholder of 1 m⁻³ makes 2s up to 15 times too
  large; the effective ionization and recombination change by at most 0.5%.
- Set `ion_temperature`. Without it the protons have the gas temperature, 300 K by default, where
  the mixing rate is well below the quantum-mechanical one.
- 2s is not quenched by walls, by H and H₂ or by electric fields. In a real discharge of low
  electron density these can be faster than the two photons and the mixing, so the 2s population
  is an upper limit there.
- The two photons share 10.2 eV and make a continuum. They are not in the line table or the
  spectrum, and radiation trapping leaves them alone.
- `proton_mixing=False` keeps the electrons only. The network is then linear, as
  [the batched backend](/OpenCR/guides/benchmarks/) needs; with protons it refuses the model.
- The proton mixing is 5–8% below quantum-mechanical rates from 5000 to 20000 K, and 45% at
  100 K. It has no Debye cut-off: up to 2% too fast at 1e19 m⁻³ and 16% at 1e20 m⁻³.

`model.manifest()` lists every state, reaction, source and assumption.
