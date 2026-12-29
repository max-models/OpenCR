# CODEMAP: OpenCR

OpenCR (`opencr`) builds zero-dimensional collisional-radiative (CR) models of low-temperature
plasmas: explicit states and reactions with provenance, steady and time-dependent population
equations, effective ionization and recombination rates, photon emissivity coefficients and
synthetic spectra. It builds on plasmacoll (cross sections, Maxwellian and EEDF rate
integrals, `plasma_params.units`), cunumpy (the `xp` array layer, pulled in through plasmacoll),
methodcard (equation cards on the code) and scope-profiler. carafe (`src/wellbalanced/cr.py`,
`cr` extra) and freeofcharge (`src/freeofcharge/stopping.py`, `cr` extra) use it; beamtracer
reaches it through carafe's `cr` extra.

## Layout

```
src/opencr/
  __init__.py          public API: Conditions, RadiationTrapping, Model, Result, scan, load_model
  model.py             Model: a network plus drivers, and every solve on it
  cli.py               the `opencr` command: list, manifest, effective
  tables.py            effective-rate tables (T_e x n_e, netCDF) for other codes
  constants.py         CODATA constants (scipy), I_H, photon_wavelength, air_wavelength
  _profiling.py        PROFILE_TAGS = ("opencr",), the opt-in scope-profiler tag
  core/                plain-Python description of a model, no arrays
    species.py         Species (formula, charge, mass, composition), State, ELECTRON(_STATE)
    reactions.py       Reaction, REACTION_KINDS, RADIATIVE_KINDS; charge/element checks
    rates.py           rate models: CrossSectionRate, Arrhenius, Tabulated, Constant, Function, DetailedBalance
    network.py         ReactionNetwork: checks, subset, merge, conservation matrix, manifest
    conditions.py      Conditions (T_e, n_e, EEDF, driver densities, totals, escape) and RadiationTrapping
  kinetics/            the numbers behind the equations
    rates.py           RateEvaluator: k_r of every reaction (Maxwellian closed form, EEDF, detailed balance)
    system.py          PopulationSystem: dn/dt = R(n), sparse analytic Jacobian, linear parts
    effective.py       quasi_static / QuasiStatic: elimination of excited states, effective rates
    eedf.py            EEDF, Maxwellian, Generalized (Druyvesteyn), TabulatedEEDF
    radiation.py       optical depth and escape factors (Mewe, Holstein slab/cylinder)
  solvers/
    steady.py          solve_steady: sparse LU, totals constraints, quasi-neutral root, pseudo-transient
    transient.py       solve_transient: scipy solve_ivp (BDF, Radau, LSODA) with the sparse Jacobian
    diagnostics.py     SolverReport, ConvergenceError, UnderdeterminedError, relative_residual
  analysis/
    results.py         Result of a steady solve: fluxes, dominant processes, emission, xarray, NetCDF
    transient.py       TransientResult: history, .at(i) -> Result, to_dataset
    emission.py        line_table, spectrum, doppler_fwhm, hydrogen_line_name
    quantities.py      named scalars ("population:...", "effective_rate:A>B", "ratio:...")
    scan.py            scan: outer product over condition fields, per-point reference solves
  models/              the predefined models, registered by name
    __init__.py        register_model, available_models, load_model and the registry
    hydrogen_atomic.py hydrogen/atomic/basic: H(n=1..n_max), H+ (n_max <= MAX_LEVEL = 60);
                       hydrogen/atomic/2s-2p: the same with H(2s) and H(2p)
    hydrogen_molecular.py hydrogen/molecular/basic and .../ions: H2(X,v), B, C, EF, a, d, H, H+, H2+ (+ H-, H3+)
    argon.py           argon/metastable: Ar, Ar(m), Ar(r), Ar+, optional sputtered Cu or Ti
  data/                data with provenance (public names imported lazily in __init__)
    provenance.py      Reference, Validity, Provenance
    checks.py          DataError, check_cross_section, check_rate_table, check_levels, check_network_data
    native.py          the versioned JSON network format: save_network, load_network
    importers.py       lxcat_reactions, read_rate_table, read_adf11 / Adf11 (ADAS)
    hydrogen.py        atomic H levels, Einstein A (Johnson), radiative recombination, 2s and 2p
    molecular_hydrogen.py H2 vibrational energies, electronic and ion states
  backends/
    __init__.py        device(): "gpu" on CuPy else "cpu"
    batched.py         BatchedQuasiStatic, BatchedReduction, batched_scan: dense batched reduction on xp
    jax_backend.py     JaxModel: jitted rates, AD Jacobian, vmapped reduction; rate_sensitivities, x64 (jax extra)
  inference/
    sensitivity.py     sensitivities (d ln q / d ln k, by differences or JAX), propagate, data_uncertainties, Propagation
    inverse.py         Observation, forward_model, posterior_grid, fit / Fit
  ml/
    dataset.py         generate_dataset (Latin hypercube, seeded split), manifest_digest
    surrogate.py       Surrogate (scikit-learn GP), Prediction with out-of-domain flag
    neural.py          NeuralNetwork: tanh network trained with JAX (jax extra), an estimator for Surrogate
  tests/               unit/, integration/, backends/, reference/
benchmarks/benchmark.py  timing table of reference, batched and JAX paths (scope-profiler regions)
examples/              full example scripts, published with their figures
tutorials/             numbered notebooks 01-11, executed into docs pages
docs/                  Astro/Starlight site: guides, numerics (method cards), live demo
scripts/check_pypi_dependencies.py  CI check that main depends on PyPI packages only
```

## Main objects

| Object | File | What it does | Key members |
|---|---|---|---|
| `Species`, `State` | `core/species.py` | particle kind and one resolved state; state name `H(n=2)` or the bare species | `name`, `charge`, `energy`, `weight`, `species_from_formula` |
| `Reaction` | `core/reactions.py` | reactants, products, kind, rate model, provenance, escape factor; checks charge and element balance | `net`, `equation`, `energy_change`, `photon_energy`, `inverse_of` |
| `RateModel` subclasses | `core/rates.py` | how `k` is given (data only, no evaluation) | `CrossSectionRate`, `Arrhenius`, `Tabulated`, `Constant`, `Function.tabulate`, `DetailedBalance(forward=...)`, `to_dict` |
| `ReactionNetwork` | `core/network.py` | the states and reactions; checked on construction (`NetworkError`) | `problems`, `state_index`, `reactions_of`, `conservation`, `subset`, `merge`, `manifest` |
| `Conditions` | `core/conditions.py` | frozen inputs of a solve; unit-converted on construction | `densities` (prescribed states), `totals`, `escape`, `trapping`, `heavy_temperature`, `replace`, `from_eedf` |
| `Model` | `model.py` | network + drivers + a `RateEvaluator` | `rate_coefficients`, `system`, `scaled_rates`, `solve_steady_state`, `solve_transient`, `effective_rates`, `manifest` |
| `RateEvaluator` | `kinetics/rates.py` | prepares each reaction once, returns `k_r` | `coefficients`, `coefficients_batched`, `coefficients_scan`, `evaluate`, `escape_factors` |
| `MaxwellianIntegral` | `kinetics/rates.py` | exact Maxwellian average of a piecewise-linear cross section | `from_rate`, `log_scaled` |
| `PopulationSystem` | `kinetics/system.py` | compiled equations for one set of rates and conditions | `rhs`, `jacobian`, `reaction_rates`, `is_linear`, `linear_parts`, `conservation`, `electron_density` |
| `QuasiStatic` | `kinetics/effective.py` | `C = -M_QQ^-1 M_QP`, `M_eff = M_PP + M_PQ C` | `effective_rate`, `population_coefficient`, `populations` |
| `solve_steady` | `solvers/steady.py` | steady state of a `PopulationSystem` | returns `(n, SolverReport)` |
| `solve_transient` | `solvers/transient.py` | stiff time integration | returns `(densities, TransientReport)` |
| `Result` | `analysis/results.py` | a steady state | `populations`, `fluxes`, `reduction`, `dominant_processes`, `emission`, `photon_emissivity_coefficients`, `emission_spectrum`, `to_dataset`, `export` |
| `TransientResult` | `analysis/transient.py` | populations against time | `populations`, `at`, `conditions_at`, `to_dataset` |
| `EffectiveRateTable` | `tables.py` | log-bilinear table in `T_e`, `n_e` | `function`, `to_netcdf`, `from_netcdf`; built by `effective_rate_table` |
| `BatchedQuasiStatic` | `backends/batched.py` | many `(T_e, n_e)` reductions as one dense batched solve | `matrices`, `run`, `assemble`, `partition` |
| `JaxModel` | `backends/jax_backend.py` | the same on JAX, differentiable | `rates`, `rhs`, `jacobian`, `reduction`, `effective_rate` |

## How it fits together

1. **Build.** `opencr.load_model(name, **options)` (`models/__init__.py`) calls a registered
   builder, e.g. `atomic_hydrogen_network(n_max=20)` in `models/hydrogen_atomic.py`, which
   makes `State`s (`data/hydrogen.py: hydrogen_levels`) and `Reaction`s whose rate models
   wrap plasmacoll cross sections (`plasmacoll.atomic_hydrogen`, `plasmacoll.janev`). The
   `ReactionNetwork` checks itself; `Model.__init__` checks the drivers and creates a
   `RateEvaluator`, which prepares every reaction once (cross sections into
   `MaxwellianIntegral`s, `DetailedBalance` into a weight ratio and energy gap of its forward
   reaction). A custom model is `Model(ReactionNetwork(states, reactions), drivers=...)`, or a
   network read with `data.native.load_network` / `data.importers.lxcat_reactions`.
2. **Rates.** `Model.solve_steady_state(conditions)` -> `Model.scaled_rates` ->
   `RateEvaluator.coefficients(conditions)`: `k_r` in SI, times escape factors on
   spontaneous emission. Maxwellian cross-section rates are closed-form per table segment, in
   log form with the threshold taken out; a non-Maxwellian `conditions.eedf` makes the
   electron cross sections go through `plasmacoll.eedf_rate_coefficient` on the host.
   `factors` (by reaction name) multiply rates; an inverse follows its forward reaction.
3. **Equations.** `Model.system` makes a `PopulationSystem`: the states with a density in
   `conditions.densities` are prescribed, all others evolve; `n_e` is given or quasi-neutral.
4. **Solve.** `solvers/steady.py: solve_steady` picks a path: linear (sparse LU + one
   refinement), conserved elements (rows replaced by `conditions.totals`, `constraint_rows`),
   quasi-neutral linear (Brent root in `ln n_e`), else pseudo-transient continuation. With
   `conditions.trapping`, `Model._solve_trapped` iterates solve -> `kinetics/radiation.py:
   escape_factors` -> solve, with damping, until the escape factors settle.
5. **Read.** The `Result` (`analysis/results.py`) gives fluxes, `reduction` (calls
   `kinetics/effective.py: quasi_static` on the same rates), lines (`analysis/emission.py`),
   and xarray/NetCDF output with the manifest. `Model.effective_rates` does the reduction
   without a solve. `analysis/quantities.py: quantity(result, name)` turns a result into named
   scalars; scans, tables, inference and ML all go through it.
6. **Time.** `Model.solve_transient(conditions or callable, initial, times)` ->
   `solvers/transient.py: solve_transient` (system rebuilt per time if conditions vary) ->
   `TransientResult`.
7. **Many points.** `opencr.scan` loops reference solves (one `Conditions.replace` per point).
   `backends/batched.py: batched_scan` does Maxwellian quasi-static reductions of a whole
   `(T_e, n_e)` grid at once: `RateEvaluator.coefficients_batched` (chunks of 32
   temperatures) and a dense `(B, n, n)` einsum assembly and batched solve on cunumpy's `xp`.
   `JaxModel` reuses the evaluator's prepared reactions with `jax.numpy` as `xp`.
8. **Downstream.** `tables.py: effective_rate_table` -> `EffectiveRateTable` (netCDF) is what
   carafe (`wellbalanced/cr.py`) consumes; `inference/` perturbs rates through
   `Model.scaled_rates` and calls `quantities`; `ml/` samples `scan`-like solves into
   datasets.

Kernels, MPI, GPU: there are no pyccel kernels, no `KernelPackage` and no MPI. The only
device path is cunumpy's `xp` in `kinetics/rates.py` and `backends/batched.py`
(`cunumpy.set_backend("cupy")` for the whole process; `xp.to_numpy` brings results back). The
reference path (`PopulationSystem`, solvers) is NumPy/SciPy sparse on the host. `Function`
rates and non-Maxwellian EEDFs always run on the host.

## Where to look for ...

- Add a predefined model -> a builder in `models/<name>.py`, `register_model` in
  `models/__init__.py`; tests in `tests/integration/test_<name>_model.py`.
- Add a reaction kind -> `REACTION_KINDS` in `core/reactions.py` (energy-sign checks in
  `ReactionNetwork._kind_problems`, `core/network.py`).
- Add a rate model -> subclass `RateModel` in `core/rates.py`, its evaluation in
  `RateEvaluator._prepare` (`kinetics/rates.py`), its file form in `to_dict` and
  `data/native.py: rate_from_dict`.
- Detailed balance (Boltzmann, Saha, Klein-Rosseland) -> `RateEvaluator._prepare_inverse`,
  `inverse_cross_section`, `RateEvaluator.evaluate` (`kinetics/rates.py`).
- Change the steady solver or its fallbacks -> `solvers/steady.py` (`_linear`,
  `_quasi_neutral`, `_nonlinear`, `_clip`, `constraint_rows`).
- Transient integration, tolerances, report -> `solvers/transient.py`,
  `Model.solve_transient`.
- Effective rates / population coefficients -> `kinetics/effective.py` (`_rate_matrix`,
  `quasi_static`); batched: `backends/batched.py`; JAX: `JaxModel.reduction`.
- Radiation trapping -> `kinetics/radiation.py`, `Model._solve_trapped`, `RadiationTrapping`.
- Non-Maxwellian electrons -> `kinetics/eedf.py`, `Conditions.from_eedf`.
- Lines, PECs, spectra, H line names -> `analysis/emission.py`,
  `Result.photon_emissivity_coefficients`.
- A new named output quantity -> `analysis/quantities.py: quantity`, `check_quantity`.
- New scan axis -> `analysis/scan.py` (`_apply`, `_field_unit`).
- Tables for carafe and others -> `tables.py`.
- Sensitivities and uncertainty -> `inference/sensitivity.py`; fits of line ratios ->
  `inference/inverse.py`.
- Surrogates -> `ml/dataset.py`, `ml/surrogate.py`.
- Import data (LXCat, rate tables, ADAS adf11) -> `data/importers.py`; checks ->
  `data/checks.py`; provenance fields -> `data/provenance.py`.
- Atomic H data (levels, A values, radiative recombination) -> `data/hydrogen.py`; H2 states
  and lifetimes -> `data/molecular_hydrogen.py`; argon set -> `models/argon.py` (`_ARGON_SET`).
- CLI -> `cli.py`; profiling regions -> `sp.profile(..., tags=PROFILE_TAGS)` in
  `kinetics/rates.py`, `solvers/*.py`, `backends/batched.py`, `cli.py`.

## Tests, examples and docs

- Tests live inside the package, `src/opencr/tests/` (pytest, `testpaths = src`):
  `unit/` (core, conditions, units, rates, system, steady, transient, radiation, data, CLI,
  profiling, method cards, PyPI check), `integration/` (each model, analysis, tables,
  inference, ML), `backends/` (batched vs. per-point reference, JAX vs. analytic Jacobian),
  `reference/test_verification.py` (the acceptance criteria of the Verification guide; the
  ADAS part needs `OPENCR_ADAS_DIR`). `make test` runs them with coverage.
- `unit/test_method_cards.py` runs `methodcard.testing.method_suite("opencr")`: every
  `@method` card (SymPy rules, convergence problems, docs cards) is checked.
- `examples/effective_coefficients.py`: S_CR and alpha_CR against T_e; turned into a docs
  page by `docs/tools/examples.py` (`make docs-examples`).
- `tutorials/01_atomic_hydrogen.ipynb` ... `11_surrogates.ipynb` and `index.ipynb`, executed
  by `make docs-notebooks` (starlight-notebooks).
- `docs/src/content/docs/`: `getting-started/` (installation, quickstart, live demo),
  `guides/` (model, verification, data, solvers, backends, benchmarks, inference, argon and
  metals, atomic and molecular hydrogen), `numerics/index.mdx` (method cards),
  `development/`. The live demos run `docs/src/components/opencr_demo.py` and
  `line_ratios_demo.py` in Pyodide;
  `docs/hero.py` draws `docs/src/assets/hero.svg` (`make docs-hero`).
- CI (`.github/workflows/`): `test_pytest.yml`, `static_analysis.yml`, `docs.yml`,
  `pyodide.yml` (imports every module in Pyodide, skipping the JAX backend), `release.yml`,
  `check_pypi_dependencies.yml`.

## Conventions and gotchas

- Units: SI everywhere, temperatures as `kT` in eV, energies in eV, densities in m^-3. Every
  `Conditions`/`State`/rate-model field with a unit also takes an astropy quantity or a string
  (`"300 K"`), converted once in `__post_init__` via `plasma_params.units.convert_units`.
- `k` units follow the reaction order: s^-1, m^3/s, m^6/s. Rate models do not know their
  order; the electron counts as a reactant (`ELECTRON_STATE`), so electron impact is order 2.
- Energies of all states of an element share one scale: zero at the neutral ground state, ions
  at the ionization energy; H2(X, v=0) sits at minus D_0 = 4.478 eV. Detailed balance and
  photon energies come from these.
- Prescribed vs. evolving: a state is prescribed exactly when it has a density in
  `conditions.densities`. Quasi-static mode requires the model's drivers there; `"full"` mode
  needs `conditions.totals` for every conserved element (else `UnderdeterminedError`).
- Reaction names are the keys for `factors`, `escape`, emission lines and quantities:
  atomic H uses `exc:{l}-{u}`, `dex:{u}-{l}`, `A:{u}-{l}`, `ion:{n}`, `rec3:{n}`, `rr:{n}`
  (so H-alpha is `A:3-2`); H2 uses `eV:`, `exc:`, `diss:`, `ion:`, `dion:`, `A:`, `da:`.
- `effective_rates` and the batched/JAX reductions need a linear network (one evolving
  reactant per reaction, given `n_e`); argon with `pooling=True` and `hydrogen/molecular/ions`
  are nonlinear (steady solve only).
- Rates below `exp(_LOG_TINY)` are set to zero and `log k` is clipped at 700
  (`kinetics/rates.py`).
- `kinetics/rates.py`, `backends/*` and `data/checks.py` import cunumpy at module level,
  but cunumpy is only a direct dependency in the `cunumpy` extra; it is installed through
  plasmacoll.
- Profiling regions record nothing unless the `opencr` tag is enabled
  (`scope_profiler.setup(enable_tags=["opencr"])`); the tag is registered on import and via
  the `scope_profiler.opt_in_tags` entry point.
- `Conditions` is frozen and its mappings are read-only; use `Conditions.replace`.
- `JaxModel` refuses non-Maxwellian EEDFs and tabulates `Function` rates on their
  `file_temperatures`, so it differs slightly from the reference for those rates.
- `README.md` is generated from `README.qmd` (`make readme`); edit the `.qmd`.
- In `atomic_hydrogen_network` the switch for radiative recombination is spelled
  `radiative_recombination_` (trailing underscore, to avoid the imported function's name).
