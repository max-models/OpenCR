# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The model `hydrogen/atomic/2s-2p`: atomic hydrogen with $n = 2$ split into the metastable H(2s)
  and H(2p), with the two-photon decay of 2s and the mixing of the two by electrons and protons.
  New reaction kinds `two_photon_emission` and `l_mixing`.
- A second live demo in the docs: Balmer line ratios of atomic hydrogen against the electron
  temperature and density.
- `sensitivities(..., derivative="automatic")`, also through `propagate`: the sensitivities of the
  populations and of every other quantity to the rate coefficients by automatic differentiation
  with JAX (`opencr.backends.jax_backend.rate_sensitivities`), for linear, closed, quasi-neutral
  and nonlinear steady states.
- `opencr.ml.NeuralNetwork`: a small neural network trained with JAX (the `jax` extra), to use in a
  `Surrogate` instead of the Gaussian process, on the same dataset and held-out errors.

### Changed

- CI: a pull request into `devel` runs the tests not marked `slow` on Python 3.13, and only the notebooks it changes. All of
  them run every night on `devel` and on pull requests into `main`. A failure of the nightly run opens an issue.
- The JAX backend no longer switches the whole process to 64-bit floats when it is imported: only
  its own functions run in them. `jax.grad` and the like of a `JaxModel` method go inside the new
  `opencr.backends.jax_backend.x64()`.
- The units helpers now come from the plasma-params package (`plasma_params.units`).

### Fixed

- `RateEvaluator.coefficients_batched`, `coefficients_scan` and the JAX backend evaluated the cross
  sections that depend on the ion or gas temperature at the electron temperature. In
  `hydrogen/molecular/ions` this changed mutual neutralization and the detachment of H⁻ by H.
- The documentation said that `hydrogen/atomic/basic` overestimates 2s at low density; it
  underestimates it.

## [0.1.0] - 2026-11-22

First release.

### Added

- A live demo page in the docs: opencr runs in the browser with Pyodide. A model choice (atomic
  and molecular hydrogen, argon) and sliders for the electron temperature, the electron and
  neutral densities and the highest level re-solve the steady state, with the populations, the
  synthetic spectrum (a temperature scan for argon), effective rates and photon emissivity
  coefficients as outputs. It uses starlight-theme's `PyodideDemo`, and the docs workflow builds
  the wheels it installs (`pyodide: true`).
- A Pyodide check in CI (`.github/workflows/pyodide.yml`, starlight-theme's reusable workflow):
  the wheel installed in Pyodide, every module imported and the live demo run.
- Method cards (methodcard) on the equations of the model: the population equations and their
  Jacobian, the rate models, the exact Maxwellian average, detailed balance (Boltzmann, Saha,
  Klein-Rosseland), the EEDFs, the quasi-static reduction and the effective rates, the steady
  and transient solves, radiation trapping (optical depth, escape factors, the self-consistent
  iteration), the emission and PECs, the electron cooling, the atomic hydrogen model and its
  data, the sensitivities, the effective-rate tables and the batched and JAX reductions, with
  their assumptions and references. `test_method_cards.py` checks them: SymPy rules for 23
  closed forms, the observed order of `Tabulated`, `MaxwellianIntegral`, `sensitivities` and
  `EffectiveRateTable`, and the cards of the docs against those of the code. Adds the
  `methodcard` dependency.
- A Numerics section in the docs (header and sidebar): an overview of the model's equations
  (`docs/src/content/docs/numerics/index.mdx`, with the main cards) and one page per module in
  the order of the model (starlight-theme's `methodcard: { pages: true }`); a Numerics section
  on each method's API page.

- Molecular hydrogen: `hydrogen/molecular/basic` (H2(X, v=0..14), B, C, EF, a, d, H, H+, H2+;
  vibrational and electronic excitation, dissociation, ionization, radiative decays) and
  `hydrogen/molecular/ions` (dissociative attachment per level, H-, H3+ and their chemistry,
  optional wall losses).
- `argon/metastable`: Ar with lumped metastable and resonant 4s levels and Ar+ (the global-model
  set of Ashida, Lee and Lieberman), optionally a sputtered Cu or Ti with Lotz ionization and
  Penning ionization.
- Atomic hydrogen up to n = 60, with the Vriens-Smeets rates above n = 24.
- Named quantities of a steady state (`opencr.analysis.quantities`), with the electron cooling
  coefficient per driver.
- `opencr.inference`: sensitivities to the rate data, linear and Monte Carlo uncertainty
  propagation from the provenance, and inverse modelling (grid posterior and least-squares fit)
  from measured quantities such as line ratios.
- `opencr.ml`: datasets with provenance and reproducible splits, a scikit-learn Gaussian-process
  surrogate with held-out errors, speed-up and an out-of-domain flag.
- `opencr.tables`: effective-rate tables on a T_e x n_e grid with log interpolation and netCDF,
  for wellbalanced, beamtracer and freeofcharge.
- `Model.solve_steady_state(..., factors=...)` and `Model.scaled_rates`: rate coefficients scaled
  by reaction, detailed-balance inverses with their forward reaction.

- The OpenCR package layout: `core`, `data`, `kinetics`, `solvers`, `backends`, `analysis`,
  `models`, `ml` and `inference`, with the optional extras `cunumpy`, `jax` and `ml`; depends on
  plasmacoll, SciPy and xarray. The template's greeting, sine-wave example and example
  tutorial are gone.
- Core model objects (`opencr.core`): `Species`, `State`, rate models (`CrossSectionRate`,
  `Arrhenius`, `Tabulated`, `Constant`, `Function`, `DetailedBalance`), `Reaction` with charge
  and element checks, `ReactionNetwork` with validation, subsets, merging and a manifest, and
  `Conditions`.
- Data layer (`opencr.data`): `Provenance` on every reaction, importer checks, a versioned
  native JSON format (`save_network`, `load_network`), LXCat, rate-table and ADAS adf11
  importers, and atomic hydrogen data (levels, Einstein coefficients, radiative recombination).
- Rate coefficients (`opencr.kinetics.rates`): exact Maxwellian averages of piecewise-linear
  cross sections, any EEDF (`Maxwellian`, `Generalized`, `TabulatedEEDF`), detailed balance
  (Klein-Rosseland, Saha) and escape factors.
- Population equations with a sparse analytic Jacobian (`PopulationSystem`), the quasi-static
  reduction to population and effective rate coefficients (`quasi_static`), and the steady-state
  solver (sparse LU, conservation closure, quasi-neutral root, continuation and Newton) with a
  `SolverReport`.
- `Model`, `load_model` and the `hydrogen/atomic/basic` model (H(n=1..24) and H+, electron
  collisions from plasmacoll's `atomic_hydrogen` fits, recombination and emission).
- Analysis: fluxes, dominant processes, lines and photon emissivity coefficients, synthetic
  spectra, `scan`, xarray and NetCDF export; the `opencr` command (`list`, `manifest`,
  `effective`).
- Verification against Saha-Boltzmann, coronal and detailed-balance limits, and an opt-in
  comparison with ADAS; guides, four tutorials and a full example.
- Opt-in scope-profiler regions, as in plasmacoll, wellbalanced and patchwork: `_profiling.py`
  with the package's tag (`opencr`, renamed by `setup_project.sh`), registered on
  import, and an example region on `main`. Off unless the application enables the tag (e.g.
  `scope_profiler.setup(enable_tags=["opencr"])`). Adds the `scope-profiler>=0.7.5`
  dependency.
- `PyPI dependencies` workflow and `scripts/check_pypi_dependencies.py`: on every pull request to
  `main`, fail if a dependency is a direct reference (`name @ git+https://...`), is not on PyPI, or
  has a version range that no release satisfies, instead of failing the release after the merge.
- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.


### Changed

- The quasi-static reduction accepts reactions with a prescribed partner (e.g. Penning
  ionization of a prescribed metal, H2+ + H2(v)): they are linear in the quasi-static reactant.
- `__version__` is read from the installed package metadata (`importlib.metadata`), not hardcoded,
  so it can no longer disagree with `pyproject.toml` (a hardcoded one went stale in releases).
- The figures of the docs are interactive Plotly figures in the site's colours, drawn with
  plasma-plots, one figure per plot and with their formulas typeset as LaTeX; the full
  examples' figures are converted to web figures with posters (`docs/tools/examples.py`).
  The `docs` extra adds kaleido and plasma-plots' `web` extra.


### Fixed

- The docstrings render on the API pages: code spans instead of reST `:func:`, `:class:` and
  `:mod:` roles, and `$$` math for the formulas of the population equations, the reduction,
  the trapping, the batched reduction and the sensitivities.
- `setup_project.sh` also renames the docs smoke paths (`api/opencr/...` in `docs.yml`), so the
  docs build of a new project no longer looks for the template's API pages.
