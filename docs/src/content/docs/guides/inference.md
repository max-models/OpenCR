---
title: Sensitivities and inference
description: Sensitivities to the rate data, uncertainty propagation, inverse modelling, surrogates and effective-rate tables.
---

These tools work on named scalar quantities of a steady state
(`opencr.analysis.quantities`):

| Name | Quantity |
| --- | --- |
| `population:<state>` | a density (m⁻³) |
| `effective_rate:<source>><target>` | an effective rate coefficient (m³/s), quasi-static |
| `emissivity:<reaction>` | a line's photon emissivity (photons m⁻³ s⁻¹) |
| `electron_cooling:<driver>` | electron energy loss per electron and per driver particle (eV m³/s) |
| `ratio:<quantity>/<quantity>` | a ratio, e.g. `ratio:emissivity:A:3-2/emissivity:A:4-2` (Balmer α/β) |

## Sensitivities and uncertainties

`opencr.inference.sensitivities(model, conditions, outputs)` gives $\partial \ln q / \partial
\ln k_r$ by central differences; a detailed-balance inverse moves with its forward reaction
(`Model.solve_steady_state(..., factors={name: f})` scales rates the same way).
`propagate(..., method="linear" | "monte-carlo")` turns relative uncertainties of the data
(by default the `uncertainty` of each reaction's provenance) into the uncertainty of the
quantities: $\sigma^2(\ln q) = \sum_r S_{qr}^2 \sigma_r^2$ for independent data, or by sampling
log-normal factors; `Propagation.dominant` lists the reactions that matter most. This is the
uncertainty of the data, kept apart from the error of a surrogate.

With `derivative="automatic"` (the `jax` extra) both take the derivatives from JAX instead of
central differences: one steady solve, then the implicit function theorem at its solution. With
$F(\mathbf n, \boldsymbol\theta) = 0$ the steady state and $\theta_r = \ln k_r$, one adjoint solve
$(\partial F/\partial \mathbf n)^T \boldsymbol\lambda = -\partial q/\partial \mathbf n$ per quantity
gives $dq/d\theta_r = \partial q/\partial\theta_r + \boldsymbol\lambda^T \partial F/\partial\theta_r$
for every rate at once, with no step to choose. It works for linear, closed, quasi-neutral and
nonlinear steady states and for any EEDF. In the tests every population's sensitivities agree with
central differences of step $10^{-3}$ within $2\times10^{-7}$, the error of those differences. It
holds the escape factors fixed, so `Conditions.trapping` is refused. A quantity that is not positive
(the electron cooling of a recombining plasma can be negative) gets NaN from both. The first call takes a few
seconds while JAX compiles: for one small model the differences are as fast.

## Inverse modelling

Measured quantities `Observation(name, value, uncertainty)` and parameters of the conditions
with log-uniform priors give the posterior
$p(\theta \mid y) \propto \exp(-\chi^2/2)$, $\chi^2 = \sum_i (\ln m_i(\theta) - \ln y_i)^2 /
s_i^2$. `posterior_grid` evaluates it on a grid (one to three parameters), `fit` finds the
maximum by least squares with a curvature estimate of the spread. The forward model is the CR
model (`forward_model(model, conditions, parameters, outputs)`) or a trained surrogate's
`forward`.

## Surrogates

`opencr.ml.generate_dataset` solves a model at a seeded Latin hypercube of log-uniform
conditions, with the provenance (the SHA-256 of the model's manifest, the OpenCR version, the
seed, the solver's time per sample) and a reproducible train/validation/test split.
`Surrogate().fit(dataset)` is a scikit-learn Gaussian process in log space (the `ml` extra);
`evaluate` reports held-out errors and the speed-up, `predict` flags inputs outside the training
ranges. The solver stays the reference.

`Surrogate(NeuralNetwork())` puts a small neural network in place of the Gaussian process: two
`tanh` layers of 32, trained on all samples at once with the gradient from JAX (the `jax` extra).
Both see the same training samples and are measured on the same held-out ones. On the dataset of
the [tutorial](/OpenCR/tutorials/11-surrogates/) (atomic hydrogen, $n_\mathrm{max} = 10$,
1–50 eV, $10^{17}$–$10^{20}$ m⁻³, 140 training and 30 test samples) either trains in about a
second, with these relative errors:

| Output | Gaussian process: median, 95%, largest | Neural network: median, 95%, largest |
| --- | --- | --- |
| ionization coefficient | 0.09%, 1.8%, 2.7% | 0.14%, 0.33%, 1.6% |
| recombination coefficient | 0.03%, 0.27%, 1.1% | 0.05%, 0.29%, 0.41% |
| electron cooling | 0.08%, 1.5%, 2.0% | 0.07%, 0.53%, 1.1% |

Neither is better throughout: the network has the smaller largest errors here, the Gaussian
process the smaller median for the two coefficients. These are one dataset and one seed, with the
network's first settings and no tuning.

## Effective-rate tables

`opencr.tables.effective_rate_table(model, conditions, outputs, temperatures, densities)`
tabulates quantities on a $T_e \times n_e$ grid; an `EffectiveRateTable` interpolates in
$\ln q$ against $\ln T_e$, $\ln n_e$ and writes netCDF. carafe (`carafe.cr`: the
hydrogen driver and the deuterium neutralizer), beamtracer (through carafe) and
freeofcharge (`ElectronCRStopping`) take their rates from these tables.
