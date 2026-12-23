"""The optional JAX backend: jitted rates, vmapped scans, automatic-differentiation Jacobians.

Nothing in the core imports JAX; this module does, and it is only usable
with the ``jax`` extra installed. It reuses the reference's prepared rate
evaluators with ``jax.numpy`` as the array namespace and the structure of a
`PopulationSystem`, so that

* `JaxModel.rates` evaluates every reaction's Maxwellian rate
  coefficient at one or many electron temperatures in one jitted call;
* `JaxModel.rhs` and `JaxModel.jacobian` give ``R(n)`` and
  ``dR/dn`` of the population equations by forward-mode automatic
  differentiation, for the general (nonlinear, quasi-neutral) equations;
* `JaxModel.reduction` is the quasi-static reduction of a batch of
  ``(T_e, n_e)`` with ``jax.vmap``, the counterpart of
  `opencr.backends.batched`;
* `JaxModel.effective_rate` is differentiable: ``jax.grad`` of it
  gives the sensitivity of an effective coefficient to ``T_e`` and ``n_e``;
* `rate_sensitivities` gives ``d ln q / d ln k_r`` of the quantities of a solved
  steady state (its populations, among others) to every rate coefficient, by
  the implicit function theorem.

Two things differ from the reference: a `Function`
rate (Python code) is tabulated on its ``file_temperatures`` and interpolated
in log-log (the same as when it is written to a file), and a non-Maxwellian
EEDF is refused. The first call of each jitted function compiles it; the
benchmarks separate that from the warm time. Computations are in float64, which
JAX has off by default: this module switches it on inside its own functions
(`x64`), so the rest of the process keeps JAX's default. They return NumPy
arrays, except to a JAX transformation.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any, ParamSpec, TypeVar

import cunumpy as xp
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from methodcard import method

from opencr.analysis.results import Result
from opencr.backends.batched import BatchedQuasiStatic, BatchedReduction
from opencr.core.conditions import Conditions
from opencr.core.rates import DetailedBalance, Function
from opencr.core.reactions import RADIATIVE_KINDS, Reaction
from opencr.core.species import ELECTRON
from opencr.kinetics.effective import SingularSystemError
from opencr.kinetics.rates import _Prepared
from opencr.kinetics.system import PopulationSystem
from opencr.model import Model
from opencr.solvers.steady import constraint_rows

__all__ = ["JaxModel", "rate_sensitivities", "x64"]

_P = ParamSpec("_P")
_R = TypeVar("_R")


def x64() -> Any:
    """Return a context manager that switches JAX to 64-bit floats inside it only.

    Every function of this module enters it by itself. Enter it around a
    transformation of one of them (``with x64(): jax.grad(jm.effective_rate, ...)``):
    outside, ``jax.grad`` makes its own arrays, in the precision of the caller.
    """
    # JAX before `jax.enable_x64` (what Python 3.10 gets) has it in jax.experimental
    module = jax if hasattr(jax, "enable_x64") else jax.experimental
    return module.enable_x64(True)  # pyright: ignore[reportAttributeAccessIssue]


def _in_x64(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run ``function`` inside `x64`; a transformation has to enter it by itself.

    A JAX array comes back as a NumPy one: in the caller's 32-bit floats arithmetic on
    a JAX array would lose digits, and the smallest rate coefficients altogether.
    """

    @functools.wraps(function)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        traced = any(isinstance(a, Tracer) for a in (*args, *kwargs.values()))
        if traced and jnp.result_type(float) != jnp.float64:
            raise TypeError(
                "transform the JAX backend (jax.grad, jax.jit, jax.vmap) in 64-bit "
                "floats: enter opencr.backends.jax_backend.x64() around it"
            )
        with x64():
            result = function(*args, **kwargs)
        if isinstance(result, jax.Array) and not isinstance(result, Tracer):
            return np.asarray(result)[()]  # pyright: ignore[reportReturnType]
        return result

    return wrapped


class JaxModel:
    """A model on JAX, at fixed heavy-particle temperatures and escape factors.

    Args:
        model: The model.
        conditions: The conditions whose heavy temperatures, escape factors
            and prescribed densities are baked in; ``T_e`` and ``n_e`` are
            the arguments of the methods. A non-Maxwellian EEDF is refused.
    """

    def _rates_impl(self, electron_temperature: Any) -> Any:
        te = jnp.atleast_1d(jnp.asarray(electron_temperature, dtype=float))
        return self._evaluator.evaluate(self._prepared, self.conditions, te, jnp)

    def _rhs_impl(
        self, n: Any, electron_temperature: Any, electron_density: Any
    ) -> Any:
        k = self._rates(electron_temperature)[0]
        padded = jnp.append(n, 1.0)
        product = jnp.prod(padded[self._slots], axis=1)
        ne = jnp.where(
            electron_density > 0.0,
            electron_density,
            self._prescribed_charge + self._charges @ n,
        )
        ne = jnp.maximum(ne, 0.0)
        w = k * self._prescribed * ne**self._order * product
        return self._stoichiometry @ w

    def _reduce_impl(self, electron_temperature: Any, electron_density: Any) -> Any:
        k = self._rates(electron_temperature)[0]
        weighted = k * electron_density**self._matrix_order
        matrix = jnp.einsum("ir,r,rj->ij", self._n_matrix, weighted, self._selector)
        p, q = self._partition
        m_qq = matrix[jnp.ix_(q, q)]
        coefficients = -jnp.linalg.solve(m_qq, matrix[jnp.ix_(q, p)])
        effective = matrix[jnp.ix_(p, p)] + matrix[jnp.ix_(p, q)] @ coefficients
        return k, coefficients, effective

    def _effective_impl(self, i: int, j: int, te: Any, ne: Any) -> Any:
        _, _, effective = self._reduce_impl(te, ne)
        return effective[i, j] / ne

    @_in_x64
    def __init__(self, model: Model, conditions: Conditions) -> None:
        """Prepare the rate evaluators and the structure arrays."""
        if conditions.eedf is not None and not conditions.eedf.is_maxwellian:
            raise ValueError("the JAX backend is Maxwellian; it refuses an EEDF")
        self.model = model
        self.conditions = conditions
        evaluator = model.evaluator
        index = {r.name: i for i, r in enumerate(model.network.reactions)}
        self._prepared: list[_Prepared] = []
        for reaction, prepared in zip(
            model.network.reactions, evaluator._prepared, strict=True
        ):
            if isinstance(reaction.rate, Function):
                tabulated = Reaction(
                    reaction.name,
                    reaction.reactants,
                    reaction.products,
                    reaction.kind,
                    reaction.rate.tabulate(),
                    reaction.provenance,
                    reaction.escape,
                )
                prepared = evaluator._prepare(tabulated, index)
            self._prepared.append(prepared)
        self._evaluator = evaluator
        self._rates: Callable[[Any], Any] = jax.jit(self._rates_impl)
        # the batched structure (linear networks only; else no reduction)
        self._batched: BatchedQuasiStatic | None
        try:
            self._batched = BatchedQuasiStatic(model)
        except ValueError:
            self._batched = None
        if self._batched is not None:
            drivers, excited, p, q = self._batched.partition(conditions)
            self._drivers, self._excited = drivers, excited
            self._partition = (jnp.asarray(p), jnp.asarray(q))
            self._n_matrix = jnp.asarray(xp.to_numpy(self._batched._stoichiometry))
            self._selector = jnp.asarray(xp.to_numpy(self._batched._selector))
            self._matrix_order = jnp.asarray(xp.to_numpy(self._batched._electron_order))
        # the population equations of the evolving states, as PopulationSystem
        evolving = [
            n for n in model.network.state_names if n not in conditions.densities
        ]
        system = PopulationSystem(
            model.network, np.ones(len(model.network.reactions)), conditions, evolving
        )
        self.system = system
        self._slots = jnp.asarray(
            np.where(system._slots < 0, system.size, system._slots)
        )
        self._prescribed = jnp.asarray(system._factor)  # the rates were ones
        self._order = jnp.asarray(system._electron_order)
        self._stoichiometry = jnp.asarray(system.stoichiometry.toarray())
        self._charges = jnp.asarray(system.charges)
        self._prescribed_charge = float(system._prescribed_charge)
        self._rhs = jax.jit(self._rhs_impl)
        self._jacobian = jax.jit(jax.jacfwd(self._rhs_impl))
        self._reduce = jax.jit(jax.vmap(self._reduce_impl))
        self._effective = jax.jit(self._effective_impl, static_argnums=(0, 1))

    @_in_x64
    def rates(self, electron_temperature: Any) -> Any:
        """Return ``k`` of shape ``(..., n_reactions)`` for Maxwellian electrons at ``T_e`` (eV)."""
        k = self._rates(electron_temperature)
        return k[0] if jnp.ndim(electron_temperature) == 0 else k

    @_in_x64
    def rhs(
        self, n: Any, electron_temperature: float, electron_density: float | None = None
    ) -> Any:
        """Return ``R(n) = dn/dt`` of the evolving states (m^-3 s^-1).

        ``electron_density=None`` means quasi-neutrality, as in the conditions.
        """
        ne = -1.0 if electron_density is None else float(electron_density)
        return self._rhs(jnp.asarray(n, dtype=float), float(electron_temperature), ne)

    @method(
        equations={
            "jacobian": r"J = \frac{\partial R}{\partial \mathbf n} \quad \text{by forward-mode automatic differentiation (}\texttt{jax.jacfwd}\text{) of } R(\mathbf n) = \sum_r \nu_{ir} w_r",
        },
        assumptions=(
            r"dense; the general equations (nonlinear, quasi-neutral) with Maxwellian rates",
            r"a `Function` rate is tabulated on its `file_temperatures` and interpolated in log-log",
        ),
        components=("opencr.kinetics.system.PopulationSystem.jacobian",),
    )
    @_in_x64
    def jacobian(
        self, n: Any, electron_temperature: float, electron_density: float | None = None
    ) -> Any:
        """Return ``dR/dn`` as a dense array by forward-mode automatic differentiation."""
        ne = -1.0 if electron_density is None else float(electron_density)
        return self._jacobian(
            jnp.asarray(n, dtype=float), float(electron_temperature), ne
        )

    def _reducible(self) -> BatchedQuasiStatic:
        if self._batched is None:
            raise ValueError(
                "the quasi-static reduction needs every reaction to have at most one "
                "heavy reactant"
            )
        if self._partition[1].size == 0:
            raise ValueError("every state is a driver: nothing to reduce")
        return self._batched

    @_in_x64
    def reduction(
        self, electron_temperatures: Any, electron_densities: Any
    ) -> BatchedReduction:
        """Return the quasi-static reduction of every ``(T_e, n_e)`` pair (vmapped).

        The drivers are the prescribed states of the conditions, else the
        model's. The result holds NumPy arrays.
        """
        te, ne = np.broadcast_arrays(
            np.asarray(electron_temperatures, dtype=float),
            np.asarray(electron_densities, dtype=float),
        )
        te, ne = np.ravel(te), np.ravel(ne)
        batched = self._reducible()
        k, coefficients, effective = self._reduce(jnp.asarray(te), jnp.asarray(ne))
        c = np.asarray(coefficients)
        if not np.all(np.isfinite(c)):
            raise SingularSystemError(
                "the quasi-static matrix is singular at some point: a state without "
                "losses or a group of states with no path to the drivers"
            )
        return batched.assemble(
            te,
            ne,
            self._drivers,
            self._excited,
            c,
            np.asarray(effective),
            np.asarray(k),
        )

    @method(
        equations={
            "gradient": r"\frac{\partial}{\partial T_e}\, \frac{M^{\mathrm{eff}}_{\mathrm{target},\mathrm{source}}(T_e, n_e)}{n_e} \quad \text{by } \texttt{jax.grad}",
        },
        assumptions=(
            r"the reduction of `quasi_static` written in `jax.numpy`, vmapped over $(T_e, n_e)$; float64",
        ),
        components=("opencr.kinetics.effective.QuasiStatic.effective_rate",),
    )
    @_in_x64
    def effective_rate(
        self, source: str, target: str, electron_temperature: Any, electron_density: Any
    ) -> Any:
        """Return ``M_eff[target, source] / n_e`` (m^3/s) as a differentiable JAX scalar.

        ``jax.grad(jax_model.effective_rate, argnums=2)(src, tgt, T_e, n_e)`` is
        the sensitivity to ``T_e``.
        """
        self._reducible()
        i, j = self._drivers.index(target), self._drivers.index(source)
        return self._effective(
            i,
            j,
            jnp.asarray(electron_temperature, dtype=float),
            jnp.asarray(electron_density, dtype=float),
        )


def _parameter_matrix(model: Model, reactions: Sequence[str]) -> np.ndarray:
    """``G``: ``ln k = ln k0 + G theta``, one column per perturbed reaction.

    As `Model.scaled_rates` for one factor: the reaction itself, and the
    detailed-balance inverses of it.
    """
    network = model.network.reactions
    matrix = np.zeros((len(network), len(reactions)))
    names = {reaction.name: i for i, reaction in enumerate(network)}
    unknown = set(reactions) - set(names)
    if unknown:
        raise KeyError(f"unknown reactions: {sorted(unknown)}")
    for j, name in enumerate(reactions):
        matrix[names[name], j] = 1.0
        for i, reaction in enumerate(network):
            if (
                isinstance(reaction.rate, DetailedBalance)
                and reaction.rate.forward == name
            ):
                matrix[i, j] = 1.0
    return matrix


class _Quantities:
    """The quantities of `opencr.analysis.quantities` as functions of ``(n, ln k)`` on JAX."""

    def __init__(self, result: Result) -> None:
        """Copy the structure of the result's equations."""
        network = result.model.network
        system = result.system
        self.names = {r.name: i for i, r in enumerate(network.reactions)}
        self.index = system.index
        self.prescribed = system.conditions.densities
        self.slots = np.where(system._slots < 0, system.size, system._slots)
        self.factor = jnp.asarray(system._factor)
        self.order = jnp.asarray(system._electron_order)
        self.charges = jnp.asarray(system.charges)
        self.prescribed_charge = system._prescribed_charge
        self.given_density = (
            None if system.conditions.quasi_neutral else result.electron_density
        )
        self.network = network
        self.rates = jnp.asarray(result.rates)

    def electron_density(self, n: Any) -> Any:
        if self.given_density is not None:
            return self.given_density
        return jnp.maximum(self.prescribed_charge + self.charges @ n, 0.0)

    def fluxes(self, n: Any, log_k: Any) -> Any:
        """``w_r``, with ``log_k`` the change of ``ln k_r``."""
        product = jnp.prod(jnp.append(n, 1.0)[self.slots], axis=1)
        ne = self.electron_density(n)
        return self.factor * jnp.exp(log_k) * ne**self.order * product

    @functools.cached_property
    def _reduction_structure(self) -> tuple[Any, ...]:
        """The terms of ``M`` (see `quasi_static`) and its driver and excited states."""
        states = {name: i for i, name in enumerate(self.network.state_names)}
        rows, columns, reactions, values = [], [], [], []
        for r, reaction in enumerate(self.network.reactions):
            heavy = [s.name for s in reaction.reactants if s.species != ELECTRON]
            quasi = [h for h in heavy if h not in self.prescribed]
            column = quasi[0] if quasi else heavy[0]
            partners = list(heavy)
            partners.remove(column)
            weight = float(np.prod([self.prescribed[h] for h in partners]))
            for name, change in reaction.net.items():
                if name in states:
                    rows.append(states[name])
                    columns.append(states[column])
                    reactions.append(r)
                    values.append(change * weight)
        p = np.array([states[n] for n in states if n in self.prescribed], dtype=int)
        q = np.array([states[n] for n in states if n not in self.prescribed], dtype=int)
        terms = np.array(rows), np.array(columns), np.array(reactions)
        return states, *terms, jnp.asarray(values), p, q

    def reduction(self, n: Any, log_k: Any) -> tuple[Any, Any]:
        """``(n_state, n_driver)``: the populations per driver particle, and ``M_eff``."""
        states, rows, columns, reactions, values, p, q = self._reduction_structure
        ne = self.electron_density(n)
        coefficient = self.rates * jnp.exp(log_k) * ne**self.order
        size = len(states)
        matrix = jnp.zeros((size, size))
        matrix = matrix.at[rows, columns].add(values * coefficient[reactions])
        share = jnp.zeros((size, p.size)).at[p, np.arange(p.size)].set(1.0)
        if q.size:
            c = -jnp.linalg.solve(matrix[np.ix_(q, q)], matrix[np.ix_(q, p)])
            share = share.at[q].set(c)
        return share, matrix[p] @ share

    def cooling(self, driver: str, n: Any, log_k: Any) -> Any:
        """As `opencr.analysis.quantities.electron_cooling`."""
        states, *_, p, _ = self._reduction_structure
        share, _ = self.reduction(n, log_k)
        column = share[:, list(p).index(states[driver])]
        reactions, reactant, electrons, energies = [], [], [], []
        for r, reaction in enumerate(self.network.reactions):
            number = reaction.reactant_counts.get(ELECTRON.name, 0)
            heavy = [s.name for s in reaction.reactants if s.species != ELECTRON]
            if number and reaction.kind not in RADIATIVE_KINDS and len(heavy) == 1:
                reactions.append(r)
                reactant.append(states[heavy[0]])
                electrons.append(number)
                energies.append(reaction.energy_change)
        if not reactions:
            return jnp.asarray(0.0)
        k = (self.rates * jnp.exp(log_k))[np.array(reactions)]
        density = self.electron_density(n) ** (np.array(electrons) - 1.0)
        return jnp.sum(k * density * column[np.array(reactant)] * np.array(energies))

    def value(self, name: str, n: Any, log_k: Any) -> Any:
        """The quantity ``name``."""
        kind, _, rest = name.partition(":")
        if kind == "ratio":
            top, _, bottom = rest.partition("/")
            return self.value(top, n, log_k) / self.value(bottom, n, log_k)
        if kind == "population":
            if rest in self.index:
                return n[self.index[rest]]
            return jnp.asarray(self.prescribed[rest])
        if kind == "emissivity":
            return self.fluxes(n, log_k)[self.names[rest]]
        if kind == "electron_cooling":
            return self.cooling(rest, n, log_k)
        source, _, target = rest.partition(">")
        states, *_, p, _ = self._reduction_structure
        _, effective = self.reduction(n, log_k)
        i, j = (list(p).index(states[name]) for name in (target, source))
        return effective[i, j] / self.electron_density(n)


@method(
    equations={
        "steady": r"F(\mathbf n, \boldsymbol\theta) = 0, \qquad k_r = k_r^0 \exp\Big(\sum_j G_{rj}\theta_j\Big), \qquad \text{the rows of a closed system replaced by its totals}",
        "adjoint": r"\Big(\frac{\partial F}{\partial \mathbf n}\Big)^{\!T} \boldsymbol\lambda = -\frac{\partial q}{\partial \mathbf n}",
        "sensitivity": r"S_{qj} = \frac{d \ln q}{d \ln k_j} = \frac{1}{q}\,\frac{\partial}{\partial \theta_j}\Big[q + \boldsymbol\lambda^T F\Big]_{\mathbf n, \boldsymbol\lambda}",
    },
    assumptions=(
        r"the implicit function theorem at the steady state of the reference solver: the solver is not differentiated, so the result is as good as its solution, without a step size",
        r"every partial derivative by `jax.grad` and `jax.jacfwd` in float64; one adjoint solve per quantity gives its sensitivity to every rate",
        r"$G_{rj} = 1$ for reaction $j$ and its detailed-balance inverses (`Model.scaled_rates`); $k^0$ are the reference's rate coefficients (any EEDF)",
        r"fixed escape factors: self-consistent trapping is refused",
    ),
    components=("opencr.solvers.steady.solve_steady",),
)
@_in_x64
def rate_sensitivities(
    result: Result, outputs: Sequence[str], reactions: Sequence[str]
) -> np.ndarray:
    """Return ``d ln q / d ln k_r`` at the steady state ``result``, by automatic differentiation.

    Args:
        result: A steady state of `opencr.model.Model.solve_steady_state`.
        outputs: Names of quantities (`opencr.analysis.quantities`).
        reactions: The names of the reactions.

    Returns:
        The sensitivities ``(output, reaction)``; NaN for a quantity that is not
        positive, which has no logarithm.

    Raises:
        ValueError: The conditions compute the escape factors self-consistently
            (`opencr.core.conditions.RadiationTrapping`): they change with the
            rates, which the equations here do not hold.
        KeyError: An unknown reaction.
    """
    if result.conditions.trapping is not None:
        raise ValueError(
            "automatic differentiation holds the escape factors fixed and refuses "
            "Conditions.trapping: use finite differences, or give the factors in "
            "Conditions.escape"
        )
    system = result.system
    parameters = jnp.asarray(_parameter_matrix(result.model, reactions))
    quantities = _Quantities(result)
    stoichiometry = jnp.asarray(system.stoichiometry.toarray())
    rows, constraints, totals, _ = constraint_rows(system, result.conditions.totals)

    def equations(n: Any, theta: Any) -> Any:
        balance = stoichiometry @ quantities.fluxes(n, parameters @ theta)
        if rows.size:
            balance = balance.at[rows].set(constraints @ n - totals)
        return balance

    n = jnp.asarray(result.evolving)
    theta = jnp.zeros(len(reactions))
    # in units of the densities, and with every equation in units of its largest term:
    # the populations span ten orders of magnitude
    unit = jnp.where(n > 0.0, n, 1.0)
    jacobian = np.asarray(jax.jacfwd(equations)(n, theta) * unit)
    size = np.abs(jacobian).max(axis=1, initial=0.0)
    size[size == 0.0] = 1.0
    adjoint = (jacobian / size[:, None]).T
    values = np.zeros((len(outputs), len(reactions)))
    for i, name in enumerate(outputs):

        def quantity(n: Any, theta: Any, name: str = name) -> Any:
            return quantities.value(name, n, parameters @ theta)

        q, slope = jax.value_and_grad(quantity)(n, theta)
        if not q > 0.0:
            values[i] = np.nan
            continue
        if not np.any(np.asarray(slope)):  # a prescribed density, for example
            values[i] = np.asarray(jax.grad(quantity, argnums=1)(n, theta) / q)
            continue
        weights = -np.linalg.solve(adjoint, np.asarray(slope * unit)) / size

        def lagrangian(theta: Any, name: str = name, weights: Any = weights) -> Any:
            return quantity(n, theta, name) + weights @ equations(n, theta)

        values[i] = np.asarray(jax.grad(lagrangian)(theta) / q)
    return values
