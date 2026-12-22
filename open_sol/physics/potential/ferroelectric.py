"""Ferroelectric hysteresis of electric_currents_transient (PotentialTransientFEMPhysics, solver_transient_fem.py): an
electric Jiles-Atherton model P(E, history) driven by the field E (the forward model: E is the solver's variable),
vectorised over material points and applied per component (x, y [, z] independently: a component-wise model, exact for
fields along one axis, an approximation for rotating fields; the setting ferroelectric_model 'vector' takes the
isotropic vector model of ferroelectric_vector.py instead), and the FerroelectricTerm that maps either onto the
potential's Lagrange dofs. Host numpy (the sub-increments as a numba twin).

Model (the magnetic Jiles-Atherton of physics/magnetic/hysteresis.py with E for H and P for M, in the Smith-Hom
ferroelectric form; the Langevin function and the sub-increment scheme are copied here, not imported: the potential
package imports only magnetic.circuit), per component:
    Ee = E + alpha P,  Pan = Ps L(Ee / a),  L(x) = coth x - 1 / x,
    dPirr / dEe = (Pan - Pirr) / (k delta)   (0 when (Pan - Pirr) delta < 0),  delta = sign(dE),
    X = (1 - c) dPirr / dEe + c Ps / a L'(Ee / a)   (= dP / dEe),
    dP / dE = X / (1 - alpha X),  dPirr = dPirr / dEe (dE + alpha dP),
with Ps [C/m^2], a and k [V/m], c in [0, 1) and alpha [m/F] >= 0 (alpha P is a field). 1 - alpha X > 0 holds when
the feedback alpha Ps (2 (1 - c) / k + c / (3 a)) < 1 (|Pan - Pirr| <= 2 Ps, L' <= 1/3), which the parameter check
requires, so dP / dE >= 0 everywhere (the Newton tangent is symmetric positive semi-definite); from
fields_transient.MAX_FERRO_FEEDBACK on the model is refused unless model_check is 'warning'.
Integrated by explicit Euler in full sub-increments of |dE| <= SUBSTEP_FRACTION min(a, k) per component (above
MAX_FERRO_FEEDBACK shorter as 1 - feedback, so that the gap Pan - Pirr closes by at most as much) plus the remainder
(P(E) continuous and piecewise linear; the slope of the last sub-increment is its exact derivative); an evaluation
needing more than MAX_SUBSTEPS raises FerroSubstepError (the solver retakes the step shorter) instead of coarsening. The
state (E, P, Pirr, last direction) is never written in place: evaluate returns a trial from a given state.

Representation (FerroelectricTerm): D = eps0 eps_dc E + P on the hysteretic elements (eps_dc there is the background,
lattice permittivity); the potential's charge vector is C phi - b(P) with b(P)_i = int grad N_i . P dV, so the step
residual gains -s b(P(phi)) + b(H_P) / dt (s = c0 / dt, H_P the scheme history of P) and the tangent s K_chi with K_chi
= int grad N_i diag(dP / dE) grad N_j dV (the vector model: its full symmetric dP / dE). Material points (rows): linear
elements one per element (the mean gradient and the element's volume, exact on affine elements; E is the element field),
quadratic elements the points of triangle_rule(2) / tetrahedron_rule(2) (3 / 4 per element). 2D axisymmetric weights
carry r; the scale (thickness, 2 pi) is the solver's."""
import sys
from dataclasses import dataclass

import numpy as np

from ...core.kernels import host_twin
from ...core.model_check import STRICT
from ...fem.assembly import blocks_csr, scatter_local
from ...fem.elements import element_geometry, lagrange_basis, physical_gradients
from ...fem.elements3d import lagrange_basis_3d, tetrahedron_geometry
from ...fem.quadrature import triangle_rule
from ...fem.quadrature3d import tetrahedron_rule
from .fields_transient import (FERRO_MODELS, FERRO_PARAMETERS, MAX_FERRO_FEEDBACK, ferro_feedback,
                               ferro_feedback_refusal, ferro_parameter_problems)

SUBSTEP_FRACTION = 2e-3     # largest |dE| per Euler sub-increment / min(a, k)
MAX_SUBSTEPS = 20000        # sub-increments of one evaluation past which evaluate raises (|dE| > 40 min(a, k))
_SMALL_ARGUMENT = 1e-4      # |x| below which L(x) and L'(x) use their series (= magnetic.hysteresis)
_SINH_LIMIT = 350.0         # |x| clip of sinh(x) in L'(x) (= magnetic.hysteresis)
_COLD_VALUES = 10_000_000   # values x numpy passes after which a model imports numba for its twin
_PASS_OVERHEAD_VALUES = 500   # numpy calls of one pass in values
QUADRATIC_ROWS = {2: 3, 3: 4}   # material points per quadratic element (triangle_rule(2), tetrahedron_rule(2))


class FerroSubstepError(RuntimeError):
    """An evaluation would need more than MAX_SUBSTEPS sub-increments (or met a non-finite field)."""


def ferro_langevin(x) -> tuple:
    """(L(x), L'(x)) of an array, the series x / 3 - x^3 / 45, 1 / 3 - x^2 / 15 near 0 (a copy of
    magnetic.hysteresis.langevin)."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < _SMALL_ARGUMENT
    safe = np.where(small, 1.0, x)
    value = np.where(small, x / 3.0 - x ** 3 / 45.0, 1.0 / np.tanh(safe) - 1.0 / safe)
    hyperbolic = np.sinh(np.clip(safe, -_SINH_LIMIT, _SINH_LIMIT))
    slope = np.where(small, 1.0 / 3.0 - x ** 2 / 15.0, 1.0 / safe ** 2 - 1.0 / hyperbolic ** 2)
    return value, slope


def _slopes(ps, a, k, c, alpha, E, P, Pirr, direction) -> tuple:
    """(dP / dE, dPirr / dEe) at a state for increments of sign `direction` (parameters as (n, 1) columns)."""
    value, slope = ferro_langevin((E + alpha * P) / a)
    gap = ps * value - Pirr
    irreversible = np.where(gap * direction > 0.0, gap / (k * direction), 0.0)
    mixed = (1.0 - c) * irreversible + c * ps / a * slope
    return mixed / (1.0 - alpha * mixed), irreversible


def _integrate_host(ps, a, k, c, alpha, largest_increment, start_E, distance, direction, P, Pirr, last_slope):
    """Explicit Euler over `distance` |dE| (n, components) along `direction`: P, Pirr advance in place, last_slope gets
    dP / dE of each value's last sub-increment. Full sub-increments, then the remainder (P(E) continuous, piecewise
    linear). Every pass runs all values (largest count); the numba form each value's own count."""
    travelled = np.zeros_like(distance)
    for index in range(max(int(np.ceil(np.max(distance / largest_increment, initial=0.0))), 1)):
        field = start_E + direction * travelled
        slope, irreversible = _slopes(ps, a, k, c, alpha, field, P, Pirr, direction)
        np.copyto(last_slope, slope, where=(travelled < distance) | (index == 0))
        reached = np.minimum(distance, (index + 1) * largest_increment)
        increment = direction * (reached - travelled)
        travelled = reached
        dP = slope * increment
        Pirr += irreversible * (increment + alpha * dP)
        P += dP


def _integrate_numba(numba):
    """_integrate_host per value (its arguments and arithmetic), rows in parallel."""
    @numba.njit(parallel=True, cache=True)
    def integrate(ps, a, k, c, alpha, largest_increment, start_E, distance, direction, P, Pirr, last_slope):
        for prange_row in numba.prange(distance.shape[0]):
            row = np.int64(prange_row)
            row_ps, row_a, row_k, row_c, row_alpha = ps[row, 0], a[row, 0], k[row, 0], c[row, 0], alpha[row, 0]
            limit = largest_increment[row, 0]
            for component in range(distance.shape[1]):
                total, sign, origin = distance[row, component], direction[row, component], start_E[row, component]
                polarisation, irreversible_part, slope = P[row, component], Pirr[row, component], 0.0
                travelled = 0.0
                index = 0
                while index == 0 or travelled < total:
                    x = (origin + sign * travelled + row_alpha * polarisation) / row_a
                    if abs(x) < _SMALL_ARGUMENT:
                        value, derivative = x / 3.0 - x ** 3 / 45.0, 1.0 / 3.0 - x * x / 15.0
                    else:
                        hyperbolic = np.sinh(min(max(x, -_SINH_LIMIT), _SINH_LIMIT))
                        value = 1.0 / np.tanh(x) - 1.0 / x
                        derivative = 1.0 / (x * x) - 1.0 / (hyperbolic * hyperbolic)
                    gap = row_ps * value - irreversible_part
                    irreversible = gap / (row_k * sign) if gap * sign > 0.0 else 0.0
                    mixed = (1.0 - row_c) * irreversible + row_c * row_ps / row_a * derivative
                    slope = mixed / (1.0 - row_alpha * mixed)
                    index += 1
                    reached = min(total, index * limit)
                    increment = sign * (reached - travelled)
                    travelled = reached
                    change = slope * increment
                    irreversible_part += irreversible * (increment + row_alpha * change)
                    polarisation += change
                P[row, component], Pirr[row, component], last_slope[row, component] = (polarisation,
                                                                                       irreversible_part, slope)
    return integrate


@dataclass(frozen=True, eq=False)
class FerroState:
    """Per material point and component (n, components): field E [V/m], polarisation P and its irreversible part Pirr
    [C/m^2], the last increment's direction (component model: its sign per component, +1 / -1; vector model: its unit
    vector, 0 before the first). Never written in place."""
    E: np.ndarray
    P: np.ndarray
    Pirr: np.ndarray
    direction: np.ndarray

    def copy(self) -> 'FerroState':
        return FerroState(self.E.copy(), self.P.copy(), self.Pirr.copy(), self.direction.copy())


class ElectricJilesAtherton:
    """Component-wise forward electric Jiles-Atherton model of n material points (parameters (n,) arrays, checked by
    fields_transient.ferro_parameter_problems); stateless: evaluate(state, E) integrates from a given FerroState.
    Slopes dP / dE are (n, components) diagonals (the vector subclass: (n, components, components) matrices)."""

    kind = 'component'   # fields_transient.FERRO_MODELS
    # host twin of the sub-increments (name, numpy form, numba factory) and the cost of one numpy pass per value in
    # passes of this model (_integrate: _COLD_VALUES)
    _TWIN = ('potential.ferroelectric_jiles_atherton', _integrate_host, _integrate_numba)
    _PASS_COST = 1

    def __init__(self, ps, a, k, c, alpha, components, label='ferroelectric', model_check=STRICT):
        ps, a, k, c, alpha = (np.asarray(value, dtype=np.float64).reshape(-1) for value in (ps, a, k, c, alpha))
        if not (ps.shape == a.shape == k.shape == c.shape == alpha.shape):
            raise ValueError(f'{label}: the parameter arrays differ in length')
        problems = ferro_parameter_problems(ps, a, k, c, alpha)
        if problems:
            raise ValueError(f"{label}: needs {'; '.join(problems)} in every hysteretic element")
        refusal = ferro_feedback_refusal(ps, a, k, c, alpha)
        if refusal is not None:
            model_check.refuse(f'{label}: {refusal[0]}', refusal[1])
        if components not in (2, 3):
            raise ValueError(f'{label}: components must be 2 or 3, got {components!r}')
        self.label = label
        self.components = int(components)
        self.ps, self.a, self.k, self.c, self.alpha = (value[:, None] for value in (ps, a, k, c, alpha))
        margin = (1.0 - ferro_feedback(self.ps, self.a, self.k, self.c, self.alpha)) / (1.0 - MAX_FERRO_FEEDBACK)
        self.largest_increment = SUBSTEP_FRACTION * np.minimum(self.a, self.k) * np.minimum(margin, 1.0)
        self._numpy_values = 0

    @property
    def size(self) -> int:
        return self.ps.shape[0]

    def virgin(self) -> FerroState:
        """The unpoled state: E = P = Pirr = 0, last direction +1."""
        zeros = np.zeros((self.size, self.components))
        return FerroState(zeros, zeros.copy(), zeros.copy(), np.ones_like(zeros))

    def evaluate(self, state: FerroState, E) -> tuple:
        """(P, dP / dE, trial FerroState) at field E (n, components) from `state` (unchanged); the slope is that of each
        value's last sub-increment, the direction kept where E did not move. FerroSubstepError when the change needs
        more than MAX_SUBSTEPS sub-increments or E is not finite."""
        arguments, passes = self._path_arguments(state, E)
        self._integrate(passes)(*arguments)
        direction, P, Pirr, last_slope = arguments[8:]
        return P, last_slope, FerroState(np.array(E, dtype=np.float64), P, Pirr, direction)

    def _path_arguments(self, state: FerroState, E) -> tuple:
        """(the contiguous sub-increment twin arguments of the change from `state` to E (outputs: copies of the
        state's P and Pirr, an empty last slope), its numpy passes); FerroSubstepError (_passes)."""
        E = self._field(state, E)
        change = E - state.E
        direction = np.where(change > 0.0, 1.0, np.where(change < 0.0, -1.0, state.direction))
        distance = np.abs(change)
        passes = self._passes(np.max(distance / self.largest_increment, initial=0.0), distance)
        inputs = (self.ps, self.a, self.k, self.c, self.alpha, self.largest_increment, state.E, distance, direction)
        outputs = (state.P.copy(), state.Pirr.copy(), np.empty_like(change))
        return (*(np.ascontiguousarray(value) for value in inputs), *outputs), passes

    def _field(self, state: FerroState, E) -> np.ndarray:
        """E as float64 of the state's shape (ValueError otherwise)."""
        E = np.asarray(E, dtype=np.float64)
        if E.shape != state.E.shape:
            raise ValueError(f'{self.label}: evaluate needs E of shape {state.E.shape}, got {E.shape}')
        return E

    def _passes(self, needed, distance) -> int:
        """Numpy passes of a change needing `needed` full sub-increments (its largest; `distance` the moves [V/m]);
        FerroSubstepError for a non-finite field or more than MAX_SUBSTEPS."""
        if not np.isfinite(needed):
            raise FerroSubstepError(f'{self.label}: non-finite electric field in a hysteretic element')
        if needed > MAX_SUBSTEPS:
            raise FerroSubstepError(
                f'{self.label}: one evaluation moves E by up to {float(np.max(distance)):.4g} V/m, which needs '
                f'{int(np.ceil(needed))} sub-increments of {SUBSTEP_FRACTION:g} min(ferro_a, ferro_k) or less (cap '
                f'{MAX_SUBSTEPS}); the step is retaken shorter')
        return max(int(np.ceil(needed)), 1)

    def _integrate(self, passes):
        """The numba twin once numba is loaded or this model's numpy passes cost about its import (_COLD_VALUES)."""
        integrate = host_twin(*self._TWIN)
        if 'numba' in sys.modules or self._numpy_values >= _COLD_VALUES:
            return integrate
        self._numpy_values += self._PASS_COST * passes * (self.size * self.components + _PASS_OVERHEAD_VALUES)
        return integrate.cpu

    def upper_slope(self, state: FerroState) -> np.ndarray:
        """dP / dE at a state: the larger of the slopes for rising and falling E (the first Newton tangent of a step:
        an over-stiff tangent undershoots, the line search and the next tangent correct it)."""
        rising, _ = _slopes(self.ps, self.a, self.k, self.c, self.alpha, state.E, state.P, state.Pirr, 1.0)
        falling, _ = _slopes(self.ps, self.a, self.k, self.c, self.alpha, state.E, state.P, state.Pirr, -1.0)
        return np.maximum(rising, falling)


class FerroelectricTerm:
    """The hysteretic elements of one host assembly (module header): material points (rows) with their basis gradients
    (m, q, n, d) and weights (m, q) (x r axisymmetric), the full-numbering element dofs, the model of the rows'
    parameters (params (m, 5) per element in FERRO_PARAMETERS order; model 'component' or 'vector', FERRO_MODELS).
    model_check: judges parameters near the feedback limit. field / load / tangent / element means."""

    def __init__(self, dofs, dimensions, axisymmetric, elements, params, label, model='component',
                 model_check=STRICT):
        if model not in FERRO_MODELS:
            raise ValueError(f"{label}: ferroelectric_model must be one of {', '.join(FERRO_MODELS)}, got {model!r}")
        elements = np.asarray(elements, dtype=np.int64)
        order = int(dofs.order)
        if order not in (1, 2):
            raise ValueError(f'{label}: ferroelectric hysteresis needs linear or quadratic elements')
        self.elements = elements
        self.dimensions = int(dimensions)
        self.params = np.asarray(params, dtype=np.float64)
        if dimensions == 3:
            rule = tetrahedron_rule(2 if order == 2 else 1)
            geometry = tetrahedron_geometry(dofs.mesh, elements)
            _, reference = lagrange_basis_3d(order, rule.points)
            gradients = np.einsum('mjc,qnj->mqnc', geometry.inverse, reference)
            weights = np.abs(geometry.determinant)[:, None] * rule.weights[None, :]
            self.positions = elements
        else:
            rule = triangle_rule(2)
            geometry = element_geometry(dofs.mesh, elements, rule.points, dofs.geometry_order)
            _, reference = lagrange_basis(order, rule.points)
            gradients = physical_gradients(reference, geometry.inverse)
            weights = rule.weights[None, :] * geometry.determinant
            if axisymmetric:
                weights = weights * geometry.points[..., 0]
            self.positions = dofs.element_position[elements]
            if (self.positions < 0).any():
                raise ValueError(f'{label}: hysteretic elements outside the dof map')
        if order == 1:   # one point per element: the mean gradient and the element volume (consistent field / load)
            volume = weights.sum(axis=1)
            gradients = np.einsum('mqnc,mq->mnc', gradients, weights)[:, None] / volume[:, None, None, None]
            weights = volume[:, None]
        self.gradients = np.ascontiguousarray(gradients)
        self.weights = np.ascontiguousarray(weights)
        self.local = np.ascontiguousarray(dofs.element_dofs[self.positions])
        self.n_dofs = int(dofs.n_dofs)
        self.points = self.weights.shape[1]
        rows = np.repeat(self.params, self.points, axis=0)
        if model == 'vector':
            from .ferroelectric_vector import VectorElectricJilesAtherton   # it imports this module
            law = VectorElectricJilesAtherton
        else:
            law = ElectricJilesAtherton
        self.model = law(*rows.T, components=self.dimensions, label=label, model_check=model_check)

    @property
    def n_rows(self) -> int:
        return self.model.size

    def same_layout(self, other) -> bool:
        """The same elements, material points, parameters and model kind (a committed state maps onto this term)."""
        return (other is not None and self.points == other.points and self.model.kind == other.model.kind
                and np.array_equal(self.elements, other.elements) and np.array_equal(self.params, other.params))

    def field(self, values) -> np.ndarray:
        """E = -grad phi at the rows (n_rows, d) of a full-numbering potential."""
        m, q, _, d = self.gradients.shape
        return -np.einsum('mqnc,mn->mqc', self.gradients, values[self.local]).reshape(m * q, d)

    def load(self, P) -> np.ndarray:
        """b(P) (n_dofs,) = int grad N_i . P dV of row values P (n_rows, d)."""
        m, q, _, d = self.gradients.shape
        local = np.einsum('mqnc,mqc,mq->mn', self.gradients, P.reshape(m, q, d), self.weights)
        return scatter_local(self.n_dofs, self.local, local)

    def tangent(self, dofs, slope):
        """CSR (n_dofs, n_dofs) of int grad N_i S grad N_j dV, S = dP / dE: slope (n_rows, d) its diagonal (component
        model) or (n_rows, d, d) the full symmetric matrix (vector model); explicit zeros kept: one pattern per term."""
        m, q, _, d = self.gradients.shape
        if slope.ndim == 2:
            blocks = np.einsum('mqic,mqc,mqjc,mq->mij', self.gradients, slope.reshape(m, q, d), self.gradients,
                               self.weights)
        else:
            weighted = slope.reshape(m, q, d, d) * self.weights[:, :, None, None]
            flux = np.einsum('mqic,mqce->mqie', self.gradients, weighted)
            blocks = np.einsum('mqie,mqje->mij', flux, self.gradients)
        return blocks_csr(dofs, self.positions, blocks)

    def element_means(self, rows) -> np.ndarray:
        """(m, k) weight-averaged element values of row values (n_rows, k)."""
        m, q = self.weights.shape
        values = rows.reshape(m, q, -1)
        return np.einsum('mqk,mq->mk', values, self.weights) / self.weights.sum(axis=1)[:, None]

    def work(self, old: FerroState, new: FerroState) -> tuple:
        """(int (E_old + E_new) / 2 . (P_new - P_old) dV (per depth / radian), its element mean density (m,) [J/m^3]):
        the trapezoid polarisation work of one step (over a closed cycle: the hysteresis loss)."""
        m, q = self.weights.shape
        density = np.sum(0.5 * (old.E + new.E) * (new.P - old.P), axis=1).reshape(m, q)
        total = float(np.sum(density * self.weights))
        return total, np.einsum('mq,mq->m', density, self.weights) / self.weights.sum(axis=1)


def ferro_term_params(materials, elements) -> np.ndarray:
    """(m, 5) host float64 FERRO_PARAMETERS of `elements` from the materials' arrays."""
    from ...core.backend import to_host
    return np.stack([np.asarray(to_host(getattr(materials, name)), dtype=np.float64).reshape(-1)[elements]
                     for name in FERRO_PARAMETERS], axis=1)


def ferro_memory_items(rows, elements, local, dimensions, entries, past, vector=False) -> tuple:
    """Host items of a FerroelectricTerm and the Newton (solver_transient_fem._ferro_solve) for `rows` material points
    over `elements` hysteretic elements of `local` dofs (float64 unless said): the basis gradients and weights, the
    element dofs (int64), per row and component the committed states of the history points (`past` + 1 x E, P,
    Pirr, direction), a trial, the iterate's and the line search's E, P and slope and the rate, the model parameters
    and the tangent's element blocks; vector (the vector model): the three slopes are d x d matrices, plus the numpy
    sub-increment's d x d temporaries (about 8 of them); the tangent K (full, free block, reduced) and the Newton
    operator J (CSR, `entries` stored entries of the full stiffness: the hysteretic elements' share is not split off).
    The tangent's own factor is the definition's (one more kept factor)."""
    from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES
    if not rows:
        return ()
    rows, elements = float(rows), float(elements)
    matrices = (3 * dimensions * (dimensions - 1) + 8 * dimensions * dimensions) if vector else 0
    per_row = FLOAT64_BYTES * (dimensions * (local + 1) + dimensions * (4 * (past + 2) + 10) + 7 + matrices)
    return (('ferroelectric material points (gradients, states, trials, slopes; float64)',
             rows * per_row + INT64_BYTES * local * elements),
            ('ferroelectric tangent element blocks (float64)', FLOAT64_BYTES * local * local * elements),
            ('ferroelectric tangent and Newton operator (float64 CSR: K, its free block and reduction, J)',
             4 * FLOAT64_CSR_ENTRY_BYTES * float(entries)))
