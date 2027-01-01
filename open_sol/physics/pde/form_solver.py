"""FormPDEPhysics: the general_form_pde and weak_form_pde solver, a CoefficientFormPDEPhysics whose domain terms,
boundary terms and weak constraints are FormTerms (physics/pde/forms.py: flux F_k, source S_k, boundary density G_k
and their exact derivatives) instead of coefficients. Everything else is inherited: the space, Dirichlet boundaries,
Newton (exact symbolic Jacobian, so no Picard), BDF / Newmark steps, eigenvalues (M from the u_tt or the u_t terms),
probes, published fields, coupled slots. Weak constraints R(u) = 0 on boundaries add a Lagrange multiplier (one of
the declared variables) living on the constraint's boundary dofs only (symmetric indefinite system)."""
# A multiplier is free only on the dofs of its constraints' entities, minus the dofs where a constrained variable is
# Dirichlet-fixed (the multiplier would be singular there); elsewhere it is fixed at 0. general_form features replace
# their equation's terms where a later general_form of the same equation overlaps them (positions computed once at
# finalize, so assembly only adds); weak contributions add.
import math

import numpy as np

from ...core.backend import to_host
from ...core.model_check import model_check_of
from ...fem.coefficient_pde import BoundaryTrace
from .coefficients import COUPLED_SLOTS, evaluate, time_derivative_names
from .forms import (BOUNDARY_NAMES_TEXT, DOMAIN_NAMES_TEXT, VALUE_NAMES_TEXT, boundary_names, check_names,
                    compile_flux, domain_names, second_rate_names)
from .solver import CoefficientFormPDEPhysics

FORM_TYPE_NAMES = ('general_form_pde', 'weak_form_pde')
_KIND_INDEX = {'value': 0, 'ut': 1, 'utt': 2}


def _part(key) -> str:
    """Jacobian input array of a derivative key (k, a, l, b, kind)."""
    _, a, _, b, _ = key
    return ('flux_' if a >= 0 else 'source_') + ('gradient' if b >= 0 else 'value')


class FormPDEPhysics(CoefficientFormPDEPhysics):
    """General / weak form PDE of n_variables fields on a TriangleDomain or TetrahedronDomain: domain forms
    (add_form), boundary forms (add_boundary_form, add_flux) and weak constraints (add_constraint) before finalize."""

    def __init__(self, domain, n_variables=1, order=2, *, type_name='weak_form_pde', time_mode='stationary',
                 time_step=math.inf, time_scheme='bdf2', tolerance=1e-8, max_iterations=25, damping=1.0,
                 eigen_shift=0.0, parameters=None, linear_solver=None, eigen_solver=None):
        if type_name not in FORM_TYPE_NAMES:
            raise ValueError(f"FormPDEPhysics: type_name must be one of {', '.join(FORM_TYPE_NAMES)}, got "
                             f'{type_name!r}')
        self.type_name = self.renderer_name = type_name
        super().__init__(domain, n_variables, order, time_mode=time_mode, time_step=time_step,
                         time_scheme=time_scheme, nonlinear_method='newton', tolerance=tolerance,
                         max_iterations=max_iterations, damping=damping, eigen_shift=eigen_shift,
                         parameters=parameters, linear_solver=linear_solver, eigen_solver=eigen_solver)
        self._form_inputs = []        # (name, host element mask, FormTerms, replace)
        self._boundary_inputs = []    # (name, entities, FormTerms)
        self._constraint_inputs = []  # (name, entities, multiplier, FormTerms, constrained variables)
        self.form_sets = []
        self.boundary_sets = []
        self.constraints = []

    # --- features ----------------------------------------------------------
    def add_coefficients(self, name, equation, mask, texts) -> None:
        raise ValueError(f"{self.label}: coefficients belong to coefficient_form_pde; write the equation as a form "
                         f"(add_form) instead ('{name}')")

    def add_form(self, name, mask, terms, replace=False) -> None:
        """Domain FormTerms (forms.compile_weak / compile_general) on the masked elements; replace: the terms
        replace earlier replacing forms of the same equations where they overlap (general_form), else they add."""
        self._check_open('form')
        if terms.boundary:
            raise ValueError(f"{self.label}: form '{name}' holds boundary terms (use add_boundary_form)")
        self._form_inputs.append((name, self._mask(mask), terms, bool(replace)))

    def add_boundary_form(self, name, entities, terms) -> None:
        """Boundary FormTerms (forms.compile_weak(boundary=True) / compile_flux) on boundary entities (triangles:
        mesh edges, tetrahedra: mesh faces)."""
        self._check_open('boundary form')
        if not terms.boundary:
            raise ValueError(f"{self.label}: boundary form '{name}' holds domain terms")
        self._boundary_inputs.append((name, np.asarray(entities, dtype=np.int64), terms))

    def add_flux(self, name, equation, entities, g, q) -> None:
        """-n . Gamma = g - q u on boundary entities (general form flux boundary): a boundary form with exact
        derivatives (g, q: expressions of parameters, x, y, z, t and the dependent variables' values)."""
        self._check_open('flux')
        terms = compile_flux(g, q, self._equation(equation), self.n_variables, self.dimension, label=f"flux '{name}'")
        if terms is not None:
            self.add_boundary_form(name, entities, terms)

    def add_constraint(self, name, entities, multiplier, terms, constrained) -> None:
        """Weak constraint (forms.compile_constraint: terms and constrained variable indices) on boundary entities
        with Lagrange multiplier variable `multiplier` (0-based)."""
        self._check_open('constraint')
        multiplier = self._equation(multiplier)
        constrained = tuple(int(index) for index in constrained)
        if not constrained or multiplier in constrained:
            raise ValueError(f"{self.label}: constraint '{name}' must constrain variables other than its multiplier")
        self._constraint_inputs.append((name, np.asarray(entities, dtype=np.int64), multiplier, terms, constrained))

    def constraint_values(self, name) -> tuple:
        """(int multiplier ds, RMS of the constraint residual over its boundary) of constraint `name` at the current
        solution (current geometry)."""
        self._require_space()
        for record in self.constraints:
            if record[0] == name:
                _, trace, multiplier, terms, _, _ = record
                points, weights = trace.geometry(self.view)
                namespace = self._trace_namespace(trace, points, self.time, self.values, None)
                residual = evaluate(terms.source[multiplier], namespace, points.shape[:2],
                                    f"{self.label} constraint '{name}'")
                lam = trace.values_at(self.values, multiplier)
                length = float(weights.sum())
                return float((lam * weights).sum()), math.sqrt(float((residual ** 2 * weights).sum()) / length)
        raise ValueError(f"{self.label} has no constraint '{name}'")

    # --- setup hooks ---------------------------------------------------------
    @property
    def multipliers(self) -> set:
        return {multiplier for _, _, multiplier, _, _ in self._constraint_inputs}

    def _covered_elements(self) -> np.ndarray:
        label = self.label
        if not self._form_inputs:
            raise ValueError(f'{label}: no domain form feature (add the equation on the domains to solve)')
        window = np.asarray(to_host(self.domain.window_elements()), dtype=bool)
        covered = np.zeros(self.mesh.n_elements, dtype=bool)
        for _, mask, _, _ in self._form_inputs:
            covered |= mask & window
        if not covered.any():
            raise ValueError(f'{label}: the domain forms cover no window element')
        multipliers = self.multipliers
        for k, variable in enumerate(self.variables):
            if k in multipliers:
                readers = [name for name, _, terms, _ in self._form_inputs
                           if k in terms.rows or terms.reads(variable, self.dimension)]
                if readers:
                    raise ValueError(f"{label}: variable '{variable}' is the multiplier of a weak constraint and may "
                                     f"not appear in the domain form '{readers[0]}'")
                continue
            rows = np.zeros(self.mesh.n_elements, dtype=bool)
            for _, mask, terms, _ in self._form_inputs:
                if k in terms.rows:
                    rows |= mask & window
            if not np.array_equal(rows, covered):
                raise ValueError(f"{label}: variable '{variable}' has test({variable}) terms on {int(rows.sum())} of "
                                 f'the {int(covered.sum())} solved elements; every variable needs a term with its test '
                                 'function on the whole solved domain (or is the multiplier of a constraint)')
        return covered

    def _compile_domain(self, covered) -> None:
        space = self.space
        available = domain_names(self.parameters, self.n_variables, self.dimension)
        self.form_sets = []
        for index, (name, mask, terms, replace) in enumerate(self._form_inputs):
            effective = mask & covered
            if replace:
                for _, later_mask, later_terms, later_replace in self._form_inputs[index + 1:]:
                    if later_replace and later_terms.rows & terms.rows:
                        effective &= ~later_mask
            self._checked(terms, available, DOMAIN_NAMES_TEXT, name)
            positions = np.searchsorted(space.elements, np.flatnonzero(effective))
            if len(positions):
                self.form_sets.append((name, positions, terms))
        self._warn_storage_without_diffusion([
            (k, positions, (k, -1, k, -1, 'ut') in terms.derivatives,
             any(key[0] == key[2] == k and key[1] >= 0 and key[3] >= 0 for key in terms.derivatives))
            for _, positions, terms in self.form_sets for k in terms.rows])
        self._jacobian_parts = {_part(key) for _, _, terms in self.form_sets for key in terms.derivatives}
        # ALE: a rate u_t_l read on a moving mesh is u_t_l - w . grad u_l, so its derivative feeds a gradient part
        self._ale_parts = {('flux_gradient' if key[1] >= 0 else 'source_gradient')
                           for _, _, terms in self.form_sets for key in terms.derivatives if key[4] == 'ut'}

    def _checked(self, terms, available, allowed_text, name) -> None:
        try:
            check_names(terms, available, allowed_text, self.n_variables)
        except ValueError as error:
            raise ValueError(f"{self.label} '{name}': {error}") from None

    def _touching(self, entities, name, what) -> np.ndarray:
        """Entities of a boundary feature beside an active element; ValueError when none is."""
        pairs = (self.mesh.face_elements if self.tetrahedral else self.mesh.edge_elements)[entities]
        touching = np.where(pairs >= 0, self.space.active[np.maximum(pairs, 0)], False).any(axis=1)
        entities = entities[touching]
        if not len(entities):
            raise ValueError(f"{self.label}: {what} '{name}' touches no solved element")
        return entities

    def _compile_boundaries(self) -> None:
        super()._compile_boundaries()   # Dirichlet (no coefficient-form fluxes: add_flux makes boundary forms)
        space, full = self.space, self.space.full
        multipliers = self.multipliers
        fixed_multipliers = sorted({self.variables[equation] for _, equation, _, _ in self.dirichlet} & {
            self.variables[index] for index in multipliers})
        if fixed_multipliers:
            raise ValueError(f"{self.label}: '{fixed_multipliers[0]}' is the multiplier of a weak constraint and "
                             'cannot have a Dirichlet boundary')
        value_names = boundary_names(self.parameters, self.n_variables, self.dimension, rates=False)
        rate_names = boundary_names(self.parameters, self.n_variables, self.dimension)
        self.boundary_sets = []
        for name, entities, terms in self._boundary_inputs:
            for index in multipliers:
                if index in terms.rows or terms.reads(self.variables[index], self.dimension):
                    raise ValueError(f"{self.label}: boundary form '{name}' uses '{self.variables[index]}', the "
                                     'multiplier of a weak constraint')
            self._checked(terms, rate_names, BOUNDARY_NAMES_TEXT, name)
            self.boundary_sets.append((name, BoundaryTrace(space, self._touching(entities, name, 'boundary form')),
                                       terms))
        self.constraints = []
        for name, entities, multiplier, terms, constrained in self._constraint_inputs:
            self._checked(terms, value_names, VALUE_NAMES_TEXT, name)
            if set(constrained) & multipliers:
                raise ValueError(f"{self.label}: constraint '{name}' constrains a multiplier of another constraint")
            entities = self._touching(np.unique(entities), name, 'constraint')
            for other in self.constraints:
                if other[2] == multiplier and np.intersect1d(other[1].entities, entities).size:
                    raise ValueError(f"{self.label}: constraints '{other[0]}' and '{name}' share boundary entities "
                                     f"and their multiplier '{self.variables[multiplier]}': give each its own "
                                     'multiplier or disjoint boundaries')
            dofs = full.face_dofs(entities) if self.tetrahedral else full.edge_dofs(entities)
            dofs = np.unique(dofs[space.active_dofs[dofs]])
            self.constraints.append((name, BoundaryTrace(space, entities), multiplier, terms, constrained, dofs))

    def _free_unknowns(self) -> np.ndarray:
        space, count = self.space, self.n_variables
        free = np.repeat(space.active_dofs, count)
        fixed = np.zeros(space.n_unknowns, dtype=bool)
        fixed[self._fixed_unknowns] = True
        for multiplier in self.multipliers:
            free[multiplier::count] = False
        for name, _, multiplier, _, constrained, dofs in self.constraints:
            held = np.zeros(len(dofs), dtype=bool)
            for variable in constrained:
                held |= fixed[space.unknowns(dofs, variable)]
            if held.all():
                raise ValueError(f"{self.label}: constraint '{name}': every boundary dof of the constrained variables "
                                 'is fixed by a Dirichlet boundary')
            free[space.unknowns(dofs[~held], multiplier)] = True
        free[self._fixed_unknowns] = False
        for multiplier in self.multipliers:   # initial values never leave a value on a held multiplier dof
            held = ~free[multiplier::count]
            self.values[multiplier::count][held] = 0.0
            self.velocity[multiplier::count][held] = 0.0
        if self.constraints:
            back_end = getattr(self.linear_solver, 'back_end', None)
            if back_end in ('cudss', 'cudss_mixed'):
                raise ValueError(f"{self.label}: weak constraints give a saddle-point system with a zero diagonal "
                                 f"block, which the cuDSS back end ('{back_end}') does not pivot: use another "
                                 "'linear' back end")
        return free

    def _classify(self) -> None:
        count = self.n_variables
        all_terms = ([terms for _, _, terms in self.form_sets] + [terms for _, _, terms in self.boundary_sets]
                     + [record[3] for record in self.constraints])
        names, matrix_names = set(), set()
        for terms in all_terms:
            names |= terms.names
            matrix_names |= terms.jacobian_names
        first, second = time_derivative_names(count), second_rate_names(count)
        self.field_order = np.array([2 if second[index] in names else (1 if first[index] in names else 0)
                                     for index in range(count)], dtype=np.int64)
        self._mass_kinds = set()
        for terms in all_terms:
            kinds = terms.rate_kinds()
            if 'utt' in kinds:
                self._mass_kinds.add('e_a')
            if 'ut' in kinds:
                self._mass_kinds.add('d_a')
        solution = set(self.solution_names) | set(first) | set(second)
        self.nonlinear = bool(matrix_names & solution)
        self._matrix_time = 't' in matrix_names
        self._matrix_coupled = bool(matrix_names & set(COUPLED_SLOTS))
        self._time_dependent = 't' in names or any('t' in expression.names for _, _, _, expression in self.dirichlet)
        coordinates = set('xyz'[:self.dimension])
        self._dirichlet_moves = any(expression.names & coordinates for _, _, _, expression in self.dirichlet)
        self._unknown_order = self.field_order[np.tile(np.arange(count), self.space.n_dofs)]

    def _scales(self) -> dict:
        return {}   # exact derivatives: no finite-difference scales

    def _update_mesh_velocity(self, t, second_mask) -> None:
        """As the base class. Refuses a boundary form that reads a rate on nodes that move: ut there is the rate at
        the moving node, and - w . grad u needs the normal gradient, which a trace does not hold."""
        super()._update_mesh_velocity(t, second_mask)
        if self._mesh_velocity is None:
            return
        facets = self.mesh.faces if self.tetrahedral else self.mesh.edges
        for name, trace, terms in self.boundary_sets:
            rates = sorted(terms.names & set(time_derivative_names(self.n_variables)))
            if rates and self._mesh_velocity[facets[trace.entities]].any():
                model_check_of(self.domain).refuse(
                    f"{self.label} boundary form '{name}' reads {', '.join(rates)}, but its boundary moves with the "
                    f'mesh at t = {t:.6g} s, and a rate has no mesh-velocity term on a boundary. Move the rate term '
                    'into a weak_contribution on the domain beside it',
                    'the rate is the one seen by the moving mesh node, not the one at a fixed point',
                    key=(self.label, name, 'rate on a moving boundary'))

    # --- assembly hooks ------------------------------------------------------
    def _rate_namespace(self, namespace, u_t, u_tt, gradients=None, convection=None) -> None:
        """Add ut / utt (m, q) of every variable (0.0 without rates); with the ALE mesh velocity `convection` (m, q,
        d) ut is the rate at a fixed point u_t - w . grad u (gradients (m, q, N, d))."""
        for index, (first, second) in enumerate(zip(time_derivative_names(self.n_variables),
                                                     second_rate_names(self.n_variables))):
            if u_t is None:
                namespace[first] = 0.0
            elif convection is None:
                namespace[first] = u_t[:, :, index]
            else:
                namespace[first] = u_t[:, :, index] - np.einsum('mqa,mqa->mq', convection, gradients[:, :, index, :])
            namespace[second] = 0.0 if u_tt is None else u_tt[:, :, index]

    def _domain_terms(self, chunk, namespace, values, gradients, u_t, u_tt, rate_factors, scales, jacobian,
                      derivatives, convection=None) -> tuple:
        """The form sets' F_k, S_k and (jacobian) their exact derivatives, d/du_l of a rate term taken through the
        rate factors (du_t/du, du_tt/du per field); convection: the ALE mesh velocity (m, q, d) or None (the base
        class hook)."""
        count = self.n_variables
        factors = (np.ones(count), np.asarray(rate_factors[0], dtype=np.float64),
                   np.asarray(rate_factors[1], dtype=np.float64))
        self._rate_namespace(namespace, u_t, u_tt, gradients, convection if u_t is not None else None)
        return self._form_arrays(chunk, namespace, values.shape[:2], factors, True, jacobian,
                                 convection if u_t is not None else None)

    def _form_arrays(self, chunk, namespace, shape, factors, residual, jacobian, convection=None) -> tuple:
        """(flux, source, dflux_dvalue, dflux_dgradient, dsource_dvalue, dsource_dgradient) of one chunk: residual
        terms when `residual`, derivative terms weighted by factors[kind][l] (zero factors skipped) when
        `jacobian`; Jacobian arrays no derivative feeds stay None. convection (m, q, d): the ALE mesh velocity w of
        a moving mesh (ut read as u_t - w . grad u: a d/d(ut_l) slope also adds -slope w to d/d(grad u_l))."""
        m, q = shape
        count, dimension = self.n_variables, self.dimension
        flux = np.zeros((m, q, count, dimension)) if residual else None
        source = np.zeros((m, q, count)) if residual else None
        arrays = {}
        if jacobian:
            shapes = {'flux_value': (m, q, count, count, dimension),
                      'flux_gradient': (m, q, count, count, dimension, dimension),
                      'source_value': (m, q, count, count), 'source_gradient': (m, q, count, count, dimension)}
            parts = self._jacobian_parts | (self._ale_parts if convection is not None else set())
            arrays = {part: np.zeros(shapes[part]) for part in parts}
        start, stop = int(chunk[0]), int(chunk[-1]) + 1
        for name, positions, terms in self.form_sets:
            low, high = np.searchsorted(positions, (start, stop))
            if low == high:
                continue
            if high - low == stop - start:   # the set covers the whole chunk
                rows, local = slice(None), namespace
            else:
                rows = positions[low:high] - start
                local = {key: (value[rows] if np.ndim(value) else value) for key, value in namespace.items()}
            local_shape = (high - low, q)
            label = f"{self.label} form '{name}'"
            if residual:
                for (k, a), expression in terms.flux.items():
                    flux[rows, :, k, a] += evaluate(expression, local, local_shape, label)
                for k, expression in terms.source.items():
                    source[rows, :, k] += evaluate(expression, local, local_shape, label)
            if not jacobian:
                continue
            for key, expression in terms.derivatives.items():
                k, a, l, b, kind = key
                factor = float(factors[_KIND_INDEX[kind]][l])
                ale = convection is not None and kind == 'ut'
                if factor == 0.0 and not ale:
                    continue
                slope = evaluate(expression, local, local_shape, label)
                if ale:   # d(u_t - w . grad u)_l / d(grad u_l) = -w
                    if a >= 0:
                        arrays['flux_gradient'][rows, :, k, l, a, :] -= slope[..., None] * convection[rows]
                    else:
                        arrays['source_gradient'][rows, :, k, l, :] -= slope[..., None] * convection[rows]
                    if factor == 0.0:
                        continue
                if factor != 1.0:
                    slope = factor * slope
                part = _part(key)
                if part == 'flux_gradient':
                    arrays[part][rows, :, k, l, a, b] += slope
                elif part == 'flux_value':
                    arrays[part][rows, :, k, l, a] += slope
                elif part == 'source_gradient':
                    arrays[part][rows, :, k, l, b] += slope
                else:
                    arrays[part][rows, :, k, l] += slope
        return (flux, source, arrays.get('flux_value'), arrays.get('flux_gradient'), arrays.get('source_value'),
                arrays.get('source_gradient'))

    def _trace_namespace(self, trace, points, t, vector, rates) -> dict:
        """Namespace at a trace's points (k, q): parameters, coordinates, t, every variable value and its first rate
        (0.0 without rates)."""
        namespace = self._namespace(points, t)
        for index, (variable, rate) in enumerate(zip(self.variables, time_derivative_names(self.n_variables))):
            namespace[variable] = trace.values_at(vector, index)
            namespace[rate] = 0.0 if rates is None else trace.values_at(rates[0], index)
        return namespace

    def _boundary_records(self):
        """(label, trace, terms) of every boundary form and constraint."""
        for name, trace, terms in self.boundary_sets:
            yield f"{self.label} boundary form '{name}'", trace, terms
        for name, trace, _, terms, _, _ in self.constraints:
            yield f"{self.label} constraint '{name}'", trace, terms

    def _assemble_fluxes(self, residual, data, vector, t, scales, rates=None, rate_factors=None) -> None:
        """Residual -int G_k phi of the boundary forms and constraints and its exact Jacobian."""
        count = self.n_variables
        if rate_factors is None:
            rate_factors = (np.zeros(count), np.zeros(count))
        factors = (np.ones(count), np.asarray(rate_factors[0], dtype=np.float64),
                   np.asarray(rate_factors[1], dtype=np.float64))
        self._boundary_terms(residual, data, vector, t, rates, factors)

    def _boundary_terms(self, residual, data, vector, t, rates, factors) -> None:
        """residual (None: skipped) -= int G_k phi; data (None: skipped) += the blocks of -dG_k/dz_l factors[kind][l]
        phi_i phi_j."""
        view, space = self.view, self.space
        count = self.n_variables
        for label, trace, terms in self._boundary_records():
            points, weights = trace.geometry(view)
            shape = points.shape[:2]
            namespace = self._trace_namespace(trace, points, t, vector, rates)
            if residual is not None:
                for k, expression in terms.source.items():
                    trace.residual(residual, view, k, -evaluate(expression, namespace, shape, label))
            if data is None:
                continue
            blocks = None
            for (k, _, l, _, kind), expression in terms.derivatives.items():
                factor = float(factors[_KIND_INDEX[kind]][l])
                if factor == 0.0:
                    continue
                coefficient = -factor * evaluate(expression, namespace, shape, label)
                if blocks is None:
                    blocks = np.zeros((len(trace.entities), trace.values.shape[1], count, trace.values.shape[1],
                                       count))
                blocks[:, :, k, :, l] += np.einsum('kq,qi,qj->kij', coefficient * weights, trace.values,
                                                   trace.values)
            if blocks is not None:
                size = blocks.shape[1] * count
                space.pattern.add_elements(data, trace.dofs, blocks.reshape(len(blocks), size, size))

    def _assemble_mass(self, kind) -> np.ndarray:
        """Pattern data of the derivatives of every term with respect to u_tt (kind 'e_a') or u_t ('d_a') at the
        current state (rates: the current velocity, no acceleration)."""
        space, view = self.space, self.view
        count = self.n_variables
        unit, none = np.ones(count), np.zeros(count)
        factors = (none, none, unit) if kind == 'e_a' else (none, unit, none)
        data = space.pattern.zeros()
        for index, chunk in enumerate(space.chunks):
            geometry = space.geometry(view, index)
            values, gradients = space.interpolate(view, index, self.values)
            namespace = self._chunk_namespace(geometry.points, self.time, values, gradients, chunk)
            self._rate_namespace(namespace, space.interpolate_values(view, index, self.velocity), None)
            _, _, dflux_dvalue, dflux_dgradient, dsource_dvalue, dsource_dgradient = self._form_arrays(
                chunk, namespace, values.shape[:2], factors, False, True)
            if any(array is not None for array in (dflux_dvalue, dflux_dgradient, dsource_dvalue, dsource_dgradient)):
                space.add_jacobian(data, index, space.jacobian_blocks(view, index, dflux_dvalue, dflux_dgradient,
                                                                      dsource_dvalue, dsource_dgradient))
        self._boundary_terms(None, data, self.values, self.time, (self.velocity, None), factors)
        return data

    # --- eigenvalues ---------------------------------------------------------
    def solve_eigenfrequencies(self, n_resonances):
        """As CoefficientFormPDEPhysics, M from the u_tt terms (lambda = omega^2) or the u_t terms (decay rates);
        refused with a weak constraint (singular M), a variable without a rate term, or both rate orders."""
        self._require_space()
        if self.constraints:
            raise ValueError(f'{self.label}: an eigenvalue study cannot take weak constraints (the mass matrix of the '
                             'multiplier is zero): use Dirichlet boundaries')
        if not (self.field_order >= 1).all():
            missing = [variable for variable, order in zip(self.variables, self.field_order) if order == 0]
            raise ValueError(f"{self.label}: an eigenvalue study needs a time-derivative term (ut or utt) of every "
                             f"variable; '{missing[0]}' has none")
        if len(self._mass_kinds) > 1:
            raise ValueError(f'{self.label}: an eigenvalue study takes ut terms or utt terms, not both (a damped or '
                             'mixed-order system is a quadratic eigenvalue problem)')
        return super().solve_eigenfrequencies(n_resonances)

