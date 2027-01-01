"""CoefficientFormPDEPhysics: the coefficient_form_pde solver (equation-based modelling) on a triangle (2D) or
tetrahedron (3D) mesh. N = 1..3 dependent variables (u, v, w) solve

    e_a u_tt + d_a u_t + div(-c grad u - alpha u + gamma) + beta . grad u + a u = f

per equation (coefficients: user expressions per domain feature, physics/pde/coefficients.py) with Dirichlet and flux
(n . (c grad u + alpha u - gamma) = g - q u) boundaries, by Lagrange P1 / P2 elements (fem.coefficient_pde): Newton
with exact structural derivatives and finite-difference derivatives of the coefficients that reference the solution
(Picard: lagged coefficients), stationary or time-dependent (BDF1 / BDF2 for d_a, Newmark average acceleration for
e_a), and linear eigenvalues K x = lambda M x (M from e_a, else d_a). Host numpy assembly; the per-element state is
published on the run backend (float32). A moving mesh (physics/ale through set_mesh_displacement) re-assembles on
the deformed elements; fields render on the reference mesh."""
# Weak residual of equation k (test function phi): int F_k . grad phi + S_k phi - sum over flux boundaries of
# int (g_k - q_k u_k) phi, F_k = C_k grad u_k + alpha_k u_k - gamma_k, S_k = beta_k . grad u_k + a_k u_k - f_k +
# d_k u_k,t + e_k u_k,tt. Newton solves J delta = -R on the free unknowns (Dirichlet unknowns hold their values,
# unknowns of no active element are fixed at 0). A problem whose coefficients reference no solution name is linear:
# one Newton step from any start is exact, and the factor is kept while the Jacobian inputs repeat (_jacobian_key).
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...core.monitors import FieldProbe
from ...core.solver_base import ONE_LONG_STEP, PhysicsSolver, quasi_static_step
from ...fem.coefficient_pde import BoundaryTrace, CoefficientSpace, DeformedMesh
from ...fem.dissection import expect_order, solved_rows
from ...fem.elements import lagrange_basis, physical_gradients
from ...fem.renderer import FEMFieldRenderer
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_lagrange_3d
from ...model.expressions import compile_expression
from .coefficients import (AXES, COUPLED_SLOTS, MATRIX_COEFFICIENTS, TIME_COEFFICIENTS, VARIABLE_NAMES,
                           compile_coefficients, evaluate, evaluate_with_derivatives, gradient_names, is_zero,
                           solution_names, time_derivative_names)
from .renderer import RENDERER_NAME, pde_field_infos

TIME_MODES = ('stationary', 'transient')
TIME_SCHEMES = ('bdf2', 'bdf1')
NONLINEAR_METHODS = ('newton', 'picard')
_ZERO_PIVOT_TEXT = ('the system is singular: some region has neither a Dirichlet boundary, a flux boundary with q > '
                    '0 nor an absorption a > 0 (the solution is not unique), or a coefficient vanishes there')


@dataclass(frozen=True)
class PDEEigenvalue:
    """One eigenpair: eigenvalue lambda (complex), its kind ('e_a': lambda = omega^2, 'd_a': a decay rate) and the
    host mode vector (interleaved unknowns, real part scaled to a peak of 1)."""
    value: complex
    kind: str
    vector: np.ndarray
    q_factor = None   # eigenvalues of any operator, no resonances (solver_hooks.EigenfrequencySolver)

    @property
    def frequency(self) -> float:
        """sqrt(Re lambda) / 2 pi [Hz] of an e_a eigenvalue (NaN for d_a or Re lambda < 0)."""
        if self.kind != 'e_a' or self.value.real < 0.0:
            return math.nan
        return math.sqrt(self.value.real) / (2.0 * math.pi)

    def text(self) -> str:
        """Snapshot label after 'resonance k: '."""
        value = (f'lambda = {self.value.real:.8g}' if abs(self.value.imag) <= 1e-12 * max(abs(self.value), 1e-300)
                 else f'lambda = {self.value.real:.8g} {self.value.imag:+.4g}j')
        frequency = self.frequency
        return value + ('' if math.isnan(frequency) else f', f = {frequency:.6g} Hz')


@dataclass(frozen=True, eq=False)
class PDEEigenSolve:
    """Eigenvalues nearest the shift first and the solve info (shift, kind, symmetric, applications, warnings)."""
    resonances: list
    info: dict

    def summary(self) -> str:
        info = self.info
        found = ', '.join(f'{resonance.value.real:.6g}' for resonance in self.resonances[:6])
        return (f"{len(self.resonances)} eigenvalue(s) of K x = lambda M x (M from {info['kind']}) near "
                f"{info['shift']:.6g}: {found}")

    def solver_summary(self) -> str:
        info = self.info
        return (f"{info['unknowns']:,} unknowns "
                f"({'symmetric shift-invert Lanczos' if info['symmetric'] else 'shift-invert Arnoldi'}, "
                f"{info['applications']} operator applications)")


def _release(factor) -> None:
    release = getattr(factor, 'release', None)
    if release is not None:
        release()


class CoefficientFormPDEPhysics(PhysicsSolver):
    """Coefficient-form PDE of n_variables fields on a fem.domain.TriangleDomain or fem.domain3d.TetrahedronDomain.
    Features add coefficients / Dirichlet / flux / initial values / probes before finalize, which builds the space
    on the elements some coefficients feature covers (window elements only)."""

    name = 'pde'
    type_name = 'coefficient_form_pde'   # physics type of messages and labels (FormPDEPhysics: per instance)
    renderer_name = RENDERER_NAME
    long_step = ONE_LONG_STEP   # BDF / Newmark steps are implicit
    variable_time_step = True

    def __init__(self, domain, n_variables=1, order=2, *, time_mode='stationary', time_step=math.inf,
                 time_scheme='bdf2', nonlinear_method='newton', tolerance=1e-8, max_iterations=25, damping=1.0,
                 eigen_shift=0.0, parameters=None, linear_solver=None, eigen_solver=None):
        kind = self.type_name
        if not 1 <= int(n_variables) <= len(VARIABLE_NAMES):
            raise ValueError(f'{kind}: n_variables must be 1..{len(VARIABLE_NAMES)}, got {n_variables}')
        if time_mode not in TIME_MODES or time_scheme not in TIME_SCHEMES or nonlinear_method not in NONLINEAR_METHODS:
            raise ValueError(f'{kind}: bad time_mode {time_mode!r}, time_scheme {time_scheme!r} or '
                             f'nonlinear_method {nonlinear_method!r}')
        if time_mode == 'transient' and not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{kind}: a transient time_mode needs a finite time_step > 0, got {time_step}')
        if linear_solver is None:
            raise ValueError(f"{kind}: a 'linear' sparse_direct solver runtime is required")
        self.domain = domain
        self.mesh = domain.mesh
        self.xp = domain.xp
        self.tetrahedral = hasattr(self.mesh, 'tets')
        self.dimension = 3 if self.tetrahedral else 2
        self.n_variables = int(n_variables)
        self.order = int(order)
        self.time_mode = time_mode
        self.time_step = float(time_step)
        self.time_scheme = time_scheme
        self.nonlinear_method = nonlinear_method
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.damping = float(damping)
        self.eigen_shift = float(eigen_shift)
        self.parameters = dict(parameters or {})
        self.linear_solver = linear_solver
        self.eigen_solver = eigen_solver
        self.variables = VARIABLE_NAMES[:self.n_variables]
        self.solution_names = solution_names(self.n_variables, self.dimension)
        self.material_schema = {}
        n_elements = self.mesh.n_elements
        self.coupled = {slot: np.zeros(n_elements) for slot in COUPLED_SLOTS}
        self.slot_names = COUPLED_SLOTS
        # feature inputs (finalize converts them)
        self._coefficient_inputs = []   # (name, equation, host element mask, {coefficient: text})
        self._dirichlet_inputs = []     # (name, equation, entities, value text)
        self._flux_inputs = []          # (name, equation, entities, g text, q text)
        self._initial_inputs = []       # (equation, host element mask, u0 text, ut0 text)
        self.probes = []                # (FieldProbe, variable index, kind 'dof' | 'point', location)
        self.runtime_warnings = []
        self.space = None
        self.fields = {}
        self.view = self.mesh           # mesh view of the current geometry (DeformedMesh when moved)
        self.displacement = None        # host (n_points, d) mesh displacement or None
        self._geometry_revision = 0
        self._step_displacement = None  # host (n_points, d) displacement the last transient step assembled on
        self._mesh_velocity = None      # host (n_points, d) ALE mesh velocity of the current transient step, or None
        self._mesh_velocity_revision = 0
        self.time = 0.0
        self.n_solves = 0
        self.counters = {'newton_iterations': 0, 'jacobian_assemblies': 0, 'residual_assemblies': 0,
                         'factorizations': 0, 'linear_solves': 0, 'time_steps': 0, 'eigen_solves': 0}
        self._dirty = True
        self._coupled_revision = 0
        self._factor = None
        self._jacobian_key_value = None  # _jacobian_key() of the held factor
        self.eigen_solve = None
        self.selected_resonance = None
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        self.domain = domain

    def finalize(self) -> None:
        """Build the space on the covered elements, compile the features, fix the free set and the sparse pattern,
        apply the initial values and publish them."""
        if self.space is not None:
            return
        covered = self._covered_elements()
        space = self.space = CoefficientSpace(self.mesh, self.order, covered, self.n_variables)
        self._compile_domain(covered)
        self._compile_boundaries()
        self._classify()
        n = space.n_unknowns
        self.values = np.zeros(n)
        self.velocity = np.zeros(n)        # u_t of the last step (Newmark / output)
        self.acceleration = None           # Newmark a_n (None until the initial acceleration is solved)
        self._previous = None              # BDF2: u_(n-1)
        self._last_dt = None
        self._apply_initial_values()
        free = self.free = self._free_unknowns()
        if not free.any():
            raise ValueError(f'{self.label}: every unknown is fixed by a Dirichlet boundary')
        space.build_pattern(free)
        for runtime in (self.linear_solver, self.eigen_solver):
            expect_order(runtime, space.full, solved_rows(n, free), components=space.n_fields, elements=space.active)
        self._set_dirichlet_values(0.0)
        self.fields = {}
        self._publish()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Stationary: a solve whenever an input changed (coupled sources, geometry, time-dependent expressions);
        transient (time_dependent study, finite dt): one implicit step over [t, t + dt]."""
        t = 0.0 if t is None else float(t)
        transient = self.time_mode == 'transient' and dt is not None and math.isfinite(dt)
        if not transient:
            dirty = self._dirty or self.n_solves == 0 or (self._time_dependent and t != self.time)
            quasi_static_step(t, dt, dirty, lambda: self._stationary_solve(t), self._record_probes)
            return
        if not dt > 0.0:
            raise ValueError(f'{self.label}: transient step needs dt > 0, got {dt}')
        self._transient_step(t, float(dt))
        self._record_probes(self.time, False)

    def dt_limit(self) -> float:
        return self.time_step if self.time_mode == 'transient' else math.inf

    def state(self) -> dict:
        fields = dict(self.fields)
        for slot in COUPLED_SLOTS:
            fields[slot] = self.xp.asarray(self.coupled[slot], dtype=DTYPE)
        return fields

    def inject_source(self, name: str, array) -> None:
        if name not in COUPLED_SLOTS:
            raise ValueError(f"{self.label} accepts sources {', '.join(COUPLED_SLOTS)}; got '{name}'")
        values = np.asarray(to_host(array), dtype=np.float64).reshape(-1)
        if values.shape != (self.mesh.n_elements,):
            raise ValueError(f"{self.label}: source '{name}' has {values.size} values, expected one per element "
                             f'({self.mesh.n_elements})')
        if not np.array_equal(values, self.coupled[name]):
            self.coupled[name] = values
            self._coupled_revision += 1
            self._dirty = True

    def materials_changed(self, names) -> None:
        """No material arrays: the coefficients are expressions."""

    def field_dofs(self, name):
        """P0 DofMap of a state field or source slot (the transfer contract: every one is per element)."""
        if name not in self.state() and name not in COUPLED_SLOTS:
            raise ValueError(f"{self.label} has no state field or source slot '{name}'")
        return self.space.element_map

    def scalars(self) -> dict:
        return {}

    def renderer(self):
        infos = pde_field_infos(self.n_variables, self.dimension)
        label = (lambda: f't = {self.time:.6g} s') if self.time_mode == 'transient' else (
            lambda: f'solve {self.n_solves}')
        if self.tetrahedral:
            return LagrangeSampleRenderer(self, self.renderer_name, infos, label)
        return FEMFieldRenderer(self, self.renderer_name, infos, label)

    @property
    def label(self) -> str:
        return f"{self.type_name} '{self.name}'"

    @property
    def state_revision(self) -> int:
        return self.n_solves

    def work_counters(self) -> dict:
        """Cumulative counts (summary.json solvers): Newton iterations, assemblies, factorisations, solves, steps."""
        return dict(self.counters)

    # --- features ----------------------------------------------------------
    def add_coefficients(self, name, equation, mask, texts) -> None:
        """Coefficients {name: expression text} of equation `equation` (0-based) on the masked elements (later
        features win where they overlap)."""
        self._check_open('coefficients')
        self._coefficient_inputs.append((name, self._equation(equation), self._mask(mask), dict(texts)))

    def add_dirichlet(self, name, equation, entities, value) -> None:
        """u_equation = value (expression of x, y, z, t, parameters) on boundary entities (triangles: mesh edges,
        tetrahedra: mesh faces); later features win on shared dofs."""
        self._check_open('Dirichlet')
        self._dirichlet_inputs.append((name, self._equation(equation), np.asarray(entities, dtype=np.int64),
                                       str(value)))

    def add_flux(self, name, equation, entities, g, q) -> None:
        """n . (c grad u + alpha u - gamma) = g - q u on boundary entities (g, q: expressions of x, y, z, t,
        parameters and the dependent variables' values)."""
        self._check_open('flux')
        self._flux_inputs.append((name, self._equation(equation), np.asarray(entities, dtype=np.int64), str(g),
                                  str(q)))

    def add_initial_values(self, equation, mask, value, rate) -> None:
        """u(t = 0) = value and u_t(t = 0) = rate (expressions of x, y, z, parameters) on the masked elements' dofs
        (also the start of a nonlinear stationary solve)."""
        self._check_open('initial values')
        self._initial_inputs.append((self._equation(equation), self._mask(mask), str(value), str(rate)))

    def add_probe_node(self, variable, node) -> FieldProbe:
        """Record variable `variable` (0-based) at a mesh node (2D point objects)."""
        node = int(node)
        if not 0 <= node < self.mesh.n_points:
            raise ValueError(f'{self.label}: probe node {node} is not a mesh node')
        probe = FieldProbe(node, 0, self.variables[self._equation(variable)])
        self.probes.append((probe, int(variable), 'node', node))
        return probe

    def add_probe_at(self, variable, point) -> FieldProbe:
        """Record variable `variable` at (x, y, z) [m] (tetrahedra), evaluated in its element."""
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        if elements[0] < 0:
            raise ValueError(f'{self.label}: probe at {tuple(point)} m lies outside the mesh')
        probe = FieldProbe(int(elements[0]), 0, self.variables[self._equation(variable)])
        self.probes.append((probe, int(variable), 'point', (int(elements[0]), np.array(reference[0]))))
        return probe

    # --- moving mesh (physics/ale) ---------------------------------------------
    def set_mesh_displacement(self, displacement) -> None:
        """Nodal mesh displacement (n_points, d) [m] of the ALE mesh this physics lives on (None / zeros: the
        reference mesh): the next solve assembles on the deformed elements and boundaries."""
        if displacement is None:
            if self.displacement is None:
                return
            self.displacement, self.view = None, self.mesh
        else:
            displacement = np.asarray(to_host(displacement), dtype=np.float64)
            if displacement.shape != self.mesh.points.shape:
                raise ValueError(f'{self.label}: mesh displacement of shape {displacement.shape}, expected '
                                 f'{self.mesh.points.shape}')
            if self.displacement is not None and np.array_equal(displacement, self.displacement):
                return
            self.displacement = displacement.copy()
            self.view = DeformedMesh(self.mesh, self.displacement)
        self._geometry_revision += 1
        self._dirty = True

    def deformed_points(self) -> np.ndarray:
        """Host (n_points, d) node positions of the current geometry."""
        return self.view.points

    def boundary_field(self, edges, variable=0) -> tuple:
        """(edges (k,) sorted unique, points (k, q, 2), weights (k, q), unit normals (k, q, 2) pointing out of the
        solved elements, values (k, q), gradients (k, q, 2)) of variable `variable` on mesh edges of the solved
        domain's boundary, on the current (deformed) geometry, from the adjacent solved element (triangles only;
        Maxwell-stress couplings)."""
        if self.tetrahedral:
            raise ValueError(f'{self.label}: boundary_field needs a triangle mesh')
        self._require_space()
        space, mesh = self.space, self.mesh
        trace = BoundaryTrace(space, edges)   # unique, sorted edges
        pairs = mesh.edge_elements[trace.entities]
        inside = np.where(pairs >= 0, space.active[np.maximum(pairs, 0)], False)
        if not (inside.sum(axis=1) == 1).all():
            raise ValueError(f'{self.label}: boundary_field edges must have exactly one solved element beside them '
                             f'({int((inside.sum(axis=1) != 1).sum())} do not)')
        owner = np.where(inside[:, 0], pairs[:, 0], pairs[:, 1])
        points, weights = trace.geometry(self.view)
        normals = trace.normals(self.view).copy()
        corners = self.view.points[mesh.triangles[owner]]                     # (k, 3, 2)
        centroid = corners.mean(axis=1)
        outward = np.einsum('kqd,kqd->kq', normals, points - centroid[:, None, :]) >= 0.0
        normals[~outward] *= -1.0
        values = trace.values_at(self.values, variable)
        gradients = self._element_gradients_at(owner, points, variable)
        return trace.entities, points, weights, normals, values, gradients

    # --- internals: setup --------------------------------------------------------
    def _check_open(self, what) -> None:
        if self.space is not None:
            raise RuntimeError(f'{self.label}: {what} added after finalize')

    def _equation(self, equation) -> int:
        equation = int(equation)
        if not 0 <= equation < self.n_variables:
            raise ValueError(f'{self.label}: equation / variable {equation + 1} is not one of 1..{self.n_variables}')
        return equation

    def _mask(self, mask) -> np.ndarray:
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != (self.mesh.n_elements,):
            raise ValueError(f'{self.label}: element mask of {mask.size} entries, expected {self.mesh.n_elements}')
        return mask

    def _require_space(self) -> None:
        if self.space is None:
            raise RuntimeError(f'{self.label}: not finalized')

    def _covered_elements(self) -> np.ndarray:
        """Bool per element: the solved domain (window elements of the coefficients features); every equation must
        have coefficients on all of it."""
        label = self.label
        if not self._coefficient_inputs:
            raise ValueError(f'{label}: no coefficients feature (add one per equation on the domains to solve)')
        window = np.asarray(to_host(self.domain.window_elements()), dtype=bool)
        covered = np.zeros(self.mesh.n_elements, dtype=bool)
        per_equation = [np.zeros(self.mesh.n_elements, dtype=bool) for _ in range(self.n_variables)]
        for name, equation, mask, _ in self._coefficient_inputs:
            per_equation[equation] |= mask & window
            covered |= mask & window
        for equation, mask in enumerate(per_equation):
            if not np.array_equal(mask, covered):
                raise ValueError(f"{label}: equation {equation + 1} ({self.variables[equation]}) has coefficients on "
                                 f'{int(mask.sum())} of the {int(covered.sum())} solved elements; every equation '
                                 'needs coefficients on the same domains')
        if not covered.any():
            raise ValueError(f'{label}: the coefficients features cover no window element')
        return covered

    def _compile_domain(self, covered) -> None:
        """Domain terms of the space's elements: the coefficient sets (positions into space.elements)."""
        space = self.space
        self.coefficient_sets = []
        for name, equation, mask, texts in self._coefficient_inputs:
            positions = np.searchsorted(space.elements, np.flatnonzero(mask & covered))
            self.coefficient_sets.append(compile_coefficients(name, equation, positions, texts, self.dimension))
        self._warn_storage_without_diffusion([
            (one.equation, one.positions, 'd_a' in one.expressions,
             any(name == 'c' or name.startswith('c_') for name in one.expressions)) for one in self.coefficient_sets])

    def _warn_storage_without_diffusion(self, sets) -> None:
        """Runtime warning for a transient equation with a first time derivative and no diffusion on a part of its
        domains beside one with diffusion: the consistent mass matrix asks int d_a phi du/dt = 0 of the nodes there,
        which move against their neighbours. sets: [(equation, element positions, has u_t, has diffusion)]."""
        if self.time_mode != 'transient':
            return
        for equation in range(self.n_variables):
            stores, diffuses = (np.zeros(len(self.space.elements), dtype=bool) for _ in range(2))
            for own, positions, has_rate, has_diffusion in sets:
                if own == equation:
                    stores[positions] |= has_rate
                    diffuses[positions] |= has_diffusion
            idle = stores & ~diffuses
            if idle.any() and diffuses.any():
                self.runtime_warnings.append(
                    f'{self.label}: equation {equation + 1} ({self.variables[equation]}) has a first time derivative '
                    f'but no diffusion on {int(idle.sum())} elements beside elements with diffusion: near their common '
                    f'boundary {self.variables[equation]} leaves the range of its data there (up to half of the change '
                    'beside it, with the opposite sign). Leave those domains out of the equation, or give them a small '
                    'diffusion coefficient, d_a h^2 / (6 time_step) or more with h the element size and d_a the '
                    'coefficient of the time derivative')

    def _free_unknowns(self) -> np.ndarray:
        """Bool per unknown: the unknowns of active dofs not fixed by a Dirichlet boundary (after the initial
        values)."""
        free = np.repeat(self.space.active_dofs, self.n_variables)
        free[self._fixed_unknowns] = False
        return free

    def _compile_boundaries(self) -> None:
        space = self.space
        full = space.full
        fixed_value_owner = np.full(space.n_unknowns, -1, dtype=np.int64)
        self.dirichlet = []
        for index, (name, equation, entities, text) in enumerate(self._dirichlet_inputs):
            dofs = full.face_dofs(entities) if self.tetrahedral else full.edge_dofs(entities)
            dofs = dofs[space.active_dofs[dofs]]
            if not len(dofs):
                raise ValueError(f"{self.label}: Dirichlet boundary '{name}' touches no solved element")
            unknowns = space.unknowns(dofs, equation)
            fixed_value_owner[unknowns] = index   # later features win
            self.dirichlet.append((name, equation, dofs, compile_expression(text)))
        self._fixed_unknowns = np.flatnonzero(fixed_value_owner >= 0)
        self._fixed_owner = fixed_value_owner
        self.fluxes = []
        for name, equation, entities, g_text, q_text in self._flux_inputs:
            if self.tetrahedral:
                pairs = self.mesh.face_elements[entities]
            else:
                pairs = self.mesh.edge_elements[entities]
            touching = (np.where(pairs >= 0, space.active[np.maximum(pairs, 0)], False)).any(axis=1)
            entities = entities[touching]
            if not len(entities):
                raise ValueError(f"{self.label}: flux boundary '{name}' touches no solved element")
            g = None if _blank_or_zero(g_text) else compile_expression(g_text)
            q = None if _blank_or_zero(q_text) else compile_expression(q_text)
            self.fluxes.append((name, equation, BoundaryTrace(space, entities), g, q))

    def _classify(self) -> None:
        """Time order per field, nonlinear and time / coupling dependences of the matrix and the residual."""
        count = self.n_variables
        self.field_order = np.zeros(count, dtype=np.int64)
        self._mass_kinds = set()   # 'd_a' / 'e_a' present (an eigenvalue study takes one kind)
        matrix_names, all_names = set(), set()
        for coefficient_set in self.coefficient_sets:
            for coefficient, expression in coefficient_set.expressions.items():
                if coefficient == 'e_a':
                    self.field_order[coefficient_set.equation] = 2
                elif coefficient == 'd_a':
                    self.field_order[coefficient_set.equation] = max(self.field_order[coefficient_set.equation], 1)
                if coefficient in TIME_COEFFICIENTS:
                    self._mass_kinds.add(coefficient)
                all_names |= expression.names
                if coefficient in MATRIX_COEFFICIENTS:
                    matrix_names |= expression.names
        boundary_names = set()
        for _, _, _, g, q in self.fluxes:
            for expression in (g, q):
                if expression is not None:
                    boundary_names |= expression.names
            if q is not None:   # q u enters the Jacobian
                matrix_names |= q.names
        solution = set(self.solution_names)
        self.nonlinear = bool((all_names | boundary_names) & solution)
        self._matrix_time = 't' in matrix_names
        self._matrix_coupled = bool(matrix_names & set(COUPLED_SLOTS))
        self._time_dependent = 't' in (all_names | boundary_names) or any(
            't' in expression.names for _, _, _, expression in self.dirichlet)
        coordinates = set(AXES[:self.dimension])
        self._dirichlet_moves = any(expression.names & coordinates for _, _, _, expression in self.dirichlet)
        unknown_field = np.tile(np.arange(count), self.space.n_dofs)
        self._unknown_order = self.field_order[unknown_field]

    def _namespace(self, points, t) -> dict:
        namespace = dict(self.parameters)
        for axis in range(self.dimension):
            namespace[AXES[axis]] = points[..., axis]
        namespace['t'] = float(t)
        return namespace

    def _apply_initial_values(self) -> None:
        space = self.space
        points = space.dof_points(self.view)
        for equation, mask, value_text, rate_text in self._initial_inputs:
            dofs = np.unique(space.full.element_dofs[np.flatnonzero(mask & space.active)].ravel())
            if not len(dofs):
                continue
            namespace = self._namespace(points[dofs], 0.0)
            unknowns = space.unknowns(dofs, equation)
            for text, target in ((value_text, self.values), (rate_text, self.velocity)):
                if not _blank_or_zero(text):
                    target[unknowns] = evaluate(compile_expression(text), namespace, (len(dofs),),
                                                f'{self.label} initial values')

    def _set_dirichlet_values(self, t) -> None:
        if not self.dirichlet:
            return
        points = self.space.dof_points(self.view)
        for index, (_, equation, dofs, expression) in enumerate(self.dirichlet):
            unknowns = self.space.unknowns(dofs, equation)
            owned = self._fixed_owner[unknowns] == index
            namespace = self._namespace(points[dofs[owned]], t)
            self.values[unknowns[owned]] = evaluate(expression, namespace, (int(owned.sum()),),
                                                    f'{self.label} Dirichlet')

    # --- internals: assembly -------------------------------------------------------
    def _scales(self) -> dict:
        """Finite-difference scale per solution name: the RMS of each variable over the solved dofs (1 when zero),
        gradients that scale over the window's largest side."""
        space = self.space
        values = self.values.reshape(space.n_dofs, self.n_variables)[space.active_dofs]
        bounds = np.ptp(self.mesh.points, axis=0)
        length = float(bounds.max()) if bounds.size else 1.0
        scales = {}
        for name, (variable, axis) in self.solution_names.items():
            rms = float(np.sqrt(np.mean(values[:, variable] ** 2))) if len(values) else 0.0
            scale = rms if rms > 0.0 else 1.0
            scales[name] = scale if axis < 0 else scale / length
        return scales

    def _assemble(self, vector, t, rates, rate_factors, jacobian, derivatives):
        """(residual (n_unknowns,), Jacobian pattern data or None) at the interleaved vector, time t, rates (u_t,
        u_tt vectors or None) and rate_factors (du_t/du, du_tt/du per field: (N,), (N,)); derivatives: the
        finite-difference coefficient derivatives (Newton) or none (Picard)."""
        space, view = self.space, self.view
        residual = np.zeros(space.n_unknowns)
        data = space.pattern.zeros() if jacobian else None
        scales = self._scales() if derivatives else {}
        # ALE (a mesh moving during a transient run): u_t at a fixed point = u_t at a fixed node - w . grad u, w the
        # nodal mesh velocity (P1 at the quadrature points); the _domain_terms hook applies it to its rate terms
        mesh_velocity = self._mesh_velocity if rates is not None else None
        if mesh_velocity is not None:
            cells = self.mesh.tets if self.tetrahedral else self.mesh.triangles
            reference = space.reference_points
            p1_basis = np.concatenate([1.0 - reference.sum(axis=1, keepdims=True), reference], axis=1)   # (q, d + 1)
        for index, chunk in enumerate(space.chunks):
            geometry = space.geometry(view, index)
            values, gradients = space.interpolate(view, index, vector)
            u_t = u_tt = None
            if rates is not None:
                u_t = space.interpolate_values(view, index, rates[0])
                u_tt = space.interpolate_values(view, index, rates[1])
            namespace = self._chunk_namespace(geometry.points, t, values, gradients, chunk)
            convection = None if mesh_velocity is None else np.einsum(
                'qn,mnd->mqd', p1_basis, mesh_velocity[cells[space.elements[chunk]]])   # (m, q, d)
            flux, source, dflux_dvalue, dflux_dgradient, dsource_dvalue, dsource_dgradient = self._domain_terms(
                chunk, namespace, values, gradients, u_t, u_tt, rate_factors, scales, jacobian, derivatives,
                convection)
            space.scatter_vector(residual, index, space.residual_blocks(view, index, flux, source))
            if jacobian:
                space.add_jacobian(data, index, space.jacobian_blocks(view, index, dflux_dvalue, dflux_dgradient,
                                                                      dsource_dvalue, dsource_dgradient))
        self._assemble_fluxes(residual, data, vector, t, scales if derivatives else None, rates, rate_factors)
        self.counters['residual_assemblies'] += 1
        if jacobian:
            self.counters['jacobian_assemblies'] += 1
        return residual, data

    def _chunk_namespace(self, points, t, values, gradients, chunk) -> dict:
        """Expression namespace of a chunk's quadrature points: parameters, coordinates, t, the variables and their
        gradients (m, q) and the coupled slots (m, 1)."""
        namespace = self._namespace(points, t)
        for variable, name in enumerate(self.variables):
            namespace[name] = values[:, :, variable]
            for axis, gradient_name in enumerate(gradient_names(name, self.dimension)):
                namespace[gradient_name] = gradients[:, :, variable, axis]
        elements = self.space.elements[chunk]
        for slot in COUPLED_SLOTS:
            namespace[slot] = self.coupled[slot][elements][:, None]
        return namespace

    def _domain_terms(self, chunk, namespace, values, gradients, u_t, u_tt, rate_factors, scales, jacobian,
                      derivatives, convection=None) -> tuple:
        """(flux (m, q, N, d), source (m, q, N), dflux_dvalue, dflux_dgradient, dsource_dvalue, dsource_dgradient;
        the derivatives None without jacobian) of one chunk (CoefficientSpace.residual_blocks / jacobian_blocks
        inputs): the coefficient sets, later sets overwriting earlier ones where they overlap. convection: the ALE
        mesh velocity w (m, q, d) at the quadrature points (transient step on a moving mesh) or None; the d_a term
        then takes the rate at a fixed point u_t - w . grad u (e_a refuses mesh motion)."""
        count, dimension = self.n_variables, self.dimension
        m, q = values.shape[:2]
        first, second = rate_factors
        flux = np.zeros((m, q, count, dimension))
        source = np.zeros((m, q, count))
        dflux_dvalue = np.zeros((m, q, count, count, dimension)) if jacobian else None
        dflux_dgradient = np.zeros((m, q, count, count, dimension, dimension)) if jacobian else None
        dsource_dvalue = np.zeros((m, q, count, count)) if jacobian else None
        dsource_dgradient = np.zeros((m, q, count, count, dimension)) if jacobian else None
        start, stop = int(chunk[0]), int(chunk[-1]) + 1
        for coefficient_set in self.coefficient_sets:
            positions = coefficient_set.positions
            low, high = np.searchsorted(positions, (start, stop))
            if low == high:
                continue
            rows = positions[low:high] - start
            local = {name: (value[rows] if np.ndim(value) else value) for name, value in namespace.items()}
            k = coefficient_set.equation
            coefficients, slopes = evaluate_with_derivatives(
                coefficient_set.expressions, local, (len(rows), q), scales,
                f"{self.label} coefficients '{coefficient_set.name}'", derivatives=derivatives and jacobian)
            terms = _equation_terms(coefficients, dimension, len(rows), q)
            grad_k = gradients[rows, :, k, :]
            value_k = values[rows, :, k]
            flux[rows, :, k, :] = (np.einsum('rqab,rqb->rqa', terms['C'], grad_k) + terms['alpha'] * value_k[..., None]
                                   - terms['gamma'])
            s = np.einsum('rqa,rqa->rq', terms['beta'], grad_k) + terms['a'] * value_k - terms['f']
            rate_k = None if u_t is None else u_t[rows, :, k]
            if convection is not None:   # ALE: the rate at a fixed point (d_a terms only)
                rate_k = rate_k - np.einsum('rqa,rqa->rq', convection[rows], grad_k)
            if u_t is not None:
                s = s + terms['d_a'] * rate_k + terms['e_a'] * u_tt[rows, :, k]
            source[rows, :, k] = s
            if not jacobian:
                continue
            dflux_dgradient[rows, :, k, k] = terms['C']
            dflux_dvalue[rows, :, k, k] = terms['alpha']
            dsource_dgradient[rows, :, k, k] = terms['beta']
            if convection is not None:
                d_a = np.broadcast_to(terms['d_a'], (len(rows), q))
                dsource_dgradient[rows, :, k, k] -= d_a[..., None] * convection[rows]
            dsource_dvalue[rows, :, k, k] = terms['a'] + terms['d_a'] * first[k] + terms['e_a'] * second[k]
            for coefficient, per_name in slopes.items():
                for solution_name, slope in per_name.items():
                    variable, axis = self.solution_names[solution_name]
                    flux_term, source_term = _slope_terms(coefficient, slope, grad_k, value_k, rate_k,
                                                          None if u_tt is None else u_tt[rows, :, k], dimension,
                                                          coefficients)
                    if axis < 0:
                        if flux_term is not None:
                            dflux_dvalue[rows, :, k, variable] += flux_term
                        if source_term is not None:
                            dsource_dvalue[rows, :, k, variable] += source_term
                    else:
                        if flux_term is not None:
                            dflux_dgradient[rows, :, k, variable, :, axis] += flux_term
                        if source_term is not None:
                            dsource_dgradient[rows, :, k, variable, axis] += source_term
        return flux, source, dflux_dvalue, dflux_dgradient, dsource_dvalue, dsource_dgradient

    def _assemble_fluxes(self, residual, data, vector, t, scales, rates=None, rate_factors=None) -> None:
        """Residual -int (g - q u) phi and its Jacobian int (q - dg/du_l + u dq/du_l) phi phi of the flux
        boundaries (rates and rate_factors: the boundary terms of FormPDEPhysics read them)."""
        view = self.view
        for name, equation, trace, g, q in self.fluxes:
            points, _ = trace.geometry(view)
            namespace = self._namespace(points, t)
            traces = [trace.values_at(vector, variable) for variable in range(self.n_variables)]
            for variable, variable_name in enumerate(self.variables):
                namespace[variable_name] = traces[variable]
            shape = points.shape[:2]
            expressions = {key: value for key, value in (('g', g), ('q', q)) if value is not None}
            value_scales = None if scales is None else {key: scales[key] for key in self.variables}
            coefficients, slopes = evaluate_with_derivatives(
                expressions, namespace, shape, value_scales or {}, f"{self.label} flux '{name}'",
                derivatives=scales is not None and data is not None)
            g_value = coefficients.get('g', 0.0)
            q_value = coefficients.get('q', 0.0)
            own = traces[equation]
            trace.residual(residual, view, equation, -(g_value - q_value * own) * np.ones(shape))
            if data is None:
                continue
            if 'q' in coefficients:
                dofs, blocks = trace.jacobian_blocks(view, equation, equation, np.broadcast_to(q_value, shape))
                self.space.pattern.add_elements(data, dofs, blocks)
            for variable, variable_name in enumerate(self.variables):
                g_slope = slopes.get('g', {}).get(variable_name)
                q_slope = slopes.get('q', {}).get(variable_name)
                if g_slope is None and q_slope is None:
                    continue
                slope = np.zeros(shape)
                if g_slope is not None:
                    slope -= g_slope
                if q_slope is not None:
                    slope += own * q_slope
                dofs, blocks = trace.jacobian_blocks(view, equation, variable, slope)
                self.space.pattern.add_elements(data, dofs, blocks)

    def _assemble_mass(self, kind) -> np.ndarray:
        """Pattern data of int coefficient phi_i phi_j per field, coefficient = e_a or d_a at the current state."""
        space, view = self.space, self.view
        count = self.n_variables
        data = space.pattern.zeros()
        for index, chunk in enumerate(space.chunks):
            geometry = space.geometry(view, index)
            m, q = geometry.weights.shape
            values, gradients = space.interpolate(view, index, self.values)
            namespace = self._chunk_namespace(geometry.points, self.time, values, gradients, chunk)
            coefficient = np.zeros((m, q, count, count))
            start, stop = int(chunk[0]), int(chunk[-1]) + 1
            for coefficient_set in self.coefficient_sets:
                expression = coefficient_set.expressions.get(kind)
                if expression is None:
                    continue
                positions = coefficient_set.positions
                low, high = np.searchsorted(positions, (start, stop))
                if low == high:
                    continue
                rows = positions[low:high] - start
                local = {name: (value[rows] if np.ndim(value) else value) for name, value in namespace.items()}
                k = coefficient_set.equation
                coefficient[rows, :, k, k] = evaluate(expression, local, (len(rows), q), f'{self.label} {kind}')
            space.add_jacobian(data, index, space.jacobian_blocks(view, index, None, None, coefficient, None))
        return data

    # --- internals: solves ---------------------------------------------------------
    def _jacobian_key(self, rate_factors):
        """Inputs of a linear problem's Jacobian: geometry, mesh velocity, rate factors, t / coupled revision when
        coefficients of the matrix read them."""
        return (self._geometry_revision, self._mesh_velocity_revision, tuple(rate_factors[0]), tuple(rate_factors[1]),
                self.time if self._matrix_time else None, self._coupled_revision if self._matrix_coupled else None)

    def _newton(self, t, rate_function) -> int:
        """Solve R(u) = 0 on the free unknowns from the current values (Dirichlet values set): Newton / Picard
        iterations, one for a linear problem; rate_function(values) -> (rates or None, rate_factors). Returns the
        iterations; RuntimeError without convergence."""
        free = self.free
        derivatives = self.nonlinear and self.nonlinear_method == 'newton'
        for iteration in range(1, self.max_iterations + 1):
            rates, factors = rate_function(self.values)
            key = None if self.nonlinear else self._jacobian_key(factors)
            reuse = key is not None and key == self._jacobian_key_value and self._factor is not None
            residual, data = self._assemble(self.values, t, rates, factors, jacobian=not reuse,
                                            derivatives=derivatives)
            if not reuse:
                matrix = self.space.pattern.reduced(data)
                previous, self._factor = self._factor, None
                try:
                    self._factor = self.linear_solver.factorize_host(matrix, real=True, previous=previous)
                except RuntimeError as error:
                    raise RuntimeError(f'{self.label}: factorisation failed ({error}); {_ZERO_PIVOT_TEXT}') from error
                self.counters['factorizations'] += 1
                self._jacobian_key_value = key
            delta = -np.asarray(self._factor.solve_host(residual[free]), dtype=np.float64).reshape(-1)
            self.counters['linear_solves'] += 1
            self.counters['newton_iterations'] += 1
            if not np.isfinite(delta).all():
                raise RuntimeError(f'{self.label}: the linear solve gave non-finite values; {_ZERO_PIVOT_TEXT}')
            step = delta if not self.nonlinear else self.damping * delta
            self.values[free] += step
            if not self.nonlinear:
                return iteration
            size = float(np.abs(self.values[free]).max())
            if float(np.abs(step).max()) <= self.tolerance * size or size == 0.0 and not delta.any():
                return iteration
        raise RuntimeError(f'{self.label}: {self.nonlinear_method} did not converge in {self.max_iterations} '
                           f'iterations at t = {t:.6g} s (raise max_iterations, lower damping, give initial values '
                           'near the solution, or check that the problem has a solution)')

    def _stationary_solve(self, t) -> None:
        self.time = float(t)
        self._set_dirichlet_values(t)
        count = self.n_variables
        zeros = (np.zeros(count), np.zeros(count))
        self._newton(t, lambda values: (None, zeros))
        self.velocity[...] = 0.0
        self.n_solves += 1
        self._dirty = False
        self._publish()

    def _transient_step(self, t, dt) -> None:
        """One step from the values at t to t + dt: BDF1 / BDF2 on first-order fields, Newmark average acceleration
        on second-order ones (initial acceleration from the equation at the first step)."""
        orders = self._unknown_order
        first_mask, second_mask = orders == 1, orders == 2
        self._update_mesh_velocity(t, second_mask)
        old = self.values.copy()
        if second_mask.any() and self.acceleration is None:
            self.acceleration = self._initial_acceleration(t, second_mask)
        bdf2 = (self.time_scheme == 'bdf2' and self._previous is not None and self._last_dt is not None
                and abs(dt - self._last_dt) <= 1e-12 * dt)
        previous = self._previous
        velocity, acceleration = self.velocity, self.acceleration
        first_factor = np.where(self.field_order == 1, 1.5 / dt if bdf2 else 1.0 / dt, 0.0)
        first_factor = np.where(self.field_order == 2, 2.0 / dt, first_factor)
        second_factor = np.where(self.field_order == 2, 4.0 / dt ** 2, 0.0)

        def rates(values):
            u_t = np.zeros_like(values)
            u_tt = np.zeros_like(values)
            if first_mask.any():
                if bdf2:
                    u_t[first_mask] = (3.0 * values[first_mask] - 4.0 * old[first_mask] + previous[first_mask]) / (
                        2.0 * dt)
                else:
                    u_t[first_mask] = (values[first_mask] - old[first_mask]) / dt
            if second_mask.any():
                new_acceleration = (4.0 / dt ** 2 * (values[second_mask] - old[second_mask] - dt * velocity[second_mask])
                                    - acceleration[second_mask])
                u_tt[second_mask] = new_acceleration
                u_t[second_mask] = velocity[second_mask] + 0.5 * dt * (acceleration[second_mask] + new_acceleration)
            return (u_t, u_tt), (first_factor, second_factor)

        t_new = t + dt
        self.time = t_new
        self._set_dirichlet_values(t_new)
        self._newton(t_new, rates)
        (u_t, u_tt), _ = rates(self.values)
        self._previous = old
        self._last_dt = dt
        self.velocity = u_t
        if second_mask.any():
            self.acceleration = u_tt
        self.n_solves += 1
        self.counters['time_steps'] += 1
        self._dirty = False
        self._publish()

    def _update_mesh_velocity(self, t, second_mask) -> None:
        """ALE mesh velocity of this transient step: w = (d - d_last) / dt_last per node, d the displacement this step
        assembles on and d_last the one of the previous step (backward difference: first order in time, and the
        geometry lags the mesh by the coupling's step); None at the first step and while the mesh stands still. The
        Newmark (e_a) fields take no ALE term: a moving mesh with one is refused."""
        current = self.displacement
        last = self._step_displacement
        velocity = None
        if self._last_dt is not None and (current is not None or last is not None):
            if current is None:
                change = -last
            elif last is None:
                change = current
            else:
                change = current - last
            if change.any():
                velocity = change / self._last_dt
        self._step_displacement = current   # never mutated: set_mesh_displacement stores a new copy
        if velocity is not None and second_mask.any():
            raise RuntimeError(f'{self.label}: the mesh moves at t = {t:.6g} s but an equation has e_a (second order '
                               'in time): the moving-mesh (ALE) velocity term is implemented for d_a equations only')
        if velocity is not None or self._mesh_velocity is not None:
            self._mesh_velocity_revision += 1
        self._mesh_velocity = velocity

    def _initial_acceleration(self, t, second_mask) -> np.ndarray:
        """a_0 of the second-order fields: M a_0 = -R(u_0, u_t = v_0, u_tt = 0) on their free unknowns (0 on fixed
        ones and on other fields)."""
        count = self.n_variables
        zeros = np.zeros(self.space.n_unknowns)
        residual, _ = self._assemble(self.values, t, (self.velocity, zeros), (np.zeros(count), np.zeros(count)),
                                     jacobian=False, derivatives=False)
        mass = self.space.pattern.reduced(self._assemble_mass('e_a'))
        free = self.free
        rows = np.flatnonzero(second_mask[free])
        subsystem = mass[rows][:, rows].tocsr()
        factor = self.linear_solver.factorize_host(subsystem, real=True)
        try:
            solved = np.asarray(factor.solve_host(-residual[free][rows]), dtype=np.float64).reshape(-1)
        finally:
            _release(factor)
        self.counters['factorizations'] += 1
        acceleration = np.zeros(self.space.n_unknowns)
        free_ids = np.flatnonzero(free)
        acceleration[free_ids[rows]] = solved
        return acceleration

    # --- eigenvalues (solver_hooks.EigenfrequencySolver) -------------------------
    def solve_eigenfrequencies(self, n_resonances):
        """The n eigenvalues of K x = lambda M x nearest eigen_shift: K the Jacobian at the current state without
        time terms (sources play no part in a linear problem), M from e_a (lambda = omega^2) when any equation has
        one, else d_a; Dirichlet unknowns removed (homogeneous). Symmetric K: shift-invert Lanczos, else Arnoldi."""
        self._require_space()
        if self.eigen_solver is None:
            raise ValueError(f"{self.label}: the eigenvalue study needs the 'eigen' solver role")
        kind = 'e_a' if (self.field_order == 2).any() else 'd_a'
        if not (self.field_order >= 1).all():
            raise ValueError(f'{self.label}: an eigenvalue study needs d_a or e_a on every equation (the mass M)')
        if len(self._mass_kinds) > 1:
            raise ValueError(f'{self.label}: an eigenvalue study takes d_a or e_a terms, not both (a damped or '
                             'mixed-order system is a quadratic eigenvalue problem): remove the d_a terms for '
                             'eigenfrequencies omega^2, or the e_a terms for decay rates')
        count = self.n_variables
        zeros = np.zeros(count)
        _, stiffness_data = self._assemble(self.values, self.time, None, (zeros, zeros), jacobian=True,
                                           derivatives=self.nonlinear and self.nonlinear_method == 'newton')
        mass_data = self._assemble_mass(kind)
        pattern = self.space.pattern
        stiffness = pattern.reduced(stiffness_data)
        mass = pattern.reduced(mass_data)
        n_free = stiffness.shape[0]
        wanted = int(n_resonances)
        if wanted >= n_free - 1:
            raise ValueError(f'{self.label}: {wanted} eigenvalues asked of only {n_free} free unknowns')
        scale = float(abs(stiffness).max()) or 1.0
        symmetric = float(abs(stiffness - stiffness.T).max()) <= 1e-10 * scale
        shift = self.eigen_shift
        warnings = []
        if symmetric:
            eigenvalues, vectors, applications, converged, factor = self.eigen_solver.eigsh_shifted(
                stiffness, mass, shift, wanted)
            _release(factor)
            eigenvalues = np.asarray(eigenvalues, dtype=np.complex128)
        else:
            operator = pattern.reduced(stiffness_data - shift * mass_data)
            factor = self.eigen_solver.factorize_host(operator, real=True)
            try:
                def matvec(vector):
                    product = mass @ vector
                    real = np.asarray(factor.solve_host(np.ascontiguousarray(product.real)), dtype=np.float64)
                    if np.iscomplexobj(product):
                        imaginary = np.asarray(factor.solve_host(np.ascontiguousarray(product.imag)),
                                               dtype=np.float64)
                        return real.reshape(-1) + 1j * imaginary.reshape(-1)
                    return real.reshape(-1)

                sizes = 1.0
                if count > 1:   # variables in units of their own: searched at one size
                    from ...solvers.arpack_shift_invert import field_sizes
                    sizes = field_sizes(matvec, np.flatnonzero(self.free) % count,
                                        np.random.default_rng(0).standard_normal(n_free))
                theta, vectors, applications, converged = self.eigen_solver.eigs(
                    lambda vector: matvec(sizes * vector) / sizes, n_free, wanted, real=True)
                vectors = np.reshape(sizes, (-1, 1)) * vectors
                applications += 2 if count > 1 else 0
            finally:
                _release(factor)
            theta = np.asarray(theta, dtype=np.complex128)
            nonzero = np.abs(theta) > 0.0
            eigenvalues = np.full(len(theta), np.inf + 0j)
            eigenvalues[nonzero] = shift + 1.0 / theta[nonzero]
        self.counters['eigen_solves'] += 1
        self.counters['factorizations'] += 1
        if not converged:
            warnings.append(f'the search converged {len(eigenvalues)} of {wanted} eigenvalues near {shift:.6g}; modes '
                            'may be missing')
        order = np.argsort(np.abs(eigenvalues - shift), kind='stable')
        resonances = []
        free_ids = np.flatnonzero(self.free)
        for index in order:
            if not np.isfinite(eigenvalues[index]):
                continue
            mode = np.asarray(vectors)[:, index]
            mode = mode.real if np.abs(mode.real).max() >= np.abs(mode.imag).max() else mode.imag
            peak = np.abs(mode).max()
            full = np.zeros(self.space.n_unknowns)
            full[free_ids] = mode / peak if peak > 0.0 else mode
            resonances.append(PDEEigenvalue(complex(eigenvalues[index]), kind, full))
        self.eigen_solve = PDEEigenSolve(resonances, {'kind': kind, 'symmetric': symmetric, 'shift': shift,
                                                      'unknowns': n_free, 'applications': int(applications),
                                                      'warnings': warnings})
        self.selected_resonance = None
        if resonances:
            self.select_resonance(1)
        return self.eigen_solve

    def select_resonance(self, number) -> None:
        """Show eigenmode `number` (1-based) as the solution fields."""
        if self.eigen_solve is None:
            raise ValueError(f'{self.label}: no eigenvalue solve yet')
        resonances = self.eigen_solve.resonances
        number = int(number)
        if not 1 <= number <= len(resonances):
            raise ValueError(f'{self.label}: eigenmode {number} of {len(resonances)}')
        self.values = resonances[number - 1].vector.copy()
        self.velocity = np.zeros_like(self.values)
        self.selected_resonance = number
        self.n_solves += 1
        self._publish()

    # --- snapshots (solver_hooks.SolutionStateSolver) ----------------------------
    def solution_state(self, materials=False) -> dict:
        return {'values': self.values.copy(), 'velocity': self.velocity.copy(), 'time': self.time}

    def restore_solution(self, state) -> None:
        self.values = state['values'].copy()
        self.velocity = state['velocity'].copy()
        self.time = state['time']
        self._publish()

    # --- output ----------------------------------------------------------------
    def _publish(self) -> None:
        """Per-element state: element means of every variable, its gradient and its rate."""
        space, view = self.space, self.view
        count, dimension = self.n_variables, self.dimension
        n_elements = self.mesh.n_elements
        means = np.zeros((n_elements, count))
        gradient_means = np.zeros((n_elements, count, dimension))
        rate_means = np.zeros((n_elements, count))
        for index, chunk in enumerate(space.chunks):
            geometry = space.geometry(view, index)
            weights = geometry.weights
            measure = weights.sum(axis=1)
            values, gradients = space.interpolate(view, index, self.values)
            rates = space.interpolate_values(view, index, self.velocity)
            elements = space.elements[chunk]
            means[elements] = np.einsum('mq,mqk->mk', weights, values) / measure[:, None]
            gradient_means[elements] = np.einsum('mq,mqka->mka', weights, gradients) / measure[:, None, None]
            rate_means[elements] = np.einsum('mq,mqk->mk', weights, rates) / measure[:, None]
        xp = self.xp
        fields = {}
        rate_names = time_derivative_names(count)
        for variable, name in enumerate(self.variables):
            fields[name] = xp.asarray(means[:, variable], dtype=DTYPE)
            for axis, gradient_name in enumerate(gradient_names(name, dimension)):
                fields[gradient_name] = xp.asarray(gradient_means[:, variable, axis], dtype=DTYPE)
            fields[rate_names[variable]] = xp.asarray(rate_means[:, variable], dtype=DTYPE)
        self._element_values = {'means': means, 'gradients': gradient_means, 'rates': rate_means}
        self.fields = fields

    def _component(self, component) -> tuple:
        """('nodal', field, vector) or ('element', per-element host values) of a renderer component."""
        if component in self.variables:
            return 'nodal', self.variables.index(component), self.values
        rate_names = time_derivative_names(self.n_variables)
        if component in rate_names:
            return 'nodal', rate_names.index(component), self.velocity
        if component in COUPLED_SLOTS:
            return 'element', self.coupled[component]
        for variable, name in enumerate(self.variables):
            names = gradient_names(name, self.dimension)
            if component in names:
                return 'element', self._element_values['gradients'][:, variable, names.index(component)]
        raise KeyError(f"{self.label} has no field '{component}'")

    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients) of a renderer component (triangles): variables and rates nodal, the rest
        per element."""
        found = self._component(component)
        if found[0] == 'nodal':
            return self.space.full, found[2][found[1]::self.n_variables].copy()
        return self.space.element_map, np.asarray(found[1], dtype=np.float64)

    lagrange_field = fem_field   # tetrahedra (fem.renderer3d.LagrangeSampleRenderer)

    def field_elements(self, component) -> np.ndarray:
        """Bool per element: the elements the equations hold in (FieldData.active_triangles)."""
        return self.space.active

    def _record_probes(self, time, replace_same_time=False) -> None:
        space = self.space
        for probe, variable, kind, location in self.probes:
            if kind == 'node':
                dof = np.searchsorted(space.full.global_ids, location) if not self.tetrahedral else location
                value = self.values[space.unknowns(dof, variable)]
            else:
                element, reference = location
                coefficients = self.values[variable::self.n_variables]
                value, _ = evaluate_lagrange_3d(space.full, coefficients, np.array([element]), reference[None, :],
                                                gradients=False)
                value = value[0]
            probe.record_value(np.float32(value), time, replace_same_time)

    def _element_gradients_at(self, elements, points, variable) -> np.ndarray:
        """grad of variable at physical points (k, q, 2) inside their triangles `elements` (k,) on the current
        geometry (affine map of the element's corners; P2 isoparametric elements: their straight-sided map)."""
        corners = self.view.points[self.mesh.triangles[elements]]
        jacobian = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=2)   # (k, 2, 2)
        inverse = np.linalg.inv(jacobian)
        reference = np.einsum('kab,kqb->kqa', inverse, points - corners[:, None, 0, :])
        _, reference_gradients = lagrange_basis(self.order, reference)                # (k, q, n, 2)
        gradients = physical_gradients(reference_gradients, inverse[:, None, :, :])  # (k, q, n, 2)
        dofs = self.space.full.element_dofs[elements]
        local = self.values[self.space.unknowns(dofs, variable)]                     # (k, n)
        return np.einsum('kqna,kn->kqa', gradients, local)


def _blank_or_zero(text) -> bool:
    return is_zero(text)


def _equation_terms(coefficients, dimension, rows, points) -> dict:
    """Per-point arrays of one equation's coefficients: C (r, q, d, d), alpha / gamma / beta (r, q, d), a, f, d_a,
    e_a (r, q); unset ones zero, c_ab components over the isotropic c."""
    shape = (rows, points)
    zero = np.zeros(shape)
    tensor = np.zeros(shape + (dimension, dimension))
    isotropic = coefficients.get('c')
    for axis in range(dimension):
        diagonal = coefficients.get(f'c_{AXES[axis]}{AXES[axis]}', isotropic)
        if diagonal is not None:
            tensor[..., axis, axis] = diagonal
    for first in range(dimension):
        for second in range(first + 1, dimension):
            cross = coefficients.get(f'c_{AXES[first]}{AXES[second]}')
            if cross is not None:
                tensor[..., first, second] = cross
                tensor[..., second, first] = cross
    terms = {'C': tensor}
    for name in ('alpha', 'gamma', 'beta'):
        vector = np.zeros(shape + (dimension,))
        for axis in range(dimension):
            component = coefficients.get(f'{name}_{AXES[axis]}')
            if component is not None:
                vector[..., axis] = component
        terms[name] = vector
    for name in ('a', 'f', 'd_a', 'e_a'):
        terms[name] = coefficients.get(name, zero)
    return terms


def _slope_terms(coefficient, slope, gradient, value, rate, second_rate, dimension, present) -> tuple:
    """(dF contribution (r, q, d) or None, dS contribution (r, q) or None) of d coefficient / dz = slope (r, q):
    the coefficient's factor in F_k / S_k times the slope; present: the set's coefficients (an isotropic c acts on
    the diagonal axes no c_aa overrides)."""
    if coefficient == 'c':
        flux = np.zeros(slope.shape + (dimension,))
        for axis in range(dimension):
            if f'c_{AXES[axis]}{AXES[axis]}' not in present:
                flux[..., axis] = slope * gradient[..., axis]
        return flux, None
    if coefficient.startswith('c_'):
        first, second = AXES.index(coefficient[2]), AXES.index(coefficient[3])
        flux = np.zeros(slope.shape + (dimension,))
        flux[..., first] += slope * gradient[..., second]
        if first != second:
            flux[..., second] += slope * gradient[..., first]
        return flux, None
    if coefficient.startswith('alpha_') or coefficient.startswith('gamma_'):
        flux = np.zeros(slope.shape + (dimension,))
        axis = AXES.index(coefficient[-1])
        flux[..., axis] = slope * value if coefficient.startswith('alpha_') else -slope
        return flux, None
    if coefficient.startswith('beta_'):
        return None, slope * gradient[..., AXES.index(coefficient[-1])]
    if coefficient == 'a':
        return None, slope * value
    if coefficient == 'f':
        return None, -slope
    if coefficient == 'd_a':
        return None, None if rate is None else slope * rate
    if coefficient == 'e_a':
        return None, None if second_rate is None else slope * second_rate
    raise ValueError(f'coefficient_form_pde: unknown coefficient {coefficient!r}')
