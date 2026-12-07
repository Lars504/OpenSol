"""MovingMeshPhysics: the moving_mesh solver (ALE mesh displacement) on a triangle mesh. The nodal P1 displacement d
of the window elements smooths prescribed motion into the rest of the mesh:

    laplace:        -div(w grad d_k) = 0 per component k
    pseudo_elastic: -div(w sigma(d)) = 0, sigma of a plane-strain solid with E = 1 and poisson_ratio

with w = (mean element area / element area) when stiffening (small elements deform less), else 1. Constraints, later
features winning per unknown: the window's outer boundary (and every node of a PML-ring element) fixed at 0 by default,
prescribed_deformation domains (every node of the selected elements), prescribed_mesh_displacement boundaries, and
mesh_slip outer faces (the normal component fixed at 0, the tangential one released from the default hold). Prescribed values are expressions of parameters, x, y
(reference node position), t and coupled_x / coupled_y (the coupled displacement at the node, written by a coupling
such as solid_moving_mesh). The operator is linear and built on the reference mesh, so one factor serves every solve
(only the fixed values change). Consumers (moving_mesh_deformation) read nodal_displacement(); every solve checks the
deformed elements and raises on an inverted one (e.g. a gap closed past pull-in)."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.dofs import lagrange_dofs
from ...fem.mesh import one_sided
from ...fem.renderer import FEMFieldRenderer
from ...model.expressions import compile_expression
from .fields import COUPLED_NAMES, ELEMENT_FIELDS, FIELD_INFOS, NODAL_FIELDS, RENDERER_NAME

SMOOTHINGS = ('laplace', 'pseudo_elastic')
COMPONENTS = 2
_BOUNDARY_OWNER = 0   # constraint owner index of the default fixed outer boundary


def _evaluate(expression, namespace, size, label) -> np.ndarray:
    """float64 (size,) of an expression; ValueError naming `label` for non-finite values."""
    values = np.broadcast_to(np.asarray(expression.evaluate(namespace), dtype=np.float64), (size,)).copy()
    if not np.isfinite(values).all():
        raise ValueError(f'{label}: the expression gave non-finite values at {int((~np.isfinite(values)).sum())} '
                         'node(s)')
    return values


def _triangle_gradients(points, triangles):
    """(signed doubled areas (m,), barycentric gradients (m, 3, 2)) of triangles on node positions points."""
    corners = points[triangles]
    d1 = corners[:, 1] - corners[:, 0]
    d2 = corners[:, 2] - corners[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    if not (det != 0.0).all():
        raise ValueError('moving_mesh: the mesh has degenerate (zero-area) triangles')
    g1 = np.stack([d2[:, 1], -d2[:, 0]], axis=1) / det[:, None]
    g2 = np.stack([-d1[:, 1], d1[:, 0]], axis=1) / det[:, None]
    return det, np.stack([-(g1 + g2), g1, g2], axis=1)


class MovingMeshPhysics(PhysicsSolver):
    """Mesh displacement of a fem.domain.TriangleDomain; features add constraints and probes before finalize, which
    assembles the smoothing operator and factorises its free block once."""

    name = 'moving_mesh'

    def __init__(self, domain, smoothing='laplace', poisson_ratio=0.3, stiffening=True, parameters=None,
                 linear_solver=None):
        if smoothing not in SMOOTHINGS:
            raise ValueError(f"moving_mesh: smoothing must be one of {', '.join(SMOOTHINGS)}, got {smoothing!r}")
        if not -1.0 < float(poisson_ratio) < 0.5:
            raise ValueError(f'moving_mesh: poisson_ratio must lie in (-1, 0.5), got {poisson_ratio}')
        if linear_solver is None:
            raise ValueError("moving_mesh: a 'linear' sparse_direct solver runtime is required")
        if hasattr(domain.mesh, 'tets'):
            raise ValueError('moving_mesh: triangle meshes only (tetrahedra are not implemented)')
        self.domain = domain
        self.mesh = domain.mesh
        self.xp = domain.xp
        self.smoothing = smoothing
        self.poisson_ratio = float(poisson_ratio)
        self.stiffening = bool(stiffening)
        self.parameters = dict(parameters or {})
        self.linear_solver = linear_solver
        self.material_schema = {}
        n_points = self.mesh.n_points
        self.coupled = np.zeros((n_points, COMPONENTS))   # coupled displacement per node (set_coupled_displacement)
        self.displacement = np.zeros((n_points, COMPONENTS))
        self._constraint_inputs = []   # (name, 'domain' | 'boundary' | 'slip', host mask / edges / (edges, component),
        #                                dx text, dy text)
        self.probes = []               # (FieldProbe, field name, node)
        self.fields = {}
        self.time = 0.0
        self.n_solves = 0
        self.counters = {'factorizations': 0, 'linear_solves': 0}
        self._dirty = True
        self._factor = None
        self._finalized = False

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        self.domain = domain

    def finalize(self) -> None:
        """Constraint owners per unknown, the smoothing operator on the window elements, its free-block factor."""
        if self._finalized:
            return
        mesh = self.mesh
        n_points = mesh.n_points
        window = np.asarray(to_host(self.domain.window_elements()), dtype=bool)
        if not window.any():
            raise ValueError(f'{self.label}: no window element')
        self.window = window
        owner = np.full(COMPONENTS * n_points, -1, dtype=np.int64)
        # default: the window outline, every node of a ring element and nodes of no window element held at 0; a
        # mesh_slip face's edges do not hold its tangential component (a node on another fixed face still does)
        outline = np.flatnonzero(one_sided(mesh.edge_elements, window))
        used = np.zeros(n_points, dtype=bool)
        used[mesh.triangles[window].ravel()] = True
        ring_or_unused = ~used
        ring_or_unused[mesh.triangles[~window].ravel()] = True
        slip_edges = [[], []]   # per tangential (freed) component
        for _, kind, where, _, _ in self._constraint_inputs:
            if kind == 'slip':
                edges, normal_component = where
                slip_edges[1 - normal_component].append(edges)
        for component in range(COMPONENTS):
            holding = (np.setdiff1d(outline, np.concatenate(slip_edges[component])) if slip_edges[component]
                       else outline)
            held = ring_or_unused.copy()
            held[mesh.edges[holding].ravel()] = True
            owner[COMPONENTS * np.flatnonzero(held) + component] = _BOUNDARY_OWNER
        self.constraints = [('outer boundary', None, None, None)]   # (name, unknowns, dx, dy expressions)
        for name, kind, where, dx_text, dy_text in self._constraint_inputs:
            index = len(self.constraints)
            if kind == 'domain':
                nodes = np.unique(mesh.triangles[np.flatnonzero(where & window)].ravel())
                unknowns = self._unknowns(nodes)
            elif kind == 'boundary':
                unknowns = self._unknowns(np.unique(mesh.edges[where].ravel()))
            else:   # slip: one component of the face's nodes
                edges, component = where
                unknowns = COMPONENTS * np.unique(mesh.edges[edges].ravel()) + component
            if not len(unknowns):
                raise ValueError(f"{self.label}: constraint '{name}' selects no mesh node")
            owner[unknowns] = index
            expressions = (None, None) if kind == 'slip' else (compile_expression(dx_text),
                                                                 compile_expression(dy_text))
            self.constraints.append((name, unknowns, *expressions))
        self.owner = owner
        fixed = owner >= 0
        if fixed.all():
            raise ValueError(f'{self.label}: every mesh node is prescribed: nothing to smooth')
        self.fixed = np.flatnonzero(fixed)
        self.free = np.flatnonzero(~fixed)
        names = set()
        for _, _, dx, dy in self.constraints[1:]:
            for expression in (dx, dy):
                if expression is not None:
                    names |= expression.names
        self._time_dependent = 't' in names
        self._reads_coupled = bool(names & set(COUPLED_NAMES))
        self._assemble_and_factor()
        self.reference_det, _ = _triangle_gradients(mesh.points, mesh.triangles[window])
        self._p1 = lagrange_dofs(mesh, 1)
        self._p0 = lagrange_dofs(mesh, 0)
        self._finalized = True
        self._publish(np.ones(int(window.sum())))

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve when the coupled displacement changed (expressions that read it), t changed (expressions of t) or
        at the first call."""
        t = 0.0 if t is None else float(t)
        dirty = self._dirty or self.n_solves == 0 or (self._time_dependent and t != self.time)
        quasi_static_step(t, dt, dirty, lambda: self._solve(t), self._record_probes)

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return dict(self.fields)

    def materials_changed(self, names) -> None:
        """No material arrays."""

    def field_dofs(self, name):
        """P0 DofMap of a state field (every one is per element)."""
        if name not in FIELD_INFOS:
            raise ValueError(f"{self.label} has no state field '{name}'")
        return self._p0

    def scalars(self) -> dict:
        return {}

    def renderer(self):
        return FEMFieldRenderer(self, RENDERER_NAME, FIELD_INFOS, lambda: f'solve {self.n_solves}')

    @property
    def label(self) -> str:
        return f"moving_mesh '{self.name}'"

    @property
    def state_revision(self) -> int:
        return self.n_solves

    def work_counters(self) -> dict:
        return dict(self.counters)

    # --- features ----------------------------------------------------------
    def add_prescribed_domain(self, name, mask, dx, dy) -> None:
        """Every node of the masked elements moves by (dx, dy) (expressions)."""
        self._check_open()
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != (self.mesh.n_elements,):
            raise ValueError(f'{self.label}: element mask of {mask.size} values, expected {self.mesh.n_elements}')
        self._constraint_inputs.append((name, 'domain', mask, str(dx), str(dy)))

    def add_prescribed_boundary(self, name, edges, dx, dy) -> None:
        """The nodes of mesh edges move by (dx, dy) (expressions)."""
        self._check_open()
        self._constraint_inputs.append((name, 'boundary', np.asarray(edges, dtype=np.int64), str(dx), str(dy)))

    def add_slip(self, name, edges, component) -> None:
        """Hold component `component` (0 = x, 1 = y: the normal of an outer face) of the edges' nodes at 0; the
        tangential one is solved (an earlier constraint on it stays)."""
        self._check_open()
        if component not in (0, 1):
            raise ValueError(f'{self.label}: slip component must be 0 or 1, got {component}')
        self._constraint_inputs.append((name, 'slip', (np.asarray(edges, dtype=np.int64), int(component)), '', ''))

    def add_probe_node(self, field, node) -> FieldProbe:
        """Record a nodal field (NODAL_FIELDS) at a mesh node."""
        if field not in NODAL_FIELDS:
            raise ValueError(f"{self.label}: probe field must be one of {', '.join(NODAL_FIELDS)}, got {field!r}")
        node = int(node)
        if not 0 <= node < self.mesh.n_points:
            raise ValueError(f'{self.label}: probe node {node} is not a mesh node')
        probe = FieldProbe(node, 0, field)
        self.probes.append((probe, field, node))
        return probe

    # --- coupling hooks ------------------------------------------------------
    def set_coupled_displacement(self, u_x, u_y) -> None:
        """Coupled nodal displacement (n_points,) per component [m] (coupled_x / coupled_y of the expressions); a
        change marks the mesh for a re-solve when an expression reads them."""
        values = np.stack([np.asarray(to_host(u_x), dtype=np.float64).reshape(-1),
                           np.asarray(to_host(u_y), dtype=np.float64).reshape(-1)], axis=1)
        if values.shape != self.coupled.shape:
            raise ValueError(f'{self.label}: coupled displacement of {values.shape[0]} nodes, expected '
                             f'{self.coupled.shape[0]}')
        if not np.isfinite(values).all():
            raise ValueError(f'{self.label}: the coupled displacement is not finite')
        if not np.array_equal(values, self.coupled):
            self.coupled = values
            if not self._finalized or self._reads_coupled:
                self._dirty = True

    def nodal_displacement(self) -> np.ndarray:
        """Host float64 (n_points, 2) mesh displacement of the last solve (zeros before the first)."""
        return self.displacement

    # --- internals ---------------------------------------------------------
    def _check_open(self) -> None:
        if self._finalized:
            raise RuntimeError(f'{self.label}: feature added after finalize')

    @staticmethod
    def _unknowns(nodes) -> np.ndarray:
        nodes = np.asarray(nodes, dtype=np.int64)
        return (COMPONENTS * nodes[:, None] + np.arange(COMPONENTS)[None, :]).ravel()

    def _assemble_and_factor(self) -> None:
        """Smoothing operator (2 n_points square, interleaved x / y) on the window elements; factor of its free
        block, kept with the free-fixed coupling block."""
        from scipy.sparse import coo_matrix

        mesh = self.mesh
        triangles = mesh.triangles[np.flatnonzero(self.window)].astype(np.int64)
        det, gradients = _triangle_gradients(mesh.points, triangles)
        area = 0.5 * np.abs(det)
        weight = area * (area.mean() / area if self.stiffening else 1.0)
        identity = np.eye(COMPONENTS)
        dots = np.einsum('mak,mbk->mab', gradients, gradients)
        if self.smoothing == 'laplace':
            blocks = np.einsum('mab,ij->maibj', dots, identity)
        else:   # plane-strain solid, E = 1
            nu = self.poisson_ratio
            lame = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
            shear = 0.5 / (1.0 + nu)
            blocks = (lame * np.einsum('mai,mbj->maibj', gradients, gradients)
                      + shear * np.einsum('maj,mbi->maibj', gradients, gradients)
                      + shear * np.einsum('mab,ij->maibj', dots, identity))
        size = 3 * COMPONENTS
        blocks = (weight[:, None, None] * blocks.reshape(len(triangles), size, size))
        local = (COMPONENTS * triangles[:, :, None] + np.arange(COMPONENTS)[None, None, :]).reshape(-1, size)
        rows = np.repeat(local, size, axis=1).ravel()
        cols = np.tile(local, (1, size)).ravel()
        n = COMPONENTS * mesh.n_points
        matrix = coo_matrix((blocks.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        free_rows = matrix[self.free]
        self._coupling_block = free_rows[:, self.fixed].tocsr()
        operator = free_rows[:, self.free].tocsr()
        try:
            self._factor = self.linear_solver.factorize_host(operator, real=True)
        except RuntimeError as error:
            raise RuntimeError(f'{self.label}: factorisation failed ({error}): a region of free nodes touches no '
                               'prescribed or fixed node (pseudo_elastic: a free rigid motion)') from error
        self.counters['factorizations'] += 1

    def _fixed_values(self, t) -> np.ndarray:
        """Values of the fixed unknowns (self.fixed order) at time t."""
        values = np.zeros(COMPONENTS * self.mesh.n_points)
        points = self.mesh.points
        for index, (name, unknowns, dx, dy) in enumerate(self.constraints):
            if index == _BOUNDARY_OWNER or dx is None:
                continue
            owned = unknowns[self.owner[unknowns] == index]
            for component, expression in enumerate((dx, dy)):
                chosen = owned[owned % COMPONENTS == component]
                if not len(chosen):
                    continue
                nodes = chosen // COMPONENTS
                namespace = dict(self.parameters)
                namespace.update(x=points[nodes, 0], y=points[nodes, 1], t=float(t),
                                 coupled_x=self.coupled[nodes, 0], coupled_y=self.coupled[nodes, 1])
                values[chosen] = _evaluate(expression, namespace, len(chosen),
                                           f"{self.label} constraint '{name}' d{'xy'[component]}")
        return values[self.fixed]

    def _solve(self, t) -> None:
        fixed_values = self._fixed_values(t)
        rhs = -(self._coupling_block @ fixed_values)
        solved = np.asarray(self._factor.solve_host(rhs), dtype=np.float64).reshape(-1)
        self.counters['linear_solves'] += 1
        if not np.isfinite(solved).all():
            raise RuntimeError(f'{self.label}: the smoothing solve gave non-finite values')
        flat = np.zeros(COMPONENTS * self.mesh.n_points)
        flat[self.fixed] = fixed_values
        flat[self.free] = solved
        displacement = flat.reshape(-1, COMPONENTS)
        ratio = self._area_ratio(displacement)
        self.displacement = displacement
        self.time = t
        self.n_solves += 1
        self._dirty = False
        self._publish(ratio)

    def _area_ratio(self, displacement) -> np.ndarray:
        """Deformed / reference area of every window element; RuntimeError when one is inverted or collapsed."""
        triangles = self.mesh.triangles[self.window]
        corners = (self.mesh.points + displacement)[triangles]
        d1 = corners[:, 1] - corners[:, 0]
        d2 = corners[:, 2] - corners[:, 0]
        ratio = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / self.reference_det
        bad = ratio <= 0.0
        if bad.any():
            worst = int(np.argmin(ratio))
            centre = self.mesh.points[triangles[worst]].mean(axis=0)
            raise RuntimeError(f'{self.label}: {int(bad.sum())} element(s) inverted by the mesh displacement (smallest '
                               f'area ratio {ratio[worst]:.3g} near x = {centre[0]:.4g} m, y = {centre[1]:.4g} m): the '
                               'prescribed motion is too large for this mesh (a closing gap: past pull-in, the '
                               'structure has no equilibrium)')
        return ratio

    def _publish(self, ratio) -> None:
        """Per-element state: element means of the nodal displacement, its magnitude and the area ratio."""
        n_elements = self.mesh.n_elements
        triangles = self.mesh.triangles
        means = self.displacement[triangles].mean(axis=1)                       # (n_elements, 2)
        magnitude = np.linalg.norm(self.displacement, axis=1)[triangles].mean(axis=1)
        full_ratio = np.ones(n_elements)
        full_ratio[self.window] = ratio
        xp = self.xp
        self.fields = {'mesh_displacement_x': xp.asarray(means[:, 0], dtype=DTYPE),
                       'mesh_displacement_y': xp.asarray(means[:, 1], dtype=DTYPE),
                       'mesh_displacement': xp.asarray(magnitude, dtype=DTYPE),
                       'area_ratio': xp.asarray(full_ratio, dtype=DTYPE)}
        self._ratio = full_ratio

    def _nodal(self, field) -> np.ndarray:
        if field == 'mesh_displacement':
            return np.linalg.norm(self.displacement, axis=1)
        return self.displacement[:, NODAL_FIELDS.index(field)]

    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients): the displacement fields nodal P1, area_ratio per element."""
        if component in NODAL_FIELDS:
            return self._p1, self._nodal(component)[self._p1.global_ids]
        if component in ELEMENT_FIELDS:
            return self._p0, self._ratio.copy()
        raise KeyError(f"{self.label} has no field '{component}'")

    def _record_probes(self, time, replace_same_time=False) -> None:
        for probe, field, node in self.probes:
            probe.record_value(np.float32(self._nodal(field)[node]), time, replace_same_time)
