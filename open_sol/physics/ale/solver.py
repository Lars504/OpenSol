"""MovingMeshPhysics: the moving_mesh solver (ALE mesh displacement) on a triangle (2D) or tetrahedron (3D) mesh. The
nodal P1 displacement d of the window elements smooths prescribed motion into the rest of the mesh:

    laplace:        -div(w grad d_k) = 0 per component k
    pseudo_elastic: -div(w sigma(d)) = 0, sigma of a linear solid with E = 1 and poisson_ratio (2D: plane strain)

with w = (mean element measure / element measure) when stiffening (small elements deform less), else 1. Constraints,
later features winning per unknown: the window's outer boundary (and every node of a PML-ring / shell element) fixed
at 0 by default, prescribed_deformation domains (every node of the selected elements), prescribed_mesh_displacement
boundaries, and mesh_slip outer faces (the normal component fixed at 0, the tangential ones released from the default
hold). Prescribed values are expressions of parameters, x, y (z) (reference node position), t and coupled_x /
coupled_y (/ coupled_z) (the coupled displacement at the node, written by a coupling such as solid_moving_mesh). The
operator is linear and built on the reference mesh, so one factor serves every solve (only the fixed values change).
Consumers (moving_mesh_deformation) read nodal_displacement(); every solve checks the deformed elements and raises on
an inverted one (e.g. a gap closed past pull-in)."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.dissection import expect_order, solved_rows
from ...fem.dofs import lagrange_dofs
from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.mesh import one_sided
from ...fem.mesh3d import span_adjugate
from ...fem.renderer import FEMFieldRenderer
from ...fem.renderer3d import LagrangeSampleRenderer
from ...model.expressions import compile_expression
from .fields import COMPONENT_NAMES, RENDERER_NAME, field_infos, vocabulary

SMOOTHINGS = ('laplace', 'pseudo_elastic')
_BOUNDARY_OWNER = 0   # constraint owner index of the default fixed outer boundary


def _evaluate(expression, namespace, size, label) -> np.ndarray:
    """float64 (size,) of an expression; ValueError naming `label` for non-finite values."""
    values = np.broadcast_to(np.asarray(expression.evaluate(namespace), dtype=np.float64), (size,)).copy()
    if not np.isfinite(values).all():
        raise ValueError(f'{label}: the expression gave non-finite values at {int((~np.isfinite(values)).sum())} '
                         'node(s)')
    return values


def simplex_determinants(points, cells) -> np.ndarray:
    """Signed det of the corner spans (x_k - x_0) of triangles (2 x area) or tetrahedra (6 x volume) (m,)."""
    corners = points[cells]
    spans = corners[:, 1:, :] - corners[:, :1, :]
    if cells.shape[1] == 3:
        return spans[:, 0, 0] * spans[:, 1, 1] - spans[:, 0, 1] * spans[:, 1, 0]
    return np.einsum('mi,mi->m', spans[:, 0], np.cross(spans[:, 1], spans[:, 2]))


def simplex_gradients(points, cells) -> tuple:
    """(signed determinants (m,), barycentric gradients (m, d + 1, d)) of triangles / tetrahedra (closed forms)."""
    corners = points[cells]
    spans = corners[:, 1:, :] - corners[:, :1, :]                  # rows x_k - x_0
    if cells.shape[1] == 3:
        det = spans[:, 0, 0] * spans[:, 1, 1] - spans[:, 0, 1] * spans[:, 1, 0]
        if not (det != 0.0).all():
            raise ValueError('moving_mesh: the mesh has degenerate (zero-area) triangles')
        d1, d2 = spans[:, 0], spans[:, 1]
        g1 = np.stack([d2[:, 1], -d2[:, 0]], axis=1) / det[:, None]
        g2 = np.stack([-d1[:, 1], d1[:, 0]], axis=1) / det[:, None]
        return det, np.stack([-(g1 + g2), g1, g2], axis=1)
    det, adjugate = span_adjugate(spans)   # spans @ adjugate = det I: grad xi_k = column k of adjugate / det
    if not (det != 0.0).all():
        raise ValueError('moving_mesh: the mesh has degenerate (zero-volume) tetrahedra')
    gradients = np.swapaxes(adjugate, 1, 2) / det[:, None, None]  # (m, 3, 3): row k = grad xi_(k+1)
    return det, np.concatenate([-gradients.sum(axis=1, keepdims=True), gradients], axis=1)


class MovingMeshPhysics(PhysicsSolver):
    """Mesh displacement of a fem.domain.TriangleDomain or fem.domain3d.TetrahedronDomain; features add constraints
    and probes before finalize, which assembles the smoothing operator and factorises its free block once."""

    name = 'moving_mesh'

    def __init__(self, domain, smoothing='laplace', poisson_ratio=0.3, stiffening=True, parameters=None,
                 linear_solver=None):
        if smoothing not in SMOOTHINGS:
            raise ValueError(f"moving_mesh: smoothing must be one of {', '.join(SMOOTHINGS)}, got {smoothing!r}")
        if not -1.0 < float(poisson_ratio) < 0.5:
            raise ValueError(f'moving_mesh: poisson_ratio must lie in (-1, 0.5), got {poisson_ratio}')
        if linear_solver is None:
            raise ValueError("moving_mesh: a 'linear' sparse_direct solver runtime is required")
        self.domain = domain
        self.mesh = mesh = domain.mesh
        self.xp = domain.xp
        self.tetrahedral = hasattr(mesh, 'tets')
        self.dimension = 3 if self.tetrahedral else 2
        self.cells = np.asarray(mesh.tets if self.tetrahedral else mesh.triangles, dtype=np.int64)
        self.facets = np.asarray(mesh.faces if self.tetrahedral else mesh.edges, dtype=np.int64)
        self.facet_elements = mesh.face_elements if self.tetrahedral else mesh.edge_elements
        self.nodal_fields, self.element_fields, self.coupled_names = vocabulary(self.dimension)
        self.ratio_field = self.element_fields[0]
        self.field_infos = field_infos(self.dimension)
        self.smoothing = smoothing
        self.poisson_ratio = float(poisson_ratio)
        self.stiffening = bool(stiffening)
        self.parameters = dict(parameters or {})
        self.linear_solver = linear_solver
        self.material_schema = {}
        n_points = mesh.n_points
        self.coupled = np.zeros((n_points, self.dimension))   # coupled displacement per node (set_coupled_displacement)
        self.displacement = np.zeros((n_points, self.dimension))
        self._constraint_inputs = []   # (name, 'domain' | 'boundary' | 'slip', host mask / facets / (facets, component),
        #                                expression texts per component)
        self.probes = []               # (FieldProbe, field name, nodes (k,), weights (k,))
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
        mesh, dimension = self.mesh, self.dimension
        n_points = mesh.n_points
        window = np.asarray(to_host(self.domain.window_elements()), dtype=bool)
        if not window.any():
            raise ValueError(f'{self.label}: no window element')
        self.window = window
        owner = np.full(dimension * n_points, -1, dtype=np.int64)
        # default: the window outline, every node of a ring / shell element and nodes of no window element held at 0;
        # a mesh_slip face's facets do not hold its tangential components (a node on another fixed face still does)
        outline = np.flatnonzero(one_sided(self.facet_elements, window))
        used = np.zeros(n_points, dtype=bool)
        used[self.cells[window].ravel()] = True
        ring_or_unused = ~used
        ring_or_unused[self.cells[~window].ravel()] = True
        slip_facets = [[] for _ in range(dimension)]   # per tangential (freed) component
        for _, kind, where, _ in self._constraint_inputs:
            if kind == 'slip':
                facets, normal_component = where
                for component in range(dimension):
                    if component != normal_component:
                        slip_facets[component].append(facets)
        for component in range(dimension):
            holding = (np.setdiff1d(outline, np.concatenate(slip_facets[component])) if slip_facets[component]
                       else outline)
            held = ring_or_unused.copy()
            held[self.facets[holding].ravel()] = True
            owner[dimension * np.flatnonzero(held) + component] = _BOUNDARY_OWNER
        self.constraints = [('outer boundary', None, None)]   # (name, unknowns, expressions per component)
        for name, kind, where, texts in self._constraint_inputs:
            index = len(self.constraints)
            if kind == 'domain':
                unknowns = self._unknowns(np.unique(self.cells[np.flatnonzero(where & window)].ravel()))
            elif kind == 'boundary':
                unknowns = self._unknowns(np.unique(self.facets[where].ravel()))
            else:   # slip: one component of the face's nodes
                facets, component = where
                unknowns = dimension * np.unique(self.facets[facets].ravel()) + component
            if not len(unknowns):
                raise ValueError(f"{self.label}: constraint '{name}' selects no mesh node")
            owner[unknowns] = index
            expressions = None if kind == 'slip' else tuple(compile_expression(text) for text in texts)
            self.constraints.append((name, unknowns, expressions))
        self.owner = owner
        fixed = owner >= 0
        if fixed.all():
            raise ValueError(f'{self.label}: every mesh node is prescribed: nothing to smooth')
        self.fixed = np.flatnonzero(fixed)
        self.free = np.flatnonzero(~fixed)
        names = set()
        for _, _, expressions in self.constraints[1:]:
            for expression in expressions or ():
                names |= expression.names
        self._time_dependent = 't' in names
        self._reads_coupled = bool(names & set(self.coupled_names))
        self._assemble_and_factor()
        self.reference_det = simplex_determinants(mesh.points, self.cells[window])
        if self.tetrahedral:
            self._nodal_map, self._element_map = lagrange_dofs_3d(mesh, 1), lagrange_dofs_3d(mesh, 0)
        else:
            self._nodal_map, self._element_map = lagrange_dofs(mesh, 1), lagrange_dofs(mesh, 0)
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
        if name not in self.field_infos:
            raise ValueError(f"{self.label} has no state field '{name}'")
        return self._element_map

    def scalars(self) -> dict:
        return {}

    def renderer(self):
        def label():
            return f'solve {self.n_solves}'

        if self.tetrahedral:
            return LagrangeSampleRenderer(self, RENDERER_NAME, self.field_infos, label)
        return FEMFieldRenderer(self, RENDERER_NAME, self.field_infos, label)

    @property
    def label(self) -> str:
        return f"moving_mesh '{self.name}'"

    @property
    def state_revision(self) -> int:
        return self.n_solves

    def work_counters(self) -> dict:
        return dict(self.counters)

    # --- features ----------------------------------------------------------
    def _texts(self, dx, dy, dz) -> tuple:
        """Expression texts per component; a 2D mesh refuses a dz other than '0'."""
        if not self.tetrahedral:
            if str(dz).strip() not in ('', '0'):
                raise ValueError(f'{self.label}: dz = {dz!r} on a triangle mesh (2D has no z displacement)')
            return str(dx), str(dy)
        return str(dx), str(dy), str(dz)

    def add_prescribed_domain(self, name, mask, dx, dy, dz='0') -> None:
        """Every node of the masked elements moves by (dx, dy[, dz]) (expressions)."""
        self._check_open()
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != (self.mesh.n_elements,):
            raise ValueError(f'{self.label}: element mask of {mask.size} values, expected {self.mesh.n_elements}')
        self._constraint_inputs.append((name, 'domain', mask, self._texts(dx, dy, dz)))

    def add_prescribed_boundary(self, name, facets, dx, dy, dz='0') -> None:
        """The nodes of mesh facets (triangles: edges, tetrahedra: faces) move by (dx, dy[, dz]) (expressions)."""
        self._check_open()
        self._constraint_inputs.append((name, 'boundary', np.asarray(facets, dtype=np.int64),
                                        self._texts(dx, dy, dz)))

    def add_slip(self, name, facets, component) -> None:
        """Hold component `component` (0 = x, 1 = y, 2 = z: the normal of an outer face) of the facets' nodes at 0;
        the tangential ones are solved (an earlier constraint on them stays)."""
        self._check_open()
        if component not in range(self.dimension):
            raise ValueError(f'{self.label}: slip component must be 0..{self.dimension - 1}, got {component}')
        self._constraint_inputs.append((name, 'slip', (np.asarray(facets, dtype=np.int64), int(component)), ()))

    def add_probe_node(self, field, node) -> FieldProbe:
        """Record a nodal field (triangles: NODAL_FIELDS) at a mesh node."""
        node = int(node)
        if not 0 <= node < self.mesh.n_points:
            raise ValueError(f'{self.label}: probe node {node} is not a mesh node')
        return self._add_probe(field, np.array([node]), np.ones(1), node)

    def add_probe_at(self, field, point) -> FieldProbe:
        """Record a nodal field (tetrahedra: NODAL_FIELDS_3D) at (x, y, z) [m]: P1 interpolation in its element."""
        if not self.tetrahedral:
            raise ValueError(f'{self.label}: add_probe_at needs a tetrahedron mesh (triangles: add_probe_node)')
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        element = int(elements[0])
        if element < 0:
            raise ValueError(f'{self.label}: probe at {tuple(point)} m lies outside the mesh')
        xi = np.asarray(reference[0], dtype=np.float64)
        weights = np.concatenate([[1.0 - xi.sum()], xi])
        return self._add_probe(field, self.cells[element], weights, element)

    def _add_probe(self, field, nodes, weights, location) -> FieldProbe:
        if field not in self.nodal_fields:
            raise ValueError(f"{self.label}: probe field must be one of {', '.join(self.nodal_fields)}, got {field!r}")
        probe = FieldProbe(int(location), 0, field)
        self.probes.append((probe, field, np.asarray(nodes, dtype=np.int64), np.asarray(weights, dtype=np.float64)))
        return probe

    # --- coupling hooks ------------------------------------------------------
    def set_coupled_displacement(self, *components) -> None:
        """Coupled nodal displacement (n_points,) per component [m] (coupled_x / _y (/ _z) of the expressions); a
        change marks the mesh for a re-solve when an expression reads them."""
        if len(components) != self.dimension:
            raise ValueError(f'{self.label}: {len(components)} coupled displacement components, expected '
                             f'{self.dimension}')
        values = np.stack([np.asarray(to_host(value), dtype=np.float64).reshape(-1) for value in components], axis=1)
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
        """Host float64 (n_points, d) mesh displacement of the last solve (zeros before the first)."""
        return self.displacement

    # --- internals ---------------------------------------------------------
    def _check_open(self) -> None:
        if self._finalized:
            raise RuntimeError(f'{self.label}: feature added after finalize')

    def _unknowns(self, nodes) -> np.ndarray:
        nodes = np.asarray(nodes, dtype=np.int64)
        return (self.dimension * nodes[:, None] + np.arange(self.dimension)[None, :]).ravel()

    def _assemble_and_factor(self) -> None:
        """Smoothing operator (d n_points square, interleaved components) on the window elements; factor of its free
        block, kept with the free-fixed coupling block."""
        from scipy.sparse import coo_matrix

        mesh, dimension = self.mesh, self.dimension
        cells = self.cells[np.flatnonzero(self.window)]
        det, gradients = simplex_gradients(mesh.points, cells)
        measure = np.abs(det) / (2.0 if dimension == 2 else 6.0)
        weight = measure * (measure.mean() / measure if self.stiffening else 1.0)
        identity = np.eye(dimension)
        dots = np.einsum('mak,mbk->mab', gradients, gradients)
        if self.smoothing == 'laplace':
            blocks = np.einsum('mab,ij->maibj', dots, identity)
        else:   # linear solid with E = 1 (2D: plane strain)
            nu = self.poisson_ratio
            lame = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
            shear = 0.5 / (1.0 + nu)
            blocks = (lame * np.einsum('mai,mbj->maibj', gradients, gradients)
                      + shear * np.einsum('maj,mbi->maibj', gradients, gradients)
                      + shear * np.einsum('mab,ij->maibj', dots, identity))
        size = cells.shape[1] * dimension
        blocks = weight[:, None, None] * blocks.reshape(len(cells), size, size)
        local = (dimension * cells[:, :, None] + np.arange(dimension)[None, None, :]).reshape(-1, size)
        rows = np.repeat(local, size, axis=1).ravel()
        cols = np.tile(local, (1, size)).ravel()
        n = dimension * mesh.n_points
        matrix = coo_matrix((blocks.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        free_rows = matrix[self.free]
        self._coupling_block = free_rows[:, self.fixed].tocsr()
        operator = free_rows[:, self.free].tocsr()
        points = lagrange_dofs_3d(mesh, 1) if dimension == 3 else lagrange_dofs(mesh, 1, geometry_order=1)
        expect_order(self.linear_solver, points, solved_rows(n, self.free), components=dimension, elements=self.window)
        try:
            self._factor = self.linear_solver.factorize_host(operator, real=True)
        except RuntimeError as error:
            raise RuntimeError(f'{self.label}: factorisation failed ({error}): a region of free nodes touches no '
                               'prescribed or fixed node (pseudo_elastic: a free rigid motion)') from error
        self.counters['factorizations'] += 1

    def _fixed_values(self, t) -> np.ndarray:
        """Values of the fixed unknowns (self.fixed order) at time t."""
        dimension = self.dimension
        values = np.zeros(dimension * self.mesh.n_points)
        points = self.mesh.points
        for index, (name, unknowns, expressions) in enumerate(self.constraints):
            if index == _BOUNDARY_OWNER or expressions is None:
                continue
            owned = unknowns[self.owner[unknowns] == index]
            for component, expression in enumerate(expressions):
                chosen = owned[owned % dimension == component]
                if not len(chosen):
                    continue
                nodes = chosen // dimension
                namespace = dict(self.parameters)
                namespace['t'] = float(t)
                for axis in range(dimension):
                    namespace[COMPONENT_NAMES[axis]] = points[nodes, axis]
                    namespace[self.coupled_names[axis]] = self.coupled[nodes, axis]
                values[chosen] = _evaluate(expression, namespace, len(chosen),
                                           f"{self.label} constraint '{name}' d{COMPONENT_NAMES[component]}")
        return values[self.fixed]

    def _solve(self, t) -> None:
        fixed_values = self._fixed_values(t)
        rhs = -(self._coupling_block @ fixed_values)
        solved = np.asarray(self._factor.solve_host(rhs), dtype=np.float64).reshape(-1)
        self.counters['linear_solves'] += 1
        if not np.isfinite(solved).all():
            raise RuntimeError(f'{self.label}: the smoothing solve gave non-finite values')
        flat = np.zeros(self.dimension * self.mesh.n_points)
        flat[self.fixed] = fixed_values
        flat[self.free] = solved
        displacement = flat.reshape(-1, self.dimension)
        ratio = self._measure_ratio(displacement)
        self.displacement = displacement
        self.time = t
        self.n_solves += 1
        self._dirty = False
        self._publish(ratio)

    def _measure_ratio(self, displacement) -> np.ndarray:
        """Deformed / reference area (volume) of every window element; RuntimeError when one is inverted or
        collapsed."""
        cells = self.cells[self.window]
        ratio = simplex_determinants(self.mesh.points + displacement, cells) / self.reference_det
        bad = ratio <= 0.0
        if bad.any():
            worst = int(np.argmin(ratio))
            centre = self.mesh.points[cells[worst]].mean(axis=0)
            where = ', '.join(f'{COMPONENT_NAMES[axis]} = {centre[axis]:.4g} m' for axis in range(self.dimension))
            raise RuntimeError(f'{self.label}: {int(bad.sum())} element(s) inverted by the mesh displacement (smallest '
                               f'{self.ratio_field} {ratio[worst]:.3g} near {where}): the prescribed motion is too '
                               'large for this mesh (a closing gap: past pull-in, the structure has no equilibrium)')
        return ratio

    def _publish(self, ratio) -> None:
        """Per-element state: element means of the nodal displacement components, its magnitude and the measure
        ratio."""
        cells = self.cells
        means = self.displacement[cells].mean(axis=1)                          # (n_elements, d)
        magnitude = np.linalg.norm(self.displacement, axis=1)[cells].mean(axis=1)
        full_ratio = np.ones(self.mesh.n_elements)
        full_ratio[self.window] = ratio
        xp = self.xp
        fields = {f'mesh_displacement_{COMPONENT_NAMES[axis]}': xp.asarray(means[:, axis], dtype=DTYPE)
                  for axis in range(self.dimension)}
        fields['mesh_displacement'] = xp.asarray(magnitude, dtype=DTYPE)
        fields[self.ratio_field] = xp.asarray(full_ratio, dtype=DTYPE)
        self.fields = fields
        self._ratio = full_ratio

    def _nodal(self, field) -> np.ndarray:
        if field == 'mesh_displacement':
            return np.linalg.norm(self.displacement, axis=1)
        return self.displacement[:, COMPONENT_NAMES.index(field[-1])]

    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients): the displacement fields nodal P1, the measure ratio per element (the P1 map's
        dofs are the nodes in order on both mesh kinds)."""
        if component in self.nodal_fields:
            if self.tetrahedral:
                return self._nodal_map, self._nodal(component)
            return self._nodal_map, self._nodal(component)[self._nodal_map.global_ids]
        if component in self.element_fields:
            return self._element_map, self._ratio.copy()
        raise KeyError(f"{self.label} has no field '{component}'")

    lagrange_field = fem_field   # tetrahedra (fem.renderer3d.LagrangeSampleRenderer)

    def _record_probes(self, time, replace_same_time=False) -> None:
        for probe, field, nodes, weights in self.probes:
            probe.record_value(np.float32(self._nodal(field)[nodes] @ weights), time, replace_same_time)
