"""2D magnetostatics on a triangle mesh: MagneticFEMPhysics, Lagrange P1 / P2 A
(planar A_z, axisymmetric A_phi) on the window elements over system_fem.MagneticFEMSystem; the MagneticPhysics feature
API (faces, held regions, external field, BEM exterior, sources, stranded coils, B-H tables, probes), scalars and the
field names.
State arrays are per element (D12: A at the centroid, B / H / w_mag element means); display fields by fem_field (A
nodal, B / H averaged to the nodes; numbers at outlines by fem.outline_fields). Saturation by exact-tangent Newton
(nonlinear_method 'newton')."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host, write_host_into
from ...core.constants import DTYPE, FACES, MU0, TRIANGLE_MESH
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.dofs import on_elements
from ...fem.indicators import CHUNK_ITEMS, add_edge_terms, edge_sides, lagrange_at
from ...fem.mesher import window_inset
from ...fem.outline_fields import OutlineFieldsMixin
from ...fem.renderer import FEMFieldRenderer
from .magnet_law import MAGNET_ARRAYS, MAGNET_COERCIVITY, MAGNET_KNEE_WIDTH, MAGNET_SATURATION, magnet_law_from_arrays
from .materials import (MAGNETIC_SCHEMA, MAGNETIZATION_SCALE_ARRAY, PERMEABILITY_ARRAYS, REMANENCE_ARRAYS,
                        SATURATION_ARRAY)
from .mirror_totals import MirrorTotals, element_touched_faces
from .renderer import MAGNETIC_FIELD_INFOS
from .saturation import (TRIANGLE_NONLINEAR_METHODS, bh_curve, refuse_curve_conflicts, saturation_curve_terms,
                         tabulated_curve_terms)
from .solver import REMEDY_TEXT
from .system_fem import MagneticFEMSystem
from .thin_layers import ThinGap, gap_matrix, window_edge_sides

DISCRETIZATIONS = {'quadratic': 2, 'linear': 1}   # setting discretization -> Lagrange order
ELEMENT_FIELDS = ('A', 'B_x', 'B_y', 'B_abs', 'H_x', 'H_y', 'w_mag', 'J_coupled', 'J_applied')
NODAL_FIELDS = ('B_x', 'B_y', 'H_x', 'H_y')
# inductance_matrix: largest relative asymmetry of the unscaled matrix b_i . K^-1 b_j taken as round-off of a double /
# single precision solve (backward-stable factor: ~eps x cond(K) in the worst case, cond ~ mu contrast / h^2)
RECIPROCITY_ROUNDOFF = 1e-6
RECIPROCITY_SINGLE = 1e-3
NET_CURRENT_TOLERANCE = 1e-6   # BEM exterior: |net current| / int |J| dA above the float32 densities' round-off


@dataclass(eq=False)
class FEMCoilRegion:
    """Runtime object of a stranded coil on triangles: host bool window elements, turns, current [A] (> 0 along +z /
    +phi; the live value: MagneticFEMPhysics.set_coil_current changes it, nothing else may), cross-section area [m^2]
    (the r-z area when axisymmetric) and mirror_factor (2 per model mirror plane it reaches: its image joins it in
    series)."""
    name: str
    elements: object
    turns: int
    current: float
    area: float
    mirror_factor: float = 1.0


class ElementFields:
    """Per-element float32 arrays (n_elements,) named `names` on the domain's array module (the state() fields; the
    coupling transforms read them as on the tensor field classes)."""

    def __init__(self, names, n_elements, xp):
        for name in names:
            setattr(self, name, xp.zeros(int(n_elements), dtype=DTYPE))


def _host(array) -> np.ndarray:
    return np.asarray(to_host(array), dtype=np.float64)


class TriangleMagneticBase(OutlineFieldsMixin, MirrorTotals, PhysicsSolver):
    """What MagneticFEMPhysics and MagneticACFEMPhysics share on a triangle mesh: faces, node probes, element masks,
    the current-density slot, the axisymmetric ring and the mirror-plane factors (MirrorTotals); subclasses set
    type_label, _probe_component, `system`, `fields` (J_coupled), `_axisymmetric` and the hooks of OutlineFieldsMixin
    (_own_node_values in place of element_node_values)."""

    name = 'magnetic'
    coordinate_grids = ('cartesian',)
    conformal_locator = None     # moot on triangles: the elements follow the drawn outlines
    _probe_component = 'A'
    _element_field_names = ()    # ElementFields attributes (subclass)
    _rendered_materials = ()     # MaterialGrid arrays among the renderer fields (subclass)
    bem_faces = frozenset()      # window faces of a BEM exterior (a subclass with set_bem_exterior sets them)

    def _label(self):
        return f"{self.type_label} '{self.name}'"

    # --- one-sided reads at outlines (fem.outline_fields) ---
    @property
    def mesh(self):
        return self.domain.mesh

    def _empty_elements(self) -> np.ndarray:
        """Bool (n_elements,) held elements (no field) and an infinite-element layer (its mapped fields are none of the
        drawn points and stay out of the values beside it)."""
        empty = self.system.held_elements()
        return empty if self.system.infinite is None else empty | self.system.infinite.layer

    def element_node_values(self, elements) -> dict:
        """_own_node_values(window elements) -> {component: (k, n_local)}; the PML ring keeps its node values."""
        window = self.system.window_elements[elements]
        result = {}
        for name, own in self._own_node_values(elements[window]).items():
            dofs, coefficients = self.fem_field(name)
            result[name] = np.array(coefficients[dofs.element_dofs[elements]], dtype=np.float64)
            result[name][window] = own
        return result

    # --- snapshot solutions (solver_hooks.SolutionStateSolver; the subclass adds its nodal state) ---
    def solution_state(self, materials=False) -> dict:
        """Host copies of the per-element fields; materials: _rendered_materials."""
        state = {'fields': host_copies(self._element_arrays())}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def restore_solution(self, state) -> None:
        write_host_copies(self._element_arrays(), state['fields'])
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])

    def _element_arrays(self) -> dict:
        return {name: getattr(self.fields, name) for name in self._element_field_names}

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in self._rendered_materials}

    def inject_source(self, name: str, array) -> None:
        if name != 'current_density':
            raise ValueError(f"{self._label()} accepts source 'current_density'; got '{name}'")
        values = self.xp.asarray(array, dtype=DTYPE).reshape(-1)
        if values.size != self.fields.J_coupled.size:
            raise ValueError(f"{self._label()}: source 'current_density' needs one value per element "
                             f'({self.fields.J_coupled.size}), got {values.size}')
        self.xp.copyto(self.fields.J_coupled, values)
        self._source_dirty = True

    def set_conformal_boundaries(self, locator) -> None:
        """solver_defaults.conformal_boundaries: nothing to do (the mesh conforms to the drawn outlines)."""

    @property
    def axisymmetric(self) -> bool:
        return self._axisymmetric

    @property
    def ring_angle(self) -> float:
        return 2.0 * math.pi

    def set_face_bc(self, face: str, bc) -> None:
        """Dirichlet A = 0 (magnetic insulation) or Neumann 0 (symmetry) on an outer face's window edge; axisymmetric
        x_lo is the axis (A_phi = 0) and cannot be changed; a periodic face (add_periodic_condition) neither."""
        if face not in FACES:
            raise ValueError(f'unknown face {face!r}; expected one of {FACES}')
        if self._axisymmetric and face == 'x_lo':
            raise ValueError(f'{self._label()}: x_lo is the symmetry axis in axisymmetric geometry (A_phi = 0 there); '
                             'its condition is fixed')
        if bc.value != 0.0 or bc.kind not in ('dirichlet', 'neumann'):
            raise ValueError(f'{self._label()}: a face takes dirichlet 0 (insulation) or neumann 0 (symmetry) on a '
                             f'triangle mesh, got {bc.kind} {bc.value!r}')
        self.system.set_face(face, 'dirichlet' if bc.kind == 'dirichlet' else 'natural')

    def set_infinite_elements(self, mask, kind: str, center, pole_distance: float = 0.0):
        """Infinite-element layer on the masked window elements (fem.infinite_elements.infinite_element_map: kind
        'cartesian' / 'cylindrical' / 'spherical', centre (x, y) [m], pole_distance [m], 0 = the outer surface at
        infinity): the system's curl blocks there integrate over the mapped exterior; returns the map."""
        from ...fem.infinite_elements import infinite_element_map
        mesh = self.domain.mesh
        mapping = infinite_element_map(mesh.points, mesh.triangles, self.system.window_elements,
                                       self._element_mask(mask, 'infinite elements'), kind, center,
                                       pole_distance=float(pole_distance), axisymmetric=self._axisymmetric,
                                       label=f'{self._label()} infinite elements',
                                       model_check=model_check_of(self.domain))
        self.system.set_infinite_elements(mapping)
        self._infinite_changed()
        return mapping

    def _infinite_changed(self) -> None:
        """Hook after set_infinite_elements (the system's blocks were rebuilt)."""
    def add_periodic_condition(self, condition) -> None:
        """Periodic / sector condition (periodic.PeriodicCondition): every A dof on the source face's window edge ties
        to the dof at its image on the destination face(s), A_dst = sign A_src (fem.periodic_constraints; the window
        dofs matched within MATCH_TOLERANCE x the longest window side, unmatched points raise). The faces become
        'periodic' (no other face condition), the totals count condition.copies (MirrorTotals). Before the coils;
        axisymmetric: a translation along z only."""
        from ...fem.mesh import FACE_BITS
        from ...fem.periodic_constraints import MATCH_TOLERANCE, lagrange_pairs
        system, mesh = self.system, self.domain.mesh
        faces = tuple(condition.faces)
        bad = [face for face in faces if face not in FACES]
        if bad:
            raise ValueError(f'{self._label()}: periodic condition {condition.name!r} needs faces of {FACES}, got '
                             f"{', '.join(bad)}")
        if self._axisymmetric and (condition.symmetry.kind == 'rotation' or 'x_lo' in faces or 'x_hi' in faces):
            raise ValueError(f'{self._label()}: an axisymmetric model takes a periodic condition only as a translation '
                             f'along z (y_lo -> y_hi); {condition.name!r} is a {condition.symmetry.kind} on '
                             f"{', '.join(faces)}")
        ring = [face for face in faces if (mesh.pml_faces & FACE_BITS[face]).any()]
        if ring:
            raise ValueError(f'{self._label()}: periodic condition {condition.name!r} sits on {", ".join(ring)}, which '
                             'carries a PML layer: a periodic cut has no layer outside it')
        self._register_periodic(condition)
        dofs = system.dofs
        x0, y0, x1, y1 = mesh.window
        source = dofs.edge_dofs(system.face_edges(condition.source_face))
        destination = np.unique(np.concatenate([dofs.edge_dofs(system.face_edges(face))
                                                for face in condition.destination_faces]))
        destination_ids, source_ids = lagrange_pairs(dofs.dof_points(), source, destination, condition.symmetry,
                                                     MATCH_TOLERANCE * max(x1 - x0, y1 - y0),
                                                     f'{self._label()} periodic condition {condition.name!r}')
        for face in faces:
            system.set_face(face, 'periodic')
        system.add_periodic_pairs(destination_ids, source_ids, condition.sign)

    def add_probe_node(self, node: int) -> FieldProbe:
        """Record _probe_component (A; AC: |A|) at a mesh node (a point object's node) whenever probes record."""
        node = int(node)
        if not 0 <= node < self.domain.mesh.n_points:
            raise ValueError(f'vector potential probe node {node} is not a mesh node')
        probe = FieldProbe(node, 0, self._probe_component)
        self.probes.append((probe, node))
        return probe

    def field_dofs(self, name):
        """fem DofMap of state field or source slot `name` (the transfer contract): every one is per element (P0)."""
        if name not in self.state() and name != 'current_density':
            raise ValueError(f"{self._label()} has no state field or source slot '{name}'")
        return self.system.element_map

    def _element_mask(self, mask, what):
        """Host bool (n_elements,) of a build mask, window elements only."""
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.size != self.domain.mesh.n_elements:
            raise ValueError(f'{self._label()} {what}: mask has {mask.size} values, expected one per element '
                             f'({self.domain.mesh.n_elements})')
        return mask & self.system.window_elements

    # --- BEM exterior (the subclasses with set_bem_exterior) ---
    def _open_faces(self, faces) -> frozenset:
        """The BEM exterior's window faces; ValueError for a model mirror plane among them."""
        mirrors = sorted(set(faces) & set(self.mirror_faces))
        if mirrors:
            raise ValueError(f"{self._label()}: the BEM exterior faces {', '.join(mirrors)} are model mirror planes "
                             '(open space must lie beyond them)')
        return frozenset(faces)

    def _exterior_edges(self) -> np.ndarray:
        """Int64 mesh edges of the window on the BEM exterior faces."""
        return np.concatenate([self.system.face_edges(face) for face in FACES if face in self.bem_faces])

    def _edge_owners(self, edges) -> np.ndarray:
        """Int64 window element of each window-edge mesh edge."""
        pairs = self.domain.mesh.edge_elements[edges].astype(np.int64)
        first = (pairs[:, 0] >= 0) & self.system.window_elements[np.maximum(pairs[:, 0], 0)]
        return np.where(first, pairs[:, 0], pairs[:, 1])

    def exterior_stress_faces(self) -> tuple | None:
        """(mesh edges, mu0) of the BEM exterior for the Maxwell-stress totals (SurfaceFaces.set_gaps): a body on an
        exterior face takes the stress of the air outside, B_n and H_t continuous; None without an exterior. ValueError
        with a held region on one (its elements read B = 0, the field outside is not stored)."""
        if not self.bem_faces:
            return None
        edges = self._exterior_edges()
        if self.system.held_elements()[self._edge_owners(edges)].any():
            raise ValueError(f'{self._label()}: a fixed potential region lies on a BEM exterior face, where the field '
                             'just outside it is not known: keep one element layer of air there')
        return edges, np.full(edges.size, MU0)

    def _coil_touched_faces(self, elements) -> set:
        """Outer faces with a window-edge mesh edge of one of the (host bool) coil elements."""
        owners = self.domain.mesh.edge_elements
        return element_touched_faces(elements, {face: owners[self.system.face_edges(face)] for face in FACES})

    def _kelly_indicator(self, compliance):
        """eta^2 per element: Kelly jumps h_E compliance int_E |[H . t]|^2 ds of the tangential H (the subclass's
        _edge_tangential_field, real or complex) over edges between window elements (1/2 per side) and on symmetry
        faces (one-sided); r weights axisymmetric."""
        system, mesh = self.system, self.domain.mesh
        window = system.window_elements
        natural = np.zeros(mesh.n_edges, dtype=bool)
        for face, kind in system.face_kinds.items():
            if (kind == 'natural' and face not in system.external_faces
                    and not (self._axisymmetric and face == 'x_lo')):
                natural[system.face_edges(face)] = True
        eta_squared = np.zeros(mesh.n_elements)
        candidates = np.unique(mesh.element_edges[window])
        for start in range(0, candidates.size, CHUNK_ITEMS):
            sides = edge_sides(mesh, candidates[start:start + CHUNK_ITEMS], window, system.geometry_order)
            keep = sides.two_sided | natural[sides.edges]
            if not keep.any():
                continue
            sides = sides.select(keep)
            jump = self._edge_tangential_field(sides, 0, np.arange(len(sides.edges)))
            two_sided = np.flatnonzero(sides.two_sided)
            if two_sided.size:
                jump[two_sided] -= self._edge_tangential_field(sides, 1, two_sided)
            weights = sides.weights * (sides.points[..., 0] if self._axisymmetric else 1.0)
            add_edge_terms(eta_squared, sides, np.sum(np.abs(jump) ** 2 * weights, axis=1), compliance)
        if system.infinite is not None:   # unmapped jumps there say nothing about the exterior field: never refine it
            eta_squared[system.infinite.layer | system.infinite.outside] = 0.0
        return eta_squared


class MagneticFEMPhysics(TriangleMagneticBase):
    """2D magnetostatics -curl(H(curl A)) = J on a fem.domain.TriangleDomain (window elements; the PML layer ring holds
    the window field at the clamped position): one linear solve per change, Newton with an energy line search when a
    material saturates; per unit z length (planar) or whole rings (axisymmetric, integrals per radian x 2 pi)."""

    type_label = 'magnetostatics'
    material_schema = dict(MAGNETIC_SCHEMA)
    _element_field_names = ELEMENT_FIELDS
    _rendered_materials = ('mu_dc_xx', 'mu_dc_yy')
    outline_jumps = dict.fromkeys((*NODAL_FIELDS, 'B_abs', 'w_mag', 'mu_dc_xx', 'mu_dc_yy'),
                                  ('mu', 'curve', 'saturation', 'remanence', 'gap'))

    def __init__(self, domain, axisymmetric: bool = False, discretization: str = 'quadratic', linear_solver=None,
                 nonlinear_tolerance: float = 1e-6, nonlinear_max_iterations: int = 100,
                 nonlinear_method: str = 'newton'):
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self.type_label}: MagneticFEMPhysics needs a triangle mesh (fem TriangleDomain); a '
                             'tensor grid uses MagneticPhysics')
        if discretization not in DISCRETIZATIONS:
            raise ValueError(f"discretization must be one of {', '.join(DISCRETIZATIONS)}, got {discretization!r}")
        nonlinear_method = 'newton' if nonlinear_method == 'auto' else nonlinear_method
        if nonlinear_method not in TRIANGLE_NONLINEAR_METHODS:
            raise ValueError(f"{self.type_label}: nonlinear_method on a triangle mesh must be 'auto' or 'newton', got "
                             f'{nonlinear_method!r} (anderson / picard run on tensor meshes)')
        self._axisymmetric = bool(axisymmetric)
        self.order = DISCRETIZATIONS[discretization]
        self.linear_solver = linear_solver
        self.nonlinear_tolerance = float(nonlinear_tolerance)
        self.nonlinear_max_iterations = int(nonlinear_max_iterations)
        self.runtime_warnings = []   # append-only (unconverged Newton loops); the studies log new ones
        self.system = None
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the permeability arrays, allocate the system and the per-element fields (clears faces, held
        regions, sources, coils, curves and probes); assembly is deferred."""
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        self.system = MagneticFEMSystem(domain.mesh, self.order, self._axisymmetric, self._label, self.linear_solver,
                                        backend=domain.backend.name, remedy_text=REMEDY_TEXT,
                                        model_check=lambda: model_check_of(domain))
        self.fields = ElementFields(ELEMENT_FIELDS, domain.mesh.n_elements, self.xp)
        self.coils = []
        self.probes = []             # (FieldProbe, node)
        self._bh_curves = []         # (host bool element mask, saturation.BHCurve), later wins
        self._gaps = []              # thin_layers.ThinGap (their summed matrix is the system's surface matrix)
        self._nodal = {}             # nodal display values of the last solve (a new dict per solve)
        self._bodies = {}            # outline_materials of the last _set_materials
        self.bem_faces = frozenset()      # window faces of the BEM exterior (set_bem_exterior)
        self._net_current_warned = False
        self._materials_dirty = True
        self._source_dirty = True
        self._magnet = None          # magnet_law.MagnetLaw: its caps persist across re-solves of this build
        self._magnet_elements = np.zeros(0, dtype=np.int64)
        self.inductance_asymmetry = None   # of the last inductance_matrix (diagnostic)

    def finalize(self) -> None:
        """Materials, constraints and (without saturating elements) the factorised operator: fails early on a
        non-positive permeability or a floating region."""
        self._set_materials()
        self.system.prepare_solve()

    def materials_changed(self, names) -> None:
        names = set(names)
        if names & (PERMEABILITY_ARRAYS | set(REMANENCE_ARRAYS) | {SATURATION_ARRAY, MAGNETIZATION_SCALE_ARRAY}
                    | set(MAGNET_ARRAYS)):
            self._materials_dirty = True   # a magnet parameter change (temperature) keeps the demagnetisation

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when materials, constraints or a source changed (always at the first call); probes sample after
        a re-solve and at every dt = inf call."""
        system = self.system
        quasi_static_step(t, dt, (self._materials_dirty or system.operator_dirty or self._source_dirty
                                  or system.n_solves == 0), self._re_solve, self._record_probes)

    def _re_solve(self):
        """Materials when dirty, the (Newton) solve and the published fields."""
        if self._materials_dirty:
            self._set_materials()
        density = _host(self.fields.J_coupled) + _host(self.fields.J_applied)
        if not self.system.solve(density, self.nonlinear_tolerance, self.nonlinear_max_iterations):
            self.runtime_warnings.append(self.system.last_warning)
        if self.bem_faces:
            self._warn_net_current(density)
        self.system.commit_magnets()   # irreversible demagnetisation of the accepted solve
        self._publish()
        self._source_dirty = False

    def _record_probes(self, time, replace_same_time) -> None:
        for probe, node in self.probes:
            probe.record_value(np.float32(self.system.values[node]), time, replace_same_time)

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        state = {name: getattr(self.fields, name) for name in ELEMENT_FIELDS}
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def renderer(self):
        return FEMFieldRenderer(self, 'magnetic', MAGNETIC_FIELD_INFOS, lambda: f'solve {self.n_solves}')

    # --- properties and records -------------------------------------------------
    @property
    def n_solves(self) -> int:
        return self.system.n_solves

    @property
    def state_revision(self) -> int:
        return self.system.n_solves

    def bias_revision(self) -> int:
        """MagneticBiasSource: changes with every solve."""
        return self.system.n_solves

    def bias_reluctivity(self) -> tuple:
        """MagneticBiasSource: (elements (k,) int64, element mean B (k, 2) [T], differential reluctivity (k, 3) (xx,
        yy, xy) [m/H]) of the active window elements on a saturating curve at the latest solve: the Newton tangent
        nu I + (nu_d - nu) e e^T of system.constitutive at the element mean B (axisymmetric: (r, z) components)."""
        system = self.system
        if system.n_solves == 0:
            raise RuntimeError(f'{self._label()}: the bias needs a solve first')
        elements = np.flatnonzero((system.curve_index >= 0) & system.window_elements & ~system.held_elements())
        flux = system.element_means()['B'][elements]
        if not elements.size:
            return elements, flux, np.zeros((0, 3))
        _, tangent, _ = system.constitutive(elements, flux[:, None, :])
        tangent = tangent[:, 0]
        return elements, flux, np.stack([tangent[:, 0, 0], tangent[:, 1, 1], tangent[:, 0, 1]], axis=1)

    def scalars(self) -> dict:
        """energy [J/m planar, J axisymmetric], per coil <name>_flux_linkage / <name>_inductance; {} before a solve."""
        if self.system.n_solves == 0:
            return {}
        values = {'energy': self.field_energy()}
        for coil in self.coils:
            result = self.coil_results(coil)
            values[f'{coil.name}_flux_linkage'] = result['flux_linkage']
            values[f'{coil.name}_inductance'] = result['inductance']
        return values

    def work_counters(self) -> dict:
        """The Newton loop's counters (nonlinear_runs / _iterations / _unconverged / _backtracks) once it ran, else {};
        the factorisations are on the 'linear' runtime."""
        system = self.system
        if not system.n_runs:
            return {}
        return {'nonlinear_runs': system.n_runs, 'nonlinear_iterations': system.total_iterations,
                'nonlinear_unconverged': system.n_unconverged, 'nonlinear_backtracks': system.total_backtracks}

    # --- magnetics API (the definition callbacks on triangles) ---------------
    def set_external_field(self, B_x: float, B_y: float) -> None:
        """Uniform applied flux density [T]: the window-edge dofs of the faces that are no model mirror plane hold A =
        B_x (y - c_y) - B_y (x - c_x) (axisymmetric A_phi = B_y r / 2, B_x must be 0; c on every odd mirror plane:
        mirror_fields); wins over the face conditions there. After set_mirror_faces; ValueError when the field does not
        fit a mirror plane. With a BEM exterior it applies at infinity and no face is held."""
        self.system.set_external_field(B_x, B_y, self.mirror_faces)

    def set_bem_exterior(self, faces, max_boundary_dofs=None) -> None:
        """Unbounded air beyond the window faces `faces` (planar; axisymmetric: x_hi and any y faces):
        MagneticFEMSystem.set_bem_exterior. After set_mirror_faces; ValueError for a mirror plane among them."""
        opened = self._open_faces(faces)
        self.system.set_bem_exterior(faces, max_boundary_dofs)
        self.bem_faces = opened
        self._source_dirty = True

    def _warn_net_current(self, density) -> None:
        """One warning when the window carries a net current into a neutral BEM exterior: its field energy grows without
        bound with the distance, so energy and inductances count to 1 m (system_fem header)."""
        system = self.system
        if self._net_current_warned or not system.exterior.neutral:
            return
        net = system.net_current
        if abs(net) <= NET_CURRENT_TOLERANCE * float(np.abs(density) @ system.element_measure):
            return
        self._net_current_warned = True
        self.runtime_warnings.append(
            f'{self._label()}: the drawn currents add up to {net:.4g} A and the model is open to infinity. The fields '
            'are right, but the field energy per metre of such a line has no finite value (it grows with the logarithm '
            'of the distance): the energy, flux linkages and inductances count the field out to 1 m distance. Draw the '
            'return conductor for absolute values')

    def refuse_exterior_bodies(self) -> None:
        """ValueError when anything but air lies on a BEM exterior face: the force DENSITY of the Maxwell force
        couplings takes an element's own stress there, not the outside one."""
        if not self.bem_faces:
            return
        if self._materials_dirty:
            self._set_materials()
        system = self.system
        owners = np.unique(self._edge_owners(self._exterior_edges()))
        matter = system.held_elements()[owners] | (system.curve_index[owners] >= 0) | (system.magnet_row[owners] >= 0)
        matter |= (np.abs(MU0 * system.reluctivity[owners] - 1.0) > 1e-12).any(axis=1)
        if system.remanence is not None:
            matter |= (system.remanence[owners] != 0.0).any(axis=1)
        if matter.any():
            raise ValueError(f'{self._label()}: a magnetic body or fixed potential region lies on a BEM exterior face, '
                             'where the Maxwell force coupling cannot read the stress outside it: keep one element '
                             'layer of air there')

    def add_fixed_potential(self, mask, value) -> None:
        """Hold planar A_z [T m] / axisymmetric psi = r A_phi [T m^2] (a number) on every dof of the masked elements."""
        self.system.add_held(self._element_mask(mask, 'fixed potential'), float(value))

    def add_source(self, mask, density) -> None:
        """Add a current density J_z / J_phi [A/m^2] (number or per-element array) to J_applied on the masked
        elements."""
        xp = self.xp
        self.fields.J_applied += xp.where(xp.asarray(mask), xp.asarray(density, dtype=DTYPE), DTYPE(0.0)).astype(
            DTYPE, copy=False)
        self._source_dirty = True

    def add_coil(self, name: str, mask, turns: int, current: float) -> FEMCoilRegion:
        """Stranded coil: J = turns * current / area on the masked window elements (area = their x-y / r-z area)."""
        if int(turns) < 1:
            raise ValueError(f"coil '{name}': turns must be >= 1, got {turns}")
        elements = self._element_mask(mask, f"coil '{name}'")
        _, area = self.system.region_integrals(elements)
        if not area > 0.0:
            raise ValueError(f"coil '{name}' selects no window element")
        coil = FEMCoilRegion(name, elements, int(turns), float(current), area,
                             self._coil_mirror_factor(name, self._coil_touched_faces(elements)))
        density = np.where(elements, coil.turns * coil.current / area, 0.0)
        self.fields.J_applied += self.xp.asarray(density, dtype=DTYPE)
        self._source_dirty = True
        self.coils.append(coil)
        return coil

    def set_coil_current(self, coil: FEMCoilRegion, current: float) -> None:
        """Change a coil's current [A] (a reused sweep build): J_applied by the difference, coil_results reports the
        new one; the next step re-solves on the kept factor (linear) or from the last solution (Newton)."""
        change = float(current) - coil.current
        if change == 0.0:
            return
        density = np.where(coil.elements, coil.turns * change / coil.area, 0.0)
        self.fields.J_applied += self.xp.asarray(density, dtype=DTYPE)
        coil.current = float(current)
        self._source_dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series and take the nonlinear magnets back to their virgin
        caps (a fresh build's state; their demagnetisation is history of the previous value, so the next step
        re-solves); the next run re-solves when an input changed (the linear factor kept, Newton from the last
        value's A)."""
        for probe, _ in self.probes:
            probe.clear()
        if self._magnet is not None and (self._magnet.cap < 1.0).any():
            self._magnet.reset()
            self._source_dirty = True

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated anhysteretic B-H curve (saturation.bh_curve rules) on the masked window elements, isotropic, mu_dc
        ignored there; a later curve wins shared elements. False when the mask covers no window element."""
        curve = bh_curve(rows)
        elements = self._element_mask(mask, 'B-H curve')
        if not elements.any():
            return False
        self._bh_curves.append((elements, curve))
        self._materials_dirty = True
        return True

    def add_thin_gap(self, name: str, edges, thickness: float, mu_r: float = 1.0) -> ThinGap:
        """Thin low-permeability gap (thickness [m], mu_r) on interior mesh edges (line objects): B_n continuous, the
        reluctance d / (mu0 mu_r) per area crossed (thin_layers header); its energy joins the energy scalar."""
        from ...fem.assembly import pattern_sum
        system = self.system
        interior, _ = window_edge_sides(self.domain.mesh, edges, system.window_elements)
        if not interior.size:
            raise ValueError(f"thin gap '{name}' selects no interior edge of the window")
        if not (float(thickness) > 0.0 and float(mu_r) > 0.0):
            raise ValueError(f"thin gap '{name}': thickness > 0 and mu_r > 0 needed")
        gap = ThinGap(name, interior, float(thickness), float(mu_r))
        self._gaps.append(gap)
        dofs = system.dofs
        matrices = [gap_matrix(dofs, dofs.element_dofs, dofs.n_dofs, item, self._axisymmetric,
                               window_inset(self.domain.mesh.window)) for item in self._gaps]
        system.set_surface_matrix(pattern_sum(matrices))
        self._materials_dirty = True
        return gap

    def coil_results(self, coil: FEMCoilRegion) -> dict:
        """current, turns (the drawn cross-section's), flux_linkage [Wb/m planar, Wb axisymmetric] = mirror_factor x
        turns / area * int A dA (x 2 pi r; its images on the mirror planes it reaches join it in series), inductance =
        flux_linkage / current [H/m, H] (nan at zero current), mirror_factor. Planar BEM exterior: A counts from 0 at 1
        m distance (system_fem header) unless a held region or an odd plane sets its level."""
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self._label()}: coil '{coil.name}' needs a solve first")
        integral, _ = self.system.region_integrals(coil.elements)
        linkage = (coil.mirror_factor * coil.turns * (self.ring_angle if self._axisymmetric else 1.0) * integral
                   / coil.area)
        inductance = linkage / coil.current if coil.current != 0.0 else float('nan')
        return {'current': coil.current, 'turns': coil.turns, 'flux_linkage': linkage, 'inductance': inductance,
                'mirror_factor': coil.mirror_factor}

    def inductance_matrix(self) -> tuple:
        """(coil names, L [n, n] in H/m planar, H axisymmetric): per coil j one solve with the load of unit current in j
        alone (system.compliance_matrix: every fixed dof at 0, no remanence / external field / other source; linear:
        the kept factor, saturating: the frozen secant operator at the last solve's B, nonlinear magnets their
        tangent), L_ij = mirror_factor_i (x 2 pi axisymmetric) x b_i . a_j, b_i the load of coil i at 1 A (coil_results'
        turns / area x int A dA). A BEM exterior without an odd plane counts A from 0 at 1 m distance (it cancels for
        coil pairs of opposite currents). The unscaled G = b_i . a_j is symmetric (reciprocity): its max |G - G^T| / max
        |G| is kept in inductance_asymmetry; above the linear solver's round-off / tolerance (_reciprocity_limit) a
        warning. The solution, fields and n_solves stay."""
        if self.system.n_solves == 0 or self.system.operator_dirty or self._materials_dirty or self._source_dirty:
            raise RuntimeError(f'{self._label()}: the inductance matrix needs a solve of the current model first')
        if not self.coils:
            raise ValueError(f'{self._label()}: the inductance matrix needs at least one coil')
        densities = np.stack([np.where(coil.elements, coil.turns / coil.area, 0.0) for coil in self.coils])
        compliance = self.system.compliance_matrix(densities)
        scale = float(np.abs(compliance).max())
        if not (np.isfinite(compliance).all() and scale > 0.0):
            raise ValueError(f'{self._label()}: the inductance matrix is not finite or zero (max |G| = {scale:g})')
        self.inductance_asymmetry = float(np.abs(compliance - compliance.T).max()) / scale
        limit = self._reciprocity_limit()
        if self.inductance_asymmetry > limit:
            model_check_of(self.domain).warn(
                f'{self._label()}: the inductance matrix breaks reciprocity: max |L_ij - L_ji| / max |L| = '
                f'{self.inductance_asymmetry:.3g} of the unscaled matrix, above the linear solver\'s limit {limit:.1g}',
                'its entries carry linear solver errors of at least that size (a tolerance too loose or a broken '
                'factor); use a direct double-precision linear solver or tighten the tolerance',
                key=f'{self._label()}: inductance matrix reciprocity')
        factors = np.array([coil.mirror_factor for coil in self.coils])
        ring = self.ring_angle if self._axisymmetric else 1.0
        return tuple(coil.name for coil in self.coils), ring * factors[:, None] * compliance

    def _reciprocity_limit(self) -> float:
        """Largest relative asymmetry of the unscaled coil matrix taken as round-off: RECIPROCITY_ROUNDOFF (double) /
        RECIPROCITY_SINGLE (single precision), at least 100 x an iterative solver's tolerance (a direct one has 0)."""
        solver = self.system.linear_solver
        floor = RECIPROCITY_SINGLE if getattr(solver, 'precision', 'double') == 'single' else RECIPROCITY_ROUNDOFF
        return max(floor, 100.0 * float(getattr(solver, 'tolerance', 0.0)))

    def field_energy(self) -> float:
        """Stored energy int w(B) dV of the window [J/m planar, J axisymmetric] times window_mirror_factor (its images
        on the model mirror planes): the integral of H dB (secant and true energy agree for linear materials); with
        remanence the energy of B alone. With a BEM exterior the energy outside is included (system_fem header: of the
        scattered field beside an external field, out to 1 m distance with a net current)."""
        return (self.system.stored_energy() * (self.ring_angle if self._axisymmetric else 1.0)
                * self.window_mirror_factor)

    def rebuild_operator(self) -> None:
        self._materials_dirty = True

    def warm_start_fields(self) -> dict:
        """Host copies of the nodal A and the coupled source, to seed a build on the same mesh."""
        return {'values': self.system.values.copy(), 'source': np.array(to_host(self.fields.J_coupled))}

    def seed_warm_start(self, fields) -> tuple:
        """Write warm_start_fields() of another build (A is the Newton start); returns the slots seeded."""
        self.system.values[...] = fields['values']
        self.system.started = True
        self.xp.copyto(self.fields.J_coupled, self.xp.asarray(fields['source'], dtype=DTYPE))
        self._source_dirty = True
        return ('A', 'J_coupled')

    def solution_state(self, materials=False) -> dict:
        """TriangleMagneticBase.solution_state plus the nodal A (also the next Newton start) and the nodal B / H."""
        nodal = {name: values.copy() for name, values in self._nodal.items()}
        caps = None if self._magnet is None else self._magnet.cap.copy()
        return {**super().solution_state(materials), 'values': self.system.values.copy(), 'nodal': nodal,
                'outlines': self.outline_state(), 'magnet_caps': caps}

    def restore_solution(self, state) -> None:
        """Write a solution_state back (A in place; the nodal display dict is replaced per solve)."""
        super().restore_solution(state)
        write_host_into(self.system.values, state['values'])
        self._nodal = {name: values.copy() for name, values in state['nodal'].items()}
        self.restore_outline_state(state['outlines'])
        caps = state.get('magnet_caps')
        if caps is not None:
            if self._magnet is None or caps.shape != self._magnet.cap.shape:
                raise ValueError(f'{self._label()}: the saved state and this build differ in their nonlinear magnets')
            self._magnet.cap = caps.copy()

    # --- display fields -----------------------------------------------------------
    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients): A nodal, B / H nodal averages, B_abs = |B| of those, the rest per element."""
        system = self.system
        if component == 'A':
            return system.full, system.values
        if component in NODAL_FIELDS or component == 'B_abs':
            if not self._nodal:
                return system.full, np.zeros(system.full.n_dofs)
            if component == 'B_abs':
                return system.full, np.hypot(self._nodal['B_x'], self._nodal['B_y'])
            return system.full, self._nodal[component]
        if component in ELEMENT_FIELDS:
            return system.element_map, _host(getattr(self.fields, component))
        if component in self.material_schema:
            return system.element_map, _host(getattr(self.domain.materials, component))
        raise KeyError(f"{self._label()} has no field '{component}'")

    def outline_materials(self) -> tuple:
        """The zero-field reluctivity, which curve an element follows, J_s and the remanence: never nu(|B|)."""
        return self._bodies, self._empty_elements()

    def outline_edges(self) -> dict:
        """The thin gaps: the scalar potential steps by H_n d there, so the tangential H does too."""
        return {'gap': np.concatenate([np.zeros(0, dtype=np.int64), *(gap.edges for gap in self._gaps)])}

    def outline_shown(self):
        return self._nodal or None

    def _own_node_values(self, elements) -> dict:
        system = self.system
        local = system.local_fields(on_elements(system.dofs, elements))
        local[system.held_elements()[elements]] = 0.0
        values = {name: local[..., column] for column, name in enumerate(NODAL_FIELDS)}
        return {**values, 'B_abs': np.hypot(values['B_x'], values['B_y'])}

    def error_indicator(self):
        """eta^2 per element (float64 (n_elements,)) of the last solve for mesh refinement (S7.7): Kelly
        jumps h_E / nu int_E [H . t]^2 ds of the tangential H over edges between window elements (1/2 per side) and
        H . t on symmetry faces (one-sided), nu the element's mean reluctivity; r weights axisymmetric."""
        system = self.system
        if system.n_solves == 0:
            raise ValueError(f'{self._label()}: the error indicator needs a solve')
        return self._kelly_indicator(np.where(system.window_elements, 2.0 / system.reluctivity.sum(axis=1), 0.0))

    # --- internals ------------------------------------------------------------------
    def _edge_tangential_field(self, sides, side, rows):
        """(k, q) H . t (t = the normal out of side 0 turned by +90 deg) at the edge points of `rows` from the element
        on `side`."""
        system = self.system
        elements = sides.elements[rows, side]
        values, gradients = lagrange_at(system.full, system.values, elements, sides.reference_points(side, rows))
        if self._axisymmetric:
            flux = np.stack([-gradients[..., 1], gradients[..., 0] + values / sides.points[rows][..., 0]], axis=-1)
        else:
            flux = np.stack([gradients[..., 1], -gradients[..., 0]], axis=-1)
        field, _, _ = system.constitutive(elements, flux, tangent=False)
        if system.remanence is not None:
            field = field - (system.reluctivity[elements] * system.remanence[elements])[:, None, :]
        normal = sides.normals[rows]
        return field[..., 1] * normal[..., 0] - field[..., 0] * normal[..., 1]

    def _set_materials(self):
        """Per-axis nu = 1 / (mu0 mu_dc) of the window (checked finite, > 0), the remanence and the saturating curves:
        the J_s curve (isotropic mu_dc required), then the B-H tables (later wins); a saturating element with a
        remanence, or with both a J_s and a table, raises."""
        materials = self.domain.materials
        window = self.system.window_elements
        mu_xx, mu_yy = _host(materials.mu_dc_xx), _host(materials.mu_dc_yy)
        valid = np.isfinite(mu_xx) & np.isfinite(mu_yy) & (mu_xx > 0.0) & (mu_yy > 0.0)
        if (window & ~valid).any():
            raise ValueError(f'{self._label()}: mu_dc_xx / mu_dc_yy must be finite and > 0 in every window element')
        mu_xx, mu_yy = np.where(window, mu_xx, 1.0), np.where(window, mu_yy, 1.0)
        reluctivity = np.stack([1.0 / (MU0 * mu_xx), 1.0 / (MU0 * mu_yy)], axis=1)
        names = materials.property_names()
        remanence = None
        if any(name in names for name in REMANENCE_ARRAYS):
            remanence = np.stack([np.where(window, _host(getattr(materials, name)), 0.0) if name in names
                                  else np.zeros(mu_xx.size) for name in REMANENCE_ARRAYS], axis=1)
        curves, curve_index = [], np.full(mu_xx.size, -1, dtype=np.int64)
        saturating = np.zeros(mu_xx.size, dtype=bool)
        polarization = np.zeros(mu_xx.size)
        if SATURATION_ARRAY in names:
            polarization = _host(materials.saturation_polarization)
            saturating = window & (polarization > 0.0)
            if saturating.any():
                if (saturating & (np.abs(mu_xx - mu_yy) > 1e-12 * np.abs(mu_xx))).any():
                    raise ValueError(f'{self._label()}: saturation_polarization needs an isotropic mu_dc on a '
                                     'triangle mesh (the B-space curve has no per-axis energy): mu_dc_xx = mu_dc_yy')
                curves.append(lambda magnitude, elements: saturation_curve_terms(
                    magnitude, mu_xx[elements][:, None], polarization[elements][:, None], np))
                curve_index[saturating] = 0
        # the Curie law's table magnetisation scale (curie.py; None without the coupling)
        scale = _host(materials.magnetization_scale) if MAGNETIZATION_SCALE_ARRAY in names else None
        for mask, curve in self._bh_curves:
            refuse_curve_conflicts(self._label(), 'element', curve_and_polarization=bool((mask & saturating).any()))
            curve_index[mask] = len(curves)
            curves.append(lambda magnitude, elements, curve=curve: tabulated_curve_terms(
                magnitude, curve, np, None if scale is None else scale[elements][:, None]))
        refuse_curve_conflicts(self._label(), 'element', saturating_remanence=remanence is not None and bool(
            ((curve_index >= 0) & (remanence != 0.0).any(axis=1)).any()))
        drawn_remanence = np.zeros((mu_xx.size, 2)) if remanence is None else remanence
        remanence = self._bind_magnets(names, window, mu_xx, mu_yy, remanence, curve_index)
        law = curve_index + 1   # 0: linear
        law[self._magnet_elements] = len(curves) + 1
        self._bodies = {'mu': reluctivity, 'curve': law, 'saturation': polarization, 'remanence': drawn_remanence}
        self.system.set_materials(reluctivity, remanence, curves, curve_index, self._magnet, self._magnet_elements)
        self._materials_dirty = False

    def _bind_magnets(self, names, window, mu_xx, mu_yy, remanence, curve_index):
        """The nonlinear magnets (magnet_coercivity > 0 in the window): a MagnetLaw of their remanence, isotropic mu_dc
        (recoil), coercivity, knee width and J_s; the caps persist while the element set stays (a new set: virgin).
        Returns the remanence with the magnets' rows zeroed (the law holds it). Raises beside a saturating curve,
        without a remanence or with mu_dc_xx != mu_dc_yy."""
        elements = np.zeros(0, dtype=np.int64)
        if MAGNET_COERCIVITY in names:
            coercivity = np.where(window, _host(self.domain.materials.magnet_coercivity), 0.0)
            if not np.isfinite(coercivity).all():
                raise ValueError(f'{self._label()}: magnet_coercivity must be finite in every window element')
            elements = np.flatnonzero(coercivity > 0.0)
        previous = self._magnet if np.array_equal(elements, self._magnet_elements) else None
        self._magnet_elements = elements
        if not elements.size:
            self._magnet = None
            return remanence
        if (curve_index[elements] >= 0).any():
            raise ValueError(f'{self._label()}: magnet_coercivity beside saturation_polarization or a bh_curve in one '
                             'element: give the magnet one law (magnet_saturation saturates it)')
        if (np.abs(mu_xx[elements] - mu_yy[elements]) > 1e-12 * mu_xx[elements]).any():
            raise ValueError(f'{self._label()}: a nonlinear magnet needs an isotropic mu_dc (its recoil permeability)')
        if remanence is None:
            raise ValueError(f'{self._label()}: magnet_coercivity needs a remanence (it sets the easy axis)')
        materials = self.domain.materials
        optional = [_host(getattr(materials, name))[elements] if name in names else np.zeros(elements.size)
                    for name in (MAGNET_KNEE_WIDTH, MAGNET_SATURATION)]
        self._magnet = magnet_law_from_arrays(remanence[elements], mu_xx[elements], coercivity[elements], *optional,
                                              previous=previous, label=f'{self._label()} magnet')
        remanence = remanence.copy()
        remanence[elements] = 0.0
        return remanence

    def _publish(self):
        """Per-element state (A centroid, B / H / w_mag element means, B_abs = |mean B|) and the nodal display values."""
        xp = self.xp
        means = self.system.element_means()
        fields = self.fields
        flux, field = means['B'], means['H']
        for name, values in (('A', means['A']), ('B_x', flux[:, 0]), ('B_y', flux[:, 1]),
                             ('B_abs', np.hypot(flux[:, 0], flux[:, 1])), ('H_x', field[:, 0]), ('H_y', field[:, 1]),
                             ('w_mag', means['w'])):
            xp.copyto(getattr(fields, name), xp.asarray(values, dtype=DTYPE))
        self._nodal = self.system.nodal_fields()
