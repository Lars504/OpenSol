"""Flat-facet Reissner-Mindlin shell (type shell, definition_shell.py): the 2D triangle mesh is the parameter domain
(x, y) of a surface in 3D ('flat': X = x, Y = y, Z = 0; 'cylinder' of radius R about the Y axis: x the arc length,
X = R sin(x / R), Y = y, Z = R cos(x / R), outward normal), every triangle the flat facet through its three mapped
nodes. Six global dofs per node (u_X, u_Y, u_Z, theta_X, theta_Y, theta_Z: right-hand rotations about the global
axes); per facet a local frame, a CST membrane, MITC3 bending + transverse shear (plate.mitc3_blocks) and a drilling
penalty, rotated to the global dofs. Stationary (pressure along the facet normal, global surface loads, edge loads,
point forces), eigenfrequency (consistent mass) and linear_buckling (geometric stiffness of the membrane forces).
Host numpy assembly, scipy sparse solves."""
# Facet frame: J = dX/dp of the facet (3 x 2) from its edges, e1 = J[:, 0] / |J[:, 0]| (the mesh x direction: hoop on
# the cylinder), e3 = J[:, 0] x J[:, 1] / |...| (the surface normal for counterclockwise parameter triangles), e2 = e3 x
# e1; R (rows e1, e2, e3) maps global vectors to local ones, translations and rotations alike. Local element dofs 6 k +
# (u_1, u_2, u_3, theta_1, theta_2, theta_3). Membrane: CST, N = D_m (du_1/dx_1, du_2/dx_2, du_1/dx_2 + du_2/dx_1),
# D_m = E h / (1 - nu^2) [[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]. Bending: the plate's MITC3 on (w, beta_x,
# beta_y) = (u_3, theta_2, -theta_1) (in-plane displacement z beta = z (theta_2, -theta_1)). Drilling: alpha G h
# int (theta_3 - omega)^2 dA, omega = (du_2/dx_1 - du_1/dx_2) / 2 (CST constant, theta_3 P1, edge-midpoint rule:
# exact), zero for rigid rotations; it only removes the singular theta_3 of flat regions (alpha 1e-3 default; theta_3
# is P1 in the integral, so no zero-mean checkerboard of theta_3 escapes it). Mass: rho h P1 consistent on the
# translations, rho h^3 / 12 on all three rotations (isotropic: the same in global dofs). K_sigma = int grad(u_c)^T N
# grad(u_c) dA summed over the three local translation components (an isotropic block, the same in global dofs).
# Flat surface + pinned edges + theta_X held on x faces / theta_Y on y faces is exactly the plate's hard simple
# support: the bending and membrane blocks decouple and the bending block is the plate's. Supports: fixed (6 dofs),
# pinned (translations), constraint (chosen global dofs), symmetry on outer faces (u along the plane normal and the two
# in-plane rotation components; the plane normal must be a global axis there). Not here: shells meshed in 3D
# (tetrahedral models' sheets are planar zero-thickness EM conditions), doubly curved or general mapped surfaces, a
# closed (periodic) cylinder seam, curved / higher-order (MITC6) elements, Allman membrane, geometric nonlinearity,
# time dependence, layered shells, follower pressure.
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.renderer import FEMFieldRenderer
from .buckling import MU_FLOOR, BucklingMode, BucklingSolve
from .plate import mitc3_blocks

COMPONENTS = 6            # u_X, u_Y, u_Z, theta_X, theta_Y, theta_Z per node
SURFACES = ('flat', 'cylinder')
SUPPORT_KINDS = ('fixed', 'pinned', 'symmetry', 'constraint')
DOF_NAMES = ('u_x', 'u_y', 'u_z', 'theta_x', 'theta_y', 'theta_z')
_MIDPOINTS = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])   # barycentrics of the edge midpoints
_P1_MASS = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
# the plate's (w, beta_x, beta_y) of node k inside the 18 local dofs: (u_3, theta_2, -theta_1)
_BENDING_INDEX = np.array([6 * k + c for k in range(3) for c in (2, 4, 3)])
_BENDING_SIGN = np.tile([1.0, 1.0, -1.0], 3)
_AXIS_TOLERANCE = 1e-9    # symmetry: |plane normal . axis| >= 1 - this on every node of the face
FIELD_INFOS = {info.name: info for info in (
    FieldInfo('displacement', 'Displacement magnitude', unit='m', signed=False, cmap='viridis', primary=True),
    FieldInfo('u_x', 'Displacement u_X', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('u_y', 'Displacement u_Y', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('u_z', 'Displacement u_Z', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('u_normal', 'Normal displacement u . n', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('theta_x', 'Rotation theta_X', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('theta_y', 'Rotation theta_Y', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('theta_z', 'Rotation theta_Z', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('membrane_11', 'Membrane force N_11 (facet e1: mesh x)', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('membrane_22', 'Membrane force N_22 (facet e2: mesh y)', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('membrane_12', 'Membrane shear force N_12', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_11', 'Bending moment M_11', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_22', 'Bending moment M_22', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_12', 'Twisting moment M_12', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_1', 'Transverse shear force Q_1', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_2', 'Transverse shear force Q_2', unit='N/m', signed=True, cmap='RdBu_r'),
)}
_NODAL = {name: index for index, name in enumerate(DOF_NAMES)}


@dataclass(frozen=True, eq=False)
class ShellResonance:
    """One undamped mode: frequency [Hz], angular frequency [rad/s], shape over every dof (peak node |u| 1 m)."""
    frequency: float
    omega: float
    displacement: np.ndarray

    def text(self) -> str:
        return f'f = {self.frequency:.6g} Hz'


@dataclass(frozen=True, eq=False)
class ShellEigenSolve:
    resonances: list
    info: dict

    def summary(self) -> str:
        info = self.info
        return (f"{len(self.resonances)} of {info['n_requested']} shell modes nearest {info['target_frequency']:.6g} "
                f"Hz: {info['n_free']:,} free dofs ({info['eigen_seconds']:.3g} s)")


@dataclass(frozen=True, eq=False)
class ShellSupport:
    name: str
    dofs: np.ndarray    # flat held dof indices


def surface_points(surface, radius, points) -> np.ndarray:
    """(n, 3) positions X(x, y) of parameter points (n, 2) on the surface (module header)."""
    x, y = points[:, 0], points[:, 1]
    if surface == 'flat':
        return np.stack([x, y, np.zeros_like(x)], axis=1)
    if surface == 'cylinder':
        phi = x / radius
        return np.stack([radius * np.sin(phi), y, radius * np.cos(phi)], axis=1)
    raise ValueError(f"shell surface must be one of {', '.join(SURFACES)}, got {surface!r}")


def surface_frames(surface, radius, points) -> tuple:
    """(unit tangent along x, unit tangent along y, unit normal), each (n, 3), at parameter points (n, 2)."""
    n = len(points)
    along_y = np.tile([0.0, 1.0, 0.0], (n, 1))
    if surface == 'flat':
        return np.tile([1.0, 0.0, 0.0], (n, 1)), along_y, np.tile([0.0, 0.0, 1.0], (n, 1))
    if surface == 'cylinder':
        phi = points[:, 0] / radius
        zero = np.zeros(n)
        return (np.stack([np.cos(phi), zero, -np.sin(phi)], axis=1), along_y,
                np.stack([np.sin(phi), zero, np.cos(phi)], axis=1))
    raise ValueError(f"shell surface must be one of {', '.join(SURFACES)}, got {surface!r}")


def _unit(vectors, label, what):
    length = np.linalg.norm(vectors, axis=-1)
    if np.any(~(length > 0.0)):
        raise ValueError(f'{label}: a degenerate facet ({what} of zero length)')
    return vectors / length[..., None]


class ShellPhysics(PhysicsSolver):
    """Flat-facet MITC3 + CST shell on the window elements with youngs_modulus > 0 (module header)."""

    def __init__(self, domain, surface='flat', radius=1.0, thickness=1e-3, shear_correction=5.0 / 6.0,
                 drilling_factor=1e-3, target_frequency=0.0):
        if surface not in SURFACES:
            raise ValueError(f"shell: surface must be one of {', '.join(SURFACES)}, got {surface!r}")
        for label, value in (('radius', radius), ('thickness', thickness), ('shear_correction', shear_correction),
                             ('drilling_factor', drilling_factor)):
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f'shell: {label} must be finite and > 0, got {value!r}')
        if not (math.isfinite(float(target_frequency)) and float(target_frequency) >= 0.0):
            raise ValueError(f'shell: target_frequency must be finite and >= 0, got {target_frequency!r}')
        self.surface = surface
        self.radius = float(radius)
        self.thickness = float(thickness)
        self.shear_correction = float(shear_correction)
        self.drilling_factor = float(drilling_factor)
        self.target_frequency = float(target_frequency)
        self.material_schema = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0}
        self.prepare(domain)   # features add supports / loads right after create, before finalize

    def _label(self):
        return f"shell '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self._label()}: needs a triangle mesh (the parameter domain), got {domain.grid_kind}')
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        points = np.asarray(mesh.points, dtype=np.float64)
        if self.surface == 'cylinder':
            span = float(points[:, 0].max() - points[:, 0].min())
            if span >= 2.0 * math.pi * self.radius:
                raise ValueError(f'{self._label()}: the mesh spans {span:.6g} m along x, a full turn or more of the '
                                 f'cylinder (2 pi R = {2.0 * math.pi * self.radius:.6g} m): a closed cylinder needs '
                                 'a joined seam, which the shell does not make (model a sector with symmetry)')
        self.n_points = int(mesh.n_points)
        self.n_dofs = COMPONENTS * self.n_points
        self._xyz = surface_points(self.surface, self.radius, points)
        self._tangent_x, self._tangent_y, self._node_normals = surface_frames(self.surface, self.radius, points)
        self._window = np.asarray(to_host(domain.window_elements()), dtype=bool)
        self.held = np.zeros(self.n_dofs, dtype=bool)
        self.supports = []
        self._pressures = []      # per-element arrays [Pa] along the facet normal
        self._surface_loads = []  # per-element (n_elements, 3) global force per area [Pa]
        self._edge_loads = []     # (node pairs (k, 2), global force per length (3,) [N/m])
        self._point_forces = []   # (node, global force (3,) [N])
        self.probes = []          # (FieldProbe, node)
        self.eigen_solve = self.buckling_solve = None
        self.selected_resonance = self.selected_buckling_mode = None
        self.n_static_solves = self.n_eigen_solves = self.n_buckling_solves = 0
        self._solved = False
        self._dirty = True
        self._u = np.zeros(self.n_dofs)
        self._shown = self._u
        self._reaction = np.zeros(self.n_dofs)
        self._outputs = None
        self._element_map = None
        self.elements = None

    def finalize(self) -> None:
        self._assemble()

    def materials_changed(self, names) -> None:
        if set(names) & set(self.material_schema):
            self._dirty = True

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return {}

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        quasi_static_step(t, dt, self._dirty or not self._solved, self._static_solve, self._record_probes)

    def renderer(self):
        return FEMFieldRenderer(self, self.name, FIELD_INFOS, self._time_label)

    def _time_label(self):
        if self.selected_resonance is not None:
            return (f'resonance {self.selected_resonance}: '
                    f'{self.eigen_solve.resonances[self.selected_resonance - 1].text()}')
        if self.selected_buckling_mode is not None:
            return (f'buckling mode {self.selected_buckling_mode}: '
                    f'{self.buckling_solve.modes[self.selected_buckling_mode - 1].text()}')
        return None

    def work_counters(self) -> dict:
        return {'static_solves': self.n_static_solves, 'eigen_solves': self.n_eigen_solves,
                'buckling_solves': self.n_buckling_solves}

    # --- features --------------------------------------------------------------

    def _symmetry_components(self, name, face, nodes):
        """Held components of a symmetry plane on an outer face: the plane normal is the surface tangent across the
        face (x faces: along x); it must be one global axis a on every node -> (a, the two rotations about the other
        axes)."""
        tangent = (self._tangent_x if face in ('x_lo', 'x_hi') else self._tangent_y)[nodes]
        axis = int(np.argmax(np.abs(tangent[0])))
        if np.any(np.abs(tangent[:, axis]) < 1.0 - _AXIS_TOLERANCE):
            raise ValueError(f"{self._label()}: symmetry '{name}' on {face}: the mirror plane is not normal to one "
                             f'global axis along the whole face (the {self.surface} surface turns there); only '
                             'X, Y or Z mirror planes are supported')
        return (axis, *(3 + other for other in range(3) if other != axis))

    def add_support(self, name, kind, face_edges, outline_edges, components=None) -> ShellSupport:
        """Hold dofs on the nodes of mesh edges: face_edges {face: edges} of outer faces, outline_edges object
        outline / line edges; kind 'constraint' holds the global components (indices into DOF_NAMES) given."""
        if kind not in SUPPORT_KINDS:
            raise ValueError(f"{self._label()}: support kind must be one of {', '.join(SUPPORT_KINDS)}, got {kind!r}")
        if kind == 'constraint':
            components = tuple(sorted(set(int(index) for index in components or ())))
            if not components or not set(components) <= set(range(COMPONENTS)):
                raise ValueError(f"{self._label()}: constraint '{name}' holds no dof (or one outside 0..5): "
                                 f'{components!r}')
        else:
            components = {'fixed': tuple(range(COMPONENTS)), 'pinned': (0, 1, 2), 'symmetry': None}[kind]
        edges = self.domain.mesh.edges
        held = []
        for face, face_edge_ids in face_edges.items():
            nodes = np.unique(edges[np.asarray(face_edge_ids, dtype=np.int64)].ravel())
            if not nodes.size:
                continue
            chosen = self._symmetry_components(name, face, nodes) if kind == 'symmetry' else components
            held.append((COMPONENTS * nodes[:, None] + np.asarray(chosen)[None, :]).ravel())
        if len(outline_edges):
            if kind == 'symmetry':
                raise ValueError(f"{self._label()}: symmetry '{name}' acts on outer faces only")
            nodes = np.unique(edges[np.asarray(outline_edges, dtype=np.int64)].ravel())
            held.append((COMPONENTS * nodes[:, None] + np.asarray(components)[None, :]).ravel())
        dofs = np.unique(np.concatenate(held)) if held else np.zeros(0, np.int64)
        if not dofs.size:
            raise ValueError(f"{self._label()}: support '{name}' selects no mesh edge")
        self.held[dofs] = True
        support = ShellSupport(name, dofs)
        self.supports.append(support)
        self._dirty = True
        return support

    def _element_values(self, values, columns, what):
        values = np.asarray(to_host(values), dtype=np.float64)
        n = self.domain.n_elements
        if values.size != n * columns or not np.all(np.isfinite(values)):
            raise ValueError(f'{self._label()}: the {what} must be finite, {columns} value(s) per mesh element')
        return values.reshape(n) if columns == 1 else values.reshape(n, columns)

    def add_pressure(self, pressure) -> None:
        """Pressure along the facet normal e3 [Pa] (outward on the cylinder, +Z flat): per-element array (0 off the
        selection) or a number."""
        values = np.asarray(to_host(pressure), dtype=np.float64)
        values = values.reshape(-1) if values.ndim else np.full(self.domain.n_elements, float(values))
        self._pressures.append(self._element_values(values, 1, 'pressure'))
        self._dirty = True

    def add_surface_load(self, force_per_area) -> None:
        """Global force per area [Pa] (n_elements, 3) (0 off the selection): self-weight, snow, ..."""
        self._surface_loads.append(self._element_values(force_per_area, 3, 'surface load'))
        self._dirty = True

    def add_edge_load(self, edge_ids, force_per_length) -> None:
        """Global force per length [N/m] (3,) on mesh edges (lengths measured on the mapped surface)."""
        vector = np.asarray(force_per_length, dtype=np.float64).reshape(3)
        edge_ids = np.asarray(edge_ids, dtype=np.int64)
        if not edge_ids.size or not np.all(np.isfinite(vector)):
            raise ValueError(f'{self._label()}: an edge load needs mesh edges and a finite force per length')
        self._edge_loads.append((self.domain.mesh.edges[edge_ids].astype(np.int64), vector))
        self._dirty = True

    def add_point_force(self, node, force) -> None:
        vector = np.asarray(force, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(vector)):
            raise ValueError(f'{self._label()}: the point force must be finite')
        self._point_forces.append((int(node), vector))
        self._dirty = True

    def add_probe(self, node, component) -> FieldProbe:
        if component not in FIELD_INFOS:
            raise ValueError(f"shell probe component {component!r} is not one of {', '.join(FIELD_INFOS)}")
        probe = FieldProbe(int(node), 0, component)
        self.probes.append((probe, int(node)))
        return probe

    def reaction(self, support) -> np.ndarray:
        """Total force (F_X, F_Y, F_Z) [N] the support exerts on the shell in the last static solve."""
        if not self._solved:
            raise ValueError(f"support '{support.name}': not solved yet")
        force = np.zeros(3)
        for component in range(3):
            force[component] = self._reaction[support.dofs[support.dofs % COMPONENTS == component]].sum()
        return force

    # --- assembly ----------------------------------------------------------------

    def _assemble(self):
        """Facet frames, element stiffness (membrane + MITC3 + drilling) rotated to the global dofs, mass, loads."""
        import scipy.sparse
        materials = self.domain.materials
        youngs = np.asarray(to_host(materials.youngs_modulus), dtype=np.float64).reshape(-1)
        poisson = np.asarray(to_host(materials.poisson_ratio), dtype=np.float64).reshape(-1)
        rho = np.asarray(to_host(materials.rho), dtype=np.float64).reshape(-1)
        shell = self._window & (youngs > 0.0)
        if not shell.any():
            raise ValueError(f'{self._label()}: no window element has youngs_modulus > 0')
        if np.any((poisson[shell] <= -1.0) | (poisson[shell] >= 0.5)):
            raise ValueError(f'{self._label()}: poisson_ratio must lie in (-1, 0.5) on every shell element')
        self.elements = np.flatnonzero(shell)
        mesh = self.domain.mesh
        corners = mesh.triangles[self.elements][:, :3].astype(np.int64)
        m = len(self.elements)
        label = self._label()
        # facet frames from the parameter and mapped edges
        parameter = np.asarray(mesh.points, dtype=np.float64)[corners]        # (m, 3, 2)
        mapped = self._xyz[corners]                                             # (m, 3, 3)
        parameter_edges = np.swapaxes(parameter[:, 1:] - parameter[:, :1], 1, 2)   # (m, 2, 2) columns = edges
        if np.any(np.linalg.det(parameter_edges) <= 0.0):
            raise ValueError(f'{label}: a parameter triangle is degenerate or clockwise')
        jacobian = np.swapaxes(mapped[:, 1:] - mapped[:, :1], 1, 2) @ np.linalg.inv(parameter_edges)   # (m, 3, 2)
        e1 = _unit(jacobian[:, :, 0], label, 'dX/dx')
        e3 = _unit(np.cross(jacobian[:, :, 0], jacobian[:, :, 1]), label, 'normal')
        e2 = np.cross(e3, e1)
        rotation = np.stack([e1, e2, e3], axis=1)                                # (m, 3, 3) rows: local axes
        local = np.einsum('mij,mkj->mki', rotation, mapped - mapped[:, :1])[..., :2]   # (m, 3, 2) facet coordinates
        e, nu = youngs[self.elements], poisson[self.elements]
        thickness = self.thickness
        flexural = e * thickness ** 3 / (12.0 * (1.0 - nu ** 2))
        modulus_g = e / (2.0 * (1.0 + nu))
        shear = self.shear_correction * modulus_g * thickness
        blocks = mitc3_blocks(local, flexural, shear, nu, label)
        area, gradients = blocks.area, blocks.gradients
        # membrane (CST)
        membrane = np.zeros((m, 3, 18))
        membrane[:, 0, 0::6] = gradients[..., 0]
        membrane[:, 1, 1::6] = gradients[..., 1]
        membrane[:, 2, 0::6] = gradients[..., 1]
        membrane[:, 2, 1::6] = gradients[..., 0]
        extensional = e * thickness / (1.0 - nu ** 2)
        membrane_modulus = np.zeros((m, 3, 3))
        membrane_modulus[:, 0, 0] = membrane_modulus[:, 1, 1] = extensional
        membrane_modulus[:, 0, 1] = membrane_modulus[:, 1, 0] = extensional * nu
        membrane_modulus[:, 2, 2] = extensional * (1.0 - nu) / 2.0
        stiffness = area[:, None, None] * np.einsum('mai,mab,mbj->mij', membrane, membrane_modulus, membrane)
        # bending + transverse shear (MITC3) on (u_3, theta_2, -theta_1)
        signs = _BENDING_SIGN[:, None] * _BENDING_SIGN[None, :]
        stiffness[:, _BENDING_INDEX[:, None], _BENDING_INDEX[None, :]] += signs[None] * blocks.stiffness
        # drilling penalty alpha G h int (theta_3 - omega)^2 at the edge midpoints
        spin = np.zeros((m, 18))
        spin[:, 0::6] = -0.5 * gradients[..., 1]
        spin[:, 1::6] = 0.5 * gradients[..., 0]
        drill = np.zeros((m, 3, 18))
        drill[:, :, 5::6] = _MIDPOINTS[None]
        drill -= spin[:, None, :]
        stiffness += ((self.drilling_factor * modulus_g * thickness * area / 3.0)[:, None, None]
                      * np.einsum('mqi,mqj->mij', drill, drill))
        # local -> global: K_g = T^T K T, T = diag(R, ..., R)
        stiffness = np.einsum('mpi,mapbq,mqj->maibj', rotation, stiffness.reshape(m, 6, 3, 6, 3),
                              rotation).reshape(m, 18, 18)
        self._rotation, self._membrane, self._membrane_modulus = rotation, membrane, membrane_modulus
        self._blocks, self._shear, self._area, self._gradients = blocks, shear, area, gradients
        dofs = (COMPONENTS * corners[:, :, None] + np.arange(COMPONENTS)[None, None, :]).reshape(m, 18)
        self._element_dofs, self._corners = dofs, corners
        mass = np.zeros((m, 18, 18))
        surface = rho[self.elements] * thickness * area
        rotary = rho[self.elements] * thickness ** 3 / 12.0 * area
        for component in range(3):
            mass[:, component::6, component::6] = surface[:, None, None] * _P1_MASS
            mass[:, 3 + component::6, 3 + component::6] = rotary[:, None, None] * _P1_MASS
        self._rows = np.repeat(dofs, 18, axis=1).ravel()
        self._columns = np.tile(dofs, (1, 18)).ravel()
        shape = (self.n_dofs, self.n_dofs)
        self.stiffness = scipy.sparse.csr_matrix((stiffness.ravel(), (self._rows, self._columns)), shape=shape)
        self.mass = scipy.sparse.csr_matrix((mass.ravel(), (self._rows, self._columns)), shape=shape)
        self._loads = self._load_vector(corners, area, e3)
        used = np.zeros(self.n_points, dtype=bool)
        used[corners.ravel()] = True
        self._unused = np.repeat(~used, COMPONENTS)   # off-shell nodes: held at 0 (no element touches them)
        self._outputs = None
        self._dirty = False

    def _load_vector(self, corners, area, normal):
        loads = np.zeros(self.n_dofs)
        translations = COMPONENTS * corners[:, :, None] + np.arange(3)[None, None, :]   # (m, 3 nodes, 3)
        for pressure in self._pressures:
            share = (pressure[self.elements] * area / 3.0)[:, None, None] * normal[:, None, :]
            np.add.at(loads, translations, np.broadcast_to(share, translations.shape))
        for force in self._surface_loads:
            share = (area / 3.0)[:, None, None] * force[self.elements][:, None, :]
            np.add.at(loads, translations, np.broadcast_to(share, translations.shape))
        for pairs, vector in self._edge_loads:
            length = np.linalg.norm(self._xyz[pairs[:, 1]] - self._xyz[pairs[:, 0]], axis=1)
            share = 0.5 * length[:, None] * vector[None, :]
            for end in (0, 1):
                np.add.at(loads, COMPONENTS * pairs[:, end, None] + np.arange(3)[None, :], share)
        for node, vector in self._point_forces:
            loads[COMPONENTS * node:COMPONENTS * node + 3] += vector
        return loads

    def _free(self):
        return np.flatnonzero(~(self.held | self._unused))

    # --- solves -------------------------------------------------------------------

    def _static_solve(self):
        import scipy.sparse.linalg
        if self._dirty:
            self._assemble()
        free = self._free()
        matrix = self.stiffness[free][:, free].tocsc()
        solution = np.zeros(self.n_dofs)
        solution[free] = scipy.sparse.linalg.spsolve(matrix, self._loads[free])
        if not np.all(np.isfinite(solution)):
            raise ValueError(f'{self._label()}: singular shell system: the supports leave a rigid motion (hold the '
                             'translations on a line and the rotation about it, or three points not in a line)')
        self._u = solution
        self._reaction = self.stiffness @ solution - self._loads
        self.n_static_solves += 1
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._shown = solution
        self._outputs = None

    def solve_eigenfrequencies(self, n_resonances):
        """ShellEigenSolve of the n_resonances modes nearest target_frequency (shift-invert eigsh of K - omega^2 M on
        the free dofs); mode 1 shown."""
        import scipy.sparse.linalg
        if self._dirty:
            self._assemble()
        rho = np.asarray(to_host(self.domain.materials.rho), dtype=np.float64).reshape(-1)
        if np.any(~(rho[self.elements] > 0.0)):
            raise ValueError(f'{self._label()}: an eigenfrequency solve needs rho > 0 on every shell element')
        count = int(n_resonances)
        free = self._free()
        if not 1 <= count < free.size:
            raise ValueError(f'{self._label()}: n_resonances must lie in [1, {free.size - 1}], got {n_resonances!r}')
        started = time.perf_counter()
        stiffness = self.stiffness[free][:, free].tocsc()
        mass = self.mass[free][:, free].tocsc()
        shift = (2.0 * math.pi * self.target_frequency) ** 2
        values, vectors = scipy.sparse.linalg.eigsh(stiffness, k=count, M=mass, sigma=shift, which='LM')
        order = np.argsort(np.abs(values - shift), kind='stable')
        if np.any(values <= 0.0):
            raise ValueError(f'{self._label()}: non-positive omega^2 ({values}): a rigid motion the supports leave')
        resonances = []
        for index in order:
            full = np.zeros(self.n_dofs)
            full[free] = vectors[:, index]
            omega = math.sqrt(float(values[index]))
            resonances.append(ShellResonance(omega / (2.0 * math.pi), omega, self._peak_normalised(full)))
        self.eigen_solve = ShellEigenSolve(resonances, {
            'n_requested': count, 'n_free': int(free.size), 'target_frequency': self.target_frequency,
            'eigen_seconds': time.perf_counter() - started, 'warnings': []})
        self.n_eigen_solves += 1
        self._solved = True
        self.selected_buckling_mode = None
        self.select_resonance(1)
        return self.eigen_solve

    def _peak_normalised(self, full):
        """full / s, s the peak node |u| (translations), signed so the largest translation there is positive."""
        translations = full.reshape(-1, COMPONENTS)[:, :3]
        magnitude = np.linalg.norm(translations, axis=1)
        peak = int(np.argmax(magnitude))
        if not magnitude[peak] > 0.0:
            raise ValueError(f'{self._label()}: a mode without translation (a pure drilling rotation: raise '
                             'drilling_factor)')
        value = translations[peak, int(np.argmax(np.abs(translations[peak])))]
        return full / (float(magnitude[peak]) * math.copysign(1.0, value))

    def select_resonance(self, number):
        if self.eigen_solve is None or not 1 <= int(number) <= len(self.eigen_solve.resonances):
            raise ValueError(f'{self._label()}: no resonance {number}')
        self.selected_resonance = int(number)
        self._shown = self.eigen_solve.resonances[number - 1].displacement
        self._outputs = None

    def _membrane_forces(self, displacement):
        """(m, 3) N_11, N_22, N_12 [N/m] of a global displacement over every dof."""
        local = self._local_dofs(displacement)
        return np.einsum('mab,mbi,mi->ma', self._membrane_modulus, self._membrane, local)

    def _local_dofs(self, displacement):
        m = len(self.elements)
        nodal = displacement[self._element_dofs].reshape(m, 6, 3)
        return np.einsum('mij,maj->mai', self._rotation, nodal).reshape(m, 18)

    def solve_buckling(self, n_modes):
        """BucklingSolve: the static state of every load, K_sigma of its membrane forces, then the smallest positive
        lambda of (K + lambda K_sigma) phi = 0 (-K_sigma phi = mu K phi, lambda = 1 / mu: ARPACK regular mode, 'LA',
        K^-1 by one LU of the symmetrically scaled K); mode 1 shown."""
        import scipy.sparse
        import scipy.sparse.linalg

        from ...fem.line_fem import _equilibration, _scaled
        count = int(n_modes)
        if count < 1:
            raise ValueError(f'{self._label()}: n_modes must be >= 1, got {n_modes!r}')
        started = time.perf_counter()
        self._static_solve()
        forces = self._membrane_forces(self._u)
        tensor = np.stack([forces[:, [0, 2]], forces[:, [2, 1]]], axis=1)                       # (m, 2, 2)
        pair = self._area[:, None, None] * np.einsum('mkd,mde,mle->mkl', self._gradients, tensor, self._gradients)
        m = len(self.elements)
        block = np.zeros((m, 18, 18))
        for component in range(3):
            block[:, component::6, component::6] = pair
        geometric = scipy.sparse.csr_matrix((block.ravel(), (self._rows, self._columns)),
                                            shape=(self.n_dofs, self.n_dofs))
        free = self._free()
        wanted = min(count, free.size - 1)
        stiffness = self.stiffness[free][:, free].tocsr()
        scale = _equilibration(stiffness)
        stiffness = _scaled(stiffness, scale).tocsc()
        pencil = _scaled(-geometric[free][:, free].tocsr(), scale)
        if not np.any(pencil.data):
            raise ValueError(f'{self._label()}: no membrane force in the static state: apply an in-plane load')
        factor = scipy.sparse.linalg.splu(stiffness)
        shape = stiffness.shape
        inverse = scipy.sparse.linalg.LinearOperator(shape, matvec=factor.solve, dtype=np.float64)
        mu, vectors = scipy.sparse.linalg.eigsh(pencil, k=wanted, M=stiffness, Minv=inverse, which='LA')
        top = float(np.max(np.abs(mu))) if mu.size else 0.0
        positive = np.flatnonzero(mu > MU_FLOOR * top)
        order = positive[np.argsort(-mu[positive])][:count]
        modes = []
        for index in order:
            full = np.zeros(self.n_dofs)
            full[free] = scale * vectors[:, index]
            modes.append(BucklingMode(load_factor=float(1.0 / mu[index]), displacement=self._peak_normalised(full)))
        warnings = []
        if len(modes) < count:
            warnings.append(f'{len(modes)} of {count} positive buckling load factors found: the shell is mostly in '
                            'tension (the reversed load may buckle) or has too few free dofs')
        seconds = time.perf_counter() - started
        self.buckling_solve = BucklingSolve(modes, {
            'n_requested': count, 'n_free': int(free.size), 'eigenvalues_requested': int(wanted),
            'eigenvalues_converged': int(mu.size), 'negative': int(mu.size - positive.size),
            'operator_applications': 0, 'factor_seconds': 0.0, 'eigen_seconds': seconds, 'wall_seconds': seconds,
            'warnings': warnings})
        self.n_buckling_solves += 1
        self.selected_resonance = None
        if modes:
            self.select_buckling_mode(1)
        return self.buckling_solve

    def select_buckling_mode(self, number):
        if self.buckling_solve is None or not 1 <= int(number) <= len(self.buckling_solve.modes):
            raise ValueError(f'{self._label()}: no buckling mode {number}')
        self.selected_buckling_mode = int(number)
        self._shown = self.buckling_solve.modes[number - 1].displacement
        self._outputs = None

    # --- outputs ------------------------------------------------------------------

    def _nodal(self, displacement, component) -> np.ndarray:
        """(n_points,) nodal value of a DOF_NAMES component, 'displacement' or 'u_normal'."""
        nodes = displacement.reshape(-1, COMPONENTS)
        if component == 'displacement':
            return np.linalg.norm(nodes[:, :3], axis=1)
        if component == 'u_normal':
            return np.einsum('ni,ni->n', nodes[:, :3], self._node_normals)
        return nodes[:, _NODAL[component]]

    def _ensure_outputs(self) -> dict:
        """{field: (n_elements,) values}: element means of the nodal fields, the constant membrane forces and moments
        and the shear force at the centroid in the facet frame (0 off the shell)."""
        if self._outputs is None:
            if self.elements is None:
                raise RuntimeError(f'{self._label()}: not assembled yet')
            shown = self._shown
            local = self._local_dofs(shown)
            membrane = np.einsum('mab,mbi,mi->ma', self._membrane_modulus, self._membrane, local)
            bending = local[:, _BENDING_INDEX] * _BENDING_SIGN[None, :]
            blocks = self._blocks
            moments = np.einsum('mab,mbi,mi->ma', blocks.modulus, blocks.bending, bending)
            shear = self._shear[:, None] * np.einsum('mqdi,mi->md', blocks.shear_strain, bending) / 3.0
            columns = {name: self._nodal(shown, name)[self._corners].mean(axis=1)
                       for name in ('displacement', 'u_normal', *DOF_NAMES)}
            columns.update({'membrane_11': membrane[:, 0], 'membrane_22': membrane[:, 1],
                            'membrane_12': membrane[:, 2], 'moment_11': moments[:, 0], 'moment_22': moments[:, 1],
                            'moment_12': moments[:, 2], 'shear_1': shear[:, 0], 'shear_2': shear[:, 1]})
            outputs = {}
            for name, values in columns.items():
                full = np.zeros(self.domain.n_elements)
                full[self.elements] = values
                outputs[name] = full
            self._outputs = outputs
        return self._outputs

    def fem_field(self, component) -> tuple:
        """(P0 DofMap, per-element values) of a component."""
        from ...fem.dofs import lagrange_dofs
        if component not in FIELD_INFOS:
            raise ValueError(f"{self._label()} has no field '{component}'")
        if self._element_map is None:
            self._element_map = lagrange_dofs(self.domain.mesh, 0)
        return self._element_map, self._ensure_outputs()[component]

    def value_at_node(self, node, component) -> float:
        """Displacements and rotations: the nodal value; forces and moments: the mean over the shell elements at the
        node."""
        if component in _NODAL or component in ('displacement', 'u_normal'):
            return float(self._nodal(self._shown, component)[node])
        touching = np.flatnonzero(np.any(self._corners == node, axis=1))
        if not touching.size:
            raise ValueError(f'{self._label()}: probe node {node} touches no shell element')
        return float(self._ensure_outputs()[component][self.elements[touching]].mean())

    def _record_probes(self, t, replace_same_time):
        for probe, node in self.probes:
            probe.record_value(np.float32(self.value_at_node(node, probe.field_component)), t, replace_same_time)
