"""Reissner-Mindlin plate (type plate, definition_plate.py) on 2D triangle meshes: the flat plate in the x, y plane with
deflection w along z and normal rotations (beta_x, beta_y) (in-plane displacement z beta) per node, MITC3 elements
(P1 w and beta; the transverse shear strain gamma = grad w + beta interpolated in the lowest-order Nedelec space by its
tangential values at the edge midpoints: no shear locking for thin plates), the thickness a physics setting. Stationary
(pressure and point forces) and eigenfrequency (consistent mass rho h, rotary inertia rho h^3 / 12) studies. Host
numpy assembly, scipy sparse solves."""
# Bending: kappa = (d beta_x/dx, d beta_y/dy, d beta_x/dy + d beta_y/dx), M = D_b kappa, D_b = D [[1, nu, 0], [nu, 1,
# 0], [0, 0, (1 - nu) / 2]], D = E h^3 / (12 (1 - nu^2)): for a thin plate beta -> -grad w, so M_xx = -D (w_xx + nu
# w_yy) (positive when the plate curves down along x under an upward load). Shear: Q = kappa G h gamma_h, gamma_h =
# sum_e g_e N_e with the Whitney functions N_e = l_i grad l_j - l_j grad l_i of the element edges (i -> j) and g_e =
# (w_j - w_i) + (x_j - x_i) . (beta_i + beta_j) / 2 (the tangential strain at the edge midpoint times the edge length);
# integrated by the edge-midpoint rule (exact for the quadratic integrand). Supports: clamped (w, beta_x, beta_y),
# simply supported = 'hard' on outer faces (w and the rotation along the face: beta_y on x faces, beta_x on y faces;
# object outlines hold w only: 'soft'), symmetry on outer faces (the rotation across the face: beta_x on x faces).
# mitc3_blocks is shared with the shell type (shell.py: membrane, curved surfaces). Not here: membrane action (no
# in-plane dofs), time dependence, plate on elastic foundation, P2 / MITC6 elements.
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

COMPONENTS = 3            # w, beta_x, beta_y per node
SUPPORT_KINDS = ('clamped', 'simply_supported', 'symmetry')
_EDGES = ((0, 1), (1, 2), (2, 0))
FIELD_INFOS = {info.name: info for info in (
    FieldInfo('w', 'Deflection w', unit='m', signed=True, cmap='RdBu_r', primary=True),
    FieldInfo('rotation_x', 'Rotation beta_x', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('rotation_y', 'Rotation beta_y', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_xx', 'Bending moment M_xx', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_yy', 'Bending moment M_yy', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_xy', 'Twisting moment M_xy', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_x', 'Shear force Q_x', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_y', 'Shear force Q_y', unit='N/m', signed=True, cmap='RdBu_r'),
)}


@dataclass(frozen=True, eq=False)
class PlateResonance:
    """One undamped mode: frequency [Hz], angular frequency [rad/s], shape over every dof (peak |w| 1 m, positive)."""
    frequency: float
    omega: float
    displacement: np.ndarray

    def text(self) -> str:
        return f'f = {self.frequency:.6g} Hz'


@dataclass(frozen=True, eq=False)
class PlateEigenSolve:
    resonances: list
    info: dict

    def summary(self) -> str:
        info = self.info
        return (f"{len(self.resonances)} of {info['n_requested']} plate modes nearest {info['target_frequency']:.6g} "
                f"Hz: {info['n_free']:,} free dofs ({info['eigen_seconds']:.3g} s)")


@dataclass(frozen=True, eq=False)
class PlateSupport:
    name: str
    dofs: np.ndarray    # flat held dof indices


@dataclass(frozen=True, eq=False)
class Mitc3Blocks:
    """Per-element MITC3 data of triangles in their own plane: stiffness (m, 9, 9) on local dofs 3 k + (w, beta_x,
    beta_y), area (m,), barycentric gradients (m, 3, 2), bending operator B (m, 3, 9), moduli D_b (m, 3, 3), shear
    strain operator at the edge midpoints (m, 3, 2, 9)."""
    stiffness: np.ndarray
    area: np.ndarray
    gradients: np.ndarray
    bending: np.ndarray
    modulus: np.ndarray
    shear_strain: np.ndarray


def triangle_gradients(points, label):
    """(area (m,), barycentric gradients (m, 3, 2)) of counterclockwise 2D triangles (m, 3, 2); ValueError for a
    degenerate or clockwise one."""
    edge_a, edge_b = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    twice_area = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
    if np.any(twice_area <= 0.0):
        raise ValueError(f'{label}: a triangle is degenerate or clockwise')
    # grad l_k = rot(x_{k+2} - x_{k+1}) / (2 A)
    opposite = points[:, [2, 0, 1]] - points[:, [1, 2, 0]]
    return 0.5 * twice_area, np.stack([-opposite[..., 1], opposite[..., 0]], axis=-1) / twice_area[:, None, None]


def mitc3_blocks(points, flexural, shear, nu, label) -> Mitc3Blocks:
    """MITC3 bending + transverse shear blocks (module header) of 2D triangles (m, 3, 2) with per-element D, kappa G h
    and nu."""
    m = len(points)
    area, gradients = triangle_gradients(points, label)
    # bending B (m, 3, 9): local dofs 3 k + (w, beta_x, beta_y)
    bending = np.zeros((m, 3, 9))
    bending[:, 0, 1::3] = gradients[..., 0]
    bending[:, 1, 2::3] = gradients[..., 1]
    bending[:, 2, 1::3] = gradients[..., 1]
    bending[:, 2, 2::3] = gradients[..., 0]
    modulus = np.zeros((m, 3, 3))
    modulus[:, 0, 0] = modulus[:, 1, 1] = flexural
    modulus[:, 0, 1] = modulus[:, 1, 0] = flexural * nu
    modulus[:, 2, 2] = flexural * (1.0 - nu) / 2.0
    stiffness = area[:, None, None] * np.einsum('mai,mab,mbj->mij', bending, modulus, bending)
    # shear: g_e (m, 3 edges, 9) and the Whitney functions at the edge midpoints (m, q 3, e 3, 2)
    tying = np.zeros((m, 3, 9))
    for index, (i, j) in enumerate(_EDGES):
        chord = points[:, j] - points[:, i]
        tying[:, index, 3 * j] += 1.0
        tying[:, index, 3 * i] -= 1.0
        for node in (i, j):
            tying[:, index, 3 * node + 1] += 0.5 * chord[:, 0]
            tying[:, index, 3 * node + 2] += 0.5 * chord[:, 1]
    midpoints = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])   # barycentrics of the 3 points
    whitney = np.empty((m, 3, 3, 2))
    for index, (i, j) in enumerate(_EDGES):
        whitney[:, :, index] = (midpoints[None, :, i, None] * gradients[:, None, j]
                                - midpoints[None, :, j, None] * gradients[:, None, i])
    strain = np.einsum('mqed,mei->mqdi', whitney, tying)   # gamma_h at the points (m, q, 2, 9)
    stiffness += (shear * area / 3.0)[:, None, None] * np.einsum('mqdi,mqdj->mij', strain, strain)
    return Mitc3Blocks(stiffness, area, gradients, bending, modulus, strain)


class MindlinPlatePhysics(PhysicsSolver):
    """MITC3 Reissner-Mindlin plate on the window elements with youngs_modulus > 0 (module header)."""

    def __init__(self, domain, thickness=1e-3, shear_correction=5.0 / 6.0, target_frequency=0.0):
        for label, value in (('thickness', thickness), ('shear_correction', shear_correction)):
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f'plate: {label} must be finite and > 0, got {value!r}')
        if not (math.isfinite(float(target_frequency)) and float(target_frequency) >= 0.0):
            raise ValueError(f'plate: target_frequency must be finite and >= 0, got {target_frequency!r}')
        self.thickness = float(thickness)
        self.shear_correction = float(shear_correction)
        self.target_frequency = float(target_frequency)
        self.material_schema = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0}
        self.prepare(domain)   # features add supports / loads right after create, before finalize

    def _label(self):
        return f"plate '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self._label()}: needs a triangle mesh, got {domain.grid_kind}')
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        self.n_points = int(mesh.n_points)
        self.n_dofs = COMPONENTS * self.n_points
        self._window = np.asarray(to_host(domain.window_elements()), dtype=bool)
        self.held = np.zeros(self.n_dofs, dtype=bool)
        self.supports = []
        self._pressures = []      # per-element arrays [Pa]
        self._point_forces = []   # (node, force [N])
        self.probes = []          # (FieldProbe, node)
        self.eigen_solve = None
        self.selected_resonance = None
        self.n_static_solves = self.n_eigen_solves = 0
        self._solved = False
        self._dirty = True
        self._u = np.zeros(self.n_dofs)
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
        return None

    def work_counters(self) -> dict:
        return {'static_solves': self.n_static_solves, 'eigen_solves': self.n_eigen_solves}

    # --- features --------------------------------------------------------------

    def add_support(self, name, kind, face_edges, outline_edges) -> PlateSupport:
        """Hold dofs on the nodes of mesh edges: face_edges {face: edges} of outer faces, outline_edges object
        outline / line edges (module header for what each kind holds)."""
        if kind not in SUPPORT_KINDS:
            raise ValueError(f"{self._label()}: support kind must be one of {', '.join(SUPPORT_KINDS)}, got {kind!r}")
        edges = self.domain.mesh.edges
        held = []
        for face, face_edge_ids in face_edges.items():
            nodes = np.unique(edges[np.asarray(face_edge_ids, dtype=np.int64)].ravel())
            across, along = (1, 2) if face in ('x_lo', 'x_hi') else (2, 1)   # beta_x across an x face
            components = {'clamped': (0, 1, 2), 'simply_supported': (0, along), 'symmetry': (across,)}[kind]
            held.extend(COMPONENTS * nodes[:, None] + np.asarray(components)[None, :])
        if len(outline_edges):
            if kind == 'symmetry':
                raise ValueError(f"{self._label()}: symmetry '{name}' acts on outer faces only")
            nodes = np.unique(edges[np.asarray(outline_edges, dtype=np.int64)].ravel())
            components = (0, 1, 2) if kind == 'clamped' else (0,)
            held.extend(COMPONENTS * nodes[:, None] + np.asarray(components)[None, :])
        dofs = np.unique(np.concatenate([np.ravel(block) for block in held])) if held else np.zeros(0, np.int64)
        if not dofs.size:
            raise ValueError(f"{self._label()}: support '{name}' selects no mesh edge")
        self.held[dofs] = True
        support = PlateSupport(name, dofs)
        self.supports.append(support)
        self._dirty = True
        return support

    def add_pressure(self, pressure) -> None:
        """Pressure along +z [Pa]: a number or a per-element array (0 off the selection)."""
        values = np.asarray(to_host(pressure), dtype=np.float64)
        values = values.reshape(-1) if values.ndim else np.full(self.domain.n_elements, float(values))
        if values.size != self.domain.n_elements or not np.all(np.isfinite(values)):
            raise ValueError(f'{self._label()}: the pressure must be finite, one value per mesh element')
        self._pressures.append(values)
        self._dirty = True

    def add_point_force(self, node, force) -> None:
        self._point_forces.append((int(node), float(force)))
        self._dirty = True

    def add_probe(self, node, component) -> FieldProbe:
        if component not in FIELD_INFOS:
            raise ValueError(f"plate probe component {component!r} is not one of {', '.join(FIELD_INFOS)}")
        probe = FieldProbe(int(node), 0, component)
        self.probes.append((probe, int(node)))
        return probe

    def reaction(self, support) -> float:
        """Total transverse force F_z [N] the support exerts on the plate in the last static solve."""
        if not self._solved:
            raise ValueError(f"support '{support.name}': not solved yet")
        held_w = support.dofs[support.dofs % COMPONENTS == 0]
        return float(self._reaction[held_w].sum())

    # --- assembly ----------------------------------------------------------------

    def _assemble(self):
        """MITC3 stiffness, consistent mass and the load vector on the plate elements; rigid-motion check."""
        import scipy.sparse
        materials = self.domain.materials
        youngs = np.asarray(to_host(materials.youngs_modulus), dtype=np.float64).reshape(-1)
        poisson = np.asarray(to_host(materials.poisson_ratio), dtype=np.float64).reshape(-1)
        rho = np.asarray(to_host(materials.rho), dtype=np.float64).reshape(-1)
        plate = self._window & (youngs > 0.0)
        if not plate.any():
            raise ValueError(f'{self._label()}: no window element has youngs_modulus > 0')
        if np.any((poisson[plate] <= -1.0) | (poisson[plate] >= 0.5)):
            raise ValueError(f'{self._label()}: poisson_ratio must lie in (-1, 0.5) on every plate element')
        self.elements = np.flatnonzero(plate)
        mesh = self.domain.mesh
        corners = mesh.triangles[self.elements][:, :3].astype(np.int64)
        points = np.asarray(mesh.points, dtype=np.float64)[corners]            # (m, 3, 2)
        e, nu = youngs[self.elements], poisson[self.elements]
        thickness = self.thickness
        flexural = e * thickness ** 3 / (12.0 * (1.0 - nu ** 2))
        shear = self.shear_correction * e / (2.0 * (1.0 + nu)) * thickness
        blocks = mitc3_blocks(points, flexural, shear, nu, self._label())
        stiffness, area = blocks.stiffness, blocks.area
        m = len(self.elements)
        bending, modulus, strain = blocks.bending, blocks.modulus, blocks.shear_strain
        self._bending, self._modulus, self._shear_strain, self._shear = bending, modulus, strain, shear
        dofs = (COMPONENTS * corners[:, :, None] + np.arange(COMPONENTS)[None, None, :]).reshape(m, 9)
        self._element_dofs = dofs
        p1_mass = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
        mass = np.zeros((m, 9, 9))
        surface = rho[self.elements] * thickness * area
        mass[:, 0::3, 0::3] = surface[:, None, None] * p1_mass
        rotary = rho[self.elements] * thickness ** 3 / 12.0 * area
        for component in (1, 2):
            mass[:, component::3, component::3] = rotary[:, None, None] * p1_mass
        rows = np.repeat(dofs, 9, axis=1).ravel()
        columns = np.tile(dofs, (1, 9)).ravel()
        shape = (self.n_dofs, self.n_dofs)
        self.stiffness = scipy.sparse.csr_matrix((stiffness.ravel(), (rows, columns)), shape=shape)
        self.mass = scipy.sparse.csr_matrix((mass.ravel(), (rows, columns)), shape=shape)
        loads = np.zeros(self.n_dofs)
        for pressure in self._pressures:
            np.add.at(loads, COMPONENTS * corners, (pressure[self.elements] * area / 3.0)[:, None])
        for node, force in self._point_forces:
            loads[COMPONENTS * node] += force
        self._loads = loads
        used = np.zeros(self.n_points, dtype=bool)
        used[corners.ravel()] = True
        self._unused = np.repeat(~used, COMPONENTS)   # off-plate nodes: held at 0 (no element touches them)
        self._outputs = None
        self._dirty = False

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
            raise ValueError(f'{self._label()}: singular plate system: the supports leave a rigid motion (hold w on a '
                             'line or at three points not in a line)')
        self._u = solution
        self._reaction = self.stiffness @ solution - self._loads
        self.n_static_solves += 1
        self._solved = True
        self.selected_resonance = None
        self._shown = solution
        self._outputs = None

    def solve_eigenfrequencies(self, n_resonances):
        """PlateEigenSolve of the n_resonances modes nearest target_frequency (shift-invert eigsh of K - omega^2 M on
        the free dofs); mode 1 shown."""
        import scipy.sparse.linalg
        if self._dirty:
            self._assemble()
        rho = np.asarray(to_host(self.domain.materials.rho), dtype=np.float64).reshape(-1)
        if np.any(~(rho[self.elements] > 0.0)):
            raise ValueError(f'{self._label()}: an eigenfrequency solve needs rho > 0 on every plate element')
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
            w = full[0::3]
            peak = int(np.argmax(np.abs(w)))
            if not abs(w[peak]) > 0.0:
                raise ValueError(f'{self._label()}: a mode without deflection')
            omega = math.sqrt(float(values[index]))
            resonances.append(PlateResonance(omega / (2.0 * math.pi), omega, full / w[peak]))
        self.eigen_solve = PlateEigenSolve(resonances, {
            'n_requested': count, 'n_free': int(free.size), 'target_frequency': self.target_frequency,
            'eigen_seconds': time.perf_counter() - started, 'warnings': []})
        self.n_eigen_solves += 1
        self._solved = True
        self.select_resonance(1)
        return self.eigen_solve

    def select_resonance(self, number):
        if self.eigen_solve is None or not 1 <= int(number) <= len(self.eigen_solve.resonances):
            raise ValueError(f'{self._label()}: no resonance {number}')
        self.selected_resonance = int(number)
        self._shown = self.eigen_solve.resonances[number - 1].displacement
        self._outputs = None

    # --- outputs ------------------------------------------------------------------

    def _ensure_outputs(self) -> dict:
        """{field: (n_elements,) values}: element means of w and the rotations, the constant moments and the shear
        force at the centroid (0 off the plate)."""
        if self._outputs is None:
            if self.elements is None:
                raise RuntimeError(f'{self._label()}: not assembled yet')
            local = self._shown[self._element_dofs]                     # (m, 9)
            moments = np.einsum('mab,mbi,mi->ma', self._modulus, self._bending, local)
            shear = self._shear[:, None] * np.einsum('mqdi,mi->md', self._shear_strain, local) / 3.0
            columns = {'w': local[:, 0::3].mean(axis=1), 'rotation_x': local[:, 1::3].mean(axis=1),
                       'rotation_y': local[:, 2::3].mean(axis=1), 'moment_xx': moments[:, 0],
                       'moment_yy': moments[:, 1], 'moment_xy': moments[:, 2], 'shear_x': shear[:, 0],
                       'shear_y': shear[:, 1]}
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
        """w and the rotations: the nodal dof; moments and shear: the mean over the plate elements at the node."""
        index = {'w': 0, 'rotation_x': 1, 'rotation_y': 2}.get(component)
        if index is not None:
            return float(self._shown[COMPONENTS * node + index])
        corners = self.domain.mesh.triangles[self.elements][:, :3]
        touching = np.flatnonzero(np.any(corners == node, axis=1))
        if not touching.size:
            raise ValueError(f'{self._label()}: probe node {node} touches no plate element')
        return float(self._ensure_outputs()[component][self.elements[touching]].mean())

    def _record_probes(self, t, replace_same_time):
        for probe, node in self.probes:
            probe.record_value(np.float32(self.value_at_node(node, probe.field_component)), t, replace_same_time)
