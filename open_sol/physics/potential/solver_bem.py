"""electrostatics_bem on a triangle (planar or axisymmetric (r, z) 2D) or tetrahedron (3D) mesh
(ElectrostaticsBEMPhysics): conductors in an unbounded homogeneous dielectric by Laplace boundary elements on the
conductor surfaces (fem.bem_laplace), a dense (Cholesky) or H-matrix (ACA + block-Jacobi CG, fem.bem_hmatrix)
Galerkin single-layer solve of one column per conductor, the Maxwell capacitance matrix, conductor potentials and
charges for voltage / floating / charge drives, the panel charge density, the stored energy, probes and the field at
the dielectric element centroids (display). The mesh only carries the conductor surfaces and the display: its window
is no boundary. Host numpy / scipy on every backend (the gpu backend too; state fields on the Domain's array
module)."""
# Unknowns: the surface charge density sigma, constant per panel (every mesh face / edge between a conductor element
# and a non-conductor element, split 4^level (3D, on the curved P2 face) or 2^level (2D, along the P2 edge) times).
# Galerkin: int_i (V sigma) dS = int_i phi dS on every panel i, V sigma(x) = int G(x, y) sigma(y) dS_y with
#   3D G = 1 / (4 pi eps r) (ground at infinity), 2D G = -ln(r / R0) / (2 pi eps);
#   axisymmetric (r, z): every conductor edge (but those on the axis x = r = 0, where the conductor continues) is a
#   ring panel (fem.bem_laplace ring panels): the 3D G on the surfaces of revolution, dS = 2 pi r ds (the ring kernel
#   2 K(m) / (pi R+) / (4 pi eps) per unit ring charge), so everything below runs as in 3D (C in F, charges in C,
#   ground at infinity or the plane z = ground_position; a model mirror plane z = const stays refused: no symmetry
#   images);
#   ground plane (coordinate z in 3D, y in 2D (axisymmetric: z) = ground_position): G(x, y) - G(x, P y), P the mirror
#   (sign -1 images; no R0 needed in 2D).
# The right-hand sides are the conductor columns B (B_ik = a_i on the panels of conductor k; ring panels: the ring
# areas): Y = A^-1 B, C0 = B^T Y. 3D, axisymmetric and planar 2D with a ground plane: C = C0 (potentials relative to
# infinity / the plane). Planar 2D without one (the gauge): a net line charge has a ln r potential with no finite
# value at infinity, so the total charge is held at 0 and the potential at infinity c is a free constant:
# A sigma + c l = B v, l^T sigma = 0 gives sigma = Y (v - c 1), c = 1^T C0 v / 1^T C0 1, Q = C v with the neutral
# projection C = C0 - (C0 1)(1^T C0) / (1^T C0 1) (independent of R0, rows summing to 0: per-length capacitances
# between conductors, none to infinity). That needs >= 2 conductors and a voltage-driven one (the potential level); a
# single isolated planar 2D conductor has no finite capacitance (refused).
# Floating / charge drives: Q = C v solved for their potentials (terminal_network.solve_units: the voltage-driven
# conductors known, the others free). Energy W = v . Q / 2.
# Methods (resolve_method): 'dense' assembles the lower triangle and factors it in place (8 n^2 bytes, n^3 / 3 flops);
# 'aca' an H-matrix (near leaf blocks exact, far blocks by ACA to aca_tolerance; ~O(n log n) values) solved for all
# conductor columns at once by block-Jacobi PCG to CG_TOLERANCE_FACTOR x aca_tolerance; 'auto' dense up to
# AUTO_DENSE_PANELS panels. The H-matrix is dropped after the solve like the dense factor (Y is kept).
# Field sums at points (evaluate: mesh centroids, probes): dense, or fewer than FAST_FIELD_PAIRS points x panels, the
# direct sum (fem.bem_laplace.point_sums); aca beyond, fem.bem_hmatrix.point_sums_hmatrix on the kept panel cluster tree
# (near leaf pairs exact, far pairs by ACA of the stacked potential / field rows to aca_tolerance).
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import DTYPE, EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.host_memory import available_bytes
from ...core.iteration_log import IterationStream, active_log
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.bem_hmatrix import (CG_TOLERANCE_FACTOR, HMatrix, aca_rank_model, block_tree, cluster_tree,
                                 point_sums_hmatrix)
from ...fem.bem_laplace import (FOUR_PI, cholesky_columns, galerkin_lower, laplace_panels, log_capacity_radius,
                                point_sums)
from .terminal_network import solve_units

DRIVES = ('voltage', 'floating', 'charge')
METHODS = ('auto', 'dense', 'aca')
AUTO_DENSE_PANELS = 4_000    # method 'auto': dense up to this many panels (128 MB, ~2e10 flops), ACA beyond
MAX_PANELS = {'dense': 20_000, 'aca': 200_000}   # max_panels 0: the limit of the resolved method (dense 3.2 GB)
ACA_TOLERANCE = 1e-4         # default relative ACA tolerance per far block
MAX_REFINEMENT = 3
DENSE_COPIES = 1             # n x n float64 arrays alive at once (assembled and factored in place)
FAST_FIELD_PAIRS = 10_000_000   # method aca: field points x panels above this go through point_sums_hmatrix


def fast_field(method, points, panels) -> bool:
    """Whether the field sums at `points` points of `panels` panels take fem.bem_hmatrix.point_sums_hmatrix (resolved
    method 'aca' and more than FAST_FIELD_PAIRS pairs) rather than the direct sum (evaluate, estimators)."""
    return method == 'aca' and float(points) * float(panels) > FAST_FIELD_PAIRS


def resolve_method(method, panels) -> str:
    """'dense' or 'aca' of a method setting (METHODS) for a panel count: 'auto' is dense up to AUTO_DENSE_PANELS."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}")
    if method == 'auto':
        return 'dense' if panels <= AUTO_DENSE_PANELS else 'aca'
    return method


def panel_limit(method, max_panels) -> int:
    """The panel limit of a resolved method: max_panels, or MAX_PANELS of the method when it is 0."""
    return int(max_panels) or MAX_PANELS[method]


def hmatrix_bytes(blocks, dimensions, tolerance, conductors) -> float:
    """Host bytes of the H-matrix solve of a BlockTree (the finalize check): the near blocks, the padded diagonal
    blocks and their inverses (exact), the far factors at fem.bem_hmatrix.aca_rank_model per block (uncalibrated; the
    recompressed ranks are lower, so this is an upper estimate) and the CG vectors (x, r, z, p, A p, b per
    conductor)."""
    leaves = int(blocks.tree.leaves.size)
    padded = 2.0 * leaves * blocks.leaf_width ** 2
    far = float(blocks.far_extent) * aca_rank_model(dimensions, tolerance, blocks.eta)
    return 8.0 * (blocks.near_values + padded + far + 6.0 * blocks.tree.count * conductors)
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)


def _field_info(name, label, unit, signed=True, primary=False):
    return FieldInfo(name, label, unit=unit, signed=signed, cmap='RdBu_r' if signed else 'viridis', primary=primary)


FIELD_INFOS = {
    'V': _field_info('V', 'Electric potential', 'V', primary=True),
    'E_x': _field_info('E_x', 'Electric field x', 'V/m'),
    'E_y': _field_info('E_y', 'Electric field y', 'V/m'),
    'E_z': _field_info('E_z', 'Electric field z', 'V/m'),
    'e_abs': _field_info('e_abs', 'Electric field magnitude', 'V/m', signed=False),
    'sigma_s': _field_info('sigma_s', 'Surface charge density', 'C/m^2'),
}


def state_names(dimensions) -> tuple:
    """Per-element state fields: V, E components, |E| (dielectric element centroids; conductors V_k and 0) and the
    surface charge density (conductor elements beside the surface: the area mean of their panels, else 0)."""
    components = ('E_x', 'E_y', 'E_z')[:int(dimensions)]
    return ('V', *components, 'e_abs', 'sigma_s')


def single_layer_scales(dimensions, permittivity, panels, image) -> tuple:
    """(scale, shift) of fem.bem_laplace.galerkin_lower: 3D and ring panels 1 / (4 pi eps); planar 2D -1 / (2 pi eps)
    and, without image panels, the ln(R0) / (2 pi eps) shift of the kernel -ln(r / R0) / (2 pi eps) (module
    header)."""
    if dimensions == 3 or panels.axisymmetric:
        return 1.0 / (FOUR_PI * permittivity), 0.0
    scale = -1.0 / (2.0 * math.pi * permittivity)
    if image is not None:
        return scale, 0.0
    return scale, math.log(log_capacity_radius(panels)) / (2.0 * math.pi * permittivity)


def conductor_columns(panels, panel_conductor, n_conductors, permittivity, *, image=None, neutral=False, counts=None,
                      timings=None, method='dense', aca_tolerance=ACA_TOLERANCE, blocks=None, statistics=None,
                      record=None) -> tuple:
    """(Y = A^-1 B (n_panels, n_conductors), C0 = B^T Y, Maxwell matrix C) of fem.bem_laplace panels whose conductor
    index is panel_conductor (module header; ring panels: axisymmetric; neutral: the planar 2D gauge without a ground
    plane). method 'dense' or
    'aca' (resolve_method first); aca: aca_tolerance, blocks (a fem.bem_hmatrix.BlockTree of these panels; None: built
    here), record(iteration, residual) per CG iteration. counts / timings / statistics (dicts, updated): listed pairs
    per tier; 'assembly' and 'factor' (dense) or 'cg' (aca) seconds; aca: the H-matrix counts and 'cg_iterations'."""
    panel_conductor = np.asarray(panel_conductor, dtype=np.int64).reshape(-1)
    if panel_conductor.size != panels.count or np.any(panel_conductor < 0) or np.any(panel_conductor >= n_conductors):
        raise ValueError(f'every one of the {panels.count:,} panels needs a conductor index in [0, {n_conductors})')
    if neutral and panels.axisymmetric:
        raise ValueError('the planar 2D gauge (neutral) does not apply to axisymmetric ring panels')
    if neutral and n_conductors < 2:
        raise ValueError('a single isolated conductor in planar 2D has no finite capacitance (its potential grows like '
                         'ln r): add a second conductor or the ground plane')
    if method not in ('dense', 'aca'):
        raise ValueError(f"method must be 'dense' or 'aca' (resolve_method), got {method!r}")
    timings = {} if timings is None else timings
    started = time.perf_counter()
    scale, shift = single_layer_scales(panels.dimensions, permittivity, panels, image)
    incidence = np.zeros((panels.count, int(n_conductors)))
    incidence[np.arange(panels.count), panel_conductor] = panels.measure
    if method == 'dense':
        matrix = galerkin_lower(panels, scale=scale, image=image, shift=shift, counts=counts)
        timings['assembly'] = time.perf_counter() - started
        started = time.perf_counter()
        columns = cholesky_columns(matrix, incidence)
        del matrix
        timings['factor'] = time.perf_counter() - started
    else:
        if blocks is None:
            blocks = block_tree(cluster_tree(panels))
        hmatrix = HMatrix(panels, blocks, scale=scale, image=image, shift=shift, tolerance=aca_tolerance,
                          counts=counts)
        timings['assembly'] = time.perf_counter() - started
        started = time.perf_counter()
        columns, iterations = hmatrix.solve(incidence, record=record)
        timings['cg'] = time.perf_counter() - started
        if statistics is not None:
            statistics.update(hmatrix.statistics(), cg_iterations=iterations)
        del hmatrix
        if not np.all(np.isfinite(columns)):
            raise ValueError('the single-layer solve gave non-finite charges')
    unneutral = incidence.T @ columns
    unneutral = 0.5 * (unneutral + unneutral.T)
    if not neutral:
        return columns, unneutral, unneutral
    row = unneutral.sum(axis=1)
    return columns, unneutral, unneutral - np.outer(row, row) / row.sum()


def potential_at_infinity(unneutral, voltages) -> float:
    """The free constant c = 1^T C0 v / 1^T C0 1 of the planar 2D gauge (module header)."""
    row = np.asarray(unneutral).sum(axis=1)
    return float(row @ np.asarray(voltages) / row.sum())


def conductor_solution(capacitance, drives, values) -> tuple:
    """(voltages, charges) of conductors with drives (DRIVES) and values (voltage / charge; floating: charge 0) on the
    Maxwell matrix q = C v: the voltage-driven potentials known, the others solved for their charges
    (terminal_network.solve_units); ValueError when they are not determined (planar 2D gauge without a voltage)."""
    capacitance = np.asarray(capacitance, dtype=np.float64)
    known = [index for index, drive in enumerate(drives) if drive == 'voltage']
    free = [index for index, drive in enumerate(drives) if drive != 'voltage']
    voltages = np.zeros(len(drives))
    voltages[known] = [float(values[index]) for index in known]
    if free:
        order = known + free
        targets = np.array([0.0 if drives[index] == 'floating' else float(values[index]) for index in free])
        try:
            voltages[order] = solve_units(capacitance[np.ix_(free, order)], np.zeros(len(free)), targets,
                                          voltages[known])
        except ValueError as exc:
            raise ValueError(f'the floating / charge conductors are not determined ({exc})') from None
    return voltages, capacitance @ voltages


@dataclass(eq=False)
class Conductor:
    """Runtime object of a conductor feature: drive (DRIVES), value (voltage [V] or charge [C, 2D C/m]; floating 0),
    the solved potential and charge."""
    name: str
    drive: str
    value: float
    index: int
    voltage: float = math.nan
    charge: float = math.nan


@dataclass(eq=False)
class FieldProbe:
    """Runtime object of a potential_probe: the point and the last solved values {V, E_x, ..., e_abs}."""
    name: str
    point: np.ndarray
    values: dict = field(default_factory=dict)


class ElectrostaticsBEMPhysics(PhysicsSolver):
    """Laplace BEM of conductors (module header): conductors by add_conductor (element masks; the later call wins an
    element), probes by add_probe; the panels (and the H-matrix block tree) are made at finalize, the dense matrix /
    H-matrix at the first solve. method: METHODS ('auto' resolved at finalize by the panel count); max_panels 0: the
    resolved method's MAX_PANELS. axisymmetric: triangles in the (r, z) half-plane (x = r >= 0, x = 0 the axis): ring
    panels (module header)."""

    name = 'electrostatics_bem'
    type_label = 'electrostatics_bem'
    material_schema = {}
    coordinate_grids = ('cartesian',)

    def __init__(self, domain, *, eps_r=1.0, panel_refinement=0, ground_plane=False, ground_position=0.0,
                 field_output=True, method='auto', aca_tolerance=ACA_TOLERANCE, max_panels=0, axisymmetric=False):
        if not (math.isfinite(eps_r) and eps_r > 0.0):
            raise ValueError(f'{self.type_label}: eps_r must be finite and > 0, got {eps_r!r}')
        if not 0 <= int(panel_refinement) <= MAX_REFINEMENT:
            raise ValueError(f'{self.type_label}: panel_refinement must lie in [0, {MAX_REFINEMENT}], got '
                             f'{panel_refinement!r}')
        if int(max_panels) < 0:
            raise ValueError(f'{self.type_label}: max_panels must be >= 0 (0: automatic), got {max_panels!r}')
        if method not in METHODS:
            raise ValueError(f"{self.type_label}: method must be one of {', '.join(METHODS)}, got {method!r}")
        if not 0.0 < float(aca_tolerance) < 1.0:
            raise ValueError(f'{self.type_label}: aca_tolerance must lie in (0, 1), got {aca_tolerance!r}')
        self.eps_r = float(eps_r)
        self.panel_refinement = int(panel_refinement)
        self.ground_plane = bool(ground_plane)
        self.ground_position = float(ground_position)
        self.field_output = bool(field_output)
        self.max_panels = int(max_panels)
        self.method = method
        self.aca_tolerance = float(aca_tolerance)
        self.axisymmetric = bool(axisymmetric)   # Session ring-weights the derived values reading these fields
        self.finalize_notes = []
        self.prepare(domain)

    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        if domain.grid_kind not in _GRIDS:
            raise ValueError(f'{self._label()}: needs a triangle (2D) or tetrahedron (3D) mesh, got '
                             f'{domain.grid_kind}')
        self.domain = domain
        self.grid_kind = domain.grid_kind
        self.dimensions = 3 if domain.grid_kind == TETRAHEDRON_MESH else 2
        if self.axisymmetric and self.dimensions != 2:
            raise ValueError(f"{self._label()}: geometry 'axisymmetric' needs a 2D triangle mesh")
        self.xp = domain.xp
        self.mesh = domain.mesh
        if self.dimensions == 3:
            from ...fem.dofs3d import lagrange_dofs_3d
            self.element_map = lagrange_dofs_3d(self.mesh, 0)
        else:
            from ...fem.dofs import lagrange_dofs
            self.element_map = lagrange_dofs(self.mesh, 0)
        self.state_names = state_names(self.dimensions)
        self.fields = {name: self.xp.zeros(self.mesh.n_elements, dtype=DTYPE) for name in self.state_names}
        self.owner = np.full(self.mesh.n_elements, -1, dtype=np.int64)   # conductor index per element, -1 dielectric
        self.conductors = []
        self.probes = []
        self.panels = None
        self.image = None
        self.panel_conductor = None   # conductor index per panel
        self.panel_element = None     # conductor element beside each panel
        self.resolved_method = None   # 'dense' / 'aca' of the finalized panels
        self._blocks = None           # aca: the fem.bem_hmatrix.BlockTree of the panels
        self._columns = None          # Y = A^-1 B (n_panels, n_conductors)
        self._unneutral = None        # C0 (2D gauge: before the neutral projection)
        self.capacitance = None       # Maxwell matrix (n_conductors, n_conductors)
        self.density = None           # sigma per panel [C/m^2]
        self.potential_at_infinity = 0.0   # planar 2D without a ground plane: the free constant c (module header)
        self.electric_energy = 0.0
        self._dirty = True
        self.n_assemblies = 0
        self.n_solves = 0
        self.pair_counts = {}
        self.assembly_seconds = 0.0
        self.factor_seconds = 0.0
        self.field_seconds = 0.0
        self.cg_seconds = 0.0
        self.cg_iterations = 0
        self.hmatrix_counts = {}
        self.field_counts = {}        # the last point_sums_hmatrix statistics (fast field sums)

    @property
    def neutral(self) -> bool:
        """Planar 2D without a ground plane: total charge 0, the potential at infinity free (module header)."""
        return self.dimensions == 2 and not self.ground_plane and not self.axisymmetric

    @property
    def charge_unit(self) -> str:
        return 'C' if self.dimensions == 3 or self.axisymmetric else 'C/m'

    @property
    def capacitance_unit(self) -> str:
        return 'F' if self.dimensions == 3 or self.axisymmetric else 'F/m'

    @property
    def permittivity(self) -> float:
        return EPS0 * self.eps_r

    def finalize(self) -> None:
        """The conductor surface panels (module header); ValueError for a conductor without elements, a conductor face
        on the mesh's outer boundary (an open surface; axisymmetric: but the axis x = 0), touching conductors, panels on
        or below the ground plane, or
        more than the panel limit / more matrix memory than the host has (aca: the block tree is built here)."""
        if not self.conductors:
            raise ValueError(f'{self._label()}: no conductor: select the conductor domains with conductor features')
        present = np.bincount(self.owner[self.owner >= 0], minlength=len(self.conductors))
        empty = [conductor.name for conductor in self.conductors if present[conductor.index] == 0]
        if empty:
            raise ValueError(f"{self._label()}: conductor {', '.join(repr(name) for name in empty)} has no elements "
                             '(empty selection, or every domain claimed by a later conductor)')
        try:
            corners, element = (self._surface_3d() if self.dimensions == 3 else self._surface_2d())
            panels = laplace_panels(corners, axisymmetric=self.axisymmetric)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        method = resolve_method(self.method, panels.count)
        limit = panel_limit(method, self.max_panels)
        if panels.count > limit:
            work = (f'dense matrix {8.0 * panels.count ** 2 / 1e9:.3g} GB, factorisation '
                    f'~{panels.count ** 3 / 3e9:.3g} Gflop' if method == 'dense' else 'H-matrix with ACA')
            raise ValueError(f'{self._label()}: {panels.count:,} panels exceed the panel limit {limit:,} of method '
                             f"'{method}' ({work}): coarsen the mesh on the conductor surfaces, lower "
                             "panel_refinement, use method 'aca', or raise max_panels knowingly")
        blocks = None
        if method == 'dense':
            needed = 8.0 * panels.count * (panels.count + 2 * len(self.conductors))
        else:
            blocks = block_tree(cluster_tree(panels))
            needed = hmatrix_bytes(blocks, self.dimensions, self.aca_tolerance, len(self.conductors))
        room = available_bytes()
        if room is not None and needed > room:
            raise ValueError(f"{self._label()}: the {'dense boundary matrix' if method == 'dense' else 'H-matrix'} "
                             f'needs {needed / 1e9:.3g} GB of host memory, {room / 1e9:.3g} GB are available: coarsen '
                             'the conductor surfaces' + (", or use method 'aca'" if method == 'dense' else
                                                         ', or loosen aca_tolerance'))
        if self.ground_plane:
            axis = self.dimensions - 1
            extent = float(np.ptp(panels.corners.reshape(-1, self.dimensions), axis=0).max())
            lowest = float(panels.corners[:, :, axis].min())
            if not lowest > self.ground_position + 1e-9 * max(extent, abs(self.ground_position), 1e-300):
                height = 'z' if self.dimensions == 3 or self.axisymmetric else 'y'
                raise ValueError(f"{self._label()}: conductor surfaces reach {height} = "
                                 f'{lowest:.6g} m, at or below the ground plane at {self.ground_position:.6g} m: '
                                 'every conductor must lie strictly above it (touching it is a short)')
            self.image = panels.mirrored(axis, self.ground_position)
        self.panels = panels
        self.panel_element = element
        self.panel_conductor = self.owner[element]
        self.resolved_method = method
        self._blocks = blocks
        self._columns = self._unneutral = self.capacitance = None
        self._dirty = True
        counts = np.bincount(self.panel_conductor, minlength=len(self.conductors))
        per = ', '.join(f'{conductor.name} {int(counts[conductor.index]):,}' for conductor in self.conductors)
        if method == 'dense':
            matrix = f'dense matrix {8.0 * panels.count ** 2 / 1e6:.4g} MB'
        else:
            matrix = (f'H-matrix (ACA tolerance {self.aca_tolerance:g}): {blocks.far_rows.size:,} far blocks, '
                      f'~{needed / 1e6:.4g} MB estimated (dense {8.0 * panels.count ** 2 / 1e6:.4g} MB)')
        self.finalize_notes = [f'{panels.count:,} panels ({per}), longest panel edge '
                               f'{float(panels.diameter.max()):.3g} m; {matrix}'
                               + ('; ground plane images' if self.ground_plane else '')
                               + ('; axisymmetric ring panels' if self.axisymmetric else '')]

    def _surface_3d(self) -> tuple:
        """(corners (n, 3, 3), conductor element per panel) of every face between a conductor element and a
        non-conductor element, split 4^panel_refinement times on the (curved) face."""
        from ...fem.surface_triangles import surface_triangles
        faces, element = self._surface_entities(self.mesh.face_elements, 'faces')
        surface = surface_triangles(self.mesh, faces, element, self.panel_refinement)
        return surface.corners, element[surface.face_row]

    def _surface_2d(self) -> tuple:
        """(corners (n, 2, 2), conductor element per panel) of every edge between a conductor element and a
        non-conductor element (axisymmetric: but the outer edges on the axis x = 0), cut into 2^panel_refinement chords
        of the (curved, P2) edge."""
        from ...fem.elements import edge_geometry
        axis = self._axis_edges() if self.axisymmetric else None
        edges, element = self._surface_entities(self.mesh.edge_elements, 'edges', axis)
        pieces = 2 ** self.panel_refinement
        points, _, _ = edge_geometry(self.mesh, edges, np.linspace(0.0, 1.0, pieces + 1), 2)   # (k, m + 1, 2)
        corners = np.stack([points[:, :-1], points[:, 1:]], axis=2).reshape(-1, 2, 2)
        return corners, np.repeat(element, pieces)

    def _axis_edges(self) -> np.ndarray:
        """bool per mesh edge: outer edges with both nodes on the axis x = 0 (within 1e-9 of the window width)."""
        ends = self.mesh.points[self.mesh.edges, 0]                       # (n_edges, 2) x of the nodes
        x0, _, x1, _ = self.mesh.window
        tolerance = 1e-9 * max(abs(x1 - x0), abs(x1), 1e-300)
        return (self.mesh.edge_elements[:, 1] < 0) & np.all(np.abs(ends) <= tolerance, axis=1)

    def _surface_entities(self, pairs, what, axis=None) -> tuple:
        """(entities with one conductor side, that conductor element) of the mesh's (n, 2) element pairs; axis (bool
        per entity, axisymmetric): outer entities on the rotation axis, where a conductor continues (its own element on
        both sides: no surface, not open)."""
        pairs = np.asarray(pairs, dtype=np.int64)
        first, second = pairs[:, 0], pairs[:, 1]
        outer = second < 0
        on_axis = np.zeros(outer.size, dtype=bool) if axis is None else np.asarray(axis, dtype=bool)
        owner_first = self.owner[first]
        owner_second = np.where(outer, np.where(on_axis, owner_first, -1), self.owner[np.maximum(second, 0)])
        open_entities = outer & ~on_axis & (owner_first >= 0)
        if open_entities.any():
            raise ValueError(f'{int(open_entities.sum()):,} conductor {what} lie on the outer boundary of the mesh: a '
                             'conductor must be closed inside the window (the dielectric around it is unbounded, the '
                             'window only shows it)')
        touching = (owner_first >= 0) & (owner_second >= 0) & (owner_first != owner_second)
        if touching.any():
            names = sorted({self.conductors[int(index)].name for index in
                            np.concatenate([owner_first[touching], owner_second[touching]])})
            raise ValueError(f"conductors {', '.join(repr(name) for name in names)} touch ({int(touching.sum()):,} "
                             f'shared {what}): touching conductors are one conductor (one feature)')
        entities = np.flatnonzero((owner_first >= 0) != (owner_second >= 0))
        element = np.where(owner_first[entities] >= 0, first[entities], second[entities])
        return entities, element

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        quasi_static_step(t, dt, self._dirty, self._solve, self._record_probes)

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return dict(self.fields)

    def work_counters(self) -> dict:
        return {'panels': 0 if self.panels is None else self.panels.count, 'method': self.resolved_method or '',
                'assemblies': self.n_assemblies, 'solves': self.n_solves, 'listed_pairs': dict(self.pair_counts),
                'assembly_seconds': self.assembly_seconds, 'factor_seconds': self.factor_seconds,
                'cg_iterations': self.cg_iterations, 'cg_seconds': self.cg_seconds,
                'hmatrix': dict(self.hmatrix_counts), 'field_hmatrix': dict(self.field_counts),
                'field_seconds': self.field_seconds}

    # --- definition API -----------------------------------------------------
    def add_conductor(self, name, mask, drive='voltage', value=0.0) -> Conductor:
        """A conductor of the elements of `mask` (bool per element; the later call wins an element) driven by
        `drive` (DRIVES) with value = voltage [V] or charge [C, 2D C/m] (floating: 0)."""
        if drive not in DRIVES:
            raise ValueError(f"{self._label()}: conductor drive must be one of {', '.join(DRIVES)}, got {drive!r}")
        if any(conductor.name == name for conductor in self.conductors):
            raise ValueError(f"{self._label()}: conductor {name!r} added twice")
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.size != self.mesh.n_elements:
            raise ValueError(f'{self._label()}: conductor mask has {mask.size} values, expected '
                             f'{self.mesh.n_elements}')
        conductor = Conductor(str(name), drive, 0.0 if drive == 'floating' else float(value), len(self.conductors))
        self.conductors.append(conductor)
        self.owner[mask] = conductor.index
        self.panels = None
        self._dirty = True
        return conductor

    def set_conductor_value(self, conductor, value) -> None:
        """New voltage / charge of a voltage / charge conductor: a new combination of the kept columns (no assembly)."""
        if conductor.drive == 'floating':
            raise ValueError(f"{self._label()}: conductor '{conductor.name}' is floating (charge 0): no value to set")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{self._label()}: conductor '{conductor.name}' value must be finite, got {value!r}")
        if value != conductor.value:
            conductor.value = value
            self._dirty = True

    def add_probe(self, name, point) -> FieldProbe:
        """Potential and field at a point [m] after every solve (inside a conductor: its potential, E = 0)."""
        probe = FieldProbe(str(name), np.asarray(point, dtype=np.float64).reshape(self.dimensions))
        self.probes.append(probe)
        return probe

    # --- solve ------------------------------------------------------------------
    def _check_gauge(self, solving) -> None:
        """Planar 2D without a ground plane: >= 2 conductors (assembly) and a voltage-driven one (solve)."""
        if not self.neutral:
            return
        if len(self.conductors) < 2:
            raise ValueError(f'{self._label()}: a single isolated conductor in planar 2D has no finite capacitance '
                             '(its potential grows like ln r): add a second conductor or the ground plane')
        if solving and not any(conductor.drive == 'voltage' for conductor in self.conductors):
            raise ValueError(f'{self._label()}: planar 2D without a ground plane needs a voltage-driven conductor (the '
                             'potential level; the total charge is held at 0)')

    def _assemble(self) -> None:
        """Y = A^-1 B and the Maxwell matrix (conductor_columns); the dense matrix (factored in place) or the H-matrix
        is dropped afterwards."""
        if self.panels is None:
            self.finalize()
        self._check_gauge(False)
        timings, counts, statistics = {}, {}, {}
        record = None
        log = active_log() if self.resolved_method == 'aca' else None
        if log is not None:
            stream = IterationStream(
                f'{self.name}/cg', self.name, 'solving the boundary-element system for the conductor charges',
                'preconditioned conjugate gradients (block-Jacobi, hierarchical-matrix products)',
                'largest relative residual |b - A x| / |b| of the conductor columns',
                tolerance=CG_TOLERANCE_FACTOR * self.aca_tolerance)

            def record(iteration, residual):
                log.add(stream, iteration, residual)
        try:
            self._columns, self._unneutral, self.capacitance = conductor_columns(
                self.panels, self.panel_conductor, len(self.conductors), self.permittivity, image=self.image,
                neutral=self.neutral, counts=counts, timings=timings, method=self.resolved_method,
                aca_tolerance=self.aca_tolerance, blocks=self._blocks, statistics=statistics, record=record)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        self.assembly_seconds += timings['assembly']
        self.factor_seconds += timings.get('factor', 0.0)
        self.cg_seconds += timings.get('cg', 0.0)
        self.cg_iterations += int(statistics.pop('cg_iterations', 0))
        self.hmatrix_counts = statistics
        self.pair_counts = counts
        self.n_assemblies += 1

    def _solve(self) -> None:
        """Conductor potentials and charges, the panel charge density, the energy and the display fields."""
        self._check_gauge(True)
        if self.capacitance is None:
            self._assemble()
        drives = [conductor.drive for conductor in self.conductors]
        values = [conductor.value for conductor in self.conductors]
        try:
            voltages, charges = conductor_solution(self.capacitance, drives, values)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        self.potential_at_infinity = potential_at_infinity(self._unneutral, voltages) if self.neutral else 0.0
        self.density = self._columns @ (voltages - self.potential_at_infinity)
        for conductor in self.conductors:
            conductor.voltage = float(voltages[conductor.index])
            conductor.charge = float(charges[conductor.index])
        self.electric_energy = 0.5 * float(voltages @ charges)
        self._publish()
        self._dirty = False
        self.n_solves += 1

    # --- evaluation -------------------------------------------------------------
    def evaluate(self, points) -> tuple:
        """(V (p,), E (p, d)) host float64 of the solved charges at points (p, d) [m]: inside a conductor element its
        potential and E = 0, at or below the ground plane 0; elsewhere (outside the mesh too) the panel sums (direct,
        or the H-matrix point sums: fast_field)."""
        if self.density is None:
            raise RuntimeError(f'{self._label()}: not solved yet')
        points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, self.dimensions)
        if self.dimensions == 3:
            element = np.asarray(self.domain.locate(points)[0])
        else:
            element = np.asarray(self.domain.locate(points))
        inside = np.zeros(points.shape[0], dtype=np.int64) - 1
        located = element >= 0
        inside[located] = self.owner[element[located]]
        potential = np.zeros(points.shape[0])
        field_values = np.zeros(points.shape)
        conductor = inside >= 0
        potential[conductor] = np.array([self.conductors[int(index)].voltage for index in inside[conductor]])
        outside = ~conductor
        if self.ground_plane:
            outside &= points[:, self.dimensions - 1] > self.ground_position
        if outside.any():
            targets = points[outside]
            if fast_field(self.resolved_method, targets.shape[0], self.panels.count):
                statistics = {}
                sums, gradients = point_sums_hmatrix(self.panels, self.density, targets, tolerance=self.aca_tolerance,
                                                     image=self.image, panel_tree=self._blocks.tree,
                                                     statistics=statistics)
                self.field_counts = statistics
            else:
                sums, gradients = point_sums(self.panels, self.density, targets, image=self.image)
            if self.dimensions == 3 or self.axisymmetric:
                potential[outside] = sums / (FOUR_PI * self.permittivity)
                field_values[outside] = gradients / (FOUR_PI * self.permittivity)
            else:
                potential[outside] = -sums / (2.0 * math.pi * self.permittivity) + self.potential_at_infinity
                field_values[outside] = gradients / (2.0 * math.pi * self.permittivity)
        return potential, field_values

    def _publish(self) -> None:
        """State fields of the last solve: the charge density per conductor element; V, E at the centroids when
        field_output (conductors: their potential, E = 0), else V in the conductors only."""
        started = time.perf_counter()
        n = self.mesh.n_elements
        weights = self.panels.measure
        area = np.bincount(self.panel_element, weights=weights, minlength=n)
        charge = np.bincount(self.panel_element, weights=weights * self.density, minlength=n)
        surface = np.divide(charge, area, out=np.zeros(n), where=area > 0.0)
        potential = np.zeros(n)
        field_values = np.zeros((n, self.dimensions))
        conductor = self.owner >= 0
        voltages = np.array([item.voltage for item in self.conductors])
        potential[conductor] = voltages[self.owner[conductor]]
        if self.field_output:
            dielectric = np.flatnonzero(~conductor)
            centroids = self.mesh.centroids()[dielectric]
            if self.ground_plane:
                above = centroids[:, self.dimensions - 1] > self.ground_position
                dielectric, centroids = dielectric[above], centroids[above]
            if dielectric.size:
                potential[dielectric], field_values[dielectric] = self.evaluate(centroids)
        values = {'V': potential, 'e_abs': np.sqrt(np.sum(field_values * field_values, axis=1)), 'sigma_s': surface}
        for axis, name in enumerate(('E_x', 'E_y', 'E_z')[:self.dimensions]):
            values[name] = field_values[:, axis]
        for name in self.state_names:
            self.xp.copyto(self.fields[name], self.xp.asarray(values[name], dtype=DTYPE))
        self.field_seconds += time.perf_counter() - started

    def _record_probes(self, t, replace_same_time) -> None:
        if not self.probes or self.density is None:
            return
        started = time.perf_counter()
        potential, field_values = self.evaluate(np.array([probe.point for probe in self.probes]))
        for index, probe in enumerate(self.probes):
            values = {'V': float(potential[index])}
            for axis, name in enumerate(('E_x', 'E_y', 'E_z')[:self.dimensions]):
                values[name] = float(field_values[index, axis])
            values['e_abs'] = float(np.linalg.norm(field_values[index]))
            probe.values = values
        self.field_seconds += time.perf_counter() - started

    # --- results ----------------------------------------------------------------
    def capacitance_matrix(self) -> tuple:
        """(conductor names, Maxwell matrix [F; 2D F/m]) q = C v (assembled on first use, no field work)."""
        if self.capacitance is None:
            self._assemble()
        return [conductor.name for conductor in self.conductors], self.capacitance.copy()

    def scalars(self) -> dict:
        """charge_<conductor> [C; 2D C/m], voltage_<conductor> [V] and electric_energy [J; 2D J/m] of the last solve."""
        values = {'electric_energy': self.electric_energy}
        for conductor in self.conductors:
            values[f'charge_{conductor.name}'] = conductor.charge
            values[f'voltage_{conductor.name}'] = conductor.voltage
        return values

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---------------
    def solution_state(self, materials=False) -> dict:
        return {'density': None if self.density is None else self.density.copy(),
                'conductors': [(conductor.voltage, conductor.charge) for conductor in self.conductors],
                'potential_at_infinity': self.potential_at_infinity, 'electric_energy': self.electric_energy,
                'probes': [dict(probe.values) for probe in self.probes],
                'fields': {name: host_copy(self.fields[name]) for name in self.state_names}}

    def restore_solution(self, state) -> None:
        self.density = None if state['density'] is None else state['density'].copy()
        for conductor, (voltage, charge) in zip(self.conductors, state['conductors']):
            conductor.voltage, conductor.charge = voltage, charge
        self.potential_at_infinity = state['potential_at_infinity']
        self.electric_energy = state['electric_energy']
        for probe, values in zip(self.probes, state['probes']):
            probe.values = dict(values)
        for name, values in state['fields'].items():
            write_host_into(self.fields[name], values)

    # --- display ---------------------------------------------------------------
    def _host_field(self, component) -> tuple:
        if component not in self.state_names:
            raise KeyError(f"{self._label()} has no field '{component}'")
        return self.element_map, np.asarray(to_host(self.fields[component]), dtype=np.float64)

    def fem_field(self, component) -> tuple:
        """(P0 DofMap, host values per element) of a display component (triangles)."""
        return self._host_field(component)

    def lagrange_field(self, component) -> tuple:
        """(P0 DofMap3D, host values per element) of a display component (tetrahedra)."""
        return self._host_field(component)

    def renderer(self):
        infos = {name: FIELD_INFOS[name] for name in self.state_names}
        if self.dimensions == 3:
            from ...fem.renderer3d import LagrangeSampleRenderer
            return LagrangeSampleRenderer(self, self.name, infos, self._time_label)
        from ...fem.renderer import FEMFieldRenderer
        return FEMFieldRenderer(self, self.name, infos, self._time_label)

    def _time_label(self) -> str:
        return f'solve {self.n_solves}'

    def field_dofs(self, name):
        if name not in self.fields:
            raise ValueError(f"{self._label()} has no state field '{name}'")
        return self.element_map
