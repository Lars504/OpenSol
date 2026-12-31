"""electrostatics_bem on a triangle (planar or axisymmetric (r, z) 2D) or tetrahedron (3D) mesh
(ElectrostaticsBEMPhysics): conductors in an unbounded homogeneous dielectric by Laplace boundary elements on the
conductor surfaces (fem.bem_laplace), a dense (Cholesky) or H-matrix (ACA + block-Jacobi CG, fem.bem_hmatrix)
Galerkin single-layer solve of one column per conductor, or with the bodies of the materials' permittivities in it
(dielectrics 'materials': fem.bem_regions, dense); model mirror planes and a ground plane by images; the Maxwell
capacitance matrix, conductor potentials and charges for voltage / floating / charge drives, the panel charge
density, the stored energy, probes, the field at the dielectric element centroids (display) and the force on selected
bodies (forces_bem). The mesh only carries the conductor (and dielectric) surfaces and the display: its window is no
boundary. Host numpy / scipy on every backend (the gpu backend too; state fields on the Domain's array module)."""
# Unknowns: the surface charge density sigma, constant per panel (every mesh face / edge between a conductor element
# and a non-conductor element, split 4^level (3D, on the curved P2 face) or 2^level (2D, along the P2 edge) times).
# Galerkin: int_i (V sigma) dS = int_i phi dS on every panel i, V sigma(x) = int G(x, y) sigma(y) dS_y with
#   3D G = 1 / (4 pi eps r) (ground at infinity), 2D G = -ln(r / R0) / (2 pi eps);
#   axisymmetric (r, z): every conductor edge (but those on the axis x = r = 0, where the conductor continues) is a
#   ring panel (fem.bem_laplace ring panels): the 3D G on the surfaces of revolution, dS = 2 pi r ds (the ring kernel
#   2 K(m) / (pi R+) / (4 pi eps) per unit ring charge), so everything below runs as in 3D (C in F, charges in C,
#   ground at infinity or a plane z = const);
#   ground plane (coordinate z in 3D, y in 2D (axisymmetric: z) = ground_position): G(x, y) - G(x, P y), P the mirror
#   (sign -1 images; no R0 needed in 2D).
# Model mirror planes (set_mirror_faces: {window face: sign}; axisymmetric: z faces only): G(x, y) + s G(x, P y), s = +1
# symmetry (equal image charges, no normal field in the plane), -1 antisymmetry (opposite ones, V = 0 in the plane);
# with the ground plane and each other every product of the reflections (bem_laplace.plane_images), one plane per axis.
#   A conductor reaching an even plane continues in its image: its faces in the plane are no panels. One reaching an odd
#   plane is a short (refused, as at the ground plane).
#   Planar 2D: the logarithms of an even plane's images add, so the shift is (number of sets) ln R0 / (2 pi eps) and the
#   gauge below stays (zero drawn charge = zero unfolded charge); an odd plane fixes the potential as the ground plane.
#   Everything is solved on the drawn part; charges, charge targets and matrix rows convert to the unfolded structure by
#   each conductor's mirror factor (2 per plane it touches: terminal_network), the energy by 2 per model mirror plane.
#   An untouched conductor's image is another conductor at the same (odd: opposite) voltage: its charge is not added.
# Dielectric bodies (dielectrics 'materials'): regions of the elements' eps_dc, the background eps_r beyond the window
# and wherever eps_dc equals it (region_labels); unknown the P1 potential of the panels between regions and at the
# conductors (fem.bem_regions header: symmetric, free charges, exact charge neutrality of every body). The panels then
# include the dielectric interfaces, `density` is the equivalent charge in the background (field sums as above) and
# `free_density` the free charge of the conductor panels (sigma_s, the charges). Conductor materials are not read.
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
from ...core.memory_shortage import MemoryRefusedError, host_shortage
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.bem_hmatrix import (CG_TOLERANCE_FACTOR, HMatrix, aca_rank_model, block_tree, cluster_tree,
                                 point_sums_hmatrix)
from ...fem.bem_laplace import (FOUR_PI, cholesky_columns, galerkin_lower, laplace_panels, log_capacity_radius,
                                plane_images, point_sums, signed_images)
from ...fem.mesher import MERGE_TOLERANCE
from .solver import ElementMirrorPlanes
from .terminal_network import mirror_rows, solve_units

DRIVES = ('voltage', 'floating', 'charge')
METHODS = ('auto', 'dense', 'aca')
HOMOGENEOUS, FROM_MATERIALS = 'homogeneous', 'materials'
DIELECTRICS = (HOMOGENEOUS, FROM_MATERIALS)   # setting dielectrics: eps_r everywhere / bodies of the materials' eps_dc
MAX_REGIONS = 200            # dielectric bodies: more means a graded or field-dependent eps_dc
# MaterialGrid arrays (default) read by dielectrics 'materials' (allocated when a material sets one)
PERMITTIVITY_ARRAYS = {'eps_dc_xx': 1.0, 'eps_dc_yy': 1.0, 'eps_dc_zz': 1.0, 'eps_dc_xy': 0.0}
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


def _field_info(name, label, unit, parity='', primary=False):
    return FieldInfo(name, label, unit=unit, signed=bool(parity), cmap='RdBu_r' if parity else 'viridis',
                     primary=primary, parity=parity)


FIELD_INFOS = {
    'V': _field_info('V', 'Electric potential', 'V', 'scalar', primary=True),
    'E_x': _field_info('E_x', 'Electric field x', 'V/m', 'polar_x'),
    'E_y': _field_info('E_y', 'Electric field y', 'V/m', 'polar_y'),
    'E_z': _field_info('E_z', 'Electric field z', 'V/m', 'polar_z'),
    'e_abs': _field_info('e_abs', 'Electric field magnitude', 'V/m'),
    'sigma_s': _field_info('sigma_s', 'Surface charge density', 'C/m^2', 'scalar'),
}


def state_names(dimensions) -> tuple:
    """Per-element state fields: V, E components, |E| (dielectric element centroids; conductors V_k and 0) and the
    surface charge density (conductor elements beside the surface: the area mean of their panels, else 0)."""
    components = ('E_x', 'E_y', 'E_z')[:int(dimensions)]
    return ('V', *components, 'e_abs', 'sigma_s')


def single_layer_scales(dimensions, permittivity, panels, image) -> tuple:
    """(scale, shift) of fem.bem_laplace.galerkin_lower: 3D and ring panels 1 / (4 pi eps); planar 2D -1 / (2 pi eps)
    and the ln(R0) / (2 pi eps) shift of the kernel -ln(r / R0) / (2 pi eps) times the sum of the image signs (1 without
    images, 0 with a grounded or odd plane: module header)."""
    if dimensions == 3 or panels.axisymmetric:
        return 1.0 / (FOUR_PI * permittivity), 0.0
    scale = -1.0 / (2.0 * math.pi * permittivity)
    images = signed_images(panels, image)
    total_sign = 1.0 + sum(sign for _, sign in images)
    if not total_sign:
        return scale, 0.0
    return scale, total_sign * math.log(log_capacity_radius(panels, images)) / (2.0 * math.pi * permittivity)


def conductor_columns(panels, panel_conductor, n_conductors, permittivity, *, image=None, neutral=False, counts=None,
                      timings=None, method='dense', aca_tolerance=ACA_TOLERANCE, blocks=None, statistics=None,
                      record=None) -> tuple:
    """(Y = A^-1 B (n_panels, n_conductors), C0 = B^T Y, Maxwell matrix C) of fem.bem_laplace panels whose conductor
    index is panel_conductor (module header; ring panels: axisymmetric; image: fem.bem_laplace.signed_images, charges
    are those of the drawn panels; neutral: the planar 2D gauge without a grounded or odd plane). method 'dense' or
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
                         'ln r): add a second conductor, the ground plane or an antisymmetry plane')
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


def infinity_row(unneutral) -> np.ndarray:
    """(n_conductors,) 1^T C0 / 1^T C0 1 of the planar 2D gauge: the potential at infinity per volt of a conductor."""
    row = np.asarray(unneutral).sum(axis=1)
    return row / row.sum()


def potential_at_infinity(unneutral, voltages) -> float:
    """The free constant c = 1^T C0 v / 1^T C0 1 of the planar 2D gauge (module header)."""
    return float(infinity_row(unneutral) @ np.asarray(voltages))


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
    the solved potential and charge (of the unfolded conductor), its mirror factor (2 per plane it touches)."""
    name: str
    drive: str
    value: float
    index: int
    voltage: float = math.nan
    charge: float = math.nan
    mirror_factor: float = 1.0


@dataclass(eq=False)
class FieldProbe:
    """Runtime object of a potential_probe: the point and the last solved values {V, E_x, ..., e_abs}."""
    name: str
    point: np.ndarray
    values: dict = field(default_factory=dict)


class ElectrostaticsBEMPhysics(ElementMirrorPlanes, PhysicsSolver):
    """Laplace BEM of conductors (module header): conductors by add_conductor (element masks; the later call wins an
    element), probes by add_probe; the panels (and the H-matrix block tree) are made at finalize, the dense matrix /
    H-matrix at the first solve. method: METHODS ('auto' resolved at finalize by the panel count); max_panels 0: the
    resolved method's MAX_PANELS. axisymmetric: triangles in the (r, z) half-plane (x = r >= 0, x = 0 the axis): ring
    panels (module header). dielectrics: DIELECTRICS ('materials': bodies of the MaterialGrid's eps_dc, dense only).
    set_mirror_faces before the first solve."""

    name = 'electrostatics_bem'
    type_label = 'electrostatics_bem'
    material_schema = {}
    coordinate_grids = ('cartesian',)
    _plane_tolerance = MERGE_TOLERANCE   # x the longest window side (= fem.mesh3d.PLANE_TOLERANCE): on a plane

    def __init__(self, domain, *, eps_r=1.0, panel_refinement=0, ground_plane=False, ground_position=0.0,
                 field_output=True, method='auto', aca_tolerance=ACA_TOLERANCE, max_panels=0, axisymmetric=False,
                 dielectrics=HOMOGENEOUS):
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
        if dielectrics not in DIELECTRICS:
            raise ValueError(f"{self.type_label}: dielectrics must be one of {', '.join(DIELECTRICS)}, got "
                             f'{dielectrics!r}')
        if dielectrics == FROM_MATERIALS and method == 'aca':
            raise ValueError(f"{self.type_label}: method 'aca' solves the homogeneous dielectric only: use 'dense' or "
                             "'auto' with dielectrics 'materials'")
        self.eps_r = float(eps_r)
        self.dielectrics = dielectrics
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
        self.force_bodies = []        # forces_bem.BodyForce of the force_calculation features (add_force_body)
        self.mirror_signs = {}        # {window face: +1 / -1} of the model mirror planes (set_mirror_faces)
        self.panels = None
        self.images = None            # ((LaplacePanels, sign), ...) of the planes (bem_laplace.plane_images), or None
        self.panel_conductor = None   # conductor index per panel, -1 on a dielectric interface
        self.panel_element = None     # conductor element beside each panel (an interface: one of its elements)
        self._surfaces = {}           # {force feature name: forces_bem.BodySurface} of the finalized panels
        self._skeleton = None         # dielectrics 'materials': fem.bem_regions.RegionSkeleton
        self._stale = False           # the material permittivities changed since finalize
        self.resolved_method = None   # 'dense' / 'aca' of the finalized panels
        self._blocks = None           # aca: the fem.bem_hmatrix.BlockTree of the panels
        self._columns = None          # Y = A^-1 B (n_panels, n_conductors); dielectrics: the equivalent charge
        self._free_columns = None     # dielectrics: the free charge density (n_panels, n_conductors), else None
        self._infinity = None         # potential at infinity per volt of each conductor (planar 2D gauge), else None
        self.capacitance = None       # Maxwell matrix (n_conductors, n_conductors) of the drawn part
        self.density = None           # sigma per panel [C/m^2] (dielectrics: the equivalent one)
        self._charged = None          # (panels, images, cluster tree) that `density` belongs to (evaluate)
        self._charged_surfaces = {}   # the _surfaces that `density` belongs to (body_force_totals)
        self.free_density = None      # free charge per panel [C/m^2]: density, but with dielectrics
        self.potential_at_infinity = 0.0   # planar 2D without a ground plane: the free constant c (module header)
        self.electric_energy = 0.0
        self._dirty = True
        self.n_assemblies = 0
        self.n_solves = 0
        self.pair_counts = {}
        self.assembly_seconds = 0.0
        self.factor_seconds = 0.0
        self.field_seconds = 0.0
        self.force_seconds = 0.0
        self.cg_seconds = 0.0
        self.cg_iterations = 0
        self.hmatrix_counts = {}
        self.finalize_warnings = []   # bodies of force features nearer to other charges than a panel
        self.field_counts = {}        # the last point_sums_hmatrix statistics (fast field sums)

    @property
    def _axes(self) -> str:
        return 'xyz'[:self.dimensions]

    @property
    def neutral(self) -> bool:
        """Planar 2D without a ground or antisymmetry plane: total charge 0, the potential at infinity free (module
        header)."""
        return (self.dimensions == 2 and not self.ground_plane and not self.axisymmetric
                and all(sign > 0 for sign in self.mirror_signs.values()))

    @property
    def with_bodies(self) -> bool:
        """dielectrics 'materials': the bodies of the materials' eps_dc are solved."""
        return self.dielectrics == FROM_MATERIALS

    @property
    def height_axis(self) -> str:
        return 'z' if self.dimensions == 3 or self.axisymmetric else 'y'

    @property
    def charge_unit(self) -> str:
        return 'C' if self.dimensions == 3 or self.axisymmetric else 'C/m'

    @property
    def capacitance_unit(self) -> str:
        return 'F' if self.dimensions == 3 or self.axisymmetric else 'F/m'

    @property
    def permittivity(self) -> float:
        return EPS0 * self.eps_r

    def set_mirror_faces(self, faces) -> None:
        """Model mirror planes on the window edge, {face: +1 symmetry / -1 antisymmetry} (module header); ValueError for
        a face without an image here (axisymmetric: r = const) or two parallel planes."""
        super().set_mirror_faces(faces)
        self.mirror_signs = {face: int(sign) for face, sign in dict(faces).items()}
        radial = [face for face in self.mirror_signs if face[0] == 'x'] if self.axisymmetric else []
        if radial:
            raise ValueError(f"{self._label()}: mirror plane {', '.join(radial)} (r = const) has no image in a body of "
                             'revolution: only z planes (y_lo, y_hi) mirror an axisymmetric model')
        self._image_planes()   # refuses parallel planes
        self.panels = None
        self._dirty = True

    def materials_changed(self, names) -> None:
        """dielectrics 'materials': new permittivities rebuild the regions and matrices before the next solve."""
        if self.dielectrics == FROM_MATERIALS and not PERMITTIVITY_ARRAYS.keys().isdisjoint(names):
            self._stale = True
            self._dirty = True

    def _image_planes(self) -> tuple:
        """((axis, position, sign), ...) of the model mirror planes and the ground plane; ValueError for two on one
        axis."""
        planes = [(axis, position, float(self.mirror_signs[face])) for face, axis, position in self._window_planes()[0]]
        if self.ground_plane:
            planes.append((self.dimensions - 1, self.ground_position, -1.0))
        axes = [axis for axis, _, _ in planes]
        doubled = sorted({self._axes[axis] for axis in axes if axes.count(axis) > 1})
        if doubled:
            present = ', '.join([*sorted(self.mirror_faces), *(['the ground plane'] if self.ground_plane else [])])
            raise ValueError(f"{self._label()}: two parallel planes along {', '.join(doubled)} ({present}) would need "
                             'infinitely many images: keep one plane per axis')
        return tuple(planes)

    def finalize(self) -> None:
        """The conductor surface panels (module header; dielectrics 'materials': the interfaces of the dielectric bodies
        too) and their plane images; ValueError for a conductor without elements, a conductor face on the mesh's outer
        boundary (an open surface; but the axis x = 0 and a symmetry plane), touching conductors, a conductor on or
        below the ground plane or on an antisymmetry plane, or more than the panel limit / more matrix memory than the
        host has (aca: the block tree is built here), or a force body forces_bem.body_surface refuses."""
        if not self.conductors:
            raise ValueError(f'{self._label()}: no conductor: select the conductor domains with conductor features')
        present = np.bincount(self.owner[self.owner >= 0], minlength=len(self.conductors))
        empty = [conductor.name for conductor in self.conductors if present[conductor.index] == 0]
        if empty:
            raise ValueError(f"{self._label()}: conductor {', '.join(repr(name) for name in empty)} has no elements "
                             '(empty selection, or every domain claimed by a later conductor)')
        self._check_conductor_planes()
        planes = self._image_planes()
        skeleton = None
        try:
            if self.with_bodies:
                skeleton, element, entity = self._dielectric_skeleton(planes)
                panels = skeleton.panels
                conductor_index = -1 - np.minimum(skeleton.front, skeleton.back)   # region: -1 - r, never both < 0
                conductor_index[conductor_index < 0] = -1
            else:
                corners, element, entity = (self._surface_3d() if self.dimensions == 3 else self._surface_2d())
                self._snap_to_planes(corners)
                panels = laplace_panels(corners, axisymmetric=self.axisymmetric)
                conductor_index = self.owner[element]
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        method = 'dense' if skeleton is not None else resolve_method(self.method, panels.count)
        limit = panel_limit(method, self.max_panels)
        if panels.count > limit:
            work = (f'dense matrix {8.0 * panels.count ** 2 / 1e9:.3g} GB, factorisation '
                    f'~{panels.count ** 3 / 3e9:.3g} Gflop' if method == 'dense' else 'H-matrix with ACA')
            raise ValueError(f'{self._label()}: {panels.count:,} panels exceed the panel limit {limit:,} of method '
                             f"'{method}' ({work}): coarsen the mesh on the conductor "
                             + ('and dielectric surfaces, lower panel_refinement' if skeleton is not None else
                                "surfaces, lower panel_refinement, use method 'aca'")
                             + ', or raise max_panels knowingly')
        blocks = None
        if skeleton is not None:
            needed = skeleton.solve_bytes(len(self.conductors))
        elif method == 'dense':
            needed = 8.0 * panels.count * (panels.count + 2 * len(self.conductors))
        else:
            blocks = block_tree(cluster_tree(panels))
            needed = hmatrix_bytes(blocks, self.dimensions, self.aca_tolerance, len(self.conductors))
        room = available_bytes()
        if room is not None and needed > room:
            compress = method == 'dense' and skeleton is None
            raise MemoryRefusedError(
                f"{self._label()}: the {'dense boundary matrix' if method == 'dense' else 'H-matrix'} "
                f'needs {needed / 1e9:.3g} GB of host memory, {room / 1e9:.3g} GB are available: coarsen '
                'the conductor surfaces' + (", or use method 'aca'" if compress else
                                            ', or loosen aca_tolerance' if method == 'aca' else
                                            ' and dielectric interfaces'), host_shortage(needed, room))
        if self.ground_plane and skeleton is None:   # with dielectrics: _dielectric_skeleton
            extent = float(np.ptp(panels.corners.reshape(-1, self.dimensions), axis=0).max())
            self._check_above_ground(float(panels.corners[:, :, self.dimensions - 1].min()), extent)
        surfaces, warnings = {}, []
        if self.force_bodies:
            from .forces_bem import body_surface, narrow_gap_warnings
            surfaces = {body.name: body_surface(self, body, planes, entity) for body in self.force_bodies}
            warnings = narrow_gap_warnings(panels, surfaces)
        self.images = plane_images(panels, planes) if planes else None
        self.panels = panels
        self.panel_element = element
        self.panel_conductor = conductor_index
        self.resolved_method = method
        self._skeleton = skeleton
        self._stale = False
        self._blocks = blocks
        self._columns = self._free_columns = self._infinity = self.capacitance = None
        self._dirty = True
        self.finalize_notes = [self._panel_note(panels, conductor_index, method, blocks, needed)]
        self._surfaces, self.finalize_warnings = surfaces, warnings

    def _panel_note(self, panels, conductor_index, method, blocks, needed) -> str:
        counts = np.bincount(conductor_index[conductor_index >= 0], minlength=len(self.conductors))
        per = ', '.join(f'{conductor.name} {int(counts[conductor.index]):,}' for conductor in self.conductors)
        if self._skeleton is not None:
            interface = int(np.sum(conductor_index < 0))
            per += f', dielectric interfaces {interface:,}'
            matrix = (f'{len(self._skeleton.permittivity)} dielectric regions (relative permittivities '
                      f"{', '.join(f'{value:.4g}' for value in sorted(set(self._skeleton.permittivity)))}), dense "
                      f'blocks ~{needed / 1e6:.4g} MB peak')
        elif method == 'dense':
            matrix = f'dense matrix {8.0 * panels.count ** 2 / 1e6:.4g} MB'
        else:
            matrix = (f'H-matrix (ACA tolerance {self.aca_tolerance:g}): {blocks.far_rows.size:,} far blocks, '
                      f'~{needed / 1e6:.4g} MB estimated (dense {8.0 * panels.count ** 2 / 1e6:.4g} MB)')
        text = '; ground plane images' if self.ground_plane else ''
        if self.mirror_signs:
            text += '; mirror plane images ' + ', '.join(f"{face} ({'even' if sign > 0 else 'odd'})"
                                                         for face, sign in sorted(self.mirror_signs.items()))
        if self.axisymmetric:
            text += '; axisymmetric ring panels'
        return (f'{panels.count:,} panels ({per}), longest panel edge {float(panels.diameter.max()):.3g} m; '
                f'{matrix}{text}')

    # --- surfaces -----------------------------------------------------------
    def _entity_nodes(self) -> tuple:
        """(node ids per mesh face / edge, element pairs (n, 2) int64 beside it, 'faces' / 'edges')."""
        if self.dimensions == 3:
            return self.mesh.faces, np.asarray(self.mesh.face_elements, dtype=np.int64), 'faces'
        return self.mesh.edges, np.asarray(self.mesh.edge_elements, dtype=np.int64), 'edges'

    def _element_nodes(self) -> np.ndarray:
        return self.mesh.tets if self.dimensions == 3 else self.mesh.triangles

    def _check_conductor_planes(self) -> None:
        """Mirror factor of every conductor; ValueError for one that touches an antisymmetry plane."""
        if not self.mirror_signs:
            return
        nodes = self._element_nodes()
        planes, tolerance = self._window_planes()
        for conductor in self.conductors:
            points = self.mesh.points[np.unique(nodes[self.owner == conductor.index])]
            for face, axis, position in planes:
                if self.mirror_signs[face] < 0 and np.any(np.abs(points[:, axis] - position) <= tolerance):
                    raise ValueError(f"{self._label()}: conductor '{conductor.name}' touches the antisymmetry plane "
                                     f'{face}, where V = 0 (a short with its image of opposite voltage): keep it off '
                                     'the plane, or make the plane a symmetry')
            conductor.mirror_factor = self._mirror_factor_of(points)

    def _check_above_ground(self, lowest, extent) -> None:
        """ValueError unless the conductors' lowest point lies strictly above the ground plane."""
        if not lowest > self.ground_position + 1e-9 * max(extent, abs(self.ground_position), 1e-300):
            raise ValueError(f"{self._label()}: conductor surfaces reach {self.height_axis} = "
                             f'{lowest:.6g} m, at or below the ground plane at {self.ground_position:.6g} m: '
                             'every conductor must lie strictly above it (touching it is a short)')

    def _snap_to_planes(self, corners) -> None:
        """Panel corners (n, k, d) within the plane tolerance of a mirror plane put on it (the image shares them)."""
        if self.mirror_signs:
            planes, tolerance = self._window_planes()
            for _, axis, position in planes:
                values = corners[:, :, axis]
                values[np.abs(values - position) <= tolerance] = position

    def _closed_entities(self) -> np.ndarray | None:
        """bool per mesh face / edge: outer ones where a body continues instead of ending: on the rotation axis x = 0
        (axisymmetric) or in a model mirror plane. None without either."""
        if not self.axisymmetric and not self.mirror_signs:
            return None
        nodes, pairs, _ = self._entity_nodes()
        closed = np.zeros(pairs.shape[0], dtype=bool)
        if self.axisymmetric:
            closed |= self._axis_edges()
        planes, tolerance = self._window_planes()
        outer = np.flatnonzero(pairs[:, 1] < 0)
        for _, axis, position in planes:
            closed[outer] |= np.all(np.abs(self.mesh.points[nodes[outer], axis] - position) <= tolerance, axis=1)
        return closed

    def _surface_3d(self) -> tuple:
        """(corners (n, 3, 3), conductor element and mesh face per panel) of every face between a conductor element
        and a non-conductor element, split 4^panel_refinement times on the (curved) face."""
        from ...fem.surface_triangles import surface_triangles
        faces, element = self._surface_entities(self.mesh.face_elements, 'faces', self._closed_entities())
        surface = surface_triangles(self.mesh, faces, element, self.panel_refinement)
        return surface.corners, element[surface.face_row], faces[surface.face_row]

    def _surface_2d(self) -> tuple:
        """(corners (n, 2, 2), conductor element and mesh edge per panel) of every edge between a conductor element
        and a non-conductor element (but the outer edges of _closed_entities), cut into 2^panel_refinement chords of
        the (curved, P2) edge."""
        from ...fem.elements import edge_geometry
        edges, element = self._surface_entities(self.mesh.edge_elements, 'edges', self._closed_entities())
        pieces = 2 ** self.panel_refinement
        points, _, _ = edge_geometry(self.mesh, edges, np.linspace(0.0, 1.0, pieces + 1), 2)   # (k, m + 1, 2)
        corners = np.stack([points[:, :-1], points[:, 1:]], axis=2).reshape(-1, 2, 2)
        return corners, np.repeat(element, pieces), np.repeat(edges, pieces)

    def _axis_edges(self) -> np.ndarray:
        """bool per mesh edge: outer edges with both nodes on the axis x = 0 (within 1e-9 of the window width)."""
        ends = self.mesh.points[self.mesh.edges, 0]                       # (n_edges, 2) x of the nodes
        x0, _, x1, _ = self.mesh.window
        tolerance = 1e-9 * max(abs(x1 - x0), abs(x1), 1e-300)
        return (self.mesh.edge_elements[:, 1] < 0) & np.all(np.abs(ends) <= tolerance, axis=1)

    def _surface_entities(self, pairs, what, closed=None) -> tuple:
        """(entities with one conductor side, that conductor element) of the mesh's (n, 2) element pairs; closed (bool
        per entity, _closed_entities): outer entities where a conductor continues (its own element on both sides: no
        surface, not open)."""
        pairs = np.asarray(pairs, dtype=np.int64)
        first, second = pairs[:, 0], pairs[:, 1]
        outer = second < 0
        closed = np.zeros(outer.size, dtype=bool) if closed is None else np.asarray(closed, dtype=bool)
        owner_first = self.owner[first]
        owner_second = np.where(outer, np.where(closed, owner_first, -1), self.owner[np.maximum(second, 0)])
        open_entities = outer & ~closed & (owner_first >= 0)
        if open_entities.any():
            raise ValueError(f'{int(open_entities.sum()):,} conductor {what} lie on the outer boundary of the mesh: a '
                             'conductor must be closed inside the window (the dielectric around it is unbounded, the '
                             'window only shows it) or continue across a symmetry plane')
        touching = (owner_first >= 0) & (owner_second >= 0) & (owner_first != owner_second)
        if touching.any():
            names = sorted({self.conductors[int(index)].name for index in
                            np.concatenate([owner_first[touching], owner_second[touching]])})
            raise ValueError(f"conductors {', '.join(repr(name) for name in names)} touch ({int(touching.sum()):,} "
                             f'shared {what}): touching conductors are one conductor (one feature)')
        entities = np.flatnonzero((owner_first >= 0) != (owner_second >= 0))
        element = np.where(owner_first[entities] >= 0, first[entities], second[entities])
        return entities, element

    def _element_permittivity(self, read) -> np.ndarray:
        """float32 (n_elements,) relative permittivity of the materials (eps_dc; 1 where unset); ValueError unless it is
        finite, > 0 and isotropic in the elements `read` (bool)."""
        materials = self.domain.materials
        allocated = materials.property_names()
        arrays = {name: (np.asarray(to_host(getattr(materials, name)), dtype=DTYPE) if name in allocated
                         else np.full(self.mesh.n_elements, default, dtype=DTYPE))
                  for name, default in PERMITTIVITY_ARRAYS.items()}
        value = arrays['eps_dc_xx']
        if not np.all(np.isfinite(value[read]) & (value[read] > 0.0)):
            raise ValueError('eps_dc must be finite and > 0 in every dielectric element')
        others = ('eps_dc_yy', 'eps_dc_zz') if self.dimensions == 3 else ('eps_dc_yy',)
        if any(np.any(arrays[name][read] != value[read]) for name in others) or np.any(arrays['eps_dc_xy'][read]):
            raise ValueError("an anisotropic eps_dc is not solved by boundary elements (dielectrics 'materials' takes "
                             'one eps_dc per body): use the electrostatics type (finite elements)')
        return value

    def _dielectric_skeleton(self, planes) -> tuple:
        """(fem.bem_regions.RegionSkeleton, mesh element beside each panel, its mesh face / edge) of the conductors and
        the bodies of the materials' eps_dc in the background eps_r (module header); elements below the ground plane are
        left out."""
        from ...core.model_check import model_check_of
        from ...fem.bem_regions import BACKGROUND, conductor_side, mesh_skeleton, region_labels
        nodes, pairs, what = self._entity_nodes()
        closed = self._closed_entities()
        self._surface_entities(pairs, what, closed)   # its refusals: open and touching conductors
        closed = np.zeros(pairs.shape[0], dtype=bool) if closed is None else closed
        points, element_nodes = self.mesh.points, self._element_nodes()
        tolerance = self._window_planes()[1]
        below = np.zeros(self.mesh.n_elements, dtype=bool)
        crossing = below
        if self.ground_plane:
            height = points[element_nodes, self.dimensions - 1] - self.ground_position
            conductor_nodes = height[self.owner >= 0]
            self._check_above_ground(float(conductor_nodes.min()) + self.ground_position,
                                     float(np.ptp(points, axis=0).max()))
            below = np.all(height <= tolerance, axis=1)
            crossing = ~below & np.any(height < -tolerance, axis=1)
        excluded = below | (self.owner >= 0)
        permittivity = self._element_permittivity(~excluded)
        background = DTYPE(self.eps_r)
        first, second = pairs[:, 0], pairs[:, 1]
        outer = second < 0
        grounded = np.zeros(pairs.shape[0], dtype=bool)   # faces / edges in the ground plane: a body ends on it
        if self.ground_plane:
            grounded = np.all(np.abs(points[nodes, self.dimensions - 1] - self.ground_position) <= tolerance, axis=1)
        opening = outer & ~closed & ~grounded & ~excluded[first]
        labels, values = region_labels(pairs, permittivity, background, excluded, opening)
        if len(values) - 1 > MAX_REGIONS:
            raise ValueError(f'the materials give {len(values) - 1:,} dielectric bodies (limit {MAX_REGIONS}): a '
                             'graded or field-dependent eps_dc needs the electrostatics type (finite elements)')
        if np.any(crossing & (labels != BACKGROUND)):
            raise ValueError(f'a dielectric body crosses the ground plane {self.height_axis} = '
                             f'{self.ground_position:.6g} m: end it on the plane (its elements then stop there)')
        cut = opening & (labels[first] != BACKGROUND)
        if cut.any():
            present = ', '.join(f'{value:.4g}' for value in sorted({values[index] for index in labels[first[cut]]}))
            model_check_of(self.domain).refuse(
                f"'{self.name}': {int(cut.sum()):,} {what} of a dielectric body (eps_dc {present}) lie on the "
                'outer boundary of the mesh, beyond which the background eps_r begins: enlarge the window, set '
                'eps_r to the permittivity that fills open space, or let the body end on a mirror or ground plane',
                'the body ends at the window edge', key=f'{self.name} open dielectric')
        side = np.where(self.owner >= 0, conductor_side(self.owner), labels)
        side_first = side[first]
        side_second = np.where(outer, BACKGROUND, side[np.maximum(second, 0)])
        void = below[first] | (~outer & below[np.maximum(second, 0)])
        entities = np.flatnonzero(~closed & ~grounded & ~void & (side_first != side_second))
        region_planes = self._region_planes(planes, nodes, pairs, labels, len(values), tolerance)
        front, back = side_second[entities], side_first[entities]
        skeleton, row = mesh_skeleton(self.mesh, entities, front, back, first[entities], values, region_planes, planes,
                                      level=self.panel_refinement, tolerance=tolerance,
                                      axisymmetric=self.axisymmetric)
        beside = np.where((front < 0), second[entities], first[entities])   # the conductor element where there is one
        return skeleton, beside[row], entities[row]

    def _region_planes(self, planes, nodes, pairs, labels, n_regions, tolerance) -> tuple:
        """Per region the planes it has a mesh face / edge in (fem.bem_regions: it closes on its image there); the
        background (region 0) every plane."""
        found = [set() for _ in range(n_regions)]
        for number, (axis, position, _) in enumerate(planes):
            on_plane = np.all(np.abs(self.mesh.points[nodes, axis] - position) <= tolerance, axis=1)
            beside = pairs[on_plane].ravel()
            for region in np.unique(labels[beside[beside >= 0]]):
                if region > 0:
                    found[region].add(number)
        return (tuple(planes), *(tuple(planes[number] for number in sorted(numbers)) for numbers in found[1:]))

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
                'field_seconds': self.field_seconds, 'force_seconds': self.force_seconds}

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

    def add_force_body(self, body):
        """Register a forces_bem.BodyForce (force_calculation): its panels are picked at finalize."""
        self.force_bodies.append(body)
        self.panels = None
        self._dirty = True
        return body

    # --- solve ------------------------------------------------------------------
    def _check_gauge(self, solving) -> None:
        """Planar 2D without a ground or antisymmetry plane: >= 2 conductors (assembly), a voltage drive (solve)."""
        if not self.neutral:
            return
        if len(self.conductors) < 2:
            raise ValueError(f'{self._label()}: a single isolated conductor in planar 2D has no finite capacitance '
                             '(its potential grows like ln r): add a second conductor, the ground plane or an '
                             'antisymmetry plane')
        if solving and not any(conductor.drive == 'voltage' for conductor in self.conductors):
            raise ValueError(f'{self._label()}: planar 2D without a ground or antisymmetry plane needs a '
                             'voltage-driven conductor (the potential level; the total charge is held at 0)')

    def _assemble(self) -> None:
        """Y = A^-1 B and the Maxwell matrix (conductor_columns; dielectrics: bem_regions.dielectric_columns); the dense
        matrices (factored in place) or the H-matrix are dropped afterwards."""
        if self.panels is None or self._stale:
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
            if self._skeleton is not None:
                self._assemble_dielectrics(counts, timings)
            else:
                self._columns, unneutral, self.capacitance = conductor_columns(
                    self.panels, self.panel_conductor, len(self.conductors), self.permittivity, image=self.images,
                    neutral=self.neutral, counts=counts, timings=timings, method=self.resolved_method,
                    aca_tolerance=self.aca_tolerance, blocks=self._blocks, statistics=statistics, record=record)
                if self.neutral:
                    self._infinity = infinity_row(unneutral)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        self.assembly_seconds += timings['assembly']
        self.factor_seconds += timings.get('factor', 0.0)
        self.cg_seconds += timings.get('cg', 0.0)
        self.cg_iterations += int(statistics.pop('cg_iterations', 0))
        self.hmatrix_counts = statistics
        self.pair_counts = counts
        self.n_assemblies += 1

    def _assemble_dielectrics(self, counts, timings) -> None:
        from ...fem.bem_regions import dielectric_columns
        solution = dielectric_columns(self._skeleton, len(self.conductors), counts=counts, timings=timings)
        self._columns, self._free_columns = EPS0 * solution.equivalent, EPS0 * solution.free
        self._infinity = solution.infinity if self.neutral else None
        self.capacitance = EPS0 * solution.capacitance

    def _solve(self) -> None:
        """Conductor potentials and charges, the panel charge density, the energy and the display fields."""
        self._check_gauge(True)
        if self.capacitance is None or self._stale:
            self._assemble()
        factors = [conductor.mirror_factor for conductor in self.conductors]
        drives = [conductor.drive for conductor in self.conductors]
        values = [conductor.value / conductor.mirror_factor if conductor.drive == 'charge' else conductor.value
                  for conductor in self.conductors]   # charge targets of the drawn part
        try:
            voltages, charges = conductor_solution(self.capacitance, drives, values)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        self.potential_at_infinity = 0.0 if self._infinity is None else float(self._infinity @ voltages)
        self.density = self._columns @ (voltages - self.potential_at_infinity)
        self.free_density = self.density if self._free_columns is None else self._free_columns @ voltages
        self._charged = (self.panels, self.images, None if self._blocks is None else self._blocks.tree)
        self._charged_surfaces = self._surfaces
        unfolded = np.asarray(charges) * np.asarray(factors)
        for conductor in self.conductors:
            conductor.voltage = float(voltages[conductor.index])
            conductor.charge = float(unfolded[conductor.index])
        self.electric_energy = 0.5 * float(voltages @ charges) * self.window_mirror_factor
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
            panels, images, tree = self._charged
            if tree is not None and fast_field(self.resolved_method, targets.shape[0], panels.count):
                statistics = {}
                sums, gradients = point_sums_hmatrix(panels, self.density, targets, tolerance=self.aca_tolerance,
                                                     image=images, panel_tree=tree,
                                                     statistics=statistics)
                self.field_counts = statistics
            else:
                sums, gradients = point_sums(panels, self.density, targets, image=images)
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
        charge = np.bincount(self.panel_element, weights=weights * self.free_density, minlength=n)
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

    def body_force_totals(self, body) -> tuple:
        """(F, M) (3,) about the origin of a registered BodyForce from the solved charges (forces_bem module comment);
        the field sums through the H-matrix point sums where `evaluate` would take them (fast_field)."""
        started = time.perf_counter()
        panels = self._charged[0]

        def fast_tolerance(points, sources):
            return self.aca_tolerance if fast_field(self.resolved_method, points, sources) else None
        totals = self._charged_surfaces[body.name].totals(panels, self.density, self.permittivity, fast_tolerance)
        self.force_seconds += time.perf_counter() - started
        return totals

    # --- results ----------------------------------------------------------------
    def capacitance_matrix(self) -> tuple:
        """(conductor names, Maxwell matrix [F; 2D F/m]) q = C v (assembled on first use, no field work), its rows the
        charges of the unfolded conductors (terminal_network.mirror_rows: mixed mirror factors make it nonsymmetric)."""
        if self.capacitance is None or self._stale:
            self._assemble()
        return ([conductor.name for conductor in self.conductors],
                mirror_rows(self.capacitance, [conductor.mirror_factor for conductor in self.conductors]))

    def scalars(self) -> dict:
        """charge_<conductor> [C; 2D C/m], voltage_<conductor> [V] and electric_energy [J; 2D J/m] of the last solve."""
        values = {'electric_energy': self.electric_energy}
        for conductor in self.conductors:
            values[f'charge_{conductor.name}'] = conductor.charge
            values[f'voltage_{conductor.name}'] = conductor.voltage
        return values

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---------------
    def solution_state(self, materials=False) -> dict:
        return {'density': None if self.density is None else self.density.copy(), 'charged': self._charged,
                'charged_surfaces': self._charged_surfaces,
                'conductors': [(conductor.voltage, conductor.charge) for conductor in self.conductors],
                'potential_at_infinity': self.potential_at_infinity, 'electric_energy': self.electric_energy,
                'probes': [dict(probe.values) for probe in self.probes],
                'fields': {name: host_copy(self.fields[name]) for name in self.state_names}}

    def restore_solution(self, state) -> None:
        self.density = None if state['density'] is None else state['density'].copy()
        self._charged = state['charged']
        self._charged_surfaces = state['charged_surfaces']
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
