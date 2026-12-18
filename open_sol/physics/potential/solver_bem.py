"""electrostatics_bem on a triangle (planar 2D) or tetrahedron (3D) mesh (ElectrostaticsBEMPhysics): conductors in an
unbounded homogeneous dielectric by Laplace boundary elements on the conductor surfaces (fem.bem_laplace), a dense
Galerkin single-layer solve of one column per conductor, the Maxwell capacitance matrix, conductor potentials and
charges for voltage / floating / charge drives, the panel charge density, the stored energy, probes and the field at
the dielectric element centroids (display). The mesh only carries the conductor surfaces and the display: its window
is no boundary. Host numpy / scipy (state fields on the Domain's array module)."""
# Unknowns: the surface charge density sigma, constant per panel (every mesh face / edge between a conductor element
# and a non-conductor element, split 4^level (3D, on the curved P2 face) or 2^level (2D, along the P2 edge) times).
# Galerkin: int_i (V sigma) dS = int_i phi dS on every panel i, V sigma(x) = int G(x, y) sigma(y) dS_y with
#   3D G = 1 / (4 pi eps r) (ground at infinity), 2D G = -ln(r / R0) / (2 pi eps);
#   ground plane (coordinate z in 3D, y in 2D = ground_position): G(x, y) - G(x, P y), P the mirror (sign -1 images;
#   no R0 needed in 2D).
# The right-hand sides are the conductor columns B (B_ik = a_i on the panels of conductor k): Y = A^-1 B, C0 = B^T Y.
# 3D and 2D with a ground plane: C = C0 (potentials relative to infinity / the plane). Planar 2D without one (the
# gauge): a net line charge has a ln r potential with no finite value at infinity, so the total charge is held at 0
# and the potential at infinity c is a free constant: A sigma + c l = B v, l^T sigma = 0 gives sigma = Y (v - c 1),
# c = 1^T C0 v / 1^T C0 1, Q = C v with the neutral projection C = C0 - (C0 1)(1^T C0) / (1^T C0 1) (independent of
# R0, rows summing to 0: per-length capacitances between conductors, none to infinity). That needs >= 2 conductors and
# a voltage-driven one (the potential level); a single isolated 2D conductor has no finite capacitance (refused).
# Floating / charge drives: Q = C v solved for their potentials (terminal_network.solve_units: the voltage-driven
# conductors known, the others free). Energy W = v . Q / 2.
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import DTYPE, EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.host_memory import available_bytes
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.bem_laplace import (FOUR_PI, cholesky_columns, galerkin_lower, laplace_panels, log_capacity_radius,
                                point_sums)
from .terminal_network import solve_units

DRIVES = ('voltage', 'floating', 'charge')
MAX_PANELS = 20_000          # default dense limit (8 n^2 bytes: 3.2 GB; the factorisation ~ n^3 / 3 flops)
MAX_REFINEMENT = 3
DENSE_COPIES = 1             # n x n float64 arrays alive at once (assembled and factored in place)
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
    """(scale, shift) of fem.bem_laplace.galerkin_lower: 3D 1 / (4 pi eps); 2D -1 / (2 pi eps) and, without image
    panels, the ln(R0) / (2 pi eps) shift of the kernel -ln(r / R0) / (2 pi eps) (module header)."""
    if dimensions == 3:
        return 1.0 / (FOUR_PI * permittivity), 0.0
    scale = -1.0 / (2.0 * math.pi * permittivity)
    if image is not None:
        return scale, 0.0
    return scale, math.log(log_capacity_radius(panels)) / (2.0 * math.pi * permittivity)


def conductor_columns(panels, panel_conductor, n_conductors, permittivity, *, image=None, neutral=False, counts=None,
                      timings=None) -> tuple:
    """(Y = A^-1 B (n_panels, n_conductors), C0 = B^T Y, Maxwell matrix C) of fem.bem_laplace panels whose conductor
    index is panel_conductor (module header; neutral: the planar 2D gauge without a ground plane). counts / timings
    (dicts, updated): listed pairs per tier, 'assembly' / 'factor' seconds."""
    panel_conductor = np.asarray(panel_conductor, dtype=np.int64).reshape(-1)
    if panel_conductor.size != panels.count or np.any(panel_conductor < 0) or np.any(panel_conductor >= n_conductors):
        raise ValueError(f'every one of the {panels.count:,} panels needs a conductor index in [0, {n_conductors})')
    if neutral and n_conductors < 2:
        raise ValueError('a single isolated conductor in planar 2D has no finite capacitance (its potential grows like '
                         'ln r): add a second conductor or the ground plane')
    timings = {} if timings is None else timings
    started = time.perf_counter()
    scale, shift = single_layer_scales(panels.dimensions, permittivity, panels, image)
    matrix = galerkin_lower(panels, scale=scale, image=image, shift=shift, counts=counts)
    timings['assembly'] = time.perf_counter() - started
    started = time.perf_counter()
    incidence = np.zeros((panels.count, int(n_conductors)))
    incidence[np.arange(panels.count), panel_conductor] = panels.measure
    columns = cholesky_columns(matrix, incidence)
    del matrix
    timings['factor'] = time.perf_counter() - started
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
    element), probes by add_probe; the panels are made at finalize, the dense matrix at the first solve."""

    name = 'electrostatics_bem'
    type_label = 'electrostatics_bem'
    material_schema = {}
    coordinate_grids = ('cartesian',)

    def __init__(self, domain, *, eps_r=1.0, panel_refinement=0, ground_plane=False, ground_position=0.0,
                 field_output=True, max_panels=MAX_PANELS):
        if not (math.isfinite(eps_r) and eps_r > 0.0):
            raise ValueError(f'{self.type_label}: eps_r must be finite and > 0, got {eps_r!r}')
        if not 0 <= int(panel_refinement) <= MAX_REFINEMENT:
            raise ValueError(f'{self.type_label}: panel_refinement must lie in [0, {MAX_REFINEMENT}], got '
                             f'{panel_refinement!r}')
        if int(max_panels) < 1:
            raise ValueError(f'{self.type_label}: max_panels must be >= 1, got {max_panels!r}')
        self.eps_r = float(eps_r)
        self.panel_refinement = int(panel_refinement)
        self.ground_plane = bool(ground_plane)
        self.ground_position = float(ground_position)
        self.field_output = bool(field_output)
        self.max_panels = int(max_panels)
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

    @property
    def neutral(self) -> bool:
        """Planar 2D without a ground plane: total charge 0, the potential at infinity free (module header)."""
        return self.dimensions == 2 and not self.ground_plane

    @property
    def charge_unit(self) -> str:
        return 'C' if self.dimensions == 3 else 'C/m'

    @property
    def capacitance_unit(self) -> str:
        return 'F' if self.dimensions == 3 else 'F/m'

    @property
    def permittivity(self) -> float:
        return EPS0 * self.eps_r

    def finalize(self) -> None:
        """The conductor surface panels (module header); ValueError for a conductor without elements, a conductor face
        on the mesh's outer boundary (an open surface), touching conductors, panels on or below the ground plane, or
        more than max_panels panels / more dense memory than the host has."""
        if not self.conductors:
            raise ValueError(f'{self._label()}: no conductor: select the conductor domains with conductor features')
        present = np.bincount(self.owner[self.owner >= 0], minlength=len(self.conductors))
        empty = [conductor.name for conductor in self.conductors if present[conductor.index] == 0]
        if empty:
            raise ValueError(f"{self._label()}: conductor {', '.join(repr(name) for name in empty)} has no elements "
                             '(empty selection, or every domain claimed by a later conductor)')
        try:
            corners, element = (self._surface_3d() if self.dimensions == 3 else self._surface_2d())
            panels = laplace_panels(corners)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        if panels.count > self.max_panels:
            raise ValueError(f'{self._label()}: {panels.count:,} panels exceed max_panels = {self.max_panels:,} (dense '
                             f'matrix {8.0 * panels.count ** 2 / 1e9:.3g} GB, factorisation '
                             f'~{panels.count ** 3 / 3e9:.3g} Gflop): coarsen the mesh on the conductor surfaces, '
                             'lower panel_refinement, or raise max_panels knowingly')
        needed = 8.0 * panels.count * (panels.count + 2 * len(self.conductors))
        room = available_bytes()
        if room is not None and needed > room:
            raise ValueError(f'{self._label()}: the dense boundary matrix needs {needed / 1e9:.3g} GB of host memory, '
                             f'{room / 1e9:.3g} GB are available: coarsen the conductor surfaces')
        if self.ground_plane:
            axis = self.dimensions - 1
            extent = float(np.ptp(panels.corners.reshape(-1, self.dimensions), axis=0).max())
            lowest = float(panels.corners[:, :, axis].min())
            if not lowest > self.ground_position + 1e-9 * max(extent, abs(self.ground_position), 1e-300):
                raise ValueError(f"{self._label()}: conductor surfaces reach {'zy'[3 - self.dimensions]} = "
                                 f'{lowest:.6g} m, at or below the ground plane at {self.ground_position:.6g} m: '
                                 'every conductor must lie strictly above it (touching it is a short)')
            self.image = panels.mirrored(axis, self.ground_position)
        self.panels = panels
        self.panel_element = element
        self.panel_conductor = self.owner[element]
        self._columns = self._unneutral = self.capacitance = None
        self._dirty = True
        counts = np.bincount(self.panel_conductor, minlength=len(self.conductors))
        per = ', '.join(f'{conductor.name} {int(counts[conductor.index]):,}' for conductor in self.conductors)
        self.finalize_notes = [f'{panels.count:,} panels ({per}), longest panel edge '
                               f'{float(panels.diameter.max()):.3g} m; dense matrix '
                               f'{8.0 * panels.count ** 2 / 1e6:.4g} MB'
                               + ('; ground plane images' if self.ground_plane else '')]

    def _surface_3d(self) -> tuple:
        """(corners (n, 3, 3), conductor element per panel) of every face between a conductor element and a
        non-conductor element, split 4^panel_refinement times on the (curved) face."""
        from ..acoustics.surface3d import surface_triangles   # generic surface splitting (numpy + fem only)
        faces, element = self._surface_entities(self.mesh.face_elements, 'faces')
        surface = surface_triangles(self.mesh, faces, element, self.panel_refinement)
        return surface.corners, element[surface.face_row]

    def _surface_2d(self) -> tuple:
        """(corners (n, 2, 2), conductor element per panel) of every edge between a conductor element and a
        non-conductor element, cut into 2^panel_refinement chords of the (curved, P2) edge."""
        from ...fem.elements import edge_geometry
        edges, element = self._surface_entities(self.mesh.edge_elements, 'edges')
        pieces = 2 ** self.panel_refinement
        points, _, _ = edge_geometry(self.mesh, edges, np.linspace(0.0, 1.0, pieces + 1), 2)   # (k, m + 1, 2)
        corners = np.stack([points[:, :-1], points[:, 1:]], axis=2).reshape(-1, 2, 2)
        return corners, np.repeat(element, pieces)

    def _surface_entities(self, pairs, what) -> tuple:
        """(entities with one conductor side, that conductor element) of the mesh's (n, 2) element pairs."""
        pairs = np.asarray(pairs, dtype=np.int64)
        first, second = pairs[:, 0], pairs[:, 1]
        outer = second < 0
        owner_first = self.owner[first]
        owner_second = np.where(outer, -1, self.owner[np.maximum(second, 0)])
        open_entities = outer & (owner_first >= 0)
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
        return {'panels': 0 if self.panels is None else self.panels.count, 'assemblies': self.n_assemblies,
                'solves': self.n_solves, 'listed_pairs': dict(self.pair_counts),
                'assembly_seconds': self.assembly_seconds, 'factor_seconds': self.factor_seconds,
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
        """Y = A^-1 B and the Maxwell matrix (conductor_columns); the dense matrix is factored in place and dropped."""
        if self.panels is None:
            self.finalize()
        self._check_gauge(False)
        timings, counts = {}, {}
        try:
            self._columns, self._unneutral, self.capacitance = conductor_columns(
                self.panels, self.panel_conductor, len(self.conductors), self.permittivity, image=self.image,
                neutral=self.neutral, counts=counts, timings=timings)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        self.assembly_seconds += timings['assembly']
        self.factor_seconds += timings['factor']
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
        potential and E = 0, at or below the ground plane 0; elsewhere (outside the mesh too) the panel sums."""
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
            sums, gradients = point_sums(self.panels, self.density, points[outside], image=self.image)
            if self.dimensions == 3:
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
