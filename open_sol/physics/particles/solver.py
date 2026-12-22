"""charged_particle_tracing (ChargedParticlePhysics): relativistic charged particles (tracer.py) in the static E of an
electrostatics / electric_currents physics and the B of a magnetostatics (triangles) / magnetostatics_3d (tetrahedra)
physics on the same mesh, released at points or from boundaries, stopped or reflected where they leave the free
elements (window, obstacles, infinite-element layers); MeshParticleFields is the tracer's field / wall provider. The
releases of kind 'emitter' (emission.py) take their current from the field of each trace. One trace per changed source
field: in step() once the sources are solved, at the end of the study's solve
(read_sources), else on read (digest of the source fields).
Host numpy; the display fields per element on the domain's array module."""
# Source reads: a study may step this physics before its sources (without couplings their order is free), so every read
# (fields, scalars, results, step) compares a digest of the source fields with the traced one and re-traces on a change;
# step() traces only once every source has solved (n_solves > 0). The studies call read_sources() after the last solve
# (solver_hooks.SourceReadingSolver), so the trace's warnings reach the log.
# Space-charge feedback (enable_space_charge_feedback, by the coupling particles_electrostatics_space_charge): the
# stationary study iterates field -> trace -> space_charge -> field. The deposit is then split exactly at the element
# faces (residence.py), the study judges convergence on space_charge (primary field) beside V, and the warnings of the
# intermediate traces are dropped: read_sources() reports those of the last one.
from dataclasses import replace
import hashlib
import math
import time

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import C0, DTYPE, ELEMENTARY_CHARGE, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.metric import ring_angle
from ...core.model_check import model_check_of
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver
from ...fem.field_samplers import (ElementLinearVectorSampler, ElementVectorSampler, LagrangeGradientSampler,
                                   MagneticFluxSampler, locate_points)
from ...fem.sampling import Location
from .residence import ElementWalk
from .tracer import (AXISYMMETRIC, FLYING, INTERACTIONS, INVALID_START, MAX_STEPS, METHODS, NOT_EMITTED, PLANAR,
                     SPACE, STALL_CONTACTS, STATUS_NAMES, STEP_UNDERFLOW, STOPPED, TRANSIT_FRACTION, around_axis,
                     azimuth, kinetic_energy, momentum_per_mass, plane_to_space, to_plane, trace_particles)

TYPE_NAME = 'charged_particle_tracing'
SPACE_CHARGE_COUPLING = 'particles_electrostatics_space_charge'   # coupling.definitions_space_charge
ELECTRIC_SOURCE_KINDS = ('electrostatics', 'currents')   # FEM potential solver kinds read as E = -grad V
MAGNETIC_SOURCE_LABELS = {2: 'magnetostatics', 3: 'magnetostatics_3d'}   # type_label of the B source per dimension
RELEASE_DIRECTIONS = ('vector', 'isotropic', 'normal', 'lambert')
SURFACE_DIRECTIONS = ('normal', 'lambert')   # boundary releases only: about the normal into the free region
PLACEMENTS = ('random', 'even')   # boundary releases: seeded draws by area, or equal shares of the area in face order
STATE_NAMES = ('dwell_time', 'space_charge')
FIELD_INFOS = {
    'dwell_time': FieldInfo('dwell_time', 'Particle dwell time (summed over the traced particles)', unit='s',
                            signed=False, cmap='magma', primary=True),
    'space_charge': FieldInfo('space_charge', 'Space charge density of the particle currents', unit='C/m^3',
                              signed=True, cmap='RdBu_r'),
}
EMITTER_WITHOUT_FEEDBACK = ('the emitted current follows from the field without the beam in it and is too large, by '
                            'about the square root of the gap length over the virtual distance in a planar diode')
DEFAULT_WALL = 0          # wall index of the window edge and every boundary no wall / obstacle feature claims
START_OFFSET = 1e-9       # x the window diagonal: boundary releases start this far inside the free region
# automatic step: at most TRANSIT_FRACTION (tracer) of a small element crossed per step at top speed
SIZE_PERCENTILE = 10.0    # the 'small element' of the automatic step: this percentile of the free element sizes
RETURN_WARNING = 1e-3     # share of a release's current coming back to it that the feedback run reports
SELF_FIELD_WARNING = 0.1  # beta^2: the neglected magnetic self-force of a beam over its electric one
_BALANCE_TOLERANCE = 1e-6   # deposited charge against current x flight time (exact deposit: round-off)
_EVEN_STEPS = (0.7548776662466927, 0.5698402909980532)   # R2 low-discrepancy sequence: even points within 3D faces
_FOOT_ITERATIONS = 5      # Gauss-Newton steps to a crossing's parameters on its curved face (it lies on it)
_AXES = {PLANAR: ('x', 'y'), AXISYMMETRIC: ('r', 'z'), SPACE: ('x', 'y', 'z')}
_END_AXES = {PLANAR: ('x', 'y', 'z'), AXISYMMETRIC: ('r', 'z', 'phi'), SPACE: ('x', 'y', 'z')}


# ---- located points (tracer ParticleFields contract) ----
def _take(location, index):
    if isinstance(location, Location):
        return Location(location.element[index], location.reference[index])
    return location[index]


def _replace(location, rows, other):
    if isinstance(location, Location):
        element = np.array(location.element, dtype=np.int64)
        reference = np.array(location.reference)
        element[rows] = other.element
        reference[rows] = other.reference
        return Location(element, reference)
    values = np.array(location)
    values[rows] = other
    return values


class LocatedParticles:
    """Points located on the mesh: element (n,) int64 (-1 outside), free (n,) bool, and per geometry order the
    triangle sampling.Location (2D) or the reference coordinates (n, 3) (3D) the samplers' located() read."""
    __slots__ = ('element', 'free', 'locations')

    def __init__(self, element, free, locations):
        self.element = element
        self.free = free
        self.locations = locations

    def take(self, index) -> 'LocatedParticles':
        return LocatedParticles(self.element[index], self.free[index],
                                {order: _take(location, index) for order, location in self.locations.items()})

    def replaced(self, rows, other) -> 'LocatedParticles':
        """A copy with `rows` taken from `other` (len(rows) points); self is left as it is."""
        element = self.element.copy()
        free = self.free.copy()
        element[rows] = other.element
        free[rows] = other.free
        return LocatedParticles(element, free, {order: _replace(location, rows, other.locations[order])
                                                for order, location in self.locations.items()})


class MeshParticleFields:
    """tracer ParticleFields on a TriangleDomain (frame planar / axisymmetric) or a TetrahedronDomain (frame 3d): E and
    V from a LagrangeGradientSampler, B from a MagneticFluxSampler (triangles) or the magnetic source's flux_sampler()
    (tetrahedra: ElementVectorSampler / ElementLinearVectorSampler); either may be None (absent: 0). free: host bool
    per element where particles fly; face_wall / element_wall: wall index per mesh edge (2D) / face (3D) and per
    element (-1: unclaimed); element_height: _element_heights(mesh); walk: residence.ElementWalk (exact dwell times) or
    None. hit_faces: the mesh faces of the wall() calls, in the order of the trace's hits."""

    def __init__(self, domain, frame, free, electric, magnetic, face_wall, element_wall, element_height, walk=None):
        mesh = domain.mesh
        self.domain = domain
        self.frame = frame
        self.dimensions = int(domain.dimensions)
        self.n_elements = int(mesh.n_elements)
        extent = domain.physical_extent()
        self.length_scale = math.sqrt(sum((extent[2 * axis + 1] - extent[2 * axis]) ** 2
                                          for axis in range(self.dimensions)))
        self.free = free
        self.electric = electric
        self.magnetic = magnetic
        samplers = [sampler for sampler in (electric, magnetic) if sampler is not None]
        self.orders = tuple(sorted({int(sampler.geometry_order) for sampler in samplers}, reverse=True)) or (2,)
        self.face_wall = face_wall
        self.element_wall = element_wall
        self.element_height = element_height
        self.walk = walk
        self.hit_faces = []
        if self.dimensions == 2:
            self._vertices, self._faces, self._face_elements = mesh.triangles, mesh.element_edges, mesh.edge_elements
        else:
            self._vertices, self._faces, self._face_elements = mesh.tets, mesh.element_faces, mesh.face_elements

    def locate(self, plane) -> LocatedParticles:
        element, locations = None, {}
        for order in self.orders:   # the highest geometry order first: its elements decide free
            found, location = locate_points(self.domain, plane, order)
            locations[order] = location
            if element is None:
                element = found
        free = np.zeros(len(element), dtype=bool)
        inside = element >= 0
        free[inside] = self.free[element[inside]]
        return LocatedParticles(element, free, locations)

    def sample(self, located, plane) -> tuple:
        count = len(located.element)
        E, B, V = np.zeros((count, self.dimensions)), np.zeros((count, self.dimensions)), np.zeros(count)
        if self.electric is not None:
            E, V, _ = self.electric.located(plane, located.element,
                                            located.locations[int(self.electric.geometry_order)])
        if self.magnetic is not None:
            B, _ = self.magnetic.located(plane, located.element, located.locations[int(self.magnetic.geometry_order)])
        return E, B, V

    def wall(self, element, plane) -> tuple:
        """(wall index, unit normal out of the free element) of the closed face nearest a crossing point: barycentric
        coordinates of the straight element; among its faces towards the mesh boundary or a non-free element the
        smallest one (any face when none is closed: a crossing found in the next element of a curved edge). The normal
        is that of the surface locate() uses, at the point: the P2 edge with a quadratic-geometry source, the P2 face
        of a mesh with mid-edge nodes, else the straight one."""
        element = np.asarray(element, dtype=np.int64)
        nodes = self.domain.mesh.points[self._vertices[element]]                      # (k, d + 1, d)
        inverse = np.linalg.inv(np.transpose(nodes[:, 1:] - nodes[:, :1], (0, 2, 1)))  # rows: grad lambda_1..d
        rest = np.einsum('kij,kj->ki', inverse, plane - nodes[:, 0])
        barycentric = np.column_stack([1.0 - rest.sum(axis=1), rest])
        gradients = np.concatenate([-inverse.sum(axis=1, keepdims=True), inverse], axis=1)   # (k, d + 1, d)
        faces = np.asarray(self._faces[element], dtype=np.int64)
        pairs = np.asarray(self._face_elements[faces], dtype=np.int64)
        other = np.where(pairs[..., 0] == element[:, None], pairs[..., 1], pairs[..., 0])
        closed = (other < 0) | ~self.free[np.maximum(other, 0)]
        local = np.argmin(np.where(closed, barycentric, np.inf), axis=1)
        none = ~closed.any(axis=1)
        if none.any():
            local[none] = np.argmin(barycentric[none], axis=1)
        rows = np.arange(len(element))
        face, neighbour = faces[rows, local], other[rows, local]
        self.hit_faces.append(face)
        claimed = np.where(neighbour >= 0, self.element_wall[np.maximum(neighbour, 0)], -1)
        wall = self.face_wall[face]
        wall = np.where(wall >= 0, wall, np.where(claimed >= 0, claimed, DEFAULT_WALL))
        normal = -gradients[rows, local]
        if self.dimensions == 3 or self.orders[0] == 2:   # (one 3D locator, on the mesh's own geometry)
            curved = (_curved_edge_normals(self.domain.mesh, face, plane) if self.dimensions == 2
                      else _curved_face_normals(self.domain.mesh, element, local, plane))
            if curved is not None:   # turned out of the element as the straight face's
                normal = curved * np.where(np.einsum('kc,kc->k', curved, normal) < 0.0, -1.0, 1.0)[:, None]
        return wall, normal / np.linalg.norm(normal, axis=1, keepdims=True)


# ---- feature runtimes ----
class ParticleRelease:
    """A point_release / boundary_release: where (plane points (p, d), or mesh edges / faces int64), how many, the
    kinetic energy [eV], the direction rule ('vector' about `vector` (3,) in frame components: planar (x, y, z),
    axisymmetric (r, z, phi), 3d (x, y, z); 'isotropic'; boundaries also 'normal' / 'lambert' about the normal into the
    free region), the cone half angle `spread` [rad] and the current [A] (planar: per metre of depth) its particles
    carry; placement (boundaries): PLACEMENTS. start / stop: its slice of the solver's particles (set at finalize)."""

    def __init__(self, name, kind, places, count, energy, direction, vector, spread, current, placement='random'):
        if kind not in ('points', 'boundary'):
            raise ValueError(f"release '{name}': kind must be 'points' or 'boundary', got {kind!r}")
        if direction not in RELEASE_DIRECTIONS or (kind == 'points' and direction in SURFACE_DIRECTIONS):
            raise ValueError(f"release '{name}': direction {direction!r} does not fit a {kind} release")
        vector = np.asarray(vector, dtype=np.float64).reshape(3)
        if direction == 'vector' and not np.linalg.norm(vector) > 0.0:
            raise ValueError(f"release '{name}': direction 'vector' needs a non-zero vector")
        if not (int(count) >= 1 and energy >= 0.0 and 0.0 <= spread <= math.pi and current >= 0.0):
            raise ValueError(f"release '{name}': needs count >= 1, energy >= 0, spread in [0, 180] deg and current "
                             f'>= 0, got {count!r}, {energy!r}, {spread!r}, {current!r}')
        if placement not in PLACEMENTS:
            raise ValueError(f"release '{name}': placement must be one of {', '.join(PLACEMENTS)}, got {placement!r}")
        self.placement = placement
        self.name = name
        self.kind = kind
        self.places = places
        self.count = int(count)
        self.energy = float(energy)
        self.direction = direction
        self.vector = vector / max(np.linalg.norm(vector), 1e-300)
        self.spread = float(spread)
        self.current = float(current)
        self.start = self.stop = 0

    def result(self, solver) -> dict:
        """Table, one row per particle: start (plane), end (planar x, y, z; axisymmetric r, z, phi; 3d x, y, z), end
        time, kinetic energies, energy error, steps, status, wall; plus the trajectories of these particles (points,
        line_start) and released / absorbed_fraction / mean_end_energy."""
        trace = solver.traced(required=True)
        rows = slice(self.start, self.stop)
        frame = solver.frame
        start_plane = to_plane(frame, solver.particle_start[rows])
        end = trace.end_position[rows]
        if frame == AXISYMMETRIC:
            end = np.column_stack([np.hypot(end[:, 0], end[:, 1]), end[:, 2], azimuth(end)])
        start_energy = trace.start_energy[rows] / ELEMENTARY_CHARGE
        end_energy = trace.end_energy[rows] / ELEMENTARY_CHARGE
        error = trace.energy_change[rows] / ELEMENTARY_CHARGE
        status = trace.status[rows]
        walls = trace.wall[rows]
        labels = solver.wall_labels()
        table = [[index, *(float(value) for value in start_plane[row]), *(float(value) for value in end[row]),
                  float(trace.end_time[self.start + row]), float(start_energy[row]), float(end_energy[row]),
                  float(error[row]), int(trace.steps[self.start + row]), STATUS_NAMES[int(status[row])],
                  labels[int(walls[row])] if walls[row] >= 0 else '']
                 for row, index in enumerate(range(self.start, self.stop))]
        start_axes = _AXES[frame]
        end_axes = _END_AXES[frame]
        line_start = trace.line_start[self.start:self.stop + 1]
        absorbed = int(np.count_nonzero(status == STOPPED))
        finite = np.isfinite(end_energy)
        return {'kind': 'table',
                'columns': ['particle', *(f'start_{axis}' for axis in start_axes),
                            *(f'end_{axis}' for axis in end_axes), 'end_time', 'start_energy', 'end_energy',
                            'energy_error', 'steps', 'status', 'wall'],
                'units': ['', *('m' for _ in start_axes), *('rad' if axis == 'phi' else 'm' for axis in end_axes),
                          's', 'eV', 'eV', 'eV', '', '', ''],
                'rows': table, 'released': self.stop - self.start,
                'absorbed_fraction': absorbed / max(self.stop - self.start, 1),
                'mean_end_energy': float(np.mean(end_energy[finite])) if finite.any() else math.nan,
                'points': trace.points[line_start[0]:line_start[-1]], 'line_start': line_start - line_start[0]}


class ParticleWall:
    """A particle_wall / particle_obstacle: its wall index in the trace and its interaction (tracer INTERACTIONS).
    Reports the hits on it (solver_hooks.ScalarFeature: <feature>_count, _fraction, _current, _mean_energy)."""

    def __init__(self, name, index, interaction):
        self.name = name
        self.index = int(index)
        self.interaction = interaction

    def _hits(self, solver) -> tuple:
        trace = solver.traced(required=True)
        rows = np.flatnonzero(trace.hit_wall == self.index)
        return trace, rows

    def _totals(self, solver, trace, rows) -> dict:
        absorbed = rows[~trace.hit_reflected[rows]]
        energy = trace.hit_energy[absorbed] / ELEMENTARY_CHARGE
        released = max(trace.n_particles, 1)
        return {'count': int(absorbed.size), 'fraction': absorbed.size / released,
                'current': float(solver.particle_weight[trace.hit_particle[absorbed]].sum()),
                'mean_energy': float(energy.mean()) if energy.size else math.nan}

    def feature_scalars(self, solver) -> dict:
        """{<feature>_count, _fraction (of all released particles), _current [A] (planar A/m), _mean_energy [eV]} of
        the particles it absorbed; {} before a trace."""
        if solver.traced(required=False) is None:
            return {}
        trace, rows = self._hits(solver)
        return {f'{self.name}_{key}': value for key, value in self._totals(solver, trace, rows).items()}

    def result(self, solver) -> dict:
        """Table, one row per contact (absorbed or reflected): particle, its release, time, plane point, kinetic energy,
        reflected; plus count / fraction / current / mean_energy of the absorbed ones (feature_scalars)."""
        trace, rows = self._hits(solver)
        axes = _AXES[solver.frame]
        release_of = solver.release_names()
        table = [[int(trace.hit_particle[row]), release_of[int(trace.hit_particle[row])], float(trace.hit_time[row]),
                  *(float(value) for value in trace.hit_plane[row]),
                  float(trace.hit_energy[row] / ELEMENTARY_CHARGE), bool(trace.hit_reflected[row])] for row in rows]
        return {'kind': 'table', 'columns': ['particle', 'release', 'time', *axes, 'energy', 'reflected'],
                'units': ['', '', 's', *('m' for _ in axes), 'eV', ''], 'rows': table,
                **self._totals(solver, trace, rows)}


# ---- the physics ----
class ChargedParticlePhysics(PhysicsSolver):
    """Charged particles (one species: charge [C], mass [kg] > 0) traced through the static fields of the physics named
    electric_physics / magnetic_physics (bind_sources; at least one) on this physics' own domain: planar (3D motion in
    a field uniform along z), axisymmetric (3D motion in a field symmetric about the axis) or 3d. Releases, walls and
    obstacles come from the features; the trace runs once per changed source field (module header)."""

    name = TYPE_NAME
    type_label = TYPE_NAME
    material_schema = {}
    coordinate_grids = ('cartesian',)

    def __init__(self, domain, *, charge, mass, electric_physics=None, magnetic_physics=None, axisymmetric=False,
                 integrator='boris', time_step=0.0, steps_per_gyration=32, tolerance=1e-6, max_time, max_steps=100000,
                 wall_interaction='stop', trajectory_points=500, seed=1):
        checks = {'mass': math.isfinite(mass) and mass > 0.0, 'charge': math.isfinite(charge),
                  'integrator': integrator in METHODS, 'time_step': time_step >= 0.0,
                  'steps_per_gyration': int(steps_per_gyration) >= 4, 'tolerance': 0.0 < tolerance < 1.0,
                  'max_time': max_time > 0.0 and math.isfinite(max_time), 'max_steps': int(max_steps) >= 1,
                  'wall_interaction': wall_interaction in INTERACTIONS, 'trajectory_points': int(trajectory_points) >= 2,
                  'sources': bool(electric_physics or magnetic_physics)}
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"{TYPE_NAME}: invalid setting(s) {', '.join(bad)} (sources: at least one of "
                             'electric_physics / magnetic_physics)')
        self.charge, self.mass = float(charge), float(mass)
        self.electric_physics = electric_physics or None
        self.magnetic_physics = magnetic_physics or None
        self._axisymmetric = bool(axisymmetric)
        self.integrator = integrator
        self.time_step = float(time_step)
        self.steps_per_gyration = int(steps_per_gyration)
        self.tolerance = float(tolerance)
        self.max_time = float(max_time)
        self.max_steps = int(max_steps)
        self.wall_interaction = wall_interaction
        self.trajectory_points = int(trajectory_points)
        self.seed = int(seed)
        self.finalize_notes = []
        self.runtime_warnings = []
        self._physics_by_name = None
        self.space_charge_feedback = False
        self.prepare(domain)

    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    @property
    def axisymmetric(self) -> bool:
        return self.frame == AXISYMMETRIC

    @property
    def ring_angle(self) -> float:
        return ring_angle(0)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        if domain.grid_kind not in (TRIANGLE_MESH, TETRAHEDRON_MESH):
            raise ValueError(f'{self._label()}: needs a triangle or tetrahedron mesh, got {domain.grid_kind}')
        dims = int(domain.dimensions)
        if dims == 3 and self._axisymmetric:
            raise ValueError(f'{self._label()}: axisymmetric needs a 2D (triangle) model')
        self.domain = domain
        self.xp = domain.xp
        self.mesh = domain.mesh
        self.dimensions = dims
        self.frame = SPACE if dims == 3 else (AXISYMMETRIC if self._axisymmetric else PLANAR)
        count = self.mesh.n_elements
        if dims == 2:
            from ...fem.dofs import lagrange_dofs
            self.element_map = lagrange_dofs(self.mesh, 0)
            n_faces = self.mesh.n_edges
        else:
            from ...fem.dofs3d import lagrange_dofs_3d
            self.element_map = lagrange_dofs_3d(self.mesh, 0)
            n_faces = len(self.mesh.faces)
        self.fields = {name: self.xp.zeros(count, dtype=DTYPE) for name in STATE_NAMES}
        self.free = np.asarray(domain.window_elements(), dtype=bool).copy()
        self.element_wall = np.full(count, -1, dtype=np.int64)
        self.face_wall = np.full(n_faces, -1, dtype=np.int64)
        self.walls = [('window', self.wall_interaction)]   # (label, interaction) per wall index
        self.releases = []
        self.particle_start = None     # (n, 3) space positions [m] (finalize)
        self.particle_momentum = None  # (n, 3) momenta per mass [m/s]
        self.particle_weight = None    # (n,) charge flow [A] each stands for (sign of the charge)
        self._trace = None
        self._digest = None
        self._walk = None              # residence.ElementWalk (exact deposit), built once
        self._beam = {}                # totals of the latest trace (_beam_totals)
        self._previous_returned = {}   # their returned shares of the trace before it
        self._held_warnings = []       # feedback: the latest trace's warnings, reported by read_sources
        self.used_time_step = math.nan
        self.n_traces = 0
        self.trace_seconds = 0.0
        self.trace_counters = {}

    def bind_sources(self, physics_by_name) -> None:
        """The name -> solver mapping the source physics are looked up in at each trace (Simulation.physics: a live
        view, so physics added later are found)."""
        self._physics_by_name = physics_by_name

    def enable_space_charge_feedback(self) -> None:
        """The space_charge field goes back into the electric source (module header "Space-charge feedback"): at the
        coupling's create, before the first trace."""
        if self._trace is not None:
            raise RuntimeError(f'{self._label()}: the space-charge feedback must be switched on before the first trace')
        if not self.electric_physics:
            raise ValueError(f'{self._label()}: the space-charge feedback needs an electric field physics')
        self.space_charge_feedback = True

    @property
    def emitters(self) -> list:
        """The releases whose current follows the field (emission.SpaceChargeEmitter)."""
        return [release for release in self.releases if release.kind == 'emitter']

    @property
    def exact_residence(self) -> bool:
        """Dwell times split at the element faces: with the feedback or an emitter; else a step is booked whole."""
        return self.space_charge_feedback or bool(self.emitters)

    def element_walk(self) -> ElementWalk:
        if self._walk is None:
            self._walk = ElementWalk(self.mesh, self.free)
        return self._walk

    def finalize(self) -> None:
        """The particles of every release (positions, momenta, weights; seeded), the element sizes and volumes."""
        if not self.releases:
            raise ValueError(f'{self._label()}: no release: add a point_release or boundary_release')
        if not self.free.any():
            raise ValueError(f'{self._label()}: no element is free for the particles (obstacles cover the window)')
        self._check_walls()
        mesh = self.mesh
        if self.dimensions == 2:
            areas = np.asarray(self.domain.element_areas(), dtype=np.float64)
            size = np.sqrt(np.abs(areas))
            if self.frame == AXISYMMETRIC:
                volume = self.ring_angle * np.abs(areas) * np.abs(mesh.centroids()[:, 0])
            else:
                volume = np.abs(areas)   # per metre of depth
        else:
            volume = np.asarray(mesh.volumes(), dtype=np.float64)
            size = np.cbrt(volume)
        self.element_volume = volume
        self.element_size = float(np.percentile(size[self.free], SIZE_PERCENTILE))
        self.element_height = _element_heights(mesh)
        self._walk = None
        starts, momenta, weights, notes = [], [], [], []
        offset = 0
        for index, release in enumerate(self.releases):
            if release.kind == 'emitter':   # momenta and currents: per trace (_emit)
                start, note = release.place(self)
                momentum, weight = np.zeros_like(start), 0.0
                notes.append(note)
            else:
                rng = np.random.default_rng([self.seed, 2, index])
                start, momentum = self._release_particles(release, rng)
                weight = math.copysign(release.current / len(start), self.charge) if self.charge != 0.0 else 0.0
            starts.append(start)
            momenta.append(momentum)
            weights.append(np.full(len(start), weight))
            release.start, release.stop = offset, offset + len(start)
            offset += len(start)
        self.particle_start = np.concatenate(starts)
        self.particle_momentum = np.concatenate(momenta)
        self.particle_weight = np.concatenate(weights)
        self._trace = self._digest = None
        self.finalize_notes = [f'{offset:,} particles from {len(self.releases)} release(s), {len(self.walls) - 1} '
                               f'wall / obstacle feature(s), integrator {self.integrator}', *notes]

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """A trace when every source has solved and its field changed since the last trace (module header)."""
        self._ensure(required=False)

    def read_sources(self) -> None:
        """SourceReadingSolver: the trace of the sources' latest solves (module header); with the space-charge feedback
        also the warnings of that trace and of the beam (_feedback_warnings)."""
        if self._ensure(required=False) and self.space_charge_feedback:
            self.runtime_warnings.extend(self._held_warnings + self._feedback_warnings())
            self._held_warnings = []

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return dict(self.fields)

    def inject_source(self, name: str, array) -> None:
        raise ValueError(f"{self._label()} has no source slots; got '{name}'")

    def scalars(self) -> dict:
        """released, absorbed_fraction, flying_fraction, invalid_fraction, mean_end_energy [eV], max_energy_error [eV],
        time_step [s], emitted_current, returned_current [A], beam_charge [C] of the latest trace; {} before one."""
        trace = self.traced(required=False)
        if trace is None:
            return {}
        count = max(trace.n_particles, 1)
        status = trace.status
        flying = np.isin(status, (FLYING, MAX_STEPS, STEP_UNDERFLOW))
        end_energy = trace.end_energy / ELEMENTARY_CHARGE
        error = np.abs(trace.energy_change) / ELEMENTARY_CHARGE
        finite = np.isfinite(end_energy) & (status != INVALID_START) & (status != NOT_EMITTED)
        return {'released': float(trace.n_particles),
                'absorbed_fraction': np.count_nonzero(status == STOPPED) / count,
                'flying_fraction': np.count_nonzero(flying) / count,
                'invalid_fraction': np.count_nonzero(status == INVALID_START) / count,
                'mean_end_energy': float(end_energy[finite].mean()) if finite.any() else math.nan,
                'max_energy_error': float(error[finite].max()) if finite.any() else math.nan,
                'time_step': float(self.used_time_step), 'emitted_current': self._beam['emitted'],
                'returned_current': self._beam['returned'], 'beam_charge': self._beam['charge']}

    def work_counters(self) -> dict:
        counters = {'traces': self.n_traces, 'trace_seconds': self.trace_seconds,
                    'particles': 0 if self.particle_start is None else len(self.particle_start)}
        counters.update(self.trace_counters)
        return counters

    # --- definition API -----------------------------------------------------
    def add_blocked(self, mask) -> None:
        """Elements (host bool per element) where particles never fly and whose outline is the default wall (the
        infinite-element layers of the sources)."""
        self.free &= ~self._element_mask(mask)

    def add_obstacle(self, mask, interaction, name='obstacle') -> ParticleWall:
        """Elements (host bool per element) that are no free space: particles meet their outline with `interaction`
        (a later feature wins shared elements; wall features on the outline win the faces)."""
        mask = self._element_mask(mask)
        wall = self._new_wall(name, interaction)
        self.free &= ~mask
        self.element_wall[mask] = wall.index
        return wall

    def add_wall(self, faces, interaction, name='wall') -> ParticleWall:
        """Mesh edges (2D) / faces (3D) int64 with `interaction` where they bound the free region (faces between two
        free elements are crossed freely: no thin walls); a later feature wins shared faces."""
        faces = np.unique(np.asarray(faces, dtype=np.int64).reshape(-1))
        if faces.size and (faces[0] < 0 or faces[-1] >= len(self.face_wall)):
            raise ValueError(f'{self._label()}: wall face index out of range')
        wall = self._new_wall(name, interaction)
        self.face_wall[faces] = wall.index
        return wall

    def add_release(self, release: ParticleRelease) -> ParticleRelease:
        if release.kind == 'points':
            places = np.asarray(release.places, dtype=np.float64).reshape(-1, self.dimensions)
            release.places = places
        else:
            release.places = np.unique(np.asarray(release.places, dtype=np.int64).reshape(-1))
            if release.places.size and (release.places[0] < 0 or release.places[-1] >= len(self.face_wall)):
                raise ValueError(f"{self._label()}: release '{release.name}': face index out of range")
        if not len(release.places):
            raise ValueError(f"{self._label()}: release '{release.name}' selects no point / boundary")
        self.releases.append(release)
        return release

    def _new_wall(self, name, interaction) -> ParticleWall:
        if interaction not in INTERACTIONS:
            raise ValueError(f"{self._label()}: interaction must be one of {', '.join(INTERACTIONS)}, got "
                             f'{interaction!r}')
        wall = ParticleWall(name, len(self.walls), interaction)
        self.walls.append((name, interaction))
        return wall

    def _element_mask(self, mask) -> np.ndarray:
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.size != self.mesh.n_elements:
            raise ValueError(f'{self._label()}: element mask has {mask.size} values, expected {self.mesh.n_elements}')
        return mask

    def _check_walls(self) -> None:
        """A wall none of whose faces bounds the free region (all between two free elements: no thin walls) would
        never act: ValueError."""
        mesh = self.mesh
        pairs = np.asarray(mesh.edge_elements if self.dimensions == 2 else mesh.face_elements, dtype=np.int64)
        free_first = (pairs[:, 0] >= 0) & self.free[np.maximum(pairs[:, 0], 0)]
        free_second = (pairs[:, 1] >= 0) & self.free[np.maximum(pairs[:, 1], 0)]
        closing = free_first != free_second            # one free side: the face bounds the free region
        claimed = self.face_wall >= 0
        acting = np.unique(self.face_wall[claimed & closing])
        idle = [name for index, (name, _) in enumerate(self.walls)
                if index not in acting and np.any(self.face_wall == index)]
        if idle:
            raise ValueError(f"{self._label()}: particle wall(s) {', '.join(idle)} lie only between free elements "
                             '(interior lines / faces): particles cross them freely (no thin walls); select a '
                             'boundary of the free region or make the far side a particle_obstacle')

    def wall_labels(self) -> list:
        return [label for label, _ in self.walls]

    def release_names(self) -> list:
        """Release name per particle."""
        names = []
        for release in self.releases:
            names.extend([release.name] * (release.stop - release.start))
        return names

    # --- releases -------------------------------------------------------------
    def _release_particles(self, release, rng) -> tuple:
        """(start (n, 3) space positions [m], momenta per mass (n, 3) [m/s]) of a release."""
        if release.kind == 'points':
            plane = np.repeat(release.places, release.count, axis=0)
            self._check_free(release, release.places)
            normal = None
        else:
            plane, normal = self._surface_points(release, rng)
        start = plane_to_space(self.frame, plane)
        count = len(start)
        if release.direction == 'isotropic':
            axis, cosine = np.tile([0.0, 0.0, 1.0], (count, 1)), 1.0 - 2.0 * rng.random(count)
        elif release.direction == 'lambert':
            axis, cosine = normal, np.sqrt(rng.random(count))
        else:
            axis = normal if release.direction == 'normal' else np.tile(self._space_vector(release.vector), (count, 1))
            cosine = 1.0 - rng.random(count) * (1.0 - math.cos(release.spread))
        direction = around_axis(axis, cosine, rng)
        speed = momentum_per_mass(release.energy * ELEMENTARY_CHARGE, self.mass)
        return start, float(speed) * direction

    def _space_vector(self, vector) -> np.ndarray:
        """Space components of a frame vector at azimuth 0 (axisymmetric (r, z, phi) -> (X, Y, Z) = (r, phi, z))."""
        if self.frame == AXISYMMETRIC:
            return np.array([vector[0], vector[2], vector[1]])
        return np.asarray(vector, dtype=np.float64)

    def _check_free(self, release, plane) -> None:
        element, _ = locate_points(self.domain, plane, 2)
        bad = (element < 0) | ~self.free[np.maximum(element, 0)]
        if bad.any():
            listed = ', '.join('(' + ', '.join(f'{value:.4g}' for value in point) + ')' for point in plane[bad][:5])
            raise ValueError(f"{self._label()}: release '{release.name}': point(s) {listed} lie outside the free "
                             'region (outside the window, in an obstacle or an infinite-element layer)')

    def _surface_points(self, release, rng) -> tuple:
        """(plane points (count, d) START_OFFSET inside the free region, space unit normals (count, 3) into it) drawn
        on the release's faces that bound a free element, by face area (axisymmetric: ring area at the chord
        midpoint; within a face uniform in its parameters, on the P2 geometry)."""
        mesh = self.mesh
        faces, element, weight = self.release_faces(release)
        cumulative = np.cumsum(weight)
        if release.placement == 'even':   # the middle of `count` equal shares of the area
            position = (np.arange(release.count) + 0.5) / release.count * cumulative[-1]
            chosen = np.minimum(np.searchsorted(cumulative, position, side='right'), len(faces) - 1)
        else:
            chosen = rng.choice(len(faces), size=release.count, p=weight / float(weight.sum()))
        face, element = faces[chosen], element[chosen]
        if self.dimensions == 2:
            along = (np.clip((position - cumulative[chosen]) / weight[chosen] + 1.0, 0.0, 1.0)
                     if release.placement == 'even' else rng.random(len(face)))
            point, normal = edge_points(mesh, face, along)
        else:
            draw = (np.mod(0.5 + np.arange(1, len(face) + 1)[:, None] * np.array(_EVEN_STEPS), 1.0)
                    if release.placement == 'even' else rng.random((len(face), 2)))
            root = np.sqrt(draw[:, 0])
            point, normal = face_points(mesh, face, element, np.column_stack(
                [1.0 - root, root * (1.0 - draw[:, 1]), root * draw[:, 1]]))
        normal = self.into_element(point, normal, element)
        plane = point + self.start_offset() * normal
        return plane, self.space_normal(normal)

    def start_offset(self) -> float:
        """START_OFFSET x the window diagonal [m]."""
        extent = self.domain.physical_extent()
        return START_OFFSET * math.sqrt(sum((extent[2 * axis + 1] - extent[2 * axis]) ** 2
                                            for axis in range(self.dimensions)))

    def into_element(self, point, normal, element) -> np.ndarray:
        """Face normals (n, d), either sign, turned into their elements."""
        outward = np.einsum('nd,nd->n', normal, point - self.mesh.centroids()[element]) > 0.0
        return np.where(outward[:, None], -normal, normal)

    def space_normal(self, normal) -> np.ndarray:
        """(n, 3) space vectors of drawn-plane vectors (n, d) at azimuth 0."""
        if self.frame == PLANAR:
            return np.column_stack([normal, np.zeros(len(normal))])
        if self.frame == AXISYMMETRIC:
            return np.column_stack([normal[:, 0], np.zeros(len(normal)), normal[:, 1]])
        return normal

    def release_faces(self, release) -> tuple:
        """(faces, the free element behind each, weight: length / length x r / area) of a boundary release's faces that
        bound the free region; ValueError where its direction does not fit them."""
        mesh = self.mesh
        faces = release.places
        pairs = np.asarray((mesh.edge_elements if self.dimensions == 2 else mesh.face_elements)[faces], dtype=np.int64)
        first, second = pairs[:, 0], pairs[:, 1]
        free_first = self.free[first]
        free_second = (second >= 0) & self.free[np.maximum(second, 0)]
        if release.direction in SURFACE_DIRECTIONS and (free_first & free_second).any():
            raise ValueError(f"{self._label()}: release '{release.name}': direction '{release.direction}' needs faces "
                             'with free space on one side only; some selected faces lie inside the free region (use '
                             "'vector' or 'isotropic' there)")
        keep = free_first | free_second
        if not keep.any():
            raise ValueError(f"{self._label()}: release '{release.name}': no selected face touches the free region")
        faces, element = faces[keep], np.where(free_first, first, second)[keep]
        if self.dimensions == 2:
            ends = mesh.points[mesh.edges[faces]]                       # (f, 2, 2)
            weight = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
            if self.frame == AXISYMMETRIC:
                weight = weight * 0.5 * np.abs(ends[:, 0, 0] + ends[:, 1, 0])
        else:
            corners = mesh.points[mesh.faces[faces]]
            weight = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                                          axis=1)
        if not float(weight.sum()) > 0.0:
            raise ValueError(f"{self._label()}: release '{release.name}': its faces have no area (the axis?)")
        return faces, element, weight

    # --- sources and the trace --------------------------------------------------
    def _source(self, name):
        if self._physics_by_name is None:
            raise RuntimeError(f'{self._label()}: no physics mapping bound (bind_sources) to find source {name!r} in')
        solver = self._physics_by_name.get(name)
        if solver is None:
            raise ValueError(f"{self._label()}: source physics '{name}' is not a physics of this model")
        if getattr(solver, 'domain', None) is not self.domain:
            raise ValueError(f"{self._label()}: source physics '{name}' runs on another mesh; particles read its "
                             'field by element, so both must use the same mesh')
        return solver

    def _sources(self) -> tuple:
        """(electric source solver or None, magnetic source solver or None), checked."""
        electric = magnetic = None
        if self.electric_physics:
            name = self.electric_physics
            electric = self._source(name)
            if getattr(electric, 'kind', None) not in ELECTRIC_SOURCE_KINDS or not hasattr(electric, 'nodal_field'):
                raise TypeError(f"{self._label()}: electric source '{name}' ({type(electric).__name__}) is no "
                                'electrostatics / electric_currents physics on an element mesh')
            if int(getattr(electric, 'azimuthal_order', 0) or 0):
                raise ValueError(f"{self._label()}: electric source '{name}' solves azimuthal_order != 0 (a cos(m phi) "
                                 'field is not static and symmetric)')
            if getattr(electric, 'mesh_displacement', None) is not None:
                raise ValueError(f"{self._label()}: electric source '{name}' lives on a moving mesh; particles follow "
                                 'the reference mesh')
            self._check_frame(name, electric)
        if self.magnetic_physics:
            name = self.magnetic_physics
            magnetic = self._source(name)
            expected = MAGNETIC_SOURCE_LABELS[self.dimensions]
            if getattr(magnetic, 'type_label', None) != expected or (self.dimensions == 3
                                                                      and not hasattr(magnetic, 'flux_sampler')):
                raise TypeError(f"{self._label()}: magnetic source '{name}' ({type(magnetic).__name__}) is no "
                                f'{expected} physics on an element mesh')
            self._check_frame(name, magnetic)
        return electric, magnetic

    def _check_frame(self, name, solver) -> None:
        if self.dimensions == 2 and bool(getattr(solver, 'axisymmetric', False)) != (self.frame == AXISYMMETRIC):
            raise ValueError(f"{self._label()}: source '{name}' and this physics differ in geometry (planar / "
                             'axisymmetric): set the same')

    def _source_fields(self):
        """(digest, (dofs, V) or None, B input or None) of the sources' latest solves, or None while one is unsolved;
        B input: (dofs, A) on triangles, the source's flux_sampler() on tetrahedra (kept there per solve, digested
        once)."""
        electric, magnetic = self._sources()
        if any(solver is not None and int(solver.n_solves) == 0 for solver in (electric, magnetic)):
            return None
        digest = hashlib.blake2b(digest_size=16)
        electric_input = magnetic_input = None
        if electric is not None:
            dofs, values = electric.nodal_field()
            values = np.ascontiguousarray(to_host(values), dtype=np.float64)
            digest.update(b'E' + values.tobytes())
            electric_input = (dofs, values)
        if magnetic is not None:
            if self.dimensions == 2:
                dofs, values = magnetic.fem_field('A')
                values = np.ascontiguousarray(to_host(values), dtype=np.float64)
                magnetic_input = (dofs, values)
                digest.update(b'B' + values.tobytes())
            else:
                magnetic_input = magnetic.flux_sampler()
                digest.update(b'B' + magnetic_input.fingerprint())
        return digest.digest(), electric_input, magnetic_input

    def _ensure(self, required) -> bool:
        """Trace when the source fields changed since the last trace; False (required False) or ValueError (required)
        while a source is unsolved."""
        inputs = self._source_fields()
        if inputs is None:
            if required:
                raise ValueError(f'{self._label()}: its source physics ({self._source_text()}) are not solved yet: run '
                                 'a stationary study that solves them')
            return False
        if self._trace is None or inputs[0] != self._digest:
            self._run_trace(inputs)
        return True

    def _source_text(self) -> str:
        return ', '.join(f"'{name}'" for name in (self.electric_physics, self.magnetic_physics) if name)

    def traced(self, required=True):
        """The tracer.ParticleTrace of the current source fields (traced now if they changed); None (required False)
        while a source is unsolved."""
        return self._trace if self._ensure(required) else None

    def _run_trace(self, inputs) -> None:
        digest, electric_input, magnetic_input = inputs
        if self.particle_start is None:
            self.finalize()
        electric = None if electric_input is None else LagrangeGradientSampler(self.domain, *electric_input, -1.0)
        if magnetic_input is None:
            magnetic = None
        elif self.dimensions == 2:
            magnetic = MagneticFluxSampler(self.domain, *magnetic_input, axisymmetric=self.frame == AXISYMMETRIC)
        else:
            magnetic = magnetic_input
        fields = MeshParticleFields(self.domain, self.frame, self.free, electric, magnetic, self.face_wall,
                                    self.element_wall, self.element_height,
                                    self.element_walk() if self.exact_residence else None)
        gap_time, gap_charge, launched = self._emit(fields) if self.emitters else (0.0, 0.0, None)
        top_momentum = self._top_momentum(electric_input)
        dt = self.time_step if self.time_step > 0.0 else self.automatic_step(top_momentum, magnetic)
        started = time.perf_counter()
        trace = trace_particles(fields, self.charge, self.mass, self.particle_start, self.particle_momentum,
                                self.particle_weight, max_time=self.max_time, time_step=dt, max_steps=self.max_steps,
                                interactions=[INTERACTIONS.index(interaction) for _, interaction in self.walls],
                                method=self.integrator, seed=self.seed, tolerance=self.tolerance,
                                speed_scale=top_momentum, trajectory_points=self.trajectory_points,
                                launched=launched)
        self.trace_seconds += time.perf_counter() - started
        self.n_traces += 1
        self._trace, self._digest, self.used_time_step = trace, digest, dt
        self.trace_counters = dict(trace.counters)
        messages = []
        invalid = int(np.count_nonzero(trace.status == INVALID_START))
        if invalid:
            messages.append(f'{invalid} particle(s) start outside the free region and were not traced '
                            '(status invalid_start)')
        unfinished = trace.status == MAX_STEPS
        if unfinished.any():
            times = trace.end_time[unfinished]
            boris = '' if self.integrator != 'boris' else (
                f' (at this step, {dt:.3g} s, max_time takes {math.ceil(self.max_time / dt):,}) or lengthen the time '
                'step')
            messages.append(
                f'{np.count_nonzero(unfinished)} of {trace.n_particles} particle(s) were cut at max_steps '
                f'{self.max_steps:,} before max_time {self.max_time:g} s (status max_steps, at t = {times.min():.3g} '
                f'to {times.max():.3g} s): their end points, the absorbed fractions and the dwell time are '
                f'incomplete; shorten max_time or raise max_steps{boris}')
        stuck = int(trace.counters['stuck_particles'])
        if stuck:
            ending = 'ended there, status step_underflow' if self.integrator == 'adaptive' else 'traced on'
            messages.append(
                f'{stuck} particle(s) stuck at a reflecting wall ({STALL_CONTACTS} reflections in a row without '
                f'moving; {ending}): a corner narrower than the step or a force pressing them on the wall; refine the '
                "mesh there, shorten the time step or let that wall 'stop' them")
        underflow = int(np.count_nonzero(trace.status == STEP_UNDERFLOW))
        if self.integrator == 'adaptive':
            underflow -= stuck   # ended with this status
        if underflow > 0:
            messages.append(f'{underflow} particle(s) stopped at the smallest adaptive step (status '
                            'step_underflow): loosen the tolerance or shorten the time step')
        if self.space_charge_feedback:
            self._held_warnings = messages
        else:
            self.runtime_warnings.extend(messages)
        dwell_time, dwell_charge = trace.dwell_time + gap_time, trace.dwell_charge + gap_charge
        self._previous_returned = self._beam.get('returned_shares', {})
        self._beam = self._beam_totals(trace, fields, dwell_charge)
        density = np.where(self.element_volume > 0.0, dwell_charge / np.maximum(self.element_volume, 1e-300), 0.0)
        for name, values in (('dwell_time', dwell_time), ('space_charge', density)):
            self.xp.copyto(self.fields[name], self.xp.asarray(values, dtype=DTYPE))

    def _emit(self, fields) -> tuple:
        """(gap dwell time [s], gap charge [C] per element, launched (n,) bool) of the emitters in this trace's field;
        their slices of particle_momentum / particle_weight are set in new arrays (a kept solution_state holds the old
        ones). Without the feedback the law reads a field that does not know the beam: a model_check refusal."""
        if not self.space_charge_feedback:
            names = ', '.join(f"'{release.name}'" for release in self.emitters)
            model_check_of(self.domain).refuse(
                f'{self._label()}: the space-charge-limited emitter(s) {names} need the coupling '
                f'{SPACE_CHARGE_COUPLING} from this physics to its electrostatics', EMITTER_WITHOUT_FEEDBACK,
                key=(self.name, 'emitter without feedback'))
        self.particle_momentum, self.particle_weight = self.particle_momentum.copy(), self.particle_weight.copy()
        gap_time, gap_charge = np.zeros(self.mesh.n_elements), np.zeros(self.mesh.n_elements)
        launched = np.ones(len(self.particle_weight), dtype=bool)
        for release in self.emitters:
            rows = slice(release.start, release.stop)
            emission = release.emit(self, fields)
            self.particle_momentum[rows], self.particle_weight[rows] = emission.momentum, emission.current
            launched[rows] = emission.current != 0.0
            gap_time += emission.gap_time
            gap_charge += emission.gap_charge
        return gap_time, gap_charge, launched

    def _beam_totals(self, trace, fields, dwell_charge) -> dict:
        """{emitted, returned (absorbed on the faces of their own release) [A], charge (in flight) [C], returned_shares
        {release: share of its current}, flying_share (of the current, not absorbed), beta_squared (the fastest
        particle with a current)} of a trace; RuntimeError when an exact deposit is not the current x flight time."""
        weight = self.particle_weight
        if self.exact_residence:
            gap = sum(float(np.sum(release.emission.gap_charge)) for release in self.emitters)
            deposited = float(np.sum(dwell_charge))
            expected = float(np.dot(weight, trace.end_time)) + gap
            scale = float(np.dot(np.abs(weight), trace.end_time)) + abs(gap)
            if not abs(deposited - expected) <= _BALANCE_TOLERANCE * scale:
                raise RuntimeError(f'{self._label()}: the deposited charge {deposited:.9g} C is not current x flight '
                                   f'time, {expected:.9g} C')
        faces = np.concatenate(fields.hit_faces) if fields.hit_faces else np.zeros(0, dtype=np.int64)
        if len(faces) != len(trace.hit_wall):
            raise RuntimeError(f'{self._label()}: {len(faces)} wall faces for {len(trace.hit_wall)} recorded hits')
        flying = np.isin(trace.status, (FLYING, MAX_STEPS, STEP_UNDERFLOW))
        total = float(np.abs(weight).sum())
        flying_share = float(np.abs(weight[flying]).sum()) / total if total > 0.0 else 0.0
        returned, shares = 0.0, {}
        for release in self.releases:
            if release.kind == 'points':
                continue
            own = ((trace.hit_particle >= release.start) & (trace.hit_particle < release.stop) & ~trace.hit_reflected
                   & np.isin(faces, release.places))
            back, total = (float(values.sum()) for values in (weight[trace.hit_particle[own]],
                                                              weight[release.start:release.stop]))
            returned += back
            shares[release.name] = back / total if total != 0.0 else 0.0
        fastest = np.nan_to_num(np.maximum(trace.start_energy, trace.end_energy)[weight != 0.0])
        gamma = 1.0 + (float(fastest.max()) if fastest.size else 0.0) / (self.mass * C0 * C0)
        return {'emitted': float(weight.sum()), 'returned': returned, 'charge': float(np.sum(dwell_charge)),
                'returned_shares': shares, 'flying_share': flying_share, 'beta_squared': 1.0 - 1.0 / gamma ** 2}

    def _feedback_warnings(self) -> list:
        """What the final state of a self-consistent beam leaves out or cannot be: current turned back to its emitter
        (in one of the last two traces: a virtual cathode swings between two states), rays without an end and the
        magnetic self-field; plus the emitters' own warnings."""
        messages = [message for release in self.emitters for message in release.warnings(self)]
        if self._beam['flying_share'] > RETURN_WARNING:
            messages.append(f"{100.0 * self._beam['flying_share']:.3g} % of the current is not absorbed within "
                            f'max_time {self.max_time:g} s (or max_steps): a steady beam goes on beyond that, so the '
                            'space charge of the rest of these paths is missing; raise max_time, unless they never '
                            'leave')
        emitting = {release.name for release in self.emitters}
        for name, share in self._beam['returned_shares'].items():
            share = max(share, self._previous_returned.get(name, 0.0))
            if share > RETURN_WARNING and name in emitting:
                messages.append(f"{100.0 * share:.3g} % of the current of emitter '{name}' turns back to it (a "
                                'magnetic field or an electrode): its emission law assumes that none returns, so the '
                                'current is too large')
            elif share > RETURN_WARNING:
                messages.append(
                    f"{100.0 * share:.3g} % of the current of release '{name}' turns back to the boundary it left. If "
                    'its own space charge (not a magnetic field or an electrode) stops it, the prescribed current is '
                    'above the space-charge limit: a virtual cathode, which has no steady ray solution, so this result '
                    'is not reliable. Lower the current or use a space_charge_limited_emitter')
        if self._beam['beta_squared'] > SELF_FIELD_WARNING:
            messages.append(
                f"the beam reaches v = {math.sqrt(self._beam['beta_squared']):.3g} c: the magnetic field of its own "
                'current, which is not computed, would cancel up to '
                f"{100.0 * self._beam['beta_squared']:.3g} % of the sideways push of its space charge; the beam "
                'spreads less in reality')
        return messages

    def _top_momentum(self, electric_input) -> float:
        """|u| [m/s] at the largest start energy plus |q| (V_max - V_min) of the electric source."""
        energy = float(kinetic_energy(self.particle_momentum, self.mass).max()) if len(self.particle_momentum) else 0.0
        if electric_input is not None and electric_input[1].size:
            energy += abs(self.charge) * float(np.ptp(electric_input[1]))
        return float(momentum_per_mass(energy, self.mass))

    def automatic_step(self, top_momentum, magnetic) -> float:
        """time_step 0: the least of max_time, TRANSIT_FRACTION x the SIZE_PERCENTILE element size / the top speed and
        1 / steps_per_gyration of the shortest gyration period 2 pi m / (|q| B_max) (B_max over the free element
        centroids; tetrahedra: over their values, corners where B is linear per element)."""
        candidates = [self.max_time]
        if top_momentum > 0.0:
            speed = top_momentum / math.sqrt(1.0 + (top_momentum / C0) ** 2)
            candidates.append(TRANSIT_FRACTION * self.element_size / speed)
        flux = self._largest_flux(magnetic)
        if flux > 0.0 and self.charge != 0.0:
            candidates.append(2.0 * math.pi * self.mass / (abs(self.charge) * flux) / self.steps_per_gyration)
        return min(candidates)

    def _largest_flux(self, magnetic) -> float:
        if magnetic is None:
            return 0.0
        if isinstance(magnetic, (ElementVectorSampler, ElementLinearVectorSampler)):
            values = magnetic.values[self.free]   # (k, 3) or (k, 4, 3): |B| of a linear B peaks at a corner
        else:
            values, valid = magnetic(self.domain.host_centroids(False)[self.free])
            values = values[valid]
        return float(np.linalg.norm(values, axis=-1).max()) if len(values) else 0.0

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---------------
    def solution_state(self, materials=False) -> dict:
        return {'fields': {name: host_copy(self.fields[name]) for name in STATE_NAMES}, 'trace': self._trace,
                'digest': self._digest, 'time_step': self.used_time_step, 'beam': self._beam,
                'emission': (self.particle_momentum, self.particle_weight,
                             [release.emission for release in self.emitters])}

    def restore_solution(self, state) -> None:
        for name, values in state['fields'].items():
            write_host_into(self.fields[name], values)
        self._trace, self._digest, self.used_time_step = state['trace'], state['digest'], state['time_step']
        self._beam = state['beam']
        self.particle_momentum, self.particle_weight, emissions = state['emission']
        for release, emission in zip(self.emitters, emissions):
            release.emission = emission

    # --- display ---------------------------------------------------------------
    def _element_values(self, component) -> tuple:
        if component not in STATE_NAMES:
            raise KeyError(f"{self._label()} has no field '{component}'")
        self._ensure(required=False)
        return self.element_map, np.asarray(to_host(self.fields[component]), dtype=np.float64)

    def fem_field(self, component) -> tuple:
        """(P0 DofMap, host values per element) of a display component (triangles)."""
        return self._element_values(component)

    def lagrange_field(self, component) -> tuple:
        """(P0 DofMap3D, host values per element) of a display component (tetrahedra)."""
        return self._element_values(component)

    def renderer(self):
        """The display fields; with the space-charge feedback space_charge is the primary one (the stationary study
        judges the convergence of a loop on the primary fields)."""
        primary = 'space_charge' if self.space_charge_feedback else 'dwell_time'
        infos = {name: replace(info, primary=name == primary) for name, info in FIELD_INFOS.items()}
        if self.dimensions == 2:
            from ...fem.renderer import FEMFieldRenderer
            return FEMFieldRenderer(self, self.name, infos, self._time_label)
        from ...fem.renderer3d import LagrangeSampleRenderer
        return LagrangeSampleRenderer(self, self.name, infos, self._time_label)

    def _time_label(self) -> str:
        count = 0 if self.particle_start is None else len(self.particle_start)
        return f'{count:,} particles, trace {self.n_traces}'

    def field_dofs(self, name):
        if name not in STATE_NAMES:
            raise ValueError(f"{self._label()} has no state field '{name}'")
        return self.element_map


# ---- element and wall geometry ----
def _element_heights(mesh) -> np.ndarray:
    """(n_elements,) smallest height [m] of each straight element: 2 area / longest edge (triangles), 3 volume /
    largest face (tetrahedra)."""
    if hasattr(mesh, 'triangles'):
        corners = mesh.points[mesh.triangles]
        edges = np.roll(corners, -1, axis=1) - corners
        twice_area = np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0])
        return twice_area / np.sqrt(np.einsum('nkc,nkc->nk', edges, edges).max(axis=1))
    corners = mesh.points[mesh.tets]
    twice_face = np.zeros(len(corners))
    for a, b, c in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)):
        area = np.cross(corners[:, b] - corners[:, a], corners[:, c] - corners[:, a])
        twice_face = np.maximum(twice_face, np.sqrt(np.einsum('nc,nc->n', area, area)))
    six_volume = np.abs(np.einsum('nc,nc->n', area, corners[:, 3] - corners[:, 0]))   # area: of the face 0, 1, 2
    return six_volume / twice_face


def _curved_edge_normals(mesh, edges, points) -> np.ndarray:
    """(k, 2) normals (either sign, not normalised) of the P2 edges at points (k, 2) on them: x(t) = first + t linear +
    t^2 quadratic, t by Gauss-Newton from the chord's foot."""
    first, second = mesh.points[mesh.edges[edges, 0]], mesh.points[mesh.edges[edges, 1]]
    middle = mesh.midside_points[edges]
    linear, quadratic = 4.0 * middle - 3.0 * first - second, 2.0 * (first + second) - 4.0 * middle
    chord = second - first
    t = np.einsum('kc,kc->k', points - first, chord) / np.einsum('kc,kc->k', chord, chord)
    for _ in range(_FOOT_ITERATIONS):
        t = np.clip(t, 0.0, 1.0)[:, None]
        tangent = linear + 2.0 * t * quadratic
        rest = points - first - t * (linear + t * quadratic)
        t = t[:, 0] + np.einsum('kc,kc->k', rest, tangent) / np.einsum('kc,kc->k', tangent, tangent)
    tangent = linear + 2.0 * np.clip(t, 0.0, 1.0)[:, None] * quadratic
    return np.column_stack([tangent[:, 1], -tangent[:, 0]])


def _curved_face_normals(mesh, element, local, points):
    """(k, 3) normals (either sign, not normalised) of the P2 faces `local` (fem.elements3d.LOCAL_FACES) of tetrahedra
    `element` at points (k, 3) on them: x(w) = sum w_i (2 w_i - 1) P_i + 4 sum w_i w_j M_ij, the barycentric w by
    Gauss-Newton from the straight face's foot; None without mid-edge nodes (straight faces)."""
    if mesh.edge_midpoints is None:
        return None
    nodes, middles = _face_nodes(mesh, element, local)   # (k, 3, 3) corners, mid-edge nodes (0, 1), (0, 2), (1, 2)

    def foot(first, second, rest):
        """Least-squares (a, b) of rest = a first + b second."""
        ff, fs, ss = (np.einsum('kc,kc->k', a, b) for a, b in ((first, first), (first, second), (second, second)))
        fr, sr = np.einsum('kc,kc->k', first, rest), np.einsum('kc,kc->k', second, rest)
        determinant = ff * ss - fs * fs
        return np.column_stack([(ss * fr - fs * sr) / determinant, (ff * sr - fs * fr) / determinant])

    def tangents(w):
        """dx/dw_1 and dx/dw_2 at w_0 = 1 - w_1 - w_2."""
        partial = (4.0 * w - 1.0)[:, :, None] * nodes
        for index, (a, b) in enumerate(_FACE_PAIRS):
            partial[:, a] += 4.0 * w[:, b, None] * middles[:, index]
            partial[:, b] += 4.0 * w[:, a, None] * middles[:, index]
        return partial[:, 1] - partial[:, 0], partial[:, 2] - partial[:, 0]

    def barycentric(pair):
        w = np.maximum(np.column_stack([1.0 - pair.sum(axis=1), pair]), 0.0)
        return w / w.sum(axis=1, keepdims=True)

    w = barycentric(foot(nodes[:, 1] - nodes[:, 0], nodes[:, 2] - nodes[:, 0], points - nodes[:, 0]))
    for _ in range(_FOOT_ITERATIONS):
        first, second = tangents(w)
        w = barycentric(w[:, 1:] + foot(first, second, points - _face_map(w, nodes, middles)))
    return np.cross(*tangents(w))


_FACE_PAIRS = ((0, 1), (0, 2), (1, 2))   # corner pairs of a face's mid-edge nodes


def _face_nodes(mesh, element, local) -> tuple:
    """(corners (k, 3, 3), mid-edge nodes (k, 3, 3) per _FACE_PAIRS or None) of the faces `local` of tetrahedra."""
    from ...fem.elements3d import LOCAL_EDGES, LOCAL_FACES
    local_nodes = np.asarray(LOCAL_FACES, dtype=np.int64)[local]
    corners = mesh.points[np.take_along_axis(np.asarray(mesh.tets[element], dtype=np.int64), local_nodes, axis=1)]
    if mesh.edge_midpoints is None:
        return corners, None
    slots = np.full((4, 4), -1, dtype=np.int64)   # local node pair -> local edge
    for index, (a, b) in enumerate(LOCAL_EDGES):
        slots[a, b] = slots[b, a] = index
    edges = np.column_stack([mesh.element_edges[element, slots[local_nodes[:, a], local_nodes[:, b]]]
                             for a, b in _FACE_PAIRS]).astype(np.int64)
    return corners, mesh.edge_midpoints[edges]


def _face_map(w, corners, middles) -> np.ndarray:
    """(k, 3) points of the P2 faces at barycentric w (k, 3): sum w_i (2 w_i - 1) P_i + 4 w_i w_j M_ij."""
    point = np.einsum('nk,nkc->nc', w * (2.0 * w - 1.0), corners)
    for index, (a, b) in enumerate(_FACE_PAIRS):
        point += (4.0 * w[:, a] * w[:, b])[:, None] * middles[:, index]
    return point


# ---- surface sampling ----
def edge_points(mesh, edges, along) -> tuple:
    """(points (n, 2), unit normals (n, 2), either sign) at the parameters along (n,) in [0, 1] of mesh edges, on the P2
    edge (the midside node: on the exact curve for curved edges)."""
    t = along[:, None]
    first, second = mesh.points[mesh.edges[edges, 0]], mesh.points[mesh.edges[edges, 1]]
    middle = mesh.midside_points[edges]
    point = first * (1.0 - t) * (1.0 - 2.0 * t) + second * t * (2.0 * t - 1.0) + middle * 4.0 * t * (1.0 - t)
    tangent = first * (4.0 * t - 3.0) + second * (4.0 * t - 1.0) + middle * (4.0 - 8.0 * t)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    return point, normal / np.linalg.norm(normal, axis=1, keepdims=True)


def face_points(mesh, faces, element, weights) -> tuple:
    """(points (n, 3), unit normals (n, 3) of the straight face, either sign) at barycentric weights (n, 3) of mesh
    faces of the elements holding them, on the P2 face map when the mesh has mid-edge nodes."""
    local = np.argmax(np.asarray(mesh.element_faces[element], dtype=np.int64) == faces[:, None], axis=1)
    corners, middles = _face_nodes(mesh, element, local)
    point = (np.einsum('nk,nkc->nc', weights, corners) if middles is None
             else _face_map(weights, corners, middles))
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return point, normal / np.linalg.norm(normal, axis=1, keepdims=True)
