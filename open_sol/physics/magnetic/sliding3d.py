"""Rotating sliding interface of magnetic_fields_transient_3d (Nedelec degree 1 on tetrahedra): a rotor (the window
elements of a domain selection) turned rigidly about an axis at a prescribed speed, joined to the stator across the
mesh faces between them (the sliding surface). Both sides of the surface are meshed with N equal angular segments, so
its face pattern repeats under a turn by the pitch 2 pi / N. Every surface edge gets one rotor-side copy (a one-time
dof split, fem.interface_layers.InterfaceSplit); at rotor position theta = m 2 pi / N (step-locked: theta / pitch is an
integer at every step end, else refused; core.model_check overridden: m = the nearest one, SlidingInterface3D.locked)
each copy is tied with its orientation sign to the stator edge it lies on, x_copy = s x_edge
(fem.periodic_constraints.PeriodicConstraints.attached on the base periodic classes): a per-position permutation P_m
and the step operator P_m^T K P_m on the fixed assembled pattern (the rotor stiffness is assembled once). A periodic /
antiperiodic sector about the axis wraps the copies turned beyond the cut onto its start with the condition's sign, and
each whole sector the rotor has turned multiplies by that sign: the position pattern repeats after N (full model), N_s
(periodic sector of N_s segments) or 2 N_s (antiperiodic) segments.

Frames: the rotor is the drawn mesh in its own frame (Lagrangian). Its eddy currents are J = -sigma dA'/dt of its own
dofs (no v x B term), its magnets and windings move with it, its element fields, probes and Lorentz density are shown
at the drawn position in rotor axes (scalar totals of rotor bodies are turned to the lab). E' = E + v x B = -dA'/dt +
grad(v . A): the gradient is a gauge change between the frames, invisible where sigma = 0, so every element touching
the sliding surface must be air (sigma 0, mu_r 1, linear, no remanence / winding / conductor). The field's work on the
rotor per step is the tie reaction W = -(A_n+1 - A_n) . R over the surface dofs (P^T R = 0): it closes the energy
balance as mechanical energy. Torque: the Maxwell stress of the elements on both sides of the surface faces, averaged
(about the axis it is frame-invariant). Coils: a stator coil's drive field T that reaches the rotor (a coil hole
around it) is moved off it by a discrete gradient (drive_off_side: T - G psi, the same current and load), likewise a
rotor coil's off the stator.

External circuit (prescribed speed): field and circuit take the same whole time_steps, so every coupled solve stands on
a mesh position and the port relations (columns P^T load, the operator P^T K P, cached per position) belong to it; the
flux linkages load . A are in each coil's own dofs and carry over a position change. A source corner or a switch
crossing inside a time_step cannot be landed on: between_positions refuses it (core.model_check overridden: it takes
effect at the step end, CIRCUIT_SNAP_CONSEQUENCE). Not chosen: sub-steps with the
rotor held at the nearest position: the whole flux change of a turn would fall into one sub-step, a voltage pulse of
~ d(flux linkage) / dt_sub at the coil ports, unbounded as dt_sub -> 0, which fires diodes and switches.

Motion 'dynamic' (moving_band.RigidRotor: J d omega/dt = T_em - T_load(t, omega, theta) - b omega, backward Euler, the
planar band's conventions, whole machine): the mechanical angle theta and speed omega are integrated continuously, the
field's rotor stands on the mesh position m (an integer number of pitches) nearest theta, so the field sees the angle
quantised to 2 pi / N (|theta - m pitch| <= pitch / 2; the torque is that of the field at m, piecewise constant in the
angle) and the remainder is carried in theta. The solver searches m per step (MagneticTransientFEMPhysics3D.
_turning_step: one field solve per trial position, bracketing the root of r(m) = theta(T_em(m)) / pitch - m); where no
position is consistent (|r| > 1/2 on both neighbours of the root: a stiff torque) the torque is interpolated linearly
between them. Not chosen: an adapted dt = pitch / omega (each step exactly one segment) cannot land on the runner's
step ends (fields belong to t + dt) and is unbounded at standstill. Host numpy, scipy inside functions."""
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.constants import MU0
from ...fem.assembly3d import rule_values_3d
from ...fem.dofs3d import _face_edges
from ...fem.interface_layers import InterfaceSplit
from ...fem.periodic_constraints import SymmetryMap
from .moving_band import RigidRotor

STEP_LOCK_TOLERANCE = 1e-6     # |theta / pitch - integer| below which a step end is a mesh position
CURL_FREE_TOLERANCE = 1e-6     # relative residual of G psi = T on a side's edges (drive_off_side)
AIR_TOLERANCE = 1e-6           # |mu_r - 1| of the air elements at the sliding surface
WRAP_FRACTION = 1e-6           # x pitch: an image node this far beyond a sector cut wraps to its start
MOTIONS = ('prescribed', 'dynamic')
OFF_LOCK_CONSEQUENCE = (   # of an overridden step lock (SlidingInterface3D.locked)
    "the field's rotor stands at the mesh position nearest its angle, up to half a segment off, and moves in uneven "
    'jumps: the torque, induced voltages and mechanical power ripple from step to step (currents fed by a voltage or a '
    'circuit with them), only their averages over many segments are meaningful')
CIRCUIT_SNAP_CONSEQUENCE = (   # of an overridden circuit corner / switch crossing between positions (between_positions)
    'the circuit takes every source corner and switching at the end of the time step that holds it, up to one '
    'time_step off: pulse widths, duty cycles and their harmonics are rounded to whole steps, and a pulse shorter than '
    'a step may be lost')


@dataclass(eq=False)
class SlidingInterface3D:
    """A rotor: host bool window mask, axis index (0 / 1 / 2), centre (3,) a point on the axis [m], segments N (equal
    angular segments per full turn of the sliding surface), speed [rpm] (right-handed about +axis; dynamic: the initial
    speed), initial_angle [deg] (a multiple of the pitch), cache_factors (a linear model keeps one factor per distinct
    position), motion 'prescribed' / 'dynamic' (mechanics: the moving_band.RigidRotor of the equation of motion, whole
    machine; max_iterations: trial positions per step). bind() fixes the surface, the dof split and the position
    pattern, bind_torque() the stress elements. State of the latest accepted step: whole (the field's mesh position,
    pitches from the drawn one), theta [rad] (mechanical angle; step-locked: whole x pitch), omega [rad/s]; torque
    [N m], power [W] (the field's work rate on the rotor) and work [J] (cumulative) of the drawn window; the step series
    times / angles [deg] / speeds [rpm] / torques [N m, drawn window]."""
    name: str
    mask: np.ndarray
    axis_index: int
    centre: np.ndarray
    segments: int
    speed: float
    initial_angle: float = 0.0
    cache_factors: bool = True
    motion: str = 'prescribed'
    mechanics: RigidRotor = None    # the equation of motion (dynamic), None for a prescribed speed
    max_iterations: int = 20
    period: int = 0                 # positions before the tie pattern repeats (bind)
    copies: np.ndarray = None       # int64 rotor-side copy dofs, copy j of surface edge edges[j]
    edges: np.ndarray = None        # int64 sorted surface edges (stator-side dofs)
    touching: np.ndarray = None     # bool per element: has a surface node (must be air)
    rotor: np.ndarray = None        # bool per element: the solved rotor elements
    torque: float = 0.0
    power: float = 0.0
    work: float = 0.0
    whole: int = 0
    theta: float = 0.0
    omega: float = 0.0
    _pairs: dict = field(default_factory=dict)   # slot -> (destination, source, sign)

    def __post_init__(self):
        if self.motion not in MOTIONS:
            raise ValueError(f"sliding interface '{self.name}': motion must be one of {MOTIONS}, got {self.motion!r}")
        if self.dynamic and (self.mechanics is None or int(self.max_iterations) < 1):
            raise ValueError(f"sliding interface '{self.name}': dynamic motion needs its RigidRotor and "
                             'max_iterations >= 1')
        self.times, self.angles, self.speeds, self.torques = [], [], [], []
        self.reset()

    @property
    def dynamic(self) -> bool:
        return self.motion == 'dynamic'

    @property
    def pitch(self) -> float:
        """Angle of one segment [rad]."""
        return 2.0 * math.pi / self.segments

    def position(self, time) -> float:
        """Prescribed rotor angle / pitch at `time` [s]."""
        return (self.initial_angle / 360.0 + self.speed * float(time) / 60.0) * self.segments

    def angle(self, time) -> float:
        """Prescribed rotor angle [deg] at `time` (unwrapped)."""
        return self.initial_angle + 6.0 * self.speed * float(time)

    @property
    def speed_rpm(self) -> float:
        """Speed [rpm] of the latest step (prescribed: the speed)."""
        return self.omega * 60.0 / (2.0 * math.pi)

    @property
    def field_angle(self) -> float:
        """Angle [rad] the field's rotor stands at (the mesh position: whole x pitch; = theta when step-locked)."""
        return self.whole * self.pitch

    def nearest(self, time) -> int:
        """The mesh position (whole segments) nearest the prescribed angle at `time` (half-way: the next one)."""
        return math.floor(self.position(time) + 0.5 + STEP_LOCK_TOLERANCE)

    def lock_key(self, label) -> str:
        """Key of the step-lock refusal: reported once per build and run."""
        return f"{label}: sliding interface '{self.name}': step lock"

    def locked(self, time, label, check) -> int:
        """The whole segments turned at `time` (prescribed speed): a rotor between mesh positions is refused through
        the ModelCheck `check`, overridden it stands at the nearest one."""
        position, whole = self.position(time), self.nearest(time)
        if abs(position - whole) > STEP_LOCK_TOLERANCE:
            check.refuse(f"{label}: sliding interface '{self.name}' is not step-locked at t = {time:.9g} s: the "
                         f'rotor stands {position:.9g} segments of 360 / {self.segments} deg from its zero (an '
                         'integer is needed). Choose speed x time_step a multiple of 60 / segments rpm s and the '
                         'initial angle a multiple of the pitch; every step (study duration, output times) must '
                         'be whole time steps', OFF_LOCK_CONSEQUENCE, key=self.lock_key(label))
        return whole

    @property
    def turning(self) -> bool:
        """Whether the mesh position changes over time (a prescribed rotor at 0 rpm stands on one at every time)."""
        return self.dynamic or self.speed != 0.0

    def between_positions(self, what, time, label, check) -> None:
        """Refuse through the ModelCheck `check` an event of the external circuit (`what`) at `time` inside a
        time_step of the turning rotor; overridden, the caller moves it to the step end."""
        check.refuse(f"{label}: sliding interface '{self.name}': {what} at t = {time:.9g} s, inside a time step, but "
                     'beside a turning rotor the circuit can step only from one mesh position of the rotor to the '
                     'next (whole time_steps). Put the PULSE / PWM / PWL corners and the SIN delay on multiples of '
                     'time_step (a period of whole steps), or refine time_step and segments together; a '
                     'voltage-controlled switch cannot be placed ahead: use a time-controlled switch or a diode',
                     CIRCUIT_SNAP_CONSEQUENCE, key=f"{label}: sliding interface '{self.name}': circuit events")

    def slot_of(self, whole) -> int:
        """The tie pattern's position index of mesh position `whole` (whole segments modulo period)."""
        return int(whole) % self.period

    def rotation(self) -> np.ndarray:
        """(3, 3) rotor-to-lab rotation at the committed mesh position."""
        steps = self.whole % self.segments
        if steps == 0:
            return np.eye(3)
        return SymmetryMap('rotation', angle=steps * self.pitch, centre=tuple(self.centre),
                           axis=self.axis_index).matrix()

    def to_lab(self, force, moment) -> tuple:
        """(force, moment about the origin) of a rotor-frame total (force (3,), moment (3,) about the origin of the
        drawn rotor) in the lab at the committed position: F = R F_r, M = c x F + R (M_r - c x F_r)."""
        rotation = self.rotation()
        lab_force = rotation @ np.asarray(force, dtype=np.float64)
        return lab_force, np.cross(self.centre, lab_force) + rotation @ (moment - np.cross(self.centre, force))

    # --- binding ------------------------------------------------------------------
    def bind(self, mesh, solved, n_edges, sector, tolerance, label) -> InterfaceSplit:
        """Surface, checks and the rotor-side copies of its edges (the InterfaceSplit for split_dof_map_3d; copies
        numbered n_edges + j): the faces between solved rotor and stator elements, refusing a rotor beside unsolved
        elements, rotor and stator touching off the surface, a surface node on the axis; sector: (angle [rad], sign)
        of a periodic sector about the axis (sector_of) or None. Checks the structure (the copies' images under one
        pitch land on surface edges within tolerance [m]). label: the physics label."""
        own = f"{label}: sliding interface '{self.name}'"
        rotor = np.asarray(self.mask, dtype=bool) & solved
        if not rotor.any():
            raise ValueError(f'{own} selects no solved window element (the rotor)')
        stator = solved & ~rotor
        pairs = mesh.face_elements.astype(np.int64)
        present = pairs >= 0
        safe = np.maximum(pairs, 0)
        on_rotor, on_stator = rotor[safe] & present, stator[safe] & present
        faces = np.flatnonzero((on_rotor[:, 0] & on_stator[:, 1]) | (on_rotor[:, 1] & on_stator[:, 0]))
        if faces.size == 0:
            raise ValueError(f'{own}: the rotor shares no mesh face with a stator element (select the rotor with its '
                             'air-gap layer, inside a stator that surrounds it)')
        unsolved = present & ~solved[safe]
        if ((on_rotor[:, 0] & unsolved[:, 1]) | (on_rotor[:, 1] & unsolved[:, 0])).any():
            raise ValueError(f'{own}: the rotor touches elements outside the solve (an impedance conductor, beyond an '
                             'infinite-element layer)')
        rotor_ids = np.flatnonzero(rotor)
        nodes = np.unique(mesh.faces[faces]).astype(np.int64)
        node_mask = np.zeros(mesh.n_points, dtype=bool)
        node_mask[nodes] = True
        rotor_nodes = np.zeros(mesh.n_points, dtype=bool)
        rotor_nodes[mesh.tets[rotor_ids]] = True
        stator_nodes = np.zeros(mesh.n_points, dtype=bool)
        stator_nodes[mesh.tets[stator]] = True
        edges = np.unique(_face_edges(mesh, faces))
        shared_edges = np.intersect1d(np.unique(mesh.element_edges[rotor_ids]), np.unique(mesh.element_edges[stator]))
        if (rotor_nodes & stator_nodes & ~node_mask).any() or not np.array_equal(shared_edges, edges):
            raise ValueError(f'{own}: rotor and stator elements share mesh nodes or edges off the faces between them '
                             '(the sliding surface must be one closed cylinder of faces: no rotor element may touch '
                             'the stator elsewhere, e.g. along a shaft reaching the stator)')
        self.rotor = rotor
        self.touching = node_mask[mesh.tets].any(axis=1)
        self.edges = edges
        self.copies = n_edges + np.arange(edges.size, dtype=np.int64)
        self._points = mesh.points
        self._n_points = np.int64(mesh.n_points)
        self._nodes = nodes
        self._edge_nodes = mesh.edges[edges].astype(np.int64)
        self._edge_keys = self._edge_nodes[:, 0] * self._n_points + self._edge_nodes[:, 1]   # ascending
        self._tolerance = float(tolerance)
        from scipy.spatial import cKDTree   # scipy only inside functions
        self._tree = cKDTree(mesh.points[nodes])
        self._bind_sector(mesh.points[nodes], sector, own)
        self._pairs = {}
        self.pairs(1 % self.period, label)   # the structure check (one pitch; with a sector the wrap too)
        # torque geometry: per face the lever from the axis point and the area vector out of the rotor
        corners = mesh.points[mesh.faces[faces]]
        area = 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        middle = corners.mean(axis=1)
        self._rotor_side = np.where(on_rotor[faces, 0], pairs[faces, 0], pairs[faces, 1])
        self._stator_side = np.where(on_rotor[faces, 0], pairs[faces, 1], pairs[faces, 0])
        inward = np.einsum('kc,kc->k', area, middle - mesh.points[mesh.tets[self._rotor_side]].mean(axis=1)) < 0.0
        area[inward] *= -1.0
        self._area, self._lever = area, middle - self.centre
        position = np.minimum(np.searchsorted(edges, mesh.element_edges[rotor_ids]), edges.size - 1)
        rows, slots = np.nonzero(edges[position] == mesh.element_edges[rotor_ids])
        return InterfaceSplit(facets=faces, elements=rotor.copy(), order=1, n_entities=int(n_edges),
                              incidence_elements=rotor_ids[rows].astype(np.int64),
                              incidence_slots=slots.astype(np.int64),
                              incidence_copies=position[rows, slots].astype(np.int64), origin=edges, family='nedelec')

    def _angles(self, points) -> np.ndarray:
        """Angle [rad] in [0, 2 pi) of points (..., 3) about the axis."""
        first, second = (self.axis_index + 1) % 3, (self.axis_index + 2) % 3
        offset = points - self.centre
        return np.mod(np.arctan2(offset[..., second], offset[..., first]), 2.0 * math.pi)

    def _bind_sector(self, points, sector, own) -> None:
        """Sector cells N_s, its sign, start angle and the position period; refuses a sector angle that is no whole
        number of segments or a surface that does not span it."""
        offset = points - self.centre
        offset[:, self.axis_index] = 0.0
        if (np.linalg.norm(offset, axis=1) <= self._tolerance).any():
            raise ValueError(f'{own}: a sliding-surface node lies on the rotation axis (check axis and centre)')
        self._sector = None
        self._sector_cells = self.segments
        self._sign = 1.0
        self._end_cut = np.zeros(self.edges.size, dtype=bool)
        if sector is None:
            self.period = self.segments
            return
        angle, sign = sector
        cells = self.segments * angle / (2.0 * math.pi)
        if abs(cells - round(cells)) > 1e-9 * self.segments or round(cells) < 1:
            raise ValueError(f'{own}: the sector of {math.degrees(angle):.9g} deg is not a whole number of the '
                             f'{self.segments} segments (360 / {self.segments} deg each)')
        angles = np.sort(self._angles(points))
        gaps = np.diff(np.r_[angles, angles[0] + 2.0 * math.pi])
        largest = int(np.argmax(gaps))
        self._start = float(angles[(largest + 1) % angles.size])
        if abs(gaps[largest] - (2.0 * math.pi - angle)) > WRAP_FRACTION * self.pitch + self._tolerance / float(
                np.linalg.norm(offset, axis=1).min()):
            raise ValueError(f'{own}: the sliding surface spans {math.degrees(2.0 * math.pi - gaps[largest]):.6g} '
                             f'deg, not the sector of {math.degrees(angle):.6g} deg')
        self._sector, self._sign = float(angle), float(sign)
        self._sector_cells = int(round(cells))
        self.period = self._sector_cells * (2 if sign < 0.0 else 1)
        # surface edges on the sector's end cut: the periodic copies of those on its start cut, so a turned pair of
        # them ties its two rotor copies to one stator edge (the periodic relation of the copies)
        relative = np.mod(self._angles(self._points[self._edge_nodes]) - self._start, 2.0 * math.pi)
        self._end_cut = (np.abs(relative - self._sector) <= WRAP_FRACTION * self.pitch).all(axis=1)

    def _turned(self, points, angle) -> np.ndarray:
        if angle == 0.0:
            return points.copy()
        return SymmetryMap('rotation', angle=angle, centre=tuple(self.centre), axis=self.axis_index).points(
            points.reshape(-1, 3)).reshape(points.shape)

    def pairs(self, slot, label) -> tuple:
        """(copy dofs, stator edge dofs, sign) int64 / int64 / float64 of the ties at position `slot` (0 .. period - 1;
        kept): each copy's edge turned by its whole segments (beyond a sector cut: turned back by the sector angle,
        x the sector sign; x the sign per whole sector turned) onto the surface edge between its node images, x -1
        where that image runs from the higher to the lower node. ValueError when an image misses the surface."""
        kept = self._pairs.get(slot)
        if kept is not None:
            return kept
        steps, turns = divmod(int(slot), self._sector_cells)[::-1]
        points = self._points[self._edge_nodes]   # (k, 2, 3)
        sign = np.full(self.edges.size, self._sign ** turns)
        images = self._turned(points, steps * self.pitch)
        if self._sector is not None and steps:
            relative = np.mod(self._angles(images) - self._start + WRAP_FRACTION * self.pitch, 2.0 * math.pi)
            wrap = relative.max(axis=1) > self._sector + 2.0 * WRAP_FRACTION * self.pitch
            images[wrap] = self._turned(points[wrap], steps * self.pitch - self._sector)
            sign[wrap] *= self._sign
        distance, nearest = self._tree.query(images.reshape(-1, 3))
        if (distance > self._tolerance).any():
            raise ValueError(f"{label}: sliding interface '{self.name}': the sliding surface is not meshed with "
                             f'{self.segments} equal angular segments: {int((distance > self._tolerance).sum())} '
                             f'surface-edge ends turned by {steps} x 360 / {self.segments} deg land up to '
                             f'{float(distance.max()):.3g} m from the nearest surface node (tolerance '
                             f'{self._tolerance:.3g} m). Mesh both sides of the surface with one face pattern per '
                             "segment (a model mesh with sweep_axis 'z' and polar_segments, the rotor a z cylinder "
                             'at one of its ring radii; scripts: fem.prism_layers.polar_prism_mesh), or check axis, '
                             'centre and segments')
        ends = self._nodes[nearest].reshape(-1, 2)
        wanted = np.minimum(ends[:, 0], ends[:, 1]) * self._n_points + np.maximum(ends[:, 0], ends[:, 1])
        found = np.minimum(np.searchsorted(self._edge_keys, wanted), self.edges.size - 1)
        distinct = found[~self._end_cut]   # an end-cut edge shares its image with its start-cut copy
        if (self._edge_keys[found] != wanted).any() or np.unique(distinct).size != distinct.size:
            raise ValueError(f"{label}: sliding interface '{self.name}': turned by {steps} segments the surface "
                             'edges do not land on surface edges one to one (the faces of a segment are '
                             'triangulated differently from its neighbour)')
        orientation = np.where(ends[:, 0] < ends[:, 1], 1.0, -1.0)
        kept = self._pairs[slot] = (self.copies, self.edges[found], sign * orientation)
        return kept

    # --- results ---------------------------------------------------------------------
    def bind_torque(self, dofs) -> None:
        """The stress elements (both sides of the surface faces) on the split Nedelec-1 dof map: torque_at reads B
        there."""
        self._dofs = dofs
        self._stress_elements, inverse = np.unique(np.concatenate([self._rotor_side, self._stator_side]),
                                                   return_inverse=True)
        self._rotor_rows, self._stator_rows = np.split(inverse, 2)

    def torque_at(self, values) -> float:
        """Torque [N m] about +axis on the drawn rotor of the dof values (n_dofs,) on the bound map: the vacuum Maxwell
        stress (B (B . S) - |B|^2 S / 2) / mu0 on the surface faces (S out of the rotor), the mean of the rotor-side
        (rotor frame) and stator-side elements' constant B."""
        _, curls, _ = rule_values_3d(self._dofs, values, self._stress_elements, 1)
        flux = curls[:, 0, :]
        traction = np.zeros_like(self._area)
        for rows in (self._rotor_rows, self._stator_rows):
            flux_side = flux[rows]
            traction += (flux_side * np.einsum('kc,kc->k', flux_side, self._area)[:, None]
                         - 0.5 * np.einsum('kc,kc->k', flux_side, flux_side)[:, None] * self._area)
        return float(np.cross(self._lever, traction)[:, self.axis_index].sum()) / (2.0 * MU0)

    def commit(self, time, dt, whole, theta, omega) -> None:
        """Accept the step ending at `time`: the field's mesh position, the mechanical angle [rad] and speed [rad/s]
        (dynamic: the equation of motion's friction / load work)."""
        if self.dynamic:
            self.mechanics.commit(time, dt, theta, omega)
        self.whole, self.theta, self.omega = int(whole), float(theta), float(omega)

    def record(self, time, work, dt, torque) -> None:
        """The step's field work on the rotor [J] and Maxwell torque [N m] (drawn window) and the series row (rows
        at or after `time` dropped first: a run continued from a restored state)."""
        self.work += float(work)
        self.power = float(work) / float(dt)
        self.torque = float(torque)
        while self.times and self.times[-1] >= float(time) - 1e-12 * abs(float(time)):
            for series in (self.times, self.angles, self.speeds, self.torques):
                series.pop()
        self.times.append(float(time))
        self.angles.append(math.degrees(self.theta))
        self.speeds.append(self.speed_rpm)
        self.torques.append(self.torque)

    def reset(self) -> None:
        """Back to rest at t = 0: the initial position, angle and speed, zero torque / work, no series."""
        self.torque = self.power = self.work = 0.0
        self.whole = self.nearest(0.0)
        self.theta = math.radians(self.initial_angle)
        self.omega = self.speed * 2.0 * math.pi / 60.0
        if self.mechanics is not None:
            self.mechanics.clear()
        for series in (self.times, self.angles, self.speeds, self.torques):
            series.clear()

    def state(self) -> tuple:
        return (self.torque, self.power, self.work, self.whole, self.theta, self.omega,
                None if self.mechanics is None else self.mechanics.state())

    def restore(self, state) -> None:
        self.torque, self.power, self.work, whole, self.theta, self.omega = (float(value) for value in state[:6])
        self.whole = int(round(whole))
        if self.mechanics is not None:
            self.mechanics.restore(state[6])


def sector_of(conditions, axis_index, centre, tolerance, label) -> tuple | None:
    """(angle [rad], sign) of the rotational periodic / sector condition among (PeriodicCondition, ...) entries
    (NedelecMagnetics3D._periodic_conditions), None without one; ValueError for a rotation about another axis or
    centre, or a translation not along the axis (the rotor would not repeat across the cut)."""
    sector = None
    direction = np.eye(3)[axis_index]
    for condition, *_ in conditions:
        symmetry = condition.symmetry
        if symmetry.kind == 'translation':
            shift = np.asarray(symmetry.shift, dtype=np.float64)
            if np.linalg.norm(np.cross(shift, direction)) > tolerance:
                raise ValueError(f'{label}: periodic condition {condition.name!r} translates across the rotation '
                                 'axis of the sliding interface (only a translation along the axis repeats a turning '
                                 'rotor)')
            continue
        offset = np.asarray(symmetry.centre, dtype=np.float64) - centre
        offset[axis_index] = 0.0
        if symmetry.axis != axis_index or np.linalg.norm(offset) > tolerance:
            raise ValueError(f'{label}: periodic condition {condition.name!r} turns about another axis than the '
                             'sliding interface (a sector must be about the rotor axis through its centre)')
        sector = (abs(float(symmetry.angle)), float(condition.sign))
    return sector


def drive_off_side(mesh, values, side, natural, label) -> np.ndarray:
    """Coil drive field T (Nedelec-1 values per mesh edge) moved off the `side` elements (bool per element): T' = T -
    G psi_ext with T' = 0 on every edge of the side, psi integrated along a breadth-first tree of the side's edges in
    each connected piece where T is not 0 (G psi = T there: T must be curl-free on the side to CURL_FREE_TOLERANCE of
    the largest |T|, ValueError otherwise),
    shifted to 0 on the piece's `natural` nodes (bool per node: on outer faces where the tangential A is free; psi must
    be one value there, ValueError otherwise), psi_ext = psi on those pieces and 0 elsewhere. curl T' = curl T exactly
    (the same current) and int T' . curl W = int T . curl W + the boundary term int psi_ext n . curl W, which vanishes
    for every free W (psi_ext = 0 on the natural faces, W has no trace on the held ones): the same coil load and flux
    linkage. Returns `values` itself when T is 0 on the side."""
    from scipy.sparse import coo_matrix   # scipy only inside functions
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    values = np.asarray(values, dtype=np.float64)
    side_edges = np.unique(mesh.element_edges[side]).astype(np.int64)
    side_values = values[side_edges]
    if not side_values.any():
        return values
    ends = mesh.edges[side_edges].astype(np.int64)   # (low, high): psi_high - psi_low = T
    n_points = mesh.n_points
    graph = coo_matrix((np.ones(side_edges.size), (ends[:, 0], ends[:, 1])), shape=(n_points, n_points)).tocsr()
    _, labels = connected_components(graph, directed=False)
    keys = ends[:, 0] * np.int64(n_points) + ends[:, 1]   # ascending (mesh edges are sorted rows)
    psi = np.zeros(n_points)
    scale = float(np.abs(values).max())   # the coil's T: a side holding only round-off of it passes
    for piece in np.unique(labels[ends[side_values != 0.0, 0]]):
        root = int(ends[np.argmax(labels[ends[:, 0]] == piece), 0])
        order, parent = breadth_first_order(graph, root, directed=False, return_predecessors=True)
        children = order[1:]
        low, high = np.minimum(parent[children], children), np.maximum(parent[children], children)
        increment = side_values[np.searchsorted(keys, low * np.int64(n_points) + high)]
        increment = np.where(children == high, increment, -increment)
        total = np.zeros(n_points)
        total[children] = increment
        up = np.arange(n_points)
        up[children] = parent[children]
        while not np.all(up[order] == root):   # pointer jumping: log2(depth) vector passes
            above = up[order]
            total[order] = total[order] + total[above]
            up[order] = up[above]
        members = labels[ends[:, 0]] == piece
        residual = total[ends[members, 1]] - total[ends[members, 0]] - side_values[members]
        if np.abs(residual).max() > CURL_FREE_TOLERANCE * scale:
            raise ValueError(f'{label}: its drive field T is not curl-free where it reaches the other side of the '
                             'sliding interface (its winding, or a current loop through it, lies there): keep each '
                             'coil and its hole on one side')
        on_natural = order[natural[order]]
        if on_natural.size:
            spread = float(np.ptp(total[on_natural]))
            if spread > CURL_FREE_TOLERANCE * max(float(np.abs(total[order]).max()), scale):
                raise ValueError(f'{label}: its drive field T reaches the other side of the sliding interface where '
                                 'it meets outer faces with a free tangential A (perfect magnetic conductor, symmetry, '
                                 'periodic or bare faces) at different potentials, so it cannot be moved off that side '
                                 'without changing the coil load: set magnetic_insulation there or keep the coil hole '
                                 'off the other side')
            total[order] -= float(total[on_natural].mean())
        psi[order] = total[order]
    edges = mesh.edges.astype(np.int64)
    moved = values - (psi[edges[:, 1]] - psi[edges[:, 0]])
    moved[side_edges] = 0.0
    return moved
