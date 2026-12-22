"""Rotating sliding interface of magnetic_fields_transient_3d (Nedelec degree 1 / 2 on tetrahedra): a rotor (the window
elements of a domain selection) turned rigidly about an axis at a prescribed speed, joined to the stator across the
mesh faces between them (the sliding surface). Both sides of the surface are meshed with N equal angular segments, so
its face pattern repeats under a turn by the pitch 2 pi / N. Every surface edge (degree 2: its two dofs, and the two of
every surface face) gets one rotor-side copy (a one-time dof split, fem.interface_layers.InterfaceSplit); at rotor
position theta = m 2 pi / N (step-locked: theta / pitch is an integer at every step end, else refused;
core.model_check overridden: m = the nearest one, SlidingInterface3D.locked)
each copy is tied with its orientation sign to the stator edge it lies on, x_copy = s x_edge
(fem.periodic_constraints.PeriodicConstraints.attached on the base periodic classes): a per-position permutation P_m
and the step operator P_m^T K P_m on the fixed assembled pattern (the rotor stiffness is assembled once). Degree 2: an
edge image running from the higher to the lower node swaps the edge's two dofs (L_lo W, L_hi W), x -1; a face's two
dofs are the image face's through the 2 x 2 matrix of its node order (fem.periodic_constraints.nedelec_face_ties:
entries 0 / +-1, the identity where the turn keeps the node order), so P_m has rows with two entries. A periodic /
antiperiodic sector about the axis wraps the copies turned beyond the cut onto its start with the condition's sign, and
each whole sector the rotor has turned multiplies by that sign: the position pattern repeats after N (full model), N_s
(periodic sector of N_s segments) or 2 N_s (antiperiodic) segments. The sector's own ties (start cut to end cut, stator
and rotor side) are the base classes, the same at every position: a copy on a cut joins its stator edge's class; the
faces of the cuts (degree 2: 2 x 2 ties too) are never surface faces, so no tie chains through a row with two entries.

Coupling 'interpolated' (degree 1 / 2): any triangulation of a cylinder r = const about the axis, no repeating pattern.
`segments` is then just the number of rotor positions per turn (free of the mesh; the step lock, the dynamic rotor's
search, the caches and the circuit keep to them as above). The copies' rows are x_copy = C(theta) x_surface, the line
integrals of the stator's tangential trace along the turned rotor edges on the unrolled cylinder (degree 2: the dofs
of that trace on the turned edges and faces, from exact edge and face moments; fem.cylinder_trace: gradients map to
gradients and every face's flux is kept; its header has the derivation and the accuracy), composed with the sector
classes (interpolated_reduction; degree 2: the cut faces' rows with two entries beside them, the surface dofs on a cut
are edges, +-1 classes). Where nodes meet nodes C is the matching tie. The tie reaction R (P^T R = 0) and its work are
those of the matching ties, whatever P. Torque: the derivative of the discrete energy with the angle, T = -(dC/dtheta
x_surface) . R_copy (tie_torque), the rate of the work the energy balance books; the surface stress is not used:
tangential H is noisy in the two element layers at a non-matching surface.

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

External circuit: field and circuit take the same whole time_steps, so every coupled solve stands on a mesh position and
the port relations (columns P^T load, the operator P^T K P, cached per position) belong to it; the flux linkages load .
A are in each coil's own dofs and carry over a position change. A source corner or a switch crossing inside a time_step
cannot be landed on: between_positions refuses it (core.model_check overridden: it takes effect at the step end,
CIRCUIT_SNAP_CONSEQUENCE). Not chosen: sub-steps with the rotor held at the nearest position: the whole flux change of a
turn would fall into one sub-step, a voltage pulse of ~ d(flux linkage) / dt_sub at the coil ports, unbounded as dt_sub
-> 0, which fires diodes and switches. A dynamic rotor is not step-locked, but its field too moves by whole pitches
only: the sub-step holding such a move has the same pulse, so it takes whole time_steps as well (the pulse then stays at
(one pitch) x d(flux linkage) / d(angle) / time_step). Its trial positions of a step each close the circuit anew from
the committed circuit state (one stage, discarded with the trial); the torque in r(m) below is that of the coupled solve
at the step end, so the back-EMF of the move acts on the current and the torque within the step. Switch crossings are
judged on the accepted position only.

Motion 'dynamic' (moving_band.RigidRotor: J d omega/dt = T_em - T_load(t, omega, theta) - b omega, backward Euler, the
planar band's conventions, whole machine): the mechanical angle theta and speed omega are integrated continuously, the
field's rotor stands on the mesh position m (an integer number of pitches) nearest theta, so the field sees the angle
quantised to 2 pi / N (|theta - m pitch| <= pitch / 2; the torque is that of the field at m, piecewise constant in the
angle) and the remainder is carried in theta. The solver searches m per step (MagneticTransientFEMPhysics3D.
_turning_step: one field solve per trial position, bracketing the root of r(m) = theta(T_em(m)) / pitch - m); where no
position is consistent (|r| > 1/2 on both neighbours of the root: a stiff torque) the torque is interpolated linearly
between them. Not chosen: an adapted dt = pitch / omega (each step exactly one segment) cannot land on the runner's
step ends (fields belong to t + dt) and is unbounded at standstill.

End stops and a return spring of a dynamic rotor (RigidRotor.travel, band_travel): the motion of the step under the
torque of a trial position is flown between its impacts instead of by backward Euler, so an impact is located inside
the step and the field is solved at the step end only; r(m) above keeps its form with that theta(T_em(m)), confined to
the stops. Only the positions within half a pitch of a place between the stops can satisfy it (reachable): the search
stays there. theta and the reaction on a stop are exact, the field stands on the position nearest it: a stop off the
mesh positions holds with the torque of a rotor up to half a pitch away. Between two neighbours theta is not linear in
the torque (it stops, rebounds): the share of the interpolated torque is solved for (motion_between; host arithmetic,
no field solve).

A mover that slides along a line is the subclass linear_sliding3d.LinearSlidingInterface3D: the same ties, positions,
torque (then a force) and motion on a travel coordinate [m]; what depends on the kind of motion are the methods it
overrides and the class attributes at the top of SlidingInterface3D. Host numpy, scipy inside functions."""
import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from ...core.constants import MU0
from ...fem.assembly3d import point_values_3d, rule_values_3d
from ...fem.dofs3d import _face_edges
from ...fem.elements3d import LOCAL_FACES, REFERENCE_VERTICES_3D
from ...fem.interface_layers import InterfaceSplit
from ...fem.periodic_constraints import SymmetryMap, nedelec_face_ties
from ...fem.quadrature3d import triangle_face_rule
from .band_travel import bracketed_root, positions_between
from .moving_band import RigidRotor

STEP_LOCK_TOLERANCE = 1e-6     # |theta / pitch - integer| below which a step end is a mesh position
CURL_FREE_TOLERANCE = 1e-6     # relative residual of G psi = T on a side's edges (drive_off_side)
AIR_TOLERANCE = 1e-6           # |mu_r - 1| of the air elements at the sliding surface
WRAP_FRACTION = 1e-6           # x pitch: an image node this far beyond a sector cut wraps to its start
SHARE_TOLERANCE = 1e-6         # x pitch: angle misfit of the torque interpolated between two positions (motion_between)
STRESS_DEGREE = 3              # face rule of the degree-2 torque: lever x B B, each factor linear on a face
MOTIONS = ('prescribed', 'dynamic')
COUPLINGS = ('matching', 'interpolated')
RADIUS_TOLERANCE = 1e-4        # x the radius: nodes of an interpolated surface this near one cylinder
OFF_LOCK_CONSEQUENCE = (   # of an overridden step lock (SlidingInterface3D.locked)
    "the field's moving part stands at the mesh position nearest its place, up to half a segment off, and moves in "
    'uneven jumps: the torque or force, induced voltages and mechanical power ripple from step to step (currents fed '
    'by a voltage or a circuit with them), only their averages over many segments are meaningful')
_CUT_TOLERANCE = 1e-7          # x the period: nodes this near a periodic cut lie on it (drive_off_side)
_NATURAL_TEXT = (
    'its drive field T reaches the other side of the sliding interface where it meets outer faces with a free '
    'tangential A (perfect magnetic conductor, symmetry, periodic or bare faces) at different potentials, so it cannot '
    'be moved off that side without changing the coil load: set magnetic_insulation there or keep the coil hole off '
    'the other side')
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
    machine; max_iterations: trial positions per step), coupling 'matching' (the surface mesh repeats every pitch) /
    'interpolated' (any mesh of a cylinder; segments: rotor positions per turn). bind() fixes the surface, the dof split
    and the position pattern, bind_torque() the stress elements. State of the latest accepted step: whole (the field's
    mesh position, pitches from the drawn one), theta [rad] (mechanical angle; step-locked: whole x pitch), omega
    [rad/s]; torque [N m], power [W] (the field's work rate on the rotor) and work [J] (cumulative) of the drawn window;
    the step series times / angles [deg] / speeds [rpm] / torques [N m, drawn window] / contacts [N m, whole machine:
    the reaction of the end stop, 0 without]."""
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
    coupling: str = 'matching'
    period: int = 0                 # positions before the tie pattern repeats (bind)
    copies: np.ndarray = None       # int64 rotor-side copy dofs, copy j of dof origins[j]
    origins: np.ndarray = None      # int64 stator-side surface dofs (degree 1: the edges; 2: two per edge, per face)
    edges: np.ndarray = None        # int64 sorted surface edges
    faces: np.ndarray = None        # int64 sorted surface faces
    touching: np.ndarray = None     # bool per element: has a surface node (must be air)
    rotor: np.ndarray = None        # bool per element: the solved rotor elements
    torque: float = 0.0
    power: float = 0.0
    work: float = 0.0
    whole: int = 0
    theta: float = 0.0
    omega: float = 0.0
    _pairs: dict = field(default_factory=dict)   # slot -> (destination, source, sign, second terms)
    _trace: object = None                        # fem.cylinder_trace.CylinderTrace (interpolated)
    _derivatives: dict = field(default_factory=dict)   # slot -> dC/dtheta [1/rad] (interpolated)

    # what the kind of motion names (no fields; linear_sliding3d overrides them)
    linear: ClassVar[bool] = False
    body: ClassVar[str] = 'rotor'                     # texts
    moving_body: ClassVar[str] = 'turning rotor'
    place_name: ClassVar[str] = 'angle'               # reported position and load (scalars, result series)
    load_name: ClassVar[str] = 'torque'
    contact_name: ClassVar[str] = 'contact_torque'
    series_units: ClassVar[tuple] = ('deg', 'rpm', 'N m')   # of position, speed, load
    surface_text: ClassVar[str] = ('the sliding surface must be one closed cylinder of faces: no rotor element may '
                                   'touch the stator elsewhere, e.g. along a shaft reaching the stator')
    trace_scale: ClassVar[float] = 1.0                # rad of the unrolled trace per unit of the position

    def __post_init__(self):
        if self.motion not in MOTIONS:
            raise ValueError(f"sliding interface '{self.name}': motion must be one of {MOTIONS}, got {self.motion!r}")
        if self.dynamic and (self.mechanics is None or int(self.max_iterations) < 1):
            raise ValueError(f"sliding interface '{self.name}': dynamic motion needs its RigidRotor and "
                             'max_iterations >= 1')
        if self.coupling not in COUPLINGS:
            raise ValueError(f"sliding interface '{self.name}': coupling must be one of {COUPLINGS}, got "
                             f'{self.coupling!r}')
        self.times, self.angles, self.speeds, self.torques, self.contacts = [], [], [], [], []
        self.reset()

    @property
    def dynamic(self) -> bool:
        return self.motion == 'dynamic'

    @property
    def interpolated(self) -> bool:
        return self.coupling == 'interpolated'

    @property
    def pitch(self) -> float:
        """Angle of one segment [rad] (interpolated: between neighbouring rotor positions)."""
        return 2.0 * math.pi / self.segments

    def position(self, time) -> float:
        """Prescribed rotor angle / pitch at `time` [s]."""
        return (self.initial_angle / 360.0 + self.speed * float(time) / 60.0) * self.segments

    def angle(self, time) -> float:
        """Prescribed rotor angle [deg] at `time` (unwrapped)."""
        return self.initial_angle + 6.0 * self.speed * float(time)

    def prescribed(self, time) -> tuple:
        """(theta [rad], omega [rad/s]) of the prescribed motion at `time`."""
        return math.radians(self.angle(time)), self.speed * 2.0 * math.pi / 60.0

    @property
    def speed_rpm(self) -> float:
        """Speed [rpm] of the latest step (prescribed: the speed)."""
        return self.omega * 60.0 / (2.0 * math.pi)

    def reported(self) -> tuple:
        """(position, speed) of the latest step in series_units."""
        return math.degrees(self.theta), self.speed_rpm

    def scalars(self, factor) -> dict:
        """{quantity: value} of the latest step, whole machine (factor x the drawn window): position, speed, torque /
        force, power; dynamic also the mechanical side of the field's work on the rotor."""
        place, speed = self.reported()
        values = {self.place_name: place, 'speed': speed, self.load_name: factor * self.torque,
                  'power': factor * self.power}
        if self.dynamic:
            mechanics = self.mechanics
            values.update(kinetic_energy=mechanics.kinetic_energy, friction_energy=mechanics.friction_energy,
                          load_energy=mechanics.load_energy, motion_dissipation=mechanics.rest(factor * self.work),
                          **mechanics.travel_scalars())
        return values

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
            check.refuse(f"{label}: sliding interface '{self.name}' is not step-locked at t = {time:.9g} s: "
                         + self._lock_text(position) + '; every step (study duration, output times) must '
                         'be whole time steps', OFF_LOCK_CONSEQUENCE, key=self.lock_key(label))
        return whole

    def _lock_text(self, position) -> str:
        return (f'the rotor stands {position:.9g} segments of 360 / {self.segments} deg from its zero (an '
                'integer is needed). Choose speed x time_step a multiple of 60 / segments rpm s and the '
                'initial angle a multiple of the pitch')

    def step_text(self, per_step) -> str:
        """Refusal of a prescribed motion of per_step (no whole number of) segments per time_step."""
        return (f'turns {per_step:.9g} segments per time step: choose speed x time_step a multiple of '
                f'{60.0 / self.segments:.9g} rpm s (a whole number of 360 / {self.segments} deg segments per step)')

    @property
    def whole_steps_reason(self) -> str:
        """Why an external circuit beside the turning rotor takes whole time_steps only (refusal texts)."""
        if self.dynamic:
            return (f'the {self.body} moves by whole mesh positions, whose flux change in a shorter step is a larger '
                    'voltage pulse at the coils')
        return f'a shorter step would end between the mesh positions of the {self.moving_body}'

    @property
    def turning(self) -> bool:
        """Whether the mesh position changes over time (a prescribed rotor at 0 rpm stands on one at every time)."""
        return self.dynamic or self.speed != 0.0

    def between_positions(self, what, time, label, check) -> None:
        """Refuse through the ModelCheck `check` an event of the external circuit (`what`) at `time` inside a
        time_step of the turning rotor; overridden, the caller moves it to the step end."""
        check.refuse(f"{label}: sliding interface '{self.name}': {what} at t = {time:.9g} s, inside a time step, but "
                     f'beside a {self.moving_body} the circuit takes whole time_steps only: {self.whole_steps_reason}. '
                     'Put the PULSE / PWM / PWL corners, the SIN delay and the output times on multiples of time_step '
                     '(a period of whole steps), or refine time_step'
                     + ('' if self.dynamic else ' and segments together') + '; a voltage-controlled switch cannot be '
                     'placed ahead: use a time-controlled switch or a diode',
                     CIRCUIT_SNAP_CONSEQUENCE, key=f"{label}: sliding interface '{self.name}': circuit events")

    def reachable(self) -> tuple:
        """(first, last) mesh position a dynamic rotor can stand on between its end stops (-inf / inf: no stop)."""
        travel = self.mechanics.travel
        return (-math.inf, math.inf) if travel is None else positions_between(travel.lower, travel.upper, self.pitch)

    def motion_between(self, time, dt, lower, low, high) -> tuple:
        """RigidRotor.motion_after of the step to `time` for the torque interpolated linearly in the angle between the
        neighbouring mesh positions lower and lower + 1, whose (torque [N m, whole machine], residual [pitches] > 0 at
        lower, < 0 above) are low / high: at the share s where the motion ends at lower + s."""
        (torque_low, residual_low), (torque_high, residual_high) = low, high

        def evaluate(share):
            motion = self.mechanics.motion_after(time, dt, torque_low + share * (torque_high - torque_low))
            return motion, motion[0] / self.pitch - (lower + share)
        motion = bracketed_root(evaluate, 1.0, residual_low, residual_high, SHARE_TOLERANCE)
        if motion is None:
            raise RuntimeError(f"{self.mechanics.label}: no {self.body} {self.place_name} between the mesh positions "
                               f'{lower} and {lower + 1} at t = {time:.9g} s satisfies the motion under the '
                               f'{self.load_name} interpolated between them: reduce time_step')
        return motion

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
    @property
    def cut(self):
        """drive_off_side's `cut`: None (the cuts of a sector are natural faces like any other)."""
        return None

    @property
    def cut_faces(self) -> frozenset:
        """Window faces a coil's moved drive field may reach (checked by drive_off_side with `cut`)."""
        return frozenset()

    def sector(self, conditions, tolerance, label):
        """bind's `sector` of the physics' periodic conditions (sector_of)."""
        return sector_of(conditions, self.axis_index, self.centre, tolerance, label)

    def mirror_misfit(self, faces) -> str:
        """'' when the motion is its own image in the model mirror planes `faces`, else the refusal."""
        axis = 'xyz'[self.axis_index]
        tilted = sorted(face for face in faces if face[0] != axis)
        if not tilted:
            return ''
        return (f"the mirror plane(s) {', '.join(tilted)} contain the rotation axis '{axis}': the turning rotor is no "
                'mirror image of itself there (only planes normal to the axis are compatible)')

    def bind(self, mesh, solved, order, n_dofs, sector, tolerance, label) -> InterfaceSplit:
        """Surface, checks and the rotor-side copies of its dofs (the InterfaceSplit for split_dof_map_3d on the
        unsplit Nedelec map of degree `order` with n_dofs dofs; copies numbered n_dofs + j, degree 2: two per edge, then
        two per face): the faces between solved rotor and stator elements, refusing a rotor beside unsolved
        elements, rotor and stator touching off the surface, a surface node on the axis; sector: (angle [rad], sign)
        of a periodic sector about the axis (sector_of) or None. Checks the structure (the copies' images under one
        pitch land on surface edges within tolerance [m]; interpolated: the surface is one mantle of a cylinder,
        _bind_trace). label: the physics label."""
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
                             f'({self.surface_text})')
        self.rotor = rotor
        self.touching = node_mask[mesh.tets].any(axis=1)
        self.edges, self.faces = edges, faces
        self._order, self._n_edges = int(order), int(mesh.n_edges)
        pair = np.arange(2, dtype=np.int64)[None, :]
        self.origins = edges if order == 1 else np.concatenate(
            [(2 * edges[:, None] + pair).ravel(), (2 * self._n_edges + 2 * faces[:, None] + pair).ravel()])
        self.copies = int(n_dofs) + np.arange(self.origins.size, dtype=np.int64)
        self._points = mesh.points
        self._n_points = np.int64(mesh.n_points)
        self._nodes = nodes
        self._surface_faces = mesh.faces[faces].astype(np.int64)   # (k, 3) ascending
        self._edge_nodes = mesh.edges[edges].astype(np.int64)
        self._edge_keys = self._edge_nodes[:, 0] * self._n_points + self._edge_nodes[:, 1]   # ascending
        if order == 2:
            self._face_nodes = self._surface_faces
            face_keys = self._face_keys(self._face_nodes)
            self._face_order = np.argsort(face_keys)
            self._sorted_face_keys = face_keys[self._face_order]
        self._tolerance = float(tolerance)
        from scipy.spatial import cKDTree   # scipy only inside functions
        self._tree = cKDTree(mesh.points[nodes])
        self._bind_sector(mesh.points[nodes], sector, own)
        self._pairs, self._derivatives = {}, {}
        if self.interpolated:
            self._bind_trace(own)
        else:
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
        # per face the element corners (local nodes) of its nodes (ascending) on both sides
        local_faces = [np.argmax(mesh.element_faces[side] == faces[:, None], axis=1).astype(np.int64)
                       for side in (self._rotor_side, self._stator_side)]
        self._rotor_corners, self._stator_corners = (np.array(LOCAL_FACES)[local] for local in local_faces)
        if order == 2:   # the levers at the face rule's points
            self._face_barycentrics, self._face_weights = triangle_face_rule(STRESS_DEGREE)
            self._lever = np.einsum('qi,kic->kqc', self._face_barycentrics, corners) - self.centre
        position = np.minimum(np.searchsorted(edges, mesh.element_edges[rotor_ids]), edges.size - 1)
        rows, slots = np.nonzero(edges[position] == mesh.element_edges[rotor_ids])
        elements, slots = rotor_ids[rows].astype(np.int64), slots.astype(np.int64)
        copies = position[rows, slots].astype(np.int64)
        if order == 2:   # element-local slots: edge e 2 e + s, face f 12 + 2 f + s (fem.elements3d)
            face_rows = np.arange(faces.size, dtype=np.int64)
            elements = np.repeat(np.concatenate([elements, self._rotor_side]), 2)
            slots = (2 * np.concatenate([slots, 6 + local_faces[0]])[:, None] + pair).ravel()
            copies = (2 * np.concatenate([copies, edges.size + face_rows])[:, None] + pair).ravel()
        return InterfaceSplit(facets=faces, elements=rotor.copy(), order=int(order), n_entities=int(n_dofs),
                              incidence_elements=elements, incidence_slots=slots, incidence_copies=copies,
                              origin=self.origins, family='nedelec')

    def _surface_edges(self, nodes) -> tuple:
        """(position in edges, bool found) of the edges between node pairs (k, 2), lower node first."""
        wanted = nodes[:, 0] * self._n_points + nodes[:, 1]
        found = np.minimum(np.searchsorted(self._edge_keys, wanted), self.edges.size - 1)
        return found, self._edge_keys[found] == wanted

    def _face_keys(self, nodes) -> np.ndarray:
        """int64 key of faces by ascending nodes (k, 3) = (surface edge of the first two, third node); -1 without that
        surface edge."""
        found, exists = self._surface_edges(nodes[:, :2])
        return np.where(exists, found * self._n_points + nodes[:, 2], -1)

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

    def _bind_trace(self, own) -> None:
        """The unrolled surface of coupling 'interpolated' for the bound degree; ValueError when its nodes lie on no
        common cylinder about the axis or its faces do not cover the mantle (of the sector) once."""
        from ...fem.cylinder_trace import CylinderTrace, QuadraticCylinderTrace
        offset = self._points[self._nodes] - self.centre
        heights = offset[:, self.axis_index].copy()
        offset[:, self.axis_index] = 0.0
        radii = np.linalg.norm(offset, axis=1)
        radius = float(np.median(radii))
        deviation = float(np.abs(radii - radius).max())
        if deviation > max(RADIUS_TOLERANCE * radius, self._tolerance):
            raise ValueError(f'{own}: the nodes of the sliding surface lie up to {deviation:.3g} m off a cylinder of '
                             f'radius {radius:.6g} m about the axis (tolerance {RADIUS_TOLERANCE:g} x the radius): the '
                             "rotor's outer (or inner) boundary must be a cylinder the mesh follows, through to both "
                             'end planes, without end caps (a gmsh or swept mesh, not builtin cubes); check axis and '
                             'centre')
        start = 0.0 if self._sector is None else self._start
        period = 2.0 * math.pi if self._sector is None else self._sector
        self._trace = (CylinderTrace if self._order == 1 else QuadraticCylinderTrace)(
            self._angles(self._points[self._nodes]) - start, heights, np.searchsorted(self._nodes, self._edge_nodes),
            np.searchsorted(self._nodes, self._surface_faces), period, self._sign,
            (self._tolerance / radius, self._tolerance), own)

    def _along(self, points) -> np.ndarray:
        """Angle [rad] of points (..., 3) from the sector's start, [0, 2 pi) with a slack below it (_images)."""
        return np.mod(self._angles(points) - self._start + WRAP_FRACTION * self.pitch, 2.0 * math.pi)

    def _turned(self, points, angle) -> np.ndarray:
        if angle == 0.0:
            return points.copy()
        return SymmetryMap('rotation', angle=angle, centre=tuple(self.centre), axis=self.axis_index).points(
            points.reshape(-1, 3)).reshape(points.shape)

    def _images(self, nodes, slot, label) -> tuple:
        """(surface nodes (k, m) under the nodes of surface edges / faces (k, m) turned to position `slot`, sign (k,)):
        an entity turned beyond a sector cut is turned back by the sector angle, x the sector sign; x the sign per
        whole sector turned. ValueError when an image misses the surface."""
        steps, turns = divmod(int(slot), self._sector_cells)[::-1]
        points = self._points[nodes]   # (k, m, 3)
        sign = np.full(len(nodes), self._sign ** turns)
        images = self._turned(points, steps * self.pitch)
        if self._sector is not None and steps:
            relative = self._along(images)
            wrap = relative.max(axis=1) > self._sector + 2.0 * WRAP_FRACTION * self.pitch
            images[wrap] = self._turned(points[wrap], steps * self.pitch - self._sector)
            sign[wrap] *= self._sign
        distance, nearest = self._tree.query(images.reshape(-1, 3))
        if (distance > self._tolerance).any():
            raise ValueError(f"{label}: sliding interface '{self.name}': "
                             + self._unequal(steps, int((distance > self._tolerance).sum()), float(distance.max())))
        return self._nodes[nearest].reshape(nodes.shape), sign

    def _unequal(self, steps, count, distance) -> str:
        """Refusal of a surface whose nodes do not repeat: count ends moved by `steps` segments miss one by up to
        distance [m]."""
        return (f'the sliding surface is not meshed with {self.segments} equal angular segments: {count} '
                f'surface-edge ends turned by {steps} x 360 / {self.segments} deg land up to '
                f'{distance:.3g} m from the nearest surface node (tolerance '
                f'{self._tolerance:.3g} m). Mesh both sides of the surface with one face pattern per '
                "segment (a model mesh with sweep_axis 'z' and polar_segments, the rotor a z cylinder "
                'at one of its ring radii; scripts: fem.prism_layers.polar_prism_mesh), check axis, '
                "centre and segments, or use coupling 'interpolated' (any mesh of a cylinder)")

    def pairs(self, slot, label) -> tuple:
        """(copy dofs, stator dofs, sign, second terms) of the ties at position `slot` (0 .. period - 1; kept), the
        arguments of PeriodicConstraints.attached: each copy's edge turned by its whole segments (_images) onto the
        surface edge between its node images, x -1 where that image runs from the higher to the lower node (degree 2:
        also with the edge's two dofs swapped, L_lo W_lo,hi -> -L_hi W_lo,hi); degree 2: each face onto the face of
        its node images by nedelec_face_ties (second terms: its rows with two entries; None at degree 1). ValueError
        when an image misses the surface or its edges / faces."""
        kept = self._pairs.get(slot)
        if kept is not None:
            return kept
        ends, sign = self._images(self._edge_nodes, slot, label)
        found, exists = self._surface_edges(np.sort(ends, axis=1))
        distinct = found[~self._end_cut]   # an end-cut edge shares its image with its start-cut copy
        if not exists.all() or np.unique(distinct).size != distinct.size:
            raise ValueError(self._misfit(slot, label, 'edges'))
        forward = ends[:, 0] < ends[:, 1]
        sign = sign * np.where(forward, 1.0, -1.0)
        if self._order == 1:
            kept = self._pairs[slot] = (self.copies, self.edges[found], sign, None)
            return kept
        own = np.where(forward[:, None], [[0, 1]], [[1, 0]])   # the image edge's dof under each of the copy's two
        sources, signs = (2 * self.edges[found][:, None] + own).ravel(), np.repeat(sign, 2)
        corners, sign = self._images(self._face_nodes, slot, label)
        keys = self._face_keys(np.sort(corners, axis=1))
        place = np.minimum(np.searchsorted(self._sorted_face_keys, keys), self.faces.size - 1)
        if (self._sorted_face_keys[place] != keys).any() or np.unique(place).size != place.size:
            raise ValueError(self._misfit(slot, label, 'faces'))
        base = 2 * self._n_edges + 2 * self.faces[self._face_order[place]][:, None]   # first dof of the image face
        own, own_sign, two, other, other_sign = nedelec_face_ties(corners)
        sign = sign[:, None]
        face_copies = self.copies[2 * self.edges.size:].reshape(-1, 2)
        second = (face_copies[two], (base + other)[two], (sign * other_sign)[two])
        kept = self._pairs[slot] = (self.copies, np.concatenate([sources, (base + own).ravel()]),
                                    np.concatenate([signs, (sign * own_sign).ravel()]), second)
        return kept

    def tie_reduction(self, slot, base, held) -> tuple:
        """(free dofs, MasterSlaveReduction) of coupling 'interpolated' at position `slot`: the copies' rows C on the
        base periodic classes, held the dofs held at 0 (fem.cylinder_trace.interpolated_reduction)."""
        from ...fem.cylinder_trace import InterpolatedReduction, ProductReduction, interpolated_reduction
        matrix = self._trace.interpolation(int(slot) * self.pitch * self.trace_scale)
        return interpolated_reduction(base, held, self.copies, self.origins, matrix, self._trace.label,
                                      InterpolatedReduction if self._order == 1 else ProductReduction)

    def tie_torque(self, slot, values, reaction) -> float:
        """Torque [N m] about +axis on the drawn rotor of coupling 'interpolated' at position `slot`: -(dC/dtheta
        A_surface) . R of the dof values (n_dofs,) and the reaction R = K A - loads on the copies' rows (the rotor side
        alone), the derivative of the discrete energy at the solution (at fixed currents or flux linkages alike).
        dC/dtheta is kept per position with cache_factors, else for the latest one."""
        derivative = self._derivatives.get(slot)
        if derivative is None:
            if not self.cache_factors:
                self._derivatives.clear()
            derivative = self._derivatives[slot] = self._trace.derivative(
                int(slot) * self.pitch * self.trace_scale)
        return -self.trace_scale * float((derivative @ values[self.origins]) @ reaction)

    def _misfit(self, slot, label, entities) -> str:
        return (f"{label}: sliding interface '{self.name}': moved by {int(slot) % self._sector_cells} segments the "
                f'surface {entities} do not land on surface {entities} one to one (the faces of a segment are '
                'triangulated differently from its neighbour)')

    # --- results ---------------------------------------------------------------------
    def bind_torque(self, dofs) -> None:
        """The stress elements (both sides of the surface faces) on the split Nedelec dof map: torque_at reads B
        there."""
        self._dofs = dofs
        self._stress_elements, inverse = np.unique(np.concatenate([self._rotor_side, self._stator_side]),
                                                   return_inverse=True)
        self._rotor_rows, self._stator_rows = np.split(inverse, 2)

    def _share(self, traction) -> np.ndarray:
        """Torque about the axis of the tractions (faces[, points], 3) at the levers."""
        return np.cross(self._lever, traction)[..., self.axis_index]

    def torque_at(self, values) -> float:
        """Torque [N m] about +axis on the drawn rotor of the dof values (n_dofs,) on the bound map: the vacuum Maxwell
        stress (B (B . S) - |B|^2 S / 2) / mu0 on the surface faces (S out of the rotor), the mean of the rotor-side
        (rotor frame) and stator-side elements' B (constant per element; degree 2: linear, integrated exactly by the
        face rule of STRESS_DEGREE)."""
        if self._order == 2:
            return self._linear_field_torque(values)
        _, curls, _ = rule_values_3d(self._dofs, values, self._stress_elements, 1)
        flux = curls[:, 0, :]
        traction = np.zeros_like(self._area)
        for rows in (self._rotor_rows, self._stator_rows):
            flux_side = flux[rows]
            traction += (flux_side * np.einsum('kc,kc->k', flux_side, self._area)[:, None]
                         - 0.5 * np.einsum('kc,kc->k', flux_side, flux_side)[:, None] * self._area)
        return float(self._share(traction).sum()) / (2.0 * MU0)

    def _linear_field_torque(self, values) -> float:
        """torque_at of degree-2 elements: B at the face rule points interpolated from its values at the element
        corners (curls of affine degree-2 elements are linear)."""
        _, corner_flux = point_values_3d(self._dofs, values, self._stress_elements, REFERENCE_VERTICES_3D)  # (m, 4, 3)
        traction = np.zeros_like(self._lever)   # (k, q, 3)
        for rows, corners in ((self._rotor_rows, self._rotor_corners), (self._stator_rows, self._stator_corners)):
            flux = np.einsum('qi,kic->kqc', self._face_barycentrics, corner_flux[rows[:, None], corners])
            traction += (flux * np.einsum('kqc,kc->kq', flux, self._area)[..., None]
                         - 0.5 * np.einsum('kqc,kqc->kq', flux, flux)[..., None] * self._area[:, None, :])
        return float((self._share(traction) @ self._face_weights).sum()) / (2.0 * MU0)

    def commit(self, time, dt, whole, theta, omega, travel=None) -> None:
        """Accept the step ending at `time`: the field's mesh position, the mechanical angle [rad] and speed [rad/s]
        (dynamic: the equation of motion's friction / load work; travel: its TravelStep with stops or a spring)."""
        if self.dynamic:
            self.mechanics.commit(time, dt, theta, omega, travel)
        self.whole, self.theta, self.omega = int(whole), float(theta), float(omega)

    def record(self, time, work, dt, torque) -> None:
        """The step's field work on the rotor [J] and Maxwell torque [N m] (drawn window) and the series row (rows
        at or after `time` dropped first: a run continued from a restored state)."""
        self.work += float(work)
        self.power = float(work) / float(dt)
        self.torque = float(torque)
        while self.times and self.times[-1] >= float(time) - 1e-12 * abs(float(time)):
            for series in (self.times, self.angles, self.speeds, self.torques, self.contacts):
                series.pop()
        self.times.append(float(time))
        for series, value in zip((self.angles, self.speeds), self.reported()):
            series.append(value)
        self.torques.append(self.torque)
        self.contacts.append(0.0 if self.mechanics is None else self.mechanics.contact_torque)

    def reset(self) -> None:
        """Back to rest at t = 0: the initial position, angle and speed, zero torque / work, no series."""
        self.torque = self.power = self.work = 0.0
        self.whole = self.nearest(0.0)
        self.theta, self.omega = self.prescribed(0.0)
        if self.mechanics is not None:
            self.mechanics.clear()
            self.theta = self.mechanics.theta   # (a start on an end stop: bitwise there)
        for series in (self.times, self.angles, self.speeds, self.torques, self.contacts):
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


def drive_off_side(mesh, values, side, natural, label, cut=None) -> np.ndarray:
    """Coil drive field T (Nedelec-1 values per mesh edge) moved off the `side` elements (bool per element): T' = T -
    G psi_ext with T' = 0 on every edge of the side, psi integrated along a breadth-first tree of the side's edges in
    each connected piece where T is not 0 (G psi = T there: T must be curl-free on the side to CURL_FREE_TOLERANCE of
    the largest |T|, ValueError otherwise),
    shifted to 0 on the piece's `natural` nodes (bool per node: on outer faces where the tangential A is free; psi must
    be one value there, ValueError otherwise), psi_ext = psi on those pieces and 0 elsewhere. curl T' = curl T exactly
    (the same current) and int T' . curl W = int T . curl W + the boundary term int psi_ext n . curl W, which vanishes
    for every free W (psi_ext = 0 on the natural faces, W has no trace on the held ones): the same coil load and flux
    linkage. Returns `values` itself when T is 0 on the side.
    cut (axis index, start [m], length [m], sign): the periodic pair of faces a sliding side runs through
    (linear_sliding3d). A coil around the side links it, so psi rises by its ampere-turns NI from one cut to the other;
    psi_ext then only has to be (anti)periodic, as W is, for the two cuts' boundary terms to cancel. sign +1: psi less
    the ramp NI x / length, and the ramp's gradient NI / length along the axis stays on the side: a uniform T, which a
    shifted side carries unchanged. sign -1: psi shifted to -+NI / 2 on the cuts, T' = 0 on the side."""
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
    kept = np.zeros(side_edges.size)   # T' on the side: the uniform field of a periodic cut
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
        if cut is not None:
            axis, start, length, sign = cut
            place = mesh.points[:, axis] - start
            low, high = (order[np.abs(place[order] - end) <= _CUT_TOLERANCE * length] for end in (0.0, length))
            if low.size and high.size:
                slack = CURL_FREE_TOLERANCE * max(float(np.abs(total[order]).max()), scale)
                if max(float(np.ptp(total[low])), float(np.ptp(total[high]))) > slack:
                    raise ValueError(f'{label}: its drive field T reaches the periodic cut where it meets the other '
                                     'side of the sliding interface: keep the coil and its hole off the cuts')
                rise = float(total[high].mean() - total[low].mean())
                if sign < 0.0:
                    total[order] -= 0.5 * float(total[high].mean() + total[low].mean())
                    beside = np.setdiff1d(on_natural, np.concatenate([low, high]))
                    if beside.size and float(np.abs(total[beside]).max()) > slack:
                        raise ValueError(f'{label}: ' + _NATURAL_TEXT)
                    on_natural = on_natural[:0]
                elif abs(rise) > slack:
                    total[order] -= rise / length * place[order]
                    kept[members] = rise / length * (place[ends[members, 1]] - place[ends[members, 0]])
        if on_natural.size:
            spread = float(np.ptp(total[on_natural]))
            if spread > CURL_FREE_TOLERANCE * max(float(np.abs(total[order]).max()), scale):
                raise ValueError(f'{label}: ' + _NATURAL_TEXT)
            total[order] -= float(total[on_natural].mean())
        psi[order] = total[order]
    edges = mesh.edges.astype(np.int64)
    moved = values - (psi[edges[:, 1]] - psi[edges[:, 0]])
    moved[side_edges] = kept
    return moved
