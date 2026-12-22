"""Moving conductors of magnetic_fields_transient_3d and magnetic_fields_ac_3d (Eulerian form): a moving region carries
J = sigma (E + v x B) with v(r) a prescribed rigid translation v0 or rotation omega a x (r - c) (a the unit axis through
c), never moved mesh. The step operator gains -C, C_ij = int sigma (v x curl W_j) . W_i dV (nonsymmetric: an LU
factor), the Lorentz totals carry the drag force / torque and the mechanical power P = int v . (J x B) dV (the work the
field does on the moving conductor; negative for a drag that the drive overcomes). Valid only where the conductor is
invariant under its own motion (a body of revolution spinning about its axis, a bar or plate translating along a
direction in which it and its conductivity do not change inside the window): the mesh never moves, so the material
the field sees stays where it is; refuse_variant_region checks this coarsely at the build (test motions of the
region's boundary, one element layer of tolerance; a rotating region's sigma / mu tensors). The element Peclet number
Pe = mu sigma |v| h / 2 (mu the initial permeability, h the longest edge, |v| the largest corner speed) must stay <=
max_peclet (Galerkin oscillates beyond 1) unless the region has stabilization 'streamline'.

Motion by an equation of motion (transient only; mechanics, one scalar speed u: omega [rad/s] about the axis or v [m/s]
along the unit direction d): J d omega/dt = T_em - T_load - b omega, m dv/dt = F_em - F_load - b v, backward Euler with
the field at the step-end speed. The load of the field is the Lorentz one along the motion (lorentz_motion_load, int
(dv/du) . (J x B) dV = the booked power / u): complete for magnetic conductors too, the magnetisation force -H^2 / 2
grad mu being normal to any motion the region is invariant under. Over the mirror planes the region reaches it is
doubled per plane, never cancelled: the image force is L F (L the reflection), and refuse_mirror_misfit allows only
planes the motion maps onto itself (L d = d for a translation; an axis normal to the plane keeps the torque about it).
At a plane normal to d the image would move the other way with the opposite force (sum 0): no rigid body, refused. The
region never leaves its drawn place, so the angle / position is bookkeeping (and the argument of the load): a finite
plunger leaving its region is not modelled.
Beside periodic / sector conditions the images under T (rotation R, tie sign s) carry J -> s R J, B -> s R B: the force
density goes to R f whatever s, and with v(T x) = R v(x) (refuse_unrepeated_motion) each copy adds the same v . f. A
region reaching a cut is one body with its copies, and so is one spinning about a sector's own axis (joined_copies):
the drawn load along the motion counts copies times against the mass / inertia, friction and load of the whole machine.

Streamline stabilisation (streamline_blocks): a consistent SUPG for the edge-element curl-curl form would test the
strong residual (curl nu curl A + sigma dA/dt - sigma v x curl A) with v x curl W, whose second-order part needs the
broken curl curl of the elements (zero at degree 1: the method degenerates there) and a gauge-dependent weight; not
built. Instead a first-order upwind-type artificial reluctivity: v x curl A = grad(v . A) - (v . grad) A for a
uniform v, so the streamline derivative of A is -v x B up to a gradient (absorbed by the gauge / electric potential),
and the streamline diffusion int tau (v . grad) W . (v . grad) A becomes int curl W . N curl A with N = nu_a (|v|^2 I -
v v^T) / |v|_max^2: extra reluctivity on the B components across v (in a 2D-like field A_z with v along x it is exactly
the scalar streamline diffusion nu_a d^2 A_z / dx^2). nu_a = xi(Pe) sigma |v|_max h / 2, xi(Pe) = coth Pe - 1 / Pe
(the 1D optimal upwind weight; ~ Pe / 3 for small Pe, so a resolved mesh is barely touched). It is symmetric (a
stored-energy-like term, not in the physical energy): the transient solver books its work dA . K_a A_n+1 as numerical
dissipation; the physical J, loss and power keep the Galerkin form.

Harmonic form (magnetic_fields_ac_3d: the steady state of a conductor moving at constant speed through a field at the
angular frequency omega; peak phasors, exp(+j omega t)): the same real blocks -C + streamline join the complex operator
unscaled, J = sigma (-j omega A + v x B), and the totals are time averages (HarmonicTotals): force density Re(J x B*) /
2, loss |J|^2 / (2 sigma), power v . Re(J x B*) / 2. Testing the discrete equation with A* gives Re(V I*) / 2 of the
drives = eddy loss + magnetic loss + mechanical power exactly on the shared rule; the real symmetric streamline term
adds only j omega x real there (reactive), so it enters no loss or power. numpy only."""
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.body_totals import force_and_moment, reached_planes, totals_scalars, unfold_totals
from ...core.constants import FACES_3D, MU0
from ...fem.assembly3d import nedelec_curl_tangent_blocks_3d, rule_values_3d
from ...fem.elements3d import nedelec_basis_3d, piola_curls_3d, piola_vectors_3d, tetrahedron_geometry
from ...fem.mesh3d import interface_faces
from ...fem.quadrature3d import tetrahedron_rule
from .lorentz3d import rule_positions

MOTIONS = ('translation', 'rotation')
RPM = 2.0 * math.pi / 60.0     # rad/s per rpm
VELOCITY_CHUNK = 5_000         # elements per velocity block stack (bounds the (m, q, n, 3) rule temporaries)
PARALLEL_TOLERANCE = 1e-9      # |component| / |vector| treated as zero by the mirror-plane checks
# invariance test motions (refuse_variant_region): rotations [rad], one of 0.7 / 1.1 off every multiple of 2 pi / k
# by more than 0.1 rad for each k <= 12 (a k-fold rotor fails it), translations as fractions of the region's extent
# along v; both signs (a region leaving the window on one side is tested by the inverse motion)
INVARIANCE_ANGLES = (0.7, -0.7, 1.1, -1.1)
INVARIANCE_SHIFTS = (0.5, -0.5, 0.21, -0.21)
PERIODIC_MOTION_RTOL = 1e-9    # |v(T x) - R v(x)| / max |v| of a moving region on a periodic cut
TENSOR_TOLERANCE = 1e-6        # relative misfit of a rotating region's sigma / mu from alpha I + beta a a^T
STABILIZATIONS = ('none', 'streamline')
DYNAMICS = ('prescribed', 'dynamic')
UPWIND_SERIES = 1e-3           # Pe below which xi(Pe) takes its series Pe / 3 - Pe^3 / 45 (cancellation of coth - 1/Pe)


@dataclass(eq=False)
class MovingConductor3D:
    """A moving region: host bool window mask, motion 'translation' (velocity (3,) [m/s]) or 'rotation' (unit axis
    (3,) through centre (3,) [m] at speed [rpm], right-handed about +axis), max_peclet, check_invariance (False: a
    low-Rm snapshot of a non-invariant body, refuse_variant_region skipped), stabilization 'none' / 'streamline'
    (streamline_blocks), mechanics: the equation of motion, a moving_band.RigidRotor (rotation) or RigidMover
    (translation: along the unit direction (3,), speed then its v [m/s] and prescribed_velocity unused), which speed
    follows (max_iterations trial speeds per step, motion_tolerance [rad] / [m]); None for a prescribed speed. Build
    data: copies (by its equation of motion: the periodic / sector copies that move as one body with the drawn region,
    joined_copies; 1 at a prescribed speed, whose reported totals stay those of the drawn window),
    elements (its conducting elements), sigma (their (m, 3) diagonal conductivity), peclet (the largest element Peclet
    number at the current speed); power [W]: int v . (J x B) dV of the drawn region at the latest step, work [J] its
    cumulative dt sum. magnetic_fields_ac_3d (time averages of the drawn region at the latest solve): power, loss [W],
    force [N] and moment [N m] (3,) about the origin, touched: the window sides the region reaches."""
    name: str
    mask: np.ndarray
    motion: str
    prescribed_velocity: np.ndarray
    axis: np.ndarray
    centre: np.ndarray
    speed: float
    max_peclet: float
    check_invariance: bool = True
    stabilization: str = 'none'
    mechanics: object = None
    max_iterations: int = 20
    motion_tolerance: float = 1e-10
    direction: np.ndarray = None
    copies: int = 1
    elements: np.ndarray = None
    sigma: np.ndarray = None
    peclet: float = math.nan
    power: float = 0.0
    work: float = 0.0
    loss: float = 0.0
    force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    moment: np.ndarray = field(default_factory=lambda: np.zeros(3))
    touched: frozenset = frozenset()

    @property
    def velocity(self) -> np.ndarray:
        """(3,) [m/s] of a translation: the prescribed one, or speed x direction by its equation of motion."""
        return self.prescribed_velocity if self.direction is None else self.speed * self.direction

    @property
    def speed_unit(self) -> float:
        """The equation of motion's speed (rad/s; m/s) per unit of `speed` (rpm; m/s)."""
        return RPM if self.motion == 'rotation' else 1.0

    @property
    def still(self) -> bool:
        """Speed 0 or v = 0: no motion term."""
        return self.speed == 0.0 if self.motion == 'rotation' else not np.any(self.velocity)

    @property
    def angular_velocity(self) -> np.ndarray:
        """(3,) [rad/s] (zeros for a translation)."""
        if self.motion != 'rotation':
            return np.zeros(3)
        return self.speed * RPM * self.axis

    def velocity_at(self, positions) -> np.ndarray:
        """v (..., 3) [m/s] at physical points (..., 3) [m]."""
        positions = np.asarray(positions, dtype=np.float64)
        if self.motion == 'translation':
            return np.broadcast_to(self.velocity, positions.shape)
        return np.cross(self.angular_velocity, positions - self.centre)

    def axis_torque(self, force, moment) -> float:
        """Torque [N m] about the rotation axis of totals (int f dV, int r x f dV about the origin)."""
        return float(self.axis @ (np.asarray(moment) - np.cross(self.centre, force)))

    def rigid_power(self, force, moment) -> float:
        """int v . f dV [W] of those totals: v0 . F of a translation, omega x the axis torque of a rotation."""
        if self.motion == 'translation':
            return float(self.velocity @ np.asarray(force))
        return self.speed * RPM * self.axis_torque(force, moment)


def moving_conductor(name, mask, motion, velocity, axis, centre, speed, max_peclet, label,
                     check_invariance=True, stabilization='none', mechanics=None, max_iterations=20,
                     motion_tolerance=1e-10, direction=None) -> MovingConductor3D:
    """MovingConductor3D with the argument checks (finite values, a nonzero axis, max_peclet > 0, a known
    stabilization; mechanics with max_iterations >= 1 and motion_tolerance > 0, for a translation with its unit
    direction (translation_start), which nothing else takes)."""
    if motion not in MOTIONS:
        raise ValueError(f"{label}: moving conductor '{name}': motion must be one of {MOTIONS}, got {motion!r}")
    if stabilization not in STABILIZATIONS:
        raise ValueError(f"{label}: moving conductor '{name}': stabilization must be one of {STABILIZATIONS}, got "
                         f'{stabilization!r}')
    if mechanics is not None and (int(max_iterations) < 1 or not float(motion_tolerance) > 0.0):
        tolerance = 'angle_tolerance' if motion == 'rotation' else 'position_tolerance'
        raise ValueError(f"{label}: moving conductor '{name}': an equation of motion needs max_iterations >= 1 and "
                         f'{tolerance} > 0')
    if (direction is not None) != (mechanics is not None and motion == 'translation'):
        raise ValueError(f"{label}: moving conductor '{name}': a direction belongs to a translation by its equation of "
                         'motion, and only to it')
    velocity = np.asarray(velocity, dtype=np.float64).reshape(3)
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    centre = np.asarray(centre, dtype=np.float64).reshape(3)
    if not (np.isfinite(velocity).all() and np.isfinite(axis).all() and np.isfinite(centre).all()
            and math.isfinite(speed)):
        raise ValueError(f"{label}: moving conductor '{name}': velocity, axis, centre and speed must be finite")
    if not (math.isfinite(max_peclet) and max_peclet > 0.0):
        raise ValueError(f"{label}: moving conductor '{name}': max_peclet must be finite and > 0, got {max_peclet}")
    length = float(np.linalg.norm(axis))
    if motion == 'rotation' and not length > 0.0:
        raise ValueError(f"{label}: moving conductor '{name}': the rotation axis must not be zero")
    return MovingConductor3D(name, mask, motion, velocity, axis / length if length > 0.0 else axis, centre,
                             float(speed), float(max_peclet), bool(check_invariance), stabilization, mechanics,
                             int(max_iterations), float(motion_tolerance), direction)


def translation_start(velocity, direction=(0.0, 0.0, 0.0)) -> tuple:
    """(unit direction d (3,), initial speed v0 . d [m/s]) of a translation by its equation of motion: d along
    `direction` (any length; zero: along the initial velocity v0 [m/s]). ValueError when neither gives a direction or
    v0 is not along `direction` (either sense). Used by the solver and the validation."""
    velocity = np.asarray(velocity, dtype=np.float64).reshape(3)
    direction = np.asarray(direction, dtype=np.float64).reshape(3)
    if not (np.isfinite(velocity).all() and np.isfinite(direction).all()):
        raise ValueError('the initial velocity and the direction must be finite')
    size, length = float(np.linalg.norm(velocity)), float(np.linalg.norm(direction))
    if length == 0.0:
        if size == 0.0:
            raise ValueError('a translation by its equation of motion needs the line it moves along: give its initial '
                             'velocity (velocity_x / _y / _z) or, from rest, direction_x / _y / _z')
        return velocity / size, size
    unit = direction / length
    speed = float(velocity @ unit)
    if float(np.linalg.norm(velocity - speed * unit)) > PARALLEL_TOLERANCE * size:
        raise ValueError(f'the initial velocity {tuple(velocity.tolist())} m/s is not along the direction '
                         f'{tuple(direction.tolist())}: the conductor moves along one line')
    return unit, speed


def element_peclet(mesh, elements, region, permeability, sigma) -> np.ndarray:
    """(m,) Pe = mu0 mu_r sigma_max |v|_max h / 2 of elements: permeability (m,) relative (initial), sigma (m, 3), h
    the longest edge, |v|_max the largest corner speed (|v| is convex along an element: the corners bound it)."""
    corners = mesh.points[mesh.tets[np.asarray(elements, dtype=np.int64)]]   # (m, 4, 3)
    edges = corners[:, [1, 2, 3, 2, 3, 3], :] - corners[:, [0, 0, 0, 1, 1, 2], :]
    longest = np.sqrt(np.einsum('mec,mec->me', edges, edges).max(axis=1))
    speeds = np.linalg.norm(region.velocity_at(corners), axis=2).max(axis=1)
    return 0.5 * MU0 * permeability * sigma.max(axis=1) * speeds * longest


def check_peclet(region, mesh, permeability, label) -> str | None:
    """Sets region.peclet, the largest element Peclet number of its conducting elements (region.elements / sigma;
    permeability their (m,) initial relative mu) at its current speed. Above max_peclet: ValueError without
    stabilization, with it the text of a warning is returned (None below)."""
    region.peclet = float(element_peclet(mesh, region.elements, region, permeability, region.sigma).max())
    if region.peclet <= region.max_peclet:
        return None
    prefix = f"{label}: moving conductor '{region.name}'"
    if region.stabilization == 'none':
        trial = '' if region.mechanics is None else ' at its trial speed'
        raise ValueError(f'{prefix}: the element Peclet number mu sigma |v| h / 2 reaches {region.peclet:.3g}{trial} > '
                         f'max_peclet {region.max_peclet:g} (the Galerkin motion term oscillates there): refine the '
                         "mesh in the region, lower the speed, set stabilization 'streamline' or raise max_peclet "
                         'knowingly')
    return (f'{prefix}: the element Peclet number reaches {region.peclet:.3g} > max_peclet {region.max_peclet:g}: the '
            'streamline term changes the answer there by O(h) (first order upwinding); refine the mesh in the region '
            'for accuracy')


def velocity_blocks(dofs, sigma, elements, region, degree) -> np.ndarray:
    """(m, n, n) element blocks C_e[i, j] = int sigma (v x curl W_j) . W_i dV of elements (sigma (n_elements, 3) the
    diagonal conductivity) on the tetrahedron_rule(degree) points (the rule the post-processing evaluates J, the loss
    and the mechanical power on: the energy bookkeeping closes only on one shared rule)."""
    mesh = dofs.mesh
    elements = np.asarray(elements, dtype=np.int64)
    rule = tetrahedron_rule(degree)
    reference_vectors, reference_curls = nedelec_basis_3d(dofs.order, rule.points)
    n_local = reference_vectors.shape[-2]
    blocks = np.empty((elements.size, n_local, n_local))
    for start in range(0, elements.size, VELOCITY_CHUNK):
        chunk = elements[start:start + VELOCITY_CHUNK]
        geometry = tetrahedron_geometry(mesh, chunk)
        vectors = piola_vectors_3d(reference_vectors, geometry)    # (m, q, n, 3)
        curls = piola_curls_3d(reference_curls, geometry)
        weights = np.abs(geometry.determinant)[:, None] * rule.weights[None, :]
        velocity = region.velocity_at(rule_positions(mesh, chunk, rule.points))   # (m, q, 3)
        swept = np.cross(velocity[:, :, None, :], curls)          # v x curl W_j
        blocks[start:start + chunk.size] = np.einsum('mqic,mc,mqjc,mq->mij', vectors, sigma[chunk], swept, weights,
                                                     optimize=True)
    return blocks


def upwind_weight(peclet) -> np.ndarray:
    """xi(Pe) = coth(Pe) - 1 / Pe (the 1D optimal upwind weight, in [0, 1)), the series Pe / 3 - Pe^3 / 45 below
    UPWIND_SERIES."""
    peclet = np.asarray(peclet, dtype=np.float64)
    small = peclet < UPWIND_SERIES
    safe = np.where(small, 1.0, peclet)
    return np.where(small, peclet / 3.0 - peclet ** 3 / 45.0, 1.0 / np.tanh(safe) - 1.0 / safe)


def streamline_blocks(dofs, sigma, permeability, elements, region, degree) -> np.ndarray:
    """(m, n, n) element blocks int curl W_i . N curl W_j of the artificial streamline reluctivity (module header)
    N = nu_a (|v|^2 I - v v^T) / |v|_max^2 per tetrahedron_rule(degree) point, nu_a = xi(Pe) Pe / (mu0 mu_r) =
    xi(Pe) sigma_max |v|_max h / 2 per element (element_peclet: permeability (n_elements,) the initial relative mu,
    sigma (n_elements, 3)); zero blocks where the region stands still. Straight elements only
    (fem.assembly3d.nedelec_curl_tangent_blocks_3d raises on curved ones)."""
    mesh = dofs.mesh
    elements = np.asarray(elements, dtype=np.int64)
    rule = tetrahedron_rule(degree)
    n_local = dofs.n_local
    blocks = np.empty((elements.size, n_local, n_local))
    for start in range(0, elements.size, VELOCITY_CHUNK):
        chunk = elements[start:start + VELOCITY_CHUNK]
        peclet = element_peclet(mesh, chunk, region, permeability[chunk], sigma[chunk])
        reluctivity = upwind_weight(peclet) * peclet / (MU0 * permeability[chunk])
        corners = mesh.points[mesh.tets[chunk]]
        fastest = np.linalg.norm(region.velocity_at(corners), axis=2).max(axis=1) ** 2
        scale = np.where(fastest > 0.0, reluctivity / np.where(fastest > 0.0, fastest, 1.0), 0.0)
        velocity = region.velocity_at(rule_positions(mesh, chunk, rule.points))   # (m, q, 3)
        square = np.einsum('mqc,mqc->mq', velocity, velocity)
        tensor = np.empty(velocity.shape[:2] + (6,))   # xx, yy, zz, xy, xz, yz
        for slot, (row, column) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            tensor[..., slot] = (square if row == column else 0.0) - velocity[..., row] * velocity[..., column]
        tensor *= scale[:, None, None]
        blocks[start:start + chunk.size] = nedelec_curl_tangent_blocks_3d(dofs, tensor, chunk, degree)
    return blocks


def lorentz_motion_load(dofs, values, rate, region, degree) -> float:
    """The Lorentz load along the region's motion on its conducting elements (drawn window): a rotation's torque [N m]
    about the axis int a . ((r - c) x (J x B)) dV, the force [N] along the direction int d . (J x B) dV of a translation
    by its equation of motion; J = sigma (-dA/dt + v x B) (no electric potential in a moving region) on the
    tetrahedron_rule(degree) points (the post-processing's: the speed times it is the mechanical power the solver
    books). values / rate: A and dA/dt (n_dofs,) of a step."""
    mesh = dofs.mesh
    rule = tetrahedron_rule(degree)
    load = 0.0
    for start in range(0, region.elements.size, VELOCITY_CHUNK):
        chunk = region.elements[start:start + VELOCITY_CHUNK]
        _, flux, weights = rule_values_3d(dofs, values, chunk, degree)
        change, _, _ = rule_values_3d(dofs, rate, chunk, degree)
        positions = rule_positions(mesh, chunk, rule.points)
        current = region.sigma[start:start + chunk.size, None, :] * (np.cross(region.velocity_at(positions), flux)
                                                                     - change)
        if region.motion == 'rotation':
            arms = np.cross(region.axis, positions - region.centre)   # a . (r x f) = (a x r) . f
        else:
            arms = np.broadcast_to(region.direction, positions.shape)
        load += float(np.einsum('mqc,mqc,mq->', arms, np.cross(current, flux), weights))
    return load


def motional_field(regions, owners, positions, flux) -> np.ndarray:
    """(m, q, 3) v x B [V/m] (dtype of flux) at the rule points `positions` (m, q, 3) of moving elements: owners (m,)
    the index into `regions` per element, flux (m, q, 3) B there."""
    motional = np.zeros_like(flux)
    for index in np.unique(owners):
        if not regions[index].still:
            rows = owners == index
            motional[rows] = np.cross(regions[index].velocity_at(positions[rows]), flux[rows])
    return motional


class HarmonicTotals:
    """Time-averaged loss, force, moment and power of the moving regions of one harmonic solve (drawn window), summed
    over element chunks (add) and written to the regions (store)."""

    def __init__(self, regions):
        self._regions = regions
        self._loss = np.zeros(len(regions))
        self._force = np.zeros((len(regions), 3))
        self._moment = np.zeros((len(regions), 3))

    def add(self, owners, current, flux, loss, positions, weights) -> None:
        """Moving elements of one chunk: owners (m,) region indices, current (m, q, 3) the conduction current density
        sigma (E + v x B) and flux B (peak phasors) at `positions`, loss (m,) [W] per element, weights (m, q)."""
        density = 0.5 * np.real(np.cross(current, np.conj(flux)))
        for index in np.unique(owners):
            rows = owners == index
            force, moment = force_and_moment(density[rows], positions[rows], weights[rows])
            self._force[index] += force
            self._moment[index] += moment
            self._loss[index] += float(loss[rows].sum())

    def store(self) -> None:
        for region, loss, force, moment in zip(self._regions, self._loss, self._force, self._moment):
            region.loss, region.force, region.moment = float(loss), force.copy(), moment.copy()
            region.power = region.rigid_power(force, moment)


def harmonic_scalars(regions, mirror_faces, window) -> dict:
    """Per region <name>_power [W] (int v . (J x B) dV: the field's work rate on the conductor, < 0 for a drag), _loss
    [W] (int |J|^2 / (2 sigma) dV), _force_x .. _torque_z [N, N m] and, for a rotation, _axis_torque [N m] (time
    averages), each with its images joined over the model mirror planes the region reaches (region.touched)."""
    values = {}
    for region in regions:
        planes = reached_planes(mirror_faces, region.touched, window) if mirror_faces else []
        copies = 2.0 ** len(planes)
        force, moment = unfold_totals(region.force, region.moment, planes)
        values[f'{region.name}_power'] = copies * region.power
        values[f'{region.name}_loss'] = copies * region.loss
        values.update(totals_scalars(region.name, force, moment))
        if region.motion == 'rotation':
            values[f'{region.name}_axis_torque'] = region.axis_torque(force, moment)
    return values


def touched_sides(mesh, side_faces, mask) -> set:
    """Window sides (FACES_3D) an element of the host bool mask has a face on; side_faces: {side: mesh faces}."""
    touched = set()
    for side in FACES_3D:
        owners = mesh.face_elements[side_faces[side], 0]
        if mask[owners[owners >= 0]].any():
            touched.add(side)
    return touched


def _cut_misfit(region, points, symmetry) -> float:
    """max |v(T x) - R v(x)| / max |v| of the region's velocity field over points (p, 3) under the SymmetryMap (T its
    map, R its rotation); 0 for a region standing still."""
    velocity = region.velocity_at(points)
    scale = float(np.linalg.norm(velocity, axis=1).max())
    if scale == 0.0:
        return 0.0
    misfit = np.linalg.norm(region.velocity_at(symmetry.points(points)) - symmetry.vectors(velocity), axis=1)
    return float(misfit.max()) / scale


def joined_copies(region, points, conditions, touched) -> int:
    """Periodic / sector copies (conditions: NedelecMagnetics3D._periodic_conditions) that move as one body with the
    drawn region (points, touched: as refuse_unrepeated_motion, whose check passed; region: moving, not still): the
    copies of every condition it reaches a face of, and of a sector whose axis it spins about, on the cuts or off them
    (the poles of one rotor). Any other region off the cuts is one of the copies, each a body of its own."""
    copies = 1
    for condition, _, _ in conditions:
        one_rotor = (region.motion == 'rotation' and condition.symmetry.kind == 'rotation'
                     and _cut_misfit(region, points, condition.symmetry) <= PERIODIC_MOTION_RTOL)
        if one_rotor or touched & set(condition.faces):
            copies *= int(condition.copies)
    return copies


def refuse_unrepeated_motion(region, points, conditions, touched, label) -> None:
    """ValueError when the region (mesh nodes `points` (p, 3) of its conducting elements, on window sides `touched`)
    reaches a face of a periodic / sector condition (conditions: NedelecMagnetics3D._periodic_conditions) and its
    velocity field does not repeat across the cut: the image across the cut moves too (it is the same conductor), so
    v(T x) = R v(x) must hold at its nodes x (T the condition's map, R its rotation), whatever the tie's sign. A
    translation passes a translation cut, and a rotation cut only along its axis; a rotation passes a sector about the
    same axis and a translation cut along it. A still region passes: give a dynamic one at unit speed."""
    if not len(points):
        return
    for condition, _, _ in conditions:
        if not touched & set(condition.faces):
            continue
        misfit = _cut_misfit(region, points, condition.symmetry)
        if misfit > PERIODIC_MOTION_RTOL:
            raise ValueError(f"{label}: moving conductor '{region.name}' reaches a face of periodic condition "
                             f'{condition.name!r} but its {region.motion} is not repeated by the cut (|v(T x) - R '
                             f'v(x)| up to {misfit:.3g} of the largest |v|): a translation needs a translation cut (or '
                             'a velocity along the sector axis), a rotation a sector about its own axis (or a '
                             'translation cut along it)')


def refuse_mirror_misfit(region, reached, label) -> None:
    """ValueError when the region reaches a model mirror plane (reached: window sides) its motion does not map onto
    itself: a translation needs v parallel to the plane, a rotation an axis normal to it (the image of a spin about an
    axis in the plane turns the other way). A region off a plane has a separate image moving with the mirrored
    motion."""
    for face in FACES_3D:
        if face not in reached:
            continue
        axis = 'xyz'.index(face[0])
        if region.motion == 'translation':
            vector, wanted = region.velocity, 'a velocity parallel to the plane'
            bad = abs(vector[axis]) > PARALLEL_TOLERANCE * float(np.linalg.norm(vector))
        else:
            vector, wanted = region.axis, 'a rotation axis normal to the plane'
            others = [index for index in range(3) if index != axis]
            bad = float(np.abs(vector[others]).max()) > PARALLEL_TOLERANCE
        if bad:
            raise ValueError(f"{label}: moving conductor '{region.name}' reaches the model mirror plane {face}, where "
                             f'its image would not move with it: it needs {wanted} (or keep the region off the plane)')


def _axial_misfit(diagonals, axis) -> np.ndarray:
    """(m,) |S - alpha I - beta a a^T|_F / max|S| of diagonal tensors S = diag(diagonals (m, 3)) against the nearest
    tensor invariant under rotations about the unit axis a (alpha = (tr S - a.S a) / 2, beta = a.S a - alpha)."""
    along = diagonals @ (axis * axis)                               # a . S a
    alpha = 0.5 * (diagonals.sum(axis=1) - along)
    beta = along - alpha
    misfit = -beta[:, None, None] * np.outer(axis, axis)[None]
    misfit[:, [0, 1, 2], [0, 1, 2]] += diagonals - alpha[:, None]
    scale = np.maximum(np.abs(diagonals).max(axis=1), np.finfo(np.float64).tiny)
    return np.sqrt(np.einsum('mij,mij->m', misfit, misfit)) / scale


def _test_images(region, points, extent) -> tuple:
    """((k, p, 3) images of points (p, 3) under the test motions, k labels): rotations by INVARIANCE_ANGLES about the
    axis through the centre (Rodrigues) or shifts by INVARIANCE_SHIFTS x extent along v."""
    if region.motion == 'translation':
        direction = region.velocity / float(np.linalg.norm(region.velocity))
        shifts = np.asarray(INVARIANCE_SHIFTS) * extent
        return (points[None] + shifts[:, None, None] * direction,
                [f'shifted by {shift:.3g} m along v' for shift in shifts])
    radial = points - region.centre
    along = (radial @ region.axis)[:, None] * region.axis
    across = np.cross(region.axis, radial)
    images = np.stack([region.centre + radial * math.cos(angle) + across * math.sin(angle)
                       + along * (1.0 - math.cos(angle)) for angle in INVARIANCE_ANGLES])
    return images, [f'rotated by {angle:g} rad about the axis' for angle in INVARIANCE_ANGLES]


def refuse_variant_region(domain, region, elements, side_faces, touched, sigma, permeability, label) -> None:
    """ValueError when the region is visibly not invariant under its motion (the Eulerian form assumes it; a still
    region, speed 0 or v = 0, is not checked). Geometry: the centroids of its interface faces off the window sides
    (side_faces: the window-side faces), mapped by the test motions (_test_images; extent = the region's length along
    v), must land in a window element with a node of the region (one element layer of tolerance: a facetted round rotor
    passes, so does a misfit below about a layer) or leave the window, beyond the face size, only through window sides
    the region reaches (touched: it runs on through them). A rotating region's per-axis sigma (m, 3) and permeability
    (rows, 3) (pass the linear / J_s elements only: a bh_curve ignores mu_dc) must be alpha I + beta a a^T within
    TENSOR_TOLERANCE. Elements: its window elements. The spatial distribution of sigma / mu inside it is not checked."""
    if region.still:
        return
    rotating = region.motion == 'rotation'
    prefix = f"{label}: moving conductor '{region.name}'"
    if rotating:
        for name, values in (('sigma_dc', sigma), ('mu_dc', permeability)):
            if values.size and (_axial_misfit(np.asarray(values, dtype=np.float64), region.axis)
                                > TENSOR_TOLERANCE).any():
                raise ValueError(f'{prefix}: its per-axis {name} is not invariant under rotation about the axis '
                                 f'{tuple(float(value) for value in region.axis)} (it would turn with the conductor): '
                                 'make it isotropic across the axis (equal on the two axes normal to it for an axis '
                                 'along x, y or z; isotropic for any other axis)')
    mesh = domain.mesh
    faces = interface_faces(mesh, region.mask)
    faces = faces[~np.isin(faces, side_faces)]
    if faces.size == 0:
        return
    corners = mesh.points[mesh.faces[faces]]                       # (f, 3, 3)
    centres = corners.mean(axis=1)
    sizes = np.linalg.norm(corners[:, [1, 2, 0]] - corners, axis=2).max(axis=1)
    region_nodes = np.zeros(mesh.n_points, dtype=bool)
    region_nodes[mesh.tets[elements]] = True
    extent = 0.0
    if not rotating:
        projected = mesh.points[region_nodes] @ (region.velocity / float(np.linalg.norm(region.velocity)))
        extent = float(np.ptp(projected))
    images, motions = _test_images(region, centres, extent)        # (k, f, 3)
    lower, upper = np.asarray(mesh.window[:3], dtype=np.float64), np.asarray(mesh.window[3:], dtype=np.float64)
    slack = sizes[None, :, None]
    allowed = np.zeros((3, 2), dtype=bool)                         # [axis, upper side]: the region runs on there
    for face in FACES_3D:
        allowed['xyz'.index(face[0]), int(face.endswith('hi'))] = face in touched
    exits = np.stack([images < lower - slack, images > upper + slack], axis=-1)   # (k, f, 3, 2)
    misfit = (exits & ~allowed).any(axis=(2, 3))
    inside = ((images >= lower) & (images <= upper)).all(axis=2)
    if inside.any():
        found, _ = domain.locate(images[inside])
        near = found >= 0
        near[near] = region_nodes[mesh.tets[found[near]]].any(axis=1)
        misfit[inside] |= ~near
    if misfit.any():
        motion, face = np.unravel_index(int(np.flatnonzero(misfit.reshape(-1))[0]), misfit.shape)
        count = int(misfit.any(axis=0).sum())
        point = tuple(round(float(value), 6) for value in centres[face])
        image = tuple(round(float(value), 6) for value in images[motion, face])
        wanted = ('a body of revolution about the axis through the centre (check axis and centre)' if rotating else
                  'a conductor that runs through the window along v, reaching the window sides it moves through')
        raise ValueError(f'{prefix} is not invariant under its {region.motion}: {count} of its {faces.size} boundary '
                         f'faces map more than about one element outside it, e.g. the face at {point} m '
                         f'{motions[motion]} goes to {image} m. The Eulerian form keeps the mesh still, so the field '
                         f'would see the conductor where it is not: it needs {wanted}')
