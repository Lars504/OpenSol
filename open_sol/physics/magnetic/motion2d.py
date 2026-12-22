"""Prescribed motion of conductors in the 2D magnetic types on triangles (magnetic_fields_transient,
magnetic_fields_ac; Eulerian form, the 2D counterpart of motion3d): a moving region's conductor carries the
out-of-plane current J = sigma (E + (v x B) . e_out) with v an in-plane rigid translation (v_x, v_y) or a rotation
omega e_z x (r - c) about the z axis through c (planar), or an axial translation v_z (axisymmetric (r, z): a rotation
about the axis drives no azimuthal current: refused; a radial motion changes the body: refused, overridable as a
snapshot at the drawn radius). The mesh never moves.

Orientation: the out-of-plane unit vector is +z planar and +phi axisymmetric, and e_phi = -(e_r x e_z), so the motional
EMF of the solver's B (its curl operator) is e = s (v_x B_y - v_y B_x) with s = ORIENTATION[axisymmetric] (+1 planar,
-1 axisymmetric; planar e = -v . grad A_z, axisymmetric e = -v_z dA_phi/dz). The force density J x B is s J (-B_y,
B_x) in the drawn plane and the field's power on the conductor v . (J x B) = -J e. The weak form gains C A with C_ij =
-int sigma phi_i e(phi_j) dV (nonsymmetric: the transient step matrix real nonsymmetric, the AC operator complex
nonsymmetric; both factorise LU through RecycledFactor(symmetric=False)).

Energy (steady states): J e integrates to minus the ohmic loss of the motional currents, so the drive's power -int v .
(J x B) dV equals the loss, which every solver evaluates on the rule its C was assembled on (the transient bookkeeping
closes exactly only then: motion_block docstring).

Validity, as motion3d: the conductor must be invariant under its own motion (a disc or annulus spinning about its
centre, a strip translating along its length through the window) - refuse_variant_region checks it coarsely
(motion3d's test motions, one element layer of tolerance); the element Peclet number Pe = mu sigma |v| h / 2 must stay
<= max_peclet unless the region has stabilization 'streamline' (motion3d's first-order artificial reluctivity N =
nu_a (|v|^2 I - v v^T) / |v|_max^2 on B, here exactly the streamline diffusion nu_a (d A / d s)^2 along v; its weight
motion3d.upwind_weight is shared). numpy only."""
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.body_totals import force_suffixes, pad_totals_2d, reached_planes, totals_scalars, unfold_totals
from ...core.constants import MU0
from ...core.model_check import model_check_of
from ...fem.assembly import scatter_local
from ...fem.magnetostatics import CurlBlock, curl_tangent_blocks
from .motion3d import (INVARIANCE_ANGLES, INVARIANCE_SHIFTS, PARALLEL_TOLERANCE, RPM, STABILIZATIONS,
                       TENSOR_TOLERANCE, upwind_weight)

MOTIONS = ('translation', 'rotation')
ORIENTATION = {False: 1.0, True: -1.0}   # sign of the motional EMF / force of the solver's B (module header)
_FACES_2D = ('x_lo', 'x_hi', 'y_lo', 'y_hi')


@dataclass(eq=False)
class MovingConductor2D:
    """A moving region of a 2D magnetic solver: host bool mask per mesh element, motion 'translation' (velocity (2,)
    [m/s], axisymmetric (0, v_z)) or 'rotation' about the z axis through centre (2,) [m] at speed [rpm]
    (counter-clockwise for speed > 0, planar only), max_peclet, check_invariance (False: a low-Rm snapshot of a
    non-invariant body), stabilization 'none' / 'streamline'. Build data: elements (its mesh elements), peclet
    (largest element Peclet number), touched (the window sides it has an edge on). Latest results (the solver's, drawn window x depth, not unfolded; a phasor solver
    stores time averages): power [W] int v . (J x B) dV, loss [W] int J^2 / sigma dV, force (2,) [N] (planar F_x, F_y;
    axisymmetric F_r, F_z of the whole ring), torque [N m] about the origin (planar), work [J] cumulative power x dt
    (time stepping only)."""
    name: str
    mask: np.ndarray
    motion: str
    velocity: np.ndarray
    centre: np.ndarray
    speed: float
    max_peclet: float
    check_invariance: bool = True
    stabilization: str = 'none'
    radial: bool = False             # axisymmetric with v_r != 0 (bind_region: refused, overridable)
    elements: np.ndarray = None
    peclet: float = math.nan
    touched: frozenset = frozenset()
    power: float = 0.0
    loss: float = 0.0
    force: np.ndarray = field(default_factory=lambda: np.zeros(2))
    torque: float = 0.0
    work: float = 0.0

    @property
    def omega(self) -> float:
        """Angular speed [rad/s] (0 for a translation)."""
        return self.speed * RPM if self.motion == 'rotation' else 0.0

    @property
    def still(self) -> bool:
        """No motion (speed 0 or v = 0): no motion term, no invariance / Peclet check; its loss, force and torque still
        come from its eddy currents (still_parts)."""
        return self.omega == 0.0 if self.motion == 'rotation' else not np.any(self.velocity)

    def velocity_at(self, points) -> np.ndarray:
        """v (..., 2) [m/s] at in-plane points (..., 2) [m]."""
        points = np.asarray(points, dtype=np.float64)
        if self.motion == 'translation':
            return np.broadcast_to(self.velocity, points.shape)
        relative = points - self.centre
        return self.omega * np.stack((-relative[..., 1], relative[..., 0]), axis=-1)

    def axis_torque(self) -> float:
        """Torque [N m] about the rotation centre of the latest results (planar): torque - (c x F)_z."""
        return float(self.torque - (self.centre[0] * self.force[1] - self.centre[1] * self.force[0]))

    def clear_outputs(self) -> None:
        """Zero the per-step results (power, loss, force, torque); the cumulative work stays."""
        self.power = self.loss = self.torque = 0.0
        self.force = np.zeros(2)

    def clear(self) -> None:
        """Zero every result, the cumulative work included (a solver reset)."""
        self.clear_outputs()
        self.work = 0.0


def moving_conductor_2d(name, mask, motion, velocity, centre, speed, max_peclet, label, axisymmetric,
                        check_invariance=True, stabilization='none', dynamics='prescribed') -> MovingConductor2D:
    """MovingConductor2D after the argument checks (ValueError): a known motion and stabilization, finite values,
    max_peclet > 0, dynamics 'prescribed' (an equation of motion is not built in 2D), axisymmetric no rotation (a
    radial translation: bind_region)."""
    prefix = f"{label}: moving conductor '{name}'"
    if dynamics != 'prescribed':
        raise ValueError(f"{prefix}: dynamics {dynamics!r} is not built in 2D (prescribed speed only; the equation of "
                         'motion of a moving conductor exists in magnetic_fields_transient_3d, of a rotor in the '
                         "moving_band feature)")
    if motion not in MOTIONS:
        raise ValueError(f'{prefix}: motion must be one of {MOTIONS}, got {motion!r}')
    if stabilization not in STABILIZATIONS:
        raise ValueError(f'{prefix}: stabilization must be one of {STABILIZATIONS}, got {stabilization!r}')
    velocity = np.asarray(velocity, dtype=np.float64).reshape(2)
    centre = np.asarray(centre, dtype=np.float64).reshape(2)
    if not (np.isfinite(velocity).all() and np.isfinite(centre).all() and math.isfinite(speed)):
        raise ValueError(f'{prefix}: velocity, centre and speed must be finite')
    if not (math.isfinite(max_peclet) and max_peclet > 0.0):
        raise ValueError(f'{prefix}: max_peclet must be finite and > 0, got {max_peclet}')
    if axisymmetric and motion == 'rotation':
        raise ValueError(f'{prefix}: a rotation about the symmetry axis drives no azimuthal current (v x B lies in '
                         'the r-z plane: the radial currents of a Faraday disc need an electric potential this '
                         "formulation does not solve), and no other rotation is axisymmetric: use geometry 'planar' "
                         'or an axial translation')
    return MovingConductor2D(name, np.asarray(mask, dtype=bool), motion, velocity, centre, float(speed),
                             float(max_peclet), bool(check_invariance), stabilization,
                             radial=bool(axisymmetric) and motion == 'translation' and velocity[0] != 0.0)


def radial_motion_refusal(velocity_r) -> tuple:
    """(message, consequence) of the overridable refusal (core.model_check) of an axisymmetric conductor moving
    radially: validation and bind_region."""
    return (f'an axisymmetric conductor moving radially (velocity_x = v_r = {velocity_r:g} m/s) changes its own '
            'radius: only an axial translation (velocity_y = v_z) is axisymmetric (check_invariance refuses it too)',
            'the motional currents are those of a snapshot at the drawn radius: the ring neither moves nor changes '
            'size, so only the moment it passes that radius is described')


def element_peclet(mesh, elements, region, permeability, sigma) -> np.ndarray:
    """(m,) Pe = mu0 mu_r sigma |v|_max h / 2 of triangles `elements`: permeability (m,) relative (initial, the
    larger axis), sigma (m,), h the longest edge, |v|_max the largest corner speed (|v| is convex along an element)."""
    corners = mesh.points[mesh.triangles[np.asarray(elements, dtype=np.int64)]]   # (m, 3, 2)
    edges = corners[:, [1, 2, 0], :] - corners
    longest = np.sqrt(np.einsum('mec,mec->me', edges, edges).max(axis=1))
    return 0.5 * MU0 * permeability * sigma * corner_speeds(mesh, elements, region) * longest


def corner_speeds(mesh, elements, region) -> np.ndarray:
    """(m,) largest |v| over the corners of triangles `elements`."""
    corners = mesh.points[mesh.triangles[np.asarray(elements, dtype=np.int64)]]
    return np.linalg.norm(region.velocity_at(corners), axis=2).max(axis=1)


def motional_emf(block, region, axisymmetric) -> np.ndarray:
    """(m, q, n) e of each basis function at the block's rule points: s (v_x B_y - v_y B_x) of its B (block.operator),
    v of `region` at block.points (module header: s = ORIENTATION)."""
    velocity = region.velocity_at(block.points)   # (m, q, 2)
    operator = block.operator                     # (m, q, 2, n)
    return ORIENTATION[bool(axisymmetric)] * (velocity[..., 0, None] * operator[..., 1, :]
                                              - velocity[..., 1, None] * operator[..., 0, :])


def motion_block(block, sigma, emf) -> np.ndarray:
    """(m, n, n) element blocks C_e[i, j] = -int sigma phi_i e(phi_j) dV on the block's rule (sigma (m,) per element,
    emf from motional_emf). Evaluate J, the loss and the power on the same rule: then dt rate . C A = -dt int sigma
    rate e dV exactly, which closes the transient energy bookkeeping."""
    return -np.einsum('mq,qi,mqj->mij', block.weights * sigma[:, None], block.basis, emf, optimize=True)


def streamline_block(mesh, block, region, permeability, sigma) -> np.ndarray:
    """(m, n, n) blocks int Q^T N Q dV of the artificial streamline reluctivity N = nu_a (|v|^2 I - v v^T) /
    |v|_max^2 per rule point, nu_a = upwind_weight(Pe) Pe / (mu0 mu_r) per element (element_peclet; permeability,
    sigma (m,)); zero where the region stands still. Symmetric (its work is numerical dissipation, not physics)."""
    peclet = element_peclet(mesh, block.elements, region, permeability, sigma)
    reluctivity = upwind_weight(peclet) * peclet / (MU0 * permeability)
    fastest = corner_speeds(mesh, block.elements, region) ** 2
    scale = np.where(fastest > 0.0, reluctivity / np.where(fastest > 0.0, fastest, 1.0), 0.0)
    velocity = region.velocity_at(block.points)   # (m, q, 2)
    tensor = np.empty(velocity.shape[:2] + (2, 2))
    tensor[..., 0, 0] = velocity[..., 1] ** 2       # |v|^2 - v_x^2
    tensor[..., 1, 1] = velocity[..., 0] ** 2
    tensor[..., 0, 1] = tensor[..., 1, 0] = -velocity[..., 0] * velocity[..., 1]
    tensor *= scale[:, None, None, None]
    return curl_tangent_blocks([block], [tensor])[0]


def sub_block(block, rows) -> CurlBlock:
    """The CurlBlock of `rows` (int positions or a bool mask over the block's elements)."""
    return CurlBlock(block.elements[rows], block.element_dofs[rows], block.weights[rows], block.points[rows],
                     block.basis, block.operator[rows])


def region_totals(block, current, flux, region, axisymmetric, phasor=False) -> tuple:
    """(power, force (2,), torque about the origin (planar)) per depth (per radian axisymmetric) of a region's
    elements from rule-point J (m, q) and B (m, q, 2) on `block` (the C rule): f = s J (-B_y, B_x), power = int v . f
    dV (= -int J e dV). phasor: complex peak phasors, time averages 0.5 Re(a b*). The loss: motion_loss."""
    orientation = ORIENTATION[bool(axisymmetric)]

    def product(first, second):
        return 0.5 * np.real(first * np.conj(second)) if phasor else first * second

    weights = block.weights
    force_x = orientation * product(current, -flux[..., 1])
    force_y = orientation * product(current, flux[..., 0])
    velocity = region.velocity_at(block.points)
    power = float(np.einsum('mq,mq->', weights, velocity[..., 0] * force_x + velocity[..., 1] * force_y))
    force = np.array([np.einsum('mq,mq->', weights, force_x), np.einsum('mq,mq->', weights, force_y)])
    torque = float(np.einsum('mq,mq->', weights, block.points[..., 0] * force_y - block.points[..., 1] * force_x))
    return power, force, torque


def motion_loss(block, current, sigma, phasor=False) -> float:
    """int J^2 / sigma dV (phasor: 0.5 int |J|^2 / sigma dV) per depth of rule-point J (m, q), sigma (m,) > 0."""
    squared = 0.5 * np.abs(current) ** 2 if phasor else current * current
    return float(np.einsum('mq,mq->', block.weights, squared / sigma[:, None]))


def refuse_mirror_misfit(region, reached, label) -> None:
    """ValueError when the region reaches a model mirror plane (reached: window sides) its motion does not map onto
    itself: a translation needs v parallel to the plane; a rotation about z never fits (z lies in every 2D plane: the
    image would spin the other way). A region off the planes has a separate image moving with the mirrored motion."""
    for face in _FACES_2D:
        if face not in reached or region.still:
            continue
        if region.motion == 'rotation':
            raise ValueError(f"{label}: moving conductor '{region.name}' reaches the model mirror plane {face}: the "
                             'image of a rotation about z turns the other way (keep the region off the plane or '
                             'model the whole body)')
        axis = 'xy'.index(face[0])
        if abs(region.velocity[axis]) > PARALLEL_TOLERANCE * float(np.linalg.norm(region.velocity)):
            raise ValueError(f"{label}: moving conductor '{region.name}' reaches the model mirror plane {face}, where "
                             'its image would not move with it: it needs a velocity parallel to the plane (or keep the '
                             'region off the plane)')


def _interface_edges(mesh, window, member) -> np.ndarray:
    """Mesh edges between a window element in `member` and a window element outside it."""
    pairs = mesh.edge_elements.astype(np.int64)
    both = (pairs >= 0).all(axis=1)
    pairs, edges = pairs[both], np.flatnonzero(both)
    inside = member[pairs]
    return edges[window[pairs].all(axis=1) & (inside[:, 0] != inside[:, 1])]


def refuse_variant_region(domain, region, elements, touched, permeability, label) -> None:
    """ValueError when the region is visibly not invariant under its motion (motion3d.refuse_variant_region in 2D; a
    still region is not checked): the midpoints of its interface edges (window-side edges excluded), moved by the test
    rotations INVARIANCE_ANGLES about the centre or shifts INVARIANCE_SHIFTS x its extent along v, must land in a window
    triangle with a node of the region (one element layer of tolerance) or leave the window, beyond the edge length,
    only through window sides the region reaches (touched). A rotating region's in-plane permeability (rows, 2) of its
    linear / J_s elements must be isotropic (mu_dc_xx = mu_dc_yy within TENSOR_TOLERANCE). elements: its window
    elements. The distribution of sigma / mu inside the region is not checked."""
    if region.still:
        return
    rotating = region.motion == 'rotation'
    prefix = f"{label}: moving conductor '{region.name}'"
    permeability = np.asarray(permeability, dtype=np.float64).reshape(-1, 2)
    if rotating and permeability.size:
        misfit = np.abs(permeability[:, 0] - permeability[:, 1]) / permeability.max(axis=1)
        if (misfit > TENSOR_TOLERANCE).any():
            raise ValueError(f'{prefix}: its mu_dc_xx and mu_dc_yy differ, so its permeability would turn with the '
                             'conductor: make it isotropic in the plane')
    mesh = domain.mesh
    window = np.asarray(mesh.pml_faces == 0, dtype=bool)
    edges = _interface_edges(mesh, window, np.asarray(region.mask, dtype=bool) & window)
    if edges.size == 0:
        return
    ends = mesh.points[mesh.edges[edges]]                     # (f, 2, 2)
    centres = ends.mean(axis=1)
    sizes = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    region_nodes = np.zeros(mesh.n_points, dtype=bool)
    region_nodes[mesh.triangles[elements]] = True
    if rotating:
        relative = centres - region.centre
        images = np.stack([region.centre + np.stack((relative[:, 0] * math.cos(angle) - relative[:, 1]
                                                     * math.sin(angle), relative[:, 0] * math.sin(angle)
                                                     + relative[:, 1] * math.cos(angle)), axis=1)
                           for angle in INVARIANCE_ANGLES])
        motions = [f'rotated by {angle:g} rad about the centre' for angle in INVARIANCE_ANGLES]
    else:
        direction = region.velocity / float(np.linalg.norm(region.velocity))
        extent = float(np.ptp(mesh.points[region_nodes] @ direction))
        shifts = np.asarray(INVARIANCE_SHIFTS) * extent
        images = centres[None] + shifts[:, None, None] * direction
        motions = [f'shifted by {shift:.3g} m along v' for shift in shifts]
    lower = np.asarray(mesh.window[:2], dtype=np.float64)
    upper = np.asarray(mesh.window[2:], dtype=np.float64)
    slack = sizes[None, :, None]
    allowed = np.zeros((2, 2), dtype=bool)                    # [axis, upper side]: the region runs on there
    for face in _FACES_2D:
        allowed['xy'.index(face[0]), int(face.endswith('hi'))] = face in touched
    exits = np.stack([images < lower - slack, images > upper + slack], axis=-1)   # (k, f, 2, 2)
    misfit = (exits & ~allowed).any(axis=(2, 3))
    inside = ((images >= lower) & (images <= upper)).all(axis=2)
    if inside.any():
        found = domain.point_locator().locate(images[inside]).element
        near = found >= 0
        near[near] = region_nodes[mesh.triangles[found[near]]].any(axis=1)
        misfit[inside] |= ~near
    if misfit.any():
        motion, edge = np.unravel_index(int(np.flatnonzero(misfit.reshape(-1))[0]), misfit.shape)
        count = int(misfit.any(axis=0).sum())
        point = tuple(round(float(value), 6) for value in centres[edge])
        image = tuple(round(float(value), 6) for value in images[motion, edge])
        wanted = ('a disc or annulus centred on the rotation centre (check centre_x / centre_y)' if rotating else
                  'a conductor that runs through the window along v, reaching the window sides it moves through')
        raise ValueError(f'{prefix} is not invariant under its {region.motion}: {count} of its {edges.size} boundary '
                         f'edges map more than about one element outside it, e.g. the edge at {point} m '
                         f'{motions[motion]} goes to {image} m. The Eulerian form keeps the mesh still, so the field '
                         f'would see the conductor where it is not: it needs {wanted}')


def touched_sides(mesh, mask) -> frozenset:
    """Window sides (x_lo, x_hi, y_lo, y_hi) a mesh edge of a masked element lies on."""
    corners = mesh.points[mesh.triangles[np.flatnonzero(mask)]]   # (m, 3, 2)
    window = np.asarray(mesh.window, dtype=np.float64)
    tolerance = 1e-9 * float(max(window[2] - window[0], window[3] - window[1]))
    touched = set()
    for face in _FACES_2D:
        axis = 'xy'.index(face[0])
        on = np.abs(corners[..., axis] - window[axis + 2 if face.endswith('hi') else axis]) <= tolerance
        if (on & np.roll(on, -1, axis=1)).any():
            touched.add(face)
    return frozenset(touched)


def bind_region(region, domain, solved, sigma, permeability, tensor, claims, mirror_faces, label, warnings) -> None:
    """A moving region's build checks (ValueError) and data (region.elements, peclet, touched): it lies on the solved
    elements (solved: host bool per mesh element; not in a moving band annulus, an impedance-boundary conductor or an
    infinite-element layer), overlaps none of `claims` [(what, host bool mask)], conducts in every element (sigma
    (n_elements,) the eddy conductivity: 0 in windings and laminated cores), keeps its largest element Peclet number
    (permeability (n_elements,) the initial relative mu) <= max_peclet (above: a ValueError without stabilization, a
    warning appended to `warnings` with 'streamline'), fits the model mirror planes it reaches (refuse_mirror_misfit)
    and, with check_invariance, is invariant under its motion (refuse_variant_region; tensor (n_elements, 2) the
    mu_dc axes of the elements whose isotropy a rotation needs, NaN elsewhere)."""
    prefix = f"{label}: moving conductor '{region.name}'"
    if region.radial:
        message, consequence = radial_motion_refusal(region.velocity[0])
        model_check_of(domain).refuse(f'{prefix}: {message}', consequence, key=f'{prefix}: radial motion')
    mask = np.asarray(region.mask, dtype=bool)
    if (mask & ~solved).any():
        raise ValueError(f'{prefix} reaches elements outside the solve (a moving band annulus, an impedance-boundary '
                         'conductor or an infinite-element layer): keep it on the solved field elements')
    for what, other in claims:
        if (mask & other).any():
            raise ValueError(f'{prefix} overlaps {what}')
    elements = np.flatnonzero(mask)
    if not (sigma[elements] > 0.0).all():
        raise ValueError(f'{prefix} has elements without sigma_dc > 0 (or in a coil winding / laminated core): select '
                         'only the conductor')
    region.elements = elements
    region.touched = touched_sides(domain.mesh, mask)
    region.peclet = 0.0 if region.still else float(element_peclet(domain.mesh, elements, region,
                                                                   permeability[elements], sigma[elements]).max())
    if region.peclet > region.max_peclet:
        if region.stabilization == 'none':
            raise ValueError(f'{prefix}: the element Peclet number mu sigma |v| h / 2 reaches {region.peclet:.3g} > '
                             f'max_peclet {region.max_peclet:g} (the Galerkin motion term oscillates there): refine '
                             "the mesh in the region, lower the speed, set stabilization 'streamline' or raise "
                             'max_peclet knowingly')
        warnings.append(f'{prefix}: the element Peclet number reaches {region.peclet:.3g} > max_peclet '
                        f'{region.max_peclet:g}: the streamline term changes the answer there by O(h) (first-order '
                        'upwinding); refine the mesh in the region for accuracy')
    refuse_mirror_misfit(region, region.touched & set(mirror_faces), label)
    if region.check_invariance:
        rows = np.asarray(tensor, dtype=np.float64)[elements]
        refuse_variant_region(domain, region, elements, region.touched, rows[np.isfinite(rows).all(axis=1)], label)


@dataclass(frozen=True, eq=False)
class MotionPart:
    """One CurlBlock chunk of a moving region at its rule: the region, the index of the solver block it came from and
    its rows there (positions), the sub-block, sigma (m,), the motional EMF per basis function emf (m, q, n)
    (motional_emf), the element blocks of C (coupling, (m, n, n): motion_block) and of the streamline term (upwind,
    (m, n, n), None without stabilization). A still region's part (still_parts) has emf, coupling and upwind None:
    it only feeds record_outputs, never the operator (blocks raises)."""
    region: MovingConductor2D
    index: int
    rows: np.ndarray
    block: CurlBlock
    sigma: np.ndarray
    emf: np.ndarray | None
    coupling: np.ndarray | None
    upwind: np.ndarray | None

    @property
    def blocks(self) -> np.ndarray:
        """(m, n, n) C plus the streamline blocks: the part's operator (ValueError for a still region's part)."""
        if self.coupling is None:
            raise ValueError(f"moving conductor '{self.region.name}' stands still: its part has no motion term "
                             '(still_parts feeds record_outputs only)')
        return self.coupling if self.upwind is None else self.coupling + self.upwind


def _region_chunks(region, blocks):
    """(index, rows, sub-block) of each solver CurlBlock the region has elements in."""
    for index, block in enumerate(blocks):
        rows = np.flatnonzero(region.mask[block.elements])
        if rows.size:
            yield index, rows, sub_block(block, rows)


def motion_terms(regions, blocks, mesh, sigma, permeability, axisymmetric) -> list:
    """[MotionPart] of the moving regions (bind_region done; still ones skipped: still_parts) over the solver's
    CurlBlocks `blocks` (each region's rows of each block); sigma, permeability (n_elements,) as bind_region's."""
    parts = []
    for region in regions:
        if region.still:
            continue
        for index, rows, part in _region_chunks(region, blocks):
            conductivity = sigma[part.elements]
            emf = motional_emf(part, region, axisymmetric)
            upwind = (streamline_block(mesh, part, region, permeability[part.elements], conductivity)
                      if region.stabilization == 'streamline' else None)
            parts.append(MotionPart(region, index, rows, part, conductivity, emf,
                                    motion_block(part, conductivity, emf), upwind))
    return parts


def still_parts(regions, blocks, sigma) -> list:
    """[MotionPart] of the still regions (speed 0 or v = 0; bind_region done) over the solver's CurlBlocks `blocks`
    with emf, coupling and upwind None: nothing joins the operator (no motion term, the factor may stay symmetric),
    yet record_outputs gives them the loss, force and torque of J = sigma E (a locked rotor carries real eddy
    currents; the power v . (J x B) is 0). sigma (n_elements,) as bind_region's."""
    return [MotionPart(region, index, rows, part, sigma[part.elements], None, None, None)
            for region in regions if region.still for index, rows, part in _region_chunks(region, blocks)]


def part_forces(parts, potential, n_dofs) -> tuple:
    """((n_dofs,) C A, (n_dofs,) K_upwind A) of dof values `potential` (real or complex) over the parts."""
    coupling = np.zeros(n_dofs, dtype=np.result_type(potential, np.float64))
    upwind = np.zeros_like(coupling)
    for part in parts:
        local = potential[part.block.element_dofs]
        coupling += scatter_local(n_dofs, part.block.element_dofs, np.einsum('mij,mj->mi', part.coupling, local))
        if part.upwind is not None:
            upwind += scatter_local(n_dofs, part.block.element_dofs, np.einsum('mij,mj->mi', part.upwind, local))
    return coupling, upwind


def record_outputs(parts, potential, fields, axisymmetric, depth, phasor=False) -> list:
    """Each region's power, loss, force and torque (x depth: the thickness planar, 2 pi axisymmetric) from dof values
    `potential` and the lab-frame E at each part's rule points (fields: (m, q) per part; the solver's -dA/dt or -j
    omega A). A still region's parts (still_parts) take e = 0: J = sigma E, its loss, force and torque those of the
    eddy currents, its power 0 (v = 0). Returns per part (J, e) at its points: J = sigma (E + e) and the motional EMF
    e (zeros on a still part). Only the regions of `parts` are cleared (clear_outputs)."""
    for region in {id(part.region): part.region for part in parts}.values():
        region.clear_outputs()   # never clear(): the transient solver accumulates work across steps
    out = []
    for part, field_E in zip(parts, fields):
        local = potential[part.block.element_dofs]
        emf = (np.zeros(np.shape(field_E), dtype=np.result_type(potential, np.float64)) if part.emf is None
               else np.einsum('mqn,mn->mq', part.emf, local))
        flux = np.einsum('mqcn,mn->mqc', part.block.operator, local)
        current = part.sigma[:, None] * (field_E + emf)
        power, force, torque = region_totals(part.block, current, flux, part.region, axisymmetric, phasor)
        region = part.region
        region.power += depth * power
        region.loss += depth * motion_loss(part.block, current, part.sigma, phasor)
        region.force = region.force + depth * force
        region.torque += depth * torque
        out.append((current, emf))
    return out


def region_scalars(regions, mirror_faces, window, axisymmetric, work=False) -> dict:
    """Per moving region <name>_power [W] (int v . (J x B) dV: the field's work rate on the conductor, < 0 for a
    brake), _loss [W] (int J^2 / sigma dV), the force / torque suffixes of the layout (core.body_totals.force_suffixes)
    and, for a rotation, _axis_torque [N m] about its centre; work: also _work [J] (the cumulative power x dt). Each
    with its joined mirror images (the model mirror planes the region reaches: x 2 each, the force unfolded); planar per
    the thickness, axisymmetric whole rings."""
    values = {}
    for region in regions:
        planes = reached_planes(mirror_faces, region.touched, window, axisymmetric) if mirror_faces else []
        copies = 2.0 ** len(planes)
        values[f'{region.name}_power'] = copies * region.power
        values[f'{region.name}_loss'] = copies * region.loss
        force, moment = unfold_totals(*pad_totals_2d(region.force, region.torque, axisymmetric, ring_angle=1.0),
                                      planes)
        values.update(totals_scalars(region.name, force, moment, force_suffixes(2, axisymmetric)))
        if region.motion == 'rotation':
            values[f'{region.name}_axis_torque'] = region.axis_torque()   # (a rotation reaches no plane)
        if work:
            values[f'{region.name}_work'] = copies * region.work
    return values


def region_scalar_names(name, motion, axisymmetric, work=False) -> list:
    """The scalar names region_scalars gives a moving region (the definitions' output lists)."""
    names = [f'{name}_power', f'{name}_loss'] + [f'{name}_{suffix}' for suffix in force_suffixes(2, axisymmetric)]
    if motion == 'rotation':
        names.append(f'{name}_axis_torque')
    if work:
        names.append(f'{name}_work')
    return names
