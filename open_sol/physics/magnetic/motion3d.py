"""Prescribed motion of conductors in magnetic_fields_transient_3d (Eulerian form): a moving region's conductor carries
J = sigma (E + v x B) with v(r) a prescribed rigid translation v0 or rotation omega a x (r - c) (a the unit axis through
c), never moved mesh. The step operator gains -C, C_ij = int sigma (v x curl W_j) . W_i dV (nonsymmetric: an LU
factor), the Lorentz totals carry the drag force / torque and the mechanical power P = int v . (J x B) dV (the work the
field does on the moving conductor; negative for a drag that the drive overcomes). Valid only where the conductor is
invariant under its own motion (a body of revolution spinning about its axis, a bar or plate translating along a
direction in which it and its conductivity do not change inside the window): the mesh never moves, so the material
the field sees stays where it is; refuse_variant_region checks this coarsely at the build (test motions of the
region's boundary, one element layer of tolerance; a rotating region's sigma / mu tensors). No upwinding: the element
Peclet number Pe = mu sigma |v| h / 2 (mu the initial permeability, h the longest edge, |v| the largest corner speed)
must stay <= max_peclet (Galerkin oscillates beyond 1). numpy only."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import FACES_3D, MU0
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
TENSOR_TOLERANCE = 1e-6        # relative misfit of a rotating region's sigma / mu from alpha I + beta a a^T


@dataclass(eq=False)
class MovingConductor3D:
    """A moving region: host bool window mask, motion 'translation' (velocity (3,) [m/s]) or 'rotation' (unit axis
    (3,) through centre (3,) [m] at speed [rpm], right-handed about +axis), max_peclet, check_invariance (False: a
    low-Rm snapshot of a non-invariant body, refuse_variant_region skipped). Build data: elements (its
    conducting elements), peclet (the largest element Peclet number); power [W]: int v . (J x B) dV of the drawn region
    at the latest step."""
    name: str
    mask: np.ndarray
    motion: str
    velocity: np.ndarray
    axis: np.ndarray
    centre: np.ndarray
    speed: float
    max_peclet: float
    check_invariance: bool = True
    elements: np.ndarray = None
    peclet: float = math.nan
    power: float = 0.0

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


def moving_conductor(name, mask, motion, velocity, axis, centre, speed, max_peclet, label,
                     check_invariance=True) -> MovingConductor3D:
    """MovingConductor3D with the argument checks (finite values, a nonzero axis, max_peclet > 0)."""
    if motion not in MOTIONS:
        raise ValueError(f"{label}: moving conductor '{name}': motion must be one of {MOTIONS}, got {motion!r}")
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
                             float(speed), float(max_peclet), bool(check_invariance))


def element_peclet(mesh, elements, region, permeability, sigma) -> np.ndarray:
    """(m,) Pe = mu0 mu_r sigma_max |v|_max h / 2 of elements: permeability (m,) relative (initial), sigma (m, 3), h
    the longest edge, |v|_max the largest corner speed (|v| is convex along an element: the corners bound it)."""
    corners = mesh.points[mesh.tets[np.asarray(elements, dtype=np.int64)]]   # (m, 4, 3)
    edges = corners[:, [1, 2, 3, 2, 3, 3], :] - corners[:, [0, 0, 0, 1, 1, 2], :]
    longest = np.sqrt(np.einsum('mec,mec->me', edges, edges).max(axis=1))
    speeds = np.linalg.norm(region.velocity_at(corners), axis=2).max(axis=1)
    return 0.5 * MU0 * permeability * sigma.max(axis=1) * speeds * longest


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
    rotating = region.motion == 'rotation'
    if (region.speed == 0.0) if rotating else not np.any(region.velocity):
        return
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
