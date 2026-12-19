"""Force / torque totals of a body from a volume force density (Lorentz J x B, the Maxwell-stress densities of
core.maxwell_stress, ...): net force F = int f dV and moment M = int r x f dV about the model origin, unfolded over the
model mirror planes the body reaches. One 3D formula for every layout: 2D totals are padded to 3D vectors first
(planar per unit depth: F = (F_x, F_y, 0), M = (0, 0, M_z); axisymmetric (r, z): the whole ring, F = (0, 0, F_z), M =
0 (the radial and hoop parts of a ring cancel; the (r, z) z axis is the 3D z axis)). The force density is a polar
vector whatever the plane's field parity (quadratic in the fields), so the image of a body under the reflection
x' = L x + t (L diagonal, t = 2 c e_axis for the plane at coordinate c) carries F' = L F and M' = det(L) L M + t x F';
a body reaching k planes joins its 2^k - 1 images (every subset of the reflections). Two planes normal to one axis
would repeat the body without end: refused. A body reaching the cuts of a rotational sector joins its copies
(sector_totals). Moment about a point p: moment_about (M - p x F, after unfolding).
body_totals is xp-generic (one host sync); the rest numpy."""
import itertools

import numpy as np

from .backend import array_module_of, to_host
from .constants import FACES_3D

FORCE_SUFFIXES = ('force_x', 'force_y', 'force_z', 'torque_x', 'torque_y', 'torque_z')   # scalar names per body
FORCE_SUFFIXES_2D = ('force_x', 'force_y', 'torque_z')                                  # planar: the non-zero ones
FORCE_SUFFIXES_AXISYMMETRIC = ('force_z',)                                              # (r, z): the axial force


def force_suffixes(dims, axisymmetric=False) -> tuple:
    """The FORCE_SUFFIXES a layout can make non-zero: 3D all six, 2D planar FORCE_SUFFIXES_2D, axisymmetric
    FORCE_SUFFIXES_AXISYMMETRIC."""
    if dims == 3 and not axisymmetric:
        return FORCE_SUFFIXES
    if dims == 2:
        return FORCE_SUFFIXES_AXISYMMETRIC if axisymmetric else FORCE_SUFFIXES_2D
    raise ValueError(f'force totals: {dims} dimensions{" (axisymmetric)" if axisymmetric else ""} have no force '
                     'suffixes')


def reached_planes(mirror_faces, touched, window, axisymmetric=False) -> list:
    """[(3D axis, coordinate)] of the model mirror planes (mirror_faces {face: sign}) among the outer faces `touched`;
    window: (x0, y0, z0, x1, y1, z1) [m] of the physical 3D window or (x0, y0, x1, y1) of a 2D one (axisymmetric: x =
    r, y = z, so a y plane is a 3D z plane; an r plane is refused: the axis is no mirror plane of totals and an r =
    const plane has no mirror image). ValueError for two planes normal to one axis."""
    dims = len(window) // 2
    if len(window) not in (4, 6):
        raise ValueError(f'force totals: the window needs 4 (2D) or 6 (3D) coordinates, got {len(window)}')
    if axisymmetric and dims != 2:
        raise ValueError('force totals: an axisymmetric window is 2D (r, z)')
    planes = []
    for face in FACES_3D[:2 * dims]:
        if face in mirror_faces and face in touched:
            axis = 'xyz'.index(face[0])
            coordinate = float(window[axis] if face.endswith('lo') else window[axis + dims])
            if axisymmetric:
                if axis == 0:
                    raise ValueError(f'force totals: the axisymmetric body reaches the mirror face {face} normal to r '
                                     '(no mirror plane of a ring total)')
                axis = 2
            planes.append((axis, coordinate))
    axes = [axis for axis, _ in planes]
    if len(set(axes)) != len(axes):
        raise ValueError(f"force totals: the body reaches both mirror planes normal to {'xyz'[axes[0]]} (an endless "
                         'row of images); keep one of them a plain boundary')
    return planes


def unfold_totals(force, moment, planes) -> tuple:
    """(F, M) (3,) float64 of a body and its images over `planes` (reached_planes); force / moment (3,) about the
    origin (2D: pad_totals_2d first)."""
    force = np.asarray(force, dtype=np.float64)
    moment = np.asarray(moment, dtype=np.float64)
    if force.shape != (3,) or moment.shape != (3,):
        raise ValueError(f'unfold_totals: force and moment must be 3-vectors (pad 2D totals with pad_totals_2d), got '
                         f'{force.shape} and {moment.shape}')
    total_force, total_moment = force.copy(), moment.copy()
    for count in range(1, len(planes) + 1):
        for subset in itertools.combinations(planes, count):
            reflection = np.ones(3)
            shift = np.zeros(3)
            for axis, coordinate in subset:
                reflection[axis] = -1.0
                shift[axis] = 2.0 * coordinate
            image_force = reflection * force
            total_force += image_force
            total_moment += float(np.prod(reflection)) * reflection * moment + np.cross(shift, image_force)
    return total_force, total_moment


def pad_totals_2d(force, torque, axisymmetric, ring_angle=None) -> tuple:
    """(F, M) (3,) float64 of 2D totals: planar force (F_x, F_y) [N/m] and torque M_z [N] about the origin ->
    ((F_x, F_y, 0), (0, 0, M_z)); axisymmetric force (F_r, F_z) of the drawn (r, z) section with ring-weighted volumes
    (the ring angle dropped) -> ((0, 0, ring_angle F_z), 0) (torque ignored; ring_angle required: core.metric.ring_angle
    / the solver's ring_angle)."""
    force = np.asarray(force, dtype=np.float64)
    if force.shape != (2,):
        raise ValueError(f'pad_totals_2d: force must have 2 components, got {force.shape}')
    if axisymmetric:
        if ring_angle is None:
            raise ValueError('pad_totals_2d: an axisymmetric total needs the ring angle (core.metric.ring_angle)')
        return np.array([0.0, 0.0, float(ring_angle) * force[1]]), np.zeros(3)
    return np.array([force[0], force[1], 0.0]), np.array([0.0, 0.0, float(torque)])


def body_totals(density, volume, centroids, mask=None, axisymmetric=False, ring_angle=None) -> tuple:
    """(F, M) (3,) host float64 about the origin (2D padded by pad_totals_2d) of a volume force density.
    density: d (2 or 3) components of the field shape (full grid or (n_elements,)) [N/m^3]; volume: item volumes
    broadcastable to it (axisymmetric: ring-weighted, the ring angle dropped: core.maxwell_stress StressFaces.items /
    grid_items); centroids: d item-centre coordinate arrays broadcastable to it [m]; mask: bool of the field shape (the
    body) or None (every item). One host sync."""
    d = len(density)
    if d not in (2, 3) or len(centroids) != d:
        raise ValueError(f'body_totals: 2 or 3 density components and as many centroid arrays needed, got {d} and '
                         f'{len(centroids)}')
    if axisymmetric and d != 2:
        raise ValueError('body_totals: an axisymmetric density has 2 (r, z) components')
    xp = array_module_of(density[0])
    if mask is not None and tuple(mask.shape) != tuple(density[0].shape):
        raise ValueError(f'body_totals: mask shape {mask.shape} != density shape {density[0].shape}')
    weight = volume if mask is None else xp.where(mask, volume, 0.0)

    def integral(values):
        return xp.sum(values * weight, dtype=np.float64)

    if axisymmetric:
        sums = [integral(density[0]), integral(density[1])]
    elif d == 2:
        x, y = centroids
        sums = [integral(density[0]), integral(density[1]), integral(x * density[1] - y * density[0])]
    else:
        x, y, z = centroids
        fx, fy, fz = density
        sums = [integral(fx), integral(fy), integral(fz),
                integral(y * fz - z * fy), integral(z * fx - x * fz), integral(x * fy - y * fx)]
    values = np.asarray(to_host(xp.stack(sums)), dtype=np.float64)
    if d == 2:
        return pad_totals_2d(values[:2], values[2] if not axisymmetric else 0.0, axisymmetric, ring_angle)
    return values[:3].copy(), values[3:].copy()


def force_and_moment(density, positions, weights) -> tuple:
    """(int f dV, int r x f dV) (3,) float64 of rule-point force densities f (m, q, 3) at positions (m, q, 3) with
    weights (m, q) (the rule weights times the element volumes)."""
    force = np.einsum('mqc,mq->c', density, weights)
    moment = np.einsum('mqc,mq->c', np.cross(positions, density), weights)
    return force, moment


def sector_totals(force, moment, centre, axis, copies) -> tuple:
    """(F, M) (3,) about the origin of a body joined with its copies - 1 images under the rotations by k 360 / copies
    deg about the axis (unit 3-vector) through centre (3,) (a rotational sector model; copies >= 2): the sum of the
    rotated vectors keeps copies x their axial parts, F = n (F . a) a and, about the centre, M_c = n (M_c . a) a.
    Unfold mirror planes first (a sector joins none)."""
    copies = int(copies)
    if copies < 2:
        raise ValueError(f'sector_totals: a rotational sector has >= 2 copies, got {copies}')
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if not norm > 0.0:
        raise ValueError('sector_totals: the rotation axis is a zero vector')
    axis = axis / norm
    centre = np.asarray(centre, dtype=np.float64)
    force = np.asarray(force, dtype=np.float64)
    about_centre = moment_about(force, moment, centre)
    total_force = copies * float(force @ axis) * axis
    total_moment = copies * float(about_centre @ axis) * axis + np.cross(centre, total_force)
    return total_force, total_moment


def moment_about(force, moment, point) -> np.ndarray:
    """(3,) moment about `point` (3,) [m] of totals (F, M) about the origin: M - p x F."""
    return np.asarray(moment, dtype=np.float64) - np.cross(np.asarray(point, dtype=np.float64),
                                                           np.asarray(force, dtype=np.float64))


def totals_scalars(name, force, moment, suffixes=FORCE_SUFFIXES) -> dict:
    """{<name>_<suffix>: value} of (F, M) (3,) for the `suffixes` (a subset of FORCE_SUFFIXES: force_suffixes)."""
    values = (*force, *moment)
    return {f'{name}_{suffix}': float(values[FORCE_SUFFIXES.index(suffix)]) for suffix in suffixes}
