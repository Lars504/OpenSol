"""Self-tests of the far field in a layer stack (layered_far_field3d, layered_near_to_far3d, layered_fem_far_field3d):
analytic dipole currents against closed forms (Fresnel / Airy coefficients of open_sol.thin_film.analytic, the emitted
power from the Green's function), the separable FDTD path against the old transform and the point path, the reading of
the background stack, and one small em_fdtd_3d model on the cpu backend."""
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import C0, ETA0
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

_WAVELENGTH = 1.55e-6
_OMEGA = 2.0 * math.pi * C0 / _WAVELENGTH
_K0 = _OMEGA / C0
_MOMENT = 1e-12                    # I l [A m]
# tolerances below are reasoned, not calibrated (no run yet): quadrature and round-off of double precision sums
_ROUND_OFF = 1e-10                 # two orders of the same sums
_CURRENT_BOX = 0.15e-6             # m half side of the box around a dipole
_BOX_NODES = 16                    # Gauss nodes per side: ~(1 + sqrt 2)^-32 = 1e-12 of a pole one half side away
_FIELD_RTOL = 1e-7                 # far field of the box currents vs the closed form / max
_NULL_RTOL = 1e-7                  # radiation of a source-free field through a closed box / the size of its terms
_ENERGY_RTOL = 1e-5                # half-space powers (Gauss) vs the Green's function integral
_PLANE_RTOL = 1e-3                 # beam through a finite plane vs the closed form / peak: tail ~1e-6, paraxial angles
# ---- FDTD model ----
_PHYSICS_NAME = 'em'
_PHYSICS_TYPE = 'em_fdtd_3d'       # literal (selftests never import the definition)
_CELL = 40e-9                      # m: 25 cells per vacuum wavelength, 17 in the glass
_SIZE = 1.2e-6                     # m cube, 30 cells
_GLASS_EPS = 2.25
_GLASS_TOP = 0.6e-6                # m: edge 15
_DIPOLE = (0.62e-6, 0.62e-6, 0.76e-6)   # m: a z dipole sits on an x / y cell centre and a z edge
_MODEL_BAND = {'wavelength_start': 1.0e-6, 'wavelength_stop': 1.0e-6, 'n_wavelengths': 1}
_MODEL_RTOL = 0.1                  # half-space powers; the vacuum dipole of the same grid is good to 0.05


# ---- closed forms ----
def medium_dipole_fields(points, source, moment, omega, eps):
    """(E, H) complex (p, 3) of a current element moment (3,) [A m] at source (3,) (complex allowed: a beam) in a
    medium of complex eps_r: E = -j k eta e^{-jkR} / (4 pi R) [m (1 + a + a^2) - n (n.m) (1 + 3 a + 3 a^2)], H = j k
    e^{-jkR} / (4 pi R) (1 + a) m x n, a = 1 / (j k R)."""
    index = np.sqrt(complex(eps))
    index = -index if index.imag > 0.0 else index
    k, eta = omega / C0 * index, float(ETA0) / index
    offsets = np.asarray(points) - np.asarray(source)
    r = np.sqrt(np.sum(offsets * offsets, axis=1) + 0j)[:, None]
    n, a = offsets / r, 1.0 / (1j * k * r)
    moment = np.asarray(moment, dtype=np.complex128)
    along = (n @ moment)[:, None]
    wave = np.exp(-1j * k * r) / (4.0 * math.pi * r)
    e_field = -1j * k * eta * wave * (moment * (1.0 + a + a ** 2) - n * along * (1.0 + 3.0 * a + 3.0 * a ** 2))
    return e_field, 1j * k * wave * (1.0 + a) * np.cross(np.broadcast_to(moment, n.shape), n)


def film_dipole_far_field(directions, moment, source, thickness, indices, omega):
    """Complex (n, 3) r E_far of a current element (3,) [A m] at `source` (z in [0, thickness], complex allowed) in a
    film on z = 0 .. thickness between half spaces: indices (below, film, above), n - j k. Airy sum of the two
    interfaces with thin_film.analytic coefficients; the lower half space by turning the stack over (z -> -z)."""
    from ...thin_film.analytic import interface, normal_index
    directions = np.asarray(directions, dtype=np.float64)
    moment, source = np.asarray(moment, dtype=np.complex128), np.asarray(source, dtype=np.complex128)
    field = np.zeros(directions.shape, dtype=np.complex128)
    turn = np.array([1.0, 1.0, -1.0])
    for up in (True, False):
        rows = np.flatnonzero((directions[:, 2] >= 0.0) == up)
        if not rows.size:
            continue
        wanted, m, position, (below, film, above) = directions[rows], moment, source, indices
        shift = 1.0
        if not up:   # turned about z = 0, then lifted by the thickness: phase of the shift
            wanted, m, (below, film, above) = wanted * turn, moment * turn, indices[::-1]
            position = source * turn + np.array([0.0, 0.0, thickness])
            shift = np.exp(-1j * omega / C0 * above * wanted[:, 2] * thickness)
        k0, cosine, sine = omega / C0, wanted[:, 2], np.hypot(wanted[:, 0], wanted[:, 1])
        cos_phi = np.where(sine > 1e-12, wanted[:, 0] / np.maximum(sine, 1e-12), 1.0)
        sin_phi = np.where(sine > 1e-12, wanted[:, 1] / np.maximum(sine, 1e-12), 0.0)
        beta = above * sine
        kz, kappa, eps = k0 * normal_index(film, beta), k0 * beta, complex(film) ** 2
        top, bottom, entry = interface(film, above, beta), interface(film, below, beta), interface(above, film, beta)
        incident = np.exp(1j * k0 * above * cosine * thickness)
        values = {}
        for name, transmission in (('s', entry['t_s']), ('p', entry['t_p'] * film / above)):
            r_top, r_bottom = top[f'r_{name}'], bottom[f'r_{name}']
            amplitude = incident * transmission / (1.0 - r_top * r_bottom * np.exp(-2j * kz * thickness))
            falling = np.exp(-1j * kz * (thickness - position[2]))
            rising = r_bottom * np.exp(-1j * kz * (thickness + position[2]))
            values[name] = amplitude * (falling + rising), amplitude * 1j * kz * (falling - rising)
        eta = float(ETA0) / above
        prefactor = -1j * k0 * above * eta / (4.0 * math.pi) * shift
        prefactor = prefactor * np.exp(1j * k0 * above * (wanted[:, 0] * position[0] + wanted[:, 1] * position[1]))
        e_phi = prefactor * values['s'][0] * (cos_phi * m[1] - sin_phi * m[0])
        omega_eps = k0 / float(ETA0) * eps
        e_t = -1j * values['p'][1] / (eta * omega_eps)
        e_z = -kappa * values['p'][0] / (eta * omega_eps)
        e_theta = prefactor * (e_t * (cos_phi * m[0] + sin_phi * m[1]) + e_z * m[2])
        part = np.stack([e_theta * cosine * cos_phi - e_phi * sin_phi, e_theta * cosine * sin_phi + e_phi * cos_phi,
                         -e_theta * sine], axis=1)
        field[rows] = part if up else part * turn
    return field


def _clustered_nodes(low, high, count):
    """Gauss nodes and weights on [low, high] clustered at both ends (x = low + span sin^2): square-root ends."""
    nodes, weights = np.polynomial.legendre.leggauss(count)
    angle = 0.25 * math.pi * (nodes + 1.0)
    span = high - low
    return low + span * np.sin(angle) ** 2, weights * 0.25 * math.pi * span * np.sin(2.0 * angle)


def interface_power_ratio(index_above, index_below, height, vertical, wavelength):
    """P / P_0 of a dipole at `height` above the interface of two lossless half spaces, P_0 its power in the medium
    above: 1 + 3/2 Re int s^3 / s_z r_p e^{-2 j k h s_z} ds (vertical), 1 + 3/4 Re int s / s_z (r_s - s_z^2 r_p) e^{..}
    ds (horizontal), s = tangential index / index_above, s_z = sqrt(1 - s^2), Im s_z <= 0 (exp(+j omega t))."""
    from ...thin_film.analytic import interface
    k = 2.0 * math.pi * index_above / wavelength
    ratio = index_below / index_above
    reach = math.asinh(40.0 / (2.0 * k * height))   # evanescent tail below e^-40
    split = math.acosh(ratio) if ratio > 1.0 else 0.0
    pieces = [(0.0, 0.5 * math.pi, False)] if ratio >= 1.0 else [(0.0, math.asin(ratio), False),
                                                                 (math.asin(ratio), 0.5 * math.pi, False)]
    pieces += [(low, high, True) for low, high in ((0.0, min(split, reach)), (split, reach)) if high > low]
    total = 0.0
    for low, high, evanescent in pieces:
        x, weights = _clustered_nodes(low, high, 80)
        s = np.cosh(x) if evanescent else np.sin(x)
        s_z = -1j * np.sinh(x) if evanescent else np.cos(x) + 0j
        measure = 1j if evanescent else 1.0          # ds / s_z = measure dx
        r = interface(index_above, index_below, index_above * s)
        kernel = 1.5 * s ** 3 * r['r_p'] if vertical else 0.75 * s * (r['r_s'] - s_z ** 2 * r['r_p'])
        total += float(np.real(np.sum(weights * measure * kernel * np.exp(-2j * k * height * s_z))))
    return 1.0 + total


# ---- surfaces ----
def _box_samples(low, high, breaks=(), nodes=_BOX_NODES):
    """(points, normals, weights) of Gauss samples on the faces of a box, the side faces split at the heights breaks."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    points, normals, weights = [], [], []
    for axis in range(3):
        first, second = [other for other in range(3) if other != axis]
        cuts = [low[second], *(z for z in breaks if low[2] < z < high[2] and second == 2), high[second]]
        for start, stop in zip(cuts[:-1], cuts[1:]):
            u = 0.5 * (low[first] + high[first]) + 0.5 * (high[first] - low[first]) * x
            v = 0.5 * (start + stop) + 0.5 * (stop - start) * x
            area = np.outer(0.5 * (high[first] - low[first]) * w, 0.5 * (stop - start) * w).ravel()
            grid_u, grid_v = (values.ravel() for values in np.meshgrid(u, v, indexing='ij'))
            for sign, plane in ((-1.0, low[axis]), (1.0, high[axis])):
                face = np.empty((area.size, 3))
                face[:, first], face[:, second], face[:, axis] = grid_u, grid_v, plane
                normal = np.zeros_like(face)
                normal[:, axis] = sign
                points.append(face)
                normals.append(normal)
                weights.append(area)
    return np.concatenate(points), np.concatenate(normals), np.concatenate(weights)


def _dipole_samples(source, moment, eps):
    """SurfaceSamples of the currents of a dipole on a small box in its own layer (the field of the medium alone: what
    the stack reflects has no source inside the box and radiates nothing through it)."""
    from .layered_far_field3d import SurfaceSamples
    source = np.asarray(source, dtype=np.float64)
    points, normals, weights = _box_samples(source - _CURRENT_BOX, source + _CURRENT_BOX)
    return SurfaceSamples(points, normals, weights, *medium_dipole_fields(points, source, moment, _OMEGA, eps))


def _directions(count=40, seed=3):
    """Unit directions over the sphere, with both poles; none within 1 degree of the horizon."""
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, 3))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.concatenate([vectors[np.abs(vectors[:, 2]) > 0.02], [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]])


# ---- em3d_layered_far_field_stack ----
def _check_stack(_):
    from ...core.mirror import image_sign
    from .fem_far_field3d import surface_far_field
    from .layered_far_field3d import (FarFieldExterior, LayerStack, StackWaves, SurfaceSamples, layer_stack,
                                      stack_far_field)
    checks, directions = SubChecks(), _directions()
    rng = np.random.default_rng(1)
    # one medium: random currents, two mirrors: the homogeneous transform
    points = rng.uniform(0.0, 1e-6, size=(60, 3))
    normals = np.eye(3)[rng.integers(0, 3, 60)] * rng.choice([-1.0, 1.0], 60)[:, None]
    weights = rng.uniform(0.5, 1.0, 60) * 1e-14
    e_field, h_field = (rng.normal(size=(60, 3)) + 1j * rng.normal(size=(60, 3)) for _ in range(2))
    h_field /= float(ETA0)
    eps, mu = 2.1, 1.3
    uniform = layer_stack([0.3e-6], [eps, eps], [mu, mu])
    checks.add('merged', uniform.uniform)
    mirrors = ((0, 0.0, 1), (1, 1e-6, -1))
    samples = SurfaceSamples(points, normals, weights, e_field, h_field)
    around = np.concatenate([directions, [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]])
    old = surface_far_field(points, normals, weights, e_field, h_field, _K0 * math.sqrt(eps * mu),
                            float(ETA0) * math.sqrt(mu / eps), around, mirrors)
    checks.add_error('uniform_equals_homogeneous',
                     max_relative_error(stack_far_field([samples], uniform, _OMEGA, around, mirrors), old), _ROUND_OFF)
    # dipoles in an oxide-like film (clear, lossy) between silicon and air, above both total-reflection angles
    thickness, source = 1.0e-6, (0.1e-6, -0.2e-6, 0.4e-6)
    for film in (1.45, 2.0 - 0.05j):
        stack = layer_stack([0.0, thickness], [3.48 ** 2, complex(film) ** 2, 1.0])
        for name, moment in (('vertical', (0.0, 0.0, _MOMENT)), ('horizontal', (_MOMENT, 0.4 * _MOMENT, 0.0))):
            field = stack_far_field([_dipole_samples(source, moment, complex(film) ** 2)], stack, _OMEGA, directions)
            expected = film_dipole_far_field(directions, moment, source, thickness, (3.48, film, 1.0), _OMEGA)
            checks.add_error(f'{name}_film_{abs(film):.3g}', max_relative_error(field, expected), _FIELD_RTOL)
    # x mirror: the image dipole in the same film
    stack = layer_stack([0.0, thickness], [3.48 ** 2, 1.45 ** 2, 1.0])
    moment = np.array([_MOMENT, 0.0, 0.5 * _MOMENT])
    place = np.array([0.5e-6, 0.1e-6, 0.4e-6])
    image = moment * [image_sign(f'polar_{component}', 'x', -1) for component in 'xyz']
    drawn = _dipole_samples(place, moment, 1.45 ** 2)
    pair = [drawn, _dipole_samples(place * [-1.0, 1.0, 1.0], image, 1.45 ** 2)]
    checks.add_error('mirror', max_relative_error(
        stack_far_field([drawn], stack, _OMEGA, directions, ((0, 0.0, -1),)),
        stack_far_field(pair, stack, _OMEGA, directions)), 1e-9)
    checks.add_raises('z_mirror', lambda: stack_far_field([drawn], stack, _OMEGA, directions, ((2, 0.0, 1),)))
    # a source-free field of the stack (its own wave from another direction) through a box across both interfaces
    low, high = np.array([-0.4e-6, -0.3e-6, -0.3e-6]), np.array([0.4e-6, 0.5e-6, 1.2e-6])
    points, normals, weights = _box_samples(low, high, breaks=(0.0, thickness), nodes=24)
    wave = StackWaves(stack, _OMEGA, np.array([[0.36, 0.48, 0.8]]), True)
    v, h_t, i, e_t = (values[0] for values in wave.profiles(points[:, 2]))
    medium = stack.medium(points[:, 2])
    kappa = wave.wavenumber * 0.6
    phase = np.exp(1j * (points[:, :2] @ wave.transverse_wavevectors[0]))
    along, across, up = np.array([0.6, 0.8, 0.0]), np.array([-0.8, 0.6, 0.0]), np.array([0.0, 0.0, 1.0])
    omega_mu0, omega_eps0 = _K0 * float(ETA0), _K0 / float(ETA0)
    for name, e_wave, h_wave in (
            ('s', v[:, None] * across, h_t[:, None] * along - (kappa / omega_mu0 * v)[:, None] * up),
            ('p', e_t[:, None] * along + (kappa / omega_eps0 * i / stack.eps_r[medium])[:, None] * up,
             i[:, None] * across)):
        flowing = SurfaceSamples(points, normals, weights, e_wave * phase[:, None], h_wave * phase[:, None])
        scale = 3.48 * _K0 / (4.0 * math.pi) * float(np.sum(weights) * np.max(np.abs(e_wave)))
        field = stack_far_field([flowing], stack, _OMEGA, directions)
        checks.add_error(f'null_{name}', float(np.max(np.abs(field))) / scale, _NULL_RTOL)
    # guards: half spaces, a cone beyond the horizon, layer counts
    opaque = layer_stack([0.0], [3.48 ** 2 * (1.0 - 0.1j), 1.0], check=_silent())
    checks.add('lossy_half_space', opaque.radiating == (False, True) and math.isnan(opaque.half_space(False)[0]))
    checks.add_raises('wide_cone', lambda: FarFieldExterior(cone_na=0.9, cone_theta=1.0).cone_half_angle(
        LayerStack(np.zeros(0), np.ones(1), np.ones(1))))
    checks.add_raises('layer_count', lambda: FarFieldExterior(background='layers', layer_heights=(0.0,),
                                                              layer_indices=(1.0,)))
    return checks.result()


def _silent():
    from ...core.model_check import ModelCheck
    return ModelCheck('error', report=lambda text: None)


# ---- em3d_layered_far_field_energy ----
def _half_space_powers(field, stack, index_below, index_above):
    """(down, up) [W] of field(directions): Gauss in cos(theta) split at the total-reflection angle, uniform in phi."""
    from .layered_far_field3d import direction_impedances
    powers = []
    for sign, own, other in ((-1.0, index_below, index_above), (1.0, index_above, index_below)):
        critical = math.sqrt(1.0 - (other / own) ** 2) if other < own else 0.0
        total = 0.0
        for low, high in ((0.0, critical), (critical, 1.0)):
            if high <= low:
                continue
            cosine, weights = _clustered_nodes(low, high, 40)
            phi = 2.0 * math.pi * np.arange(8) / 8
            sine = np.sqrt(1.0 - cosine ** 2)
            directions = np.stack([np.outer(sine, np.cos(phi)), np.outer(sine, np.sin(phi)),
                                   np.repeat(sign * cosine[:, None], 8, axis=1)], axis=-1).reshape(-1, 3)
            intensity = np.sum(np.abs(field(directions)) ** 2, axis=1) / (2.0 * direction_impedances(stack, directions))
            total += float(np.sum(intensity.reshape(-1, 8).sum(axis=1) * weights)) * 2.0 * math.pi / 8
        powers.append(total)
    return tuple(powers)


def _check_energy(_):
    from .layered_far_field3d import (FarFieldExterior, SurfaceSamples, half_space_weights, layer_stack,
                                      stack_far_field)
    from .fem_far_field3d import theta_phi_grid
    checks, details = SubChecks(), {}
    for below, above in ((1.45, 1.0), (3.48, 1.0), (1.0, 1.45)):
        stack = layer_stack([0.0], [below ** 2, above ** 2])
        for name, moment in (('vertical', (0.0, 0.0, _MOMENT)), ('horizontal', (_MOMENT, 0.0, 0.0))):
            samples = [_dipole_samples((0.0, 0.0, 0.3e-6), moment, above ** 2)]
            down, up = _half_space_powers(lambda wanted, stack=stack, samples=samples: stack_far_field(
                samples, stack, _OMEGA, wanted), stack, below, above)
            free = float(ETA0) * above * _K0 ** 2 * _MOMENT ** 2 / (12.0 * math.pi)
            expected = free * interface_power_ratio(above, below, 0.3e-6, name == 'vertical', _WAVELENGTH)
            label = f'{name}_{below:g}_{above:g}'
            details[label] = {'down': down / free, 'up': up / free, 'expected': expected / free}
            checks.add_error(label, abs((down + up) / expected - 1.0), _ENERGY_RTOL)
    # a dipole beam (complex source point, waist ~1 um in glass) through a plane 12 um wide; then air above the glass
    glass, reach, source = 1.45, 3.0e-6, 1.0e-6
    axis = np.linspace(-6e-6, 6e-6, 81)
    x, y = (values.ravel() for values in np.meshgrid(axis, axis, indexing='ij'))
    points = np.column_stack([x, y, np.full(x.size, source)])
    normals, weights = np.tile([0.0, 0.0, 1.0], (x.size, 1)), np.full(x.size, (axis[1] - axis[0]) ** 2)
    beam, moment = np.array([0.0, 0.0, -1j * reach]), (_MOMENT, 0.0, 0.0)
    e_field, h_field = medium_dipole_fields(points, beam, moment, _OMEGA, glass ** 2)
    plane = [SurfaceSamples(points, normals, weights, e_field, h_field, side=True)]
    theta = np.linspace(0.0, math.radians(40.0), 9)
    wanted = np.concatenate([np.stack([np.sin(theta) * math.cos(phi), np.sin(theta) * math.sin(phi), np.cos(theta)],
                                      axis=1) for phi in (0.0, 1.0)])
    for name, top, index in (('glass', 5e-6, glass), ('air_above', 3e-6, 1.0)):
        stack = layer_stack([top], [glass ** 2, index ** 2], planes=(-1e-6, source))
        expected = film_dipole_far_field(wanted, moment, beam, top, (glass, glass, index), _OMEGA)
        field = stack_far_field(plane, stack, _OMEGA, wanted)
        checks.add_error(f'plane_{name}', max_relative_error(field, expected), _PLANE_RTOL)
        checks.add('plane_one_sided_' + name, not np.any(stack_far_field(plane, stack, _OMEGA, wanted * [1, 1, -1])))
    # the cone quadrature: a uniform pattern gives the solid angle, a dipole its closed form
    stack = layer_stack([], [glass ** 2])
    exterior = FarFieldExterior(cone_na=0.5, cone_theta=math.radians(20.0), cone_phi=0.7)
    power, half_angle, text = exterior.cone_power(stack, _OMEGA, 5e-6, lambda directions: np.ones(len(directions)))
    checks.add_error('cone_solid_angle', abs(power / (2.0 * math.pi * (1.0 - math.cos(half_angle))) - 1.0), 1e-10)
    checks.add_error('cone_angle', abs(half_angle - math.asin(0.5 / glass)), 1e-12)
    checks.add('cone_resolved', text == '')
    _, _, directions, weights = theta_phi_grid(19, 24)
    lower, upper = half_space_weights(directions, weights)
    checks.add_error('grid_halves', abs(float(np.sum(lower)) / float(np.sum(upper)) - 1.0), 1e-12)
    return checks.result(powers=details)


# ---- em3d_layered_far_field_grid ----
def _random_box(edges, bounds, normals, rng):
    """FluxBox3D with random double spectra at two frequencies."""
    from .monitors3d import FluxBox3D
    widths = [np.diff(values) for values in edges]
    frequencies = C0 / np.array([1.55e-6, 1.3e-6])
    box = FluxBox3D(bounds, frequencies, 1e-17, widths, tuple(values.size for values in widths), xp=np,
                    normals=normals)
    for _, plane in box.faces:
        for index, array in enumerate(plane.store.arrays):
            values = rng.normal(size=array.shape) + 1j * rng.normal(size=array.shape)
            array[...] = values / (1.0 if index % 2 == 0 else float(ETA0))
    return box


def _point_samples(monitor, index, closed):
    """SurfaceSamples of every (E, H) pair of a LayeredNearToFar3D at frequency `index`."""
    from .layered_far_field3d import SurfaceSamples
    parts, unit = [], np.eye(3)
    for outward, plane, pairs in monitor.host_faces():
        for pair, e_spectrum, h_spectrum in pairs:
            face_slice = pair['face_slice']
            line = {pair['face_axis']: monitor._edges[pair['face_axis']][face_slice.start + 1:face_slice.stop + 1],
                    pair['cell_axis']: monitor._centers[pair['cell_axis']][pair['cell_slice']]}
            low, high = sorted(line)
            grid = np.meshgrid(line[low], line[high], indexing='ij')
            points = np.empty((grid[0].size, 3))
            points[:, low], points[:, high] = grid[0].ravel(), grid[1].ravel()
            points[:, plane.normal_axis] = monitor._edges[plane.normal_axis][plane.edge]
            normals = np.tile(outward * unit[plane.normal_axis], (len(points), 1))
            parts.append(SurfaceSamples(points, normals, pair['area'].ravel(),
                                        np.outer(e_spectrum[index], unit[pair['e_axis']]),
                                        np.outer(h_spectrum[index], unit[pair['h_axis']]),
                                        side=None if closed else outward > 0))
    return parts


def _stub_physics(material_id, eps_table, edges, faces=None, regions=(), npml=2):
    """The parts of an EMPhysics3D that grid_stacks reads: material index, tables, window (npml cells per side)."""
    from .boundaries3d import BoundaryConfig3D
    config = BoundaryConfig3D(faces, npml=npml)
    window = tuple(slice(config.npml_sides[f'{axis}_lo'], count - config.npml_sides[f'{axis}_hi'])
                   for axis, count in zip('xyz', material_id.shape))
    domain = SimpleNamespace(cell_edges=lambda: edges, physical_window=lambda: window)
    table = np.asarray(eps_table, dtype=np.float32)
    engine = SimpleNamespace(xp=np, material_id=material_id.astype(np.uint16), table_eps_x=table, table_eps_y=table,
                             table_eps_z=table, table_sigma=np.zeros_like(table), table_mu=np.ones_like(table),
                             table_sigma_m=np.zeros_like(table), domain=domain)
    return SimpleNamespace(engine=engine, domain=domain, boundary_config=config, dispersive_regions=list(regions))


def _check_grid(_):
    from ...core.mirror import combine_sector_far_fields
    from .layered_far_field3d import FarFieldExterior, layer_stack, stack_far_field
    from .layered_near_to_far3d import LayeredNearToFar3D, grid_stacks
    from .near_to_far3d import NearToFar3D
    checks, rng, directions = SubChecks(), np.random.default_rng(5), _directions(24)
    edges = tuple(np.concatenate(([0.0], np.cumsum(rng.uniform(40e-9, 60e-9, count)))) for count in (12, 11, 14))
    centers = tuple(0.5 * (values[1:] + values[:-1]) for values in edges)
    bounds, mirrors = ((2, 9), (3, 8), (3, 11)), ((0, 2, -1),)
    box = _random_box(edges, bounds, (0, 1, 2), rng)
    old = NearToFar3D(box, edges, centers, mirrors).far_field_amplitude(directions)
    vacuum = [layer_stack([], [1.0])] * 2
    new = LayeredNearToFar3D(box, edges, centers, FarFieldExterior(cone_na=0.1), mirrors, stacks=vacuum)
    checks.add_error('vacuum_equals_homogeneous', max_relative_error(new.far_field_amplitude(directions), old),
                     _ROUND_OFF)
    # interfaces at cell centres: no z edge has two media in its half cells, so the plain point sum is the same sum
    heights = [centers[2][5], centers[2][8]]
    stack = layer_stack(heights, [3.48 ** 2, 2.1, 1.0])
    planes_box = _random_box(edges, bounds, (2,), rng)
    open_stack = layer_stack(heights, [3.48 ** 2, 2.1, 1.0], planes=(edges[2][3], edges[2][11]))
    for name, surface, layers in (('box', box, stack), ('planes', planes_box, open_stack)):
        exterior = FarFieldExterior(name, 'materials')
        monitor = LayeredNearToFar3D(surface, edges, centers, exterior, mirrors, stacks=[layers] * 2)
        planes = tuple((axis, float(edges[axis][edge]), sign) for axis, edge, sign in mirrors)
        for index, frequency in enumerate(surface.frequencies):
            expected = stack_far_field(_point_samples(monitor, index, name == 'box'), layers,
                                       2.0 * math.pi * float(frequency), directions, planes)
            impedances = np.array([layers.half_space(direction[2] >= 0.0)[1] for direction in directions])
            checks.add_error(f'{name}_separable_{index}', max_relative_error(
                monitor.amplitude(index, directions), expected / np.sqrt(impedances)[:, None]), _ROUND_OFF)
    checks.add('extent', monitor.extent > math.hypot(edges[0][9] - edges[0][2], edges[1][8] - edges[1][3]))
    checks.add_raises('z_mirror', lambda: LayeredNearToFar3D(box, edges, centers, FarFieldExterior(
        background='materials'), ((2, 3, 1),)))
    _check_grid_reading(checks, grid_stacks, edges, bounds)
    # two parity sectors: amplitudes and powers combine, a sector's own directivity and cone power are left out
    amplitude = np.array([[[1.0, 0.0, 0.0]]])
    sectors = [{'power': np.array([[4.0]]), 'amplitude_re': sign * 2.0 * amplitude, 'amplitude_im': 0.0 * amplitude,
                'radiated_power_up': np.array([up]), 'surface_power_per_cw': np.array([2.0 * up]),
                'directivity': np.ones((1, 1, 1)), 'cone_power_per_cw': np.ones(1)}
               for sign, up in ((1, 3.0), (0, 1.0))]
    sectors[1]['power'] = np.zeros((1, 1))
    combined = combine_sector_far_fields(sectors)
    checks.add('sector_powers', combined['radiated_power_up'][0] == 1.0 and combined['surface_power_per_cw'][0] == 2.0
               and combined['power'][0, 0] == 1.0)
    checks.add('sector_patterns_left_out', not {'directivity', 'cone_power_per_cw'} & set(combined))
    return checks.result()


def _check_grid_reading(checks, grid_stacks, edges, bounds):
    """Silicon / film with a pole / air in the material index: read, refused with a guide through a side, planes."""
    from .layered_far_field3d import FarFieldExterior
    shape = tuple(values.size - 1 for values in edges)
    ids = np.zeros(shape, dtype=np.int64)          # 0: air, 1: film, 2: silicon, 3: perfect conductor
    ids[:, :, 5:8], ids[:, :, :5] = 1, 2
    table = (1.0, 2.0, 12.0, -1.0)
    pole_mask = np.zeros((shape[0], shape[1], 4), dtype=bool)
    pole_mask[:, :, 1:4] = True                    # the film cells 5 .. 7 of a region that starts at cell 4
    regions = [(SimpleNamespace(susceptibility=lambda omega: 0.25 - 0.01j),
                (slice(None), slice(None), slice(4, 8)), pole_mask)]
    frequency = [C0 / _WAVELENGTH]

    def read(exterior, material=ids, faces=None):
        return grid_stacks(_stub_physics(material, table, edges, faces, regions), bounds, frequency, exterior)[0]
    stack = read(FarFieldExterior(background='materials'))
    checks.add_error('read_heights', max_relative_error(stack.interfaces, [edges[2][5], edges[2][8]]), 1e-12)
    checks.add_error('read_media', max_relative_error(stack.eps_r, [12.0, 2.25 - 0.01j, 1.0]), 1e-6)
    guide = ids.copy()
    guide[:, 5:7, 5:7] = 2                         # runs out through both x sides
    checks.add_raises('guide_through_side', lambda: read(FarFieldExterior(background='materials'), guide))
    inside = ids.copy()
    inside[4:7, 5:7, 5:7] = 2
    checks.add('device_inside', read(FarFieldExterior(background='materials'), inside).interfaces.size == 2)
    planes = read(FarFieldExterior('planes', 'materials'), guide)
    checks.add_error('planes_media', max_relative_error([planes.half_space(up)[0] for up in (False, True)],
                                                        [math.sqrt(12.0), 1.0]), 1e-6)
    checks.add('planes_side', planes.side(True).uniform and planes.side(False).uniform)
    given = FarFieldExterior(background='layers', layer_heights=(edges[2][5], edges[2][8], edges[2][-1] + 1e-6),
                             layer_indices=(math.sqrt(12.0), 1.5, 1.0, 1.45))
    checks.add('given_layers', read(given).interfaces.size == 3)
    wrong = FarFieldExterior(background='layers', layer_heights=(edges[2][5], edges[2][8]),
                             layer_indices=(3.0, 1.5, 1.0))
    checks.add_raises('wrong_layers', lambda: read(wrong))
    checks.add_raises('planes_not_vacuum', lambda: read(FarFieldExterior('planes')))
    ground = ids.copy()
    ground[:, :, 0] = 3
    with_ground = _stub_physics(ground, table, edges, {'z_lo': 'pec'}, regions)
    with_ground.domain.model_check = _silent()
    stack = grid_stacks(with_ground, bounds, frequency, FarFieldExterior(background='materials'))[0]
    checks.add('ground_plane', stack.radiating == (False, True) and stack.interfaces.size == 3)


# ---- em3d_layered_far_field_fem ----
def _check_fem(_):
    """The stack read from the window faces of a small Kuhn mesh, its refusals, and the powers of a dipole there."""
    from ...fem.mesh3d import structured_box_mesh
    from .boundaries3d import BoundaryConfig3D
    from .fem_far_field3d import SURFACE_RULE_DEGREE, FarField3D
    from .layered_far_field3d import FarFieldExterior
    from .layered_fem_far_field3d import fem_layer_stack, layered_far_field, layered_surface
    checks = SubChecks()
    lateral = np.linspace(-0.75e-6, 0.75e-6, 11)
    upright = np.array([-0.75, -0.6, -0.45, -0.3, -0.15, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75]) * 1e-6
    window = (-0.6e-6, -0.6e-6, -0.6e-6, 0.6e-6, 0.6e-6, 0.6e-6)
    mesh = structured_box_mesh(lateral, lateral, upright, window=window)
    middle = mesh.centroids()
    layered = np.where(middle[:, 2] < 0.0, 12.0, np.where(middle[:, 2] < 0.3e-6, 2.1, 1.0))

    def solver(values, faces=None):
        eps = np.repeat(np.asarray(values, dtype=np.complex128)[:, None], 3, axis=1)
        ones = np.ones(len(eps), dtype=np.complex128)
        return SimpleNamespace(mesh=mesh, boundary_config=BoundaryConfig3D(faces, npml=1), model_check=_silent(),
                               element_materials=lambda omega: (eps, ones, np.zeros(len(eps), dtype=bool)),
                               element_tensors=lambda omega: None)

    def read(values, exterior, faces=None):
        fem = solver(values, faces)
        return fem_layer_stack(fem, layered_surface(fem, exterior)[0], _OMEGA, exterior)
    materials = FarFieldExterior(background='materials')
    stack = read(layered, materials)
    checks.add('heights', stack.interfaces.size == 2 and np.allclose(stack.interfaces, [0.0, 0.3e-6], rtol=0,
                                                                     atol=1e-15))
    checks.add('media', np.allclose(stack.eps_r, [12.0, 2.1, 1.0]))
    guide = np.where((np.abs(middle[:, 1]) < 0.15e-6) & (middle[:, 2] > 0.0) & (middle[:, 2] < 0.2e-6), 12.0, layered)
    checks.add_raises('guide_through_side', lambda: read(guide, materials))
    planes = read(guide, FarFieldExterior('planes', 'materials'))
    checks.add('planes', np.allclose([planes.half_space(False)[0], planes.half_space(True)[0]], [math.sqrt(12.0), 1.0])
               and planes.side(True).uniform)
    grounded = read(layered, materials, {'z_lo': 'pec'})
    checks.add('ground_plane', grounded.interfaces.size == 3 and grounded.radiating == (False, True))
    checks.add_raises('z_mirror', lambda: read(layered, materials, {'z_lo': 'symmetric'}))
    checks.add('given', read(layered, FarFieldExterior(background='layers', layer_heights=(0.0, 0.3e-6, 2e-6),
                                                       layer_indices=(math.sqrt(12.0), math.sqrt(2.1), 1.0, 1.45))
                             ).interfaces.size == 3)
    checks.add_raises('given_shifted', lambda: read(layered, FarFieldExterior(
        background='layers', layer_heights=(0.05e-6, 0.3e-6),
        layer_indices=(math.sqrt(12.0), math.sqrt(2.1), 1.0))))
    # a centred vertical dipole in one medium: equal halves, the cone of NA = n is the upper half space
    exterior = FarFieldExterior(background='layers', layer_indices=(1.0,), cone_na=1.0)
    monitor = FarField3D('pattern', n_theta=37, n_phi=16, n_angles=8, exterior=exterior)
    fem = solver(np.ones(len(middle)))
    faces, mirrors = layered_surface(fem, exterior)
    points, weights = faces.rule_points(SURFACE_RULE_DEGREE)
    normals = faces.point_normals(SURFACE_RULE_DEGREE).reshape(-1, 3)
    points = points.reshape(-1, 3)
    e_field, h_field = medium_dipole_fields(points, np.zeros(3), (0.0, 0.0, _MOMENT), _OMEGA, 1.0)
    _, _, entries = layered_far_field(fem, monitor, mirrors, fem_layer_stack(fem, faces, _OMEGA, exterior),
                                      (points, normals, weights.ravel(), e_field, h_field), _OMEGA)
    half = float(ETA0) * _K0 ** 2 * _MOMENT ** 2 / (24.0 * math.pi)
    for name in ('radiated_power_up', 'radiated_power_down', 'cone_power'):
        checks.add_error(name, abs(entries[name] / half - 1.0), 5e-3)   # trapezoid grid of 5 degrees; the cone is Gauss
    return checks.result()


# ---- em3d_layered_far_field_model ----
def _model_specs():
    """A vertical dipole above glass; the far-field box crosses the interface and reads the two layers itself."""
    low, high = 0.2e-6, 1.0e-6
    return {'glass': ModelSpec(
        title='Self-test: dipole above glass',
        domain=DomainSpec(size_x=_SIZE, size_y=_SIZE, size_z=_SIZE),
        geometry=[GeometrySpec('dipole_point', 'point', dict(zip('xyz', _DIPOLE))),
                  GeometrySpec('glass', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _SIZE, 'y1': _SIZE,
                                                'z1': _GLASS_TOP}),
                  GeometrySpec('surface', 'box', {'x0': low, 'y0': low, 'z0': low, 'x1': high, 'y1': high,
                                                  'z1': high})],
        materials=[MaterialSpec('glass_material', properties={'eps_r': _GLASS_EPS}, selection=['glass'])],
        physics=[PhysicsSpec(_PHYSICS_NAME, _PHYSICS_TYPE, settings={'pml_cells': 10}, features=[
            FeatureSpec('dipole', 'dipole_source', ['dipole_point'], {
                'dipole_axis': 'z', 'waveform': 'gaussian', 'wavelength': 1.0e-6, 'bandwidth': 0.5,
                'current_moment': _MOMENT}),
            FeatureSpec('pattern', 'far_field', ['surface'], {
                'background': 'materials', 'n_theta': 37, 'n_phi': 36, 'n_angles': 36, **_MODEL_BAND})])],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 32e-15}),
        solver_defaults=SolverDefaultsSpec(backend='cpu'))}


def _check_model(results_by_name):
    from .layered_far_field3d import layer_stack
    result = results_by_name['glass'].result(_PHYSICS_NAME, 'pattern')
    checks = SubChecks()
    glass, omega = math.sqrt(_GLASS_EPS), 2.0 * math.pi * C0 / 1.0e-6
    stack = layer_stack([_GLASS_TOP], [_GLASS_EPS, 1.0])
    # the glass top is z = 0 of the closed form; the film is the air layer that holds the dipole
    place = (_DIPOLE[0], _DIPOLE[1], _DIPOLE[2] - _GLASS_TOP)

    def field(directions):
        return film_dipole_far_field(directions, (0.0, 0.0, _MOMENT), place, 0.4e-6, (glass, 1.0, 1.0), omega)
    down, up = _half_space_powers(field, stack, glass, 1.0)
    for name, expected in (('down', down), ('up', up)):
        checks.add_relative(name, np.ravel(result[f'radiated_power_{name}_per_cw'])[0], expected, _MODEL_RTOL)
    checks.add_relative('surface', np.ravel(result['surface_power_per_cw'])[0], down + up, _MODEL_RTOL)
    checks.add_error('interface', abs(float(np.ravel(result['layer_heights'])[0]) - _GLASS_TOP), 1e-12)
    checks.add_error('index_below', abs(float(np.ravel(result['index_below'])[0]) - glass), 1e-6)
    return checks.result()


LAYERED_FAR_FIELD_3D_CASES = (
    SelfTestCase(
        name='em3d_layered_far_field_stack',
        label='em3d far field in a layer stack: dipole currents against closed forms',
        description='CPU, no solve. One medium: the layered transform of random currents with two mirrors equals the '
                    'homogeneous one (1e-10). The currents of dipoles on a small box inside a 1 um film (index 1.45 '
                    'and 2 - 0.05 j) between silicon and air: r E_far in both half spaces against the Airy sum of '
                    'the Fresnel coefficients of open_sol.thin_film.analytic (1e-7 of the maximum, Gauss quadrature); '
                    'an x mirror against the image dipole; the wave of the stack itself, which has no source, '
                    'radiates nothing through a box across both interfaces (1e-7 of its terms); refusals. Tolerances '
                    'reasoned, uncalibrated. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {}, check=_check_stack, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_layered_far_field_energy',
        label='em3d far field in a layer stack: power balance, open planes, collecting cone',
        description='CPU, no solve. Dipoles 0.3 um above the interface of two clear half spaces: power up + power '
                    "down against the emitted power from the Green's function, 1 + 3/2 Re int s^3 / s_z r_p e^{..} ds "
                    'and its horizontal twin (1e-5). A dipole beam with a complex source point through a plane 12 um '
                    'wide in glass, without and with air above, against its closed form up to 40 degrees (1e-3 of '
                    'the peak). Cone quadrature: solid angle (1e-10). Tolerances reasoned, uncalibrated. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {}, check=_check_energy, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_layered_far_field_grid',
        label='em_fdtd_3d far field in a layer stack: separable sums and layer reading',
        description='CPU, no run. Random spectra on a FluxBox3D of a graded grid with an x mirror: in vacuum the new '
                    'sums equal NearToFar3D, in a three-layer stack (box and open planes) the plain sum over points '
                    '(1e-10). Layers read from a material index with a dispersive film: heights, permittivities; a '
                    'guide through a side is refused for the box and accepted for planes; given layers, a ground '
                    'plane. Parity sectors: powers combine, directivity and cone power are left out. error = number '
                    'of failed sub-checks, tolerance 0.',
        specs=lambda: {}, check=_check_grid, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_layered_far_field_fem',
        label='em3d FEM far field in a layer stack: layers read from the window faces',
        description='CPU, no solve. Layers read from the window faces of a small Kuhn mesh, refusals (a guide through '
                    'a side, shifted given layers, a z mirror), open planes, a ground plane; half-space and cone '
                    'powers of a centred dipole in one medium against eta0 k^2 (I l)^2 / (24 pi) (5e-3, uncalibrated: '
                    'the 5 degree grid). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {}, check=_check_fem, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_layered_far_field_model',
        label='em_fdtd_3d far field above glass: dipole model on the cpu',
        description='CPU run (30^3 cells plus absorber, ~400 steps): a vertical dipole 0.16 um above glass (eps_r '
                    '2.25), a closed far-field box across the interface, background read from the materials: power '
                    'into the glass and into the air (W per cw source) against the closed form of the layered dipole '
                    '(10 %, uncalibrated: 25 cells per wavelength; the vacuum dipole of this grid is good to 5 %). '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=_model_specs, check=_check_model, max_wall_time=120.0),
)
