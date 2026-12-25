"""Self-tests of vortices and currents on a vibrating solid (wall_flow.py): a body that moves as a whole, one that tilts
as a gyroscope, a wall that slides under its film, the joint modes of an elastic sphere and of a disk on a post."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, QUANTUM_NOISE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)
from .selftests import _FRACTION, _RHO
from .selftests_vortices import CIRCULATION_QUANTUM
from .selftests_wall_motion import (_FILM, _R, _SOLID, _SPHERE_FILM, _WAVES, _coefficients_of, _film_on, _given_modes,
                                    _joint, _sphere_model, _springs)

_SPLITTING = 'splitting'


def _circulating(space, quanta=1.0):
    """(m, q, 2) velocity of `quanta` around the axis."""
    velocity = np.zeros(space.radius.shape + (2,))
    velocity[..., 1] = quanta * CIRCULATION_QUANTUM / (2.0 * math.pi * space.radius)
    return velocity


# ---- superfluid_wall_flow_rigid (no runs): a coated ring of rectangular cross-section on a spring, order 1, film 1e4
# times faster than the spring. Moved across the axis (U = (1, 0, -1)): no splitting. Tilted about a line through its
# middle: a gyroscope, f(+m) - f(-m) = L_z / (2 pi I). Matrices for the travelling wave have twice the moment of
# inertia I
_RING, _TALL, _SLOW = (0.2e-6, 0.6e-6), 0.1e-6, 1e-4


def _moved(points):
    return np.broadcast_to(np.array([1.0, 0.0, -1.0])[:, None], (len(points), 3, 1))


def _tilted(points):
    r, z = points[:, 0], points[:, 1] - 0.5 * _TALL
    return np.stack([z, -r, -z], axis=1)[:, :, None]


def _check_rigid(results_by_name):
    from ...fem.selftests_harmonic import _rectangle_mesh
    from .modes import solve_film_modes
    from .space_curve import outline_film_space
    from .wall_motion import WallMotion
    checks = SubChecks()
    mesh = _rectangle_mesh(np.linspace(*_RING, 9), np.linspace(0.0, _TALL, 3))
    space = outline_film_space(mesh, np.flatnonzero(mesh.edge_elements[:, 1] < 0), np.ones(mesh.n_elements, dtype=bool),
                               azimuthal_order=1)
    lowest = solve_film_modes(_film_on(space, None), 0.0, 1).modes[0].omega.real
    solid = 600.0 * _RHO * _FILM * space.area                                # [kg], much more than the helium
    for name, shape, mass in (('moved', _moved, solid), ('tilted', _tilted, solid * _RING[1] ** 2)):
        found = []
        for quanta in (0.0, 1.0, -1.0):
            film = _film_on(space, None)
            motion = WallMotion(space, _given_modes(mesh, shape, 1))
            total = mass + _springs(film, motion, [mass], [1.0]).added_mass[0, 0]
            film.add_wall_motion(_springs(film, motion, [mass], [total * (_SLOW * lowest) ** 2]))
            if quanta:
                film.add_background_flow(_circulating(space, quanta))
                flow = film.wall_flow
            found.append(solve_film_modes(film, 0.99 * _SLOW * lowest / (2.0 * math.pi), 1).modes[0].omega)
        still, along, back = found
        inertia = 0.5 * total * (_SLOW * lowest / still.real) ** 2
        momentum = _FRACTION * _RHO * _FILM * CIRCULATION_QUANTUM * space.area / (2.0 * math.pi)
        gyroscope = momentum / inertia
        checks.add_error(f'{name}_undamped', max(abs(omega.imag) for omega in found), 0.0)
        if name == 'tilted':
            checks.add_relative('tilted_splitting', (along - back).real, gyroscope, 1e-6)
            checks.add_bound('tilted_beyond_roundoff', gyroscope / still.real, 1e-3, at_least=True)
        else:
            checks.add_error('moved_splitting', abs((along - back).real) / still.real, 1e-10)
            carried = np.abs(flow.carried).max()             # the flow against the wall is that against phi = V . x
            checks.add_error('moved_flow', float(np.abs(film.flow @ space.dof_points[:, 0]
                                                        - flow.carried[:, 0]).max() / carried), 1e-9)
            checks.add_error('moved_turning', float(np.abs(flow.turning).max()) * space.area / momentum, 1e-9)
    return checks.result()


# ---- superfluid_vibrating_sphere_flow: the crossing l = 2 of superfluid_vibrating_sphere at order 1 with quanta
# around the axis (a vortex at each pole), v = v0 / sin(theta). First order (vortices.py "Splitting") by quadrature
# over the closed joint modes with Y = sqrt(3 / 2) sin cos exp(-j phi), wall w Y n + u grad_Omega Y, in Cartesian
# vectors; F and v0 . grad u as in wall_flow.py, div_s U = e_tt + e_pp.
#
# The same sphere at order 4 with a wall that slides in itself, u = grad_Omega Y + rot Z (u ~ sin^3 at the poles),
# rho_s = rho: the film in space does not notice, phi = v0 . u, no force: L (v0 . u) + G^H a = 0, W = 0.
#
# Disk of silica on a post (the thin film meets the swinging of the disk): both joint modes are half film, half solid.
# Values [Hz] of another computation; this model tends to 2231.9 / 2774.5 and 1891.7 / 2338.1 with finer elements, and
# 0.5 pm of film thickness make 4 Hz. Without term E they would be 2376 / 2607 on the axis: the sum hardly changes.
_QUANTA, _SLIDE_ORDER = 1, 4
_DISK, _THICK, _POST, _HIGH, _TUNED = 1.5e-6, 0.15e-6, 0.08e-6, 4e-6, 6.416e-9
_DISK_SPLITTINGS = {'axis': (2230.0, 2776.0), 'halfway': (1890.0, 2339.0)}


def _flow_features(quanta, radius=None):
    source = (FeatureSpec('turning', 'persistent_current', [], {'quantum_number': quanta}) if radius is None else
              FeatureSpec('turning', 'spread_vortices', [], {'net_quanta': quanta, 'inner_radius': radius}))
    return [source, FeatureSpec(_SPLITTING, 'vortex_splitting'), FeatureSpec('flow', 'flow_table'),
            FeatureSpec('list', 'vortex_table')]


def _turning_sphere(quanta):
    spec = _sphere_model(2, 2, 2, order=1)
    spec.physics[0].features += _flow_features(quanta)
    return spec


def _disk_model(radius):
    target = 1.016e6                                                         # between the two joint modes
    return ModelSpec(
        title='Self-test: vortex on a disk that swings on its post',
        domain=DomainSpec(size_x=1.2 * _DISK, size_y=_HIGH + 2 * _THICK),
        geometry=[GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': _HIGH, 'x1': _DISK, 'y1': _HIGH + _THICK}),
                  GeometrySpec('post', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _POST, 'y1': _HIGH})],
        materials=[MaterialSpec('silica', library='silica', selection=['disk', 'post'])],
        physics=[PhysicsSpec(_WAVES, 'superfluid_film_axisymmetric',
                             settings={'azimuthal_order': 1, 'temperature': 0.3, 'mean_thickness': _TUNED,
                                       'target_frequency': target},
                             features=[FeatureSpec('coating', 'film', ['disk']), *_flow_features(1, radius)]),
                 PhysicsSpec(_SOLID, 'solid_mechanics', settings={
                     'geometry': 'axisymmetric', 'azimuthal_order': 1, 'discretization': 'quadratic',
                     'target_frequency': target},
                             features=[FeatureSpec('foot', 'fixed', ['y_lo'])])],
        couplings=[CouplingSpec('ride', 'solid_superfluid_motion', _SOLID, _WAVES)],
        meshes=[MeshSpec(name='elements', kind=TRIANGLE_MESH, mode='uniform', dx=0.5 * _POST)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2}))


def _flow_specs():
    return {'sphere': _turning_sphere(_QUANTA), 'back': _turning_sphere(-_QUANTA), 'axis': _disk_model(None),
            'halfway': _disk_model(0.5 * _DISK)}


def _totals(results) -> dict:
    """{column: values} of the rows 'total' of the splitting table, slowest first; nan for None."""
    table = results.result(_WAVES, _SPLITTING)
    rows = [row for row in table['rows'] if row[table['columns'].index('source')] == 'total']
    rows.sort(key=lambda row: row[table['columns'].index('frequency_at_rest')])
    return {name: [math.nan if value is None else value for value in values]
            for name, values in zip(table['columns'], zip(*rows))}


def _sphere_splittings():
    """(2,) f(+m) - f(-m) [Hz] of the joint modes in first order (header), slowest first; the core left out."""
    from ...fem.quadrature import gauss_line
    nodes, weights = gauss_line(39)
    given, (omega, _, vectors) = _coefficients_of(2), _joint(2)
    theta = math.pi * nodes
    sin, cos, zero, one = np.sin(theta), np.cos(theta), np.zeros_like(theta), np.ones_like(theta)
    size = math.sqrt(1.5)
    wave, slope, bend = size * sin * cos, size * (cos ** 2 - sin ** 2), -4.0 * size * sin * cos      # Y, Y', Y''
    area = 2.0 * math.pi * _R ** 2 * sin * math.pi * weights
    speed = _QUANTA * CIRCULATION_QUANTUM / (2.0 * math.pi * _R * sin)
    radial, across = given.w, given.flowing / (_FRACTION * _RHO * _SPHERE_FILM * 6.0 / _R)           # w, u
    moved = np.array([across * slope, -1j * across * wave / sin, radial * wave])        # along theta, phi, n
    e_tt = (across * bend + radial * wave) / _R
    e_pp = (radial * wave + across * (cos / sin * slope - wave / sin ** 2)) / _R
    e_tp = -1j * across * (slope / sin - cos * wave / sin ** 2) / _R
    mass = _FRACTION * _RHO * _SPHERE_FILM
    stretched = mass * speed * np.array([(e_tt + e_pp) * zero - 2.0 * e_tp, (e_tt + e_pp) - 2.0 * e_pp, zero])     # F
    axis = np.array([-sin, zero, cos])                             # z in (theta, phi, n), right-handed
    carried = mass * speed / (_R * sin) * (-1j * moved + np.cross(axis, moved, axis=0))              # R (v0 . grad) u
    found = []
    for rate, (eta, amplitude) in zip(omega, vectors.T):
        flow = rate * (_RHO * eta + (given.flowing + given.stretched) * amplitude) / given.flow      # phi^ / Y
        gradient = flow / _R * np.array([slope, -1j * wave / sin, zero])
        pushed = (_FRACTION * _RHO * speed * eta * wave * np.array([zero, one, zero])                # w eta v0 + F
                  + amplitude * stretched)
        stiffness = 2.0 * float((area * (1j * (pushed.conj() * gradient).sum(axis=0))).sum().real)
        against = amplitude * (moved.conj() * (pushed + amplitude * carried)).sum(axis=0)
        capacity = -2.0 * float((area * (1j * against)).sum().real)
        found.append((stiffness - rate * capacity) / (2.0 * rate) / math.pi)          # x^H K0 x = 2 omega^2
    return found


def _check_slide(checks, results):
    """Header: the wall slides under a film with rho_s = rho."""
    from .linear import LinearFilm
    from .space_curve import outline_film_space
    from .wall_motion import moving_wall
    given = results.session.physics[_WAVES].static_space
    solid = np.zeros(given.mesh.n_elements, dtype=bool)
    solid[results.session.physics[_WAVES].solid_modes.elements] = True
    m = _SLIDE_ORDER
    space = outline_film_space(given.mesh, given.element_entities, solid, azimuthal_order=m)
    r = space.dof_points[:, 0]
    sin, cos = r / _R, (space.dof_points[:, 1] - 1.3 * _R) / _R
    shapes = np.empty((space.n_dofs, 3, 2))
    for k, (gradient, rotation) in enumerate(((1.0, 0.0), (0.4, 1.0))):
        def parts(tilt):
            """Y = (1 + tilt cos) sin^m: Y' and m Y / sin."""
            return ((1.0 + tilt * cos) * m * sin ** (m - 1) * cos - tilt * sin ** (m + 1),
                    m * (1.0 + tilt * cos) * sin ** (m - 1))
        (slope, around), (slope_z, around_z) = parts(0.5), parts(-0.7)
        along = gradient * slope - rotation * around_z
        shapes[:, :, k] = np.stack([along * cos, -along * sin, rotation * slope_z - gradient * around], axis=1)
    film = LinearFilm(space, thickness=_SPHERE_FILM, density=_RHO, surface_tension=0.0, restoring=1.0,
                      superfluid_density=_RHO)
    film.add_wall_motion(moving_wall(film, shapes, np.eye(2), np.eye(2)))
    film.add_background_flow(_circulating(space))
    speed = CIRCULATION_QUANTUM / (2.0 * math.pi) / np.where(r > 0.0, r, np.inf)
    potential = 1j * speed[:, None] * shapes[:, 2]                                                   # v0 . u
    flux = potential.conj().T @ (film.potential_stiffness @ potential)
    left = potential.conj().T @ film.wall_flow.stretched.conj().T
    checks.add_error('slide_flow', float(np.abs(flux + left).max() / np.abs(flux).max()), 1e-3)
    checks.add_error('slide_force', float(np.abs(film.wall_flow.turning).max())
                     / (_RHO * _SPHERE_FILM * CIRCULATION_QUANTUM), 1e-3)


def _check_flow(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()
    along, back = (_totals(results_by_name[name]) for name in ('sphere', 'back'))
    first, solved = (np.array(along[name]) for name in ('first_order_splitting', 'solved_splitting'))
    checks.add_error('sphere_first_order', float(np.abs(first / _sphere_splittings() - 1.0).max()), 1e-2,
                     found=first.tolist(), expected=_sphere_splittings())
    checks.add_error('sphere_solved', float(np.abs(solved / first - 1.0).max()), 1e-2, found=solved.tolist())
    checks.add_error('sphere_other_sense', float(np.abs(np.array(back['solved_splitting']) / solved + 1.0).max()), 1e-6)
    checks.add_error('sphere_share', float(np.abs(np.array(along['solid_share']) - _joint(2)[1]).max()), 1e-2)
    _check_slide(checks, results_by_name['sphere'])
    for name, expected in _DISK_SPLITTINGS.items():
        rows = _totals(results_by_name[name])
        for column in ('first_order_splitting', 'solved_splitting'):
            checks.add_error(f'{name}_{column}', float(np.abs(np.array(rows[column]) / expected - 1.0).max()), 5e-3,
                             found=list(rows[column]), expected=expected)
    changes = {'accepted': ('', lambda film, spec: film.features.append(FeatureSpec('loss', 'linear_damping'))),
               'warm': ('heat that a flow carries', lambda film, spec: film.features.append(
                   FeatureSpec('warm', 'film_temperature'))),
               'light': ('eigenfrequency study only', lambda film, spec: setattr(
                   spec.study, 'type', QUANTUM_NOISE_STUDY)),
               'filled': ('inside filled volumes is not modelled', lambda film, spec: film.features.append(
                   FeatureSpec('full', 'filled_volume', ['sphere']))),
               'corners': ('corners', lambda film, spec: film.features.append(FeatureSpec('feet', 'corner_helium')))}
    for name, (text, change) in changes.items():
        spec = _turning_sphere(1)
        change(spec.physics[0], spec)
        errors = ' | '.join(issue.message for issue in validate(spec) if issue.level == 'error')
        checks.add(f'validation_{name}', text in errors if text else not errors, errors)
    return checks.result()


SUPERFLUID_WALL_FLOW_CASES = (
    SelfTestCase(
        'superfluid_wall_flow_rigid', 'Vortex on a moving body: no splitting, gyroscope',
        'A coated ring with a current around it on a spring under a much faster film, waves with one crest around the '
        'axis: moved across the axis as a whole its two senses keep one frequency (1e-10); tilted it is a gyroscope, '
        'f(+m) - f(-m) = L_z / (2 pi I) to 1e-6; no damping.',
        no_runs, _check_rigid),
    SelfTestCase(
        'superfluid_vibrating_sphere_flow', 'Vortices on a vibrating sphere and disk (r, z)',
        'The crossing of superfluid_vibrating_sphere with vortices at the poles: splitting of each joint mode against '
        'a quadrature over the closed modes, first order against two solves with flow (1e-2 each), the opposite sign '
        'for opposite quanta. A wall that slides in itself leaves a film with rho_s = rho alone (1e-3). A disk on a '
        'post with a vortex on the axis and one halfway out, each joint mode by itself (5e-3). Refused models.',
        _flow_specs, _check_flow),
)
