"""Self-tests of vortices and currents on a vibrating solid (wall_flow.py): a body that moves as a whole, one that tilts
as a gyroscope, a wall that slides under its film, the joint modes of an elastic sphere and of a disk on a post; the
same laws on surfaces in 3D."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, QUANTUM_NOISE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, RefinementSpec, StudySpec)
from .selftests import _ALPHA, _FRACTION, _RHO, _SIGMA
from .selftests_vortices import CIRCULATION_QUANTUM
from .selftests_wall_motion import (_FILM, _R, _SIDES, _SOLID, _SPHERE_FILM, _WAVES, _ball, _coefficients_of, _film_on,
                                    _film_wave, _given_modes, _joint, _sphere_model, _springs, _translations, _turns)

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
# Values [Hz] of this code for an even film (wall_curvature off). On a film of 6.416 nm with the curvature of the side,
# but without the force at the sharp edges, it gave 2231.9 / 2774.5 and 1891.7 / 2338.1 with finer elements, another
# computation 2230 / 2776 and 1890 / 2339. 0.5 pm of film thickness make 4 Hz; without term E: 2376 / 2607 on the axis.
_QUANTA, _SLIDE_ORDER = 1, 4
_DISK, _THICK, _POST, _HIGH, _TUNED = 1.5e-6, 0.15e-6, 0.08e-6, 4e-6, 6.397e-9
_DISK_SPLITTINGS = {'axis': (2196.0, 2721.6), 'halfway': (1867.2, 2301.3)}
_SEGMENTS, _TUNED_3D = 16, 6.3905e-9                    # the film that gives this mesh the solid_share of the outline
_THICK_FILM, _HEAVY_SPLITTING = 12e-9, (187.5,)         # a pair 98.8 % solid (outline: halfway, thick film)
_HEAVY_CELL = 0.15e-6                                   # at 0.2 um post (+0.9 %) and disk (-0.5 %) only cancel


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
                                       'target_frequency': target, 'wall_curvature': False},
                             features=[FeatureSpec('coating', 'film', ['disk']), *_flow_features(1, radius)]),
                 PhysicsSpec(_SOLID, 'solid_mechanics', settings={
                     'geometry': 'axisymmetric', 'azimuthal_order': 1, 'discretization': 'quadratic',
                     'target_frequency': target},
                             features=[FeatureSpec('foot', 'fixed', ['y_lo'])])],
        couplings=[CouplingSpec('ride', 'solid_superfluid_motion', _SOLID, _WAVES)],
        meshes=[MeshSpec(name='elements', kind=TRIANGLE_MESH, mode='uniform', dx=0.5 * _POST)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2}))


def _solid_disk_model(thickness, target, count, cell=0.2e-6):
    """The same disk in 3D with one vortex halfway out: a mesh of _SEGMENTS equal sectors, so that it splits no pair;
    cell: element size [m], also the most in the height of the post."""
    middle = 1.2 * _DISK
    return ModelSpec(
        title='Self-test: one vortex on a disk that swings on its post, 3D',
        domain=DomainSpec(size_x=2.0 * middle, size_y=2.0 * middle, size_z=_HIGH + 2 * _THICK),
        geometry=[GeometrySpec(name, 'cylinder_z', {'cx': middle, 'cy': middle, 'r': radius, 'z0': low, 'z1': high})
                  for name, radius, low, high in (('disk', _DISK, _HIGH, _HIGH + _THICK), ('post', _POST, 0.0, _HIGH))],
        materials=[MaterialSpec('silica', library='silica', selection=['disk', 'post'])],
        physics=[PhysicsSpec(_WAVES, 'superfluid_film_3d',
                             settings={'temperature': 0.3, 'mean_thickness': thickness, 'target_frequency': target,
                                       'wall_curvature': False},
                             features=[FeatureSpec('coating', 'film', ['disk']),
                                       FeatureSpec('turning', 'vortex', [], {
                                           'positions': [[middle + 0.5 * _DISK, middle, _HIGH + _THICK]]}),
                                       FeatureSpec(_SPLITTING, 'vortex_splitting')]),
                 PhysicsSpec(_SOLID, 'solid_mechanics_3d',
                             settings={'discretization': 'quadratic', 'target_frequency': target},
                             features=[FeatureSpec('foot', 'fixed', ['z_lo'])])],
        couplings=[CouplingSpec('ride', 'solid_superfluid_motion', _SOLID, _WAVES)],
        meshes=[MeshSpec(name='elements', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=cell, sweep_axis='z',
                         polar_segments=_SEGMENTS, geometry_order=2,
                         refinements=[RefinementSpec('post', _POST, margin=0.0, dx_z=0.3e-6),
                                      RefinementSpec('disk', cell, margin=0.0, dx_z=0.5 * _THICK)])],
        solver_defaults=cpu_defaults(), study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': count}))


def _flow_specs():
    return {'sphere': _turning_sphere(_QUANTA), 'back': _turning_sphere(-_QUANTA), 'axis': _disk_model(None),
            'halfway': _disk_model(0.5 * _DISK), 'solid': _solid_disk_model(_TUNED_3D, 1.016e6, 4),
            'heavy': _solid_disk_model(_THICK_FILM, 1.0179e6, 2, _HEAVY_CELL)}


def _totals(results) -> dict:
    """{column: values} of the rows 'total' of the splitting table, slowest first; nan for None."""
    table = results.result(_WAVES, _SPLITTING)
    rows = [row for row in table['rows'] if row[table['columns'].index('source')] == 'total']
    rows.sort(key=lambda row: row[table['columns'].index('frequency_at_rest')])
    return {name: [math.nan if value is None else value for value in values]
            for name, values in zip(table['columns'], zip(*rows))}


def _sphere_splittings(order=1):
    """(2,) f(+m) - f(-m) [Hz] of the joint modes of order 1 or 2 in first order (header), slowest first; the core left
    out."""
    from ...fem.quadrature import gauss_line
    nodes, weights = gauss_line(39)
    given, (omega, _, vectors) = _coefficients_of(2), _joint(2)
    theta = math.pi * nodes
    sin, cos, zero, one = np.sin(theta), np.cos(theta), np.zeros_like(theta), np.ones_like(theta)
    if order == 1:
        size = math.sqrt(1.5)
        wave, slope, bend = size * sin * cos, size * (cos ** 2 - sin ** 2), -4.0 * size * sin * cos      # Y, Y', Y''
    else:
        size = math.sqrt(0.375)                                                                      # sin^2
        wave, slope, bend = size * sin ** 2, 2.0 * size * sin * cos, 2.0 * size * (cos ** 2 - sin ** 2)
    area = 2.0 * math.pi * _R ** 2 * sin * math.pi * weights
    speed = _QUANTA * CIRCULATION_QUANTUM / (2.0 * math.pi * _R * sin)
    radial, across = given.w, given.flowing / (_FRACTION * _RHO * _SPHERE_FILM * 6.0 / _R)           # w, u
    moved = np.array([across * slope, -1j * order * across * wave / sin, radial * wave])        # along theta, phi, n
    e_tt = (across * bend + radial * wave) / _R
    e_pp = (radial * wave + across * (cos / sin * slope - order ** 2 * wave / sin ** 2)) / _R
    e_tp = -1j * order * across * (slope / sin - cos * wave / sin ** 2) / _R
    mass = _FRACTION * _RHO * _SPHERE_FILM
    stretched = mass * speed * np.array([(e_tt + e_pp) * zero - 2.0 * e_tp, (e_tt + e_pp) - 2.0 * e_pp, zero])     # F
    axis = np.array([-sin, zero, cos])                             # z in (theta, phi, n), right-handed
    carried = mass * speed / (_R * sin) * (-1j * order * moved + np.cross(axis, moved, axis=0))      # R (v0 . grad) u
    found = []
    for rate, (eta, amplitude) in zip(omega, vectors.T):
        flow = rate * (_RHO * eta + (given.flowing + given.stretched) * amplitude) / given.flow      # phi^ / Y
        gradient = flow / _R * np.array([slope, -1j * order * wave / sin, zero])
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


def _drive(film, spec, *kinds, order=1):
    """The model in a frequency response study with a response tensor and further features."""
    film.features[:] = [feature for feature in film.features if feature.type != 'vortex_splitting']
    film.features += [FeatureSpec('chi', 'response_tensor', list(film.features[0].selection)),
                      *(FeatureSpec(f'new_{kind}', kind) for kind in kinds)]
    for physics in spec.physics:
        if 'azimuthal_order' in physics.settings:
            physics.settings['azimuthal_order'] = order
    spec.study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [1e6]})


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
    solid = _totals(results_by_name['solid'])
    # the film alone turns too little of the heavy pair to find its axis
    for name, rows in (('solid', solid), ('heavy', _totals(results_by_name['heavy']))):
        checks.add_error(f'{name}_axis', float(np.abs(np.array(rows['axis_z']) - 1.0).max()), 1e-6)
    checks.add_error('solid_share', float(np.abs(np.array(solid['solid_share']) - _totals(
        results_by_name['halfway'])['solid_share']).max()), 1e-3, found=solid['solid_share'])
    for name, expected in (*_DISK_SPLITTINGS.items(), ('solid', _DISK_SPLITTINGS['halfway']),
                           ('heavy', _HEAVY_SPLITTING)):
        rows = _totals(results_by_name[name])
        for column in ('first_order_splitting', 'solved_splitting'):
            checks.add_error(f'{name}_{column}', float(np.abs(np.array(rows[column]) / expected - 1.0).max()), 5e-3,
                             found=list(rows[column]), expected=expected)
    changes = {'accepted': ('', lambda film, spec: film.features.append(FeatureSpec('loss', 'linear_damping'))),
               'warm': ('', lambda film, spec: film.features.append(FeatureSpec('warm', 'film_temperature'))),
               'warm_light': ('heat of light pushes', lambda film, spec: film.features.append(
                   FeatureSpec('hot', 'light_heating'))),
               'light': ('moves the light by both', lambda film, spec: setattr(
                   spec.study, 'type', QUANTUM_NOISE_STUDY)),
               'filled': ('inside filled volumes is not modelled', lambda film, spec: film.features.append(
                   FeatureSpec('full', 'filled_volume', ['sphere']))),
               'corners': ('corners', lambda film, spec: film.features.append(FeatureSpec('feet', 'corner_helium'))),
               'driven': ('', lambda film, spec: _drive(film, spec)),
               'driven_order': ('azimuthal_order 1 only', lambda film, spec: _drive(film, spec, order=2)),
               'driven_warm': ('push of a solid that warms', lambda film, spec: _drive(film, spec) or film.features
                               .append(FeatureSpec('contact', 'substrate_conductance', ['sphere'], {
                                   'heat_physics': 'heat'}))),
               'driven_corners': ('push of the helium in corners', lambda film, spec: _drive(
                   film, spec, 'corner_helium')),
               'driven_potential': ('give a pressure', lambda film, spec: film.features.append(_drive(
                   film, spec) or FeatureSpec('pull', 'pressure_drive', ['sphere'], {'potential': 1.0}))),
               'driven_alone': ('add the coupling', lambda film, spec: spec.couplings.clear() or _drive(film, spec))}
    for name, (text, change) in changes.items():
        spec = _turning_sphere(1)
        change(spec.physics[0], spec)
        errors = ' | '.join(issue.message for issue in validate(spec) if issue.level == 'error')
        checks.add(f'validation_{name}', text in errors if text else not errors, errors)
    for name, (text, change) in {
            'mirror': ('mirror plane', lambda spec: spec.physics[1].features.append(FeatureSpec(
                'half', 'symmetry', ['x_lo']))),
            'light': ('a flow on a 3D film works in', lambda spec: setattr(
                spec.study, 'type', QUANTUM_NOISE_STUDY)),
            'driven_mirror': ('needs the whole body', lambda spec: _drive(spec.physics[0], spec) or spec.physics[
                1].features.append(FeatureSpec('half', 'symmetry', ['x_lo'])))}.items():
        spec = _solid_disk_model(_TUNED_3D, 1.016e6, 4)
        change(spec)
        errors = ' | '.join(issue.message for issue in validate(spec) if issue.level == 'error')
        checks.add(f'validation_solid_{name}', text in errors, errors)
    return checks.result()


# ---- superfluid_wall_flow_surface (no runs): the same laws in 3D, flows of no symmetry.
# Box with sharp edges, film of uneven thickness d, flow R v0 = n x grad psi (free of sources whatever psi), d(rho_s
# h)/dh other than rho_s, a film 1e4 times faster than the springs. Moved along x, y, z: N X = E, G = 0, no change.
# Turned about them, with one moment of inertia I (the helium that goes along counted): one mode turns about L = int
# R X x v0 dA as at rest, the other two are f_+ - f_- = |L| / (2 pi I) apart.
#
# Sphere, vortices of n_i quanta at a_i, sum n_i = 0: v0 = (kappa / (4 pi R)) sum n_i a_i x e / (1 - a_i . e), e = X
# / R. A wall that slides in itself under a film with rho_s = rho: L (v0 . u) + G^T a = 0 and W = 0 for u = 0 at the
# vortices, else W_kl = R kappa sum n_i a_i . (U_k x U_l)(a_i), the force on them. Errors at 4, 6, 8, 12 cells: flow
# 6e-4, 1.1e-4, 3e-5, 6e-6, force 2.4e-2, 5e-3, 1.6e-3, 3e-4 (vortices at nodes of the mesh; inside an element the
# error of W falls as its size).
#
# The crossing l = 2 of superfluid_vibrating_sphere with its closed solid modes, vortices at the ends of a diagonal:
# the five waves l = 2 of each joint mode split as those of one and two crests on an outline: 2.8e-2, 5e-3 at 4 and 6
# cells; from 8 on the 2e-3 of the higher orders in v0 are left.
#
# The same sphere, stiff, on springs tuned to its film wave l = 1, twice as heavy as its helium, _PUSHED quanta:
# joint modes of motion along a line and film, where the force E of the moving wall on the film counts (without it
# 1496 and 3619 Hz). Values [Hz] of the outline type at order 1.
_PUSHED, _PUSHED_SPLITTINGS = 3, (807.98, 5586.65)
_PLACES, _NET = np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, -1.0, 0.0]]), (2.0, -1.0, -1.0)


def _tangent(space, velocity):
    """Without the part along the normals of the mesh."""
    return velocity - np.einsum('mqc,mqc->mq', velocity, space.normals)[..., None] * space.normals


def _wandering(points, places, quanta):
    """(..., 3) velocity of vortices at the directions `places` of a sphere (header); 0 at the vortices themselves."""
    radius = np.linalg.norm(points, axis=-1, keepdims=True)
    result = np.zeros(points.shape)
    for place, number in zip(places, quanta):
        axis = place / np.linalg.norm(place)
        beside = 1.0 - (points @ axis)[..., None] / radius
        around = number * CIRCULATION_QUANTUM / (4.0 * math.pi) * np.cross(axis, points)
        result += np.divide(around, radius ** 2 * beside, out=np.zeros(points.shape), where=beside > 1e-12)
    return result


def _check_box(checks):
    from ...fem.mesh3d import structured_box_mesh
    from ...solvers.sparse_direct import factorize_host
    from .laws import VanDerWaals
    from .linear import LinearFilm
    from .modes import solve_film_modes
    from .space_surface import surface_film_space
    from .wall_flow import wall_flow
    from .wall_motion import moving_wall
    mesh = structured_box_mesh(*(np.linspace(-0.5 * side, 0.5 * side, 3) for side in _SIDES))
    space = surface_film_space(mesh, np.flatnonzero(mesh.face_elements[:, 1] < 0), np.ones(mesh.n_elements, dtype=bool))
    size = _SIDES[0]
    x, y, z = np.moveaxis(space.points / size, -1, 0)
    shapes = np.concatenate([_translations(space.dof_points), _turns(space.dof_points)], axis=2)
    thickness = _FILM * (1.0 + 0.4 * x + 0.3 * z)
    film = LinearFilm(space, thickness=thickness, restoring=VanDerWaals(_ALPHA).restoring(thickness), density=_RHO,
                      superfluid_density=_FRACTION * _RHO, surface_tension=_SIGMA)
    mass = film.superfluid_density * film.thickness                                                  # R
    lowest = solve_film_modes(film, 0.0, 1).modes[0].omega.real
    first, second, third = space.dof_points.T / size
    stream = first - 0.7 * second + 0.4 * third + first * second - 2.0 * second * third + third ** 2
    velocity = np.cross(space.normals, space.gradients_at_quadrature(stream)) / mass[..., None]
    velocity *= _SLOW * lowest * size / np.abs(velocity).max()
    momentum = np.einsum('mq,mqc->c', space.weights * mass, np.cross(space.points, velocity))        # L
    # the solid that makes one mass and one moment of inertia with the helium that a fast film carries along
    light = moving_wall(film, shapes, np.eye(6), np.eye(6))
    free = np.arange(space.n_dofs) > 0
    factor = factorize_host(film.potential_stiffness[free][:, free], real=True)
    followed = np.column_stack([factor.solve_host(column) for column in light.carried[free].T])
    helium = light.added_mass + light.carried[free].T @ followed
    heavy = 100.0 * helium[0, 0]
    total = np.diag([heavy] * 3 + [0.4 * heavy * size ** 2] * 3)
    rates = _SLOW * lowest * np.array([1.5] * 3 + [1.0] * 3)
    film.add_wall_motion(moving_wall(film, shapes, total - 0.5 * (helium + helium.T), total * rates ** 2))
    film.add_background_flow(velocity, film.superfluid_density * (1.0 + 0.2 * y))
    flow, modes = film.wall_flow, solve_film_modes(film, 1.2 * rates[-1] / (2.0 * math.pi), 6).modes
    found, gyroscope = np.array([mode.omega for mode in modes]), np.linalg.norm(momentum) / total[-1, -1]
    checks.add_error('box_undamped', float(np.abs(found.imag).max()), 0.0)
    checks.add_relative('box_splitting', float((found[2] - found[0]).real), gyroscope, 1e-6)
    checks.add_bound('box_beyond_roundoff', gyroscope / rates[-1], 1e-4, at_least=True)
    checks.add_error('box_others', float(np.abs(found.real[[1, 3, 4, 5]] / rates[[3, 0, 0, 0]] - 1.0).max()), 1e-8)
    axis, turned = modes[1].extra['solid'][3:], float(np.linalg.norm(momentum))
    checks.add_error('box_axis', 1.0 - float(abs(axis @ momentum) / np.linalg.norm(axis)) / turned, 1e-9)
    pushed = film.flow @ space.dof_points                                                             # N X
    checks.add_error('box_flow', float(np.abs(pushed - flow.carried[:, :3]).max() / np.abs(pushed).max()), 1e-9)
    checks.add_error('box_stretching', float(np.abs(flow.stretched).max()) * size ** 2 / turned, 1e-9)
    checks.add_error('box_moved_turning', float(np.abs(flow.turning[:3]).max()) * size / turned, 1e-9)
    try:
        wall_flow(film, velocity + 1e-3 * np.abs(velocity).max() * space.normals, velocity)
        said = ''
    except ValueError as error:
        said = str(error)
    checks.add('flow_off_the_surface', 'must be tangent' in said, said)


def _check_vortices(checks):
    from .linear import LinearFilm
    from .wall_motion import moving_wall
    _, space = _ball(6, _R)
    points = space.dof_points

    def slides(points):
        """Three tangent fields, then the same times prod (1 - a_i . e)^2: 0 at the vortices."""
        normal = points / np.linalg.norm(points, axis=1)[:, None]
        x, y, z = normal.T
        fields = np.stack([np.stack([1.0 + y, 0.5 * z, x * y], axis=1), np.stack([z, 1.0 - x, 0.3 + y], axis=1),
                           np.stack([x * z, -0.6 + z, 1.0 + 0.5 * x], axis=1)], axis=2)
        fields = fields - normal[:, :, None] * np.einsum('nck,nc->nk', fields, normal)[:, None]
        still = np.prod([(1.0 - normal @ (place / np.linalg.norm(place))) ** 2 for place in _PLACES], axis=0)
        return np.concatenate([fields, fields * still[:, None, None]], axis=2)
    film = LinearFilm(space, thickness=_SPHERE_FILM, density=_RHO, surface_tension=0.0, restoring=1.0,
                      superfluid_density=_RHO)
    shapes = slides(points)
    film.add_wall_motion(moving_wall(film, shapes, np.eye(6), np.eye(6)))
    film.add_background_flow(_tangent(space, _wandering(space.points, _PLACES, _NET)))
    potential = np.einsum('nc,nck->nk', _wandering(points, _PLACES, _NET), shapes[:, :, 3:])         # v0 . u
    flux = potential.T @ (film.potential_stiffness @ potential)
    left = potential.T @ film.wall_flow.stretched[3:].T
    checks.add_error('slide_flow', float(np.abs(flux + left).max() / np.abs(flux).max()), 1e-3)
    axes = _PLACES / np.linalg.norm(_PLACES, axis=1)[:, None]
    there = slides(_R * axes)
    forces = _RHO * _SPHERE_FILM * CIRCULATION_QUANTUM * np.einsum(
        'v,vc,vcij->ij', _NET, axes, np.cross(there[:, :, :, None], there[:, :, None, :], axis=1))
    checks.add_error('slide_force', float(np.abs(film.wall_flow.turning - forces).max() / np.abs(forces).max()), 1e-2)


def _check_joint(checks):
    """The crossing l = 2 with Y = e . Q e, u = grad_Omega Y = 2 (Q e - Y e)."""
    from .linear import LinearFilm
    from .modes import solve_film_modes
    from .wall_motion import moving_wall
    _, space = _ball(6, _R)
    given, normal = _coefficients_of(2), space.dof_points / _R
    across = given.flowing / (_FRACTION * _RHO * _SPHERE_FILM * 6.0 / _R)
    half, forms = 0.5 * math.sqrt(3.0), np.zeros((5, 3, 3))
    forms[[0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]] = half
    forms[3], forms[4] = np.diag([half, -half, 0.0]), np.diag([-0.5, -0.5, 1.0])
    slope = np.einsum('kab,nb->nak', forms, normal)
    wave = np.einsum('na,nak->nk', normal, slope)[:, None]
    shapes = given.w * wave * normal[:, :, None] + 2.0 * across * (slope - wave * normal[:, :, None])
    ends = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    restoring = 3.0 * _ALPHA / _SPHERE_FILM ** 4 - 2.0 * _SIGMA / (_RHO * _R ** 2)                   # bent wall

    def joint(shapes, mass, square, quanta, target):
        """[rad/s] (2, k) of the joint modes near target [rad/s] of k modes of one mass and one W^2."""
        count = shapes.shape[2]
        film = LinearFilm(space, thickness=_SPHERE_FILM, density=_RHO, surface_tension=_SIGMA, restoring=restoring,
                          superfluid_density=_FRACTION * _RHO)
        film.add_wall_motion(moving_wall(film, shapes, mass * np.eye(count), mass * square * np.eye(count)))
        film.add_background_flow(_tangent(space, _wandering(space.points, ends, (quanta, -quanta))))
        omega = np.array([mode.omega for mode in solve_film_modes(film, target / (2.0 * math.pi), 2 * count).modes])
        checks.add_error(f'sphere_undamped_{count}', float(np.abs(omega.imag).max()), 0.0)
        return omega.real.reshape(2, count)
    omega = joint(shapes, 1.0, given.square, _QUANTA, 0.9999 * _film_wave())
    found = np.stack([omega[:, 3] - omega[:, 1], omega[:, 4] - omega[:, 0]], axis=1) / (2.0 * math.pi)
    expected = np.sort([_sphere_splittings(1), _sphere_splittings(2)], axis=0).T
    checks.add_error('sphere_splittings', float(np.abs(found / expected - 1.0).max()), 1e-2, found=found.tolist(),
                     expected=expected.tolist())
    wave = 2.0 / _R ** 2                                                                             # l (l + 1) / R^2
    square = _FRACTION * _SPHERE_FILM * wave * (restoring + _SIGMA / _RHO * wave)
    heavy = 2.0 * _RHO * _SPHERE_FILM * 4.0 * math.pi * _R ** 2
    omega = joint(_translations(space.dof_points), heavy, square, _PUSHED, 0.9 * math.sqrt(square))
    found = (omega[:, 2] - omega[:, 0]) / (2.0 * math.pi)
    checks.add_error('sphere_pushed', float(np.abs(found / _PUSHED_SPLITTINGS - 1.0).max()), 1e-3, found=found.tolist())


def _check_surface(results_by_name):
    checks = SubChecks()
    _check_box(checks)
    _check_vortices(checks)
    _check_joint(checks)
    return checks.result()


SUPERFLUID_WALL_FLOW_CASES = (
    SelfTestCase(
        'superfluid_wall_flow_rigid', 'Vortex on a moving body: no splitting, gyroscope',
        'A coated ring with a current around it on a spring under a much faster film, waves with one crest around the '
        'axis: moved across the axis as a whole its two senses keep one frequency (1e-10); tilted it is a gyroscope, '
        'f(+m) - f(-m) = L_z / (2 pi I) to 1e-6; no damping.',
        no_runs, _check_rigid),
    SelfTestCase(
        'superfluid_wall_flow_surface', 'Vortices on moving bodies in 3D: gyroscope, sliding wall, sphere',
        'A coated box with an uneven film and a flow without symmetry on springs under a much faster film: moved as '
        'a whole nothing changes, turned it is a gyroscope about L (splitting |L| / (2 pi I) to 1e-6). A sphere with '
        'three vortices whose wall slides in itself: the film with rho_s = rho stays (1e-3), the force on the '
        'vortices (1e-2). The joint modes of superfluid_vibrating_sphere_flow with one and two crests, all ten at '
        'once, vortices on a diagonal (1e-2); a sphere on springs that meet its film wave l = 1 as on an outline '
        '(1e-3).',
        no_runs, _check_surface),
    SelfTestCase(
        'superfluid_vibrating_sphere_flow', 'Vortices on a vibrating sphere and disk (r, z), and on the disk in 3D',
        'The crossing of superfluid_vibrating_sphere with vortices at the poles: splitting of each joint mode against '
        'a quadrature over the closed modes, first order against two solves with flow (1e-2 each), the opposite sign '
        'for opposite quanta. A wall that slides in itself leaves a film with rho_s = rho alone (1e-3). A disk on a '
        'post with a vortex on the axis and one halfway out, each joint mode by itself (5e-3). The same disk in 3D '
        'with one vortex halfway out: splitting (5e-3), solid_share (1e-3), axis, also of a pair 98.8 % solid (thick '
        'film). Refused models.',
        _flow_specs, _check_flow),
)
