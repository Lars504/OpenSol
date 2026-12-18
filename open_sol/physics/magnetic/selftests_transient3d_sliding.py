"""Self-tests of the rotating sliding interface of magnetic_fields_transient_3d (sliding3d, add_sliding_interface):
a structured polar slab (fem.prism_layers.polar_prism_mesh, one z layer, insulation on z_lo / z_hi so A = A_z z: a
2D field) inside an ideal-iron cylinder (the bare outer faces: n x H = 0), the rotor the elements inside the sliding
radius, linear elements with backward Euler (no conductor: every step is the static field of its rotor position).
- A uniformly magnetised PM rotor (remanence along x, mu_r 1): A_z = (B_r a^2 / 2)(r / R^2 + 1 / r) sin(phi - theta)
  outside the magnet; the stator field at step m is the first step's turned by (m - 1) pitches (the mesh is invariant:
  round-off), the rotor's (rotor axes) is unchanged, the stator field matches the closed form, the energy stays, the
  trapezoid tie work vanishes and the balance closes.
- The half model (180 deg antiperiodic about the axis) reproduces the full model's stator field and energy (the wrap and
  its signs).
- Rotor magnet plus a stator magnet ring [R1, R2] along x: the uniform B_s = B_rs (R2^2 - R1^2) / (2 R^2) in the bore
  turns the rotor by T = -pi a^2 L (B_rr / mu0) B_s sin theta: the Maxwell-stress torque and the tie work against it.
- drive_off_side alone (a drive field moved off the rotor: zero there, every face circulation kept; refused when not
  curl-free there) and the refusals (not step-locked, a surface not meshed with the given segments, a conductor at the
  surface).
Scripted CPU cases (specs() empty); registered by definition_transient3d."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks

_MM = 1e-3
_RADII = tuple(value * _MM for value in (0.0, 5.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0))
_MAGNET, _SLIDING, _OUTER = 10.0 * _MM, 14.0 * _MM, 25.0 * _MM   # rotor magnet, sliding surface, iron cylinder
_RING = (18.0 * _MM, 22.0 * _MM)        # stator magnet ring (case C)
_HEIGHT = 10.0 * _MM
_SEGMENTS = 32                          # angular cells = sliding segments (pitch 11.25 deg)
_STEP = 1e-3                            # s
_SPEED = 60.0 / (_SEGMENTS * _STEP)     # rpm: one segment per step
_REMANENCE, _RING_REMANENCE = 1.0, 0.8  # T
_STEPS = 4
_ROUND_OFF = 1e-8                       # invariance / half vs full: one discrete problem, direct solves
_FIELD_AMPLITUDE = 0.05                 # projection of the stator B on the closed form (linear elements, 32 cells)
_FIELD_RESIDUAL = 0.25                  # relative L2 misfit of the stator B (B constant per element)
_TORQUE_TOLERANCE = 0.1                 # x the torque amplitude: the face stress of constant-B elements
_WORK_TOLERANCE = 0.1                   # tie work against the closed-form integral of the torque
_BALANCE_TOLERANCE = 1e-7               # |energy_balance_error| / energy
_STATIC_WORK = 1e-6                     # |mechanical_energy| / energy of the lone rotor (gauge energy share)


def _mesh(half=False):
    from ...fem.prism_layers import polar_prism_mesh
    return polar_prism_mesh(_RADII, _SEGMENTS, (0.0, _HEIGHT), cells=_SEGMENTS // 2 if half else None)


def _polar(points):
    return np.hypot(points[:, 0], points[:, 1]), np.arctan2(points[:, 1], points[:, 0])


def _properties(mesh, ring):
    radius, _ = _polar(mesh.centroids())
    magnet = radius < _MAGNET
    count = mesh.n_elements
    properties = {name: np.ones(count, dtype=np.float32) for name in ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')}
    remanence_x = np.where(magnet, _REMANENCE, 0.0)
    if ring:
        remanence_x = np.where((radius > _RING[0]) & (radius < _RING[1]), _RING_REMANENCE, remanence_x)
    properties['remanence_x'] = remanence_x.astype(np.float32)
    return properties


def _assign(domain, properties):
    materials = domain.materials
    materials.add_properties(dict.fromkeys(properties, 0.0))
    for name, values in properties.items():
        materials.assign(name, None, values)


def _physics(mesh, properties, half=False, segments=_SEGMENTS, speed=_SPEED, initial_angle=0.0):
    """An unfinalised MagneticTransientFEMPhysics3D with the rotor (centroids inside the sliding radius)."""
    from ...fem.domain3d import TetrahedronDomain
    from .periodic import periodic_condition
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D
    domain = TetrahedronDomain(mesh, backend='cpu')
    physics = MagneticTransientFEMPhysics3D(domain, _STEP, discretization='linear', time_scheme='backward_euler')
    _assign(domain, properties)
    if half:
        physics.add_periodic_condition(periodic_condition(
            'half', ['y_lo'], {'source_face': 'y_lo', 'periodicity': 'antiperiodic', 'transform': 'rotation',
                               'sector_angle': 180.0, 'axis': 'z', 'centre_x': 0.0, 'centre_y': 0.0, 'centre_z': 0.0},
            mesh.window))
    rotor = _polar(mesh.centroids())[0] < _SLIDING
    physics.add_sliding_interface('rotor', rotor, 'z', (0.0, 0.0, 0.0), segments, speed, initial_angle)
    return physics


def _run(physics, steps=_STEPS):
    """[(element B (n, 3), scalars)] after each step."""
    physics.finalize()
    records = []
    for index in range(steps):
        physics.step(index * _STEP, _STEP)
        flux = np.stack([physics._element_values[f'B_{axis}'] for axis in 'xyz'], axis=1)
        records.append((flux.copy(), physics.scalars()))
    return records


def _turned(vectors, angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.column_stack([cosine * vectors[:, 0] - sine * vectors[:, 1], sine * vectors[:, 0]
                            + cosine * vectors[:, 1], vectors[:, 2]])


def _match(source, target):
    """Index into target of each source point (nearest)."""
    from scipy.spatial import cKDTree
    distance, nearest = cKDTree(target).query(source)
    if distance.max() > 1e-9:
        raise RuntimeError(f'sliding self-test: an element centroid has no image ({distance.max():.3g} m)')
    return nearest


def _pm_field(points, theta):
    """Closed-form B (n, 3) of the rotor magnet at angle theta outside it (ideal iron at the outer radius)."""
    radius, phi = _polar(points)
    scale = 0.5 * _REMANENCE * _MAGNET ** 2
    radial = scale * (1.0 / _OUTER ** 2 + 1.0 / radius ** 2) * np.cos(phi - theta)
    tangential = scale * (1.0 / radius ** 2 - 1.0 / _OUTER ** 2) * np.sin(phi - theta)
    return np.column_stack([radial * np.cos(phi) - tangential * np.sin(phi),
                            radial * np.sin(phi) + tangential * np.cos(phi), np.zeros(radius.size)])


def _check_rotor(_):
    """Case A (full) and B (half model)."""
    pitch = 2.0 * math.pi / _SEGMENTS
    mesh = _mesh()
    centroids = mesh.centroids()
    radius = _polar(centroids)[0]
    stator, rotor = np.flatnonzero(radius > _SLIDING), np.flatnonzero(radius < _SLIDING)
    records = _run(_physics(mesh, _properties(mesh, ring=False)))
    checks = SubChecks()
    first = records[0][0]
    invariance, frame = 0.0, 0.0
    scale = float(np.abs(first).max())
    for step, (flux, _) in enumerate(records[1:], start=1):
        image = _match(_turned(centroids[stator], step * pitch), centroids)
        invariance = max(invariance, float(np.abs(flux[image] - _turned(first[stator], step * pitch)).max()) / scale)
        frame = max(frame, float(np.abs(flux[rotor] - first[rotor]).max()) / scale)
    checks.add_error('stator_field_turns', invariance, _ROUND_OFF)
    checks.add_error('rotor_frame_field_stays', frame, _ROUND_OFF)
    flux, scalars = records[-1]
    theta = _STEPS * pitch
    exact = _pm_field(centroids[stator], theta)
    weights = mesh.volumes(stator)[:, None]
    amplitude = float(np.sum(weights * flux[stator] * exact) / np.sum(weights * exact * exact))
    residual = math.sqrt(float(np.sum(weights * (flux[stator] - exact) ** 2) / np.sum(weights * exact ** 2)))
    checks.add_error('stator_field_amplitude', abs(amplitude - 1.0), _FIELD_AMPLITUDE, amplitude=amplitude)
    checks.add_error('stator_field_residual', residual, _FIELD_RESIDUAL)
    energy = scalars['energy']
    checks.add_relative('energy_stays', energy, records[0][1]['energy'], _ROUND_OFF)
    checks.add_error('static_tie_work', abs(scalars['mechanical_energy']) / energy, _STATIC_WORK)
    checks.add_error('balance', abs(scalars['energy_balance_error']) / energy, _BALANCE_TOLERANCE)
    checks.add_relative('angle', scalars['rotor_angle'], math.degrees(theta), 1e-12)
    # B: the half model (180 deg antiperiodic) against the full one
    half_mesh = _mesh(half=True)
    half_records = _run(_physics(half_mesh, _properties(half_mesh, ring=False), half=True))
    half_centroids = half_mesh.centroids()
    half_stator = np.flatnonzero(_polar(half_centroids)[0] > _SLIDING)
    image = _match(half_centroids[half_stator], centroids)
    worst = max(float(np.abs(half_flux[half_stator] - full_flux[image]).max())
                for (half_flux, _), (full_flux, _) in zip(half_records, records)) / scale
    checks.add_error('half_model_field', worst, _ROUND_OFF)
    checks.add_relative('half_model_energy', half_records[-1][1]['energy'], energy, _ROUND_OFF)
    checks.add_error('half_model_balance', abs(half_records[-1][1]['energy_balance_error']) / energy,
                     _BALANCE_TOLERANCE)
    return checks.result(energy=energy, elements=[mesh.n_elements, half_mesh.n_elements])


def _check_torque(_):
    """Case C: rotor magnet in the uniform bore field of a stator magnet ring."""
    pitch = 2.0 * math.pi / _SEGMENTS
    start = 4 * pitch   # 45 deg: sin theta large over the run
    mesh = _mesh()
    records = _run(_physics(mesh, _properties(mesh, ring=True), initial_angle=math.degrees(start)), steps=3)
    bore = _RING_REMANENCE * (_RING[1] ** 2 - _RING[0] ** 2) / (2.0 * _OUTER ** 2)
    amplitude = math.pi * _MAGNET ** 2 * _HEIGHT * _REMANENCE / MU0 * bore   # T = -amplitude sin theta
    checks = SubChecks()
    worst = 0.0
    for step, (_, scalars) in enumerate(records, start=1):
        theta = start + step * pitch
        worst = max(worst, abs(scalars['rotor_torque'] + amplitude * math.sin(theta)) / amplitude)
    checks.add_error('maxwell_torque', worst, _TORQUE_TOLERANCE)
    angles = [start + step * pitch for step in (1, len(records))]
    work = records[-1][1]['mechanical_energy'] - records[0][1]['mechanical_energy']
    expected = amplitude * (math.cos(angles[1]) - math.cos(angles[0]))   # int T dtheta
    checks.add_error('tie_work', abs(work - expected) / abs(expected), _WORK_TOLERANCE, work=work, expected=expected)
    energy = records[-1][1]['energy']
    checks.add_error('balance', abs(records[-1][1]['energy_balance_error']) / abs(energy), _BALANCE_TOLERANCE)
    return checks.result(torque_amplitude=amplitude, torques=[scalars['rotor_torque'] for _, scalars in records])


def _check_drive_and_refusals(_):
    """drive_off_side on the polar mesh and the refusals of add_sliding_interface / the build."""
    from .sliding3d import drive_off_side
    mesh = _mesh()
    rotor = _polar(mesh.centroids())[0] < _SLIDING
    edges = mesh.edges.astype(np.int64)
    random = np.random.default_rng(7)
    potential = random.standard_normal(mesh.n_points)
    rotor_nodes = np.zeros(mesh.n_points, dtype=bool)
    rotor_nodes[mesh.tets[rotor]] = True
    values = potential[edges[:, 1]] - potential[edges[:, 0]]   # curl-free everywhere
    off_rotor = ~(rotor_nodes[edges[:, 0]] | rotor_nodes[edges[:, 1]])
    values[off_rotor] += random.standard_normal(int(off_rotor.sum()))   # a current outside the rotor
    radius = _polar(mesh.points)[0]
    natural = np.abs(radius - _OUTER) < 1e-9   # the bare iron cylinder (z faces: insulation)
    moved = drive_off_side(mesh, values, rotor, natural, 'sliding self-test')
    n_points = np.int64(mesh.n_points)
    keys = edges[:, 0] * n_points + edges[:, 1]
    faces = np.sort(mesh.faces.astype(np.int64), axis=1)

    def circulation(edge_values):
        def edge(a, b):
            return edge_values[np.searchsorted(keys, faces[:, a] * n_points + faces[:, b])]
        return edge(0, 1) + edge(1, 2) - edge(0, 2)

    rotor_edges = np.unique(mesh.element_edges[rotor])
    checks = SubChecks()
    checks.add('zero_on_rotor', not np.any(moved[rotor_edges]), float(np.abs(moved[rotor_edges]).max()))
    checks.add_error('circulations_kept', float(np.abs(circulation(moved) - circulation(values)).max()), 1e-10)
    checks.add_error('natural_nodes_untouched', float(np.abs(moved - values)[
        natural[edges[:, 0]] & natural[edges[:, 1]]].max(initial=0.0)), 1e-12)
    looped = values.copy()
    looped[rotor_edges[0]] += 1.0   # a circulation inside the rotor: not curl-free
    checks.add_raises('refuses_rotor_current', lambda: drive_off_side(mesh, looped, rotor, natural, 'self-test'))
    properties = _properties(mesh, ring=False)
    checks.add_raises('refuses_not_step_locked', lambda: _physics(mesh, properties, speed=0.5 * _SPEED))
    checks.add_raises('refuses_other_segments',
                      lambda: _physics(mesh, properties, segments=12, speed=60.0 / (12 * _STEP)).finalize())
    radius = _polar(mesh.centroids())[0]
    conducting = dict(properties, sigma_dc_xx=np.where((radius > 14.0 * _MM) & (radius < 16.0 * _MM), 1e6,
                                                         0.0).astype(np.float32))
    checks.add_raises('refuses_conductor_at_surface', lambda: _physics(mesh, conducting).finalize())
    return checks.result(edges=int(mesh.n_edges))


_NOTE = ('Polar slab of polar_prism_mesh (radii ' + ', '.join(f'{value / _MM:g}' for value in _RADII) + f' mm, '
         f'{_SEGMENTS} angular cells, one {_HEIGHT / _MM:g} mm layer, insulation on z, the bare outer cylinder an '
         f'ideal iron boundary), rotor inside {_SLIDING / _MM:g} mm, linear elements, backward Euler, one segment per '
         f'step of {_STEP:g} s. error = number of failed sub-checks, tolerance 0.')

TRANSIENT_3D_SLIDING_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_sliding_pm_rotor',
        label='Magnetic fields transient 3D: PM rotor turning across a sliding interface (full and half model)',
        description=(
            f'CPU, scripted: a {_MAGNET / _MM:g} mm PM rotor ({_REMANENCE:g} T along x) turning {_STEPS} segments. '
            f'Stator B at step m = the first step\'s turned by m - 1 pitches and the rotor-frame B unchanged '
            f'({_ROUND_OFF:g}), the stator B against the closed form (projection {_FIELD_AMPLITUDE:g}, L2 '
            f'{_FIELD_RESIDUAL:g}), energy constant, the trapezoid tie work ~0 ({_STATIC_WORK:g} of the energy), '
            f'the balance ({_BALANCE_TOLERANCE:g}), the angle; a 180 deg antiperiodic half model gives the same '
            f'stator B and energy ({_ROUND_OFF:g}). {_NOTE}'),
        specs=lambda: {}, check=_check_rotor, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_torque',
        label='Magnetic fields transient 3D: sliding-interface torque on a PM rotor in a stator magnet field',
        description=(
            f'CPU, scripted: the PM rotor from 45 deg plus a stator ring {_RING[0] / _MM:g}-{_RING[1] / _MM:g} mm '
            f'({_RING_REMANENCE:g} T along x): T = -pi a^2 L (B_r / mu0) B_s sin theta with the bore field B_s = '
            f'B_rs (R2^2 - R1^2) / (2 R^2); the Maxwell-stress torque per step ({_TORQUE_TOLERANCE:g} of its '
            f'amplitude), the tie work of steps 2-3 against int T dtheta ({_WORK_TOLERANCE:g}), the balance. {_NOTE}'),
        specs=lambda: {}, check=_check_torque, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_sliding_rules',
        label='Magnetic fields transient 3D: sliding-interface coil drive field and refusals',
        description=(
            'CPU, scripted: drive_off_side moves a drive field T (curl-free on the rotor) off the rotor: zero on '
            'every rotor edge, every face circulation (the current) kept to 1e-10, unchanged on the natural outer '
            'faces; refused with a circulation inside the rotor. Refusals: a rotor not step-locked, a surface not '
            f'meshed with the given segments, a conductor touching the surface. {_NOTE}'),
        specs=lambda: {}, check=_check_drive_and_refusals, max_wall_time=60.0),
)
