"""Self-test of charged_particle_tracing (tracer.py through the physics): an electron gyrating in a uniform B (radius,
quarter-period end point, energy to round-off), electrons accelerated between plates (final energy e V, relativistic
transit time, the collector's count), the relativistic E x B cycloid over one period (cusp at rest, drift distance),
the same gyration about the axis of an axisymmetric model and the cycloid on tetrahedra; uniform fields from
electrostatics / magnetostatics(_3d) runs; straight beams at walls (a specular circular cavity, an absorbing slab and
the dwell time under adaptive steps, the max_steps warning). Specs built fresh, no physics imports. Registered by
definition.register."""
import math

from ...core.constants import C0, ELECTRON_MASS, ELEMENTARY_CHARGE, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import scaled_worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

TYPE_NAME = 'charged_particle_tracing'   # = definition.TYPE_NAME (selftests never import the definition)
_ELECTROSTATICS = 'electrostatics'
_MAGNETOSTATICS = 'magnetostatics'
_MAGNETOSTATICS_3D = 'magnetostatics_3d'
_MM = 1e-3
# uniform fields: V0 across L along x (E = -V0 / L x), B0 along y (planar, 3D) / the axis (axisymmetric); every field
# is exact in the P2 spaces of the sources (tetrahedra: B read at the point from magnetostatics_3d's corner table, the
# pointwise path of quadratic elements), so the errors are the pusher's: Boris at T / 400 (omega dt = 2 pi / 400:
# radius ~ (omega dt)^2 / 8 = 3e-5, phase (omega dt)^3 / 12 per step), hit times by bisection (exact in a uniform E)
_LENGTH = 40.0 * _MM
_HEIGHT = 20.0 * _MM
_VOLTAGE = 10e3
_FLUX = 0.05
_CELL = 5.0 * _MM
_ENERGY = 10e3                 # eV, gyration runs
_STEPS = 400                   # Boris steps per gyration period
_GYRATION_START = (5.0 * _MM, 10.0 * _MM)
_DRIFT_START = (20.0 * _MM, 10.0 * _MM)
_AXIAL_HEIGHT = 10.0 * _MM
_AXIS_WIDTH = 15.0 * _MM
_PLATE_PARTICLES = 4
_PLATE_STEP = 1e-12            # s
_PLATE_MAX_TIME = 5e-9         # s (transit ~0.8 ns)
_POSITION_TOLERANCE = 1e-3     # x the gyration radius / cycloid width
_DRIFT_TOLERANCE = 1e-3        # relative drift distance
_ENERGY_TOLERANCE = 1e-11      # relative: Boris in a pure B (round-off of 100 rotations)
_PLATE_ENERGY_TOLERANCE = 1e-6   # relative e V0 (start offset 1e-9 x the window diagonal)
_PLATE_TIME_TOLERANCE = 1e-5     # relative transit time


def _gyration():
    """(momentum per mass u [m/s], radius r_c [m], period T [s]) of a _ENERGY electron in _FLUX."""
    energy = _ENERGY * ELEMENTARY_CHARGE
    rest = ELECTRON_MASS * C0 * C0
    u = math.sqrt(energy * (energy + 2.0 * rest)) / (ELECTRON_MASS * C0)
    gamma = math.sqrt(1.0 + (u / C0) ** 2)
    cyclotron = ELEMENTARY_CHARGE * _FLUX / ELECTRON_MASS
    return u, u / cyclotron, 2.0 * math.pi * gamma / cyclotron


def _drift():
    """(drift speed v_d [m/s], lab period T = 2 pi gamma_d^3 m / (e B) [s], cycloid width 2 v_d / omega [m]) from rest in
    crossed E = V0 / L and B0 (relativistic: the drift frame sees B / gamma_d and no E)."""
    field = _VOLTAGE / _LENGTH
    speed = field / _FLUX
    gamma = 1.0 / math.sqrt(1.0 - (speed / C0) ** 2)
    cyclotron = ELEMENTARY_CHARGE * _FLUX / ELECTRON_MASS
    return speed, 2.0 * math.pi * gamma ** 3 / cyclotron, 2.0 * speed / cyclotron


def _plates():
    """(final kinetic energy [eV], transit time [s]) of an electron from rest across V0: p = e E t."""
    energy = _VOLTAGE * ELEMENTARY_CHARGE
    momentum = math.sqrt(energy * (energy + 2.0 * ELECTRON_MASS * C0 * C0)) / C0
    return _VOLTAGE, momentum / (ELEMENTARY_CHARGE * _VOLTAGE / _LENGTH)


def _point_release(point, energy, vector):
    return FeatureSpec('beam', 'point_release', [point], {'count': 1, 'energy': energy, 'direction': 'vector',
                                                          'dir_x': vector[0], 'dir_y': vector[1],
                                                          'dir_z': vector[2]})


def _particles(name, electric, magnetic, features, max_time, step, geometry='planar', **extra):
    settings = {'electric_field_physics': electric, 'magnetic_field_physics': magnetic, 'max_time': max_time,
                'time_step': step, 'max_steps': 100_000, **extra}
    if geometry != 'planar':
        settings['geometry'] = geometry
    return PhysicsSpec(name, TYPE_NAME, settings=settings, features=features)


def _held():
    return [FeatureSpec('low', 'voltage', ['x_lo'], {'voltage': 0.0}),
            FeatureSpec('high', 'voltage', ['x_hi'], {'voltage': _VOLTAGE})]


def _planar_spec():
    """cyclotron (B only), plates (E only, 4 electrons from x_lo at rest, collector x_hi) and drift (both)."""
    _, _, period = _gyration()
    _, drift_period, _ = _drift()
    return ModelSpec(
        title='Self-test: charged particles in uniform E and B (planar triangles)',
        domain=DomainSpec(size_x=_LENGTH, size_y=_HEIGHT),
        geometry=[GeometrySpec('p_gyration', 'point', {'x': _GYRATION_START[0], 'y': _GYRATION_START[1]}),
                  GeometrySpec('p_drift', 'point', {'x': _DRIFT_START[0], 'y': _DRIFT_START[1]})],
        physics=[PhysicsSpec(_ELECTROSTATICS, _ELECTROSTATICS, features=_held()),
                 PhysicsSpec(_MAGNETOSTATICS, _MAGNETOSTATICS, features=[
                     FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _FLUX})]),
                 _particles('cyclotron', None, _MAGNETOSTATICS, [_point_release('p_gyration', _ENERGY, (1, 0, 0))],
                            period / 4.0, period / _STEPS),
                 _particles('plates', _ELECTROSTATICS, None, [
                     FeatureSpec('cathode', 'boundary_release', ['x_lo'], {'count': _PLATE_PARTICLES, 'energy': 0.0,
                                                                         'direction': 'normal', 'current': 1e-3}),
                     FeatureSpec('collector', 'particle_wall', ['x_hi'], {'interaction': 'stop'})],
                     _PLATE_MAX_TIME, _PLATE_STEP),
                 _particles('drift', _ELECTROSTATICS, _MAGNETOSTATICS, [_point_release('p_drift', 0.0, (1, 0, 0))],
                            drift_period, drift_period / _STEPS)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec(f'plates_collector_{key}', f'plates_collector_{key}', [], 'expression')
                        for key in ('fraction', 'current', 'mean_energy')])


def _axisymmetric_spec():
    """An electron launched azimuthally at r = r_c in an axial B0 circles the axis (no wall)."""
    _, radius, period = _gyration()
    return ModelSpec(
        title='Self-test: charged particle circling the axis (axisymmetric triangles)',
        domain=DomainSpec(size_x=_AXIS_WIDTH, size_y=_HEIGHT),
        geometry=[GeometrySpec('p_orbit', 'point', {'x': radius, 'y': _AXIAL_HEIGHT})],
        physics=[PhysicsSpec(_MAGNETOSTATICS, _MAGNETOSTATICS, settings={'geometry': 'axisymmetric'}, features=[
                     FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _FLUX})]),
                 _particles('orbit', None, _MAGNETOSTATICS, [_point_release('p_orbit', _ENERGY, (0, 0, 1))],
                            period / 4.0, period / _STEPS, geometry='axisymmetric')],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY))


def _tetrahedra_spec():
    """The crossed-field cycloid on tetrahedra (electrostatics + magnetostatics_3d, B0 along y)."""
    _, drift_period, _ = _drift()
    centre = _HEIGHT / 2.0
    return ModelSpec(
        title='Self-test: charged particle E x B drift (tetrahedra)',
        domain=DomainSpec(size_x=_LENGTH, size_y=_HEIGHT, size_z=_HEIGHT),
        geometry=[GeometrySpec('p_drift', 'point', {'x': _DRIFT_START[0], 'y': centre, 'z': centre})],
        physics=[PhysicsSpec(_ELECTROSTATICS, _ELECTROSTATICS, features=_held()),
                 PhysicsSpec(_MAGNETOSTATICS_3D, _MAGNETOSTATICS_3D, features=[
                     FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _FLUX, 'B_z': 0.0})]),
                 _particles('drift', _ELECTROSTATICS, _MAGNETOSTATICS_3D, [_point_release('p_drift', 0.0, (1, 0, 0))],
                            drift_period, drift_period / _STEPS)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY))


def _columns(table) -> dict:
    """{column: list of the rows' values} of a table result."""
    return {name: [row[index] for row in table['rows']] for index, name in enumerate(table['columns'])}


def _check(results_by_name):
    """Each quantity against its closed form over its tolerance (module comments); error = the worst ratio."""
    errors, tolerances, details = {}, {}, {}

    def record(name, measured, expected, error, tolerance):
        errors[name], tolerances[name] = abs(error), tolerance
        details[name] = {'measured': measured, 'expected': expected}

    _, radius, _ = _gyration()
    speed, drift_period, width = _drift()
    planar = results_by_name['planar']
    cyclotron = _columns(planar.result('cyclotron', 'beam'))
    end_x, end_z = cyclotron['end_x'][0], cyclotron['end_z'][0]
    record('cyclotron_x', end_x, _GYRATION_START[0] + radius, (end_x - _GYRATION_START[0] - radius) / radius,
           _POSITION_TOLERANCE)
    record('cyclotron_z', end_z, -radius, (end_z + radius) / radius, _POSITION_TOLERANCE)
    start, end = cyclotron['start_energy'][0], cyclotron['end_energy'][0]
    record('cyclotron_energy', end, start, end / start - 1.0, _ENERGY_TOLERANCE)
    plates = _columns(planar.result('plates', 'cathode'))
    final_energy, transit = _plates()
    for row in range(_PLATE_PARTICLES):
        record(f'plates_energy_{row}', plates['end_energy'][row], final_energy,
               plates['end_energy'][row] / final_energy - 1.0, _PLATE_ENERGY_TOLERANCE)
        record(f'plates_time_{row}', plates['end_time'][row], transit, plates['end_time'][row] / transit - 1.0,
               _PLATE_TIME_TOLERANCE)
        record(f'plates_wall_{row}', plates['wall'][row], 'collector', float(plates['wall'][row] != 'collector'), 0.5)
    derived = planar.summary()['derived']
    record('plates_collector_fraction', derived['plates_collector_fraction'], 1.0,
           derived['plates_collector_fraction'] - 1.0, 1e-12)
    record('plates_collector_current', derived['plates_collector_current'], -1e-3,
           derived['plates_collector_current'] / -1e-3 - 1.0, 1e-12)
    record('plates_collector_mean_energy', derived['plates_collector_mean_energy'], final_energy,
           derived['plates_collector_mean_energy'] / final_energy - 1.0, _PLATE_ENERGY_TOLERANCE)
    runs = [('planar_drift', planar, _DRIFT_START[0], 0.0)]
    if 'tetrahedra' in results_by_name:
        runs.append(('tetrahedra_drift', results_by_name['tetrahedra'], _DRIFT_START[0], _HEIGHT / 2.0))
    for label, results, x0, z0 in runs:
        drift = _columns(results.result('drift', 'beam'))
        end_x, end_z = drift['end_x'][0], drift['end_z'][0]
        record(f'{label}_x', end_x, x0, (end_x - x0) / width, _POSITION_TOLERANCE)
        record(f'{label}_z', end_z, z0 - speed * drift_period, (z0 - end_z) / (speed * drift_period) - 1.0,
               _DRIFT_TOLERANCE)
    if 'axisymmetric' in results_by_name:
        orbit = _columns(results_by_name['axisymmetric'].result('orbit', 'beam'))
        record('orbit_r', orbit['end_r'][0], radius, orbit['end_r'][0] / radius - 1.0, _POSITION_TOLERANCE)
        record('orbit_phi', orbit['end_phi'][0], math.pi / 2.0, orbit['end_phi'][0] / (math.pi / 2.0) - 1.0,
               _POSITION_TOLERANCE)
        record('orbit_z', orbit['end_z'][0], _AXIAL_HEIGHT, (orbit['end_z'][0] - _AXIAL_HEIGHT) / radius, 1e-6)
    return scaled_worst_result(errors, tolerances, values=details)


# ---- charged_particle_tracing_walls ----
# straight beams (1 mV across the window: a relative energy change of 1e-7) on P2 triangles of 2 mm, chord angle
# 2 mm / (2 R) = 7 deg on the cavity
_BEAM_WINDOW = (40.0 * _MM, 20.0 * _MM)
_BEAM_CELL = 2.0 * _MM
_BEAM_VOLTAGE = 1e-3            # V
_CAVITY = (10.0 * _MM, 10.0 * _MM, 8.0 * _MM)   # centre, radius R of the hole in the block x < 20 mm
_GRAZING = math.radians(15.0)   # angle to the wall, kept by a circle: hits 2 R sin apart, each turned by 2 x 15 deg
_REFLECTIONS = 12               # 12 x 30 deg: back at the start
_CAVITY_STEPS = 200             # Boris steps of the round trip
_SLAB = (26.0 * _MM, 33.0 * _MM)             # x of the slab (y 5 .. 15 mm)
_BEAM_START = (21.0 * _MM, 9.7 * _MM)
_BEAM_PATH = 16.0 * _MM         # = the first adaptive step asked for: its stages (1/5, 3/10, 4/5, 8/9, 1) miss the slab
_BEAM_CURRENT = 1e-3            # A/m
_CUT_STEPS = 5
_CAVITY_TOLERANCE = 1e-2        # end point / R: the normals of the P2 edges are good to 1e-4 rad (1e-4 .. 2e-3 here;
#                                 chord normals 0.09 and more, or fewer hits)
_SLAB_TOLERANCE = 1e-6          # hit point / path, float64 straight line
_TOTAL_DWELL_TOLERANCE = 1e-4   # whole charge of the cavity beam (float32 densities); half a step lost per bounce: 0.03
_DWELL_TOLERANCE = 0.2          # a step's time is booked on its first element: a quarter element at either slab face


def _beam_speed():
    u, _, _ = _gyration()
    return u / math.sqrt(1.0 + (u / C0) ** 2)


def _walls_spec():
    """cavity (Boris, specular circle), beam (adaptive, onto the absorbing slab), through (adaptive, the slab free) and
    cut (Boris, max_steps short of max_time)."""
    cx, cy, radius = _CAVITY
    period = _REFLECTIONS * 2.0 * radius * math.sin(_GRAZING) / _beam_speed()
    flight = _BEAM_PATH / _beam_speed()

    def beam(point='p_beam'):
        release = _point_release(point, _ENERGY, (1, 0, 0))
        release.params['current'] = _BEAM_CURRENT
        return release

    return ModelSpec(
        title='Self-test: charged particles at walls (planar triangles)',
        domain=DomainSpec(size_x=_BEAM_WINDOW[0], size_y=_BEAM_WINDOW[1]),
        geometry=[GeometrySpec('block', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 2.0 * cx,
                                                      'y1': _BEAM_WINDOW[1]}),
                  GeometrySpec('hole', 'circle', {'cx': cx, 'cy': cy, 'r': radius}),
                  GeometrySpec('shell', 'difference', {'base': 'block', 'subtract': ['hole']}),
                  GeometrySpec('slab', 'rectangle', {'x0': _SLAB[0], 'y0': 5.0 * _MM, 'x1': _SLAB[1],
                                                     'y1': 15.0 * _MM}),
                  GeometrySpec('p_cavity', 'point', {'x': cx, 'y': cy - radius * math.cos(_GRAZING)}),
                  GeometrySpec('p_beam', 'point', {'x': _BEAM_START[0], 'y': _BEAM_START[1]})],
        physics=[PhysicsSpec(_ELECTROSTATICS, _ELECTROSTATICS, features=[
                     FeatureSpec('low', 'voltage', ['x_lo'], {'voltage': 0.0}),
                     FeatureSpec('high', 'voltage', ['x_hi'], {'voltage': _BEAM_VOLTAGE})]),
                 _particles('cavity', _ELECTROSTATICS, None, [
                     beam('p_cavity'),
                     FeatureSpec('mirror', 'particle_obstacle', ['shell'], {'interaction': 'specular'})],
                     period, period / _CAVITY_STEPS),
                 _particles('beam', _ELECTROSTATICS, None, [
                     beam(), FeatureSpec('target', 'particle_obstacle', ['slab'], {'interaction': 'stop'})],
                     flight, flight, integrator='adaptive'),
                 _particles('through', _ELECTROSTATICS, None, [beam()], flight, flight, integrator='adaptive'),
                 _particles('cut', _ELECTROSTATICS, None, [beam()], flight, flight / 50.0, max_steps=_CUT_STEPS)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_BEAM_CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('slab_charge', 'through_space_charge', ['slab'], 'integral'),
                        DerivedValueSpec('cavity_charge', 'cavity_space_charge', [], 'integral')])


def _check_walls(results_by_name):
    """Each quantity against its closed form over its tolerance (constants above); error = the worst ratio."""
    results = results_by_name['walls']
    cx, cy, radius = _CAVITY
    hits = _columns(results.result('cavity', 'mirror'))
    round_trip = _columns(results.result('cavity', 'beam'))
    start = (cx, cy - radius * math.cos(_GRAZING))
    beam = _columns(results.result('beam', 'beam'))
    charge = -_BEAM_CURRENT * (_SLAB[1] - _SLAB[0]) / _beam_speed()   # I x the time in the slab (electrons)
    cavity_charge = -_BEAM_CURRENT * _REFLECTIONS * 2.0 * radius * math.sin(_GRAZING) / _beam_speed()   # I x the time
    warned = any(f'cut at max_steps {_CUT_STEPS}' in str(text) for text in results.summary()['warnings'])
    errors = {
        'cavity_hits': abs(len(hits['time']) - _REFLECTIONS),
        'cavity_end': math.hypot(round_trip['end_x'][0] - start[0], round_trip['end_y'][0] - start[1]) / radius,
        'beam_wall': float(beam['wall'][0] != 'target'),
        'beam_end': abs(beam['end_x'][0] - _SLAB[0]) / _BEAM_PATH,
        'slab_charge': abs(results.summary()['derived']['slab_charge'] / charge - 1.0),
        'cavity_charge': abs(results.summary()['derived']['cavity_charge'] / cavity_charge - 1.0),
        'max_steps_warning': float(not warned)}
    tolerances = {'cavity_hits': 0.5, 'cavity_end': _CAVITY_TOLERANCE, 'beam_wall': 0.5, 'beam_end': _SLAB_TOLERANCE,
                  'slab_charge': _DWELL_TOLERANCE, 'cavity_charge': _TOTAL_DWELL_TOLERANCE, 'max_steps_warning': 0.5}
    return scaled_worst_result(errors, tolerances, hits=len(hits['time']), expected_slab_charge=charge)


PARTICLE_SELFTEST_CASES = (
    SelfTestCase(
        name='charged_particle_tracing_uniform_fields',
        label='Charged particle tracing: gyration, acceleration and E x B drift',
        description=(f'Electrons in uniform fields from the source physics (cpu): V0 = {_VOLTAGE:g} V across '
                     f'{_LENGTH / _MM:g} mm along x, B0 = {_FLUX:g} T along y (axial in the axisymmetric run), P2 '
                     f'triangles / builtin tetrahedra of {_CELL / _MM:g} mm (the fields are exact there). planar: a '
                     f'{_ENERGY:g} eV electron along x in B0 for a quarter period at T / {_STEPS} (Boris) ends at x0 '
                     '+ r_c, z = -r_c (r_c = gamma m v / (e B0)), its kinetic energy kept to '
                     f'{_ENERGY_TOLERANCE:g}; {_PLATE_PARTICLES} electrons released at rest from x_lo (boundary '
                     f'release) at {_PLATE_STEP:g} s steps reach the x_hi collector with e V0 '
                     f'({_PLATE_ENERGY_TOLERANCE:g}) after t = p / (e E), p the relativistic momentum at e V0 '
                     f'({_PLATE_TIME_TOLERANCE:g}), all counted by the collector with current -1 mA/m; an electron '
                     'from rest in crossed E and B0 after one lab period 2 pi gamma_d^3 m / (e B0) is back at x0 (to '
                     f'{_POSITION_TOLERANCE:g} of the cycloid width) and drifted v_d T along -z ({_DRIFT_TOLERANCE:g} '
                     'relative). axisymmetric: an electron launched azimuthally at r = r_c circles the axis: after a '
                     f'quarter period r = r_c and phi = pi / 2 ({_POSITION_TOLERANCE:g} relative), z kept. '
                     'tetrahedra: the E x B cycloid with P2 magnetostatics_3d (B linear per element at the '
                     'particle, flux_sampler corner table). error = the worst '
                     'deviation over its tolerance.'),
        specs=lambda: {'planar': _planar_spec(), 'axisymmetric': _axisymmetric_spec(),
                       'tetrahedra': _tetrahedra_spec()},
        check=_check,
        variants=(SelfTestVariant('gpu', tolerance=1.0, backend='gpu', runs=('planar',)),)),
    SelfTestCase(
        name='charged_particle_tracing_walls',
        label='Charged particle tracing: curved mirror, obstacle and dwell time of adaptive steps',
        description=(f'{_ENERGY:g} eV electrons on straight paths, P2 triangles of {_BEAM_CELL / _MM:g} mm (cpu). '
                     f'cavity (Boris): inside a specular circle R = {_CAVITY[2] / _MM:g} mm at '
                     f'{math.degrees(_GRAZING):g} deg to the wall the angle is kept, so {_REFLECTIONS} reflections, '
                     f'each turning the path by {2.0 * math.degrees(_GRAZING):g} deg, lead back to the start '
                     f'({_CAVITY_TOLERANCE:g} R, from the P2 edges), and the space_charge integral = current x flight '
                     f'time ({_TOTAL_DWELL_TOLERANCE:g}: no time lost at the bounces). beam (adaptive, first step '
                     f'{_BEAM_PATH / _MM:g} mm long): absorbed by the front face of a '
                     f'{(_SLAB[1] - _SLAB[0]) / _MM:g} mm slab ({_SLAB_TOLERANCE:g} of the path). through (the same '
                     'without the slab as an obstacle): the space_charge integral over the slab = current x thickness '
                     f'/ speed ({_DWELL_TOLERANCE:g} relative: a step is booked on its first element). cut: '
                     f'max_steps {_CUT_STEPS} of 50 raises the warning. error = the worst deviation over its '
                     'tolerance.'),
        specs=lambda: {'walls': _walls_spec()}, check=_check_walls),
)
