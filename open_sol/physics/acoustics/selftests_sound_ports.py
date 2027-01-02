"""Self-test of the sound ports and periodic faces of pressure_acoustics where no example reaches: Bloch orders of two
axes on tetrahedra, several diffracted orders of a rigid grating, the section modes of a round pipe and a cell one
element wide (the coupled panel is the example acoustics/panel_sound_transmission_loss). CPU backend, well under a
second of solves."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import tolerance_units_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

TYPE_NAME = 'pressure_acoustics'   # = definition_harmonic.TYPE_NAME (selftests never import definitions)
_DENSITY, _SPEED = 1.2, 343.0                    # kg/m^3, m/s: air, the sending side
_STEP_DENSITY, _STEP_SPEED = 2.4, 400.0          # the fluid beyond the plane interface of run 'step'
_STEP_THETA, _STEP_PHI = 40.0, 35.0              # deg
_STEP_CELL = (0.010, 0.008, 0.010)               # m
_STEP_FREQUENCIES = (2e3, 5e3)                   # Hz
_GRATING_THETA = 20.0                            # deg
_GRATING_FREQUENCIES = (10e3, 20e3, 30e3)        # Hz: 1, 2 and 4 orders carry power on each side (20 mm period)
_GRATING_ORDERS = (1, 2, 4)
_PIPE_RADIUS = 0.02                              # m
_PIPE_FREQUENCIES = (8e3, 15e3)   # Hz: 1 and 2 modes (the second starts at 3.832 c / (2 pi R) = 10.5 kHz)
_PIPE_MODES = (1, 2)
_PIPE_INTENSITY = 1.0                            # W/m^2
_WIDE_CELL, _WIDE_LAYER = 0.02, (2400.0, 3500.0)  # m: width, element size and layer thickness; its density, speed
_WIDE_FREQUENCIES = (200.0, 1000.0)              # Hz
_WIDE_TOLERANCE = 2e-5                           # relative, of a transmission of 1e-5 to 1e-4; 2e-6 reached
_BALANCE_TOLERANCE = 1e-10                       # R + T = 1 holds for the discrete equations, whatever the mesh
_STEP_TOLERANCE = 1e-5                           # 2e-7 at the higher frequency


def _port(name, face, **params):
    return FeatureSpec(name, 'sound_port', [face], params=params)


def _model(title, domain, geometry, materials, features, settings, mesh, frequencies):
    return ModelSpec(title=title, domain=domain, geometry=geometry, materials=materials,
                     physics=[PhysicsSpec('sound', TYPE_NAME, settings=settings, features=features)], meshes=[mesh],
                     solver_defaults=SolverDefaultsSpec(backend='cpu'),
                     study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': list(frequencies)},
                                     stored_fields=['sound.p_abs']))


def _air(selection):
    return MaterialSpec('air', properties={'rho': _DENSITY, 'sound_speed': _SPEED}, selection=selection)


def _obstacle_model(title, settings, source, frequencies):
    """A rigid bar (or ring, axisymmetric) in the middle of a 20 x 30 mm air window between two ports."""
    edge = 0.020 if settings.get('geometry') == 'axisymmetric' else 0.014
    return _model(title, DomainSpec(0.020, 0.030),
                  [GeometrySpec('obstacle', 'rectangle', {'x0': edge - 0.008, 'y0': 0.010, 'x1': edge, 'y1': 0.016})],
                  [_air(['all'])],
                  [_port('source', 'y_hi', **source), _port('receiver', 'y_lo', role='receiving'),
                   FeatureSpec('rigid', 'rigid_obstacle', ['obstacle'])],
                  settings, MeshSpec(name='air', kind=TRIANGLE_MESH, mode='uniform', dx=1.5e-3), frequencies)


def _specs():
    width, depth, height = _STEP_CELL
    halves = [GeometrySpec(name, 'box', {'x0': 0.0, 'y0': 0.0, 'z0': low, 'x1': width, 'y1': depth, 'z1': high})
              for name, low, high in (('below', 0.0, height / 2), ('above', height / 2, height))]
    step = _model(
        'Sound ports: oblique wave on a second fluid, tetrahedra', DomainSpec(width, depth, size_z=height), halves,
        [_air(['above']), MaterialSpec('second', properties={'rho': _STEP_DENSITY, 'sound_speed': _STEP_SPEED},
                                       selection=['below'])],
        [_port('source', 'z_hi', theta=_STEP_THETA, phi=_STEP_PHI, evanescent_orders=1),
         _port('receiver', 'z_lo', role='receiving', evanescent_orders=1)],
        {'periodic_x': True, 'periodic_y': True},
        MeshSpec(name='fluid', kind=TETRAHEDRON_MESH, mode='uniform', dx=3e-3, mesher='builtin'), _STEP_FREQUENCIES)
    size = _WIDE_CELL
    wide = _model('Sound ports: layer in a cell one element wide', DomainSpec(size, 3.0 * size),
                  [GeometrySpec('layer', 'rectangle', {'x0': 0.0, 'y0': size, 'x1': size, 'y1': 2.0 * size})],
                  [_air(['all']), MaterialSpec('heavy', properties={'rho': _WIDE_LAYER[0],
                                                                    'sound_speed': _WIDE_LAYER[1]},
                                               selection=['layer'])],
                  [_port('source', 'y_hi'), _port('receiver', 'y_lo', role='receiving')], {'periodic_x': True},
                  MeshSpec(name='air', kind=TRIANGLE_MESH, mode='uniform', dx=size), _WIDE_FREQUENCIES)
    return {'step': step, 'wide': wide,
            'grating': _obstacle_model('Sound ports: rigid grating', {'periodic_x': True}, {'theta': _GRATING_THETA},
                                       _GRATING_FREQUENCIES),
            'pipe': _obstacle_model('Sound ports: ring in a round pipe', {'geometry': 'axisymmetric'},
                                    {'quantity': 'intensity', 'intensity': _PIPE_INTENSITY}, _PIPE_FREQUENCIES)}


def _carrying(series) -> list:
    """Number of orders of a port with a share of the power, per frequency."""
    shares = np.array([values for name, values in series.items() if name.startswith('eff_')])
    return np.isfinite(shares).sum(axis=0).tolist()


def _check(results_by_name):
    errors, tolerances, details = {}, {}, {}

    def grade(item, error, tolerance):
        errors[item], tolerances[item] = float(error), tolerance

    for run, orders in (('step', (1, 1)), ('wide', (1, 1)), ('grating', _GRATING_ORDERS), ('pipe', _PIPE_MODES)):
        source = results_by_name[run].result('sound', 'source')['series']
        receiver = results_by_name[run].result('sound', 'receiver')['series']
        grade(f'{run} power balance', np.abs(source['reflection'] + source['transmission'] - 1.0).max(),
              _BALANCE_TOLERANCE)
        counts = {'source': _carrying(source), 'receiver': _carrying(receiver)}
        for side, count in counts.items():
            grade(f'{run} {side} orders', 0.0 if count == list(orders) else math.inf, 1.0)
        details[run] = {'reflection': source['reflection'].tolist(), 'orders': counts}
    sine = math.sin(math.radians(_STEP_THETA)) * _STEP_SPEED / _SPEED
    first = _DENSITY * _SPEED / math.cos(math.radians(_STEP_THETA))
    second = _STEP_DENSITY * _STEP_SPEED / math.sqrt(1.0 - sine ** 2)
    expected = ((second - first) / (second + first)) ** 2
    source = results_by_name['step'].result('sound', 'source')['series']
    receiver = results_by_name['step'].result('sound', 'receiver')['series']
    grade('step reflection', np.abs(source['reflection'] - expected).max(), _STEP_TOLERANCE)
    grade('step theta', np.abs(receiver['theta_x0_y0'] - math.degrees(math.asin(sine))).max(), 1e-6)
    grade('step phi', np.abs(receiver['phi_x0_y0'] - _STEP_PHI).max(), 1e-6)
    thickness = 2.0 * math.pi * np.array(_WIDE_FREQUENCIES) / _WIDE_LAYER[1] * _WIDE_CELL
    ratio = _WIDE_LAYER[0] * _WIDE_LAYER[1] / (_DENSITY * _SPEED)
    expected = 1.0 / (np.cos(thickness) ** 2 + 0.25 * (ratio + 1.0 / ratio) ** 2 * np.sin(thickness) ** 2)
    through = results_by_name['wide'].result('sound', 'source')['series']['transmission']
    grade('wide transmission', np.abs(through / expected - 1.0).max(), _WIDE_TOLERANCE)
    power = _PIPE_INTENSITY * math.pi * _PIPE_RADIUS ** 2
    incident = results_by_name['pipe'].result('sound', 'source')['series']['incident_power']
    grade('pipe incident power', np.abs(incident / power - 1.0).max(), 1e-6)
    return tolerance_units_result(errors, tolerances, details)


SOUND_PORT_CASES = (
    SelfTestCase(
        name='pressure_acoustics_sound_ports',
        label='Pressure acoustics: sound ports with periodic faces (oblique step 3D, rigid grating, pipe modes)',
        description=(f"step: tetrahedra, x and y periodic, a plane wave at theta {_STEP_THETA:g}, phi {_STEP_PHI:g} "
                     'deg on a plane interface of two fluids: reflected power ((Z2 - Z1) / (Z2 + Z1))^2, Z = rho c / '
                     f'cos(theta), within {_STEP_TOLERANCE:g}, angles of the transmitted order by the law of '
                     f'refraction. grating: a rigid bar per 20 mm period, {_GRATING_THETA:g} deg, 1, 2 and 4 orders '
                     'carrying power. pipe: a rigid ring in a round pipe (axisymmetric section modes) driven by an '
                     'intensity, 1 and 2 modes; the incident power is intensity x pi R^2. wide: a heavy '
                     'fluid layer in a periodic cell one element wide against the exact transmission of a layer: the '
                     'decaying orders must leave a uniform pressure alone. In each run R + T = 1 within '
                     f'{_BALANCE_TOLERANCE:g} and the number of carrying orders per frequency is exact. measured = '
                     'error = the worst item in tolerance units, tolerance 1.'),
        specs=_specs, check=_check),
)
