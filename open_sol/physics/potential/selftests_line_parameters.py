"""Analytic self-test of the line_parameters feature (electric_currents_ac) where the examples do not reach: a perfect
ground on a window side with a floating conductor, a symmetry plane, and a pair of wires in open space (infinite
elements, one wire the return conductor, half drawn). Registered by definition_ac."""
import cmath
import math

import numpy as np

from ...core.constants import EPS0, MU0, TRIANGLE_MESH
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec
from .selftests_ac import _PHYSICS, _spec

_SIGMA = 4e7                                      # S/m
# plates: perfect ground at y = 0, gap, floating plate, gap, line; x_lo a symmetry plane
_WIDTH, _PLATE, _GAPS, _EPS = 8e-6, 4e-6, (6e-6, 3e-6), (4.0, 7.0)          # m (drawn half width)
_PLATE_FREQUENCY, _PLATE_ELEMENT = 2e9, 1e-6      # Hz (skin depth 1.8 um), m
_PLATE_TOLERANCE = 1e-3
# pair: wire radius, half the centre distance; the half y > 0 is drawn; layer radii
_WIRE, _HALF_DISTANCE, _LAYER, _WINDOW = 1e-3, 2e-3, (5e-3, 7e-3), 7.2e-3   # m
_PAIR_FREQUENCY, _PAIR_ELEMENT = 1e9, 0.35e-3     # Hz (skin depth 2.5 um: surface impedance), m
_PAIR_TOLERANCE = 2e-3


def _line(**values):
    return FeatureSpec('line', 'line_parameters', [], {'n_frequencies': 1, **values})


def _mesh(size):
    return MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=size)


def _plates_spec():
    levels = np.cumsum([0.0, _GAPS[0], _PLATE, _GAPS[1], _PLATE])
    rectangles = [GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': float(low), 'x1': _WIDTH, 'y1': float(high)})
                  for name, low, high in zip(('gap_1', 'middle', 'gap_2', 'top'), levels[:-1], levels[1:])]
    return _spec(
        'Self-test: line over a perfect ground with a floating plate between', (_WIDTH, float(levels[-1])),
        [FeatureSpec('ground', 'ground', ['y_lo']), FeatureSpec('mirror', 'symmetry', ['x_lo'], {}),
         FeatureSpec('middle', 'terminal', ['middle'], {'drive': 'floating'}),
         FeatureSpec('top', 'terminal', ['top'], {'drive': 'voltage', 'voltage': 1.0}),
         _line(frequency_start=_PLATE_FREQUENCY, skin_effect='resolved')], _mesh(_PLATE_ELEMENT),
        [MaterialSpec('metal', properties={'sigma_dc': _SIGMA}, selection=['middle', 'top']),
         *(MaterialSpec(f'filling_{k + 1}', properties={'eps_dc': _EPS[k]}, selection=[f'gap_{k + 1}'])
           for k in range(2))], rectangles, {'frequency': _PLATE_FREQUENCY})


def _pair_spec():
    centre = _WINDOW

    def circle(name, x, radius):
        return GeometrySpec(name, 'circle', {'cx': x, 'cy': 0.0, 'r': radius})
    return _spec(
        'Self-test: pair of wires in open space', (2.0 * _WINDOW, _WINDOW),
        [FeatureSpec('return_wire', 'ground', ['left']),
         FeatureSpec('right', 'terminal', ['right'], {'drive': 'voltage', 'voltage': 1.0}),
         FeatureSpec('mirror', 'symmetry', ['y_lo'], {}),
         FeatureSpec('open_space', 'infinite_elements', ['layer'],
                     {'geometry_type': 'cylindrical', 'center_x': centre, 'center_y': 0.0, 'pole_distance': 0.0}),
         _line(frequency_start=_PAIR_FREQUENCY)], _mesh(_PAIR_ELEMENT),
        [MaterialSpec('air', properties={'eps_dc': 1.0}, selection=['all']),
         MaterialSpec('metal', properties={'sigma_dc': _SIGMA}, selection=['left', 'right'])],
        [circle('layer_outer', centre, _LAYER[1]), circle('layer_hole', centre, _LAYER[0]),
         GeometrySpec('layer', 'difference', {'base': 'layer_outer', 'subtract': ['layer_hole']}),
         circle('left', centre - _HALF_DISTANCE, _WIRE), circle('right', centre + _HALF_DISTANCE, _WIRE)],
        {'frequency': _PAIR_FREQUENCY})


def _check(results_by_name):
    from ...photonic_link.line_extraction import line_from_parameters
    checks = SubChecks()
    omega = 2.0 * math.pi * _PLATE_FREQUENCY
    width = 2.0 * _WIDTH                                       # the unfolded strip
    result = results_by_name['plates'].result(_PHYSICS, 'line')
    # field H = I / w in both gaps; faces: p H, and p H - q H of the plate between equal fields
    sigma = float32_value(_SIGMA)
    root = cmath.sqrt(1j * omega * MU0 * sigma)
    p, q = root / sigma / cmath.tanh(root * _PLATE), root / sigma / cmath.sinh(root * _PLATE)
    impedance = (1j * omega * MU0 * sum(_GAPS) + 3.0 * p - 2.0 * q) / width
    checks.add_relative('floating_plate_resistance', result['resistance'][0, 0, 0], impedance.real,
                        _PLATE_TOLERANCE)
    checks.add_relative('floating_plate_inductance', result['inductance'][0, 0, 0], impedance.imag / omega,
                        _PLATE_TOLERANCE)
    series = EPS0 * width / sum(gap / eps for gap, eps in zip(_GAPS, _EPS))
    checks.add_relative('floating_plate_capacitance', result['capacitance'][0, 0, 0], series, 1e-6)

    result = results_by_name['pair'].result(_PHYSICS, 'line')
    reach = math.acosh(_HALF_DISTANCE / _WIRE)
    checks.add('pair_surface_impedance', all(used[0] for used in result['surface_impedance'].values()))
    checks.add_relative('pair_capacitance', result['capacitance'][0, 0, 0], math.pi * EPS0 / reach, _PAIR_TOLERANCE)
    checks.add_relative('pair_external_inductance', result['external_inductance'][0, 0], MU0 / math.pi * reach,
                        _PAIR_TOLERANCE)
    # proximity effect of perfect conductors with a thin skin: R = 2 R_s / (2 pi a) / sqrt(1 - (2 a / D)^2)
    omega = 2.0 * math.pi * _PAIR_FREQUENCY
    skin = math.sqrt(2.0 / (omega * MU0 * sigma))
    resistance = 1.0 / (sigma * skin * math.pi * _WIRE) / math.sqrt(1.0 - (_WIRE / _HALF_DISTANCE) ** 2)
    checks.add_relative('pair_proximity_resistance', result['resistance'][0, 0, 0], resistance, 5e-3)
    line = line_from_parameters(result, 'right')
    checks.add_relative('travelling_wave_impedance',
                        abs(complex(np.asarray(line.characteristic_impedance(_PAIR_FREQUENCY)).item())),
                        abs(complex(result['characteristic_impedance_re'][0, 0, 0],
                                    result['characteristic_impedance_im'][0, 0, 0])), 1e-9)
    return checks.result()


LINE_PARAMETERS_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_ac_line_parameters',
        label='Line parameters: floating plate over a perfect ground, wire pair in open space',
        description=('Run plates: a line over a floating plate over a perfect ground (y_lo), '
                     f'{_PLATE * 1e6:g} um thick plates of {_SIGMA:g} S/m at {_PLATE_FREQUENCY:g} Hz, cut by '
                     'a symmetry plane (P2 triangles): R and L of the one-dimensional skin effect in both '
                     'plates, the gaps in series for C. Run pair: two wires in vacuum in an infinite-element layer, '
                     'one the return conductor, upper half drawn, '
                     f'surface impedance at {_PAIR_FREQUENCY:g} Hz: C = pi eps0 / acosh(D / 2 a), L_ext = mu0 / pi '
                     'acosh(D / 2 a) and the resistance with proximity effect 2 R_s / (2 pi a) / sqrt(1 - (2 a / '
                     'D)^2); photonic_link.line_from_parameters gives the same wave impedance.'),
        specs=lambda: {'plates': _plates_spec(), 'pair': _pair_spec()}, check=_check),
)
