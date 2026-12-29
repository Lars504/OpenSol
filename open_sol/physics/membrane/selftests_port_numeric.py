"""Self-tests of the numeric film ports (guide_modes.py), port sections, the resonances with ports (port_resonances.py)
and mode projections on plate strip modes: two guides side by side behind ports on sections of one face, a guide of
two tensions across against a finite-difference strip, a leaky Fabry-Perot cavity against its closed-form complex
root, a drum between two light barriers against its transfer matrix (loss rate per port, S-parameters), and the plate strip of membrane_plate_port_supported projected on its numeric strip modes."""
import math
from dataclasses import replace

import numpy as np

from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, ModelSpec, PhysicsSpec, StudySpec
from .selftests import _AREAL_DENSITY, _FILM, _GUIDE_WIDTH, _MEMBRANE_TYPE, _PHYSICS, _TABLE, _TENSION, _triangles
from .selftests_plate_ports import _PORT_AMPLITUDE, _supported_port_specs
from .selftests_plate_pml import _plate_guide_beta, _plate_guide_frequency

_PORT_MODES = 4
_REFLECTION_LIMIT = 1e-5
_BALANCE_TOLERANCE = 1e-6


def _series(results, feature):
    return results.result(_PHYSICS, feature)['series']


def _value(results, feature, name):
    return float(np.asarray(_series(results, feature)[name], dtype=np.float64)[0])


def _amplitude(results, feature, number):
    return complex(_value(results, feature, f'mode_{number}_re'), _value(results, feature, f'mode_{number}_im'))


def _fractions(results, feature, count=_PORT_MODES):
    return sum(_value(results, feature, f'power_fraction_{number}') for number in range(1, count + 1))


def _port(name, face, section=None, incident=False):
    params = {'mode_count': _PORT_MODES}
    if incident:
        params.update(incident_mode=1, amplitude=_PORT_AMPLITUDE)
    if section is not None:
        params.update(section_start=section[0], section_end=section[1])
    return FeatureSpec(name, 'port', [face], params)


# ---- membrane_port_sections: a film guide W x L (L = W, y walls clamped) split along x by a clamped line at y = W / 2
# into two guides of width W / 2; four ports on the sections [0, W / 2] and [W / 2, W] of x_lo and x_hi (each section
# end inside the membrane edge a clamped wall of its outside guide). Incident mode 1 on the lower x_lo section at 1.5 c
# / W (one propagating mode per half guide): it crosses unchanged (no reflection, the outgoing powers sum to the
# incident one exactly, the outgoing mode 1 = A exp(-j beta L), beta = sqrt(k^2 - (2 pi / W)^2) to the P2 dispersion),
# the upper guide stays still (held line: exactly 0 up to round-off), and the section extras are the given ones.
_SECTIONS_H = _GUIDE_WIDTH / 16.0
_SECTIONS_FACTOR = 1.5           # f / (c / W): between the half guide's first and second cut-off
_SECTIONS_PHASE_TOLERANCE = 2e-3
_SECTIONS_CROSSTALK_LIMIT = 1e-12


def _sections_frequency():
    return _SECTIONS_FACTOR * math.sqrt(_TENSION / _AREAL_DENSITY) / _GUIDE_WIDTH


def _sections_specs():
    width = _GUIDE_WIDTH
    low, high = (0.0, 0.5 * width), (0.5 * width, width)
    features = [FeatureSpec('walls', 'clamped', ['y_lo', 'y_hi']), FeatureSpec('divider', 'clamped_line', ['line']),
                _port('in_lo', 'x_lo', low, incident=True), _port('in_hi', 'x_lo', high),
                _port('out_lo', 'x_hi', low), _port('out_hi', 'x_hi', high)]
    return {'sections': ModelSpec(
        title='Self-test: two film guides behind ports on sections of one face',
        domain=DomainSpec(size_x=width, size_y=width),
        geometry=[GeometrySpec('line', 'line', {'x0': 0.0, 'y0': 0.5 * width, 'x1': width, 'y1': 0.5 * width})],
        materials=[MaterialSpec('film', properties=dict(_FILM), selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, features=features)],
        meshes=[_triangles(_SECTIONS_H)], solver_defaults=cpu_defaults(),
        study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [_sections_frequency()]}))}


def _check_sections(results_by_name):
    results = results_by_name['sections']
    width = _GUIDE_WIDTH
    omega = 2.0 * math.pi * _sections_frequency()
    beta = math.sqrt(_AREAL_DENSITY * omega ** 2 / _TENSION - (2.0 * math.pi / width) ** 2)
    expected = _PORT_AMPLITUDE * np.exp(-1j * beta * width)
    outgoing = _amplitude(results, 'out_lo', 1)
    reflection, transmission = _fractions(results, 'in_lo'), _fractions(results, 'out_lo')
    crosstalk = _fractions(results, 'in_hi') + _fractions(results, 'out_hi')
    sections = {name: results.result(_PHYSICS, name).get('section') for name in ('in_lo', 'in_hi', 'out_lo', 'out_hi')}
    wanted = {'in_lo': (0.0, 0.5), 'out_lo': (0.0, 0.5), 'in_hi': (0.5, 1.0), 'out_hi': (0.5, 1.0)}
    section_error = max(abs(float(value) / width - reference) for name, (start, end) in wanted.items()
                        for value, reference in zip(sections[name] or (math.nan, math.nan), (start, end)))
    errors = {'reflection': reflection, 'balance': abs(reflection + transmission - 1.0),
              'transmitted_phase': abs(outgoing - expected) / _PORT_AMPLITUDE, 'crosstalk': abs(crosstalk),
              'sections': section_error}
    return scaled_worst_result(errors, {'reflection': _REFLECTION_LIMIT, 'balance': _BALANCE_TOLERANCE,
                                        'transmitted_phase': _SECTIONS_PHASE_TOLERANCE,
                                        'crosstalk': _SECTIONS_CROSSTALK_LIMIT, 'sections': 1e-9},
                               transmission=transmission, reflection_fraction=reflection, crosstalk=crosstalk,
                               outgoing_mode_1=[outgoing.real, outgoing.imag],
                               expected_mode_1=[expected.real, expected.imag], sections=sections)


# ---- membrane_port_two_tensions: a film guide W x L (L = W, y walls clamped) of tension T below y = W / 2 and 2 T
# above (same density): the ports' numeric strip modes follow the piecewise tension (the analytic profiles would not).
# Incident mode 1 at 1.7 c / (2 W) (between the first cut-off, <= sqrt(2) c / (2 W), and the second, >= 2 c / (2 W)):
# no reflection, exact balance, the outgoing mode 1 = A exp(-j beta L) with beta of the two-tension strip from a
# second-order finite-difference strip on 4000 cells (~1e-7), and the port's tension_spread extra = 1 / 2.
_TWO_TENSION_RATIO = 2.0
_TWO_TENSION_H = _GUIDE_WIDTH / 16.0
_TWO_TENSION_FACTOR = 1.7        # f / (c / (2 W)), c of the lower tension
_TWO_TENSION_PHASE_TOLERANCE = 2e-3
_TWO_TENSION_REFERENCE_CELLS = 4000


def _two_tension_frequency():
    return _TWO_TENSION_FACTOR * math.sqrt(_TENSION / _AREAL_DENSITY) / (2.0 * _GUIDE_WIDTH)


def _two_tension_specs():
    width = _GUIDE_WIDTH
    upper = float32_value(_TWO_TENSION_RATIO * _TENSION)
    geometry = [GeometrySpec('lower', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': width, 'y1': 0.5 * width}),
                GeometrySpec('upper', 'rectangle', {'x0': 0.0, 'y0': 0.5 * width, 'x1': width, 'y1': width})]
    features = [FeatureSpec('walls', 'clamped', ['y_lo', 'y_hi']), _port('in_port', 'x_lo', incident=True),
                _port('out_port', 'x_hi')]
    return {'two_tensions': ModelSpec(
        title='Self-test: film guide of two tensions across between numeric ports',
        domain=DomainSpec(size_x=width, size_y=width), geometry=geometry,
        materials=[MaterialSpec('soft', properties=dict(_FILM), selection=['lower']),
                   MaterialSpec('stiff', properties={'tension': upper, 'areal_density': _AREAL_DENSITY},
                                selection=['upper'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, features=features)],
        meshes=[_triangles(_TWO_TENSION_H)], solver_defaults=cpu_defaults(),
        study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [_two_tension_frequency()]}))}


def _two_tension_beta() -> float:
    """beta [rad/m] of mode 1 of the strip -(T phi')' - rho omega^2 phi = -beta^2 T phi (T = T_nn = T_ss per layer,
    phi = 0 at both walls): finite differences, T at the cell midpoints, the node weights the half-cell means."""
    import scipy.linalg
    cells = _TWO_TENSION_REFERENCE_CELLS
    width, step = _GUIDE_WIDTH, _GUIDE_WIDTH / _TWO_TENSION_REFERENCE_CELLS
    upper = float32_value(_TWO_TENSION_RATIO * _TENSION)
    middles = (np.arange(cells) + 0.5) * step
    tension = np.where(middles < 0.5 * width, _TENSION, upper)                  # per cell
    nodes = 0.5 * (tension[:-1] + tension[1:])                                  # interior nodes: half-cell means
    omega = 2.0 * math.pi * _two_tension_frequency()
    diagonal = (_AREAL_DENSITY * omega ** 2 - (tension[:-1] + tension[1:]) / step ** 2) / nodes
    off = (tension[1:-1] / step ** 2) / np.sqrt(nodes[:-1] * nodes[1:])
    squared = scipy.linalg.eigh_tridiagonal(diagonal, off, eigvals_only=True, select='i',
                                            select_range=(cells - 2, cells - 2))[0]
    if not squared > 0.0:
        raise ValueError(f'two-tension self-test: mode 1 does not propagate (beta^2 = {squared:.6g})')
    return math.sqrt(squared)


def _check_two_tensions(results_by_name):
    results = results_by_name['two_tensions']
    beta = _two_tension_beta()
    expected = _PORT_AMPLITUDE * np.exp(-1j * beta * _GUIDE_WIDTH)
    outgoing = _amplitude(results, 'out_port', 1)
    reflection, transmission = _fractions(results, 'in_port'), _fractions(results, 'out_port')
    spread = float(results.result(_PHYSICS, 'in_port').get('tension_spread', math.nan))
    errors = {'reflection': reflection, 'balance': abs(reflection + transmission - 1.0),
              'transmitted_phase': abs(outgoing - expected) / _PORT_AMPLITUDE,
              'tension_spread': abs(spread - (1.0 - 1.0 / _TWO_TENSION_RATIO))}
    return scaled_worst_result(errors, {'reflection': _REFLECTION_LIMIT, 'balance': _BALANCE_TOLERANCE,
                                        'transmitted_phase': _TWO_TENSION_PHASE_TOLERANCE, 'tension_spread': 1e-6},
                               transmission=transmission, reflection_fraction=reflection, beta_reference=beta,
                               outgoing_mode_1=[outgoing.real, outgoing.imag],
                               expected_mode_1=[expected.real, expected.imag], tension_spread=spread)


# ---- membrane_port_resonance: a leaky Fabry-Perot cavity: film guide W wide (y walls clamped), x_lo clamped, the
# cavity 0 < x < 2 W of areal density rho_s and a load 2 W < x < 2.5 W of 9 rho_s ending in a port on x_hi (its outside
# guide continues the load). Mode 1 across (sin(pi y / W)) does not couple to the others (same tension everywhere), so
# the resonance solves beta_1 cos(beta_1 L) + j beta_2 sin(beta_1 L) = 0, beta_i^2 = rho_i omega^2 / T - (pi / W)^2
# (principal roots, Im omega > 0: radiation through the port, Q ~ 3). Eigenfrequency study at the target beta_1 = pi /
# W (beta_1 L = 2 pi), 2 resonances: the one nearest the closed-form root (Newton in complex omega) matches its Re f
# and Im f. h = W / 24 (beta_2 h = 0.54: P2 dispersion ~1e-4 in beta_2).
_CAVITY_LENGTH = 2.0             # / W
_LOAD_LENGTH = 0.5               # / W
_LOAD_DENSITY_RATIO = 9.0
_CAVITY_H = _GUIDE_WIDTH / 24.0
_CAVITY_RESONANCES = 2
_CAVITY_REAL_TOLERANCE = 2e-4
_CAVITY_IMAG_TOLERANCE = 2e-3


def _cavity_target():
    """[Hz] beta_1 = pi / W: k^2 = 2 (pi / W)^2."""
    return math.sqrt(2.0) * math.sqrt(_TENSION / _AREAL_DENSITY) / (2.0 * _GUIDE_WIDTH)


def _cavity_specs():
    width = _GUIDE_WIDTH
    cavity, load = _CAVITY_LENGTH * width, _LOAD_LENGTH * width
    heavy = float32_value(_LOAD_DENSITY_RATIO * _AREAL_DENSITY)
    geometry = [GeometrySpec('cavity', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': cavity, 'y1': width}),
                GeometrySpec('load', 'rectangle', {'x0': cavity, 'y0': 0.0, 'x1': cavity + load, 'y1': width})]
    features = [FeatureSpec('walls', 'clamped', ['x_lo', 'y_lo', 'y_hi']), _port('out_port', 'x_hi'),
                FeatureSpec(_TABLE, 'resonance_table')]
    return {'cavity': ModelSpec(
        title='Self-test: leaky film cavity behind a port (resonances with ports)',
        domain=DomainSpec(size_x=cavity + load, size_y=width), geometry=geometry,
        materials=[MaterialSpec('film', properties=dict(_FILM), selection=['cavity']),
                   MaterialSpec('heavy', properties={'tension': _TENSION, 'areal_density': heavy},
                                selection=['load'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, settings={'target_frequency': _cavity_target()},
                             features=features)],
        meshes=[_triangles(_CAVITY_H)], solver_defaults=cpu_defaults(),
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _CAVITY_RESONANCES}))}


def _cavity_root() -> complex:
    """Complex omega [rad/s] of the closed-form resonance nearest the target (Newton, numeric derivative)."""
    width = _GUIDE_WIDTH
    length = _CAVITY_LENGTH * width
    densities = (_AREAL_DENSITY, float32_value(_LOAD_DENSITY_RATIO * _AREAL_DENSITY))
    cut = (math.pi / width) ** 2

    def residual(omega):
        first, second = (np.sqrt(density * omega * omega / _TENSION - cut + 0j) for density in densities)
        return first * np.cos(first * length) + 1j * second * np.sin(first * length)
    omega = complex(2.0 * math.pi * _cavity_target())
    for _ in range(60):
        step = 1e-7 * abs(omega)
        derivative = (residual(omega + step) - residual(omega - step)) / (2.0 * step)
        change = residual(omega) / derivative
        omega -= change
        if abs(change) <= 1e-14 * abs(omega):
            return omega
    raise ValueError(f'port resonance self-test: the closed-form root did not converge (omega {omega:.6g})')


def _check_cavity(results_by_name):
    rows = results_by_name['cavity'].result(_PHYSICS, _TABLE)['rows']
    root = _cavity_root()
    reference = complex(root.real, root.imag) / (2.0 * math.pi)
    if not rows:
        raise ValueError('port resonance self-test: no resonance in the table')
    found = [complex(float(row[1]), float(row[2])) for row in rows]
    nearest = min(found, key=lambda value: abs(value - reference))
    errors = {'frequency': abs(nearest.real / reference.real - 1.0),
              'frequency_imag': abs(nearest.imag / reference.imag - 1.0)}
    return scaled_worst_result(errors, {'frequency': _CAVITY_REAL_TOLERANCE, 'frequency_imag': _CAVITY_IMAG_TOLERANCE},
                               frequency_reference=[reference.real, reference.imag],
                               frequency_measured=[nearest.real, nearest.imag],
                               q_reference=reference.real / (2.0 * reference.imag),
                               resonances=[[value.real, value.imag] for value in found])


# ---- membrane_port_barriers: half a film guide (centre line y = W / 2 a symmetry face) whose density steps along x:
# guide, barrier, drum, barrier, guide, the barriers of rho_s / 4 (mode 1 below its cut-off there) and unequal lengths,
# ports 'left' and 'right' at the ends. One tension: mode 1 across stays alone, w'' + beta_i^2 w = 0 per piece with
# beta_i^2 = rho_i omega^2 / (T (1 + j eta)) - (pi / W)^2, w and w' continuous (_barrier_waves). Eigenfrequency: the
# complex root of no incoming wave, the two port rates in the ratio of |w|^2 at the two ports, the internal rate omega
# eta, the sum omega / Q. frequency_response: S11 and S21 beside and on the resonance.
_BARRIER_RATIO = 0.25                          # rho_barrier / rho_s
_BARRIER_LENGTHS = (0.25, 0.5, 1.0, 0.75, 0.25)   # / W
_BARRIER_LOSS = 2e-3                           # loss_factor of the eigenfrequency run
_BARRIER_H = _GUIDE_WIDTH / 10.0
_BARRIER_LIMITS = {'omega': 1e-4, 'q': 1e-3, 'port_ratio': 1e-3, 'internal': 1e-3, 'sum': 1e-7, 's_exact': 3e-3,
                   's_power': 1e-10, 's_reciprocity': 1e-10}


def _barrier_waves(omega, loss):
    """(w, w') at the left and at the right port, for only an outgoing wave of amplitude 1 at the right one."""
    betas = [np.sqrt(complex(density * omega * omega / (_TENSION * (1.0 + 1j * loss)) - (math.pi / _GUIDE_WIDTH) ** 2))
             for density in _barrier_densities()]
    value, slope = 1.0, -1j * betas[-1]
    last = value, slope
    for beta, length in zip(betas[::-1], _BARRIER_LENGTHS[::-1]):
        cosine, sine = np.cos(beta * length * _GUIDE_WIDTH), np.sin(beta * length * _GUIDE_WIDTH)
        value, slope = value * cosine - slope * sine / beta, value * beta * sine + slope * cosine
    return (value, slope), last, betas[0]


def _barrier_densities():
    light = float32_value(_BARRIER_RATIO * _AREAL_DENSITY)
    return _AREAL_DENSITY, light, _AREAL_DENSITY, light, _AREAL_DENSITY


def _barrier_root(loss) -> complex:
    """Complex omega [rad/s] of the drum mode between the barriers (Newton from the drum with hard ends moved out by the
    decay length of the barriers)."""
    cut = math.pi / _GUIDE_WIDTH

    def incoming(omega):
        (value, slope), _, beta = _barrier_waves(omega, loss)
        return value - slope / (1j * beta)
    omega = complex(math.sqrt(_TENSION / _AREAL_DENSITY) * math.hypot(cut, 0.75 * cut))
    for _ in range(60):
        step = 1e-7 * abs(omega)
        change = incoming(omega) * 2.0 * step / (incoming(omega + step) - incoming(omega - step))
        omega -= change
        if abs(change) <= 1e-13 * abs(omega):
            return omega
    raise ValueError(f'port barrier self-test: the closed-form root did not converge (omega {omega:.6g})')


def _barrier_frequencies():
    resonance = _barrier_root(0.0).real / (2.0 * math.pi)
    return [0.97 * resonance, resonance]


def _barrier_spec(loss, settings, study, feature):
    positions = [0.0, *(float(edge) * _GUIDE_WIDTH for edge in np.cumsum(_BARRIER_LENGTHS))]
    names = [f'piece{index}' for index in range(len(_BARRIER_LENGTHS))]
    height = 0.5 * _GUIDE_WIDTH
    return ModelSpec(
        title='Self-test: drum between two barriers with ports', domain=DomainSpec(size_x=positions[-1], size_y=height),
        geometry=[GeometrySpec(name, 'rectangle', {'x0': start, 'y0': 0.0, 'x1': end, 'y1': height})
                  for name, start, end in zip(names, positions[:-1], positions[1:])],
        materials=[MaterialSpec(f'film_{name}', selection=[name], properties={
            'tension': _TENSION, 'areal_density': density, 'loss_factor': loss})
            for name, density in zip(names, _barrier_densities())],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, settings=settings, features=[
            FeatureSpec('wall', 'clamped', ['y_lo']), FeatureSpec('centre', 'symmetry', ['y_hi']),
            _port('left', 'x_lo'), _port('right', 'x_hi'), feature])],
        meshes=[_triangles(_BARRIER_H)], solver_defaults=cpu_defaults(), study=study)


def _barrier_specs():
    target = _barrier_root(_BARRIER_LOSS).real / (2.0 * math.pi)
    return {'modes': _barrier_spec(_BARRIER_LOSS, {'target_frequency': 1.02 * target},
                                   StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
                                   FeatureSpec(_TABLE, 'resonance_table')),
            'response': _barrier_spec(0.0, {}, StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={
                'frequencies': _barrier_frequencies(), 'snapshots': 'none'}), FeatureSpec('s', 'sparameters'))}


def _check_barriers(results_by_name):
    from .definition import INTERNAL_LOSS, LOSS_RATE_COLUMN
    table = results_by_name['modes'].result(_PHYSICS, _TABLE)
    if not table['rows']:
        raise ValueError('port barrier self-test: no resonance in the table')
    row = dict(zip(table['columns'], table['rows'][0]))
    left, right, internal = (float(row[LOSS_RATE_COLUMN + name]) for name in ('left', 'right', INTERNAL_LOSS))
    omega, root = 2.0 * math.pi * complex(row['frequency'], row['frequency_imag']), _barrier_root(_BARRIER_LOSS)
    first, last, _ = _barrier_waves(root, _BARRIER_LOSS)
    ratio = abs(first[0]) ** 2 / abs(last[0]) ** 2
    errors = {'omega': abs(omega.real / root.real - 1.0), 'q': abs(omega.imag / root.imag - 1.0),
              'port_ratio': abs(left / right / ratio - 1.0),
              'internal': abs(internal / (root.real * _BARRIER_LOSS) - 1.0),
              'sum': abs((left + right + internal) / (2.0 * omega.imag) - 1.0)}
    network = results_by_name['response'].sparameters(_PHYSICS, 's')
    checks = results_by_name['response'].result(_PHYSICS, 's')
    start, end = network.port_index('left:1'), network.port_index('right:1')
    differences = []
    for index, frequency in enumerate(network.frequency):
        (value, slope), _, beta = _barrier_waves(complex(2.0 * math.pi * frequency), 0.0)
        incident, reflected = 0.5 * (value - slope / (1j * beta)), 0.5 * (value + slope / (1j * beta))
        differences += [abs(network.s[index, start, start] - reflected / incident),
                        abs(network.s[index, end, start] - 1.0 / incident)]
    errors.update(s_exact=max(differences), s_power=float(np.max(np.abs(checks['power_sum'] - 1.0))),
                  s_reciprocity=float(np.max(checks['reciprocity_residual'])))
    return scaled_worst_result(errors, _BARRIER_LIMITS, rates=[left, right, internal], port_ratio_reference=ratio,
                               q_factor=omega.real / (2.0 * omega.imag))


# ---- membrane_plate_mode_projection: the run of membrane_plate_port_supported (simply supported plate strip W x W,
# incident mode 1 crossing unchanged) with a mode_projection along x onto 2 numeric plate strip modes (the 3rd by
# cut-off is mode 1's bending partner, the same profile): a_1(x) = A exp(-j beta x) with the analytic plate root, a_2
# ~ 0, and plate_walls ['supported', 'supported'].
_PROJECTION_NAME = 'strip_modes'
_PROJECTION_MODES = 2
_PROJECTION_POINTS = 9
_PROJECTION_TOLERANCE = 1e-2
_PROJECTION_LEAK_LIMIT = 1e-3


def _plate_projection_specs():
    spec = _supported_port_specs()['strip']
    physics = spec.physics[0]
    projection = FeatureSpec(_PROJECTION_NAME, 'mode_projection', [], {
        'guide_axis': 'x', 'cross_start': 0.0, 'cross_end': _GUIDE_WIDTH, 'start': 0.1 * _GUIDE_WIDTH,
        'end': 0.9 * _GUIDE_WIDTH, 'points': _PROJECTION_POINTS, 'mode_count': _PROJECTION_MODES})
    return {'strip': replace(spec, title='Self-test: plate strip mode projection',
                             physics=[replace(physics, features=list(physics.features) + [projection])])}


def _check_plate_projection(results_by_name):
    result = results_by_name['strip'].result(_PHYSICS, _PROJECTION_NAME)
    positions = np.asarray(result['x'], dtype=np.float64)
    series = result['series']
    first = (np.asarray(series['mode_1_re'], dtype=np.float64) + 1j * np.asarray(series['mode_1_im'], dtype=np.float64))
    second = np.hypot(np.asarray(series['mode_2_re'], dtype=np.float64),
                      np.asarray(series['mode_2_im'], dtype=np.float64))
    beta = _plate_guide_beta(_plate_guide_frequency())
    expected = _PORT_AMPLITUDE * np.exp(-1j * beta * positions)
    walls = result.get('plate_walls')
    errors = {'mode_1': float(np.max(np.abs(first - expected))) / _PORT_AMPLITUDE,
              'mode_2': float(np.max(second)) / _PORT_AMPLITUDE,
              'walls': float(list(walls or ()) != ['supported', 'supported'])}
    return scaled_worst_result(errors, {'mode_1': _PROJECTION_TOLERANCE, 'mode_2': _PROJECTION_LEAK_LIMIT,
                                        'walls': 0.5},
                               beta_expected=beta, plate_walls=walls, mode_1_measured=[[value.real, value.imag]
                                                                                       for value in first])


MEMBRANE_PORT_NUMERIC_CASES = (
    SelfTestCase(
        'membrane_port_sections', 'Membrane: ports on sections of a face (two guides side by side)',
        'A film guide W x W (W = 0.2 mm, y walls clamped) split along x by a clamped line at W / 2, ports on the sections '
        '[0, W / 2] and [W / 2, W] of x_lo and x_hi (4 modes each), incident mode 1 on the lower x_lo section at 1.5 c / '
        f'W, h = W / 16 quadratic: reflected fraction below {_REFLECTION_LIMIT:g}, power balance to '
        f'{_BALANCE_TOLERANCE:g}, outgoing mode 1 against A exp(-j beta W) of the half guide ('
        f'{_SECTIONS_PHASE_TOLERANCE:g} of A), the upper guide silent ({_SECTIONS_CROSSTALK_LIMIT:g}) and the section '
        'extras.',
        _sections_specs, _check_sections),
    SelfTestCase(
        'membrane_port_two_tensions', 'Membrane: numeric film port strip modes (two tensions across the guide)',
        f'A film guide W x W with tension T below W / 2 and {_TWO_TENSION_RATIO:g} T above (same areal density), ports '
        f'on x_lo (incident mode 1) and x_hi, {_TWO_TENSION_FACTOR:g} c / (2 W), h = W / 16 quadratic: reflected '
        f'fraction below {_REFLECTION_LIMIT:g}, power balance to {_BALANCE_TOLERANCE:g}, outgoing mode 1 against A '
        'exp(-j beta W) with beta of a finite-difference two-tension strip '
        f'({_TWO_TENSION_REFERENCE_CELLS} cells; {_TWO_TENSION_PHASE_TOLERANCE:g} of A) and tension_spread 1 / 2.',
        _two_tension_specs, _check_two_tensions),
    SelfTestCase(
        'membrane_port_resonance', 'Membrane: resonance of a leaky cavity behind a port (eigenfrequency with ports)',
        'A film guide W wide, x_lo clamped, cavity 2 W of rho_s then 0.5 W of '
        f'{_LOAD_DENSITY_RATIO:g} rho_s ending in a port: the complex resonance nearest the target beta_1 = pi / W '
        'against the root of beta_1 cos(beta_1 L) + j beta_2 sin(beta_1 L) = 0 (Re f to '
        f'{_CAVITY_REAL_TOLERANCE:g}, Im f to {_CAVITY_IMAG_TOLERANCE:g} relative; Q ~ 3), h = W / 24 quadratic.',
        _cavity_specs, _check_cavity),
    SelfTestCase(
        'membrane_port_barriers', 'Membrane: loss rate per port and S-parameters of a drum between two barriers',
        f'Half a film guide (symmetry on the centre line) with a drum of length W between barriers of '
        f'{_BARRIER_RATIO:g} rho_s, {_BARRIER_LENGTHS[1]:g} and {_BARRIER_LENGTHS[3]:g} W long, ports at both ends, '
        f'h = W / 10 quadratic, against the transfer matrix of mode 1: complex frequency, ratio of the loss rates of the '
        f'ports ({_BARRIER_LIMITS["port_ratio"]:g}), internal rate omega eta, sum omega / Q; S11 and S21 beside and on '
        f'the resonance ({_BARRIER_LIMITS["s_exact"]:g}), power balance and reciprocity.',
        _barrier_specs, _check_barriers),
    SelfTestCase(
        'membrane_plate_mode_projection', 'Membrane: mode projection on numeric plate strip modes',
        'The membrane_plate_port_supported run (simply supported plate strip, incident mode 1 crossing unchanged) with a '
        f'mode_projection along x onto {_PROJECTION_MODES} plate strip modes at {_PROJECTION_POINTS} positions: a_1 '
        f'against A exp(-j beta x) of the analytic plate root ({_PROJECTION_TOLERANCE:g} of A), |a_2| below '
        f'{_PROJECTION_LEAK_LIMIT:g} A, plate_walls supported on both walls.',
        _plate_projection_specs, _check_plate_projection),
)
