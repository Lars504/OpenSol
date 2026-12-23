"""Model-layer monitors of the drift_diffusion noise analysis (noise.py) in the frequency_response study: device_noise
and dopant_spread with their validation, and the terminals whose noise the estimates count; imported by
definition.py."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES
from ...core.solve_method import HeldObject, MethodStep
from ...model.definition_helpers import is_axisymmetric, mesh_kind_of
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path, refusal_issue
from .magnetic_transport import HALL_FEATURE
from .noise import GEIGER_CONSEQUENCE, HALL_CONSEQUENCE, IMPACT_CONSEQUENCE, SITE_ARRAYS, dopant_spread, noise_spectra

NOISE_FEATURE_NAME, SPREAD_FEATURE_NAME = 'device_noise', 'dopant_spread'
NOISE_FEATURE_TYPES = (NOISE_FEATURE_NAME, SPREAD_FEATURE_NAME)
NOISE_SERIES = ('total', 'motion', 'pairs', 'light', 'traps', 'flicker', 'thermal', 'shot')
_TERMINAL_FEATURES = ('ohmic_contact', 'gate', 'schottky_contact')
_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)


def noise_terminals(physics_spec) -> int:
    """Terminals whose noise a frequency_response study solves: one transposed solve each per frequency."""
    return len({str((feature.params or {}).get('terminal', '')) for feature in physics_spec.features
                if feature.enabled and feature.type in NOISE_FEATURE_TYPES and isinstance(feature.params, dict)})


def noise_memory_items(physics_spec, unknowns) -> list:
    """Host items of the noise sources and the transposed solves (loads, solutions, sensitivities per terminal)."""
    terminals = noise_terminals(physics_spec)
    if not terminals:
        return []
    return [('noise sources and sensitivities',
             int(unknowns) * (SITE_ARRAYS * FLOAT64_BYTES // 3 + 5 * terminals * COMPLEX128_BYTES))]


def noise_method_step(physics_spec, points, labels) -> MethodStep:
    """SolveMethod step of the sensitivities and the sum over the noise sources; labels: its memory items."""
    terminals = noise_terminals(physics_spec)
    return MethodStep(
        'noise', 'Add up the noise of every source (impedance field)',
        f'At each of the {points} frequencies one solve with the transposed matrix per terminal ({terminals}) tells '
        'how much a small disturbance at any place changes the current of that terminal. Every random process '
        '(carriers crossing between neighbours, recombination and generation, light, traps) then adds its own strength '
        'times the square of this sensitivity; random dopants add the same way.',
        creates=tuple(HeldObject(label) for label in labels),
        equation=(r'\mathbf{A}^{\mathsf{T}} \mathbf{y} &= \mathbf{J}^{\mathsf{T}} \mathbf{w}, \quad \mathbf{g} = '
                  r'\mathbf{w} - \mathbf{y} \\ S_{I} &= \sum_{s} \left| g_{s} \right|^{2} S_{s}, \quad S_{s} = 2 '
                  r'\left( R_{s}^{+} + R_{s}^{-} \right)'),
        symbols=((r'\mathbf{A}, \mathbf{J}', 'the small-signal matrix and the Jacobian with the rows of the contacts'),
                 (r'\mathbf{w}', 'the sum over the held rows that gives the current of the terminal'),
                 (r'\mathbf{g}', 'sensitivity of the current to an extra carrier or charge at every place'),
                 ('S_{I}', 'spectral density of the current noise'),
                 (r'R_{s}^{+}, R_{s}^{-}', 'forward and backward events per second of source s')))


def _apply(ctx, solver, feature_spec, values, selection):
    """Request the terminal's noise; the (terminal, input) names are the monitor object."""
    terminal = str(values['terminal'])
    solver.request_noise(terminal)
    return terminal, str(values['input'])


def _noise_result(session, solver, names, feature_spec, options):
    terminal, input_terminal, hooge = names
    data = noise_spectra(solver, terminal, hooge, input_terminal)
    planar = solver.current_unit != 'A'
    unit = 'A^2/(Hz m)' if planar else 'A^2/Hz'   # of a width W: x W, as the current per width
    shot = 2.0 * ELEMENTARY_CHARGE * abs(data['current'])
    series = {**data['parts'], 'thermal': data['thermal'], 'shot': np.full(data['frequency'].size, shot)}
    series = {name: series[name] for name in NOISE_SERIES}
    units = {name: unit for name in series}
    if 'input_referred' in data:
        series['input_referred'], units['input_referred'] = data['input_referred'], ('V^2 m/Hz' if planar else 'V^2/Hz')
    total = data['parts']['total']
    return {'kind': 'xy', 'x': data['frequency'], 'x_label': 'Frequency', 'x_unit': 'Hz',
            'y_label': 'Noise spectral density', 'series': series, 'series_units': units, 'terminal': terminal,
            'current': float(data['current']), 'total_last': float(total[-1]),
            'fano_factor': float(total[-1] / shot) if shot > 0.0 else math.nan}


def _spread_result(session, solver, names, feature_spec, options):
    data = dopant_spread(solver, *names)
    series = {name: data[name] for name in ('sigma_V', 'sigma_I', 'transconductance')}
    return {'kind': 'xy', 'x': data['frequency'], 'x_label': 'Frequency', 'x_unit': 'Hz', 'y_label': 'Spread',
            'series': series, 'series_units': {'sigma_V': 'V', 'sigma_I': 'A', 'transconductance': 'S'},
            'terminal': names[0], 'input': names[1], 'sigma_V_low': float(data['sigma_V'][0])}


def _issues(vctx, physics_spec, feature_spec, names) -> list:
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY or not vctx.spec.study.solves(physics_spec.name):
        issues.append(Issue('warning', path, f'{feature_spec.type} is filled only by a {FREQUENCY_RESPONSE_STUDY} '
                                             f'study that solves {physics_spec.name}: its result will be missing'))
    terminals = {feature.name for feature in physics_spec.features
                 if feature.enabled and feature.type in _TERMINAL_FEATURES}
    for name, value in names.items():
        if value not in terminals:
            issues.append(Issue('error', path, f"{name} '{value}' is no enabled ohmic_contact, schottky_contact or "
                                               f"gate of {physics_spec.name}; terminals: "
                                               f"{', '.join(sorted(terminals)) or 'none'}"))
    if any(feature.enabled and feature.type == 'light_emission' for feature in physics_spec.features):
        issues.append(Issue('error', path, f'{feature_spec.type} does not include the photons of a light_emission '
                                           'feature: disable one of them'))
    active = {feature.type for feature in physics_spec.features if feature.enabled}
    if HALL_FEATURE in active:
        issues.append(refusal_issue(vctx.spec, path, f'{feature_spec.type} does not include the direction-dependent '
                                                     f'diffusion of {HALL_FEATURE}', HALL_CONSEQUENCE))
    if 'geiger_mode' in active:
        issues.append(refusal_issue(vctx.spec, path, f'{feature_spec.type} beside geiger_mode does not know its '
                                                     'avalanches', GEIGER_CONSEQUENCE))
    if 'impact_ionization' in active and mesh_kind_of(vctx, physics_spec) in (TRIANGLE_MESH, TETRAHEDRON_MESH):
        issues.append(refusal_issue(vctx.spec, path, f'{feature_spec.type} with impact_ionization needs a tensor mesh '
                                                     '(rectangular cells)', IMPACT_CONSEQUENCE))
    return issues


def _validate_noise(vctx, physics_spec, feature_spec, values):
    names = {'terminal': values.get('terminal') or ''}
    if values.get('input'):
        names['input'] = values['input']
    return _issues(vctx, physics_spec, feature_spec, names)


def _validate_spread(vctx, physics_spec, feature_spec, values):
    issues = _issues(vctx, physics_spec, feature_spec, {name: values.get(name) or '' for name in ('terminal', 'input')})
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if not vctx.spec.is_3d and not is_axisymmetric(settings) and settings.get('thickness') is None:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            'dopant_spread of a planar 2D device needs the setting thickness (its width along z): a '
                            'wider device averages over more dopants'))
    return issues


def _apply_noise(ctx, solver, feature_spec, values, selection):
    hooge = float(values['hooge_n']), float(values['hooge_p'])
    return *_apply(ctx, solver, feature_spec, values, selection), hooge


NOISE_FEATURE = FeatureType(
    NOISE_FEATURE_NAME, 'Noise of a terminal current', 'monitor', None, result_kind='xy',
    params=(
        Param('terminal', 'str', '', label='Terminal',
              help='ohmic_contact, schottky_contact or gate whose short-circuit current noise is computed.',
              tip='Contact or gate whose current noise you want, for example the drain or the cathode.'),
        Param('input', 'str', '', label='Input terminal',
              help='Contact or gate the noise is referred to: input_referred = S_I / |Y_terminal,input|^2; '
                   'empty: none.',
              tip='Optional: the terminal that controls the device, for example the gate. The noise is then also given '
                  'as a voltage at this terminal.'),
        Param('hooge_n', 'float', 0.0, label='1/f parameter of the electrons', min=0.0,
              help='Hooge parameter alpha_H of the mobility fluctuation, S_mu / mu^2 = alpha_H / (f N) per control '
                   'volume with N electrons; 0: none. It is measured per process (1e-6 to 1e-3), not a '
                   'material constant.',
              tip='Strength of the 1/f noise from a fluctuating mobility; 0 leaves it out. Take it from a '
                  'measurement.'),
        Param('hooge_p', 'float', 0.0, label='1/f parameter of the holes', min=0.0, help='alpha_H of the holes.',
              tip='The same for the holes.')),
    summary='Noise of the current through a contact: thermal, shot, generation-recombination and 1/f noise versus '
            'frequency, split by origin. Needs a frequency response study.',
    description="frequency_response study; no ac_voltage needed. Result 'xy' versus frequency [Hz]: one-sided spectral "
                'density S_I of the current into `terminal` with every terminal held at its DC voltage '
                '(impedance-field method on the small-signal matrix), A^2/Hz (planar 2D: A^2/(Hz m) per metre of '
                f"width); series {', '.join(NOISE_SERIES)}: motion = drift and diffusion of the carriers (thermal "
                'noise in equilibrium, shot noise over a barrier), pairs = recombination, generation, tunnelling and '
                'impact ionisation (McIntyre excess noise), light = the generation features and coupled light as '
                'photons arriving at random, traps = interface_traps (1/f with their depth), flicker = Hooge mobility '
                'fluctuation, and the references thermal = 4 k T Re Y and shot = 2 q |I|. With `input` also '
                'input_referred [V^2/Hz; planar 2D V^2 m/Hz: divide by the width]. Extras: current [A; A/m], '
                'total_last and fano_factor = total / shot at the highest frequency. For the detection limit of a '
                "sensor (noise_equivalent_input) a derived curve reads one series, input 'physics.feature:total', in "
                'planar 2D times the device width. An external_circuit and the intensity noise of the light add '
                'nothing; the terminal must reach every mirror plane. Impact ionisation needs a tensor mesh; not with '
                'light_emission, geiger_mode or hall_effect.',
    apply=_apply_noise, result=_noise_result, validate=_validate_noise, grids=_GRIDS)

SPREAD_FEATURE = FeatureType(
    SPREAD_FEATURE_NAME, 'Spread from random dopants', 'monitor', None, result_kind='xy',
    params=(
        Param('terminal', 'str', '', label='Output terminal',
              help='Contact whose current defines the threshold (the drain).',
              tip='Contact whose current is watched, for example the drain.'),
        Param('input', 'str', '', label='Input terminal',
              help='Terminal whose voltage restores the current (the gate): sigma_V = sigma_I / |Y_terminal,input|.',
              tip='Terminal whose voltage has to change to restore the current, for example the gate.')),
    summary='How much the threshold voltage of equal transistors differs because dopant atoms sit at random places. '
            'Needs a frequency response study.',
    description="frequency_response study; no ac_voltage needed. Result 'xy' versus frequency [Hz]; use the lowest one "
                '(well below the carrier response). Every control volume holds a Poisson number of independent '
                'dopants; their charge, at fixed mobility, moves the current of `terminal`: series sigma_I [A], '
                'transconductance |Y_terminal,input| [S] and sigma_V [V] = sigma_I / it, the standard deviation of the '
                'input voltage at fixed current (threshold spread when the bias is near threshold, at a small output '
                'voltage). Linear: for spreads below about V_T. Planar 2D: a device of width = the setting thickness; '
                'dopants are spread over the width too, so percolation paths of narrow devices are averaged. Dopants '
                'inside contacts are left out. Extra: sigma_V_low at the lowest frequency.',
    apply=_apply, result=_spread_result, validate=_validate_spread, grids=_GRIDS)

NOISE_FEATURES = (NOISE_FEATURE, SPREAD_FEATURE)
