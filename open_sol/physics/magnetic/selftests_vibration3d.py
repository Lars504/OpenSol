"""Self-test of magnetostrictive_vibration_3d (solver_vibration3d.py): the rod of selftests_vibration along z, held by
rollers in a 1D state, at constant B (external field) and at constant H (applied face field), driven and as undamped
coupled modes (Delta-E effect), against the same bar theory, its quasi-static two-tone mixing against the second-order
terms of the law's own uniaxial state; the infinite-element layer around a coil and around a
permeable block in an applied field against magnetic_fields_ac_3d. No physics imports outside the checks."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, last_value, relative_error, scaled_worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)
from .selftests import _MAGNETIC
from .selftests_3d import _box
from .selftests_ac_fem3d import MAGNETIC_AC_3D_TYPE_NAME
from .selftests_infinite import (_NEDELEC_CURRENT, _NEDELEC_FIELD, _NEDELEC_FREQUENCY, _NEDELEC_LAYER, _nedelec_spec,
                                 _units)
from .selftests_vibration import (_B_BIAS, _B_DRIVE, _F1_NOMINAL, _H_BIAS, _H_DRIVE, _LENGTH, _LOSS, _MIX_FACTOR,
                                  _PHYSICS, _bias_state, _eigen_study, _material, _modulus, _phasor, _rod_frequencies,
                                  _rows, _table, _tip_theory)

_CELL = 2.5e-3          # m: one cell across, 8 along the rod (6 quadratic tetrahedra each)
_FACTORS = (0.3, 0.7)   # x _F1_NOMINAL
_TOLERANCE = 2e-3       # relative complex u_z(L): P2 dispersion (32 cells per wavelength at _F1_NOMINAL)
# relative frequency of modes 1 and 2, uncalibrated: 8 quadratic elements in 1D give +1.0e-6 and +8.2e-5, an upper bound
# (the tetrahedra's space contains them); mode 1 must resolve the Delta-E shift of 1.6e-4 at _H_BIAS
_EIGEN_TOLERANCES = (1e-5, 2e-4)
# two-tone mixing: a uniform state, exact on linear elements, in a rod of two cells
_MIX_LENGTH = 2 * _CELL
_MIX_FREQUENCIES = (_MIX_FACTOR * _F1_NOMINAL, 1.25 * _MIX_FACTOR * _F1_NOMINAL)   # Hz, far below its resonance
_MIX_DRIVES = (2.0, 3.0)        # x _H_DRIVE or _B_DRIVE of tones 1 and 2
_MIX_PHASES = (0.0, 30.0)       # deg
_MIX_STEP = 1e-3                # x the bias: central differences of the law's state (relative truncation ~1e-6)
# relative, uncalibrated: the gauge term shifts N by at most gauge_regularization x mu_r = 1e-4; inertia ~1e-7
_MIX_TOLERANCE = 1e-3
# infinite elements: the same real magnetic system as magnetic_fields_ac_3d on the same mesh and layer (no conductor,
# no magnetostriction), solved by another assembly: round-off and the solver residuals
_OPEN_SPACE_TOLERANCE = 1e-6
_OPEN_SPACE_MU = 10.0
_OPEN_SPACE_SOLID = {'youngs_modulus': 1e11, 'poisson_ratio': 0.3, 'rho': 7800.0}
_OPEN_SPACE_SOURCES = ('coil', 'external')
_RUNS = {'constant_b': ('constant_b', _B_BIAS, _B_DRIVE), 'constant_h': ('constant_h', _H_BIAS, _H_DRIVE)}


def _rod_specs(study, extra, title, length=_LENGTH, discretization='quadratic', loss=_LOSS, tones=()):
    """The two runs with one study and extra features; tones: ((name, drive factor, phase [deg]), ...) of drives that
    replace the small-signal one. The law is isotropic, so the rod along z with B_z (constant_b) or
    the transverse H_x (constant_h) is the 2D test's rod along y. constant_h: H on all six faces, every face natural,
    A fixed by the gauge term alone."""
    drives = {'constant_b': ('external_field', ['all'], 'B_z', _B_BIAS, _B_DRIVE),
              'constant_h': ('magnetic_field', ['x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi'], 'H_x', _H_BIAS,
                             _H_DRIVE)}

    def drive_features(kind, selection, component, bias, amplitude):
        return [FeatureSpec('drive', kind, selection, {f'{component}_bias': bias,
                                                       component: 0.0 if tones else amplitude}),
                *(FeatureSpec(f'drive_{tone}', kind, list(selection), {component: factor * amplitude, 'phase': phase,
                                                                       'tone': tone})
                  for tone, factor, phase in tones)]
    return {run: ModelSpec(
        title=f'Self-test: magnetostrictive rod on tetrahedra, {title}, {run}',
        domain=DomainSpec(size_x=_CELL, size_y=_CELL, size_z=length),
        geometry=[GeometrySpec('tip', 'point', {'x': 0.5 * _CELL, 'y': 0.5 * _CELL, 'z': length})],
        materials=[_material(loss)],
        physics=[PhysicsSpec(_PHYSICS, 'magnetostrictive_vibration_3d', settings={'discretization': discretization},
                             features=[FeatureSpec('sides', 'roller', ['x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo']),
                                       *drive_features(*drive), *extra])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study) for run, drive in drives.items()}


def _driven_specs():
    study = StudySpec(type=FREQUENCY_RESPONSE_STUDY,
                      settings={'frequencies': [factor * _F1_NOMINAL for factor in _FACTORS]})
    return _rod_specs(study, [FeatureSpec('tip_u', 'vibration_probe', ['tip'], {'quantity': 'u_z'})], 'driven')


def _eigen_specs():
    return _rod_specs(_eigen_study(), [FeatureSpec('modes', 'resonance_table')], 'modes')


def _mixing_specs():
    frequency_1, frequency_2 = _MIX_FREQUENCIES
    mixing = FeatureSpec('mix', 'two_tone_mixing', ['tip'], {'frequency_1': frequency_1, 'frequency_2': frequency_2})
    tones = tuple(zip(('tone_1', 'tone_2'), _MIX_DRIVES, _MIX_PHASES))
    return _rod_specs(StudySpec(type=STATIONARY_STUDY), [mixing], 'two-tone mixing', length=_MIX_LENGTH,
                      discretization='linear', loss=0.0, tones=tones)


def _check_driven(results_by_name):
    """Complex u_z(L) per run and frequency against selftests_vibration._tip_theory."""
    errors, tolerances, details = {}, {}, {}
    for run, (mode, bias, drive) in _RUNS.items():
        probe = results_by_name[run].result(_PHYSICS, 'tip_u')
        frequencies = np.asarray(probe['x'], dtype=np.float64)
        if frequencies.size != len(_FACTORS):
            raise ValueError(f'{run}: {frequencies.size} frequencies recorded, expected {len(_FACTORS)}')
        measured = np.asarray(probe['series']['u_z_re']) + 1j * np.asarray(probe['series']['u_z_im'])
        expected = [_tip_theory(mode, bias, drive, frequency, _LOSS) for frequency in frequencies]
        for factor, value, reference in zip(_FACTORS, measured, expected):
            errors[f'{run} {factor:g} f1'] = relative_error(complex(value), reference)
            tolerances[f'{run} {factor:g} f1'] = _TOLERANCE
        details[run] = {'measured': [str(value) for value in measured], 'expected': [str(value) for value in expected]}
    return scaled_worst_result(errors, tolerances, **details)


def _check_mixing(results_by_name):
    """Tip u_z and B along the drive against y(bias + d) = y0 + Y1 d + Y2 d^2 of the law's uniaxial state (central
    differences), d = Re(p1 e^{j w1 t} + p2 e^{j w2 t}): tones Y1 p_k, sum Y2 p1 p2, difference Y2 p2 p1* (w2 > w1),
    harmonics Y2 p_k^2 / 2, dc Y2 (|p1|^2 + |p2|^2) / 2; errors relative to |Y1 p1| and |Y2 p1 p2|. At constant B the
    flux has Y2 = 0: its products, on the scale |p1 p2| / bias, vanish."""
    errors, tolerances, details = {}, {}, {}
    f1, f2 = _MIX_FREQUENCIES
    frequencies = {'tone_1': f1, 'tone_2': f2, 'sum': f1 + f2, 'difference': f2 - f1, 'harmonic_1': 2.0 * f1,
                   'harmonic_2': 2.0 * f2, 'dc': 0.0}
    for run, (mode, bias, drive) in _RUNS.items():
        axis, component = (1, 'B_z') if mode == 'constant_b' else (0, 'B_x')   # the reference rod lies along y
        step = _MIX_STEP * bias
        states = [_bias_state(mode, bias + shift)[1:] for shift in (-step, 0.0, step)]
        table = _table(results_by_name[run].result(_PHYSICS, 'mix'))
        p1, p2 = (factor * drive * np.exp(1j * math.radians(phase))
                  for factor, phase in zip(_MIX_DRIVES, _MIX_PHASES))
        for quantity, values in (('u_z', [_MIX_LENGTH * float(eps[0, 1]) for eps, _ in states]),
                                 (component, [float(flux[0, axis]) for _, flux in states])):
            low, centre, high = values
            first, second = (high - low) / (2.0 * step), (high + low - 2.0 * centre) / (2.0 * step ** 2)
            if quantity == 'B_z':
                second = 0.0   # B is the drive itself
            expected = {'tone_1': first * p1, 'tone_2': first * p2, 'sum': second * p1 * p2,
                        'difference': second * p2 * np.conj(p1), 'harmonic_1': 0.5 * second * p1 ** 2,
                        'harmonic_2': 0.5 * second * p2 ** 2, 'dc': 0.5 * second * (abs(p1) ** 2 + abs(p2) ** 2)}
            product_scale = abs(second * p1 * p2) or abs(p1 * p2) / bias
            for product, reference in expected.items():
                scale = abs(first * p1) if product.startswith('tone') else product_scale
                item = f'{run} {quantity} {product}'
                errors[item] = abs(_phasor(table[product], quantity) - reference) / scale
                tolerances[item] = _MIX_TOLERANCE
            details[f'{run} {quantity}'] = {'Y1': first, 'Y2': second, 'expected': {
                product: str(value) for product, value in expected.items()}, 'measured': {
                product: str(_phasor(table[product], quantity)) for product in expected}}
        for product, frequency in frequencies.items():
            errors[f'{run} {product} frequency'] = relative_error(float(table[product]['frequency']), frequency)
            tolerances[f'{run} {product} frequency'] = 1e-9
    return scaled_worst_result(errors, tolerances, **details)


def _check_eigen(results_by_name):
    """Modes 1 and 2 per run against the bar with E^B or E^H; the measured shift of mode 1 between the runs must be the
    Delta-E shift to 2 x the mode 1 tolerance (a shift lost altogether fails by 8 x)."""
    errors, tolerances, details, firsts = {}, {}, {}, {}
    for run, (mode, bias, _) in _RUNS.items():
        measured = _rows(results_by_name[run].result(_PHYSICS, 'modes'))
        expected = _rod_frequencies(_modulus(mode, bias).real)
        for number, (value, reference, tolerance) in enumerate(zip(measured, expected, _EIGEN_TOLERANCES), start=1):
            errors[f'{run} mode {number}'] = relative_error(value, reference)
            tolerances[f'{run} mode {number}'] = tolerance
        firsts[run] = (measured[0], expected[0])
        details[run] = {'measured': measured, 'expected': expected}
    shifts = [firsts['constant_b'][k] / firsts['constant_h'][k] - 1.0 for k in range(2)]
    errors['Delta-E shift of mode 1'] = abs(shifts[0] - shifts[1])
    tolerances['Delta-E shift of mode 1'] = 2.0 * _EIGEN_TOLERANCES[0]
    details['delta_E_shift'] = {'measured': shifts[0], 'expected': shifts[1]}
    return scaled_worst_result(errors, tolerances, **details)


def _open_space_spec(source, vibration):
    """selftests_infinite's half model with the cartesian layer at linear elements: source 'coil' (an air coil, here
    around a mu_dc 10 core) or 'external' (a mu_dc 10 block in B_x). vibration: the same as a stationary vibration
    model, core / block an elastic solid clamped on the midplane, the drive as bias and as small signal."""
    spec = _nedelec_spec(f'{source}, linear elements', MAGNETIC_AC_3D_TYPE_NAME, source)
    part, energy = 'block', 'energy'
    if source == 'coil':
        part, start = 'core', _NEDELEC_LAYER + 4   # the coil's opening
        spec.geometry.append(_box(part, _units(0, start, start), _units(2, start + 2, start + 2)))
    properties = {'mu_dc': _OPEN_SPACE_MU}
    physics = spec.physics[0]
    physics.settings['discretization'] = 'linear'
    if vibration:
        energy = 'bias_energy'
        properties.update(_OPEN_SPACE_SOLID)
        kept = [feature for feature in physics.features if feature.name in ('midplane', 'open_space')]
        if source == 'coil':
            coil = physics.feature('coil')
            kept.append(FeatureSpec('coil', 'vibration_coil', coil.selection, {
                'axis': coil.params['axis'], 'turns': coil.params['turns'], 'current_bias': _NEDELEC_CURRENT,
                'current': _NEDELEC_CURRENT}))
        else:
            kept += [FeatureSpec('applied', 'external_field', ['all'],
                                 {'B_x_bias': _NEDELEC_FIELD, 'B_x': _NEDELEC_FIELD, 'phase': 30.0}),
                     FeatureSpec('bias', 'bias_probe', ['p_block']),
                     *(FeatureSpec(f'probe_{axis}', 'vibration_probe', ['p_block'], {'quantity': f'B_{axis}'})
                       for axis in 'xyz')]
        spec.physics = [PhysicsSpec(_MAGNETIC, 'magnetostrictive_vibration_3d', settings={
            'discretization': 'linear', 'frequency': _NEDELEC_FREQUENCY, 'blocked_impedance': False},
            features=[*kept, FeatureSpec('clamp', 'fixed', ['x_lo'])])]
    spec.materials = [MaterialSpec(part, properties=properties, selection=[part])]
    spec.derived_values = [DerivedValueSpec('energy', f'{_MAGNETIC}_{energy}', [], GLOBAL_DERIVED_OPERATION)]
    return spec


def _open_space_specs():
    return {f'{kind}_{source}': _open_space_spec(source, kind == 'vibration')
            for source in _OPEN_SPACE_SOURCES for kind in ('ac', 'vibration')}


def _check_open_space(results_by_name):
    """Bias energy against twice the time-averaged AC energy at the same amplitude, bias flux linkage and
    small-signal impedance against the AC inductance, bias and small-signal |B| in the block against its probe."""
    checks = SubChecks()
    for source in _OPEN_SPACE_SOURCES:
        bias, average = (float(results_by_name[f'{kind}_{source}'].summary()['derived']['energy'])
                         for kind in ('vibration', 'ac'))
        checks.add_relative(f'{source}: bias energy', bias, 2.0 * average, _OPEN_SPACE_TOLERANCE)
    inductance = float(results_by_name['ac_coil'].result(_MAGNETIC, 'coil')['inductance'])
    coil = results_by_name['vibration_coil'].result(_MAGNETIC, 'coil')
    checks.add_relative('coil: bias flux linkage', float(coil['bias_flux_linkage']) / _NEDELEC_CURRENT, inductance,
                        _OPEN_SPACE_TOLERANCE)
    checks.add_relative('coil: small-signal inductance', float(coil['series']['impedance_im'][-1])
                        / (2.0 * math.pi * _NEDELEC_FREQUENCY), inductance, _OPEN_SPACE_TOLERANCE)
    expected = last_value(results_by_name['ac_external'], _MAGNETIC, 'probe_block')
    block = results_by_name['vibration_external']
    probe = block.result(_MAGNETIC, 'bias')
    checks.add_relative('external: bias B', math.hypot(*(probe[f'B_{axis}'] for axis in 'xyz')), expected,
                        _OPEN_SPACE_TOLERANCE)
    amplitudes = [float(block.result(_MAGNETIC, f'probe_{axis}')['series'][f'B_{axis}_abs'][-1]) for axis in 'xyz']
    checks.add_relative('external: small-signal B', math.hypot(*amplitudes), expected, _OPEN_SPACE_TOLERANCE)
    return checks.result(inductance=inductance, block_B=expected)


VIBRATION_3D_CASES = (
    SelfTestCase(
        name='magnetostrictive_rod_driven_3d',
        label='Magnetostrictive vibration 3D: driven rod at constant B and constant H vs bar theory',
        description=f'frequency_response of the magnetostrictive_rod_driven rod ({_LENGTH * 1e3:g} mm along z, '
                    f'{_CELL * 1e3:g} mm square, side faces and z_lo rollers, z_hi free: uniaxial strain, a 1D state) '
                    f'on {_CELL * 1e3:g} mm quadratic tetrahedra at '
                    f"{', '.join(f'{factor:g}' for factor in _FACTORS)} x "
                    f'the uncoupled first resonance. constant_b: external_field B_z = {_B_BIAS:g} T + {_B_DRIVE:g} T; '
                    f'constant_h: H_x = {_H_BIAS:g} + {_H_DRIVE:g} A/m applied on every face (A fixed by the gauge '
                    'term alone). The tip u_z phasor against u(L) = -s tan(kL) / (E k) with the law tangents at the '
                    f'bias (E^B, s = g B1; E^H = E^B - g^2 / N, s = g H1 / N): relative {_TOLERANCE:g}.',
        specs=_driven_specs, check=_check_driven),
    SelfTestCase(
        name='magnetostrictive_rod_delta_e_3d',
        label='Magnetostrictive vibration 3D: rod resonances at constant B and constant H (Delta-E) vs bar theory',
        description='eigenfrequency study of the magnetostrictive_rod_driven_3d rod, same two biases and 48 quadratic '
                    'tetrahedra: the first two coupled modes (loss factor ignored) against f_n = (2 n - 1) / (4 L) '
                    'sqrt(E / rho), E = E^B at constant B and E^B - g^2 / N at constant H: relative '
                    f'{_EIGEN_TOLERANCES[0]:g} / {_EIGEN_TOLERANCES[1]:g}, and the shift of mode 1 between the runs '
                    '(about 1.6e-4). The constant_h run has no insulation face: gradients of A must not appear as '
                    'modes near 0 Hz.',
        specs=_eigen_specs, check=_check_eigen),
    SelfTestCase(
        name='magnetostrictive_rod_mixing_3d',
        label='Magnetostrictive vibration 3D: quasi-static two-tone mixing vs the law\'s second-order terms',
        description=f'two_tone_mixing of a {_MIX_LENGTH * 1e3:g} mm piece of the rod, 12 linear tetrahedra (the state '
                    f'is uniform, exact on them), no loss, tones at {_MIX_FREQUENCIES[0]:.3g} and '
                    f'{_MIX_FREQUENCIES[1]:.3g} Hz, far below its resonance, the second at {_MIX_PHASES[1]:g} deg, '
                    'each its own drive feature beside the bias one. constant_h: magnetic_field features of H_x = '
                    f'{_MIX_DRIVES[0] * _H_DRIVE:g} and {_MIX_DRIVES[1] * _H_DRIVE:g} A/m; constant_b: external_field '
                    f'features of B_z = {_MIX_DRIVES[0] * _B_DRIVE:g} and {_MIX_DRIVES[1] * _B_DRIVE:g} T. Tip u_z and '
                    'B along the drive of all seven rows (complex) against Y1 p_k, Y2 p1 p2, Y2 p2 p1*, Y2 p_k^2 / 2 '
                    'and Y2 (|p1|^2 + |p2|^2) / 2, Y1 and Y2 the central differences of the sigma_zz = 0 state of the '
                    f'law over the bias: relative {_MIX_TOLERANCE:g} (uncalibrated). At constant B no product flux: '
                    'the products carry no applied field of their own.',
        specs=_mixing_specs, check=_check_mixing),
    SelfTestCase(
        name='magnetic_vibration_3d_infinite_elements',
        label='Magnetostrictive vibration 3D: infinite elements against magnetic_fields_ac_3d',
        description='The two half models of magnetic_ac_3d_infinite_elements (cartesian infinite_elements frame, '
                    f'symmetry on x_lo) at linear elements: the coil, around a mu_dc {_OPEN_SPACE_MU:g} core, and a '
                    f'mu_dc {_OPEN_SPACE_MU:g} block in an applied B_x of {_NEDELEC_FIELD:g} T at infinity, core and '
                    'block an elastic solid without magnetostriction clamped on x_lo. A stationary study with the same '
                    f'drive as bias and as small signal at {_NEDELEC_FREQUENCY:g} Hz solves the magnetic system of '
                    'magnetic_fields_ac_3d (same mesh, layer and gauge, no conductor) twice: bias energy = 2 x the '
                    'time-averaged AC energy (both sources; in the applied field that of the reduced field in the '
                    'layer), bias flux linkage / I and impedance / (j omega) = the AC inductance, |B| in the block = '
                    f'its AC probe (the small signal at 30 degrees); relative {_OPEN_SPACE_TOLERANCE:g}.',
        specs=_open_space_specs, check=_check_open_space),
)
