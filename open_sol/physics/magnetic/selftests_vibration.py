"""Self-tests of magnetostrictive_vibration (solver_vibration.py) on a magnetostrictive rod held in exactly 1D states,
against the piezomagnetic bar theory of the law's own tangents at the bias (built in the checks through
vibration_system.magnetostrictive_law): the driven tip response u(L) = u_static tan(kL) / (kL) at constant B (A held:
E^B) and constant H (applied tangential field: E^H = E^B - g^2 / N), the coupled eigenfrequencies f_n = (2n - 1) /
(4L) sqrt(E* / rho) at both and the Delta-E shift of E^H over a bias sweep, the two-tone mixing products against the
static second-order perturbation of the same model (finite differences of the bias), and the symmetry of the mixing
table under swapping the tones. Two coils driven by voltages through resistances are checked against the 2 x 2 coil
equations built from current-driven runs of the same model. No physics imports outside the checks."""
import math

import numpy as np

from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import (cpu_defaults, float32_value, max_relative_error, relative_error,
                                       scaled_worst_result)
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, ParameterSpec,
                           PhysicsSpec, StudySpec, SweepSpec)

_TYPE = 'magnetostrictive_vibration'
_PHYSICS = 'mag'
# ---- the rod: width (planar) / radius (axisymmetric) _WIDTH along x, length _LENGTH along y; x faces rollers (u_x =
# 0: with plane strain / the hoop strain 0 the strain is uniaxial eps_yy), y_lo roller, y_hi free ----
_LENGTH = 20e-3                # m
_ELEMENT = 0.5e-3              # m, uniform P2 triangles: 40 elements along the rod
_WIDTH = 2 * _ELEMENT          # m: the rollers keep the state 1D, so every element column carries the same solution
_YOUNGS = float32_value(60e9)  # Pa (float32-exact material values: the reference sees what the solver reads)
_POISSON = float32_value(0.3)
_RHO = float32_value(7800.0)   # kg/m^3
_MU_R = float32_value(100.0)
_SATURATION = float32_value(1.6)       # T
_LAMBDA = float32_value(2e-4)          # isotropic saturation magnetostriction (Galfenol-like)
_LOSS = float32_value(1e-2)            # mechanical loss factor of the driven runs
_B_BIAS = 0.8                  # T, constant-B runs
_B_DRIVE = 1e-3                # T
_H_BIAS = 3e3                  # A/m, constant-H runs
_H_DRIVE = 10.0                # A/m
_C22 = _YOUNGS * (1.0 - _POISSON) / ((1.0 + _POISSON) * (1.0 - 2.0 * _POISSON))   # plane strain / uniaxial modulus
_F1_NOMINAL = math.sqrt(_C22 / _RHO) / (4.0 * _LENGTH)                       # ~40 kHz, the uncoupled first mode
_DRIVEN_FACTORS = (0.3, 0.7, 1.3)      # x _F1_NOMINAL (between modes 1 and 2 at 1.3)
_DRIVEN_TOLERANCE = 2e-3       # relative complex u(L): P2 dispersion and the 2D triangulation of a 1D state
# relative frequency of modes 1 and 2 (P2 dispersion ~1e-8): well below the Delta-E shift, which is only ~1e-4 in
# frequency (the tanh curve saturates before g^2 / N gets large)
_EIGEN_TOLERANCE = 1e-6
_SWEEP_BIAS = (1e3, 3e3, 8e3)  # A/m: H bias values of the Delta-E sweep
_MIX_FACTOR = 1e-3             # quasi-static mixing tones: f1 = this x _F1_NOMINAL, f2 = 1.25 f1
_MIX_AMPLITUDES = (20.0, 30.0)  # A/m of tones 1 and 2
_FD_STEP = 30.0                # A/m: central differences of the bias (1e-2 H0)
_MIX_TOLERANCE = 2e-3          # relative: O((f / f_res)^2) dynamics, O(delta^2) differences
_NEWTON_TOLERANCE = 1e-13      # bias solves of the mixing runs (their second differences need it)
_SWAP_FACTORS = (0.45, 0.6)    # x _F1_NOMINAL: the dynamic tones of the swap runs (tone 2 at 30 deg)
_SWAP_PHASE = 30.0             # deg
_SWAP_TOLERANCE = 1e-9         # relative to each product's |u| / |B|: the same products assembled in the other order
# ---- two coils wound on the inner and outer half of the rod's width, A = 0 on x_lo, y_lo a symmetry plane ----
_COILS = ('inner', 'outer')
_COIL_TURNS = (50.0, 30.0)
_COIL_BIAS = 1.0               # A in each: B ~ 0.5 T
_COIL_CURRENT = 0.01           # A, small-signal amplitude of the current-driven runs (the outer coil doubled in one)
_COIL_VOLTAGES = (10.0, 5.0)   # V, the outer one at _SWAP_PHASE
_COIL_RESISTANCES = (500.0, 800.0)     # Ohm, of the order of the coil reactances
_COIL_FACTOR = 0.7             # x _F1_NOMINAL
_COIL_TOLERANCE = 1e-7         # relative: the same discrete operators solved two ways (round-off only)


# ---- specs ----
def _material(loss):
    return MaterialSpec('rod', properties={
        'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON, 'rho': _RHO, 'mechanical_loss_factor': loss,
        'mu_dc': _MU_R, 'saturation_polarization': _SATURATION, 'magnetostriction': _LAMBDA}, selection=['all'])


def _magnetic_features(mode, axisymmetric, h_drive):
    """constant_b: A held on x_lo (planar; axisymmetric: the axis) and x_hi so that B_y = bias + drive uniformly;
    constant_h: an applied H_x on y_lo / y_hi (natural x faces, the planar gauge anchored by the solver); coils: A = 0
    on x_lo only (coil features drive the rod)."""
    if mode == 'coils':
        return [FeatureSpec('ground', 'magnetic_insulation', ['x_lo'])]
    if mode == 'constant_b':
        scale = 0.5 * _WIDTH if axisymmetric else -_WIDTH   # axisymmetric A_phi = B r / 2, planar A_z = -B x
        features = [FeatureSpec('flux', 'magnetic_potential', ['x_hi'],
                                {'potential_bias': scale * _B_BIAS, 'potential': scale * _B_DRIVE})]
        if not axisymmetric:
            features.insert(0, FeatureSpec('ground', 'magnetic_insulation', ['x_lo']))
        return features
    return [FeatureSpec('field', 'magnetic_field', ['y_lo', 'y_hi'], {'H_x_bias': 'H0', 'H_x': h_drive})]


def _rod_spec(title, mode, study, axisymmetric=False, loss=_LOSS, extra=(), settings=None, h_bias=_H_BIAS,
              h_drive=_H_DRIVE, base='roller', shapes=()):
    """The rod model (module constants); h_drive: the small-signal H_x of the constant-H bias feature (tone 'all');
    base: the feature type of y_lo; shapes: more geometry."""
    mechanical = [FeatureSpec('sides', 'roller', ['x_hi'] if axisymmetric else ['x_lo', 'x_hi']),
                  FeatureSpec('base', base, ['y_lo'])]
    tip_x = 0.5 * _WIDTH
    physics_settings = {'discretization': 'quadratic', **(settings or {})}
    if axisymmetric:
        physics_settings['geometry'] = 'axisymmetric'
    return ModelSpec(
        title=f'Self-test: magnetostrictive rod, {title}', domain=DomainSpec(size_x=_WIDTH, size_y=_LENGTH),
        parameters=[ParameterSpec('H0', repr(float(h_bias)))],
        geometry=[GeometrySpec('tip', 'point', {'x': tip_x, 'y': _LENGTH}), *shapes],
        materials=[_material(loss)],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings=physics_settings,
                             features=[*mechanical, *_magnetic_features(mode, axisymmetric, h_drive), *extra])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=cpu_defaults(), study=study)


def _tip_probe():
    return FeatureSpec('tip_u', 'vibration_probe', ['tip'], {'quantity': 'u_y'})


def _driven_specs():
    study = StudySpec(type=FREQUENCY_RESPONSE_STUDY,
                      settings={'frequencies': [factor * _F1_NOMINAL for factor in _DRIVEN_FACTORS]})
    return {'constant_b': _rod_spec('constant B, planar', 'constant_b', study, extra=[_tip_probe()]),
            'constant_b_axisymmetric': _rod_spec('constant B, axisymmetric', 'constant_b', study, axisymmetric=True,
                                                 extra=[_tip_probe()]),
            'constant_h': _rod_spec('constant H, planar', 'constant_h', study, extra=[_tip_probe()])}


def _eigen_study(sweep=None):
    study = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2})
    if sweep is not None:
        study.sweep = sweep
    return study


def _eigen_specs():
    modes = [FeatureSpec('modes', 'resonance_table')]
    return {'constant_b': _rod_spec('modes at constant B', 'constant_b', _eigen_study(), extra=modes),
            'constant_h': _rod_spec('modes at constant H, bias sweep', 'constant_h',
                                    _eigen_study(SweepSpec('H0', list(_SWEEP_BIAS))), extra=modes)}


def _tone_features(amplitudes, phases):
    return [FeatureSpec(f'tone{index}', 'magnetic_field', ['y_lo', 'y_hi'],
                        {'H_x_bias': 0.0, 'H_x': amplitude, 'phase': phase, 'tone': f'tone_{index}'})
            for index, (amplitude, phase) in enumerate(zip(amplitudes, phases), start=1)]


def _mixing_specs():
    """Quasi-static two-tone run plus the three static runs at H0 - delta, H0, H0 + delta (bias probe at the tip)."""
    tight = {'nonlinear_tolerance': _NEWTON_TOLERANCE, 'nonlinear_max_iterations': 60}
    frequency_1 = _MIX_FACTOR * _F1_NOMINAL
    mixing = FeatureSpec('mix', 'two_tone_mixing', ['tip'], {'frequency_1': frequency_1,
                                                             'frequency_2': 1.25 * frequency_1})
    stationary = StudySpec(type=STATIONARY_STUDY)
    specs = {'mixing': _rod_spec('two-tone mixing, quasi-static', 'constant_h', stationary, loss=0.0,
                                 extra=[*_tone_features(_MIX_AMPLITUDES, (0.0, 0.0)), mixing], settings=tight,
                                 h_drive=0.0)}
    for name, shift in (('minus', -_FD_STEP), ('centre', 0.0), ('plus', _FD_STEP)):
        specs[name] = _rod_spec(f'static bias H0 {shift:+g} A/m', 'constant_h', stationary, loss=0.0,
                                extra=[FeatureSpec('tip_bias', 'bias_probe', ['tip'])], settings=tight,
                                h_bias=_H_BIAS + shift, h_drive=0.0)
    return specs


def _swap_specs():
    """The dynamic two-tone run and the same with the tones swapped (frequencies, amplitudes and phases)."""
    low, high = (factor * _F1_NOMINAL for factor in _SWAP_FACTORS)
    amplitudes, phases = _MIX_AMPLITUDES, (0.0, _SWAP_PHASE)
    stationary = StudySpec(type=STATIONARY_STUDY)
    return {'forward': _rod_spec('two-tone mixing, tones in order', 'constant_h', stationary, h_drive=0.0, extra=[
                *_tone_features(amplitudes, phases),
                FeatureSpec('mix', 'two_tone_mixing', ['tip'], {'frequency_1': low, 'frequency_2': high})]),
            'swapped': _rod_spec('two-tone mixing, tones swapped', 'constant_h', stationary, h_drive=0.0, extra=[
                *_tone_features(amplitudes[::-1], phases[::-1]),
                FeatureSpec('mix', 'two_tone_mixing', ['tip'], {'frequency_1': high, 'frequency_2': low})])}


def _coil_specs():
    """Stationary runs of the two-coil rod on linear triangles, the inner coil tone_1 and the outer tone_2, response at
    f = _COIL_FACTOR f1 plus a mixing table with both tones at one frequency (each tone row then has one coil driven):
    'currents' (equal currents, table at f), 'currents_double' (outer current doubled, table at 2 f: the coil impedances
    of the products), 'voltages' (table at f)."""
    frequency = _COIL_FACTOR * _F1_NOMINAL
    half = 0.5 * _WIDTH
    shapes = [GeometrySpec(name, 'rectangle', {'x0': index * half, 'y0': 0.0, 'x1': (index + 1) * half, 'y1': _LENGTH})
              for index, name in enumerate(_COILS)]
    drives = {'currents': (frequency, [{'current': _COIL_CURRENT}, {'current': _COIL_CURRENT}]),
              'currents_double': (2.0 * frequency, [{'current': _COIL_CURRENT}, {'current': 2.0 * _COIL_CURRENT}]),
              'voltages': (frequency, [
                  {'drive': 'voltage', 'voltage': voltage, 'resistance': resistance, 'phase': phase}
                  for voltage, resistance, phase in zip(_COIL_VOLTAGES, _COIL_RESISTANCES, (0.0, _SWAP_PHASE))])}
    specs = {}
    for run, (mixing_frequency, params) in drives.items():
        coils = [FeatureSpec(f'coil_{name}', 'vibration_coil', [name],
                             {'turns': turns, 'current_bias': _COIL_BIAS, 'tone': f'tone_{index}', **drive})
                 for index, (name, turns, drive) in enumerate(zip(_COILS, _COIL_TURNS, params), start=1)]
        mixing = FeatureSpec('mix', 'two_tone_mixing', ['tip'], {'frequency_1': mixing_frequency,
                                                                 'frequency_2': mixing_frequency})
        specs[run] = _rod_spec(f'two coils, {run}', 'coils', StudySpec(type=STATIONARY_STUDY), base='symmetry',
                               shapes=shapes, extra=[*coils, mixing, _tip_probe()],
                               settings={'discretization': 'linear', 'frequency': frequency})
    return specs


# ---- bar theory of the law ----
def _law():
    from .vibration_system import magnetostrictive_law
    return magnetostrictive_law(_YOUNGS, _POISSON, _MU_R, _SATURATION, magnetostriction=_LAMBDA)


def _bias_state(mode, bias):
    """(law, eps (1, 6), B (1, 3)) at the uniaxial bias: constant_b B = (0, bias, 0) with sigma_yy = 0; constant_h H_x =
    bias with sigma_yy = 0, B = (b, 0, 0) by Newton. Strain (0, e, 0, 0, 0, 0): the x rollers and plane strain / zero
    hoop strain."""
    law = _law()
    eps = np.zeros((1, 6))
    if mode == 'constant_b':
        flux = np.array([[0.0, float(bias), 0.0]])
        stiffness = law.tangents(eps, flux)[0]
        eps[0, 1] = -float(law.stress(eps, flux)[0, 1]) / float(stiffness[0, 1, 1])   # sigma linear in eps
        return law, eps, flux
    flux = np.array([[MU0 * _MU_R * float(bias), 0.0, 0.0]])
    for _ in range(100):
        C, G, N = law.tangents(eps, flux)
        residual = np.array([float(law.stress(eps, flux)[0, 1]), float(law.field(eps, flux)[0, 0]) - float(bias)])
        jacobian = np.array([[C[0, 1, 1], G[0, 1, 0]], [G[0, 1, 0], N[0, 0, 0]]])
        step = np.linalg.solve(jacobian, -residual)
        eps[0, 1] += step[0]
        flux[0, 0] += step[1]
        if abs(step[0]) <= 1e-15 * max(abs(eps[0, 1]), 1e-30) and abs(step[1]) <= 1e-15 * abs(flux[0, 0]):
            break
    return law, eps, flux


def _bias_tangents(mode, bias):
    """(C22, g, N) of the law at _bias_state: constant_b g = dsigma_yy / dB_y, N = dH_y / dB_y; constant_h g = dsigma_yy
    / dB_x, N = dH_x / dB_x."""
    law, eps, flux = _bias_state(mode, bias)
    C, G, N = law.tangents(eps, flux)
    axis = 1 if mode == 'constant_b' else 0
    return float(C[0, 1, 1]), float(G[0, 1, axis]), float(N[0, axis, axis])


def _modulus(mode, bias, loss=0.0):
    """E^B = C22 (1 + j eta) or E^H = C22 (1 + j eta) - g^2 / N (the loss on the elastic part only)."""
    c22, g, n = _bias_tangents(mode, bias)
    elastic = c22 * (1.0 + 1j * loss)
    return elastic if mode == 'constant_b' else elastic - g * g / n


def _tip_theory(mode, bias, drive, frequency, loss):
    """u_y(L) phasor of the driven rod: -s tan(kL) / (E k), s = g B1 (constant B) or g H1 / N (constant H), k = omega
    sqrt(rho / E) (complex with the loss)."""
    c22, g, n = _bias_tangents(mode, bias)
    modulus = _modulus(mode, bias, loss)
    source = g * drive if mode == 'constant_b' else g * drive / n
    k = 2.0 * math.pi * frequency * np.sqrt(_RHO / modulus)
    return complex(-source * np.tan(k * _LENGTH) / (modulus * k))


def _rod_frequencies(modulus, count=2):
    return [(2 * n - 1) / (4.0 * _LENGTH) * math.sqrt(modulus / _RHO) for n in range(1, count + 1)]


# ---- checks ----
def _check_driven(results_by_name):
    """Complex u_y(L) per frequency of the three runs against _tip_theory."""
    errors, tolerances, details = {}, {}, {}
    cases = {'constant_b': ('constant_b', _B_BIAS, _B_DRIVE), 'constant_b_axisymmetric': ('constant_b', _B_BIAS,
                                                                                        _B_DRIVE),
             'constant_h': ('constant_h', _H_BIAS, _H_DRIVE)}
    for run, (mode, bias, drive) in cases.items():
        probe = results_by_name[run].result(_PHYSICS, 'tip_u')
        frequencies = np.asarray(probe['x'], dtype=np.float64)
        measured = np.asarray(probe['series']['u_y_re']) + 1j * np.asarray(probe['series']['u_y_im'])
        if frequencies.size != len(_DRIVEN_FACTORS):
            errors[f'{run} frequency count'] = float(abs(frequencies.size - len(_DRIVEN_FACTORS)))
            tolerances[f'{run} frequency count'] = 0.5
            continue
        expected = [_tip_theory(mode, bias, drive, frequency, _LOSS) for frequency in frequencies]
        for frequency, value, reference in zip(frequencies, measured, expected):
            item = f'{run} {frequency / _F1_NOMINAL:.2f} f1'
            errors[item] = relative_error(complex(value), reference)
            tolerances[item] = _DRIVEN_TOLERANCE
        details[run] = {'E': str(_modulus(mode, bias, _LOSS)), 'measured': [str(value) for value in measured],
                        'expected': [str(value) for value in expected]}
    return scaled_worst_result(errors, tolerances, **details)


def _rows(result):
    rows = result['rows']
    if len(rows) < 2:
        raise ValueError(f'expected 2 resonances, got {len(rows)}')
    return [float(row[1]) for row in rows[:2]]


def _check_eigen(results_by_name):
    """Modes 1, 2 at constant B against E^B; per sweep value at constant H against E^H(H0); the Delta-E spread of the
    sweep must exceed 10 x the tolerance (else the comparison would not resolve the bias dependence)."""
    errors, tolerances, details = {}, {}, {}
    measured = _rows(results_by_name['constant_b'].result(_PHYSICS, 'modes'))
    expected = _rod_frequencies(_modulus('constant_b', _B_BIAS).real)
    for index, (value, reference) in enumerate(zip(measured, expected), start=1):
        errors[f'constant B mode {index}'] = relative_error(value, reference)
        tolerances[f'constant B mode {index}'] = _EIGEN_TOLERANCE
    details['constant_b'] = {'measured': measured, 'expected': expected}
    sweep = results_by_name['constant_h'].summary()['sweep']['results']
    if len(sweep) != len(_SWEEP_BIAS):
        errors['sweep value count'] = float(abs(len(sweep) - len(_SWEEP_BIAS)))
        tolerances['sweep value count'] = 0.5
    firsts = []
    for bias, entry in zip(_SWEEP_BIAS, sweep):
        measured = _rows(entry[f'{_PHYSICS}.modes'])
        expected = _rod_frequencies(_modulus('constant_h', bias).real)
        firsts.append(expected[0])
        for index, (value, reference) in enumerate(zip(measured, expected), start=1):
            item = f'constant H {bias:g} A/m mode {index}'
            errors[item] = relative_error(value, reference)
            tolerances[item] = _EIGEN_TOLERANCE
        details[f'H0 {bias:g}'] = {'measured': measured, 'expected': expected}
    spread = (max(firsts) - min(firsts)) / max(firsts)
    errors['Delta-E spread resolved'] = 10.0 * _EIGEN_TOLERANCE / max(spread, 1e-300)
    tolerances['Delta-E spread resolved'] = 1.0
    details['delta_E_spread'] = spread
    return scaled_worst_result(errors, tolerances, **details)


def _table(result):
    """{product: {column: value}} of a two_tone_mixing table."""
    return {row[0]: dict(zip(result['columns'], row)) for row in result['rows']}


def _phasor(row, quantity):
    return complex(row[f'{quantity}_re'], row[f'{quantity}_im'])


def _check_mixing(results_by_name):
    """Quasi-static products at the tip against the static Taylor terms of the model's own bias response u(H0 + d) =
    u0 + X1 d + X2 d^2 (central differences): tones X1 a_k, harmonics X2 a_k^2 / 2, dc X2 (a1^2 + a2^2) / 2, sum and
    difference X2 a1 a2 (relative to |X2 a1 a2|; tones to |X1 a1|)."""
    static = {name: float(results_by_name[name].result(_PHYSICS, 'tip_bias')['u_y'])
              for name in ('minus', 'centre', 'plus')}
    first = (static['plus'] - static['minus']) / (2.0 * _FD_STEP)
    second = (static['plus'] + static['minus'] - 2.0 * static['centre']) / (2.0 * _FD_STEP ** 2)
    a1, a2 = _MIX_AMPLITUDES
    expected = {'tone_1': first * a1, 'tone_2': first * a2, 'harmonic_1': 0.5 * second * a1 * a1,
                'harmonic_2': 0.5 * second * a2 * a2, 'dc': 0.5 * second * (a1 * a1 + a2 * a2),
                'sum': second * a1 * a2, 'difference': second * a1 * a2}
    table = _table(results_by_name['mixing'].result(_PHYSICS, 'mix'))
    errors, tolerances = {}, {}
    for product, reference in expected.items():
        scale = abs(first * a1) if product.startswith('tone') else abs(second * a1 * a2)
        errors[product] = abs(_phasor(table[product], 'u_y') - reference) / scale
        tolerances[product] = _MIX_TOLERANCE
    return scaled_worst_result(errors, tolerances, X1=first, X2=second, static=static,
                               measured={product: str(_phasor(table[product], 'u_y')) for product in expected},
                               expected=expected)


_SWAPPED = {'tone_1': 'tone_2', 'tone_2': 'tone_1', 'harmonic_1': 'harmonic_2', 'harmonic_2': 'harmonic_1',
            'sum': 'sum', 'difference': 'difference', 'dc': 'dc'}


def _check_swap(results_by_name):
    """Swapping the tones (frequency, amplitude, phase) maps tone_k / harmonic_k onto the other and leaves sum,
    difference (the higher tone unconjugated either way) and dc unchanged: u_x, u_y, B_x, B_y, frequencies."""
    forward = _table(results_by_name['forward'].result(_PHYSICS, 'mix'))
    swapped = _table(results_by_name['swapped'].result(_PHYSICS, 'mix'))
    errors, tolerances = {}, {}
    for vector in ('u', 'B'):
        components = (f'{vector}_x', f'{vector}_y')
        for product, other in _SWAPPED.items():
            # |u| or |B| of the product: the 1D state has u_x = B_y = 0, so those columns hold only round-off
            scale = math.hypot(*(abs(_phasor(forward[product], quantity)) for quantity in components))
            for quantity in components:
                item = f'{product} {quantity}'
                errors[item] = abs(_phasor(forward[product], quantity) - _phasor(swapped[other], quantity)) / scale
                tolerances[item] = _SWAP_TOLERANCE
    for product, other in _SWAPPED.items():
        errors[f'{product} frequency'] = relative_error(float(forward[product]['frequency']),
                                                        float(swapped[other]['frequency']))
        tolerances[f'{product} frequency'] = 1e-12
    return scaled_worst_result(errors, tolerances)


def _first_phasor(result, name):
    return complex(result['series'][f'{name}_re'][0], result['series'][f'{name}_im'][0])


def _check_coils(results_by_name):
    """The voltage-driven run against (diag(R) + Z) I = V with Z (and Z_blocked, and the tip motion per coil current)
    read off the two current-driven runs: with currents (I0, a I0), a = 1 and 2, coil 1 reports Z11 + a Z12 and coil 2
    Z22 + Z12 / a. Mixing: the open-circuit product voltages are bilinear in the tone currents, e = 2 p0 q0 h11 + (p0 q1
    + p1 q0) h12 + 2 p1 q1 h22 (sum; harmonic: half of it with q = p) of the 'currents' table, and drive the closed
    loops: I = -(diag(R) + Z(2 f))^-1 e, V = -R I; no current at dc."""
    names = [f'coil_{name}' for name in _COILS]
    coils = {run: [results.result(_PHYSICS, name) for name in names] for run, results in results_by_name.items()}
    tips = {run: _first_phasor(results.result(_PHYSICS, 'tip_u'), 'u_y') for run, results in results_by_name.items()}
    tables = {run: _table(results.result(_PHYSICS, 'mix')) for run, results in results_by_name.items()}
    matrices = {}
    for quantity in ('impedance', 'impedance_blocked'):
        equal, double = ([_first_phasor(coil, quantity) for coil in coils[run]]
                         for run in ('currents', 'currents_double'))
        mutual = double[0] - equal[0]
        matrices[quantity] = np.array([[equal[0] - mutual, mutual], [mutual, equal[1] - mutual]])
    resistances = np.diag(_COIL_RESISTANCES)
    voltages = np.array(_COIL_VOLTAGES) * np.exp(1j * np.radians([0.0, _SWAP_PHASE]))
    loops = resistances + matrices['impedance']
    currents = np.linalg.solve(loops, voltages)
    errors = {}
    for index, (name, coil) in enumerate(zip(names, coils['voltages'])):
        errors[f'{name} current'] = relative_error(_first_phasor(coil, 'current'), complex(currents[index]))
        for quantity, matrix in matrices.items():
            errors[f'{name} {quantity}'] = relative_error(_first_phasor(coil, quantity),
                                                          complex((matrix @ currents)[index] / currents[index]))
    per_outer = (tips['currents_double'] - tips['currents']) / _COIL_CURRENT
    per_inner = tips['currents'] / _COIL_CURRENT - per_outer
    errors['tip u_y'] = relative_error(tips['voltages'], complex(per_inner * currents[0] + per_outer * currents[1]))

    def vector(run, product, quantity):
        return np.array([_phasor(tables[run][product], f'{quantity}_{name}') for name in names])
    tones = [np.linalg.solve(loops, voltages * unit) for unit in np.eye(2)]
    product_impedance = np.stack([vector('currents_double', 'tone_1', 'voltage') / _COIL_CURRENT,
                                  vector('currents_double', 'tone_2', 'voltage') / (2.0 * _COIL_CURRENT)], axis=1)
    h11, h22, h12 = (vector('currents', product, 'voltage') for product in ('harmonic_1', 'harmonic_2', 'sum'))

    def product_current(first, second):
        p, q = first / _COIL_CURRENT, second / _COIL_CURRENT
        voltage = 2.0 * p[0] * q[0] * h11 + (p[0] * q[1] + p[1] * q[0]) * h12 + 2.0 * p[1] * q[1] * h22
        return -np.linalg.solve(resistances + product_impedance, voltage)
    expected = {'tone_1': tones[0], 'tone_2': tones[1], 'sum': product_current(*tones),
                'harmonic_1': 0.5 * product_current(tones[0], tones[0])}
    for product, reference in expected.items():
        errors[f'{product} currents'] = max_relative_error(vector('voltages', product, 'current'), reference)
    errors['sum voltages'] = max_relative_error(vector('voltages', 'sum', 'voltage'), -resistances @ expected['sum'])
    errors['dc current'] = float(np.max(np.abs(vector('voltages', 'dc', 'current'))) / np.max(np.abs(expected['sum'])))
    return scaled_worst_result(errors, dict.fromkeys(errors, _COIL_TOLERANCE),
                               impedance=[str(value) for value in matrices['impedance'].ravel()],
                               currents=[str(value) for value in currents],
                               sum_currents=[str(value) for value in expected['sum']])


VIBRATION_CASES = (
    SelfTestCase(
        name='magnetostrictive_rod_driven',
        label='Magnetostrictive vibration: driven rod at constant B and constant H vs bar theory',
        description=f'frequency_response of a {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm magnetostrictive rod (E '
                    f'{_YOUNGS:g} Pa, nu {_POISSON:g}, mu_r {_MU_R:g}, J_s {_SATURATION:g} T, lambda_s {_LAMBDA:g}, '
                    f'loss factor {_LOSS:g}; x faces rollers, y_lo roller, y_hi free: uniaxial strain, a 1D state) at '
                    f"{', '.join(f'{factor:g}' for factor in _DRIVEN_FACTORS)} x the uncoupled first resonance. "
                    f'constant_b (planar and axisymmetric): A held on the x faces, B_y = {_B_BIAS:g} T + {_B_DRIVE:g} '
                    f'T drive; constant_h (planar): H_x = {_H_BIAS:g} A/m + {_H_DRIVE:g} A/m applied on the y faces. '
                    'The tip u_y phasor against u(L) = -s tan(kL) / (E k), k = omega sqrt(rho / E), E^B = C22 (1 + j '
                    'eta), s = g B1 / E^H = C22 (1 + j eta) - g^2 / N, s = g H1 / N with C22, g, N the tangents of the '
                    'magneto-elastic law at the bias (its sigma_yy = 0 state): relative '
                    f'{_DRIVEN_TOLERANCE:g} (P2, {round(_LENGTH / _ELEMENT)} elements along the rod).',
        specs=_driven_specs, check=_check_driven),
    SelfTestCase(
        name='magnetostrictive_rod_delta_e',
        label='Magnetostrictive vibration: rod eigenfrequencies at constant B and H, Delta-E over a bias sweep',
        description='eigenfrequency runs (2 modes) of the magnetostrictive_rod_driven rod without loss: constant B '
                    f'({_B_BIAS:g} T) against f_n = (2n - 1) / (4L) sqrt(E^B / rho); constant H swept over H0 = '
                    f"{', '.join(f'{value:g}' for value in _SWEEP_BIAS)} A/m against E^H(H0) = C22 - g^2 / N of the "
                    f'law at each bias (the magnetic dofs condensed by the shift-invert solve): relative '
                    f'{_EIGEN_TOLERANCE:g}; the first-mode spread of the sweep must exceed 10 x that.',
        specs=_eigen_specs, check=_check_eigen),
    SelfTestCase(
        name='magnetostrictive_rod_mixing',
        label='Magnetostrictive vibration: quasi-static two-tone mixing vs the static second-order perturbation',
        description=f'Constant-H rod (H0 {_H_BIAS:g} A/m, no loss), tones of {_MIX_AMPLITUDES[0]:g} and '
                    f'{_MIX_AMPLITUDES[1]:g} A/m at {_MIX_FACTOR:g} and {1.25 * _MIX_FACTOR:g} x the first resonance '
                    '(quasi-static): the tip u_y of tone_1 / tone_2, harmonic_1 / _2, sum, difference and dc against '
                    'X1 a_k, X2 a_k^2 / 2, X2 a1 a2 and X2 (a1^2 + a2^2) / 2 with X1, X2 the central differences of '
                    f'the static tip displacement of the same model at H0 -/+ {_FD_STEP:g} A/m (Newton tolerance '
                    f'{_NEWTON_TOLERANCE:g}): relative {_MIX_TOLERANCE:g}. Checks the law\'s third derivative, the '
                    'second-order source assembly and its 1/2 and 1/4 factors end to end.',
        specs=_mixing_specs, check=_check_mixing),
    SelfTestCase(
        name='magnetostrictive_rod_mixing_swap',
        label='Magnetostrictive vibration: two-tone mixing table symmetric under swapping the tones',
        description=f'Dynamic constant-H rod (loss {_LOSS:g}) with tones at {_SWAP_FACTORS[0]:g} and '
                    f'{_SWAP_FACTORS[1]:g} x the first resonance, the second at {_SWAP_PHASE:g} deg; the same model '
                    'with the tones swapped (frequency, amplitude and phase): tone_k and harmonic_k exchange, sum, '
                    'difference and dc stay, for the u_x, u_y, B_x, B_y phasors at the tip (relative '
                    f"{_SWAP_TOLERANCE:g} of each product's |u| or |B|) and the product frequencies.",
        specs=_swap_specs, check=_check_swap),
    SelfTestCase(
        name='magnetostrictive_rod_voltage_coils',
        label='Magnetostrictive vibration: two voltage-driven coils vs the coil equations of current-driven runs',
        description=f'Rod with two coils ({_COIL_TURNS[0]:g} and {_COIL_TURNS[1]:g} turns on the inner and outer half '
                    f'of its width, {_COIL_BIAS:g} A bias each, A = 0 on x_lo, a symmetry plane on y_lo: the coils '
                    f'count their images) at {_COIL_FACTOR:g} x the first resonance, linear triangles. Two '
                    'current-driven runs give the 2 x 2 impedance matrix Z (free and blocked), the tip motion per '
                    f'ampere and the open-circuit mixing voltages; the run with sources of {_COIL_VOLTAGES[0]:g} and '
                    f'{_COIL_VOLTAGES[1]:g} V behind {_COIL_RESISTANCES[0]:g} and {_COIL_RESISTANCES[1]:g} Ohm must '
                    'then carry I = (R + Z)^-1 V, report the same impedances, move the tip accordingly and carry the '
                    'product currents -(R + Z(2 f))^-1 e of its closed loops (none at dc): relative '
                    f'{_COIL_TOLERANCE:g}, round-off only.',
        specs=_coil_specs, check=_check_coils),
)
