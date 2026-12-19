"""Self-tests of the laminated cores and litz windings of magnetic_fields_transient (transient_homogenization.py):
compute-light 1D cuts (8 triangles, perfect magnetic conductor y faces, insulation on x_lo, an applied H_y on x_hi, so B
is uniform and the FEM step is exactly a scalar recursion): a lamination stack under a field step against the replayed
recursion of its Foster series and the exact sheet-diffusion series B(t) = mu0 H0 ((1 - F) + F mu_s (1 - sum 2 / q_k^2
exp(-q_k^2 t / tau))); a litz bundle under a sinusoidal field (low-order proximity model) against its replay and the
classical proximity loss phi sigma a^2 omega^2 B0^2 / 8 per volume, and the fitted model against its replay. cpu
backend. Registered by definition_transient; TRANSIENT_HOMOGENIZATION_3D_CASES (the lamination step on a 48-tetrahedron
Kuhn box of magnetic_fields_transient_3d) by definition_transient3d."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec
from .selftests import _MAGNETIC, _derived_value, _scalar_value
from .selftests_thin_layers import _max_relative, _probe_series, _relative, _step_balance

_NU0 = 1.0 / MU0
_SIZE = 0.5e-3                 # m, the square window (all core / all winding)
_ELEMENT = 0.25e-3             # m: 8 triangles; A linear in x (exact in P1)
_PROBE = (0.3 * _SIZE, 0.5 * _SIZE)
_SCHEMES = ('backward_euler', 'bdf2')
_REPLAY_TOLERANCE = 1e-5       # FEM probe against the replay: float32 probe samples, float64 solves
_LOSS_TOLERANCE = 1e-6         # loss scalars against the replay (float64 throughout)
# lamination: mu_s 1000, sigma 2e6 S/m, d 0.5 mm: tau = 157 us, mode 1 decays in 64 us; 100 steps of 2 us
_SHEET_MU, _SHEET_SIGMA, _SHEET_THICKNESS, _STACKING, _MODES = 1000.0, 2e6, 0.5e-3, 0.95, 4
_STEP_FIELD = 100.0            # A/m, H_y stepped on at t = 0+
_LAMINATION_DT, _LAMINATION_STEPS = 2e-6, 100
_EXACT_FROM_STEP = 50          # samples from t = 50 dt (~1.6 decays of mode 1) against the exact sheet series
_EXACT_TOLERANCE = 1e-2        # of the final B: the scheme's error on mode 1 (backward Euler ~ 2e-3 there)
_EXACT_TERMS = 400             # terms of the exact series (its tail at t >= 50 dt is far below 1e-12)
# litz: copper strands d = 0.1 mm, 16 per turn in the 0.25 mm^2 window (fill 0.503); 500 Hz, 200 steps of 10 us
_COPPER = 5.8e7
_STRAND_DIAMETER, _STRANDS = 0.1e-3, 16
_LITZ_FIELD, _LITZ_FREQUENCY = 1e3, 500.0     # A/m amplitude, Hz
_LITZ_DT, _LITZ_STEPS = 1e-5, 200             # one period
_LITZ_BAND = (10.0, 2e4)                      # Hz: covers 1 / (2 pi dt) = 15.9 kHz
_FITTED_POLES = 6
_CLASSICAL_TOLERANCE = 1e-3    # mean discrete loss over the period against phi sigma a^2 omega^2 B0^2 / 8: the
                               # backward-Euler rate of the sine ((omega dt)^2 / 12 ~ 1e-4) and omega T phi / 4 ~ 1e-4


def _spec(title, features, materials, geometry, dt, steps, scheme, derived_values, waveform):
    """The _SIZE square on _ELEMENT triangles: insulation x_lo (default), perfect magnetic conductor y faces, H_y on
    x_hi with `waveform` (amplitude, kind, frequency); fixed dt over `steps` steps."""
    from .selftests_transient import _spec as transient_spec
    amplitude, kind, frequency = waveform
    common = [FeatureSpec('applied', 'magnetic_field', ['x_hi'], {'H_x': 0.0, 'H_y': amplitude, 'waveform': kind,
                                                                   'frequency': frequency}),
              FeatureSpec('walls', 'perfect_magnetic_conductor', ['y_lo', 'y_hi']),
              FeatureSpec('flux', 'probe', ['probe_point'], {'component': 'B_y'})]
    geometry = [GeometrySpec('block', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _SIZE, 'y1': _SIZE}),
                GeometrySpec('probe_point', 'point', {'x': _PROBE[0], 'y': _PROBE[1]}), *geometry]
    values = [_scalar_value('E_balance', f'{_MAGNETIC}_energy_balance_error'),
              _scalar_value('E_input', f'{_MAGNETIC}_input_energy'),
              _scalar_value('E_homogenized', f'{_MAGNETIC}_homogenized_loss_energy'), *derived_values]
    return transient_spec(f'{title} ({scheme})', (_SIZE, _SIZE), [*common, *features], _ELEMENT, materials, geometry,
                          {'time_step': dt, 'time_scheme': scheme}, steps * dt, derived_values=values)


def _replay(series, level, field_of, dt, steps, scheme):
    """(B per step, loss rate per volume per step) of the uniform-field recursion of a scalar FosterSeries: level (a
    lamination, x = mu0 H, B = constant x + sum z) or rate (a litz bundle, x = B, H = nu0 (gain B - offset)), the
    applied H = field_of(t_n), core.time_stepping.bdf_coefficients (BDF2: a backward-Euler first step)."""
    from ...core.time_stepping import bdf_coefficients
    branches = series.n_branches
    flux, states = [0.0], [np.zeros(branches)]
    dt_previous = None
    out_flux, out_loss = np.empty(steps), np.empty(steps)
    for step in range(steps):
        c0, weight, weight_previous = bdf_coefficients(dt, dt_previous, scheme)
        c = c0 / dt
        h_b = weight * flux[-1] + (weight_previous * flux[-2] if weight_previous else 0.0)
        h_z = weight * states[-1] + (weight_previous * states[-2] if weight_previous else 0.0)
        field = field_of((step + 1) * dt)
        if level:
            x = MU0 * field
            z = series.states(c, dt, x, None, h_z)
            value = float(series.constant * x + z.sum())
            loss = float(series.loss_rate(None, z, c * z - h_z / dt)) / MU0
        else:
            value = float((field / _NU0 + series.offset(c, dt, h_b, h_z)) / series.discrete(c))
            z = series.states(c, dt, value, h_b, h_z)
            loss = float(series.loss_rate(c * value - h_b / dt, z, None)) / MU0
        flux.append(value)
        states.append(np.asarray(z, dtype=np.float64).reshape(branches))
        out_flux[step], out_loss[step] = value, loss
        dt_previous = dt
    return out_flux, out_loss


# ---- lamination stack under a field step ----
def _lamination_series():
    from .foster_series import LEVEL, FosterSeries
    from .transient_homogenization import lamination_series
    array = lamination_series([_SHEET_MU], [_SHEET_SIGMA], _SHEET_THICKNESS, _STACKING, _MODES)
    return FosterSeries(float(np.ravel(array.constant)[0]), 0.0, np.ravel(array.residues), np.ravel(array.poles),
                        kind=LEVEL)


def _lamination_specs():
    """Per scheme: the whole window a laminated_core (normal x: B_y along the sheets), H_y stepped on at x_hi."""
    features = [FeatureSpec('stack', 'laminated_core', ['block'],
                            {'normal': 'x', 'stacking_factor': _STACKING, 'thickness': _SHEET_THICKNESS,
                             'n_modes': _MODES})]
    materials = [MaterialSpec('steel', properties={'mu_dc': _SHEET_MU, 'sigma_dc': _SHEET_SIGMA},
                              selection=['block'])]
    return {scheme: _spec('Self-test: lamination stack under a field step (magnetic_fields_transient)', features,
                          materials, [], _LAMINATION_DT, _LAMINATION_STEPS, scheme,
                          [_scalar_value('P_stack', f'{_MAGNETIC}_stack_loss')], (_STEP_FIELD, 'constant', 50.0))
            for scheme in _SCHEMES}


def _exact_stack_flux(times):
    """B(t) of the stack after the step H0 at t = 0 (the exact 1D sheet diffusion, its mode series)."""
    tau = MU0 * _SHEET_MU * _SHEET_SIGMA * _SHEET_THICKNESS ** 2 / 4.0
    q = (np.arange(1, _EXACT_TERMS + 1) - 0.5) * math.pi
    decay = (2.0 / q ** 2)[None, :] * np.exp(-np.outer(times, q ** 2) / tau)
    return MU0 * _STEP_FIELD * ((1.0 - _STACKING) + _STACKING * _SHEET_MU * (1.0 - decay.sum(axis=1)))


def _check_lamination(results_by_name):
    """Per scheme: the B_y probe against the replayed series recursion, from t = 50 dt against the exact sheet
    series, stack_loss and homogenized_loss_energy against the replay, the energy balance."""
    checks = SubChecks()
    series = _lamination_series()
    area = _SIZE * _SIZE   # per depth (1 m)
    final = float(_exact_stack_flux(np.array([_LAMINATION_STEPS * _LAMINATION_DT]))[0])
    for scheme, results in results_by_name.items():
        flux, loss = _replay(series, True, lambda t: _STEP_FIELD, _LAMINATION_DT, _LAMINATION_STEPS, scheme)
        steps, measured = _probe_series(results, 'flux', _LAMINATION_DT, _LAMINATION_STEPS)
        checks.add_error(f'{scheme}_replay', _max_relative(measured, flux[steps - 1]), _REPLAY_TOLERANCE)
        late = steps >= _EXACT_FROM_STEP
        exact = _exact_stack_flux(steps[late] * _LAMINATION_DT)
        checks.add_error(f'{scheme}_exact', float(np.max(np.abs(measured[late] - exact))) / final, _EXACT_TOLERANCE)
        checks.add_error(f'{scheme}_stack_loss', _relative(_derived_value(results, 'P_stack'), area * loss[-1]),
                         _LOSS_TOLERANCE)
        checks.add_error(f'{scheme}_loss_energy', _relative(_derived_value(results, 'E_homogenized'),
                                                            area * _LAMINATION_DT * float(loss.sum())),
                         _LOSS_TOLERANCE)
        _step_balance(checks, scheme, results)
    return checks.result(final_flux=final, branches=series.n_branches)


# ---- litz bundle under a sinusoidal field ----
def _litz_specs():
    """The whole window a litz coil at zero current (copper strands, mu_dc 1), H_y = H0 sin(omega t) at x_hi: the
    low-order proximity model (backward Euler) and the fitted one (BDF2)."""
    materials = [MaterialSpec('strands', properties={'mu_dc': 1.0, 'sigma_dc': _COPPER}, selection=['block'])]
    specs = {}
    for label, poles, scheme in (('low_order', 0, 'backward_euler'), ('fitted', _FITTED_POLES, 'bdf2')):
        features = [FeatureSpec('winding', 'coil', ['block'],
                                {'drive': 'current', 'current': 0.0, 'waveform': 'constant', 'turns': 1,
                                 'winding': 'litz', 'strands': _STRANDS, 'strand_diameter': _STRAND_DIAMETER,
                                 'litz_f_min': _LITZ_BAND[0], 'litz_f_max': _LITZ_BAND[1],
                                 'proximity_poles': poles})]
        specs[label] = _spec(f'Self-test: litz bundle in a sinusoidal field, {label} proximity model '
                             '(magnetic_fields_transient)', features, materials, [], _LITZ_DT, _LITZ_STEPS, scheme,
                             [_scalar_value('P_proximity', f'{_MAGNETIC}_winding_proximity_loss')],
                             (_LITZ_FIELD, 'sine', _LITZ_FREQUENCY))
    return specs


def _litz_fill():
    return _STRANDS * math.pi * (0.5 * _STRAND_DIAMETER) ** 2 / (_SIZE * _SIZE)


def _check_litz(results_by_name):
    """Per run: the B_y probe against the replayed recursion of its proximity series, proximity_loss and
    homogenized_loss_energy against the replay, the energy balance; the low-order run's mean loss over the period
    against the classical phi sigma a^2 omega^2 B0^2 / 8 (B0 = mu0 H0) per volume."""
    from .transient_homogenization import proximity_series
    from .waveforms import as_waveform
    checks = SubChecks()
    fill, radius = _litz_fill(), 0.5 * _STRAND_DIAMETER
    sine = as_waveform('sine', _LITZ_FREQUENCY, 0.0)

    def field_of(time):
        return _LITZ_FIELD * sine(time)

    area = _SIZE * _SIZE
    errors = {}
    for label, results in results_by_name.items():
        poles, scheme = (0, 'backward_euler') if label == 'low_order' else (_FITTED_POLES, 'bdf2')
        series, errors[label] = proximity_series(_COPPER, radius, fill, *_LITZ_BAND, poles)
        flux, loss = _replay(series, False, field_of, _LITZ_DT, _LITZ_STEPS, scheme)
        steps, measured = _probe_series(results, 'flux', _LITZ_DT, _LITZ_STEPS)
        checks.add_error(f'{label}_replay', _max_relative(measured, flux[steps - 1]), _REPLAY_TOLERANCE)
        checks.add_error(f'{label}_proximity_loss', _relative(_derived_value(results, 'P_proximity'),
                                                              area * loss[-1]), _LOSS_TOLERANCE)
        dissipated = _derived_value(results, 'E_homogenized')
        checks.add_error(f'{label}_loss_energy', _relative(dissipated, area * _LITZ_DT * float(loss.sum())),
                         _LOSS_TOLERANCE)
        _step_balance(checks, label, results)
        if label == 'low_order':
            omega = 2.0 * math.pi * _LITZ_FREQUENCY
            classical = fill * _COPPER * radius ** 2 * omega ** 2 * (MU0 * _LITZ_FIELD) ** 2 / 8.0 * area
            mean = dissipated / (_LITZ_STEPS * _LITZ_DT)
            checks.add_error('classical_proximity_loss', _relative(mean, classical), _CLASSICAL_TOLERANCE,
                             classical=classical)
    return checks.result(fill=fill, fit_errors=errors)


TRANSIENT_HOMOGENIZATION_CASES = (
    SelfTestCase(
        name='magnetic_transient_lamination_step',
        label='Transient magnetics: lamination stack under a field step',
        description=(f'Planar 1D cut ({_SIZE * 1e3:g} mm square, 8 triangles, perfect magnetic conductor y faces, '
                     'insulation x_lo), backward Euler and BDF2: the window a laminated_core (normal x, mu_s '
                     f'{_SHEET_MU:g}, sigma {_SHEET_SIGMA:g} S/m, d = {_SHEET_THICKNESS * 1e3:g} mm, F = '
                     f'{_STACKING:g}, {_MODES} exact modes + the lumped tail), H_y = {_STEP_FIELD:g} A/m stepped '
                     f'on at x_hi; {_LAMINATION_STEPS} steps of {_LAMINATION_DT * 1e6:g} us. The B_y probe '
                     f'against the replayed recursion of the series relative {_REPLAY_TOLERANCE:g}, from t = '
                     f'{_EXACT_FROM_STEP} dt against the exact sheet diffusion mu0 H0 ((1 - F) + F mu_s (1 - sum '
                     f'2 / q_k^2 exp(-q_k^2 t / tau))) within {_EXACT_TOLERANCE:g} of the final B, stack_loss and '
                     f'homogenized_loss_energy against the replay {_LOSS_TOLERANCE:g}, |energy_balance_error| / '
                     'input_energy 1e-8.'),
        specs=_lamination_specs, check=_check_lamination),
    SelfTestCase(
        name='magnetic_transient_litz_proximity',
        label='Transient magnetics: litz bundle proximity loss in a sinusoidal field',
        description=(f'Planar 1D cut ({_SIZE * 1e3:g} mm square, 8 triangles): the window a litz coil at zero '
                     f'current ({_STRANDS} copper strands of {_STRAND_DIAMETER * 1e3:g} mm, fill '
                     f'{_litz_fill():.3f}), H_y = {_LITZ_FIELD:g} sin(2 pi {_LITZ_FREQUENCY:g} t) A/m at x_hi, '
                     f'one period of {_LITZ_STEPS} steps: the low-order proximity model (backward Euler) and the '
                     f'{_FITTED_POLES}-branch fit over {_LITZ_BAND[0]:g} .. {_LITZ_BAND[1]:g} Hz (BDF2). The B_y '
                     f'probe against the replayed recursion relative {_REPLAY_TOLERANCE:g}, '
                     f'winding_proximity_loss and homogenized_loss_energy against the replay '
                     f'{_LOSS_TOLERANCE:g}, |energy_balance_error| / input_energy 1e-8; the low-order mean loss '
                     f'over the period against phi sigma a^2 omega^2 B0^2 / 8 per volume relative '
                     f'{_CLASSICAL_TOLERANCE:g}.'),
        specs=_litz_specs, check=_check_litz),
)


# ---- magnetic_fields_transient_3d: lamination stack under a field step on a tiny Kuhn box (degree 1) ----
# 2 x 2 x 2 Kuhn cubes (48 tetrahedra), PMC x faces, insulation y faces and z_lo, H_x stepped on at z_hi: B_x is
# uniform (A_y linear in z, exact on Nedelec degree 1), so the FEM step is the scalar recursion of the 2D case. The
# litz winding has no 3D self-test: a sinusoidal run over a period is not compute-light (the 2D case covers its series)
_BOX_CELL = 2.5e-4             # m, Kuhn cubes
_BOX_SIZE = (5e-4, 5e-4, 5e-4)
_BOX_PROBE = (1.0e-4, 1.6e-4, 3.3e-4)
_BOX_SCHEME = 'bdf2'
_BOX_GAUGE = 1e-9              # quiet gauge: its term ~1e-9 of the curl term
_BOX_REPLAY_TOLERANCE = 1e-4   # FEM against the replayed recursion (float32 probes, the gauge, round-off)
_BOX_BALANCE_TOLERANCE = 1e-6  # |energy_balance_error| / input_energy (one linear solve per step)


def _lamination_3d_specs():
    """The whole box a laminated_core (normal z: B_x along the sheets), H_x stepped on at z_hi; B_x probe."""
    from .selftests_transient3d import _spec as transient_3d_spec
    features = [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi', 'z_lo']),
                FeatureSpec('applied', 'magnetic_field', ['z_hi'], {'H_x': _STEP_FIELD, 'H_y': 0.0, 'H_z': 0.0,
                                                                    'waveform': 'constant'}),
                FeatureSpec('flux', 'probe', ['probe_point'], {'component': 'B_x'}),
                FeatureSpec('stack', 'laminated_core', ['block'],
                            {'normal': 'z', 'stacking_factor': _STACKING, 'thickness': _SHEET_THICKNESS,
                             'n_modes': _MODES})]
    geometry = [GeometrySpec('block', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _BOX_SIZE[0],
                                              'y1': _BOX_SIZE[1], 'z1': _BOX_SIZE[2]}),
                GeometrySpec('probe_point', 'point', dict(zip('xyz', _BOX_PROBE)))]
    materials = [MaterialSpec('steel', properties={'mu_dc': _SHEET_MU, 'sigma_dc': _SHEET_SIGMA},
                              selection=['block'])]
    values = [_scalar_value('E_balance', f'{_MAGNETIC}_energy_balance_error'),
              _scalar_value('E_input', f'{_MAGNETIC}_input_energy'),
              _scalar_value('E_homogenized', f'{_MAGNETIC}_homogenized_loss_energy'),
              _scalar_value('P_stack', f'{_MAGNETIC}_stack_loss')]
    return {_BOX_SCHEME: transient_3d_spec(
        f'Self-test: 3D lamination stack under a field step ({_BOX_SCHEME})', _BOX_SIZE, features, _BOX_CELL,
        materials, geometry, {'time_step': _LAMINATION_DT, 'time_scheme': _BOX_SCHEME, 'discretization': 'linear',
                              'gauge_regularization': _BOX_GAUGE},
        _LAMINATION_STEPS * _LAMINATION_DT, derived_values=values)}


def _check_lamination_3d(results_by_name):
    """The B_x probe against the replayed series recursion and from t = 50 dt against the exact sheet series,
    stack_loss and homogenized_loss_energy against the replay x the box volume, the energy balance."""
    checks = SubChecks()
    series = _lamination_series()
    volume = _BOX_SIZE[0] * _BOX_SIZE[1] * _BOX_SIZE[2]
    final = float(_exact_stack_flux(np.array([_LAMINATION_STEPS * _LAMINATION_DT]))[0])
    for scheme, results in results_by_name.items():
        flux, loss = _replay(series, True, lambda t: _STEP_FIELD, _LAMINATION_DT, _LAMINATION_STEPS, scheme)
        steps, measured = _probe_series(results, 'flux', _LAMINATION_DT, _LAMINATION_STEPS)
        checks.add_error(f'{scheme}_replay', _max_relative(measured, flux[steps - 1]), _BOX_REPLAY_TOLERANCE)
        late = steps >= _EXACT_FROM_STEP
        exact = _exact_stack_flux(steps[late] * _LAMINATION_DT)
        checks.add_error(f'{scheme}_exact', float(np.max(np.abs(measured[late] - exact))) / final, _EXACT_TOLERANCE)
        checks.add_error(f'{scheme}_stack_loss', _relative(_derived_value(results, 'P_stack'), volume * loss[-1]),
                         _BOX_REPLAY_TOLERANCE)
        checks.add_error(f'{scheme}_loss_energy', _relative(_derived_value(results, 'E_homogenized'),
                                                            volume * _LAMINATION_DT * float(loss.sum())),
                         _BOX_REPLAY_TOLERANCE)
        derived = results.summary()['derived']
        supplied = float(derived['E_input'])
        checks.add_error(f'{scheme}_energy_balance', abs(float(derived['E_balance'])) / abs(supplied),
                         _BOX_BALANCE_TOLERANCE, input_energy=supplied)
    return checks.result(final_flux=final, branches=series.n_branches)


TRANSIENT_HOMOGENIZATION_3D_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_lamination_step',
        label='Transient magnetics 3D: lamination stack under a field step',
        description=(f'Kuhn box ({_BOX_SIZE[0] * 1e3:g} mm cube, 2 x 2 x 2 cubes, 48 tetrahedra, Nedelec degree 1), '
                     'perfect magnetic conductor x faces, insulation y faces and z_lo, '
                     f'{_BOX_SCHEME}: the box a laminated_core (normal z, mu_s {_SHEET_MU:g}, sigma '
                     f'{_SHEET_SIGMA:g} S/m, d = {_SHEET_THICKNESS * 1e3:g} mm, F = {_STACKING:g}, {_MODES} exact '
                     f'modes + the lumped tail), H_x = {_STEP_FIELD:g} A/m stepped on at z_hi; {_LAMINATION_STEPS} '
                     f'steps of {_LAMINATION_DT * 1e6:g} us. The B_x probe against the replayed recursion of the '
                     f'series relative {_BOX_REPLAY_TOLERANCE:g}, from t = {_EXACT_FROM_STEP} dt against the exact '
                     f'sheet diffusion (as magnetic_transient_lamination_step) within {_EXACT_TOLERANCE:g} of the '
                     f'final B, stack_loss and homogenized_loss_energy against the replay {_BOX_REPLAY_TOLERANCE:g}, '
                     f'|energy_balance_error| / input_energy {_BOX_BALANCE_TOLERANCE:g}. (No 3D litz case: its '
                     'sinusoidal run is not compute-light; the 2D litz case covers the proximity series.)'),
        specs=_lamination_3d_specs, check=_check_lamination_3d),
)
