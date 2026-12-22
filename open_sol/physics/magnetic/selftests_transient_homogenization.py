"""Self-tests of the laminated cores and litz windings of magnetic_fields_transient (transient_homogenization.py):
compute-light 1D cuts (8 triangles, perfect magnetic conductor y faces, insulation on x_lo, an applied H_y on x_hi, so B
is uniform and the FEM step is exactly a scalar recursion): a lamination stack under a field step against the replayed
recursion of its Foster series and the exact sheet-diffusion series B(t) = mu0 H0 ((1 - F) + F mu_s (1 - sum 2 / q_k^2
exp(-q_k^2 t / tau))); a litz bundle under a sinusoidal field (low-order proximity model) against its replay and the
classical proximity loss phi sigma a^2 omega^2 B0^2 / 8 per volume, and the fitted model against its replay. cpu
backend. Registered by definition_transient; TRANSIENT_HOMOGENIZATION_3D_CASES (the lamination step on a 48-tetrahedron
Kuhn box of magnetic_fields_transient_3d; the litz tensor law without a run; a litz ring under a field step on 150
tetrahedra) by definition_transient3d."""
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
_FITTED_MU = 0.9995            # mu_dc of the fitted run's strands: taken as 1 (materials.NEAR_VACUUM), with a warning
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
    """The whole window a litz coil at zero current (copper strands), H_y = H0 sin(omega t) at x_hi: the low-order
    proximity model (backward Euler, mu_dc 1) and the fitted one (BDF2, mu_dc _FITTED_MU: computed as 1)."""
    specs = {}
    for label, poles, scheme, mu in (('low_order', 0, 'backward_euler', 1.0),
                                     ('fitted', _FITTED_POLES, 'bdf2', _FITTED_MU)):
        materials = [MaterialSpec('strands', properties={'mu_dc': mu, 'sigma_dc': _COPPER}, selection=['block'])]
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
                     f'{_FITTED_POLES}-branch fit over {_LITZ_BAND[0]:g} .. {_LITZ_BAND[1]:g} Hz (BDF2; its strands of '
                     f'mu_dc {_FITTED_MU:g} are computed as mu_dc 1, with a warning). The B_y '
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
# litz winding: its tensor law without a run and a field step on a one-cube-high ring (below)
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


# ---- magnetic_fields_transient_3d litz winding: the tensor law of its region, no run ----
# A TensorDispersiveRegion built as _bind_dispersive builds it (strand_frames of per-element strand directions, a zero
# row taking the coil axis; the proximity series across, litz_axial_series along) against the frequency-domain laws of
# homogenization.py (the AC types') and the exact axial 1 + phi beta(s) at real BDF rates s = c0 / dt
_LAW_RADIUS = 0.5e-3           # m: copper strands, T = mu0 sigma a^2 = 18 us
_LAW_FILL = 0.5
_LAW_BAND = (10.0, 1e5)        # Hz: three axial strand modes exact (j_0m^2 / T <= 10 x 2 pi f_max), the rest lumped
_LAW_POLES = 6                 # the fitted proximity series (its branches go through the tensor)
_LAW_BRIDGE_FREQUENCIES = (1e-3, 1e2, 1e3, 1e4, 1e5)   # Hz; 1e-3: |k a| below the small-argument series of both
_LAW_FREQUENCIES = (1e2, 1e3, 1e4, 1e5)                # Hz: the axial series against litz_axial_permeability
_LAW_RATES = (1e2, 1e4, 1e5, 1e6)                      # 1/s: BDF rates c (c T from 2e-3 to 18)
_LAW_DIRECTIONS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0),
                   (0.0, 0.0, 0.0), (-0.6, 0.0, 0.8))  # unit strand directions per element; the zero row: no current
_LAW_FALLBACK = (0.0, 1.0, 0.0)  # the coil axis a zero row takes
_LAW_PROBE = (0.3, -0.5, 0.8)    # crossed with each strand direction: two directions across the strands
_IDENTITY_TOLERANCE = 1e-12    # float64 identities: the Bessel ratio by both paths, the frame algebra, dc and moment
# the lumped tail of the axial series against the exact modes beyond it, relative to |mu_a - 1| (~(omega / p_4)^2 x
# the tail share: about 3e-4 at f_max)
_AXIAL_LAW_TOLERANCE = 5e-3


def _check_litz_law(results_by_name):
    """No run: the s-domain strand law of the time-domain series (strand_polarizability_s, litz_reluctivity_ratio) at s
    = j omega against homogenization's strand_polarizability and 1 / litz_proximity_permeability; litz_axial_series:
    its dc value 1, its first moment phi T / 8, its value at j omega against litz_axial_permeability; the region's
    frames (orthonormal, right-handed, the third row the strand direction or the fallback axis) and its step tensor
    R^T diag(nu(c)) R at c = 0 and the rates: the strand direction an eigenvector with 1 / (mu0 mu_a(c)), every
    direction across it with nu0 nu_r(c), symmetric; the axial reluctivity at the rates against 1 / (mu0 (1 + phi
    beta(c)))."""
    from .homogenization import litz_axial_permeability, litz_proximity_permeability, strand_polarizability
    from .transient_homogenization import (SeriesPart, TensorDispersiveRegion, litz_axial_series,
                                           litz_reluctivity_ratio, proximity_series, strand_constant, strand_frames,
                                           strand_polarizability_s)
    checks = SubChecks()
    radius, fill = _LAW_RADIUS, _LAW_FILL
    bridge = transverse_bridge = 0.0
    for frequency in _LAW_BRIDGE_FREQUENCIES:
        omega = 2.0 * math.pi * frequency
        exact = strand_polarizability(omega, _COPPER, radius)
        bridge = max(bridge, abs(complex(strand_polarizability_s(1j * omega, _COPPER, radius)) - exact) / abs(exact))
        ratio = complex(litz_reluctivity_ratio(1j * omega, _COPPER, radius, fill))
        transverse_bridge = max(transverse_bridge,
                                abs(ratio * litz_proximity_permeability(omega, _COPPER, radius, fill) - 1.0))
    checks.add_error('polarizability_s_domain', bridge, _IDENTITY_TOLERANCE)
    checks.add_error('proximity_s_domain', transverse_bridge, _IDENTITY_TOLERANCE)
    constant = strand_constant(_COPPER, radius)
    axial = litz_axial_series(_COPPER, radius, fill, _LAW_BAND[1])
    residues, poles = np.ravel(axial.residues), np.ravel(axial.poles)
    checks.add_error('axial_dc', abs(complex(axial.value(0.0)) - 1.0), _IDENTITY_TOLERANCE)
    checks.add_error('axial_first_moment', abs(float(np.sum(residues / poles)) / (fill * constant / 8.0) - 1.0),
                     _IDENTITY_TOLERANCE)
    worst = 0.0
    for frequency in _LAW_FREQUENCIES:
        omega = 2.0 * math.pi * frequency
        exact = litz_axial_permeability(omega, _COPPER, radius, fill)
        worst = max(worst, abs(complex(axial.value(1j * omega)) - exact) / abs(exact - 1.0))
    checks.add_error('axial_series_ac', worst, _AXIAL_LAW_TOLERANCE, exact_modes=axial.n_branches - 1)
    transverse, fit_error = proximity_series(_COPPER, radius, fill, *_LAW_BAND, _LAW_POLES)
    directions, fallback = np.asarray(_LAW_DIRECTIONS), np.asarray(_LAW_FALLBACK)
    count = directions.shape[0]
    norms = np.linalg.norm(directions, axis=1)
    axes = np.where(norms[:, None] > 0.5, directions / np.where(norms > 0.0, norms, 1.0)[:, None], fallback[None, :])
    frames = strand_frames(directions, fallback)
    checks.add_error('frames_orthonormal',
                     float(np.max(np.abs(np.einsum('eij,ekj->eik', frames, frames) - np.eye(3)[None]))),
                     _IDENTITY_TOLERANCE)
    checks.add_error('frames_right_handed', float(np.max(np.abs(np.linalg.det(frames) - 1.0))), _IDENTITY_TOLERANCE)
    checks.add_error('frames_strand_axis', float(np.max(np.abs(frames[:, 2, :] - axes))), _IDENTITY_TOLERANCE)
    region = TensorDispersiveRegion('winding', np.arange(count), frames,
                                    (SeriesPart(transverse, (0, 1)), SeriesPart(axial, (2,))), np.zeros((count, 3)),
                                    np.ones((count, 1)), 'self-test litz coil')
    across = np.cross(axes, np.asarray(_LAW_PROBE)[None, :])
    across /= np.linalg.norm(across, axis=1)[:, None]
    others = np.cross(axes, across)
    checks.add_error('dc_reluctivity', float(np.max(np.abs(MU0 * region.dc - 1.0))), _IDENTITY_TOLERANCE)
    tensor_error = law_error = 0.0
    for rate in (0.0, *_LAW_RATES):
        tensor = region.tensor(rate)
        along = 1.0 / (MU0 * axial.discrete(rate))
        transverse_value = transverse.discrete(rate) / MU0
        for vectors, value in ((axes, along), (across, transverse_value), (others, transverse_value)):
            mapped = np.einsum('eij,ej->ei', tensor, vectors)
            tensor_error = max(tensor_error, MU0 * float(np.max(np.abs(mapped - value * vectors))))
        tensor_error = max(tensor_error, MU0 * float(np.max(np.abs(tensor - np.swapaxes(tensor, 1, 2)))))
        if rate > 0.0:
            exact = 1.0 / (MU0 * (1.0 + fill * float(np.real(strand_polarizability_s(rate, _COPPER, radius)))))
            law_error = max(law_error, abs(along - exact) / abs(exact - 1.0 / MU0))
    checks.add_error('tensor_eigenvectors', tensor_error, _IDENTITY_TOLERANCE)
    checks.add_error('axial_series_real_rate', law_error, _AXIAL_LAW_TOLERANCE)
    return checks.result(strand_constant_s=constant, transverse_fit_error=fit_error,
                         axial_branches=axial.n_branches)


# ---- magnetic_fields_transient_3d litz winding under a field step: a one-cube-high ring (degree 1) ----
# 5 x 5 x 1 Kuhn cubes (150 tetrahedra), the winding the 8 cubes around the centre one (a coil around z at zero
# current), insulation x_lo, H_z stepped on at x_hi / y_lo / y_hi, PMC z faces. H = H0 z is the exact solution: no
# current flows and every element maps B_z z to H along z (z lies across an in-plane strand and along an axial one),
# the tetrahedra of one law filling z-invariant prisms (the Kuhn tetrahedra with x before y in their path fill {x >= y}
# of the cube, the others {x <= y}: their shared faces have no z normal part), so B_z per element is the scalar
# recursion of its series. The coils3d ramp is 0 on the outer ring nodes and 1 on the hole's, linear per tetrahedron:
# curl T is in-plane, turns / cell^2 everywhere except the two corner cubes whose hole corner is off the cube's Kuhn
# diagonal (x_hi y_lo and x_lo y_hi of the ring): there the prism away from the hole corner carries no current (its
# strand axis falls back to the coil axis z: the axial series) and the other one runs diagonally (sqrt(2) turns /
# cell^2). So the mean cross-section turns V / int |curl T| dV = 8 cell^2 / (6 + sqrt(2))
_RING_CELL = 2.5e-4            # m
_RING_CELLS = (5, 5, 1)
_RING_STRANDS, _RING_STRAND_DIAMETER = 4, 0.1e-3     # one turn of 4 copper strands: fill 0.466
_RING_SECTION = 8.0 * _RING_CELL ** 2 / (6.0 + math.sqrt(2.0))
_RING_TRANSVERSE_VOLUME = 7.0 * _RING_CELL ** 3      # strands across B_z: 6 cubes and 2 half cubes
_RING_AXIAL_VOLUME = _RING_CELL ** 3                 # the 2 current-free half cubes (the coil axis)
_RING_DT, _RING_STEPS = 1e-9, 50     # s: the low-order proximity time phi T / 4 = 21 ns, the lumped axial T / 8 = 23 ns
_RING_EXACT_FROM_STEP = 5            # samples from t = 5 dt against the series' continuous step responses
_RING_EXACT_TOLERANCE = 1e-2         # of mu0 H0: BDF2 at dt ~ tau / 21 (its backward-Euler start)
# probe -> (point in cells, law): an edge cube, the diagonal-strand prism and the current-free prism of the x_hi y_lo
# corner, the hole
_RING_PROBES = {'edge_flux': ((2.3, 1.4, 0.55), 'transverse'), 'corner_flux': ((3.2, 1.7, 0.45), 'transverse'),
                'axial_flux': ((3.7, 1.2, 0.45), 'axial'), 'hole_flux': ((2.4, 2.7, 0.35), 'air')}


def _litz_ring_specs():
    """The ring winding a litz coil around z (zero current, low-order proximity model, default band), H_z stepped on at
    x_hi / y_lo / y_hi, insulation x_lo, PMC z faces; B_z probes (_RING_PROBES)."""
    from .selftests_transient3d import _spec as transient_3d_spec
    cell = _RING_CELL
    size = tuple(count * cell for count in _RING_CELLS)
    features = [FeatureSpec('ground', 'magnetic_insulation', ['x_lo']),
                FeatureSpec('ends', 'perfect_magnetic_conductor', ['z_lo', 'z_hi']),
                FeatureSpec('applied', 'magnetic_field', ['x_hi', 'y_lo', 'y_hi'],
                            {'H_x': 0.0, 'H_y': 0.0, 'H_z': _STEP_FIELD, 'waveform': 'constant'}),
                FeatureSpec('litz', 'coil', ['winding'],
                            {'axis': 'z', 'turns': 1, 'drive': 'current', 'current': 0.0, 'waveform': 'constant',
                             'winding': 'litz', 'strands': _RING_STRANDS, 'strand_diameter': _RING_STRAND_DIAMETER,
                             'proximity_poles': 0}),
                *(FeatureSpec(name, 'probe', [f'{name}_point'], {'component': 'B_z'}) for name in _RING_PROBES)]
    geometry = [GeometrySpec('ring_outer', 'box', {'x0': cell, 'y0': cell, 'z0': 0.0, 'x1': 4 * cell, 'y1': 4 * cell,
                                                   'z1': cell}),
                GeometrySpec('ring_hole', 'box', {'x0': 2 * cell, 'y0': 2 * cell, 'z0': 0.0, 'x1': 3 * cell,
                                                  'y1': 3 * cell, 'z1': cell}),
                GeometrySpec('winding', 'difference', {'base': 'ring_outer', 'subtract': ['ring_hole']}),
                *(GeometrySpec(f'{name}_point', 'point', dict(zip('xyz', (cell * value for value in point))))
                  for name, (point, _) in _RING_PROBES.items())]
    materials = [MaterialSpec('strands', properties={'mu_dc': 1.0, 'sigma_dc': _COPPER}, selection=['winding'])]
    values = [_scalar_value('E_balance', f'{_MAGNETIC}_energy_balance_error'),
              _scalar_value('E_input', f'{_MAGNETIC}_input_energy'),
              _scalar_value('E_homogenized', f'{_MAGNETIC}_homogenized_loss_energy'),
              _scalar_value('P_proximity', f'{_MAGNETIC}_litz_proximity_loss')]
    return {_BOX_SCHEME: transient_3d_spec(
        f'Self-test: 3D litz ring under a field step ({_BOX_SCHEME})', size, features, cell, materials, geometry,
        {'time_step': _RING_DT, 'time_scheme': _BOX_SCHEME, 'discretization': 'linear',
         'gauge_regularization': _BOX_GAUGE}, _RING_STEPS * _RING_DT, derived_values=values)}


def _ring_fill():
    return _RING_STRANDS * math.pi * (0.5 * _RING_STRAND_DIAMETER) ** 2 / _RING_SECTION


def _check_litz_ring(results_by_name):
    """Per probe B_z against the replayed recursion of its law (the low-order proximity series across the strands,
    litz_axial_series along them, mu0 H0 in the hole) and from t = 5 dt against the series' continuous step response
    (mu0 H0 (1 - exp(-t / tau)), tau = phi T / 4; mu0 H0 (constant + sum r_k (1 - exp(-p_k t)))); proximity_loss and
    homogenized_loss_energy against the replays x the volumes of each law; the energy balance."""
    from .transient_homogenization import (DEFAULT_LITZ_F_MAX, DEFAULT_LITZ_F_MIN, litz_axial_series,
                                           proximity_series)
    checks = SubChecks()
    fill, radius = _ring_fill(), 0.5 * _RING_STRAND_DIAMETER
    transverse, _ = proximity_series(_COPPER, radius, fill, DEFAULT_LITZ_F_MIN, DEFAULT_LITZ_F_MAX, 0)
    axial = litz_axial_series(_COPPER, radius, fill, DEFAULT_LITZ_F_MAX)
    replays = {'transverse': _replay(transverse, False, lambda t: _STEP_FIELD, _RING_DT, _RING_STEPS, _BOX_SCHEME),
               'axial': _replay(axial, True, lambda t: _STEP_FIELD, _RING_DT, _RING_STEPS, _BOX_SCHEME)}
    applied = MU0 * _STEP_FIELD
    tau = fill * MU0 * _COPPER * radius ** 2 / 4.0
    residues, poles = np.ravel(axial.residues), np.ravel(axial.poles)
    continuous = {'transverse': lambda times: applied * (1.0 - np.exp(-times / tau)),
                  'axial': lambda times: applied * (float(axial.constant) + (
                      residues[None, :] * (1.0 - np.exp(-np.outer(times, poles)))).sum(axis=1))}
    for scheme, results in results_by_name.items():
        for name, (_, law) in _RING_PROBES.items():
            steps, measured = _probe_series(results, name, _RING_DT, _RING_STEPS)
            expected = replays[law][0][steps - 1] if law in replays else np.full(steps.shape, applied)
            checks.add_error(f'{name}_replay', _max_relative(measured, expected), _BOX_REPLAY_TOLERANCE)
            if law in continuous:
                late = steps >= _RING_EXACT_FROM_STEP
                exact = continuous[law](steps[late] * _RING_DT)
                checks.add_error(f'{name}_continuous', float(np.max(np.abs(measured[late] - exact))) / applied,
                                 _RING_EXACT_TOLERANCE)
        loss = _RING_TRANSVERSE_VOLUME * replays['transverse'][1] + _RING_AXIAL_VOLUME * replays['axial'][1]
        checks.add_error(f'{scheme}_proximity_loss', _relative(_derived_value(results, 'P_proximity'), loss[-1]),
                         _BOX_REPLAY_TOLERANCE)
        checks.add_error(f'{scheme}_loss_energy', _relative(_derived_value(results, 'E_homogenized'),
                                                            _RING_DT * float(loss.sum())), _BOX_REPLAY_TOLERANCE)
        derived = results.summary()['derived']
        supplied = float(derived['E_input'])
        checks.add_error(f'{scheme}_energy_balance', abs(float(derived['E_balance'])) / abs(supplied),
                         _BOX_BALANCE_TOLERANCE, input_energy=supplied)
    return checks.result(fill=fill, proximity_time_s=tau, axial_branches=axial.n_branches)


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
                     f'|energy_balance_error| / input_energy {_BOX_BALANCE_TOLERANCE:g}.'),
        specs=_lamination_3d_specs, check=_check_lamination_3d),
    SelfTestCase(
        name='magnetic_transient_3d_litz_law',
        label='Transient magnetics 3D: litz winding tensor law (no run)',
        description=('No model run: the transient_homogenization pieces of a magnetic_fields_transient_3d litz coil '
                     f'(copper strands of radius {_LAW_RADIUS * 1e3:g} mm, fill {_LAW_FILL:g}, band '
                     f'{_LAW_BAND[0]:g} .. {_LAW_BAND[1]:g} Hz). The s-domain strand polarizability and bundle '
                     'reluctivity ratio at s = j omega against homogenization.strand_polarizability and 1 / '
                     f'litz_proximity_permeability (the AC types\' laws, {len(_LAW_BRIDGE_FREQUENCIES)} frequencies '
                     f'down to the small-argument series) to {_IDENTITY_TOLERANCE:g}; litz_axial_series: dc value 1 and '
                     f'first moment phi T / 8 to {_IDENTITY_TOLERANCE:g}, its value at j omega against '
                     f'litz_axial_permeability relative to |mu_a - 1| within {_AXIAL_LAW_TOLERANCE:g} (the lumped tail '
                     f'beyond the exact strand modes); a TensorDispersiveRegion of {len(_LAW_DIRECTIONS)} elements '
                     'built as the solver builds it (strand_frames with a zero row taking the coil axis, the '
                     f'{_LAW_POLES}-branch proximity fit across and the axial series along): frames orthonormal, '
                     'right-handed, the strand direction (or the fallback) their third row; the step tensor at c = 0 '
                     'and BDF rates up to c T = 18: the strand direction an eigenvector with 1 / (mu0 mu_a(c)), every '
                     'direction across with nu0 nu_r(c), symmetric, the dc tensor nu0 I (all '
                     f'{_IDENTITY_TOLERANCE:g}); the axial reluctivity at the rates against 1 / (mu0 (1 + phi '
                     f'beta(c))) relative to its dispersive part within {_AXIAL_LAW_TOLERANCE:g}.'),
        specs=lambda: {}, check=_check_litz_law, max_wall_time=60.0),
    SelfTestCase(
        name='magnetic_transient_3d_litz_step',
        label='Transient magnetics 3D: litz ring under a field step',
        description=(f'Kuhn box {_RING_CELLS[0]} x {_RING_CELLS[1]} x {_RING_CELLS[2]} cubes of '
                     f'{_RING_CELL * 1e3:g} mm ({6 * math.prod(_RING_CELLS)} tetrahedra, Nedelec degree 1, '
                     f'{_BOX_SCHEME}): a litz coil around z at zero current on the ring of 8 cubes around the centre '
                     f'one (one turn of {_RING_STRANDS} copper strands of {_RING_STRAND_DIAMETER * 1e3:g} mm, low-order '
                     'proximity model, default band), magnetic_insulation x_lo, perfect_magnetic_conductor z faces, '
                     f'H_z = {_STEP_FIELD:g} A/m stepped on at x_hi / y_lo / y_hi; {_RING_STEPS} steps of '
                     f'{_RING_DT * 1e9:g} ns. H stays the uniform H0 z (exact), so B_z per element is the recursion of '
                     'its law: strands across B_z (curl T in-plane, also diagonal in a corner) the proximity series, '
                     'the current-free prisms of the two corner cubes off the Kuhn diagonal the axial series (their '
                     'strand axis the coil axis), the hole mu0 H0. The fill uses the mean section 8 cell^2 / (6 + '
                     'sqrt(2)) of that ramp. B_z probes in an edge cube, both prisms of a corner and the hole against '
                     f'the replayed recursions relative {_BOX_REPLAY_TOLERANCE:g}, from t = {_RING_EXACT_FROM_STEP} dt '
                     'against the continuous step responses mu0 H0 (1 - exp(-t / tau)), tau = phi mu0 sigma a^2 / 4, '
                     f'and of the axial series within {_RING_EXACT_TOLERANCE:g} mu0 H0, litz_proximity_loss and '
                     'homogenized_loss_energy against the replays x the volume of each law '
                     f'{_BOX_REPLAY_TOLERANCE:g}, |energy_balance_error| / input_energy {_BOX_BALANCE_TOLERANCE:g}.'),
        specs=_litz_ring_specs, check=_check_litz_ring),
)
