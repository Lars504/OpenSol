"""Self-tests of the periodic_steady_state study of magnetic_fields_transient (harmonic balance, periodic_fem.py): a
1D cut (symmetry on the y faces) of a conducting iron slab driven by a stranded coil strip, linear against
magnetic_fields_ac on the same mesh (round-off), saturating (planar and axisymmetric) and two-tone against long BDF2
runs of the time-dependent study (harmonic tables of the coil voltage, the loss per period); a linear coil in an
external circuit on a periodic cell, a thin conducting sheet and a laminated core with a litz coil against
magnetic_fields_ac per harmonic; coils behind switches against the closed form and behind a diode against BDF2; a
nonlinear magnet cycled past its knee against its load line; a Jiles-Atherton layer against a scalar loop; an iron block
in open space (BEM exterior, infinite elements) in a field applied at infinity against magnetic_fields_ac and
magnetostatics. Specs built fresh; registered by definition_transient."""
import cmath
import math

from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import (GLOBAL_DERIVED_OPERATION, PERIODIC_STEADY_STATE_STUDY, STATIONARY_STUDY,
                             TIME_DEPENDENT_STUDY, SelfTestCase)
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_magnet_materials import _MAGNET, _properties, _Reference, _bisected

TRANSIENT_TYPE_NAME = 'magnetic_fields_transient'   # = definition_transient.MAGNETIC_TRANSIENT_TYPE_NAME (not imported)
AC_TYPE_NAME = 'magnetic_fields_ac'
MAGNETOSTATICS_TYPE_NAME = 'magnetostatics'
_PHYSICS = 'magnetic'
_COIL = 'coil'

# Layout (x: r axisymmetric): iron 0 < x < 1 mm (x = 0 the slab's mid-plane, A = 0, or the axis), air gap, a stranded
# coil strip 1.2 < x < 1.4 mm (in air: R_dc 0), air to 2 mm; a natural x_hi (H_y = 0 outside the coil: a perfect
# magnetic conductor, magnetic_fields_ac and the run beside it a symmetry plane, which has no other effect on the coil
# voltage) and symmetry on the y faces (a 1D cut; the coil reaches both planes, so its terminal voltage and the totals
# share the factor 4): the coil is a current sheet of H0 = N I / height over the slab
_WINDOW = (2e-3, 0.2e-3)       # m
_IRON = 1e-3                   # m
_COIL_X = (1.2e-3, 1.4e-3)     # m
_ELEMENT = 0.05e-3             # m (skin depth at 200 Hz, mu_r 1000, 2 MS/m: 0.8 mm; 16 elements)
_MU, _SIGMA, _POLARIZATION = 1000.0, 2e6, 1.6   # 1, S/m, T (knee H ~ J_s / (mu0 mu_r) = 1.3 kA/m)
_TURNS = 10
_FREQUENCY = 200.0             # Hz
_LINEAR_CURRENT = 0.05         # A: H0 = 2.5 kA/m (linear iron)
_SATURATING_CURRENT = 0.08     # A: H0 = 4 kA/m, about 3 x the knee: the iron surface saturates
_TWO_TONE_BASE = 100.0         # Hz: tones 200 and 300 Hz (orders 2 and 3), products at every order of 100 Hz
_TWO_TONE_TERMS = '2 0.05 0; 3 0.04 30'   # sum_of_sines (order, amplitude x current 1 A, phase deg): 2.5 + 2 kA/m
_STEPS_PER_PERIOD = 400        # BDF2 reference
# periods of the BDF2 reference: the slowest slab mode decays with mu sigma (2 a)^2 / pi^2 = 1 ms (linear mu_r, the
# slowest; saturation and the axisymmetric rod are faster), so the analysed last period starts after >= 10 ms (e^-10 of
# the start-up); the extra 0.05 period closes the window ending at the whole periods
_PERIODS = {'saturating': 3.05, 'two_tone': 2.05}   # 5 ms / 10 ms periods
_HIGHEST = {'linear': 3, 'saturating': 15, 'two_tone': 31}   # the saturating cases: to about 3 kHz
_HARMONICS = {'linear': 'auto', 'saturating': 'auto', 'two_tone': 'all'}
_TABLE_ORDERS = {'linear': 3, 'saturating': 7, 'two_tone': 8}   # n_harmonics of the harmonic_analysis
_NEWTON = 1e-10                # newton_tolerance of the harmonic balance, nonlinear_tolerance of the transient
# linear: the same P1 system per order as magnetic_fields_ac ('linear' discretization, its mass on a rule exact for
# P1); host float64 factor round-off on a mu_r 1000 contrast and summation order
_AC_TOLERANCE = 1e-7
_ZERO_ORDER_TOLERANCE = 1e-12  # order 3 of the linear harmonic balance / the fundamental (an exact zero block)
# BDF2 at 400 steps per period shifts order k by ~(k w dt)^2 / 6 of itself (order 5: 1e-3, order 7: 2e-3, the higher
# orders are a few % of the fundamental); the harmonic balance truncates at 3 kHz (order 15 of 200 Hz with 64 samples,
# order 31 of 100 Hz with 128); the window integral of the transient's piecewise-linear samples adds (w dt)^2 / 12. Errors of each order's
# complex amplitude relative to the fundamental (two-tone: the largest tone)
_TRANSIENT_TOLERANCE = 3e-3
_LOSS_TOLERANCE = 3e-3         # mean loss: the harmonic balance's eddy_loss against (1/2) Re(V_1 conj(I_1)) (BDF2)
_BALANCE_TOLERANCE = 1e-3      # harmonic balance: |input - eddy| per period / eddy_energy (aliasing of the stored
                               # energy's rate in the sampled mean, the Newton residual)
_EDDY_VALUE, _BALANCE_VALUE, _EDDY_ENERGY_VALUE = 'P_eddy', 'E_balance', 'E_eddy'
_VOLTAGE_RE, _VOLTAGE_IM = 'V_re', 'V_im'
_CURRENT_RE, _CURRENT_IM, _SHEET_VALUE = 'I_re', 'I_im', 'P_sheet'
# circuit / sheet case (linear iron; orders 1 and 3 of _FREQUENCY): a series R L C loop with two SIN sources (peak V,
# phase deg) closing the coil, on a cell periodic in y; a copper sheet on x_hi (A = 0 behind it), coil sum_of_sines
_CIRCUIT_TONES = ((1, 0.05, 30.0), (3, 0.02, -45.0))   # (order, amplitude [V], SIN phase [deg])
_CIRCUIT_RLC = (1.0, 1e-3, 1e-3)                        # R [Ohm], L [H], C [F]
_SHEET_TERMS = ((1, _LINEAR_CURRENT, 0.0), (3, 0.02, 30.0))   # coil sum_of_sines (order, amplitude [A], phase [deg])
_SHEET = (50e-6, 5.8e7)                                 # copper sheet thickness [m], sigma [S/m]
_PROBE_TOLERANCE = 1e-9   # circuit_probe samples against the synthesis of the coil current harmonics (round-off)


def _scalar_value(name, scalar):
    return DerivedValueSpec(name, f'{_PHYSICS}_{scalar}', [], GLOBAL_DERIVED_OPERATION)


def _iron(saturating):
    properties = {'mu_dc': _MU, 'sigma_dc': _SIGMA}
    if saturating:
        properties['saturation_polarization'] = _POLARIZATION
    return MaterialSpec('iron', properties=properties, selection=['iron'])


def _geometry():
    height = _WINDOW[1]
    return [GeometrySpec('iron', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _IRON, 'y1': height}),
            GeometrySpec('winding', 'rectangle', {'x0': _COIL_X[0], 'y0': 0.0, 'x1': _COIL_X[1], 'y1': height})]


def _faces(axisymmetric, mirror_x_hi):
    """Symmetry on the y faces, x_hi a symmetry plane (mirror_x_hi: as magnetic_fields_ac, which has no perfect magnetic
    conductor) or a perfect magnetic conductor (the same natural condition, no image: the totals and the coil's
    terminal values share the y planes' factor 4); planar: insulation on x_lo (axisymmetric: the axis holds A = 0)."""
    features = [FeatureSpec('cut', 'symmetry', ['y_lo', 'y_hi'] + (['x_hi'] if mirror_x_hi else []))]
    if not mirror_x_hi:
        features.append(FeatureSpec('outside', 'perfect_magnetic_conductor', ['x_hi']))
    if not axisymmetric:
        features.append(FeatureSpec('mid_plane', 'magnetic_insulation', ['x_lo']))
    return features


def _drive(case):
    """Transient coil params of the case: a sine of _FREQUENCY, or the two-tone sum_of_sines on _TWO_TONE_BASE."""
    if case == 'two_tone':
        return {'current': 1.0, 'waveform': 'sum_of_sines', 'frequency': _TWO_TONE_BASE,
                'harmonics': _TWO_TONE_TERMS}
    current = _LINEAR_CURRENT if case == 'linear' else _SATURATING_CURRENT
    return {'current': current, 'waveform': 'sine', 'frequency': _FREQUENCY}


def _period(case):
    return 1.0 / (_TWO_TONE_BASE if case == 'two_tone' else _FREQUENCY)


def _transient_model(case, study, axisymmetric=False):
    """magnetic_fields_transient model of the case (coil, faces, iron, harmonic_analysis of the automatic period) under
    `study` ('periodic': the harmonic balance, 'transient': BDF2 for _PERIODS periods)."""
    period = _period(case)
    settings = {'time_step': period / _STEPS_PER_PERIOD, 'time_scheme': 'bdf2', 'thickness': 1.0,
                'nonlinear_tolerance': _NEWTON, 'nonlinear_max_iterations': 50}
    if axisymmetric:
        settings['geometry'] = 'axisymmetric'
    features = [FeatureSpec(_COIL, 'coil', ['winding'], {'drive': 'current', 'turns': _TURNS, 'direction': '+z',
                                                          **_drive(case)}),
                *_faces(axisymmetric, case == 'linear'),
                FeatureSpec('harmonics', 'harmonic_analysis', [],
                            {'period': 0.0, 'n_harmonics': _TABLE_ORDERS[case], 'field': 'B_y'})]
    if study == 'periodic':
        study_spec = StudySpec(type=PERIODIC_STEADY_STATE_STUDY, settings={
            'period': 0.0, 'highest_order': _HIGHEST[case], 'harmonics': _HARMONICS[case], 'n_samples': 4,
            'newton_tolerance': _NEWTON, 'newton_max_iterations': 60})
        derived = [_scalar_value(_EDDY_VALUE, 'eddy_loss'), _scalar_value(_BALANCE_VALUE, 'energy_balance_error'),
                   _scalar_value(_EDDY_ENERGY_VALUE, 'eddy_energy')]
    else:
        study_spec = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _PERIODS[case] * period})
        derived = []
    space = 'axisymmetric' if axisymmetric else 'planar'
    return ModelSpec(
        title=f'Periodic steady state: iron slab, {case} drive ({space}, {study})',
        domain=DomainSpec(size_x=_WINDOW[0], size_y=_WINDOW[1]), geometry=_geometry(),
        materials=[_iron(case != 'linear')],
        physics=[PhysicsSpec(_PHYSICS, TRANSIENT_TYPE_NAME, settings=settings, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study_spec, derived_values=derived)


def _ac_model():
    """magnetic_fields_ac ('linear' P1) of the linear case: coil phase -90 deg (the transient's sine)."""
    features = [FeatureSpec(_COIL, 'coil', ['winding'], {'conductor': 'stranded', 'drive': 'current',
                                                          'current': _LINEAR_CURRENT, 'phase': -90.0,
                                                          'turns': _TURNS}),
                *_faces(False, True)]
    return ModelSpec(
        title='Periodic steady state: iron slab, linear drive (magnetic_fields_ac reference)',
        domain=DomainSpec(size_x=_WINDOW[0], size_y=_WINDOW[1]), geometry=_geometry(), materials=[_iron(False)],
        physics=[PhysicsSpec(_PHYSICS, AC_TYPE_NAME, settings={'frequency': _FREQUENCY, 'discretization': 'linear'},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[_scalar_value(_EDDY_VALUE, 'eddy_loss'), _scalar_value(_VOLTAGE_RE, f'{_COIL}_voltage_re'),
                        _scalar_value(_VOLTAGE_IM, f'{_COIL}_voltage_im')])


def _phasors(results, signal):
    """Complex peak phasors (cosine convention) of orders 0..n of a harmonic_analysis series: the table's sine
    amplitude A and phase phi are A e^(j phi) = j C_k, so C_k = A e^(j (phi - 90 deg)); order 0 the mean."""
    series = results.result(_PHYSICS, 'harmonics')['series']
    amplitudes = [float(value) for value in series[f'{signal}_amplitude']]
    phases = [float(value) for value in series[f'{signal}_phase']]
    return [amplitudes[0]] + [amplitude * cmath.exp(1j * math.radians(phase - 90.0))
                              for amplitude, phase in zip(amplitudes[1:], phases[1:])]


def _derived(results, name):
    return float(results.summary()['derived'][name])


# ---- magnetic_periodic_linear_ac ----
def _check_linear(results_by_name):
    """Coil voltage fundamental of the harmonic balance against magnetic_fields_ac, order 3 against 0, eddy_loss."""
    checks = SubChecks()
    voltages = _phasors(results_by_name['periodic'], f'{_COIL}_voltage')
    ac = results_by_name['ac']
    expected = complex(_derived(ac, _VOLTAGE_RE), _derived(ac, _VOLTAGE_IM))
    checks.add_error('voltage_fundamental', abs(voltages[1] - expected) / abs(expected), _AC_TOLERANCE,
                     measured=abs(voltages[1]), expected=abs(expected))
    checks.add_error('order_3', abs(voltages[3]) / abs(voltages[1]), _ZERO_ORDER_TOLERANCE)
    checks.add_relative('eddy_loss', _derived(results_by_name['periodic'], _EDDY_VALUE), _derived(ac, _EDDY_VALUE),
                        _AC_TOLERANCE)
    return checks.result(voltage=abs(expected))


# ---- magnetic_periodic_saturating / magnetic_periodic_two_tone ----
def _compare_transient(checks, prefix, periodic, transient, orders, reference_orders):
    """Coil voltage orders against the transient's last window (relative to the largest of reference_orders), the
    period-mean loss against (1/2) sum_k Re(V_k conj(I_k)) of the transient table, the harmonic balance's energy
    balance."""
    signal = f'{_COIL}_voltage'
    hb, tr = _phasors(periodic, signal), _phasors(transient, signal)
    scale = max(abs(hb[order]) for order in reference_orders)
    for order in orders:
        checks.add_error(f'{prefix}_voltage_order_{order}', abs(hb[order] - tr[order]) / scale, _TRANSIENT_TOLERANCE,
                         periodic=abs(hb[order]), transient=abs(tr[order]))
    currents = _phasors(transient, f'{_COIL}_current')
    loss = 0.5 * sum((tr[order] * currents[order].conjugate()).real for order in range(1, len(tr)))
    checks.add_relative(f'{prefix}_loss', _derived(periodic, _EDDY_VALUE), loss, _LOSS_TOLERANCE)
    checks.add_error(f'{prefix}_energy_balance',
                     abs(_derived(periodic, _BALANCE_VALUE)) / abs(_derived(periodic, _EDDY_ENERGY_VALUE)),
                     _BALANCE_TOLERANCE)


def _check_saturating(results_by_name):
    checks = SubChecks()
    for space in ('planar', 'axisymmetric'):
        periodic, transient = results_by_name[f'{space}_periodic'], results_by_name[f'{space}_transient']
        _compare_transient(checks, space, periodic, transient, (1, 3, 5, 7), (1,))
        voltages = _phasors(periodic, f'{_COIL}_voltage')
        checks.add(f'{space}_saturates', abs(voltages[3]) > 1e-2 * abs(voltages[1]), abs(voltages[3]) / abs(
            voltages[1]))
    return checks.result()


def _check_two_tone(results_by_name):
    checks = SubChecks()
    periodic, transient = results_by_name['periodic'], results_by_name['transient']
    _compare_transient(checks, 'two_tone', periodic, transient, tuple(range(1, _TABLE_ORDERS['two_tone'] + 1)), (2, 3))
    voltages = _phasors(periodic, f'{_COIL}_voltage')
    checks.add('mixing_products', abs(voltages[1]) > 1e-3 * abs(voltages[2]), abs(voltages[1]) / abs(voltages[2]))
    return checks.result()


# ---- magnetic_periodic_circuit_sheet ----
def _circuit_netlist(order=None):
    """Series loop V1 - V3 - R1 - L1 - C1 - coil: SIN sources for the harmonic balance (order None), else the AC
    phasors of one order (SIN phase - 90 deg, the other source 0) for magnetic_fields_ac."""
    sources = []
    for number, (tone, amplitude, phase) in enumerate(_CIRCUIT_TONES):
        nodes = ('in m', 'm 0')[number]
        if order is None:
            sources.append(f'V{tone} {nodes} SIN(0 {amplitude:g} {tone * _FREQUENCY:g} 0 0 {phase:g})')
        elif tone == order:
            sources.append(f'V{tone} {nodes} AC {amplitude:g} {phase - 90.0:g}')
        else:
            sources.append(f'V{tone} {nodes} 0')
    resistance, inductance, capacitance = _CIRCUIT_RLC
    return '\n'.join(sources + [f'R1 in a {resistance:g}', f'L1 a b {inductance:g}', f'C1 b c {capacitance:g}',
                                 f'X1 c 0 {_COIL}'])


def _cell_faces(case):
    """circuit: periodic y cell (translation y_lo -> y_hi, one cell), x_hi a symmetry plane; sheet: symmetry on the y
    faces, the copper sheet on x_hi; x_lo insulation."""
    features = [FeatureSpec('mid_plane', 'magnetic_insulation', ['x_lo'])]
    if case == 'circuit':
        features += [FeatureSpec('cell', 'periodic_condition', ['y_hi'],
                                 {'source_face': 'y_lo', 'periodicity': 'periodic', 'transform': 'translation',
                                  'cells': 1}),
                     FeatureSpec('outside', 'symmetry', ['x_hi'])]
    else:
        features += [FeatureSpec('cut', 'symmetry', ['y_lo', 'y_hi']),
                     FeatureSpec('sheet', 'thin_layer', ['x_hi'], {'thickness': _SHEET[0], 'conductivity': _SHEET[1],
                                                                   'relative_permeability': 1.0,
                                                                   'backing': 'insulation'})]
    return features


def _cell_model(case, order=None):
    """case 'circuit' / 'sheet': the harmonic balance (order None; magnetic_fields_transient) or magnetic_fields_ac at
    order x _FREQUENCY ('linear' P1) of the linear slab, the coil in the circuit or driven by _SHEET_TERMS."""
    coil = {'turns': _TURNS, **({'direction': '+z'} if order is None else {})}   # the AC coil: +z always
    if case == 'circuit':
        coil['drive'] = 'circuit'
    elif order is None:
        coil.update({'drive': 'current', 'current': 1.0, 'waveform': 'sum_of_sines', 'frequency': _FREQUENCY,
                     'harmonics': '; '.join(f'{tone} {value:g} {phase:g}' for tone, value, phase in _SHEET_TERMS)})
    else:
        _, value, phase = next(term for term in _SHEET_TERMS if term[0] == order)
        coil.update({'drive': 'current', 'current': value, 'phase': phase - 90.0})
    features = [FeatureSpec(_COIL, 'coil', ['winding'], coil), *_cell_faces(case)]
    if case == 'circuit':
        features.append(FeatureSpec('loop', 'external_circuit', [], {'netlist': _circuit_netlist(order)}))
    derived = [_scalar_value(_EDDY_VALUE, 'eddy_loss')]
    if case == 'sheet':
        derived.append(_scalar_value(_SHEET_VALUE, 'sheet_loss'))
    if order is None:
        features.append(FeatureSpec('harmonics', 'harmonic_analysis', [],
                                    {'period': 1.0 / _FREQUENCY, 'n_harmonics': 3, 'field': 'B_y'}))
        if case == 'circuit':
            features.append(FeatureSpec('loop_current', 'circuit_probe', [], {'quantity': 'I(R1)'}))
        settings = {'time_step': 1.0 / (_FREQUENCY * _STEPS_PER_PERIOD), 'time_scheme': 'bdf2', 'thickness': 1.0}
        physics = PhysicsSpec(_PHYSICS, TRANSIENT_TYPE_NAME, settings=settings, features=features)
        study = StudySpec(type=PERIODIC_STEADY_STATE_STUDY, settings={
            'period': 0.0, 'highest_order': 3, 'harmonics': 'auto', 'n_samples': 4, 'newton_tolerance': _NEWTON,
            'newton_max_iterations': 5})
    else:
        features[0].params['conductor'] = 'stranded'
        derived += [_scalar_value(name, f'{_COIL}_{key}')
                    for name, key in ((_VOLTAGE_RE, 'voltage_re'), (_VOLTAGE_IM, 'voltage_im'),
                                      (_CURRENT_RE, 'current_re'), (_CURRENT_IM, 'current_im'))]
        physics = PhysicsSpec(_PHYSICS, AC_TYPE_NAME,
                              settings={'frequency': order * _FREQUENCY, 'discretization': 'linear'},
                              features=features)
        study = StudySpec(type=STATIONARY_STUDY)
    what = 'harmonic balance' if order is None else f'magnetic_fields_ac at order {order}'
    return ModelSpec(
        title=f'Periodic steady state: iron slab, coil in {"a circuit" if case == "circuit" else "front of a sheet"} '
              f'({what})',
        domain=DomainSpec(size_x=_WINDOW[0], size_y=_WINDOW[1]), geometry=_geometry(), materials=[_iron(False)],
        physics=[physics], meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study, derived_values=derived)


def _check_circuit_sheet(results_by_name):
    """Per order 1, 3: the coil current and voltage harmonics of the harmonic balance against magnetic_fields_ac;
    the circuit_probe period against the synthesis of the current harmonics; the period-mean eddy and sheet loss
    against the sum of the AC losses of the orders."""
    checks = SubChecks()
    for case in ('circuit', 'sheet'):
        periodic = results_by_name[f'{case}_periodic']
        signals = {kind: _phasors(periodic, f'{_COIL}_{kind}') for kind in ('current', 'voltage')}
        losses = {_EDDY_VALUE: 0.0, _SHEET_VALUE: 0.0}
        for order in (1, 3):
            ac = results_by_name[f'{case}_ac_{order}']
            for kind, (real, imaginary) in (('current', (_CURRENT_RE, _CURRENT_IM)),
                                            ('voltage', (_VOLTAGE_RE, _VOLTAGE_IM))):
                expected = complex(_derived(ac, real), _derived(ac, imaginary))
                measured = signals[kind][order]
                checks.add_error(f'{case}_{kind}_order_{order}', abs(measured - expected) / abs(expected),
                                 _AC_TOLERANCE, measured=abs(measured), expected=abs(expected))
            losses[_EDDY_VALUE] += _derived(ac, _EDDY_VALUE)
            if case == 'sheet':
                losses[_SHEET_VALUE] += _derived(ac, _SHEET_VALUE)
        checks.add_relative(f'{case}_eddy_loss', _derived(periodic, _EDDY_VALUE), losses[_EDDY_VALUE],
                            _AC_TOLERANCE)
        if case == 'sheet':
            checks.add_relative('sheet_loss', _derived(periodic, _SHEET_VALUE), losses[_SHEET_VALUE],
                                _AC_TOLERANCE)
    probe = results_by_name['circuit_periodic'].result(_PHYSICS, 'loop_current')
    currents = _phasors(results_by_name['circuit_periodic'], f'{_COIL}_current')
    omega = 2.0 * math.pi * _FREQUENCY
    scale = max(abs(value) for value in currents[1:])
    worst = max((abs(float(value) - sum((currents[order] * cmath.exp(1j * order * omega * float(time))).real
                                        for order in (1, 3)))
                 for time, value in zip(probe['t'], probe['values'])), default=math.inf)
    checks.add_error('circuit_probe_period', worst / scale, _PROBE_TOLERANCE, samples=len(probe['t']))
    return checks.result()


# ---- magnetic_periodic_switched_circuit ----
# Chopper: a dc source and two complementary switches (one on, one off: Thevenin R0 = RON || ROFF at every instant, the
# source V0 ROFF / (RON + ROFF) or V0 RON / (RON + ROFF)) feed R + the coil in air (nothing conducts: a constant L,
# read off the fundamental of the coil voltage), so I_k = V_k / (R + R0 + j k w L) with V_k of the square wave.
# 'timed': PULSE gates; 'controlled': the thresholds of a sine at the same source
_CHOPPER_ELEMENT = 0.2e-3                         # m (20 triangles)
_CHOPPER_CASES = ('timed', 'controlled')
_CHOPPER = (10.0, 2.0, 0.1, 1e3)                  # V0 [V], R, RON, ROFF [Ohm] (w L ~ 4 Ohm at _FREQUENCY)
_CHOPPER_PULSE = (0.1, 0.3)                       # turn-on instant, on time / period
_CHOPPER_CONTROL = (-40.0, 0.3)                   # phase [deg] of the unit sine, threshold [V]
_CHOPPER_ORDERS = 5                               # orders compared
_CHOPPER_SERIES = 4000                            # orders of the closed-form rms (|I_k|^2 ~ k^-4: rest ~ k^-3)
# timed: nodes on the edges, e = 0 (the coil is exactly R_inf + j k w L_inf), exponentials of h (R + R0) / L = 0.013 per
# interval (256 of them): error of the order-3 collocation (h R / L)^3 / 72 ~ 3e-8, of the quadratic Fourier integral
# alike; controlled: flip times to EVENT_FRACTION (1e-3) of an interval = 2.5e-5 rad, ~ 3e-5 of the fundamental
_CHOPPER_TOLERANCE = {'timed': 1e-6, 'controlled': 1e-4}
_CHOPPER_POWER_TOLERANCE = 1e-4                   # power balance / source power (Radau quadrature of the products)
_INDUCTANCE_TOLERANCE = 0.05                      # mu0 N^2 / height (x_1 + w / 3) x 4, one element per coil width
# Diode: a sine source, a diode and R feed the coil in front of the linear slab (|Z_coil| ~ 2 kOhm: the current stops
# before the period ends); the time-dependent study (BDF2, fixed steps) on the same mesh, 3 periods (coil current from 0
# each period, the slab's slowest mode e^-5 per period)
_RECTIFIER = (100.0, 1e3)                         # V [V], R [Ohm]
_RECTIFIER_ELEMENT = 0.1e-3                       # m
_RECTIFIER_PERIODS = 3.05
# orders 0 to 3 of the current / the fundamental: BDF2 (3 w dt)^2 / 6 = 4e-4, the turn-off inside a step, the orders
# above 15 (the slab as R_inf + L_inf)
_RECTIFIER_TOLERANCE = 3e-3
_FIELD_POWER_TOLERANCE = 1e-6                     # coil power against eddy_loss (each kept order's identity)
_RECTIFIER_BALANCE = 3e-3                         # the coil's power above order 15 (in R_inf) / source power


def _switched_netlist(case):
    if case == 'diode':
        voltage, resistance = _RECTIFIER
        return '\n'.join(('.model rectifier D(IS=1e-14)', f'V1 a 0 SIN(0 {voltage:g} {_FREQUENCY:g})',
                          'D1 a b rectifier', f'R1 b c {resistance:g}', f'X1 c 0 {_COIL}'))
    voltage, resistance, on, off = _CHOPPER
    lines = [f'V1 a 0 DC {voltage:g}', f'R1 b c {resistance:g}', f'X1 c 0 {_COIL}']
    if case == 'timed':
        period = 1.0 / _FREQUENCY
        start, width = (share * period for share in _CHOPPER_PULSE)
        lines += [f'.model bridge SW(RON={on:g} ROFF={off:g})'] + [
            f'S{number} {nodes} bridge PULSE({levels} {start:g} 0 0 {width:g} {period:g})'
            for number, nodes, levels in ((1, 'a b', '0 1'), (2, 'b 0', '1 0'))]
    else:
        phase, threshold = _CHOPPER_CONTROL
        lines += [f'.model upper SW(RON={on:g} ROFF={off:g} VT={threshold:g})',
                  f'.model lower SW(RON={on:g} ROFF={off:g} VT={-threshold:g})',
                  f'V2 g 0 SIN(0 1 {_FREQUENCY:g} 0 0 {phase:g})', 'S1 a b g 0 upper', 'S2 b 0 0 g lower']
    return '\n'.join(lines)


def _switched_model(case, study='periodic', netlist=None, **settings):
    """The coil in the external circuit of `case` ('timed' / 'controlled': air; 'diode': in front of the linear slab)
    under the harmonic balance or ('transient') BDF2; netlist / settings replace the circuit and study settings."""
    period = 1.0 / _FREQUENCY
    diode = case == 'diode'
    features = [FeatureSpec(_COIL, 'coil', ['winding'], {'drive': 'circuit', 'turns': _TURNS, 'direction': '+z'}),
                *_faces(False, False),
                FeatureSpec('loop', 'external_circuit', [], {'netlist': netlist or _switched_netlist(case)}),
                FeatureSpec('harmonics', 'harmonic_analysis', [],
                            {'period': period, 'n_harmonics': _CHOPPER_ORDERS, 'field': 'B_y'})]
    if study == 'periodic':
        study_spec = StudySpec(type=PERIODIC_STEADY_STATE_STUDY, settings={
            'period': 0.0, 'highest_order': 15, 'harmonics': 'auto', 'n_samples': 1, 'newton_tolerance': _NEWTON,
            'newton_max_iterations': 30, **settings})
    else:
        study_spec = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _RECTIFIER_PERIODS * period})
    return ModelSpec(
        title=f'Periodic steady state: coil behind {"a diode" if diode else f"{case} switches"} ({study})',
        domain=DomainSpec(size_x=_WINDOW[0], size_y=_WINDOW[1]), geometry=_geometry(),
        materials=[_iron(False)] if diode else [],
        physics=[PhysicsSpec(_PHYSICS, TRANSIENT_TYPE_NAME, features=features, settings={
            'time_step': period / _STEPS_PER_PERIOD, 'time_scheme': 'bdf2', 'thickness': 1.0})],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform',
                         dx=_RECTIFIER_ELEMENT if diode else _CHOPPER_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study_spec,
        derived_values=[_scalar_value(_EDDY_VALUE, 'eddy_loss')] if diode and study == 'periodic' else [])


def _switched_specs():
    return {**{case: _switched_model(case) for case in _CHOPPER_CASES}, 'diode': _switched_model('diode'),
            'diode_transient': _switched_model('diode', 'transient')}


def _check_switched(results_by_name):
    """Chopper current harmonics, resistor loss and power balance against the closed form at the coil's own L; the
    rectifier's harmonics against BDF2, its powers against each other; what validation refuses."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    checks = SubChecks()
    omega = 2.0 * math.pi * _FREQUENCY
    voltage, resistance, on, off = _CHOPPER
    total = resistance + on * off / (on + off)
    high, low = voltage * off / (on + off), voltage * on / (on + off)
    phase, threshold = math.radians(_CHOPPER_CONTROL[0]), math.asin(_CHOPPER_CONTROL[1])
    edges = {'timed': (2.0 * math.pi * _CHOPPER_PULSE[0], 2.0 * math.pi * sum(_CHOPPER_PULSE)),
             'controlled': (threshold - phase, math.pi - threshold - phase)}   # on between these angles
    analytic = 4.0 * MU0 * _TURNS ** 2 / _WINDOW[1] * (_COIL_X[0] + (_COIL_X[1] - _COIL_X[0]) / 3.0)
    for case in _CHOPPER_CASES:
        results, (start, stop) = results_by_name[case], edges[case]
        currents = _phasors(results, f'{_COIL}_current')
        inductance = (_phasors(results, f'{_COIL}_voltage')[1] / (1j * omega * currents[1])).real
        checks.add_relative(f'{case}_inductance', inductance, analytic, _INDUCTANCE_TOLERANCE)

        def current(order, _start=start, _stop=stop, _inductance=inductance):
            edge = (cmath.exp(-1j * order * _start) - cmath.exp(-1j * order * _stop)) / (1j * order * math.pi)
            return (high - low) * edge / (total + 1j * order * omega * _inductance)

        mean = (low + (high - low) * (stop - start) / (2.0 * math.pi)) / total
        for order in range(_CHOPPER_ORDERS + 1):
            expected = current(order) if order else mean
            checks.add_error(f'{case}_current_order_{order}', abs(currents[order] - expected) / abs(current(1)),
                             _CHOPPER_TOLERANCE[case], measured=abs(currents[order]), expected=abs(expected))
        square = mean ** 2 + 0.5 * sum(abs(current(order)) ** 2 for order in range(1, _CHOPPER_SERIES + 1))
        table = results.result(_PHYSICS, 'loop')
        checks.add_relative(f'{case}_resistor_loss', table['resistor_loss'], resistance * square,
                            _CHOPPER_POWER_TOLERANCE)
        checks.add_error(f'{case}_power_balance', abs(table['power_balance_error']) / table['source_power'],
                         _CHOPPER_POWER_TOLERANCE, source=table['source_power'], devices=table['device_loss'])
    measured, expected = (_phasors(results_by_name[name], f'{_COIL}_current') for name in ('diode', 'diode_transient'))
    for order in range(4):
        checks.add_error(f'diode_current_order_{order}', abs(measured[order] - expected[order]) / abs(expected[1]),
                         _RECTIFIER_TOLERANCE, measured=abs(measured[order]), expected=abs(expected[order]))
    table = results_by_name['diode'].result(_PHYSICS, 'loop')
    checks.add_relative('diode_coil_power', table['field_power'], _derived(results_by_name['diode'], _EDDY_VALUE),
                        _FIELD_POWER_TOLERANCE)
    checks.add_error('diode_power_balance', abs(table['power_balance_error']) / table['source_power'],
                     _RECTIFIER_BALANCE, source=table['source_power'], devices=table['device_loss'])
    registry = get_registry()
    pwl = _switched_netlist('diode').replace(f'SIN(0 {_RECTIFIER[0]:g} {_FREQUENCY:g})', 'PWL(0 0 1m 1)')
    for name, spec, text in (
            ('odd_orders', _switched_model('diode', harmonics='odd'), "harmonics 'odd'"),
            ('stray_gate', _switched_model('timed', period=1.5 / _FREQUENCY), 'no whole multiples'),
            ('source_without_period', _switched_model('diode', netlist=pwl), 'PWL waveform has no period')):
        errors = [issue.message for issue in validate(spec, registry) if issue.level == 'error']
        checks.add(f'{name}_refused', any(text in message for message in errors), errors=errors)
    return checks.result()


# ---- magnetic_periodic_homogenized_ac ----
# The slab of _LAYOUT_TEXT as a laminated_core stack (normal x: B_y along the sheets) and the coil strip a litz winding
# of copper strands, orders 1 and 3 of _HOMOGENIZED_FREQUENCY (the sheets well inside their skin regime, the strands
# not: both laws exact per harmonic, so the same system per order as magnetic_fields_ac)
_HOMOGENIZED_FREQUENCY = 1e4                      # Hz
_STACK = (0.35e-3, 0.95)                          # sheet thickness [m], stacking factor
_LITZ = (2, 40e-6, 5.8e7)                         # strands per turn, strand diameter [m], copper sigma [S/m]:
                                                  # fill 10 x 2 x pi (20 um)^2 / (0.2 mm)^2 = 0.63
_HOMOGENIZED_VALUES = (('P_stack', 'stack_loss'), ('P_proximity', f'{_COIL}_proximity_loss'),
                       ('P_ohmic', f'{_COIL}_ohmic_loss'), (_BALANCE_VALUE, 'energy_balance_error'),
                       ('E_homogenized', 'homogenized_loss_energy'))
_AC_HOMOGENIZED_VALUES = (('P_magnetic', 'magnetic_loss'), ('P_coil', f'{_COIL}_power'),
                          (_VOLTAGE_RE, f'{_COIL}_voltage_re'), (_VOLTAGE_IM, f'{_COIL}_voltage_im'))


def _homogenized_model(order=None):
    """The harmonic balance (order None; magnetic_fields_transient, coil sum_of_sines _SHEET_TERMS of
    _HOMOGENIZED_FREQUENCY) or magnetic_fields_ac at that order ('linear' P1) of the laminated slab and litz coil."""
    strands, diameter, copper = _LITZ
    coil = {'turns': _TURNS, 'winding': 'litz', 'strands': strands, 'strand_diameter': diameter}
    stack = {'normal': 'x', 'thickness': _STACK[0], 'stacking_factor': _STACK[1]}
    if order is None:
        coil.update({'drive': 'current', 'direction': '+z', 'current': 1.0, 'waveform': 'sum_of_sines',
                     'frequency': _HOMOGENIZED_FREQUENCY,
                     'harmonics': '; '.join(f'{tone} {value:g} {phase:g}' for tone, value, phase in _SHEET_TERMS)})
    else:
        _, value, phase = next(term for term in _SHEET_TERMS if term[0] == order)
        coil.update({'conductor': 'stranded', 'drive': 'current', 'current': value, 'phase': phase - 90.0})
    features = [FeatureSpec(_COIL, 'coil', ['winding'], coil), FeatureSpec('stack', 'laminated_core', ['iron'], stack),
                *_faces(False, True)]
    if order is None:
        features.append(FeatureSpec('harmonics', 'harmonic_analysis', [],
                                    {'period': 1.0 / _HOMOGENIZED_FREQUENCY, 'n_harmonics': 3, 'field': 'B_y'}))
        settings = {'time_step': 1.0 / (_HOMOGENIZED_FREQUENCY * _STEPS_PER_PERIOD), 'time_scheme': 'bdf2',
                    'thickness': 1.0}
        physics = PhysicsSpec(_PHYSICS, TRANSIENT_TYPE_NAME, settings=settings, features=features)
        study = StudySpec(type=PERIODIC_STEADY_STATE_STUDY, settings={
            'period': 0.0, 'highest_order': 3, 'harmonics': 'auto', 'n_samples': 4, 'newton_tolerance': _NEWTON,
            'newton_max_iterations': 5})
        derived = [_scalar_value(name, scalar) for name, scalar in _HOMOGENIZED_VALUES]
    else:
        physics = PhysicsSpec(_PHYSICS, AC_TYPE_NAME, features=features,
                              settings={'frequency': order * _HOMOGENIZED_FREQUENCY, 'discretization': 'linear'})
        study = StudySpec(type=STATIONARY_STUDY)
        derived = [_scalar_value(name, scalar) for name, scalar in _AC_HOMOGENIZED_VALUES]
    what = 'harmonic balance' if order is None else f'magnetic_fields_ac at order {order}'
    return ModelSpec(
        title=f'Periodic steady state: laminated slab and litz coil ({what})',
        domain=DomainSpec(size_x=_WINDOW[0], size_y=_WINDOW[1]), geometry=_geometry(),
        materials=[_iron(False), MaterialSpec('copper', properties={'sigma_dc': copper}, selection=['winding'])],
        physics=[physics], meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study, derived_values=derived)


def _check_homogenized(results_by_name):
    """Per order 1, 3: the coil voltage harmonic against magnetic_fields_ac (litz skin impedance included); the
    period-mean stack + proximity loss against the sum of the AC magnetic_loss, the ohmic loss against the sum of
    twice the AC coil power (the coil and its x_hi image: the window totals count both) minus magnetic_loss (no eddy
    current anywhere); the energy balance against the homogenized loss."""
    checks = SubChecks()
    periodic = results_by_name['periodic']
    voltages = _phasors(periodic, f'{_COIL}_voltage')
    magnetic = ohmic = 0.0
    for order in (1, 3):
        ac = results_by_name[f'ac_{order}']
        expected = complex(_derived(ac, _VOLTAGE_RE), _derived(ac, _VOLTAGE_IM))
        checks.add_error(f'voltage_order_{order}', abs(voltages[order] - expected) / abs(expected), _AC_TOLERANCE,
                         measured=abs(voltages[order]), expected=abs(expected))
        magnetic += _derived(ac, 'P_magnetic')
        # the window totals count the coil's x_hi image (a separate coil of the same current), its power does not
        ohmic += 2.0 * _derived(ac, 'P_coil') - _derived(ac, 'P_magnetic')
    stack, proximity = _derived(periodic, 'P_stack'), _derived(periodic, 'P_proximity')
    checks.add_relative('stack_and_proximity_loss', stack + proximity, magnetic, _AC_TOLERANCE)
    checks.add_relative('ohmic_loss', _derived(periodic, 'P_ohmic'), ohmic, _AC_TOLERANCE)
    checks.add_error('energy_balance', abs(_derived(periodic, _BALANCE_VALUE)) / _derived(periodic, 'E_homogenized'),
                     _BALANCE_TOLERANCE)
    return checks.result(stack_loss=stack, proximity_loss=proximity, ohmic_loss=ohmic)


# ---- magnetic_periodic_magnet_recoil ----
# A magnet (along y) beside air under a held mean flux density B0(t) = _MR_MEAN + B_a sin(w t + _MR_PHASE) (external
# field B_y, symmetry on the y faces: A = -B0 x on x_lo / x_hi): B is uniform per layer (P1 exact) and H_y the same in
# both, so share B_m(H) + (1 - share) mu0 H = B0(t), a load line at every instant
_MR_WINDOW, _MR_ELEMENT = (4e-3, 1e-3), 0.5e-3     # m
_MR_SHARE = 0.5                                    # magnet share of the width
_MR_MEAN = 0.65                                    # T: H_y ~ +4e4 A/m of a virgin magnet
_MR_AMPLITUDES = {'knee': 0.75, 'mild': 0.05}      # T: H_low past the knee (H_k ~ 5e5 A/m), ~10 knee widths above it
_MR_PHASE = 10.0                                   # deg: the lowest instant falls between the 16 time samples
_MR_FREQUENCY = 50.0                               # Hz (nothing conducts: any)
_MR_TOLERANCE = 1e-8            # P1 exact, Newton to _NEWTON, float32 parameters in the reference
_MR_LOST = 0.1                  # 'knee' must cost more than this share of B_r ...
_MR_KEPT = 1e-6                 # ... 'mild' less than this one (the tail of the knee term: 1 - tanh(~10))


def _recoil_model(amplitude):
    width, height = _MR_WINDOW
    features = [FeatureSpec('cut', 'symmetry', ['y_lo', 'y_hi']),
                FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': 0.0, 'B_y': amplitude, 'waveform': 'sine', 'frequency': _MR_FREQUENCY,
                             'phase': _MR_PHASE, 'offset': _MR_MEAN / amplitude}),
                *(FeatureSpec(f'magnet_{component[0]}', 'probe', ['centre'], {'component': component})
                  for component in ('B_y', 'H_y')),
                FeatureSpec('harmonics', 'harmonic_analysis', [], {'period': 0.0, 'n_harmonics': 2, 'field': 'B_y'})]
    return ModelSpec(
        title=f'Periodic steady state: magnet on its recoil line ({amplitude:g} T alternating)',
        domain=DomainSpec(size_x=width, size_y=height),
        geometry=[GeometrySpec('magnet', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _MR_SHARE * width, 'y1': height}),
                  GeometrySpec('centre', 'point', {'x': 0.27 * width, 'y': 0.52 * height})],
        materials=[MaterialSpec('ndfeb', properties=_properties('y'), selection=['magnet'])],
        physics=[PhysicsSpec(_PHYSICS, TRANSIENT_TYPE_NAME, features=features,
                             settings={'time_step': 1.0 / (_MR_FREQUENCY * _STEPS_PER_PERIOD)})],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_MR_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=PERIODIC_STEADY_STATE_STUDY, settings={
            'period': 0.0, 'highest_order': 2, 'harmonics': 'auto', 'n_samples': 1, 'newton_tolerance': _NEWTON,
            'newton_max_iterations': 40}))


def _check_recoil(results_by_name):
    """Mean, fundamental and order 2 of B_y and H_y in the magnet against the load line on the recoil line through the
    lowest instant's point of the virgin curve."""
    checks = SubChecks()
    reference = _Reference()
    permeability = MU0 * (1.0 + reference.chi)
    line = _MR_SHARE * permeability + (1.0 - _MR_SHARE) * MU0   # dB0 / dH on a recoil line
    caps = {}
    for case, amplitude in _MR_AMPLITUDES.items():
        lowest = _bisected(lambda field, _low=_MR_MEAN - amplitude: _MR_SHARE * reference.flux(field)
                           + (1.0 - _MR_SHARE) * MU0 * field - _low, -3.0 * _MAGNET['coercivity'],
                           3.0 * _MAGNET['coercivity'])
        caps[case] = cap = reference.knee_term(lowest)
        intercept = reference.amplitude * cap
        mean, alternating = (_MR_MEAN - _MR_SHARE * intercept) / line, amplitude / line
        for component, scale, expected in (
                ('B', reference.remanence, (permeability * mean + intercept, permeability * alternating, 0.0)),
                ('H', reference.coercivity, (mean, alternating, 0.0))):
            measured = [abs(value) for value in _phasors(results_by_name[case], f'magnet_{component}')]
            for order, value in enumerate(expected):   # the table's order 0 is |mean|
                checks.add_error(f'{case}_{component}_order_{order}', abs(measured[order] - abs(value)) / scale,
                                 _MR_TOLERANCE, measured=measured[order], expected=abs(value))
    lost = {case: 1.0 - reference.amplitude * cap / reference.remanence for case, cap in caps.items()}
    checks.add_bound('knee_loses_remanence', lost['knee'], _MR_LOST, at_least=True)
    checks.add_bound('mild_keeps_remanence', lost['mild'], _MR_KEPT)
    return checks.result(caps=caps)


# ---- magnetic_periodic_hysteresis_loop ----
# The layout of the magnet case with a Jiles-Atherton layer: share B_m(H) + (1 - share) mu0 H = B0(t) at every instant,
# H_y common, so the steady loop follows from the scalar law driven by B0. 'biased': an offset minor loop (accommodated:
# not the loop of the first cycles; even orders)
_HL_LAW = {'ja_ms': 1.6e6, 'ja_a': 1100.0, 'ja_k': 400.0, 'ja_c': 0.2, 'ja_alpha': 1.6e-3}
_HL_DRIVES = {'symmetric': (0.0, 0.6), 'biased': (0.3, 0.2)}    # (offset, amplitude) of B0 [T]: B_m about twice that
_HL_HIGHEST = 15              # kept orders (64 time samples)
_HL_ORDERS = 5                # orders compared
_HL_REFERENCE = 2000          # midpoint increments per period of the reference (a multiple of 4: turning points) ...
_HL_CYCLES = 12               # ... and periods marched from the demagnetised state
_HL_CLOSURE = 1e-4            # its last cycle's change of H / amplitude of H
_HL_TOLERANCE = 5e-3          # 64 samples: aliasing of H (kinks at the turning points), polygon area (2 pi / 64)^2 / 6
_HL_BALANCE = 1e-6            # |energy_balance_error| / hysteresis_energy (the Newton residual)
_HYSTERESIS_VALUE = 'E_hysteresis'


def _hysteresis_model(case, initial=0.0, **settings):
    width, height = _MR_WINDOW
    offset, amplitude = _HL_DRIVES[case]
    features = [FeatureSpec('cut', 'symmetry', ['y_lo', 'y_hi']),
                FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': 0.0, 'B_y': amplitude, 'waveform': 'sine', 'frequency': _MR_FREQUENCY,
                             'phase': 0.0, 'offset': offset / amplitude}),
                *(FeatureSpec(f'iron_{component[0]}', 'probe', ['centre'], {'component': component})
                  for component in ('B_y', 'H_y')),
                FeatureSpec('loop', 'bh_loop', ['centre'], {'axis': 'y'}),
                FeatureSpec('harmonics', 'harmonic_analysis', [],
                            {'period': 0.0, 'n_harmonics': _HL_ORDERS, 'field': 'B_y'})]
    properties = {'mu_dc': 1.0, **_HL_LAW}
    if initial:
        properties['ja_initial_m_y'] = initial
    return ModelSpec(
        title=f'Periodic steady state: Jiles-Atherton layer ({case} loop)',
        domain=DomainSpec(size_x=width, size_y=height),
        geometry=[GeometrySpec('iron', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _MR_SHARE * width, 'y1': height}),
                  GeometrySpec('centre', 'point', {'x': 0.27 * width, 'y': 0.52 * height})],
        materials=[MaterialSpec('iron', properties=properties, selection=['iron'])],
        physics=[PhysicsSpec(_PHYSICS, TRANSIENT_TYPE_NAME, features=features,
                             settings={'time_step': 1.0 / (_MR_FREQUENCY * _STEPS_PER_PERIOD), 'thickness': 1.0,
                                       **settings})],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_MR_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=PERIODIC_STEADY_STATE_STUDY, settings={
            'period': 0.0, 'highest_order': _HL_HIGHEST, 'harmonics': 'auto', 'n_samples': 2,
            'newton_tolerance': _NEWTON, 'newton_max_iterations': 60}),
        derived_values=[_scalar_value(_HYSTERESIS_VALUE, 'hysteresis_energy'),
                        _scalar_value(_BALANCE_VALUE, 'energy_balance_error')])


def _hysteresis_reference(offset, amplitude) -> tuple:
    """(H [A/m], B_m [T] at the _HL_REFERENCE instants of the last period, its loop area [J/m^3], the change of H over
    that period): the scalar law dM / dH = X / (1 - alpha X), X = (1 - c) dMirr / dHe + c dMan / dHe, driven by B0
    through the load line, by explicit midpoint increments of B0 (no code of the solver)."""
    ms, a, k, c, alpha = _HL_LAW.values()

    def slopes(field, magnetisation, irreversible, sign):
        """d(H, M, Mirr) / dB0."""
        x = (field + alpha * magnetisation) / a
        if abs(x) < 1e-3:
            value, slope = x / 3.0, 1.0 / 3.0
        else:
            value, slope = 1.0 / math.tanh(x) - 1.0 / x, 1.0 / x ** 2 - 1.0 / math.sinh(x) ** 2
        pinned = max((ms * value - irreversible) * sign, 0.0) / k
        mixed = (1.0 - c) * pinned + c * ms * slope / a
        gain = 1.0 / (1.0 - alpha * mixed)                              # dHe / dH
        by_drive = 1.0 / (MU0 * (1.0 + _MR_SHARE * mixed * gain))       # dH / dB0
        return by_drive, mixed * gain * by_drive, pinned * gain * by_drive

    def advanced(state, rates, step):
        return tuple(value + step * rate for value, rate in zip(state, rates))

    drives = [offset + amplitude * math.sin(2.0 * math.pi * n / _HL_REFERENCE) for n in range(_HL_REFERENCE + 1)]
    path = [((offset * n / _HL_REFERENCE), offset * (n + 1) / _HL_REFERENCE) for n in range(_HL_REFERENCE)] \
        if offset else []                                               # to the mean, then the periods
    state = (0.0, 0.0, 0.0)
    for cycle in range(-1, _HL_CYCLES):
        fields, fluxes, area = [], [], 0.0
        begin = state[0]
        for low, high in path if cycle < 0 else zip(drives, drives[1:]):
            step, sign = high - low, 1.0 if high >= low else -1.0
            fields.append(state[0])
            fluxes.append(MU0 * (state[0] + state[1]))
            middle = advanced(state, slopes(*state, sign), 0.5 * step)
            following = advanced(state, slopes(*middle, sign), step)
            area += middle[0] * MU0 * (following[0] + following[1] - state[0] - state[1])
            state = following
    return fields, fluxes, area, abs(state[0] - begin)


def _check_hysteresis(results_by_name):
    """H_y and B_y harmonics in the layer, hysteresis_energy and the bh_loop area against the scalar loop, the energy
    balance; what validation refuses."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    checks = SubChecks()
    volume = 4.0 * _MR_SHARE * _MR_WINDOW[0] * _MR_WINDOW[1]   # m^3: 1 m deep, the images of both y planes
    for case, (offset, amplitude) in _HL_DRIVES.items():
        results = results_by_name[case]
        fields, fluxes, area, change = _hysteresis_reference(offset, amplitude)
        checks.add_error(f'{case}_reference_closes', change / (0.5 * (max(fields) - min(fields))), _HL_CLOSURE)
        for name, series in (('H', fields), ('B', fluxes)):
            measured = _phasors(results, f'iron_{name}')
            expected = [(2.0 if order else 1.0) / len(series)
                        * sum(value * cmath.exp(-2j * math.pi * order * n / len(series))
                              for n, value in enumerate(series)) for order in range(_HL_ORDERS + 1)]
            for order in range(_HL_ORDERS + 1):
                error = (abs(measured[order] - expected[order]) if order
                         else abs(abs(measured[0]) - abs(expected[0])))   # the table's order 0 is |mean|
                checks.add_error(f'{case}_{name}_order_{order}', error / abs(expected[1]), _HL_TOLERANCE,
                                 measured=abs(measured[order]), expected=abs(expected[order]))
        energy = _derived(results, _HYSTERESIS_VALUE)
        checks.add_relative(f'{case}_hysteresis_energy', energy, volume * area, _HL_TOLERANCE)
        checks.add_relative(f'{case}_loop_area', float(results.result(_PHYSICS, 'loop')['loop_energy_density']), area,
                            _HL_TOLERANCE)
        checks.add_error(f'{case}_energy_balance', abs(_derived(results, _BALANCE_VALUE)) / abs(energy), _HL_BALANCE)
    registry = get_registry()
    for name, spec, text in (
            ('vector_model', _hysteresis_model('biased', hysteresis_model='vector'), "hysteresis_model 'vector'"),
            ('initial_magnetisation', _hysteresis_model('biased', initial=1e5), 'forgotten its start state')):
        errors = [issue.message for issue in validate(spec, registry) if issue.level == 'error']
        checks.add(f'{name}_refused', any(text in message for message in errors), errors=errors)
    return checks.result()


# ---- magnetic_periodic_open_field (a field applied at infinity beside both open boundaries) ----
_OF_WINDOW, _OF_ELEMENT = 8e-3, 1e-3       # m, a square window (any mesh: both types solve the same system on it)
_OF_LAYER = 2e-3                           # m, thickness of the infinite-element frame at the window's edges
_OF_IRON = (4e-3, 3e-3, 5e-3, 5e-3)        # m: x0, y0, x1, y1, off the centre (net current through the exterior)
_OF_MU, _OF_SIGMA, _OF_FREQUENCY = 50.0, 1e6, 2e3   # 1, S/m, Hz (skin depth 1.6 mm)
_OF_FIELD = (2e-3, -3e-3)                  # T
_OF_RETURN = 0.05                          # m, return_distance of the BEM exterior
_OF_OFFSET = 0.5                           # 1, dc part of the lossless run (its dc order needs the layer's held edge)
_OF_ENERGY, _OF_CURRENT = 'W', 'I_exterior'
# |input - eddy| / eddy_energy: exact in the harmonics of a linear model; the Newton residual (_NEWTON) and round-off
_OF_BALANCE = 1e-7
_AC_TWINS = {'exterior': 'exterior_ac', 'layer': 'layer_ac', 'ring': 'ring_ac'}
_OF_RING_TOLERANCE = 1e-3                  # axisymmetric: the AC type's rule is degree 3, this one's 4 (1 / r terms)


def _open_field_model(run):
    """An iron block in open space in an oblique field at infinity: 'exterior' (bem_exterior), 'ring' (the same block as
    an axisymmetric ring in the axial component), 'layer' (infinite_elements) and 'still' (the layer, no conductor, a dc
    offset) under the harmonic balance, sin(w t + 90 deg); '<run>_ac' magnetic_fields_ac (phase 0),
    'still_dc' magnetostatics; linear elements on one mesh each."""
    boundary, _, reference = run.partition('_')
    size = _OF_WINDOW
    properties = {'mu_dc': _OF_MU} if boundary == 'still' else {'mu_dc': _OF_MU, 'sigma_dc': _OF_SIGMA}
    geometry = [GeometrySpec('iron', 'rectangle', dict(zip(('x0', 'y0', 'x1', 'y1'), _OF_IRON)))]
    if boundary == 'exterior':
        features = [FeatureSpec('open', 'bem_exterior', [], {'return_distance': _OF_RETURN})]
    elif boundary == 'ring':
        features = [FeatureSpec('open', 'bem_exterior', [])]
    else:
        low, high = _OF_LAYER, size - _OF_LAYER
        geometry += [GeometrySpec('frame', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': size, 'y1': size}),
                     GeometrySpec('hole', 'rectangle', {'x0': low, 'y0': low, 'x1': high, 'y1': high}),
                     GeometrySpec('layer', 'difference', {'base': 'frame', 'subtract': ['hole']})]
        features = [FeatureSpec('open', 'infinite_elements', ['layer'],
                                {'geometry_type': 'cartesian', 'center_x': 0.5 * size, 'center_y': 0.5 * size})]
    field = {'B_x': 0.0 if boundary == 'ring' else _OF_FIELD[0], 'B_y': _OF_FIELD[1]}
    derived = [_scalar_value(_OF_ENERGY, 'energy' if reference else 'magnetic_energy')]
    study = StudySpec(type=STATIONARY_STUDY)
    if reference:
        type_name = AC_TYPE_NAME if reference == 'ac' else MAGNETOSTATICS_TYPE_NAME
        settings = {'discretization': 'linear'}
        if reference == 'ac':
            settings['frequency'] = _OF_FREQUENCY
            derived.append(_scalar_value(_EDDY_VALUE, 'eddy_loss'))
            if boundary == 'exterior':
                derived += [_scalar_value(f'{_OF_CURRENT}_{part}', f'exterior_current_{part}') for part in ('re', 'im')]
    else:
        type_name = TRANSIENT_TYPE_NAME
        period = 1.0 / _OF_FREQUENCY
        settings = {'time_step': period / _STEPS_PER_PERIOD, 'thickness': 1.0}
        field.update(waveform='sine', frequency=_OF_FREQUENCY, phase=90.0,
                     offset=_OF_OFFSET if boundary == 'still' else 0.0)
        study = StudySpec(type=PERIODIC_STEADY_STATE_STUDY, settings={
            'period': 0.0, 'highest_order': 1, 'n_samples': 1, 'newton_tolerance': _NEWTON})
        derived += [_scalar_value(_EDDY_VALUE, 'eddy_loss'), _scalar_value(_BALANCE_VALUE, 'energy_balance_error'),
                    _scalar_value(_EDDY_ENERGY_VALUE, 'eddy_energy')]
        if boundary == 'exterior':
            derived.append(_scalar_value(_OF_CURRENT, 'exterior_current'))
    if boundary == 'ring':
        settings['geometry'] = 'axisymmetric'
    features.append(FeatureSpec('field', 'external_field', ['all'], field))
    return ModelSpec(
        title=f'Periodic steady state: field applied at infinity ({run})', domain=DomainSpec(size_x=size, size_y=size),
        geometry=geometry, materials=[MaterialSpec('iron', properties=properties, selection=['iron'])],
        physics=[PhysicsSpec(_PHYSICS, type_name, settings=settings, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_OF_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study, derived_values=derived)


def _check_open_field(results_by_name):
    """eddy_loss and mean energy of every boundary (the scattered field's outside) and the exterior's net current (at
    t = T the field's phase 0) against magnetic_fields_ac; the energy balance (the work of the applied field); the
    lossless run's mean energy against (offset^2 + 1/2) of magnetostatics'."""
    checks = SubChecks()
    for run, twin in _AC_TWINS.items():
        results, ac = results_by_name[run], results_by_name[twin]
        tolerance = _OF_RING_TOLERANCE if run == 'ring' else _AC_TOLERANCE
        checks.add_relative(f'{run}_eddy_loss', _derived(results, _EDDY_VALUE), _derived(ac, _EDDY_VALUE), tolerance)
        checks.add_relative(f'{run}_energy', _derived(results, _OF_ENERGY), _derived(ac, _OF_ENERGY), tolerance)
        checks.add_error(f'{run}_energy_balance', abs(_derived(results, _BALANCE_VALUE))
                         / abs(_derived(results, _EDDY_ENERGY_VALUE)), _OF_BALANCE)
    results, ac = results_by_name['exterior'], results_by_name['exterior_ac']
    current = complex(_derived(ac, f'{_OF_CURRENT}_re'), _derived(ac, f'{_OF_CURRENT}_im'))
    checks.add_error('exterior_current', abs(_derived(results, _OF_CURRENT) - current.real) / abs(current),
                     _AC_TOLERANCE, value=_derived(results, _OF_CURRENT), expected=current.real)
    checks.add_relative('still_energy', _derived(results_by_name['still'], _OF_ENERGY),
                        (_OF_OFFSET ** 2 + 0.5) * _derived(results_by_name['still_dc'], _OF_ENERGY), _AC_TOLERANCE)
    return checks.result()


_LAYOUT_TEXT = (f'a 1D cut ({_WINDOW[0] * 1e3:g} x {_WINDOW[1] * 1e3:g} mm, {_ELEMENT * 1e3:g} mm triangles, symmetry '
                f'on the y faces, x_hi natural: a symmetry plane beside magnetic_fields_ac, else a perfect magnetic '
                f'conductor) of an iron slab 0 < x < {_IRON * 1e3:g} mm (mu_dc {_MU:g}, sigma_dc '
                f'{_SIGMA:g} S/m; x = 0 its insulated mid-plane, axisymmetric the axis) driven by a {_TURNS}-turn '
                f'stranded coil strip {_COIL_X[0] * 1e3:g} < x < {_COIL_X[1] * 1e3:g} mm in air')

PERIODIC_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_periodic_linear_ac',
        label='Periodic steady state: linear eddy-current slab against magnetic_fields_ac',
        description=(f'periodic_steady_state (harmonic balance, orders 1 and 3) of magnetic_fields_transient on '
                     f'{_LAYOUT_TEXT}, {_LINEAR_CURRENT:g} A sine at {_FREQUENCY:g} Hz, linear iron, against '
                     "magnetic_fields_ac ('linear' P1 on the same mesh, coil phase -90 deg): the coil voltage "
                     'fundamental (harmonic_analysis table) and the period-mean eddy_loss within '
                     f'{_AC_TOLERANCE:g} (the same system per order, host round-off), order 3 below '
                     f'{_ZERO_ORDER_TOLERANCE:g} of the fundamental (a linear model decouples the orders).'),
        specs=lambda: {'periodic': _transient_model('linear', 'periodic'), 'ac': _ac_model()}, check=_check_linear),
    SelfTestCase(
        name='magnetic_periodic_saturating',
        label='Periodic steady state: saturating eddy-current slab against a long transient run',
        description=(f'periodic_steady_state (harmonic balance, odd orders to {_HIGHEST["saturating"]}, 64 samples per '
                     f'period) of magnetic_fields_transient on {_LAYOUT_TEXT}, {_SATURATING_CURRENT:g} A sine at '
                     f'{_FREQUENCY:g} Hz (H0 {_TURNS * _SATURATING_CURRENT / _WINDOW[1]:g} A/m), saturation_polarization '
                     f'{_POLARIZATION:g} T, planar and axisymmetric (a rod in a solenoid), against the time-dependent '
                     f'study (BDF2, {_STEPS_PER_PERIOD} steps per period, {_PERIODS["saturating"]:g} periods, '
                     'harmonic_analysis of the last period): coil voltage orders 1, 3, 5, 7 within '
                     f'{_TRANSIENT_TOLERANCE:g} of the fundamental (BDF2 dispersion (k w dt)^2 / 6, truncation), the '
                     'harmonic balance eddy_loss against (1/2) sum Re(V_k conj I_k) of the transient table within '
                     f'{_LOSS_TOLERANCE:g}, its energy_balance_error below {_BALANCE_TOLERANCE:g} of eddy_energy; order '
                     '3 above 1 % of the fundamental (the iron saturates).'),
        specs=lambda: {f'{space}_{study}': _transient_model('saturating', study, space == 'axisymmetric')
                       for space in ('planar', 'axisymmetric') for study in ('periodic', 'transient')},
        check=_check_saturating, heavy=True),
    SelfTestCase(
        name='magnetic_periodic_two_tone',
        label='Periodic steady state: two-tone drive of a saturating slab against a long transient run',
        description=(f'periodic_steady_state (harmonic balance, all orders 0..{_HIGHEST["two_tone"]} of '
                     f'{_TWO_TONE_BASE:g} Hz) of magnetic_fields_transient on {_LAYOUT_TEXT}, saturating iron '
                     f'({_POLARIZATION:g} T), coil current sum_of_sines "{_TWO_TONE_TERMS}" of {_TWO_TONE_BASE:g} Hz '
                     '(tones at 200 and 300 Hz, the base frequency found from them), against the time-dependent study '
                     f'(BDF2, {_STEPS_PER_PERIOD} steps per {1e3 / _TWO_TONE_BASE:g} ms period, '
                     f'{_PERIODS["two_tone"]:g} periods): coil voltage orders 1..8 (the drive tones 2, 3 and their '
                     'mixing products) within '
                     f'{_TRANSIENT_TOLERANCE:g} of the larger tone, the loss within {_LOSS_TOLERANCE:g}, the energy '
                     f'balance below {_BALANCE_TOLERANCE:g}; the difference tone (order 1) present.'),
        specs=lambda: {study: _transient_model('two_tone', study) for study in ('periodic', 'transient')},
        check=_check_two_tone, heavy=True),
    SelfTestCase(
        name='magnetic_periodic_circuit_sheet',
        label='Periodic steady state: coil in an external circuit on a periodic cell, and a thin sheet, against '
              'magnetic_fields_ac',
        description=('periodic_steady_state (harmonic balance, orders 1 and 3 of '
                     f'{_FREQUENCY:g} Hz) of magnetic_fields_transient on the linear slab of {_LAYOUT_TEXT}, '
                     'against magnetic_fields_ac (\'linear\' P1, the same mesh and features) at each order: (a) on a '
                     'cell periodic in y (periodic_condition, translation; x_hi a symmetry plane) the coil closes a '
                     f'series R L C loop ({_CIRCUIT_RLC[0]:g} Ohm, {_CIRCUIT_RLC[1]:g} H, {_CIRCUIT_RLC[2]:g} F) with '
                     'two SIN sources at orders 1 and 3 (the AC references: each tone\'s AC phasor, the other 0): the '
                     'coil current and voltage harmonics and eddy_loss (the sum of the AC losses) within '
                     f'{_AC_TOLERANCE:g}, the circuit_probe I(R1) period against the synthesis of the current '
                     f'harmonics within {_PROBE_TOLERANCE:g}; (b) a copper sheet ({_SHEET[0] * 1e6:g} um, '
                     f'{_SHEET[1]:g} S/m) on x_hi backed by insulation, the coil driven by sum_of_sines orders 1 and '
                     f'3: coil harmonics, eddy_loss and sheet_loss (exact two-port per order) within '
                     f'{_AC_TOLERANCE:g}.'),
        specs=lambda: {**{f'{case}_periodic': _cell_model(case) for case in ('circuit', 'sheet')},
                       **{f'{case}_ac_{order}': _cell_model(case, order) for case in ('circuit', 'sheet')
                          for order in (1, 3)}},
        check=_check_circuit_sheet),
    SelfTestCase(
        name='magnetic_periodic_switched_circuit',
        label='Periodic steady state: coils behind switches against the closed form, behind a diode against BDF2',
        description=(f'periodic_steady_state (harmonic balance, orders 0 to 15 of {_FREQUENCY:g} Hz) of '
                     'magnetic_fields_transient with an external circuit solved in time. Chopper: '
                     f'{_CHOPPER[0]:g} V dc, two complementary switches ({_CHOPPER[2]:g} / {_CHOPPER[3]:g} Ohm), '
                     f'{_CHOPPER[1]:g} Ohm and a coil in air ({_CHOPPER_ELEMENT * 1e3:g} mm triangles) of constant L '
                     f'(read off its fundamental, within {_INDUCTANCE_TOLERANCE:g} of the current-sheet value): '
                     f'current orders 0 to {_CHOPPER_ORDERS} against V_k / (R + j k w L) of the square wave within '
                     f'{_CHOPPER_TOLERANCE["timed"]:g} of the fundamental with PULSE gates and '
                     f'{_CHOPPER_TOLERANCE["controlled"]:g} with voltage-controlled switches on a sine; resistor loss '
                     f'and power balance within {_CHOPPER_POWER_TOLERANCE:g}. Rectifier: a sine source, a diode and '
                     f'{_RECTIFIER[1]:g} Ohm feed the coil in front of the linear slab of {_LAYOUT_TEXT}, here '
                     f'{_RECTIFIER_ELEMENT * 1e3:g} mm triangles: current orders 0 to 3 within '
                     f'{_RECTIFIER_TOLERANCE:g} of the fundamental of the time-dependent study (BDF2, '
                     f'{_STEPS_PER_PERIOD} steps per period, third period), coil power = eddy_loss within '
                     f'{_FIELD_POWER_TOLERANCE:g}, power balance within {_RECTIFIER_BALANCE:g} of the source power. '
                     "Validation refuses harmonics 'odd', a gate that is no whole multiple of 1 / period and a PWL "
                     'source.'),
        specs=_switched_specs, check=_check_switched),
    SelfTestCase(
        name='magnetic_periodic_homogenized_ac',
        label='Periodic steady state: laminated core and litz coil against magnetic_fields_ac per harmonic',
        description=('periodic_steady_state (harmonic balance, orders 1 and 3 of '
                     f'{_HOMOGENIZED_FREQUENCY:g} Hz) of magnetic_fields_transient on {_LAYOUT_TEXT}, the slab a '
                     f'laminated_core (normal x, sheets {_STACK[0] * 1e3:g} mm, stacking factor {_STACK[1]:g}) and the '
                     f'coil a litz winding ({_LITZ[0]} strands of {_LITZ[1] * 1e6:g} um per turn, copper '
                     f'{_LITZ[2]:g} S/m), coil sum_of_sines orders 1 and 3, against magnetic_fields_ac (\'linear\' P1, '
                     'the same mesh and features) at each order: the coil voltage harmonics (the litz skin '
                     'impedance R_dc z(j k omega) included), stack_loss + coil_proximity_loss against the sum of the '
                     'AC magnetic_loss and coil_ohmic_loss against the sum of twice the AC coil power (the window '
                     'totals count the coil\'s x_hi image, its terminal values do not) minus magnetic_loss '
                     f'within {_AC_TOLERANCE:g} (each harmonic takes the exact homogenized laws); '
                     f'energy_balance_error below {_BALANCE_TOLERANCE:g} of homogenized_loss_energy.'),
        specs=lambda: {'periodic': _homogenized_model(), **{f'ac_{order}': _homogenized_model(order)
                                                            for order in (1, 3)}},
        check=_check_homogenized),
    SelfTestCase(
        name='magnetic_periodic_magnet_recoil',
        label='Periodic steady state: demagnetising magnet on its load line and recoil line',
        description=('periodic_steady_state (harmonic balance, orders 0 to 2, 16 samples per period) of '
                     f'magnetic_fields_transient: a magnet (B_r {_MAGNET["remanence"]:g} T, mu_dc '
                     f'{_MAGNET["mu_dc"]:g}, magnet_coercivity {_MAGNET["coercivity"]:g} A/m, magnet_knee_width '
                     f'{_MAGNET["width"]:g} A/m, along y) over {_MR_SHARE:g} of the width of a '
                     f'{_MR_WINDOW[0] * 1e3:g} x {_MR_WINDOW[1] * 1e3:g} mm window ({_MR_ELEMENT * 1e3:g} mm '
                     f'triangles), air beside it, external_field B_y = {_MR_MEAN:g} T + B_a sin(w t + {_MR_PHASE:g} '
                     'deg) (its lowest instant falls between the time samples). B is uniform per layer and H_y common '
                     '(P1 exact): a load line at every instant. The lowest instant on the virgin curve fixes the '
                     'recoil line, on which the cycle is a pure sine: mean, fundamental and order 2 of B_y and H_y '
                     f'in the magnet within {_MR_TOLERANCE:g} of B_r / H_ci, for B_a = {_MR_AMPLITUDES["knee"]:g} T '
                     f'(past the knee: more than {100.0 * _MR_LOST:g} % of B_r lost) and '
                     f'{_MR_AMPLITUDES["mild"]:g} T (the magnet stays virgin to {_MR_KEPT:g}).'),
        specs=lambda: {case: _recoil_model(amplitude) for case, amplitude in _MR_AMPLITUDES.items()},
        check=_check_recoil),
    SelfTestCase(
        name='magnetic_periodic_hysteresis_loop',
        label='Periodic steady state: Jiles-Atherton layer on its closed symmetric and biased loops',
        description=(f'periodic_steady_state (harmonic balance, orders to {_HL_HIGHEST}, 64 samples per period) of '
                     f'magnetic_fields_transient: a Jiles-Atherton material (ja_ms {_HL_LAW["ja_ms"]:g} A/m, ja_a '
                     f'{_HL_LAW["ja_a"]:g} A/m, ja_k {_HL_LAW["ja_k"]:g} A/m, ja_c {_HL_LAW["ja_c"]:g}, ja_alpha '
                     f'{_HL_LAW["ja_alpha"]:g}) over {_MR_SHARE:g} of the width of a {_MR_WINDOW[0] * 1e3:g} x '
                     f'{_MR_WINDOW[1] * 1e3:g} mm window ({_MR_ELEMENT * 1e3:g} mm triangles), air beside it, '
                     'external_field B_y = offset + B_a sin(w t): '
                     + ', '.join(f'{case} {offset:g} + {amplitude:g} T' for case, (offset, amplitude)
                                 in _HL_DRIVES.items())
                     + '. H_y is common to both layers, so the scalar law follows B_y alone: a separate fine midpoint '
                     f'integration over {_HL_CYCLES} periods (closed to {_HL_CLOSURE:g}) gives H_y and B_y orders 0 to '
                     f'{_HL_ORDERS} (of the fundamental), hysteresis_energy and the bh_loop area, all within '
                     f'{_HL_TOLERANCE:g}; energy_balance_error below {_HL_BALANCE:g} of hysteresis_energy. Validation '
                     'refuses the vector model and an initial magnetisation.'),
        specs=lambda: {case: _hysteresis_model(case) for case in _HL_DRIVES}, check=_check_hysteresis),
    SelfTestCase(
        name='magnetic_periodic_open_field',
        label='Periodic steady state: conducting iron in an alternating field at infinity, both open boundaries',
        description=(f'periodic_steady_state (harmonic balance) of magnetic_fields_transient: an iron block (mu_dc '
                     f'{_OF_MU:g}, sigma_dc {_OF_SIGMA:g} S/m) off the centre of an {_OF_WINDOW * 1e3:g} mm square '
                     f'window ({_OF_ELEMENT * 1e3:g} mm triangles) in an oblique external_field at '
                     f'{_OF_FREQUENCY:g} Hz applied at infinity, beyond a bem_exterior or a cartesian '
                     "infinite_elements frame, against magnetic_fields_ac ('linear' P1, the same mesh): eddy_loss, "
                     f'the mean energy and with the exterior its net current within {_AC_TOLERANCE:g} (the same '
                     f'system, host round-off); the block as an axisymmetric ring beside the exterior within '
                     f'{_OF_RING_TOLERANCE:g} (quadrature of the 1 / r terms); energy_balance_error below '
                     f'{_OF_BALANCE:g} of eddy_energy (the work of the applied field). Without a conductor and with a '
                     f'dc offset {_OF_OFFSET:g} beside the frame: '
                     f'the mean energy is (offset^2 + 1/2) of magnetostatics\' within {_AC_TOLERANCE:g}.'),
        specs=lambda: {run: _open_field_model(run) for run in (*_AC_TWINS, *_AC_TWINS.values(), 'still', 'still_dc')},
        check=_check_open_field),
)
