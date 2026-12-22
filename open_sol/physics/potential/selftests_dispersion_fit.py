"""Self-tests of the dispersion fits of electric_currents_transient (dispersion_fit.py: a constant dielectric loss and
Cole-Cole / Cole-Davidson / Havriliak-Negami relaxations as positive sums of Debye relaxations over a frequency band).
The fit alone against the closed forms (no run). A dielectric plate capacitor of a few planar triangles in time (uniform
field: the element solution is the lumped one): the current after a voltage step against the fitted relaxations stepped
by backward Euler, sum_k C_k V / tau_k prod_n 1 / (1 + dt_n / tau_k) (exact); with a constant loss also against the
absorption current of a loss flat in frequency (Curie - von Schweidler), eps0 (2 / pi) eps'' E / t per area, whose
backward-Euler form is the integral of tau^-2 (1 + dt / tau)^-n over tau, 1 / ((n - 1) dt) in place of 1 / t; a sine
voltage: the energy fed per cycle against pi eps0 eps'' E^2 per volume and the in-quadrature current against omega eps0
eps_dc E at the reference frequency. Tolerances are reasoned, not calibrated. Specs built fresh, cpu backend; registered
by definition_transient."""
import math

from ...core.constants import EPS0, TRIANGLE_MESH
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import FeatureSpec, MaterialSpec, MeshSpec
from .selftests_transient import _EXACT, _derived, _spec, _table

# ---- currents_transient_dispersion_fit_forms ----
_BAND = (1.0, 1e6)                    # rad/s
_LOSS_ACCURACIES = (1e-2, 1e-3)
_ACCURACY = 1e-2                      # of the relaxation fits and the runs
_GRID_SLACK = 1.05                    # the fit measures its error on frequencies of its own
# (tau [s], alpha, beta): Cole-Cole, Cole-Davidson, Havriliak-Negami in the band, slower and faster than the band
_RELAXATIONS = {'cole_cole': (1e-3, 0.3, 1.0), 'cole_davidson': (1e-3, 0.0, 0.5), 'havriliak_negami': (1e-3, 0.2, 0.6),
                'slower_than_band': (1e2, 0.2, 0.6), 'faster_than_band': (1e-8, 0.3, 1.0)}
_MAX_PER_DECADE = 3                   # relaxations per decade at 1 % (constant loss: about 1.7), plus 4 at the ends
# ---- currents_transient_dispersion_fit_capacitor ----
_LENGTH, _WIDTH, _THICKNESS, _ELEMENT = 1e-3, 0.5e-3, 0.5, 0.5e-3   # m
_VOLTAGE = 100.0                      # V
_LOSSY = {'eps_dc': 5.0, 'eps_dc_loss': 0.5}
_MIXED = {'eps_dc': 9.0, 'eps_dc_loss': 0.2, 'relaxation_delta_eps': 4.0, 'relaxation_tau': 2e-5,
          'relaxation_alpha': 0.3, 'relaxation_beta': 0.6}
_STEP, _STEPS = 1e-6, 200             # s
_LAW_FROM = 12                        # steps after the edge: the fastest relaxations have died out
# ripple of the time response: 2 |Gamma(1 + 2 pi j / h)| = 0.7 % at the node spacing h = pi^2 / ln(16 / accuracy)
_LAW_TOLERANCE = 1.5e-2
_FREQUENCY, _PER_PERIOD, _PERIODS = 1e4, 80, 3   # Hz, steps per period, periods (the last one is judged)
# the fit (<= 1 %), BDF2 with theta = 2 pi / 80: theta^2 / 3 = 0.2 % and theta^3 / 4 eps' / eps'' = 0.1 %, the switch-on
# transient left in the third period, 8 / pi / (omega t)^3 = 0.1 %
_CYCLE_TOLERANCE = 1.5e-2
_QUADRATURE_TOLERANCE = 5e-3          # theta^2 / 3 and the fit x eps'' / eps'


def _check_forms(_):
    """Constant loss: eps'' = 1 and eps' falling by (2 / pi) ln omega to the accuracy on frequencies of the test's own,
    positive strengths, few relaxations. Relaxations: H and Im H of the closed form to the accuracy, positive strengths,
    sum <= 1. fit_dispersion on two elements (a constant loss; a relaxation): the permittivity change from eps_dc of the
    fit against ElementDispersion's: Im everywhere, Re at the reference frequency (loss), complex everywhere and 0 at
    rest (relaxation). A reference outside the band and a negative loss raise."""
    import numpy as np   # lazy: selftests import no numerics at module level
    from ...core.dielectric_dispersion import ElementDispersion
    from ...core.model_check import reported_elsewhere
    from .dispersion_fit import DispersionFit, fit_dispersion
    checks = SubChecks()
    omega = np.geomspace(*_BAND, 487)
    decades = math.log10(_BAND[1] / _BAND[0])
    for accuracy in _LOSS_ACCURACIES:
        poles = DispersionFit(*_BAND, accuracy=accuracy).constant_loss()
        response = poles.response(omega)
        slope = response.real + 2.0 / math.pi * np.log(omega)
        checks.add_error(f'constant_loss_{accuracy:g}', np.abs(response.imag + 1.0).max(), _GRID_SLACK * accuracy,
                         relaxations=int(poles.tau.size))
        checks.add_error(f'constant_loss_real_part_{accuracy:g}', 0.5 * (slope.max() - slope.min()),
                         _GRID_SLACK * accuracy)
        checks.add(f'constant_loss_passive_{accuracy:g}', bool((poles.strength > 0.0).all()))
    checks.add_bound('constant_loss_relaxations', DispersionFit(*_BAND, _ACCURACY).constant_loss().tau.size,
                     _MAX_PER_DECADE * decades + 4)
    fit = DispersionFit(*_BAND, _ACCURACY)
    for name, (tau, alpha, beta) in _RELAXATIONS.items():
        poles = fit.relaxation(tau, alpha, beta)
        exact = (1.0 + (1j * omega * tau) ** (1.0 - alpha)) ** (-beta)
        deviation = 1.0 - poles.strength.sum() + poles.response(omega) - exact
        checks.add_error(name, (np.abs(deviation) / np.abs(exact)).max(), _GRID_SLACK * _ACCURACY,
                         relaxations=int(poles.tau.size))
        checks.add_error(f'{name}_loss', (np.abs(deviation.imag) / np.abs(exact.imag)).max(), _GRID_SLACK * _ACCURACY)
        checks.add(f'{name}_passive', bool((poles.strength > 0.0).all() and poles.strength.sum() <= 1.0 + 1e-12),
                   value=float(poles.strength.sum()))
    fit = DispersionFit(*_BAND, _ACCURACY, reference=30.0)
    tau, alpha, beta = _RELAXATIONS['havriliak_negami']
    dispersion = ElementDispersion(np.ones(2, dtype=bool), eps_loss=[0.4, 0.0], relaxation=(
        [0.0, 3.0], [tau] * 2, [alpha] * 2, [beta] * 2))
    remaining, fitted, drop, _notes = fit_dispersion(dispersion, fit, 'fit')
    checks.add('nothing_left_unfitted', remaining.empty and len(fitted) == 2)
    worst = [0.0, 0.0]
    for frequency in (*omega[::50], fit.reference_omega):
        shift = -drop.astype(np.complex128)
        for part in fitted:
            shift[part.elements] += part.scale * part.poles.response(frequency)[0]
        error = shift - dispersion.permittivity_shift(frequency)
        worst[0] = max(worst[0], abs(error[0].imag) / 0.4)
        worst[1] = max(worst[1], abs(error[1]) / 3.0)
    checks.add_error('element_loss', worst[0], _GRID_SLACK * _ACCURACY)
    checks.add_error('element_permittivity_at_reference', abs(error[0].real) / 0.4, 1e-12)
    checks.add_error('element_relaxation', worst[1], _GRID_SLACK * _ACCURACY)
    static = -drop[1] + sum(3.0 * part.poles.strength.sum() for part in fitted if part.elements[0] == 1)
    checks.add_error('element_static_permittivity', abs(static), 1e-12)
    checks.add_raises('reference_outside_band', lambda: DispersionFit(*_BAND, reference=0.5))
    active = ElementDispersion(np.ones(1, dtype=bool), eps_loss=[-0.1], model_check=reported_elsewhere())
    checks.add_raises('active_medium', lambda: fit_dispersion(active, fit, 'fit'))
    return checks.result()


def _capacitor_specs() -> dict:
    """{'step_constant_loss', 'step_mixed', 'sine'}: runs of the plates between a voltage terminal (x_lo) and a ground
    (x_hi) from rest, linear triangles."""
    specs = {}
    for run, material in (('step_constant_loss', _LOSSY), ('step_mixed', _MIXED), ('sine', _LOSSY)):
        sine = run == 'sine'
        step = 1.0 / (_FREQUENCY * _PER_PERIOD) if sine else _STEP
        drive = {'drive': 'voltage', 'voltage': _VOLTAGE}
        settings = {'time_step': step, 'time_scheme': 'backward_euler', 'discretization': 'linear',
                    'thickness': _THICKNESS, 'fit_dispersion': True, 'fit_accuracy': _ACCURACY}
        if sine:
            drive['waveform'] = f'SIN(0 1 {_FREQUENCY:.17g})'
            settings.update(time_scheme='bdf2', fit_reference_frequency=_FREQUENCY)
        specs[run] = _spec(
            f'Transient currents: capacitor with a fitted dielectric response ({run})', (_LENGTH, _WIDTH),
            [FeatureSpec('drive', 'terminal', ['x_lo'], drive), FeatureSpec('ground', 'ground', ['x_hi'])],
            MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT),
            [MaterialSpec('dielectric', properties=dict(material), selection=['all'])], [], settings,
            step * (_PER_PERIOD * _PERIODS if sine else _STEPS))
    return specs


def _check_step(checks, run, results, material):
    """The displacement current per step, electric_energy and dielectric_loss at the end against the fitted relaxations
    of the capacitor (module header), the current of step 1 being eps_inf V / dt and theirs; without a relaxation the
    absorption law from step _LAW_FROM on."""
    import numpy as np   # lazy: selftests import no numerics at module level
    from .dispersion_fit import DispersionFit
    geometry = EPS0 * _WIDTH * _THICKNESS / _LENGTH
    values = {name: float32_value(value) for name, value in material.items()}
    fit = DispersionFit(0.1 / (_STEP * _STEPS), 1.0 / _STEP, _ACCURACY)   # definition_dispersion_fit's automatic band
    poles = fit.constant_loss()
    tau, strength = poles.tau, values['eps_dc_loss'] * poles.strength
    eps_inf = values['eps_dc'] - values['eps_dc_loss'] * fit.loss_shares()[1]
    if 'relaxation_tau' in values:
        poles = fit.relaxation(values['relaxation_tau'], values['relaxation_alpha'], values['relaxation_beta'])
        tau = np.concatenate((tau, poles.tau))
        strength = np.concatenate((strength, values['relaxation_delta_eps'] * poles.strength))
        eps_inf -= values['relaxation_delta_eps'] * float(poles.strength.sum())
    times, table = _table(results, 'drive')
    steps = np.diff(times)
    remaining = np.cumprod(1.0 / (1.0 + steps[:, None] / tau), axis=0)   # 1 - q / V per step and relaxation
    current = geometry * _VOLTAGE * (remaining @ (strength / tau))
    current[0] += geometry * _VOLTAGE * eps_inf / steps[0]
    measured = np.array(table['displacement_current'][1:])
    checks.add_error(f'{run}_current', np.abs(measured / current - 1.0).max(), _EXACT, relaxations=int(tau.size))
    energy = 0.5 * geometry * _VOLTAGE ** 2 * (eps_inf + float(strength @ (1.0 - remaining[-1]) ** 2))
    checks.add_relative(f'{run}_electric_energy', _derived(results, 'electric_energy'), energy, _EXACT)
    checks.add_relative(f'{run}_dielectric_loss', _derived(results, 'dielectric_loss'),
                        geometry * _VOLTAGE ** 2 * float((strength / tau) @ remaining[-1] ** 2), _EXACT)
    if 'relaxation_tau' not in values:
        number = np.arange(_LAW_FROM, steps.size + 1)
        law = geometry * 2.0 / math.pi * values['eps_dc_loss'] * _VOLTAGE / ((number - 1) * _STEP)
        checks.add_error(f'{run}_absorption_law', np.abs(measured[_LAW_FROM - 1:] / law - 1.0).max(), _LAW_TOLERANCE)


def _check_capacitor(results_by_name):
    """The step runs (_check_step); the sine run over its last period: the energy fed sum V I dt against pi eps0 eps''
    V^2 A / d and the cosine part of the current against omega eps0 eps_dc V A / d."""
    checks = SubChecks()
    _check_step(checks, 'step_constant_loss', results_by_name['step_constant_loss'], _LOSSY)
    _check_step(checks, 'step_mixed', results_by_name['step_mixed'], _MIXED)
    times, table = _table(results_by_name['sine'], 'drive')
    checks.add('sine_steps', len(times) == _PER_PERIOD * _PERIODS + 1, value=len(times) - 1)
    omega = 2.0 * math.pi * _FREQUENCY
    capacitance = EPS0 * _WIDTH * _THICKNESS / _LENGTH   # per unit permittivity
    period = list(zip(times, table['voltage'], table['current']))[-_PER_PERIOD:]
    energy = sum(voltage * current for _, voltage, current in period) / (_FREQUENCY * _PER_PERIOD)
    checks.add_relative('sine_energy_per_cycle', energy,
                        math.pi * _LOSSY['eps_dc_loss'] * capacitance * _VOLTAGE ** 2, _CYCLE_TOLERANCE)
    quadrature = 2.0 / _PER_PERIOD * sum(current * math.cos(omega * time) for time, _, current in period)
    checks.add_relative('sine_quadrature_current', quadrature, omega * _LOSSY['eps_dc'] * capacitance * _VOLTAGE,
                        _QUADRATURE_TOLERANCE)
    return checks.result()


DISPERSION_FIT_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_transient_dispersion_fit_forms',
        label='Electric currents in time: constant loss and broad relaxations as sums of Debye relaxations (fit alone)',
        description=(
            'CPU, no run: dispersion_fit.DispersionFit over omega = '
            f'{_BAND[0]:g} .. {_BAND[1]:g} rad/s. A constant loss at accuracies {_LOSS_ACCURACIES}: Im = -1 and Re '
            'falling by (2 / pi) ln omega. (relaxation_tau, relaxation_alpha, relaxation_beta) '
            f'{list(_RELAXATIONS.values())} at accuracy {_ACCURACY:g}: 1 / (1 + (j omega tau)^(1 - alpha))^beta and '
            f'its imaginary part. All to the accuracy x {_GRID_SLACK:g} on frequencies of its own, every strength > 0 '
            '(passive), few relaxations. fit_dispersion per element: the complex permittivity against '
            'core.dielectric_dispersion (what electric_currents_ac solves), eps_dc exactly at the reference frequency '
            '(constant loss) and at rest (relaxation).'),
        specs=lambda: {}, check=_check_forms, backends=('cpu',)),
    SelfTestCase(
        name='currents_transient_dispersion_fit_capacitor',
        label='Electric currents in time: absorption current and loss per cycle of a constant-loss dielectric',
        description=(
            f'electric_currents_transient with fit_dispersion (accuracy {_ACCURACY:g}, automatic band) on a few linear '
            f'planar triangles: a {_LENGTH * 1e3:g} mm dielectric between a voltage terminal and a ground. A '
            f'{_VOLTAGE:g} V step (backward Euler, {_STEPS} steps) on {_LOSSY} and on {_MIXED}: the displacement '
            'current of every step, electric_energy and dielectric_loss against the fitted relaxations stepped in '
            f'closed form (tolerance {_EXACT:g}); with the constant loss alone the absorption current against eps0 '
            f'(2 / pi) eps_dc_loss E / (t - dt) from step {_LAW_FROM} on (Curie - von Schweidler law, backward Euler; '
            f'tolerance {_LAW_TOLERANCE:g}: the ripple of the fit in time). A sine of {_FREQUENCY:g} Hz (BDF2, '
            f'{_PER_PERIOD} steps per period, reference frequency = the drive): the energy fed in period {_PERIODS} '
            f'against pi eps0 eps_dc_loss E^2 x volume (tolerance {_CYCLE_TOLERANCE:g}) and the quadrature current '
            f'against omega eps0 eps_dc E (tolerance {_QUADRATURE_TOLERANCE:g}). Tolerances reasoned, not calibrated.'),
        specs=_capacitor_specs, check=_check_capacitor, backends=('cpu',)),
)
