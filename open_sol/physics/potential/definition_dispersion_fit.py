"""Model layer of the dispersion fits of electric_currents_transient (dispersion_fit.py: constant losses eps_dc_loss and
Cole-Cole / Cole-Davidson / Havriliak-Negami relaxations as positive sums of Debye relaxations over a frequency band):
the settings (fit_dispersion and its band, reference frequency and accuracy), the band from the time step and the study
duration (resolved_fit), the validation of the materials and drives with a fit (dispersion_fit_issues, fit_refusals) and
the fitted relaxations per material for the estimates (fitted_pole_count). Imports no cupy; scipy only through a
Havriliak-Negami fit."""
import math

from ...model.definition_helpers import merged_materials, plain_number
from ...model.schema import Issue, Param, refusal_issue
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import ADAPTIVE_TIME_STEP_SETTING
from .definition_ac import _material_dispersion_issues, _pole_rows
from .dispersion_fit import (MAX_FITTED_RELAXATIONS, DispersionFit, frequency_text, loss_text, relaxation_text)
from .fields_ac import ACTIVE_POLE_TEXT, DISPERSION_PROPERTY_NAMES

FIT_SETTING = 'fit_dispersion'
LATE_MARGIN = 0.1        # automatic omega_low x duration: the slow relaxations still move at the end of the run
ADAPTIVE_MARGIN = 100.0  # automatic omega_high x time_step with adaptive steps, which resolve far below time_step
_SHOWN = ((FIT_SETTING, (True,)),)
_FITTED_NAMES = ('eps_dc_loss', 'relaxation_alpha', 'relaxation_beta')   # what the exact-pole validation refuses

DISPERSION_FIT_SETTINGS = (
    Param(FIT_SETTING, 'bool', False, label='Fit constant losses and broad relaxations',
          help='False: materials with eps_dc_loss, or a relaxation with relaxation_alpha != 0 or relaxation_beta != '
               '1, are refused (no finite time-domain form); Debye, Lorentz and Drude terms are exact either way. '
               'True: each is replaced by a sum of Debye relaxations of positive strength (passive at every '
               'frequency) that matches it to fit_accuracy between fit_frequency_low and fit_frequency_high; number, '
               'error and permittivities are reported at validation and build. A relaxation keeps the static '
               'permittivity eps_dc exactly. A constant loss needs a permittivity that falls with frequency, by 2 / '
               'pi x eps_dc_loss per e-fold (Kramers-Kronig): eps_dc then holds at fit_reference_frequency, not at '
               'rest; electric_currents_ac keeps eps_dc at every frequency, so the two agree there only. Outside the '
               'band the loss falls off. Cost: about 2 relaxations per decade at 1 %, each one state per dof of the '
               'material (as a debye_poles row). The relaxation_tau / _alpha / _beta of a fitted relaxation may not '
               'change during the run.',
          tip='Lets the time-domain run handle insulators with a constant loss or a broad relaxation, by adding up '
              'simple relaxations that match them over a range of frequencies.\n\nWith a constant loss the '
              'permittivity changes slightly with frequency, as it must in any real material.'),
    Param('fit_frequency_low', 'float', 0.0, label='Lowest fitted frequency', unit='Hz', min=0.0, visible_if=_SHOWN,
          help='Lower end of the band of fit_dispersion. 0: 0.1 / (2 pi x study duration). A response at a time t '
               'after a step needs the band to reach 1 / (2 pi t): an end above 1 / (2 pi x duration) warns, a sine '
               'drive below the band that the run resolves is refused.',
          tip='Slowest changes the fit must follow. Zero takes it from the length of the run.'),
    Param('fit_frequency_high', 'float', 0.0, label='Highest fitted frequency', unit='Hz', min=0.0, visible_if=_SHOWN,
          help='Upper end of the band of fit_dispersion. 0: 1 / (2 pi x time_step), x 100 with adaptive_time_step. '
               'Anything faster acts instantaneously. An end below 1 / (2 pi x time_step) warns, a drive repeating '
               'faster than the band is refused.',
          tip='Fastest changes the fit must follow. Zero takes it from the time step.'),
    Param('fit_reference_frequency', 'float', 0.0, label='Reference frequency of the permittivity', unit='Hz', min=0.0,
          visible_if=_SHOWN,
          help='Frequency at which eps_dc is the permittivity of a material with eps_dc_loss (inside the band; 0: the '
               'geometric mean of the band). Below it the permittivity is larger, above it smaller. Enter the '
               'frequency eps_dc was measured at. No effect on relaxations.',
          tip='Frequency at which the permittivity you entered was measured, for materials with a constant loss. '
              'Zero takes the middle of the fitted range.'),
    Param('fit_accuracy', 'float', 0.01, label='Accuracy of the fit', unit='1', min=0.0, min_exclusive=True, max=0.1,
          visible_if=_SHOWN,
          help='Largest relative error of the fitted response and of its loss inside the band. Currents after a step '
               'ripple by up to about 3 x this value (a time response averages over fewer relaxations). The number of '
               'relaxations grows with the logarithm of 1 / accuracy only.',
          tip='How closely the added relaxations follow the material. Smaller is closer and slightly slower.'),
)


def resolved_fit(values, duration):
    """DispersionFit of the resolved physics settings and the study duration [s] (None: unknown), None with
    fit_dispersion off. Automatic ends: module constants. ValueError for an empty band, a reference outside it or an
    automatic lower end without a duration."""
    if not values[FIT_SETTING]:
        return None
    turn, step = 2.0 * math.pi, float(values['time_step'])
    low, high = turn * float(values['fit_frequency_low']), turn * float(values['fit_frequency_high'])
    if not low:
        if not duration:
            raise ValueError('fit_dispersion: set fit_frequency_low (the study has no duration to take it from)')
        low = LATE_MARGIN / float(duration)
    if not high:
        high = (ADAPTIVE_MARGIN if values[ADAPTIVE_TIME_STEP_SETTING] else 1.0) / step
    return DispersionFit(low, high, float(values['fit_accuracy']), turn * float(values['fit_reference_frequency']))


def fit_refusals(fit, sources, duration) -> list:
    """[(message, consequence)] (core.model_check) of the periodic drives (core.circuit_sources.SourceSpec) outside the
    band: a sine, PULSE or PWM repeating above its upper end, a sine below its lower end that the run lasts long enough
    to resolve (a slower one is a ramp to it)."""
    refusals = []
    for source in sources:
        omega = 0.0
        if source.sin is not None:
            omega = 2.0 * math.pi * source.sin[2]
        elif source.period and duration and source.period < duration:
            omega = 2.0 * math.pi / source.period
        below = source.sin is not None and duration and omega < fit.low and omega * duration >= 1.0
        if omega > fit.high * (1.0 + 1e-9) or below:
            refusals.append((
                f'a {source.waveform.upper()} drive at {frequency_text(omega)} lies outside the band {fit.band_text()} '
                'of fit_dispersion: extend fit_frequency_low / fit_frequency_high (or shorten the time step)',
                'the fitted dielectric loss falls off outside the band, so the losses at that frequency are too small'))
    return refusals


def _band_warnings(fit, values, duration) -> list:
    warnings = []
    if duration and fit.low * duration > 1.0 + 1e-9:
        warnings.append(f'fit_dispersion: the band starts at {frequency_text(fit.low)}, above 1 / (2 pi x study '
                        f'duration) = {frequency_text(1.0 / duration)}: the slow part of the dielectric response is '
                        'missing late in the run')
    if fit.high * float(values['time_step']) < 1.0 - 1e-9:
        warnings.append(f'fit_dispersion: the band ends at {frequency_text(fit.high)}, below 1 / (2 pi x time_step) = '
                        f"{frequency_text(1.0 / float(values['time_step']))}: relaxation the steps would resolve acts "
                        'instantaneously')
    return warnings


def _is_fractional(properties, parameters) -> bool:
    """A material with a relaxation strength and an alpha / beta that is not (or may not be: an expression) Debye."""
    if properties.get('relaxation_delta_eps') is None or plain_number(properties['relaxation_delta_eps'],
                                                                      parameters) == 0.0:
        return False
    return any(properties.get(name) is not None and plain_number(properties[name], parameters) != exact
               for name, exact in (('relaxation_alpha', 0.0), ('relaxation_beta', 1.0)))


def _is_lossy(properties, parameters) -> bool:
    return properties.get('eps_dc_loss') is not None and plain_number(properties['eps_dc_loss'], parameters) != 0.0


def _relaxation_values(properties, parameters) -> tuple:
    """(tau, alpha, beta), None for each that is no plain number (unset: 0, 0, 1)."""
    return tuple(default if properties.get(name) is None else plain_number(properties[name], parameters)
                 for name, default in (('relaxation_tau', 0.0), ('relaxation_alpha', 0.0), ('relaxation_beta', 1.0)))


def _material_issues(fit, material, properties, parameters, axes) -> list:
    """The fitted terms of one material: an active medium, relaxation_alpha >= 1, a fit missing its accuracy, eps_inf
    <= 0 with a constant loss (errors), a fitted relaxation whose tau / alpha / beta vary (warning) and what each fit
    gives (info)."""
    path, issues = ('material', material.name), []
    if _is_fractional(properties, parameters):
        tau, alpha, beta = _relaxation_values(properties, parameters)
        if alpha is not None and alpha >= 1.0:
            issues.append(Issue('error', path, f'relaxation_alpha must be < 1 (Cole-Cole broadening), got {alpha:g}'))
        elif tau is None or alpha is None or beta is None:
            issues.append(Issue('warning', path, 'relaxation_tau, relaxation_alpha or relaxation_beta of a relaxation '
                                                 'fitted by fit_dispersion is an expression: each distinct set of '
                                                 f'values is a fit of its own (at most {MAX_FITTED_RELAXATIONS}, else '
                                                 'the build fails), and a change of them during the run stops it'))
        elif tau > 0.0 and scipy_available():   # tau <= 0 and a missing scipy: reported by the exact checks
            try:
                issues.append(Issue('info', path, relaxation_text(fit, fit.relaxation(tau, alpha, beta), tau, alpha,
                                                                  beta)))
            except ValueError as exc:
                issues.append(Issue('error', path, str(exc)))
    if _is_lossy(properties, parameters):
        loss = plain_number(properties['eps_dc_loss'], parameters)
        if loss is not None and loss < 0.0:
            return issues + [Issue('error', path, ACTIVE_POLE_TEXT)]
        try:
            poles = fit.constant_loss()
        except ValueError as exc:
            return issues + [Issue('error', path, str(exc))]
        below, above = fit.loss_shares()
        issues.append(Issue('info', path, loss_text(fit, poles, below, above)))
        strengths = [plain_number(properties.get('relaxation_delta_eps', 0.0), parameters)]
        strengths += [row[0] if row else None for name in ('debye_poles', 'lorentz_poles')
                      for row in _pole_rows(properties, name, parameters)]
        isotropic = properties.get('eps_dc')
        static = [properties.get(f'eps_dc_{axis}{axis}', isotropic) for axis in axes]
        static = [plain_number(1.0 if value is None else value, parameters) for value in static]
        if loss is not None and all(value is not None for value in (*strengths, *static)):
            instantaneous = min(static) - sum(strengths) - above * loss
            if instantaneous <= 0.0:
                issues.append(Issue('error', path, 'the permittivity left for instantaneous changes is '
                                                   f'{instantaneous:g} <= 0: eps_dc_loss {loss:g} constant up to '
                                                   f'{frequency_text(fit.high)} takes {above * loss:.3g} off eps_dc. '
                                                   'Lower fit_frequency_high or raise fit_reference_frequency'))
    return issues


def dispersion_fit_issues(vctx, physics_spec, values, duration, sources) -> list:
    """The dispersion checks of electric_currents_transient with fit_dispersion on: the band (error when empty, warnings
    when it leaves out times of the run: _band_warnings, fit_refusals of the drives), per selected material the exact
    checks (definition_ac: poles, strengths, eps_inf) without the fitted properties and _material_issues."""
    path = ('physics', physics_spec.name)
    try:
        fit = resolved_fit(values, duration)
    except ValueError as exc:
        return [Issue('error', path, str(exc))]
    axes = 'xyz' if vctx.spec.is_3d else 'xy'
    issues, fitted = [], False
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection:
            continue
        if not any(properties.get(name) is not None for name in DISPERSION_PROPERTY_NAMES):
            continue
        exact = {name: value for name, value in properties.items() if name not in _FITTED_NAMES}
        issues.extend(_material_dispersion_issues(vctx.spec, material, exact, vctx.parameters, axes, time_domain=True))
        issues.extend(_material_issues(fit, material, properties, vctx.parameters, axes))
        fitted = fitted or _is_lossy(properties, vctx.parameters) or _is_fractional(properties, vctx.parameters)
    if fitted:   # the band matters to fitted terms only
        issues.extend(Issue('warning', path, text) for text in _band_warnings(fit, values, duration))
        issues.extend(refusal_issue(vctx.spec, path, message, consequence)
                      for message, consequence in fit_refusals(fit, sources, duration))
    return issues


def fitted_pole_count(fit, properties, parameters) -> tuple:
    """(Debye relaxations of the fitted eps_dc_loss, of the fitted relaxation) of a material (0 where it has none or the
    fit is refused; a relaxation given by expressions counts as many as the loss) for the estimates."""
    try:
        band = int(fit.constant_loss().tau.size)
        relaxation = 0
        if _is_fractional(properties, parameters):
            values = _relaxation_values(properties, parameters)
            relaxation = band
            if None not in values and scipy_available():
                relaxation = int(fit.relaxation(*values).tau.size) if values[0] > 0.0 and values[1] < 1.0 else 0
        return (band if _is_lossy(properties, parameters) else 0), relaxation
    except ValueError:   # reported by validate
        return 0, 0
