"""Waveform Params of the time-domain magnetic types (magnetic_fields_transient, _3d): waveform_params (the shared
vocabulary of every coil, conductor and face drive), waveform_issues (validation) and waveform_from_values (-> the
solver-side waveforms.Waveform, an expression compiled over the model parameters and t)."""
import math

from ...model.braced_text import with_numbers
from ...model.expressions import ExpressionError, compile_expression, error_message
from ...model.schema import Issue, Param, feature_path
from .waveforms import Waveform

WAVEFORM_CHOICES = ('sine', 'constant', 'sum_of_sines', 'expression')
WAVEFORM_LABELS = (('sine', 'Sine'), ('constant', 'Step (constant from t = 0)'), ('sum_of_sines', 'Sum of sines'),
                   ('expression', 'Expression of time'))
WAVEFORM_PARAM_NAMES = ('waveform', 'frequency', 'phase', 'offset', 'harmonics', 'waveform_expression', 'ramp_time')
_PERIODIC = ('sine', 'sum_of_sines')


def waveform_params(visible_if=()):
    """waveform (visible per visible_if) and its settings: frequency (periodic kinds), phase (sine), offset (periodic
    kinds), harmonics (sum_of_sines), waveform_expression (expression), ramp_time (every kind)."""
    def shown(kinds):   # visible_if pairs are OR-ed: the dependents follow the waveform choice alone
        return (('waveform', kinds),)
    return (
        Param('waveform', 'choice', 'sine', label='Waveform', choices=WAVEFORM_CHOICES, choice_labels=WAVEFORM_LABELS,
              visible_if=visible_if,
              help="Unit waveform f(t) times the amplitude: 'sine' offset + sin(2 pi f t + phase); 'constant' 1 from "
                   "t = 0+ (a step); 'sum_of_sines' offset + sum_k a_k sin(2 pi n_k f t + phase_k) (harmonics); "
                   "'expression' waveform_expression of t and the parameters. Every kind is multiplied by the ramp "
                   "sin^2(pi t / (2 ramp_time)) below ramp_time.",
              tip='Time dependence of the excitation.'),
        Param('frequency', 'float', 50.0, label='Frequency', unit='Hz', min=0.0, visible_if=shown(_PERIODIC),
              help='Fundamental frequency f of the sine / sum of sines; also the period 1 / f of the harmonic '
                   'analysis when every drive shares it.',
              tip='Frequency of the sine excitation (the fundamental of a sum of sines).'),
        Param('phase', 'float', 0.0, label='Phase', unit='deg', visible_if=shown(('sine',)),
              help='Of the sine waveform (sine convention: sin(2 pi f t + phase)).',
              tip='Phase of the sine excitation in degrees.'),
        Param('offset', 'float', 0.0, label='DC offset', unit='1', visible_if=shown(_PERIODIC),
              help='Constant added to the periodic part, relative to the amplitude (0.5: the drive swings between '
                   '-0.5 and 1.5 amplitudes for a plain sine). Ramped together with it.',
              tip='Constant part of the excitation, as a fraction of the amplitude.'),
        Param('harmonics', 'str', '1 1 0', label='Harmonics', unit='', parameter_text='braces',
              visible_if=shown(('sum_of_sines',)),
              help="Terms 'order amplitude phase' separated by ';' (e.g. '1 1 0; 3 0.2 90'): order n_k > 0 of the "
                   'fundamental frequency, relative amplitude a_k [1], phase_k [deg]; each also an expression of '
                   'parameters in braces (3 {a3} {phi_3}). Whole orders keep the waveform periodic at 1 / frequency '
                   '(else no harmonic analysis period).',
              tip="Sine terms of the waveform, each as 'harmonic order, relative amplitude, phase in degrees', "
                  "separated by semicolons."),
        Param('waveform_expression', 'str', 'sin(2*pi*50*t)', label='Waveform expression', unit='1',
              parameter_text='expression',
              visible_if=shown(('expression',)),
              help='f(t) as an expression of t [s] and the model parameters, multiplied by the amplitude. Evaluated '
                   'once per drive and step (at the step end of the implicit schemes); must stay finite.',
              tip='Formula of the excitation over time t in seconds; it is multiplied by the amplitude.'),
        Param('ramp_time', 'float', 0.0, label='Ramp time', unit='s', min=0.0,
              visible_if=visible_if,
              help='Smooth start: the waveform is multiplied by sin^2(pi t / (2 ramp_time)) up to ramp_time (0: no '
                   'ramp). A ramp over a few periods damps the DC transient of a sine drive into eddy-current '
                   'regions, so the periodic steady state comes sooner.',
              tip='Time over which the excitation rises smoothly from zero; 0 switches it on at once.'),
    )


def parse_harmonics(text) -> tuple:
    """((order, amplitude, phase deg), ...) of a harmonics text; ValueError with the reason."""
    terms = []
    for part in str(text).split(';'):
        if not part.strip():
            continue
        fields = part.replace(',', ' ').split()
        if len(fields) != 3:
            raise ValueError(f"harmonic term {part.strip()!r}: need 'order amplitude phase'")
        try:
            order, amplitude, phase = (float(value) for value in fields)
        except ValueError as error:
            raise ValueError(f'harmonic term {part.strip()!r}: {error}') from None
        if not (math.isfinite(order) and order > 0.0 and math.isfinite(amplitude) and math.isfinite(phase)):
            raise ValueError(f'harmonic term {part.strip()!r}: order must be > 0 and every value finite')
        terms.append((order, amplitude, phase))
    if not terms:
        raise ValueError('harmonics: no term')
    return tuple(terms)


def feature_harmonics(params, parameters) -> tuple:
    """parse_harmonics of raw feature params at the model's parameters."""
    return parse_harmonics(with_numbers(params.get('harmonics', '1 1 0'), 'braces', parameters))


def _expression_function(parameters, text):
    expression = compile_expression(str(text))
    namespace = dict(parameters)

    def function(time):
        namespace['t'] = time
        return float(expression.evaluate(namespace))
    return function


def waveform_from_values(values, parameters) -> Waveform:
    """The Waveform of a feature's waveform_params values (a feature built before these settings existed reads the
    defaults); parameters: the model parameter values the expression may read."""
    kind = values.get('waveform', 'sine')
    harmonics = parse_harmonics(values.get('harmonics', '1 1 0')) if kind == 'sum_of_sines' else ()
    text = str(values.get('waveform_expression', '')) if kind == 'expression' else ''
    function = _expression_function(parameters, text) if kind == 'expression' else None
    return Waveform(kind, float(values.get('frequency', 50.0)), float(values.get('phase', 0.0)),
                    float(values.get('offset', 0.0)) if kind in _PERIODIC else 0.0, harmonics,
                    float(values.get('ramp_time', 0.0)), function, text)


def waveform_issues(vctx, physics_spec, feature_spec, values) -> list:
    """Errors of a feature's waveform settings: the harmonics text, the expression (names: parameters and t; a
    parameter named t is refused by the model) and a zero frequency of a periodic kind."""
    path = feature_path(physics_spec, feature_spec)
    kind = values.get('waveform', 'sine')
    issues = []
    if kind == 'sum_of_sines':
        try:
            parse_harmonics(values.get('harmonics', ''))
        except ValueError as error:
            issues.append(Issue('error', path, str(error)))
    if kind == 'expression':
        try:
            compile_expression(str(values.get('waveform_expression', ''))).check_names(
                set(vctx.parameters) | {'t'}, 'a waveform expression may use parameters and t')
        except ExpressionError as error:
            issues.append(Issue('error', path, f'waveform_expression: {error_message(error)}'))
    frequency = values.get('frequency')
    if kind in _PERIODIC and isinstance(frequency, float) and frequency == 0.0:
        issues.append(Issue('warning', path, f'{kind} waveform at frequency 0 Hz is constant (offset only for a sine '
                                             'at phase 0)'))
    return issues
