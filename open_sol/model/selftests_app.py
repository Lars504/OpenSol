"""Self-tests of the app builder (ModelSpec.app, model.app / app_outputs): CPU checks of its validation, input values,
run spec, page grid, renames and JSON round trip, and one 1D heat slab run at an app input value whose outputs
(derived value with its reference, field image) are collected from the live session."""
import math

from .schema import STATIONARY_STUDY, SelfTestCase
from .selftest_helpers import SubChecks
from .spec import (AppInputSpec, AppOutputSpec, AppSpec, DerivedValueSpec, DomainSpec, FeatureSpec, MaterialSpec,
                   MeshSpec, ModelSpec, ParameterSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec, SweepSpec)

_LENGTH = 1e-3               # m, the 1D slab: x_lo insulated, x_hi held at _T_FACE
_CELL = 1e-5                 # m, uniform cells (100)
_T_FACE = 300.0              # K
_Q_RUN = 2e8                 # W/m^3, the app input value of the run case
# max T_rise = Q L^2 / (2 k) holds exactly on the cell-centred chain (selftests_estimation); float32 T ~1e-6
_RUN_TOLERANCE = 1e-4
_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def _app_spec():
    """Stationary 1D heat slab (cpu) with an app: inputs Q_heat in [1e7, 1e9] and k_fit in [0.5, 5]; outputs the
    derived max rise (reference Q L^2 / (2 k)) and the T_rise field image."""
    return ModelSpec(
        title='Self-test: app over a 1D heat slab',
        parameters=[ParameterSpec('k_fit', 1.0), ParameterSpec('Q_heat', 1e8), ParameterSpec('L_slab', _LENGTH)],
        domain=DomainSpec(size_x='L_slab', size_y=None),
        materials=[MaterialSpec('solid', properties={'k': 'k_fit'}, selection=['all'])],
        physics=[PhysicsSpec('heat', 'heat', settings={'geometry': 'planar', 'T0': _T_FACE}, features=[
            FeatureSpec('source', 'heat_source', ['all'], {'Q': 'Q_heat'}),
            FeatureSpec('sink', 'temperature', ['x_hi'], {'temperature': _T_FACE})])],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('rise_max', 'T_rise', [], 'max',
                                         reference='Q_heat*L_slab**2/(2*k_fit)')],
        app=AppSpec(title='Slab heater', inputs=[
            AppInputSpec('Q_heat', label='Heat density', min=1e7, max=1e9, unit='W/m^3'),
            AppInputSpec('k_fit', label='Conductivity', min=0.5, max=5.0, step=0.1, unit='W/(m K)')],
            outputs=[AppOutputSpec('rise', 'value', 'rise_max', unit='K'),
                     AppOutputSpec('temperature', 'field', 'heat.T_rise', label='Temperature rise')]))


def _check_parts(_results):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    from .app import app_grid, app_issues, app_run_spec, app_values, input_step, require_app
    from .schema import get_registry
    from .validate import validate
    checks = SubChecks()
    add = checks.add
    registry = get_registry()

    def app_errors(model):
        return [issue.message for issue in validate(model, registry)
                if issue.level == 'error' and tuple(issue.path) == ('app',)]
    good = _app_spec()
    add('valid_no_errors', not app_errors(good), app_errors(good))
    refusals = {
        'unknown_parameter': (lambda model: setattr(model.app.inputs[0], 'parameter', 'nope'), 'no parameter'),
        'duplicate_input': (lambda model: setattr(model.app.inputs[1], 'parameter', 'Q_heat'), 'already an input'),
        'min_not_below_max': (lambda model: setattr(model.app.inputs[0], 'min', 2e9), 'must be below max'),
        'step_not_positive': (lambda model: setattr(model.app.inputs[1], 'step', 0.0), 'step must be > 0'),
        'bound_not_number': (lambda model: setattr(model.app.inputs[1], 'max', '5'), 'finite number or null'),
        'unknown_derived': (lambda model: setattr(model.app.outputs[0], 'source', 'nope'), 'no derived value'),
        'unknown_component': (lambda model: setattr(model.app.outputs[1], 'source', 'heat.nope'),
                              'no output field'),
        'unknown_physics': (lambda model: setattr(model.app.outputs[1], 'source', 'nope.T_rise'), 'of a physics'),
        'unknown_kind': (lambda model: setattr(model.app.outputs[1], 'kind', 'movie'), 'must be one of'),
        'duplicate_output': (lambda model: setattr(model.app.outputs[1], 'name', 'rise'), 'already used'),
        'output_name': (lambda model: setattr(model.app.outputs[1], 'name', '2nd'), 'must be an identifier'),
        'curve_without_result': (lambda model: model.app.outputs.append(AppOutputSpec('q', 'curve', 'heat.source')),
                                 'produces no result'),
        'unknown_derived_curve': (lambda model: model.app.outputs.append(AppOutputSpec('q', 'curve', 'nope')),
                                  'no derived curve'),
    }
    for name, (change, text) in refusals.items():
        model = good.copy()
        change(model)
        messages = app_errors(model)
        add(f'refuses_{name}', any(text in message for message in messages), messages)
    plain = ModelSpec()
    add('no_app_no_issues', app_issues(plain, registry, {}) == [])
    checks.add_raises('no_app_raises', lambda: require_app(plain))

    # input values: defaults, expressions of the parameters, range and name checks
    add('defaults', app_values(good) == {'Q_heat': 1e8, 'k_fit': 1.0}, app_values(good))
    add('expression_value', math.isclose(app_values(good, {'Q_heat': '2*Q_heat'})['Q_heat'], 2e8))
    checks.add_raises('out_of_range', lambda: app_values(good, {'k_fit': 10.0}))
    checks.add_raises('not_an_input', lambda: app_values(good, {'L_slab': 1e-3}))
    checks.add_raises('not_finite', lambda: app_values(good, {'Q_heat': 'log(0)'}))
    add('step_default', math.isclose(input_step(good.app.inputs[0], 1e8), (1e9 - 1e7) / 100.0)
        and input_step(good.app.inputs[1], 1.0) == 0.1)

    # run spec: the input parameters become numbers, the sweep goes, the model is unchanged
    swept = good.copy()
    swept.study.sweep = SweepSpec('k_fit', [1.0, 2.0])
    run = app_run_spec(swept, {'k_fit': 2.5})
    add('run_spec', run.parameter('k_fit').expression == 2.5 and run.parameter('Q_heat').expression == 1e8
        and run.study.sweep is None and swept.study.sweep is not None and swept.parameter('k_fit').expression == 1.0)

    # page grid: the last input varies fastest; size limit; both bounds needed
    axes, runs = app_grid(good, 3)
    add('grid', axes == {'Q_heat': [1e7, 5.05e8, 1e9], 'k_fit': [0.5, 2.75, 5.0]} and len(runs) == 9
        and runs[1] == {'Q_heat': 1e7, 'k_fit': 2.75}, axes)
    checks.add_raises('grid_too_large', lambda: app_grid(good, 9))
    unbounded = good.copy()
    unbounded.app.inputs[0].max = None
    checks.add_raises('grid_needs_bounds', lambda: app_grid(unbounded, 3))

    # JSON round trip and renames
    loaded = ModelSpec.from_dict(good.to_dict())
    add('round_trip', loaded.app == good.app and ModelSpec.from_dict(plain.to_dict()).app is None)
    renamed = good.copy()
    renamed.rename_parameter('Q_heat', 'Q_source', registry)
    renamed.rename_derived_value('rise_max', 'peak_rise')
    renamed.rename_physics('heat', 'thermal', registry)
    add('renames', renamed.app.inputs[0].parameter == 'Q_source' and renamed.app.outputs[0].source == 'peak_rise'
        and renamed.app.outputs[1].source == 'thermal.T_rise' and not app_errors(renamed), app_errors(renamed))
    return checks.result()


def _run_specs():
    from .app import app_run_spec
    return {'app': app_run_spec(_app_spec(), {'Q_heat': _Q_RUN})}


def _check_run(results):
    """The app outputs of the live session: rise vs Q L^2 / (2 k) at the app value, its reference, a PNG image."""
    import tempfile
    from pathlib import Path

    from .app_outputs import collect_app_outputs
    checks = SubChecks()
    expected = _Q_RUN * _LENGTH ** 2 / 2.0
    with tempfile.TemporaryDirectory(prefix='open_sol_app_selftest_') as directory:
        collected = collect_app_outputs(results['app'].session, directory)
        entry = collected['values'].get('rise') or {}
        checks.add_relative('rise', entry.get('value', math.nan), expected, _RUN_TOLERANCE)
        checks.add_relative('reference', entry.get('reference') or math.nan, expected, 1e-12)
        image = collected['images'].get('temperature')
        png = Path(image['path']).read_bytes()[:8] if image is not None else b''
        checks.add('field_image', png == _PNG_SIGNATURE, image)
        checks.add('no_errors', not collected['errors'], collected['errors'])
        checks.add('parameters', math.isclose(collected['parameters'].get('Q_heat', math.nan), _Q_RUN))
    return checks.result()


APP_SELFTEST_CASES = (
    SelfTestCase(
        name='app_parts',
        label='App builder: validation, input values, run spec, page grid, renames',
        description='CPU checks of ModelSpec.app (no model run): validation refusals (unknown or duplicate input '
                    'parameter, min >= max, step <= 0, a non-numeric bound, unknown derived value, output field, '
                    'physics or kind, duplicate or non-identifier output name, a curve of a feature without result, '
                    'an unknown derived curve) and none for a valid app; input defaults, an expression value, the '
                    'range / name / finiteness refusals and the default step; the run spec (numbers in, sweep out, '
                    'model unchanged); the page grid order and its size and bounds refusals; the JSON round trip and '
                    'parameter / derived value / physics renames. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_parts),
    SelfTestCase(
        name='app_heat_slab_run',
        label='App builder: one app run of a 1D heat slab and its collected outputs',
        description='A stationary 1D heat slab (cpu, x_hi held, x_lo insulated, uniform Q) run through '
                    'model.app.app_run_spec at the app input Q_heat = 2e8 W/m^3 (default 1e8); '
                    'model.app_outputs.collect_app_outputs on the live session gives the value output max T_rise '
                    'against Q L^2 / (2 k) = 100 K (exact on the cell-centred chain; tolerance 1e-4 for float32), its '
                    'reference (the same expression, 1e-12), a PNG field image of T_rise and no output errors.',
        specs=_run_specs,
        check=_check_run,
        backends=('cpu',)),
)
