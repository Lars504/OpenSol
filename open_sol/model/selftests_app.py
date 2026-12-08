"""Self-tests of the app builder (ModelSpec.app, model.app / app_layout / app_outputs): CPU checks of its validation,
input values, run spec, page grid, renames and JSON round trip, of the layout tree, input controls, layout edits and
the laid-out HTML page, and one 1D heat slab run at an app input value whose outputs (derived value with its
reference, field image) are collected from the live session."""
import copy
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


# Layout of _layout_spec in the normal form of model.app_layout.layout_json (the round trip returns it unchanged): every
# container kind, text and markdown; n_fit is left to the default area.
_LAYOUT = [
    {'markdown': '**Slab** heater <b>'},
    {'row': [{'group': 'Source', 'items': [{'input': 'Q_heat'}, {'text': 'a < b & c'}]},
             {'section': 'Material', 'items': [{'input': 'k_fit'}], 'collapsed': True}]},
    {'tabs': [{'title': 'Values', 'items': [{'output': 'rise'}]},
              {'title': 'Fields', 'items': [{'grid': [{'output': 'temperature', 'span': 2}, {'text': 'note'}],
                                             'columns': 2}]}]},
    {'column': [{'input': 'flag'}]},
]


def _layout_spec():
    """_app_spec with a checkbox input flag, a combo input n_fit (choices 1, 2, 3), k_fit as a slider (45 steps) and
    the layout _LAYOUT."""
    model = _app_spec()
    model.parameters += [ParameterSpec('flag', 1.0), ParameterSpec('n_fit', 2.0)]
    model.app.inputs[1].widget = 'slider'
    model.app.inputs += [AppInputSpec('flag', label='Switch', widget='checkbox'),
                         AppInputSpec('n_fit', label='Order', choices=[1.0, 2.0, 3.0],
                                      choice_labels=['one', 'two', 'three'])]
    model.app.layout = copy.deepcopy(_LAYOUT)
    return model


def _nested_groups(depth):
    """Layout of depth groups, one inside the other, around the input flag."""
    item = {'input': 'flag'}
    for level in range(depth):
        item = {'group': f'level {level}', 'items': [item]}
    return [item]


def _check_layout(_results):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    import tempfile
    from pathlib import Path

    from ..app_state.markdown_html import markdown_html
    from ..viz.app_page import write_app_page
    from .app import app_grid, app_issues, app_page_data, app_values
    from .app_layout import (DEFAULT_INPUTS_TITLE, MAX_LAYOUT_DEPTH, TAB, app_layout, edit_layout, input_control,
                             input_widget, layout_json, layout_problems, place_node)
    from .expressions import evaluate_parameters
    from .schema import get_registry
    from .validate import validate
    checks = SubChecks()
    add = checks.add
    registry = get_registry()

    def app_messages(model, level='error'):
        issues = app_issues(model, registry, evaluate_parameters(model.parameters))
        return [issue.message for issue in issues if issue.level == level]
    good = _layout_spec()
    validated = [issue.message for issue in validate(good, registry)
                 if issue.level == 'error' and tuple(issue.path) == ('app',)]
    add('valid_no_errors', not validated, validated)
    add('unplaced_info', any('n_fit' in message and 'default area' in message
                             for message in app_messages(good, 'info')), app_messages(good, 'info'))

    # parse: kinds, flags, the default area; the flat app has no layout
    layout = app_layout(good.app)
    section = layout.items[1].children[1]
    grid = layout.items[2].children[1].children[0]
    add('parse', [node.kind for node in layout.items] == ['markdown', 'row', 'tabs', 'column']
        and section.kind == 'section' and section.collapsed and section.title == 'Material'
        and [tab.kind for tab in layout.items[2].children] == [TAB, TAB]
        and grid.kind == 'grid' and grid.columns == 2 and grid.children[0].span == 2
        and layout.unplaced_inputs == ('n_fit',) and layout.unplaced_outputs == ())
    default = layout.default_items
    add('default_area', len(default) == 1 and default[0].title == DEFAULT_INPUTS_TITLE
        and [(node.kind, node.name) for node in default[0].children] == [('input', 'n_fit')])
    flat = _app_spec()
    add('flat_no_layout', app_layout(flat.app) is None and layout_problems(flat.app) == [])

    # round trips: tree -> JSON (normal form) and the model file
    add('layout_round_trip', layout_json(layout.items) == _LAYOUT, layout_json(layout.items))
    add('spec_round_trip', ModelSpec.from_dict(good.to_dict()).app == good.app)
    renamed = good.copy()
    renamed.rename_parameter('Q_heat', 'Q_source', registry)
    add('rename_parameter', renamed.app.layout[1]['row'][0]['items'][0] == {'input': 'Q_source'}
        and not app_messages(renamed), app_messages(renamed))
    checks.add_raises('layout_not_list_on_load', lambda: ModelSpec.from_dict(
        {**good.to_dict(), 'app': {**good.to_dict()['app'], 'layout': {'input': 'flag'}}}))

    # layout refusals (replacement layouts; the rest unplaced is info only)
    group = {'group': 'G', 'items': [{'input': 'flag'}]}
    refusals = {
        'unknown_input': ([{'input': 'nope'}], 'no app input'),
        'unknown_output': ([{'output': 'nope'}], 'no app output'),
        'duplicate_input': ([{'input': 'flag'}, {'column': [{'input': 'flag'}]}], 'already placed'),
        'duplicate_output': ([{'output': 'rise'}, {'output': 'rise'}], 'already placed'),
        'empty_group': ([{'group': 'G', 'items': []}], 'empty group'),
        'empty_layout': ([], 'empty layout'),
        'empty_tabs': ([{'tabs': []}], 'non-empty list of tabs'),
        'empty_tab': ([{'tabs': [{'title': 'A', 'items': []}]}], 'empty tab'),
        'input_in_grid': ([{'grid': [{'input': 'flag'}]}], 'a grid holds'),
        'group_in_grid': ([{'grid': [group]}], 'a grid holds'),
        'span_outside_grid': ([{'column': [{'input': 'flag', 'span': 2}]}], 'span applies only'),
        'span_too_wide': ([{'grid': [{'output': 'rise', 'span': 3}], 'columns': 2}], 'span must be'),
        'two_kinds': ([{'input': 'flag', 'output': 'rise'}], 'exactly one of'),
        'no_kind': ([{'title': 'x'}], 'exactly one of'),
        'unknown_key': ([{**group, 'color': 'red'}], 'unknown keys'),
        'section_title': ([{'section': ' ', 'items': [{'input': 'flag'}]}], 'needs a title'),
        'tab_title': ([{'tabs': [{'items': [{'input': 'flag'}]}]}], 'a tab needs a title'),
        'grid_columns': ([{'grid': [{'output': 'rise'}], 'columns': 0}], 'grid columns must be'),
        'collapsed_bool': ([{'section': 'S', 'items': [{'input': 'flag'}], 'collapsed': 'yes'}], 'true or false'),
        'empty_text': ([{'text': ''}], 'non-empty text'),
        'too_deep': (_nested_groups(MAX_LAYOUT_DEPTH + 1), 'nest deeper'),
        'not_a_list': ({'input': 'flag'}, 'must be a list'),
    }
    for name, (replacement, text) in refusals.items():
        model = good.copy()
        model.app.layout = replacement
        messages = app_messages(model)
        add(f'refuses_{name}', any(text in message for message in messages), messages)
    add('deep_allowed', not app_messages(_with_layout(good, _nested_groups(MAX_LAYOUT_DEPTH))))
    where = app_messages(_with_layout(good, [{'row': [{'input': 'flag'}, {'input': 'nope'}]}]))
    add('location_in_message', any(message.startswith('app.layout[0].row[1]:') for message in where), where)

    # input controls: automatic and explicit kinds, their refusals
    inputs = {item.parameter: item for item in good.app.inputs}
    add('widget_kinds', {name: input_widget(item) for name, item in inputs.items()}
        == {'Q_heat': 'number', 'k_fit': 'slider', 'flag': 'checkbox', 'n_fit': 'combo'})
    add('slider_steps', input_control(inputs['k_fit'], 1.0).n_steps == 45)
    combo = input_control(inputs['n_fit'], 2.0)
    add('combo_control', combo.values == (1.0, 2.0, 3.0) and combo.labels == ('one', 'two', 'three'))
    widget_refusals = {
        'slider_needs_step': (lambda model: setattr(model.app.inputs[1], 'step', None), 'a slider needs step'),
        'slider_whole_steps': (lambda model: setattr(model.app.inputs[1], 'step', 0.7), 'whole number'),
        'combo_default': (lambda model: setattr(model.app.inputs[3], 'choices', [1.0, 3.0]), 'none of the choices'),
        'combo_choice_range': (lambda model: setattr(model.app.inputs[3], 'max', 2.5), 'outside [min, max]'),
        'combo_repeat': (lambda model: setattr(model.app.inputs[3], 'choices', [2.0, 2.0, 3.0]), 'repeat'),
        'choices_not_combo': (lambda model: setattr(model.app.inputs[3], 'widget', 'number'), 'combo widget only'),
        'labels_count': (lambda model: setattr(model.app.inputs[3], 'choice_labels', ['one']), 'choice_labels for'),
        'checkbox_default': (lambda model: setattr(model.parameter('flag'), 'expression', 0.5), 'default 0 or 1'),
        'checkbox_bounds': (lambda model: setattr(model.app.inputs[2], 'max', 2.0), 'takes max null or 1'),
        'unknown_widget': (lambda model: setattr(model.app.inputs[0], 'widget', 'knob'), 'widget must be one of'),
    }
    for name, (change, text) in widget_refusals.items():
        model = good.copy()
        change(model)
        messages = app_messages(model)
        add(f'refuses_{name}', any(text in message for message in messages), messages)

    # values and the page grid of combo / checkbox inputs
    add('combo_value_snapped', app_values(good, {'n_fit': 2.0 + 1e-12})['n_fit'] == 2.0)
    checks.add_raises('combo_value_refused', lambda: app_values(good, {'n_fit': 2.5}))
    checks.add_raises('checkbox_value_refused', lambda: app_values(good, {'flag': 0.5}))
    axes, runs = app_grid(good, 2)
    add('grid_discrete', axes == {'Q_heat': [1e7, 1e9], 'k_fit': [0.5, 5.0], 'flag': [0.0, 1.0],
                                  'n_fit': [1.0, 2.0, 3.0]} and len(runs) == 24, axes)
    broken = _with_layout(good, [{'input': 'nope'}])
    checks.add_raises('grid_refuses_bad_layout', lambda: app_grid(broken, 2))

    # editor moves, each result re-checked by the parse
    items = layout.items

    def edited(address, operation):
        new_items, new_address = edit_layout(items, address, operation)
        return _with_layout(good, layout_json(new_items)), new_address
    model, address = edited((1,), 'up')
    add('edit_up', address == (0,) and app_layout(model.app).items[0].kind == 'row')
    model, address = edited((3,), 'into')
    moved = app_layout(model.app)
    add('edit_into_tabs', address == (2, 1, 1) and moved.items[2].children[1].children[1].kind == 'column'
        and len(moved.items) == 3)
    model, address = edited((1, 1), 'out')
    add('edit_out', address == (2,) and app_layout(model.app).items[2].kind == 'section')
    model, address = edited((2, 0, 0), 'out')
    add('edit_out_refused_empty_tab', address == (3,) and any('empty tab' in message
                                                              for message in app_messages(model)))
    model, _address = edited((1, 0), 'remove')
    add('edit_remove_group', [node.kind for node in app_layout(model.app).items[1].children]
        == ['input', 'text', 'section'])
    model, _address = edited((1, 0, 0), 'remove')
    add('edit_remove_input', app_layout(model.app).unplaced_inputs == ('Q_heat', 'n_fit'))
    checks.add_raises('edit_into_not_container', lambda: edit_layout(items, (1,), 'into'))
    checks.add_raises('edit_tab_out', lambda: edit_layout(items, (2, 0), 'out'))
    checks.add_raises('edit_top_out', lambda: edit_layout(items, (0,), 'out'))
    placed_items, address = place_node(items, 'input', 'n_fit')
    placed = app_layout(_with_layout(good, layout_json(placed_items)).app)
    add('place', address == (4,) and placed.unplaced_inputs == () and placed.default_items == [])
    add('edit_copies', layout_json(items) == _LAYOUT)

    # HTML page: the layout skeleton (escaped text, safe Markdown, slots), the flat page unchanged
    run = {'status': 'completed', 'message': '', 'values': {'rise': {'value': 1.0, 'reference': 1.0}},
           'images': {}, 'errors': {}}
    page = app_page_data(good, axes, [run] * len(runs), markdown_html)
    flat_axes, flat_runs = app_grid(flat, 2)
    flat_page = app_page_data(flat, flat_axes, [run] * len(flat_runs), markdown_html)
    with tempfile.TemporaryDirectory(prefix='open_sol_app_layout_selftest_') as directory:
        text = Path(write_app_page(Path(directory) / 'layout.html', page)).read_text(encoding='utf-8')
        flat_text = Path(write_app_page(Path(directory) / 'flat.html', flat_page)).read_text(encoding='utf-8')
        missing_slot = copy.deepcopy(page)
        missing_slot['layout'] = missing_slot['layout'][:2]
        checks.add_raises('page_refuses_missing_slot',
                          lambda: write_app_page(Path(directory) / 'bad.html', missing_slot))
    expected = {
        'section_closed': '<details class="section"><summary>Material</summary>',
        'group_legend': '<fieldset class="group"><legend>Source</legend>',
        'tabs': '<button type="button" class="tab-button" role="tab">Fields</button>',
        'grid_columns': 'grid-template-columns: repeat(2, minmax(0, 1fr))',
        'grid_span': '<div class="cell" style="grid-column: span 2"><div class="slot" id="app-output-temperature">',
        'row': '<div class="row">',
        'column': '<div class="column">',
        'input_slot': '<div class="slot" id="app-input-Q_heat"></div>',
        'default_area': f'<legend>{DEFAULT_INPUTS_TITLE}</legend>',
        'default_slot': 'id="app-input-n_fit"',
        'markdown': '<strong>Slab</strong> heater &lt;b&gt;',
        'text_escaped': '<p class="text">a &lt; b &amp; c</p>',
        'combo_data': '"widget":"combo","labels":["one","two","three"]',
    }
    for name, fragment in expected.items():
        add(f'html_{name}', fragment in text)
    add('html_no_flat_table', '<table id="values">' not in text and '<!--__APP_BODY__-->' not in text)
    add('html_flat', '<table id="values">' in flat_text and '<div id="inputs"></div>' in flat_text
        and 'id="layout"' not in flat_text and '"layout"' not in flat_text)
    return checks.result()


def _with_layout(model, layout):
    """Copy of model with app.layout = layout."""
    changed = model.copy()
    changed.app.layout = layout
    return changed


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
        name='app_layout',
        label='App builder: layout tree, input controls, layout edits and the laid-out HTML page',
        description='CPU checks of AppSpec.layout and the input controls (model.app_layout; no model run) on the '
                    'heat slab app with a slider, a checkbox and a combo input: the parse of a layout using every '
                    'item kind (markdown, row, group, text, collapsed section, tabs, grid with a span, column), the '
                    'default area of the unplaced input with its info issue, the flat app without layout, the '
                    'round trips layout tree -> JSON and model file; refusals of unknown, duplicate and misplaced '
                    'items, empty containers, layout and tabs, wrong keys, titles, columns, spans, nesting depth and '
                    'the location in the message; automatic and explicit widget kinds, slider steps, combo choices '
                    'and labels and their refusals; combo / checkbox values and their page grid; editor moves (up, '
                    'into tabs, out, out leaving an empty tab refused by the re-parse, remove, place) on a copy; '
                    'the laid-out HTML page (escaped text, safe Markdown, slots, the default area, grid spans, '
                    'tabs, sections, combo data), its refusal of a missing slot and the flat page unchanged. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_layout),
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
