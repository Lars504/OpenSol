"""Result settings forms of the browser GUI (web.forms_schema's protocol, web.forms_core): the Result settings root,
the derived values / analytic curves / derived curves roots, derived plots, the derived value, analytic curve and
derived curve forms and the Results node (mirrors gui.result_settings_form; texts, rules and edits from
app_state.result_settings)."""
from functools import partial

from ..app_state.form_text import curve_inputs_text, parse_curve_inputs
from ..app_state.mesh_texts import mesh_color
from ..app_state.result_settings import (
    ANALYTIC_CURVES_INTRO, COMPUTED_RESULTS_INTRO, CURVE_FIELD_TIP, CURVE_INTERFACE_TIP, CURVE_PROJECTION_CHOICES,
    CURVE_PROJECTION_TIP, CURVE_SAMPLING_CHOICES, CURVE_SAMPLING_TIP, CURVE_TARGET_TIP, DERIVED_CURVE_INPUTS_TIP,
    DERIVED_CURVE_PARAMS, DERIVED_CURVE_REFERENCE, DERIVED_CURVE_TOLERANCE, DERIVED_CURVES_INTRO,
    DERIVED_EVALUATION_MESH_TEXT, DERIVED_INTERFACE_TIP, DERIVED_POINT_TIP, DERIVED_SELECTION_TITLE,
    DERIVED_SOURCE_TIP, DERIVED_VALUES_INTRO, RESULTS_INTRO, ROOT_ADDERS, curve_attribute_edit, curve_form,
    curve_target_edit, curve_values, derived_attribute_edit, derived_curve_attribute_edit, derived_curve_hint,
    derived_curve_names, derived_curve_reference_values, derived_curve_values, derived_form, derived_interface_edit,
    derived_plot_text, derived_source_edit, derived_values)
from ..app_state.tree import RESULT_SETTING_ADDERS, RESULT_SETTINGS_TIPS
from ..model.analytic import CURVE_FUNCTION_ARITY, DERIVED_CURVE_VARIABLES
from ..model.expressions import error_message
from .forms_core import choice_field, selection_field

_ROOT_INTROS = {'derived_values': DERIVED_VALUES_INTRO, 'analytic_curves': ANALYTIC_CURVES_INTRO,
                'derived_curves': DERIVED_CURVES_INTRO}


def _op(operation, label):
    def apply(_value):
        try:
            operation()
        except (ValueError, KeyError) as exc:
            raise type(exc)(f'{label}: {error_message(exc)}') from None
        return True
    return apply


def _adders(form, fields, kinds):
    for kind in kinds:
        label, method = RESULT_SETTING_ADDERS[kind]
        form.button(fields, f'add.{kind}', label, _op(getattr(form.document, method), label),
                    tip=RESULT_SETTINGS_TIPS[kind])


def _build_results_root(form):
    form.summary = RESULTS_INTRO
    _adders(form, form.section(), RESULT_SETTING_ADDERS)


def _build_group_root(form):
    head = form.path[0]
    form.summary = _ROOT_INTROS[head]
    _adders(form, form.section(), ROOT_ADDERS[head])


def _build_derived_plot(form):
    plot = form.path[1]
    fields = form.section()
    form.name_field(fields)
    form.note(fields, 'members', derived_plot_text(form.spec, plot))
    label = 'Add derived curve to this plot'
    form.button(fields, 'add', label, _op(partial(form.document.add_derived_curve, plot), label),
                tip=RESULT_SETTINGS_TIPS['derived_curve_to_plot'])


def _build_computed_results(form):
    form.summary = COMPUTED_RESULTS_INTRO
    form.button(form.section(), 'show', 'Show results', lambda _value: True, action='show_results')


def _commit(form, apply, label):
    return form.mutate('results', apply, label)


def _build_derived(form):
    spec = form.spec
    name = form.path[1]
    derived = spec.derived_value(name)
    described = derived_form(form.document, name)
    fields = form.section()
    form.name_field(fields)

    def set_attribute(attribute):
        return lambda value: _commit(form, derived_attribute_edit(name, attribute, value), f'Set {name} {attribute}')
    form.add(fields, choice_field('source', 'Source', described['source_entries'], derived.source,
                                  DERIVED_SOURCE_TIP),
             lambda source: _commit(form, derived_source_edit(name, source), f'Set {name} source'))
    if described['interface_entries'] is not None:
        form.add(fields, choice_field('interface', 'Interface', described['interface_entries'],
                                      described['interface'], DERIVED_INTERFACE_TIP),
                 lambda interface: _commit(form, derived_interface_edit(name, interface), f'Set {name} interface'))
    if described['point_entries'] is not None:
        form.add(fields, choice_field('point', 'Point', described['point_entries'], derived.point,
                                      DERIVED_POINT_TIP), set_attribute('point'))
    values = form.section('Value', described['hint'])
    stored = derived_values(spec, name)   # every attribute, also those this source type does not show (Qt: ignored)
    form.param_fields(values, described['params'], stored,
                      form.context(expression_names=described['expression_names']), 'value.', set_attribute,
                      declared=stored)
    if described['earlier']:
        form.note(values, 'earlier', described['earlier'])
    mesh_name = described['evaluation_mesh']
    if mesh_name is not None:
        form.note(values, 'evaluation_mesh', f"Mesh '{mesh_name}': {DERIVED_EVALUATION_MESH_TEXT}",
                  swatch=mesh_color(spec, mesh_name))
    if described['selection_shown']:
        form.add(form.section(DERIVED_SELECTION_TITLE),
                 selection_field(spec, 'selection', 'Domains', 'domain', derived.selection), set_attribute('selection'))


def _build_curve(form):
    spec = form.spec
    name = form.path[1]
    curve = spec.analytic_curve(name)
    described = curve_form(form.document, name)
    fields = form.section()
    form.name_field(fields)

    def set_attribute(attribute):
        return lambda value: _commit(form, curve_attribute_edit(name, attribute, value), f'Set {name} {attribute}')
    form.add(fields, choice_field('target', 'Target', described['target_entries'], curve.target, CURVE_TARGET_TIP),
             lambda target: _commit(form, curve_target_edit(form.document, name, target), f'Set {name} target'))
    if described['field_entries'] is not None:
        form.add(fields, choice_field('field', 'Field', described['field_entries'], curve.field, CURVE_FIELD_TIP),
                 set_attribute('field'))
    if described['sampling_shown']:
        form.add(fields, choice_field('sampling', 'Sampling', CURVE_SAMPLING_CHOICES, curve.sampling,
                                      CURVE_SAMPLING_TIP), set_attribute('sampling'))
    if described['interface_entries'] is not None:
        form.add(fields, choice_field('interface', 'Interface', described['interface_entries'], curve.interface,
                                      CURVE_INTERFACE_TIP), set_attribute('interface'))
        form.add(fields, choice_field('projection', 'Projection', CURVE_PROJECTION_CHOICES, curve.projection,
                                      CURVE_PROJECTION_TIP), set_attribute('projection'))
    stored = curve_values(spec, name)   # every attribute, also those this target does not show (Qt: ignored)
    form.param_fields(form.section('Curve', described['hint']), described['params'], stored,
                      form.context(expression_names=described['expression_names']), 'curve.', set_attribute,
                      declared=stored)


def _build_derived_curve(form):
    spec = form.spec
    name = form.path[1]
    curve = spec.derived_curve(name)
    fields = form.section()
    form.name_field(fields)

    def set_attribute(attribute):
        return lambda value: _commit(form, derived_curve_attribute_edit(name, attribute, value),
                                     f'Set {name} {attribute}')
    text = curve_inputs_text(curve.inputs)
    form.add(fields, {'key': 'inputs', 'label': 'Inputs', 'kind': 'table', 'value': None, 'text': text,
                      'placeholder': 'power = em.flux1:power', 'tip': DERIVED_CURVE_INPUTS_TIP,
                      'issue': parse_curve_inputs(text)[1]},
             set_attribute('inputs'), parse=_strict_inputs)
    # gradient / cumtrapz: derived-curve expressions only
    form.param_fields(form.section('Curve'), DERIVED_CURVE_PARAMS, derived_curve_values(spec, name),
                      form.context(expression_names=derived_curve_names(spec, name), functions=CURVE_FUNCTION_ARITY),
                      'curve.', set_attribute)
    reference = form.section('Reference', derived_curve_hint(form.document))
    form.param_fields(reference, (DERIVED_CURVE_REFERENCE, DERIVED_CURVE_TOLERANCE),
                      derived_curve_reference_values(spec, name),
                      form.context(expression_names=frozenset(DERIVED_CURVE_VARIABLES)), 'reference.', set_attribute)


def _strict_inputs(text):
    inputs, problem = parse_curve_inputs(text)
    if problem is not None:
        raise ValueError(problem)
    return inputs


BUILDERS = {'results': _build_results_root, 'derived_values': _build_group_root, 'analytic_curves': _build_group_root,
            'derived_curves': _build_group_root, 'derived_plot': _build_derived_plot,
            'computed_results': _build_computed_results, 'derived': _build_derived, 'curve': _build_curve,
            'derived_curve': _build_derived_curve}
