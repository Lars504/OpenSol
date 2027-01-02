"""Self-test of the solve flow's teaching content (no model run, no GPU): the gate the content of core.solve_method
TERMS, the physics' SolveMethod / MethodStep teaching fields (equation, symbols, diagram) and app_state.flow_diagrams
pass. Checks:
- app_state.math_markup on small cases: a fraction, sub / superscripts, aligned rows, escaping, the plain text, and
  the refusal of an unknown command / a missing argument (ValueError naming the token and the equation);
- every TERMS equation renders as MathML and plain text;
- every registered diagram renders without params / context and with a tensor and an element context, and meets the
  contract (one well-formed <svg>, viewBox <= 360 x 220, no width / height, no script or external reference, text
  >= 10 units);
- one example per kind of model (physics types, study, mesh kind, solver settings: _representatives) builds its solve
  flow from the estimates, and every equation, symbol and diagram reachable from it (model-level boxes, each physics'
  governing equations, each step of its solve method, with the box's diagram context) renders; the reading path
  (app_state.flow_story.story, a card for every box, the running map of every progress stage), every box's
  details (flow_view.step_html) and the running boxes of each progress stage the flow runs build;
- every progress stage name of the study modules (model/study*.py) maps to a solve flow stage
  (flow_story.PROGRESS_STAGES), whose title the flow builder makes.
A failure names the example, physics, step and field ('heat/cooling_fin.json · heat · iterate · equation: ...').
error = number of failed sub-checks, tolerance 0; registered by study.register."""
import json
import re
import xml.etree.ElementTree as ElementTree
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, no_runs
from .spec import SolverDefaultsSpec

_PACKAGE = Path(__file__).resolve().parents[1]
_EXAMPLES = _PACKAGE.parent / 'examples'
_MAX_ERRORS = 40          # errors listed per sub-check (the count is complete)
_VIEWBOX = re.compile(r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"')
_FONT_SIZE = re.compile(r'font-size="([0-9.]+)"')
_STAGE_CONSTANT = re.compile(r"^\w*STAGE\s*=\s*'([^']+)'", re.M)   # _MODE_STAGE and public QUANTUM_STAGE alike
_STAGE_LITERAL = re.compile(r"_StageProgress\(emit, \[\s*'([^']+)'\s*\]\)|stages=\('([^']+)',\)")
_TENSOR_CONTEXT = {'dimension': 2, 'mesh_kind': 'tensor', 'nx': 100, 'ny': 40, 'dx': 1e-8, 'dy': 1e-8,
                   'x_widths': (2e-8,) * 4 + (1e-8,) * 12, 'padding_x': 4, 'cells': 4000, 'dt': 2e-17,
                   'backend': 'gpu', 'study': 'time_dependent', 'duration': 1e-13, 'steps': 5000, 'tolerance': 1e-8,
                   'residuals': (1.0, 0.1, 0.004, 1e-5, 3e-9)}
_MEASURED_CONTEXT = {**{key: value for key, value in _TENSOR_CONTEXT.items() if key != 'residuals'},
                     'measured_steps': 4900, 'measured_iterations': 580.0, 'estimated_solves': 10.0}
_ELEMENT_CONTEXT = {'dimension': 3, 'mesh_kind': 'tetrahedra', 'cells': 12000, 'elements': 12000, 'nodes': 2500,
                    'edges': 15000, 'faces': 26000, 'h_min': 1e-7, 'h_max': 4e-7, 'backend': 'cpu',
                    'study': 'eigenfrequency', 'wanted': 6, 'frequencies': 3}


class _Errors(list):
    def at(self, where, error):
        self.append(f'{where}: {error}')

    def record(self, add, name, **details):
        add(name, not self, count=len(self), errors=self[:_MAX_ERRORS], **details)


# ---- math_markup ----------------------------------------------------------------------------------------------------

def _math_markup_checks(add):
    from ..app_state.math_markup import check, tex_to_mathml, tex_to_plain
    add('mathml_fraction', tex_to_mathml(r'\frac{a}{b}') ==
        '<math display="block" displaystyle="true"><mfrac><mi>a</mi><mi>b</mi></mfrac></math>')
    add('mathml_scripts', '<msub><mi>x</mi><mrow><mi>k</mi><mo>+</mo><mn>1</mn></mrow></msub>'
        in tex_to_mathml('x_{k+1}') and '<msubsup><mi>u</mi><mi>i</mi>' in tex_to_mathml('u^{n+1}_i'))
    aligned = tex_to_mathml(r'a &= b \\ c &= d')
    add('mathml_aligned_rows', aligned.startswith('<span class="math-aligned"') and aligned.count('<math') == 4
        and 'text-align:right' in aligned and 'text-align:left' in aligned)
    add('mathml_escaped', '<mtext>a&lt;b &amp; c</mtext>' in tex_to_mathml(r'\text{a<b & c}'))
    add('mathml_text_edge_space', '<mtext>of </mtext>' in tex_to_mathml(r'\text{of } A'))
    plain = {'x_{k+1}': 'xₖ₊₁', r'\frac{a}{b}': 'a/b', r'a &= b \\ c &= d': 'a = b\nc = d', r'\sqrt{x}': '√x'}
    add('plain_text', all(tex_to_plain(tex) == text for tex, text in plain.items()),
        {tex: tex_to_plain(tex) for tex in plain})
    refusals = {}
    for tex, token in ((r'\foo x', r"'\foo'"), (r'\frac{a}', 'missing argument'), ('x^', 'missing argument')):
        try:
            check(tex)
            refusals[tex] = 'accepted'
        except ValueError as error:
            refusals[tex] = 'ok' if token in str(error) and repr(tex) in str(error) else str(error)
    add('refuses_unknown', all(value == 'ok' for value in refusals.values()), refusals)


def _equation_errors(errors, where, tex, symbols=()):
    from ..app_state.math_markup import tex_to_mathml, tex_to_plain
    if tex:
        try:
            tex_to_mathml(tex)
            tex_to_plain(tex)
        except Exception as error:   # noqa: BLE001 - every failure is reported, named
            errors.at(f'{where} · equation', error)
    for symbol, meaning in symbols:
        try:
            tex_to_mathml(symbol, display=False)
            if not meaning:
                raise ValueError('no meaning')
        except Exception as error:   # noqa: BLE001
            errors.at(f'{where} · symbol {symbol!r}', error)


def _terms_checks(add):
    from ..core.solve_method import TERMS
    errors = _Errors()
    for key, term in TERMS.items():
        if not term.text:
            errors.at(f'TERMS[{key!r}] · text', 'empty')
        _equation_errors(errors, f'TERMS[{key!r}]', term.equation)
    errors.record(add, 'terms_equations', terms=len(TERMS))


# ---- diagrams -------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=4096)   # most examples draw the same pictures
def svg_contract(svg) -> str:
    """'' when the SVG meets the app_state.flow_diagrams contract, else what it breaks."""
    root_tag = svg[:svg.find('>') + 1]
    match = _VIEWBOX.search(root_tag)
    if not match:
        return 'no viewBox="0 0 W H" on the <svg> element'
    width, height = float(match.group(1)), float(match.group(2))
    if width > 360 or height > 220:
        return f'viewBox {width:g} x {height:g} larger than 360 x 220'
    if re.search(r'\s(width|height)=', root_tag):
        return '<svg> with width / height attributes'
    lowered = svg.lower().replace('xmlns="http://www.w3.org/2000/svg"', '')
    for word in ('<script', 'href', 'http:', 'https:', 'url(', ' on'):
        if word == ' on':
            if re.search(r'\son[a-z]+=', lowered):
                return 'an event attribute'
        elif word in lowered:
            return f"'{word}' in the picture"
    small = [float(size) for size in _FONT_SIZE.findall(svg) if float(size) < 10]
    if small:
        return f'text smaller than 10 units ({min(small):g})'
    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError as error:
        return f'not well-formed: {error}'
    return ''


def _diagram_errors(errors, where, spec, context):
    from ..app_state.flow_diagrams import render
    if not spec:
        return
    try:
        broken = svg_contract(render(spec, context))
        if broken:
            errors.at(f'{where} · diagram {spec!r}', broken)
    except Exception as error:   # noqa: BLE001
        errors.at(f'{where} · diagram {spec!r}', error)


def _diagram_checks(add):
    from ..app_state.flow_diagrams import diagrams, render
    errors = _Errors()
    names = diagrams()
    for name in names:
        for label, context in (('no context', {}), ('tensor context', _TENSOR_CONTEXT),
                               ('measured context', _MEASURED_CONTEXT), ('element context', _ELEMENT_CONTEXT)):
            _diagram_errors(errors, f'registry · {label}', name, context)
        try:
            if render(name, _TENSOR_CONTEXT) != render(name, _TENSOR_CONTEXT):
                errors.at(f'registry · {name}', 'not deterministic')
        except Exception:   # noqa: BLE001 - reported above
            pass
    try:
        render('no_such_diagram')
        errors.at('registry', "an unknown diagram 'no_such_diagram' is accepted")
    except ValueError:
        pass
    errors.record(add, 'diagram_contract', diagrams=len(names))


# ---- example flows --------------------------------------------------------------------------------------------------

def _signature(data) -> str:
    """What decides the solve flow content of an example: physics types and solver settings, study type, mesh kinds,
    dimensions, the solver defaults that differ from SolverDefaultsSpec's."""
    meshes = data.get('meshes') or ([data['mesh']] if isinstance(data.get('mesh'), dict) else [])
    defaults = asdict(SolverDefaultsSpec())
    solver_defaults = {name: value for name, value in data.get('solver_defaults', {}).items()
                       if name not in defaults or value != defaults[name]}
    return json.dumps([sorted(str(physics.get('type')) for physics in data.get('physics', [])),
                       sorted(json.dumps(physics.get('solvers', {}), sort_keys=True)
                              for physics in data.get('physics', [])),
                       (data.get('study') or {}).get('type'), sorted(str(mesh.get('kind')) for mesh in meshes),
                       data.get('dimensions'),
                       sorted(json.dumps(solver, sort_keys=True) for solver in data.get('solvers', [])),
                       solver_defaults], sort_keys=True)


def _representatives() -> list:
    """The first example (sorted paths) of each _signature."""
    from ..app_state.examples import model_files
    chosen = {}
    for path in model_files():
        signature = _signature(json.loads(path.read_text(encoding='utf-8')))
        chosen.setdefault(signature, path)
    return sorted(chosen.values())


def _flow_errors(errors, name, flow, stage_names):
    from ..app_state.flow_story import BUILD, STUDY, running_boxes, stage_targets, story
    from ..app_state.flow_view import step_html
    for step in flow.steps:
        where = f'{name} · {step.key}'
        context = flow.context_of(step.key)
        _equation_errors(errors, where, step.equation, step.symbols)
        _diagram_errors(errors, where, step.diagram, context)
    for method in flow.methods:
        context = flow.context_of(f'physics:{method.physics}')
        _equation_errors(errors, f'{name} · {method.physics} · governing', method.equation, method.symbols)
        _diagram_errors(errors, f'{name} · {method.physics} · governing', method.diagram, context)
        for flow_step in method.steps:
            step = flow_step.step
            where = f'{name} · {method.physics} · {step.key} ({step.title})'
            _equation_errors(errors, where, step.equation, step.symbols)
            _diagram_errors(errors, where, step.diagram, flow.context_of(flow_step.box))
    for step in flow.steps:
        try:
            step_html(flow, step)
        except Exception as error:   # noqa: BLE001
            errors.at(f'{name} · {step.key} · details (flow_view.step_html)', error)
    keys = {step.key for step in flow.steps}
    try:
        told = story(flow)
        cardless = sorted(keys - set(told['box_cards']))
        if cardless:
            errors.at(f'{name} · reading path (flow_story.story)', f'boxes without a card: {cardless}')
        running = told['running']
        for label, entry in [('build', running['build']), ('study', running['study']),
                             *running['stages'].items()]:
            # a stage no box works in (FlowStage.at_work empty: quantum noise algebra, snapshots) has the banner only
            boxless = label not in ('build', 'study') and not entry['keys']
            if ((not entry['keys'] and not boxless) or not set(entry['keys']) <= keys
                    or (entry['keys'] and not entry['cards'])
                    or not set(entry['cards']) <= set(told['numbers']) or not entry['text']):
                errors.at(f'{name} · reading path running map {label!r}', entry)
    except Exception as error:   # noqa: BLE001
        errors.at(f'{name} · reading path (flow_story.story)', error)
    titles = {flow_stage.title for flow_stage in flow.stages}
    boxless = {flow_stage.title for flow_stage in flow.stages if not flow_stage.at_work and not flow_stage.boxes}
    for stage in ['Building', *stage_names]:
        try:   # an unknown stage: counted here (and by _stage_checks), not an error of the whole selftest
            targets = set(stage_targets(stage))
        except ValueError as error:
            errors.at(f'{name} · running stage {stage!r}', error)
            continue
        if not targets & {BUILD, STUDY} and not targets & titles:
            continue   # a stage this flow does not run
        try:
            running, text = running_boxes(flow, 'build' if BUILD in targets else 'study', stage)
            if (not running and not targets & boxless) or not set(running) <= keys or not text:
                raise ValueError(f'running boxes {running} / text {text!r}')
        except Exception as error:   # noqa: BLE001
            errors.at(f'{name} · running stage {stage!r}', error)


def _example_checks(add, stage_names):
    from ..io.model_io import load_model
    from ..app_state.document import ModelDocument
    from ..app_state.flow_view import document_flow
    from .schema import get_registry
    registry = get_registry()
    examples = _representatives()
    errors = _Errors()
    for path in examples:
        name = str(path.relative_to(_EXAMPLES))
        try:
            flow = document_flow(ModelDocument(registry, load_model(str(path))))
        except Exception as error:   # noqa: BLE001
            errors.at(f'{name} · solve flow', error)
            continue
        _flow_errors(errors, name, flow, stage_names)
    errors.record(add, 'example_flows', examples=len(examples))
    _band_diagram_checks(add, stage_names, registry)


def _band_diagram_checks(add, stage_names, registry):
    """The flow of a bloch_bands model (no example has the feature): as an example's, with the stage 'Band diagram' at
    its boxes and every estimate item of the physics in a step of its solve method."""
    from ..app_state.document import ModelDocument
    from ..app_state.flow_story import running_boxes
    from ..app_state.flow_view import document_flow
    from ..physics.em.selftests_bloch import bands_feature_spec
    errors, name = _Errors(), 'bloch_bands'
    flow = document_flow(ModelDocument(registry, bands_feature_spec()))
    _flow_errors(errors, name, flow, stage_names)
    if not running_boxes(flow, 'study', 'Band diagram')[0]:
        errors.at(f"{name} · running stage 'Band diagram'", 'no box at work')
    for method in flow.methods:
        for _box, entry in method.stepless_memory + method.unclaimed_time:
            errors.at(f'{name} · {method.physics}', f"'{entry.label}' is in no step of the solve method")
    errors.record(add, 'band_diagram_flow')


# ---- progress stages ------------------------------------------------------------------------------------------------

def progress_stage_names() -> list:
    """The progress stage names of the study modules (their _*STAGE constants and literal stage lists)."""
    names = []
    for path in sorted((_PACKAGE / 'model').glob('study*.py')):
        source = path.read_text(encoding='utf-8')
        names += _STAGE_CONSTANT.findall(source)
        names += [first or second for first, second in _STAGE_LITERAL.findall(source)]
    return sorted(set(names))


def _stage_checks(add, stage_names):
    from ..app_state.flow_story import BUILD, STUDY, stage_targets
    flow_source = (_PACKAGE / 'model' / 'solve_flow.py').read_text(encoding='utf-8')
    errors = _Errors()
    for stage in ['Building', *stage_names, 'Mesh level 2']:
        try:
            for target in stage_targets(stage):
                if target not in (BUILD, STUDY) and f"'{target}'" not in flow_source:
                    raise ValueError(f"maps to '{target}', a stage title model.solve_flow does not make")
        except ValueError as error:
            errors.at(f'progress stage {stage!r}', error)
    try:
        stage_targets('No such stage')
        errors.at('progress stage', 'an unknown stage is accepted')
    except ValueError:
        pass
    errors.record(add, 'progress_stages', stages=stage_names)


def _check_solve_flow_teaching(_results_by_name):
    """Failed sub-checks of the teaching content (error = their count, tolerance 0)."""
    checks = SubChecks()
    stage_names = progress_stage_names()
    _math_markup_checks(checks.add)
    _terms_checks(checks.add)
    _diagram_checks(checks.add)
    _stage_checks(checks.add, stage_names)
    _example_checks(checks.add, stage_names)
    return checks.result()


SOLVE_FLOW_TEACHING_SELFTEST_CASES = (
    SelfTestCase(
        name='solve_flow_teaching',
        label='Solve flow teaching: equations, symbols and pictures of every term, solve method and example flow',
        description='CPU checks, no model run: app_state.math_markup renders a fraction, scripts, aligned rows '
                    '(a grid of math cells), escaped text and plain Unicode text, and refuses an unknown command or '
                    'a missing argument naming the token and the equation; every core.solve_method TERMS equation '
                    'renders; every registered flow diagram renders without and with a tensor / element context, '
                    'deterministic, within the SVG contract (viewBox <= 360 x 220, no width / height, no script or '
                    'reference, text >= 10, well-formed); one example per kind of model (physics, solver settings, '
                    'study, mesh kind) builds its solve flow and every equation, symbol and diagram of its boxes, '
                    'governing equations and solve-method steps renders, with its reading path, box details and the '
                    'running boxes of each progress stage it runs; so does a bloch_bands model, whose estimate items '
                    'all belong to a step of its solve; every progress stage of the study modules maps to '
                    'a solve flow stage. A failure names example, physics, step and field. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_solve_flow_teaching,
        max_wall_time=300.0),
)
