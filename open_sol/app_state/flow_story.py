"""The reading path of the browser's solve flow (web.flow_api, static/flow.js): the run of a model told as numbered
cards in run order, for a reader who knows the equations but not the names of the methods. Each card is one thing
that happens (a model-level box, a physics' set-up with the equations it solves, a step of its solve method, a box
without a method) with its equation (MathML, app_state.math_markup), what its symbols mean, a small picture
(app_state.flow_diagrams, labelled with this model's numbers), the method's name as a small aside whose terms
(core.solve_method.TERMS) unfold below, and what it costs: the graphics card and processor memory held during it,
what it creates, its time, estimated and, after a run, measured (a run with run times:
per box, app_state.flow_times_view). A card names the chart boxes it belongs to
(clicking one shows the other). The chart and the bookkeeping details stay app_state.flow_view's.

Live run (running_boxes): the run status (app_state.run_status.RunStatus.flow_stage: the job, its phase and the
study's progress stage name) is mapped to the boxes at work: the build boxes while building, the boxes of the study
stage running (PROGRESS_STAGES: progress stage name -> model.solve_flow FlowStage title(s)); an unknown progress stage
raises ValueError (a new study stage needs its entry here; the solve_flow_teaching selftest checks every stage
constant of the study modules). Qt-free; every model text escaped here."""
import html
import re

from ..core.gpu_memory import format_bytes
from ..core.solve_method import TERMS
from ..core.time_estimate import format_seconds
from ..model.solve_flow import bytes_at_once
from . import flow_diagrams
from .flow_times_view import RANGE_TEXT, estimate_text, status_html, time_line, where_html
from .flow_view import build_steps, totals_html
from .math_markup import tex_to_mathml

# progress stage name (model.study* *_STAGE constants, Progress.stages) -> the FlowStage title it runs
# (model.solve_flow._study_steps), or a tuple of titles for a stage several studies share (the first this flow makes
# wins); BUILD: the build boxes; STUDY: every box of the study
BUILD, STUDY = '<build>', '<study>'
_OPTOMECHANICAL_MODES = ('Optical and mechanical solves', 'Optical and mechanical modes')   # optomechanics / quantum noise
PROGRESS_STAGES = {
    'Building': BUILD,
    'Background solve': 'Background stage',
    'FDTD pulse': 'Pulsed harmonic physics',
    'Wavelength solves': 'Wavelength loop',
    'Mode solve': 'Mode solve',
    'Resonance solve': 'Eigen solve',
    'Buckling solve': 'Buckling solve',
    'Pull-in curve': 'Pull-in curve',
    'Load path': 'Load path',
    'Nonlinear mode coefficients': 'Nonlinear mode coefficients',
    'Band diagram': 'Band diagram',
    'Frequency solves': 'Frequency loop',
    'Resonance for the window': 'Resonance for the window',
    'Resonance for the drive frequency': 'Resonance for the drive frequency',
    'Steady states': 'Steady states',
    'Optical drives': 'Optical drives',
    'Channel solves': 'Channel solves',
    'Feedback rounds': 'Feedback rounds',
    'Optical solve': _OPTOMECHANICAL_MODES,
    'Mechanical modes': _OPTOMECHANICAL_MODES,
    'Quantum noise': 'Quantum noise',
    'Noise spectra': 'Thermal noise',
    'Port excitations': 'Port excitations',
    'Parameter estimation': STUDY,
    'Parameter study': STUDY,   # whole runs, one per parameter set
    'Stationary solve': 'Stationary solve',
    'Static bias solve': 'Stationary solve',   # a stationary study with a small-signal physics: bias, then the rest
    'Small-signal solve': 'Stationary solve',
    'Periodic steady-state solve': 'Periodic steady-state solve',
    'Time stepping': 'Time loop',
    'Optimization': 'Optimization loop',
}
# progress stage names made at run time (model.study_adaptation._stage_name) -> FlowStage title
PROGRESS_STAGE_PATTERNS = ((re.compile(r'^Mesh level \d+$'), STUDY),)
_BUILD_KINDS = ('model', 'mesh', 'materials', 'setup', 'couplings')
_STUDY_KINDS = ('physics_work', 'solver')
KIND_WORDS = {'model': 'model', 'mesh': 'mesh', 'materials': 'materials', 'setup': 'set-up',
              'physics_work': 'physics at work', 'solver': 'solver job', 'couplings': 'couplings',
              'output': 'results', 'unplaced': 'unplaced'}
INTRO = ('How this model is solved, step by step in run order: what each step does, the equation behind it, a small '
         'picture of the method on a toy version of your mesh, and what it costs in memory and time. The name of '
         'each method is the small label on the right of a card (open "What is ..." below a card for an '
         'explanation). The chart beside it shows the same steps as boxes: click a card to find its box, a box to '
         'find its card. During a run the step at work is marked, with the memory in use now.')
DETAILS_HINT = ('<p class="note">Click a box of the chart (or a card) for its bookkeeping: the memory items it holds, '
                'its run-time items and the steps of its solve method. The totals and the largest memory items are '
                'the last section of the steps (Totals).</p>')
TOTALS_TITLE = 'Totals and the largest memory items'
# measured run-time counts of a step (TimeItem.unit -> diagram context key, app_state.flow_diagrams docstring)
_MEASURED_UNITS = {'step': 'measured_steps', 'iteration': 'measured_iterations', 'solve': 'measured_solves'}
_IDLE_BOX = ('None of the steps above is done in this box for this model; it is listed for what it holds and does '
             'if the study uses it (its details in the chart).')
_TITLE_BRACKET = re.compile(r'^(.*?)\s*\(([^()]*)\)\s*$')

e = html.escape


# ---- running steps --------------------------------------------------------------------------------------------------

def running_boxes(flow, phase, stage) -> tuple:
    """(box keys at work, status text) of the run status (RunStatus.flow_stage): phase 'build' / 'study' / '' (no
    job), stage the study's progress stage name ('' : none named). ValueError for a stage PROGRESS_STAGES lacks."""
    targets = stage_targets(stage) if stage else ()
    if phase == 'build' or BUILD in targets:
        keys = tuple(step.key for step in flow.steps if step.kind in _BUILD_KINDS)
        return keys, 'Running now: building the model (mesh, materials, set-up)'
    if phase != 'study':
        return (), ''
    study_keys = tuple(step.key for step in flow.steps if step.kind in _STUDY_KINDS)
    for target in targets:   # the first title this flow makes; its boxes at work (none: a step no box works in,
        # e.g. the quantum noise linear algebra: the banner only)
        flow_stage = next((flow_stage for flow_stage in flow.stages if flow_stage.title == target), None)
        if flow_stage is not None:
            return tuple(flow_stage.at_work or flow_stage.boxes), f'Running now: {target}'
    with_boxes = [flow_stage for flow_stage in flow.stages if flow_stage.boxes]
    if len(with_boxes) == 1 and not targets:
        return tuple(with_boxes[0].at_work or with_boxes[0].boxes), f'Running now: {with_boxes[0].title}'
    return study_keys, 'Running now: ' + (stage or 'the study')


def stage_targets(stage) -> tuple:
    """The FlowStage titles (or (BUILD,) / (STUDY,)) a progress stage name may run, in preference order; ValueError
    for an unknown one."""
    if stage in PROGRESS_STAGES:
        target = PROGRESS_STAGES[stage]
        return target if isinstance(target, tuple) else (target,)
    for pattern, target in PROGRESS_STAGE_PATTERNS:
        if pattern.match(stage):
            return (target,)
    raise ValueError(f"solve flow: unknown run progress stage '{stage}' (add it to "
                     'app_state.flow_story.PROGRESS_STAGES with the solve flow stage it runs)')


# ---- pieces ---------------------------------------------------------------------------------------------------------

def split_title(title) -> tuple:
    """('Solve by iteration', 'conjugate gradients') of 'Solve by iteration (conjugate gradients)'; (title, '')
    without a trailing bracket."""
    match = _TITLE_BRACKET.match(title)
    return (match.group(1), match.group(2)) if match and match.group(1) else (title, '')


def equation_html(tex, small=False) -> str:
    if not tex:
        return ''
    return f'<div class="eq{" small" if small else ""}">{tex_to_mathml(tex)}</div>'


def symbols_html(symbols) -> str:
    if not symbols:
        return ''
    rows = ''.join(f'<dt>{tex_to_mathml(symbol, display=False)}</dt><dd>{e(meaning)}</dd>'
                   for symbol, meaning in symbols)
    return f'<div class="symbols"><span class="where">where</span><dl>{rows}</dl></div>'


def diagram_html(spec, context) -> str:
    if not spec:
        return ''
    return f'<figure class="diagram">{flow_diagrams.render(spec, context)}</figure>'


def terms_html(names, explained) -> str:
    """'What is ...?' expanders of the terms (the first mention open-able like any other; explained: the keys
    already shown in an earlier card, marked 'again')."""
    parts = []
    for name in names:
        term = TERMS[name]
        again = name in explained
        explained.add(name)
        parts.append(f'<details class="term{" again" if again else ""}"><summary>What is {e(term.name)}?</summary>'
                     f'<p>{e(term.text)}</p>{equation_html(term.equation, small=True)}</details>')
    return f'<div class="terms">{"".join(parts)}</div>' if parts else ''


def _memory_words(flow):
    """(graphics card word, processor word) of the flow's backend."""
    return ('Processor memory', 'Processor memory') if flow.backend == 'cpu' else ('Graphics card', 'Processor')


# badge of the step of a solve that holds the most memory (FlowMethod.peak_step)
_PEAK_BADGE = (' <span class="peak" title="No other step of this solve holds more memory">memory peak of this solve'
               '</span>')


def _cost_html(rows) -> str:
    """rows: (class, label, value HTML); an empty list: no footer."""
    if not rows:
        return ''
    cells = ''.join(f'<div class="cost-row {cls}"><span class="label">{e(label)}</span><span class="value">{value}'
                    '</span></div>' for cls, label, value in rows)
    return f'<footer class="cost">{cells}<div class="live"></div></footer>'


def _measured(text) -> str:
    return f' <span class="measured">measured {text}</span>'


def _measured_card(step) -> str:
    """The measured graphics card arrays of a box against the estimate of what was measured (FlowStep.
    measured_basis_bytes: never the study-long arrays) and the direct solver's reported factors beside them (cuDSS's
    own figure: never called measured); '' when neither."""
    text = ''
    if step.measured_pool_bytes is not None:
        basis = step.measured_basis_bytes
        text += (_measured(f'{format_bytes(step.measured_pool_bytes)} arrays')
                 + (f' <span class="part">(estimated {format_bytes(basis)} for what was measured: the study-long '
                    'arrays are not measured per box)</span>' if step.run_bytes else '')
                 + _pair(basis, step.measured_pool_bytes))
    if step.reported_factor_bytes is not None:
        text += (f' <span class="reported">reported {format_bytes(step.reported_factor_bytes)} factors</span>'
                 + _pair(step.factor_bytes, step.reported_factor_bytes))
    return text


def _pair(estimate, measured) -> str:
    """Two small bars, estimated over measured, to scale (nothing unless both are positive)."""
    if not (estimate and measured and estimate > 0 and measured > 0):
        return ''
    largest = max(estimate, measured)
    return (f'<span class="pair" title="estimated (upper) and measured (lower), to scale">'
            f'<span class="bar est" style="width:{100 * estimate / largest:.0f}%"></span>'
            f'<span class="bar mea" style="width:{100 * measured / largest:.0f}%"></span></span>')


def box_cost_rows(flow, step) -> list:
    """Cost rows of a whole box: the memory it holds at its peak (card arrays + factors, processor), its time;
    measured values beside them after a run."""
    card_word, host_word = _memory_words(flow)
    rows = []
    if flow.backend == 'cpu':
        if step.peak_bytes:
            rows.append(('mem', card_word, f'<b>{format_bytes(step.peak_bytes)}</b> at its peak'))
    else:
        card = step.pool_bytes + step.factor_bytes
        if card or step.measured_pool_bytes is not None or step.reported_factor_bytes is not None:
            value = f'<b>{format_bytes(card)}</b> at its peak'
            if step.factor_bytes:
                value += f' <span class="part">({format_bytes(step.factor_bytes)} of it the solver\'s factors)</span>'
            if flow.measured:
                value += _measured_card(step)
            rows.append(('mem', card_word, value))
        if step.host_bytes:
            rows.append(('host', host_word, f'<b>{format_bytes(step.host_bytes)}</b>'))
    if flow.run is not None:
        rows.append(('time', 'Time', _timed_value(flow, step)))
    elif step.time or step.measured_seconds is not None:
        value = f'estimated <b>{estimate_text(flow, step.time)}</b>' if step.time else 'not estimated'
        if flow.measured and step.measured_seconds is not None:
            value += _measured(format_seconds(step.measured_seconds)) + _pair(step.time_seconds,
                                                                              step.measured_seconds)
        rows.append(('time', 'Time', value))
    return rows


def _timed_value(flow, step) -> str:
    """The time of a box of a run with run times: what it took, its largest phases, the estimate beside it."""
    timed = step.measured_seconds is not None
    found = step.measured_seconds or step.shared_time is not None   # else words only: no time recorded
    value = f'<b class="measured">{e(time_line(flow, step))}</b>' if found else (
        f'<span class="part">{e(time_line(flow, step))}</span>')
    if timed and len(step.timed_phases) > 1:
        phases = sorted(step.timed_phases, key=lambda item: -item[1]['seconds'])
        largest = ', '.join(f"{name} {format_seconds(record['seconds'])}" for name, record in phases[:3])
        value += f' · <span class="part">{e(largest)}{", ..." if len(phases) > 3 else ""}</span>'
    if step.time:
        value += (f' · <span class="part">estimated {estimate_text(flow, step.time)}</span>'
                  + _pair(step.time_seconds, step.measured_seconds))
    elif step.not_estimated:
        value += ' · <span class="part">not estimated</span>'
    return value


def method_cost_rows(flow, method, index, first_of_box) -> list:
    """Cost rows of a solve-method step: what is in memory during it (method.held_bytes), what it creates, its
    run-time items; the box's measured values on the first card of each box."""
    card_word, host_word = _memory_words(flow)
    flow_step = method.steps[index]
    arrays, factors, host = method.held_bytes(index)
    created = bytes_at_once(held.entry for held in flow_step.creates)
    peak = index == method.peak_step() and len(method.steps) > 1 and (arrays + factors + host) > 0
    rows = []
    if flow.backend == 'cpu':
        total = arrays + factors + host
        if total:
            rows.append(('mem', card_word, f'<b>{format_bytes(total)}</b> held during this step'
                         + (f' <span class="part">(+{format_bytes(sum(created))} created here)</span>'
                            if any(created) else '')
                         + (_PEAK_BADGE if peak else '')))
    else:
        if arrays or factors:
            value = f'<b>{format_bytes(arrays + factors)}</b> held during this step'
            if factors:
                value += f' <span class="part">({format_bytes(factors)} of it factors)</span>'
            card_created = created[0] + created[1]
            if card_created:
                value += f' <span class="part">+{format_bytes(card_created)} created here</span>'
            if peak:
                value += _PEAK_BADGE
            rows.append(('mem', card_word, value))
        if host:
            rows.append(('host', host_word, f'<b>{format_bytes(host)}</b> held during this step'))
    seconds = sum(entry.seconds for _box, entry in flow_step.time)
    measured = [entry.measured_seconds for _box, entry in flow_step.time if entry.measured_seconds is not None]
    if flow_step.time:
        value = f'estimated <b>{estimate_text(flow, [entry for _box, entry in flow_step.time])}</b>'
        if flow.measured and measured:   # items are not timed one by one (TimeEntry.measured_seconds)
            value += (f' <span class="measured">≈ {format_seconds(sum(measured))} scaled from the measured timer'
                      '</span>' + _pair(seconds, sum(measured)))
        rows.append(('time', 'Time', value))
    if first_of_box and flow.measured:
        box = flow.step(flow_step.box)
        measured_card = box.measured_pool_bytes is not None or box.reported_factor_bytes is not None
        if measured_card:   # the box's own basis (box_cost_rows): the card on a gpu run, everything on the cpu
            if flow.backend == 'cpu':
                rows.append(('box', 'Whole box', f'{format_bytes(box.peak_bytes)} in processor memory'
                             + (_measured(f'{format_bytes(box.measured_pool_bytes)} arrays')
                                if box.measured_pool_bytes is not None else '')))
            else:
                rows.append(('box', 'Whole box', f'{format_bytes(box.pool_bytes + box.factor_bytes)} on the card'
                             + _measured_card(box)))
        if flow.run is not None:
            rows.append(('box', 'Whole box', _timed_value(flow, box)))
        elif box.measured_seconds is not None:
            rows.append(('box', 'Whole box', (f'≈ {format_seconds(box.time_seconds)}' if box.time else 'time')
                         + _measured(format_seconds(box.measured_seconds))
                         + _pair(box.time_seconds, box.measured_seconds)))
        if measured_card or box.measured_seconds is not None:
            rows.append(('box', '', f'<span class="part">{e(box.title)}: memory and time are measured per box, not '
                                    'per step</span>'))
    return rows


def measured_context(flow, flow_step, context) -> dict:
    """The diagram context of a solve-method step with its measured run-time counts after a run (measured_steps,
    measured_iterations, measured_solves: summed over its time entries by unit; estimated_solves when only the
    estimate counts the solves)."""
    if not flow.measured:
        return context
    measured, estimated_solves = {}, 0.0
    for _box, entry in flow_step.time:
        unit = getattr(entry.item, 'unit', '')
        if unit == 'solve':
            estimated_solves += entry.count
        if unit in _MEASURED_UNITS and entry.measured_count is not None:
            key = _MEASURED_UNITS[unit]
            measured[key] = measured.get(key, 0.0) + float(entry.measured_count)
    if not measured:
        return context
    if 'measured_iterations' in measured and 'measured_solves' not in measured and estimated_solves > 0:
        measured['estimated_solves'] = estimated_solves
    return {**context, **measured}


def _card(number, boxes, kind, title, where, aside, aside_tip, body) -> dict:
    head = (f'<header><span class="no">{number}</span><div class="titles"><h3>{e(title)}</h3>'
            + (f'<div class="where">{e(where)}</div>' if where else '') + '</div>'
            + (f'<span class="aside" title="{e(aside_tip)}">{e(aside)}</span>' if aside else '') + '</header>')
    card_id = f'card-{number}'
    data = e(' '.join(boxes))
    return {'id': card_id, 'boxes': list(boxes),
            'html': f'<article class="card kind-{kind}" id="{card_id}" data-boxes="{data}">{head}{body}</article>'}


def _paragraph(text) -> str:
    return f'<p>{e(text)}</p>' if text else ''


def _teaching(equation, symbols, diagram, context) -> str:
    return equation_html(equation) + symbols_html(symbols) + diagram_html(diagram, context)


# ---- the story ------------------------------------------------------------------------------------------------------

def story(flow, measured_note='') -> dict:
    """JSON-ready reading path of a flow: {intro, summary (HTML), sections: [{title, text, cards: [{id, boxes,
    html}]}], box_cards {box key: [card ids]}}."""
    counter = [0]
    explained = set()
    sections = []

    def number():
        counter[0] += 1
        return counter[0]

    def box_card(step, title=None, text=None, teaching='', extra=''):
        heading, aside = split_title(title or step.title)
        where = KIND_WORDS.get(step.kind, step.kind) + (f' · {step.subtitle}' if step.subtitle else '')
        body = (_paragraph(step.explanation if text is None else text) + teaching + extra
                + _cost_html(box_cost_rows(flow, step)))
        return _card(number(), (step.key,), step.kind, heading, where, aside, '', body)

    # the build
    build = []
    methods = {method.physics: method for method in flow.methods}
    for step in build_steps(flow):   # in build order (rows), not the chart's mesh-grouped step order
        context = flow.context_of(step.key)
        if step.kind == 'setup':
            physics = step.key.split(':', 1)[1]
            method = methods.get(physics)
            teaching = ''
            if method is not None:
                # method.set_up is not repeated here: model.solve_flow puts it in the 'Place the physics' action
                teaching = (_paragraph('The equations it solves:' if method.equation else '')
                            + _teaching(method.equation, method.symbols, method.diagram, context))
            actions = ''.join(f'<li><b>{e(title)}</b>: {e(text)}</li>' for title, text in step.actions)
            extra = f'<ol class="actions">{actions}</ol>' if actions else ''
            build.append(box_card(step, f"Set up '{physics}'", '', teaching, extra))
        else:
            build.append(box_card(step, teaching=_teaching(step.equation, step.symbols, step.diagram, context)))
    sections.append({'title': 'Before the run: build the model',
                     'text': 'The model is turned into arrays of numbers on the mesh, ready for the solvers.',
                     'cards': build})
    # the study, stage by stage
    told = set()
    for flow_stage in flow.stages:
        cards = []
        for key in flow_stage.boxes:
            step = flow.step(key)
            method = flow.method_of(step)
            if method is None:
                cards.append(box_card(step))
                continue
            if method.physics in told:
                continue
            told.add(method.physics)
            seen_boxes = set()
            several = sum(1 for other in flow.steps if other.kind == 'setup') > 1
            for index, flow_step in enumerate(method.steps):
                method_step = flow_step.step
                box = flow.step(flow_step.box)
                context = flow.context_of(flow_step.box)
                heading, aside = split_title(method_step.title)
                where = (f'{method.physics} · ' if several else '') + (
                    f'solver job: {box.title}' if box.kind == 'solver' else f"the physics '{method.physics}' at work")
                tip = ' '.join(f'{TERMS[name].name}: {TERMS[name].text}' for name in method_step.terms)
                body = (_paragraph(method_step.text)
                        + _teaching(method_step.equation, method_step.symbols, method_step.diagram,
                                    measured_context(flow, flow_step, context))
                        + terms_html(method_step.terms, explained)
                        + _cost_html(method_cost_rows(flow, method, index, flow_step.box not in seen_boxes)))
                seen_boxes.add(flow_step.box)
                cards.append(_card(number(), (flow_step.box,), box.kind, heading, where, aside, tip, body))
            # a box of the physics no step of its method is done in (a solver job idle in this study): its own card,
            # so every box of the chart has one
            cards += [box_card(flow.step(key), text=_IDLE_BOX) for key in method.boxes if key not in seen_boxes]
        # a stage without boxes of its own still runs (Flush, snapshots, quantum noise, ...): its title and text,
        # its boxes at work being told in an earlier stage (the chart marks them while it runs)
        title = flow_stage.title + (f' ({flow_stage.subtitle})' if flow_stage.subtitle else '')
        sections.append({'title': f'The run: {title}', 'text': flow_stage.explanation, 'cards': cards})
    # results and anything unplaced
    tail = [box_card(step) for step in flow.steps if step.kind in ('output', 'unplaced')]
    sections.append({'title': 'After the run: results', 'text': '', 'cards': tail})
    totals = {'id': 'card-totals', 'boxes': [],
              'html': f'<article class="card kind-totals" id="card-totals"><div class="totals">'
                      f'{totals_html(flow, measured_note)}</div></article>'}
    sections.append({'id': 'totals', 'title': TOTALS_TITLE, 'text': '', 'cards': [totals]})
    box_cards = {}
    numbers = {}
    for section in sections:
        for card in section['cards']:
            for key in card['boxes']:
                box_cards.setdefault(key, []).append(card['id'])
    for section in sections:
        for card in section['cards']:
            if card['id'] != 'card-totals':
                numbers[card['id']] = int(card['id'].split('-')[1])
    told = {'box_cards': box_cards, 'numbers': numbers}
    running = {'build': running_view(told, *running_boxes(flow, 'build', '')),
               'study': running_view(told, *running_boxes(flow, 'study', '')),
               'stages': {stage: running_view(told, *running_boxes(flow, 'study', stage))
                          for stage in PROGRESS_STAGES if stage != 'Building'}}
    return {'intro': INTRO, 'summary': summary_html(flow, measured_note), 'sections': sections,
            'box_cards': box_cards, 'numbers': numbers, 'running': running}


def running_view(told, keys, text) -> dict:
    """{keys, cards, text} of running boxes for the page (told: a story's box_cards and card numbers): the cards of
    those boxes in run order and the banner text 'Now running: step 5 · Eigen solve' ('steps 5-9')."""
    cards = sorted({card for key in keys for card in told['box_cards'].get(key, ())},
                   key=lambda card: told['numbers'].get(card, 0))
    what = text.removeprefix('Running now: ')
    if not keys:   # a step no box works in: the banner only
        return {'keys': [], 'cards': [], 'text': f'Now running: {what}' if text else ''}
    numbers = [told['numbers'][card] for card in cards if card in told['numbers']]
    where = ''
    if numbers:
        where = (f'step {numbers[0]}' if numbers[0] == numbers[-1] else f'steps {numbers[0]}–{numbers[-1]}') + ' · '
    return {'keys': list(keys), 'cards': cards, 'text': f'Now running: {where}{what}'}


def summary_html(flow, measured_note='') -> str:
    """The run's totals as tiles (the top-level rows of SolveFlow.totals: estimate, measured, reported), where its time
    went (the large boxes) and the measured note."""
    tiles = []
    for name, estimate, measured, reported in flow.totals:
        if name.startswith(' '):
            continue
        extra = ''
        if measured:
            extra += f'<div class="measured">measured {e(measured)}</div>'
        if reported:
            extra += f'<div class="reported">reported {e(reported)}</div>'
        if measured and (estimate == '—' or flow.run is not None):   # what it took, the estimate beside it
            value, aside = split_title(measured)
            extra = extra.replace(f'<div class="measured">measured {e(measured)}</div>',
                                  '<div class="measured">measured</div>')
            aside = ' · '.join(filter(None, (aside, f'estimated {estimate}' if estimate != '—' else '')))
        else:
            value, aside = split_title(estimate)
        aside_html = f'<div class="reported">{e(aside)}</div>' if aside else ''
        name, told = split_title(name)
        extra += f'<div class="reported">{e(told)}</div>' if told else ''
        tiles.append(f'<div class="tile"><div class="name">{e(name)}</div><div class="value">{e(value)}</div>'
                     f'{aside_html}{extra}</div>')
    told = ' '.join(filter(None, (measured_note, RANGE_TEXT if any(step.time for step in flow.steps) else '')))
    note = f'<p class="note">{e(told)}</p>' if told else ''
    notes = (f'<details class="notes"><summary>{len(flow.notes)} note{"s" if len(flow.notes) != 1 else ""} on the '
             'estimates</summary><ul>' + ''.join(f'<li>{e(text)}</li>' for text in flow.notes) + '</ul></details>'
             if flow.notes else '')
    return (f'{status_html(flow)}<div class="tiles">{"".join(tiles)}</div><div class="where">'
            f'{where_html(flow, short=True)}</div>{note}{notes}')
