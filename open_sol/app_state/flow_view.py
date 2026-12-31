"""Solve flow chart of a model (Solvers > Show solve flow), shared by both GUIs (Qt `gui.solve_flow_view` draws it with
QPainter, the browser's `web.flow_api` as SVG): the model.solve_flow chart of the document laid out as boxes, arrows,
coupling links and repetition brackets in scene units (px at 100 %), each box's texts and bars, and the details HTML
of the clicked step or of the totals. Qt-free; text widths (eliding) are the renderer's."""
import html
import math
from dataclasses import dataclass

from ..core.gpu_memory import format_bytes
from ..core.run_times import NOT_COVERED, WHOLE_RUN
from ..core.solve_method import TERMS
from ..core.time_estimate import format_seconds, units_text
from ..model.flow_times import NOT_COVERED_LIMIT, seconds_range
from ..model.solve_flow import (MEMORY_GROUPS, NOT_COVERED_ROW, TIME_SOURCES, memory_group_heading, op_text,
                                solve_flow)
from .flow_times_view import (counters_html, functions_html, passes_html,
                              phases_html, range_text, run_facts_html, status_html, time_line, where_html)
from .math_markup import tex_to_plain
from .mesh_texts import mesh_color

BOX_WIDTH = 280           # fits 'estimated 2.26 GiB + 3.42 GiB factor · 4.15 min' (the box tooltip has it in full)
BOX_HEIGHT = 70
WIDE_BOX_WIDTH = 520      # largest width of a box spanning several lanes (model, couplings, study, results)
LANE_WIDTH = 300
ROW_HEIGHT = 94
LOOP_SPACING = 30
PADDING = 9.0             # box text / bar inset
BAR_HEIGHT = 3.0
BOX_RADIUS = 9.0
ARROW_HEAD = 7.0          # arrow head length
SCENE_MARGIN = 24.0       # scene rectangle around the items
PICTURE_MARGIN = 16.0     # saved picture around the items
TAG_POINTS = 7.0          # box texts at 100 % zoom
TITLE_POINTS = 10.0
TEXT_POINTS = 8.5
LINK_LABEL_LINE = 14.0    # height of a coupling's name under its arc
LINK_LABEL_CHAR = 6.8     # width of one of its letters (an upper estimate: names that could touch are stacked)
LINK_ARC = 7.5            # lowest point of the first arc under a row
MEASURED_LINE = 16.0      # extra box height for the measured line once a run of this model exists
# box fills per step kind (light: the box text is always dark, whatever the application theme)
KIND_COLORS = {'model': '#dbe7f6', 'mesh': '#d5eee8', 'materials': '#e4efd0', 'setup': '#e2f2df',
               'physics_work': '#c6e6c0', 'solver': '#fbe1c4', 'couplings': '#e5dcf3',
               'output': '#e6e6e6', 'unplaced': '#f6cccc'}
OTHER_KIND_COLOR = '#eeeeee'
BORDER_COLOR = '#5a6470'
SELECTED_COLOR = '#1d5fbf'
TEXT_COLOR = '#1b1f24'
SUBTEXT_COLOR = '#4a525c'
MEMORY_BAR_COLOR = '#3f7fbf'
TIME_BAR_COLOR = '#d9822b'
BAR_TRACK_RGBA = (0, 0, 0, 22)
TAG_COLOR = '#6b7480'
MEASURED_COLOR = '#22663a'
# how certain the count of a time item is (TimeItem.count_kind)
_COUNT_TEXTS = {'exact': 'this number is certain', 'bounded': 'at most this many', 'guess': 'a guess'}
_MEASURED_WORD = 'measured '   # starts a measured line that holds a value
# row kind shown in the corner of each box
KIND_TAGS = {'model': 'MODEL', 'mesh': 'MESH', 'materials': 'MATERIALS', 'setup': 'SET-UP',
             'physics_work': 'PHYSICS WORK', 'solver': 'SOLVER JOB', 'couplings': 'COUPLINGS',
             'output': 'RESULTS', 'unplaced': 'UNPLACED'}
OTHER_BOX_COLOR = '#7a828c'   # solve steps another box does (details panel)
# lifetime grid fills: graphics card arrays, direct-solver factors, processor (main) memory
GRID_COLORS = ('#8fbbe6', '#f0b46e', '#c3c9d1')
LINK_COLOR = '#8a4fbf'
LOOP_COLOR = '#7a5c2e'
CHART_BACKGROUND = '#ffffff'
BAR_TRACK_DARK_RGBA = (255, 255, 255, 30)
# the browser chart follows the page theme: each fixed chart colour above is a CSS variable there
# (CHART_VARIABLES, chart_palette_css) with this dark value; the Qt window and the saved picture keep the light ones
CHART_DARK = {**dict(zip((KIND_COLORS[kind] for kind in KIND_COLORS),
                         ('#22344d', '#1d3c38', '#30401f', '#243f29', '#2b4a26', '#4a3620', '#372c4b', '#34373b',
                          '#4d2424'))),
              OTHER_KIND_COLOR: '#303338', BORDER_COLOR: '#8b95a1', SELECTED_COLOR: '#6ea0ff',
              TEXT_COLOR: '#e7eaee', SUBTEXT_COLOR: '#b3bbc5', MEMORY_BAR_COLOR: '#6ea0ff',
              TIME_BAR_COLOR: '#f0a35a', TAG_COLOR: '#9aa4ae', MEASURED_COLOR: '#6fd08f', LINK_COLOR: '#b48ce6',
              LOOP_COLOR: '#c9a46a', CHART_BACKGROUND: '#1b1e22'}
CHART_VARIABLES = {color: f'--fc-{index}' for index, color in enumerate(CHART_DARK)}


def chart_palette_css(scope) -> str:
    """CSS of the chart colour variables inside `scope`: the light values, the dark ones under the page's dark
    theme (data-theme='dark', or the system's dark scheme without a theme set)."""
    def block(selector, dark):
        body = ' '.join(f'{name}: {CHART_DARK[color] if dark else color};' for color, name in CHART_VARIABLES.items())
        track = BAR_TRACK_DARK_RGBA if dark else BAR_TRACK_RGBA
        body += ' --fc-track: rgba({},{},{},{:.3f});'.format(*track[:3], track[3] / 255.0)
        body += f' --fc-background: {CHART_DARK[CHART_BACKGROUND] if dark else CHART_BACKGROUND};'
        return f'{selector} {{ {body} }}'
    return '\n'.join((block(scope, False), block(f':root[data-theme="dark"] {scope}', True),
                      '@media (prefers-color-scheme: dark) { '
                      + block(f':root:not([data-theme="light"]) {scope}', True) + ' }'))


INTRO = ('Every step of a run of this model, top to bottom: the build (mesh, materials, the set-up of each physics, '
          'couplings), the study, and the results. A physics has a set-up box in the build (it and its solvers are '
          'created, with what they keep in memory from then on) and a work box in the study, which names the study '
          'step; each of its solvers has a box below that, with what it allocates and computes. Each box shows the '
          'graphics card memory it holds at its peak (arrays, plus the stored factors of a direct solver) and its '
          'run time, on a model run '
          'on the processor its main memory (blue bar: share of the memory, orange bar: share of the run time); '
          'an estimated time is a rough guess with its range in brackets; '
          'click a box for the items and what they are computed from. Totals lists the largest arrays of the run, '
          'when they are held and the work at their box. Brackets on the right are repetitions (sweeps, sectors, '
          'refinement levels). After a Build / Compute of this model the measured values appear with the estimates '
          '(green), in the same terms: the time of every box and what part of the run it is. All boxes together with '
          'the time in no box are the time of the run. A factor size is the direct solver\'s own figure (reported). Times are '
          'the whole run: with a sweep, every sweep value together (click a box for each value). The chart follows '
          'the model as you edit it; nothing is run. Mouse wheel zooms, drag pans.')


# --- the flow of a document -----------------------------------------------------------------------------------------

def measured_inputs(document, results_spec, build_summary, study_summary, available=True, failed_run=None) -> tuple:
    """(build record, study summary, note) of the last build / run (the WorkerBridge's results_spec and summaries)
    when its results are of the current model (results_inputs equal), else (None, None, why there are no measured
    values); available False: the window has no worker. failed_run (WorkerJobs.failed_run: {spec, summary}): the last run
    when it failed; its summary (status, message, run_times) then takes the place of the study summary."""
    if not available:
        return None, None, 'Measured values: not available in this window.'
    if failed_run is not None and document.results_current(failed_run['spec']):
        built = build_summary if results_spec is not None and document.results_current(results_spec) else None
        return built, failed_run['summary'], 'Measured values: from the last run of this model, which failed.'
    if results_spec is None or (build_summary is None and study_summary is None):
        return None, None, 'Measured values: Build or Compute this model to compare them with the estimates.'
    if not document.results_current(results_spec):
        return None, None, 'Measured values hidden: the model changed after the last build / run.'
    note = ('Measured values: from the last build of this model (Compute to measure the study too).'
            if study_summary is None else 'Measured values: from the last run of this model.')
    return build_summary, study_summary, note


def document_flow(document, build_record=None, study_summary=None):
    """model.solve_flow of the document from its cached estimates, with the measured values given (measured_inputs)."""
    estimates, _errors = document.used_mesh_estimates()
    run_time, message = document.run_time_estimate()
    study_time, _ = document.time_estimate()
    return solve_flow(document.spec, document.registry, document.parameters(), estimates, document.memory_estimate(),
                      document.plain_roles(), run_time, document.time_overheads(), study_time, message, build_record,
                      study_summary, document.study_time_overheads())


# --- layout (scene units: px at 100 %, y down) ----------------------------------------------------------------------

@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def center_x(self) -> float:
        return self.x + 0.5 * self.width

    def adjusted(self, margin) -> 'Rect':
        return Rect(self.x - margin, self.y - margin, self.width + 2.0 * margin, self.height + 2.0 * margin)


@dataclass(frozen=True)
class FlowBox:
    """One step's box: rect, colours, (memory, time) shares of the largest step (0: no bar), texts (kind tag, title,
    subtitle, estimate and measured lines: box_lines) and tooltip paragraphs; measured_color: muted for a measured line
    that only says there is no time."""
    key: str
    rect: Rect
    fill: str
    border: str
    shares: tuple
    tag: str
    title: str
    subtitle: str
    estimate: str
    measured: str
    tooltip: tuple

    @property
    def measured_color(self) -> str:
        return MEASURED_COLOR if self.measured.startswith(_MEASURED_WORD) else TAG_COLOR


@dataclass(frozen=True)
class FlowCurve:
    """Cubic curve (start, control 1, control 2, end) with an arrow head polygon at its end; dashed: a coupling link
    with its label centred at label_anchor (x centre, y top)."""
    points: tuple
    head: tuple
    color: str
    width: float
    dashed: bool = False
    label: str = ''
    label_anchor: tuple = (0.0, 0.0)


@dataclass(frozen=True)
class FlowBracket:
    """Repetition bracket: polyline, arrow head back up, its title (drawn turned 90 degrees, reading downwards, its
    baseline at title_anchor) and tooltip text."""
    points: tuple
    head: tuple
    title: str
    text: str
    title_anchor: tuple


@dataclass(frozen=True)
class FlowLayout:
    boxes: tuple          # FlowBox, drawn over the curves
    arrows: tuple         # FlowCurve: step order
    links: tuple          # FlowCurve: couplings (dashed, labelled)
    brackets: tuple       # FlowBracket
    bounds: Rect          # items' bounding rectangle (curve control points included)


def box_rect(step, top, height) -> Rect:
    """Scene rectangle of a step at the top of its row: centred over its lanes, one lane's box width per lane (capped
    for wide steps)."""
    span = step.lane_end - step.lane_start
    width = BOX_WIDTH if span <= 1.0 else min(span * LANE_WIDTH - (LANE_WIDTH - BOX_WIDTH), WIDE_BOX_WIDTH)
    centre = 0.5 * (step.lane_start + step.lane_end) * LANE_WIDTH
    return Rect(centre - 0.5 * width, top, width, height)


def box_bars(box) -> list:
    """(track rect, bar rect, colour) of a box's memory and time bars (shares above 0), at its bottom inside."""
    rect = box.rect
    left, width = rect.x + PADDING, rect.width - 2.0 * PADDING
    bars = []
    for offset, (bar_share, color) in enumerate(zip(box.shares, (MEMORY_BAR_COLOR, TIME_BAR_COLOR))):
        if bar_share <= 0.0:
            continue
        top = rect.bottom - PADDING - 1.0 - (1 - offset) * (BAR_HEIGHT + 2.0)
        bars.append((Rect(left, top, width, BAR_HEIGHT), Rect(left, top, max(width * bar_share, 3.0), BAR_HEIGHT),
                     color))
    return bars


def flow_layout(flow, spec) -> FlowLayout:
    """Boxes, step arrows, coupling links and repetition brackets of a flow (the row kind is each box's tag)."""
    height = BOX_HEIGHT + (MEASURED_LINE if flow.measured else 0.0)
    placed = _placed_links(flow, height)
    tops = _row_tops(flow, placed, height)
    rects = {step.key: box_rect(step, tops[step.row], height) for step in flow.steps}
    largest_bytes = max((step.peak_bytes for step in flow.steps), default=0)
    run = flow.run   # a timed run: the bar is the box's share of the wall time
    seconds = {step.key: step.time_seconds if run is None else step.measured_seconds or (
        step.shared_time.seconds if step.shared_time is not None else 0.0) for step in flow.steps}
    largest_seconds = max(seconds.values(), default=0.0) if run is None else run.wall_seconds
    right = max((rect.right for rect in rects.values()), default=flow.lanes * LANE_WIDTH)
    arrows = tuple(_arrow(rects[before], rects[step.key]) for step in flow.steps for before in step.after
                   if before in rects)
    links = tuple(_link(rects[link.source], rects[link.target], link.label, level) for link, _row, level in placed)
    brackets = tuple(_bracket(loop, right + 18 + index * LOOP_SPACING, tops[loop.first_row],
                              tops[loop.last_row] + height) for index, loop in enumerate(flow.loops))
    boxes = []
    for step in flow.steps:
        border = (mesh_color(spec, step.key.split(':', 1)[1]) if step.kind in ('mesh', 'materials')
                  else BORDER_COLOR)
        shares = tuple(share(value, largest) for value, largest in ((step.peak_bytes, largest_bytes),
                                                                    (seconds[step.key], largest_seconds)))
        estimate, measured = box_lines(flow, step)
        boxes.append(FlowBox(step.key, rects[step.key], KIND_COLORS.get(step.kind, OTHER_KIND_COLOR), border, shares,
                             KIND_TAGS.get(step.kind, step.kind.upper()), step.title, step.subtitle, estimate,
                             measured, (step.title, step.subtitle, '\n'.join(line for line in (estimate, measured)
                                                                              if line), step.explanation)))
    xs, ys = [], []
    for rect in rects.values():
        xs += [rect.x, rect.right]
        ys += [rect.y, rect.bottom]
    for item in arrows + links + brackets:
        for x, y in item.points + item.head:
            xs.append(x)
            ys.append(y)
    bounds = Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)) if xs else Rect(0.0, 0.0, 0.0, 0.0)
    return FlowLayout(tuple(boxes), arrows, links, brackets, bounds)


def _arrow(source, target) -> FlowCurve:
    """Cubic arrow from the bottom centre of source to the top centre of target (a split fans out from one point)."""
    start = (source.center_x, source.bottom)
    end = (target.center_x, target.y)
    middle = 0.5 * (start[1] + end[1])
    return FlowCurve((start, (start[0], middle), (end[0], middle), end), arrow_head(end, (0.0, 1.0)), BORDER_COLOR,
                     1.2)


def _placed_links(flow, height) -> list:
    """(FlowLink, row whose lower gap holds its name, level) per coupling between boxes: names that would touch are
    stacked, level 0 on top."""
    steps = {step.key: step for step in flow.steps}
    placed, taken = [], {}   # row -> [(level, left, right)] of the names in the gap below it
    for link in flow.links:
        if link.source not in steps or link.target not in steps:
            continue
        curve = _link(box_rect(steps[link.source], steps[link.source].row * ROW_HEIGHT, height),
                      box_rect(steps[link.target], steps[link.target].row * ROW_HEIGHT, height), link.label, 0)
        half = 0.5 * LINK_LABEL_CHAR * (len(link.label) + 1)
        left, right = curve.label_anchor[0] - half, curve.label_anchor[0] + half
        row = min(steps[link.source].row, steps[link.target].row)
        names = taken.setdefault(row, [])
        blocked = {level for level, other_left, other_right in names if left < other_right and other_left < right}
        level = next(level for level in range(len(names) + 1) if level not in blocked)
        names.append((level, left, right))
        placed.append((link, row, level))
    return placed


def _row_tops(flow, placed, height) -> list:
    """Upper edge of every row: the gap below a row grows with the names stacked in it."""
    levels = {}
    for _link_, row, level in placed:
        levels[row] = max(levels.get(row, 0), level)
    tops = [0.0]
    for row in range(max((step.row for step in flow.steps), default=0)):
        gap = ROW_HEIGHT - BOX_HEIGHT
        if row in levels:
            gap = max(gap, LINK_ARC + (levels[row] + 1) * LINK_LABEL_LINE + 2.0 + (ARROW_HEAD if levels[row] else 0.0))
        tops.append(tops[-1] + height + gap)
    return tops


def _link(source, target, label, level) -> FlowCurve:
    """Dashed coupling arc from source to target box (solver jobs or physics) with its name, `level` names down from
    the first: below them on one row, else from one row to the other with the name in the gap below the upper row."""
    label_y = min(source.bottom, target.bottom) + LINK_ARC + level * LINK_LABEL_LINE
    label_x = 0.5 * (source.center_x + target.center_x)
    if abs(source.bottom - target.bottom) < 1.0:   # one row: an arc under both boxes
        if source == target:   # a self-coupling: a small loop under the box
            start = (source.center_x - 24.0, source.bottom)
            end = (source.center_x + 24.0, source.bottom)
        else:
            start = (source.center_x + 12.0, source.bottom)
            end = (target.center_x - 12.0, target.bottom)
        start_bend = end_bend = (0.0, (label_y - start[1]) / 0.75)   # the arc's lowest point is on its name
        head = (0.0, -1.0)
    else:   # different rows (a job of one physics, the box of another without jobs)
        down = target.y > source.bottom
        start = (source.center_x + 12.0, source.bottom if down else source.y)
        end = (target.center_x - 12.0, target.y if down else target.bottom)
        middle = 0.5 * (end[1] - start[1])
        start_bend, end_bend = (0.0, middle), (0.0, -middle)
        head = (0.0, 1.0 if down else -1.0)
    points = (start, (start[0] + start_bend[0], start[1] + start_bend[1]),
              (end[0] + end_bend[0], end[1] + end_bend[1]), end)
    return FlowCurve(points, arrow_head(end, head), LINK_COLOR, 1.3, True, label,
                     (label_x, label_y))


def _bracket(loop, x, first, last) -> FlowBracket:
    """Bracket at x from the top of the first row (first) to the bottom of the last (last), an arrow back up and its
    title."""
    top, bottom = first + 4.0, last - 4.0
    points = ((x - 10.0, bottom), (x, bottom), (x, top), (x - 10.0, top))
    return FlowBracket(points, arrow_head((x - 10.0, top), (-1.0, 0.0)), loop.title, loop.text, (x + 4.0, top + 6.0))


def arrow_head(tip, direction, size=ARROW_HEAD) -> tuple:
    """Triangle (tip and the two base corners) at tip pointing along the unit vector direction."""
    normal = (-direction[1], direction[0])
    base = (tip[0] - direction[0] * size, tip[1] - direction[1] * size)
    return (tip, (base[0] + normal[0] * 0.5 * size, base[1] + normal[1] * 0.5 * size),
            (base[0] - normal[0] * 0.5 * size, base[1] - normal[1] * 0.5 * size))


# --- box texts ------------------------------------------------------------------------------------------------------

def share(value, largest) -> float:
    """value / largest in [0, 1]; 0 for a zero or non-finite pair (NaN geometry can crash Qt's painter)."""
    if not largest or not math.isfinite(largest) or not math.isfinite(value):
        return 0.0
    return min(max(float(value) / float(largest), 0.0), 1.0)



def _card_memory_text(arrays, factors, factor_word) -> str:
    """'2.26 GiB + 3.42 GiB factor' of a step's graphics card arrays and direct-solver factors (None: none; arrays
    below zero: '833.0 KiB freed', a build stage that released more than it allocated)."""
    parts = []
    if arrays is not None:
        parts.append(f'{format_bytes(-arrays)} freed' if arrays < 0 else format_bytes(arrays))
    if factors is not None:
        parts.append(f'{format_bytes(factors)} {factor_word}')
    return ' + '.join(parts)


def box_lines(flow, step) -> tuple:
    """(estimate line, measured line) of a step's box: the graphics card arrays at the step's peak, its direct-solver
    factors (measured line: the direct solver's reported figure) and its time. The measured arrays are the build
    stages' pool change and the largest measured phase; beside them the estimate is that of what was measured
    (FlowStep.measured_basis_bytes), with the study-long arrays, which are not measured per box, added in words. A step
    holding nothing on the graphics card shows its main memory instead; a model run on the processor all its memory. The
    measured time of a run with run times: flow_times_view.time_line."""
    estimate = []
    if step.memory:
        if step.measured_pool_bytes is not None and step.run_bytes:
            estimate.append(f'{_card_memory_text(step.measured_basis_bytes, step.factor_bytes or None, "factor")} (+ '
                            f'{format_bytes(step.run_bytes)} not measured per box)')
        elif flow.backend == 'cpu':
            estimate.append(f'{format_bytes(step.peak_bytes)} main memory')
        elif step.pool_bytes or step.factor_bytes:
            estimate.append(_card_memory_text(step.pool_bytes or None, step.factor_bytes or None, 'factor'))
        else:
            estimate.append(f'{format_bytes(step.host_bytes)} main memory')
    if step.time:
        estimate.append(range_text(*seconds_range(step.time, flow.price_band)))
    estimated = 'estimated ' if flow.measured and estimate else ''
    if step.not_estimated:
        estimate.append(f'{len(step.not_estimated)} not estimated')
    measured = []
    if step.measured_pool_bytes is not None or step.reported_factor_bytes is not None:
        measured.append(_card_memory_text(step.measured_pool_bytes, step.reported_factor_bytes, 'reported'))
    if flow.run is not None:
        measured.append(time_line(flow, step))
    elif step.measured_seconds is not None:
        measured.append(format_seconds(step.measured_seconds))
    told = _MEASURED_WORD if (flow.run is None or step.measured_seconds or step.shared_time is not None
                              or step.measured_pool_bytes is not None or step.reported_factor_bytes is not None) else ''
    return (estimated + '  ·  '.join(estimate), told + '  ·  '.join(measured) if flow.measured and measured else '')


# --- details --------------------------------------------------------------------------------------------------------

DETAILS_CSS = '''
h3 { margin-top: 2px; margin-bottom: 2px; }
h4 { margin-top: 14px; margin-bottom: 4px; }
p.sub { color: gray; margin-top: 0px; }
p.note { color: gray; }
table.facts td.name { color: gray; padding-right: 14px; }
table.items { margin-top: 2px; }
table.items th { background-color: #e9edf2; color: #1b1f24; padding: 4px 8px; text-align: left; }
table.items td { padding: 4px 8px; border-bottom: 1px solid #d8dde3; vertical-align: top; }
table.items th.number { text-align: right; }
td.number { text-align: right; white-space: nowrap; }
td.grid { text-align: right; white-space: nowrap; font-size: small; border-left: 1px solid #d8dde3; }
td.list { text-align: right; }
span.small { color: gray; font-size: small; }
.measured { color: #22663a; }
span.off { color: #b3261e; }
p.warn { color: #b3261e; }
tr.warn td { color: #b3261e; }
tr.heading td { background-color: #f3f5f8; }
code { font-family: monospace; font-size: small; }
span.eq { font-family: serif; font-style: italic; }
'''


def build_steps(flow) -> list:
    """The build boxes in build order (model.builder: every mesh, then every mesh's materials, then the physics'
    set-ups, then the couplings): by row, then lane."""
    return sorted((step for step in flow.steps if step.kind in ('model', 'mesh', 'materials', 'setup', 'couplings')),
                  key=lambda step: (step.row, step.lane_start))


def _story_html(flow) -> str:
    """The run from the user's side, one line per stage in run order: the meshes, the materials, the set-up of each
    physics, per study step the solve steps of the physics at work in it (their FlowMethod; without one: what the
    study step does) and the results."""
    several = sum(1 for step in flow.steps if step.kind == 'setup') > 1

    def box_line(step):
        return f'<b>{html.escape(step.title)}</b>: {html.escape(step.subtitle)}'

    lines = [box_line(step) for step in build_steps(flow)]
    for stage in flow.stages:   # the study's steps: the solve steps of the physics at work, else what the step does
        name = stage.title + (f' ({stage.subtitle})' if stage.subtitle else '')
        works = [flow.step(key) for key in stage.boxes if flow.step(key).kind == 'physics_work']
        listed = False
        for work in works:
            method = flow.method_of(work)
            if method is None:
                continue
            listed = True
            prefix = f'{html.escape(work.title)}: ' if several else ''
            lines += [f'<b>{prefix}{html.escape(item.step.title)}</b><br>{html.escape(item.step.text)}'
                      for item in method.steps]
        unlisted = [work.title for work in works if flow.method_of(work) is None]
        if unlisted and listed:
            lines.append(f"<b>{html.escape(name)}</b>: also {html.escape(', '.join(unlisted))} (solve steps not "
                         'listed yet)')
        elif not listed:
            lines.append(f'<b>{html.escape(name)}</b><br>{html.escape(stage.explanation)}')
    lines += [box_line(step) for step in flow.steps if step.kind == 'output']
    if not lines:
        return ''
    return '<h3>How this model is solved</h3><ol>' + ''.join(f'<li>{line}</li>' for line in lines) + '</ol>'


def overview_html(flow, measured_note='') -> str:
    """The Qt window's overview: the run as a list (the browser shows it as app_state.flow_story's cards) and
    totals_html."""
    return _story_html(flow) + totals_html(flow, measured_note)


def totals_html(flow, measured_note='') -> str:
    """Where the time of the run went (a run with run times: boxes, passes, functions of the whole run and of the time
    in no box), the totals, the largest memory items, the measured note, the notes and how to read them."""
    parts = ['<h3>Solve flow totals</h3>', status_html(flow), where_html(flow), run_facts_html(flow), passes_html(flow),
             functions_html(flow, WHOLE_RUN), functions_html(flow, NOT_COVERED),
             '<h4>Totals</h4>' if flow.run is not None else '',
             _totals_table(flow) if flow.totals else '<p>No estimates.</p>', _largest_html(flow)]
    if flow.study_rest is not None and not any(step.study_rest is not None for step in flow.steps):
        # several physics: the untimed study time is no single box's
        parts.append('<h4>Measured study time outside the solver timers</h4>'
                     '<table class="items" width="100%" cellspacing="0">'
                     '<tr><th>Timer</th><th>Memory change</th><th>Time taken</th></tr>'
                     + _study_rest_row(flow, flow.study_rest) + '</table>')
    if measured_note:
        parts.append(f'<p class="measured">{html.escape(measured_note)}</p>')
    if flow.notes:
        parts.append('<h4>Notes</h4><ul>' + ''.join(f'<li>{html.escape(note)}</li>' for note in flow.notes) + '</ul>')
    parts.append('<p class="note">Memory items are the arrays each step stores, counted from the model (one build); '
                 'time items are the whole run, every sweep value, sector and estimation run included, priced with '
                 'the speed measured on this computer: a rough guess with its range in brackets, not a measurement. '
                 + ('Measured times: every box has its own clock, and all of them with the time in no box are the time '
                    'of the run. ' if flow.run is not None else
                    'Measured: the memory and time each build stage took (times summed over every build), the run times '
                    'the study recorded and the run time outside the builds and the study. ')
                 + 'Memory is measured per step, not per item: the kept arrays per '
                 'build stage, the arrays of each phase the study measures, and the arrays\' peak for the whole '
                 'model. Reported: the direct solver\'s own figures for its factors, which it allocates itself, so '
                 'they cannot be measured. Click a box for its items.</p>')
    return ''.join(parts)


def _wrapping_number(text) -> str:
    """Escaped value text that breaks only between ' / '-separated values and inside a trailing ' (note)' (a nowrap
    cell of a long list of sweep values or of a note widens the table past the panel and squeezes the name column to
    one letter per line)."""
    values, bracket, note = str(text).partition(' (')
    return (' / '.join(html.escape(part).replace(' ', '&nbsp;') for part in values.split(' / '))
            + (' ' + html.escape('(' + note) if bracket else ''))


def _totals_table(flow) -> str:
    rows = []
    show_reported = flow.measured and any(reported is not None for *_, reported in flow.totals)
    for name, estimate, measured, reported in flow.totals:
        name = str(name)
        indent = '&nbsp;' * (2 * (len(name) - len(name.lstrip(' '))))   # a part of the row above it
        cells = (f'<td>{indent}{html.escape(name.lstrip(" "))}</td>'
                 f'<td class="list">{_wrapping_number(estimate)}</td>'
                 + (f'<td class="list measured">{_wrapping_number(measured or "—")}</td>' if flow.measured else '')
                 + (f'<td class="list">{_wrapping_number(reported or "—")}</td>' if show_reported else ''))
        warn = name == NOT_COVERED_ROW and flow.run is not None and flow.run.not_covered_share > NOT_COVERED_LIMIT
        warned = ' class="warn"' if warn else ''
        rows.append(f'<tr{warned}>{cells}</tr>')
    header = ('<tr><th width="40%"></th><th class="number">Estimated</th>'
              + ('<th class="number">Measured</th>' if flow.measured else '')
              + ('<th>Reported</th>' if show_reported else '') + '</tr>')
    return '<table class="items" width="100%" cellspacing="0">' + header + ''.join(rows) + '</table>'


def _largest_html(flow, count=8, work_items=2) -> str:
    """The largest memory items of the model: when each is held, the step (box) it belongs to and the largest work
    items of that step (what is computed with it)."""
    largest = flow.largest_memory(count)
    if not largest:
        return ''
    rows = []
    for step, entry in largest:
        work = sorted(step.time, key=lambda time_entry: -time_entry.seconds)[:work_items]
        work_text = '<br>'.join(f'{html.escape(time_entry.label)} '
                                f'<span class="small">{format_seconds(time_entry.seconds)}</span>'
                                for time_entry in work) or '—'
        where = (step.title + (f' · {step.subtitle}' if step.kind == 'solver' and step.subtitle else '')
                 + f' ({KIND_TAGS.get(step.kind, step.kind).lower()})')
        rows.append(f'<tr><td>{html.escape(entry.label)}<br><span class="small">'
                    f'{html.escape(memory_group_heading(entry.group, entry.phase, flow.backend))}</span></td>'
                    f'<td>{html.escape(where)}</td><td class="number">{format_bytes(entry.bytes)}</td>'
                    f'<td>{work_text}</td></tr>')
    return ('<h4>Largest memory items</h4><p class="note">The big arrays of the run, when they are held, the box they '
            'belong to and the largest work items of that box (click the box for all of them).</p>'
            '<table class="items" width="100%" cellspacing="0"><tr><th>Item</th><th>Box</th><th class="number">Estimated</th>'
            '<th>Largest work at that box</th></tr>' + ''.join(rows) + '</table>')


def plain_equation_html(tex) -> str:
    """An equation as escaped plain text lines (math_markup.tex_to_plain: the Qt details have no MathML), '' for
    none."""
    if not tex:
        return ''
    return '<br><span class="eq">' + html.escape(tex_to_plain(tex)).replace('\n', '<br>') + '</span>'


def step_html(flow, step) -> str:
    parts = [f'<h3>{html.escape(step.title)}</h3>']
    if step.subtitle:
        parts.append(f'<p class="sub">{html.escape(step.subtitle)}</p>')
    governing = next((method for method in flow.methods if step.key == f'physics:{method.physics}'), None)
    equation = governing.equation if governing is not None else step.equation
    if equation:
        parts.append('<p>' + plain_equation_html(equation)[4:] + '</p>')
    method = flow.method_of(step)
    if flow.run is not None:   # after a run: where its time went, by phase and pass, then what was counted
        parts += [phases_html(flow, step), passes_html(flow, step), counters_html(step), functions_html(flow, step.key)]
    # then what the user looks for: what is done (a set-up box), how the physics is solved (its study boxes); the
    # box's bookkeeping below
    if step.actions:
        parts.append('<h4>What is done here</h4><ol>'
                     + ''.join(f'<li><b>{html.escape(title)}</b><br>{html.escape(text)}</li>'
                               for title, text in step.actions) + '</ol>')
    if method is not None:
        parts.append(_method_steps_html(flow, step, method))
        parts.append(_method_grid_html(flow, method))
    told = bool(step.actions) or method is not None
    if told:
        parts.append('<h4>About this box</h4>')
    if step.explanation:
        parts.append(f'<p class="note">{html.escape(step.explanation)}</p>' if told
                     else f'<p>{html.escape(step.explanation)}</p>')
    if step.facts:
        parts.append(_table(step.facts))
    parts.append(_memory_html(flow, step))
    if flow.run is None:
        parts += [_stages_html(flow, step), counters_html(step)]
    parts.append(_time_html(flow, step))
    if step.not_estimated:
        parts.append('<h4>Not estimated</h4><ul>'
                     + ''.join(f'<li>{html.escape(label)}</li>' for label in step.not_estimated) + '</ul>')
    return ''.join(parts)


def _measured_cell(text, number=True) -> str:
    return f'<td class="{"number " if number else ""}measured">{text}</td>'


def _held_where(flow, entry) -> str:
    """Where a memory entry lives, in a few words."""
    if flow.backend == 'cpu':
        return 'processor memory'
    return {'host': 'processor', 'external': 'graphics card, factor',
            'external_transient': 'graphics card, factor'}.get(entry.group, 'graphics card')


def _method_steps_html(flow, step, method) -> str:
    """The solve steps of the box's physics in run order (model.solve_flow.FlowMethod): the method's name, what
    happens, the names it uses (each explained at its first step), the memory the step creates and its work; the
    steps other boxes do are grey."""
    last = len(method.steps) - 1
    rows, explained = [], set()
    for index, flow_step in enumerate(method.steps):
        color = '' if flow_step.box == step.key else f' style="color:{OTHER_BOX_COLOR}"'
        doer = flow.step(flow_step.box)
        who = ('this box' if flow_step.box == step.key else
               f'{doer.title} ({KIND_TAGS.get(doer.kind, doer.kind).lower()})')
        text = (f'<b>{html.escape(flow_step.step.title)}</b> <span class="small">{html.escape(who)}</span><br>'
                + html.escape(flow_step.step.text) + plain_equation_html(flow_step.step.equation))
        for name in flow_step.step.terms:
            if name not in explained:
                explained.add(name)
                term = TERMS[name]
                text += f'<br><span class="small"><b>{html.escape(term.name)}</b>: {html.escape(term.text)}</span>'
        created = []
        for held in flow_step.creates:
            until = 'the end' if held.last >= last else f'step {held.last + 1}'
            early = f', allocated before step {held.first + 1}' if held.first < index else ''
            again = ''.join(f', again in step {number + 1}' for number in held.again)
            created.append(f'{html.escape(held.entry.label)} <b>{format_bytes(held.entry.bytes)}</b><br>'
                           f'<span class="small">{html.escape(_held_where(flow, held.entry))}, held to '
                           f'{until}{again}{early}</span>')
        work = []
        for _box, entry in flow_step.time:
            count = entry.count if entry.repeats else entry.item.counts()[1]
            per_unit = (entry.seconds / entry.count if entry.repeats and entry.count > 0
                        else entry.item.seconds_per_unit or 0.0)
            line = (f'{html.escape(entry.label)} <b>{format_seconds(entry.seconds)}</b><br><span class="small">'
                    f'{html.escape(units_text(count, entry.item.unit))} x {format_seconds(per_unit)}</span>')
            if flow.measured:
                line += (f'<br><span class="measured">measured: '
                         f'{_measured_time_text(entry, flow.repeat_noun).replace("<br>", ", ")}</span>')
            work.append(line)
        rows.append(f'<tr><td{color}>{index + 1}</td><td{color}>{text}</td>'
                    f'<td{color}>{"<br>".join(created) or "—"}</td><td{color}>{"<br>".join(work) or "—"}</td></tr>')
    physics = html.escape(method.physics)
    note = 'Black: the steps of this box. Grey: steps of the other boxes of this physics.'
    header = '<tr><th></th><th width="50%">Step</th><th>Creates in memory</th><th>Work</th></tr>'
    return (f"<h4>How '{physics}' is solved on its mesh</h4><p class=\"note\">{note}</p>"
            '<table class="items" width="100%" cellspacing="0">' + header + ''.join(rows) + '</table>')


def _method_grid_html(flow, method) -> str:
    """What is in memory at the same time: one row per object of the method (largest first), one column per step,
    filled while the object is held; below, the sums per step with the peak step bold, how they compare with what the
    estimate books per run phase, the run's measured figures and what no step names."""
    count = len(method.steps)
    if not method.objects or not count:
        return ''
    cpu = flow.backend == 'cpu'
    peak = method.peak_step()

    def number_cell(index, text):
        return f'<td class="grid">{f"<b>{text}</b>" if index == peak else text}</td>'

    rows = []
    for held in sorted(method.objects, key=lambda held: -held.entry.bytes):
        column = 2 if held.entry.group == 'host' else 1 if held.entry.group.startswith('external') else 0
        fill = GRID_COLORS[2 if cpu else column]
        cells = ''.join(f'<td class="grid" bgcolor="{fill}"></td>' if held.held_in(index)
                        else '<td class="grid"></td>' for index in range(count))
        since = ', held from the build' if held.first < 0 else ''
        rows.append(f'<tr><td>{html.escape(held.entry.label)}<br><span class="small">'
                    f'{html.escape(_held_where(flow, held.entry))}{since}</span></td>'
                    f'<td class="number">{format_bytes(held.entry.bytes)}</td>{cells}</tr>')
    sizes = [method.held_bytes(index) for index in range(count)]
    if cpu:
        sums = [('Processor memory', [sum(size) for size in sizes])]
    else:
        sums = [('Graphics card arrays', [size[0] for size in sizes])]
        if any(size[1] for size in sizes):
            sums += [('Direct-solver factors', [size[1] for size in sizes]),
                     ('Graphics card together', [size[0] + size[1] for size in sizes])]
        sums.append(('Processor memory', [size[2] for size in sizes]))
    for label, values in sums:
        rows.append(f'<tr><td colspan="2"><b>{html.escape(label)}</b></td>'
                    + ''.join(number_cell(index, format_bytes(value) if value else '')
                              for index, value in enumerate(values)) + '</tr>')
    header = ('<tr><th>Object</th><th>Size</th>'
              + ''.join(f'<th>{index + 1}</th>' for index in range(count)) + '</tr>')
    peak_title = method.steps[peak].step.title
    notes = ['A filled cell: the object is in memory during that step (the step numbers of the table above). The '
             f'most is held in step {peak + 1}, {html.escape(peak_title)} (bold). The sizes are estimates; objects '
             'are not measured one by one.']
    for phase, booked, at_once in method.phase_checks():
        if at_once < booked:
            notes.append(f"The estimate books {format_bytes(booked)} of graphics card arrays for the phase "
                         f"'{html.escape(phase)}' (the sum of its items); by these steps at most "
                         f'{format_bytes(at_once)} are held at once.')
    measured = []
    if flow.measured:
        booked = {phase: size for phase, size, _at_once in method.phase_checks()}
        for box in method.boxes:
            box_step = flow.step(box)
            for phase, record in box_step.measured_phases:
                if phase in booked:
                    measured.append(f"Measured in the run, phase '{html.escape(phase)}': it added at most "
                                    f"{format_bytes(record['measured_bytes'])} of graphics card arrays at once "
                                    f'(estimated {format_bytes(booked[phase])}).')
            if box_step.kind == 'solver' and box_step.reported_factor_bytes is not None:
                measured.append(f"Reported by the direct solver for the factors of '{html.escape(box_step.title)}': "
                                f'{format_bytes(box_step.reported_factor_bytes)} '
                                f'(estimated {format_bytes(box_step.factor_bytes)}).')
    loose = ''
    for title, entries in (('Memory of the features of this physics (not in the grid):', method.feature_memory),
                           ('Also booked for this physics, in no step of the list (not in the grid):',
                            method.stepless_memory)):
        if entries:
            loose += (f'<p class="note">{title}</p><ul>'
                      + ''.join(f'<li>{html.escape(entry.label)}: {format_bytes(entry.bytes)}, '
                                f'{html.escape(_held_where(flow, entry))}</li>' for _box, entry in entries)
                      + '</ul>')
    if method.unclaimed_time:
        loose += ('<p class="note">Run-time items of this physics in no step of the list:</p><ul>'
                  + ''.join(f'<li>{html.escape(entry.label)}: {format_seconds(entry.seconds)}</li>'
                            for _box, entry in method.unclaimed_time) + '</ul>')
    return ('<h4>In memory at the same time</h4><table class="items" width="100%" cellspacing="0">' + header
            + ''.join(rows) + '</table>' + ''.join(f'<p class="note">{note}</p>' for note in notes)
            + ''.join(f'<p class="measured">{note}</p>' for note in measured) + loose)


def _memory_html(flow, step) -> str:
    """Items table grouped in blocks by kind (and phase), each with its sum; after a run Measured / Reported cells on
    the rows a counter matches: the held-from-the-build sum (this step's build stages), the sums of the phases the
    study measured (FlowStep.measured_phases) and the whole-model rows."""
    if not step.memory:
        return ''
    columns = 4 if flow.measured else 2
    rows = []

    def row(label, estimated, measured=None, reported=None, bold=False, small=''):
        text = f'<b>{html.escape(label)}</b>' if bold else html.escape(label)
        if small:
            text += f'<br><span class="small">{html.escape(small)}</span>'
        number = f'<b>{format_bytes(estimated)}</b>' if bold else format_bytes(estimated)
        cells = f'<td>{text}</td><td class="number">{number}</td>'
        if flow.measured:
            cells += (_measured_cell(format_bytes(measured) if measured is not None else '')
                      + f'<td class="number">{format_bytes(reported) if reported is not None else ""}</td>')
        rows.append(f'<tr>{cells}</tr>')

    for group in MEMORY_GROUPS:
        entries = [entry for entry in step.memory if entry.group == group]
        phases = {}
        for entry in entries:
            phases.setdefault(entry.phase, []).append(entry)
        for phase, block in sorted(phases.items(), key=lambda item: -sum(entry.bytes for entry in item[1])):
            rows.append(f'<tr class="heading"><td colspan="{columns}"><span class="small">'
                        f'{html.escape(memory_group_heading(group, phase, flow.backend))}</span></td></tr>')
            # whole-run factors: cuDSS's permanent bytes per solver of this physics (phase-bound ones also report
            # there, so only when the step books none of those); one factor and one figure: on the item itself
            factors = (step.reported_factors if group == 'external' and flow.measured
                       and not any(entry.group == 'external_transient' for entry in step.memory) else ())
            single = len(block) == 1 and len(factors) == 1
            for entry in sorted(block, key=lambda entry: -entry.bytes):
                row(entry.label, entry.bytes, reported=factors[0] if single else None,
                    small='reported: the memory cuDSS says the factor keeps' if single else '')
            measured, reported, small = None, None, ''
            if factors and not single:
                reported = sum(factors)
                small = f'reported: the memory cuDSS says its {len(factors)} factors keep'
            if group == 'kept':   # the build ledger: this step's pool change, comparable with this sum only
                measured = step.measured_bytes
                small = "measured: the memory change of this step's build stages" if measured is not None else ''
            elif group in ('transient', 'external_transient') and step.measured_phase(phase) is not None:
                record = step.measured_phase(phase)   # study.measured_phase around the phase's hook call
                if group == 'transient':
                    measured = record['measured_bytes']
                    small = 'measured: the most graphics card memory the phase added at once'
                    if record['unseen_bytes']:
                        small += (f"; it may also have reused up to {format_bytes(record['unseen_bytes'])} freed "
                                  'earlier, which this does not see')
                else:
                    reported = record['reported_external_bytes']
                    small = 'reported: the memory cuDSS says the factors made during the phase take'
            if len(block) > 1 or measured is not None or reported is not None:
                row('Sum', sum(entry.bytes for entry in block), measured=measured, reported=reported, bold=True,
                    small=small)
    for figure in flow.model_memory:   # whole-model counters, shown at the steps booking such items
        if any(entry.group in figure.groups for entry in step.memory):
            rows.append(f'<tr class="heading"><td colspan="{columns}"><span class="small">'
                        'Whole model (every step together)</span></td></tr>')
            row(figure.title, figure.estimated, figure.measured, figure.reported, bold=True, small=figure.text)
    if flow.backend == 'cpu':
        held = [f'{format_bytes(step.peak_bytes)} main memory']
        note = '<p class="note">The model runs on the processor: these arrays are in main memory.</p>'
    else:
        card = step.pool_bytes + step.factor_bytes
        held = ([f'graphics card {format_bytes(card)}'] if card else []) + (
            [f'processor {format_bytes(step.host_bytes)}'] if step.host_bytes else [])
        note = ''
    if any(entry.phase for entry in step.memory):
        note += ('<p class="note">Phases of the run never overlap: the peak of this step counts its largest phase, '
                 'not their sum.</p>')
    if flow.measured:
        note += ('<p class="note">Items are not measured one by one: the sums are. Measured: counted by open_sol as '
                 'the run allocates. Reported: the direct solver\'s own figures for its factors, which it allocates '
                 'itself, so open_sol cannot measure them. Processor memory is not measured per box.</p>')
        if step.device_peak_bytes is not None:
            note += (f'<p class="measured">Most graphics card memory in use at once by the whole program while this box '
                     f'was at work: {format_bytes(step.device_peak_bytes)}.</p>')
    header = '<tr><th>Item</th><th>Estimated</th>' + ('<th>Measured</th><th>Reported</th>' if flow.measured else '')
    return (f"<h4>Memory items ({html.escape(', '.join(held))} at this step's peak)</h4>"
            '<table class="items" width="100%" cellspacing="0">' + header + '</tr>' + ''.join(rows) + '</table>'
            + note)


def _study_rest_row(flow, rest) -> str:
    """Row (name, memory change, time taken) of the measured study time no solver timer covers
    (model.solve_flow _Builder.place_study_rest)."""
    seconds, estimated, repeats = rest
    why = ('the study time no solver timer covers: what the run-time items without a timer of their own are '
           "measured against (the physics' work in the study, the results)")
    if estimated:
        why += f'; estimated for the counts of this run: {format_seconds(estimated)}'
    if flow.repeat_noun and repeats:
        why += (f'; every {flow.repeat_noun}: '
                + ' / '.join(format_seconds(part) for _label, part in repeats))
    return (f'<tr><td>Rest of the study<br><span class="small">{html.escape(why)}</span></td>'
            + _measured_cell('—') + _measured_cell(format_seconds(seconds)) + '</tr>')


def _stages_html(flow, step) -> str:
    """Build stages of the memory ledger booked at the step (after a build of this model)."""
    if not flow.measured or not (step.measured_stages or step.measured_study_seconds is not None
                                 or step.study_rest is not None):
        return ''
    rows = ''.join(f'<tr><td>{html.escape(stage.owner)}</td>'
                   + _measured_cell(format_bytes(stage.bytes) if stage.bytes is not None else '—')
                   + _measured_cell(format_seconds(stage.seconds) if stage.seconds is not None else '—') + '</tr>'
                   for stage in step.measured_stages)
    if step.measured_study_seconds is not None:
        what = {'solver': "This job's solver timer",
                'physics_work': "This physics' own timers"}.get(step.kind, 'Timers of this step')
        why = 'what the run-time items below are measured against'
        if step.timed_estimate_seconds:
            why += f'; estimated for the counts of this run: {format_seconds(step.timed_estimate_seconds)}'
        if flow.repeat_noun and step.measured_study_repeats:
            why += (f'; every {flow.repeat_noun}: '
                    + ' / '.join(format_seconds(seconds) for _label, seconds in step.measured_study_repeats))
        rows += (f'<tr><td>{html.escape(what)}<br><span class="small">{html.escape(why)}</span></td>'
                 + _measured_cell('—') + _measured_cell(format_seconds(step.measured_study_seconds)) + '</tr>')
    if step.study_rest is not None:
        rows += _study_rest_row(flow, step.study_rest)
    note = (f'<p class="note">Times: the whole run, every {html.escape(flow.repeat_noun)} built and run '
            f'({html.escape(", ".join(flow.repeat_labels))}). Memory change: one build (the last).</p>'
            if flow.repeat_noun else '')
    return ('<h4>Measured</h4><table class="items" width="100%" cellspacing="0">'
            '<tr><th>Build stage / timer</th><th>Memory change</th><th>Time taken</th></tr>' + rows + '</table>' + note)


def _time_html(flow, step) -> str:
    if not step.time:
        return ''
    rows = []
    for entry in sorted(step.time, key=lambda entry: -entry.seconds):
        item = entry.item
        low, guess, high = item.counts()
        count = units_text(guess, item.unit)
        spread = _COUNT_TEXTS[item.count_kind] + (f', {low:.3g} - {high:.3g}' if item.count_kind != 'exact' else '')
        if item.limit is not None:
            spread += f'; at most {item.limit:.4g}'
        ops = '<br>'.join(f'<code>{html.escape(op_text(op))}</code>' for op in item.ops) or '—'
        counter = '.'.join(str(part) for part in item.counter) if item.counter else ''
        per_unit = item.seconds_per_unit or 0.0
        if entry.repeats:   # the whole run: every pass's count, at their mean price per unit
            count = units_text(entry.count, item.unit)
            per_unit = entry.seconds / entry.count if entry.count > 0 else per_unit
            parts = ' / '.join(f'{part:.4g}' for _label, part, _seconds in entry.repeats)
            spread = f'every {flow.repeat_noun}: {parts}; one {flow.repeat_noun}: {spread}'
        cells = (f'<tr><td>{html.escape(entry.label)}<br><span class="small">'
                 f'{html.escape(TIME_SOURCES.get(entry.source, entry.source))}'
                 + (f'<br>checked against summary {html.escape(counter)}' if counter else '') + '</span></td>'
                 f'<td class="number"><b>{format_seconds(entry.seconds)}</b></td>'
                 f'<td>{html.escape(count)} x {format_seconds(per_unit)}<br>'
                 f'<span class="small">{html.escape(spread)}</span></td>')
        if flow.measured:
            cells += _measured_cell(_measured_time_text(entry, flow.repeat_noun), number=False)
        rows.append(cells + f'<td>{ops}</td></tr>')
    header = ('<tr><th>Item</th><th>Estimated</th><th>Count x per unit</th>'
              + ('<th>Measured</th>' if flow.measured else '') + '<th>Operations per unit</th></tr>')
    note = ('<p class="note">time = count x time per unit; each unit costs the listed operations, priced on this '
            'computer\'s profile. The time per unit is always an estimate, also where the count is certain.'
            + (' Measured: the units the run counted (the times are in the table above).'
               if flow.run is not None else
               ' Measured: the counted units of the run and its time, which is timed per solver timer (or the rest of '
               'the study), so each item gets its group\'s measured / estimated ratio. Build items are timed by the '
               'build stages (a mesh\'s by its own stage), output items by the run\'s wall time outside the build and '
               'the study.' if flow.measured else '')
            + (f' Estimated and measured times are the whole run: every {html.escape(flow.repeat_noun)} '
               f'({html.escape(", ".join(flow.repeat_labels))}) summed, the parts listed per item.'
               if flow.repeat_noun else '')
            + '</p>')
    return (f'<h4>Estimated run-time items ({range_text(*seconds_range(step.time, flow.price_band))})</h4>' + note
            + '<table class="items" width="100%" cellspacing="0">' + header + ''.join(rows) + '</table>')


def _measured_time_text(entry, repeat_noun='') -> str:
    """Measured column of a time item: counted units (x their prediction), the group-scaled seconds (x the estimate's
    time per unit at the measured count: marked as scaled, never shown as a measurement of the item) and, for a
    repeated study, each pass's count and seconds."""
    record = entry.measured
    if record is None:
        return '—'
    parts = []
    count = entry.measured_count
    if count is not None:
        ratio = record.get('count_ratio')
        parts.append(html.escape(units_text(count, entry.item.unit))
                     + (f' <span class="small">(count x{ratio:.2g})</span>' if ratio is not None else ''))
    elif entry.item.counter:   # build / output items and run items without a counter are timed as a group only
        parts.append('<span class="small">count not recorded</span>')
    seconds = entry.measured_seconds
    if seconds is not None:
        ratio = record.get('unit_ratio')
        # not timed one by one: the item's estimate scaled by its timer group's measured / estimated ratio
        parts.append(f'≈ {format_seconds(seconds)} <span class="small">(group-scaled'
                     + (f', per unit x{ratio:.2g}' if ratio is not None else '') + ')</span>')
    repeats = record.get('repeats') or ()
    if repeat_noun and repeats:
        counts = ' / '.join('—' if part is None else f'{part:.4g}' for _label, part, _seconds in repeats)
        times = ' / '.join('—' if part is None else format_seconds(part) for _label, _count, part in repeats)
        timed = any(part is not None for _label, _count, part in repeats)
        parts.append(f'<span class="small">every {html.escape(repeat_noun)}: '
                     + '; '.join(([counts] if count is not None else []) + ([times] if timed else [])) + '</span>')
    return '<br>'.join(parts)


def _table(rows) -> str:
    return ('<table class="facts" cellspacing="0" cellpadding="2">'
            + ''.join(f'<tr><td class="name">{html.escape(str(name))}</td>'
                      f'<td>{html.escape(str(value))}</td></tr>' for name, value in rows) + '</table>')

