"""Drawings of the Performance view (run_history_view holds its rules and texts): SVG for the page, its colours CSS
variables that follow the theme, or for a saved picture with a heading, a legend and light colours.

One code for the three runs in every drawing: the current run is the filled bar or dot in the colour of its kind of
solver, the previous one an upright line, the first one a ring. The grey band is the noise around the run it is compared
with. A row carries data-* attributes for its click and data-tip for its tooltip in the page, neither in a picture.
Qt-free."""
import html
import math

from ..core.time_estimate import format_seconds
from .run_history_view import (AGAINST_WORDS, ALL, COMPARED, FASTER, FIRST, KIND_TEXTS, MODEL, NO_EARLIER, NOT_COMPARABLE,
                               NOT_COMPLETED, PREVIOUS, QUANTITIES, SAME, SLOWER, VERDICTS, box_change, boxes_of, change_text,
                               explanation, item_of, item_tip, iterations_text, model_rows, noise_text, quantity_text,
                               ratio_text, reasons, run_line, series_key, short_name, solver_kind, solver_text, verdict_word)

# role: (light, dark). The three solver hues pass the checks for colour-blind readers on both panel backgrounds, every
# pair; other solvers are grey. slower / faster are used only where no solver is drawn.
COLORS = {'surface': ('#ffffff', '#151820'), 'ink': ('#16181d', '#eef0f4'), 'ink2': ('#4a5160', '#b4bac6'),
          'grid': ('#e2e5eb', '#262b36'), 'band': ('#e6e8ed', '#2c323e'), 'direct': ('#257de0', '#338ced'),
          'iterative': ('#f47230', '#e76624'), 'eigen': ('#00b894', '#00a888'), 'other': ('#7c8494', '#8d95a4'),
          'slower': ('#ec4647', '#eb6263'), 'faster': ('#257de0', '#338ced')}
FONT = 'system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif'
SIZE, SMALL = 12.0, 11.0        # px
CHAR = 0.56                     # mean width of a character / font size (the server has no font metrics)
NARROW = 620.0                  # below: the name above its row
ROW, NARROW_ROW, HEAD = 34.0, 52.0, 26.0
AXIS = 20.0
BAR = 12.0
NOW_WIDTH, CHANGE_WIDTH = 66.0, 118.0
TICKS = {1: (0.5, 0.7, 1.0, 1.4, 2.0), 2: (0.25, 0.5, 1.0, 2.0, 4.0), 3: (0.1, 0.3, 1.0, 3.0, 10.0),
         6: (0.01, 0.1, 1.0, 10.0, 100.0)}    # by the half width of a ratio axis, in doublings
PICTURE_WIDTH, PICTURE_MARGIN = 960.0, 20.0


def palette_css(scope) -> str:
    """The colours as CSS variables --pf-<role> inside `scope`, dark under the page's dark theme."""
    def block(selector, dark):
        return f"{selector} {{ {' '.join(f'--pf-{role}: {pair[dark]};' for role, pair in COLORS.items())} }}"
    return '\n'.join((block(scope, 0), block(f':root[data-theme="dark"] {scope}', 1),
                      '@media (prefers-color-scheme: dark) { '
                      + block(f':root:not([data-theme="light"]) {scope}', 1) + ' }'))


class _Drawing:
    """SVG parts collected from top to bottom; themed: for the page (CSS variables, clicks, tips)."""

    def __init__(self, width, themed):
        self.width, self.themed, self.y, self.parts = float(width), themed, 0.0, []

    def paint(self, role) -> str:
        return f'var(--pf-{role})' if self.themed else COLORS[role][0]

    def text(self, x, y, text, room=None, size=SIZE, role='ink', anchor='start', bold=False,
             halo=False):
        shown = elided(text, room, size) if room is not None else text
        weight = ' font-weight="600"' if bold else ''
        if halo:   # over the lines of the grid
            weight += f' stroke="{self.paint("surface")}" stroke-width="3" stroke-linejoin="round" paint-order="stroke"'
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" text-anchor="{anchor}" '
                          f'fill="{self.paint(role)}"{weight}>{html.escape(shown)}</text>')

    def line(self, x0, y0, x1, y1, role, width=1.0, opacity=1.0):
        fade = f' stroke-opacity="{opacity:g}"' if opacity != 1.0 else ''
        self.parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{self.paint(role)}" '
                          f'stroke-width="{width:g}"{fade}/>')

    def rect(self, x, y, width, height, role, radius=0.0):
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(width, 0.0):.1f}" height="{height:.1f}" '
                          f'rx="{radius:g}" fill="{self.paint(role)}"/>')

    def bar(self, x0, x1, y, role):
        """A bar from the base line x0, round at its end only."""
        length, half = max(x1 - x0, 1.5), BAR / 2
        r = min(4.0, length)
        self.parts.append(f'<path d="M{x0:.1f} {y - half:.1f}h{length - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}v{BAR - 2 * r:.1f}'
                          f'a{r:.1f} {r:.1f} 0 0 1 {-r:.1f} {r:.1f}h{-(length - r):.1f}z" fill="{self.paint(role)}"/>')

    def dot(self, x, y, role):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{self.paint(role)}" '
                          f'stroke="{self.paint("surface")}" stroke-width="1.5" paint-order="stroke"/>')

    def ring(self, x, y):
        """The first run: around a dot at the same place, never over it."""
        for role, width in (('surface', 3.6), ('ink', 1.5)):
            self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="none" stroke="{self.paint(role)}" '
                              f'stroke-width="{width:g}"/>')

    def tick(self, x, y, half=9.0):
        """The previous run."""
        self.rect(x - 2.5, y - half, 5.0, 2 * half, 'surface', 1.0)
        self.rect(x - 1.2, y - half, 2.4, 2 * half, 'ink')

    def cross(self, x, y):
        """A run that did not complete."""
        for side in (-1.0, 1.0):
            self.line(x - 5.0, y - 5.0 * side, x + 5.0, y + 5.0 * side, 'ink', 2.2)

    def triangle(self, x, y, up, role, size=5.0):
        tip, base = (y - size, y + size * 0.8) if up else (y + size, y - size * 0.8)
        self.parts.append(f'<path d="M{x:.1f} {tip:.1f}L{x + size:.1f} {base:.1f}H{x - size:.1f}z" fill="{self.paint(role)}" '
                          f'stroke="{self.paint("surface")}" stroke-width="1"/>')

    def open_row(self, height, tip, **data):
        """A clickable group with its hover area (page only)."""
        if self.themed:
            told = ''.join(f' data-{name}="{html.escape(str(value))}"' for name, value in data.items())
            self.parts.append(f'<g class="perf-row" tabindex="0" role="button" aria-label="{html.escape(tip)}" '
                              f'data-tip="{html.escape(tip)}"{told}><rect class="hit" x="0" y="{self.y:.1f}" '
                              f'width="{self.width:.1f}" height="{height:.1f}" rx="4"/>')

    def close_row(self):
        if self.themed:
            self.parts.append('</g>')

    def heading(self, text, note=''):
        self.text(0.0, self.y + 17.0, text, self.width, SIZE, bold=True)
        if note:
            self.text(0.0, self.y + 33.0, note, self.width, SMALL, 'ink2')
        self.y += 40.0 if note else HEAD

    def svg(self, margin=0.0) -> str:
        width, height = self.width + 2 * margin, self.y + 2 * margin
        paper = '' if self.themed else f'<rect width="100%" height="100%" fill="{COLORS["surface"][0]}"/>'
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
                f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="{FONT}">{paper}'
                f'<g transform="translate({margin:g} {margin:g})">{"".join(self.parts)}</g></svg>')


def elided(text, room, size=SIZE) -> str:
    fits = max(1, int(room / (CHAR * size)))
    return text if len(text) <= fits else text[:fits - 1].rstrip() + '…'


# ---- scales ----
class _RatioScale:
    """A logarithmic axis of ratios, 1 in the middle: `place` clamps to its ends."""

    def __init__(self, ratios, left, right):
        most = max((abs(math.log2(ratio)) for ratio in ratios if ratio), default=0.0)
        self.half = next((half for half in TICKS if most <= half * 1.02), max(TICKS))
        self.ticks = [(tick, f'×{tick:g}') for tick in TICKS[self.half]]
        self.half = max(self.half, max(abs(math.log2(tick)) for tick in TICKS[self.half]))
        self.left, self.right = left, right

    def place(self, ratio) -> float:
        share = 0.5 + 0.5 * math.log2(ratio) / self.half if ratio > 0.0 else 0.0
        return self.left + min(max(share, 0.0), 1.0) * (self.right - self.left)


class _LogScale:
    """A logarithmic axis of positive values."""

    def __init__(self, values, left, right, quantity):
        logs = [math.log10(value) for value in values if value and value > 0.0] or [0.0]
        low, high = min(logs), max(logs)
        middle, half = (low + high) / 2, max((high - low) / 2, 0.3) * 1.06
        self.low, self.high, self.left, self.right = middle - half, middle + half, left, right
        steps = (1.0, 2.0, 5.0) if 2 * half < 1.7 else (1.0, 3.0) if 2 * half < 3.0 else (1.0,)
        found = [step * 10.0**power for power in range(math.floor(self.low), math.ceil(self.high) + 1) for step in steps]
        self.ticks = [(tick, axis_text(tick, quantity)) for tick in found if self.low <= math.log10(tick) <= self.high]

    def place(self, value) -> float:
        share = (math.log10(value) - self.low) / (self.high - self.low) if value > 0.0 else 0.0
        return self.left + min(max(share, 0.0), 1.0) * (self.right - self.left)


class _LinearScale:
    """An axis from zero with round ticks."""

    def __init__(self, values, left, right, count=4):
        top = max((value for value in values if value), default=0.0) or 1.0
        unit = 60.0 if 120.0 <= top < 7200.0 else 3600.0 if top >= 7200.0 else 1.0   # round numbers in what is shown
        raw = top / unit / count
        power = 10.0**math.floor(math.log10(raw))
        step = unit * power * next(factor for factor in (1.0, 2.0, 5.0, 10.0) if raw <= factor * power * (1.0 + 1e-9))
        self.top, self.left, self.right = max(top * 1.02, step), left, right
        self.ticks = [(step * k, axis_text(step * k)) for k in range(int(self.top / step + 1e-9) + 1)]

    def place(self, value) -> float:
        return self.left + min(max(value / self.top, 0.0), 1.0) * (self.right - self.left)


def axis_text(value, quantity='seconds') -> str:
    return '0' if value == 0.0 else quantity_text(value, quantity)


def _grid(draw, scale, top, bottom, strong=None, both=False) -> list:
    """Parts of the grid with its numbers below (both: above too), to be put before those of the rows."""
    lines = _Drawing(draw.width, draw.themed)
    last = -math.inf
    for tick, label in scale.ticks:
        x = scale.place(tick)
        lines.line(x, top, x, bottom, 'ink2' if tick == strong else 'grid')
        if x - last > CHAR * SMALL * len(label) + 8.0:
            for y in (top - 5.0, bottom + 13.0) if both else (bottom + 13.0,):
                lines.text(x, y, label, size=SMALL, role='ink2', anchor='middle')
            last = x
    return lines.parts


# ---- lists ----
def list_chart(parts, scale_parts, choice, module, noise_seconds, width, themed=True, lines=()) -> str:
    """One row per item of the sections `parts` (those of one page); scale_parts: all sections, for one axis on every
    page."""
    draw = _start(width, themed, lines)
    narrow = draw.width < NARROW
    label = 0.0 if narrow else min(300.0, 0.34 * draw.width)
    left = label + 14.0
    right = draw.width - NOW_WIDTH - (CHANGE_WIDTH if not narrow else 104.0) - 12.0
    items = [item for _heading, items in scale_parts for item in items if item.compared]
    if choice.axis == 'change':
        scale = _RatioScale([item.ratio for item in items], left, right)
    else:
        scale = _LogScale([value for item in items for value in (item.now, item.base, item.other)], left, right,
                          choice.quantity)
    _legend(draw, [item for _heading, items in parts for item in items], themed, choice)
    for heading, items in parts:
        if heading:
            draw.heading(heading)
        long = items[0].compared and len(items) > 12
        draw.y += 12.0 if long else 0.0
        start, top = len(draw.parts), draw.y
        for item in items:
            _list_row(draw, item, scale, choice, module, noise_seconds, narrow, label, left, right)
        if items[0].compared:
            draw.parts[start:start] = _grid(draw, scale, top, draw.y, 1.0 if choice.axis == 'change' else None, long)
            draw.y += AXIS
    return draw.svg(0.0 if themed else PICTURE_MARGIN)


def _last_completed(item, choice) -> str:
    """What a failed run is shown with; choice.against is the last completed run or the first one."""
    if item.series[choice.against] is None:
        return 'no run has completed yet'
    which = 'first' if choice.against == FIRST else 'last'
    return f'{QUANTITIES[choice.quantity]} of the {which} completed run: {quantity_text(item.base, choice.quantity)}'


def _list_row(draw, item, scale, choice, module, noise_seconds, narrow, label, left, right):
    height = NARROW_ROW if narrow else ROW
    draw.open_row(height, item_tip(item, choice), scope=MODEL, name=item.key, solver=series_key(item.series))
    kind, quantity = solver_kind(item.series), choice.quantity
    name = short_name(item.entry, module)
    if narrow:
        draw.text(0.0, draw.y + 13.0, name, draw.width * 0.55, bold=True, halo=True)
        draw.rect(draw.width * 0.57, draw.y + 5.0, 8.0, 8.0, kind, 2.0)
        draw.text(draw.width * 0.57 + 12.0, draw.y + 13.0, solver_text(item.series), draw.width * 0.43 - 12.0, SMALL, 'ink2',
                  halo=True)
        y = draw.y + 33.0
    else:
        draw.text(0.0, draw.y + 14.0, name, label)
        draw.rect(0.0, draw.y + 20.0, 8.0, 8.0, kind, 2.0)
        draw.text(12.0, draw.y + 28.0, solver_text(item.series), label - 12.0, SMALL, 'ink2')
        y = draw.y + ROW / 2
    if item.compared:
        _marks(draw, item, scale, choice, noise_seconds, y, kind)
    else:
        text = {NOT_COMPARABLE: reasons(item), NO_EARLIER: '',
                NOT_COMPLETED: _last_completed(item, choice)}[item.verdict]
        if item.verdict == NOT_COMPARABLE:
            text = f'{quantity_text(item.base, quantity)} before, not compared: {text}'
        draw.text(left, y + 4.0, text, right - left, SMALL, 'ink2')
    now = '' if item.verdict == NOT_COMPLETED else quantity_text(item.now, quantity)
    draw.text(right + 12.0 + NOW_WIDTH - 6.0, y + 4.0, now, anchor='end')
    draw.text(right + 12.0 + NOW_WIDTH + 4.0, y + 4.0, change_text(item, quantity), draw.width - right - NOW_WIDTH - 14.0,
              bold=item.verdict in (SLOWER, FASTER, NOT_COMPLETED))
    draw.close_row()
    draw.y += height


def _marks(draw, item, scale, choice, noise_seconds, y, kind):
    """First, previous and current run of a compared item on the axis, over the noise around the one compared with."""
    if not item.base or item.now is None:
        return
    unit = item.base if choice.axis == 'change' else 1.0
    base, now = item.base / unit, item.now / unit
    if choice.quantity == 'seconds':
        low, high = noise_range(item.base, item.series['noise_ratio'], noise_seconds)
        x0, x1 = scale.place(low / unit), scale.place(high / unit)
        draw.rect(x0, y - 11.0, x1 - x0, 22.0, 'band', 2.0)
    draw.line(scale.place(base), y, scale.place(now), y, kind, 2.0, 0.55)
    first, previous = (base, item.other) if choice.against == FIRST else (item.other, base)
    if choice.against == FIRST:
        previous = previous / unit if previous else None
    else:
        first = first / unit if first else None
    if previous:
        draw.tick(scale.place(previous), y)
    draw.dot(scale.place(now), y, kind)
    if first:
        draw.ring(scale.place(first), y)


def noise_range(seconds, ratio, floor) -> tuple:
    """(low, high): from where on a change of `seconds` counts."""
    return max(min(seconds / ratio, seconds - floor), 0.0), max(seconds * ratio, seconds + floor)


# ---- one model ----
def model_chart(entry, choice, series, noise_seconds, width, themed=True, lines=()) -> str:
    """The run time with every solver, then the boxes of the solve flow with one of them."""
    draw = _start(width, themed, lines)
    if not themed:
        _picture_table(draw, series, choice)
    _legend(draw, [item_of(entry, one, choice.against) for one in entry['series']], themed, choice)
    many = len(entry['series']) > 1
    draw.heading('Run time with each solver' if many else 'Run time',
                 'Click a solver to see its boxes below' if many and themed else '')
    rows = []
    for one in entry['series']:
        item = item_of(entry, one, choice.against)
        done = item.verdict != NOT_COMPLETED
        rows.append({'title': solver_text(one), 'kind': solver_kind(one), 'now': item.now if done else None,
                     'failed': None if done else item.now, 'sub': _sub_text(item, choice),
                     'base': item.base if item.verdict in (*COMPARED, NOT_COMPLETED) else None, 'other': item.other,
                     'noise': one['noise_ratio'], 'value': format_seconds(item.now) if done else '',
                     'change': change_text(item), 'loud': item.verdict in (SLOWER, FASTER, NOT_COMPLETED), 'count': '',
                     'selected': many and one is series, 'data': {'pick': series_key(one)}, 'tip': '\n'.join(
                         [solver_text(one), *(run_line(one, name) for name in (FIRST, PREVIOUS, 'current')),
                          noise_text(one)])})
    _bars(draw, rows, choice, noise_seconds)
    if series['current']['steps']:
        found, (small, seconds) = boxes_of(series, choice)
        draw.y += 12.0
        failed = '' if series['current']['status'] == 'completed' else ', of the run that did not complete'
        draw.heading(f'Boxes of the solve flow{f" with {solver_text(series)}" if many else ""}{failed}',
                     'Click a box to look into it' if themed else '')
        kind = solver_kind(series)
        rows = [{'title': row['title'], 'kind': kind if row['solver'] else 'other', 'now': row['now'], 'failed': None,
                 'sub': row['method'] or '', 'base': row['base'], 'other': row['other'], 'noise': series['noise_ratio'],
                 'value': format_seconds(row['now']), 'change': box_change(row), 'loud': row['verdict'] in (SLOWER, FASTER),
                 'count': iterations_text(row), 'selected': False, 'data': {'box': row['key']}, 'tip': _box_tip(row, choice)}
                for row in found]
        _bars(draw, rows, choice, noise_seconds)
        if small:
            draw.text(0.0, draw.y + 12.0, f'and {small} small boxes, together {format_seconds(seconds)}', draw.width, SMALL,
                      'ink2')
            draw.y += 20.0
    return draw.svg(0.0 if themed else PICTURE_MARGIN)


def _sub_text(item, choice) -> str:
    if item.verdict != NOT_COMPARABLE:
        return ''
    return f'{format_seconds(item.base)} before, not compared: {reasons(item)}'


def _box_tip(row, choice) -> str:
    third = FIRST if choice.against == PREVIOUS else PREVIOUS
    lines = [row['title'], row['method'] or '', f"current: {format_seconds(row['now'])}"]
    for name, value in ((choice.against, row['base']), (third, row['other'])):
        lines.append(f"{name}: {format_seconds(value) if value is not None else 'not comparable or none'}")
    if row['verdict'] is not None:
        lines.append(f'{box_change(row)} against {AGAINST_WORDS[choice.against]}')
    if row['iterations'] is not None:
        lines.append(f'iterations: {iterations_text(row)}')
    return '\n'.join(filter(None, lines))


def _bars(draw, rows, choice, noise_seconds):
    """Rows of a bar (now) with the marks of the two earlier runs, on one axis from zero."""
    narrow = draw.width < NARROW
    label = 0.0 if narrow else min(280.0, 0.32 * draw.width)
    counts = any(row['count'] for row in rows) and not narrow
    left, right = label + 14.0 if label else 2.0, draw.width - NOW_WIDTH - CHANGE_WIDTH - (92.0 if counts else 0.0) - 12.0
    values = [value for row in rows for value in (row['now'], row['failed'], row['base'], row['other'])]
    scale = _LinearScale(values, left, right, 3 if narrow else 5)
    if counts:
        draw.text(draw.width, draw.y + 4.0, 'iterations', size=SMALL, role='ink2', anchor='end')
        draw.y += 8.0
    start, top = len(draw.parts), draw.y
    for row in rows:
        height = NARROW_ROW if narrow else ROW
        draw.open_row(height, row['tip'], **row['data'])
        if row['selected']:
            draw.rect(-0.0, draw.y + 4.0, 3.0, height - 8.0, 'ink', 1.0)
        inset = 8.0 if row['selected'] else 0.0
        if narrow:
            draw.text(inset, draw.y + 13.0, row['title'], draw.width, bold=True, halo=True)
            y = draw.y + 33.0
        elif row['sub'] and row['base'] is not None or row['sub'] and row['count'] != '' or row['data'].get('box') and row['sub']:
            draw.text(inset, draw.y + 14.0, row['title'], label - inset)
            draw.text(inset, draw.y + 28.0, row['sub'], label - inset, SMALL, 'ink2')
            y = draw.y + ROW / 2
        else:
            y = draw.y + ROW / 2
            draw.text(inset, y + 4.0, row['title'], label - inset)
        if row['base'] is not None and row['now'] is not None:
            low, high = noise_range(row['base'], row['noise'], noise_seconds)
            draw.rect(scale.place(low), y - 11.0, scale.place(high) - scale.place(low), 22.0, 'band', 2.0)
        if row['now'] is not None:
            draw.bar(scale.left, scale.place(row['now']), y, row['kind'])
        if row['failed'] is not None:
            draw.cross(scale.place(row['failed']), y)
        first, previous = (row['base'], row['other']) if choice.against == FIRST else (row['other'], row['base'])
        if previous is not None:
            draw.tick(scale.place(previous), y)
        if first is not None:
            draw.ring(scale.place(first), y)
        if row['sub'] and 'pick' in row['data'] and row['now'] is not None:   # why it is not compared, behind the bar
            x = scale.place(row['now']) + 8.0
            if right - x > 120.0:
                draw.text(x, y + 4.0, row['sub'], right - x, SMALL, 'ink2')
        x = right + 12.0 + NOW_WIDTH
        draw.text(x - 6.0, y + 4.0, row['value'], anchor='end')
        draw.text(x + 4.0, y + 4.0, row['change'], CHANGE_WIDTH - 4.0, bold=row['loud'])
        if counts:
            draw.text(draw.width, y + 4.0, row['count'], size=SMALL, role='ink2', anchor='end')
        draw.close_row()
        draw.y += height
    draw.parts[start:start] = _grid(draw, scale, top, draw.y)
    draw.y += AXIS


def _picture_table(draw, series, choice):
    """First, previous and current in words, for a picture (the page has them as a table)."""
    step = min(190.0, draw.width / 5)
    for texts in (('', 'First', 'Previous', 'Current', f'Against {choice.against}'), *model_rows(series, choice)):
        for place, text in enumerate(texts):
            draw.text(place * step, draw.y + 14.0, text, step - 8.0, role='ink2' if not texts[0] or not place else 'ink')
        draw.y += 19.0
    draw.text(0.0, draw.y + 16.0, explanation(series, choice)[0], draw.width)
    draw.y += 30.0


# ---- all modules ----
def modules_chart(rows, choice, width, themed=True, lines=()) -> str:
    """Per module: every model whose time changed at the size of its change, the range of those within the noise, the sum
    and the numbers of what is slower, faster, not comparable or failed."""
    draw = _start(width, themed, lines)
    narrow = draw.width < NARROW + 100.0
    label = 0.0 if narrow else 130.0
    numbers = [(SLOWER, 38.0), (SAME, 44.0), (FASTER, 38.0), (NOT_COMPARABLE, 38.0), (NOT_COMPLETED, 38.0)]
    sums = 196.0
    left = label + 14.0 if label else 8.0
    right = draw.width - 10.0 if narrow else draw.width - sums - sum(size for _name, size in numbers) - 16.0
    height = 78.0 if narrow else 52.0
    items = [item for row in rows for item in row['items'] if item.compared]
    scale = _RatioScale([item.ratio for item in items], left, right)
    _change_legend(draw)
    if not narrow:
        x = right + 16.0
        for name, size in numbers:
            draw.text(x + size - 8.0, draw.y + 12.0, VERDICTS[name][0], anchor='end', role='ink2')
            x += size
        draw.text(x + 8.0, draw.y + 12.0, 'sum before → now', size=SMALL, role='ink2')
        draw.y += 18.0
    start, top = len(draw.parts), draw.y
    for row in rows:
        _module_row(draw, row, scale, choice, narrow, height, right, numbers)
    draw.parts[start:start] = _grid(draw, scale, top, draw.y, 1.0)
    draw.y += AXIS
    return draw.svg(0.0 if themed else PICTURE_MARGIN)


def _module_row(draw, row, scale, choice, narrow, height, right, numbers):
    number, before, now = row['sum']
    total = f'{format_seconds(before)} → {format_seconds(now)}  {ratio_text(now / before) if before else ""}' if number else 'nothing to compare'
    counts = ', '.join(f'{row["counts"][name]} {verdict_word(name)}' for name in VERDICTS if row['counts'][name])
    draw.open_row(height, f'{row["name"]}: {len(row["items"])} models\n{counts}\n{number} compared: {total}', scope='module',
                  name=row['name'])
    if narrow:
        draw.text(0.0, draw.y + 15.0, f'{row["name"]} ({len(row["items"])})', draw.width * 0.45, bold=True, halo=True)
        draw.text(draw.width, draw.y + 15.0, total, anchor='end', halo=True)
        signs = '  '.join(f'{VERDICTS[name][0]} {row["counts"][name]}' for name, _size in numbers if row['counts'][name])
        draw.text(0.0, draw.y + 30.0, signs, draw.width, SMALL, 'ink2', halo=True)
        low = draw.y + height - 6.0
    else:
        draw.text(0.0, draw.y + 24.0, row['name'], 130.0, bold=True)
        draw.text(0.0, draw.y + 39.0, f'{len(row["items"])} model{"s" if len(row["items"]) != 1 else ""}', 130.0, SMALL, 'ink2')
        low = draw.y + height - 6.0
        x = right + 16.0
        for name, size in numbers:
            count = row['counts'][name]
            draw.text(x + size - 8.0, draw.y + 30.0, str(count) if count else '·', anchor='end',
                      role='ink' if count else 'ink2', bold=bool(count) and name in (SLOWER, NOT_COMPLETED))
            x += size
        draw.text(x + 8.0, draw.y + 30.0, total, draw.width - x - 8.0)
    draw.close_row()
    draw.line(0.0, draw.y + height, draw.width, draw.y + height, 'grid')
    _changes(draw, row['items'], scale, choice, low, 4)
    draw.y += height


def _changes(draw, items, scale, choice, low, most):
    """The changed models as triangles, stacked from the row's base line, and the range of those within the noise."""
    same = [item.ratio for item in items if item.verdict == SAME and item.ratio]
    if same:
        x0, x1 = scale.place(min(same)), scale.place(max(same))
        draw.rect(x0 - 1.0, low - 9.0, x1 - x0 + 2.0, 9.0, 'other', 2.0)
    stacks = {}
    for item in sorted((item for item in items if item.verdict in (SLOWER, FASTER)), key=lambda item: item.ratio or 0.0):
        x = scale.place(item.ratio or 1.0)
        stacks.setdefault(round((x - scale.left) / 11.0), []).append(item)
    for column, members in stacks.items():
        x = min(max(scale.left + 11.0 * column, scale.left), scale.right)
        for place, item in enumerate(members[:most] if len(members) <= most else members[:most - 1]):
            y = low - 5.0 - 10.5 * place
            if draw.themed:
                tip = html.escape(f'{short_name(item.entry)}\n{item_tip(item, choice)}')
                draw.parts.append(f'<g class="perf-mark" data-scope="model" data-name="{html.escape(item.key)}" data-tip="{tip}">'
                                  f'<rect class="hit" x="{x - 7:.1f}" y="{y - 6:.1f}" width="14" height="12"/>')
            draw.triangle(x, y, item.verdict == SLOWER, item.verdict)
            if draw.themed:
                draw.parts.append('</g>')
        if len(members) > most:
            draw.text(x, low - 10.5 * (most - 1) - 1.0, f'+{len(members) - most + 1}', size=10.0, anchor='middle', role='ink2')


# ---- heading of a picture, legends ----
def _start(width, themed, lines) -> _Drawing:
    draw = _Drawing(width, themed)
    for place, line in enumerate(lines):
        draw.text(0.0, draw.y + 15.0, line, draw.width, 15.0 if not place else SIZE, 'ink' if not place else 'ink2', bold=not place)
        draw.y += 22.0 if not place else 17.0
    draw.y += 6.0 if lines else 0.0
    return draw


def _legend(draw, items, themed, choice):
    """The marks of the three runs, the noise, and the kinds of solvers that are drawn."""
    entries = [('ring', 'first run'), ('tick', 'previous run'), ('dot', 'current run')]
    if choice.quantity == 'seconds':
        entries.append(('band', f'noise around {AGAINST_WORDS[choice.against]}'))
    if any(item.verdict == NOT_COMPLETED for item in items) and choice.scope == MODEL:
        entries.append(('cross', 'did not complete'))
    shown = {solver_kind(item.series) for item in items}
    entries += [(kind, text) for kind, text in KIND_TEXTS.items() if kind in shown]
    _legend_row(draw, entries)


def _change_legend(draw):
    _legend_row(draw, [('up', 'slower, one model each'), ('down', 'faster, one model each'),
                       ('range', 'models within the noise: lowest to highest')])


def _legend_row(draw, entries):
    x, y = 2.0, draw.y + 11.0
    for mark, text in entries:
        size = 20.0 + CHAR * SMALL * len(text)
        if x > 2.0 and x + size > draw.width:
            x, y = 2.0, y + 19.0
        if mark == 'ring':
            draw.ring(x + 6.0, y)
        elif mark == 'tick':
            draw.tick(x + 6.0, y, 7.0)
        elif mark == 'dot':
            draw.parts.append(f'<circle cx="{x + 6:.1f}" cy="{y:.1f}" r="4.5" fill="{draw.paint("ink2")}"/>')
        elif mark == 'cross':
            draw.cross(x + 6.0, y)
        elif mark in ('up', 'down'):
            draw.triangle(x + 6.0, y, mark == 'up', SLOWER if mark == 'up' else FASTER)
        elif mark == 'range':
            draw.rect(x, y - 4.5, 13.0, 9.0, 'other', 2.0)
        elif mark == 'band':
            draw.rect(x - 1.0, y - 7.0, 14.0, 14.0, 'band', 2.0)
        else:
            draw.rect(x + 1.0, y - 5.0, 10.0, 10.0, mark, 2.0)
        draw.text(x + 17.0, y + 4.0, text, size=SMALL, role='ink2')
        x += size + 16.0
    draw.y = y + 16.0


def picture_lines(choice, result, count) -> list:
    """The heading of a saved picture: what is shown, against what, when it was made."""
    name = {ALL: 'all modules' if not choice.is_list else 'all models', 'module': f'module {choice.name}'}.get(
        choice.scope, result['scope']['name'])
    lines = [f'Performance: {name}', f"{QUANTITIES[choice.quantity]}, now against {AGAINST_WORDS[choice.against]}; "
                                     f"made {result['created'][:16]}"]
    return [*lines, count] if count else lines
