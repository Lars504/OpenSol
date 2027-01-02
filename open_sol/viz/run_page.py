"""The page of a whole run (run_page.html), one self-contained file: title and description, errors and warnings, the
field player with a choice of the cases, pictures, points of named runs, the curves and the table of values. The texts
and tables are HTML written here, every text of the model escaped (only the description arrives as safe HTML); the
players are the pages of field_viewer, mode_player, film_viewer and curve_viewer in iframes, collected in a
page_common.PageParts. viz never imports model or api: api.run_page hands over plain data."""
import html
import math
from dataclasses import dataclass, field
from pathlib import Path

from .common import ZERO_CELSIUS
from .page_common import data_text, write_page

TEMPLATE_FILE = 'run_page.html'
_TITLE, _BODY, _PARTS = '<!--__RUN_TITLE__-->', '<!--__RUN_BODY__-->', '<!--__RUN_PARTS__-->'
_SHOWN_TEXTS = 4       # errors or warnings listed at once, the others folded
_LONG_TEXT = 260       # characters from which one is folded
MET, MISSED, UNKNOWN = 'met', 'missed', 'unknown'


@dataclass
class Number:
    """A number of a table: value (None or nan: 'n/a'), verdict MET | MISSED | UNKNOWN against its limits or '';
    temperature: an absolute one in K, which the page also shows in degrees C."""
    value: float | None
    verdict: str = ''
    temperature: bool = False


@dataclass
class ByUnit:
    """A text beside temperatures (a unit, limits): what it reads with them in K and in degrees C."""
    kelvin: str
    celsius: str


@dataclass
class Column:
    """Head of a table column: its name, a small second line (the unit, the limits: str or ByUnit), text: words, not numbers."""
    name: str
    small: str | ByUnit = ''
    text: bool = False


@dataclass
class Dots:
    """One quantity of runs that have names: rows [(run, Number)], drawn as a point each over one axis with its
    limits; small: its unit and limits in words, as Column.small."""
    name: str
    small: str | ByUnit
    lower: float | None
    upper: float | None
    rows: list


@dataclass
class Picture:
    """A drawing of the page: svg: an <svg> element of viz whose texts take the colour of the page (currentColor)."""
    name: str
    small: str
    svg: str


@dataclass
class RunPage:
    """What the page shows, plain data. description: (first paragraph, the rest), safe HTML. cases [(label, part index)]
    of the field player, case_name what they differ in; field_notes, curve_notes, table_notes, footer: texts. pictures
    [Picture] under the heading pictures_name, picture_notes: texts. curves: the part index of the curve page or None;
    dots [Dots]; columns [Column] and rows [[str | ByUnit | Number]] of the values under the heading values_name;
    across: (heading, columns, rows) of the values across a sweep, above them; tables: the same and notes of further
    tables (a fit, the starts of a shape search), also above. temperature_unit: 'K' | 'C' the page opens with, None =
    the one the browser remembers (K at first)."""
    title: str
    facts: list = field(default_factory=list)
    description: tuple = ('', '')
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    cases: list = field(default_factory=list)
    case_name: str = 'Case'
    field_notes: list = field(default_factory=list)
    curves: int | None = None
    curve_notes: list = field(default_factory=list)
    dots: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    table_notes: list = field(default_factory=list)
    across: tuple = ()
    tables: list = field(default_factory=list)
    footer: list = field(default_factory=list)
    temperature_unit: str | None = None
    pictures: list = field(default_factory=list)
    pictures_name: str = ''
    picture_notes: list = field(default_factory=list)
    values_name: str = 'Derived values'


def write_run_page(path, page, parts) -> str:
    """Write a RunPage with the PageParts its cases and curves name; returns the path (.html added when missing)."""
    text = (Path(__file__).resolve().parent / TEMPLATE_FILE).read_text(encoding='utf-8')
    for marker in (_TITLE, _BODY, _PARTS):
        if text.count(marker) != 1:
            raise RuntimeError(f'{TEMPLATE_FILE} holds {marker} {text.count(marker)} times, not once')
    before, rest = text.split(_TITLE)
    head, rest = rest.split(_BODY)
    middle, after = rest.split(_PARTS)
    sections = [_header(page), _messages('error', page.errors), _messages('warning', page.warnings), _player(page),
                _pictures(page), _dots(page.dots), _curves(page), _values(*page.across),
                *(_values(*table) for table in page.tables),
                _values(page.values_name, page.columns, page.rows, page.table_notes),
                f"<footer>{_notes(page.footer, '')}</footer>" if page.footer else '']
    scripts = [f'<script type="application/json" id="opening">{data_text({"temperature": page.temperature_unit})}'
               '</script>',
               f'<script type="application/json" id="templates">{data_text(parts.templates)}</script>']
    scripts += [f'<script type="application/json" id="part-{index}" data-page="{template}">{data}</script>'
                for index, (template, data) in enumerate(parts.parts)]
    return write_page(path, ''.join([before, html.escape(page.title), head, '\n'.join(filter(None, sections)), middle,
                                     '\n'.join(scripts), after]))


def number_text(value) -> str:
    """'0.00123457', 'inf', 'n/a' of None or nan."""
    return 'n/a' if value is None or math.isnan(value) else f'{value:.6g}'


def limits_text(lower, upper) -> str:
    """'0.1 to 0.5', 'at least 0.1', 'at most 0.5', '' without limits."""
    if lower is not None and upper is not None:
        return f'{number_text(lower)} to {number_text(upper)}'
    if lower is not None:
        return f'at least {number_text(lower)}'
    return '' if upper is None else f'at most {number_text(upper)}'


def _text(value) -> str:
    """HTML of a str, Number (without its verdict) or ByUnit: temperatures in both units, of which the page shows one."""
    if isinstance(value, Number):
        kelvin = number_text(value.value)
        if not value.temperature or value.value is None:
            return html.escape(kelvin)
        value = ByUnit(kelvin, number_text(round(value.value - ZERO_CELSIUS, 9)))
    if isinstance(value, ByUnit):
        return (f'<span class="in-k">{html.escape(value.kelvin)}</span>'
                f'<span class="in-c">{html.escape(value.celsius)}</span>')
    return html.escape(value)


def _notes(texts, css=' class="note"') -> str:
    return ''.join(f'<p{css}>{html.escape(text)}</p>' for text in texts)


def _header(page):
    first, rest = page.description
    about = first + (f'<details><summary>More about the model</summary>{rest}</details>' if rest else '')
    return (f'<header><div><h1>{html.escape(page.title)}</h1><p class="facts">'
            f'{html.escape(" · ".join(page.facts))}</p></div>'
            '<div class="buttons"><select id="temperature" hidden title="Unit of the temperatures on this page; the data '
            'stay in K, a difference such as a rise too"><option value="K">K</option><option value="C">°C</option>'
            '</select><button id="theme" title="Light / dark">Theme</button></div></header>'
            + (f'<div class="about">{about}</div>' if about else ''))


def _messages(what, texts):
    if not texts:
        return ''

    def item(text):
        shown = html.escape(text)
        if len(text) > _LONG_TEXT:
            shown = f'<details><summary>{html.escape(text[:_LONG_TEXT - 40].rstrip())} ...</summary>{shown}</details>'
        return f'<li>{shown}</li>'
    items = [item(text) for text in texts]
    folded = items[_SHOWN_TEXTS:]
    more = f"<details><summary>{len(folded)} more</summary><ul>{''.join(folded)}</ul></details>" if folded else ''
    return (f'<section class="card told {what}s"><h2>{len(texts)} {what}{"" if len(texts) == 1 else "s"}</h2>'
            f"<ul>{''.join(items[:_SHOWN_TEXTS])}</ul>{more}</section>")


def _player(page):
    if not page.cases and not page.field_notes:
        return ''
    bar, frame = '', ''
    if len(page.cases) > 1:
        options = ''.join(f'<option value="{part}">{html.escape(label)}</option>' for label, part in page.cases)
        bar = (f'<label for="case">{html.escape(page.case_name)}</label><select id="case">{options}</select>'
               '<button class="step" id="previous" title="Previous case">&#8592;</button>'
               '<button class="step" id="next" title="Next case">&#8594;</button>')
    elif page.cases and page.cases[0][0]:
        bar = f'<span>{html.escape(page.cases[0][0])}</span>'
    if page.cases:
        frame = f'<iframe id="view" title="Field player" allowfullscreen data-part="{page.cases[0][1]}"></iframe>'
    return f'<section><div class="bar"><h2>Field</h2>{bar}</div>{_notes(page.field_notes)}{frame}</section>'


def _pictures(page):
    if not page.pictures:
        return ''
    blocks = ''.join(f'<div class="card picture"><h3>{html.escape(item.name)} <small>{html.escape(item.small)}</small></h3>'
                     f'{item.svg}</div>' for item in page.pictures)
    return (f'<section><div class="bar"><h2>{html.escape(page.pictures_name)}</h2></div>{_notes(page.picture_notes)}'
            f'<div class="plots">{blocks}</div></section>')


def _curves(page):
    if page.curves is None and not page.curve_notes:
        return ''
    frame = '' if page.curves is None else f'<iframe id="curves" title="Curves" data-part="{page.curves}"></iframe>'
    return f'<section><div class="bar"><h2>Curves</h2></div>{_notes(page.curve_notes)}{frame}</section>'


def _number(number) -> str:
    """The number with its verdict in words."""
    words = {MET: 'limit met', MISSED: 'limit missed', UNKNOWN: 'not known'}
    mark = f'<span class="mark {number.verdict}">{words[number.verdict]}</span>' if number.verdict else ''
    return _text(number) + mark


def _dots(plots):
    """A row per run with a point each, over one axis per quantity from its lowest to its highest value or limit."""
    blocks = []
    for plot in plots:
        limits = [value for value in (plot.lower, plot.upper) if value is not None]
        known = [number.value for _, number in plot.rows if number.value is not None and math.isfinite(number.value)]
        if not known:
            continue
        low, high = min(known + limits), max(known + limits)

        def place(value):
            return 50.0 if high == low else 100.0 * (value - low) / (high - low)
        ends = [0.0 if plot.lower is None else place(plot.lower), 100.0 if plot.upper is None else place(plot.upper)]
        band = (f'<i style="left:{ends[0]:.2f}%;width:{ends[1] - ends[0]:.2f}%"></i>' if limits else '') + ''.join(
            f'<b style="left:{place(value):.2f}%"></b>' for value in limits)
        rows = ''.join(
            f'<div class="row" title="{html.escape(f"{run}: {number_text(number.value)}", quote=True)}'
            + (' K">' if number.temperature else '">')
            + f'<div>{html.escape(run)}</div><div class="track">{band}'
            + (f'<span class="{number.verdict}" style="left:{place(number.value):.2f}%"></span>'
               if number.value is not None and math.isfinite(number.value) else '')
            + f'</div><div>{_number(number)}</div></div>' for run, number in plot.rows)
        blocks.append(f'<div class="card dots"><h3>{html.escape(plot.name)} <small>{_text(plot.small)}</small></h3>'
                      f'<div class="rows">{rows}</div></div>')
    if not blocks:
        return ''
    return f"<section><div class=\"bar\"><h2>Runs compared</h2></div><div class=\"plots\">{''.join(blocks)}</div></section>"


def _values(heading='', columns=(), rows=(), notes=()):
    if not rows:
        return ''
    head = ''.join(f'<th{" class=text" if column.text else ""}>{html.escape(column.name)}'
                   f'<small>{_text(column.small)}</small></th>' for column in columns)
    rows = ''.join('<tr>' + ''.join(
        f'<td>{_number(cell)}</td>' if isinstance(cell, Number) else f'<td class="text">{_text(cell)}</td>'
        for cell in row) + '</tr>' for row in rows)
    return (f'<section><div class="bar"><h2>{html.escape(heading)}</h2></div>{_notes(notes)}<div class="card scroll">'
            f'<table class="values"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div></section>')
