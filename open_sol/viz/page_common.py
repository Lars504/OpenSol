"""Writing the self-contained web pages (mode_player.html, field_viewer.html, film_viewer.html,
curve_viewer.html): `write_data_page` splices page_common.js (the JavaScript the pages share) and the page data into a
page template and writes it in one step, or hands both to a `PageParts` for the page of a whole run (viz.run_page);
`common_script` is page_common.js's text for other users (the web GUI serves its video recorder as /static/video.js);
`figure_settings` checks the Plot settings a page opens with, `figure_rules` hands the same rules to the page."""
import json
import math
import re
from pathlib import Path

COMMON_FILE = 'page_common.js'
COMMON_MARKER = '/*__PAGE_COMMON__*/'
_HERE = Path(__file__).resolve().parent
OUTER_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')   # faces a page's mirror planes may lie on

# Plot settings of the pages (each page's panel edits the same keys; the page reads these rules from DATA.figure_rules)
FIGURE_CHOICES = {
    'title': ('top_left', 'top_center', 'top_right', 'off'),                     # heading: frame label and field
    'colorbar': ('bottom_right', 'bottom_left', 'top_right', 'top_left', 'right', 'left', 'top', 'bottom', 'off'),
    'horizontal_axis': ('bottom', 'top'),                                        # axis labels of a face-on map
    'vertical_axis': ('left', 'right'),
    'scale_bar': ('off', 'on'),                                                  # on: in place of the axes
    'scale_bar_color': ('auto', 'white', 'black'),
    'legend_color': ('auto', 'white', 'black'),                                  # material legend text
    'background': ('theme', 'white'),
    'export_scale': (1, 2, 4),                                                   # PNG pixels per screen pixel
    'contour_labels': ('on', 'off'),                                             # values written into labelled lines
    'contour_label_every': ('auto', 1, 2, 3, 4, 5, 10),                          # contour lines per labelled one
    'temperature_unit': ('K', 'C'),                                              # shown absolute temperatures
}
FIGURE_RANGES = {'font_size': (6.0, 40.0), 'title_size': (8.0, 72.0),            # CSS px
                 'colorbar_length': (0.1, 1.0),                                  # fraction of the view side
                 'contour_width': (0.5, 8.0)}                                    # CSS px, the ordinary contour lines
FIGURE_LIMITS = ('color', 'x', 'y', 'z')   # <name>_min / <name>_max: colour limits (field unit), axis limits (m; of
#                                            curves: the unit of the values)
FIGURE_LENGTHS = ('scale_bar_length',)     # positive lengths (m)
FIGURE_VALUES = ('contour_step',)          # positive values in the field unit (contour_step: the interval between
#                                            contour lines on a linear colour scale; None = automatic)
FIGURE_COLORS = {'contour_color': ('auto', 'black', 'white')}   # one of the words or '#rrggbb'
FIGURE_MATERIALS = 'materials'             # {material name: {'color': '#rrggbb', 'alpha': 0 .. 1}} (each key optional)
_LIMIT_KEYS = tuple(f'{name}_{end}' for name in FIGURE_LIMITS for end in ('min', 'max'))
FIGURE_KEYS = (*FIGURE_CHOICES, *FIGURE_RANGES, *_LIMIT_KEYS, *FIGURE_LENGTHS, *FIGURE_VALUES, *FIGURE_COLORS,
               FIGURE_MATERIALS)
_HEX_COLOR = re.compile(r'#[0-9a-fA-F]{6}')


def figure_rules(keys=FIGURE_KEYS) -> dict:
    """The JSON rules of the Plot settings `keys` a page offers (its DATA.figure_rules)."""
    return {'choices': {key: choices for key, choices in FIGURE_CHOICES.items() if key in keys},
            'ranges': {key: limits for key, limits in FIGURE_RANGES.items() if key in keys},
            'limits': [name for name in FIGURE_LIMITS if f'{name}_min' in keys],
            'lengths': [key for key in FIGURE_LENGTHS if key in keys],
            'values': [key for key in FIGURE_VALUES if key in keys],
            'colors': {key: words for key, words in FIGURE_COLORS.items() if key in keys}}


def figure_settings(figure, keys=FIGURE_KEYS) -> dict:
    """The checked Plot settings {key: value} of a page offering `keys` (None values = automatic, dropped); ValueError
    for a key it does not offer, a value outside its choices / range, min >= max or a malformed material entry
    (viewer_data checks the material names against the page's)."""
    figure = dict(figure or {})
    unknown = sorted(set(figure) - set(keys))
    if unknown:
        raise ValueError(f"unknown figure setting(s) {', '.join(map(repr, unknown))}; this page takes: "
                         f"{', '.join(keys)}")
    checked = {}
    for key, value in figure.items():
        if value is None:
            continue
        if key == FIGURE_MATERIALS:
            materials = _material_settings(value)
            if materials:
                checked[key] = materials
            continue
        if key in FIGURE_COLORS:
            if not isinstance(value, str) or (value not in FIGURE_COLORS[key] and not _HEX_COLOR.fullmatch(value)):
                raise ValueError(f"figure setting {key} = {value!r} is not one of {FIGURE_COLORS[key]} or '#rrggbb'")
            checked[key] = value.lower()
            continue
        if key in FIGURE_CHOICES:
            if isinstance(value, bool) or value not in FIGURE_CHOICES[key]:
                raise ValueError(f'figure setting {key} = {value!r} is not one of {FIGURE_CHOICES[key]}')
            checked[key] = value if isinstance(value, str) else int(value)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f'figure setting {key} = {value!r} is not a number') from None
        if not math.isfinite(number):
            raise ValueError(f'figure setting {key} = {value!r} is not finite')
        if key in FIGURE_RANGES and not FIGURE_RANGES[key][0] <= number <= FIGURE_RANGES[key][1]:
            raise ValueError(f'figure setting {key} = {number:g} is outside {FIGURE_RANGES[key]}')
        if key in FIGURE_LENGTHS and not number > 0.0:
            raise ValueError(f'figure setting {key} = {number:g} is not a positive length')
        if key in FIGURE_VALUES and not number > 0.0:
            raise ValueError(f'figure setting {key} = {number:g} is not a positive value')
        checked[key] = number
    for name in FIGURE_LIMITS:
        low, high = checked.get(f'{name}_min'), checked.get(f'{name}_max')
        if low is not None and high is not None and not low < high:
            raise ValueError(f'figure settings {name}_min = {low:g} is not below {name}_max = {high:g}')
    return checked


def _material_settings(value) -> dict:
    """Checked FIGURE_MATERIALS {name: {'color': '#rrggbb', 'alpha': float}} (None entries and values dropped)."""
    if not isinstance(value, dict):
        raise ValueError(f"figure setting {FIGURE_MATERIALS} must be {{material name: {{'color': '#rrggbb', "
                         f"'alpha': 0 .. 1}}}}, got {type(value).__name__}")
    checked = {}
    for name, entry in value.items():
        if entry is None:
            continue
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ValueError(f"figure setting {FIGURE_MATERIALS}[{name!r}] must be a dict {{'color': '#rrggbb', "
                             "'alpha': 0 .. 1}")
        unknown = sorted(set(entry) - {'color', 'alpha'})
        if unknown:
            raise ValueError(f"figure setting {FIGURE_MATERIALS}[{name!r}]: unknown key(s) {unknown}; known: "
                             "'color', 'alpha'")
        style = {}
        if entry.get('color') is not None:
            if not isinstance(entry['color'], str) or not _HEX_COLOR.fullmatch(entry['color']):
                raise ValueError(f"figure setting {FIGURE_MATERIALS}[{name!r}] color {entry['color']!r} is not "
                                 "'#rrggbb'")
            style['color'] = entry['color'].lower()
        if entry.get('alpha') is not None:
            alpha = entry['alpha']
            if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 <= float(alpha) <= 1.0:
                raise ValueError(f"figure setting {FIGURE_MATERIALS}[{name!r}] alpha {alpha!r} is not in [0, 1]")
            style['alpha'] = float(alpha)
        if style:
            checked[name] = style
    return checked


class PageParts:
    """Keeps pages in memory instead of writing them: give it as the `path` of any write_* function of a page. parts
    [(template file, data text)], templates {template file: (page text without its data, the marker where they go)}:
    pages of one kind share their template. part_bytes: the largest data of one part, for the writers that can thin
    (viz.field_viewer), None = their own limits; case: words that name the shown case in the picture ('' = none)."""

    def __init__(self):
        self.parts, self.templates, self.part_bytes, self.case = [], {}, None, ''

    def add(self, template_file, data_marker, data, scripts=None):
        if template_file not in self.templates:
            self.templates[template_file] = (page_template(template_file, data_marker, scripts), data_marker)
        self.parts.append((template_file, data_text(data)))


def write_data_page(path, template_file, data_marker, data, scripts=None) -> str:
    """Write the page viz/<template_file> with its data (render_page) to path -> the written path; a PageParts as path
    takes them instead ('')."""
    if isinstance(path, PageParts):
        path.add(template_file, data_marker, data, scripts)
        return ''
    return write_page(path, render_page(template_file, data_marker, data, scripts))


def render_page(template_file, data_marker, data, scripts=None):
    """The text of a page: page_template with the data at data_marker."""
    return page_template(template_file, data_marker, scripts).replace(data_marker, data_text(data), 1)


def data_text(data) -> str:
    """JSON for a script element: every '<' as \\u003c (only strings hold one), so no '</script' and no '<!--'."""
    return json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')


def page_template(template_file, data_marker, scripts=None) -> str:
    """The text of the page viz/<template_file> with page_common.js at COMMON_MARKER and further scripts {marker: text},
    still with its data_marker; each marker must stand in the template exactly once."""
    template = (_HERE / template_file).read_text(encoding='utf-8')
    scripts = {COMMON_MARKER: common_script(), **(scripts or {})}
    for marker in (*scripts, data_marker):
        if template.count(marker) != 1:
            raise RuntimeError(f'{template_file} holds {marker} {template.count(marker)} times, not once')
    for marker, script in scripts.items():
        if '</script' in script.lower() or any(other in script for other in (*scripts, data_marker)):
            raise RuntimeError(f'the script for {marker} holds a closing script tag or a marker')
    for marker, script in scripts.items():   # before the data, which may hold any text, the markers too
        template = template.replace(marker, script, 1)
    return template


def common_script() -> str:
    """The text of page_common.js (read per call: an edited file shows without a restart)."""
    return (_HERE / COMMON_FILE).read_text(encoding='utf-8')


def write_page(path, text) -> str:
    """Write a page's text to path (.html added unless it ends in .html / .htm) through a .partial file, so no reader
    sees half a page; returns the path."""
    path = Path(path)
    if path.suffix.lower() not in ('.html', '.htm'):
        path = path.with_name(path.name + '.html')       # names such as film.path keep their dot
    partial = path.with_name(path.name + '.partial')
    partial.write_text(text, encoding='utf-8')
    partial.replace(path)
    return str(path)
