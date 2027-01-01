"""Settings box of a plot (tabs Axes / Curves / Labels / Exports, plot.js OSPlot.createControls): the PlotStyle editor
groups with labels, ranges and tooltips, the choice labels, the per-curve choices and defaults of the Curves tab and the
box's tips. The browser builds the box from `controls_definitions()` (GET /api/plot/controls)."""
from ..viz.common import CELSIUS
from ..viz.curve_figure import (LEGEND_LOCATIONS, SCALE_BAR_LOCATIONS, TEMPERATURE_UNITS, TICK_DIRECTIONS,
                                PlotStyle)
from .results_plots import SERIES_COLORS

MAX_FIXED_TICKS = 50   # a fixed tick step giving more major ticks than this falls back to automatic
CHOICES = {'tick_direction': TICK_DIRECTIONS, 'legend_location': LEGEND_LOCATIONS,
           'scale_bar_location': SCALE_BAR_LOCATIONS, 'temperature_unit': TEMPERATURE_UNITS}
SHARED_FIELDS = ('temperature_unit',)   # one choice for the curves and the canvas (web.app_settings keeps them equal)
CHOICE_LABELS = {
    'tick_direction': {'in': 'Inside', 'out': 'Outside'},
    'legend_location': {'best': 'Best place', 'upper right': 'Top right', 'upper left': 'Top left',
                        'lower left': 'Bottom left', 'lower right': 'Bottom right', 'outside right': 'Outside right',
                        'none': 'Hidden'},
    'scale_bar_location': {'lower left': 'Bottom left', 'lower right': 'Bottom right'},
    'temperature_unit': {'K': 'K', 'C': CELSIUS}}
# (group title, [(PlotStyle field, label, editor kind, editor options, tooltip)]); kinds: bool, float, int (options
# 'range' (min, max) and float 'step'), choice (CHOICES), font, text, color (option 'follows': '' = that field's colour)
LABEL_STYLE_GROUPS = (
    ('Text', (
        ('font_family', 'Font', 'font', {}, 'Font of every text. The export needs a font matplotlib finds.'),
        ('title', 'Title', 'text', {}, 'Title above the plot; empty = none.'),
        ('x_label', 'x label', 'text', {}, 'Replaces the horizontal axis label; the unit is still appended.'),
        ('y_label', 'y label', 'text', {}, 'Replaces the vertical axis label; the unit is still appended.'),
        ('label_size', 'Axis label size (pt)', 'float', {'range': (4.0, 40.0), 'step': 0.5}, ''),
        ('tick_label_size', 'Tick label size (pt)', 'float', {'range': (4.0, 40.0), 'step': 0.5}, ''),
        ('title_size', 'Title size (pt)', 'float', {'range': (4.0, 40.0), 'step': 0.5}, ''),
        ('si_prefix', 'Prefixed units', 'bool', {},
         'Linear axes show values in a prefixed unit (MHz) instead of powers of ten (1e6 Hz).'),
        ('temperature_unit', 'Temperatures in', 'choice', {},
         'Unit of temperatures in every curve, in the field view and in exported figures. Differences such as a '
         'rise, a logarithmic colour scale, tables and exported data stay in K.'))),
    ('Colours', (
        ('foreground', 'Axes and text', 'color', {}, ''),
        ('background', 'Background', 'color', {}, ''))),
)
AXIS_STYLE_GROUPS = (
    ('Axes and ticks', (
        ('axis_width', 'Axis line width (pt)', 'float', {'range': (0.0, 5.0), 'step': 0.1}, ''),
        ('tick_width', 'Tick width (pt)', 'float', {'range': (0.0, 5.0), 'step': 0.1}, ''),
        ('tick_length', 'Tick length (pt)', 'float', {'range': (0.0, 20.0), 'step': 0.5},
         'Major ticks; minor ticks are two thirds as long.'),
        ('tick_direction', 'Ticks', 'choice', {}, ''),
        ('minor_ticks', 'Minor ticks', 'bool', {}, 'Unlabelled ticks between the major ticks.'),
        ('boxed', 'Frame on all sides', 'bool', {}, 'Axis lines and ticks also at the top and right.'),
        ('grid', 'Grid', 'bool', {}, ''),
        ('grid_alpha', 'Grid opacity', 'float', {'range': (0.0, 1.0), 'step': 0.05}, ''))),
)
# scene plots (the model canvas) only, beside 'Axes and ticks'
SCALE_BAR_STYLE_GROUPS = (
    ('Scale bar', (
        ('scale_bar', 'Scale bar instead of axes', 'bool', {},
         'Hide the axes and show a bar of a round length in a corner of the view instead (on screen and in the '
         'exported figure).\n\nWhere the two directions are drawn at clearly different scales, for example a '
         'stretched view or a thin geometry, each direction gets its own bar. The status bar still shows the '
         'position under the cursor.'),
        ('scale_bar_location', 'Position', 'choice', {},
         'Corner the bar sits in: of the shown field or materials, or of the view when zoomed in.'),
        ('scale_bar_length', 'Longest length (% of view)', 'float', {'range': (5.0, 90.0), 'step': 5.0},
         'Share of the view the bar may span. The bar is the longest round length (1, 2 or 5 times a power of '
         'ten) that fits in it, so it changes in steps while zooming.'),
        ('scale_bar_width', 'Bar thickness (pt)', 'float', {'range': (0.25, 20.0), 'step': 0.25}, ''),
        ('scale_bar_line_color', 'Bar colour', 'color', {'follows': 'scale_bar_text_color'},
         'The font colour by default (auto); ↺ goes back to it.'),
        ('scale_bar_font_size', 'Font size (pt)', 'float', {'range': (4.0, 40.0), 'step': 0.5}, ''),
        ('scale_bar_bold', 'Bold text', 'bool', {}, ''),
        ('scale_bar_text_color', 'Font colour', 'color', {}, ''),
        ('scale_bar_box', 'Background box', 'bool', {},
         'Box in the background colour behind the bar and its text, for fields where no single colour stays '
         'readable.'))),
)
EXPORT_STYLE_GROUPS = (
    ('Export settings', (
        ('dpi', 'Resolution (dpi)', 'int', {'range': (72, 2400)}, 'Pixels per inch of PNG exports. The exported '
         'figure has the size of the plot on screen: resize the window to change it.'),
        ('transparent', 'Transparent background', 'bool', {}, ''))),
)
# the PlotStyle part of the Curves tab, below its per-curve table
LEGEND_STYLE_GROUPS = (
    ('Legend', (
        ('legend_location', 'Position', 'choice', {},
         'Best place: the corner covering the fewest curve points, chosen on screen and used by the export.'),
        ('legend_size', 'Font size (pt)', 'float', {'range': (4.0, 40.0), 'step': 0.5}, ''),
        ('legend_frame', 'Frame', 'bool', {}, ''),
        ('legend_columns', 'Columns', 'int', {'range': (1, 8)}, ''))),
)
STYLE_GROUPS = {'labels': LABEL_STYLE_GROUPS, 'axes': AXIS_STYLE_GROUPS, 'scale_bar': SCALE_BAR_STYLE_GROUPS,
                'exports': EXPORT_STYLE_GROUPS, 'legend': LEGEND_STYLE_GROUPS}
# the screen keeps the theme colours while both colours are the PlotStyle defaults (plot.js readTheme)
BROWSER_COLOR_TIPS = {'foreground': 'On screen the theme colours are kept while both colours are the defaults.'}
# per-curve choices of the Curves table: (key, label); '' = automatic (as the owner plotted it)
LINE_CHOICES = (('', 'Auto'), ('solid', 'Solid'), ('dash', 'Dashed'), ('dot', 'Dotted'), ('dashdot', 'Dash-dot'),
                ('dashdotdot', 'Dash-dot-dot'), ('none', 'No line'))
MARKER_CHOICES = (('', 'Auto'), ('none', 'None'), ('o', 'Circle'), ('s', 'Square'), ('t1', 'Triangle'),
                  ('d', 'Diamond'), ('x', 'Cross'), ('+', 'Plus'), ('star', 'Star'))
CURVE_COLUMNS = ('Curve', 'Legend text', 'Colour', 'Line', 'Width (pt)', 'Marker', 'Size (pt)')
DEFAULT_CURVE_SETTINGS = {'visible': True, 'label': '', 'color': '', 'line': '', 'line_width': 1.5, 'marker': '',
                          'marker_size': 4.0}
SIZE_EDITORS = {'line_width': ((0.1, 10.0), 0.25), 'marker_size': ((1.0, 20.0), 0.5)}   # (range, step) in pt
# font names offered by the Font field; any name may be typed
FONT_SUGGESTIONS = ('DejaVu Sans', 'DejaVu Serif', 'Liberation Sans', 'Liberation Serif', 'Arial', 'Helvetica',
                    'Times New Roman', 'Computer Modern', 'STIXGeneral')
CURVES_TIP = ('Untick a curve to hide it on screen and in the export (clicking its legend sample does the same). '
              'Edit the legend text in the second column; empty restores the original name. Colour, line, line '
              'width, marker and marker size apply to that curve only (Auto = as plotted; the arrow next to a '
              'colour returns it to the plotted colour). A curve of a single point always keeps a marker unless '
              'its marker is None.')
STEP_TIP = ('Distance between major ticks of this plot in the unit shown on the axis (with its prefix, e.g. 0.5 for '
            '0.5 MHz). Empty = automatic. Linear axes only; a step giving more than '
            f'{MAX_FIXED_TICKS} ticks (e.g. after switching to another plot) is ignored.')
EXPORT_PLOT_TIP = ('Save the plot as shown (size on screen, fonts, curves, ticks, limits): PDF, SVG or EPS (vector, '
                   'fonts kept as text) or PNG.')
EXPORT_PATH_TIP = ('File the plot is written to, for this plot only (not saved). Empty: Export plot asks for a file '
                   'every time. Set: Export plot overwrites this file without asking, its ending (.pdf, .svg, .eps, '
                   '.png) choosing the format.')
SCENE_LIMIT_TIP = ('Lowest and highest {axis} shown, in the unit of the axis. Empty: the whole model. Zooming and panning move the '
                   'view away from these limits, Fit returns to them. The exported figure shows the same.')
SCENE_STEP_TIP = ('Distance between the labelled ticks of the {axis} axis, in the unit of the axis. Empty: automatic. Drawn '
                  f'when the axes are shown (not the scale bar) and there are at most {MAX_FIXED_TICKS} ticks in view.')
COLORBAR_STEP_TIP = ('Distance between the ticks of the colour bar, in the unit of the field. Empty: automatic, as for a field '
                     f'whose range would take more than {MAX_FIXED_TICKS} ticks.')
RESET_CURVES_TIP = ('Clear every curve setting of this plot (visibility, legend text, colour, line, line width, '
                    'marker, marker size)')


def _groups_json(groups, tips):
    """[[title, [[field, label, kind, {min, max, step, follows}, tip]]]] of style groups (tips: field -> tooltip
    replacing an empty one)."""
    out = []
    for title, rows in groups:
        entries = []
        for name, label, kind, options, tip in rows:
            editor = {}
            if 'range' in options:
                editor['min'], editor['max'] = options['range']
                editor['step'] = options.get('step', 1)
            if 'follows' in options:
                editor['follows'] = options['follows']
            entries.append([name, label, kind, editor, tip or tips.get(name, '')])
        out.append([title, entries])
    return out


def controls_definitions():
    """Everything the browser's settings box and plots need (GET /api/plot/controls): the PlotStyle defaults, style
    groups per part, choices with labels, Curves tab choices / defaults / sizes / columns, tips, series colours."""
    return {'defaults': PlotStyle().to_dict(),
            'groups': {part: _groups_json(groups, BROWSER_COLOR_TIPS) for part, groups in STYLE_GROUPS.items()},
            'choices': {name: [[value, CHOICE_LABELS[name][value]] for value in values]
                        for name, values in CHOICES.items()},
            'line_choices': [list(entry) for entry in LINE_CHOICES],
            'marker_choices': [list(entry) for entry in MARKER_CHOICES],
            'curve_columns': list(CURVE_COLUMNS), 'curve_defaults': dict(DEFAULT_CURVE_SETTINGS),
            'size_editors': {name: {'min': limits[0], 'max': limits[1], 'step': step}
                             for name, (limits, step) in SIZE_EDITORS.items()},
            'shared_fields': list(SHARED_FIELDS), 'fonts': list(FONT_SUGGESTIONS), 'max_fixed_ticks': MAX_FIXED_TICKS,
            'series_colors': list(SERIES_COLORS),
            'tips': {'curves': CURVES_TIP, 'step': STEP_TIP, 'export_plot': EXPORT_PLOT_TIP,
                     'scene_limit': SCENE_LIMIT_TIP, 'scene_step': SCENE_STEP_TIP, 'colorbar_step': COLORBAR_STEP_TIP,
                     'export_path': EXPORT_PATH_TIP, 'reset_curves': RESET_CURVES_TIP}}
