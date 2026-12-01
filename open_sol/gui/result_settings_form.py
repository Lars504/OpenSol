"""Result settings nodes (derived values, analytic and derived curves, derived plots) and the Results node: their
forms (a SettingsPanel mixin) and texts (GUI thread, CPU only)."""
from dataclasses import replace
from functools import partial

from PySide6 import QtCore, QtWidgets

from ..model.expressions import COORDINATE_NAMES
from ..model.analytic import (CURVE_FUNCTION_ARITY, CURVE_RESULT_KINDS, CURVE_TARGETS, CURVE_VARIABLES,
                              DEGREE_FIT_OPERATIONS, DERIVED_CURVE_VARIABLES, DERIVED_RESULT_KINDS, FIT_QUANTITIES,
                              MAX_FIT_DEGREE, RESULT_SAMPLE_NAMES, curve_variables, fit_quantities, is_curve_source)
from ..model.schema import (GLOBAL_DERIVED_OPERATION, SOURCE_FREE_DERIVED_OPERATIONS, INTERFACE_OPERATIONS,
                            INTERFACE_VARIABLES, SOURCE_DERIVED_OPERATIONS, Param, known_physics, output_field_names,
                            scalar_output_names)
from .forms import (DERIVED_OPERATION_LABELS, CurveInputsEdit, ParamForm, SelectionPicker, ValueComboBox, format_number,
                    hint_label, rich_tooltip, tip_label)
from .helpers import evaluation_mesh, mesh_badge_html, several_meshes
from .model_tree import RESULT_SETTING_ADDERS, RESULT_SETTINGS_TIPS
from .settings_widgets import _button_row, _form_layout, _group, _on_click, _slot

_DERIVED_AT =Param('at', 'float', None, label='At', optional=True, visible_if=(('operation', ('at',)),),
                    help='Abscissa value of the result, linearly interpolated: wavelength in m (flux spectrum), t in '
                         's (timeseries), x in its unit (xy), 0-based row (table)',
                    tip='Position along the result where the value is read, interpolated between samples: a '
                        'wavelength in metres for a spectrum, a time in seconds for a time trace, an x value in its '
                        'unit for a curve, or a row number counted from 0 for a table.')
_DERIVED_REFERENCE = Param('reference', 'float', None, label='Reference', optional=True,
                           help='Analytic value (number or expression of parameters, in the unit of the value); the '
                                'Results panel shows it with the relative error |value - reference| / |reference| '
                                'and dashes it over the sweep plot',
                           tip='Expected value, for example from theory: a number or an expression of parameters, in '
                               'the unit of the value.\n\n'
                               'The Results panel shows the relative difference to it and draws it dashed over the '
                               'sweep plot.')
_FIELD_DERIVED_EXPRESSION = Param(
    'expression', 'expression', None, label='Expression',
    help='Expression of output fields, parameters, x, y, t (final time) and the derived values listed above',
    tip='Quantity to evaluate after the run: an expression of the result fields listed below, parameters, position x '
        'and y, the final time t and the derived values listed above this one.')
_FIELD_DERIVED_OPERATION = Param(
    'operation', 'choice', 'mean', label='Operation', choices=SOURCE_FREE_DERIVED_OPERATIONS,
    choice_labels=tuple(entry for entry in DERIVED_OPERATION_LABELS if entry[0] in SOURCE_FREE_DERIVED_OPERATIONS),
    help='Reduction over the selection; integral = sum of value x cell area; mode_volume = integral / maximum (or / '
         'the value at the point); at = the value in the cell holding the point; expression = no reduction: one '
         'number of parameters, scalar outputs, t and the derived values listed above',
    tip='How the expression is reduced to one number over the selection.\n\n'
        '- Mean: average over the selected area.\n'
        '- Maximum: largest cell value.\n'
        '- Minimum: smallest cell value.\n'
        '- Integral: value summed over the area, per metre of depth in a flat 2D model; over the volume in a 3D '
        'model, and over the rings swept around the axis with an axisymmetric physics.\n'
        '- Mode volume: the integral divided by the largest value, or by the value at the chosen point; with an '
        'energy density such as eps_r times |E|^2 this is the mode volume of a resonance.\n'
        '- Value at a position: the value in the cell holding the chosen point.\n'
        '- Expression of other values: no fields and no selection; the expression combines the derived values '
        'listed above, parameters and computed numbers into one number, for example the square root of one '
        'integral divided by another.')
_GLOBAL_DERIVED_EXPRESSION = Param(
    'expression', 'expression', None, label='Expression',
    help='Expression of the derived values listed above, parameters, scalar outputs and t (no fields)',
    tip='One number computed from the derived values listed above this one, parameters, computed numbers and the '
        'final time t, for example sqrt(N_int / rho_int). Fields and positions cannot be used here: reduce a field '
        'in a derived value above this one first.')
_DERIVED_POINT_TIP =('Point object where Value at a position reads the expression; for Mode volume, the point whose '
                      'value replaces the maximum (empty: the maximum).')
_CURVE_INTERFACE_TIP = ('Read the field along the line from one side of a material edge: each sample takes the side '
                        'named by the interface selection and extends the field from there right up to the line, so '
                        'it never mixes the two materials. Draw the line along the outline of the objects.')
_CURVE_PROJECTION_CHOICES = [('', 'None: the field as it is'), ('normal', 'Normal part (across the outline)'),
                             ('tangential', 'Tangential part (along the outline)')]
_CURVE_SAMPLING_CHOICES = [('nearest', 'Nearest cell (the cell holding each point)'),
                           ('trilinear', 'Interpolated between the surrounding cells')]
_CURVE_SAMPLING_TIP = ('For a line through the volume (six coordinates: start x, y, z and end x, y, z) only.\n\n'
                       '- Nearest cell: each point along the line shows the value of the cell it lies in, so a '
                       'slanted line shows steps.\n'
                       '- Interpolated: each point blends the eight cell centres around it, so a smooth field '
                       'looks smooth along any direction.\n\n'
                       'A line in a cut plane (four coordinates) always uses the nearest cell.')
_CURVE_PROJECTION_TIP = ('With an interface: pick the x part of a field (for example ex_re); the line then shows the '
                         'part of the field arrow that points across the outline (normal) or along it (tangential), '
                         'read from the chosen side together with its y part.')
_DERIVED_INTERFACE_TIP = ('Read the expression along the outline of an interface selection, from the side that '
                          'selection names, instead of over areas.\n\n'
                          'The expression may then also use the outward normal (normal_x, normal_y) and the tangent '
                          '(tangent_x, tangent_y) of the outline, for example em_ex_re*normal_x + em_ey_re*normal_y '
                          'for the normal part of a field. Mean and integral weigh each point by its length of '
                          'outline.')
_RESULT_DERIVED_OPERATION = Param(
    'operation', 'choice', 'mean', label='Operation', choices=SOURCE_DERIVED_OPERATIONS,
    choice_labels=tuple(entry for entry in DERIVED_OPERATION_LABELS if entry[0] in SOURCE_DERIVED_OPERATIONS),
    help='Over the samples: mean / max / min of the finite ones, integral = trapezoid over the abscissa, last sample, '
         'or the value at an abscissa',
    tip='How the samples of the result are reduced to one number.\n\n'
        '- Mean: average of the samples.\n'
        '- Maximum: largest sample.\n'
        '- Minimum: smallest sample.\n'
        '- Integral: area under the curve along its horizontal axis.\n'
        '- Last sample: the final sample.\n'
        "- Value at a position: the value at 'At'.\n"
        '- Position of the maximum: where the curve peaks, on its horizontal axis.\n'
        '- Width at half maximum: full width of the highest peak at half its height.\n'
        "- Polynomial, exponential and Lorentzian fit: one fitted number, chosen under 'Fitted quantity'.\n"
        '- Several Lorentzian peaks, resonance poles (complex): several lines fitted together; the number of lines '
        "is set under 'Degree or peak count'.")
_RESULT_DERIVED_EXPRESSION_TIP = ('Quantity evaluated for every sample of the result: an expression of the sample '
                                  'names listed below and parameters, such as 1 - fraction_positive.')
_FIT_OPERATIONS = tuple(FIT_QUANTITIES)
_DERIVED_WINDOW = Param(
    'window', 'float_list', (), label='Window',
    visible_if=(('operation', tuple(operation for operation in SOURCE_DERIVED_OPERATIONS
                                    if operation not in ('last', 'at'))),),
    help='[lo, hi] bounds on the abscissa of the source (its unit), numbers or parameter expressions; empty = every '
         'sample',
    tip='Part of the horizontal axis the reduction uses: two values, low and high, in the unit of that axis (for '
        'example 1.5e-6, 1.6e-6 for a spectrum in metres).\n\n'
        'Empty: every sample.')
_DERIVED_WAVELENGTH = Param(
    'wavelength', 'float', None, label='Wavelength', unit='m', optional=True, min=0.0, min_exclusive=True,
    help='far_field sources: vacuum wavelength of the pattern (the nearest recorded one); empty = the first',
    tip='Which recorded wavelength of the far-field pattern is used; the nearest one is taken.\n\n'
        'Empty: the first recorded wavelength.')
_DERIVED_DEGREE = Param('degree', 'int', 1, label='Degree or peak count', min=0, max=MAX_FIT_DEGREE,
                        visible_if=(('operation', DEGREE_FIT_OPERATIONS),),
                        help=f'polyfit: polynomial degree 0 .. {MAX_FIT_DEGREE}; multi_lorentz_fit / pole_fit: number '
                             f'of peaks / poles 1 .. {MAX_FIT_DEGREE}',
                        tip='- Polynomial fit: highest power of the polynomial, 1 fits a straight line, 2 a parabola.\n'
                            '- Several Lorentzian peaks and resonance poles: how many lines are fitted together; '
                            'they are numbered from the lowest position up.')
_FIT_QUANTITY_LABELS = {'amplitude': 'Amplitude', 'rate': 'Rate (per unit of the horizontal axis)',
                        'decay': 'Decay length (-1 / rate)', 'center': 'Centre position',
                        'fwhm': 'Full width at half maximum', 'offset': 'Offset (background level)',
                        'q': 'Quality factor (centre / width)',
                        'kappa': 'Decay rate kappa (per unit of the horizontal axis)',
                        'decay_length': 'Decay length (1 / kappa)', 'amplitude_start': 'Amplitude at the first sample',
                        'amplitude_end': 'Amplitude at the last sample', 'r_squared': 'Goodness of fit (R squared)',
                        'beta': 'Wavenumber beta (per unit of the horizontal axis)',
                        'wavelength': 'Wavelength (2 pi / beta)', 'forward_abs': 'Forward wave amplitude',
                        'forward_phase': 'Forward wave phase at x = 0 (rad)',
                        'backward_abs': 'Backward wave amplitude',
                        'backward_phase': 'Backward wave phase at x = 0 (rad)',
                        'reflection_abs': 'Reflection |backward| / |forward|',
                        'extrapolated': 'Extrapolated limit', 'order': 'Convergence order',
                        'coefficient': 'Error coefficient', 'error_estimate': 'Error estimate of the best sample',
                        'relative_error_estimate': 'Relative error estimate',
                        'frequency': 'Resonance position (real part of the pole)',
                        'residue_abs': 'Residue magnitude (line strength)',
                        'spacing': 'Mean spacing of neighbouring lines'}
_DERIVED_TOLERANCE = Param(
    'tolerance', 'float', None, label='Self-test tolerance', unit='1', optional=True, min=0.0,
    help='selftest --examples: passes when the relative error to the reference is <= tolerance; empty = not checked',
    tip='Largest relative difference to the reference that the example self-test accepts.\n\n'
        'Empty: the value is not checked. Needs a reference.')
_DERIVED_CURVE_REFERENCE = Param(
    'reference', 'expression', None, label='Reference', optional=True,
    help='Analytic curve of x and parameters, drawn grey dotted beside the curve; curve_error = max |curve - '
         'reference| / its range',
    tip='Expected curve, for example from theory: an expression of x (the horizontal axis) and the parameters.\n\n'
        'It is drawn dotted in grey beside the derived curve, and the difference between the two is reported.')
_DERIVED_CURVE_TOLERANCE = replace(
    _DERIVED_TOLERANCE,
    help='selftest --examples: passes when the curve error to the reference (max |difference| / its range) is <= '
         'tolerance; empty = not checked',
    tip='Largest difference to the reference curve, relative to its range, that the example self-test accepts.\n\n'
        'Empty: the curve is not checked. Needs a reference.')
_CURVE_SERIES = Param('series', 'str', '', label='Series',
                      help="Simulated quantity the curve belongs to and takes its colour from: an xy series or table "
                           "column name, 'ratio' (Spectra ratio plot), 'fft' (probe FFT plot), a derived value name or "
                           "a table band such as frequency_2 (sweep); empty = every quantity",
                      tip="Which simulated curve this one belongs to and takes its colour from: a series or table "
                          "column name, 'ratio' (Spectra ratio plot), 'fft' (probe spectrum plot), a derived value or "
                          "a numbered table column such as frequency_2 (Sweep tab).\n\n"
                          'Empty: every quantity of the result.')
_CURVE_X_COLUMN = Param('x_column', 'str', '', label='X column',
                        help='Table targets: number column along the horizontal axis (x in the expression); empty = '
                             'the row index from 0',
                        tip='Tables: the column used as the horizontal axis (x in the expression).\n\n'
                            'Empty: the row number, counted from 0.')
_CURVE_LINE = Param('line', 'float_list', (), label='Line', unit='m',
                    help='x0, y0, x1, y1 in m (numbers or parameter expressions): the profile runs from (x0, y0) to '
                         '(x1, y1); 3D models also x0, y0, z0, x1, y1, z1: a straight path in any direction through '
                         'the volume (then no cut height; every snapshot stores its profile)',
                    tip='Start and end of the line in metres, as numbers or expressions of parameters: x0, y0, x1, '
                        'y1.\n\n'
                        '3D models: these four for a line in a horizontal cut, or x0, y0, z0, x1, y1, z1 for a '
                        'straight line in any direction through the volume.')
_CURVE_PLANE = Param('plane', 'float', None, label='Cut height (z)', unit='m', optional=True,
                     help='3D models: height of the horizontal cut the line lies in; empty = the cut plane chosen in '
                          'the Results panel')
_CURVE_SNAPSHOT = Param('snapshot', 'str', None, label='Snapshot', optional=True,
                        help="Stored snapshot to sample instead of the final state: its number from 0 (negative from "
                             "the end) or its label such as 'mode 2' or 'resonance 1'; the field must be stored "
                             '(a line through the volume: any field)')
_DERIVED_CURVE_PARAMS = (
    Param('expression', 'expression', None, label='Expression',
          help='Expression of the input aliases, x and the parameters, e.g. transmitted / incident',
          tip='Formula of the curve: use the input names given above, x (the horizontal axis value of the first '
              'input) and the parameters.\n\n'
              'Example: transmitted / incident gives a transmission spectrum.'),
    Param('plot', 'str', '', label='Plot',
          help="Plot the curve is drawn in, shared with the other curves naming it; empty = a plot of its own",
          tip='Name of the plot the curve appears in. Curves with the same plot name are drawn together.\n\n'
              'Leave empty for a plot of its own, named after the curve.'),
    Param('label', 'str', '', label='Legend', help="Legend text; empty = the curve name"),
    Param('unit', 'str', '', label='Unit', help="Unit of the values (free text); empty = none",
          tip='Unit of the values, shown on the vertical axis, for example W or 1.'),
    Param('log_x', 'bool', False, label='Logarithmic x',
          help='Logarithmic horizontal axis; the first drawn curve of a plot sets it for the plot'),
    Param('log_y', 'bool', False, label='Logarithmic y',
          help='Logarithmic vertical axis; the first drawn curve of a plot sets it for the plot'),
)
_DERIVED_CURVE_INPUTS_TIP = ("One input per line: a name, '=', then the result and the sample to read, written "
                             "physics.feature:sample (for example incident = em.flux1:power).\n\n"
                             "The first input that is a curve sets the horizontal axis; later curves are interpolated "
                             "onto it. A single number, such as a table total, enters as a constant.")
_CURVE_TARGET_HINTS = {   # target kind -> what its expression may use besides the parameters
    'timeseries': 't = time [s]; iteration = sample number from 1 when every sample has the same time (iterations '
                  'of a stationary study); with Series fft: frequency [Hz], drawn on the probe spectrum plot',
    'flux_spectrum': 'wavelength [m]',
    'far_field': 'angle [rad from +x], wavelength [m] of the shown frequency (normalised to its peak)',
    'xy': 'x in the x unit of the result (wavelength [m] for results versus wavelength)',
    'table': 'x = the X column value in its unit (the row index from 0 when empty)',
    'line': 'x, y [m] on the line (3D: also z) and s [m] = distance from the start point',
    'sweep': 'the swept parameter (every parameter is re-evaluated per point)'}


def _curve_input_text(key, kind):
    """Hint text of one result a derived curve can read: its key and its sample names (besides the abscissa)."""
    abscissa, sample_names = RESULT_SAMPLE_NAMES[kind]
    if sample_names is None:
        return f"{key} ({'its series' if kind == 'xy' else 'its number columns'} by name)"
    return f"{key} ({', '.join(name for name in sample_names if name != abscissa)})"


def _fit_quantities(operation, degree):
    """Fitted quantities of a fit operation (analytic.fit_quantities; an invalid degree read as 1); () for other
    operations."""
    return fit_quantities(operation, degree) or fit_quantities(operation, 1)


def _fit_quantity_label(name):
    """Drop-down text of a fitted quantity: a named one, a per-peak '<name>_<k>' or a polyfit 'c<k>'."""
    if name in _FIT_QUANTITY_LABELS:
        return _FIT_QUANTITY_LABELS[name]
    base, _, number = name.rpartition('_')
    if number.isdigit() and base in _FIT_QUANTITY_LABELS:
        return f'{_FIT_QUANTITY_LABELS[base]}, line {number}'
    return f'Coefficient of x^{name[1:]}'


def _fit_param(operation, degree):
    """'fit' choice Param of a derived value with this operation / degree (shown for the fit operations only)."""
    quantities = _fit_quantities(operation, degree) or _fit_quantities('polyfit', MAX_FIT_DEGREE)
    labels = tuple((name, _fit_quantity_label(name)) for name in quantities)
    return Param('fit', 'choice', None, label='Fitted quantity', choices=quantities, choice_labels=labels,
                 visible_if=(('operation', _FIT_OPERATIONS),),
                 help='Fit operations: the fitted number reported (polyfit c<k> = coefficient of x**k; exp_fit '
                      'y = amplitude exp(rate x); lorentz_fit y = offset + amplitude / (1 + (2 (x - center) / fwhm)^2); '
                      'two_exp_fit A exp(-kappa x) + B exp(kappa (x - L)); two_wave_fit complex A_f exp(-j beta x) + '
                      'A_b exp(j beta x) from <name>_re and <name>_im; richardson y = limit + C x^order; '
                      'multi_lorentz_fit <name>_<k> of degree Lorentzians + offset; pole_fit complex sum r_k / (x - '
                      'nu_k) + d0 + d1 x from <name>_re and <name>_im, k ordered by position)',
                 tip='Which number of the fit is the value: a polynomial coefficient, the rate or decay length of '
                     'an exponential, or the centre, width or quality factor of a Lorentzian peak.\n'
                     '- Two-exponential, two-wave and Richardson fits: the decay rate between two ends, the '
                     'wavenumber and reflection of a standing wave (pick the _re series), or the converged limit '
                     'of a step-size or mesh sweep.\n'
                     '- Several peaks and resonance poles: the centre, width or quality factor of line 1, 2, ... '
                     '(numbered from the lowest position up), or the mean spacing of the lines (pick the _re series '
                     'for poles).')


def _default_fit(operation, degree):
    """First fitted quantity of a fit operation (polyfit: the highest coefficient), '' for other operations."""
    quantities = _fit_quantities(operation, degree)
    if not quantities:
        return ''
    return quantities[-1] if operation == 'polyfit' else quantities[0]


class ResultsFormMixin:
    """SettingsPanel part of the result settings forms and the Results node (uses the panel's _document, _commit,
    _document_op, _refreshers, _context, _add_name_row and show_results_requested)."""

    def _build_results_root(self, path, layout):
        layout.addWidget(hint_label('Fields, probes and spectra appear under Results (end of the model tree) after a '
                                    'run.\n\n'
                                    'A derived value turns a field into one number after every run, such as the mean '
                                    'temperature of an area or the total absorbed power.\n\n'
                                    'An analytic curve draws a formula dashed over a result, the sweep plot or a line '
                                    'profile, for comparison.\n\n'
                                    'A derived curve computes a new curve from result curves after every run, such as '
                                    'transmitted over incident power.'))
        buttons = []
        for kind, (label, method) in RESULT_SETTING_ADDERS.items():
            add_button = QtWidgets.QPushButton(label)
            add_button.setToolTip(rich_tooltip(RESULT_SETTINGS_TIPS[kind]))
            _on_click(add_button, partial(self._document_op, getattr(self._document, method), label))
            buttons.append(add_button)
        layout.addLayout(_button_row(*buttons))

    def _build_derived_values_root(self, path, layout):
        layout.addWidget(hint_label('A derived value turns a field into one number after every run, such as the mean '
                                    'temperature of an area or the total absorbed power. The values are listed in the '
                                    'Results panel and, in a sweep, plotted over the swept parameter.'))
        self._add_adder_row(layout, 'derived_value')

    def _build_analytic_curves_root(self, path, layout):
        layout.addWidget(hint_label('An analytic curve draws a formula dashed over a result curve, the sweep plot or a '
                                    'line profile, for comparison with the simulation.'))
        self._add_adder_row(layout, 'analytic_curve')

    def _build_derived_curves_root(self, path, layout):
        layout.addWidget(hint_label('Derived curves are computed from result curves after every run and shown in the '
                                    'Derived curves tab of the Results panel. Curves with the same plot name are drawn '
                                    'together: each plot is a sub-node here and a choice in that tab.'))
        self._add_adder_row(layout, 'derived_curve')

    def _build_derived_plot(self, path, layout):
        plot = path[1]
        form = _form_layout(layout)
        self._add_name_row(form, path)
        members = [curve.name for curve in self._document.spec.derived_curves if (curve.plot or curve.name) == plot]
        layout.addWidget(hint_label(f"Curves in this plot: {', '.join(members)}. Renaming the plot moves all of them; "
                                    "a curve's own Plot setting moves it to another plot."))
        self._add_button_row(layout, 'Add derived curve to this plot',
                             partial(self._document.add_derived_curve, plot),
                             RESULT_SETTINGS_TIPS['derived_curve_to_plot'])

    def _add_adder_row(self, layout, kind):
        """_add_button_row of one result-setting adder (RESULT_SETTING_ADDERS kind)."""
        label, method = RESULT_SETTING_ADDERS[kind]
        self._add_button_row(layout, label, getattr(self._document, method), RESULT_SETTINGS_TIPS[kind])

    def _add_button_row(self, layout, label, operation, tip=''):
        """Row with one button running a document operation (refused edits reported); tip: its tooltip."""
        button = QtWidgets.QPushButton(label)
        if tip:
            button.setToolTip(rich_tooltip(tip))
        _on_click(button, partial(self._document_op, operation, label))
        layout.addLayout(_button_row(button))

    def _build_computed_results(self, path, layout):
        layout.addWidget(hint_label('The fields, probes and spectra of the last build or run are in the Results '
                                    'panel. Derived values, analytic curves and derived curves are set up under Result '
                                    'settings.'))
        show_button = QtWidgets.QPushButton('Show results')
        _on_click(show_button, self.show_results_requested.emit)
        layout.addLayout(_button_row(show_button))

    def _build_derived(self, path, layout):
        name = path[1]
        spec = self._document.spec
        derived = spec.derived_value(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        sources = self._document.result_features(DERIVED_RESULT_KINDS)
        curve_sources = [(curve.name, f'{curve.name} (derived curve)') for curve in spec.derived_curves]
        source_combo = ValueComboBox([(None, 'Fields over the selection')]
                                     + [(key, f'{key} ({kind})') for key, kind in sources] + curve_sources,
                                     derived.source,
                                     'What the value is computed from: fields over an area, the samples of a '
                                     'monitor or probe result, or a derived curve.')
        source_combo.value_committed.connect(partial(self._set_derived_source, name))
        form.addRow('Source', source_combo)
        earlier_names = frozenset(other.name for other in spec.derived_values[:spec.derived_values.index(derived)])
        interface = None
        global_value = derived.source is None and derived.operation == GLOBAL_DERIVED_OPERATION
        if global_value:   # no fields, selection or point (validate _check_global_expression)
            scalar_names = scalar_output_names(spec, self._registry)
            params = (_GLOBAL_DERIVED_EXPRESSION, _FIELD_DERIVED_OPERATION, _DERIVED_REFERENCE, _DERIVED_TOLERANCE)
            ctx = self._context(expression_names=frozenset(scalar_names) | {'t'} | earlier_names)
            hint = ('Computed numbers you can use: ' + ', '.join(sorted(scalar_names)) if scalar_names else '')
            if not earlier_names:
                hint += ('; ' if hint else '') + 'add the values to combine above this one first'
        elif derived.source is None:   # names as in validate / Session.evaluate
            interfaces =[selection.name for selection in spec.selections if selection.kind == 'interface']
            if len(derived.selection) == 1 and derived.selection[0] in interfaces:
                interface = derived.selection[0]
            if interfaces:
                interface_combo = ValueComboBox([(None, 'None: reduce over areas')]
                                                + [(item, item) for item in interfaces], interface, _DERIVED_INTERFACE_TIP)
                interface_combo.value_committed.connect(partial(self._set_derived_interface, name))
                form.addRow(tip_label('Interface', _DERIVED_INTERFACE_TIP), interface_combo)
            if derived.operation in ('at', 'mode_volume'):
                points = [obj.name for obj in spec.geometry if obj.kind == 'point']
                point_combo = ValueComboBox([('', 'None (Mode volume: the maximum)')] + [(item, item) for item in points],
                                            derived.point, _DERIVED_POINT_TIP)
                point_combo.value_committed.connect(_slot(self._set_derived_attribute, name, 'point'))
                form.addRow(tip_label('Point', _DERIVED_POINT_TIP), point_combo)
            field_names = output_field_names(spec, self._registry)
            scalar_names = scalar_output_names(spec, self._registry)
            params = (_FIELD_DERIVED_EXPRESSION, _FIELD_DERIVED_OPERATION, _DERIVED_REFERENCE, _DERIVED_TOLERANCE)
            ctx = self._context(expression_names=frozenset(field_names) | frozenset(scalar_names) | COORDINATE_NAMES
                                | earlier_names | (frozenset(INTERFACE_VARIABLES) if interface else frozenset()))
            hint = 'Fields you can use in the expression: ' + ', '.join(sorted(field_names)) if field_names else ''
            if scalar_names:
                hint += ('; ' if hint else '') + 'computed numbers: ' + ', '.join(sorted(scalar_names))
            if interface:
                hint += (('; ' if hint else '') + 'on the interface also ' + ', '.join(INTERFACE_VARIABLES)
                         + ' (outward normal and tangent of the objects)')
        else:
            if is_curve_source(derived.source):   # a derived curve: its values by the curve name, abscissa x
                source_kind, sample_names = 'xy', (derived.source, 'x')
            else:
                source_kind = dict(sources).get(derived.source)
                sample_names = RESULT_SAMPLE_NAMES.get(source_kind, (None, None))[1]
            expression_param = Param('expression', 'expression' if sample_names is not None else 'str', None,
                                     label='Expression',
                                     help='Expression of the result sample names and parameters, evaluated per '
                                          'sample (e.g. power, 1 - fraction_positive)',
                                     tip=_RESULT_DERIVED_EXPRESSION_TIP)
            params = [expression_param, _RESULT_DERIVED_OPERATION, _DERIVED_AT, _DERIVED_WINDOW]
            if source_kind == 'far_field' or derived.wavelength is not None:   # shown elsewhere only to clear it
                params.append(_DERIVED_WAVELENGTH)
            params += [_fit_param(derived.operation, derived.degree), _DERIVED_DEGREE, _DERIVED_REFERENCE,
                       _DERIVED_TOLERANCE]
            ctx = self._context(expression_names=frozenset(sample_names or ()) | earlier_names)
            hint = ('Sample names: ' + ', '.join(sample_names) if sample_names is not None else
                    'Sample names: x (curves) or row (tables), each series or number column by its name and the '
                    "other numbers of the result (see its description); an unknown name gives NaN (not a number). A "
                    'name such as abs without "(" is the sample, with "(" the function')
        values_form = ParamForm(params, self._derived_values(name), ctx, partial(self._set_derived_attribute, name))
        layout.addWidget(_group('Value', values_form))
        self._refreshers.append(lambda: values_form.refresh(self._derived_values(name)))
        if hint:
            layout.addWidget(hint_label(hint))
        if earlier_names:
            layout.addWidget(hint_label('Derived values listed above this one: ' + ', '.join(sorted(earlier_names))))
        if derived.source is None and not global_value and several_meshes(spec):   # S7.2 D3: the evaluation mesh
            mesh_label = hint_label('')
            mesh_label.setTextFormat(QtCore.Qt.TextFormat.RichText)

            def refresh_mesh():
                current = self._document.spec
                mesh_name = evaluation_mesh(current, self._registry, current.derived_value(name).expression)
                mesh_label.setText(mesh_badge_html(current, mesh_name, 'the fields are evaluated on it (the mesh of '
                                                                       'the first physics the expression names; '
                                                                       'fields of other meshes are interpolated)'))
            refresh_mesh()
            self._refreshers.append(refresh_mesh)
            layout.addWidget(mesh_label)
        if derived.source is None and interface is None and not global_value:
            picker = SelectionPicker(spec, 'domain', derived.selection,
                                     _slot(self._set_derived_attribute, name, 'selection'))
            layout.addWidget(_group('Selection (empty or all = whole domain)', picker))
            self._refreshers.append(lambda: picker.set_selected(self._document.spec.derived_value(name).selection))

    def _build_curve(self, path, layout):
        name = path[1]
        spec = self._document.spec
        curve = spec.analytic_curve(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        features = self._document.result_features(CURVE_RESULT_KINDS)
        target_combo = ValueComboBox([(key, f'{key} ({kind})') for key, kind in features]
                                     + [('sweep', 'Sweep plot (versus the swept parameter)'),
                                        ('line', 'Line profile of a field')], curve.target,
                                     'Simulated curve the analytic one is drawn over')
        target_combo.value_committed.connect(partial(self._set_curve_target, name))
        form.addRow('Target', target_combo)
        target_kind = curve.target if curve.target in CURVE_TARGETS else dict(features).get(curve.target)
        variables = curve_variables(target_kind, curve.series) if target_kind in CURVE_VARIABLES else ()
        params = [Param('expression', 'expression', None, label='Expression',
                        help='Analytic formula of the parameters and the target variables (see below)')]
        if target_kind == 'table':
            params.append(_CURVE_X_COLUMN)
        if target_kind != 'line':
            params.append(_CURVE_SERIES)
        else:
            params += [_CURVE_LINE, _CURVE_PLANE, _CURVE_SNAPSHOT] if spec.is_3d else [_CURVE_LINE, _CURVE_SNAPSHOT]
            entries = [(f'{physics}.{info.name}', f'{physics}.{info.name}  ({info.label})')
                       for physics, info in self._output_fields(spec)]
            field_combo = ValueComboBox(entries, curve.field, 'Output field sampled along the line (final state)')
            field_combo.value_committed.connect(_slot(self._set_curve_attribute, name, 'field'))
            form.addRow('Field', field_combo)
            self._refreshers.append(lambda: field_combo.set_value(self._document.spec.analytic_curve(name).field))
            if spec.is_3d or curve.sampling != 'nearest':   # 3D segments (shown elsewhere only to reset it)
                sampling_combo = ValueComboBox(_CURVE_SAMPLING_CHOICES, curve.sampling, _CURVE_SAMPLING_TIP)
                sampling_combo.value_committed.connect(_slot(self._set_curve_attribute, name, 'sampling'))
                form.addRow(tip_label('Sampling', _CURVE_SAMPLING_TIP), sampling_combo)
                self._refreshers.append(lambda: sampling_combo.set_value(
                    self._document.spec.analytic_curve(name).sampling))
            interfaces = [selection.name for selection in spec.selections if selection.kind == 'interface']
            if (interfaces and not spec.is_3d) or curve.interface:
                interface_combo = ValueComboBox([('', 'None: the cell holding each sample')]
                                                + [(item, item) for item in interfaces], curve.interface,
                                                _CURVE_INTERFACE_TIP)
                interface_combo.value_committed.connect(_slot(self._set_curve_attribute, name, 'interface'))
                form.addRow(tip_label('Interface', _CURVE_INTERFACE_TIP), interface_combo)
                self._refreshers.append(lambda: interface_combo.set_value(
                    self._document.spec.analytic_curve(name).interface))
                projection_combo = ValueComboBox(_CURVE_PROJECTION_CHOICES, curve.projection, _CURVE_PROJECTION_TIP)
                projection_combo.value_committed.connect(_slot(self._set_curve_attribute, name, 'projection'))
                form.addRow(tip_label('Projection', _CURVE_PROJECTION_TIP), projection_combo)
                self._refreshers.append(lambda: projection_combo.set_value(
                    self._document.spec.analytic_curve(name).projection))
        ctx = self._context(expression_names=frozenset(variables))
        values_form = ParamForm(params, self._curve_values(name), ctx, partial(self._set_curve_attribute, name))
        layout.addWidget(_group('Curve', values_form))
        self._refreshers.append(lambda: values_form.refresh(self._curve_values(name)))
        if target_kind in _CURVE_TARGET_HINTS:
            layout.addWidget(hint_label(f'Variables: {_CURVE_TARGET_HINTS[target_kind]}; drawn dashed in the colour '
                                        'of the simulated curve, evaluated over the parameters of the last build.'))

    def _build_derived_curve(self, path, layout):
        name = path[1]
        curve = self._document.spec.derived_curve(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        inputs_edit = CurveInputsEdit(curve.inputs, _DERIVED_CURVE_INPUTS_TIP)
        inputs_edit.value_committed.connect(_slot(self._set_derived_curve_attribute, name, 'inputs'))
        form.addRow(tip_label('Inputs', _DERIVED_CURVE_INPUTS_TIP), inputs_edit)
        self._refreshers.append(lambda: inputs_edit.set_value(self._document.spec.derived_curve(name).inputs))
        aliases = frozenset(curve.inputs) if isinstance(curve.inputs, dict) else frozenset()
        ctx = self._context(expression_names=aliases | frozenset(DERIVED_CURVE_VARIABLES),
                            functions=CURVE_FUNCTION_ARITY)   # gradient / cumtrapz: derived-curve expressions only
        values_form = ParamForm(_DERIVED_CURVE_PARAMS, self._derived_curve_values(name), ctx,
                                partial(self._set_derived_curve_attribute, name))
        layout.addWidget(_group('Curve', values_form))
        self._refreshers.append(lambda: values_form.refresh(self._derived_curve_values(name)))
        reference_form = ParamForm((_DERIVED_CURVE_REFERENCE, _DERIVED_CURVE_TOLERANCE),
                                   self._derived_curve_reference_values(name),
                                   self._context(expression_names=frozenset(DERIVED_CURVE_VARIABLES)),
                                   partial(self._set_derived_curve_attribute, name))
        layout.addWidget(_group('Reference', reference_form))
        self._refreshers.append(lambda: reference_form.refresh(self._derived_curve_reference_values(name)))
        features = '; '.join(_curve_input_text(key, kind)
                             for key, kind in self._document.result_features(DERIVED_RESULT_KINDS))
        layout.addWidget(hint_label('Results you can read: ' + (features or 'none (add a monitor or probe)')
                                    + '. The expression may also use gradient(y) (derivative along x) and cumtrapz(y) '
                                      '(running integral from the first x). Computed after every run and drawn in the '
                                      'Derived curves tab of the Results panel.'))

    def _output_fields(self, spec):
        """[(physics name, FieldInfo)] of every output field of the registered physics available in the study type, in
        model order."""
        entries = []
        for physics, physics_type in known_physics(spec, self._registry):
            entries.extend((physics.name, info) for info in physics_type.output_fields
                           if info.available_in(spec.study.type))
        return entries

    def _derived_values(self, name):
        derived = self._document.spec.derived_value(name)
        return {'expression': derived.expression, 'operation': derived.operation, 'at': derived.at,
                'reference': derived.reference, 'tolerance': derived.tolerance, 'window': derived.window,
                'wavelength': derived.wavelength, 'fit': derived.fit, 'degree': derived.degree}

    def _curve_values(self, name):
        curve = self._document.spec.analytic_curve(name)
        return {'expression': curve.expression, 'series': curve.series, 'line': curve.line, 'x_column': curve.x_column,
                'plane': curve.plane, 'snapshot': None if curve.snapshot is None else str(curve.snapshot)}

    def _derived_curve_values(self, name):
        curve = self._document.spec.derived_curve(name)
        return {param.name: getattr(curve, param.name) for param in _DERIVED_CURVE_PARAMS}

    def _derived_curve_reference_values(self, name):
        curve = self._document.spec.derived_curve(name)
        return {'reference': curve.reference, 'tolerance': curve.tolerance}

    def _set_derived_attribute(self, name, attribute, value):
        """Set one field; an operation change resets fit / degree to suit it, and operation / degree edits rebuild
        (the fitted-quantity choices follow them)."""
        if attribute == 'expression' and value is not None and not isinstance(value, str):
            value = format_number(value)
        if attribute == 'window' and value is None:
            value = []

        def apply(spec):
            derived = spec.derived_value(name)
            if attribute == 'tolerance' and isinstance(value, str):
                raise ValueError('the tolerance must be a number (a relative error), not an expression')
            setattr(derived, attribute, value)
            if attribute == 'operation' and value == GLOBAL_DERIVED_OPERATION and derived.source is None:
                derived.selection, derived.point = [], ''   # it reads no fields
            if attribute == 'operation' and value not in FIT_QUANTITIES:
                derived.fit, derived.degree = '', 1
            elif attribute in ('operation', 'degree') and derived.fit not in _fit_quantities(derived.operation,
                                                                                             derived.degree):
                derived.fit = _default_fit(derived.operation, derived.degree)
        self._commit('results', apply, f'Set {name} {attribute}', rebuild=attribute in ('operation', 'degree'))

    def _set_derived_interface(self, name, interface):
        """Reduce a field derived value along an interface selection (its whole selection) or, None, over areas."""
        def apply(spec):
            derived = spec.derived_value(name)
            derived.selection = [] if interface is None else [interface]
            if interface is not None and derived.operation not in INTERFACE_OPERATIONS:
                derived.operation, derived.point = 'mean', ''
        self._commit('results', apply, f'Set {name} interface', rebuild=True)

    def _set_derived_source(self, name, source):
        """Switch a derived value between fields (None), a feature result and a derived curve; a source clears the
        selection, fields drop the source-only operation, at, window, wavelength, fit and degree."""
        def apply(spec):
            derived = spec.derived_value(name)
            derived.source = source
            if source is not None:
                derived.selection, derived.point = [], ''
                if derived.operation not in SOURCE_DERIVED_OPERATIONS:
                    derived.operation = 'mean'
                if is_curve_source(source):
                    derived.wavelength = None   # far_field sources only
            else:
                if derived.operation not in SOURCE_FREE_DERIVED_OPERATIONS:
                    derived.operation = 'mean'
                derived.at = None   # fields: 'at' reads the point object instead
                derived.window, derived.wavelength, derived.fit, derived.degree = [], None, '', 1
        self._commit('results', apply, f'Set {name} source', rebuild=True)

    def _set_curve_attribute(self, name, attribute, value):
        if attribute == 'expression' and value is not None and not isinstance(value, str):
            value = format_number(value)
        if attribute in ('series', 'x_column') and value is None:
            value = ''
        if attribute == 'snapshot':   # an integer text is an index, other text a label, empty the final state
            text = '' if value is None else str(value).strip()
            value = int(text) if text.lstrip('+-').isdigit() else (text or None)

        def apply(spec):
            setattr(spec.analytic_curve(name), attribute, value)
        # the timeseries variables follow the series ('fft': frequency), so a series edit rebuilds the form
        self._commit('results', apply, f'Set {name} {attribute}', rebuild=attribute == 'series')

    def _set_derived_curve_attribute(self, name, attribute, value):
        if attribute == 'expression' and value is not None and not isinstance(value, str):
            value = format_number(value)
        if attribute in ('plot', 'label', 'unit') and value is None:
            value = ''

        def apply(spec):
            if attribute == 'tolerance' and isinstance(value, str):
                raise ValueError('the tolerance must be a number (a relative error), not an expression')
            setattr(spec.derived_curve(name), attribute, value)
        # the input aliases are the expression's names, so an inputs edit rebuilds the form
        self._commit('results', apply, f'Set {name} {attribute}', rebuild=attribute == 'inputs')

    def _set_curve_target(self, name, target):
        """Retarget an analytic curve; 'line' gets a default line and field when it has none, others clear them."""
        default_line, default_field = self._document.default_line_target()

        def apply(spec):
            curve = spec.analytic_curve(name)
            curve.target = target
            curve.x_column = ''   # table columns differ per result
            if target == 'line':
                curve.line = curve.line or default_line
                curve.field = curve.field or default_field
                curve.series = ''
            else:
                curve.line, curve.field, curve.plane, curve.snapshot = [], '', None, None
                curve.sampling = 'nearest'
        self._commit('results', apply, f'Set {name} target', rebuild=True)
