"""Rules of the result settings forms (web.forms_schema describes its forms with them): derived value, analytic curve
and derived curve Params, tips and form descriptions, the result group intros and the edits as document.mutate apply
functions (section 'results')."""
from dataclasses import replace

from ..model.analytic import (CURVE_RESULT_KINDS, CURVE_TARGETS, CURVE_VARIABLES, DEGREE_FIT_OPERATIONS,
                              DERIVED_CURVE_VARIABLES, DERIVED_RESULT_KINDS, FIT_QUANTITIES, MAX_FIT_DEGREE, PASSAGES,
                              RESULT_SAMPLE_NAMES, ROW_DERIVED_OPERATIONS, curve_variables, fit_quantities,
                              is_curve_source)
from ..model.across_sweep import sweep_sample_names
from ..model.expressions import COORDINATE_NAMES, SWEEP_SOURCE
from ..model.schema import (GLOBAL_DERIVED_OPERATION, INTERFACE_OPERATIONS, INTERFACE_VARIABLES, OVER_TIME,
                            SOURCE_DERIVED_OPERATIONS, SOURCE_FREE_DERIVED_OPERATIONS, TIME_DEPENDENT_STUDY, Param,
                            known_physics, output_field_names, scalar_output_names)
from .form_text import format_number
from .mesh_texts import several_meshes
from .results_text import evaluation_mesh
from .tree import DERIVED_OPERATION_LABELS

DERIVED_AT = Param('at', 'float', None, label='At', optional=True, visible_if=(('operation', ('at',)),),
                    help='Abscissa value of the result, linearly interpolated: wavelength in m (flux spectrum), t in '
                         's (timeseries), x in its unit (xy), 0-based row (table)',
                    tip='Position along the result where the value is read, interpolated between samples: a '
                        'wavelength in metres for a spectrum, a time in seconds for a time trace, an x value in its '
                        'unit for a curve, or a row number counted from 0 for a table.')
DERIVED_BY = Param('by', 'str', '', label='Where largest or smallest',
                   visible_if=(('operation', ROW_DERIVED_OPERATIONS),),
                   help="Operations 'at_max' / 'at_min': column or expression of the sample names that chooses the "
                        'row, e.g. abs(g0) or q_factor',
                   tip='Chooses the row: a column of the table, or an expression of its columns and parameters. The '
                       'value is read in the row where this is largest (or smallest).\n\n'
                       'Example: expression frequency with abs(g0) here gives the frequency of the vibration that '
                       'couples most strongly.')
DERIVED_REFERENCE = Param('reference', 'float', None, label='Reference', optional=True,
                           help='Analytic value (number or expression of parameters, in the unit of the value); the '
                                'Results panel shows it with the relative error |value - reference| / |reference| '
                                'and dashes it over the sweep plot',
                           tip='Expected value, for example from theory: a number or an expression of parameters, in '
                               'the unit of the value.\n\n'
                               'The Results panel shows the relative difference to it and draws it dashed over the '
                               'sweep plot.')
FIELD_DERIVED_EXPRESSION = Param(
    'expression', 'expression', None, label='Expression',
    help='Expression of output fields, parameters, x, y, t (final time) and the derived values listed above',
    tip='Quantity to evaluate after the run: an expression of the result fields listed below, parameters, position x '
        'and y, the final time t and the derived values listed above this one.')
FIELD_DERIVED_OPERATION = Param(
    'operation', 'choice', 'mean', label='Operation', choices=SOURCE_FREE_DERIVED_OPERATIONS,
    choice_labels=tuple(entry for entry in DERIVED_OPERATION_LABELS if entry[0] in SOURCE_FREE_DERIVED_OPERATIONS),
    help='Reduction over the selection; integral = sum of value x cell area; mode_volume = integral / maximum (or / '
         'the value at the point); at = the value in the cell holding the point; exceeded_level = the smallest level '
         'exceeded over at most exceeded_size or exceeded_fraction; expression = no reduction: one '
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
        'integral divided by another.\n'
        '- Level exceeded over a given size: the level that only the given area (or volume, or fraction) of the '
        'selection exceeds. A maximum at a sharp edge or a point source grows with every finer mesh; this number '
        'settles, so use it for peak fields, stresses and hot spots there.')
GLOBAL_DERIVED_EXPRESSION = Param(
    'expression', 'expression', None, label='Expression',
    help='Expression of the derived values listed above, parameters, scalar outputs and t (no fields)',
    tip='One number computed from the derived values listed above this one, parameters, computed numbers and the '
        'final time t, for example sqrt(N_int / rho_int). Fields and positions cannot be used here: reduce a field '
        'in a derived value above this one first.')
EXCEEDED_SIZE = Param(
    'exceeded_size', 'float', None, label='Allowed size above', unit='m^2', optional=True, min=0.0, min_exclusive=True,
    visible_if=(('operation', ('exceeded_level',)),),
    help="Operation 'exceeded_level': largest area that may lie above the level [m^2; 3D and axisymmetric m^3, along "
         'an interface m], mirror images included; exceeded_size or exceeded_fraction, one of them',
    tip='Largest area that may lie above the level, in square metres. In a 3D or an axisymmetric model a volume in '
        'cubic metres, along an interface a length in metres. Mirrored parts count too.\n\n'
        'Choose the size over which the quantity matters, for example the area of a hot spot that does damage, and at '
        'least a few mesh cells. Fill in this or the fraction below.')
EXCEEDED_FRACTION = Param(
    'exceeded_fraction', 'float', None, label='Allowed fraction above', unit='1', optional=True, min=0.0, max=1.0,
    min_exclusive=True, visible_if=(('operation', ('exceeded_level',)),),
    help="Operation 'exceeded_level': largest fraction of the selection that may lie above the level (0 .. 1)",
    tip='Largest part of the selection that may lie above the level, as a fraction: 0.01 gives the level that 1 % of '
        'the area (or volume) exceeds. Fill in this or the size above.')
DERIVED_OVER_TIME = Param(
    'over_time', 'choice', '', label='Over the run', choices=('', *OVER_TIME),
    choice_labels=(('', 'Final state'), ('max', 'Largest over time'), ('min', 'Smallest over time'),
                   ('rises_to', 'Time it rises to a level'), ('falls_to', 'Time it falls to a level')),
    help="Time-dependent study: '' = the final state; max / min = the largest / smallest value over every time step of "
         'the run, with its time and place in the log and in summary.json derived_extremes; rises_to / falls_to = the '
         'time it first reaches level',
    tip='For a time-dependent study: which moment the value belongs to.\n\n'
        '- Final state: the value at the end of the run. Its curve over the output times is drawn in the Derived '
        'values tab in any case.\n'
        '- Largest or smallest over time: looked for at every time step, not only at the output times, so a short peak '
        'between two outputs is not missed. The log tells when and where it occurred.\n'
        '- Time it rises or falls to a level: when the value first reaches the level below, for example how long a '
        'part takes to become too hot. No number if the run ends before.')
DERIVED_LEVEL = Param(
    'level', 'float', None, label='Level', optional=True,
    help='rises_to / falls_to: the value to reach, in the unit of the expression (number or expression of parameters)',
    tip='The value that has to be reached, in the unit of the expression. Used only when the time or position at which '
        'a level is reached is asked for.')
DERIVED_POINT_TIP = ('Point object where Value at a position reads the expression; for Mode volume, the point whose '
                      'value replaces the maximum (empty: the maximum).')
CURVE_INTERFACE_TIP = ('Read the field along the line from one side of a material edge: each sample takes the side '
                        'named by the interface selection and extends the field from there right up to the line, so '
                        'it never mixes the two materials. Draw the line along the outline of the objects.')
CURVE_PROJECTION_CHOICES = [('', 'None: the field as it is'), ('normal', 'Normal part (across the outline)'),
                             ('tangential', 'Tangential part (along the outline)')]
CURVE_SAMPLING_CHOICES = [('nearest', 'Nearest cell (the cell holding each point)'),
                           ('trilinear', 'Interpolated between the surrounding cells')]
CURVE_SAMPLING_TIP = ('For a line through the volume (six coordinates: start x, y, z and end x, y, z) only.\n\n'
                       '- Nearest cell: each point along the line shows the value of the cell it lies in, so a '
                       'slanted line shows steps.\n'
                       '- Interpolated: each point blends the eight cell centres around it, so a smooth field '
                       'looks smooth along any direction.\n\n'
                       'A line in a cut plane (four coordinates) always uses the nearest cell.')
CURVE_PROJECTION_TIP = ('With an interface: pick the x part of a field (for example ex_re); the line then shows the '
                         'part of the field arrow that points across the outline (normal) or along it (tangential), '
                         'read from the chosen side together with its y part.')
DERIVED_INTERFACE_TIP = ('Read the expression along the outline of an interface selection, from the side that '
                          'selection names, instead of over areas.\n\n'
                          'The expression may then also use the outward normal (normal_x, normal_y) and the tangent '
                          '(tangent_x, tangent_y) of the outline, for example em_ex_re*normal_x + em_ey_re*normal_y '
                          'for the normal part of a field. Mean and integral weigh each point by its length of '
                          'outline.')
RESULT_DERIVED_OPERATION = Param(
    'operation', 'choice', 'mean', label='Operation', choices=SOURCE_DERIVED_OPERATIONS,
    choice_labels=tuple(entry for entry in DERIVED_OPERATION_LABELS if entry[0] in SOURCE_DERIVED_OPERATIONS),
    help='Over the samples: mean / max / min of the finite ones, integral = trapezoid over the abscissa, last sample, '
         'the value at an abscissa, or (at_max / at_min) in the sample where another expression is largest / smallest; '
         'rises_to / falls_to = the abscissa (the time of a history) where the samples first reach level',
    tip='How the samples of the result are reduced to one number.\n\n'
        '- Mean: average of the samples.\n'
        '- Maximum: largest sample.\n'
        '- Minimum: smallest sample.\n'
        '- Integral: area under the curve along its horizontal axis.\n'
        '- Last sample: the final sample.\n'
        "- Value at a position: the value at 'At'.\n"
        '- Position of the maximum: where the curve peaks, on its horizontal axis.\n'
        '- Width at half maximum: full width of the highest peak at half its height.\n'
        "- Value where another is largest or smallest: the value in one row of a table, the one in which 'Where "
        "largest or smallest' has its largest or smallest value. For example the frequency of the mode with the "
        'highest quality factor.\n'
        "- Where it rises or falls to a level: the position on the horizontal axis (the time, for a history) at which "
        "the curve first reaches 'Level'.\n"
        "- Polynomial, exponential and Lorentzian fit: one fitted number, chosen under 'Fitted quantity'.\n"
        '- Several Lorentzian peaks, resonance poles (complex): several lines fitted together; the number of lines '
        "is set under 'Degree or peak count'.")
RESULT_DERIVED_EXPRESSION_TIP = ('Quantity evaluated for every sample of the result: an expression of the sample '
                                  'names listed below and parameters, such as 1 - fraction_positive.')
FIT_OPERATIONS = tuple(FIT_QUANTITIES)
DERIVED_WINDOW = Param(
    'window', 'float_list', (), label='Window',
    visible_if=(('operation', tuple(operation for operation in SOURCE_DERIVED_OPERATIONS
                                    if operation not in ('last', 'at'))),),
    help='[lo, hi] bounds on the abscissa of the source (its unit), numbers or parameter expressions; empty = every '
         'sample',
    tip='Part of the horizontal axis the reduction uses: two values, low and high, in the unit of that axis (for '
        'example 1.5e-6, 1.6e-6 for a spectrum in metres).\n\n'
        'Empty: every sample.')
DERIVED_WAVELENGTH = Param(
    'wavelength', 'float', None, label='Wavelength', unit='m', optional=True, min=0.0, min_exclusive=True,
    help='far_field sources: vacuum wavelength of the pattern (the nearest recorded one); empty = the first',
    tip='Which recorded wavelength of the far-field pattern is used; the nearest one is taken.\n\n'
        'Empty: the first recorded wavelength.')
DERIVED_DEGREE = Param('degree', 'int', 1, label='Degree or peak count', min=0, max=MAX_FIT_DEGREE,
                        visible_if=(('operation', DEGREE_FIT_OPERATIONS),),
                        help=f'polyfit: polynomial degree 0 .. {MAX_FIT_DEGREE}; multi_lorentz_fit / pole_fit: number '
                             f'of peaks / poles 1 .. {MAX_FIT_DEGREE}',
                        tip='- Polynomial fit: highest power of the polynomial, 1 fits a straight line, 2 a parabola.\n'
                            '- Several Lorentzian peaks and resonance poles: how many lines are fitted together; '
                            'they are numbered from the lowest position up.')
FIT_QUANTITY_LABELS = {'amplitude': 'Amplitude', 'rate': 'Rate (per unit of the horizontal axis)',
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
                        'skew': 'Skew (height of the odd part of the line)',
                        'slope': 'Slope of the background', 'peak': 'Position of the largest value of the line',
                        'peak_value': 'Largest value of the line', 'dip': 'Position of the smallest value of the line',
                        'dip_value': 'Smallest value of the line', 'spacing': 'Mean spacing of neighbouring lines'}
DERIVED_TOLERANCE = Param(
    'tolerance', 'float', None, label='Tolerance of the reference', unit='1', optional=True, min=0.0,
    help='Largest accepted relative error to the reference: a run above it warns; empty = not checked',
    tip='Largest relative difference to the reference that you accept. A run that misses it says '
        'so in the messages.\n\n'
        'Empty: the value is not checked. Needs a reference.')
DERIVED_UNIT = Param(
    'unit', 'str', '', label='Unit',
    help='unit of the value for tables, curves and the summary; empty = that of the field or result it is unchanged',
    tip='Unit shown with the value in tables and curves, e.g. W/m. It only labels the value: nothing is converted.\n\n'
        'Empty: the unit of the field, result or curve when the value is one of its values unchanged, that of the '
        'time or x axis where a level is reached, else none.')
DERIVED_CURVE_REFERENCE = Param(
    'reference', 'expression', None, label='Reference', optional=True,
    help='Analytic curve of x and parameters, drawn grey dotted beside the curve; curve_error = max |curve - '
         'reference| / its range',
    tip='Expected curve, for example from theory: an expression of x (the horizontal axis) and the parameters.\n\n'
        'It is drawn dotted in grey beside the derived curve, and the difference between the two is reported.')
DERIVED_CURVE_TOLERANCE = replace(
    DERIVED_TOLERANCE,
    help='Largest accepted curve error to the reference (max |difference| / its range): a run above it warns; empty = '
         'not checked',
    tip='Largest difference to the reference curve, relative to its range, that you accept. A run that misses it says '
        'so in the messages.\n\n'
        'Empty: the curve is not checked. Needs a reference.')
CURVE_SERIES = Param('series', 'str', '', label='Series',
                      help="Simulated quantity the curve belongs to and takes its colour from: an xy series or table "
                           "column name, 'ratio' (Spectra ratio plot), 'fft' (probe FFT plot), a derived value name or "
                           "a table band such as frequency_2 (sweep); empty = every quantity",
                      tip="Which simulated curve this one belongs to and takes its colour from: a series or table "
                          "column name, 'ratio' (Spectra ratio plot), 'fft' (probe spectrum plot), a derived value or "
                          "a numbered table column such as frequency_2 (Sweep tab).\n\n"
                          'Empty: every quantity of the result.')
CURVE_X_COLUMN = Param('x_column', 'str', '', label='X column',
                        help='Table targets: number column along the horizontal axis (x in the expression); empty = '
                             'the row index from 0',
                        tip='Tables: the column used as the horizontal axis (x in the expression).\n\n'
                            'Empty: the row number, counted from 0.')
CURVE_LINE = Param('line', 'float_list', (), label='Line', unit='m',
                    help='x0, y0, x1, y1 in m (numbers or parameter expressions): the profile runs from (x0, y0) to '
                         '(x1, y1); 3D models also x0, y0, z0, x1, y1, z1: a straight path in any direction through '
                         'the volume (then no cut height; every snapshot stores its profile)',
                    tip='Start and end of the line in metres, as numbers or expressions of parameters: x0, y0, x1, '
                        'y1.\n\n'
                        '3D models: these four for a line in a horizontal cut, or x0, y0, z0, x1, y1, z1 for a '
                        'straight line in any direction through the volume.')
CURVE_PLANE = Param('plane', 'float', None, label='Cut height (z)', unit='m', optional=True,
                     help='3D models: height of the horizontal cut the line lies in; empty = the cut plane chosen in '
                          'the Results panel')
CURVE_SNAPSHOT = Param('snapshot', 'str', None, label='Snapshot', optional=True,
                        help="Stored snapshot to sample instead of the final state: its number from 0 (negative from "
                             "the end) or its label such as 'mode 2' or 'resonance 1'; the field must be stored "
                             '(a line through the volume, or on triangles and tetrahedra: any field)')
DERIVED_CURVE_PARAMS = (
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
DERIVED_CURVE_INPUTS_TIP = ("One input per line: a name, '=', then the result and the sample to read, written "
                             "physics.feature:sample (for example incident = em.flux1:power).\n\n"
                             "The first input that is a curve sets the horizontal axis; later curves are interpolated "
                             "onto it. A single number, such as a table total, enters as a constant.")
CURVE_TARGET_HINTS = {   # target kind -> what its expression may use besides the parameters
    'timeseries': 't = time [s]; iteration = sample number from 1 when every sample has the same time (iterations '
                  'of a stationary study); with Series fft: frequency [Hz], drawn on the probe spectrum plot',
    'flux_spectrum': 'wavelength [m]',
    'far_field': 'angle [rad from +x], wavelength [m] of the shown frequency (normalised to its peak)',
    'xy': 'x in the x unit of the result (wavelength [m] for results versus wavelength)',
    'table': 'x = the X column value in its unit (the row index from 0 when empty)',
    'line': 'x, y [m] on the line (3D: also z) and s [m] = distance from the start point',
    'sweep': 'the swept parameter (every parameter is re-evaluated per point)'}


def curve_input_text(key, kind):
    """Hint text of one result a derived curve can read: its key and its sample names (besides the abscissa)."""
    abscissa, sample_names = RESULT_SAMPLE_NAMES[kind]
    if sample_names is None:
        return f"{key} ({'its series' if kind == 'xy' else 'its number columns'} by name)"
    return f"{key} ({', '.join(name for name in sample_names if name != abscissa)})"


def fit_quantities_of(operation, degree):
    """Fitted quantities of a fit operation (analytic.fit_quantities; an invalid degree read as 1); () for other
    operations."""
    return fit_quantities(operation, degree) or fit_quantities(operation, 1)


def fit_quantity_label(name):
    """Drop-down text of a fitted quantity: a named one, a per-peak '<name>_<k>' or a polyfit 'c<k>'."""
    if name in FIT_QUANTITY_LABELS:
        return FIT_QUANTITY_LABELS[name]
    base, _, number = name.rpartition('_')
    if number.isdigit() and base in FIT_QUANTITY_LABELS:
        return f'{FIT_QUANTITY_LABELS[base]}, line {number}'
    return f'Coefficient of x^{name[1:]}'


def fit_param(operation, degree):
    """'fit' choice Param of a derived value with this operation / degree (shown for the fit operations only)."""
    quantities = fit_quantities_of(operation, degree) or fit_quantities_of('polyfit', MAX_FIT_DEGREE)
    labels = tuple((name, fit_quantity_label(name)) for name in quantities)
    return Param('fit', 'choice', None, label='Fitted quantity', choices=quantities, choice_labels=labels,
                 visible_if=(('operation', FIT_OPERATIONS),),
                 help='Fit operations: the fitted number reported (polyfit c<k> = coefficient of x**k; exp_fit '
                      'y = amplitude exp(rate x); lorentz_fit y = offset + amplitude / (1 + (2 (x - center) / fwhm)^2); '
                      'fano_fit the same with a skewed line on a straight background; '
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


def default_fit(operation, degree):
    """First fitted quantity of a fit operation (polyfit: the highest coefficient), '' for other operations."""
    quantities = fit_quantities_of(operation, degree)
    if not quantities:
        return ''
    return quantities[-1] if operation == 'polyfit' else quantities[0]


RESULTS_INTRO = ('Fields, probes and spectra appear under Results (end of the model tree) after a run.\n\n'
                 'A derived value turns a field into one number after every run, such as the mean temperature of an '
                 'area or the total absorbed power.\n\n'
                 'An analytic curve draws a formula dashed over a result, the sweep plot or a line profile, for '
                 'comparison.\n\n'
                 'A derived curve computes a new curve from result curves after every run, such as transmitted over '
                 'incident power.')
DERIVED_VALUES_INTRO = ('A derived value turns a field into one number after every run, such as the mean temperature '
                        'of an area or the total absorbed power. The values are listed in the Results panel and, in a '
                        'sweep, plotted over the swept parameter.')
ANALYTIC_CURVES_INTRO = ('An analytic curve draws a formula dashed over a result curve, the sweep plot or a line '
                         'profile, for comparison with the simulation.')
DERIVED_CURVES_INTRO = ('Derived curves are computed from result curves after every run and shown in the Derived '
                        'curves tab of the Results panel. Curves with the same plot name are drawn together: each plot '
                        'is a sub-node here and a choice in that tab.')
COMPUTED_RESULTS_INTRO = ('The fields, probes and spectra of the last build or run are in the Results panel. Derived '
                          'values, analytic curves and derived curves are set up under Result settings.')
ROOT_ADDERS = {'derived_values': ('derived_value',), 'analytic_curves': ('analytic_curve',),
               'derived_curves': ('derived_curve',)}   # result group root -> RESULT_SETTING_ADDERS kinds
DERIVED_SOURCE_TIP = ('What the value is computed from: fields over an area, the samples of a monitor or probe result, '
                      'a derived curve, or all points of the parameter sweep: then it is one number of the whole sweep, '
                      'such as the voltage at which a current reaches a level, computed once after it.')
DERIVED_EVALUATION_MESH_TEXT = ('the fields are evaluated on it (the mesh of the first physics the expression names; '
                                'fields of other meshes are interpolated)')
DERIVED_SELECTION_TITLE = 'Selection (empty or all = whole domain)'
CURVE_TARGET_TIP = 'Simulated curve the analytic one is drawn over'
CURVE_FIELD_TIP = 'Output field sampled along the line (final state)'


def derived_plot_text(spec, plot) -> str:
    members = [curve.name for curve in spec.derived_curves if (curve.plot or curve.name) == plot]
    return (f"Curves in this plot: {', '.join(members)}. Renaming the plot moves all of them; a curve's own Plot "
            'setting moves it to another plot.')


def interface_names(spec) -> list:
    return [selection.name for selection in spec.selections if selection.kind == 'interface']


def derived_form(document, name) -> dict:
    """Description of a derived value's form: source entries, the interface and point drop-downs (None when not shown),
    the value Params, the expression names its context accepts, the hint texts, the evaluation mesh name (None: not
    shown) and whether the selection picker is shown."""
    spec, registry = document.spec, document.registry
    derived = spec.derived_value(name)
    sources = document.result_features(DERIVED_RESULT_KINDS)
    curve_sources = [(curve.name, f'{curve.name} (derived curve)') for curve in spec.derived_curves]
    form = {'source_entries': [(None, 'Fields over the selection')]
            + [(key, f'{key} ({kind})') for key, kind in sources] + curve_sources
            + ([(SWEEP_SOURCE, 'All points of the parameter sweep')]
               if spec.study.sweep is not None or derived.source == SWEEP_SOURCE else []),
            'interface_entries': None, 'interface': None, 'point_entries': None, 'evaluation_mesh': None}
    earlier_names = frozenset(other.name for other in spec.derived_values[:spec.derived_values.index(derived)])
    global_value = derived.source is None and derived.operation == GLOBAL_DERIVED_OPERATION
    interface = None
    over_time = (DERIVED_OVER_TIME,) if spec.study.type == TIME_DEPENDENT_STUDY or derived.over_time else ()
    level = (DERIVED_LEVEL,) if derived.over_time in PASSAGES or derived.level is not None else ()
    if global_value:   # no fields, selection or point (validate _check_global_expression)
        scalar_names = scalar_output_names(spec, registry)
        params = (GLOBAL_DERIVED_EXPRESSION, FIELD_DERIVED_OPERATION, DERIVED_UNIT, DERIVED_REFERENCE, DERIVED_TOLERANCE,
                  *over_time, *level)
        names = frozenset(scalar_names) | {'t'} | earlier_names
        hint = ('Computed numbers you can use: ' + ', '.join(sorted(scalar_names)) if scalar_names else '')
        if not earlier_names:
            hint += ('; ' if hint else '') + 'add the values to combine above this one first'
    elif derived.source is None:   # names as in validate / Session.evaluate
        interfaces = interface_names(spec)
        if len(derived.selection) == 1 and derived.selection[0] in interfaces:
            interface = derived.selection[0]
        if interfaces:
            form['interface_entries'] = [(None, 'None: reduce over areas')] + [(item, item) for item in interfaces]
            form['interface'] = interface
        if derived.operation in ('at', 'mode_volume'):
            points = [obj.name for obj in spec.geometry if obj.kind == 'point']
            form['point_entries'] = [('', 'None (Mode volume: the maximum)')] + [(item, item) for item in points]
        field_names = output_field_names(spec, registry)
        scalar_names = scalar_output_names(spec, registry)
        params = (FIELD_DERIVED_EXPRESSION, FIELD_DERIVED_OPERATION, EXCEEDED_SIZE, EXCEEDED_FRACTION,
                  DERIVED_UNIT, DERIVED_REFERENCE, DERIVED_TOLERANCE, *over_time, *level)
        names = (frozenset(field_names) | frozenset(scalar_names) | COORDINATE_NAMES | earlier_names
                 | (frozenset(INTERFACE_VARIABLES) if interface else frozenset()))
        hint = 'Fields you can use in the expression: ' + ', '.join(sorted(field_names)) if field_names else ''
        if scalar_names:
            hint += ('; ' if hint else '') + 'computed numbers: ' + ', '.join(sorted(scalar_names))
        if interface:
            hint += (('; ' if hint else '') + 'on the interface also ' + ', '.join(INTERFACE_VARIABLES)
                     + ' (outward normal and tangent of the objects)')
        if several_meshes(spec):   # S7.2 D3: the evaluation mesh
            form['evaluation_mesh'] = evaluation_mesh(spec, registry, derived.expression)
    else:
        if is_curve_source(derived.source):   # a derived curve: its values by the curve name, abscissa x
            source_kind, sample_names = 'xy', (derived.source, 'x')
        elif derived.source == SWEEP_SOURCE:   # the values of the points by their names, x = the swept parameter
            source_kind, sample_names = 'xy', ('x', *sorted(sweep_sample_names(spec)))
        else:
            source_kind = dict(sources).get(derived.source)
            sample_names = RESULT_SAMPLE_NAMES.get(source_kind, (None, None))[1]
        expression_param = Param('expression', 'expression' if sample_names is not None else 'str', None,
                                 label='Expression',
                                 help='Expression of the result sample names and parameters, evaluated per sample '
                                      '(e.g. power, 1 - fraction_positive)',
                                 tip=RESULT_DERIVED_EXPRESSION_TIP)
        params = [expression_param, RESULT_DERIVED_OPERATION, DERIVED_AT, DERIVED_BY, DERIVED_WINDOW]
        if derived.operation in PASSAGES or derived.level is not None:
            params.append(DERIVED_LEVEL)
        if source_kind == 'far_field' or derived.wavelength is not None:   # shown elsewhere only to clear it
            params.append(DERIVED_WAVELENGTH)
        params += [fit_param(derived.operation, derived.degree), DERIVED_DEGREE, DERIVED_UNIT, DERIVED_REFERENCE,
                   DERIVED_TOLERANCE]
        names = frozenset(sample_names or ()) | earlier_names
        hint = ('Sample names: ' + ', '.join(sample_names) if sample_names is not None else
                'Sample names: x (curves) or row (tables), each series or number column by its name and the other '
                'numbers of the result (see its description); an unknown name gives NaN (not a number). A name such '
                'as abs without "(" is the sample, with "(" the function')
    form.update(params=tuple(params), expression_names=names, hint=hint,
                earlier=('Derived values listed above this one: ' + ', '.join(sorted(earlier_names))
                         if earlier_names else ''),
                selection_shown=derived.source is None and interface is None and not global_value)
    return form


def derived_values(spec, name) -> dict:
    derived = spec.derived_value(name)
    return {'expression': derived.expression, 'operation': derived.operation, 'at': derived.at,
            'reference': derived.reference, 'tolerance': derived.tolerance, 'window': derived.window,
            'wavelength': derived.wavelength, 'fit': derived.fit, 'degree': derived.degree,
            'by': derived.by, 'over_time': derived.over_time, 'exceeded_size': derived.exceeded_size,
            'exceeded_fraction': derived.exceeded_fraction, 'level': derived.level,
            'unit': derived.unit}


def output_field_entries(registry, spec) -> list:
    """('physics.field', label) of every output field of the registered physics available in the study type."""
    entries = []
    for physics, physics_type in known_physics(spec, registry):
        entries.extend((f'{physics.name}.{info.name}', f'{physics.name}.{info.name}  ({info.label})')
                       for info in physics_type.output_fields if info.available_in(spec.study.type))
    return entries


def curve_form(document, name) -> dict:
    """Description of an analytic curve's form: target entries, the line field / sampling / interface / projection
    drop-downs (None when not shown), the curve Params, the expression names and the variables hint."""
    spec = document.spec
    curve = spec.analytic_curve(name)
    features = document.result_features(CURVE_RESULT_KINDS)
    target_kind = curve.target if curve.target in CURVE_TARGETS else dict(features).get(curve.target)
    variables = curve_variables(target_kind, curve.series) if target_kind in CURVE_VARIABLES else ()
    params = [Param('expression', 'expression', None, label='Expression',
                    help='Analytic formula of the parameters and the target variables (see below)')]
    form = {'target_entries': [(key, f'{key} ({kind})') for key, kind in features]
            + [('sweep', 'Sweep plot (versus the swept parameter)'), ('line', 'Line profile of a field')],
            'field_entries': None, 'sampling_shown': False, 'interface_entries': None}
    if target_kind == 'table':
        params.append(CURVE_X_COLUMN)
    if target_kind != 'line':
        params.append(CURVE_SERIES)
    else:
        params += [CURVE_LINE, CURVE_PLANE, CURVE_SNAPSHOT] if spec.is_3d else [CURVE_LINE, CURVE_SNAPSHOT]
        form['field_entries'] = output_field_entries(document.registry, spec)
        form['sampling_shown'] = spec.is_3d or curve.sampling != 'nearest'   # 3D segments (elsewhere: to reset it)
        interfaces = interface_names(spec)
        if (interfaces and not spec.is_3d) or curve.interface:
            form['interface_entries'] = ([('', 'None: the cell holding each sample')]
                                         + [(item, item) for item in interfaces])
    form.update(params=tuple(params), expression_names=frozenset(variables),
                hint=(f'Variables: {CURVE_TARGET_HINTS[target_kind]}; drawn dashed in the colour of the simulated '
                      'curve, evaluated over the parameters of the last build.'
                      if target_kind in CURVE_TARGET_HINTS else ''))
    return form


def curve_values(spec, name) -> dict:
    curve = spec.analytic_curve(name)
    return {'expression': curve.expression, 'series': curve.series, 'line': curve.line, 'x_column': curve.x_column,
            'plane': curve.plane, 'snapshot': None if curve.snapshot is None else str(curve.snapshot)}


def derived_curve_values(spec, name) -> dict:
    curve = spec.derived_curve(name)
    return {param.name: getattr(curve, param.name) for param in DERIVED_CURVE_PARAMS}


def derived_curve_reference_values(spec, name) -> dict:
    curve = spec.derived_curve(name)
    return {'reference': curve.reference, 'tolerance': curve.tolerance}


def derived_curve_names(spec, name) -> frozenset:
    """Names a derived curve's expression may use: its input aliases and the curve variables."""
    curve = spec.derived_curve(name)
    aliases = frozenset(curve.inputs) if isinstance(curve.inputs, dict) else frozenset()
    return aliases | frozenset(DERIVED_CURVE_VARIABLES)


def derived_curve_hint(document) -> str:
    features = '; '.join(curve_input_text(key, kind) for key, kind in document.result_features(DERIVED_RESULT_KINDS))
    swept = ('' if document.spec.study.sweep is None else
             '; for a curve over the parameter sweep: '
             + ', '.join(f'{SWEEP_SOURCE}:{name}' for name in sorted(sweep_sample_names(document.spec))))
    return ('Results you can read: ' + (features or 'none (add a monitor or probe)') + swept
            + '. The expression may also use gradient(y) (derivative along x) and cumtrapz(y) (running integral from '
              'the first x). Computed after every run and drawn in the Derived curves tab of the Results panel.')


# ---- edits: apply(spec) functions of document.mutate (section 'results') ----
def derived_attribute_edit(name, attribute, value):
    """apply setting one derived value field; an operation change resets fit / degree to suit it."""
    if attribute == 'expression' and value is not None and not isinstance(value, str):
        value = format_number(value)
    if attribute == 'by' and not isinstance(value, str):
        value = '' if value is None else format_number(value)
    if attribute == 'window' and value is None:
        value = []
    if attribute == 'over_time' and value is None:
        value = ''

    def apply(spec):
        derived = spec.derived_value(name)
        if attribute == 'tolerance' and isinstance(value, str):
            raise ValueError('the tolerance must be a number (a relative error), not an expression')
        setattr(derived, attribute, value)
        if attribute == 'operation' and value == GLOBAL_DERIVED_OPERATION and derived.source is None:
            derived.selection, derived.point = [], ''   # it reads no fields
        if attribute in ('operation', 'over_time') and not {derived.operation, derived.over_time} & set(PASSAGES):
            derived.level = None
        if attribute == 'operation' and value != 'exceeded_level':
            derived.exceeded_size = derived.exceeded_fraction = None
        if attribute == 'operation' and value not in FIT_QUANTITIES:
            derived.fit, derived.degree = '', 1
        elif attribute in ('operation', 'degree') and derived.fit not in fit_quantities_of(derived.operation,
                                                                                          derived.degree):
            derived.fit = default_fit(derived.operation, derived.degree)
    return apply


def derived_interface_edit(name, interface):
    """apply reducing a field derived value along an interface selection (its whole selection) or, None, over
    areas."""
    def apply(spec):
        derived = spec.derived_value(name)
        derived.selection = [] if interface is None else [interface]
        if interface is not None and derived.operation not in INTERFACE_OPERATIONS:
            derived.operation, derived.point = 'mean', ''
    return apply


def derived_source_edit(name, source):
    """apply switching a derived value between fields (None), a feature result and a derived curve; a source clears
    the selection, fields drop the source-only operation, at, window, wavelength, fit and degree."""
    def apply(spec):
        derived = spec.derived_value(name)
        derived.source = source
        if source is not None:
            derived.selection, derived.point, derived.over_time = [], '', ''
            derived.exceeded_size = derived.exceeded_fraction = None
            derived.level = derived.level if derived.operation in PASSAGES else None
            if derived.operation not in SOURCE_DERIVED_OPERATIONS:
                derived.operation = 'mean'
            if is_curve_source(source):
                derived.wavelength = None   # far_field sources only
        else:
            if derived.operation not in SOURCE_FREE_DERIVED_OPERATIONS:
                derived.operation = 'mean'
            derived.at = derived.level = None   # fields: 'at' reads the point object instead
            derived.window, derived.wavelength, derived.fit, derived.degree, derived.by = [], None, '', 1, ''
    return apply


def curve_attribute_edit(name, attribute, value):
    """apply setting one analytic curve field (a snapshot text: an integer is an index, other text a label, empty the
    final state)."""
    if attribute == 'expression' and value is not None and not isinstance(value, str):
        value = format_number(value)
    if attribute in ('series', 'x_column') and value is None:
        value = ''
    if attribute == 'snapshot':
        text = '' if value is None else str(value).strip()
        value = int(text) if text.lstrip('+-').isdigit() else (text or None)

    def apply(spec):
        setattr(spec.analytic_curve(name), attribute, value)
    return apply


def derived_curve_attribute_edit(name, attribute, value):
    if attribute == 'expression' and value is not None and not isinstance(value, str):
        value = format_number(value)
    if attribute in ('plot', 'label', 'unit') and value is None:
        value = ''

    def apply(spec):
        if attribute == 'tolerance' and isinstance(value, str):
            raise ValueError('the tolerance must be a number (a relative error), not an expression')
        setattr(spec.derived_curve(name), attribute, value)
    return apply


def curve_target_edit(document, name, target):
    """apply retargeting an analytic curve; 'line' gets a default line and field when it has none, others clear
    them (reads the document's default line target now, outside the mutate)."""
    default_line, default_field = document.default_line_target()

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
    return apply
