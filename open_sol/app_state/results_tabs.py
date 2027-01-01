"""Data of the Probes, Spectra, Far field, DFT and Curves & tables result views (web.results_api): which results each
tab lists, their plots as xy dicts (model.result_views.curve_xy), the Spectra quantities and ratios, the far-field polar
pattern, wavelength / DFT choices and the worker-side DFT map read (float64: |H_z|^2 ~ 1e-35 underflows float32). numpy
only."""
import numpy as np

from ..core.renderer import FieldInfo
from ..core.wavelengths import wavelength_label
from ..model.analytic import (FAR_FIELD_DB_FLOOR, band_gap_texts, is_iteration_series, numeric_table_columns,
                              result_curves, sweep_curve, table_xy)
from ..model.expressions import error_message
from ..model.result_views import curve_xy, sorted_xy, sweep_plots, sweep_xy
from ..viz.common import normalised_db, probe_spectrum, safe_ratio
from .canvas_field import time_text
from .results_plots import CURVE_ERRORS, REFERENCE_COLOR, SERIES_COLORS, feature_curve_lines
from .results_text import display_label

FLUX_SERIES = 'power'   # AnalyticCurveSpec.series of a flux spectrum's power (FLUX_QUANTITY)
FLUX_QUANTITY = 'flux toward +x / +y'   # Spectra quantity name of a flux_spectrum's power (sign convention)
FLUX_PER_CW_QUANTITY = 'continuous-wave flux toward +x / +y'   # Spectra quantity of a flux spectrum's power_per_cw
FLUX_QUANTITY_SERIES = {FLUX_QUANTITY: FLUX_SERIES, FLUX_PER_CW_QUANTITY: 'power_per_cw'}   # -> curve series
_FLUX_SERIES_QUANTITY = {series: quantity for quantity, series in FLUX_QUANTITY_SERIES.items()}   # result_curves
SPECTRUM_SHOW_CHOICES = ('Results', 'Ratio to reference')   # Spectra Show choice; index 1 = ratios
HZ_DFT_QUANTITY = 'abs(H_z)^2'   # DFT tab label of an H_z monitor's 'hz_intensity'
POLAR_TITLE = 'Normalised far-field power (linear)'
PROBE_PREVIEW_NOTE = 'Live preview (min / max per display bin)'
FFT_DECIMATED_NOTE = 'Spectrum of the thinned-out live preview: available after the run'
RESULT_LIST_TIP = 'Select the results to plot. With none selected, all are plotted.'
SPECTRUM_SHOW_TIP = ('Results: each selected result as computed.\n\n'
                     'Ratio to reference: each selected result divided by the reference result at every wavelength '
                     '(for example a transmission).\n\n'
                     'The list next to the plot choice shows all curves or one of them.')
SPECTRUM_PLOT_TIP = ('Quantity plotted for each selected result that has it.\n\n'
                     'For example the power through a flux monitor, or one series of a mode monitor or probe.')
DFT_NOTE = ('Field intensity over the monitor box at the chosen wavelength, from its discrete Fourier transform '
            '(DFT): the electric field intensity, or for a magnetic field out of plane physics also the magnetic one. '
            'Export it from the Field tab.')
DFT_TIP = ('Electric field out of plane: |E_z|^2. Magnetic field out of plane: |E_x|^2 + |E_y|^2, or |H_z|^2. '
           'Fetched for one wavelength on demand.')
TABLE_X_TIP = 'Column plotted along the horizontal axis; the other number columns are plotted against it'
XY_SERIES_TIP = ('Plot every series of the chosen unit, or one of them alone.\n\n'
                 'For a thermal noise spectrum over several materials, psd is the combined noise and psd_<material> '
                 'the share of one material.')


def key_text(key):
    """'physics.feature' of a (physics, feature) key."""
    return f'{key[0]}.{key[1]}'


# ---- which result goes to which tab ----
def keys_by_kind(feature_results):
    """{result kind: [(physics, feature)]} of a BuildSummary.feature_results list, in feature order."""
    by_kind = {}
    for physics, feature, result_kind in feature_results:
        by_kind.setdefault(result_kind, []).append((physics, feature))
    return by_kind


def curve_result_keys(feature_results, wavelength_xy_keys):
    """(spectrum keys, curves & tables keys): flux spectra + xy results known to be versus wavelength
    (wavelength_xy_keys: the fetched ones that were), then tables + the other xy results."""
    spectrum_keys, xy_table_keys = [], []
    for physics, feature, result_kind in feature_results:
        key = (physics, feature)
        if result_kind == 'flux_spectrum' or (result_kind == 'xy' and key in wavelength_xy_keys):
            spectrum_keys.append(key)
        elif result_kind in ('xy', 'table'):
            xy_table_keys.append(key)
    return spectrum_keys, xy_table_keys


# ---- probes ----
def iteration_axis(times):
    """(1-based sample index, axis label) when every sample shares one time (stationary iterations), else None;
    the rule of visualization._draw_timeseries."""
    times = np.asarray(times, dtype=np.float64)
    if not is_iteration_series(times):
        return None
    return np.arange(1, times.size + 1), f'Iteration (all at t = {time_text(times[0])})'


def probes_decimated(timeseries):
    """True while a timeseries dict among the selected probes ({key: dict or None}) is a decimated live preview."""
    return any((result or {}).get('decimation_stride', 1) > 1 for result in timeseries.values())


def probe_plots(timeseries):
    """[(name, xy)] of the selected probes {key: timeseries dict or None}: the timed ones vs time and the
    stationary-iteration ones vs the 1-based index ('Probe iterations' beside timed ones); preview set while a series
    is a decimated live preview."""
    timed, iterated, iteration_labels, decimated_groups = [], [], set(), set()
    temperatures = tuple(key_text(key) for key, result in timeseries.items() if (result or {}).get('temperature'))
    for key, result in timeseries.items():
        if result is None or np.size(result['t']) == 0:
            continue
        axis = iteration_axis(result['t'])
        if axis is not None:   # stationary iterations, all at one t: vs index with symbols, no FFT
            iteration_labels.add(axis[1])
            group, curves = 'iterated', iterated
        else:
            group, curves = 'timed', timed
        xy = result_curves(result)['']   # its one series vs t, or vs the 1-based iteration
        (series, values), = xy['series'].items()
        curves.append((key_text(key), xy['x'], values, xy['series_units'][series]))
        if result.get('decimation_stride', 1) > 1:
            decimated_groups.add(group)
    plots = []
    if timed:
        plots.append(('Probe values', curve_xy(timed, 'Time', 's', 'Value', preview='timed' in decimated_groups,
                                               temperatures=temperatures)))
    if iterated:
        x_label = iteration_labels.pop() if len(iteration_labels) == 1 else 'Iteration'
        plots.append(('Probe iterations' if timed else 'Probe values',
                      curve_xy(iterated, x_label, '', 'Value', preview='iterated' in decimated_groups,
                               temperatures=temperatures)))
    return plots


def fft_eligible(result):
    """True for a timed (not stationary-iteration), non-decimated, non-empty probe timeseries."""
    return not (result is None or np.size(result['t']) == 0 or iteration_axis(result['t']) is not None
                or result.get('decimation_stride', 1) > 1)


def probe_fft_curve(key, result, remove_mean, spectrum=None):
    """(series name, frequency, |FFT| dt, unit) of a timed, non-decimated probe, None for the others; spectrum: a
    cached probe_spectrum of it."""
    if not fft_eligible(result):
        return None
    if spectrum is None:
        spectrum = probe_spectrum(result['t'], result['values'], remove_mean)
    if spectrum is None:
        return None
    unit = f"{result.get('unit') or ''} s".strip()   # |FFT| dt: [probe unit s], units with spaces
    return key_text(key), spectrum[0], spectrum[1], unit


def fft_plots(curves):
    """The one 'Probe spectra' plot of probe_fft_curve entries (log y), [] without any."""
    return [('Probe spectra', curve_xy(curves, 'Frequency', 'Hz', 'FFT magnitude', log_y=True))] if curves else []


def fft_overlay_options(xy, series):
    """feature_curve_lines options of the analytic curves over one drawn probe spectrum series: the FFT series only,
    at the series' frequencies."""
    from ..model.analytic import FFT_SERIES
    from ..model.result_views import series_x
    return {'series': FFT_SERIES, 'any_series': False, 'frequency': series_x(xy, series)}


# ---- spectra ----
def spectrum_quantities(result):
    """{quantity: (values, unit)} of a spectral result: the series of its analytic.result_curves plot, a flux
    spectrum's power and power_per_cw named FLUX_QUANTITY / FLUX_PER_CW_QUANTITY."""
    plots = result_curves(result)
    if not plots:
        return {}
    xy = plots['']
    names = _FLUX_SERIES_QUANTITY if result.get('kind') == 'flux_spectrum' else {}
    return {names.get(series, series): (values, xy['series_units'][series]) for series, values in xy['series'].items()}


def spectrum_quantity_names(results):
    """Quantities of the fetched spectral results (dicts; others skipped), in first-seen order."""
    names = []
    for result in results:
        if isinstance(result, dict):
            names += [name for name in spectrum_quantities(result) if name not in names]
    return names


def spectrum_curve(result, quantity):
    """(wavelength [m], values float64, unit) of one quantity of a spectral result; None when it lacks the quantity."""
    if not isinstance(result, dict):
        return None
    entry = spectrum_quantities(result).get(quantity)
    if entry is None:
        return None
    wavelength = result['wavelength'] if result.get('kind') == 'flux_spectrum' else result['x']
    return np.asarray(wavelength, dtype=np.float64), np.asarray(entry[0], dtype=np.float64), entry[1]


def spectrum_ratio(curve, reference_curve):
    """values / reference values on identical wavelengths (NaN where the reference vanishes); None on a mismatch."""
    wavelength, values, _ = curve
    reference_wavelength, reference_values, _ = reference_curve
    if wavelength.shape != reference_wavelength.shape or not np.allclose(wavelength, reference_wavelength,
                                                                         rtol=1e-9, atol=0.0):
        return None
    return safe_ratio(values, reference_values)


def ratio_note(reference_key, reference_curve, quantity, mismatched):
    """Status text under the Spectra ratio plot."""
    if reference_key is None:
        return ('Choose a reference for the ratio plot (there is no automatic empty-reference run: use a monitor of '
                'this model or rerun without the scatterer).')
    reference_label = key_text(reference_key)
    if reference_curve is None:
        return f"{reference_label} has no {quantity or 'result'} to divide by."
    if mismatched:
        return f"Wavelengths differ from the reference for: {', '.join(mismatched)}"
    return f'{quantity} relative to {reference_label}.'


def spectrum_plots(results):
    """One plot per quantity: that quantity of every selected spectral result {key: dict or None} having it vs
    wavelength."""
    plots = []
    for quantity in spectrum_quantity_names(results.values()):
        curves = []
        for key, result in results.items():
            curve = spectrum_curve(result, quantity)
            if curve is not None:
                curves.append((key_text(key), *curve))
        plots.append((quantity, curve_xy(curves, 'Wavelength', 'm', quantity)))
    return plots


def ratio_plots(results, reference_key, reference_result):
    """([(quantity, xy)], {quantity: note}): each selected result's quantity / the reference's on identical
    wavelengths (the reference itself skipped), one plot per quantity under the spectrum_plots names."""
    plots, notes = [], {}
    for quantity in spectrum_quantity_names(results.values()):
        reference_curve = None if reference_key is None else spectrum_curve(reference_result, quantity)
        curves, mismatched = [], []
        for key, result in results.items():
            curve = spectrum_curve(result, quantity)
            if curve is None or reference_curve is None or key == reference_key:
                continue
            ratio = spectrum_ratio(curve, reference_curve)
            if ratio is None:
                mismatched.append(key_text(key))
            else:
                curves.append((key_text(key), curve[0], ratio, '1'))
        notes[quantity] = ratio_note(reference_key, reference_curve, quantity, mismatched)
        plots.append((quantity, curve_xy(curves, 'Wavelength', 'm', 'Ratio to reference')))
    return plots, notes


def spectrum_overlay_series(result, plot_name, ratios):
    """(analytic-curve series, any_series) of a drawn spectral result on plot `plot_name`: the ratio series with
    ratios, a flux spectrum's power / power_per_cw series (its series '' curves on the power plot only), else the
    plot (quantity) name."""
    from ..model.analytic import RATIO_SERIES
    if ratios:
        return RATIO_SERIES, True
    if result.get('kind') == 'flux_spectrum':
        series = FLUX_QUANTITY_SERIES[plot_name]
        return series, series == FLUX_SERIES   # series '' = power (analytic.feature_curve)
    return plot_name, True


# ---- far field / DFT ----
def wavelength_text(wavelength):
    """'λ = 1532.5 nm' label of a wavelength [m] (core.wavelengths.wavelength_label as displayed)."""
    return display_label(wavelength_label(float(wavelength)))


def wavelength_labels(result):
    """Wavelength-choice labels of a fetched spectral result ([] while it is not fetched)."""
    if not isinstance(result, dict):
        return []
    return [wavelength_text(wavelength) for wavelength in np.atleast_1d(result['wavelength'])]


def far_field_plots(key, result, frequency_index):
    """[(name, xy or None)]: the far field at one wavelength in dB below its peak vs angle (its 'wavelength' kept);
    [(name, None)] before it is fetched or for an index out of range."""
    plots = list(result_curves(result).values()) if isinstance(result, dict) else []
    if not 0 <= frequency_index < len(plots):
        return [(key_text(key), None)]
    xy = plots[frequency_index]   # analytic.FAR_FIELD_SERIES in dB below its peak vs degrees
    wavelength = xy['wavelength']
    return [(f'{key_text(key)}, {wavelength_text(wavelength)}', sorted_xy(xy, wavelength=wavelength))]


def far_field_polar(result, frequency_index):
    """(angles [rad], power normalised to its peak) of one wavelength of a far-field result."""
    angles = np.asarray(result['angles'], dtype=np.float64)
    normalised, _db = normalised_db(np.atleast_2d(result['power'])[frequency_index], FAR_FIELD_DB_FLOOR)
    return angles, normalised


def polar_curve_transform(angle, values):
    """Analytic far-field pattern -> polar plot (x, y): normalised to its own peak, like the simulated one."""
    radius = normalised_db(values)[0]
    return radius * np.cos(angle), radius * np.sin(angle)


def db_curve_transform(angle, values):
    """Analytic far-field pattern -> the dB plot (degrees, dB below its peak)."""
    return np.degrees(angle), normalised_db(values, FAR_FIELD_DB_FLOOR)[1]


def far_field_overlay_options(xy):
    """feature_curve_lines options of the analytic patterns over the far-field dB plot xy (its wavelength)."""
    return {'wavelength': xy['wavelength'], 'transform': db_curve_transform}


def table_overlay_column(result, x_column):
    """x_column filter of the analytic curves over a Curves & tables plot: the chosen column of a table, None for an
    xy result."""
    return x_column if isinstance(result, dict) and result.get('kind') == 'table' else None


def dft_intensity_choices(result):
    """[(choice label, result key)] of a fetched dft_fields metadata result; an H_z monitor adds 'hz_intensity'."""
    from ..physics.em.results import DFT_QUANTITY
    if not isinstance(result, dict):
        return []
    quantity = result.get('quantity', 'intensity')
    choices = [(quantity, 'intensity')]
    if quantity == DFT_QUANTITY['hz']:
        choices.append((HZ_DFT_QUANTITY, 'hz_intensity'))
    return choices


def dft_field_data(session, physics, feature, freq_index, intensity_key='intensity'):
    """Worker read: DFT intensity_key map ('intensity' = the monitor quantity, 'hz_intensity') of a DFT feature at one
    frequency as a float64 FieldData (|H_z|^2 ~ 1e-35 would underflow float32; views cast for display only)."""
    from ..model.session import FieldData
    result = session.feature_result(physics, feature, freq_index=freq_index)
    if intensity_key not in result:
        raise ValueError(f"DFT result of {physics}.{feature} has no '{intensity_key}'")
    quantity = HZ_DFT_QUANTITY if intensity_key == 'hz_intensity' else result.get('quantity', 'intensity')
    info = FieldInfo(name=f'dft_{intensity_key}', label=f'{quantity} at {feature}', unit='a.u.', cmap='inferno')
    return FieldData(physics=physics, component=f'dft_{intensity_key}',
                     values=np.asarray(result[intensity_key], dtype=np.float64), extent=tuple(result['extent']),
                     info=info, time=float(session.time),
                     time_label=wavelength_text(np.atleast_1d(result['wavelength'])[freq_index]),
                     x_centers=np.asarray(result['x_centers']), y_centers=np.asarray(result['y_centers']))


# ---- curves & tables ----
def table_x_columns(result, curve_columns, previous_choices, previous_column):
    """(choices ['' = the row, number columns...], chosen column) of a table result's abscissa choice: the previous
    column when the columns are unchanged, else the x_column of its first analytic curve listed, else the first number
    column (with at least two)."""
    columns = list(numeric_table_columns(result))
    choices = [''] + columns
    if choices == list(previous_choices):
        return choices, previous_column if previous_column in choices else ''
    preferred = next((column for column in curve_columns if column in choices), columns[0] if len(columns) > 1 else '')
    return choices, preferred


def xy_table_view_xy(result, x_column):
    """Plotted xy of a Curves & tables result: the xy result itself, table_xy of a table over x_column (None when
    the column cannot be used)."""
    if result is None or result.get('kind') != 'table':
        return result
    try:
        return table_xy(result, x_column)
    except ValueError:
        return None


def table_headers(result):
    """'column [unit]' headers of a table result (no unit for '' / '1')."""
    columns = [str(column) for column in result['columns']]
    units = [str(unit) for unit in result.get('units') or [''] * len(columns)]
    return [column if unit in ('', '1') else f'{column} [{unit}]' for column, unit in zip(columns, units)]


# ---- sweep ----
def sweep_info_text(sweep, running):
    """Line above the Sweep plots."""
    if not sweep:
        return 'No sweep in the last study.'
    return (f"Sweep over {sweep['parameter']}: {len(sweep['values'])} values"
            + (' done so far (running)' if running else '')
            + ''.join(f'. {text}' for text in (() if running else band_gap_texts(sweep))))


def sweep_view_plots(sweep, units=None, temperatures=()):
    """([(label, xy or None)], {label: quantity (kind, name, series)}, {label: {series: (swept value, result)}},
    [error texts]) of every sweep_plots entry of a sweep table (model.result_views.sweep_xy; units, temperatures: of
    the derived values)."""
    plots, quantities, value_results, errors = [], {}, {}, []
    for label, quantity in sweep_plots(sweep):
        try:
            xy, results = sweep_xy(sweep, *quantity, units=units, temperatures=temperatures)
        except ValueError as exc:
            errors.append(f'{label}: {error_message(exc)}')
            xy, results = None, None
        if results is not None:
            value_results[label] = results
        plots.append((label, xy))
        quantities[label] = quantity
    return plots, quantities, value_results, errors


def sweep_point_markers(quantity, xy, series):
    """True when a Sweep series is drawn with markers: scalar / band plots and one-point value curves (a line-only
    one-point curve draws nothing)."""
    return quantity[0] not in ('result', 'series') or np.size(xy['series'][series]) < 2


def _sweep_curve_line(label, expression, spec, color, style, lines, errors, series=None):
    """Append sweep_curve(expression) as a line (drawn with `series`, None: always); False (error appended) when it
    fails."""
    try:
        x, y = sweep_curve(expression, spec)
    except CURVE_ERRORS as exc:
        errors.append(f'{label}: {error_message(exc)}')
        return False
    lines.append((label, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), color, style, series))
    return True


def sweep_overlay_lines(sweep, quantity, drawn, x_scale, value_results, curve_spec, curves_of, derived_values,
                        parameters_of):
    """([(legend name or None, x, y, colour, style 'dash' | 'reference', drawn series or None = always)], [error
    texts]) drawn over one Sweep plot:
    derived / final plots: the derived value's reference (document expression on sweep_curve's points, else the
    run's per value) and the sweep analytic curves of series name or ''; table plots: the sweep analytic curves of
    each drawn series (and of series '' in the first colour); result plots: each value's analytic curves at its
    parameters. drawn: ((series, colour), ...); curves_of(target) -> the document's AnalyticCurveSpecs on target;
    derived_values: the document's DerivedValueSpecs; parameters_of(value) -> parameters of that swept value."""
    lines, errors = [], []
    quantity_kind, name, result_series = quantity
    if quantity_kind in ('derived', 'final'):
        drawn_reference = False
        for derived in derived_values:
            if derived.name == name and derived.reference is not None:
                expression = (derived.reference if isinstance(derived.reference, str)
                              else repr(float(derived.reference)))
                drawn_reference = _sweep_curve_line(f'{name} reference', expression, curve_spec, REFERENCE_COLOR,
                                                    'reference', lines, errors) or drawn_reference
        stored = (sweep.get('reference') or {}).get(name)
        if not drawn_reference and stored is not None:   # definition removed or failing: the run's references
            values = np.asarray(sweep['values'], dtype=np.float64)
            order = np.arange(values.size) if sweep.get('continued') else np.argsort(values)
            lines.append((f'{name} reference (run)', values[order], np.asarray(stored, dtype=np.float64)[order],
                          REFERENCE_COLOR, 'reference', None))
        analytic = [curve for curve in curves_of('sweep') if curve.series in ('', name)]
        for position, curve in enumerate(analytic, start=1):   # colour 0 is the simulated series
            _sweep_curve_line(f'{curve.name} (analytic)', curve.expression, curve_spec,
                              SERIES_COLORS[position % len(SERIES_COLORS)], 'dash', lines, errors)
    elif quantity_kind == 'table':
        for series, color in (*drawn, ('', SERIES_COLORS[0])):
            for curve in curves_of('sweep'):
                if curve.series == series:
                    _sweep_curve_line(f'{curve.name} (analytic)', curve.expression, curve_spec, color, 'dash',
                                      lines, errors, series or None)
    elif quantity_kind == 'result' and curves_of(name):   # each value's curves at its parameters
        curves = curves_of(name)
        for position, (series, color) in enumerate(drawn):
            value, result = value_results[series]
            kind = result.get('kind') if isinstance(result, dict) else None
            if kind == 'flux_spectrum':
                options = {'series': series_of_result(result_series, FLUX_SERIES), 'x_scale': x_scale}
            elif kind == 'far_field':
                options = {'transform': db_curve_transform}
            elif kind == 'xy' and result['series']:
                options = {'series': series_of_result(result_series, next(iter(result['series']))),
                           'x_scale': x_scale}
            elif kind == 'timeseries':
                options = {}
            else:
                continue
            value_lines, value_errors = feature_curve_lines(curves, result, parameters_of(value),
                                                            legend=position == 0, **options)
            errors += [text for text in value_errors if text not in errors]
            lines += [(line_name, x, y, color, 'dash', series) for line_name, x, y in value_lines]
    return lines, errors


def series_of_result(series, default):
    """A sweep 'result' quantity's series, '' = the result's default."""
    return series or default
