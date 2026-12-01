"""Results panel Probes, Spectra, Far field and DFT tabs (a ResultsPanel mixin): their plots, overlays, controls
and texts (GUI thread; DFT maps fetched through bridge.call)."""
import math

import numpy as np
from PySide6 import QtWidgets
import pyqtgraph as pg

from ..core.renderer import FieldInfo
from ..core.wavelengths import wavelength_label
from ..model.analytic import FAR_FIELD_DB_FLOOR, FFT_SERIES, RATIO_SERIES, is_iteration_series, result_curves, split_key
from ..model.session import FieldData
from ..physics.em.results import DFT_QUANTITY
from ..viz.common import normalised_db, probe_spectrum, safe_ratio
from .forms import display_label, rich_tooltip, wrapped_label
from .plot_view import POINT_OPTIONS, SERIES_COLORS, curve_xy
from .results_common import _FLUX_SERIES, _key_text, _series_x, _sorted_xy, _time_text

_FLUX_QUANTITY = 'flux toward +x / +y'   # Spectra quantity name of a flux_spectrum's power (sign convention)
_SPECTRUM_SHOW_CHOICES = ('Results', 'Ratio to reference')   # Spectra Show combo; index 1 = ratios
_FLUX_PER_CW_QUANTITY = 'continuous-wave flux toward +x / +y'   # Spectra quantity of a flux spectrum's power_per_cw
_FLUX_QUANTITY_SERIES = {_FLUX_QUANTITY: _FLUX_SERIES, _FLUX_PER_CW_QUANTITY: 'power_per_cw'}   # -> curve series
_FLUX_SERIES_QUANTITY = {series: quantity for quantity, series in _FLUX_QUANTITY_SERIES.items()}   # result_curves
_HZ_DFT_QUANTITY = 'abs(H_z)^2'   # DFT tab label of an H_z monitor's 'hz_intensity'


def _dft_field_data(session, physics, feature, freq_index, intensity_key='intensity'):
    """DFT intensity_key map ('intensity' = the monitor quantity, 'hz_intensity') of a DFT feature at one frequency as
    a float64 FieldData for the canvas (|H_z|^2 ~ 1e-35 would underflow float32; the canvas casts for display)."""
    result = session.feature_result(physics, feature, freq_index=freq_index)
    if intensity_key not in result:
        raise ValueError(f"DFT result of {physics}.{feature} has no '{intensity_key}'")
    quantity = _HZ_DFT_QUANTITY if intensity_key == 'hz_intensity' else result.get('quantity', 'intensity')
    info = FieldInfo(name=f'dft_{intensity_key}', label=f'{quantity} at {feature}', unit='a.u.', cmap='inferno')
    return FieldData(physics=physics, component=f'dft_{intensity_key}',
                     values=np.asarray(result[intensity_key], dtype=np.float64), extent=tuple(result['extent']),
                     info=info, time=float(session.time),
                     time_label=_wavelength_text(np.atleast_1d(result['wavelength'])[freq_index]),
                     x_centers=np.asarray(result['x_centers']), y_centers=np.asarray(result['y_centers']))


def _wavelength_text(wavelength):
    """'λ = 1532.5 nm' label of a wavelength [m] (core.wavelengths.wavelength_label as displayed)."""
    return display_label(wavelength_label(float(wavelength)))


def _wavelength_labels(result):
    """Frequency-combo labels of a fetched spectral result ([] while it is not fetched)."""
    if not isinstance(result, dict):
        return []
    return [_wavelength_text(wavelength) for wavelength in np.atleast_1d(result['wavelength'])]


def _dft_intensity_choices(result):
    """[(combo label, result key)] of a fetched dft_fields metadata result; an H_z monitor adds 'hz_intensity'."""
    if not isinstance(result, dict):
        return []
    quantity = result.get('quantity', 'intensity')
    choices = [(quantity, 'intensity')]
    if quantity == DFT_QUANTITY['hz']:
        choices.append((_HZ_DFT_QUANTITY, 'hz_intensity'))
    return choices


def _spectrum_quantities(result):
    """{quantity: (values, unit)} of a spectral result: the series of its analytic.result_curves plot, a flux
    spectrum's power and power_per_cw named _FLUX_QUANTITY / _FLUX_PER_CW_QUANTITY."""
    plots = result_curves(result)
    if not plots:
        return {}
    xy = plots['']
    names = _FLUX_SERIES_QUANTITY if result.get('kind') == 'flux_spectrum' else {}
    return {names.get(series, series): (values, xy['series_units'][series]) for series, values in xy['series'].items()}


def _spectrum_curve(result, quantity):
    """(wavelength [m], values float64, unit) of one quantity of a spectral result; None when it lacks the quantity."""
    if not isinstance(result, dict):
        return None
    entry = _spectrum_quantities(result).get(quantity)
    if entry is None:
        return None
    wavelength = result['wavelength'] if result.get('kind') == 'flux_spectrum' else result['x']
    return np.asarray(wavelength, dtype=np.float64), np.asarray(entry[0], dtype=np.float64), entry[1]


def _spectrum_ratio(curve, reference_curve):
    """values / reference values on identical wavelengths (NaN where the reference vanishes); None on a mismatch."""
    wavelength, values, _ = curve
    reference_wavelength, reference_values, _ = reference_curve
    if wavelength.shape != reference_wavelength.shape or not np.allclose(wavelength, reference_wavelength,
                                                                         rtol=1e-9, atol=0.0):
        return None
    return safe_ratio(values, reference_values)


def _ratio_note(reference_key, reference_curve, quantity, mismatched):
    """Status text under the Spectra ratio plot."""
    if reference_key is None:
        return ('Choose a reference for the ratio plot (there is no automatic empty-reference run: use a monitor of '
                'this model or rerun without the scatterer).')
    reference_label = _key_text(reference_key)
    if reference_curve is None:
        return f"{reference_label} has no {quantity or 'result'} to divide by."
    if mismatched:
        return f"Wavelengths differ from the reference for: {', '.join(mismatched)}"
    return f'{quantity} relative to {reference_label}.'


def _draw_polar(plot, angles, normalised_power):
    """Hand-drawn polar plot: rings at 0.25..1, spokes every 30 deg, the pattern r = normalised power."""
    plot.clear()
    grid_pen = pg.mkPen((175, 175, 175), width=1)
    theta = np.linspace(0.0, 2.0 * np.pi, 181)
    for radius in (0.25, 0.5, 0.75, 1.0):
        plot.plot(radius * np.cos(theta), radius * np.sin(theta), pen=grid_pen)
        ring_label = pg.TextItem(f'{radius:g}', color=(120, 120, 120), anchor=(0.0, 1.0))
        ring_label.setPos(radius * math.cos(math.radians(80.0)), radius * math.sin(math.radians(80.0)))
        plot.addItem(ring_label)
    for degrees in range(0, 360, 30):
        angle = math.radians(degrees)
        plot.plot([0.0, math.cos(angle)], [0.0, math.sin(angle)], pen=grid_pen)
        spoke_label = pg.TextItem(f'{degrees}°', color=(90, 90, 90), anchor=(0.5, 0.5))
        spoke_label.setPos(1.13 * math.cos(angle), 1.13 * math.sin(angle))
        plot.addItem(spoke_label)
    closed_angles = np.append(angles, angles[:1])
    closed_power = np.append(normalised_power, normalised_power[:1])
    plot.plot(closed_power * np.cos(closed_angles), closed_power * np.sin(closed_angles),
              pen=pg.mkPen(SERIES_COLORS[0], width=2))
    plot.setRange(xRange=(-1.25, 1.25), yRange=(-1.25, 1.25), padding=0.0)


def _iteration_axis(times):
    """(1-based sample index, axis label) when every sample shares one time (stationary iterations), else None;
    the rule of visualization._draw_timeseries."""
    times = np.asarray(times, dtype=np.float64)
    if not is_iteration_series(times):
        return None
    return np.arange(1, times.size + 1), f'Iteration (all at t = {_time_text(times[0])})'


class SpectraTabsMixin:
    """ResultsPanel part of the Probes, Spectra, Far field and DFT tabs (uses the panel's _results, _plot_view,
    _draw_feature_curves, _call, _show_message, the list / combo helpers and the Field tab's _show_field)."""

    def _build_probes_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._probe_list = self._feature_list()
        self._probe_list.itemSelectionChanged.connect(self._update_probe_views)
        self._probe_view = self._plot_view(
            self._probe_plots, overlays=self._probe_overlays,
            curve_options=lambda name, xy, series: POINT_OPTIONS if xy['x_label'] != 'Time' else {},
            note=lambda name, xy: ('Live preview (min / max per display bin)'
                                   if xy is not None and xy.get('preview') else ''),
            export_stem=lambda name: 'probes',
            extra_export_actions=lambda menu: self._add_raw_export_actions(menu, self._selected_probe_keys()),
            downsample=True)
        self._remove_mean_check = QtWidgets.QCheckBox('Remove mean before FFT')
        self._remove_mean_check.setChecked(True)
        self._remove_mean_check.toggled.connect(lambda checked: self._fft_view.request_redraw())
        self._fft_view = self._plot_view(
            self._fft_plots, overlays=self._fft_overlays,
            note=lambda name, xy: ('Spectrum of the thinned-out live preview: available after the run'
                                   if self._probes_decimated() else ''),
            export_stem=lambda name: 'probe_spectra', leading_widgets=(self._remove_mean_check,), downsample=True)
        layout.addWidget(self._probe_list)
        layout.addWidget(self._splitter(self._probe_view, self._fft_view), 1)
        return tab

    def _build_spectra_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._spectrum_list = self._feature_list()
        self._spectrum_list.itemSelectionChanged.connect(self._update_spectra_views)
        self._spectrum_show_combo = QtWidgets.QComboBox()
        self._spectrum_show_combo.addItems(_SPECTRUM_SHOW_CHOICES)
        self._spectrum_show_combo.setToolTip(rich_tooltip(
            'Results: each selected result as computed.\n\n'
            'Ratio to reference: each selected result divided by the reference result at every wavelength (for '
            'example a transmission).\n\n'
            'The list next to the plot choice shows all curves or one of them.'))
        self._spectrum_show_combo.currentIndexChanged.connect(lambda index: self._on_spectrum_show_changed())
        self._reference_label = QtWidgets.QLabel('Reference')
        self._reference_combo = QtWidgets.QComboBox()
        self._reference_combo.setToolTip('Result the ratios divide by')
        self._reference_combo.currentIndexChanged.connect(lambda index: self._update_spectra_views())
        self._spectrum_view = self._plot_view(
            self._spectrum_plots, overlays=self._spectrum_overlays,
            curve_options=lambda name, xy, series: {} if self._spectrum_shows_ratios() else POINT_OPTIONS,
            note=lambda name, xy: self._run_note(self._ratio_notes.get(name, '') if self._spectrum_shows_ratios()
                                                 else ''),
            export_stem=lambda name: (f'{name}_ratio' if name else 'spectra_ratio') if self._spectrum_shows_ratios()
            else name or 'spectra',
            extra_export_actions=lambda menu: self._add_raw_export_actions(
                menu, self._selected_keys(self._spectrum_list, self._spectrum_keys)))
        self._spectrum_view.plot_combo.setToolTip(rich_tooltip(
            'Quantity plotted for each selected result that has it.\n\n'
            'For example the power through a flux monitor, or one series of a mode monitor or probe.'))
        layout.addWidget(self._spectrum_list)
        layout.addWidget(self._row(QtWidgets.QLabel('Show'), self._spectrum_show_combo, self._reference_label,
                                   self._reference_combo, None))
        layout.addWidget(self._spectrum_view, 1)
        self._on_spectrum_show_changed()
        return tab

    def _build_far_field_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._far_field_combo = QtWidgets.QComboBox()
        self._far_field_combo.currentIndexChanged.connect(lambda index: self._update_far_field_controls())
        self._far_frequency_combo = QtWidgets.QComboBox()
        self._far_frequency_combo.currentIndexChanged.connect(lambda index: self._draw_far_field())
        self._polar_plot = pg.PlotWidget()
        self._polar_plot.setAspectLocked(True)
        self._polar_plot.hideAxis('left')
        self._polar_plot.hideAxis('bottom')
        self._polar_plot.setTitle('Normalised far-field power (linear)')
        self._polar_plot.addLegend(offset=(10, 10))   # names the analytic patterns (grid lines are unnamed)
        self._polar_stale = False   # True: the polar plot waits for the tab to show (_draw_far_field)
        self._db_view = self._plot_view(
            self._far_field_plots, overlays=self._far_field_overlays, context=lambda name: self._far_field_key(),
            note=lambda name, xy: self._run_note(), export_stem=lambda name: f'{name}_far_field',
            extra_export_actions=lambda menu: self._add_raw_export_actions(
                menu, [key for key in (self._far_field_key(),) if key is not None]))
        layout.addWidget(self._row(self._far_field_combo, self._far_frequency_combo, None))
        layout.addWidget(self._splitter(self._polar_plot, self._db_view), 1)
        return tab

    def _build_dft_tab(self):
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        self._dft_combo = QtWidgets.QComboBox()
        self._dft_combo.currentIndexChanged.connect(lambda index: self._update_dft_controls())
        self._dft_frequency_combo = QtWidgets.QComboBox()
        self._dft_intensity_combo = QtWidgets.QComboBox()
        self._dft_intensity_keys = []   # result keys of the intensity combo entries
        self._dft_show_button = QtWidgets.QPushButton('Show on canvas')
        self._dft_show_button.clicked.connect(lambda checked=False: self._show_dft())
        self._dft_note = wrapped_label('Field intensity over the monitor box at the chosen wavelength, from its '
                                       'discrete Fourier transform (DFT): the electric field intensity, or for a '
                                       'magnetic field out of plane physics also the magnetic one. Export it from the '
                                       'Field tab.')
        self._dft_note.setToolTip(rich_tooltip('Electric field out of plane: |E_z|^2. Magnetic field out of plane: '
                                               '|E_x|^2 + |E_y|^2, or |H_z|^2. Fetched for one wavelength on demand.'))
        form.addRow('Monitor', self._dft_combo)
        form.addRow('Wavelength', self._dft_frequency_combo)   # the monitor's frequencies, listed as wavelengths
        form.addRow('Quantity', self._dft_intensity_combo)
        form.addRow('', self._dft_show_button)
        form.addRow(self._dft_note)
        return tab

    # ---- probes tab ----
    def _timeseries(self, key):
        result = self._results.get(key)
        if isinstance(result, dict) and result.get('kind') == 'timeseries':
            return result
        return self._live_series.get(key)

    def _selected_probe_keys(self):
        return self._selected_keys(self._probe_list, self._probe_keys)

    def _probes_decimated(self):
        """True while a selected probe shows a decimated live preview (its FFT would alias)."""
        return any((self._timeseries(key) or {}).get('decimation_stride', 1) > 1 for key in self._selected_probe_keys())

    def _probe_spectrum(self, key, result):
        """probe_spectrum of a probe series, cached per (key, result object, sample count, remove-mean)."""
        remove_mean = self._remove_mean_check.isChecked()
        sample_count = np.size(result['values'])
        cached = self._fft_cache.get(key)
        if cached is not None and cached[0] is result and cached[1:3] == (sample_count, remove_mean):
            return cached[3]
        spectrum = probe_spectrum(result['t'], result['values'], remove_mean)
        self._fft_cache[key] = (result, sample_count, remove_mean, spectrum)
        return spectrum

    def _update_probe_views(self):
        self._probe_view.request_redraw()
        self._fft_view.request_redraw()

    def _probe_plots(self):
        """Plot of the selected timed probes vs time and one of the stationary-iteration probes vs the 1-based index
        ('Probe iterations' beside timed ones); unit groups by units; preview while a series is a decimated preview."""
        timed, iterated, iteration_labels, decimated_groups = [], [], set(), set()
        for key in self._selected_probe_keys():
            result = self._timeseries(key)
            if result is None or np.size(result['t']) == 0:
                continue
            iteration_axis = _iteration_axis(result['t'])
            if iteration_axis is not None:   # stationary iterations, all at one t: vs index with symbols, no FFT
                iteration_labels.add(iteration_axis[1])
                group, curves = 'iterated', iterated
            else:
                group, curves = 'timed', timed
            xy = result_curves(result)['']   # its one series vs t, or vs the 1-based iteration
            (series, values), = xy['series'].items()
            curves.append((_key_text(key), xy['x'], values, xy['series_units'][series]))
            if result.get('decimation_stride', 1) > 1:
                decimated_groups.add(group)
        plots = []
        if timed:
            plots.append(('Probe values', curve_xy(timed, 'Time', 's', 'Value', preview='timed' in decimated_groups)))
        if iterated:
            x_label = iteration_labels.pop() if len(iteration_labels) == 1 else 'Iteration'
            plots.append(('Probe iterations' if timed else 'Probe values',
                          curve_xy(iterated, x_label, '', 'Value', preview='iterated' in decimated_groups)))
        return plots

    def _probe_overlays(self, plot, drawn):
        for series, color in drawn.drawn:
            key = split_key(series)
            self._draw_feature_curves(plot, key, self._timeseries(key), color, report=self._probe_view.add_error)

    def _fft_plots(self):
        """One plot of the FFT magnitude of every selected timed, non-decimated probe (log y by default)."""
        curves = []
        for key in self._selected_probe_keys():
            result = self._timeseries(key)
            if (result is None or np.size(result['t']) == 0 or _iteration_axis(result['t']) is not None
                    or result.get('decimation_stride', 1) > 1):
                continue
            spectrum = self._probe_spectrum(key, result)
            if spectrum is not None:
                unit = f"{result.get('unit') or ''} s".strip()   # |FFT| dt: [probe unit s], units with spaces
                curves.append((_key_text(key), spectrum[0], spectrum[1], unit))
        return [('Probe spectra', curve_xy(curves, 'Frequency', 'Hz', 'FFT magnitude', log_y=True))] if curves else []

    def _fft_overlays(self, plot, drawn):
        for series, color in drawn.drawn:
            key = split_key(series)
            self._draw_feature_curves(plot, key, self._timeseries(key), color, FFT_SERIES, any_series=False,
                                      frequency=_series_x(drawn.xy, series), report=self._fft_view.add_error)

    # ---- spectra tab ----
    def _spectrum_quantity_names(self, keys):
        """Quantities of the fetched spectral results of keys, in first-seen order."""
        names = []
        for key in keys:
            result = self._results.get(key)
            if isinstance(result, dict):
                names += [name for name in _spectrum_quantities(result) if name not in names]
        return names

    def _update_spectra_views(self):
        self._spectrum_view.request_redraw()

    def _spectrum_shows_ratios(self):
        """True when the Spectra Show choice is 'Ratio to reference'."""
        return self._spectrum_show_combo.currentIndex() == 1

    def _on_spectrum_show_changed(self):
        """Reference choice shown only with ratios, then redraw."""
        ratios = self._spectrum_shows_ratios()
        self._reference_label.setVisible(ratios)
        self._reference_combo.setVisible(ratios)
        self._update_spectra_views()

    def _spectrum_plots(self):
        """One plot per quantity: that quantity of every selected spectral result having it vs wavelength (Show
        'Ratio to reference': _ratio_plots, under the same plot names)."""
        if self._spectrum_shows_ratios():
            return self._ratio_plots()
        keys = self._selected_keys(self._spectrum_list, self._spectrum_keys)
        plots = []
        for quantity in self._spectrum_quantity_names(keys):
            curves = []
            for key in keys:
                curve = _spectrum_curve(self._results.get(key), quantity)
                if curve is not None:
                    curves.append((_key_text(key), *curve))
            plots.append((quantity, curve_xy(curves, 'Wavelength', 'm', quantity)))
        return plots

    def _spectrum_overlays(self, plot, drawn):
        """Analytic curves of each drawn result: its flux / series curves (a flux spectrum's series '' curves on the
        power plot only), with ratios its ratio curves."""
        ratios = self._spectrum_shows_ratios()
        for series, color in drawn.drawn:
            key = split_key(series)
            result = self._results.get(key)
            any_series = True
            if ratios:
                target_series = RATIO_SERIES
            elif result.get('kind') == 'flux_spectrum':
                target_series = _FLUX_QUANTITY_SERIES[drawn.name]
                any_series = target_series == _FLUX_SERIES   # series '' = power (analytic.feature_curve)
            else:
                target_series = drawn.name
            self._draw_feature_curves(plot, key, result, color, target_series, drawn.x_scale, any_series=any_series,
                                      report=self._spectrum_view.add_error)

    def _ratio_plots(self):
        """One plot per quantity: each selected result's quantity / the reference's, on identical wavelengths; the
        notes (no reference, mismatched wavelengths) go to _ratio_notes."""
        keys = self._selected_keys(self._spectrum_list, self._spectrum_keys)
        reference_key = self._current_key(self._reference_combo, self._spectrum_keys, offset=1)
        plots, self._ratio_notes = [], {}
        for quantity in self._spectrum_quantity_names(keys):
            reference_curve = (None if reference_key is None
                               else _spectrum_curve(self._results.get(reference_key), quantity))
            curves, mismatched = [], []
            for key in keys:
                curve = _spectrum_curve(self._results.get(key), quantity)
                if curve is None or reference_curve is None or key == reference_key:
                    continue
                ratio = _spectrum_ratio(curve, reference_curve)
                if ratio is None:
                    mismatched.append(_key_text(key))
                else:
                    curves.append((_key_text(key), curve[0], ratio, '1'))
            self._ratio_notes[quantity] = _ratio_note(reference_key, reference_curve, quantity, mismatched)
            plots.append((quantity, curve_xy(curves, 'Wavelength', 'm', 'Ratio to reference')))
        return plots

    # ---- far-field tab ----
    def _far_field_key(self):
        return self._current_key(self._far_field_combo, self._far_field_keys)

    def _update_far_field_controls(self):
        result = self._current_result(self._far_field_combo, self._far_field_keys)
        self._fill_combo(self._far_frequency_combo, _wavelength_labels(result))
        self._draw_far_field()

    def _draw_far_field(self):
        """Polar plot (hand drawn) of the chosen far field and wavelength, then the dB view; a hidden tab draws the
        polar plot from the dB view's redraw once shown (_far_field_overlays)."""
        self._polar_plot.clear()
        self._db_view.request_redraw()
        self._polar_stale = not self._polar_plot.isVisible()
        if not self._polar_stale:
            self._draw_polar_far_field()

    def _draw_polar_far_field(self):
        self._polar_stale = False
        result = self._current_result(self._far_field_combo, self._far_field_keys)
        frequency_index = self._far_frequency_combo.currentIndex()
        if not isinstance(result, dict) or frequency_index < 0:
            return
        angles = np.asarray(result['angles'], dtype=np.float64)
        normalised, _db = normalised_db(np.atleast_2d(result['power'])[frequency_index], FAR_FIELD_DB_FLOOR)
        _draw_polar(self._polar_plot, angles, normalised)
        wavelength = float(np.atleast_1d(result['wavelength'])[frequency_index])
        self._draw_feature_curves(   # analytic patterns normalised to their own peak, like the simulated one
            self._polar_plot, self._far_field_key(), result, SERIES_COLORS[0], wavelength=wavelength,
            transform=lambda angle, values: (normalised_db(values)[0] * np.cos(angle),
                                             normalised_db(values)[0] * np.sin(angle)),
            report=lambda text: None)   # the dB view reports the same curves

    def _far_field_plots(self):
        """The chosen far field at the chosen wavelength in dB below its peak vs angle (one plot)."""
        key = self._far_field_key()
        result = self._results.get(key)
        frequency_index = self._far_frequency_combo.currentIndex()
        if key is None:
            return []
        plots = list(result_curves(result).values()) if isinstance(result, dict) else []
        if not 0 <= frequency_index < len(plots):
            return [(_key_text(key), None)]
        xy = plots[frequency_index]   # analytic.FAR_FIELD_SERIES in dB below its peak vs degrees
        wavelength = xy['wavelength']
        return [(f'{_key_text(key)}, {_wavelength_text(wavelength)}', _sorted_xy(xy, wavelength=wavelength))]

    def _far_field_overlays(self, plot, drawn):
        if self._polar_stale:   # changed while the tab was hidden
            self._draw_polar_far_field()
        key = self._far_field_key()
        self._draw_feature_curves(
            plot, key, self._results.get(key), SERIES_COLORS[0], wavelength=drawn.xy['wavelength'],
            transform=lambda angle, values: (np.degrees(angle), normalised_db(values, FAR_FIELD_DB_FLOOR)[1]),
            report=self._db_view.add_error)

    # ---- DFT tab ----
    def _update_dft_controls(self):
        result = self._current_result(self._dft_combo, self._dft_keys)
        labels = _wavelength_labels(result)
        self._fill_combo(self._dft_frequency_combo, labels)
        intensity_choices = _dft_intensity_choices(result)
        self._dft_intensity_keys = [intensity_key for _, intensity_key in intensity_choices]
        self._fill_combo(self._dft_intensity_combo, [label for label, _ in intensity_choices])
        self._dft_show_button.setEnabled(bool(labels))

    def _show_dft(self):
        key = self._current_key(self._dft_combo, self._dft_keys)
        frequency_index = self._dft_frequency_combo.currentIndex()
        intensity_index = self._dft_intensity_combo.currentIndex()
        if key is None or frequency_index < 0 or not 0 <= intensity_index < len(self._dft_intensity_keys):
            self._show_message('No DFT result yet: compute first.')
            return
        self._pause_follow_live()
        physics, feature = key
        intensity_key = self._dft_intensity_keys[intensity_index]
        self._call(lambda session, physics=physics, feature=feature, index=frequency_index, key=intensity_key:
                   _dft_field_data(session, physics, feature, index, key),
                   lambda field_data, dft_key=_key_text(key): self._show_dft_field(dft_key, field_data))

    def _show_dft_field(self, dft_key, field_data):
        """Show a fetched DFT map and remember its monitor (View in browser opens that monitor's page)."""
        self.shown_dft_key = dft_key
        self._show_field(field_data)
