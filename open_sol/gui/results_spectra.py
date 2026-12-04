"""Results panel Probes, Spectra, Far field and DFT tabs (a ResultsPanel mixin): their plots, overlays, controls
and texts (GUI thread; DFT maps fetched through bridge.call). The data rules are app_state.results_tabs (shared with the
browser GUI)."""
import math

import numpy as np
from PySide6 import QtWidgets
import pyqtgraph as pg

from ..app_state.results_tabs import (DFT_NOTE, DFT_TIP, FFT_DECIMATED_NOTE, POLAR_TITLE, PROBE_PREVIEW_NOTE,
                                      SPECTRUM_PLOT_TIP, SPECTRUM_SHOW_CHOICES as _SPECTRUM_SHOW_CHOICES,
                                      SPECTRUM_SHOW_TIP, db_curve_transform, dft_field_data as _dft_field_data,
                                      dft_intensity_choices as _dft_intensity_choices, far_field_plots,
                                      far_field_polar, fft_eligible, fft_plots, polar_curve_transform, probe_fft_curve,
                                      probe_plots, probes_decimated, ratio_plots, spectrum_overlay_series,
                                      spectrum_plots, wavelength_labels as _wavelength_labels)
from ..app_state.results_tabs import iteration_axis as _iteration_axis  # noqa: F401 (re-exported)
from ..model.analytic import FFT_SERIES, split_key
from ..viz.common import probe_spectrum
from .forms import rich_tooltip, wrapped_label
from .plot_view import POINT_OPTIONS, SERIES_COLORS
from .results_common import _key_text, _series_x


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
            note=lambda name, xy: PROBE_PREVIEW_NOTE if xy is not None and xy.get('preview') else '',
            export_stem=lambda name: 'probes',
            extra_export_actions=lambda menu: self._add_raw_export_actions(menu, self._selected_probe_keys()),
            downsample=True)
        self._remove_mean_check = QtWidgets.QCheckBox('Remove mean before FFT')
        self._remove_mean_check.setChecked(True)
        self._remove_mean_check.toggled.connect(lambda checked: self._fft_view.request_redraw())
        self._fft_view = self._plot_view(
            self._fft_plots, overlays=self._fft_overlays,
            note=lambda name, xy: FFT_DECIMATED_NOTE if self._probes_decimated() else '',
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
        self._spectrum_show_combo.setToolTip(rich_tooltip(SPECTRUM_SHOW_TIP))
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
        self._spectrum_view.plot_combo.setToolTip(rich_tooltip(SPECTRUM_PLOT_TIP))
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
        self._polar_plot.setTitle(POLAR_TITLE)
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
        self._dft_note = wrapped_label(DFT_NOTE)
        self._dft_note.setToolTip(rich_tooltip(DFT_TIP))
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
        return probes_decimated({key: self._timeseries(key) for key in self._selected_probe_keys()})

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
        """results_tabs.probe_plots of the selected probes (fetched results, else the live previews)."""
        return probe_plots({key: self._timeseries(key) for key in self._selected_probe_keys()})

    def _probe_overlays(self, plot, drawn):
        for series, color in drawn.drawn:
            key = split_key(series)
            self._draw_feature_curves(plot, key, self._timeseries(key), color, report=self._probe_view.add_error)

    def _fft_plots(self):
        """One plot of the FFT magnitude of every selected timed, non-decimated probe (log y by default)."""
        curves = []
        for key in self._selected_probe_keys():
            result = self._timeseries(key)
            if not fft_eligible(result):
                continue
            curve = probe_fft_curve(key, result, self._remove_mean_check.isChecked(),
                                    self._probe_spectrum(key, result))
            if curve is not None:
                curves.append(curve)
        return fft_plots(curves)

    def _fft_overlays(self, plot, drawn):
        for series, color in drawn.drawn:
            key = split_key(series)
            self._draw_feature_curves(plot, key, self._timeseries(key), color, FFT_SERIES, any_series=False,
                                      frequency=_series_x(drawn.xy, series), report=self._fft_view.add_error)

    # ---- spectra tab ----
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
        return spectrum_plots({key: self._results.get(key) for key in keys})

    def _spectrum_overlays(self, plot, drawn):
        """Analytic curves of each drawn result: its flux / series curves (a flux spectrum's series '' curves on the
        power plot only), with ratios its ratio curves."""
        ratios = self._spectrum_shows_ratios()
        for series, color in drawn.drawn:
            key = split_key(series)
            result = self._results.get(key)
            target_series, any_series = spectrum_overlay_series(result, drawn.name, ratios)
            self._draw_feature_curves(plot, key, result, color, target_series, drawn.x_scale, any_series=any_series,
                                      report=self._spectrum_view.add_error)

    def _ratio_plots(self):
        """results_tabs.ratio_plots of the selected results over the reference; the notes (no reference, mismatched
        wavelengths) go to _ratio_notes."""
        keys = self._selected_keys(self._spectrum_list, self._spectrum_keys)
        reference_key = self._current_key(self._reference_combo, self._spectrum_keys, offset=1)
        plots, self._ratio_notes = ratio_plots({key: self._results.get(key) for key in keys}, reference_key,
                                               self._results.get(reference_key))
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
        _draw_polar(self._polar_plot, *far_field_polar(result, frequency_index))
        wavelength = float(np.atleast_1d(result['wavelength'])[frequency_index])
        self._draw_feature_curves(   # analytic patterns normalised to their own peak, like the simulated one
            self._polar_plot, self._far_field_key(), result, SERIES_COLORS[0], wavelength=wavelength,
            transform=polar_curve_transform, report=lambda text: None)   # the dB view reports the same curves

    def _far_field_plots(self):
        """The chosen far field at the chosen wavelength in dB below its peak vs angle (one plot)."""
        key = self._far_field_key()
        if key is None:
            return []
        return far_field_plots(key, self._results.get(key), self._far_frequency_combo.currentIndex())

    def _far_field_overlays(self, plot, drawn):
        if self._polar_stale:   # changed while the tab was hidden
            self._draw_polar_far_field()
        key = self._far_field_key()
        self._draw_feature_curves(
            plot, key, self._results.get(key), SERIES_COLORS[0], wavelength=drawn.xy['wavelength'],
            transform=db_curve_transform,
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
