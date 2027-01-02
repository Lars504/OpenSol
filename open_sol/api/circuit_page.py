"""The page and the figures of a photonic circuit that ran: `write_circuit_page` chooses what viz.run_page shows of a
SpectrumResult, LinkResult or VariationResult (the page of a model run, run_page), `save_circuit_figures` writes the
same eyes and curves as PNG."""
import math
import re
from pathlib import Path

import numpy as np

from .. import __version__
from ..app_state.markdown_html import markdown_html
from ..core.constants import C0
from ..model.parameter_study import GRID, grid_plots, histogram_xy, run_label, scatter_xy
from ..model.result_views import curve_xy
from ..photonic_circuit import CircuitError
from ..photonic_circuit.document import LINK, as_circuit
from ..photonic_circuit.validation import issue_dict
from ..viz.curve_viewer import CurvePlot, write_curve_viewer
from ..viz.eye_figure import eye_svg, save_eye_figure
from ..viz.page_common import PageParts
from ..viz.result_plots import save_result_figure
from ..viz.run_page import ByUnit, Column, Number, Picture, RunPage, write_run_page
from .run_page import add_study_values

FIRST_SYMBOLS = 40             # of the signals over time
_MOST_CURVES = 40              # of one plot
_LEAST_POWER = 1e-15           # -150 dB: less is rounding, not light
_BATHTUB = ('Calculated, not counted: from the received current of every symbol of one pattern without noise and the '
            'standard deviation of its noise there, taken as Gaussian, with the best thresholds at every sampling time. A '
            'wide low part leaves room for timing errors. Gaps: no open eye at that time.')


def write_circuit_page(circuit, result, path, title=None) -> str:
    """Write the self-contained page of a circuit (CircuitSpec, dict or file path) and the result of run_circuit or
    run_circuit_variation, or the CircuitError that says why there is none; returns the path."""
    path = Path(path)
    if not isinstance(circuit, (str, Path)):
        circuit, file = as_circuit(circuit), ''
    else:
        circuit, file = as_circuit(circuit), Path(circuit).name
    first, _, rest = circuit.description.strip().replace('\r\n', '\n').partition('\n\n')
    page = RunPage(title=title or circuit.title or Path(file or 'Photonic circuit').stem,
                   description=(markdown_html(first), markdown_html(rest)))
    page.facts = [text for text in (*_facts(circuit, result), file, f'open_sol {__version__}') if text]
    for issue in map(issue_dict, result.issues):
        text = f"{issue['place']}: {issue['message']}" if issue['place'] else issue['message']
        {'error': page.errors, 'warning': page.warnings}.get(issue['level'], page.footer).append(text)
    parts = PageParts()
    if not isinstance(result, CircuitError):
        for name, (eye, small) in _eyes(result).items():
            page.pictures.append(Picture(name, small, eye_svg(**eye)))
        page.pictures_name = 'Eye diagram' if len(page.pictures) == 1 else 'Eye diagrams'
        page.picture_notes = ['All symbols of the pattern with its noisy repeats drawn over each other. Dashed: decision '
                              'thresholds and sampling time.']
        plots = circuit_plots(result)
        if plots:
            write_curve_viewer(parts, plots, title=page.title)
            page.curves = len(parts.parts) - 1
        if result.analysis == 'variation':
            report, temperatures = _with_temperatures(result.report)
            add_study_values(page, report, report['units'], temperatures, 'circuit_variation.json')
            page.values_name = 'Runs'
        else:
            page.values_name = 'Numbers'
            page.columns = [Column('Part', text=True), Column('Value', text=True), Column(''), Column('Unit', text=True)]
            page.rows = [[part, name, value if isinstance(value, str) else Number(value, temperature=unit == 'K'),
                          ByUnit('K', '°C') if unit == 'K' else unit]
                         for part, name, value, unit in result_numbers(result)]
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_run_page(path, page, parts)


def save_circuit_figures(result, folder) -> list:
    """Write eye_<receiver>.png and a PNG of every plot of the page into folder; returns the paths."""
    folder = Path(folder)
    paths = [save_eye_figure(folder / f'eye_{_stem(name)}.png', **eye, title=name)
             for name, (eye, _) in _eyes(result).items()]
    return paths + [save_result_figure(plot.result, folder / f'{_stem(plot.label)}.png', plot.label)
                    for plot in circuit_plots(result)]


def _stem(text) -> str:
    return re.sub(r'\W+', '_', text).strip('_')


def _facts(circuit, result) -> list:
    if isinstance(result, CircuitError):
        return [circuit.analysis.type, 'failed']
    if result.analysis == 'variation':
        report = result.report
        return [report['analysis'], f"{report['method'].replace('_', ' ')}: {report['message']}"]
    if result.analysis == LINK:
        symbols = result.time.size // result.samples_per_symbol
        return ['data link', f'{result.symbol_rate / 1e9:.6g} GBd', f'{symbols} symbols']
    return ['spectrum', f'{result.sparameters.frequency.size} wavelengths']


# ---- numbers ----
def result_numbers(result) -> list:
    """[(part, what, value, None or a word, unit)] of a SpectrumResult or LinkResult."""
    rows = []
    for name, report in (result.receivers if result.analysis == LINK else {}).items():
        if report.estimate is not None:
            rows += [(name, 'log10 of the bit error rate (calculated)', report.estimate.log10_ber, ''),
                     (name, 'Quality factor, smallest eye', float(np.min(report.estimate.levels.q_factors)), '')]
            if report.estimate.levels.inverted:
                rows.append((name, 'Sign of the eye', 'inverted: a higher symbol gives less light', ''))
        if report.count is not None:
            rows += [(name, f'Counted errors in {report.count.bits} bits', float(report.count.errors), ''),
                     (name, 'Counted bit error rate, 95 % confidence, at most', report.count.upper, '')]
        rows.append((name, 'Mean received power', _dbm(float(np.mean(report.power))), 'dBm'))
        if report.optical is not None:
            ratio = report.optical.extinction_ratio
            rows += [(name, 'Extinction, highest over lowest level of the light',
                      10.0 * math.log10(ratio) if ratio > 0.0 else None, 'dB'),
                     (name, 'Modulation amplitude of the light', _dbm(report.optical.modulation_amplitude), 'dBm')]
    if result.analysis == LINK:
        for name, report in result.lasers.items():
            rows += [(name, 'Power sent out', _dbm(report.emitted_power), 'dBm'), _feedback(name, report.feedback)]
        for name, port in result.external.items():
            rows.append((name, 'Mean power that leaves', _dbm(_mean_power(result.leaving[port])), 'dBm'))
    else:
        for name, estimate in result.lasers.items():
            rows += [_feedback(name, estimate.level), (name, 'Always stable below', estimate.safe_level, 'dB')]
        for label, wavelength, decibel in _transmissions(result):
            for what, place in (('Highest', np.nanargmax(decibel)), ('Lowest', np.nanargmin(decibel))):
                rows += [(label, f'{what} transmission', float(decibel[place]), 'dB'),
                         (label, f'{what} at', float(wavelength[place] * 1e9), 'nm')]
    return rows + _temperature_rows(result.temperature)


def _temperature_rows(report) -> list:
    rows = []
    for name, part in (report.parts if report is not None else {}).items():
        rows.append((name, 'Temperature', part.temperature, 'K'))
        if part.absorbed:
            rows.append((name, 'Heat of absorbed light', part.absorbed, 'W'))
    heating = None if report is None else report.self_heating
    states = [] if heating is None or len(heating.states) < 2 else heating.states
    for number, state in enumerate(states, 1):
        kind = 'used, ' * state.used + ('stable' if state.stable else 'unstable')
        rows += [(ring, f'Possible temperature {number} in this light ({kind})', temperature, 'K')
                 for ring, temperature in state.temperature.items()]
    return rows


def _with_temperatures(report) -> tuple:
    """(report of a variation with the temperatures of the rings that light warms and the number of their steady states as
    further results, [names of the temperatures])."""
    heating = report.get('self_heating')
    if heating is None:
        return report, []
    temperatures = {f'temperature of {ring}': column for ring, column in heating['temperature'].items()}
    added = {**temperatures, 'steady thermal states': heating['states']}
    return {**report, 'units': {**report['units'], **dict.fromkeys(temperatures, 'K')},
            'statistics': {**report['statistics'], **dict.fromkeys(added)},
            'table': {**report['table'], 'derived': {**report['table']['derived'], **added}}}, list(temperatures)


def _dbm(power):
    return round(10.0 * math.log10(power / 1e-3), 9) if power > 0.0 else None


def _feedback(name, level) -> tuple:
    return (name, 'Light that comes back, over the light sent out',
            *((level, 'dB') if math.isfinite(level) else ('no light', '')))


def _mean_power(wave) -> float:
    return float(np.vdot(wave, wave).real / wave.size)


# ---- pictures and curves ----
def _eyes(result) -> dict:
    """{receiver: (arguments of viz.eye_figure, a small text)} of a data link."""
    eyes = {}
    for name, report in (result.receivers if result.analysis == LINK else {}).items():
        if report.eye is not None:
            estimate = report.estimate
            eyes[name] = ({'times': report.eye.times, 'edges': report.eye.edges, 'histogram': report.eye.histogram,
                           'thresholds': () if estimate is None else estimate.levels.thresholds},
                          '' if estimate is None else f'bit error rate 10^{estimate.log10_ber:.2f}')
    return eyes


def circuit_plots(result) -> list:
    """CurvePlots of a result: of a link the bathtub curves, the first symbols and the optical spectra, of a spectrum
    the transmissions, of a variation the measures over the parameters or their distributions and the spectra of the
    runs."""
    if result.analysis == 'variation':
        return _variation_plots(result)
    return _link_plots(result) if result.analysis == LINK else _spectrum_plots(result)


def _link_plots(result) -> list:
    plots = []
    bathtubs = [(name, np.arange(rate.size) / rate.size, np.where(rate <= 0.0, rate, math.nan), '')
                for name, rate in ((name, np.asarray(report.estimate.phase_log10_ber, dtype=np.float64))
                                   for name, report in result.receivers.items() if report.estimate is not None)]
    if bathtubs:
        plots.append(CurvePlot('Error rate over the sampling time', curve_xy(
            bathtubs, 'Sampling time in the symbol (symbols)', '', 'log10 of the bit error rate'), notes=[_BATHTUB]))
    samples = min(FIRST_SYMBOLS * result.samples_per_symbol, result.time.size)
    time, signals, notes = result.time[:samples], [], []
    signals += [(f'{name}, drive', time, voltages[:samples], 'V') for name, (_, voltages) in result.drives.items()]
    for name, report in result.receivers.items():
        delay = 0 if report.estimate is None else report.estimate.levels.delay
        if delay:
            notes.append(f'{name} is drawn {delay * result.time_step * 1e12:.4g} ps earlier, its delay behind the pattern '
                         'up to whole repeats of it.')
        signals += [(f'{name}, light', time, np.roll(report.power, -delay)[:samples], 'W'),
                    (f'{name}, current', time, np.roll(report.signal, -delay)[:samples], 'A')]
    signals += [(f'{name}, light that leaves', time, np.abs(result.leaving[port][:samples]) ** 2, 'W')
                for name, port in result.external.items()]
    if signals:
        label = f'Signals of the first {samples // result.samples_per_symbol} symbols'
        xy = curve_xy(signals[:_MOST_CURVES], 'Time', 's', 'Signal')
        xy['y_labels'] = {'V': 'Drive voltage', 'W': 'Light', 'A': 'Current'}
        notes.append('The received current is drawn without its noise.')
        plots.append(CurvePlot(label, xy, notes=notes))
    waves = {**{f'{name}, sent': result.leaving[f'{name}.out'] for name in result.lasers},
             **{f'{name}, arriving': result.arriving[f'{name}.in'] for name in result.receivers},
             **{f'{name}, leaving': result.leaving[port] for name, port in result.external.items()}}
    lines = []
    for name, wave in list(waves.items())[:_MOST_CURVES]:
        power = np.abs(np.fft.fftshift(np.fft.fft(wave)) / wave.size) ** 2
        offset = np.fft.fftshift(np.fft.fftfreq(wave.size, result.time_step))
        lines.append((name, offset, _decibel(power / 1e-3), 'dBm'))
    if lines:
        spacing = result.symbol_rate * result.samples_per_symbol / result.time.size
        plots.append(CurvePlot('Optical spectrum', curve_xy(
            lines, f'Distance from {result.reference_frequency / 1e12:.6g} THz', 'Hz', 'Power of a line'), notes=[
                f'The pattern repeats, so the light consists of lines {spacing / 1e9:.4g} GHz apart: every point is the '
                'power of one.']))
    return plots


def _decibel(power) -> np.ndarray:
    """10 log10 of powers, nan below _LEAST_POWER."""
    result = np.full(np.shape(power), math.nan)
    np.log10(power, out=result, where=np.asarray(power) >= _LEAST_POWER)
    return 10.0 * result


def _transmissions(result) -> list:
    """[('source to output', wavelength, dB)] of every pair of ports with light between them."""
    sp = result.sparameters
    wavelength, found = C0 / sp.frequency, []
    for source in sp.ports:
        for output in sp.ports:
            decibel = _decibel(result.transmission(output, source))
            if np.isfinite(decibel).any():
                found.append((f'{source} to {output}' if source != output else f'{source}, reflected', wavelength, decibel))
    return found


def _spectrum_plots(result) -> list:
    curves = _transmissions(result)
    notes = [f'The first {_MOST_CURVES} of {len(curves)} pairs of ports; the result file has all of them.'] \
        if len(curves) > _MOST_CURVES else []
    return [CurvePlot('Transmission between the ports', curve_xy(
        [(*curve, 'dB') for curve in curves[:_MOST_CURVES]], 'Wavelength', 'm', 'Transmitted power'), notes=notes)] \
        if curves else []


def _variation_plots(result) -> list:
    report, _ = _with_temperatures(result.report)
    units = {**dict.fromkeys(report['statistics'], ''), **report['units']}
    names, steps = list(report['statistics']), {name: len(set(values)) for name, values in
                                                report['table']['parameters'].items()}
    plots = [CurvePlot(f'{name} vs {parameter}', xy) for name, parameter, xy in
             sorted(grid_plots(report, units), key=lambda plot: -steps[plot[1]])]      # the finest axis first
    if len(report['names']) == 1 and report['method'] != GRID:
        plots += [CurvePlot(f"{name} vs {report['names'][0]}", xy) for name, xy in (
            (name, scatter_xy(report, name, report['names'][0], units[name])) for name in names) if xy is not None]
    sampled = result.plan.study.sampled
    if sampled:
        plots += [CurvePlot(f'Spread of {name}', xy) for name, xy in (
            (name, histogram_xy(report, name, units[name])) for name in names) if xy is not None]
    for (output, source), power in result.spectra.items():
        if sampled:
            words = {'5': '5 % of the runs below', '50': 'median', '95': '95 % of the runs below'}
            curves = [(words.get(name, name), values) for name, values in result.envelope(output, source).items()
                      if name != 'wavelength']
        else:
            good = np.flatnonzero(np.isfinite(power[:, 0]))
            curves = [(run_label(report, run), power[run]) for run in good[:_MOST_CURVES]]
        plots.append(CurvePlot(f'Spectrum from {source} to {output}', curve_xy(
            [(name, result.wavelength, _decibel(values), 'dB') for name, values in curves], 'Wavelength', 'm',
            'Transmitted power'), notes=[] if sampled or good.size <= _MOST_CURVES else [
                f'The first {_MOST_CURVES} of {good.size} runs.']))
    return plots
