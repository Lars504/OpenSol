"""Matplotlib figures of S-parameter sweeps (pyplot-free Figures): |S_ij| in dB versus frequency and a Smith chart of
reflection coefficients (api Results.network, core.touchstone data)."""
import numpy as np

from .visualization import _new_figure

_SMITH_RESISTANCES = (0.0, 0.2, 0.5, 1.0, 2.0, 5.0)
_SMITH_REACTANCES = (0.2, 0.5, 1.0, 2.0, 5.0)
_GRID_COLOR = '#b0b0b0'
_DB_FLOOR = -300.0          # 20 log10 |S| of an exact zero


def _frequency_scale(frequency) -> tuple:
    """(divisor, unit text) of an SI-prefixed frequency axis."""
    peak = float(np.max(np.abs(frequency))) if len(frequency) else 1.0
    for divisor, unit in ((1e12, 'THz'), (1e9, 'GHz'), (1e6, 'MHz'), (1e3, 'kHz')):
        if peak >= divisor:
            return divisor, unit
    return 1.0, 'Hz'


def s_parameter_figure(frequency, s, labels=None, entries=None, figsize=(6.4, 4.0)):
    """Figure of 20 log10 |S_ij| [dB] versus frequency (f,) [Hz] of s (f, n, n); entries = [(i, j)] 0-based (default:
    every S_i1 and the diagonal), labels (n,) name the ports in the legend."""
    frequency = np.asarray(frequency, dtype=np.float64)
    s = np.asarray(s, dtype=np.complex128)
    if s.ndim != 3 or s.shape[0] != frequency.size or s.shape[1] != s.shape[2]:
        raise ValueError(f's_parameter_figure: s {s.shape} does not match {frequency.size} frequencies')
    count = s.shape[1]
    labels = [str(index + 1) for index in range(count)] if labels is None else [str(label) for label in labels]
    if entries is None:
        entries = sorted({(i, 0) for i in range(count)} | {(i, i) for i in range(count)})
    divisor, unit = _frequency_scale(frequency)
    figure = _new_figure(figsize)
    axes = figure.add_subplot(1, 1, 1)
    lines = []
    for i, j in entries:
        magnitude = np.abs(s[:, i, j])
        decibels = np.where(magnitude > 0.0, 20.0 * np.log10(np.maximum(magnitude, 1e-300)), _DB_FLOOR)
        line, = axes.plot(frequency / divisor, decibels, marker='o', markersize=3)
        lines.append((line, f'S{i + 1}{j + 1} ({labels[i]} <- {labels[j]})'))
    axes.set_xlabel(f'Frequency [{unit}]')
    axes.set_ylabel('|S| [dB]')
    axes.grid(True, alpha=0.3)
    axes.legend([line for line, _ in lines], [label for _, label in lines], fontsize=8)
    figure.tight_layout()
    return figure


def smith_chart_figure(reflections, labels=None, figsize=(5.0, 5.0)):
    """Smith chart Figure of reflection coefficients: reflections = one (f,) complex array or a list of them (S_ii of
    each port at its reference), labels per curve; constant-resistance circles r = 0, 0.2, 0.5, 1, 2, 5 and reactance
    arcs x = +-0.2 .. 5 of the normalised impedance z = (1 + Gamma) / (1 - Gamma)."""
    curves = [np.asarray(reflections, dtype=np.complex128)] if np.ndim(reflections) == 1 else [
        np.asarray(curve, dtype=np.complex128) for curve in reflections]
    labels = [f'curve {index + 1}' for index in range(len(curves))] if labels is None else list(labels)
    figure = _new_figure(figsize)
    axes = figure.add_subplot(1, 1, 1)
    angle = np.linspace(0.0, 2.0 * np.pi, 361)
    for resistance in _SMITH_RESISTANCES:   # centre r / (1 + r), radius 1 / (1 + r)
        centre, radius = resistance / (1.0 + resistance), 1.0 / (1.0 + resistance)
        axes.plot(centre + radius * np.cos(angle), radius * np.sin(angle), color=_GRID_COLOR, linewidth=0.6)
    for reactance in _SMITH_REACTANCES:     # z = r + j x over r >= 0, mapped to Gamma inside the unit circle
        for sign in (1.0, -1.0):
            z = np.linspace(0.0, 50.0, 2001) + 1j * sign * reactance
            gamma = (z - 1.0) / (z + 1.0)
            axes.plot(gamma.real, gamma.imag, color=_GRID_COLOR, linewidth=0.6)
    axes.plot([-1.0, 1.0], [0.0, 0.0], color=_GRID_COLOR, linewidth=0.6)
    lines = []
    for curve, label in zip(curves, labels):
        line, = axes.plot(curve.real, curve.imag, marker='o', markersize=3)
        lines.append((line, str(label)))
    axes.set_xlim(-1.05, 1.05)
    axes.set_ylim(-1.05, 1.05)
    axes.set_aspect('equal')
    axes.set_xlabel('Re Gamma')
    axes.set_ylabel('Im Gamma')
    axes.legend([line for line, _ in lines], [label for _, label in lines], fontsize=8, loc='lower left')
    figure.tight_layout()
    return figure
