"""Eye diagram of a received signal: all symbols of a pattern folded over each other, as a PNG or as SVG of a page."""
import io
import re

import numpy as np

from .result_plots import _axis_scale, _save_png
from .visualization import _new_figure

_COLOR = '#2f6fdf'                       # readable on a light and on a dark page
_INK = '#010203'                         # stands for currentColor in the SVG: no other part of the drawing has it
_SIZE = (6.0, 3.6)


def _eye_figure(times, edges, histogram, thresholds, unit, ink):
    """histogram (t, bins) over times (t,) [symbols from the sampling point] between edges (bins + 1,) in `unit`, its
    darkness the square root of the count; thresholds and sampling point dashed."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator
    times, edges, histogram = (np.asarray(values, dtype=np.float64) for values in (times, edges, histogram))
    scale, shown_unit = _axis_scale(edges, unit)
    half = 0.5 * (times[1] - times[0])
    density = np.ma.masked_equal(np.sqrt(histogram.T / max(histogram.max(), 1.0)), 0.0)
    fig = _new_figure(_SIZE)
    ax = fig.add_subplot()
    ax.patch.set_alpha(0.0)
    ax.imshow(density, origin='lower', aspect='auto', interpolation='nearest', vmin=0.0, vmax=1.0,
              cmap=LinearSegmentedColormap.from_list('eye', [(*_rgb(_COLOR), 0.15), (*_rgb(_COLOR), 1.0)]),
              extent=(times[0] - half, times[-1] + half, edges[0] / scale, edges[-1] / scale))
    for threshold in thresholds:
        ax.axhline(threshold / scale, color=ink, linestyle='--', linewidth=0.9)
    ax.axvline(0.0, color=ink, linestyle='--', linewidth=0.9)
    ax.set_xlabel('Time from the sampling point (symbols)', color=ink)
    ax.set_ylabel(f'Received current ({shown_unit})', color=ink)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.tick_params(colors=ink)
    for spine in ax.spines.values():
        spine.set_edgecolor(ink)
    return fig


def _rgb(color):
    return tuple(int(color[start:start + 2], 16) / 255.0 for start in (1, 3, 5))


def save_eye_figure(path, times, edges, histogram, thresholds=(), unit='A', title='') -> str:
    """Write the PNG of an eye diagram (_eye_figure); returns the path."""
    fig = _eye_figure(times, edges, histogram, thresholds, unit, 'black')
    fig.axes[0].set_title(title)
    return _save_png(fig, path)


def eye_svg(times, edges, histogram, thresholds=(), unit='A') -> str:
    """The <svg> element of an eye diagram for a page: lines and texts in the colour of the text around it."""
    import matplotlib
    fig = _eye_figure(times, edges, histogram, thresholds, unit, _INK)
    fig.tight_layout()
    buffer = io.StringIO()
    with matplotlib.rc_context({'svg.fonttype': 'none'}):
        fig.savefig(buffer, format='svg', transparent=True, metadata={'Date': None})
    text = buffer.getvalue()
    text = text[text.index('<svg'):].replace(_INK, 'currentColor')
    return re.sub(r'<metadata>.*?</metadata>', '', text, flags=re.DOTALL)
