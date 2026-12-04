"""Worker-side snapshot reads, texts, the reference pen and the curve error types shared by ResultsPanel and its tab
mixins (results_field, results_spectra, results_sweep, results_profile, results_convergence); the snapshot reads and
sorted xy are model.session / model.result_views functions under their old names."""
from PySide6 import QtCore
import pyqtgraph as pg

from ..model.result_views import series_x as _series_x  # noqa: F401 (re-exported)
from ..model.result_views import sorted_xy as _sorted_xy  # noqa: F401 (re-exported)
from ..model.session import nearest_snapshot_cut as _snapshot_field  # noqa: F401 (re-exported)
from ..model.session import read_snapshot_field as _session_snapshot_field  # noqa: F401 (re-exported)
from ..viz.common import time_unit
from .helpers import USER_ERRORS

_PROFILE_HINT = 'Draw a line over the field view to plot a profile, or choose the line of an analytic curve.'
_FLUX_SERIES = 'power'   # AnalyticCurveSpec.series of a flux spectrum's power (_FLUX_QUANTITY)
_CURVE_ERRORS = USER_ERRORS + (TypeError,)   # a failing analytic curve: reported in the view's error line, not drawn
# derived references (Sweep, Derived curves): grey dotted, off the SERIES_COLORS palette
_REFERENCE_PEN = pg.mkPen('#9a9a9a', width=2.5, style=QtCore.Qt.PenStyle.DotLine)


def _key_text(key):
    return f'{key[0]}.{key[1]}'


def _time_text(seconds):
    time_scale, time_unit_text = time_unit(abs(float(seconds)) or 1e-15)
    return f'{float(seconds) / time_scale:.4g} {time_unit_text}'


def _error_text(error):
    """Message of a bridge.call failure (text or an object with .message)."""
    return str(getattr(error, 'message', error))
