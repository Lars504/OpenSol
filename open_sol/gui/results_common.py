"""Worker-side snapshot reads, texts, the reference pen and the curve error types shared by ResultsPanel and its tab
mixins (results_field, results_spectra, results_sweep, results_profile, results_convergence); the snapshot reads and
sorted xy are model.session / model.result_views functions, the texts app_state.results_tabs ones, under their old
names."""
from PySide6 import QtCore
import pyqtgraph as pg

from ..app_state.results_plots import CURVE_ERRORS as _CURVE_ERRORS  # noqa: F401 (re-exported)
from ..app_state.results_plots import REFERENCE_COLOR
from ..app_state.results_tabs import FLUX_SERIES as _FLUX_SERIES  # noqa: F401 (re-exported)
from ..app_state.results_tabs import key_text as _key_text  # noqa: F401 (re-exported)
from ..app_state.results_tabs import time_text as _time_text  # noqa: F401 (re-exported)
from ..model.result_views import series_x as _series_x  # noqa: F401 (re-exported)
from ..model.result_views import sorted_xy as _sorted_xy  # noqa: F401 (re-exported)
from ..model.session import nearest_snapshot_cut as _snapshot_field  # noqa: F401 (re-exported)
from ..model.session import read_snapshot_field as _session_snapshot_field  # noqa: F401 (re-exported)

_PROFILE_HINT = 'Draw a line over the field view to plot a profile, or choose the line of an analytic curve.'
# derived references (Sweep, Derived curves): grey dotted, off the SERIES_COLORS palette
_REFERENCE_PEN = pg.mkPen(REFERENCE_COLOR, width=2.5, style=QtCore.Qt.PenStyle.DotLine)


def _error_text(error):
    """Message of a bridge.call failure (text or an object with .message)."""
    return str(getattr(error, 'message', error))
