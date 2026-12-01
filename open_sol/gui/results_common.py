"""Worker-side snapshot reads, texts, the reference pen and the curve error types shared by ResultsPanel and its tab
mixins (results_field, results_spectra, results_sweep, results_profile, results_convergence)."""
from PySide6 import QtCore
import pyqtgraph as pg

from ..model.analytic import split_key
from ..model.session import stored_snapshot_field
from ..viz.common import time_unit
from .helpers import USER_ERRORS
from .plot_view import curve_xy

_PROFILE_HINT = 'Draw a line over the field view to plot a profile, or choose the line of an analytic curve.'
_FLUX_SERIES = 'power'   # AnalyticCurveSpec.series of a flux spectrum's power (_FLUX_QUANTITY)
_CURVE_ERRORS = USER_ERRORS + (TypeError,)   # a failing analytic curve: reported in the view's error line, not drawn
# derived references (Sweep, Derived curves): grey dotted, off the SERIES_COLORS palette
_REFERENCE_PEN = pg.mkPen('#9a9a9a', width=2.5, style=QtCore.Qt.PenStyle.DotLine)


def _snapshot_field(snapshot, field_key, plane=None):
    """FieldData of a snapshot: the default cut (plane None), else (3D) the cut it holds on plane's axis nearest plane's
    position (the mid-height z cut or a stored cut, so each sweep value's own positions); KeyError when none."""
    if plane is None:
        return snapshot.fields[field_key]
    held = [fields[field_key] for fields in [snapshot.fields, *snapshot.cuts]
            if field_key in fields and fields[field_key].plane is not None and fields[field_key].plane[0] == plane[0]]
    if not held:
        raise KeyError(f'{field_key} on a {plane[0]} cut (not among the stored cut planes)')
    return min(held, key=lambda field_data: abs(float(field_data.plane[1]) - plane[1]))


def _session_snapshot_field(session, index, field_key, plane=None):
    """Worker read of a session snapshot: Session.snapshot_field (the stored field, else rendered at exactly `plane`
    from the snapshot's kept solution) when it has either, else _snapshot_field's nearest held cut."""
    physics, component = split_key(field_key, 'physics.component')
    snapshot = session.snapshots[index]
    if physics in snapshot.solutions or stored_snapshot_field(snapshot, field_key, plane) is not None:
        return session.snapshot_field(index, component, physics, plane)
    return _snapshot_field(snapshot, field_key, plane)


def _key_text(key):
    return f'{key[0]}.{key[1]}'


def _sorted_xy(xy, **extra):
    """curve_xy of an analytic xy (every series sorted by its x, series_x kept), extra keys added."""
    return curve_xy([(name, _series_x(xy, name), values, xy['series_units'].get(name, ''))
                     for name, values in xy['series'].items()], xy['x_label'], xy['x_unit'], xy['y_label'], **extra)


def _time_text(seconds):
    time_scale, time_unit_text = time_unit(abs(float(seconds)) or 1e-15)
    return f'{float(seconds) / time_scale:.4g} {time_unit_text}'


def _error_text(error):
    """Message of a bridge.call failure (text or an object with .message)."""
    return str(getattr(error, 'message', error))


def _series_x(xy, series):
    """SI x of one series of an xy dict (its series_x entry, else the plot's x)."""
    return (xy.get('series_x') or {}).get(series, xy['x'])
