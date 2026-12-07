"""Results panel 'Estimation' tab (summary 'estimation' of a parameter estimation): fitted values with standard errors,
measured versus model values, and plots of the misfit and the parameters over the runs (GUI thread); the texts, rows,
plots and the 'Use fitted values' edit are app_state.results_study's."""
from PySide6 import QtCore, QtWidgets

from ..app_state.results_study import (DATA_COLUMNS, DATA_TABLE_TIP, ESTIMATION_LINE_SERIES, NO_ESTIMATION,
                                       PARAMETER_COLUMNS, PARAMETERS_TABLE_TIP, USE_FITTED_LABEL, USE_FITTED_TIP,
                                       estimation_data_rows, estimation_parameter_rows, estimation_state_text,
                                       estimation_statistics_text, use_fitted_values)
from ..app_state.results_study import estimation_plots, estimation_report  # noqa: F401 (re-exported)
from ..model.expressions import error_message
from .forms import fill_table, read_only_table, rich_tooltip, wrapped_label
from .helpers import USER_ERRORS
from .plot_view import POINT_OPTIONS


def estimation_curve_options(name, xy, series):
    """Points for the runs, lines for the running minimum and the fitted value."""
    return {} if series in ESTIMATION_LINE_SERIES else dict(POINT_OPTIONS)


class EstimationTab(QtWidgets.QWidget):
    """The Estimation tab: state line, fitted-parameter and measured-data tables, the history plot view (owned by the
    ResultsPanel) and 'Use fitted values'."""
    message = QtCore.Signal(str, bool)   # status text, error flag (the panel's message line)

    def __init__(self, document, plot_view, parent=None):
        super().__init__(parent)
        self._document = document
        self._report = None
        self.plot_view = plot_view
        self._info = wrapped_label(NO_ESTIMATION, QtCore.Qt.TextFormat.PlainText)
        self._parameters_table = read_only_table(PARAMETER_COLUMNS, PARAMETERS_TABLE_TIP)
        self._data_table = read_only_table(DATA_COLUMNS, DATA_TABLE_TIP)
        self._statistics = QtWidgets.QLabel()
        self._statistics.setWordWrap(True)
        self._statistics.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._statistics.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self._use_button = QtWidgets.QPushButton('Use fitted values')
        self._use_button.setToolTip(rich_tooltip(USE_FITTED_TIP))
        self._use_button.setEnabled(False)
        self._use_button.clicked.connect(lambda _checked=False: self._use_fitted_values())
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        for widget in (self._parameters_table, self._data_table, plot_view):
            splitter.addWidget(widget)
        splitter.setStretchFactor(2, 2)
        # the tables hold a few rows: the plot gets most of the height at first (its rotated y label fits)
        splitter.setSizes([100, 100, 400])
        button_row = QtWidgets.QHBoxLayout()
        button_row.addWidget(self._use_button)
        button_row.addStretch(1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._info)
        layout.addWidget(splitter, 1)
        layout.addWidget(self._statistics)
        layout.addLayout(button_row)

    def show_report(self, report):
        """Fill the tab from a summary 'estimation' (None: empty) and redraw the history plots."""
        self._report = report
        self.plot_view.request_redraw()
        self._use_button.setEnabled(bool(report and report.get('fitted')))
        info, color = estimation_state_text(report)
        self._info.setText(info)
        self._info.setStyleSheet(f'color:{color};' if color else '')
        self._statistics.setText(estimation_statistics_text(report))
        fill_table(self._parameters_table, estimation_parameter_rows(report))
        fill_table(self._data_table, estimation_data_rows(report))

    def _use_fitted_values(self):
        """Set the model parameters to the fitted values (one undoable 'parameters' edit)."""
        if not (self._report or {}).get('fitted'):
            return
        try:
            message = use_fitted_values(self._document, self._report)
        except USER_ERRORS as exc:
            self.message.emit(f'{USE_FITTED_LABEL}: {error_message(exc)}', True)
            return
        self.message.emit(message, False)
