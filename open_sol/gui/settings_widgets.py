"""Small form builders shared by SettingsPanel and its form mixins (mesh_form, material_form, result_settings_form):
slots, button rows, group boxes and the issue level colours (GUI thread)."""
from PySide6 import QtCore, QtWidgets

from .forms import ERROR_COLOR, growing_form

_LEVEL_COLORS = {'error': ERROR_COLOR, 'warning': '#ef6c00', 'info': '#1565c0'}


# ---- module helpers ----
def _slot(function, *leading):
    """One-argument Qt slot calling function(*leading, value) (binds loop values without late binding)."""
    return lambda value: function(*leading, value)


def _form_label_of(params, name):
    """Form label (else name) of the Param called name in params, for Undo texts; name when none matches."""
    return next((param.label or name for param in params if param.name == name), name)


def _on_click(button, callback):
    """Call callback() when the button is clicked."""
    button.clicked.connect(lambda _checked=False: callback())


def _form_layout(parent_layout):
    form = growing_form()
    parent_layout.addLayout(form)
    return form


def _remove_button(callback):
    """'Remove' tool button calling callback()."""
    button = QtWidgets.QToolButton()
    button.setText('Remove')
    _on_click(button, callback)
    return button


def _button_row(*widgets):
    """Row layout of widgets packed to the left."""
    row = QtWidgets.QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    row.addStretch(1)
    return row


def _group(title, *widgets):
    box = QtWidgets.QGroupBox(title)
    box_layout = QtWidgets.QVBoxLayout(box)
    for widget in widgets:
        box_layout.addWidget(widget)
    return box


def _collapsible_group(title, expanded, on_toggled):
    """(widget, body): an arrow header button that shows / hides the untitled body group box; on_toggled(bool)."""
    widget = QtWidgets.QWidget()
    widget_layout = QtWidgets.QVBoxLayout(widget)
    widget_layout.setContentsMargins(0, 0, 0, 0)
    header = QtWidgets.QToolButton()
    header.setText(title)
    header.setCheckable(True)
    header.setChecked(expanded)
    header.setAutoRaise(True)
    header.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    header.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow)
    body = QtWidgets.QGroupBox()
    body.setVisible(expanded)

    def toggle(checked):
        header.setArrowType(QtCore.Qt.ArrowType.DownArrow if checked else QtCore.Qt.ArrowType.RightArrow)
        body.setVisible(checked)
        on_toggled(checked)

    header.toggled.connect(toggle)
    widget_layout.addWidget(header)
    widget_layout.addWidget(body)
    return widget, body
