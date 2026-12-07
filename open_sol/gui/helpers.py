"""Small GUI helpers shared by main_window, model_tree, settings_panel, canvas and results: user-error handling,
file-dialog folders, the study-finished text and the mesh colours / texts (S7.2: which mesh a physics or field uses)."""
import os

from PySide6 import QtCore, QtGui, QtWidgets

from ..app_state.file_rules import (EXISTING_FOLDER_INFO, EXISTING_FOLDER_TITLE, check_run_folder,
                                     folder_name_problem, next_free_name, run_folder_target_text)  # noqa: F401
from ..app_state.mesh_texts import (MESH_COLORS, MESH_KIND_LABELS, coupling_mesh_text,  # noqa: F401 (re-exported)
                                    memory_estimate_text, mesh_badge_html, mesh_color,
                                    mesh_kind_problem, mesh_kind_shown, mesh_kind_text, mesh_size_text,
                                    mesh_summary_text, mesh_swatch_html, physics_mesh_name, several_meshes)
from ..app_state.results_text import (evaluation_mesh, field_mesh_name,  # noqa: F401 (re-exported)
                                      format_duration, study_summary_text)
from ..app_state.defaults import USER_ERRORS  # noqa: F401 (re-exported)
from ..app_state.examples import is_example_file
from ..model.expressions import error_message

_RECENT_FILES_KEY = 'recent_files'   # the only QSettings key (app.main sets the organisation / application names)
MAX_RECENT_FILES = 10
_last_directory = ''                 # folder last used for files in this process (not saved)


def run_user_operation(operation, report, label=''):
    """Run one user-triggered document operation; a user error goes to report('<label>: <message>', as the settings
    panel's refused edits; the bare message without a label) instead of raising."""
    try:
        operation()
    except USER_ERRORS as exc:
        report(f'{label}: {error_message(exc)}' if label else error_message(exc))


def recent_files() -> list:
    """Recently opened model paths, newest first (QSettings: kept between starts)."""
    value = QtCore.QSettings().value(_RECENT_FILES_KEY, [])
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return [str(path) for path in value]


def set_recent_files(paths):
    QtCore.QSettings().setValue(_RECENT_FILES_KEY, list(paths[:MAX_RECENT_FILES]))


def start_directory(document) -> str:
    """Folder of the model file, else the folder last used for files in this process, else the newest recent model's
    existing folder (examples skipped; '' when none)."""
    if document.path:
        return os.path.dirname(os.path.abspath(document.path))
    if _last_directory:
        return _last_directory
    for path in recent_files():
        if not is_example_file(path) and os.path.isdir(os.path.dirname(path)):
            return os.path.dirname(path)
    return ''


def remember_directory(path):
    """Remember the folder holding `path` for this process's file dialogs (not saved)."""
    global _last_directory
    _last_directory = os.path.dirname(os.path.abspath(path))


def ask_save_path(parent, document, title, default_name, file_types):
    """Save-dialog path ('' when cancelled) for file_types ((label, suffix), ...); the selected type's suffix is added
    when none was typed, by the dialog (default suffix), so its overwrite question sees the final name."""
    filters = [f'{label} (*{suffix})' for label, suffix in file_types]
    suffix_by_filter = dict(zip(filters, (suffix for _, suffix in file_types)))
    dialog = QtWidgets.QFileDialog(parent, title, os.path.join(start_directory(document), default_name),
                                   ';;'.join(filters))
    dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)

    def set_default_suffix(selected_filter):
        dialog.setDefaultSuffix(suffix_by_filter.get(selected_filter, file_types[0][1]).lstrip('.'))
    dialog.filterSelected.connect(set_default_suffix)
    set_default_suffix(filters[0])
    accepted = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
    path = dialog.selectedFiles()[0] if accepted and dialog.selectedFiles() else ''
    selected_filter = dialog.selectedNameFilter()
    dialog.deleteLater()
    if path and not os.path.splitext(path)[1]:   # a dialog that ignored the default suffix
        path += suffix_by_filter.get(selected_filter, file_types[0][1])
    return path


def _ask_existing_folder(parent, target, free_name):
    """Overwrite / next-free-name question for a non-empty existing folder: the folder to save into, or None (back)."""
    box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Question, EXISTING_FOLDER_TITLE,
                                f'{target} already exists and is not empty.', parent=parent)
    box.setInformativeText(EXISTING_FOLDER_INFO)
    overwrite_button = box.addButton('Overwrite', QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
    free_button = box.addButton(f"Save as '{free_name}'", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
    box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(free_button)
    box.exec()
    clicked = box.clickedButton()
    box.deleteLater()
    if clicked is overwrite_button:
        return target
    if clicked is free_button:
        return os.path.join(os.path.dirname(target), free_name)
    return None


def ask_run_directory(parent, document, default_name) -> str:
    """Run-folder path ('' when cancelled) from a 'Save in' folder + new folder name dialog; a non-empty existing folder
    asks to overwrite or take the next free name (app_state.file_rules.check_run_folder)."""
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle('Save run')
    dialog.setMinimumWidth(560)
    parent_edit = QtWidgets.QLineEdit(os.path.normpath(start_directory(document) or os.getcwd()))
    browse_button = QtWidgets.QPushButton('Browse…')
    name_edit = QtWidgets.QLineEdit(default_name)
    target_label = QtWidgets.QLabel()
    target_label.setWordWrap(True)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save
                                         | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
    folder_row = QtWidgets.QHBoxLayout()
    folder_row.addWidget(parent_edit, 1)
    folder_row.addWidget(browse_button)
    form = QtWidgets.QFormLayout()
    form.addRow('Save in', folder_row)
    form.addRow('Folder name', name_edit)
    layout = QtWidgets.QVBoxLayout(dialog)
    layout.addLayout(form)
    layout.addWidget(target_label)
    layout.addWidget(buttons)
    chosen = []

    def update_target():
        target_label.setText(run_folder_target_text(parent_edit.text(), name_edit.text()))

    def browse():
        folder = QtWidgets.QFileDialog.getExistingDirectory(dialog, 'Save the run folder in', parent_edit.text())
        if folder:
            parent_edit.setText(os.path.normpath(folder))

    def try_accept():
        checked = check_run_folder(parent_edit.text(), name_edit.text())
        target, problem = checked.target, checked.problem
        if not problem and checked.occupied:
            target = _ask_existing_folder(dialog, target, checked.free_name)
            if target is None:   # back to the dialog
                return
        if problem:
            QtWidgets.QMessageBox.warning(dialog, 'Save run', problem)
            return
        chosen.append(target)
        dialog.accept()

    parent_edit.textChanged.connect(update_target)
    name_edit.textChanged.connect(update_target)
    browse_button.clicked.connect(browse)
    buttons.accepted.connect(try_accept)
    buttons.rejected.connect(dialog.reject)
    update_target()
    name_edit.setFocus()
    name_edit.selectAll()
    dialog.exec()
    dialog.deleteLater()
    return chosen[0] if chosen else ''


# ---- meshes (S7.2): colours and texts naming the mesh of a physics, coupling or field (the Qt-free ones live in
# app_state.mesh_texts, re-exported above) ----


def mesh_swatch_icon(color, overlay=None, size=16) -> QtGui.QIcon:
    """Square icon in a mesh colour; overlay (a QIcon, e.g. an issue level) drawn in its lower-right corner."""
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    try:
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(color).darker(140)))
        painter.setBrush(QtGui.QColor(color))
        painter.drawRoundedRect(QtCore.QRectF(1.5, 1.5, size - 3, size - 3), 3, 3)
        if overlay is not None:
            corner = size * 5 // 8
            painter.drawPixmap(size - corner, size - corner, overlay.pixmap(corner, corner))
    finally:
        painter.end()
    return QtGui.QIcon(pixmap)
