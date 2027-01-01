"""GUI entry point: Qt application set-up, uncaught exceptions routed to the Messages tab, and the
document / worker bridge / main window wiring."""
import argparse
import os
import sys
import threading
import traceback

from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from ..app_state.examples import open_start_example
from ..app_state.file_rules import copy_failed_text, copy_opened_text, copy_path_problem, empty_start_text
from ..model.expressions import error_message
from ..model.schema import get_registry
from .document import ModelDocument
from ..app_state.defaults import SETTINGS_APPLICATION, SETTINGS_FOLDER, SETTINGS_ORGANIZATION
from ..core.local_data import local_data_folder
from .helpers import recent_files
from .main_window import MainWindow
from .worker_bridge import WorkerBridge

# Light Fusion colours per palette role: (active / inactive, disabled)
_LIGHT_PALETTE = {
    'Window': ('#efefef', '#efefef'), 'WindowText': ('#000000', '#9e9e9e'),
    'Base': ('#ffffff', '#efefef'), 'AlternateBase': ('#f7f7f7', '#f7f7f7'),
    'ToolTipBase': ('#ffffdc', '#ffffdc'), 'ToolTipText': ('#000000', '#000000'),
    'PlaceholderText': ('#7f7f7f', '#bebebe'), 'Text': ('#000000', '#bebebe'),
    'Button': ('#efefef', '#efefef'), 'ButtonText': ('#000000', '#9e9e9e'),
    'BrightText': ('#ffffff', '#ffffff'), 'Light': ('#ffffff', '#ffffff'),
    'Midlight': ('#f7f7f7', '#f7f7f7'), 'Mid': ('#b8b8b8', '#b8b8b8'),
    'Dark': ('#9f9f9f', '#bebebe'), 'Shadow': ('#767676', '#b1b1b1'),
    'Highlight': ('#308cc6', '#918d7e'), 'HighlightedText': ('#ffffff', '#ffffff'),
    'Link': ('#0000ff', '#0000ff'), 'LinkVisited': ('#ff00ff', '#ff00ff'),
}


def _force_light_theme(app):
    """Light palette whatever the OS colour scheme: pyqtgraph's white background and hard-coded colours assume it."""
    style_hints = app.styleHints()
    if hasattr(style_hints, 'setColorScheme'):          # Qt >= 6.8; also keeps native title bars light
        style_hints.setColorScheme(QtCore.Qt.ColorScheme.Light)
    palette = QtGui.QPalette()
    groups = QtGui.QPalette.ColorGroup
    for role_name, (normal_color, disabled_color) in _LIGHT_PALETTE.items():
        role = getattr(QtGui.QPalette.ColorRole, role_name)
        for group, color in ((groups.Active, normal_color), (groups.Inactive, normal_color),
                             (groups.Disabled, disabled_color)):
            palette.setColor(group, role, QtGui.QColor(color))
    app.setPalette(palette)


class _ExceptionRelay(QtCore.QObject):
    """Carries uncaught-exception text from any thread into the GUI thread (queued, also from the GUI thread, so
    widgets are never touched inside the event that raised) and hands it to `report` once that is set."""
    exception_raised = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.report = None              # GUI-thread callable(text); the event loop delivers only after it is set
        self.exception_raised.connect(self._deliver, QtCore.Qt.ConnectionType.QueuedConnection)

    @QtCore.Slot(str)
    def _deliver(self, text):
        if self.report is not None:
            self.report(text)


def _install_exception_hooks(relay):
    """Route sys/threading uncaught exceptions to stderr and relay; returns a function restoring the old hooks."""
    previous_sys_hook = sys.excepthook
    previous_thread_hook = threading.excepthook

    def report(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            previous_sys_hook(exc_type, exc_value, exc_traceback)
            return
        text = ''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))
        if sys.__stderr__ is not None:
            sys.__stderr__.write(text)
        try:
            relay.exception_raised.emit(f'Uncaught exception:\n{text}')
        except RuntimeError:
            pass                        # relay already deleted at interpreter shutdown; stderr has the text

    def report_thread(hook_args):
        if hook_args.exc_type is SystemExit:
            return
        report(hook_args.exc_type, hook_args.exc_value, hook_args.exc_traceback)

    sys.excepthook = report
    threading.excepthook = report_thread

    def restore():
        sys.excepthook = previous_sys_hook
        threading.excepthook = previous_thread_hook

    return restore


def _app_form(app, relay, model_path) -> int:
    """--app: the gui.app_form window of model_path with its own WorkerBridge (this process runs nothing else)."""
    from .app_form import run_app_window
    bridge = WorkerBridge()
    try:
        try:
            window = run_app_window(model_path, bridge)
        except (OSError, ValueError, KeyError) as exc:
            QtWidgets.QMessageBox.critical(None, 'Open failed',
                                           f'Could not open the app of {model_path}: {error_message(exc)}')
            return 1
        relay.report = lambda text: QtWidgets.QMessageBox.warning(window, 'Uncaught exception', text)
        window.show()
        return app.exec()
    finally:
        bridge.shutdown()


def main(argv=None) -> int:
    """Run the GUI; argv excludes the program name (default sys.argv[1:]). Returns the Qt exit code."""
    sys.setswitchinterval(5e-4)          # the GUI thread gets the GIL back quickly from the worker thread
    parser = argparse.ArgumentParser(prog='python -m open_sol.gui',
                                     description='open_sol model editor and GPU solver')
    parser.add_argument('model', nargs='?', default=None,
                        help='model file (.json) to open; default: the last opened model (File > Open recent), else '
                             'the first example')
    # internal, from MainWindow.launch_window: Duplicate in new window's copy (read as untitled, then deleted) and its
    # display name; --cascade = started by another window
    parser.add_argument('--copy', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--copy-name', default='another window', help=argparse.SUPPRESS)
    parser.add_argument('--copy-folder', default=None, help=argparse.SUPPRESS)   # the original's source_folder
    parser.add_argument('--cascade', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--app', metavar='MODEL', default=None,
                        help="open the app form of a model file with an 'app' section (inputs, Run, outputs) instead "
                             'of the editor')
    arguments = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    if arguments.app is not None and (arguments.model or arguments.copy is not None):
        parser.error('--app takes its model file itself; give no other model or --copy')
    if arguments.copy is not None:
        if arguments.model:
            parser.error('give a model file or --copy, not both')
        if copy_path_problem(arguments.copy):
            parser.error(copy_path_problem(arguments.copy))

    registry = get_registry()
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([sys.argv[0] if sys.argv and sys.argv[0] else 'open_sol'])
    app.setStyle('Fusion')
    _force_light_theme(app)                  # after setStyle, which resets the palette
    app.setOrganizationName(SETTINGS_ORGANIZATION)
    app.setApplicationName(SETTINGS_APPLICATION)
    # before the first QSettings(): an .ini file in local_data/ instead of the registry / user config folder
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.Format.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.Format.IniFormat, QtCore.QSettings.Scope.UserScope,
                             local_data_folder(SETTINGS_FOLDER))
    pg.setConfigOptions(imageAxisOrder='col-major', antialias=False, background='w', foreground='k')

    relay = _ExceptionRelay()
    restore_hooks = _install_exception_hooks(relay)
    try:
        if arguments.app is not None:
            return _app_form(app, relay, arguments.app)
        document = ModelDocument(registry)
        open_error = None
        copy_status = None
        # New window (--cascade) never reopens the last model: two windows would save over one file
        reopen = arguments.copy is None and not arguments.model and not arguments.cascade and bool(recent_files())
        if arguments.copy is not None:
            try:
                document.new_from_file(arguments.copy, source_folder=arguments.copy_folder)
            except (OSError, ValueError, KeyError) as exc:   # the copy is kept for a look at what failed
                open_error = copy_failed_text(arguments.copy_name, arguments.copy, error_message(exc))
            else:
                os.remove(arguments.copy)
                copy_status = copy_opened_text(arguments.copy_name)
        elif arguments.model:
            try:
                document.open(arguments.model)
            except (OSError, ValueError, KeyError) as exc:
                open_error = empty_start_text(f'Could not open {arguments.model}: {error_message(exc)}')
        elif not reopen:
            example_error = open_start_example(document)
            if example_error:
                open_error = empty_start_text(example_error)
        bridge = WorkerBridge()
        try:
            window = MainWindow(document, bridge, registry)
            relay.report = window.report_uncaught_exception   # also gets exceptions raised while it was built
            if arguments.cascade:
                window.cascade()
            window.show()
            if copy_status is not None:
                window.show_status(copy_status)
            if open_error is not None:
                window.log_message('error', open_error)
                QtWidgets.QMessageBox.warning(window, 'Open failed', open_error)
            elif reopen:
                window.open_last_model()
            return app.exec()
        finally:
            bridge.shutdown()
    finally:
        restore_hooks()
