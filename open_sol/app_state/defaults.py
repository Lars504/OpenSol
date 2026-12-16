"""Start-up defaults and app-wide names both GUIs share: the template a new window shows when no model file is given
(or it fails to open), the About and What's this texts, the settings store's names and the errors that are the
user's (shown as a message, no traceback)."""
from ..model.expressions import ExpressionError

DEFAULT_TEMPLATE = 'dielectric_cylinder'   # a model.templates name
ABOUT_TITLE = 'About open_sol'
WHATS_THIS_TIP = "Click a control or a setting's label to read its description (Shift+F1; Esc cancels)."
# the user settings, in core.local_data's SETTINGS_FOLDER: Qt QSettings <organisation>/<application>.ini (gui.app), the
# browser GUI's <application>.json (web.app_settings)
SETTINGS_FOLDER = 'settings'
SETTINGS_ORGANIZATION = 'open_sol'
SETTINGS_APPLICATION = 'open_sol'
# a refused edit or request: its message is for the user (ExpressionError is a ValueError, named for the reader)
USER_ERRORS = (ValueError, KeyError, ExpressionError)


def about_html(version) -> str:
    """Help > About text (rich text: Qt QMessageBox.about, the browser's About dialog)."""
    return (f'<b>open_sol {version}</b><p>GPU-accelerated 2D and 3D multiphysics (electromagnetics, heat transfer, '
            'electric currents, mechanics, acoustics, fluid flow and more), set up as a model of settings rather than '
            'code; models run on the graphics card or on the processor.</p>'
            '<p>Results are not saved with the model file.</p>')
