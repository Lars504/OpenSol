"""Start-up defaults both GUIs share: the template a new window shows when no model file is given (or it fails to
open), and the About text."""

DEFAULT_TEMPLATE = 'dielectric_cylinder'   # a model.templates name
ABOUT_TITLE = 'About open_sol'


def about_html(version) -> str:
    """Help > About text (rich text: Qt QMessageBox.about, the browser's About dialog)."""
    return (f'<b>open_sol {version}</b><p>GPU-accelerated 2D and 3D multiphysics (electromagnetics, heat transfer, '
            'electric currents, mechanics, acoustics, fluid flow and more), set up as a model of settings rather than '
            'code; models run on the graphics card or on the processor.</p>'
            '<p>Results are not saved with the model file.</p>')
