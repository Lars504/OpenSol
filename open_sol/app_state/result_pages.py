"""View in browser rules both GUIs share (Qt gui.main_window, browser web.results_api): the page target of a shown
field, the temporary page folder and file name, the mode-page size above which the user picks the kept groups, and the
file-name stem of a plot / result name."""
import os
import re
import tempfile

MODE_PAGE_ASK_BYTES = 50e6   # View in browser of a mode animation: above this much mode data the user picks groups


def file_stem(text, default='plot'):
    """File-name stem of a plot / result name: runs of characters other than letters, digits, '-' become '_'."""
    return re.sub(r'[^\w\-]+', '_', str(text or '')).strip('_') or default


def web_page_directory():
    """Folder of the pages View in browser writes (temporary: the OS may clear it; one file per model and target,
    rewritten on each open)."""
    return os.path.join(tempfile.gettempdir(), 'open_sol_pages')


def page_path(model_file, what):
    """Path of the View in browser page of target `what` for a model file (None: 'model.json'), in
    web_page_directory()."""
    stem = os.path.splitext(os.path.basename(model_file or 'model.json'))[0]
    return os.path.join(web_page_directory(), f'{stem}_{file_stem(what)}.html')


def mode_shape_keys(feature_results):
    """'physics.feature' keys of the mode_shapes results of a BuildSummary.feature_results list."""
    return [f'{physics}.{feature}' for physics, feature, kind in feature_results if kind == 'mode_shapes']


def page_target(feature_results, physics, component, dft_key=None):
    """export_session_html's what of a shown field (physics, component; feature_results: BuildSummary.feature_results):
    its physics' only mode_shapes result (the animation), the DFT monitor dft_key of a DFT map ('dft_*' component),
    else 'physics.component'."""
    modes = [f'{name}.{feature}' for name, feature, kind in feature_results
             if kind == 'mode_shapes' and name == physics]
    if len(modes) == 1:   # a mode of this physics: the animation shows it in motion
        return modes[0]
    if component.startswith('dft_'):   # a DFT intensity map shown as a field, not a field of the physics
        return dft_key
    return f'{physics}.{component}'
