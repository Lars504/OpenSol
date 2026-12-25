"""Field page rules both GUIs share (Qt gui.main_window's View in browser, the web GUI's Results Viewer tab in
web.results_api): the page target of a shown field, the page folder and file name, the mode-page size above
which the user picks the kept groups, the file-name stem of a plot / result name, and the button / tab texts."""
import os
import re

from ..core.local_data import local_data_folder

PAGE_ONLY_KINDS = ('mode_shapes', 'film_view')   # result kinds only a page shows: the result panels never fetch them
MODE_PAGE_ASK_BYTES = 50e6   # the page of a mode animation: above this much mode data the user picks groups
VIEW_IN_BROWSER_TIP = ('Open the shown field in the web browser, to turn, zoom and colour it: a 2D map or the 3D cut '
                       'planes in place; stored snapshots become frames (time snapshots play). A DFT map shown from the DFT tab '
                       'opens its intensity at every monitored frequency; a field of a physics that computes mode '
                       'shapes opens the mode animation beside the mode frequencies, one of a helium film the film with '
                       'its waves, vortices and thickness. The page is self-contained; opening '
                       'the same field again overwrites it, so save a copy from the browser to keep it. Needs a '
                       'finished run.')   # the Qt canvas button and the Qt Results Field tab's
# the web GUI: the same page in the Viewer tab of the View column (its canvas and Field tab buttons, the tab's notes)
RESULTS_VIEWER_TIP = ('Show the shown field in the Viewer tab (left of the Model tab), to turn, zoom, colour and animate '
                      'it: a 2D map or the 3D cut planes in place; stored snapshots become frames (time snapshots '
                      'play). A DFT map shown from the DFT tab shows its intensity at every monitored frequency; a field '
                      'of a physics that computes mode shapes shows the mode animation beside the mode frequencies. A '
                      'helium film is first in the Field list: the film with its waves, vortices and thickness. Needs '
                      'a finished run.')
RESULTS_VIEWER_EMPTY = ('A finished run shows its field here, to turn, zoom, colour and animate: choose another in '
                        'the Field list (or press Show in viewer on the Results Field tab).')
RESULTS_VIEWER_STALE = ('This page shows an earlier run: the new results are shown here when the run has finished.')
RESULTS_VIEWER_WRITING = 'Writing the viewer page…'
RESULTS_VIEWER_LARGE = ('The mode animation of this field is large: press Show / Update to choose the mode groups to '
                        'include.')


def file_stem(text, default='plot'):
    """File-name stem of a plot / result name: runs of characters other than letters, digits, '-' become '_'."""
    return re.sub(r'[^\w\-]+', '_', str(text or '')).strip('_') or default


def web_page_directory():
    """Folder of the field pages (Qt View in browser, web Viewer tab): local_data/pages next to the package, never
    cleared; one file per model and target, rewritten on each open."""
    return local_data_folder('pages')


def page_path(model_file, what):
    """Path of the field page of target `what` for a model file (None: 'model.json'), in
    web_page_directory()."""
    stem = os.path.splitext(os.path.basename(model_file or 'model.json'))[0]
    return os.path.join(web_page_directory(), f'{stem}_{file_stem(what)}.html')


def mode_shape_keys(feature_results):
    """'physics.feature' keys of the mode_shapes results of a BuildSummary.feature_results list."""
    return [f'{physics}.{feature}' for physics, feature, kind in feature_results if kind == 'mode_shapes']


def film_view_keys(feature_results):
    """'physics.feature' keys of the film_view results (helium films) of a BuildSummary.feature_results list."""
    return [f'{physics}.{feature}' for physics, feature, kind in feature_results if kind == 'film_view']


def page_target(feature_results, physics, component, dft_key=None, film=True):
    """export_session_html's what of a shown field (physics, component; feature_results: BuildSummary.feature_results):
    the film view of a helium film (film=False: the field itself; the web Viewer lists the film view beside the fields),
    its physics' only mode_shapes result (the animation), the DFT monitor dft_key of a DFT map ('dft_*' component),
    else 'physics.component'."""
    films = [key for key in film_view_keys(feature_results) if key.partition('.')[0] == physics]
    if film and films:
        return films[0]
    modes = [f'{name}.{feature}' for name, feature, kind in feature_results
             if kind == 'mode_shapes' and name == physics]
    if len(modes) == 1:   # a mode of this physics: the animation shows it in motion
        return modes[0]
    if component.startswith('dft_'):   # a DFT intensity map shown as a field, not a field of the physics
        return dft_key
    return f'{physics}.{component}'


# ---- the mode page size ask (a mode page past MODE_PAGE_ASK_BYTES: the user picks the kept groups) ----
MODE_GROUP_LABELS = {'stress': 'Stress: von Mises, principal stresses, pressure, components',
                     'strain': 'Strain: components, volumetric strain, strain energy density (with stress)'}
MODE_PAGE_TITLE = 'Mode page size'
MODE_DEFAULT_GROUPS = ('stress',)   # checked when the ask opens


def mode_page_groups(sizes):
    """(intro text, [(group, checkbox text, bytes)]) of the mode page ask; sizes: viz.mode_player.ModePageTooLarge.sizes
    (bytes per group; the potential travels with the stress, the displacement is always kept)."""
    from ..core.gpu_memory import format_bytes
    intro = (f"The web page with every kept field would hold about {format_bytes(sum(sizes.values()))} of mode data, "
             'slow to open in a browser.\nChoose what to colour by besides the displacement '
             f"({format_bytes(sizes['displacement'])}):")
    groups = []
    for group, label in MODE_GROUP_LABELS.items():
        if group in sizes:
            size = sizes[group] + (sizes.get('potential', 0) if group == 'stress' else 0)
            groups.append((group, f'{label}  ({format_bytes(size)})', size))
    return intro, groups


def mode_page_total_text(sizes, chosen):
    """'Page mode data: about ...' of the chosen groups (mode_page_groups names)."""
    from ..core.gpu_memory import format_bytes
    group_sizes = {group: size for group, _text, size in mode_page_groups(sizes)[1]}
    total = sizes['displacement'] + sum(group_sizes[group] for group in chosen)
    return f'Page mode data: about {format_bytes(total)}'
