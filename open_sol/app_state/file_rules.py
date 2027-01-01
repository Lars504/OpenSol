"""File and folder rules both GUIs share (Qt gui.helpers / main_window / app, browser web.run_api / windows_api /
app): the Save run folder (a new folder name in a 'Save in' folder; never silently into an existing non-empty folder:
Overwrite or the next free name), the default run folder name, and Duplicate in new window's model copy (a file in
window_copy_directory() that only the new process reads, then deletes)."""
import contextlib
import os
import re
import tempfile
from dataclasses import dataclass

from ..core.local_data import local_data_folder
from .result_pages import file_stem

INVALID_NAME_CHARACTERS = '<>:"/\\|?*'   # not allowed in a Windows file name (also no path separators)
EXISTING_FOLDER_TITLE = 'Folder exists'
EXISTING_FOLDER_INFO = ('Overwrite writes the run files (summary.json, log.txt, model.json, results.npz, ...) over '
                        'the ones in it; other files stay.')
RUN_SAVED_FILES = 'summary.json, log.txt, model.json, results.npz'
NO_RUN_TO_SAVE = 'No finished run to save: compute first'
WINDOW_TIP = ('; it computes on its own, with its own graphics card memory budget, so computing in both windows at '
              'once shares the card')


def next_free_name(folder, name) -> str:
    """name, else the first of name_2, name_3, ... (a trailing _<n> counts on from n) not present in folder."""
    match = re.fullmatch(r'(.+)_(\d+)', name)
    base, number = (match.group(1), int(match.group(2))) if match else (name, 1)
    candidate = name
    while os.path.exists(os.path.join(folder, candidate)):
        number += 1
        candidate = f'{base}_{number}'
    return candidate


def folder_name_problem(name) -> str:
    """Why name cannot be one new folder name ('' when it can)."""
    if not name:
        return 'Enter a folder name.'
    if name in ('.', '..') or any(character in INVALID_NAME_CHARACTERS for character in name):
        return f"'{name}' is not a folder name: no {' '.join(INVALID_NAME_CHARACTERS)} or '.' / '..'."
    if name != name.rstrip(' .'):
        return f"'{name}' ends in a space or dot, which Windows drops."
    return ''


@dataclass(frozen=True)
class RunFolder:
    """The Save run dialog's choice checked: target folder, problem ('' = none), occupied (an existing non-empty
    folder: ask Overwrite / Save as free_name / Cancel) and the next free name there."""
    target: str
    problem: str
    occupied: bool
    free_name: str

    @property
    def question(self) -> str:
        return f'{self.target} already exists and is not empty.'

    @property
    def free_target(self) -> str:
        return os.path.join(os.path.dirname(self.target), self.free_name)


def run_folder_target_text(folder, name) -> str:
    """'Run files go to <target>' line under the dialog fields (notes an existing folder)."""
    target = os.path.join(folder.strip(), name.strip())
    note = ' (exists: you will be asked before writing into it)' if os.path.isdir(target) else ''
    return f'Run files go to {target}{note}'


def check_run_folder(folder, name) -> RunFolder:
    """Save in `folder`, folder name `name` (both as typed): the target and what stands in its way."""
    folder, name = os.path.abspath(folder.strip() or '.'), name.strip()
    problem = folder_name_problem(name) or ('' if os.path.isdir(folder) else f'{folder} is not a folder.')
    target = os.path.join(folder, name)
    occupied = False
    if not problem and os.path.isfile(target):
        problem = f'{target} is a file, not a folder.'
    if not problem and os.path.isdir(target):
        try:
            occupied = bool(os.listdir(target))
        except OSError as exc:
            problem = f'Cannot read {target}: {exc}'
    return RunFolder(target, problem, occupied, next_free_name(folder, name) if occupied else '')


def default_run_name(model_file) -> str:
    """'<model stem>_out' of the run's model file ('model_out' for an untitled model)."""
    return f"{os.path.splitext(os.path.basename(model_file or 'model.json'))[0]}_out"


def run_saved_text(path) -> str:
    return f'Run saved to {path} ({RUN_SAVED_FILES})'


# ---- Duplicate in new window ----
def window_copy_directory():
    """Folder of the model copies Duplicate in new window hands to the new process (`--copy`, which deletes its copy
    once read and refuses a file anywhere else)."""
    return local_data_folder('window_copies')


def copy_path_problem(path) -> str:
    """Why `--copy path` is refused ('' when it is a file of window_copy_directory())."""
    if os.path.dirname(os.path.abspath(path)) != os.path.abspath(window_copy_directory()):
        return f'--copy reads (and deletes) only files in {window_copy_directory()}'
    return ''


def write_window_copy(spec, name) -> str:
    """Write spec (unsaved edits included) to a new file in window_copy_directory() named after `name` (the shown
    model name); its path. OSError / ValueError when it cannot be written (nothing left behind)."""
    from ..io.model_io import save_model   # model I/O only when a copy is made
    os.makedirs(window_copy_directory(), exist_ok=True)
    prefix = f"{file_stem(os.path.splitext(name)[0], 'model')}_"
    handle, copy_path = tempfile.mkstemp(prefix=prefix, suffix='.json', dir=window_copy_directory())
    os.close(handle)
    try:
        save_model(spec, copy_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(copy_path)
        raise
    return copy_path


def copy_arguments(copy_path, name, source_folder) -> list:
    """Command-line arguments of the new window reading the copy (relative cad_solid files keep their folder)."""
    return ['--copy', copy_path, f'--copy-name={name}', f'--copy-folder={source_folder}']


def copy_opened_text(name) -> str:
    return f'Copy of {name}, untitled: Save As keeps it'


def copy_failed_text(name, copy_path, message) -> str:
    return empty_start_text(f'Could not read the copy of {name} ({copy_path}): {message}')


def empty_start_text(failure) -> str:
    """Message of a window whose model file could not be opened at its start."""
    return f'{failure}\nStarting with an empty model.'
