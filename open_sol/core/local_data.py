"""Folder of the files open_sol keeps between runs on this machine (caches, GUI settings, viewer pages): local_data/ next
to the package, git-ignored, never the user's AppData / home folders."""
import os

LOCAL_DATA_FOLDER = 'local_data'   # next to the open_sol package, beside time_profiles/ (core.time_profile)


def local_data_folder(name) -> str:
    """Absolute path of the subfolder `name` of local_data/ (not created here: the writer makes it)."""
    package_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(package_parent, LOCAL_DATA_FOLDER, name)
