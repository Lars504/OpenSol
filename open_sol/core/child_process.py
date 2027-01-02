"""Programs that a run starts beside itself (the cases of a comparison, of a module series, of a parameter study): each
in a process group of its own, ended with everything it started, also when this program ends first. Standard library
only."""
import atexit
import os
import subprocess
import sys

_LIVE = set()   # children to end when this program ends


def output_environment() -> dict:
    return {'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'}


def own_group() -> dict:
    """Popen arguments: a Ctrl+C in the terminal reaches this program alone, which then ends its children."""
    if sys.platform == 'win32':
        return {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {'start_new_session': True}


def start_process(command, **options):
    """Popen of a child in a group of its own that ends with this program at the latest (but for a kill from outside:
    the child has to watch for that itself)."""
    process = subprocess.Popen(command, **own_group(), **options)
    _LIVE.add(process)
    return process


def stop_process(process) -> None:
    """End a child and everything it started; returns when it is gone. Nothing for one that has ended by itself."""
    try:
        if process.poll() is not None:
            return
        if sys.platform == 'win32':   # a venv's python.exe is a launcher: the interpreter is its child
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(process.pid)], capture_output=True, check=False,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            if process.poll() is None:
                process.kill()
        else:
            import signal
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:   # it has just ended
                pass
        process.wait()
    finally:
        _LIVE.discard(process)


def end_own_group() -> None:
    """End this process at once, and what it started (a child whose parent is gone)."""
    if sys.platform == 'win32':
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(os.getpid())], capture_output=True, check=False,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    elif os.getpgrp() == os.getpid():
        import signal
        os.killpg(os.getpid(), signal.SIGKILL)
    os._exit(1)


@atexit.register
def _stop_live() -> None:
    for process in list(_LIVE):
        stop_process(process)
