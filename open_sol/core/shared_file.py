"""Files that several processes write at once (browser windows, parallel self-tests): own temporary names, a lock beside
the file, and the retry that Windows needs while another process has the file open. Standard library only."""
import itertools
import os
import sys
import time
from contextlib import contextmanager

_SHARING_RETRIES, _SHARING_RETRY_SECONDS = 40, 0.05    # 2 s: another process reads the file at that moment
_LOCK_ATTEMPTS = 12                                    # of about 10 s each (Windows only)
_NUMBERS = itertools.count(1)

if sys.platform == 'win32':
    import msvcrt

    def _lock(descriptor):
        for attempt in range(_LOCK_ATTEMPTS):
            os.lseek(descriptor, 0, os.SEEK_SET)
            try:
                return msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)    # gives up after ~10 s
            except OSError:
                if attempt == _LOCK_ATTEMPTS - 1:
                    raise

    def _unlock(descriptor):
        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(descriptor):
        fcntl.flock(descriptor, fcntl.LOCK_EX)

    def _unlock(descriptor):
        fcntl.flock(descriptor, fcntl.LOCK_UN)


def retry_on_windows_sharing(operation):
    """operation(); on Windows a PermissionError (the file is open in another process at that moment) is retried."""
    for attempt in range(_SHARING_RETRIES):
        try:
            return operation()
        except PermissionError:
            if sys.platform != 'win32' or attempt == _SHARING_RETRIES - 1:
                raise
            time.sleep(_SHARING_RETRY_SECONDS)


def partial_path(path):
    """'<file>.<process>-<number>.partial' beside the Path: a name that no other writer of the same file has."""
    return path.with_name(f'{path.name}.{os.getpid()}-{next(_NUMBERS)}.partial')


def file_version(path):
    """What changes whenever the file is replaced (None: there is none)."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


@contextmanager
def exclusive_lock(path):
    """Holds <file>.lock against other processes (never the file itself: os.replace swaps it); the system frees it when
    a process ends, however it ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path.with_name(path.name + '.lock'), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        _lock(descriptor)
        try:
            yield
        finally:
            _unlock(descriptor)
    finally:
        os.close(descriptor)
