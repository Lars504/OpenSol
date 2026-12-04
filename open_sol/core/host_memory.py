"""Host RAM status shared by every backend (no cupy, GUI-thread safe): the available physical memory that bounds CPU
factorisations, from psutil when installed, else the Windows / Linux system query, else None (unknown)."""
import ctypes
import sys

__all__ = ['available_bytes', 'total_bytes']


def available_bytes() -> int | None:
    """Physical RAM [bytes] the OS can hand out without swapping (psutil, else GlobalMemoryStatusEx, else
    /proc/meminfo MemAvailable), at most the Linux cgroup's room (limit - usage: containers, batch jobs); None when no
    query works. Never raises."""
    return _within_cgroup(_first_answer((_psutil_available, _windows_available, _linux_available)), room=True)


def total_bytes() -> int | None:
    """Installed physical RAM [bytes] (the same sources as available_bytes), at most the Linux cgroup limit; None when
    unknown. Never raises."""
    return _within_cgroup(_first_answer((_psutil_total, _windows_total, _linux_total)), room=False)


# cgroup v2 (unified) then v1 memory controller files of the process's cgroup root view: (limit, usage)
_CGROUP_FILES = (('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.stat',
                  'inactive_file'),
                 ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes',
                  '/sys/fs/cgroup/memory/memory.stat', 'total_inactive_file'))
_CGROUP_UNLIMITED = 1 << 60   # v1 writes ~2^63 (page-rounded) for no limit


# ---- helpers ----
def _first_answer(queries):
    for query in queries:
        try:
            value = query()
        except Exception:   # a missing module, API or file: try the next source
            value = None
        if value is not None and value >= 0:
            return int(value)
    return None


def _psutil_available():
    import psutil   # optional dependency
    return psutil.virtual_memory().available


def _psutil_total():
    import psutil
    return psutil.virtual_memory().total


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


def _windows_status():
    if sys.platform != 'win32':
        return None
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status


def _windows_available():
    status = _windows_status()
    return None if status is None else int(status.ullAvailPhys)


def _windows_total():
    status = _windows_status()
    return None if status is None else int(status.ullTotalPhys)


def _linux_meminfo(key):
    with open('/proc/meminfo', encoding='ascii') as meminfo:
        for line in meminfo:
            if line.startswith(key):
                return int(line.split()[1]) * 1024   # the file states kB (= KiB)
    return None


def _linux_available():
    return _linux_meminfo('MemAvailable:')


def _linux_total():
    return _linux_meminfo('MemTotal:')


def _cgroup_memory():
    """(limit, usage) [bytes] of the first cgroup memory controller with a finite limit, else None (not Linux, no
    cgroup files, no limit); usage without the reclaimable inactive page cache (as `docker stats`)."""
    if not sys.platform.startswith('linux'):
        return None
    for limit_path, usage_path, stat_path, inactive_key in _CGROUP_FILES:
        try:
            with open(limit_path, encoding='ascii') as limit_file:
                limit_text = limit_file.read().strip()
            if limit_text == 'max':
                continue
            limit = int(limit_text)
            if limit >= _CGROUP_UNLIMITED:
                continue
            with open(usage_path, encoding='ascii') as usage_file:
                usage = int(usage_file.read().strip())
        except (OSError, ValueError):
            continue
        try:
            with open(stat_path, encoding='ascii') as stat_file:
                for line in stat_file:
                    key, _, value = line.partition(' ')
                    if key == inactive_key:
                        usage = max(usage - int(value), 0)
                        break
        except (OSError, ValueError):   # no stat file: the plain usage (conservative)
            pass
        return limit, usage
    return None


def _within_cgroup(value, room):
    """value capped by the cgroup's room (limit - usage, room True) or limit; unchanged without a cgroup limit."""
    try:
        cgroup = _cgroup_memory()
    except Exception:   # never raises (module contract)
        cgroup = None
    if cgroup is None:
        return value
    limit, usage = cgroup
    cap = max(limit - usage, 0) if room else limit
    return cap if value is None else min(int(value), cap)
