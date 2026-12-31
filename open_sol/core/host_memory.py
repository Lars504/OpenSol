"""Host RAM status shared by every backend (no cupy, GUI-thread safe): the available physical memory that bounds CPU
factorisations, from psutil when installed, else the Windows / Linux system query, else None (unknown); and the peak
memory of this process during a run (PeakMemory: standard library only); freed memory back to the system."""
import ctypes
import functools
import os
import sys
from typing import NamedTuple

__all__ = ['PEAK_METHODS', 'PeakMemory', 'available_bytes', 'current_and_peak_bytes', 'return_freed_memory',
           'total_bytes']

# how PeakMemory knows its peak: 'reset' the system's mark was set back at the start (Linux): exact; 'raised' the run
# rose above every earlier peak of the process: exact; 'bound' it did not: at most this; 'process' only it is known
FREED_HEAP_BYTES = 32 * 2 ** 20   # return_freed_memory: below it the search for pages to return is not worth its time
PEAK_RESET, PEAK_RAISED, PEAK_BOUND, PEAK_PROCESS = PEAK_METHODS = ('reset', 'raised', 'bound', 'process')


def available_bytes() -> int | None:
    """Physical RAM [bytes] the OS can hand out without swapping (psutil, else GlobalMemoryStatusEx, else
    /proc/meminfo MemAvailable), at most the Linux cgroup's room (limit - usage: containers, batch jobs); None when no
    query works. Never raises."""
    return _within_cgroup(_first_answer((_psutil_available, _windows_available, _linux_available)), room=True)


def total_bytes() -> int | None:
    """Installed physical RAM [bytes] (the same sources as available_bytes), at most the Linux cgroup limit; None when
    unknown. Never raises."""
    return _within_cgroup(_first_answer((_psutil_total, _windows_total, _linux_total)), room=False)


class PeakMemory:
    """Peak memory (resident set: every allocation of the whole process, the libraries' own too) from the start on:
    `record()` -> {'baseline_bytes' at the start, 'peak_bytes', 'method' (PEAK_METHODS)}, None where not known."""

    def __init__(self):
        self.baseline, self._peak_before = current_and_peak_bytes()
        self._reset = False
        if self.baseline is not None:
            try:
                with open('/proc/self/clear_refs', 'w', encoding='ascii') as handle:
                    handle.write('5')   # the mark back to the current size (Linux >= 4.0)
                self._reset = True
            except OSError:   # another system, or not allowed
                pass

    def record(self) -> dict | None:
        _, peak = current_and_peak_bytes()
        if peak is None:
            return None
        if self.baseline is None or self._peak_before is None:
            method = PEAK_PROCESS
        elif self._reset:
            method = PEAK_RESET
        else:
            method = PEAK_RAISED if peak > self._peak_before else PEAK_BOUND
        return {'baseline_bytes': self.baseline, 'peak_bytes': peak, 'method': method}


def current_and_peak_bytes() -> tuple:
    """(current, peak) resident memory of this process [bytes]: Linux VmRSS / VmHWM, Windows working set / its peak,
    else (None, ru_maxrss); None where unknown."""
    reader = _windows_process_reader()
    if reader is not None:
        return reader() or (None, None)
    current, peak = _process_status_bytes()
    return current, peak if peak is not None else _largest_resident_bytes()


def return_freed_memory(at_least=FREED_HEAP_BYTES) -> bool:
    """Hand the memory that was freed but that the C library keeps for later back to the system (glibc malloc_trim),
    when it holds at_least [bytes] of it; True when some went back. Elsewhere (musl, macOS, Windows, no such call)
    nothing happens. Never raises."""
    library = _glibc()
    if library is None:
        return False
    try:
        if library.held is not None and library.held().fordblks < at_least:
            return False
        return bool(library.trim(0))
    except Exception:   # never raises (module contract)
        return False


# cgroup v2 (unified) then v1 memory controller files of the process's cgroup root view: (limit, usage)
_CGROUP_FILES = (('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.stat',
                  'inactive_file'),
                 ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes',
                  '/sys/fs/cgroup/memory/memory.stat', 'total_inactive_file'))
_CGROUP_UNLIMITED = 1 << 60   # v1 writes ~2^63 (page-rounded) for no limit


# ---- helpers ----
class _HeapCounts(ctypes.Structure):
    """glibc struct mallinfo2; fordblks: free bytes the heap holds."""
    _fields_ = [(name, ctypes.c_size_t) for name in ('arena', 'ordblks', 'smblks', 'hblks', 'hblkhd', 'usmblks',
                                                     'fsmblks', 'uordblks', 'fordblks', 'keepcost')]


class _Glibc(NamedTuple):
    trim: object   # malloc_trim(pad) -> 1 when memory went back
    held: object   # mallinfo2() -> _HeapCounts; None before glibc 2.33


@functools.lru_cache(maxsize=1)
def _glibc():
    """The heap calls of the C library this process runs on; None where it is not glibc."""
    if not sys.platform.startswith('linux'):
        return None
    try:
        if not os.confstr('CS_GNU_LIBC_VERSION'):   # ValueError / OSError: another C library (musl)
            return None
        library = ctypes.CDLL(None)
        trim = library.malloc_trim
        trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int
        held = getattr(library, 'mallinfo2', None)
        if held is not None:
            held.argtypes, held.restype = [], _HeapCounts
        return _Glibc(trim, held)
    except Exception:   # never raises (module contract)
        return None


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


def _process_status_bytes():
    """(VmRSS, VmHWM) of /proc/self/status [bytes], None each off Linux."""
    values = {}
    try:
        with open('/proc/self/status', encoding='ascii', errors='replace') as handle:
            for line in handle:
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    values[line[:5]] = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None, None
    return values.get('VmRSS'), values.get('VmHWM')


def _largest_resident_bytes():
    """ru_maxrss of this process [bytes] (Linux reports KiB, macOS bytes), None without the resource module."""
    try:
        import resource
    except ImportError:   # Windows
        return None
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == 'darwin' else peak * 1024


@functools.lru_cache(maxsize=1)
def _windows_process_reader():
    """Callable -> (working set, peak working set) [bytes] of this process (psapi GetProcessMemoryInfo; None when the
    call fails), None off Windows or when it cannot be set up."""
    if sys.platform != 'win32':
        return None
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    try:
        kernel32 = ctypes.WinDLL('kernel32')   # own instances: the argtypes below do not touch ctypes.windll
        psapi = ctypes.WinDLL('psapi')
    except OSError:
        return None
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    process = kernel32.GetCurrentProcess()

    def read():
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            return None
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    return read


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
