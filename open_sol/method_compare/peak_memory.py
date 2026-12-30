"""Peak memory of this process, standard library only (the child loads this file before it imports any open_sol). A
stand-in for `core.host_memory.PeakMemory`, with the same record: delete it once that one is there, and let
`child.OWN_MEMORY_MODULE` name it."""
import ctypes
import functools
import sys

PEAK_RESET, PEAK_RAISED, PEAK_BOUND, PEAK_PROCESS = ('reset', 'raised', 'bound', 'process')


class PeakMemory:
    """Peak memory (resident set) from the start on: record() -> {'baseline_bytes' at the start, 'peak_bytes',
    'method'}, None where nothing is known. method: 'reset' the system's mark was set back at the start (exact),
    'raised' above every earlier peak (exact), 'bound' at most this, 'process' only the peak of the process."""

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

    def record(self):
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
    reader = _windows_process_reader()
    if reader is not None:
        return reader() or (None, None)
    values = {}
    try:
        with open('/proc/self/status', encoding='ascii', errors='replace') as handle:
            for line in handle:
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    values[line[:5]] = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return values.get('VmRSS'), values.get('VmHWM', _largest_resident_bytes())


def _largest_resident_bytes():
    try:
        import resource
    except ImportError:   # Windows
        return None
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == 'darwin' else peak * 1024


@functools.lru_cache(maxsize=1)
def _windows_process_reader():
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
        kernel32, psapi = ctypes.WinDLL('kernel32'), ctypes.WinDLL('psapi')
    except OSError:
        return None
    kernel32.GetCurrentProcess.argtypes, kernel32.GetCurrentProcess.restype = [], wintypes.HANDLE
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
