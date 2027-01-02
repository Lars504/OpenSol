"""What a run ran on: the processor, the graphics card, the threads and the versions of the libraries it used (the
'machine' of core.run_times). Standard library and gpu_memory only; imports nothing the run did not."""
import ctypes
import functools
import os
import platform
import sys

THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS')
LIBRARIES = ('numpy', 'scipy', 'numba', 'cupy', 'nvmath', 'pydiso', 'mumps', 'gmsh', 'open_sol')


def machine_record(backend) -> dict:
    """{cpu, gpu (None on the cpu backend), threads, versions {python, library: version of the loaded ones}}."""
    versions = {'python': platform.python_version()}
    for name in LIBRARIES:
        version = getattr(sys.modules.get(name), '__version__', None)
        if version is not None:
            versions[name] = str(version)
    return {'cpu': cpu_model(), 'gpu': _gpu_name() if backend == 'gpu' else None, 'threads': thread_limit(),
            'versions': versions}


def thread_limit() -> int:
    """Threads a library may start: the smallest limit the environment sets, else the processors this process may use."""
    limits = [int(text) for text in (os.environ.get(name, '') for name in THREAD_VARIABLES) if text.isdecimal()]
    limits = [limit for limit in limits if limit > 0]
    if limits:
        return min(limits)
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


@functools.lru_cache(maxsize=1)
def physical_cores() -> int:
    """Processor cores this process may use, two threads of one core counted once; the processors where the system does
    not tell them apart."""
    usable = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    try:
        cores = (_windows_cores if sys.platform == 'win32' else _mac_cores if sys.platform == 'darwin'
                 else _linux_cores)()
    except (OSError, ValueError, AttributeError):
        cores = 0
    return max(1, min(cores or usable, usable))


def _linux_cores() -> int:
    """Different cores among the processors this process may use."""
    cores = set()
    for processor in os.sched_getaffinity(0):
        with open(f'/sys/devices/system/cpu/cpu{processor}/topology/thread_siblings_list', encoding='ascii') as handle:
            cores.add(handle.read().strip())
    return len(cores)


def _mac_cores() -> int:
    size, count = ctypes.c_size_t(ctypes.sizeof(ctypes.c_int)), ctypes.c_int()
    failed = ctypes.CDLL(None).sysctlbyname(b'hw.physicalcpu', ctypes.byref(count), ctypes.byref(size), None, 0)
    return 0 if failed else count.value


class _ProcessorInformation(ctypes.Structure):
    """SYSTEM_LOGICAL_PROCESSOR_INFORMATION; relationship 0: a core."""
    _fields_ = [('mask', ctypes.c_size_t), ('relationship', ctypes.c_uint32), ('details', ctypes.c_uint64 * 2)]


def _windows_cores() -> int:
    size = ctypes.c_uint32(0)
    ask = ctypes.WinDLL('kernel32').GetLogicalProcessorInformation
    ask(None, ctypes.byref(size))   # the size it needs
    entries = (_ProcessorInformation * (size.value // ctypes.sizeof(_ProcessorInformation)))()
    if not ask(ctypes.byref(entries), ctypes.byref(size)):
        return 0
    return sum(entry.relationship == 0 for entry in entries)


@functools.lru_cache(maxsize=1)
def cpu_model() -> str:
    """Model name of the processor (/proc/cpuinfo, the Windows registry, else platform)."""
    try:
        with open('/proc/cpuinfo', encoding='utf-8', errors='replace') as handle:
            for line in handle:
                if line.lower().startswith(('model name', 'hardware', 'cpu model')):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return _windows_cpu_model() or platform.processor() or platform.machine() or 'unknown'


def _windows_cpu_model():
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return str(winreg.QueryValueEx(key, 'ProcessorNameString')[0]).strip()
    except OSError:
        return None


def _gpu_name():
    from .gpu_memory import budget_device_info
    try:
        return budget_device_info().name
    except Exception:   # a run that failed for want of a graphics card still has a record
        return None
