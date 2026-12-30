"""What a run ran on: the processor, the graphics card, the threads and the versions of the libraries it used (the
'machine' of core.run_times). Standard library and gpu_memory only; imports nothing the run did not."""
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
