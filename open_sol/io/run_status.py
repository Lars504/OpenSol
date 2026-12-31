"""The status file of a run under way (running.json in its folder): what a run leaves behind that the system stopped.

`RunStatus` writes it at the start of a run and at each new stage; save_results and the fallback report delete it once
summary.json is there. `read_run_status` / `run_status_lines` say of a folder with one whether the run still goes on, or
in which stage it ended without a report."""
import ctypes
import os
import platform
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from ..core import host_memory
from .results_io import RUNNING_FILE, SUMMARY_FILE, read_json, write_json

RUNNING, ENDED, UNKNOWN = 'running', 'ended without a report', 'unknown'   # states of read_run_status
_LOG_LINES, _LOG_LINE_CHARS, _SHOWN_CHARS = 5, 300, 150
_LOG_PERIOD = 1.0          # s at least between two writes that only a log line or a percentage asks for
_PERCENT_STEP = 10.0


class RunStatus:
    """Writer of <directory>/running.json. A write that fails is told once through warn(text) and ends the writing,
    never the run; the stages come from any thread."""

    def __init__(self, directory, title, model_file, max_wall_time=None, warn=None):
        self._path = Path(directory) / RUNNING_FILE
        self._lock = threading.Lock()
        self._warn = warn
        self._written = 0.0
        self._record = {
            'status': RUNNING, 'model': {'title': title, 'file': model_file},
            'process': {'id': os.getpid(), 'computer': platform.node(), 'started': process_marker(os.getpid())},
            'started': _now_text(), 'max_wall_time': max_wall_time, 'stage': 'start', 'stage_percent': None,
            'updated': None, 'available_host_bytes': host_memory.available_bytes(), 'memory_estimate': None, 'log': []}
        self._write()

    def stage(self, name, percent=None):
        """The run is in stage `name` now, `percent` of it done (None: not known)."""
        with self._lock:
            new, last = name != self._record['stage'], self._record['stage_percent']
            if not new and (percent is None or percent - (last or 0.0) < _PERCENT_STEP
                            or time.monotonic() - self._written < _LOG_PERIOD):
                return
            self._record.update(stage=name, stage_percent=percent)
        self._write()

    def log(self, level, message):
        """Keep the last log lines (info lines tell what a solver is about to do)."""
        text = f'[{level}] {message}'
        with self._lock:
            kept = [*self._record['log'], text if len(text) <= _LOG_LINE_CHARS else f'{text[:_LOG_LINE_CHARS]} ...']
            self._record['log'] = kept[-_LOG_LINES:]
            wait = time.monotonic() - self._written < _LOG_PERIOD
        if not wait:
            self._write()

    def memory_estimate(self, host_bytes, device_bytes, device_budget):
        """What the build expects to need [bytes], with the memory that is free just before."""
        with self._lock:
            self._record.update(available_host_bytes=host_memory.available_bytes(), memory_estimate={
                'host_bytes': host_bytes, 'gpu_bytes': device_bytes, 'gpu_budget_bytes': device_budget})
        self._write()

    def ended(self, message, memory_shortage=None):
        """The run ends with an exception that leaves no report, while this process may live on; memory_shortage: the
        record of a MemoryShortage when too little memory is the reason."""
        with self._lock:
            self._record.update(status=ENDED, message=message, memory_shortage=memory_shortage)
        self._write()

    def _write(self):
        with self._lock:
            if self._path is None:
                return
            self._record['updated'], self._written = _now_text(), time.monotonic()
            try:
                write_json(self._path, self._record)
                return
            except Exception as exc:
                self._path, text = None, f'{RUNNING_FILE} not written: {type(exc).__name__}: {exc}'
        if self._warn is not None:
            self._warn(text)


def read_run_status(directory) -> dict | None:
    """The record of running.json with 'state' RUNNING, ENDED or UNKNOWN (the run started on another computer) and
    'earlier_results' (summary.json of an earlier run is in the folder); None without the file."""
    path = Path(directory) / RUNNING_FILE
    if not path.is_file():
        return None
    record = read_json(path)
    process = record.get('process') or {}
    if record.get('status') == ENDED:
        state = ENDED
    elif process.get('computer') != platform.node():
        state = UNKNOWN
    else:
        state = RUNNING if process.get('id') and process_marker(process['id']) == process.get('started') else ENDED
    return {**record, 'state': state, 'earlier_results': (Path(directory) / SUMMARY_FILE).is_file()}


def run_status_lines(record, log=True) -> list:
    """Readable lines of read_run_status's record; the first says whether the run goes on; log: its last log lines
    too, cut short."""
    from ..core.gpu_memory import format_bytes
    process, estimate = record.get('process') or {}, record.get('memory_estimate') or {}
    stage = f"'{record.get('stage')}'"
    if record.get('stage_percent') is not None:
        stage += f" ({record['stage_percent']:.0f} % done)"
    where = f"process {process.get('id')} on {process.get('computer')}, started {record.get('started')}"
    if record['state'] == RUNNING:
        lines = [f'status still running: {stage} ({where}; last sign {record.get("updated")})']
    elif record['state'] == UNKNOWN:
        lines = [f'status not known: the run started on another computer ({where}); at its last sign, '
                 f"{record.get('updated')}, it was in {stage}"]
    else:
        lines = [f'status ended without a report during {stage} ({where}; last sign {record.get("updated")})']
        lines.append(record['message'] if record.get('message') else
                     'the program was stopped from outside and could not write why; the system does so when the memory '
                     'runs out')
    memory = []
    if estimate.get('host_bytes') is not None:
        memory.append(f"estimated memory {format_bytes(estimate['host_bytes'])}")
    if record.get('available_host_bytes') is not None:
        memory.append(f"available {'then' if memory else 'memory at the start'} "
                      f"{format_bytes(record['available_host_bytes'])}")
    if estimate.get('gpu_bytes'):
        memory.append(f"graphics card: estimated {format_bytes(estimate['gpu_bytes'])}"
                      + (f" of {format_bytes(estimate['gpu_budget_bytes'])}" if estimate.get('gpu_budget_bytes')
                         else ''))
    if memory:
        lines.append(', '.join(memory))
    if record['earlier_results']:
        lines.append('the results in this folder are those of an EARLIER run')
    if log:
        lines.extend(f"log: {text if len(text) <= _SHOWN_CHARS else f'{text[:_SHOWN_CHARS]} ...'}"
                     for text in record.get('log') or ())
    return lines


def process_marker(pid) -> str | None:
    """Text that names the running process `pid` of this computer (its start time, where the system tells: another
    process that gets the number later has another one); None when no such process runs."""
    if sys.platform == 'win32':
        return _windows_marker(pid)
    try:
        with open(f'/proc/{int(pid)}/stat', encoding='utf-8', errors='replace') as handle:
            fields = handle.read().rpartition(')')[2].split()   # after the program name: state, parent, ...
        with open('/proc/sys/kernel/random/boot_id', encoding='ascii') as handle:
            boot = handle.read().strip()
        return None if fields[0] in 'ZX' else f'{boot} {fields[19]}'
    except (OSError, IndexError):
        pass
    if os.path.isdir('/proc/self'):   # Linux: no such process
        return None
    try:   # macOS and others: the number only
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return None
    except PermissionError:   # another user's process
        pass
    return 'alive'


def _windows_marker(pid):
    """process_marker on Windows (os.kill would end the process there)."""
    from ctypes import wintypes
    query_limited_information, still_active = 0x1000, 259
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(query_limited_information, False, int(pid))
    if not handle:
        return None
    try:
        code, times = wintypes.DWORD(), [wintypes.FILETIME() for _ in range(4)]
        if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != still_active:
            return None
        if not kernel.GetProcessTimes(handle, *map(ctypes.byref, times)):
            return 'alive'
        return str((times[0].dwHighDateTime << 32) + times[0].dwLowDateTime)
    finally:
        kernel.CloseHandle(handle)


def _now_text():
    return datetime.now().astimezone().isoformat(timespec='seconds')
