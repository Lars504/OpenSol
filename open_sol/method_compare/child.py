"""One case of a comparison in a process of its own: `python child.py CASE.json` runs the model of the case several
times and writes RESULT.json beside it after every run. Started as a file, never imported by the runner: which open_sol
computes is the folder the case names ('code_folder'), so another checkout runs under the same measurement."""
# Only the standard library at module level, and nothing of this package by name: sys.path[0] of a script is its own
# folder, whose module names (report, runner, ...) must not shadow anything.
import contextlib
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

CASE_FILE, RESULT_FILE = 'case.json', 'result.json'
OWN_MEMORY_MODULE = Path(__file__).resolve().parents[1] / 'core' / 'host_memory.py'
_PARENT_POLL_SECONDS = 1.0


def main(argv) -> int:
    case_path = Path(argv[0]).resolve()
    case = json.loads(case_path.read_text(encoding='utf-8'))
    end_with_parent(case['parent_pid'])
    sys.path[0] = case['code_folder']
    os.environ['OPEN_SOL_MESH_CACHE'] = ''   # every run meshes for itself
    result = {'status': 'running', 'runs': [], 'reason': '', 'code': None}
    peak_memory = _own_memory()

    def write():
        partial = case_path.with_name(RESULT_FILE + '.partial')
        partial.write_text(json.dumps(result), encoding='utf-8')
        os.replace(partial, case_path.with_name(RESULT_FILE))
    try:
        for index in range(int(case['runs'])):
            memory = peak_memory()   # of the first run: from the start of the program on
            result['runs'].append({**_one_run(case, case_path.parent, index, result), 'memory': memory.record()})
            write()
            if result['runs'][-1]['status'] != 'completed':   # it would fail again
                break
        result['status'] = 'done'
    except MemoryError as error:
        result.update(status='out_of_memory', reason=f'out of memory: {error}')
    except BaseException as error:   # recorded: the runner reads the file
        result.update(status='error', reason=f'{type(error).__name__}: {error}',
                      traceback=traceback.format_exc(limit=12))
        traceback.print_exc()
    write()
    return 0 if result['status'] == 'done' else 1


def _one_run(case, folder, index, result) -> dict:
    """One api.run into run_<n>; the first one keeps its arrays, for the comparison of the results, and checks its
    linear solves."""
    started, cpu_started = time.perf_counter(), time.process_time()
    import open_sol
    from open_sol import api
    result['code'] = {'folder': str(Path(open_sol.__file__).resolve().parent.parent), 'version': open_sol.__version__}
    if Path(result['code']['folder']) != Path(case['code_folder']).resolve():
        raise RuntimeError(f"open_sol was imported from {result['code']['folder']}, not from {case['code_folder']}")
    options = {} if case.get('timing', 'basic') == 'basic' else {'timing': case['timing']}
    out_dir = folder / f'run_{index + 1}'
    spec = api.load(case['model'])
    spec.source_folder = case['source_folder']   # where the files the model names are, not this folder
    with _checked_solves(index == 0) as residuals:
        results = api.run(spec, out_dir=out_dir, backend=case['backend'], save_arrays=index == 0,
                          raise_on_failure=False, **options)
    try:
        status = results.status
    finally:
        results.close()
    return {'folder': out_dir.name, 'status': status, 'cold': index == 0,
            'process_seconds': time.perf_counter() - started, 'cpu_seconds': time.process_time() - cpu_started,
            'residuals': residuals}


def _checked_solves(wanted):
    """The first run also takes the true residual of its linear solves -> {step: {'last', 'largest', 'solves'}}."""
    try:
        from open_sol.solvers.residual_check import collecting
    except ImportError:   # an older version: not known
        wanted = False
    return collecting() if wanted else contextlib.nullcontext({})


def _own_memory():
    """The PeakMemory class of this checkout, whichever open_sol runs."""
    spec = importlib.util.spec_from_file_location('_open_sol_peak_memory', OWN_MEMORY_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PeakMemory


def end_with_parent(parent_pid) -> None:
    """End this process, and what it started, as soon as the runner is gone (killed: it could not stop its child)."""
    threading.Thread(target=_wait_and_end, args=(int(parent_pid),), daemon=True, name='parent watch').start()


def _wait_and_end(parent_pid) -> None:
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL('kernel32')
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        handle = kernel32.OpenProcess(0x00100000, False, parent_pid)   # SYNCHRONIZE
        if handle:
            kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        os._exit(1)
    import signal
    while os.getppid() == parent_pid:
        time.sleep(_PARENT_POLL_SECONDS)
    if os.getpgrp() == os.getpid():
        os.killpg(os.getpid(), signal.SIGKILL)
    os._exit(1)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
