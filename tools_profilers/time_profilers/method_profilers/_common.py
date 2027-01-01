"""Shared parts of the profiler_<method>.py scripts: Report (rows printed and saved one by one, with the machine
record), timed / timed_repeats (warm-up apart, device synchronised), peak_device_bytes, error measures and
argument_parser.

A complete script (run_all_methods.py finds every profiler_*.py of this folder by itself):

    '''Eigenvalues of the 1D Laplacian: float32 (new) against float64 (present); reference: the closed form.'''
    import numpy as np

    from _common import Report, argument_parser, max_relative_error, peak_device_bytes, timed_repeats

    COLUMNS = (('unknowns', ''), ('method', ''), ('error', 'max relative'), ('seconds', 's'), ('warm_up', 's'),
               ('speed_up', 'x'), ('device_peak', 'bytes'))


    def main(argv=None):
        options = argument_parser(__doc__).parse_args(argv)   # first: it checks the backend
        from open_sol.core.backend import array_module        # open_sol only inside functions
        xp = array_module(options.backend)
        report = Report('laplacian_eigenvalues', COLUMNS, options)
        for n in (100,) if options.quick else (100, 400, 1600):
            exact = 2.0 - 2.0 * np.cos(np.pi * np.arange(1, n + 1) / (n + 1))
            host_matrix = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
            present_seconds = None
            for method, dtype in (('float64 (present)', np.float64), ('float32 (new)', np.float32)):
                matrix = xp.asarray(host_matrix, dtype=dtype)   # inputs are made before the timer

                def solve():
                    return xp.linalg.eigvalsh(matrix)
                timing = timed_repeats(solve, options.repeat, options.backend)
                if present_seconds is None:
                    present_seconds = timing.seconds
                report.add({'unknowns': n, 'method': method, 'error': max_relative_error(timing.result, exact),
                            'seconds': timing.seconds, 'warm_up': timing.warm_up_seconds,
                            'speed_up': present_seconds / timing.seconds,
                            'device_peak': peak_device_bytes(solve, options.backend)})
        report.note('The float32 error grows with the condition number, ~n^2.')
        report.finish()


    if __name__ == '__main__':
        main()
"""
# Module level: no open_sol (run_all_methods loads this file and must start without it).
# Every table shows accuracy beside speed: Report refuses columns without an error and without seconds, since a fast
# method says nothing until its error is known.
# Timing: the first call (library loading, kernel compilation, FFT plans) is the warm-up, kept apart; seconds is the
# best of the warm repeats, as every disturbance only adds time. Clocks are read through clock(), which waits
# for the device first.
import argparse
import functools
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]   # method_profilers -> time_profilers -> tools_profilers -> repository
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

import tools_profilers  # noqa: E402,F401 (turns open_sol's gmsh disk cache off)

OUT_ROOT = HERE / 'out'
BACKENDS = ('gpu', 'cpu')
DEFAULT_REPEAT = 3              # warm repeats without --repeat (--quick: 1)
REPORT_MARKER = 'report folder: '   # printed line that run_all_methods reads
JSON_NAME, MARKDOWN_NAME = 'report.json', 'report.md'
MIN_COLUMN_WIDTH = 9
GIT_TIMEOUT = 20.0              # seconds
MIN_WARM_SECONDS = 0.5          # a short function is called more often, until its warm calls sum to this ..
MAX_REPEATS = 50                # .. and at most so often
MIB = 2 ** 20


def _check_backend(backend) -> None:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)}, got {backend!r}")


# ---- command line ----

def add_common_arguments(parser) -> None:
    """--backend, --quick, --repeat, --out: the options of every script and of run_all_methods."""
    parser.add_argument('--backend', choices=BACKENDS, default='gpu',
                        help='default gpu; without a usable GPU the script stops, it never changes to the cpu itself')
    parser.add_argument('--quick', action='store_true', help='small sizes and one warm repeat')
    parser.add_argument('--repeat', type=int, default=None,
                        help=f'warm repeats per timing, the best counts (default {DEFAULT_REPEAT}, with --quick 1)')
    parser.add_argument('--out', type=lambda text: Path(text).resolve(), default=OUT_ROOT,
                        help='folder of the reports (default out/ beside the scripts)')


class _MethodParser(argparse.ArgumentParser):
    """ArgumentParser whose parse_args also fills repeat and makes the backend ready, or stops with the reason."""

    def parse_args(self, args=None, namespace=None):
        options = super().parse_args(args, namespace)
        if options.repeat is None:
            options.repeat = 1 if options.quick else DEFAULT_REPEAT
        if options.repeat < 1:
            self.error(f'--repeat must be at least 1, got {options.repeat}')
        if options.backend == 'gpu':
            self._prepare_gpu()
        return options

    def _prepare_gpu(self) -> None:
        from open_sol.core import gpu_memory
        from open_sol.core.backend import BackendUnavailable, array_module, gpu_available
        try:
            array_module('gpu')
        except BackendUnavailable as error:
            self.error(f'--backend gpu: {error}')
        if not gpu_available():
            self.error('--backend gpu: cupy is installed but no CUDA device answers; use --backend cpu')
        gpu_memory.set_budget()   # as api.run: too large a case raises instead of spilling into shared memory


def argument_parser(description) -> argparse.ArgumentParser:
    """Parser with --backend gpu|cpu (default gpu), --quick, --repeat and --out; a script adds its own options.
    parse_args stops with an error when the chosen backend is not usable."""
    parser = _MethodParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    return parser


# ---- time and memory ----

def clock(backend) -> float:
    """perf_counter, on 'gpu' after the device has finished its queued work."""
    if backend == 'gpu':
        from open_sol.core.backend import synchronize
        synchronize('gpu')
    return time.perf_counter()


@dataclass(frozen=True, eq=False)
class Timing:
    """Result of the last call, seconds of the best warm call, of the warm-up call and of every warm call."""
    result: object
    seconds: float
    warm_up_seconds: float
    all_seconds: tuple


def timed_repeats(function, repeat, backend) -> Timing:
    """Timing of function(): one warm-up call, then at least `repeat` warm calls, more while they sum to less than
    MIN_WARM_SECONDS (at most MAX_REPEATS). Every call must do the same work: state it keeps (a factor, a cache) is
    cleared inside the function or measured on purpose. On 'gpu' the device is synchronised at every clock reading."""
    _check_backend(backend)
    if repeat < 1:
        raise ValueError(f'repeat must be at least 1, got {repeat}')
    seconds = []   # the first is the warm-up
    while len(seconds) <= repeat or (len(seconds) <= MAX_REPEATS and sum(seconds[1:]) < MIN_WARM_SECONDS):
        result = None   # the arrays of the call before are free, as in a first call
        if len(seconds) <= repeat:   # not in the extra repeats of a short function: a collect takes longer than it
            gc.collect()
        started = clock(backend)
        result = function()
        seconds.append(clock(backend) - started)
    return Timing(result, min(seconds[1:]), seconds[0], tuple(seconds[1:]))


def timed(function, repeat, backend) -> tuple:
    """(result, best warm seconds) of function(); timed_repeats also gives the warm-up."""
    timing = timed_repeats(function, repeat, backend)
    return timing.result, timing.seconds


def peak_device_bytes(function, backend='gpu'):
    """High water of the cupy pool during one more call of function() above the arrays alive before it [bytes];
    None on 'cpu'. Not seen: device memory outside the pool (cuDSS factors). Never call it
    inside a timed function: it empties the pool."""
    _check_backend(backend)
    if backend == 'cpu':
        return None
    from open_sol.core import gpu_memory
    from open_sol.core.backend import array_module
    array_module('gpu')   # raises without cupy, where the pool readings below would be 0
    gpu_memory.release_all()
    live_before = gpu_memory.pool_used_bytes()
    function()
    return max(gpu_memory.pool_high_water_bytes() - live_before, 0)


# ---- errors ----

def _host_pair(values, reference):
    """Both as host arrays of at least float64, of one shape (no broadcast: it would hide a missing entry)."""
    from open_sol.core.backend import to_host
    values, reference = np.asarray(to_host(values)), np.asarray(to_host(reference))
    if values.shape != reference.shape:
        raise ValueError(f'values of shape {values.shape} against a reference of shape {reference.shape}')
    if values.size == 0:
        raise ValueError('no values to compare')
    dtype = np.result_type(values.dtype, reference.dtype, np.float64)
    return values.astype(dtype, copy=False), reference.astype(dtype, copy=False)


def relative_error(values, reference) -> float:
    """||values - reference|| / ||reference|| (2-norm over all entries) of numpy / cupy arrays: for fields."""
    values, reference = _host_pair(values, reference)
    norm = float(np.linalg.norm(reference.ravel()))
    if norm == 0.0:
        raise ValueError('relative_error: the reference is zero')
    return float(np.linalg.norm((values - reference).ravel())) / norm


def max_relative_error(values, reference, scale=None) -> float:
    """Largest |values - reference| / |reference| over the entries: for frequencies, efficiencies, coefficients. scale:
    divide by this number instead (entries that are zero in the reference, such as a band at the zone centre)."""
    values, reference = _host_pair(values, reference)
    if scale is None:
        divisor = np.abs(reference)
        if not divisor.all():
            raise ValueError('max_relative_error: the reference has zero entries; pass scale')
    else:
        divisor = float(scale)
        if not divisor > 0.0:
            raise ValueError(f'max_relative_error: scale must be positive, got {scale}')
    return float(np.max(np.abs(values - reference) / divisor))


# ---- report ----

def _git_state() -> dict:
    """{'commit': hash or None (no git, no repository), 'modified': tracked files differ from it, None if unknown}."""
    def git(*arguments):
        return subprocess.run(['git', *arguments], cwd=REPOSITORY, capture_output=True, text=True, check=True,
                              timeout=GIT_TIMEOUT).stdout.strip()
    try:
        return {'commit': git('rev-parse', 'HEAD'),
                'modified': bool(git('status', '--porcelain', '--untracked-files=no'))}
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'modified': None}


@functools.lru_cache(maxsize=None)
def machine_record(backend) -> dict:
    """The record of open_sol.core.machine (processor, graphics card, threads) with the versions of the libraries of the
    backend, the state of the git checkout and the memory of the card. One dict per process: do not change it."""
    from open_sol import __version__
    from open_sol.core import machine
    from open_sol.core.time_profile import library_versions
    record = machine.machine_record(backend)
    record['versions'].update(library_versions(backend), open_sol=__version__)
    record['git'] = _git_state()
    record['gpu_bytes'] = None
    if backend == 'gpu':
        from open_sol.core.gpu_memory import device_info
        record['gpu_bytes'] = device_info().total_bytes
    return record


def _plain(value):
    """A numpy or cupy number or array as Python values, anything else unchanged."""
    return value.tolist() if hasattr(value, 'tolist') else value


def _plain_or_text(value):
    """json.dumps default."""
    plain = _plain(value)
    return str(plain) if plain is value else plain


def _git_text(git) -> str:
    if git['commit'] is None:
        return 'git commit unknown'
    return f"git commit {git['commit'][:12]}" + (' with uncommitted changes' if git['modified'] else '')


def _write(path, text) -> None:
    """Replace the file in one step: a process killed while writing leaves the previous rows whole."""
    fresh = path.with_name(path.name + '.partial')
    fresh.write_text(text, encoding='utf-8')
    os.replace(fresh, path)


@dataclass(frozen=True)
class _Column:
    name: str
    unit: str = ''         # 's' seconds, 'bytes' (shown in MiB, saved in bytes), else as text
    number_format: str = ''

    def header(self) -> str:
        unit = 'MiB' if self.unit == 'bytes' else self.unit
        return f'{self.name} [{unit}]' if unit else self.name

    def cell(self, value) -> str:
        if value is None:
            return '-'
        if self.unit == 'bytes':
            return format(value / MIB, self.number_format or '.4g')
        if isinstance(value, (float, complex)):
            return format(value, self.number_format or ('.2e' if 'error' in self.name else '.4g'))
        return str(value)


class Report:
    """One table of a profiler, printed and saved row by row to <out>/<name>/<date>/report.json and report.md.

    name: folder name, one per table of a script. columns: (name, unit) or (name, unit, format spec) each; one with
    unit 's' and one with 'error' in its name are required. options: what argument_parser().parse_args() returned (out
    folder, backend and settings of the record); None: the default folder, the GPU recorded where there is one."""

    def __init__(self, name, columns, options=None):
        self.name = name
        self.columns = tuple(_Column(*((column,) if isinstance(column, str) else column)) for column in columns)
        self._names = [column.name for column in self.columns]
        if len(set(self._names)) != len(self._names):
            raise ValueError(f'report {name}: a column name occurs twice in {self._names}')
        if not any(column.unit == 's' for column in self.columns) or not any('error' in key for key in self._names):
            raise ValueError(f"report {name}: needs a column of unit 's' and one with 'error' in its name, got "
                             f'{[column.header() for column in self.columns]}')
        self.rows, self.notes = [], []
        self.settings = {} if options is None else {key: value if isinstance(value, (bool, int, float)) else str(value)
                                                    for key, value in vars(options).items()}
        if options is None:
            from open_sol.core.backend import default_backend_name
            self.machine = machine_record(default_backend_name())
        else:
            self.machine = machine_record(options.backend)
        self.started = time.strftime('%Y-%m-%d %H:%M:%S')
        self.finished = None
        self.folder = ((OUT_ROOT if options is None else options.out) / name / time.strftime('%Y-%m-%d_%H%M%S'))
        self.folder.mkdir(parents=True)   # raises when a report of this name was made in the same second
        self._widths = [max(len(column.header()), MIN_COLUMN_WIDTH) for column in self.columns]
        self._save()
        print(f'\n===== {name} =====\n{self._machine_text()}\n{REPORT_MARKER}{self.folder}', flush=True)
        self._print_cells([column.header() for column in self.columns])

    def add(self, row) -> None:
        """Print and save one row {column name: value}: every column named, None for what was not measured."""
        if set(row) != set(self._names):
            raise ValueError(f'report {self.name}: row without {sorted(set(self._names) - set(row))}, with unknown '
                             f'{sorted(set(row) - set(self._names))}')
        row = {key: _plain(row[key]) for key in self._names}
        cells = self._cells(row)   # before the row is kept: a value that cannot be shown raises here
        self.rows.append(row)
        self._save()
        self._print_cells(cells)

    def note(self, text) -> None:
        """Print and save one sentence below the table (what the reference is, what the numbers say)."""
        self.notes.append(str(text))
        self._save()
        print(f'note: {text}', flush=True)

    def finish(self) -> None:
        """Mark the table complete: without this call the saved report says that the run stopped early."""
        if not self.rows:
            raise ValueError(f'report {self.name}: finished without a row')
        self.finished = time.strftime('%Y-%m-%d %H:%M:%S')
        self._save()
        print(f'{self.name}: {len(self.rows)} rows, {self.folder / MARKDOWN_NAME}', flush=True)

    def _cells(self, row) -> list:
        return [column.cell(row[column.name]) for column in self.columns]

    def _print_cells(self, cells) -> None:
        self._widths = [max(width, len(cell)) for width, cell in zip(self._widths, cells)]
        print('  '.join(cell.ljust(width) for cell, width in zip(cells, self._widths)).rstrip(), flush=True)

    def _machine_text(self) -> str:
        machine = self.machine
        card = f", {machine['gpu']} ({machine['gpu_bytes'] / 2 ** 30:.1f} GiB)" if machine['gpu'] else ''
        versions = ', '.join(f'{name} {version}' for name, version in machine['versions'].items() if version)
        return f"{machine['cpu']}{card}, {machine['threads']} threads; {versions}; {_git_text(machine['git'])}"

    def _save(self) -> None:
        record = {'name': self.name, 'started': self.started, 'finished': self.finished, 'settings': self.settings,
                  'machine': self.machine, 'columns': [{'name': column.name, 'unit': column.unit}
                                                       for column in self.columns],
                  'rows': self.rows, 'notes': self.notes}
        _write(self.folder / JSON_NAME, json.dumps(record, indent=1, default=_plain_or_text))
        _write(self.folder / MARKDOWN_NAME, self._markdown())

    def _markdown(self) -> str:
        def line(cells):
            return '| ' + ' | '.join(cell.replace('|', '\\|') for cell in cells) + ' |'
        state = f'finished {self.finished}' if self.finished else 'not finished: running, or stopped before the end'
        settings = ', '.join(f'{key} {value}' for key, value in self.settings.items())
        lines = [f'# {self.name}', '', f'Started {self.started}, {state}.', '', self._machine_text(), '']
        if settings:
            lines += [f'Settings: {settings}', '']
        lines += [line([column.header() for column in self.columns]), '|' + '---|' * len(self.columns)]
        lines += [line(self._cells(row)) for row in self.rows]
        if self.notes:
            lines += [''] + [f'- {note}' for note in self.notes]
        return '\n'.join(lines) + '\n'
