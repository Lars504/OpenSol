"""Peak searches from a script: find_peak (the extremum of a derived value of a model over one parameter, its linewidth
and Q, in few runs: a sweep with SweepSpec.peak_value) and find_function_peak (the same for any Python function). A search
without a clear peak raises PeakError."""
import math

from ..model.peak_search import PEAK_START_VALUES, PeakError, PeakSearch
from ..model.schema import get_registry, short_repr
from ..model.spec import SweepSpec
from .common import _as_spec
from .run_pipeline import run


def find_peak(spec, parameter, value, start, kind='max', shape='line', tolerance=0.01, max_runs=20, reuse_build=None,
              out_dir=None, backend=None, progress=None) -> dict:
    """Where derived value `value` of a model is largest (kind 'min': smallest) over `parameter` inside the range of
    `start`: (lower, upper), or the list of at least 5 (shape 'smooth': 3) values to begin with. shape 'line': a
    Lorentzian or Fano line on a straight background; 'smooth': any single hump (SweepSpec.peak_shape).

    Returns the peak of summary.json sweep {position, height, center, fwhm, q = |center| / fwhm, last_change, misfit,
    line, kind, shape, runs} with 'samples' {parameter: [..], value: [..]} (in run order) and 'builds'. PeakError (a
    ValueError) when there is none in the range, it lies at its edge, two lines overlap, or it is not settled after
    max_runs further runs. tolerance: share of the linewidth within which two fits must agree.
    reuse_build: None = one build for all runs where the parameter allows it (SweepSpec.reuse_build), else True / False.
    The sweep, estimation, refinement levels and parameter study of the model are left out. out_dir, backend, progress:
    as run(); blocking, on this thread."""
    spec = _as_spec(spec)
    spec.study.estimation = spec.study.adaptation = spec.study.parameter_study = None
    spec.study.sweep = SweepSpec(parameter, _start_values(start, shape), keep_fields=False, peak_value=value,
                                 peak_kind=kind, peak_shape=shape, peak_tolerance=tolerance, peak_runs=max_runs)
    if value not in [derived.name for derived in spec.derived_values]:
        raise ValueError(f'{value!r} is no derived value of the model; it has: '
                         f"{', '.join(derived.name for derived in spec.derived_values) or 'none'}")
    spec.study.sweep.reuse_build = _reusable(spec) if reuse_build is None else reuse_build
    results = run(spec, out_dir=out_dir, save_arrays=False, snapshots=False, backend=backend, progress=progress)
    try:
        sweep, message = results.summary().get('sweep') or {}, results.summary().get('message')
    finally:
        results.close(copy_to_host=False)
    peak = sweep.get('peak')
    if peak is None:
        raise PeakError(f'the run ended before the peak was known: {message}')
    if 'error' in peak:
        raise PeakError(peak['error'])
    return {**peak, 'samples': {parameter: list(sweep['values']), value: list(sweep['derived'][value])},
            'builds': sweep['builds']}


def find_function_peak(function, start, kind='max', shape='line', tolerance=0.01, max_runs=20) -> dict:
    """find_peak for any Python function(x) -> number, for a quantity that one model does not give. A result that is not
    finite counts as a failed run and is left out; an exception ends the search. Returns the record of find_peak with
    'samples' {'x': [..], 'y': [..]}."""
    if not callable(function):
        raise ValueError(f'function must be callable with one number, got {function!r}')
    search = PeakSearch(_start_values(start, shape), kind, shape, tolerance, max_runs)
    samples = {'x': [], 'y': []}
    while (x := search.ask()) is not None:
        y = float(function(x))
        search.tell(x, y)
        samples['x'].append(x)
        samples['y'].append(y if math.isfinite(y) else math.nan)
    return {**search.record(), 'samples': samples}


# ---- helpers ----
def _start_values(start, shape) -> list:
    """The start values: those of a longer list, or evenly spaced ones over (lower, upper)."""
    count = PEAK_START_VALUES.get(shape)
    if count is None:
        raise ValueError(f"shape is {' or '.join(map(repr, PEAK_START_VALUES))}, got {shape!r}")
    values = [float(value) for value in start]
    if len(values) != 2:
        return values
    lower, upper = values
    if not lower < upper:
        raise ValueError(f'start (lower, upper) must ascend, got {short_repr(start)}')
    return [lower + (upper - lower) * index / (count - 1) for index in range(count - 1)] + [upper]


def _reusable(spec) -> bool:
    """Whether one build can take every value of the sweep of spec."""
    from ..model.sweep_reuse import reuse_issues
    spec = spec.copy()
    spec.study.sweep.reuse_build = True
    return not reuse_issues(spec, get_registry())
