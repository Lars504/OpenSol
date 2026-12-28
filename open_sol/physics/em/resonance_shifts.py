"""Several shifts of an optical resonance search (eigenfrequency search 'targets' / 'band'): the request a solver passes
to eigenfrequency.solve_resonances, the range that a shift searched completely, and the study hooks. Host numpy."""
# One pencil (absorbing layers and dispersion at the wavelength setting) seen from several shifts sigma, each on a
# factor of its own (one alive at a time), so that whatever reads the solved system stays as after a single search.
# covered_range. The pairs of a pass hold every mode with |theta| > theta_min. A mode of quality Q lies at the angle
# atan(1 / 2Q) off the real axis, so the range in Re omega depends on Q; COVERED_CHORD of the largest range is used:
# - shift_invert: |k^2 - sigma| < R = 1 / theta_min: k^2 = sigma +- chord R, sin(2 angle) = sqrt(1 - chord^2) R / sigma
# - squared_cayley: |sinh(ln(omega / omega_s))| < S = 1 / (2 sqrt(theta_min)): ln omega = +- asinh(chord S),
#   sin(angle) = sqrt(1 - chord^2) S
# Modes of the absorbing layers and of low Q make the range smaller (more shifts), they never end the search.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0

COVERED_CHORD = 0.95
FAR_FROM_SETTING = 0.25      # |omega / omega_setting - 1| above which a lossy pencil's frozen terms get a warning
_LEAST_CHORD = math.sqrt(1.0 - COVERED_CHORD ** 2)


@dataclass(frozen=True)
class ShiftRequest:
    """Search about several frequencies [Hz]: the n_resonances nearest each of `targets`, or every resonance of `band`
    (f_lo, f_hi) (at most max_resonances, n_resonances per shift); progress(fraction, text) before each shift (raises to
    cancel) or None."""
    n_resonances: int
    targets: tuple = ()
    band: tuple = None
    max_resonances: int = 0
    progress: object = None

    def tell(self, fraction, n_shifts, frequency):
        """progress before shift n_shifts + 1 at `frequency` [Hz]."""
        if self.progress is not None:
            self.progress(min(max(fraction, 0.0), 1.0),
                          f'resonance search {n_shifts + 1} near {wavelength_text(frequency)}')


def wavelength_text(frequency) -> str:
    """'f = 1.934e+14 Hz (lambda = 1550 nm)' of a frequency [Hz]."""
    if not frequency > 0.0:
        return 'f = 0 Hz'
    return f'f = {frequency:.5g} Hz (lambda = {1e9 * C0 / frequency:.5g} nm)'


def covered_range(theta, shift, cayley) -> tuple:
    """(low, high) omega [rad/s] between which the pairs `theta` of a pass about the spectral parameter `shift` (k^2)
    hold every mode of Q above the third value (module header); cayley: the squared Cayley map."""
    smallest = float(np.min(np.abs(theta), initial=math.inf))
    if not math.isfinite(smallest):   # no pair converged
        return C0 * math.sqrt(shift), C0 * math.sqrt(shift), math.inf
    if smallest <= 0.0:   # the whole spectrum
        return 0.0, math.inf, 0.0
    if cayley:
        reach = 0.5 / math.sqrt(smallest)
        half = math.asinh(COVERED_CHORD * reach)
        low, high = -half, half
        angle = math.asin(min(_LEAST_CHORD * reach, 1.0))
        return C0 * math.sqrt(shift) * math.exp(low), C0 * math.sqrt(shift) * math.exp(high), _least_q(angle)
    radius = 1.0 / smallest
    angle = 0.5 * math.asin(min(_LEAST_CHORD * radius / shift, 1.0))
    return (C0 * math.sqrt(max(shift - COVERED_CHORD * radius, 0.0)), C0 * math.sqrt(shift + COVERED_CHORD * radius),
            _least_q(angle))


def _least_q(angle) -> float:
    """Q of a mode at `angle` = arg omega."""
    return 0.5 / math.tan(angle) if angle > 0.0 else math.inf


def covered_fraction(windows, band) -> float:
    """Share of the band (low, high) that the windows [(low, high)] cover together."""
    low, high = band
    covered, reached = 0.0, low
    for start, stop in sorted(windows):
        start, stop = max(start, reached), min(stop, high)
        if stop > start:
            covered, reached = covered + stop - start, stop
    return covered / (high - low)


def merged_searches(searches) -> object:
    """info['search'] of several solves of one request (azimuthal orders): shifts added, the least complete Q, every
    range that was not searched; None for searches near one target."""
    if searches[0] is None:
        return None
    return {**searches[0], 'shifts': sum(search['shifts'] for search in searches),
            'shift_frequencies': sorted({f for search in searches for f in search['shift_frequencies']}),
            'complete_above_q': max(search['complete_above_q'] for search in searches),
            'unsearched': [part for search in searches for part in search['unsearched']]}


def search_text(search) -> str:
    """'every resonance from f = ... to f = ..., 5 shifts' of an info['search']."""
    where = (f"from {wavelength_text(search['band'][0])} to {wavelength_text(search['band'][1])}" if search['band']
             else 'nearest each of ' + ', '.join(wavelength_text(target) for target in search['targets']))
    return f"{where}, {search['shifts']} shift(s)"


def search_note(search) -> str:
    """Note of a resonance_table on a search about several shifts."""
    text = f'searched {search_text(search)}. '
    if search['band'] and not search['unsearched'] and search['complete_above_q'] > 0.0:
        text += f"The list is complete for modes of Q > {search['complete_above_q']:.2g}. "
    return text + ('Absorbing layers and frequency-dependent materials are those of the wavelength setting '
                   f"({1e9 * search['setting_wavelength']:.6g} nm): for the exact values of one resonance, set the "
                   'wavelength to it and search again')


class MultiShiftResonances:
    """Mixin of the optical solvers whose solve_eigenfrequencies passes `self.shift_request` to
    eigenfrequency.solve_resonances: solver_hooks.MultiShiftEigenSolver and EigenProgressSolver."""
    shift_request = None      # ShiftRequest while such a search runs
    _shift_progress = None

    def report_eigen_progress(self, progress):
        """EigenProgressSolver: progress(fraction, text) before every shift of a search about several, None: nobody
        listens. A search near one target cannot be interrupted, which its text says."""
        self._shift_progress = progress
        if progress is not None:
            progress(0.0, 'searching for the resonances; stopping waits for the running search')

    def solve_eigenfrequencies_targets(self, n_resonances, target_frequencies):
        """Union of the n_resonances resonances nearest each target [Hz], frequency order -> EigenSolve."""
        targets = tuple(sorted({float(target) for target in target_frequencies}))
        if not targets or not all(math.isfinite(target) and target > 0.0 for target in targets):
            raise ValueError(f'an optical resonance search needs target frequencies > 0 Hz, got {targets}')
        return self._search_shifts(ShiftRequest(int(n_resonances), targets=targets, progress=self._shift_progress))

    def solve_eigenfrequencies_band(self, f_lo, f_hi, n_per_slice, max_resonances):
        """Every resonance with f_lo <= Re f < f_hi [Hz] (at most max_resonances, the lowest), frequency order ->
        EigenSolve; what was not searched is a warning."""
        if not 0.0 < float(f_lo) < float(f_hi) < math.inf:
            raise ValueError(f'an optical resonance search needs a band 0 < start < end [Hz], got {f_lo!r} .. {f_hi!r}')
        return self._search_shifts(ShiftRequest(int(n_per_slice), band=(float(f_lo), float(f_hi)),
                                                max_resonances=int(max_resonances), progress=self._shift_progress))

    def _search_shifts(self, request):
        self.shift_request = request
        try:
            return self.solve_eigenfrequencies(request.n_resonances)
        finally:
            self.shift_request = None
