"""Several shifts of a complex resonance solve (eigenfrequency search 'targets' / 'band' of membrane and optics): the
union of the resonances nearest several targets, and every resonance of a frequency band, from a per-shift solve
callable; merged, frequency order. Host numpy."""
# solve_at(target_frequency [Hz], n) -> HarmonicResonanceSolve (resonances nearest the target first, info as
# harmonic_resonances); count_below(lambda) -> eigenvalues below lambda = omega^2 (Sylvester inertia of a real symmetric
# pencil) or None. Merge (linked_clusters, independent_members, also of physics/mechanics/modal): a cluster linked by
# steps within MERGE_TOLERANCE x |omega^2| keeps only the fields independent of those kept (residual above
# DUPLICATE_RESIDUAL relative, Hermitian inner products), so degenerate pairs survive and duplicates go. Of a nearly
# degenerate set every shift may return other mixtures, one with too few pairs a single mixture of all: hence the test
# against the whole span of the kept ones, a cluster much wider than the splitting that the eigen solver resolves, and
# first the shift that met most of the set. Band (f_lo <= Re f < f_hi, half-open as
# the inertia count): shifts march upward from f_lo; a shift trusts |Re omega - omega_s| out to its farthest kept
# resonance and the next shift sits at the covered edge (windows overlap by about half); a window starting above the
# covered edge leaves a gap, filled by a shift at its middle (at most MAX_GAP_SHIFTS); with count_below the merged
# count is compared with the inertia count of the band (warning on a mismatch, no repair solve), without it a coverage
# warning. No factor is kept across shifts (each solve_at factorises afresh: no cuDSS plan reuse, unlike
# physics/mechanics/modal.ModalPencil).
# A solver whose solve knows the range that it searched completely (`covered`, optics) needs neither the overlap nor the
# coverage warning (_cover_band): the first shift stands in the middle of the band, each further one in the lowest part
# that is still open, WINDOW_STEP of the last half-width above its lower end, so that what filters drop (absorbing-layer
# modes, low Q) shortens the step and never ends the search.
import math
import time

import numpy as np

from .harmonic_resonances import HarmonicResonanceSolve, buckling_text, merged_rates

MERGE_TOLERANCE = 1e-5         # |omega_i^2 - omega_j^2| <= this x |omega^2|: one cluster of the merge
DUPLICATE_RESIDUAL = 1e-3      # a cluster field whose part outside the kept ones is below this (relative): a duplicate
BAND_SHIFTS_PER_SLICE = 4      # marching budget: this x ceil(max_resonances / n_per_slice) shifts (+ MAX_GAP_SHIFTS)
MAX_GAP_SHIFTS = 8             # shifts filling uncovered gaps, per band solve
BAND_FIRST_SHIFT_FRACTION = 1e-2   # a band from 0 whose shift at 0 is singular (free edges): first shift at this x f_hi
WINDOW_STEP = 0.8              # of the last window's half-width: the next shift above the open part's lower end
_SUMMED_INFO = ('factor_seconds', 'eigen_seconds', 'operator_applications', 'eigenvalues_requested',
                'eigenvalues_converged', 'pml_resonances_dropped', 'region_resonances_dropped', 'widenings',
                'n_requested')
_UNCOUNTED_BAND = ('band coverage not verified (no inertia count for a complex pencil: loss factor, PML or Bloch '
                   'phase): shifts overlap by about half their trusted radius, resonances may be missing')
_TINY = 1e-300


def solve_resonances_at_targets(solve_at, target_frequencies, n_per_target, same=None):
    """HarmonicResonanceSolve of the union of the n_per_target resonances nearest each target [Hz] (one solve_at per
    target), merged, frequency order; info targets [Hz], shifts, target_frequency NaN; same: as in
    solve_resonances_in_band."""
    started = time.perf_counter()
    targets = sorted({float(target) for target in target_frequencies})
    if not targets:
        raise ValueError('the resonance search needs at least one target frequency')
    solves = [solve_at(target, n_per_target) for target in targets]
    candidates = [(resonance, abs(resonance.omega.real - 2.0 * math.pi * target), number)
                  for number, (target, solve) in enumerate(zip(targets, solves)) for resonance in solve.resonances]
    info = _combined_info(solves, started, [])
    info.update(targets=targets, shifts=len(targets))
    return HarmonicResonanceSolve(resonances=merged_resonances(candidates, same), info=info)


def band_shift_budget(n_per_slice, max_resonances) -> int:
    """Most shifts of a band march."""
    return BAND_SHIFTS_PER_SLICE * math.ceil(max_resonances / n_per_slice) + MAX_GAP_SHIFTS


def solve_resonances_in_band(solve_at, f_lo, f_hi, n_per_slice, max_resonances, count_below=None, covered=None,
                             frequency_text=None, same=None):
    """HarmonicResonanceSolve of the resonances with f_lo <= Re f < f_hi [Hz] (at most max_resonances, the lowest;
    frequency order) by shifts of n_per_slice resonances marching upward (module header); count_below (real symmetric
    pencils) gives info 'expected_count'. info 'band' (f_lo, f_hi), 'shifts', 'shift_frequencies' [Hz].
    covered(solve) -> (low, high) [rad/s] between which the solve missed nothing: the band is covered window by window
    (header), no coverage warning, info 'unsearched' [(low, high)] [Hz]; frequency_text(f [Hz]) for the warnings;
    same: (MERGE_TOLERANCE, DUPLICATE_RESIDUAL) of the merge."""
    started = time.perf_counter()
    f_lo, f_hi = float(f_lo), float(f_hi)
    if not (math.isfinite(f_lo) and math.isfinite(f_hi) and 0.0 <= f_lo < f_hi):
        raise ValueError(f'the band search needs finite 0 <= f_lo < f_hi [Hz], got {f_lo!r}, {f_hi!r}')
    for value, name in ((n_per_slice, 'n_per_slice'), (max_resonances, 'max_resonances')):
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f'{name} must be an integer >= 1, got {value!r}')
    n_per_slice, max_resonances = int(n_per_slice), int(max_resonances)
    omega_lo, omega_hi = 2.0 * math.pi * f_lo, 2.0 * math.pi * f_hi
    solves, candidates, warnings, shift_frequencies = [], [], [], []

    def shift(omega_shift) -> float:
        """One solve at omega_shift; its trusted radius in Re omega (0: no resonance)."""
        solve = solve_at(omega_shift / (2.0 * math.pi), n_per_slice)
        solves.append(solve)
        shift_frequencies.append(omega_shift / (2.0 * math.pi))
        distances = [abs(resonance.omega.real - omega_shift) for resonance in solve.resonances]
        candidates.extend((resonance, distance, len(solves) - 1)
                          for resonance, distance in zip(solve.resonances, distances))
        return max(distances) if distances else 0.0

    def merged_in_band():
        return [resonance for resonance in merged_resonances(candidates, same)
                if omega_lo <= resonance.omega.real < omega_hi]   # as _band_count

    def kept_of_band():
        kept = merged_in_band()
        if len(kept) > max_resonances:
            warnings.append(f'{len(kept)} resonances found in the band: the lowest {max_resonances} kept '
                            '(max_resonances)')
        return kept[:max_resonances]

    budget = band_shift_budget(n_per_slice, max_resonances)
    if covered is not None:
        def window(omega_shift):
            shift(omega_shift)
            return covered(solves[-1])

        def full(low):   # the lowest max_resonances of the band lie below every part that is still open
            return (len(candidates) >= max_resonances
                    and sum(resonance.omega.real < low for resonance in merged_in_band()) >= max_resonances)

        parts, reason = _cover_band(window, omega_lo, omega_hi, budget, full)
        if parts:
            text = frequency_text or (lambda frequency: f'{frequency:.6g} Hz')
            named = '; '.join(f'{text(low / (2.0 * math.pi))} to {text(high / (2.0 * math.pi))}' for low, high in parts)
            warnings.append(f'part of the band was not searched, f = {named}: {reason}')
        kept = kept_of_band()
        info = _combined_info(solves, started, warnings)
        info.update(band=(f_lo, f_hi), expected_count=None, shifts=len(shift_frequencies),
                    shift_frequencies=list(shift_frequencies),
                    unsearched=[(low / (2.0 * math.pi), high / (2.0 * math.pi)) for low, high in parts])
        return HarmonicResonanceSolve(resonances=kept, info=info)
    reached = omega_shift = omega_lo
    gaps, capped = [], False
    while reached < omega_hi:
        if len(shift_frequencies) >= budget:
            warnings.append(f'band search stopped after {budget} shifts at f = {reached / (2.0 * math.pi):.6g} Hz: '
                            'raise the resonances per shift')
            capped = True
            break
        if len(candidates) >= max_resonances and len(merged_in_band()) >= max_resonances:
            capped = True
            break
        try:
            radius = shift(omega_shift)
        except ValueError:
            if shift_frequencies or omega_shift > 0.0:
                raise
            omega_shift = BAND_FIRST_SHIFT_FRACTION * omega_hi   # singular at 0 Hz (free edges): start above it
            continue
        if not radius > 0.0:
            warnings.append(f'band search: the shift at f = {omega_shift / (2.0 * math.pi):.6g} Hz returned no '
                            'resonance: stopped there')
            capped = True
            break
        if omega_shift - radius > reached:
            gaps.append((reached, omega_shift - radius))
        reached = max(reached, omega_shift + radius)
        omega_shift = reached
    fills = 0
    while gaps and fills < MAX_GAP_SHIFTS:
        low, high = gaps.pop(0)
        middle = 0.5 * (low + high)
        radius = shift(middle)
        fills += 1
        if middle - radius > low:
            gaps.append((low, middle - radius))
        if middle + radius < high:
            gaps.append((middle + radius, high))
    for low, high in gaps:
        warnings.append(f'band search: f = {low / (2.0 * math.pi):.6g} - {high / (2.0 * math.pi):.6g} Hz not reached '
                        'by any shift (gap budget spent): resonances there may be missing')
    kept = kept_of_band()
    expected = _band_count(count_below, omega_lo, omega_hi)
    if expected is None:
        warnings.append(_UNCOUNTED_BAND)
    elif expected > max_resonances:
        warnings.append(f'the band holds {expected} resonances by the inertia count: only the lowest {max_resonances} '
                        '(max_resonances) are solved')
    elif len(kept) != expected and not capped:
        what = 'resonances may be missing' if len(kept) < expected else 'a duplicate kept or a resonance on a band edge'
        warnings.append(f'the inertia count gives {expected} resonance(s) in the band, the shifts found {len(kept)}: '
                        f'{what}')
    info = _combined_info(solves, started, warnings)
    info.update(band=(f_lo, f_hi), expected_count=expected, shifts=len(shift_frequencies),
                shift_frequencies=list(shift_frequencies))
    return HarmonicResonanceSolve(resonances=kept, info=info)


def _cover_band(window, omega_lo, omega_hi, budget, full):
    """Shifts window(omega) -> (low, high) [rad/s] searched completely until [omega_lo, omega_hi) is covered (module
    header): (parts still open, why): after `budget` shifts, or once full(lower end of the lowest open part)."""
    open_parts, half_width, n_shifts = [(omega_lo, omega_hi)], math.inf, 0
    while open_parts:
        low, high = open_parts[0]
        if n_shifts and full(low):
            return open_parts, 'max_resonances is reached below it. Raise it to search on'
        if n_shifts >= budget:
            return open_parts, (f'the search stopped after {budget} factorisations. Raise the resonances per shift, or '
                                'search that part in a run of its own')
        shift = min(0.5 * (low + high), low + WINDOW_STEP * half_width)
        start, stop = window(shift)
        n_shifts += 1
        if not start < shift < stop:
            return open_parts, f'the search at f = {shift / (2.0 * math.pi):.6g} Hz covered nothing'
        half_width = stop - shift
        open_parts = [part for lower, upper in open_parts
                      for part in ((lower, min(upper, start)), (max(lower, stop), upper)) if part[1] > part[0]]
    return [], ''


def _band_count(count_below, omega_lo, omega_hi):
    """Eigenvalues omega^2 in [omega_lo^2, omega_hi^2) by two inertia counts; None without count_below or a count."""
    if count_below is None:
        return None
    lower, upper = count_below(omega_lo ** 2), count_below(omega_hi ** 2)
    if lower is None or upper is None:
        return None
    return int(upper) - int(lower)


def linked_clusters(values, tolerance) -> list:
    """Index lists of the complex values linked by steps |a - b| <= tolerance x |a|, ascending in the real part."""
    clusters, values = [], [complex(value) for value in values]
    for index in sorted(range(len(values)), key=lambda item: values[item].real):
        value = values[index]
        reach = tolerance * max(abs(value), _TINY)
        joined, first = [index], len(clusters)
        while first and value.real - max(values[item].real for item in clusters[first - 1]) <= reach:
            first -= 1
        apart = []
        for cluster in clusters[first:]:
            if any(abs(value - values[item]) <= reach for item in cluster):
                joined = cluster + joined
            else:
                apart.append(cluster)
        clusters[first:] = [*apart, joined]
    return clusters


def independent_members(vectors, norms, shifts, distances, inner, duplicate) -> list:
    """[(index, unit direction)] of the members of one cluster that are independent of those kept before: the part
    outside their span is more than `duplicate` of the vector. First the shift that met most members (then the nearest
    one), of one shift the member with the largest part outside. inner(left, right): Hermitian inner product."""
    def norm(vector):
        return math.sqrt(max(float(np.real(inner(vector, vector))), 0.0))
    groups = {}
    for index, shift in enumerate(shifts):
        groups.setdefault(shift, []).append(index)
    kept = []
    for group in sorted(groups.values(), key=lambda group: (-len(group), min(distances[index] for index in group))):
        outside = {}
        for index in group:
            residual = vectors[index]
            for _, direction in kept:
                residual = residual - direction * inner(direction, residual)
            outside[index] = residual, norm(residual) if kept else norms[index]
        while outside:
            index = max(outside, key=lambda item: outside[item][1] / max(norms[item], _TINY))
            residual, size = outside.pop(index)
            if not size > duplicate * norms[index]:
                break
            direction = residual / size
            kept.append((index, direction))
            for other, (residual, _) in outside.items():
                residual = residual - direction * inner(direction, residual)
                outside[other] = residual, norm(residual)
    return kept


def merged_resonances(candidates, same=None):
    """[(resonance with omega and field, distance to its shift, number of the shift)] -> resonances in Re omega order,
    each cluster reduced to its independent fields; same: (MERGE_TOLERANCE, DUPLICATE_RESIDUAL) unless given."""
    tolerance, duplicate = (MERGE_TOLERANCE, DUPLICATE_RESIDUAL) if same is None else same
    kept = []
    for cluster in linked_clusters([resonance.omega ** 2 for resonance, _, _ in candidates], tolerance):
        members = [candidates[index] for index in cluster]
        if len(members) > 1:
            fields = [np.asarray(resonance.field, dtype=np.complex128).ravel() for resonance, _, _ in members]
            found = independent_members(fields, [float(np.linalg.norm(field)) for field in fields],
                                        [shift for _, _, shift in members], [distance for _, distance, _ in members],
                                        np.vdot, duplicate)
            members = [members[index] for index, _ in found]
        kept.extend(resonance for resonance, _, _ in members)
    kept.sort(key=lambda resonance: resonance.omega.real)
    return kept


def _combined_info(solves, started, warnings) -> dict:
    """HarmonicResonanceSolve.info of several shift solves: the first's labels, summed counts / timings, the largest
    factor, every distinct warning, target_frequency NaN."""
    info = dict(solves[0].info) if solves else {'n_free': 0, 'pencil': '', 'label': '', 'factor': '',
                                                'factor_host_bytes': 0, 'factor_device_bytes': 0,
                                                'region': False, 'min_region_fraction': 0.0}
    for key in _SUMMED_INFO:
        info[key] = sum(solve.info.get(key, 0) for solve in solves)
    for key in ('factor_host_bytes', 'factor_device_bytes'):
        info[key] = max((int(solve.info.get(key, 0)) for solve in solves), default=0)
    texts = [text for solve in solves for text in solve.info['warnings']]
    buckled = [solve.info for solve in solves if solve.info.get('buckled_rates')]
    if buckled:   # one text of the distinct buckled modes for those of the shifts
        rates = merged_rates([entry['buckled_rates'] for entry in buckled])
        cause = buckled[0]['buckling_cause']
        own = {buckling_text(entry['buckled_rates'], entry['buckling_cause']) for entry in buckled}
        texts = [buckling_text(rates, cause)] + [text for text in texts if text not in own]
        info.update(buckled_rates=rates, buckling_cause=cause)
    combined = list(dict.fromkeys(texts + list(warnings)))
    info.update(target_frequency=math.nan, seconds=time.perf_counter() - started, warnings=combined)
    return info
