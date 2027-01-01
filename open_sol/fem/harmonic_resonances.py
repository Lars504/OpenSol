"""Physics-neutral complex resonances of a harmonic FEM pencil K u = omega^2 M u: shift-invert
ARPACK about a target frequency [Hz] (solvers.arpack_shift_invert), PML modes dropped by their energy share outside
the window, an optional region energy fraction; HarmonicResonance / HarmonicResonanceSolve with the duck-typed text,
summary and info['warnings'] of the eigenfrequency study, and the resonance table rows. Host numpy, scipy inside
functions."""
# exp(+j omega t): lambda = omega^2, omega = sqrt(lambda) on the principal branch (Re omega >= 0); a decaying resonance
# (PML radiation, a loss factor a (1 + j eta)) has Im omega > 0 and Q = Re omega / (2 Im omega) (inf when |Im| is
# round-off). Pencils: 'real_symmetric' (K, M real, M positive definite: eigsh_shifted, the solver's own shift offset),
# 'complex_symmetric' (a PML or complex coefficients: an own LDL^T-able factor of K - sigma M, sigma = omega_t^2 (1 +
# SHIFT_RELATIVE_OFFSET) so a target on a lossless resonance is not singular, and eigs of (K - sigma M)^-1 M),
# 'general' (likewise without the symmetric factor request); 'auto' = real_symmetric when both are real, else
# complex_symmetric. On a cuDSS complex symmetric LDL^T at an eigen tolerance >= SINGLE_BASIS_MIN_TOLERANCE the
# Krylov basis is complex64 and every candidate's lambda the float64 Rayleigh quotient v^T K v / v^T M v (a general
# pencil keeps complex128: no stationary quotient without left vectors). Resonances are ranked by |omega - omega_t|.
# Energy share per row = |u|^2 x energy_weights (default 1; HarmonicEigenPencil.energy_weights: lumped |M|) or
# Re(conj(u) W u) of a sparse W; pml_fraction = 1 - the in_window share (> pml_fraction_limit: a PML mode, dropped; the
# complex paths then widen ARPACK on the same factor, at most MAX_WIDENINGS doublings); region_fraction = the in_region share (NaN without a region; below min_region_fraction:
# dropped). |lambda| <= STATIC_RELATIVE_EIGENVALUE x sigma (a constant mode of a free edge / Neumann region) and Re omega
# <= 0 are no resonances. Nor is a mode of negative stiffness (_buckled): |Im omega| > |Re omega| and Re(u^H K u) < 0,
# the strain energy itself, since omega alone does not tell a buckled mode from a heavily damped one (Q < 1/2, positive
# energy: kept). A loss factor gives it a small Re omega, so it is judged before that filter. Growth rate = |Im omega|;
# info 'buckled_rates', 'buckling_cause' and one warning (buckling_text; the cause from the caller's buckling_cause()).
import math
import time
from dataclasses import dataclass

import numpy as np

from ..core.run_log import modes_text

PENCIL_KINDS = ('auto', 'real_symmetric', 'complex_symmetric', 'general')
PML_RESONANCE_FRACTION = 0.5          # resonances with a larger energy share outside the window are PML modes
SHIFT_RELATIVE_OFFSET = 1e-4          # sigma = omega_t^2 (1 + this) of the own factor (complex paths; as eigsh_shifted)
STATIC_RELATIVE_EIGENVALUE = 1e-8     # |lambda| below this x sigma: a static (constant) mode, dropped
EXTRA_EIGENVALUES = 4                 # eigenvalues asked beyond the wanted resonances (ranking margin)
MAX_WIDENINGS = 2                     # doublings of the eigenpairs while the filters leave too few resonances
_THETA_FLOOR = 1e-12                  # |theta| below this x the largest: massless rows (lambda infinite)
_LOSSLESS_RELATIVE_IMAG = 1e-12       # |Im omega| below this x Re omega is round-off: Q = inf
_SELF_ORTHOGONAL_RELATIVE = 1e-8      # |v^T M v| below this x |v^H M v|: no Rayleigh quotient (_rayleigh_polished)
_START_VECTOR_SEED = 6                # deterministic ARPACK start vector
_OVERDAMPED_RELATIVE_REAL = 1e-8      # damped pencil: Re omega below this x |omega| is round-off (no oscillation)
_SAME_RATE = 1e-6                     # growth rates of two shifts this close (relative): one buckled mode
RESONANCE_COLUMNS = ('resonance_number', 'frequency', 'frequency_imag', 'q_factor', 'pml_fraction')
RESONANCE_UNITS = ('1', 'Hz', 'Hz', '1', '1')
REGION_COLUMN = ('region_energy_fraction', '1')   # appended when the solve had a region


@dataclass(frozen=True, eq=False)
class HarmonicResonance:
    """One resonance: complex omega [rad/s] (Im > 0 decays), the energy share outside the window (pml_fraction) and in
    the region (NaN without one), the field (field_of of the eigenvector; peak |u| 1, real positive there)."""
    omega: complex
    pml_fraction: float
    region_fraction: float
    field: np.ndarray

    @property
    def frequency(self) -> float:
        """Re f [Hz]."""
        return self.omega.real / (2.0 * math.pi)

    @property
    def frequency_imag(self) -> float:
        """Im f [Hz] (> 0 decays)."""
        return self.omega.imag / (2.0 * math.pi)

    @property
    def q_factor(self) -> float:
        return q_factor_of(self.omega)

    def text(self) -> str:
        """'f = 312456 Hz' or 'f = 312456 Hz, Q = 1023' (the snapshot label after 'resonance k: ')."""
        q_factor = self.q_factor
        return f'f = {self.frequency:.6g} Hz' + ('' if math.isinf(q_factor) else f', Q = {q_factor:.4g}')


@dataclass(frozen=True, eq=False)
class HarmonicResonanceSolve:
    """Resonances nearest the target first and the solve info (counts, timings, warnings)."""
    resonances: list
    info: dict

    def summary(self) -> str:
        """The result, for the study log."""
        info = self.info
        label = f"{info['label']} " if info.get('label') else ''
        if info.get('band') is not None:   # fem.resonance_search: several shifts
            low, high = info['band']
            expected = info.get('expected_count')
            count = f'{expected} by inertia count' if expected is not None else 'count not verified'
            head = (f"{len(self.resonances)} {label}resonances in f = {low:.6g} - {high:.6g} Hz ({count}, "
                    f"{info['shifts']} shifts)")
        elif info.get('targets'):
            head = (f"{len(self.resonances)} {label}resonances near f = "
                    f"{', '.join(f'{target:.6g}' for target in info['targets'])} Hz ({info['shifts']} shifts)")
        else:
            head = (f"{len(self.resonances)} of {info['n_requested']} {label}resonances near f = "
                    f"{info['target_frequency']:.6g} Hz")
        return head + modes_text(self.resonances)

    def solver_summary(self) -> str:
        """How it was solved: unknowns, times, memory, counts, what was dropped."""
        info = self.info
        widened = (f" in {info['widenings'] + 1} ARPACK passes (too few resonances: eigenpairs doubled)"
                   if info.get('widenings') else '')
        region = (f", {info['region_resonances_dropped']} below the region energy fraction "
                  f"{info.get('min_region_fraction', 0.0):g}" if info.get('region') else '')
        rayleigh = (f", complex64 basis, Rayleigh quotients moved lambda by up to {info['rayleigh_change']:.2g}"
                    if 'rayleigh_change' in info else '')
        return (f"{info['n_free']:,} free dofs ({info['pencil']} pencil, "
                f"{info['factor']} factorisation {info['factor_seconds']:.3g} s, "
                f"{info['factor_host_bytes'] / 2 ** 20:.4g} MiB; eigs {info['eigen_seconds']:.3g} s{widened}, "
                f"{info['operator_applications']} operator applications, {info['eigenvalues_converged']} of "
                f"{info['eigenvalues_requested']} eigenvalues{rayleigh}; dropped: {info['pml_resonances_dropped']} PML"
                f"{region})")


def q_factor_of(omega) -> float:
    """Q = Re omega / (2 Im omega) of a complex resonance omega [rad/s]; inf when |Im| is round-off (lossless)."""
    omega = complex(omega)
    if abs(omega.imag) <= _LOSSLESS_RELATIVE_IMAG * abs(omega.real):
        return math.inf
    return omega.real / (2.0 * omega.imag)


def buckling_text(rates, cause='') -> str:
    """Warning of the dropped modes of negative stiffness: growth rates [1/s] and the cause ('' = a generic one)."""
    return (f'{len(rates)} mode(s) of negative stiffness (omega^2 < 0) dropped: the structure buckles, it does not '
            f'vibrate in them (they grow as exp(rate x t), rate up to {max(rates):.4g} 1/s; the resonances listed are '
            'those of the unbuckled state). Cause: '
            + (cause or 'a compressive tension or prestress beyond the buckling load, or a negative stiffness'))


def searched_text(ranges, above_q=0.0, beyond=(), counted=False, left_out=0) -> str:
    """What a search for vibrations covered: ranges [(low, high)] [Hz] in which nothing is missing (for modes of Q above
    above_q, 0: undamped), beyond: the nearest modes [Hz] found outside them and not listed; counted: checked by an
    inertia count; left_out: modes of absorbing layers left out. '' when nothing is known."""
    if not ranges:
        return ''
    parts = ' and '.join(f'up to f = {high:.6g} Hz' if low <= 0.0 else f'from f = {low:.6g} to {high:.6g} Hz'
                         for low, high in ranges)
    text = f'the list of vibrations is complete {parts}'
    if counted:
        text += ' (checked by a count)'
    if above_q:
        text += f' for modes of Q above {above_q:.2g}'
    text += '; the search does not tell what vibrates outside'
    if beyond:
        text += f" (the next one it met, not listed: {', '.join(f'{frequency:.6g}' for frequency in beyond)} Hz)"
    if left_out:
        text += f'. {left_out} mode(s) that live in the absorbing layer are left out'
    return text


def merged_ranges(ranges) -> list:
    """Overlapping (low, high) joined, ascending."""
    joined = []
    for low, high in sorted(ranges):
        if joined and low <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], high))
        else:
            joined.append((low, high))
    return joined


def merged_rates(shift_rates) -> list:
    """Growth rates of the distinct buckled modes found by several shifts (a list per shift; one found by two shifts
    counts once, a degenerate pair of one shift twice)."""
    merged = []
    for rates in shift_rates:
        unmatched = list(merged)
        for rate in rates:
            same = next((other for other in unmatched if abs(other - rate) <= _SAME_RATE * max(other, rate)), None)
            if same is None:
                merged.append(rate)
            else:
                unmatched.remove(same)
    return merged


def negative_stiffness(stiffness, vector) -> bool:
    """Whether the strain energy of an eigenvector is negative: Re(u^H K u) < 0 (the loss part of K drops out)."""
    return float(np.real(np.vdot(vector, _pencil_product(stiffness, vector)))) < 0.0


def _energy_weights(energy_weights, n_unknowns):
    """(n,) float64 weights (None = 1) or a scipy CSR energy matrix of n rows."""
    import scipy.sparse
    if energy_weights is None:
        return np.ones(n_unknowns)
    if scipy.sparse.issparse(energy_weights):
        if energy_weights.shape != (n_unknowns, n_unknowns):
            raise ValueError(f'solve_harmonic_resonances needs an ({n_unknowns}, {n_unknowns}) energy matrix, got '
                             f'{energy_weights.shape}')
        return energy_weights.tocsr()
    energy_weights = np.asarray(energy_weights, dtype=np.float64).ravel()
    if energy_weights.size != n_unknowns:
        raise ValueError(f'solve_harmonic_resonances needs one energy weight per unknown ({n_unknowns}), got '
                         f'{energy_weights.size}')
    return energy_weights


def _min_region_fraction(min_region_fraction, in_region) -> float:
    """min_region_fraction as float; ValueError outside [0, 1] or > 0 without a region (as em eigenfrequency)."""
    min_region_fraction = float(min_region_fraction)
    if not 0.0 <= min_region_fraction <= 1.0:
        raise ValueError(f'min_region_fraction must lie in [0, 1], got {min_region_fraction!r}')
    if in_region is None and min_region_fraction > 0.0:
        raise ValueError(f'min_region_fraction {min_region_fraction:g} needs a region (in_region / region_elements)')
    return min_region_fraction


def _row_mask(mask, n_unknowns, what):
    if mask is None:
        return None
    mask = np.asarray(mask, dtype=bool).ravel()
    if mask.size != n_unknowns:
        raise ValueError(f'solve_harmonic_resonances needs one {what} flag per unknown ({n_unknowns}), got {mask.size}')
    return mask


def _row_energies(vector, energy_weights):
    if isinstance(energy_weights, np.ndarray):
        return np.abs(vector) ** 2 * energy_weights
    return np.real(np.conj(vector) * (energy_weights @ vector))


def solve_harmonic_resonances(stiffness, mass, target_frequency, n_resonances, *, eigen_solver=None, pencil='auto',
                              in_window=None, energy_weights=None, in_region=None, min_region_fraction=0.0,
                              field_of=None, pml_fraction_limit=PML_RESONANCE_FRACTION, label='', strain=None,
                              buckling_cause=None):
    """HarmonicResonanceSolve of up to n_resonances resonances nearest target_frequency [Hz, >= 0] of host scipy K, M
    (square, the free unknowns only): eigen_solver = the 'eigen' role runtime (ArpackShiftInvertSolver; None = default
    settings), pencil of PENCIL_KINDS, in_window / in_region bool per row (None: no PML filter / no region),
    energy_weights (module header), field_of(vector) -> HarmonicResonance.field (None: the vector), label names the
    resonances in the summary ('membrane'); strain: the K whose energy tells a buckled mode (None = stiffness; a K with
    frozen frequency terms: the K without them), buckling_cause() -> text naming the compressive part."""
    from ..solvers.arpack_shift_invert import (EIGSH_SHIFT_RELATIVE_OFFSET, SINGLE_BASIS_MIN_TOLERANCE,
                                               ArpackShiftInvertSolver, device_factor_matvec, mass_sizes)
    started = time.perf_counter()
    eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
    target_frequency = float(target_frequency)
    if not (math.isfinite(target_frequency) and target_frequency >= 0.0):
        raise ValueError(f'resonance solve needs a finite target frequency >= 0 [Hz], got {target_frequency!r}')
    if isinstance(n_resonances, bool) or int(n_resonances) != n_resonances or n_resonances < 1:
        raise ValueError(f'n_resonances must be an integer >= 1, got {n_resonances!r}')
    if pencil not in PENCIL_KINDS:
        raise ValueError(f"pencil must be one of {', '.join(PENCIL_KINDS)}, got {pencil!r}")
    n_resonances = int(n_resonances)
    stiffness, mass = stiffness.tocsr(), mass.tocsr()
    strain = stiffness if strain is None else strain.tocsr()
    n_free = int(stiffness.shape[0])
    if stiffness.shape != (n_free, n_free) or mass.shape != stiffness.shape:
        raise ValueError(f'resonance solve needs square K and M of one shape, got {stiffness.shape} and {mass.shape}')
    if n_free < 4:
        raise ValueError(f'resonance solve: only {n_free} free unknowns')
    real = not (np.iscomplexobj(stiffness.data) or np.iscomplexobj(mass.data))
    if pencil == 'auto':
        pencil = 'real_symmetric' if real else 'complex_symmetric'
    elif pencil == 'real_symmetric' and not real:
        raise ValueError("pencil 'real_symmetric' needs real K and M (a PML or complex coefficients: "
                         "'complex_symmetric')")
    weights = _energy_weights(energy_weights, n_free)
    in_window = _row_mask(in_window, n_free, 'window')
    in_region = _row_mask(in_region, n_free, 'region')
    min_region_fraction = _min_region_fraction(min_region_fraction, in_region)
    omega_target = 2.0 * math.pi * target_frequency
    warnings = []
    single_basis, rayleigh_change = False, None   # a complex64 Krylov basis and its Rayleigh-quotient move (below)
    applications_before = eigen_solver.operator_applications
    eigen_seconds_before = eigen_solver.total_eigen_seconds   # ARPACK alone (the factor precedes it)
    if pencil == 'real_symmetric':
        n_wanted = min(n_resonances + EXTRA_EIGENVALUES, n_free - 1)
        start_vector = np.random.default_rng(_START_VECTOR_SEED).standard_normal(n_free)
        try:
            eigenvalues, vectors, _, converged, factorization = eigen_solver.eigsh_shifted(
                stiffness.astype(np.float64, copy=False), mass.astype(np.float64, copy=False), omega_target ** 2,
                n_wanted, start_vector=start_vector)
        except RuntimeError as exc:
            raise ValueError(_singular_text(target_frequency, exc)) from None
        sigma = omega_target ** 2 * (1.0 + EIGSH_SHIFT_RELATIVE_OFFSET)
        candidates, counts = _candidates(np.asarray(eigenvalues, dtype=np.complex128), vectors, sigma, omega_target,
                                         weights, in_window, in_region, min_region_fraction, pml_fraction_limit, strain)
        widenings = 0
    else:
        sigma = omega_target ** 2 * (1.0 + SHIFT_RELATIVE_OFFSET)
        try:
            factorization = eigen_solver.factorize_host(
                (stiffness - sigma * mass).tocsc().astype(np.complex128, copy=False),
                symmetric=pencil == 'complex_symmetric')
        except RuntimeError as exc:
            raise ValueError(_singular_text(target_frequency, exc)) from None
        random = np.random.default_rng(_START_VECTOR_SEED)
        start_vector = random.standard_normal(n_free) + 1j * random.standard_normal(n_free)
        n_wanted = min(2 * n_resonances + EXTRA_EIGENVALUES, n_free - 2)
        widenings, previous_count = 0, -1
        try:
            # cuDSS: the device Krylov-Schur on the device M (device_matrix: a real M stays float64, applied to Re / Im
            # of the vectors; a complex symmetric pencil keeps M as its lower triangle, symmetry probed); the host
            # products take a complex copy of a real M only when they run (scipy would upcast M on every product)
            device_apply = device_factor_matvec(factorization, mass, symmetric=pencil == 'complex_symmetric')
            host_mass = []

            def host_apply(vector):
                if not host_mass:
                    host_mass.append(mass.astype(np.complex128, copy=False))
                return factorization.solve_host(host_mass[0] @ vector)
            # a loose eigen tolerance on a complex symmetric LDL^T: complex64 Krylov basis rows (half the basis bytes; H
            # and the matvec stay complex128), then float64 Rayleigh quotients (_rayleigh_polished): the fp32 Arnoldi
            # relation holds to ~1e-7 |H| = 1e-7 max |theta|, so a Ritz value with |theta| well below the largest (a
            # resonance far from the shift beside one on it) misses the asked tolerance; the unconjugated quotient of a
            # complex symmetric pencil squares the vector's error. A general pencil (Bloch phase) has no such quotient:
            # complex128.
            single_basis = (device_apply is not None and pencil == 'complex_symmetric'
                            and bool(getattr(factorization, 'symmetric', False))
                            and eigen_solver.tolerance >= SINGLE_BASIS_MIN_TOLERANCE)
            while True:
                theta, vectors, _, converged = eigen_solver.eigs(host_apply, n_free, n_wanted, start_vector,
                                                                 device_matvec=device_apply, single_basis=single_basis,
                                                                 sizes=mass_sizes(mass, stiffness))
                theta = np.asarray(theta, dtype=np.complex128)
                usable = np.isfinite(theta) & (np.abs(theta) > _THETA_FLOOR * float(np.max(np.abs(theta), initial=0.0)))
                eigenvalues = np.full(theta.shape, np.nan, dtype=np.complex128)
                eigenvalues[usable] = sigma + 1.0 / theta[usable]
                candidates, counts = _candidates(eigenvalues, vectors, sigma, omega_target, weights, in_window,
                                                 in_region, min_region_fraction, pml_fraction_limit, strain)
                if (len(candidates) >= n_resonances or len(candidates) == previous_count or widenings == MAX_WIDENINGS
                        or n_wanted >= n_free - 2):
                    break
                previous_count = len(candidates)
                n_wanted = min(2 * n_wanted, n_free - 2)
                widenings += 1
            if single_basis:
                candidates, rayleigh_change, unpolished = _rayleigh_polished(candidates, stiffness, mass, omega_target)
                if unpolished:
                    warnings.append(f'{unpolished} resonance(s) kept their complex64-basis Ritz value (no usable '
                                    'Rayleigh quotient: v^T M v ~ 0); their frequency / Q may miss the eigen '
                                    'tolerance')
        except BaseException:   # also a cancel: no factor outlives a failed search
            getattr(factorization, 'release', lambda: None)()
            raise
    eigen_seconds = eigen_solver.total_eigen_seconds - eigen_seconds_before
    eigen_done = time.perf_counter()
    if not converged:
        warnings.append(f'the search converged only part of {n_wanted} eigenvalues near f = {target_frequency:.6g} Hz; '
                        'resonances may be missing')
    buckling = _buckling_info(counts['buckled'], buckling_cause)
    if counts['buckled']:
        warnings.append(buckling_text(*buckling.values()))
    for key, text in (('static', 'static (constant) mode(s) dropped'),
                      ('invalid', 'eigenvalue(s) with Re omega <= 0 or infinite dropped'),
                      ('pml', f'PML mode(s) (more than {pml_fraction_limit:g} of the energy outside the window) '
                              'dropped'),
                      ('region', f'resonance(s) below the region energy fraction {min_region_fraction:g} dropped')):
        if counts[key]:
            warnings.append(f'{counts[key]} {text}')
    resonances = [_resonance(omega, pml_fraction, region_fraction, vector if field_of is None else field_of(vector))
                  for _, omega, pml_fraction, region_fraction, vector in candidates[:n_resonances]]
    if len(resonances) < n_resonances:
        warnings.append(f'{len(resonances)} of {n_resonances} resonances found near f = {target_frequency:.6g} Hz: '
                        'move the target nearer, raise the number of resonances, or resolve the PML better'
                        + (', or lower min_region_fraction' if counts['region'] else ''))
    info = {'n_free': n_free, 'n_requested': n_resonances, 'target_frequency': target_frequency, 'pencil': pencil,
            'label': label, 'factor': getattr(factorization, 'description', 'SuperLU'),
            'factor_host_bytes': int(getattr(factorization, 'host_bytes', 0) or 0),
            'factor_device_bytes': int(getattr(factorization, 'device_bytes', 0) or 0),
            'factor_seconds': max(eigen_done - started - eigen_seconds, 0.0), 'eigen_seconds': eigen_seconds,
            'seconds': time.perf_counter() - started,
            'operator_applications': eigen_solver.operator_applications - applications_before,
            'eigenvalues_requested': n_wanted, 'eigenvalues_converged': int(np.size(eigenvalues)),
            'widenings': widenings, 'pml_resonances_dropped': counts['pml'],
            'region_resonances_dropped': counts['region'], 'region': in_region is not None,
            'min_region_fraction': min_region_fraction, 'warnings': warnings, 'single_basis': single_basis, **buckling}
    if rayleigh_change is not None:
        info['rayleigh_change'] = rayleigh_change
    # the fields are host copies by now: free a cuDSS shift factor (outside the cupy pool) instead of leaving it to gc
    getattr(factorization, 'release', lambda: None)()
    return HarmonicResonanceSolve(resonances=resonances, info=info)


def _singular_text(target_frequency, exc) -> str:
    return (f'resonance solve: K - (2 pi f_target)^2 M is singular at f = {target_frequency:.6g} Hz ({exc}): at 0 Hz a '
            'region that moves without strain (free edges only), else a resonance on the shift: hold a boundary or '
            'move the target frequency slightly')


def _buckling_info(rates, buckling_cause) -> dict:
    """info entries of the buckled modes: their growth rates [1/s] and the cause text ('' without any, or generic)."""
    return {'buckled_rates': rates, 'buckling_cause': buckling_cause() if rates and buckling_cause is not None else ''}


def _buckled(omega, vector, strain, absorbing) -> bool:
    """A mode of negative stiffness (module header); absorbing: beside a PML, whose stretch can make Re K indefinite,
    omega^2 must also lie within 45 degrees of the negative real axis."""
    squared = omega * omega
    return (squared.real < 0.0 and not (absorbing and abs(squared.imag) > -squared.real)
            and negative_stiffness(strain, vector))


def _candidates(eigenvalues, vectors, sigma, omega_target, weights, in_window, in_region, min_region_fraction,
                pml_fraction_limit, strain=None) -> tuple:
    """(candidates (|omega - omega_t|, omega, pml_fraction, region_fraction, vector) nearest first, dropped counts;
    'buckled': the growth rates [1/s] of the modes of negative energy in the CSR `strain`, None: not judged)."""
    vectors = np.asarray(vectors)
    counts = {'static': 0, 'invalid': 0, 'pml': 0, 'region': 0, 'buckled': []}
    candidates = []
    static_floor = STATIC_RELATIVE_EIGENVALUE * abs(sigma)
    for column, value in enumerate(np.asarray(eigenvalues, dtype=np.complex128)):
        if not np.isfinite(value):
            counts['invalid'] += 1
            continue
        if static_floor > 0.0 and abs(value) <= static_floor:
            counts['static'] += 1
            continue
        omega = complex(np.sqrt(value))
        vector = vectors[:, column]
        energy = _row_energies(vector, weights)
        total = float(np.sum(energy))
        pml_fraction = 0.0
        if in_window is not None:
            pml_fraction = 1.0 - float(np.sum(energy[in_window])) / total if total > 0.0 else 1.0
        if pml_fraction > pml_fraction_limit:
            counts['pml'] += 1
            continue
        if strain is not None and _buckled(omega, vector, strain, in_window is not None):
            counts['buckled'].append(abs(omega.imag))
            continue
        if not omega.real > 0.0:
            counts['invalid'] += 1
            continue
        region_fraction = math.nan
        if in_region is not None:
            region_fraction = float(np.sum(energy[in_region])) / total if total > 0.0 else 0.0
            if region_fraction < min_region_fraction:
                counts['region'] += 1
                continue
        candidates.append((abs(omega - omega_target), omega, pml_fraction, region_fraction, vector))
    candidates.sort(key=lambda candidate: candidate[0])
    return candidates, counts


def _judged_roots(omegas, vectors, strain, absorbing) -> tuple:
    """(omegas with NaN for the buckled and the overdamped roots of a damped pencil, growth rates [1/s] of the buckled
    modes): a purely imaginary omega comes back with a Re of round-off size and either sign."""
    omegas, rates = np.array(omegas), []
    for column in np.flatnonzero(np.isfinite(omegas) & (np.abs(omegas.real) < np.abs(omegas.imag))):
        omega = complex(omegas[column])
        if _buckled(omega, vectors[:, column], strain, absorbing):
            if omega.imag < 0.0:   # exp(j omega t) grows; its partner decays
                rates.append(-omega.imag)
            omegas[column] = np.nan
        elif abs(omega.real) <= _OVERDAMPED_RELATIVE_REAL * abs(omega.imag):
            omegas[column] = np.nan
    return omegas, rates


def _rayleigh_polished(candidates, stiffness, mass, omega_target) -> tuple:
    """(candidates re-ranked, largest relative move of lambda, count kept unpolished) with omega from the float64
    unconjugated Rayleigh quotient lambda = v^T K v / v^T M v of each vector (stationary on a complex symmetric pencil:
    the error of a complex64-basis Ritz vector enters squared). A self-orthogonal vector (|v^T M v| below
    _SELF_ORTHOGONAL_RELATIVE |v^H M v|) or a quotient with Re omega <= 0 keeps its Ritz value (counted: the caller
    warns)."""
    polished, change, unpolished = [], 0.0, 0
    for distance, omega, pml_fraction, region_fraction, vector in candidates:
        mass_vector = _pencil_product(mass, vector)
        denominator = complex(vector @ mass_vector)
        value = math.nan
        if abs(denominator) > _SELF_ORTHOGONAL_RELATIVE * abs(complex(np.vdot(vector, mass_vector))):
            value = complex(vector @ _pencil_product(stiffness, vector)) / denominator
        quotient_omega = complex(np.sqrt(value))
        if not (np.isfinite(value) and quotient_omega.real > 0.0):
            unpolished += 1
            polished.append((distance, omega, pml_fraction, region_fraction, vector))
            continue
        change = max(change, abs(value - omega * omega) / abs(omega * omega))
        polished.append((abs(quotient_omega - omega_target), quotient_omega, pml_fraction, region_fraction, vector))
    polished.sort(key=lambda candidate: candidate[0])
    return polished, change, unpolished


def _pencil_product(matrix, vector):
    """matrix @ vector of a complex vector, a real matrix applied to its real and imaginary parts (scipy would make a
    complex copy of the matrix per product)."""
    if np.iscomplexobj(matrix.data):
        return matrix @ vector
    return matrix @ vector.real + 1j * (matrix @ vector.imag)


def _resonance(omega, pml_fraction, region_fraction, field) -> HarmonicResonance:
    """HarmonicResonance with its field scaled to 1 (real) at the first entry of largest |u|."""
    field = np.asarray(field)
    peak = int(np.argmax(np.abs(field)))
    if field.flat[peak] != 0:
        field = field / field.flat[peak]
    return HarmonicResonance(omega=complex(omega), pml_fraction=float(pml_fraction),
                             region_fraction=float(region_fraction), field=field)


def solve_system_resonances(system, target_frequency, n_resonances, *, eigen_solver=None, region_elements=None,
                            min_region_fraction=0.0, pencil='auto', label='', damped=False, buckling_cause=None):
    """solve_harmonic_resonances of a fem.harmonic / harmonic3d system's eigen pencil (Dirichlet held at 0, its window
    rows and lumped |M| energy weights; region_elements: bool per mesh element, None = no region, column or filter);
    fields in the system's full-mesh numbering (complex128, like system.values). damped: a system with a damping term
    C takes solve_damped_resonances (the quadratic eigenproblem; pencil is then ignored); else a damping term raises
    (eigen_pencil)."""
    eigen = system.eigen_pencil(region_elements, damped=damped)
    system.expect_order(eigen_solver)
    if eigen.damping is not None:
        return solve_damped_resonances(eigen.stiffness, eigen.damping, eigen.mass, target_frequency, n_resonances,
                                       eigen_solver=eigen_solver, in_window=eigen.in_window,
                                       energy_weights=eigen.energy_weights(), in_region=eigen.in_region,
                                       min_region_fraction=min_region_fraction, field_of=eigen.spread, label=label,
                                       buckling_cause=buckling_cause)
    return solve_harmonic_resonances(eigen.stiffness, eigen.mass, target_frequency, n_resonances,
                                     eigen_solver=eigen_solver, pencil=pencil, in_window=eigen.in_window,
                                     energy_weights=eigen.energy_weights(), in_region=eigen.in_region,
                                     min_region_fraction=min_region_fraction, field_of=eigen.spread, label=label,
                                     buckling_cause=buckling_cause)


def solve_damped_resonances(stiffness, damping, mass, target_frequency, n_resonances, *, eigen_solver=None,
                            symmetric=True, in_window=None, energy_weights=None, in_region=None, min_region_fraction=0.0,
                            field_of=None, pml_fraction_limit=PML_RESONANCE_FRACTION, label='', buckling_cause=None):
    """HarmonicResonanceSolve of the quadratic (K + j omega C - omega^2 M) u = 0 (viscous damping C; K, M as
    solve_harmonic_resonances, any of them complex): up to n_resonances resonances nearest target_frequency [Hz].
    Linearised in omega with x = (u, omega u): [[K, 0], [0, M]] x = omega [[-j C, M], [M, 0]] x (both blocks complex
    symmetric when K, C, M are), solved by a shift-invert search at sigma = omega_t (1 + SHIFT_RELATIVE_OFFSET) with ONE
    factor of Q = K + j sigma C - sigma^2 M of the free size n: (A - sigma B)^-1 B (z1, z2) = (x, sigma x + z1), x =
    Q^-1 (-j C z1 + M z2 + sigma M z1); theta = 1 / (omega - sigma). Every physical pair omega, -conj(omega) appears:
    _candidates keeps Re omega > 0 (overdamped, purely imaginary roots are dropped as invalid; those of negative
    stiffness come as a growing and a decaying root, counted once: _judged_roots). symmetric: K, C, M
    complex symmetric (False: a Bloch-reduced Hermitian pencil, general factor). Filters, field_of and the info as
    solve_harmonic_resonances (pencil 'damped_quadratic'); a host search on 2 n complex128 rows (the Krylov basis is
    twice the linear pencil's)."""
    from ..solvers.arpack_shift_invert import ArpackShiftInvertSolver, field_sizes, mass_sizes, pattern_combination
    started = time.perf_counter()
    eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
    target_frequency = float(target_frequency)
    if not (math.isfinite(target_frequency) and target_frequency >= 0.0):
        raise ValueError(f'resonance solve needs a finite target frequency >= 0 [Hz], got {target_frequency!r}')
    if isinstance(n_resonances, bool) or int(n_resonances) != n_resonances or n_resonances < 1:
        raise ValueError(f'n_resonances must be an integer >= 1, got {n_resonances!r}')
    n_resonances = int(n_resonances)
    stiffness, damping, mass = stiffness.tocsr(), damping.tocsr(), mass.tocsr()
    n_free = int(stiffness.shape[0])
    if not (stiffness.shape == damping.shape == mass.shape == (n_free, n_free)):
        raise ValueError(f'damped resonance solve needs square K, C, M of one shape, got {stiffness.shape}, '
                         f'{damping.shape}, {mass.shape}')
    if n_free < 4:
        raise ValueError(f'resonance solve: only {n_free} free unknowns')
    weights = _energy_weights(energy_weights, n_free)
    in_window = _row_mask(in_window, n_free, 'window')
    in_region = _row_mask(in_region, n_free, 'region')
    min_region_fraction = _min_region_fraction(min_region_fraction, in_region)
    omega_target = 2.0 * math.pi * target_frequency
    sigma = omega_target * (1.0 + SHIFT_RELATIVE_OFFSET)
    shifted = pattern_combination((stiffness, damping, mass), (1.0, 1j * sigma, -sigma * sigma))
    try:
        factorization = eigen_solver.factorize_host(shifted.tocsc().astype(np.complex128, copy=False),
                                                    symmetric=bool(symmetric))
    except RuntimeError as exc:
        raise ValueError(_singular_text(target_frequency, exc)) from None
    complex_damping = damping.astype(np.complex128, copy=False)
    complex_mass = mass.astype(np.complex128, copy=False)
    applications_before = eigen_solver.operator_applications
    eigen_seconds_before = eigen_solver.total_eigen_seconds

    def apply(vector):
        upper, lower = vector[:n_free], vector[n_free:]
        mass_upper = complex_mass @ upper
        solved = factorization.solve_host(-1j * (complex_damping @ upper) + complex_mass @ lower + sigma * mass_upper)
        return np.concatenate((solved, sigma * solved + upper))
    random = np.random.default_rng(_START_VECTOR_SEED)
    start_vector = random.standard_normal(2 * n_free) + 1j * random.standard_normal(2 * n_free)
    scale = sigma   # of the half omega u
    if not sigma:
        halves = field_sizes(apply, np.repeat((0, 1), n_free), start_vector)
        scale = float(halves[-1] / halves[0])
    sizes = mass_sizes(mass, stiffness)
    sizes = np.ones(n_free) if sizes is None else sizes
    sizes = np.concatenate((sizes, scale * sizes))
    # the mirror roots -conj(omega) lie ~2 omega_t from the shift: the nearest Ritz values are the wanted ones
    n_wanted = min(2 * n_resonances + EXTRA_EIGENVALUES, 2 * n_free - 2)
    widenings, previous_count, warnings = 0, -1, []
    try:
        while True:
            theta, vectors, _, converged = eigen_solver.eigs(apply, 2 * n_free, n_wanted, start_vector, sizes=sizes)
            theta = np.asarray(theta, dtype=np.complex128)
            usable = np.isfinite(theta) & (np.abs(theta) > _THETA_FLOOR * float(np.max(np.abs(theta), initial=0.0)))
            omegas = np.full(theta.shape, np.nan, dtype=np.complex128)
            omegas[usable] = sigma + 1.0 / theta[usable]
            omegas, buckled_rates = _judged_roots(omegas, np.asarray(vectors)[:n_free], stiffness,
                                                  in_window is not None)
            # _candidates works on lambda = omega^2 (its sqrt returns omega for Re omega > 0; Re omega <= 0 is invalid)
            squared = np.where(np.isfinite(omegas) & (omegas.real > 0.0), omegas * omegas, np.nan)
            candidates, counts = _candidates(squared, np.asarray(vectors)[:n_free], omega_target ** 2, omega_target,
                                             weights, in_window, in_region, min_region_fraction, pml_fraction_limit)
            if (len(candidates) >= n_resonances or len(candidates) == previous_count or widenings == MAX_WIDENINGS
                    or n_wanted >= 2 * n_free - 2):
                break
            previous_count = len(candidates)
            n_wanted = min(2 * n_wanted, 2 * n_free - 2)
            widenings += 1
    except BaseException:   # also a cancel: no factor outlives a failed search
        getattr(factorization, 'release', lambda: None)()
        raise
    eigen_seconds = eigen_solver.total_eigen_seconds - eigen_seconds_before
    eigen_done = time.perf_counter()
    if not converged:
        warnings.append(f'the search converged only part of {n_wanted} eigenvalues near f = {target_frequency:.6g} Hz; '
                        'resonances may be missing')
    buckling = _buckling_info(buckled_rates, buckling_cause)
    if buckled_rates:
        warnings.append(buckling_text(*buckling.values()))
    for key, text in (('static', 'static (constant) mode(s) dropped'),
                      ('invalid', 'eigenvalue(s) with Re omega <= 0 (the mirror roots, overdamped modes) or infinite '
                                  'dropped'),
                      ('pml', f'PML mode(s) (more than {pml_fraction_limit:g} of the energy outside the window) '
                              'dropped'),
                      ('region', f'resonance(s) below the region energy fraction {min_region_fraction:g} dropped')):
        if counts[key] and key != 'invalid':
            warnings.append(f'{counts[key]} {text}')
    resonances = [_resonance(omega, pml_fraction, region_fraction, vector if field_of is None else field_of(vector))
                  for _, omega, pml_fraction, region_fraction, vector in candidates[:n_resonances]]
    if len(resonances) < n_resonances:
        warnings.append(f'{len(resonances)} of {n_resonances} resonances found near f = {target_frequency:.6g} Hz: '
                        'move the target nearer or raise the number of resonances')
    info = {'n_free': n_free, 'n_requested': n_resonances, 'target_frequency': target_frequency,
            'pencil': 'damped_quadratic', 'label': label,
            'factor': getattr(factorization, 'description', 'SuperLU'),
            'factor_host_bytes': int(getattr(factorization, 'host_bytes', 0) or 0),
            'factor_device_bytes': int(getattr(factorization, 'device_bytes', 0) or 0),
            'factor_seconds': max(eigen_done - started - eigen_seconds, 0.0), 'eigen_seconds': eigen_seconds,
            'seconds': time.perf_counter() - started,
            'operator_applications': eigen_solver.operator_applications - applications_before,
            'eigenvalues_requested': n_wanted, 'eigenvalues_converged': int(np.size(theta)),
            'widenings': widenings, 'pml_resonances_dropped': counts['pml'],
            'region_resonances_dropped': counts['region'], 'region': in_region is not None,
            'min_region_fraction': min_region_fraction, 'warnings': warnings, 'single_basis': False, **buckling}
    getattr(factorization, 'release', lambda: None)()
    return HarmonicResonanceSolve(resonances=resonances, info=info)


def resonance_table(solve, selected_resonance=None) -> dict:
    """'table' result of a HarmonicResonanceSolve (RESONANCE_COLUMNS nearest the target first, several targets / a
    band: frequency order; + REGION_COLUMN when the solve had a region); extras target_frequency [Hz] (NaN for several
    shifts), selected_resonance, targets [Hz] / band (f_lo, f_hi) / expected_count (None for one target)."""
    with_region = bool(solve.info.get('region'))
    rows = []
    for number, resonance in enumerate(solve.resonances, start=1):
        row = [number, resonance.frequency, resonance.frequency_imag, resonance.q_factor, resonance.pml_fraction]
        if with_region:
            row.append(resonance.region_fraction)
        rows.append(row)
    columns = RESONANCE_COLUMNS + ((REGION_COLUMN[0],) if with_region else ())
    units = RESONANCE_UNITS + ((REGION_COLUMN[1],) if with_region else ())
    band = solve.info.get('band')
    return {'kind': 'table', 'columns': list(columns), 'units': list(units), 'rows': rows,
            'target_frequency': float(solve.info['target_frequency']), 'selected_resonance': selected_resonance,
            'targets': solve.info.get('targets'), 'band': None if band is None else list(band),
            'expected_count': solve.info.get('expected_count'), 'warnings': list(solve.info['warnings'])}
