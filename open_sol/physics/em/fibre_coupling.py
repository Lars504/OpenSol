"""Fibre-to-chip butt coupling of cross-section modes (em_modes feature 'fibre_coupling'): Gaussian and step-index LP01
fibre modes (LP01 from its Bessel dispersion relation), the power coupling of a solved mode with a fibre mode at a
lateral position, offset scans and their 1 dB alignment tolerances, the monitor and its result; host numpy (scipy
inside functions)."""
# Coupling (the normalisation of cross_section_modes.mode_overlap): eta = |c_wf c_fw| / |c_ww c_ff|, c_ab = 1/2 int
# (E_a x H_b*).z dA, the fibre mode a paraxial plane-wave field E_f = psi(r) e_p, H_f = (n_f / eta0) z x E_f with a flat
# phase front (waist at the facet). n_f and the field scale cancel, so eta = |S_E S_H| / (|C_ww| I) with S_E = sum
# E_p psi dA, S_H = sum psi H_q* dA over the Yee points of the polarisation p (x: E_x and H_y on the hi-x faces; y: E_y
# and H_x on the hi-y faces), C_ww = sum (E x H*).z dA of the mode and I = int psi^2 dA of the fibre, analytic (the
# fibre power beyond the window cannot couple). Butt coupling only: no Fresnel reflection at the facet (index
# matched), no gap diffraction, no tilt.
#   Gaussian psi = exp(-r^2 / w^2), w = MFD / 2: I = pi w^2 / 2; two Gaussians (w1x, w1y), (w2x, w2y) offset (dx, dy):
#   eta = prod over x, y of 2 w1 w2 / (w1^2 + w2^2) exp(-2 d^2 / (w1^2 + w2^2)) (gaussian_overlap).
#   LP01 of a step-index fibre (core radius a, NA, V = k0 a NA): u J1(u) / J0(u) = w K1(w) / K0(w), u^2 + w^2 = V^2;
#   psi = J0(u r / a) / J0(u) (r < a), K0(w r / a) / K0(w) (r >= a); I = pi a^2 (J1(u)^2 / J0(u)^2 + K1(w)^2 /
#   K0(w)^2). Marcuse's Gaussian w / a = 0.65 + 1.619 V^-1.5 + 2.879 V^-6 (marcuse_mode_field_radius) approximates it.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0

FIBRE_MODES = ('gaussian', 'step_index')
FIBRE_POLARIZATIONS = ('x', 'y')
LP11_CUTOFF_V = 2.404825557695773   # first zero of J0: single-mode below
FIBRE_COLUMNS = ('mode_number', 'n_eff', 'coupling', 'coupling_loss_db', 'fibre_x', 'fibre_y', 'best_coupling',
                 'best_offset_x', 'best_offset_y', 'tolerance_1db_x', 'tolerance_1db_y')
FIBRE_UNITS = ('1', '1', '1', 'dB', 'm', 'm', '1', 'm', 'm', 'm', 'm')
_EVANESCENT_POWER = 1e-3       # |mode power| [W] below which the coupling is NaN
_SUPPORT_RTOL = 1e-12          # Yee points whose |E| dA and |H| dA are below this share of their maxima are skipped
_ENTRIES_PER_CHUNK = 4_000_000   # psi evaluations per chunk of an LP01 offset scan


@dataclass(frozen=True)
class FibreMode:
    """A fibre mode: kind (FIBRE_MODES), mode_field_radius w [m] (Gaussian 1/e field radius; for step_index Marcuse's
    estimate), core_radius [m], u, w_cladding, v_number (step_index; NaN for gaussian)."""
    kind: str
    mode_field_radius: float
    core_radius: float = math.nan
    u: float = math.nan
    w_cladding: float = math.nan
    v_number: float = math.nan

    def field(self, radius):
        """psi(r) (1 on the axis) at radii r [m] (float64 array)."""
        radius = np.asarray(radius, dtype=np.float64)
        if self.kind == 'gaussian':
            return np.exp(-(radius / self.mode_field_radius) ** 2)
        from scipy.special import j0, k0
        scaled = radius / self.core_radius
        core = scaled < 1.0
        values = np.empty_like(scaled)
        values[core] = j0(self.u * scaled[core]) / j0(self.u)
        values[~core] = k0(self.w_cladding * scaled[~core]) / k0(self.w_cladding)
        return values

    @property
    def power_integral(self) -> float:
        """I = int psi^2 dA [m^2] over the whole plane."""
        if self.kind == 'gaussian':
            return 0.5 * math.pi * self.mode_field_radius ** 2
        from scipy.special import j0, j1, k0, k1
        return math.pi * self.core_radius ** 2 * ((j1(self.u) / j0(self.u)) ** 2
                                                   + (k1(self.w_cladding) / k0(self.w_cladding)) ** 2)


def gaussian_fibre(mode_field_diameter) -> FibreMode:
    """Gaussian fibre mode of mode-field diameter 2 w [m]."""
    diameter = float(mode_field_diameter)
    if not (math.isfinite(diameter) and diameter > 0.0):
        raise ValueError(f'mode_field_diameter must be finite and > 0 [m], got {mode_field_diameter!r}')
    return FibreMode('gaussian', 0.5 * diameter)


def lp01_parameters(v_number) -> tuple:
    """(u, w) of the LP01 mode at V > 0: u J1(u) K0(w) = w K1(w) J0(u) (pole-free), u in (0, min(V, j01)), by brentq to
    round-off."""
    from scipy.optimize import brentq
    from scipy.special import j0, j1, k0, k1
    v_number = float(v_number)
    if not (math.isfinite(v_number) and v_number > 0.0):
        raise ValueError(f'V number must be finite and > 0, got {v_number!r}')

    def relation(u):
        w = math.sqrt(max(v_number ** 2 - u ** 2, 0.0))
        return u * j1(u) * k0(w) - w * k1(w) * j0(u)

    upper = min(v_number, LP11_CUTOFF_V) * (1.0 - 1e-12)
    u = brentq(relation, 1e-12 * upper, upper, xtol=1e-15, rtol=4.0 * np.finfo(float).eps, maxiter=200)
    return u, math.sqrt(v_number ** 2 - u ** 2)


def marcuse_mode_field_radius(core_radius, v_number) -> float:
    """Marcuse's Gaussian fit of LP01: w = a (0.65 + 1.619 V^-1.5 + 2.879 V^-6) [m] (~1 % for 1.2 < V < 2.4)."""
    v_number = float(v_number)
    return float(core_radius) * (0.65 + 1.619 * v_number ** -1.5 + 2.879 * v_number ** -6)


def step_index_fibre(core_radius, numerical_aperture, wavelength) -> FibreMode:
    """LP01 FibreMode of a step-index fibre (core radius [m], NA = sqrt(n_core^2 - n_clad^2), vacuum wavelength [m])."""
    radius, aperture = float(core_radius), float(numerical_aperture)
    if not (math.isfinite(radius) and radius > 0.0 and math.isfinite(aperture) and aperture > 0.0):
        raise ValueError(f'step-index fibre needs core_radius > 0 [m] and numerical_aperture > 0, got {core_radius!r}, '
                         f'{numerical_aperture!r}')
    v_number = 2.0 * math.pi / float(wavelength) * radius * aperture
    u, w = lp01_parameters(v_number)
    return FibreMode('step_index', marcuse_mode_field_radius(radius, v_number), core_radius=radius, u=u, w_cladding=w,
                     v_number=v_number)


def gaussian_overlap(waists_a, waists_b, offset=(0.0, 0.0)) -> float:
    """Closed-form power coupling of two Gaussians exp(-(x / wx)^2 - (y / wy)^2) with waists (wx, wy) [m] each, offset
    (dx, dy) [m]: prod 2 w_a w_b / (w_a^2 + w_b^2) exp(-2 d^2 / (w_a^2 + w_b^2))."""
    value = 1.0
    for wa, wb, shift in zip(waists_a, waists_b, offset):
        squares = float(wa) ** 2 + float(wb) ** 2
        value *= 2.0 * float(wa) * float(wb) / squares * math.exp(-2.0 * float(shift) ** 2 / squares)
    return value


def yee_point_coordinates(edges, centres, polarization):
    """(x (nx,), y (ny,)) [m] of the Yee points of polarisation 'x' (hi-x faces: E_x, H_y) or 'y' (hi-y faces: E_y,
    H_x) from the full-grid cell edges / centres."""
    if polarization == 'x':
        return np.asarray(edges[0][1:], dtype=np.float64), np.asarray(centres[1], dtype=np.float64)
    if polarization == 'y':
        return np.asarray(centres[0], dtype=np.float64), np.asarray(edges[1][1:], dtype=np.float64)
    raise ValueError(f"fibre polarization must be one of {', '.join(FIBRE_POLARIZATIONS)}, got {polarization!r}")


def mode_cross_power(mode) -> complex:
    """C_ww = sum (E x H*).z dA of a mode over its Yee points (twice mode_overlap's c_aa)."""
    return complex(np.sum(mode.ex * np.conj(mode.hy) * mode.x_face_area)
                   - np.sum(mode.ey * np.conj(mode.hx) * mode.y_face_area))


def power_centroid(mode, edges, centres) -> tuple:
    """(x, y) [m] of the mode's power flow S_z = 1/2 Re (E x H*).z over its Yee points (the default fibre position)."""
    flow_x = 0.5 * np.real(mode.ex * np.conj(mode.hy)) * mode.x_face_area
    flow_y = -0.5 * np.real(mode.ey * np.conj(mode.hx)) * mode.y_face_area
    total = float(np.sum(flow_x) + np.sum(flow_y))
    if not total > 0.0:
        raise ValueError('fibre_coupling: the mode carries no power along +z; give fibre_x and fibre_y')
    x_points = yee_point_coordinates(edges, centres, 'x')
    y_points = yee_point_coordinates(edges, centres, 'y')
    centre_x = (float(np.sum(flow_x * x_points[0][:, None])) + float(np.sum(flow_y * y_points[0][:, None]))) / total
    centre_y = (float(np.sum(flow_x * x_points[1][None, :])) + float(np.sum(flow_y * y_points[1][None, :]))) / total
    return centre_x, centre_y


def fibre_coupling_map(mode, fibre, polarization, edges, centres, centre, offsets_x=(0.0,), offsets_y=(0.0,)):
    """Power coupling eta (n_x, n_y) float64 of a mode (CrossSectionMode fields on the full grid) with the fibre mode
    centred at centre + (offset_x[a], offset_y[b]) [m], polarisation 'x' | 'y' (module header); Gaussian scans as two
    matrix products (separable), LP01 point by point in chunks."""
    if polarization == 'x':
        e_field, h_field, area = mode.ex, mode.hy, mode.x_face_area
    elif polarization == 'y':
        e_field, h_field, area = mode.ey, mode.hx, mode.y_face_area
    else:
        raise ValueError(f"fibre polarization must be one of {', '.join(FIBRE_POLARIZATIONS)}, got {polarization!r}")
    weight_e = np.asarray(e_field * area, dtype=np.complex128)
    weight_h = np.asarray(np.conj(h_field) * area, dtype=np.complex128)
    magnitude = np.abs(weight_e) / max(float(np.max(np.abs(weight_e))), 1e-300) \
        + np.abs(weight_h) / max(float(np.max(np.abs(weight_h))), 1e-300)
    support = magnitude > _SUPPORT_RTOL
    if not np.any(support):
        return np.zeros((len(offsets_x), len(offsets_y)))
    rows, columns = np.flatnonzero(np.any(support, axis=1)), np.flatnonzero(np.any(support, axis=0))
    box = (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))
    weight_e, weight_h = weight_e[box], weight_h[box]
    x_points, y_points = yee_point_coordinates(edges, centres, polarization)
    x_points, y_points = x_points[box[0]], y_points[box[1]]
    targets_x = float(centre[0]) + np.asarray(offsets_x, dtype=np.float64)
    targets_y = float(centre[1]) + np.asarray(offsets_y, dtype=np.float64)
    if fibre.kind == 'gaussian':
        radius = fibre.mode_field_radius
        profile_x = np.exp(-((x_points[None, :] - targets_x[:, None]) / radius) ** 2)   # (n_x, box x)
        profile_y = np.exp(-((y_points[None, :] - targets_y[:, None]) / radius) ** 2)   # (n_y, box y)
        sum_e = profile_x @ weight_e @ profile_y.T
        sum_h = profile_x @ weight_h @ profile_y.T
    else:
        sum_e = np.empty((targets_x.size, targets_y.size), dtype=np.complex128)
        sum_h = np.empty_like(sum_e)
        flat_e, flat_h = weight_e.ravel(), weight_h.ravel()
        grid_x = np.repeat(x_points, y_points.size)
        grid_y = np.tile(y_points, x_points.size)
        per_chunk = max(1, _ENTRIES_PER_CHUNK // max(flat_e.size, 1))
        for index_x, target_x in enumerate(targets_x):
            for start in range(0, targets_y.size, per_chunk):
                part = targets_y[start:start + per_chunk]
                psi = fibre.field(np.hypot(grid_x[None, :] - target_x, grid_y[None, :] - part[:, None]))
                sum_e[index_x, start:start + part.size] = psi @ flat_e
                sum_h[index_x, start:start + part.size] = psi @ flat_h
    denominator = abs(mode_cross_power(mode)) * fibre.power_integral
    if denominator == 0.0:
        return np.full((targets_x.size, targets_y.size), math.nan)
    return np.abs(sum_e * sum_h) / denominator


def fibre_coupling_bytes(n_cells, scan_points, step_index, max_modes=100) -> list:
    """[(label, host bytes)] of one FibreCouplingMonitor record on a grid of n_cells (memory estimate): the weighted
    E / H arrays and point grids (~6 complex128 per cell), an LP01 chunk (radii, psi: 3 float64 per entry), the kept
    alignment maps of up to max_modes modes (float64)."""
    points = int(scan_points)
    items = [('fibre_coupling weighted mode fields (complex128)', 6 * 16 * int(n_cells)),
             (f'fibre_coupling alignment maps (up to {int(max_modes)} modes x {points} x {points}, float64)',
              8 * int(max_modes) * points * points)]
    if step_index:
        items.append(('fibre_coupling LP01 field chunk (float64)', 3 * 8 * _ENTRIES_PER_CHUNK))
    return items


def tolerance_width(offsets, couplings, best_index, drop_db=1.0) -> float:
    """Full width [m] of the offset range around couplings[best_index] whose loss stays within drop_db of it (linear
    interpolation of the dB loss between scan points); NaN when the scan does not reach drop_db on both sides."""
    offsets = np.asarray(offsets, dtype=np.float64)
    couplings = np.asarray(couplings, dtype=np.float64)
    best = couplings[best_index]
    if not (best > 0.0 and math.isfinite(best)):
        return math.nan
    with np.errstate(divide='ignore'):
        loss = 10.0 * np.log10(best / np.maximum(couplings, 1e-300))
    edges = []
    for direction in (-1, 1):
        index = best_index
        while 0 <= index + direction < offsets.size and loss[index + direction] < drop_db:
            index += direction
        following = index + direction
        if not 0 <= following < offsets.size:
            return math.nan
        share = (drop_db - loss[index]) / (loss[following] - loss[index])
        edges.append(offsets[index] + share * (offsets[following] - offsets[index]))
    return float(abs(edges[1] - edges[0]))


class FibreCouplingMonitor:
    """Fibre coupling of every mode of the last solve: fibre = a FibreMode or a callable vacuum wavelength [m] ->
    FibreMode (a step-index LP01 changes with the wavelength; called per solve), polarisation, fibre centre (fibre_x /
    fibre_y [m], None: each mode's power centroid) and an optional square offset scan of scan_points per axis over
    +-scan_range [m]."""

    def __init__(self, fibre, polarization='x', fibre_x=None, fibre_y=None, scan_range=0.0, scan_points=21):
        if polarization not in FIBRE_POLARIZATIONS:
            raise ValueError(f"fibre_coupling polarization must be one of {', '.join(FIBRE_POLARIZATIONS)}, got "
                             f'{polarization!r}')
        scan_range = float(scan_range)
        if not (math.isfinite(scan_range) and scan_range >= 0.0):
            raise ValueError(f'fibre_coupling scan_range must be finite and >= 0 [m], got {scan_range!r}')
        if int(scan_points) != scan_points or int(scan_points) < 3 or int(scan_points) % 2 == 0:
            raise ValueError(f'fibre_coupling scan_points must be an odd integer >= 3, got {scan_points!r}')
        if not (isinstance(fibre, FibreMode) or callable(fibre)):
            raise TypeError(f'fibre_coupling fibre must be a FibreMode or a callable wavelength -> FibreMode, got '
                            f'{type(fibre).__name__}')
        self._fibre_at = fibre if not isinstance(fibre, FibreMode) else (lambda wavelength: fibre)
        self.fibre = fibre if isinstance(fibre, FibreMode) else None   # the last solve's (set by record)
        self.polarization = polarization
        self.fibre_x = None if fibre_x is None else float(fibre_x)
        self.fibre_y = None if fibre_y is None else float(fibre_y)
        self.offsets = (np.linspace(-scan_range, scan_range, int(scan_points)) if scan_range > 0.0
                        else np.zeros(1))
        self.rows = None
        self.maps = None
        self.omega = None

    def record(self, physics):
        """Rows (FIBRE_COLUMNS) and alignment maps of the last solve; ValueError for mirror or periodic faces."""
        bc = physics.boundary_config
        if bc.ghost_faces or bc.periodic_x or bc.periodic_y:
            raise ValueError('fibre_coupling needs the whole, non-periodic cross-section (no mirror or periodic '
                             'faces): the fibre spot is a single, unmirrored field')
        fibre = self._fibre_at(2.0 * math.pi * C0 / float(physics.solved_omega))
        if not isinstance(fibre, FibreMode):
            raise TypeError(f'fibre_coupling: the fibre callable returned {type(fibre).__name__}, not a FibreMode')
        domain = physics.domain
        edges, centres = domain.cell_edges(), domain.cell_centers()
        scanning = self.offsets.size > 1
        middle = self.offsets.size // 2
        rows, maps = [], []
        for number, mode in enumerate(physics.modes, start=1):
            n_eff = complex(mode.n_eff).real
            if abs(float(mode.power)) < _EVANESCENT_POWER:
                rows.append([number, n_eff] + [math.nan] * (len(FIBRE_COLUMNS) - 2))
                maps.append(np.full((self.offsets.size, self.offsets.size), math.nan))
                continue
            centre = [self.fibre_x, self.fibre_y]
            if None in centre:
                centroid = power_centroid(mode, edges, centres)
                centre = [centroid[axis] if value is None else value for axis, value in enumerate(centre)]
            couplings = fibre_coupling_map(mode, fibre, self.polarization, edges, centres, centre, self.offsets,
                                           self.offsets)
            coupling = float(couplings[middle, middle])
            loss = -10.0 * math.log10(coupling) if coupling > 0.0 else math.inf
            best = [math.nan] * 5
            if scanning:
                index_x, index_y = np.unravel_index(int(np.nanargmax(couplings)), couplings.shape)
                best = [float(couplings[index_x, index_y]), float(self.offsets[index_x]), float(self.offsets[index_y]),
                        tolerance_width(self.offsets, couplings[:, index_y], index_x),
                        tolerance_width(self.offsets, couplings[index_x, :], index_y)]
            rows.append([number, n_eff, coupling, loss, float(centre[0]), float(centre[1]), *best])
            maps.append(couplings)
        self.omega, self.rows, self.maps, self.fibre = physics.solved_omega, rows, maps, fibre


def fibre_coupling_result(monitor) -> dict:
    """'table' of a FibreCouplingMonitor (FIBRE_COLUMNS, one row per mode); extras wavelength [m], fibre_mode,
    polarization, fibre_mode_field_diameter [m] (step_index: Marcuse's), v_number, and with a scan offset_x / offset_y
    (scan offsets [m]) and alignment_map (n_modes, n, n) of eta at fibre centre + (offset_x[a], offset_y[b]);
    ValueError before the first solve."""
    if monitor.rows is None:
        raise ValueError('not solved yet: fibre_coupling has no solve (run a mode_analysis or frequency_domain study)')
    result = {'kind': 'table', 'columns': list(FIBRE_COLUMNS), 'units': list(FIBRE_UNITS),
              'rows': [list(row) for row in monitor.rows], 'wavelength': float(2.0 * math.pi * C0 / monitor.omega),
              'fibre_mode': monitor.fibre.kind, 'polarization': monitor.polarization,
              'fibre_mode_field_diameter': 2.0 * monitor.fibre.mode_field_radius,
              'v_number': float(monitor.fibre.v_number)}
    if monitor.offsets.size > 1:
        result.update(offset_x=monitor.offsets.copy(), offset_y=monitor.offsets.copy(),
                      alignment_map=(np.stack(monitor.maps) if monitor.maps
                                     else np.zeros((0, monitor.offsets.size, monitor.offsets.size))))
    return result
