"""Coupled-mode SHG overlap of em_modes cross-section modes (host numpy): kappa =
int conj(e_2w) . (d : e_w e_w) dA over the chi2 region with every mode found at 2 omega, the normalised efficiency, the
phase and group velocity mismatch and, for a ring, the coupling rate g, per pump solve."""
# Modes carry 1 W (1/2 Re integral (e x h*).z dA, exp(j (omega t - beta z))), SHG P(2w)_i = eps0 sum_jk d_ijk E_j E_k
# (d = chi2 / 2, model axes). Coupled-mode theory (excitation by J = j 2w P): dB/dz = -j (2 w eps0 / 4) kappa A^2
# exp(j delta_beta z), delta_beta = Re beta(2w) - 2 Re beta(w), so P_2w = eta P_w^2 L^2 sinc^2(delta_beta L / 2) with
# eta = (w eps0 / 2)^2 |kappa|^2 [1/(W m^2)]; a uniform plane-wave mode of area A gives 8 pi^2 d^2 / (eps0 c n_w^2 n_2w
# lambda^2 A). First-order quasi phase matching (50 % duty) multiplies eta by (2 / pi)^2. The fields come from the
# mode_fields points (cell centres, or quadrature points of the triangles; the same for both frequencies).
# Mirror planes: the image of E about a plane normal to x is s (-1, 1, 1) E, s = 1 symmetric (pmc), -1 antisymmetric
# (pec); in e_j e_k the pump's s cancels. So the entry d_ijk couples only to the harmonic modes of parity s = r_i r_j
# r_k, r = (-1, 1, 1) about x and (1, -1, 1) about y: one 2 omega solve per parity that d has entries of, each entry in
# its own (parity_tensors). Nothing is left out, whatever the cut of the crystal.
# Group velocity mismatch 1 / v_g(2w) - 1 / v_g(w): two pulses of length tau separate after tau / it; the group indices
# from the stored energy of each mode (mode_fields), no further solve.
# Ring of arc length L = 2 pi |R| at the reference radius, both resonances on it and m_2w = 2 m_w (a fixed crystal: m_2w
# = 2 m_w - m*): a ring amplitude a (|a|^2 the stored energy) is A = a sqrt(v_g / L), so da_2w/dt = -j g_E a_w^2, g_E =
# (omega eps0 / 2) |kappa| v_g(w) sqrt(v_g(2w) / L) [1 / (s sqrt(J))]. Per photon g = g_E sqrt(hbar omega / 2) [rad/s], of
# H = hbar g (b a^dag^2 + h.c.): db/dt = -j g a^2, da/dt = -2 j g a^dag b, the g of nonlinear_mode_coupling.
# Bend (symmetry 2.19, s = r / R at the cell centres): z = the arc R phi at the reference x, dV = J dA dz, physical E =
# the mapped components / (h_x, h_y, h_z). 'exact' (x = r): J = s, h = (1, 1, s) (E_z = s E_phi); 'conformal' (x = the
# conformal coordinate, fields read as physical): J = s^2, h = 1, exact for the E_y family like the map itself. d stays
# in the local (radial x, vertical y, azimuthal z) frame ('local'): constant around the ring only for a d invariant
# about y. Ring crystal 'fixed' (an x-cut ring): d is given at the reference azimuth phi = 0 and the crystal stays put,
# so the local frame at phi has rows Q(phi) = (e_r, y, e_phi) = ((cos, 0, sin), (0, 1, 0), (-sin, 0, cos)) in the
# phi = 0 axes (propagation +z = +phi, centre on the -x side) and d_loc(phi) = Q Q Q : d. kappa(phi) = d_loc(phi) : T
# with the phi-free overlap tensor T_ijk = sum J A conj(h_i) p_j p_k is a trig polynomial of degree 3, kappa(phi) =
# sum_{m=-3..3} kappa_m exp(j m phi) (exact from RING_SAMPLES equidistant phi), and with z = R phi the order m is phase
# matched when delta_beta R + m = 0: the ring order m* = round(-delta_beta R) gives P_2w = eta_m* P_w^2 L^2 sinc^2(
# (delta_beta + m* / R) L / 2) over an arc L (no ring harmonic beyond |m| = 3: eta 0).
import math

import numpy as np

from ...core.constants import C0, EPS0, HBAR
from ...core.nonlinear_crystals import VOIGT_PAIRS
from ...core.wavelengths import wavelength_label
from .cross_section_modes import mode_overlap
from .guided_modes import is_guided

VOIGT_NAMES = tuple(f'd{i}{l}' for i in (1, 2, 3) for l in range(1, 7))   # d_il, i = 1 x, 2 y, 3 z (model axes)
QPM_FIRST_ORDER = (2.0 / math.pi) ** 2
PERCENT_PER_W_CM2 = 1e-2   # 1 / (W m^2) in % / (W cm^2)
SHG_OVERLAP_SERIES = ('n_eff_pump', 'n_eff_harmonic', 'delta_beta', 'coherence_length', 'poling_period', 'overlap',
                      'efficiency', 'efficiency_qpm')
SHG_OVERLAP_UNITS = ('1', '1', '1/m', 'm', 'm', 'V^2/W^1.5', '%/(W cm^2)', '%/(W cm^2)')
RING_CRYSTALS = ('local', 'fixed')
RING_ORDERS = tuple(range(-3, 4))
RING_SAMPLES = 8   # >= 7 equidistant azimuths resolve the orders -3..3 of a rank-3 tensor exactly
RING_SERIES = ('azimuthal_mismatch', 'ring_order', 'ring_mismatch', 'ring_overlap', 'ring_efficiency',
               *(f"ring_overlap_{'minus' if order < 0 else 'plus' if order > 0 else ''}{abs(order)}"
                 for order in RING_ORDERS))
RING_UNITS = ('1', '1', '1/m', 'V^2/W^1.5', '%/(W cm^2)', *('V^2/W^1.5',) * len(RING_ORDERS))
# the chosen harmonic mode, after every other series (ring_coupling: a bend only)
SHG_MODE_SERIES = ('harmonic_mode', 'harmonic_te_fraction', 'harmonic_guided', 'group_velocity_mismatch')
SHG_MODE_UNITS = ('1', '1', '1', 's/m')
# every mode found at 2 omega: `parity` only with mirror planes, the ring columns only with a bend
HARMONIC_TABLE = (('harmonic_mode', '1'), ('n_eff', '1'), ('n_eff_imag', '1'), ('guided', '1'), ('te_fraction', '1'),
                  ('shape', ''), ('overlap', 'V^2/W^1.5'), ('efficiency', '%/(W cm^2)'), ('delta_beta', '1/m'),
                  ('poling_period', 'm'), ('group_velocity_mismatch', 's/m'))
PARITY_COLUMN, FIXED_RING_COLUMNS = ('parity', ''), (('ring_order', '1'), ('ring_overlap', 'V^2/W^1.5'))
RING_COUPLING_COLUMN, CHOSEN_COLUMN = ('ring_coupling', 'rad/s'), ('chosen', '')
MIRROR_SIGNS = {'x': (-1, 1, 1), 'y': (1, -1, 1)}   # r of the module header
PARITY_KINDS = {1: 'symmetric', -1: 'antisymmetric'}
NEGLIGIBLE_ENTRY = 1e-9        # d entries below this share of the largest count as zero (a rotated tensor's rounding)
CANCELLED_OVERLAP = 1e-6       # |kappa| below this share of int |e_2w| |d| |e_w|^2: the integral cancels by symmetry
WEAK_CHOICE = 1e-3             # a mode chosen by number with less than this share of the largest overlap is pointed out
SAME_MODE_OVERLAP = 0.5        # mode_overlap between wavelengths below which the chosen mode is another one
_E_COMPONENTS = ('ex', 'ey', 'ez')


def voigt_tensor(values):
    """(3, 3, 3) float64 d_ijk [m/V] in model axes from {d_il name: value} (missing names = 0), d_ijk = d_ikj."""
    tensor = np.zeros((3, 3, 3))
    for name in VOIGT_NAMES:
        value = float(values.get(name, 0.0))
        i, (j, k) = int(name[1]) - 1, VOIGT_PAIRS[int(name[2]) - 1]
        tensor[i, j, k] = tensor[i, k, j] = value
    return tensor


def second_order_polarization(d_tensor, fields):
    """P / eps0 = sum_jk d_ijk E_j E_k [V/m] (the SHG phasor) of complex fields (3, ...)."""
    return np.einsum('ijk,j...,k...->i...', d_tensor, fields, fields)


def bend_point_factors(bend, x):
    """(volume J (n,), field (3, n) = 1 / h) of the overlap at positions x [m] for a cross_section_modes bend tuple
    (radius, reference_x, x_edges, model) or None (all 1): module header."""
    x = np.asarray(x, dtype=np.float64)
    volume, field = np.ones(x.size), np.ones((3, x.size))
    if bend is None or float(bend[0]) == 0.0:
        return volume, field
    radius, reference_x, _x_edges, model = bend
    scale = 1.0 + (x - float(reference_x)) / float(radius)
    if model == 'conformal':
        return scale ** 2, field
    if model != 'exact':
        raise ValueError(f"bend model must be 'exact' or 'conformal', got {model!r}")
    field[2] = 1.0 / scale
    return scale, field


def turning_share(d_tensor) -> float:
    """Largest change of an entry of d_tensor, as a share of its largest one, when it turns about y by a generic angle:
    0 for a crystal that looks the same from every point of a ring."""
    d_tensor = np.asarray(d_tensor, dtype=np.float64)
    largest = float(np.max(np.abs(d_tensor)))
    turned = rotated_tensor(d_tensor, ring_frame(0.7))   # rad, no symmetry angle of a crystal class
    return float(np.max(np.abs(turned - d_tensor))) / largest if largest > 0.0 else 0.0


def d_text(d_tensor) -> str:
    """'d11 = -2.52e-11, ... m/V (model axes)' of the nonzero d_il of a (3, 3, 3) d."""
    d_tensor = np.asarray(d_tensor, dtype=np.float64)
    shown = NEGLIGIBLE_ENTRY * float(np.max(np.abs(d_tensor)))
    entries = [f'd{i + 1}{l + 1} = {d_tensor[i, j, k]:.4g}' for i in range(3) for l, (j, k) in enumerate(VOIGT_PAIRS)
               if abs(d_tensor[i, j, k]) > shown]
    return (', '.join(entries) or 'every d_il = 0') + ' m/V (model axes: x, y across the guide, z along it)'


def _tensor_sum(weight, harmonic, pump):
    """Complex (3, 3, 3) T_ijk = sum weight conj(harmonic_i) pump_j pump_k of weights (n,) and fields (3, n)."""
    products = np.stack([weight * pump[j] * pump[k] for j in range(3) for k in range(3)])
    return (np.conj(harmonic) @ products.T).reshape(3, 3, 3)


def overlap_tensor(pump_centres, harmonic_centres, area, bend=None):
    """Complex (3, 3, 3) T_ijk = sum J area conj(e_2w,i) e_w,j e_w,k [V^2/W^1.5 per m/V] of centre-field dicts (ex, ey,
    ez) on a grid, physical components of a bend (bend_point_factors); area (nx, ny) [m^2] = the chi2 cells (0
    elsewhere)."""
    area = np.asarray(area, dtype=np.float64)
    if bend is None:
        x = np.zeros(area.size)
    else:
        edges = np.asarray(bend[2], dtype=np.float64)
        x = np.repeat(0.5 * (edges[:-1] + edges[1:]), area.shape[1])
    volume, field = bend_point_factors(bend, x)
    pump, harmonic = (np.stack([np.ravel(centres[name]) for name in _E_COMPONENTS]) * field
                      for centres in (pump_centres, harmonic_centres))
    return _tensor_sum(area.ravel() * volume, harmonic, pump)


def parity_tensors(d_tensor, axes) -> dict:
    """{harmonic parity per mirror axis (+-1, ...): the entries of d_tensor that couple to it} for mirror planes normal
    to `axes` (module header); without planes {(): d_tensor}."""
    d_tensor = np.asarray(d_tensor, dtype=np.float64)
    signs = [np.einsum('i,j,k->ijk', *(np.array(MIRROR_SIGNS[axis]),) * 3) for axis in axes]
    found = {}
    largest = float(np.max(np.abs(d_tensor)))
    for entry in np.argwhere(np.abs(d_tensor) > NEGLIGIBLE_ENTRY * largest):
        entry = tuple(entry)
        part = found.setdefault(tuple(int(sign[entry]) for sign in signs), np.zeros((3, 3, 3)))
        part[entry] = d_tensor[entry]
    return dict(sorted(found.items(), reverse=True)) or {(1,) * len(signs): d_tensor}


def shg_overlap(pump_centres, harmonic_centres, d_tensor, area, bend=None):
    """kappa = sum J area conj(e_2w) . (d : e_w e_w) = d : T [V^2/W^1.5] (overlap_tensor arguments)."""
    return complex(np.sum(np.asarray(d_tensor) * overlap_tensor(pump_centres, harmonic_centres, area, bend)))


def ring_frame(phi):
    """(3, 3) rows = the local (e_r, y, e_phi) axes at azimuth phi [rad] in the phi = 0 model axes (module header)."""
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotated_tensor(d_tensor, rotation):
    """d'_ijk = Q_ia Q_jb Q_kc d_abc of a (3, 3, 3) tensor for rotation rows Q (3, 3)."""
    return np.einsum('ia,jb,kc,abc->ijk', rotation, rotation, rotation, d_tensor)


def ring_harmonics(d_tensor, overlap):
    """{m: kappa_m} for m in RING_ORDERS of kappa(phi) = (Q(phi) Q Q : d) : T = sum_m kappa_m exp(j m phi): a crystal
    fixed around the ring (d at phi = 0), overlap T = overlap_tensor (module header)."""
    phis = 2.0 * math.pi * np.arange(RING_SAMPLES) / RING_SAMPLES
    samples = np.array([np.sum(rotated_tensor(d_tensor, ring_frame(phi)) * overlap) for phi in phis])
    return {order: complex(np.mean(samples * np.exp(-1j * order * phis))) for order in RING_ORDERS}


def ring_row(delta_beta, radius, harmonics, omega):
    """RING_SERIES values: delta_beta R, the nearest order m* = round(-delta_beta R) (NaN beyond |3|: no harmonic),
    delta_beta + m* / R, |kappa_m*| and its efficiency [%/(W cm^2)] (0 beyond |3|), then |kappa_m| per RING_ORDERS."""
    mismatch = delta_beta * radius
    order = int(round(-mismatch)) if math.isfinite(mismatch) else None
    if order is None or abs(order) > RING_ORDERS[-1]:
        head = [mismatch, math.nan, math.nan, 0.0, 0.0]
    else:
        kappa = harmonics[order]
        head = [mismatch, float(order), delta_beta + order / radius, abs(kappa),
                shg_efficiency(kappa, omega) * PERCENT_PER_W_CM2]
    return head + [abs(harmonics[order_m]) for order_m in RING_ORDERS]


def shg_efficiency(kappa, omega):
    """Phase-matched normalised SHG efficiency (omega eps0 / 2)^2 |kappa|^2 [1/(W m^2)] at pump omega [rad/s]."""
    return (0.5 * omega * EPS0) ** 2 * abs(kappa) ** 2


def ring_coupling(kappa, omega, radius, pump_group_index, harmonic_group_index):
    """Second-harmonic coupling rate g [rad/s] per photon of a ring of radius [m] (module header)."""
    length = 2.0 * math.pi * abs(float(radius))
    per_energy = (0.5 * omega * EPS0 * abs(kappa) * C0 / pump_group_index
                  * math.sqrt(C0 / harmonic_group_index / length))
    return per_energy * math.sqrt(0.5 * HBAR * omega)


def _zeros_along(position, across, values, across_peak, width):
    """Sign changes of real `values` along `position` in the strip |across - across_peak| <= width."""
    strip = np.abs(across - across_peak) <= width
    order = np.argsort(position[strip], kind='stable')
    line = values[strip][order]
    line = line[np.abs(line) > 0.1 * np.max(np.abs(line), initial=0.0)]
    return int(np.count_nonzero(np.diff(np.sign(line))))


def mode_shape(points, fields, te_fraction, mirror_kinds=None) -> str:
    """'TE00', 'TM20', ...: the larger transverse E component and its sign changes along x and y through its peak (a
    label to recognise a mode by; a hybrid mode's is rough). fields: of points.read; mirror_kinds: {face: symmetric |
    antisymmetric} of the mode's solve, whose images count."""
    horizontal = te_fraction >= 0.5
    values = fields['ex' if horizontal else 'ey']
    peak = int(np.argmax(np.abs(values)))
    values = np.real(values * np.conj(values[peak]))
    axes = {'x': points.x, 'y': points.y}
    zeros = {}
    for axis, other in (('x', 'y'), ('y', 'x')):
        width = 0.02 * np.ptp(axes[other])
        zeros[axis] = _zeros_along(axes[axis], axes[other], values, axes[other][peak], width)
        for face, kind in (mirror_kinds or {}).items():
            if face[0] == axis:   # the image repeats the zeros; an odd component has one more on the plane
                component = MIRROR_SIGNS[axis][0 if horizontal else 1]
                zeros[axis] = 2 * zeros[axis] + int((1 if kind == 'symmetric' else -1) * component < 0)
    return f"{'TE' if horizontal else 'TM'}{zeros['x']}{zeros['y']}"


def shg_row(pump_mode, harmonic_mode, kappa):
    """SHG_OVERLAP_SERIES values of a mode pair (pump at omega, harmonic at 2 omega) with overlap kappa; lengths NaN at
    delta_beta = 0."""
    delta_beta = complex(harmonic_mode.beta).real - 2.0 * complex(pump_mode.beta).real
    efficiency = shg_efficiency(kappa, pump_mode.omega) * PERCENT_PER_W_CM2
    coherence = math.pi / abs(delta_beta) if delta_beta != 0.0 else math.nan
    return [complex(pump_mode.n_eff).real, complex(harmonic_mode.n_eff).real, delta_beta, coherence, 2.0 * coherence,
            abs(kappa), efficiency, QPM_FIRST_ORDER * efficiency]


class _HarmonicMode:
    """One 2 omega mode of a solve with its overlap: mode, parity ((+-1, ...) about the mirror axes), mirror_kinds, tensor
    T (overlap_tensor), d (the entries of its parity), share (|kappa| / int |e_2w| |d| |e_w|^2), shape."""

    def __init__(self, mode, parity, mirror_kinds, tensor, d_tensor, scale, shape, group_index):
        self.mode, self.parity, self.mirror_kinds = mode, parity, mirror_kinds
        self.tensor, self.d_tensor = tensor, d_tensor
        self.kappa = complex(np.sum(d_tensor * tensor))
        self.share = abs(self.kappa) / scale if scale > 0.0 else 0.0
        self.shape, self.group_index = shape, group_index


class ShgOverlapMonitor:
    """SHG overlap of pump mode `pump_mode` with the modes of a 2 omega solve the monitor runs after every em_modes
    solve (host): one series row per solved omega for the chosen one, harmonic_mode (its number in the 2 omega table) or
    None, the guided mode of the largest overlap, and the table of all of them at the last solve. d_source: text on where
    d comes from; cell_mask = host bool
    chi2 cells (nx, ny) or elements; ring_crystal 'fixed' (a bend only) appends RING_SERIES, a bend ring_coupling."""

    def __init__(self, d_tensor, cell_mask, pump_mode=1, harmonic_mode=None, n_harmonic_modes=4,
                 harmonic_n_eff_guess=None, ring_crystal='local', bent=False, d_source=''):
        self.d_source = d_source
        self.d_tensor = np.asarray(d_tensor, dtype=np.float64)
        self.cell_mask = np.asarray(cell_mask, dtype=bool)
        self.pump_mode = int(pump_mode)
        self.harmonic_mode = None if harmonic_mode is None else int(harmonic_mode)
        self.n_harmonic_modes = int(n_harmonic_modes)
        self.harmonic_n_eff_guess = harmonic_n_eff_guess
        if self.n_harmonic_modes < 1 or self.pump_mode < 1 or not 1 <= (self.harmonic_mode or 1) <= self.n_harmonic_modes:
            raise ValueError(f'shg_overlap: pump_mode >= 1 and 1 <= harmonic_mode <= n_harmonic_modes needed, got '
                             f'{self.pump_mode}, {self.harmonic_mode}, {self.n_harmonic_modes}')
        if ring_crystal not in RING_CRYSTALS:
            raise ValueError(f'shg_overlap: ring_crystal must be one of {RING_CRYSTALS}, got {ring_crystal!r}')
        if ring_crystal == 'fixed' and not bent:
            raise ValueError("shg_overlap ring_crystal 'fixed' needs a bend (bend_radius != 0): the crystal turns "
                             'relative to the guide only around a ring')
        self.ring_crystal, self.bent = ring_crystal, bool(bent)
        fixed = ring_crystal == 'fixed'
        self.series = (SHG_OVERLAP_SERIES + (RING_SERIES if fixed else ()) + SHG_MODE_SERIES
                       + ((RING_COUPLING_COLUMN[0],) if bent else ()))
        self.units = (SHG_OVERLAP_UNITS + (RING_UNITS if fixed else ()) + SHG_MODE_UNITS
                      + ((RING_COUPLING_COLUMN[1],) if bent else ()))
        self._records = {}     # pump omega [rad/s] -> self.series values
        self._shapes = {}      # pump omega -> shape of the chosen mode
        self._followed = None  # (_HarmonicMode, its number, wavelength text) chosen at the last solve
        self.table = None      # (columns, units, rows) of the last solve
        self.n_harmonic_solves = 0

    def clear(self):
        """Drop every row (a rerun of a reused sweep build starts afresh)."""
        self._records, self._shapes, self._followed, self.table = {}, {}, None, None

    def record(self, physics):
        """Solve the 2 omega modes of physics' current materials (per parity with mirror planes), then the table and the
        row of the chosen pair (NaN when a mode is missing, with a runtime warning)."""
        omega = float(physics.solved_omega)
        wavelength = wavelength_label(2.0 * math.pi * C0 / omega)
        label = f'{wavelength} shg_overlap'
        self.table = None
        self._records[omega] = [math.nan] * len(self.series)
        self._shapes[omega] = ''
        if self.pump_mode > len(physics.modes):
            physics.runtime_warnings.append(f'{label}: pump mode {self.pump_mode} not found ({len(physics.modes)} '
                                            f'modes): NaN row')
            return
        pump = physics.modes[self.pump_mode - 1]
        if not physics.guided[self.pump_mode - 1]:
            physics.runtime_warnings.append(f'{label}: pump mode {self.pump_mode} is not guided (mode table, guided = '
                                            '0): its overlap depends on the window')
        found, leak_index = self._harmonic_modes(physics, pump, omega, label)
        if self.harmonic_mode is not None:
            chosen = self.harmonic_mode - 1 if self.harmonic_mode <= len(found) else None
        else:   # the largest overlap, of the guided modes when there are any
            strengths = [(is_guided(entry.mode, leak_index), self._strength(entry, pump, physics.bend)) for entry in found]
            chosen = max(range(len(found)), key=strengths.__getitem__) if found else None
        if chosen is None:
            wanted = 'no mode' if self.harmonic_mode is None else f'harmonic mode {self.harmonic_mode} not'
            physics.runtime_warnings.append(f'{label}: {wanted} found ({len(found)} modes at 2 omega): NaN row (set '
                                            'harmonic_n_eff_guess or raise n_harmonic_modes)')
            return
        rows = [self._values(entry, pump, physics.bend, number, is_guided(entry.mode, leak_index), number - 1 == chosen)
                for number, entry in enumerate(found, start=1)]
        self.table = self._table(rows)
        self._records[omega] = [rows[chosen][name] for name in self.series]
        self._shapes[omega] = found[chosen].shape
        self._tell(physics, label, found, chosen, pump)
        self._follow(physics, label, wavelength, found[chosen], chosen + 1)

    def _harmonic_modes(self, physics, pump, omega, label):
        """([_HarmonicMode] of every parity, guided ones first, each group by descending Re beta^2, the leak index at 2
        omega)."""
        points = physics.mode_points()
        inside = points.on(self.cell_mask)
        volume, field = bend_point_factors(physics.bend, points.x[inside])
        weight = points.weights[inside] * volume

        def electric(fields):
            return np.stack([fields[name][inside] for name in _E_COMPONENTS]) * field

        pump_field = electric(points.read(pump))
        mirrors = physics.mirror_kinds()   # {face: symmetric | antisymmetric}
        axes = sorted({face[0] for face in mirrors})
        found, leak_index = [], None
        for parity, d_tensor in parity_tensors(self.d_tensor, axes).items():
            kinds = {face: PARITY_KINDS[parity[axes.index(face[0])]] for face in mirrors}
            solve = physics.solve_detached(2.0 * omega, self.n_harmonic_modes, self.harmonic_n_eff_guess, mirrors=kinds)
            self.n_harmonic_solves += 1
            leak_index = max(filter(None, (leak_index, solve.info['leak_index'])), default=None)
            text = f" ({', '.join(f'{face} {kind}' for face, kind in kinds.items())})" if kinds else ''
            for warning in solve.info['warnings']:
                if warning not in physics.finalize_warnings:
                    physics.log_once(f'{label}, second harmonic{text}', warning)
            magnitude = np.einsum('ijk,jn,kn->in', np.abs(d_tensor), np.abs(pump_field), np.abs(pump_field))
            for mode in solve.modes:
                fields = points.read(mode)
                harmonic = electric(fields)
                found.append(_HarmonicMode(mode, parity, kinds, _tensor_sum(weight, harmonic, pump_field), d_tensor,
                                           float(np.sum(weight * np.sum(np.abs(harmonic) * magnitude, axis=0))),
                                           mode_shape(points, fields, mode.te_fraction, kinds), points.group_index(mode)))
        self._pump_group_index = points.group_index(pump)
        found.sort(key=lambda entry: (not is_guided(entry.mode, leak_index), -complex(entry.mode.beta ** 2).real))
        return found, leak_index

    def _ring(self, entry, pump, bend):
        """The RING_SERIES values of a fixed crystal."""
        delta_beta = complex(entry.mode.beta).real - 2.0 * complex(pump.beta).real
        return dict(zip(RING_SERIES, ring_row(delta_beta, float(bend[0]), ring_harmonics(entry.d_tensor, entry.tensor),
                                              pump.omega)))

    def _strength(self, entry, pump, bend):
        """The overlap by which the largest is chosen: |kappa|, of a fixed crystal its largest ring harmonic."""
        if self.ring_crystal != 'fixed':
            return abs(entry.kappa)
        return max(map(abs, ring_harmonics(entry.d_tensor, entry.tensor).values()))

    def _values(self, entry, pump, bend, number, guided, chosen) -> dict:
        """Every series and table value of one harmonic mode by name."""
        mode, n_eff = entry.mode, complex(entry.mode.n_eff)
        values = dict(zip(SHG_OVERLAP_SERIES, shg_row(pump, mode, entry.kappa)))
        kappa = entry.kappa
        if self.ring_crystal == 'fixed':
            ring = self._ring(entry, pump, bend)
            kappa = ring['ring_overlap']
            values.update(ring)
        if self.bent:
            values['ring_coupling'] = ring_coupling(kappa, pump.omega, bend[0], self._pump_group_index,
                                                    entry.group_index)
        parity = ', '.join(f'{face} {kind}' for face, kind in entry.mirror_kinds.items())
        values.update(harmonic_mode=number, n_eff=n_eff.real, n_eff_imag=n_eff.imag, guided=float(guided),
                      te_fraction=float(mode.te_fraction), harmonic_te_fraction=float(mode.te_fraction),
                      harmonic_guided=float(guided), shape=entry.shape, parity=parity, chosen=chosen,
                      group_velocity_mismatch=(entry.group_index - self._pump_group_index) / C0)
        return values

    def _table(self, rows):
        columns = [*HARMONIC_TABLE]
        if any(row['parity'] for row in rows):
            columns.append(PARITY_COLUMN)
        if self.ring_crystal == 'fixed':
            columns += FIXED_RING_COLUMNS
        columns += [RING_COUPLING_COLUMN] * self.bent + [CHOSEN_COLUMN]
        return ([name for name, _ in columns], [unit for _, unit in columns],
                [[row[name] for name, _ in columns] for row in rows])

    def _tell(self, physics, label, found, chosen, pump):
        """Warnings on a chosen mode that hardly couples."""
        entry, strengths = found[chosen], [self._strength(other, pump, physics.bend) for other in found]
        best = int(np.argmax(strengths))
        if self.harmonic_mode is None and entry.share < CANCELLED_OVERLAP and strengths[chosen] > 0.0:
            physics.log_once(label, f'none of the {len(found)} modes found at 2 omega couples to the pump (largest '
                                    f'overlap {strengths[chosen]:.2g} V^2/W^1.5, {entry.share:.1g} of what the field strengths '
                                    'allow): the integral cancels by symmetry. Raise n_harmonic_modes, or check which '
                                    'd_il the polarisations need')
        elif self.harmonic_mode is not None and strengths[chosen] < WEAK_CHOICE * strengths[best]:
            physics.log_once(label, f'harmonic mode {chosen + 1} ({entry.shape}) has {strengths[chosen]:.2g} V^2/W^1.5 of '
                                    f'overlap, mode {best + 1} ({found[best].shape}) {strengths[best]:.2g}: leave '
                                    'harmonic_mode empty to take the largest')

    def _follow(self, physics, label, wavelength, entry, number):
        """A warning when the chosen mode is another one than at the solve before."""
        before, self._followed = self._followed, (entry, number, wavelength)
        if before is None:
            return
        previous, old_number, old_wavelength = before
        same = (previous.parity == entry.parity and previous.mode.ex.shape == entry.mode.ex.shape
                and mode_overlap(previous.mode, entry.mode) >= SAME_MODE_OVERLAP)
        if not same:
            physics.runtime_warnings.append(
                f'{label}: the chosen harmonic mode changes to another one, number {old_number} ({previous.shape}, n_eff '
                f'{complex(previous.mode.n_eff).real:.5g}) at {old_wavelength}, number {number} ({entry.shape}, n_eff '
                f'{complex(entry.mode.n_eff).real:.5g}) here: the series follow no single mode across this step')

    def recorded(self):
        """(omega float64 in ascending wavelength order, float64 (n, len(self.series)) rows, shape of the chosen mode per
        omega); ValueError before the first solve."""
        if not self._records:
            raise ValueError('not solved yet: the SHG overlap has no solve (run a mode_analysis or frequency_domain '
                             'study)')
        omegas = sorted(self._records, reverse=True)
        return (np.array(omegas, dtype=np.float64),
                np.array([self._records[omega] for omega in omegas], dtype=np.float64),
                [self._shapes[omega] for omega in omegas])


def _mode_text(row) -> str:
    """One line on a harmonic table row ({column: value}) for the run log."""
    text = (f"harmonic mode {row['harmonic_mode']} ({row['shape']}, n_eff {row['n_eff']:.5g}, "
            + (f"{row['parity']}, " if row.get('parity') else '')
            + f"overlap {row['overlap']:.3g} V^2/W^1.5, {row['efficiency']:.3g} %/(W cm^2), phase mismatch "
            f"{row['delta_beta']:.4g} 1/m, poling period {row['poling_period'] * 1e6:.4g} um, group velocity mismatch "
            f"{row['group_velocity_mismatch'] * 1e12:.3g} ps/m")
    if 'ring_coupling' in row:
        text += f", ring g / 2 pi {row['ring_coupling'] / (2.0 * math.pi):.3g} Hz"
    return text + ')'


def shg_overlap_result(monitor) -> dict:
    """'xy' of a ShgOverlapMonitor vs ascending pump wavelength [m]: monitor.series; extras frequency, wavelength,
    pump_mode, harmonic_mode (None: the largest overlap), harmonic_shape (per wavelength), 'table' (columns, units, rows:
    every mode at 2 omega of the last solve), picked (what names the chosen mode of the last solve: a sweep tells where it
    changes), notes."""
    omegas, values, shapes = monitor.recorded()
    frequency = omegas / (2.0 * math.pi)
    wavelength = C0 / frequency
    result = {'kind': 'xy', 'x': wavelength, 'x_label': 'Pump wavelength', 'x_unit': 'm',
              'y_label': 'SHG efficiency', 'series': {name: values[:, column]
                                                      for column, name in enumerate(monitor.series)},
              'series_units': dict(zip(monitor.series, monitor.units)), 'frequency': frequency,
              'wavelength': wavelength.copy(), 'pump_mode': monitor.pump_mode, 'harmonic_mode': monitor.harmonic_mode,
              'harmonic_shape': shapes, 'd_source': monitor.d_source}
    if monitor.table is not None:
        columns, units, rows = monitor.table
        result['table'] = {'columns': columns, 'units': units, 'rows': [list(row) for row in rows]}
        chosen = next(dict(zip(columns, row)) for row in rows if row[-1])
        result['picked'] = ' '.join(filter(None, ('harmonic mode', chosen['shape'], chosen.get('parity', ''))))
        how = 'the largest overlap' if monitor.harmonic_mode is None else 'by number'
        result['notes'] = [f'{monitor.d_source or "d as typed"}: {d_text(monitor.d_tensor)}',
                           f'{_mode_text(chosen)}, chosen ({how}) of {len(rows)} found at 2 omega; all of them: rows() of '
                           'this feature']
    return result
