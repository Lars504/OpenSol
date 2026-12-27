"""Vacuum coupling rates between solved optical resonances of 2D FDFD physics (em_fdfd_ez / _hz, tensor grids): chi2
parametric rates (degenerate and non-degenerate), Kerr self-, cross-phase and four-wave-mixing rates per photon, and the
parametric threshold and doubly resonant second-harmonic efficiency they give; host numpy on the interior window rows
of the eigen solves (the nonlinear_mode_coupling feature)."""
# Fields (exp(+j omega t) phasors, eigenfrequency.py): a resonance u (Resonance.field, 1 at its first largest cell) has
# the cell-centre E = (0, 0, u) (ez), or (E_x, E_y, 0) (hz: E_x on the hi-y faces and E_y on the hi-x faces from the
# curl at the target omega_t times omega_t / omega (complex), as the loss budget's ports, then the mean of each cell's
# two faces: harmonic.face_mean_at_centres). Rows: W of resonance_budget (interior window rows, free), so the cell areas
# D and the energy are the loss budget's: U' = energy_constant |Re sum_W D M |u|^2| [J/m] (ez eps0 / 2 with M = eps, hz
# mu0 / 2 with M = mu: electric + magnetic at resonance). The 2D cavity is a slab of out-of-plane length L with the
# field uniform along it: U = U' L, and every integral below is L sum_W (...) D.
# Quantisation: E(r, t) = c (conj(E) a + E a^dag), c = sqrt(hbar omega / (4 U' L)), omega = Re omega (the classical
# field Re(A E e^{j omega t}) stores U' L |A|^2 = hbar omega n, so A / 2 = c alpha^*): the a-coefficient is c conj(E).
# chi2: H = -(2 / 3) eps0 integral d_ijk E_i E_j E_k dV (d = chi2 / 2 [m/V], model axes: ez's field is z). Only the
# fully symmetric (Kleinman) part d_K enters a Hamiltonian (the validation warns for a d that is not symmetric). Pump p
# = the partner physics' mode, signal s (and idler i) = modes of this physics:
#   degenerate     H = hbar g (a_p a_s^dag^2 + h.c.), 3 placements of the pump index:
#                  hbar g = -2 eps0 c_p c_s^2 L sum_W d_K,ijk conj(E_p,i) E_s,j E_s,k D
#   non-degenerate H = hbar g (a_p a_s^dag a_i^dag + h.c.), 3! placements:
#                  hbar g = -4 eps0 c_p c_s c_i L sum_W d_K,ijk conj(E_p,i) E_s,j E_i,k D
# g is complex (the overlap's phase: |g| and arg g are reported, the phase only sets the squeezing angle); |g| ~ L^-1/2.
# Convention of quantum/parametric.py: a pump amplitude alpha_p gives the DPO gain eps = 2 |g| |alpha_p| (its H term
# (eps / 2) a^dag^2), sigma = eps / (kappa_s / 2) = sqrt(P / P_th); the NOPO gain |g| |alpha_p|, sigma = 2 |g|
# |alpha_p| / sqrt(kappa_s kappa_i). Pump on resonance through its port (kappa ENERGY rates, kappa_pe the port's):
# |alpha_p|^2 = 4 kappa_pe P / (hbar omega_p kappa_p^2), so
#   P_th = hbar omega_p kappa_p^2 kappa_s^2 / (64 |g|^2 kappa_pe)          (degenerate)
#   P_th = hbar omega_p kappa_p^2 kappa_s kappa_i / (16 |g|^2 kappa_pe)    (non-degenerate)
# Classical check, doubly resonant SHG with the same g (d alpha_p / dt = -(kappa_p / 2) alpha_p - j g alpha_s^2: steady
# |alpha_p| = 2 |g| |alpha_s|^2 / kappa_p, |alpha_s|^2 = 4 kappa_se P_s / (hbar omega_s kappa_s^2), P_2 = hbar omega_p
# kappa_pe |alpha_p|^2):
#   eta_SHG = P_2 / P_s^2 = 64 |g|^2 omega_p kappa_se^2 kappa_pe / (hbar omega_s^2 kappa_s^4 kappa_p^2)  [1/W]
# so eta_SHG P_th = (omega_p kappa_se / (omega_s kappa_s))^2 (4 (kappa_se / kappa_s)^2 at omega_p = 2 omega_s) whatever
# g is: the table's two columns are one number seen from both sides. Both are on resonance and perfectly matched; the
# frequency_mismatch column says how far the solved modes are from it (the formulas ignore it).
# Kerr: isotropic chi3_ijkl = chi3 (d_ij d_kl + d_ik d_jl + d_il d_jk) / 3, chi3 = (4 / 3) eps0 C0 n0^2 n2 (n0^2 = Re
# eps of this physics' cells, n2 [m^2/W] at this physics' wavelength), H = -(eps0 chi3 / 4) integral (E.E)^2 dV,
# normal ordered (the vacuum terms dropped):
#   self   H = (hbar K / 2) a^dag^2 a^2 (omega(n) = omega + K n),
#          K = -(4 eps0^2 C0 / hbar) c^4 L sum_W n0^2 n2 (2 |E|^4 + |E.E|^2) / 3 D
#          (uniform scalar field: K = -hbar omega^2 C0 n2 / (n0^2 V_Kerr), V_Kerr = L (sum |E|^2 D)^2 / sum |E|^4 D)
#   cross  H = hbar K_12 a_1^dag a_1 a_2^dag a_2,
#          K_12 = -(8 eps0^2 C0 / hbar) c_1^2 c_2^2 L sum_W n0^2 n2 (|E_1|^2 |E_2|^2 + |E_1.E_2|^2
#                 + |E_1.E_2^*|^2) / 3 D
#          (= 2 K for one field: 8 of the 24 orderings per pairing)
#   FWM    H = hbar g (a_p^2 a_s^dag a_i^dag + h.c.),
#          hbar g = -4 eps0^2 C0 c_p^2 c_s c_i L sum_W n0^2 n2 [(E_p^*.E_p^*)(E_s.E_i) + 2 (E_p^*.E_s)(E_p^*.E_i)] / 3 D
#          (= K for equal overlaps: quantum.parametric kerr_parametric_pair's Hamiltonian)
# Positive n2 gives K < 0 (red shift with photon number). K ~ 1 / L.
import cmath
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0, HBAR
from ...core.model_check import model_check_of
from ...model.definition_quantum import (NONLINEAR_COUPLING_COLUMNS, NONLINEAR_COUPLING_UNITS, OPTICAL_MODE_PARAM,
                                         PARTNER_MODE_PARAM, PARTNER_PHYSICS_PARAM, hz_to_rad, rad_to_hz)
from .eigenfrequency import q_is_bound

CHI2_DEGENERATE, CHI2_NONDEGENERATE, KERR = 'chi2_degenerate', 'chi2_nondegenerate', 'kerr'
PROCESSES = (CHI2_DEGENERATE, CHI2_NONDEGENERATE, KERR)
CHI2_PROCESSES = (CHI2_DEGENERATE, CHI2_NONDEGENERATE)
IDLER_MODE_PARAM = 'idler_mode'
MODE_FIELD_PHASE = 'nonlinear coupling mode fields'   # device transient phase of the hz face fields (memory estimates)
MODE_FIELD_BYTES = 48            # host bytes per window row of one stored mode: (3,) complex128
KLEINMAN_TOLERANCE = 1e-9        # max |d - d_K| / max |d| above which the validation warns
ISOTROPY_TOLERANCE = 1e-12       # hz: |eps_xx - eps_yy| / |eps_xx| (and eps_xy, gyration) of an isotropic Kerr cell
_EXTERNAL_ROUNDING = 1e-12       # kappa_external may exceed kappa by this relative round-off (the seam's rule)


@dataclass(frozen=True, eq=False)
class ModeWindow:
    """The rows one eigen solve keeps fields on: W of resonance_budget and per row the cell area and n0^2."""
    rows: np.ndarray          # bool (nx * ny,) full-grid flat W rows
    areas: np.ndarray         # float64 (n_W,) cell areas D [m^2]
    n0_squared: np.ndarray    # float64 (n_W,) Re eps (ez) / (Re eps_xx + Re eps_yy) / 2 (hz)
    isotropic: np.ndarray     # bool (n_W,): ez True; hz eps_xx = eps_yy, no eps_xy, no gyration (Kerr needs it)

    def __post_init__(self):
        count = int(np.count_nonzero(self.rows))
        if not (self.areas.shape == self.n0_squared.shape == self.isotropic.shape == (count,)):
            raise ValueError(f'ModeWindow: {count} rows against areas {self.areas.shape}, n0^2 '
                             f'{self.n0_squared.shape}, isotropic {self.isotropic.shape}')


@dataclass(frozen=True, eq=False)
class ModeField:
    """One stored resonance on its solve's ModeWindow rows (header: cell-centre E, scale of Resonance.field)."""
    number: int               # 1-based resonance number of the eigen solve
    omega: complex            # rad/s, Im > 0 decays (kappa = 2 Im omega)
    field: np.ndarray         # complex128 (3, n_W) E_x, E_y, E_z at the cell centres
    energy: float             # U' [J/m] of the same scale

    def __post_init__(self):
        if not (math.isfinite(self.energy) and self.energy > 0.0):
            raise ValueError(f'resonance {self.number}: stored energy {self.energy!r} J/m must be finite > 0')
        if not (math.isfinite(self.omega.real) and self.omega.real > 0.0):
            raise ValueError(f'resonance {self.number}: Re omega {self.omega.real!r} rad/s must be finite > 0')

    def scale(self, length) -> float:
        """c = sqrt(hbar omega / (4 U' L)) [V/m per unit field and photon^(1/2)] for out-of-plane length L [m]."""
        return math.sqrt(HBAR * self.omega.real / (4.0 * self.energy * length))


def window_rows_energy(energy_constant, areas, mass, values) -> float:
    """U' = energy_constant |Re sum D M |u|^2| [J/m] of one resonance on the W rows (areas D, mass M, values u, all
    (n_W,)); ValueError when Re sum D M |u|^2 <= 0 (a negative-permittivity or gain mode: no photon normalisation)."""
    weight = complex(np.sum(areas * mass * np.abs(values) ** 2))
    if not weight.real > 0.0:
        raise ValueError(f'nonlinear coupling: the energy weight Re(sum D M |u|^2) = {weight.real:.6g} of the window '
                         'does not have the sign of a stored energy (negative-permittivity or gain material dominating '
                         'the mode): no photon normalisation')
    return float(energy_constant) * weight.real


def kleinman_tensor(d_tensor) -> np.ndarray:
    """(3, 3, 3) mean of d_ijk over the 6 index permutations: the part of d a chi2 Hamiltonian sees."""
    d_tensor = np.asarray(d_tensor, dtype=np.float64)
    return sum(np.transpose(d_tensor, axes) for axes in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1),
                                                         (2, 1, 0))) / 6.0


def kleinman_asymmetry(d_tensor) -> float:
    """max |d - d_K| / max |d| (0 for d = 0)."""
    d_tensor = np.asarray(d_tensor, dtype=np.float64)
    largest = float(np.max(np.abs(d_tensor)))
    return 0.0 if largest == 0.0 else float(np.max(np.abs(d_tensor - kleinman_tensor(d_tensor)))) / largest


def chi2_coupling(d_kleinman, pump, signal, idler, areas, scales, length) -> complex:
    """g [rad/s] (complex, header): pump / signal / idler complex (3, n) E on the common rows (idler None: degenerate),
    areas (n,) [m^2], scales (c_p, c_s[, c_i]), length L [m]."""
    partner = signal if idler is None else idler
    polarization = np.einsum('ijk,jn,kn->in', d_kleinman, signal, partner)   # sum_jk d_K,ijk E_s,j E_i,k
    overlap = complex(np.sum(areas * np.sum(np.conj(pump) * polarization, axis=0)))
    if idler is None:
        return -2.0 * EPS0 * scales[0] * scales[1] ** 2 * length * overlap / HBAR
    return -4.0 * EPS0 * scales[0] * scales[1] * scales[2] * length * overlap / HBAR


_KERR_PREFACTOR = 4.0 * EPS0 ** 2 * C0 / HBAR   # (4 eps0^2 C0 / hbar): chi3 = (4 / 3) eps0 C0 n0^2 n2, the / 3 below


def self_kerr(field, weights, scale, length) -> float:
    """K [rad/s per photon] (header): field (3, n), weights n0^2 n2 D (n,) [m^4/W], c, L."""
    intensity = np.sum(np.abs(field) ** 2, axis=0)
    square = np.sum(field * field, axis=0)
    integral = float(np.sum(weights * (2.0 * intensity ** 2 + np.abs(square) ** 2))) / 3.0
    return -_KERR_PREFACTOR * scale ** 4 * length * integral


def cross_kerr(first, second, weights, scales, length) -> float:
    """K_12 [rad/s per photon pair] (header): fields (3, n), weights n0^2 n2 D, (c_1, c_2), L."""
    terms = (np.sum(np.abs(first) ** 2, axis=0) * np.sum(np.abs(second) ** 2, axis=0)
             + np.abs(np.sum(first * second, axis=0)) ** 2 + np.abs(np.sum(first * np.conj(second), axis=0)) ** 2)
    integral = float(np.sum(weights * terms)) / 3.0
    return -2.0 * _KERR_PREFACTOR * scales[0] ** 2 * scales[1] ** 2 * length * integral


def four_wave_coupling(pump, signal, idler, weights, scales, length) -> complex:
    """g [rad/s] of H = hbar g (a_p^2 a_s^dag a_i^dag + h.c.) (header): fields (3, n), weights n0^2 n2 D, (c_p, c_s,
    c_i), L."""
    pump_conj = np.conj(pump)
    terms = (np.sum(pump_conj * pump_conj, axis=0) * np.sum(signal * idler, axis=0)
             + 2.0 * np.sum(pump_conj * signal, axis=0) * np.sum(pump_conj * idler, axis=0))
    integral = complex(np.sum(weights * terms)) / 3.0
    return -_KERR_PREFACTOR * scales[0] ** 2 * scales[1] * scales[2] * length * integral


def _positive(name, value):
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'nonlinear coupling: {name} {value!r} must be finite > 0')
    return float(value)


def parametric_threshold(coupling, omega_pump, kappa_pump, kappa_pump_external, kappa_signal, kappa_idler=None):
    """P_th [W] of the header (kappa_idler None: degenerate) from |g| [rad/s] and rad/s rates; inf for g = 0."""
    for name, value in (('omega_pump', omega_pump), ('kappa_pump', kappa_pump),
                        ('kappa_pump_external', kappa_pump_external), ('kappa_signal', kappa_signal)):
        _positive(name, value)
    if kappa_idler is not None:
        _positive('kappa_idler', kappa_idler)
    if coupling == 0.0:
        return math.inf
    if kappa_idler is None:
        return (HBAR * omega_pump * kappa_pump ** 2 * kappa_signal ** 2
                / (64.0 * coupling ** 2 * kappa_pump_external))
    return (HBAR * omega_pump * kappa_pump ** 2 * kappa_signal * kappa_idler
            / (16.0 * coupling ** 2 * kappa_pump_external))


def shg_efficiency(coupling, omega_signal, omega_pump, kappa_signal, kappa_signal_external, kappa_pump,
                   kappa_pump_external) -> float:
    """eta_SHG = P_2 / P_s^2 [1/W] of the header from |g| [rad/s] and rad/s rates."""
    for name, value in (('omega_signal', omega_signal), ('omega_pump', omega_pump), ('kappa_signal', kappa_signal),
                        ('kappa_signal_external', kappa_signal_external), ('kappa_pump', kappa_pump),
                        ('kappa_pump_external', kappa_pump_external)):
        _positive(name, value)
    return (64.0 * coupling ** 2 * omega_pump * kappa_signal_external ** 2 * kappa_pump_external
            / (HBAR * omega_signal ** 2 * kappa_signal ** 4 * kappa_pump ** 2))


def _stored(solver, number, role, label):
    """solver.mode_fields[number]; ValueError naming what is missing."""
    name = f"em_fdfd_{solver.polarization} '{solver.name}'"
    if solver.eigen_solve is None or solver.mode_window is None:
        raise ValueError(f'not solved yet: {label} needs the eigen solve of {name} (eigenfrequency study, or the '
                         'optical solve of a quantum_noise study; an eigenfrequency study restricted to other physics '
                         'does not solve it)')
    field = solver.mode_fields.get(int(number))
    if field is None:
        found = len(solver.eigen_solve.resonances)
        if int(number) > found:
            raise ValueError(f'{label}: {role} {number} not found: the eigen solve of {name} found {found} '
                             'resonance(s); raise n_resonances (n_optical_resonances) or move its wavelength setting')
        raise RuntimeError(f'{label}: {role} {number} of {name} was not stored by its eigen solve (no '
                           'request_mode_fields for it before the solve)')
    return field


def _decay_unresolved(solver, number) -> bool:
    """Whether the Q of resonance `number` of the solver's last eigen solve is only a lower bound."""
    solve = getattr(solver, 'eigen_solve', None)
    return solve is not None and number <= len(solve.resonances) and q_is_bound(solve.resonances[number - 1])


def _decay_rates(solver, number, field, linewidth, external_linewidth, who, notes):
    """(kappa or None, kappa_external or None, sources dict) [rad/s] of a stored resonance: kappa = the linewidth
    override (Hz) else 2 Im omega (None with a note when <= 0); kappa_external = the override else the loss budget's
    port rate (None with a note without one). ValueError for kappa_external > kappa."""
    sources = {}
    if linewidth > 0.0:
        kappa, sources['kappa'] = hz_to_rad(linewidth), 'override'
    else:
        kappa, sources['kappa'] = 2.0 * field.omega.imag, 'solve'
        if _decay_unresolved(solver, number):
            notes.append(f'{who}: its decay rate is smaller than the error of the solve: set its linewidth for the '
                         'threshold / efficiency columns')
            kappa = None
        elif not kappa > 0.0:
            notes.append(f'{who}: the solve gives no decay (2 Im omega = {kappa:.6g} rad/s, a closed lossless '
                         'cavity): set its linewidth for the threshold / efficiency columns')
            kappa = None
    external = None
    if external_linewidth > 0.0:
        external, sources['kappa_external'] = hz_to_rad(external_linewidth), 'override'
    elif solver.loss_budgets is not None:
        budget_external = float(solver.loss_budget(number)['kappa_external'])
        if budget_external > 0.0:
            external, sources['kappa_external'] = budget_external, 'port'
        else:
            notes.append(f'{who}: its loss budget has no port rate (no mode_monitor port): set its external '
                         'linewidth for the threshold / efficiency columns')
    else:
        notes.append(f'{who}: no external linewidth and no loss_budget on its physics: the threshold / efficiency '
                     'columns need the port rate')
    if kappa is not None and external is not None and external > kappa * (1.0 + _EXTERNAL_ROUNDING):
        raise ValueError(f'{who}: kappa_external {external:.6g} rad/s exceeds kappa {kappa:.6g} rad/s (external '
                         'linewidth above the total linewidth)')
    return kappa, external, sources


class NonlinearModeCoupling:
    """One nonlinear_mode_coupling feature on its owning FDFDPhysics: evaluate() reads the stored mode fields of the
    last eigen solves (this physics and partner_physics) and fills the record's result table; `rates` keeps the same
    numbers in rad/s (and W, 1/W) for the parametric source."""

    def __init__(self, record, cells, d_tensor):
        values = record.values
        self.record = record
        self.process = values['process']
        if self.process not in PROCESSES:
            raise ValueError(f"nonlinear_mode_coupling '{record.feature}': process {self.process!r}; valid: "
                             f"{', '.join(PROCESSES)}")
        self.cells = np.asarray(cells, dtype=bool).ravel()
        self.d_kleinman = kleinman_tensor(d_tensor)
        self.length = _positive('length', float(values['length']))
        self.n2 = float(values['n2'])
        self.mode = int(values[OPTICAL_MODE_PARAM])
        self.partner_physics = values.get(PARTNER_PHYSICS_PARAM) or None
        self.partner_mode = int(values.get(PARTNER_MODE_PARAM) or 0)
        self.idler_mode = int(values.get(IDLER_MODE_PARAM) or 0) if self.process != CHI2_DEGENERATE else 0
        self.label = f"nonlinear_mode_coupling '{record.physics}.{record.feature}'"
        if self.process in CHI2_PROCESSES and (self.partner_physics is None or self.partner_physics == record.physics):
            raise ValueError(f'{self.label}: {self.process} needs partner_physics = another em_fdfd_ez / _hz physics '
                             f'holding the pump resonance, got {self.partner_physics!r}')
        if self.process == KERR and self.partner_physics is not None:
            raise ValueError(f'{self.label}: process kerr reads modes of its own physics only (partner_mode, '
                             f'idler_mode); partner_physics must be empty, got {self.partner_physics!r}')
        if self.process == CHI2_NONDEGENERATE and not (self.idler_mode >= 1 and self.idler_mode != self.mode):
            raise ValueError(f'{self.label}: chi2_nondegenerate needs an idler_mode >= 1 other than optical_mode '
                             f'{self.mode}, got {self.idler_mode}')
        if self.process == KERR and self.idler_mode and not self.partner_mode:
            raise ValueError(f'{self.label}: four-wave mixing (idler_mode {self.idler_mode}) needs a partner_mode '
                             '(the signal)')
        self.rates = None

    def own_numbers(self) -> tuple:
        """Resonance numbers of the owning physics this coupling reads (request_mode_fields)."""
        numbers = [self.mode, self.idler_mode]
        if self.process == KERR:
            numbers.append(self.partner_mode)
        return tuple(sorted({number for number in numbers if number >= 1}))

    def evaluate(self, solver, physics_by_name):
        """Fill record.result (table) and rates from the stored fields of `solver` (the owner) and its partner in
        physics_by_name; ValueError for missing solves / modes or an empty overlap region; the
        domain's model_check decides on anisotropic Kerr cells."""
        notes = []
        values = self.record.values
        window = solver.mode_window
        signal = _stored(solver, self.mode, 'optical_mode', self.label)
        idler = _stored(solver, self.idler_mode, 'idler_mode', self.label) if self.idler_mode else None
        rows = window.rows & self.cells
        partner_solver = partner = None
        if self.process in CHI2_PROCESSES:
            partner_solver = physics_by_name.get(self.partner_physics)
            if partner_solver is None or not hasattr(partner_solver, 'mode_fields'):
                raise ValueError(f"{self.label}: partner_physics '{self.partner_physics}' is not an em_fdfd_ez / _hz "
                                 'physics of this run')
            partner = _stored(partner_solver, self.partner_mode, 'partner_mode', self.label)
            if partner_solver.mode_window.rows.shape != window.rows.shape:
                raise RuntimeError(f"{self.label}: partner '{self.partner_physics}' runs on another grid "
                                   f'({partner_solver.mode_window.rows.size} cells against {window.rows.size})')
            rows = rows & partner_solver.mode_window.rows
        elif self.partner_mode:
            partner = _stored(solver, self.partner_mode, 'partner_mode', self.label)
        flat = np.flatnonzero(rows)
        if flat.size == 0:
            raise ValueError(f'{self.label}: the selection holds no interior window cell of the solve(s) (window '
                             'cells off the PML edge, outside PEC; both physics for chi2)')
        own_columns = (np.cumsum(window.rows) - 1)[flat]
        areas = window.areas[own_columns]

        def own(field):
            return field.field[:, own_columns]

        row = {'mode': self.mode, 'frequency': rad_to_hz(signal.omega.real)}
        rates = {'process': self.process, 'physics': self.record.physics, 'mode': self.mode,
                 'omega': signal.omega.real, 'length': self.length}
        if self.process in CHI2_PROCESSES:
            self._chi2(row, rates, notes, solver, partner_solver, signal, partner, idler, own, areas, flat, values)
        else:
            self._kerr(row, rates, notes, window, signal, partner, idler, own, areas, own_columns,
                       model_check_of(solver.domain))
        columns = [column for column in NONLINEAR_COUPLING_COLUMNS if column in row]
        units = [unit for column, unit in zip(NONLINEAR_COUPLING_COLUMNS, NONLINEAR_COUPLING_UNITS) if column in row]
        self.rates = rates
        self.record.notes = list(notes)
        self.record.result = {'kind': 'table', 'columns': columns, 'units': units,
                              'rows': [[row[column] for column in columns]], 'rates': dict(rates), 'notes': notes,
                              'process': self.process, 'length': self.length, 'cells': int(flat.size)}

    def _chi2(self, row, rates, notes, solver, partner_solver, signal, pump, idler, own, areas, flat, values):
        partner_columns = (np.cumsum(partner_solver.mode_window.rows) - 1)[flat]
        fields = [pump.field[:, partner_columns], own(signal)] + ([own(idler)] if idler is not None else [])
        modes = [pump, signal] + ([idler] if idler is not None else [])
        coupling = chi2_coupling(self.d_kleinman, *fields[:2], fields[2] if idler is not None else None, areas,
                                 [mode.scale(self.length) for mode in modes], self.length)
        magnitude, phase = abs(coupling), cmath.phase(coupling)
        mismatch = pump.omega.real - signal.omega.real - (idler.omega.real if idler is not None else signal.omega.real)
        row.update({'partner_mode': self.partner_mode, 'partner_frequency': rad_to_hz(pump.omega.real),
                    'frequency_mismatch': rad_to_hz(mismatch), 'coupling_rate': rad_to_hz(magnitude),
                    'coupling_phase': math.degrees(phase)})
        rates.update({'partner_physics': self.partner_physics, 'partner_mode': self.partner_mode,
                      'partner_omega': pump.omega.real, 'coupling_rate': magnitude, 'coupling_phase': phase,
                      'frequency_mismatch': mismatch})
        if idler is not None:
            row['idler_mode'] = self.idler_mode
            rates.update({'idler_mode': self.idler_mode, 'idler_omega': idler.omega.real})
        kappa, external, sources = _decay_rates(solver, self.mode, signal, values['linewidth'],
                                                values['external_linewidth'], f'mode {self.mode}', notes)
        pump_kappa, pump_external, pump_sources = _decay_rates(
            partner_solver, self.partner_mode, pump, values['partner_linewidth'], values['partner_external_linewidth'],
            f"partner mode {self.partner_mode} of '{self.partner_physics}'", notes)
        _put_rates(rates, '', kappa, external, sources)
        _put_rates(rates, 'partner_', pump_kappa, pump_external, pump_sources)
        idler_kappa = None
        if idler is not None:
            if values['idler_linewidth'] > 0.0:
                idler_kappa, rates['idler_kappa_source'] = hz_to_rad(values['idler_linewidth']), 'override'
            elif 2.0 * idler.omega.imag > 0.0 and not _decay_unresolved(solver, self.idler_mode):
                idler_kappa, rates['idler_kappa_source'] = 2.0 * idler.omega.imag, 'solve'
            else:
                notes.append(f'idler mode {self.idler_mode}: the solve gives no decay: set idler_linewidth for the '
                             'threshold column')
            if idler_kappa is not None:
                rates['idler_kappa'] = idler_kappa
        threshold_ready = None not in (kappa, pump_kappa, pump_external) and (idler is None or idler_kappa is not None)
        if threshold_ready:
            threshold = parametric_threshold(magnitude, pump.omega.real, pump_kappa, pump_external, kappa, idler_kappa)
            row['threshold_power'] = rates['threshold_power'] = threshold
        if idler is None and None not in (kappa, external, pump_kappa, pump_external):
            efficiency = shg_efficiency(magnitude, signal.omega.real, pump.omega.real, kappa, external, pump_kappa,
                                        pump_external)
            row['shg_efficiency'] = rates['shg_efficiency'] = efficiency
        if magnitude == 0.0:
            notes.append('the chi2 overlap is 0 (the d tensor sees none of these fields, or the mode symmetries '
                         'cancel it): threshold inf')

    def _kerr(self, row, rates, notes, window, signal, partner, idler, own, areas, own_columns, model_check):
        anisotropic = int(np.count_nonzero(~window.isotropic[own_columns]))
        if anisotropic:
            model_check.refuse(
                f'{self.label}: {anisotropic} selected cell(s) have an anisotropic permittivity (eps_xx != eps_yy, '
                'eps_xy or gyration_z): the isotropic Kerr tensor n0^2 n2 is undefined there; select isotropic cells '
                'only', 'those cells take the isotropic tensor with n0^2 = (eps_xx + eps_yy) / 2. The Kerr rates are '
                'off by about the relative difference of the permittivities, and more where the real chi3 is itself '
                'anisotropic (crystals)', key=(self.label, 'anisotropic Kerr'))
        weights = window.n0_squared[own_columns] * self.n2 * areas
        scale = signal.scale(self.length)
        kerr = self_kerr(own(signal), weights, scale, self.length)
        row['self_kerr'] = rad_to_hz(kerr)
        rates['self_kerr'] = kerr
        if partner is not None:
            partner_scale = partner.scale(self.length)
            partner_kerr = self_kerr(own(partner), weights, partner_scale, self.length)
            cross = cross_kerr(own(signal), own(partner), weights, (scale, partner_scale), self.length)
            row.update({'partner_mode': self.partner_mode, 'partner_frequency': rad_to_hz(partner.omega.real),
                        'partner_self_kerr': rad_to_hz(partner_kerr), 'cross_kerr': rad_to_hz(cross)})
            rates.update({'partner_mode': self.partner_mode, 'partner_omega': partner.omega.real,
                          'partner_self_kerr': partner_kerr, 'cross_kerr': cross})
        if idler is not None:   # four-wave mixing: pump = optical_mode, signal = partner_mode, idler = idler_mode
            coupling = four_wave_coupling(own(signal), own(partner), own(idler), weights,
                                          (scale, partner.scale(self.length), idler.scale(self.length)), self.length)
            mismatch = 2.0 * signal.omega.real - partner.omega.real - idler.omega.real
            magnitude, phase = abs(coupling), cmath.phase(coupling)
            row.update({'idler_mode': self.idler_mode, 'frequency_mismatch': rad_to_hz(mismatch),
                        'coupling_rate': rad_to_hz(magnitude), 'coupling_phase': math.degrees(phase)})
            rates.update({'idler_mode': self.idler_mode, 'idler_omega': idler.omega.real, 'coupling_rate': magnitude,
                          'coupling_phase': phase, 'frequency_mismatch': mismatch})
        if self.n2 == 0.0:
            notes.append('n2 is 0: every Kerr rate is 0')


def _put_rates(rates, prefix, kappa, external, sources):
    """kappa / kappa_external (when known) and their sources into rates under prefix."""
    if kappa is not None:
        rates[f'{prefix}kappa'] = kappa
    if external is not None:
        rates[f'{prefix}kappa_external'] = external
    for key, source in sources.items():
        rates[f'{prefix}{key}_source'] = source
