"""Loss budget of a solved resonance from the eigen pencil: material and operator absorption, out-flow, ports and
radiation summing to its decay rate; the photon number per watt of a port drive, the ring form of a guided mode
(em_modes), the budget of a finite-element resonance and the stored energy of a driven FDFD solution
(StoredEnergyMonitor). Host numpy; scipy only inside functions."""
# Identity (exp(+j omega t), eigenfrequency.py header): the operator assembled at the target omega_t is A = L + k_t^2 M
# on the flat unknowns, a resonance solves L u = -k^2 M u, k = omega / C0, Im omega > 0 decays, and the energy decay
# rate is kappa = 2 Im omega = 4 pi frequency_imag (Q = Re omega / kappa). D = the caller's real row weights (2D FDFD:
# the cell areas, r dr dphi on a polar grid; BOR / FEM: 1, the mass holds the volumes), S = D L.
# W = the interior window rows: inside the physical window, free (M != 0: pinned PEC / wall rows have none) and with no
# operator entry to a row outside the window. The face between a window-edge cell and the first PML cell carries the
# PML stretch at depth 0.5 / npml (operators.pml_stretch), so a window-edge row's operator is complex even in vacuum:
# W stops one row short of it, and every face from a W row to a non-W row (o) is an unstretched window face.
# Restricting the eigen equation to the W rows and multiplying by u_W^H D_W:
#     T = u_W^H D_W (L u)_W = -k^2 E_M,        E_M = sum_W D_i M_i |u_i|^2
# Split S over W into S' = S_WW + diag(sum_{j in o} S_ij) and the out-flow T_out = sum_{i in W} conj(u_i) sum_{j in o}
# S_ij (u_j - u_i) (the discrete flux through the faces leaving W: u_j - u_i is the face difference): T = u^H S' u +
# T_out exactly. With K' = (S' - S'^H) / (2 j) (Hermitian), Im(u^H S' u) = u^H K' u, and the imaginary part of T = -k^2
# E_M reads
#     Im(k^2) Re(E_M) = -[Re(k^2) Im(E_M) + u^H K' u + Im(T_out)],     Im(k^2) = 2 Re(omega) Im(omega) / C0^2
# so with scale = C0^2 / (Re(omega) Re(E_M)):
#     kappa = kappa_mass + kappa_operator + kappa_out,   kappa_mass = -scale Re(k^2) Im(E_M)       (Im eps / Im mu)
#                                                        kappa_operator = -scale u^H K' u          (lossy face weights,
#                                                                         conducting sheets: rows of A's diagonal)
#                                                        kappa_out = -scale Im(T_out)              (into PML / beyond W)
# K' = 0 on a lossless window (S' real symmetric, or Hermitian with a Bloch phase): no flux divergence is ever counted
# as absorption, and the per-row split Re(conj(u_i) (K' u)_i) sums exactly to u^H K' u (row-wise attribution of a
# face-coupled loss, hz eps'': exact sum, approximate location). Gain gives a negative absorption (reported).
# Exactness: the identity holds for the exact eigenpair; for a computed one T + k^2 E_M = u^H D r (r = the eigen
# residual), so budget_residual = |kappa - sum| / kappa grows like (vector error) x |k^2| / Im(k^2) ~ (vector error) x
# 2 Q: it is a measured accuracy, checked at LOSS_BUDGET_TOLERANCE (conservation record) and a run warning above
# LOSS_BUDGET_WARNING (naming the resonance and Q). Units: E_M carries the field's own scale (Resonance.field:
# 1 at its peak); the stored energy U = energy_constant x |Re E_M| (2D ez: eps0 / 2 [J/m], hz: mu0 / 2 with M = mu; BOR:
# eps0 / 2 x ring_angle(m) [J]) is electric + magnetic at resonance, and a port power P_p [W/m or W] in the same scale
# gives kappa_p = P_p / U; P_out = kappa_out U is the discrete Poynting flux (ez: -Im(T_out) / (2 Re(omega) mu0)).
# Uniform lossy closed cavity (hand check of the code path): no o rows, K' = 0, k^2 = k_0^2 / eps, so kappa_mass =
# C0^2 k_0^2 (-Im eps) / (Re(omega) |eps|^2) = C0^2 Im(k^2) / Re(omega) = kappa exactly, for any mesh.
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import C0, EPS0, HBAR, MU0
from .eigenfrequency import q_is_bound, q_text
from .fdfd_monitors import _ascending_wavelength
from .fdfd_ports import ModeSourcePhasor
from .wavelength_rerun import PerSolveRecords

LOSS_BUDGET_TOLERANCE = 1e-3     # budget_residual accepted by the 'resonance_loss_budget' conservation check
LOSS_BUDGET_WARNING = 0.1        # budget_residual above this: run warning (the rates miss the solved decay rate)
PORT_OVERCOUNT_TOLERANCE = 0.02  # kappa_radiation below -this x kappa_out: the ports over-count (conservation failure)
PORT_REFLECTION_WARNING = 1e-2   # |a_in|^2 / |a_out|^2 of a port above this: run warning
TARGET_OFFSET_WARNING = 1e-2     # |omega_t - Re omega| / Re omega above this: run warning (port modes at omega_t)
LOSSLESS_RELATIVE_RATE = 2e-12   # kappa below this x Re omega is round-off (eigenfrequency: Q = inf): residual floor
NO_MATERIAL_REGION = '(no material)'   # kappa_regions key of the cells no material paints
LOSS_BUDGET_PORT_PHASE = 'loss budget ports'   # device transient phase of the port face fields (memory estimates)
EXTERNAL_PORT = 'external'       # em_modes ring: the kappa_ports key of the user's external_linewidth


def interior_window_rows(host_operator, window, free):
    """bool (n,) W of the module header: window & free rows without an operator entry to a row outside the window."""
    window = np.asarray(window, dtype=bool).ravel()
    outside = (~window).astype(np.float64)
    reach = np.asarray(abs(host_operator) @ outside).ravel()
    rows = window & np.asarray(free, dtype=bool).ravel() & (reach == 0.0)
    if not rows.any():
        raise ValueError('loss budget: no interior window row (every free window cell touches the PML or the wall): '
                         'widen the physical window')
    return rows


def pencil_budget(host_operator, mass, omega_target, resonances, weights=None, window=None, energy_constant=1.0,
                  energy_sign=1.0, region_labels=None, region_names=(), first_number=1):
    """[budget dict] of each eigenfrequency.Resonance in `resonances` (their field = the unknowns' vector, any shape):
    host_operator = scipy sparse A = L + k_t^2 M of the solve at omega_target [rad/s] (host), mass = (n,) complex M
    diagonal (0 = pinned row), weights = (n,) real D (None: 1), window = (n,) bool physical-window rows (None: all),
    energy_constant: U = energy_constant x |Re E_M| (module header), energy_sign: the sign Re E_M must have (2D FDFD +1,
    BOR -1: its pencil mass is -V eps; ValueError otherwise: a negative-energy / plasmonic weight has no budget),
    region_labels (n,) int in [0, len(region_names)) with region_names: per-region absorption. Keys: resonance_number
    (first_number + index), omega, kappa, kappa_mass, kappa_operator, kappa_absorption, kappa_out, kappa_radiation
    (= kappa_out until port_budget), kappa_ports {}, port_reflection {}, kappa_external 0, kappa_regions, stored_energy,
    energy_weight (Re E_M), budget_residual, target_offset (|omega_t - Re omega| / Re omega), notes [text]. Rates rad/s.
    A budget_residual above LOSS_BUDGET_WARNING is a note (the solver's run warning), a non-finite one a ValueError.
    Cost: three sparse products per resonance."""
    import scipy.sparse
    if scipy.sparse.issparse(mass):
        raise ValueError('pencil_budget: a sparse (FEM) mass matrix is not supported yet: pass the diagonal mass of a '
                         'finite-difference pencil')
    operator = host_operator.tocsr()
    mass = np.asarray(mass, dtype=np.complex128).ravel()
    n_rows = mass.size
    if operator.shape != (n_rows, n_rows):
        raise ValueError(f'pencil_budget: operator shape {operator.shape} does not match the {n_rows} mass rows')
    weights = np.ones(n_rows) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    window = np.ones(n_rows, dtype=bool) if window is None else np.asarray(window, dtype=bool).ravel()
    if weights.size != n_rows or window.size != n_rows:
        raise ValueError(f'pencil_budget: weights ({weights.size}) / window ({window.size}) need {n_rows} rows')
    if not (np.all(np.isfinite(weights)) and np.all(weights[window] > 0.0)):
        raise ValueError('pencil_budget: the energy weights must be finite and > 0 in the window')
    omega_target = float(omega_target)
    target_squared = (omega_target / C0) ** 2
    rows = interior_window_rows(operator, window, mass != 0.0)
    others = (~rows).astype(np.float64)
    # D_i sum_{j in o} A_ij of the W rows (the mass term of an o column is 0 on a W row): the diagonal of S' - S_WW
    out_rows = np.where(rows, weights * np.asarray(operator @ others).ravel(), 0.0)
    operator_t = operator.T   # CSC view, no copy
    labels = None
    if region_labels is not None:
        labels = np.asarray(region_labels).ravel()
        if labels.size != n_rows or (labels.size and (labels.min() < 0 or labels.max() >= len(region_names))):
            raise ValueError(f'pencil_budget: region_labels need {n_rows} entries in [0, {len(region_names)})')
        labels = labels[rows]
    budgets = []
    for index, resonance in enumerate(resonances):
        number = first_number + index
        omega = complex(resonance.omega)
        u = np.asarray(resonance.field, dtype=np.complex128).ravel()
        if u.size != n_rows:
            raise ValueError(f'pencil_budget: resonance {number} field has {u.size} entries, the pencil {n_rows}')
        inner = np.where(rows, u, 0.0)
        outer = u - inner
        l_inner = np.asarray(operator @ inner).ravel() - target_squared * mass * inner        # L u_W
        a_outer = np.asarray(operator @ outer).ravel()                                        # A u_o (= L u_o on W)
        weighted_conj = weights * np.conj(inner)
        lt_conj = np.asarray(operator_t @ weighted_conj).ravel() - target_squared * mass * weighted_conj   # L^T D u_W*
        # (S' u)_i and (S'^H u)_i on the W rows
        s_u = weights * l_inner + out_rows * u
        sh_u = np.conj(lt_conj) + np.conj(out_rows) * u
        operator_rows = np.where(rows, np.real(np.conj(u) * (s_u - sh_u) / 2j), 0.0)   # Re(conj(u_i) (K' u)_i)
        energy_rows = np.where(rows, weights * mass * np.abs(u) ** 2, 0.0)
        energy = complex(np.sum(energy_rows))                                            # E_M
        flux = complex(np.sum(np.where(rows, np.conj(u) * (weights * a_outer - out_rows * u), 0.0)))   # T_out
        if not (energy_sign * energy.real > 0.0):
            raise ValueError(f'loss budget of resonance {number} ({_resonance_text(omega)}): the energy weight '
                             f'Re(E_M) = {energy.real:.6g} of the window does not have the sign of a stored energy '
                             '(negative-permittivity or gain material dominating the mode): no decay-rate budget')
        k_squared = (omega / C0) ** 2
        scale = C0 ** 2 / (omega.real * energy.real)
        regions = {}
        if labels is not None:
            row_rates = -scale * (k_squared.real * (weights * mass.imag * np.abs(u) ** 2) + operator_rows)
            sums = np.bincount(labels, weights=row_rates[rows], minlength=len(region_names))
            regions = {name: float(value) for name, value in zip(region_names, sums)}
        budgets.append(budget_dict(omega, omega_target, number, kappa_mass=-scale * k_squared.real * energy.imag,
                                   kappa_operator=-scale * float(np.sum(operator_rows)), kappa_out=-scale * flux.imag,
                                   kappa_regions=regions, energy_weight=energy.real, energy_constant=energy_constant))
    return budgets


def budget_dict(omega, omega_target, number, *, kappa_mass, kappa_operator, kappa_out, kappa_regions, energy_weight,
                energy_constant) -> dict:
    """Budget dict (keys of pencil_budget) of resonance `number` of complex omega [rad/s] from its independently
    computed rates [rad/s]: their sum against kappa = 2 Im omega gives budget_residual and its note; ValueError for a
    non-finite one."""
    kappa = 2.0 * omega.imag
    total = kappa_mass + kappa_operator + kappa_out
    reference = max(abs(kappa), LOSSLESS_RELATIVE_RATE * omega.real)
    residual = abs(kappa - total) / reference
    if not math.isfinite(residual):
        raise ValueError(f'loss budget of resonance {number} ({_resonance_text(omega)}): non-finite rates (sum '
                         f'{total:.6g} rad/s, solved decay rate {kappa:.6g} rad/s)')
    notes = []
    if residual > LOSS_BUDGET_WARNING:   # named by wavelength and Q: a caller may renumber the resonances
        notes.append(f'loss budget of the resonance at {_resonance_text(omega)}: the rates sum to {total:.6g} '
                     f'rad/s against the solved decay rate {kappa:.6g} rad/s (budget_residual {residual:.3g} > '
                     f'{LOSS_BUDGET_WARNING:g}): the eigenvector is not converged enough (the error grows like the '
                     'vector error x 2 Q), so each rate of its row and what derives from it (escape efficiency, '
                     'photons per watt) can be off by about that share of the decay rate; use a double-precision '
                     'eigen factorization (not *_mixed) or a target nearer the resonance')
    return {'resonance_number': number, 'omega': omega, 'kappa': kappa, 'kappa_mass': kappa_mass,
            'kappa_operator': kappa_operator, 'kappa_absorption': kappa_mass + kappa_operator,
            'kappa_out': kappa_out, 'kappa_radiation': kappa_out, 'kappa_ports': {},
            'port_reflection': {}, 'kappa_external': 0.0, 'kappa_regions': kappa_regions,
            'stored_energy': float(energy_constant) * abs(energy_weight), 'energy_weight': energy_weight,
            'budget_residual': residual,
            'target_offset': abs(float(omega_target) - omega.real) / omega.real, 'notes': notes}


def mark_bound(budget, resonance) -> None:
    """Where the decay rate of `resonance` is lost in the error of its solve (eigenfrequency.q_is_bound): the budget's
    'q_limit' (what budget_table shows for its Q) and a note first."""
    if not q_is_bound(resonance):
        return
    budget['q_limit'] = resonance.q_limit
    budget['notes'].insert(0, f"loss budget of resonance {budget['resonance_number']}: {q_text(resonance)}, its decay "
                              'rate is smaller than the error of the solve: linewidth, escape efficiency and photons '
                              'per watt are not known, only that the linewidth is small. More absorption in the '
                              'materials gives them a value')


def _resonance_text(omega):
    """'lambda = 1536.5 nm, Q = 1023' of a complex omega [rad/s]."""
    quality = omega.real / (2.0 * omega.imag) if omega.imag else math.inf
    return f'lambda = {2.0 * math.pi * C0 / omega.real * 1e9:.6g} nm, Q = {quality:.4g}'


def port_power(a_positive, a_negative):
    """(P_out, reflection) of a port's mode amplitudes (modes carry 1 W/m or 1 W, so |a|^2 is a power): outward = the
    larger of the two directions, P_out = |a_out|^2 - |a_in|^2, reflection = |a_in|^2 / |a_out|^2 (0 / 0: 0)."""
    powers = sorted((abs(complex(a_positive)) ** 2, abs(complex(a_negative)) ** 2))
    incoming, outgoing = powers
    return outgoing - incoming, (incoming / outgoing if outgoing > 0.0 else 0.0)


def port_budget(budget, port_powers):
    """Add the ports to a pencil_budget dict in place: port_powers {name: (P_out, reflection)} in the field's scale ->
    kappa_ports {name: P_out / U}, port_reflection, kappa_external (their sum), kappa_radiation = kappa_out - sum, and
    a note per port above PORT_REFLECTION_WARNING and for ports over-counting the out-flow by more than
    PORT_OVERCOUNT_TOLERANCE (the conservation check 'resonance_loss_budget' flags those); returns budget."""
    energy = budget['stored_energy']
    number = budget['resonance_number']
    if not energy > 0.0:
        raise ValueError(f'loss budget of resonance {number}: stored energy {energy!r} J is not > 0')
    for name, (power, reflection) in port_powers.items():
        budget['kappa_ports'][name] = float(power) / energy
        budget['port_reflection'][name] = float(reflection)
        if reflection > PORT_REFLECTION_WARNING:
            budget['notes'].append(f"resonance {number}: port '{name}' sees an incoming share |a_in|^2 / |a_out|^2 = "
                                   f'{reflection:.3g} (> {PORT_REFLECTION_WARNING:g}): the port line lies inside the '
                                   'cavity or the resonance couples to a counter-propagating mode; its rate is the '
                                   'net outflow')
    external = float(sum(budget['kappa_ports'].values()))
    budget['kappa_external'] = external
    budget['kappa_radiation'] = budget['kappa_out'] - external
    if budget['kappa_radiation'] < -PORT_OVERCOUNT_TOLERANCE * abs(budget['kappa_out']):
        budget['notes'].append(f'resonance {number}: the ports carry {external:.6g} rad/s, more than the out-flow '
                               f"{budget['kappa_out']:.6g} rad/s of the window (radiation "
                               f"{budget['kappa_radiation']:.6g} rad/s): a port line in the PML, on a source "
                               'interface or on a multimode guide')
    if budget['target_offset'] > TARGET_OFFSET_WARNING:
        budget['notes'].append(f"resonance {number}: the port modes are solved at the target, "
                               f"{budget['target_offset']:.3g} relative away from Re(omega) (> "
                               f'{TARGET_OFFSET_WARNING:g}): the port rates carry an error of that order; set the '
                               'wavelength nearer the resonance')
    return budget


def photons_per_watt(omega, kappa, kappa_external, detuning=0.0):
    """Intracavity photons per watt of drive power [1/W] through a port of energy rate kappa_external at detuning
    Delta = omega_laser - omega [rad/s]: n / P = kappa_external / (hbar omega (kappa^2 / 4 + Delta^2)) (all rad/s; a
    2D model's per-length P and stored energy cancel); ValueError for kappa <= 0 or non-finite input."""
    omega, kappa, kappa_external, detuning = (float(value) for value in (omega, kappa, kappa_external, detuning))
    if not all(math.isfinite(value) for value in (omega, kappa, kappa_external, detuning)):
        raise ValueError(f'photons_per_watt: non-finite input omega {omega!r}, kappa {kappa!r}, kappa_external '
                         f'{kappa_external!r}, detuning {detuning!r}')
    if not (kappa > 0.0 and omega > 0.0):
        raise ValueError(f'photons_per_watt: needs kappa > 0 and omega > 0 [rad/s], got kappa {kappa!r}, omega '
                         f'{omega!r} (a lossless mode stores unbounded photons)')
    return kappa_external / (HBAR * omega * (0.25 * kappa ** 2 + detuning ** 2))


def element_budget(omega, stored, absorbed, omega_target, number, energy_constant=1.0):
    """Budget dict (keys of pencil_budget) of a finite-element resonance of complex omega [rad/s] from its window
    integrals stored = int Re(eps) |E|^2 and absorbed = int -Im(eps) |E|^2 (any common scale; U = energy_constant x
    stored): the absorption is the kappa_mass term of the module header, the out-flow (radiation) the rest of the solved
    kappa = 2 Im omega. The out-flow is not computed on its own, so budget_residual only shows an absorption above kappa.
    ValueError without a positive stored energy or for a non-finite value."""
    omega = complex(omega)
    if not (math.isfinite(stored) and math.isfinite(absorbed) and stored > 0.0):
        raise ValueError(f'loss budget of resonance {number} ({_resonance_text(omega)}): electric energy {stored!r} and '
                         f'absorption {absorbed!r} in the window must be finite, the energy > 0 (negative-permittivity '
                         'material dominating the mode?): no decay-rate budget')
    kappa = 2.0 * omega.imag
    absorption = (omega ** 2).real / omega.real * absorbed / stored
    out = max(kappa - absorption, 0.0)
    residual = abs(kappa - absorption - out) / max(abs(kappa), LOSSLESS_RELATIVE_RATE * omega.real)
    notes = []
    if residual > LOSS_BUDGET_WARNING:
        notes.append(f'loss budget of the resonance at {_resonance_text(omega)}: the absorption {absorption:.6g} rad/s '
                     f'exceeds the solved decay rate {kappa:.6g} rad/s: refine the mesh in the absorbing material or use '
                     'a double-precision eigen factorization')
    return {'resonance_number': int(number), 'omega': omega, 'kappa': kappa, 'kappa_mass': absorption,
            'kappa_operator': 0.0, 'kappa_absorption': absorption, 'kappa_out': out, 'kappa_radiation': out,
            'kappa_ports': {}, 'port_reflection': {}, 'kappa_external': 0.0, 'kappa_regions': {},
            'stored_energy': float(energy_constant) * stored, 'energy_weight': stored, 'budget_residual': residual,
            'target_offset': abs(float(omega_target) - omega.real) / omega.real, 'notes': notes}


def guided_mode_budget(mode, point_materials, number, external_kappa=0.0):
    """Ring form of a budget dict for a cross_section_modes.CrossSectionMode (em_modes): light circulating in a ring of
    this guide decays at kappa_0 = -2 Im(beta) c / Re(n_group); the absorption share from the power theorem Im
    beta_abs = omega eps0 sum Im(eps) |E|^2 dA / (4 P) over the E points of the solve's ModePointMaterials that the PML
    does not stretch (mirror images counted); radiation = kappa_0 - absorption (bend leakage into the PML);
    external_kappa [rad/s] the user's gap coupling ('external' port; kappa = kappa_0 + it). budget_residual 0 by
    construction; stored_energy = |P| Re(n_group) / c [J/m] of the 1 W mode. ValueError without n_group (the
    group_index setting) or for an evanescent mode."""
    if mode.n_group is None:
        raise ValueError(f'loss budget of em_modes mode {number}: the group index was not solved (set group_index on '
                         'the physics): the ring decay rate needs the group velocity')
    group_index = complex(mode.n_group).real
    if not (math.isfinite(group_index) and group_index > 0.0):
        raise ValueError(f'loss budget of em_modes mode {number}: group index {group_index!r} is not finite and > 0')
    if abs(mode.power) < 1e-3:
        raise ValueError(f'loss budget of em_modes mode {number}: the mode is evanescent (power {mode.power:.3g} W), '
                         'it carries no ring resonance')
    external_kappa = float(external_kappa)
    if not (math.isfinite(external_kappa) and external_kappa >= 0.0):
        raise ValueError(f'loss budget of em_modes mode {number}: external rate {external_kappa!r} rad/s must be >= 0')
    layout = point_materials.layout
    centre_stretched = layout.x.stretched_centres[:, None] | layout.y.stretched_centres[None, :]
    terms = ((point_materials.eps_x_faces, mode.ex, mode.x_face_area, layout.stretched_hy),
             (point_materials.eps_y_faces, mode.ey, mode.y_face_area, layout.stretched_hx),
             (point_materials.eps_z_centres, mode.ez, layout.centre_area, centre_stretched))
    loss_sum = sum(float(np.sum(np.where(stretched, 0.0, np.imag(eps) * np.abs(field) ** 2 * area)))
                   for eps, field, area, stretched in terms)
    omega = float(mode.omega)
    beta_absorption = omega * EPS0 * mode.mirror_factor * loss_sum / (4.0 * float(mode.power))
    velocity = C0 / group_index
    kappa_0 = -2.0 * complex(mode.beta).imag * velocity
    kappa_absorption = -2.0 * beta_absorption * velocity
    kappa = kappa_0 + external_kappa
    budget = {'resonance_number': int(number), 'omega': complex(omega, 0.5 * kappa), 'kappa': kappa,
              'kappa_mass': kappa_absorption, 'kappa_operator': 0.0, 'kappa_absorption': kappa_absorption,
              'kappa_out': kappa - kappa_absorption, 'kappa_radiation': kappa_0 - kappa_absorption,
              'kappa_ports': {EXTERNAL_PORT: external_kappa} if external_kappa > 0.0 else {},
              'port_reflection': {EXTERNAL_PORT: 0.0} if external_kappa > 0.0 else {},
              'kappa_external': external_kappa, 'kappa_regions': {},
              'stored_energy': abs(float(mode.power)) * group_index / C0, 'energy_weight': math.nan,
              'budget_residual': 0.0, 'target_offset': 0.0, 'notes': []}
    if kappa_0 <= 0.0:
        budget['notes'].append(f'em_modes mode {number}: Im(beta) = {complex(mode.beta).imag:.6g} 1/m gives no decay '
                               '(lossless straight guide): its ring linewidth is only the external rate')
    return budget


class StoredEnergyMonitor(PerSolveRecords):
    """Time-averaged electromagnetic energy U = 1/4 sum (eps0 Re(eps) |E|^2 + mu0 Re(mu) |H|^2) dA [J/m] in selected
    cells per driven FDFD solve (em_fdfd_ez / _hz, tensor grid): the out-of-plane field at the cell centres, each
    in-plane face field (face_fields) on the face it is the hi face of, with the cell's area and material; and the
    photons per watt U / (hbar omega P_src) when exactly one ModeSourcePhasor of power P_src [W/m] drives."""
    record_names = ('_records',)

    def __init__(self, physics, cells, label):
        cells = np.asarray(cells, dtype=bool)
        grid_shape = (physics.domain.grid.nx, physics.domain.grid.ny)
        if cells.shape != grid_shape:
            raise ValueError(f'{label}: selection cells {cells.shape} do not match the grid {grid_shape}')
        window = np.zeros(grid_shape, dtype=bool)
        window[physics.domain.physical_window()] = True
        flat = np.flatnonzero((cells & window).ravel())
        if flat.size == 0:
            raise ValueError(f'{label}: no selected cell lies inside the physical window (PML cells are not counted)')
        metric = physics.metric
        area_factors = (physics.domain.cell_widths() if metric is None
                        else (metric.volume.along_x, metric.volume.along_y))
        self.label = label
        self.polarization = physics.polarization
        self._flat = flat
        self._device_flat = physics.xp.asarray(flat)
        self._areas = np.outer(*(np.asarray(factor, dtype=np.float64) for factor in area_factors)).ravel()[flat]
        self._records = {}   # omega [rad/s] -> (U [J/m], drive power [W/m] or nan)

    def record(self, physics, system):
        """U of the last solve at system.omega: one host transfer of the selected cells' three fields."""
        xp = physics.xp
        index = self._device_flat
        y_faces, x_faces = physics.face_fields()
        stacked = xp.stack((physics.solution.ravel()[index], y_faces.ravel()[index], x_faces.ravel()[index]))
        out_of_plane, y_face, x_face = np.asarray(to_host(stacked), dtype=np.complex128)
        flat = self._flat
        if system.polarization == 'ez':   # E_z centres; H_x on hi-y, H_y on hi-x faces
            electric = EPS0 * np.real(np.asarray(system.cell_eps).ravel()[flat]) * np.abs(out_of_plane) ** 2
            magnetic = (MU0 * np.real(np.asarray(system.cell_mu).ravel()[flat])
                        * (np.abs(y_face) ** 2 + np.abs(x_face) ** 2))
        else:                             # H_z centres; E_x on hi-y (eps_xx), E_y on hi-x (eps_yy) faces
            magnetic = MU0 * np.real(np.asarray(system.cell_mu).ravel()[flat]) * np.abs(out_of_plane) ** 2
            electric = EPS0 * (np.real(np.asarray(system.cell_eps_xx).ravel()[flat]) * np.abs(y_face) ** 2
                               + np.real(np.asarray(system.cell_eps_yy).ravel()[flat]) * np.abs(x_face) ** 2)
        energy = 0.25 * float(np.sum((electric + magnetic) * self._areas))
        drives = [source for source in physics.sources if isinstance(source, ModeSourcePhasor)]
        self._records[float(system.omega)] = (energy, float(drives[0].power) if len(drives) == 1 else math.nan)

    def result(self) -> dict:
        """'xy' vs ascending wavelength: series stored_energy [J/m] and, when every solve had exactly one mode source,
        photons_per_watt [1/W]; extras frequency [Hz], wavelength [m], note."""
        omegas, records = _ascending_wavelength(self._records, self.label)
        values = np.array(records, dtype=np.float64)
        frequency = omegas / (2.0 * math.pi)
        wavelength = C0 / frequency
        series = {'stored_energy': values[:, 0].copy()}
        units = {'stored_energy': 'J/m'}
        note = ''
        if np.all(np.isfinite(values[:, 1])):
            series['photons_per_watt'] = values[:, 0] / (HBAR * omegas * values[:, 1])
            units['photons_per_watt'] = '1/W'
        else:
            note = ('photons_per_watt needs exactly one mode_source driving the physics (its power is the input '
                    'power): omitted')
        return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Stored energy',
                'series': series, 'series_units': units, 'frequency': frequency, 'wavelength': wavelength.copy(),
                'note': note}
