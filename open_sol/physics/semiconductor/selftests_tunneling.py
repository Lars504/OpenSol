"""Tunnelling self-tests of drift_diffusion on host DriftDiffusionSystems (no model run): the WKB kernel (tunneling.py)
against closed forms (triangular-barrier transmission, the two-band Kane integrals, the thermionic-field factor against
scipy quad), the non-local band-to-band rates of a uniform-field bar against the Kane limit, a solved Zener p-i-n
diode against the uniform-field current, and Schottky contacts against Richardson emission, image-force lowering and
the Padovani-Stratton thermionic-field ideality. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import EPS0, ELEMENTARY_CHARGE, HBAR, K_B
from ...model.schema import SelfTestCase
from .selftests_statistics import _scaled

_TEMPERATURE = 300.0
_VT = K_B * _TEMPERATURE / ELEMENTARY_CHARGE
_HEIGHT = 1e-6
_DOS_C, _DOS_V, _AFFINITY = 2.86e25, 3.10e25, 4.05
_EPS = 11.7


def _label():
    return 'drift_diffusion tunnelling selftest'


def _system(cells, dx, gap, donors, acceptors, configure, lifetime=1e-4, max_bias_step=0.1):
    """A band_edges (Boltzmann) bar of `cells` cells of dx (silicon N_c, N_v, chi; band gap `gap`) with contacts
    'left' (index 0) / 'right' (index 1) on the end cells, configure(system, everywhere) applied before the contacts are
    made Schottky by the caller. Returns (system, the set_inputs materials)."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .carrier_models import BAND_EDGES, CarrierModels
    from .drift_diffusion import DriftDiffusionSystem
    system = DriftDiffusionSystem(np.full(cells, dx), np.full(1, _HEIGHT), label=_label, tolerance=1e-11,
                                  max_newton_iterations=80, max_bias_step=max_bias_step,
                                  linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    system.set_carrier_models(CarrierModels(band_model=BAND_EDGES))
    configure(system, np.ones(cells, dtype=bool))
    system.add_doping(np.zeros(cells) + donors, np.zeros(cells) + acceptors)
    for name, cell in (('left', 0), ('right', cells - 1)):
        mask = np.zeros(cells, dtype=bool)
        mask[cell] = True
        system.add_contact(name, mask, 0.0)
    n_i = math.sqrt(_DOS_C * _DOS_V) * math.exp(-gap / (2.0 * _VT))
    materials = {'eps_dc_xx': np.full(cells, _EPS), 'eps_dc_yy': np.full(cells, _EPS),
                 'n_intrinsic': np.full(cells, n_i), 'mobility_n': np.full(cells, 0.135),
                 'mobility_p': np.full(cells, 0.048), 'lifetime_n': np.full(cells, lifetime),
                 'lifetime_p': np.full(cells, lifetime), 'radiative_recombination': np.zeros(cells),
                 'dos_conduction': np.full(cells, _DOS_C), 'dos_valence': np.full(cells, _DOS_V),
                 'band_gap': np.full(cells, gap), 'electron_affinity': np.full(cells, _AFFINITY)}
    return system, materials


def _solve_at(system, materials, contact, voltage):
    """Solve with contact `contact` at `voltage` (continuing from the previous solve); returns its total current."""
    system.contact_voltages[contact] = voltage
    system.set_inputs(materials, np.zeros(system.n_cells), _VT)
    system.solve()
    return sum(system.contact_currents(contact))


# --- WKB kernel ---------------------------------------------------------------------------------------------------

def _check_kernel(results_by_name):
    """One-band triangular barrier, two-band uniform-field integrals and the thermionic-field factor (tunneling.py)."""
    from scipy.integrate import quad

    from .carrier_models import ELECTRON_MASS
    from .tunneling import (barrier_transmission, kane_limit, kappa_prefactor, transmission_factor,
                            two_band_integrals, two_band_rate)
    errors = {}
    # triangular barrier V = Phi - F x on non-uniform linear segments running past the turning points
    mass, height, field = 0.2, 0.3, 1e8
    nodes = 1.3 * height / field * np.linspace(0.0, 1.0, 14) ** 1.7
    potential = height - field * nodes
    start, end, length = potential[:-1], potential[1:], np.diff(nodes)
    valid = np.ones(start.size, dtype=bool)
    energies = np.array([[0.0, 0.1, 0.25]])
    transmission = barrier_transmission(start[None, None, :], end[None, None, :], length[None, None, :],
                                        valid[None, None, :], energies, kappa_prefactor(mass))[0]
    prefactor = math.sqrt(2.0 * mass * ELECTRON_MASS * ELEMENTARY_CHARGE) / HBAR
    expected = np.exp(-4.0 * prefactor * (height - energies[0]) ** 1.5 / (3.0 * field))
    errors['triangle_T'] = float(np.max(np.abs(transmission - expected) / expected))
    # two-band Kane: E_v = -F x from the start energy E = 0, E_c reached at x = E_g / F
    m_r, gap, field = 0.05, 0.5, 5e7
    nodes = 1.2 * gap / field * np.linspace(0.0, 1.0, 17) ** 1.3
    valence = -field * nodes
    action, inverse = two_band_integrals(valence[:-1], valence[1:], np.diff(nodes), gap, 0.0)
    action, inverse = float(np.sum(action)), float(np.sum(inverse))
    mass = m_r * ELECTRON_MASS
    root = math.sqrt(mass * ELEMENTARY_CHARGE)
    kane_a, kane_b = kane_limit(m_r, gap)
    kappa_0 = math.sqrt(mass * gap * ELEMENTARY_CHARGE) / HBAR
    errors['two_band_2I_kappa'] = abs(4.0 * root / HBAR * action - kane_b / field) / (kane_b / field)
    i_one = HBAR / (2.0 * root) * inverse
    expected_i_one = math.pi * gap / (2.0 * field * kappa_0)
    errors['two_band_I_1'] = abs(i_one - expected_i_one) / expected_i_one
    rate = float(two_band_rate(field, action, inverse, m_r))
    expected_rate = kane_a * field ** 2 * math.exp(-kane_b / field)
    errors['two_band_rate'] = abs(rate - expected_rate) / expected_rate
    # thermionic-field factor of the triangular barrier (top Phi, bottom 0) against quad over energy
    mass, height, field = 0.3, 0.6, 1e8
    nodes = 1.3 * height / field * np.linspace(0.0, 1.0, 11) ** 1.4
    potential = height - field * nodes
    segments = (potential[None, :-1], potential[None, 1:], np.diff(nodes)[None, :])
    prefactor = kappa_prefactor(mass)
    delta, _ = transmission_factor(*segments, np.ones((1, nodes.size - 1), dtype=bool), np.array([height]),
                                   np.array([0.0]), _VT, prefactor)

    def integrand(energy):
        return math.exp(-4.0 * prefactor * (height - energy) ** 1.5 / (3.0 * field) + (height - energy) / _VT) / _VT

    expected_delta, _ = quad(integrand, 0.0, height, epsabs=0.0, epsrel=1e-13, limit=400)
    errors['thermionic_field_delta'] = abs(float(delta[0]) - expected_delta) / expected_delta
    return _scaled(errors, {'triangle_T': 1e-12, 'two_band_2I_kappa': 1e-12, 'two_band_I_1': 1e-12,
                            'two_band_rate': 1e-12, 'thermionic_field_delta': 1e-8})


# --- non-local band-to-band tunnelling ------------------------------------------------------------------------------

_BAR_CELLS, _BAR_DX = 40, 1e-9
_BAR_GAP, _BAR_MASS, _BAR_FIELD = 0.5, 0.05, 4.5e7   # path E_g / F = 11.1 nm: not a whole number of cells


def _check_nonlocal_uniform(results_by_name):
    """Per-cell hole and electron generation of a depleted uniform-field bar against the Kane limit A F^2 exp(-B / F)
    (the WKB path is exactly linear), and the electron / hole pair balance."""
    from .drift_diffusion import COMPONENTS
    from .tunneling import kane_limit
    system, materials = _system(_BAR_CELLS, _BAR_DX, _BAR_GAP, 1e22, 0.0,
                                lambda system, mask: system.set_nonlocal_tunneling(mask, 0, _BAR_MASS, 1.0, 15e-9))
    system.set_inputs(materials, np.zeros(_BAR_CELLS), _VT)
    position = (np.arange(_BAR_CELLS) + 0.5) * _BAR_DX
    state = np.empty((_BAR_CELLS, COMPONENTS))
    state[:, 0] = -_BAR_FIELD * position / system.vt     # E_v rises along x: paths run towards -x
    state[:, 1] = 1e10 / system.scale
    state[:, 2] = 1e10 / system.scale
    system._finish(state, np.zeros(2), np.zeros(_BAR_CELLS))
    electrons, holes = system.nonlocal_tunneling_rates()
    kane_a, kane_b = kane_limit(_BAR_MASS, _BAR_GAP)
    expected = kane_a * _BAR_FIELD ** 2 * math.exp(-kane_b / _BAR_FIELD)   # occupation difference 1 - 7e-16
    # holes at every start whose path (11.1 nm towards -x) stays in the bar; electrons where both neighbouring end
    # points come from such starts
    hole_cells, electron_cells = np.arange(14, _BAR_CELLS - 1), np.arange(4, 26)
    errors = {'hole_rate': float(np.max(np.abs(holes[hole_cells] - expected))) / expected,
              'electron_rate': float(np.max(np.abs(electrons[electron_cells] - expected))) / expected,
              'paths_leaving_bar': float(np.max(np.abs(holes[:11]))) / expected}
    area = system.cell_area
    total_n, total_p = float(np.sum(electrons * area)), float(np.sum(holes * area))
    errors['pair_balance'] = abs(total_n - total_p) / total_p
    return _scaled(errors, {'hole_rate': 1e-8, 'electron_rate': 1e-8, 'paths_leaving_bar': 1e-12,
                            'pair_balance': 1e-13})


_ZENER_DX = 0.5e-9
_ZENER_P, _ZENER_I, _ZENER_N = 20, 160, 20          # cells: p+ 10 nm | i 80 nm | n+ 10 nm
_ZENER_GAP, _ZENER_MASS, _ZENER_DOPING, _ZENER_REVERSE = 0.7, 0.1, 1e26, 4.0


def _check_zener(results_by_name):
    """Solved p+ i n+ diode at reverse bias: the current against q G_Kane(F) (w - E_g / q F) h with the solved field F
    of the i layer, against q x the summed lagged pair sources, and zero tunnelling rates at equilibrium."""
    from .tunneling import kane_limit
    cells = _ZENER_P + _ZENER_I + _ZENER_N
    index = np.arange(cells)
    donors = np.where(index >= _ZENER_P + _ZENER_I, _ZENER_DOPING, 0.0)
    acceptors = np.where(index < _ZENER_P, _ZENER_DOPING, 0.0)
    system, materials = _system(cells, _ZENER_DX, _ZENER_GAP, donors, acceptors,
                                lambda system, mask: system.set_nonlocal_tunneling(mask, 0, _ZENER_MASS, 1.0, 2e-8),
                                lifetime=1e-3, max_bias_step=0.25)
    _solve_at(system, materials, 1, 0.0)
    _, equilibrium = system.nonlocal_tunneling_rates()
    current = abs(_solve_at(system, materials, 1, _ZENER_REVERSE))
    _, holes = system.nonlocal_tunneling_rates()
    psi = system.converged_state()['psi']
    first, last = _ZENER_P + _ZENER_I // 4, _ZENER_P + 3 * _ZENER_I // 4
    field = (psi[last] - psi[first]) / ((last - first) * _ZENER_DX)
    kane_a, kane_b = kane_limit(_ZENER_MASS, _ZENER_GAP)
    width = _ZENER_I * _ZENER_DX
    expected = (ELEMENTARY_CHARGE * kane_a * field ** 2 * math.exp(-kane_b / field) * (width - _ZENER_GAP / field)
                * _HEIGHT)
    lagged = ELEMENTARY_CHARGE * float(np.sum(system._lagged_sources[:, 1])) * system.scale
    # the balance on the contact's gross SG current: its net current (2e-2 A/m) is a difference of ~1e8 A/m terms
    # whose SG arguments carry the round-off of a ~155 V_T potential (eps x 155 ~ 3e-14 of gross, ~4e-4 of the net)
    gross = system.contact_current_gross(1)
    errors = {'zener_current': abs(current - expected) / expected,
              'lagged_balance': abs(current - abs(lagged)) / gross,
              'equilibrium_rate': float(np.max(np.abs(equilibrium))) / float(np.max(np.abs(holes)))}
    outcome = _scaled(errors, {'zener_current': 0.05, 'lagged_balance': 1e-13, 'equilibrium_rate': 1e-8})
    outcome['details'].update({'field': field, 'current': current, 'expected_current': expected,
                               'current_gross': gross})
    return outcome


# --- Schottky contacts --------------------------------------------------------------------------------------------

_SCHOTTKY_BARRIER, _SCHOTTKY_GAP = 0.6, 1.4      # wide gap: the hole (minority) current is negligible
_SCHOTTKY_RICHARDSON = 1.12e4                    # small A*: emission-limited (v_R / v_D ~ 5e-4)


def _schottky_system(cells, dx, donors, **options):
    """n bar with a Schottky contact (index 0, A*_n 1.12e4) on the left end cell and an ohmic one on the right."""
    system, materials = _system(cells, dx, _SCHOTTKY_GAP, donors, 0.0, lambda system, mask: None)
    system.set_schottky(0, _SCHOTTKY_BARRIER, _SCHOTTKY_RICHARDSON, 3.2e3, **options)
    return system, materials


def _richardson(voltage):
    return (_SCHOTTKY_RICHARDSON * _TEMPERATURE ** 2 * math.exp(-_SCHOTTKY_BARRIER / _VT)
            * math.expm1(voltage / _VT) * _HEIGHT)


def _check_schottky(results_by_name):
    """Richardson emission currents, image-force lowering (the applied factor and the current ratio) and the
    thermionic-field ideality of Schottky contacts."""
    from .carrier_models import ELECTRON_MASS
    errors, details = {}, {}
    plain, materials = _schottky_system(200, 5e-9, 1e22)
    for voltage in (0.1, 0.2, -0.3):
        current = _solve_at(plain, materials, 0, voltage)
        expected = _richardson(voltage)
        errors[f'richardson_{voltage}'] = abs(current - expected) / abs(expected)
    reverse = current
    image, materials = _schottky_system(200, 5e-9, 1e22, image_force=True)
    lowered = _solve_at(image, materials, 0, -0.3)
    psi = image.converged_state()['psi']
    face_field = (psi[1] - psi[0]) / 5e-9
    lowering = math.sqrt(ELEMENTARY_CHARGE * face_field / (4.0 * math.pi * _EPS * EPS0))
    factor = math.exp(lowering / _VT)
    (applied, _), _ = image._schottky.field_factors(image, 0, psi / _VT)
    errors['image_force_factor'] = abs(float(applied[0]) - factor) / factor
    errors['image_force_current'] = abs(lowered / reverse - factor) / factor
    details['image_force_lowering_eV'] = lowering
    # thermionic-field emission (Padovani-Stratton): ln J = q V / E_0 + ln(1 - e^(-V / V_T)) + ln(Phi - V - xi) / 2
    donors, mass = 1e25, 0.3
    tfe, materials = _schottky_system(400, 0.25e-9, donors, tunneling_mass=mass, tunneling_length=3e-8)
    low, high = 0.1, 0.2
    currents = [_solve_at(tfe, materials, 0, voltage) for voltage in (low, high)]
    e_00 = (ELEMENTARY_CHARGE * HBAR / 2.0 * math.sqrt(donors / (mass * ELECTRON_MASS * _EPS * EPS0))
            / ELEMENTARY_CHARGE)
    e_0 = e_00 / math.tanh(e_00 / _VT)
    xi = _VT * math.log(_DOS_C / donors)
    expected_log = ((high - low) / e_0 + math.log(-math.expm1(-high / _VT) / -math.expm1(-low / _VT))
                    + 0.5 * math.log((_SCHOTTKY_BARRIER - high - xi) / (_SCHOTTKY_BARRIER - low - xi)))
    ideality = (high - low) / (_VT * math.log(currents[1] / currents[0]))
    expected_ideality = (high - low) / (_VT * expected_log)
    errors['tfe_ideality'] = abs(ideality - expected_ideality) / expected_ideality
    details.update({'tfe_ideality': ideality, 'expected_tfe_ideality': expected_ideality,
                    'tfe_warnings': list(tfe.runtime_warnings)})
    tolerances = {name: 2e-3 for name in errors}
    tolerances.update({'image_force_factor': 1e-6, 'image_force_current': 3e-3, 'tfe_ideality': 0.03})
    outcome = _scaled(errors, tolerances)
    outcome['details'].update(details)
    return outcome


TUNNELING_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_wkb_kernel',
        label='Drift-diffusion: WKB tunnelling kernel',
        description=('tunneling.py on piecewise-linear profiles given as non-uniform segments: the one-band '
                     'transmission of a triangular barrier (m* 0.2, Phi 0.3 eV, F 1e8 V/m) at E = 0, 0.1, 0.25 eV '
                     'against exp(-4 sqrt(2 m* q) (Phi - E)^1.5 / (3 hbar F)); the two-band Kane integrals of a '
                     'uniform field (m_r 0.05, E_g 0.5 eV, F 5e7 V/m): 2 I_kappa = B / F, I_1 = pi E_g / (2 q F '
                     'kappa_0), kappa_0 = sqrt(m_r E_g) / hbar, and the rate against A F^2 exp(-B / F) (all 1e-12 '
                     'relative); the thermionic-field factor delta of a triangular barrier (m* 0.3, 0.6 eV, 1e8 V/m, '
                     '300 K; Gauss-Legendre in s) against scipy quad of int T(E) e^((Phi - E) / kT) dE / kT (1e-8); '
                     'the largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_kernel),
    SelfTestCase(
        name='semiconductor_nonlocal_band_to_band_uniform_field',
        label='Drift-diffusion: non-local band-to-band tunnelling in a uniform field',
        description=('nonlocal_band_to_band_tunneling (m_r 0.05, paths along x within 15 nm) on a band_edges bar of '
                     '40 cells of 1 nm (E_g 0.5 eV, contacts on the end cells) held at a uniform 4.5e7 V/m with '
                     'depleted carriers (n = p = 1e10): the hole generation of every start cell whose 11.1 nm path '
                     'fits in the bar and the electron generation of every cell fed by two such paths against the '
                     'Kane limit A F^2 exp(-B / F), A = q^2 sqrt(m_r) / (18 pi hbar^2 sqrt(E_g)), B = pi sqrt(m_r) '
                     'E_g^1.5 / (2 hbar q) (1e-8 relative: the WKB path is exactly linear), no generation from the '
                     'starts whose path leaves the bar (1e-12) and the summed electrons against the summed holes '
                     '(1e-13); the largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_nonlocal_uniform),
    SelfTestCase(
        name='semiconductor_zener_diode_current',
        label='Drift-diffusion: non-local Zener tunnelling current',
        description=('A p+ i n+ diode (band_edges, Boltzmann; N_A = N_D = 1e26, i layer 80 nm, 0.5 nm cells, E_g 0.7 '
                     'eV, long lifetimes) with nonlocal_band_to_band_tunneling (m_r 0.1) solved at 4 V reverse bias: '
                     'the contact current against q A F^2 exp(-B / F) (w - E_g / q F) h with F the solved field of the '
                     'i layer (5 %: the band bending into the doped layers and the occupation near them are not in '
                     'the formula), the current against q x the summed lagged pair sources (1e-13 of the contact '
                     'gross SG current 2.2e8 A/m: the net 2e-2 A/m is a difference of the 1e26 contact faces\' terms, '
                     'whose arguments carry the round-off of the 155 V_T potential, eps x 155 ~ 3e-14 of them) and '
                     'the rates of the equilibrium solve over the biased ones (1e-8); the largest error over its own '
                     'tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_zener),
    SelfTestCase(
        name='semiconductor_schottky_contact',
        label='Drift-diffusion: Schottky contact emission',
        description=('schottky_contact (Phi_B 0.6 eV, A*_n 1.12e4 A/(m^2 K^2): emission-limited) on an n bar (N_D '
                     '1e22, 200 cells of 5 nm, E_g 1.4 eV so the hole current is negligible, ohmic contact on the far '
                     'end): the currents at 0.1, 0.2 and -0.3 V against A* T^2 exp(-Phi_B / V_T) (exp(V / V_T) - 1) h '
                     '(2e-3: the diffusion-limited correction v_R / v_D ~ 5e-4); with image_force_lowering at -0.3 V '
                     'the applied factor against exp(dPhi / V_T), dPhi = sqrt(q E / (4 pi eps)) of the solved '
                     'contact-face field (1e-6), and the current ratio to the plain contact against it (3e-3); with '
                     'thermionic-field emission (N_D 1e25, m* 0.3, 0.25 nm cells) the ideality between 0.1 and 0.2 V '
                     'against the Padovani-Stratton ln J = q V / E_0 + ln(1 - e^(-V / V_T)) + ln(Phi_B - V - xi) / 2, '
                     'E_0 = E_00 coth(E_00 / kT), E_00 = (q hbar / 2) sqrt(N_D / (m* eps)) (3 %: saddle-point '
                     'formula, emission over the top neglected there); the largest error over its own tolerance, '
                     'mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_schottky),
)
