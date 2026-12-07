"""Heterointerface self-tests of drift_diffusion on host DriftDiffusionSystems (no model run): the thermionic-emission
resistance of a single conduction band barrier (an n-n heterojunction with flat bands at equilibrium) against the
series sum of the analytic bulk and Richardson resistances. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, K_B
from ...model.schema import SelfTestCase
from .selftests_statistics import _scaled

_TEMPERATURE = 300.0
_VT = K_B * _TEMPERATURE / ELEMENTARY_CHARGE
_HEIGHT = 1e-6
_CELLS, _DX = 40, 5e-9          # material A on cells 0-19, the barrier material B on 20-39
_DOS_C, _DOS_V, _GAP = 2.86e25, 3.10e25, 1.124
_AFFINITY, _BARRIER = 4.05, 0.1   # chi of A [eV]; B has chi - _BARRIER (its conduction band edge _BARRIER higher)
_DONORS_A = 1e23
_MU_N, _MU_P = 0.135, 0.048
_RICHARDSON = (1.12e6, 3.2e5)


def _label():
    return 'drift_diffusion interface selftest'


def _n_i():
    return math.sqrt(_DOS_C * _DOS_V) * math.exp(-_GAP / (2.0 * _VT))


def _barrier_bar():
    """The n-n heterojunction bar (band_edges, Boltzmann) with thermionic_emission everywhere, contacts on the end
    cells; N_D of B chosen so the equilibrium bands are flat (n_B = n_A exp(-barrier / V_T)). Returns (system,
    the set_inputs materials, n_A, n_B)."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .carrier_models import BAND_EDGES, CarrierModels
    from .drift_diffusion import DriftDiffusionSystem
    system = DriftDiffusionSystem(np.full(_CELLS, _DX), np.full(1, _HEIGHT), label=_label, tolerance=1e-11,
                                  max_newton_iterations=60, max_bias_step=0.1,
                                  linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    system.set_carrier_models(CarrierModels(band_model=BAND_EDGES))
    everywhere = np.ones(_CELLS, dtype=bool)
    system.set_thermionic_emission(everywhere, *_RICHARDSON)
    n_i = _n_i()
    n_a = _DONORS_A / 2.0 + math.sqrt(_DONORS_A ** 2 / 4.0 + n_i ** 2)
    n_b = n_a * math.exp(-_BARRIER / _VT)
    barrier = np.arange(_CELLS) >= _CELLS // 2
    system.add_doping(np.where(barrier, n_b - n_i ** 2 / n_b, _DONORS_A), np.zeros(_CELLS))
    for name, cell in (('left', 0), ('right', _CELLS - 1)):
        mask = np.zeros(_CELLS, dtype=bool)
        mask[cell] = True
        system.add_contact(name, mask, 0.0)
    materials = {'eps_dc_xx': np.full(_CELLS, 11.7), 'eps_dc_yy': np.full(_CELLS, 11.7),
                 'n_intrinsic': np.full(_CELLS, n_i), 'mobility_n': np.full(_CELLS, _MU_N),
                 'mobility_p': np.full(_CELLS, _MU_P), 'lifetime_n': np.full(_CELLS, 1e-6),
                 'lifetime_p': np.full(_CELLS, 1e-6), 'radiative_recombination': np.zeros(_CELLS),
                 'dos_conduction': np.full(_CELLS, _DOS_C), 'dos_valence': np.full(_CELLS, _DOS_V),
                 'band_gap': np.full(_CELLS, _GAP),
                 'electron_affinity': np.where(barrier, _AFFINITY - _BARRIER, _AFFINITY)}
    return system, materials, n_a, n_b


def _check_thermionic(results_by_name):
    """Linear-response conductance (I(+V) - I(-V)) / 2 V of the barrier bar against h / (R_A + R_TE + R_B): R = 19 dx /
    (q mu_n n) per side (19 SG faces between cell centres, exact for uniform carriers), R_TE = V_T / (q v n_B) with v =
    A*_n T^2 / (q N_c) (minority holes 1e-14 of it); the equilibrium potential step across the interface (flat bands)
    too."""
    bias = 2e-5
    system, materials, n_a, n_b = _barrier_bar()
    currents = []
    for voltage in (0.0, bias, -bias):
        system.contact_voltages[1] = voltage
        system.set_inputs(materials, np.zeros(_CELLS), _VT)
        system.solve()
        if voltage == 0.0:
            psi = system.outputs()['V'].ravel()
            flat = float(np.max(np.abs(psi[1:-1] - psi[1])))
        currents.append(sum(system.contact_currents(1)))
    conductance = abs(currents[1] - currents[2]) / (2.0 * bias)
    velocity = _RICHARDSON[0] * _TEMPERATURE ** 2 / (ELEMENTARY_CHARGE * _DOS_C)
    faces = _CELLS // 2 - 1
    resistance = (faces * _DX / (ELEMENTARY_CHARGE * _MU_N * n_a) + faces * _DX / (ELEMENTARY_CHARGE * _MU_N * n_b)
                  + _VT / (ELEMENTARY_CHARGE * velocity * n_b))
    expected = _HEIGHT / resistance
    errors = {'conductance': abs(conductance - expected) / expected, 'flat_band_V': flat / _VT}
    return _scaled(errors, {'conductance': 1e-5, 'flat_band_V': 1e-8})


INTERFACE_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_thermionic_emission_barrier',
        label='Drift-diffusion: thermionic emission over a single barrier',
        description=('An n-n heterojunction bar (band_model band_edges, Boltzmann; 40 cells of 5 nm, material B on '
                     'the right half with its conduction band 0.1 eV higher, N_D 1e23 on the left and on the right the '
                     'donors that keep the equilibrium bands flat, contacts on the end cells) with thermionic_emission '
                     '(A*_n 1.12e6 A/(m^2 K^2)): the linear-response conductance (I(+V) - I(-V)) / 2 V at V = 2e-5 V '
                     'against h / (R_A + R_TE + R_B), R_TE = V_T / (q v n_B), v = A* T^2 / (q N_c) the Richardson '
                     'velocity (~40 % of the total; 1e-5), and the flat equilibrium potential (1e-8 V_T); the largest '
                     'error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_thermionic),
)
