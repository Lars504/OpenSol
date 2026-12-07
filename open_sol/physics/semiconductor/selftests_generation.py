"""Field-driven generation self-tests of drift_diffusion on a host DriftDiffusionSystem (no model run): the edge-based
impact ionisation rate of a uniform-field bar against alpha(E) |J| / q over its free volume, with the published
coefficient formulas evaluated here independently, and the Hurkx band-to-band tunnelling rate of a depleted bar against
A D E^P exp(-B / E). Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, K_B
from ...model.schema import SelfTestCase
from .selftests_statistics import _scaled

_HEIGHT = 1e-6
_CELLS, _DX = 12, 10e-9
_DONORS = 1e23
_N_I = 1.0e16
_MU_N, _MU_P = 0.135, 0.048


def _label():
    return 'drift_diffusion generation selftest'


def _bar(temperature, configure):
    """A uniform n bar (_CELLS cells of _DX, contacts on the end cells) at `temperature` with configure(system, mask)
    applied, inputs set (no solve)."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion import DriftDiffusionSystem
    system = DriftDiffusionSystem(np.full(_CELLS, _DX), np.full(1, _HEIGHT), label=_label,
                                  linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    everywhere = np.ones(_CELLS, dtype=bool)
    configure(system, everywhere)
    system.add_doping(np.full(_CELLS, _DONORS), np.zeros(_CELLS))
    for name, cell in (('left', 0), ('right', _CELLS - 1)):
        mask = np.zeros(_CELLS, dtype=bool)
        mask[cell] = True
        system.add_contact(name, mask, 0.0)
    materials = {'eps_dc_xx': np.full(_CELLS, 11.7), 'eps_dc_yy': np.full(_CELLS, 11.7),
                 'n_intrinsic': np.full(_CELLS, _N_I), 'mobility_n': np.full(_CELLS, _MU_N),
                 'mobility_p': np.full(_CELLS, _MU_P), 'lifetime_n': np.full(_CELLS, 1e-6),
                 'lifetime_p': np.full(_CELLS, 1e-6), 'radiative_recombination': np.zeros(_CELLS)}
    system.set_inputs(materials, np.zeros(_CELLS), K_B * temperature / ELEMENTARY_CHARGE)
    return system


def _set_state(system, field, electrons, holes):
    """Keep a uniform-field state: psi falling by `field` [V/m] along x, uniform electrons / holes [1/m^3]."""
    from .drift_diffusion import COMPONENTS
    position = (np.arange(_CELLS) + 0.5) * _DX
    state = np.empty((_CELLS, COMPONENTS))
    state[:, 0] = -field * position / system.vt
    state[:, 1] = electrons / system.scale
    state[:, 2] = holes / system.scale
    system._finish(state, np.zeros(2), np.zeros(_CELLS))


def _impact_case(model, temperature, field):
    """(measured, expected) pairs per second per m of depth over the bar: the summed field_generation and alpha_n(E)
    |J_n| / q + alpha_p(E) |J_p| / q times the free length (the faces between free cells) x height."""
    from .carrier_models import VAN_OVERSTRAETEN
    system = _bar(temperature, lambda system, mask: system.set_impact_ionization(mask, model))
    holes = 1e20   # a hole current too (uniform, not equilibrium: only the impact rate is read)
    _set_state(system, field, _DONORS, holes)
    free = np.arange(_CELLS)[1:-1]
    measured = -float(np.sum(system.field_generation()[free] * system.cell_area[free]))
    if model == VAN_OVERSTRAETEN:   # Chynoweth with gamma(T); silicon: holes on the low-field branch
        thermal = 8.617333262e-5 * np.array([300.0, temperature])
        gamma = math.tanh(0.063 / (2.0 * thermal[0])) / math.tanh(0.063 / (2.0 * thermal[1]))
        alpha_n = 7.03e7 * gamma * math.exp(-1.231e8 * gamma / field)
        alpha_p = 1.582e8 * gamma * math.exp(-2.036e8 * gamma / field)
    else:   # Okuto-Crowell silicon
        shift = temperature - 300.0
        alpha_n = 0.426 * (1 + 3.05e-4 * shift) * field * math.exp(-(4.81e7 * (1 + 6.86e-4 * shift) / field) ** 2)
        alpha_p = 0.243 * (1 + 5.35e-4 * shift) * field * math.exp(-(6.53e7 * (1 + 5.67e-4 * shift) / field) ** 2)
    # drift-only SG flux of uniform carriers: |J| / q = mu n E per area
    rate = alpha_n * _MU_N * _DONORS * field + alpha_p * _MU_P * holes * field
    expected = rate * (free.size - 1) * _DX * _HEIGHT
    return measured, expected


def _check_impact(results_by_name):
    """Edge-based impact ionisation of a uniform-field bar against alpha |J| / q over the free length."""
    from .carrier_models import OKUTO_CROWELL, VAN_OVERSTRAETEN
    errors = {}
    for model, temperature, field in ((VAN_OVERSTRAETEN, 300.0, 3e7), (VAN_OVERSTRAETEN, 400.0, 4e7),
                                      (OKUTO_CROWELL, 350.0, 3e7)):
        measured, expected = _impact_case(model, temperature, field)
        errors[f'{model}_{temperature:.0f}K'] = abs(measured - expected) / expected
    return _scaled(errors, {name: 1e-10 for name in errors})


def _check_tunneling(results_by_name):
    """Hurkx band-to-band tunnelling of a depleted uniform-field bar against A D E^P exp(-B / E) over the free length;
    D = (n p - n_i^2) / ((n + n_i)(p + n_i)) ~ -1."""
    prefactor, field_b, power = 4e15, 1.9e9, 2.5
    errors = {}
    for field, carriers in ((8e7, 1e10), (1.5e8, 1e14)):
        system = _bar(300.0, lambda system, mask: system.set_band_to_band_tunneling(mask, prefactor, field_b, power))
        _set_state(system, field, carriers, carriers)
        free = np.arange(_CELLS)[1:-1]
        measured = float(np.sum(system.field_generation()[free] * system.cell_area[free]))
        depletion = (carriers * carriers - _N_I * _N_I) / ((carriers + _N_I) * (carriers + _N_I))
        rate = prefactor * depletion * field ** power * math.exp(-field_b / field)
        expected = rate * (free.size - 1) * _DX * _HEIGHT
        errors[f'E_{field:.1e}'] = abs(measured - expected) / abs(expected)
    return _scaled(errors, {name: 1e-10 for name in errors})


GENERATION_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_impact_ionization_rate',
        label='Drift-diffusion: edge-based impact ionisation rate',
        description=('DriftDiffusionCore.field_generation of the impact_ionization terms on a uniform n bar (N_D 1e23 '
                     '1/m^3, 12 cells of 10 nm, contacts on the end cells) held in a uniform field with uniform '
                     'electrons and holes (1e20 1/m^3): the summed pair generation against (alpha_n mu_n n + alpha_p '
                     'mu_p p) E x the free edge length x height (the SG flux of uniform carriers is pure drift; faces '
                     'touching a contact carry none), alpha from the published formulas written out here: van '
                     'Overstraeten-de Man silicon with gamma(T) at 300 K / 3e7 V/m and 400 K / 4e7 V/m, Okuto-Crowell '
                     'silicon at 350 K / 3e7 V/m; tolerance 1e-10 relative, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_impact),
    SelfTestCase(
        name='semiconductor_band_to_band_tunneling_rate',
        label='Drift-diffusion: edge-based band-to-band tunnelling rate',
        description=('DriftDiffusionCore.field_generation of the band_to_band_tunneling terms (Hurkx, silicon A 4e15 '
                     '1/(m^3 s), B 1.9e9 V/m, P 2.5) on the bar of semiconductor_impact_ionization_rate held in a '
                     'uniform field with depleted carriers (n = p = 1e10 at 8e7 V/m, 1e14 at 1.5e8 V/m): the summed net '
                     'rate against A D E^P exp(-B / E) x the free edge length x height, D = (n p - n_i^2) / ((n + '
                     'n_i)(p + n_i)) written out here; tolerance 1e-10 relative, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_tunneling),
)
