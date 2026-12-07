"""Field-driven generation self-tests of drift_diffusion on a host DriftDiffusionSystem (no model run): the edge-based
impact ionisation rate of a uniform-field bar against alpha(E) |J| / q over its free volume, with the published
coefficient formulas evaluated here independently, the Hurkx and Kane band-to-band tunnelling rates of a depleted bar
against A D E^P exp(-B / E) and A_K D E^2 / sqrt(E_g) exp(-B_K E_g^1.5 / E), and the Hurkx trap-assisted tunnelling
excess of a plate at an oblique uniform field. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, HBAR, K_B
from ...model.schema import SelfTestCase
from .selftests_statistics import _scaled

_HEIGHT = 1e-6
_CELLS, _DX = 12, 10e-9
_DONORS = 1e23
_N_I = 1.0e16
_MU_N, _MU_P = 0.135, 0.048


def _label():
    return 'drift_diffusion generation selftest'


def _solver():
    from ...solvers.sparse_direct import SparseDirectSolver
    return SparseDirectSolver(back_end='scipy_splu', backend='cpu')


def _materials(count):
    """Uniform material arrays of the generation tests (count cells or mesh elements)."""
    return {'eps_dc_xx': np.full(count, 11.7), 'eps_dc_yy': np.full(count, 11.7), 'eps_dc_zz': np.full(count, 11.7),
            'n_intrinsic': np.full(count, _N_I), 'mobility_n': np.full(count, _MU_N),
            'mobility_p': np.full(count, _MU_P), 'lifetime_n': np.full(count, 1e-6),
            'lifetime_p': np.full(count, 1e-6), 'radiative_recombination': np.zeros(count)}


def _bar(temperature, configure, depth=None):
    """A uniform n bar (_CELLS cells of _DX, contacts on the end cells) at `temperature` with configure(system, mask)
    applied, inputs set (no solve); depth [m]: a 3D bar (DriftDiffusionSystem3D, one voxel of _HEIGHT x depth across)."""
    if depth is None:
        from .drift_diffusion import DriftDiffusionSystem
        system = DriftDiffusionSystem(np.full(_CELLS, _DX), np.full(1, _HEIGHT), label=_label, linear_solver=_solver())
    else:
        from .drift_diffusion_3d import DriftDiffusionSystem3D
        system = DriftDiffusionSystem3D(np.full(_CELLS, _DX), np.full(1, _HEIGHT), np.full(1, depth), label=_label,
                                        linear_solver=_solver())
    everywhere = np.ones(_CELLS, dtype=bool)
    configure(system, everywhere)
    system.add_doping(np.full(_CELLS, _DONORS), np.zeros(_CELLS))
    for name, cell in (('left', 0), ('right', _CELLS - 1)):
        mask = np.zeros(_CELLS, dtype=bool)
        mask[cell] = True
        system.add_contact(name, mask, 0.0)
    system.set_inputs(_materials(_CELLS), np.zeros(_CELLS), K_B * temperature / ELEMENTARY_CHARGE)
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


_IMPACT_HOLES = 1e20   # a hole current too (uniform, not equilibrium: only the impact rate is read)
_DEPTH = 2e-7          # z width of the 3D bars


def _alphas(model, temperature, field):
    """(alpha_n, alpha_p) [1/m] of the published formulas, written out here."""
    from .carrier_models import VAN_OVERSTRAETEN
    if model == VAN_OVERSTRAETEN:   # Chynoweth with gamma(T); silicon: holes on the low-field branch
        thermal = 8.617333262e-5 * np.array([300.0, temperature])
        gamma = math.tanh(0.063 / (2.0 * thermal[0])) / math.tanh(0.063 / (2.0 * thermal[1]))
        return (7.03e7 * gamma * math.exp(-1.231e8 * gamma / field),
                1.582e8 * gamma * math.exp(-2.036e8 * gamma / field))
    shift = temperature - 300.0   # Okuto-Crowell silicon
    return (0.426 * (1 + 3.05e-4 * shift) * field * math.exp(-(4.81e7 * (1 + 6.86e-4 * shift) / field) ** 2),
            0.243 * (1 + 5.35e-4 * shift) * field * math.exp(-(6.53e7 * (1 + 5.67e-4 * shift) / field) ** 2))


def _impact_rate(model, temperature, field):
    """alpha_n |J_n| / q + alpha_p |J_p| / q [1/(m^3 s)] of uniform carriers (N_D, _IMPACT_HOLES) in a uniform field:
    the drift-only SG flux |J| / q = mu n E."""
    alpha_n, alpha_p = _alphas(model, temperature, field)
    return alpha_n * _MU_N * _DONORS * field + alpha_p * _MU_P * _IMPACT_HOLES * field


def _impact_case(model, temperature, field, depth=None):
    """(measured, expected) pairs per second (2D: per m of depth) over the bar: the summed field_generation and the
    _impact_rate times the free length (the faces between free cells) x height (x depth in 3D)."""
    system = _bar(temperature, lambda system, mask: system.set_impact_ionization(mask, model), depth)
    _set_state(system, field, _DONORS, _IMPACT_HOLES)
    free = np.arange(_CELLS)[1:-1]
    measured = -float(np.sum(system.field_generation()[free] * system.cell_area[free]))
    expected = _impact_rate(model, temperature, field) * (free.size - 1) * _DX * _HEIGHT * (depth or 1.0)
    return measured, expected


def _check_impact(results_by_name):
    """Edge-based impact ionisation of a uniform-field bar (2D, and one 3D case) against alpha |J| / q over the free
    length."""
    from .carrier_models import OKUTO_CROWELL, VAN_OVERSTRAETEN
    errors = {}
    for model, temperature, field, depth in ((VAN_OVERSTRAETEN, 300.0, 3e7, None), (VAN_OVERSTRAETEN, 400.0, 4e7, None),
                                             (OKUTO_CROWELL, 350.0, 3e7, None),
                                             (VAN_OVERSTRAETEN, 300.0, 3e7, _DEPTH)):
        measured, expected = _impact_case(model, temperature, field, depth)
        errors[f"{model}_{temperature:.0f}K{'_3d' if depth else ''}"] = abs(measured - expected) / expected
    return _scaled(errors, {name: 1e-10 for name in errors})


def _check_tunneling(results_by_name):
    """Hurkx band-to-band tunnelling of a depleted uniform-field bar (2D, and one 3D case) against A D E^P exp(-B / E)
    over the free length; D = (n p - n_i^2) / ((n + n_i)(p + n_i)) ~ -1."""
    prefactor, field_b, power = 4e15, 1.9e9, 2.5
    errors = {}
    for field, carriers, depth in ((8e7, 1e10, None), (1.5e8, 1e14, None), (8e7, 1e10, _DEPTH)):
        system = _bar(300.0, lambda system, mask: system.set_band_to_band_tunneling(mask, prefactor, field_b, power),
                      depth)
        _set_state(system, field, carriers, carriers)
        free = np.arange(_CELLS)[1:-1]
        measured = float(np.sum(system.field_generation()[free] * system.cell_area[free]))
        depletion = (carriers * carriers - _N_I * _N_I) / ((carriers + _N_I) * (carriers + _N_I))
        rate = prefactor * depletion * field ** power * math.exp(-field_b / field)
        expected = rate * (free.size - 1) * _DX * _HEIGHT * (depth or 1.0)
        errors[f"E_{field:.1e}{'_3d' if depth else ''}"] = abs(measured - expected) / abs(expected)
    return _scaled(errors, {name: 1e-10 for name in errors})


def _check_triangle_generation(results_by_name):
    """Element-based impact ionisation and band-to-band tunnelling on a jittered 6 x 4 triangle plate (fem mesh, a
    contact on one corner element) at an oblique uniform field: every free node's field_generation against -alpha |J| /
    q and A D E^P exp(-B / E) (the P1 field and the element current vector are exact for a linear potential and uniform
    carriers; the lumped shares of a free node sum to its control volume)."""
    from .carrier_models import VAN_OVERSTRAETEN
    from .drift_diffusion import COMPONENTS
    from .drift_diffusion_fem import FEMDriftDiffusionSystem
    from .selftests_statistics import _triangle_mesh
    mesh = _triangle_mesh(6, 4, _DX, jitter=0.15)
    elements = mesh.n_elements
    field_x, field_y = 2.4e7, -1.8e7
    magnitude = math.hypot(field_x, field_y)
    prefactor, field_b, power, depleted = 4e15, 1.9e9, 2.5, 1e10
    depletion = (depleted * depleted - _N_I * _N_I) / ((depleted + _N_I) * (depleted + _N_I))
    cases = (('impact', lambda system, mask: system.set_impact_ionization(mask, VAN_OVERSTRAETEN),
              _DONORS, _IMPACT_HOLES, -_impact_rate(VAN_OVERSTRAETEN, 300.0, magnitude)),
             ('tunneling', lambda system, mask: system.set_band_to_band_tunneling(mask, prefactor, field_b, power),
              depleted, depleted, prefactor * depletion * magnitude ** power * math.exp(-field_b / magnitude)))
    vt = K_B * 300.0 / ELEMENTARY_CHARGE
    errors = {}
    for name, configure, electrons, holes, expected in cases:
        system = FEMDriftDiffusionSystem(mesh, _label, linear_solver=_solver())
        configure(system, np.ones(elements, dtype=bool))
        system.add_doping(np.full(elements, _DONORS), np.zeros(elements))
        contact = np.zeros(elements, dtype=bool)
        contact[0] = True
        system.add_contact('corner', contact, 0.0)
        system.set_inputs(_materials(elements), np.zeros(elements), vt)
        points = mesh.points[system.nodes]
        state = np.empty((system.n_cells, COMPONENTS))
        state[:, 0] = -(field_x * points[:, 0] + field_y * points[:, 1]) / vt
        state[:, 1] = electrons / system.scale
        state[:, 2] = holes / system.scale
        system._finish(state, np.zeros(1), np.zeros(system.n_cells))
        rates = system.field_generation()[~system.contact_cells]
        errors[name] = float(np.max(np.abs(rates - expected))) / abs(expected)
    return _scaled(errors, {name: 1e-10 for name in errors})


def _check_kane(results_by_name):
    """Kane band-to-band tunnelling (carrier_models.kane_tunneling_parameters, silicon A_K, B_K and E_g 1.12 / 0.66 eV)
    of a depleted uniform-field bar against A_K D E^2 / sqrt(E_g) exp(-B_K E_g^1.5 / E) over the free length."""
    from .carrier_models import kane_tunneling_parameters
    kane_a, kane_b = 3.5e23, 2.25e9
    errors = {}
    for gap, field in ((1.12, 1e8), (0.66, 4e7)):
        parameters = kane_tunneling_parameters(kane_a, kane_b, gap)
        system = _bar(300.0, lambda system, mask: system.set_band_to_band_tunneling(mask, *parameters))
        carriers = 1e10
        _set_state(system, field, carriers, carriers)
        free = np.arange(_CELLS)[1:-1]
        measured = float(np.sum(system.field_generation()[free] * system.cell_area[free]))
        depletion = (carriers * carriers - _N_I * _N_I) / ((carriers + _N_I) * (carriers + _N_I))
        rate = kane_a * depletion * field ** 2 / math.sqrt(gap) * math.exp(-kane_b * gap ** 1.5 / field)
        expected = rate * (free.size - 1) * _DX * _HEIGHT
        errors[f'E_g_{gap}'] = abs(measured - expected) / abs(expected)
    return _scaled(errors, {name: 1e-10 for name in errors})


_PLATE = (7, 5)   # cells of the trap-assisted tunnelling plate (10 nm each)


def _check_trap_tunneling(results_by_name):
    """Hurkx trap-assisted tunnelling on a 7 x 5 plate held at a uniform oblique field with depleted carriers: per free
    cell the field_generation excess against the SRH rate with tau / (1 + Gamma) minus the plain one, Gamma = 2 sqrt(3
    pi) (E / F) exp((E / F)^2), F = sqrt(24 m* m_0 (kT)^3) / (q hbar) written out here (|E| exact: the potential is
    linear, so every central and one-sided cell gradient is)."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion import COMPONENTS, DriftDiffusionSystem
    nx, ny = _PLATE
    cells = nx * ny
    tau_n, tau_p, masses = 1e-6, 3e-7, (0.25, 0.4)
    temperature = 300.0
    vt = K_B * temperature / ELEMENTARY_CHARGE
    errors = {}
    for field_x, field_y in ((2.4e7, 1.8e7), (5e7, -3e7)):
        system = DriftDiffusionSystem(np.full(nx, _DX), np.full(ny, _DX), label=_label,
                                      linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
        system.set_trap_assisted_tunneling(np.ones(cells, dtype=bool), *masses)
        system.add_doping(np.full(cells, _DONORS), np.zeros(cells))
        contact = np.zeros(cells, dtype=bool)
        contact[0] = True
        system.add_contact('corner', contact, 0.0)
        materials = {'eps_dc_xx': np.full(cells, 11.7), 'eps_dc_yy': np.full(cells, 11.7),
                     'n_intrinsic': np.full(cells, _N_I), 'mobility_n': np.full(cells, _MU_N),
                     'mobility_p': np.full(cells, _MU_P), 'lifetime_n': np.full(cells, tau_n),
                     'lifetime_p': np.full(cells, tau_p), 'radiative_recombination': np.zeros(cells)}
        system.set_inputs(materials, np.zeros(cells), vt)
        x = ((np.arange(nx) + 0.5) * _DX)[:, None]
        y = ((np.arange(ny) + 0.5) * _DX)[None, :]
        carriers = 1e12
        state = np.empty((cells, COMPONENTS))
        state[:, 0] = (-(field_x * x + field_y * y) / vt).ravel()
        state[:, 1] = carriers / system.scale
        state[:, 2] = carriers / system.scale
        system._finish(state, np.zeros(1), np.zeros(cells))
        measured = system.field_generation()[1:]
        magnitude = math.hypot(field_x, field_y)
        thermal = K_B * temperature
        enhancement = []
        for mass in masses:
            reference = math.sqrt(24.0 * mass * 9.1093837015e-31 * thermal ** 3) / (ELEMENTARY_CHARGE * HBAR)
            ratio = magnitude / reference
            enhancement.append(2.0 * math.sqrt(3.0 * math.pi) * ratio * math.exp(ratio * ratio))
        excess, shift = carriers * carriers - _N_I * _N_I, carriers + _N_I
        plain = tau_p * shift + tau_n * shift
        enhanced = tau_p / (1.0 + enhancement[1]) * shift + tau_n / (1.0 + enhancement[0]) * shift
        expected = excess * (1.0 / enhanced - 1.0 / plain)
        errors[f'E_{magnitude:.2e}'] = float(np.max(np.abs(measured - expected))) / abs(expected)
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
                     'silicon at 350 K / 3e7 V/m, and the 300 K case on the same bar as 3D voxels (DriftDiffusionSystem3D, '
                     '0.2 um deep: x depth); tolerance 1e-10 relative, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_impact),
    SelfTestCase(
        name='semiconductor_band_to_band_tunneling_rate',
        label='Drift-diffusion: edge-based band-to-band tunnelling rate',
        description=('DriftDiffusionCore.field_generation of the band_to_band_tunneling terms (Hurkx, silicon A 4e15 '
                     '1/(m^3 s), B 1.9e9 V/m, P 2.5) on the bar of semiconductor_impact_ionization_rate held in a '
                     'uniform field with depleted carriers (n = p = 1e10 at 8e7 V/m, 1e14 at 1.5e8 V/m): the summed net '
                     'rate against A D E^P exp(-B / E) x the free edge length x height, D = (n p - n_i^2) / ((n + '
                     'n_i)(p + n_i)) written out here, and the 8e7 V/m case as 3D voxels (0.2 um deep); tolerance '
                     '1e-10 relative, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_tunneling),
    SelfTestCase(
        name='semiconductor_kane_tunneling_rate',
        label='Drift-diffusion: Kane band-to-band tunnelling rate',
        description=('band_to_band_tunneling model kane (carrier_models.kane_tunneling_parameters, silicon A_K 3.5e23 '
                     'eV^0.5/(m s V^2), B_K 2.25e9 V/(m eV^1.5)) on the bar of semiconductor_impact_ionization_rate, '
                     'depleted (n = p = 1e10), at E_g 1.12 eV / 1e8 V/m and 0.66 eV / 4e7 V/m: the summed net rate '
                     'against A_K D E^2 / sqrt(E_g) exp(-B_K E_g^1.5 / E) x the free edge length x height written out '
                     'here; tolerance 1e-10 relative, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_kane),
    SelfTestCase(
        name='semiconductor_triangle_field_generation',
        label='Drift-diffusion: element-based impact ionisation and tunnelling on triangles',
        description=('FEMDriftDiffusionSystem element-based field generation on a 6 x 4 plate of 10 nm squares split '
                     'into triangles (alternating diagonals, interior nodes jittered by up to 15 %; a contact on one '
                     'corner element) held at a linear potential of field (2.4e7, -1.8e7) V/m: van Overstraeten-de Man '
                     'impact ionisation with uniform n = 1e23, p = 1e20 against -(alpha_n mu_n n + alpha_p mu_p p) |E| '
                     'and Hurkx band-to-band tunnelling with depleted carriers against A D |E|^P exp(-B / |E|), at '
                     'every free node (exact: P1 field, element current vector of uniform drift, lumped shares); max '
                     'relative error, tolerance 1e-10, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_triangle_generation),
    SelfTestCase(
        name='semiconductor_trap_assisted_tunneling_rate',
        label='Drift-diffusion: Hurkx trap-assisted tunnelling rate',
        description=('trap_assisted_tunneling (m*_n 0.25, m*_p 0.4) on a 7 x 5 plate of 10 nm cells (N_D 1e23, '
                     'tau_n 1e-6 s, tau_p 3e-7 s, a contact on one corner cell) held at a linear potential of field '
                     '(2.4e7, 1.8e7) and (5e7, -3e7) V/m with depleted carriers (n = p = 1e12): per free cell the '
                     'field_generation excess against the SRH rate with tau / (1 + Gamma) minus the plain one, Gamma = '
                     '2 sqrt(3 pi) (E / F) exp((E / F)^2), F = sqrt(24 m* m_0 (kT)^3) / (q hbar) written out here '
                     '(both field components and the one-sided edge gradients enter); max relative error, tolerance '
                     '1e-10, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_trap_tunneling),
)
