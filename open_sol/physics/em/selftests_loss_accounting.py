"""Self-tests of the 2D FDTD loss accounting: the pole dissipation form of the Drude / Lorentz kernels (cpu twins and
CUDA), the H_z harmonic absorbed power at a metal interface against the FDFD flux balance and the H_z metal | Kerr split
of the face pole / nonlinear powers."""
import cmath
import math

import numpy as np

from ...core.constants import EPS0
from ...model.schema import FREQUENCY_DOMAIN_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import PERIODIC_Y, SubChecks, vertical_line
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_PHYSICS = 'em'

# ---- em_pole_dissipation: float32 cells driven by a prescribed cw E^n = E0 cos(omega n dt), started in the discrete
# steady state; each step's heat from the fused loss kernels against the work E^n xbar minus the stored-energy change ----
_DISSIPATION_DT = 1e-17                 # s
_STEPS_PER_PERIOD = 200                 # omega dt = 2 pi / 200 (omega = 3.14e15 rad/s, 600 nm)
_DISSIPATION_PERIODS = 3
_WINDOW_STEPS = 67                      # ~1/3 period: windows over which the stored pole energy changes
_DISSIPATION_FIELD = 1e7                # V/m
_DISSIPATION_SHAPE = (4, 4)             # cell (0, 0) is off the pole (drive / face weight 0)
_FACE_WEIGHT = 0.5                      # hz face weight of the pole cells (folded into the face drive)
_DISSIPATION_DRUDE = (1.37e16, 1e14)    # omega_p [rad/s], gamma [1/s]: gamma / omega ~ 0.03, stored >> dissipated
_DISSIPATION_LORENTZ = (1.0, 4e15, 1e14)   # delta_eps, omega_0 [rad/s], gamma [1/s]
_IDENTITY_TOLERANCE = 1e-3              # relative window heat (float32 J / P at gamma dt 1e-3)
_STEADY_TOLERANCE = 5e-3                # cycle-mean heat vs the continuum Im chi loss (leap-frog O((omega dt)^2) ~ 2e-4)
_WORK_DIFFERS_MIN = 0.5                 # the window J.E work must miss the heat by more than this (test is selective)

# ---- em_hz_harmonic_metal_absorption: y-periodic strip 3 x 0.4 um, CPML along x, uniform 10 nm mesh; an E_y / H_z
# plane wave (1 um) from a line source at the centre of column 50 hits a Drude block filling the lower half of the
# period (x = 1.5..1.9 um): its top face (y = 0.2 um) and the wrapped bottom face carry the normal E_y, which jumps
# there. Flux lines at x = 1.2 / 2.2 um (FDFD run) give the absorbed power front - back. ----
_METAL_CELL = 10e-9                     # m
_METAL_SIZE = (3e-6, 0.4e-6)            # m
_METAL_SOURCE_X = 50.5 * _METAL_CELL    # m, centre of column 50
_METAL_BLOCK = {'x0': 1.5e-6, 'y0': 0.0, 'x1': 1.9e-6, 'y1': 0.2e-6}
_METAL_FLUX_X = {'front': 1.2e-6, 'back': 2.2e-6}
# omega_p [rad/s], gamma [1/s], eps_inf: eps ~ -13 - 7.5j at 1 um, skin depth ~42 nm; (omega_p dt)^2 / 4 = 0.009 keeps
# the default courant_factor 0.99 stable at eps_inf 1 (0.98 + 0.009 <= 1)
_METAL_DRUDE = (8e15, 1e15, 1.0)
_METAL_WAVELENGTH = 1e-6                # m
_METAL_BANDWIDTH = 0.5
_METAL_AUTO_SHUTOFF = 1e-6
_METAL_RUNS = {'fdtd': 'em_fdtd_hz', 'fdfd': 'em_fdfd_hz'}
_FDFD_BALANCE_TOLERANCE = 0.02          # FDFD absorbed_power integral vs its own flux balance
_HARMONIC_BALANCE_TOLERANCE = 0.03      # harmonic FDTD absorbed_power_harmonic integral vs the FDFD flux balance

# ---- em_hz_metal_kerr_loss_split: y-periodic strip 3 x 0.1 um, 10 nm cells; a 1 V/m gaussian pulse (1 um, bandwidth
# 0.5) crosses a Kerr / TPA slab (x = 1.3..1.5 um, vacuum background) into a Drude block right behind it (x = 1.5..1.7
# um, the _METAL_DRUDE metal): the shared E_y face at x = 1.5 um carries pole power (metal side) and TPA power (Kerr
# side). At 1 V/m the TPA loss is ~1e-20 of the metal's, so the Kerr cells' heat is the cross-talk. ----
_SPLIT_SIZE = (3e-6, 0.1e-6)            # m
_SPLIT_SOURCE_X = 0.505e-6              # m
_SPLIT_KERR = {'x0': 1.3e-6, 'y0': 0.0, 'x1': 1.5e-6, 'y1': 0.1e-6}
_SPLIT_METAL = {'x0': 1.5e-6, 'y0': 0.0, 'x1': 1.7e-6, 'y1': 0.1e-6}
_SPLIT_MEDIUM = {'n2': 3e-18, 'tpa_beta': 7.5e-11}
_SPLIT_DURATION = 40e-15                # s: pulse ends at 19 fs, the metal current decays in 1 / gamma = 1 fs
_SPLIT_VALUES = {'metal': 'metal_absorbed', 'kerr': 'kerr_absorbed'}   # derived integrals [W/m] per selection
_SPLIT_TOLERANCE = 1e-6                 # Kerr heat / metal heat (a shared membership mask gives ~1e-2)


# ---- pole dissipation (no model run) ----
def _pole_coefficients(kind):
    """(pole, damping, restoring, drive) float32 velocity-form coefficients of the Drude or Lorentz test pole."""
    from .materials import DrudePole, LorentzPole
    if kind == 'drude':
        pole = DrudePole(*_DISSIPATION_DRUDE)
        damping, drive = pole.ade_coefficients(_DISSIPATION_DT)
        return pole, damping, np.float32(0.0), drive
    pole = LorentzPole(*_DISSIPATION_LORENTZ)
    damping, restoring, drive = pole.ade_coefficients(_DISSIPATION_DT)
    return pole, damping, restoring, drive


def _steady_start(kind, damping, restoring, effective_drive, theta):
    """(x, P) at the start of the discrete cw steady state of E^n = E0 cos(theta n): Drude x = J^{-1/2}; Lorentz x =
    dp^{-1/2} = P^0 - P^{-1}, P = P^0 (phasors of the velocity-form recursion with the rounded coefficients)."""
    d, r = float(damping), float(restoring)
    if kind == 'drude':
        half_step = cmath.exp(0.5j * theta)
        current = effective_drive * _DISSIPATION_FIELD / (half_step - (1.0 + d) / half_step)
        return (current / half_step).real, 0.0
    polarization = effective_drive * _DISSIPATION_FIELD / ((cmath.exp(1j * theta) - 1.0)
                                                           - (1.0 + d) * (1.0 - cmath.exp(-1j * theta)) + r)
    return (polarization * (1.0 - cmath.exp(-1j * theta))).real, polarization.real


def _dissipation_stepper(xp, kind, engine, damping, restoring, drive, scale, x, polarization, e, q):
    """step() of the fused loss kernel of (kind, engine) on the cell arrays; scale = the ez drive mask / hz face
    weight."""
    from .solvers import fdtd_ez_2d_kernels as ez_kernels
    from .solvers import fdtd_hz_2d_kernels as hz_kernels
    d, dt = float(damping), _DISSIPATION_DT
    if engine == 'ez':
        drive_cells = xp.asarray(np.float32(drive) * scale)
        total = xp.zeros_like(x)
        if kind == 'drude':
            return lambda: ez_kernels.drude_j_update_store_loss(damping, drive_cells, np.float32(-d * dt), e, x,
                                                                total, q)
        return lambda: ez_kernels.lorentz_p_update_loss(damping, restoring, drive_cells, np.float32(-d), e,
                                                        polarization, x, q)
    weight = xp.asarray(scale)
    if kind == 'drude':
        return lambda: hz_kernels.drude_j_update_power(damping, drive, weight, np.float32(-d), e, x, q)
    return lambda: hz_kernels.lorentz_p_update_power(damping, restoring, drive, weight, np.float32(-d / dt), e,
                                                     polarization, x, q)


def _dissipation_run(xp, kind, engine):
    """{measure: value} of one (kind, engine) run: window identity error, J.E work deviation, steady cycle-mean error,
    smallest pole-cell step heat, largest off-pole heat."""
    from ...core.backend import to_host
    dt, theta = _DISSIPATION_DT, 2.0 * math.pi / _STEPS_PER_PERIOD
    off_pole = np.zeros(_DISSIPATION_SHAPE, dtype=bool)
    off_pole[0, 0] = True
    on_pole = ~off_pole
    cell_weight = 1.0 if engine == 'ez' else _FACE_WEIGHT
    scale = np.where(off_pole, 0.0, cell_weight).astype(np.float32)
    pole, damping, restoring, drive = _pole_coefficients(kind)
    d, r = float(damping), float(restoring)
    cell_drive = float(drive) * scale.astype(np.float64)   # D of each cell / face (0 off the pole)
    start_x, start_p = _steady_start(kind, damping, restoring, float(drive) * cell_weight, theta)
    x = xp.asarray(np.where(off_pole, 0.0, start_x).astype(np.float32))
    polarization = xp.asarray(np.where(off_pole, 0.0, start_p).astype(np.float32))
    e = xp.zeros(_DISSIPATION_SHAPE, dtype=np.float32)
    q = xp.zeros(_DISSIPATION_SHAPE, dtype=np.float32)
    step = _dissipation_stepper(xp, kind, engine, damping, restoring, drive, scale, x, polarization, e, q)
    heat_unit = dt if engine == 'hz' else 1.0      # hz kernels add power [W/m^3]
    work_unit = dt if kind == 'drude' else 1.0     # Drude E J dt; Lorentz E dp is already energy
    with np.errstate(divide='ignore'):
        inverse_drive = np.where(cell_drive != 0.0, 1.0 / cell_drive, 0.0)

    def stored_energy(x_values, p_values):   # (1 + d/2) x^2 / (2 D) + r P^{n+1} P^n / (2 D), P^n = P^{n+1} - x
        return work_unit * inverse_drive * (0.5 * (1.0 + 0.5 * d) * x_values ** 2
                                            + 0.5 * r * p_values * (p_values - x_values))
    n_steps = _DISSIPATION_PERIODS * _STEPS_PER_PERIOD
    heat = np.empty((n_steps,) + _DISSIPATION_SHAPE)
    work = np.empty_like(heat)
    stored = np.empty((n_steps + 1,) + _DISSIPATION_SHAPE)
    x_host = to_host(x).astype(np.float64)
    stored[0] = stored_energy(x_host, to_host(polarization).astype(np.float64))
    for n in range(n_steps):
        field = np.float32(_DISSIPATION_FIELD * math.cos(theta * n))
        e.fill(field)
        q.fill(0)
        step()
        x_new = to_host(x).astype(np.float64)
        heat[n] = to_host(q).astype(np.float64) * heat_unit
        work[n] = work_unit * float(field) * 0.5 * (x_host + x_new)
        stored[n + 1] = stored_energy(x_new, to_host(polarization).astype(np.float64))
        x_host = x_new
    identity_errors, work_deviations = [], []
    for start in range(0, n_steps - _WINDOW_STEPS + 1, _WINDOW_STEPS):
        stop = start + _WINDOW_STEPS
        window_heat = heat[start:stop].sum(axis=0)[on_pole]
        window_work = work[start:stop].sum(axis=0)[on_pole]
        stored_change = (stored[stop] - stored[start])[on_pole]
        identity_errors.append(float(np.max(np.abs(window_heat - (window_work - stored_change)) / window_heat)))
        work_deviations.append(float(np.max(np.abs(window_work / window_heat - 1.0))))
    omega = theta / dt
    loss_susceptibility = -complex(pole.susceptibility(omega)).imag
    expected_power = cell_weight * 0.5 * omega * EPS0 * loss_susceptibility * _DISSIPATION_FIELD ** 2
    measured_power = heat.sum(axis=0)[on_pole] / (n_steps * dt)
    return {'identity': max(identity_errors), 'work_deviation': max(work_deviations),
            'steady': float(np.max(np.abs(measured_power / expected_power - 1.0))),
            'measured_power': float(np.mean(measured_power)), 'expected_power': expected_power,
            'min_step_heat': float(np.min(heat[:, on_pole])), 'off_pole_heat': float(np.max(np.abs(heat[:, off_pole])))}


def _check_pole_dissipation(results_by_name):
    """Window heat = J.E work - stored change, J.E work != heat, cw mean = Im chi loss, heat >= 0, 0 off the pole; per
    backend, engine and pole kind."""
    from ...core.backend import cp, gpu_available
    checks, details = SubChecks(), {}
    for backend, xp in (('cpu', np), ('gpu', cp)) if gpu_available() else (('cpu', np),):
        for engine in ('ez', 'hz'):
            for kind in ('drude', 'lorentz'):
                label = f'{backend} {engine} {kind}'
                run = _dissipation_run(xp, kind, engine)
                details[label] = run
                checks.add_error(f'{label} identity', run['identity'], _IDENTITY_TOLERANCE)
                checks.add_bound(f'{label} work differs', run['work_deviation'], _WORK_DIFFERS_MIN, at_least=True)
                checks.add_error(f'{label} steady', run['steady'], _STEADY_TOLERANCE)
                checks.add_bound(f'{label} heat >= 0', run['min_step_heat'], 0.0, at_least=True)
                checks.add_bound(f'{label} off pole', run['off_pole_heat'], 0.0)
    return checks.result(runs=details)


# ---- hz metal interface: harmonic FDTD absorbed power vs the flux balance ----
def _metal(name, selection):
    """The _METAL_DRUDE material on `selection`."""
    omega_p, gamma, eps_inf = _METAL_DRUDE
    return MaterialSpec(name, properties={}, selection=selection, dispersion=[
        {'model': 'drude', 'omega_p': omega_p, 'gamma': gamma, 'eps_inf': eps_inf}])


def _metal_interface_spec(run):
    """The strip with the half-period Drude block: 'fdtd' (em_fdtd_hz, gaussian pulse, absorbed_power_harmonic) or
    'fdfd' (em_fdfd_hz, phase 0, front / back flux lines); one frequency_domain study at 1 um."""
    size_x, size_y = _METAL_SIZE
    geometry = [vertical_line('source_line', _METAL_SOURCE_X, 0.0, size_y),
                GeometrySpec('block', 'rectangle', dict(_METAL_BLOCK))]
    if run == 'fdtd':
        source = {'waveform': 'gaussian', 'wavelength': _METAL_WAVELENGTH, 'bandwidth': _METAL_BANDWIDTH,
                  'amplitude': 1.0}
        study_settings = {'wavelengths': [_METAL_WAVELENGTH], 'auto_shutoff': _METAL_AUTO_SHUTOFF}
    else:
        source = {'amplitude': 1.0, 'phase': 0.0}
        study_settings = {'wavelengths': [_METAL_WAVELENGTH]}
    features = [FeatureSpec('source', 'line_source', ['source_line'], source)]
    if run == 'fdfd':
        for side, x in _METAL_FLUX_X.items():
            geometry.append(vertical_line(f'{side}_line', x, 0.0, size_y))
            features.append(FeatureSpec(side, 'flux_monitor', [f'{side}_line']))
    return ModelSpec(
        title=f'Self-test: {_METAL_RUNS[run]} metal block, absorbed power at 1 um',
        domain=DomainSpec(size_x=size_x, size_y=size_y), geometry=geometry, materials=[_metal('metal', ['block'])],
        physics=[PhysicsSpec(_PHYSICS, _METAL_RUNS[run], settings=dict(PERIODIC_Y), features=features)],
        mesh=MeshSpec(mode='uniform', dx=_METAL_CELL),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings=study_settings))


def _line_power(results, component):
    """Window integral [W/m] of the power density field `component` on the uniform _METAL_CELL mesh."""
    values = np.asarray(results.field(component).values, dtype=np.float64)
    return float(np.sum(values)) * _METAL_CELL ** 2


def _check_metal_absorption(results_by_name):
    """FDFD absorbed_power integral and harmonic FDTD absorbed_power_harmonic integral vs the FDFD flux balance
    front - back."""
    fdfd = results_by_name['fdfd']
    flux = {side: float(np.real(np.asarray(fdfd.result(_PHYSICS, side)['power']).ravel()[0]))
            for side in _METAL_FLUX_X}
    balance = flux['front'] - flux['back']
    fdfd_absorbed = _line_power(fdfd, 'absorbed_power')   # the output name of the FDFD state q_abs
    fdtd_absorbed = _line_power(results_by_name['fdtd'], 'absorbed_power_harmonic')
    checks = SubChecks()
    checks.add_relative('fdfd absorbed_power vs flux balance', fdfd_absorbed, balance, _FDFD_BALANCE_TOLERANCE)
    checks.add_relative('harmonic fdtd vs flux balance', fdtd_absorbed, balance, _HARMONIC_BALANCE_TOLERANCE)
    return checks.result(flux_front=flux['front'], flux_back=flux['back'], unit='W/m',
                         absorbed_fraction=balance / flux['front'] if flux['front'] else math.nan)


# ---- hz metal | Kerr: face power split ----
def _split_spec():
    """The strip with the Kerr / TPA slab and the Drude block behind it, absorption tracked, derived heat integrals."""
    size_x, size_y = _SPLIT_SIZE
    return ModelSpec(
        title='Self-test: em_fdtd_hz metal | Kerr loss split',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[vertical_line('source_line', _SPLIT_SOURCE_X, 0.0, size_y),
                  GeometrySpec('kerr', 'rectangle', dict(_SPLIT_KERR)),
                  GeometrySpec('metal', 'rectangle', dict(_SPLIT_METAL))],
        materials=[_metal('metal', ['metal'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdtd_hz', settings={**PERIODIC_Y, 'track_absorption': True}, features=[
            FeatureSpec('source', 'line_source', ['source_line'],
                        {'waveform': 'gaussian', 'wavelength': _METAL_WAVELENGTH, 'bandwidth': _METAL_BANDWIDTH,
                         'amplitude': 1.0}),
            FeatureSpec('medium', 'nonlinear_medium', ['kerr'], dict(_SPLIT_MEDIUM))])],
        mesh=MeshSpec(mode='uniform', dx=_METAL_CELL),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _SPLIT_DURATION}),
        derived_values=[DerivedValueSpec(value, f'{_PHYSICS}_absorbed_power', [selection], 'integral')
                        for selection, value in _SPLIT_VALUES.items()])


def _check_loss_split(results_by_name):
    """Kerr-slab heat / metal heat <= _SPLIT_TOLERANCE, metal heat > 0."""
    derived = results_by_name['split'].summary()['derived']
    metal, kerr = (float(derived[_SPLIT_VALUES[selection]]) for selection in ('metal', 'kerr'))
    checks = SubChecks()
    checks.add('metal absorbs', math.isfinite(metal) and metal > 0.0, metal)
    checks.add_bound('kerr over metal', abs(kerr) / metal if metal > 0.0 else math.inf, _SPLIT_TOLERANCE)
    return checks.result(metal_line_power=metal, kerr_line_power=kerr, unit='W/m (mean over the run)')


LOSS_ACCOUNTING_SELFTEST_CASES = (
    SelfTestCase(
        name='em_pole_dissipation',
        label='EM pole dissipation form',
        description='Check of the 2D fused pole loss kernels (no model run; cpu twins, and the CUDA kernels when a GPU '
                    'is usable): E_z drude_j_update_store_loss / lorentz_p_update_loss and H_z drude_j_update_power / '
                    'lorentz_p_update_power (face weight 0.5) on 4 x 4 float32 cells, one off the pole (drive / weight '
                    '0), dt 1e-17 s, driven by a prescribed E^n = 1e7 cos(omega n dt) V/m with 200 steps per period '
                    '(omega 3.14e15 rad/s) for 3 periods from the discrete cw steady state. Drude omega_p 1.37e16 '
                    'rad/s, gamma 1e14 1/s; Lorentz delta_eps 1, omega_0 4e15 rad/s, gamma 1e14 1/s. Per window of 67 '
                    'steps (~1/3 period) the heat must equal the time-centred work E^n (x^{n+1/2} + x^{n-1/2}) / 2 '
                    'minus the change of the stored kinetic / restoring energy (1 + d/2) x^2 / (2 D) + r P^{n+1} P^n / '
                    '(2 D) of the discrete identity (relative 1e-3, float32 x at gamma dt 1e-3), while the work alone '
                    'must miss the window heat by more than 50 % (stored >> dissipated at gamma / omega 0.03: a J.E '
                    'count fails); the cycle-mean heat over the 3 periods must equal 1/2 omega eps0 (-Im chi) E0^2 '
                    '(x 0.5 on the H_z faces) of the continuum pole within 5e-3 (leap-frog O((omega dt)^2) ~ 2e-4); '
                    'every step heat >= 0 on the pole and exactly 0 off it. error = the number of failed checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_pole_dissipation,
        max_wall_time=60.0, backends=('cpu', 'gpu')),
    SelfTestCase(
        name='em_hz_harmonic_metal_absorption',
        label='EM H_z harmonic absorbed power at a metal interface',
        description='A vertical line source (1 V/m) spans the period of a y-periodic strip (3 x 0.4 um, CPML along x, '
                    '10 nm mesh) and sends an E_y / H_z plane wave onto a Drude block (omega_p 8e15 rad/s, gamma 1e15 '
                    '1/s, eps_inf 1: eps ~ -13 - 7.5j at 1 um, skin depth ~42 nm) filling the lower half of the period '
                    'over x = 1.5..1.9 um, so its top face and the wrapped bottom face carry the normal E_y, which '
                    'jumps there. One frequency_domain study at 1 um, two runs: em_fdtd_hz (gaussian pulse, bandwidth '
                    '0.5, auto_shutoff 1e-6; harmonic FDTD) and em_fdfd_hz (phase-0 line source, flux lines at x = '
                    '1.2 and 2.2 um). The window integral of the FDFD absorbed_power must equal the FDFD flux balance front - '
                    'back within 0.02, and that of the harmonic FDTD absorbed_power_harmonic (-Im eps_cell x the mean '
                    'of |E_f|^2 over the raw face phasors) within 0.03; a centre-collocated |E|^2 misplaces the '
                    'normal-E jump. error = the number of failed checks, tolerance 0. Budget: FDTD vs FDFD numerical '
                    'dispersion at 100 cells per wavelength, CPML differences, the truncated ring-down, complex64 DFT '
                    'sums.',
        specs=lambda: {run: _metal_interface_spec(run) for run in _METAL_RUNS},
        check=_check_metal_absorption),
    SelfTestCase(
        name='em_hz_metal_kerr_loss_split',
        label='EM H_z metal | Kerr face loss split',
        description='em_fdtd_hz, y-periodic strip (3 x 0.1 um, 10 nm cells, CPML along x, 40 fs, track_absorption): a '
                    '1 V/m gaussian pulse (1 um, bandwidth 0.5) crosses a nonlinear_medium slab (n2 3e-18 m^2/W, '
                    'tpa_beta 7.5e-11 m/W, vacuum background, x = 1.3..1.5 um) into a Drude block right behind it '
                    '(omega_p 8e15 rad/s, gamma 1e15 1/s, eps_inf 1, x = 1.5..1.7 um). The shared E_y face at x = 1.5 '
                    'um carries pole power of the metal and TPA power of the slab; each must go to its own cells (the '
                    'pole and the nonlinear face totals split by their own membership masks). At 1 V/m the TPA loss '
                    'is ~1e-20 of the metal loss, so the derived absorbed_power integral over the slab divided by the '
                    'one over the block must stay below 1e-6 (a shared mask hands the slab a share of the interface '
                    'pole power, ~1e-2), and the block must absorb. error = the number of failed checks, tolerance 0.',
        specs=lambda: {'split': _split_spec()},
        check=_check_loss_split),
)
