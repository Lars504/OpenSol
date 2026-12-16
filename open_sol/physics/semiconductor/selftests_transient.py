"""Transient self-tests of drift_diffusion on host systems (transient.TransientIntegrator, no model run): dielectric
relaxation of a uniform majority excess (2D tensor and 3D voxels), SRH decay of a neutral excess (2D tensor and
triangles), a small sine on a MOS gate against the small-signal admittance, the hole balance of a pn diode turned off
(reverse recovery) and the convergence order of BDF1 / BDF2 / TR-BDF2 by step halving. Registered by
definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, EPS0
from ...model.schema import SelfTestCase
from .selftests_small_signal import _MU_N, _MU_P, _N_I, _VT, _label, _system
from .selftests_statistics import _scaled, _triangle_mesh


def _contacts(system, cells, names=('left', 'right'), voltages=(0.0, 0.0)):
    """Ohmic contacts on the first and last cell of a 1D tensor row."""
    for name, cell, voltage in zip(names, (0, cells - 1), voltages):
        mask = np.zeros(cells, dtype=bool)
        mask[cell] = True
        system.add_contact(name, mask, voltage)


def _integrator(system, inputs, scheme='bdf2', fixed_step=None, max_step=math.inf, tolerance=1e-4, initial_step=0.0,
                breakpoints=()):
    """A started TransientIntegrator of the system's converged (or perturbed) state at t = 0."""
    from .transient import TransientIntegrator
    integrator = TransientIntegrator(system, inputs, scheme, tolerance, 0.0, initial_step, max_step, breakpoints,
                                     fixed_step)
    integrator.start(0.0)
    return integrator


def _fixed_inputs(system, voltages):
    """inputs(t) of constant voltages and no generation."""
    held = np.asarray(voltages, dtype=np.float64)
    generation = np.zeros(system.n_cells)
    return lambda t: (held, generation)


def _perturb(system, electrons, holes):
    """Add uniform excess densities [1/m^3] to every free semiconductor site of the converged state (the start of a
    transient: the potential is a Newton guess only)."""
    state = system._require_state().copy()
    free = system.semiconductor & ~system.pinned[:, 1]
    state[free, 1] += electrons / system.scale
    state[free, 2] += holes / system.scale
    system._state = state


def _value(system, site, component):
    """Physical n (1) or p (2) of a site [1/m^3]."""
    return float(system._state[site, component] * system.scale)


def _kirchhoff(integrator, perturbed=False):
    """Kirchhoff residual of the steps (TransientRecord.kirchhoff). A perturbed start state is not a solved one (its free Poisson rows are
    not satisfied), so the start record and the steps whose time derivative reaches back to it (BDF1 then BDF2: the
    first two) are left out."""
    return integrator.record.kirchhoff(3 if perturbed else 0)


# ---- dielectric relaxation ----
def _check_relaxation(results_by_name, three_d=False):
    """n bar (N_D 1e22, 101 cells of 20 nm, contacts on the end cells) with a uniform electron excess of 1e-3 n0 on
    every free cell: the middle cell's excess decays as exp(-t / tau_d), tau_d = eps / (q (mu_n n0 + mu_p p0)) (a
    uniform charge between grounded ends: E linear, div (sigma E) = sigma rho / eps; the edges, sqrt(D t) ~ 70 nm, never
    reach it); BDF2 at fixed tau_d / 100."""
    cells, dx, donors, excess = 101, 20e-9, 1e22, 1e-3
    system, materials = _system(np.full(cells, dx), np.ones(cells, dtype=bool), tolerance=1e-10, three_d=three_d)
    system.add_doping(np.full(cells, donors), np.zeros(cells))
    _contacts(system, cells)
    system.set_inputs(materials, np.zeros(cells), _VT)
    system.solve()
    middle = cells // 2
    n0, p0 = _value(system, middle, 1), _value(system, middle, 2)
    tau = EPS0 * 11.7 / (ELEMENTARY_CHARGE * (_MU_N * n0 + _MU_P * p0))
    _perturb(system, excess * n0, 0.0)
    integrator = _integrator(system, _fixed_inputs(system, (0.0, 0.0)), fixed_step=tau / 100.0, max_step=tau)
    errors = {}
    for multiple in (1, 3):
        integrator.advance(multiple * tau)
        ratio = (_value(system, middle, 1) - n0) / (excess * n0)
        errors[f'decay_{multiple}_tau'] = abs(ratio - math.exp(-multiple))
    errors['kirchhoff'] = _kirchhoff(integrator, perturbed=True)
    # the excess changes sigma by up to 1e-3 (a rate error ~1e-3 t / tau_d x exp(-t / tau_d) <= 4e-4)
    return _scaled(errors, {'decay_1_tau': 2e-3, 'decay_3_tau': 2e-3, 'kirchhoff': 1e-6})


# ---- SRH decay of a neutral excess ----
_SRH_LIFETIME = 1e-9
_SRH_DONORS = 1e23
_SRH_EXCESS = 1e17


def _srh_tensor(cells, dx):
    """n bar (N_D 1e23, lifetimes 1e-9 s) of `cells` cells, contacts on the end cells, solved at equilibrium;
    (system, middle site)."""
    system, materials = _system(np.full(cells, dx), np.ones(cells, dtype=bool), tolerance=1e-10)
    materials['lifetime_n'] = materials['lifetime_p'] = np.full(cells, _SRH_LIFETIME)
    system.add_doping(np.full(cells, _SRH_DONORS), np.zeros(cells))
    _contacts(system, cells)
    system.set_inputs(materials, np.zeros(cells), _VT)
    system.solve()
    return system, cells // 2


def _srh_triangles(columns, spacing):
    """The bar of _srh_tensor on a strip of columns x 1 squares split into triangles (FEMDriftDiffusionSystem),
    contacts on the end columns; (system, the site of the bottom node of the middle column)."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion_fem import FEMDriftDiffusionSystem
    mesh = _triangle_mesh(columns, 1, spacing)
    elements = mesh.n_elements
    system = FEMDriftDiffusionSystem(mesh, _label, tolerance=1e-10, max_newton_iterations=100,
                                     linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    system.add_doping(np.full(elements, _SRH_DONORS), np.zeros(elements))
    x = mesh.centroids()[:, 0]
    system.add_contact('left', x < spacing, 0.0)
    system.add_contact('right', x > (columns - 1) * spacing, 0.0)
    materials = {'eps_dc_xx': np.full(elements, 11.7), 'eps_dc_yy': np.full(elements, 11.7),
                 'eps_dc_zz': np.full(elements, 11.7), 'n_intrinsic': np.full(elements, _N_I),
                 'mobility_n': np.full(elements, _MU_N), 'mobility_p': np.full(elements, _MU_P),
                 'lifetime_n': np.full(elements, _SRH_LIFETIME), 'lifetime_p': np.full(elements, _SRH_LIFETIME),
                 'radiative_recombination': np.zeros(elements)}
    system.set_inputs(materials, np.zeros(elements), _VT)
    system.solve()
    node = (columns // 2) * 2   # _triangle_mesh node i * (rows + 1) + j of column columns // 2, j = 0
    return system, int(np.flatnonzero(system.nodes == node)[0])


def _srh_rate(system, site):
    """Linear decay rate [1/s] of a neutral excess at a site: dR / d delta = (n0 + p0) / (tau (n0 + p0 + 2 n_i)) (R =
    (n p - n_i^2) / (tau_p (n + n_i) + tau_n (p + n_i)) at equilibrium)."""
    n0, p0 = _value(system, site, 1), _value(system, site, 2)
    return (n0 + p0) / (_SRH_LIFETIME * (n0 + p0 + 2.0 * _N_I))


def _check_srh(results_by_name, triangles=False):
    """Neutral excess delta n = delta p = 1e17 (1e-6 of N_D) on every free site of a 40 um n bar (200 cells / columns
    of 200 nm, lifetimes 1e-9 s): the middle site's hole excess decays as exp(-rate t), rate = 1 / tau (1 + 2 n_i /
    n0); the contacts 20 um away (ambipolar sqrt(4 D t) ~ 3 um at 2 tau) never reach it; BDF2 at fixed tau / 100 (error
    ~3e-5)."""
    system, middle = _srh_triangles(200, 200e-9) if triangles else _srh_tensor(200, 200e-9)
    rate = _srh_rate(system, middle)
    p0 = _value(system, middle, 2)
    _perturb(system, _SRH_EXCESS, _SRH_EXCESS)
    integrator = _integrator(system, _fixed_inputs(system, (0.0, 0.0)), fixed_step=_SRH_LIFETIME / 100.0,
                             max_step=_SRH_LIFETIME)
    errors = {}
    for multiple in (1, 2):
        integrator.advance(multiple * _SRH_LIFETIME)
        ratio = (_value(system, middle, 2) - p0) / _SRH_EXCESS
        errors[f'decay_{multiple}_tau'] = abs(ratio - math.exp(-rate * multiple * _SRH_LIFETIME))
    return _scaled(errors, {name: 5e-4 for name in errors})


# ---- small sine against the small-signal admittance ----
def _check_sine(results_by_name):
    """MOS stack of selftests_small_signal._check_mos (gate, 3 oxide cells, 60 cells p-type silicon N_A 1e24, 2 nm,
    body contact) at 0.2 V (depletion) plus 1e-4 sin(omega t) V on the gate, f = 1 GHz: the fundamental of the
    transient gate current over the second period (trapezoid of I e^(-j omega t) on the fixed BDF2 steps of T / 400)
    over the drive phasor against SmallSignalAnalysis Y at 1 GHz (2e-3: BDF2 phase error (omega dt)^2 ~ 2.5e-4,
    amplitude nonlinearity (1e-4 / V_T)^2), and Kirchhoff of every step (1e-6)."""
    from .small_signal import SmallSignalAnalysis
    oxide, silicon, dx, acceptors, bias, amplitude, frequency = 4, 60, 2e-9, 1e24, 0.2, 1e-4, 1e9
    cells = oxide + silicon
    semiconductor = np.arange(cells) >= oxide
    system, materials = _system(np.full(cells, dx), semiconductor, tolerance=1e-11)
    system.add_doping(np.zeros(cells), np.where(semiconductor, acceptors, 0.0))
    gate = np.zeros(cells, dtype=bool)
    gate[0] = True
    contact = np.zeros(cells, dtype=bool)
    contact[-1] = True
    system.add_contact('body', contact, 0.0)
    system.add_gate('gate', gate, bias, 0.0)
    system.set_inputs(materials, np.zeros(cells), _VT)
    system.solve()
    analysis = SmallSignalAnalysis(system, [0.0], [1.0])
    try:
        expected = complex(analysis.solve(frequency).gate_currents[0])
    finally:
        analysis.release()
    omega, period = 2.0 * math.pi * frequency, 1.0 / frequency
    generation = np.zeros(cells)
    integrator = _integrator(system, lambda t: (np.array([0.0, bias + amplitude * math.sin(omega * t)]), generation),
                             fixed_step=period / 400.0, max_step=period)
    integrator.advance(2.0 * period)
    record = integrator.record
    times = np.array(record.times)
    currents = np.array([row[0] for row in record.gates])
    last = times >= period * (1.0 - 1e-9)
    weighted = currents[last] * np.exp(-1j * omega * times[last])
    phasor = 2.0 / period * np.sum(0.5 * (weighted[1:] + weighted[:-1]) * np.diff(times[last]))
    admittance = phasor / (-1j * amplitude)   # amplitude sin(omega t) = Re(-j amplitude e^(j omega t))
    errors = {'admittance': abs(admittance - expected) / abs(expected), 'kirchhoff': _kirchhoff(integrator)}
    outcome = _scaled(errors, {'admittance': 2e-3, 'kirchhoff': 1e-6})
    outcome['details'].update(transient=str(admittance), small_signal=str(expected))
    return outcome


# ---- pn diode turn-off: hole balance ----
def _check_recovery(results_by_name):
    """p+ n diode (N_A 1e24 | N_D 1e23, 2 x 50 cells of 20 nm, lifetimes 1e-8 s) at 0.6 V forward, the anode stepped
    to -1 V over 20 ps at 0.1 ns (adaptive BDF2, tolerance 1e-4) to 3 ns: the stored holes leave (reverse recovery),
    and integral of the terminal hole currents / q - integral of the recombination = change of the stored holes
    (trapezoid over the accepted steps; 5e-3 of the charge moved), the recovered charge is positive (the anode
    current reverses), and Kirchhoff per step (1e-6)."""
    from .transient import Waveform
    half, dx = 50, 20e-9
    cells = 2 * half
    system, materials = _system(np.full(cells, dx), np.ones(cells, dtype=bool), tolerance=1e-10)
    materials['lifetime_n'] = materials['lifetime_p'] = np.full(cells, 1e-8)
    left = np.arange(cells) < half
    system.add_doping(np.where(left, 0.0, 1e23), np.where(left, 1e24, 0.0))
    _contacts(system, cells, ('anode', 'cathode'), (0.6, 0.0))
    system.set_inputs(materials, np.zeros(cells), _VT)
    system.solve()
    drive = Waveform('step', 0.6, -1.0, 1e-10, 2e-11)
    generation = np.zeros(cells)
    volume = system.cell_area * system.charge_fraction
    free = system.semiconductor & ~system.pinned[:, 2]
    samples = []   # (t, sum of area x R (scaled, every semiconductor site), stored free holes (scaled))

    def sample(t):
        state = system._require_state()
        terms = system._carrier_terms(state[:, 1], state[:, 2])
        recombination, _, _ = system._recombination(state[:, 1], state[:, 2], terms=terms)
        samples.append((t, float(np.sum(np.where(system.semiconductor, system.cell_area * recombination, 0.0))),
                        float(np.sum(volume[free] * state[free, 2]))))

    integrator = _integrator(system, lambda t: (np.array([drive(t), 0.0]), generation), max_step=1e-10,
                             initial_step=1e-13, breakpoints=drive.breakpoints())
    sample(0.0)
    integrator.on_step = sample
    integrator.advance(3e-9)
    record = integrator.record
    times = np.array(record.times)
    if not np.allclose(times, [entry[0] for entry in samples], rtol=0.0, atol=1e-21):
        raise RuntimeError('transient record and samples are not on the same steps')
    charge = ELEMENTARY_CHARGE * system.scale
    holes = np.array([row[:, 1].sum() for row in record.contacts]) / charge   # scaled hole inflow, both contacts
    recombination = np.array([entry[1] for entry in samples])
    stored = np.array([entry[2] for entry in samples])

    def integral(values):
        return float(np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(times)))

    balance = integral(holes) - integral(recombination) - (stored[-1] - stored[0])
    moved = max(abs(stored[-1] - stored[0]), integral(np.abs(holes)))
    anode = np.array([row[0, :].sum() for row in record.contacts])   # total anode current into the device
    recovered = -integral(np.minimum(anode, 0.0))
    errors = {'hole_balance': abs(balance) / moved, 'kirchhoff': _kirchhoff(integrator),
              'recovery_sign': 0.0 if recovered > 0.0 else 1.0}
    outcome = _scaled(errors, {'hole_balance': 5e-3, 'kirchhoff': 1e-6, 'recovery_sign': 0.5})
    outcome['details'].update(recovered_charge=recovered, steps=integrator.accepted_steps,
                              rejected=integrator.rejected_steps)
    return outcome


# ---- convergence order by step halving ----
def _order_ratio(scheme):
    """(x_dt - x_dt/2) / (x_dt/2 - x_dt/4) of the middle hole excess after one lifetime (the SRH bar of 40 cells of
    200 nm, fixed steps tau / 8, / 16, / 32): 2^order."""
    values = []
    for divisions in (8, 16, 32):
        system, middle = _srh_tensor(40, 200e-9)
        _perturb(system, _SRH_EXCESS, _SRH_EXCESS)
        integrator = _integrator(system, _fixed_inputs(system, (0.0, 0.0)), scheme=scheme,
                                 fixed_step=_SRH_LIFETIME / divisions, max_step=_SRH_LIFETIME)
        integrator.advance(_SRH_LIFETIME)
        values.append(_value(system, middle, 2))
    return (values[0] - values[1]) / (values[1] - values[2])


def _check_order(results_by_name):
    """Self-convergence ratios of BDF1 (2), BDF2 and TR-BDF2 (4; both start with one BDF1 step, an O(dt^2) global
    contribution) on the SRH decay: |ratio / 2^order - 1| (0.15)."""
    from .transient import SCHEME_ORDER
    errors, ratios = {}, {}
    for scheme in ('bdf1', 'bdf2', 'tr_bdf2'):
        ratios[scheme] = _order_ratio(scheme)
        errors[scheme] = abs(ratios[scheme] / 2.0 ** SCHEME_ORDER[scheme] - 1.0)
    outcome = _scaled(errors, {name: 0.15 for name in errors})
    outcome['details']['ratios'] = ratios
    return outcome


TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_transient_dielectric_relaxation',
        label='Drift-diffusion transient: dielectric relaxation',
        description=('transient.TransientIntegrator (BDF2, fixed tau_d / 100) on an n-type silicon bar (N_D 1e22 1/m^3, '
                     '101 cells of 20 nm, one row 1 um high, ohmic contacts on the end cells) whose free cells start '
                     'with a uniform electron excess of 1e-3 n0: the middle excess against exp(-t / tau_d), tau_d = eps / '
                     '(q (mu_n n0 + mu_p p0)) = 0.48 ps, at tau_d and 3 tau_d (2e-3 of the start excess: sigma '
                     'changes by the excess itself), and the Kirchhoff sum of both contact currents (conduction + '
                     'displacement, which cancel per contact here) over the largest current part per step from the '
                     'third on (1e-6; the BDF derivatives of the first two reach the unsolved start state); the largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_relaxation),
    SelfTestCase(
        name='semiconductor_transient_dielectric_relaxation_3d',
        label='Drift-diffusion transient: dielectric relaxation (3D voxels)',
        description=('semiconductor_transient_dielectric_relaxation on a DriftDiffusionSystem3D voxel row (1 um x 1 '
                     'um cross-section): same references and tolerances.'),
        specs=lambda: {}, check=lambda results: _check_relaxation(results, three_d=True)),
    SelfTestCase(
        name='semiconductor_transient_srh_decay',
        label='Drift-diffusion transient: SRH decay of an excess',
        description=('transient.TransientIntegrator (BDF2, fixed tau / 100) on a 40 um n-type silicon bar (N_D 1e23, '
                     '200 cells of 200 nm, lifetimes 1e-9 s, contacts on the end cells) whose free cells start with a '
                     'neutral excess delta n = delta p = 1e17 1/m^3: the middle hole excess against exp(-t / tau_eff), '
                     '1 / tau_eff = (n0 + p0) / (tau (n0 + p0 + 2 n_i)) (low injection SRH), at tau and 2 tau (5e-4 '
                     'of the start excess); mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_srh),
    SelfTestCase(
        name='semiconductor_transient_srh_decay_triangles',
        label='Drift-diffusion transient: SRH decay of an excess (triangles)',
        description=('semiconductor_transient_srh_decay on a FEMDriftDiffusionSystem strip of 200 x 1 squares of 200 '
                     'nm split into triangles (contacts on the end columns), the middle column\'s bottom node: same '
                     'reference and tolerance.'),
        specs=lambda: {}, check=lambda results: _check_srh(results, triangles=True)),
    SelfTestCase(
        name='semiconductor_transient_sine_admittance',
        label='Drift-diffusion transient: small sine against the small-signal admittance',
        description=('1D MOS stack (gate, 3 oxide cells eps_r 3.9, 60 cells of p-type silicon N_A 1e24, 2 nm, body '
                     'contact) at 0.2 V plus 1e-4 sin(omega t) V on the gate, 1 GHz, BDF2 at fixed T / 400 for two '
                     'periods: the fundamental of the transient gate current (displacement) over the second period / '
                     'the drive phasor against small_signal.SmallSignalAnalysis Y at 1 GHz (2e-3), and the Kirchhoff '
                     'sum of the gate and body currents per step (1e-6); mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_sine),
    SelfTestCase(
        name='semiconductor_transient_reverse_recovery',
        label='Drift-diffusion transient: pn diode turn-off hole balance',
        description=('p+ n silicon diode (N_A 1e24 | N_D 1e23, 2 x 50 cells of 20 nm, lifetimes 1e-8 s) at 0.6 V '
                     'forward, the anode stepped to -1 V over 20 ps at 0.1 ns, adaptive BDF2 (time_tolerance 1e-4, '
                     'steps <= 0.1 ns) to 3 ns: integral of the hole currents of both contacts / q - integral of the '
                     'total recombination against the change of the stored holes (5e-3 of the charge moved: '
                     'trapezoid integration of BDF steps), a positive recovered charge (the anode current reverses) '
                     'and Kirchhoff per step (1e-6); mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_recovery),
    SelfTestCase(
        name='semiconductor_transient_order',
        label='Drift-diffusion transient: BDF1 / BDF2 / TR-BDF2 convergence order',
        description=('Self-convergence by step halving of the middle hole excess after one lifetime of the SRH decay '
                     '(40 cells of 200 nm, fixed steps tau / 8, / 16, / 32): (x_dt - x_dt/2) / (x_dt/2 - x_dt/4) '
                     'against 2 (BDF1) and 4 (BDF2, TR-BDF2): |ratio / 2^order - 1| (0.15); mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_order),
)
