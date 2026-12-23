"""Density-gradient self-tests of drift_diffusion (density_gradient.py): the density profile at a wall against the
integral of its equation, the coupled Jacobian against central differences, equilibrium, capacitance, small-signal,
transient and circuit solves of a 1D MOS stack, and a small model run with the refusals. Registered by
definition._selftest_cases. All tolerances are reasoned, not calibrated."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, K_B
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import FeatureSpec, MaterialSpec, MeshSpec
from .selftests import _PHYSICS, _rectangle, _strip_model, _window

_VT = K_B * 300.0 / ELEMENTARY_CHARGE
_HEIGHT = 1e-6
_MASS_N, _MASS_P = 0.26, 0.3     # made-up confinement masses of the silicon-like material
_ACCEPTORS, _N_I = 1e24, 1e19    # MOS stack: a large n_i and a short lifetime keep the rows well scaled
_LIFETIME = 1e-12
_OXIDE_CELLS, _OXIDE_DX = 5, 0.5e-9   # the gate cell and 2 nm of oxide
_FINE_CELLS, _FINE_DX, _GROWTH, _DEPTH = 40, 0.1e-9, 1.15, 60e-9
_STRONG = 1.4                    # gate voltage in strong inversion [V]
_COUNTED = ' error = number of failed sub-checks, tolerance 0. Tolerances reasoned, not calibrated.'


def _label():
    return 'drift_diffusion density-gradient selftest'


def _stack(widths, insulators, quantum, *, acceptors=0.0, n_i=_N_I, models=None, tolerance=1e-10, three_d=False,
           gate=None, mass_n=_MASS_N, coarse=None):
    """(system, materials) of a 1D row: `insulators` cells of eps_r 3.9, then silicon-like ones, an ohmic contact on the
    last cell; gate (voltage, work function difference): on cell 0. quantum: QuantumModel or None. No inputs set."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion import DriftDiffusionSystem
    from .drift_diffusion_3d import DriftDiffusionSystem3D
    widths = np.asarray(widths, dtype=np.float64)
    options = dict(label=_label, tolerance=tolerance, max_newton_iterations=60, max_bias_step=0.1,
                   linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    row = np.full(1, _HEIGHT)
    system = (DriftDiffusionSystem3D(widths, row, row, **options) if three_d
              else DriftDiffusionSystem(widths, row, **options))
    system.quantum_model = quantum
    if models is not None:
        system.set_carrier_models(models)
    cells = widths.size
    semiconductor = np.arange(cells) >= insulators
    system.add_doping(np.zeros(cells), np.where(semiconductor, acceptors, 0.0))
    system.add_contact('body', np.arange(cells) == cells - 1, 0.0)
    if gate is not None:
        system.add_gate('gate', np.arange(cells) == 0, *gate)
    eps = np.where(semiconductor, 11.7, 3.9)
    materials = {'eps_dc_xx': eps, 'eps_dc_yy': eps, 'eps_dc_zz': eps, 'n_intrinsic': np.where(semiconductor, n_i, 0.0),
                 'mobility_n': np.full(cells, 0.03), 'mobility_p': np.full(cells, 0.015),
                 'lifetime_n': np.full(cells, _LIFETIME), 'lifetime_p': np.full(cells, _LIFETIME),
                 'radiative_recombination': np.zeros(cells), 'dos_conduction': np.full(cells, 2.86e25),
                 'dos_valence': np.full(cells, 3.10e25), 'quantum_mass_n': np.full(cells, mass_n),
                 'quantum_mass_p': np.full(cells, _MASS_P)}
    return system, materials


def _solve(stack):
    system, materials = stack
    system.set_inputs(materials, np.zeros(system.n_cells), _VT)
    system.solve()
    return system


def _mos(quantum, voltage, offset=0.0, models=None):
    """A solved p-type MOS stack: gate cell, 2 nm oxide, 0.1 nm silicon cells for 4 nm, then growing ones to 60 nm."""
    silicon = [_FINE_DX] * _FINE_CELLS
    while sum(silicon) < _DEPTH:
        silicon.append(silicon[-1] * _GROWTH)
    return _solve(_stack([_OXIDE_DX] * _OXIDE_CELLS + silicon, _OXIDE_CELLS, quantum, acceptors=_ACCEPTORS,
                         gate=(voltage, offset), models=models))


# ---- profile at a wall ----
def _wall_profile(roots, start, length):
    """x(s) [m] of L^2 s'' = 2 s ln s with s = `start` on the wall and s -> 1 in the bulk: one integration gives L^2
    s'^2 = 2 s^2 ln s - s^2 + 1 (0 at s = 1), so x = L integral of ds / sqrt(...) by Gauss-Legendre between the sorted
    s."""
    nodes, weights = np.polynomial.legendre.leggauss(24)
    order = np.argsort(roots)
    edges = np.concatenate([[start], roots[order]])
    half, middle = 0.5 * np.diff(edges), 0.5 * (edges[1:] + edges[:-1])
    s = middle[:, None] + half[:, None] * nodes
    slope = np.sqrt(2.0 * s * s * np.log(s) - s * s + 1.0)
    positions = np.empty(roots.size)
    positions[order] = length * np.cumsum(half * np.sum(weights / slope, axis=1))
    return positions


def _undoped_film(quantum, dx, three_d=False):
    """sqrt(n / n_i) and the cell centres of 12 nm of an undoped film behind one insulator cell (equal masses, n = p: no
    charge, so psi = 0 exactly and only the density-gradient equation is left)."""
    cells = round(12e-9 / dx)
    system = _solve(_stack(np.full(cells + 1, dx), 1, quantum, n_i=1e20, mass_n=_MASS_P, three_d=three_d))
    density = system.outputs()['N'].ravel()[1:]
    return np.sqrt(density / 1e20), (np.arange(cells) + 0.5) * dx, system


def _check_wall(results_by_name):
    """Profiles at a hard wall and at a penetrable one against the integrated equation, second order, the linearised
    tail, and the same film in 3D."""
    from scipy.optimize import brentq

    from .density_gradient import PENETRATION, QuantumModel, penetration_depth, quantum_length_squared
    checks = SubChecks()
    length = math.sqrt(quantum_length_squared(_MASS_P, 1.0, _VT))
    errors = {}
    for dx in (1e-10, 0.5e-10):
        root, x, system = _undoped_film(QuantumModel(), dx)
        inner = root < 0.99
        errors[dx] = float(np.max(np.abs(_wall_profile(root[inner], 0.0, length) - x[inner]))) / length
        if dx == 1e-10:
            coarse = root
    checks.add_error('hard_wall_profile', errors[0.5e-10], 2e-3)
    checks.add_bound('second_order', errors[1e-10] / errors[0.5e-10], 2.5, at_least=True)
    checks.add_error('flat_potential', float(np.max(np.abs(system.outputs()['V']))) / _VT, 1e-9)
    # linearised about the bulk, 1 - s ~ exp(-sqrt(2) x / L); from 3.5 to 5.5 L (the contact is 9.4 L away)
    tail = (x > 3.5 * length) & (x < 5.5 * length)
    rate = -np.polyfit(x[tail] / length, np.log(1.0 - root[tail]), 1)[0]
    checks.add_relative('linear_tail', rate, math.sqrt(2.0), 1e-2)
    potential = system.outputs()['Lambda_n'].ravel()[1:] / _VT
    checks.add_error('lambda_balances_density', float(np.max(np.abs(potential[:-1] + 2.0 * np.log(root[:-1])))), 1e-6)
    film, _, _ = _undoped_film(QuantumModel(), 1e-10, three_d=True)
    checks.add_error('three_d', float(np.max(np.abs(film / coarse - 1.0))), 1e-9)
    # penetration: L^2 s' = (L_ox^2 / x_p) s on the wall, together with the first integral there
    barrier, barrier_mass = 3.15, 0.5
    slope = (quantum_length_squared(barrier_mass, 1.0, _VT) / penetration_depth(barrier_mass, barrier)) / length
    start = brentq(lambda s: 2.0 * s * s * math.log(s) - s * s + 1.0 - (slope * s) ** 2, 1e-6, 1.0 - 1e-9)
    model = QuantumModel(interface=PENETRATION, barrier_n=barrier, barrier_p=barrier, barrier_mass_n=barrier_mass,
                         barrier_mass_p=barrier_mass)
    root, x, _ = _undoped_film(model, 0.5e-10)
    inner = root < 0.99
    checks.add_error('penetration_profile',
                     float(np.max(np.abs(_wall_profile(root[inner], start, length) - x[inner]))) / length, 2e-3)
    return checks.result(length=length, wall_root=start)


# ---- Jacobian ----
def _check_jacobian(results_by_name):
    """Coupled Jacobian with the quantum potentials against central differences on 9 cells (one insulator, a
    contact). n_i 1e25 in the Boltzmann cases: the source's derivative by lambda is then visible in the rows."""
    from .carrier_models import BAND_EDGES, FERMI_DIRAC, CarrierModels
    from .density_gradient import ELECTRONS, HOLES, QuantumModel
    from .selftests_statistics import _dense, _difference_error
    checks = SubChecks()
    cells, position = 9, np.linspace(0.0, 1.0, 9)
    for name, models, quantum, time_coefficient in (
            ('boltzmann', CarrierModels(), QuantumModel(), None),
            ('boltzmann_electrons', CarrierModels(), QuantumModel(ELECTRONS), None),
            ('boltzmann_holes_transient', CarrierModels(), QuantumModel(HOLES, gamma_p=2.0), 1e12),
            ('fermi_dirac_ionization_band_edges', CarrierModels(FERMI_DIRAC, True, BAND_EDGES), QuantumModel(), None)):
        system, materials = _stack(np.full(cells, 1e-9), 1, quantum, acceptors=2e24, models=models, n_i=1e25)
        materials['lifetime_n'] = materials['lifetime_p'] = np.full(cells, 1e-9)
        right = np.arange(cells) >= 5   # a heterojunction with other masses
        materials.update(electron_affinity=np.where(right, 3.95, 4.05), band_gap=np.where(right, 1.25, 1.124),
                         donor_ionization_energy=np.full(cells, 0.045),
                         acceptor_ionization_energy=np.full(cells, 0.045),
                         radiative_recombination=np.full(cells, 1e-16))
        materials['quantum_mass_n'] = np.where(right, 0.4, _MASS_N)
        system.set_field_mobility(np.ones(cells, dtype=bool), 1.07e5, 8.37e4, 1.109, 1.213)
        system.set_inputs(materials, np.full(cells, 1e26), _VT)
        components = system.components
        n = 3e25 * np.exp(-6.0 * position + 0.5 * np.sin(9.0 * position)) / system.scale
        p = 2e23 * np.exp(3.0 * position + 0.4 * np.cos(8.0 * position)) / system.scale
        state = np.stack([2.0 - 5.0 * position + 0.7 * np.sin(7.0 * position), n, p], axis=1)
        potentials = system.quantum.potentials(n, p) + 0.3 * np.cos(5.0 * position)[:, None]
        if time_coefficient is not None:
            terms = system._carrier_terms(n, p)
            stored, _ = system.carrier_storage(n, p, terms)
            system.time_term = (time_coefficient, -1.01 * time_coefficient * stored)
        generation = system.generation / system.scale
        pinned = system.pinned_unknowns.ravel()
        _, values = system._coupled_system(state, generation, potentials=potentials)
        analytic = _dense(system, values, system.newton_layout, components, pinned)
        densities = np.ones((cells, components))
        densities[:, 3:] = system.quantum.densities(state)
        analytic = analytic * densities.ravel()   # the assembled unknown is n dlambda
        unknowns = np.hstack([state, potentials])

        def residual(flat):
            rows = flat.reshape(cells, components)
            return system._coupled_system(rows[:, :3], generation, jacobian=False, potentials=rows[:, 3:])[0].ravel()

        carriers = np.tile(np.isin(np.arange(components), (1, 2)), cells)
        error, (row, column) = _difference_error(analytic, residual, unknowns, pinned, carriers)
        checks.add_error(name, error, 1e-5, worst_entry=[row, column], components=components)
    return checks.result()


# ---- MOS stack ----
def _equilibrium_errors(system):
    """(largest |phi_n|, |phi_p| in V_T, largest |face current| / (c (n_lo + n_hi))) where the carriers exceed n_i."""
    sites = system.site_outputs()
    flux_n, flux_p = system._face_fluxes()
    levels, currents = [], []
    for density, level, flux, coefficient in ((sites['N'], sites['phi_n'], flux_n, system.carrier_n),
                                              (sites['P'], sites['phi_p'], flux_p, system.carrier_p)):
        held = system.semiconductor & (density > _N_I)
        levels.append(np.max(np.abs(level[held])) / _VT)
        lower, upper = density[system.face_lo], density[system.face_hi]
        faces = (lower > _N_I) & (upper > _N_I)
        currents.append(np.max(np.abs(flux[faces]) / (coefficient[faces] * (lower + upper)[faces])))
    return float(max(levels)), float(max(currents))


def _check_equilibrium(results_by_name):
    """No current and flat quasi-Fermi levels under a gate voltage; the ramped Newton solution = the direct equilibrium
    solution of the same gate potential; no correction = the classical system; gamma -> 0 = the classical result."""
    from .carrier_models import FERMI_DIRAC, CarrierModels
    from .density_gradient import QuantumModel
    from .drift_diffusion import _COUPLED_LAYOUT
    checks = SubChecks()
    ramped, direct = _mos(QuantumModel(), _STRONG), _mos(QuantumModel(), 0.0, offset=-_STRONG)
    fermi = _mos(QuantumModel(), 0.9, models=CarrierModels(FERMI_DIRAC))
    for name, system in (('boltzmann', ramped), ('direct', direct), ('fermi_dirac', fermi)):
        level, current = _equilibrium_errors(system)
        checks.add_error(f'flat_levels_{name}', level, 1e-6)
        checks.add_error(f'no_current_{name}', current, 1e-7)
        checks.add_error(f'contact_{name}', abs(sum(system.contact_currents(0))) / system.contact_current_gross(0),
                         1e-8)
    first, second = ramped._require_state(), direct._require_state()
    checks.add_error('ramp_equals_equilibrium_potential', float(np.max(np.abs(first[:, 0] - second[:, 0]))), 1e-6)
    for column, name in ((1, 'electrons'), (2, 'holes')):
        held = second[:, column] * direct.scale > _N_I
        checks.add_error(f'ramp_equals_equilibrium_{name}',
                         float(np.max(np.abs(np.log(first[held, column] / second[held, column])))), 1e-6)
    classical = _mos(None, 0.9)
    checks.add('off_is_the_plain_system', classical.quantum is None and classical.components == 3
               and classical.newton_layout == _COUPLED_LAYOUT and classical.pinned_unknowns is classical.pinned
               and 'Lambda_n' not in classical.outputs())
    weak = _mos(QuantumModel(gamma_n=1e-12, gamma_p=1e-12), 0.9)
    held = classical.semiconductor
    checks.add_error('vanishing_gamma', float(np.max(np.abs(np.log(weak._require_state()[held, 1:]
                                                                 / classical._require_state()[held, 1:])))), 1e-6)
    return checks.result()


def _charge_at(system, voltage):
    system.gate_voltages[0] = voltage
    system.solve()
    return system.gate_charge(0)


def _capacitance(system, voltage, step=1e-3):
    high, low = _charge_at(system, voltage + step), _charge_at(system, voltage - step)
    _charge_at(system, voltage)
    return (high - low) / (2.0 * step)


def _check_capacitance(results_by_name):
    """Inversion with and without the correction (density peak, capacitance, threshold), the small signal, a transient
    and a circuit on the corrected device against its DC solutions."""
    from .density_gradient import QuantumModel
    from .small_signal import SmallSignalAnalysis
    from .selftests_circuit import _connect
    from .selftests_transient import _integrator
    from .transient import Waveform
    checks = SubChecks()
    capacitance, sheet, peak = {}, {}, {}
    for name, model in (('classical', None), ('quantum', QuantumModel())):
        system = _mos(model, 0.5)
        silicon = system.semiconductor
        widths = system.dx
        depth = np.cumsum(widths) - 0.5 * widths - _OXIDE_CELLS * _OXIDE_DX
        sheet[name] = float(np.sum((system.outputs()['N'].ravel() * widths)[silicon]))
        capacitance[name] = _capacitance(system, _STRONG)
        density = system.outputs()['N'].ravel()
        peak[name] = float(depth[int(np.argmax(density))])
    checks.add('classical_peak_at_the_oxide', peak['classical'] < 1.0e-10, value=peak['classical'])
    checks.add('quantum_peak', 0.3e-9 < peak['quantum'] < 2.5e-9, value=peak['quantum'])
    ratio = capacitance['quantum'] / capacitance['classical']
    checks.add('capacitance_below_classical', 0.5 < ratio < 0.97, value=ratio)
    checks.add('threshold_shift', sheet['quantum'] < 0.9 * sheet['classical'], value=sheet)
    analysis = SmallSignalAnalysis(system, [0.0], [1.0])
    try:
        current = analysis.solve(1.0).gate_currents[0]
        checks.add_relative('small_signal_capacitance', current.imag / (2.0 * math.pi), capacitance['quantum'], 1e-3)
        # round-off leaves a false contact current of ~1e-6 A/m^2 with and without the correction (gate: 18 A/m^2 at
        # 1 GHz, 0.07 at 1 MHz); an unrefined solve leaves ten times more and fails the second line
        for name, frequency, tolerance in (('1GHz', 1e9, 5e-7), ('1MHz', 1e6, 5e-5)):
            point = analysis.solve(frequency)
            checks.add_error(f'kirchhoff_{name}', abs(point.gate_currents[0] + point.contact_currents[0])
                             / abs(point.gate_currents[0]), tolerance)
    finally:
        analysis.release()
    # a 5 mV gate step, integrated far past the minority-carrier response: the DC charge at the new voltage (the ramp is
    # slow enough for its first steps to stay above 1e-9 x max_step, the integrator's smallest)
    start_charge = system.gate_charge(0)
    drive = Waveform('step', _STRONG, _STRONG + 5e-3, 1e-9, 1e-9)
    generation = np.zeros(system.n_cells)
    integrator = _integrator(system, lambda t: (np.array([0.0, drive(t)]), generation), max_step=1e-5,
                             initial_step=1e-13, breakpoints=drive.breakpoints())
    integrator.advance(1e-4)
    moved = system.gate_charge(0) - start_charge
    expected = _charge_at(system, _STRONG + 5e-3) - start_charge
    checks.add_relative('transient_settles_to_dc', moved, expected, 1e-3)
    # the gate behind a resistor (no DC current): the source voltage
    circuit = _mos(QuantumModel(), 0.0)
    _connect(circuit, 'V1 in 0 0.5\nR1 in g 1000\nX1 g 0 gate')
    circuit.solve()
    charge = circuit.gate_charge(0)
    checks.add_relative('circuit', charge, _mos(QuantumModel(), 0.5).gate_charge(0), 1e-5)
    return checks.result(peak=peak, capacitance=capacitance, transient_steps=integrator.accepted_steps)


# ---- model layer and refusals ----
_CELL, _MODEL_CELLS = 0.2e-9, 30
_QUANTUM = {'quantum_correction': 'density_gradient'}


def _model_spec(settings, masses=True, features=(), voltage=0.8, triangles=False):
    """gate | 4 cells of vacuum | 25 cells p-type silicon with a body contact, 0.2 nm cells, two rows."""
    length, height = _MODEL_CELLS * _CELL, 2.0 * _CELL
    spec = _strip_model(
        'Self-test: density gradient', (length, height), _CELL,
        [_rectangle('metal', 0.0, _CELL, height), _rectangle('silicon_part', 5 * _CELL, length, height),
         _rectangle('body_pad', length - _CELL, length, height)],
        [FeatureSpec('acceptors', 'doping', ['silicon_part'], {'acceptors': _ACCEPTORS}),
         FeatureSpec('body', 'ohmic_contact', ['body_pad'], {'voltage': 0.0}),
         FeatureSpec('gate', 'gate', ['metal'], {'voltage': voltage}), *features],
        extra_settings=settings)
    properties = {'n_intrinsic': _N_I, 'mobility_n': 0.03, 'mobility_p': 0.015, 'eps_dc': 11.7, 'lifetime': _LIFETIME}
    if masses:
        properties.update(quantum_mass_n=_MASS_N, quantum_mass_p=_MASS_P)
    spec.materials = [MaterialSpec('silicon', properties=properties, selection=['silicon_part'])]
    if triangles:
        spec = replace(spec, mesh=MeshSpec(kind='triangles', mode='uniform', dx=_CELL))
    return replace(spec, solver_defaults=cpu_defaults())


def _model_specs():
    return {'classical': _model_spec({}), 'quantum': _model_spec(_QUANTUM)}


def _check_model(results_by_name):
    """Model run with the setting against one without; refusals of the validation and of the core; the mesh warning."""
    from ...model.validate import validate
    from .carrier_models import CHYNOWETH
    from .density_gradient import QuantumModel
    checks = SubChecks()
    electrons, _ = _window(results_by_name['classical'], 'N')
    confined, _ = _window(results_by_name['quantum'], 'N')
    potential, _ = _window(results_by_name['quantum'], 'Lambda_n')
    checks.add('density_pushed_away', confined[5, 0] < 0.5 * electrons[5, 0], value=[confined[5, 0], electrons[5, 0]])
    checks.add('potential_at_the_wall', potential[5, 0] > _VT and not np.any(potential[:5]), value=potential[5, 0])
    checks.add('no_field_without_it',
               f'{_PHYSICS}.Lambda_n' not in results_by_name['classical'].field_names())

    def refused(name, text, spec):
        messages = [issue.message for issue in validate(spec) if issue.level == 'error']
        checks.add(name, any(text in message for message in messages) if text else not messages, value=messages)

    refused('valid', '', _model_spec(_QUANTUM))
    refused('mass_needed', 'quantum_mass_n', _model_spec(_QUANTUM, masses=False))
    refused('mass_not_needed_without_it', '', _model_spec({}, masses=False))
    refused('barrier_needed', 'barrier_n', _model_spec({**_QUANTUM, 'quantum_interface': 'penetration'}))
    refused('impact_refused', 'impact_ionization', _model_spec(
        _QUANTUM, features=(FeatureSpec('avalanche', 'impact_ionization', ['silicon_part'], {}),)))
    refused('triangles_refused', 'tensor meshes only', _model_spec(_QUANTUM, triangles=True))

    def set_inputs(change=None, dx=1e-10, **changes):
        system, materials = _stack(np.full(8, dx), 1, QuantumModel(), acceptors=1e24)
        materials.update(changes)
        if change is not None:
            change(system)
        system.set_inputs(materials, np.zeros(8), _VT)
        return system

    every = np.ones(8, dtype=bool)
    checks.add_raises('core_missing_mass', lambda: set_inputs(quantum_mass_n=None))
    checks.add_raises('core_zero_mass', lambda: set_inputs(quantum_mass_p=np.zeros(8)))
    checks.add_raises('core_impact', lambda: set_inputs(
        lambda system: system.set_impact_ionization(every, CHYNOWETH, (1e9, 1e7, 5e8, 2e7))))
    checks.add_raises('core_barrier', lambda: QuantumModel(interface='penetration'))
    checks.add('fine_mesh_silent', not set_inputs().runtime_warnings)
    checks.add('coarse_mesh_warns', any('density-gradient' in text for text in set_inputs(dx=1e-9).runtime_warnings))
    return checks.result()


DENSITY_GRADIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_density_gradient_wall',
        label='Drift-diffusion density gradient: profile at a wall',
        description=('Undoped film with equal electron and hole masses next to an insulator (no charge, flat '
                     'potential): s = sqrt(n / n_i) obeys L^2 s\'\' = 2 s ln s, L^2 = hbar^2 / (6 m kT), whose first '
                     "integral L^2 s'^2 = 2 s^2 ln s - s^2 + 1 gives x(s) by quadrature (no tanh: that belongs to a "
                     'cubic law). Cell positions against x(s) for a hard wall and for the penetration '
                     'condition (3.15 eV, 0.5 m0) within 2e-3 L on 0.05 nm cells, error falling at least 2.5 times '
                     'when the cells are halved, the linearised tail exp(-sqrt(2) x / L) (1 %), Lambda = -2 kT ln s, '
                     'and the same film as a 3D row.'
                     + _COUNTED),
        specs=lambda: {}, check=_check_wall, max_wall_time=30.0),
    SelfTestCase(
        name='semiconductor_density_gradient_jacobian',
        label='Drift-diffusion density gradient: Newton Jacobian',
        description=('Assembled Jacobian of the coupled system with one or two quantum potentials against central '
                     'differences of its residual on 9 cells (insulator, contact, a step of the masses) in a state far '
                     'from equilibrium: Boltzmann, Fermi-Dirac with incomplete ionisation and band edges, '
                     'field-dependent mobility, a transient step term (1e-5, as semiconductor_jacobian_statistics).'
                     + _COUNTED),
        specs=lambda: {}, check=_check_jacobian, max_wall_time=20.0),
    SelfTestCase(
        name='semiconductor_density_gradient_equilibrium',
        label='Drift-diffusion density gradient: equilibrium under a gate',
        description=('1D MOS stack (2 nm oxide, 0.1 nm cells, p-type 1e24 1/m^3): with a gate voltage and one contact '
                     'the quasi-Fermi levels stay flat (1e-6 V_T) and every face current vanishes against its '
                     'diffusion part (1e-7), Boltzmann and Fermi-Dirac; the ramped Newton solution equals the '
                     'equilibrium solver at the same gate potential (1e-6); without the setting the system is the '
                     'plain one, and gamma = 1e-12 gives the classical densities (1e-6).' + _COUNTED),
        specs=lambda: {}, check=_check_equilibrium, max_wall_time=60.0),
    SelfTestCase(
        name='semiconductor_density_gradient_capacitance',
        label='Drift-diffusion density gradient: MOS capacitance',
        description=('The same stack in strong inversion: electron peak 0.3 to 2.5 nm from the oxide (classical: in '
                     'the first cell), gate capacitance 0.5 to 0.97 of the classical one, fewer inversion electrons '
                     'near threshold; the 1 Hz small-signal capacitance (1e-3), a transient gate step after it has '
                     'settled (1e-3) and a gate behind a circuit resistor (1e-5) against DC solutions.' + _COUNTED),
        specs=lambda: {}, check=_check_capacitance, max_wall_time=90.0),
    SelfTestCase(
        name='semiconductor_density_gradient_model',
        label='Drift-diffusion density gradient as a model',
        description=('Two stationary runs (cpu backend) of a gate, a gap and p-type silicon on 0.2 nm cells, without '
                     'and with quantum_correction: fewer electrons in the first cell, the output field Lambda_n; '
                     'validation errors (no mass, no barrier height, impact ionisation, triangles), the ValueErrors '
                     'of the core and the mesh warning.' + _COUNTED),
        specs=_model_specs, check=_check_model, max_wall_time=60.0),
)
