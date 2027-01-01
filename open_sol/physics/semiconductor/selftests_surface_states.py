"""Self-tests of the surface features of drift_diffusion (surface_states) on host systems, no model run: the Newton
Jacobian with all three on every mesh kind, detailed balance of the traps, and the admittance and step response of a MOS
stack with one trap level against its equivalent circuit. The fixed charge and the surface recombination have analytic
examples. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, EPS0
from ...model.schema import SelfTestCase
from .selftests_small_signal import _HEIGHT, _N_I, _VT, _system
from .selftests_statistics import (_dense, _difference_error, _scaled, _test_state, _test_system,
                                   _triangle_test_system)

_OUTER_AREA = {'cells': 12 * 2e-9, 'triangles': 10 * 2e-9, 'tetrahedra': 22 * (2e-9) ** 2}   # of the test plates [m; m^2]


def _add_surfaces(system, size):
    """Fixed charge, surface recombination and an amphoteric trap band on the outer boundary and a Gaussian of donor
    traps in the volume, strong enough to show."""
    from .bulk_traps import BULK_TRAPS, GAUSSIAN
    from .surface_states import (AMPHOTERIC, FIXED_CHARGE, INTERFACE_TRAPS, SURFACE_RECOMBINATION, UNIFORM)
    everywhere = np.ones(size, dtype=bool)
    system.add_surface_feature(FIXED_CHARGE, 'charge', everywhere, True, {'density': 3e16})
    system.add_surface_feature(SURFACE_RECOMBINATION, 'surface', everywhere, True,
                               {'velocity_n': 1e4, 'velocity_p': 3e4, 'level': 0.1})
    system.add_surface_feature(INTERFACE_TRAPS, 'traps', everywhere, True, {
        'distribution': UNIFORM, 'density': None, 'density_per_energy': 3e17, 'level': 0.0, 'lower': -0.3, 'upper': 0.4,
        'neutral_level': 0.05, 'trap_type': AMPHOTERIC, 'capture_n': 1e-14, 'capture_p': 4e-15})
    system.add_surface_feature(BULK_TRAPS, 'bulk', everywhere, False, _bulk_values(distribution=GAUSSIAN, width=0.04))
    system._finish_inputs()


def _bulk_values(**values) -> dict:
    """Values of a bulk_traps feature (surface_states.SurfaceFeature): one donor level, dark, without a field effect."""
    from .bulk_traps import INTRINSIC_LEVEL, SINGLE_LEVEL
    from .surface_states import DONOR
    return {'density': 3e22, 'trap_type': DONOR, 'distribution': SINGLE_LEVEL, 'level_reference': INTRINSIC_LEVEL,
            'level': 0.1, 'width': None, 'lower': None, 'upper': None, 'capture_n': 1e-14, 'capture_p': 4e-15,
            'filling': None, 'photon_rate_n': None, 'photon_rate_p': None, 'release_permittivity': None, **values}


def _check_jacobian(results_by_name):
    """See the case description."""
    from .bulk_traps import BULK_TRAPS
    from .carrier_models import BAND_EDGES, FERMI_DIRAC, CarrierModels
    from .drift_diffusion import _POISSON_LAYOUT, COMPONENTS
    fermi, errors, tolerances = CarrierModels(FERMI_DIRAC, True, BAND_EDGES), {}, {}
    systems = {'cells': _test_system(fermi, rows=2), 'triangles': _triangle_test_system(CarrierModels()),
               'tetrahedra': _triangle_test_system(fermi, tetrahedra=True)}
    for name, system in systems.items():
        size = system.n_cells if name == 'cells' else system.mesh.n_elements
        area = float(np.sum(system._surface_facets(np.ones(size, dtype=bool), True)[2]))
        errors[f'area_{name}'], tolerances[f'area_{name}'] = abs(area / _OUTER_AREA[name] - 1.0), (
            0.02 if name == 'tetrahedra' else 1e-9)   # their jitter moves the boundary nodes
        _add_surfaces(system, size)
        generation, pinned = system.generation / system.scale, system.pinned.ravel()
        # detailed balance: the equilibrium state (Fermi occupation) has no net capture and solves the coupled rows
        balance = system._equilibrium_state()
        traps = system.surfaces.traps
        n, p = balance[:, 1], balance[:, 2]
        terms = system._carrier_terms(n, p)
        _, captured, _, _, _, _ = traps.captures(system, balance[:, 0], n, p, terms, slopes=False)
        gross = traps.density * traps.capture_n * n[traps.sites] * system.scale
        errors[f'balance_{name}'], tolerances[f'balance_{name}'] = float(np.max(np.abs(captured) / gross)), 1e-9
        _, charge, _ = traps.equilibrium_charge(system, balance[:, 0])
        dynamic = traps.evaluate(system, balance[:, 0], n, p, terms, slopes=False)[0]
        errors[f'occupation_{name}'] = float(np.max(np.abs(charge - dynamic)) / np.max(np.abs(charge)))
        tolerances[f'occupation_{name}'] = 1e-9

        # out of equilibrium: light on traps and a release that the field speeds up (the triangles have no band edges)
        system.add_surface_feature(BULK_TRAPS, 'lit', np.ones(size, dtype=bool), False, _bulk_values(
            photon_rate_n=np.full(size, 1e8), photon_rate_p=np.full(size, 3e7),
            release_permittivity=None if name == 'triangles' else 5.0))
        system._finish_inputs()
        traps = system.surfaces.traps
        state, carriers = _test_state(system), np.tile([False, True, True], system.n_cells)
        for stage in (False, True):   # steady traps; a transient stage c f + h from a half-filled history
            if stage:
                stored, _ = system.carrier_storage(state[:, 1], state[:, 2],
                                                   system._carrier_terms(state[:, 1], state[:, 2]))
                system.time_term = (1e12, -1.01e12 * stored)
                system.trap_time = (1e12, np.full(traps.sites.size, -0.5e12))
            _, values = system._coupled_system(state, generation)
            analytic = _dense(system, values, system.newton_layout, COMPONENTS, pinned)

            def coupled(flat):
                return system._coupled_system(flat.reshape(-1, COMPONENTS), generation, jacobian=False)[0].ravel()

            key = f"coupled_{name}{'_stage' if stage else ''}"
            errors[key], _ = _difference_error(analytic, coupled, state, pinned, carriers)
            tolerances[key] = 1e-5
        u, held = state[:, 0], system.pinned[:, 0]
        analytic = _dense(system, system._poisson_system(u)[1], _POISSON_LAYOUT, 1, held)
        errors[f'poisson_{name}'], _ = _difference_error(
            analytic, lambda flat: system._poisson_system(flat, jacobian=False)[0], u, held, np.zeros(u.size, dtype=bool))
        tolerances[f'poisson_{name}'] = 1e-5
    return _scaled(errors, tolerances)


def _check_mos_traps(results_by_name):
    """See the case description."""
    from .small_signal import SmallSignalAnalysis
    from .surface_states import ACCEPTOR, INTERFACE_TRAPS, SINGLE_LEVEL
    from .transient import TransientIntegrator
    # gate | 10 nm oxide | p silicon (1 nm cells growing into the bulk) | body contact
    oxide = np.full(4, 2.5e-9)
    silicon = np.concatenate([1e-9 * 1.15 ** np.arange(28), [1e-7]])
    dx = np.concatenate([[2e-9], oxide, silicon])
    semiconductor = np.arange(dx.size) > oxide.size
    system, materials = _system(dx, semiconductor, tolerance=1e-10)
    system.add_doping(np.zeros(dx.size), np.where(semiconductor, 1e22, 0.0))
    first, last = np.arange(dx.size) == 0, np.arange(dx.size) == dx.size - 1
    system.add_contact('body', last, 0.0)
    system.add_gate('gate', first, -0.1, 0.0)
    level, density, capture = -0.25, 1e15, 1e-15
    system.add_surface_feature(INTERFACE_TRAPS, 'traps', semiconductor, False, {
        'distribution': SINGLE_LEVEL, 'density': density, 'density_per_energy': None, 'level': level,
        'lower': 0.0, 'upper': 0.0, 'neutral_level': 0.0, 'trap_type': ACCEPTOR, 'capture_n': capture,
        'capture_p': capture})
    system.set_inputs(materials, np.zeros(dx.size), _VT)
    system.solve()

    # equivalent circuit: oxide (+ half the first cell) in series with the depletion layer beside the trap branch
    site = int(system.surfaces.traps.sites[0])
    holes, filled = system._state[site, 2] * system.scale, float(system.trap_occupation[0])
    relaxation = 1.0 / (capture * (holes + _N_I * math.exp(-level / _VT)))
    series = EPS0 / (np.sum(oxide) / 3.9 + 0.5 * silicon[0] / 11.7)
    static = ELEMENTARY_CHARGE * density * filled * (1.0 - filled) / _VT

    def capacitance(omega, depletion):
        surface = depletion + static / (1.0 + 1j * omega * relaxation)
        return series * surface / (series + surface)

    analysis = SmallSignalAnalysis(system, [0.0], [1.0])
    errors, tolerances = {}, {}
    try:
        def measured(omega):
            point = analysis.solve(omega / (2.0 * math.pi))
            total = point.gate_currents[0] + point.contact_currents[0]
            return point.gate_currents[0] / (1j * omega * _HEIGHT), abs(total / point.gate_currents[0])

        high, _ = measured(3e3 / relaxation)   # the traps are frozen: the depletion capacitance alone
        depletion = 1.0 / (1.0 / high.real - 1.0 / series)
        for factor in (0.1, 1.0, 5.0):
            value, kirchhoff = measured(factor / relaxation)
            expected = capacitance(factor / relaxation, depletion)
            errors[f'admittance_{factor:g}'], tolerances[f'admittance_{factor:g}'] = abs(value / expected - 1.0), 1e-3
            errors[f'kirchhoff_{factor:g}'], tolerances[f'kirchhoff_{factor:g}'] = kirchhoff, 1e-6
    finally:
        analysis.release()

    # 0.1 mV step of the gate: the charge relaxes from C_high to C_low with the traps
    step, start = 1e-4, system.gate_charge(0) / _HEIGHT
    low, frozen = capacitance(0.0, depletion).real, series * depletion / (series + depletion)
    decay = relaxation * (series + depletion) / (series + depletion + static)
    held, generation = np.array([0.0, -0.1 + step]), np.zeros(dx.size)
    integrator = TransientIntegrator(system, lambda t: (held, generation), 'bdf2', fixed_step=decay / 40.0)
    integrator.start(0.0)
    integrator.advance(decay)
    charge = (system.gate_charge(0) / _HEIGHT - start) / step
    errors['step_response'] = abs(charge / (low - (low - frozen) * math.exp(-1.0)) - 1.0)
    errors['transient_kirchhoff'] = integrator.record.kirchhoff(1)
    tolerances.update({'step_response': 5e-3, 'transient_kirchhoff': 1e-6})
    outcome = _scaled(errors, tolerances)
    outcome['details'].update({'relaxation_time': relaxation, 'occupation': filled,
                               'capacitances': {'series': series, 'depletion': depletion, 'traps': static}})
    return outcome


SURFACE_STATES_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_surface_states_jacobian',
        label='Drift-diffusion: surfaces, Jacobian and detailed balance',
        description=('Fixed charge, surface recombination and an amphoteric trap band on the outer boundary and '
                     'bulk_traps (a Gaussian of donors; a level under light, on cells and tetrahedra with field '
                     'release) in small heterojunctions (2 x 4 cells and tetrahedra with Fermi-Dirac statistics and '
                     'incomplete ionisation, triangles with Boltzmann): coupled and Poisson Jacobians against central '
                     'differences (1e-5), steady and in a transient stage, no net capture in equilibrium and the Fermi '
                     'occupation there (1e-9), and the boundary area (1e-9; 2 % on the jittered tetrahedra); the '
                     'largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_jacobian),
    SelfTestCase(
        name='semiconductor_interface_trap_response',
        label='Drift-diffusion: MOS interface traps, admittance and step response',
        description=('One acceptor level at the oxide of a depleted p-type MOS stack: gate admittance at omega tau = '
                     '0.1, 1 and 5 against the circuit C_ox in series with C_d + C_it / (1 + j omega tau), C_it = q N '
                     'f (1 - f) / V_T, 1 / tau = c_p (p_s + p_1) (1e-3), and the gate charge one decay time after a 0.1 '
                     'mV step (5e-3), both with Kirchhoff (1e-6); the largest error over its own tolerance, mapped onto '
                     '1e-9.'),
        specs=lambda: {}, check=_check_mos_traps),
)
