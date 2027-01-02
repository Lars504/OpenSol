"""Self-tests of the coupled lattice temperature with Schottky contacts and in transients of drift_diffusion: thermionic
faces at a local temperature (Jacobian, the uniform array against the setting, Richardson slope, both flux directions,
heat = I V), a temperature that moves during the carrier time steps (Kirchhoff, heat balance per step, the steady state
it ends in), the energy of a voltage pulse, a resistor bar heating up against its lumped equation, the pairs that
constant light makes in a few steps, and the validation. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import C0, ELEMENTARY_CHARGE, PLANCK
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests import _PHYSICS
from .selftests_self_heating import (_DISSIPATION, _HEAT, _KELVIN_VOLT, _LAWS, _MOBILITY_N, _MOBILITY_P, _T0,
                                     _derived, _jacobian_materials, _line_system, _self_heating_strip)
from .selftests_statistics import _SILICON, _dense, _difference_error, _label, _test_state, _test_system
from .selftests_transient import _integrator

_HEIGHT = 1e-6        # m, the single cell row
_CELLS, _WIDTH, _DONORS = 100, 5e-9, 1e23
_BARRIER, _RICHARDSON = 0.6, (1.12e4, 3.2e3)   # eV; A* 100 x below silicon's: limited by emission, not by the bar


def _schottky_line(voltage, temperature=None, scaling=_T0, **options):
    """Solved n-type silicon bar (band_edges, temperature laws) with a Schottky contact (index 0) at `voltage` on the
    left end cell and an ohmic one on the right, at the `scaling` temperature or the local array on it; and its
    set_inputs materials."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .carrier_models import BAND_EDGES, CarrierModels
    from .drift_diffusion import DriftDiffusionSystem
    system = DriftDiffusionSystem(np.full(_CELLS, _WIDTH), np.full(1, _HEIGHT), label=_label, tolerance=1e-10,
                                  max_newton_iterations=100,
                                  linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    system.set_carrier_models(CarrierModels(band_model=BAND_EDGES))
    system.temperature_laws = True
    system.lattice_temperature = temperature
    system.add_doping(np.full(_CELLS, _DONORS), np.zeros(_CELLS))
    for name, cell, applied in (('metal', 0, voltage), ('back', _CELLS - 1, 0.0)):
        mask = np.zeros(_CELLS, dtype=bool)
        mask[cell] = True
        system.add_contact(name, mask, applied)
    system.set_schottky(0, _BARRIER, *_RICHARDSON, **options)
    materials = {name: np.full(_CELLS, value) for name, value in {
        **_SILICON, **_LAWS, 'eps_dc_xx': 11.7, 'eps_dc_yy': 11.7, 'mobility_n': _MOBILITY_N,
        'mobility_p': _MOBILITY_P, 'lifetime_n': 1e-7, 'lifetime_p': 1e-7, 'radiative_recombination': 0.0}.items()}
    system.set_inputs(materials, np.zeros(_CELLS), _KELVIN_VOLT * scaling)
    system.solve()
    return system, materials


def _current(system):
    return sum(system.contact_currents(0))


# ---- semiconductor_schottky_local_temperature ----
def _add_jacobian_checks(checks):
    """Coupled Jacobian of the 8-cell heterojunction of _test_system with thermionic faces and T varying by 150 K,
    against central differences; one case with a transient step's c S(x). The interfaces are the material steps only."""
    from .carrier_models import BAND_EDGES, BOLTZMANN, FERMI_DIRAC, CarrierModels
    from .drift_diffusion import COMPONENTS
    fermi, boltzmann = CarrierModels(FERMI_DIRAC, True, BAND_EDGES), CarrierModels(BOLTZMANN, False, BAND_EDGES)
    cases = (('schottky_fermi', fermi, {'schottky': True}, 1e12), ('schottky', boltzmann, {'schottky': True}, None),
             ('interface_fermi', fermi, {'thermionic': True}, None),
             ('interface', boltzmann, {'thermionic': True}, None))
    for name, models, options, coefficient in cases:
        system = _test_system(models, **options)
        cells = system.n_cells
        position = np.linspace(0.0, 1.0, cells)
        system.temperature_laws = True
        system.lattice_temperature = _T0 + 150.0 * position + 20.0 * np.sin(9.0 * position)
        system.set_inputs(_jacobian_materials(cells, np.arange(cells) < cells // 2), np.full(cells, 1e26),
                          _KELVIN_VOLT * _T0)
        if 'thermionic' in options:
            faces = [part[0].tolist() for part in system._thermionic]
            checks.add(f'{name}_faces', faces == [[cells // 2 - 1]] * 2, faces)
        state, pinned = _test_state(system), system.pinned.ravel()
        generation = system.generation / system.scale
        if coefficient is not None:
            system.time_term = (coefficient, np.zeros((cells, 2)))
        _, values = system._coupled_system(state, generation)

        def residual(flat, system=system, generation=generation):
            return system._coupled_system(flat.reshape(-1, COMPONENTS), generation, jacobian=False)[0].ravel()
        error, _ = _difference_error(_dense(system, values, system.newton_layout, COMPONENTS, pinned), residual,
                                     state, pinned, np.tile([False, True, True], cells))
        checks.add_error(f'jacobian_{name}', error, 1e-5)


def _emission(voltage, temperature):
    """Richardson current [A/m] of an ideal Schottky contact at one temperature."""
    thermal = _KELVIN_VOLT * temperature
    return (_RICHARDSON[0] * temperature ** 2 * math.exp(-_BARRIER / thermal) * math.expm1(voltage / thermal)
            * _HEIGHT)


def _add_emission_checks(checks):
    """Uniform arrays at 300 and 400 K: the currents and the barrier from their Richardson plot; the 400 K array against
    the 400 K setting, also with the barrier factors (image force, tunnelling)."""
    voltage, currents = 0.2, {}
    for temperature in (300.0, 400.0):
        system, _ = _schottky_line(voltage, np.full(_CELLS, temperature))
        currents[temperature] = _current(system)
        checks.add_relative(f'richardson_{temperature:.0f}_K', currents[temperature], _emission(voltage, temperature),
                            6e-3)
    levels = [math.log(value / (temperature ** 2 * math.expm1(voltage / (_KELVIN_VOLT * temperature))))
              for temperature, value in currents.items()]
    slope = (levels[1] - levels[0]) / (1.0 / (_KELVIN_VOLT * 400.0) - 1.0 / (_KELVIN_VOLT * 300.0))
    checks.add_relative('richardson_slope', -slope, _BARRIER, 3e-3)
    hot = np.full(_CELLS, 400.0)
    checks.add_relative('uniform_array_is_the_setting', currents[400.0],
                        _current(_schottky_line(voltage, scaling=400.0)[0]), 1e-7)
    options = {'image_force': True, 'tunneling_mass': 0.3}
    local, _ = _schottky_line(-0.3, hot, **options)
    uniform, _ = _schottky_line(-0.3, scaling=400.0, **options)
    checks.add_relative('barrier_factors_of_a_uniform_array', _current(local), _current(uniform), 1e-5)


def _add_graded_checks(checks):
    """300 K at the metal, 400 K at the back: the electron current against A* [T^2 exp(-(E_top - E_Fn) / kT)] of the
    free cell minus the metal's, each at its own T, from the output band edges; heat = sum(I V), also with Peltier."""
    system, _ = _schottky_line(0.3, np.linspace(300.0, 400.0, _CELLS))
    outputs, temperature = system.site_outputs(), system.site_temperature
    top = max(outputs['E_c'][0], outputs['E_c'][1])

    def emitted(cell):   # E_Fn = -phi_n in eV
        value = temperature[cell]
        return _RICHARDSON[0] * value ** 2 * math.exp(-(top + outputs['phi_n'][cell]) / (_KELVIN_VOLT * value))
    checks.add_relative('graded_current', system.contact_currents(0)[0], (emitted(1) - emitted(0)) * _HEIGHT, 1e-7)
    checks.add_error('metal_barrier', abs(outputs['E_c'][0] + outputs['phi_n'][0] - _BARRIER), 1e-9)
    delivered, _ = system.terminal_power()
    for name, peltier in (('heat', False), ('peltier', True)):
        heat, _ = system.heat_power(peltier=peltier)
        checks.add_relative(f'{name}_balance', float(np.sum(heat)), delivered, 1e-6)


def _check_schottky(_results_by_name):
    checks = SubChecks()
    _add_jacobian_checks(checks)
    _add_emission_checks(checks)
    _add_graded_checks(checks)
    return checks.result()


# ---- semiconductor_transient_temperature ----
def _add_moving_temperature_checks(checks):
    """The Schottky bar at 0.2 V while a uniform T rises from 300 to 350 K within 1 ns (every stage at its own T, no
    restart), then holds to 3 ns: Kirchhoff per step (the metal feeds the held cell, whose hole density follows T: ~6e-5
    of the largest current, the ~5e4 A/m^2 of the shrinking depletion charge), heat = I V - stored power per step, and
    the current of the steady state at 350 K at the end."""
    voltage, rise = 0.2, 1e-9
    system, materials = _schottky_line(voltage, np.full(_CELLS, 300.0))
    system.held_scale = system.scale
    voltages, still = np.array([voltage, 0.0]), np.zeros(_CELLS)
    integrator = _integrator(system, lambda t: (voltages, still), max_step=5e-11, initial_step=1e-12, tolerance=1e-3)

    def temperature(t):
        return 300.0 + 50.0 * min(t / rise, 1.0)

    def before_stage(t):
        system.lattice_temperature = np.full(_CELLS, temperature(t))
        system.set_inputs(materials, still, _KELVIN_VOLT * _T0)
    balance = []

    def on_step(t):
        heat, _ = system.heat_power()
        stored, _ = system.storage_power(integrator.history[-1].rate)
        currents = integrator.record.contacts[-1]
        delivered = float(np.dot(currents[:, 0] + currents[:, 1], voltages))
        balance.append(abs(float(np.sum(heat)) - delivered + stored) / abs(delivered))
    integrator.before_stage, integrator.on_step = before_stage, on_step
    integrator.advance(3e-9)
    checks.add_error('kirchhoff', integrator.record.kirchhoff(), 1e-6, steps=integrator.accepted_steps)
    checks.add('no_restart', integrator.restarts == 1, integrator.restarts)   # the start
    checks.add_error('heat_balance_per_step', max(balance), 1e-5)
    steady, _ = _schottky_line(voltage, np.full(_CELLS, 350.0))
    checks.add_relative('current_at_350_K', float(np.sum(integrator.record.contacts[-1][0])), _current(steady), 2e-3)


def _add_pulse_checks(checks):
    """pn junction (60 x 10 nm, 1e23 | 1e23) at 0 V, a 0.5 V pulse of 0.2 ns with 5 ps flanks, then 0 V until 1 ns: the
    charge is back, so the energy of the contacts (displacement included; ~2e-5 J/m^2, lost in the bulk while ~9e-5
    J/m^2 go into the junction and back) is the energy of the heat; and the balance with the stored power per step."""
    from .transient import Waveform
    cells = 60
    n_side = np.where(np.arange(cells) >= cells // 2, 1e23, 0.0)
    system = _line_system(cells, 1e-8, n_side, 1e23 - n_side, (0.0, 0.0), _T0)
    system.tolerance = 1e-10   # of Newton: the currents are differences of ~1e10 A/m^2
    pulse, still = Waveform('pulse', 0.0, 0.5, 1e-11, 5e-12, 2e-10), np.zeros(cells)
    integrator = _integrator(system, lambda t: (np.array([pulse(t), 0.0]), still), max_step=2e-11, initial_step=1e-14,
                             breakpoints=pulse.breakpoints())
    energies, last, worst = np.zeros(2), [0.0, np.zeros(2)], [0.0]

    def on_step(t):
        heat, _ = system.heat_power()
        voltages, currents = np.array([pulse(t), 0.0]), integrator.record.contacts[-1]
        powers = np.array([np.dot(voltages, currents.sum(axis=1)), np.sum(heat)])
        stored, scale = system.storage_power(integrator.history[-1].rate)
        conduction = float(np.dot(voltages, currents[:, 0] + currents[:, 1]))
        if scale > 0.0 and pulse(t) > 0.0:
            worst[0] = max(worst[0], abs(powers[1] - conduction + stored) / max(abs(conduction), scale))
        mean = 0.5 * (powers + last[1]) if len(integrator.history) > 2 else powers   # as the self-heating coupling
        energies[:] += (t - last[0]) * mean
        last[:] = [t, powers]
    integrator.on_step = on_step
    integrator.advance(1e-9)
    checks.add_error('pulse_balance_per_step', worst[0], 1e-4)
    checks.add_relative('pulse_energy', energies[1], energies[0], 5e-2, steps=integrator.accepted_steps)
    checks.add_bound('pulse_energy_positive', energies[0], 0.0, at_least=True)


def _check_moving_temperature(_results_by_name):
    checks = SubChecks()
    _add_moving_temperature_checks(checks)
    _add_pulse_checks(checks)
    return checks.result()


# ---- semiconductor_self_heating_transient ----
# n-type bar, 21 cells of 50 nm, 0.1 V from t = 0 on, cooled by convection h on one end: silicon's own resistance is
# 3e-3 of 1 / h, so T is uniform and
#   rho cp W dT/dt = V^2 sigma_0 (T / T0)^-2.4 / L - h (T - T0),   W = 21 cells, L = 20 cells (contact centres).
_BAR_CELLS, _BAR_CELL, _BAR_VOLTAGE, _BAR_COOLING = 21, 5e-8, 0.1, 4e5
_BAR_RHO, _BAR_CP = 2329.0, 700.0
_BAR_STEP, _BAR_STEPS, _WINDOW = 5e-8, 100, 5   # ~1.5 time constants (3.3 us with the falling power)


def _bar_spec(window):
    """The coupled bar in a time_dependent study; heat steps every `window` carrier steps."""
    spec = _self_heating_strip(
        'Self-test: silicon resistor heating up', _BAR_CELLS, _BAR_CELL, [],
        [FeatureSpec('doping', 'doping', ['all'], {'donors': _DONORS})], _BAR_VOLTAGE,
        [FeatureSpec('cooling', 'convection', ['x_lo'], {'h': _BAR_COOLING, 'T_ext': _T0})])
    spec.materials[0].properties.update(rho=_BAR_RHO, cp=_BAR_CP)
    spec.physics_by_name(_PHYSICS).settings.update(time_stepping='transient', time_step=_BAR_STEP)
    heat = spec.physics_by_name(_HEAT)
    heat.settings.update(time_mode='transient', time_step=window * _BAR_STEP)
    heat.every = window
    spec.study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _BAR_STEPS * _BAR_STEP})
    return spec


# An insulated piece of silicon under constant light from t = 0 on, without recombination: each step makes its pairs, so
# after a few steps the holes are those of the absorbed power over the whole time (exact but for float32 fields; in the
# dark n_i^2 / N_D ~ 1e9 per m^3). The contact that drift_diffusion asks for is on another piece of silicon.
_LIT_CELL, _LIT_STEP, _LIT_STEPS, _LIT_WAVELENGTH = 5e-8, 1e-12, 5, 1e-6
_LIT_WINDOW = 2            # carrier steps of 2 ticks: the last one is cut off by the end of the run
_LIT_TOLERANCE = 1e-5


def _lit_spec(window, defaults):
    def cells(name, first, stop):
        return GeometrySpec(name, 'rectangle', {'x0': first * _LIT_CELL, 'y0': 0.0, 'x1': stop * _LIT_CELL,
                                                'y1': 2.0 * _LIT_CELL})
    silicon = {**_SILICON, 'mobility_n': _MOBILITY_N, 'mobility_p': _MOBILITY_P, 'eps_dc': 11.7, 'eps_r': 1.0,
               'lifetime': 1.0}
    source_x = 2.5 * _LIT_CELL
    return ModelSpec(
        title='Self-test: constant light on insulated silicon',
        domain=DomainSpec(size_x=20 * _LIT_CELL, size_y=2 * _LIT_CELL),
        geometry=[cells('lit', 5, 12), cells('dark', 15, 20), cells('pad', 18, 20),
                  GeometrySpec('sheet', 'line', {'x0': source_x, 'y0': 0.0, 'x1': source_x, 'y1': 2.0 * _LIT_CELL})],
        materials=[MaterialSpec('absorber', properties={**silicon, 'sigma_e': 1e3}, selection=['lit']),
                   MaterialSpec('silicon', properties=silicon, selection=['dark'])],
        physics=[PhysicsSpec(_PHYSICS, 'drift_diffusion', settings={
                     'time_stepping': 'transient', 'time_step': _LIT_STEP, 'absolute_density': 1e16},
                     features=[FeatureSpec('doping', 'doping', ['lit', 'dark'], {'donors': _DONORS}),
                               FeatureSpec('ground', 'ohmic_contact', ['pad'], {'voltage': 0.0})], every=window),
                 PhysicsSpec('light', 'em_fdfd_ez', settings={'wavelength': _LIT_WAVELENGTH, 'bc_y_lo': 'periodic',
                                                              'bc_y_hi': 'periodic'},
                             features=[FeatureSpec('sheet', 'line_source', ['sheet'], {'amplitude': 1e4})])],
        couplings=[CouplingSpec('pairs', 'em_semiconductor_generation', 'light', _PHYSICS)],
        mesh=MeshSpec(mode='uniform', dx=_LIT_CELL), solver_defaults=defaults,
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _LIT_STEPS * _LIT_STEP}),
        derived_values=[DerivedValueSpec('holes', f'{_PHYSICS}_P', ['lit'], 'integral'),
                        DerivedValueSpec('absorbed', 'light_absorbed_power', ['lit'], 'integral')])


def _bar_specs():
    return {'every_step': _bar_spec(1), 'window': _bar_spec(_WINDOW),
            'light': _lit_spec(1, SolverDefaultsSpec()), 'light_window_cpu': _lit_spec(_LIT_WINDOW, cpu_defaults())}


def _check_bar(results_by_name):
    """Temperature rise and current at the end against the lumped equation. First order in the coupling interval: the
    implicit Euler of heat and the lagging temperature of the carriers leave well under 1 % of the rise at 100 heat
    steps, a few % at 20. And the pairs of the lit piece: one per absorbed photon since the start."""
    from scipy.integrate import solve_ivp
    length = (_BAR_CELLS - 1) * _BAR_CELL
    conductance = ELEMENTARY_CHARGE * _MOBILITY_N * _DONORS / length   # per area
    exponent = _LAWS['mobility_n_exponent']

    def slope(_t, rise):
        power = _BAR_VOLTAGE ** 2 * conductance * (1.0 + rise / _T0) ** -exponent
        return (power - _BAR_COOLING * rise) / (_BAR_RHO * _BAR_CP * _BAR_CELLS * _BAR_CELL)
    rise = float(solve_ivp(slope, (0.0, _BAR_STEPS * _BAR_STEP), [0.0], rtol=1e-9, atol=1e-9).y[0, -1])
    ratio = (1.0 + rise / _T0) ** -exponent
    checks = SubChecks()
    for name, tolerance in (('every_step', 2.5e-2), ('window', 0.1)):
        values = _derived(results_by_name[name])
        cold = _BAR_VOLTAGE * conductance * 2.0 * _BAR_CELL
        checks.add_relative(f'{name}_temperature_rise', values['T_max'] - _T0, rise, tolerance)
        checks.add_relative(f'{name}_current_drop', 1.0 - values['I_left'] / cold, 1.0 - ratio, tolerance + 0.01)
        checks.add_relative(f'{name}_heat_is_I_V', values['P_heat'], values['P_electric'], 1e-3)
    for name in ('light', 'light_window_cpu'):
        values = _derived(results_by_name[name])
        photons = values['absorbed'] * _LIT_STEPS * _LIT_STEP * _LIT_WAVELENGTH / (PLANCK * C0)
        checks.add_relative(f'{name}_pairs', values['holes'], photons, _LIT_TOLERANCE)
    return checks.result()


# ---- semiconductor_self_heating_transient_validation ----
def _changed(change):
    spec = _bar_spec(_WINDOW)
    change(spec, spec.physics_by_name(_PHYSICS))
    return spec


def _validation_models():
    """{case: (spec, text of its expected error, None: accepted)}."""
    def schottky(spec, physics):
        physics.settings['band_model'] = 'band_edges'
        contact = physics.feature('left')
        contact.type = 'schottky_contact'
        contact.params['barrier_height'] = 0.6

    def second_reader(spec, physics):
        spec.couplings.append(CouplingSpec('again', _DISSIPATION, _PHYSICS, _HEAT))

    def lost_heat(spec, physics):
        spec.couplings[0].every = 1

    def nonlocal_tunneling(spec, physics):
        physics.settings.update(band_model='band_edges', time_stepping='quasi_static')
        physics.features.append(FeatureSpec('zener', 'nonlocal_band_to_band_tunneling', ['all'], {}))
    return {'transient': (_changed(lambda spec, physics: None), None), 'schottky': (_changed(schottky), None),
            'second_reader': (_changed(second_reader), 'only one can read it'),
            'lost_heat': (_changed(lost_heat), 'would be lost'),
            'nonlocal_tunneling': (_changed(nonlocal_tunneling), 'takes one uniform temperature')}


def _check_validation(_results_by_name):
    from ...model.schema import get_registry
    from ...model.validate import validate
    registry, checks = get_registry(), SubChecks()
    for name, (spec, text) in _validation_models().items():
        messages = [issue.message for issue in validate(spec, registry) if issue.level == 'error']
        passed = not messages if text is None else any(text in message for message in messages)
        checks.add(name, passed, messages=messages)
    return checks.result()


MOVING_TEMPERATURE_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_schottky_local_temperature',
        label='Drift-diffusion: Schottky contact with a local lattice temperature',
        description=('Host systems without a model run. Jacobian of thermionic faces (Schottky contact, '
                     'heterointerface; Fermi-Dirac and Boltzmann; one with a transient step term) against '
                     'central differences with T varying by 150 K (1e-5), interfaces at the material step only. '
                     'n-type bar (1e23, 0.5 um, Phi_B 0.6 eV, A* 1.12e4): the Richardson current at 0.2 V at 300 and '
                     '400 K (6e-3) and Phi_B from its slope (3e-3), the 400 K array on the 300 K scaling equals the '
                     '400 K setting (1e-7; image force and tunnelling 1e-5). T 300-400 K along the bar: the electron '
                     'current is A* T^2 exp(-(E_top - E_Fn) / kT) of the free cell minus that of the metal, each at '
                     'its own T (1e-7), heat = sum(I V) (1e-6). Tolerances reasoned, uncalibrated.'),
        specs=no_runs, check=_check_schottky),
    SelfTestCase(
        name='semiconductor_transient_temperature',
        label='Drift-diffusion transient: moving lattice temperature and heat balance',
        description=('Host systems without a model run. The Schottky bar at 0.2 V while T rises from 300 to 350 K in 1 '
                     'ns: Kirchhoff per step (1e-6; without the charge of the contact cells ~6e-5), heat = I V - '
                     'stored power per step (1e-5), no history restart, at the end the current of the steady state at '
                     '350 K (2e-3). pn junction with a 0.5 V, 0.2 ns pulse back to 0 V: the energy of the contacts, '
                     'displacement included, is the energy of the heat (5e-2, trapezoid over the steps). Tolerances '
                     'reasoned, uncalibrated.'),
        specs=no_runs, check=_check_moving_temperature),
    SelfTestCase(
        name='semiconductor_self_heating_transient',
        label='Transient carriers: a resistor heating up, pairs made by light',
        description=('heat and drift_diffusion both transient, coupled both ways: a bar of 21 x 2 cells of 50 nm (N_D '
                     '1e23, 0.1 V, mobility ~ T^-2.4) cooled by convection at one end, 100 carrier steps of 50 ns: '
                     'temperature rise and current drop against rho cp W dT/dt = V^2 sigma(T) / L - h (T - T0), heat '
                     'solved every step (2.5e-2, 3.5e-2) and every 5 steps with their mean power (0.1, 0.11): first '
                     'order in the coupling interval. An insulated piece of silicon without recombination, 7 x 2 cells '
                     f'under constant light from em_fdfd_ez for {_LIT_STEPS} steps of 1 ps, carriers every step and '
                     f'(cpu) every {_LIT_WINDOW} with a cut last window: holes = photons absorbed since the start '
                     f'({_LIT_TOLERANCE:g}; the light of one step missing: {1.0 / _LIT_STEPS:g}). Tolerances reasoned, '
                     'uncalibrated.'),
        specs=_bar_specs, check=_check_bar),
    SelfTestCase(
        name='semiconductor_self_heating_transient_validation',
        label='Self-heating in time: accepted and refused models',
        description=('Validation only: the transient bar and the same with a Schottky contact have no error; a second '
                     'reader of the transient heat, transfers more frequent than the heat steps and non-local '
                     'tunnelling with the coupled temperature each give their error.'),
        specs=no_runs, check=_check_validation),
)
