"""Self-tests of the lattice temperature in drift_diffusion: the temperature laws against hand values, the equations
with a local temperature (host systems, no model run: Jacobian, uniform and open-circuit equilibrium, energy balance),
the self-heating coupling pair on a resistor and a pn diode against closed forms, thermal runaway and the refusals.
Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, EPS0, K_B
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)
from .selftests import DRIFT_DIFFUSION_TYPE_NAME, _PHYSICS, _RUN, _rectangle
from .selftests_statistics import (_SILICON, _dense, _difference_error, _label, _test_state, _test_system,
                                   _triangle_test_system)

# = coupling.definitions_semiconductor names (not imported)
_DISSIPATION, _TEMPERATURE = 'semiconductor_heat_dissipation', 'heat_semiconductor_temperature'
_HEAT = 'heat'
_KELVIN_VOLT = K_B / ELEMENTARY_CHARGE   # k / q [V/K]
_T0 = 300.0
_LAWS = {'varshni_a': 4.73e-4, 'varshni_b': 636.0, 'mobility_n_exponent': 2.4, 'mobility_p_exponent': 2.2}
_MOBILITY_N, _MOBILITY_P = 0.135, 0.048
_MATERIAL = {**_SILICON, **_LAWS, 'mobility_n': _MOBILITY_N, 'mobility_p': _MOBILITY_P, 'eps_dc': 11.7,
             'lifetime': 1e-6, 'k': 148.0}


# ---- semiconductor_temperature_laws ----
# Hand values, silicon at 400 K: T^2 / (T + 636) - 300^2 / 936 = 154.4402 - 96.1538 = 58.2863 K, E_g shift -27.5694 meV;
# n_i ratio (4/3)^1.5 exp(5.83470) = 526.48; mobility (4/3)^-2.4 / -2.2
_HAND_SHIFT, _HAND_DENSITY = -0.0275694238, 526.482509
_HAND_MOBILITY = (0.501356941, 0.531049225)


def _check_laws(_results_by_name):
    """thermal_models functions at 300 / 400 K against _HAND_*; N_c, N_v, E_g give the same n_i ratio as the
    intrinsic-density law; half of the gap shift on the affinity; unset coefficients raise."""
    from .thermal_models import (check_law_values, intrinsic_density_ratio, mobility_ratio, reciprocal_log_mean,
                                 scaled_band_values, varshni_shift)
    checks = SubChecks()
    a, b, gap = _LAWS['varshni_a'], _LAWS['varshni_b'], _SILICON['band_gap']
    checks.add_error('unchanged_at_300_K', abs(varshni_shift(_T0, a, b)) + abs(intrinsic_density_ratio(_T0, gap, a, b)
                                                                              - 1.0), 1e-12)
    checks.add_relative('gap_shift_400_K', varshni_shift(400.0, a, b), _HAND_SHIFT, 1e-7)
    checks.add_relative('n_i_ratio_400_K', intrinsic_density_ratio(400.0, gap, a, b), _HAND_DENSITY, 1e-7)
    inside = np.ones(1, dtype=bool)
    for name, exponent, expected in zip('np', (2.4, 2.2), _HAND_MOBILITY):
        checks.add_relative(f'mobility_{name}_ratio_400_K', mobility_ratio(400.0, exponent, inside)[0], expected, 1e-7)
    values = {name: np.full(1, value) for name, value in {**_SILICON, **_LAWS}.items()}
    scaled = scaled_band_values(values, inside, 400.0)

    def from_bands(entry, temperature):
        return float(np.sqrt(entry['dos_conduction'] * entry['dos_valence'])[0]
                     * math.exp(-entry['band_gap'][0] / (2.0 * _KELVIN_VOLT * temperature)))
    checks.add_relative('n_i_of_band_edges', from_bands(scaled, 400.0) / from_bands(values, _T0), _HAND_DENSITY, 1e-6)
    checks.add_relative('affinity_half_shift', scaled['electron_affinity'][0] - values['electron_affinity'][0],
                        -0.5 * _HAND_SHIFT, 1e-7)
    checks.add_relative('reciprocal_log_mean', float(reciprocal_log_mean(300.0, 400.0)), math.log(4.0 / 3.0) / 100.0,
                        1e-12)
    for name in _LAWS:
        missing = {key: value for key, value in values.items() if key != name}
        checks.add_raises(f'missing_{name}', lambda: check_law_values(missing, inside, _label))
    return checks.result()


# ---- semiconductor_local_temperature ----
def _jacobian_materials(count, left):
    """Materials of the _test_system / _triangle_test_system heterojunction with the temperature law coefficients."""
    materials = {name: np.full(count, value) for name, value in {**_SILICON, **_LAWS}.items()}
    materials.update({name: np.full(count, 11.7) for name in ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz')})
    materials.update(
        mobility_n=np.where(left, 0.135, 0.08), mobility_p=np.where(left, 0.048, 0.03),
        lifetime_n=np.full(count, 1e-8), lifetime_p=np.full(count, 2e-8),
        radiative_recombination=np.full(count, 1.1e-20), electron_affinity=np.where(left, 4.05, 3.90),
        band_gap=np.where(left, 1.124, 1.30), dos_conduction=np.where(left, 2.86e25, 1.5e25))
    return materials


def _add_jacobian_errors(errors):
    """Coupled Jacobian against central differences with a temperature varying by 150 K over the sites."""
    from .carrier_models import BAND_EDGES, FERMI_DIRAC, CarrierModels
    from .drift_diffusion import COMPONENTS
    fermi = CarrierModels(FERMI_DIRAC, True, BAND_EDGES)
    systems = {
        'fermi_dirac_cells': _test_system(fermi, mobility=True, field_generation=True),
        'boltzmann_cells': _test_system(CarrierModels(), trap_tunneling=True, rows=2),
        'fermi_dirac_triangles': _triangle_test_system(fermi, mobility=True),
        'boltzmann_triangles': _triangle_test_system(CarrierModels())}
    for name, system in systems.items():
        if 'triangles' in name:
            position = system.mesh.centroids()[:, 0]
            left = position < 3e-9
        else:
            position = np.arange(system.n_cells, dtype=np.float64)
            left = position < system.n_cells // 2
        position = position / np.max(position)
        system.temperature_laws = True
        system.lattice_temperature = _T0 + 150.0 * position + 20.0 * np.sin(9.0 * position)
        system.set_inputs(_jacobian_materials(position.size, left), np.full(position.size, 1e26), _KELVIN_VOLT * _T0)
        state = _test_state(system)
        generation, pinned = system.generation / system.scale, system.pinned.ravel()
        _, values = system._coupled_system(state, generation)

        def residual(flat, system=system, generation=generation):
            return system._coupled_system(flat.reshape(-1, COMPONENTS), generation, jacobian=False)[0].ravel()
        errors[f'jacobian_{name}'], _ = _difference_error(
            _dense(system, values, system.newton_layout, COMPONENTS, pinned), residual, state, pinned,
            np.tile([False, True, True], system.n_cells))


_LINE_HEIGHT = 1e-6   # m


def _line_system(cells, width, donors, acceptors, voltages, scaling_temperature, temperature=None):
    """Solved 1D tensor system of silicon with the temperature laws, end cells held as ohmic contacts at `voltages`."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .carrier_models import CarrierModels
    from .drift_diffusion import DriftDiffusionSystem
    system = DriftDiffusionSystem(np.full(cells, width), np.full(1, _LINE_HEIGHT), label=_label,
                                  linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    system.set_carrier_models(CarrierModels())
    system.temperature_laws, system.absolute_bands = True, True
    system.lattice_temperature = temperature
    system.add_doping(donors, acceptors)
    for name, cell, voltage in (('left', 0, voltages[0]), ('right', cells - 1, voltages[1])):
        mask = np.zeros(cells, dtype=bool)
        mask[cell] = True
        system.add_contact(name, mask, voltage)
    materials = {name: np.full(cells, value) for name, value in {**_SILICON, **_LAWS}.items()}
    materials.update({name: np.full(cells, value) for name, value in {
        'eps_dc_xx': 11.7, 'eps_dc_yy': 11.7, 'mobility_n': _MOBILITY_N, 'mobility_p': _MOBILITY_P,
        'lifetime_n': 1e-8, 'lifetime_p': 1e-8, 'radiative_recombination': 1.1e-20}.items()})
    system.set_inputs(materials, np.zeros(cells), _KELVIN_VOLT * scaling_temperature)
    system.solve()
    return system


def _add_junction_checks(checks):
    """pn junction (60 x 10 nm, 1e23 | 1e23): zero current at 0 V at a uniform 400 K; the same solution from the setting
    (V_T of 400 K) and from the local array on the 300 K scaling; heat (+ escaping light) = sum(I V), T 300-400 K."""
    cells = 60
    n_side = np.where(np.arange(cells) >= cells // 2, 1e23, 0.0)
    hot = np.full(cells, 400.0)

    def junction(voltage, scaling, temperature=None):
        return _line_system(cells, 1e-8, n_side, 1e23 - n_side, (voltage, 0.0), scaling, temperature)
    unit = abs(sum(junction(_KELVIN_VOLT * 400.0, 400.0).contact_currents(0)))   # the current of one V_T of bias
    for name, system in (('setting', junction(0.0, 400.0)), ('local', junction(0.0, _T0, hot))):
        checks.add_error(f'equilibrium_current_{name}_400_K', abs(sum(system.contact_currents(0))) / unit, 1e-3)
    uniform, local = junction(0.3, 400.0), junction(0.3, _T0, hot)
    checks.add_relative('uniform_array_is_the_setting', sum(local.contact_currents(0)),
                        sum(uniform.contact_currents(0)), 1e-6)
    checks.add_error('uniform_array_potential', float(np.max(np.abs(local.site_outputs()['V']
                                                                    - uniform.site_outputs()['V']))), 1e-8)
    graded = junction(0.4, _T0, np.linspace(300.0, 400.0, cells))
    delivered, _ = graded.terminal_power()
    for name, options in (('heat', {}), ('peltier', {'peltier': True}), ('light', {'radiative_escape': 0.5})):
        heat, light = graded.heat_power(**options)
        checks.add_relative(f'{name}_balance', float(np.sum(heat)) + light, delivered, 1e-6)


def _add_seebeck_checks(checks):
    """n-type bar (100 x 20 nm, 1e23), T 300 -> 400 K: no current at the thermoelectric voltage V_hot - V_cold = (k / q)
    [T (1 - eta)] between the ends, eta = ln(N_D / N_c(T)) (the integral of (k / q)(5/2 - eta) dT with N_c ~ T^1.5),
    and -V / R when shorted, R the series resistance of the half cells."""
    cells, width, donors = 100, 2e-8, 1e23
    temperature = np.linspace(300.0, 400.0, cells)

    def level(value):
        eta = math.log(donors / (_SILICON['dos_conduction'] * (value / _T0) ** 1.5))
        return _KELVIN_VOLT * value * (1.0 - eta)
    voltage = level(400.0) - level(300.0)   # ~ +71 mV: the hot end of n-type material is positive
    resistivity = (temperature / _T0) ** 2.4 / (ELEMENTARY_CHARGE * _MOBILITY_N * donors)
    resistance = width * (np.sum(resistivity) - 0.5 * (resistivity[0] + resistivity[-1])) / _LINE_HEIGHT
    short = voltage / resistance
    profile = np.full(cells, donors)

    def current(hot_voltage):
        system = _line_system(cells, width, profile, 0.0 * profile, (0.0, hot_voltage), _T0, temperature)
        return sum(system.contact_currents(1))
    checks.add_error('open_circuit_current', abs(current(voltage)) / short, 1e-3, voltage=voltage)
    checks.add_relative('short_circuit_current', current(0.0), -short, 5e-3)


def _check_local_temperature(_results_by_name):
    """Jacobian (_add_jacobian_errors), junction at a uniform and a graded temperature, thermopower of a bar."""
    checks, errors = SubChecks(), {}
    _add_jacobian_errors(errors)
    for name, error in errors.items():
        checks.add_error(name, error, 1e-5)
    _add_junction_checks(checks)
    _add_seebeck_checks(checks)
    return checks.result()


# ---- coupled strips (heat + drift_diffusion, 2 cells high, cpu) ----
def _self_heating_strip(title, cells, cell, regions, doping, voltage, heat_features, coupled=True):
    """Silicon strip of `cells` x 2 cells with one-cell contacts 'left' (voltage) and 'right' (0 V); coupled: heat with
    heat_features and the self-heating pair, else drift_diffusion alone at 300 K. temperature_laws on in both."""
    height, length = 2 * cell, cells * cell
    scalars = {'I_left': 'current_left', 'P_heat': 'dissipated_power', 'P_electric': 'terminal_power',
               'T_max': 'lattice_temperature_max'}
    physics = [PhysicsSpec(_PHYSICS, DRIFT_DIFFUSION_TYPE_NAME, settings={
        'temperature': _T0, 'temperature_laws': True, 'max_iterations': 100},
        features=[*doping, FeatureSpec('left', 'ohmic_contact', ['left'], {'voltage': voltage}),
                  FeatureSpec('right', 'ohmic_contact', ['right'], {'voltage': 0.0})])]
    couplings = []
    if coupled:
        physics.append(PhysicsSpec(_HEAT, 'heat', settings={'T0': _T0}, features=list(heat_features)))
        couplings = [CouplingSpec('dissipation', _DISSIPATION, _PHYSICS, _HEAT),
                     CouplingSpec('temperature', _TEMPERATURE, _HEAT, _PHYSICS)]
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=length, size_y=height),
        geometry=[*regions, _rectangle('left', 0.0, cell, height), _rectangle('right', length - cell, length, height)],
        materials=[MaterialSpec('silicon', properties=dict(_MATERIAL), selection=['all'])],
        physics=physics, couplings=couplings,
        mesh=MeshSpec(mode='uniform', dx=cell),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY, settings={'tolerance': 1e-6, 'max_iterations': 60} if coupled else {}),
        derived_values=[DerivedValueSpec(name, f'{_PHYSICS}_{scalar}', [], GLOBAL_DERIVED_OPERATION)
                        for name, scalar in scalars.items()])


def _derived(results):
    return {name: float(value) for name, value in results.summary()['derived'].items()}


# ---- semiconductor_self_heating_resistor ----
# n-type bar, N_D 1e23, contacts held at 300 K, 5 V. With both ends at T0 and constant k (Kohlrausch): at the potential
# v from the middle, int_T0^T k / sigma dT' = (V^2 / 4 - v^2) / 2, sigma = sigma_0 (T / T0)^-alpha, so
#   (T / T0)^(alpha + 1) = 1 + (alpha + 1) sigma_0 (V^2 / 4 - v^2) / (2 k T0)   and   J L = int sigma(T(v)) dv.
# The thermoelectric terms (Seebeck voltage, Thomson heat) are odd about the middle: second order, ~1e-4.
_BAR_CELLS, _BAR_CELL, _BAR_DONORS, _BAR_VOLTAGE = 201, 5e-8, 1e23, 5.0
_BAR_LENGTH = (_BAR_CELLS - 1) * _BAR_CELL   # m, between the contact cell centres


def _resistor_spec():
    held = [FeatureSpec('ends', 'fixed_temperature_domain', ['left', 'right'], {'temperature': _T0})]
    return _self_heating_strip('Self-test: self-heated silicon resistor', _BAR_CELLS, _BAR_CELL, [],
                               [FeatureSpec('doping', 'doping', ['all'], {'donors': _BAR_DONORS})], _BAR_VOLTAGE, held)


def _resistor_reference():
    """(current [A/m], the same without self-heating, highest temperature [K]) of the closed form above."""
    from scipy.integrate import quad
    alpha, sigma = _LAWS['mobility_n_exponent'], ELEMENTARY_CHARGE * _MOBILITY_N * _BAR_DONORS

    def temperature(potential):
        drive = 0.5 * (0.25 * _BAR_VOLTAGE ** 2 - potential ** 2)
        return _T0 * (1.0 + (alpha + 1.0) * sigma * drive / (_MATERIAL['k'] * _T0)) ** (1.0 / (alpha + 1.0))
    integral = quad(lambda potential: sigma * (temperature(potential) / _T0) ** -alpha, -0.5 * _BAR_VOLTAGE,
                    0.5 * _BAR_VOLTAGE, epsrel=1e-10)[0]
    scale = 2.0 * _BAR_CELL / _BAR_LENGTH
    return integral * scale, sigma * _BAR_VOLTAGE * scale, temperature(0.0)


def _check_resistor(results_by_name):
    """Current, its drop below the isothermal one, highest temperature (_resistor_reference) and heat = I V."""
    values = _derived(results_by_name[_RUN])
    current, isothermal, hottest = _resistor_reference()
    checks = SubChecks()
    checks.add_relative('current', values['I_left'], current, 5e-3)
    checks.add_relative('current_drop', 1.0 - values['I_left'] / isothermal, 1.0 - current / isothermal, 4e-2)
    checks.add_relative('temperature_rise', values['T_max'] - _T0, hottest - _T0, 2.5e-2)
    checks.add_relative('heat_is_I_V', values['P_heat'], values['I_left'] * _BAR_VOLTAGE, 1e-5)
    checks.add_relative('terminal_power', values['P_electric'], values['I_left'] * _BAR_VOLTAGE, 1e-5)
    return checks.result()


# ---- semiconductor_self_heating_diode ----
# Abrupt pn diode 1e23 | 1e23 (1 um each, 10 nm cells) at 0.65 V, cooled by convection h on the p end only: silicon's
# own resistance is ~1e-3 K here, so T is uniform. Low injection, bases short against the diffusion lengths (~60 um):
#   J(T) = q n_i^2(T) (exp(V / V_T) - 1) V_T (mu_n(T) + mu_p(T)) / (N W(T)),   W = 1 um - half a cell - x_d(T),
# and T = 300 K + J(T) V / h. h = 12.4 kW/(m^2 K) puts the root at 305 K (J +46 %); at h / 5 there is none.
_DIODE_CELLS, _DIODE_CELL, _DIODE_DOPING, _DIODE_VOLTAGE = 200, 1e-8, 1e23, 0.65
_DIODE_COOLING = 12.4e3   # W/(m^2 K)


def _diode_spec(cooling, coupled=True):
    height, length = 2 * _DIODE_CELL, _DIODE_CELLS * _DIODE_CELL
    middle = 0.5 * length
    return _self_heating_strip(
        'Self-test: self-heated pn diode', _DIODE_CELLS, _DIODE_CELL,
        [_rectangle('p_side', 0.0, middle, height), _rectangle('n_side', middle, length, height)],
        [FeatureSpec('p_doping', 'doping', ['p_side'], {'acceptors': _DIODE_DOPING}),
         FeatureSpec('n_doping', 'doping', ['n_side'], {'donors': _DIODE_DOPING})], _DIODE_VOLTAGE,
        [FeatureSpec('cooling', 'convection', ['x_lo'], {'h': cooling, 'T_ext': _T0})], coupled=coupled)


def _diode_specs():
    return {'isothermal': _diode_spec(_DIODE_COOLING, coupled=False), 'self_heated': _diode_spec(_DIODE_COOLING)}


def _diode_current(temperature):
    """J(T) [A/m^2] of the comment above, the temperature laws written out."""
    ratio, thermal_voltage = temperature / _T0, _KELVIN_VOLT * temperature
    a, b, gap = _LAWS['varshni_a'], _LAWS['varshni_b'], _SILICON['band_gap']
    gap_here = gap - a * (temperature ** 2 / (temperature + b) - _T0 ** 2 / (_T0 + b))
    density = _SILICON['n_intrinsic'] * ratio ** 1.5 * math.exp(
        (gap / _T0 - gap_here / temperature) / (2.0 * _KELVIN_VOLT))
    barrier = 2.0 * thermal_voltage * math.log(_DIODE_DOPING / density) - _DIODE_VOLTAGE
    depletion = math.sqrt(EPS0 * _MATERIAL['eps_dc'] * barrier / (ELEMENTARY_CHARGE * _DIODE_DOPING))   # one side
    base = (0.5 * _DIODE_CELLS - 0.5) * _DIODE_CELL - depletion
    mobility = _MOBILITY_N * ratio ** -2.4 + _MOBILITY_P * ratio ** -2.2
    return (ELEMENTARY_CHARGE * density ** 2 * math.expm1(_DIODE_VOLTAGE / thermal_voltage) * thermal_voltage * mobility
            / (_DIODE_DOPING * base))


def _failure_message(spec) -> str:
    """Message of the BuildFailed / StudyFailed event of a run of spec ('' when it completes)."""
    from ...model.study import BuildFailed, RunControl, StudyFailed, run_study
    messages = []

    def emit(event):
        if isinstance(event, (BuildFailed, StudyFailed)):
            messages.append(event.message)
    session = run_study(spec, emit, RunControl(live_results=False, keep_solutions=False))
    if session is not None:
        session.close()
    return messages[0] if messages else ''


def _check_diode(results_by_name):
    """The isothermal current, the gain by self-heating against J(T) / J(300 K) at the solved temperature, the rise
    against the root of the closed form and against P / (h H), heat = I V in both runs; the model at h / 5 must stop
    with the thermal-runaway error."""
    from scipy.optimize import brentq
    cold, hot = (_derived(results_by_name[name]) for name in ('isothermal', 'self_heated'))
    height = 2 * _DIODE_CELL
    checks = SubChecks()
    checks.add_relative('isothermal_current', cold['I_left'], _diode_current(_T0) * height, 0.05)
    checks.add_relative('current_gain', hot['I_left'] / cold['I_left'], _diode_current(hot['T_max'])
                        / _diode_current(_T0), 1e-2)
    root = brentq(lambda rise: _diode_current(_T0 + rise) * _DIODE_VOLTAGE / _DIODE_COOLING - rise, 0.0, 8.0)
    checks.add_relative('temperature_rise', hot['T_max'] - _T0, root, 0.15)
    checks.add_relative('cooling_balance', (hot['T_max'] - _T0) * _DIODE_COOLING * height, hot['P_heat'], 3e-3)
    for name, values in (('isothermal', cold), ('self_heated', hot)):
        checks.add_relative(f'{name}_heat_is_I_V', values['P_heat'], values['I_left'] * _DIODE_VOLTAGE, 1e-4)
    message = _failure_message(_diode_spec(0.2 * _DIODE_COOLING))
    checks.add('runaway_stops_the_run', 'thermal runaway' in message, message=message)
    return checks.result()


# ---- semiconductor_self_heating_validation ----
def _changed(change):
    spec = _resistor_spec()
    change(spec, spec.physics_by_name(_PHYSICS), spec.materials[0].properties)
    return spec


def _refusals():
    """{case: (spec, text of its expected error)}."""
    def laws_off(spec, physics, properties):
        physics.settings['temperature_laws'] = False

    def no_varshni(spec, physics, properties):
        del properties['varshni_a']

    def no_densities(spec, physics, properties):
        del properties['dos_conduction']

    def law_twice(spec, physics, properties):
        properties['mobility_n'] = f'0.135 * (300 / {_HEAT}_T)**2.4'

    def transient(spec, physics, properties):
        physics.settings['time_stepping'] = 'transient'
    return {'laws_off': (_changed(laws_off), 'temperature_laws is off'),
            'no_varshni': (_changed(no_varshni), 'sets no varshni_a'),
            'no_densities': (_changed(no_densities), 'sets no dos_conduction'),
            'law_twice': (_changed(law_twice), 'scales it again'),
            'transient': (_changed(transient), "'quasi_static'")}


def _check_refusals(_results_by_name):
    """No validation error of the resistor model, the expected one of each _refusals entry."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    registry, checks = get_registry(), SubChecks()

    def errors(spec):
        return [issue.message for issue in validate(spec, registry) if issue.level == 'error']
    accepted = errors(_resistor_spec())
    checks.add('resistor_accepted', not accepted, messages=accepted)
    for name, (spec, text) in _refusals().items():
        messages = errors(spec)
        checks.add(name, any(text in message for message in messages), messages=messages)
    return checks.result()


SELF_HEATING_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_temperature_laws',
        label='Drift-diffusion: temperature laws of the material values',
        description=('thermal_models for silicon from 300 to 400 K against hand values: Varshni shift -27.569 meV (a '
                     '4.73e-4 eV/K, b 636 K), n_i(400) / n_i(300) = (4/3)^1.5 exp(E_g(300) / 2 k 300 - E_g(400) / 2 k '
                     '400) = 526.48, also from the scaled N_c, N_v and gap, mobility (4/3)^-2.4 / -2.2, half of the '
                     'gap shift on the affinity (1e-7 relative, 1e-6 for the band route); every unset coefficient '
                     'raises.'),
        specs=no_runs, check=_check_laws),
    SelfTestCase(
        name='semiconductor_local_temperature',
        label='Drift-diffusion: equations with a local lattice temperature',
        description=('Host systems without a model run. Jacobian against central differences with T varying by 150 K '
                     '(cells and triangles, Fermi-Dirac and Boltzmann; 1e-5). pn junction: zero current at 0 V and 400 '
                     'K (1e-3 of the current at one V_T), the uniform 400 K array on the 300 K scaling equals the 400 '
                     'K setting (1e-6), heat + escaping light = sum(I V) with T 300-400 K along it (1e-6). n-type bar '
                     'with T 300-400 K: no current at the thermoelectric voltage (k / q) [T (1 - ln(N_D / N_c(T)))] '
                     'between the ends (1e-3 of the shorted current), -V / R when shorted (5e-3). Tolerances reasoned, '
                     'uncalibrated.'),
        specs=no_runs, check=_check_local_temperature),
    SelfTestCase(
        name='semiconductor_self_heating_resistor',
        label='Self-heating: silicon resistor with cooled ends',
        description=('heat and drift_diffusion coupled both ways on an n-type bar (10 um, N_D 1e23, 5 V, ends at 300 '
                     'K, mobility ~ T^-2.4, 201 x 2 cells): current against J L = int sigma(T(v)) dv with (T / T0)^3.4 '
                     '= 1 + 3.4 sigma_0 (V^2 / 4 - v^2) / (2 k T0) (5e-3; its drop below the isothermal value 4e-2; '
                     'the heat problem ends at the contact faces, the carrier one at their centres: 1 % in length), '
                     'peak temperature rise ~39 K (2.5e-2), heat = I V (1e-5). Tolerances reasoned, uncalibrated.'),
        specs=lambda: {_RUN: _resistor_spec()}, check=_check_resistor),
    SelfTestCase(
        name='semiconductor_self_heating_diode',
        label='Self-heating: forward-biased pn diode and thermal runaway',
        description=('Abrupt pn diode (1e23 | 1e23, 2 um, 0.65 V) cooled by convection at one end, with and without '
                     'the self-heating pair: isothermal current against the short-base diode law (5 %, '
                     'abrupt depletion edges), the current gain (~1.46) against that law at the solved temperature '
                     '(1e-2), the rise against the root of T = 300 K + J(T) V / h (~5 K, 15 %: the loop amplifies an '
                     'error of the law by ~1.6) and against P / (h H) (3e-3), heat = I V, junction included (1e-4); a '
                     'fifth of the cooling has no steady state and must stop with the runaway error. Tolerances '
                     'reasoned, uncalibrated.'),
        specs=_diode_specs, check=_check_diode),
    SelfTestCase(
        name='semiconductor_self_heating_validation',
        label='Self-heating: refused models',
        description=('Validation only: the resistor model has no error; the coupled temperature with temperature_laws '
                     'off, without a Varshni coefficient or a density of states, with a mobility that already is an '
                     'expression of heat_T, and with time_stepping transient each give their error.'),
        specs=no_runs, check=_check_refusals),
)
