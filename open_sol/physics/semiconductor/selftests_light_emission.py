"""Self-tests of light_emission (light_emission.LightEmission) on host 1D systems (no model run, cpu, seconds): gain
tables and mode profiles, the Jacobian with the photon row and column against differences, a double-heterostructure
diode with a uniform active layer as LED, amplifier and laser against its carrier and photon balance, its power balance,
its small signal and an external circuit; the quantum-well tables; the feature, results and refusals once through the
model layer. Registered by definition._selftest_cases."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import C0, ELEMENTARY_CHARGE, PLANCK
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import DerivedValueSpec, FeatureSpec, StudySpec
from .selftests import _PHYSICS, _rectangle, _strip_model
from .selftests_circuit import _connect, _currents
from .selftests_small_signal import _HEIGHT, _VT, _system
from .selftests_statistics import _dense, _difference_error, _test_state, _test_system
from .selftests_transient import _contacts

_WAVELENGTH = 1.55e-6
_PHOTON = PLANCK * C0 / (_WAVELENGTH * ELEMENTARY_CHARGE)   # eV
# the diode: p cladding | undoped active layer | n cladding, 60 cells of 10 nm, mobility 0.01 m^2/(V s)
_CELLS, _DX, _FIRST, _LAST = 60, 10e-9, 25, 35
_DOPING, _MOBILITY, _LIFETIME = 5e24, 0.01, 1e-3
_COEFFICIENT = 1e-16                                        # radiative coefficient of the active layer [m^3/s]
_GAIN_SLOPE, _TRANSPARENCY, _CONFINEMENT = 1.5e5, 2e24, 0.1
_LENGTH, _INTERNAL_LOSS, _REFLECTIVITY, _SHARE = 3e-4, 1000.0, 0.32, 1e-4
_BARRIER = 0.15                                             # [eV] step of each band at the claddings


def _loss():
    """(alpha, alpha_m) [1/m] of the laser."""
    mirror = -math.log(_REFLECTIVITY) / _LENGTH
    return _INTERNAL_LOSS + mirror, mirror


def _threshold():
    """(N_th [1/m^3], quasi-Fermi separation [V] there) of the laser: Gamma g_0 ln(N / N_tr) = alpha, n p = N^2."""
    density = _TRANSPARENCY * math.exp(_loss()[0] / (_CONFINEMENT * _GAIN_SLOPE))
    return density, _PHOTON + 2.0 * _VT * math.log(density / _TRANSPARENCY)


def _light(mode, cells, mask, **changes):
    from .light_emission import AMPLIFIER, LASER, LED, LightEmission, LogarithmicGain
    options, wavelength = {'length': _LENGTH}, changes.pop('wavelength', _WAVELENGTH)
    if mode != LED:
        options.update(gain=LogarithmicGain(_GAIN_SLOPE, _TRANSPARENCY), group_index=3.8,
                       internal_loss=_INTERNAL_LOSS, confinement=_CONFINEMENT)
    if mode == LASER:
        options.update(reflectivities=(_REFLECTIVITY, _REFLECTIVITY), spontaneous_factor=_SHARE)
    elif mode == AMPLIFIER:
        options['power'] = 0.0
    options.update(changes)
    return LightEmission('light self-test', mode, np.broadcast_to(mask, cells), wavelength, **options)


def _diode(mode, voltage=0.0, **changes):
    """The diode with a light emission of `mode`, contacts 'anode' (p, first cell) and 'cathode' (0 V), inputs set.
    Boltzmann statistics: n_i of the active layer puts its transparency at the photon energy, n_i of the claddings is
    exp(-_BARRIER / k T) of it."""
    active = (np.arange(_CELLS) >= _FIRST) & (np.arange(_CELLS) < _LAST)
    system, materials = _system(np.full(_CELLS, _DX), np.ones(_CELLS, dtype=bool), tolerance=1e-10)
    intrinsic = _TRANSPARENCY * math.exp(-0.5 * _PHOTON / _VT)
    materials.update(n_intrinsic=np.where(active, intrinsic, intrinsic * math.exp(-_BARRIER / _VT)),
                     mobility_n=np.full(_CELLS, _MOBILITY), mobility_p=np.full(_CELLS, _MOBILITY),
                     lifetime_n=np.full(_CELLS, _LIFETIME), lifetime_p=np.full(_CELLS, _LIFETIME),
                     radiative_recombination=np.where(active, _COEFFICIENT, 0.0))
    left = np.arange(_CELLS) < _FIRST
    system.add_doping(np.where(left | active, 0.0, _DOPING), np.where(left, _DOPING, 0.0))
    _contacts(system, _CELLS, ('anode', 'cathode'), (voltage, 0.0))
    system.light = _light(mode, _CELLS, active, **changes)
    system.set_inputs(materials, np.zeros(_CELLS), _VT)
    return system


def _solve(system, voltage=None):
    """(LightEmission.report, anode current of the whole length [A]) of a solve, first at a new anode voltage."""
    if voltage is not None:
        system.contact_voltages[0] = voltage
    system.solve()
    return system.light.report(system, system._state), _currents(system)[0] * _LENGTH


def _balance_error(system):
    """|heat + light - sum(I V)| / sum |I V|."""
    heat, light = system.heat_power()
    delivered = system.terminal_power()[0]
    return abs(float(np.sum(heat)) + light - delivered) / max(abs(delivered), abs(light))


# ---- laws and profiles ----
def _check_laws(results_by_name):
    """Gain and emission laws (values at the table points, derivatives against central differences inside and beyond the
    table, the transparency density), the Gaussian of mode_axis, the bordered solve against a dense one, the facet
    shares, and the refusals of LightEmission."""
    from .light_emission import (AMPLIFIER, LASER, LED, LinearGain, LogarithmicGain, PhotonBorder, TabulatedEmission,
                                 TabulatedGain, mode_axis)
    checks = SubChecks()
    densities = np.array([0.5, 1.0, 2.0, 3.0, 5.0]) * 1e24
    gains = 1.5e5 * np.log(densities / 1.7e24)
    table, emission = TabulatedGain(densities, gains), TabulatedEmission(densities, 1e-16 * densities ** 1.8)
    checks.add_error('gain_points', np.max(np.abs(table.evaluate(densities)[0] / gains - 1.0)), 1e-12)
    checks.add_error('emission_points', np.max(np.abs(
        emission.evaluate(densities)[0] / (1e-16 * densities ** -0.2) - 1.0)), 1e-12)
    zero = table.evaluate(np.array([table.transparency_density]))[0][0]
    checks.add_error('table_transparency', abs(zero) / 1.5e5, 1e-9)
    probes = np.array([0.1, 0.7, 1.4, 2.4, 4.0, 9.0]) * 1e24
    for name, law in (('logarithmic', LogarithmicGain(1.5e5, 2e24)), ('linear', LinearGain(5e-20, 2e24)),
                      ('table', table), ('emission', emission)):
        value, slope = law.evaluate(probes)
        difference = (law.evaluate(probes * (1.0 + 1e-6))[0] - law.evaluate(probes * (1.0 - 1e-6))[0]) / (2e-6 * probes)
        scale = np.maximum(np.abs(difference), 1e-3 * np.abs(value) / probes)   # B is constant below its first row
        checks.add_error(f'{name}_slope', np.max(np.abs(slope - difference) / scale), 1e-5)

    edges = np.linspace(-3e-6, 3e-6, 41)
    whole, half = mode_axis(edges, 0.2e-6, 1e-6, 1.0), mode_axis(edges[20:], 0.0, 1e-6, 2.0)
    checks.add_error('gaussian_integral', abs(float(np.sum(whole * np.diff(edges))) - 1.0), 1e-7)
    checks.add_error('mirrored_integral', abs(2.0 * float(np.sum(half * np.diff(edges[20:]))) - 1.0), 1e-12)
    peak = math.sqrt(2.0 / math.pi) / 1e-6 * math.exp(-2.0 * (0.05e-6 / 1e-6) ** 2)
    fine = mode_axis(np.array([0.0499e-6, 0.0501e-6]), 0.0, 1e-6, 1.0)[0]
    checks.add_relative('gaussian_value', fine, peak, 1e-6)

    matrix = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, -1.0], [0.5, 0.0, 2.0]])
    column, row, rhs = np.array([1.0, 0.0, 2.0]), np.array([-1.0, 0.5, 0.25]), np.array([1.0, 2.0, 3.0])
    border = PhotonBorder(row, np.linalg.solve(matrix, column), 0.7)
    change, sigma = border.correct(np.linalg.solve(matrix, rhs), 0.3)
    dense = np.linalg.solve(np.block([[matrix, column[:, None]], [row[None, :], np.array([[0.7]])]]),
                            np.append(rhs, -0.3))
    checks.add_error('bordered_solve', np.max(np.abs(np.append(change, sigma) - dense)), 1e-12)

    mask = np.ones(4, dtype=bool)
    left, right = _light(LASER, 4, mask, reflectivities=(0.3, 0.3)).facet_shares()
    checks.add_error('equal_facets', abs(left - right), 1e-12)
    checks.add_error('one_way_facet', abs(_light(LASER, 4, mask, reflectivities=(1.0, 0.1)).facet_shares()[1] - 1.0),
                     1e-12)
    for name, call in (
            ('closed_cavity', lambda: _light(LASER, 4, mask, reflectivities=(1.0, 1.0))),
            ('negative_power', lambda: _light(AMPLIFIER, 4, mask, power=-1.0)),
            ('no_gain_law', lambda: _light(AMPLIFIER, 4, mask, gain=None)),
            ('extraction_above_one', lambda: _light(LED, 4, mask, extraction=1.1)),
            ('falling_densities', lambda: TabulatedGain([2e24, 1e24], [1.0, 2.0])),
            ('zero_rate', lambda: TabulatedEmission([1e24, 2e24], [0.0, 1.0]))):
        checks.add_raises(name, call)
    return checks.result()


# ---- Jacobian ----
def _check_jacobian(results_by_name):
    """The coupled Jacobian of the 8-cell heterojunction of semiconductor_jacobian_statistics with every free cell
    active (spontaneous and stimulated rates as large as its transport terms) and the photon row, column and diagonal of
    the laser, against central differences."""
    from ...core.model_check import reported_elsewhere
    from .carrier_models import BAND_EDGES, FERMI_DIRAC, CarrierModels
    from .drift_diffusion import COMPONENTS
    from .light_emission import AMPLIFIER, LASER, LED, LogarithmicGain, TabulatedEmission, TabulatedGain
    checks = SubChecks()
    densities = np.array([3e22, 1e23, 2e23, 4e23])
    emission = TabulatedEmission(densities, 1e-7 * densities ** 1.9)   # B N ~ the drift-diffusion rates of 2 nm cells
    table, logarithmic = TabulatedGain(densities, [-1e5, 2e4, 8e4, 1.1e5]), LogarithmicGain(1.5e5, 1e23)
    fermi = CarrierModels(FERMI_DIRAC, True, BAND_EDGES)
    for name, mode, models, options in (
            ('led', LED, fermi, {'emission': emission}),
            ('amplifier', AMPLIFIER, fermi, {'gain': table}),
            ('laser', LASER, fermi, {'gain': table, 'emission': emission, 'spontaneous_factor': 1.0}),
            ('laser_boltzmann', LASER, CarrierModels(), {'gain': logarithmic, 'emission': emission,
                                                       'spontaneous_factor': 1.0})):
        system = _test_system(models)
        system.model_check = reported_elsewhere()   # the made-up gain laws miss the materials' transparency
        light = system.light = _light(mode, system.n_cells, np.ones(system.n_cells, dtype=bool), **options)
        light.prepare(system)
        if light.guided:
            light.photons = 1e11
        state = _test_state(system)
        generation = system.generation / system.scale
        pinned = system.pinned.ravel()
        carriers = np.tile([False, True, True], system.n_cells)
        _, values = system._coupled_system(state, generation)

        def coupled(flat):
            return system._coupled_system(flat.reshape(-1, COMPONENTS), generation, jacobian=False)[0].ravel()

        analytic = _dense(system, values, system.newton_layout, COMPONENTS, pinned)
        checks.add_error(f'{name}_carriers', _difference_error(analytic, coupled, state, pinned, carriers)[0], 1e-5)
        if not light.solved:
            continue
        _, row, column, diagonal = light.photon_system(state)
        photons = light.photons

        def balance(flat):
            return np.array([light.photon_residual(flat.reshape(-1, COMPONENTS))])

        checks.add_error(f'{name}_photon_row', _difference_error(row[None, :], balance, state, np.zeros(1, dtype=bool),
                                                                 carriers)[0], 1e-5)
        sides = []
        for factor in (1.0 + 1e-4, 1.0 - 1e-4):
            light.photons = photons * factor
            sides.append(np.append(coupled(state.ravel()), light.photon_residual(state)))
        light.photons = photons
        numeric = (sides[0] - sides[1]) / 2e-4
        numeric[:-1][pinned] = 0.0
        checks.add_error(f'{name}_photon_column', np.max(np.abs(numeric[:-1] - column)) / np.max(np.abs(column)), 1e-5)
        checks.add_relative(f'{name}_photon_diagonal', diagonal, numeric[-1], 1e-5)
    return checks.result()


# ---- the diode ----
def _check_led(results_by_name):
    """LED at 0.80 V: current against q L A B n_i^2 (e^(dF / k T) - 1) of the uniform active layer at its quasi-Fermi
    separation (leakage into the claddings ~4e-4, spread of dF over the layer), output = extraction x photon energy x
    rate, power balance, dP / dV of the small signal at 1 kHz against a DC difference."""
    from .light_emission import LED
    from .small_signal import SmallSignalAnalysis
    checks, extraction, voltage, dv = SubChecks(), 0.3, 0.80, 1e-4
    system = _diode(LED, voltage, extraction=extraction)
    report, current = _solve(system)
    area, intrinsic = (_LAST - _FIRST) * _DX * _HEIGHT, _TRANSPARENCY * math.exp(-0.5 * _PHOTON / _VT)
    expected = ELEMENTARY_CHARGE * _LENGTH * area * _COEFFICIENT * intrinsic ** 2 * math.expm1(
        report['quasi_fermi_separation'] / _VT)
    checks.add_relative('current', current, expected, 3e-3)
    checks.add_relative('quantum_efficiency', ELEMENTARY_CHARGE * report['spontaneous_rate'] / current, 1.0, 3e-3)
    checks.add_relative('output', report['output_power'], extraction * _PHOTON * ELEMENTARY_CHARGE
                        * report['spontaneous_rate'], 1e-12)
    checks.add_error('power_balance', _balance_error(system), 1e-5)
    checks.add_relative('light', system.heat_power()[1] * _LENGTH, report['output_power'], 1e-10)
    analysis = SmallSignalAnalysis(system, [1.0, 0.0], [])
    try:
        slope = analysis.solve(1e3).output_power
    finally:
        analysis.release()
    outputs = [_solve(system, voltage + change)[0]['output_power'] for change in (dv, -dv)]
    checks.add_relative('small_signal', slope.real, (outputs[0] - outputs[1]) / (2.0 * dv), 1e-3)
    checks.add_raises('dark_material', lambda: _diode_without_emission())
    return checks.result()


def _diode_without_emission():
    from .light_emission import LED
    system = _test_system(_boltzmann())
    system.radiative[:] = 0.0
    _light(LED, system.n_cells, np.ones(system.n_cells, dtype=bool)).prepare(system)


def _boltzmann():
    from .carrier_models import CarrierModels
    return CarrierModels()


def _check_amplifier(results_by_name):
    """The amplifier: at 0 V weak light is absorbed at Gamma g_0 and every pair collected (current -q / photon energy x
    the absorbed power, by the contact currents); biased, the gain of weak light is Gamma g_0 ln(N / N_tr) at N = n_i
    e^(dF / 2 k T), strong light saturates it; stimulated rate against modal gain x power; power balance."""
    from .light_emission import AMPLIFIER
    checks = SubChecks()
    system = _diode(AMPLIFIER, 0.0, power=1e-5)
    report, current = _solve(system)
    checks.add_relative('unpumped_absorption', report['modal_gain'], -_CONFINEMENT * _GAIN_SLOPE, 1e-3)
    absorbed = -report['modal_gain'] * report['mode_power'] * _LENGTH
    checks.add_relative('photocurrent', current, -absorbed / _PHOTON, 2e-3)
    voltage, gains = _threshold()[1] + 2e-3, []
    for power in (1e-7, 1e-2, 5e-2):
        system.light.set_power(power)
        report, current = _solve(system, voltage)
        gains.append(report['modal_gain'])
        checks.add_relative(f'stimulated_rate_{power:g}', report['stimulated_rate'] * _PHOTON * ELEMENTARY_CHARGE,
                            report['modal_gain'] * power * _LENGTH, 1e-9)
        checks.add_error(f'power_balance_{power:g}', _balance_error(system), 1e-5)
        if power == 1e-7:
            expected = _CONFINEMENT * _GAIN_SLOPE * (report['quasi_fermi_separation'] - _PHOTON) / (2.0 * _VT)
            checks.add_relative('small_signal_gain', report['modal_gain'], expected, 1e-6)
    checks.add('saturation', bool(gains[0] > 1.001 * gains[1] > 1.001 ** 2 * gains[2]), value=gains)
    return checks.result()


def _check_laser(results_by_name):
    """The laser swept through threshold: below it the photons are S / (alpha - G); above it the modal gain is clamped
    at alpha, dP / dI = (photon energy / q) alpha_m / alpha, and the line through both points meets P = 0 at q L A B
    N_th^2; output = power through the mirrors, power balance; dP / dV and dP / dI of the small signal at 1 kHz; no
    transient; a sweep back below threshold returns to the first state."""
    from .light_emission import LASER
    from .small_signal import SmallSignalAnalysis
    checks = SubChecks()
    alpha, mirror = _loss()
    threshold_density, threshold = _threshold()
    system = _diode(LASER)
    area = (_LAST - _FIRST) * _DX * _HEIGHT
    points = {}
    for name, offset in (('below', -0.02), ('low', 0.015), ('high', 0.030)):
        report, current = points[name] = _solve(system, threshold + offset)
        checks.add_error(f'power_balance_{name}', _balance_error(system), 1e-5)
        checks.add_relative(f'light_{name}', system.heat_power()[1] * _LENGTH,
                            report['output_power'] + report['spontaneous_power'], 1e-6)
    report = points['below'][0]
    # S = beta A <B n p> / v_g; report: N uniform to the spread of dF
    source = _SHARE * area * _COEFFICIENT * report['density_mean'] ** 2 / system.light.group_velocity
    checks.add_relative('photons_below', report['photons_per_length'], source / (alpha - report['modal_gain']), 1e-3)
    for name in ('low', 'high'):
        checks.add_relative(f'clamped_gain_{name}', points[name][0]['modal_gain'], alpha, 1e-3)
    (low, low_current), (high, high_current) = points['low'], points['high']
    slope = (high['output_power'] - low['output_power']) / (high_current - low_current)
    checks.add_relative('slope', slope, _PHOTON * mirror / alpha, 0.01)
    expected = ELEMENTARY_CHARGE * _LENGTH * area * _COEFFICIENT * threshold_density ** 2
    checks.add_relative('threshold_current', low_current - low['output_power'] / slope, expected, 0.03)
    checks.add_error('facets', abs(high['output_power_left'] + high['output_power_right'] - high['output_power'])
                     / high['output_power'], 1e-12)

    analysis = SmallSignalAnalysis(system, [1.0, 0.0], [])
    try:
        point = analysis.solve(1e3)
    finally:
        analysis.release()
    checks.add_relative('small_signal_slope', (point.output_power / (point.contact_currents[0] * _LENGTH)).real,
                        _PHOTON * mirror / alpha, 0.01)
    dv = 2e-5
    outputs = [_solve(system, threshold + 0.030 + change)[0]['output_power'] for change in (dv, -dv)]
    checks.add_relative('small_signal', point.output_power.real, (outputs[0] - outputs[1]) / (2.0 * dv), 1e-3)

    from .selftests_transient import _fixed_inputs, _integrator
    checks.add_raises('no_transient', lambda: _integrator(system, _fixed_inputs(system, (threshold, 0.0))))
    back = _solve(system, threshold - 0.02)[0]
    checks.add_relative('returns_below', back['photons_per_length'], report['photons_per_length'], 1e-6)
    return checks.result(threshold_voltage=threshold, threshold_current=expected, points={
        name: [current, values['output_power']] for name, (values, current) in points.items()})


def _check_laser_circuit(results_by_name):
    """The laser behind 50 ohm at 1.5 V, solved cold: Ohm's law, and its output against the slope and threshold of the
    photon and carrier balance at that current."""
    from .light_emission import LASER
    checks = SubChecks()
    alpha, mirror = _loss()
    system = _diode(LASER)
    _connect(system, 'V1 in 0 1.5\nR1 in a 50\nX1 a 0 anode', _LENGTH)
    report, current = _solve(system)
    checks.add_relative('ohm', current, (1.5 - system.contact_voltages[0]) / 50.0, 1e-5)
    area = (_LAST - _FIRST) * _DX * _HEIGHT
    threshold = ELEMENTARY_CHARGE * _LENGTH * area * _COEFFICIENT * _threshold()[0] ** 2
    checks.add_relative('output', report['output_power'], _PHOTON * mirror / alpha * (current - threshold), 0.02)
    checks.add_relative('clamped_gain', report['modal_gain'], alpha, 1e-3)
    return checks.result(current=current, output_power=report['output_power'])


# ---- quantum wells ----
def _check_wells(results_by_name):
    """quantum_well.device_table (quantum_well.selftests); its material and gain rows for a 7 nm InGaAs / InP well in
    a drift-diffusion layer with Fermi-Dirac statistics: transparent at the photon energy."""
    from ... import quantum_well as qw
    from ...core.model_check import reported_elsewhere
    from ...quantum_well.selftests import check_quantum_well_device
    from .carrier_models import FERMI_DIRAC, INTRINSIC_DENSITY, CarrierModels
    from .light_emission import AMPLIFIER, TabulatedGain
    checks = SubChecks()
    check_quantum_well_device(checks.add)
    wavelength = 1.5e-6   # above the transition energy of this well (about 0.8 eV)
    stack = qw.quantum_wells(qw.ingaasp(0.4672, 1.0), 7e-9, qw.indium_phosphide(), outer_thickness=12e-9)
    model = qw.GainModel(qw.solve_bands(stack), refractive_index=3.5, model_check=reported_elsewhere())
    material = qw.well_material(model, wavelength=wavelength)
    gains = model.gain_map(np.linspace(1.49e-6, 1.51e-6, 21), np.linspace(0.5e24, 5e24, 15))
    rows, _ = qw.gain_table(gains, wavelength)
    checks.add('steps_inside_the_barriers', bool(material.conduction_step > 0.0 and material.valence_step > 0.0),
               value=[material.conduction_step, material.valence_step])
    cells = 4
    system, materials = _system(np.full(cells, 5e-9), np.ones(cells, dtype=bool))
    system.set_carrier_models(CarrierModels(FERMI_DIRAC, False, INTRINSIC_DENSITY))
    materials.update({name: np.full(cells, getattr(material, name))
                      for name in ('n_intrinsic', 'dos_conduction', 'dos_valence')})
    system.add_doping(np.zeros(cells), np.zeros(cells))
    _contacts(system, cells)
    gain = TabulatedGain(*zip(*rows))
    checks.add_relative('table_transparency', gain.transparency_density, material.density, 0.02)
    gain.transparency_density = material.density   # the matched density itself, without the table's interpolation
    system.light = _light(AMPLIFIER, cells, np.ones(cells, dtype=bool), gain=gain, wavelength=wavelength)
    system.set_inputs(materials, np.zeros(cells), _VT)
    checks.add_error('transparent_at_the_photon_energy', abs(system.light.transparency_separation
                                                            - system.light.photon_energy), 1e-6)
    return checks.result(density=material.density, band_gap=material.band_gap)


# ---- model layer ----
_MODEL_CELLS, _MODEL_DX, _MODEL_ACTIVE = 40, 10e-9, (15, 25)
_MODEL_TRANSPARENCY, _MODEL_WAVELENGTH = 1e22, 1.735e-6   # silicon n_i 1e16 1/m^3: 2 k T ln(1e6) = 0.7143 eV
_MODEL_DOPING, _MODEL_VOLTAGE = 1e23, 0.765


def _model_spec(params, voltage=_MODEL_VOLTAGE, study=None, settings=None):
    """A p | undoped | n row (two cells high, contacts on the end cells) of one material whose middle emits light."""
    length, height = _MODEL_CELLS * _MODEL_DX, 2.0 * _MODEL_DX
    first, last = (cell * _MODEL_DX for cell in _MODEL_ACTIVE)
    spec = _strip_model(
        'Self-test: light emission', (length, height), _MODEL_DX,
        [_rectangle('p_side', 0.0, first, height), _rectangle('active', first, last, height),
         _rectangle('n_side', last, length, height), _rectangle('anode_pad', 0.0, _MODEL_DX, height),
         _rectangle('cathode_pad', length - _MODEL_DX, length, height)],
        [FeatureSpec('p_doping', 'doping', ['p_side'], {'acceptors': _MODEL_DOPING}),
         FeatureSpec('n_doping', 'doping', ['n_side'], {'donors': _MODEL_DOPING}),
         FeatureSpec('anode', 'ohmic_contact', ['anode_pad'], {'voltage': voltage}),
         FeatureSpec('cathode', 'ohmic_contact', ['cathode_pad'], {'voltage': 0.0}),
         FeatureSpec('light', 'light_emission', ['active'], {'wavelength': _MODEL_WAVELENGTH, **params})],
        extra_settings=settings)
    if study is not None:
        spec = replace(spec, study=study)
    spec.derived_values = [DerivedValueSpec('light_out', f'{_PHYSICS}_light_power_light', [], 'expression')]
    return replace(spec, solver_defaults=cpu_defaults())


def _emission_rows():
    """Spontaneous emission of B = 1e-14 m^3/s."""
    return [[density, 1e-14 * density ** 2] for density in (1e20, 1e22, 1e24)]


def _laser_params():
    return {'mode': 'laser', 'transparency_density': _MODEL_TRANSPARENCY, 'gain_slope': _GAIN_SLOPE,
            'length': _LENGTH, 'internal_loss': _INTERNAL_LOSS, 'reflectivity_left': _REFLECTIVITY,
            'reflectivity_right': _REFLECTIVITY, 'spontaneous_table': _emission_rows(), 'mode_y': 1e-8,
            'mode_x': 0.5 * _MODEL_CELLS * _MODEL_DX, 'mode_width_x': 4e-7, 'confinement': _CONFINEMENT}


def _model_specs():
    return {'led': _model_spec({'spontaneous_table': _emission_rows(), 'extraction_efficiency': 0.25}, 0.7),
            'laser': _model_spec(_laser_params())}


def _check_model(results_by_name):
    """LED and laser through the model layer: output = extraction x photon energy x spontaneous rate, injected current =
    length x contact current, quantum efficiency between 0 and 1; the laser above threshold (gain at the cavity loss,
    mirror output of the mode power); the scalar in a derived value; the validation errors."""
    from ...model.validate import validate
    checks = SubChecks()
    photon = PLANCK * C0 / (_MODEL_WAVELENGTH * ELEMENTARY_CHARGE)
    for name, run in results_by_name.items():
        light, anode = run.result(_PHYSICS, 'light'), run.result(_PHYSICS, 'anode')
        length = light['injected_current'] / anode['current']
        checks.add_relative(f'{name}_current', length, _LENGTH, 1e-9)
        efficiency = light['internal_quantum_efficiency']
        checks.add(f'{name}_quantum_efficiency', 0.0 < efficiency <= 1.0 + 1e-6, value=efficiency)
        checks.add_relative(f'{name}_derived_value', float(run.summary()['derived']['light_out']),
                            light['output_power'], 1e-9)
    light = results_by_name['led'].result(_PHYSICS, 'light')
    checks.add_relative('led_output', light['output_power'],
                        0.25 * photon * ELEMENTARY_CHARGE * light['spontaneous_rate'], 1e-9)
    light, (alpha, mirror) = results_by_name['laser'].result(_PHYSICS, 'light'), _loss()
    checks.add_relative('laser_gain', light['modal_gain'], alpha, 1e-3)
    checks.add_relative('laser_output', light['output_power'], mirror * light['mode_power'] * _LENGTH, 1e-9)
    checks.add_relative('laser_confinement', light['confinement'], _CONFINEMENT, 1e-6)

    def errors(spec):
        return [issue.message for issue in validate(spec) if issue.level == 'error']

    def refused(name, text, params, **options):
        messages = errors(_model_spec({**_laser_params(), **params}, **options))
        checks.add(name, any(text in message for message in messages), value=messages)

    for name, spec in _model_specs().items():
        messages = errors(spec)
        checks.add(f'{name}_valid', not messages, value=messages)
    refused('no_table_refused', 'gain_table', {'gain_model': 'table'})
    refused('uniform_needs_confinement', 'confinement', {'mode_profile': 'uniform', 'confinement': None})
    refused('centre_needed', 'mode_x', {'mode_x': None})
    refused('closed_cavity_refused', 'reflectivities', {'reflectivity_left': 1.0, 'reflectivity_right': 1.0})
    refused('axisymmetric_refused', 'planar', {}, settings={'geometry': 'axisymmetric'})
    refused('transient_refused', 'transient', {},
            study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 1e-9, 'n_snapshots': 2}),
            settings={'time_stepping': 'transient', 'time_step': 1e-10})
    twice = _model_spec(_laser_params())
    twice.physics[0].features.append(FeatureSpec('more', 'light_emission', ['n_side'], {}))
    messages = errors(twice)
    checks.add('second_feature_refused', any('one light_emission per physics' in text for text in messages),
               value=messages)
    return checks.result()


_DIODE_TEXT = ('a 1D double-heterostructure diode (60 cells of 10 nm, 1 um wide, 0.3 mm long; undoped 100 nm active '
               'layer between claddings of 5e24 1/m^3 with 0.15 eV steps in both bands; Boltzmann)')
_COUNTED = ' error = number of failed sub-checks, tolerance 0. Tolerances reasoned, not calibrated.'

LIGHT_EMISSION_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_light_laws',
        label='Drift-diffusion light emission: gain laws, mode profile, bordered solve',
        description=('CPU checks without a device: table laws at their points (1e-12) and every derivative against '
                     'central differences, also beyond the table (1e-5), the transparency density of a table; the '
                     'Gaussian mode against its integral and value, with a mirror image; the elimination of the photon '
                     'row against a dense 4x4 solve (1e-12); facet shares; refusals.' + _COUNTED),
        specs=lambda: {}, check=_check_laws, max_wall_time=10.0),
    SelfTestCase(
        name='semiconductor_light_jacobian',
        label='Drift-diffusion light emission: Jacobian with the photon balance',
        description=('Assembled Jacobian of an 8-cell heterojunction with an LED, an amplifier and a laser on every '
                     'free cell (gain and emission tables, logarithmic gain; Fermi-Dirac and Boltzmann) against '
                     'central differences of the residual, and the photon row, column and diagonal of the laser '
                     '(1e-5 each, as semiconductor_jacobian_statistics).' + _COUNTED),
        specs=lambda: {}, check=_check_jacobian, max_wall_time=20.0),
    SelfTestCase(
        name='semiconductor_light_led',
        label='Drift-diffusion light emission: LED',
        description=(f'LED on {_DIODE_TEXT} at 0.80 V: current against q L A B n_i^2 (exp(dF / k T) - 1) of the active '
                     'layer (3e-3: leakage and the spread of dF), extracted power, heat + light = sum(I V) (1e-5), '
                     'light response of the small signal against a DC difference (1e-3).' + _COUNTED),
        specs=lambda: {}, check=_check_led, max_wall_time=20.0),
    SelfTestCase(
        name='semiconductor_light_amplifier',
        label='Drift-diffusion light emission: amplifier, absorption and saturation',
        description=(f'Amplifier on {_DIODE_TEXT}: at 0 V the photocurrent is q / photon energy x the absorbed power '
                     '(2e-3), forward the gain of weak light follows the quasi-Fermi separation (1e-6) and falls at 10 '
                     'and 50 mW; stimulated rate = modal gain x power, heat + light = sum(I V) (1e-5).' + _COUNTED),
        specs=lambda: {}, check=_check_amplifier, max_wall_time=30.0),
    SelfTestCase(
        name='semiconductor_light_laser',
        label='Drift-diffusion light emission: laser threshold and slope',
        description=(f'Laser on {_DIODE_TEXT} swept from below to above threshold: photons below it S / (alpha - G), '
                     'modal gain clamped at alpha = alpha_i + ln(1 / R) / L (1e-3), slope (photon energy / q) alpha_m '
                     '/ alpha (1 %) and threshold current q L A B N_th^2 (3 %: the spread of N over the layer), heat + '
                     'light = sum(I V) (1e-5), the light response of the small signal against both, no transient.'
                     + _COUNTED),
        specs=lambda: {}, check=_check_laser, max_wall_time=30.0),
    SelfTestCase(
        name='semiconductor_light_laser_circuit',
        label='Drift-diffusion light emission: laser behind a resistor',
        description=(f'Laser on {_DIODE_TEXT} at 1.5 V behind 50 ohm (external_circuit), solved from equilibrium: '
                     "Ohm's law (1e-5), output against slope x (current - threshold current) (2 %)." + _COUNTED),
        specs=lambda: {}, check=_check_laser_circuit, max_wall_time=30.0),
    SelfTestCase(
        name='semiconductor_light_quantum_well',
        label='Drift-diffusion light emission: quantum-well gain and material',
        description=('quantum_well.gain_table and well_material: densities of states of a dilute hard-wall well (2D, '
                     '1e-4), edges, zero gain at the matched density; for a 7 nm InGaAs / InP well the drift-diffusion '
                     'layer with that material and Fermi-Dirac statistics is transparent at the photon energy (1e-6 '
                     'eV).' + _COUNTED),
        specs=lambda: {}, check=_check_wells, max_wall_time=30.0),
    SelfTestCase(
        name='semiconductor_light_model',
        label='Drift-diffusion light emission as a model',
        description=('Two stationary runs of a p | undoped | n row (cpu backend): an LED and a laser above threshold '
                     'against the relations of their table (length, extraction, gain = loss, mirror output), a scalar '
                     'in a derived value, and the validation errors (no gain table, no confinement, no mode centre, '
                     'closed cavity, axisymmetric, transient, two features).' + _COUNTED),
        specs=_model_specs, check=_check_model, max_wall_time=60.0),
)
