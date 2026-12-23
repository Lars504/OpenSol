"""Self-tests of light_emission in 3D and of light that travels along a device (travelling_light.TravellingLight) on
host systems of a few hundred voxels (cpu, seconds): the bordered rows of the waves against differences, the gain and
the saturation of an amplifier against closed forms, the 1D diode of selftests_light_emission extruded along the light
against its planar numbers, a laser with unequal facets, a mirror plane across the light, a resonator; two 3D models
with the refusals of the model layer. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MeshAxisSpec, MeshSegmentSpec,
                           MeshSpec, StudySpec)
from .selftests import _PHYSICS
from .selftests_circuit import _currents
from .selftests_light_emission import (_BARRIER, _CELLS, _COEFFICIENT, _CONFINEMENT, _DOPING, _DX, _FIRST, _GAIN_SLOPE,
                                       _INTERNAL_LOSS, _LAST, _LENGTH, _LIFETIME, _MOBILITY, _MODEL_CELLS,
                                       _MODEL_DX, _PHOTON, _REFLECTIVITY, _SHARE, _TRANSPARENCY,
                                       _WAVELENGTH, _balance_error, _diode, _laser_params, _light, _loss, _model_spec,
                                       _solve, _threshold)
from .selftests_small_signal import _HEIGHT, _VT
from .selftests_statistics import _dense, _difference_error, _test_state, _test_system

_GROUP_INDEX = 3.8


def _system_3d(widths, planes, path):
    """A row of voxels of `widths` along x, one of _HEIGHT along y, `planes` equal ones over `path` along z."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .drift_diffusion_3d import DriftDiffusionSystem3D
    return DriftDiffusionSystem3D(widths, np.full(1, _HEIGHT), np.full(planes, path / planes),
                                  label=lambda: 'light along the device self-test', tolerance=1e-10,
                                  max_newton_iterations=100, max_bias_step=0.1,
                                  linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))


def _materials(cells, **arrays):
    eps = np.full(cells, 11.7)
    return {'eps_dc_xx': eps, 'eps_dc_yy': eps, 'eps_dc_zz': eps, 'radiative_recombination': np.zeros(cells), **arrays}


def _travelling(mode, mask, **changes):
    """TravellingLight with the numbers of selftests_light_emission."""
    from .light_emission import LASER, LogarithmicGain
    from .travelling_light import TravellingLight
    options = {'gain': LogarithmicGain(_GAIN_SLOPE, _TRANSPARENCY), 'group_index': _GROUP_INDEX,
               'internal_loss': _INTERNAL_LOSS, 'confinement': _CONFINEMENT}
    if mode == LASER:
        options.update(reflectivities=(_REFLECTIVITY, _REFLECTIVITY), spontaneous_factor=_SHARE)
    options.update(changes)
    return TravellingLight('travelling light self-test', mode, mask, _WAVELENGTH, **options)


def _diode_3d(mode, planes, travelling, mirrored=False, **changes):
    """The diode of selftests_light_emission._diode extruded over _LENGTH along the light (z) in `planes` planes, at 0
    V; mirrored: its upper half behind a mirror plane at z = 0."""
    path = 0.5 * _LENGTH if mirrored else _LENGTH
    system = _system_3d(np.full(_CELLS, _DX), planes, path)
    column = np.repeat(np.arange(_CELLS), planes)
    active, left = (column >= _FIRST) & (column < _LAST), column < _FIRST
    intrinsic = _TRANSPARENCY * math.exp(-0.5 * _PHOTON / _VT)
    cells = column.size
    materials = _materials(
        cells, n_intrinsic=np.where(active, intrinsic, intrinsic * math.exp(-_BARRIER / _VT)),
        mobility_n=np.full(cells, _MOBILITY), mobility_p=np.full(cells, _MOBILITY),
        lifetime_n=np.full(cells, _LIFETIME), lifetime_p=np.full(cells, _LIFETIME),
        radiative_recombination=np.where(active, _COEFFICIENT, 0.0))
    system.add_doping(np.where(left | active, 0.0, _DOPING), np.where(left, _DOPING, 0.0))
    system.add_contact('anode', column == 0, 0.0)
    system.add_contact('cathode', column == _CELLS - 1, 0.0)
    if travelling:
        light = _travelling(mode, active, **changes)
        light.set_planes(np.tile(np.arange(planes), _CELLS), np.full(planes, path / planes), (mirrored, False))
    else:
        light = _light(mode, cells, active, **changes)
        light.set_volumes(_LENGTH)
    light.multiplicity = 2.0 if mirrored else 1.0
    system.light = light
    system.set_inputs(materials, np.zeros(cells), _VT)
    return system


def _solve_3d(system, voltage):
    """(report, anode current of the drawn device [A]) at an anode voltage."""
    system.contact_voltages[0] = voltage
    system.solve()
    return system.light.report(system, system._state), _currents(system)[0]


# ---- the bordered rows ----
def _check_waves(results_by_name):
    """growth_functions against their recursion and series; WaveBorder against a dense bordered solve; the rows of a
    laser and an amplifier on the 8-cell heterojunction (4 planes of 2 cells) against differences: F to the carriers,
    the carrier rows and F to ln of the photon numbers; the start waves solve F = 0; refusals."""
    from ...core.model_check import reported_elsewhere
    from .carrier_models import BAND_EDGES, FERMI_DIRAC, CarrierModels
    from .drift_diffusion import COMPONENTS
    from .light_emission import AMPLIFIER, LASER, LED, TabulatedEmission, TabulatedGain
    from .travelling_light import WaveBorder, growth_functions
    checks = SubChecks()
    x = np.array([-30.0, -3.0, -1.0, -0.999999, -0.3, -1e-6, 0.0, 1e-6, 0.3, 0.999999, 1.0, 5.0])
    first, second, third = growth_functions(x)
    checks.add_error('growth_first', np.max(np.abs((1.0 + x * first) / np.exp(x) - 1.0)[x > -5.0]), 1e-14)
    checks.add_error('growth_far', abs(first[0] * 30.0 - 1.0), 1e-12)
    checks.add_error('growth_second', np.max(np.abs((1.0 + x * second) / first - 1.0)), 1e-13)
    checks.add_error('growth_third', np.max(np.abs((0.5 + x * third) / second - 1.0)), 1e-12)
    checks.add_error('growth_series', abs(third[7] - (1.0 / 6.0 + 1e-6 / 24.0)), 1e-13)

    matrix = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, -1.0], [0.5, 0.0, 2.0]])
    columns = np.array([[1.0, 0.0], [0.0, 0.5], [2.0, 1.0]])
    rows = np.array([[-1.0, 0.5, 0.25], [0.2, -0.3, 0.0], [0.1, 0.0, -0.2]])
    diagonal = np.array([[1.0, 0.0, -0.4], [0.0, 1.0, -0.3], [-0.2, 0.0, 1.0]])   # its last unknown: no column
    rhs, residual = np.array([1.0, 2.0, 3.0]), np.array([0.3, -0.1, 0.2])
    change, sigma = WaveBorder(rows, np.linalg.solve(matrix, columns), diagonal).correct(np.linalg.solve(matrix, rhs),
                                                                                        residual)
    dense = np.linalg.solve(np.block([[matrix, np.column_stack([columns, np.zeros(3)])], [rows, diagonal]]),
                            np.concatenate([rhs, -residual]))
    checks.add_error('bordered_solve', np.max(np.abs(np.concatenate([change, sigma]) - dense)), 1e-12)

    densities = np.array([3e22, 1e23, 2e23, 4e23])
    laws = {'gain': TabulatedGain(densities, [-1e5, 2e4, 8e4, 1.1e5]),
            'emission': TabulatedEmission(densities, 1e-7 * densities ** 1.9)}
    for name, mode, options in (
            ('laser', LASER, {'reflectivities': (0.3, 0.6), 'spontaneous_factor': 1.0}),
            ('amplifier', AMPLIFIER, {'residual_reflectivity': 0.1, 'power': 1e-3})):
        system = _test_system(CarrierModels(FERMI_DIRAC, True, BAND_EDGES))
        system.model_check = reported_elsewhere()   # the made-up gain law misses the materials' transparency
        cells = system.n_cells
        light = system.light = _travelling(mode, np.ones(cells, dtype=bool), **laws, **options)
        light.set_planes(np.arange(cells) // 2, np.full(cells // 2, 5e-5))
        light.prepare(system)
        state = _test_state(system)
        light.start(system, state)
        if mode == AMPLIFIER:
            checks.add_error('start_waves', np.max(np.abs(light.photon_residual(state))), 1e-9)
        photons = light.photons = 1e14 * np.random.default_rng(3).uniform(0.5, 2.0, 3 * (cells // 2) + 2)
        residual, rows, columns, diagonal = light.photon_system(state)
        checks.add_error(f'{name}_residual', np.max(np.abs(residual - light.photon_residual(state))), 1e-14)
        generation, pinned = system.generation / system.scale, system.pinned.ravel()
        carriers = np.tile([False, True, True], cells)
        _, values = system._coupled_system(state, generation)

        def coupled(flat):
            return system._coupled_system(flat.reshape(-1, COMPONENTS), generation, jacobian=False)[0].ravel()

        def waves(flat):
            return light.photon_residual(flat.reshape(-1, COMPONENTS))

        analytic = _dense(system, values, system.newton_layout, COMPONENTS, pinned)
        checks.add_error(f'{name}_carriers', _difference_error(analytic, coupled, state, pinned, carriers)[0], 1e-5)
        checks.add_error(f'{name}_rows', _difference_error(rows @ np.eye(state.size), waves, state,
                                                           np.zeros(photons.size, dtype=bool), carriers)[0], 1e-5)
        by_photons, by_waves = np.zeros((state.size, photons.size)), np.zeros((photons.size, photons.size))
        for index in range(photons.size):
            for sign in (1.0, -1.0):
                changed = photons.copy()
                changed[index] *= 1.0 + sign * 1e-4
                light.photons = changed
                by_photons[:, index] += sign * coupled(state.ravel()) / 2e-4
                by_waves[:, index] += sign * light.photon_residual(state) / 2e-4
        light.photons = photons
        by_photons[pinned] = 0.0
        planes = columns.shape[1]
        checks.add_error(f'{name}_columns', np.max(np.abs(by_photons[:, :planes] - columns)) / np.max(np.abs(columns)),
                         1e-5)
        checks.add_error(f'{name}_faces_unseen', np.max(np.abs(by_photons[:, planes:])), 0.0)
        checks.add_error(f'{name}_diagonal', np.max(np.abs(by_waves - diagonal)), 1e-5)

    mask, planes, widths = np.ones(4, dtype=bool), np.arange(4), np.full(4, 1e-5)
    for name, call in (
            ('led', lambda: _travelling(LED, mask)),
            ('resonator', lambda: _travelling(LASER, mask, quality_factor=1e4)),
            ('closed_amplifier', lambda: _travelling(AMPLIFIER, mask, residual_reflectivity=1.0)),
            ('mirrored_amplifier', lambda: _travelling(AMPLIFIER, mask).set_planes(planes, widths, (True, False))),
            ('mirrored_unequal', lambda: _travelling(LASER, mask, reflectivities=(0.3, 0.4)).set_planes(
                planes, widths, (False, True))),
            ('no_facet', lambda: _travelling(LASER, mask).set_planes(planes, widths, (True, True)))):
        checks.add_raises(f'{name}_refused', call)
    return checks.result()


# ---- amplifier: a layer pumped by a uniform generation ----
_PUMPED_PATH, _PUMPED_LIFETIME, _PUMPED_WIDTH = 4e-4, 1e-9, 1e-7
_PUMPED_TRANSPARENCY, _PUMPED_DENSITY, _DIFFERENTIAL_GAIN = 1e24, 2e24, 5e-20


def _pumped_amplifier(planes, power, **changes):
    """One active cell per plane beside a contact cell, generation for N = _PUMPED_DENSITY without light, SRH alone:
    with n = p and equal lifetimes R = (N - n_i) / (2 tau). The mobility 1e-10 m^2/(V s) keeps the carriers in (they
    leave to the contact at 5e-7 of R)."""
    from .light_emission import AMPLIFIER, LinearGain
    system = _system_3d(np.full(2, _PUMPED_WIDTH), planes, _PUMPED_PATH)
    cells = 2 * planes
    active = np.arange(cells) >= planes
    intrinsic = _PUMPED_TRANSPARENCY * math.exp(-0.5 * _PHOTON / _VT)
    materials = _materials(cells, n_intrinsic=np.full(cells, intrinsic),
                           mobility_n=np.full(cells, 1e-10), mobility_p=np.full(cells, 1e-10),
                           lifetime_n=np.full(cells, _PUMPED_LIFETIME), lifetime_p=np.full(cells, _PUMPED_LIFETIME))
    system.add_doping(np.zeros(cells), np.zeros(cells))
    system.add_contact('contact', ~active, 0.0)
    light = system.light = _travelling(AMPLIFIER, active, power=power,
                                       gain=LinearGain(_DIFFERENTIAL_GAIN, _PUMPED_TRANSPARENCY), **changes)
    light.set_planes(np.tile(np.arange(planes), 2), np.full(planes, _PUMPED_PATH / planes))
    system.set_inputs(materials, np.where(active, (_PUMPED_DENSITY - intrinsic) / (2.0 * _PUMPED_LIFETIME), 0.0), _VT)
    return system


def _amplify(system, power=None):
    if power is not None:
        system.light.set_power(power)
    system.solve()
    return system.light.report(system, system._state)


def _check_amplifier(results_by_name):
    """Weak light: G = exp((Gamma a (N_0 - N_tr) - alpha_i) L), with facets of R: G (1 - R) / (1 - R^2 G^2) through the
    far one. Strong light without internal loss: ln(G / G_0) = -(G - 1) P_in / P_sat, P_sat = h nu / (2 tau a phi),
    phi = Gamma / A, on any number of planes: x_k + (s_(k+1) - s_k) / s_sat = g_0 h holds in each and adds up. With the
    loss a, u = P / P_sat and n = g_0 - a the wave obeys ln(G) - (g_0 / a) ln((n - a G u_0) / (n - a u_0)) = n L, to
    second order in the plane width. Photons: added power = stimulated power - absorbed power."""
    checks, gain = SubChecks(), _CONFINEMENT * _DIFFERENTIAL_GAIN * (_PUMPED_DENSITY - _PUMPED_TRANSPARENCY)
    single_pass = math.exp((gain - _INTERNAL_LOSS) * _PUMPED_PATH)
    report = _amplify(_pumped_amplifier(4, 1e-9))
    checks.add_relative('weak_gain', report['amplifier_gain'], single_pass, 1e-4)
    checks.add_relative('added_power', report['added_power'], report['output_power'] - report['input_power'], 1e-6)
    reflectivity = 0.1
    report = _amplify(_pumped_amplifier(4, 1e-9, residual_reflectivity=reflectivity))
    first = 1.0 / (1.0 - (reflectivity * single_pass) ** 2)   # forward wave at the input / input
    checks.add_relative('facet_gain', report['amplifier_gain'], (1.0 - reflectivity) * single_pass * first, 1e-4)
    checks.add_relative('returned', report['output_power_left'] / report['input_power'],
                        (1.0 - reflectivity) * reflectivity * single_pass ** 2 * first, 1e-4)

    energy = _PHOTON * ELEMENTARY_CHARGE
    saturation = energy * _PUMPED_WIDTH * _HEIGHT / (2.0 * _PUMPED_LIFETIME * _DIFFERENTIAL_GAIN * _CONFINEMENT)
    power, errors, gains = 0.5 * saturation, [], []
    for planes in (10, 20):
        system = _pumped_amplifier(planes, 1e-6 * power, internal_loss=0.0)
        weak = _amplify(system)['amplifier_gain']
        report = _amplify(system, power)
        gains.append(report['amplifier_gain'])
        errors.append(math.log(gains[-1] / weak) + (gains[-1] - 1.0) * power / saturation)
        checks.add_relative(f'photon_balance_{planes}', report['added_power'], energy * report['stimulated_rate'], 1e-7)
    checks.add_error('saturation', abs(errors[1]), 1e-3)
    checks.add_relative('any_number_of_planes', gains[0], gains[1], 1e-9)
    errors = []
    for planes in (4, 8):
        system = _pumped_amplifier(planes, 1e-6 * power)
        net = math.log(_amplify(system)['amplifier_gain']) / _PUMPED_PATH
        strong, start = _amplify(system, power)['amplifier_gain'], power / saturation
        falls = math.log((net - _INTERNAL_LOSS * strong * start) / (net - _INTERNAL_LOSS * start))
        errors.append(math.log(strong) - (net + _INTERNAL_LOSS) / _INTERNAL_LOSS * falls - net * _PUMPED_PATH)
    checks.add_error('saturation_with_loss', abs(errors[1]), 1e-2)
    checks.add('second_order', 3.0 < errors[0] / errors[1] < 5.0, value=errors)
    report = _amplify(_pumped_amplifier(10, power))
    absorbed = _INTERNAL_LOSS * report['mode_power'] * _PUMPED_PATH
    checks.add_relative('photon_balance_loss', report['added_power'], energy * report['stimulated_rate'] - absorbed,
                        1e-7)
    return checks.result(gains=gains, saturation_power=saturation)


# ---- the extruded diode ----
def _check_extruded(results_by_name):
    """One photon number (longitudinal 'uniform'): the 3D diode, uniform along the light, against the 1D diode of the
    same length as laser (below and above threshold) and amplifier: powers, rates, current (1e-6), and its power
    balance; a resonator with alpha_m = omega / (Q v_g) equal to the mirror loss gives the laser's output."""
    from .light_emission import AMPLIFIER, LASER
    checks, threshold = SubChecks(), _threshold()[1]
    keys = ('stimulated_rate', 'spontaneous_rate', 'modal_gain', 'photons_per_length', 'mode_power')
    planar, extruded = _diode(LASER), _diode_3d(LASER, 3, False)
    output = None
    for name, offset in (('below', -0.02), ('above', 0.030)):
        (expected, current), (report, current_3d) = _solve(planar, threshold + offset), _solve_3d(extruded,
                                                                                                 threshold + offset)
        output = expected['output_power']
        for key in keys + ('output_power', 'output_power_left', 'confinement'):
            checks.add_relative(f'laser_{name}_{key}', report[key], expected[key], 1e-6)
        checks.add_relative(f'laser_{name}_current', current_3d, current, 1e-6)
        checks.add_error(f'laser_{name}_balance', _balance_error(extruded), 1e-5)
        checks.add_relative(f'laser_{name}_light', extruded.heat_power()[1],
                            report['output_power'] + report['spontaneous_power'], 1e-6)
    (expected, current), (report, current_3d) = (_solve(_diode(AMPLIFIER, power=1e-2), threshold),
                                                 _solve_3d(_diode_3d(AMPLIFIER, 3, False, power=1e-2), threshold))
    for key in keys + ('added_power',):
        checks.add_relative(f'amplifier_{key}', report[key], expected[key], 1e-6)
    checks.add_relative('amplifier_current', current_3d, current, 1e-6)
    quality = 2.0 * math.pi * _GROUP_INDEX / (_WAVELENGTH * _loss()[1])
    resonator = _solve(_diode(LASER, quality_factor=quality), threshold + 0.030)[0]
    checks.add_relative('resonator_output', resonator['output_power'], output, 1e-7)
    checks.add('resonator_without_facets', 'output_power_left' not in resonator)
    return checks.result(output_power=output)


def _check_travelling_laser(results_by_name):
    """Two waves in the extruded diode, facets R = 0.1 and 0.6, above threshold: mean gain at alpha_i + ln(1 / (R_1
    R_2)) / (2 L), facet powers in the ratio (1 - R_1) / (1 - R_2) (R_2 / R_1)^(1/2) (their product is the same at every
    z without spontaneous emission), output / stimulated power near alpha_m / alpha, least gain where the light is
    strongest, power balance. Equal facets: the half behind a mirror plane against the whole."""
    from .light_emission import LASER
    checks, reflectivities, planes = SubChecks(), (0.1, 0.6), 8
    mirror = -math.log(reflectivities[0] * reflectivities[1]) / (2.0 * _LENGTH)
    alpha = _INTERNAL_LOSS + mirror
    voltage = _PHOTON + 2.0 * _VT * alpha / (_CONFINEMENT * _GAIN_SLOPE) + 0.030
    system = _diode_3d(LASER, planes, True, reflectivities=reflectivities)
    report, current = _solve_3d(system, voltage)
    checks.add_relative('threshold_gain', report['threshold_gain'], alpha, 1e-12)
    checks.add_relative('clamped_gain', report['modal_gain'], alpha, 2e-3)
    checks.add_relative('facet_ratio', report['output_power_left'] / report['output_power_right'],
                        (1.0 - reflectivities[0]) / (1.0 - reflectivities[1])
                        * math.sqrt(reflectivities[1] / reflectivities[0]), 1e-2)
    stimulated = _PHOTON * ELEMENTARY_CHARGE * report['stimulated_rate']
    checks.add_relative('efficiency', report['output_power'] / stimulated, mirror / alpha, 0.05)
    checks.add_error('power_balance', _balance_error(system), 1e-5)
    checks.add_relative('light', system.heat_power()[1], report['output_power'] + report['spontaneous_power'], 1e-6)
    along = system.light.along(system._state)
    total = along['forward_power'] + along['backward_power']
    checks.add_relative('mean_power', float(np.mean(total)), report['mode_power'], 1e-8)
    checks.add('gain_falls_with_light', bool(np.argmin(along['modal_gain']) == np.argmax(total)),
               value=[along['modal_gain'].tolist(), total.tolist()])

    voltage = _threshold()[1] + 0.030
    whole, whole_current = _solve_3d(_diode_3d(LASER, 6, True), voltage)
    half, half_current = _solve_3d(_diode_3d(LASER, 3, True, mirrored=True), voltage)
    for key in ('output_power', 'output_power_left', 'output_power_right', 'photons_per_length', 'modal_gain',
                'threshold_gain', 'stimulated_rate', 'spontaneous_power'):
        checks.add_relative(f'mirror_{key}', half[key], whole[key], 1e-6)
    checks.add_relative('mirror_current', 2.0 * half_current, whole_current, 1e-6)
    return checks.result(output_power=report['output_power'], current=current, whole=whole['output_power'])


# ---- model layer ----
_MODEL_PLANES, _MODEL_POWER = 4, 1e-12


def _model_3d(params, features=(), **options):
    """The model of selftests_light_emission as voxels, _LENGTH long along the light (z)."""
    spec = _model_spec(params, **options)
    height = 2.0 * _MODEL_DX
    spec.domain = DomainSpec(size_x=_MODEL_CELLS * _MODEL_DX, size_y=height, size_z=_LENGTH)
    spec.geometry = [GeometrySpec(shape.name, 'box', {'x0': shape.params['x0'], 'y0': 0.0, 'z0': 0.0,
                                                      'x1': shape.params['x1'], 'y1': height, 'z1': _LENGTH})
                     for shape in spec.geometry]
    spec.meshes = [MeshSpec(mode='nonuniform', dx=_MODEL_DX, axes=[
        MeshAxisSpec(axis, segments=[MeshSegmentSpec(cells)])
        for axis, cells in (('x', _MODEL_CELLS), ('y', 2), ('z', _MODEL_PLANES))])]
    spec.physics[0].features.extend(features)
    return spec


def _amplifier_params(**changes):
    return {**_laser_params(), 'mode': 'amplifier', 'longitudinal': 'travelling', 'power': _MODEL_POWER, **changes}


def _model_specs():
    amplifier = _model_3d(_amplifier_params(), [FeatureSpec('along', 'light_profile')])
    amplifier.derived_values.append(DerivedValueSpec('gain', f'{_PHYSICS}_amplifier_gain_light', [], 'expression'))
    return {'planar': _model_spec(_laser_params()), 'laser': _model_3d(_laser_params()), 'amplifier': amplifier}


def _check_model(results_by_name):
    """The laser of selftests_light_emission in 2D and as a 3D model (table equal to 1e-4), a travelling amplifier with
    weak light: gain = exp(net gain x L), its scalars and the power along the device; the validation errors."""
    from ...model.validate import validate
    checks = SubChecks()
    planar, laser = (results_by_name[name].result(_PHYSICS, 'light') for name in ('planar', 'laser'))
    for key in ('output_power', 'injected_current', 'modal_gain', 'confinement', 'photons_per_length',
                'internal_quantum_efficiency', 'wall_plug_efficiency'):
        checks.add_relative(f'laser_{key}', laser[key], planar[key], 1e-4)
    run = results_by_name['amplifier']
    light, along, derived = run.result(_PHYSICS, 'light'), run.result(_PHYSICS, 'along'), run.summary()['derived']
    checks.add_relative('input_power', light['input_power'], _MODEL_POWER, 1e-6)
    checks.add_relative('amplifier_gain', light['amplifier_gain'], math.exp(light['net_gain'] * _LENGTH), 1e-3)
    checks.add_relative('derived_gain', float(derived['gain']), light['amplifier_gain'], 1e-9)
    checks.add_relative('derived_output', float(derived['light_out']), light['output_power'], 1e-9)
    forward = np.asarray(along['series']['forward_power'], dtype=np.float64)
    checks.add('planes', forward.size == _MODEL_PLANES, value=forward.tolist())
    checks.add_relative('power_along', forward[-1] / forward[0], math.exp(
        light['net_gain'] * _LENGTH * (_MODEL_PLANES - 1) / _MODEL_PLANES), 1e-3)

    def errors(spec):
        return [issue.message for issue in validate(spec) if issue.level == 'error']

    def refused(name, text, spec):
        messages = errors(spec)
        checks.add(f'{name}_refused', any(text in message for message in messages), value=messages)

    for name, spec in _model_specs().items():
        messages = errors(spec)
        checks.add(f'{name}_valid', not messages, value=messages)
    travelling = {**_laser_params(), 'longitudinal': 'travelling'}
    mirror = FeatureSpec('mirror', 'symmetry', ['z_lo'])
    refused('planar_travelling', 'needs a 3D model', _model_spec(travelling))
    refused('travelling_resonator', 'quality_factor', _model_3d({**travelling, 'quality_factor': 1e4}))
    refused('width_along_the_light', 'half-width along it', _model_3d(
        {**travelling, 'mode_z': 1e-4, 'mode_width_z': 1e-4}))
    refused('mirrored_amplifier', 'not symmetric along the light', _model_3d(_amplifier_params(), [mirror]))
    refused('mirrored_unequal_facets', 'equal reflectivities', _model_3d(
        {**_laser_params(), 'reflectivity_left': 0.9}, [mirror]))
    refused('small_signal', 'no small-signal response', _model_3d(travelling, study=StudySpec(
        type=FREQUENCY_RESPONSE_STUDY)))
    refused('profile_without_waves', 'light_profile reads', _model_3d(
        _laser_params(), [FeatureSpec('along', 'light_profile')]))
    ring = {'settings': {'geometry': 'axisymmetric'}}
    refused('axisymmetric_mirrors', 'quality_factor', _model_spec(_laser_params(), **ring))
    messages = errors(_model_spec({**_laser_params(), 'quality_factor': 1e4}, **ring))
    checks.add('axisymmetric_resonator_valid', not messages, value=messages)
    return checks.result(gain=light['amplifier_gain'], output_power=laser['output_power'])


_COUNTED = ' error = number of failed sub-checks, tolerance 0. Tolerances reasoned, not calibrated.'
_EXTRUDED_TEXT = 'the 1D diode of semiconductor_light_laser extruded over its 0.3 mm along the light'

LIGHT_EMISSION_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_light_travelling_waves',
        label='Light along a 3D device: bordered rows of the waves',
        description=('CPU checks without a device solve: the growth functions of a plane, the elimination of several '
                     'photon rows against a dense solve (1e-12), and on an 8-cell heterojunction in 4 planes (gain and '
                     'emission tables) the rows, columns and diagonal of the two waves of a laser and an amplifier '
                     'against central differences (1e-5); refusals.' + _COUNTED),
        specs=lambda: {}, check=_check_waves, max_wall_time=20.0),
    SelfTestCase(
        name='semiconductor_light_travelling_amplifier',
        label='Light along a 3D device: amplifier gain and saturation',
        description=('A layer pumped by a uniform generation whose recombination is linear in N, one voxel per plane, '
                     '0.4 mm long, linear gain: weak light grows by exp((Gamma g - alpha_i) L), with facets of R by '
                     'the incoherent resonator formula (1e-4); at half the saturation power ln(G / G_0) = -(G - 1) '
                     'P_in / P_sat (1e-3, the same on 10 and 20 planes), with loss the implicit solution to second '
                     'order from 4 to 8 planes; added power = stimulated - '
                     'absorbed power (1e-7).' + _COUNTED),
        specs=lambda: {}, check=_check_amplifier, max_wall_time=30.0),
    SelfTestCase(
        name='semiconductor_light_3d_extruded',
        label='Light emission in 3D: a device uniform along the light equals its cross-section',
        description=(f'Laser and amplifier with one photon number on {_EXTRUDED_TEXT} (3 planes) against the 1D '
                     'diode: powers, rates, gain and current (1e-6), heat + light = sum(I V) (1e-5); a laser with '
                     'the quality factor of the same loss instead of mirrors (1e-7).' + _COUNTED),
        specs=lambda: {}, check=_check_extruded, max_wall_time=60.0),
    SelfTestCase(
        name='semiconductor_light_travelling_laser',
        label='Light along a 3D device: laser with two facets, mirror plane',
        description=(f'Two waves in {_EXTRUDED_TEXT} (8 planes), R = 0.1 and 0.6: mean gain = alpha_i + ln(1 / (R_1 '
                     'R_2)) / (2 L) (2e-3), the ratio of the facet powers (1 %), efficiency near alpha_m / alpha (5 '
                     '%), least gain where there is most light, heat + light = sum(I V) (1e-5); equal facets: the '
                     'half behind a mirror plane against the whole (1e-6).' + _COUNTED),
        specs=lambda: {}, check=_check_travelling_laser, max_wall_time=60.0),
    SelfTestCase(
        name='semiconductor_light_3d_model',
        label='Light emission as a 3D model',
        description=('Three stationary runs (cpu backend): the laser of semiconductor_light_model in 2D and as 40 x 2 '
                     'x 4 voxels (equal tables, 1e-4), and an amplifier with travelling light (gain = exp(net gain x '
                     'L) for weak light, 1e-3; light_profile, scalars in derived values); validation errors: '
                     'travelling light in 2D, with a quality factor, a half-width along the light, a mirror plane '
                     'across an amplifier or between unequal facets, a frequency response, an axisymmetric laser '
                     'with mirrors.' + _COUNTED),
        specs=_model_specs, check=_check_model, max_wall_time=60.0),
)
