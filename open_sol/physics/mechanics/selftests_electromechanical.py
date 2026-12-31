"""Model-run self-tests of the electric side of a vibrating piezoelectric solid (CPU): electromechanical_coupling of the
bar of selftests_piezo against its exact discrete modes and against the open / short frequencies, of a 3D thickness bar
on tetrahedra against the continuum; the microwave_optical_transducer stage of quantum_noise on a bar inside a closed
optical cavity (g0 of a piezoelectric solid, coupling, efficiency); a half model with an odd potential; the
refusals. Tolerances uncalibrated."""
import math

import numpy as np

from ...core.constants import C0, EPS0, HBAR
from ...model.schema import EIGENFREQUENCY_STUDY, QUANTUM_NOISE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from . import selftests_piezo as bar

_FEATURE = 'electromechanical_coupling'
_TRANSDUCER = 'microwave_optical_transducer'
_TWO_PI = 2.0 * math.pi
_DEPTH = 2e-3                 # m, out-of-plane length of the bar
_TOTAL_CAPACITANCE = 1e-12    # F (the bar's own: 1.8e-14 F)
_LINE = 50.0                  # Ohm
_DISCRETE_TOLERANCE = 1e-6    # relative: float64 pencil against the dense 1D one (eigenvector ~ sqrt of its residual)
_ROUTE_TOLERANCE = 0.05       # one-mode C_m against the open / short frequencies: the other modes, 3 % on the continuum


def _column(table, name):
    index = list(table['columns']).index(name)
    return np.array([float(row[index]) for row in table['rows']])


def _discrete_bar(cells, cell, width, modulus, permittivity, piezo_e, density, count):
    """{'frequency' [Hz], 'charge' [C/m per m of depth], 'mass' [kg per m of depth] (both at |u| = 1 m on the free end),
    'shape' (count, cells + 1)} of the shorted fixed-free 1D linear-element bar, and its clamped capacitance [F/m]:
    selftests_piezo's exact discrete problem with its eigenvectors. D = e u_N / L in every element, so the drive on x_hi
    carries -e W u_N / L."""
    length = cells * cell
    stiffness, mass = np.zeros((cells + 1, cells + 1)), np.zeros((cells + 1, cells + 1))
    for element in range(cells):
        pair = np.ix_((element, element + 1), (element, element + 1))
        stiffness[pair] += (modulus + piezo_e ** 2 / permittivity) / cell * np.array([[1.0, -1.0], [-1.0, 1.0]])
        mass[pair] += density * cell / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
    stiffness[-1, -1] -= piezo_e ** 2 / (permittivity * length)
    inverse_factor = np.linalg.inv(np.linalg.cholesky(mass[1:, 1:]))
    squares, vectors = np.linalg.eigh(inverse_factor @ stiffness[1:, 1:] @ inverse_factor.T)
    shapes = np.zeros((count, cells + 1))
    shapes[:, 1:] = (inverse_factor.T @ vectors[:, :count]).T
    shapes /= shapes[:, -1:]
    masses = width * np.einsum('ki,ij,kj->k', shapes, mass, shapes)
    return ({'frequency': np.sqrt(squares[:count]) / _TWO_PI, 'charge': np.full(count, -piezo_e * width / length),
             'mass': masses, 'shape': shapes}, permittivity * width / length)


# ---- solid_piezo_electromechanical_coupling: the 10 x 1 mm bar of selftests_piezo ----
def _bar_specs():
    circuits = [FeatureSpec('resonator', _FEATURE, params={'electrode': 'drive', 'length': _DEPTH,
                                                            'total_capacitance': _TOTAL_CAPACITANCE,
                                                            'line_impedance': _LINE}),
                FeatureSpec('bare', _FEATURE, params={'electrode': 'drive', 'length': _DEPTH})]
    specs = {'short': bar._bar_spec('coupling to a circuit', bar._MODAL_STUDY,
                                    [bar._ground(), bar._drive('voltage')] + circuits),
             'open': bar._bar_spec('open circuit', bar._MODAL_STUDY, [bar._ground(), bar._drive('floating')])}
    for spec in specs.values():
        spec.solver_defaults = SolverDefaultsSpec(backend='cpu')
    return specs


def _check_bar(results_by_name):
    """Every column of the table against the discrete bar and the circuit formulas; k_eff^2 against the open run."""
    from ... import quantum
    checks = SubChecks()
    table = results_by_name['short'].result(bar._PHYSICS, 'resonator')
    modulus, permittivity, piezo_e = bar._moduli()
    count = len(table['rows'])
    checks.add('mode_count', count == bar._N_MODES, value=count, expected=bar._N_MODES)
    expected, clamped = _discrete_bar(bar._CELLS[0], bar._CELL, bar._WIDTH, modulus, permittivity, piezo_e,
                                      bar._DENSITY, count)
    clamped *= _DEPTH
    frequency = _column(table, 'frequency')

    def compare(name, reference):
        measured = _column(table, name)
        checks.add_error(name, float(np.max(np.abs(measured / reference - 1.0))), _DISCRETE_TOLERANCE,
                         measured=measured.tolist())
    compare('clamped_capacitance', np.full(count, clamped))
    charge = _column(table, 'electrode_charge')   # higher modes peak inside the bar: compare theta^2 / m
    checks.add_relative('mode_1_charge', abs(charge[0]), abs(expected['charge'][0]) * _DEPTH, _DISCRETE_TOLERANCE)
    checks.add_relative('mode_1_mass', _column(table, 'effective_mass')[0], expected['mass'][0] * _DEPTH,
                        _DISCRETE_TOLERANCE)
    motional = _DEPTH * expected['charge'] ** 2 / (expected['mass'] * (_TWO_PI * expected['frequency']) ** 2)
    compare('motional_capacitance', motional)
    compare('k_eff_squared', motional / (clamped + motional))
    loaded = expected['frequency'] * np.sqrt(1.0 + motional / _TOTAL_CAPACITANCE)
    compare('loaded_frequency', loaded)
    rate = _column(table, 'coupling_rate')   # in tune with every mode
    checks.add_error('coupling_rate', float(np.max(np.abs(
        np.abs(rate) / (0.5 * expected['frequency'] * np.sqrt(motional / _TOTAL_CAPACITANCE)) - 1.0))),
        _DISCRETE_TOLERANCE, measured=rate.tolist())
    checks.add('coupling_sign', bool(np.all(np.sign(rate) == np.sign(charge))))
    load = _TWO_PI * expected['frequency'] * clamped * _LINE
    linewidth = _TWO_PI * motional * expected['frequency'] ** 2 * _LINE / (1.0 + load ** 2)
    compare('line_linewidth', linewidth)
    opened = [float(row[1]) for row in results_by_name['open'].result(bar._PHYSICS, bar._TABLE)['rows']]
    k_squared = 1.0 - (frequency[0] / opened[0]) ** 2
    checks.add_relative('k_eff_squared_open_short', _column(table, 'k_eff_squared')[0], k_squared, _ROUTE_TOLERANCE)
    route = quantum.coupling_from_frequencies(frequency[0], opened[0], clamped, _TOTAL_CAPACITANCE)
    checks.add_relative('coupling_rate_open_short', abs(rate[0]), route['coupling'], _ROUTE_TOLERANCE)
    bare = results_by_name['short'].result(bar._PHYSICS, 'bare')
    checks.add('no_resonator_nan', bool(np.all(np.isnan(_column(bare, 'coupling_rate')))) and bool(bare['notes']))
    return checks.result()


# ---- solid_fem3d_electromechanical_coupling: the lithium niobate thickness bar of selftests_piezo_fem3d ----
# Continuum short modes: u = sin(x z / L) with x cos x = k_t^2 sin x, theta = -e33 A / L at u_z(L) = 1 m, mass = rho A
# L / 2 (1 - sin 2x / 2x) / sin^2 x, C_0 = eps A / L.
_THICKNESS_TOLERANCE = 1e-3   # relative: twice the frequency and mode-shape errors of P2 at k h <= 0.3


def _thickness_specs():
    from .selftests_piezo_fem3d import _thickness_spec
    spec = _thickness_spec('short')
    spec.physics[0].features = list(spec.physics[0].features) + [
        FeatureSpec('circuit', _FEATURE, params={'electrode': 'drive', 'impedance': 1e4})]
    return {'short': spec}


def _check_thickness(results_by_name):
    """Charge, mass, C_0, C_m and the coupling rate to a resonator given by its impedance, mode 1."""
    from .selftests_piezo_fem3d import _SOLID, _THICKNESS_SIZE, _thickness_references
    checks = SubChecks()
    table = results_by_name['short'].result(_SOLID, 'circuit')
    frequencies, constants = _thickness_references()
    width, depth, length = _THICKNESS_SIZE
    omega = _TWO_PI * frequencies['short'][0]
    root = omega * length / constants['v_D']
    charge = constants['e33'] * width * depth / length
    mass = 0.5 * constants['rho'] * width * depth * length * (1.0 - math.sin(2.0 * root) / (2.0 * root)) / (
        math.sin(root) ** 2)
    motional = charge ** 2 / (mass * omega ** 2)
    clamped = EPS0 * constants['eps33'] * width * depth / length
    # in tune: w^2 = w_s^2 (1 + C_m w Z)
    half = 0.5 * omega ** 2 * motional * 1e4
    tuned = half + math.sqrt(half ** 2 + omega ** 2)
    total = 1.0 / (tuned * 1e4)
    for name, value in (('electrode_charge', charge), ('effective_mass', mass), ('clamped_capacitance', clamped),
                        ('motional_capacitance', motional), ('total_capacitance', total),
                        ('loaded_frequency', tuned / _TWO_PI),
                        ('coupling_rate', 0.5 * omega * math.sqrt(motional / total) / _TWO_PI)):
        checks.add_relative(name, abs(float(_column(table, name)[0])), value, _THICKNESS_TOLERANCE)
    return checks.result()


# ---- quantum_noise_transducer_model: the bar fills a closed optical cavity ----
# 1.0 x 0.5 um, 50 nm cells, uniform. em_fdfd_ez with pec walls (E_z = 0 in the outermost cells): |E_z|^2 =
# sin^2(pi i / (n_x - 1)) sin^2(pi j / (n_y - 1)). The bar is y-uniform (rollers), its strain S_i =
# (u_i+1 - u_i) / h per cell, and only p12 couples E_z to it: d eps_zz = -eps^2 p12 S, so g_om
# = (omega / 2) eps p12 sum S_i sin^2 / sum sin^2 exactly.
# Line and resonator share the run.
_MICRO_CELL = 50e-9
_MICRO_CELLS = (20, 10)
_MICRO_DEPTH = 5e-5                    # m
_EPS_OPTICAL = 4.0
_P12 = 0.25                            # exact in float32
_KAPPA_O, _KAPPA_O_EXTERNAL = 1e8, 6e7   # Hz
_KAPPA_E, _KAPPA_E_EXTERNAL = 1e8, 7.5e7
_POWER = 1e-3                          # W
_QUALITY = 1e4
_BATH = 0.1                            # K
_MICRO_CAPACITANCE = 5e-12             # F
_G0_TOLERANCE = 1e-5                   # relative: float32 material and field copies
_SPECTRUM_TOLERANCE = 0.03             # peak formula: bandwidth / linewidth, (kappa / 4 Omega)^2, detunings / linewidth
_BANDWIDTH_TOLERANCE = 0.15            # its width: 4 (g_em^2 + g_om^2) / kappa^2
_COMMUTATOR_TOLERANCE = 1e-7           # output field commutators at the peak


def _optical_wavenumber():
    """k0 [rad/m] of the (1, 1) resonance of the discrete pec cavity (selftests_eigenfrequency's closed form)."""
    squares = [(2.0 / _MICRO_CELL * math.sin(math.pi / (2.0 * (count - 1)))) ** 2 for count in _MICRO_CELLS]
    return math.sqrt(sum(squares) / _EPS_OPTICAL)


def _transducer_spec():
    walls = {f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    material = MaterialSpec('piezo', selection=['all'], properties={
        'youngs_modulus': bar._YOUNGS_MODULUS, 'poisson_ratio': bar._POISSON_RATIO, 'rho': bar._DENSITY,
        'piezo_e11': bar._PIEZO_E11, 'eps_dc': bar._EPS_DC, 'eps_r': _EPS_OPTICAL, 'photoelastic_p12': _P12})
    solid = [FeatureSpec('rails', 'roller', ['y_lo', 'y_hi']), FeatureSpec('anchor', 'roller', ['x_lo']),
             bar._ground(), bar._drive('voltage'),
             FeatureSpec('g0', 'optomechanical_coupling', params={'optical_physics': 'em', 'optical_mode': 1,
                                                                 'length': _MICRO_DEPTH, 'moving_boundary': False}),
             FeatureSpec('bath', 'mechanical_bath', params={'first_mode': 1, 'n_modes': 1, 'bath_temperature': _BATH,
                                                            'quality_factor': _QUALITY}),
             FeatureSpec('circuit', _FEATURE, params={'electrode': 'drive', 'length': _MICRO_DEPTH,
                                                      'total_capacitance': _MICRO_CAPACITANCE}),
             FeatureSpec('resonator', _TRANSDUCER, params={'external_linewidth': _KAPPA_E_EXTERNAL,
                                                           'internal_linewidth': _KAPPA_E - _KAPPA_E_EXTERNAL,
                                                           'n_points': 101}),
             FeatureSpec('line', _TRANSDUCER, params={'circuit': 'line', 'n_points': 101})]
    laser = FeatureSpec('laser', 'cavity_drive', params={'optical_mode': 1, 'linewidth': _KAPPA_O,
                                                         'external_linewidth': _KAPPA_O_EXTERNAL, 'power': _POWER,
                                                         'detuning': -1.0, 'detuning_unit': 'mechanical'})
    return ModelSpec(
        title='Self-test: piezo-optomechanical transducer',
        domain=DomainSpec(size_x=_MICRO_CELLS[0] * _MICRO_CELL, size_y=_MICRO_CELLS[1] * _MICRO_CELL),
        materials=[material],
        physics=[PhysicsSpec('em', 'em_fdfd_ez', settings={**walls, 'wavelength': _TWO_PI / _optical_wavenumber()},
                             features=[laser]),
                 PhysicsSpec('solid', 'solid_mechanics', settings={'piezoelectric': True}, features=solid)],
        mesh=MeshSpec(mode='uniform', dx=_MICRO_CELL), solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=QUANTUM_NOISE_STUDY, settings={'n_mechanical_modes': 1, 'n_optical_resonances': 1,
                                                            'frequency_start': 1e8, 'frequency_stop': 1e10,
                                                            'n_frequencies': 11}))


def _check_transducer(results_by_name):
    """g0, coupling rates, peak efficiency, bandwidth and added noise of both circuits against closed forms."""
    checks = SubChecks()
    results = results_by_name['transducer']
    modulus, permittivity, piezo_e = bar._moduli()
    n_x = _MICRO_CELLS[0]
    expected, _ = _discrete_bar(n_x, _MICRO_CELL, _MICRO_CELLS[1] * _MICRO_CELL, modulus, permittivity, piezo_e,
                                bar._DENSITY, 1)
    omega, mass = _TWO_PI * expected['frequency'][0], expected['mass'][0] * _MICRO_DEPTH
    weight = np.sin(math.pi * np.arange(n_x) / (n_x - 1)) ** 2
    strain = float(np.diff(expected['shape'][0]) / _MICRO_CELL @ weight / weight.sum())
    optical_omega = C0 * _optical_wavenumber()
    g0 = 0.5 * optical_omega * _EPS_OPTICAL * _P12 * strain * math.sqrt(HBAR / (2.0 * mass * omega)) / _TWO_PI
    checks.add_relative('g0', abs(float(_column(results.result('solid', 'g0'), 'g0')[0])), g0, _G0_TOLERANCE)
    motional = (expected['charge'][0] * _MICRO_DEPTH) ** 2 / (mass * omega ** 2)
    g_em = 0.5 * omega * math.sqrt(motional / _MICRO_CAPACITANCE) / _TWO_PI
    gamma = omega / _QUALITY / _TWO_PI
    for name, escape in (('resonator', _KAPPA_E_EXTERNAL / _KAPPA_E), ('line', 1.0)):
        result = results.result('solid', name)
        g_om = g0 * math.sqrt(result['photon_number'])
        if name == 'resonator':
            checks.add_relative('coupling_rate', abs(result['electromechanical_coupling_rate']), g_em,
                                _DISCRETE_TOLERANCE)
            microwave = 4.0 * g_em ** 2 / (_KAPPA_E * gamma)
        else:
            microwave = result['line_linewidth'] / gamma
            load = omega * permittivity * _MICRO_CELLS[1] / n_x * _MICRO_DEPTH * _LINE
            checks.add_relative('line_linewidth', result['line_linewidth'],
                                motional * omega ** 2 * _LINE / (1.0 + load ** 2) / _TWO_PI, _DISCRETE_TOLERANCE)
        light = 4.0 * g_om ** 2 / (_KAPPA_O * gamma)
        total = 1.0 + microwave + light
        checks.add_relative(f'{name}_cooperativity_optical', result['cooperativity_optical'], light,
                            3.0 * _G0_TOLERANCE)
        checks.add_relative(f'{name}_peak_efficiency', result['peak_efficiency'],
                            escape * _KAPPA_O_EXTERNAL / _KAPPA_O * 4.0 * microwave * light / total ** 2,
                            _SPECTRUM_TOLERANCE)
        checks.add_relative(f'{name}_bandwidth', result['bandwidth'], gamma * total, _BANDWIDTH_TOLERANCE)
        shares = result['noise_by_input_up']
        checks.add_relative(f'{name}_bath_noise', shares['solid:1_bath'], result['occupation'] / (escape * microwave),
                            _SPECTRUM_TOLERANCE)
        series = result['series']
        efficiency = np.asarray(series['conversion_efficiency'])
        checks.add_relative(f'{name}_axis_on_peak', float(efficiency.max()), result['peak_efficiency'], 1e-3)
        checks.add_error(f'{name}_commutators', result['output_commutator_error'], _COMMUTATOR_TOLERANCE)
        checks.add('noise_above_bath', result['added_noise_up'] >= shares['solid:1_bath'],
                   value=result['added_noise_up'])
    summary = results.summary()['quantum']['transducers']
    checks.add('summary', [entry['feature'] for entry in summary] == ['resonator', 'line'], value=summary)
    return checks.result()


# ---- piezo_transducer_validation ----
def _check_validation(results_by_name):
    """The model validates without errors; each wrong variant gives its error."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    registry = get_registry()
    checks = SubChecks()

    def errors(change=None):
        spec = _transducer_spec()
        solid = next(physics for physics in spec.physics if physics.name == 'solid')
        optics = next(physics for physics in spec.physics if physics.name == 'em')
        if change is not None:
            change(spec, solid, {feature.name: feature for feature in solid.features + optics.features})
        return [issue.message for issue in validate(spec, registry) if issue.level == 'error']

    def refused(name, text, change):
        messages = errors(change)
        checks.add(name, any(text in message for message in messages), value=messages)

    def switch_off(*names):
        def change(spec, solid, features):
            for name in names:
                features[name].enabled = False
        return change

    def params(name, **values):
        def change(spec, solid, features):
            features[name].params = {**features[name].params, **values}
        return change
    clean = errors()
    checks.add('model_valid', not clean, value=clean)
    refused('unknown_electrode', 'no enabled electrode', params('circuit', electrode='plate'))
    refused('floating_electrode', 'set voltage', params('drive', connection='floating'))
    refused('single_electrode', 'only voltage electrode', switch_off('ground'))
    refused('capacitance_and_impedance', 'not both', params('circuit', impedance=100.0))
    refused('no_resonator', 'total_capacitance or impedance', params('circuit', total_capacitance=None))
    refused('no_external_linewidth', 'external_linewidth > 0', params('resonator', external_linewidth=0.0))
    refused('no_circuit', 'electrode and its circuit', switch_off('circuit'))
    refused('no_drive', 'needs an enabled cavity_drive', switch_off('laser'))
    refused('no_bath', 'needs an enabled mechanical_bath', switch_off('bath'))
    refused('squeezed_light', 'phase-insensitive', params('laser', input_state='squeezed', squeezing_db=3.0))

    def mirrored(spec, solid, features):
        # an optical mirror face without a Symmetry feature of the solid
        next(physics for physics in spec.physics if physics.name == 'em').settings['bc_y_lo'] = 'symmetric'
    refused('mirror_plane', 'draw the full structure', mirrored)
    return checks.result()


# ---- solid_piezo_mirror_planes: half of an aluminium nitride film with a pad and its mirror pad ----
# c along y, plane y_hi through the middle of the film: the crystal reverses e there, so phi is odd and the pads are at
# +V / -V. The full model has the image pad as the second terminal of the circuit. The tensor mesh repeats across the
# plane, so both give the same discrete numbers.
_FILM_CELL, _FILM_CELLS = 62.5e-9, 16   # m; the drawn half: 16 x 16 cells
_FILM_TARGET = 3e9                      # Hz
_MIRROR_TOLERANCE = 1e-6                # relative
# class of the planes normal to x, y, z (1 even, -1 odd, 0 none) at an euler_deg (tables of the crystal classes)
_PLANE_CLASSES = (('aluminum_nitride', (0.0, 0.0, 0.0), (1, 1, -1)), ('aluminum_nitride', (0.0, 3.0, 0.0), (1, 0, 0)),
                  ('lithium_niobate', (0.0, 0.0, 0.0), (1, 0, 0)), ('lithium_niobate', (90.0, 90.0, 30.0), (0, 0, 1)),
                  ('quartz', (0.0, 0.0, 0.0), (-1, 0, 0)), ('gallium_arsenide', (0.0, 0.0, 0.0), (-1, -1, -1)),
                  ('gallium_arsenide', (45.0, 0.0, 0.0), (1, 1, -1)))


def _film_spec(full):
    side = _FILM_CELLS * _FILM_CELL
    top = 2.0 * side if full else side
    pads = {'pad': (0.25 * side, 0.5 * side), **({'image': (1.5 * side, 1.75 * side)} if full else {})}
    boxes = {'film': (0.75 * side, 0.5 * side, top - 0.5 * side if full else top),
             **{name: (0.25 * side, *span) for name, span in pads.items()}}
    features = [FeatureSpec('anchor', 'fixed', ['x_lo']), FeatureSpec('modes', 'resonance_table'),
                *(FeatureSpec(f'{name}_electrode', 'electrode_domain', [name], {'connection': 'voltage'})
                  for name in pads),
                FeatureSpec('circuit', _FEATURE, params={'electrode': 'pad_electrode', 'length': 1e-6,
                                                         'total_capacitance': 1e-14})]
    if not full:
        features.append(FeatureSpec('mirror', 'symmetry', ['y_hi']))
    entry = {'model': 'crystal', 'crystal': 'aluminum_nitride', 'euler_deg': [0.0, 0.0, 0.0]}
    return ModelSpec(
        title=f"Self-test: piezoelectric film, {'full' if full else 'half'} model",
        domain=DomainSpec(size_x=side, size_y=top),
        geometry=[GeometrySpec(name, 'rectangle', {'x0': 0.0, 'x1': width, 'y0': low, 'y1': high})
                  for name, (width, low, high) in boxes.items()],
        materials=[MaterialSpec('nitride', dispersion=[entry], selection=['film']),
                   MaterialSpec('metal', selection=list(pads),
                                properties={'youngs_modulus': 70e9, 'poisson_ratio': 0.35, 'rho': 2700.0})],
        physics=[PhysicsSpec('solid', 'solid_mechanics', features=features,
                             settings={'piezoelectric': True, 'target_frequency': _FILM_TARGET})],
        mesh=MeshSpec(mode='uniform', dx=_FILM_CELL), solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 8 if full else 2}))


def _check_mirror_planes(results_by_name):
    """Every column of the half model's coupling table against the same mode of the full one; the class table."""
    from ...materials.crystal_tensors import full_crystal, mirror_violation
    from .piezo_mirror import shared_class
    checks = SubChecks()
    half, full = (results_by_name[name].result('solid', 'circuit') for name in ('half', 'full'))
    frequencies = _column(full, 'frequency')
    for number, frequency in enumerate(_column(half, 'frequency')):
        twin = int(np.argmin(np.abs(frequencies - frequency)))
        for name in half['columns'][1:]:
            measured, expected = abs(_column(half, name)[number]), abs(_column(full, name)[twin])   # sign: free
            checks.add_relative(f'mode_{number + 1}_{name}', measured, expected, _MIRROR_TOLERANCE)
    for crystal, euler_deg, expected in _PLANE_CLASSES:
        properties = full_crystal({'model': 'crystal', 'crystal': crystal, 'plane': 'full',
                                   'euler_deg': list(euler_deg)}).properties
        stiffness = {name: value for name, value in properties.items() if name[0] == 'c'}
        found = tuple(0 if mirror_violation(stiffness, axis)[1] else shared_class([(crystal, properties)], axis)[0] or 0
                      for axis in range(3))
        checks.add(f'classes_{crystal}_{euler_deg}', found == expected, value=found, expected=expected)
    return checks.result()


_BAR_CASE = SelfTestCase(
    name='solid_piezo_electromechanical_coupling',
    label='Solid mechanics: coupling of a piezoelectric bar to a microwave circuit',
    description=f'eigenfrequency study (cpu) of {bar._BAR_TEXT}, {_DEPTH * 1e3:g} mm deep, with '
                f'electromechanical_coupling on the drive. Charge, mass, clamped and motional capacitance, '
                f'k_eff^2, coupling rate to a {_TOTAL_CAPACITANCE * 1e12:g} pF resonator in tune and decay into '
                f'a {_LINE:g} Ohm line of every mode against the exact discrete bar (theta = -e W / L at the '
                f'free end; {_DISCRETE_TOLERANCE:g}); k_eff^2 and the coupling rate against the solved '
                f'open and short frequencies ({_ROUTE_TOLERANCE:g}: the other modes). Tolerances '
                'uncalibrated. error = number of failed sub-checks, tolerance 0.',
    specs=_bar_specs, check=_check_bar)
_TRANSDUCER_CASE = SelfTestCase(
    name='quantum_noise_transducer_model',
    label='Quantum noise: piezoelectric bar as a microwave-to-optical transducer',
    description='quantum_noise study (cpu, 20 x 10 cells) of a piezoelectric bar that fills a closed em_fdfd_ez '
                f'cavity: g0 of the piezoelectric mode against the exact discrete photoelastic overlap '
                f'({_G0_TOLERANCE:g}); with a microwave resonator and with a 50 Ohm line on the electrode the '
                f'coupling, the peak efficiency eta_e eta_o 4 C_em C_om / (1 + C_em + C_om)^2 and the noise of the '
                f'vibration bath ({_SPECTRUM_TOLERANCE:g}), the bandwidth ({_BANDWIDTH_TOLERANCE:g}) and the output '
                'commutators. Tolerances uncalibrated. error = number of failed sub-checks, tolerance 0.',
    specs=lambda: {'transducer': _transducer_spec()}, check=_check_transducer)
_VALIDATION_CASE = SelfTestCase(
    name='piezo_transducer_validation',
    label='Quantum noise: refusals of the microwave-to-optical transducer',
    description='Validation only (no run): the transducer model has no error; a missing, floating or single electrode, '
                'capacitance with impedance, no resonator, no external linewidth, no circuit, drive or bath, squeezed '
                'drive light and a mirror plane each give their error. error = number of failed sub-checks, tolerance '
                '0.',
    specs=no_runs, check=_check_validation)
_MIRROR_CASE = SelfTestCase(
    name='solid_piezo_mirror_planes',
    label='Solid mechanics: half model of a piezoelectric film with an odd potential',
    description='eigenfrequency study (cpu, 16 x 16 cells) of half an aluminium nitride film with a metal pad, a '
                'symmetry face through the middle of the film (the potential is odd there), against the full film with '
                'both pads (16 x 32 cells): frequency, charge, mass, capacitances, k_eff^2 and circuit columns of '
                f'electromechanical_coupling ({_MIRROR_TOLERANCE:g}); the planes that cuts of aluminium nitride, '
                'lithium niobate, quartz and gallium arsenide allow, and their class. error = number of failed '
                'sub-checks, tolerance 0.',
    specs=lambda: {'half': _film_spec(False), 'full': _film_spec(True)}, check=_check_mirror_planes)
ELECTROMECHANICAL_CASES = (_BAR_CASE, _TRANSDUCER_CASE, _VALIDATION_CASE, _MIRROR_CASE)
ELECTROMECHANICAL_3D_CASES = (SelfTestCase(
    name='solid_fem3d_electromechanical_coupling',
    label='Solid mechanics 3D: coupling of a lithium niobate thickness mode to a microwave circuit',
    description='eigenfrequency study on builtin tetrahedra (quadratic) of the lithium niobate thickness bar of '
                'solid_fem3d_piezo_thickness_modes, shorted: electrode charge, mass, clamped and motional capacitance '
                'and the coupling rate of mode 1 to a 10 kOhm resonator in tune against the continuum '
                f'({_THICKNESS_TOLERANCE:g}, uncalibrated). error = number of failed sub-checks, tolerance 0.',
    specs=_thickness_specs, check=_check_thickness),)
