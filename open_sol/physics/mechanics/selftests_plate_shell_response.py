"""Self-tests of the plate and shell modes at a target and of their frequency response (definition_plate registers
them): modes with the target exactly on an eigenfrequency against a dense eigen solve; the driven plate against the
modal series of the Mindlin plate; the flat shell, reduced sweeps, damping models and the static limit against each
other; layered plates and shells (losses, reciprocity of force and voltage, charge); the shell about a prestressed or
deformed state against the plate's prestress and the slope of the static curve."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, LOAD_PATH_STUDY, STATIONARY_STUDY,
                             SelfTestCase)
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_PHYSICS = 'structure'
_PLATE, _SHELL = 'plate', 'shell'   # = PLATE_TYPE_NAME, SHELL_TYPE_NAME (selftests import no definition)
_FACES = ['x_lo', 'x_hi', 'y_lo', 'y_hi']
_SIDE, _THICKNESS = 1.0, 0.01
_YOUNGS, _POISSON, _RHO = (float32_value(value) for value in (70e9, 0.3, 2700.0))


def _spec(title, type_name, features, study, settings=None, cells=8, properties=None):
    """A square plate / flat shell a x a, aluminium, triangles a / cells, a centre point, cpu backend."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=_SIDE, size_y=_SIDE),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5 * _SIDE, 'y': 0.5 * _SIDE})],
        materials=[MaterialSpec('aluminium', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                         'rho': _RHO, **(properties or {})}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, type_name, settings={'thickness': _THICKNESS, **(settings or {})},
                             features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SIDE / cells)],
        solver_defaults=cpu_defaults(), study=study)


# ---- plate_modes_at_target: the solver's own K, M of a simply supported plate, dense LAPACK as the reference.
_DENSE_TOLERANCE = 1e-8      # of omega^2: dense eigh of a pencil spread over ~10 decades loses about as many digits
_N_MODES = 4


def _target_specs():
    return {'modes': _spec('plate modes at a target', _PLATE,
                           [FeatureSpec('edges', 'simply_supported', list(_FACES))],
                           StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _N_MODES}))}


def _check_target(results_by_name):
    import scipy.linalg

    from .plate_shell_dynamics import restrict, shift_invert_modes
    checks = SubChecks()
    solver = results_by_name['modes'].session.physics[_PHYSICS]
    free = np.flatnonzero(~solver.held)

    def dense(dofs):
        return scipy.linalg.eigh(solver.stiffness[dofs][:, dofs].toarray(), solver.mass[dofs][:, dofs].toarray(),
                                 eigvals_only=True)

    def compare(name, omegas, values, shift):
        nearest = values[np.argsort(np.abs(values - shift), kind='stable')][:_N_MODES]
        checks.add_error(name, np.max(np.abs(np.asarray(omegas) ** 2 / nearest - 1.0)), _DENSE_TOLERANCE)

    reference = dense(free)
    compare('lowest modes', [mode.omega for mode in solver.eigen_solve.resonances], reference, 0.0)
    for index in (0, 5):   # exactly on the first mode; on one with neighbours on either side
        # the target the solver squares again: as near to the eigenvalue as a float64 frequency gets
        solver.target_frequency = math.sqrt(reference[index]) / (2.0 * math.pi)
        modes = solver.solve_eigenfrequencies(_N_MODES).resonances
        compare(f'target on mode {index + 1}', [mode.omega for mode in modes], reference,
                (2.0 * math.pi * solver.target_frequency) ** 2)
        checks.add_relative(f'mode {index + 1} comes first', modes[0].frequency, solver.target_frequency,
                            _DENSE_TOLERANCE)
    solver.target_frequency = modes[0].frequency   # the solver's own number, typed back in
    checks.add_relative('its own frequency as the target', solver.solve_eigenfrequencies(1).resonances[0].frequency,
                        modes[0].frequency, _DENSE_TOLERANCE)
    # a free plate: refused at 0 Hz, its elastic modes at a target
    stiffness, mass = solver.stiffness.tocsr(), solver.mass.tocsr()
    everything = np.arange(stiffness.shape[0])
    checks.add_raises('free plate at 0 Hz', lambda: shift_invert_modes(stiffness, mass, 2, 0.0, 'plate', 'free'))
    elastic = dense(everything)[3:]   # three rigid motions
    shift = 1.01 * elastic[2]
    values, _ = shift_invert_modes(restrict(stiffness, everything), mass, 2, shift, 'plate', 'free')
    checks.add_error('free plate at a target',
                     np.max(np.abs(values / elastic[np.argsort(np.abs(elastic - shift))[:2]] - 1.0)), _DENSE_TOLERANCE)
    return checks.result()


# ---- shared pieces of the frequency_response cases
_PRESSURE, _LOSS = 1e3, float32_value(0.05)   # the material arrays are float32
_F11 = 49.0                  # Hz, about the first resonance of the plate
_EXACT = 1e-9                # two ways to the same linear system


def _response(frequencies, **settings):
    return StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': list(frequencies), **settings})


def _probe(name='centre'):
    return FeatureSpec('u', 'frequency_probe', [name])


def _phasor(results, component, feature='u'):
    series = results.result(_PHYSICS, feature)['series']
    return np.asarray(series[f'{component}_re']) + 1j * np.asarray(series[f'{component}_im'])


def _table(results, feature, column):
    table = results.result(_PHYSICS, feature)
    rows = np.asarray(table['rows'], dtype=np.float64)
    return rows[:, table['columns'].index(f'{column}_re')] + 1j * rows[:, table['columns'].index(f'{column}_im')]


def _worst(measured, expected) -> float:
    return float(np.max(np.abs(np.asarray(measured) / np.asarray(expected) - 1.0)))


def _hard_support(type_name, pinned='pinned'):
    """The hard simple support of a plate or a flat shell."""
    if type_name == _PLATE:
        return [FeatureSpec('edges', 'simply_supported', list(_FACES))]
    return [FeatureSpec('edges', pinned, list(_FACES)),
            FeatureSpec('turn_x', 'constraint', ['x_lo', 'x_hi'], {'theta_x': True}),
            FeatureSpec('turn_y', 'constraint', ['y_lo', 'y_hi'], {'theta_y': True})]


def _pressure(value=_PRESSURE, **params):
    return FeatureSpec('load', 'pressure', ['all'], {'pressure': value, **params})


# ---- plate_response_navier: loss factor and Rayleigh damping together, meshes a / 12 and a / 24 extrapolated in h^2.
_SERIES_FREQUENCIES = (5.0, 47.0, _F11, 60.0, 150.0)
_RAYLEIGH = {'rayleigh_alpha': 6.0, 'rayleigh_beta': 1e-4}
_SERIES_TOLERANCE = 5e-3     # of the extrapolated amplitude: h^4 terms, largest above the first resonance
_BALANCE_TOLERANCE = 1e-8    # total reaction against the momentum of the consistent mass


def _navier_response(frequency, terms=79) -> complex:
    """Centre deflection of the hard simply supported Mindlin plate under q e^(j omega t): the 2 x 2 system of (w, psi),
    beta = -psi grad(shape), of every sine term, with the shear, bending and both inertia terms."""
    omega = 2.0 * math.pi * frequency
    odd = np.arange(1, terms + 1, 2, dtype=np.float64)
    m, n = np.meshgrid(odd, odd, indexing='ij')
    wave = math.pi ** 2 * (m ** 2 + n ** 2) / _SIDE ** 2
    stiff = 1.0 + 1j * _LOSS + 1j * omega * _RAYLEIGH['rayleigh_beta']
    inertia = omega ** 2 - 1j * omega * _RAYLEIGH['rayleigh_alpha']
    shear = stiff * 5.0 / 6.0 * _YOUNGS / (2.0 * (1.0 + _POISSON)) * _THICKNESS
    bending = stiff * _YOUNGS * _THICKNESS ** 3 / (12.0 * (1.0 - _POISSON ** 2))
    load = 16.0 * _PRESSURE / (math.pi ** 2 * m * n)
    turn = bending * wave + shear - inertia * _RHO * _THICKNESS ** 3 / 12.0   # psi = shear w / turn
    deflection = load / (shear * wave * (1.0 - shear / turn) - inertia * _RHO * _THICKNESS)
    return complex(np.sum(deflection * np.sin(0.5 * math.pi * m) * np.sin(0.5 * math.pi * n)))


def _series_specs():
    def spec(cells, *load):
        return _spec(f'plate response, a / {cells}', _PLATE, [*_hard_support(_PLATE), *load, _probe()],
                     _response(_SERIES_FREQUENCIES), _RAYLEIGH, cells, {'mechanical_loss_factor': _LOSS})
    return {'coarse': spec(12, _pressure()), 'fine': spec(24, _pressure()),
            'shaken': spec(12, FeatureSpec('base', 'base_acceleration', [],
                                           {'a_z': -_PRESSURE / (_RHO * _THICKNESS)}))}


def _check_series(results_by_name):
    checks = SubChecks()
    expected = np.array([_navier_response(frequency) for frequency in _SERIES_FREQUENCIES])
    coarse, fine, shaken = (_phasor(results_by_name[name], 'w') for name in ('coarse', 'fine', 'shaken'))
    # 1 / w is a dynamic stiffness, linear in the h^2 error of K and M also on a resonance, where w is not
    errors = np.abs((4.0 / fine - 1.0 / coarse) / 3.0 * expected - 1.0)
    for frequency, error, raw in zip(_SERIES_FREQUENCIES, errors, np.abs(fine / expected - 1.0)):
        checks.add_error(f'series at {frequency:g} Hz', float(error), _SERIES_TOLERANCE, mesh_error=float(raw))
    checks.add_error('base acceleration as the pressure -rho h a', _worst(shaken, coarse), _EXACT)
    # the last frequency: sum of the reactions = -(load) - (omega^2 - j omega alpha) 1.M w, and the shown fields
    results = results_by_name['coarse']
    solver = results.session.physics[_PHYSICS]
    omega = 2.0 * math.pi * _SERIES_FREQUENCIES[-1]
    displacement = solver._shown + 1j * solver.shown_response.imaginary
    momentum = (omega ** 2 - 1j * omega * _RAYLEIGH['rayleigh_alpha']) * (solver.mass @ displacement)[0::3].sum()
    checks.add_error('reaction balance', _worst(_table(results, 'edges', 'F_z')[-1],
                                                -(_PRESSURE * _SIDE ** 2 + momentum)), _BALANCE_TOLERANCE)
    fields = {name: np.asarray(results.field(f'{_PHYSICS}.{name}', native=True).values, dtype=np.float64)
              for name in ('w', 'w_im', 'w_abs')}
    peak = float(np.max(fields['w_abs']))
    checks.add_error('|w| of the shown fields', float(np.max(np.abs(np.hypot(fields['w'], fields['w_im'])
                                                                    - fields['w_abs']))) / peak, 0.05)
    checks.add_relative('largest |w| shown', peak, float(np.max(np.abs(displacement[0::3]))), 0.1)
    return checks.result()


# ---- shell_response_flat: plate = flat shell; reduced sweeps = direct; eta = omega beta at one frequency; f -> 0.
_SWEEP = tuple(float(value) for value in np.linspace(20.0, 180.0, 7))
_MATCH_TOLERANCE = 1e-6      # the bending block is the plate's (as selftests_shell)
_REDUCED_TOLERANCE = 1e-6
_MODAL_TOLERANCE = 1e-3      # the modes left out, beyond the static correction


def _flat_specs():
    loss = {'mechanical_loss_factor': _LOSS}

    def spec(type_name, study, settings=None, properties=loss):
        probe = _probe() if study.type == FREQUENCY_RESPONSE_STUDY else FeatureSpec(
            'u', f'{type_name}_probe', ['centre'], {'component': 'u_z'})
        return _spec(f'{type_name} response', type_name, [*_hard_support(type_name), _pressure(), probe], study,
                     settings, properties=properties)
    return {'plate': spec(_PLATE, _response(_SWEEP)), 'shell': spec(_SHELL, _response(_SWEEP)),
            'adaptive': spec(_SHELL, _response(_SWEEP, sweep_method='adaptive', rom_tolerance=1e-9)),
            'modal': spec(_SHELL, _response(_SWEEP, sweep_method='modal')),
            'rayleigh': spec(_SHELL, _response((_F11,)), {'rayleigh_beta': _LOSS / (2.0 * math.pi * _F11)}, {}),
            'hysteretic': spec(_SHELL, _response((_F11,))),
            'slow': spec(_SHELL, _response((1e-3,)), properties={}),
            'static': spec(_SHELL, StudySpec(type=STATIONARY_STUDY), properties={})}


def _check_flat(results_by_name):
    checks = SubChecks()
    direct = _phasor(results_by_name['shell'], 'u_z')
    checks.add_error('flat shell = plate', _worst(direct, _phasor(results_by_name['plate'], 'w')), _MATCH_TOLERANCE)
    checks.add_error('adaptive sweep', _worst(_phasor(results_by_name['adaptive'], 'u_z'), direct),
                     _REDUCED_TOLERANCE)
    checks.add_error('modal sweep', _worst(_phasor(results_by_name['modal'], 'u_z'), direct), _MODAL_TOLERANCE)
    checks.add_error('eta = omega beta', _worst(_phasor(results_by_name['rayleigh'], 'u_z'),
                                                _phasor(results_by_name['hysteretic'], 'u_z')), _EXACT)
    static = float(np.asarray(results_by_name['static'].result(_PHYSICS, 'u')['values'])[-1])
    checks.add_error('f -> 0', _worst(_phasor(results_by_name['slow'], 'u_z'), static), 1e-7)
    solver = results_by_name['slow'].session.physics[_PHYSICS]
    checks.add_raises('0 Hz', lambda: solver.solve_frequency_response(0.0))
    # undamped, driven on its own first eigenfrequency (as computed): the amplitude would be round-off
    resonance = solver.solve_eigenfrequencies(1).resonances[0].frequency
    checks.add_raises('undamped resonance', lambda: solver.solve_frequency_response(resonance))
    solver._pressures.clear()
    solver._dirty = True
    checks.add_raises('nothing drives', lambda: solver.solve_frequency_response(1.0))
    _check_refused_models(checks)
    _check_coupled_force(checks)
    _check_estimates(checks, results_by_name)
    return checks.result()


def _check_estimates(checks, results_by_name):
    """Memory and time recipes: a complex factor only with damping, one factor per frequency of a direct sweep."""
    from ...model.meshing import estimate_memory
    from ...model.schema import get_registry
    from ...model.selftests_time import _synthetic_profile
    from ...model.time_estimate import estimate_time
    registry, profile = get_registry(), _synthetic_profile()
    for name in ('plate', 'shell', 'adaptive', 'slow', 'rayleigh'):
        spec, kind = results_by_name[name].spec, 'real' if name == 'slow' else 'complex'
        labels = [label for label, _ in estimate_memory(spec, {}, registry).host_items]
        estimate, message = estimate_time(spec, {}, registry, profile=profile, per_run=True)
        counts = [item.count for item in estimate.items if 'LU of the driven operator' in item.label]
        solves = len(spec.study.settings['frequencies'])
        checks.add(f'estimates {name}', any(f'{kind} SuperLU factor of a frequency' in label for label in labels)
                   and len(counts) == 1 and (counts[0] == solves or name == 'adaptive'), value=[labels, counts, message])


def _check_refused_models(checks):
    """Validation: a fluid film, a constant load without a static state for it."""
    from ...model.validate import validate
    for name, type_name, extra, words in (
            ('fluid film', _PLATE, [FeatureSpec('film', 'fluid_film', ['all'])], 'cannot include its fluid_film'),
            ('constant load alone', _SHELL, [_pressure(constant_load=True)], 'changes nothing here')):
        spec = _spec(name, type_name, [*_hard_support(type_name), *extra], _response((1.0,)))
        errors = [issue.message for issue in validate(spec) if issue.level == 'error']
        checks.add(name, len(errors) == 1 and words in errors[0], value='; '.join(errors))


def _check_coupled_force(checks):
    """Validation of a magnetic force on a plate and a shell: a drive unless constant_coupled_loads, which needs a
    static state; felt by the modes of the loaded shell; the only load of a load path."""
    from ...model.validate import validate
    kept, stressed, large = {'constant_coupled_loads': True}, {'prestressed_modes': True}, {'large_deflection': True}
    response, modes, path = (StudySpec(type=name) for name in (FREQUENCY_RESPONSE_STUDY, EIGENFREQUENCY_STUDY,
                                                               LOAD_PATH_STUDY))
    drive, alone = 'acts as an amplitude', 'kept constant by constant_coupled_loads, changes nothing here'
    no_load, nothing_left, unread = 'takes no load', 'no load to raise', 'constant_coupled_loads has no effect'
    texts = (drive, alone, no_load, nothing_left, unread)
    for name, type_name, study, settings, expected in (
            ('plate driven', _PLATE, response, {}, {drive}), ('shell driven', _SHELL, response, {}, {drive}),
            ('shell, constant', _SHELL, response, {**kept, **stressed}, set()),
            ('shell, constant alone', _SHELL, response, kept, {alone}),
            ('modes', _SHELL, modes, kept, {no_load, unread}),
            ('modes of the loaded shell', _SHELL, modes, stressed, set()),
            ('modes of the bent shell', _SHELL, modes, large, set()), ('path', _SHELL, path, large, set()),
            ('path, constant', _SHELL, path, {**large, **kept}, {nothing_left})):
        spec = _spec(name, type_name, _hard_support(type_name), study, settings)
        spec.physics.append(PhysicsSpec('currents', 'electric_currents'))
        spec.couplings.append(CouplingSpec('force', 'currents_sheet_lorentz_force', 'currents', _PHYSICS,
                                           params={'conductor_thickness': 1e-3, 'B_x': 1.0}))
        messages = [issue.message for issue in validate(spec)]
        found = {text for text in texts if any(text in message for message in messages)}
        checks.add(f'coupled force: {name}', found == expected, value=sorted(found))


# ---- laminate_response: three layers with their own loss factors against one homogeneous layer with the average of the
# section; a piezoelectric film: u(point) per voltage = -charge per force (reciprocity) with losses at a resonance.
_LAYER_LOSS = (0.02, 0.08, 0.03)
_LAYER_TOLERANCE = 1e-3      # on resonance: the shear (6e-4 of the energy at h / a = 1 / 100) has another loss average
_LAYER_CELLS = 24            # coarse elements hold several times more shear energy than the plate: 5e-3 at a / 8
_VOLTAGE, _FORCE = 20.0, 3.0
_FILM_FREQUENCIES = (10.0, 52.0)
_RECIPROCITY = 1e-8


def _layer(name, thickness, **params):
    return FeatureSpec(name, 'layer', ['all'], {'thickness': thickness, **params})


def _film_layers(losses=(0.01, 0.04), **params):
    return [_layer('base', _THICKNESS, loss_factor=losses[0]),
            _layer('film', 0.2 * _THICKNESS, constants='isotropic', E=60e9, nu=0.31, rho=7600.0, loss_factor=losses[1],
                   piezoelectric='d31', d_31=-1.7e-10, relative_permittivity=1500.0, **params)]


def _charge_specs():
    third, lossy = _THICKNESS / 3.0, (10.0, _F11)
    weights = np.array([26.0, 1.0]) / 27.0   # int z^2 of the outer layers and of the middle one
    outer = 0.5 * (_LAYER_LOSS[0] + _LAYER_LOSS[2])
    specs = {
        'three': _spec('three lossy layers', _PLATE,
                       [*_hard_support(_PLATE), *(_layer(f'layer_{index}', third, loss_factor=loss)
                                                  for index, loss in enumerate(_LAYER_LOSS)), _pressure(), _probe()],
                       _response(lossy), cells=_LAYER_CELLS),
        'one': _spec('one lossy layer', _PLATE, [*_hard_support(_PLATE), _pressure(), _probe()], _response(lossy),
                     cells=_LAYER_CELLS,
                      properties={'mechanical_loss_factor': float(weights @ (outer, _LAYER_LOSS[1]))})}
    charge = FeatureSpec('electrodes', 'layer_charge', [], {'layer': 'film'})
    for type_name, clamp, force in ((_PLATE, 'clamped', {'force': _FORCE}), (_SHELL, 'fixed', {'f_z': _FORCE})):
        edge = FeatureSpec('edge', clamp, ['x_lo'])
        push = FeatureSpec('push', 'point_force', ['centre'], force)
        specs[f'{type_name}_voltage'] = _spec(f'{type_name} driven by a film', type_name, [
            edge, *_film_layers(voltage=_VOLTAGE), charge, _probe()], _response(_FILM_FREQUENCIES))
        specs[f'{type_name}_force'] = _spec(f'{type_name} pushed', type_name, [
            edge, *_film_layers(), push, charge, _probe()], _response(_FILM_FREQUENCIES))
    specs['slow'] = _spec('film at low frequency', _SHELL, [
        FeatureSpec('edge', 'fixed', ['x_lo']), *_film_layers(voltage=_VOLTAGE), charge], _response((1e-3,)))
    specs['static'] = _spec('film at rest', _SHELL, [
        FeatureSpec('edge', 'fixed', ['x_lo']), *_film_layers(voltage=0.25 * _VOLTAGE, bias_voltage=0.75 * _VOLTAGE),
        charge], StudySpec(type=STATIONARY_STUDY))
    return specs


def _check_charge(results_by_name):
    checks = SubChecks()
    checks.add_error('loss factors of three layers', _worst(_phasor(results_by_name['three'], 'w'),
                                                            _phasor(results_by_name['one'], 'w')), _LAYER_TOLERANCE)
    for type_name, component in ((_PLATE, 'w'), (_SHELL, 'u_z')):
        per_voltage = _phasor(results_by_name[f'{type_name}_voltage'], component) / _VOLTAGE
        per_force = _table(results_by_name[f'{type_name}_force'], 'electrodes', 'charge') / _FORCE
        checks.add_error(f'{type_name}: reciprocity', _worst(per_voltage, per_force), _RECIPROCITY,
                         deflection_per_volt=float(np.max(np.abs(per_voltage))))
    driven = results_by_name[f'{_SHELL}_voltage']
    checks.add_error('admittance', _worst(_table(driven, 'electrodes', 'admittance'),
                                          2j * math.pi * np.array(_FILM_FREQUENCIES)
                                          * _table(driven, 'electrodes', 'charge') / _VOLTAGE), _EXACT)
    checks.add('passive', bool(np.all(_table(driven, 'electrodes', 'admittance').real > 0.0)))
    static = results_by_name['static'].result(_PHYSICS, 'electrodes')['charge']
    checks.add_error('charge at f -> 0 (bias + voltage at rest)',
                     float(abs(_table(results_by_name['slow'], 'electrodes', 'charge')[0].real / static - 1.0)), 2e-3)
    return checks.result()


# ---- shell_response_static_state: K + K_sigma of a film stress = the plate's given prestress; the slow response about
# a large deflection = the slope of the static curve, for the pressure and for the voltage of a film.
_TENSION = 40e3              # N/m
_BASE_PRESSURE, _BIAS = 4e5, 300.0
_PRESSURE_STEP, _VOLTAGE_STEP = 400.0, 3.0
_SLOPE_TOLERANCE = 1e-5      # central difference of the static curve


def _state_specs():
    layer = _layer('sheet', _THICKNESS, stress_1=_TENSION / _THICKNESS)
    frequencies = (10.0, 70.0)
    lossy = {'mechanical_loss_factor': _LOSS}
    specs = {
        'plate': _spec('plate under tension', _PLATE, [*_hard_support(_PLATE), _pressure(), _probe()],
                       _response(frequencies), {'prestress_n_xx': _TENSION, 'prestress_n_yy': _TENSION},
                       properties=lossy),
        'shell': _spec('stretched shell', _SHELL, [*_hard_support(_SHELL), layer, _pressure(), _probe()],
                       _response(frequencies), {'prestressed_modes': True}, properties=lossy)}
    thin = {'large_deflection': True, 'newton_tolerance': 1e-11}

    def bent(study, pressure=_BASE_PRESSURE, bias=_BIAS, voltage=0.0, drive=None):
        features = [FeatureSpec('edges', 'fixed', list(_FACES)), 
                    # lossless: Re of 1 / (1 + j eta) is not 1
                    *_film_layers((0.0, 0.0), voltage=voltage, bias_voltage=bias),
                    _pressure(pressure, constant_load=True)]
        if drive:
            features.append(FeatureSpec('drive', 'pressure', ['all'], {'pressure': drive}))
        features.append(_probe() if study.type == FREQUENCY_RESPONSE_STUDY else
                        FeatureSpec('u', 'shell_probe', ['centre'], {'component': 'u_z'}))
        return _spec('bent shell', _SHELL, features, study, thin)
    slow, static = _response((1e-3,)), StudySpec(type=STATIONARY_STUDY)
    specs['pressure_drive'] = bent(slow, drive=1.0)
    specs['voltage_drive'] = bent(slow, voltage=1.0)
    for sign, name in ((1.0, 'up'), (-1.0, 'down')):
        specs[f'pressure_{name}'] = bent(static, pressure=_BASE_PRESSURE + sign * _PRESSURE_STEP)
        specs[f'voltage_{name}'] = bent(static, bias=_BIAS + sign * _VOLTAGE_STEP)
    return specs


def _check_constant_coupled(checks, solver):
    """Half of the constant pressure replaced by a coupled load that stays constant: the same drive and response; as a
    load path the coupled load stands in the start state, not in the scaled part."""
    record = solver.frequency_probes[0][0]

    def deflection():
        return record._rows[-1][record.components.index('u_z')]
    expected = deflection()
    solver._pressures = [(0.5 * pressure if constant else pressure, factor, constant)
                         for pressure, factor, constant in solver._pressures]
    solver._dirty = True
    solver.constant_coupled_loads = True
    solver.inject_source('coupled_load_z', np.full(solver.domain.n_elements, 0.5 * _BASE_PRESSURE))
    solver.reset_frequency_response()
    solver.solve_frequency_response(1e-3)
    checks.add_error('constant coupled load', abs(deflection() / expected - 1.0), 1e-7)
    _, (start, _), (live, _), _ = solver._path_start()
    checks.add_error('load path: coupled load at the start', abs(start[2::6].sum() / _BASE_PRESSURE - 1.0), 1e-9)
    checks.add_error('load path: scaled part', abs(live[2::6].sum() - 1.0), 1e-9)


def _check_state(results_by_name):
    checks = SubChecks()
    checks.add_error('film stress = prestress', _worst(_phasor(results_by_name['shell'], 'u_z'),
                                                       _phasor(results_by_name['plate'], 'w')), _MATCH_TOLERANCE)

    def at_rest(name):   # float64: the probe records are float32, too coarse for the difference
        solver = results_by_name[name].session.physics[_PHYSICS]
        return float(solver.value_at_node(solver.probes[0][1], 'u_z'))
    for name, step in (('pressure', _PRESSURE_STEP), ('voltage', _VOLTAGE_STEP)):
        slope = (at_rest(f'{name}_up') - at_rest(f'{name}_down')) / (2.0 * step)
        measured = _phasor(results_by_name[f'{name}_drive'], 'u_z')[0]
        checks.add_error(f'slope over the {name}', abs(measured.real / slope - 1.0), _SLOPE_TOLERANCE,
                         slope=slope, deflection=at_rest(f'{name}_up'))
    solver = results_by_name['pressure_drive'].session.physics[_PHYSICS]
    checks.add('deflection beyond the thickness', bool(np.max(np.abs(solver._u)) > 1.0 * _THICKNESS))
    _check_constant_coupled(checks, solver)
    return checks.result()


PLATE_SHELL_RESPONSE_CASES = (
    SelfTestCase(
        name='plate_modes_at_target',
        label='Plate and shell: modes with the target exactly on an eigenfrequency',
        description=('A simply supported plate (8 x 8 cells): the four modes nearest a target of 0, exactly on the '
                     'first and on the sixth eigenfrequency (the shifted stiffness is singular there) against a dense '
                     f'eigen solve of the same matrices ({_DENSE_TOLERANCE:g} in omega^2), the target mode first; the '
                     'free plate is refused at 0 Hz and gives its elastic modes at a target. error = number of failed '
                     'sub-checks, tolerance 0.'),
        specs=_target_specs, check=_check_target),
    SelfTestCase(
        name='plate_response_navier',
        label='Plate: driven vibration against the modal series of the Mindlin plate',
        description=('A simply supported plate under a uniform harmonic pressure with a loss factor and Rayleigh '
                     'damping: the complex centre deflection of two meshes, extrapolated in h^2, against the sine '
                     f'series at {len(_SERIES_FREQUENCIES)} frequencies below, on and above the first resonance '
                     f'({_SERIES_TOLERANCE:g}); a base acceleration a against the pressure -rho h a; the complex '
                     'support force against the momentum; the shown fields. error = number of failed sub-checks, '
                     'tolerance 0.'),
        specs=_series_specs, check=_check_series),
    SelfTestCase(
        name='shell_response_flat',
        label='Shell: driven vibration against the plate, reduced sweeps and the static limit',
        description=(f'A flat shell gives the response of the plate ({_MATCH_TOLERANCE:g}), the adaptive and modal '
                     'sweeps that of the direct one, Rayleigh damping beta = eta / omega that of the loss factor eta, '
                     'a slow drive the static deflection; 0 Hz, a model without a drive, an undamped resonance, '
                     'a fluid film and a constant load without a static state are refused; what validation says of a '
                     'magnetic force as drive, constant load and static load of modes and load path. error = number '
                     'of failed sub-checks, tolerance 0.'),
        specs=_flat_specs, check=_check_flat),
    SelfTestCase(
        name='laminate_response',
        label='Layered plate and shell: losses, reciprocity and electrode charge of a driven vibration',
        description=('Three layers with their own loss factors against one with the average of the section; a plate '
                     'and a shell with a lossy piezoelectric film: deflection per volt equals charge per newton at two '
                     f'frequencies ({_RECIPROCITY:g}); admittance j omega Q / V with a positive real part; the charge '
                     'of a slow drive against the static one. error = number of failed sub-checks, tolerance 0.'),
        specs=_charge_specs, check=_check_charge),
    SelfTestCase(
        name='shell_response_static_state',
        label='Shell: driven vibration about a prestressed or bent state',
        description=('A film stress with prestressed_modes against the prestress setting of the plate '
                     f'({_MATCH_TOLERANCE:g}); large deflection under a constant pressure and bias voltage: the slow '
                     'response to a small pressure and to a voltage against the slope of the static deflection curve '
                     f'({_SLOPE_TOLERANCE:g}), the same with half of the pressure as a constant coupled load, which '
                     'also stays out of the scaled part of a load path. error = number of failed '
                     'sub-checks, tolerance 0.'),
        specs=_state_specs, check=_check_state),
)
