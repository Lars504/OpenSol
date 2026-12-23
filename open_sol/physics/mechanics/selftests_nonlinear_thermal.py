"""Self-tests of material laws per domain, thermal strain and temperature-dependent constants of the nonlinear solids
(definition_nonlinear_solid registers them), each against a closed form on a few P1 elements: free thermal expansion of
elastic, hyperelastic and plastic parts without stress (2D, 3D, heated by a feature and by a heat physics), a J2 bar
held at both ends through a heating cycle (residual stress, inelastic work), and an elastic layer in series with a
creeping one (stress relaxation; 2D and 3D)."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_PHYSICS = 'structure'
_TYPES = {2: 'nonlinear_solid', 3: 'nonlinear_solid_3d'}   # = the definitions' type names (selftests import none)
_THERMAL_STRAIN = 'heat_solid_thermal_strain'   # = definition.THERMAL_STRAIN_COUPLING
_REFERENCE_TEMPERATURE = 293.15   # = the default T0 of heat and reference_temperature of the solids
_CELL = 0.5e-3                    # [m]
_POINT = 'p'
_SETTINGS = {'discretization': 'linear', 'tolerance': 1e-11, 'max_iterations': 30}


def _spec(title, size, settings, features, materials, study, geometry, extra_physics=(), couplings=()):
    """One nonlinear solid on builtin uniform elements of _CELL (3D when `size` has three entries), cpu backend."""
    dimension = len(size)
    mesh = MeshSpec(name='mesh', kind=TRIANGLE_MESH if dimension == 2 else TETRAHEDRON_MESH, mode='uniform', dx=_CELL,
                    mesher='builtin')
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(**dict(zip(('size_x', 'size_y', 'size_z'), size))),
        geometry=list(geometry), materials=list(materials),
        physics=[*extra_physics, PhysicsSpec(_PHYSICS, _TYPES[dimension], settings={**_SETTINGS, **settings},
                                             features=list(features))],
        couplings=list(couplings), meshes=[mesh], solver_defaults=cpu_defaults(), study=study)


def _block(name, lower, upper):
    """Axis-parallel rectangle (2D) or box (3D) between two corners."""
    names = ('x', 'y', 'z')[:len(lower)]
    corners = {**{f'{axis}0': value for axis, value in zip(names, lower)},
               **{f'{axis}1': value for axis, value in zip(names, upper)}}
    return GeometrySpec(name, 'rectangle' if len(lower) == 2 else 'box', corners)


def _point(name, position):
    return GeometrySpec(name, 'point', dict(zip(('x', 'y', 'z'), position)))


def _probe(name, point, component):
    return FeatureSpec(name, 'solid_probe', [point], {'component': component})


def _average(name, selection, component):
    return FeatureSpec(name, 'solid_average', [selection], {'component': component})


def _series(results, name) -> tuple:
    series = results.result(_PHYSICS, name)
    return np.asarray(series['t'], dtype=np.float64), np.asarray(series['values'], dtype=np.float64)


# ---- nonlinear_solid_free_expansion: a bar 1 x 2 mm (axisymmetric; 3D 1 x 1 x 2 mm) free to expand (rollers on y_lo,
# the axis on x_lo; 3D: x_lo, y_lo, z_lo), dT = 100 K, alpha per axis (axisymmetric: radial = hoop, else no state is
# free of stress). u_i = alpha_i dT x_i at the probe and no stress for every law: 'linear' (linear_elastic everywhere:
# the kept stiffness; dT as two features, two load steps), 'mixed' and 'mixed_3d' (linear_elastic, neo_hookean and
# j2_plasticity stacked), 'coupled' (J2, dT from a heat physics held at T0 + dT, with a yield stress factor, which needs
# equal reference temperatures). Stress scale E alpha dT.
_EXPANSION_BAR = (1e-3, 2e-3)
_EXPANSION_POINT = (0.5e-3, 1.5e-3)
_HEATING = 100.0
_STEEL = (200e9, 0.3)
_EXPANSION = {'alpha_xx': 17e-6, 'alpha_yy': 8e-6, 'alpha_zz': 17e-6}
_EXPANSION_3D = {'alpha_xx': 17e-6, 'alpha_yy': 12e-6, 'alpha_zz': 8e-6}
_EXPANSION_TOLERANCE = 1e-6           # Newton at 1e-11, float32 material arrays and samples
_COUPLED_TOLERANCE = 1e-5             # + the heat solution and its float32 transfer
_YIELD = {'yield_stress': 250e6, 'yield_stress_factor': '1 - 5e-4*(T - 293.15)'}


def _expansion_spec(run):
    dimension = 3 if run == 'mixed_3d' else 2
    size = _EXPANSION_BAR if dimension == 2 else (_EXPANSION_BAR[0], *_EXPANSION_BAR)
    point = _EXPANSION_POINT if dimension == 2 else (_EXPANSION_POINT[0], *_EXPANSION_POINT)
    axes = ('x', 'y', 'z')[:dimension]
    settings = {} if dimension == 3 else {'geometry': 'axisymmetric'}
    geometry = [_point(_POINT, point)]
    features = [FeatureSpec('base', 'roller', ['y_lo'] if dimension == 2 else [f'{axis}_lo' for axis in axes]),
                *(_probe(f'u_{axis}_p', _POINT, f'u_{axis}') for axis in axes),
                _average('stress', 'all', 'von_mises'), _average('mean_pressure', 'all', 'pressure')]
    properties = {'youngs_modulus': _STEEL[0], 'poisson_ratio': _STEEL[1],
                  **(_EXPANSION if dimension == 2 else _EXPANSION_3D)}
    extra, couplings = [], []
    if run == 'coupled':
        settings.update(material_model='j2_plasticity', **_YIELD)
        properties['k'] = 10.0
        extra = [PhysicsSpec('heat', 'heat', settings={'geometry': 'axisymmetric'}, features=[
            FeatureSpec('hot', 'temperature', ['x_hi', 'y_lo', 'y_hi'],
                        {'temperature': _REFERENCE_TEMPERATURE + _HEATING})])]
        couplings = [CouplingSpec('expansion', _THERMAL_STRAIN, 'heat', _PHYSICS)]
    elif run == 'linear':
        settings['load_steps'] = 2
        features += [FeatureSpec('heating', 'temperature_change', ['all'], {'delta_T': 0.6 * _HEATING}),
                     FeatureSpec('more', 'temperature_change', ['all'], {'delta_T': 0.4 * _HEATING})]
    else:
        for name, model, low, high in (('rubber', 'neo_hookean', 0.5e-3, 1e-3),
                                       ('metal', 'j2_plasticity', 1e-3, 2e-3)):
            geometry.append(_block(name, (*(0.0,) * (dimension - 1), low), (*size[:-1], high)))
            features.append(FeatureSpec(f'{name}_law', 'material_model', [name], {'material_model': model}))
        features.append(FeatureSpec('heating', 'temperature_change', ['all'], {'delta_T': _HEATING}))
    return _spec(f'nonlinear solid, free thermal expansion ({run})', size, settings, features,
                 [MaterialSpec('solid', properties=properties, selection=['all'])],
                 StudySpec(type=STATIONARY_STUDY), geometry, extra, couplings)


def _expansion_specs():
    return {run: _expansion_spec(run) for run in ('linear', 'mixed', 'coupled', 'mixed_3d')}


def _check_expansion(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        three_d = run == 'mixed_3d'
        alphas = _EXPANSION_3D if three_d else _EXPANSION
        point = (_EXPANSION_POINT[0], *_EXPANSION_POINT) if three_d else _EXPANSION_POINT
        tolerance = _COUPLED_TOLERANCE if run == 'coupled' else _EXPANSION_TOLERANCE
        for axis, position in zip(('x', 'y', 'z'), point):
            expected = float32_value(alphas[f'alpha_{axis}{axis}']) * _HEATING * position
            errors[f'{run} u_{axis}'] = abs(float(_series(results, f'u_{axis}_p')[1][-1]) / expected - 1.0)
        scale = _STEEL[0] * alphas['alpha_xx'] * _HEATING
        stress = {name: float(_series(results, name)[1][-1]) for name in ('stress', 'mean_pressure')}
        for name, value in stress.items():
            errors[f'{run} {name}'] = abs(value) / scale
        tolerances.update({name: tolerance for name in errors if name.startswith(f'{run} ')})
        details[run] = stress
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_constrained_heating: the axisymmetric bar between two rollers (no axial strain, sides free), J2
# with H_iso 1 GPa, H_kin 2 GPa and yield 250 MPa x (1 - 5e-4 (T - T0)), heated by dT(t) = 300 K min(t, 2 - t) and back
# (dt 0.25 s). Uniaxial stress: sigma = E (-alpha dT - eps_p); the bar yields in compression while hot and is left with
# a residual tension. The 1D backward-Euler return of the same samples is the law's own scheme, so the comparison is
# exact: sigma, the plastic strain, u_r = (alpha dT - nu sigma / E - eps_p / 2) r and the inelastic work density.
_CYCLE_HEATING = 300.0
_CYCLE_ALPHA = 17e-6
_CYCLE_STEP = 0.25
_CYCLE_DURATION = 2.0
_CYCLE_HARDENING = (1e9, 2e9)
_CYCLE_TOLERANCE = 2e-6


def _heating_specs():
    settings = {'geometry': 'axisymmetric', 'material_model': 'j2_plasticity',
                'isotropic_hardening': _CYCLE_HARDENING[0], 'kinematic_hardening': _CYCLE_HARDENING[1],
                'time_step': _CYCLE_STEP, **_YIELD}
    features = [FeatureSpec('ends', 'roller', ['y_lo', 'y_hi']),
                FeatureSpec('heating', 'temperature_change', ['all'],
                            {'delta_T': _CYCLE_HEATING, 'time_factor': 'min(t, 2 - t)'}),
                _probe('stress', _POINT, 'stress_yy'), _probe('plastic', _POINT, 'equivalent_inelastic_strain'),
                _probe('radial', _POINT, 'u_x'), _average('work', 'all', 'inelastic_work_density')]
    material = MaterialSpec('steel', properties={'youngs_modulus': _STEEL[0], 'poisson_ratio': _STEEL[1],
                                                 'alpha': _CYCLE_ALPHA}, selection=['all'])
    return {'cycle': _spec('nonlinear solid, held bar through a heating cycle (J2)', _EXPANSION_BAR, settings, features,
                           [material], StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _CYCLE_DURATION}),
                           [_point(_POINT, _EXPANSION_POINT)])}


def _uniaxial_cycle(strains, yields, youngs, isotropic, kinematic) -> np.ndarray:
    """Rows (stress, plastic strain, accumulated plastic strain, work density) of the 1D return at mechanical strain
    samples with a yield stress per sample."""
    plastic = accumulated = work = 0.0
    rows = []
    for strain, yield_stress in zip(strains, yields):
        relative = youngs * (strain - plastic) - kinematic * plastic
        excess = abs(relative) - (yield_stress + isotropic * accumulated)
        step = max(excess, 0.0) / (youngs + isotropic + kinematic)
        sign = math.copysign(1.0, relative)
        work += ((yield_stress + isotropic * (accumulated + 0.5 * step)) * step
                 + kinematic * (plastic * sign * step + 0.5 * step * step))
        plastic += sign * step
        accumulated += step
        rows.append((youngs * (strain - plastic), plastic, accumulated, work))
    return np.array(rows)


def _check_heating(results_by_name):
    results = results_by_name['cycle']
    youngs, poisson = (float32_value(value) for value in _STEEL)
    times, stress = _series(results, 'stress')
    if times.size != int(round(_CYCLE_DURATION / _CYCLE_STEP)):
        return scaled_worst_result({'samples': math.inf}, {'samples': 1.0}, times=times.tolist())
    rise = _CYCLE_HEATING * np.minimum(times, 2.0 - times)
    thermal = float32_value(_CYCLE_ALPHA) * rise
    expected = _uniaxial_cycle(-thermal, _YIELD['yield_stress'] * (1.0 - 5e-4 * rise), youngs, *_CYCLE_HARDENING)
    radial = (thermal - poisson * expected[:, 0] / youngs - 0.5 * expected[:, 1]) * _EXPANSION_POINT[0]
    pairs = {'stress': (stress, expected[:, 0]), 'plastic strain': (_series(results, 'plastic')[1], expected[:, 2]),
             'u_r': (_series(results, 'radial')[1], radial),
             'work density': (_series(results, 'work')[1], expected[:, 3])}
    errors = {name: float(np.abs(value - reference).max() / np.abs(reference).max())
              for name, (value, reference) in pairs.items()}
    return scaled_worst_result(errors, dict.fromkeys(errors, _CYCLE_TOLERANCE), times=times.tolist(),
                               measured_stress=stress.tolist(), expected_stress=expected[:, 0].tolist(),
                               residual_stress=float(expected[-1, 0]))


# ---- nonlinear_solid_creep_layer: an elastic layer (0 <= x <= 1 mm) and a Norton layer (1 .. 2 mm, material_model
# feature on it) in series, no displacement normal to any side (plane strain; 3D: all six faces), so only eps_xx is not
# zero. dT(t) = 100 K min(t / 2, 1); creep rate A exp(0.01 (T - T0)) q^3. With M = K + 4 G / 3 and c the axial creep
# strain of layer 2 (deviatoric): sigma = M1 eps1 - 3 K1 alpha1 dT = M2 eps2 - 3 K2 alpha2 dT - 2 G2 c, eps1 = -eps2
# (equal thicknesses), s2 = 2 G2 (2 eps2 / 3 - c), q = 3 |s2| / 2, dc = dt rate(q) sign(s2) by backward Euler (the law's
# scheme, solved here by bisection). The stress s2 relaxes after the ramp.
_LAYERS = {'part': (200e9, 0.3, 12e-6), 'joint': (40e9, 0.35, 22e-6)}   # E [Pa], nu, alpha [1/K]
_LAYER_THICKNESS = 1e-3
_LAYER_CREEP = {'creep_coefficient': 1e-26, 'creep_exponent': 3.0, 'creep_rate_factor': 'exp(0.01*(T - 293.15))'}
_LAYER_STEP = 0.5
_LAYER_DURATION = 4.0
_LAYER_TOLERANCE = 5e-6


def _layer_spec(dimension):
    thickness = _LAYER_THICKNESS
    size = (2.0 * thickness,) + (thickness,) * (dimension - 1)
    centre = (0.5 * thickness,) * (dimension - 1)
    sides = [f'{axis}_{end}' for axis in ('x', 'y', 'z')[:dimension] for end in ('lo', 'hi')]
    geometry = [_block('joint', (thickness, *(0.0,) * (dimension - 1)), size),
                _point('in_part', (0.5 * thickness, *centre)), _point('in_joint', (1.5 * thickness, *centre)),
                _point('interface', (thickness, *centre))]
    features = [FeatureSpec('sides', 'roller', sides),
                FeatureSpec('joint_law', 'material_model', ['joint'],
                            {'material_model': 'norton_creep', **_LAYER_CREEP}),
                FeatureSpec('heating', 'temperature_change', ['all'],
                            {'delta_T': _HEATING, 'time_factor': 'min(t/2, 1)'}),
                _probe('part_stress', 'in_part', 'stress_xx'), _probe('joint_stress', 'in_joint', 'stress_xx'),
                _probe('shift', 'interface', 'u_x'), _average('creep', 'joint', 'equivalent_creep_strain'),
                _average('joint_mises', 'joint', 'von_mises'), _average('work', 'joint', 'inelastic_work_density')]
    materials = [MaterialSpec(name, properties={'youngs_modulus': youngs, 'poisson_ratio': poisson, 'alpha': alpha},
                              selection=[selection])
                 for (name, (youngs, poisson, alpha)), selection in zip(_LAYERS.items(), ('all', 'joint'))]
    return _spec(f'nonlinear solid, elastic and creeping layer in series ({dimension}D)', size,
                 {'time_step': _LAYER_STEP}, features, materials,
                 StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _LAYER_DURATION}), geometry)


def _layer_specs():
    return {f'{dimension}d': _layer_spec(dimension) for dimension in (2, 3)}


def _layer_history(times) -> dict:
    """The series of _layer_spec's outputs at the ends of the steps (section comment)."""
    moduli = []
    for youngs, poisson, alpha in _LAYERS.values():
        youngs, poisson = float32_value(youngs), float32_value(poisson)
        moduli.append((youngs / (3.0 * (1.0 - 2.0 * poisson)), youngs / (2.0 * (1.0 + poisson)), float32_value(alpha)))
    (bulk1, shear1, alpha1), (bulk2, shear2, alpha2) = moduli
    stiff1, stiff2 = bulk1 + 4.0 / 3.0 * shear1, bulk2 + 4.0 / 3.0 * shear2
    creep = accumulated = work = 0.0
    rows = {name: [] for name in ('part_stress', 'joint_stress', 'shift', 'creep', 'joint_mises', 'work')}
    for time in times:
        rise = _HEATING * min(time / 2.0, 1.0)
        load1, load2 = 3.0 * bulk1 * alpha1 * rise, 3.0 * bulk2 * alpha2 * rise
        rate = _LAYER_CREEP['creep_coefficient'] * math.exp(0.01 * rise)

        def strain(value, load1=load1, load2=load2):
            return (load2 - load1 + 2.0 * shear2 * value) / (stiff1 + stiff2)

        def deviator(value, strain=strain):
            return 2.0 * shear2 * (2.0 / 3.0 * strain(value) - value)

        # c lies between its old value and the one of s2 = 0 (s2 falls with c)
        low, high = creep, 2.0 / 3.0 * (load2 - load1) / (stiff1 + stiff2 - 4.0 / 3.0 * shear2)
        sign = math.copysign(1.0, deviator(creep))
        for _ in range(100):
            middle = 0.5 * (low + high)
            grown = (middle - creep) * sign > _LAYER_STEP * rate * max(1.5 * sign * deviator(middle), 0.0) ** 3
            low, high = (low, middle) if grown else (middle, high)
        step, creep = abs(0.5 * (low + high) - creep), 0.5 * (low + high)
        von_mises = 1.5 * abs(deviator(creep))
        accumulated += step
        work += von_mises * step
        stress = -stiff1 * strain(creep) - load1
        for name, value in zip(rows, (stress, stress, -strain(creep) * _LAYER_THICKNESS, accumulated, von_mises, work)):
            rows[name].append(value)
    return {name: np.array(values) for name, values in rows.items()}


def _check_layers(results_by_name):
    errors, details = {}, {}
    for run, results in results_by_name.items():
        times = _series(results, 'joint_stress')[0]
        if times.size != int(round(_LAYER_DURATION / _LAYER_STEP)):
            errors[f'{run} samples'] = math.inf
            continue
        expected = _layer_history(times)
        for name, reference in expected.items():
            difference = np.abs(_series(results, name)[1] - reference).max()
            errors[f'{run} {name}'] = float(difference / np.abs(reference).max())
        details[run] = {'times': times.tolist(), 'measured': _series(results, 'joint_mises')[1].tolist(),
                        'expected': expected['joint_mises'].tolist()}
    return scaled_worst_result(errors, dict.fromkeys(errors, _LAYER_TOLERANCE), **details)


NONLINEAR_THERMAL_CASES = (
    SelfTestCase(
        name='nonlinear_solid_free_expansion',
        label='Nonlinear solid: free thermal expansion without stress (law per domain, 2D, 3D, heat coupling)',
        description=(f'A P1 bar free to expand, heated by {_HEATING:g} K with an expansion coefficient per axis: '
                     'linear_elastic, stacked linear_elastic / neo_hookean / j2_plasticity parts (2D axisymmetric '
                     f'and 3D) and J2 heated by a heat physics through {_THERMAL_STRAIN}: u_i = alpha_i dT x_i and no '
                     f'stress, within {_EXPANSION_TOLERANCE:g} ({_COUPLED_TOLERANCE:g} coupled) of the strain and of E '
                     'alpha dT (reasoned from float32 material data and samples, not calibrated). measured = error in '
                     'tolerance units, tolerance 1.'),
        specs=_expansion_specs, check=_check_expansion),
    SelfTestCase(
        name='nonlinear_solid_constrained_heating',
        label='Nonlinear solid: held J2 bar heated and cooled (residual stress, inelastic work)',
        description=('An axisymmetric P1 bar between two rollers through 0 -> 300 K -> 0 with a yield stress that '
                     'falls with temperature: axial stress, accumulated plastic strain, radial displacement and '
                     'inelastic work density against the uniaxial return map, within '
                     f'{_CYCLE_TOLERANCE:g} of their largest value (reasoned, not calibrated). measured = error '
                     'in tolerance units, tolerance 1.'),
        specs=_heating_specs, check=_check_heating),
    SelfTestCase(
        name='nonlinear_solid_creep_layer',
        label='Nonlinear solid: elastic and creeping layer in series, heated (2D, 3D)',
        description=('An elastic and a Norton layer in series between rigid walls, heated by 100 K in 2 s and held, '
                     'creep rate growing with temperature: stress in both layers, interface displacement, creep '
                     'strain, von Mises stress and inelastic work density of the joint against the 1D backward-Euler '
                     f'relaxation, within {_LAYER_TOLERANCE:g} of their largest value (reasoned, not calibrated). '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=_layer_specs, check=_check_layers),
)
