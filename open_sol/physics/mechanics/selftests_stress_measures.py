"""Self-tests of the principal stresses, maximum shear, hydrostatic pressure and safety factors: the closed forms of
stress_measures against a numpy eigensolver (CPU, no run), a tension + shear patch of two library metals on every mesh
kind of solid_mechanics / solid_mechanics_3d (exact), a thick tube whose hoop stress is the largest principal stress,
and the uniaxial J2 bars of the nonlinear solids. definition, definition3d, definition_nonlinear_solid and
definition_nonlinear_solid3d register them."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import (SubChecks, cpu_defaults, last_value, max_relative_error, relative_error,
                                       scaled_worst_result, with_exact_cg, worst_result)
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from . import selftests_nonlinear_solid as nonlinear_2d, selftests_nonlinear_solid3d as nonlinear_3d
from .selftests import _elastic, _lame, _window_fields

_SOLID = 'solid'                          # = selftests._SOLID (_window_fields reads this instance)
_TYPES = {2: 'solid_mechanics', 3: 'solid_mechanics_3d'}
_CHECK = 'limit'
_POINT = 'p'
_CELL = 1e-6                              # m


# ---- solid_stress_measures_closed_forms (CPU) ----
_N_RANDOM = 400
_SCALE = 1e8                              # Pa
_VALUE_TOLERANCE = 1e-7                   # of the largest |component|: acos near a double value costs half the digits
_STRENGTHS = (1.0e8, 3.0e8)               # Pa: tensile, compressive


def _random_tensors(planar):
    """(n, 3, 3) symmetric tensors [Pa]: random ones, then special states (uniaxial, equibiaxial, pure shear, pressure,
    zero); planar: without xz / yz."""
    half = np.random.default_rng(5).uniform(-1.0, 1.0, (_N_RANDOM, 3, 3))
    special = np.zeros((6, 3, 3))
    special[0, 0, 0] = 1.0
    special[1, 1, 1] = -1.0
    special[2, 0, 0] = special[2, 1, 1] = 1.0
    special[3, 0, 1] = 1.0
    special[4] = -np.eye(3)
    tensors = np.concatenate([half, special])
    tensors = 0.5 * _SCALE * (tensors + np.swapaxes(tensors, 1, 2))
    if planar:
        tensors[:, 2, :2] = tensors[:, :2, 2] = 0.0
    return tensors


def _add_measures(checks, dimensions):
    """Principal values against eigvalsh, the direction against its eigenvalue equation, shear and pressure."""
    from .stress_measures import PRINCIPAL_DIRECTIONS, PRINCIPAL_STRESSES, plane_measure, solid_measure
    tensors = _random_tensors(planar=dimensions == 2)
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1)) if dimensions == 2 else ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    components = [tensors[:, i, j] for i, j in pairs]
    measure = plane_measure if dimensions == 2 else solid_measure
    values = np.stack([measure(name, *components) for name in PRINCIPAL_STRESSES], axis=1)
    expected = np.linalg.eigvalsh(tensors)[:, ::-1]
    checks.add_error(f'principal_{dimensions}d', np.abs(values - expected).max() / _SCALE, _VALUE_TOLERANCE)
    shear = measure('max_shear_stress', *components) - 0.5 * (expected[:, 0] - expected[:, 2])
    checks.add_error(f'max_shear_{dimensions}d', np.abs(shear).max() / _SCALE, _VALUE_TOLERANCE)
    pressure = measure('hydrostatic_pressure', *components) + np.trace(tensors, axis1=1, axis2=2) / 3.0
    checks.add_error(f'pressure_{dimensions}d', np.abs(pressure).max() / _SCALE, 1e-12)
    directions = np.zeros((len(tensors), 3))
    for axis in range(dimensions):
        directions[:, axis] = measure(PRINCIPAL_DIRECTIONS[axis], *components)
    lengths = np.linalg.norm(directions, axis=1)
    random_part = directions[:_N_RANDOM]
    given = lengths[:_N_RANDOM] > 0.5
    out_of_plane = expected[:_N_RANDOM, 0] <= tensors[:_N_RANDOM, 2, 2] + 1e-12 * _SCALE
    # 3D: every random tensor has a direction; 2D: all but those whose largest stress is the out-of-plane one
    checks.add(f'direction_given_{dimensions}d',
               bool(np.array_equal(given, ~out_of_plane) if dimensions == 2 else given.all()), int(given.sum()))
    checks.add_error(f'direction_unit_{dimensions}d', np.abs(lengths[:_N_RANDOM][given] - 1.0).max(), 1e-12)
    residual = np.einsum('nij,nj->ni', tensors[:_N_RANDOM], random_part) - expected[:_N_RANDOM, :1] * random_part
    checks.add_error(f'direction_{dimensions}d', np.abs(residual[given]).max() / _SCALE, 10.0 * _VALUE_TOLERANCE)
    checks.add_bound(f'direction_sign_{dimensions}d', (random_part @ np.array([4.0, 2.0, 1.0])).min(), 0.0,
                     at_least=True)
    uniaxial, _, equibiaxial, pure_shear, pressed, zero = directions[_N_RANDOM:]
    checks.add_error(f'direction_uniaxial_{dimensions}d', np.abs(uniaxial - (1.0, 0.0, 0.0)).max(), 1e-7)
    diagonal = math.sqrt(0.5)
    checks.add_error(f'direction_shear_{dimensions}d', np.abs(pure_shear - (diagonal, diagonal, 0.0)).max(), 1e-7)
    checks.add(f'direction_none_{dimensions}d', not np.any([equibiaxial, pressed, zero]))


def _check_closed_forms(results_by_name):
    from .stress_measures import equivalent_stress
    checks = SubChecks()
    _add_measures(checks, 2)
    _add_measures(checks, 3)
    tensile, compressive = _STRENGTHS
    zero = np.zeros(2)
    axial = np.array([tensile, -compressive])   # uniaxial: each strength alone reaches the limit
    planar, spatial = [axial, zero, zero, zero], [axial, zero, zero, zero, zero, zero]
    shear = [zero, zero, zero, np.array([tensile, -tensile])]
    for name, components, criterion, expected in (
            ('mohr_coulomb_2d', planar, 'mohr_coulomb', [tensile, tensile]),
            ('mohr_coulomb_3d', spatial, 'mohr_coulomb', [tensile, tensile]),
            ('max_principal', planar, 'max_principal', [tensile, 0.0]),
            ('von_mises_axial', spatial, 'von_mises', [tensile, compressive]),
            ('von_mises_shear', shear, 'von_mises', [math.sqrt(3.0) * tensile] * 2),
            ('tresca_shear', shear, 'tresca', [2.0 * tensile] * 2),
            ('mohr_coulomb_shear', shear, 'mohr_coulomb', [tensile * (1.0 + tensile / compressive)] * 2)):
        value = equivalent_stress(criterion, components, tensile, compressive)
        checks.add_error(name, max_relative_error(value, np.array(expected), tensile), 1e-7)
    return checks.result()


# ---- solid_stress_patch / solid_3d_stress_patch: uniform tension + shear ----
# x_lo fixed, the exact tractions of the uniform strain eps_xx = e, u_y = g_y x (3D: u_z = g_z x) on every other face:
# linear u, exact in every element space. sigma = lambda e I + [[2 a, b_y, b_z], [b_y, 0, 0], [b_z, 0, 0]], a = mu e,
# b = mu g: s1, s2, s3 = lambda e + (a + R, 0, a - R), R = sqrt(a^2 + b_y^2 + b_z^2); n1 ~ (a + R, b_y, b_z);
# von Mises sqrt(a^2 + 3 R^2). Two library metals with equal typed elastic constants fill the halves x < and > L / 2:
# strength 'material' takes the yield strength of each entry.
_PATCH_ELASTIC = (100e9, 0.3)
_PATCH_STRAIN = 1e-3
_PATCH_SHEARS = {2: (2e-3, 0.0), 3: (2e-3, 1e-3)}
_PATCH_SIZE = {2: (8e-6, 4e-6), 3: (4e-6, 4e-6, 4e-6)}
_PATCH_POINT = {2: (2.4e-6, 1.3e-6), 3: (1.4e-6, 1.3e-6, 2.6e-6)}
_PATCH_METALS = ('copper', 'aluminum')    # x < L / 2 (background), x > L / 2
_PATCH_TOLERANCE = 3e-6                   # exact fields; float32 storage of the stresses a measure combines
_TYPED_STRENGTH = 5e8                     # Pa


def _patch_stress(dimensions):
    """(3, 3) uniform stress [Pa]."""
    lame_lambda, mu = _lame(*_PATCH_ELASTIC)
    stress = lame_lambda * _PATCH_STRAIN * np.eye(3)
    stress[0, 0] += 2.0 * mu * _PATCH_STRAIN
    stress[0, 1:] = stress[1:, 0] = mu * np.array(_PATCH_SHEARS[dimensions])
    return stress


def _patch_expected(dimensions):
    """{measure or 'von_mises': closed form} of the patch."""
    lame_lambda, mu = _lame(*_PATCH_ELASTIC)
    a, shears = mu * _PATCH_STRAIN, mu * np.array(_PATCH_SHEARS[dimensions])
    radius = math.sqrt(a * a + float(shears @ shears))
    centre = lame_lambda * _PATCH_STRAIN
    direction = np.array([a + radius, *shears])
    direction /= np.linalg.norm(direction)
    expected = {'principal_stress_1': centre + a + radius, 'principal_stress_2': centre,
                'principal_stress_3': centre + a - radius, 'max_shear_stress': radius,
                'hydrostatic_pressure': -centre - 2.0 * a / 3.0, 'von_mises': math.sqrt(a * a + 3.0 * radius * radius)}
    expected.update({f'principal_direction_{axis}': float(value)
                     for axis, value in zip('xyz'[:dimensions], direction)})
    return expected


def _patch_spec(mesh_kind, dimensions):
    """One run: 'tensor' or 'simplex' (triangles / tetrahedra, linear elements) on the cpu backend."""
    size, stress, axes = _PATCH_SIZE[dimensions], _patch_stress(dimensions), 'xyz'[:dimensions]
    names = tuple(_patch_expected(dimensions))
    features = [FeatureSpec('clamp', 'fixed', ['x_lo'])]
    for axis, letter in enumerate(axes):
        for side, sign in (('lo', -1.0), ('hi', 1.0)):
            if (axis, side) != (0, 'lo'):
                features.append(FeatureSpec(f'load_{letter}_{side}', 'boundary_load', [f'{letter}_{side}'],
                                            {f't_{name}': float(sign * stress[i, axis])
                                             for i, name in enumerate(axes)}))
    features += [FeatureSpec(f'{name}_p', 'solid_probe', [_POINT], {'component': name}) for name in names]
    features += [FeatureSpec(_CHECK, 'safety_factor', ['all'], {'criterion': 'von_mises', 'strength': 'material'}),
                 FeatureSpec('brittle', 'safety_factor', ['far'],
                             {'criterion': 'max_principal', 'limit_stress': _TYPED_STRENGTH})]
    lower, upper = (0.5 * size[0], 0.0, 0.0), size
    corners = {f'{axis}{end}': values[i] for i, axis in enumerate(axes) for end, values in ((0, lower), (1, upper))}
    geometry = [GeometrySpec('far', 'rectangle' if dimensions == 2 else 'box', corners),
                GeometrySpec(_POINT, 'point', dict(zip(axes, _PATCH_POINT[dimensions])))]
    materials = [MaterialSpec(library, library=library, properties=_elastic(*_PATCH_ELASTIC), selection=[selection])
                 for library, selection in zip(_PATCH_METALS, ('all', 'far'))]
    tensor = mesh_kind == 'tensor'
    kind = TRIANGLE_MESH if dimensions == 2 else TETRAHEDRON_MESH
    mesh = ({'mesh': MeshSpec(mode='uniform', dx=_CELL)} if tensor else
            {'meshes': [MeshSpec(name='elements', kind=kind, mode='uniform', dx=2.0 * _CELL, mesher='builtin')]})
    stored = [f'{_SOLID}.{name}' for name in (*names, 'strength_utilisation')] if tensor and dimensions == 2 else []
    spec = ModelSpec(
        title=f'Self-test: principal stresses of a tension + shear patch ({dimensions}D, {mesh_kind})',
        domain=DomainSpec(**dict(zip(('size_x', 'size_y', 'size_z'), size))), geometry=geometry, materials=materials,
        physics=[PhysicsSpec(_SOLID, _TYPES[dimensions], settings={} if tensor else {'discretization': 'linear'},
                             features=features)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY, stored_fields=stored), **mesh)
    return with_exact_cg(spec) if tensor else spec


def _check_patch(dimensions):
    def check(results_by_name):
        """Probes and safety tables of both runs, the stored fields of the 2D tensor run."""
        from ...materials import get
        expected = _patch_expected(dimensions)
        scale = expected['principal_stress_1']
        scales = {name: 1.0 if 'direction' in name else scale for name in expected}
        # aluminium yields first, so its row comes first
        yields = {name: get(name).strength.yield_strength for name in _PATCH_METALS}
        order = sorted(yields, key=yields.get)
        errors, tables = {}, {}
        for run, results in results_by_name.items():
            for name, value in expected.items():
                errors[f'{run}.{name}'] = abs(last_value(results, _SOLID, f'{name}_p') - value) / scales[name]
            table = tables[run] = results.result(_SOLID, _CHECK)
            rows = table['rows']
            if [row[0] for row in rows] != order:
                errors[f'{run}.materials'] = math.inf
                continue
            for row in rows:
                utilisation = expected['von_mises'] / yields[row[0]]
                errors[f'{run}.utilisation {row[0]}'] = relative_error(row[2], utilisation)
                errors[f'{run}.factor {row[0]}'] = relative_error(row[1], 1.0 / utilisation)
                # triangles / tetrahedra: the position is a node, on the interface at the closest
                middle, reach = 0.5 * _PATCH_SIZE[dimensions][0], 1e-3 * _CELL
                own_half = row[5] >= middle - reach if row[0] == _PATCH_METALS[1] else row[5] <= middle + reach
                errors[f'{run}.side {row[0]}'] = 0.0 if own_half else math.inf
            brittle = results.result(_SOLID, 'brittle')
            errors[f'{run}.max_principal factor'] = relative_error(brittle['safety_factor'], _TYPED_STRENGTH / scale)
        if dimensions == 2:
            fields, x_edges, _ = _window_fields(results_by_name['tensor'], (*expected, 'strength_utilisation'))
            for name, value in expected.items():
                errors[f'field {name}'] = max_relative_error(fields[name], value, scales[name])
            far = 0.5 * (x_edges[:-1] + x_edges[1:]) > 0.5 * _PATCH_SIZE[2][0]
            shown = np.where(far, max(expected['von_mises'] / yields[_PATCH_METALS[1]], scale / _TYPED_STRENGTH),
                             expected['von_mises'] / yields[_PATCH_METALS[0]])
            errors['field strength_utilisation'] = max_relative_error(fields['strength_utilisation'], shown[:, None],
                                                                      1.0)
        return worst_result(errors, _PATCH_TOLERANCE, expected=expected,
                            rows={run: table['rows'] for run, table in tables.items()})
    return check


# ---- solid_stress_thick_tube: axisymmetric tube a < r < b = 2 a pulled outwards on r = b, bore free ----
# Plane strain in z (rollers): sigma_rr = f (1 - a^2 / r^2), sigma_tt = f (1 + a^2 / r^2), f = p b^2 / (b^2 - a^2),
# sigma_zz = 2 nu f. At r = 1.5 a the hoop stress (field stress_zz) is principal stress 1, the axial one 2, the radial
# one 3; the largest hoop stress 2 f sits at the bore.
_TUBE_BORE = 8e-6                         # m
_TUBE_HEIGHT = 2e-6
_TUBE_TRACTION = 1e8                      # Pa
_TUBE_STRENGTH = 1e9
_TUBE_SETTINGS = {'geometry': 'axisymmetric', 'discretization': 'quadratic'}
_TUBE_TOLERANCE = 0.02                    # P2 with 8 elements across the wall: discretisation, larger at the bore


def _tube_spec():
    outer = 2.0 * _TUBE_BORE
    names = ('principal_stress_1', 'principal_stress_2', 'principal_stress_3', 'principal_direction_x',
             'principal_direction_y', 'stress_zz')
    return ModelSpec(
        title='Self-test: principal stresses of a thick tube (axisymmetric, triangles)',
        domain=DomainSpec(size_x=outer, size_y=_TUBE_HEIGHT),
        geometry=[GeometrySpec('wall', 'rectangle', {'x0': _TUBE_BORE, 'y0': 0.0, 'x1': outer, 'y1': _TUBE_HEIGHT}),
                  GeometrySpec(_POINT, 'point', {'x': 1.5 * _TUBE_BORE, 'y': 0.5 * _TUBE_HEIGHT})],
        materials=[MaterialSpec('wall', properties=_elastic(*_PATCH_ELASTIC), selection=['wall'])],
        physics=[PhysicsSpec(_SOLID, _TYPES[2], settings=_TUBE_SETTINGS, features=[
            FeatureSpec('ends', 'roller', ['y_lo', 'y_hi']),
            FeatureSpec('pull', 'boundary_load', ['x_hi'], {'t_x': _TUBE_TRACTION, 't_y': 0.0}),
            FeatureSpec(_CHECK, 'safety_factor', ['wall'],
                        {'criterion': 'max_principal', 'limit_stress': _TUBE_STRENGTH}),
            *(FeatureSpec(f'{name}_p', 'solid_probe', [_POINT], {'component': name}) for name in names)])],
        meshes=[MeshSpec(name='elements', kind=TRIANGLE_MESH, mode='uniform', dx=_CELL, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _check_tube(results_by_name):
    results = results_by_name['run']
    level = _TUBE_TRACTION * 4.0 / 3.0   # f with b = 2 a
    expected = {'principal_stress_1': level * (1.0 + 1.0 / 2.25), 'principal_stress_2': 0.6 * level,
                'principal_stress_3': level * (1.0 - 1.0 / 2.25)}
    probes = {name: last_value(results, _SOLID, f'{name}_p')
              for name in (*expected, 'stress_zz', 'principal_direction_x', 'principal_direction_y')}
    errors = {name: abs(probes[name] - value) / level for name, value in expected.items()}
    tolerances = dict.fromkeys(errors, _TUBE_TOLERANCE)
    errors['hoop is principal 1'] = abs(probes['principal_stress_1'] - probes['stress_zz']) / level
    errors['no in-plane direction'] = max(abs(probes['principal_direction_x']), abs(probes['principal_direction_y']))
    tolerances.update({'hoop is principal 1': 1e-6, 'no in-plane direction': 0.5})
    table = results.result(_SOLID, _CHECK)
    errors['utilisation'] = relative_error(table['utilisation'], 2.0 * level / _TUBE_STRENGTH)
    errors['at the bore'] = (table['position'][0] - _TUBE_BORE) / _CELL
    tolerances.update({'utilisation': _TUBE_TOLERANCE, 'at the bore': 1.0})
    return scaled_worst_result(errors, tolerances, probes=probes, table=table['rows'])


# ---- nonlinear solids: the uniaxial J2 bars past yield; s1 = the axial stress, s2 = s3 = 0, von Mises = s1 ----
_BAR_STRAIN = 5e-3
_BAR_STRENGTH = 5e8                       # Pa
_BAR_TOLERANCE = 1e-5                     # equilibrium to 1e-11, probes in float32
_BAR_RUNS = {'nonlinear_solid': (nonlinear_2d, 'y'), 'nonlinear_solid_3d': (nonlinear_3d, 'z')}


def _bar_specs(kind):
    module, axis = _BAR_RUNS[kind]
    length = module._BAR[-1]
    free = {f'u_{name}': None for name in 'xyz'[:len(module._BAR)]}
    names = ('principal_stress_1', 'principal_stress_2', 'max_shear_stress', f'principal_direction_{axis}',
             f'stress_{axis}{axis}')
    features = [FeatureSpec('pull', 'displacement', [f'{axis}_hi'], {**free, f'u_{axis}': _BAR_STRAIN * length}),
                FeatureSpec(_CHECK, 'safety_factor', ['all'],
                            {'criterion': 'tresca', 'limit_stress': _BAR_STRENGTH}), *module._probes(names)]
    return {'run': module._bar_spec('principal stresses and safety factor of a yielding bar',
                                    {**nonlinear_2d._J2_SETTINGS, 'load_steps': 2}, features,
                                    StudySpec(type=STATIONARY_STUDY))}


def _check_bar(kind):
    def check(results_by_name):
        """Every measure against the axial stress of the 1D return map and of the run's own component."""
        module, axis = _BAR_RUNS[kind]
        results = results_by_name['run']
        settings = nonlinear_2d._J2_SETTINGS
        stress = float(nonlinear_2d.uniaxial_j2([0.5 * _BAR_STRAIN, _BAR_STRAIN], module._STEEL[0],
                                                settings['yield_stress'], settings['isotropic_hardening'],
                                                settings['kinematic_hardening'])[-1, 0])
        expected = {'principal_stress_1': stress, 'principal_stress_2': 0.0, 'max_shear_stress': 0.5 * stress,
                    f'principal_direction_{axis}': 1.0, f'stress_{axis}{axis}': stress}
        measured = {name: last_value(results, module._PHYSICS, f'{name}_p') for name in expected}
        errors = {name: abs(measured[name] - value) / (1.0 if 'direction' in name else stress)
                  for name, value in expected.items()}
        table = results.result(module._PHYSICS, _CHECK)
        errors['utilisation'] = relative_error(table['utilisation'], stress / _BAR_STRENGTH)
        return worst_result(errors, _BAR_TOLERANCE, measured=measured, rows=table['rows'])
    return check


_PATCH_TEXT = (
    'Uniform tension + shear (eps_xx 1e-3, shear 2e-3{more}), one face fixed, the exact tractions on the others, '
    'linear u, so exact on the tensor mesh and on linear {elements}; cpu backend. The probes of the three principal '
    'stresses, the direction of the largest, the maximum shear, the hydrostatic pressure and the von Mises stress '
    'against lambda e + (a + R, 0, a - R), a = mu e, R^2 = a^2 + (mu g)^2; safety_factor with the yield strength of '
    "two library metals (strength 'material', one row each, the weaker first, positions in their own half) and with a "
    'typed tensile strength (max_principal){fields}. error = the worst relative error, tolerance '
    f'{_PATCH_TOLERANCE:g} (float32 storage).')

_CLOSED_FORMS = SelfTestCase(
    name='solid_stress_measures_closed_forms', label='Solids: principal stresses, directions, strength criteria',
    description=f'CPU (no run): {_N_RANDOM} random stress tensors and uniaxial, equibiaxial, shear, pressure and zero '
                'states, in 2D (out-of-plane axis principal) and 3D: the principal stresses, maximum shear and '
                'pressure against numpy eigvalsh (1e-7 of the scale), the direction of the largest against S n = s1 n '
                '(unit length, sign rule n . (4, 2, 1) >= 0; 0 for an equibiaxial, pressure and zero state, in 2D also '
                'for an out-of-plane one), and the equivalent stresses of the four strength criteria in uniaxial '
                'tension, compression and pure shear. error = number of failed sub-checks, tolerance 0.',
    specs=lambda: {}, check=_check_closed_forms, max_wall_time=10.0)

STRESS_MEASURE_CASES = (
    _CLOSED_FORMS,
    SelfTestCase(
        name='solid_stress_patch', label='Solid mechanics: principal stresses and safety factor of a patch',
        description=_PATCH_TEXT.format(more='', elements='triangles', fields='; on the tensor mesh also the stored '
                                       'fields of all of them and the strength utilisation'),
        specs=lambda: {kind: _patch_spec(kind, 2) for kind in ('tensor', 'simplex')}, check=_check_patch(2)),
    SelfTestCase(
        name='solid_stress_thick_tube', label='Solid mechanics: principal hoop stress of a thick tube',
        description='Axisymmetric tube, bore a = 8 um, outer radius 2 a, free bore, pulled by '
                    f'{_TUBE_TRACTION:g} Pa on the outside between rollers, on 1 um quadratic triangles (cpu). Lame: '
                    'at r = 1.5 a the principal stresses are hoop, axial (2 nu f) and radial, f = 4 p / 3; the '
                    'direction of the largest is out of the plane (both components 0); the maximum-principal safety '
                    f'factor finds 2 f at the bore. Tolerance {_TUBE_TOLERANCE:g} of f (discretisation), 1e-6 for '
                    'hoop = principal 1.',
        specs=lambda: {'run': _tube_spec()}, check=_check_tube))

STRESS_MEASURE_CASES_3D = (
    SelfTestCase(
        name='solid_3d_stress_patch', label='Solid mechanics 3D: principal stresses and safety factor of a patch',
        description=_PATCH_TEXT.format(more=' along y and 1e-3 along z', elements='tetrahedra', fields=''),
        specs=lambda: {kind: _patch_spec(kind, 3) for kind in ('tensor', 'simplex')}, check=_check_patch(3)),)


def _bar_case(kind, label):
    return SelfTestCase(
        name=f'{kind}_stress_measures', label=label,
        description=f'Uniaxial J2 bar ({kind}, P1, cpu) pulled past yield to {_BAR_STRAIN:g} strain: principal stress '
                    '1 and its direction, principal stress 2 = 0, maximum shear = half, and the Tresca safety factor '
                    'at the integration points against the uniaxial return map; error = the worst relative error, '
                    f'tolerance {_BAR_TOLERANCE:g} (Newton to 1e-11, float32 probes).',
        specs=lambda: _bar_specs(kind), check=_check_bar(kind))


NONLINEAR_STRESS_MEASURE_CASES = (_bar_case('nonlinear_solid', 'Nonlinear solid: principal stresses, safety factor'),)
NONLINEAR_STRESS_MEASURE_CASES_3D = (_bar_case('nonlinear_solid_3d',
                                               'Nonlinear solid 3D: principal stresses, safety factor'),)
