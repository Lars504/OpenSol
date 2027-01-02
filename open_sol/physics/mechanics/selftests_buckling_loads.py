"""Self-tests of the constant loads of a linear_buckling study (buckling_loads.py) for every type that has it: beam and
frame, plate and shell, solids on triangles and tetrahedra (definition_beam, _shell and definition register them)."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import LINEAR_BUCKLING_STUDY, LOAD_PATH_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           ParameterSpec, PhysicsSpec, StudySpec, SweepSpec)

# Every load of a structure whose loads all give the same membrane state sigma x P: with the part r P constant,
# r + (1 - r) lambda = lambda_all holds for the discrete system, lambda_all the factor with every load scaled.
_STUDY = StudySpec(type=LINEAR_BUCKLING_STUDY, settings={'n_modes': 1})
_CONSTANT = {'constant_load': True}
_PART = 0.375
_YOUNGS, _ALPHA = float32_value(200e9), float32_value(1.25e-5)


def _buckled(spec, sources=None):
    """(BucklingSolve, first load factor) on the cpu; sources: {slot: value} of a coupled input."""
    from ...model.builder import build
    session = build(spec, log=lambda level, message: None)
    try:
        solver, = session.sim.physics.values()
        for name, value in (sources or {}).items():
            solver.inject_source(name, np.full(solver.domain.materials.youngs_modulus.shape, value))
        solve = solver.solve_buckling(1)
        return solve, solve.modes[0].load_factor
    finally:
        session.close()


def _refusal(spec) -> str:
    try:
        return f'no refusal, load factor {_buckled(spec)[1]:.6g}'
    except ValueError as error:
        return str(error)


def _check_estimates(checks, name, spec, solves=True):
    """The memory (and time) recipe names the state of the constant loads or counts more than without them."""
    from copy import deepcopy

    from ...model.meshing import estimate_memory
    from ...model.schema import get_registry
    from ...model.selftests_time import _synthetic_profile
    from ...model.time_estimate import estimate_time
    registry, profile = get_registry(), _synthetic_profile()
    plain = deepcopy(spec)
    for feature in plain.physics[0].features:
        feature.params = {key: value for key, value in feature.params.items() if key != 'constant_load'}
    plain.physics[0].settings = {key: value for key, value in plain.physics[0].settings.items()
                                 if not key.startswith('constant_')}
    host = [sum(size for _, size in estimate_memory(model, {}, registry).host_items) for model in (spec, plain)]
    checks.add(f'{name}: memory estimate', host[0] > host[1], host)
    if solves:
        seconds = [estimate_time(model, {}, registry, profile=profile, per_run=True) for model in (spec, plain)]
        counts = [[(item.label, item.count) for item in estimate.items] for estimate, _ in seconds]
        checks.add(f'{name}: time estimate', counts[0] != counts[1], counts[0])


def _issues(spec, level) -> list:
    from ...model.validate import validate
    return [issue.message for issue in validate(spec) if issue.level == level]


# ---- buckling_constant_loads_lines: a pinned column, N_cr = pi^2 E I / L^2. Constant force P_d, scaled force P: lambda
# = (N_cr - P_d) / P, on 220 cells (ARPACK with the factor of K + K_sigma(constant)) and on 24 (dense). Stretched
# between pins by a (constant) and heated: E A (alpha dT lambda - a / L) = N_cr; the same with a coupled temperature T_c
# that stays (it takes E A alpha T_c off). Hermite elements: relative error (pi / n)^4 / 720 = 4e-7 of N_cr on 24.
_LENGTH, _AREA, _INERTIA = 1.0, 1e-3, 1e-7
_CRITICAL = math.pi ** 2 * _YOUNGS * _INERTIA / _LENGTH ** 2
_FORCE = 0.5 * _CRITICAL
_STRETCH, _HEATING, _COUPLED = 1e-4, 50.0, 4.0
_LINE_TOLERANCE = 5e-6


def _line_spec(domain, dx, physics, geometry=()):
    return ModelSpec(
        title='Self-test: column with constant loads', domain=domain, geometry=list(geometry),
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.3, 'rho': 7850.0,
                                                     'alpha': _ALPHA}, selection=['all'])],
        physics=[physics], meshes=[MeshSpec(mode='uniform', dx=dx)], solver_defaults=cpu_defaults(), study=_STUDY)


def _beam(cells, features, settings=None):
    return _line_spec(DomainSpec(size_x=_LENGTH, size_y=None), _LENGTH / cells, PhysicsSpec(
        'line', 'beam', settings={'area': _AREA, 'second_moment': _INERTIA, **(settings or {})}, features=[
            FeatureSpec('left', 'pinned', ['x_lo']), *features]))


def _frame(cells, features, settings=None):
    places = {'a': 0.25, 'b': 1.25}
    return _line_spec(DomainSpec(size_x=1.5, size_y=0.5), 0.25, PhysicsSpec(
        'line', 'frame', settings=settings or {}, features=[
            FeatureSpec('member', 'member', ['line'], {'area': _AREA, 'second_moment_z': _INERTIA,
                                                       'n_elements': cells}),
            FeatureSpec('left', 'pinned', ['a']), *features]),
        [*(GeometrySpec(name, 'point', {'x': x, 'y': 0.25}) for name, x in places.items()),
         GeometrySpec('line', 'line', {'x0': 0.25, 'y0': 0.25, 'x1': 1.25, 'y1': 0.25})])


def _column(make, cells, constant, scaled=_FORCE):
    """A pinned column under end forces: `constant` marked so, `scaled` not (None: no such load)."""
    kind, end = ('end_load', 'x_hi') if make is _beam else ('nodal_load', 'b')
    loads = [FeatureSpec(name, kind, [end], {'F_x': -force, 'F_y': 0.0, 'M_z': 0.0, **params})
             for name, force, params in (('weight', constant, _CONSTANT), ('press', scaled, {})) if force is not None]
    return make(cells, [FeatureSpec('right', 'roller', [end], {} if make is _beam else {'normal': 'y'}), *loads,
                        FeatureSpec('factors', 'buckling_table')])


def _heated(make, coupled=False):
    end, where = ('x_hi', ['all']) if make is _beam else ('b', [])
    return make(24, [FeatureSpec('right', 'pinned', [end], {'u_x': _STRETCH, **_CONSTANT}),
                     FeatureSpec('heat', 'thermal_load', where, {'temperature_change': _HEATING})],
                {'constant_coupled_loads': coupled})


def _line_runs():
    return {'table': _column(_frame, 24, 0.7 * _CRITICAL)}


def _check_lines(results_by_name):
    checks = SubChecks()
    heated = (_CRITICAL / (_YOUNGS * _AREA) + _STRETCH / _LENGTH) / _ALPHA
    for name, make in (('beam', _beam), ('frame', _frame)):
        for cells in (220, 24):
            checks.add_relative(f'{name}, {cells} elements', _buckled(_column(make, cells, 0.7 * _CRITICAL))[1], 0.6,
                                _LINE_TOLERANCE)
        checks.add_relative(f'{name}, constant tension', _buckled(_column(make, 24, -_CRITICAL))[1], 4.0,
                            _LINE_TOLERANCE)
        checks.add_relative(f'{name}, every load scaled', _buckled(_column(make, 220, None))[1], 2.0, _LINE_TOLERANCE)
        checks.add_relative(f'{name}, stretched and heated', _buckled(_heated(make))[1], heated / _HEATING,
                            _LINE_TOLERANCE)
        for coupled, expected in ((True, (heated - _COUPLED) / _HEATING), (False, heated / (_HEATING + _COUPLED))):
            checks.add_relative(f'{name}, coupled heat {"constant" if coupled else "scaled"}',
                                _buckled(_heated(make, coupled), {'temperature_rise': _COUPLED})[1], expected,
                                _LINE_TOLERANCE)
        for cells in (220, 24):
            message = _refusal(_column(make, cells, 1.05 * _CRITICAL))
            checks.add(f'{name}, {cells} elements: constant loads beyond buckling refused',
                       'constant loads alone already buckle' in message, message=message)
        message = _refusal(_column(make, 24, _FORCE, scaled=0.0))
        checks.add(f'{name}: nothing to scale refused', 'nothing to scale' in message, message=message)
    results = results_by_name['table']
    table = results.result('line', 'factors')
    checks.add_relative('table', table['rows'][0][1], 0.6, _LINE_TOLERANCE)
    checks.add('table names the constant loads', table.get('constant_loads') is True, table.get('constant_loads'))
    solve, _ = _buckled(_column(_beam, 24, _FORCE))
    checks.add('mode text', 'constant ones stay' in solve.modes[0].text() and 'constant ones stay' in solve.summary(),
               solve.summary())
    solve, _ = _buckled(_column(_beam, 24, None))
    checks.add('text without constant loads', 'constant' not in solve.summary() and 'constant_loads' not in solve.info,
               solve.summary())
    _check_estimates(checks, 'frame', _column(_frame, 24, _FORCE))
    # validation: every load constant, a switch another study does not read
    errors = _issues(_column(_beam, 24, _FORCE, scaled=None), 'error')
    checks.add('every load constant', len(errors) == 1 and 'no load left to scale' in errors[0], '; '.join(errors))
    errors = _issues(_heated(_frame), 'error')
    checks.add('a constant support and a scaled load are valid', not errors, '; '.join(errors))
    static = _column(_beam, 24, _FORCE)
    static.study = StudySpec(type=STATIONARY_STUDY)
    notes = [text for text in _issues(static, 'info') if 'constant_load' in text]
    checks.add('no effect in a stationary study', len(notes) == 1 and 'no effect' in notes[0], '; '.join(notes))
    # the load path reads the switch of the frame's forces too
    path = _column(_frame, 24, _FORCE)
    path.physics[0].settings['large_rotation'] = True
    path.study = StudySpec(type=LOAD_PATH_STUDY)
    notes = _issues(path, 'error') + [text for text in _issues(path, 'info') if 'constant_load' in text]
    checks.add('read by a load path study', not notes, '; '.join(notes))
    return checks.result()


CONSTANT_LINE_CASES = (
    SelfTestCase(
        name='buckling_constant_loads_lines',
        label='Beam and frame: linear buckling with constant loads',
        description=('A pinned column under a constant force P_d and a scaled force P against (N_cr - P_d) / P, on the '
                     'dense and the iterative eigensolver; the column stretched between pins (constant) and heated, '
                     f'with a coupled temperature constant or scaled; within {_LINE_TOLERANCE:g}. Constant loads '
                     'beyond buckling and models without a scaled load are refused.'),
        specs=_line_runs, check=_check_lines),
)


# ---- buckling_constant_loads_plates: a simply supported square (hard), units k = N a^2 / (pi^2 D). Plate: N_yy = -2
# constant, N_xx scaled: 4 - 2 = 2 (one half-wave each way; Mindlin and mesh error ~1 %), and _PART of N_xx constant
# against the whole. Shell: _PART of an edge load; a heated sheet between pinned edges with film stress s (constant),
# coupled temperature T_c (constant) and thermal load T: h (s - E alpha (T_c + lambda T) / (1 - nu)) = -2 pi^2 D / a^2,
# exactly the factor of the uncoupled unstressed sheet moved by the constant terms; a strip of two pieces whose joint
# has hanging nodes, with a rib over it, under line loads.
_RELATION = 1e-8             # the same discrete system
_PLATE_TOLERANCE = 3e-2      # = selftests_shell._BUCKLING_TOLERANCE, 16 x 16 cells
_SQUARE = {'x_lo': 'theta_x', 'x_hi': 'theta_x', 'y_lo': 'theta_y', 'y_hi': 'theta_y'}


def _check_relation(checks, name, make):
    """make(constant part of P): the relation of the module header."""
    whole = _buckled(make(0.0))[1]
    split = _buckled(make(_PART))[1]
    checks.add_relative(name, _PART + (1.0 - _PART) * split, whole, _RELATION)


def _two_loads(kind, where, params, part):
    """Features that share the load `params` between a constant part and the rest; part 0: one scaled feature."""
    shares = (('press', 1.0 - part, {}), ('weight', part, _CONSTANT)) if part else (('press', 1.0, {}),)
    return [FeatureSpec(name, kind, list(where), {**{key: share * value for key, value in params.items()}, **extra})
            for name, share, extra in shares]


def _sheet(film_stress, settings=None):
    """The square held in the plane by its pinned edges, one layer with a constant film stress [Pa], heated by 10 K."""
    from .selftests_shell import _FACES, _POISSON, _SHELL, _THIN, _YOUNGS as youngs, _flat_spec, _hold
    layer = {'thickness': _THIN, 'constants': 'isotropic', 'E': youngs, 'nu': _POISSON, 'alpha_1': _ALPHA,
             'stress_1': film_stress, 'constant_load': True}
    return _flat_spec('heated sheet', _SHELL, [
        FeatureSpec('edges', 'pinned', list(_FACES)),
        *(_hold(f'turn_{face}', [face], dof) for face, dof in _SQUARE.items()),
        FeatureSpec('film', 'layer', ['all'], layer),
        FeatureSpec('heat', 'thermal_load', ['all'], {'temperature_change': 10.0})], _STUDY, settings)


def _check_plates(_results):
    from .selftests_shell import _PLATE, _POISSON, _SHELL, _SIDE, _THIN, _YOUNGS as youngs, _flat_spec, _hold
    from .selftests_shell_structure import _HANGING_POINTS, _line_load, _strip
    checks = SubChecks()
    unit = math.pi ** 2 * youngs * _THIN ** 3 / (12.0 * (1.0 - _POISSON ** 2) * _SIDE ** 2)

    def plate(scaled=-unit, **constant):
        return _flat_spec('plate with a constant prestress', _PLATE, [
            FeatureSpec('edges', 'simply_supported', list(_SQUARE))], _STUDY,
            {'prestress_n_xx': scaled, **constant})
    checks.add_relative('plate, N_yy constant', _buckled(plate(constant_n_yy=-2.0 * unit))[1], 2.0, _PLATE_TOLERANCE)
    _check_relation(checks, 'plate, a part of N_xx', lambda part: plate((part - 1.0) * unit,
                                                                       constant_n_xx=-part * unit))

    def pushed(part):
        return _flat_spec('flat shell under edge loads', _SHELL, [
            *(_hold(f'edge_{face}', [face], 'u_z', dof) for face, dof in _SQUARE.items()),
            _hold('roller_x', ['x_lo'], 'u_x'), _hold('roller_y', ['y_lo'], 'u_y'),
            *_two_loads('edge_load', ['x_hi'], {'f_x': -unit, 'f_y': 0.0, 'f_z': 0.0}, part)], _STUDY)
    _check_relation(checks, 'shell, a part of an edge load', pushed)
    for name, spec in (('plate', plate(constant_n_xx=-4.3 * unit)), ('shell', pushed(5.0))):
        message = _refusal(spec)
        checks.add(f'{name}: constant loads beyond buckling refused', 'constant loads alone already buckle' in message,
                   message=message)

    heating = _buckled(_sheet(0.0))[1] * 10.0   # K at buckling; a layer without film stress leaves the factor alone
    checks.add_relative('sheet, heated', heating, 2.0 * unit * (1.0 - _POISSON) / (youngs * _ALPHA * _THIN),
                        _PLATE_TOLERANCE)
    stress = 3.0 * unit / _THIN
    checks.add_relative('sheet, constant film stress and coupled heat', _buckled(
        _sheet(stress, {'constant_coupled_loads': True}), {'temperature_rise': 2.0})[1],
        (heating + stress * (1.0 - _POISSON) / (youngs * _ALPHA) - 2.0) / 10.0, _RELATION)

    def strip(part):
        loads = [_line_load('weight', 'b_right', (-1e4 * part, 0.0, 0.0))] if part else []
        for load in loads:
            load.params['constant_load'] = True
        return _strip(geometry=_HANGING_POINTS, tip=np.array([-1e4 * (1.0 - part), 0.0, 0.0]), study=_STUDY, extra=[
            FeatureSpec('stiffener', 'rib', ['a_top', 'b_top'], {'width': 0.01, 'height': 0.03}), *loads])
    _check_relation(checks, 'shell, hanging joint and rib', strip)
    _check_estimates(checks, 'shell', pushed(_PART))
    _check_estimates(checks, 'plate', plate(constant_n_yy=-unit), solves=False)

    # a constant acceleration of the supports (weight) in the plane, against the same force per area
    def weighed(kind, params):
        spec = pushed(0.0)
        spec.physics[0].features.append(FeatureSpec('weight', kind, ['all'] if kind == 'surface_load' else [],
                                                    {**params, **_CONSTANT}))
        return _buckled(spec)[1]
    force = weighed('surface_load', {'f_x': -unit, 'f_y': 0.0, 'f_z': 0.0})
    checks.add_relative('shell, constant base acceleration', weighed(
        'base_acceleration', {'a_x': unit / (float32_value(2700.0) * _THIN), 'a_y': 0.0, 'a_z': 0.0}), force, 1e-6)
    checks.add_bound('shell, weight lowers the factor', force, 4.0)
    errors = _issues(_sheet(0.0), 'error')
    checks.add('a constant layer and a scaled heat load are valid', not errors, '; '.join(errors))
    alone = _sheet(1e6)
    alone.physics[0].features.pop()
    errors = _issues(alone, 'error')
    checks.add('film stress alone, constant', len(errors) == 1 and 'no load left to scale' in errors[0],
               '; '.join(errors))
    return checks.result()


CONSTANT_PLATE_CASES = (
    SelfTestCase(
        name='buckling_constant_loads_plates',
        label='Plate and shell: linear buckling with constant loads',
        description=('A simply supported square with a constant prestress across the scaled one against the Kirchhoff '
                     f'factor ({_PLATE_TOLERANCE:g}); a constant part r of the load against the factor of the whole, r '
                     '+ (1 - r) lambda = lambda_all, on the plate, a flat shell and a joined strip with hanging nodes '
                     'and a rib; a heated sheet whose film stress and coupled temperature stay constant (all '
                     f'{_RELATION:g}); constant loads beyond buckling are refused.'),
        specs=no_runs, check=_check_plates),
)


# ---- buckling_constant_loads_solids: a plane-strain film (L / h = 40, P2) between fixed ends with a built-in stress
# s0 and a stretch a of one end, both constant, and a constant coupled temperature T_c, heated by T: s0 + E' a / L -
# E alpha (T_c + lambda T) / (1 - nu) = -N_cr / h, N_cr = 4 pi^2 E' I / L^2 (Engesser shear correction). The ends hold
# the lateral strain: O(nu^2 h / L). Columns under end tractions on triangles and tetrahedra: the relation above.
_FILM, _FILM_NU, _FILM_STRESS = (0.04, 0.001), 0.25, float32_value(1.5e8)
_FILM_STRETCH, _FILM_HEAT, _FILM_COUPLED = 2e-5, 100.0, 8.0
_FILM_TOLERANCE = 1e-2


def _film(stretch=_FILM_STRETCH):
    length, height = _FILM
    return ModelSpec(
        title='Self-test: film under constant tension, heated', domain=DomainSpec(size_x=length, size_y=height),
        materials=[MaterialSpec('film', properties={
            'youngs_modulus': _YOUNGS, 'poisson_ratio': _FILM_NU, 'alpha': _ALPHA, 'initial_stress_xx': _FILM_STRESS},
            selection=['all'])],
        physics=[PhysicsSpec('solid', 'solid_mechanics', settings={
            'discretization': 'quadratic', 'constant_initial_stress': True, 'constant_coupled_loads': True}, features=[
            FeatureSpec('clamp', 'fixed', ['x_lo']),
            FeatureSpec('pull', 'displacement', ['x_hi'], {'u_x': stretch, 'u_y': 0.0, **_CONSTANT}),
            FeatureSpec('heat', 'temperature_change', ['all'], {'delta_T': _FILM_HEAT})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.5 * height)],
        solver_defaults=cpu_defaults(), study=_STUDY)


def _coarse_column():
    from .selftests_buckling import _COLUMN, _column_specs
    spec = _column_specs()['column']
    spec.meshes[0].dx = 0.5 * _COLUMN[1]
    return spec


def _pressed(weight):
    """The column of selftests_buckling, coarse, under a constant and a scaled end traction [Pa]."""
    spec = _coarse_column()
    spec.study = _STUDY
    spec.physics[0].features[1:] = [
        FeatureSpec('press', 'boundary_load', ['x_hi'], {'t_x': -1e7, 't_y': 0.0}),
        FeatureSpec('weight', 'boundary_load', ['x_hi'], {'t_x': weight, 't_y': 0.0, **_CONSTANT})]
    return spec


_SWEPT = {'film': (_film, (1e-5, 4e-5)), 'column': (_pressed, (-1e7, -4e7))}


def _solid_runs():
    """Sweeps of a constant stretch and a constant traction on one kept build."""
    specs = {}
    for name, (make, values) in _SWEPT.items():
        spec = make('p')
        spec.parameters = [ParameterSpec('p', values[0])]
        spec.physics[0].features.append(FeatureSpec('factors', 'buckling_table'))
        spec.study = StudySpec(type=LINEAR_BUCKLING_STUDY, settings=_STUDY.settings,
                               sweep=SweepSpec('p', list(values), reuse_build=True))
        specs[name] = spec
    return specs


def _check_solids(results_by_name):
    from .selftests_buckling import _COLUMN_3D_STRESS, _column_3d_specs
    checks = SubChecks()
    length, height = _FILM
    modulus, shear = _YOUNGS / (1.0 - _FILM_NU ** 2), _YOUNGS / (2.0 * (1.0 + _FILM_NU))
    euler = 4.0 * math.pi ** 2 * modulus * height ** 3 / (12.0 * length ** 2)
    critical = euler / (1.0 + euler / (5.0 / 6.0 * shear * height)) / height
    per_kelvin = _YOUNGS * _ALPHA / (1.0 - _FILM_NU)
    checks.add_relative('film', _buckled(_film(), {'temperature_rise': _FILM_COUPLED})[1],
                        ((critical + _FILM_STRESS + modulus * _FILM_STRETCH / length) / per_kelvin - _FILM_COUPLED)
                        / _FILM_HEAT, _FILM_TOLERANCE)

    def column(make, params, part):
        spec = make()
        spec.physics[0].features = [spec.physics[0].features[0], *_two_loads('boundary_load', ['x_hi'], params, part)]
        spec.study = _STUDY
        return spec
    flat = {'t_x': -2e7, 't_y': 0.0}
    _check_relation(checks, 'triangles', lambda part: column(_coarse_column, flat, part))
    _check_relation(checks, 'tetrahedra', lambda part: column(
        lambda: _column_3d_specs()['column'], {'t_x': -_COLUMN_3D_STRESS, 't_y': 0.0, 't_z': 0.0}, part))

    def tube(part):
        return ModelSpec(
            title='Self-test: tube under an end load', domain=DomainSpec(size_x=0.01, size_y=0.02),
            geometry=[GeometrySpec('wall', 'rectangle', {'x0': 0.008, 'x1': 0.01, 'y0': 0.0, 'y1': 0.02})],
            materials=[MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.25},
                                    selection=['wall'])],
            physics=[PhysicsSpec('solid', 'solid_mechanics', settings={'geometry': 'axisymmetric'}, features=[
                FeatureSpec('clamp', 'fixed', ['y_lo']),
                *_two_loads('boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': -1e9}, part)])],
            meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.001)],
            solver_defaults=cpu_defaults(), study=_STUDY)
    _check_relation(checks, 'axisymmetric tube', tube)
    _check_estimates(checks, 'triangles', column(_coarse_column, flat, _PART))
    message = _refusal(column(_coarse_column, {name: 50.0 * value for name, value in flat.items()}, 0.9))
    checks.add('constant loads beyond buckling refused', 'constant loads alone already buckle' in message,
               message=message)
    for name, (make, values) in _SWEPT.items():
        sweep = results_by_name[name].summary()['sweep']
        checks.add(f'{name}: one build', sweep.get('builds') == 1 and not sweep.get('failed'), sweep.get('builds'))
        tables = results_by_name[name].sweep_result('solid', 'factors')
        for index, (table, value) in enumerate(zip(tables, values)):
            checks.add_relative(f'{name}: swept constant load {index + 1}', table['rows'][0][1],
                                _buckled(make(value))[1], _RELATION)
    # the overridden constant part of a support: a later one holds the same face at 0
    pushed = _film()
    pushed.solver_defaults.model_check = 'warning'   # two supports at different values are refused otherwise
    pushed.physics[0].features.append(FeatureSpec('stop', 'displacement', ['x_hi'], {'u_x': 0.0, 'u_y': 0.0}))
    checks.add_relative('a later support replaces the constant one', _buckled(
        pushed, {'temperature_rise': _FILM_COUPLED})[1],
        ((critical + _FILM_STRESS) / per_kelvin - _FILM_COUPLED) / _FILM_HEAT, _FILM_TOLERANCE)
    return checks.result()


CONSTANT_SOLID_CASES = (
    SelfTestCase(
        name='buckling_constant_loads_solids',
        label='Solid mechanics: linear buckling with constant loads',
        description=('A plane-strain film between fixed ends whose built-in stress, stretch and coupled temperature '
                     'stay constant while it is heated, against the clamped column with shear correction '
                     f'({_FILM_TOLERANCE:g}); a constant part of the end traction against the factor of the whole on '
                     f'triangles (plane, axisymmetric) and tetrahedra ({_RELATION:g}); constant loads swept on a kept '
                     'build against fresh ones; constant loads beyond buckling are refused.'),
        specs=_solid_runs, check=_check_solids),
)
