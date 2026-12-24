"""Self-tests of the structural error indicators (traction_jumps.py, solid_indicators.py, section_jumps.py;
definition.py registers them): zero for fields the elements represent exactly under every kind of known traction, the
rate of the sum under uniform refinement, the largest value at a stress concentration, and refinement runs of
a solid on tetrahedra and of a plate."""
import math

import numpy as np

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import (AdaptationSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, StudySpec)
from .selftests_interface_layers import _STACK_TYPES, _stack_spec
from .selftests_plate import navier_mindlin_centre

_PHYSICS = 'structure'
_SIDE = 1e-3
_YOUNGS, _POISSON = 10e6, 0.3
_LOAD = 1e6                 # Pa
_EXACT = 1e-12              # indicator / its scale of an exactly represented field (float32 materials cancel out)


def _solved(spec, log=lambda level, message: None):
    """(eta^2 values, solver) of a static solve on the cpu; the session is closed."""
    from ...model.builder import build
    session = build(spec, log=log)
    try:
        solver = session.sim.physics[spec.physics[0].name]
        solver.step(0.0, math.inf)
        return np.asarray(solver.error_indicator(), dtype=np.float64), solver
    finally:
        session.close()


def _block(title, type_name, size, cell, settings, features, *, geometry=(), kind=None, properties=None):
    """A solid filling its domain, builtin mesh of size `cell`, cpu."""
    kind = kind or (TETRAHEDRON_MESH if len(size) == 3 else TRIANGLE_MESH)
    mesher = {} if kind == TENSOR_MESH else {'mesher': 'builtin'}
    return ModelSpec(
        title=f'Self-test: {title} ({type_name})',
        domain=DomainSpec(**{f'size_{axis}': value for axis, value in zip('xyz', size)}), geometry=list(geometry),
        materials=[MaterialSpec('solid', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                     **(properties or {})}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, type_name, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='mesh', kind=kind, mode='uniform', dx=cell, **mesher)], solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY))


def _scale(solver, stress, cell) -> float:
    """h / c x stress^2 x surface: eta^2 of a surface whose traction `stress` were forgotten."""
    dimension = solver.domain.mesh.points.shape[1] if hasattr(solver.domain, 'mesh') else 3
    return cell / _YOUNGS * stress ** 2 * _SIDE ** (dimension - 1)


# ---- solid_indicator_patch: uniform stress under every known traction, so eta^2 = 0: the stack of
# selftests_interface_layers (springs, tractions, a heated elastic layer: all four element-mesh solids), a rubber block
# (neo-Hookean) between mirror planes squeezed by a pressure that follows its surface and by a rigid plane, a heated
# strip periodic in x (sigma_xx != 0 on the periodic sides) and a block with a crack under the pressure that its
# faces carry in the uniform state.
def _plane_contact(axes):
    values = {f'point_{axis}': 0.0 for axis in axes}
    values.update({f'normal_{axis}': 0.0 for axis in axes})
    values.update({f'normal_{axes[-1]}': -1.0, f'point_{axes[-1]}': 0.97 * _SIDE, 'method': 'augmented_lagrangian',
                   'penalty_factor': 10.0})
    return values


def _rubber_spec(type_name, discretization, radius=None):
    """radius: the press is a sphere of that radius, as good as a plane when far larger than the block."""
    axes = 'xyz' if type_name.endswith('_3d') else 'xy'
    top = f'{axes[-1]}_hi'
    settings = {'material_model': 'neo_hookean', 'discretization': discretization, 'load_steps': 2, 'tolerance': 1e-11,
                'contact_tolerance': 1e-9, 'max_iterations': 30, 'contact_iterations': 60}
    press = _plane_contact(axes)
    if radius is not None:
        press.update(shape='sphere', radius=radius, point_z=press['point_z'] + radius)
        settings.update(tolerance=1e-8, contact_tolerance=1e-6)   # above the round-off of a gap |y - centre| - radius
    return _block('rubber block squeezed by gas and a rigid plane', type_name, (_SIDE,) * len(axes), 0.5 * _SIDE,
                  settings, [
                      FeatureSpec('symmetry', 'roller', [f'{axis}_lo' for axis in axes]),
                      FeatureSpec('gas', 'pressure_load', ['x_hi'], {'pressure': _LOAD, 'surface': 'deformed'}),
                      FeatureSpec('press', 'rigid_contact', [top], press)])


def _check_patch(_results):
    checks = SubChecks()
    for type_name in _STACK_TYPES:
        eta, solver = _solved(_stack_spec(type_name))
        scale = 0.5e-3 / 70e9 * 0.5e6 ** 2 * _SIDE ** (solver.domain.mesh.points.shape[1] - 1)
        checks.add_error(f'{type_name}: springs, layer, tractions', eta.sum() / scale, _EXACT)
    for type_name, discretization in (('nonlinear_solid', 'quadratic'), ('nonlinear_solid_3d', 'quadratic'),
                                      ('nonlinear_solid_3d', 'linear')):
        eta, solver = _solved(_rubber_spec(type_name, discretization))
        checks.add_error(f'{type_name} {discretization}: following pressure, contact',
                         eta.sum() / _scale(solver, _LOAD, 0.5 * _SIDE), 1e-10)
        checks.add_bound(f'{type_name} {discretization}: contact pressure',
                         float(solver.contacts[1].state['pressure'].max()), 0.1 * _LOAD, at_least=True)
    eta, solver = _solved(_rubber_spec('nonlinear_solid_3d', 'linear', radius=1e5 * _SIDE))   # sagitta 1e-5 sides
    checks.add_error('nonlinear_solid_3d: contact with a large sphere',
                     eta.sum() / _scale(solver, _LOAD, 0.5 * _SIDE), 1e-6)
    for type_name in ('solid_mechanics', 'solid_mechanics_3d'):   # the outline of 'lower' holds the elastic layer
        spec, warned = _stack_spec(type_name), []
        spec.physics[0].features.append(FeatureSpec('on_layer', 'boundary_load', ['lower'], {'t_x': _LOAD}))
        eta, solver = _solved(spec, log=lambda level, message: warned.append(message)
                              if 'error indicator' in message else None)
        solver.error_indicator()
        checks.add(f'{type_name}: a traction on an interface is reported as left out once', len(warned) == 1
                   and 'a traction on an interface' in warned[0] and np.all(np.isfinite(eta)), warned)
    hole = GeometrySpec('hole', 'rectangle', {'x0': 0.25 * _SIDE, 'y0': 0.25 * _SIDE, 'x1': 0.75 * _SIDE,
                                              'y1': 0.5 * _SIDE})
    spec = _block('block with a hole under pressure all round', 'solid_mechanics', (_SIDE, _SIDE), 0.25 * _SIDE, {}, [
        FeatureSpec('floor', 'roller', ['x_lo', 'y_lo']),
        FeatureSpec('gas', 'boundary_load', ['x_hi', 'y_hi', 'hole'], {'t_x': 0.0, 't_y': 0.0, 'pressure': _LOAD})],
        geometry=[hole])
    spec.materials.append(MaterialSpec('void', properties={'youngs_modulus': 0.0}, selection=['hole']))
    eta, solver = _solved(spec)
    checks.add_error('pressure on the outline of a hole', eta.sum() / _scale(solver, _LOAD, 0.25 * _SIDE), _EXACT)
    heat = [FeatureSpec('floor', 'fixed', ['y_lo']),
            FeatureSpec('heat', 'temperature_change', ['all'], {'delta_T': 10.0})]
    eta, solver = _solved(_block('heated periodic strip', 'solid_mechanics', (_SIDE, _SIDE), 0.25 * _SIDE,
                                 {'periodic_x': True}, heat, properties={'alpha': 1e-3}))
    checks.add_error('periodic sides', eta.sum() / _scale(solver, 1e-2 * _YOUNGS, 0.25 * _SIDE), _EXACT)
    slit = GeometrySpec('slit', 'line', {'x0': 0.0, 'y0': 0.5 * _SIDE, 'x1': 0.5 * _SIDE, 'y1': 0.5 * _SIDE})
    squeezed = [FeatureSpec('floor', 'roller', ['x_lo', 'y_lo']),
                FeatureSpec('top', 'boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': -_LOAD}),
                FeatureSpec('crack', 'crack', ['slit'], {'pressure': _LOAD, 'results': 'none'})]
    eta, solver = _solved(_block('crack that carries its pressure', 'solid_mechanics', (_SIDE, _SIDE), 0.25 * _SIDE,
                                 {}, squeezed, geometry=[slit]))
    checks.add_error('crack faces', eta.sum() / _scale(solver, _LOAD, 0.25 * _SIDE), _EXACT)
    return checks.result()


# ---- solid_indicator_rates: a bar held against sideways motion (rollers) under its own weight, sigma_zz = -f (L - z):
# P2 holds it exactly, the P1 stress jumps by ~h, so the sum falls with h^2; a bar clamped at one end and pulled at the
# other (nu 0.3): the stress is singular along the rim of the clamp, where the largest indicator must sit, and the
# nonlinear solids with the linear law see the linear solid's jumps.
_BAR = (0.5e-3, 0.5e-3, 1e-3)
_WEIGHT = 1e9               # N/m^3
_RATE = (3.0, 5.0)          # eta^2 at h over h / 2: 4


def _weight_spec(discretization, cell):
    return _block('bar under its own weight', 'solid_mechanics_3d', _BAR, cell, {'discretization': discretization}, [
        FeatureSpec('slide', 'roller', ['x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo']),
        FeatureSpec('weight', 'body_force', ['all'], {'f_x': 0.0, 'f_y': 0.0, 'f_z': -_WEIGHT})])


def _pulled_spec(type_name, cell, settings=None, kind=None):
    three_d = type_name.endswith('_3d')
    axes = 'xyz' if three_d else 'xy'
    pull = {f't_{axis}': 0.0 for axis in axes[:-1]}
    return _block('clamped bar, pulled', type_name, _BAR if three_d else _BAR[1:], cell, settings or {}, [
        FeatureSpec('clamp', 'fixed', [f'{axes[-1]}_lo']),
        FeatureSpec('pull', 'boundary_load', [f'{axes[-1]}_hi'], {**pull, f't_{axes[-1]}': 1e3})], kind=kind)


def _rim_distance(solver, eta) -> float:
    """Distance of the element with the largest indicator from the rim of the clamp (over all coordinates)."""
    mesh = solver.domain.mesh
    cells = mesh.tets if mesh.points.shape[1] == 3 else mesh.triangles
    centre = mesh.points[cells[int(np.argmax(eta))]].mean(axis=0)
    beside = np.minimum(centre[:-1], np.array(_BAR[-len(centre):-1]) - centre[:-1]).min()
    return float(max(centre[-1], beside))


def _check_rates(_results):
    checks = SubChecks()
    weight_scale = 0.25e-3 / _YOUNGS * (_WEIGHT * _BAR[2]) ** 2 * _BAR[0] * _BAR[1]
    exact = _solved(_weight_spec('quadratic', 0.25e-3))[0].sum()
    checks.add_error('tetrahedra P2: weight', exact / weight_scale, _EXACT)
    totals = [_solved(_weight_spec('linear', cell))[0].sum() for cell in (0.25e-3, 0.125e-3)]
    ratio = totals[0] / totals[1]
    checks.add('tetrahedra P1: rate', _RATE[0] <= ratio <= _RATE[1] and totals[0] > 1e-3 * weight_scale, ratio,
               totals=totals, scale=weight_scale)
    for dimension, cell in (('', 0.0625e-3), ('_3d', 0.125e-3)):
        linear, solver = _solved(_pulled_spec(f'solid_mechanics{dimension}', cell))
        checks.add_bound(f'solid_mechanics{dimension}: largest at the rim of the clamp', _rim_distance(solver, linear),
                         cell)
        nonlinear, _ = _solved(_pulled_spec(f'nonlinear_solid{dimension}', cell, {'tolerance': 1e-11}))
        checks.add_error(f'nonlinear_solid{dimension}: as the linear solid', np.abs(nonlinear - linear).max()
                         / linear.max(), 1e-6)
    parts, _ = _solved(_pulled_spec('solid_mechanics_3d', 0.0625e-3, kind=TENSOR_MESH))
    peak = np.unravel_index(int(np.argmax(parts.sum(axis=0))), parts.shape[1:])
    on_side = [index in (0, count - 1) for index, count in zip(peak[:2], parts.shape[1:3])]
    checks.add('bricks: largest at the rim of the clamp', parts.shape == (3, 8, 8, 16) and any(on_side)
               and peak[2] <= 1, [int(index) for index in peak])
    return checks.result()


# ---- section_indicator: the plate and the shell.
_PLATE_SIDE, _THICKNESS = 1.0, 0.1   # thicker than the elements: below that MITC3's shear oscillation dominates the sum
_KAPPA = (2e-3, 1e-3)       # curvatures of the bent plate [1/m]
_METAL = (70e9, 0.3)
_EDGE_LOAD = 1e5            # N/m
_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')


def _sheet(title, type_name, size, cell, settings, features, poisson=_METAL[1], geometry=()):
    return _block(title, type_name, size, cell, {'thickness': _THICKNESS, **settings}, features, geometry=geometry,
                  properties={'youngs_modulus': _METAL[0], 'poisson_ratio': poisson})


def _plate_spec(cell, type_name='plate'):
    load = FeatureSpec('load', 'pressure', ['all'], {'pressure': 1e3})
    if type_name == 'plate':
        return _sheet('plate under pressure', type_name, (_PLATE_SIDE,) * 2, cell, {},
                      [FeatureSpec('edges', 'simply_supported', list(_FACES)), load])
    return _sheet('flat shell under pressure', type_name, (_PLATE_SIDE,) * 2, cell, {'surface': 'flat'},
                  [FeatureSpec('edges', 'pinned', list(_FACES)),
                   FeatureSpec('turn_x', 'constraint', ['x_lo', 'x_hi'], {'theta_x': True}),
                   FeatureSpec('turn_y', 'constraint', ['y_lo', 'y_hi'], {'theta_y': True}), load])


def _bent(solver, dofs_per_node):
    """(eta^2 sum, closed form) of the free plate bent to constant curvatures: no jump inside, M n on the outline,
    whose edges of length L give L^2 |M n|^2 / D each."""
    points = np.asarray(solver.domain.mesh.points, dtype=np.float64)
    x, y = points[:, 0], points[:, 1]
    state = np.zeros((len(points), dofs_per_node))
    bend = (_KAPPA[0] * x, _KAPPA[1] * y)             # beta = -grad w
    deflection = -0.5 * (_KAPPA[0] * x * x + _KAPPA[1] * y * y)
    if dofs_per_node == 3:
        state[:, 0], state[:, 1], state[:, 2] = deflection, *bend
    else:
        state[:, 2], state[:, 4], state[:, 3] = deflection, bend[0], -bend[1]
    solver.held[:] = False
    solver._show(state.ravel(), np.zeros(state.size))
    modulus = solver._modulus if dofs_per_node == 3 else solver._blocks.modulus
    d_11, d_12 = float(modulus[0, 0, 0]), float(modulus[0, 0, 1])
    moments = (d_11 * _KAPPA[0] + d_12 * _KAPPA[1], d_12 * _KAPPA[0] + d_11 * _KAPPA[1])
    squares = [sum(float(np.sum(np.diff(np.sort(along[across == side])) ** 2)) for side in (0.0, _PLATE_SIDE))
               for across, along in ((x, y), (y, x))]
    return (float(np.sum(solver.error_indicator())),
            sum(square * moment ** 2 for square, moment in zip(squares, moments)) / d_11)


def _check_sections(_results):
    from .plate_shell_response import ShownResponse
    from .section_jumps import _shared_jumps
    checks = SubChecks()
    cell = _PLATE_SIDE / 16
    coarse, plate = _solved(_plate_spec(cell))
    shell_values, shell = _solved(_plate_spec(cell, 'shell'))
    checks.add_error('flat shell as the plate', np.abs(shell_values - coarse).max() / coarse.max(), 1e-8)
    fine = _solved(_plate_spec(0.5 * cell))[0]
    ratio = coarse.sum() / fine.sum()
    checks.add('plate: rate', _RATE[0] <= ratio <= _RATE[1], ratio, totals=[coarse.sum(), fine.sum()])
    for name, solver, width in (('plate', plate, 3), ('shell', shell, 6)):
        total, expected = _bent(solver, width)
        checks.add_relative(f'{name}: constant curvature, free edges', total, expected, 1e-9)
    plate.shown_response = ShownResponse(1.0, np.zeros_like(plate._shown))   # its real part is no static state
    try:
        plate.error_indicator()
        checks.add('plate: a frequency response is refused', False, None)
    except ValueError as error:
        checks.add('plate: a frequency response is refused', 'frequency response' in str(error), str(error))
    plate.shown_response = None
    load = [FeatureSpec('end', 'fixed', ['y_lo']),
            FeatureSpec('pull', 'edge_load', ['y_hi'], {'f_x': 0.0, 'f_y': _EDGE_LOAD, 'f_z': 0.0})]
    scale = _EDGE_LOAD ** 2 / (_METAL[0] * _THICKNESS)
    fold = [GeometrySpec('half', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 0.25, 'y1': 0.5})]
    runs = {'folded strip': ({'surface': 'explicit', 'surface_height': '0.7*abs(x - 0.25)'}, fold),
            'stretched strip': ({'surface': 'flat', 'large_deflection': True, 'newton_tolerance': 1e-12,
                                 'thickness': 1e-5}, ())}
    for name, (settings, geometry) in runs.items():
        eta, solver = _solved(_sheet(name, 'shell', (0.5, 0.5), 0.125, settings, load, poisson=0.0, geometry=geometry))
        forgotten = scale * _THICKNESS / solver.thickness * 0.125 * 0.5   # the loaded edge without its load
        checks.add_error(f'{name}: uniform tension', eta.sum() / forgotten, _EXACT)
        if solver.large_deflection:
            checks.add_bound('stretched strip: strain', float(np.abs(solver._shown).max()) / 0.5, 0.05, at_least=True)
        else:
            normals = np.unique(np.round(solver._rotation[:, 2], 9), axis=0)
            checks.add('folded strip: two flat halves', len(normals) == 2, normals.tolist())
    # a pressurised tube with fixed ends: the edges on the closed seam are shared, only the ends are one-sided
    turn, step = 2.0 * math.pi * 0.2, math.pi * 0.025
    ends = [FeatureSpec('ends', 'fixed', ['y_lo', 'y_hi']), FeatureSpec('gas', 'pressure', ['all'], {'pressure': 1e4})]
    eta, solver = _solved(_sheet('closed tube', 'shell', (turn, 0.5), step,
                                 {'surface': 'cylinder', 'radius': 0.2, 'closed_seam': True}, ends))
    points, nodes = np.asarray(solver.domain.mesh.points), solver._element_dofs[:, ::6] // 6
    _, share = _shared_jumps(nodes, np.zeros((len(nodes), 3, 2, 1)), np.zeros((len(points), 1), dtype=bool))
    on_ends = int(np.sum(points[:, 1] == 0.0) + np.sum(points[:, 1] == points[:, 1].max())) - 2
    checks.add('closed tube: one-sided edges only at the ends', int(np.sum(share == 1.0)) == on_ends
               and bool(np.all(np.isfinite(eta))) and eta.sum() > 0.0, [int(np.sum(share == 1.0)), on_ends])
    return checks.result()


# ---- solid_plate_adaptation: the refinement study with these indicators: the clamped bar on builtin tetrahedra (bands)
# and the plate on triangles (locally). The meshes grow, the indicator sum falls, and the deflection comes closer to
# the reference at every level: the bar's on P2 elements of the first mesh, the plate's Navier series.
def _adaptation_specs():
    bar, plate = _pulled_spec('solid_mechanics_3d', 0.125e-3, {'discretization': 'linear'}), _plate_spec(0.125)
    quadratic = _pulled_spec('solid_mechanics_3d', 0.125e-3)
    for spec in (bar, quadratic):
        spec.derived_values = [DerivedValueSpec('top', f'{_PHYSICS}_u_z', [], 'max')]
    plate.geometry = [GeometrySpec('centre', 'point', {'x': 0.5 * _PLATE_SIDE, 'y': 0.5 * _PLATE_SIDE})]
    plate.derived_values = [DerivedValueSpec('top', f'{_PHYSICS}_w', [], 'at', point='centre')]
    for spec in (bar, plate):
        spec.study.adaptation = AdaptationSpec('top', method='adaptive', tolerance=1e-9, max_levels=2, growth=2.0)
    return {'bar': bar, 'quadratic': quadratic, 'plate': plate}


def _check_adaptation(results):
    checks = SubChecks()
    references = {'bar': float(results['quadratic'].summary()['derived']['top']),
                  'plate': navier_mindlin_centre(_THICKNESS)}
    for name, reference in references.items():
        levels = results[name].summary()['convergence']['levels']
        cells, values, totals = ([record[key] for record in levels]
                                 for key in ('refined_cells', 'value', 'indicator_total'))
        checks.add(f'{name}: three levels', [record['status'] for record in levels] == ['completed'] * 3
                   and cells[0] < cells[1] < cells[2], cells)
        checks.add(f'{name}: the indicator sum falls', totals[0] > totals[1] > 0.0, totals[:2])
        errors = [abs(value / reference - 1.0) for value in values]
        checks.add(f'{name}: closer to the reference at every level', errors[0] > errors[1] > errors[2], errors)
    return checks.result()


ERROR_INDICATOR_CASES = (
    SelfTestCase(
        name='solid_indicator_patch',
        label='Error indicators of the solids: zero for uniform stress under every known traction',
        description='Uniform stress states the elements hold exactly, so the traction-jump indicator must vanish '
                    'relative to h / E x traction^2 x surface: blocks on springs across a heated elastic layer under '
                    'tension and shear (the four element-mesh solids), a neo-Hookean block between mirror planes '
                    'squeezed by a following pressure and a rigid plane (2D P2, 3D P1 and P2) or a very large '
                    'sphere (1e-6), a block with a hole under pressure all round, a heated strip with periodic '
                    'sides, a crack whose faces carry the pressure of the uniform state. A traction on the '
                    'interface of the linear solids is reported once as left out.',
        specs=lambda: {}, check=_check_patch),
    SelfTestCase(
        name='solid_indicator_rates',
        label='Error indicators of the solids: rate under refinement, stress concentration, linear against nonlinear',
        description='A bar under its own weight on tetrahedra: the indicator vanishes for P2 (exact) and its sum falls '
                    'with h^2 for P1 (ratio 3 to 5 per halving); a clamped bar in tension: the largest value at the '
                    'rim of the clamp (triangles, tetrahedra, bricks) and the nonlinear solids with the linear law '
                    'agree with the linear ones per element (1e-6).',
        specs=lambda: {}, check=_check_rates),
    SelfTestCase(
        name='section_indicator',
        label='Error indicators of the plate and the shell: closed forms, folds, seam, rate',
        description='A free plate and flat shell bent to constant curvatures: only the outline counts, h / D x the '
                    'integral of |M n|^2 (1e-9); uniform tension along a folded strip and a strongly stretched one: 0; '
                    'the flat shell equals the plate on the same mesh; the sum of a simply supported plate falls with '
                    'h^2 (ratio 3 to 5 per halving); the edges on the closed seam of a tube are shared ones.',
        specs=lambda: {}, check=_check_sections),
    SelfTestCase(
        name='solid_plate_adaptation',
        label='Mesh refinement of a clamped bar on tetrahedra and of a plate',
        description='Two adaptive levels each: the meshes grow, the sum of the indicators falls and the '
                    'deflection comes closer to its reference (P2 elements; Navier series) at every level.',
        specs=_adaptation_specs, check=_check_adaptation),
)
