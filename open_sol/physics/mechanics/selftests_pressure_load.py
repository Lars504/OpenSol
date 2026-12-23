"""Self-tests of the pressure_load feature of the nonlinear solids (pressure_load.py; definition_nonlinear_solid and
definition_nonlinear_solid3d register them): the kernels alone (load stiffness against central differences, balance and
symmetry on a closed surface, refusals; no run) and blocks in homogeneous states with a scalar reference: true pressure
on every free face and on one face with a free rim, a dead pressure on a small-strain block. A few elements, CPU."""
import math

import numpy as np

from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, no_runs
from ...model.spec import FeatureSpec, GeometrySpec, StudySpec
from . import selftests_nonlinear_solid as solid_2d
from . import selftests_nonlinear_solid3d as solid_3d

_PHYSICS = 'structure'
_POINT = 'p'

# ---- pressure_load_kernels: a 2 x 2 square (x from 1) and a 2 x 2 x 2 box of side 1 m, displacements uniform in
# +-0.08 m on every dof (P1, P2), unit pressure. K_p d = symmetric + unsymmetric blocks against the central difference
# of -f along a random d (forces at most quadratic in u: exact up to round-off / step). Closed surface (all outer
# facets): force and moment sum to zero (axisymmetric: the axial force), the unsymmetric part cancels and the swept
# volume equals minus the change of the enclosed one (divergence theorem on the same surface); the top side alone leaves
# an unsymmetric part.
_JITTER = 0.08
_STEP = 1e-4
_FD_TOLERANCE = 1e-9
_BALANCE_TOLERANCE = 1e-12


def _square_mesh():
    from ...fem.mesh import build_triangle_mesh
    grid_x, grid_y = np.meshgrid(np.linspace(1.0, 2.0, 3), np.linspace(0.0, 1.0, 3), indexing='ij')
    triangles = []
    for corner in (0, 1, 3, 4):
        triangles += [(corner, corner + 3, corner + 4), (corner, corner + 4, corner + 1)]
    return build_triangle_mesh(np.column_stack([grid_x.ravel(), grid_y.ravel()]), np.array(triangles),
                               window=(1.0, 0.0, 2.0, 1.0))


def _box_mesh():
    from ...fem.mesh3d import structured_box_mesh
    return structured_box_mesh(*(np.linspace(0.0, 1.0, 3),) * 3)


def _enclosed_volume(load, displacement) -> float:
    """int x . n da / d over the closed surface moved by a displacement (axisymmetric: int 2 pi r z n_z ds)."""
    moved = displacement.reshape(-1, load.dimension)[load.trace]
    forces = load._unit_forces(load.reference + moved)[0]
    positions = load.reference + moved
    if load.axisymmetric:
        return -float(np.sum(forces[..., 1] * positions[..., 1]))
    return -float(np.sum(forces * positions)) / load.dimension


def _check_kernels(results_by_name):
    from ...fem.dofs import lagrange_dofs
    from ...fem.dofs3d import lagrange_dofs_3d
    from ...fem.fixed_pattern import scatter_add
    from .pressure_load import PressureLoad, skew_operator
    checks = SubChecks()
    rng = np.random.default_rng(20261223)
    for label, mesh, axisymmetric in (('planar', _square_mesh(), False), ('axisymmetric', _square_mesh(), True),
                                      ('3D', _box_mesh(), False)):
        volumetric = label == '3D'
        pairs, facets = (mesh.face_elements, mesh.faces) if volumetric else (mesh.edge_elements, mesh.edges)
        outer = np.flatnonzero(pairs[:, 1] < 0)
        heights = mesh.points[facets.astype(np.int64)][..., -1]
        top = outer[np.all(heights[outer] > 1.0 - 1e-9, axis=1)]
        for order in (1, 2):
            name = f'{label} P{order}'
            dofs = lagrange_dofs_3d(mesh, order) if volumetric else lagrange_dofs(mesh, order)
            dimension = mesh.points.shape[1]
            n_vector = dimension * dofs.n_dofs
            layout = ((np.ones(mesh.n_elements, dtype=bool), 1.0) if volumetric
                      else (dofs, dofs.n_dofs, axisymmetric, 1.0))
            closed, lid = PressureLoad('closed', outer, lambda t: 1.0), PressureLoad('lid', top, lambda t: 1.0)
            for load in (closed, lid):
                load.bind(dofs, *layout)
            displacement = rng.uniform(-_JITTER, _JITTER, n_vector)
            free = np.ones(n_vector, dtype=bool)

            force, tangent, record = lid.evaluate(displacement, 0.0, n_vector)
            direction = rng.uniform(-1.0, 1.0, n_vector)
            blocks = tangent()[0][1] + lid.skew_blocks(record)
            product = np.zeros(n_vector)
            scatter_add(product, lid.vector_local, np.einsum('kab,kb->ka', blocks, direction[lid.vector_local]))
            difference = (lid.evaluate(displacement - _STEP * direction, 0.0, n_vector)[0]
                          - lid.evaluate(displacement + _STEP * direction, 0.0, n_vector)[0]) / (2.0 * _STEP)
            checks.add_error(f'{name}: load stiffness', np.abs(product - difference).max() / np.abs(difference).max(),
                             _FD_TOLERANCE)
            checks.add(f'{name}: a free rim leaves an unsymmetric part',
                       skew_operator([(lid, record)], free) is not None)

            force, tangent, record = closed.evaluate(displacement, 0.0, n_vector)
            checks.add(f'{name}: closed surface, symmetric', skew_operator([(closed, record)], free) is None)
            nodal = force.reshape(-1, dimension)
            scale = float(np.abs(nodal).sum())
            total = nodal.sum(axis=0)
            checks.add_error(f'{name}: closed surface, force',
                             np.abs(total[1:] if axisymmetric else total).max() / scale, _BALANCE_TOLERANCE)
            if not axisymmetric:
                x = np.asarray(dofs.dof_points()) + displacement.reshape(-1, dimension)
                moment = (np.cross(x, nodal).sum(axis=0) if volumetric
                          else np.sum(x[:, 0] * nodal[:, 1] - x[:, 1] * nodal[:, 0]))
                checks.add_error(f'{name}: closed surface, moment', np.abs(moment).max() / scale, _BALANCE_TOLERANCE)
            closed.accept(record)
            change = _enclosed_volume(closed, displacement) - _enclosed_volume(closed, np.zeros(n_vector))
            checks.add_error(f'{name}: swept volume', abs(closed.volume_change() + change), 1e-11)
            dead = PressureLoad('dead', top, lambda t: 1.0, follows=False)
            dead.bind(dofs, *layout)
            force, tangent, record = dead.evaluate(displacement, 0.0, n_vector)
            area = math.pi * 3.0 if axisymmetric else 1.0
            checks.add_error(f'{name}: dead load', abs(force.reshape(-1, dimension)[:, -1].sum() / -area - 1.0), 1e-12)
            checks.add(f'{name}: dead load without stiffness', tangent() == [] and dead.groups == [])
        inner = np.flatnonzero(pairs[:, 1] >= 0)
        checks.add_raises(f'{label}: facets inside the solid refused',
                          lambda: PressureLoad('inside', inner, lambda t: 1.0).bind(dofs, *layout))
    return checks.result()


# ---- blocks: unit cube / square of 1 mm, neo-Hookean E 10 MPa, nu 0.3, true pressure 3 MPa, rollers on the low sides.
# 'closed': pressure on every free side, sigma = -p I: P(l) / l^(n - 1) = -p with n equal stretches (axisymmetric and 3D
# n = 3). 'open': pressure on the top only, its rim free to spread (the unsymmetric part acts): P_x(l_t, l) = 0,
# P_y(l_t, l) = -p l_t^k, k = 1 plane strain, 2 in 3D. A nominal traction gives another stretch in both. The states lie
# in the P1 space, so any mesh is exact. 'undeformed': linear_elastic, strain -p (1 - 2 nu) / E, force -p A_0.
_SIDE = 1e-3
_RUBBER = (10e6, 0.3)
_PRESSURE = 3e6
_INNER = 0.5 * _SIDE
_TOLERANCE = 1e-6
_NEWTON_PER_INCREMENT = 8   # quadratic Newton on a quarter of the load (without the load stiffness: more; guess)
_LOAD_STEPS = 4


def _block_spec(module, title, order, loaded, settings=None, surface='deformed'):
    dimension = 3 if module is solid_3d else 2
    axes = 'xyz'[:dimension]
    settings = {'material_model': 'neo_hookean', 'load_steps': _LOAD_STEPS, 'tolerance': 1e-10, 'max_iterations': 20,
                'discretization': order, **(settings or {})}
    held = ['y_lo'] if settings.get('geometry') == 'axisymmetric' else [f'{axis}_lo' for axis in axes]
    features = [FeatureSpec('symmetry', 'roller', held),
                FeatureSpec('gas', 'pressure_load', loaded, {'pressure': _PRESSURE, 'surface': surface}),
                *module._probes([f'u_{axis}' for axis in axes] + ['stress_yy'])]
    return module._spec(title, (_SIDE,) * dimension, settings, features,
                        {'youngs_modulus': _RUBBER[0], 'poisson_ratio': _RUBBER[1]}, _INNER,
                        StudySpec(type=STATIONARY_STUDY),
                        geometry=[GeometrySpec(_POINT, 'point', {axis: _INNER for axis in axes})])


def _stretches(dimensions, closed) -> tuple:
    """(lateral, axial) stretch of the block (dimensions: 2 plane strain, 3 axisymmetric or 3D)."""
    youngs, poisson = (float32_value(value) for value in _RUBBER)
    n_lateral = dimensions - 1

    def nominal(lateral, axial):
        ones = [1.0] * (3 - dimensions)
        return solid_2d._neo_hookean_nominal([lateral, axial] + [lateral] * (n_lateral - 1) + ones, youngs, poisson)

    def lateral_of(axial):
        return axial if closed else solid_2d._lateral_stretch(lambda value: nominal(value, axial)[0])

    low, high = 0.4, 1.0
    for _ in range(100):
        middle = 0.5 * (low + high)
        lateral = lateral_of(middle)
        if nominal(lateral, middle)[1] + _PRESSURE * lateral ** n_lateral > 0.0:
            high = middle
        else:
            low = middle
    return lateral_of(0.5 * (low + high)), 0.5 * (low + high)


def _counters(results) -> dict:
    return results.summary()['solvers'][_PHYSICS]['counters']


def _check_block(checks, name, module, results, dimensions, closed, area, axis):
    """Displacements at the probe, stress, resultant force and swept volume of a finite-strain run; area: undeformed
    loaded area normal to `axis`, the axial one."""
    lateral, axial = _stretches(dimensions, closed)
    n_lateral = dimensions - 1
    axes = 'xyz' if module is solid_3d else 'xy'
    for direction in axes:
        stretch = axial if direction == axis else lateral
        value = module._series(results, f'u_{direction}')[1][-1]
        checks.add_error(f'{name}: u_{direction}', abs(value / _INNER - (stretch - 1.0)) / abs(axial - 1.0), _TOLERANCE)
    stress = module._series(results, 'stress_yy')[1][-1]
    expected = -_PRESSURE if closed or axis == 'y' else 0.0
    checks.add_error(f'{name}: stress_yy', abs(stress - expected) / _PRESSURE, _TOLERANCE)
    table = results.result(_PHYSICS, 'gas')
    checks.add_relative(f'{name}: force', table[f'F_{axis}'], -_PRESSURE * area * lateral ** n_lateral, _TOLERANCE)
    volume = area * _SIDE
    # closed: the block's lost volume; open: the top sweeps while its area grows by (1 + s (l_t - 1))^k
    shares = {1: 0.5 * (1.0 + lateral), 2: (1.0 + lateral + lateral ** 2) / 3.0}
    swept = volume * (1.0 - axial * lateral ** n_lateral if closed else (1.0 - axial) * shares[n_lateral])
    checks.add_relative(f'{name}: swept volume', table['volume_change'], swept, _TOLERANCE)
    counters = _counters(results)
    checks.add_bound(f'{name}: Newton iterations', counters['newton_iterations'], _NEWTON_PER_INCREMENT * _LOAD_STEPS)
    checks.add(f'{name}: unsymmetric part', (counters.get('load_stiffness_solves', 0) > 0) != closed)


def _specs_2d():
    return {'closed': _block_spec(solid_2d, 'gas on every free side, axisymmetric P1', 'linear', ['x_hi', 'y_hi'],
                                  {'geometry': 'axisymmetric'}),
            'open': _block_spec(solid_2d, 'gas on the top, plane strain P2', 'quadratic', ['y_hi'])}


def _check_2d(results_by_name):
    checks = SubChecks()
    _check_block(checks, 'axisymmetric, closed', solid_2d, results_by_name['closed'], 3, True, math.pi * _SIDE ** 2,
                 'y')
    _check_block(checks, 'plane strain, open', solid_2d, results_by_name['open'], 2, False, _SIDE, 'y')
    return checks.result()


def _specs_3d():
    free = ['x_hi', 'y_hi', 'z_hi']
    return {'closed': _block_spec(solid_3d, '3D gas on every free side, P1', 'linear', free),
            'open': _block_spec(solid_3d, '3D gas on the top, P2', 'quadratic', ['z_hi']),
            'undeformed': _block_spec(solid_3d, '3D dead pressure on every free side, linear elastic', 'linear', free,
                                      {'material_model': 'linear_elastic'}, 'undeformed')}


def _check_3d(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()
    area = _SIDE ** 2
    _check_block(checks, '3D, closed', solid_3d, results_by_name['closed'], 3, True, area, 'z')
    _check_block(checks, '3D, open', solid_3d, results_by_name['open'], 3, False, area, 'z')
    youngs, poisson = (float32_value(value) for value in _RUBBER)
    strain = -_PRESSURE * (1.0 - 2.0 * poisson) / youngs
    results = results_by_name['undeformed']
    checks.add_relative('undeformed: u_x', solid_3d._series(results, 'u_x')[1][-1], strain * _INNER, _TOLERANCE)
    table = results.result(_PHYSICS, 'gas')
    checks.add_relative('undeformed: force', table['F_z'], -_PRESSURE * area, _TOLERANCE)
    checks.add_relative('undeformed: swept volume', table['volume_change'], -3.0 * strain * area * _SIDE, _TOLERANCE)
    refused = _block_spec(solid_3d, 'refused', 'linear', ['z_hi'], {'material_model': 'linear_elastic'})
    messages = [issue.message for issue in validate(refused) if issue.level == 'error']
    checks.add('deformed surface refused with a small-strain law', any('hyperelastic' in text for text in messages),
               messages)
    return checks.result()


_BLOCK_TEXT = ('A 1 mm neo-Hookean block (E 10 MPa, nu 0.3) under a true pressure of 3 MPa, rollers on the low '
               'sides: displacements, Cauchy stress, resultant force and swept volume against the homogeneous solution '
               f'(scalar equations), within {_TOLERANCE:g}; at most {_NEWTON_PER_INCREMENT} Newton iterations per '
               'increment. Pressure on every free side: a symmetric tangent; on the top alone: a free rim, the '
               'unsymmetric part of the load stiffness acts. ')

PRESSURE_LOAD_CASES = (
    SelfTestCase(
        name='pressure_load_kernels',
        label='Pressure on a deformed surface: load stiffness, balance on a closed surface',
        description='P1 / P2 edges (planar, axisymmetric) and faces at random displacements: load stiffness against '
                    f'central differences ({_FD_TOLERANCE:g}); a closed surface has no resultant force and moment '
                    f'({_BALANCE_TOLERANCE:g}) and a symmetric stiffness, and its swept volume is the change of the '
                    'enclosed one; the dead load is constant; facets inside the solid are refused.',
        specs=no_runs, check=_check_kernels),
    SelfTestCase(
        name='nonlinear_solid_pressure_block',
        label='Nonlinear solid: rubber block under gas pressure (axisymmetric, plane strain)',
        description=_BLOCK_TEXT + 'Axisymmetric P1 closed, plane strain P2 open.',
        specs=_specs_2d, check=_check_2d),
)

PRESSURE_LOAD_CASES_3D = (
    SelfTestCase(
        name='nonlinear_solid_3d_pressure_block',
        label='3D nonlinear solid: rubber block under gas pressure',
        description=_BLOCK_TEXT + 'P1 closed, P2 open; a linear elastic block under the same pressure on its '
                                  'undeformed surface: strain -p (1 - 2 nu) / E; the deformed surface refused for '
                                  'that law.',
        specs=_specs_3d, check=_check_3d),
)
