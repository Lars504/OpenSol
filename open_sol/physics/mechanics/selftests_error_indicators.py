"""Self-tests of the structural error indicators (traction_jumps.py, solid_indicators.py, section_jumps.py;
definition.py registers them): zero for fields the elements represent exactly under every kind of known traction, the
rate of the sum under uniform refinement, the largest value at a stress concentration, and a refinement run on
tetrahedra."""
import math

import numpy as np

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_interface_layers import _STACK_TYPES, _stack_spec

_PHYSICS = 'structure'
_SIDE = 1e-3
_YOUNGS, _POISSON = 10e6, 0.3
_LOAD = 1e6                 # Pa
_EXACT = 1e-12              # indicator / its scale of an exactly represented field (float32 materials cancel out)


def _solved(spec):
    """(eta^2 values, solver, session closed) of a static solve on the cpu."""
    from ...model.builder import build
    session = build(spec, log=lambda level, message: None)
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


def _rubber_spec(type_name, discretization):
    axes = 'xyz' if type_name.endswith('_3d') else 'xy'
    top = f'{axes[-1]}_hi'
    settings = {'material_model': 'neo_hookean', 'discretization': discretization, 'load_steps': 2, 'tolerance': 1e-11,
                'contact_tolerance': 1e-9, 'max_iterations': 30, 'contact_iterations': 60}
    return _block('rubber block squeezed by gas and a rigid plane', type_name, (_SIDE,) * len(axes), 0.5 * _SIDE,
                  settings, [
                      FeatureSpec('symmetry', 'roller', [f'{axis}_lo' for axis in axes]),
                      FeatureSpec('gas', 'pressure_load', ['x_hi'], {'pressure': _LOAD, 'surface': 'deformed'}),
                      FeatureSpec('press', 'rigid_contact', [top], _plane_contact(axes))])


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


ERROR_INDICATOR_CASES = (
    SelfTestCase(
        name='solid_indicator_patch',
        label='Error indicators of the solids: zero for uniform stress under every known traction',
        description='Uniform stress states the elements hold exactly, so the traction-jump indicator must vanish '
                    'relative to h / E x traction^2 x surface: blocks on springs across a heated elastic layer under '
                    'tension and shear (the four element-mesh solids), a neo-Hookean block between mirror planes '
                    'squeezed by a following pressure and a rigid plane (2D P2, 3D P1 and P2), a heated strip with '
                    'periodic sides, a crack whose faces carry the pressure of the uniform state.',
        specs=lambda: {}, check=_check_patch),
)
