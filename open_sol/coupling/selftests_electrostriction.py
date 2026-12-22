"""Self-tests of electrostatics_solid_electrostriction (physics/potential/electrostriction.py): a plate between
electrodes in a uniform field, free (strain M E^2 along and across the field), clamped (its stress) and as a dielectric
elastomer (coefficients 0, the Maxwell stress alone) on tetrahedra, plane stress, plane strain and axisymmetric on
triangles, and the invariance of the isotropic law under a rotation of the field (its shear part). The fields are
uniform, so linear elements are exact. Specs built fresh; registered by definitions_electrostriction."""
import numpy as np

from ..core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, float32_value, last_value
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, SolverDefaultsSpec, StudySpec)

ELECTROSTRICTION = 'electrostatics_solid_electrostriction'   # = ELECTROSTRICTION_TYPE.name (not imported)
_ELECTRIC, _SOLID = 'electric', 'solid'
_SIZE, _CELL = 1e-4, 5e-5                        # m: a square / cube (axisymmetric: radius and height)
_VOLTAGE = 200.0                                 # V: 2e6 V/m
_YOUNG, _POISSON, _EPS = 1e8, 0.25, 8.0          # Pa, 1, 1
_M11, _M12 = 5e-16, -2e-16                       # m^2/V^2: strains 2e-3 and -8e-4
_TOLERANCE = 1e-6                                # float32 E (6e-8 each, squared), initial stress and probes
_ROTATION_TOLERANCE = 1e-12                      # float64 products
_RUNS = {   # run -> (field axis, geometry, clamped, coefficient)
    'tetrahedra_free': ('z', '3d', False, 'free_sample'), 'tetrahedra_clamped': ('z', '3d', True, 'free_sample'),
    'tetrahedra_elastomer': ('z', '3d', False, 'without_maxwell_stress'),
    'plane_stress_free': ('x', 'plane_stress', False, 'free_sample'),
    'plane_strain_free': ('x', 'plane_strain', False, 'free_sample'),
    'axisymmetric_free': ('y', 'axisymmetric', False, 'free_sample')}


def _axes(geometry):
    return 'xyz' if geometry == '3d' else 'xy'


def _spec(run):
    """The block with 0 V on the lower and _VOLTAGE on the upper face along the field; rollers on every face (clamped)
    or on the lower ones (free); probes of the displacement and, clamped, of the stress in the middle."""
    axis, geometry, clamped, coefficient = _RUNS[run]
    axes = _axes(geometry)
    three_d = geometry == '3d'
    held = 'y' if geometry == 'axisymmetric' else axes   # the axis r = 0 holds itself
    faces = [f'{name}_{side}' for name in held for side in (('lo', 'hi') if clamped else ('lo',))]
    electric = {'discretization': 'linear'}
    solid = dict(electric)
    if geometry == 'axisymmetric':
        electric['geometry'] = solid['geometry'] = geometry
    elif not three_d:
        solid['out_of_plane'] = geometry
    components = [f'stress_{name}{name}' for name in axes] if clamped else [f'u_{name}' for name in axes]
    elastomer = coefficient != 'free_sample'
    return ModelSpec(
        title=f'Self-test: electrostrictive block ({run})',
        domain=DomainSpec(**{f'size_{name}': _SIZE for name in axes}),
        geometry=[GeometrySpec('middle', 'point', {name: 0.5 * _SIZE for name in axes})],
        materials=[MaterialSpec('dielectric', properties={'youngs_modulus': _YOUNG, 'poisson_ratio': _POISSON,
                                                          'eps_dc': _EPS}, selection=['all'])],
        physics=[PhysicsSpec(_ELECTRIC, 'electrostatics', settings=electric, features=[
                     FeatureSpec('lower', 'voltage', [f'{axis}_lo'], {'voltage': 0.0}),
                     FeatureSpec('upper', 'voltage', [f'{axis}_hi'], {'voltage': _VOLTAGE})]),
                 PhysicsSpec(_SOLID, 'solid_mechanics_3d' if three_d else 'solid_mechanics', settings=solid, features=[
                     FeatureSpec('supports', 'roller', faces),
                     *(FeatureSpec(f'middle_{name}', 'solid_probe', ['middle'], {'component': name})
                       for name in components)])],
        couplings=[CouplingSpec('electrostriction', ELECTROSTRICTION, _ELECTRIC, _SOLID, params={
            'm11': 0.0 if elastomer else _M11, 'm12': 0.0 if elastomer else _M12, 'coefficient': coefficient})],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL, mesher='builtin')
                if three_d else MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _check(results_by_name):
    """Free: strain M11 E^2 along and M12 E^2 across the field; plane strain adds nu M12 E^2 to both (the held
    out-of-plane strain); elastomer: -eps E^2 (1 + 2 nu) / (2 Y) and eps E^2 / (2 Y). Clamped: sigma = -C : S, i.e.
    -(lambda tr S + 2 G S_ii). Rotation: S(R E) = R S(E) R^T with M44 = M11 - M12."""
    checks = SubChecks()
    square = (_VOLTAGE / _SIZE) ** 2
    along, across = _M11 * square, _M12 * square
    pull = EPS0 * float32_value(_EPS) * square / (2.0 * float32_value(_YOUNG))
    lame = _YOUNG * _POISSON / ((1.0 + _POISSON) * (1.0 - 2.0 * _POISSON))
    shear = _YOUNG / (2.0 * (1.0 + _POISSON))
    for run, (axis, geometry, clamped, coefficient) in _RUNS.items():
        strain, transverse = along, across
        if coefficient != 'free_sample':
            strain, transverse = -pull * (1.0 + 2.0 * _POISSON), pull
        elif geometry == 'plane_strain':
            strain, transverse = along + _POISSON * across, across * (1.0 + _POISSON)
        for name in _axes(geometry):
            value = strain if name == axis else transverse
            if clamped:
                expected = -(lame * (along + 2.0 * across) + 2.0 * shear * value)
                component = f'stress_{name}{name}'
            else:
                expected, component = 0.5 * _SIZE * value, f'u_{name}'
            checks.add_relative(f'{run}_{component}', last_value(results_by_name[run], _SOLID, f'middle_{component}'),
                                expected, _TOLERANCE)
    checks.add_error('rotated_field', _rotation_error(), _ROTATION_TOLERANCE)
    return checks.result(electric_field=_VOLTAGE / _SIZE)


def _rotation_error():
    """Relative error of S(R E) against R S(E) R^T of the isotropic law, R a rotation about (1, 2, 3)."""
    from ..physics.potential.electrostriction import electrostrictive_strain

    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    rotation = np.eye(3) + np.sin(0.7) * cross + (1.0 - np.cos(0.7)) * cross @ cross

    def tensor(field):
        xx, yy, zz, yz, xz, xy = electrostrictive_strain(field[None, :], _M11, _M12, _M11 - _M12)[0]
        return np.array([[xx, 0.5 * xy, 0.5 * xz], [0.5 * xy, yy, 0.5 * yz], [0.5 * xz, 0.5 * yz, zz]])

    field = np.array([2.0e6, -1.0e6, 5.0e5])
    turned = rotation @ tensor(field) @ rotation.T
    return float(np.abs(tensor(rotation @ field) - turned).max() / np.abs(turned).max())


ELECTROSTRICTION_CASES = (
    SelfTestCase(
        name='electrostriction_uniform_field',
        label='Electrostriction: free, clamped and elastomer block in a uniform field',
        description=(f'electrostatics and solid mechanics of a {_SIZE * 1e6:g} um block at {_VOLTAGE / _SIZE:g} V/m '
                     'coupled by electrostatics_solid_electrostriction. Free: M11 E^2 along and M12 E^2 across the '
                     'field on tetrahedra, plane stress and axisymmetric, + nu M12 E^2 in plane strain; clamped: the '
                     'stress -C : S; coefficients 0 with the Maxwell stress: the dielectric elastomer strains -eps E^2 '
                     '(1 + 2 nu) / (2 Y) and eps E^2 / (2 Y). Uniform fields, exact on linear elements; tolerance '
                     f'{_TOLERANCE:g} (float32 storage, not calibrated). The isotropic law also turns with the field '
                     f'({_ROTATION_TOLERANCE:g}).'),
        specs=lambda: {run: _spec(run) for run in _RUNS}, check=_check),
)
