"""Self-test of the magnetic force_calculation (model.definition_force over body_force.py): the pull of an iron plate
across a uniform air gap, F = B^2 A / (2 mu0), on triangles (magnetostatics). magnetic_fields_transient /
magnetic_fields_transient_3d take the same reader and surface totals per step (ForceSeries), so this static case
covers their stress path. Specs built fresh; registered by definition_magnetostatics."""
from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests import _MAGNETIC, _RUN, MAGNETOSTATICS_TYPE_NAME

# magnet_force_gap: iron plates (mu_dc _PERMEABILITY) spanning the window width W at the bottom (y 0..a) and top (y
# H - a..H), an air gap d between; external_field B_y = B holds A = -B x on the window edges, so B = B_y uniform
# everywhere (normal B continuous, H_x = 0): exact on P2 triangles. The top plate's stress: the gap elements beside its
# lower face (T_yy = B^2 / (2 mu0), S = -W) and its own on the window faces (y_hi: B^2 / (2 mu0 mu_r), S = +W; the
# x faces cancel), so F_y = -(B^2 W / (2 mu0)) (1 - 1 / mu_r) per unit depth, F_x = 0, torque_z 0 about (W / 2, 0).
_WIDTH = 1e-3                      # m, W
_PLATE = 0.2e-3                    # m, a
_GAP = 0.6e-3                      # m, d
_ELEMENT = 1e-4                    # m, uniform triangle size (every edge on a mesh line)
_FIELD = 0.5                       # T, B
_PERMEABILITY = 1000.0             # mu_dc of the plates
_TOLERANCE = 1e-5                  # relative; float32 field storage, host SuperLU
_FORCE = -_FIELD ** 2 * _WIDTH / (2.0 * MU0) * (1.0 - 1.0 / _PERMEABILITY)   # N/m along y (toward the bottom plate)


def _gap_spec():
    height = 2.0 * _PLATE + _GAP
    return ModelSpec(
        title='Self-test: magnetic pull across an air gap (magnetostatics, triangles)',
        domain=DomainSpec(size_x=_WIDTH, size_y=height),
        geometry=[GeometrySpec('bottom', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _WIDTH, 'y1': _PLATE}),
                  GeometrySpec('top', 'rectangle', {'x0': 0.0, 'y0': height - _PLATE, 'x1': _WIDTH, 'y1': height})],
        materials=[MaterialSpec('iron', properties={'mu_dc': _PERMEABILITY}, selection=['bottom', 'top'])],
        physics=[PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_TYPE_NAME, settings={'discretization': 'quadratic'},
                             features=[FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _FIELD}),
                                       FeatureSpec('pull', 'force_calculation', ['top'],
                                                   {'reference_x': 0.5 * _WIDTH, 'reference_y': 0.0})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec(name, f'{_MAGNETIC}_pull_{name}', [], 'expression')
                        for name in ('force_x', 'force_y', 'torque_z')])


def _check_gap(results_by_name):
    """force_y against the closed form, force_x and torque_z (about the plate centre line) against 0; error = the
    largest relative deviation."""
    derived = results_by_name[_RUN].summary()['derived']
    force_x, force_y, torque = (float(derived[name]) for name in ('force_x', 'force_y', 'torque_z'))
    errors = {'force_y': abs(force_y / _FORCE - 1.0), 'force_x': abs(force_x / _FORCE),
              'torque_z': abs(torque / (_FORCE * _WIDTH))}
    return worst_result(errors, _TOLERANCE, force_x=force_x, force_y=force_y, torque_z=torque,
                        expected_force_y=_FORCE)


BODY_FORCE_SELFTEST_CASES = (
    SelfTestCase(
        name='magnet_force_gap', label='Magnetostatics: pull of an iron plate across an air gap',
        description=('force_calculation on the top of two iron plates (mu_dc '
                     f'{_PERMEABILITY:g}, {_PLATE * 1e3:g} mm thick) spanning the {_WIDTH * 1e3:g} mm window width '
                     f'across a {_GAP * 1e3:g} mm air gap, external_field B_y = {_FIELD:g} T (A held on the window '
                     f'edges: B uniform everywhere, exact on P2), {_ELEMENT * 1e3:g} mm triangles, host SuperLU. '
                     'Reference F_y = -(B^2 W / (2 mu0)) (1 - 1 / mu_r) per unit depth: the gap stress B^2 / (2 '
                     "mu0) on the plate's lower face less its own stress on the window face y_hi (a face on the "
                     "window edge takes the body's stress), force_x 0, torque_z 0 about the plate centre line. "
                     'magnetic_fields_transient (2D / 3D) report per step through the same reader and surface totals. '
                     f'error = the largest relative deviation (force_x / F_y, torque_z / (F_y W)), tolerance '
                     f'{_TOLERANCE:g}.'),
        specs=lambda: {_RUN: _gap_spec()},
        check=_check_gap),
)
