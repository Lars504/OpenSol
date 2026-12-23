"""Self-test of the Hall effect in electric_currents (hall.py) on the paths its examples (examples/potential:
analytic_hall_plate_geometry_factor, analytic_magnetoresistor_square_plate, analytic_corbino_disc_magnetoresistance,
analytic_hall_amr_tensor_3d) leave out: the unsymmetric conductance matrix, a tied (floating) electrode and the power
balance of three unequal contacts, plus the refusals of the validation. Registered by definition.register."""
import numpy as np

from ...core.constants import FACES, TENSOR_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, SolverSpec, StudySpec)
from .selftests_terminals import CURRENTS_TYPE_NAME

_SIDE = 1e-4                                   # m, square plate
_CONTACTS = {'a': (0.0, 0.0, 2e-5, 5e-5),      # m, (x0, y0, x1, y1): unequal, on the grid of _ELEMENT
             'b': (6e-5, 0.0, 1e-4, 1e-5),
             'c': (3e-5, 8e-5, 7e-5, 1e-4)}
_ELEMENT = 1e-5                                # m
_SIGMA, _MOBILITY, _FLUX_DENSITY = 100.0, 0.5, 1.6   # S/m, m^2/(V s), T: mu B = 0.8
_ROUND_OFF = 1e-9                              # discrete identities of float64 direct solves
_FLOAT32 = 1e-6                                # q_joule is stored in single precision


def _currents(name, flux_density, solver=None, extra=(), **hall):
    params = {'law': 'mobility', 'carriers': 'holes', 'hall_mobility': _MOBILITY, 'B_z': flux_density, **hall}
    return PhysicsSpec(name, CURRENTS_TYPE_NAME, settings={'discretization': 'quadratic'}, features=[
        FeatureSpec('a', 'terminal', ['a'], {'voltage': 1.0}),
        FeatureSpec('b', 'terminal', ['b'], {'voltage': 0.0}),
        FeatureSpec('c', 'terminal', ['c'], {'drive': 'floating'}),
        FeatureSpec('hall', 'hall_effect', ['all'], params),
        FeatureSpec('G', 'conductance_matrix', [], {'convention': 'maxwell'}), *extra],
        **({'solvers': {'linear': solver}} if solver else {}))


def _plate_spec(physics=None, mesh_kind=TRIANGLE_MESH):
    physics = physics or [_currents('up', _FLUX_DENSITY), _currents('down', -_FLUX_DENSITY)]
    return ModelSpec(
        title='Self-test: Hall plate with three unequal contacts in a field and in the opposite field',
        domain=DomainSpec(size_x=_SIDE, size_y=_SIDE),
        geometry=[GeometrySpec(name, 'rectangle', dict(zip(('x0', 'y0', 'x1', 'y1'), box)))
                  for name, box in _CONTACTS.items()],
        materials=[MaterialSpec('semiconductor', properties={'sigma_dc': _SIGMA}, selection=['all'])],
        physics=physics,
        meshes=[MeshSpec(name=mesh_kind, kind=mesh_kind, mode='uniform', dx=_ELEMENT)],
        solvers=[SolverSpec('cg', 'pcg')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec(f'heat_{entry.name}', f'{entry.name}_q_joule', [], 'integral')
                        for entry in physics])


def _refused(checks, name, text, spec):
    """A validation error containing `text`."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    messages = [issue.message for issue in validate(spec, get_registry()) if issue.level == 'error']
    checks.add(name, any(text in message for message in messages), value=messages)


def _check(results_by_name):
    checks = SubChecks()
    results = results_by_name['plate']
    matrices = {}
    for name in ('up', 'down'):
        table = results.result(name, 'G')
        matrix = matrices[name] = np.asarray(table['conductance'], dtype=np.float64)
        scale = float(np.max(np.diag(matrix)))
        checks.add_error(f'{name}_kirchhoff', float(np.max(np.abs(matrix.sum(axis=0)))) / scale, _ROUND_OFF)
        checks.add_error(f'{name}_level', float(np.max(np.abs(matrix.sum(axis=1)))) / scale, _ROUND_OFF)
        checks.add(f'{name}_no_spice', 'not symmetric' in str(table.get('export_note', '')),
                   value=table.get('export_note'))
        held = {contact: results.result(name, contact) for contact in _CONTACTS}
        voltages = np.array([float(held[contact]['voltage']) for contact in _CONTACTS])
        currents = np.array([float(held[contact]['current']) for contact in _CONTACTS])
        checks.add_error(f'{name}_currents', max_relative_error(currents, matrix @ voltages, scale), _ROUND_OFF)
        checks.add_relative(f'{name}_floating_voltage', voltages[2], -matrix[2, 0] / matrix[2, 2], _ROUND_OFF)
        checks.add_relative(f'{name}_power', float(results.summary()['derived'][f'heat_{name}']),
                            float(voltages @ currents), _FLOAT32)
    scale = float(np.max(np.diag(matrices['up'])))
    checks.add_error('onsager', max_relative_error(matrices['up'], matrices['down'].T, scale), _ROUND_OFF)
    asymmetry = max_relative_error(matrices['up'], matrices['up'].T, scale)
    checks.add_bound('not_reciprocal', asymmetry, 1e-2, at_least=True)
    _refused(checks, 'refuses_pcg', 'unsymmetric', _plate_spec([_currents('up', 1.0, solver='cg')]))
    _refused(checks, 'refuses_in_plane_field', 'planar 2D', _plate_spec([_currents('up', 0.0, B_x=1.0)]))
    _refused(checks, 'refuses_no_mobility', 'hall_mobility',
             _plate_spec([_currents('up', 1.0, hall_mobility=None)]))
    _refused(checks, 'refuses_mirror', 'mirror plane', _plate_spec([_currents(
        'up', 1.0, extra=[FeatureSpec('half', 'symmetry', [FACES[1]])])]))
    _refused(checks, 'refuses_rectangular_cells', 'tensor mesh', _plate_spec(mesh_kind=TENSOR_MESH))
    return checks.result(asymmetry=asymmetry, conductance_up=matrices['up'].tolist())


HALL_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_hall_conductance_matrix', label='Electric currents: Hall plate with three contacts',
        description=(f'Square plate {_SIDE * 1e6:g} um, sigma_dc {_SIGMA:g} S/m, holes of mobility {_MOBILITY:g} '
                     f'm^2/(V s) in B_z = +-{_FLUX_DENSITY:g} T (mu B = {_MOBILITY * _FLUX_DENSITY:g}), quadratic '
                     f'triangles of {_ELEMENT * 1e6:g} um, three unequal terminals (1 V, 0 V, floating). Identities of '
                     'the Galerkin operator, independent of the mesh: G(B) = G(-B)^T (Onsager), columns and rows of G '
                     'sum to 0, currents = G V with the solved floating voltage -G_ca / G_cc, heat = sum V I '
                     f'(tolerance {_ROUND_OFF:g}, heat {_FLOAT32:g}: single-precision field); G differs from its transpose by '
                     'more than 1 % and has no SPICE network. Validation refuses pcg, B in the plane, a missing '
                     'mobility, a mirror plane and rectangular cells. error = number of failed sub-checks, tolerance '
                     '0.'),
        specs=lambda: {'plate': _plate_spec()}, check=_check),
)
