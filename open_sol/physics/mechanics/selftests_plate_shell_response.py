"""Self-tests of the plate and shell modes at a target and of their frequency response (definition_plate registers
them): modes with the target exactly on an eigenfrequency against a dense eigen solve."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

_PHYSICS = 'structure'
_PLATE = 'plate'   # = definition_plate.PLATE_TYPE_NAME (selftests import no definition)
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
)
