"""Self-tests of the iterative static solve of tetrahedra solids (solvers.elastic_multigrid through
iterative_solid3d.py): against the direct factor on P1 and P2 blocks with a stiffness contrast, the iterations over
two mesh sizes, refusals, and the uniaxial block of selftests_fem3d run as a model. CPU, small meshes: nothing here
says how a large model behaves. definition3d registers them."""
# Tolerances and iteration bounds: reasoned beside them, uncalibrated.
import numpy as np

from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import SolverSpec
from . import selftests_fem3d as block
from .selftests import _lame

UM = 1e-6
_NODE = 'iterative'
_SOFT, _STIFF = (2e9, 0.4), (200e9, 0.25)   # Pa, 1: a contrast of 100 across x = half the length
_TOLERANCE = 1e-9            # of the CG residual
# the solve accepts an estimated energy-norm error of 100 x _TOLERANCE; two decades more for the largest nodal error
_SOLUTION_TOLERANCE = 1e-5
_RESIDUAL_TOLERANCE = 1e-8   # ten times the CG tolerance: recomputed with the assembled matrix


def _system(cells, order, iterative, void=False, free_body=False, preconditioner='multigrid'):
    """An assembled ElasticFEMSystem3D of a 1 um long block of cells (nx, ny, nz) of equal cubes: x_lo clamped, u_x
    prescribed on x_hi (nodes with one held component), soft / stiff halves; void: one corner column empty."""
    from ...fem.elasticity3d import isotropic_matrix_3d
    from ...fem.mesh3d import structured_box_mesh
    from ...solvers.pcg import PCGSolver
    from .system_fem3d import ElasticFEMSystem3D
    step = UM / cells[0]
    mesh = structured_box_mesh(*(step * np.arange(count + 1) for count in cells))
    centres = mesh.centroids()
    stiff = centres[:, 0] > 0.5 * UM
    soft_moduli, stiff_moduli = _lame(*_SOFT), _lame(*_STIFF)
    material = isotropic_matrix_3d(*(np.where(stiff, high, low) for low, high in zip(soft_moduli, stiff_moduli)))
    solver = PCGSolver('double', _TOLERANCE, 400, backend='cpu', preconditioner=preconditioner) if iterative else None
    system = ElasticFEMSystem3D(mesh, order, lambda: 'large solid test', solver)
    if free_body:
        system.rigid_motions_allowed = True
    else:
        system.hold(system.dofs_of_faces(system.face_faces('x_lo')), 0.0, 0.0, 0.0)
        system.hold(system.dofs_of_faces(system.face_faces('x_hi')), u_x=1e-3 * UM)
    solid = ~((centres[:, 1] < step) & (centres[:, 2] < step)) if void else np.ones(mesh.n_elements, dtype=bool)
    system.assemble(material, solid)
    return system


def _solve(system):
    """Displacement (n, 3) under a transverse force on every node; the relative residual of the free rows."""
    load = np.zeros((system.n_dofs, 3))
    load[system.active, 1] = 1e-3 * UM * _SOFT[0] * UM / system.n_dofs   # deflection of the order of the pull
    system.solve(load.reshape(-1))
    fixed = system.fixed_values()
    rows = system.free
    reference = np.linalg.norm((load.reshape(-1) - system.operator @ fixed)[rows])
    defect = np.linalg.norm((load.reshape(-1) - system.operator @ system.unknown.reshape(-1))[rows])
    return system.unknown, float(defect / reference)


# ---- 1. solid_iterative_multigrid (no model run) ----
_BLOCKS = (('linear', 1, (12, 6, 6)), ('quadratic', 2, (8, 4, 4)))
_GROWTH_CELLS = (7, 14)
_MAX_ITERATIONS, _MAX_GROWTH = 80, 1.8   # a fixed-rate method: the count must not double when the cells halve


def _check_multigrid(_):
    from ...solvers.elastic_multigrid import ElasticMultigrid, node_block_operator
    checks = SubChecks()
    for name, order, cells in _BLOCKS:
        reference, _ = _solve(_system(cells, order, False, void=True))
        system = _system(cells, order, True, void=True)
        found, defect = _solve(system)
        solver = system.linear_solver
        checks.add_error(f'{name}_displacement', np.max(np.abs(found - reference)) / np.max(np.abs(reference)),
                         _SOLUTION_TOLERANCE, iterations=solver.last_iters, levels=list(solver.hierarchy.level_dofs))
        checks.add_error(f'{name}_true_residual', defect, _RESIDUAL_TOLERANCE)
        checks.add(f'{name}_coarsens', len(solver.hierarchy.level_dofs) > 1)
        _solve(system)
        checks.add(f'{name}_hierarchy_kept', solver.n_setups == 1 and solver.last_iters <= 2, value=solver.last_iters)

    counts = []
    for cells in _GROWTH_CELLS:   # the finer one runs the compiled loops (KERNEL_MIN_BLOCKS)
        system = _system((cells,) * 3, 1, True)
        _, defect = _solve(system)
        counts.append(system.linear_solver.last_iters)
        checks.add_error(f'cube_{cells}_true_residual', defect, _RESIDUAL_TOLERANCE)
    checks.add_bound('iterations', max(counts), _MAX_ITERATIONS)
    checks.add_bound('iteration_growth', counts[1] / counts[0], _MAX_GROWTH, counts=counts)

    for name, cells in (('dense', 3), ('coarsened', 7)):   # 192 dofs: only the dense level; 1536: with an aggregation
        system = _system((cells,) * 3, 1, False, free_body=True)
        free = np.ones((system.n_dofs, 3), dtype=bool)
        operator = node_block_operator(system.operator, np.arange(system.n_dofs), free)
        checks.add_raises(f'free_body_{name}', lambda: ElasticMultigrid('cpu').setup(
            operator, system.full.dof_points(), free))
    checks.add_raises('jacobi_refused', lambda: _system((2, 2, 2), 1, True, preconditioner='jacobi'))
    held = _system((4, 2, 2), 1, True)
    checks.add_raises('factorisation_refused', lambda: held.linear_solver.factorize_host(None))

    from ...model.validate import validate
    for name, preconditioner, settings in (('accepted', 'multigrid', {}), ('jacobi', 'jacobi', {}),
                                           ('stress_stiffening', 'multigrid', {'stress_stiffening': True})):
        spec = _iterative_block('linear', preconditioner)
        spec.physics[0].settings.update(settings)
        errors = [issue.message for issue in validate(spec) if issue.level == 'error']
        refused = any('pcg' in message for message in errors)
        checks.add(f'validation_{name}', refused if name != 'accepted' else not errors, value=errors)
    return checks.result()


# ---- 2. solid_iterative_uniaxial_block: selftests_fem3d's exact block with the pcg node ----
def _iterative_block(discretization, preconditioner='multigrid'):
    spec = block._block_spec(discretization)
    spec.title += ', iterative solver'
    spec.solvers = [SolverSpec(_NODE, 'pcg', {'preconditioner': preconditioner, 'precision': 'double',
                                              'tolerance': _TOLERANCE})]
    spec.physics[0].solvers = {'linear': _NODE}
    return spec


def _block_runs():
    return {name: _iterative_block(name) for name in ('linear', 'quadratic')}


LARGE_SOLID_CASES = (
    SelfTestCase(
        'solid_iterative_multigrid', 'Iterative solver of a 3D solid on tetrahedra',
        'Assembled blocks of linear and quadratic tetrahedra, soft and stiff halves (E 2 and 200 GPa), an empty '
        'corner, one clamped end and a prescribed u_x at the other: conjugate gradients with the elastic multigrid '
        f'(tolerance {_TOLERANCE:g}) give the displacement of the direct factor within {_SOLUTION_TOLERANCE:g} and a '
        f'residual, recomputed with the assembled matrix, below {_RESIDUAL_TOLERANCE:g}; a second solve keeps the '
        f'hierarchy. A cube of {_GROWTH_CELLS[0]} and {_GROWTH_CELLS[1]} cells per side: the iterations grow by less '
        f'than {_MAX_GROWTH:g} x (uncalibrated bound). A free body, the Jacobi preconditioner, a factorisation and '
        'stress_stiffening are refused. No model run.', no_runs, _check_multigrid),
    SelfTestCase(
        'solid_iterative_uniaxial_block', '3D solid block with the iterative solver',
        'The block of solid_fem3d_uniaxial_block (rollers, prescribed end displacement: a linear field, exact on '
        'linear and quadratic tetrahedra) with a pcg node of preconditioner multigrid as linear solver: displacement, '
        f'stress and reactions within {block._EXACT_TOLERANCE:g} ({STATIONARY_STUDY} study).',
        _block_runs, block._check_block),
)
