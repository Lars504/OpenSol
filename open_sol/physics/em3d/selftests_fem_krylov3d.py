"""Self-tests of the iterative driven solve (solvers.nedelec_krylov in FEMPhysics3D.solve_driven; CPU, specs() empty,
check({})): the wave-port waveguide S and a PML-box dipole field against the direct solve, the degree-1 embedding
(a constant field) and the GMRES iteration count on refinement."""
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error

_A, _B, _LENGTH = 0.02, 0.01, 0.03     # waveguide (as selftests_fem_ports3d) [m]
_K0 = 1.5 * math.pi / _A
_TOLERANCE = 1e-10                     # GMRES relative residual of these checks
_AGREEMENT = 1e-7                      # iterative vs direct S / field (relative)
_ITERATION_GROWTH = 2.0                # iterations on the refined guide / the coarse one (bound; estimate)
_ITERATION_SLACK = 10
_BOX_SIDE = 0.8e-6                     # dipole box [m] (vacuum, PML shell on every face): 6 window cells (~lambda / 7.5
_BOX_CELLS = 6                         # at degree 2) in a 2-cell shell (78 % of the cells; the earlier 3-cell window
_SHELL_CELLS = 2                       # was 89 % shell, mostly a PML test)
_WAVELENGTH = 1e-6


def _krylov():
    from ...solvers.nedelec_krylov import NedelecKrylovSolver
    return NedelecKrylovSolver(tolerance=_TOLERANCE, max_iterations=500, restart=60, backend='cpu')


def _guide(cells, linear_solver):
    """Two-port PEC guide (x_lo / x_hi wave ports) on a Kuhn mesh of cells (x, y, z) -> (FEMPhysics3D, S)."""
    from ...fem.mesh3d import structured_box_mesh
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    from .fem_ports3d import WavePort3D
    mesh = structured_box_mesh(np.linspace(0.0, _LENGTH, cells[0] + 1), np.linspace(0.0, _A, cells[1] + 1),
                               np.linspace(0.0, _B, cells[2] + 1))
    count = mesh.n_elements

    def materials(omega):
        return np.ones((count, 3), dtype=np.complex128), np.ones(count, dtype=np.complex128), np.zeros(count, bool)

    faces = {'x_lo': 'pmc', 'x_hi': 'pmc', 'y_lo': 'pec', 'y_hi': 'pec', 'z_lo': 'pec', 'z_hi': 'pec'}
    fem = FEMPhysics3D(mesh, BoundaryConfig3D(faces), materials=materials, element_order=2,
                       linear_solver=linear_solver)
    fem.add_boundary_term(WavePort3D('port1', 'x_lo'))
    fem.add_boundary_term(WavePort3D('port2', 'x_hi'))
    return fem, np.asarray(fem.solve_driven(_K0 * C0).scattering.s)


def _dipole(linear_solver):
    """Vacuum box with a PML shell on every face and a z point dipole -> the full-numbering driven solution."""
    from ...fem.mesh3d import structured_box_mesh
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    from .fem_driven3d import PointDipole3D
    step = _BOX_SIDE / _BOX_CELLS
    edges = np.linspace(-_SHELL_CELLS * step, _BOX_SIDE + _SHELL_CELLS * step, _BOX_CELLS + 2 * _SHELL_CELLS + 1)
    mesh = structured_box_mesh(edges, edges, edges, window=(0.0, 0.0, 0.0, _BOX_SIDE, _BOX_SIDE, _BOX_SIDE))
    count = mesh.n_elements

    def materials(omega):
        return np.ones((count, 3), dtype=np.complex128), np.ones(count, dtype=np.complex128), np.zeros(count, bool)

    config = BoundaryConfig3D({face: 'cpml' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')},
                              npml=_SHELL_CELLS)
    fem = FEMPhysics3D(mesh, config, materials=materials, element_order=2, linear_solver=linear_solver)
    centre = 0.5 * _BOX_SIDE
    fem.add_source(PointDipole3D((centre + 0.07 * step, centre + 0.03 * step, centre + 0.11 * step), (0.0, 0.0, 1.0),
                                 1e-12))
    return fem, fem.solve_driven(2.0 * math.pi * C0 / _WAVELENGTH).solutions[:, 0]


def _check_agreement(_):
    """Iterative vs direct: waveguide S, dipole field; the prolongation reproduces a constant degree-1 field."""
    from ...fem.dofs3d import nedelec_degree_prolongation, nedelec_dofs_3d
    from ...fem.mesh3d import structured_box_mesh
    from ...fem.selftests_nedelec_faces3d import _constant_coefficients
    checks = SubChecks()
    add = checks.add_bound
    edges = np.linspace(0.0, 1e-6, 4)
    mesh = structured_box_mesh(edges, edges * 0.8, edges * 1.2)
    vector = np.array([0.3, -1.1, 0.7])
    prolongation = nedelec_degree_prolongation(nedelec_dofs_3d(mesh, 2))
    add('prolongation_constant_field', max_relative_error(prolongation @ _constant_coefficients(mesh, 1, vector),
                                                          _constant_coefficients(mesh, 2, vector)), 1e-12)
    gradient_error, curl_size = _gradient_matrix_errors(mesh)
    add('gradient_matrix_field', gradient_error, 1e-10)
    add('gradient_matrix_curl', curl_size, 1e-10)
    krylov_fem, krylov_s = _guide((8, 4, 2), _krylov())
    _, direct_s = _guide((8, 4, 2), None)
    add('guide_s', max_relative_error(krylov_s, direct_s), _AGREEMENT)
    iterations = list(krylov_fem.driven.info['iterations'])
    add('guide_iterations_recorded', float(len(iterations)), 2.0, at_least=True)
    dipole_fem, krylov_field = _dipole(_krylov())
    _, direct_field = _dipole(None)
    add('dipole_field', max_relative_error(krylov_field, direct_field), _AGREEMENT)
    return checks.result(guide_iterations=iterations, dipole_iterations=list(dipole_fem.driven.info['iterations']))


def _gradient_matrix_errors(mesh):
    """(max |W G c - grad (phi . c)| / max |grad|, max |curl W G c| / max |grad| x h) of fem.dofs3d.nedelec_gradient_matrix
    for random P2 Lagrange coefficients c at a reference point in every element (degree 2)."""
    from ...fem.dofs3d import lagrange_dofs_3d, nedelec_dofs_3d, nedelec_gradient_matrix
    from ...fem.sampling3d import evaluate_lagrange_3d, evaluate_nedelec_3d
    nedelec, lagrange = nedelec_dofs_3d(mesh, 2), lagrange_dofs_3d(mesh, 2)
    coefficients = np.random.default_rng(5).standard_normal(lagrange.n_dofs)
    elements = np.arange(mesh.n_elements)
    reference = np.tile([0.21, 0.33, 0.17], (mesh.n_elements, 1))
    _, expected = evaluate_lagrange_3d(lagrange, coefficients, elements, reference)
    field, curl = evaluate_nedelec_3d(nedelec, nedelec_gradient_matrix(nedelec) @ coefficients, elements, reference)
    scale = float(np.abs(expected).max())
    size = float(np.ptp(mesh.points, axis=0).max())
    return float(np.abs(field - expected).max()) / scale, float(np.abs(curl).max()) * size / scale


def _check_iterations(_):
    """GMRES iterations per column of the waveguide on a twice finer mesh stay within _ITERATION_GROWTH x + slack."""
    checks = SubChecks()
    coarse_fem, _ = _guide((8, 4, 2), _krylov())
    fine_fem, _ = _guide((16, 8, 4), _krylov())
    coarse = max(coarse_fem.driven.info['iterations'])
    fine = max(fine_fem.driven.info['iterations'])
    checks.add_bound('iteration_growth', fine, _ITERATION_GROWTH * coarse + _ITERATION_SLACK)
    return checks.result(coarse=list(coarse_fem.driven.info['iterations']),
                         fine=list(fine_fem.driven.info['iterations']))


FEM_KRYLOV_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_krylov_agreement',
        label='em3d FEM: iterative (p-multigrid GMRES) vs direct driven solves',
        description='CPU (script level): nedelec_degree_prolongation maps the Whitney interpolant of a constant field '
                    'onto its degree-2 one (1e-12); nedelec_gradient_matrix maps P2 Lagrange coefficients onto their exact gradient (field within '
                    '1e-10, curl below 1e-10 relative); NedelecKrylovSolver (tolerance 1e-10, host SuperLU coarse '
                    'factor, hybrid smoother) '
                    'against host SuperLU on the two-port TE10 waveguide of selftests_fem_ports3d (S within 1e-7, '
                    'iterations recorded per column) and on a z dipole in a PML-bounded vacuum box (6 window cells, '
                    '2-cell shell kept at degree 2 on the coarse level; the driven coefficients within 1e-7). The '
                    'guide converges in 29 iterations (measured, shift 0); the dipole box with this coarse level is '
                    'not yet run. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_agreement,
        max_wall_time=300.0),
    SelfTestCase(
        name='em3d_fem_krylov_iterations',
        label='em3d FEM: p-multigrid GMRES iterations on refinement',
        description='CPU: the TE10 waveguide (8 x 4 x 2 and 16 x 8 x 4 Kuhn cells, quadratic) with '
                    'NedelecKrylovSolver: the largest GMRES iteration count per column on the finer mesh stays '
                    'within 2 x the coarse one + 10 (an h-robust preconditioner: the degree-1 coarse level is '
                    'exact). Tolerances are estimates, not yet run. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_iterations,
        heavy=True,
        max_wall_time=600.0),
)
