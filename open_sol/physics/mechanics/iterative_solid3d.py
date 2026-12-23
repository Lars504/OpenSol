"""The iterative static solve of a solid on tetrahedra (a pcg 'linear' node with the multigrid preconditioner): what
ElasticFEMSystem3D hands to solvers.elastic_multigrid (block stiffness, node coordinates, the P1 space inside P2) and
the settings that need a factorisation instead."""
import numpy as np

from ...core.backend import array_module, to_host

DIRECT_NEEDED = 'assign Automatic or a sparse_direct linear solver'


def refused_settings(solid) -> list:
    """Settings of a SolidMechanicsFEMPhysics3D the iterative solver has no positive definite real static matrix for."""
    from .viscoelastic import MIXED
    return [text for text, on in (
        ('piezoelectric', solid.piezoelectric), ('formulation mixed', solid.formulation == MIXED),
        ('geometric_nonlinearity', solid.geometric_nonlinearity), ('stress_stiffening', solid.stress_stiffening),
        ('periodic axes', any(solid.periodic)), ('an elastic PML', bool(solid.pml_faces)),
        ('structural dynamics (time_integration)', solid.dynamic)) if on]


def check_solid(solid) -> None:
    """ValueError at the build of a solid whose linear solver is iterative but whose settings need a factorisation
    (validation says it earlier: definition_iterative_solid)."""
    if not solid.system.iterative:
        return
    refused = refused_settings(solid)
    if refused:
        raise ValueError(f"{solid.system.label()}: the iterative linear solver (pcg, multigrid) is not available with "
                         f"{', '.join(refused)}: {DIRECT_NEEDED}")


def vertex_inclusion(system, nodes, free):
    """(P, coordinates, free (n, 3)) of the P1 space inside the P2 one on the kept scalar dofs `nodes` (ascending: mesh
    nodes, then n_points + edge) with free components `free`: a vertex keeps its value, an edge node takes the mean of
    its two ends (exact, also in the reference coordinates of a curved element); None without a kept vertex."""
    from scipy.sparse import bsr_matrix
    n_points = system.mesh.n_points
    n_vertices = int(np.searchsorted(nodes, n_points))
    if not n_vertices:
        return None
    column = np.full(n_points, -1, dtype=np.int64)
    column[nodes[:n_vertices]] = np.arange(n_vertices)
    ends = column[np.asarray(system.mesh.edges, dtype=np.int64)[nodes[n_vertices:] - n_points]]
    present = ends >= 0
    rows = np.concatenate([np.arange(n_vertices), n_vertices + np.repeat(np.arange(len(ends)), 2)[present.ravel()]])
    columns = np.concatenate([np.arange(n_vertices), ends[present]])
    weights = np.concatenate([np.ones(n_vertices), np.full(int(present.sum()), 0.5)])
    data = np.zeros((rows.size, 3, 3))
    data[:, np.arange(3), np.arange(3)] = weights[:, None] * (free[rows] & free[columns])
    indptr = np.concatenate([np.arange(n_vertices), n_vertices + np.concatenate([[0], np.cumsum(present.sum(axis=1))])])
    prolongation = bsr_matrix((data, columns, indptr), shape=(3 * nodes.size, 3 * n_vertices))
    return prolongation, system.full.dof_points()[nodes[:n_vertices]], free[:n_vertices]


def solve_free(system, rhs) -> np.ndarray:
    """Host K_ff^-1 rhs over the free dofs of an ElasticFEMSystem3D by its ElasticMultigridSolver: the hierarchy is
    built once per assembly, later loads start from the last solution."""
    from ...solvers.elastic_multigrid import node_block_operator
    if system.interface_split is not None:
        raise ValueError(f'{system.label()}: the iterative linear solver is not available with doubled interface nodes '
                         f'(elastic_layer): {DIRECT_NEEDED}')
    free = system.free.reshape(-1, 3)
    nodes = np.flatnonzero(free.any(axis=1))
    free = free[nodes]
    solver, xp = system.linear_solver, array_module(system.backend)
    if system._solution is None or not system._factor_holds_operator:
        points = system.full.dof_points()[nodes]
        solver.setup(node_block_operator(system._static_matrix(), nodes, free), points, free,
                     inclusion=vertex_inclusion(system, nodes, free) if system.order == 2 else None,
                     eigenvalue_bound=float(system.full.n_local))
        system._factor_holds_operator, system._tangent_held = True, False
        if system._solution is None:
            system._solution = xp.zeros(3 * nodes.size)
    positions = np.flatnonzero(free)   # of the free dofs, in their order, in the 3 per node of the block system
    loads = np.zeros(3 * nodes.size)
    loads[positions] = rhs
    solver.solve(xp.asarray(loads), system._solution, 'rhs')
    return np.asarray(to_host(system._solution), dtype=np.float64)[positions]
