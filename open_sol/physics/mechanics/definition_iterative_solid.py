"""The iterative 'linear' solver of solid_mechanics_3d on tetrahedra (a pcg node with preconditioner multigrid):
validation, memory and run-time estimates, solve-method steps (runtime: iterative_solid3d.py over
solvers.elastic_multigrid)."""
from dataclasses import replace

from ...model.definition_helpers import element_order, merged_materials
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, Issue, feature_path
from ...solvers.elastic_multigrid import cycle_ops, memory_bytes
from ...solvers.roles import resolved_precision
from ...solvers.solve_steps import pcg_solve_steps
from .definition_common import SYMMETRY_FEATURE, plain_value
from .definition_interface_layer import SPRING_FEATURE
from .viscoelastic import MIXED

_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY)
_DIRECT = 'assign Automatic or a sparse_direct node'
# features that load, hold or read a linear static state; every other one refuses the iterative solver
_COMPATIBLE = frozenset({'fixed', 'roller', SYMMETRY_FEATURE, 'displacement', 'fixed_domain',
                         'prescribed_displacement_domain', 'boundary_load', 'body_force', 'temperature_change',
                         'acceleration_load', 'centrifugal_load', SPRING_FEATURE, 'solid_probe', 'safety_factor',
                         'stress_fatigue', 'history_fatigue'})
_SLOW_POISSON_RATIO = 0.48   # above: a warning about the iterations
_GIB = 2.0 ** 30


def iterative_solid(solvers) -> bool:
    """Whether the resolved solvers {role: ResolvedSolver} of a tetrahedra solid iterate (a pcg 'linear' node)."""
    resolved = (solvers or {}).get('linear')
    return resolved is not None and resolved.solver_type.name == 'pcg'


# ---- validation ----
def _refused_settings(settings_values) -> list:
    dynamic = settings_values.get('time_integration', 'quasi_static') != 'quasi_static'
    return [text for text, on in (
        ('piezoelectric', settings_values.get('piezoelectric')),
        ('formulation mixed', settings_values.get('formulation') == MIXED),
        ('geometric_nonlinearity', settings_values.get('geometric_nonlinearity')),
        ('stress_stiffening', settings_values.get('stress_stiffening')),
        ('periodic axes', any(settings_values.get(f'periodic_{axis}') for axis in 'xyz')),
        ('an elastic PML', any(value for name, value in settings_values.items()
                               if name.startswith('pml_') and name.endswith(('_lo', '_hi')))),
        ('time_integration newmark / generalized_alpha', dynamic)) if on]


def iterative_issues(vctx, physics_spec, settings_values, path) -> list:
    """Errors of a pcg 'linear' node on tetrahedra: its settings, the study, the physics settings and features that need
    a factorisation; warnings on what makes the iterations many."""
    resolved = vctx.solvers(physics_spec)['linear']
    name = resolved.node or resolved.solver_type.name
    issues = []
    if resolved.values.get('preconditioner') != 'multigrid':
        issues.append(Issue('error', path, f"linear solver '{name}' is pcg with the "
                                           f"{resolved.values.get('preconditioner')} preconditioner: a solid on a "
                                           'tetrahedron mesh takes pcg only with preconditioner multigrid (Jacobi '
                                           f'needs thousands of iterations there); set it, or {_DIRECT}'))
    precision = resolved_precision(resolved.solver_type, resolved.values)
    if precision != 'double':
        issues.append(Issue('error', path, f"linear solver '{name}' runs in {precision} precision: the elastic "
                                           'multigrid of a tetrahedron mesh needs double (its coarse levels must keep '
                                           "the rigid motions exactly); set the node's precision to double"))
    if vctx.study_type not in _STUDIES:
        issues.append(Issue('error', path, f"linear solver '{name}' is iterative (pcg), but the {vctx.study_type} "
                                           f'study needs a factorisation: {_DIRECT}. pcg solves static states only '
                                           f"({' and quasi-static '.join(_STUDIES)})"))
    refused = _refused_settings(settings_values)
    if refused:
        issues.append(Issue('error', path, f"linear solver '{name}' is iterative (pcg) and not available with "
                                           f"{', '.join(refused)} (their matrix is not real, linear and positive "
                                           f'definite, or is needed as a factor): {_DIRECT}'))
    for feature in physics_spec.features:
        if feature.enabled and feature.type not in _COMPATIBLE:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} is not available with the iterative linear solver '{name}' (pcg): "
                                f'{_DIRECT}'))
    for material, properties, _ in merged_materials(vctx):
        ratio = None if properties is None else plain_value(properties.get('poisson_ratio'), vctx.parameters)
        if ratio is not None and ratio > _SLOW_POISSON_RATIO:
            issues.append(Issue('warning', ('material', material.name),
                                f"material '{material.name}' has poisson_ratio {ratio:g}: the iterative linear solver "
                                f"'{name}' needs more and more iterations toward 0.5 (roughly as 1 / sqrt(1 - 2 nu)) "
                                'and stops with an error when it does not converge; the direct solver does not mind'))
    return issues


def _counts(settings_values, mesh, unknowns, entries) -> tuple:
    """(nodes, 3 x 3 blocks, P1 nodes of a quadratic mesh or 0) of a stiffness with `entries` stored entries."""
    nodes = unknowns / 3.0
    if element_order(settings_values) != 2:
        return nodes, entries / 9.0, 0.0
    return nodes, entries / 9.0, nodes * int(mesh.n_nodes) / max(int(mesh.n_nodes) + int(mesh.n_edges), 1)


def iterative_size_issues(settings_values, mesh, path, unknowns, entries, factor_bytes, on_gpu) -> list:
    """Info: the estimated memory of the iterative solver against the host factor of the direct one."""
    sizes = memory_bytes(*_counts(settings_values, mesh, unknowns, entries), on_gpu=on_gpu)
    return [Issue('info', path, f'~{unknowns:,} displacement unknowns: the iterative solver takes ~'
                                f'{sum(sizes) / _GIB:.2g} GiB beside the assembled stiffness, a factor of the direct '
                                f'solver on the processor ~{factor_bytes / _GIB:.2g} GiB (both rough estimates, not '
                                'measured); while the factor fits, the direct solver is usually faster')]


# ---- estimates ----
def iterative_memory(settings_values, mesh, unknowns, entries, on_gpu) -> tuple:
    """(run items on the device, host items, labels of the setup, labels of a solve)."""
    operator, hierarchy, vectors, temporaries = memory_bytes(*_counts(settings_values, mesh, unknowns, entries),
                                                             on_gpu=on_gpu)
    kept = [('multigrid: stiffness in 3 x 3 blocks (float64)', operator),
            ('multigrid: coarse levels, transfers and smoothers (float64, guess)', hierarchy),
            ('multigrid: vectors of the V-cycle and of CG (float64)', vectors)]
    passing = ('multigrid: host temporaries of the setup (guess)', temporaries)
    setup, solve = (*kept[:2], passing), (kept[2],)
    return (kept, [passing], setup, solve) if on_gpu else ([], [*kept, passing], setup, solve)


def iterative_time(settings_values, mesh, context, unknowns, entries, **work):
    """solver_work of the pcg role with the V-cycle and setup of solvers.elastic_multigrid (guesses; pcg assumes the
    iteration count of a scalar diffusion problem, elasticity takes about twice as many)."""
    _, blocks, vertices = _counts(settings_values, mesh, unknowns, entries)
    cycle, setup = cycle_ops(unknowns, blocks, vertices)
    return context.solver_work('linear', unknowns=unknowns, nnz=entries, dimensions=3, preconditioner_ops=cycle,
                               setup_ops=setup, **work)


def iterative_steps(context, settings_values, *, unknowns, setup, iterate, refactorised) -> tuple:
    """(prepare, iterate) MethodSteps of the static solve."""
    from ...solvers.pcg import SETUP_BUILT, SETUP_ITEM
    prepare, rounds = pcg_solve_steps(
        'linear', context.solvers['linear'].values, unknowns=unknowns, setup=setup, iterate=iterate,
        prepared='for every new stiffness' if refactorised else 'once',
        solution='The result is the displacement of every node.')
    first = (' The first coarser copy is the same mesh with linear elements.' if element_order(settings_values) == 2
             else '')
    prepare = replace(
        prepare, text=f'The nodes of the {int(unknowns):,} unknowns are gathered into groups of about 20, again and '
                      'again. Each group can move and turn as a rigid body (six unknowns): slow bending and stretching '
                      'of the whole part, which plain iteration hardly reaches, are solved with these few unknowns.'
                      f'{first} No factor is stored, so far less memory is needed than for a direct solver.',
        work=(SETUP_ITEM.format(built=SETUP_BUILT['caller']),), also_work=())
    return prepare, rounds
