"""SolverType definitions ('pcg', 'line_block', 'sparse_direct', 'banded', 'arpack_shift_invert', 'block_eigen',
'explicit_kernels', 'nedelec_krylov') and register(registry). Imports no cupy at module level; get_registry() imports it
after model.study, before the physics definitions."""
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import Issue, Param, solver_backend
from . import (arpack_shift_invert, banded, block_eigen, block_krylov, direct_estimates, elastic_multigrid,
               explicit_kernels, host_direct, line_block, multigrid, nedelec_krylov, pcg, rounding, sparse_direct,
               timed_direct)
from .roles import SolverType

_TOLERANCE_FLOOR = pcg.FLOAT32_TOLERANCE_FLOOR

# Host direct back ends (solvers.host_direct: MUMPS / MKL PARDISO): every list and text below derives from
# HOST_DIRECT_BACK_ENDS, so dropping a value there (e.g. a wrapper without single precision) needs no edit here
_HOST_DIRECT_NAMES = ' / '.join(host_direct.HOST_DIRECT_BACK_ENDS)
_HOST_DIRECT_DOUBLE_NAMES = ' / '.join(host_direct.HOST_DIRECT_DOUBLE_BACK_ENDS)
_HOST_DIRECT_MIXED_NAMES = ' / '.join(host_direct.HOST_DIRECT_MIXED_BACK_ENDS)
_GUI_LIBRARY_NAMES = {'pardiso': 'Intel PARDISO'}   # drop-down / tip wording; others: host_direct.LIBRARY_LABELS
_HOST_DIRECT_INSTALL = '; '.join(f'{host_direct.LIBRARY_LABELS[library]}: {host_direct.install_hint(library)}'
                                 for library in host_direct.HOST_DIRECT_LIBRARIES)


def _gui_library_name(name) -> str:
    library = host_direct.library_of(name)
    return _GUI_LIBRARY_NAMES.get(library, host_direct.LIBRARY_LABELS[library])


def _host_direct_choice_labels(names) -> dict:
    """{name: drop-down text} of host direct back ends / factorizations."""
    return {name: f'{_gui_library_name(name)} on the processor'
                  + (', mixed precision' if host_direct.host_direct_precision(name) == 'mixed' else '')
            for name in names}


_GPU_ONLY_REASON = ("Runs on the graphics card only, and this model runs on the processor (Solvers, 'Run on').")
_NO_SCIPY_REASON = 'Not available: needs the SciPy package, which is not installed.'
_NO_CUDSS_REASON = 'Not available: needs the nvmath-python package (cuDSS), which is not installed.'


def _host_direct_missing_reason(name) -> str:
    """GUI reason a host direct back end / factorization cannot run here, '' when its wrapper and scipy are installed."""
    if not host_direct.host_direct_available(name):
        distribution = host_direct.WRAPPERS[host_direct.library_of(name)][1]
        return (f'Not available: {_gui_library_name(name)} needs the {distribution} package, which is not installed '
                f'or does not run on this processor.\n\nInstall: {host_direct.install_hint(name)}')
    return '' if sparse_direct.scipy_available() else _NO_SCIPY_REASON


def _direct_choice_reasons(choices, backend, gpu_only, cudss_names, superlu_name) -> dict:
    """{choice: GUI reason} of the direct-factor choices this machine cannot run on the backend ('auto' always runs:
    it resolves to an available one)."""
    from .cudss_factor import cudss_available
    reasons = {}
    for name in choices:
        if name in gpu_only and backend == 'cpu':
            reasons[name] = _GPU_ONLY_REASON
        elif name in cudss_names and not cudss_available():
            reasons[name] = _NO_CUDSS_REASON
        elif name in host_direct.HOST_DIRECT_BACK_ENDS:
            reasons[name] = _host_direct_missing_reason(name)
        elif name == superlu_name and not sparse_direct.scipy_available():
            reasons[name] = _NO_SCIPY_REASON
    return {name: reason for name, reason in reasons.items() if reason}


def _sparse_direct_unavailable(backend) -> dict:
    """SolverType.unavailable_choices of sparse_direct: back ends without their package or GPU-only on the cpu."""
    gpu_only = ('cusolver_qr',) + sparse_direct.CUDSS_BACK_ENDS
    return {'back_end': _direct_choice_reasons(sparse_direct.LINEAR_SOLVER_CHOICES, backend, gpu_only,
                                               sparse_direct.CUDSS_BACK_ENDS, 'scipy_splu')}


def _arpack_unavailable(backend) -> dict:
    """SolverType.unavailable_choices of arpack_shift_invert: factorizations without their package or GPU-only on the
    cpu."""
    cudss_names = arpack_shift_invert.CUDSS_FACTORIZATIONS
    return {'factorization': _direct_choice_reasons(arpack_shift_invert.FACTORIZATIONS, backend, cudss_names,
                                                    cudss_names, 'superlu')}


def _nedelec_krylov_unavailable(backend) -> dict:
    """SolverType.unavailable_choices of nedelec_krylov: coarse back ends without their package or GPU-only on the
    cpu (the same reasons as its validate and backend misfit)."""
    return {'coarse_back_end': _direct_choice_reasons(nedelec_krylov.COARSE_BACK_ENDS, backend,
                                                      sparse_direct.CUDSS_BACK_ENDS, sparse_direct.CUDSS_BACK_ENDS,
                                                      'scipy_splu')}


_GUI_HOST_LIBRARIES = ' / '.join(_gui_library_name(name) for name in host_direct.HOST_DIRECT_DOUBLE_BACK_ENDS)
_GUI_HOST_MIXED_LIBRARIES = ' / '.join(_gui_library_name(name) for name in host_direct.HOST_DIRECT_MIXED_BACK_ENDS)
_HOST_DIRECT_MIXED_HELP = (
    f' {_HOST_DIRECT_MIXED_NAMES}: the equilibrated operator factorised in single precision (float32 / complex64, '
    'about half the factor memory), every solve refined by float64 GMRES to 1e-12 as cudss_mixed; a first factor '
    'whose probe misses is refactorised in double for the rest of the run.'
    if host_direct.HOST_DIRECT_MIXED_BACK_ENDS else '')
_HOST_DIRECT_MIXED_TIP = (
    f'\n- {_GUI_HOST_MIXED_LIBRARIES} on the processor, mixed precision: faster to set up and less memory, with the '
    'same accuracy; switches to double precision by itself when a model needs it.'
    if host_direct.HOST_DIRECT_MIXED_BACK_ENDS else '')

PCG_PARAMS = (
    Param('precision', 'choice', 'double', label='Solver precision', choices=('double', 'single', 'mixed'),
          choice_labels=(('double', 'Double precision'), ('single', 'Single precision'),
                         ('mixed', 'Mixed precision')),
          help=f'Arithmetic of the CG vectors and operator (the physics stores its fields as float32 either way). '
               f'single saves solver memory but CG stalls near a relative residual of {_TOLERANCE_FLOOR:g}: use '
               f'tolerance >= {_TOLERANCE_FLOOR:g} with it (validation warns). mixed (heat, electric_currents, '
               'electrostatics, magnetostatics with Jacobi; solid_mechanics_3d): CG in float32 (~1.5-2x faster per '
               f'iteration, +~30 B per cell), the float64 residual replacing its own each time it fell by '
               f'{pcg.MIXED_REPLACEMENT_RATIO:g}, so any tolerance double reaches is reached in about the iterations '
               'of double; solid_mechanics_3d runs a float32 matrix-free product, several times cheaper on GPUs '
               'with slow float64 arithmetic. Not for 2D solid_mechanics. A node that sets no precision takes '
               "solver_defaults.precision, else the physics' Automatic one (solid_mechanics_3d on the gpu backend "
               'with a tensor mesh: mixed), else double.',
          tip='Number precision of the iterative solver.\n\n'
              '- Double precision: suits almost every model.\n'
              "- Single precision: saves memory, but cannot reach a 'Solver tolerance' below about "
              f'{_TOLERANCE_FLOOR:g}.\n'
              '- Mixed precision: as accurate as double precision but faster on large heat, electric and 3D solid '
              'mechanics models; uses a little more memory.'),
    Param('tolerance', 'float', 1e-8, label='Solver tolerance', unit='1', min=0.0, min_exclusive=True,
          help='CG stopping criterion, a relative residual norm: in a steady solve relative to ||b|| (the sources and '
               'boundary drive); in an implicit time step relative to the initial residual of the step (its change '
               f'from the previous step, never below ~{pcg.ROUNDOFF_FLOOR_EPSILONS} machine epsilons of ||b||). 1e-8 '
               f'suits double; single cannot get below ~{_TOLERANCE_FLOOR:g}. Outputs that follow the solution '
               'linearly (terminal currents and charges, q_joule, reactions, stresses, B and H) carry a relative error '
               'of the order of the condition number times the tolerance: use 1e-12 for exact-identity checks; an iron '
               'part (mu_dc >> 1) raises the magnetostatics condition number by about its permeability, so use 1e-10 '
               'or below for flux-concentration ratios.',
          tip='How accurately each solve is converged, as a relative error.\n\n'
              f'Keep 1e-8. With single precision use {_TOLERANCE_FLOOR:g} or larger.'),
    Param('max_iterations', 'int', 0, label='Solver iteration limit', min=0,
          help=f'CG iteration limit per solve; 0 = auto: max({pcg.AUTO_CG_MAX_ITERATIONS_FLOOR}, '
               f'{2 * pcg.CG_ITERATIONS_PER_AXIS_CELL} x the cells along the longest window axis), twice the '
               f'~{pcg.CG_ITERATIONS_PER_AXIS_CELL} x those cells Jacobi-PCG needs from a cold start (fewer when '
               'warm-started from the previous solve); solid_mechanics doubles the auto value (block-Jacobi PCG on '
               'the elastic operator needs about twice the iterations, more for poisson_ratio near 0.5). A solve '
               'that hits the limit keeps its unconverged (biased) result, and the first one per run is logged as a '
               f'warning; validation warns when an explicit value is below {pcg.CG_ITERATIONS_PER_AXIS_CELL} x the '
               'longest window axis (not with a heat out_of_plane_convection on every cell, which converges much '
               'faster).',
          tip='Largest number of iterative solver steps per solve; 0 picks a safe limit from the grid size.\n\n'
              'A solve that reaches the limit keeps its unfinished result and logs a warning.'),
    Param('preconditioner', 'choice', 'jacobi', label='Preconditioner', choices=pcg.PRECONDITIONERS,
          choice_labels=(('jacobi', 'Jacobi (diagonal)'), ('multigrid', 'Multigrid')),
          help='CG preconditioner. jacobi: the inverse diagonal (solid_mechanics: its 2x2 / 3x3 block diagonal), '
               'cheap per iteration, but iterations grow with the cells along the longest window axis (~10 per '
               'cell), grading, aspect ratio and coefficient contrast (outer grading, 1e3x conductivity ratios: up '
               'to ~1e5). multigrid (heat, electric_currents, electrostatics, magnetostatics; precision single or '
               'double): smoothed-aggregation algebraic multigrid V(1,1) (strength threshold '
               f'{multigrid.STRENGTH_THRESHOLD:g}, graded cells semi-coarsen), typically 10-40 iterations at any '
               'mesh size, each ~4-6 Jacobi iterations, ~150 B per cell (double) on the device; every assembly '
               'rebuilds the coarse operators. Best for steady solves on large or strongly graded meshes; for '
               'implicit time steps the warm-started Jacobi is often cheaper. Automatic of those four types on the '
               'gpu backend is pcg with multigrid (jacobi at mixed precision); a pcg node without this setting uses '
               'jacobi. solid_mechanics_3d on a tensor mesh (any precision; not Automatic): geometric multigrid '
               'V(2,2) on the brick operator, each iteration ~6-8 block-Jacobi iterations, the hierarchy ~1/6 of '
               'the system arrays; a solve that stalls or needs far more iterations than expected (thin solids in '
               'void, strong stiffness contrast or grading) switches that solid to block Jacobi with a warning. '
               'solid_mechanics_3d on tetrahedra (required there, precision double; not Automatic, which factorises): '
               'algebraic multigrid on the six rigid motions of node groups (quadratic elements: first the linear '
               'ones on the same mesh), for linear static solves of models whose factor does not fit in memory; a '
               'solve is accepted on its true residual and an estimated energy-norm error (100 x the tolerance), else '
               f'the run stops with an error; max_iterations 0 = {elastic_multigrid.AUTO_MAX_ITERATIONS} there. '
               'Iterations grow for poisson_ratio near 0.5, flat elements and thin parts.',
          tip='How the iterative solver is sped up.\n\n'
              '- Jacobi (diagonal): divides each equation by its diagonal term; light per step; suits small or '
              'uniform meshes and time-stepped heat.\n'
              '- Multigrid: also corrects the solution on coarser copies of the mesh, so far fewer steps on large or '
              'strongly graded meshes and with very different materials; heat and electric or magnetic field models '
              '(not with mixed precision) and 3D solid mechanics (on a tetrahedron mesh: for large static models, much '
              'less memory than the automatic solver). The automatic solver of the field models uses it.'),
)


def _create_pcg(ctx, request):
    values = request.values
    solver = pcg.PCGSolver(precision=values['precision'], tolerance=values['tolerance'],
                           max_iterations=pcg.resolve_max_iterations(values['max_iterations'], ctx.domain),
                           label=lambda: f"{request.physics_name} {request.role} solver", backend=request.backend,
                           preconditioner=values['preconditioner'])
    solver.iteration_owner = (request.physics_name, request.role)
    solver.automatic_limit = not values['max_iterations']   # elastic_multigrid takes its own limit then
    return solver


def _validate_pcg(vctx, values, path):
    issues = []
    tolerance = values.get('tolerance')
    if values.get('precision') == 'single' and tolerance is not None and tolerance < _TOLERANCE_FLOOR:
        issues.append(Issue('warning', path,
                            f'single precision: CG stalls near a relative residual of ~{_TOLERANCE_FLOOR:g}, so '
                            f'tolerance {tolerance:g} is usually not reached (use double)'))
    # multigrid at precision mixed: a role rule (SolverRole.mixed_preconditioners, solver_misfit), reported at the physics
    return issues


def _empty_memory_estimate(values, request):
    """No solver-owned allocation: every role's memory is counted by its physics (pcg.workspace_bytes, line_block
    *_bytes, direct_estimates.mesh_superlu_bytes / host_lu_bytes, arnoldi_basis_size; banded: ~3 x 8 B per
    unknown of a 1D window)."""
    from ..core.memory_estimate import MemoryEstimate
    return MemoryEstimate()


PCG = SolverType(
    'pcg', 'Iterative linear solver', roles=('linear',), params=PCG_PARAMS,
    description='Preconditioned conjugate gradients for symmetric positive definite systems (the linear role of '
                'heat, electric_currents, electrostatics, magnetostatics, solid_mechanics, solid_mechanics_3d), '
                'warm-started from the previous solve, on both backends. Automatic is pcg with the defaults below '
                'except the preconditioner (see it); on triangle and tetrahedron meshes Automatic is sparse_direct '
                'and pcg opt-in (solid_mechanics_3d on tetrahedra: static states only, with preconditioner multigrid '
                'and precision double). To change a setting add a pcg node and assign it (physics solvers {"linear": '
                '"<node name>"}).',
    summary='Iterative solver for diffusion and elasticity problems: fast and memory-light on large meshes.',
    operators=('spd',), backends=('gpu', 'cpu'), precisions=('double', 'single', 'mixed'),
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH),
    create=_create_pcg, validate=_validate_pcg, memory_estimate=_empty_memory_estimate, time_estimate=pcg.time_estimate)

LINE_BLOCK_PARAMS = (
    Param('precision', 'choice', 'mixed', label='Solver precision', choices=('mixed', 'double'),
          choice_labels=(('mixed', 'Mixed precision'), ('double', 'Double precision')),
          help=f'mixed: block factorisation and sweeps in complex64, refined against the complex128 operator to a '
               f'relative residual of {line_block.REFINEMENT_TOLERANCE:g}; a shift still above '
               f'{line_block.ACCEPT_TOLERANCE:g} is re-solved by the physics\' reference solver (counted as '
               'rejected_shifts, or rejected_factor_solves for kept factors: em_fdfd_* linear, em_fdfd_bor, '
               'em_modes). double: '
               'complex128 throughout (slower on consumer GPUs, rarely rejected; indefinite Helmholtz systems near a '
               'resonance may need it).',
          tip='Number precision of the line-block solver.\n\n'
              '- Mixed precision: fast; every result is checked and polished in double precision.\n'
              '- Double precision: slower on most graphics cards.'),
)


def _create_line_block(ctx, request):
    return line_block.LineBlockSolver(precision=request.values['precision'],
                                      label=lambda: f"{request.physics_name} {request.role} solver",
                                      backend=request.backend)

LINE_BLOCK = SolverType(
    'line_block', 'Line-block direct solver', roles=('shifted', 'linear'), opt_in_roles=('linear',),
    params=LINE_BLOCK_PARAMS,
    description='Batched block-tridiagonal direct solver for families K + sum s_i M_i + sum t_j N_j of structured '
                '2D systems: unknowns ordered line by line, per shift a block Thomas factorisation (cost lines x b^3, '
                'b = unknowns across a line), many shifts per batch (at most 8 operators and 60 % of the free '
                'memory), refined against the double-precision operator; both backends. Role shifted: heat thermal '
                'noise spectra, em_fdfd_bor (driven systems and shift-invert operators, azimuthal orders as shifts) '
                'and em_modes (the mode shift-invert operators, group_index and frequency_domain wavelengths in '
                'batches). Role linear (em_fdfd_ez / em_fdfd_hz only; Automatic stays sparse_direct): one block '
                'factor per wavelength and material state, reused for every source and as the eigenfrequency '
                'shift-invert factor; at most one periodic axis (inside the blocks); adjoint solves of the '
                "optimization study and rejected solves use the physics' host SuperLU. On the CPU backend each solve "
                'is 7-15 x slower than the Automatic host SuperLU: there it only serves comparisons with GPU runs.',
    summary='Fast graphics-card solver for 2D grids with few cells across one direction (long or mirror-halved '
            'cross-sections): thermal-noise spectra, waveguide modes, round (axisymmetric) wave models and elongated '
            '2D frequency-domain light models. On the processor the automatic solver is faster.',
    operators=('spd', 'complex_symmetric', 'general'), backends=('gpu', 'cpu'), precisions=('mixed', 'double'),
    grids=(TENSOR_MESH,), create=_create_line_block, memory_estimate=_empty_memory_estimate,
    time_estimate=line_block.time_estimate)

_SPARSE_DIRECT_LABELS = {'auto': 'Automatic', 'scipy_splu': 'Direct solver on the processor',
                         'cusolver_qr': 'Direct solver on the graphics card (small models)',
                         'cudss': 'GPU cuDSS', 'cudss_mixed': 'GPU cuDSS, mixed precision',
                         **_host_direct_choice_labels(host_direct.HOST_DIRECT_BACK_ENDS)}

def _pivoting_param(setting, superlu_choices):
    """'pivoting' of a solver type whose `setting` can choose host SuperLU (shown for superlu_choices)."""
    return Param(
        'pivoting', 'choice', 'auto', label='Pivoting (advanced)', choices=tuple(sparse_direct.PIVOTING),
        choice_labels=(('auto', 'Automatic'), ('fast', 'Fast (0.01)'), ('careful', 'Careful (0.1)'),
                       ('strict', 'Strict (1)')),
        visible_if=((setting, superlu_choices),),
        help='Host SuperLU only (no effect on another back end): the diagonal pivot of a column is kept while it is at '
             'least this share of the largest entry; a smaller one makes a row swap, which breaks the fill-reducing '
             'order. auto and fast: 0.01 (one mode solve factorised 6x faster than with 0.1; no difference where no '
             'row swaps). careful: 0.1. strict: 1, partial pivoting in the COLAMD order, usually the most fill. Every '
             'factor is checked by its first solve and factorised again with a stricter value than the chosen one '
             'when it misses. Rounding in a driven solve grows up to Q times at a resonance; there it was about 10x '
             'larger with 0.01 than with 0.1, while a mode search found the same eigenvalue with both; '
             'where no row swaps, 0.1 gives the same factor. auto warns '
             f'when a run finds a Q above {rounding.HIGH_Q:.2g} or drives that close to a resonance; a chosen value '
             'does not. The run summary records pivot_threshold where SuperLU ran.',
        tip='Speed against accuracy of the direct solver on the processor. Other direct solvers ignore it.\n\n'
            '- Automatic: fast, with a warning where a very high quality factor makes rounding count.\n'
            '- Fast: the same without the warning.\n'
            '- Careful: slower for some models. Take it to check a drive very close to a sharp resonance.\n'
            '- Strict: slowest and most memory; for a comparison on a small model.\n\n'
            'Every setting is checked during the run and repeated more strictly if needed.')


SPARSE_DIRECT_PARAMS = (
    Param('back_end', 'choice', 'auto', label='Back end', choices=sparse_direct.LINEAR_SOLVER_CHOICES,
          choice_labels=tuple((name, _SPARSE_DIRECT_LABELS[name]) for name in sparse_direct.LINEAR_SOLVER_CHOICES),
          help='Where the sparse factorisation runs (role linear; the back ends a role offers: its line under Roles '
               'by physics type). scipy_splu: host SuperLU (scipy), one factorisation reused for every right-hand '
               'side, practical up to ~1e6 unknowns (warning above, refused above 2e6). cusolver_qr: GPU sparse QR '
               '(cupy), one factorisation per solve, small models only (~1e5 unknowns on a square grid): its '
               'workspace (~64 B * nx * ny * the cells of the narrower axis, doubled by a periodic wrap of the other '
               'axis) lies outside the GPU budget: validation warns above 512 MiB and refuses above 2 GiB, the '
               'solver refuses more than half the free GPU memory. auto: scipy_splu (cusolver_qr without scipy; '
               'always scipy_splu on the cpu backend, except: pardiso (pydiso installed), else mumps (python-mumps '
               f'installed) {sparse_direct.auto_limits_text()} (3D: an operator that fills a volume; later for a '
               'mumps on a slow BLAS), decided by the first one the solver factorises, a refusal then switching it '
               'to scipy_splu with a warning; eigen solvers: their factorization setting); on the gpu backend with '
               'nvmath-python the cuDSS back end that line names per mesh kind (e.g. drift_diffusion: cudss, '
               'solid_mechanics_3d on tetrahedra: cudss_mixed; none named: scipy_splu; the run summary records the '
               'resolved back end); a cuDSS refusal (zero pivot, missed accuracy, too '
               'little GPU memory) then switches that solver to scipy_splu for the rest of the run with a warning (up '
               'to 2e6 unknowns). The shifted role (thermal noise) always factorises on the host. cudss (GPU backend, '
               'nvmath-python with cuDSS): a double-precision factor (Cholesky for SPD '
               'systems, LDL^T if that fails) kept in GPU memory outside the cupy pool (refused when cuDSS\'s own '
               'estimate exceeds 80 % of the free device memory; no host size rules); a re-assembly with the same '
               'sparsity refactorises without replanning; a probe solve checks each factor (cuDSS refinement when '
               'its residual misses 1e-10). em_fdfd_nonlinear: opt-in only, one factor per channel (picard Kerr / '
               'free-carrier channels refactorise every sweep, no recycled GMRES). cudss_mixed: the equilibrated '
               'operator factorised in single precision (~10x faster factorisation on GPUs with slow double '
               'arithmetic, half the factor memory), every solve refined in float64 to 1e-12 (~3-4 single solves); '
               'refused at the first factor when single precision cannot reach that (very high contrast: use cudss). '
               f'{_HOST_DIRECT_NAMES}: the host MUMPS / Intel MKL PARDISO factor (rules: solvers notes; '
               f'{_HOST_DIRECT_DOUBLE_NAMES} also for magnetic_fields_ac), after the cuDSS equilibration: LDL^T for '
               '(complex) symmetric operators (PARDISO: Cholesky for SPD, LDL^T if that fails), else LU; adjoint '
               'solves, GMRES on an earlier factor and inertia counts as scipy_splu; a probe solve checks each factor '
               '(float64 GMRES refinement when its residual misses 1e-10).'
               f'{_HOST_DIRECT_MIXED_HELP} Threads: OMP_NUM_THREADS (MUMPS); PARDISO runs on at most 8 MKL threads '
               'unless MKL_NUM_THREADS / MKL_DOMAIN_NUM_THREADS is set; set them to share the cores with numba or a '
               f'threaded BLAS. Install: {_HOST_DIRECT_INSTALL}.',
          tip='Where the equations are solved.\n\n'
              '- Automatic: the processor solver (without the SciPy package: the graphics card solver). On the '
              'graphics card with nvmath-python installed, GPU cuDSS takes sound and membrane sweeps and 3D solid '
              'mechanics (mixed precision), 2D frequency-domain light, round (axisymmetric) wave and semiconductor '
              'models, and 2D solid mechanics, heat, electric and magnetostatic models on finite element meshes; a '
              'model it refuses goes back to the processor solver. On the processor, Intel PARDISO '
              '(pydiso installed) or else MUMPS (python-mumps installed) takes the larger models: 3D ones from '
              f'about {sparse_direct.AUTO_HOST_MIN_UNKNOWNS[3]:,} unknowns, 2D ones from about '
              f'{sparse_direct.AUTO_HOST_MIN_UNKNOWNS[2]:,}, often several times faster there.\n'
              '- Direct solver on the processor: up to about a million unknowns, absorbing layers included.\n'
              '- Direct solver on the graphics card: small models only, about 100 000 unknowns; larger ones run out of '
              'graphics card memory.\n'
              '- GPU cuDSS: a fast exact solver on the graphics card for large models, limited by graphics card '
              'memory; needs nvmath-python; heat, electric, magnetic, solid, frequency-domain wave and semiconductor '
              'models only.\n'
              '- GPU cuDSS, mixed precision: faster to set up and half the memory, with the same accuracy; may be '
              'refused for very high material contrasts.\n'
              f'- {_GUI_HOST_LIBRARIES} on the processor: fast exact solvers using every processor core, for large '
              'models, limited by computer memory; need the optional python-mumps or pydiso package (Intel PARDISO: '
              'Intel / AMD 64-bit processors only); Automatic picks one of them only for large models on the processor.'
              f'{_HOST_DIRECT_MIXED_TIP}'),
    _pivoting_param('back_end', ('auto', 'scipy_splu')),
)


def _create_sparse_direct(ctx, request):
    """TimedDirectSolver of the resolved values; a back end resolved from 'auto' (schema.auto_back_end_values marks it)
    falls back to host SuperLU when cuDSS refuses an operator (B1b)."""
    from_auto = bool(request.values.get(sparse_direct.AUTO_BACK_END_KEY))
    runtime = timed_direct.TimedDirectSolver(back_end=request.values['back_end'],
                                          label=lambda: f"{request.physics_name} {request.role} solver",
                                          backend=request.backend,
                                          fallback_back_end='scipy_splu' if from_auto else None,
                                          pivoting=request.values['pivoting'],
                                          dimensions=request.values.get(sparse_direct.AUTO_DIMENSIONS_KEY, 2))
    runtime.fallback_refusal = _superlu_fallback_refusal(ctx)
    return runtime


def _superlu_fallback_refusal(ctx):
    """fallback_refusal hook of an 'auto' solver: in 3D no change from a refused cuDSS, PARDISO or MUMPS factor to host
    SuperLU above its 3D size limit. Validation judged the size for the first back end only, SuperLU needs more memory
    than it and does not estimate it. None in 2D (the runtime itself stops at the 2D limit)."""
    from .direct_estimates import SPLU_3D_LIMIT_UNKNOWNS
    if not ctx.spec.is_3d:
        return None

    def refusal(n_unknowns):
        if n_unknowns <= SPLU_3D_LIMIT_UNKNOWNS:
            return ''
        return (f'{n_unknowns:,} unknowns of a 3D model exceed the {SPLU_3D_LIMIT_UNKNOWNS:,} up to which it is tried '
                'unasked (its factors may fill the host memory); coarsen the mesh, or choose the solver yourself in a '
                'solver node')
    return refusal


def _pivoting_issues(values, setting, path) -> list:
    """Info: a chosen pivoting beside a back end that is not host SuperLU does nothing."""
    if values.get('pivoting', 'auto') == 'auto' or values.get(setting) in ('auto', 'scipy_splu', 'superlu'):
        return []
    return [Issue('info', path, f"pivoting '{values['pivoting']}' has no effect: it is a setting of host SuperLU, and "
                                f"{setting} is '{values[setting]}'")]


def _validate_sparse_direct(vctx, values, path):
    return _pivoting_issues(values, 'back_end', path) + _direct_package_issues(vctx, values, path)


def _direct_package_issues(vctx, values, path):
    """A cuDSS back end without nvmath-python: error; scipy_splu (or auto on the cpu backend) without scipy: error;
    auto without scipy: info (find_spec only: GUI-thread safe). GPU back ends on the cpu are the backend_misfit, a cuDSS
    back end a role does not offer the opt-in misfit, both reported at the physics. A host direct back end (MUMPS /
    PARDISO) without its package or scipy: error."""
    back_end = values.get('back_end')
    if back_end in host_direct.HOST_DIRECT_BACK_ENDS:
        if not host_direct.host_direct_available(back_end):
            return [Issue('error', path, host_direct.missing_text(back_end),
                          missing_package=host_direct.missing_package(back_end))]
        if not sparse_direct.scipy_available():
            return [Issue('error', path, f"back_end '{back_end}' needs scipy (sparse matrix handling), which is not "
                                         'installed: pip install scipy', missing_package='scipy')]
        return []
    if values.get('back_end') in sparse_direct.CUDSS_BACK_ENDS:
        from .cudss_factor import cudss_available
        if not cudss_available():
            return [Issue('error', path, f"back_end '{values['back_end']}' needs nvmath-python with cuDSS, which is not "
                                         "installed: pip install nvmath-python[cu12] (or [cu13]), or use 'auto'",
                          missing_package='nvmath-python')]
        return []
    if sparse_direct.scipy_available():
        return []
    if solver_backend(vctx.spec) == 'cpu' and values.get('back_end') != 'cusolver_qr':
        return [Issue('error', path, 'the CPU backend factorises with scipy (SuperLU), which is not installed: pip '
                                     'install scipy', missing_package='scipy')]
    if values.get('back_end') == 'scipy_splu':
        return [Issue('error', path, "back_end 'scipy_splu' needs scipy, which is not installed: pip install scipy, or "
                                     "choose 'cusolver_qr' (GPU sparse QR, up to ~1e5 unknowns) or 'auto'",
                      missing_package='scipy')]
    if values.get('back_end') == 'auto':
        return [Issue('info', path, "scipy is not installed, so back_end 'auto' uses 'cusolver_qr' (GPU sparse QR: one "
                                    'factorisation per solve, up to ~1e5 unknowns); pip install scipy for '
                                    "'scipy_splu' (host SuperLU, factorisation reused, ~1e6 unknowns)")]
    return []

SPARSE_DIRECT = SolverType(
    'sparse_direct', 'Sparse direct solver', roles=('linear', 'shifted'), params=SPARSE_DIRECT_PARAMS,
    description='Sparse direct factorisation in double precision (back_end). Role linear: the Helmholtz systems of '
                'em_fdfd_ez / em_fdfd_hz / em_fdfd_nonlinear (one factorisation per wavelength and material state, '
                'reused for every source; after a small operator change GMRES on the earlier factor first), every '
                'Newton step of drift_diffusion, the eddy-current system of magnetic_fields_ac (host only), the '
                'linear role of heat, electric_currents, electrostatics and magnetostatics (their Automatic on the '
                'CPU backend: one real host SuperLU per assembly) and the Automatic linear solver of the diffusion '
                'and elastic types on triangle meshes and of heat on tetrahedra. Role shifted: one host SuperLU per '
                'shift K + s M, the reference of the thermal noise spectra. Iterative solvers are not offered for '
                'the indefinite Helmholtz matrix (they stall).',
    summary='Exact solver for wave, semiconductor and frequency-sweep problems: robust, memory grows quickly with the '
            'mesh.',
    operators=('spd', 'complex_symmetric', 'general'), backends=('gpu', 'cpu'), precisions=('double',),
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH), create=_create_sparse_direct,
    validate=_validate_sparse_direct,
    memory_estimate=_empty_memory_estimate, backend_misfit=sparse_direct.backend_misfit,
    time_estimate=direct_estimates.time_estimate,
    opt_in_settings={'back_end': sparse_direct.CUDSS_BACK_ENDS + host_direct.HOST_DIRECT_BACK_ENDS},
    unavailable_choices=_sparse_direct_unavailable)


def _create_banded(ctx, request):
    return banded.BandedSolver(label=lambda: f"{request.physics_name} {request.role} solver", backend=request.backend)


def _validate_banded(vctx, values, path):
    """Errors without scipy and in a 2D / 3D model (the node is for 1D models: a window one cell across)."""
    issues = []
    if not sparse_direct.scipy_available():
        issues.append(Issue('error', path, 'the banded solver factorises with scipy (cholesky_banded), which is not '
                                           'installed: pip install scipy', missing_package='scipy'))
    if vctx.spec.dimensions != 1:
        issues.append(Issue('error', path, f'the banded solver solves 1D models only (this model is '
                                           f'{vctx.spec.dimensions}D): use a pcg or sparse_direct node'))
    return issues

BANDED = SolverType(
    'banded', 'Banded direct solver (1D)', roles=('linear',),
    description='Direct solve of 1D models (domain size_y null: a line of cells): the operator of '
                'a window one cell across is banded (tridiagonal for heat, electric_currents, electrostatics), so one '
                'host banded Cholesky (scipy.linalg cholesky_banded, double precision) per assembly gives exact '
                'solves at a cost linear in the cells; on the GPU backend the operator, rhs and solution move to the '
                'host per factorisation / solve. The Automatic linear solver of these types in a 1D model on both '
                'backends; refused in 2D / 3D models (a node there is an error).',
    summary='Exact, instant solver for 1D models (slabs, cylinders, spheres).',
    operators=('spd',), backends=('gpu', 'cpu'), precisions=('double',), grids=('line',),
    create=_create_banded, validate=_validate_banded, memory_estimate=_empty_memory_estimate,
    time_estimate=banded.time_estimate)

_FACTORIZATION_LABELS = {'auto': 'Automatic', 'superlu': 'Direct solver on the processor', 'cudss': 'GPU cuDSS',
                         'cudss_mixed': 'GPU cuDSS, mixed precision',
                         **_host_direct_choice_labels(host_direct.HOST_DIRECT_FACTORIZATIONS)}
_HOST_FACTORIZATION_MIXED_HELP = (
    f' {_HOST_DIRECT_MIXED_NAMES} (only where cudss_mixed is offered): a single-precision host factor, the solves '
    'refined and polished as for cudss_mixed; a first factor whose probe misses is refactorised in double for the '
    'rest of the run.' if host_direct.HOST_DIRECT_MIXED_BACK_ENDS else '')
_HOST_FACTORIZATION_MIXED_TIP = (
    f'\n- {_GUI_HOST_MIXED_LIBRARIES} on the processor, mixed precision (where GPU cuDSS mixed precision is '
    'offered): faster to factorise and less memory, with the same accuracy.'
    if host_direct.HOST_DIRECT_MIXED_BACK_ENDS else '')

ARPACK_PARAMS = (
    Param('tolerance', 'float', 0.0, label='Eigenvalue tolerance', unit='1', min=0.0,
          help='Relative accuracy the search asks of each eigenvalue; 0 = machine precision (default). '
               'solid_mechanics_3d (inexact PCG inner solves) raises it to at least 1e3 x its linear CG tolerance.',
          tip='How accurately eigenvalues are converged; 0 means as accurately as the computer can.'),
    Param('subspace_size', 'int', 0, label='Subspace size', min=0,
          help='Arnoldi vectors the search keeps, raised to the eigenpairs wanted + 2; 0 = max(2 k + 1, 20) for k '
               'wanted eigenpairs, more where vectors are solved together. A larger basis converges in fewer operator '
               'applications but holds that many complex128 vectors of the system size on the host.',
          tip='Working vectors of the eigenvalue search; 0 picks a suitable number. More vectors can be faster but '
              'need more memory.'),
    Param('factorization', 'choice', 'auto', label='Direct solver',
          choices=arpack_shift_invert.FACTORIZATIONS,
          choice_labels=tuple((name, _FACTORIZATION_LABELS[name]) for name in arpack_shift_invert.FACTORIZATIONS),
          help="LU of the shifted operator (the choices a role offers: its line under Roles by physics type). auto: "
               "superlu, except: on the cpu backend pardiso (pydiso installed), else mumps (python-mumps installed), "
               f"{arpack_shift_invert.auto_limits_text()}, decided by the first one the "
               "solver factorises, a refusal then switching it to superlu with a warning (2D: em_modes on tensor "
               "meshes, EME sections and Bloch phases have no symmetric operator: superlu); on the gpu backend with "
               "nvmath-python the cuDSS factor that line names per mesh kind "
               "(e.g. solid_mechanics_3d on tetrahedra: cudss), where a cuDSS refusal (zero pivot, missed accuracy, "
               "too little GPU memory) switches that solver to superlu for the rest of the run with a warning (up to "
               "2e6 unknowns; the run summary records the factorization used and eigen_auto_fallbacks). superlu: scipy "
               "SuperLU on the host (both backends). cudss (GPU backend, "
               "nvmath-python with cuDSS): a double-precision device factor (LDL^T where the scaled operator is "
               "complex symmetric: em_fdfd_3d, 2D em_fdfd without Bloch phase, solid_mechanics) outside the cupy pool "
               "(refused when cuDSS's own estimate exceeds 80 % of the free device memory; no host SuperLU size "
               "rule); the search of a real pencil stays on the host, moving one vector per operator application; a "
               "probe solve turns on cuDSS refinement when its residual misses 1e-10. cudss_mixed: the equilibrated "
               "operator factorised in single precision (~10x faster factorisation on GPUs with slow double "
               "arithmetic, half the GPU memory, ~2x cheaper solves); the optics resonance and em_modes solves add "
               "one float64 residual step per solve (~3e-8), stop the search at ~1e-6 and re-evaluate each eigenvalue "
               "by its float64 Rayleigh quotient (~1e-14; with a Bloch phase full float64 refinement per solve "
               "instead); the solid_mechanics "
               f"pencils refine every solve to 1e-12. {_HOST_DIRECT_DOUBLE_NAMES}: the host MUMPS / Intel MKL "
               "PARDISO factor (rules: solvers notes) with the cudss equilibration, LDL^T where the scaled operator is "
               "(complex) symmetric, else LU; inertia counts of target / band searches from its LDL^T pivots (a "
               "counting SuperLU when pivots were perturbed; a Hermitian pencil as a real one of twice the rows)."
               f"{_HOST_FACTORIZATION_MIXED_HELP} Ignored by solid_mechanics_3d on brick meshes (no factor).",
          tip='Which direct solver the eigenvalue search uses for its repeated solves near the target.\n\n'
              '- Automatic: the direct solver on the processor. On the graphics card with nvmath-python installed, '
              'GPU cuDSS takes vibration and membrane modes on finite element meshes, 3D light resonances and '
              'waveguide modes on rectangular meshes; a model it refuses goes back to the processor. On the processor, '
              'Intel PARDISO (pydiso installed) or else MUMPS (python-mumps installed) takes most larger searches: 3D '
              f'ones from about {arpack_shift_invert.AUTO_EIGEN_MIN_UNKNOWNS["pardiso"][3, True]:,} unknowns, 2D ones '
              'from some ten thousand.\n'
              '- Direct solver on the processor (SuperLU): works everywhere, limited by computer memory.\n'
              '- GPU cuDSS: often much faster on large 3D models, limited by graphics card memory; needs '
              'nvmath-python.\n'
              '- GPU cuDSS, mixed precision (frequency-domain optics, mode solves on triangle meshes, vibration '
              'modes on finite element meshes): faster still and half the graphics card memory, with the same '
              'accuracy.\n'
              f'- {_GUI_HOST_LIBRARIES} on the processor: exact factorisation using every processor core, often '
              'faster than host SuperLU on large models; needs the optional python-mumps or pydiso package; Automatic '
              'picks one of them for larger models on the processor.'
              f'{_HOST_FACTORIZATION_MIXED_TIP}'),
    _pivoting_param('factorization', ('auto', 'superlu')),
    Param('block_size', 'int', 0, label='Vectors solved together', unit='1', min=0,
          help='Vectors the eigenvalue search solves for in one call of a double-precision SuperLU, MUMPS or PARDISO '
               'factor (block Krylov-Schur): a solve of b vectors reads the factor once, but the search then needs '
               'about 12 - 18 more vectors per vector added. 0 = automatic: from the eigenpairs wanted and the time of '
               'one more vector in a solve (the machine profile where measured): the cheaper of 1 and 2, more where '
               f'that promises a search {block_krylov.BLOCK_MIN_GAIN:g}x faster still. Several modes of one frequency '
               '(a symmetric or periodic model) are all found with any setting: a search of one vector at a time '
               f'looks for them with about {block_krylov.PROBE_APPLICATIONS:g} more solves at its end. '
               '1 = one at a time. n = that many. Mode solves of waveguides, cuDSS and mixed-precision '
               'factors always solve one at a time. The run summary names a block used (eigen_block_size).',
          tip='How many trial vectors the eigenvalue search sends through the direct solver at once. Several at once '
              'take much less time per vector, but the search needs more of them and more memory; the frequencies '
              'found are the same. 0 lets the program choose, 1 solves one at a time.'),
)


def _create_arpack(ctx, request):
    """ArpackShiftInvertSolver of the resolved values; a cuDSS factorization resolved from 'auto'
    (schema.auto_back_end_values marks it) falls back to host SuperLU when cuDSS refuses an operator (B1b); an 'auto'
    of the cpu backend decides by the size of its operator (hint_unknowns)."""
    values = request.values
    from_auto = bool(values.get(sparse_direct.AUTO_BACK_END_KEY))
    runtime = arpack_shift_invert.ArpackShiftInvertSolver(
        tolerance=values['tolerance'], subspace_size=values['subspace_size'],
        factorization=values['factorization'], label=lambda: f"{request.physics_name} {request.role} solver",
        fallback_factorization='superlu' if from_auto else None,
        mixed_min_unknowns=arpack_shift_invert.MIXED_EIGEN_MIN_UNKNOWNS,   # S5c: small cudss_mixed in double
        auto_by_size=bool(values.get(arpack_shift_invert.AUTO_BY_SIZE_KEY)), pivoting=values['pivoting'],
        block_size=values['block_size'], dimensions=values.get(sparse_direct.AUTO_DIMENSIONS_KEY, 2),
        device_arnoldi=request.backend == 'gpu')   # eigs: device Krylov-Schur around host solves too
    runtime.fallback_refusal = _superlu_fallback_refusal(ctx)
    return runtime


def _validate_arpack(vctx, values, path):
    return _pivoting_issues(values, 'factorization', path) + _eigen_package_issues(values, path)


def _eigen_package_issues(values, path):
    """A cuDSS factorization without nvmath-python: error (find_spec only: GUI-thread safe). cuDSS on the cpu is the
    backend_misfit, cudss_mixed outside the FDFD eigen roles the role's setting_choices, both reported at the physics.
    A host direct factorization (MUMPS / PARDISO) without its package: error."""
    from .cudss_factor import cudss_available
    factorization = values.get('factorization')
    if (factorization in host_direct.HOST_DIRECT_FACTORIZATIONS
            and not host_direct.host_direct_available(factorization)):
        return [Issue('error', path, host_direct.missing_text(factorization),
                      missing_package=host_direct.missing_package(factorization))]
    if factorization in arpack_shift_invert.CUDSS_FACTORIZATIONS and not cudss_available():
        return [Issue('error', path, f"factorization '{factorization}' needs nvmath-python with cuDSS, which is not "
                                     "installed: pip install nvmath-python[cu12] (or [cu13]), or use 'superlu'",
                      missing_package='nvmath-python')]
    return []

ARPACK_SHIFT_INVERT = SolverType(
    'arpack_shift_invert', 'Eigensolver near a target', roles=('eigen',), params=ARPACK_PARAMS,
    description='Eigenpairs nearest a target: a factorisation of the operator shifted to the target (see '
                'factorization) and a Krylov-Schur search in double precision that leaves no copy of a degenerate '
                'eigenvalue out, its basis on the host (gpu backend: on the device for complex problems). Used by '
                'em_modes (modes near the effective-index guess) and the frequency-domain EM types in an '
                'eigenfrequency study (resonances nearest the wavelength setting). solid_mechanics: symmetric '
                'shift-invert Lanczos on a real factor of K - sigma M; solid_mechanics_3d on bricks: '
                "Lanczos on K^-1 M at 0 without a factor, each K^-1 one PCG solve of its 'linear' solver.",
    summary='Finds the modes or resonances closest to a target value.',
    operators=('spd', 'complex_symmetric', 'general'), backends=('gpu', 'cpu'), precisions=('double',),
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH), create=_create_arpack, validate=_validate_arpack,
    memory_estimate=_empty_memory_estimate, backend_misfit=arpack_shift_invert.backend_misfit,
    time_estimate=arpack_shift_invert.time_estimate, unavailable_choices=_arpack_unavailable)


BLOCK_EIGEN_PARAMS = (
    Param('tolerance', 'float', block_eigen.DEFAULT_TOLERANCE, label='Residual tolerance', unit='1', min=0.0,
          help='Relative residual ||K x - lambda M x|| / (|lambda| ||M x||) every wanted eigenpair must reach; 0 = '
               f'the default {block_eigen.DEFAULT_TOLERANCE:g}. The eigenvalue error is about the square of it (a '
               'symmetric pencil), so 1e-8 gives frequencies to ~1e-15 unless two modes nearly coincide. Below ~1e-12 '
               'the float64 rounding floor of stiff 3D operators stops the iteration (a warning).',
          tip='How accurately the vibration modes are converged.'),
    Param('guard_vectors', 'int', 0, label='Guard vectors', min=0,
          help='Extra block rows searched beside the wanted eigenpairs (they speed up the convergence of the highest '
               f'wanted ones); 0 = max({block_eigen.MIN_GUARD_VECTORS}, {block_eigen.GUARD_FRACTION:g} x wanted). The '
               'solve holds 9 vectors of the system size per block row.',
          tip='Extra search vectors; 0 picks a suitable number. More can converge in fewer iterations but use more '
              'memory.'),
    Param('max_iterations', 'int', 0, label='Max iterations', min=0,
          help='Block iterations before the solve stops unconverged (a warning); 0 = '
               f'{block_eigen.DEFAULT_MAX_ITERATIONS} (not the linear CG limit: block iterations converge in far '
               'fewer).',
          tip='Upper limit of search iterations; 0 picks a suitable number.'),
    Param('precision', 'choice', 'mixed', label='Solver precision', choices=block_eigen.PRECISIONS,
          choice_labels=(('mixed', 'Mixed precision'), ('double', 'Double precision')),
          help='mixed: float32 blocks, products and preconditioner until the residual reaches '
               f'{block_eigen.SINGLE_PHASE_TOLERANCE:g} or stalls at the float32 rounding floor, then float64 from '
               'there to the tolerance (consumer GPUs run float32 products and the dense block products 32-64x '
               'faster than float64). double: float64 throughout. Both end at the same float64 accuracy.',
          tip='Number precision of the search.\n\n'
              '- Mixed precision: fast; the result is finished in double precision.\n'
              '- Double precision: slower on most graphics cards.'),
    Param('preconditioner', 'choice', 'multigrid', label='Preconditioner', choices=block_eigen.PRECONDITIONERS,
          choice_labels=(('multigrid', 'Multigrid'), ('jacobi', 'Block Jacobi')),
          help="multigrid: one V-cycle of the physics' multigrid per vector and iteration (solid_mechanics_3d: the "
               "geometric brick multigrid of its 'linear' solver, built for the eigen solve when that solver runs "
               'block Jacobi; a hierarchy that cannot be built falls back to block Jacobi with a warning): '
               'iterations nearly independent of the mesh size. jacobi: the 3 x 3 node block Jacobi of the linear '
               'solver (no hierarchy memory; iterations grow with the longest mesh axis).',
          tip='How each search step is accelerated.\n\n'
              '- Multigrid: few iterations on any mesh size.\n'
              '- Block Jacobi: no extra memory, many more iterations on fine meshes.'),
)


def _create_block_eigen(ctx, request):
    values = request.values
    solver = block_eigen.BlockEigenSolver(tolerance=values['tolerance'], guard_vectors=values['guard_vectors'],
                                          max_iterations=values['max_iterations'], precision=values['precision'],
                                          preconditioner=values['preconditioner'],
                                          label=lambda: f"{request.physics_name} {request.role} solver",
                                          backend=request.backend)
    solver.iteration_owner = (request.physics_name, request.role)
    return solver


BLOCK_EIGEN = SolverType(
    'block_eigen', 'Block eigensolver', roles=('eigen',), params=BLOCK_EIGEN_PARAMS, opt_in_roles=('eigen',),
    description='The lowest eigenpairs of a symmetric pencil without a factorisation: preconditioned block '
                'iterations (LOBPCG with soft locking) on the physics\' own matrix-free products and preconditioner, '
                'every vector of the search block in device memory (9 vectors of the system size per block row, '
                'nothing else of that size), dense block products on cuBLAS / BLAS; mixed precision (a float32 phase '
                'finished in float64) or double. Opt-in where a physics offers it: solid_mechanics_3d on brick '
                "(tensor) meshes, eigenfrequency study (the lowest modes; arpack_shift_invert's Lanczos there runs "
                'one inner PCG solve per step). Both backends.',
    summary='Finds the lowest vibration modes by an iterative search, without a direct solver: fast and '
            'memory-light on large 3D meshes.',
    operators=('spd',), backends=('gpu', 'cpu'), precisions=block_eigen.PRECISIONS, grids=(TENSOR_MESH,),
    create=_create_block_eigen, memory_estimate=_empty_memory_estimate, time_estimate=block_eigen.time_estimate)


EXPLICIT_KERNELS_PARAMS = (
    Param('precision', 'choice', 'single', label='Solver precision', choices=explicit_kernels.PRECISIONS,
          choice_labels=(('single', 'Single precision'), ('double', 'Double precision'),
                         ('half_storage', 'Half-precision storage')),
          help='single: float32 fields and arithmetic (every engine). double (em_fdtd_ez / em_fdtd_hz, laminar_flow, '
               'fluid_flow_3d, compressible_flow): float64 fields, coefficients and arithmetic, about 2x the memory of '
               'the stepped fields and 2x the time (more on graphics cards with slow float64). em_fdtd_ez / '
               'em_fdtd_hz: for long or high-Q '
               'ring-downs where float32 coefficient rounding (~1e-7 of the mode frequency) drifts the phase; '
               'materials, coupling slots, absorbed power, probe traces and DFT spectra stay float32 / complex64; '
               'refused with nonlinear_medium and gain_medium. compressible_flow: for weak sound in a gas, slow leaks '
               'and other small pressure differences, below ~2e-4 of the absolute pressure, which float32 rounding '
               'hides (read them as pressure_gauge: its setting reference_pressure). laminar_flow and fluid_flow_3d, '
               'two-phase flow (multiphase phase_field) included: for steady flows on many cells across a channel, '
               'where the rounding of every step adds up to a bias that grows as the cell count squared, and for very '
               'slow flows and long runs; refused with a turbulence model (its own error is far larger). The output '
               'fields and probes of every engine stay float32. half_storage '
               '(em_fdtd_3d, elastic_waves, transient laminar_flow): fp16 storage, float32 arithmetic, about half the '
               'field memory and up to ~1.5-2x faster; results carry a ~1e-3 relative noise floor (-60 dB): flux '
               'spectra with deep nulls, harmonic inversion / Q values and steady states are refused or '
               'unusable (validation says so), decaying tails below ~1e-7 of the peak flush to zero.',
          tip='Number precision of the time stepping.\n\n'
              '- Single precision: suits almost every model.\n'
              '- Double precision: about twice the memory and time. For long runs and sharp resonances of 2D light '
              'models, for weak sound and other small pressure differences in a compressible gas, and for slow or '
              'finely meshed laminar and two-phase flow.\n'
              '- Half-precision storage: fits about twice the cells in the same graphics memory and runs faster, '
              'with about three correct digits; for large 3D light, elastic wave or transient flow models.'),
    Param('spectrum_precision', 'choice', 'double', label='Spectrum precision',
          choices=explicit_kernels.SPECTRUM_PRECISIONS,
          choice_labels=(('double', 'Double precision'), ('mixed', 'Mixed precision, half the graphics memory')),
          help='How the running spectra (DFTs) of the em_fdtd_3d flux planes, flux boxes, far fields and mode '
               'monitors accumulate (other engines: double only; independent of precision). double: complex128 on '
               'the device, 64 B per plane cell and wavelength, summed every sample. mixed: each spectrum sums 64 '
               'samples in complex64 on the device, then that block is added into a complex128 total on the host and '
               'restarts from zero (gpu: an asynchronous copy into pinned memory, no host sync in the step loop): 32 '
               'B per plane cell and wavelength on the device, plus 64 B (totals) and 32 B (pinned copy) in host RAM. '
               'Its round-off is at most ~4e-6 (typically ~2e-7) of the sum of |sample| per spectrum, independent of '
               'the run length, vs ~1e-16 per sample for double: fluxes and mode powers agree with double to ~1e-5 '
               'of the gross power through the surface, also for near-cancelling net fluxes (a lossless box); a '
               'deep spectral null below ~1e-5 of the gross is not resolved. Extra cost: one block copy and host '
               'add per 64 samples (~5-25 % run time when the monitors are large against the grid). The DFT field '
               'layers (dft_plane) and harmonic FDTD stay complex64.',
          tip='How precisely the spectra of flux planes, flux boxes, far-field boxes and mode monitors are summed '
              '(3D light simulations only).\n\n'
              '- Double precision: suits every model.\n'
              '- Mixed precision, half the graphics memory: for monitors too large for the graphics card; about five '
              'correct digits of the power through the surface, at a small extra run time.'),
)


def _create_explicit_kernels(ctx, request):
    return explicit_kernels.StepperConfig(precision=request.values['precision'],
                                          spectrum_precision=request.values['spectrum_precision'])


EXPLICIT_KERNELS = SolverType(
    'explicit_kernels', 'Explicit time stepping', roles=('stepper',), params=EXPLICIT_KERNELS_PARAMS,
    description='The fused GPU kernels of an explicit time-stepping engine (em_fdtd_ez / em_fdtd_hz / em_fdtd_3d, '
                'elastic_waves, laminar_flow, fluid_flow_3d, compressible_flow); precision and spectrum_precision '
                '(em_fdtd_3d monitor spectra): see the settings. On the CPU backend the same steps run as '
                'numpy twins of the kernels, numba-compiled when numba is installed (OPEN_SOL_CPU_KERNELS=numpy keeps '
                'numpy); single or double there, several times slower than a GPU: small 2D models and tests.',
    summary='Time stepping on the graphics card (or the processor for small 2D light models), in single or double '
            'precision or with half-precision field storage.',
    operators=('spd', 'complex_symmetric', 'general'), backends=('gpu', 'cpu'),
    precisions=explicit_kernels.PRECISIONS, grids=(TENSOR_MESH,), create=_create_explicit_kernels,
    memory_estimate=_empty_memory_estimate, backend_misfit=explicit_kernels.backend_misfit,
    time_estimate=explicit_kernels.time_estimate,
    # mixed spectra: offered only by the stepper roles listing spectrum_precision in setting_choices (em_fdtd_3d)
    opt_in_settings={'spectrum_precision': explicit_kernels.SPECTRUM_PRECISIONS[1:]})

NEDELEC_KRYLOV_PARAMS = (
    Param('tolerance', 'float', 1e-8, label='Residual tolerance', unit='1', min=0.0, min_exclusive=True, max=0.1,
          tip='Each right-hand side stops when its residual falls this far below the right-hand side; 1e-8 gives '
              'scattering parameters to about 7 digits.',
          help='Relative residual ||b - A x|| / ||b|| of the equilibrated system per column (the true residual, '
               'checked after the last restart); max_iterations without reaching it is an error, never a silent '
               'partial solution.'),
    Param('max_iterations', 'int', 2000, label='Maximum iterations', unit='1', min=1,
          tip='Iteration limit per right-hand side; the solve stops with an error above it.',
          help='GMRES iterations per column (all restarts together); above it the driven solve raises.'),
    Param('restart', 'int', 60, label='GMRES restart', unit='1', min=2,
          tip='Search directions GMRES, the iterative solver, keeps before it starts over: more converge faster but '
              'cost memory (two field-sized vectors each).',
          help='GMRES(m) basis size: 2 m + 1 complex vectors of the unknowns are held (memory estimate).'),
    Param('smoothing_steps', 'int', 2, label='Smoothing steps', unit='1', min=1,
          tip='Smoothing passes before and after each correction on the coarse (linear-element) level.',
          help='Jacobi smoothing steps (absolute diagonal, each a minimal-residual step) before and after the '
               'degree-1 coarse correction per preconditioner application, plus one gradient-potential step on each '
               'side.'),
    Param('damping', 'float', 1.0, label='Smoother damping', unit='1', min=0.0, min_exclusive=True, max=2.0,
          tip='Scale of each smoothing pass; lower it if the iteration count grows on distorted meshes.',
          help='Every smoother / coarse step is damping x the residual-minimising complex step (1 = the minimum; '
               'values in (0, 2) still never enlarge the residual).'),
    Param('shift', 'float', 0.0, label='Preconditioner damping shift', unit='1', min=0.0, max=2.0,
          tip='Artificial loss added only to the helper system that speeds up the iterations (the solved system '
              'stays exact); 0 (off) suits most models; try 0.3 to 1 if the solver stalls on a model many '
              'wavelengths across.',
          help='Complex shift b of the shifted-Laplace preconditioner: the V-cycle (smoother, potential space, '
               'coarse factor) acts on A + j b k0^2 M while GMRES solves A. 0 = unshifted, the default: the coarse '
               'level is then the exact Galerkin operator (window linear elements, PML shell kept quadratic). A shift '
               'damps waves the linear-element window level misplaces; larger needs more iterations.'),
    Param('coarse_back_end', 'choice', 'auto', label='Coarse solver', choices=nedelec_krylov.COARSE_BACK_ENDS,
          choice_labels=(('auto', 'Automatic'), ('scipy_splu', 'Direct solver on the processor'),
                         ('cudss', 'GPU cuDSS'), ('cudss_mixed', 'GPU cuDSS, mixed precision'),
                         ('mumps', 'MUMPS on the processor'), ('pardiso', 'Intel PARDISO on the processor')),
          tip='Which direct solver handles the small, coarse (linear-element) version of the problem that speeds up '
              'the iterations.',
          help='sparse_direct back end of the degree-1 coarse factor: auto = cudss on the gpu backend with '
               'nvmath-python, else scipy_splu; the factor is refactorised in place per frequency where the back end '
               'keeps it (cuDSS, MUMPS / PARDISO).'),
)


def _create_nedelec_krylov(ctx, request):
    values = request.values
    solver = nedelec_krylov.NedelecKrylovSolver(
        tolerance=values['tolerance'], max_iterations=values['max_iterations'], restart=values['restart'],
        smoothing_steps=values['smoothing_steps'], damping=values['damping'], shift=values['shift'],
        coarse_back_end_choice=values['coarse_back_end'], backend=request.backend,
        label=lambda: f'{request.physics_name} {request.role} solver')
    solver.iteration_owner = (request.physics_name, request.role)
    return solver


def _validate_nedelec_krylov(vctx, values, path):
    """scipy (always: the coarse operator and host factors); a cuDSS coarse back end without nvmath-python, a host
    direct one without its package: errors."""
    if not sparse_direct.scipy_available():
        return [Issue('error', path, 'nedelec_krylov needs scipy (sparse products, the coarse factor): pip install '
                                     'scipy', missing_package='scipy')]
    choice = values.get('coarse_back_end')
    if choice in sparse_direct.CUDSS_BACK_ENDS:
        from .cudss_factor import cudss_available
        if not cudss_available():
            return [Issue('error', path, f"coarse_back_end '{choice}' needs nvmath-python with cuDSS: pip install "
                                         "nvmath-python[cu12] (or [cu13]), or use 'auto'",
                          missing_package='nvmath-python')]
    if choice in host_direct.HOST_DIRECT_BACK_ENDS and not host_direct.host_direct_available(choice):
        return [Issue('error', path, host_direct.missing_text(choice),
                      missing_package=host_direct.missing_package(choice))]
    return []


def _nedelec_krylov_misfit(values, backend) -> str:
    if backend == 'cpu' and values.get('coarse_back_end') in sparse_direct.CUDSS_BACK_ENDS:
        return f"coarse_back_end '{values['coarse_back_end']}' runs on the GPU only"
    return ''


NEDELEC_KRYLOV = SolverType(
    'nedelec_krylov', 'Iterative 3D wave solver (GMRES)', roles=('linear',), opt_in_roles=('linear',),
    params=NEDELEC_KRYLOV_PARAMS,
    description='GMRES(restart) with right preconditioning by a two-level p-multigrid for the driven degree-2 '
                '(quadratic) Nedelec systems of em_fdfd_3d on tetrahedra (opt-in linear role; Automatic stays '
                'sparse_direct): the Galerkin coarse operator P^T A P (degree 1 in the window, ports included; a '
                'PML shell kept at degree 2) factorised by coarse_back_end, hybrid Jacobi / gradient-potential '
                'smoothing on the equilibrated degree-2 residual, one preconditioner per frequency for every column. '
                'Factor memory is that of the linear window elements (~10 x fewer entries) plus the thin PML shell, '
                'so it runs where the direct degree-2 factor does not fit; each '
                'column iterates to tolerance (an error above max_iterations); iterations per column in the solve '
                'summary. Not for linear elements (use sparse_direct) or Bloch faces (refused).',
    summary='Iterative solver for large 3D frequency-domain wave models with quadratic elements: much less memory '
            'than the direct solver, a little slower per frequency.',
    operators=('complex_symmetric', 'general'), backends=('gpu', 'cpu'), precisions=('double',),
    grids=(TETRAHEDRON_MESH,), create=_create_nedelec_krylov, validate=_validate_nedelec_krylov,
    memory_estimate=_empty_memory_estimate, time_estimate=nedelec_krylov.time_estimate,
    backend_misfit=_nedelec_krylov_misfit, unavailable_choices=_nedelec_krylov_unavailable)


SOLVER_TYPES = (PCG, LINE_BLOCK, SPARSE_DIRECT, BANDED, ARPACK_SHIFT_INVERT, BLOCK_EIGEN, EXPLICIT_KERNELS,
                NEDELEC_KRYLOV)


def _selftest_cases():
    """The solver SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests import SOLVER_SELFTEST_CASES
    from .selftests_bloch_basis import BLOCH_BASIS_SELFTEST_CASES
    return (*SOLVER_SELFTEST_CASES, *BLOCH_BASIS_SELFTEST_CASES)


def register(registry):
    """Register every SolverType, then the solver selftest loader (CPU vs GPU parity, default precision)."""
    for solver_type in SOLVER_TYPES:
        registry.register_solver_type(solver_type)
    registry.register_selftests(_selftest_cases)
