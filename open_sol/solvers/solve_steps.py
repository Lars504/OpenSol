"""Solve-method steps of the solver jobs (core.solve_method.MethodStep), worded once for every physics: a memory
estimator puts them between its own steps (assembly before, fields after), so the same solver reads the same in every
solve flow. Pure Python (CPU, GUI-thread safe); core is imported inside the functions, as every solvers module does."""
from dataclasses import dataclass

from .direct_estimates import time_item_labels
from .host_direct import factor_label
from .sparse_direct import CUDSS_BACK_ENDS, MIXED_BACK_ENDS, RECYCLE_MAX_ITERATIONS, RECYCLE_RTOL


# teaching fields (core.solve_method docstring): the factorisation and its substitutions per kind
_FACTOR_EQUATIONS = {
    'LU': (r'\mathbf{A} = \mathbf{L}\,\mathbf{U}',
           r'\mathbf{L}\,\mathbf{y} = \mathbf{b}, \quad \mathbf{U}\,\mathbf{x} = \mathbf{y}', 'lu'),
    'LDL^T': (r'\mathbf{A} = \mathbf{L}\,\mathbf{D}\,\mathbf{L}^{T}',
              r'\mathbf{L}\,\mathbf{z} = \mathbf{b}, \quad \mathbf{D}\,\mathbf{y} = \mathbf{z}, \quad '
              r'\mathbf{L}^{T}\mathbf{x} = \mathbf{y}', 'ldlt'),
    'QR': (r'\mathbf{A} = \mathbf{Q}\,\mathbf{R}', r'\mathbf{R}\,\mathbf{x} = \mathbf{Q}^{T}\mathbf{b}', 'qr'),
    'Cholesky': (r'\mathbf{A} = \mathbf{L}\,\mathbf{L}^{T}',
                 r'\mathbf{L}\,\mathbf{y} = \mathbf{b}, \quad \mathbf{L}^{T}\mathbf{x} = \mathbf{y}', 'cholesky'),
}
_MATRIX_SYMBOL = (r'\mathbf{A}', 'the matrix of the model: one row and one column per unknown, mostly zeros')
_FACTOR_SYMBOLS = {
    'LU': ((r'\mathbf{L}, \mathbf{U}', 'triangular factors: L has zeros above its diagonal, U below'),),
    'LDL^T': ((r'\mathbf{L}', 'a triangular factor (zeros above its diagonal); its transpose is the upper one'),
              (r'\mathbf{D}', 'a diagonal matrix')),
    'QR': ((r'\mathbf{Q}', 'a matrix whose columns are at right angles: its transpose is its inverse'),
           (r'\mathbf{R}', 'a triangular factor (zeros below its diagonal)')),
    'Cholesky': ((r'\mathbf{L}', 'a triangular factor (zeros above its diagonal); its transpose is the upper one'),),
}
_SOLVE_SYMBOLS = ((r'\mathbf{b}', 'the right-hand side: the sources and the boundary values'),
                  (r'\mathbf{x}', 'the solution: every unknown'),
                  (r'\mathbf{y}', 'an intermediate result of the first substitution'))


def _factor_teaching(kind) -> tuple:
    """(factorise fields, solve fields) as MethodStep keyword arguments of a factorisation kind ('LU', 'LDL^T',
    'QR', 'Cholesky')."""
    factor_equation, solve_equation, diagram = _FACTOR_EQUATIONS[kind]
    return ({'equation': factor_equation, 'symbols': (_MATRIX_SYMBOL,) + _FACTOR_SYMBOLS[kind],
             'diagram': f'factorisation:kind={diagram}'},
            {'equation': solve_equation, 'symbols': _SOLVE_SYMBOLS})


def _held(labels, until) -> tuple:
    """HeldObjects of memory item labels held through step `until` ('' = beyond the last step); a HeldObject passes."""
    from ..core.solve_method import HeldObject
    return tuple(held if isinstance(held, HeldObject) else HeldObject(str(held), until=until) for held in labels)


def direct_solve_steps(role, back_end, *, symmetric, solution, factor=(), solve=(), factorised='once', until='',
                       factor_work=None, solve_work=None, keys=('factorise', 'solve')) -> tuple:
    """(factorise, solve) MethodSteps of a sparse direct solve by the solver job `role` on the resolved `back_end`
    (sparse_direct.BACK_ENDS, or an eigen factorization name): symmetric = an LDL^T where the library has one, solution
    = the sentence on what one solve gives the model ('One solve gives the temperature in every cell.'), factor / solve
    = the labels of the memory items the factorisation / one solve creates (held through step `until`), factorised =
    how often, completing 'Factorise the matrix ...' ('once', 'at every wavelength'). The run-time items are those of
    direct_estimates.time_estimate; a physics pricing the solve itself passes its own labels (factor_work / solve_work)."""
    from ..core.solve_method import MethodStep
    library = factor_label(back_end)
    on_device = back_end in CUDSS_BACK_ENDS or back_end == 'cusolver_qr'
    mixed = back_end in MIXED_BACK_ENDS
    if back_end == 'cusolver_qr':
        kind, term = 'QR', 'qr'
    elif symmetric and library != 'SuperLU':
        kind, term = 'LDL^T', 'ldlt'
    else:
        kind, term = 'LU', 'lu'
    labels = time_item_labels(back_end)
    where = 'on the graphics card' if on_device else 'on the processor'
    factor_teaching, solve_teaching = _factor_teaching(kind)
    factorise = MethodStep(
        keys[0], f'Factorise the matrix {factorised} ({kind}, {library})',
        f'The matrix is split into triangular factors {where}, so that every later solve is quick. The factors are '
        'the largest object of the solve.',
        role=role,
        terms=(term,) + (('nested_dissection',) if back_end in CUDSS_BACK_ENDS else ())
        + (('mixed_precision',) if mixed else ()),
        creates=_held(factor, until),
        work=(labels['factorisations'],) if factor_work is None else tuple(factor_work),
        also_work=labels['factor_extras'] if factor_work is None else (), **factor_teaching)
    solved = MethodStep(
        keys[1], 'Solve with the factors',
        str(solution) + (' Each solve is corrected with the double-precision matrix.' if mixed else ''),
        role=role, creates=_held(solve, until),
        work=(labels['solves'],) if solve_work is None else tuple(solve_work), **solve_teaching)
    return factorise, solved


def recycled_gmres_step(role, *, occasion, what='the matrix', key='recycle'):
    """MethodStep of a re-solve on a kept host factor (sparse_direct.recycled_gmres: a SuperLU, MUMPS or PARDISO factor
    of an earlier matrix, sparse_direct.HOST_FACTOR_BACK_ENDS; a cuDSS factor is refactorised instead) by the solver job
    `role`: when `what` changes while its wavelength / frequency stays (`occasion`: 'at every design iteration'),
    host GMRES preconditioned by the kept factors, which are refactorised only where it misses RECYCLE_RTOL within
    RECYCLE_MAX_ITERATIONS rounds. No run-time item of its own (the recipes price a factorisation per change, an
    upper bound)."""
    from ..core.solve_method import MethodStep
    return MethodStep(
        key, 'Re-solve after a matrix change (GMRES on the kept factors)',
        f'When {what} changes but the wavelength stays ({occasion}), it is rebuilt and solved by up to '
        f'{RECYCLE_MAX_ITERATIONS} GMRES rounds that use the kept factors of the earlier matrix as a guide; only when '
        f'those miss a remaining error of {RECYCLE_RTOL:g} of the sources is it factorised again.',
        role=role, terms=('gmres',),
        equation=(r"\tilde{\mathbf{A}}^{-1} \mathbf{A}' \mathbf{x} = \tilde{\mathbf{A}}^{-1} \mathbf{b}, \quad "
                  r"|\mathbf{b} - \mathbf{A}' \mathbf{x}| \le " + f'{RECYCLE_RTOL:g}' + r" \, |\mathbf{b}|"),
        symbols=((r"\mathbf{A}'", 'the rebuilt matrix with the new material values'),
                 (r'\tilde{\mathbf{A}}^{-1}', 'a solve with the kept factors of the earlier matrix: close to the new '
                                              'one, so a few rounds suffice'),
                 (r'\mathbf{x}, \mathbf{b}', 'the solution and the sources')),
        diagram=f'iteration:method=gmres,tol={RECYCLE_RTOL:g}')


# labels of a reduced sweep's run-time items (model.definition_helpers.reduced_sweep_time_items prices them)
REDUCED_BASIS_ITEM = 'reduced model basis and projections'
REDUCED_FIELDS_ITEM = 'reduced model fields (V y)'


def sweep_frequency_count(study) -> int:
    """Frequencies of a frequency_response study's resolved values (the list, else n_frequencies)."""
    listed = study.get('frequencies')
    return len(listed) if listed else int(study.get('n_frequencies') or 1)


def frequency_sweep_steps(role, back_end, *, study, solution, factor=(), solve=(), reduced=(), symmetric=True,
                          modes_role='', modes=(), modes_work=(), centre=None) -> tuple:
    """MethodSteps of a fem.harmonic frequency_response sweep (study = the study's resolved values) whose complex
    factorisations run on the solver job `role` (back_end, symmetric, factor / solve labels as direct_solve_steps;
    solution: what one direct solve gives the model): 'direct' = factorise and solve at every frequency; 'adaptive' =
    factorise and solve at the expansion frequencies, then the small model (reduced: its memory labels) and its
    evaluation; 'modal' = the mode search at the band centre [Hz] (job modes_role, '' = a private shift-invert; modes /
    modes_work: its memory and run-time labels), the static correction there, the small model and its evaluation."""
    from ..core.solve_method import MethodStep
    method = study.get('sweep_method', 'direct')
    if method == 'direct':
        return direct_solve_steps(role, back_end, symmetric=symmetric, solution=solution, factor=factor, solve=solve,
                                  factorised='at every frequency')
    count = sweep_frequency_count(study)
    if method == 'adaptive':
        moments = int(study.get('rom_moments', 4))
        found = direct_solve_steps(
            role, back_end, symmetric=symmetric, factor=factor, solve=solve, factorised='at a few frequencies',
            solution=f'Each factor gives the response at its frequency and {moments} derivatives of it with '
                     f'frequency: {moments + 1} fields.')
        built = ('The fields found so far are the basis: every response in the band is taken as a mix of them. More '
                 'frequencies are factorised (both ends and the middle first) where the small model is worst, until '
                 f"it is accurate to {float(study.get('rom_tolerance', 1e-6)):g} (at most "
                 f"{int(study.get('rom_max_points', 40))} frequencies).")
    else:
        modal_count = int(study.get('modal_count', 20))
        where = 'the band centre' if centre is None else f'{float(centre):.6g} Hz'
        search = MethodStep(
            'modes', f'Find the {modal_count} modes nearest the band centre (shift-invert, ARPACK)',
            f'The vibration modes of the model without damping nearest {where} are found: one factorisation '
            'there, then repeated solves with it. Modes living in the absorbing layers are dropped.',
            role=modes_role, terms=('eigenvector', 'shift_invert', 'arnoldi'), creates=_held(modes, 'modes'),
            work=tuple(modes_work), equation=r'\mathbf{K}\,\mathbf{x} = \omega^{2}\,\mathbf{M}\,\mathbf{x}',
            symbols=((r'\mathbf{K}', 'the stiffness matrix'), (r'\mathbf{M}', 'the mass matrix'),
                     (r'\mathbf{x}', 'the shape of a vibration mode'), (r'\omega', 'its angular frequency, 2π f')),
            diagram=f'eigen_spectrum:count={modal_count}')
        found = (search,) + direct_solve_steps(
            role, back_end, symmetric=symmetric, factor=factor, solve=solve, factorised=f'once, at {where}',
            solution='One solve per load there adds the part of the response the modes leave out.')
        built = ('The modes and that correction are the basis: every response in the band is taken as a mix of '
                 'them.')
    reduce = MethodStep('reduce', 'Build a small model of the sweep (reduced model)',
                        built + ' One more full solve, at the worst frequency, checks it.', terms=('reduced_model',),
                        creates=_held(reduced, ''), work=(REDUCED_BASIS_ITEM,),
                        equation=r'\mathbf{u}(\omega) \approx \mathbf{V}\,\mathbf{y}(\omega)',
                        symbols=((r'\mathbf{V}', 'the basis: the fields found so far, one per column'),
                                 (r'\mathbf{y}(\omega)', 'the few weights of the mix at the frequency ω')))
    evaluate = MethodStep('evaluate', 'Evaluate the small model at every frequency',
                          f'Each of the {count} frequencies is now a small dense solve, with no factorisation; fields '
                          'are formed only for the frequencies shown.', work=(REDUCED_FIELDS_ITEM,),
                          equation=r'(\mathbf{V}^{T}\mathbf{A}(\omega)\,\mathbf{V})\,\mathbf{y} = '
                                   r'\mathbf{V}^{T}\mathbf{b}(\omega)',
                          symbols=((r'\mathbf{A}(\omega)', 'the full matrix at the frequency ω'),
                                   (r'\mathbf{V}^{T}\mathbf{A}\mathbf{V}', 'the small matrix: as many rows as the '
                                                                        'basis has fields')))
    return found + (reduce, evaluate)


@dataclass(frozen=True)
class PencilNotation:
    """How shift_invert_steps writes its eigenproblem, so it reads like the physics' own steps around it: TeX of the
    two matrices (a, b; matrices: them in words), of the shift and of the eigenvalue (with their words), the
    eigen_spectrum diagram's symbols= choice and the sign of the shifted matrix: '-' factors a - shift b (eigenvalue
    = shift + 1 / theta), '+' factors a + shift b (eigenvalue = shift - 1 / theta: em fem_modes, whose pencil is
    a x = -beta^2 b x)."""
    a: str
    b: str
    matrices: str
    shift: str
    shift_text: str
    eigenvalue: str
    eigenvalue_text: str
    spectrum: str
    sign: str = '-'

    def __post_init__(self):
        if self.sign not in ('-', '+'):
            raise ValueError(f"PencilNotation sign must be '-' or '+', got {self.sign!r}")


GENERAL_PENCIL = PencilNotation(r'\mathbf{A}', r'\mathbf{B}', 'the two matrices of the eigenproblem A x = λ B x',
                                r'\sigma', 'the target: the eigenvalues nearest it are wanted', r'\lambda',
                                'the eigenvalue of the model it gives', 'sigma')
# vibrations: K u = ω² M u with the shift s, as mechanics and membrane write their pencil
STIFFNESS_MASS_PENCIL = PencilNotation(r'\mathbf{K}', r'\mathbf{M}', 'the stiffness and mass matrices',
                                       's', 'the shift: the modes nearest it are wanted', r'\omega^{2}',
                                       'the squared angular frequency of the mode it gives', 'stiffness_mass')


def shift_invert_steps(role, factorization, *, unknowns, symmetric, wanted, n_wanted, n_basis, lanczos,
                       basis_on_device=False, krylov_schur=False, tolerance=0.0, shifts=1, factor=(), applied=(),
                       basis=(), until='', keys=('factorise', 'iterate'), notation=GENERAL_PENCIL,
                       lowest=False, refined_once=False) -> tuple:
    """(factorise, iterate) MethodSteps of a shift-invert eigen search (arpack_shift_invert) by the solver job `role`
    on its `factorization`, worded as em's resonance_search_method: unknowns of the shifted matrix, symmetric = a real
    or Hermitian pencil (LDL^T where the library has one), wanted = what each round brings out ('the vibration modes
    near 2.5 MHz'), n_wanted eigenpairs on n_basis basis vectors; lanczos = eigsh (ARPACK's symmetric iteration), else
    eigs on the device Krylov-Schur (krylov_schur; basis_on_device) or host ARPACK; tolerance 0 = machine precision;
    shifts: one factorisation per target; factor / applied / basis = labels of the memory items of the factor, of one
    operator application and of the basis, held through step `until`; notation: how the equations write the pencil
    (PencilNotation); lowest: the shift is 0 and the lowest eigenvalues are wanted (the spectrum picture);
    refined_once: a mixed factor's solves take one refinement step each (eigenfrequency.MIXED_EIGS_REFINEMENTS: a
    polished search, whose eigenvalues are Rayleigh quotients of double precision) instead of refining to double
    accuracy (the mixed_precision gloss)."""
    from ..core.solve_method import MethodStep
    from .arpack_shift_invert import (APPLICATIONS_ITEM, CUDSS_FACTORIZATIONS, FACTORISATIONS_ITEM,
                                      LDLT_FACTORIZATIONS, MIXED_EIGEN_MIN_UNKNOWNS, MIXED_FACTORIZATIONS,
                                      PENCIL_SETUP_ITEM, PLAN_ITEM)
    library = factor_label(factorization)
    mixed = factorization in MIXED_FACTORIZATIONS and int(unknowns) >= MIXED_EIGEN_MIN_UNKNOWNS
    ldlt = symmetric and factorization in LDLT_FACTORIZATIONS
    on_device = factorization in CUDSS_FACTORIZATIONS
    where = 'on the graphics card' if on_device else 'on the processor'
    shifts = max(int(shifts), 1)
    pencil = notation.a + f' {notation.sign} ' + notation.shift + r'\,' + notation.b
    inverse_sign = '+' if notation.sign == '-' else '-'
    factorise = MethodStep(
        keys[0], f"Factorise the matrix {'once' if shifts == 1 else f'at each of the {shifts} targets'} "
                 f"({'LDL^T' if ldlt else 'LU'}, {library})",
        f'The matrix is split into triangular factors {where}, so that every later solve is quick. The factors are '
        'the largest object of the solve.'
        + (' Here each solve is corrected only once, not to double accuracy: the eigenvalues are recomputed in double '
           'precision from their fields instead.' if mixed and refined_once else ''),
        role=role, terms=('ldlt' if ldlt else 'lu',) + (('nested_dissection',) if on_device else ())
        + (('mixed_precision',) if mixed else ()),
        creates=_held(factor, until), work=(FACTORISATIONS_ITEM,), also_work=(PLAN_ITEM, PENCIL_SETUP_ITEM),
        equation=f'{pencil} = ' + (r'\mathbf{L}\,\mathbf{D}\,\mathbf{L}^{T}' if ldlt
                                   else r'\mathbf{L}\,\mathbf{U}'),
        symbols=((f'{notation.a}, {notation.b}', notation.matrices),
                 (notation.shift, notation.shift_text),
                 (r'\mathbf{L}, \mathbf{D}' if ldlt else r'\mathbf{L}, \mathbf{U}',
                  'its triangular (and diagonal) factors')),
        diagram=f"factorisation:kind={'ldlt' if ldlt else 'lu'}")
    if lanczos:
        method, term = 'Lanczos, ARPACK', 'lanczos'
    elif krylov_schur:
        method, term = 'Krylov-Schur', 'krylov_schur'
    else:
        method, term = 'Arnoldi, ARPACK', 'arnoldi'
    if float(tolerance) > 0.0:
        stops = (f'It stops when the {int(n_wanted)} candidates pass the residual test at the relative tolerance '
                 f'{float(tolerance):.3g}.')
    else:
        stops = f'It stops when the {int(n_wanted)} candidates pass the residual test at machine precision.'
    iterate = MethodStep(
        keys[1], f'Iterate towards the eigenvalues ({method})',
        f'Start from a random field and solve with the factors, again and again (one solve per round): each round '
        f"brings {wanted} out more clearly. Up to {int(n_basis)} fields are kept "
        f"{'on the graphics card' if basis_on_device else 'on the processor'} as the basis. " + stops,
        role=role, terms=(term,), creates=_held(tuple(applied) + tuple(basis), until), work=(APPLICATIONS_ITEM,),
        equation=(r'\mathbf{v}_{k+1} &= (' + pencil + r')^{-1}\,' + notation.b + r'\,\mathbf{v}_{k} \\ '
                  + notation.eigenvalue + r' &\approx ' + notation.shift + f' {inverse_sign} ' + r'\frac{1}{\theta}'),
        symbols=((r'\mathbf{v}_{k}', 'the latest field of the basis'),
                 (r'\mathbf{v}_{k+1}', 'the next one: one solve with the factors'),
                 (r'\theta', 'an eigenvalue of the small problem on the basis (largest first)'),
                 (notation.eigenvalue, notation.eigenvalue_text)),
        diagram=(f'eigen_spectrum:count={int(n_wanted)},symbols={notation.spectrum}'
                 + (',target=lowest' if lowest else '')))
    return factorise, iterate


def _prefixed(prefix, label) -> str:
    """A recipe label as a caller's labelled() estimate names it ('<prefix>: <label>'; no prefix: the label)."""
    return f'{prefix}: {label}' if prefix else str(label)


def pcg_solve_steps(role, values, *, unknowns, solution, setup=(), iterate=(), prepared='once', until='',
                    reference='rhs', prefix='', keys=('prepare', 'iterate')) -> tuple:
    """(prepare, iterate) MethodSteps of a pcg solve (solvers.pcg) by the solver job `role` with its resolved values
    (preconditioner, precision, tolerance) on `unknowns`: prepare = the preconditioner (and the mixed float32 copy) set
    up from the matrix, `prepared` completing 'Prepare the solver ...' ('once', 'for every new matrix'); iterate = the
    CG rounds to the tolerance relative to `reference` ('rhs': the sources, 'initial_residual': a time step's change);
    solution = what one solve gives the model; setup / iterate = labels of the memory items each creates (held through
    `until`); prefix: the caller's labelled() prefix of the recipe items."""
    from ..core.solve_method import MethodStep
    from .pcg import FLOAT32_TOLERANCE_FLOOR, ITERATIONS_ITEM, REFINEMENTS_ITEM, SETUP_BUILT, SETUP_ITEM, SOLVES_ITEM
    multigrid = values.get('preconditioner') == 'multigrid'
    geometric = values.get('preconditioner') == 'geometric_multigrid'
    precision = values.get('precision', 'double')
    mixed = precision == 'mixed'
    tolerance = float(values.get('tolerance') or 1e-8)
    if precision == 'single':
        tolerance = max(tolerance, FLOAT32_TOLERANCE_FLOOR)
    copy = ' A single-precision copy of the matrix is made for the rounds.' if mixed else ''
    if multigrid:
        prepare_text = (f'The {int(unknowns):,} unknowns are grouped into coarser and coarser copies of the problem '
                        '(the levels), on which the slow, smooth part of the error is removed cheaply.' + copy)
        # a small model solved once binds the Jacobi diagonal instead (pcg.MULTIGRID_MIN_UNKNOWNS): priced so
        setup_work, setup_also = (SETUP_BUILT['multigrid'],), (SETUP_BUILT['jacobi'],)
    elif geometric:
        prepare_text = (f'The {int(unknowns):,} cells are merged in pairs into coarser and coarser meshes (the '
                        'levels), on which the slow, smooth part of the error is removed cheaply.')
        setup_work, setup_also = (SETUP_BUILT['geometric_multigrid'],), ()
    else:
        prepare_text = ('The diagonal of the matrix is kept: it scales every unknown by its own coupling to its '
                        'neighbours.' + copy)
        setup_work, setup_also = (SETUP_BUILT['jacobi'],), ()
    name = 'multigrid' if multigrid else 'geometric multigrid' if geometric else 'Jacobi'
    preconditioner_term = 'multigrid' if multigrid else 'geometric_multigrid' if geometric else 'jacobi'
    prepare = MethodStep(
        keys[0], f'Prepare the solver {prepared} ({name})', prepare_text, role=role,
        terms=(preconditioner_term,) + (('mixed_precision_cg',) if mixed else ()), creates=_held(setup, until),
        **(_MULTIGRID_SETUP if multigrid else _GEOMETRIC_SETUP if geometric else _jacobi_setup(unknowns)),
        work=tuple(_prefixed(prefix, SETUP_ITEM.format(built=built)) for built in setup_work),
        also_work=tuple(_prefixed(prefix, SETUP_ITEM.format(built=built)) for built in setup_also))
    measured = 'of the sources' if reference == 'rhs' else "of the step's change"
    rounds = MethodStep(
        keys[1], f"Solve by iteration ({'mixed-precision CG' if mixed else 'conjugate gradients'})",
        f'Starting from the last result, each round improves all {int(unknowns):,} unknowns at once, until the '
        f'remaining error is {tolerance:.3g} {measured}. ' + str(solution),
        role=role, terms=('cg', preconditioner_term) + (('mixed_precision_cg',) if mixed else ()),
        creates=_held(iterate, until),
        work=tuple(_prefixed(prefix, label) for label in (ITERATIONS_ITEM, SOLVES_ITEM)
                   + ((REFINEMENTS_ITEM,) if mixed else ())),
        equation=(r'\mathbf{x}_{k+1} &= \mathbf{x}_k + \alpha_k\,\mathbf{p}_k \\ '
                  r'|\mathbf{b} - \mathbf{A}\,\mathbf{x}_k| &\le \varepsilon\,'
                  + (r'|\mathbf{b}|' if reference == 'rhs' else r'|\mathbf{b} - \mathbf{A}\,\mathbf{x}_0|')),
        symbols=((r'\mathbf{x}_k', 'every unknown after round k'),
                 (r'\mathbf{p}_k', 'the direction of round k: from the remaining error, after the preconditioner'),
                 (r'\alpha_k', 'the step length along it that lowers the error most'),
                 (r'\varepsilon', f'the tolerance, {tolerance:.3g}')),
        diagram=f"iteration:method={'multigrid' if multigrid or geometric else 'cg'},tol={tolerance:.3g}")
    return prepare, rounds


_MULTIGRID_SETUP = {
    'equation': r'\mathbf{A}_{c} = \mathbf{P}^{T}\mathbf{A}\,\mathbf{P}',
    'symbols': ((r'\mathbf{P}', 'how a coarse field spreads to the fine unknowns (groups of neighbours)'),
                (r'\mathbf{A}_{c}', 'the matrix of the coarser copy; repeated for every level')),
    'diagram': 'multigrid'}


_GEOMETRIC_SETUP = {
    'equation': r'\frac{1}{G_{c}} = \frac{h_{1}}{2} + \frac{1}{g} + \frac{h_{2}}{2}',
    'symbols': ((r'g', 'the conductance between two neighbouring cells, on the face of two merged pairs'),
                (r'h_{1}, h_{2}', 'the resistance between the two cells inside each pair'),
                (r'G_{c}', 'the conductance between the merged cells (paths side by side add up); repeated for every '
                           'level')),
    'diagram': 'multigrid'}


def _jacobi_setup(unknowns) -> dict:
    """Teaching fields of the Jacobi set-up on `unknowns` (the sparsity picture labelled with them)."""
    return {'equation': r'\mathbf{D} = \text{the diagonal of } \mathbf{A}',
            'symbols': ((r'\mathbf{A}', 'the matrix of the model: one row per unknown, mostly zeros'),
                        (r'\mathbf{D}', 'its diagonal entries (black in the picture): one number per unknown')),
            'diagram': f'sparsity:unknowns={max(int(unknowns), 1)}'}


def banded_solve_steps(role, *, unknowns, solution, factor=(), solve=(), factorised='once', until='', prefix='',
                       keys=('factorise', 'solve')) -> tuple:
    """(factorise, solve) MethodSteps of the banded host Cholesky (solvers.banded, 1D models) by the solver job `role`
    on `unknowns` along the line; arguments as direct_solve_steps (prefix: the caller's labelled() prefix)."""
    from ..core.solve_method import MethodStep
    from .banded import FACTORISATIONS_ITEM, SOLVES_ITEM
    factor_teaching, solve_teaching = _factor_teaching('Cholesky')
    factorise = MethodStep(
        keys[0], f'Factorise the matrix {factorised} (banded Cholesky)',
        f'The {int(unknowns):,} unknowns lie on one line, so the matrix has only a few diagonals: it is split into '
        'narrow triangular factors on the processor, which takes a moment.',
        role=role, terms=('banded_cholesky',), creates=_held(factor, until),
        work=(_prefixed(prefix, FACTORISATIONS_ITEM),), **factor_teaching)
    solved = MethodStep(keys[1], 'Solve with the factors', str(solution), role=role, creates=_held(solve, until),
                        work=(_prefixed(prefix, SOLVES_ITEM),), **solve_teaching)
    return factorise, solved


def dense_lu_solve_steps(role, values, *, unknowns, solution, factor=(), solve=(), factorised='once', until='',
                         keys=('factorise', 'solve')) -> tuple:
    """(factorise, solve) MethodSteps of the dense LU (solvers.dense_lu, boundary elements) by the solver job `role`
    with its resolved values on `unknowns` unknowns; the other arguments as direct_solve_steps."""
    from ..core.solve_method import MethodStep
    from .dense_lu import FACTORISATIONS_ITEM, SOLVES_ITEM
    mixed = values.get('precision', 'double') == 'mixed'
    factor_teaching, solve_teaching = _factor_teaching('LU')
    factor_teaching['symbols'] = ((r'\mathbf{A}', 'the full matrix: every pair of unknowns has an entry'),
                                  ) + _FACTOR_SYMBOLS['LU']
    factorise = MethodStep(
        keys[0], f"Factorise the matrix {factorised} (dense LU{', single precision' if mixed else ''})",
        f'The matrix of {int(unknowns):,} x {int(unknowns):,} complex numbers is split into two triangular factors, '
        + ('kept in single precision beside the matrix.' if mixed else 'which take its place in memory.'),
        role=role, terms=('lu',) + (('mixed_precision',) if mixed else ()), creates=_held(factor, until),
        work=(FACTORISATIONS_ITEM,), **factor_teaching)
    if mixed:   # GMRES on the residual, preconditioned by the single-precision factor
        solve_teaching = {
            'equation': (r'\mathbf{x} \leftarrow \mathbf{x} + \tilde{\mathbf{A}}^{-1}'
                         r'(\mathbf{b} - \mathbf{A}\mathbf{x})'),
            'symbols': _SOLVE_SYMBOLS[:2] + ((r'\tilde{\mathbf{A}}^{-1}', 'a solve with the single-precision factors'),
                                             (r'\mathbf{b} - \mathbf{A}\mathbf{x}',
                                              'the remaining error, computed in double precision'))}
    solved = MethodStep(
        keys[1], 'Solve with the factors' + (' and correct the result' if mixed else ''),
        str(solution) + (' It is corrected with the double-precision matrix in a few rounds (GMRES).' if mixed else ''),
        role=role, creates=_held(solve, until), work=(SOLVES_ITEM,), **solve_teaching)
    return factorise, solved


def line_block_solve_steps(role, *, shifts, unknowns, lines, line_cells, solution, operator=(), chunk=(), prefix='',
                           what='frequencies', until='', keys=('lines', 'shifts')) -> tuple:
    """(lines, shifts) MethodSteps of a line_block solve_shifted batch (solvers.line_block) by the solver job `role`:
    the operator cut into `lines` blocks of `line_cells` cells (operator: its memory labels), then `shifts` shifted
    solves (`what` they are: 'frequencies') in chunks of up to MAX_CHUNK_SHIFTS (chunk: one shift's memory labels);
    solution = what one shift gives the model; prefix: the caller's labelled() prefix of the recipe items."""
    from ..core.solve_method import MethodStep
    from .line_block import FACTORISATIONS_ITEM, MAX_CHUNK_SHIFTS, SWEEPS_ITEM
    cut = MethodStep(
        keys[0], 'Cut the matrix into lines (line-block)',
        f'The {int(unknowns):,} unknowns are taken line by line: {int(lines):,} lines of {int(line_cells):,} cells, '
        'each line one dense block coupled only to its two neighbour lines.',
        role=role, terms=('line_block',), creates=_held(operator, until),
        equation=(r'\mathbf{A}_{i,i-1}\mathbf{u}_{i-1} + \mathbf{A}_{i,i}\mathbf{u}_{i} + '
                  r'\mathbf{A}_{i,i+1}\mathbf{u}_{i+1} = \mathbf{b}_{i}'),
        symbols=((r'\mathbf{u}_{i}', f'the {int(line_cells):,} unknowns of line i'),
                 (r'\mathbf{A}_{i,i}', 'the dense block of line i'),
                 (r'\mathbf{A}_{i,i-1}, \mathbf{A}_{i,i+1}', 'its coupling to the two neighbour lines')))
    solved = MethodStep(
        keys[1], f'Solve all {int(shifts):,} {what} in batches (line-block)',
        'Per shift the blocks are factorised line after line and solved in two sweeps, then corrected against the '
        f'exact matrix; up to {MAX_CHUNK_SHIFTS} run together on the graphics card, as many as fit in its memory. '
        + str(solution),
        role=role, terms=('line_block',), creates=_held(chunk, until),
        work=(_prefixed(prefix, FACTORISATIONS_ITEM), _prefixed(prefix, SWEEPS_ITEM)),
        equation=r'\left(\mathbf{K} + \sum_{j} s_{m,j}\,\mathbf{T}_{j}\right)\mathbf{u}_{m} = \mathbf{b}',
        symbols=((r'\mathbf{K}', 'the part of the matrix that is the same for every shift'),
                 (r'\mathbf{T}_{j}, s_{m,j}', f'the parts that change with the shift m ({what}), and their '
                                               'weights')))
    return cut, solved


def nedelec_krylov_steps(role, values, *, backend, coarse_unknowns, columns, solution, symmetric=True, shell=False,
                         prepare=(), iterate=(), prepared='once', until='', keys=('prepare', 'iterate')) -> tuple:
    """(prepare, iterate) MethodSteps of a nedelec_krylov solve (solvers.nedelec_krylov) by the solver job `role` with
    its resolved values on the run `backend`: prepare = the degree-1 coarse problem of coarse_unknowns rows (shell: a
    PML shell kept at degree 2) factorised, `prepared` completing 'Factorise the linear-element problem ...'; iterate =
    flexible GMRES of each of `columns` right-hand sides; solution = what one solve gives the model; prepare / iterate
    = labels of the memory items each creates (held through `until`)."""
    from ..core.solve_method import MethodStep
    from .nedelec_krylov import ITERATIONS_ITEM, coarse_back_end
    back_end = coarse_back_end(values.get('coarse_back_end', 'auto'), backend)
    library = factor_label(back_end)
    ldlt = symmetric and library != 'SuperLU'
    labels = time_item_labels(back_end)
    on_device = back_end in CUDSS_BACK_ENDS
    kept = ', the absorbing shell kept quadratic' if shell else ''
    kind = 'LDL^T' if ldlt else 'LU'
    prepare_step = MethodStep(
        keys[0], f'Factorise the linear-element problem {prepared} (p-multigrid, {kind}, {library})',
        f'The same equations on linear elements, one number per edge ({int(coarse_unknowns):,} unknowns{kept}), are '
        f"factorised {'on the graphics card' if on_device else 'on the processor'}: a much smaller problem than the "
        'full one, which guides every round of the iteration.',
        role=role, terms=('p_multigrid', 'ldlt' if ldlt else 'lu') + (('nested_dissection',) if on_device else ())
        + (('mixed_precision',) if back_end in MIXED_BACK_ENDS else ()),
        creates=_held(prepare, until), work=(labels['factorisations'],), also_work=labels['factor_extras'],
        equation=(r'\mathbf{A}_{1} = \mathbf{L}\,\mathbf{D}\,\mathbf{L}^{T}' if ldlt
                  else r'\mathbf{A}_{1} = \mathbf{L}\,\mathbf{U}'),
        symbols=((r'\mathbf{A}_{1}', 'the matrix of the same equations on linear elements (one unknown per edge)'),),
        diagram=f"factorisation:kind={'ldlt' if ldlt else 'lu'}")
    count = int(columns)
    which = f'Each of the {count} right-hand sides is' if count > 1 else 'The right-hand side is'
    rounds = MethodStep(
        keys[1], 'Solve by iteration (flexible GMRES)',
        f'{which} solved in rounds: smooth the error, correct it with the factorised linear-element problem, smooth '
        f"again, until the remaining error is {float(values.get('tolerance', 1e-8)):.3g} of the sources. "
        + str(solution),
        role=role, terms=('flexible_gmres', 'p_multigrid'), creates=_held(iterate, until),
        work=(ITERATIONS_ITEM, labels['solves']),
        equation=(r'\mathbf{x} \leftarrow \mathbf{x} + \mathbf{P}\,\mathbf{A}_{1}^{-1}\,\mathbf{P}^{T}'
                  r'(\mathbf{b} - \mathbf{A}\,\mathbf{x})'),
        symbols=((r'\mathbf{A}', 'the full matrix (quadratic elements)'),
                 (r'\mathbf{P}', 'how a linear-element field becomes a quadratic one'),
                 (r'\mathbf{b} - \mathbf{A}\,\mathbf{x}', 'the remaining error (residual) of the latest result')),
        diagram=f"iteration:method=gmres,tol={float(values.get('tolerance', 1e-8)):.3g}")
    return prepare_step, rounds
