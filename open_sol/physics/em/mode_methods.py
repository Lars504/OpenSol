"""Solve methods (core.solve_method) of the cross-section mode and conical physics: em_modes on tensor and triangle
meshes (mode_analysis, frequency_domain) and em_fdfd_conical (driven solves, resonance search), built by their memory
estimators from the same resolved values as their items; the run-time item labels of their recipes. Pure Python (CPU,
GUI-thread safe)."""
from dataclasses import replace

from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...solvers.arpack_shift_invert import MIXED_EIGEN_MIN_UNKNOWNS, MIXED_FACTORIZATIONS
from ...solvers.line_block import FACTORISATIONS_ITEM as LINE_BLOCK_FACTORISATIONS_ITEM
from ...solvers.solve_steps import direct_solve_steps, shift_invert_steps

# run-time item labels of the recipes (definition_modes, definition_conical) the solve methods name
MODE_ASSEMBLY_ITEM = 'cross-section assemblies'
FEM_MODE_ASSEMBLY_ITEM = 'FEM cross-section assemblies'
CONICAL_ASSEMBLY_ITEM = 'conical assembly'
FEM_CONICAL_ASSEMBLY_ITEM = 'FEM conical assembly'
DETACHED_FACTORISATIONS_ITEM = 'detached SuperLU factorisations'   # line_block em_modes: shg / bend overlap solves


def study_wavelengths(settings_values, context) -> tuple:
    """Vacuum wavelengths [m] the study solves in order: a frequency_domain study's own list, else the wavelength
    setting (also when the study's list does not resolve: validate reports it)."""
    from .definition_common import FREQUENCY_DOMAIN_STUDY, _study_wavelengths
    if context.spec.study.type == FREQUENCY_DOMAIN_STUDY:
        try:
            wavelengths = tuple(float(value) for value in _study_wavelengths(context.spec, context.parameters,
                                                                              context.registry))
        except (KeyError, ValueError, TypeError):
            wavelengths = ()
        if wavelengths:
            return wavelengths
    return (float(settings_values['wavelength']),)


def wavelength_text(wavelengths) -> str:
    """'1550 nm' of one wavelength, '1500 nm (first of 11)' of a list."""
    first = f'{float(wavelengths[0]) * 1e9:.6g} nm'
    return first if len(wavelengths) == 1 else f'{first} (first of {len(wavelengths)})'


def repeated_text(wavelengths, what='Every step repeats') -> str:
    """' Every step repeats at each of the 11 wavelengths.' of a list, '' of one wavelength."""
    return f' {what} at each of the {len(wavelengths)} wavelengths.' if len(wavelengths) > 1 else ''


def eigen_back_end(factorization, unknowns) -> str:
    """Factorization an eigen runtime really runs on `unknowns` rows: a _mixed request below MIXED_EIGEN_MIN_UNKNOWNS
    factors in double (ArpackShiftInvertSolver.factorization_for)."""
    if factorization in MIXED_FACTORIZATIONS and int(unknowns) < MIXED_EIGEN_MIN_UNKNOWNS:
        return factorization.removesuffix('_mixed')
    return factorization


def _held(labels, until) -> tuple:
    """HeldObjects of labels held through step `until`; a HeldObject passes unchanged."""
    return tuple(held if isinstance(held, HeldObject) else HeldObject(str(held), until=until) for held in labels)


def _how_often(n_wavelengths, per_wavelength) -> str:
    """Completion of 'Factorise the matrix ...' for per_wavelength factorisations at each of n_wavelengths."""
    if n_wavelengths == 1:
        return 'once' if per_wavelength == 1 else f'{per_wavelength} times'
    return 'at every wavelength' if per_wavelength == 1 else f'{per_wavelength} times per wavelength'


def cross_section_mode_method(*, unknowns, unknowns_text, row_entries, wavelengths, n_modes, mode_index, n_wanted,
                              n_basis, basis_setting, tolerance, n_eff_guess, factorization, symmetric, krylov_schur,
                              basis_on_device, assembled, assembly_work, factor, basis, applied=(), candidates=(),
                              shown=(), group_index=False, group_step=0.0, real=False, triangles=False,
                              line_block=None, detached=False) -> SolveMethod:
    """SolveMethod of em_modes' mode solves (cross_section_modes.solve_prepared_modes on tensor meshes, fem_modes.
    solve_fem_modes on triangles), mirroring their branches: unknowns (unknowns_text completes 'The field is ...'),
    stored entries per matrix row, the solved wavelengths [m], n_modes / mode_index / n_eff_guess (None: the highest
    index of the materials), eigenpairs wanted and the basis, the eigen node's subspace_size (0 = auto), the ARPACK
    tolerance of the main solves (0 = machine precision), the eigen factorization, symmetric (an LDL^T pencil),
    krylov_schur / basis_on_device (where the basis lives), and the labels
    the estimate books: assembled (assembly_work: its run-time labels), the factor, the basis, one application's
    vectors, the mode candidates and the shown fields. group_index: targeted solves at omega (1 +- group_step), full
    ones under line_block (triangles: assemblies only); real: a real own factor; line_block: (precision, operators per
    batch) of a 'shifted' line-block node (its factor labels in `factor`); detached: shg / bend overlap solves beside it."""
    per_wavelength = 3 if group_index and not triangles else 1
    wavelength = wavelength_text(wavelengths)
    polished = triangles and eigen_back_end(factorization, unknowns) in MIXED_FACTORIZATIONS and symmetric
    assemble = MethodStep(
        'assemble', 'Turn the equations into one matrix',
        f"Maxwell's equations for light travelling along z link each of the {int(unknowns):,} unknowns to its "
        f'neighbours: one large, mostly empty matrix (about {row_entries} entries per row), filled with the material '
        f'values at {wavelength}.' + repeated_text(wavelengths, 'It is built anew'),
        creates=_held(assembled, 'select'), work=tuple(assembly_work))
    target = ('the highest refractive index of the materials' if n_eff_guess is None
              else f'the effective index guess {float(n_eff_guess):.6g}')
    factorise, iterate = shift_invert_steps(
        'eigen', factorization, unknowns=unknowns, symmetric=symmetric, wanted=f'the modes near {target}',
        n_wanted=n_wanted, n_basis=n_basis, lanczos=False, basis_on_device=basis_on_device,
        krylov_schur=krylov_schur, tolerance=tolerance, shifts=len(wavelengths) * per_wavelength, factor=factor,
        applied=applied, basis=(basis,), until='select')
    iterate = replace(iterate, title=iterate.title.replace('the eigenvalues', 'the modes'),
                      terms=('shift_invert',) + iterate.terms)
    if not triangles and len(wavelengths) > 1:   # ModePhysics._solve_once: the last solve's modes start the next
        iterate = replace(iterate, text=iterate.text.replace(
            'Start from a random field', 'Start from the modes of the last wavelength (a random field at the first)'))
    if line_block is not None:   # a 'shifted' line-block batch factors the operators; the eigen job only iterates
        precision, n_operators = line_block
        factorise = MethodStep(
            'factorise', 'Factorise the matrices of the next solves together (line blocks)',
            f'The matrices of up to {n_operators} solves are factorised in one batch on the graphics card '
            f'({precision} precision), as many as the free memory holds; the factors stay until those solves are '
            'done.',
            role='shifted', terms=('line_block',), creates=_held(factor, 'select'),
            work=(LINE_BLOCK_FACTORISATIONS_ITEM,), also_work=(DETACHED_FACTORISATIONS_ITEM,) if detached else ())
    elif real:
        factorise = replace(factorise, text=factorise.text + ' Without loss or absorbing layers the matrix is real, '
                                                             'which halves the factors.')
    kept = ('Candidates with more than half of their field in the absorbing layers are dropped'
            + (', as are the spurious solutions at zero effective index' if triangles else '')
            + f'. The {n_modes} with the highest effective index are kept, with all six field components.')
    select = MethodStep('select', 'Keep the guided modes',
                        ('Each effective index is recomputed accurately from its field. ' if polished else '') + kept,
                        terms=('pml',) + (('rayleigh_quotient',) if polished else ()), creates=tuple(candidates))
    steps = [assemble, factorise, iterate, select]
    if group_index:
        steps.append(MethodStep(
            'group', 'Find the group index',
            (f'The matrices are built again at frequencies {group_step:.1%} above and below; how they change gives '
             'the group index of each mode, without a new search.') if triangles else
            (f'The search repeats at frequencies {group_step:.1%} above and below, starting from the modes just found, '
             'and follows each mode by its overlap. The group index comes from how its effective index changes.')
            if line_block is not None else
            (f'At frequencies {group_step:.1%} above and below, a short search centred on each mode finds it again '
             '(close modes share one), followed by its overlap; a mode lost there, or a main search cheaper than '
             'these, takes the full search. The group index comes from how its effective index changes.')))
    steps.append(MethodStep(
        'fields', 'Write the fields back to the mesh',
        f'Mode {int(mode_index)} becomes the field on the mesh: the result you plot. Choosing another mode repeats '
        'only this step.', creates=tuple(shown)))
    resolved = (() if int(basis_setting) else
                (('eigen', 'subspace_size', f'{n_basis} vectors for the {n_wanted} eigenpairs asked for'),))
    set_up = (f'The field is {unknowns_text}: up to {int(unknowns):,} unknowns. No matrix is built yet: every solve '
              'of the study builds its own.')
    return SolveMethod(tuple(steps), resolved=resolved, set_up=set_up)


def resonance_search_sizes(context, n_resonances, unknowns, basis_per_wanted=0) -> tuple:
    """(n_wanted, n_basis) of memory_estimates._resonance_search (keep both alike): 2 n_resonances + 10 eigenpairs
    within 1 .. unknowns - 2, the eigen subspace_size basis, else basis_per_wanted x wanted, else scipy's."""
    from ...model.definition_helpers import eigen_subspace_size
    from ...solvers.arpack_shift_invert import arnoldi_basis_size
    n_wanted = max(min(2 * int(n_resonances) + 10, int(unknowns) - 2), 1)
    return n_wanted, arnoldi_basis_size(n_wanted, int(unknowns), eigen_subspace_size(context.solvers),
                                        basis_per_wanted * n_wanted)


def conical_resonance_method(settings_values, context, *, unknowns, unknowns_text, row_entries, n_resonances,
                             tolerance_floor, general, assembly_work, factorization, n_wanted, n_basis, search,
                             assembled, factor, kept_vectors, shown=()) -> SolveMethod:
    """SolveMethod of em_fdfd_conical's eigen search (conical.solve_conical_resonances on tensor meshes,
    fem_conical.solve_fem_conical_resonances on triangles: eigenfrequency.solve_resonances on the squared Cayley map
    at the wavelength setting) through memory_estimates.resonance_search_method, the labels as the estimate books
    them; general: an LU (a Bloch phase)."""
    from ...model.definition_helpers import eigen_subspace_size
    from .memory_estimates import resonance_search_method   # memory_estimates imports this module
    eigen = (context.solvers or {}).get('eigen')
    method = resonance_search_method(
        unknowns=unknowns, unknowns_text=unknowns_text, row_entries=row_entries,
        target_wavelength=settings_values['wavelength'], n_resonances=n_resonances, n_wanted=n_wanted,
        n_basis=n_basis, basis_setting=eigen_subspace_size(context.solvers),
        tolerance_setting=0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0)),
        tolerance_floor=tolerance_floor, factorization=factorization, general=general, spectral_map='squared_cayley',
        search=search, assembled=assembled, assembly_work=assembly_work, factor=factor, applied=(),
        kept_vectors=kept_vectors, shown=shown)
    return replace(method, set_up=f"{method.set_up} The field varies along z as k_z = "
                                  f"{float(settings_values['k_z']):.6g} rad/m in every solve.")


def conical_driven_method(*, unknowns, row_entries, wavelengths, k_z, back_end, symmetric, assembled, assembly_work,
                          factor, solve, shown) -> SolveMethod:
    """SolveMethod of em_fdfd_conical's driven solves (ConicalPhysics._solve on the 'linear' role): the assembly per
    wavelength, the factor (back_end as the recipe resolves it; symmetric: an LDL^T of D A, no Bloch phase), one solve
    per source set, the fields; the labels the estimate books for each."""
    wavelength = wavelength_text(wavelengths)
    assemble = MethodStep(
        'assemble', 'Turn the equations into one matrix',
        f"Maxwell's equations at k_z = {float(k_z):.6g} rad/m link each of the {int(unknowns):,} unknowns (E_x, E_y, "
        f'E_z) to its neighbours: one large, mostly empty matrix (about {row_entries} entries per row), filled with '
        f'the material values at {wavelength}.' + repeated_text(wavelengths, 'It is built anew'),
        terms=('curl_curl',), creates=tuple(assembled), work=tuple(assembly_work))
    factorise, solved = direct_solve_steps(
        'linear', back_end, symmetric=symmetric,
        solution='One solve gives the electric field of the sources in every cell.', factor=factor, solve=solve,
        factorised=_how_often(len(wavelengths), 1))
    fields = MethodStep('fields', 'Write the fields back to the mesh',
                        'The solution becomes the six field components at the cell centres, with the absorbed power '
                        'and the monitors: the result you plot.', creates=tuple(shown))
    set_up = (f'The electric field is three numbers per cell (E_x, E_y, E_z): {int(unknowns):,} unknowns. No matrix '
              'is built yet: that is the first step of the study.')
    return SolveMethod((assemble, factorise, solved, fields), set_up=set_up)
