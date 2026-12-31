"""Solve methods (core.solve_method) of the cross-section mode and conical physics: em_modes on tensor and triangle
meshes (mode_analysis, frequency_domain) and em_fdfd_conical (driven solves, resonance search), built by their memory
estimators from the same resolved values as their items; the run-time item labels of their recipes. Pure Python (CPU,
GUI-thread safe)."""
from dataclasses import replace

from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...model.schema import solver_backend
from ...solvers.arpack_shift_invert import (APPLICATIONS_PER_BASIS_GUESS, MIXED_EIGEN_MIN_UNKNOWNS,
                                            MIXED_FACTORIZATIONS)
from ...solvers.line_block import FACTORISATIONS_ITEM as LINE_BLOCK_FACTORISATIONS_ITEM
from ...solvers.solve_steps import PencilNotation, direct_solve_steps, recycled_gmres_step, shift_invert_steps
from ...solvers.sparse_direct import HOST_FACTOR_BACK_ENDS
from ...solvers.wanted_pairs import JUDGED_APPLICATIONS_PER_BASIS
from .solve_methods_fdfd import DUAL_AREAS, curl_curl_formulation, symmetrized_factorise

# run-time item labels of the recipes (definition_modes, definition_conical) the solve methods name
MODE_ASSEMBLY_ITEM = 'cross-section assemblies'
FEM_MODE_ASSEMBLY_ITEM = 'FEM cross-section assemblies'
CONICAL_ASSEMBLY_ITEM = 'conical assembly'
FEM_CONICAL_ASSEMBLY_ITEM = 'FEM conical assembly'
DETACHED_FACTORISATIONS_ITEM = 'detached SuperLU factorisations'   # line_block em_modes: shg / bend overlap solves

# ---- teaching fields (TeX subset: core.solve_method module docstring) ------------------------------------------------
# cross_section_modes header (tensor: transverse H, Fallahkhair et al.) and fem_modes header (triangles: Nedelec E_t,
# Lagrange E_z); a change of either operator changes these texts.
MODE_EQUATION = (r'\mathbf{E}, \mathbf{H} &\propto e^{j (\omega t - \beta z)}, \qquad \frac{\partial}{\partial z} \to '
                 r'-j \beta \\ \nabla \times \mathbf{E} &= -j \omega \mu_{0} \mu \mathbf{H}, \qquad \nabla \times '
                 r'\mathbf{H} = j \omega \varepsilon_{0} \varepsilon \mathbf{E} \\ n_{\mathrm{eff}} &= '
                 r'\frac{\beta}{k_{0}}, \qquad k_{0} = \frac{\omega}{c_{0}}')
MODE_SYMBOLS = (
    (r'\beta', 'propagation constant of a mode along the guide [rad/m]: the unknown'),
    (r'n_{\mathrm{eff}}', 'effective index: how much slower than in vacuum the mode travels'),
    (r'\varepsilon, \mu', 'relative permittivity and permeability of the cross-section (complex with loss and in the '
                          'absorbing layers)'),
    (r'j', 'imaginary unit; the fields vary as e^(j omega t)'))
MODE_MATRIX = (r'A \mathbf{h} &= \beta^{2} B \mathbf{h}, \qquad \mathbf{h} = \eta_{0} \left( H_{x}, H_{y} \right), '
                r'\qquad B = \mathrm{diag}\left( \varepsilon_{yy}^{-1}, \varepsilon_{xx}^{-1} \right) \\ A_{xx} &= '
                r'k_{0}^{2} \mu_{xx} + D_{y}^{h} \varepsilon_{zz}^{-1} D_{y}^{e} + \varepsilon_{yy}^{-1} D_{x}^{e} '
                r'\mu_{zz}^{-1} D_{x}^{h} \mu_{xx} \quad \text{(three more blocks alike)}')
MODE_MATRIX_SYMBOLS = (
    (r'\mathbf{h}', 'H_x and H_y on the cell faces: two unknowns per cell'),
    (r'D^{h}, D^{e}', 'differences between neighbouring cells, forward and backward'),
    (r'\eta_{0}', 'impedance of vacuum, 377 Ohm (keeps E and H numbers alike)'))
_FEM_MODE_MATRIX = (r'\left( S - k_{0}^{2} T_{\varepsilon} \right) \mathbf{e}_{t} &= -\beta^{2} \left( T_{\nu} '
                    r'\mathbf{e}_{t} - G \, \mathbf{e}_{z} \right) \\ 0 &= -\beta^{2} \left( -G^{T} \mathbf{e}_{t} + '
                    r'\left( K_{\nu} - k_{0}^{2} M_{zz} \right) \mathbf{e}_{z} \right)')
_FEM_MODE_MATRIX_SYMBOLS = (
    (r'\mathbf{e}_{t}', 'beta times the field across the guide, one number per triangle edge'),
    (r'\mathbf{e}_{z}', 'j times the field along the guide, one number per node'),
    (r'S, T, K, M, G', 'integrals over the triangles of the curl, of the materials and of the gradients of the '
                       'element functions'),
    (r'\nu', '1 / mu'))
# how solve_steps.shift_invert_steps writes the mode search (its factorise and iterate equations): Yee
# (cross_section_modes) factors A - sigma B, beta^2 = sigma + 1 / theta; triangles (fem_modes, pencil A x = -beta^2 B x)
# factor A + sigma B, beta^2 = sigma - 1 / theta; sigma = (k0 n_guess)^2 (1 + a tiny offset) in both
_MODE_SHIFT_TEXT = ('the shift: beta^2 of the index guess, (k_0 n_guess)^2, the highest index of the materials unless '
                    'set; the modes with beta^2 nearest it are wanted')
MODE_PENCILS = {
    False: PencilNotation('A', 'B', 'the two matrices of the mode problem A h = beta^2 B h', r'\sigma',
                          _MODE_SHIFT_TEXT, r'\beta^{2}', 'the squared propagation constant of the mode it gives',
                          'sigma'),
    True: PencilNotation('A', 'B', 'the two matrices of the mode problem A x = -beta^2 B x', r'\sigma',
                         _MODE_SHIFT_TEXT, r'\beta^{2}', 'the squared propagation constant of the mode it gives',
                         'sigma', sign='+')}
_GROUP_EQUATION = (r'n_{g} &= c_{0} \frac{d \beta}{d \omega} \approx c_{0} \frac{\beta(\omega_{+}) - \beta(\omega_{-})}'
                   r'{\omega_{+} - \omega_{-}}')
# mode_dispersion's five-point stencil (beta2 shown; beta1 and beta3 alike) and the dispersion parameter
_DISPERSION_EQUATION = (r'\beta_{2} &= \frac{d^{2} \beta}{d \omega^{2}} \approx \frac{-\beta_{+2} + 16 \beta_{+1} - 30 '
                        r'\beta_{0} + 16 \beta_{-1} - \beta_{-2}}{12 \left( h \omega \right)^{2}} \\ D &= -\frac{2 \pi '
                        r'c_{0}}{\lambda^{2}} \beta_{2}')
_FEM_GROUP_EQUATION = (r"\frac{d \beta^{2}}{d \omega} &= -\frac{\mathbf{x}^{T} \left( A' + \beta^{2} B' \right) "
                       r"\mathbf{x}}{\mathbf{x}^{T} B \mathbf{x}}, \qquad n_{g} = \frac{c_{0}}{2 \beta} "
                       r"\frac{d \beta^{2}}{d \omega}, \qquad A' \approx \frac{A(\omega_{+}) - A(\omega_{-})}"
                       r"{\omega_{+} - \omega_{-}}")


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
                              line_block=None, detached=False, dispersion_step=None, judged=False) -> SolveMethod:
    """SolveMethod of em_modes' mode solves (cross_section_modes.solve_prepared_modes on tensor meshes, fem_modes.
    solve_fem_modes on triangles), mirroring their branches: unknowns (unknowns_text completes 'The field is ...'),
    stored entries per matrix row, the solved wavelengths [m], n_modes / mode_index / n_eff_guess (None: the highest
    index of the materials), eigenpairs wanted and the basis, the eigen node's subspace_size (0 = auto), the ARPACK
    tolerance of the main solves (0 = machine precision), the eigen factorization, symmetric (an LDL^T pencil),
    krylov_schur / basis_on_device (where the basis lives), and the labels
    the estimate books: assembled (assembly_work: its run-time labels), the factor, the basis, one application's
    vectors, the mode candidates and the shown fields. group_index: targeted solves at omega (1 +- group_step), full
    ones under line_block (triangles: assemblies only); real: a real own factor; line_block: (precision, operators per
    batch) of a 'shifted' line-block node (its factor labels in `factor`); detached: shg / bend overlap solves beside
    it; dispersion_step: the dispersion stencil's relative step h (None: off; it replaces the group-index step:
    searches at omega (1 + s h), s = +-1, +-2, full solves on triangles); judged: the search stops once the kept modes
    are accurate and complete (cross_section_modes.judged_mode_search)."""
    # factorisations per wavelength (cross_section_modes.mode_step_betas, as definition_modes._time_estimate prices
    # them): the main search, then per frequency step one targeted shift per tracked mode (an upper figure: close modes
    # share one) when group_targeted, else one full search; a line-block batch always runs the full searches;
    # triangles: the dispersion's full solves (the group index adds assemblies only)
    from .mode_dispersion import DISPERSION_STEP_MULTIPLES
    n_steps = len(DISPERSION_STEP_MULTIPLES) if dispersion_step is not None else 2 if group_index else 0
    per_wavelength, upper = 1, False
    if n_steps and not triangles:
        from .cross_section_modes import group_targeted
        per_basis = JUDGED_APPLICATIONS_PER_BASIS if judged else APPLICATIONS_PER_BASIS_GUESS
        if line_block is None and group_targeted(int(n_modes), per_basis * int(n_basis)):
            per_wavelength, upper = 1 + n_steps * int(n_modes), True
        else:
            per_wavelength = 1 + n_steps
    elif dispersion_step is not None:
        per_wavelength = 1 + n_steps
    wavelength = wavelength_text(wavelengths)
    polished = triangles and eigen_back_end(factorization, unknowns) in MIXED_FACTORIZATIONS and symmetric
    assemble = MethodStep(
        'assemble', 'Turn the equations into one matrix',
        f"Maxwell's equations for light travelling along z link each of the {int(unknowns):,} unknowns to its "
        f'neighbours: one large, mostly empty matrix (about {row_entries} entries per row), filled with the material '
        f'values at {wavelength}.' + repeated_text(wavelengths, 'It is built anew'),
        creates=_held(assembled, 'select'), work=tuple(assembly_work),
        equation=_FEM_MODE_MATRIX if triangles else MODE_MATRIX,
        symbols=_FEM_MODE_MATRIX_SYMBOLS if triangles else MODE_MATRIX_SYMBOLS)
    target = ('the highest refractive index of the materials' if n_eff_guess is None
              else f'the effective index guess {float(n_eff_guess):.6g}')
    factorise, iterate = shift_invert_steps(
        'eigen', factorization, unknowns=unknowns, symmetric=symmetric, wanted=f'the modes near {target}',
        n_wanted=n_wanted, n_basis=n_basis, lanczos=False, basis_on_device=basis_on_device,
        krylov_schur=krylov_schur or judged, tolerance=tolerance, judged=judged,
        shifts=len(wavelengths) * per_wavelength, factor=factor, applied=applied, basis=(basis,),
        until='select', notation=MODE_PENCILS[bool(triangles)], refined_once=polished)
    if per_wavelength > 1:
        factorise = replace(factorise, title=factorise.title.replace(
            f'at each of the {len(wavelengths) * per_wavelength} targets',
            ('up to ' if upper else '') + _how_often(len(wavelengths), per_wavelength)))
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
                        terms=('pml',) + (('rayleigh_quotient',) if polished else ()), creates=tuple(candidates),
                        equation=(r'n_{\mathrm{eff}} &= \frac{\beta}{k_{0}}, \qquad \frac{\sum_{\mathrm{layers}} '
                                  r'|\mathbf{F}|^{2}}{\sum |\mathbf{F}|^{2}} \le \frac{1}{2}'),
                        symbols=((r'n_{\mathrm{eff}}', 'effective index; the modes are ranked by its real part'),
                                 (r'|\mathbf{F}|^{2}', 'the mode field squared in each cell; a mode living mostly in '
                                                       'the absorbing layers is an artefact of the layers')),
                        diagram=f'mode_profile:modes={int(n_modes)}')
    steps = [assemble, factorise, iterate, select]
    if dispersion_step is not None:
        step_text = f'{float(dispersion_step):.2%} and {2.0 * float(dispersion_step):.2%}'
        steps.append(MethodStep(
            'dispersion', 'Find the group index and the dispersion',
            (f'The search repeats at frequencies {step_text} above and below, starting from the modes just found, and '
             'follows each mode by its overlap.' if triangles or line_block is not None else
             f'At frequencies {step_text} above and below, a short search centred on each mode finds it again (close '
             'modes share one), followed by its overlap; a mode lost there takes the full search.'
             if upper else
             f'The search repeats at frequencies {step_text} above and below, starting from the modes just found, and '
             'follows each mode by its overlap.')
            + ' The materials are evaluated anew at each frequency, so their own dispersion counts. Differences of '
              'the five propagation constants give the group index, the group-velocity dispersion beta_2 and beta_3.',
            equation=_DISPERSION_EQUATION,
            symbols=((r'\beta_{2}', 'group-velocity dispersion: how the travel time of a pulse changes with frequency, '
                                    'per metre of guide'),
                     (r'\beta_{s}', 'propagation constant of the mode at the frequency omega (1 + s h)'),
                     (r'\omega', 'the angular frequency of the solve'),
                     (r'h', f'the relative frequency step, {float(dispersion_step):g}'),
                     (r'D', 'the dispersion parameter fibre datasheets quote, in ps/(nm km); positive is anomalous'),
                     (r'c_{0}', 'the speed of light in vacuum'),
                     (r'\lambda', 'the vacuum wavelength'))))
    elif group_index:
        steps.append(MethodStep(
            'group', 'Find the group index',
            (f'The matrices are built again at frequencies {group_step:.1%} above and below; how they change gives '
             'the group index of each mode, without a new search.') if triangles else
            (f'The search repeats at frequencies {group_step:.1%} above and below, starting from the modes just found, '
             'and follows each mode by its overlap. The group index comes from how its effective index changes.')
            if line_block is not None else
            (f'At frequencies {group_step:.1%} above and below, a short search centred on each mode finds it again '
             '(close modes share one), followed by its overlap: one factorisation per centre, so up to '
             f'{per_wavelength - 1} more per wavelength. A mode lost there takes the full search. The group index '
             'comes from how its effective index changes.') if upper else
            (f'The search repeats at frequencies {group_step:.1%} above and below, starting from the modes just found '
             '(short searches centred on each mode would cost more here), and follows each mode by its overlap. The '
             'group index comes from how its effective index changes.'),
        equation=_FEM_GROUP_EQUATION if triangles else _GROUP_EQUATION,
        symbols=((r'n_{g}', 'group index: how much slower than light in vacuum a pulse travels in the mode'),
                 (r'\omega_{\pm}', f'the angular frequencies {group_step:.1%} above and below')) + (
                    ((r"A', B'", 'how the two matrices change with frequency, from their values at omega_+ and '
                                 'omega_-'),
                     (r'\mathbf{x}', 'the mode found at omega (used without complex conjugation)'))
                    if triangles else ())))
    steps.append(MethodStep(
        'fields', 'Write the fields back to the mesh',
        f'Mode {int(mode_index)} becomes the field on the mesh: the result you plot. Choosing another mode repeats '
        'only this step.', creates=tuple(shown)))
    resolved = (() if int(basis_setting) else
                (('eigen', 'subspace_size', f'{n_basis} vectors for the {n_wanted} eigenpairs asked for'),))
    set_up = (f'The field is {unknowns_text}: up to {int(unknowns):,} unknowns. No matrix is built yet: every solve '
              'of the study builds its own.')
    return SolveMethod(tuple(steps), resolved=resolved, set_up=set_up, equation=MODE_EQUATION, symbols=MODE_SYMBOLS,
                       diagram='mode_profile')


def resonance_search_sizes(context, n_resonances, unknowns, basis_per_wanted=0) -> tuple:
    """(n_wanted, n_basis) of memory_estimates._resonance_search (keep both alike): 2 n_resonances + 10 eigenpairs
    within 1 .. unknowns - 2, the eigen subspace_size basis, else basis_per_wanted x wanted, else scipy's; on the cpu
    backend the vectors of a search that solves several together, where that is more."""
    from ...model.definition_helpers import eigen_search_rows, eigen_subspace_size
    from ...solvers.arpack_shift_invert import arnoldi_basis_size
    n_wanted = max(min(2 * int(n_resonances) + 10, int(unknowns) - 2), 1)
    if solver_backend(context.spec) == 'cpu':
        return n_wanted, eigen_search_rows(context.solvers, n_wanted, int(unknowns), basis_per_wanted * n_wanted)
    return n_wanted, arnoldi_basis_size(n_wanted, int(unknowns), eigen_subspace_size(context.solvers),
                                        basis_per_wanted * n_wanted)


def conical_resonance_method(settings_values, context, *, unknowns, unknowns_text, row_entries, n_resonances,
                             tolerance_floor, general, assembly_work, factorization, n_wanted, n_basis, search,
                             assembled, factor, kept_vectors, shown=(), element_order=0) -> SolveMethod:
    """SolveMethod of em_fdfd_conical's eigen search (conical.solve_conical_resonances on tensor meshes,
    fem_conical.solve_fem_conical_resonances on triangles: eigenfrequency.solve_resonances on the squared Cayley map
    at the wavelength setting) through memory_estimates.resonance_search_method, the labels as the estimate books
    them; general: an LU (a Bloch phase); element_order: the triangles of fem_conical (0: Yee cells)."""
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
        kept_vectors=kept_vectors, shown=shown,
        formulation=_conical_formulation(settings_values['k_z'], True, element_order),
        symmetrizer='' if element_order else DUAL_AREAS)
    return replace(method, set_up=f"{method.set_up} The field varies along z as k_z = "
                                  f"{float(settings_values['k_z']):.6g} rad/m in every solve.")


def conical_driven_method(*, unknowns, row_entries, wavelengths, k_z, back_end, symmetric, assembled, assembly_work,
                          factor, solve, shown, occasion='') -> SolveMethod:
    """SolveMethod of em_fdfd_conical's driven solves (ConicalPhysics._solve on the 'linear' role): the assembly per
    wavelength, the factor (back_end as the recipe resolves it; symmetric: an LDL^T of D A, no Bloch phase), one solve
    per source set, the fields; the labels the estimate books for each. occasion: when the matrix changes at an
    unchanged wavelength (solve_methods_fdfd.rebuild_occasion; '' = never): a SuperLU / MUMPS / PARDISO factor is then
    kept as a GMRES preconditioner (ConicalPhysics._refresh_system), a cuDSS one refactorised."""
    recycled = bool(occasion) and back_end in HOST_FACTOR_BACK_ENDS
    wavelength = wavelength_text(wavelengths)
    formulation = _conical_formulation(k_z, False, 0)
    assemble = MethodStep(
        'assemble', 'Turn the equations into one matrix',
        f"Maxwell's equations at k_z = {float(k_z):.6g} rad/m link each of the {int(unknowns):,} unknowns (E_x, E_y, "
        f'E_z) to its neighbours: one large, mostly empty matrix (about {row_entries} entries per row), filled with '
        f'the material values at {wavelength}.' + repeated_text(wavelengths, 'It is built anew'),
        terms=('curl_curl',), creates=tuple(assembled), work=tuple(assembly_work), equation=formulation.matrix,
        symbols=formulation.matrix_symbols, diagram=formulation.matrix_diagram)
    factorise, solved = direct_solve_steps(
        'linear', back_end, symmetric=symmetric,
        solution='One solve gives the electric field of the sources in every cell.', factor=factor, solve=solve,
        factorised=(_how_often(len(wavelengths), 1) + (', later only where GMRES on it falls short' if recycled
                                                        else f', again {occasion}' if occasion else '')))
    fields = MethodStep('fields', 'Write the fields back to the mesh',
                        'The solution becomes the six field components at the cell centres, with the absorbed power '
                        'and the monitors: the result you plot.', creates=tuple(shown), equation=formulation.fields,
                        symbols=formulation.fields_symbols)
    set_up = (f'The electric field is three numbers per cell (E_x, E_y, E_z): {int(unknowns):,} unknowns. No matrix '
              'is built yet: that is the first step of the study.')
    steps = (assemble, symmetrized_factorise(factorise, DUAL_AREAS), solved)
    if recycled:
        steps += (recycled_gmres_step('linear', occasion=occasion),)
    return SolveMethod(steps + (fields,), set_up=set_up,
                       equation=formulation.equation,
                       symbols=formulation.symbols, diagram=formulation.diagram)


# fem_conical header: K(k_z), M on the Nedelec (E_x, E_y) and Lagrange w = -j E_z spaces
_FEM_CONICAL_MATRIX = (r'K &= \int \left( \nu_{zz} \left( \frac{\partial E_{y}}{\partial x} - \frac{\partial E_{x}}'
                       r'{\partial y} \right)^{2} + \mathbf{G} \cdot \nu_{t} \mathbf{G} \right) dA, \qquad '
                       r'\mathbf{G} = \nabla w + k_{z} \mathbf{e} \\ M &= \int \left( \mathbf{e} \cdot \varepsilon_{t} '
                       r'\mathbf{e} + \varepsilon_{zz} w^{2} \right) dA, \qquad K \mathbf{x} = k^{2} M \mathbf{x}')
_FEM_CONICAL_SYMBOLS = (
    (r'\mathbf{e}', '(E_x, E_y): numbers on the triangle edges (and inside the triangles when quadratic)'),
    (r'w', '-j E_z: numbers on the nodes'),
    (r'\nu', '1 / mu; the squares are written for real fields, the code multiplies trial and test functions without '
             'complex conjugation'),
    (r'k', 'the unknown complex wavenumber of a resonance'))


def _conical_formulation(k_z, eigen, element_order):
    """curl_curl_formulation of em_fdfd_conical at k_z [rad/m]; element_order 1 / 2: the fem_conical matrix (its
    header) on triangles of that degree, 0: Yee cells."""
    formulation = curl_curl_formulation(eigen=eigen, k_z=float(k_z))
    if not element_order:
        return formulation
    if element_order not in (1, 2):
        raise ValueError(f'conical element_order {element_order!r}: 0 (Yee cells), 1 or 2')
    diagram = f'fem_p{int(element_order)}'
    return replace(formulation, matrix=_FEM_CONICAL_MATRIX, matrix_symbols=_FEM_CONICAL_SYMBOLS,
                   matrix_diagram=diagram, diagram=diagram)
