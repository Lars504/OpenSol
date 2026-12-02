"""Solve methods (core.solve_method) of em_eme and em_eme_3d, built by their memory estimators from the same resolved
values as their items, and the run-time item labels of their recipes (definition.shared_time_estimate,
adjoint_time_estimate) the steps name. Pure Python (CPU, GUI-thread safe)."""
from dataclasses import replace

from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...solvers.solve_steps import shift_invert_steps
from ..em.mode_methods import repeated_text, wavelength_text

# run-time item labels of definition.shared_time_estimate / adjoint_time_estimate
EME_SOLVES_ITEM = 'EME solves (sections search, field reconstruction)'
SECTION_MODES_ITEM = 'section mode solves'
SECTION_CASCADE_ITEM = 'section cascade (partial cascades, amplitudes)'
INTERFACES_ITEM = 'interface S-matrices'
FIELD_RESOLVES_ITEM = 'field re-solves (beyond the mode cache)'
LENGTH_SWEEP_ITEM = 'length-sweep re-cascades'
LENGTH_SWEEP_LINKS_ITEM = 'length-sweep periodic links'
PERIODIC_LINK_ITEM = 'periodic link and Bloch modes'
ADJOINT_GRADIENTS_ITEM = 'cascade adjoint gradients'


def eme_method(*, axis, slices, section_text, n_modes, wavelengths, repeats, cache_bytes, stack=(), modes_cache,
               cascade, fields, adjoint=(), mode_solve=None, line_cells=0) -> SolveMethod:
    """SolveMethod of EMEBase._solve (sections, mode sets, interfaces, cascade, field reconstruction) along `axis` over
    `slices` one-cell slices: section_text = the cross-section of one section ('the line of 40 cells across it'),
    n_modes per section, the solved wavelengths [m], repeats = the sentence on what repeats it (optimization), the mode
    cache cap [bytes] and the labels the estimate books: the material stack, the mode-set cache, the cascade, the
    field reconstruction, the adjoint items (none: no adjoint_objective). 2D (mode_solve None): one line solve per
    section, line_cells across. 3D: mode_solve = dict of the 'eigen' shift-invert per section (factorization,
    unknowns, n_wanted, n_basis, basis_on_device, tolerance, operators, factor, applied, basis labels)."""
    cache = f'up to {cache_bytes / 2 ** 30:.3g} GiB'
    sections = MethodStep(
        'sections', 'Cut the device into sections',
        f'The window is {slices} cell slices long along {axis}. Neighbouring slices whose materials match the first '
        'slice of a section join it, so only the distinct sections are solved.' + (repeats or repeated_text(
            wavelengths)),
        creates=tuple(stack), work=(EME_SOLVES_ITEM,))
    steps = [sections]
    if mode_solve is None:
        steps.append(MethodStep(
            'modes', 'Find the modes of each section',
            f'For every new section, {section_text} is solved for its {n_modes} modes at {wavelength_text(wavelengths)}'
            f', the radiating ones included. Solved sections are kept for reuse ({cache}).',
            creates=tuple(modes_cache), work=(SECTION_MODES_ITEM,)))
    else:
        steps.append(MethodStep(
            'assemble', 'Turn each section into one matrix',
            f"For every new section, Maxwell's equations on {section_text} ({int(mode_solve['unknowns']):,} unknowns) "
            f'give one large, mostly empty matrix (about 9 entries per row) at {wavelength_text(wavelengths)}.',
            creates=tuple(HeldObject(label, until='iterate') for label in mode_solve['operators']),
            work=(SECTION_MODES_ITEM,)))
        factorise, iterate = shift_invert_steps(
            'eigen', mode_solve['factorization'], unknowns=mode_solve['unknowns'], symmetric=False,
            wanted=f'the {n_modes} modes with the highest effective index, the radiating ones included',
            n_wanted=mode_solve['n_wanted'], n_basis=mode_solve['n_basis'], lanczos=False,
            basis_on_device=mode_solve['basis_on_device'], krylov_schur=mode_solve['basis_on_device'],
            tolerance=mode_solve['tolerance'], factor=mode_solve['factor'], applied=mode_solve['applied'],
            basis=(mode_solve['basis'],), until='iterate')
        factorise = replace(factorise, title=factorise.title.replace('the matrix once', 'the matrix of each section'))
        start = ('Start from a random field' if len(wavelengths) == 1 else
                 'Start from the modes the section had at the last wavelength (a random field at the first)')
        iterate = replace(iterate, title=iterate.title.replace('the eigenvalues', 'the modes'),
                          text=iterate.text.replace('Start from a random field', start)
                          + f' The modes are kept for reuse ({cache}).',
                          terms=('shift_invert',) + iterate.terms,
                          creates=iterate.creates + tuple(HeldObject(label) for label in modes_cache))
        steps += [factorise, iterate]
    steps.append(MethodStep(
        'cascade', 'Match and chain the sections (Redheffer star products)',
        'At each interface the modes of both sides are matched: how much of each mode passes or reflects. These are '
        f'chained from end to end, which gives the amplitudes of the {n_modes} modes in every section and the port '
        'results.',
        terms=('scattering_matrix', 'star_product'), creates=tuple(cascade),
        work=(INTERFACES_ITEM, SECTION_CASCADE_ITEM),
        also_work=(LENGTH_SWEEP_ITEM, LENGTH_SWEEP_LINKS_ITEM, PERIODIC_LINK_ITEM)))
    steps.append(MethodStep(
        'fields', 'Write the fields back to the mesh',
        'From the amplitudes the field of every section is rebuilt on its cells, with the absorbed power: the result '
        'you plot. Sections no longer in memory are solved again for this.',
        creates=tuple(fields), also_work=(FIELD_RESOLVES_ITEM,)))
    if adjoint:
        steps.append(MethodStep(
            'adjoint', 'Sensitivity to the permittivity (adjoint)',
            'The objective is run backwards through the same chain of sections: how it changes with the permittivity '
            'of every cell, without new mode solves.',
            terms=('adjoint',), creates=tuple(adjoint), also_work=(ADJOINT_GRADIENTS_ITEM,)))
    across = (f'{int(line_cells)} cells across' if mode_solve is None
              else f"{int(mode_solve['unknowns']) // 2:,} cells across")
    set_up = (f'The window is cut along {axis} into {slices} slices of {across}; the field in each section is a sum of '
              f'its {n_modes} modes. Nothing is solved yet: the study finds the sections and their modes.')
    return SolveMethod(tuple(steps), set_up=set_up)
