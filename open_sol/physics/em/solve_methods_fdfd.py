"""Solve methods (core.solve_method) of the 2D frequency-domain EM physics: the driven FDFD solve on tensor grids and
triangles, the body-of-revolution driven solve and the multipole terms of the sphere, built by their memory estimators
over the labels of the items they book; the run-time item labels their recipes share. Pure Python (GUI-thread safe)."""
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...model.schema import OPTIMIZATION_STUDY, TIME_DEPENDENT_STUDY
from ...solvers.solve_steps import direct_solve_steps
from .definition_common import FREQUENCY_DOMAIN_STUDY

# run-time item labels of the recipes the steps name (definition_fdfd, definition_bor, definition_sphere)
HELMHOLTZ_ASSEMBLY_ITEM = 'Helmholtz assembly'
FEM_HELMHOLTZ_ASSEMBLY_ITEM = 'FEM Helmholtz assembly'
BOR_ASSEMBLY_ITEM = 'BOR assembly'
BOR_PORT_MODES_ITEM = 'port line mode solves (per port and assembly)'
BOR_FOCUSED_BEAM_ITEM = 'focused beam incident fields (Debye quadrature) and right-hand sides'
SPHERE_TERM_SOLVE_ITEM = 'multipole term solve (assembly, factorisation, source classes)'
SPHERE_TERM_ASSEMBLY_ITEM = 'multipole term assembly'
SPHERE_TERM_EIGEN_ITEM = 'shift-invert eigen-solve per term'
SPHERE_REFINE_ITEM = 'resonance refinement (exact radiation condition)'
SPHERE_TRAP_ITEM = 'optical trap force evaluations (beam expansion and stress integral)'
SPHERE_INFORMATION_ITEM = 'levitated bead light patterns (beam gradient and scattered far fields)'


def wavelength_text(wavelengths) -> str:
    """'1550 nm' for one wavelength [m], 'each of the 41 wavelengths (1500 to 1600 nm)' for several."""
    values = sorted(float(value) for value in wavelengths)
    if not values:
        return 'the study wavelengths'
    if len(values) == 1:
        return f'{values[0] * 1e9:.6g} nm'
    return f'each of the {len(values)} wavelengths ({values[0] * 1e9:.6g} to {values[-1] * 1e9:.6g} nm)'


def factorised_when(context, n_wavelengths, reduced=False) -> str:
    """How often a driven solve factorises in the model's study, completing 'Factorise the matrix ...' (the cases of
    memory_estimates.later_factorisations)."""
    study = context.spec.study
    if study.type == FREQUENCY_DOMAIN_STUDY and int(n_wavelengths) > 1:
        return 'where the reduced sweep falls short' if reduced else 'at every wavelength'
    if study.type == TIME_DEPENDENT_STUDY:
        return 'again whenever the coupled materials change'
    if study.type == OPTIMIZATION_STUDY:
        return 'at every design iteration'
    sweep = getattr(study, 'sweep', None)
    if sweep is not None and getattr(sweep, 'reuse_build', False):
        return 'at every sweep value'
    return 'once'


def _assemble_text(unknowns, row_entries, wavelengths, lead="Maxwell's equations link"):
    return (f'{lead} each of the {int(unknowns):,} unknowns to its neighbours, which gives one large, mostly empty '
            f'matrix (about {row_entries:g} entries per row), filled with the material values at '
            f'{wavelength_text(wavelengths)}.')


def driven_direct_method(*, field, unknowns, unknowns_text, row_entries, wavelengths, factorised, role, back_end,
                         symmetric, assembled, factor, solve=(), solution=(), assembly_work=(), assembly_extra=(),
                         assembly_lead="Maxwell's equations link", assembly_terms=(), set_up_extra='', reduced=(),
                         reduced_basis=0, adjoint=None, adjoint_factored=False, scan=(), fields_text='',
                         solve_text='') -> SolveMethod:
    """SolveMethod of a driven frequency-domain solve on one sparse direct factor of the solver job `role` (the FDFD
    and BOR physics): field = what the unknowns are ('electric field E_z'), unknowns_text = where their numbers sit,
    wavelengths [m] solved, factorised = factorised_when; the labels (or HeldObjects) of the memory items the assembly,
    the factorisation, one solve and the shown fields create; reduced (labels): a reduced wavelength sweep of at most
    reduced_basis solutions; adjoint (labels, None = no adjoint objective; adjoint_factored: the transpose has a factor
    of its own); scan: a Brillouin scan's labels; assembly_work / assembly_extra: the run-time labels of the assembly
    (always / in some runs)."""
    steps = [MethodStep('assemble', 'Turn the equations into one matrix',
                        _assemble_text(unknowns, row_entries, wavelengths, assembly_lead), terms=tuple(assembly_terms),
                        creates=tuple(assembled), work=tuple(assembly_work), also_work=tuple(assembly_extra))]
    if reduced:
        steps.append(MethodStep(
            'reduced', 'Try the earlier solutions first (reduced sweep)',
            f'At each wavelength the best mix of the solutions found so far (at most {int(reduced_basis)}) is tried '
            'first. Only where it misses the tolerance is the matrix factorised and solved; that solution joins the '
            'mix.', terms=('reduced_basis',), creates=tuple(reduced)))
    steps += direct_solve_steps(
        role, back_end, symmetric=symmetric,
        solution=solve_text or f'The sources together give one right-hand side: one solve gives the {field} in every '
                               'cell.',
        factor=factor, solve=solve, factorised=factorised)
    steps.append(MethodStep('fields', 'Write the fields back to the mesh',
                            fields_text or f'The solution becomes the {field} on the mesh, with the fields between the '
                                           'cells and the absorbed power: the result you plot.',
                            creates=tuple(solution)))
    if adjoint is not None:
        steps.append(MethodStep(
            'adjoint', 'Solve the adjoint problem (adjoint method)',
            ('For the gradient of the objective, the transposed matrix is factorised as well and solved once.'
             if adjoint_factored else 'For the gradient of the objective, one more solve with the same factors, '
                                      'transposed.'),
            role=role, terms=('adjoint',), creates=tuple(adjoint)))
    if scan:
        steps.append(MethodStep('scan', 'Solve again for each beam position (Brillouin scan)',
                                'Each further position of the focused beam is one more solve with the kept factors; '
                                'its fields are handed to the Brillouin calculation.', role=role, creates=tuple(scan)))
    set_up = (f'The {field} is {unknowns_text}: {int(unknowns):,} unknowns. {set_up_extra}No matrix is built yet: the '
              'study assembles it at its first solve.')
    return SolveMethod(tuple(steps), set_up=set_up)


def sphere_driven_method(*, n_shells, nodes, n_terms, wavelengths, assembled, factor, solutions, factorised,
                         trap=(), n_focus_depths=0, information=()) -> SolveMethod:
    """SolveMethod of em_fdfd_sphere's driven solve (fdfd_sphere._solve): per multipole term one tridiagonal matrix of
    the n_shells radial cells (nodes unknowns), its own LU factor (freed after the term) and one solve per source
    class; trap: the item labels of an optical trap over n_focus_depths objective positions (() = none); information:
    those of the levitated beads' light patterns (() = none)."""
    steps = (
        MethodStep('assemble', 'Turn each multipole term into one matrix',
                   f'The materials of the {int(n_shells):,} shells give each term a small matrix with three entries '
                   f'per row ({int(nodes):,} unknowns along the radius), at {wavelength_text(wavelengths)}. The '
                   f'{int(n_terms)} terms are solved one after another.',
                   terms=('multipole',), creates=tuple(assembled)),
        MethodStep('factorise', f"Factorise each term's matrix {factorised} (LU)",
                   "The term's matrix is split into triangular factors on the processor; they are freed once its "
                   'solves are done.', role='linear', terms=('lu',),
                   creates=tuple(HeldObject(label, until='solve') for label in factor),
                   work=(SPHERE_TERM_SOLVE_ITEM,)),
        MethodStep('solve', 'Solve with the factors',
                   'One solve per kind of source (plane wave, radial or tangential dipoles) gives the field of the '
                   'term along the radius.', role='linear', creates=tuple(solutions)),
        MethodStep('fields', 'Add the terms into the fields on the mesh',
                   'The terms are summed shell by shell into the fields and the absorbed power, drawn at every angle '
                   'of the mesh: the result you plot.'),
    )
    if trap:
        steps += (MethodStep(
            'trap', 'Push the bead through the focused beam (optical trap)',
            f'For each of the {int(n_focus_depths)} objective positions the focused beam, bent at the coverslip, is '
            'written as multipole waves around the bead; its scattering numbers from the solve give the force. The '
            'bead is moved along the axis to find where the force vanishes, then nudged sideways and up and down for '
            'the stiffness.', creates=tuple(HeldObject(label, until='trap') for label in trap),
            work=(SPHERE_TRAP_ITEM,)),)
    if information:
        steps += (MethodStep(
            'levitated', 'Follow the scattered light as the trapped bead moves (levitated bead)',
            'At the trap position the light scattered by the bead is worked out in every direction, together with '
            'how it changes when the bead moves a little along each axis: this gives the photon kicks that heat the '
            'motion and the share of the position information a detector lens collects.',
            creates=tuple(HeldObject(label, until='levitated') for label in information),
            work=(SPHERE_INFORMATION_ITEM,)),)
    return SolveMethod(steps, set_up=f'Each multipole term is one number per radial node: {int(nodes):,} unknowns, '
                                     f'{int(n_terms)} terms. No matrix is built yet: the study assembles each term.')


def sphere_resonance_method(*, n_shells, nodes, n_terms, target_wavelength, n_resonances, n_wanted, n_basis,
                            radiation, assembled, factor, basis, kept_vectors, shown) -> SolveMethod:
    """SolveMethod of em_fdfd_sphere's eigen solve (fdfd_sphere.solve_eigenfrequencies, solve_term_resonances): per
    term its matrix, a shift-invert ARPACK search of n_wanted eigenpairs on its own LU factor and, with a radiation
    end (radiation), the refinement of each candidate with the exact outgoing-wave condition; item labels per step."""
    wavelength = wavelength_text((target_wavelength,))
    refine = MethodStep('refine', 'Correct each resonance with the exact open boundary',
                        'Each candidate frequency is corrected in a few solves until the field leaves the outer '
                        'sphere exactly as an outgoing wave; candidates that do not settle are dropped.',
                        work=(SPHERE_REFINE_ITEM,))
    steps = (
        MethodStep('assemble', 'Turn each multipole term into one matrix',
                   f'The materials of the {int(n_shells):,} shells at {wavelength} give each term a small matrix with '
                   f'three entries per row ({int(nodes):,} unknowns along the radius). The {int(n_terms)} terms are '
                   'searched one after another.',
                   terms=('multipole',), creates=tuple(assembled), work=(SPHERE_TERM_ASSEMBLY_ITEM,)),
        MethodStep('transform', f'What is searched: resonances near {wavelength}',
                   f'For each term, the {int(n_resonances)} resonances nearest {wavelength}. The solver looks for '
                   f'{int(n_wanted)} candidates per term.', role='eigen', terms=('eigenvector', 'shift_invert')),
        MethodStep('iterate', 'Iterate towards the resonances of each term (Arnoldi, ARPACK)',
                   "The term's matrix is factorised once; starting from a random field, solves with the factors "
                   f'bring the resonances out round by round, with up to {int(n_basis)} fields kept as the basis.',
                   role='eigen', terms=('lu', 'arnoldi'),
                   creates=tuple(HeldObject(label, until='refine' if radiation else 'iterate') for label in factor)
                   + tuple(HeldObject(label, until='iterate') for label in basis),
                   work=(SPHERE_TERM_EIGEN_ITEM,), also_work=() if radiation else (SPHERE_REFINE_ITEM,)),
    ) + ((refine,) if radiation else ()) + (
        MethodStep('fields', 'Write the fields back to the mesh',
                   'The chosen resonance becomes the fields on the mesh: the result you plot. Choosing another '
                   'resonance repeats only this step.',
                   creates=(HeldObject(kept_vectors),) + tuple(HeldObject(label, until='fields') for label in shown)),
    )
    return SolveMethod(steps, set_up=f'Each multipole term is one number per radial node: {int(nodes):,} unknowns, '
                                     f'{int(n_terms)} terms. No matrix is built yet: the study assembles each term.')
