"""Solve methods of the solid mechanics estimators (core.solve_method; model sub file "Solve methods"): the steps of a
static solve (assembled or matrix-free, CG or direct, Newton), a vibration-mode search (shift-invert, or the matrix-free
lowest modes) and a frequency response (direct or reduced sweeps, Brillouin drives), shared by the 2D and 3D, tensor and
element-mesh estimators, which hand each step the item tuples they book for it; the recipe labels the steps name."""
from dataclasses import replace

from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...model.definition_helpers import frequency_response_values, study_frequencies
from ...model.schema import EIGENFREQUENCY_STUDY
from ...solvers.block_eigen import ITERATIONS_ITEMS as BLOCK_EIGEN_ITEMS
from ...solvers.solve_steps import direct_solve_steps, frequency_sweep_steps, pcg_solve_steps, shift_invert_steps
from .definition_common import _study_values, stiffness_follows_state

# run-time item labels of the solid recipes (definition.py, definition3d.py), named by the steps of their solve
STIFFNESS_ASSEMBLY_ITEM = 'stiffness assembly'
LOAD_OUTPUTS_ITEM = 'load and outputs'
MASS_COPIES_ITEM = 'mass and host copies'                        # tensor 2D: device mass, K and M to the host
GUIDED_ASSEMBLY_ITEM = 'guided pencil assembly (host)'
CONSISTENT_MASS_ITEM = 'consistent mass assembly'
LOSS_ASSEMBLY_ITEM = 'loss stiffness assembly'
LOSS_SUM_ITEM = 'complex K (1 + j eta) pattern sum'
PENCIL_RESTRICTION_ITEM = 'pencil free-dof restriction (K, M)'
MODE_OUTPUTS_ITEM = 'mode outputs'
HARMONIC_STENCILS_ITEM = 'harmonic host stencils'                 # tensor 2D frequency response
KEPT_HARMONIC_ITEM = 'kept harmonic system: free-dof pencil on one pattern (once)'
HARMONIC_FACTORS_ITEM = 'SuperLU factorisations (complex with a loss, else real)'
HARMONIC_SOLVE_ITEM = 'harmonic operator, solve and load'
OUTPUTS_ITEM = 'outputs'
REDUCED_SOLVES_ITEM = 'reduced model back substitutions'
DRIVE_COLUMNS_ITEM = 'Brillouin drive column back substitutions'
MASS_LOSS_ASSEMBLY_ITEM = 'mass and loss assembly'               # element meshes, frequency response
HARMONIC_TERMS_ITEM = 'harmonic pencil terms on one pattern (once)'
HARMONIC_RHS_ITEM = 'harmonic rhs of the held values'
FULL_OUTPUTS_ITEM = 'outputs (full solution products)'
K_SIGMA_ITEM = 'geometric stiffness K_sigma assembly'
K_SIGMA_SUM_ITEM = 'K + K_sigma pattern sum'
STATIC_UPLOAD_ITEM = 'static state: free-dof restriction and upload'
STATIC_OUTPUTS_ITEM = 'static state: loads and outputs'
TANGENT_ITEM = 'tangent and internal force assembly'
DEVICE_TANGENT_ITEM = 'tangent and internal force assembly on the GPU'
SQUEEZE_FILM_ITEM = 'squeeze film pressure solves (per film and resonance)'


# ---- teaching fields (core.solve_method TeX subset): what every solid solve discretises, in Voigt notation (strain and
# stress as columns, so the TeX needs no double contraction). Same weak form on every mesh: Q1 / trilinear bricks on
# the tensor grids, Lagrange P1 / P2 triangles and tetrahedra; consistent mass; exp(+j omega t) phasors, loss factor
# C -> C (1 + j eta) (frequency_response.py header) ----
_ELASTIC = (r'-\nabla \cdot \sigma &= \mathbf{b}, \quad \sigma = \mathbf{C} \left( \varepsilon - '
            r'\varepsilon_{\text{th}} \right), \quad \varepsilon = \frac{1}{2} \left( \nabla \mathbf{u} + \nabla '
            r'\mathbf{u}^{T} \right)')
_ELASTIC_SYMBOLS = (
    (r'\mathbf{u}', 'displacement'), (r'\sigma', 'stress'), (r'\varepsilon', 'strain'),
    (r'\mathbf{C}', 'stiffness of the material: Young modulus and Poisson ratio, or the anisotropic constants'),
    (r'\varepsilon_{\text{th}}', 'thermal strain: expansion coefficient times the temperature rise'),
    (r'\mathbf{b}', 'body force per volume'))
_BOUNDARY = r' \\ \sigma \mathbf{n} &= \mathbf{t} \quad \text{or} \quad \mathbf{u} = \mathbf{u}_{0}'
_BOUNDARY_SYMBOLS = ((r'\mathbf{t}', 'a load per area on a boundary (0 on a free face)'),
                     (r'\mathbf{u}_{0}', 'a held or prescribed displacement (supports)'))
_SOLID_EQUATIONS = {
    'static': dict(equation=_ELASTIC + _BOUNDARY, symbols=_ELASTIC_SYMBOLS + _BOUNDARY_SYMBOLS),
    'modes': dict(equation=(r'-\nabla \cdot \sigma\left( \mathbf{u} \right) &= \omega^{2} \rho \mathbf{u}, \quad '
                            r'\sigma = \mathbf{C} \varepsilon\left( \mathbf{u} \right)' + _BOUNDARY.replace(
                                r'\mathbf{t}', r'\mathbf{0}').replace(r'\mathbf{u}_{0}', r'\mathbf{0}')),
                  symbols=_ELASTIC_SYMBOLS[:4] + ((r'\omega', 'angular frequency of the vibration, 2 pi f'),
                                                  (r'\rho', 'density'))),
    'response': dict(equation=(r'-\omega^{2} \rho \mathbf{u} - \nabla \cdot \sigma\left( \mathbf{u} \right) &= '
                               r'\mathbf{b}, \quad \sigma = \mathbf{C} \left( 1 + \mathrm{j} \eta \right) '
                               r'\varepsilon\left( \mathbf{u} \right)' + _BOUNDARY),
                     symbols=_ELASTIC_SYMBOLS[:4] + ((r'\omega', 'angular frequency of the drive, 2 pi f'),
                                                     (r'\rho', 'density'), (r'\eta', 'loss factor of the material'),
                                                     (r'\mathrm{j}', 'imaginary unit: complex amplitudes of '
                                                                     'exp(j omega t)'),
                                                     (r'\mathbf{b}', 'driving force per volume'))
                     + _BOUNDARY_SYMBOLS),
}
_STIFFNESS = r'K_{ij} = \int_{\Omega} \mathbf{B}_{i}^{T} \mathbf{D} \, \mathbf{B}_{j} \, dV'
_MASS = r'M_{ij} = \int_{\Omega} \rho \, \varphi_{i} \varphi_{j} \, dV'
_STIFFNESS_SYMBOLS = (
    (r'\varphi_{i}', 'shape function of node i: 1 at the node, 0 at the others'),
    (r'\mathbf{B}_{i}', 'strain of the shape function of node i (its derivatives, arranged as a strain column)'),
    (r'\mathbf{D}', 'the material stiffness as a matrix (stress column = D times strain column)'),
    ('K_{ij}', 'the force at node i when node j moves: a small block per node pair, nonzero only for nodes of one '
               'element'))
_MASS_SYMBOLS = (('M_{ij}', 'mass matrix: the inertia of the shape functions'), (r'\rho', 'density'))
_ELEMENT = 'elastic_element'


# mesh of the elastic_element picture -> words of the shape functions (callers pass one; '' = the generic picture)
_ELEMENTS = {'q1': 'bilinear on each rectangle (4 corner nodes)', 'brick': 'trilinear on each brick (8 corner nodes)',
             'p1': 'linear on each triangle (3 corner nodes)',
             'p2': 'quadratic on each triangle (3 corner and 3 edge nodes)',
             'tet1': 'linear on each tetrahedron (4 corner nodes)',
             'tet2': 'quadratic on each tetrahedron (4 corner and 6 edge nodes)', '': 'piecewise polynomial'}
_FIELDS_TEACHING = dict(
    equation=(r'\varepsilon &= \sum_{i} \mathbf{B}_{i} \mathbf{u}_{i}, \quad \sigma = \mathbf{D} \left( \varepsilon - '
              r'\varepsilon_{\text{th}} \right) \\ \sigma_{\mathrm{vM}} &= \sqrt{\frac{3}{2} s_{ij} s_{ij}}, \quad '
              r's_{ij} = \sigma_{ij} - \frac{1}{3} \left( \sigma_{xx} + \sigma_{yy} + \sigma_{zz} \right) '
              r'\delta_{ij}'),
    symbols=((r'\mathbf{u}_{i}', 'solved displacement of node i'),
             (r'\sigma_{\mathrm{vM}}', 'von Mises stress: one number for how hard the material is loaded, '
                                      'compared with its yield stress'),
             (r's_{ij}', 'the stress minus its mean (pressure) part, summed over i and j'),
             (r'\delta_{ij}', '1 when i = j, else 0')))


def _element_diagram(element) -> str:
    """The elastic_element diagram spec of `element` (a key of _ELEMENTS; ValueError for another)."""
    if element not in _ELEMENTS:
        raise ValueError(f"unknown solid element '{element}' (one of {', '.join(sorted(_ELEMENTS))})")
    return f'{_ELEMENT}:mesh={element}' if element else _ELEMENT


def _stiffness_teaching(element, matrix_free=False, mass=False) -> dict:
    """Teaching fields of the stiffness step (mass: the mass matrix too; matrix_free: cell products, no matrix)."""
    diagram = _element_diagram(element)
    shapes = ((r'\varphi_{i}', f'shape function of node i: {_ELEMENTS[element]}, 1 at the node and 0 at the '
                               'others'),) + _STIFFNESS_SYMBOLS[1:]
    if matrix_free:
        equation = (r'\mathbf{K} \mathbf{u} &= \sum_{e} \mathbf{A}_{e}^{T} \mathbf{K}_{e} \mathbf{A}_{e} \mathbf{u} '
                    r'\\ \mathbf{K}_{e} &= \int_{e} \mathbf{B}^{T} \mathbf{D} \, \mathbf{B} \, dV')
        symbols = shapes[:3] + ((r'\mathbf{A}_{e}', 'picks the displacements of the corners of cell e'),
                                (r'\mathbf{K}_{e}', 'stiffness of one cell, kept per cell (no global matrix)'))
        if mass:
            equation += r', \quad \mathbf{M}_{e} = \int_{e} \rho \, \mathbf{N}^{T} \mathbf{N} \, dV'
            symbols += ((r'\mathbf{M}_{e}', 'mass of one cell'), (r'\rho', 'density'),
                        (r'\mathbf{N}', 'the shape functions of the corners of the cell'))
    else:
        equation = r'\mathbf{K} \mathbf{u} = \mathbf{f}, \quad ' + _STIFFNESS
        symbols = shapes + ((r'\mathbf{f}', 'the force on every node (next step)'),)
        if mass:
            equation = _STIFFNESS + r', \quad ' + _MASS
            symbols = shapes + _MASS_SYMBOLS
    return dict(equation=equation, symbols=symbols, diagram=diagram)


def _with_teaching(method, kind) -> SolveMethod:
    """`method` with the governing equations of a solid solve of `kind` ('static', 'modes', 'response')."""
    return replace(method, **_SOLID_EQUATIONS[kind])


def item_labels(*groups) -> tuple:
    """Labels of the (label, bytes) / (phase, label, bytes) items of the groups, in order, each once."""
    labels = []
    for group in groups:
        for item in group:
            label = str(item[1] if len(item) == 3 else item[0])
            if label not in labels:
                labels.append(label)
    return tuple(labels)


def with_method(estimate, method, given=()):
    """Copy of `estimate` (combined from parts, which no single from_items checks) with `method` as its solve method: a
    step naming a label neither booked nor among the items `given` (zero-byte items from_items dropped) raises; those
    leave the steps."""
    return estimate.with_methods((method,), given=item_labels(given))


def hertz_text(frequency) -> str:
    """'2.5 MHz' style text of a frequency [Hz]."""
    value = float(frequency)
    for factor, unit in ((1e12, 'THz'), (1e9, 'GHz'), (1e6, 'MHz'), (1e3, 'kHz')):
        if abs(value) >= factor:
            return f'{value / factor:.4g} {unit}'
    return f'{value:.4g} Hz'


def _held(labels, until='', since='') -> tuple:
    """HeldObjects of the labels held through step `until` ('' = beyond the last step), allocated since step `since`."""
    return tuple(HeldObject(label, until=until, since=since) for label in labels)


def unpriced(method) -> SolveMethod:
    """Copy of `method` naming no run-time items (a solve the physics' recipe leaves out: 2D piezoelectric)."""
    return replace(method, steps=tuple(replace(step, work=(), also_work=()) for step in method.steps))


def coupled_solid(context) -> bool:
    """Whether the static solid is solved again during the run (MemoryContext): an enabled coupling writes into it, or
    its stiffness follows a state field."""
    name = context.physics_spec.name
    return (any(coupling.enabled and coupling.target == name for coupling in context.spec.couplings)
            or stiffness_follows_state(context))


def linear_back_end(context, unknowns) -> str:
    """The back end the run-time recipe prices the 'linear' sparse_direct job with (sparse_direct.expected_back_end of
    its setting on the run backend at `unknowns`), so a step names the recipe's labels."""
    from ...model.schema import solver_backend
    from ...solvers.sparse_direct import expected_back_end
    resolved = (context.solvers or {}).get('linear')
    choice = 'auto' if resolved is None else resolved.values.get('back_end', 'auto')
    return expected_back_end(choice, solver_backend(context.spec), n_unknowns=int(unknowns))


# ---- static solve (stationary, the background of other studies) ----

def cg_steps(values, *, unknowns, matrix_free=False, multigrid_setup=(), dimensions=2,
             keys=('prepare', 'iterate')) -> tuple:
    """(prepare, iterate) of the 'linear' pcg solve (solvers.solve_steps.pcg_solve_steps) in the solid's words: the
    node-block Jacobi of the assembled 2D / matrix-free 3D systems; 3D multigrid: the solid's own geometric hierarchy
    (multigrid3d, set up by the caller: its 'preconditioner' setup item; multigrid_setup: its build memory labels)."""
    from ...solvers.pcg import SETUP_BUILT, SETUP_ITEM
    nodes = 'every node' if dimensions == 2 else 'every node (3 x 3 blocks)'
    prepare, iterate = pcg_solve_steps('linear', values, unknowns=unknowns, keys=keys,
                                       solution='The result is the displacement of every node.')
    if values.get('preconditioner') == 'multigrid':
        from .multigrid3d import COARSEST_DOFS
        prepare = replace(
            prepare, title='Prepare the solver once (geometric multigrid)',
            text=f'The mesh of the {int(unknowns):,} unknowns is coarsened by merging neighbouring cells, again and '
                 'again (the levels): the slow, smooth part of the error is removed cheaply there. On each level a '
                 'few smoothing rounds (Chebyshev, scaled by the node blocks) remove the rough part.',
            terms=('geometric_multigrid',) + tuple(term for term in prepare.terms if term != 'multigrid'),
            equation=(r'\mathbf{u} \leftarrow \mathbf{u} + \mathbf{P} \mathbf{K}_{c}^{-1} \mathbf{P}^{T} \left( '
                      r'\mathbf{f} - \mathbf{K} \mathbf{u} \right)'),
            symbols=((r'\mathbf{K}', 'stiffness on the fine mesh (applied cell by cell)'),
                     (r'\mathbf{K}_{c}', 'stiffness of the mesh with cells twice as large, built again from the '
                                        'averaged materials'),
                     (r'\mathbf{P}', 'interpolation of a coarse correction to the fine nodes (trilinear); its '
                                    'transpose moves the force imbalance to the coarse nodes'),
                     (r'\mathbf{K}_{c}^{-1}', 'the coarse solve: the same cycle again on a coarser mesh, down to about '
                                             f'{COARSEST_DOFS:,} unknowns, inverted directly')),
            diagram='multigrid',
            creates=_held(multigrid_setup, until=''),
            work=(SETUP_ITEM.format(built=SETUP_BUILT['caller']),), also_work=())
        iterate = replace(iterate, terms=tuple('geometric_multigrid' if term == 'multigrid' else term
                                               for term in iterate.terms))
    else:
        prepare = replace(prepare, title='Prepare the solver once (block-Jacobi)',
                          text=f'The small block of the matrix at {nodes} is inverted: it scales the displacements of '
                               'each node together, so stiff and soft materials weigh alike.'
                               + (' No matrix is stored: each product is computed cell by cell.' if matrix_free
                                  else ''),
                          terms=('block_jacobi',) + tuple(term for term in prepare.terms if term != 'jacobi'),
                          equation=(r'\mathbf{P}^{-1} = \mathrm{diag}\left( \mathbf{K}_{11}^{-1}, '
                                    r'\mathbf{K}_{22}^{-1}, \ldots, \mathbf{K}_{NN}^{-1} \right)'),
                          symbols=((r'\mathbf{K}_{nn}', f'the {dimensions} x {dimensions} block of node n: how its '
                                                        'own displacements push back on themselves'),
                                   (r'\mathbf{P}^{-1}', 'the preconditioner: applied to the force imbalance once per '
                                                       'round, a cheap guess of the correction'),
                                   ('N', f'number of nodes, {int(unknowns) // int(dimensions):,}')))
        iterate = replace(iterate, terms=tuple('block_jacobi' if term == 'jacobi' else term for term in iterate.terms))
    return prepare, iterate


def direct_static_steps(back_end, *, factor=(), solve=(), refactorised=False) -> tuple:
    """(factorise, solve) of the 'linear' sparse_direct static solve on the resolved back end."""
    return direct_solve_steps('linear', back_end, symmetric=True, factor=factor, solve=solve,
                              factorised='at every new stiffness' if refactorised else 'once',
                              solution='One solve gives the displacement of every node.')


def private_static_steps(what, *, factor=(), solve=()) -> tuple:
    """(factorise, solve) of a private host SuperLU outside the solver jobs (2D piezoelectric statics: `what` is
    factorised; not priced by the run-time estimate)."""
    return direct_solve_steps('', 'superlu', symmetric=False, factor=factor, solve=solve, factor_work=(),
                              solve_work=(), solution=f'One solve of {what} gives the displacement and the electric '
                                                      'potential of every node.')


def newton_steps(back_end, *, load_steps, iterations_per_step, tangent=(), tangent_work=(), factor=(), solve=(),
                 keys=('newton', 'factorise', 'solve')) -> tuple:
    """(newton, factorise, solve) of a geometrically nonlinear static solve: the load ramp with a tangent assembly per
    round (tangent: its memory labels) and the 'linear' direct factor of every tangent."""
    newton = MethodStep(
        keys[0], 'Ramp the load and follow the shape (Newton)',
        f'The load is applied in {int(load_steps)} step(s). At each, the stiffness of the deformed shape (the tangent) '
        f'is assembled and the displacement corrected, about {int(iterations_per_step)} rounds per step, until the '
        'forces balance.',
        terms=('newton',), creates=_held(tangent), work=(), also_work=tuple(tangent_work),
        equation=(r'\mathbf{K}_{t}\left( \mathbf{u}_{m} \right) \delta \mathbf{u} &= \lambda_{k} \mathbf{f} - '
                  r'\mathbf{r}\left( \mathbf{u}_{m} \right), \quad \mathbf{u}_{m+1} = \mathbf{u}_{m} + \delta '
                  r'\mathbf{u} \\ \lambda_{k} &= \frac{k}{' + str(int(load_steps)) + r'}, \quad k = 1, \ldots, '
                  + str(int(load_steps))),
        symbols=((r'\mathbf{u}_{m}', 'displacement after Newton round m'),
                 (r'\mathbf{r}\left( \mathbf{u}_{m} \right)', 'internal force of the deformed shape (the stress of '
                                                             'the large strain, on the undeformed body)'),
                 (r'\mathbf{K}_{t}', 'tangent stiffness: how the internal force changes when the nodes move a '
                                    'little (material and stress parts)'),
                 (r'\lambda_{k} \mathbf{f}', 'the share of the load applied at load step k')),
        diagram='newton')
    factorise, solved = direct_solve_steps('linear', back_end, symmetric=True, factor=factor, solve=solve,
                                           factorised='at every Newton round', keys=keys[1:],
                                           solution="Each round's solve gives the correction of every displacement.")
    return newton, factorise, solved


def static_method(*, unknowns, row_entries, solve_steps, assembled=(), assembly_work=(), matrix_free=False,
                  coupled=False, unit_solves=(), unit_terms=0, outputs=(), outputs_work=(), set_up='',
                  element='') -> SolveMethod:
    """SolveMethod of a static solve: the stiffness (assembled: its memory labels; assembly_work: its run-time labels;
    matrix_free: the 3D tensor brick products), the loads (coupled: a coupling writes into the solid), the solve steps
    of its solver (cg_steps, direct_static_steps, newton_steps ...), the generalized plane strain unit solves
    (unit_terms) and the outputs; element: the mesh of the elastic_element picture (_ELEMENTS)."""
    again = (' It is updated again only when a coupled field changes the stiffness.' if coupled
             else ' It changes only with the materials.')
    if matrix_free:
        assemble = MethodStep('assemble', 'Keep the stiffness of every cell (no matrix)',
                              f'No matrix is stored: each product with the stiffness of the {int(unknowns):,} '
                              'displacements is computed cell by cell from the materials.' + again,
                              creates=_held(assembled), work=tuple(assembly_work), **_stiffness_teaching(element, True))
    else:
        assemble = MethodStep('assemble', 'Turn the equations into one matrix',
                              'The balance of forces at every node links its displacements to those of its '
                              f'neighbours: one large, mostly empty stiffness matrix over the {int(unknowns):,} '
                              f'displacements (about {int(row_entries)} entries per row), supports held.' + again,
                              creates=_held(assembled), work=tuple(assembly_work), **_stiffness_teaching(element))
    loads = MethodStep('loads', 'Add up the loads',
                       'Body forces, boundary loads, prescribed displacements and thermal strain become one force on '
                       'every node: the right-hand side.'
                       + (' A coupled physics (heat, optical force) adds its part, and the solid is solved again '
                          'whenever it changes.' if coupled else ''),
                       equation=(r'\mathbf{f}_{i} = \int_{\Omega} \varphi_{i} \mathbf{b} \, dV + \int_{\Gamma} '
                                 r'\varphi_{i} \mathbf{t} \, dS + \int_{\Omega} \mathbf{B}_{i}^{T} \mathbf{D} \, '
                                 r'\varepsilon_{\text{th}} \, dV - \sum_{j \, \text{held}} \mathbf{K}_{ij} '
                                 r'\mathbf{u}_{0,j}'),
                       symbols=((r'\mathbf{f}_{i}', 'force on node i, one entry per direction'),
                                (r'\varphi_{i}, \mathbf{B}_{i}', 'shape function of node i and its strain'),
                                (r'\mathbf{b}, \mathbf{t}', 'body force per volume, boundary load per area'),
                                (r'\varepsilon_{\text{th}}', 'thermal strain: expansion coefficient times the '
                                                            'temperature rise'),
                                (r'\mathbf{u}_{0,j}', 'prescribed displacement of a held node j, moved to the right '
                                                     'side')))
    steps = [assemble, loads, *solve_steps]
    if unit_terms:
        steps.append(MethodStep(
            'axial', 'Add the out-of-plane strain (generalized plane strain)',
            f'{int(unit_terms)} more solves with the same matrix give the in-plane displacement per unit of each '
            'out-of-plane strain term; the mix that meets the axial force and the bending moments is added.',
            terms=('generalized_plane_strain',), creates=_held(unit_solves),
            equation=(r'\varepsilon_{zz} &= e_{0} + e_{1} \left( x - x_{c} \right) + e_{2} \left( y - y_{c} \right), '
                      r'\quad \mathbf{u} = \mathbf{u}_{\text{load}} + \sum_{k} e_{k} \mathbf{u}_{k} \\ N &= \int '
                      r'\sigma_{zz} \, dA, \quad M_{x} = \int y \, \sigma_{zz} \, dA, \quad M_{y} = -\int x \, '
                      r'\sigma_{zz} \, dA'),
            symbols=((r'\varepsilon_{zz}', 'strain along the length of the body: a plane over the cross-section'),
                     (r'e_{0}, e_{1}, e_{2}', 'stretch and the two bending slopes (those the bending setting frees)'),
                     (r'\mathbf{u}_{k}', 'in-plane displacement for e_k = 1 alone: one extra solve each'),
                     (r'\mathbf{u}_{\text{load}}', 'in-plane displacement of the loads with e = 0'),
                     (r'x_{c}, y_{c}', 'centre of the window'),
                     (r'N, M_{x}, M_{y}', 'axial force and bending moments the e_k must meet (x and y from the '
                                         'origin of the drawing)'))))
    steps.append(MethodStep('fields', 'Write the fields back to the mesh',
                            'The displacements give the strain, the stress and the von Mises stress of every cell: '
                            'the results you plot.', creates=_held(outputs), work=tuple(outputs_work),
                            **_FIELDS_TEACHING))
    return _with_teaching(SolveMethod(tuple(steps), set_up=set_up), 'static')


# ---- vibration modes (eigenfrequency, the mechanical solve of optomechanics) ----

def _search(context, target_frequency, n_resonances) -> tuple:
    """(what the search brings out, its title, shifts) of the study's search for the solid."""
    values = _study_values(context) if context.spec.study.type == EIGENFREQUENCY_STUDY else {}
    search = values.get('search', 'nearest')
    if search == 'targets' and values.get('target_frequencies'):
        targets = [float(value) for value in values['target_frequencies']]
        listed = ', '.join(hertz_text(value) for value in targets)
        return (f'the modes near {listed}', f'What is searched: the {n_resonances} modes nearest each of {listed}',
                len(targets))
    if search == 'band':
        band = f"{hertz_text(values.get('frequency_min', 0.0))} to {hertz_text(values.get('frequency_max', 1e6))}"
        return (f'the modes of {band}', f'What is searched: every mode from {band}', 1)
    if float(target_frequency or 0.0) > 0.0:
        near = hertz_text(target_frequency)
        return f'the modes near {near}', f'What is searched: the {n_resonances} modes nearest {near}', 1
    return 'the lowest modes', f'What is searched: the {n_resonances} lowest modes', 1


def modal_method(context, *, unknowns, row_entries, target_frequency, n_resonances, factorization, symmetric, lanczos,
                 n_wanted, n_basis, basis_on_device=False, krylov_schur=False, matrices_text='', matrix_terms=(),
                 rigid_motions=0, pml=False, assembled=(), assembly_work=(), before=(), factor=(), applied=(), basis=(),
                 eigenvectors=(), mode_shapes=(), shown=(), shown_work=(), sort_work=(), set_up='',
                 element='') -> SolveMethod:
    """SolveMethod of the shift-invert vibration-mode search (modal.ModalPencil on the 'eigen' job): the stiffness and
    mass matrices (assembled / assembly_work; matrices_text: what else enters them), the steps of a static state before
    them (before), the target, factor and iterations (solve_steps.shift_invert_steps; factor / applied / basis: their
    memory labels), the ranking of the candidates (eigenvectors), and the shown mode (mode_shapes kept, shown: one
    selection's labels)."""
    wanted, title, shifts = _search(context, target_frequency, n_resonances)
    searched = 'A vibration mode is a shape that the stiffness and the mass balance at one frequency.'
    if int(n_wanted) > int(n_resonances):
        searched += (f' The solver looks for {int(n_wanted)} candidates: a few spare ones make the {int(n_resonances)} '
                     'nearest certain.')
    if rigid_motions:
        searched += (f' The free body also moves without bending: its {int(rigid_motions)} rigid motions at 0 Hz are '
                     'asked for too.')
    factorise, iterate = shift_invert_steps('eigen', factorization, unknowns=unknowns, symmetric=symmetric,
                                            wanted=wanted, n_wanted=n_wanted, n_basis=n_basis, lanczos=lanczos,
                                            basis_on_device=basis_on_device, krylov_schur=krylov_schur,
                                            tolerance=_eigen_tolerance(context), shifts=shifts, factor=factor,
                                            applied=applied, basis=basis, until='sort')
    band = wanted.startswith('the modes of ')
    if band:   # one factorisation per shift of the march (and per repair shift)
        factorise = replace(factorise, title=factorise.title.replace('once', 'at each shift of the march'))
    if shifts > 1:
        sorted_text = (f'At each target the {int(n_resonances)} nearest candidates are kept; repeats found from two '
                       'targets are merged.')
    elif band:
        sorted_text = 'The candidates inside the band are kept, merged over the shifts that march through it.'
    else:
        sorted_text = (f'The candidates are ranked by their distance from the target and the {int(n_resonances)} '
                       'nearest kept.')
    if rigid_motions:
        sorted_text += ' The rigid motions (close to 0 Hz) are dropped.'
    if pml:
        sorted_text += ' Modes living mostly in the absorbing layer are dropped.'
    steps = (MethodStep('assemble', 'Turn the equations into two matrices',
                        'The stiffness and the mass of every node give two large, mostly empty matrices over the '
                        f'{int(unknowns):,} free displacements (about {int(row_entries)} entries per row); held '
                        'displacements drop out.' + matrices_text,
                        terms=tuple(matrix_terms) + (('pml',) if pml else ()), creates=_held(assembled),
                        work=tuple(assembly_work), **_stiffness_teaching(element, mass=True)),
             *before,
             MethodStep('transform', title, searched, role='eigen', terms=('eigenvector', 'shift_invert'),
                        **_shift_teaching(wanted)),
             factorise, iterate,
             MethodStep('sort', 'Sort the candidates', sorted_text, creates=_held(eigenvectors, until='fields'),
                        also_work=tuple(sort_work), equation=_SORT_EQUATION, symbols=_SORT_SYMBOLS,
                        diagram='eigen_spectrum'),
             MethodStep('fields', 'Write the mode shapes back to the mesh',
                        'The chosen mode becomes the displacement, strain and stress on the mesh: the result you '
                        'plot. Choosing another mode repeats only this step.',
                        creates=_held(mode_shapes) + _held(shown, until='fields'), work=tuple(shown_work),
                        diagram='mode_shapes'))
    resolved = []
    eigen = (context.solvers or {}).get('eigen')
    if eigen is not None and not int(eigen.values.get('subspace_size', 0) or 0):
        resolved.append(('eigen', 'subspace_size', f'{int(n_basis)} vectors for the {int(n_wanted)} eigenpairs asked '
                                                   'for'))
    return _with_teaching(SolveMethod(steps, resolved=tuple(resolved), set_up=set_up, diagram='mode_shapes'), 'modes')


_PENCIL = r'\mathbf{K} \mathbf{u} &= \omega^{2} \mathbf{M} \mathbf{u}'
_PENCIL_SYMBOLS = ((r'\mathbf{K}, \mathbf{M}', 'stiffness and mass matrices of the previous step'),
                   (r'\mathbf{u}', 'mode shape: the displacement of every node'),
                   (r'\omega', 'angular frequency of the mode, 2 pi f'))
_SORT_EQUATION = r'f = \frac{\omega}{2 \pi} = \frac{\sqrt{\lambda}}{2 \pi}'
_SORT_SYMBOLS = ((r'\lambda', 'a candidate eigenvalue, omega squared'), ('f', 'frequency of the mode [Hz]'))


def _shift_teaching(wanted) -> dict:
    """Teaching fields of the shift-invert 'transform' step: the matrix problem and the shifted one the solver iterates
    on (`wanted`: the _search text)."""
    if wanted == 'the lowest modes':
        shift, shift_text = r's = 0', 'the shift: 0, so the lowest frequencies come out first'
    elif wanted.startswith('the modes near '):
        shift = r's \approx \left( 2 \pi f_{t} \right)^{2}'
        targets = wanted[len('the modes near '):]
        shift_text = f'the shift, at a target frequency f_t ({targets}): the modes nearest it come out first'
    else:
        shift = r's_{1} < s_{2} < \ldots'
        shift_text = f'the shifts, marching upwards through {wanted[len("the modes of "):]}'
    return dict(equation=(_PENCIL + r' \\ \left( \mathbf{K} - s \mathbf{M} \right)^{-1} \mathbf{M} \mathbf{u} &= '
                                    r'\frac{1}{\omega^{2} - s} \mathbf{u}, \quad ' + shift),
                symbols=_PENCIL_SYMBOLS + (('s', shift_text),
                                           (r'\frac{1}{\omega^{2} - s}', 'largest for the modes nearest the shift: '
                                                                       'the iteration finds those first')),
                diagram='eigen_spectrum')


def _eigen_tolerance(context) -> float:
    """The 'eigen' job's tolerance setting (0 = machine precision)."""
    eigen = (context.solvers or {}).get('eigen')
    return 0.0 if eigen is None else float(eigen.values.get('tolerance', 0.0) or 0.0)


def lowest_modes_method(context, *, unknowns, n_resonances, n_wanted, n_basis, linear_values, assembled=(),
                        multigrid_setup=(), applied=(), basis=(), mode_shapes=(), set_up='') -> SolveMethod:
    """SolveMethod of ElasticSystem3D.lowest_modes (3D tensor meshes): the matrix-free Lanczos at a zero shift whose
    every application is a CG solve of the 'linear' job (cg_steps), the basis on the host, the kept mode shapes."""
    from ...solvers.arpack_shift_invert import APPLICATIONS_ITEM
    prepare, solve = cg_steps(linear_values, unknowns=unknowns, matrix_free=True, multigrid_setup=multigrid_setup,
                              dimensions=3, keys=('prepare', 'inner'))
    accuracy = _eigen_tolerance(context) or 2.220446049250313e-16
    steps = (MethodStep('assemble', 'Keep the stiffness and mass of every cell (no matrix)',
                        f'No matrix is stored: each product with the stiffness or the mass of the {int(unknowns):,} '
                        'displacements is computed cell by cell from the materials.', creates=_held(assembled),
                        **_stiffness_teaching('brick', matrix_free=True, mass=True)),
             MethodStep('transform', f'What is searched: the {int(n_resonances)} lowest modes',
                        'A vibration mode is a shape that the stiffness and the mass balance at one frequency. The '
                        'lowest ones come out first when every round applies the inverse of the stiffness.',
                        role='eigen', terms=('eigenvector', 'shift_invert'), **_shift_teaching('the lowest modes')),
             prepare,
             MethodStep('iterate', 'Iterate towards the lowest modes (Lanczos, ARPACK)',
                        'Start from a random field; each round solves the static problem once with it as the load '
                        f'(the next step) and brings the lowest modes out more clearly. Up to {int(n_basis)} fields '
                        f'are kept on the processor as the basis; it stops when the {int(n_wanted)} candidates are '
                        f'accurate to {accuracy:.3g}.',
                        role='eigen', terms=('lanczos',), creates=_held(tuple(applied) + tuple(basis), until='sort'),
                        work=(APPLICATIONS_ITEM,), **_LANCZOS_TEACHING),
             replace(solve, title='Solve the static problem of every round (CG)',
                     equation=r'\mathbf{K} \mathbf{w} = \mathbf{M} \mathbf{v}_{k}',
                     symbols=((r'\mathbf{v}_{k}', 'the newest basis field; its mass times it is the load'),
                              (r'\mathbf{w}', 'the displacement under that load: the next basis field, once made '
                                             'independent of the earlier ones'))),
             MethodStep('sort', 'Sort the candidates',
                        f'The {int(n_resonances)} lowest are kept, lowest first.', equation=_SORT_EQUATION,
                        symbols=_SORT_SYMBOLS, diagram='eigen_spectrum'),
             MethodStep('fields', 'Write the mode shapes back to the mesh',
                        'The chosen mode becomes the displacement, strain and stress on the mesh: the result you '
                        'plot. Choosing another mode repeats only this step.', creates=_held(mode_shapes),
                        diagram='mode_shapes'))
    return _with_teaching(SolveMethod(steps, set_up=set_up, diagram='mode_shapes'), 'modes')


_LANCZOS_TEACHING = dict(
    equation=(r'\mathbf{K}^{-1} \mathbf{M} \mathbf{u} &= \frac{1}{\omega^{2}} \mathbf{u} \\ \mathbf{V}_{k} &= '
              r'\left[ \mathbf{v}_{1}, \mathbf{K}^{-1} \mathbf{M} \mathbf{v}_{1}, \ldots, \left( \mathbf{K}^{-1} '
              r'\mathbf{M} \right)^{k-1} \mathbf{v}_{1} \right]'),
    symbols=((r'\mathbf{v}_{1}', 'the random start field'),
             (r'\mathbf{V}_{k}', 'the basis after k rounds; the small problem on it gives the candidates'),
             (r'\frac{1}{\omega^{2}}', 'largest for the lowest modes, so they come out first')),
    diagram='iteration')


def block_modes_method(context, *, unknowns, n_resonances, preconditioner, assembled=(), multigrid_setup=(),
                       applied=(), basis=(), mode_shapes=(), set_up='') -> SolveMethod:
    """SolveMethod of ElasticSystem3D._lowest_modes_block (3D tensor meshes, an opt-in block_eigen 'eigen' job): a
    block of trial fields improved together by matrix-free products and one preconditioner application per row (the
    linear job's multigrid hierarchy, or one of its own: multigrid_setup), then the kept mode shapes."""
    multigrid = preconditioner == 'multigrid'
    steps = (MethodStep('assemble', 'Keep the stiffness and mass of every cell (no matrix)',
                        f'No matrix is stored: each product with the stiffness or the mass of the {int(unknowns):,} '
                        'displacements is computed cell by cell from the materials.', creates=_held(assembled),
                        **_stiffness_teaching('brick', matrix_free=True, mass=True)),
             MethodStep('transform', f'What is searched: the {int(n_resonances)} lowest modes',
                        'A vibration mode is a shape that the stiffness and the mass balance at one frequency; the '
                        'lowest ones have the smallest ratio of stiffness to mass energy.',
                        role='eigen', terms=('eigenvector', 'rayleigh_quotient'),
                        equation=(_PENCIL + r' \\ \omega^{2} &= \frac{\mathbf{u}^{T} \mathbf{K} \mathbf{u}}'
                                            r'{\mathbf{u}^{T} \mathbf{M} \mathbf{u}}'),
                        symbols=_PENCIL_SYMBOLS + ((r'\mathbf{u}^{T} \mathbf{K} \mathbf{u}',
                                                    'twice the strain energy of the shape'),
                                                   (r'\mathbf{u}^{T} \mathbf{M} \mathbf{u}',
                                                    'twice its kinetic energy, per omega squared'))),
             MethodStep('iterate', 'Improve a block of trial shapes together (block eigen solver)',
                        f'A block of trial shapes, a few more than the {int(n_resonances)} modes, is improved round '
                        'after round: each shape gets one product with the stiffness and the mass and one '
                        + ('multigrid cycle' if multigrid else 'block-Jacobi scaling')
                        + ', then the block is rotated towards the lowest energy ratios.',
                        role='eigen',
                        terms=('lobpcg',) + (('geometric_multigrid',) if multigrid else ('block_jacobi',)),
                        creates=_held(tuple(multigrid_setup) + tuple(applied), until='iterate')
                        + _held(basis, until='fields'), also_work=BLOCK_EIGEN_ITEMS,
                        equation=(r'\mathbf{r}_{i} &= \mathbf{K} \mathbf{x}_{i} - \lambda_{i} \mathbf{M} '
                                  r'\mathbf{x}_{i}, \quad \mathbf{w}_{i} = \mathbf{P}^{-1} \mathbf{r}_{i} \\ \mathbf{X} &\leftarrow '
                                  r'\text{lowest Ritz vectors of } \left[ \mathbf{X}, \mathbf{W}, \mathbf{Q} \right]'),
                        symbols=((r'\mathbf{x}_{i}, \lambda_{i}', 'trial shape i and its energy ratio (omega squared)'),
                                 (r'\mathbf{X}, \mathbf{W}', 'the block of trial shapes and of their corrections'),
                                 (r'\mathbf{r}_{i}', 'how far trial shape i is from balancing stiffness and mass'),
                                 (r'\mathbf{P}^{-1}', ('one multigrid cycle' if multigrid else 'the block-Jacobi '
                                                       'scaling') + ': turns the imbalance into a correction'),
                                 (r'\mathbf{Q}', 'the steps of the previous round'),
                                 (r'\text{Ritz vectors}', 'the combinations of all these shapes with the lowest energy '
                                                         'ratios: a small dense eigenproblem')),
                        diagram='iteration'),
             MethodStep('fields', 'Write the mode shapes back to the mesh',
                        'The chosen mode becomes the displacement, strain and stress on the mesh: the result you '
                        'plot. Choosing another mode repeats only this step.', creates=_held(mode_shapes),
                        diagram='mode_shapes'))
    return _with_teaching(SolveMethod(steps, set_up=set_up, diagram='mode_shapes'), 'modes')


def prestress_steps(back_end, *, with_loads, static=(), static_work=(), stiffened=(), stiffened_work=()) -> tuple:
    """(static, stiffen) of stress stiffening before the pencils (solve_static_state): the static state of the loads
    (with_loads) or of the initial stress alone, solved once on the 'linear' direct job (static: its memory labels,
    released before the pencils; static_work: the physics' items of it), then the geometric stiffness (stiffened)."""
    from ...solvers.direct_estimates import time_item_labels
    from ...solvers.host_direct import factor_label
    labels = time_item_labels(back_end)
    loaded = 'the loads' if with_loads else 'the initial stress'
    return (MethodStep('static', 'Solve the static state first (stress stiffening)',
                       f'The solid under {loaded} is solved once with the plain stiffness: one factorisation and one '
                       'solve. The factor is freed before the next steps.',
                       role='linear', terms=('lu',) if factor_label(back_end) == 'SuperLU' else ('ldlt',),
                       creates=_held(static, until='static'),
                       also_work=tuple(static_work) + (labels['factorisations'], labels['solves'])
                       + tuple(labels['factor_extras']),
                       equation=(r'\mathbf{K} \mathbf{u}_{0} = \mathbf{f}_{0}, \quad \sigma_{0} = \mathbf{D} \left( '
                                 r'\varepsilon\left( \mathbf{u}_{0} \right) - \varepsilon_{\text{th}} \right) + '
                                 r'\sigma_{\text{init}}'),
                       symbols=((r'\mathbf{u}_{0}, \sigma_{0}', 'displacement and stress of the static state'),
                                (r'\mathbf{f}_{0}', 'every static load' if with_loads else
                                 'the forces of the initial stress and the thermal strain alone, supports at rest '
                                 '(the drive comes later)'),
                                (r'\sigma_{\text{init}}', 'initial (built-in) stress of the materials, if set'))),
            MethodStep('stiffen', 'Add the stiffening of the stress',
                       'The stress of that state stiffens the solid (a stretched string sounds higher): its geometric '
                       'stiffness is added to the stiffness matrix.',
                       terms=('stress_stiffening',), creates=_held(stiffened), also_work=tuple(stiffened_work),
                       equation=(r'\mathbf{K} &\leftarrow \mathbf{K} + \mathbf{K}_{\sigma}, \quad \left( '
                                 r'\mathbf{K}_{\sigma} \right)_{ij} = \int_{\Omega} \left( \nabla \varphi_{i} '
                                 r'\right)^{T} \sigma_{0} \nabla \varphi_{j} \, dV \; \mathbf{I}'),
                       symbols=((r'\mathbf{K}_{\sigma}', 'geometric stiffness: the pull of the stress on a shape that '
                                                        'tilts'),
                                (r'\varphi_{i}', 'shape function of node i'),
                                (r'\mathbf{I}', 'the same for every displacement direction'))))


# ---- frequency response ----

def frequency_text(context) -> str:
    """'n frequencies from a to b' of the model's frequency_response study ('' when it does not resolve)."""
    values = frequency_response_values(context.spec, context.registry, context.parameters)
    if not values:
        return ''
    frequencies = study_frequencies(values, ascending=True)
    if len(frequencies) == 1:
        return f'at {hertz_text(frequencies[0])}'
    return f'at {len(frequencies)} frequencies from {hertz_text(frequencies[0])} to {hertz_text(frequencies[-1])}'


def response_method(context, *, unknowns, role, back_end, matrices_text='', assembled=(), assembly_work=(),
                    assembly_also=(), before=(), drives=None, factor=(), solve=(), factor_work=None, factor_also=(),
                    solve_work=None, solve_also=(), reduced=(), modes=(), outputs=(), outputs_work=(), outputs_also=(),
                    set_up='', what='the displacement', symmetric=True, element='') -> SolveMethod:
    """SolveMethod of a frequency response (frequency_response.HarmonicSystem): the stiffness, loss and mass matrices
    (assembled; assembly_work / _also: run-time labels always / sometimes priced), steps before the sweep (before: a
    static state; drives: the Brillouin drive step), the sweep of the study's sweep_method on the job `role` ('' = a
    private host SuperLU: factor_work / solve_work = the physics' own run-time labels; *_also: labels priced in some
    runs; reduced / modes: the reduced model's memory labels) and the outputs of the frequencies shown."""
    values = frequency_response_values(context.spec, context.registry, context.parameters) or {}
    at = frequency_text(context)
    solution = f'One solve gives {what} of every node at that frequency.'
    steps = frequency_sweep_steps(role, back_end, study=values, solution=solution, factor=factor, solve=solve,
                                  reduced=reduced, symmetric=symmetric, modes=modes)
    steps = tuple(_rework(step, factor_work, factor_also, solve_work, solve_also) for step in steps)
    steps = (MethodStep('assemble', 'Turn the equations into three matrices',
                        'The stiffness, the losses and the mass of every node give three large, mostly empty matrices '
                        f'over the {int(unknowns):,} free unknowns; held displacements drop out. Each frequency '
                        'combines them into one complex matrix.' + matrices_text,
                        creates=_held(assembled), work=tuple(assembly_work), also_work=tuple(assembly_also),
                        **_response_teaching(element)),
             *before, *(() if drives is None else (drives,)), *steps,
             MethodStep('fields', 'Write the response back to the mesh',
                        f'The response {at} becomes the displacement, strain and stress on the mesh (their real '
                        'parts): the result you plot. A reduced sweep forms fields only for the frequencies shown.',
                        creates=_held(outputs), work=tuple(outputs_work), also_work=tuple(outputs_also),
                        equation=(r'\mathbf{u}\left( t \right) = \mathrm{Re} \left[ \hat{\mathbf{u}} \, '
                                  r'\mathrm{e}^{\mathrm{j} \omega t} \right]'),
                        symbols=((r'\hat{\mathbf{u}}', 'the solved complex amplitude: its size and its phase '
                                                      'against the drive'),)))
    return _with_teaching(SolveMethod(steps, set_up=set_up, diagram='frequency_sweep'), 'response')


def _response_teaching(element) -> dict:
    """Teaching fields of the frequency response's 'assemble' step: the three matrices and the one complex matrix of
    every frequency (frequency_response.py: losses c -> c (1 + j eta), L = eta K)."""
    stiffness = _stiffness_teaching(element, mass=True)
    return dict(equation=(r'\left( \mathbf{K} + \mathrm{j} \mathbf{L} - \omega^{2} \mathbf{M} \right) \hat{\mathbf{u}} '
                          r'&= \hat{\mathbf{f}} \\ ' + _STIFFNESS + r', \quad L_{ij} = \int_{\Omega} \eta \, '
                          r'\mathbf{B}_{i}^{T} \mathbf{D} \, \mathbf{B}_{j} \, dV, \quad ' + _MASS),
                symbols=stiffness['symbols'] + (
                    (r'L_{ij}', 'loss matrix: the stiffness weighted by the loss factor eta of each material'),
                    (r'\hat{\mathbf{u}}, \hat{\mathbf{f}}', 'complex amplitudes of the displacement and of the drive'),
                    (r'\omega', 'angular frequency of the drive, 2 pi f')),
                diagram=stiffness['diagram'])


def _rework(step, factor_work, factor_also, solve_work, solve_also):
    """A sweep step with the physics' run-time labels: its own work in place of the job's (factor_work / solve_work: a
    private factor outside the solver jobs) and the labels it prices in some runs (factor_also / solve_also)."""
    if step.key == 'factorise':
        if factor_work is not None:
            return replace(step, work=tuple(factor_work), also_work=tuple(factor_also))
        return replace(step, also_work=tuple(step.also_work) + tuple(factor_also))
    if step.key == 'solve':
        work = step.work if solve_work is None else tuple(solve_work)
        return replace(step, work=work, also_work=tuple(step.also_work) + tuple(solve_also))
    return step


def drive_step(physics_spec, *, created=()) -> MethodStep:
    """The Brillouin step of a frequency response with brillouin_scattering drives (bind_physics_drives): the drive
    columns and the readout weights from the solved optics (created: their memory labels)."""
    from .definition_brillouin import brillouin_work_labels
    return MethodStep('drives', 'Turn the optical fields into drives (Brillouin scattering)',
                      'The solved optical fields of every scan position give the force that drives the solid and the '
                      'weights that read out its response; they are bound once, before the sweep.',
                      creates=_held(created), also_work=brillouin_work_labels(physics_spec))
