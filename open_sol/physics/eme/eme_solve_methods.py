"""Solve methods (core.solve_method) of em_eme and em_eme_3d, built by their memory estimators from the same resolved
values as their items, and the run-time item labels of their recipes (definition.shared_time_estimate,
adjoint_time_estimate) the steps name. Pure Python (CPU, GUI-thread safe)."""
from dataclasses import replace

from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...solvers.solve_steps import shift_invert_steps
from ..em.mode_methods import MODE_MATRIX, MODE_MATRIX_SYMBOLS, MODE_PENCILS, repeated_text, wavelength_text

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
MODE_DERIVATIVES_ITEM = 'mode derivatives of the design sections'

# ---- teaching fields (TeX subset: core.solve_method module docstring); mode_sets, interfaces, cascade, adjoint headers
_EXPANSION = (r'\mathbf{E}(x, y, s) &= \sum_{n} \left( a_{n} e^{-j \beta_{n} (s - s_{0})} + b_{n} e^{j \beta_{n} (s - '
              r's_{1})} \right) \mathbf{e}_{n}(x, y) \quad \text{in each section}')
_EXPANSION_SYMBOLS = (
    (r's', 'distance along the propagation axis; the section runs from s_0 to s_1'),
    (r'\mathbf{e}_{n}, \beta_{n}', 'mode n of the section: its field across the guide and its propagation constant'),
    (r'a_{n}, b_{n}', 'amplitudes of the forward and backward travelling copies of mode n: the unknowns'))
# em.slab_modes header: cell_weight c, face_weight w, index term q per polarisation; eps_t = the permittivity of the
# in-plane E along the line, eps_s = of the E along the propagation axis (on the faces between the line's cells)
_LINE_MODES = {
    'ez': (r'c \frac{d}{dx} \left( w \frac{du}{dx} \right) + k_{0}^{2} q \, u &= \beta^{2} u, \qquad u = E_{z}, '
           r'\quad c = \mu_{r}, \; w = \frac{1}{\mu_{r}}, \; q = \varepsilon \mu_{r}'),
    'hz': (r'c \frac{d}{dx} \left( w \frac{du}{dx} \right) + k_{0}^{2} q \, u &= \beta^{2} u, \qquad u = H_{z}, '
           r'\quad c = \varepsilon_{t}, \; w = \frac{1}{\varepsilon_{s}}, \; q = \varepsilon_{t} \mu_{r}')}
_LINE_MODES_SYMBOLS = {
    'ez': ((r'u', 'the out-of-plane field E_z on the line of cells across the section (x along the line)'),
           (r'c, w, q', 'material weights of the cells (c, q) and of the faces between them (w)')),
    'hz': ((r'u', 'the out-of-plane field H_z on the line of cells across the section (x along the line)'),
           (r'c, w, q', 'material weights of the cells (c, q) and of the faces between them (w)'),
           (r'\varepsilon_{t}, \varepsilon_{s}', 'permittivity felt by the electric field along the line and along '
                                                 'the propagation axis'))}
_BETA_SYMBOL = (r'\beta^{2}', 'eigenvalues of the small matrix of the line, the largest kept: guided, radiating and '
                              'absorbing-layer modes')
_SECTION_SPLIT = r'\varepsilon(x, y, s) &= \varepsilon(x, y) \quad \text{within a section (from slice to slice)}'
_SECTION_SYMBOLS = ((r'\varepsilon(x, y, s)', 'permittivity of the device; s runs along the propagation axis, a '
                                               'section is a run of slices with the same cross-section'),)
_INTERFACE = (r'P_{mn} &= \sum e_{A, m} h_{B, n} \, w, \qquad G = P P^{T} \\ R &= \left( I + G \right)^{-1} \left( I - '
              r'G \right), \qquad T = P^{T} \left( I + R \right) \\ S_{11} &= A_{11} + A_{12} \left( I - B_{11} A_{22} '
              r'\right)^{-1} B_{11} A_{21}, \qquad S_{21} = B_{21} \left( I - A_{22} B_{11} \right)^{-1} A_{21} \\ '
              r'\Phi &= \mathrm{diag}\left( e^{-j \beta_{n} L} \right) \quad \text{(a section of length L)}')
_INTERFACE_SYMBOLS = (
    (r'P', 'overlap of the modes left (A) and right (B) of an interface, without complex conjugation'),
    (r'R, T', 'reflection and transmission matrices of the interface: one row and column per mode'),
    (r'A, B, S', 'two scattering matrices joined end to end (S_ij: from port j to port i), and the result'),
    (r'\Phi', 'propagation through a section: each mode only changes its phase (and decays when lossy)'))
_RECONSTRUCT = (r'\mathbf{E}(x, y, s) &= \sum_{n} \left( a_{n} e^{-j \beta_{n} (s - s_{0})} + b_{n} e^{j \beta_{n} '
                r'(s - s_{1})} \right) \mathbf{e}_{n}(x, y)')
# adjoint.py header: dJ per cell (ez), per cell and face (hz), per E point of the cross-section (3d)
_ADJOINT_FACTOR = r'-\frac{j}{2 \omega \varepsilon_{0}}'
_EME_ADJOINT = {
    'ez': (r'\frac{dF}{d \varepsilon_{c}} &= 2 \, \mathrm{Re} \left( -\frac{j \omega \varepsilon_{0}}{2} w_{c} \int '
           r'\Lambda \, u \, ds \right)'),
    'hz': (r'\frac{dF}{d \varepsilon_{t,c}} &= 2 \, \mathrm{Re} \left( ' + _ADJOINT_FACTOR + r' \frac{\rho_{c}}'
           r'{\varepsilon_{t,c}} \int \frac{du}{ds} \frac{d \Lambda}{ds} \, ds \right) \\ \frac{dF}{d '
           r'\varepsilon_{s,f}} &= 2 \, \mathrm{Re} \left( ' + _ADJOINT_FACTOR + r' \frac{C_{f}}{\varepsilon_{s,f}} '
           r'\int (D u)_{f} \, (D \Lambda)_{f} \, ds \right)'),
    '3d': (r'\frac{dF}{d \varepsilon_{p}} &= 2 \, \mathrm{Re} \left( -\frac{j \omega \varepsilon_{0}}{2} W_{p} \int '
           r'\Lambda_{p} E_{p} \, dz \right)')}
_EME_ADJOINT_SYMBOLS = (
    (r'F', 'the objective: a weighted sum of port power fractions'),
    (r'\Lambda', 'the adjoint field: the same cascade driven at the ports by how F depends on each output'))
_EME_ADJOINT_VARIANT_SYMBOLS = {
    'ez': ((r'u, w_{c}', 'the forward field E_z in cell c and the width of the cell; the integral runs along the '
                         'cell row'),),
    'hz': ((r'u', 'the forward field H_z; s runs along the propagation axis'),
           (r'\rho_{c}', 'width of cell c over its permittivity along the line'),
           (r'C_{f}, (D u)_{f}', 'conductance of face f between two cells of the line (1 / epsilon_s over the cell '
                                 'spacing) and the difference of u across it; each face passes its share to the two '
                                 'cells')),
    '3d': ((r'E_{p}, W_{p}', 'the forward field at E point p of the cross-section and its area; each point passes its '
                             'share to the cells around it'),)}



def eme_method(*, axis, slices, section_text, n_modes, wavelengths, repeats, cache_bytes, stack=(), modes_cache,
               cascade, fields, adjoint=(), mode_solve=None, line_cells=0, polarization='ez',
               mode_derivatives=False) -> SolveMethod:
    """SolveMethod of EMEBase._solve (sections, mode sets, interfaces, cascade, field reconstruction) along `axis` over
    `slices` one-cell slices: section_text = the cross-section of one section ('the line of 40 cells across it'),
    n_modes per section, the solved wavelengths [m], repeats = the sentence on what repeats it (optimization), the mode
    cache cap [bytes] and the labels the estimate books: the material stack, the mode-set cache, the cascade, the
    field reconstruction, the adjoint items (none: no adjoint_objective). 2D (mode_solve None): one line solve per
    section, line_cells across. 3D: mode_solve = dict of the 'eigen' shift-invert per section (factorization,
    unknowns, n_wanted, n_basis, basis_on_device, tolerance, operators, factor, applied, basis labels); polarization:
    the 2D one ('ez', 'hz'), which picks the line and adjoint equations; mode_derivatives: the 3D design gradient, exact
    for the kept modes (truncated_adjoint)."""
    if polarization not in _LINE_MODES:
        raise ValueError(f"eme_method: polarization must be 'ez' or 'hz', got {polarization!r}")
    variant = polarization if mode_solve is None else '3d'
    cache = f'up to {cache_bytes / 2 ** 30:.3g} GiB'
    sections = MethodStep(
        'sections', 'Cut the device into sections',
        f'The window is {slices} cell slices long along {axis}. Neighbouring slices whose materials match the first '
        'slice of a section join it, so only the distinct sections are solved.' + (repeats or repeated_text(
            wavelengths)),
        creates=tuple(stack), work=(EME_SOLVES_ITEM,), equation=_SECTION_SPLIT, symbols=_SECTION_SYMBOLS,
        diagram=f'eme_sections:modes={int(n_modes)}')
    steps = [sections]
    if mode_solve is None:
        # em.slab_modes.solve_slab_modes: a real line by eigh_tridiagonal (the n largest); a complex one (absorbing
        # layers, loss) above DENSE_COMPLEX_MAX_CELLS cells by scipy shift-invert ARPACK (2 n + 10 nearest the highest
        # index), else by inverse iteration / dense eig
        from ..em.slab_modes import DENSE_COMPLEX_MAX_CELLS
        nearest = 2 * int(n_modes) + 10
        arpack = int(line_cells) > DENSE_COMPLEX_MAX_CELLS and nearest < int(line_cells) - 1
        how = (' Its small matrix is solved directly for the largest beta^2 when it is real; with absorbing layers or '
               f'loss, as the line has more than {DENSE_COMPLEX_MAX_CELLS} cells, by shift-invert (ARPACK) for the '
               f'{nearest} beta^2 nearest the highest index of its materials.' if arpack
               else ' Its small matrix is solved directly for the largest beta^2.')
        steps.append(MethodStep(
            'modes', 'Find the modes of each section',
            f'For every new section, {section_text} is solved for its {n_modes} modes with the highest effective '
            f'index at {wavelength_text(wavelengths)}, the radiating ones included.{how} Solved sections are kept for '
            f'reuse ({cache}).',
            terms=('shift_invert',) if arpack else (),
            creates=tuple(modes_cache), work=(SECTION_MODES_ITEM,), equation=_LINE_MODES[polarization],
            symbols=_LINE_MODES_SYMBOLS[polarization] + (_BETA_SYMBOL,), diagram=f'mode_profile:modes={int(n_modes)}'))
    else:
        steps.append(MethodStep(
            'assemble', 'Turn each section into one matrix',
            f"For every new section, Maxwell's equations on {section_text} ({int(mode_solve['unknowns']):,} unknowns) "
            f'give one large, mostly empty matrix (about 9 entries per row) at {wavelength_text(wavelengths)}.',
            creates=tuple(HeldObject(label, until='iterate') for label in mode_solve['operators']),
            work=(SECTION_MODES_ITEM,), equation=MODE_MATRIX, symbols=MODE_MATRIX_SYMBOLS))
        factorise, iterate = shift_invert_steps(
            'eigen', mode_solve['factorization'], unknowns=mode_solve['unknowns'], symmetric=False,
            wanted=f'the {n_modes} modes with the highest effective index, the radiating ones included',
            n_wanted=mode_solve['n_wanted'], n_basis=mode_solve['n_basis'], lanczos=False,
            basis_on_device=mode_solve['basis_on_device'], krylov_schur=mode_solve['basis_on_device'],
            tolerance=mode_solve['tolerance'], factor=mode_solve['factor'], applied=mode_solve['applied'],
            basis=(mode_solve['basis'],), until='iterate', notation=MODE_PENCILS[False])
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
        also_work=(LENGTH_SWEEP_ITEM, LENGTH_SWEEP_LINKS_ITEM, PERIODIC_LINK_ITEM), equation=_INTERFACE,
        symbols=_INTERFACE_SYMBOLS, diagram=f'eme_sections:modes={int(n_modes)}'))
    steps.append(MethodStep(
        'fields', 'Write the fields back to the mesh',
        'From the amplitudes the field of every section is rebuilt on its cells, with the absorbed power: the result '
        'you plot. Sections no longer in memory are solved again for this.',
        creates=tuple(fields), also_work=(FIELD_RESOLVES_ITEM,), equation=_RECONSTRUCT,
        symbols=_EXPANSION_SYMBOLS))
    if adjoint:
        steps.append(MethodStep(
            'adjoint', 'Sensitivity to the permittivity (adjoint)',
            'The objective is run backwards through the same chain of sections: how it changes with the permittivity '
            + ('of the design cells, exactly for the number of modes used. For this the matrix of each section in the '
               'design is factorised once more; the number of design variables does not matter.' if mode_derivatives
               else 'of every cell, without new mode solves.'),
            terms=('adjoint',), creates=tuple(adjoint), also_work=(ADJOINT_GRADIENTS_ITEM, MODE_DERIVATIVES_ITEM),
            equation=_EME_ADJOINT[variant], symbols=_EME_ADJOINT_SYMBOLS + _EME_ADJOINT_VARIANT_SYMBOLS[variant]))
    across = (f'{int(line_cells)} cells across' if mode_solve is None
              else f"{int(mode_solve['unknowns']) // 2:,} cells across")
    set_up = (f'The window is cut along {axis} into {slices} slices of {across}; the field in each section is a sum of '
              f'its {n_modes} modes. Nothing is solved yet: the study finds the sections and their modes.')
    return SolveMethod(tuple(steps), set_up=set_up, equation=_EXPANSION, symbols=_EXPANSION_SYMBOLS,
                       diagram=f'eme_sections:modes={int(n_modes)}')
