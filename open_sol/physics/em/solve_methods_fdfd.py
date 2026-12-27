"""Solve methods (core.solve_method) of the 2D frequency-domain EM physics: the driven FDFD solve on tensor grids and
triangles, the body-of-revolution driven solve and the multipole terms of the sphere, built by their memory estimators
over the labels of the items they book; the run-time item labels their recipes share. Pure Python (GUI-thread safe).
Also the teaching fields (Formulation: equations, symbols, diagrams) of every frequency-domain EM solve."""
from dataclasses import dataclass, replace

from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...model.definition_helpers import reused_sweep
from ...model.schema import OPTIMIZATION_STUDY, TIME_DEPENDENT_STUDY
from ...solvers.solve_steps import direct_solve_steps, recycled_gmres_step
from ...solvers.sparse_direct import HOST_FACTOR_BACK_ENDS
from .definition_common import FREQUENCY_DOMAIN_STUDY

# run-time item labels of the recipes the steps name (definition_fdfd, definition_bor, definition_sphere)
HELMHOLTZ_ASSEMBLY_ITEM = 'Helmholtz assembly'
FEM_HELMHOLTZ_ASSEMBLY_ITEM = 'FEM Helmholtz assembly'
RECYCLED_ITERATIONS_ITEM = 'GMRES iterations on the kept factor'
FEM_BOR_ASSEMBLY_ITEM = 'FEM BOR assembly'   # definition_bor._triangle_time_estimate's label
BOR_ASSEMBLY_ITEM = 'BOR assembly'
BOR_PORT_MODES_ITEM = 'port line mode solves (per port and assembly)'
BOR_FOCUSED_BEAM_ITEM = 'focused beam incident fields (Debye quadrature) and right-hand sides'
SPHERE_TERM_SOLVE_ITEM = 'multipole term solve (assembly, factorisation, source classes)'
SPHERE_TERM_ASSEMBLY_ITEM = 'multipole term assembly'
SPHERE_TERM_EIGEN_ITEM = 'shift-invert eigen-solve per term'
SPHERE_REFINE_ITEM = 'resonance refinement (exact radiation condition)'
SPHERE_TRAP_ITEM = 'optical trap force evaluations (beam expansion and stress integral)'
SPHERE_INFORMATION_ITEM = 'levitated bead light patterns (beam gradient and scattered far fields)'


# ---- teaching fields (TeX subset: core.solve_method module docstring) ------------------------------------------------
@dataclass(frozen=True)
class Formulation:
    """What a frequency-domain EM solve discretises, for the solve flow: the physics' equations (equation, symbols,
    diagram: the SolveMethod's), the discrete system the assembly step builds (matrix, matrix_symbols,
    matrix_diagram) and how the fields step recovers the other field (fields, fields_symbols). The texts follow the
    solver's header comments (harmonic.py, fem_fdfd, body_of_revolution, conical, fem3d / fem_driven3d,
    eigenfrequency): a change of an operator there changes its formulation here."""
    equation: str = ''
    symbols: tuple = ()
    diagram: str = ''
    matrix: str = ''
    matrix_symbols: tuple = ()
    matrix_diagram: str = ''
    fields: str = ''
    fields_symbols: tuple = ()


NO_FORMULATION = Formulation()
_PERMITTIVITY = (r'\varepsilon(\omega) &= \varepsilon_{r} - \frac{j \sigma}{\omega \varepsilon_{0}} + \sum_{p} '
                 r'\chi_{p}(\omega), \qquad k_{0} = \frac{\omega}{c_{0}}')
_STRETCH = (r'\frac{\partial}{\partial x} &\to \frac{1}{s_{x}} \frac{\partial}{\partial x}, \qquad s_{x} = \kappa + '
            r'\frac{\sigma_{x}}{\alpha + j \omega \varepsilon_{0}} \quad \text{(in the absorbing layers)}')
_POLAR_STRETCH = (r'r &\to \int s_{r} \, dr, \qquad s_{r} = \kappa + \frac{\sigma_{r}}{\alpha + j \omega '
                  r'\varepsilon_{0}} \quad \text{(in the absorbing ring)}')
_PHASOR = (r'j', 'imaginary unit: every field varies in time as e^(j omega t), so d/dt becomes j omega')
_MATERIAL = (
    (r'\varepsilon(\omega)', 'complex relative permittivity of the cell at that frequency: the material value, its '
                             'conductivity sigma and its dispersive terms chi_p (Drude, Lorentz)'),
    (r'\mu', 'relative permeability (complex with a magnetic conductivity)'),
    (r'k_{0}', 'wavenumber in vacuum, 2 pi / wavelength'),
    (r's_{x}', 'complex stretch of the coordinate in the absorbing layers (1 elsewhere): outgoing waves decay there'),
    (r'\sigma_{x}, \kappa, \alpha', 'absorption [S/m], real stretch and frequency shift [S/m] of the layer, graded '
                                   'with depth; kappa = 1 and alpha = 0 give the textbook layer'))
_EIGEN_SYMBOLS = (
    (r'k', 'the unknown complex wavenumber of a resonance; its frequency is omega = c_0 k'),
    (r'\mathbf{u}', 'the field of the resonance, one number per unknown'))
# harmonic.absorbed_power_ez / _hz: the absorbed-power map is the electric loss; fdfd_power_balance counts the
# magnetic loss of a complex mu as its own term
_LOSSES = (r'p_{\mathrm{abs}} &= \frac{\omega \varepsilon_{0}}{2} \left( -\mathrm{Im} \, \varepsilon \right) '
           r'|\mathbf{E}|^{2}, \qquad p_{\mathrm{mag}} = \frac{\omega \mu_{0}}{2} \left( -\mathrm{Im} \, \mu '
           r'\right) |\mathbf{H}|^{2}')
_H_FROM_E = r'\mathbf{H} &= -\frac{1}{j \omega \mu_{0} \mu} \nabla \times \mathbf{E} \\ ' + _LOSSES
_E_FROM_H = r'\mathbf{E} &= \frac{1}{j \omega \varepsilon_{0} \varepsilon} \nabla \times \mathbf{H} \\ ' + _LOSSES
_FIELDS_SYMBOLS = (
    (r'p_{\mathrm{abs}}', 'absorbed power per volume [W/m^3], the map the solver writes; -Im epsilon > 0 in a lossy '
                         'material'),
    (r'p_{\mathrm{mag}}', 'magnetic loss of a complex mu: not in that map (the 2D power balance counts it on its own)'))


def _polar_helmholtz(formulation, polarization, k, rhs, source) -> Formulation:
    """The tensor helmholtz_formulation on polar (r, phi) cells (operators.yee_operators, polar_radius_min)."""
    ez = polarization == 'ez'
    field, cell = (r'E_{z}', r'\varepsilon(\omega)') if ez else (r'H_{z}', r'\mu')
    radial, angular = ((r'\frac{1}{\mu}',) * 2 if ez else
                       (r'\frac{1}{\varepsilon_{yy}}', r'\frac{1}{\varepsilon_{xx}}'))
    equation = (rf'\frac{{1}}{{r}} \frac{{\partial}}{{\partial r}} \left( r {radial} \frac{{\partial {field}}}'
                rf'{{\partial r}} \right) + \frac{{1}}{{r^{{2}}}} \frac{{\partial}}{{\partial \varphi}} \left( '
                rf'{angular} \frac{{\partial {field}}}{{\partial \varphi}} \right) + {k}^{{2}} {cell} {field} &= {rhs} '
                rf'\\ {_PERMITTIVITY} \\ {_POLAR_STRETCH}')
    stencil = (r'\frac{1}{r_{i} \Delta r} \left( r_{i+1/2} W_{i+1/2} \frac{u_{i+1,j} - u_{i,j}}{\Delta r} - r_{i-1/2} '
               r'W_{i-1/2} \frac{u_{i,j} - u_{i-1,j}}{\Delta r} \right) + \frac{1}{r_{i}^{2}} \left( \ldots '
               rf'\right)_{{\varphi}} + {k}^{{2}} c_{{i,j}} u_{{i,j}} &= {source}')
    renamed = {r's_{x}': (r's_{r}', 'complex stretch of the radius in the absorbing ring (1 elsewhere): outgoing waves '
                                    'decay there'),
               r'\sigma_{x}, \kappa, \alpha': (r'\sigma_{r}, \kappa, \alpha', dict(_MATERIAL)[
                   r'\sigma_{x}, \kappa, \alpha']),
               r'\varepsilon_{xx}, \varepsilon_{yy}': (r'\varepsilon_{xx}, \varepsilon_{yy}',
                                                      'radial and angular permittivity, felt by E_r and by E_phi')}
    symbols = ((r'r, \varphi', 'distance from the origin and angle: the cells are rings cut by rays'),
               *(renamed.get(entry[0], entry) for entry in formulation.symbols))
    return replace(formulation, equation=equation, symbols=symbols, diagram='',
                   matrix=stencil + formulation.matrix[formulation.matrix.index(r' \\ '):], matrix_diagram='')


def helmholtz_formulation(polarization, *, eigen=False, element_order=0, polar=False) -> Formulation:
    """Formulation of em_fdfd_<polarization> ('ez' / 'hz'): the scalar Helmholtz equation of E_z or H_z on the Yee
    cells (element_order 0: harmonic.py header) or on Lagrange triangles of element_order 1 / 2 (fem_fdfd header);
    eigen: the source-free problem of a resonance search (eigenfrequency.py sign: A = -K + k_t^2 M); polar: (r, phi)
    cells (_polar_helmholtz)."""
    if polarization not in ('ez', 'hz'):
        raise ValueError(f"helmholtz_formulation: polarization must be 'ez' or 'hz', got {polarization!r}")
    ez = polarization == 'ez'
    field, face, cell = ((r'E_{z}', r'\frac{1}{\mu}', r'\varepsilon(\omega)') if ez else
                         (r'H_{z}', r'\frac{1}{\varepsilon}', r'\mu'))
    k = 'k' if eigen else 'k_{0}'
    rhs = '0' if eigen else (r'j \omega \mu_{0} J_{z}' if ez else 'f')
    if ez:
        operator = (rf'\frac{{\partial}}{{\partial x}} \left( {face} \frac{{\partial {field}}}{{\partial x}} \right) '
                    rf'+ \frac{{\partial}}{{\partial y}} \left( {face} \frac{{\partial {field}}}{{\partial y}} '
                    r'\right)')
    else:
        operator = (rf'\frac{{\partial}}{{\partial x}} \left( \frac{{1}}{{\varepsilon_{{yy}}}} '
                    rf'\frac{{\partial {field}}}{{\partial x}} \right) + \frac{{\partial}}{{\partial y}} '
                    rf'\left( \frac{{1}}{{\varepsilon_{{xx}}}} \frac{{\partial {field}}}{{\partial y}} \right)')
    equation = rf'{operator} + {k}^{{2}} {cell} {field} &= {rhs} \\ {_PERMITTIVITY} \\ {_STRETCH}'
    symbols = ((field, ('electric' if ez else 'magnetic') + ' field along z, out of the drawing plane: the unknown'),)
    if not ez:
        symbols += ((r'\varepsilon_{xx}, \varepsilon_{yy}', 'permittivity felt by E_x and by E_y'),)
    symbols += _MATERIAL + (_PHASOR,)
    if eigen:
        symbols += (_EIGEN_SYMBOLS[0],)
    elif ez:
        symbols += ((r'J_{z}', 'current density of the sources [A/m^2]'),)
    else:
        symbols += ((r'f', 'the sources: magnetic currents along z and the curl of the in-plane electric currents'),)
    weight, mass = (r'1 / \mu', r'\varepsilon') if ez else (r'1 / \varepsilon', r'\mu')
    if element_order:
        matrix = (rf'K_{{ij}} &= \int {weight} \, \nabla \varphi_{{i}} \cdot \nabla \varphi_{{j}} \, dA, \qquad '
                  rf'M_{{ij}} = \int {mass} \, \varphi_{{i}} \varphi_{{j}} \, dA \\ '
                  + (r'K \mathbf{u} &= k^{2} M \mathbf{u}' if eigen else r'\left( K - k_{0}^{2} M \right) \mathbf{u} '
                                                                           r'&= \mathbf{f}'))
        matrix_symbols = (
            (r'\varphi_{i}', ('linear' if element_order == 1 else 'quadratic') + ' function that is 1 at node i (of a '
                             'triangle corner or edge middle) and 0 at the others'),
            (r'K, M', 'stiffness (how the field bends) and mass (how the material stores energy) matrices'),
            (r'\mathbf{u}', f'the values of {"E_z" if ez else "H_z"} at the nodes'),
            (r'\mathbf{f}' if not eigen else 'k', 'the sources weighted by each function' if not eigen
             else 'the unknown complex wavenumber of a resonance'))
        diagram = f'fem_p{int(element_order)}'
    else:
        stencil = (rf'\frac{{1}}{{\Delta x}} \left( W_{{i+1/2}} \frac{{u_{{i+1,j}} - u_{{i,j}}}}{{\Delta x}} - '
                   rf'W_{{i-1/2}} \frac{{u_{{i,j}} - u_{{i-1,j}}}}{{\Delta x}} \right) + \left( \ldots \right)_{{y}} '
                   rf'+ {k}^{{2}} c_{{i,j}} u_{{i,j}} &= {"0" if eigen else "b_{i,j}"}')
        system = (r'K &= -\left( D_{x}^{e} W D_{x}^{h} + D_{y}^{e} W D_{y}^{h} \right), \qquad M = \mathrm{diag}(c), '
                  r'\qquad K \mathbf{u} = k^{2} M \mathbf{u}' if eigen else
                  r'A \mathbf{u} &= \mathbf{b}, \qquad A = D_{x}^{e} W D_{x}^{h} + D_{y}^{e} W D_{y}^{h} + k_{0}^{2} '
                  r'\, \mathrm{diag}(c)')
        matrix = rf'{stencil} \\ {system}'
        matrix_symbols = (
            (r'u_{i,j}', f'{"E_z" if ez else "H_z"} in cell (i, j): one unknown per cell'),
            (r'W', '1 / mu on the face between two cells' if ez else
             '1 / epsilon_yy on the faces between neighbours along x (where E_y sits), 1 / epsilon_xx on those '
             'along y (where E_x sits)'),
            (r'c', f'{"epsilon" if ez else "mu"} of the cell'),
            (r'D^{h}, D^{e}', 'differences from the cell centres to the faces between them and back (divided by the '
                              'stretched width s dx in the absorbing layers)'),
            (r'\mathbf{b}' if not eigen else 'K, M', 'the sources of each cell' if not eigen
             else 'the derivative part and the material part of the matrix'))
        diagram = f'yee_cell:pol={polarization},time=no'   # one unknown per cell centre, the faces between
    formulation = Formulation(equation=equation, symbols=symbols, diagram=diagram, matrix=matrix,
                              matrix_symbols=matrix_symbols, matrix_diagram=diagram,
                              fields=_H_FROM_E if ez else _E_FROM_H, fields_symbols=_FIELDS_SYMBOLS)
    if polar and not element_order:
        return _polar_helmholtz(formulation, polarization, k, rhs, '0' if eigen else 'b_{i,j}')
    return formulation


_CURL_CURL = r'\nabla \times \left( \frac{1}{\mu} \nabla \times \mathbf{E} \right) - '


def curl_curl_formulation(*, eigen=False, element_order=0, azimuthal_order=None, k_z=None,
                          boundary_terms=False) -> Formulation:
    """Formulation of a full-vector electric-field solve: em_fdfd_3d on Yee cells (element_order 0: fdfd3d header) or
    Nedelec tetrahedra of element_order 1 / 2 (fem3d / fem_driven3d headers; boundary_terms: port and wall terms),
    em_fdfd_bor (azimuthal_order: an int, or a tuple of summed orders; body_of_revolution header) or em_fdfd_conical
    (k_z [rad/m]: conical header); eigen: the source-free problem of a resonance search."""
    k = 'k' if eigen else 'k_{0}'
    rhs = '0' if eigen else r'-j \omega \mu_{0} \mathbf{J}'
    lines = [rf'{_CURL_CURL}{k}^{{2}} \varepsilon(\omega) \mathbf{{E}} &= {rhs}']
    symbols = [(r'\mathbf{E}', 'electric field, three components: the unknown')]
    if azimuthal_order is not None:
        lines.append(r'\mathbf{E}(r, \varphi, z) &= \mathbf{E}_{m}(r, z) \, e^{-j m \varphi}, \qquad '
                     r'\frac{\partial}{\partial \varphi} \to -j m')
        orders = (azimuthal_order if isinstance(azimuthal_order, tuple) else (azimuthal_order,))
        symbols.append((r'm', 'azimuthal order: how many times the field repeats around the axis (here '
                              + ', '.join(str(abs(int(order))) for order in orders) + ')'))
    if k_z is not None:
        lines.append(r'\mathbf{E}(x, y, z) &= \mathbf{E}(x, y) \, e^{-j k_{z} z}, \qquad \frac{\partial}{\partial z} '
                     r'\to -j k_{z}')
        symbols.append((r'k_{z}', f'wavenumber along z, the same in every solve ({float(k_z):.6g} rad/m)'))
    lines += [_PERMITTIVITY, _STRETCH]
    symbols += list(_MATERIAL) + [_PHASOR]
    symbols.append(_EIGEN_SYMBOLS[0] if eigen else (r'\mathbf{J}', 'current density of the sources [A/m^2]'))
    if element_order:
        matrix = (r'K_{ij} &= \int \frac{1}{\mu} \left( \nabla \times \mathbf{W}_{i} \right) \cdot \left( \nabla '
                  r'\times \mathbf{W}_{j} \right) dV, \qquad M_{ij} = \int \varepsilon \, \mathbf{W}_{i} \cdot '
                  r'\mathbf{W}_{j} \, dV \\ '
                  + (r'K \mathbf{u} &= k^{2} M \mathbf{u}' if eigen else
                     r'\left( K - k_{0}^{2} M' + (r' + \sum_{b} B_{b}' if boundary_terms else '')
                     + r' \right) \mathbf{u} &= \mathbf{f}'))
        matrix_symbols = [
            (r'\mathbf{W}_{i}', ('a vector function along edge i of the tetrahedra' if element_order == 1 else
                                 'a vector function on an edge or face of the tetrahedra (two per edge, two per face)')
             + ': its number u_i is the field along that edge'),
            (r'K, M', 'curl (how the field circulates) and mass (how the material stores energy) matrices')]
        if boundary_terms and not eigen:
            matrix_symbols.append((r'B_{b}', 'terms of the ports and walls on the boundary'))
        matrix_symbols.append((r'\mathbf{f}', 'the sources weighted by each function') if not eigen
                              else (r'k', 'the unknown complex wavenumber of a resonance'))
        diagram = 'nedelec_edge' + (f':order={int(element_order)}' if element_order != 1 else '')
    elif azimuthal_order is not None:
        matrix = (r'A &= C^{T} \, \mathrm{diag}\left( \frac{V_{H}}{\mu} \right) C - k^{2} \, \mathrm{diag}\left( '
                  r'V_{E} \, \varepsilon \right)' if eigen else
                  r'A \mathbf{u} &= \mathbf{b}, \qquad A = C^{T} \, \mathrm{diag}\left( \frac{V_{H}}{\mu} \right) C - '
                  r'k_{0}^{2} \, \mathrm{diag}\left( V_{E} \, \varepsilon \right)')
        matrix_symbols = [
            (r'\mathbf{u}', 'E_r, -j E_phi and E_z on their places of the (r, z) cells'),
            (r'C', 'the curl of order m as differences between neighbouring unknowns (real numbers)'),
            (r'V_{E}, V_{H}', 'ring volume per radian around the axis of each E and H place: r times the cell area')]
        if not eigen:
            matrix_symbols.append((r'\mathbf{b}', 'the sources of each place'))
        diagram = 'bor_half_plane' + (f':m={abs(int(azimuthal_order))}' if isinstance(azimuthal_order, int) else '')
    elif k_z is not None:
        matrix = (r'C_{E} &= \left( 0, \; j k_{z}, \; D_{y} \,|\, -j k_{z}, \; 0, \; -D_{x} \,|\, -D_{y}, \; D_{x}, '
                  r'\; 0 \right) \\ '
                  + (r'C_{H} \, \mathrm{diag}\left( \mu^{-1} \right) C_{E} \, \mathbf{u} &= k^{2} \, '
                     r'\mathrm{diag}(\varepsilon) \, \mathbf{u}' if eigen else
                     r'\left( k_{0}^{2} \, \mathrm{diag}(\varepsilon) - C_{H} \, \mathrm{diag}\left( \mu^{-1} \right) '
                     r'C_{E} \right) \mathbf{u} &= \mathbf{b}'))
        matrix_symbols = [
            (r'\mathbf{u}', 'E_x, E_y, E_z on their faces and centres of the cells'),
            (r'C_{E}, C_{H}', 'the curl as a 3 x 3 block matrix (rows separated by |): differences D across the '
                              'cells, j k_z along z'),
            (r'\mathbf{b}', 'the sources of each place')]
        diagram = 'yee_cell:pol=3d'
    else:
        matrix = (r'K &= C_{h} \, \mathrm{diag}\left( \mu^{-1} \right) C_{e}, \qquad M = \mathrm{diag}(\varepsilon), '
                  r'\qquad K \mathbf{u} = k^{2} M \mathbf{u}')
        matrix_symbols = [
            (r'\mathbf{u}', 'one E component on every cell face (E_x on the x faces, ...)'),
            (r'C_{e}, C_{h}', 'the curl as differences: E around a cell edge gives H there, H around a face gives E'),
            (r'K, M', 'curl part and material part of the matrix')]
        diagram = 'yee_cell:pol=3d'
    return Formulation(equation=r' \\ '.join(lines), symbols=tuple(symbols), diagram=diagram, matrix=matrix,
                       matrix_symbols=tuple(matrix_symbols), matrix_diagram=diagram, fields=_H_FROM_E,
                       fields_symbols=_FIELDS_SYMBOLS)


# fem_bor header (per radian, fields ~ exp(j omega t - j m phi), w = r u, u = -j E_phi; unconjugated Galerkin)
_FEM_BOR_MATRIX = (r'K &= \int \left( \nu \frac{\mathbf{G} \cdot \mathbf{G}}{r} + \nu r \left( \frac{\partial E_{z}}'
                   r'{\partial r} - \frac{\partial E_{r}}{\partial z} \right)^{2} \right) dr \, dz, \qquad \mathbf{G} '
                   r'= \nabla w + m \mathbf{e} \\ M &= \int \left( r \left( \varepsilon_{rr} E_{r}^{2} + '
                   r'\varepsilon_{zz} E_{z}^{2} \right) + \frac{\varepsilon_{\varphi \varphi} w^{2}}{r} \right) dr \, '
                   r'dz, \qquad K \mathbf{x} = k^{2} M \mathbf{x}')
_FEM_BOR_SYMBOLS = (
    (r'\mathbf{e}', '(E_r, E_z): numbers on the triangle edges (and inside the triangles when quadratic)'),
    (r'w', 'r times -j E_phi: numbers on the nodes (0 on the axis)'),
    (r'\mathbf{G}', 'grad w + m e: the part of the curl that points out of the drawn half-plane'),
    (r'\varepsilon_{rr}, \varepsilon_{zz}, \varepsilon_{\varphi \varphi}', 'permittivity along r, along z and around '
                                                                         'the axis'),
    (r'\nu', '1 / mu; the squares are written for real fields, the code multiplies trial and test functions without '
             'complex conjugation'),
    (r'k', 'the unknown complex wavenumber of a resonance'))


def bor_formulation(orders, *, eigen=False, element_order=0) -> Formulation:
    """curl_curl_formulation of em_fdfd_bor for the azimuthal `orders` (a tuple: one order, or several summed or
    searched one after another); element_order 1 / 2: the fem_bor matrix (its header) on triangles of that degree,
    0: Yee cells."""
    orders = tuple(abs(int(order)) for order in orders)
    if not orders:
        raise ValueError('bor_formulation needs at least one azimuthal order')
    formulation = curl_curl_formulation(eigen=eigen, azimuthal_order=orders[0] if len(orders) == 1 else orders)
    if not element_order:
        return formulation
    if element_order not in (1, 2):
        raise ValueError(f'BOR element_order {element_order!r}: 0 (Yee cells), 1 or 2')
    diagram = f'fem_p{int(element_order)}'
    return replace(formulation, matrix=_FEM_BOR_MATRIX, matrix_symbols=_FEM_BOR_SYMBOLS, matrix_diagram=diagram,
                   diagram=diagram)


# A diagonal D_s with D_s A complex symmetric (fdfd_2d._symmetrizer: stretched cell areas; fdfd3d: stretched dual
# volumes; conical._symmetrizer): an LDL^T back end factorises D_s A (D_s A x = D_s b, the same solution); SuperLU
# factorises A itself (LU)
CELL_AREAS = 'the cell areas, stretched in the absorbing layers'       # fdfd_2d._symmetrizer
DUAL_AREAS = 'the dual areas of each unknown, stretched in the absorbing layers'   # conical._symmetrizer
DUAL_VOLUMES = 'the dual cell volumes, stretched in the absorbing layers'   # fdfd3d


def symmetrized_text(symmetrizer) -> str:
    """The sentence of a factorise step whose LDL^T is of D_s A, D_s = `symmetrizer` (what the diagonal holds)."""
    return (f' Each row is first multiplied by {symmetrizer} (D_s): that makes the matrix symmetric, so the cheaper '
            'symmetric factorisation applies, with the same solution.')


def symmetrizer_symbol(symmetrizer) -> tuple:
    """The (TeX, meaning) pair of D_s."""
    return (r'D_{s}', f'diagonal of {symmetrizer}: the row scaling that makes the matrix symmetric')


_FACTOR_SYMBOLS = ((r'L', 'lower triangular factor'), (r'D', 'diagonal (or small 2 x 2 blocks)'))


def symmetrized_factorise(factorise, symmetrizer) -> MethodStep:
    """A driven factorise step (solve_steps.direct_solve_steps) with the D_s sentence and equation when it is an
    LDL^T of D_s A (`symmetrizer` = what D_s holds; '' = the matrix itself: unchanged)."""
    if not symmetrizer or 'ldlt' not in factorise.terms:
        return factorise
    return replace(factorise, text=factorise.text + symmetrized_text(symmetrizer),
                   equation=r'D_{s} A \mathbf{x} &= D_{s} \mathbf{b}, \qquad D_{s} A = L D L^{T}',
                   symbols=(symmetrizer_symbol(symmetrizer),) + _FACTOR_SYMBOLS)


_REDUCED_EQUATION = (r'\mathbf{u} &\approx V \mathbf{y}, \qquad \mathbf{y} \text{ makes } | A V \mathbf{y} - '
                     r'\mathbf{b} | \text{ smallest} \\ \frac{| \mathbf{b} - A V \mathbf{y} |}{| \mathbf{b} |} '
                     r'&\le \text{tolerance} \Rightarrow \text{accepted}')
_REDUCED_SYMBOLS = (
    (r'V', 'the solutions kept so far, one column each'),
    (r'\mathbf{y}', 'how much of each kept solution the mix takes'),
    (r'A, \mathbf{b}', 'the matrix and the sources at the new wavelength'),
    (r'| \mathbf{b} |', 'length of a vector: the square root of the sum of its squared magnitudes'))
_ADJOINT_EQUATION = (r'A^{T} \lambda &= \frac{\partial F}{\partial \mathbf{u}}, \qquad \frac{dF}{dp} = -2 \, '
                     r'\mathrm{Re} \left( \lambda^{T} \frac{\partial A}{\partial p} \mathbf{u} \right)')
_ADJOINT_SYMBOLS = (
    (r'F', 'the objective (a power or flux through a monitor)'),
    (r'\lambda', 'the adjoint field: how strongly each unknown influences F'),
    (r'p', 'a design value, e.g. the permittivity of one cell'),
    (r'\partial A / \partial p', 'how the matrix changes with it: for E_z only the cell term k_0^2 epsilon'))


def wavelength_text(wavelengths) -> str:
    """'1550 nm' for one wavelength [m], 'each of the 41 wavelengths (1500 to 1600 nm)' for several."""
    values = sorted(float(value) for value in wavelengths)
    if not values:
        return 'the study wavelengths'
    if len(values) == 1:
        return f'{values[0] * 1e9:.6g} nm'
    return f'each of the {len(values)} wavelengths ({values[0] * 1e9:.6g} to {values[-1] * 1e9:.6g} nm)'


def rebuild_occasion(context, n_wavelengths) -> str:
    """When the model's study changes a driven matrix while its wavelength stays (the cases of
    memory_estimates.later_factorisations at one wavelength), completing 'the matrix changes ...'; '' = never (one
    solve, or a new wavelength at every solve). A kept SuperLU / MUMPS / PARDISO factor then preconditions GMRES
    (fdfd_2d, host_fdfd: recyclable at an unchanged omega), a cuDSS factor is refactorised."""
    study = context.spec.study
    if study.type == FREQUENCY_DOMAIN_STUDY and int(n_wavelengths) > 1:
        return ''
    if study.type == TIME_DEPENDENT_STUDY:
        return 'whenever the coupled materials change'
    if study.type == OPTIMIZATION_STUDY:
        return 'at every design iteration'
    if reused_sweep(context.spec) is not None:
        return 'at every sweep value'
    return ''


def recycles(back_end, occasion) -> bool:
    """Whether a driven solve on `back_end` re-solves the changed matrices of `occasion` (rebuild_occasion) by GMRES on
    its kept factor (sparse_direct.HOST_FACTOR_BACK_ENDS: SuperLU, MUMPS, PARDISO) instead of refactorising."""
    return bool(occasion) and back_end in HOST_FACTOR_BACK_ENDS


def factorised_when(context, n_wavelengths, reduced=False, recycled=False) -> str:
    """How often a driven solve factorises in the model's study, completing 'Factorise the matrix ...' (the cases of
    memory_estimates.later_factorisations); recycled: later matrices at the same wavelength are re-solved by GMRES on
    the kept factor (recycles), which is refactorised only where that falls short."""
    study = context.spec.study
    if study.type == FREQUENCY_DOMAIN_STUDY and int(n_wavelengths) > 1:
        return 'where the reduced sweep falls short' if reduced else 'at every wavelength'
    occasion = rebuild_occasion(context, n_wavelengths)
    if occasion and recycled:
        return 'once, later only where GMRES on it falls short'
    if study.type == TIME_DEPENDENT_STUDY:
        return f'again {occasion}'
    return occasion or 'once'


def _assemble_text(unknowns, row_entries, wavelengths, lead="Maxwell's equations link"):
    return (f'{lead} each of the {int(unknowns):,} unknowns to its neighbours, which gives one large, mostly empty '
            f'matrix (about {row_entries:g} entries per row), filled with the material values at '
            f'{wavelength_text(wavelengths)}.')


def driven_direct_method(*, field, unknowns, unknowns_text, row_entries, wavelengths, factorised, role, back_end,
                         symmetric, assembled, factor, solve=(), solution=(), assembly_work=(), assembly_extra=(),
                         assembly_lead="Maxwell's equations link", assembly_terms=(), set_up_extra='', reduced=(),
                         reduced_basis=0, adjoint=None, adjoint_factored=False, adjoint_refactored=False, scan=(),
                         fields_text='', solve_text='', formulation=NO_FORMULATION, symmetrizer='',
                         recycled='') -> SolveMethod:
    """SolveMethod of a driven frequency-domain solve on one sparse direct factor of the solver job `role` (the FDFD
    and BOR physics): field = what the unknowns are ('electric field E_z'), unknowns_text = where their numbers sit,
    wavelengths [m] solved, factorised = factorised_when; the labels (or HeldObjects) of the memory items the assembly,
    the factorisation, one solve and the shown fields create; reduced (labels): a reduced wavelength sweep of at most
    reduced_basis solutions; adjoint (labels, None = no adjoint objective; adjoint_factored: the transpose has a factor
    of its own; adjoint_refactored: the one cuDSS LU is refactorised in place for the transpose and back, fdfd_2d.
    _transposed_solve); scan: a Brillouin scan's labels; assembly_work / assembly_extra: the run-time labels of the
    assembly (always / in some runs); formulation: the teaching fields (Formulation); symmetrizer: what the diagonal
    D_s of an LDL^T of D_s A holds ('' = the matrix itself is factorised); recycled: the rebuild_occasion whose
    changed matrices GMRES re-solves on the kept factor (recycles; '' = none: pass factorised_when(recycled=) alike)."""
    steps = [MethodStep('assemble', 'Turn the equations into one matrix',
                        _assemble_text(unknowns, row_entries, wavelengths, assembly_lead), terms=tuple(assembly_terms),
                        creates=tuple(assembled), work=tuple(assembly_work), also_work=tuple(assembly_extra),
                        equation=formulation.matrix, symbols=formulation.matrix_symbols,
                        diagram=formulation.matrix_diagram)]
    if reduced:
        steps.append(MethodStep(
            'reduced', 'Try the earlier solutions first (reduced sweep)',
            f'At each wavelength the best mix of the solutions found so far (at most {int(reduced_basis)}) is tried '
            'first. Only where it misses the tolerance is the matrix factorised and solved; that solution joins the '
            'mix.', terms=('reduced_basis',), creates=tuple(reduced), equation=_REDUCED_EQUATION,
            symbols=_REDUCED_SYMBOLS))
    factorise, solved = direct_solve_steps(
        role, back_end, symmetric=symmetric,
        solution=solve_text or f'The sources together give one right-hand side: one solve gives the {field} in every '
                               'cell.',
        factor=factor, solve=solve, factorised=factorised)
    solved = replace(solved, also_work=(*solved.also_work, RECYCLED_ITERATIONS_ITEM))   # em_fdfd_ez / hz designs, steps
    steps += [symmetrized_factorise(factorise, symmetrizer), solved]
    if recycled:
        steps.append(recycled_gmres_step(role, occasion=recycled))
    steps.append(MethodStep('fields', 'Write the fields back to the mesh',
                            fields_text or f'The solution becomes the {field} on the mesh, with the fields between the '
                                           'cells and the absorbed power: the result you plot.',
                            creates=tuple(solution), equation=formulation.fields,
                            symbols=formulation.fields_symbols))
    if adjoint is not None:
        steps.append(MethodStep(
            'adjoint', 'Solve the adjoint problem (adjoint method)',
            ('For the gradient of the objective, the transposed matrix is factorised as well and solved once.'
             if adjoint_factored else
             'For the gradient of the objective, the factors are refactorised in place for the transposed matrix '
             '(the graphics-card library has no transposed solve of an LU; the pattern is the same) and solved once; '
             'the next solve of the matrix refactorises them back.' if adjoint_refactored else
             'For the gradient of the objective, one more solve with the same factors, transposed.')
            + ' It gives the change of the objective with every cell at once.',
            role=role, terms=('adjoint',), creates=tuple(adjoint), equation=_ADJOINT_EQUATION,
            symbols=_ADJOINT_SYMBOLS))
    if scan:
        steps.append(MethodStep('scan', 'Solve again for each beam position (Brillouin scan)',
                                'Each further position of the focused beam is one more solve with the kept factors; '
                                'its fields are handed to the Brillouin calculation.', role=role, creates=tuple(scan)))
    set_up = (f'The {field} is {unknowns_text}: {int(unknowns):,} unknowns. {set_up_extra}No matrix is built yet: the '
              'study assembles it at its first solve.')
    return SolveMethod(tuple(steps), set_up=set_up, equation=formulation.equation, symbols=formulation.symbols,
                       diagram=formulation.diagram)


# em_fdfd_sphere (spherical_multipoles header): one radial equation per multipole term, P1 between the radial nodes
_SPHERE_EQUATION = (r'-\frac{d}{dr} \left( p \frac{dy}{dr} \right) + \frac{l (l + 1)}{r^{2}} q \, y &= k_{0}^{2} '
                    r'm \, y \\ y(R) &\propto \xi_{l}(k_{e} R) = k_{e} R \, h_{l}^{(2)}(k_{e} R) \quad '
                    r'\text{(outgoing wave beyond the last shell)}')
_SPHERE_SYMBOLS = (
    (r'l', 'order of the multipole term: 1 dipole, 2 quadrupole, ...'),
    (r'y', 'r times the field of the term along the sphere (E for magnetic terms, H for electric terms)'),
    (r'p, q, m', 'material factors: p = q = 1 / mu, m = epsilon for magnetic terms; 1 / epsilon and mu for '
                 'electric terms'),
    (r'h_{l}^{(2)}', 'outgoing spherical Hankel function: the exact wave leaving the outer sphere, no absorbing '
                     'layer needed'),
    (r'k_{e}', 'wavenumber in the medium beyond the outer sphere: its index times the vacuum wavenumber'))
_SPHERE_MATRIX = (r'-\frac{p_{i-1/2}}{h_{i-1/2}} \left( y_{i-1} - y_{i} \right) - \frac{p_{i+1/2}}{h_{i+1/2}} \left( '
                  r'y_{i+1} - y_{i} \right) + \left( \frac{l (l + 1)}{r_{i}^{2}} Q_{i} - k_{0}^{2} M_{i} \right) y_{i} '
                  r'&= f_{i}')
_SPHERE_MATRIX_SYMBOLS = (
    (r'y_{i}', 'value at radial node i: three entries per row (the node and its two neighbours)'),
    (r'h_{i+1/2}, p_{i+1/2}', 'width and material factor of the shell between nodes i and i + 1'),
    (r'Q_{i}, M_{i}', 'q and m summed over the half shells either side of node i'),
    (r'f_{i}', 'the source: the incoming plane wave at the outer node, or a dipole near its node'))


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
                   terms=('multipole',), creates=tuple(assembled), equation=_SPHERE_MATRIX,
                   symbols=_SPHERE_MATRIX_SYMBOLS, diagram=f'multipoles:shells={int(n_shells)},terms={int(n_terms)}'),
        MethodStep('factorise', f"Factorise each term's matrix {factorised} (LU)",
                   "The term's matrix is split into triangular factors on the processor; they are freed once its "
                   'solves are done.', role='linear', terms=('lu',),
                   creates=tuple(HeldObject(label, until='solve') for label in factor),
                   work=(SPHERE_TERM_SOLVE_ITEM,), equation=r'A &= L U', diagram='factorisation'),
        MethodStep('solve', 'Solve with the factors',
                   'One solve per kind of source (plane wave, radial or tangential dipoles) gives the field of the '
                   'term along the radius.', role='linear', creates=tuple(solutions)),
        MethodStep('fields', 'Add the terms into the fields on the mesh',
                   'The terms are summed shell by shell into the fields and the absorbed power, drawn at every angle '
                   'of the mesh: the result you plot. The outgoing part of each term gives its share of the '
                   'scattering (Mie coefficients).',
                   equation=r'C_{\mathrm{sca}} &= \frac{2 \pi}{k^{2}} \sum_{l} (2 l + 1) \left( |a_{l}|^{2} + '
                            r'|b_{l}|^{2} \right)',
                   symbols=((r'a_{l}, b_{l}', 'outgoing amplitude of the electric and the magnetic term of order l, '
                                              'per unit incoming amplitude'),
                            (r'C_{\mathrm{sca}}', 'scattering cross-section of the sphere [m^2]'))),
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
                                     f'{int(n_terms)} terms. No matrix is built yet: the study assembles each term.',
                       equation=_SPHERE_EQUATION, symbols=_SPHERE_SYMBOLS + (_PHASOR,),
                       diagram=f'multipoles:shells={int(n_shells)},terms={int(n_terms)}')


def sphere_resonance_method(*, n_shells, nodes, n_terms, target_wavelength, n_resonances, n_wanted, n_basis,
                            radiation, assembled, factor, basis, kept_vectors, shown) -> SolveMethod:
    """SolveMethod of em_fdfd_sphere's eigen solve (fdfd_sphere.solve_eigenfrequencies, solve_term_resonances): per
    term its matrix, a shift-invert ARPACK search of n_wanted eigenpairs on its own LU factor (freed after the search)
    and, with a radiation end (radiation), the refinement of each candidate with the exact outgoing-wave condition, one
    LU of T(k) per round (refine_resonance); item labels per step (factor: one tridiagonal LU at a time, the search's
    and then each round's, so it is held through refine)."""
    wavelength = wavelength_text((target_wavelength,))
    refine = MethodStep('refine', 'Correct each resonance with the exact open boundary',
                        'Each candidate frequency is corrected in a few rounds until the field leaves the outer '
                        "sphere exactly as an outgoing wave: each round factorises the term's matrix with that "
                        'boundary at the latest frequency, solves once and frees the factor again. Candidates that do '
                        'not settle are dropped.',
                        role='eigen', terms=('lu',), work=(SPHERE_REFINE_ITEM,),
                        equation=r"\frac{y'(R)}{y(R)} &= k_{e} \, \frac{\xi_{l}'(k_{e} R)}{\xi_{l}(k_{e} R)}, "
                                 r"\qquad k_{e} = n_{e} k",
                        symbols=((r"y'(R) / y(R)", 'how the term changes at the outer radius R'),
                                 (r'\xi_{l}', 'the outgoing wave of order l; its slope depends on k, which is why the '
                                              'candidate is corrected in a few rounds'),
                                 (r'n_{e}', 'refractive index of the medium beyond the outer sphere')))
    steps = (
        MethodStep('assemble', 'Turn each multipole term into one matrix',
                   f'The materials of the {int(n_shells):,} shells at {wavelength} give each term a small matrix with '
                   f'three entries per row ({int(nodes):,} unknowns along the radius). The {int(n_terms)} terms are '
                   'searched one after another.',
                   terms=('multipole',), creates=tuple(assembled), work=(SPHERE_TERM_ASSEMBLY_ITEM,),
                   equation=_SPHERE_MATRIX.replace('f_{i}', '0'), symbols=_SPHERE_MATRIX_SYMBOLS[:3],
                   diagram=f'multipoles:shells={int(n_shells)},terms={int(n_terms)}'),
        MethodStep('transform', f'What is searched: resonances near {wavelength}',
                   (f'For each term, the {int(n_resonances)} resonances nearest {wavelength}.'
                    if int(n_resonances) != 1 else f'For each term, the resonance nearest {wavelength}.')
                   + f' The solver looks for {int(n_wanted)} candidates per term.'
                   + (' The open boundary in K is taken at the target wavenumber here; the last step corrects it.'
                      if radiation else ''), role='eigen', terms=('eigenvector', 'shift_invert'),
                   equation=_SHIFT_INVERT_EQUATION, symbols=_SHIFT_INVERT_SYMBOLS, diagram='eigen_spectrum'),
        MethodStep('iterate', 'Iterate towards the resonances of each term (Arnoldi, ARPACK)',
                   "The term's matrix is factorised once; starting from a random field, solves with the factors "
                   f'bring the resonances out round by round, with up to {int(n_basis)} fields kept as the basis. The '
                   'factors are freed when the search ends.',
                   role='eigen', terms=('lu', 'arnoldi'),
                   creates=tuple(HeldObject(label, until='refine' if radiation else 'iterate') for label in factor)
                   + tuple(HeldObject(label, until='iterate') for label in basis),
                   work=(SPHERE_TERM_EIGEN_ITEM,), also_work=() if radiation else (SPHERE_REFINE_ITEM,),
                   equation=_APPLICATION_EQUATION['shift_invert'], symbols=_APPLICATION_SYMBOLS,
                   diagram='iteration'),
    ) + ((refine,) if radiation else ()) + (
        MethodStep('fields', 'Write the fields back to the mesh',
                   'The chosen resonance becomes the fields on the mesh: the result you plot. Choosing another '
                   'resonance repeats only this step.',
                   creates=(HeldObject(kept_vectors),) + tuple(HeldObject(label, until='fields') for label in shown)),
    )
    return SolveMethod(steps, set_up=f'Each multipole term is one number per radial node: {int(nodes):,} unknowns, '
                                     f'{int(n_terms)} terms. No matrix is built yet: the study assembles each term.',
                       equation=_SPHERE_EQUATION.replace('k_{0}^{2}', 'k^{2}'), symbols=_SPHERE_SYMBOLS
                       + (_EIGEN_SYMBOLS[0],), diagram=f'multipoles:shells={int(n_shells)},terms={int(n_terms)}')


# ---- the resonance search (eigenfrequency.solve_resonances; memory_estimates.resonance_search_method) ----------------
# eigenfrequency.py header: A = -K + k_t^2 M at the target, B = -M; an own factor (eigenfrequency, eigs_shifted /
# eigsh_shifted of the sphere and FEM searches) is of K - sigma M, sigma = k_t^2 (1 + 10^SHIFT_OFFSET_EXPONENT)
# (memory_estimates checks the exponent against SHIFT_RELATIVE_OFFSET and EIGSH_SHIFT_RELATIVE_OFFSET), so
# 'shift_invert' theta = 1 / (k^2 - sigma), 'squared_cayley' theta = sigma k^2 / (k^2 - sigma)^2 (two solves each)
SHIFT_OFFSET_EXPONENT = -4
_SIGMA = rf'\sigma = k_{{t}}^{{2}} \left( 1 + 10^{{{SHIFT_OFFSET_EXPONENT}}} \right)'
_SHIFT_INVERT_EQUATION = (r'K \mathbf{u} &= k^{2} M \mathbf{u} \quad \Rightarrow \quad \left( K - \sigma M '
                          r'\right)^{-1} M \, \mathbf{u} = \theta \, \mathbf{u}, \qquad \theta = \frac{1}{k^{2} - '
                          rf'\sigma}}, \qquad {_SIGMA}')
_SHIFT_INVERT_SYMBOLS = (
    (r'k_{t}', 'wavenumber of the target wavelength, 2 pi / wavelength'),
    (r'\sigma', f'the shift: k_t^2 moved a relative 1e{SHIFT_OFFSET_EXPONENT} off the target, so a resonance exactly '
                'at the target cannot make K - sigma M singular'),
    (r'\theta', 'what the iteration sees: largest for the resonances nearest the target'),
    (r'K, M', 'the derivative part and the material part of the matrix'))
SQUARED_CAYLEY_EQUATION = (r'\theta &= \frac{\sigma k^{2}}{\left( k^{2} - \sigma \right)^{2}} \qquad \text{(0 '
                           r'for the static solutions } k = 0 \text{)}')
_APPLICATION_EQUATION = {
    'shift_invert': r'\mathbf{w} &= \left( K - \sigma M \right)^{-1} M \, \mathbf{v}',
    'squared_cayley': (r'\mathbf{w} &= \sigma S \left( \mathbf{v} + \sigma S \mathbf{v} \right), \qquad '
                       r'S = \left( K - \sigma M \right)^{-1} M')}
_APPLICATION_SYMBOLS = (
    (r'\mathbf{v}', 'the newest field of the basis'),
    (r'\mathbf{w}', 'the next field: solves with the factors of K - sigma M, then made orthogonal to the basis'),
    (r'\sigma', 'the shift, just off the target k_t^2 (see what is searched)'))
_FILTER_EQUATION = (r'\omega &= c_{0} k, \qquad Q = \frac{\mathrm{Re} \, \omega}{2 \, \mathrm{Im} \, \omega}, \qquad '
                    r'\frac{\sum_{\mathrm{layers}} w_{i} |u_{i}|^{2}}{\sum_{i} w_{i} |u_{i}|^{2}} \le \frac{1}{2}')
_FILTER_SYMBOLS = (
    (r'Q', 'quality factor of the resonance (a radiating or lossy one has Im omega > 0)'),
    (r'w_{i} |u_{i}|^{2}', 'energy of unknown i; the fraction of it in the absorbing layers marks a false resonance '
                           'of the layers'))


# the step after them on the squared Cayley map (memory_estimates._low_search_step)
LOW_SEARCH_TEACHING = dict(
    equation=(r'\theta(\omega) &= \frac{\omega^{2} \omega_{t}^{2}}{\left( \omega^{2} - \omega_{t}^{2} \right)^{2}} \\ '
              r'\theta(\omega_{t} - R) &\ge \theta_{\mathrm{min}} \qquad \text{(nothing is missing)}'),
    symbols=((r'\theta_{\mathrm{min}}', 'the smallest size of theta among all candidates found, dropped ones included'),
             (r'\omega_{t}', 'angular frequency of the target'),
             (r'R', 'distance of the farthest resonance listed from the target, in angular frequency')))


def resonance_teaching(spectral_map) -> dict:
    """Teaching fields of the resonance search steps by key ('transform', 'factorise', 'iterate', 'filter') for a
    spectral map of eigenfrequency.SPECTRAL_MAPS."""
    if spectral_map not in _APPLICATION_EQUATION:
        raise ValueError(f'resonance_teaching: unknown spectral map {spectral_map!r}')
    transform = (dict(equation=rf'{_SHIFT_INVERT_EQUATION} \\ {SQUARED_CAYLEY_EQUATION}',
                      symbols=_SHIFT_INVERT_SYMBOLS) if spectral_map == 'squared_cayley' else
                 dict(equation=_SHIFT_INVERT_EQUATION, symbols=_SHIFT_INVERT_SYMBOLS))
    return {'transform': dict(transform, diagram='eigen_spectrum'),
            'iterate': dict(equation=_APPLICATION_EQUATION[spectral_map], symbols=_APPLICATION_SYMBOLS,
                            diagram='iteration'),
            'filter': dict(equation=_FILTER_EQUATION, symbols=_FILTER_SYMBOLS)}
