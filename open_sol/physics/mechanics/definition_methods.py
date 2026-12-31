"""Solve methods of the solid mechanics estimators (core.solve_method; model sub file "Solve methods"): the steps of a
static solve (assembled or matrix-free, CG or direct, Newton), a vibration-mode search (shift-invert, or the matrix-free
lowest modes) and a frequency response (direct or reduced sweeps, Brillouin drives), shared by the 2D and 3D, tensor and
element-mesh estimators, which hand each step the item tuples they book for it; the recipe labels the steps name."""
from dataclasses import dataclass, replace

from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...model.definition_helpers import frequency_response_values, study_frequencies
from ...model.schema import EIGENFREQUENCY_STUDY, OPTOMECHANICAL_STUDIES
from ...solvers.block_eigen import ITERATIONS_ITEMS as BLOCK_EIGEN_ITEMS
from ...solvers.solve_steps import (STIFFNESS_MASS_PENCIL, direct_solve_steps, frequency_sweep_steps,
                                    pcg_solve_steps, shift_invert_steps)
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


# ---- formulations: the variants of the same weak form the solid solves (callers pick one with formulation_of) ----
@dataclass(frozen=True)
class Formulation:
    """What the solid's unknowns and strain are: piezoelectric (piezo.py: a nodal potential joins, 2D tensor and
    tetrahedra), guided (guided_modes.py: an axial wavenumber), ring (-1 planar or 3D, 0 axisymmetric, m >= 1 the
    azimuthal order of fem.elasticity), mixed (fem.mixed_elasticity: Taylor-Hood u-p) and viscoelastic
    (viscoelastic.py: frequency-dependent moduli, frequency response only)."""
    piezoelectric: bool = False
    guided: bool = False
    ring: int = -1
    mixed: bool = False
    viscoelastic: bool = False

    def __post_init__(self):
        if int(self.ring) < -1:
            raise ValueError(f'ring must be -1 (planar), 0 (axisymmetric) or an azimuthal order >= 1, got {self.ring}')


PLAIN = Formulation()
# the material law of each governing equation in _SOLID_EQUATIONS (the variants rewrite it)
_LAWS = {'static': r'\sigma = \mathbf{C} \left( \varepsilon - \varepsilon_{\text{th}} \right)',
         'modes': r'\sigma = \mathbf{C} \varepsilon\left( \mathbf{u} \right)',
         'response': r'\sigma = \mathbf{C} \left( 1 + \mathrm{j} \eta \right) \varepsilon\left( \mathbf{u} \right)'}
_PIEZO_ROW = (r' \\ \nabla \cdot \mathbf{D} &= 0, \quad \mathbf{D} = \mathbf{e} \varepsilon + \epsilon \mathbf{E}, '
              r'\quad \mathbf{E} = -\nabla \phi')
_PIEZO_SYMBOLS = ((r'\phi, \mathbf{E}', 'electric potential and field'),
                  (r'\mathbf{D}', 'electric displacement (charge per area); no free charge inside the solid'),
                  (r'\mathbf{e}', 'piezoelectric constants [C/m^2]: stress per field and charge per strain'),
                  (r'\epsilon', 'permittivity at constant strain'))
_MIXED_LAW = (r'\sigma = 2 \tilde{G} \, \mathrm{dev} \, \varepsilon\left( \mathbf{u} \right) - p \mathbf{I}, \quad p = '
              r'-\tilde{K} \, \mathrm{tr} \, \varepsilon\left( \mathbf{u} \right)')
_MIXED_SYMBOLS = (('p', 'pressure, positive in compression: a second unknown, so a nearly incompressible material '
                        '(rubber, a liquid) does not lock'),
                  (r'\tilde{G}, \tilde{K}', 'complex shear and bulk moduli (G*, K*)'),
                  (r'\mathrm{dev} \, \varepsilon, \mathrm{tr} \, \varepsilon', 'shape change and volume change of the '
                                                                             'strain'))
_VISCOELASTIC_ROW = (r' \\ \tilde{G}\left( \omega \right) &= G_{0} \left( 1 + \mathrm{j} \eta \right) + \mathrm{j} '
                     r'\omega \mu_{s} + \sum_{i} G_{i} \frac{\mathrm{j} \omega \tau_{i}}{1 + \mathrm{j} \omega '
                     r'\tau_{i}}, \quad \tilde{K} \text{ alike}')
_VISCOELASTIC_SYMBOLS = ((r'G_{0}, \eta', 'static shear modulus and loss factor'),
                         (r'\mu_{s}', 'viscosity (a liquid)'),
                         (r'G_{i}, \tau_{i}', 'relaxing parts of the modulus and their relaxation times'))
_GUIDED_ROW = (r' \\ \mathbf{u} &= \left( u_{x}, u_{y}, -\mathrm{i} w \right) \mathrm{e}^{\mathrm{i} \left( k_{z} z - '
               r'\omega t \right)}')
_GUIDED_SYMBOLS = ((r'k_{z}', 'wavenumber along the waveguide (z): the setting; the modes are found at this k_z'),
                   (r'u_{x}, u_{y}, w', 'the three unknowns of every node in the cross-section; the axial one carries '
                                       '-i so that the matrices stay real'))
_AXISYMMETRIC_ROW = (r' \\ \varepsilon &= \left( \frac{\partial u_{r}}{\partial r}, \frac{\partial u_{z}}{\partial z}, '
                     r'\frac{u_{r}}{r}, \frac{\partial u_{r}}{\partial z} + \frac{\partial u_{z}}{\partial r} \right), '
                     r'\quad dV = 2 \pi r \, dr \, dz')
_AXISYMMETRIC_SYMBOLS = ((r'r, z', 'radius and axis of the body of revolution (the drawing is its half cross-section)'),
                         (r'\frac{u_{r}}{r}', 'hoop strain: a ring pushed outwards gets longer'),
                         ('dV', 'every integral runs over the whole ring'))
_AZIMUTHAL_ROW = (r' \\ u_{r} &= U_{r} \, \mathrm{cos} \, m \theta, \quad u_{z} = U_{z} \, \mathrm{cos} \, m '
                  r'\theta, \quad u_{\theta} = U_{\theta} \, \mathrm{sin} \, m \theta \\ \varepsilon_{\theta \theta} '
                  r'&= \frac{U_{r} + m U_{\theta}}{r}, \quad \gamma_{z \theta} = \frac{\partial U_{\theta}}{\partial '
                  r'z} - \frac{m U_{z}}{r}, \quad \gamma_{r \theta} = \frac{\partial U_{\theta}}{\partial r} - '
                  r'\frac{U_{\theta} + m U_{r}}{r}, \quad dV = \pi r \, dr \, dz')


def _azimuthal_symbols(order) -> tuple:
    return ((r'r, z, \theta', 'radius, axis and angle around the axis of the body of revolution'),
            ('m', f'azimuthal order {int(order)}: the number of waves around the ring'),
            (r'U_{r}, U_{z}, U_{\theta}', 'the three unknowns of every node of the cross-section'),
            ('dV', 'the integral of cos squared around the ring gives pi r'))


def formulation_of(*, piezoelectric=False, guided=False, ring=-1, viscoelastic=None) -> Formulation:
    """The Formulation of a solid (ring: -1 planar or 3D, else the azimuthal order, 0 = axisymmetric; viscoelastic:
    the estimators' viscoelastic facts, .mixed / .active)."""
    return Formulation(piezoelectric=bool(piezoelectric), guided=bool(guided), ring=int(ring),
                       mixed=bool(viscoelastic is not None and viscoelastic.mixed),
                       viscoelastic=bool(viscoelastic is not None and viscoelastic.active))


def _governing(kind, formulation) -> dict:
    """The governing equations of a solid solve of `kind` in `formulation` (_SOLID_EQUATIONS rewritten)."""
    teaching = _SOLID_EQUATIONS[kind]
    equation, symbols, law = teaching['equation'], teaching['symbols'], _LAWS[kind]
    if law not in equation:
        raise ValueError(f"solid '{kind}' equation lost its material law")
    if formulation.mixed:
        if kind != 'response':
            raise ValueError('the mixed u-p formulation is a frequency response formulation')
        equation, symbols = equation.replace(law, _MIXED_LAW), symbols + _MIXED_SYMBOLS
    if formulation.piezoelectric:
        equation = equation.replace(law, law + r' - \mathbf{e}^{T} \mathbf{E}') + _PIEZO_ROW
        symbols += _PIEZO_SYMBOLS
    if formulation.viscoelastic and kind == 'response':
        equation, symbols = equation + _VISCOELASTIC_ROW, symbols + _VISCOELASTIC_SYMBOLS
    if formulation.guided:
        equation, symbols = equation + _GUIDED_ROW, symbols + _GUIDED_SYMBOLS
    if formulation.ring == 0:
        equation, symbols = equation + _AXISYMMETRIC_ROW, symbols + _AXISYMMETRIC_SYMBOLS
    elif formulation.ring > 0:
        equation, symbols = equation + _AZIMUTHAL_ROW, symbols + _azimuthal_symbols(formulation.ring)
    return dict(equation=equation, symbols=symbols)


def _piezo_assembly(kind) -> dict:
    """Teaching fields of the coupled piezoelectric operator (piezo.py header; kind 'static', 'modes', 'response')."""
    if kind == 'static':
        rows = (r'\mathbf{K}_{uu} \mathbf{u} + \mathbf{K}_{u \phi} \phi &= \mathbf{f}, \quad \mathbf{K}_{u \phi}^{T} '
                r'\mathbf{u} - \mathbf{K}_{\phi \phi} \phi = -\mathbf{q}')
    elif kind == 'modes':
        rows = (r'\mathbf{K}_{uu} \mathbf{u} + \mathbf{K}_{u \phi} \phi &= \omega^{2} \mathbf{M} \mathbf{u}, \quad '
                r'\mathbf{K}_{u \phi}^{T} \mathbf{u} - \mathbf{K}_{\phi \phi} \phi = \mathbf{0}')
    else:
        rows = (r'\left( \left( 1 + \mathrm{j} \eta \right) \mathbf{K}_{uu} - \omega^{2} \mathbf{M} \right) '
                r'\hat{\mathbf{u}} + \mathbf{K}_{u \phi} \hat{\phi} &= \hat{\mathbf{f}}, \quad \mathbf{K}_{u \phi}^{T} '
                r'\hat{\mathbf{u}} - \left( 1 - \mathrm{j} \, \mathrm{tan} \, \delta \right) \mathbf{K}_{\phi \phi} '
                r'\hat{\phi} = -\hat{\mathbf{q}}')
    equation = (rows + r' \\ \mathbf{K}_{uu} &= \int \mathbf{B}^{T} \mathbf{C} \, \mathbf{B} \, dV, \quad '
                r'\mathbf{K}_{u \phi} = \int \mathbf{B}^{T} \mathbf{e}^{T} \nabla \mathbf{N} \, dV, \quad '
                r'\mathbf{K}_{\phi \phi} = \int \nabla \mathbf{N}^{T} \epsilon \, \nabla \mathbf{N} \, dV')
    symbols = ((r'\mathbf{u}, \phi', 'displacements and electric potential of every node'),
               (r'\mathbf{B}, \nabla \mathbf{N}', 'strain and gradient of the shape functions'),
               (r'\mathbf{K}_{u \phi}', 'piezoelectric coupling: the force of a potential, and (transposed) the charge '
                                       'of a strain'),
               (r'\mathbf{K}_{\phi \phi}', 'the capacitance of the shape functions'))
    if kind == 'static':
        symbols += ((r'\mathbf{q}', 'charge on the electrodes: a floating electrode gets its net charge, a voltage '
                                    'electrode holds its potential instead'),)
    elif kind == 'modes':
        symbols += ((r'\mathbf{M}', 'mass, on the displacements only (the potential has none)'),
                    (r'\phi = 0', 'on voltage electrodes (short circuit); a floating electrode shares one potential '
                                  'with no net charge (open circuit)'))
    else:
        symbols += ((r'\mathbf{M}', 'mass, on the displacements only (the potential has none)'),
                    (r'\eta, \mathrm{tan} \, \delta', 'mechanical and dielectric loss factors'),
                    (r'\hat{\mathbf{q}}', 'electrode charges; the admittance is j omega Q / V'))
    return dict(equation=equation, symbols=symbols)


def _element_diagram(element, unknowns=0) -> str:
    """The elastic_element diagram spec of `element` (a key of _ELEMENTS; ValueError for another; unknowns > 0: the
    model's displacement unknowns in its caption)."""
    if element not in _ELEMENTS:
        raise ValueError(f"unknown solid element '{element}' (one of {', '.join(sorted(_ELEMENTS))})")
    params = ([f'mesh={element}'] if element else []) + ([f'unknowns={int(unknowns)}'] if int(unknowns) > 0 else [])
    return f"{_ELEMENT}:{','.join(params)}" if params else _ELEMENT


def _aligned(equation) -> str:
    """`equation` with its first '=' as the alignment point (rows are appended below it)."""
    return equation if '&' in equation else equation.replace(' = ', ' &= ', 1)


_GUIDED_STRAINS = (r' \\ S_{zz} &= k_{z} w, \quad \gamma_{xz} = -\mathrm{i} \left( \frac{\partial w}{\partial x} - '
                   r'k_{z} '
                   r'u_{x} \right), \quad \gamma_{yz} = -\mathrm{i} \left( \frac{\partial w}{\partial y} - k_{z} u_{y} '
                   r'\right) \\ \mathbf{K} &= \mathbf{K}_{0} + k_{z} \mathbf{K}_{1} + k_{z}^{2} \mathbf{K}_{2}')
_GUIDED_STRAIN_SYMBOLS = ((r'S_{zz}, \gamma_{xz}, \gamma_{yz}', 'the strains that the motion along the waveguide adds'),
                          (r'\mathbf{K}_{0}, \mathbf{K}_{1}, \mathbf{K}_{2}',
                           'the stiffness parts with no, one and two factors k_z: real and symmetric'))
_MIXED_ASSEMBLY = (r'\left( \mathbf{K} + \mathrm{j} \mathbf{L} - \omega^{2} \mathbf{M} \right) \hat{\mathbf{u}} - '
                   r'\mathbf{Q}^{T} \hat{\mathbf{p}} &= \hat{\mathbf{f}}, \quad -\mathbf{Q} \hat{\mathbf{u}} - '
                   r'\frac{1}{\tilde{K}} \mathbf{M}_{p} \hat{\mathbf{p}} = \mathbf{0} \\ Q_{ij} &= \int \psi_{i} \, '
                   r'\mathrm{tr} \, \varepsilon\left( \varphi_{j} \right) dV, \quad \left( M_{p} \right)_{ij} = \int '
                   r'\psi_{i} \psi_{j} \, dV')
_MIXED_ASSEMBLY_SYMBOLS = (
    (r'\mathbf{K}, \mathbf{L}', 'stiffness and losses of the shear part 2 G dev only: the volume part comes through p'),
    (r'\hat{\mathbf{p}}', 'pressure of every pressure node'),
    (r'\psi_{i}', 'pressure shape function: linear on each element, one set per material group (one order below the '
                  'quadratic displacement: Taylor-Hood)'),
    (r'\frac{1}{\tilde{K}}', 'compliance of the bulk modulus; 0 for an incompressible material'))


def _ring_symbols(formulation) -> tuple:
    """The strain-operator and volume words of an axisymmetric (ring 0) / azimuthal (ring m) stiffness."""
    if formulation.ring == 0:
        return ((r'\mathbf{B}_{i}', 'strain of the shape function of node i: rows rr, zz, the hoop strain u_r / r and '
                                    'rz'),
                ('dV', 'the whole ring, 2 pi r dr dz'))
    return ((r'\mathbf{B}_{i}', f'strain of the shape function of node i at order {formulation.ring}: six rows, the '
                                'radius dividing the hoop and the twist rows'),
            ('dV', 'pi r dr dz: the ring integral of cos squared'))


def _stiffness_teaching(element, matrix_free=False, mass=False, formulation=None, kind='static', unknowns=0) -> dict:
    """Teaching fields of the stiffness step (mass: the mass matrix too; matrix_free: cell products, no matrix;
    formulation: a Formulation, its piezoelectric / guided / ring variants of a solve of `kind`)."""
    formulation = PLAIN if formulation is None else formulation
    diagram = _element_diagram(element, 0 if formulation.piezoelectric or formulation.mixed else unknowns)
    if formulation.piezoelectric:
        return dict(_piezo_assembly(kind), diagram=diagram)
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
        return dict(equation=equation, symbols=symbols, diagram=diagram)
    equation = r'\mathbf{K} \mathbf{u} = \mathbf{f}, \quad ' + _STIFFNESS
    symbols = shapes + ((r'\mathbf{f}', 'the force on every node (next step)'),)
    if mass:
        equation = _STIFFNESS + r', \quad ' + _MASS
        symbols = shapes + _MASS_SYMBOLS
    if formulation.guided:
        equation, symbols = _aligned(equation) + _GUIDED_STRAINS, symbols + _GUIDED_STRAIN_SYMBOLS
    if formulation.ring >= 0:
        symbols = tuple(symbol for symbol in symbols if symbol[0] != r'\mathbf{B}_{i}') + _ring_symbols(formulation)
    return dict(equation=equation, symbols=symbols, diagram=diagram)


def _with_teaching(method, kind, formulation=None) -> SolveMethod:
    """`method` with the governing equations of a solid solve of `kind` ('static', 'modes', 'response') in
    `formulation` (a Formulation, None = PLAIN)."""
    return replace(method, **_governing(kind, PLAIN if formulation is None else formulation))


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
    from ...model.definition_helpers import linear_back_end_at
    from ...model.schema import solver_backend
    from ...solvers.sparse_direct import expected_back_end
    return linear_back_end_at(context, unknowns) or expected_back_end('auto', solver_backend(context.spec),
                                                                      n_unknowns=int(unknowns))


# ---- static solve (stationary, the background of other studies) ----

def cg_steps(values, *, unknowns, matrix_free=False, multigrid_setup=(), dimensions=2, refreshed=False,
             keys=('prepare', 'iterate')) -> tuple:
    """(prepare, iterate) of the 'linear' pcg solve (solvers.solve_steps.pcg_solve_steps) in the solid's words: the
    node-block Jacobi of the assembled 2D / matrix-free 3D systems; 3D multigrid: the solid's own geometric hierarchy
    (multigrid3d, set up by the caller: its 'preconditioner' setup item; multigrid_setup: its build memory labels);
    refreshed: prepared again at every new stiffness (the 2D binding follows each assembly: a state-dependent
    stiffness)."""
    from ...solvers.pcg import SETUP_BUILT, SETUP_ITEM
    nodes = 'every node' if dimensions == 2 else 'every node (3 x 3 blocks)'
    prepared = 'for every new stiffness' if refreshed else 'once'
    prepare, iterate = pcg_solve_steps('linear', values, unknowns=unknowns, keys=keys, prepared=prepared,
                                       solution='The result is the displacement of every node.')
    if values.get('preconditioner') == 'multigrid':
        from .multigrid3d import CHEBYSHEV_DEGREE, COARSEST_DOFS, MAX_LEVELS
        levels, coarse = 1, int(unknowns)
        while coarse > COARSEST_DOFS and levels < MAX_LEVELS:   # 2:1 per axis: about 8 times fewer unknowns per level
            coarse, levels = max(coarse // 8, 1), levels + 1
        prepare = replace(
            prepare, title=f'Prepare the solver {prepared} (geometric multigrid V-cycle)',
            text=f'The mesh of the {int(unknowns):,} unknowns is coarsened by merging neighbouring cells, again and '
                 f'again: about {levels} levels. The slow, smooth part of the error is removed cheaply on the coarse '
                 f'levels; {CHEBYSHEV_DEGREE} smoothing rounds before and after on each level remove the rough part.',
            terms=('geometric_multigrid',) + tuple(term for term in prepare.terms if term != 'multigrid'),
            equation=(r'\mathbf{x} &= \mathbf{S}_{l} \mathbf{r} \\ \mathbf{x} &\leftarrow \mathbf{x} + \mathbf{P}_{l} '
                      r'V_{l+1}\left( \mathbf{P}_{l}^{T} \left( \mathbf{r} - \mathbf{A}_{l} \mathbf{x} \right) \right) '
                      r'\\ V_{l}\left( \mathbf{r} \right) &= \mathbf{x} + \mathbf{S}_{l} \left( \mathbf{r} - '
                      r'\mathbf{A}_{l} \mathbf{x} \right), \quad V_{L}\left( \mathbf{r} \right) = \mathbf{A}_{L}^{+} '
                      r'\mathbf{r}'),
            symbols=((r'V_{l}\left( \mathbf{r} \right)', 'one V-cycle on level l for the force imbalance r; V_0 '
                                                        'is the preconditioner of every CG round'),
                     (r'\mathbf{A}_{l}', 'stiffness of level l, cells 2^l times as large, built again from the '
                                        'averaged materials (A_0 = K, applied cell by cell)'),
                     (r'\mathbf{S}_{l}', f'smoothing: {CHEBYSHEV_DEGREE} Chebyshev rounds scaled by the 3 x 3 '
                                        'node blocks'),
                     (r'\mathbf{P}_{l}', 'trilinear interpolation of a coarse correction to the finer nodes; its '
                                        'transpose moves the imbalance down'),
                     (r'\mathbf{A}_{L}^{+}', f'the coarsest level (at most {COARSEST_DOFS:,} unknowns), built as P^T '
                                            'A P of the level above and inverted directly, its rigid motions left '
                                            'out')),
            diagram=f'multigrid:levels={min(max(levels, 2), 6)}',
            creates=_held(multigrid_setup, until=''),
            work=(SETUP_ITEM.format(built=SETUP_BUILT['caller']),), also_work=())
        iterate = replace(iterate, terms=tuple('geometric_multigrid' if term == 'multigrid' else term
                                               for term in iterate.terms))
    else:
        prepare = replace(prepare, title=f'Prepare the solver {prepared} (block-Jacobi)',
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


def newton_factorizations(solves, load_steps, iterations, tangent_update) -> float:
    """Tangent factorisations of `solves` nonlinear static solves of load_steps increments (`iterations` in all): one
    per iteration (every_iteration), or when_slow (tangent_update.TangentPolicy) the first iteration of each solve
    (_nonlinear_state resets the held factor) plus a refresh per load step (a guess: the step's stiffening slows the
    held factor's rate past SLOW_RESIDUAL_RATIO about once), at most the iterations."""
    from .tangent_update import TANGENT_UPDATES
    if tangent_update not in TANGENT_UPDATES:
        raise ValueError(f"tangent_update must be one of {', '.join(TANGENT_UPDATES)}, got {tangent_update!r}")
    if tangent_update == 'every_iteration':
        return float(iterations)
    return min(float(iterations), float(solves) * (1.0 + int(load_steps or 1)))


def newton_steps(back_end, *, load_steps, iterations_per_step, tangent=(), tangent_work=(), factor=(), solve=(),
                 keys=('newton', 'factorise', 'solve'), tangent_update='every_iteration') -> tuple:
    """(newton, factorise, solve) of a geometrically nonlinear static solve: the load ramp with a tangent assembly per
    round (tangent: its memory labels) and the 'linear' direct factor of every tangent (tangent_update 'when_slow':
    modified Newton, tangent_update.TangentPolicy, keeps the factor while the residual falls fast)."""
    from .tangent_update import SLOW_RESIDUAL_RATIO, TANGENT_UPDATES
    if tangent_update not in TANGENT_UPDATES:
        raise ValueError(f"tangent_update must be one of {', '.join(TANGENT_UPDATES)}, got {tangent_update!r}")
    modified = tangent_update == 'when_slow'
    text = (f'The load (with the initial stress and thermal strain, from rest) is applied in {int(load_steps)} '
            'step(s). At each, the stiffness of the deformed shape (the tangent) is assembled and the displacement '
            f'corrected, about {int(iterations_per_step)} rounds per step, until the forces balance. A step that does '
            'not converge is retried as two half steps (at most 8 halvings).')
    symbols = ((r'\mathbf{u}_{m}', 'displacement after Newton round m'),
               (r'\mathbf{g}_{m}', 'force imbalance of round m: the applied load minus the internal force'),
               (r'\mathbf{r}\left( \mathbf{u}_{m} \right)', 'internal force of the deformed shape (the stress of the '
                                                           'large strain, on the undeformed body)'),
               (r'\mathbf{K}_{t}', 'tangent stiffness: how the internal force changes when the nodes move a little '
                                  '(material and stress parts)'),
               (r'\lambda_{k} \mathbf{f}', 'the share of the load applied at load step k'))
    tangent_row = r'\mathbf{K}_{t}\left( \mathbf{u}_{m} \right)'
    if modified:
        text += (' The factorised tangent is reused while each round cuts the imbalance at least '
                 f'{1.0 / SLOW_RESIDUAL_RATIO:g} times (modified Newton): cheaper rounds, a few more of them.')
        tangent_row = r'\mathbf{K}_{t}\left( \mathbf{u}_{n} \right)'
        symbols += (('n', 'the last round whose tangent was factorised: a new one only when the imbalance falls too '
                          'slowly'),)
    equation = (tangent_row + r' \delta \mathbf{u} &= \mathbf{g}_{m} = \lambda_{k} \mathbf{f} - \mathbf{r}\left( '
                r'\mathbf{u}_{m} \right), \quad \mathbf{u}_{m+1} = \mathbf{u}_{m} + \delta \mathbf{u} \\ '
                r'\lambda_{k} &= '
                r'\frac{k}{' + str(int(load_steps)) + r'}, \quad k = 1, \ldots, ' + str(int(load_steps)))
    if modified:
        equation += (r' \\ n &= m \quad \text{if } \left| \mathbf{g}_{m} \right|_{\infty} \ge '
                     + f'{SLOW_RESIDUAL_RATIO:g}' + r' \left| \mathbf{g}_{m-1} \right|_{\infty}')
    newton = MethodStep(
        keys[0], 'Ramp the load and follow the shape (' + ('modified Newton)' if modified else 'Newton)'), text,
        terms=('newton',), creates=_held(tangent), work=(), also_work=tuple(tangent_work), equation=equation,
        symbols=symbols, diagram='newton')
    factorise, solved = direct_solve_steps('linear', back_end, symmetric=True, factor=factor, solve=solve,
                                           factorised=('when the Newton rounds slow down' if modified
                                                       else 'at every Newton round'), keys=keys[1:],
                                           solution="Each round's solve gives the correction of every displacement.")
    return newton, factorise, solved


UNDER_FILM_STEP = MethodStep(
    'under_film', 'Find the vibration modes for the film',
    'The matrix is used once, to find the vibration modes that the time steps resolve. From then on the superfluid '
    'film '
    'moves the solid in these modes, together with itself; the fields show that motion.', terms=('eigenvector',))


def static_method(*, unknowns, row_entries, solve_steps, assembled=(), assembly_work=(), matrix_free=False,
                  coupled=False, unit_solves=(), unit_terms=0, outputs=(), outputs_work=(), set_up='',
                  element='', formulation=None) -> SolveMethod:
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
                              creates=_held(assembled), work=tuple(assembly_work),
                              **_stiffness_teaching(element, True, unknowns=unknowns))
    else:
        assemble = MethodStep('assemble', 'Turn the equations into one matrix',
                              'The balance of forces at every node links its displacements to those of its '
                              f'neighbours: one large, mostly empty stiffness matrix over the {int(unknowns):,} '
                              f'displacements (about {int(row_entries)} entries per row), supports held.' + again,
                              creates=_held(assembled), work=tuple(assembly_work),
                              **_stiffness_teaching(element, formulation=formulation, unknowns=unknowns))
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
    return _with_teaching(SolveMethod(tuple(steps), set_up=set_up), 'static', formulation)


# ---- vibration modes (eigenfrequency, the mechanical solve of optomechanics) ----

def _search(context, target_frequency, n_resonances) -> tuple:
    """(what the search brings out, its title, shifts) of the study's search for the solid."""
    searches = context.spec.study.type in (EIGENFREQUENCY_STUDY, *OPTOMECHANICAL_STUDIES)
    values = _study_values(context) if searches else {}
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
                 element='', formulation=None) -> SolveMethod:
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
                                            applied=applied, basis=basis, until='sort',
                                            notation=STIFFNESS_MASS_PENCIL, lowest=wanted == 'the lowest modes')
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
                        work=tuple(assembly_work),
                        **_stiffness_teaching(element, mass=True, formulation=formulation, kind='modes',
                                             unknowns=unknowns)),
             *before,
             MethodStep('transform', title, searched, role='eigen', terms=('eigenvector', 'shift_invert'),
                        **_shift_teaching(wanted)),
             factorise, iterate,
             MethodStep('sort', 'Sort the candidates', sorted_text, creates=_held(eigenvectors, until='fields'),
                        also_work=tuple(sort_work), equation=_SORT_EQUATION, symbols=_SORT_SYMBOLS,
                        diagram=_spectrum_diagram(wanted == 'the lowest modes')),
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
    return _with_teaching(SolveMethod(steps, resolved=tuple(resolved), set_up=set_up, diagram='mode_shapes'), 'modes',
                          formulation)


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
                diagram=_spectrum_diagram(wanted == 'the lowest modes'))


def _spectrum_diagram(lowest) -> str:
    """The eigen_spectrum picture in the K u = omega^2 M u notation (s, omega^2), its shift at 0 when lowest."""
    return 'eigen_spectrum:symbols=stiffness_mass' + (',target=lowest' if lowest else '')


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
    tolerance = _eigen_tolerance(context)
    stops = (f'at the relative tolerance {tolerance:.3g}' if tolerance > 0.0 else 'at machine precision')
    steps = (MethodStep('assemble', 'Keep the stiffness and mass of every cell (no matrix)',
                        f'No matrix is stored: each product with the stiffness or the mass of the {int(unknowns):,} '
                        'displacements is computed cell by cell from the materials.', creates=_held(assembled),
                        **_stiffness_teaching('brick', matrix_free=True, mass=True, unknowns=unknowns)),
             MethodStep('transform', f'What is searched: the {int(n_resonances)} lowest modes',
                        'A vibration mode is a shape that the stiffness and the mass balance at one frequency. The '
                        'lowest ones come out first when every round applies the inverse of the stiffness.',
                        role='eigen', terms=('eigenvector', 'shift_invert'), **_shift_teaching('the lowest modes')),
             prepare,
             MethodStep('iterate', 'Iterate towards the lowest modes (Lanczos, ARPACK)',
                        'Start from a random field; each round solves the static problem once with it as the load '
                        f'(the next step) and brings the lowest modes out more clearly. Up to {int(n_basis)} fields '
                        f'are kept on the processor as the basis; it stops when the {int(n_wanted)} candidates pass '
                        f'the residual test {stops}.',
                        role='eigen', terms=('lanczos',), creates=_held(tuple(applied) + tuple(basis), until='sort'),
                        work=(APPLICATIONS_ITEM,), **_LANCZOS_TEACHING),
             replace(solve, title='Solve the static problem of every round (CG)',
                     equation=r'\mathbf{K} \mathbf{w} = \mathbf{M} \mathbf{v}_{k}',
                     symbols=((r'\mathbf{v}_{k}', 'the newest basis field; its mass times it is the load'),
                              (r'\mathbf{w}', 'the displacement under that load: the next basis field, once made '
                                             'independent of the earlier ones'))),
             MethodStep('sort', 'Sort the candidates',
                        f'The {int(n_resonances)} lowest are kept, lowest first.', equation=_SORT_EQUATION,
                        symbols=_SORT_SYMBOLS, diagram=_spectrum_diagram(True)),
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
                        **_stiffness_teaching('brick', matrix_free=True, mass=True, unknowns=unknowns)),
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
                                  r'\mathbf{x}_{i}, \quad \mathbf{w}_{i} = \mathbf{P}^{-1} \mathbf{r}_{i} \\ '
                                  r'\mathbf{X} &\leftarrow '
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


def prestress_steps(back_end, *, with_loads, static=(), static_work=(), stiffened=(), stiffened_work=(),
                    ring=-1, refused='', solved=True, nonlinear=False, load_steps=1, iterations_per_step=0,
                    tangent_update='every_iteration') -> tuple:
    """(static, stiffen) of the prestress before the pencils (solve_static_state): the static state of the loads
    (with_loads) or of the initial stress alone, solved on the 'linear' direct job (static: its memory labels, released
    before the pencils; static_work: the physics' items of it), then the stress stiffness (stiffened; ring:
    Formulation.ring, its hoop terms). refused: why no static state exists ('a free body', 'azimuthal order 2', ...: the
    initial stress alone, unrelaxed, gives K_sigma); solved False: no static solve either (no initial stress while the
    loads are the drive); nonlinear (geometric_nonlinearity, not refused): the Newton ramp of newton_steps (load_steps,
    iterations_per_step, tangent_update) and the tangent K_T as the pencil stiffness in place of K + K_sigma."""
    from ...solvers.direct_estimates import time_item_labels
    from ...solvers.host_direct import factor_label
    labels = time_item_labels(back_end)
    loaded = 'the loads' if with_loads else 'the initial stress and thermal strain'
    factor_term = ('lu',) if factor_label(back_end) == 'SuperLU' else ('ldlt',)
    static_symbols = ((r'\mathbf{u}_{0}, \sigma_{0}', 'displacement and stress of the static state'),
                      (r'\mathbf{f}_{0}', 'every static load' if with_loads else
                       'the forces of the initial stress and the thermal strain alone, supports at rest (the drive '
                       'comes later)'),
                      (r'\sigma_{\text{init}}', 'initial (built-in) stress of the materials, if set'),
                      (r'\mathbf{D}', 'the material stiffness as a matrix (stress column = D times strain column)'),
                      (r'\varepsilon_{\text{th}}', 'thermal strain: expansion coefficient times the temperature rise'))
    tangent = nonlinear and not refused and solved
    if refused:
        static_step = MethodStep(
            'static', 'Take the initial stress (no static state)',
            f'{refused[0].upper()}{refused[1:]} has no static solve: the stress that stiffens the solid is the initial '
            'stress of the materials alone, as given (not relaxed). Without one nothing stiffens it.',
            creates=_held(static, until='static'),
            equation=r'\sigma_{0} = \sigma_{\text{init}}',
            symbols=((r'\sigma_{0}', 'the stress of the stiffening'),
                     (r'\sigma_{\text{init}}', 'initial (built-in) stress of the materials, 0 where none is set')))
    elif not solved:
        static_step = MethodStep(
            'static', 'No static state to solve',
            'The loads are the drive of the response and no initial stress is set: nothing is solved before the '
            'sweep, so nothing stiffens the solid.', creates=_held(static, until='static'))
    elif tangent:
        newton = newton_steps(back_end, load_steps=load_steps, iterations_per_step=iterations_per_step,
                              tangent_update=tangent_update)[0]
        modified = tangent_update == 'when_slow'
        static_step = MethodStep(
            'static', 'Solve the deformed static state first (' + ('modified Newton)' if modified else 'Newton)'),
            f'The solid under {loaded} is followed in {int(load_steps)} load step(s), about {int(iterations_per_step)} '
            'rounds per step: each round assembles the stiffness of the deformed shape (the tangent), factorises it '
            + ('when the rounds slow down' if modified else 'again') + ' and corrects the displacement, until the '
            'forces balance. The factor is freed before the next steps.',
            role='linear', terms=('newton',) + factor_term, creates=_held(static, until='static'),
            also_work=tuple(static_work) + (labels['factorisations'], labels['solves'])
            + tuple(labels['factor_extras']),
            equation=newton.equation, symbols=newton.symbols, diagram=newton.diagram)
    else:
        static_step = MethodStep(
            'static', 'Solve the static state first (stress stiffening)',
            f'The solid under {loaded} is solved once with the plain stiffness: one factorisation and one solve. The '
            'factor is freed before the next steps.',
            role='linear', terms=factor_term, creates=_held(static, until='static'),
            also_work=tuple(static_work) + (labels['factorisations'], labels['solves'])
            + tuple(labels['factor_extras']),
            equation=(r'\mathbf{K} \mathbf{u}_{0} = \mathbf{f}_{0}, \quad \sigma_{0} = \mathbf{D} \left( '
                      r'\varepsilon\left( \mathbf{u}_{0} \right) - \varepsilon_{\text{th}} \right) + '
                      r'\sigma_{\text{init}}'),
            symbols=static_symbols)
    if tangent:
        stiffen = MethodStep(
            'stiffen', 'Take the tangent stiffness of the deformed state',
            'The last tangent stiffness of that state, with the stiffening of its stress in it, replaces the plain '
            'stiffness in the next steps: no separate geometric stiffness is added.',
            terms=('stress_stiffening',), creates=_held(stiffened), also_work=tuple(stiffened_work),
            equation=r'\mathbf{K} \leftarrow \mathbf{K}_{t}\left( \mathbf{u}_{0} \right)',
            symbols=((r'\mathbf{K}_{t}', 'tangent stiffness of the deformed state: material and stress parts'),
                     (r'\mathbf{u}_{0}', 'displacement of the deformed static state')))
    elif solved or refused:
        stiffen = MethodStep('stiffen', 'Add the stiffening of the stress',
                             'The stress of that state stiffens the solid (a stretched string sounds higher): its '
                             'geometric stiffness is added to the stiffness matrix.',
                             terms=('stress_stiffening',), creates=_held(stiffened), also_work=tuple(stiffened_work),
                             **_geometric_teaching(ring))
    else:
        stiffen = MethodStep('stiffen', 'Keep the plain stiffness',
                             'Without a stress the geometric stiffness is zero: the next steps use the plain '
                             'stiffness.', terms=('stress_stiffening',), creates=_held(stiffened),
                             also_work=tuple(stiffened_work))
    return static_step, stiffen


def _geometric_teaching(ring) -> dict:
    """Teaching fields of the geometric stiffness (fem.elasticity: per component, plus the hoop terms of a ring:
    sigma_tt N_a N_b / r^2 on u_r axisymmetric, the order-m quadratic form of
    assemble_azimuthal_geometric_stiffness)."""
    equation = (r'\mathbf{K} &\leftarrow \mathbf{K} + \mathbf{K}_{\sigma}, \quad \left( \mathbf{K}_{\sigma} '
                r'\right)_{ij} = \int_{\Omega} \left( \nabla \varphi_{i} \right)^{T} \sigma_{0} \nabla \varphi_{j} '
                r'\, dV \; \mathbf{I}')
    symbols = ((r'\mathbf{K}_{\sigma}', 'geometric stiffness: the pull of the stress on a shape that tilts'),
               (r'\varphi_{i}', 'shape function of node i'),
               (r'\mathbf{I}', 'the same for every displacement direction'))
    if ring == 0:
        equation += (r' \\ &+ \int_{\Omega} \frac{\sigma_{0, \theta \theta}}{r^{2}} \varphi_{i} \varphi_{j} \, dV '
                     r'\quad \text{on } u_{r} \text{ only}')
        symbols += ((r'\sigma_{0, \theta \theta}', 'hoop stress of the static state: a stressed ring also resists a '
                                                   'change of its radius'),)
    elif ring > 0:
        equation += (r' \\ \mathbf{U}^{T} \mathbf{K}_{\sigma} \mathbf{U} &= \ldots + \int_{\Omega} \frac{\sigma_{0, '
                     r'\theta \theta}}{r^{2}} \left[ \left( m^{2} + 1 \right) \left( U_{r}^{2} + U_{\theta}^{2} '
                     r'\right) + 4 m U_{r} U_{\theta} + m^{2} U_{z}^{2} \right] dV')
        symbols += ((r'\sigma_{0, \theta \theta}', 'hoop stress of the static state: the ring terms of order m add '
                                                   'this to the energy of a shape U'),)
    return dict(equation=equation, symbols=symbols)


# ---- frequency response ----

def frequency_text(context) -> str:
    """'n frequencies from a to b' of the model's frequency_response study ('' when it does not resolve)."""
    values = frequency_response_values(context.spec, context.registry, context.parameters)
    if not values:
        return ''
    frequencies = study_frequencies(values, ascending=True)
    if not frequencies:
        return f"at {int(values['n_frequencies'])} frequencies around a resonance, which is found first"
    if len(frequencies) == 1:
        return f'at {hertz_text(frequencies[0])}'
    return f'at {len(frequencies)} frequencies from {hertz_text(frequencies[0])} to {hertz_text(frequencies[-1])}'


def response_method(context, *, unknowns, role, back_end, matrices_text='', assembled=(), assembly_work=(),
                    assembly_also=(), before=(), drives=None, factor=(), solve=(), factor_work=None, factor_also=(),
                    solve_work=None, solve_also=(), reduced=(), modes=(), outputs=(), outputs_work=(), outputs_also=(),
                    set_up='', what='the displacement', symmetric=True, element='', formulation=None) -> SolveMethod:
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
                        **_response_teaching(element, formulation, unknowns)),
             *before, *(() if drives is None else (drives,)), *steps,
             MethodStep('fields', 'Write the response back to the mesh',
                        f'The response {at} becomes the displacement, strain and stress on the mesh (their real '
                        'parts): the result you plot. A reduced sweep forms fields only for the frequencies shown.',
                        creates=_held(outputs), work=tuple(outputs_work), also_work=tuple(outputs_also),
                        equation=(r'\mathbf{u}\left( t \right) = \mathrm{Re} \left[ \hat{\mathbf{u}} \, '
                                  r'\mathrm{e}^{\mathrm{j} \omega t} \right]'),
                        symbols=((r'\hat{\mathbf{u}}', 'the solved complex amplitude: its size and its phase '
                                                      'against the drive'),)))
    return _with_teaching(SolveMethod(steps, set_up=set_up, diagram='frequency_sweep'), 'response', formulation)


def _response_teaching(element, formulation=None, unknowns=0) -> dict:
    """Teaching fields of the frequency response's 'assemble' step: the three matrices and the one complex matrix of
    every frequency (frequency_response.py: losses c -> c (1 + j eta), L = eta K); formulation: the piezoelectric
    operator, the mixed u-p blocks (fem.mixed_elasticity) and the viscoelastic excess moduli (viscoelastic.py)."""
    formulation = PLAIN if formulation is None else formulation
    stiffness = _stiffness_teaching(element, mass=True, formulation=formulation, kind='response',
                                     unknowns=unknowns)
    if formulation.piezoelectric:
        return stiffness
    if formulation.mixed:
        first, symbols = _MIXED_ASSEMBLY, _MIXED_ASSEMBLY_SYMBOLS
    else:
        first = (r'\left( \mathbf{K} + \mathrm{j} \mathbf{L} - \omega^{2} \mathbf{M} \right) \hat{\mathbf{u}} &= '
                 r'\hat{\mathbf{f}}')
        symbols = ()
    equation = (first + r' \\ ' + _STIFFNESS.replace(' = ', ' &= ', 1) + r', \quad L_{ij} = \int_{\Omega} \eta \, '
                r'\mathbf{B}_{i}^{T} \mathbf{D} \, \mathbf{B}_{j} \, dV, \quad ' + _MASS)
    symbols = stiffness['symbols'] + symbols + (
        (r'L_{ij}', 'loss matrix: the stiffness weighted by the loss factor eta of each material'),
        (r'\hat{\mathbf{u}}, \hat{\mathbf{f}}', 'complex amplitudes of the displacement and of the drive'),
        (r'\omega', 'angular frequency of the drive, 2 pi f'))
    if formulation.viscoelastic:
        equation += (r' \\ \mathbf{K} &\to \mathbf{K} + \sum_{g} \Delta \tilde{G}_{g}\left( \omega \right) '
                     r'\mathbf{K}_{G,g}'
                     + ('' if formulation.mixed else r' + \Delta \tilde{K}_{g}\left( \omega \right) \mathbf{K}_{K,g}'))
        symbols += ((r'\Delta \tilde{G}_{g}', 'G*(omega) - G_0 (1 + j eta) of viscoelastic group g: the part that '
                                              'changes with the frequency, added at every frequency'),
                    (r'\mathbf{K}_{G,g}', 'stiffness of group g for a unit shear modulus'
                                          + ('' if formulation.mixed else ' (K_K,g: unit bulk modulus)')))
    return dict(equation=equation, symbols=symbols, diagram=stiffness['diagram'])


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
                      creates=_held(created), also_work=brillouin_work_labels(physics_spec), **_BRILLOUIN_TEACHING)


# brillouin.py header: the drive column (photoelastic + moving boundary) and the fluctuation-dissipation readout
_BRILLOUIN_TEACHING = dict(
    equation=(r'\mathbf{w}_{i} &= \kappa \int \mathbf{B}_{i}^{T} \tilde{\sigma} \, dV + \kappa \int_{\Gamma} '
              r'\varphi_{i} \mathbf{n} f \, ds, \quad \tilde{\sigma} = \mathbf{p}^{T} \mathbf{G}, '
              r'\quad \kappa = \frac{\omega \epsilon_{0}}{4 \sqrt{P_{\text{in}} P_{c}}} \\ G_{ij} &= -\epsilon_{ii} '
              r'\epsilon_{jj} E^{c}_{i} E^{\text{in}}_{j}, \quad f = \Delta \epsilon \, \mathbf{E}^{c}_{t} \cdot '
              r'\mathbf{E}^{\text{in}}_{t} - \Delta \frac{1}{\epsilon} D^{c}_{n} D^{\text{in}}_{n} \\ S\left( \Omega '
              r'\right) &= \frac{2 k_{B} T}{\Omega} \left( -\mathrm{Im} \, \mathbf{w}^{H} \hat{\mathbf{u}} \right), '
              r'\quad \left( \mathbf{K} + \mathrm{j} \mathbf{L} - \Omega^{2} \mathbf{M} \right) \hat{\mathbf{u}} = '
              r'\mathbf{w}'),
    symbols=((r'\mathbf{w}', 'drive column of one scan position: the light pattern as a force on every node (an '
                             'axisymmetric solid: one per azimuthal part)'),
             (r'E^{\text{in}}, E^{c}', 'incident field and the field launched back from the detector, multiplied '
                                      'without complex conjugate'),
             (r'\mathbf{p}, \tilde{\sigma}', 'photoelastic constants and the optical stress they give (G: the field '
                                            'products, both orders for i different from j)'),
             (r'P_{\text{in}}, P_{c}', 'powers of the two beams; omega is the optical angular frequency'),
             (r'f, \mathbf{n}', 'pressure of the light on a material interface (moving boundary) and its normal; '
                               'Delta: the jump across it'),
             (r'S\left( \Omega \right)', 'spectrum of the scattered light at the phonon frequency Omega (the '
                                         'sweep) from the thermal motion (fluctuation-dissipation theorem), times '
                                         'the mirror copies, per length for a planar solid'),
             (r'k_{B} T', 'thermal energy')))


# ---- structural dynamics and linear buckling (definition_dynamics / definition_buckling wrap the static estimators:
# their method replaces the static one of the wrapped estimate, whose steps they reuse) ----

def _static_steps(method, what) -> dict:
    """key -> step of the static SolveMethod a wrapper reuses (static_method with direct_static_steps); ValueError when
    one of its steps is missing."""
    steps = {step.key: step for step in method.steps}
    missing = [key for key in ('assemble', 'loads', 'factorise', 'solve', 'fields') if key not in steps]
    if missing:
        raise ValueError(f"{what}: the wrapped static solve method has no step {', '.join(missing)}")
    return steps


def _governing_row(method, first, row, symbols) -> dict:
    """Governing fields of the static `method` with its first equation `first` rewritten as `row` and `symbols` added
    (ValueError when the static equation lost `first`)."""
    if first not in method.equation:
        raise ValueError(f'solid governing equation lost {first!r}')
    return dict(equation=method.equation.replace(first, row, 1), symbols=tuple(method.symbols) + tuple(symbols))


_STATIC_FIRST = r'-\nabla \cdot \sigma &= \mathbf{b}'


def dynamics_method(base, settings_values, context, *, unknowns, copies=(), factor=(), vectors=(),
                    step_work=()) -> SolveMethod:
    """SolveMethod of linear structural dynamics (structural_dynamics.LinearDynamics; time_integration newmark /
    generalized_alpha) in place of the static `base` method of the wrapped estimate (its assemble, loads, factor, solve
    and fields steps reused): K, M and C (copies: the mass / J_FF / held-row CSR labels), the start (static_equilibrium:
    one static solve; the start acceleration: vectors), J_FF factorised on the 'linear' job once per step size (factor:
    labels beside the static factor's; again whenever the stiffness follows a state), and per step the right-hand side
    (step_work: its run-time labels) and one solve."""
    from .nonlinear_solid import time_parameters   # lazy: nonlinear_solid imports the fem modules
    steps = _static_steps(base, 'structural dynamics')
    scheme = settings_values.get('time_integration')
    newmark = scheme == 'newmark'
    rho_infinity = float(settings_values.get('rho_infinity', 0.8))
    alpha_m, alpha_f, gamma, beta = time_parameters(scheme, rho_infinity)
    dt = float(settings_values['time_step'])
    rayleigh_alpha = float(settings_values.get('rayleigh_alpha') or 0.0)
    rayleigh_beta = float(settings_values.get('rayleigh_beta') or 0.0)
    back_end = linear_back_end(context, unknowns)
    refactorised = stiffness_follows_state(context)
    static_start = settings_values.get('initial_state') == 'static_equilibrium'
    from ...solvers.direct_estimates import time_item_labels
    from ...solvers.host_direct import factor_label
    labels = time_item_labels(back_end)
    factor_work = (labels['factorisations'], labels['solves']) + tuple(labels['factor_extras'])
    factor_term = ('lu',) if factor_label(back_end) == 'SuperLU' else ('ldlt',)
    if rayleigh_alpha or rayleigh_beta:
        damping = (f'The damping is C = {rayleigh_alpha:g} M + {rayleigh_beta:g} K (Rayleigh), plus the dashpot of any '
                   'material viscosity.')
    else:
        damping = 'The damping C is the dashpot of any material viscosity (no Rayleigh damping is set).'
    assemble = steps['assemble']
    assemble = replace(
        assemble, title='Turn the equations into three matrices',
        text=(f'The stiffness K, the consistent mass M (from the density) and the damping C over the {int(unknowns):,} '
              f'displacements: large, mostly empty matrices, supports held. {damping} They are built again only when '
              'a material changes.'),
        creates=tuple(assemble.creates) + _held(copies),
        equation=(_aligned(_STIFFNESS + r', \quad ' + _MASS) + r' \\ \mathbf{C} &= \alpha_{M} \mathbf{M} + \beta_{K} '
                                                                 r'\mathbf{K} + \mathbf{V}'),
        symbols=tuple(symbol for symbol in assemble.symbols if symbol[0] != r'\mathbf{f}') + _MASS_SYMBOLS
        + ((r'\alpha_{M}, \beta_{K}', f'Rayleigh coefficients ({rayleigh_alpha:g} 1/s, {rayleigh_beta:g} s)'),
           (r'\mathbf{V}', 'dashpot of the material viscosity (Kelvin-Voigt), 0 without one')))
    loads = replace(steps['loads'], text=steps['loads'].text + ' Loads and prescribed displacements that change with '
                                                               'time are evaluated at the end of each time step.')
    start_steps = []
    if static_start:
        start_steps.append(MethodStep(
            'static', 'Solve the static state of the start loads',
            'The start displacement is the static solve of the loads at the start time: one factorisation of the '
            'stiffness and one solve on the same solver job. That factor is freed before the time steps.',
            role='linear', terms=factor_term, also_work=factor_work,
            equation=r'\mathbf{K}_{FF} \mathbf{u}_{0} = \mathbf{f}_{0}',
            symbols=((r'\mathbf{u}_{0}', 'the start displacement'),
                     (r'\mathbf{f}_{0}', 'the loads at the start time, held values moved to the right side'),
                     (r'\mathbf{K}_{FF}', 'the stiffness between the free displacements'))))
    start_steps.append(MethodStep(
        'start', 'Find the start acceleration',
        'From the start displacement and velocity ' + ('(the static state; velocities from the initial values)'
                                                       if static_start else '(initial values, at rest unless set)')
        + ' the acceleration follows from the mass: one more factorisation, of the mass matrix, freed right after. '
        'It is skipped when nothing pushes the solid at the start.',
        role='linear', terms=factor_term, creates=_held(vectors), also_work=factor_work,
        equation=(r'\mathbf{M}_{FF} \mathbf{a}_{0} = \left( \mathbf{f}_{0} - \mathbf{K} \mathbf{u}_{0} - \mathbf{C} '
                  r'\mathbf{v}_{0} \right)_{F}'),
        symbols=((r'\mathbf{u}_{0}, \mathbf{v}_{0}, \mathbf{a}_{0}', 'displacement, velocity and acceleration at the '
                                                                    'start'),
                 (r'\mathbf{f}_{0}', 'the loads at the start time'),
                 (r'\mathbf{M}_{FF}, (\ldots)_{F}', 'the mass between the free displacements, and the free rows'))))
    factorise, solve = direct_solve_steps(
        'linear', back_end, symmetric=True, factor=tuple(steps['factorise'].creates) + _held(factor),
        solve=steps['solve'].creates,
        factorised='once per time step size' + (' and stiffness' if refactorised else ''),
        solution="Each step's solve gives the correction of every free displacement.")
    factorise = replace(
        factorise,
        text=factorise.text + (' The matrix is J_FF of the time step: mass, damping and stiffness weighted by the '
                               'scheme. It is kept while the step size stays the same'
                               + (' and the stiffness does not change (a coupled field changes it here).'
                                  if refactorised else '; a material change factorises it again.')),
        equation=(r'\mathbf{A} = \mathbf{J}_{FF} &= \frac{1 - \alpha_{m}}{\beta \Delta t^{2}} \mathbf{M} + '
                  r'\frac{\left( 1 - \alpha_{f} \right) \gamma}{\beta \Delta t} \mathbf{C} + \left( 1 - \alpha_{f} '
                  r'\right) \mathbf{K} \\ ' + factorise.equation.replace(' = ', ' &= ', 1)),
        symbols=tuple(factorise.symbols) + _scheme_symbols(alpha_m, alpha_f, gamma, beta, dt)
        + ((r'\mathbf{J}_{FF}', 'the matrix of one step, between the free displacements'),))
    name = 'Newmark, average acceleration' if newmark else 'generalized-alpha'
    behaviour = ('No numerical damping: an undamped, unloaded solid keeps its energy.' if newmark else
                 f'The highest frequencies are damped by the scheme (spectral radius {rho_infinity:g} at infinity).')
    step = MethodStep(
        'step', f'Step in time ({name})',
        f'Every step of {dt:.4g} s starts from the old displacement (held values at their new values); products of M, '
        'C and K with the old state and the loads at the end of the step give the right-hand side. After the solve '
        f'the new velocity and acceleration follow from the displacement. {behaviour}',
        work=tuple(step_work), terms=('generalized_alpha',),
        equation=(r'\mathbf{M} \left[ \left( 1 - \alpha_{m} \right) \mathbf{a}_{1} + \alpha_{m} \mathbf{a}_{0} \right] '
                  r'+ \mathbf{C} \left[ \left( 1 - \alpha_{f} \right) \mathbf{v}_{1} + \alpha_{f} \mathbf{v}_{0} '
                  r'\right] + \mathbf{K} \left[ \left( 1 - \alpha_{f} \right) \mathbf{u}_{1} + \alpha_{f} '
                  r'\mathbf{u}_{0} \right] &= \left( 1 - \alpha_{f} \right) \mathbf{f}_{1} + \alpha_{f} \mathbf{f}_{0} '
                  r'\\ \mathbf{a}_{1} &= \frac{\mathbf{u}_{1} - \mathbf{u}_{0} - \Delta t \, \mathbf{v}_{0}}{\beta '
                  r'\Delta t^{2}} - \left( \frac{1}{2 \beta} - 1 \right) \mathbf{a}_{0}, \quad \mathbf{v}_{1} = '
                  r'\mathbf{v}_{0} + \Delta t \left( \left( 1 - \gamma \right) \mathbf{a}_{0} + \gamma \mathbf{a}_{1} '
                  r'\right)'),
        symbols=((r'\mathbf{u}_{0}, \mathbf{v}_{0}, \mathbf{a}_{0}', 'displacement, velocity and acceleration at the '
                                                                    'start of the step'),
                 (r'\mathbf{u}_{1}, \mathbf{v}_{1}, \mathbf{a}_{1}', 'the same at its end: u_1 is solved, the others '
                                                                    'follow'),
                 (r'\mathbf{f}_{0}, \mathbf{f}_{1}', 'the loads at the start and the end of the step'))
        + _scheme_symbols(alpha_m, alpha_f, gamma, beta, dt),
        diagram='time_steps:scheme=implicit_euler')
    fields = replace(steps['fields'], text='After every step the displacements give the strain, the stress and the von '
                                           'Mises stress of every cell, the velocities and accelerations their own '
                                           'fields: the results you plot.')
    governing = _governing_row(
        base, _STATIC_FIRST, r'\rho \ddot{\mathbf{u}} - \nabla \cdot \sigma &= \mathbf{b}',
        ((r'\rho', 'density'), (r'\ddot{\mathbf{u}}', 'acceleration')))
    governing['equation'] += (r' \\ \mathbf{M} \ddot{\mathbf{u}} + \mathbf{C} \dot{\mathbf{u}} + \mathbf{K} \mathbf{u} '
                              r'&= \mathbf{f}\left( t \right)')
    governing['symbols'] += ((r'\mathbf{M}, \mathbf{C}, \mathbf{K}', 'mass, damping and stiffness matrices on the '
                                                                     'mesh'),
                             (r'\dot{\mathbf{u}}', 'velocity'))
    return replace(base, steps=(assemble, loads, *start_steps, factorise, step, solve, fields), resolved=(),
                   **governing)


def _scheme_symbols(alpha_m, alpha_f, gamma, beta, dt) -> tuple:
    """Symbols of the generalised-alpha constants with this model's values."""
    return ((r'\alpha_{m}, \alpha_{f}', f'weights of the old step in the balance ({alpha_m:.4g}, {alpha_f:.4g}; 0 for '
                                        'Newmark)'),
            (r'\gamma, \beta', f'the scheme constants ({gamma:.4g}, {beta:.4g}; Newmark: 1/2 and 1/4)'),
            (r'\Delta t', f'the time step, {dt:.4g} s'))


def buckling_method(base, context, *, unknowns, n_modes, n_basis, stiffened=(), stiffened_work=(), factor=(),
                    basis=(), ring=-1, constant=False) -> SolveMethod:
    """SolveMethod of a linear_buckling study (FEMSolidCommon.solve_buckling, buckling.solve_buckling) in place of the
    static `base` method of the wrapped estimate: its static solve of every load (the 'linear' factor freed after it),
    K_sigma (stiffened / stiffened_work: its memory and run-time labels; ring: Formulation.ring), the 'eigen' job's one
    factor of K (factor) and ARPACK's regular inverse Lanczos on -K_sigma x = mu K x (basis: n_basis vectors), then the
    load factors 1 / mu and the shown mode. constant: some loads stay constant (their state and K_sigma join K)."""
    from ...model.definition_helpers import eigen_factorization
    from ...solvers.arpack_shift_invert import (APPLICATIONS_ITEM, CUDSS_FACTORIZATIONS, FACTORISATIONS_ITEM,
                                                LDLT_FACTORIZATIONS, PLAN_ITEM)
    from ...solvers.host_direct import factor_label
    steps = _static_steps(base, 'linear buckling')
    released = {key: replace(steps[key], creates=tuple(replace(held, until='solve') for held in steps[key].creates))
                for key in ('factorise', 'solve')}
    static = tuple(released.get(step.key, step) for step in base.steps)
    factorization = eigen_factorization(context.solvers, unknowns)
    ldlt = factorization in LDLT_FACTORIZATIONS
    kind = 'LDL^T' if ldlt else 'LU'
    where = 'on the graphics card' if factorization in CUDSS_FACTORIZATIONS else 'on the processor'
    geometric = _geometric_teaching(ring)
    first = r'\mathbf{K} &\leftarrow \mathbf{K} + \mathbf{K}_{\sigma}, \quad \left( \mathbf{K}_{\sigma} \right)_{ij} = '
    if first not in geometric['equation']:
        raise ValueError('linear buckling: the geometric stiffness equation changed')
    tolerance = _eigen_tolerance(context)
    stops = f'at the relative tolerance {tolerance:.3g}' if tolerance > 0.0 else 'at machine precision'
    n_modes = int(n_modes)
    buckling = (
        MethodStep('stiffen', 'Assemble the stress stiffness of the static state',
                   'The stress of the static state gives the geometric stiffness K_sigma, in proportion to the loads. '
                   'K and K_sigma are cut to the free displacements.'
                   + (' The constant loads are solved once more alone: their K_sigma is added to K, and the K_sigma '
                      'used below is that of the other loads.' if constant else ''),
                   terms=('stress_stiffening',), creates=_held(stiffened), work=tuple(stiffened_work),
                   equation=geometric['equation'].replace(first, r'\left( \mathbf{K}_{\sigma} \right)_{ij} &= ', 1),
                   symbols=tuple(geometric['symbols'])
                   + ((r'\sigma_{0}', 'stress of the static state of every load'),)),
        MethodStep('buckling_factorise', f'Factorise the stiffness once ({kind}, {factor_label(factorization)})',
                   f'The elastic stiffness K of the {int(unknowns):,} free displacements is split into triangular '
                   f'factors {where}: every round of the iteration solves with them. No shift is needed.'
                   + (' A negative pivot means that the constant loads alone buckle the structure: refused.'
                      if constant else ''),
                   role='eigen', terms=('ldlt' if ldlt else 'lu',), creates=_held(factor, until='buckling_iterate'),
                   work=(FACTORISATIONS_ITEM,), also_work=(PLAN_ITEM,),
                   equation=r'\mathbf{K} = ' + (r'\mathbf{L}\,\mathbf{D}\,\mathbf{L}^{T}' if ldlt
                                                else r'\mathbf{L}\,\mathbf{U}'),
                   symbols=((r'\mathbf{K}', 'the elastic stiffness between the free displacements'),
                            (r'\mathbf{L}, \mathbf{D}' if ldlt else r'\mathbf{L}, \mathbf{U}',
                             'its triangular (and diagonal) factors')),
                   diagram=f"factorisation:kind={'ldlt' if ldlt else 'lu'}"),
        MethodStep('buckling_iterate', 'Iterate towards the smallest load factors (Lanczos, ARPACK)',
                   'Start from a random field; each round multiplies it by the stress stiffness and solves with the '
                   'factors of K, so the shapes with the smallest positive load factors come out first. Up to '
                   f'{int(n_basis)} fields are kept on the processor as the basis; it stops when the {n_modes} '
                   f'candidates pass the residual test {stops}.',
                   role='eigen', terms=('eigenvector', 'lanczos'), creates=_held(basis, until='buckling_iterate'),
                   work=(APPLICATIONS_ITEM,),
                   equation=(r'\left( \mathbf{K} + \lambda \mathbf{K}_{\sigma} \right) \phi &= \mathbf{0} \quad '
                             r'\Rightarrow \quad -\mathbf{K}_{\sigma} \phi = \mu \mathbf{K} \phi, \quad \mu = '
                             r'\frac{1}{\lambda} \\ \mathbf{v}_{k+1} &= \mathbf{K}^{-1} \left( -\mathbf{K}_{\sigma} '
                             r'\right) \mathbf{v}_{k}'),
                   symbols=((r'\lambda', 'load factor: the loads times it buckle the structure'
                             + (' (the constant loads stay)' if constant else '')),
                            (r'\phi', 'buckling mode: the shape it buckles in'),
                            (r'\mu', 'the eigenvalue the iteration finds: largest for the smallest load factor'),
                            (r'\mathbf{v}_{k}, \mathbf{v}_{k+1}', 'the latest field of the basis and the next one')),
                   diagram=f'eigen_spectrum:count={n_modes},axis=load_factor,target=lowest'),
        MethodStep('buckling_modes', 'Sort the load factors and show a mode',
                   f'The positive candidates become load factors 1 / mu, smallest first, and the {n_modes} asked for '
                   'are kept (negative ones belong to the reversed load and are dropped). The chosen mode shape, '
                   'scaled to 1 m at its peak, becomes the displacement on the mesh; choosing another repeats only '
                   'this step.',
                   equation=r'\lambda_{k} = \frac{1}{\mu_{k}}',
                   symbols=((r'\lambda_{k}', 'load factor of mode k'), (r'\mu_{k}', 'its eigenvalue')),
                   diagram='mode_shapes'))
    governing = _governing_row(base, _STATIC_FIRST, _STATIC_FIRST, ())
    governing['equation'] += r' \\ \left( \mathbf{K} + \lambda \mathbf{K}_{\sigma} \right) \phi &= \mathbf{0}'
    governing['symbols'] += ((r'\lambda, \phi', 'load factor and buckling mode'),
                             (r'\mathbf{K}, \mathbf{K}_{\sigma}', 'elastic and geometric (stress) stiffness on the '
                                                                 'mesh'))
    return replace(base, steps=static + buckling, resolved=(), diagram='mode_shapes', **governing)
