"""Waveguide-port self-tests of solid_mechanics_3d on tetrahedra: the SAFE modes of a rectangular bar section against
beam theory with their power normalisation and energy velocity (CPU, no model), and the S matrix of a uniform bar
between two waveguide ports in front of elastic PMLs (transmission e^{-j k L}, reciprocity, unitarity). definition3d
registers them."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests import _elastic

UM = 1e-6
_SOLID = 'solid'
_MATERIAL = (170e9, 0.28, 2330.0)          # E [Pa], nu, rho [kg/m^3]: silicon-like, isotropic
_WIDTH = 0.4 * UM                          # section along y
_HEIGHT = 0.25 * UM                        # section along z
_STEP = 0.1 * UM                           # Kuhn cubes (P2)


# ---- solid_fem3d_safe_bar_modes: SAFE modes of a 0.4 x 0.25 um bar section (CPU, no model) ----
# Plane x = 0 between two layers of 100 nm Kuhn cubes (P2 trace: 9 x 7 dofs, 189 unknowns), E 170 GPa, nu 0.28, rho
# 2330, lossless, at 47 MHz: four propagating modes (two flexural, torsion, longitudinal). The longitudinal k against
# omega sqrt(rho / E) (Pochhammer correction ~ nu^2 (k r)^2 / 2 ~ 1e-6): 1e-3. The flexural k against Euler-Bernoulli
# k^4 = rho A omega^2 / (E I) for bending along y (I = H W^3 / 12) and z (I = W H^3 / 12): k W ~ 0.22, k H ~ 0.17, the
# shear / rotary corrections ~ (k r_g)^2 (1 + E / (kappa G)) / 4 ~ 4e-3: 1e-2. Mode identity: the largest share of the
# x / y / z component in the section mass. Normalisation: the power of every propagating forward mode 1 W within 1e-8
# and max |R omega / 4 - j I| of the pairs within 1e-8 (refined eigenvectors). Energy velocity P / (omega^2 U^H M U / 2)
# against the group velocity d omega / dk by central differences at omega (1 +- 1e-3) (Biot: equal for a lossless
# guide; difference error ~ 1e-6): 1e-4 for every propagating mode.
_SAFE_FREQUENCY = 47e6
_SAFE_STEP = 1e-3                          # relative omega step of the group-velocity difference
_SAFE_PROPAGATING = 4
_LONGITUDINAL_TOLERANCE = 1e-3
_FLEXURAL_TOLERANCE = 1e-2
_NORMALISATION_TOLERANCE = 1e-8
_GROUP_VELOCITY_TOLERANCE = 1e-4


def _edges(length):
    """Uniform cell edges over length, cells of at most _STEP."""
    return np.linspace(0.0, length, math.ceil(length / _STEP - 1e-6) + 1)


def _check_safe_bar(_):
    """SAFE k, power and energy velocity of the bar section against beam theory and d omega / dk (module comment)."""
    from ...fem.dofs3d import lagrange_dofs_3d
    from ...fem.elasticity3d import isotropic_matrix_3d
    from ...fem.mesh3d import structured_box_mesh
    from .safe_modes3d import SectionOperators, section_faces
    from .selftests import _lame
    mesh = structured_box_mesh(np.array([-_STEP, 0.0, _STEP]), _edges(_WIDTH), _edges(_HEIGHT))
    count = mesh.n_elements
    youngs, poisson, density = _MATERIAL
    lame_lambda, mu = _lame(youngs, poisson)
    solid = np.ones(count, dtype=bool)
    section = section_faces(mesh, 0, 0.0, 1, solid, mesh.window_elements())
    operators = SectionOperators(lagrange_dofs_3d(mesh, 2), section,
                                 isotropic_matrix_3d(np.full(count, lame_lambda), np.full(count, mu)),
                                 np.zeros(count), np.full(count, density))
    omega = 2.0 * math.pi * _SAFE_FREQUENCY
    modes = operators.modes(omega)
    lower = operators.modes(omega * (1.0 - _SAFE_STEP))
    upper = operators.modes(omega * (1.0 + _SAFE_STEP))
    errors, tolerances = {}, {}

    def add(item, error, tolerance):
        errors[item], tolerances[item] = error, tolerance

    found = modes.n_propagating
    details = {'n_unknowns': operators.n_unknowns,
               'wavenumbers': [[float(k.real), float(k.imag)] for k in modes.wavenumbers],
               'energy_velocity': [float(v) for v in modes.energy_velocity]}
    if not found == lower.n_propagating == upper.n_propagating == _SAFE_PROPAGATING:
        add('propagating count', math.inf, 1.0)
        details['counts'] = (lower.n_propagating, found, upper.n_propagating)
        return scaled_worst_result(errors, tolerances, **details)
    shapes = modes.forward[:, :found]
    scalar_mass = operators.mass[0::3, 0::3]
    share = np.array([np.real(np.einsum('ij,ij->j', shapes[c::3].conj(), scalar_mass @ shapes[c::3]))
                      for c in range(3)])                                       # (3, found)
    share = share / share.sum(axis=0)[None, :]
    chosen = [int(np.argmax(share[c])) for c in range(3)]                       # x: longitudinal, y / z: flexural
    if len(set(chosen)) != 3:
        add('mode identity', math.inf, 1.0)
        details['shares'] = share.tolist()
        return scaled_worst_result(errors, tolerances, **details)
    area = _WIDTH * _HEIGHT
    expected = {'longitudinal': omega * math.sqrt(density / youngs),
                'flexural_y': (density * area * omega ** 2 / (youngs * _HEIGHT * _WIDTH ** 3 / 12.0)) ** 0.25,
                'flexural_z': (density * area * omega ** 2 / (youngs * _WIDTH * _HEIGHT ** 3 / 12.0)) ** 0.25}
    for (name, reference), index in zip(expected.items(), chosen):
        tolerance = _LONGITUDINAL_TOLERANCE if name == 'longitudinal' else _FLEXURAL_TOLERANCE
        add(f'k {name}', abs(modes.wavenumbers[index] / reference - 1.0), tolerance)
    add('power', float(np.max(np.abs(modes.power[:found] - 1.0))), _NORMALISATION_TOLERANCE)
    add('biorthogonality', modes.biorthogonality, _NORMALISATION_TOLERANCE)
    slope = (upper.wavenumbers[:found].real - lower.wavenumbers[:found].real) / (2.0 * _SAFE_STEP * omega)
    group = 1.0 / slope
    add('energy velocity', float(np.max(np.abs(modes.energy_velocity[:found] / group - 1.0))),
        _GROUP_VELOCITY_TOLERANCE)
    details.update(expected_k=expected, chosen=chosen, group_velocity=group.tolist())
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_fem3d_waveguide_port_bar: S of a uniform bar between two ports ----
# The bar section above (free sides), 1 um long, 100 nm Kuhn cubes (P2), 8-layer elastic PMLs on x_lo and x_hi
# (pml_reflection 1e-3 at target_frequency 0.5 GHz), waveguide ports on both (inset 0, n_modes 4: every propagating
# mode, all excited) at 0.5 and 0.6 GHz (the next mode cuts on near ~6 GHz). Exact for the semi-discrete guide: S =
# [[0, D], [D, 0]], D = diag(e^{-j k_n L}) with k_n the SAFE wavenumbers of the ports (the two port planes carry the
# same trace mesh: their k agree to round-off, 1e-8). The PML's own reflection is removed by S = B A^-1; what is left
# is the 3D mesh's departure from the semi-discrete guide along x. Reflection: every |S_ij| of one port's block (i, j
# channels of the same port) below the PML target pml_reflection = 1e-3. Estimate: the amplitudes are reciprocity
# functionals of the P2 solution, error O((k h)^4) (the 1D P2 bar's impedance mismatch is ~(k h)^4 / 1440); the
# slowest (flexural, Timoshenko) mode has k ~ 2.6e6 / m at 0.6 GHz, k h ~ 0.26, (k h)^4 ~ 5e-3 with a coefficient
# ~ 0.03 (1e-5 measured at 50 nm): ~2e-4; the launch excites no evanescent SAFE mode (ports_fem3d),
# so their near field on the launch plane
# enters at second order. Transmission magnitude | |S_n,n'| - 1 | (port_lo:n <-> port_hi:n) within 1e-3 (first order
# in the same mismatch); |S - S0| within 1e-2 (the phase e^{-j k L}: P2 dispersion ~ k L (k h)^4 / 1440, mode
# conversion); max |S^H S - I| within 2e-3; max |S - S^T| within 1e-3.
_PORT_LENGTH = 1.0 * UM
_PORT_FREQUENCIES = (0.5e9, 0.6e9)
_PORT_MODES = 4
_PORT_PML_CELLS = 8
_PORT_REFLECTION = 1e-3                    # pml_reflection, also the bound of the port blocks of S
_PORT_NAMES = ('port_lo', 'port_hi')
_MAGNITUDE_TOLERANCE = 1e-3
_THROUGH_TOLERANCE = 1e-2
_UNITARITY_TOLERANCE = 2e-3
_RECIPROCITY_TOLERANCE = 1e-3
_PORT_K_TOLERANCE = 1e-8


def _port_spec():
    settings = {'discretization': 'quadratic', 'target_frequency': _PORT_FREQUENCIES[0], 'pml_x_lo': True,
                'pml_x_hi': True, 'pml_cells': _PORT_PML_CELLS, 'pml_reflection': _PORT_REFLECTION}
    features = [FeatureSpec(name, 'waveguide_port', [], {'face': face, 'n_modes': _PORT_MODES})
                for name, face in zip(_PORT_NAMES, ('x_lo', 'x_hi'))]
    youngs, poisson, density = _MATERIAL
    return ModelSpec(
        title='uniform bar between two waveguide ports',
        domain=DomainSpec(size_x=_PORT_LENGTH, size_y=_WIDTH, size_z=_HEIGHT),
        geometry=[GeometrySpec('bar', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _PORT_LENGTH, 'y1': _WIDTH,
                                              'z1': _HEIGHT})],
        materials=[MaterialSpec('silicon', properties=_elastic(youngs, poisson, rho=density), selection=['bar'])],
        physics=[PhysicsSpec(_SOLID, 'solid_mechanics_3d', settings=settings, features=features)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_STEP, mesher='builtin')],
        study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': list(_PORT_FREQUENCIES)}),
        solver_defaults=SolverDefaultsSpec(backend='cpu'))


def _scattering(table):
    """{frequency [Hz]: S (n, m)} of a waveguide_port result in its channels / excitations order."""
    columns = table['columns']
    at = {name: columns.index(name) for name in ('frequency', 'out_label', 'in_label', 's_re', 's_im')}
    channels, excitations = table['channels'], table['excitations']
    matrices = {float(frequency): np.full((len(channels), len(excitations)), np.nan, dtype=np.complex128)
                for frequency in table['frequency']}
    for row in table['rows']:
        matrix = matrices[float(row[at['frequency']])]
        matrix[channels.index(row[at['out_label']]), excitations.index(row[at['in_label']])] = (
            row[at['s_re']] + 1j * row[at['s_im']])
    return matrices


def _channel_wavenumbers(table):
    """{(port, frequency [Hz]): (n_modes,) complex forward k [1/m] of the channels} of the mode table extra."""
    modes = table['modes']
    columns = modes['columns']
    at = {name: columns.index(name) for name in ('frequency', 'port', 'mode', 'channel', 'k_re', 'k_im')}
    wavenumbers = {}
    for row in modes['rows']:
        if row[at['channel']]:
            key = (row[at['port']], float(row[at['frequency']]))
            wavenumbers.setdefault(key, {})[int(row[at['mode']])] = row[at['k_re']] + 1j * row[at['k_im']]
    return {key: np.array([values[mode] for mode in sorted(values)]) for key, values in wavenumbers.items()}


def _check_port_bar(results):
    """S per frequency: the port blocks against pml_reflection, |S21_nn| against 1, S against [[0, D], [D, 0]],
    unitarity and reciprocity; the two ports' k."""
    tables = {name: results.result(_SOLID, name) for name in _PORT_NAMES}
    table = tables[_PORT_NAMES[0]]
    errors, tolerances = {}, {}

    def add(item, error, tolerance):
        errors[item], tolerances[item] = max(errors.get(item, 0.0), error), tolerance

    expected_labels = [f'{name}:{mode}' for name in _PORT_NAMES for mode in range(1, _PORT_MODES + 1)]
    details = {'channels': table['channels'], 'leakage': table['leakage'],
               'warnings': {name: tables[name]['warnings'] for name in _PORT_NAMES}}
    if list(table['channels']) != expected_labels or list(table['excitations']) != expected_labels:
        add('channels', math.inf, 1.0)
        return scaled_worst_result(errors, tolerances, **details)
    matrices = _scattering(table)
    solved = sorted(matrices)
    if (len(solved) != len(_PORT_FREQUENCIES)
            or not np.allclose(solved, sorted(_PORT_FREQUENCIES), rtol=1e-12, atol=0.0)):
        add('frequencies', math.inf, 1.0)
        details['frequencies'] = solved
        return scaled_worst_result(errors, tolerances, **details)
    wavenumbers = _channel_wavenumbers(table)
    identity = np.eye(2 * _PORT_MODES)
    measured = {}
    for frequency, matrix in matrices.items():
        lo, hi = wavenumbers[(_PORT_NAMES[0], frequency)], wavenumbers[(_PORT_NAMES[1], frequency)]
        add('port k', float(np.max(np.abs(hi / lo - 1.0))), _PORT_K_TOLERANCE)
        through = np.diag(np.exp(-1j * lo * _PORT_LENGTH))
        reference = np.block([[np.zeros_like(through), through], [through, np.zeros_like(through)]])
        modes = _PORT_MODES
        blocks = (matrix[:modes, :modes], matrix[modes:, modes:])
        add('reflection', float(max(np.max(np.abs(block)) for block in blocks)), _PORT_REFLECTION)
        through_abs = np.abs(np.concatenate([np.diag(matrix[modes:, :modes]), np.diag(matrix[:modes, modes:])]))
        add('|S21| - 1', float(np.max(np.abs(through_abs - 1.0))), _MAGNITUDE_TOLERANCE)
        add('S - S0', float(np.max(np.abs(matrix - reference))), _THROUGH_TOLERANCE)
        add('unitarity', float(np.max(np.abs(matrix.conj().T @ matrix - identity))), _UNITARITY_TOLERANCE)
        add('reciprocity', float(np.max(np.abs(matrix - matrix.T))), _RECIPROCITY_TOLERANCE)
        measured[frequency] = {'k': np.stack([lo.real, lo.imag], axis=1).tolist(),
                               'abs_S': np.abs(matrix).round(6).tolist()}
    return scaled_worst_result(errors, tolerances, measured=measured, **details)


PORTS_3D_CASES = (
    SelfTestCase(
        name='solid_fem3d_safe_bar_modes', label='Solid mechanics 3D on tetrahedra: SAFE modes of a bar section',
        description=('safe_modes3d directly (no model run, P2 trace of 100 nm Kuhn cubes): the 0.4 x 0.25 um section '
                     'of an isotropic bar (E 170 GPa, nu 0.28, rho 2330) at 47 MHz: four propagating modes; the '
                     f'longitudinal k against omega sqrt(rho / E) within {_LONGITUDINAL_TOLERANCE:g}, both flexural k '
                     f'against Euler-Bernoulli within {_FLEXURAL_TOLERANCE:g} (k W ~ 0.22: shear corrections ~ 4e-3), '
                     f'the 1 W power and the pair bi-orthogonality within {_NORMALISATION_TOLERANCE:g}, the energy '
                     'velocity against d omega / dk (central differences at +-1e-3) within '
                     f'{_GROUP_VELOCITY_TOLERANCE:g}. measured = error = the worst deviation in tolerance units, '
                     'tolerance 1.'),
        specs=dict, check=_check_safe_bar),
    SelfTestCase(
        name='solid_fem3d_waveguide_port_bar', label='Solid mechanics 3D on tetrahedra: S matrix of a uniform bar',
        description=('frequency_response study of solid_mechanics_3d (quadratic builtin tetrahedra, 100 nm Kuhn cubes) '
                     'on a free 1 x 0.4 x 0.25 um silicon-like bar with 8-layer elastic PMLs (pml_reflection 1e-3) on '
                     'x_lo / x_hi and a '
                     'waveguide port on each (4 modes, all excited) at 0.5 and 0.6 GHz: every |S| of a port\'s own '
                     f'block (reflection, mode conversion at one port) below pml_reflection {_PORT_REFLECTION:g} '
                     '(estimated SAFE-vs-3D mismatch ~ 2e-4), | |S21_nn| - 1 | within '
                     f'{_MAGNITUDE_TOLERANCE:g}, S against [[0, D], [D, 0]], D = diag(e^{{-j k_n L}}), within '
                     f'{_THROUGH_TOLERANCE:g}, max |S^H S - I| within '
                     f'{_UNITARITY_TOLERANCE:g}, max |S - S^T| within {_RECIPROCITY_TOLERANCE:g}, the two ports\' '
                     f'wavenumbers equal within {_PORT_K_TOLERANCE:g}. Pins the PML frequency response, the SAFE '
                     'modes, the launch, the reciprocity amplitudes and S = B A^-1. measured = error = the worst '
                     'deviation in tolerance units, tolerance 1.'),
        specs=lambda: {'bar': _port_spec()}, check=lambda results_by_name: _check_port_bar(results_by_name['bar'])),
)
