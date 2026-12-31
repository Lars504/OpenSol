"""Elastic PML shell of solid_mechanics_3d on tetrahedra: the stretched operator identities
(CPU, no model) and the radiation Q of a leaky Fabry-Perot bar against its closed form. definition3d registers them."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, SelfTestCase
from ...model.selftest_helpers import scaled_worst_result, worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests import _elastic

UM = 1e-6
_SOLID = 'solid'
_TABLE = 'modes'


# ---- solid_fem3d_pml_operator: the stretched matrices of a bar with an x_hi shell (CPU, no model) ----
# 1 x 0.25 x 0.25 um window of 0.125 um Kuhn cubes (P2) plus a 0.5 um shell beyond x_hi, isotropic (E 100 GPa, nu 0.3,
# rho 2000): K and M complex symmetric (transpose, not conjugate) to round-off, the window block real, a unit stretch
# reproduces the plain shell matrices, s = 1 on the window side and 1 - j beta at the outer side with beta = 3 ln(1 / R)
# c / (2 omega w) (R 1e-6, c = sqrt(c11 / rho), f 1 GHz).
_OPERATOR_STEP = 0.125 * UM
_OPERATOR_LENGTH = 1.0 * UM
_OPERATOR_SIDE = 0.25 * UM
_OPERATOR_SHELL = 0.5 * UM
_OPERATOR_MATERIAL = (100e9, 0.3, 2000.0)
_OPERATOR_TOLERANCE = 1e-12


def _check_operator(_):
    """Complex symmetry, the real window block, the unit stretch and the profile end values."""
    from ...fem.elasticity3d import assemble_elastic_stiffness_3d, isotropic_matrix_3d
    from ...fem.mesh3d import structured_box_mesh
    from .pml3d import DEFAULT_PML_REFLECTION, elastic_pml_shell_3d
    from .selftests import _lame
    from .system_fem3d import ElasticFEMSystem3D
    x_edges = np.arange(0.0, _OPERATOR_LENGTH + _OPERATOR_SHELL + 0.5 * _OPERATOR_STEP, _OPERATOR_STEP)
    side = np.arange(0.0, _OPERATOR_SIDE + 0.5 * _OPERATOR_STEP, _OPERATOR_STEP)
    mesh = structured_box_mesh(x_edges, side, side, window=(0.0, 0.0, 0.0, _OPERATOR_LENGTH, _OPERATOR_SIDE,
                                                            _OPERATOR_SIDE))
    youngs, poisson, density = _OPERATOR_MATERIAL
    lame_lambda, mu = _lame(youngs, poisson)
    material = isotropic_matrix_3d(np.full(mesh.n_elements, lame_lambda), np.full(mesh.n_elements, mu))
    omega = 2.0 * math.pi * 1e9
    wave_speed = math.sqrt((lame_lambda + 2.0 * mu) / density)
    shell = elastic_pml_shell_3d(mesh, ('x_hi',), omega, wave_speed)
    system = ElasticFEMSystem3D(mesh, 2, lambda: 'pml operator')
    system.pml = shell
    for face in ('x_lo', 'x_hi'):   # the clamped end and the shell's outer side
        system.hold(system.full.face_dofs(np.asarray(mesh.face_tags[face], dtype=np.int64)), 0.0, 0.0, 0.0)
    solid = np.ones(mesh.n_elements, dtype=bool)
    system.assemble(material, solid)
    stiffness, mass = system.operator, system.mass(np.full(mesh.n_elements, density))
    errors, details = {}, {'n_elements': mesh.n_elements, 'beta': shell.strength['x_hi']}
    for name, matrix in (('stiffness', stiffness), ('mass', mass)):
        scale = float(abs(matrix).max())
        errors[f'{name}_symmetric'] = float(abs(matrix - matrix.T).max()) / scale
        errors[f'{name}_complex'] = float(not np.iscomplexobj(matrix.data) or abs(matrix.imag).max() < 1e-6 * scale)
    window = mesh.window_elements()
    window_dofs = np.zeros(system.n_dofs, dtype=bool)
    window_dofs[system.full.element_dofs[window].ravel()] = True
    shell_dofs = np.zeros(system.n_dofs, dtype=bool)
    shell_dofs[system.full.element_dofs[~window].ravel()] = True
    inner = np.flatnonzero(np.repeat(window_dofs & ~shell_dofs, 3))
    errors['window_real'] = float(abs(stiffness[inner][:, inner].imag).max()) / float(abs(stiffness).max())
    plain = assemble_elastic_stiffness_3d(system.full, material, elements=~window)
    unit = assemble_elastic_stiffness_3d(system.full, material, elements=~window,
                                         stretch=lambda points, elements: np.ones(points.shape, dtype=np.complex128))
    errors['unit_stretch'] = float(abs(unit - plain).max()) / float(abs(plain).max())
    ends = shell.stretches(np.array([[_OPERATOR_LENGTH, 0.1 * UM, 0.1 * UM],
                                     [_OPERATOR_LENGTH + _OPERATOR_SHELL, 0.1 * UM, 0.1 * UM]]))
    beta = 3.0 * math.log(1.0 / DEFAULT_PML_REFLECTION) * wave_speed / (2.0 * omega * _OPERATOR_SHELL)
    errors['profile'] = max(abs(ends[0, 0] - 1.0), abs(ends[1, 0] - (1.0 - 1j * beta)) / beta,
                            float(np.max(np.abs(ends[:, 1:] - 1.0))))
    return worst_result(errors, _OPERATOR_TOLERANCE, **details)


# ---- solid_fem3d_pml_bar_radiation: a leaky Fabry-Perot bar against its closed form ----
# Bar along x, 0.1 x 0.1 um cross-section of 50 nm Kuhn cubes (P2), nu = 0.25: plane longitudinal waves need the sides
# held in the shell as in the window, which Symmetry (y faces) and a Roller with continue_in_pml (z faces) do: a hold
# of the window alone leaves the shell a free bar with another impedance. Cavity A (c11 100 GPa) on x < 1 um clamped at
# x_lo, then material B (c11 400 GPa, so the impedance ratio r = Z_A / Z_B = 1 / 2) to 2 um and into a 16-layer PML on
# x_hi
# (pml_reflection 1e-4). An outgoing wave in B gives tan(k_A L) = j r: omega_n = (c_A / L) (n pi + j atanh(r)), f_n = n
# c_A / (2 L), Q_n = n pi / (2 atanh r) (n = 1: 2.86, n = 2: 5.73), c_A = sqrt(c11 / rho). Tolerances: f
# 2e-3, Q 3e-2.
_BAR_STEP = 0.05 * UM
_BAR_CAVITY = 1.0 * UM
_BAR_LENGTH = 2.0 * UM
_BAR_SIDE = 0.1 * UM
_BAR_DENSITY = 2000.0
_BAR_POISSON = 0.25
_BAR_E_CAVITY = 100e9    # c11 [Pa] of the two materials (= E in the nu = 0 bar of selftests_guided_modes)
_BAR_E_OUTSIDE = 400e9
_BAR_PML_CELLS = 16
_BAR_REFLECTION = 1e-4
_BAR_MODES = 2
_FREQUENCY_TOLERANCE = 2e-3
_Q_TOLERANCE = 3e-2


def _bar_expected():
    """[(f_n [Hz], Q_n)] of the first _BAR_MODES leaky modes (module comment)."""
    speed = math.sqrt(_BAR_E_CAVITY / _BAR_DENSITY)
    ratio = math.sqrt(_BAR_E_CAVITY / _BAR_E_OUTSIDE)
    return [(n * speed / (2.0 * _BAR_CAVITY), n * math.pi / (2.0 * math.atanh(ratio))) for n in range(1, _BAR_MODES + 1)]


def _bar_youngs(c11, poisson=_BAR_POISSON) -> float:
    """E [Pa] of the wave modulus c11 at a Poisson ratio."""
    return c11 * (1.0 + poisson) * (1.0 - 2.0 * poisson) / (1.0 - poisson)


def _bar_spec():
    target = 1.5 * _bar_expected()[0][0]
    box = {'y0': 0.0, 'z0': 0.0, 'y1': _BAR_SIDE, 'z1': _BAR_SIDE}
    settings = {'discretization': 'quadratic', 'target_frequency': target, 'pml_x_hi': True,
                'pml_cells': _BAR_PML_CELLS, 'pml_reflection': _BAR_REFLECTION}
    features = [FeatureSpec('clamp', 'fixed', ['x_lo']),
                FeatureSpec('planes', 'symmetry', ['y_lo', 'y_hi']),
                FeatureSpec('guide', 'roller', ['z_lo', 'z_hi'], {'continue_in_pml': True}),
                FeatureSpec(_TABLE, 'resonance_table')]
    return ModelSpec(
        title='leaky Fabry-Perot bar',
        domain=DomainSpec(size_x=_BAR_LENGTH, size_y=_BAR_SIDE, size_z=_BAR_SIDE),
        geometry=[GeometrySpec('cavity', 'box', {'x0': 0.0, 'x1': _BAR_CAVITY, **box}),
                  GeometrySpec('outside', 'box', {'x0': _BAR_CAVITY, 'x1': _BAR_LENGTH, **box})],
        materials=[MaterialSpec('soft', properties=_elastic(_bar_youngs(_BAR_E_CAVITY), _BAR_POISSON, rho=_BAR_DENSITY),
                                selection=['cavity']),
                   MaterialSpec('stiff', properties=_elastic(_bar_youngs(_BAR_E_OUTSIDE), _BAR_POISSON,
                                                             rho=_BAR_DENSITY), selection=['outside'])],
        physics=[PhysicsSpec(_SOLID, 'solid_mechanics_3d', settings=settings, features=features)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_BAR_STEP, mesher='builtin')],
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _BAR_MODES}))


def _check_bar(results):
    """Re f and Q of the table rows (sorted by f) against the leaky Fabry-Perot closed form."""
    table = results.result(_SOLID, _TABLE)
    columns = table['columns']
    rows = sorted(table['rows'], key=lambda row: row[columns.index('frequency')])
    measured = [(float(row[columns.index('frequency')]), float(row[columns.index('q_factor')])) for row in rows]
    expected = _bar_expected()
    errors, tolerances = {}, {}
    if len(measured) != len(expected):
        errors['count'], tolerances['count'] = math.inf, 1.0
    pairs = zip(measured, expected)
    for n, ((frequency, quality), (frequency_expected, quality_expected)) in enumerate(pairs, start=1):
        errors[f'f{n}'], tolerances[f'f{n}'] = abs(frequency / frequency_expected - 1.0), _FREQUENCY_TOLERANCE
        errors[f'Q{n}'], tolerances[f'Q{n}'] = abs(quality / quality_expected - 1.0), _Q_TOLERANCE
    return scaled_worst_result(errors, tolerances, measured_f_Q=measured, expected_f_Q=expected)


# ---- solid_fem3d_pml_relaxed_prestress (CPU, no model): the static state of an elastic PML as a clamped continuation --
# A 1 x 0.25 x 0.25 um window (P2, 0.125 um Kuhn cubes) with a 0.5 um shell beyond x_hi (pml_faces x_hi, its outer side
# clamped), E 100 GPa, nu 0 (no lateral strain: a 1D field with free lateral faces), rho 2000, Fixed x_lo, a body force
# f_x on the window (the shell carries none), stress_stiffening, target 1 GHz: solve_static_state takes the shell as an
# unstretched elastic continuation, -E u'' = f on [0, L], 0 on [L, L + W], u(0) = u(L + W) = 0: u = A x - f x^2 / (2 E)
# with A = f L (W + L / 2) / (E (L + W)) in the window, B (L + W - x) in the shell (B = f L / E - A), exact in P2; u_y =
# u_z = 0. K_sigma is stretched in the shell as K (complex there) and real on the window block.
_RELAX_FORCE = 1e15            # N/m^3
_RELAX_TOLERANCE = 1e-8        # direct solve of an exact discrete field


def _relaxed_bar_expected(x, youngs):
    length, shell = _OPERATOR_LENGTH, _OPERATOR_SHELL
    total = length + shell
    slope = _RELAX_FORCE * length * (shell + 0.5 * length) / (youngs * total)
    outer = _RELAX_FORCE * length / youngs - slope
    return np.where(x <= length, slope * x - _RELAX_FORCE * x ** 2 / (2.0 * youngs), outer * (total - x))


def _check_relaxed_bar(_):
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from ...model.selftest_helpers import float32_value
    from .solver_fem3d import SolidMechanicsFEMPhysics3D
    x_edges = np.arange(0.0, _OPERATOR_LENGTH + _OPERATOR_SHELL + 0.5 * _OPERATOR_STEP, _OPERATOR_STEP)
    side = np.arange(0.0, _OPERATOR_SIDE + 0.5 * _OPERATOR_STEP, _OPERATOR_STEP)
    mesh = structured_box_mesh(x_edges, side, side, window=(0.0, 0.0, 0.0, _OPERATOR_LENGTH, _OPERATOR_SIDE,
                                                            _OPERATOR_SIDE))
    domain = TetrahedronDomain(mesh, backend='cpu')
    physics = SolidMechanicsFEMPhysics3D(domain, order=2, pml_faces=('x_hi',), target_frequency=1e9,
                                         stress_stiffening=True)
    youngs, _, density = _OPERATOR_MATERIAL
    material = {'youngs_modulus': youngs, 'poisson_ratio': 0.0, 'rho': density}
    domain.materials.add_properties({name: 0.0 for name in material if name not in domain.materials.property_names()})
    for name, value in material.items():
        domain.materials.assign(name, None, value)
    physics.hold_face('x_lo', 0.0, 0.0, 0.0)
    physics.add_body_force(np.ones(mesh.n_elements, dtype=bool), _RELAX_FORCE, 0.0, 0.0)
    text = physics.solve_static_state(with_loads=True)
    system = physics.system
    active = np.asarray(system.active, dtype=bool)
    points = system.full.dof_points()[active]
    displacement = np.asarray(system.unknown, dtype=np.float64)[active]
    expected = _relaxed_bar_expected(points[:, 0], float32_value(youngs))
    scale = float(np.abs(expected).max())
    errors = {'u_x': float(np.abs(displacement[:, 0] - expected).max()) / scale,
              'u_y, u_z': float(np.abs(displacement[:, 1:]).max()) / scale}
    tolerances = {'u_x': _RELAX_TOLERANCE, 'u_y, u_z': _RELAX_TOLERANCE}
    geometric = physics._prestress[1]
    window = mesh.window_elements()
    window_dofs = np.zeros(system.n_dofs, dtype=bool)
    window_dofs[system.full.element_dofs[window].ravel()] = True
    shell_dofs = np.zeros(system.n_dofs, dtype=bool)
    shell_dofs[system.full.element_dofs[~window].ravel()] = True
    inner = np.flatnonzero(np.repeat(window_dofs & ~shell_dofs, 3))
    peak = float(abs(geometric).max())
    checks = {'shell continuation text': 'clamped elastic continuation' in text,
              'K_sigma complex in the shell': bool(np.iscomplexobj(geometric.data)
                                                    and float(abs(geometric.imag).max()) > 1e-6 * peak),
              'K_sigma real on the window': float(abs(geometric[inner][:, inner].imag).max()) <= 1e-12 * peak}
    physics.add_temperature_change(np.ones(mesh.n_elements, dtype=bool), 1.0)
    checks['a temperature change drops the static state'] = physics._prestress is None
    for name, passed in checks.items():
        errors[name], tolerances[name] = (0.0 if passed else math.inf), 1.0
    return scaled_worst_result(errors, tolerances, text=text, peak_u_x=scale)


PML_3D_CASES = (
    SelfTestCase(
        name='solid_fem3d_pml_operator', label='Solid mechanics 3D on tetrahedra: elastic PML operator identities',
        description=('fem.elasticity3d stretch and pml3d directly (no model run, P2): a 1 x 0.25 x 0.25 um bar of 0.125 '
                     'um Kuhn cubes with a 0.5 um shell beyond x_hi: the stretched K and M complex symmetric, the '
                     'window block real, a unit stretch equal to the plain shell matrices, s = 1 at the window side '
                     f'and 1 - j beta at the outer side (beta = 3 ln(1 / R) c / (2 omega w)) within '
                     f'{_OPERATOR_TOLERANCE:g}.'),
        specs=dict, check=_check_operator),
    SelfTestCase(
        name='solid_fem3d_pml_relaxed_prestress',
        label='Solid mechanics 3D on tetrahedra: static state of an elastic PML as a clamped elastic continuation',
        description=('SolidMechanicsFEMPhysics3D directly (no model run, CPU, P2): the 1 x 0.25 x 0.25 um bar of '
                     'solid_fem3d_pml_operator (E 100 GPa, nu 0) with its 0.5 um x_hi shell, Fixed x_lo, a body force '
                     f'{_RELAX_FORCE:g} N/m^3 along x on the window, stress_stiffening: solve_static_state solves the '
                     "shell as an unstretched clamped continuation, u_x against the 1D closed form (-E u'' = f on the "
                     'window, 0 in the shell, u = 0 at both clamps) and u_y = u_z = 0 within '
                     f'{_RELAX_TOLERANCE:g} of the peak; K_sigma is complex (stretched) in the shell and real on the '
                     'window block; a temperature change added afterwards drops the kept state. measured = error in '
                     'tolerance units, tolerance 1.'),
        specs=dict, check=_check_relaxed_bar),
    SelfTestCase(
        name='solid_fem3d_pml_bar_radiation', label='Solid mechanics 3D on tetrahedra: PML radiation Q of a leaky bar',
        description=('eigenfrequency study of solid_mechanics_3d (quadratic builtin tetrahedra, 50 nm Kuhn cubes) on a '
                     '0.1 x 0.1 um bar, nu 0.25, held along its normals on Symmetry (y) and Roller (z, '
                     'continue_in_pml) planes that go on in the layer: a 1 um cavity (c11 100 GPa) clamped at x_lo, '
                     'then c11 400 GPa (impedance ratio 1 / 2) to 2 um and into a 16-layer '
                     'elastic PML on x_hi: the two lowest leaky modes against omega_n = (c_A / L) (n pi '
                     '+ j atanh(1 / 2)): f_n = n c_A / (2 L) within '
                     f'{_FREQUENCY_TOLERANCE:g}, Q_n = n pi / (2 atanh(1 / 2)) within {_Q_TOLERANCE:g}. Pins the '
                     'stretched pencil, the clamped shell, the holds of mirror planes in it, eigs_shifted with a '
                     'complex mass and the PML-mode filter. measured = error = the worst deviation in tolerance units, '
                     'tolerance 1.'),
        specs=lambda: {'bar': _bar_spec()}, check=lambda results_by_name: _check_bar(results_by_name['bar'])),
)
