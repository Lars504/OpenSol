"""Self-tests of the thin-region features (thin_layers.py, transient_surfaces.py): magnetic_fields_ac on triangles (a
thin conducting sheet against its closed-form 1D two-port and a resolved slab, the shielding of a thin cylindrical shell
against the thin-shell formula and the exact Bessel shell over d / delta, the Leontovich impedance boundary against the
closed form, |H_t|^2 / (2 sigma delta) and a resolved conductor; thin_gap across a flux-held iron slab against the
series-reluctance energy and the thin-gap C-core against magnetostatics), magnetostatics on triangles (thin_gap against
a meshed gap in a linear C-core), magnetic_fields_ac_3d (impedance and one-sided sheet on an outer face against the 1D
phasor solution; an interior sheet on doubled edge dofs shielding a closed gap against the closed-form slab transfer;
thin_gap in a held uniform field, exact, and in a closed iron core against its reluctance d / (mu0 A)),
magnetostatics_3d (thin magnetic spherical shell on gmsh tetrahedra, heavy) and magnetic_fields_transient (a sheet and a
fitted impedance half-space under a field step against their replayed recursions, tau = mu0 sigma d L and 2 sqrt(t /
pi); the thin_gap slab and C-core as for magnetic_fields_ac) and magnetic_fields_transient_3d (the same two references
on a tiny Kuhn box: an interior sheet on doubled edge dofs and an outer-face impedance boundary; thin_gap: the held
field and the gapped core against magnetic_fields_ac_3d). cpu backend. Registered by definition_ac,
definition_magnetostatics, definition_ac3d, definition3d, definition_transient and definition_transient3d."""
import cmath
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, last_value, scaled_worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, RefinementSpec, SolverDefaultsSpec, StudySpec)
from .selftests import (_LENGTH, _MAGNETIC, _Y_MIRROR_FACTOR, MAGNETOSTATICS_TYPE_NAME, _band_rectangle,
                        _derived_value, _mirror_y, _scalar_value)
from .selftests_ac import _COPPER, _DRIVE_POTENTIAL, _SKIN_FREQUENCY, MAGNETIC_AC_TYPE_NAME, _skin_depth
from .selftests_3d import _box
from .selftests_ac_fem3d import _ac_spec
from .selftests_fem3d import _fem_spec

_NU0 = 1.0 / MU0
_EXACT_TOLERANCE = 1e-5     # thin features in air: P2 holds the linear A exactly (float32 probes, host float64 rest)
_RESOLVED_TOLERANCE = 2e-3  # meshed conductors: P2 on 10 (sheet) / 20 (impedance) elements per skin depth
_DRIVE_STRIP = 1e-5         # m, held A = _DRIVE_POTENTIAL strip at x_lo
_HEIGHT = 2e-5              # m, y extent of the 1D layouts (symmetry y faces: two to four element rows repeat one)
_FIELD_ELEMENT = 1e-5       # m: runs without a meshed conductor (A linear in the air, exact in P2 on any cells)


def _ac_model(title, features, materials, geometry, frequency, derived_values, element, axisymmetric=False):
    """Stationary P2 magnetic_fields_ac-only model on the 1 x 0.1 mm window, uniform triangles, cpu backend."""
    settings = {'frequency': frequency, 'discretization': 'quadratic'}
    if axisymmetric:
        settings['geometry'] = 'axisymmetric'
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=_LENGTH, size_y=_HEIGHT), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_MAGNETIC, MAGNETIC_AC_TYPE_NAME, settings=settings, features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=element)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=list(derived_values))


def _band(name, x0, x1):
    return _band_rectangle(name, x0, x1, _HEIGHT)


def _points(positions):
    """(point objects, probe features) at mid height of the 1D layout."""
    points = [GeometrySpec(f'p{index}', 'point', {'x': x, 'y': 0.5 * _HEIGHT}) for index, x in enumerate(positions)]
    return points, [FeatureSpec(f'probe{index}', 'probe', [point.name]) for index, point in enumerate(points)]


def _probe_values(results, count):
    return np.array([last_value(results, _MAGNETIC, f'probe{index}') for index in range(count)])


def _max_relative(measured, expected):
    return float(np.max(np.abs(np.asarray(measured) - np.asarray(expected))) / np.max(np.abs(expected)))


def _relative(measured, expected):
    return abs(measured / expected - 1.0)


def _admittances(omega, sigma, mu_r, thickness):
    """(nu gamma coth(gamma d), nu gamma csch(gamma d)) of a sheet [1/H] (cmath; the reference, independent of
    thin_layers.layer_admittances)."""
    gamma = cmath.sqrt(1j * omega * MU0 * mu_r * sigma)
    reluctivity = 1.0 / (MU0 * mu_r)
    return (reluctivity * gamma * cmath.cosh(gamma * thickness) / cmath.sinh(gamma * thickness),
            reluctivity * gamma / cmath.sinh(gamma * thickness))


def _air_and_port(self_term, mutual, left_span, right_span):
    """Planar 1D closed form between A0 at the drive strip and A = 0 at right_span beyond the sheet, a two-port
    [[Y, -Z], [-Z, Y]] (mutual Z = 0: a one-port Robin Y) in between: (c1, c2, a1, a2) with A = A0 + c1 (x - h) on
    the left, A = c2 (x_end - x) on the right; nu0 c1 + Y a1 - Z a2 = 0, nu0 c2 + Y a2 - Z a1 = 0."""
    if right_span is None:   # one-port: a2 = 0, no right region
        a1 = _DRIVE_POTENTIAL / (1.0 + self_term * left_span / _NU0)
        return (a1 - _DRIVE_POTENTIAL) / left_span, 0.0, a1, 0.0
    matrix = np.array([[_NU0 + self_term * left_span, -mutual * right_span],
                       [-mutual * left_span, _NU0 + self_term * right_span]], dtype=np.complex128)
    c1, c2 = np.linalg.solve(matrix, np.array([-self_term * _DRIVE_POTENTIAL, mutual * _DRIVE_POTENTIAL]))
    return complex(c1), complex(c2), _DRIVE_POTENTIAL + c1 * left_span, c2 * right_span


def _port_power(self_term, mutual, a1, a2):
    """conj(a) . K a of the two-port (per area)."""
    return (np.conj(a1) * (self_term * a1 - mutual * a2) + np.conj(a2) * (self_term * a2 - mutual * a1))


# ---- magnet_ac_fem_thin_sheet: a sheet against its two-port and the meshed slab ----
_SHEET_ELEMENT = 5e-6       # m: 10 elements across the meshed sheet
_SHEET_X = 0.4e-3           # m, left face of the sheet
_SHEET_THICKNESS = 5e-5     # m
_SHEET_MU = 4.0             # delta = 49.8 um at _SKIN_FREQUENCY: d / delta ~ 1
_SHEET_PROBES = (0.2e-3, 0.7e-3)


def _sheet_specs():
    """'thin': thin_layer on the outline of [x_s, L] (its x_s edge), A = 0 held on [L - d, L] (the right air as long as
    the meshed run's); 'meshed': the copper slab [x_s, x_s + d]. Both: A0 held on the drive strip, symmetry y."""
    points, probes = _points(_SHEET_PROBES)
    drive = FeatureSpec('drive', 'fixed_potential', ['drive_strip'], {'potential': _DRIVE_POTENTIAL})
    values = [_scalar_value('P', f'{_MAGNETIC}_eddy_loss'), _scalar_value('W', f'{_MAGNETIC}_energy')]
    thin = _ac_model(
        'Self-test: thin conducting sheet (magnetic_fields_ac thin_layer)',
        [drive, FeatureSpec('ground', 'fixed_potential', ['ground_strip'], {'potential': 0.0}),
         FeatureSpec('sheet', 'thin_layer', ['right'], {'thickness': _SHEET_THICKNESS, 'conductivity': _COPPER,
                                                       'relative_permeability': _SHEET_MU}),
         _mirror_y(), *probes],
        [], [_band('drive_strip', 0.0, _DRIVE_STRIP), _band('right', _SHEET_X, _LENGTH),
             _band('ground_strip', _LENGTH - _SHEET_THICKNESS, _LENGTH), *points],
        _SKIN_FREQUENCY, [*values, _scalar_value('P_sheet', f'{_MAGNETIC}_sheet_loss')], _FIELD_ELEMENT)
    meshed = _ac_model(
        'Self-test: resolved conducting slab (magnetic_fields_ac)', [drive, _mirror_y(), *probes],
        [MaterialSpec('sheet_metal', properties={'sigma_dc': _COPPER, 'mu_dc': _SHEET_MU}, selection=['slab'])],
        [_band('drive_strip', 0.0, _DRIVE_STRIP),
         _band('slab', _SHEET_X, _SHEET_X + _SHEET_THICKNESS), *points],
        _SKIN_FREQUENCY, values, _SHEET_ELEMENT)
    return {'thin': thin, 'meshed': meshed}


def _sheet_solution():
    """Closed form shared by both runs (the right air spans L - d - x_s in each): (probe |A| thin, probe |A| meshed,
    sheet loss, total energy), loss and energy x _HEIGHT x 4 (y mirror images)."""
    omega = 2.0 * math.pi * _SKIN_FREQUENCY
    self_term, mutual = _admittances(omega, _COPPER, _SHEET_MU, _SHEET_THICKNESS)
    left, right = _SHEET_X - _DRIVE_STRIP, _LENGTH - _SHEET_THICKNESS - _SHEET_X
    c1, c2, a1, a2 = _air_and_port(self_term, mutual, left, right)
    port = _port_power(self_term, mutual, a1, a2)
    scale = _HEIGHT * _Y_MIRROR_FACTOR
    loss = scale * 0.5 * omega * port.imag
    energy = scale * (0.25 * port.real + 0.25 * _NU0 * (abs(c1) ** 2 * left + abs(c2) ** 2 * right))
    x_left, x_right = _SHEET_PROBES
    left_value = abs(_DRIVE_POTENTIAL + c1 * (x_left - _DRIVE_STRIP))
    thin = np.array([left_value, abs(c2 * (_LENGTH - _SHEET_THICKNESS - x_right))])
    meshed = np.array([left_value, abs(c2 * (_LENGTH - x_right))])
    return thin, meshed, loss, energy


def _check_sheet(results_by_name):
    thin_expected, meshed_expected, loss, energy = _sheet_solution()
    thin, meshed = results_by_name['thin'], results_by_name['meshed']
    measured = {'thin_probes': _probe_values(thin, 2), 'meshed_probes': _probe_values(meshed, 2),
                'thin_loss': _derived_value(thin, 'P_sheet'), 'meshed_loss': _derived_value(meshed, 'P'),
                'thin_energy': _derived_value(thin, 'W'), 'meshed_energy': _derived_value(meshed, 'W'),
                'thin_eddy_loss': _derived_value(thin, 'P')}
    errors = {'thin_probes': _max_relative(measured['thin_probes'], thin_expected),
              'thin_loss': _relative(measured['thin_loss'], loss),
              'thin_energy': _relative(measured['thin_energy'], energy),
              'thin_eddy_loss': abs(measured['thin_eddy_loss']) / loss,   # no volume conductor in the thin run
              'meshed_probes': _max_relative(measured['meshed_probes'], meshed_expected),
              'meshed_loss': _relative(measured['meshed_loss'], loss),
              'meshed_energy': _relative(measured['meshed_energy'], energy),
              'thin_vs_meshed_loss': _relative(measured['thin_loss'], measured['meshed_loss'])}
    tolerances = {name: _EXACT_TOLERANCE if name.startswith('thin_') and name != 'thin_vs_meshed_loss'
                  else _RESOLVED_TOLERANCE for name in errors}
    return scaled_worst_result(errors, tolerances, measured={key: np.asarray(value).tolist()
                                                             for key, value in measured.items()},
                               expected={'thin_probes': thin_expected.tolist(),
                                         'meshed_probes': meshed_expected.tolist(), 'loss': loss, 'energy': energy})


# ---- magnet_ac_fem_thin_shell: axisymmetric shielding of a thin cylindrical shell ----
_SHELL_ELEMENT = 1e-5        # m (no skin depth is meshed)
_SHELL_RADIUS = 0.5e-3       # m, the core [0, R] whose outline carries the sheet
_SHELL_THICKNESS = 1e-5      # m: d / R = 0.02
_SHELL_RATIOS = (0.5, 1.0, 2.0, 4.0)   # d / delta
_SHELL_RING = (0.8e-3, 0.81e-3)        # m, held psi annulus outside the shell
_SHELL_PSI = 2e-10           # T m^2
_SHELL_POINTS = {'inside': 0.25e-3, 'outside': 0.65e-3}
_SHELL_FORMULA_TOLERANCE = 1e-3   # thin FEM vs the thin-shell formula: the outer A = B r / 2 + C / r in P2
_SHELL_EXACT_TOLERANCE = 0.04     # thin model vs the exact shell [R, R + d]: curvature O(d / R) = 2 %
# planar: a sheet tube and a solid rod across an applied field, both off the window centre
_ACROSS_WINDOW, _ACROSS_RADIUS, _ACROSS_THICKNESS = 0.2, 0.01, 1e-4   # m
_ACROSS_FREQUENCY, _ACROSS_FIELD = 4e3, (6e-4, 8e-4)                  # Hz; T (1 mT along neither axis)
_ACROSS_CENTRES = {'tube': (0.07, 0.13), 'rod': (0.14, 0.06)}         # m
_ACROSS_ELEMENT = {'tube': 2e-3, 'rod': 1e-3}                         # m, 10 mm elsewhere
_ACROSS_TOLERANCE = 0.05   # held window edges 7 radii away and the other body: 4 %; a net current: > 180 %


def _shell_frequency(ratio):
    depth = _SHELL_THICKNESS / ratio
    return 1.0 / (math.pi * MU0 * _COPPER * depth ** 2)


def _shell_specs():
    """One axisymmetric run per d / delta: thin_layer on the core outline (r = R), psi held on the outer ring, air
    elsewhere, insulation x_hi, symmetry y; B_abs at a point inside and one between shell and ring, and its maximum
    over the core (uniform there: the outside field across the sheet stays out of it)."""
    def spec(ratio):
        points = [GeometrySpec(name, 'point', {'x': x, 'y': 0.5 * _HEIGHT}) for name, x in _SHELL_POINTS.items()]
        return _ac_model(
            f'Self-test: thin cylindrical shell, d / delta = {ratio:g} (axisymmetric thin_layer)',
            [FeatureSpec('drive', 'fixed_potential', ['ring'], {'potential': _SHELL_PSI}),
             FeatureSpec('shell', 'thin_layer', ['core'], {'thickness': _SHELL_THICKNESS, 'conductivity': _COPPER,
                                                          'relative_permeability': 1.0}),
             _mirror_y()],
            [], [_band('core', 0.0, _SHELL_RADIUS), _band('ring', *_SHELL_RING), *points],
            _shell_frequency(ratio),
            [*(DerivedValueSpec(f'B_{name}', 'B_abs', [], 'at', point=name) for name in _SHELL_POINTS),
             DerivedValueSpec('B_core', 'B_abs', ['core'], 'max')],
            _SHELL_ELEMENT, axisymmetric=True)
    return {**{f'ratio_{ratio:g}': spec(ratio) for ratio in _SHELL_RATIOS}, 'across': _across_spec()}


def _across_spec():
    """Planar copper tube (thin_layer) and copper rod off the centre of a window with an external_field."""
    circles = [GeometrySpec(name, 'circle', {'cx': x, 'cy': y, 'r': _ACROSS_RADIUS})
               for name, (x, y) in _ACROSS_CENTRES.items()]
    spec = _ac_model(
        'Self-test: thin tube and rod across an applied field (planar, off centre)',
        [FeatureSpec('applied', 'external_field', ['all'], dict(zip(('B_x', 'B_y'), _ACROSS_FIELD))),
         FeatureSpec('wall', 'thin_layer', ['tube'], {'thickness': _ACROSS_THICKNESS, 'conductivity': _COPPER,
                                                     'relative_permeability': 1.0})],
        [MaterialSpec('copper', properties={'sigma_dc': _COPPER}, selection=['rod'])], circles, _ACROSS_FREQUENCY,
        [DerivedValueSpec('tube_loss', f'{_MAGNETIC}_wall_loss', [], GLOBAL_DERIVED_OPERATION),
         DerivedValueSpec('rod_loss', f'{_MAGNETIC}_eddy_loss', [], GLOBAL_DERIVED_OPERATION)], 10e-3)
    spec.domain = DomainSpec(size_x=_ACROSS_WINDOW, size_y=_ACROSS_WINDOW)
    spec.meshes = [MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=10e-3, max_ratio=1.25,
                            refinements=[RefinementSpec(name, size) for name, size in _ACROSS_ELEMENT.items()])]
    return spec


def _across_losses():
    """{body: W/m} of a cylinder across B: -2 pi f pi R^2 B^2 Im(M) / mu0, M its dipole strength: the thin tube
    -a / (1 + a), a = j omega mu0 sigma d R / 2; the rod 2 I1(z) / (z I0(z)) - 1, z = (1 + j) R / delta."""
    from scipy.special import iv
    omega = 2.0 * math.pi * _ACROSS_FREQUENCY
    a = 0.5j * omega * MU0 * _COPPER * _ACROSS_THICKNESS * _ACROSS_RADIUS
    z = cmath.sqrt(1j * omega * MU0 * _COPPER) * _ACROSS_RADIUS
    strengths = {'tube': -a / (1.0 + a), 'rod': 2.0 * iv(1, z) / (z * iv(0, z)) - 1.0}
    scale = -omega * math.pi * _ACROSS_RADIUS ** 2 * sum(value ** 2 for value in _ACROSS_FIELD) / MU0
    return {name: scale * complex(strength).imag for name, strength in strengths.items()}


def _shell_thin_ratio(ratio):
    """|B_out / B_in| of the thin-sheet model: cosh(gamma d) + (gamma R / 2) sinh(gamma d) (mu_r = 1)."""
    gamma = (1.0 + 1.0j) * ratio / _SHELL_THICKNESS
    x = gamma * _SHELL_THICKNESS
    return abs(cmath.cosh(x) + 0.5 * gamma * _SHELL_RADIUS * cmath.sinh(x))


def _shell_exact_ratio(ratio):
    """|B_out / B_in| of the exact shell [R1, R2 = R1 + d]: H = a I0(gamma r) + b K0(gamma r) with H(R1) = 1, H'(R1) =
    gamma^2 R1 / 2 (the core flux's E); by the Wronskian I0 K1 + I1 K0 = 1 / z: H(R2) = R1 [(gamma K1(z1) + g K0(z1))
    I0(z2) + (gamma I1(z1) - g I0(z1)) K0(z2)], g = gamma^2 R1 / 2, from scaled Bessel functions."""
    from scipy.special import ive, kve
    gamma = (1.0 + 1.0j) * ratio / _SHELL_THICKNESS
    inner, outer = _SHELL_RADIUS, _SHELL_RADIUS + _SHELL_THICKNESS
    z1, z2 = gamma * inner, gamma * outer
    g = 0.5 * gamma ** 2 * inner
    grow = cmath.exp(z2.real - z1)    # K(z1) I(z2) = kve ive exp(Re z2 - z1)
    decay = cmath.exp(z1.real - z2)   # I(z1) K(z2) = ive kve exp(Re z1 - z2)
    value = inner * ((gamma * kve(1, z1) + g * kve(0, z1)) * ive(0, z2) * grow
                     + (gamma * ive(1, z1) - g * ive(0, z1)) * kve(0, z2) * decay)
    return abs(complex(value))


def _check_shell(results_by_name):
    errors, details = {}, {}
    for ratio in _SHELL_RATIOS:
        results = results_by_name[f'ratio_{ratio:g}']
        measured = _derived_value(results, 'B_outside') / _derived_value(results, 'B_inside')
        thin, exact = _shell_thin_ratio(ratio), _shell_exact_ratio(ratio)
        errors[f'formula_{ratio:g}'] = _relative(measured, thin)
        errors[f'exact_{ratio:g}'] = _relative(measured, exact)
        errors[f'formula_core_{ratio:g}'] = _relative(_derived_value(results, 'B_core'),
                                                      _derived_value(results, 'B_inside'))
        details[f'{ratio:g}'] = {'measured': measured, 'thin_formula': thin, 'exact_shell': exact}
    tolerances = {name: _SHELL_FORMULA_TOLERANCE if name.startswith('formula') else _SHELL_EXACT_TOLERANCE
                  for name in errors}
    for name, expected in _across_losses().items():
        measured = _derived_value(results_by_name['across'], f'{name}_loss')
        errors[f'across_{name}'], tolerances[f'across_{name}'] = _relative(measured, expected), _ACROSS_TOLERANCE
        details[f'across_{name}'] = {'measured': measured, 'exact': expected}
    return scaled_worst_result(errors, tolerances, shielding_ratios=details)


# ---- magnet_ac_fem_impedance_boundary: Leontovich against the closed form and a resolved conductor ----
_IMPEDANCE_ELEMENT = 5e-6    # m: 20 elements per skin depth in the resolved conductor
_CONDUCTOR_X = 0.5e-3        # m: the conductor [x_c, L], 5 skin depths thick (coth - 1 ~ 1e-4)
_IMPEDANCE_PROBE = 0.25e-3   # m


def _impedance_specs():
    """'impedance': impedance_boundary on the conductor object (left out of the solve); 'resolved': copper there.
    Both: A0 held on the drive strip, insulation x_hi, symmetry y; probe and B_abs at x = 0.25 mm."""
    point = GeometrySpec('p0', 'point', {'x': _IMPEDANCE_PROBE, 'y': 0.5 * _HEIGHT})
    common = [FeatureSpec('drive', 'fixed_potential', ['drive_strip'], {'potential': _DRIVE_POTENTIAL}), _mirror_y(),
              FeatureSpec('probe0', 'probe', ['p0'])]
    geometry = [_band('drive_strip', 0.0, _DRIVE_STRIP), _band('conductor', _CONDUCTOR_X, _LENGTH),
                point]
    values = [_scalar_value('P', f'{_MAGNETIC}_eddy_loss'), _scalar_value('W', f'{_MAGNETIC}_energy'),
              DerivedValueSpec('B_air', 'B_abs', [], 'at', point='p0')]
    impedance = _ac_model(
        'Self-test: impedance boundary (magnetic_fields_ac)',
        [*common, FeatureSpec('wall', 'impedance_boundary', ['conductor'],
                              {'conductivity': _COPPER, 'relative_permeability': 1.0})],
        [], geometry, _SKIN_FREQUENCY, [*values, _scalar_value('P_wall', f'{_MAGNETIC}_wall_loss')], _FIELD_ELEMENT)
    resolved = _ac_model(
        'Self-test: resolved conductor (magnetic_fields_ac)', common,
        [MaterialSpec('copper', properties={'sigma_dc': _COPPER}, selection=['conductor'])], geometry,
        _SKIN_FREQUENCY, values, _IMPEDANCE_ELEMENT)
    return {'impedance': impedance, 'resolved': resolved}


def _impedance_solution(admittance):
    """(probe |A|, loss, energy) of the drive strip, the air and a one-port Robin `admittance` at x_c (x _HEIGHT x
    4)."""
    omega = 2.0 * math.pi * _SKIN_FREQUENCY
    span = _CONDUCTOR_X - _DRIVE_STRIP
    c1, _, a1, _ = _air_and_port(admittance, 0.0, span, None)
    scale = _HEIGHT * _Y_MIRROR_FACTOR
    port = np.conj(a1) * admittance * a1
    return (abs(_DRIVE_POTENTIAL + c1 * (_IMPEDANCE_PROBE - _DRIVE_STRIP)), scale * 0.5 * omega * port.imag,
            scale * (0.25 * port.real + 0.25 * _NU0 * abs(c1) ** 2 * span))


def _gap_on_conductor_refused() -> bool:
    """True when a magnetic_fields_ac build refuses a thin_gap on the outline of an impedance conductor (its excluded
    elements carry no B, so the gap has a solved element on one side only) and builds it with one warning when
    model_check is overridden; an 8-triangle mesh, no solve."""
    from ...core.model_check import ModelCheck
    from ...fem.domain import TriangleDomain
    from .selftests_periodic_symmetry import _grid, _triangle_mesh
    from .solver_ac_fem import MagneticACFEMPhysics
    from .thin_layers import interface_edges
    mesh = _triangle_mesh(*_grid(0.0, 0.0, _LENGTH, _LENGTH, 2, 2))
    conductor = mesh.centroids()[:, 0] > 0.5 * _LENGTH

    def build(check):
        domain = TriangleDomain(mesh, backend='cpu')
        domain.model_check = check
        physics = MagneticACFEMPhysics(domain, _SKIN_FREQUENCY)
        physics.add_impedance_boundary('wall', conductor_mask=conductor, sigma=_COPPER)
        physics.add_thin_gap('gap', interface_edges(mesh, physics.system.window_elements, conductor), 1e-6)
        physics.finalize()

    text, reports = "thin gap 'gap' lies beside elements left out of the solve", []
    build(ModelCheck('warning', reports.append))
    if not (len(reports) == 1 and text in reports[0]):
        return False
    try:
        build(ModelCheck())
    except ValueError as exc:
        return text in str(exc)
    return False


def _check_impedance(results_by_name):
    """Impedance run: probe, wall loss and energy against the Robin nu0 gamma closed form (exact in air), the wall
    loss against int |H_t|^2 / (2 sigma delta) of the measured B in the air; resolved run: probe, eddy_loss, energy
    against the coth(gamma T) closed form; the wall loss against the resolved eddy_loss; a thin_gap on the conductor's
    outline is refused at the build (a warning with model_check overridden)."""
    depth = _skin_depth(_SKIN_FREQUENCY)
    gamma = (1.0 + 1.0j) / depth
    thickness = _LENGTH - _CONDUCTOR_X
    expected_impedance = _impedance_solution(_NU0 * gamma)
    expected_resolved = _impedance_solution(_NU0 * gamma / cmath.tanh(gamma * thickness))
    impedance, resolved = results_by_name['impedance'], results_by_name['resolved']
    wall_loss = _derived_value(impedance, 'P_wall')
    surface_field = _derived_value(impedance, 'B_air') / MU0   # H_t: uniform in the air
    leontovich = _HEIGHT * _Y_MIRROR_FACTOR * surface_field ** 2 / (2.0 * _COPPER * depth)
    eddy = _derived_value(resolved, 'P')
    errors = {'impedance_probe': _relative(last_value(impedance, _MAGNETIC, 'probe0'), expected_impedance[0]),
              'impedance_loss': _relative(wall_loss, expected_impedance[1]),
              'impedance_energy': _relative(_derived_value(impedance, 'W'), expected_impedance[2]),
              'impedance_H_t_loss': _relative(wall_loss, leontovich),
              'resolved_probe': _relative(last_value(resolved, _MAGNETIC, 'probe0'), expected_resolved[0]),
              'resolved_loss': _relative(eddy, expected_resolved[1]),
              'resolved_energy': _relative(_derived_value(resolved, 'W'), expected_resolved[2]),
              'impedance_vs_resolved_loss': _relative(wall_loss, eddy)}
    tolerances = {name: _EXACT_TOLERANCE if name.startswith('impedance_') and 'resolved' not in name
                  else _RESOLVED_TOLERANCE for name in errors}
    errors['gap_on_conductor_refused'] = 0.0 if _gap_on_conductor_refused() else math.inf
    tolerances['gap_on_conductor_refused'] = 1.0
    return scaled_worst_result(errors, tolerances, wall_loss=wall_loss, eddy_loss=eddy, leontovich_loss=leontovich,
                               expected_impedance=list(expected_impedance), expected_resolved=list(expected_resolved))


# ---- magnet_fem_thin_gap: thin_gap against a meshed gap in a linear C-core ----
_GAP = 1e-4                  # m (limb width w = 10 mm)
_GAP_ELEMENT = (3e-3, 2.5e-5)   # m: element size, in the refinement zone around the gap
_GAP_TOLERANCE = 0.05        # fringing at the meshed gap ends ~ (2 g / (pi w)) (1 + ln(pi w / (2 g))) ~ 4 % of R_gap


def _c_core_spec(kind):
    """The iron_c_core geometry (selftests_fem) with linear iron (mu_dc 4000), 200 turns at 1 A; 'meshed': an air gap
    of height _GAP across the right limb at y = 60 mm; 'thin': the limb closed, thin_gap on the line across it."""
    mm = 1e-3

    def rectangle(name, x0, y0, x1, y1):
        return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})

    geometry = [rectangle('outer', 40 * mm, 30 * mm, 120 * mm, 90 * mm),
                rectangle('window', 50 * mm, 40 * mm, 110 * mm, 80 * mm),
                rectangle('gap_zone', 108 * mm, 59 * mm, 122 * mm, 61 * mm),
                rectangle('coil_in', 51 * mm, 45 * mm, 57 * mm, 75 * mm),
                rectangle('coil_out', 33 * mm, 45 * mm, 39 * mm, 75 * mm)]
    features = [FeatureSpec('coil_go', 'coil', ['coil_in'], {'current': 1.0, 'turns': 200}),
                FeatureSpec('coil_return', 'coil', ['coil_out'], {'current': -1.0, 'turns': 200})]
    if kind == 'meshed':
        geometry += [rectangle('gap', 110 * mm, 60 * mm - 0.5 * _GAP, 120 * mm, 60 * mm + 0.5 * _GAP),
                     GeometrySpec('core', 'difference', {'base': 'outer', 'subtract': ['window', 'gap']})]
    else:
        geometry += [GeometrySpec('gap_line', 'line', {'x0': 110 * mm, 'y0': 60 * mm, 'x1': 120 * mm, 'y1': 60 * mm}),
                     GeometrySpec('core', 'difference', {'base': 'outer', 'subtract': ['window']})]
        features.append(FeatureSpec('gap', 'thin_gap', ['gap_line'], {'thickness': _GAP,
                                                                    'relative_permeability': 1.0}))
    return ModelSpec(
        title=f'Self-test: C-core with a {kind} {_GAP * 1e3:g} mm gap (magnetostatics)',
        domain=DomainSpec(size_x=160 * mm, size_y=120 * mm), geometry=geometry,
        materials=[MaterialSpec('iron', properties={'mu_dc': 4000.0}, selection=['core'])],
        physics=[PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_TYPE_NAME, settings={'discretization': 'quadratic'},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_GAP_ELEMENT[0],
                         refinements=[RefinementSpec('gap_zone', _GAP_ELEMENT[1])])],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[_scalar_value('W', f'{_MAGNETIC}_energy'),
                        _scalar_value('L', f'{_MAGNETIC}_coil_go_inductance')])


def _gap_specs():
    return {kind: _c_core_spec(kind) for kind in ('thin', 'meshed')}


def _check_gap(results_by_name):
    """Energy and coil_go inductance of the thin gap against the meshed gap; also the ideal magnetic-circuit value
    (gap only, no fringing or core) for orientation."""
    thin, meshed = results_by_name['thin'], results_by_name['meshed']
    values = {kind: {name: _derived_value(results, name) for name in ('W', 'L')}
              for kind, results in (('thin', thin), ('meshed', meshed))}
    errors = {f'{name}_thin_vs_meshed': _relative(values['thin'][name], values['meshed'][name]) for name in ('W', 'L')}
    ideal_gap_energy = MU0 * (200 * 1.0) ** 2 * 10e-3 / (2.0 * _GAP)   # (N I)^2 / (2 R_gap) per m, R = g / (mu0 w)
    return scaled_worst_result(errors, dict.fromkeys(errors, _GAP_TOLERANCE), values=values,
                               ideal_gap_energy=ideal_gap_energy)


# ---- thin_gap in magnetic_fields_ac and magnetic_fields_transient (magnet_ac_fem_thin_gap,
# magnetic_transient_thin_gap) ----
# 'slab': the 1D layout above (_LENGTH x _HEIGHT, symmetry y faces: totals x 4) filled with linear iron, external_field
# B_y = B0 held on the x faces (A = -B0 x: the flux B0 L per depth through every line across y) and a thin_gap on the
# line y = H / 2 across the whole window (its ends on the held x faces). A stays linear (the gap's weak term (d / mu)
# int dA/ds dv/ds vanishes on the free rows for linear A), exact in P1 / P2, and the stored energy is that of the series
# reluctances: W = Phi^2 (R_iron + R_gap) / 2 = B0^2 L (H / mu_iron + d / mu_gap) / 2 per depth (AC: the time average,
# half of it). 'c_core' / 'static': the thin-gap C-core of magnet_fem_thin_gap on coarse cells (its gap refinement
# dropped) as the type and as magnetostatics on the same mesh and order: no conductor, so the AC phasor and every
# transient step are the static field (the gap ~60 % of the circuit reluctance): energy and coil_go inductance / flux
# linkage agree to round-off.
_GAP_SLAB_IRON_MU = 1000.0     # mu_dc of the iron filling the slab window
_GAP_SLAB_THICKNESS = 2e-7     # m
_GAP_SLAB_GAP_MU = 2.0         # gap relative_permeability: d / mu_gap = 5 x the iron's H / mu_iron (2e-8 m)
_GAP_SLAB_FIELD = 1e-3         # T, the held B_y
_GAP_STATIC_TOLERANCE = 1e-6   # one mesh, one stiffness: host float64 direct solves (float32 field storage aside)
_GAP_FREQUENCY = 50.0          # Hz (AC)
_GAP_DT, _GAP_STEPS = 1e-3, 2  # s, steps (transient: no conductor, every step solves the static field)


def _gap_slab_spec(spec_builder, applied_params):
    """The iron slab with the held B_y and the thin gap; spec_builder(title, features, materials, geometry) -> spec."""
    features = [FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': 0.0, 'B_y': _GAP_SLAB_FIELD, **applied_params}),
                _mirror_y(),
                FeatureSpec('gap', 'thin_gap', ['gap_line'], {'thickness': _GAP_SLAB_THICKNESS,
                                                              'relative_permeability': _GAP_SLAB_GAP_MU})]
    return spec_builder(
        'Self-test: thin gap across a flux-held iron slab', features,
        [MaterialSpec('iron', properties={'mu_dc': _GAP_SLAB_IRON_MU}, selection=['slab'])],
        [_band('slab', 0.0, _LENGTH),
         GeometrySpec('gap_line', 'line', {'x0': 0.0, 'y0': 0.5 * _HEIGHT, 'x1': _LENGTH, 'y1': 0.5 * _HEIGHT})])


def _gap_slab_energy():
    """Static stored energy [J per m of depth] of the slab x 4 (y mirror images): B0^2 L (H / mu_iron + d / mu_gap) /
    (2 mu0); the iron share alone for orientation."""
    iron = _HEIGHT / float32_value(_GAP_SLAB_IRON_MU)
    scale = _Y_MIRROR_FACTOR * _GAP_SLAB_FIELD ** 2 * _LENGTH / (2.0 * MU0)
    return scale * (iron + _GAP_SLAB_THICKNESS / _GAP_SLAB_GAP_MU), scale * iron


def _gap_core_spec(type_name, settings, coil_params=None, study=None, values=None):
    """The thin-gap C-core of magnet_fem_thin_gap as type_name with settings (coil params added; study and derived
    values replaced when given) on coarse cells: the gap refinement dropped, so the runs of a case share the mesh."""
    spec = _c_core_spec('thin')
    spec.title = f'Self-test: C-core with a thin {_GAP * 1e3:g} mm gap, coarse cells ({type_name})'
    physics = spec.physics[0]
    physics.type = type_name
    physics.settings = dict(settings)
    for feature in physics.features:
        if feature.type == 'coil':
            feature.params.update(coil_params or {})
    spec.meshes[0].refinements = []
    if study is not None:
        spec.study = study
    if values is not None:
        spec.derived_values = list(values)
    return spec


def _ac_gap_specs():
    """'slab' (P2), 'c_core' (P2, _GAP_FREQUENCY) and its magnetostatics twin 'static'."""
    order = {'discretization': 'quadratic'}

    def ac_slab(title, features, materials, geometry):
        return _ac_model(title + ' (magnetic_fields_ac)', features, materials, geometry, _GAP_FREQUENCY,
                         [_scalar_value('W', f'{_MAGNETIC}_energy')], _FIELD_ELEMENT)

    return {'slab': _gap_slab_spec(ac_slab, {}),
            'c_core': _gap_core_spec(MAGNETIC_AC_TYPE_NAME, {'frequency': _GAP_FREQUENCY, **order}),
            'static': _gap_core_spec(MAGNETOSTATICS_TYPE_NAME, order)}


def _check_ac_gap(results_by_name):
    """Slab: the time-averaged energy against half the series-reluctance energy; C-core: 2 x the AC energy and the AC
    coil_go inductance against magnetostatics on the same mesh."""
    slab_energy, iron_energy = _gap_slab_energy()
    core, static = results_by_name['c_core'], results_by_name['static']
    measured = {name: _derived_value(core, name) for name in ('W', 'L')}
    errors = {'slab_energy': _relative(_derived_value(results_by_name['slab'], 'W'), 0.5 * slab_energy),
              'core_energy': _relative(2.0 * measured['W'], _derived_value(static, 'W')),
              'core_inductance': _relative(measured['L'], _derived_value(static, 'L'))}
    tolerances = {'slab_energy': _EXACT_TOLERANCE, 'core_energy': _GAP_STATIC_TOLERANCE,
                  'core_inductance': _GAP_STATIC_TOLERANCE}
    return scaled_worst_result(errors, tolerances, slab_static_energy=slab_energy, slab_iron_only_energy=iron_energy,
                               core=measured, static={name: _derived_value(static, name) for name in ('W', 'L')})


def _transient_gap_specs():
    """'slab' (the held field stepped on, two steps) and 'c_core' (constant coil currents, two steps), P1 (the
    transient's order), and the magnetostatics twin 'static' in P1."""
    from .selftests_transient import TRANSIENT_TYPE_NAME
    settings = {'time_step': _GAP_DT, 'time_scheme': 'backward_euler'}
    values = [_scalar_value('W', f'{_MAGNETIC}_magnetic_energy'),
              _scalar_value('E_balance', f'{_MAGNETIC}_energy_balance_error'),
              _scalar_value('E_input', f'{_MAGNETIC}_input_energy')]

    def transient_slab(title, features, materials, geometry):
        from .selftests_transient import _spec as _transient_spec
        return _transient_spec(title + ' (magnetic_fields_transient)', (_LENGTH, _HEIGHT), features, _FIELD_ELEMENT,
                               materials, geometry, settings, _GAP_STEPS * _GAP_DT, derived_values=values)

    study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _GAP_STEPS * _GAP_DT})
    core_values = [_scalar_value('W', f'{_MAGNETIC}_magnetic_energy'),
                   _scalar_value('L', f'{_MAGNETIC}_coil_go_flux_linkage')]
    return {'slab': _gap_slab_spec(transient_slab, {'waveform': 'constant'}),
            'c_core': _gap_core_spec(TRANSIENT_TYPE_NAME, settings, {'waveform': 'constant'}, study, core_values),
            'static': _gap_core_spec(MAGNETOSTATICS_TYPE_NAME, {'discretization': 'linear'})}


def _check_transient_gap(results_by_name):
    """Slab: magnetic_energy against the series-reluctance energy and the energy balance; C-core: magnetic_energy and
    the coil_go flux linkage (1 A: the inductance) against magnetostatics on the same mesh."""
    slab_energy, iron_energy = _gap_slab_energy()
    slab, core, static = (results_by_name[name] for name in ('slab', 'c_core', 'static'))
    derived = slab.summary()['derived']
    supplied = float(derived['E_input'])
    errors = {'slab_energy': _relative(float(derived['W']), slab_energy),
              'slab_energy_balance': abs(float(derived['E_balance'])) / abs(supplied),
              'core_energy': _relative(_derived_value(core, 'W'), _derived_value(static, 'W')),
              'core_flux_linkage': _relative(_derived_value(core, 'L'), _derived_value(static, 'L'))}
    tolerances = {'slab_energy': _EXACT_TOLERANCE, 'slab_energy_balance': _STEP_BALANCE_TOLERANCE,
                  'core_energy': _GAP_STATIC_TOLERANCE, 'core_flux_linkage': _GAP_STATIC_TOLERANCE}
    return scaled_worst_result(errors, tolerances, slab_iron_only_energy=iron_energy, slab_input_energy=supplied,
                               core={name: _derived_value(core, name) for name in ('W', 'L')},
                               static={name: _derived_value(static, name) for name in ('W', 'L')})


# ---- magnetic_ac_3d_surface_terms: impedance and one-sided sheet on an outer face (1D, exact in degree 2) ----
_FACE_CELL = 2.5e-4          # m, Kuhn cubes
_FACE_SIZE = (5e-4, 5e-4, 2e-3)   # m: 2 x 2 x 8 cubes of air
_FACE_FREQUENCY = 1e3        # Hz: delta 2.09 mm
_FACE_FIELD = 1e3            # A/m, applied H_x on z_hi
_FACE_HALF_SLAB = 2e-3       # m: the sheet = half of the 4 mm slab of magnetic_ac_3d_slab_skin_effect
_FACE_TOLERANCE = 1e-4       # A linear in z (exact) up to the gauge term (~1e-6)


def _face_specs():
    """'impedance' / 'layer': air box, PMC x faces, insulation y faces, H_x applied on z_hi, on z_lo an impedance
    boundary (copper) / a copper thin_layer of d = 2 mm with insulation behind (the midplane of a 4 mm slab)."""
    def spec(kind, feature):
        return _ac_spec(
            f'3D surface term on an outer face: {kind}', _FACE_SIZE,
            [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
             FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
             FeatureSpec('applied', 'magnetic_field', ['z_hi'], {'H_x': _FACE_FIELD, 'H_y': 0.0, 'H_z': 0.0}),
             feature],
            _FACE_CELL, settings={'frequency': _FACE_FREQUENCY, 'discretization': 'quadratic'})

    runs = {'impedance': spec('impedance', FeatureSpec('wall', 'impedance_boundary', ['z_lo'],
                                                       {'conductivity': _COPPER, 'relative_permeability': 1.0})),
            'layer': spec('layer', FeatureSpec('wall', 'thin_layer', ['z_lo'],
                                               {'thickness': _FACE_HALF_SLAB, 'conductivity': _COPPER,
                                                'relative_permeability': 1.0, 'backing': 'insulation'}))}
    for run in runs.values():
        run.derived_values = [DerivedValueSpec(name, f'{_MAGNETIC}_{scalar}', [], GLOBAL_DERIVED_OPERATION)
                              for name, scalar in (('P_wall', 'wall_loss'), ('W', 'energy'), ('P', 'eddy_loss'))]
    return runs


def _face_expected(kind):
    """(loss [W], energy [J]): loss per area H0^2 / (2 sigma delta) (impedance) or H0^2 Re(k tanh(k d)) / (2 sigma)
    (one face of the slab); energy mu0 H0^2 / 4 x volume of air + Re(Y) H0^2 / (4 |Y|^2) x area (|A| = H0 / |Y|)."""
    omega = 2.0 * math.pi * _FACE_FREQUENCY
    depth = math.sqrt(2.0 / (omega * MU0 * _COPPER))
    k = (1.0 + 1.0j) / depth
    area = _FACE_SIZE[0] * _FACE_SIZE[1]
    if kind == 'impedance':
        admittance = _NU0 * k
        loss = _FACE_FIELD ** 2 / (2.0 * _COPPER * depth)
    else:
        admittance = _NU0 * k / cmath.tanh(k * _FACE_HALF_SLAB)
        loss = _FACE_FIELD ** 2 * (k * cmath.tanh(k * _FACE_HALF_SLAB)).real / (2.0 * _COPPER)
    energy = (0.25 * MU0 * _FACE_FIELD ** 2 * area * _FACE_SIZE[2]
              + area * admittance.real * _FACE_FIELD ** 2 / (4.0 * abs(admittance) ** 2))
    return loss * area, energy


def _check_face(results_by_name):
    errors, details = {}, {}
    for kind, results in results_by_name.items():
        loss, energy = _face_expected(kind)
        measured = {name: _derived_value(results, name) for name in ('P_wall', 'W', 'P')}
        errors[f'{kind}_loss'] = _relative(measured['P_wall'], loss)
        errors[f'{kind}_energy'] = _relative(measured['W'], energy)
        errors[f'{kind}_eddy_loss'] = abs(measured['P']) / loss   # air only
        details[kind] = {'measured': measured, 'loss_expected': loss, 'energy_expected': energy}
    return scaled_worst_result(errors, dict.fromkeys(errors, _FACE_TOLERANCE), runs=details)


# ---- magnetic_ac_3d_interior_sheet: shielding of an interior sheet across the cross-section (1D, closed form) ----
_INNER_CELL = 2.5e-4         # m, Kuhn cubes: 2 x 2 x 4 cubes (96 tetrahedra)
_INNER_SIZE = (5e-4, 5e-4, 1e-3)   # m
_INNER_GAP = 5e-4            # m: air behind the sheet down to the insulation face z_lo (the sheet at z = gap)
_INNER_FREQUENCY = 1e4       # Hz
_INNER_THICKNESS = 1e-3      # m, copper of mu_r 2: d / delta ~ 2.1 (unmeshed)
_INNER_MU = 2.0
_INNER_POINTS = {'behind': (1.0e-4, 1.6e-4, 3.3e-4), 'front': (1.0e-4, 1.6e-4, 8.3e-4)}
_INNER_TOLERANCE = 1e-4      # A linear in z in both air layers: exact in degree 1 and 2 up to the gauge term (~1e-6)


def _inner_specs():
    """'linear' / 'quadratic': air box, PMC x faces, insulation y faces and z_lo, H_x applied on z_hi; thin_layer on
    the object 'below' (z < gap, the whole cross-section): its interface z = gap is the interior sheet (its faces on
    the window sides are dropped), split up to the window sides; probes |B| behind and in front of it."""
    geometry = [GeometrySpec(name, 'point', dict(zip('xyz', point))) for name, point in _INNER_POINTS.items()]
    geometry.append(GeometrySpec('below', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _INNER_SIZE[0],
                                                  'y1': _INNER_SIZE[1], 'z1': _INNER_GAP}))
    runs = {}
    for order in ('linear', 'quadratic'):
        run = _ac_spec(
            f'3D interior thin sheet shielding a closed gap ({order})', _INNER_SIZE,
            [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
             FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi', 'z_lo']),
             FeatureSpec('applied', 'magnetic_field', ['z_hi'], {'H_x': _FACE_FIELD, 'H_y': 0.0, 'H_z': 0.0}),
             FeatureSpec('shield', 'thin_layer', ['below'], {'thickness': _INNER_THICKNESS, 'conductivity': _COPPER,
                                                             'relative_permeability': _INNER_MU}),
             *(FeatureSpec(f'probe_{name}', 'probe', [name], {'component': 'B_abs'}) for name in _INNER_POINTS)],
            _INNER_CELL, geometry=geometry, settings={'frequency': _INNER_FREQUENCY, 'discretization': order})
        run.derived_values = [DerivedValueSpec(name, f'{_MAGNETIC}_{scalar}', [], GLOBAL_DERIVED_OPERATION)
                              for name, scalar in (('P_shield', 'shield_loss'), ('W', 'energy'), ('P', 'eddy_loss'))]
        runs[order] = run
    return runs


def _inner_expected():
    """(H_behind / H0, loss [W], energy [J]) of the 1D phasor solution, integrated through the sheet: air gap L behind
    (A = 0 at z_lo, uniform H_b), sheet A(t) = a0 cosh(k t) + A'(0) sinh(k t) / k (k = (1 + j) / delta in the sheet,
    H = -nu A', tangential H continuous), uniform H0 in front: H_b = H0 / (cosh(k d) + k L sinh(k d) / mu_r); loss per
    area (omega / 2) H0 Im(a1) (the Poynting flux into the front face; none leaves into the closed gap); energy the air
    values mu0 |H|^2 / 4 x volume plus the sheet's Re(conj(a0) H_b - conj(a1) H0) / 4 per area (its nu |A'|^2 / 4)."""
    omega = 2.0 * math.pi * _INNER_FREQUENCY
    k = cmath.sqrt(1j * omega * MU0 * _INNER_MU * _COPPER)
    d, gap, field = _INNER_THICKNESS, _INNER_GAP, _FACE_FIELD
    behind = field / (cmath.cosh(k * d) + k * gap * cmath.sinh(k * d) / _INNER_MU)
    a0 = -MU0 * gap * behind
    a1 = a0 * cmath.cosh(k * d) - MU0 * _INNER_MU * behind * cmath.sinh(k * d) / k
    area = _INNER_SIZE[0] * _INNER_SIZE[1]
    loss = 0.5 * omega * field * a1.imag * area
    air = 0.25 * MU0 * area * (abs(behind) ** 2 * gap + field ** 2 * (_INNER_SIZE[2] - gap))
    sheet = 0.25 * (a0.conjugate() * behind - a1.conjugate() * field).real * area
    return abs(behind) / field, loss, air + sheet


def _check_inner(results_by_name):
    ratio, loss, energy = _inner_expected()
    checks = SubChecks()
    for order, results in results_by_name.items():
        behind = last_value(results, _MAGNETIC, 'probe_behind')
        front = last_value(results, _MAGNETIC, 'probe_front')
        checks.add_relative(f'{order}_front_B', front, MU0 * _FACE_FIELD, _INNER_TOLERANCE)
        checks.add_relative(f'{order}_shielding', behind / front, ratio, _INNER_TOLERANCE)
        checks.add_relative(f'{order}_sheet_loss', _derived_value(results, 'P_shield'), loss, _INNER_TOLERANCE)
        checks.add_relative(f'{order}_energy', _derived_value(results, 'W'), energy, _INNER_TOLERANCE)
        checks.add_bound(f'{order}_eddy_loss', abs(_derived_value(results, 'P')) / loss, _INNER_TOLERANCE)
    return checks.result(shielding=ratio, loss=loss, energy=energy)


# ---- magnet3d_fem_thin_shell (heavy, gmsh): thin magnetic spherical shell in a uniform field ----
_SPHERE_RADIUS = 1e-4        # m
_SPHERE_BOX = 12.0 * _SPHERE_RADIUS
_SPHERE_SIZES = (2.0 * _SPHERE_RADIUS, _SPHERE_RADIUS / 3.0)   # m: maximum element size, on the sphere
_SHEET_3D_MU = 1000.0
_SHEET_3D_THICKNESS = 1e-6   # m: d / R = 0.01, 2 mu_r d / (3 R) = 6.7
_SPHERE_FIELD = 1e-3         # T, applied B_z
_SPHERE_TOLERANCE = 0.03     # faceted sphere, far boundary ~(1/6)^3, P2


def _sphere_shell_runs():
    """The quadratic shell run on gmsh tetrahedra (thin_layer on the sphere's interface faces, air everywhere); {}
    without gmsh (the check then passes as skipped)."""
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    centre = 0.5 * _SPHERE_BOX
    mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=_SPHERE_SIZES[0], max_ratio=1.3,
                    mesher='gmsh', refinements=[RefinementSpec('sphere', _SPHERE_SIZES[1])])
    return {'quadratic': _fem_spec(
        '3D thin magnetic spherical shell in a uniform field on gmsh tetrahedra', (_SPHERE_BOX,) * 3,
        [FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': 0.0, 'B_z': _SPHERE_FIELD}),
         FeatureSpec('foil', 'thin_layer', ['sphere'], {'thickness': _SHEET_3D_THICKNESS,
                                                        'relative_permeability': _SHEET_3D_MU}),
         FeatureSpec('probe_centre', 'probe', ['centre_point'], {'component': 'B_abs'})],
        materials=[MaterialSpec('air', properties={'mu_dc': 1.0}, selection=['all'])],
        geometry=[GeometrySpec('sphere', 'sphere', {'cx': centre, 'cy': centre, 'cz': centre, 'r': _SPHERE_RADIUS}),
                  GeometrySpec('centre_point', 'point', {'x': centre, 'y': centre, 'z': centre})],
        mesh=mesh)}


def _check_sphere_shell(results_by_name):
    """B_abs at the centre against B0 / (1 + 2 mu_r d / (3 R)) (thin sheet); the thick-shell value
    9 mu_r B0 / ((2 mu_r + 1)(mu_r + 2) - 2 (a / b)^3 (mu_r - 1)^2) for information."""
    if not results_by_name:
        return {'measured': 0.0, 'expected': 0.0, 'error': 0.0, 'tolerance': _SPHERE_TOLERANCE,
                'details': {'skipped': 'gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)'}}
    mu = _SHEET_3D_MU
    expected = _SPHERE_FIELD / (1.0 + 2.0 * mu * _SHEET_3D_THICKNESS / (3.0 * _SPHERE_RADIUS))
    cube = (_SPHERE_RADIUS / (_SPHERE_RADIUS + _SHEET_3D_THICKNESS)) ** 3
    thick = 9.0 * mu * _SPHERE_FIELD / ((2.0 * mu + 1.0) * (mu + 2.0) - 2.0 * cube * (mu - 1.0) ** 2)
    measured = last_value(results_by_name['quadratic'], _MAGNETIC, 'probe_centre')
    return scaled_worst_result({'B_centre': _relative(measured, expected)}, {'B_centre': _SPHERE_TOLERANCE},
                               measured=measured, expected_thin=expected, thick_shell=thick)


# ---- magnetic_fields_transient: thin sheet and impedance boundary under a field step (backward Euler and BDF2) ----
_STEP_FIELD = 1e3              # A/m, applied H_y on x_hi switched on at t = 0+ (waveform 'constant')
_STEP_HEIGHT = 0.5e-3          # m, y extent (perfect magnetic conductor y faces: a 1D cut along x, no mirror images)
_STEP_ELEMENT = 0.25e-3        # m, uniform triangles: no conductor meshed, A linear in the air (exact in P1)
_STEP_SCHEMES = ('backward_euler', 'bdf2')
_STEP_PROBE_TOLERANCE = 1e-5   # FEM against the replayed recursion: float32 probe samples, float64 solves
_STEP_BALANCE_TOLERANCE = 1e-8   # |energy_balance_error| / input_energy: one linear solve per step (round-off)
_SHEET_GAP = 1e-3              # m: insulation on x_lo, the air gap L, the sheet at x = L, air to x_hi = 2 L
_STEP_SHEET_THICKNESS = 5e-6   # m, copper: tau = mu0 sigma d L = 0.364 us; delta at 1 / dt is 21 um > 2 d
_SHEET_DT, _SHEET_STEPS = 2e-8, 60   # s (tau / dt ~ 18), steps (~3.3 tau)
_SHEET_GAP_PROBE = 0.375e-3    # m, in gap elements away from the doubled sheet nodes (A = a1 x / L)
# the 2-node recursion against B0 (1 - exp(-t / tau)): the scheme's error (backward Euler ~ dt / (2 e tau) ~ 1 % of
# B0, BDF2 ~ 1e-3) and the sheet's own reluctance (d / L = 5e-3)
_SHEET_TAU_TOLERANCE = 2e-2
_SHEET_LOSS_TOLERANCE = 1e-6   # sheet_loss and surface_loss_energy against the replay's rate^T D rate (float64)
_IMPEDANCE_LENGTH = 1e-3       # m: impedance_boundary on x_lo (the conductor beyond the window), air to x_hi
_IMPEDANCE_DT, _IMPEDANCE_STEPS = 1e-6, 200   # s, steps: 1 / (2 pi dt) = 159 kHz, 1 / (2 pi duration) = 796 Hz
_IMPEDANCE_BAND = (100.0, 1e6)   # Hz, the fit band (DEFAULT_POLES branches over 4 decades)
_STEP_PROBE = 0.125e-3         # m: A = a_lo - mu0 H0 x in the air
_IMPEDANCE_FROM_STEP = 20      # samples from t = 20 dt on against the half space (scheme error ~ 1 / (8 n))
_IMPEDANCE_EXACT_TOLERANCE = 3e-2   # FEM against -2 (H0 / kappa) sqrt(t / pi): the fit (~1 %) and the scheme
_IMPEDANCE_FIT_TOLERANCE = 2e-2     # the fit's continuous step response against 2 sqrt(t / pi) at the same times


def _step_spec(title, length, features, geometry, dt, steps, scheme, derived_values):
    """Time-dependent magnetic_fields_transient on the length x _STEP_HEIGHT window: H_y = _STEP_FIELD stepped on at
    x_hi, perfect magnetic conductor y faces, fixed dt (duration = steps dt: exactly `steps` ticks)."""
    from .selftests_transient import _spec as _transient_spec
    common = [FeatureSpec('applied', 'magnetic_field', ['x_hi'], {'H_x': 0.0, 'H_y': _STEP_FIELD,
                                                                   'waveform': 'constant'}),
              FeatureSpec('walls', 'perfect_magnetic_conductor', ['y_lo', 'y_hi'])]
    values = [_scalar_value('E_balance', f'{_MAGNETIC}_energy_balance_error'),
              _scalar_value('E_input', f'{_MAGNETIC}_input_energy'), *derived_values]
    return _transient_spec(f'{title} ({scheme})', (length, _STEP_HEIGHT), [*common, *features], _STEP_ELEMENT, [],
                           geometry, {'time_step': dt, 'time_scheme': scheme}, steps * dt, derived_values=values)


def _probe_series(results, feature, dt, count):
    """(step numbers n >= 1, float64 values) of a probe series sampled at t = n dt."""
    result = results.result(_MAGNETIC, feature)
    steps = np.rint(np.asarray(result['t'], dtype=np.float64) / dt).astype(np.int64)
    values = np.asarray(result['values'], dtype=np.float64)
    keep = (steps >= 1) & (steps <= count)
    if not keep.any():
        raise ValueError(f"probe '{feature}' recorded no sample between dt and {count} dt")
    return steps[keep], values[keep]


def _step_balance(checks, scheme, results):
    derived = results.summary()['derived']
    supplied = float(derived['E_input'])
    checks.add_error(f'{scheme}_energy_balance', abs(float(derived['E_balance'])) / abs(supplied),
                     _STEP_BALANCE_TOLERANCE, input_energy=supplied)


def _sheet_step_specs():
    """Per scheme: insulation x_lo, a copper thin_layer on the x = L edge of the object [L, 2 L] (its window-edge
    parts dropped), the field step on x_hi; A_z probe in the gap; sheet_loss and surface_loss_energy."""
    point = GeometrySpec('gap_point', 'point', {'x': _SHEET_GAP_PROBE, 'y': 0.5 * _STEP_HEIGHT})
    features = [FeatureSpec('ground', 'magnetic_insulation', ['x_lo']),
                FeatureSpec('sheet', 'thin_layer', ['right'], {'thickness': _STEP_SHEET_THICKNESS,
                                                               'conductivity': _COPPER,
                                                               'relative_permeability': 1.0}),
                FeatureSpec('gap', 'probe', ['gap_point'], {'component': 'A_z'})]
    geometry = [GeometrySpec('right', 'rectangle', {'x0': _SHEET_GAP, 'y0': 0.0, 'x1': 2.0 * _SHEET_GAP,
                                                    'y1': _STEP_HEIGHT}), point]
    values = [_scalar_value('P_sheet', f'{_MAGNETIC}_sheet_loss'),
              _scalar_value('E_surface', f'{_MAGNETIC}_surface_loss_energy')]
    return {scheme: _step_spec('Self-test: thin conducting sheet under a field step (magnetic_fields_transient)',
                               2.0 * _SHEET_GAP, features, geometry, _SHEET_DT, _SHEET_STEPS, scheme, values)
            for scheme in _STEP_SCHEMES}


def _sheet_step_replay(scheme, gap=_SHEET_GAP, dt=_SHEET_DT, n_steps=_SHEET_STEPS):
    """(a1 at t = dt .. n dt, the loss rate rate^T D rate per step) of the 2-node recursion of the sheet's sides per
    unit height (2D) / area (3D) (the air condensed: g = nu0 / L from the gap side; the air in front passes H0 on:
    load -H0): [[g + nu / d, -nu / d], [-nu / d, nu / d]] a + sigma d [[1/3, 1/6], [1/6, 1/3]] dA/dt = (0, -H0),
    dA/dt ~ c a - history / dt of core.time_stepping.bdf_coefficients (BDF2: a backward-Euler first step)."""
    from ...core.time_stepping import bdf_coefficients
    reluctance = _NU0 / _STEP_SHEET_THICKNESS
    stiffness = np.array([[_NU0 / gap + reluctance, -reluctance], [-reluctance, reluctance]])
    damping = _COPPER * _STEP_SHEET_THICKNESS * np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]])
    load = np.array([0.0, -_STEP_FIELD])
    states, dt_previous = [np.zeros(2)], None
    gap_side, losses = np.empty(n_steps), np.empty(n_steps)
    for step in range(n_steps):
        c0, weight, weight_previous = bdf_coefficients(dt, dt_previous, scheme)
        history = weight * states[-1] + (weight_previous * states[-2] if weight_previous else 0.0)
        scale = c0 / dt
        values = np.linalg.solve(stiffness + scale * damping, load + damping @ history / dt)
        rate = scale * values - history / dt
        gap_side[step], losses[step] = values[0], float(rate @ damping @ rate)
        states.append(values)
        dt_previous = dt
    return gap_side, losses


def _check_sheet_step(results_by_name):
    """Per scheme: the gap probe against the replayed 2-node recursion (exact), the gap B_y = -a1 / L against B0 (1 -
    exp(-t / tau)), the sheet loss rate and cumulative loss against the replay, the energy balance."""
    checks = SubChecks()
    tau = MU0 * _COPPER * _STEP_SHEET_THICKNESS * _SHEET_GAP
    saturation = MU0 * _STEP_FIELD
    for scheme, results in results_by_name.items():
        gap_side, losses = _sheet_step_replay(scheme)
        steps, measured = _probe_series(results, 'gap', _SHEET_DT, _SHEET_STEPS)
        expected = gap_side[steps - 1] * (_SHEET_GAP_PROBE / _SHEET_GAP)
        checks.add_error(f'{scheme}_replay', _max_relative(measured, expected), _STEP_PROBE_TOLERANCE)
        field = -measured / _SHEET_GAP_PROBE
        analytic = saturation * (1.0 - np.exp(-steps * _SHEET_DT / tau))
        checks.add_error(f'{scheme}_tau', float(np.max(np.abs(field - analytic))) / saturation, _SHEET_TAU_TOLERANCE,
                         tau=tau)
        loss = _STEP_HEIGHT * losses   # per depth (1 m), the sheet's height
        checks.add_error(f'{scheme}_sheet_loss', _relative(_derived_value(results, 'P_sheet'), loss[-1]),
                         _SHEET_LOSS_TOLERANCE)
        checks.add_error(f'{scheme}_surface_loss_energy',
                         _relative(_derived_value(results, 'E_surface'), _SHEET_DT * float(loss.sum())),
                         _SHEET_LOSS_TOLERANCE)
        _step_balance(checks, scheme, results)
    return checks.result(tau=tau)


def _impedance_step_specs():
    """Per scheme: impedance_boundary (copper, the fit band _IMPEDANCE_BAND, default branches) on x_lo, the field
    step on x_hi; A_z probe near x_lo."""
    point = GeometrySpec('wall_point', 'point', {'x': _STEP_PROBE, 'y': 0.5 * _STEP_HEIGHT})
    features = [FeatureSpec('wall', 'impedance_boundary', ['x_lo'],
                            {'conductivity': _COPPER, 'relative_permeability': 1.0, 'f_min': _IMPEDANCE_BAND[0],
                             'f_max': _IMPEDANCE_BAND[1]}),
                FeatureSpec('near_wall', 'probe', ['wall_point'], {'component': 'A_z'})]
    return {scheme: _step_spec('Self-test: impedance half-space under a field step (magnetic_fields_transient)',
                               _IMPEDANCE_LENGTH, features, [point], _IMPEDANCE_DT, _IMPEDANCE_STEPS, scheme,
                               [_scalar_value('P_wall', f'{_MAGNETIC}_wall_loss')])
            for scheme in _STEP_SCHEMES}


def _check_impedance_step(results_by_name):
    """The fit's max relative error over its band (closed-form check against sqrt(j omega)) and its continuous step
    response against the half space's 2 sqrt(t / pi); per scheme the wall potential a_lo (probe + mu0 H0 x) against
    surface_impedance_fit.replay_step_response (the FEM recursion, exact) and against -2 (H0 / kappa) sqrt(t / pi)
    (from t = 20 dt), a non-negative wall loss, the energy balance."""
    from .surface_impedance_fit import (DEFAULT_POLES, FIT_TOLERANCE, admittance_scale, fit_sqrt_admittance,
                                        fitted_step_response, half_space_step_response, replay_step_response)
    checks = SubChecks()
    fit = fit_sqrt_admittance(*_IMPEDANCE_BAND, DEFAULT_POLES)
    kappa = admittance_scale(_COPPER, 1.0)
    checks.add_error('fit_error', fit.max_relative_error, FIT_TOLERANCE, branches=fit.n_branches)
    times = _IMPEDANCE_DT * np.arange(_IMPEDANCE_FROM_STEP, _IMPEDANCE_STEPS + 1)
    exact = half_space_step_response(times)
    checks.add_error('fit_step_response', _max_relative(fitted_step_response(fit, times), exact),
                     _IMPEDANCE_FIT_TOLERANCE)
    offset = MU0 * _STEP_FIELD * _STEP_PROBE
    for scheme, results in results_by_name.items():
        replay = replay_step_response(fit, kappa, _STEP_FIELD, _IMPEDANCE_DT, _IMPEDANCE_STEPS, scheme)
        steps, measured = _probe_series(results, 'near_wall', _IMPEDANCE_DT, _IMPEDANCE_STEPS)
        checks.add_error(f'{scheme}_replay', _max_relative(measured, replay[steps - 1] - offset),
                         _STEP_PROBE_TOLERANCE)
        late = steps >= _IMPEDANCE_FROM_STEP
        wall = measured[late] + offset
        half_space = -(_STEP_FIELD / kappa) * half_space_step_response(steps[late] * _IMPEDANCE_DT)
        checks.add_error(f'{scheme}_half_space', _max_relative(wall, half_space), _IMPEDANCE_EXACT_TOLERANCE)
        wall_loss = _derived_value(results, 'P_wall')
        checks.add(f'{scheme}_wall_loss', math.isfinite(wall_loss) and wall_loss >= 0.0, wall_loss)
        _step_balance(checks, scheme, results)
    return checks.result(kappa=kappa, fit_error=fit.max_relative_error)


# ---- magnetic_transient_3d_surface_step: interior sheet and outer-face impedance on a tiny Kuhn box (degree 1) ----
# The _INNER box (2 x 2 x 4 Kuhn cubes, 96 tetrahedra), PMC x faces, insulation y faces, H_x stepped on at z_hi: A_y
# is linear in z in the air (exact on Nedelec degree 1), so the FEM is the 1D recursion of the 2D cases
_SURFACE_3D_SHEET_DT, _SURFACE_3D_SHEET_STEPS = 1e-8, 60   # s (tau = mu0 sigma d L = 0.18 us: tau / dt ~ 18), steps
_SURFACE_3D_GAUGE = 1e-9       # quiet gauge: its term ~1e-9 of the curl term
_SURFACE_3D_REPLAY_TOLERANCE = 1e-4   # FEM against the replayed recursions (float32 probes, the gauge, round-off)
_SURFACE_3D_BALANCE_TOLERANCE = 1e-6  # |energy_balance_error| / input_energy (one linear solve per step)
_SURFACE_3D_SCHEMES = {'sheet': 'backward_euler', 'impedance': 'bdf2'}


def _surface_3d_specs():
    """'sheet': insulation also on z_lo, a copper thin_layer (d = _STEP_SHEET_THICKNESS) on the object 'below' (its
    interface z = _INNER_GAP the interior sheet across the whole cross-section), |B| probe behind it; 'impedance': a
    copper impedance_boundary on z_lo (fit band _IMPEDANCE_BAND), |B| probe in the air. Degree 1, fixed dt."""
    from .selftests_transient3d import _spec as _transient_3d_spec
    common = [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
              FeatureSpec('applied', 'magnetic_field', ['z_hi'], {'H_x': _STEP_FIELD, 'H_y': 0.0, 'H_z': 0.0,
                                                                  'waveform': 'constant'}),
              FeatureSpec('probe_behind', 'probe', ['behind'], {'component': 'B_abs'})]
    geometry = [GeometrySpec('behind', 'point', dict(zip('xyz', _INNER_POINTS['behind']))),
                GeometrySpec('below', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _INNER_SIZE[0],
                                              'y1': _INNER_SIZE[1], 'z1': _INNER_GAP})]
    balance = [_scalar_value('E_balance', f'{_MAGNETIC}_energy_balance_error'),
               _scalar_value('E_input', f'{_MAGNETIC}_input_energy'),
               _scalar_value('E_surface', f'{_MAGNETIC}_surface_loss_energy')]
    runs = {
        'sheet': ([FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi', 'z_lo']),
                   FeatureSpec('shield', 'thin_layer', ['below'], {'thickness': _STEP_SHEET_THICKNESS,
                                                                   'conductivity': _COPPER,
                                                                   'relative_permeability': 1.0})],
                  _SURFACE_3D_SHEET_DT, _SURFACE_3D_SHEET_STEPS, 'P_surface', 'shield_loss'),
        'impedance': ([FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
                       FeatureSpec('wall', 'impedance_boundary', ['z_lo'],
                                   {'conductivity': _COPPER, 'relative_permeability': 1.0,
                                    'f_min': _IMPEDANCE_BAND[0], 'f_max': _IMPEDANCE_BAND[1]})],
                      _IMPEDANCE_DT, _IMPEDANCE_STEPS, 'P_surface', 'wall_loss')}
    specs = {}
    for name, (features, dt, steps, value, scalar) in runs.items():
        scheme = _SURFACE_3D_SCHEMES[name]
        specs[name] = _transient_3d_spec(
            f'Self-test: 3D transient {name} under a field step ({scheme})', _INNER_SIZE, [*common, *features],
            _INNER_CELL, [], geometry, {'time_step': dt, 'time_scheme': scheme, 'discretization': 'linear',
                                        'gauge_regularization': _SURFACE_3D_GAUGE},
            steps * dt, derived_values=[*balance, _scalar_value(value, f'{_MAGNETIC}_{scalar}')])
    return specs


def _surface_3d_balance(checks, name, results):
    derived = results.summary()['derived']
    supplied = float(derived['E_input'])
    checks.add_error(f'{name}_energy_balance', abs(float(derived['E_balance'])) / abs(supplied),
                     _SURFACE_3D_BALANCE_TOLERANCE, input_energy=supplied)


def _check_surface_3d(results_by_name):
    """sheet: |B| behind against |a1| / L of the replayed 2-node recursion (the 2D case's, L = _INNER_GAP) and
    against mu0 H0 (1 - exp(-t / tau)), shield_loss and surface_loss_energy against the replay x the cross-section;
    impedance: the wall potential from input_energy = area H0 (mu0 H0 Lz - a_lo) (A_y linear in the air) against
    surface_impedance_fit.replay_step_response (exact) and against -2 (H0 / kappa) sqrt(t / pi) at the end, the air
    |B| against mu0 H0, a non-negative wall loss; both the energy balance."""
    from .surface_impedance_fit import (DEFAULT_POLES, admittance_scale, fit_sqrt_admittance,
                                        half_space_step_response, replay_step_response)
    checks = SubChecks()
    area = _INNER_SIZE[0] * _INNER_SIZE[1]
    saturation = MU0 * _STEP_FIELD
    tau = MU0 * _COPPER * _STEP_SHEET_THICKNESS * _INNER_GAP
    results = results_by_name.get('sheet')
    if results is not None:
        dt, count = _SURFACE_3D_SHEET_DT, _SURFACE_3D_SHEET_STEPS
        gap_side, losses = _sheet_step_replay(_SURFACE_3D_SCHEMES['sheet'], _INNER_GAP, dt, count)
        steps, measured = _probe_series(results, 'probe_behind', dt, count)
        checks.add_error('sheet_replay', _max_relative(measured, np.abs(gap_side[steps - 1]) / _INNER_GAP),
                         _SURFACE_3D_REPLAY_TOLERANCE)
        analytic = saturation * (1.0 - np.exp(-steps * dt / tau))
        checks.add_error('sheet_tau', float(np.max(np.abs(measured - analytic))) / saturation, _SHEET_TAU_TOLERANCE,
                         tau=tau)
        checks.add_error('sheet_loss', _relative(_derived_value(results, 'P_surface'), area * losses[-1]),
                         _SURFACE_3D_REPLAY_TOLERANCE)
        checks.add_error('sheet_surface_loss_energy',
                         _relative(_derived_value(results, 'E_surface'), dt * area * float(losses.sum())),
                         _SURFACE_3D_REPLAY_TOLERANCE)
        _surface_3d_balance(checks, 'sheet', results)
    results = results_by_name.get('impedance')
    kappa = admittance_scale(_COPPER, 1.0)
    if results is not None:
        fit = fit_sqrt_admittance(*_IMPEDANCE_BAND, DEFAULT_POLES)
        replay = replay_step_response(fit, kappa, _STEP_FIELD, _IMPEDANCE_DT, _IMPEDANCE_STEPS,
                                      _SURFACE_3D_SCHEMES['impedance'])
        supplied = abs(_derived_value(results, 'E_input'))
        wall = saturation * _INNER_SIZE[2] - supplied / (area * _STEP_FIELD)   # a_lo at the end
        checks.add_error('impedance_replay', _relative(wall, replay[-1]), _SURFACE_3D_REPLAY_TOLERANCE)
        half_space = -(_STEP_FIELD / kappa) * float(half_space_step_response(
            np.array([_IMPEDANCE_STEPS * _IMPEDANCE_DT]))[0])
        checks.add_error('impedance_half_space', _relative(wall, half_space), _IMPEDANCE_EXACT_TOLERANCE)
        checks.add_relative('impedance_air_B', last_value(results, _MAGNETIC, 'probe_behind'), saturation,
                            _SURFACE_3D_REPLAY_TOLERANCE)
        wall_loss = _derived_value(results, 'P_surface')
        checks.add('impedance_wall_loss', math.isfinite(wall_loss) and wall_loss >= 0.0, wall_loss)
        _surface_3d_balance(checks, 'impedance', results)
    return checks.result(tau=tau, kappa=kappa)


# ---- magnetic_ac_3d_thin_gap_flux / _core, magnetic_transient_3d_thin_gap: thin_gap of the Nedelec A types ----
# flux-held box: the _INNER air box, every face insulation holding the external B_z, the gap sheet across the whole
# cross-section at z = _INNER_GAP
_GAP3D_FIELD = 1e-3              # T, the external B_z
_GAP3D_THICKNESS = 2e-5          # m
_GAP3D_MU = 2.0                  # gap relative_permeability
_GAP3D_EXACT_TOLERANCE = 1e-4    # A = A0 exactly (uniform B_z) up to the gauge term
# gapped core: a closed iron magnetic circuit around a square coil (axis z), on cubes of _GAP3D_CELL; boxes in cells
_GAP3D_CELL = 1e-3               # m
_GAP3D_CELLS = (8, 8, 6)
_GAP3D_BOXES = {'block': ((0, 0, 0), (8, 8, 6)), 'coil_outer': ((2, 2, 2), (6, 6, 4)),
                'coil_hole': ((2, 2, 2), (6, 6, 4)), 'coil_inner': ((3, 3, 2), (5, 5, 4)),
                'core': ((3, 3, 2), (5, 5, 4))}   # coil_hole = coil_outer: an object feeds one composite only
_GAP3D_PLANE = 3                 # cells: the gap sheet z = 3 cells over the core section (3 .. 5 cells in x and y)
_GAP3D_IRON_MU = 1e4
_GAP3D_CORE_THICKNESS = 1e-5     # m: R_gap = d / (mu0 A_c) ~ 10 x the iron path's
_GAP3D_TURNS, _GAP3D_CURRENT = 100, 1.0   # -, A
_GAP3D_CORE_TOLERANCE = 5e-2     # the gap's bypass through the winding air (~1 %), the winding leakage, B_n spread
_GAP3D_IDENTITY_TOLERANCE = 1e-4   # W = L I^2 / 4 (AC) or lambda I / 2 (transient): the gauge term
_GAP3D_AC_TOLERANCE = 1e-4       # transient against AC on one mesh (another gauge scaling)
_GAP3D_BALANCE_TOLERANCE = 1e-6  # |energy_balance_error| / input_energy (one linear solve per step)
_GAP3D_DT, _GAP3D_STEPS = 1e-3, 4   # s (no conductor: every step is the static field), steps; drives ramp over 3 dt
# quiet gauge (all runs): ~1e-9 of the air curl term, ~1e-5 of the mu 1e4 iron's (the default 1e-6 would bring the
# iron's share of W = L I^2 / 4 to about the identity tolerance)
_GAP3D_GAUGE = 1e-9


def _gap3d_ac_settings(order):
    return {'frequency': _GAP_FREQUENCY, 'discretization': order, 'gauge_regularization': _GAP3D_GAUGE}


def _gap3d_transient_settings(order):
    return {'time_step': _GAP3D_DT, 'time_scheme': 'backward_euler', 'discretization': order,
            'gauge_regularization': _GAP3D_GAUGE}


def _gap3d_ramp():
    return {'waveform': 'constant', 'ramp_time': (_GAP3D_STEPS - 1) * _GAP3D_DT}


def _gap3d_balance_values():
    return [_scalar_value('E_balance', f'{_MAGNETIC}_energy_balance_error'),
            _scalar_value('E_input', f'{_MAGNETIC}_input_energy')]


def _gap3d_flux_spec(order, transient=False):
    """The _INNER air box, every face insulation holding the external B_z (A0 = B x (r - c) / 2), a thin_gap on the
    full-section sheet z = _INNER_GAP; AC at _GAP_FREQUENCY, or a transient run with the field ramped on."""
    geometry = [GeometrySpec('gap_sheet', 'sheet', {'normal': 'z', 'position': _INNER_GAP, 'shape': 'rectangle',
                                                    'x0': 0.0, 'y0': 0.0, 'x1': _INNER_SIZE[0],
                                                    'y1': _INNER_SIZE[1]})]
    field = {'B_x': 0.0, 'B_y': 0.0, 'B_z': _GAP3D_FIELD}
    gap = FeatureSpec('gap', 'thin_gap', [], {'sheet': 'gap_sheet', 'thickness': _GAP3D_THICKNESS,
                                              'relative_permeability': _GAP3D_MU})
    energy = _scalar_value('W', f'{_MAGNETIC}_energy')
    if not transient:
        spec = _ac_spec(f'3D thin gap in a held uniform field ({order})', _INNER_SIZE,
                        [FeatureSpec('applied', 'external_field', ['all'], field), gap], _INNER_CELL,
                        geometry=geometry, settings=_gap3d_ac_settings(order))
        spec.derived_values = [energy]
        return spec
    from .selftests_transient3d import _spec as _transient_3d_spec
    return _transient_3d_spec(
        f'3D transient thin gap in a held uniform field ({order})', _INNER_SIZE,
        [FeatureSpec('applied', 'external_field', ['all'], {**field, **_gap3d_ramp()}), gap], _INNER_CELL, [],
        geometry, _gap3d_transient_settings(order), _GAP3D_STEPS * _GAP3D_DT,
        derived_values=[energy, *_gap3d_balance_values()])


def _gap3d_flux_expected(factor):
    """(gap energy, total energy) [J] of the held uniform field: factor d nu B0^2 A and factor B0^2 V / mu0 + the gap
    (factor 1/4: AC peak phasors, 1/2: static)."""
    area = _INNER_SIZE[0] * _INNER_SIZE[1]
    gap = factor * _GAP3D_THICKNESS * _GAP3D_FIELD ** 2 * area / (MU0 * _GAP3D_MU)
    return gap, factor * _GAP3D_FIELD ** 2 * area * _INNER_SIZE[2] / MU0 + gap


def _gap3d_core_spec(order, gap=True, transient=False):
    """The gapped core: iron (mu_dc _GAP3D_IRON_MU) everywhere but the winding (box coil_outer minus coil_inner, axis
    z, _GAP3D_TURNS turns of _GAP3D_CURRENT), every face insulation; gap: a thin_gap on the core section at z =
    _GAP3D_PLANE cells. AC at _GAP_FREQUENCY, or a transient run with the current ramped on."""
    def cells(corner):
        return tuple(index * _GAP3D_CELL for index in corner)

    geometry = [_box(name, cells(low), cells(high)) for name, (low, high) in _GAP3D_BOXES.items()]
    geometry += [GeometrySpec('winding', 'difference', {'base': 'coil_outer', 'subtract': ['coil_inner']}),
                 GeometrySpec('shell', 'difference', {'base': 'block', 'subtract': ['coil_hole']})]
    low, high = _GAP3D_BOXES['core']
    coil = {'axis': 'z', 'turns': _GAP3D_TURNS, 'current': _GAP3D_CURRENT}
    features = [FeatureSpec('coil', 'coil', ['winding'], {**coil, 'drive': 'current', **_gap3d_ramp()}
                            if transient else coil)]
    if gap:
        geometry.append(GeometrySpec('gap_sheet', 'sheet', {
            'normal': 'z', 'position': _GAP3D_PLANE * _GAP3D_CELL, 'shape': 'rectangle',
            'x0': low[0] * _GAP3D_CELL, 'y0': low[1] * _GAP3D_CELL, 'x1': high[0] * _GAP3D_CELL,
            'y1': high[1] * _GAP3D_CELL}))
        features.append(FeatureSpec('gap', 'thin_gap', [], {'sheet': 'gap_sheet', 'thickness': _GAP3D_CORE_THICKNESS,
                                                            'relative_permeability': 1.0}))
    materials = [MaterialSpec('iron', properties={'mu_dc': _GAP3D_IRON_MU}, selection=['shell', 'core'])]
    size = cells(_GAP3D_CELLS)
    title = f"3D {'gapped' if gap else 'closed'} core ({order})"
    if not transient:
        return _ac_spec(title, size, features, _GAP3D_CELL, materials=materials, geometry=geometry,
                        settings=_gap3d_ac_settings(order))
    from .selftests_transient3d import _spec as _transient_3d_spec
    return _transient_3d_spec(f'{title}, transient', size, features, _GAP3D_CELL, materials, geometry,
                              _gap3d_transient_settings(order), _GAP3D_STEPS * _GAP3D_DT,
                              derived_values=[_scalar_value('W', f'{_MAGNETIC}_energy'), *_gap3d_balance_values()])


def _gap3d_core_reluctance():
    """R_gap = d / (mu0 A_c) [1/H] of the core gap."""
    low, high = _GAP3D_BOXES['core']
    area = (high[0] - low[0]) * (high[1] - low[1]) * _GAP3D_CELL ** 2
    return _GAP3D_CORE_THICKNESS / (MU0 * area), area


def _ac_gap3d_flux_specs():
    return {order: _gap3d_flux_spec(order) for order in ('linear', 'quadratic')}


def _check_ac_gap3d_flux(results_by_name):
    """Gap energy, mean |B_n| and the energy scalar against the held uniform field (exact)."""
    gap_energy, energy = _gap3d_flux_expected(0.25)
    checks = SubChecks()
    for order, results in results_by_name.items():
        gap = results.result(_MAGNETIC, 'gap')
        checks.add_relative(f'{order}_gap_energy', float(gap['energy']), gap_energy, _GAP3D_EXACT_TOLERANCE)
        checks.add_relative(f'{order}_mean_B_n', float(gap['mean_B_n']), _GAP3D_FIELD, _GAP3D_EXACT_TOLERANCE)
        checks.add_relative(f'{order}_energy', _derived_value(results, 'W'), energy, _GAP3D_EXACT_TOLERANCE)
    return checks.result(gap_energy=gap_energy, energy=energy)


def _ac_gap3d_core_specs():
    # degree 1 only: the degree-2 normal-curl table is checked exactly by fem_nedelec_faces3d_terms and in a solve by
    # magnetic_ac_3d_thin_gap_flux; quadratic core runs cost ~4x the case for a 5 % check
    return {f'linear_{kind}': _gap3d_core_spec('linear', gap=kind == 'gap') for kind in ('gap', 'closed')}


def _check_gap3d_core_run(checks, name, results, closed_inductance=None):
    """AC gapped-core checks of one run; returns its inductance [H]."""
    coil = results.result(_MAGNETIC, 'coil')
    inductance = float(coil['inductance'])
    energy = float(coil['energy'])
    checks.add_error(f'{name}_energy_identity', abs(energy - 0.25 * inductance * _GAP3D_CURRENT ** 2) / energy,
                     _GAP3D_IDENTITY_TOLERANCE)
    reluctance, area = _gap3d_core_reluctance()
    if closed_inductance is not None:
        checks.add_relative(f'{name}_gap_reluctance', _GAP3D_TURNS ** 2 * (1.0 / inductance - 1.0 / closed_inductance),
                            reluctance, _GAP3D_CORE_TOLERANCE)
    gap = results.result(_MAGNETIC, 'gap')
    mean = float(gap['mean_B_n'])
    checks.add_relative(f'{name}_gap_flux', mean * area, inductance * _GAP3D_CURRENT / _GAP3D_TURNS,
                        _GAP3D_CORE_TOLERANCE)
    checks.add_relative(f'{name}_gap_energy', float(gap['energy']), 0.25 * reluctance * (mean * area) ** 2,
                        _GAP3D_CORE_TOLERANCE)
    return inductance


def _check_ac_gap3d_core(results_by_name):
    """Degree 1: W = L I^2 / 4 (the gap term in the operator and the energy alike), N^2 (1 / L_gap - 1 / L_closed)
    against R_gap (the iron path drops out), the gap flux mean_B_n A_c against L I / N, the gap energy against
    R_gap (mean_B_n A_c)^2 / 4."""
    checks = SubChecks()
    inductances = {}
    for order in ('linear',):
        closed = float(results_by_name[f'{order}_closed'].result(_MAGNETIC, 'coil')['inductance'])
        inductances[f'{order}_closed'] = closed
        inductances[f'{order}_gap'] = _check_gap3d_core_run(checks, order, results_by_name[f'{order}_gap'], closed)
    return checks.result(inductances=inductances, gap_reluctance=_gap3d_core_reluctance()[0])


def _transient_gap3d_specs():
    return {'core': _gap3d_core_spec('linear', transient=True), 'core_ac': _gap3d_core_spec('linear'),
            'flux': _gap3d_flux_spec('linear', transient=True)}


def _gap3d_balance(checks, name, results):
    supplied = _derived_value(results, 'E_input')
    checks.add_error(f'{name}_energy_balance', abs(_derived_value(results, 'E_balance')) / abs(supplied),
                     _GAP3D_BALANCE_TOLERANCE, input_energy=supplied)


def _check_transient_gap3d(results_by_name):
    """core (the drive at full current after the ramp): lambda / I against the AC inductance of the same mesh, W =
    lambda I / 2, the gap energy against twice the AC one (peak phasors), the energy balance; flux: the held uniform
    field's gap energy, mean |B_n| and energy (exact), the energy balance."""
    checks = SubChecks()
    reference = results_by_name['core_ac']
    ac_coil, ac_gap = reference.result(_MAGNETIC, 'coil'), reference.result(_MAGNETIC, 'gap')
    results = results_by_name['core']
    coil = results.result(_MAGNETIC, 'coil')
    current, linkage = float(coil['current']), float(coil['flux_linkage'])
    checks.add_relative('core_current', current, _GAP3D_CURRENT, _GAP3D_EXACT_TOLERANCE)
    checks.add_relative('core_inductance_vs_ac', linkage / current, float(ac_coil['inductance']), _GAP3D_AC_TOLERANCE)
    energy = _derived_value(results, 'W')
    checks.add_error('core_energy_identity', abs(energy - 0.5 * linkage * current) / energy,
                     _GAP3D_IDENTITY_TOLERANCE)
    checks.add_relative('core_gap_energy_vs_ac', float(results.result(_MAGNETIC, 'gap')['energy']),
                        2.0 * float(ac_gap['energy']), _GAP3D_AC_TOLERANCE)
    _gap3d_balance(checks, 'core', results)
    results = results_by_name['flux']
    gap_energy, energy = _gap3d_flux_expected(0.5)
    gap = results.result(_MAGNETIC, 'gap')
    checks.add_relative('flux_gap_energy', float(gap['energy']), gap_energy, _GAP3D_EXACT_TOLERANCE)
    checks.add_relative('flux_mean_B_n', float(gap['mean_B_n']), _GAP3D_FIELD, _GAP3D_EXACT_TOLERANCE)
    checks.add_relative('flux_energy', _derived_value(results, 'W'), energy, _GAP3D_EXACT_TOLERANCE)
    _gap3d_balance(checks, 'flux', results)
    return checks.result(inductance=linkage / current, ac_inductance=float(ac_coil['inductance']))


# ---- cases ----
THIN_LAYER_AC_CASES = (
    SelfTestCase(
        name='magnet_ac_fem_thin_sheet',
        label='Magnetic fields AC on triangles: thin conducting sheet vs resolved slab',
        description=(f'Planar 1D layout (1 x {_HEIGHT * 1e3:g} mm, symmetry y faces, P2 triangles of '
                     f'{_FIELD_ELEMENT * 1e6:g} um (thin), {_SHEET_ELEMENT * 1e6:g} um (meshed)): '
                     f'A0 = {_DRIVE_POTENTIAL:g} T m held on the first {_DRIVE_STRIP * 1e6:g} um, a sheet of d = '
                     f'{_SHEET_THICKNESS * 1e6:g} um, copper sigma, mu_r {_SHEET_MU:g} at x = {_SHEET_X * 1e3:g} mm, '
                     f'f = {_SKIN_FREQUENCY:g} Hz (d / delta ~ 1). thin: thin_layer on the outline of [x_s, L], A = '
                     '0 held on [L - d, L]; meshed: the slab [x_s, x_s + d] resolved, insulation x_hi (the same air '
                     'spans). Closed form: air A linear on both sides, the exact two-port nu gamma [[coth, -csch], '
                     '[-csch, coth]](gamma d) between them; |A| at two probes, the sheet loss (thin: scalar '
                     'sheet_loss, meshed: eddy_loss) and the energy (x 4: y mirror images): thin relative '
                     f'{_EXACT_TOLERANCE:g} (exact in P2), meshed and thin vs meshed loss {_RESOLVED_TOLERANCE:g}. '
                     'error = the largest error over its tolerance; tolerance 1.'),
        specs=_sheet_specs, check=_check_sheet),
    SelfTestCase(
        name='magnet_ac_fem_thin_gap',
        label='Magnetic fields AC on triangles: thin gap in series with iron (slab and C-core)',
        description=('magnetic_fields_ac, P2, no conductor (the phasor is the static field). slab: the 1D layout (1 x '
                     f'{_HEIGHT * 1e3:g} mm, symmetry y faces, {_FIELD_ELEMENT * 1e6:g} um triangles) filled with '
                     f'iron (mu_dc {_GAP_SLAB_IRON_MU:g}), external_field B_y = {_GAP_SLAB_FIELD:g} T held on the x '
                     f'faces, a thin_gap (d = {_GAP_SLAB_THICKNESS * 1e6:g} um, mu_r {_GAP_SLAB_GAP_MU:g}) on the line '
                     'across the window at mid height: A stays linear (exact), the time-averaged energy against half '
                     'the series-reluctance energy B0^2 L (H / mu_iron + d / mu_gap) / 2 (x 4: the y mirror images; '
                     f'the gap 5 / 6 of it), relative {_EXACT_TOLERANCE:g}. c_core: the thin-gap C-core of '
                     f'magnet_fem_thin_gap on {_GAP_ELEMENT[0] * 1e3:g} mm cells (no gap refinement) at '
                     f'{_GAP_FREQUENCY:g} Hz against magnetostatics on the same mesh: 2 x the energy and the coil_go '
                     f'inductance, relative {_GAP_STATIC_TOLERANCE:g}. error = the largest error over its tolerance; '
                     'tolerance 1.'),
        specs=_ac_gap_specs, check=_check_ac_gap),
    SelfTestCase(
        name='magnet_ac_fem_thin_shell', label='Magnetic fields AC on triangles: shielding by a thin cylindrical shell',
        description=(f'Axisymmetric: a copper thin_layer (d = {_SHELL_THICKNESS * 1e6:g} um) on the outline r = '
                     f'{_SHELL_RADIUS * 1e3:g} mm of the core, psi held on the ring r in [{_SHELL_RING[0] * 1e3:g}, '
                     f'{_SHELL_RING[1] * 1e3:g}] mm (axial field), d / delta in {_SHELL_RATIOS} (one frequency each). '
                     'B_out / B_in from B_abs at a point inside and one between shell and ring: against the thin-'
                     'shell formula cosh(gamma d) + (gamma R / 2) sinh(gamma d) relative '
                     f'{_SHELL_FORMULA_TOLERANCE:g} (the model solved exactly up to the P2 air field), and against '
                     'the exact shell [R, R + d] (modified Bessel I0 / K0, scipy) relative '
                     f'{_SHELL_EXACT_TOLERANCE:g} (curvature error O(d / R) = 2 %). The maximum of B_abs over the '
                     f'core is the inside value, relative {_SHELL_FORMULA_TOLERANCE:g}. across: planar, a copper tube '
                     f'(thin_layer, d = {_ACROSS_THICKNESS * 1e6:g} um) and a copper rod, both off the window centre, '
                     'in a uniform external_field: the loss of each against the closed form of a cylinder across a '
                     f'field, relative {_ACROSS_TOLERANCE:g} (a net current would multiply it: each piece of metal '
                     'keeps net current 0). error = the largest error over its tolerance; tolerance 1.'),
        specs=_shell_specs, check=_check_shell),
    SelfTestCase(
        name='magnet_ac_fem_impedance_boundary',
        label='Magnetic fields AC on triangles: impedance boundary vs resolved conductor',
        description=(f'Planar 1D layout (1 x {_HEIGHT * 1e3:g} mm, P2 triangles of {_FIELD_ELEMENT * 1e6:g} um '
                     f'(impedance), {_IMPEDANCE_ELEMENT * 1e6:g} um (resolved)), A0 held on the drive strip, '
                     f'copper conductor [{_CONDUCTOR_X * 1e3:g}, 1] mm at f = {_SKIN_FREQUENCY:g} Hz (delta 99.6 um, '
                     '5 delta thick). impedance: impedance_boundary on the conductor (left out of the solve): probe, '
                     'wall_loss and energy against the Robin nu0 gamma closed form and the wall loss against int '
                     f'|H_t|^2 / (2 sigma delta) of the measured air B, relative {_EXACT_TOLERANCE:g}; resolved: '
                     'probe, eddy_loss and energy against the coth(gamma T) closed form, and the wall loss against '
                     f'the resolved eddy_loss, relative {_RESOLVED_TOLERANCE:g} (P2 skin layer; finite thickness '
                     '~1e-4). Totals x 4 (y mirror images). A thin_gap on the outline of an impedance conductor is '
                     "refused at the build, and builds with one warning with model_check 'warning'. error = the "
                     'largest error over its tolerance; tolerance 1.'),
        specs=_impedance_specs, check=_check_impedance),
)

THIN_GAP_CASES = (
    SelfTestCase(
        name='magnet_fem_thin_gap', label='Magnetostatics on triangles: thin gap vs meshed gap in a C-core',
        description=(f'The iron_c_core geometry with linear iron (mu_dc 4000), 200 turns at 1 A, P2 triangles '
                     f'({_GAP_ELEMENT[0] * 1e3:g} mm, {_GAP_ELEMENT[1] * 1e6:g} um around the gap): a meshed '
                     f'{_GAP * 1e3:g} mm air gap across the right limb against the closed limb with thin_gap '
                     '(thickness = the gap, mu_r 1) on a line across it. Energy and coil_go inductance, relative '
                     f'{_GAP_TOLERANCE:g}: the thin gap leaves out the fringing at the gap ends, ~(2 g / (pi w)) (1 + '
                     'ln(pi w / (2 g))) ~ 4 % of the gap reluctance (w = 10 mm limb), the gap ~60 % of the circuit. '
                     'error = the largest difference over its tolerance; tolerance 1.'),
        specs=_gap_specs, check=_check_gap),
)

THIN_LAYER_AC_3D_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_surface_terms',
        label='Magnetic fields AC 3D: impedance boundary and outer-face thin layer',
        description=(f'An air box {_FACE_SIZE[0] * 1e3:g} x {_FACE_SIZE[1] * 1e3:g} x {_FACE_SIZE[2] * 1e3:g} mm '
                     f'(builtin Kuhn tetrahedra, degree 2), PMC x faces, insulation y faces, H_x = {_FACE_FIELD:g} A/m '
                     f'applied on z_hi, f = {_FACE_FREQUENCY:g} Hz; on z_lo a copper impedance_boundary, resp. a '
                     f'copper thin_layer of d = {_FACE_HALF_SLAB * 1e3:g} mm with insulation behind (one face of the 4 '
                     'mm slab of magnetic_ac_3d_slab_skin_effect). H is uniform in the air (A linear in z: exact): the '
                     'wall loss against H0^2 / (2 sigma delta) resp. H0^2 Re(k tanh(k d)) / (2 sigma) per area, the '
                     'energy against the air plus surface value, eddy_loss 0; relative '
                     f'{_FACE_TOLERANCE:g} (gauge term). error = the largest error over its tolerance; tolerance 1.'),
        specs=_face_specs, check=_check_face),
    SelfTestCase(
        name='magnetic_ac_3d_interior_sheet',
        label='Magnetic fields AC 3D: interior thin sheet (doubled edge dofs) shielding a closed gap',
        description=(f'An air box {_INNER_SIZE[0] * 1e3:g} x {_INNER_SIZE[1] * 1e3:g} x {_INNER_SIZE[2] * 1e3:g} mm '
                     '(builtin Kuhn tetrahedra, degree 1 and 2), PMC x faces, insulation y faces and z_lo, H_x = '
                     f'{_FACE_FIELD:g} A/m applied on z_hi, f = {_INNER_FREQUENCY:g} Hz; a thin_layer (copper, mu_r '
                     f'{_INNER_MU:g}, d = {_INNER_THICKNESS * 1e3:g} mm, unmeshed) on the interface z = '
                     f'{_INNER_GAP * 1e3:g} mm of the box object below it, across the whole cross-section (its edges '
                     'split up to the window sides). A is linear in z in both air layers (exact): |B| behind / in '
                     'front against the closed form 1 / |cosh(k d) + k L sinh(k d) / mu_r| (L the gap), the sheet '
                     'loss against the Poynting flux into it, the energy against air plus sheet, eddy_loss 0; '
                     f'relative {_INNER_TOLERANCE:g} (gauge term).'),
        specs=_inner_specs, check=_check_inner),
    SelfTestCase(
        name='magnetic_ac_3d_thin_gap_flux',
        label='Magnetic fields AC 3D: thin gap in a held uniform field',
        description=(f'The air box {_INNER_SIZE[0] * 1e3:g} x {_INNER_SIZE[1] * 1e3:g} x {_INNER_SIZE[2] * 1e3:g} mm '
                     '(builtin Kuhn tetrahedra, degree 1 and 2), every face insulation holding the external_field '
                     f'B_z = {_GAP3D_FIELD:g} T, f = {_GAP_FREQUENCY:g} Hz; a thin_gap (d = '
                     f'{_GAP3D_THICKNESS * 1e6:g} um, mu_r {_GAP3D_MU:g}) on a sheet object across the whole '
                     f'cross-section at z = {_INNER_GAP * 1e3:g} mm. The held flux keeps B_z uniform (the gap term is '
                     'stationary on A0: its variation is d nu B0 times the circulation of the variation round the held '
                     'rim): the gap table energy against d B0^2 A / (4 mu0 mu_r), mean_B_n against B0, the energy '
                     f'scalar against B0^2 V / (4 mu0) plus the gap; relative {_GAP3D_EXACT_TOLERANCE:g} (gauge '
                     'term).'),
        specs=_ac_gap3d_flux_specs, check=_check_ac_gap3d_flux),
    SelfTestCase(
        name='magnetic_ac_3d_thin_gap_core',
        label='Magnetic fields AC 3D: thin gap in a closed iron core',
        description=(f'A {" x ".join(f"{count * _GAP3D_CELL * 1e3:g}" for count in _GAP3D_CELLS)} mm window of '
                     f'{_GAP3D_CELL * 1e3:g} mm Kuhn cubes (degree 1), iron (mu_dc {_GAP3D_IRON_MU:g}) '
                     f'everywhere but a square coil winding round z ({_GAP3D_TURNS} turns, {_GAP3D_CURRENT:g} A, f = '
                     f'{_GAP_FREQUENCY:g} Hz), every face insulation; a thin_gap (air, d = '
                     f'{_GAP3D_CORE_THICKNESS * 1e6:g} um) on a sheet over the core section inside the winding, and '
                     'the same core closed. The energy identity W = L I^2 / 4 of the gapped run (the gap '
                     f'term in the operator and in the energy alike; relative {_GAP3D_IDENTITY_TOLERANCE:g}), N^2 (1 / '
                     'L_gap - 1 / L_closed) against R_gap = d / (mu0 A_c) (the iron path drops out), the gap flux '
                     'mean_B_n A_c against L I / N and the gap table energy against R_gap (mean_B_n A_c)^2 / 4; '
                     f'relative {_GAP3D_CORE_TOLERANCE:g} (the bypass through the winding air, the winding leakage, '
                     'the spread of B_n).'),
        specs=_ac_gap3d_core_specs, check=_check_ac_gap3d_core),
)

THIN_LAYER_3D_CASES = (
    SelfTestCase(
        name='magnet3d_fem_thin_shell',
        label='Magnetostatics 3D on tetrahedra: thin magnetic spherical shell on gmsh tetrahedra',
        description=(f'Heavy, needs gmsh (else skipped and noted): thin_layer (mu_r {_SHEET_3D_MU:g}, d = '
                     f'{_SHEET_3D_THICKNESS * 1e6:g} um) on the interface of a sphere of radius '
                     f'{_SPHERE_RADIUS * 1e3:g} mm (air inside) at the centre of a {_SPHERE_BOX * 1e3:g} mm cube in '
                     f'B_z = {_SPHERE_FIELD:g} T, quadratic elements: B_abs at the centre against the thin-sheet B0 / '
                     f'(1 + 2 mu_r d / (3 R)), relative {_SPHERE_TOLERANCE:g} (faceted sphere, far boundary); the '
                     'thick-shell value reported (O(d / R) apart).'),
        specs=_sphere_shell_runs, check=_check_sphere_shell, heavy=True),
)

THIN_LAYER_TRANSIENT_CASES = (
    SelfTestCase(
        name='magnetic_transient_thin_gap',
        label='Transient magnetics: thin gap in series with iron (slab and C-core)',
        description=('magnetic_fields_transient (P1), no conductor: every backward-Euler step '
                     f'({_GAP_STEPS} of {_GAP_DT:g} s, drives stepped on at t = 0+) solves the static field. slab: '
                     f'the 1D layout (1 x {_HEIGHT * 1e3:g} mm, symmetry y faces, {_FIELD_ELEMENT * 1e6:g} um '
                     f'triangles) filled with iron (mu_dc {_GAP_SLAB_IRON_MU:g}), external_field B_y = '
                     f'{_GAP_SLAB_FIELD:g} T held on the x faces, a thin_gap (d = {_GAP_SLAB_THICKNESS * 1e6:g} um, '
                     f'mu_r {_GAP_SLAB_GAP_MU:g}) across the window at mid height: A linear (exact), magnetic_energy '
                     'against the series-reluctance energy B0^2 L (H / mu_iron + d / mu_gap) / 2 (x 4: the y mirror '
                     f'images; the gap 5 / 6 of it), relative {_EXACT_TOLERANCE:g}, |energy_balance_error| / '
                     f'input_energy {_STEP_BALANCE_TOLERANCE:g}. c_core: the thin-gap C-core of magnet_fem_thin_gap on '
                     f'{_GAP_ELEMENT[0] * 1e3:g} mm cells (no gap refinement), constant coil currents, against '
                     'magnetostatics (linear) on the same mesh: magnetic_energy and the coil_go flux linkage (1 A: '
                     f'the inductance), relative {_GAP_STATIC_TOLERANCE:g}. error = the largest error over its '
                     'tolerance; tolerance 1.'),
        specs=_transient_gap_specs, check=_check_transient_gap),
    SelfTestCase(
        name='magnetic_transient_thin_sheet_step',
        label='Transient magnetics: thin conducting sheet under a field step',
        description=(f'Planar 1D cut ({2.0 * _SHEET_GAP * 1e3:g} x {_STEP_HEIGHT * 1e3:g} mm, perfect magnetic '
                     f'conductor y faces, triangles of {_STEP_ELEMENT * 1e3:g} mm), backward Euler and BDF2: '
                     f'insulation on x_lo, a copper thin_layer (d = {_STEP_SHEET_THICKNESS * 1e6:g} um) at x = L = '
                     f'{_SHEET_GAP * 1e3:g} mm, H_y = {_STEP_FIELD:g} A/m stepped on at x_hi; {_SHEET_STEPS} steps '
                     f'of {_SHEET_DT * 1e9:g} ns. The gap field relaxes with tau = mu0 sigma d L: the gap A_z probe '
                     'against the replayed 2-node recursion of the sheet sides (the low-order sheet: tangential '
                     'reluctance nu / d, eddy current sigma d [[1/3, 1/6], [1/6, 1/3]] dA/dt) relative '
                     f'{_STEP_PROBE_TOLERANCE:g}, the gap B_y against mu0 H0 (1 - exp(-t / tau)) within '
                     f'{_SHEET_TAU_TOLERANCE:g} mu0 H0, sheet_loss and surface_loss_energy against the replay '
                     f'{_SHEET_LOSS_TOLERANCE:g}, |energy_balance_error| / input_energy {_STEP_BALANCE_TOLERANCE:g}.'),
        specs=_sheet_step_specs, check=_check_sheet_step),
    SelfTestCase(
        name='magnetic_transient_impedance_step',
        label='Transient magnetics: impedance half-space under a field step',
        description=(f'Planar 1D cut ({_IMPEDANCE_LENGTH * 1e3:g} x {_STEP_HEIGHT * 1e3:g} mm, perfect magnetic '
                     'conductor y faces), backward Euler and BDF2: a copper impedance_boundary on x_lo (fit over '
                     f'{_IMPEDANCE_BAND[0]:g} .. {_IMPEDANCE_BAND[1]:g} Hz, default branches), H_y = {_STEP_FIELD:g} '
                     f'A/m stepped on at x_hi; {_IMPEDANCE_STEPS} steps of {_IMPEDANCE_DT * 1e6:g} us. The fit '
                     'against sqrt(j omega) (max relative error over the band below the 1 % warning level) and its '
                     'continuous step response against the half space 2 sqrt(t / pi) relative '
                     f'{_IMPEDANCE_FIT_TOLERANCE:g}; the wall A_z against the fit\'s replayed scalar recursion '
                     f'relative {_STEP_PROBE_TOLERANCE:g} and against -2 H0 sqrt(mu0 t / (sigma pi)) from t = '
                     f'{_IMPEDANCE_FROM_STEP} dt relative {_IMPEDANCE_EXACT_TOLERANCE:g}; wall_loss >= 0; '
                     f'|energy_balance_error| / input_energy {_STEP_BALANCE_TOLERANCE:g}.'),
        specs=_impedance_step_specs, check=_check_impedance_step),
)

THIN_LAYER_TRANSIENT_3D_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_surface_step',
        label='Transient magnetics 3D: interior thin sheet and impedance boundary under a field step',
        description=(f'An air box {_INNER_SIZE[0] * 1e3:g} x {_INNER_SIZE[1] * 1e3:g} x {_INNER_SIZE[2] * 1e3:g} mm '
                     '(builtin Kuhn tetrahedra, Nedelec degree 1, gauge '
                     f'{_SURFACE_3D_GAUGE:g}), PMC x faces, insulation y faces, H_x = {_STEP_FIELD:g} A/m stepped on '
                     'at z_hi: A_y is linear in z in the air (exact), so both runs are the 1D recursions of the '
                     'magnetic_fields_transient cases. sheet (backward Euler, '
                     f'{_SURFACE_3D_SHEET_STEPS} steps of {_SURFACE_3D_SHEET_DT * 1e9:g} ns): insulation z_lo, a '
                     f'copper thin_layer (d = {_STEP_SHEET_THICKNESS * 1e6:g} um) on the interface z = '
                     f'{_INNER_GAP * 1e3:g} mm of the box below it (doubled edge dofs across the cross-section): |B| '
                     'behind against the replayed 2-node recursion relative '
                     f'{_SURFACE_3D_REPLAY_TOLERANCE:g} and against mu0 H0 (1 - exp(-t / tau)), tau = mu0 sigma d L, '
                     f'within {_SHEET_TAU_TOLERANCE:g} mu0 H0; shield_loss and surface_loss_energy against the replay. '
                     f'impedance (BDF2, {_IMPEDANCE_STEPS} steps of {_IMPEDANCE_DT * 1e6:g} us): a copper '
                     f'impedance_boundary on z_lo (fit over {_IMPEDANCE_BAND[0]:g} .. {_IMPEDANCE_BAND[1]:g} Hz): the '
                     'final wall potential from input_energy against the fit\'s replayed scalar recursion relative '
                     f'{_SURFACE_3D_REPLAY_TOLERANCE:g} and against -2 H0 sqrt(mu0 t / (sigma pi)) relative '
                     f'{_IMPEDANCE_EXACT_TOLERANCE:g}; wall_loss >= 0. Both: |energy_balance_error| / input_energy '
                     f'{_SURFACE_3D_BALANCE_TOLERANCE:g}.'),
        specs=_surface_3d_specs, check=_check_surface_3d),
    SelfTestCase(
        name='magnetic_transient_3d_thin_gap',
        label='Transient magnetics 3D: thin gap in a held field and in a closed iron core',
        description=('The two layouts of magnetic_ac_3d_thin_gap_flux and magnetic_ac_3d_thin_gap_core (degree 1, '
                     f'gauge {_GAP3D_GAUGE:g}), the drive (external field, coil current) ramped on over '
                     f'{_GAP3D_STEPS - 1} of {_GAP3D_STEPS} backward-Euler steps of {_GAP3D_DT * 1e3:g} ms (no '
                     'conductor: each step is the static field). Gapped core at full current: flux_linkage / current '
                     'against the magnetic_fields_ac_3d inductance of the same mesh and the gap energy against twice '
                     f'its time average, relative {_GAP3D_AC_TOLERANCE:g}; W = lambda I / 2, relative '
                     f'{_GAP3D_IDENTITY_TOLERANCE:g}. Held field: gap energy d B0^2 A / (2 mu0 mu_r), mean_B_n B0 and '
                     f'the energy scalar exact, relative {_GAP3D_EXACT_TOLERANCE:g}. Both: |energy_balance_error| / '
                     f'input_energy {_GAP3D_BALANCE_TOLERANCE:g} (the gap work (a - a_old)^T K a in the bookkeeping).'),
        specs=_transient_gap3d_specs, check=_check_transient_gap3d),
)
