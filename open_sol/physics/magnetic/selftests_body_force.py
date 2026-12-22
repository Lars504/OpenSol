"""Self-tests of the magnetic force_calculation (model.definition_force over body_force.py): the pull of an iron plate
across a uniform air gap, F = B^2 A / (2 mu0), on triangles (magnetostatics; magnetic_fields_ac: the time average, half
the static pull at the peak field) and on Kuhn tetrahedra (magnetostatics_3d, the gap between two ideal-iron poles),
and the torque on a tilted permeable elliptic cylinder in a uniform field (magnetostatics, triangles, infinite
elements) against the demagnetisation-factor closed form. The A types beyond: magnetic_fields_ac_3d on the gap
stack along z in a held B_z (the time average), the per-step series (ForceSeries) of magnetic_fields_transient and
magnetic_fields_transient_3d in a held sine field (every row against the pull at B(t_k)), and virtual work at constant
current (three magnetic_fields_transient runs of a flux-tight slot: the central difference of the stored energy against
the stress force). The H formulation types (magnetic_fields_h_transient / _3d, their element means through
host_stress_fields) run the gap stack with the field along the plates (the H types hold H_t, not B_n) at the DC limit of
a field step: the tangential-field interface pull, the per-step series and (2D) the half model on a symmetry plane.
Two touching iron blocks with an unmeshed thin_gap between them (magnet_thin_gap_force: every type that has the
feature; magnetoelastic_thin_gap_pull: the force density of the magneto-elastic coupling) feel the gap's own stress.
Specs built fresh; registered by definition_magnetostatics (BODY_FORCE_SELFTEST_CASES), definition_ac
(BODY_FORCE_AC_SELFTEST_CASES), definition3d (BODY_FORCE_3D_SELFTEST_CASES), definition_ac3d
(BODY_FORCE_AC3D_SELFTEST_CASES), definition_transient (BODY_FORCE_TRANSIENT_SELFTEST_CASES), definition_transient3d
(BODY_FORCE_TRANSIENT3D_SELFTEST_CASES), definition_h (BODY_FORCE_H_SELFTEST_CASES), definition_h3d
(BODY_FORCE_H3D_SELFTEST_CASES) and coupling/definitions_magnetoelastic (BODY_FORCE_COUPLING_SELFTEST_CASES)."""
import math

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, worst_result
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, RefinementSpec, SolverDefaultsSpec, StudySpec)
from .selftests import _MAGNETIC, _RUN, MAGNETOSTATICS_TYPE_NAME
from .selftests_3d import MAGNETOSTATICS_3D_TYPE_NAME, _box
from .selftests_ac import MAGNETIC_AC_TYPE_NAME
from .selftests_infinite import _ELEMENT as _OPEN_ELEMENT, _HALF, _RADIUS, _circle, _layer_feature, _ring

_H_TYPE_NAME = 'magnetic_fields_h_transient'         # = definition_h.MAGNETIC_H_TYPE_NAME (not imported)
_H3D_TYPE_NAME = 'magnetic_fields_h_transient_3d'    # = definition_h3d.MAGNETIC_H3D_TYPE_NAME (not imported)
_SUFFIXES_2D = ('force_x', 'force_y', 'torque_z')
_SUFFIXES_3D = ('force_x', 'force_y', 'force_z', 'torque_x', 'torque_y', 'torque_z')


def _force_values(feature, suffixes):
    """DerivedValueSpecs '<feature>_<suffix>' of the force_calculation scalars (operation 'expression')."""
    return [DerivedValueSpec(f'{feature}_{suffix}', f'{_MAGNETIC}_{feature}_{suffix}', [], 'expression')
            for suffix in suffixes]


def _derived(results_by_name, names):
    derived = results_by_name[_RUN].summary()['derived']
    return {name: float(derived[name]) for name in names}


# magnet_force_gap / magnet_ac_force_gap: iron plates (mu_dc _PERMEABILITY) spanning the window width W at the bottom
# (y 0..a) and top (y H - a..H), an air gap d between; external_field B_y = B holds A = -B x on the window edges, so
# B = B_y uniform everywhere (normal B continuous, H_x = 0): exact on P2 triangles. The top plate's stress: the gap
# elements beside its lower face (T_yy = B^2 / (2 mu0), S = -W) and its own on the window faces (y_hi: B^2 / (2 mu0
# mu_r), S = +W; the x faces cancel), so F_y = -(B^2 W / (2 mu0)) (1 - 1 / mu_r) per unit depth, F_x = 0, torque_z 0
# about (W / 2, 0). magnetic_fields_ac: no conductor (sigma 0), so the solve is the static one with B the peak
# phasor at phase 0; the time average 1/2 Re(H B*) is half the static pull at the peak field.
_WIDTH = 1e-3                      # m, W
_PLATE = 0.2e-3                    # m, a
_GAP = 0.6e-3                      # m, d
_ELEMENT = 1e-4                    # m, uniform triangle size (every edge on a mesh line)
_FIELD = 0.5                       # T, B (magnetic_fields_ac: the peak)
_PERMEABILITY = 1000.0             # mu_dc of the plates
_AC_FREQUENCY = 50.0               # Hz; no conductor, so it only names the phasor
_TOLERANCE = 1e-5                  # relative; float32 (complex64) field storage, host SuperLU
_FORCE = -_FIELD ** 2 * _WIDTH / (2.0 * MU0) * (1.0 - 1.0 / _PERMEABILITY)   # N/m along y (toward the bottom plate)


def _gap_geometry(width):
    """The bottom and top plates spanning a window of the given width (height 2 a + d)."""
    height = 2.0 * _PLATE + _GAP
    return [GeometrySpec('bottom', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': width, 'y1': _PLATE}),
            GeometrySpec('top', 'rectangle', {'x0': 0.0, 'y0': height - _PLATE, 'x1': width, 'y1': height})]


def _gap_spec(type_name=MAGNETOSTATICS_TYPE_NAME, settings=None):
    height = 2.0 * _PLATE + _GAP
    return ModelSpec(
        title=f'Self-test: magnetic pull across an air gap ({type_name}, triangles)',
        domain=DomainSpec(size_x=_WIDTH, size_y=height), geometry=_gap_geometry(_WIDTH),
        materials=[MaterialSpec('iron', properties={'mu_dc': _PERMEABILITY}, selection=['bottom', 'top'])],
        physics=[PhysicsSpec(_MAGNETIC, type_name, settings={'discretization': 'quadratic', **(settings or {})},
                             features=[FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _FIELD}),
                                       FeatureSpec('pull', 'force_calculation', ['top'],
                                                   {'reference_x': 0.5 * _WIDTH, 'reference_y': 0.0})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=_force_values('pull', _SUFFIXES_2D))


def _gap_result(results_by_name, expected):
    """force_y against expected, force_x and torque_z (about the plate centre line) against 0; error = the largest
    relative deviation."""
    values = _derived(results_by_name, [f'pull_{suffix}' for suffix in _SUFFIXES_2D])
    force_x, force_y, torque = values['pull_force_x'], values['pull_force_y'], values['pull_torque_z']
    errors = {'force_y': abs(force_y / expected - 1.0), 'force_x': abs(force_x / expected),
              'torque_z': abs(torque / (expected * _WIDTH))}
    return worst_result(errors, _TOLERANCE, force_x=force_x, force_y=force_y, torque_z=torque,
                        expected_force_y=expected)


def _check_gap(results_by_name):
    return _gap_result(results_by_name, _FORCE)


def _check_ac_gap(results_by_name):
    """The time average: half the static pull at the peak field."""
    return _gap_result(results_by_name, 0.5 * _FORCE)


# magnet3d_force_gap: Kuhn tetrahedra of _CELL_3D (the builtin mesher), window W x W in x, y; along z an ideal-iron
# pole (one cell, Omega = _POLE_POTENTIAL), an air gap d, the iron plate (mu_dc _PERMEABILITY, a thick, the body) and an
# ideal-iron pole at Omega = 0 (one cell) touching it; the side faces insulated (n . B = 0). B = B_z uniform:
# mu0 Omega_0 / (d + a / mu_r) (series reluctance), exact on P1 (phi_m linear in z per layer, every interface on a
# cell face). The plate's stress: the gap elements beside its lower face (T_zz = B^2 / (2 mu0), S = -W^2), the held
# pole above (B = H = 0 read there: the mu -> infinity limit of its stress, B H / 2 -> 0) and its own on the window
# side faces (T_xx = T_yy = -B^2 / (2 mu0 mu_r), opposite faces cancel), so F_z = -B^2 W^2 / (2 mu0): the ideal-iron
# pull F = B^2 A / (2 mu0); F_x = F_y = 0 and every torque component 0 about (W / 2, W / 2, 0) (uniform tractions:
# the face sums of the first moments are exact).
_CELL_3D = 1e-4                    # m, Kuhn cubes
_SIDE_CELLS = 3                    # W = 3 cells
_LAYER_CELLS = (1, 4, 2, 1)        # bottom pole, gap d, plate a, top pole (cells along z)
_POLE_POTENTIAL = 100.0            # A, Omega of the bottom pole


def _layers_3d():
    """z bounds [m] of the bottom pole, the gap, the plate, the top pole."""
    edges = [0.0]
    for count in _LAYER_CELLS:
        edges.append(edges[-1] + count * _CELL_3D)
    return list(zip(edges[:-1], edges[1:]))


def _gap_3d_expected():
    """F_z [N] of the plate: -B^2 W^2 / (2 mu0), B = mu0 Omega_0 / (d + a / mu_r)."""
    _, gap, plate, _ = _layers_3d()
    flux = MU0 * _POLE_POTENTIAL / ((gap[1] - gap[0]) + (plate[1] - plate[0]) / _PERMEABILITY)
    side = _SIDE_CELLS * _CELL_3D
    return -flux ** 2 * side ** 2 / (2.0 * MU0)


def _gap_3d_spec():
    side = _SIDE_CELLS * _CELL_3D
    bottom, _, plate, top = _layers_3d()
    return ModelSpec(
        title='Self-test: magnetic pull across an air gap between ideal-iron poles (magnetostatics_3d, tetrahedra)',
        domain=DomainSpec(size_x=side, size_y=side, size_z=top[1]),
        geometry=[_box('bottom_pole', (0.0, 0.0, bottom[0]), (side, side, bottom[1])),
                  _box('plate', (0.0, 0.0, plate[0]), (side, side, plate[1])),
                  _box('top_pole', (0.0, 0.0, top[0]), (side, side, top[1]))],
        materials=[MaterialSpec('iron', properties={'mu_dc': _PERMEABILITY}, selection=['plate'])],
        physics=[PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_3D_TYPE_NAME, settings={'discretization': 'linear'},
                             features=[FeatureSpec('drive', 'ideal_iron', ['bottom_pole'],
                                                   {'potential': _POLE_POTENTIAL}),
                                       FeatureSpec('ground', 'ideal_iron', ['top_pole'], {'potential': 0.0}),
                                       FeatureSpec('pull', 'force_calculation', ['plate'],
                                                   {'reference_x': 0.5 * side, 'reference_y': 0.5 * side,
                                                    'reference_z': 0.0})])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL_3D, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=_force_values('pull', _SUFFIXES_3D))


def _gap_3d_errors(values, expected, side):
    """{suffix: error} of the 3D column totals {pull_<suffix>: value}: force_z against expected, force_x / _y against
    0 (/ F_z), the torques against 0 (/ (F_z W))."""
    return {'force_z': abs(values['pull_force_z'] / expected - 1.0),
            **{suffix: abs(values[f'pull_{suffix}'] / expected) for suffix in ('force_x', 'force_y')},
            **{suffix: abs(values[f'pull_{suffix}'] / (expected * side))
               for suffix in ('torque_x', 'torque_y', 'torque_z')}}


def _check_gap_3d(results_by_name):
    """force_z against the closed form; force_x / _y against 0 (/ F_z), the torques against 0 (/ (F_z W))."""
    expected = _gap_3d_expected()
    values = _derived(results_by_name, [f'pull_{suffix}' for suffix in _SUFFIXES_3D])
    return worst_result(_gap_3d_errors(values, expected, _SIDE_CELLS * _CELL_3D), _TOLERANCE,
                        expected_force_z=expected, **values)


# magnet_torque_ellipse: an elliptic cylinder (semi-axes a > b, mu_r) with its long axis tilted _TILT counter-clockwise
# from a uniform field B0 along +x, in the infinite-element window of selftests_infinite (half-width 2.4 a, cylindrical
# layer 1.6 a .. 2.2 a, 0.1 a elements). Open space: the inside field is uniform, H_i = H0_i / (1 + chi N_i) along the
# principal axes with the 2D demagnetisation factors N_a = b / (a + b), N_b = a / (a + b) (chi = mu_r - 1), so the
# torque per unit length T_z = mu0 (m x H0)_z, m = chi H_i pi a b, is
#   T_z = (pi a b B0^2 / mu0) sin(theta) cos(theta) chi^2 (N_b - N_a) / ((1 + chi N_a) (1 + chi N_b)),
# theta = -_TILT the field's angle from the long axis (= dW'/dphi of the co-energy at fixed H0, phi the body's turn:
# negative, turning the long axis toward the field). The body selected is an air circle 'shell' (radius 1.3 a)
# holding the ellipse: the force on body + air is the ellipse's, and its stress is read on a smooth outline of low
# curvature. Error budget: the stress is read at the element means beside the outline, ~h / 3 outside it (a scale
# error ~h / (3 R) ~ 1 % at the 0.04 a shell elements), the infinite-element field ~1 % (the cylinder case's probe
# tolerance, ~2 % on a quadratic quantity), the faceted ellipse (~0.1 % of its area): tolerance 5 %. The torque read
# on the ellipse's own outline (first order in h times its tip curvature a / b^2) is recorded, not checked.
_ELLIPSE = (_RADIUS, 0.5 * _RADIUS)        # m, semi-axes a (long) and b
_TILT = 30.0                               # deg, long axis counter-clockwise from +x (the field)
_TORQUE_PERMEABILITY = 10.0                # mu_dc of the ellipse
_TORQUE_FIELD = 1e-3                       # T, B0 along +x
_SHELL_RADIUS = 1.3 * _RADIUS              # m, the selected air circle around the ellipse
_SHELL_ELEMENT = 0.04 * _RADIUS            # m, triangles inside the shell (0.1 a elsewhere, growth 1.3)
_TORQUE_TOLERANCE = 5e-2                   # relative torque_z


def _ellipse_torque():
    """T_z [N] per unit length of the tilted elliptic cylinder in open space (the closed form above)."""
    a, b = _ELLIPSE
    chi = _TORQUE_PERMEABILITY - 1.0
    n_a, n_b = b / (a + b), a / (a + b)
    theta = math.radians(-_TILT)
    return (math.pi * a * b * _TORQUE_FIELD ** 2 / MU0 * math.sin(theta) * math.cos(theta)
            * chi ** 2 * (n_b - n_a) / ((1.0 + chi * n_a) * (1.0 + chi * n_b)))


def _torque_spec():
    size = 2.0 * _HALF
    centre = (_HALF, _HALF)
    reference = {'reference_x': _HALF, 'reference_y': _HALF}
    return ModelSpec(
        title='Self-test: torque on a tilted permeable elliptic cylinder in a uniform field (magnetostatics)',
        domain=DomainSpec(size_x=size, size_y=size),
        geometry=[GeometrySpec('core', 'ellipse', {'cx': _HALF, 'cy': _HALF, 'a': _ELLIPSE[0], 'b': _ELLIPSE[1],
                                                   'angle': _TILT}),
                  _circle('shell', centre, _SHELL_RADIUS), *_ring(centre)],
        materials=[MaterialSpec('core', properties={'mu_dc': _TORQUE_PERMEABILITY}, selection=['core'])],
        physics=[PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_TYPE_NAME, settings={'discretization': 'quadratic'},
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   {'B_x': _TORQUE_FIELD, 'B_y': 0.0}),
                                       _layer_feature('cylindrical', centre),
                                       FeatureSpec('enclosed', 'force_calculation', ['shell'], reference),
                                       FeatureSpec('direct', 'force_calculation', ['core'], reference)])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_OPEN_ELEMENT,
                         refinements=[RefinementSpec('shell', _SHELL_ELEMENT)])],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=_force_values('enclosed', _SUFFIXES_2D) + _force_values('direct', _SUFFIXES_2D))


def _check_torque(results_by_name):
    """torque_z of 'enclosed' (the shell) against the closed form (relative); its forces (~0) and the totals of
    'direct' (the ellipse's own outline) recorded."""
    expected = _ellipse_torque()
    values = _derived(results_by_name,
                      [f'{body}_{suffix}' for body in ('enclosed', 'direct') for suffix in _SUFFIXES_2D])
    errors = {'torque_z': abs(values['enclosed_torque_z'] / expected - 1.0)}
    return worst_result(errors, _TORQUE_TOLERANCE, expected_torque_z=expected,
                        direct_torque_error=values['direct_torque_z'] / expected - 1.0, **values)


BODY_FORCE_SELFTEST_CASES = (
    SelfTestCase(
        name='magnet_force_gap', label='Magnetostatics: pull of an iron plate across an air gap',
        description=('force_calculation on the top of two iron plates (mu_dc '
                     f'{_PERMEABILITY:g}, {_PLATE * 1e3:g} mm thick) spanning the {_WIDTH * 1e3:g} mm window width '
                     f'across a {_GAP * 1e3:g} mm air gap, external_field B_y = {_FIELD:g} T (A held on the window '
                     f'edges: B uniform everywhere, exact on P2), {_ELEMENT * 1e3:g} mm triangles, host SuperLU. '
                     'Reference F_y = -(B^2 W / (2 mu0)) (1 - 1 / mu_r) per unit depth: the gap stress B^2 / (2 '
                     "mu0) on the plate's lower face less its own stress on the window face y_hi (a face on the "
                     "window edge takes the body's stress), force_x 0, torque_z 0 about the plate centre line. "
                     'magnetic_fields_transient (2D / 3D) report per step through the same reader (their series: '
                     'magnetic_transient_force_series, magnetic_transient_3d_force_series). '
                     f'error = the largest relative deviation (force_x / F_y, torque_z / (F_y W)), tolerance '
                     f'{_TOLERANCE:g}.'),
        specs=lambda: {_RUN: _gap_spec()},
        check=_check_gap),
    SelfTestCase(
        name='magnet_torque_ellipse', label='Magnetostatics: torque on a tilted permeable elliptic cylinder',
        description=(f'force_calculation torque_z on an elliptic cylinder (semi-axes {_ELLIPSE[0] * 1e3:g} / '
                     f'{_ELLIPSE[1] * 1e3:g} mm, mu_dc {_TORQUE_PERMEABILITY:g}) tilted {_TILT:g} deg from a uniform '
                     f'external_field B_x = {_TORQUE_FIELD:g} T, cylindrical infinite-element layer (window half-width '
                     f'{_HALF * 1e3:g} mm), P2 triangles of {_OPEN_ELEMENT * 1e3:g} mm, {_SHELL_ELEMENT * 1e3:g} mm '
                     f'inside the selected air circle of radius {_SHELL_RADIUS * 1e3:g} mm holding the ellipse, host '
                     'SuperLU. Reference: the open-space torque per unit length from the 2D demagnetisation factors '
                     'N_a = b / (a + b), N_b = a / (a + b): T_z = (pi a b B0^2 / mu0) sin(theta) cos(theta) chi^2 '
                     '(N_b - N_a) / ((1 + chi N_a) (1 + chi N_b)), theta the field angle from the long axis (negative '
                     'here: the long axis turns toward the field). Error budget: the stress read ~h / 3 outside the '
                     'circle (~1 %), the infinite-element field (~2 % on the quadratic torque), the faceted ellipse. '
                     'The forces and the torque read on the ellipse outline itself are recorded, not checked. error = '
                     f'|T_z / T_ref - 1|, tolerance {_TORQUE_TOLERANCE:g}.'),
        specs=lambda: {_RUN: _torque_spec()},
        check=_check_torque),
)

BODY_FORCE_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='magnet_ac_force_gap', label='Magnetic AC: time-averaged pull of an iron plate across an air gap',
        description=('magnetic_fields_ac force_calculation on the magnet_force_gap layout (iron plates mu_dc '
                     f'{_PERMEABILITY:g}, no conductor) at {_AC_FREQUENCY:g} Hz, external_field peak B_y = '
                     f'{_FIELD:g} T (phase 0; A held on the window edges, B uniform, exact on P2), {_ELEMENT * 1e3:g} '
                     'mm triangles, host SuperLU. The phasor solve is the static one, so the time average 1/2 Re(H '
                     'B*) of the stress is half the static pull at the peak field: reference F_y = -(B^2 W / (4 mu0)) '
                     '(1 - 1 / mu_r) per unit depth, force_x 0, torque_z 0 about the plate centre line. error = the '
                     'largest relative deviation (force_x / F_y, torque_z / (F_y W)), tolerance '
                     f'{_TOLERANCE:g}.'),
        specs=lambda: {_RUN: _gap_spec(MAGNETIC_AC_TYPE_NAME, {'frequency': _AC_FREQUENCY})},
        check=_check_ac_gap),
)

BODY_FORCE_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnet3d_force_gap', label='Magnetostatics 3D: pull of an iron plate across a gap on tetrahedra',
        description=('magnetostatics_3d force_calculation on Kuhn tetrahedra (builtin mesher, '
                     f'{_CELL_3D * 1e3:g} mm cubes, P1, host SuperLU): a {_SIDE_CELLS * _CELL_3D * 1e3:g} mm square '
                     f'column along z of an ideal-iron pole at Omega = {_POLE_POTENTIAL:g} A, a '
                     f'{_LAYER_CELLS[1] * _CELL_3D * 1e3:g} mm air gap, the iron plate (mu_dc {_PERMEABILITY:g}, '
                     f'{_LAYER_CELLS[2] * _CELL_3D * 1e3:g} mm, the body) and an ideal-iron pole at Omega = 0 touching '
                     'it, side faces insulated: B = mu0 Omega_0 / (d + a / mu_r) uniform along z, exact on P1. '
                     'Reference F_z = -B^2 A / (2 mu0) (the gap stress on the lower face; the held pole above reads '
                     "B = H = 0, the mu -> infinity limit of its stress; the plate's own stress on the side window "
                     'faces cancels), force_x / _y 0, every torque 0 about the column axis. error = the largest '
                     f'relative deviation (forces / F_z, torques / (F_z W)), tolerance {_TOLERANCE:g}.'),
        specs=lambda: {_RUN: _gap_3d_spec()},
        check=_check_gap_3d),
)


# magnetic_h_force_gap / magnetic_h3d_force_gap: the magnet_force_gap stack (plates a = _PLATE spanning the window, the
# gap d between) in the H formulation with the field ALONG the plates. The H types hold the tangential H on the window
# faces (the A types the normal B, so the normal-field layout fringes here), and an applied B_x = mu0 H0 makes H = H0 x
# uniform everywhere exact: Whitney edges hold a constant field, the held circulations are its own, every interface
# has n . B = 0 (the discrete div(mu H) the steps conserve stays 0 from rest), so the DC limit is that field with B =
# mu H0 per layer, the magnetostatic field of permeable plates. The plates conduct (_H_SIGMA): the field step from rest
# drives eddy currents whose slowest mode (each plate's thickness with the far face held, the gap a near-instant link:
# tau = 4 mu sigma a^2 / pi^2 ~ 2 us) shrinks by (1 + dt / tau) ~ 50 per backward-Euler step, ~1e-13 after
# _H_STEPS. air_resistivity _H_AIR_RESISTIVITY keeps rho_air dt / (mu0 h^2) ~ 1e6 (the factor's round-off in the
# curl-free directions; the gap's eddy time mu0 d^2 / rho_air ~ 5 ns stays far below dt). Stress of the top plate: the
# gap elements beside its lower face (T_yy = -mu0 H0^2 / 2, S = -W) and its own on the window face y_hi (T_yy = -mu0
# mu_r H0^2 / 2, S = +W; its x faces cancel), so F_y = -(mu0 H0^2 W / 2) (mu_r - 1) per unit depth: the tangential-field
# interface force (mu_iron - mu_air) H_t^2 / 2 pushing the iron face into the gap (the twin of the normal-field pull
# B^2 / (2 mu0) (1 - 1 / mu_r) of magnet_force_gap), F_x = 0, torque_z 0 about (W / 2, 0). 'half': x in [0, W / 2]
# with a symmetry plane on x_lo (B_x crosses it at right angles: H_t = H_y = 0 held there, as everywhere on the x
# faces), the plate joined with its image: the same totals about (0, 0). Every accepted step records one series row,
# its last the scalar. 3D: the stack along z on Kuhn tetrahedra (_CELL_3D cubes, W = _SIDE_CELLS cells square), the
# field B_x held on every face (n x H0: 0 on the x faces), F_z = -(mu0 H0^2 W^2 / 2) (mu_r - 1), F_x = F_y = 0 and
# every torque 0 about (W / 2, W / 2, 0).
_H_FIELD = 1e-3                    # T, B0 = mu0 H0 along x (the plates carry mu_r B0 = 1 T)
_H_SIGMA = 1e5                     # S/m of the plates
_H_AIR_RESISTIVITY = 1e-4          # Ohm m
_H_STEP, _H_STEPS = 1e-4, 8        # s, backward-Euler steps (the eddy transient dies by ~1e-13)
_H_LAYER_CELLS = (2, 4, 2)         # 3D: bottom plate, gap, top plate (cells along z)
_H_TOLERANCE = 1e-6                # relative: the transient left (~1e-13) and the factor's round-off


def _h_force(area) -> float:
    """F [N] (2D: per unit depth, area = W) toward the gap: -(B0^2 area / (2 mu0)) (mu_r - 1)."""
    return -_H_FIELD ** 2 * area / (2.0 * MU0) * (_PERMEABILITY - 1.0)


def _h_material():
    return MaterialSpec('conducting_iron', properties={'mu_dc': _PERMEABILITY, 'sigma_dc': _H_SIGMA},
                        selection=['bottom', 'top'])


def _h_settings():
    return {'time_step': _H_STEP, 'time_scheme': 'backward_euler', 'air_resistivity': _H_AIR_RESISTIVITY}


def _h_gap_spec(half):
    """The 2D stack in the H formulation, B_x applied ('constant' from t = 0+); half: x in [0, W / 2] with a symmetry
    plane on x_lo (reference point on it)."""
    width = 0.5 * _WIDTH if half else _WIDTH
    height = 2.0 * _PLATE + _GAP
    features = [FeatureSpec('applied', 'external_field', ['all'], {'B_x': _H_FIELD, 'B_y': 0.0,
                                                                   'waveform': 'constant'}),
                FeatureSpec('pull', 'force_calculation', ['top'],
                            {'reference_x': 0.0 if half else 0.5 * _WIDTH, 'reference_y': 0.0, 'every_n_steps': 1})]
    if half:
        features.append(FeatureSpec('mirror', 'symmetry', ['x_lo']))
    return ModelSpec(
        title=f"Self-test: tangential-field pull on a conducting iron plate (H formulation, {'half' if half else 'full'} "
              'model)',
        domain=DomainSpec(size_x=width, size_y=height), geometry=_gap_geometry(width),
        materials=[_h_material()],
        physics=[PhysicsSpec(_MAGNETIC, _H_TYPE_NAME, settings={**_h_settings(), 'thickness': 1.0},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _H_STEP * _H_STEPS}),
        derived_values=_force_values('pull', _SUFFIXES_2D))


def _check_h_gap(results_by_name):
    """Per run ('full', 'half'): force_y against _h_force(W), force_x / F and torque_z / (F W) against 0, the force
    series one row per step with its last force_y the scalar."""
    expected = _h_force(_WIDTH)
    checks = SubChecks()
    for run, results in results_by_name.items():
        derived = results.summary()['derived']
        values = {suffix: float(derived[f'pull_{suffix}']) for suffix in _SUFFIXES_2D}
        checks.add_relative(f'{run}_force_y', values['force_y'], expected, _H_TOLERANCE)
        checks.add_error(f'{run}_force_x', abs(values['force_x'] / expected), _H_TOLERANCE, value=values['force_x'])
        checks.add_error(f'{run}_torque_z', abs(values['torque_z'] / (expected * _WIDTH)), _H_TOLERANCE,
                         value=values['torque_z'])
        series = results.result(_MAGNETIC, 'pull')
        rows = len(series['x'])
        checks.add(f'{run}_series_rows', rows == _H_STEPS, rows, expected=_H_STEPS)
        last = series['series']['force_y'][-1] if rows else float('nan')
        checks.add_error(f'{run}_series_last', abs(last / values['force_y'] - 1.0), 1e-12, value=last)
    return checks.result(expected_force_y=expected)


def _stack_edges(counts):
    """z edges [m] of a column of layers counts[i] cells thick (_CELL_3D cubes), from z = 0."""
    edges = [0.0]
    for count in counts:
        edges.append(edges[-1] + count * _CELL_3D)
    return edges


def _h3d_gap_spec():
    side = _SIDE_CELLS * _CELL_3D
    edges = _stack_edges(_H_LAYER_CELLS)
    return ModelSpec(
        title='Self-test: tangential-field pull on a conducting iron plate (3D H formulation, tetrahedra)',
        domain=DomainSpec(size_x=side, size_y=side, size_z=edges[-1]),
        geometry=[_box('bottom', (0.0, 0.0, edges[0]), (side, side, edges[1])),
                  _box('top', (0.0, 0.0, edges[2]), (side, side, edges[3]))],
        materials=[_h_material()],
        physics=[PhysicsSpec(_MAGNETIC, _H3D_TYPE_NAME, settings=_h_settings(),
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   {'B_x': _H_FIELD, 'B_y': 0.0, 'B_z': 0.0, 'waveform': 'constant'}),
                                       FeatureSpec('pull', 'force_calculation', ['top'],
                                                   {'reference_x': 0.5 * side, 'reference_y': 0.5 * side,
                                                    'reference_z': 0.0, 'every_n_steps': 1})])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL_3D, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _H_STEP * _H_STEPS}),
        derived_values=_force_values('pull', _SUFFIXES_3D))


def _check_h3d_gap(results_by_name):
    """force_z against _h_force(W^2); force_x / _y against 0 (/ F_z), the torques against 0 (/ (F_z W)); the series
    one row per step."""
    side = _SIDE_CELLS * _CELL_3D
    expected = _h_force(side ** 2)
    values = _derived(results_by_name, [f'pull_{suffix}' for suffix in _SUFFIXES_3D])
    errors = _gap_3d_errors(values, expected, side)
    rows = len(results_by_name[_RUN].result(_MAGNETIC, 'pull')['x'])
    errors['series_rows'] = 0.0 if rows == _H_STEPS else float('inf')
    return worst_result(errors, _H_TOLERANCE, expected_force_z=expected, series_rows=rows, **values)


_H_GAP_TEXT = (f'iron plates (mu_dc {_PERMEABILITY:g}, sigma_dc {_H_SIGMA:g} S/m) spanning the window across an air '
               f'gap, an external_field B_x = {_H_FIELD:g} T along them switched on at t = 0+ (constant waveform), '
               f'air_resistivity {_H_AIR_RESISTIVITY:g} Ohm m, {_H_STEPS} backward-Euler steps of {_H_STEP:g} s (the '
               "plates' eddy transient, tau ~ 2 us, dies by ~1e-13): the DC limit is the exact uniform H = H0 x (held "
               'tangential H, n . B = 0 on every interface), B = mu H0 per layer. ')

BODY_FORCE_H_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_h_force_gap',
        label='Magnetic fields, H formulation: tangential-field pull on a conducting iron plate (force_calculation)',
        description=('magnetic_fields_h_transient force_calculation on the top plate of the magnet_force_gap stack '
                     f'({_PLATE * 1e3:g} mm plates, {_GAP * 1e3:g} mm gap, {_WIDTH * 1e3:g} mm wide, '
                     f'{_ELEMENT * 1e3:g} mm triangles, host SuperLU): ' + _H_GAP_TEXT
                     + "Runs 'full' and 'half' (x in [0, W / 2], a symmetry plane on x_lo: the plate joined with its "
                       'image). Reference F_y = -(B0^2 W / (2 mu0)) (mu_r - 1) per unit depth (the gap stress on the '
                       "lower face less the plate's own on the window face y_hi: the tangential-field interface force "
                       '(mu_iron - mu_air) H_t^2 / 2 toward the gap), force_x 0, torque_z 0 about the plate centre '
                       f'line; relative {_H_TOLERANCE:g}. The force series: one row per accepted step, its last '
                       'force_y the scalar (1e-12).'),
        specs=lambda: {'full': _h_gap_spec(False), 'half': _h_gap_spec(True)},
        check=_check_h_gap),
)

BODY_FORCE_H3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_h3d_force_gap',
        label='Magnetic fields, H formulation 3D: tangential-field pull on a conducting iron plate on tetrahedra',
        description=('magnetic_fields_h_transient_3d force_calculation on Kuhn tetrahedra (builtin mesher, '
                     f'{_CELL_3D * 1e3:g} mm cubes, host SuperLU): a {_SIDE_CELLS * _CELL_3D * 1e3:g} mm square '
                     f'column along z of a {_H_LAYER_CELLS[0] * _CELL_3D * 1e3:g} mm plate, a '
                     f'{_H_LAYER_CELLS[1] * _CELL_3D * 1e3:g} mm gap and the top plate (the body), '
                     + _H_GAP_TEXT + 'The field held on every face (n x H0). Reference F_z = -(B0^2 W^2 / (2 mu0)) '
                     '(mu_r - 1), force_x / _y 0, every torque 0 about the column axis; one series row per step. '
                     f'error = the largest relative deviation (forces / F_z, torques / (F_z W)), tolerance '
                     f'{_H_TOLERANCE:g}.'),
        specs=lambda: {_RUN: _h3d_gap_spec()},
        check=_check_h3d_gap),
)


# ---- the A vector-potential types: the 3D AC pull and the per-step series of both transient types ----
# magnetic_ac_3d_force_gap / magnetic_transient_force_series / magnetic_transient_3d_force_series: the normal-field
# stack of magnet_force_gap. 2D: that layout (P1 in the transient type: A = -B x is linear). 3D: a column of _CELL_3D
# Kuhn cubes (W = _SIDE_CELLS cells square) holding the bottom plate, the gap and the top plate (the body) along z, the
# external_field B_z held on every face as n x A0 (A0 = B x (r - c) / 2 lies in Nedelec degree 1): B = B_z uniform
# everywhere exactly (normal B continuous, tangential H 0), F_z = -(B^2 W^2 / (2 mu0)) (1 - 1 / mu_r) (the gap below
# the plate less its own stress on z_hi), every other total 0 about (W / 2, W / 2, 0); AC: the time average, half of it
# at the peak phasor. Gauge: AC 3D adds alpha = gauge nu0 / L^2 on every element, ~gauge x mu_r of the iron's curl term;
# transient 3D scales it by 1 / mu_r per element. Series: no conductor, so every step is the static field of B(t_k) = B0
# sin(2 pi f t_k) at the step end, F(t_k) the pull at B(t_k); each row against it (t_k the row's own time), the other
# totals against 0, all relative to the peak pull; six steps of T / 8 pass the peak, the zero at T / 2 and a negative
# field (the pull is quadratic in B: still toward the gap).
_AC_3D_TYPE_NAME = 'magnetic_fields_ac_3d'                   # = definition_ac3d.MAGNETIC_AC_3D_TYPE_NAME (not imported)
_TRANSIENT_TYPE_NAME = 'magnetic_fields_transient'           # = definition_transient.MAGNETIC_TRANSIENT_TYPE_NAME
_TRANSIENT_3D_TYPE_NAME = 'magnetic_fields_transient_3d'     # = definition_transient3d.MAGNETIC_TRANSIENT_3D_TYPE_NAME
_STACK_CELLS_3D = (2, 4, 2)        # bottom plate, gap, top plate (cells along z)
# gauge_regularization of both 3D types: AC 3D ~1e-6 of the mu 1000 iron's curl term (the held rim keeps the flux
# through every cross-section exact, so the pull moves less), transient 3D (alpha / mu_r per element) ~1e-9 of each
_A3D_GAUGE = 1e-9
_SERIES_FREQUENCY = 50.0           # Hz, sine waveform of the held field (phase 0)
_SERIES_STEP, _SERIES_STEPS = 2.5e-3, 6   # s (T / 8), backward-Euler steps
_SERIES_TIME_TOLERANCE = 1e-9      # row times against k dt, relative to dt


def _normal_pull(field, area) -> float:
    """F [N] (2D: per unit depth, area = W) of the top plate in a uniform normal field B: -(B^2 area / (2 mu0)) (1 - 1 /
    mu_r)."""
    return -field ** 2 * area / (2.0 * MU0) * (1.0 - 1.0 / _PERMEABILITY)


def _series_waveform():
    return {'waveform': 'sine', 'frequency': _SERIES_FREQUENCY, 'phase': 0.0}


def _series_study():
    return StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _SERIES_STEP * _SERIES_STEPS})


def _gap_series_spec():
    """The magnet_force_gap stack in magnetic_fields_transient, the held B_y a sine, the pull recorded every step."""
    height = 2.0 * _PLATE + _GAP
    return ModelSpec(
        title='Self-test: per-step pull across an air gap in a sine field (magnetic_fields_transient, triangles)',
        domain=DomainSpec(size_x=_WIDTH, size_y=height), geometry=_gap_geometry(_WIDTH),
        materials=[MaterialSpec('iron', properties={'mu_dc': _PERMEABILITY}, selection=['bottom', 'top'])],
        physics=[PhysicsSpec(_MAGNETIC, _TRANSIENT_TYPE_NAME,
                             settings={'time_step': _SERIES_STEP, 'time_scheme': 'backward_euler'},
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   {'B_x': 0.0, 'B_y': _FIELD, **_series_waveform()}),
                                       FeatureSpec('pull', 'force_calculation', ['top'],
                                                   {'reference_x': 0.5 * _WIDTH, 'reference_y': 0.0,
                                                    'every_n_steps': 1})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=_series_study(),
        derived_values=_force_values('pull', _SUFFIXES_2D))


def _a3d_gap_spec(transient):
    """The 3D column (bottom plate, gap, top plate) in an external B_z: magnetic_fields_ac_3d (stationary, peak phasor)
    or magnetic_fields_transient_3d (the sine, the pull recorded every step); degree 1."""
    side = _SIDE_CELLS * _CELL_3D
    edges = _stack_edges(_STACK_CELLS_3D)
    field = {'B_x': 0.0, 'B_y': 0.0, 'B_z': _FIELD}
    pull = {'reference_x': 0.5 * side, 'reference_y': 0.5 * side, 'reference_z': 0.0}
    if transient:
        type_name, study = _TRANSIENT_3D_TYPE_NAME, _series_study()
        settings = {'time_step': _SERIES_STEP, 'time_scheme': 'backward_euler', 'discretization': 'linear',
                    'gauge_regularization': _A3D_GAUGE}
        field.update(_series_waveform())
        pull['every_n_steps'] = 1
    else:
        type_name, study = _AC_3D_TYPE_NAME, StudySpec(type=STATIONARY_STUDY)
        settings = {'frequency': _AC_FREQUENCY, 'discretization': 'linear', 'gauge_regularization': _A3D_GAUGE}
    return ModelSpec(
        title=f'Self-test: magnetic pull across an air gap in a held normal field ({type_name}, tetrahedra)',
        domain=DomainSpec(size_x=side, size_y=side, size_z=edges[-1]),
        geometry=[_box('bottom', (0.0, 0.0, edges[0]), (side, side, edges[1])),
                  _box('top', (0.0, 0.0, edges[2]), (side, side, edges[3]))],
        materials=[MaterialSpec('iron', properties={'mu_dc': _PERMEABILITY}, selection=['bottom', 'top'])],
        physics=[PhysicsSpec(_MAGNETIC, type_name, settings=settings,
                             features=[FeatureSpec('applied', 'external_field', ['all'], field),
                                       FeatureSpec('pull', 'force_calculation', ['top'], pull)])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL_3D, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study,
        derived_values=_force_values('pull', _SUFFIXES_3D))


def _check_ac_gap_3d(results_by_name):
    """The time average: force_z against half the static pull at the peak field; force_x / _y against 0 (/ F_z), the
    torques against 0 (/ (F_z W))."""
    side = _SIDE_CELLS * _CELL_3D
    expected = 0.5 * _normal_pull(_FIELD, side ** 2)
    values = _derived(results_by_name, [f'pull_{suffix}' for suffix in _SUFFIXES_3D])
    return worst_result(_gap_3d_errors(values, expected, side), _TOLERANCE, expected_force_z=expected, **values)


def _series_result(results, normal, area, lever, suffixes):
    """Case record of a force series: one row per step at t_k = k dt; per row the `normal` component against
    _normal_pull(B0 sin(2 pi f t_k), area) (t_k the row's time), the other forces against 0 and the torques against 0
    (/ lever), each as the largest deviation over the rows relative to the peak pull |_normal_pull(B0, area)|; the last
    row's `normal` equals the scalar."""
    checks = SubChecks()
    peak = abs(_normal_pull(_FIELD, area))
    series = results.result(_MAGNETIC, 'pull')
    times = [float(time) for time in series['x']]
    checks.add('series_rows', len(times) == _SERIES_STEPS, len(times), expected=_SERIES_STEPS)
    drift = max((abs(time - (index + 1) * _SERIES_STEP) for index, time in enumerate(times)), default=math.inf)
    checks.add_error('series_times', drift / _SERIES_STEP, _SERIES_TIME_TOLERANCE, value=times)
    pulls = [_normal_pull(_FIELD * math.sin(2.0 * math.pi * _SERIES_FREQUENCY * time), area) for time in times]
    for suffix in suffixes:
        values = [float(value) for value in series['series'][suffix]]
        expected = pulls if suffix == normal else [0.0] * len(times)
        scale = peak * (lever if suffix.startswith('torque') else 1.0)
        deviation = (max((abs(value - target) for value, target in zip(values, expected)), default=math.inf)
                     if len(values) == len(expected) else math.inf)
        checks.add_error(f'series_{suffix}', deviation / scale, _TOLERANCE, value=values, expected=expected)
    scalar = float(results.summary()['derived'][f'pull_{normal}'])
    last = float(series['series'][normal][-1]) if times else math.nan
    checks.add_error('series_last_is_scalar', abs(last - scalar) / peak, 1e-12, value=last, scalar=scalar)
    return checks.result(peak_pull=-peak)


def _check_series_2d(results_by_name):
    return _series_result(results_by_name[_RUN], 'force_y', _WIDTH, _WIDTH, _SUFFIXES_2D)


def _check_series_3d(results_by_name):
    side = _SIDE_CELLS * _CELL_3D
    return _series_result(results_by_name[_RUN], 'force_z', side ** 2, side, _SUFFIXES_3D)


# magnetic_transient_virtual_work: virtual work at constant current against the Maxwell stress. A flux-tight 1D slot
# (A = 0 on both x faces) between perfect_magnetic_conductor y faces; magnetostatics cannot host it (its only natural
# face is the symmetry plane, and force_calculation refuses a body reaching both y mirror planes), so
# magnetic_fields_transient carries it (no conductor: its one step is the static field). A coil side (N turns, I, x in
# [c0, c1], air from x_lo) and an iron plate (mu_r) from its face x = b to x_hi: the body (its window faces take its own
# stress). With the permeance coordinate R(x) = int_0^x mu dx, Rt = R(X) = mu0 b + mu (X - b), Ampere and the zero net
# flux between the held faces give H = (N I / W) R(c) / Rt right of the coil (c its centre), so per unit depth the
# co-energy is W'(b) = L(b) I^2 / 2 = const - S / Rt(b), S = (N^2 I^2 / (2 W)) R(c)^2, and F_x = dW'/db (a displacement
# +x moves the face to b + h) = S (mu0 - mu) / Rt^2 = -(mu - mu0) H^2 W / 2: the tangential-field force pulling the
# plate toward the coil. Three runs with the face at b - h, b, b + h on ONE mesh (the three face positions are geometry
# lines in every run, the plate moved by its material and body selection): the central difference of magnetic_energy
# times the secant factor Rt(b - h) Rt(b + h) / Rt(b)^2 is dW'/db exactly (W' affine in 1 / Rt, Rt linear in b),
# compared with force_x of the centre run. P1: A is linear outside the coil, and its line integrals along every
# geometry line are exact (the x-only hats of those lines are test functions), so the coil's P1 error (A quadratic in
# it) reaches the plate only as zero-mean y modes decaying ~exp(-pi D / W) (D = 4 W: ~3e-6 of itself) and, the same
# function in the three runs, cancels in the energy difference.
_VW_LENGTH, _VW_HEIGHT = 1e-3, 1e-4      # m: slot X along x, window height W (two element rows)
_VW_ELEMENT = 5e-5                       # m, uniform triangles
_VW_COIL = (0.05e-3, 0.15e-3)            # m, coil side x range
_VW_TURNS, _VW_CURRENT = 10, 1.0         # -, A (constant from t = 0+)
_VW_FACE, _VW_SHIFT = 0.6e-3, 5e-5       # m: the plate face b of the centre run, the displacement h (one element)
_VW_PERMEABILITY = 4.0                   # mu_dc of the plate: (mu - mu0) h / Rt ~ 0.07, the secant factor ~1.005
_VW_STEP = 1e-3                          # s, the one backward-Euler step
_VW_RUNS = {'minus': -1, 'centre': 0, 'plus': 1}            # face at b + k h
_VW_PIECES = (('step_lo', -1, 0), ('step_hi', 0, 1))        # plate pieces x in [b + lo h, b + hi h]; 'rest' b + h .. X


def _vw_permeance(face) -> float:
    """Rt [H] of the slot with the plate face at `face`: mu0 face + mu0 mu_r (X - face)."""
    return MU0 * (face + _VW_PERMEABILITY * (_VW_LENGTH - face))


def _vw_scale() -> float:
    """S = (N^2 I^2 / (2 W)) R(c)^2, R(c) = mu0 c: the co-energy per unit depth is const - S / Rt."""
    return (_VW_TURNS * _VW_CURRENT) ** 2 / (2.0 * _VW_HEIGHT) * (MU0 * 0.5 * (_VW_COIL[0] + _VW_COIL[1])) ** 2


def _vw_force(face) -> float:
    """F_x [N/m] on the plate with its face at `face`: S (mu0 - mu) / Rt^2."""
    return _vw_scale() * MU0 * (1.0 - _VW_PERMEABILITY) / _vw_permeance(face) ** 2


def _vw_rectangle(name, x0, x1):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x1, 'y1': _VW_HEIGHT})


def _vw_spec(shift):
    """The slot with the plate face at b + shift h: every piece drawn, the plate (material and body) the pieces from
    the face to x_hi."""
    face = _VW_FACE + shift * _VW_SHIFT
    pieces = [(name, _VW_FACE + lo * _VW_SHIFT, _VW_FACE + hi * _VW_SHIFT) for name, lo, hi in _VW_PIECES]
    pieces.append(('rest', _VW_FACE + _VW_SHIFT, _VW_LENGTH))
    plate = [name for name, x0, _ in pieces if x0 >= face - 0.5 * _VW_SHIFT]
    return ModelSpec(
        title=f'Self-test: virtual work on an iron plate in a flux-tight slot (magnetic_fields_transient, face at '
              f'{face * 1e3:g} mm)',
        domain=DomainSpec(size_x=_VW_LENGTH, size_y=_VW_HEIGHT),
        geometry=[_vw_rectangle('coil', *_VW_COIL), *(_vw_rectangle(name, x0, x1) for name, x0, x1 in pieces)],
        materials=[MaterialSpec('iron', properties={'mu_dc': _VW_PERMEABILITY}, selection=plate)],
        physics=[PhysicsSpec(_MAGNETIC, _TRANSIENT_TYPE_NAME,
                             settings={'time_step': _VW_STEP, 'time_scheme': 'backward_euler', 'thickness': 1.0},
                             features=[FeatureSpec('sides', 'perfect_magnetic_conductor', ['y_lo', 'y_hi']),
                                       FeatureSpec('winding', 'coil', ['coil'],
                                                   {'current': _VW_CURRENT, 'turns': _VW_TURNS,
                                                    'waveform': 'constant'}),
                                       FeatureSpec('pull', 'force_calculation', plate,
                                                   {'reference_x': 0.0, 'reference_y': 0.5 * _VW_HEIGHT,
                                                    'every_n_steps': 1})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_VW_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _VW_STEP}),
        derived_values=[*_force_values('pull', _SUFFIXES_2D),
                        DerivedValueSpec('W', f'{_MAGNETIC}_magnetic_energy', [], 'expression')])


def _check_virtual_work(results_by_name):
    """Per run force_x against S (mu0 - mu) / Rt^2, force_y against 0 (/ F) and torque_z about (0, W / 2) against 0
    (/ (F X)); the energy difference W(b + h) - W(b - h) against S (1 / Rt(b - h) - 1 / Rt(b + h)); the virtual work
    (the central difference x the secant factor) against force_x of the centre run (no closed form in it but Rt)."""
    checks = SubChecks()
    totals = {}
    for run, shift in _VW_RUNS.items():
        derived = results_by_name[run].summary()['derived']
        values = {name: float(derived[name]) for name in ('pull_force_x', 'pull_force_y', 'pull_torque_z', 'W')}
        totals[run] = values
        expected = _vw_force(_VW_FACE + shift * _VW_SHIFT)
        checks.add_relative(f'{run}_force_x', values['pull_force_x'], expected, _TOLERANCE)
        checks.add_error(f'{run}_force_y', abs(values['pull_force_y'] / expected), _TOLERANCE,
                         value=values['pull_force_y'])
        checks.add_error(f'{run}_torque_z', abs(values['pull_torque_z'] / (expected * _VW_LENGTH)), _TOLERANCE,
                         value=values['pull_torque_z'])
    lower, centre, upper = (_vw_permeance(_VW_FACE + shift * _VW_SHIFT) for shift in (-1, 0, 1))
    difference = totals['plus']['W'] - totals['minus']['W']
    checks.add_relative('energy_difference', difference, _vw_scale() * (1.0 / lower - 1.0 / upper), _TOLERANCE)
    central = difference / (2.0 * _VW_SHIFT)
    stress = totals['centre']['pull_force_x']
    checks.add_relative('virtual_work', central * lower * upper / centre ** 2, stress, _TOLERANCE,
                        central_difference=central, central_difference_error=central / stress - 1.0)
    return checks.result(expected_force_x=_vw_force(_VW_FACE), totals=totals)


# magnet_thin_gap_force / magnetoelastic_thin_gap_pull: two iron blocks (mu_r, each a = _PLATE high) drawn touching, a
# thin_gap (d, mu_r 1) on their common face, the held external field uniform and tilted 45 deg, B_n = B_t = B. A is
# linear (the gap's weak term d nu int B_n (n . curl W) is a rim circulation, 0 on the free dofs), so B is uniform and
# H = B / (mu0 mu_r) in both blocks, whatever d. The upper block (the body): its lower face takes the gap's stress, T_nn
# = B^2 / (2 mu0) - mu0 H_t^2 / 2 with H_t = B / (mu0 mu_r) its own tangential H, and H_t B along the face; its upper
# window face its own, T_nn = (B_n^2 - B_t^2) / (2 mu0 mu_r) = 0 and the same H_t B, which cancels (without H_t in the
# gap force_x would be 2 / mu_r of the pull); the side faces cancel. So the pull toward the lower block is B^2 A / (2
# mu0) (1 - 1 / mu_r^2) and every other total 0. (The stress of the element across the gap is the body's own, which
# sums to 0.) AC: half of it at the peak phasor. The coupling: the same total spread over the block's elements, the
# mean force density -pull / (A a); the solid is clamped on the window and only carries the slot.
_THIN_GAP_THICKNESS = 1e-6         # m, d (drops out: the flux is held)
_THIN_GAP_PULL = _FIELD ** 2 / (2.0 * MU0) * (1.0 - 1.0 / _PERMEABILITY ** 2)   # Pa toward the lower block
_THIN_GAP_LAYERS_3D = (2, 2)       # cells along z of the lower and the upper block
_THIN_GAP_RUNS = {'static': MAGNETOSTATICS_TYPE_NAME, 'ac': MAGNETIC_AC_TYPE_NAME, 'transient': _TRANSIENT_TYPE_NAME,
                  'ac_3d': _AC_3D_TYPE_NAME, 'transient_3d': _TRANSIENT_3D_TYPE_NAME}
_THIN_GAP_COUPLING_TOLERANCE = 1e-4   # float32 force density and its mean over the block


def _thin_gap_type(type_name):
    """(settings, extra external_field params, study) of a run: the AC types at _AC_FREQUENCY, the transient ones one
    backward-Euler step of a constant field."""
    settings = {}
    if type_name in (MAGNETIC_AC_TYPE_NAME, _AC_3D_TYPE_NAME):
        settings['frequency'] = _AC_FREQUENCY
    if type_name in (_AC_3D_TYPE_NAME, _TRANSIENT_3D_TYPE_NAME):
        settings.update({'discretization': 'linear', 'gauge_regularization': _A3D_GAUGE})
    if type_name not in (_TRANSIENT_TYPE_NAME, _TRANSIENT_3D_TYPE_NAME):
        return settings, {}, StudySpec(type=STATIONARY_STUDY)
    settings.update({'time_step': _SERIES_STEP, 'time_scheme': 'backward_euler'})
    return (settings, {'waveform': 'constant'},
            StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _SERIES_STEP}))


def _thin_gap_spec(type_name):
    """The two touching blocks with the thin gap (2D: along y, 3D: along z), the force on the upper one."""
    three_d = type_name in (_AC_3D_TYPE_NAME, _TRANSIENT_3D_TYPE_NAME)
    settings, waveform, study = _thin_gap_type(type_name)
    gap = {'thickness': _THIN_GAP_THICKNESS, 'relative_permeability': 1.0}
    if three_d:
        side = _SIDE_CELLS * _CELL_3D
        edges = _stack_edges(_THIN_GAP_LAYERS_3D)
        domain = DomainSpec(size_x=side, size_y=side, size_z=edges[2])
        geometry = [_box('bottom', (0.0, 0.0, 0.0), (side, side, edges[1])),
                    _box('top', (0.0, 0.0, edges[1]), (side, side, edges[2])),
                    GeometrySpec('gap_sheet', 'sheet', {'normal': 'z', 'position': edges[1], 'shape': 'rectangle',
                                                        'x0': 0.0, 'y0': 0.0, 'x1': side, 'y1': side})]
        field = {'B_x': _FIELD, 'B_y': 0.0, 'B_z': _FIELD}
        gap_feature = FeatureSpec('gap', 'thin_gap', [], {'sheet': 'gap_sheet', **gap})
        reference = {'reference_x': 0.5 * side, 'reference_y': 0.5 * side, 'reference_z': 0.0}
        mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL_3D, mesher='builtin')
    else:
        domain = DomainSpec(size_x=_WIDTH, size_y=2.0 * _PLATE)
        geometry = [GeometrySpec('bottom', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _WIDTH, 'y1': _PLATE}),
                    GeometrySpec('top', 'rectangle', {'x0': 0.0, 'y0': _PLATE, 'x1': _WIDTH, 'y1': 2.0 * _PLATE}),
                    GeometrySpec('gap_line', 'line', {'x0': 0.0, 'y0': _PLATE, 'x1': _WIDTH, 'y1': _PLATE})]
        field = {'B_x': _FIELD, 'B_y': _FIELD}
        gap_feature = FeatureSpec('gap', 'thin_gap', ['gap_line'], gap)
        reference = {'reference_x': 0.5 * _WIDTH, 'reference_y': 0.0}
        mesh = MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)
    return ModelSpec(
        title=f'Self-test: pull across an unmeshed thin gap between touching iron blocks ({type_name})',
        domain=domain, geometry=geometry,
        materials=[MaterialSpec('iron', properties={'mu_dc': _PERMEABILITY}, selection=['bottom', 'top'])],
        physics=[PhysicsSpec(_MAGNETIC, type_name, settings=settings,
                             features=[FeatureSpec('applied', 'external_field', ['all'], {**field, **waveform}),
                                       FeatureSpec('pull', 'force_calculation', ['top'], reference), gap_feature])],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study,
        derived_values=_force_values('pull', _SUFFIXES_3D if three_d else _SUFFIXES_2D))


def _check_thin_gap(results_by_name):
    """Per run the normal force against -_THIN_GAP_PULL A (AC: half), the other forces against 0 (/ F) and the torques
    against 0 (/ (F W))."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        three_d = run.endswith('_3d')
        suffixes, normal = (_SUFFIXES_3D, 'force_z') if three_d else (_SUFFIXES_2D, 'force_y')
        width = _SIDE_CELLS * _CELL_3D if three_d else _WIDTH
        expected = -_THIN_GAP_PULL * (width ** 2 if three_d else width) * (0.5 if run.startswith('ac') else 1.0)
        derived = results.summary()['derived']
        for suffix in suffixes:
            value = float(derived[f'pull_{suffix}'])
            if suffix == normal:
                checks.add_relative(f'{run}_{suffix}', value, expected, _TOLERANCE)
            else:
                scale = expected * (width if suffix.startswith('torque') else 1.0)
                checks.add_error(f'{run}_{suffix}', abs(value / scale), _TOLERANCE, value=value)
    _stacked_gaps(checks)
    return checks.result(pull_Pa=_THIN_GAP_PULL)


def _stacked_gaps(checks):
    """gap_stress_faces of two gaps sharing face 5 (d, mu_r 1 and 3 d, mu_r 3; no run): refused, or with model_check
    overridden one report and the series mu_r = 4 d / (d + 3 d / 3) = 2 there."""
    from types import SimpleNamespace
    import numpy as np
    from ...core.model_check import ModelCheck
    from .thin_layers import ThinGap, gap_stress_faces
    reports = []

    def faces(check):
        return gap_stress_faces(SimpleNamespace(
            add_thin_gap=None, domain=SimpleNamespace(model_check=check),
            gaps=[ThinGap('one', np.array([5, 4]), 1e-4, 1.0), ThinGap('three', np.array([5, 7]), 3e-4, 3.0)]))
    checks.add_raises('stacked_gaps_refused', lambda: faces(ModelCheck()))
    rows, constants = faces(ModelCheck('warning', reports.append))
    checks.add('stacked_gaps_overridden', rows.tolist() == [4, 5, 7] and len(reports) == 1, reports)
    checks.add_error('stacked_gaps_series_mu_r', abs(constants / (MU0 * np.array([1.0, 2.0, 3.0])) - 1.0).max(), 1e-12)


def _thin_gap_coupling_spec():
    """The magnetostatics blocks with magnetic_solid_maxwell_force into a clamped solid; the mean body force on the
    upper block."""
    spec = _thin_gap_spec(MAGNETOSTATICS_TYPE_NAME)
    spec.title = 'Self-test: Maxwell force density across an unmeshed thin gap (magnetic_solid_maxwell_force)'
    spec.materials[0].properties.update({'youngs_modulus': 2e11, 'poisson_ratio': 0.3})
    spec.physics.append(PhysicsSpec('solid', 'solid_mechanics', settings={}, features=[
        FeatureSpec('clamp', 'fixed', ['x_lo', 'x_hi', 'y_lo', 'y_hi'])]))
    spec.couplings = [CouplingSpec('maxwell', 'magnetic_solid_maxwell_force', _MAGNETIC, 'solid')]
    spec.derived_values = [DerivedValueSpec(f'mean_f_{axis}', f'solid_body_force_{axis}', ['top'], 'mean')
                           for axis in 'xy']
    return spec


def _check_thin_gap_coupling(results_by_name):
    """Mean force density over the upper block: -_THIN_GAP_PULL / a along y, 0 along x."""
    values = _derived(results_by_name, ['mean_f_x', 'mean_f_y'])
    expected = -_THIN_GAP_PULL / _PLATE
    errors = {'mean_f_y': abs(values['mean_f_y'] / expected - 1.0), 'mean_f_x': abs(values['mean_f_x'] / expected)}
    return worst_result(errors, _THIN_GAP_COUPLING_TOLERANCE, expected_mean_f_y=expected, **values)


_THIN_GAP_TEXT = (f'Two iron blocks (mu_dc {_PERMEABILITY:g}) drawn touching with a thin_gap (d '
                  f'{_THIN_GAP_THICKNESS * 1e6:g} um, relative_permeability 1) on their common face, in a held uniform '
                  f'external field tilted 45 deg to it (normal and tangential component {_FIELD:g} T each; exact in '
                  'every discretisation), host SuperLU. ')

BODY_FORCE_COUPLING_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetoelastic_thin_gap_pull',
        label='Magnetic force on a solid: pull across an unmeshed thin gap between touching iron blocks',
        description=(_THIN_GAP_TEXT + f'magnetostatics on {_ELEMENT * 1e3:g} mm triangles drives a clamped '
                     'solid_mechanics by magnetic_solid_maxwell_force. The face force on each block is that of the '
                     'stress in the gap, so the mean force density over the upper block (height a) is -B^2 / (2 mu0 a) '
                     '(1 - 1 / mu_r^2) toward the lower one, 0 along the gap (the iron stress across the gap would '
                     'give 0). error = the largest deviation relative to it, tolerance '
                     f'{_THIN_GAP_COUPLING_TOLERANCE:g} (float32 densities).'),
        specs=lambda: {_RUN: _thin_gap_coupling_spec()},
        check=_check_thin_gap_coupling),
)


_A3D_TEXT = (f'a {_SIDE_CELLS * _CELL_3D * 1e3:g} mm square column along z on Kuhn tetrahedra (builtin mesher, '
             f'{_CELL_3D * 1e3:g} mm cubes, degree 1, host SuperLU) of a {_STACK_CELLS_3D[0] * _CELL_3D * 1e3:g} mm '
             f'iron plate (mu_dc {_PERMEABILITY:g}), a {_STACK_CELLS_3D[1] * _CELL_3D * 1e3:g} mm air gap and the top '
             f'plate (the body), external_field B_z held on every face (n x A0: B uniform everywhere, exact in degree '
             '1)')
_SERIES_TEXT = (f'the held field B0 sin(2 pi f t) (B0 = {_FIELD:g} T, f = {_SERIES_FREQUENCY:g} Hz), {_SERIES_STEPS} '
                f'backward-Euler steps of T / 8 (past the peak, the zero at T / 2 and a negative field); no conductor, '
                'so each step is the static field at its end time. Per recorded row (one per step, times k dt to '
                f'{_SERIES_TIME_TOLERANCE:g}) the pull against -(B(t_k)^2 A / (2 mu0)) (1 - 1 / mu_r) and the other '
                'totals against 0, the largest deviation relative to the peak pull (torques / (peak W)), tolerance '
                f'{_TOLERANCE:g} (float32 stress fields); the last row equals the scalar.')

BODY_FORCE_AC3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_force_gap',
        label='Magnetic fields AC 3D: time-averaged pull of an iron plate across an air gap on tetrahedra',
        description=(f'magnetic_fields_ac_3d force_calculation on {_A3D_TEXT}, peak {_FIELD:g} T at '
                     f'{_AC_FREQUENCY:g} Hz (no conductor: the static solve), gauge_regularization {_A3D_GAUGE:g} '
                     '(its term ~1e-6 of the iron curl term). The time average 1/2 Re(H B*) is half the static pull at '
                     'the peak: reference F_z = -(B^2 W^2 / (4 mu0)) (1 - 1 / mu_r) (the gap stress on the lower face '
                     "less the plate's own on z_hi; its side faces cancel), force_x / _y 0, every torque 0 about the "
                     'column axis. error = the largest relative deviation (forces / F_z, torques / (F_z W)), '
                     f'tolerance {_TOLERANCE:g}.'),
        specs=lambda: {_RUN: _a3d_gap_spec(False)},
        check=_check_ac_gap_3d),
)

BODY_FORCE_TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_transient_force_series',
        label='Magnetic fields transient: per-step pull of an iron plate in a sine field (force series)',
        description=('magnetic_fields_transient force_calculation series (every_n_steps 1) on the magnet_force_gap '
                     f'layout (iron plates mu_dc {_PERMEABILITY:g}, {_ELEMENT * 1e3:g} mm triangles, P1: A = -B x is '
                     'linear, exact), ' + _SERIES_TEXT),
        specs=lambda: {_RUN: _gap_series_spec()},
        check=_check_series_2d),
    SelfTestCase(
        name='magnetic_transient_virtual_work',
        label='Magnetic fields transient: virtual work against the Maxwell stress on an iron plate in a slot',
        description=(f'magnetic_fields_transient (P1, {_VW_ELEMENT * 1e3:g} mm triangles, one backward-Euler step, '
                     f'no conductor: the static field) in a flux-tight {_VW_LENGTH * 1e3:g} x {_VW_HEIGHT * 1e3:g} mm '
                     'slot (insulation x faces, perfect_magnetic_conductor y faces: no mirror plane, which '
                     'force_calculation would refuse for a body reaching both): a coil side x in '
                     f'[{_VW_COIL[0] * 1e3:g}, {_VW_COIL[1] * 1e3:g}] mm ({_VW_TURNS} turns, {_VW_CURRENT:g} A) and an '
                     f'iron plate (mu_dc {_VW_PERMEABILITY:g}, the body) from its face b to x_hi, b = '
                     f'{_VW_FACE * 1e3:g} mm and +- {_VW_SHIFT * 1e3:g} mm in three runs on one mesh. Closed form per '
                     'unit depth (permeance Rt = mu0 b + mu (X - b)): co-energy const - S / Rt, F_x = S (mu0 - mu) / '
                     'Rt^2 (S = (N I)^2 R(c)^2 / (2 W)), the tangential-field pull toward the coil. Checks: force_x of '
                     'each run against it, force_y and torque_z (about (0, W / 2)) against 0; the energy difference '
                     'of magnetic_energy between the outer runs against S (1 / Rt(b - h) - 1 / Rt(b + h)); the virtual '
                     'work, the central difference of magnetic_energy x Rt(b - h) Rt(b + h) / Rt(b)^2 (exact for W\' '
                     'affine in 1 / Rt), against the stress force_x of the centre run (the uncorrected difference is '
                     f'recorded). Relative {_TOLERANCE:g} each (float32 stress fields; the coil\'s P1 error is the '
                     'same in the three runs and reaches the plate as y modes ~exp(-pi D / W) ~ 3e-6 of itself).'),
        specs=lambda: {run: _vw_spec(shift) for run, shift in _VW_RUNS.items()},
        check=_check_virtual_work),
)

BODY_FORCE_TRANSIENT3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_force_series',
        label='Magnetic fields transient 3D: per-step pull of an iron plate in a sine field on tetrahedra',
        description=(f'magnetic_fields_transient_3d force_calculation series (every_n_steps 1) on {_A3D_TEXT}, '
                     f'gauge_regularization {_A3D_GAUGE:g}, ' + _SERIES_TEXT),
        specs=lambda: {_RUN: _a3d_gap_spec(True)},
        check=_check_series_3d),
)

BODY_FORCE_THIN_GAP_SELFTEST_CASES = (
    SelfTestCase(
        name='magnet_thin_gap_force',
        label='Magnetic force: pull across an unmeshed thin gap between touching iron blocks',
        description=(_THIN_GAP_TEXT + 'force_calculation on the upper block in every type with thin_gap: '
                     'magnetostatics, magnetic_fields_ac and magnetic_fields_transient on '
                     f'{_ELEMENT * 1e3:g} mm triangles, magnetic_fields_ac_3d and magnetic_fields_transient_3d on Kuhn '
                     f'tetrahedra ({_CELL_3D * 1e3:g} mm cubes, degree 1; the gap on a sheet); no conductor, the '
                     'transients one backward-Euler step of a constant field. Reference: the pull B^2 A / (2 mu0) (1 - '
                     '1 / mu_r^2) toward the lower block from the stress in the gap (AC: half of it, the time average '
                     'at the peak), every other force and torque 0: the shear H_t B of the gap face cancels the '
                     "block's far face only with the block's own tangential H in the gap (2 / mu_r of the pull "
                     'otherwise). The iron stress across the gap would give no force at all. Relative tolerance '
                     f'{_TOLERANCE:g} (float32 stress fields). No run: two gaps of different relative_permeability on '
                     "one face are refused, and with model_check 'warning' take their series value with one warning."),
        specs=lambda: {run: _thin_gap_spec(type_name) for run, type_name in _THIN_GAP_RUNS.items()},
        check=_check_thin_gap),
)
