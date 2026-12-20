"""Self-tests of the magnetic force_calculation (model.definition_force over body_force.py): the pull of an iron plate
across a uniform air gap, F = B^2 A / (2 mu0), on triangles (magnetostatics; magnetic_fields_ac: the time average, half
the static pull at the peak field) and on Kuhn tetrahedra (magnetostatics_3d, the gap between two ideal-iron poles),
and the torque on a tilted permeable elliptic cylinder in a uniform field (magnetostatics, triangles, infinite
elements) against the demagnetisation-factor closed form. magnetic_fields_transient / magnetic_fields_transient_3d
take the same reader and surface totals per step (ForceSeries), so the static cases cover their stress path. The H
formulation types (magnetic_fields_h_transient / _3d, their element means through host_stress_fields) run the gap stack
with the field along the plates (the H types hold H_t, not B_n) at the DC limit of a field step: the tangential-field
interface pull, the per-step series and (2D) the half model on a symmetry plane. Specs built fresh; registered by
definition_magnetostatics (BODY_FORCE_SELFTEST_CASES), definition_ac (BODY_FORCE_AC_SELFTEST_CASES), definition3d
(BODY_FORCE_3D_SELFTEST_CASES), definition_h (BODY_FORCE_H_SELFTEST_CASES) and definition_h3d
(BODY_FORCE_H3D_SELFTEST_CASES)."""
import math

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, RefinementSpec, SolverDefaultsSpec, StudySpec)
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


def _gap_spec(type_name=MAGNETOSTATICS_TYPE_NAME, settings=None):
    height = 2.0 * _PLATE + _GAP
    return ModelSpec(
        title=f'Self-test: magnetic pull across an air gap ({type_name}, triangles)',
        domain=DomainSpec(size_x=_WIDTH, size_y=height),
        geometry=[GeometrySpec('bottom', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _WIDTH, 'y1': _PLATE}),
                  GeometrySpec('top', 'rectangle', {'x0': 0.0, 'y0': height - _PLATE, 'x1': _WIDTH, 'y1': height})],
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


def _check_gap_3d(results_by_name):
    """force_z against the closed form; force_x / _y against 0 (/ F_z), the torques against 0 (/ (F_z W))."""
    expected = _gap_3d_expected()
    side = _SIDE_CELLS * _CELL_3D
    values = _derived(results_by_name, [f'pull_{suffix}' for suffix in _SUFFIXES_3D])
    errors = {'force_z': abs(values['pull_force_z'] / expected - 1.0),
              **{suffix: abs(values[f'pull_{suffix}'] / expected) for suffix in ('force_x', 'force_y')},
              **{suffix: abs(values[f'pull_{suffix}'] / (expected * side))
                 for suffix in ('torque_x', 'torque_y', 'torque_z')}}
    return worst_result(errors, _TOLERANCE, expected_force_z=expected, **values)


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
                     'magnetic_fields_transient (2D / 3D) report per step through the same reader and surface totals. '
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
        domain=DomainSpec(size_x=width, size_y=height),
        geometry=[GeometrySpec('bottom', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': width, 'y1': _PLATE}),
                  GeometrySpec('top', 'rectangle', {'x0': 0.0, 'y0': height - _PLATE, 'x1': width, 'y1': height})],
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


def _h3d_gap_spec():
    side = _SIDE_CELLS * _CELL_3D
    edges = [0.0]
    for count in _H_LAYER_CELLS:
        edges.append(edges[-1] + count * _CELL_3D)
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
    errors = {'force_z': abs(values['pull_force_z'] / expected - 1.0),
              **{suffix: abs(values[f'pull_{suffix}'] / expected) for suffix in ('force_x', 'force_y')},
              **{suffix: abs(values[f'pull_{suffix}'] / (expected * side))
                 for suffix in ('torque_x', 'torque_y', 'torque_z')}}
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
