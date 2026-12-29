"""Analytic self-tests of fluid_flow_3d's interpolated (Bouzidi) walls and their momentum-exchange force: Poiseuille
flow in a circular pipe on a cubic grid (second-order wall error bound, vs the staircase, force balance) and Stokes
drag of a periodic simple cubic array of spheres (Hasimoto / Sangani-Acrivos); registered with SELFTEST_CASES_3D."""
import dataclasses
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec, PhysicsSpec,
                           SolverDefaultsSpec)
from .selftests3d import DENSITY, VISCOSITY, box_model, liquid, volume

_FORCE_NAMES = ('F_x', 'F_y', 'F_z')


def _solid():
    """No viscosity: solid walls (rho must still be set)."""
    return MaterialSpec('wall', properties={'viscosity': 0.0, 'rho': DENSITY}, selection=['all'])


def _with_force_outputs(spec, conformal):
    return dataclasses.replace(
        spec, solver_defaults=SolverDefaultsSpec(conformal_boundaries=conformal),
        derived_values=[DerivedValueSpec(name, f'fluid_solid_force_{axis}', operation='expression')
                        for name, axis in zip(_FORCE_NAMES, 'xyz')])


def _solid_force(results):
    derived = results.summary()['derived']
    return np.array([float(derived[name]) for name in _FORCE_NAMES])


# ---- circular pipe ----
_PIPE_CELLS = (2e-6, 1e-6)          # m: coarse, fine cubic cells (R = 4.6 and 9.2 cells)
_PIPE_RADIUS = 9.2e-6               # m: off the cell faces and centres at both resolutions
_PIPE_SIDE = 24e-6                  # m: square cross-section of the box (the pipe never touches the outer faces)
_PIPE_LENGTH = 4e-6                 # m along z (periodic): 2 coarse / 4 fine cells
_PIPE_PEAK = 5e-3                   # m/s centre speed (lattice ~8e-4 at relaxation_time 1 on the fine grid)
_PIPE_GRADIENT = 4.0 * VISCOSITY * _PIPE_PEAK / _PIPE_RADIUS ** 2   # N/m^3: u = G (R^2 - r^2) / (4 mu)
# Bouzidi L2 error / u_max <= _PIPE_SLIP (dx / R)^2 on each grid. Linear Bouzidi with TRT 3/16 at relaxation_time 1 puts
# u(wall) = s(delta) dx^2 d2u/dx2 at the wall fraction delta, s = delta^2 / 2 + delta / 2 - 5/16 below 1/2 and
# delta^2 / 2 - delta / 2 + 3/16 above: |s| <= 5/16, and d2u/dx2 = -2 u_max / R^2. An order log2(e_coarse / e_fine) is no
# test: s changes sign with delta, so the cancellation around the wall differs per grid (observed 1.15).
_PIPE_SLIP = 5.0 / 8.0
_PIPE_GAIN = 0.5                    # the fine Bouzidi error must be below this x the fine staircase error
_FORCE_BALANCE_TOLERANCE = 5e-3     # steady momentum exchange vs the body force on the fluid cells (exact when steady)


def _pipe_run(cell, conformal):
    return f"pipe_{'bouzidi' if conformal else 'staircase'}_{round(_PIPE_RADIUS / cell * 10)}"


def _pipe_specs():
    centre = 0.5 * _PIPE_SIDE
    pipe = GeometrySpec('pipe', 'cylinder_z', {'cx': centre, 'cy': centre, 'r': _PIPE_RADIUS,
                                               'z0': -_PIPE_LENGTH, 'z1': 2.0 * _PIPE_LENGTH})
    specs = {}
    for cell in _PIPE_CELLS:
        for conformal in (True, False):
            spec = box_model(f'Self-test: circular pipe (3D flow, dx {cell * 1e6:g} um, conformal {conformal})',
                             (_PIPE_SIDE, _PIPE_SIDE, _PIPE_LENGTH),
                             [FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
                              FeatureSpec('drive', 'body_force', ['all'], {'f_x': 0.0, 'f_y': 0.0,
                                                                           'f_z': _PIPE_GRADIENT})],
                             materials=[_solid(), liquid(['pipe'])], cell=cell)
            specs[_pipe_run(cell, conformal)] = _with_force_outputs(dataclasses.replace(spec, geometry=[pipe]),
                                                                     conformal)
    return specs


def _pipe_error(results):
    """(L2 error / u_max over the cells with centre r < R, number of those cells)."""
    velocity, (x, y, _) = volume(results, 'u_z')
    centre = 0.5 * _PIPE_SIDE
    r_squared = (x[:, None] - centre) ** 2 + (y[None, :] - centre) ** 2
    inside = np.broadcast_to((r_squared < _PIPE_RADIUS ** 2)[:, :, None], velocity.shape)
    expected = _PIPE_GRADIENT / (4.0 * VISCOSITY) * (_PIPE_RADIUS ** 2 - r_squared)
    difference = (velocity - expected[:, :, None])[inside]
    return float(np.sqrt(np.mean(difference ** 2))) / _PIPE_PEAK, int(np.count_nonzero(inside))


def _check_pipe(results_by_name):
    checks = SubChecks()
    errors = {}
    for cell in _PIPE_CELLS:
        for conformal in (True, False):
            run = _pipe_run(cell, conformal)
            results = results_by_name[run]
            errors[run], n_fluid = _pipe_error(results)
            expected_force = _PIPE_GRADIENT * n_fluid * cell ** 3
            force = _solid_force(results)
            checks.add_error(f'{run}_force_balance', max(abs(force[2] - expected_force),
                                                         abs(force[0]), abs(force[1])) / expected_force,
                             _FORCE_BALANCE_TOLERANCE, force=force.tolist(), expected_z=expected_force)
    for cell in _PIPE_CELLS:
        run = _pipe_run(cell, True)
        checks.add_error(f'{run}_second_order', errors[run], _PIPE_SLIP * (cell / _PIPE_RADIUS) ** 2)
    fine, staircase = (errors[_pipe_run(_PIPE_CELLS[1], conformal)] for conformal in (True, False))
    checks.add_bound('bouzidi_vs_staircase', fine / staircase, _PIPE_GAIN)
    return checks.result(l2_errors=errors)


# ---- periodic array of spheres ----
_SPHERE_CELL = 1e-6                 # m
_SPHERE_BOX = 32 * _SPHERE_CELL     # periodic cube
_SPHERE_RADIUS = 6.4 * _SPHERE_CELL
_SPHERE_GRADIENT = 8000.0           # N/m^3 along x on the fluid: U ~ 1e-3 m/s, Re = 2 a U / nu ~ 1e-2
_SPHERE_TOLERANCE = 3e-2            # Bouzidi at a = 6.4 cells: ~1e-2 expected


def sangani_acrivos_drag(fraction):
    """K = F / (6 pi mu a U) of a simple cubic array of spheres at solid fraction c (Sangani & Acrivos 1982, Hasimoto
    1959 at small c), U the superficial velocity."""
    chi = fraction ** (1.0 / 3.0)
    return 1.0 / (1.0 - 1.7601 * chi + fraction - 1.5593 * chi ** 6 + 3.9799 * chi ** 8 - 3.0734 * chi ** 10)


# half against full model of the solid force, 1920 cells: a block cut by the plane x = 0 (its image links count) and a
# block beside it with its image; the drawn half pulls along x too, the whole does not
_HALF_CELLS = (8, 12, 10)           # the half model; the full one is mirrored to x < 0
_HALF_BLOCKS = (((0, 6, 2), (2, 9, 5)), ((4, 2, 5), (6, 4, 8)))   # cells (lo corner, hi corner) of the half model
_HALF_TOLERANCE = 1e-5              # observed 4e-8 (cpu)


def _half_spec(half):
    """The half model (x_lo a slip face and, by a heat symmetry feature, a model mirror plane) or the full one."""
    def block(name, low, high, mirrored=False):
        x_range = (-high[0], -low[0]) if mirrored else (low[0], high[0])
        shift = 0 if half else _HALF_CELLS[0]
        box = {'x0': x_range[0] + shift, 'x1': x_range[1] + shift, 'y0': low[1], 'y1': high[1], 'z0': low[2],
               'z1': high[2]}
        return GeometrySpec(name, 'box', {key: value * _SPHERE_CELL for key, value in box.items()})

    blocks = [block(f'block_{index}', *corners) for index, corners in enumerate(_HALF_BLOCKS)]
    features = [FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
                FeatureSpec('drive', 'body_force', ['all'], {'f_x': 0.0, 'f_y': 0.5 * _SPHERE_GRADIENT,
                                                             'f_z': _SPHERE_GRADIENT})]
    heat_features = [FeatureSpec('held', 'temperature', ['x_hi'], {'temperature': 293.15})]
    if half:
        features.append(FeatureSpec('slip', 'slip_wall', ['x_lo']))
        heat_features.append(FeatureSpec('plane', 'symmetry', ['x_lo']))
    else:
        blocks += [block(f'image_{index}', *corners, mirrored=True) for index, corners in enumerate(_HALF_BLOCKS)]
    spec = box_model(f"Self-test: solid force, {'half' if half else 'full'} model (3D flow)",
                     tuple(cells * _SPHERE_CELL * (1 if half or axis else 2)
                           for axis, cells in enumerate(_HALF_CELLS)), features,
                     materials=[liquid(k=1.0),
                                dataclasses.replace(_solid(), selection=[item.name for item in blocks])],
                     cell=_SPHERE_CELL)
    spec = dataclasses.replace(spec, geometry=blocks,
                               physics=[*spec.physics, PhysicsSpec('heat', 'heat', features=heat_features)])
    return _with_force_outputs(spec, False)


def _check_half(results_by_name, checks):
    half, full = (_solid_force(results_by_name[run]) for run in ('mirror_half', 'mirror_full'))
    checks.add_error('mirror_half_vs_full_force', float(np.max(np.abs(half - full)) / np.max(np.abs(full))),
                     _HALF_TOLERANCE, half=half.tolist(), full=full.tolist())


def _sphere_specs():
    centre = _sphere_centre()
    sphere = GeometrySpec('sphere', 'sphere', {'cx': centre, 'cy': centre, 'cz': centre, 'r': _SPHERE_RADIUS})
    specs = {}
    for conformal in (True, False):
        spec = box_model(f'Self-test: periodic array of spheres (3D flow, conformal {conformal})',
                         (_SPHERE_BOX,) * 3,
                         [*(FeatureSpec(f'periodic_{axis}', 'periodic', [f'{axis}_lo', f'{axis}_hi'])
                            for axis in 'xyz'),
                          FeatureSpec('drive', 'body_force', ['all'], {'f_x': _SPHERE_GRADIENT, 'f_y': 0.0,
                                                                       'f_z': 0.0})],
                         materials=[liquid(), dataclasses.replace(_solid(), selection=['sphere'])],
                         cell=_SPHERE_CELL)
        specs['bouzidi' if conformal else 'staircase'] = _with_force_outputs(
            dataclasses.replace(spec, geometry=[sphere]), conformal)
    specs.update(mirror_half=_half_spec(True), mirror_full=_half_spec(False))
    return specs


def _sphere_centre():
    return 0.5 * _SPHERE_BOX + 0.25 * _SPHERE_CELL   # off the cell faces and centres


def _check_sphere(results_by_name):
    fraction = 4.0 / 3.0 * math.pi * _SPHERE_RADIUS ** 3 / _SPHERE_BOX ** 3
    expected = sangani_acrivos_drag(fraction)
    checks = SubChecks()
    details = {}
    for run in ('bouzidi', 'staircase'):
        results = results_by_name[run]
        velocity, (x, y, z) = volume(results, 'u_x')
        superficial = float(np.mean(velocity))
        drag = _SPHERE_GRADIENT * _SPHERE_BOX ** 3 / (6.0 * math.pi * VISCOSITY * _SPHERE_RADIUS * superficial)
        centre = _sphere_centre()
        distance_squared = ((x[:, None, None] - centre) ** 2 + (y[None, :, None] - centre) ** 2
                            + (z[None, None, :] - centre) ** 2)
        expected_force = _SPHERE_GRADIENT * int(np.count_nonzero(distance_squared > _SPHERE_RADIUS ** 2)) \
            * _SPHERE_CELL ** 3
        force = _solid_force(results)
        details[run] = {'K': drag, 'superficial_velocity': superficial, 'force': force.tolist(),
                        'expected_force_x': expected_force}
        checks.add_error(f'{run}_force_balance', max(abs(force[0] - expected_force), abs(force[1]),
                                                     abs(force[2])) / expected_force, _FORCE_BALANCE_TOLERANCE)
    _check_half(results_by_name, checks)
    checks.add_relative('bouzidi_drag', details['bouzidi']['K'], expected, _SPHERE_TOLERANCE)
    return checks.result(solid_fraction=fraction, expected_K=expected, runs=details)


WALL_3D_CASES = (
    SelfTestCase(
        name='fluid3d_bouzidi_pipe', label='3D flow: Poiseuille pipe with interpolated walls (Bouzidi)',
        description=(f'fluid_flow_3d: a circular pipe (cylinder_z of radius R = {_PIPE_RADIUS * 1e6:g} um, solid '
                     f'material around it) in a {_PIPE_SIDE * 1e6:g} um square box periodic along z, driven by the '
                     'body '
                     f'force G = {_PIPE_GRADIENT:.4g} N/m^3 along z, stationary march, on cubic cells of '
                     f'{_PIPE_CELLS[0] * 1e6:g} and {_PIPE_CELLS[1] * 1e6:g} um (R = 4.6 and 9.2 cells), each with '
                     'solver_defaults.conformal_boundaries on (linear Bouzidi walls located on the drawn cylinder) and '
                     "off (staircase halfway walls). Exact: u_z = G (R^2 - r^2) / (4 mu). Error: the L2 norm of u_z - "
                     'u_ref over the cells with centre r < R, / u_max. Sub-checks: the Bouzidi error on each grid <= '
                     f'{_PIPE_SLIP:g} (dx / R)^2, the largest wall slip of the linear Bouzidi rule at any wall fraction '
                     f'(second order); the fine Bouzidi error <= {_PIPE_GAIN:g} x the fine staircase error; on every '
                     'run the momentum-exchange force on the '
                     'solid (scalar output solid_force_*) equals the body force on the fluid cells, G N_fluid dx^3 '
                     f'(steady momentum balance), within {_FORCE_BALANCE_TOLERANCE:g}.'),
        specs=_pipe_specs, check=_check_pipe),
    SelfTestCase(
        name='fluid3d_bouzidi_sphere_drag', label='3D flow: Stokes drag of a periodic sphere array (Bouzidi walls)',
        description=(f'fluid_flow_3d in a fully periodic cube of {round(_SPHERE_BOX / _SPHERE_CELL)} cells of '
                     f'{_SPHERE_CELL * 1e6:g} um with a solid sphere of radius a = '
                     f'{_SPHERE_RADIUS / _SPHERE_CELL:g} cells (centre off the cell faces and centres), body force '
                     f'G = {_SPHERE_GRADIENT:g} N/m^3 along x on the fluid (Re = 2 a U / nu ~ 1e-2), stationary '
                     'march, conformal_boundaries on (Bouzidi) and off (staircase, details). Exact: the simple cubic '
                     'array drag of Sangani & Acrivos (1982; Hasimoto 1959 at small c), K = F / (6 pi mu a U) = 1 / '
                     '(1 - 1.7601 chi + c - 1.5593 chi^6 + 3.9799 chi^8 - 3.0734 chi^10), chi = c^(1/3), c = 4 pi '
                     'a^3 / '
                     '(3 L^3); F = G L^3 (the mean pressure gradient balanced per sphere: a uniform force on the fluid '
                     'drives the same flow), U = the superficial velocity (mean u_x over the box, 0 in the sphere). '
                     f'Sub-checks: |K / K_ref - 1| <= {_SPHERE_TOLERANCE:g} with Bouzidi walls; the momentum-exchange '
                     'force on the sphere (solid_force_x) equals G V_fluid on both runs within '
                     f'{_FORCE_BALANCE_TOLERANCE:g}. Two small runs ({2 * math.prod(_HALF_CELLS)} cells): '
                     'solid_force_* of half a model (a block cut by a mirror plane, another beside it) equals that of '
                     f'the full model within {_HALF_TOLERANCE:g}, all components.'),
        specs=_sphere_specs, check=_check_sphere),
)
