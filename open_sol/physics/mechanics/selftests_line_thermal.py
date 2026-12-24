"""Self-tests of the thermal strain of beams and frames (definition_beam registers them), each against a closed form: a
free and a doubly clamped beam under a temperature change with a gradient through the depth (N = 0 and N = -E A alpha
dT, M = E I alpha dT/dy), a propped cantilever (M = 3/2 E I alpha dT/dy), an oblique space cantilever with gradients
along both section axes, a truss bar, and the coupling heat_beam_thermal_strain under a linear temperature profile and
in time."""
import math

import numpy as np

from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, last_value, scaled_worst_result
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_COUPLING = 'heat_beam_thermal_strain'   # = definition_line_thermal.HEAT_BEAM_NAME (selftests import no definition)
_YOUNGS, _POISSON, _ALPHA = (float32_value(value) for value in (200e9, 0.3, 1.2e-5))   # the float32 MaterialGrid
_LENGTH, _CELLS = 1.0, 8
_AREA, _INERTIA_Y, _INERTIA_Z = 1e-3, 5e-8, 2e-7
_CHANGE, _GRADIENT_Y, _GRADIENT_Z = 40.0, 600.0, -350.0   # K, K/m, K/m
_BEAM_SECTION = {'area': _AREA, 'second_moment': _INERTIA_Z}
_FRAME_SECTION = {'area': _AREA, 'second_moment_y': _INERTIA_Y, 'second_moment_z': _INERTIA_Z,
                  'torsion_constant': 1e-7}


def _spec(title, domain, dx, physics, geometry=(), couplings=(), material=None, study=None):
    return ModelSpec(
        title=f'Self-test: {title}', domain=domain, geometry=list(geometry),
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                     'alpha': _ALPHA, **(material or {})}, selection=['all'])],
        physics=list(physics), couplings=list(couplings), meshes=[MeshSpec(mode='uniform', dx=dx)],
        solver_defaults=cpu_defaults(), study=study or StudySpec(type=STATIONARY_STUDY))


def _point(name, x, y=0.0, z=None):
    return GeometrySpec(name, 'point', {'x': x, 'y': y} if z is None else {'x': x, 'y': y, 'z': z})


def _beam_probes(names):
    return [FeatureSpec(f'probe_{name}', 'beam_probe', ['third'], {'component': name}) for name in names]


def _compare(errors, details, tolerances, name, measured, expected, scale=None, tolerance=2e-6):
    """Error relative to `scale` (default |expected|)."""
    errors[name] = abs(measured - expected) / abs(expected if scale is None else scale)
    details[name], tolerances[name] = (float(measured), float(expected)), tolerance


# ---- line_thermal_loads. All of steel, _CHANGE at the centroid, gradient g through the depth; the element loads are
# exact, so the errors are round-off and the float32 probe samples.
# 'free' (beam, clamped at x_lo): u_x = alpha dT L, theta = -alpha g L, u_y = -alpha g L^2 / 2, off the nodes at x =
#   L / 3 too; N = M = 0 (against E A alpha dT, E I alpha g).
# 'held' (beam, clamped at both ends): u = 0, N = -E A alpha dT, M = E I alpha g, support forces -N, moments -+M.
# 'propped' (plane frame, clamped start, pinned release at a clamped end): M_z = 3/2 E I alpha g at the start, 0 at the
#   release, V_y = -M_z(start) / L; the recovery of a condensed thermal moment.
# 'oblique' (space frame cantilever along (2, 1, 2) / 3, gradients along local y and z, and a truss bar of length L_t
#   beside it held at one end and guided): the tip moves by alpha dT L e1 - alpha L^2 / 2 (g_y e2 + g_z e3).
_THIRD = _LENGTH / 3.0


def _beam(title, supports, features=()):
    return _spec(title, DomainSpec(size_x=_LENGTH, size_y=None), _LENGTH / _CELLS, [PhysicsSpec(
        'beam', 'beam', settings=dict(_BEAM_SECTION), features=[
            FeatureSpec('hot', 'thermal_load', ['all'],
                        {'temperature_change': _CHANGE, 'temperature_gradient': _GRADIENT_Y}),
            FeatureSpec('left', 'fixed', ['x_lo']), *supports, *features])], geometry=[_point('third', _THIRD)])


_ROOT, _SPAN = (0.1, 0.1, 0.1), (0.6, 0.3, 0.6)   # of the oblique cantilever, along (2, 1, 2)
_BAR = ((0.1, 0.9, 0.1), (0.9, 0.9, 0.1))


def _load_specs():
    free = _beam('heated cantilever beam', [], [FeatureSpec('end', 'end_load', ['x_hi'], {}), *_beam_probes(
        ('u_x', 'u_y', 'rotation', 'axial_force', 'bending_moment'))])
    held = _beam('heated beam between clamps', [FeatureSpec('right', 'fixed', ['x_hi'])],
                 _beam_probes(('u_y', 'axial_force', 'bending_moment')))
    propped = _spec('heated propped cantilever (plane frame)', DomainSpec(size_x=1.5, size_y=0.5), 0.1, [PhysicsSpec(
        'frame', 'frame', features=[
            FeatureSpec('member', 'member', ['line'], {**_FRAME_SECTION, 'release_end': 'pinned', 'n_elements': 2}),
            FeatureSpec('ends', 'fixed', ['a', 'b']), FeatureSpec('forces', 'member_forces'),
            FeatureSpec('hot', 'thermal_load', [], {'temperature_gradient_y': _GRADIENT_Y})])],
        geometry=[_point('a', 0.25, 0.25), _point('b', 0.25 + _LENGTH, 0.25),
                  GeometrySpec('line', 'line', {'x0': 0.25, 'y0': 0.25, 'x1': 0.25 + _LENGTH, 'y1': 0.25})])
    tip = tuple(start + span for start, span in zip(_ROOT, _SPAN))
    oblique = _spec('heated oblique cantilever and truss bar (space frame)', DomainSpec(1.0, 1.0, size_z=1.0), 0.25,
                    [PhysicsSpec('frame', 'frame', features=[
                        FeatureSpec('member', 'member_table', params={**_FRAME_SECTION, 'members': [[*_ROOT, *tip]],
                                                                      'n_elements': 3}),
                        FeatureSpec('bar', 'member_table', params={**_FRAME_SECTION, 'kind': 'truss',
                                                                   'members': [[*_BAR[0], *_BAR[1]]]}),
                        FeatureSpec('root', 'fixed', ['root']), FeatureSpec('hinge', 'pinned', ['bar_start']),
                        FeatureSpec('guide_y', 'roller', ['bar_end'], {'normal': 'y'}),
                        FeatureSpec('guide_z', 'roller', ['bar_end'], {'normal': 'z'}),
                        FeatureSpec('hot', 'thermal_load', [], {
                            'temperature_change': _CHANGE, 'temperature_gradient_y': _GRADIENT_Y,
                            'temperature_gradient_z': _GRADIENT_Z}),
                        FeatureSpec('forces', 'member_forces'), FeatureSpec('shape', 'frame_shape')])],
                    geometry=[_point('root', *_ROOT), _point('bar_start', *_BAR[0]), _point('bar_end', *_BAR[1])])
    return {'free': free, 'held': held, 'propped': propped, 'oblique': oblique}


def _check_loads(results_by_name):
    errors, details, tolerances = {}, {}, {}

    def compare(name, measured, expected, scale=None):
        _compare(errors, details, tolerances, name, measured, expected, scale)

    length = _LENGTH   # 8 cells of 1/8 m: exact in float32
    axial, moment = _YOUNGS * _AREA * _ALPHA * _CHANGE, _YOUNGS * _INERTIA_Z * _ALPHA * _GRADIENT_Y
    bend = _ALPHA * _GRADIENT_Y
    free, held = results_by_name['free'], results_by_name['held']
    end = free.result('beam', 'end')
    compare('free end u_x', end['u_x'], _ALPHA * _CHANGE * length)
    compare('free end u_y', end['u_y'], -0.5 * bend * length ** 2)
    compare('free end rotation', end['rotation'], -bend * length)
    compare('free u_x(L/3)', last_value(free, 'beam', 'probe_u_x'), _ALPHA * _CHANGE * _THIRD)
    compare('free u_y(L/3)', last_value(free, 'beam', 'probe_u_y'), -0.5 * bend * _THIRD ** 2)
    compare('free rotation(L/3)', last_value(free, 'beam', 'probe_rotation'), -bend * _THIRD)
    compare('free N', last_value(free, 'beam', 'probe_axial_force'), 0.0, axial)
    compare('free M', last_value(free, 'beam', 'probe_bending_moment'), 0.0, moment)
    compare('held u_y', last_value(held, 'beam', 'probe_u_y'), 0.0, bend * length ** 2)
    compare('held N', last_value(held, 'beam', 'probe_axial_force'), -axial)
    compare('held M', last_value(held, 'beam', 'probe_bending_moment'), moment)
    for name, sign in (('left', 1.0), ('right', -1.0)):
        support = held.result('beam', name)
        compare(f'held {name} F_x', support['F_x'], sign * axial)
        compare(f'held {name} M_z', support['M_z'], -sign * moment)
    rows = results_by_name['propped'].result('frame', 'forces')
    columns = rows['columns']
    first, last = (dict(zip(columns, rows['rows'][index])) for index in (0, -1))
    compare('propped M(start)', first['bending_moment_z'], 1.5 * moment)
    compare('propped M(release)', last['bending_moment_z'], 0.0, moment)
    compare('propped V', last['shear_force_y'], -1.5 * moment / length)
    compare('propped N', last['axial_force'], 0.0, axial)
    oblique = results_by_name['oblique']
    shape = oblique.result('frame', 'shape')
    nodes, displacement = np.asarray(shape['nodes']), np.asarray(shape['displacement'])
    span = np.array(_SPAN)
    size = float(np.linalg.norm(span))
    e1 = span / size
    e2 = np.array([0.0, 0.0, 1.0]) - e1[2] * e1   # reference vector z made normal to the member
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    expected = _ALPHA * (_CHANGE * size * e1 - 0.5 * size ** 2 * (_GRADIENT_Y * e2 + _GRADIENT_Z * e3))
    tip = displacement[np.argmin(np.linalg.norm(nodes - (np.array(_ROOT) + span), axis=1)), :3]
    compare('oblique tip', float(np.linalg.norm(tip - expected)), 0.0, float(np.linalg.norm(expected)))
    bar = displacement[np.argmin(np.linalg.norm(nodes - np.array(_BAR[1]), axis=1)), 0]
    compare('truss end u_x', bar, _ALPHA * _CHANGE * (_BAR[1][0] - _BAR[0][0]))
    forces = np.abs(np.asarray(shape['section_forces'])).reshape(-1, 6).max(axis=0)
    compare('oblique N', forces[0], 0.0, axial)
    compare('oblique moments', max(forces[3:]), 0.0, moment)
    return scaled_worst_result(errors, tolerances, values=details)


# ---- line_thermal_heat: heat conducted between faces at T0 + S and T0, T0 the reference, on the cells of a beam
# clamped at both ends and of a plane frame member clamped at the same faces: dT = S (1 - x / L), N = -E A alpha S / 2 and the
# middle moves by alpha S L / 8 (cell values at the centres integrate the linear profile exactly). float32 temperatures
# near 300 K: 2e-5 K rounding, against S / 2 = 50 K.
_SPAN_K = 100.0
_T0 = 300.0
_HEAT_TOLERANCE = 2e-5
# in time: an insulated body at T0 + 20 K heated by 10 K per step, between clamps: N = -E A alpha dT without any motion.
# A step takes the temperature at its start: 20, 30, 40, 50 K; the quasi_static runs end on the final 60 K, the newmark
# beam 'ringing' keeps its last step.
_START_K, _STEP_K, _STEPS, _TIME_STEP = 20.0, 10.0, 4, 0.1
_HEAT_CAPACITY = 1e6   # J/(m^3 K)


def _heating_specs():
    study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _STEPS * _TIME_STEP})
    material = {'k': 40.0, 'rho': 1e3, 'cp': _HEAT_CAPACITY / 1e3}

    def heat():
        return PhysicsSpec('heat', 'heat', settings={'T0': _T0, 'time_mode': 'transient', 'time_step': _TIME_STEP},
                           features=[
            FeatureSpec('start', 'initial_temperature', ['all'], {'temperature': _T0 + _START_K}),
            FeatureSpec('source', 'heat_source', ['all'], {'Q': _HEAT_CAPACITY * _STEP_K / _TIME_STEP})])

    def beam(name, scheme):
        return PhysicsSpec(name, 'beam', settings={**_BEAM_SECTION, 'time_integration': scheme,
                                                   'time_step': _TIME_STEP}, features=[
            FeatureSpec('ends', 'fixed', ['x_lo', 'x_hi']),
            FeatureSpec('N', 'beam_probe', ['mid'], {'component': 'axial_force'})])
    steps = {'time_integration': 'quasi_static', 'time_step': _TIME_STEP}
    frame = PhysicsSpec('frame', 'frame', settings=steps, features=[
        FeatureSpec('member', 'member', ['line'], {**_FRAME_SECTION, 'n_elements': 2}),
        FeatureSpec('ends', 'fixed', ['a', 'b']), FeatureSpec('forces', 'member_forces')])
    y = 0.125 * _LENGTH
    return {
        'beam in time': _spec('beams heated in time', DomainSpec(size_x=_LENGTH, size_y=None), _LENGTH / _CELLS,
                              [heat(), beam('beam', 'quasi_static'), beam('ringing', 'newmark')],
                              [_point('mid', 0.5 * _LENGTH)],
                              [CouplingSpec(f'expansion_{name}', _COUPLING, 'heat', name)
                               for name in ('beam', 'ringing')], material, study),
        'frame in time': _spec('frame heated in time', DomainSpec(size_x=_LENGTH, size_y=0.5 * _LENGTH), 0.25 * _LENGTH,
                               [heat(), frame], [_point('a', 0.0, y), _point('b', _LENGTH, y), GeometrySpec(
                                   'line', 'line', {'x0': 0.0, 'y0': y, 'x1': _LENGTH, 'y1': y})],
                               [CouplingSpec('expansion', _COUPLING, 'heat', 'frame')], material, study)}


def _heat_specs():
    def heat():
        return PhysicsSpec('heat', 'heat', settings={'T0': _T0}, features=[
            FeatureSpec('hot', 'temperature', ['x_lo'], {'temperature': _T0 + _SPAN_K}),
            FeatureSpec('cold', 'temperature', ['x_hi'], {'temperature': _T0})])

    beam = PhysicsSpec('beam', 'beam', settings=dict(_BEAM_SECTION), features=[
        FeatureSpec('ends', 'fixed', ['x_lo', 'x_hi']),
        *(FeatureSpec(f'probe_{name}', 'beam_probe', ['mid'], {'component': name}) for name in ('u_x', 'axial_force'))])
    frame = PhysicsSpec('frame', 'frame', features=[
        FeatureSpec('member', 'member', ['line'], {**_FRAME_SECTION, 'n_elements': _CELLS // 2}),
        FeatureSpec('ends', 'fixed', ['a', 'b']), FeatureSpec('forces', 'member_forces'),
        FeatureSpec('probe_u_x', 'frame_probe', ['mid'], {'component': 'u_x'})])
    y = 1.5 * _LENGTH / _CELLS
    line = GeometrySpec('line', 'line', {'x0': 0.0, 'y0': y, 'x1': _LENGTH, 'y1': y})
    return {
        'beam': _spec('beam heated by a heat physics', DomainSpec(size_x=_LENGTH, size_y=None), _LENGTH / _CELLS,
                      [heat(), beam], [_point('mid', 0.5 * _LENGTH)],
                      [CouplingSpec('expansion', _COUPLING, 'heat', 'beam')], {'k': 40.0}),
        'frame': _spec('frame heated by a heat physics', DomainSpec(size_x=_LENGTH, size_y=0.5 * _LENGTH),
                       _LENGTH / _CELLS, [heat(), frame],
                       [_point('a', 0.0, y), _point('b', _LENGTH, y), _point('mid', 0.5 * _LENGTH, y), line],
                       [CouplingSpec('expansion', _COUPLING, 'heat', 'frame')], {'k': 40.0}), **_heating_specs()}


def _check_heating(errors, details, tolerances, results_by_name):
    from dataclasses import replace

    from ...model.validate import validate
    lagging = [_START_K + _STEP_K * step for step in range(_STEPS)]
    final = _START_K + _STEP_K * _STEPS
    beams, frame = results_by_name['beam in time'], results_by_name['frame in time']
    table = frame.result('frame', 'forces')
    force = -_YOUNGS * _AREA * _ALPHA
    for name, measured, expected in (
            ('beam in time', beams.result('beam', 'N')['values'], [*lagging[:-1], final]),
            ('newmark beam in time', beams.result('ringing', 'N')['values'], lagging),
            ('frame in time', [row[table['columns'].index('axial_force')] for row in table['rows']], None)):
        measured = np.asarray(measured, dtype=np.float64)
        expected = force * np.asarray(np.full(measured.size, final) if expected is None else expected)
        errors[name] = (float(np.max(np.abs(measured / expected - 1.0))) if measured.shape == expected.shape
                        else math.inf)
        details[name], tolerances[name] = (measured.tolist(), expected.tolist()), _HEAT_TOLERANCE
    # the modes of the unloaded beam leave the coupled temperature out: said so
    spec = replace(beams.spec, study=StudySpec(type=EIGENFREQUENCY_STUDY))
    warned = [issue.message for issue in validate(spec) if 'expansion_beam does not enter' in issue.message]
    errors['temperature without prestressed_modes'] = 0.0 if len(warned) == 1 else math.inf
    details['temperature without prestressed_modes'], tolerances['temperature without prestressed_modes'] = warned, 1.0


def _check_heat(results_by_name):
    errors, details, tolerances = {}, {}, {}
    axial, middle = -0.5 * _YOUNGS * _AREA * _ALPHA * _SPAN_K, _ALPHA * _SPAN_K * _LENGTH / 8.0
    beam, frame = results_by_name['beam'], results_by_name['frame']
    rows = frame.result('frame', 'forces')
    forces = [row[rows['columns'].index('axial_force')] for row in rows['rows']]
    for name, measured, expected in (
            ('beam N', last_value(beam, 'beam', 'probe_axial_force'), axial),
            ('beam u_x(L/2)', last_value(beam, 'beam', 'probe_u_x'), middle),
            ('frame N (min)', min(forces), axial), ('frame N (max)', max(forces), axial),
            ('frame u_x(L/2)', last_value(frame, 'frame', 'probe_u_x'), middle)):
        _compare(errors, details, tolerances, name, measured, expected, tolerance=_HEAT_TOLERANCE)
    _check_heating(errors, details, tolerances, results_by_name)
    return scaled_worst_result(errors, tolerances, values=details)


LINE_THERMAL_CASES = (
    SelfTestCase(
        name='line_thermal_loads',
        label='Beam and frame: temperature change and gradient over the section',
        description=('Closed forms of a heated cantilever beam (no force, free growth and curvature, also between the '
                     'nodes), a beam between clamps (N = -E A alpha dT, M = E I alpha dT/dy, support forces), a '
                     'propped cantilever with a pinned release (3/2 E I alpha dT/dy), an oblique space cantilever with '
                     'gradients along both section axes and a truss bar, within 2e-6. measured = error in tolerance '
                     'units, tolerance 1.'),
        specs=_load_specs, check=_check_loads),
    SelfTestCase(
        name='line_thermal_heat',
        label='Beam and frame heated by a heat physics',
        description=('heat_beam_thermal_strain: a linear temperature between two faces drives a beam and a plane frame '
                     'member clamped there: axial force -E A alpha S / 2 and the shift alpha S L / 8 of the middle, '
                     f'within {_HEAT_TOLERANCE:g}; in time, a uniform heating between clamps: the initial temperature '
                     'in the first step, the final one after a quasi_static run, no extra solve after a newmark run; '
                     'the warning of an eigenfrequency study without prestressed_modes. measured = error in tolerance '
                     'units, tolerance 1.'),
        specs=_heat_specs, check=_check_heat),
)
