"""Self-test of the breakdown_integral feature (physics/potential/breakdown.py over core.field_lines): the Townsend
ionisation integral and the streamer-inception voltage of a parallel-plate gap on a tensor mesh (Paschen's closed form),
of a coaxial gap with attachment on curved P2 triangles (closed-form K of alpha = A p exp(-B p r ln(b / a) / V) up to
the radius where alpha = eta) and of concentric spheres with attachment on curved axisymmetric P2 triangles (alpha =
A p exp(-c r^2) of E = V a b / ((b - a) r^2): an erf closed form); the plates driven by a cw waveform, read at half its
amplitude (the static inception voltage), and the plates with a dielectric barrier (tensor, triangles: the gas in front
of the barrier only); specs built fresh, no physics imports. Registered by definition.register."""
import math

from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import raises, scaled_worst_result, with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

ELECTROSTATICS_TYPE_NAME = 'electrostatics'   # = definition.ELECTROSTATICS_TYPE_NAME (definition imports this module)
_TORR = 101325.0 / 760.0
_MM = 1e-3
_OUTPUTS = ('k_max', 'margin', 'inception_voltage')
# plates (tensor, 1 mm cells): terminals spanning the window width (insulated x faces: uniform gap field), bottom 0 V on
# y 0..2 mm, top _PLATE_VOLTAGE on y 12..14 mm, gap d = 10 mm, air at 10 Torr: K(V) = A p d exp(-B p d / V) exactly
# (the cell-centre E of the gap is uniform), inception V = B p d / ln(A p d / K_crit) = 1740 V (Paschen's form);
# lines from the top plate's lower face end within 2 min_step of the bottom plate (relative length error ~2e-6)
_PLATE_CELL = 1.0 * _MM
_PLATE_WIDTH = 8.0 * _MM
_PLATE = 2.0 * _MM
_GAP = 10.0 * _MM
_PLATE_VOLTAGE = 1000.0
_PLATE_PRESSURE = 10.0 * _TORR
_PLATE_TOLERANCE = 1e-4          # relative; float32 E storage (K x B p d / V ~ 4 x its 1e-7), exact CG
# coax (curved P2 triangles, h = a / 10): inner r = a at _COAX_VOLTAGE, outer r = b at 0 V, air at 100 Torr with
# attachment eta = _ATTACHMENT p: E = V / (r ln(b / a)), K = (A p / c) (exp(-c a) - exp(-c r_e)) - eta (r_e - a),
# c = B p ln(b / a) / V, r_e = the radius where alpha = eta clipped to [a, b] (1.7 mm at 2 kV); inception ~3 kV.
# Error budget: the P2 gradient at the curved inner surface, O((h / a)^2) ~1e-3 in E, amplified ~5x in K
_COAX_CENTRE = 3.2 * _MM
_INNER = 1.0 * _MM               # a
_OUTER = 3.0 * _MM               # b
_COAX_ELEMENT = _INNER / 10.0
_COAX_VOLTAGE = 2000.0
_COAX_PRESSURE = 100.0 * _TORR
_ATTACHMENT = 0.375              # eta / p [1/(m Pa)]
_COAX_TOLERANCES = {'k_max': 2.5e-2, 'margin': 1e-2, 'inception_voltage': 1e-2}
# spheres (curved axisymmetric P2 triangles, h = a / 10): terminals on the inner sphere r <= a (_SPHERE_VOLTAGE) and on
# everything beyond r = b (0 V), centred on the window corner: the quarter r, z >= 0 of the meridian plane (z = 0
# insulating, the mid-plane symmetry), the coax's air and attachment. E = V a b / ((b - a) r^2), alpha = A p
# exp(-c r^2), c = B p (b - a) / (V a b): K = (A p / 2) sqrt(pi / c) (erf(sqrt(c) r_e) - erf(sqrt(c) a))
# - eta (r_e - a), r_e = sqrt(ln(A p / eta) / c) clipped to [a, b] (1.67 mm, K ~ 9.9 at 2 kV; inception ~2.65 kV, r_e
# 1.9 mm there).
# Error budget as the coax: the P2 gradient at the curved inner surface, K ~2x as sensitive as E near inception
_SPHERE_INNER = 1.0 * _MM        # a
_SPHERE_OUTER = 3.0 * _MM        # b
_SPHERE_WINDOW = 3.2 * _MM       # side of the (r, z) window
_SPHERE_ELEMENT = _SPHERE_INNER / 10.0
_SPHERE_VOLTAGE = 2000.0
_SPHERE_TOLERANCES = {'k_max': 2.5e-2, 'margin': 1e-2, 'inception_voltage': 1e-2}
# plates_driven: the top plate at _PLATE_VOLTAGE s(t), s the cw waveform (1 - exp(-t f / 3)) sin(2 pi f t), read at the
# end t = 2.25 / f of a time_dependent run: s = 1 - exp(-0.75) = 0.528 at a crest of the sine (ds / dt ~ 0). The
# inception voltage is the static one, the margin inception / (_PLATE_VOLTAGE s): multiplying the margin by the
# amplitude would give 1 / s = 1.9 x it. A quiet transient heat physics is the clock (electrostatics
# alone has no time step)
_DRIVE_FREQUENCY = 1e3           # Hz
_DRIVE_PERIODS = 2.25
_DRIVE_FACTOR = (1.0 - math.exp(-_DRIVE_PERIODS / 3.0)) * math.sin(2.0 * math.pi * _DRIVE_PERIODS)
_DRIVE_STEPS = 3
# barrier: a dielectric plate (eps_r, y 5..7 mm) in the gap of the plates: the gas field is V / (d - t + t / eps_r), the
# lines from the top plate end on the barrier, so K = A p g exp(-B p / E) with g = 5 mm (y 7..12 mm). Following them
# on would add the 3 mm gap below: 1.6 x K. E is uniform per layer: exact on tensor cells and P2 triangles
_BARRIER = (5.0 * _MM, 7.0 * _MM)
_BARRIER_EPS = 4.0
_TOLERANCES = {**{run: {name: _PLATE_TOLERANCE for name in _OUTPUTS}
                  for run in ('plates', 'plates_driven', 'barrier_tensor', 'barrier_triangles')},
               'coax': _COAX_TOLERANCES, 'spheres': _SPHERE_TOLERANCES}


def _derived():
    return [DerivedValueSpec(name, f'electrostatics_gap_{name}', [], 'expression') for name in _OUTPUTS]


def _plates_spec(grid=TENSOR_MESH, barrier=False, driven=False):
    """The plates on 1 mm cells / triangles; barrier: with the dielectric plate; driven: the top plate's voltage times
    the cw waveform in a time_dependent run ending at s = _DRIVE_FACTOR."""
    height = 2.0 * _PLATE + _GAP
    geometry = [GeometrySpec('bottom', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _PLATE_WIDTH, 'y1': _PLATE}),
                GeometrySpec('top', 'rectangle', {'x0': 0.0, 'y0': height - _PLATE, 'x1': _PLATE_WIDTH, 'y1': height})]
    top, materials, study, clock = {'voltage': _PLATE_VOLTAGE}, [], StudySpec(type=STATIONARY_STUDY), []
    if barrier:
        geometry.append(GeometrySpec('barrier', 'rectangle', {'x0': 0.0, 'y0': _BARRIER[0], 'x1': _PLATE_WIDTH,
                                                              'y1': _BARRIER[1]}))
        materials.append(MaterialSpec('dielectric', properties={'eps_dc': _BARRIER_EPS}, selection=['barrier']))
    if driven:
        top.update(waveform='cw', frequency=_DRIVE_FREQUENCY)
        duration = _DRIVE_PERIODS / _DRIVE_FREQUENCY
        study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration})
        materials.append(MaterialSpec('gas', properties={'eps_dc': 1.0, 'k': 1.0, 'rho': 1000.0, 'cp': 1000.0},
                                      selection=['all']))
        clock.append(PhysicsSpec('heat', 'heat', settings={'time_mode': 'transient',
                                                           'time_step': duration / _DRIVE_STEPS}))
    mesh = (MeshSpec(mode='uniform', dx=_PLATE_CELL) if grid == TENSOR_MESH
            else MeshSpec(name='triangles', kind=grid, mode='uniform', dx=_PLATE_CELL))
    spec = ModelSpec(
        title='Self-test: breakdown integral of a parallel-plate gap'
              + (' with a dielectric barrier' if barrier else '') + (', cw voltage' if driven else '') + f' ({grid})',
        domain=DomainSpec(size_x=_PLATE_WIDTH, size_y=height), geometry=geometry, materials=materials,
        physics=[PhysicsSpec('electrostatics', ELECTROSTATICS_TYPE_NAME, features=[
            FeatureSpec('bottom', 'terminal', ['bottom'], {'voltage': 0.0}),
            FeatureSpec('top', 'terminal', ['top'], top),
            FeatureSpec('gap', 'breakdown_integral', ['top'], {'n_lines': 4, 'pressure': _PLATE_PRESSURE})]), *clock],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study, derived_values=_derived())
    return with_exact_cg(spec) if grid == TENSOR_MESH else spec


def _coax_spec():
    centre = _COAX_CENTRE
    return ModelSpec(
        title='Self-test: breakdown integral of a coaxial gap with attachment (triangles)',
        domain=DomainSpec(size_x=2.0 * centre, size_y=2.0 * centre),
        geometry=[GeometrySpec('outer', 'circle', {'cx': centre, 'cy': centre, 'r': _OUTER}),
                  GeometrySpec('inner', 'circle', {'cx': centre, 'cy': centre, 'r': _INNER})],
        physics=[PhysicsSpec('electrostatics', ELECTROSTATICS_TYPE_NAME, features=[
            FeatureSpec('inner_electrode', 'voltage', ['inner'], {'voltage': _COAX_VOLTAGE}),
            FeatureSpec('outer_electrode', 'voltage', ['outer'], {'voltage': 0.0}),
            FeatureSpec('gap', 'breakdown_integral', ['inner'],
                        {'n_lines': 6, 'pressure': _COAX_PRESSURE, 'attachment': _ATTACHMENT})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_COAX_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=_derived())


def _spheres_spec():
    """Terminals 'inner' (r <= a) and 'outer' (the window beyond r = b), axisymmetric P2 triangles; the lines start on
    the inner sphere."""
    window = _SPHERE_WINDOW
    features = [FeatureSpec('inner_electrode', 'terminal', ['inner'], {'voltage': _SPHERE_VOLTAGE}),
                FeatureSpec('outer_electrode', 'terminal', ['outer'], {'voltage': 0.0}),
                FeatureSpec('gap', 'breakdown_integral', ['inner'],
                            {'n_lines': 6, 'pressure': _COAX_PRESSURE, 'attachment': _ATTACHMENT})]
    return ModelSpec(
        title='Self-test: breakdown integral of concentric spheres with attachment (axisymmetric triangles)',
        domain=DomainSpec(size_x=window, size_y=window),
        geometry=[GeometrySpec('inner', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': _SPHERE_INNER}),
                  GeometrySpec('frame', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': window, 'y1': window}),
                  GeometrySpec('bore', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': _SPHERE_OUTER}),
                  GeometrySpec('outer', 'difference', {'base': 'frame', 'subtract': ['bore']})],
        physics=[PhysicsSpec('electrostatics', ELECTROSTATICS_TYPE_NAME, settings={'geometry': 'axisymmetric'},
                             features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SPHERE_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=_derived())


def _inception(k_of_voltage, k_critical):
    """Voltage with k_of_voltage(V) = k_critical (log bisection over 1 V .. 1 MV; K rises with V)."""
    low, high = 0.0, math.log(1e6)
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if k_of_voltage(math.exp(middle)) >= k_critical else (middle, high)
    return math.exp(0.5 * (low + high))


def _expected(run):
    """{k_max, margin, inception_voltage} of the closed forms (module comments)."""
    from ...core.field_lines import AIR_TOWNSEND_A, AIR_TOWNSEND_B, MEEK_CRITICAL_K
    if run in ('plates', 'plates_driven') or run.startswith('barrier'):
        p, applied = _PLATE_PRESSURE, _PLATE_VOLTAGE * (_DRIVE_FACTOR if run == 'plates_driven' else 1.0)
        path = gap = _GAP   # gas path of a line; the gas gap of the same field per volt
        if run.startswith('barrier'):
            thickness = _BARRIER[1] - _BARRIER[0]
            path, gap = _PLATE + _GAP - _BARRIER[1], _GAP - thickness + thickness / _BARRIER_EPS

        def k_of(voltage):
            return AIR_TOWNSEND_A * p * path * math.exp(-AIR_TOWNSEND_B * p * gap / voltage)
    elif run == 'coax':
        p, applied = _COAX_PRESSURE, _COAX_VOLTAGE
        log_ratio = math.log(_OUTER / _INNER)
        alpha_scale, eta = AIR_TOWNSEND_A * p, _ATTACHMENT * p

        def k_of(voltage):
            c = AIR_TOWNSEND_B * p * log_ratio / voltage
            edge = min(max(math.log(alpha_scale / eta) / c, _INNER), _OUTER)
            return alpha_scale / c * (math.exp(-c * _INNER) - math.exp(-c * edge)) - eta * (edge - _INNER)
    else:
        p, applied = _COAX_PRESSURE, _SPHERE_VOLTAGE
        a, b = _SPHERE_INNER, _SPHERE_OUTER
        alpha_scale, eta = AIR_TOWNSEND_A * p, _ATTACHMENT * p
        alpha_edge = math.log(alpha_scale / eta) if alpha_scale > eta else 0.0   # c r_e^2 where alpha = eta

        def k_of(voltage):
            c = AIR_TOWNSEND_B * p * (b - a) / (voltage * a * b)
            root = math.sqrt(c)
            edge = min(max(math.sqrt(alpha_edge / c), a), b)
            return (0.5 * alpha_scale * math.sqrt(math.pi / c) * (math.erf(root * edge) - math.erf(root * a))
                    - eta * (edge - a))
    inception = _inception(k_of, MEEK_CRITICAL_K)
    return {'k_max': k_of(applied), 'margin': inception / applied, 'inception_voltage': inception}


def _check(results_by_name):
    """Each output against its closed form; error = the worst relative deviation over its tolerance (tolerance 1)."""
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        derived = results.summary()['derived']
        expected = _expected(run)
        for name in _OUTPUTS:
            measured = float(derived[name])
            errors[f'{run}_{name}'] = abs(measured / expected[name] - 1.0)
            tolerances[f'{run}_{name}'] = _TOLERANCES[run][name]
            details[f'{run}_{name}'] = {'measured': measured, 'expected': expected[name]}
    return scaled_worst_result(errors, tolerances, values=details)


def _check_waveform(results_by_name):
    """_check, and the reference voltage at a zero crossing of the drive (no run): refused, or with model_check
    'warning' one report over two readings and the spread of the declared amplitudes."""
    from types import SimpleNamespace
    from ...core.model_check import ModelCheck
    from .breakdown import BreakdownIntegral
    regions = [SimpleNamespace(voltage=_PLATE_VOLTAGE, waveform=object()), SimpleNamespace(voltage=0.0)]
    solver = SimpleNamespace(held_regions=regions, voltage=lambda region: 0.0)
    reports = []

    def reference(check):
        feature = SimpleNamespace(label='gap', values={'reference_voltage': 0.0},
                                  domain=SimpleNamespace(model_check=check))
        return BreakdownIntegral._reference_voltage(feature, solver)
    overridden = ModelCheck('warning', reports.append)
    passed = (raises(lambda: reference(ModelCheck())) and reference(overridden) == reference(overridden)
              == _PLATE_VOLTAGE and len(reports) == 1)
    record = _check(results_by_name)
    record['details'] = {**record['details'], 'zero_crossing': {'passed': passed, 'reports': reports}}
    if not passed:
        record['error'] = math.inf
    return record


BREAKDOWN_SELFTEST_CASES = (
    SelfTestCase(
        name='electrostatics_breakdown_integral', label='Electrostatics: breakdown (ionisation) integral',
        description=('breakdown_integral (field lines from the selected electrode, Townsend air alpha = A p exp(-B p / '
                     'E), A = 15 1/(cm Torr), B = 365 V/(cm Torr), k_critical ln(1e8)), cpu backend. plates: '
                     f'{_GAP / _MM:g} mm gap between terminals spanning a {_PLATE_WIDTH / _MM:g} mm window (uniform '
                     f'field), {_PLATE_CELL / _MM:g} mm tensor cells (float64 CG to 1e-12), 10 Torr, '
                     f'{_PLATE_VOLTAGE:g} V, 4 lines: K = A p d exp(-B p d / V) and the inception voltage B p d / '
                     f'ln(A p d / K_crit) (1740 V), tolerance {_PLATE_TOLERANCE:g} relative. coax: a = '
                     f'{_INNER / _MM:g} mm at {_COAX_VOLTAGE:g} V, b = {_OUTER / _MM:g} mm at 0 V, uniform P2 '
                     f'triangles h = a / 10 (curved), 100 Torr with attachment eta / p = {_ATTACHMENT:g} 1/(m Pa), '
                     '6 lines: K = (A p / c)(exp(-c a) - exp(-c r_e)) - eta (r_e - a), c = B p ln(b / a) / V, r_e '
                     'where alpha = eta (in [a, b]), inception voltage by bisection of that closed form; relative '
                     f'tolerances k_max {_COAX_TOLERANCES["k_max"]:g}, margin and inception voltage '
                     f'{_COAX_TOLERANCES["margin"]:g}. spheres: a = {_SPHERE_INNER / _MM:g} mm at '
                     f'{_SPHERE_VOLTAGE:g} V, b = {_SPHERE_OUTER / _MM:g} mm at 0 V (terminals), centred on the '
                     'corner of an axisymmetric (r, z) window (z = 0 insulating: the mid-plane symmetry), uniform P2 '
                     'triangles h = a / 10 (curved), the coax air and attachment, 6 lines from the inner sphere: E = V '
                     'a b / ((b - a) r^2), K = (A p / 2) sqrt(pi / c)(erf(sqrt(c) r_e) - erf(sqrt(c) a)) - eta (r_e - '
                     'a), c = B p (b - a) / (V a b), r_e where alpha = eta (in [a, b]), inception voltage by '
                     'bisection; '
                     f'relative tolerances k_max {_SPHERE_TOLERANCES["k_max"]:g}, margin and inception voltage '
                     f'{_SPHERE_TOLERANCES["margin"]:g}. error = the worst relative deviation over its tolerance.'),
        specs=lambda: {'plates': _plates_spec(), 'coax': _coax_spec(), 'spheres': _spheres_spec()},
        check=_check),
    SelfTestCase(
        name='electrostatics_breakdown_waveform', label='Electrostatics: inception voltage of a driven electrode',
        description=('breakdown_integral of the parallel-plate gap (10 mm of air at 10 Torr, 1 mm tensor cells, cpu) '
                     f'with the top plate at {_PLATE_VOLTAGE:g} V times the cw waveform of {_DRIVE_FREQUENCY:g} Hz, '
                     f'read at the end t = {_DRIVE_PERIODS:g} / f of a time_dependent run, where the waveform is '
                     f'{_DRIVE_FACTOR:.4f} (a crest inside its ramp; a quiet transient heat physics gives the time '
                     'step). reference_voltage 0 is the voltage of that instant, so the inception voltage is the '
                     'static B p d / ln(A p d / K_crit) (1740 V), the margin that over the instantaneous voltage and '
                     f'K = A p d exp(-B p d / V(t)); tolerance {_PLATE_TOLERANCE:g} relative. At a zero crossing (no '
                     "run) the reference voltage is refused; with model_check 'warning' it is the declared amplitude, "
                     'with one warning over two readings. error = the worst relative deviation over its tolerance (inf '
                     'when the zero-crossing check fails).'),
        specs=lambda: {'plates_driven': _plates_spec(driven=True)}, check=_check_waveform),
    SelfTestCase(
        name='electrostatics_breakdown_barrier', label='Electrostatics: ionisation in the gas beside a barrier',
        description=('breakdown_integral of the parallel-plate gap (10 mm, air at 10 Torr, '
                     f'{_PLATE_VOLTAGE:g} V, 1 mm tensor cells and P2 triangles, cpu) with a dielectric plate (eps_dc '
                     f'{_BARRIER_EPS:g}, 2 mm thick) 5 mm below the top plate: the gas field is E = V / (8 mm + 2 mm / '
                     'eps_dc), the lines from the top plate end on the barrier, K = A p g exp(-B p / E) over the '
                     'g = 5 mm of gas in front of it, inception voltage B p (8 mm + 2 mm / eps_dc) / ln(A p g / '
                     f'K_crit) (2.21 kV); tolerance {_PLATE_TOLERANCE:g} relative. error = the worst relative '
                     'deviation over its '
                     'tolerance.'),
        specs=lambda: {'barrier_tensor': _plates_spec(barrier=True),
                       'barrier_triangles': _plates_spec(TRIANGLE_MESH, barrier=True)}, check=_check),
)
