"""Self-tests of the core_loss feature: the loss formulas on their own (the time-domain window of a sampled sine in 2D
and 3D directions against Steinmetz / iGSE / Bertotti, circular and elliptic fields against the phasor formulas), and
uniform-B samples of magnetic_fields_ac (tensor and triangles), magnetic_fields_ac_3d and magnetic_fields_transient_3d
(tetrahedra) whose <feature>_loss scalars must equal density x volume. Specs built fresh; registered by definition_ac
(CORE_LOSS_AC_CASES), definition_ac3d (CORE_LOSS_AC_3D_CASES) and definition_transient3d
(CORE_LOSS_TRANSIENT_3D_CASES)."""
import math

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_3d import _box

_MAGNETIC = 'magnetic'
_AC_TYPE = 'magnetic_fields_ac'         # = definition_ac.MAGNETIC_AC_TYPE_NAME (not imported)
_AC_3D_TYPE = 'magnetic_fields_ac_3d'   # = definition_ac3d.MAGNETIC_AC_3D_TYPE_NAME (not imported)
_TRANSIENT_3D_TYPE = 'magnetic_fields_transient_3d'   # = definition_transient3d.MAGNETIC_TRANSIENT_3D_TYPE_NAME
_EXCESS = 1.5                           # = core_loss.EXCESS_POWER

# one material per model: k_h [W/m^3], alpha, beta, k_c, k_e (W/m^3 at 1 Hz, 1 T)
_COEFFICIENTS = {'k_h': 150.0, 'alpha': 1.5, 'beta': 2.2, 'k_c': 0.5, 'k_e': 2.0}
_MODELS = ('steinmetz', 'igse', 'bertotti')


def _density(model, frequency, peak) -> float:
    """Closed-form sine density [W/m^3]: k_h f^alpha B^beta (+ k_c f^2 B^2 + k_e f^1.5 B^1.5 for bertotti)."""
    c = _COEFFICIENTS
    value = c['k_h'] * frequency ** c['alpha'] * peak ** c['beta']
    if model == 'bertotti':
        value += c['k_c'] * frequency ** 2 * peak ** 2 + c['k_e'] * frequency ** _EXCESS * peak ** _EXCESS
    return value


def _feature(name, model, selection, period=None):
    values = {'model': model, **_COEFFICIENTS}
    if model != 'bertotti':
        values.update(k_c=0.0, k_e=0.0)
    if period is not None:
        values['period'] = period
    return FeatureSpec(name, 'core_loss', [selection], values)


def _loss_value(feature):
    return DerivedValueSpec(f'P_{feature}', f'{_MAGNETIC}_{feature}_loss', [], GLOBAL_DERIVED_OPERATION)


def _derived(results, name):
    return float(results.summary()['derived'][name])   # float() also reads 'nan'


# ---- core_loss_formulas (no model run) ----
_FORMULA_FREQUENCY = 50.0     # Hz
_FORMULA_PEAK = 1.2           # T
_FORMULA_STEPS = 400          # samples per period
_FORMULA_ANGLE = 30.0         # deg, direction of the oblique linear sample (between two projection directions)
# 3D samples off the half-sphere grid (core_loss._sphere_directions): (1, 2, 2) / 3 between meridians and latitudes,
# and one 6 deg off +z (the pole's two perpendicular meridians)
_FORMULA_DIRECTIONS_3D = {'oblique_3d': (1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0),
                          'near_z': (0.1, 0.05, math.sqrt(1.0 - 0.1 ** 2 - 0.05 ** 2))}
_FORMULA_TOLERANCE = 1e-3     # midpoint sampling of |cos|^p (~(pi / N)^2) and the refined diameter (~1e-4)
# rotating fields: b / a and the orthonormal directions of the major and minor axis; the 3D major axis is a direction of
# the half-sphere grid. Sampling them: the chords shorten |dB/dt|^p by p (pi / N)^2 / 6 ~ 2e-5, the mean over the smooth
# |dB/dt|^p is exact to round-off, the refined diameter ~1e-4: _FORMULA_TOLERANCE holds
_COS, _SIN, _DIAGONAL = math.cos(math.radians(_FORMULA_ANGLE)), math.sin(math.radians(_FORMULA_ANGLE)), math.sqrt(0.5)
_FORMULA_ELLIPSES = {'circular': (1.0, (1.0, 0.0), (0.0, 1.0)), 'elliptic': (0.5, (_COS, _SIN), (-_SIN, _COS)),
                     'elliptic_3d': (0.5, (0.5, 0.5, _DIAGONAL), (-_DIAGONAL, _DIAGONAL, 0.0))}
_FACTOR_RATIOS = (0.0, 0.01, 0.1, 0.5, 1.0)   # b / a
_FACTOR_POWERS = (0.0, 1.0, 1.5, 2.5)
_FACTOR_TOLERANCE = 1e-4      # the lumped series tail of core_loss.ellipse_factor (~2e-5 at power 1, b / a ~ 0.01)


def _formula_window(samples):
    """(closed, TimeDomainCoreLoss, its CoreLossSet) of one window of one period of B = samples (steps + 1, components),
    the first the start: one item per loss model, unit weights."""
    import numpy as np

    from .core_loss import CoreLossParameters, CoreLossSet, TimeDomainCoreLoss
    count, steps = len(_MODELS), len(samples) - 1
    period = 1.0 / _FORMULA_FREQUENCY
    core = CoreLossSet(count, 'core_loss_formulas')
    for index, model in enumerate(_MODELS):
        core.add(model, np.arange(count) == index, CoreLossParameters(model, period=period, **_COEFFICIENTS))
    windows = TimeDomainCoreLoss(core, np.arange(count), components=samples.shape[1])
    previous = np.tile(samples[0], (count, 1))
    windows.reset(previous)
    closed = False
    for sample in samples[1:]:
        flux = np.tile(sample, (count, 1))
        closed = windows.accept(flux, previous, period / steps, np.ones(count))
        previous = flux
    return closed, windows, core


def _check_rotating_formulas(checks):
    """ellipse_factor against 2F1; each _FORMULA_ELLIPSES field of major axis _FORMULA_PEAK through harmonic_densities
    (1e-12: classical k_c f^2 (a^2 + b^2), steinmetz on the major axis, for the circular one also the igse and excess
    terms 1 / <|cos|^p> times the alternating ones) and its time samples through TimeDomainCoreLoss against it."""
    import numpy as np
    from scipy.special import hyp2f1

    from .core_loss import ellipse_factor, mean_abs_cos_power
    ratios = np.array(_FACTOR_RATIOS)
    factors = ellipse_factor(np.tile(ratios, (len(_FACTOR_POWERS), 1)), np.array(_FACTOR_POWERS))
    for power, row in zip(_FACTOR_POWERS, factors):
        for ratio, value in zip(ratios, row):
            expected = hyp2f1(-0.5 * power, 0.5, 1.0, 1.0 - ratio ** 2) / mean_abs_cos_power(power)
            checks.add_relative(f'factor_{power:g}_{ratio:g}', value, expected, _FACTOR_TOLERANCE)
    c, f, a = _COEFFICIENTS, _FORMULA_FREQUENCY, _FORMULA_PEAK
    alternating = _density('steinmetz', f, a)
    phase = 2.0 * math.pi * np.arange(_FORMULA_STEPS + 1) / _FORMULA_STEPS
    for label, (ratio, major, minor) in _FORMULA_ELLIPSES.items():
        major, minor = a * np.array(major), a * ratio * np.array(minor)
        closed, windows, core = _formula_window(np.outer(np.cos(phase), major) + np.outer(np.sin(phase), minor))
        checks.add(f'{label}_window_closed', closed)
        phasor = np.tile(major - 1j * minor, (len(_MODELS), 1))   # Re(B exp(j wt)) = major cos wt + minor sin wt
        hysteresis, classical, excess = core.harmonic_densities(windows.parameters, tuple(phasor.T), f)
        steinmetz, igse, bertotti = range(len(_MODELS))
        checks.add_relative(f'{label}_phasor_steinmetz', hysteresis[steinmetz], alternating, 1e-12)
        checks.add_relative(f'{label}_phasor_classical', classical[bertotti],
                            c['k_c'] * f ** 2 * a ** 2 * (1.0 + ratio ** 2), 1e-12)
        if ratio == 1.0:
            checks.add_relative(f'{label}_phasor_igse', hysteresis[igse],
                                alternating / mean_abs_cos_power(c['alpha']), 1e-12)
            checks.add_relative(f'{label}_phasor_excess', excess[bertotti],
                                c['k_e'] * (f * a) ** _EXCESS / mean_abs_cos_power(_EXCESS), 1e-12)
        for index, model in enumerate(_MODELS):
            for key, row, values in zip(('hysteresis', 'classical', 'excess'), windows.densities,
                                        (hysteresis, classical, excess)):
                if model == 'bertotti' or key == 'hysteresis':
                    checks.add_relative(f'{label}_{model}_{key}', row[index], values[index], _FORMULA_TOLERANCE)


def _check_formulas(results_by_name):
    """Phasor peak of a circular and an oblique linear phasor; a sampled sine along x and along _FORMULA_ANGLE (2
    components) and along _FORMULA_DIRECTIONS_3D (3 components) through TimeDomainCoreLoss (one window of one period,
    three regions steinmetz / igse / bertotti) against the closed form; rotating fields (_check_rotating_formulas)."""
    import numpy as np

    from .core_loss import peak_flux_density
    checks = SubChecks()
    circular = peak_flux_density((np.array([0.5 + 0.0j]), np.array([-0.5j])))
    checks.add_relative('peak_circular', float(circular[0]), 0.5, 1e-12)
    oblique = peak_flux_density((np.array([0.3 + 0.3j]), np.array([0.4 + 0.4j])))
    checks.add_relative('peak_linear', float(oblique[0]), 0.5 * math.sqrt(2.0), 1e-12)
    expected = {model: _density(model, _FORMULA_FREQUENCY, _FORMULA_PEAK) for model in _MODELS}
    directions = {'x': (1.0, 0.0), 'oblique': (_COS, _SIN), **_FORMULA_DIRECTIONS_3D}
    sine = _FORMULA_PEAK * np.sin(2.0 * math.pi * np.arange(_FORMULA_STEPS + 1) / _FORMULA_STEPS)
    for label, unit in directions.items():
        closed, windows, core = _formula_window(np.outer(sine, unit))
        checks.add(f'{label}_window_closed', closed)
        for index, model in enumerate(_MODELS):
            checks.add_relative(f'{label}_{model}', float(windows.total_density[index]), expected[model],
                                _FORMULA_TOLERANCE)
            checks.add_relative(f'{label}_{model}_total', core.regions[index].loss, expected[model],
                                _FORMULA_TOLERANCE)
    _check_rotating_formulas(checks)
    return checks.result(expected=expected)


# ---- magnetic_ac_core_loss (tensor and triangles) ----
_AC_SIZE = 1e-3                         # m, square window
_AC_CELL = 1e-4                         # m
_AC_FIELD = (0.3, 0.4)                  # T, external_field phasors (in phase: a linear field of peak 0.5 T)
_AC_PEAK = 0.5                          # T
_AC_FREQUENCY = 400.0                   # Hz
_AC_CORES = {'core_a': (2e-4, 2e-4, 4e-4, 8e-4), 'core_b': (6e-4, 2e-4, 8e-4, 8e-4)}   # m, x0 y0 x1 y1 on the grid
_AC_FEATURES = (('loss_bertotti', 'bertotti', 'core_a'), ('loss_steinmetz', 'steinmetz', 'core_b'))
_AC_TOLERANCE = 1e-6                    # air: the held external field is exact on both grids (solver round-off)


def _ac_spec(grid):
    """Air window in the external field, the two core rectangles with one core_loss feature each."""
    geometry = [GeometrySpec(name, 'rectangle', dict(zip(('x0', 'y0', 'x1', 'y1'), corners)))
                for name, corners in _AC_CORES.items()]
    features = [FeatureSpec('applied', 'external_field', ['all'], {'B_x': _AC_FIELD[0], 'B_y': _AC_FIELD[1]})]
    features += [_feature(name, model, region) for name, model, region in _AC_FEATURES]
    mesh = {'mesh': MeshSpec(mode='uniform', dx=_AC_CELL)} if grid == 'tensor' else {
        'meshes': [MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_AC_CELL)],
        'solver_defaults': SolverDefaultsSpec(backend='cpu')}
    return ModelSpec(
        title=f'Self-test: core loss of a uniform-field sample ({grid}, magnetic_fields_ac)',
        domain=DomainSpec(size_x=_AC_SIZE, size_y=_AC_SIZE), geometry=geometry,
        physics=[PhysicsSpec(_MAGNETIC, _AC_TYPE, settings={'frequency': _AC_FREQUENCY}, features=features)],
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[_loss_value(name) for name, _, _ in _AC_FEATURES], **mesh)


def _check_ac(results_by_name):
    """<feature>_loss [W/m] = closed-form density at B = 0.5 T, 400 Hz x the core area, both grids."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        for name, model, region in _AC_FEATURES:
            x0, y0, x1, y1 = _AC_CORES[region]
            expected = _density(model, _AC_FREQUENCY, _AC_PEAK) * (x1 - x0) * (y1 - y0)
            checks.add_relative(f'{run}_{name}', _derived(results, f'P_{name}'), expected, _AC_TOLERANCE)
    return checks.result()


# ---- magnetic_ac_3d_core_loss ----
_AC3_SIZE = 4e-3                        # m, cube
_AC3_CELL = 1e-3                        # m, Kuhn cubes
_AC3_FIELD = (0.3, 0.0, 0.4)            # T, external_field phasors (peak 0.5 T)
_AC3_CORES = {'core_a': ((1e-3, 1e-3, 1e-3), (2e-3, 3e-3, 3e-3)), 'core_b': ((2e-3, 1e-3, 1e-3), (3e-3, 3e-3, 3e-3))}
_AC3_TOLERANCE = 1e-3                   # the held external field through the gauge-regularised edge solve


def _ac_3d_spec():
    geometry = [_box(name, *corners) for name, corners in _AC3_CORES.items()]
    features = [FeatureSpec('applied', 'external_field', ['all'], dict(zip(('B_x', 'B_y', 'B_z'), _AC3_FIELD)))]
    features += [_feature(name, model, region) for name, model, region in _AC_FEATURES]
    return ModelSpec(
        title='Self-test: core loss of a uniform-field sample (magnetic_fields_ac_3d)',
        domain=DomainSpec(size_x=_AC3_SIZE, size_y=_AC3_SIZE, size_z=_AC3_SIZE), geometry=geometry,
        physics=[PhysicsSpec(_MAGNETIC, _AC_3D_TYPE, settings={'frequency': _AC_FREQUENCY}, features=features)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_AC3_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[_loss_value(name) for name, _, _ in _AC_FEATURES])


def _check_ac_3d(results_by_name):
    checks = SubChecks()
    results = results_by_name['run']
    for name, model, region in _AC_FEATURES:
        low, high = _AC3_CORES[region]
        volume = math.prod(b - a for a, b in zip(low, high))
        expected = _density(model, _AC_FREQUENCY, _AC_PEAK) * volume
        checks.add_relative(name, _derived(results, f'P_{name}'), expected, _AC3_TOLERANCE)
    return checks.result()


# ---- magnetic_transient_3d_core_loss ----
_TR3_CELL = 1e-3                        # m, Kuhn cubes
_TR3_SIZE = (3e-3, 1e-3, 1e-3)          # m: one cube per core along x
_TR3_FIELD = (0.5, 0.5, math.sqrt(0.5))   # T: external_field peak 1 T along (theta, phi) = (45, 45) deg, a grid
                                          # direction of the 3D projections with all three components
_TR3_PEAK = 1.0                         # T
_TR3_FREQUENCY = 50.0                   # Hz
_TR3_STEPS = 200                        # per period
_TR3_PERIODS = 2                        # the reported window [T, 2T]
_TR3_CORES = {'part_a': ((0.0, 0.0, 0.0), (1e-3, 1e-3, 1e-3)), 'part_b': ((1e-3, 0.0, 0.0), (2e-3, 1e-3, 1e-3)),
              'part_c': ((2e-3, 0.0, 0.0), (3e-3, 1e-3, 1e-3))}
_TR3_FEATURES = (('loss_steinmetz', 'steinmetz', 'part_a'), ('loss_igse', 'igse', 'part_b'),
                 ('loss_bertotti', 'bertotti', 'part_c'))
_TR3_TOLERANCE = 1e-3                   # sampled sine (~(pi / N)^2 in the iGSE / excess means); the held field ~1e-6


def _transient_3d_spec():
    """Air window in a sine external_field (uniform B(t), exact in the linear edge space), one cube per core_loss
    model, linear elements, backward Euler (no conductor: each step is static)."""
    period = 1.0 / _TR3_FREQUENCY
    geometry = [_box(name, *corners) for name, corners in _TR3_CORES.items()]
    features = [FeatureSpec('applied', 'external_field', ['all'],
                            {**dict(zip(('B_x', 'B_y', 'B_z'), _TR3_FIELD)), 'waveform': 'sine',
                             'frequency': _TR3_FREQUENCY})]
    features += [_feature(name, model, region, period) for name, model, region in _TR3_FEATURES]
    return ModelSpec(
        title='Self-test: core loss of a uniform sine field (magnetic_fields_transient_3d)',
        domain=DomainSpec(size_x=_TR3_SIZE[0], size_y=_TR3_SIZE[1], size_z=_TR3_SIZE[2]), geometry=geometry,
        physics=[PhysicsSpec(_MAGNETIC, _TRANSIENT_3D_TYPE, features=features,
                             settings={'time_step': period / _TR3_STEPS, 'discretization': 'linear',
                                       'time_scheme': 'backward_euler'})],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_TR3_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _TR3_PERIODS * period}),
        derived_values=[_loss_value(name) for name, _, _ in _TR3_FEATURES])


def _check_transient_3d(results_by_name):
    """Each <feature>_loss [W] of the latest closed window against the closed-form sine density at B = 1 T, 50 Hz x
    the cube volume."""
    checks = SubChecks()
    results = results_by_name['run']
    for name, model, region in _TR3_FEATURES:
        low, high = _TR3_CORES[region]
        volume = math.prod(b - a for a, b in zip(low, high))
        expected = _density(model, _TR3_FREQUENCY, _TR3_PEAK) * volume
        checks.add_relative(name, _derived(results, f'P_{name}'), expected, _TR3_TOLERANCE)
    return checks.result()


_COEFFICIENT_TEXT = ', '.join(f'{key} {value:g}' for key, value in _COEFFICIENTS.items())

CORE_LOSS_AC_CASES = (
    SelfTestCase(
        name='core_loss_formulas',
        label='Core loss: Steinmetz, iGSE and Bertotti formulas',
        description=('core_loss module, no model run (' + _COEFFICIENT_TEXT + '): the phasor peak (polarisation '
                     'ellipse major semi-axis) of a circular and a linear phasor (1e-12), and one window of a sine of '
                     f'{_FORMULA_PEAK:g} T at {_FORMULA_FREQUENCY:g} Hz sampled {_FORMULA_STEPS} times, in 2D along x '
                     f'and at {_FORMULA_ANGLE:g} deg (between two projection directions: the refined trajectory '
                     'diameter) and in 3D along (1, 2, 2) / 3 and 6 deg off z (off the half-sphere grid: the vertex '
                     'corrections along a meridian and a latitude, and at the pole along two meridians), through the '
                     'time-domain window: steinmetz, iGSE and Bertotti densities and region '
                     'totals against k_h f^alpha B^beta (+ k_c f^2 B^2 + k_e f^1.5 B^1.5), tolerance '
                     f'{_FORMULA_TOLERANCE:g} (the time-domain iGSE on a sine equals Steinmetz). Rotating fields: the '
                     'factor of an elliptic field against the hypergeometric function '
                     f'({_FACTOR_TOLERANCE:g}); a circular field and ellipses of axis ratio 0.5 in 2D and 3D, the '
                     'phasor densities against the closed forms (1e-12; circular: classical loss 2 times, excess loss '
                     '1.80 times the alternating one) and the sampled window against the phasor densities, tolerance '
                     f'{_FORMULA_TOLERANCE:g}.'),
        specs=no_runs, check=_check_formulas),
    SelfTestCase(
        name='magnetic_ac_core_loss',
        label='Magnetic fields AC: core loss of a uniform-field sample',
        description=(f'magnetic_fields_ac, air window {_AC_SIZE * 1e3:g} mm square in the external_field B = '
                     f'({_AC_FIELD[0]:g}, {_AC_FIELD[1]:g}) T (peak {_AC_PEAK:g} T) at {_AC_FREQUENCY:g} Hz, on the '
                     f'tensor grid and on triangles ({_AC_CELL * 1e3:g} mm), two core rectangles with a bertotti and '
                     f'a steinmetz core_loss ({_COEFFICIENT_TEXT}): each <feature>_loss [W/m] against the closed-form '
                     f'density x the core area, tolerance {_AC_TOLERANCE:g} (the uniform field is exact).'),
        specs=lambda: {'tensor': _ac_spec('tensor'), 'triangles': _ac_spec('triangles')}, check=_check_ac),
)

CORE_LOSS_AC_3D_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_core_loss',
        label='Magnetic fields AC 3D: core loss of a uniform-field sample',
        description=(f'magnetic_fields_ac_3d, air cube {_AC3_SIZE * 1e3:g} mm on {_AC3_CELL * 1e3:g} mm tetrahedra in '
                     f'the external_field B = {_AC3_FIELD} T (peak {_AC_PEAK:g} T) at {_AC_FREQUENCY:g} Hz, two core '
                     f'boxes with a bertotti and a steinmetz core_loss ({_COEFFICIENT_TEXT}): each <feature>_loss [W] '
                     f'against the closed-form density x the box volume, tolerance {_AC3_TOLERANCE:g}.'),
        specs=lambda: {'run': _ac_3d_spec()}, check=_check_ac_3d),
)

CORE_LOSS_TRANSIENT_3D_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_core_loss',
        label='Magnetic fields transient 3D: core loss of a uniform sine field',
        description=(f'magnetic_fields_transient_3d, air window {_TR3_SIZE[0] * 1e3:g} x {_TR3_SIZE[1] * 1e3:g} x '
                     f'{_TR3_SIZE[2] * 1e3:g} mm of {_TR3_CELL * 1e3:g} mm Kuhn tetrahedra (linear elements, backward '
                     f'Euler, no conductor) in the external_field B = {_TR3_PEAK:g} T (1/2, 1/2, 1/sqrt 2) sin(2 pi '
                     f'{_TR3_FREQUENCY:g} t), {_TR3_STEPS} steps per period, {_TR3_PERIODS} periods; one cube per '
                     f'core_loss model steinmetz / igse / bertotti ({_COEFFICIENT_TEXT}, period 1 / f): each '
                     '<feature>_loss [W] of the latest closed window against k_h f^alpha B^beta (+ k_c f^2 B^2 + k_e '
                     f'f^1.5 B^1.5) x the cube volume, tolerance {_TR3_TOLERANCE:g} (the 3D twin of '
                     'magnetic_transient_core_loss; B along a projection direction with all three components).'),
        specs=lambda: {'run': _transient_3d_spec()}, check=_check_transient_3d),
)
