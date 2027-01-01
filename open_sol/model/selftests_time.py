"""CPU self-tests of the run-time estimate: the quick cpu machine profile (curves, interpolation,
round trip; never saved) and the recipes on a synthetic profile (pricing, count spans, study steps, sweeps, the
post-run time_check, an example of every physics and study type estimated
without a failing recipe)."""
import json
import math
from dataclasses import replace
from types import SimpleNamespace

from ..core.constants import TRIANGLE_MESH
from .schema import FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from .selftest_helpers import SubChecks
from .spec import (DomainSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, ParameterSpec, PhysicsSpec, StudySpec,
                   SweepSpec)

# synthetic profile: every curve linear, so a price is size x rate exactly (log-log interpolation of a line)
_SECONDS_PER_BYTE = 1e-9
_SECONDS_PER_FLOP = 1e-10
_SECONDS_PER_KERNEL_FLOP = {32: 1e-12, 64: 64e-12}   # synthetic arith_float32 / _float64 (a consumer GPU's 1/64)
_SECONDS_PER_UNKNOWN = 1e-7
_DEVICE_FACTOR_RATIO = 0.25               # synthetic cudss_factor_2d_device[_mixed] over the host refactorisation curve
_SCALARS = {'launch': 1e-6, 'sync': 1e-5, 'python_call': 1e-7}
_PRICE_RTOL = 1e-9
_SECONDS_PER_BESSEL_ARGUMENT = 1e-7       # synthetic 'bessel' curve: J0, J1, Y0 and Y1 at one argument
_EXPECTED_CURVES = ('fused', 'bessel', 'dot', 'spmv', 'gemm', 'host_gemm', 'gemm_single', 'host_stream', 'host_lu_2d',
                    'host_solve_2d', 'host_lu_2d_complex', 'host_solve_2d_complex', 'host_lu_3d', 'host_solve_3d',
                    'host_lu_3d_complex', 'host_solve_3d_complex',
                    'block_inverse_32', 'block_inverse_128', 'block_inverse_single_32', 'block_inverse_single_128',
                    'matrix_inverse', 'matrix_inverse_single', 'resonance_fit')
_BANDWIDTH_RANGE = (0.1e9, 1e12)          # B/s: a fused-kernel bandwidth outside it is a broken benchmark
# the checked profile run: largest array sizes x scale (quick: 0.1), sizes kept per direct-solver / fit curve (quick then
# drops the last), timing batch length [s]
_PROFILE_SCALE, _PROFILE_GRID_SIZES, _PROFILE_BATCH_SECONDS = 0.01, 3, 2e-3
_SIZE = (4e-6, 4e-6)                      # m
_DX = 50e-9                               # m
_DURATION = 1e-13                         # s: ~1000 Yee steps at dx 50 nm
_TRIANGLE_H = 0.5e-6                      # m: element size of the build-estimate triangle meshes (~150 triangles)


def _spec(physics_type, study):
    spec = ModelSpec(title='Self-test: run-time estimate', domain=DomainSpec(size_x=_SIZE[0], size_y=_SIZE[1]))
    spec.meshes = [MeshSpec(mode='uniform', dx=_DX)]
    spec.physics = [PhysicsSpec('p', physics_type)]
    spec.study = study
    return spec


def _synthetic_profile():
    from ..core.time_profile import MachineProfile

    def line(rate):
        return (1.0, rate), (1e15, rate * 1e15)
    curves = {name: line(_SECONDS_PER_BYTE) for name in ('fused', 'fused_numba', 'spmv', 'dot', 'transfer',
                                                         'host_stream')}
    curves.update({name: line(_SECONDS_PER_FLOP) for name in ('gemm', 'host_gemm', 'gemm_single')})
    curves['bessel'] = line(_SECONDS_PER_BESSEL_ARGUMENT)
    for suffix in ('', '_single'):   # dense inverses at 8 b^3 flops per matrix: batched over the batch, single over b
        for block in (32, 128):
            curves[f'block_inverse{suffix}_{block}'] = line(_SECONDS_PER_FLOP * 8.0 * block ** 3)
        curves[f'matrix_inverse{suffix}'] = tuple((float(block), _SECONDS_PER_FLOP * 8.0 * block ** 3)
                                                  for block in (128, 512))
    curves.update({f'arith_float{bits}': line(rate) for bits, rate in _SECONDS_PER_KERNEL_FLOP.items()})
    for dimensions in (2, 3):
        for kind in ('lu', 'solve'):
            curves[f'host_{kind}_{dimensions}d'] = line(_SECONDS_PER_UNKNOWN)
    for name in ('cudss_plan_2d', 'cudss_factor_2d', 'cudss_factor_2d_mixed', 'cudss_solve_2d', 'cudss_solve_2d_mixed'):
        curves[name] = line(_SECONDS_PER_UNKNOWN)
    for name in ('cudss_factor_2d_device', 'cudss_factor_2d_device_mixed'):
        curves[name] = line(_DEVICE_FACTOR_RATIO * _SECONDS_PER_UNKNOWN)
    return MachineProfile('cpu', 'synthetic', '2026-01-01', '', {}, curves, dict(_SCALARS))


def _cudss_2d_checks(add, te, profile):
    """A 2D cuDSS SolverWork (sparse_direct 'linear', arpack 'eigen') prices finite, fully, and grows with n; with
    device_values its factorisations take the device curve (the host one on a profile without it)."""
    from ..core.time_profile import MachineProfile
    from ..solvers import arpack_shift_invert, direct_estimates, sparse_direct

    def priced(module, values, role, unknowns):
        work = te.SolverWork('p', role, unknowns=unknowns, nnz=12.0 * unknowns, value_bytes=16, dimensions=2,
                             solves=3.0, factorizations=3.0, eigenpairs=6, factor_scale=3.0, solve_scale=3.0)
        return module.time_estimate(values, work).priced(profile, 'gpu')

    for back_end in sparse_direct.CUDSS_BACK_ENDS:
        for module, values, role in ((direct_estimates, {'back_end': back_end}, 'linear'),
                                     (arpack_shift_invert, {'factorization': back_end}, 'eigen')):
            small, large = priced(module, values, role, 1e4), priced(module, values, role, 1e5)
            add(f'cudss_2d_{role}_{back_end}', not small.not_estimated and not large.not_estimated
                and _priced_well(small) and _priced_well(large) and small.items
                and 0.0 < small.seconds_guess < large.seconds_guess,
                {'small': [te.item_text(item) for item in small.items], 'large_seconds': large.seconds_guess,
                 'not_estimated': list(small.not_estimated)})

    def factor_seconds(back_end, device_values, priced_on):
        work = te.SolverWork('p', 'linear', unknowns=1e5, nnz=1.2e6, value_bytes=16, dimensions=2, solves=3.0,
                             factorizations=3.0, device_values=device_values)
        estimate = direct_estimates.time_estimate({'back_end': back_end}, work).priced(priced_on, 'gpu')
        return next(item.seconds_per_unit for item in estimate.items if item.label == 'cuDSS factorisations')
    without_device = MachineProfile(profile.backend, profile.device, profile.date, profile.code_hash, profile.versions,
                                    {name: points for name, points in profile.curves.items() if '_device' not in name},
                                    dict(profile.scalars))
    for back_end in sparse_direct.CUDSS_BACK_ENDS:   # device_values: the device curve, the host one when absent
        host, device = factor_seconds(back_end, False, profile), factor_seconds(back_end, True, profile)
        fallback = factor_seconds(back_end, True, without_device)
        add(f'cudss_2d_device_values_{back_end}', math.isclose(device, _DEVICE_FACTOR_RATIO * host, rel_tol=1e-9)
            and math.isclose(fallback, host, rel_tol=1e-9), [host, device, fallback])


def _arithmetic_checks(add, te, profile, bandwidth_seconds):
    """Elementwise flops: the gpu takes the slower of bytes and arithmetic (float64 at its own curve), the cpu and a
    profile without the arith curves price the bytes only."""
    from ..core.time_profile import MachineProfile

    def priced(flops, flop_bytes, on=profile, backend='gpu'):
        return te.price(te.Elementwise(3e6, 1e6, launches=4, flops=flops, flop_bytes=flop_bytes), on, backend)
    light, heavy = priced(1e6, 4), priced(1e9, 8)
    without = MachineProfile(profile.backend, profile.device, profile.date, profile.code_hash, profile.versions,
                             {name: points for name, points in profile.curves.items() if not name.startswith('arith_')},
                             dict(profile.scalars))
    add('price_elementwise_arithmetic', math.isclose(light, bandwidth_seconds, rel_tol=_PRICE_RTOL)
        and math.isclose(heavy, 1e9 * _SECONDS_PER_KERNEL_FLOP[64], rel_tol=_PRICE_RTOL)
        and math.isclose(priced(1e9, 8, backend='cpu'), bandwidth_seconds, rel_tol=_PRICE_RTOL)
        and math.isclose(priced(1e9, 8, on=without), bandwidth_seconds, rel_tol=_PRICE_RTOL),
        [light, heavy, bandwidth_seconds])


def _boundary_element_checks(add, te, registry, profile):
    """pressure_acoustics_bem around a disc (3 frequencies): the field item counts 1 frequency with snapshots 'last' /
    'none', 3 with 'all'; the Bessel arguments of a solve follow the panels of the disc's bounding box on the size-based
    mesh, and on the built mesh the panels the solver makes (bem2d.outline_panels); Bessel ops price linearly."""
    import numpy as np

    from ..physics.acoustics.bem2d import FAR_POINTS, NEAR_FACTOR, NEAR_POINTS, NEAR_SUBPANELS, outline_panels
    from . import meshing
    from .spec import FeatureSpec
    from .time_estimate import estimate_time
    panels_per_edge, radius = 2, 0.8e-6
    bessel = te.price(te.BesselFunctions(6e6, launches=3), profile, 'cpu')
    add('price_bessel', math.isclose(bessel, 6e6 * _SECONDS_PER_BESSEL_ARGUMENT, rel_tol=_PRICE_RTOL), bessel)
    spec = _spec('pressure_acoustics_bem', StudySpec(type=FREQUENCY_RESPONSE_STUDY,
                                                     settings={'frequencies': [1e6, 2e6, 3e6]}))
    spec.solver_defaults.backend = 'cpu'
    spec.meshes = [MeshSpec(kind=TRIANGLE_MESH, mode='uniform', dx=_TRIANGLE_H)]
    spec.geometry = [GeometrySpec('disc', 'circle', {'cx': 2e-6, 'cy': 2e-6, 'r': radius})]
    spec.physics[0].settings = {'panels_per_edge': panels_per_edge}
    spec.physics[0].features = [FeatureSpec('body', 'vibrating_body', ['disc'], {'normal_velocity': 1e-3})]

    def items(snapshots, meshes=None):
        model = spec.copy()
        model.study.settings['snapshots'] = snapshots
        estimate, _ = estimate_time(model, {}, registry, mesh_estimate=meshes, profile=profile, per_run=True)
        solves = [item for item in estimate.items if item.counter[-1:] == ('frequency_solves',)]
        fields = [item for item in estimate.items if item.counter[-1:] == ('field_evaluations',)]
        return estimate, solves, fields

    def bessel_arguments(item):
        return sum(op.arguments for op in item.ops if isinstance(op, te.BesselFunctions))

    def matrix_arguments(panels):
        return panels * (panels * FAR_POINTS + 2.0 * NEAR_FACTOR * NEAR_SUBPANELS * NEAR_POINTS)
    counts = {}
    for snapshots in ('all', 'last', 'none'):
        estimate, solves, fields = items(snapshots)
        counts[snapshots] = [item.count for item in solves + fields]
    add('bem_field_count', counts == {'all': [3.0, 3.0], 'last': [3.0, 1.0], 'none': [3.0, 1.0]}
        and _priced_well(estimate), counts)
    mesh_name = spec.meshes[0].name
    sized = meshing.estimate_mesh(spec, {}, registry)
    sized_panels = panels_per_edge * 8.0 * radius / sized.dx_min
    sized_arguments = bessel_arguments(items('last', {mesh_name: sized})[1][0])
    mesh, _ = meshing.element_mesh(spec, {}, registry)
    built = meshing.with_built_counts(sized, meshing.built_mesh_counts(mesh, meshing.resolve_geometry(spec, {})))
    body_kind = np.where(mesh.region == mesh.region_names.index('disc'), 0, -1)
    solver_panels = outline_panels(mesh, body_kind, np.zeros(mesh.n_elements), panels_per_edge, geometry_order=2).count
    built_arguments = bessel_arguments(items('last', {mesh_name: built})[1][0])
    add('bem_panels', math.isclose(sized_arguments, matrix_arguments(sized_panels), rel_tol=_PRICE_RTOL)
        and math.isclose(built_arguments, matrix_arguments(solver_panels), rel_tol=_PRICE_RTOL),
        {'sized': [sized_arguments, sized_panels], 'built': [built_arguments, solver_panels]})


def _priced_well(estimate):
    """Every item priced finite and >= 0, low <= guess <= high."""
    return (all(item.seconds_per_unit is not None and math.isfinite(item.seconds_per_unit)
                and item.seconds_per_unit >= 0.0 for item in estimate.items)
            and 0.0 <= estimate.seconds_low <= estimate.seconds_guess <= estimate.seconds_high
            and math.isfinite(estimate.seconds_high))


def _short_quick_profile():
    """run_profile('cpu', quick=True, save=False) with the benchmark sizes and timing batches cut (_PROFILE_*; the module
    values put back): every curve and code path, two or more points each, timings too short to price with."""
    from unittest import mock

    from ..core import resonance, time_profile
    best_seconds = time_profile._best_seconds

    def short_best_seconds(run, synchronize, repeats=5, minimum_seconds=0.02):
        return best_seconds(run, synchronize, min(repeats, 2), min(minimum_seconds, _PROFILE_BATCH_SECONDS))

    def smallest(grids):   # quick drops the last size
        return tuple((dimensions, axes[:_PROFILE_GRID_SIZES], dtype, suffix) for dimensions, axes, dtype, suffix in grids)
    with mock.patch.multiple(time_profile, _best_seconds=short_best_seconds, QUICK_SCALE=_PROFILE_SCALE,
                             SUPERLU_GRIDS=smallest(time_profile.SUPERLU_GRIDS),
                             HOST_DIRECT_GRIDS=smallest(time_profile.HOST_DIRECT_GRIDS)), \
            mock.patch.object(resonance, 'FIT_BENCHMARK_SAMPLES', resonance.FIT_BENCHMARK_SAMPLES[:_PROFILE_GRID_SIZES]):
        return time_profile.run_profile('cpu', quick=True, save=False)


def _check_quick_profile(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    import json

    from ..core.time_profile import profile_from_dict, profile_text
    from .schema import get_registry
    from .time_estimate import estimate_time

    checks = SubChecks()
    add = checks.add
    profile = _short_quick_profile()
    missing = [name for name in _EXPECTED_CURVES if name not in profile.curves]
    add('curves_present', not missing, {'missing': missing, 'curves': sorted(profile.curves)})
    bad_curves = {}
    for name, points in profile.curves.items():
        sizes, seconds = [size for size, _ in points], [value for _, value in points]
        if (len(points) < 2 or any(high <= low for low, high in zip(sizes, sizes[1:]))
                or any(high < low for low, high in zip(seconds, seconds[1:]))
                or not all(math.isfinite(value) and value > 0.0 for value in seconds)):
            bad_curves[name] = [list(point) for point in points]
    add('curves_monotone', not bad_curves, bad_curves)
    add('scalars', profile.scalar('launch') > 0.0 and profile.scalar('python_call') > 0.0
        and profile.scalar('sync') == 0.0, dict(profile.scalars))

    points = profile.curves['fused']
    at_points = [profile.seconds('fused', size) for size, _ in points]
    (size_low, seconds_low), (size_high, seconds_high) = points[0], points[1]
    middle = profile.seconds('fused', math.sqrt(size_low * size_high))
    last_size, last_seconds = points[-1]
    beyond = profile.seconds('fused', 10.0 * last_size)
    add('interpolation', all(math.isclose(value, stored, rel_tol=1e-12) for value, (_, stored) in zip(at_points, points))
        and seconds_low <= middle <= seconds_high and beyond >= 10.0 * last_seconds * (1.0 - 1e-12)
        and profile.seconds('fused', 0.5 * size_low) == seconds_low,
        {'middle': middle, 'beyond': beyond, 'last': [last_size, last_seconds]})
    bandwidth = last_size / last_seconds
    add('fused_bandwidth', _BANDWIDTH_RANGE[0] <= bandwidth <= _BANDWIDTH_RANGE[1], bandwidth)
    add('dict_round_trip', profile_from_dict(json.loads(json.dumps(profile.as_dict()))) == profile)
    add('profile_text', profile.key in profile_text(profile), profile_text(profile))

    spec = _spec('heat', StudySpec(type=STATIONARY_STUDY))
    spec.solver_defaults.backend = 'cpu'
    estimate, message = estimate_time(spec, {}, get_registry(), profile=profile)
    add('heat_priced', estimate is not None and not estimate.not_estimated and _priced_well(estimate)
        and estimate.seconds_guess > 0.0,
        message or {'seconds_guess': estimate.seconds_guess, 'not_estimated': list(estimate.not_estimated)})
    return checks.result()


def _pardiso_price_checks(add, te, profile, superlu_lu) -> None:
    """PARDISO ops: SuperLU's curves on a profile without pardiso curves; with them (synthetic analysis 4x, refactor 1x,
    solve 1x the unknowns rate) analysis_share x analysis + the rest x refactor, and the solve curve."""
    no_curves = te.price(te.HostLU(1e4, library='pardiso', analysis_share=0.25), profile, 'cpu')
    add('price_pardiso_without_curves_is_superlu', math.isclose(no_curves, superlu_lu, rel_tol=_PRICE_RTOL),
        [no_curves, superlu_lu])
    curves = dict(profile.curves)
    for dimensions in (2, 3):
        for kind, ratio in (('analysis', 4.0), ('refactor', 1.0), ('solve', 1.0)):
            curves[f'pardiso_{kind}_{dimensions}d'] = ((1.0, ratio * _SECONDS_PER_UNKNOWN),
                                                       (1e15, ratio * _SECONDS_PER_UNKNOWN * 1e15))
    with_curves = replace(profile, curves=curves)
    lu = te.price(te.HostLU(1e4, library='pardiso', analysis_share=0.25), with_curves, 'cpu')
    expected = (0.25 * 4.0 + 0.75) * 1e4 * _SECONDS_PER_UNKNOWN
    solve = te.price(te.HostSolve(1e4, complex=True, rhs=3, library='pardiso'), with_curves, 'cpu')
    expected_solve = te.COMPLEX_LU_FACTOR * 3 * 1e4 * _SECONDS_PER_UNKNOWN   # no complex curve: the real one x 4
    add('price_pardiso_curves', math.isclose(lu, expected, rel_tol=_PRICE_RTOL)
        and math.isclose(solve, expected_solve, rel_tol=_PRICE_RTOL), [lu, expected, solve, expected_solve])


def _extrapolation_checks(add, te, profile) -> None:
    """Host direct curves beyond their last point: a n + b n^2 (3D, core.time_profile) continued exactly from
    two points on it, and a last point measured twice too long stays twice too long (the slope of the last segment
    would grow with the size). A guessed mesh is named in the caveat and widens the band."""
    def law(size):
        return 1e-6 * size + 1e-9 * size ** 2
    sizes, far = (1e3, 3e3), 1e5

    def priced(factor):
        points = (sizes[0], law(sizes[0])), (sizes[1], factor * law(sizes[1]))
        return replace(profile, curves={**profile.curves, 'host_lu_3d': points}).seconds('host_lu_3d', far)
    exact, noisy = priced(1.0), priced(2.0)
    add('host_direct_extrapolation', math.isclose(exact, law(far), rel_tol=1e-9)
        and exact < noisy <= 2.001 * law(sizes[1]) * (far / sizes[1]) ** 2, [exact, law(far), noisy])
    built = te.TimeEstimate((te.TimeItem('a', 'factorisation', 1.0, seconds_per_unit=1.0),),
                            profile={'key': 'k', 'date': '2026-01-01'})
    guessed = replace(built, guessed_meshes=('m',))
    add('guessed_mesh_named', "mesh 'm' is not built yet" in guessed.text() and 'not built' not in built.text()
        and guessed.price_band > built.price_band and guessed.seconds_guess == built.seconds_guess,
        [built.text(), guessed.text()])


def _check_recipes(results_by_name):
    """Every sub-check pass / fail; tolerance 0."""
    from ..api.check_report import _time_report
    from ..core import time_estimate as te
    from .expressions import evaluate_parameters
    from .schema import get_registry
    from .time_estimate import estimate_overheads, estimate_time, fixed_point_physics

    registry = get_registry()
    profile = _synthetic_profile()
    checks = SubChecks()
    add = checks.add

    fused = te.price(te.Elementwise(3e6, 1e6, launches=4), profile, 'gpu')
    add('price_elementwise', math.isclose(fused, 4 * 1e6 * _SECONDS_PER_BYTE, rel_tol=_PRICE_RTOL), fused)
    _arithmetic_checks(add, te, profile, fused)
    real = te.price(te.HostLU(1e4), profile, 'gpu')
    complex_lu = te.price(te.HostLU(1e4, complex=True), profile, 'gpu')
    add('price_complex_lu', math.isclose(complex_lu, te.COMPLEX_LU_FACTOR * real, rel_tol=_PRICE_RTOL),
        [real, complex_lu])
    _pardiso_price_checks(add, te, profile, real)
    _extrapolation_checks(add, te, profile)
    add('price_sync_cpu', te.price(te.Sync(3), profile, 'cpu') == 0.0
        and math.isclose(te.price(te.Sync(3), profile, 'gpu'), 3 * _SCALARS['sync'], rel_tol=_PRICE_RTOL))
    guess = te.TimeItem('g', 'iteration', 10.0, 'guess', limit=20.0).counts()
    bounded = te.TimeItem('b', 'iteration', 10.0, 'bounded').counts()
    add('count_spans', guess == (10.0 / te.GUESS_RANGE, 10.0, 20.0) and bounded == (10.0 / te.GUESS_RANGE, 10.0, 10.0),
        [guess, bounded])

    _time_check_checks(add, te)
    _cudss_2d_checks(add, te, profile)
    _boundary_element_checks(add, te, registry, profile)

    heat = _spec('heat', StudySpec(type=STATIONARY_STUDY))
    estimate, message = estimate_time(heat, {}, registry, profile=profile)
    add('heat_stationary', estimate is not None and not estimate.not_estimated and _priced_well(estimate)
        and any(item.label.startswith("physics 'p'") for item in estimate.items),
        message or [te.item_text(item) for item in estimate.items])
    band = {quick: estimate_time(heat, {}, registry, profile=replace(profile, quick=quick))[0]
            for quick in (False, True)}
    add('price_band', all(one.price_band == expected
                          and all(math.isclose(seconds, factor * sum(one.item_seconds(item, which) for item in one.items),
                                               rel_tol=_PRICE_RTOL)
                                  for seconds, which, factor in ((one.seconds_low, 0, 1.0 / expected),
                                                                 (one.seconds_high, 2, expected)))
                          for one, expected in ((band[False], te.PRICE_BAND), (band[True], te.ROUGH_PRICE_BAND))),
        {quick: (one.price_band, one.seconds_low, one.seconds_guess, one.seconds_high) for quick, one in band.items()})
    whole = estimate_time(heat, {}, registry, profile=profile)[0]
    limited = {}
    for name, limit in (('over', 1.5 * whole.seconds_guess), ('probably', 0.9 * whole.seconds_guess),
                        ('surely', 0.9 * whole.seconds_low)):
        source = SimpleNamespace(study_time=lambda: SimpleNamespace(error=None, estimate=whole, message=''),
                                 study_overheads=lambda: ({}, None))
        issue = _time_report(source, limit)[1]
        limited[name] = (issue.level, 'probably takes longer than' in issue.message, 'even the shortest' in issue.message)
    add('max_wall_time_warning', limited == {'over': ('info', False, False), 'probably': ('warning', True, False),
                                             'surely': ('warning', False, True)}, limited)
    # k(T): the stationary study loops on the state-dependent material (no coupling), a guessed fixed point
    nonlinear = heat.copy()
    nonlinear.materials = [MaterialSpec('m', properties={'k': '1 + p_T/300'})]
    loops = sorted(fixed_point_physics(nonlinear, registry))
    solves, _ = estimate_time(nonlinear, {}, registry, profile=profile)
    rhs = [item for item in (solves.items if solves is not None else ()) if 'right-hand side' in item.label]
    add('material_fixed_point', loops == ['p'] and not fixed_point_physics(heat, registry)
        and len(rhs) == 1 and rhs[0].count_kind == 'guess' and rhs[0].count > 1.0,
        {'loops': loops, 'rhs': [te.item_text(item) for item in rhs]})
    swept = heat.copy()
    swept.parameters = [ParameterSpec('power', 1.0)]
    swept.study.sweep = SweepSpec('power', [1.0, 2.0, 3.0])
    whole, _ = estimate_time(swept, {}, registry, profile=profile)
    one, _ = estimate_time(swept, {}, registry, profile=profile, per_run=True)
    add('sweep_runs', whole is not None and one is not None
        and math.isclose(whole.seconds_guess, 3.0 * one.seconds_guess, rel_tol=_PRICE_RTOL)
        and not any(item.counter for item in whole.items),
        None if whole is None or one is None else [whole.seconds_guess, one.seconds_guess])
    # a swept mesh size: every value priced on its own mesh (the sum of the two fixed-dx runs)
    mesh_swept = heat.copy()
    mesh_swept.parameters = [ParameterSpec('dx_cell', _DX)]
    mesh_swept.meshes[0].dx = 'dx_cell'
    mesh_swept.study.sweep = SweepSpec('dx_cell', [_DX, 0.5 * _DX])
    fine = heat.copy()
    fine.meshes[0].dx = 0.5 * _DX
    mesh_whole, _ = estimate_time(mesh_swept, {}, registry, profile=profile)
    fine_one, _ = estimate_time(fine, {}, registry, profile=profile)
    add('sweep_runs_own_mesh', mesh_whole is not None and fine_one is not None and estimate is not None
        and math.isclose(mesh_whole.seconds_guess, estimate.seconds_guess + fine_one.seconds_guess,
                         rel_tol=1e-6),
        None if mesh_whole is None or fine_one is None or estimate is None
        else [mesh_whole.seconds_guess, estimate.seconds_guess, fine_one.seconds_guess])
    single, sweep_overheads = (estimate_overheads(spec, {}, registry, profile=profile) for spec in (heat, swept))
    add('overheads', set(single) == {'build', 'output'} and _priced_well(single['build'])
        and _priced_well(single['output']) and single['build'].seconds_guess > 0.0
        and math.isclose(sweep_overheads['build'].seconds_guess, 3.0 * single['build'].seconds_guess,
                         rel_tol=_PRICE_RTOL)
        and math.isclose(sweep_overheads['output'].seconds_guess, single['output'].seconds_guess, rel_tol=_PRICE_RTOL),
        {name: [te.item_text(item) for item in part.items] for name, part in single.items()})

    fdtd = _spec('em_fdtd_ez', StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _DURATION}))
    estimate, message = estimate_time(fdtd, {}, registry, profile=profile)
    steps = [item for item in (estimate.items if estimate is not None else ()) if item.unit == 'step']
    expected_steps = round(_DURATION / estimate.dt_limit) if estimate is not None else None
    add('fdtd_steps', len(steps) == 1 and steps[0].count == expected_steps and steps[0].count_kind == 'exact'
        and steps[0].counter == ('ticks',) and _priced_well(estimate),
        message or {'steps': [te.item_text(item) for item in steps], 'expected': expected_steps})
    _resonance_fit_checks(add, te, fdtd, registry, profile)

    failures, unestimated = {}, {}
    examples = _example_of_every_type()
    for name, spec in examples.items():
        try:
            estimate, message = estimate_time(spec, evaluate_parameters(spec.parameters, errors={}), registry,
                                              profile=profile)
        except Exception as exc:   # a crashing estimate is this model's failure, not a selftest crash
            failures[name] = f'{type(exc).__name__}: {exc}'
            continue
        if estimate is None:
            failures[name] = message
            continue
        failed = [label for label in estimate.not_estimated if 'recipe failed' in label]
        if failed or not _priced_well(estimate):
            failures[name] = failed or [te.item_text(item) for item in estimate.items]
        if estimate.not_estimated:
            unestimated[name] = list(estimate.not_estimated)
    add('examples_estimated', bool(examples) and not failures, failures or len(examples))
    checks['examples_not_estimated'] = {'passed': True, 'value': unestimated}   # recorded, never failing
    return checks.result()


def _example_of_every_type() -> dict:
    """{name: ModelSpec} of the examples, in name order, that have a physics or study type none before has."""
    from ..app_state.examples import model_files
    from ..io.model_io import load_model
    seen, found = set(), {}
    for path in model_files():
        model = json.loads(path.read_text(encoding='utf-8'))
        types = {('study', model['study']['type']), *(('physics', item['type']) for item in model['physics'])}
        if not types <= seen:
            seen |= types
            found[f'{path.parent.name}/{path.stem}'] = load_model(path)
    return found


def _resonance_fit_checks(add, te, fdtd, registry, profile):
    """A resonance_monitor swept over two values: the output overhead holds one fit item per value whose flops are
    core.resonance.analysis_flops at the decimated samples of its band over the duration (band 1-2 um, 0.1 ps: 60);
    a ResonanceFit prices on the 'resonance_fit' curve x its channel ratio, on host_gemm without that curve."""

    from ..core.constants import C0
    from ..core.resonance import analysis_flops, decimated_samples_bound
    from .spec import FeatureSpec
    fit_curve = ((100.0, 1e-3), (1000.0, 1e-1))   # synthetic: seconds ~ n^2
    with_curve = replace(profile, curves={**profile.curves, 'resonance_fit': fit_curve})
    op = te.ResonanceFit(316.0, 1.5, 2e9)
    priced = (te.price(op, with_curve, 'cpu'), te.price(op, profile, 'cpu'))
    add('resonance_fit_pricing',
        math.isclose(priced[0], 1.5 * with_curve.seconds('resonance_fit', 316.0), rel_tol=_PRICE_RTOL)
        and math.isclose(priced[1], 2e9 * _SECONDS_PER_FLOP, rel_tol=_PRICE_RTOL), {'seconds': list(priced)})
    from .time_estimate import estimate_overheads
    swept = fdtd.copy()
    swept.parameters = [ParameterSpec('level', 1.0)]
    swept.geometry = [GeometrySpec('probe_point', 'point', {'x': 1.025e-6, 'y': 2.025e-6})]
    swept.physics[0].features = [FeatureSpec('bands', 'resonance_monitor', ['probe_point'],
                                             {'component': 'ez', 'wavelength_min': 1e-6, 'wavelength_max': 2e-6})]
    swept.study.sweep = SweepSpec('level', [1.0, 2.0])
    output = estimate_overheads(swept, {'level': 1.0}, registry, profile=profile).get('output')
    fits = [item for item in (output.items if output is not None else ()) if item.unit == 'fit']
    samples = decimated_samples_bound(_DURATION, C0 / 2e-6, C0 / 1e-6)
    expected = analysis_flops(samples, 1)
    add('resonance_fits_output', len(fits) == 2 and samples > 0 and expected > 0.0
        and all(isinstance(item.ops[0], te.ResonanceFit) and item.ops[0].n_samples == samples
                and math.isclose(item.ops[0].flops, expected, rel_tol=_PRICE_RTOL)
                and math.isclose(item.ops[0].channel_ratio, 1.0, rel_tol=_PRICE_RTOL) for item in fits)
        and _priced_well(output),
        {'fits': [te.item_text(item) for item in fits], 'samples': samples, 'expected_flops': expected})


def _time_check_checks(add, te):
    """time_check / time_check_deviations on hand-made summaries: agreement, an exact count off, a slow group, noise."""
    linear = ('solvers', 'p', 'roles', 'linear', 'counters')
    estimate = te.TimeEstimate((
        te.TimeItem('stepper', 'step', 100.0, 'exact', counter=('ticks',), seconds_per_unit=0.01),
        te.TimeItem('CG iterations', 'iteration', 50.0, 'guess', counter=linear + ('iterations',),
                    seconds_counter=linear + ('solve_seconds',), seconds_per_unit=0.02)), profile={'key': 'synthetic'})

    def summary(study_seconds, ticks, iterations, solve_seconds):
        return {'study_seconds': study_seconds, 'ticks': ticks, 'solvers': {'p': {'roles': {'linear': {'counters': {
            'iterations': iterations, 'solve_seconds': solve_seconds}}}}}}

    agree = te.time_check(estimate, summary(3.2, 100, 60, 1.2))
    add('time_check_agree', not te.time_check_deviations(agree) and math.isclose(agree['total_ratio'], 1.6)
        and math.isclose(agree['unaccounted_seconds'], 1.0), te.time_check_deviations(agree))
    extra_steps = te.time_check_deviations(te.time_check(estimate, summary(3.2, 120, 60, 1.2)))
    add('time_check_exact_count', len(extra_steps) == 1 and 'ran 120' in extra_steps[0], extra_steps)
    slow = te.time_check_deviations(te.time_check(estimate, summary(14.0, 100, 60, 12.0)))
    add('time_check_slow_group', len(slow) == 1 and 'CG iterations took' in slow[0] and 'x)' in slow[0], slow)
    noise = te.time_check_deviations(te.time_check(estimate, summary(0.3, 100, 500, 0.01)))
    add('time_check_below_noise', not noise, noise)
    # a rerun of a kept sweep build: cumulative counters minus the study-start ones (100 iterations, 2 s before)
    rerun = dict(summary(3.2, 100, 160, 3.2), rerun=True, solvers_at_study_start=summary(0.0, 0, 100, 2.0)['solvers'])
    rerun_check = te.time_check(estimate, rerun)
    iterations = next(item['measured_count'] for item in rerun_check['items'] if item['label'] == 'CG iterations')
    add('time_check_rerun', iterations == 60.0 and rerun_check['seconds_at_build'] == 0.0
        and not te.time_check_deviations(rerun_check) and math.isclose(rerun_check['unaccounted_seconds'], 1.0),
        {'iterations': iterations, 'seconds_at_build': rerun_check['seconds_at_build'],
         'warnings': te.time_check_deviations(rerun_check)})


def _triangle_spec(mirror=False, mesher='builtin'):
    """Stationary heat on a 4 x 4 um triangle mesh (h 0.5 um) with a rectangle 'core' of width w centred in x."""
    spec = _spec('heat', StudySpec(type=STATIONARY_STUDY))
    spec.parameters = [ParameterSpec('w', 1e-6), ParameterSpec('power', 1.0)]
    spec.geometry = [GeometrySpec('core', 'rectangle', {'x0': '2e-6 - w/2', 'y0': 1e-6, 'x1': '2e-6 + w/2',
                                                        'y1': 3e-6})]
    spec.meshes = [MeshSpec(kind=TRIANGLE_MESH, mode='uniform', dx=_TRIANGLE_H, mirror_x=mirror, mesher=mesher)]
    return spec


def _check_build_estimate(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    from .. import api
    from . import meshing
    from .expressions import evaluate_parameters
    from .geometry import resolve_geometry
    from .schema import get_registry
    from .time_estimate import (GMSH_HOST_BYTES_PER_NODE, MESHER_CALLS_PER_ROUND, MESHER_HOST_BYTES_PER_NODE_ROUND,
                                build_time_text, estimate_overheads, mesher_rounds)

    registry, profile = get_registry(), _synthetic_profile()
    checks = SubChecks()
    add = checks.add
    base = _triangle_spec()
    mesh_name = base.meshes[0].name
    parameters = evaluate_parameters(base.parameters)
    base_mesh = meshing.estimate_mesh(base, parameters, registry)
    rounds = mesher_rounds(base_mesh.sizing, base_mesh.dx_min)   # uniform h: 1 (the initial triangulation)
    calls_seconds = rounds * MESHER_CALLS_PER_ROUND * _SCALARS['python_call']
    bytes_per_node = MESHER_HOST_BYTES_PER_NODE_ROUND * rounds

    def build_items(spec, ending, **options):
        build = estimate_overheads(spec, evaluate_parameters(spec.parameters), registry, profile=profile,
                                   **options)['build']
        return build, [item for item in build.items if item.label.endswith(ending)]

    def node_count(spec):
        return meshing.estimate_mesh(spec, evaluate_parameters(spec.parameters), registry).n_nodes

    single, mesher = build_items(base, 'triangle mesher')
    expected = bytes_per_node * node_count(base) * _SECONDS_PER_BYTE + calls_seconds
    tagging = [item for item in single.items if item.label == f"mesh '{mesh_name}': mesh tagging"]
    setup = [item for item in single.items if item.label == f"mesh '{mesh_name}': TriangleDomain set-up"]
    add('mesh_items', len(mesher) == 1 and mesher[0].count_kind == 'guess'
        and math.isclose(mesher[0].seconds_per_unit, expected, rel_tol=_PRICE_RTOL)
        and len(tagging) == 1 and tagging[0].count == 1.0 and len(setup) == 1 and _priced_well(single),
        [item.label for item in single.items])
    _, mirrored_mesher = build_items(_triangle_spec(mirror=True), 'triangle mesher')
    half = bytes_per_node * node_count(_triangle_spec(mirror=True)) / 2 * _SECONDS_PER_BYTE + calls_seconds
    add('mirror_meshes_half', len(mirrored_mesher) == 1
        and math.isclose(mirrored_mesher[0].seconds_per_unit, half, rel_tol=_PRICE_RTOL),
        [item.seconds_per_unit for item in mirrored_mesher] + [half])
    _, gmsh_mesher = build_items(_triangle_spec(mesher='gmsh'), 'triangle mesher')
    gmsh_expected = GMSH_HOST_BYTES_PER_NODE * node_count(_triangle_spec(mesher='gmsh')) * _SECONDS_PER_BYTE
    add('gmsh_mesher', len(gmsh_mesher) == 1
        and math.isclose(gmsh_mesher[0].seconds_per_unit, gmsh_expected, rel_tol=_PRICE_RTOL),
        [item.seconds_per_unit for item in gmsh_mesher] + [gmsh_expected])

    free = base.copy()   # a parameter no mesh setting or shape reads: one mesher run, a domain set-up per value
    free.study.sweep = SweepSpec('power', [1.0, 2.0, 3.0])
    _, free_mesher = build_items(free, 'triangle mesher')
    _, free_setup = build_items(free, 'TriangleDomain set-up')
    add('sweep_meshes_once', len(free_mesher) == 1 and len(free_setup) == 3,
        [item.label for item in free_mesher + free_setup])
    shaped = base.copy()   # the core width: every value meshes
    shaped.study.sweep = SweepSpec('w', [0.5e-6, 1e-6, 1.5e-6])
    _, shaped_mesher = build_items(shaped, 'triangle mesher')
    add('geometry_sweep_meshes_each', len(shaped_mesher) == 3, [item.label for item in shaped_mesher])
    key = meshing.element_mesh_key(meshing.estimate_mesh(base, parameters, registry).sizing,
                                   meshing.element_window_size(base, parameters, TRIANGLE_MESH),
                                   resolve_geometry(base, parameters))
    _, kept_mesher = build_items(free, 'triangle mesher', per_run=True, kept_mesh_keys={mesh_name: key})
    _, stale_mesher = build_items(free, 'triangle mesher', per_run=True, kept_mesh_keys={mesh_name: 'another mesh'})
    add('kept_mesh_not_meshed', not kept_mesher and len(stale_mesher) == 1,
        [item.label for item in kept_mesher + stale_mesher])

    text = build_time_text(single, [['validation + mesh / memory estimates', 0.5], ['domain', 2.0], ['physics', 1.0]],
                           {mesh_name: 'domain'})
    add('build_log_text', text.startswith('Build estimate: domain estimated ') and 'took 2 s' in text
        and 'whole build estimated' in text and 'took 3.5 s' in text, text)

    was_on = meshing.remembers_element_meshes()
    with meshing.element_meshes_kept():
        first, first_reused = meshing.element_mesh(base, parameters, registry)
        again, again_reused = meshing.element_mesh(base, dict(parameters, power=2.0), registry)
        kept_names = list(meshing.kept_element_mesh_keys())
        with meshing.element_meshes_kept():   # nested: stays on after the inner block
            pass
        still_on = meshing.remembers_element_meshes()
        wider, wider_reused = meshing.element_mesh(base, dict(parameters, w=1.5e-6), registry)
    add('mesh_cache_reuse', not first_reused and again_reused and again is first and not wider_reused
        and wider is not first and kept_names == [mesh_name] and still_on,
        {'reused': [first_reused, again_reused, wider_reused], 'kept': kept_names, 'still_on': still_on})
    add('mesh_cache_restored', meshing.remembers_element_meshes() == was_on
        and (was_on or meshing.kept_element_mesh_keys() == {}), was_on)

    record = api.check(base).get('time_estimate')   # stored profile: no record without one
    build_record = (record or {}).get('build')
    add('check_json_build', record is None or (build_record is not None and any(
        item['label'].endswith('triangle mesher') for item in build_record['items'])),
        None if build_record is None else [item['label'] for item in build_record['items']])
    return checks.result()


def _check_profiles_current(results_by_name):
    """Per available backend: a stored machine profile measured by this benchmark code and these library versions."""
    from ..core.backend import gpu_available
    from ..core.time_profile import load_profile

    checks = SubChecks()
    add = checks.add
    for backend in ['cpu'] + (['gpu'] if gpu_available() else []):
        profile, reason = load_profile(backend)
        add(f'{backend}_profile_current', profile is not None,
            reason + ': run `python -m open_sol profile`' if profile is None else profile.record())
    return checks.result()


TIME_SELFTEST_CASES = (
    SelfTestCase(
        name='time_profile_current',
        label='Run-time estimate: stored machine profiles are current',
        description='CPU (no model run): core.time_profile.load_profile per available backend (cpu, and gpu with a '
                    'CUDA device) finds time_profiles/time_profile_<backend>.json measured by this time_profile.py '
                    'and these library versions. The only selftest that judges it: every other case and example '
                    'prices its estimates on the stored profile even when out of date ("(outdated <backend> profile)"). '
                    'Fails until `python -m open_sol profile` is rerun. error = number of backends without a current '
                    'profile, tolerance 0.',
        specs=lambda: {},
        check=_check_profiles_current,
        max_wall_time=30.0),
    SelfTestCase(
        name='time_profile_quick_cpu',
        label='Run-time estimate: quick cpu machine profile',
        description='CPU (no model run): core.time_profile.run_profile("cpu", quick=True, save=False), so the stored '
                    f'profile is kept, with array sizes x {_PROFILE_SCALE:g}, the two smallest sizes of the direct-solver '
                    f'and resonance-fit curves and {1e3 * _PROFILE_BATCH_SECONDS:g} ms timing batches. Checks: the fused / bessel / dot / spmv / gemm / host stream / resonance fit / host '
                    'SuperLU 2D, 2D complex and 3D curves exist with increasing sizes and non-decreasing positive seconds; launch '
                    'and python_call > 0, sync 0 on the cpu; seconds() returns the stored points, lies between '
                    'neighbours at a geometric midpoint, grows at least linearly past the last point and is the '
                    'first point below it; the fused bandwidth is 0.1 GB/s - 1 TB/s; the JSON round trip; a '
                    'stationary heat model on a 4 x 4 um, 50 nm mesh prices finite with nothing left unestimated. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_quick_profile,
        max_wall_time=300.0),
    SelfTestCase(
        name='time_estimate_recipes',
        label='Run-time estimate: pricing, study counts, time_check and examples',
        description='CPU (no model run) on a synthetic profile with linear curves (1 ns / byte, 0.1 ns / flop, '
                    '0.1 us / SuperLU unknown): an Elementwise of 4 launches costs 4 x its bytes / 4 x rate, a '
                    'complex HostLU without a complex curve COMPLEX_LU_FACTOR x the real one, Sync nothing on the cpu; '
                    'guess / bounded count spans; time_check on hand-made summaries (agreement: no warning, total '
                    'ratio 1.6; an exact step count of 120 for 100: one warning; a solve-seconds group 10x slow: one '
                    'warning; groups under MIN_CHECK_SECONDS: none); a 2D cuDSS SolverWork (sparse_direct linear and '
                    'arpack eigen, cudss and cudss_mixed, on the synthetic cudss_* curves) fully priced and growing '
                    'from 1e4 to 1e5 unknowns, its device_values factorisations on the device curve (0.25x) and on '
                    'the host curve when the profile lacks it; pressure_acoustics_bem around a disc at 3 frequencies: '
                    "1 field evaluation with snapshots 'last' / 'none' and 3 with 'all', its Bessel arguments those of "
                    "the bounding-box panels before meshing and of the solver's own panels on the built mesh; "
                    'stationary heat on a 4 x 4 um, 50 nm mesh fully '
                    'estimated, a 3-value sweep 3x one run with the counters cleared; its build / output overheads '
                    'priced, the sweep building 3x and writing once; em_fdtd_ez over 0.1 ps: one '
                    'exact step item of round(duration / dt) counted by ticks; with a resonance_monitor (band 1-2 um) '
                    'swept over 2 values, one output ResonanceFit item per value at its decimated samples (60) and '
                    'core.resonance.analysis_flops; a ResonanceFit priced on a resonance_fit curve x its channel '
                    'ratio and on host_gemm without that curve; a 3D SuperLU curve continued by a n + b n^2, a '
                    'guessed mesh named in the text; of the examples one of every physics and study type estimates '
                    'without an '
                    'exception or a failing recipe (unestimated work is recorded only). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_recipes,
        max_wall_time=300.0),
    SelfTestCase(
        name='build_estimate_triangles',
        label='Build-time estimate: triangle mesher items and the in-process mesh cache',
        description='CPU (no model run) on the synthetic profile: stationary heat on a 4 x 4 um triangle mesh (h 0.5 '
                    'um, a centred rectangle of width w). estimate_overheads build items: one guessed triangle mesher '
                    'item priced MESHER_HOST_BYTES_PER_NODE_ROUND x nodes x mesher_rounds + mesher_rounds x '
                    'MESHER_CALLS_PER_ROUND calls, one mesh tagging item over 1 object, one TriangleDomain set-up; mirror_x meshes half the '
                    'nodes, mesher gmsh priced by GMSH_HOST_BYTES_PER_NODE; a 3-value sweep of an unused parameter '
                    'meshes once (3 set-ups), a sweep of w meshes 3 times; per_run with the kept element_mesh_key '
                    'has no mesher item, with another key one; the "Build estimate" log text. meshing.'
                    'element_meshes_kept: the same mesh object reused for a changed unused parameter, a new mesh for '
                    'a changed w, nested blocks keep it on, the previous state restored after; api.check time_estimate '
                    'build lists the mesher (when a stored profile exists). error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_build_estimate,
        max_wall_time=120.0),
)
