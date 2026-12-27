"""RCWA factorisation rules for curved and oblique walls: 'normal' (new) against 'li' (present) and 'laurent', the error
of the zero order against the number of harmonics and the seconds. CPU only (the RCWA is host numpy): here --backend is
cpu unless given, and gpu is accepted, so that run_all_methods.py can pass it, but changes nothing.

Cases, one wavelength each, at normal incidence and at theta 15 deg, phi 20 deg: a circular pillar of n = 3.5 on glass,
a rectangle of n = 2.4 turned by 30 deg on glass, a gold disk on glass. All rules get the same raster and the same set
of orders, so the one difference is how the convolution matrices are built.

error: largest |difference| of the eight complex zero-order amplitudes (r and t, s and p in, s and p out) of a unit
incident wave to a reference with at least twice the orders. Every rule converges to the solution of the raster. The
reference is the mean of 'li' and 'normal' at the same order count, so it favours neither, and their difference there is
its uncertainty: an error below it says nothing and is marked unresolved.

Tables: rcwa_factorization_convergence (error and seconds per rule and order count), rcwa_factorization_targets (what
each rule needs for a target error), rcwa_normal_blur (scan of fourier.NORMAL_BLUR at one order count)."""
import contextlib
import time

import numpy as np

from _common import Report, argument_parser, timed_repeats

RULES = ('laurent', 'li', 'normal')
REFERENCE_RULES = ('li', 'normal')
INCIDENCES = ('normal', 'oblique')
THETA_DEG, PHI_DEG = (0.0, 15.0), (0.0, 20.0)
RASTER = (256, 256)                     # far finer than the orders: up to 2 x 14 in the matrices of the reference
# order counts; the eigen problem of a layer has 2 x as many unknowns: ~cubic, 1200 of the reference take seconds
LADDER, REFERENCE_HARMONICS = (25, 49, 81, 121, 197, 293), 601
QUICK_LADDER, QUICK_REFERENCE_HARMONICS = (25, 49, 97), 249
SCAN_HARMONICS, QUICK_SCAN_HARMONICS = 121, 49      # one of the ladder: compare with the rows of the first table
BLURS = (0.03, 0.05, 0.07, 0.1)
TARGETS = (1e-2, 1e-3)
PHASES = ('convolution', 'layer_modes')

CONVERGENCE_COLUMNS = (
    ('case', ''), ('rule', ''), ('harmonics', ''), ('error_normal', 'abs'), ('error_oblique', 'abs'),
    ('unresolved', ''), ('convolution', 's'), ('layer_modes', 's'), ('solve', 's'), ('warm_up', 's'))
TARGET_COLUMNS = (('case', ''), ('target_error', 'abs'), ('reference_error', 'abs'),
                  *((f'{rule}_{name}', unit) for rule in RULES for name, unit in (('harmonics', ''), ('solve', 's'))))
BLUR_COLUMNS = (('case', ''), ('blur', 'periods'), ('harmonics', ''), ('error_normal', 'abs'),
                ('error_oblique', 'abs'), ('unresolved', ''), ('convolution', 's'), ('solve', 's'))


def make_cases():
    """((name, Stack, wavelength [m]), ...). No diffraction order but the zero one propagates."""
    from open_sol.rcwa import Circle, Rectangle, Stack
    glass = 1.45 ** 2
    pillar = Stack((700e-9, 700e-9), 1.0, glass)
    pillar.add_pattern(500e-9, 1.0, [Circle((0.0, 0.0), 200e-9, 3.5 ** 2)], resolution=RASTER)
    rectangle = Stack((350e-9, 350e-9), 1.0, glass)
    rectangle.add_pattern(300e-9, 1.0, [Rectangle((0.0, 0.0), (220e-9, 100e-9), 2.4 ** 2, angle_deg=30.0)],
                          resolution=RASTER)
    # supersample 1: whole cells of gold or air. An average of the two passes near eps = 0, where 1 / eps is large
    # and the raster no longer stands for a disk (no rule is to blame)
    disk = Stack((400e-9, 400e-9), 1.0, glass)
    disk.add_pattern(50e-9, 1.0, [Circle((0.0, 0.0), 100e-9, -24.1 - 1.5j)], resolution=RASTER, supersample=1)
    return (('pillar n=3.5', pillar, 1550e-9), ('rectangle 30 deg', rectangle, 633e-9),
            ('gold disk', disk, 800e-9))


@contextlib.contextmanager
def replaced(owner, name, value):
    """The attribute `name` of a module set to value inside the with block."""
    kept = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, kept)


def solve_case(stack, wavelength, harmonics, rule):
    """RCWAResult of both incidences."""
    return stack.solve(wavelength, THETA_DEG, PHI_DEG, harmonics=harmonics, factorization=rule)


def zero_order(result):
    """(incidences, 8) complex zero-order amplitudes: r then t, each 2 in x 2 out (s, p)."""
    zero = result.index(0, 0)
    return np.concatenate([amplitudes[0, ..., zero].reshape(len(INCIDENCES), -1)
                           for amplitudes in (result.amplitudes_r, result.amplitudes_t)], axis=1)


def largest_difference(values, reference):
    """(incidences,) largest |values - reference| over the amplitudes."""
    return np.max(np.abs(values - reference), axis=1)


def timed_solve(stack, wavelength, harmonics, rule, repeat):
    """(Timing of the whole solve, {phase: best warm seconds}). The phases are clocked inside the solve: 'convolution'
    = fourier.convolution (matrices of the rule), 'layer_modes' = smatrix.patterned_modes (eigen solve)."""
    from open_sol.rcwa import fourier, smatrix
    calls = []   # one {phase: seconds} per solve, the first of the warm-up

    def clocked(function, phase):
        def call(*args, **keywords):
            started = time.perf_counter()
            value = function(*args, **keywords)
            calls[-1][phase] += time.perf_counter() - started
            return value
        return call

    def solve():
        calls.append(dict.fromkeys(PHASES, 0.0))
        return solve_case(stack, wavelength, harmonics, rule)
    # stack.py calls both through their modules
    with replaced(fourier, 'convolution', clocked(fourier.convolution, 'convolution')), \
            replaced(smatrix, 'patterned_modes', clocked(smatrix.patterned_modes, 'layer_modes')):
        timing = timed_repeats(solve, repeat, 'cpu')
    seconds = {phase: min(call[phase] for call in calls[1:]) for phase in PHASES}
    if not all(seconds.values()):
        raise RuntimeError(f'a phase was never called: {seconds}; Stack.solve no longer goes through '
                           'fourier.convolution and smatrix.patterned_modes')
    return timing, seconds


def make_reference(stack, wavelength, harmonics):
    """(zero-order amplitudes (incidences, 8), their uncertainty (incidences,), order count)."""
    results = [solve_case(stack, wavelength, harmonics, rule) for rule in REFERENCE_RULES]
    first, second = (zero_order(result) for result in results)
    return 0.5 * (first + second), largest_difference(first, second), len(results[0].orders)


def unresolved(errors, uncertainty):
    """Names of the incidences whose error lies below the uncertainty of the reference."""
    return ', '.join(name for name, error, limit in zip(INCIDENCES, errors, uncertainty) if error <= limit)


def first_within(points, target):
    """(harmonics, seconds) of the first (harmonics, error, seconds) from which every larger order count stays within
    the target too (an error can cross zero by chance); (None, None): not reached."""
    reached = (None, None)
    for harmonics, error, seconds in reversed(points):
        if not error <= target:
            break
        reached = (harmonics, seconds)
    return reached


def convergence_table(cases, references, ladder, options):
    """Report of every rule and order count; returns {(case, rule): [(harmonics, error, solve seconds), ...]}, the
    error being the larger one of the two incidences."""
    report = Report('rcwa_factorization_convergence', CONVERGENCE_COLUMNS, options)
    points = {}
    for name, stack, wavelength in cases:
        reference, uncertainty, count = references[name]
        report.note(f'{name}: reference = mean of li and normal at {count} orders, which differ by '
                    f'{uncertainty[0]:.2e} (normal incidence) and {uncertainty[1]:.2e} (oblique).')
        for rule in RULES:
            for harmonics in ladder:
                timing, seconds = timed_solve(stack, wavelength, harmonics, rule, options.repeat)
                errors = largest_difference(zero_order(timing.result), reference)
                kept = len(timing.result.orders)
                points.setdefault((name, rule), []).append((kept, float(np.max(errors)), timing.seconds))
                report.add({'case': name, 'rule': rule, 'harmonics': kept, 'error_normal': errors[0],
                            'error_oblique': errors[1], 'unresolved': unresolved(errors, uncertainty),
                            'convolution': seconds['convolution'], 'layer_modes': seconds['layer_modes'],
                            'solve': timing.seconds, 'warm_up': timing.warm_up_seconds})
    report.note('unresolved: the error at that incidence is below the difference of the li and normal references.')
    report.note('Seconds are for both incidences together: one set of convolution matrices, two eigen problems. The '
                'solve also holds the interfaces and the S matrix.')
    report.note('Host numpy on the CPU, whatever --backend says.')
    report.finish()
    return points


def target_table(cases, references, points, options):
    """Report of the harmonics and seconds that each rule needs for a target error at both incidences."""
    report = Report('rcwa_factorization_targets', TARGET_COLUMNS, options)
    for name, _, _ in cases:
        uncertainty = float(np.max(references[name][1]))
        for target in TARGETS:
            row = {'case': name, 'target_error': target, 'reference_error': uncertainty}
            for rule in RULES:
                harmonics, seconds = None, None
                if uncertainty < target:   # else the reference cannot judge the target
                    harmonics, seconds = first_within(points[name, rule], target)
                row[f'{rule}_harmonics'], row[f'{rule}_solve'] = harmonics, seconds
            report.add(row)
    report.note('Smallest order count of the first table from which on the larger error of the two incidences stays '
                'within the target, and the seconds of its solve (both incidences).')
    report.note("'-' in all rules: reference_error, the difference of the li and normal references, is not below the "
                "target, which can then not be judged. '-' in one rule: not reached by the order counts of the table.")
    report.finish()


def blur_table(cases, references, harmonics, options):
    """Report of 'normal' for several widths of its normal field."""
    from open_sol.rcwa import fourier
    default = fourier.NORMAL_BLUR
    report = Report('rcwa_normal_blur', BLUR_COLUMNS, options)
    for name, stack, wavelength in cases:
        reference, uncertainty, _ = references[name]
        for blur in BLURS:
            with replaced(fourier, 'NORMAL_BLUR', blur):
                timing, seconds = timed_solve(stack, wavelength, harmonics, 'normal', options.repeat)
            errors = largest_difference(zero_order(timing.result), reference)
            report.add({'case': name, 'blur': blur, 'harmonics': len(timing.result.orders), 'error_normal': errors[0],
                        'error_oblique': errors[1], 'unresolved': unresolved(errors, uncertainty),
                        'convolution': seconds['convolution'], 'solve': timing.seconds})
    report.note(f'blur = fourier.NORMAL_BLUR, the width (sigma) of the normal field in periods; the package uses '
                f'{default:g}, as does the reference of this table (that of the first table).')
    report.finish()


def main(argv=None):
    parser = argument_parser(__doc__)
    parser.set_defaults(backend='cpu')
    options = parser.parse_args(argv)
    if options.backend != 'cpu':
        print('the RCWA is host numpy: this profiler runs on the CPU, --backend gpu has no effect', flush=True)
        options.backend = 'cpu'   # the reports then record the machine that did the work
    ladder = QUICK_LADDER if options.quick else LADDER
    cases = make_cases()
    count = QUICK_REFERENCE_HARMONICS if options.quick else REFERENCE_HARMONICS
    references = {}
    for name, stack, wavelength in cases:
        print(f'reference of {name}, {count} orders', flush=True)
        references[name] = make_reference(stack, wavelength, count)
    points = convergence_table(cases, references, ladder, options)
    target_table(cases, references, points, options)
    blur_table(cases, references, QUICK_SCAN_HARMONICS if options.quick else SCAN_HARMONICS, options)


if __name__ == '__main__':
    main()
