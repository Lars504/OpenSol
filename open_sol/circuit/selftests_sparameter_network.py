"""Self-test checks of the shared S-parameter format (core.sparameters) and the photonic circuit solver
(circuit.sparameter_network) against closed forms (CPU, no model run): result and Touchstone round trips, port-sweep
assembly, mode-monitor columns, two Touchstone guides cascaded, a Mach-Zehnder, all-pass and add-drop rings (resonance
positions from n_g, extinction from the loss), a Fabry-Perot against the Airy formula, passivity / reciprocity /
unitarity and refusals. The SelfTestCases that run them live in model.selftests_analytic, which passes its
SubChecks.add."""
import math

import numpy as np

from ..core.constants import C0
from ..model.selftest_helpers import max_relative_error, raises

# Numbers: silicon-photonics-like guides around 1550 nm
_CENTER = 1.55e-6          # m, centre wavelength of every compact model
_N_EFF, _N_G = 2.4, 4.2    # phase and group index at _CENTER
_LOSS = 200.0              # dB/m (2 dB/cm) for the lossy cases
_RING_LENGTH = 2.0 * math.pi * 10e-6   # m, a 10 um radius ring
_RING_COUPLING = 0.05      # power coupling of the ring couplers
_SPAN = 4e-9               # m, +-half span of the wavelength scans
_RING_SPAN = 12e-9         # m, +-half span of the ring scans (FSR ~ 9 nm)
# Tolerances and why:
_EXACT = 1e-12             # the same closed form through the solver (round-off of a few complex products / a solve)
_PHASE = 1e-10             # closed forms of guides whose phase beta L ~ 1e3 rad: eps x 1e3 and margin
_FILE = 1e-11              # Touchstone numbers written with 13 significant digits ('.12e')
_RESONANCE = 1e-9          # resonance frequencies predicted from n_g: phi(f_m) = 2 pi m to round-off of phi ~ 1e3 rad


def _close(add, name, value, expected, tolerance, scale=None, **details):
    """Pass when max |value - expected| / scale (default max |expected|) is finite and <= tolerance."""
    error = max_relative_error(value, expected, scale)
    add(name, math.isfinite(error) and error <= tolerance, error=error, tolerance=tolerance, **details)


def _frequencies(count=201, span=_SPAN):
    """Ascending frequencies [Hz] of `count` wavelengths over _CENTER -+ span."""
    return np.sort(C0 / np.linspace(_CENTER - span, _CENTER + span, count))


def _phase(frequency, length, n_eff=_N_EFF, n_g=_N_G):
    """Independent beta(omega) L of a linearly dispersive guide (no beta2) about _CENTER."""
    omega0 = 2.0 * math.pi * C0 / _CENTER
    return (2.0 * math.pi * n_eff / _CENTER + n_g * (2.0 * math.pi * frequency - omega0) / C0) * length


def _amplitude(length, loss_db_per_m=_LOSS):
    return math.exp(-0.5 * loss_db_per_m * math.log(10.0) / 10.0 * length)


def _random_network(seed, count, frequency):
    generator = np.random.default_rng(seed)
    return 0.3 * (generator.standard_normal((frequency.size, count, count))
                  + 1j * generator.standard_normal((frequency.size, count, count)))


def check_sparameter_format(add):
    """core.sparameters: result and Touchstone round trips, port-sweep assembly, mode-monitor columns, power
    normalisation, the passivity / reciprocity measures and refusals."""
    import tempfile
    from pathlib import Path

    from ..core.sparameters import (SParameters, from_touchstone, merge_columns, mode_monitor_column,
                                    passivity_excess, power_normalized, read_sparameters, reciprocity_defect,
                                    sparameter_result, sparameters_from_result, touchstone_of, unitarity_defect,
                                    write_sparameters)
    from ..core.touchstone import parse_touchstone
    frequency = _frequencies(7)
    s = _random_network(1, 3, frequency)
    ports, modes, planes = ('in', 'out_a', 'out_b'), (1, 2, 1), ('x = 0 m', 'x = 5e-06 m', 'y = 2e-06 m')
    network = SParameters(frequency, s, ports, modes, planes, 'power', phase_reference='test', source='random')
    back = sparameters_from_result(sparameter_result(network))
    add('result_round_trip', back.ports == ports and back.modes == modes and back.reference_planes == planes
        and back.normalization == 'power' and back.complete and np.array_equal(back.s, network.s)
        and np.array_equal(back.frequency, frequency))
    for version in ('1.0', '2.0'):
        for data_format in ('RI', 'MA', 'DB'):
            parsed = from_touchstone(parse_touchstone(touchstone_of(network, version, data_format, 'GHz'), 3))
            _close(add, f'touchstone_{version}_{data_format}', parsed.s, s, _FILE)
            add(f'touchstone_{version}_{data_format}_ports', parsed.ports == ports and parsed.modes == modes
                and parsed.reference_planes == planes and parsed.normalization == 'power'
                and parsed.phase_reference == 'test')
            _close(add, f'touchstone_{version}_{data_format}_frequency', parsed.frequency, frequency, 1e-15)
    with tempfile.TemporaryDirectory(prefix='open_sol_sparameters_') as folder:
        path = write_sparameters(Path(folder) / 'random.s3p', network)
        from_file = read_sparameters(path)
    _close(add, 'touchstone_file', from_file.s, s, _FILE)
    wave = SParameters(frequency, s[:, :2, :2], ('p1', 'p2'), normalization='power_wave', references=(50.0, 75.0))
    parsed = from_touchstone(parse_touchstone(touchstone_of(wave), 2))
    _close(add, 'touchstone_power_wave', parsed.s, wave.s, _FILE)
    add('touchstone_power_wave_references', parsed.normalization == 'power_wave'
        and np.allclose(parsed.references, [50.0, 75.0], rtol=1e-15))
    # port sweep: three runs, one excited column each
    parts = []
    for column in range(3):
        partial = np.full_like(s, np.nan)
        partial[:, :, column] = s[:, :, column]
        parts.append(SParameters(frequency, partial, ports, modes, planes, 'power',
                                 measured=tuple(index == column for index in range(3))))
    merged = merge_columns(parts[::-1])
    add('merge_columns', merged.complete and np.array_equal(merged.s, s))
    two = merge_columns(parts[:2])
    incomplete = sparameter_result(two, 'two')
    add('merge_incomplete', not two.complete and 'export_note' in incomplete and 'export_file' not in incomplete
        and raises(lambda: touchstone_of(two)))
    add('merge_twice_refused', raises(lambda: merge_columns([parts[0], parts[0]])))
    shifted = SParameters(frequency * (1.0 + 1e-9), parts[1].s, ports, modes, planes, 'power',
                          measured=(False, True, False))
    add('merge_frequencies_refused', raises(lambda: merge_columns([parts[0], shifted])))
    add('nan_in_measured_refused', raises(lambda: SParameters(frequency, partial, ports, modes, planes, 'power')))
    # mode-monitor column: descending input frequencies, one NaN frequency dropped
    descending = frequency[::-1]
    series = []
    for index, direction in enumerate(('negative', 'positive', 'positive')):
        values = s[::-1, index, 0]
        fraction, phase = np.abs(values) ** 2, np.angle(values)
        fraction[3] = np.nan
        series.append({f'fraction_{direction}': fraction, f'phase_{direction}': phase,
                       'fraction_other': np.zeros(frequency.size)})
    column = mode_monitor_column(descending, series, ('negative', 'positive', 'positive'), 0, ports, modes, planes)
    keep = np.ones(frequency.size, dtype=bool)
    keep[frequency.size - 1 - 3] = False
    _close(add, 'mode_monitor_column', column.s[:, :, 0], s[keep][:, :, 0], _EXACT)
    add('mode_monitor_column_layout', column.measured == (True, False, False)
        and np.array_equal(column.frequency, frequency[keep]) and bool(np.all(np.isnan(column.s[:, :, 1:]))))
    add('mode_monitor_direction_refused', raises(lambda: mode_monitor_column(
        descending, series, ('negative', 'up', 'positive'), 0, ports, modes, planes)))
    # power normalisation of bilinear amplitudes: |S'_ij|^2 = |S_ij|^2 p_i / p_j
    powers = np.array([0.5, 2.0, 1.5])
    _close(add, 'power_normalized', np.abs(power_normalized(s, powers)) ** 2,
           np.abs(s) ** 2 * powers[None, :, None] / powers[None, None, :], _EXACT)
    add('power_normalized_refused', raises(lambda: power_normalized(s, [1.0, -1.0, 1.0])))
    # measures: a rotation is lossless and reciprocal only when symmetric
    angle = 0.3
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=complex)
    symmetric = np.array([[0.6, 0.8j], [0.8j, 0.6]])
    add('measures', unitarity_defect(rotation) < _EXACT and passivity_excess(rotation) < _EXACT
        and abs(reciprocity_defect(rotation) - 2.0 * math.tan(angle)) < _EXACT
        and reciprocity_defect(symmetric) == 0.0 and abs(passivity_excess(2.0 * symmetric) - 3.0) < _EXACT)


def check_sparameter_circuits(add):
    """circuit.sparameter_network against closed forms: two Touchstone guides cascaded, a Mach-Zehnder, all-pass and
    add-drop rings, a Fabry-Perot (Airy), passivity / reciprocity / unitarity of composite circuits and refusals."""
    import tempfile
    from pathlib import Path

    from ..core.sparameters import (SParameters, passivity_excess, reciprocity_defect, unitarity_defect,
                                    write_sparameters)
    from .sparameter_network import (Circuit, directional_coupler, partial_reflector, phase_shifter, ring_add_drop,
                                     ring_all_pass, tabulated, termination, touchstone_component, waveguide,
                                     y_splitter)
    frequency = _frequencies()

    # -- two Touchstone round trips cascaded: guides of 100 and 250 um written, read back and joined
    lengths = (100e-6, 250e-6)
    table = _frequencies(41)
    with tempfile.TemporaryDirectory(prefix='open_sol_circuit_') as folder:
        components = []
        for index, length in enumerate(lengths):
            guide = waveguide(length, _N_EFF, _CENTER, _N_G, _LOSS)
            written = SParameters(table, guide.s(table), guide.ports, source=f'guide {index}')
            components.append(touchstone_component(write_sparameters(Path(folder) / f'guide{index}.s2p', written)))
    cascade = Circuit('cascade')
    cascade.add('first', components[0])
    cascade.add('second', components[1])
    cascade.connect('first.out', 'second.in')
    cascade.expose('first.in', 'in')
    cascade.expose('second.out', 'out')
    expected = _amplitude(sum(lengths)) * np.exp(-1j * _phase(table, sum(lengths)))
    on_table = cascade.solve(table)
    _close(add, 'touchstone_cascade', on_table.s[:, 1, 0], expected, _FILE)
    _close(add, 'touchstone_cascade_reverse', on_table.s[:, 0, 1], expected, _FILE)
    add('touchstone_cascade_no_reflection', float(np.max(np.abs(on_table.s[:, 0, 0]))) == 0.0)
    inside = np.linspace(table[0], table[-1], 157)   # between table points: polar interpolation of a linear phase
    _close(add, 'touchstone_cascade_interpolated', cascade.solve(inside).s[:, 1, 0],
           _amplitude(sum(lengths)) * np.exp(-1j * _phase(inside, sum(lengths))), _FILE * 10.0)
    add('extrapolation_refused', raises(lambda: cascade.solve(np.array([table[-1] * (1.0 + 1e-6)]))))
    linear = tabulated(SParameters(table, components[0].s(table), ('in', 'out')), 'linear')
    _close(add, 'linear_interpolation_on_table', linear.s(table), components[0].s(table), 0.0, scale=1.0)

    # -- Mach-Zehnder: 3 dB coupler, arms of 100 / 110 um (one with a pi/3 shifter), 3 dB coupler
    arm_lengths = (100e-6, 110e-6)
    shift = math.pi / 3.0
    mzi = Circuit('mzi')
    mzi.add('split', directional_coupler(0.5))
    mzi.add('join', directional_coupler(0.5))
    mzi.add('arm1', waveguide(arm_lengths[0], _N_EFF, _CENTER, _N_G))
    mzi.add('arm2', waveguide(arm_lengths[1], _N_EFF, _CENTER, _N_G))
    mzi.add('heater', phase_shifter(shift))
    mzi.connect('split.out1', 'arm1.in')
    mzi.connect('split.out2', 'heater.in')
    mzi.connect('heater.out', 'arm2.in')
    mzi.connect('arm1.out', 'join.in1')
    mzi.connect('arm2.out', 'join.in2')
    for name, reference in (('in1', 'split.in1'), ('in2', 'split.in2'), ('out1', 'join.out1'), ('out2', 'join.out2')):
        mzi.expose(reference, name)
    result = mzi.solve(frequency)
    first = np.exp(-1j * _phase(frequency, arm_lengths[0]))
    second = np.exp(-1j * (_phase(frequency, arm_lengths[1]) + shift))
    _close(add, 'mzi_bar', result.s[:, 2, 0], 0.5 * (first - second), _PHASE)
    _close(add, 'mzi_cross', result.s[:, 3, 0], -0.5j * (first + second), _PHASE)
    difference = _phase(frequency, arm_lengths[0]) - _phase(frequency, arm_lengths[1]) - shift
    _close(add, 'mzi_bar_power', np.abs(result.s[:, 2, 0]) ** 2, np.sin(0.5 * difference) ** 2, _PHASE, scale=1.0)
    add('mzi_lossless', unitarity_defect(result.s) < _PHASE and reciprocity_defect(result.s) < _EXACT)

    # -- all-pass ring: closed form, resonance positions from n_g, extinction from the loss (a scan over > 2 FSR)
    frequency = _frequencies(801, _RING_SPAN)
    ring = ring_all_pass(_RING_LENGTH, _N_EFF, _CENTER, _RING_COUPLING, _N_G, _LOSS)
    t, a = math.sqrt(1.0 - _RING_COUPLING), _amplitude(_RING_LENGTH)
    loop = a * np.exp(-1j * _phase(frequency, _RING_LENGTH))
    through = ring.s(frequency)[:, 1, 0]
    _close(add, 'ring_all_pass', through, (t - loop) / (1.0 - t * loop), _PHASE, scale=1.0)
    omega0 = 2.0 * math.pi * C0 / _CENTER
    phase0 = 2.0 * math.pi * _N_EFF * _RING_LENGTH / _CENTER
    orders = np.arange(math.ceil(_phase(frequency[0], _RING_LENGTH) / (2.0 * math.pi)),
                       math.floor(_phase(frequency[-1], _RING_LENGTH) / (2.0 * math.pi)) + 1)
    resonances = (omega0 + (2.0 * math.pi * orders - phase0) * C0 / (_N_G * _RING_LENGTH)) / (2.0 * math.pi)
    free_spectral_range = C0 / (_N_G * _RING_LENGTH)
    on, off = ring.s(resonances), ring.s(resonances + 0.5 * free_spectral_range)
    add('ring_resonances_in_scan', orders.size >= 2, count=int(orders.size))
    _close(add, 'ring_on_resonance', np.abs(on[:, 1, 0]) ** 2, ((t - a) / (1.0 - t * a)) ** 2, _RESONANCE, scale=1.0)
    _close(add, 'ring_anti_resonance', np.abs(off[:, 1, 0]) ** 2, ((t + a) / (1.0 + t * a)) ** 2, _RESONANCE,
           scale=1.0)
    nearby = np.abs(ring.s(np.concatenate((resonances * (1.0 - 1e-7), resonances * (1.0 + 1e-7))))[:, 1, 0]) ** 2
    add('ring_minimum', bool(np.all(nearby > np.tile(np.abs(on[:, 1, 0]) ** 2, 2))))
    add('ring_passive', passivity_excess(ring.s(frequency)) <= _EXACT and reciprocity_defect(ring.s(frequency))
        < _EXACT)

    # -- add-drop ring: through and drop closed forms, lossless power split
    drop_coupling = 0.08
    add_drop = ring_add_drop(_RING_LENGTH, _N_EFF, _CENTER, _RING_COUPLING, drop_coupling, _N_G, _LOSS)
    s = add_drop.s(frequency)
    t2 = math.sqrt(1.0 - drop_coupling)
    half = np.sqrt(a) * np.exp(-0.5j * _phase(frequency, _RING_LENGTH))
    denominator = 1.0 - t * t2 * loop
    _close(add, 'add_drop_through', s[:, 1, 0], (t - t2 * loop) / denominator, _PHASE, scale=1.0)
    _close(add, 'add_drop_drop', s[:, 3, 0],
           -math.sqrt(_RING_COUPLING * drop_coupling) * half / denominator, _PHASE, scale=1.0)
    lossless = ring_add_drop(_RING_LENGTH, _N_EFF, _CENTER, _RING_COUPLING, drop_coupling, _N_G).s(frequency)
    add('add_drop_lossless', unitarity_defect(lossless) < _PHASE and reciprocity_defect(s) < _EXACT
        and passivity_excess(s) <= _EXACT)

    # -- Fabry-Perot: two partial reflectors around a lossy guide vs Airy
    reflectances, cavity = (0.7, 0.5), 50e-6
    fabry = Circuit('fabry_perot')
    fabry.add('front', partial_reflector(reflectances[0]))
    fabry.add('gap', waveguide(cavity, _N_EFF, _CENTER, _N_G, _LOSS))
    fabry.add('back', partial_reflector(reflectances[1]))
    fabry.connect('front.out', 'gap.in')
    fabry.connect('gap.out', 'back.in')
    fabry.expose('front.in', 'in')
    fabry.expose('back.out', 'out')
    s = fabry.solve(frequency).s
    single = _amplitude(cavity) ** 2                          # single-pass power transmission A
    round_trip = 2.0 * _phase(frequency, cavity)
    airy = ((1.0 - reflectances[0]) * (1.0 - reflectances[1]) * single
            / (1.0 + reflectances[0] * reflectances[1] * single ** 2
               - 2.0 * math.sqrt(reflectances[0] * reflectances[1]) * single * np.cos(round_trip)))
    _close(add, 'fabry_perot_airy', np.abs(s[:, 1, 0]) ** 2, airy, _PHASE, scale=1.0)
    lossless_fabry = Circuit('lossless_fabry_perot')
    lossless_fabry.add('front', partial_reflector(reflectances[0]))
    lossless_fabry.add('gap', waveguide(cavity, _N_EFF, _CENTER, _N_G))
    lossless_fabry.add('back', partial_reflector(reflectances[1]))
    lossless_fabry.connect('front.out', 'gap.in')
    lossless_fabry.connect('gap.out', 'back.in')
    lossless_fabry.expose('front.in', 'in')
    lossless_fabry.expose('back.out', 'out')
    add('fabry_perot_lossless', unitarity_defect(lossless_fabry.solve(frequency).s) < _PHASE
        and reciprocity_defect(s) < _EXACT and passivity_excess(s) <= _EXACT)

    # -- a composite lossy network: splitter, the MZI nested, a ring and a mirror-terminated reflector
    composite = Circuit('composite')
    composite.add('split', y_splitter(0.05))
    composite.add('mzi', mzi.component())
    composite.add('ring', ring)
    composite.add('mirror_branch', partial_reflector(0.3, 0.1))
    composite.add('mirror', termination(-1.0))
    composite.add('dump', termination(0.0))
    composite.connect('split.out1', 'mzi.in1')
    composite.connect('split.out2', 'ring.in')
    composite.connect('ring.out', 'mirror_branch.in')
    composite.connect('mirror_branch.out', 'mirror.in')
    composite.connect('mzi.in2', 'dump.in')
    composite.expose('split.in', 'in')
    composite.expose('mzi.out1', 'out1')
    composite.expose('mzi.out2', 'out2')
    s = composite.solve(frequency).s
    add('composite_passive_reciprocal', passivity_excess(s) <= _EXACT and reciprocity_defect(s) < _EXACT
        and float(np.max(np.abs(s[:, 0, 0]))) > 0.0,
        passivity=passivity_excess(s), reciprocity=reciprocity_defect(s))

    # -- refusals
    loose = Circuit('loose')
    loose.add('guide', waveguide(1e-6, _N_EFF, _CENTER))
    loose.expose('guide.in', 'in')
    add('loose_port_refused', raises(lambda: loose.solve(frequency)))
    add('port_twice_refused', raises(lambda: loose.connect('guide.in', 'guide.out')))
    wave = SParameters(table, components[0].s(table), ('in', 'out'), normalization='power_wave', references=50.0)
    mixed = Circuit('mixed')
    mixed.add('optical', waveguide(1e-6, _N_EFF, _CENTER))
    mixed.add('rf', tabulated(wave))
    mixed.connect('optical.out', 'rf.in')
    mixed.expose('optical.in', 'a')
    mixed.expose('rf.out', 'b')
    add('mixed_normalization_refused', raises(lambda: mixed.solve(table)))
    partial = np.full((table.size, 2, 2), np.nan + 0j)
    partial[:, :, 0] = components[0].s(table)[:, :, 0]
    add('incomplete_table_refused', raises(lambda: tabulated(SParameters(table, partial, ('in', 'out'),
                                                                         measured=(True, False)))))
    order = 16                                      # n_eff L = 16 lambda0: a lossless ring exactly on resonance
    closed = ring_all_pass(order * _CENTER / 2.0, 2.0, _CENTER, 0.0, 2.0)
    add('undamped_loop_refused', raises(lambda: closed.s(np.array([C0 / _CENTER]))))
    add('bad_values_refused', raises(lambda: directional_coupler(1.5)) and raises(lambda: termination(1.5))
        and raises(lambda: waveguide(-1e-6, _N_EFF, _CENTER)))
