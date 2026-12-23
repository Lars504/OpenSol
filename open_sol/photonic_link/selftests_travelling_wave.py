"""Self-test checks of travelling-wave electrodes (CPU): closed forms of the electro-optic response, direct integrals of
the line voltage, chain matrices of many sections, moving averages in time, the rational fit and the Verilog-A text read
by the evaluator of selftests_verilog_a, terminal matrices with known loop values, and a solved coaxial cross-section.
The SelfTestCases live in model.selftests_analytic, which passes its SubChecks (photonic_link imports no model)."""
import math

import numpy as np

from ..core.constants import C0, EPS0, MU0

# Tolerances and why (reasoned, not calibrated):
_EXACT = 1e-9            # closed forms and quadrature to round-off (a few 1e-13 expected)
_ROOT = 1e-6             # root searches with 1e-9 of the abscissa, a table linear in sqrt(f)
_SPLINE = 1e-3           # cubic spline of a second-order response sampled every 1/15 of its bandwidth
_CONTINUOUS = 1e-4       # cells of 1 um: (|gamma| p)^2 / 8 = 1e-6, a phase of 10 rad off by less than 1e-5
_EVALUATED = 1e-5        # central differences of the Verilog-A evaluator over 2 uV
_FIELD = 1e-2            # P2 triangles of 0.25 um: chords of the core of radius 2 um lose 0.3 % of its area; skin depth
#                          at least 2 elements


def _smooth_line(loss=0.0, index=2.2, impedance=50.0, highest=1e11):
    """Distortionless line: attenuation [Np/m], index and impedance the same at every frequency (R / L = G / C)."""
    from . import travelling_wave
    slowness = index / C0
    return travelling_wave.TransmissionLine([0.0, highest], loss * impedance, slowness * impedance, loss / impedance,
                                            slowness / impedance)


def _skin_line(highest=1.5e11):
    """Causal skin effect R + j omega L_i = 300 ohm/m sqrt(1 + 2 j f / 0.36 GHz), 5 kohm/m at 100 GHz (R without L_i has
    no rational fit), loss tangent 0.01 with a leakage below 0.1 GHz."""
    from . import travelling_wave
    frequency = np.linspace(0.0, math.sqrt(highest), 60) ** 2
    omega = 2.0 * math.pi * np.maximum(frequency, 1e8)
    skin, internal = 300.0 * np.sqrt(1.0 + 2j * frequency / 3.6e8), np.full(60, 300.0 / (2.0 * math.pi * 3.6e8))
    internal[1:] = skin.imag[1:] / (2.0 * math.pi * frequency[1:])
    return travelling_wave.TransmissionLine(frequency, skin.real, 3.4e-7 + internal, 0.01 * omega * 1.5e-10, 1.5e-10)


def check_link_electrode(checks):
    """Line quantities, the limits of the response with their bandwidths, and mismatched ends."""
    from . import travelling_wave
    line, frequency = _smooth_line(40.0), np.array([1e9, 2.3e10, 1e11])
    beta = 2.0 * math.pi * frequency * 2.2 / C0
    checks.add_error('propagation', np.max(np.abs(line.propagation(frequency) / (40.0 + 1j * beta) - 1.0)), _EXACT)
    checks.add_error('impedance', np.max(np.abs(line.characteristic_impedance(frequency) / 50.0 - 1.0)), _EXACT)
    checks.add_error('index', np.max(np.abs(line.index(frequency) / 2.2 - 1.0)), _EXACT)
    checks.add_error('loss', np.max(np.abs(line.loss_db_per_m(frequency) / (400.0 / math.log(10.0) * 2.0) - 1.0)),
                     _EXACT)
    again = travelling_wave.line_from_wave(frequency, 2.2, 50.0, line.loss_db_per_m(frequency))
    checks.add_error('from_wave', np.max(np.abs(again.propagation(frequency) / line.propagation(frequency) - 1.0)),
                     _EXACT)

    # velocity mismatch alone: |sin x / x|, x = omega (n_RF - n_g) L / 2c
    electrode = travelling_wave.Electrode(_smooth_line(highest=2e11), 0.02, 2.3)
    frequency = np.linspace(0.0, 2e11, 41)
    expected = np.abs(np.sinc(frequency * 0.1 * 0.02 / C0))
    checks.add_error('mismatch', np.max(np.abs(np.abs(electrode.response(frequency)) - expected)), _EXACT)
    checks.add_error('matched_half', abs(electrode.dc_transfer - 0.5), _EXACT)
    x = 1.391557378251510                                               # sin(x) / x = 1 / sqrt(2)
    bandwidth = x * C0 / (math.pi * 0.1 * 0.02)
    checks.add_relative('mismatch_bandwidth', electrode.bandwidth(), bandwidth, _ROOT)
    checks.add_relative('length_for_bandwidth', electrode.longest(bandwidth), 0.02, _ROOT)
    checks.add_raises('no_bandwidth_in_table',
                      lambda: travelling_wave.Electrode(_smooth_line(highest=2e10), 0.02, 2.3).bandwidth())

    # loss alone: (1 - e^(-a L)) / (a L)
    electrode = travelling_wave.Electrode(line, 0.02, 2.2)
    checks.add_error('loss_only', np.max(np.abs(electrode.transfer(frequency[1:21]) - 0.5 * -math.expm1(-0.8) / 0.8)),
                     _EXACT)
    # loss rising as sqrt(f): bandwidth where (1 - e^-u) / u = 1 / sqrt(2), S21 = -6.41 dB there
    table = np.linspace(0.0, math.sqrt(1e11), 41) ** 2
    loss = 75.0 * np.sqrt(table / 1e11)
    slowness = 2.2 / C0
    skin = travelling_wave.TransmissionLine(table, 50.0 * loss, 50.0 * slowness, loss / 50.0, slowness / 50.0)
    electrode = travelling_wave.Electrode(skin, 0.02, 2.2)
    u = 0.7
    for _ in range(60):
        u = -math.expm1(-u) * math.sqrt(2.0)                            # contracts: slope sqrt(2) e^-u = 0.68
    found = electrode.bandwidth()
    checks.add_relative('loss_bandwidth', found, 1e11 * (u / 1.5) ** 2, _ROOT)
    passed = 20.0 * math.log10(abs(skin.s_parameters(found, 0.02)[1, 0]))
    checks.add_error('electrical_loss_at_bandwidth', abs(passed + 20.0 / math.log(10.0) * u), 1e-5)
    checks.add_error('rule_of_6_4_dB', abs(passed + 6.41), 0.01)

    # ends that reflect: the voltage of the two waves integrated along the light
    line = _skin_line().loaded(travelling_wave.series_junction(2e-3, 1.2e-10, fill=0.8))
    frequency, length, group = np.array([1e6, 3e8, 7e9, 4.1e10, 1.2e11]), 6e-3, 3.8
    gamma, impedance = line.propagation(frequency), line.characteristic_impedance(frequency)
    nodes, weights = np.polynomial.legendre.leggauss(96)
    z, weights = 0.5 * length * (nodes + 1.0), 0.5 * weights
    junction = 1.0 / (1.0 + 2j * math.pi * frequency * 2e-3 * 1.2e-10)
    ends = {'open': math.inf, 'shorted': 0.0, 'lower': 20.0, 'higher': 80.0,
            'inductive': lambda f: 45.0 + 2j * math.pi * np.asarray(f) * 40e-12}
    for name, end in ends.items():
        electrode = travelling_wave.Electrode(line, length, group, 35.0, end)
        value = end(frequency) if callable(end) else end
        reflected = 1.0 if value is math.inf else (value - impedance) / (value + impedance)
        back = reflected * np.exp(-2.0 * gamma * length)
        forward = impedance / (impedance + 35.0) / (1.0 - back * (35.0 - impedance) / (35.0 + impedance))
        voltage = forward * (np.exp(-gamma * z[:, None]) + back * np.exp(gamma * z[:, None]))
        light = np.exp(2j * math.pi * frequency * group / C0 * z[:, None])
        expected = junction * np.sum(weights[:, None] * voltage * light, axis=0)
        checks.add_error(f'end_{name}', np.max(np.abs(electrode.transfer(frequency) - expected)), _EXACT)
        entering = (1.0 - back) / (1.0 + back) / impedance
        checks.add_error(f'input_{name}', np.max(np.abs(electrode.input_admittance(frequency) / entering - 1.0)),
                         _EXACT)
    checks.add_raises('shorted_without_dc', lambda: travelling_wave.Electrode(_smooth_line(), 0.01, 2.2,
                                                                              termination=0.0).response(1e9))
    checks.add_raises('active_line', lambda: travelling_wave.TransmissionLine(1e10, -10.0, 4e-7, 0.0, 1e-10))


def _cascade(line, frequency, period, count, load):
    """Chain matrices (n, 2, 2) of `count` cells, of one cell (half a line, a shunt, half a line) and of half a line."""
    gamma, impedance = line.propagation(frequency), line.characteristic_impedance(frequency)
    half = 0.5 * gamma * period

    def chain(a, b, c, d):
        return np.moveaxis(np.array([[a, b], [c, d]], dtype=complex), -1, 0)
    one = np.ones(frequency.size)
    piece = chain(np.cosh(half), impedance * np.sinh(half), np.sinh(half) / impedance, np.cosh(half))
    cell = piece @ chain(one, 0.0 * one, load.admittance(frequency) * period, one) @ piece
    return np.linalg.matrix_power(cell, count), cell, piece


def _scattering(chain, reference=50.0):
    a, b, c, d = chain[:, 0, 0], chain[:, 0, 1] / reference, chain[:, 1, 0] * reference, chain[:, 1, 1]
    total = a + b + c + d
    passed = np.full_like(a, 2.0)                       # a d - b c = 1
    return np.stack([np.stack([a + b - c - d, passed], -1), np.stack([passed, d + b - c - a], -1)], -2) / total[
        :, None, None]


def check_link_loaded_line(checks):
    """Lines loaded by junctions against the product of the chain matrices of every section."""
    from . import travelling_wave
    line, frequency = _skin_line(), np.array([2e9, 1.5e10, 4e10])
    exact = travelling_wave.series_junction(2e-3, 1.2e-10, fill=0.8)
    shorter = travelling_wave.TransmissionLine(line.frequency[:32], line.resistance[:32], line.inductance[:32],
                                               line.conductance[:32], line.capacitance[:32])         # to 41 GHz
    errors, share = [], []
    for period, count in ((1e-4, 40), (5e-5, 80)):
        segmented = travelling_wave.series_junction(2e-3, 1.2e-10, fill=0.8, period=period)
        loaded = shorter.loaded(segmented)
        whole, cell, piece = _cascade(shorter, frequency, period, count, exact)
        checks.add_error(f'segments_{count}', np.max(np.abs(loaded.s_parameters(frequency, period * count)
                                                            - _scattering(whole))), _EXACT)
        # light past the junctions: the mean of their voltages, from the source voltage 1 V behind 40 ohm to 30 ohm
        electrode = travelling_wave.Electrode(loaded, period * count, 3.8, 40.0, 30.0)
        a, b, c, d = whole[:, 0, 0], whole[:, 0, 1], whole[:, 1, 0], whole[:, 1, 1]
        state = np.stack([a + b / 30.0, c + d / 30.0], axis=-1)
        state = state / (state[:, :1] + 40.0 * state[:, 1:])                     # (V, I) at the source end
        total = 0.0
        for k in range(count):
            middle = np.linalg.solve(piece, state[..., None])[:, 0, 0]
            total = total + middle * np.exp(2j * math.pi * frequency * 3.8 / C0 * (k + 0.5) * period) / count
            state = np.linalg.solve(cell, state[..., None])[..., 0]
        difference = np.abs(electrode.transfer(frequency) - total * exact.transfer(frequency))
        errors.append(float(difference[-1]))
        share.append(float(np.abs(loaded.propagation(4e10)) * period) ** 2)
    checks.add_bound('segments_mean', errors[0], share[0] / 6.0)
    checks.add_bound('segments_order', errors[0] / errors[1], 3.5, at_least=True)
    whole, _, _ = _cascade(line, frequency, 1e-6, 4000, exact)
    checks.add_error('continuous', np.max(np.abs(line.loaded(exact).s_parameters(frequency, 4e-3)
                                                 - _scattering(whole))), _CONTINUOUS)
    table = np.geomspace(1e8, 1.5e11, 60)
    admittance = exact.admittance(table)
    tabulated = travelling_wave.tabulated_load(table, admittance.real, admittance.imag / (2.0 * math.pi * table))
    checks.add_error('tabulated', np.max(np.abs(tabulated.admittance(table) / admittance - 1.0)), _EXACT)
    checks.add_raises('long_period', lambda: line.loaded(travelling_wave.series_junction(2e-3, 1.2e-10, period=1e-3)))
    checks.add_raises('loaded_twice', lambda: line.loaded(exact).loaded(exact))


def _moving_average(drive, period, time, delay):
    """Mean of drive(t - s) over s from 0 to delay (negative: a lead)."""
    nodes, weights = np.polynomial.legendre.leggauss(40)
    lag = 0.5 * delay * (nodes + 1.0)
    return np.sum(0.5 * weights * drive((time[:, None] - lag) % period), axis=1)


def check_link_electrode_in_time(checks):
    """The response as a filter of PhaseSection; causality and band of tables."""
    from . import modulators, signals, travelling_wave
    period, size = 1e-9, 512
    time = np.arange(size) * period / size

    def drive(t):
        return np.exp(4.0 * (np.cos(2.0 * math.pi / period * t) - 1.0))
    for name, group in (('slower', 1.9), ('faster', 2.6)):                       # the line, 2.2, than the light
        electrode = travelling_wave.Electrode(_smooth_line(), 0.02, group)
        section = modulators.PhaseSection((0.1, 0.7), response=electrode.time_response())
        found = -np.angle(section.modulate(np.ones(size, dtype=complex), drive(time), period / size))
        expected = 0.1 + 0.7 * _moving_average(drive, period, time, (2.2 - group) * 0.02 / C0)
        checks.add_error(f'line_{name}', np.max(np.abs(found - expected)), _EXACT)
    short = travelling_wave.Electrode(_smooth_line(highest=2e10), 1e-3, 2.3)
    square = np.where(np.arange(size) % 128 < 64, 1.0, -1.0)                     # 4 GHz
    checks.add_raises('beyond_table', lambda: signals.filtered(square, period / size, short.time_response()))

    exact = signals.second_order(3e10)
    table = np.linspace(1e9, 3.01e11, 151)
    response = signals.tabulated_response(table, 0.4 * exact(table))
    checks.add_raises('beyond_response_table', lambda: signals.filtered(
        square, period / size, signals.tabulated_response(table[:12], exact(table[:12]))))
    points = np.linspace(0.0, 2.9e11, 333)
    checks.add_error('tabulated', np.max(np.abs(response(points) - exact(points))), _SPLINE)
    checks.add_raises('other_sign', lambda: signals.tabulated_response(table, exact(table).conj()))
    # reversed, 0.23 of its energy is older than the 10 ps that are not counted
    checks.add_bound('causal_share', signals.anticausal_share(exact, 3e11), 1e-3)
    checks.add_bound('anticausal_share', signals.anticausal_share(lambda f: exact(f).conj(), 3e11), 0.1, at_least=True)


def check_link_electrode_verilog_a(checks):
    """Rational fits and the module of a section under an electrode, read by the evaluator."""
    from . import modulators, rational, signals, travelling_wave
    from .selftests_verilog_a import VerilogModule
    from .verilog_a import electrode_section_verilog_a, phase_section_verilog_a
    points, exact = np.linspace(0.0, 6e10, 97), signals.second_order(3e10)
    fit = rational.rational_response(exact, 6e10, tolerance=1e-8)
    checks.add('two_poles', fit.poles.size == 2, int(fit.poles.size))
    checks.add_error('two_poles_beyond', np.max(np.abs(fit(3.0 * points) - exact(3.0 * points))), 1e-6)
    line = _skin_line().loaded(travelling_wave.series_junction(2e-3, 1.2e-10, fill=0.8))
    electrode = travelling_wave.Electrode(line, 4e-3, 3.8, 45.0, 40.0)
    checks.add_raises('too_few_poles', lambda: electrode.port_fit(4e10, most_poles=1))

    seen, admittance = electrode.port_fit(4e10)
    points = np.linspace(0.0, 4e10, 301)
    delay = np.exp(-2j * math.pi * points * seen.delay)
    checks.add_error('transfer_error_stated',
                     np.max(np.abs(seen(points) - electrode.port_transfer(points) * delay)) / seen.error, 1.05)
    checks.add_error('admittance_error_stated',
                     np.max(np.abs(admittance(points) - electrode.input_admittance(points))) / admittance.error, 1.05)
    checks.add_bound('admittance_passive', np.min(admittance(np.geomspace(1e6, 1e13, 500)).real), 0.0, at_least=True)
    checks.add_relative('transfer_at_dc', seen(0.0).real, electrode.port_transfer(0.0).real, _EXACT)

    section = modulators.PhaseSection((0.2, 0.7), loss_db=1.0)
    module = VerilogModule(electrode_section_verilog_a('travelling', section, electrode, highest=4e10))
    held = {'p': 0.0, 'n': 0.0, 'in_re': 1.0, 'in_im': 0.0}
    volts = module.solve({**held, 'p': 1.3})
    light = volts['out_re'] + 1j * volts['out_im']
    expected = section.transmission(1.3 * electrode.port_transfer(0.0).real)
    checks.add_error('light_at_dc', abs(light - expected), _EXACT)
    volts = module.solve(held)
    carrier = section.transmission(0.0)
    for frequency in (1e8, 1.1e10, 3.7e10):
        nodes, current = module.small_signal(volts, 'p', frequency)
        voltage = (nodes['out_re'] + 1j * nodes['out_im']) / (-0.7j * carrier)
        checks.add_error(f'light_{frequency:g}', abs(voltage - seen(frequency)), _EVALUATED)
        checks.add_error(f'current_{frequency:g}', abs(current - admittance(frequency)), _EVALUATED)
    checks.add_raises('plain_export_refuses', lambda: phase_section_verilog_a(
        'plain', modulators.PhaseSection((0.0, 0.7), response=electrode.response)))
    checks.add_raises('two_responses', lambda: electrode_section_verilog_a(
        'twice', modulators.PhaseSection((0.0, 0.7), response=signals.first_order(3e10)), electrode))


def check_link_line_matrices(checks):
    """Reduction of conductor matrices to one mode; tables that do not fit."""
    from . import line_extraction
    omega = 2.0 * math.pi * 1e10
    # three round wires in a row, spacing d, radius r, inside a far shield of radius D (partial inductances)
    distance = np.array([[1.0, 10.0, 20.0], [10.0, 1.0, 10.0], [20.0, 10.0, 1.0]])
    impedance = np.diag([3.0, 7.0, 3.0]) + 1j * omega * MU0 / (2.0 * math.pi) * np.log(1e3 / distance)
    names = ['left', 'middle', 'right']
    expected = 7.0 + 1.5 + 1j * omega * MU0 / (2.0 * math.pi) * (
        math.log(1e3) - 2.0 * math.log(100.0) + 0.5 * (math.log(1e3) + math.log(50.0)))
    found = line_extraction.loop_impedance(names, impedance, 'middle', ('left', 'right'))
    checks.add_error('coplanar_impedance', abs(found / expected - 1.0), _EXACT)
    expected = 6.0 + 2j * omega * MU0 / (2.0 * math.pi) * math.log(20.0)
    found = line_extraction.loop_impedance(names, impedance, 'left', 'right', 'middle')
    checks.add_error('pair_impedance', abs(found / expected - 1.0), _EXACT)

    def maxwell(between, ends, shield):
        matrix = -np.array([[0.0, between, ends], [between, 0.0, between], [ends, between, 0.0]], dtype=complex)
        return matrix + np.diag(np.array(shield) - matrix.sum(axis=1))
    floating, held = maxwell(3.0 + 1j, 1.0, (0.0, 0.0, 0.0)), maxwell(3.0 + 1j, 1.0, (0.5, 0.2, 0.5))
    checks.add_error('coplanar_admittance', abs(line_extraction.loop_admittance(
        names, floating, 'middle', ('left', 'right')) - (6.0 + 2j)), _EXACT)
    checks.add_error('shielded_admittance', abs(line_extraction.loop_admittance(
        names, held, 'middle', ('left', 'right')) - (6.0 + 2j + 1.0 / (1.0 / 0.2 + 1.0))), _EXACT)
    checks.add_error('pair_admittance', abs(line_extraction.loop_admittance(
        names, floating, 'left', 'right', 'middle') - (1.0 + 0.5 * (3.0 + 1j))), _EXACT)
    checks.add_raises('no_reference', lambda: line_extraction.loop_admittance(names, floating, 'middle', (),
                                                                              ('left', 'right')))
    checks.add_raises('conductor_left_out', lambda: line_extraction.loop_admittance(names, held, 'middle', 'left'))
    lopsided = held * np.array([[2.0], [1.0], [1.0]])
    checks.add_raises('mixed_mirrors', lambda: line_extraction.loop_admittance(names, lopsided, 'middle',
                                                                               ('left', 'right')))

    # lossless metals in a uniform dielectric: index sqrt(eps), loss of the dielectric alone
    vacuum = 4e-11
    impedances = [{'names': ['s'], 'frequency': f, 'units': ['', '', 'Ohm/m', 'H/m'], 'resistance': [[0.0]],
                   'inductance': [[float(line_extraction.inductance_from_vacuum(vacuum))]]} for f in (2e10, 1e9)]
    static = {'names': ['s'], 'units': ['', '', 'F/m', 'F/m'], 'capacitance': [[4.0 * vacuum]]}
    line = line_extraction.line_from_fields(impedances, static, 's', loss_tangent=0.01)
    wave = 2.0 * np.sqrt(1.0 - 0.01j)
    checks.add_error('static_index', abs(line.index(1e10) / wave.real - 1.0), _EXACT)
    checks.add_error('static_loss', abs(line.propagation(1e10).real / (-wave.imag * 2.0 * math.pi * 1e10 / C0) - 1.0),
                     _EXACT)
    checks.add_raises('whole_device_units', lambda: line_extraction.line_from_fields(
        [{**table, 'units': ['', '', 'Ohm', 'H']} for table in impedances], static, 's'))
    checks.add_raises('no_thickness', lambda: line_extraction.line_from_fields(impedances, [
        {'names': ['s'], 'frequency': f, 'conductance': [[0.0]], 'capacitance': [[1e-10]]} for f in (1e9, 2e10)], 's'))


def check_link_coaxial_section(checks, impedances, admittances, inner, outer, back, conductivity, permittivity, loss):
    """line_from_fields of a solved coaxial line (core radius `inner`, bore `outer`, outside of the shield `back` [m])
    against the Bessel functions of its conductors:
        Z = j omega mu0 / 2 pi ln(b / a) + m rho / (2 pi a) I0(ma) / I1(ma) + m rho / (2 pi b) (I0(mb) K1(mc) +
            K0(mb) I1(mc)) / (I1(mc) K1(mb) - I1(mb) K1(mc)),   m = sqrt(j omega mu0 / rho)
        Y = 2 pi j omega eps0 (eps' - j eps'') / ln(b / a)."""
    from . import line_extraction
    from scipy.special import iv, kv
    line = line_extraction.line_from_fields(impedances, admittances, 'core', 'shield')
    omega = 2.0 * math.pi * line.frequency
    m = np.sqrt(1j * omega * MU0 * conductivity)
    a, b, c = m * inner, m * outer, m * back
    series = 1j * omega * MU0 / (2.0 * math.pi) * math.log(outer / inner)
    series = series + m / (2.0 * math.pi * conductivity) * (
        iv(0, a) / iv(1, a) / inner + (iv(0, b) * kv(1, c) + kv(0, b) * iv(1, c))
        / (iv(1, c) * kv(1, b) - iv(1, b) * kv(1, c)) / outer)
    shunt = 2j * math.pi * omega * EPS0 * (permittivity - 1j * loss) / math.log(outer / inner)
    for name, found, expected in (('resistance', line.resistance, series.real),
                                  ('inductance', line.inductance, series.imag / omega),
                                  ('conductance', line.conductance, shunt.real),
                                  ('capacitance', line.capacitance, shunt.imag / omega)):
        checks.add_error(name, np.max(np.abs(found / expected - 1.0)), _FIELD, found=found.tolist(),
                         expected=np.asarray(expected).tolist())
    gamma, found = np.sqrt(series * shunt), line.propagation(line.frequency)
    checks.add_error('propagation', np.max(np.abs(found / gamma - 1.0)), _FIELD)
    impedance = np.sqrt(series / shunt)
    checks.add_error('characteristic_impedance',
                     np.max(np.abs(line.characteristic_impedance(line.frequency) / impedance - 1.0)), _FIELD)
