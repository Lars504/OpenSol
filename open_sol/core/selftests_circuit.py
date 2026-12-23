"""Self-test checks of the electrical circuit engine (CPU, no model run; dense circuits of <= 10 unknowns): device
Jacobians against central differences and the limiting round trip (circuit_devices), .subckt / .param / .model
parsing (circuit_netlist), the lumped_subckt and FosterNetwork exports read back by ac_sweep (circuit_export,
foster_network), PULSE / PWM values, period means and breakpoints (circuit_sources) with their exact landing in
simulate_transient, analytic transients and operating points (circuit_transient on circuit_mna.CircuitSystem), a
level-1 JFET, an ideal transmission line (circuit_lines) in time, at dc and at a frequency, a voltage-controlled switch
flipped by an ideal gate edge (the switch_event start probe), FieldCircuit with a one-unknown fake field port (circuit)
and ideal edges on the step ends of the field solvers' sub-step loop (sub_steps). The SelfTestCases live in
model.selftests_analytic, which passes its SubChecks.add (core imports no model).

Every tolerance below is set from the expected error of each comparison (round-off, central-difference truncation,
the approximation behind a textbook formula, the local-error tolerance of an adaptive run).

Conventions the checks rely on: a voltage source's branch current I(V) flows from n+ through the source to n-, so
the current a source V<x> pushes into its n+ node is -I(V<x>); Gummel-Poon's Early factor is q1 = 1 / (1 - vbc /
VAF), i.e. IC = IS exp(VBE / VT) (1 + VCB / VAF) in forward activity (VCB, not VCE: SPICE's form)."""
import math

import numpy as np

# --- tolerances (see the module docstring) ---------------------------------------------------------------------------
_FD_STEP = 1e-6               # [V] central-difference step: truncation ~ (h / N VT)^2 / 6 ~ 3e-10, round-off ~ eps |V| / h
#                               ~ 1e-10 of max |J| (charges / currents of volts over 1 uV)
_JACOBIAN_RTOL = 1e-5         # entrywise, relative to |J_ij| + _JACOBIAN_FLOOR max |J|
_JACOBIAN_FLOOR = 1e-4        # zero entries: absolute 1e-9 max |J|, above that round-off
_JACOBIAN_GMIN = 1e-9         # [S] gmin of the derivative checks (its terms are differentiated too)
_BALANCE_RTOL = 1e-9          # currents / Jacobian rows and columns summing to zero (round-off)
_ROUND_TRIP_RTOL = 1e-10      # limited evaluation = linearisation of the evaluation at the limited point
_EXACT_RTOL = 1e-9            # comparisons of the same linear equations written differently (round-off)
_EXPORT_RTOL = 1e-9           # %.12g numbers of the exported text
_DC_RTOL = 1e-6               # Newton operating points against closed forms (quadratic convergence, gmin 1e-12)
_BIAS_RTOL = 1e-5             # self-biased JFET: the last Newton update (<= 1e-3) squared (~1e-6)
_LAMBERT_RTOL = 1e-4          # diode + R: Newton reltol 1e-3 stops one quadratic step early (~1e-5 in V)
_GMIN_ATOL = 1e-11            # [A] gmin 1e-12 S across junctions / the channel at a few volts
_SOURCE_RTOL = 1e-12          # waveform values, period means (exact trapezoid of piecewise-linear values), corners
_LANDING_RTOL = 1e-12         # recorded step times against the source corners (relative to t_end)
_BE_RATIO = (1.6, 2.4)        # error ratio when halving a fixed step: order 1 -> 2
_BDF2_RATIO = (3.0, 5.0)      # order 2 -> 4 (also TR-BDF2: its two backward-Euler start steps are O(h^2) too)
_ADAPTIVE_TOLERANCE = 1e-4    # local-error tolerance of the adaptive RC / RL runs
_ADAPTIVE_ERROR = 2e-3        # their global error relative to the final value
_TAU_RTOL = 5e-3              # RC time constant read from the 1 - 1/e crossing (linear interpolation)
_RECTIFIER_DROP = (0.5, 1.0)  # [V] Vp - peak of the half-wave rectifier (diode drop at 10 mA .. 1 A, IS 1e-14)
_RIPPLE_RTOL = 0.3            # rectifier ripple vs I / (f C) (the formula ignores the exponential decay, ~10 %)
_BUCK_AVERAGE_RTOL = 0.02     # buck average output vs D Vin - (1 - D) Vd - D RON I
_BUCK_RIPPLE_RTOL = 0.1       # inductor ripple vs (Vin - RON I - Vout) D T / L (output ripple ignored)
_STEP_END_RTOL = 1.5e-2       # R-L at 12 fixed BDF2 steps per period, restarted at every edge: 0.6 % (source edges),
#                               1.0 % (switch edges) of the peak current; without the restarts 5.7 % and 2.0 %, with
#                               the edge read one step early 8.6 %
_LINE_DELAY = 1e-9           # [s] TD of the transmission line checks (Z0 = 50 ohm)
_LINE_SMOOTH = 1.1            # x (omega h)^2 / 8, the error of reading a sine linearly between steps h
_TINY = 1e-300


# --- small helpers ----------------------------------------------------------------------------------------------------

def _close(add, name, value, expected, rtol, atol=0.0):
    """Sub-check |value - expected| <= rtol |expected| + atol (non-finite fails)."""
    value, expected = float(value), float(expected)
    error = abs(value - expected)
    add(name, bool(math.isfinite(value) and error <= rtol * abs(expected) + atol), value, expected=expected,
        error=error, rtol=rtol, atol=atol)


def _relative_max(values, expected) -> float:
    """max |values - expected| / max |expected| (arrays of any shape; complex allowed)."""
    values, expected = np.asarray(values), np.asarray(expected)
    return float(np.max(np.abs(values - expected)) / max(float(np.max(np.abs(expected))), _TINY))


def _raises(add, name, function, exceptions=ValueError):
    """Sub-check that function() raises one of `exceptions` (its message recorded)."""
    try:
        function()
    except exceptions as exc:
        add(name, True, str(exc))
        return
    add(name, False, 'nothing raised')


def _trapezoid(times, values) -> float:
    times, values = np.asarray(times, dtype=np.float64), np.asarray(values, dtype=np.float64)
    return float(0.5 * np.sum((values[1:] + values[:-1]) * np.diff(times)))


def _window_mean(times, values, t0, t1) -> float:
    """Mean over [t0, t1] of the piecewise-linear interpolant of recorded points."""
    inside = times[(times > t0) & (times < t1)]
    grid = np.concatenate(([t0], inside, [t1]))
    return _trapezoid(grid, np.interp(grid, times, values)) / (t1 - t0)


def _window(times, values, t0, t1) -> np.ndarray:
    return np.asarray(values)[(times >= t0) & (times <= t1)]


def _lambert_w_log(log_x) -> float:
    """W(x) of x = exp(log_x) > e by Halley iterations on w + ln w = log_x (no overflow for large x)."""
    w = log_x - math.log(log_x)
    for _ in range(8):
        g = w + math.log(w) - log_x
        dg = 1.0 + 1.0 / w
        d2g = -1.0 / (w * w)
        w -= 2.0 * g * dg / (2.0 * dg * dg - g * d2g)
    return w


# --- 1. device Jacobians and limiting ------------------------------------------------------------------------------

def _jacobian_error(analytic, numeric) -> float:
    scale = max(float(np.max(np.abs(analytic))), float(np.max(np.abs(numeric))), _TINY)
    return float(np.max(np.abs(numeric - analytic) / (np.abs(analytic) + _JACOBIAN_FLOOR * scale)))


def _check_jacobians(add, name, evaluator, model, v):
    """Conductance / capacitance vs central differences of current / charge (one batched evaluation of the 2n shifted
    points), and currents / Jacobian rows and columns summing to zero."""
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    exact = evaluator(v, model, gmin=_JACOBIAN_GMIN)
    batch = evaluator(v + _FD_STEP * np.concatenate((np.eye(n), -np.eye(n))), model, gmin=_JACOBIAN_GMIN)
    for label, values, jacobian in (('conductance', batch.current, exact.conductance),
                                    ('capacitance', batch.charge, exact.capacitance)):
        numeric = (values[:n] - values[n:]).T / (2.0 * _FD_STEP)
        error = _jacobian_error(np.asarray(jacobian), numeric)
        add(f'{name}_{label}', error <= _JACOBIAN_RTOL, error, tolerance=_JACOBIAN_RTOL)
    current, conductance = np.asarray(exact.current), np.asarray(exact.conductance)
    scale = max(float(np.max(np.abs(conductance))), _TINY)
    balance = max(abs(float(np.sum(current))) / max(float(np.max(np.abs(current))), _TINY),
                  float(np.max(np.abs(conductance.sum(axis=0)))) / scale,
                  float(np.max(np.abs(conductance.sum(axis=1)))) / scale)
    add(f'{name}_balanced', balance <= _BALANCE_RTOL, balance, tolerance=_BALANCE_RTOL)


def _terminal_voltages(device, junctions, polarity) -> np.ndarray:
    """Terminal voltages (DEVICE_TERMINALS order, source / emitter / cathode at 0) giving normalised junctions."""
    j = np.asarray(junctions, dtype=np.float64)
    if device == 'diode':
        v = (j[0], 0.0)
    elif device == 'mosfet':
        v = (j[1], j[0], 0.0, j[2])                 # (drain, gate, source, bulk) of (vgs, vds, vbs)
    elif device == 'jfet':
        v = (j[0] - j[1], j[0], 0.0)                # (drain, gate, source) of (vgs, vgd)
    else:
        v = (j[0] - j[1], j[0], 0.0)                # (collector, base, emitter) of (vbe, vbc)
    return polarity * np.array(v)


def _check_round_trip(add, name, evaluator, model, junctions, limit_from):
    """Limiting from limit_from to junctions: limited, equal to the evaluation at the limited point linearised back to
    the actual voltages, different from the unlimited value; at convergence (limit_from = the unlimited junctions)
    bit-identical to the unlimited evaluation."""
    v = _terminal_voltages(model.device, junctions, model.polarity)
    limited = evaluator(v, model, limit_from=np.asarray(limit_from, dtype=np.float64))
    add(f'{name}_limited', bool(np.any(limited.limited)), np.asarray(limited.junctions).tolist())
    v_limited = _terminal_voltages(model.device, limited.junctions, model.polarity)
    base = evaluator(v_limited, model)
    shift = v - v_limited
    error = max(_relative_max(limited.current, base.current + base.conductance @ shift),
                _relative_max(limited.charge, base.charge + base.capacitance @ shift) if np.any(base.charge) else 0.0,
                _relative_max(limited.conductance, base.conductance))
    add(f'{name}_linearised_back', error <= _ROUND_TRIP_RTOL, error, tolerance=_ROUND_TRIP_RTOL)
    unlimited = evaluator(v, model)
    gap = _relative_max(limited.current, unlimited.current)
    add(f'{name}_differs_before_convergence', gap > 1e-6, gap)
    converged = evaluator(v, model, limit_from=unlimited.junctions)
    same = (not np.any(converged.limited)
            and all(np.array_equal(getattr(converged, field), getattr(unlimited, field))
                    for field in ('current', 'conductance', 'charge', 'capacitance', 'junctions')))
    add(f'{name}_exact_at_convergence', same)


def check_circuit_device_jacobians(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_devices import (THERMAL_VOLTAGE, bjt, diode, junction_vcrit, make_model, mosfet, pnjlim)

    diode_model = make_model('d', {'IS': 1e-14, 'N': 1.5, 'BV': 5.0, 'IBV': 1e-3, 'CJO': 1e-12, 'VJ': 0.8,
                                   'M': 0.4, 'FC': 0.5, 'TT': 5e-9})
    for label, v in (('forward', (0.95, 0.3)),        # vd 0.65 (depletion C beyond FC VJ, linear branch)
                     ('small_forward', (0.15, 0.05)),
                     ('reverse', (-1.5, 0.5)),
                     ('breakdown', (0.0, 5.05))):
        _check_jacobians(add, f'diode_{label}', diode, diode_model, v)

    mos = {'VTO': 0.7, 'KP': 1e-4, 'W': 10e-6, 'L': 1e-6, 'LAMBDA': 0.05, 'GAMMA': 0.4, 'PHI': 0.7, 'CGSO': 1e-10,
           'CGDO': 1e-10, 'CBD': 2e-15, 'CBS': 3e-15, 'BODY': 1, 'BIS': 1e-14, 'BN': 1.0, 'BTT': 1e-9}
    nmos = make_model('nmos', mos)
    pmos = make_model('pmos', dict(mos, VTO=-0.7))
    regions = (('cutoff', (1.2, 0.5, 0.2, 0.0)),            # vgs 0.3 < vth 0.745
               ('linear', (0.4, 2.2, 0.2, -0.3)),           # vgst 1.2 > vds 0.2
               ('saturation', (2.2, 1.7, 0.2, -0.1)),       # vgst 0.74 < vds 2.0
               ('swapped_linear', (-0.1, 2.0, 0.2, -0.6)),  # vds -0.3: drain and source swap
               ('swapped_saturation', (-1.8, 0.7, 0.2, -2.3)))
    for label, v in regions:
        _check_jacobians(add, f'nmos_{label}', mosfet, nmos, v)
        _check_jacobians(add, f'pmos_{label}', mosfet, pmos, -np.asarray(v))

    bjt_parameters = {'IS': 1e-15, 'BF': 100.0, 'BR': 2.0, 'VAF': 50.0, 'IKF': 0.05, 'CJE': 1e-12, 'CJC': 0.5e-12,
                      'TF': 1e-10, 'TR': 1e-8}
    npn = make_model('npn', bjt_parameters)
    pnp = make_model('pnp', bjt_parameters)
    for label, v in (('forward', (3.2, 0.9, 0.2)),        # vbe 0.7, vbc -2.3
                     ('reverse', (0.2, 0.9, 3.2)),        # vbe -2.3, vbc 0.7
                     ('saturation', (0.3, 0.95, 0.2))):   # vbe 0.75, vbc 0.65
        _check_jacobians(add, f'npn_{label}', bjt, npn, v)
        _check_jacobians(add, f'pnp_{label}', bjt, pnp, -np.asarray(v))

    # SPICE3 pnjlim: a large step above vcrit becomes logarithmic
    vt = THERMAL_VOLTAGE
    plain = make_model('d', {'IS': 1e-14})
    limited_value, active = pnjlim(1.2, 0.3, vt, junction_vcrit(1e-14, vt))
    add('pnjlim_active', bool(active))
    _close(add, 'pnjlim_log_step', limited_value, 0.3 + vt * math.log(1.0 + 0.9 / vt), _SOURCE_RTOL)
    small = diode((0.62, 0.0), plain, limit_from=(0.62 - vt,))
    add('pnjlim_small_step_untouched', not bool(small.limited)
        and np.array_equal(small.current, diode((0.62, 0.0), plain).current))
    _check_round_trip(add, 'round_trip_diode', diode, plain, (1.2,), (0.3,))
    _check_round_trip(add, 'round_trip_diode_breakdown', diode, make_model('d', {'BV': 5.0}), (-5.6,), (-5.0,))
    _check_round_trip(add, 'round_trip_nmos', mosfet, nmos, (6.0, 5.0, -0.2), (1.0, 0.5, -0.2))
    _check_round_trip(add, 'round_trip_npn', bjt, npn, (0.9, -1.0), (0.3, -2.0))


# --- 2. netlist: subcircuits, parameters, models ---------------------------------------------------------------------

_SUBCKT_NETLIST = """* two diode stages from one .subckt (a parameter override, a global parameter inside)
.param RTOP=1k
.model dm D(IS=1e-14 N=1.2)
.subckt stage in out PARAMS: RS=2k
R1 in mid {RS}
D1 mid out dm
R2 out 0 RTOP
.ends stage
V1 a 0 DC 5
X1 a b stage RS=500
X2 b c stage
R9 c 0 3k
"""
_FLAT_NETLIST = """* the same circuit written flat
.model dm D(IS=1e-14 N=1.2)
V1 a 0 DC 5
R11 a m1 500
D11 m1 b dm
R12 b 0 1k
R21 b m2 2k
D21 m2 c dm
R22 c 0 1k
R9 c 0 3k
"""
_FLAT_NODES = {'a': 'a', 'X1.mid': 'm1', 'b': 'b', 'X2.mid': 'm2', 'c': 'c'}


# three equal inductors, k13 and k12 = k23 given
_COUPLED_NETLIST = ('V1 a 0 1\nL1 a 0 1m\nL2 b 0 1m\nL3 c 0 1m\nR2 b 0 1\nR3 c 0 1\nK13 L1 L3 {0}\n'
                    'K12 L1 L2 {1}\nK23 L2 L3 {1}\n')


def check_circuit_netlist(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_netlist import parse_netlist
    from .circuit_transient import operating_point
    from .model_check import ModelCheck

    netlist = parse_netlist(_SUBCKT_NETLIST, 'subckt')
    names = [element.name for element in netlist.elements]
    add('flattened_names', names == ['V1', 'X1.R1', 'X1.D1', 'X1.R2', 'X2.R1', 'X2.D1', 'X2.R2', 'R9'], names)
    kinds = ''.join(element.kind for element in netlist.elements)
    add('flattened_kinds', kinds == 'VRDRRDRR', kinds)
    add('flattened_nodes', tuple(netlist.nodes) == tuple(_FLAT_NODES), list(netlist.nodes))
    values = {element.name: element.value for element in netlist.elements if element.kind == 'R'}
    add('subckt_parameter_override', values['X1.R1'] == 500.0, values['X1.R1'])
    add('subckt_parameter_default', values['X2.R1'] == 2000.0, values['X2.R1'])
    add('global_parameter_inside_subckt', values['X1.R2'] == 1000.0 and values['X2.R2'] == 1000.0,
        [values['X1.R2'], values['X2.R2']])
    flattened = operating_point(_SUBCKT_NETLIST, label='subckt')['node_voltages']
    flat = operating_point(_FLAT_NETLIST, label='flat')['node_voltages']
    error = max(abs(flattened[node] - flat[other]) for node, other in _FLAT_NODES.items()) / max(abs(v) for v in
                                                                                                flat.values())
    add('subckt_operating_point_equals_flat', error <= _EXACT_RTOL, error, tolerance=_EXACT_RTOL,
        voltages={node: flattened[node] for node in _FLAT_NODES})
    add('operating_point_diodes_conduct', 0.4 < flat['m1'] - flat['b'] < 1.0 and 0.4 < flat['m2'] - flat['c'] < 1.0,
        [flat['m1'] - flat['b'], flat['m2'] - flat['c']])

    # .param substitution: numbers, earlier parameters, {name} and bare names inside a waveform
    params = parse_netlist('.param VH=3 RL=2k CL=1n CX=CL\nV1 a 0 PULSE(0 {VH} 1u 1n 1n 5u 10u)\n'
                           'V2 c 0 PWM(0 VH 100k 0.5)\nR1 a b RL\nC1 b 0 {CX}\nR2 c 0 RL\n', 'params')
    by_name = {element.name: element for element in params.elements}
    add('param_value', by_name['R1'].value == 2000.0, by_name['R1'].value)
    add('param_chain_braced', by_name['C1'].value == 1e-9, by_name['C1'].value)
    add('param_in_waveform_braced', by_name['V1'].source.pulse[1] == 3.0, list(by_name['V1'].source.pulse))
    add('param_in_waveform_bare', by_name['V2'].source.pwm[1] == 3.0, list(by_name['V2'].source.pwm))

    good_model = '.model m1 D(IS=1e-14)\n'
    body = 'V1 a 0 1\nR1 a b 1k\n'
    for label, text in (
            ('model_unknown_parameter', '.model m1 D(XYZ=1)\n' + body + 'D1 b 0 m1\n'),
            ('model_out_of_bounds', '.model m1 D(N=1000)\n' + body + 'D1 b 0 m1\n'),
            ('model_unknown_type', '.model m1 FOO(IS=1)\n' + body + 'D1 b 0 m1\n'),
            ('model_missing', body + 'D1 b 0 m2\n'),
            ('model_wrong_device', good_model + body + 'M1 b a 0 0 m1\n'),
            ('model_defined_twice', good_model + '.model M1 D\n' + body + 'D1 b 0 m1\n'),
            ('model_inside_subckt', '.subckt s p q\n.model m1 D\nD1 p q m1\n.ends\n' + body),
            ('param_unknown', 'V1 a 0 1\nR1 a 0 RX\n'),
            ('subckt_undeclared_override', '.subckt s p q PARAMS: RS=1\nR1 p q {RS}\n.ends\n' + body
             + 'X1 b 0 s RQ=2\n'),
            ('subckt_pin_count', '.subckt s p q\nR1 p q 1\n.ends\n' + body + 'X1 a b 0 s\n'),
            ('unknown_card', body + '.tran 1u 1m\n'),
            ('couplings_not_passive', _COUPLED_NETLIST.format(-0.9, 0.9))):   # smallest eigenvalue 1 - 2 x 0.9 = -0.8
        _raises(add, f'refuses_{label}', lambda text=text, label=label: parse_netlist(text, label))
    reports = []
    netlist = parse_netlist(_COUPLED_NETLIST.format(-0.9, 0.9), 'k', ModelCheck('warning', reports.append))
    add('couplings_not_passive_overridden', len(netlist.couplings) == 3 and len(reports) == 1, reports)
    divider = parse_netlist('V1 a 0 1\nR1 a b 1k\nR2 b 0 -500\n', 'divider', ModelCheck('warning', reports.append))
    voltage = operating_point(divider)['node_voltages']['b']   # -500 / (1000 - 500)
    add('negative_resistor_overridden', abs(voltage + 1.0) <= _EXACT_RTOL and len(reports) == 2, voltage,
        tolerance=_EXACT_RTOL)
    for label, factors in (('same_sign', (0.9, 0.9)), ('perfect', (1.0, 1.0))):   # eigenvalues >= 0.1 and >= 0
        couplings = parse_netlist(_COUPLED_NETLIST.format(*factors), label).couplings
        add(f'accepts_couplings_{label}', len(couplings) == 3, len(couplings))


# --- 3. lumped export read back ------------------------------------------------------------------------------------

def check_circuit_export(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_export import lumped_subckt
    from .circuit_transient import ac_sweep

    frequencies = np.array([50.0, 5e3])
    omega = 2.0 * math.pi * frequencies
    # 'pair': coupled windings with mutual (eddy) resistance -> R, H via 0 V sense sources, L, K
    resistance = np.array([[2.0, 0.3], [0.3, 1.5]])
    inductance = np.array([[1e-3, 4e-4], [4e-4, 2e-3]])
    text = lumped_subckt('coils', ('a', 'b'), 'pair', resistance=resistance, inductance=inductance)
    add('pair_writes_h_and_k', any(line.startswith('H') for line in text.splitlines())
        and any(line.startswith('K') for line in text.splitlines()), text)
    measured = np.empty((frequencies.size, 2, 2), dtype=np.complex128)
    for j, driven in enumerate(('a', 'b')):
        sweep = ac_sweep(text + f'I1 0 {driven}_p AC 1\nX1 a_p 0 b_p 0 coils\n', frequencies, label='pair')
        for i, port in enumerate(('a', 'b')):
            measured[:, i, j] = sweep['node_voltages'][f'{port}_p']   # 1 A into port j: V_i = Z_ij
    expected = resistance[None] + 1j * omega[:, None, None] * inductance[None]
    error = _relative_max(measured, expected)
    add('pair_impedance_round_trip', error <= _EXPORT_RTOL, error, tolerance=_EXPORT_RTOL)

    # 'node': a 3-terminal Maxwell C (and G) matrix -> branch C / R to the reference and between terminals
    capacitance = np.array([[3e-12, -1e-12, -0.5e-12], [-1e-12, 2.5e-12, -0.8e-12], [-0.5e-12, -0.8e-12, 2e-12]])
    conductance = np.array([[1e-3, -2e-4, -1e-4], [-2e-4, 8e-4, -3e-4], [-1e-4, -3e-4, 6e-4]])
    text = lumped_subckt('net3', ('p1', 'p2', 'p3'), 'node', capacitance=capacitance, conductance=conductance)
    measured = np.empty((frequencies.size, 3, 3), dtype=np.complex128)
    for j in range(3):
        sources = ''.join(f'V{k + 1} p{k + 1} 0 DC 0 AC {1 if k == j else 0}\n' for k in range(3))
        sweep = ac_sweep(text + sources + 'X1 p1 p2 p3 0 net3\n', frequencies, label='node')
        for k in range(3):
            measured[:, k, j] = -sweep['branch_currents'][f'I(V{k + 1})']   # current into terminal k
    expected = conductance[None] + 1j * omega[:, None, None] * capacitance[None]
    error = _relative_max(measured, expected)
    add('node_admittance_round_trip', error <= _EXPORT_RTOL, error, tolerance=_EXPORT_RTOL)


def check_foster_network(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_export import lumped_subckt
    from .circuit_transient import ac_sweep
    from .foster_network import FosterNetwork

    tau = np.array([0.0, 2e-6, 3e-4, 1e-2])
    gains = np.array([[0.1, 1.0, 3.0, 5.0], [0.0, -0.5, 1.0, 5.5], [0.2, 0.0, -0.3, 2.0]])   # mutual: both signs
    frequencies = np.array([0.0, 20.0, 1e3, 1e5])
    modal = 1.0 / (1.0 + 2j * math.pi * frequencies[:, None] * tau)
    for ports in (1, 3):                                            # the RC chain and the modal form
        names = ('a', 'b', 'c')[:ports]
        network = FosterNetwork(names, gains[:ports], tau)
        pins = ' '.join(f'{name}_p' for name in names)
        for label, text, expected in (
                ('foster', network.subckt('net'), np.einsum('ik,fk,jk->fij', network.gains, modal, network.gains)),
                ('resistance', lumped_subckt('net', names, 'node', resistance=network.resistance),
                 np.broadcast_to(network.resistance, (frequencies.size, ports, ports)))):
            measured = np.empty(expected.shape, dtype=np.complex128)
            for j, driven in enumerate(names):                      # 1 A into port j: V_i = Z_ij
                sweep = ac_sweep(text + f'I1 0 {driven}_p AC 1\nX1 {pins} 0 net\n', frequencies, label=label)
                for i, port in enumerate(names):
                    measured[:, i, j] = sweep['node_voltages'][f'{port}_p']
            error = _relative_max(measured, expected)
            add(f'{label}_{ports}_ports', error <= _EXPORT_RTOL, error, tolerance=_EXPORT_RTOL)
    settled = _relative_max(network.impedance([1.0])[0], network.resistance)
    add('settles_at_the_resistance', settled <= 1e-14, settled, tolerance=1e-14)


_LADDER_TOLERANCE = 1.3e-2   # 10 cells of theta = 2 pi / 20, each theta^3 / 24 off in phase


def check_coupled_lines(add):
    """transmission_lines.CoupledLines of two unlike lossy lines: S parameters against the matrix exponential of the
    line equations, and the ladder subcircuit's open-circuit impedances against them. add as check_foster_network."""
    import scipy.linalg
    from .circuit_transient import ac_sweep
    from .touchstone import s_to_z
    from .transmission_lines import CoupledLines

    frequency = np.array([1e6, 1e9, 1e10])
    root = np.sqrt(frequency / 1e9)[:, None, None]
    lines = CoupledLines(
        ('a', 'b'), frequency, root * np.array([[60.0, 12.0], [12.0, 90.0]]),
        np.array([[4e-7, 1e-7], [1e-7, 5e-7]]) + 1e-8 / root * np.eye(2),
        (frequency / 1e9)[:, None, None] * np.array([[0.02, -0.004], [-0.004, 0.03]]),
        np.broadcast_to(np.array([[1.2e-10, -3e-11], [-3e-11, 1.6e-10]]), (3, 2, 2)))
    length = 4e-3                                                   # half a wavelength at the last frequency
    impedance = s_to_z(lines.s_parameters(length, 40.0), 40.0)
    expected = np.empty_like(impedance)
    zero = np.zeros((2, 2))
    for f in range(frequency.size):                                 # (V, I)(l) = [[A, B], [C, D]] (V, I)(0)
        chain = scipy.linalg.expm(-length * np.block([[zero, lines.series[f]], [lines.shunt[f], zero]]))
        a, b, c, d = chain[:2, :2], chain[:2, 2:], chain[2:, :2], chain[2:, 2:]
        inverse = np.linalg.inv(c)                                  # I2 = -I(l) flows into the far port
        expected[f] = np.block([[-inverse @ d, -inverse], [b - a @ inverse @ d, -a @ inverse]])
    error = _relative_max(impedance[1:], expected[1:])
    add('s_parameters_against_expm', error <= 1e-9, error, tolerance=1e-9)
    error = _relative_max(impedance[:1], expected[:1])              # nearly open: S -> Z loses digits
    add('s_parameters_low_frequency', error <= 1e-6, error, tolerance=1e-6)
    gamma, voltages = lines.modes
    error = _relative_max(lines.series @ lines.shunt @ voltages, voltages * gamma[:, None, :] ** 2)
    add('modes', error <= 1e-12, error, tolerance=1e-12)
    index = 2
    text, pins = lines.subckt('tline', length, index), ('a_1', 'b_1', 'a_2', 'b_2')
    measured = np.empty((4, 4), dtype=np.complex128)
    for j, driven in enumerate(pins):
        sweep = ac_sweep(text + f"I1 0 {driven} AC 1\nX1 {' '.join(pins)} 0 tline\n", frequency[index:index + 1],
                         label='line ladder')
        measured[:, j] = [sweep['node_voltages'][pin][0] for pin in pins]
    short = np.linalg.inv(measured), np.linalg.inv(impedance[index])
    unit = np.eye(4)
    scattering = [(unit - 40.0 * y) @ np.linalg.inv(unit + 40.0 * y) for y in short]
    error = float(np.max(np.abs(scattering[0] - scattering[1])))
    add('ladder_scattering', error <= _LADDER_TOLERANCE, error, tolerance=_LADDER_TOLERANCE, cells=text.count('Xseries'))


# --- 4. PULSE / PWM values, means, breakpoints and their landing --------------------------------------------------

_LANDING_NETLIST = """* an ideal-edge PULSE and a PWM with finite edges, each into an RC
V1 a 0 PULSE(0 1 1u 0 0 2u 5u)
R1 a b 1k
C1 b 0 1n
V2 p 0 PWM(0 1 200k 0.3 0 0.2u 0.2u)
R2 p q 1k
C2 q 0 1n
"""


def _period_mean(spec, t0, t1) -> float:
    """Mean of a continuous piecewise-linear waveform over [t0, t1] (exact: trapezoid over its corners)."""
    grid = np.unique(np.concatenate(([t0], spec.breakpoints(t0, t1), [t1])))
    return _trapezoid(grid, spec.value(grid)) / (t1 - t0)


def check_circuit_sources(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_mna import CircuitSystem
    from .circuit_netlist import parse_netlist
    from .circuit_sources import SourceSpec, parse_source
    from .circuit_transient import simulate_transient

    # PULSE(v1 v2 td tr tf pw per ncycles): values on every segment, corners of two cycles only
    pulse = SourceSpec(pulse=(0.0, 2.0, 1e-6, 0.5e-6, 1e-6, 2e-6, 6e-6, 2))
    for time, expected in ((0.5e-6, 0.0), (1.25e-6, 1.0), (2e-6, 2.0), (4e-6, 1.0), (5e-6, 0.0), (7.25e-6, 1.0),
                           (8e-6, 2.0), (15e-6, 0.0)):
        _close(add, f'pulse_value_{time * 1e6:g}us', pulse.value(time), expected, 0.0, _SOURCE_RTOL)
    corners = np.array([1.0, 1.5, 3.5, 4.5, 7.0, 7.5, 9.5, 10.5]) * 1e-6
    found = pulse.breakpoints(0.0, 20e-6)
    add('pulse_breakpoints', found.shape == corners.shape and _relative_max(found, corners) <= _SOURCE_RTOL,
        found.tolist())

    # PWM: the carrier-period mean is vlo + d (vhi - vlo) whatever the edges (fixed and sinusoidally sampled duty)
    period = 20e-6
    fixed = SourceSpec(pwm=(0.5, 3.0, 1.0 / period, 0.3, 2e-6, 1e-6, 2e-6, 0.0, 0.0, 0.0))
    for k in (0, 2):
        start = 2e-6 + k * period
        _close(add, f'pwm_fixed_mean_period_{k}', _period_mean(fixed, start, start + period), 0.5 + 0.3 * 2.5,
               _SOURCE_RTOL)
    carrier, modulation, index, phase = 100e3, 5e3, 0.8, 30.0
    sampled = SourceSpec(pwm=(0.0, 1.0, carrier, 0.5, 0.0, 0.2e-6, 0.2e-6, modulation, index, phase))
    for k in (0, 3, 7):
        duty = 0.5 + 0.5 * index * math.sin(2.0 * math.pi * modulation * k / carrier + math.radians(phase))
        _close(add, f'pwm_sine_mean_period_{k}', _period_mean(sampled, k / carrier, (k + 1) / carrier), duty,
               _SOURCE_RTOL)
    # ideal edges: one corner each, left-continuous (the old level at the corner)
    ideal = parse_source(['PWM(0', '1', '100k', '0.25)'], 'ideal')
    found = ideal.breakpoints(0.0, 10e-6)
    edges = np.array([3.75e-6, 6.25e-6])
    add('pwm_ideal_breakpoints', found.shape == edges.shape and _relative_max(found, edges) <= _SOURCE_RTOL,
        found.tolist())
    at = found if found.shape == edges.shape else edges
    levels = [float(ideal.value(t)) for t in (at[0], at[0] + 1e-12, at[1], at[1] + 1e-12)]
    add('pwm_ideal_left_continuous', levels == [0.0, 1.0, 1.0, 0.0], levels)

    # simulate_transient lands on every corner (bit-exact stage times), the jump shows one step later
    t_end = 10e-6
    corners = CircuitSystem(parse_netlist(_LANDING_NETLIST, 'landing'), 'landing').breakpoints(0.0, t_end)
    result = simulate_transient(_LANDING_NETLIST, t_end, max_step=0.5e-6, label='landing')
    times = result.times
    deviation = max(float(np.min(np.abs(times - corner))) for corner in corners) / t_end
    add('transient_lands_on_corners', deviation <= _LANDING_RTOL, deviation, corners=int(corners.size))
    add('transient_times_increase', bool(np.all(np.diff(times) > 0.0))
        and abs(times[-1] - t_end) <= _LANDING_RTOL * t_end, float(times[-1]))
    v_a = result['a']
    for label, corner, before, after in (('rise', 1e-6, 0.0, 1.0), ('fall', 3e-6, 1.0, 0.0)):
        k = int(np.argmin(np.abs(times - corner)))
        add(f'transient_ideal_{label}_left_continuous', abs(v_a[k] - before) <= 1e-12
            and k + 1 < times.size and abs(v_a[k + 1] - after) <= 1e-12, [float(v_a[k]), float(v_a[k + 1])])


# --- 5. analytic transients and operating points ------------------------------------------------------------------

_RC_NETLIST = 'V1 in 0 DC 1\nR1 in out 1k\nC1 out 0 1u\n'          # tau = 1 ms, v(out) = 1 - exp(-t / tau)
_RL_NETLIST = 'V1 in 0 DC 1\nR1 in a 10\nL1 a 0 10m\n'              # tau = 1 ms, I(L1) = 0.1 (1 - exp(-t / tau))
_TAU = 1e-3


def _fixed_step_error(netlist, node, final, scheme, step):
    from .circuit_transient import simulate_transient
    result = simulate_transient(netlist, 2.0 * _TAU, scheme=scheme, max_step=step, adaptive=False, label=scheme)
    t = result.times[-1]
    return abs(float(result[node][-1]) - final * (1.0 - math.exp(-t / _TAU)))


def check_circuit_linear_transients(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_transient import simulate_transient

    for scheme, (low, high) in (('backward_euler', _BE_RATIO), ('bdf2', _BDF2_RATIO), ('tr_bdf2', _BDF2_RATIO)):
        coarse = _fixed_step_error(_RC_NETLIST, 'out', 1.0, scheme, _TAU / 10.0)
        fine = _fixed_step_error(_RC_NETLIST, 'out', 1.0, scheme, _TAU / 20.0)
        ratio = coarse / max(fine, _TINY)
        add(f'rc_{scheme}_order', low <= ratio <= high, ratio, errors=[coarse, fine], expected_range=[low, high])

    rc = simulate_transient(_RC_NETLIST, 3.0 * _TAU, tolerance=_ADAPTIVE_TOLERANCE, label='rc')
    exact = 1.0 - np.exp(-rc.times / _TAU)
    error = float(np.max(np.abs(rc['out'] - exact)))
    add('rc_adaptive_bdf2', error <= _ADAPTIVE_ERROR, error, tolerance=_ADAPTIVE_ERROR, steps=int(rc.times.size))
    tau = float(np.interp(1.0 - math.exp(-1.0), rc['out'], rc.times))
    _close(add, 'rc_time_constant', tau, _TAU, _TAU_RTOL)

    rl = simulate_transient(_RL_NETLIST, 3.0 * _TAU, tolerance=_ADAPTIVE_TOLERANCE, label='rl')
    exact = 0.1 * (1.0 - np.exp(-rl.times / _TAU))
    error = float(np.max(np.abs(rl['I(L1)'] - exact))) / 0.1
    add('rl_adaptive_bdf2', error <= _ADAPTIVE_ERROR, error, tolerance=_ADAPTIVE_ERROR, steps=int(rl.times.size))


def check_circuit_nonlinear_dc(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_devices import THERMAL_VOLTAGE
    from .circuit_transient import operating_point

    vt = THERMAL_VOLTAGE
    # diode + R: I = n VT W(x) / R - IS, x = IS R / (n VT) exp((V + IS R) / (n VT))
    saturation, emission, supply, resistance = 1e-14, 1.0, 5.0, 1e3
    vtn = emission * vt
    log_x = math.log(saturation * resistance / vtn) + (supply + saturation * resistance) / vtn
    w = _lambert_w_log(log_x)
    _close(add, 'lambert_w_residual', w + math.log(w), log_x, 1e-14)
    current = vtn * w / resistance - saturation
    op = operating_point(f'.model dm D(IS={saturation:g} N={emission:g})\nV1 a 0 DC {supply:g}\n'
                         f'R1 a b {resistance:g}\nD1 b 0 dm\n', label='diode_lambert')
    _close(add, 'diode_lambert_current', -op['branch_currents']['I(V1)'], current, _LAMBERT_RTOL)
    _close(add, 'diode_lambert_voltage', op['node_voltages']['b'], supply - current * resistance, _LAMBERT_RTOL)

    # MOSFET level 1 square law (bulk at the source, GAMMA 0): beta = KP W / L = 1e-3
    beta, threshold, lam = 1e-3, 0.7, 0.02
    model = '.model nm NMOS(VTO=0.7 KP=2e-4 W=10u L=2u LAMBDA=0.02)\n.model pm PMOS(VTO=-0.7 KP=2e-4 W=10u L=2u ' \
            'LAMBDA=0.02)\n'
    for label, gate, drain in (('sat_1', 1.2, 3.0), ('sat_2', 1.8, 3.0), ('sat_3', 2.5, 4.0), ('linear', 2.5, 0.3),
                               ('cutoff', 0.5, 3.0)):
        op = operating_point(model + f'VG g 0 DC {gate:g}\nVD d 0 DC {drain:g}\nM1 d g 0 0 nm\n', label=label)
        drain_current = -op['branch_currents']['I(VD)']
        overdrive = gate - threshold
        if overdrive <= 0.0:
            add('mosfet_cutoff', abs(drain_current) <= _GMIN_ATOL, drain_current)
            continue
        if drain >= overdrive:
            expected = 0.5 * beta * overdrive ** 2 * (1.0 + lam * drain)
        else:
            expected = beta * (overdrive - 0.5 * drain) * drain * (1.0 + lam * drain)
        _close(add, f'mosfet_{label}', drain_current, expected, _DC_RTOL, _GMIN_ATOL)
    op = operating_point(model + 'VG g 0 DC -1.8\nVD d 0 DC -3\nM1 d g 0 0 pm\n', label='pmos')
    _close(add, 'pmos_saturation', -op['branch_currents']['I(VD)'], -0.5 * beta * 1.1 ** 2 * (1.0 + lam * 3.0),
           _DC_RTOL, _GMIN_ATOL)

    # BJT forward activity: IC = IS exp(VBE / VT) (1 + VCB / VAF), IB = IS / BF exp(VBE / VT)
    saturation, forward_beta, early = 1e-15, 100.0, 50.0
    for base, collector in ((0.6, 2.0), (0.7, 2.0), (0.7, 5.0)):
        op = operating_point(f'.model qn NPN(IS={saturation:g} BF={forward_beta:g} VAF={early:g})\n'
                             f'VB b 0 DC {base:g}\nVC c 0 DC {collector:g}\nQ1 c b 0 qn\n', label='bjt')
        exponential = saturation * math.exp(base / vt)
        _close(add, f'bjt_collector_{base:g}V_{collector:g}V', -op['branch_currents']['I(VC)'],
               exponential * (1.0 + (collector - base) / early), _DC_RTOL, _GMIN_ATOL)
        _close(add, f'bjt_base_{base:g}V_{collector:g}V', -op['branch_currents']['I(VB)'],
               exponential / forward_beta, _DC_RTOL, _GMIN_ATOL)


def check_circuit_jfet(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_devices import jfet, make_model
    from .circuit_mna import CircuitSystem
    from .circuit_netlist import parse_netlist
    from .circuit_transient import ac_sweep, operating_point

    parameters = {'VTO': -2.0, 'BETA': 1e-3, 'LAMBDA': 0.05, 'CGS': 2e-12, 'CGD': 1e-12, 'PB': 0.8, 'FC': 0.5}
    njf, pjf = make_model('njf', parameters), make_model('pjf', parameters)
    for label, v in (('cutoff', (1.2, -2.3, 0.2)),               # (drain, gate, source): vgs -2.5
                     ('linear', (0.6, -0.3, 0.2)),               # vgst 1.5 > vds 0.4
                     ('saturation', (3.2, -0.8, 0.2)),           # vgst 1 < vds 3
                     ('gate_forward', (0.3, 0.8, 0.2)),          # vgs 0.6, vgd 0.5: C beyond FC PB
                     ('swapped_linear', (-0.2, -0.9, 0.2)),      # vds -0.4: drain and source swap
                     ('swapped_saturation', (-2.8, -3.8, 0.2))):
        _check_jacobians(add, f'njf_{label}', jfet, njf, v)
        _check_jacobians(add, f'pjf_{label}', jfet, pjf, -np.asarray(v))
    _check_round_trip(add, 'round_trip_njf', jfet, njf, (1.2, -3.0), (-1.0, -6.0))

    # the square law in the three regions and with drain and source swapped (VTO < 0 for both polarities)
    beta, threshold, lam = 1e-3, -2.0, 0.02
    card = f'(VTO={threshold:g} BETA={beta:g} LAMBDA={lam:g})\n'
    for label, gate, drain in (('saturation', -1.0, 5.0), ('linear', 0.0, 0.5), ('cutoff', -2.5, 5.0),
                               ('swapped', -0.5, -0.5)):
        overdrive, across = max(gate, gate - drain) - threshold, abs(drain)
        if overdrive <= 0.0:
            expected = 0.0
        elif across >= overdrive:
            expected = beta * overdrive ** 2 * (1.0 + lam * across)
        else:
            expected = beta * across * (2.0 * overdrive - across) * (1.0 + lam * across)
        expected = math.copysign(expected, drain)
        for model_type, sign in (('NJF', 1.0), ('PJF', -1.0)):
            op = operating_point(f'.model jm {model_type}{card}VG g 0 DC {sign * gate:g}\nVD d 0 DC {sign * drain:g}\n'
                                 'J1 d g 0 jm\n', label=label)
            _close(add, f'{model_type.lower()}_{label}_current', -op['branch_currents']['I(VD)'], sign * expected,
                   _DC_RTOL, _GMIN_ATOL)

    # self-bias: 1 kohm in the source (900 + RS), LAMBDA 0: with u = I x 1 kohm / 1 V, (2 - u)^2 = u -> I = 1 mA;
    # gain v(d) / v(g) = -gm 2.2 kohm / (1 + gm 1 kohm), gm = 2 BETA (vgs - VTO) = 2 mS
    circuit = ('.model jm NJF(VTO=-2 BETA=1e-3 RD=100 RS=100)\nVDD p 0 DC 12\nVG g 0 DC 0 AC 1\nRL p d 2.2k\n'
               'J1 d g s jm\nR1 s 0 900\n')
    result = ac_sweep(circuit, 0.0, label='jfet_bias')
    op = result['operating_point']
    _close(add, 'bias_drain_current', op['elements']['J1'][1], 1e-3, _BIAS_RTOL)
    _close(add, 'bias_internal_source', op['node_voltages']['J1#source'], 1.0, _BIAS_RTOL)
    _close(add, 'bias_internal_drain', op['node_voltages']['J1#drain'], 12.0 - 2.3, _BIAS_RTOL)
    _close(add, 'small_signal_gain', result['node_voltages']['d'].real, -2e-3 * 2200.0 / 3.0, _BIAS_RTOL)
    netlist = parse_netlist(circuit)
    size = CircuitSystem(netlist).size
    add('unknown_count', size == netlist.n_unknowns, size, expected=netlist.n_unknowns)
    _raises(add, 'refuses_wrong_model', lambda: operating_point(
        '.model qn NPN\nV1 d 0 DC 1\nJ1 d 0 0 qn\n'))


def check_circuit_transmission_line(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_mna import CircuitSystem
    from .circuit_netlist import parse_netlist
    from .circuit_transient import ac_sweep, operating_point, simulate_transient

    delay = _LINE_DELAY
    line = f'T1 a 0 b 0 Z0=50 TD={delay:g}\n'

    # bounce diagram of a 1 V step: reflection factors -1/3 (25 ohm source) and 1/3 (100 ohm load), 2/3 V launched
    launched, source, load = 2.0 / 3.0, -1.0 / 3.0, 1.0 / 3.0
    mismatched = f'V1 in 0 DC 1\nR1 in a 25\n{line}R2 b 0 100\n'
    for label, options in (('fixed', {'adaptive': False, 'max_step': 0.19 * delay}), ('adaptive', {})):
        run = simulate_transient(mismatched, 7.5 * delay, label=f'line_{label}', **options)
        ends = run.times[1:]                        # (a step that ends on an arrival holds the level before it)
        near, far = np.full(ends.size, launched), np.zeros(ends.size)
        for k in range(4):
            wave = launched * (source * load) ** k
            far += np.where(ends > (2 * k + 1) * delay * (1.0 + _EXACT_RTOL), wave * (1.0 + load), 0.0)
            near += np.where(ends > (2 * k + 2) * delay * (1.0 + _EXACT_RTOL), wave * load * (1.0 + source), 0.0)
        for name, node, expected in (('near', 'a', near), ('far', 'b', far)):
            error = _relative_max(run.node_voltages[node][1:], expected)
            add(f'bounce_{label}_{name}_end', error <= _EXACT_RTOL, error, tolerance=_EXACT_RTOL, steps=int(ends.size))
        longest = float(np.max(np.diff(run.times)))
        add(f'bounce_{label}_step_limit', longest <= 0.25 * delay * (1.0 + _EXACT_RTOL), longest, limit=0.25 * delay)

    # a sine from a matched source: v(b) = 2/3 sin(omega (t - TD)), linear reading between steps, and only the start
    # (one restart) and its two arrivals restart the scheme: a smooth wave is no chain of jumps
    omega, step = 2.0 * math.pi * 5e7, 0.23 * delay
    run = simulate_transient(f'V1 in 0 SIN(0 1 50meg)\nR1 in a 50\n{line}R2 b 0 100\n', 10.0 * delay,
                             adaptive=False, max_step=step, label='line_sine')
    expected = np.where(run.times > delay, 2.0 / 3.0 * np.sin(omega * (run.times - delay)), 0.0)
    error, bound = _relative_max(run.node_voltages['b'], expected), _LINE_SMOOTH * (omega * step) ** 2 / 8.0
    add('sine_delayed', error <= bound, error, tolerance=bound)
    add('sine_restarts', run.counters['restarts'] <= 4, run.counters['restarts'], limit=4)

    # matched source, capacitor load: v(b) = 1 - exp(-(t - TD) / (Z0 C)) after one delay, no second reflection
    run = simulate_transient(f'V1 in 0 DC 1\nR1 in a 50\n{line}C1 b 0 20p\n', 5.0 * delay,
                             tolerance=_ADAPTIVE_TOLERANCE, label='line_capacitor')
    expected = np.where(run.times > delay, 1.0 - np.exp(-(run.times - delay) / 1e-9), 0.0)
    error = _relative_max(run.node_voltages['b'], expected)
    add('capacitor_load', error <= _ADAPTIVE_ERROR, error, tolerance=_ADAPTIVE_ERROR)

    # dc: a through connection
    op = operating_point(mismatched)
    _close(add, 'dc_voltage', op['node_voltages']['b'], 0.8, _EXACT_RTOL)
    _close(add, 'dc_near_current', op['branch_currents']['I(T1)'], 8e-3, _EXACT_RTOL)
    _close(add, 'dc_far_current', op['branch_currents']['I(T1#2)'], -8e-3, _EXACT_RTOL)
    run = simulate_transient(mismatched, 3.0 * delay, initial='operating_point', label='line_dc_start')
    _close(add, 'dc_start_stays', np.max(np.abs(run.node_voltages['b'] - 0.8)), 0.0, 0.0, _EXACT_RTOL)

    # input impedance with TD given as a quarter wave at 250 MHz (default NL): theta = omega TD over 0 .. pi, both ends
    # included (tan = 0: the load itself; a short: 0), 1 A pushed into port a
    theta = np.array([0.0, 0.3, 1.2, 0.5 * math.pi, math.pi])
    quarter = 'I1 0 a AC 1\nT1 a 0 b 0 Z0=50 F=250meg\n'
    tangent = np.tan(theta)
    result = ac_sweep(quarter + 'R2 b 0 100\n', theta / (2.0 * math.pi * delay))
    error = _relative_max(result['node_voltages']['a'], 50.0 * (100.0 + 50.0j * tangent) / (50.0 + 100.0j * tangent))
    add('impedance_loaded', error <= _EXACT_RTOL, error, tolerance=_EXACT_RTOL)
    regular = np.array([0, 1, 2, 4])                # (a shorted quarter wave is an open circuit)
    result = ac_sweep(quarter + 'VS b 0 DC 0\n', theta[regular] / (2.0 * math.pi * delay))
    error = _relative_max(result['node_voltages']['a'], 50.0j * tangent[regular])
    add('impedance_shorted', error <= _EXACT_RTOL, error, tolerance=_EXACT_RTOL)

    # steps: longer than the delay refused; discarded attempts leave no trace; a restored state repeats bitwise
    netlist = parse_netlist(f'V1 in 0 SIN(0 1 50meg)\nR1 in a 25\n{line}R2 b c 100\nC1 c 0 5p\n')
    system = CircuitSystem(netlist)
    add('unknown_count', system.size == netlist.n_unknowns, system.size, expected=netlist.n_unknowns)
    system.reset(0.0)
    _raises(add, 'refuses_step_over_delay', lambda: system.step('backward_euler', 1.5 * delay))

    def march(count):
        states = []
        for _ in range(count):
            system.step('backward_euler', 0.2 * delay, require=True)
            system.commit()
            states.append(np.array(system.x))
        return np.array(states)

    march(6)
    saved = system.snapshot()
    first = march(12)
    system.restore(saved)
    system.step('backward_euler', 0.07 * delay, require=True)
    system.discard()
    add('restored_run_repeats', bool(np.array_equal(first, march(12))))
    _close(add, 'capped_step', system.capped_step(delay), 0.25 * delay, _EXACT_RTOL)
    _close(add, 'capped_ladder_step', system.capped_step(1.5 * delay, ladder=True), 0.1875 * delay, _EXACT_RTOL)
    _raises(add, 'refuses_time_step_far_over_delay', lambda: system.capped_step(1e4 * delay))
    for name, text in (('refuses_ic', 'T1 a 0 b 0 Z0=50 TD=1n IC=0'), ('refuses_no_delay', 'T1 a 0 b 0 Z0=50'),
                       ('refuses_two_delays', 'T1 a 0 b 0 Z0=50 TD=1n F=1g'),
                       ('refuses_negative_impedance', 'T1 a 0 b 0 Z0=-50 TD=1n'),
                       ('refuses_line_as_controller', 'T1 a 0 b 0 Z0=50 TD=1n\nF1 a 0 T1 2')):
        _raises(add, name, lambda text=text: parse_netlist(f'{text}\nR1 a 0 50\nR2 b 0 50\n'))


def check_circuit_switching_transients(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_devices import THERMAL_VOLTAGE
    from .circuit_transient import simulate_transient

    # half-wave rectifier, RC load (tau = 10 ms = 10 periods): peak Vp - Vd, ripple ~ I / (f C)
    amplitude, frequency, capacitance, load = 10.0, 1e3, 10e-6, 1e3
    period = 1.0 / frequency
    t_end = 5.0 * period
    result = simulate_transient(f'.model dm D(IS=1e-14)\nV1 in 0 SIN(0 {amplitude:g} {frequency:g})\n'
                                f'D1 in out dm\nC1 out 0 {capacitance:g}\nR1 out 0 {load:g}\n', t_end,
                                max_step=period / 100.0, label='rectifier')
    last = _window(result.times, result['out'], t_end - period, t_end)
    drop = amplitude - float(np.max(last))
    add('rectifier_peak', _RECTIFIER_DROP[0] <= drop <= _RECTIFIER_DROP[1], drop, expected_range=_RECTIFIER_DROP)
    mean = _window_mean(result.times, result['out'], t_end - period, t_end)
    _close(add, 'rectifier_ripple', float(np.max(last) - np.min(last)), mean / load / (frequency * capacitance),
           _RIPPLE_RTOL)

    # ideal-switch buck converter (time-controlled switch, freewheeling diode) started near its steady state
    vin, duty, switching, inductance, capacitance, load, on_resistance, saturation = \
        12.0, 0.5, 100e3, 100e-6, 10e-6, 2.0, 10e-3, 1e-14
    period = 1.0 / switching
    vout = duty * vin
    for _ in range(50):   # averaged steady state with the diode drop at the load current
        current = vout / load
        drop = THERMAL_VOLTAGE * math.log(current / saturation + 1.0)
        vout = duty * vin - (1.0 - duty) * drop - duty * on_resistance * current
    current = vout / load
    ripple = (vin - on_resistance * current - vout) * duty * period / inductance
    t_end = 20.0 * period
    result = simulate_transient(
        f'.model swm SW(RON={on_resistance:g} ROFF=10meg)\n.model dfw D(IS={saturation:g})\nV1 in 0 DC {vin:g}\n'
        f'S1 in x swm PWM(0 1 {switching:g} {duty:g})\nD1 0 x dfw\nL1 x out {inductance:g} IC={current:.9g}\n'
        f'C1 out 0 {capacitance:g} IC={vout:.9g}\nR1 out 0 {load:g}\n', t_end, max_step=period / 20.0,
        initial='ic', label='buck')
    _close(add, 'buck_average_output', _window_mean(result.times, result['out'], t_end - 5.0 * period, t_end), vout,
           _BUCK_AVERAGE_RTOL)
    inductor = _window(result.times, result['I(L1)'], t_end - period, t_end)
    _close(add, 'buck_inductor_ripple', float(np.max(inductor) - np.min(inductor)), ripple, _BUCK_RIPPLE_RTOL)
    _close(add, 'buck_average_inductor_current',
           _window_mean(result.times, result['I(L1)'], t_end - 5.0 * period, t_end), current, _BUCK_AVERAGE_RTOL)


# a voltage-controlled switch whose control v(c) = v(g) / 2 an ideal-edge gate pulse (on 1 ms .. 3 ms) drives through
# a resistive divider: the switch charges C1 through RON + R1 (tau 1 ms) and leaks through ROFF (tau 1000 s) off
_EDGE_SWITCH_NETLIST = """.model swv SW(RON=1 ROFF=1g VT=0.5 VH=0.1)
VG g 0 PULSE(0 2 1m 0 0 2m 10m 1)
RG g c 1k
RD c 0 1k
V1 in 0 DC 1
S1 in a c 0 swv
R1 a out 999
C1 out 0 1u
"""
_EDGE_ON, _EDGE_OFF, _EDGE_END = 1e-3, 3e-3, 4e-3


def _edge_switch_exact(times) -> np.ndarray:
    """v(out) of _EDGE_SWITCH_NETLIST: charging from 0 through ROFF + R1, through RON + R1 while on, ROFF + R1 after."""
    tau_on, tau_off = (1.0 + 999.0) * 1e-6, (1e9 + 999.0) * 1e-6
    v_on = 1.0 - math.exp(-_EDGE_ON / tau_off)
    v_off = 1.0 - (1.0 - v_on) * math.exp(-(_EDGE_OFF - _EDGE_ON) / tau_on)
    times = np.asarray(times, dtype=np.float64)
    return np.where(times <= _EDGE_ON, 1.0 - np.exp(-times / tau_off),
                    np.where(times <= _EDGE_OFF, 1.0 - (1.0 - v_on) * np.exp(-(times - _EDGE_ON) / tau_on),
                             1.0 - (1.0 - v_off) * np.exp(-(times - _EDGE_OFF) / tau_off)))


def check_circuit_switch_ideal_edge(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_transient import simulate_transient

    try:
        result = simulate_transient(_EDGE_SWITCH_NETLIST, _EDGE_END, max_step=0.1e-3, tolerance=_ADAPTIVE_TOLERANCE,
                                    label='edge_switch')
    except RuntimeError as exc:
        add('edge_switch_run_completes', False, str(exc))
        return
    add('edge_switch_run_completes', True, int(result.times.size))
    times, states = result.times, result['S1']
    flips = np.flatnonzero(states[1:] != states[:-1]) + 1     # first rows solved with the new state
    add('edge_switch_two_flips', flips.size == 2, flips.size)
    for label, k, edge, state in zip(('on', 'off'), flips[:2], (_EDGE_ON, _EDGE_OFF), (True, False)):
        deviation = abs(float(times[k - 1]) - edge) / _EDGE_END   # the step before the flip ends on the edge
        add(f'edge_switch_{label}_at_edge', deviation <= _LANDING_RTOL and bool(states[k]) == state, deviation,
            time=float(times[k - 1]), edge=edge)
    add('edge_switch_start_events', result.counters['switch_events_start'] == 2
        and result.counters['switch_events_inside'] == 0,
        [result.counters['switch_events_start'], result.counters['switch_events_inside']])
    error = float(np.max(np.abs(result['out'] - _edge_switch_exact(times))))
    add('edge_switch_rc_response', error <= _ADAPTIVE_ERROR, error, tolerance=_ADAPTIVE_ERROR,
        steps=int(times.size))


# --- 6. FieldCircuit with a fake one-port field ------------------------------------------------------------------

_PORT_RESISTANCE, _PORT_VOLTAGE = 50.0, 0.2          # the fake field's Thevenin port: V = Z I + V0
_FIELD_NETLIST = 'V1 in 0 DC 1\nR1 in a 100\nC1 a 0 1u\nX1 a b coil\nL1 b 0 1m\n'
_EQUIVALENT_NETLIST = (f'V1 in 0 DC 1\nR1 in a 100\nC1 a 0 1u\nRX a m {_PORT_RESISTANCE:g}\n'
                       f'VX m b DC {_PORT_VOLTAGE:g}\nL1 b 0 1m\n')
_FIELD_STEP, _FIELD_STEPS = 10e-6, 20


class _FakePort:
    """The coil / terminal target of a field device (its name is the X element's feature)."""

    def __init__(self, name):
        self.name = name
        self.circuit_current = 0j


class _FakeField:
    """A one-unknown 'field' x = R (rhs + column I) whose device voltage is x (scale 1, no series, no offset): the
    port is V = R I + R rhs, a resistor R behind V0 = R rhs (the minimal circuit_ports / circuit_solve protocol)."""

    def __init__(self, resistance):
        self.resistance = float(resistance)
        self.port = _FakePort('coil')
        self.column = np.ones(1)
        self.solves = 0

    def circuit_ports(self, host):
        return [(self.port, self.column, 1.0, 0.0, 0.0)]

    def circuit_solve(self, rhs):
        self.solves += 1
        return self.resistance * np.asarray(rhs, dtype=np.float64)


def _compare_states(field_system, system, names) -> float:
    scale = max(1.0, max(abs(float(system.x[system.index(name)])) for name in names))
    return max(abs(float(field_system.x[field_system.index(name)]) - float(system.x[system.index(name)]))
               for name in names) / scale


def check_circuit_field_port(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit import FieldCircuit
    from .circuit_mna import CircuitSystem
    from .circuit_netlist import parse_netlist

    field = _FakeField(_PORT_RESISTANCE)
    rhs = np.array([_PORT_VOLTAGE / _PORT_RESISTANCE])
    circuit = FieldCircuit(_FIELD_NETLIST, 'field_port')
    equivalent = CircuitSystem(parse_netlist(_EQUIVALENT_NETLIST, 'equivalent'), 'equivalent')
    names = ('in', 'a', 'b', 'I(L1)')

    # stationary: L shorted, C open -> I = (1 - V0) / (R1 + Z)
    circuit.solve_stationary(field, None, rhs)
    _close(add, 'stationary_port_current', field.port.circuit_current.real,
           (1.0 - _PORT_VOLTAGE) / (100.0 + _PORT_RESISTANCE), _EXACT_RTOL)

    # default callers: backward Euler from the reset state, one step per solve_transient
    circuit.reset(0.0)
    equivalent.reset(0.0)
    worst = worst_field = 0.0
    for n in range(1, _FIELD_STEPS + 1):
        x = circuit.solve_transient(field, None, rhs, n * _FIELD_STEP, _FIELD_STEP)
        pending = circuit.system.pending[-1].x
        device_voltage = pending[circuit.system.index('a')] - pending[circuit.system.index('b')]
        worst_field = max(worst_field, abs(float(x[0]) - float(device_voltage)))
        circuit.commit()
        equivalent.step('backward_euler', _FIELD_STEP, None, require=True)
        equivalent.commit()
        worst = max(worst, _compare_states(circuit.system, equivalent, names))
    add('backward_euler_equals_resistor', worst <= _EXACT_RTOL, worst, tolerance=_EXACT_RTOL)
    add('field_solution_is_port_voltage', worst_field <= _EXACT_RTOL, worst_field, tolerance=_EXACT_RTOL)
    _close(add, 'port_current_equals_resistor_current', field.port.circuit_current.real,
           equivalent.x[equivalent.index('I(VX)')], _EXACT_RTOL, 1e-15)
    add('history_rows', len(circuit.history) == _FIELD_STEPS, len(circuit.history))
    add('responses_cached', field.solves == 1 + 1 + _FIELD_STEPS, field.solves,
        expected='one column response, one stationary and one transient rhs solve per step')

    # upgraded callers: variable-step BDF2 through stage_coefficients (restart first)
    circuit.reset(0.0)
    equivalent.reset(0.0)
    worst, time, previous = 0.0, 0.0, None
    for _ in range(_FIELD_STEPS):
        coefficients = circuit.stage_coefficients('bdf2', _FIELD_STEP, previous, 0, start=time)
        circuit.solve_transient(field, None, rhs, coefficients.time, _FIELD_STEP, coefficients=coefficients)
        circuit.commit()
        equivalent.step('bdf2', _FIELD_STEP, previous, require=True)
        equivalent.commit()
        worst = max(worst, _compare_states(circuit.system, equivalent, names))
        time, previous = coefficients.time, _FIELD_STEP
    add('bdf2_equals_resistor', worst <= _EXACT_RTOL, worst, tolerance=_EXACT_RTOL)

    # series (the circuit_probe samples): one value per committed step, V(a, b) = v(a) - v(b), I(X1) = the port current
    times, port_current, _ = circuit.series('i(x1)')
    _, device_voltage, quantity = circuit.series('V(a, b)')
    _, node_a, _ = circuit.series('V(a)')
    history = circuit.history
    add('series_times', times.size == len(history) and bool(np.all(times == [record.time for record in history])),
        times.size)
    add('series_port_current', bool(np.all(port_current == [record.currents[3] for record in history])),
        float(port_current[-1]))
    nodes = circuit.netlist.nodes
    add('series_node_difference', quantity.text == 'V(a, b)' and bool(np.allclose(
        device_voltage, [record.node_voltages[nodes.index('a')] - record.node_voltages[nodes.index('b')]
                         for record in history], rtol=0.0, atol=1e-15))
        and bool(np.all(node_a == [record.node_voltages[nodes.index('a')] for record in history])), quantity.text)
    for label, bad in (('node_case', 'V(A)'), ('element', 'I(R9)'), ('three_nodes', 'V(a, b, c)'),
                       ('letter', 'P(a)'), ('two_elements', 'I(R1, R2)')):
        _raises(add, f'series_refuses_{label}', lambda bad=bad: circuit.series(bad))


# --- 7. ideal edges on the step ends of the field solvers' sub-step loop --------------------------------------------

# 1 mH in series with the fake field's resistance; 0 / 1 V source or a switch (1 mohm / 10 ohm) with its edges at
# T / 4 and 3 T / 4, which 12 steps per period T put on step ends
_EDGE_PERIOD, _EDGE_STEPS, _EDGE_RESISTANCE, _EDGE_INDUCTANCE = 1e-4, 12, 10.0, 1e-3
_EDGE_SWITCH = '.model swt SW(RON=1m ROFF=10)\nV1 in 0 DC 1\nS1 in b swt '
_SOURCE_EDGES = 'V1 b 0 PWM(0 1 10k 0.5)\nL1 b a 1m\nX1 a 0 coil\n'
_SWITCH_EDGES = _EDGE_SWITCH + 'PWM(0 1 10k 0.5)\nL1 b a 1m\nX1 a 0 coil\n'
_SWITCH_RAMPS = _EDGE_SWITCH + 'PWM(0 1 10k 0.5 0 10u 10u)\nL1 b a 1m\nX1 a 0 coil\n'   # crossing 0.5 mid-ramp


def _edge_stepper(netlist, label):
    """A fixed-step BDF2 field solver of one unknown (_FakeField) on core.sub_steps.SubStepLoop."""
    from .circuit import FieldCircuit
    from .sub_steps import SubStepLoop, start_controller

    class Stepper(SubStepLoop):
        time_scheme, adaptive_time_step, time_tolerance, n_steps = 'bdf2', False, 1e-3, 0

        def __init__(self):
            self.circuit = FieldCircuit(netlist, label)
            self.field = _FakeField(_EDGE_RESISTANCE)
            self.operators = set()   # c0 / dt to 13 digits, the operator key of the magnetic solvers
            self.controller = start_controller(0.0, self.circuit, self.time_scheme, _EDGE_PERIOD / _EDGE_STEPS, False,
                                               label)

        def _label(self):
            return label

        def _attempt(self, time, dt, previous, coefficients):
            self.operators.add(f'{coefficients.c:.12e}')
            return self.circuit.solve_transient(self.field, None, np.zeros(1), time, dt, coefficients=coefficients)

        def _discard(self, attempt):
            self.circuit.discard()

        def _accept(self, attempt):
            self.n_steps += 1
            return self.circuit.commit()

    return Stepper()


def _edge_current(times, edges, voltages, resistances) -> np.ndarray:
    """Exact R-L current from rest: (voltage, resistance) alternate between the off and the on pair at the edges."""
    bounds = np.concatenate(([0.0], edges, [math.inf]))
    current, exact = 0.0, np.zeros(times.size)
    for k in range(bounds.size - 1):
        voltage, resistance = voltages[k % 2], resistances[k % 2]
        rate, final = resistance / _EDGE_INDUCTANCE, voltage / resistance
        inside = (times > bounds[k]) & (times <= bounds[k + 1])
        exact[inside] = final + (current - final) * np.exp(-rate * (times[inside] - bounds[k]))
        current = final + (current - final) * math.exp(-rate * (bounds[k + 1] - bounds[k]))
    return exact


def check_circuit_step_end_edges(add):
    """Fill the sub-checks through add(name, passed, value=None, **details) (model's SubChecks.add)."""
    from .circuit_mna import CircuitSystem
    from .circuit_netlist import parse_netlist

    step = _EDGE_PERIOD / _EDGE_STEPS
    # windows that meet at accumulated times t + dt hold every corner / crossing exactly once (2 per period)
    periods = 16
    for label, netlist in (('source', _SOURCE_EDGES), ('switch', _SWITCH_EDGES), ('switch_ramp', _SWITCH_RAMPS)):
        system = CircuitSystem(parse_netlist(netlist, label), label)
        t, count = 0.0, 0
        for _ in range(periods * _EDGE_STEPS):
            count += system.breakpoints(t, t + step).size
            t += step
        add(f'windows_hold_each_{label}_edge_once', count == 2 * periods, count, expected=2 * periods)

    # the sub-step loop: a restart at every edge and the exact piecewise-exponential current, with the step ends on
    # the edges, a hair past them (the end must still read the old level) and a hair before them. The edges must not
    # vary c0 / dt: 1 / h (backward Euler after an edge) and 1.5 / h (BDF2). Ends a hair past the edges make the
    # first step longer than max_step = h, so it is split in two halves: 2 / h, 3 / h and, for the ratio 2 after
    # them, (5 / 3) / h come once each
    periods = 4
    edges = (np.arange(2 * periods) + 0.5) * 0.5 * _EDGE_PERIOD
    on_off = (_EDGE_RESISTANCE + 10.0, _EDGE_RESISTANCE + 1e-3)
    for label, netlist, offset, operators, voltages, resistances in (
            ('switch', _SWITCH_EDGES, 0.0, 2, (1.0, 1.0), on_off),
            ('source', _SOURCE_EDGES, 0.0, 2, (0.0, 1.0), (_EDGE_RESISTANCE,) * 2),
            ('source_before_end', _SOURCE_EDGES, 1e-10, 5, (0.0, 1.0), (_EDGE_RESISTANCE,) * 2),
            ('source_after_end', _SOURCE_EDGES, -1e-10, 2, (0.0, 1.0), (_EDGE_RESISTANCE,) * 2)):
        stepper = _edge_stepper(netlist, label)
        for n in range(1, periods * _EDGE_STEPS + 1):
            stepper._run_sub_steps(stepper.controller, n * step * (1.0 + offset))
        restarts = stepper.controller.restarts
        add(f'{label}_restarts', restarts == edges.size, restarts, expected=int(edges.size))
        add(f'{label}_operators', len(stepper.operators) == operators, len(stepper.operators), expected=operators)
        times, current, _ = stepper.circuit.series('I(L1)')
        error = _relative_max(current, _edge_current(np.asarray(times), edges, voltages, resistances))
        add(f'{label}_current', error <= _STEP_END_RTOL, error, tolerance=_STEP_END_RTOL, steps=stepper.n_steps)
