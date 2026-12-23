"""Verilog-A modules of photonic parts for a circuit simulator (text only, host numpy; scipy for tables): a phase or
electro-absorption section, the same with a travelling-wave electrode, a microring modulator, a photodiode and an ideal
coupler, written from the objects and voltage laws of open_sol.photonic_link. A Mach-Zehnder is two couplers and two
sections in the netlist.

    section = link.phase_section_from_modes(bias, n_eff, 2e-3, 1.55e-6, loss_db_per_m=loss)
    text = link.phase_section_verilog_a('shifter', section, bias, capacitance=link.voltage_table(bias, farad),
                                        series_resistance=12.0)
    Path('shifter.va').write_text(text)

Written language: the analog subset of Verilog-AMS 2.4 that compact-model compilers share. No file is read by the module
($table_model is not used), every ddt stands outside conditions, and unknowns of the module are nodes with current
contributions (no implicit voltage contribution).

Light: the envelope A = V(x_re) + j V(x_im) with 1 V = 1 sqrt(W), Re{A exp(+j 2 pi f0 t)}, f0 the one reference
frequency of the circuit. Unidirectional: optical inputs draw no current, outputs are ideal voltage sources to ground.

Electrical port p, n (sign of the voltage: that of the laws) with junction voltage vj behind the series resistance:
    I = ddt(Q(vj)) + leakage(vj),   Q = integral of C dv      (never C ddt(v), which does not conserve charge)
A first-order `response` of the object becomes a pole behind vj, a rational.RationalResponse its poles; any other
response is refused.

Travelling-wave electrode (electrode_section_verilog_a): no ladder of line sections, whose number would follow the
highest frequency and whose resistance would not follow the skin effect, but two rational fits of the terminated line
seen from its input: the mean voltage along the light per volt at the port, on which the laws act, and the input
admittance, which draws the current of the port (its termination included, down to dc). Real poles and pairs p = -a +- j
w, |p| = q, residue u + j v, with nodes X scaled to volts:
    X' / a = drive - X,  out = r / a X;    X1' / q = (-a X1 + w X2) / q + 2 drive,  X2' / q = (-w X1 - a X2) / q,
    out = (u X1 + v X2) / q
It holds up to the frequency and within the error named in the header, for one bias: the junction in the line is linear,
only the optical laws are not.

Laws of the voltage are those of module modulators. Coefficients are written as they are. A function is sampled at
`voltages` and written as monotone cubic pieces (if / else): the same curve as voltage_table at the same voltages; for
another function the deviation between the samples is written into the header and refused above `tolerance` of its span.
Outside the range of `voltages`: phase, frequency shift, charge and leakage go on along their end slope (continuous
derivative for Newton's method; the capacitance stays constant), loss and ring loss rate stay at their end value (a
slope would lead to gain), and the module reports every such time point ($strobe) unless its range_warning is 0. Affine
laws (constant for a loss and a capacitance) hold everywhere and need no `voltages`.

Ring: the equation of module modulators for b = sqrt(external) a [sqrt(W)], so that its size is that of the light and
not below the voltage tolerance of the simulator:
    db/dt = (j 2 pi (resonance_offset + shift(v)) - kappa(v) / 2) b + external A_in
    A_out = A_in - b,    A_drop = sqrt(drop / external) b

Not written: group delay, wavelength dependence of a section, noise, self-heating, forward conduction of a junction
(beyond a leakage law), scaling with length (export the section of the other length)."""
import math
import re
from dataclasses import dataclass

import numpy as np

from ..core.model_check import SCRIPT_STRICT
from .modulators import law_values
from .rational import RationalResponse
from .signals import not_negative, positive, real_waveform

_HALF_DECIBEL = 0.05 * math.log(10.0)    # field exponent per dB of power loss
_SAME_POLE = 0.1                         # a response this close to the bandwidth of R and C is taken for the same limit
_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
RESERVED_WORDS = frozenset("""
above abs absdelay absdelta abstol access acos acosh ac_stim aliasparam always analog analysis and asin asinh assert
assign atan atan2 atanh automatic begin branch buf bufif0 bufif1 case casex casez ceil cell cmos config connect
connectmodule connectrules continuous cos cosh cross ddt ddt_nature ddx deassign default defparam design disable
discipline discrete domain driver_update edge else end endcase endconfig endconnectrules enddiscipline endfunction
endgenerate endmodule endnature endparamset endprimitive endspecify endtable endtask event exclude exp final_step
flicker_noise floor flow for force forever fork from function generate genvar ground highz0 highz1 hypot idt idt_nature
idtmod if ifnone incdir include inf initial initial_step inout input instance integer join laplace_nd laplace_np
laplace_zd laplace_zp large last_crossing liblist library limexp ln localparam log macromodule max medium merged min
module nand nature negedge net_resolution nmos noise_table noise_table_log nor noshowcancelled not notif0 notif1 or
output parameter paramset pmos posedge potential pow primitive pull0 pull1 pulldown pullup pulsestyle_ondetect
pulsestyle_onevent rcmos real realtime reg release repeat resolveto rnmos rpmos rtran rtranif0 rtranif1 scalared
showcancelled signed sin sinh slew small specify specparam split sqrt string strong0 strong1 supply0 supply1 table tan
tanh task time timer tran tranif0 tranif1 transition tri tri0 tri1 triand trior trireg units unsigned use uwire vectored
wait wand weak0 weak1 while white_noise wire wor wreal xnor xor zi_nd zi_np zi_zd zi_zp
electrical voltage current magnetic thermal kinematic kinematic_v rotational rotational_omega logic ddiscrete
""".split())                             # last line: disciplines of disciplines.vams


# ---- text ----
def _number(value) -> str:
    """Literal with every digit of the float64; a negative one in brackets."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'verilog_a: a coefficient is {value!r}')
    return f'({value!r})' if value < 0.0 else repr(value)


def _polynomial(coefficients, variable) -> str:
    """Horner form of the coefficients, constant term first."""
    coefficients = coefficients[:max(np.flatnonzero(coefficients), default=0) + 1]
    text = _number(coefficients[-1])
    for power, coefficient in enumerate(coefficients[-2::-1]):
        text = f"{_number(coefficient)} + {variable}*{f'({text})' if power else text}"
    return text


def _module(name, notes, ports, internal, parameters, lines) -> str:
    """Module text. ports: (direction, names) in the order of the port list; parameters: (type, name, value text, range,
    meaning); lines of the analog block. The real variables are the assigned names."""
    if not isinstance(name, str) or not _IDENTIFIER.fullmatch(name) or name in RESERVED_WORDS:
        raise ValueError(f'verilog_a: {name!r} is no module name (letters, digits and _, not starting with a digit, no '
                         'word of the language or of its disciplines)')
    names = [port for _, group in ports for port in group]
    variables = list(dict.fromkeys(re.findall(r'^\s*(\w+) = ', '\n'.join(lines), flags=re.MULTILINE)))
    text = [f'// {name}: {notes[0]}',
            '// Light: envelope A = V(x_re) + j V(x_im), 1 V = 1 sqrt(W), |A|^2 = power in W,',
            '//   field Re{A exp(+j 2 pi f0 t)}, f0 the one reference frequency of the circuit.',
            '//   One way: inputs draw no current, outputs are ideal voltage sources to ground;',
            '//   no reflection, no group delay, no noise.']
    text += [f'// {note}' for note in notes[1:]]
    text += ['`include "disciplines.vams"', '', f"module {name}({', '.join(names)});"]
    text += [f"    {direction} {', '.join(group)};" for direction, group in ports]
    text.append(f"    electrical {', '.join(names + list(internal))};")
    text += [f'    parameter {kind} {parameter} = {value} from {limits};    // {meaning}'
             for kind, parameter, value, limits, meaning in parameters]
    if variables:
        text.append(f"    real {', '.join(variables)};")
    text += ['', '    analog begin'] + ['        ' + line for line in lines] + ['    end', 'endmodule']
    return '\n'.join(text) + '\n'


# ---- laws of the voltage ----
@dataclass(frozen=True, eq=False)
class _Law:
    """Polynomials, constant term first: `rows` one per interval of the voltages in t = u - its start (table), else one
    in the voltage itself. hold: the end value outside the voltages instead of the end slope. note: header text."""
    rows: np.ndarray
    table: bool = False
    hold: bool = False
    note: str = ''

    @property
    def zero(self) -> bool:
        return not np.any(self.rows)

    @property
    def limited(self) -> bool:
        """The law depends on the voltage range."""
        return self.table or self.rows.shape[1] > (1 if self.hold else 2)

    def end_slopes(self, voltages) -> tuple:
        slope = np.polynomial.polynomial.polyder
        ends = (0.0, voltages[-1] - voltages[-2]) if self.table else (voltages[0], voltages[-1])
        return tuple(float(np.polynomial.polynomial.polyval(end, slope(row)))
                     for end, row in zip(ends, (self.rows[0], self.rows[-1])))

    def integral(self, voltages):
        """Law of the integral over the voltage, from the first voltage of a table or from 0 V."""
        powers = np.arange(1, self.rows.shape[1] + 1)
        rows = np.concatenate([np.zeros((len(self.rows), 1)), self.rows / powers], axis=1)
        if self.table:
            steps = np.diff(voltages)[:, None] ** np.arange(rows.shape[1])
            rows[1:, 0] = np.cumsum(np.sum(rows * steps, axis=1))[:-1]
        return _Law(rows, self.table, False, self.note)


def _voltage_range(voltages):
    """(voltages, check points: the voltages and three points between each two); (None, 0 V) without a range."""
    if voltages is None:
        return None, np.zeros(1)
    voltages = real_waveform('voltages', voltages)
    if voltages.ndim != 1 or np.any(np.diff(voltages) <= 0.0):
        raise ValueError('verilog_a: voltages must be a strictly ascending 1D array')
    between = voltages[:-1, None] + np.diff(voltages)[:, None] * np.array([0.0, 0.25, 0.5, 0.75])
    return voltages, np.append(between.ravel(), voltages[-1])


def _written_law(label, law, voltages, points, tolerance, model_check, hold=False) -> _Law:
    """_Law of a law of the voltage (module header)."""
    if not callable(law):
        rows = np.atleast_1d(np.asarray(law, dtype=np.float64))
        if rows.ndim != 1 or rows.size < 1 or not np.all(np.isfinite(rows)):
            raise ValueError(f'verilog_a: {label} must be a function of the voltage, a number or finite coefficients')
        rows = rows[:max(np.flatnonzero(rows), default=0) + 1]
        written = _Law(rows[None, :], hold=hold)
        if written.limited and voltages is None:
            raise ValueError(f'verilog_a: {label} needs voltages, the range in which it holds')
        return written
    if voltages is None:
        raise ValueError(f'verilog_a: {label} is a function: it needs the voltages at which it is sampled')
    from scipy.interpolate import PchipInterpolator
    curve = PchipInterpolator(voltages, law_values(law, voltages))
    exact = law_values(law, points)
    error, span = float(np.max(np.abs(curve(points) - exact))), float(np.ptp(exact))
    if error > tolerance * span + 1e-9 * float(np.max(np.abs(exact))):
        model_check.refuse(f'verilog_a: {label} sampled at {voltages.size} voltages is off by {error:.3g} between '
                           f'them, more than {tolerance:g} of its span {span:.3g}: give more voltages',
                           'the module holds the coarse curve')
    return _Law(curve.c[::-1].T, table=True, hold=hold,
                note=f'{label}: cubic pieces through {voltages.size} voltages, off by at most {error:.2g} between them')


def _law_lines(laws, probe, voltages) -> list:
    """Statements that assign {variable: _Law} at the voltage in the variable `probe`."""
    lines = []
    limited = {variable: law for variable, law in laws.items() if law.limited}
    if limited:
        low, high = _number(voltages[0]), _number(voltages[-1])
        lines.append(f'u = min(max({probe}, {low}), {high});')
        lines.append(f'if (range_warning != 0 && {probe} != u)')
        lines.append(f'    $strobe("junction voltage %g V outside the laws of {voltages[0]:g} .. {voltages[-1]:g} V", '
                     f'{probe});')
    lines += [f"{variable} = {_polynomial(law.rows[0], 'u' if law.limited else probe)};"
              for variable, law in laws.items() if not law.table]
    tables = {variable: law for variable, law in laws.items() if law.table}
    if tables:
        last = voltages.size - 2
        for k in range(last + 1):
            if last > 0:
                condition = f'if (u < {_number(voltages[k + 1])}) ' if k < last else ''
                lines.append(f"{'end else ' if k else ''}{condition}begin")
            indent = '    ' if last > 0 else ''
            lines.append(f'{indent}t = u - {_number(voltages[k])};')
            lines += [f"{indent}{variable} = {_polynomial(law.rows[k], 't')};" for variable, law in tables.items()]
        if last > 0:
            lines.append('end')
    for variable, law in limited.items():
        if not law.hold:       # the middle as the switch: at the ends both branches of min / max give one derivative
            below, above = (_number(slope) for slope in law.end_slopes(voltages))
            middle = _number(0.5 * (voltages[0] + voltages[-1]))
            lines.append(f'{variable} = {variable} + ({probe} < {middle} ? {below} : {above})*({probe} - u);')
    return lines


_RANGE_WARNING = ('integer', 'range_warning', '1', '[0:1]', 'report junction voltages outside the range of the laws')


# ---- electrical port ----
@dataclass(frozen=True, eq=False)
class _Port:
    """Electrical side of a part: `head` assigns the junction voltage vj, `laws` are read at it, `contributions` use
    them; node: the inner side of the series resistance."""
    node: str
    head: list
    laws: dict
    contributions: list
    internal: list
    parameters: list


def _electrical_port(plus, minus, voltages, points, capacitance, series_resistance, leakage, tolerance,
                     model_check) -> _Port:
    resistance = not_negative('series_resistance', series_resistance, 'ohm')
    farads = _written_law('capacitance [F]', capacitance, voltages, points, tolerance, model_check, hold=True)
    if np.min(law_values(capacitance, points)) < 0.0:
        model_check.refuse('verilog_a: the capacitance is negative at some voltage (the charge must grow with the '
                           'voltage of the port)', 'transients of the circuit can grow without limit')
    laws = {'charge': farads.integral(voltages),
            'leak': _written_law('leakage [A]', leakage, voltages, points, tolerance, model_check)}
    laws = {variable: law for variable, law in laws.items() if not law.zero}
    node = 'junction' if resistance > 0.0 else plus
    head, internal, parameters = [f'vj = V({node}, {minus});'], [], []
    if resistance > 0.0:
        internal.append(node)
        parameters.append(('real', 'series_resistance', _number(resistance), '(0:inf)', 'ohm'))
        head.insert(0, f'I({plus}, {node}) <+ V({plus}, {node})/series_resistance;')
    texts = {'charge': 'ddt(charge)', 'leak': 'leak'}
    return _Port(node, head, laws, [f'I({node}, {minus}) <+ {texts[variable]};' for variable in laws], internal,
                 parameters)


def _pole(response, capacitance, series_resistance, points, model_check):
    """Bandwidth [Hz] of a first-order response, None without one, a RationalResponse as it is; ValueError for any other
    response."""
    if response is None or isinstance(response, RationalResponse):
        return response
    frequencies = np.geomspace(1e6, 1e13, 29)
    values = np.broadcast_to(np.asarray(response(frequencies), dtype=np.complex128), frequencies.shape)
    middle = np.argmin(np.abs(np.abs(values) - 0.7))        # nearest to the bandwidth
    with np.errstate(divide='ignore', invalid='ignore'):
        bandwidth = float((1j * frequencies[middle] / (1.0 / values[middle] - 1.0)).real)
    if not (math.isfinite(bandwidth) and bandwidth > 0.0
            and np.max(np.abs(values * (1.0 + 1j * frequencies / bandwidth) - 1.0)) < 1e-6):
        raise ValueError('verilog_a: only a first-order response (signals.first_order) and a RationalResponse can be '
                         'written: fit another one (rational_response), write a travelling-wave electrode with '
                         'electrode_section_verilog_a, or give the part response=None (dataclasses.replace) and put '
                         'the filter into the circuit')
    charging = 2.0 * math.pi * float(series_resistance) * law_values(capacitance, points)
    if (1.0 - _SAME_POLE) * np.min(charging) <= 1.0 / bandwidth <= (1.0 + _SAME_POLE) * np.max(charging):
        model_check.refuse(f'verilog_a: the response of the part ({bandwidth:.4g} Hz) is the bandwidth of the series '
                           'resistance and capacitance: the module would hold this limit twice. Give the part '
                           'response=None (dataclasses.replace)', 'both limits act one after the other')
    return bandwidth


def _rational_lines(prefix, response, drive) -> tuple:
    """(lines, nodes, expression) of a RationalResponse of the variable `drive` (module header)."""
    lines, nodes, terms = [], [], [f'{_number(response.constant)}*{drive}'] if response.constant != 0.0 else []
    for index, (pole, residue) in enumerate(response.sections(), start=1):
        size = abs(pole)
        if pole.imag == 0.0:
            node = f'{prefix}{index}'
            nodes.append(node)
            lines.append(f'I({node}) <+ V({node}) - {drive} + ddt({_number(1.0 / size)}*V({node}));')
            terms.append(f'{_number(residue.real / size)}*V({node})')
            continue
        first, second = f'{prefix}{index}a', f'{prefix}{index}b'
        nodes += [first, second]
        damping, turn = _number(-pole.real / size), _number(pole.imag / size)
        lines += [f'I({first}) <+ ddt({_number(1.0 / size)}*V({first})) + {damping}*V({first}) - {turn}*V({second}) '
                  f'- 2.0*{drive};',
                  f'I({second}) <+ ddt({_number(1.0 / size)}*V({second})) + {turn}*V({first}) + {damping}*V({second});']
        terms += [f'{_number(residue.real / size)}*V({first})', f'{_number(residue.imag / size)}*V({second})']
    return lines, nodes, ' + '.join(terms)


def _voltage_side(port, bandwidth, laws, voltages) -> tuple:
    """(lines up to the assigned `laws` of the part, internal nodes, parameters, header notes) of a port whose laws act
    behind a pole of `bandwidth` (None: at the junction voltage; a RationalResponse: behind its poles)."""
    every = {**port.laws, **laws}
    notes = [law.note for law in every.values() if law.note]
    warning = [_RANGE_WARNING] if any(law.limited for law in every.values()) else []
    if bandwidth is None:
        return (port.head + _law_lines(every, 'vj', voltages) + port.contributions, port.internal,
                port.parameters + warning, notes)
    if isinstance(bandwidth, RationalResponse):
        lines, nodes, expression = _rational_lines('wave', bandwidth, 'vj')
        notes.append(f'the laws act on the voltage behind {bandwidth.poles.size} poles, off by at most '
                     f'{bandwidth.error:.2g} up to {bandwidth.highest:.4g} Hz, and {bandwidth.delay:.4g} s later')
        return (port.head + _law_lines(port.laws, 'vj', voltages) + port.contributions + lines
                + [f'vs = {expression};'] + _law_lines(laws, 'vs', voltages), port.internal + nodes,
                port.parameters + warning, notes)
    pole = ['I(slow) <+ V(slow) - vj + ddt(V(slow)/(6.283185307179586*bandwidth));', 'vs = V(slow);']
    parameter = ('real', 'bandwidth', _number(bandwidth), '(0:inf)', 'Hz, half electrical power behind the junction')
    return (port.head + _law_lines(port.laws, 'vj', voltages) + port.contributions + pole
            + _law_lines(laws, 'vs', voltages), port.internal + ['slow'],
            port.parameters + [parameter] + warning, notes)


# ---- modules ----
def phase_section_verilog_a(name, section, voltages=None, capacitance=0.0, series_resistance=0.0, leakage=0.0,
                            tolerance=1e-3) -> str:
    """Verilog-A text of a PhaseSection: ports p, n, in_re, in_im, out_re, out_im; parameters phase_offset [rad] (a
    heater or the bias phase of a Mach-Zehnder arm), series_resistance and bandwidth where present, range_warning.

    voltages: ascending samples of the laws that are functions (those of the voltage_table: then the curve is the same)
    and the range of all laws. capacitance [F] and leakage [A] are laws of the junction voltage of the whole section
    like section.phase, series_resistance a number [ohm]. The defaults leave a port that draws no current."""
    check = section.model_check
    voltages, points = _voltage_range(voltages)
    section.transmission(points)                                        # refuses gain and non-finite laws
    port = _electrical_port('p', 'n', voltages, points, capacitance, series_resistance, leakage, tolerance, check)
    bandwidth = _pole(section.response, capacitance, series_resistance, points, check)
    laws = {'phase': _written_law('phase [rad]', section.phase, voltages, points, tolerance, check),
            'loss': _written_law('loss [dB]', section.loss_db, voltages, points, tolerance, check, hold=True)}
    return _phase_section_text(name, *_voltage_side(port, bandwidth, laws, voltages))


def electrode_section_verilog_a(name, section, electrode, voltages=None, highest=None, fit_tolerance=0.02,
                                most_poles=12, tolerance=1e-3) -> str:
    """Verilog-A text of a PhaseSection under a travelling-wave electrode (travelling_wave.Electrode), seen from the
    input of the electrode: ports and parameters of phase_section_verilog_a without a series resistance; the source with
    its impedance belongs into the circuit (source_impedance is not read), the termination and the loads of the line
    are in the module. section.response must be None: the electrode takes its place, and the laws are those of the
    voltage of the junction. highest [Hz], fit_tolerance (over the largest value), most_poles: of the two fits
    (Electrode.port_fit), refused above the tolerance; voltages, tolerance as in phase_section_verilog_a."""
    if section.response is not None:
        raise ValueError('electrode_section_verilog_a: the section must have response=None (dataclasses.replace): the '
                         'electrode is written in its place')
    check = section.model_check
    voltages, points = _voltage_range(voltages)
    section.transmission(points)                                        # refuses gain and non-finite laws
    seen, admittance = electrode.port_fit(highest, fit_tolerance, most_poles)
    draw, nodes, current = _rational_lines('line', admittance, 'vj')
    port = _Port('p', ['vj = V(p, n);', *draw], {}, [f'I(p, n) <+ {current};'], nodes, [])
    laws = {'phase': _written_law('phase [rad]', section.phase, voltages, points, tolerance, check),
            'loss': _written_law('loss [dB]', section.loss_db, voltages, points, tolerance, check, hold=True)}
    lines, internal, parameters, notes = _voltage_side(port, seen, laws, voltages)
    notes = [f'electrode of {electrode.length:.6g} m seen from its input, termination included; linear, one bias',
             f'input admittance: {admittance.poles.size} poles, off by at most {admittance.error:.2g} S up to '
             f'{admittance.highest:.4g} Hz, passive at the checked frequencies'] + notes
    return _phase_section_text(name, lines, internal, parameters, notes)


def _phase_section_text(name, lines, internal, parameters, notes) -> str:
    """Module of a phase section whose `lines` assign phase and loss."""
    lines = lines + [
        'phase = phase + phase_offset;',
        f'gain = exp(-{_HALF_DECIBEL!r}*loss);',
        'V(out_re) <+ gain*(V(in_re)*cos(phase) + V(in_im)*sin(phase));',
        'V(out_im) <+ gain*(V(in_im)*cos(phase) - V(in_re)*sin(phase));']
    title = 'optical phase and loss section, A_out = 10^(-loss/20) exp(-j phase) A_in, laws of the junction voltage'
    return _module(name, [title] + notes,
                   [('inout', ['p', 'n']), ('input', ['in_re', 'in_im']), ('output', ['out_re', 'out_im'])],
                   internal, [('real', 'phase_offset', '0.0', '(-inf:inf)', 'rad, added to the phase')] + parameters,
                   lines)


def ring_modulator_verilog_a(name, ring, reference_frequency, voltages=None, capacitance=0.0, series_resistance=0.0,
                             leakage=0.0, tolerance=1e-3) -> str:
    """Verilog-A text of a RingModulator for light around reference_frequency [Hz]: ports p, n, in_re, in_im, out_re,
    out_im (through), and drop_re, drop_im where drop_rate > 0; parameter resonance_offset [Hz], the ring frequency at
    shift 0 minus the reference frequency (change it to tune the ring or the laser). The other arguments as in
    phase_section_verilog_a."""
    check = ring.model_check
    reference_frequency = positive('reference_frequency', reference_frequency, 'Hz')
    voltages, points = _voltage_range(voltages)
    ring.transmission(points, reference_frequency)                      # refuses gain and a far resonance
    port = _electrical_port('p', 'n', voltages, points, capacitance, series_resistance, leakage, tolerance, check)
    bandwidth = _pole(ring.response, capacitance, series_resistance, points, check)
    laws = {'shift': _written_law('frequency shift [Hz]', ring.shift, voltages, points, tolerance, check),
            'loss_rate': _written_law('internal loss rate [1/s]', ring.internal_rate, voltages, points, tolerance,
                                      check, hold=True)}
    lines, internal, parameters, notes = _voltage_side(port, bandwidth, laws, voltages)
    outer = ring.external_rate + ring.drop_rate
    lifetime = _number(2.0 / (outer + float(np.mean(law_values(ring.internal_rate, points)))))    # scales the equation
    lines = lines + [
        'detuning = 6.283185307179586*(resonance_offset + shift);',
        f'half_width = 0.5*(loss_rate + {_number(outer)});',
        f'I(b_re) <+ ddt({lifetime}*V(b_re)) + {lifetime}*(half_width*V(b_re) + detuning*V(b_im) '
        f'- {_number(ring.external_rate)}*V(in_re));',
        f'I(b_im) <+ ddt({lifetime}*V(b_im)) + {lifetime}*(half_width*V(b_im) - detuning*V(b_re) '
        f'- {_number(ring.external_rate)}*V(in_im));',
        'V(out_re) <+ V(in_re) - V(b_re);',
        'V(out_im) <+ V(in_im) - V(b_im);']
    ports = [('inout', ['p', 'n']), ('input', ['in_re', 'in_im']), ('output', ['out_re', 'out_im'])]
    if ring.drop_rate > 0.0:
        ports.append(('output', ['drop_re', 'drop_im']))
        factor = _number(math.sqrt(ring.drop_rate / ring.external_rate))
        lines += [f'V(drop_{part}) <+ {factor}*V(b_{part});' for part in ('re', 'im')]
    title = ['microring modulator, one resonance: db/dt = (j detuning - half_width) b + external A_in, '
             'A_out = A_in - b',
             f'reference frequency f0 = {reference_frequency!r} Hz'
             + ('' if math.isinf(ring.free_spectral_range) else
                f'; valid while light and resonance are far closer than the free spectral range '
                f'{ring.free_spectral_range:.4g} Hz')]
    return _module(name, title + notes, ports, internal + ['b_re', 'b_im'],
                   [('real', 'resonance_offset', _number(ring.resonance_frequency - reference_frequency), '(-inf:inf)',
                     'Hz, ring at shift 0 minus f0')] + parameters, lines)


def photodiode_verilog_a(name, responsivity, voltages=None, capacitance=0.0, series_resistance=0.0, dark_current=0.0,
                         tolerance=1e-3, model_check=SCRIPT_STRICT) -> str:
    """Verilog-A text of a photodiode: ports cathode, anode, in_re, in_im; the current responsivity [A/W] x |A|^2 +
    dark_current flows from cathode to anode inside. capacitance [F] and dark_current [A] are laws of the reverse bias
    V(cathode, anode) of the junction (a constant dark current flows at 0 V too), the other arguments as in
    phase_section_verilog_a. Shot noise is not written."""
    responsivity = positive('responsivity', responsivity, 'A/W')
    voltages, points = _voltage_range(voltages)
    port = _electrical_port('cathode', 'anode', voltages, points, capacitance, series_resistance, dark_current,
                            tolerance, model_check)
    lines, internal, parameters, notes = _voltage_side(port, None, {}, voltages)
    lines = lines + [f'I({port.node}, anode) <+ responsivity*(V(in_re)*V(in_re) + V(in_im)*V(in_im));']
    return _module(name, ['photodiode, responsivity |A|^2 + dark current from cathode to anode'] + notes,
                   [('inout', ['cathode', 'anode']), ('input', ['in_re', 'in_im'])], internal,
                   [('real', 'responsivity', _number(responsivity), '(0:inf)', 'A/W')] + parameters, lines)


def coupler_verilog_a(name, fraction=0.5, loss_db=0.0) -> str:
    """Verilog-A text of an ideal 2 x 2 coupler, splitter and combiner of MachZehnder with fraction = split / combine:
        out1 = sqrt(fraction) in1 + sqrt(1 - fraction) in2,    out2 = sqrt(1 - fraction) in1 - sqrt(fraction) in2
    times the field factor of loss_db. Ports in1_re, in1_im, in2_re, in2_im, out1_re, out1_im, out2_re, out2_im, an
    unused input to ground; parameters fraction, loss_db."""
    fraction, loss_db = float(fraction), not_negative('loss_db', loss_db, 'dB')
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f'coupler_verilog_a: fraction must lie in [0, 1], got {fraction!r}')
    lines = [f'gain = exp(-{_HALF_DECIBEL!r}*loss_db);', 'bar = gain*sqrt(fraction);',
             'crossed = gain*sqrt(1.0 - fraction);']
    for part in ('re', 'im'):
        lines += [f'V(out1_{part}) <+ bar*V(in1_{part}) + crossed*V(in2_{part});',
                  f'V(out2_{part}) <+ crossed*V(in1_{part}) - bar*V(in2_{part});']
    return _module(name, ['ideal coupler: out1 = sqrt(fraction) in1 + sqrt(1 - fraction) in2, '
                          'out2 = sqrt(1 - fraction) in1 - sqrt(fraction) in2; ground an unused input'],
                   [('input', ['in1_re', 'in1_im', 'in2_re', 'in2_im']),
                    ('output', ['out1_re', 'out1_im', 'out2_re', 'out2_im'])], [],
                   [('real', 'fraction', _number(fraction), '[0:1]', 'power fraction in1 to out1'),
                    ('real', 'loss_db', _number(loss_db), '[0:inf)', 'dB')], lines)
