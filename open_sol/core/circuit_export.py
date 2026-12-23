"""SPICE `.subckt` export of lumped port matrices (numpy only): coil R / L matrices (also from a complex impedance
matrix at one frequency) and Maxwell capacitance / conductance matrices of terminals (also from a complex admittance
matrix), written as text the core netlist parser reads back (R L C K V H elements, numbers in %.12g).

Inputs are plain arrays and port names, never physics objects (core imports no physics): e.g. the (names, Z) of a
magnetic `impedance_matrix()` (per metre on planar 2D meshes: per_length=True with the depth as length), the
(names, L) of `inductance_matrix()`, or a terminal capacitance / conductance matrix and its terminal names.

kind 'pair' (coils): port k is a two-terminal winding between pins `<port>_p` and `<port>_n` (current entering at
`_p`, the matrices' sign convention). Winding k is a series chain `_p` -> [V sense, 0 V] -> [R_kk] -> [H per non-zero
mutual R_kj] -> [L_k] -> `_n`; the inductances couple through K elements k_ij = L_ij / sqrt(L_ii L_jj) (dots at the
`_p` side), the mutual (eddy-current) resistances through CCVS H elements sensing the other windings' 0 V sources
(only written when some mutual R is non-zero). L must be symmetric positive definite, R symmetric positive
semidefinite (_pair_elements: refused, or written with a warning with model_check 'warning').

kind 'node' (terminals): port k is pin `<port>` against the common reference pin `ref` (connect it to '0' for ground
/ infinity). Maxwell matrices become branch elements: to the reference C_k0 = sum_j C_kj, between ports
C_ij(branch) = -C_ij (resistors R = 1 / G likewise). Branches within round-off of zero (|b| <= clamp_tolerance x the
largest diagonal entry involved) are dropped; a more negative branch is non-physical and refused (model_check
'warning': written as a negative element). An open-circuit resistance matrix instead (V_i = sum_j R_ij I_j, I into the
pins, e.g. thermal resistances between heat sources) is written as the 'pair' chains `<port>` -> ... -> `ref`: its
inverse need not be a network of positive resistors.

Element names are index based and deterministic (port k counts from 1, listed in the header comment): V<k> / R<k> /
L<k> / H<k>_<j> / K<i>_<j> (pair), C<i>_0 / C<i>_<j> / R<i>_0 / R<i>_<j> (node); internal winding nodes are
i<k>_<m>. Names are sanitised to [A-Za-z0-9_] tokens; a collision after sanitising (case-insensitive) raises."""
import math
import re

import numpy as np

from .model_check import STRICT

KINDS = ('pair', 'node')
REFERENCE_PIN = 'ref'
_UNSAFE = re.compile(r'[^A-Za-z0-9_]')
_GROUND_NAMES = ('0', 'gnd')   # core.circuit.GROUND_NAMES (kept local: circuit.py imports nothing from here)


def spice_name(name, what='name') -> str:
    """SPICE-safe token of the name (every character outside [A-Za-z0-9_] becomes '_'); ValueError when empty."""
    token = _UNSAFE.sub('_', str(name).strip())
    if not token:
        raise ValueError(f'{what}: {name!r} gives an empty SPICE name')
    return token


def terminal_resistances(text, label='network') -> tuple:
    """(pins, R (n, n) [ohm]) of the first `.subckt` of a netlist text whose last pin is REFERENCE_PIN: the DC voltages
    of the pins against ref for 1 A into each pin, the others open (capacitors open, inductors shorted). ValueError
    without such a subcircuit, or with diodes, switches or transistors in it."""
    from .circuit_mna import CircuitSystem
    from .circuit_netlist import parse_netlist
    cards = (line.split() for line in text.splitlines())
    header = next((tokens[1:] for tokens in cards if tokens and tokens[0].lower() == '.subckt'), None)
    if header is None or len(header) < 3 or header[-1].lower() != REFERENCE_PIN:
        raise ValueError(f'{label}: needs a line .subckt <name> <pins> {REFERENCE_PIN}, as the exported networks '
                         'have it')
    name, pins = header[0], tuple(header[1:-1])
    drives = ''.join(f'Idrive{k} 0 pin{k} 0\n' for k in range(len(pins)))
    nodes = ' '.join(f'pin{k}' for k in range(len(pins)))
    system = CircuitSystem(parse_netlist(f'{text}\n{drives}Xnetwork {nodes} 0 {name}\n', label), label)
    operator, sources = system.harmonic_operator(0.0)
    columns = {element.name.lower(): k for k, element in enumerate(system.sources)}
    chosen = [columns[f'idrive{k}'] for k in range(len(pins))]
    try:
        voltages = np.linalg.solve(operator.real, -sources[:, chosen])
    except np.linalg.LinAlgError:
        raise ValueError(f'{label}: a pin has no path to {REFERENCE_PIN} at zero frequency') from None
    return pins, voltages[[system.index(f'pin{k}') for k in range(len(pins))]]


def port_tokens(label, port_names, reference) -> list:
    """spice_name of every port; ValueError (starting with label) without ports, for two names that give one token
    (case-insensitive) and, with a reference pin, for the ground names and `ref`."""
    if isinstance(port_names, str):
        raise ValueError(f'{label}: port_names must be a sequence of names, got the string {port_names!r}')
    ports = [spice_name(port, f'{label} port') for port in port_names]
    if not ports:
        raise ValueError(f'{label}: needs at least one port')
    seen = {}
    for original, port in zip(port_names, ports):
        key = port.lower()
        if key in seen:
            raise ValueError(f'{label}: ports {seen[key]!r} and {original!r} give the same SPICE name {port!r}')
        seen[key] = original
        if reference and (key in _GROUND_NAMES or key == REFERENCE_PIN):
            raise ValueError(f"{label}: port name {port!r} is reserved (ground '0' / 'gnd', reference pin "
                             f"{REFERENCE_PIN!r})")
    return ports


def rename_subckt(text, name) -> str:
    """lumped_subckt text with its `.subckt` / `.ends` name replaced by spice_name(name) (the run-directory clash rule
    of model.definition_helpers.run_export); ValueError unless the text holds exactly one `.subckt` line and one
    `.ends` line naming the same subckt (the lumped_subckt layout)."""
    lines = str(text).split('\n')
    heads = [index for index, line in enumerate(lines) if line.split()[:1] == ['.subckt']]
    ends = [index for index, line in enumerate(lines) if line.split()[:1] == ['.ends']]
    if len(heads) != 1 or len(ends) != 1:
        raise ValueError(f'rename_subckt: expected one .subckt and one .ends line (lumped_subckt text), got '
                         f'{len(heads)} and {len(ends)}')
    head = lines[heads[0]].split()
    if len(head) < 2 or lines[ends[0]].split()[1:] != head[1:2]:
        raise ValueError(f'rename_subckt: .subckt line {lines[heads[0]]!r} and .ends line {lines[ends[0]]!r} do not '
                         'name the same subckt')
    subckt = spice_name(name, 'rename_subckt name')
    lines[heads[0]] = ' '.join(['.subckt', subckt] + head[2:])
    lines[ends[0]] = f'.ends {subckt}'
    return '\n'.join(lines)


def _number(value) -> str:
    return '%.12g' % float(value)


def _real_matrix(value, count, what, length) -> np.ndarray:
    """(count, count) finite float64 copy of the matrix (a scalar for one port), times length."""
    if np.iscomplexobj(value):
        raise ValueError(f'{what} must be real (pass a complex matrix as impedance / admittance with a frequency)')
    matrix = np.array(value, dtype=np.float64)
    if matrix.ndim == 0 and count == 1:
        matrix = matrix.reshape(1, 1)
    if matrix.shape != (count, count):
        raise ValueError(f'{what} must be {count} x {count} (one row per port), got shape {matrix.shape}')
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f'{what} has non-finite entries')
    return matrix * length


def _symmetric(matrix, what, tolerance) -> np.ndarray:
    """(A + A^T) / 2 after checking |A - A^T| <= tolerance x max |A|."""
    scale = float(np.max(np.abs(matrix)))
    asymmetry = float(np.max(np.abs(matrix - matrix.T)))
    if asymmetry > tolerance * scale:
        raise ValueError(f'{what} is not symmetric: max |A - A^T| = {asymmetry:.3g} > {tolerance:g} x max |A| = '
                         f'{scale:.3g} (a non-reciprocal matrix has no R / L / C / G network)')
    return 0.5 * (matrix + matrix.T)


def _split_complex(value, count, what, omega, length) -> tuple:
    """(real part, imaginary part / omega) of a complex (count, count) matrix, times length."""
    matrix = np.array(value, dtype=np.complex128)
    if matrix.ndim == 0 and count == 1:
        matrix = matrix.reshape(1, 1)
    if matrix.shape != (count, count):
        raise ValueError(f'{what} must be {count} x {count} (one row per port), got shape {matrix.shape}')
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f'{what} has non-finite entries')
    matrix = matrix * length
    return matrix.real.copy(), matrix.imag / omega


def lumped_subckt(name, port_names, kind='pair', resistance=None, inductance=None, capacitance=None,
                  conductance=None, impedance=None, admittance=None, frequency=None, per_length=False, length=None,
                  comment=None, symmetry_tolerance=1e-6, clamp_tolerance=1e-9, model_check=STRICT) -> str:
    """SPICE `.subckt <name> <pins> ... .ends <name>` text of a lumped port network (module header for the layout).

    kind 'pair': resistance [ohm] and / or inductance [H] (n, n), or impedance [ohm] (complex (n, n)) at `frequency`
    [Hz]: R = Re Z, L = Im Z / (2 pi f). Pins `<port>_p <port>_n` per port.
    kind 'node': capacitance [F] and / or conductance [S] Maxwell matrices (n, n), or admittance [S] (complex) at
    `frequency`: G = Re Y, C = Im Y / (2 pi f), or alone the open-circuit resistance [ohm] (n, n). Pins `<port>` per
    port, then `ref`.
    per_length True: the matrices are per metre (H/m, ohm/m, F/m, S/m) and are multiplied by `length` [m] (required;
    stated in a comment line); per_length False refuses a length. frequency is required with impedance / admittance and
    otherwise only noted in a comment. comment: text (lines) written as '*' comment lines at the top.
    symmetry_tolerance: allowed max |A - A^T| relative to max |A|; clamp_tolerance: round-off level (relative to the
    largest diagonal entry involved) below which branches / negative eigenvalues count as zero.
    ValueError on a non-symmetric matrix, on name collisions and on arguments that do not fit the kind; an indefinite
    (L) or non-passive (R, branch C / G) matrix goes to model_check.refuse (core.model_check: an error unless
    overridden, then written as it is)."""
    if kind not in KINDS:
        raise ValueError(f'lumped_subckt: kind must be one of {KINDS}, got {kind!r}')
    label = f"lumped_subckt '{name}'"
    subckt = spice_name(name, f'{label} name')
    ports = port_tokens(label, port_names, reference=kind == 'node')
    count = len(ports)
    if not symmetry_tolerance >= 0.0 or not clamp_tolerance >= 0.0:
        raise ValueError(f'{label}: symmetry_tolerance and clamp_tolerance must be >= 0')

    pair_inputs = {'resistance': resistance, 'inductance': inductance, 'impedance': impedance}
    node_inputs = {'capacitance': capacitance, 'conductance': conductance, 'admittance': admittance}
    if kind == 'node' and resistance is not None:   # the open-circuit form, on its own
        if any(value is not None for value in node_inputs.values()):
            raise ValueError(f"{label}: kind 'node' takes either the open-circuit resistance or capacitance / "
                             'conductance / admittance, not both')
        node_inputs['resistance'] = pair_inputs.pop('resistance')
    own, other = (pair_inputs, node_inputs) if kind == 'pair' else (node_inputs, pair_inputs)
    wrong = [key for key, value in other.items() if value is not None]
    if wrong:
        raise ValueError(f"{label}: kind {kind!r} does not take {', '.join(wrong)} (pair: resistance / inductance / "
                         "impedance; node: capacitance / conductance / admittance)")
    complex_key = 'impedance' if kind == 'pair' else 'admittance'
    real_keys = [key for key in own if key != complex_key and own[key] is not None]
    if own[complex_key] is not None and real_keys:
        raise ValueError(f"{label}: give either {complex_key} or {' / '.join(k for k in own if k != complex_key)}, "
                         'not both')
    if own[complex_key] is None and not real_keys:
        raise ValueError(f"{label}: kind {kind!r} needs {' and / or '.join(k for k in own if k != complex_key)} or "
                         f'{complex_key}')

    if per_length:
        if length is None or not (math.isfinite(float(length)) and float(length) > 0.0):
            raise ValueError(f'{label}: per-length matrices need an explicit length > 0 [m], got {length!r}')
        scale = float(length)
    else:
        if length is not None:
            raise ValueError(f'{label}: a length is only used with per_length=True (the matrices are totals)')
        scale = 1.0
    if frequency is not None and not (math.isfinite(float(frequency)) and float(frequency) > 0.0):
        raise ValueError(f'{label}: frequency must be > 0 [Hz], got {frequency!r}')
    if own[complex_key] is not None and frequency is None:
        raise ValueError(f'{label}: {complex_key} needs the frequency [Hz] it was computed at')

    lines = []
    if comment is not None:
        lines += ['* ' + text for text in str(comment).splitlines()]
    lines.append(f'* lumped_subckt kind {kind}: ' + ' '.join(f'{k + 1}={port}' for k, port in enumerate(ports)))
    if per_length:
        lines.append(f'* length {_number(scale)} m: the per-length matrices are multiplied by it')
    if frequency is not None:
        lines.append(f'* extracted at frequency {_number(frequency)} Hz')

    if kind == 'pair':
        if impedance is not None:
            resistance, inductance = _split_complex(impedance, count, f'{label} impedance',
                                                    2.0 * math.pi * float(frequency), scale)
        else:
            if resistance is not None:
                resistance = _real_matrix(resistance, count, f'{label} resistance', scale)
            if inductance is not None:
                inductance = _real_matrix(inductance, count, f'{label} inductance', scale)
        pins = [f'{port}_{side}' for port in ports for side in 'pn']
        body = _pair_elements(label, ports, resistance, inductance, symmetry_tolerance, clamp_tolerance,
                              model_check)
    else:
        if admittance is not None:
            conductance, capacitance = _split_complex(admittance, count, f'{label} admittance',
                                                      2.0 * math.pi * float(frequency), scale)
        else:
            if capacitance is not None:
                capacitance = _real_matrix(capacitance, count, f'{label} capacitance', scale)
            if conductance is not None:
                conductance = _real_matrix(conductance, count, f'{label} conductance', scale)
        pins = ports + [REFERENCE_PIN]
        body = []
        if resistance is not None:
            body = _pair_elements(label, ports, _real_matrix(resistance, count, f'{label} resistance', scale), None,
                                  symmetry_tolerance, clamp_tolerance, model_check,
                                  ends=[(port, REFERENCE_PIN) for port in ports])
        for letter, matrix, what in (('C', capacitance, 'capacitance'), ('R', conductance, 'conductance')):
            if matrix is not None:
                body += _node_elements(label, letter, ports, _symmetric(matrix, f'{label} {what}',
                                                                         symmetry_tolerance),
                                       what, clamp_tolerance, model_check)
        if not body:
            raise ValueError(f'{label}: every branch is zero (no element to write)')
    lines.append(f'.subckt {subckt} ' + ' '.join(pins))
    lines += body
    lines.append(f'.ends {subckt}')
    return '\n'.join(lines) + '\n'


def _pair_elements(label, ports, resistance, inductance, symmetry_tolerance, clamp_tolerance, model_check,
                   ends=None) -> list:
    """Element lines of the windings (module header chain), K lines last. An indefinite L with every self inductance
    > 0 (the K factors need it) and a negative eigenvalue of R go to model_check.refuse. ends: the (first, last) node
    of each chain (None: `<port>_p`, `<port>_n`)."""
    count = len(ports)
    if inductance is not None:
        inductance = _symmetric(inductance, f'{label} inductance', symmetry_tolerance)
        try:
            np.linalg.cholesky(inductance)
        except np.linalg.LinAlgError:
            eigenvalues = np.linalg.eigvalsh(inductance)
            message = (f'{label}: the inductance matrix is not positive definite (eigenvalues '
                       f'{", ".join(_number(e) for e in eigenvalues)} H): no passive coupled-inductor model')
            if not np.all(np.diag(inductance) > 0.0):
                raise ValueError(message) from None
            model_check.refuse(message, 'the K lines are written as computed (a factor beyond 1 is refused by many '
                                        'SPICE programs); the magnetic energy can be negative, so currents of a '
                                        'transient simulation may grow without limit')
    drop_negative = 0.0   # a negative R_kk within round-off
    mutual_resistance = False
    if resistance is not None:
        resistance = _symmetric(resistance, f'{label} resistance', symmetry_tolerance)
        eigenvalues = np.linalg.eigvalsh(resistance)
        drop_negative = clamp_tolerance * float(np.max(np.abs(eigenvalues)))
        if eigenvalues[0] < -drop_negative:
            model_check.refuse(f'{label}: the resistance matrix is not positive semidefinite (eigenvalues '
                               f'{", ".join(_number(e) for e in eigenvalues)} ohm): it would generate power',
                               'the resistances are written as computed, negative ones too; the network can release '
                               'energy, so its losses are unreliable and a transient simulation may grow')
        mutual_resistance = bool(np.any(resistance[~np.eye(count, dtype=bool)] != 0.0))
    lines = []
    for k, port in enumerate(ports):
        index = k + 1
        chain = []   # (element name, value text or controller + value text)
        if mutual_resistance:
            chain.append((f'V{index}', '0'))
        if resistance is not None and (resistance[k, k] > 0.0 or resistance[k, k] < -drop_negative):
            chain.append((f'R{index}', _number(resistance[k, k])))
        if mutual_resistance:
            for j in range(count):
                if j != k and resistance[k, j] != 0.0:
                    chain.append((f'H{index}_{j + 1}', f'V{j + 1} {_number(resistance[k, j])}'))
        if inductance is not None:
            chain.append((f'L{index}', _number(inductance[k, k])))
        if not chain or (mutual_resistance and len(chain) == 1):
            raise ValueError(f"{label}: winding '{port}' has zero resistance and no inductance (a short: no element "
                             'to write)')
        first, last = (f'{port}_p', f'{port}_n') if ends is None else ends[k]
        nodes = [first] + [f'i{index}_{m + 1}' for m in range(len(chain) - 1)] + [last]
        for m, (element, value) in enumerate(chain):
            lines.append(f'{element} {nodes[m]} {nodes[m + 1]} {value}')
    if inductance is not None:
        diagonal = np.sqrt(np.diag(inductance))
        for i in range(count):
            for j in range(i + 1, count):
                if inductance[i, j] != 0.0:
                    coupling = inductance[i, j] / (diagonal[i] * diagonal[j])
                    lines.append(f'K{i + 1}_{j + 1} L{i + 1} L{j + 1} {_number(coupling)}')
    return lines


def _node_elements(label, letter, ports, matrix, what, clamp_tolerance, model_check) -> list:
    """Branch lines of a symmetric Maxwell matrix: letter 'C' (capacitors = branch values) or 'R' (resistors =
    1 / branch conductance); round-off branches dropped, negative ones go to model_check.refuse."""
    count = len(ports)
    diagonal = np.abs(np.diag(matrix))
    lines = []

    def branch(element, a, b, value, scale):
        if abs(value) <= clamp_tolerance * scale:
            return
        if value < 0.0:
            model_check.refuse(
                f'{label}: {what} branch {a}-{b} is {_number(value)} < 0 (beyond round-off {clamp_tolerance:g} x '
                f'{_number(scale)}): not a Maxwell matrix of a passive network',
                f"the branch is written as a negative {'capacitor' if letter == 'C' else 'resistor'}: the matrix is "
                'reproduced, but many SPICE programs refuse it and a transient simulation may grow without limit')
        if letter == 'R':
            value = 1.0 / value
            if not math.isfinite(value):
                raise ValueError(f'{label}: {what} branch {a}-{b} gives a non-finite resistance')
        lines.append(f'{element} {a} {b} {_number(value)}')

    for i in range(count):
        branch(f'{letter}{i + 1}_0', ports[i], REFERENCE_PIN, float(np.sum(matrix[i])), diagonal[i])
    for i in range(count):
        for j in range(i + 1, count):
            branch(f'{letter}{i + 1}_{j + 1}', ports[i], ports[j], -float(matrix[i, j]),
                   max(diagonal[i], diagonal[j]))
    return lines
