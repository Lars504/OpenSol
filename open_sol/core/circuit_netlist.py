"""SPICE-like netlist parser of the external circuits (numpy only, no MNA): elements, .model cards (validated by
core.circuit_devices.make_model), .param, .subckt definitions flattened at parse time, IC= on C / L. The MNA engines
(core.circuit) read only the flat Netlist this returns.

Lines: one element or card per line; '*' starts a comment line, ';' an inline comment, a line starting with '+'
continues the line before it (comment lines between are skipped); '=' may carry spaces around it. Node '0' (or 'gnd')
is ground and global (also inside subcircuits); node names are case-sensitive, element / model / subcircuit /
parameter names case-insensitive. Values are SPICE numbers (core.circuit_sources.parse_value: suffixes f p n u m k
meg g t, trailing unit letters ignored) or parameter references (below).
    R<name> n+ n- value           R, L and C > 0 (a negative one: refused, or a warning with model_check 'warning')
    L<name> n+ n- value [IC=i0]   initial current (from n+ through L to n-) of a transient run; default 0
    C<name> n+ n- value [IC=v0]   initial voltage v(n+) - v(n-) of a transient run; default 0
    C<name> n+ n- TUNED_AT=f COIL=X<coil> [TYPE=SERIES | PARALLEL]   a capacitor whose value the field solve finds: the
                                  one that cancels the reactance of that field device at f [Hz], every other device
                                  open (core.circuit.tuned_capacitance; harmonic field circuits only, not in a .subckt)
    K<name> L<a> L<b> k           mutual inductance M = k sqrt(La Lb), 0 < |k| <= 1 (dots at each inductor's n+); the
                                  K of three or more coupled inductors must form a passive set (_check_passive:
                                  else refused, or a warning with model_check 'warning')
    V<name> n+ n- [DC v] [AC mag [phase_deg]] [SIN(...) | PWL(...) | PULSE(...) | PWM(...)]   (core.circuit_sources)
    I<name> n+ n- (as V; the current flows from n+ through the source to n-)
    E<name> n+ n- nc+ nc- gain    v(n+) - v(n-) = gain (v(nc+) - v(nc-))
    G<name> n+ n- nc+ nc- gm      current gm (v(nc+) - v(nc-)) from n+ through the source to n-
    H<name> n+ n- <branch> r      v(n+) - v(n-) = r I(branch)
    F<name> n+ n- <branch> gain   current gain I(branch) from n+ through the source to n-
    D<name> anode cathode model                           diode (.model type D)
    S<name> n+ n- nc+ nc- model                           voltage-controlled switch (.model type SW: RON ROFF VT VH)
    S<name> n+ n- model PULSE(...) | PWM(...)             time-controlled switch: on while the waveform > 0.5
                                                          (SWITCH_ON_LEVEL; the model's RON / ROFF, VT / VH unused)
    S<name> n+ n- model CONTROL(<switch>)                 controlled by a switch outside the netlist (a threshold
                                                          switch of the model: circuit_sources.SwitchControl)
    M<name> drain gate source bulk model                  MOSFET (.model type NMOS / PMOS; W, L are model params)
    Q<name> collector base emitter model                  BJT (.model type NPN / PNP)
    J<name> drain gate source model                       JFET (.model type NJF / PJF; VTO < 0 = depletion, both)
    T<name> a+ a- b+ b- Z0=z TD=t | Z0=z F=f [NL=n]   an ideal lossless transmission line from port a to port b
                                  (core.circuit_lines): impedance [ohm] and delay [s], or the length in wavelengths
                                  at f [Hz] (TD = NL / F; NL default 0.25); no IC=, no F / H of its currents (put a
                                  0 V source in series)
    X<name> n+ n- <feature>       a field device: a coil / terminal feature of the physics with drive 'circuit'
                                  (current from n+ into the device, out at n-; device voltage v(n+) - v(n-))
    X<name> n1 n2 ... <subckt> [NAME=value ...]   an instance of a .subckt (flattened, below)
<branch> names an element with a branch current (BRANCH_KINDS: V, L, X, E, H; its current from n+ through it to n-).
A bare number after the nodes of a source is its DC value.

Cards (any other '.' card raises naming it; CARDS):
    .param NAME=value [NAME=value ...]   global parameters, usable anywhere in the netlist (also before the card); a
                                         value is a number or an earlier parameter's name (no expressions)
    .model <name> <type>(NAME=value ...)  or  .model <name> <type> NAME=value ...   (commas optional) a device model
                                         of core.circuit_devices.MODEL_TYPES (d sw nmos pmos npn pnp njf pjf),
                                         parameters MODEL_PARAMETERS; global; an element must name a model of its
                                         own device
    .subckt <name> pin1 pin2 ... [PARAMS:] [NAME=default ...]   ...element lines...   .ends [<name>]
    .end                                 ends the netlist (only comments may follow)
.param and .model belong to the top level (not inside a .subckt); .subckt definitions do not nest, but a subcircuit
may instantiate others (any order of definition; recursion and nesting deeper than MAX_SUBCKT_DEPTH raise). An
instance must connect exactly the subcircuit's pins; NAME=value after the subcircuit name overrides that subcircuit's
declared parameters (evaluated where the instance stands); the body sees the global .param values, then its own.
Every .subckt is checked even when never instantiated.

Parameter references (names only, no expressions): a value position holds a number, a parameter name or {name};
inside source waveforms (V / I, time-controlled S) {name} and bare parameter names are substituted textually. Names
are identifiers ([A-Za-z_][A-Za-z0-9_]*) other than the keywords RESERVED_NAMES. In a model file braces also take an
expression of the model's parameters: outer_braces finds these, and the model replaces them by numbers
(model.braced_text) before parse_netlist reads the text.

Flattening: an instance X1 of a subcircuit contributes its elements as 'X1.<element>' (nested 'X1.X2.<element>')
and its internal nodes as 'X1.<node>'; pins map to the instance's nodes, '0' / 'gnd' stay ground. K / F / H inside a
subcircuit name elements of the same subcircuit (written locally: 'L1', resolved to 'X1.L1'); at the top level they
may name a flattened element ('X1.L1'). X ambiguity: an X line whose last token (before any NAME=value) names a
.subckt is an instance, else a field device (2 nodes + feature name) - a subcircuit named like a field feature
shadows the feature. Field devices may sit inside a subcircuit (their element name is prefixed, the feature name is
not; a feature named twice raises)."""
import math
import re
from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np

from .circuit_devices import DEVICE_TERMINALS, MODEL_TYPES, make_model, series_resistances
from .circuit_sources import SourceSpec, SwitchControl, parse_source, parse_value
from .model_check import STRICT

GROUND_NAMES = ('0', 'gnd')
ELEMENT_KINDS = {'R': 'resistor', 'L': 'inductor', 'C': 'capacitor', 'V': 'voltage_source', 'I': 'current_source',
                 'E': 'vcvs', 'F': 'cccs', 'G': 'vccs', 'H': 'ccvs', 'K': 'mutual_inductance', 'X': 'field_device',
                 'D': 'diode', 'S': 'switch', 'M': 'mosfet', 'Q': 'bjt', 'J': 'jfet',
                 'T': 'transmission_line'}
BRANCH_KINDS = 'VLXEH'     # elements with a branch-current unknown (the controllers of F / H)
NONLINEAR_KINDS = 'DSMQJ'  # elements with a .model (core.circuit_devices); field-coupled harmonic solves refuse them
TRANSISTOR_KINDS = 'MQJ'   # of those: a result row's voltage is from the first terminal to the third
MODEL_DEVICES = {'D': 'diode', 'S': 'switch', 'M': 'mosfet', 'Q': 'bjt', 'J': 'jfet'}   # -> circuit_devices device
CARDS = ('.param', '.model', '.subckt', '.ends', '.end')
RESERVED_NAMES = frozenset(('DC', 'AC', 'SIN', 'PWL', 'PULSE', 'PWM', 'IC', 'PARAMS'))
SWITCH_ON_LEVEL = 0.5      # a time-controlled switch is on while its waveform exceeds this
MAX_SUBCKT_DEPTH = 32      # subcircuit instances nested deeper raise (a guard; recursion raises on its own)
DEFAULT_WAVELENGTHS = 0.25   # NL of a T element given by F
SERIES, PARALLEL = 'SERIES', 'PARALLEL'
TUNED_TYPES = (SERIES, PARALLEL)   # where a TUNED_AT capacitor stands: in series with its coil, or across it
Tuning = namedtuple('Tuning', 'frequency port kind')
Tuning.__doc__ = """How a capacitor is tuned: frequency [Hz], the name of the X element whose reactance it cancels, kind
of TUNED_TYPES."""
_PASSIVE_ROUNDING = 1e-12  # smallest eigenvalue of a coupling matrix taken as 0 (perfect coupling, |k| = 1), x its size

_EQUALS = re.compile(r'\s*=\s*')
_IDENTIFIER = re.compile(r'[A-Za-z_]\w*')
_BRACED = re.compile(r'\{\s*([A-Za-z_]\w*)\s*\}')
_REFERENCE = re.compile(r'\{\s*([A-Za-z_]\w*)\s*\}|(?<![\w.])([A-Za-z_]\w*)')   # {name} or a bare identifier
_ANY_BRACES = re.compile(r'\{([^{}]*)\}')
_TUNED_LINE = re.compile(r'^[ \t]*(C\w*)[ \t]+\S+[ \t]+\S+[ \t]+TUNED_AT[ \t]*=', re.IGNORECASE | re.MULTILINE)
_DECLARED = re.compile(r'([A-Za-z_]\w*)\s*=')   # the names of NAME=value assignments
_MODEL_TEXT = re.compile(r'([A-Za-z]\w*)\s*(?:\((.*)\))?\s*(.*)', re.DOTALL)
_SWITCH_WAVEFORM = re.compile(r'(PULSE|PWM)\s*\([^()]*\)', re.IGNORECASE)
_SWITCH_CONTROL = re.compile(r'(\bCONTROL\s*\(\s*)([A-Za-z_]\w*)(\s*\))', re.IGNORECASE)


def control_names(text) -> frozenset:
    """Names of the outside switches a netlist text names (S ... CONTROL(<name>)); comments count too."""
    return frozenset(match.group(2) for match in _SWITCH_CONTROL.finditer(text))


def tuned_names(text) -> list:
    """Names of the TUNED_AT capacitors a netlist text holds (the text may still have braces)."""
    return [match.group(1) for match in _TUNED_LINE.finditer(text)]


def event_switches(netlist) -> list:
    """Names of the S elements whose states are not known before the run: voltage-controlled, or controlled by a
    switch outside the netlist."""
    return [element.name for element in netlist.elements
            if element.kind == 'S' and (element.source is None or isinstance(element.source, SwitchControl))]


def outer_braces(text) -> list:
    """[(start, end, inside, line number)] of the {...} of a netlist text that name no parameter of the netlist itself
    (.param, .subckt defaults: {name} of those keeps its meaning, scopes as in the header): they are expressions of
    whoever wrote the netlist. ValueError for an unpaired brace and for an expression that takes a netlist parameter."""
    found, global_names, local_names, card = [], frozenset(), None, ''
    lines, start = [], 0
    for number, raw in enumerate(text.splitlines(keepends=True), start=1):
        line = raw.split(';', 1)[0].rstrip()
        if line.strip() and not line.lstrip().startswith('*'):
            lines.append((number, start, line))
        start += len(raw)
    headers = {}   # line number of a .subckt -> the names its header and continuation lines declare
    for number, _, line in lines:
        if not line.lstrip().startswith('+'):
            card, first = line.split()[0].lower(), number
        names = frozenset(name.upper() for name in _DECLARED.findall(_ANY_BRACES.sub('0', line)))
        if card == '.param':
            global_names |= names
        elif card == '.subckt':
            headers[first] = headers.get(first, frozenset()) | names
    earlier = set()   # names of the .param assignments before a brace: a value may name those only
    for number, start, line in lines:
        if not line.lstrip().startswith('+'):
            card = line.split()[0].lower()
            if card == '.subckt':
                local_names = headers[number]
            elif card == '.ends':
                local_names = None
        if line.count('{') != line.count('}') or '{' in _ANY_BRACES.sub('', line):
            raise ValueError(f'line {number}: a brace without its partner in {line.strip()!r}: an expression in braces '
                             'stands on one line, without braces inside')
        for match in _ANY_BRACES.finditer(line):
            if card == '.param':
                assigned = [name.upper() for name in _DECLARED.findall(_ANY_BRACES.sub('0', line[:match.start()]))]
                own = earlier.union(assigned[:-1])
            else:
                own = global_names if local_names is None or card == '.subckt' else global_names | local_names
            inside = match.group(1).strip()
            if inside.upper() in own:
                continue
            mixed = sorted(own.intersection(name.upper() for name in _IDENTIFIER.findall(inside)))
            if mixed:
                raise ValueError(f'line {number}: {match.group()} takes {mixed[0]!r} of the netlist (.param / .subckt) '
                                 'in an expression, which only parameters of the model can enter: define it there')
            found.append((start + match.start(), start + match.end(), inside, number))
        if card == '.param':
            earlier.update(name.upper() for name in _DECLARED.findall(_ANY_BRACES.sub('0', line)))
    return found


def rename_control(text, old, new) -> str:
    """The netlist text with the outside switch `old` named `new`."""
    return _SWITCH_CONTROL.sub(lambda match: match[1] + (new if match[2] == old else match[2]) + match[3], text)


@dataclass(frozen=True)
class Element:
    """One flat netlist element: name (as written; 'X1.R2' inside subcircuit instance X1), kind (ELEMENT_KINDS
    letter), node indices (-1 = ground; D / M / Q / J: the terminals in core.circuit_devices.DEVICE_TERMINALS order;
    T: a+ a- b+ b-), value (R, L, C; the gain / transconductance / transresistance of E, G, H, F; k of K; Z0 of T; NaN
    otherwise), source (V / I: the source; time-controlled S: its control waveform, on while > SWITCH_ON_LEVEL, or its
    SwitchControl), device
    (X: the feature name),
    control (E / G and voltage-controlled S: the controlling node pair), controller (F / H: the controlling branch
    element's flattened name; K: the two inductor names), model (D / S / M / Q / J: the circuit_devices.make_model
    record), model_name (as written on the .model card), ic (C: initial voltage, L: initial current; NaN = none), delay
    (T: TD [s]; NaN otherwise), tuning (Tuning of a C with TUNED_AT, whose value is NaN until the field has given
    it)."""
    name: str
    kind: str
    nodes: tuple
    value: float = math.nan
    source: SourceSpec | None = None
    device: str = ''
    control: tuple = ()
    controller: tuple = ()
    model: tuple | None = None
    model_name: str = ''
    ic: float = math.nan
    delay: float = math.nan
    tuning: Tuning | None = None


@dataclass(frozen=True)
class Netlist:
    """Parsed flat netlist: node names (index order, ground excluded; subcircuit internals 'X1.n3'), elements in netlist
    order (K excluded; subcircuit elements in place of their instance), the K couplings and the .model records by
    upper-case name."""
    nodes: tuple
    elements: tuple
    couplings: tuple = ()
    models: dict = field(default_factory=dict, hash=False)

    @property
    def devices(self) -> tuple:
        """X field-device elements in netlist order."""
        return tuple(element for element in self.elements if element.kind == 'X')

    @property
    def branch_elements(self) -> tuple:
        """Elements with a branch-current unknown (BRANCH_KINDS) in netlist order."""
        return tuple(element for element in self.elements if element.kind in BRANCH_KINDS)

    @property
    def nonlinear_elements(self) -> tuple:
        """D / S / M / Q / J elements (NONLINEAR_KINDS) in netlist order."""
        return tuple(element for element in self.elements if element.kind in NONLINEAR_KINDS)

    @property
    def tuned(self) -> tuple:
        """C elements with TUNED_AT in netlist order."""
        return tuple(element for element in self.elements if element.tuning is not None)

    @property
    def lines(self) -> tuple:
        """T transmission lines in netlist order."""
        return tuple(element for element in self.elements if element.kind == 'T')

    @property
    def n_unknowns(self) -> int:
        """Unknowns of the MNA (core.circuit_mna): nodes, one internal node per series resistance > 0 of a device
        model, branch currents, two port currents per transmission line."""
        return (len(self.nodes) + len(self.branch_elements) + 2 * len(self.lines)
                + sum(len(series_resistances(element.model)) for element in self.elements))


def line_step_text(netlist, time_step) -> str:
    """What is wrong with a time_step far longer than the shortest line delay (messages)."""
    line = min(netlist.lines, key=lambda element: element.delay)
    inductance, capacitance = line.value * line.delay, line.delay / line.value
    return (f'the time_step {time_step:.4g} s is far longer than the delay {line.delay:.4g} s of the transmission line '
            f'{line.name}, whose waves every step has to resolve: take a shorter time_step, or replace the line by its '
            f'lumped L = Z0 TD = {inductance:.4g} H in series and C = TD / Z0 = {capacitance:.4g} F across it, which '
            'is what so slow a circuit sees of it')


@dataclass
class _Subckt:
    name: str
    where: str
    pins: tuple
    defaults: dict              # upper-case parameter name -> value
    lines: list = field(default_factory=list)
    used: bool = False


def _number(token, scope, what) -> float:
    """Value of a value-position token: a SPICE number, a parameter name or {name}."""
    match = _BRACED.fullmatch(token)
    name = match.group(1) if match else token if _IDENTIFIER.fullmatch(token) else None
    if name is None:
        return parse_value(token, what)
    try:
        return scope[name.upper()]
    except KeyError:
        raise ValueError(f'{what}: unknown parameter {name!r} (defined in the netlist: '
                         f'{", ".join(sorted(scope)) or "none"}; a parameter of the model goes in braces)') from None


def _substitute(tokens, scope, what) -> list:
    """Tokens with {name} and bare parameter names replaced by their values (source / waveform text)."""
    def replace(match):
        braced, bare = match.groups()
        key = (braced or bare).upper()
        if key in scope:
            return repr(scope[key])
        if braced:
            raise ValueError(f'{what}: unknown parameter {braced!r} (defined: {", ".join(sorted(scope)) or "none"})')
        return bare
    return _REFERENCE.sub(replace, ' '.join(tokens)).split()


def _parameter_name(name, where) -> str:
    if not _IDENTIFIER.fullmatch(name) or name.upper() in RESERVED_NAMES:
        raise ValueError(f'{where}: {name!r} is no parameter name (an identifier other than '
                         f'{", ".join(sorted(RESERVED_NAMES))})')
    return name.upper()


def _assignments(tokens, where, what) -> list:
    """(name, value token) pairs of NAME=value tokens; ValueError on another token or a repeated name."""
    pairs, seen = [], set()
    for token in tokens:
        name, equals, value = token.partition('=')
        if not equals or not name or not value:
            raise ValueError(f'{where}: {what} expects NAME=value, got {token!r}')
        key = _parameter_name(name, where)
        if key in seen:
            raise ValueError(f'{where}: {what} gives {name!r} twice')
        seen.add(key)
        pairs.append((key, value))
    return pairs


def _logical_lines(text, label) -> list:
    """[(where, tokens)] of the element / card lines: comments stripped, '+' continuations joined, '=' tightened,
    stopped at .end (only comments may follow)."""
    lines, ended = [], None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(';', 1)[0].strip()
        if not line or line.startswith('*'):
            continue
        where = f'{label} line {number}'
        if ended is not None:
            raise ValueError(f'{where}: text after .end ({ended})')
        if line.startswith('+'):
            if not lines:
                raise ValueError(f'{where}: a continuation line (+) needs a line before it')
            lines[-1][1] += ' ' + line[1:]
            continue
        if line.split()[0].lower() == '.end':
            if len(line.split()) > 1:
                raise ValueError(f'{where}: .end takes nothing after it')
            ended = where
            continue
        lines.append([where, line])
    return [(where, tuple(_EQUALS.sub('=', line).split())) for where, line in lines]


def _model_card(where, tokens, scope):
    """(upper-case name, name as written, record) of a .model card."""
    if len(tokens) < 3 or '(' in tokens[1]:
        raise ValueError(f'{where}: .model takes a name and a type: .model <name> <type>(NAME=value ...)')
    name = tokens[1]
    match = _MODEL_TEXT.fullmatch(' '.join(tokens[2:]))
    if match is None:
        raise ValueError(f'{where}: .model {name}: cannot read {" ".join(tokens[2:])!r} as <type>(NAME=value ...)')
    model_type, inside, after = match.groups()
    if inside is not None and after.strip():
        raise ValueError(f'{where}: .model {name}: text after the closing parenthesis: {after.strip()!r}')
    body = inside if inside is not None else after
    if '(' in body or ')' in body:
        raise ValueError(f'{where}: .model {name}: unbalanced parentheses')
    params = {key: _number(value, scope, f'{where} .model {name} {key}')
              for key, value in _assignments(body.replace(',', ' ').split(), where, f'.model {name}')}
    try:
        record = make_model(model_type, params)
    except ValueError as exc:
        raise ValueError(f'{where}: .model {name}: {exc}') from exc
    return name.upper(), name, record


def _subckt_header(where, tokens, scope) -> _Subckt:
    if len(tokens) < 3:
        raise ValueError(f'{where}: .subckt takes a name and its pins: .subckt <name> pin1 ... [NAME=default ...]')
    name, rest = tokens[1], list(tokens[2:])
    split = next((k for k, token in enumerate(rest) if '=' in token or token.upper() == 'PARAMS:'), len(rest))
    pins, assigns = rest[:split], rest[split:]
    if assigns and assigns[0].upper() == 'PARAMS:':
        assigns = assigns[1:]
    if not pins:
        raise ValueError(f'{where}: .subckt {name} has no pins')
    for pin in pins:
        if pin.lower() in GROUND_NAMES:
            raise ValueError(f'{where}: .subckt {name}: ground {pin!r} cannot be a pin (it is global)')
    if len(set(pins)) != len(pins):
        raise ValueError(f'{where}: .subckt {name}: a pin is listed twice')
    defaults = {key: _number(value, scope, f'{where} .subckt {name} {key}')
                for key, value in _assignments(assigns, where, f'.subckt {name}')}
    return _Subckt(name, where, tuple(pins), defaults)


@dataclass
class _Pending:
    """A .subckt block before its header is read (its defaults may name .param values of any line)."""
    where: str
    tokens: tuple
    lines: list = field(default_factory=list)


def _split_cards(lines, label):
    """(global parameters, models by upper-case name, subcircuits by upper-case name, top-level element lines)."""
    params, model_cards, blocks, body = {}, [], [], []
    current = None
    for where, tokens in lines:
        head = tokens[0]
        if not head.startswith('.'):
            (current.lines if current is not None else body).append((where, tokens))
            continue
        card = head.lower()
        if card == '.subckt':
            if current is not None:
                raise ValueError(f'{where}: .subckt inside the .subckt of {current.where}: definitions do not nest '
                                 '(close it with .ends first)')
            current = _Pending(where, tokens)
        elif card == '.ends':
            if current is None:
                raise ValueError(f'{where}: .ends without .subckt')
            name = current.tokens[1] if len(current.tokens) > 1 else ''
            if len(tokens) > 2 or (len(tokens) == 2 and tokens[1].upper() != name.upper()):
                raise ValueError(f'{where}: .ends {" ".join(tokens[1:])} closes .subckt {name} ({current.where})')
            blocks.append(current)
            current = None
        elif card in ('.param', '.model'):
            if current is not None:
                raise ValueError(f'{where}: {card} inside the .subckt of {current.where}: write it at the top level '
                                 '(models and .param are global; subcircuit parameters go on the .subckt line)')
            if card == '.model':
                model_cards.append((where, tokens))
                continue
            if len(tokens) < 2:
                raise ValueError(f'{where}: .param takes NAME=value ...')
            for key, value in _assignments(tokens[1:], where, '.param'):
                if key in params:
                    raise ValueError(f'{where}: .param {key} defined twice')
                params[key] = _number(value, params, f'{where} .param {key}')
        else:
            raise ValueError(f'{where}: unsupported card {head!r} (supported: {", ".join(CARDS)})')
    if current is not None:
        raise ValueError(f'{label}: the .subckt of {current.where} has no .ends')
    models = {}
    for where, tokens in model_cards:
        key, name, record = _model_card(where, tokens, params)
        if key in models:
            raise ValueError(f'{where}: .model {name} defined twice')
        models[key] = (name, record)
    subckts = {}
    for block in blocks:
        subckt = _subckt_header(block.where, block.tokens, params)
        subckt.lines = block.lines
        if subckt.name.upper() in subckts:
            raise ValueError(f'{block.where}: .subckt {subckt.name} defined twice')
        subckts[subckt.name.upper()] = subckt
    return params, models, subckts, body


class _Flattener:
    """Builds the flat element list: expands instances recursively, prefixes names and internal nodes."""

    def __init__(self, label, params, models, subckts, model_check):
        self.label = label
        self.model_check = model_check
        self.params = params
        self.models = models
        self.subckts = subckts
        self.nodes = {}
        self.elements = []
        self.couplings = []
        self.lines = {}          # upper-case element / instance name -> where

    def node_index(self, name) -> int:
        if name.lower() in GROUND_NAMES:
            return -1
        return self.nodes.setdefault(name, len(self.nodes))

    def register(self, name, where) -> None:
        key = name.upper()
        if key in self.lines:
            raise ValueError(f'{where}: duplicate element name {name!r} (also {self.lines[key]})')
        self.lines[key] = where

    def instance_of(self, tokens):
        """The _Subckt an X line instantiates (last token before NAME=value names a .subckt), else None."""
        plain = [token for token in tokens if '=' not in token]
        if len(plain) >= 2 and plain[-1].upper() in self.subckts:
            return self.subckts[plain[-1].upper()]
        return None

    def expand(self, lines, prefix, pins, scope, stack) -> None:
        """Element lines of one scope: prefix of names / internal nodes ('' at the top level), pins (local pin name
        -> caller node name), parameter scope, stack of instantiated subcircuit keys."""
        def local_node(token):
            if token.lower() in GROUND_NAMES:
                return GROUND_NAMES[0]
            return pins[token] if token in pins else prefix + token

        for where, tokens in lines:
            if prefix:
                where = f'{where} in {prefix[:-1]}'
            name = tokens[0]
            kind = name[0].upper()
            if kind not in ELEMENT_KINDS:
                raise ValueError(f'{where}: element {name!r} must start with one of {", ".join(ELEMENT_KINDS)}')
            full = prefix + name
            self.register(full, where)
            subckt = self.instance_of(tokens) if kind == 'X' else None
            if subckt is not None:
                self.instance(where, tokens, full, subckt, local_node, scope, stack)
            else:
                self.element(where, tokens, full, kind, prefix, local_node, scope)

    def instance(self, where, tokens, full, subckt, local_node, scope, stack) -> None:
        plain = [token for token in tokens if '=' not in token]
        nodes = plain[1:-1]
        if len(nodes) != len(subckt.pins):
            raise ValueError(f'{where}: {full} connects {len(nodes)} nodes but .subckt {subckt.name} has '
                             f'{len(subckt.pins)} pins ({" ".join(subckt.pins)})')
        if any('=' in token for token in tokens[:len(plain)]):
            raise ValueError(f'{where}: {full}: NAME=value overrides go after the subcircuit name')
        key = subckt.name.upper()
        if key in stack:
            chain = ' -> '.join(self.subckts[k].name for k in stack + (key,))
            raise ValueError(f'{where}: recursive subcircuit instance ({chain})')
        if len(stack) >= MAX_SUBCKT_DEPTH:
            raise ValueError(f'{where}: subcircuits nested deeper than {MAX_SUBCKT_DEPTH}')
        inner = dict(self.params)
        inner.update(subckt.defaults)
        for name, value in _assignments(tokens[len(plain):], where, full):
            if name not in subckt.defaults:
                raise ValueError(f'{where}: {full}: .subckt {subckt.name} declares no parameter {name} (declared: '
                                 f'{", ".join(subckt.defaults) or "none"})')
            inner[name] = _number(value, scope, f'{where} {full} {name}')
        subckt.used = True
        self.expand(subckt.lines, full + '.', dict(zip(subckt.pins, (local_node(node) for node in nodes))), inner,
                    stack + (key,))

    def model_of(self, where, full, kind, token):
        entry = self.models.get(token.upper())
        if entry is None:
            raise ValueError(f'{where}: {full} names model {token!r}, defined by no .model card')
        name, record = entry
        device = MODEL_DEVICES[kind]
        if record.device != device:
            types = ' / '.join(t for t, (d, _) in MODEL_TYPES.items() if d == device)
            raise ValueError(f'{where}: {full} needs a {types} model, but .model {name} is {record.model_type}')
        return name, record

    def element(self, where, tokens, full, kind, prefix, local_node, scope) -> None:
        count = len(tokens)

        def index(position):
            return self.node_index(local_node(tokens[position]))

        def pair(first, what):
            nodes = (index(first), index(first + 1))
            if nodes[0] == nodes[1]:
                raise ValueError(f'{where}: {full} {what} node {tokens[first]!r} to itself')
            return nodes

        def number(token, what=''):
            return _number(token, scope, f'{where} {full}{what}')

        if kind == 'K':
            if count != 4:
                raise ValueError(f'{where}: {full} takes exactly L<a> L<b> k')
            value = number(tokens[3])
            if not 0.0 < abs(value) <= 1.0:
                raise ValueError(f'{where}: {full} needs 0 < |k| <= 1, got {value}')
            self.couplings.append(Element(full, kind, (), value=value,
                                          controller=(prefix + tokens[1], prefix + tokens[2])))
            return
        if kind in MODEL_DEVICES:
            self.elements.append(self.device_element(where, tokens, full, kind, index, pair, scope))
            return
        if kind == 'T':
            self.elements.append(self.line_element(where, tokens, full, pair, number))
            return
        if count < 4 and kind not in 'VI':
            raise ValueError(f'{where}: {full} needs two nodes and a value / feature')
        if count < 3:
            raise ValueError(f'{where}: {full} needs two nodes')
        nodes = pair(1, 'connects')
        if kind == 'C' and tokens[3].upper().startswith('TUNED_AT='):
            self.elements.append(self.tuned_element(where, tokens, full, prefix, nodes, number))
        elif kind in 'RLC':
            ic = math.nan
            if kind != 'R' and count == 5 and tokens[4].upper().startswith('IC='):
                ic = number(tokens[4][3:], ' IC')
            elif count != 4:
                raise ValueError(f'{where}: {full} takes exactly n+ n- value' + (' [IC=value]' if kind != 'R' else ''))
            value = number(tokens[3])
            if not value > 0.0:
                if not value < 0.0:
                    raise ValueError(f'{where}: {full} must be > 0, got {value}')
                self.model_check.refuse(
                    f'{where}: {full} must be > 0, got {value}: a negative element is not passive',
                    'the element is solved with its negative value; it can release energy, so currents and voltages of '
                    'a transient run may grow without limit and powers and losses are unreliable')
            self.elements.append(Element(full, kind, nodes, value=value, ic=ic))
        elif kind in 'VI':
            source = parse_source(_substitute(tokens[3:], scope, f'{where} {full}'), f'{where} {full}',
                                  self.model_check)
            self.elements.append(Element(full, kind, nodes, source=source))
        elif kind in 'EG':
            if count != 6:
                raise ValueError(f'{where}: {full} takes exactly n+ n- nc+ nc- value')
            control = pair(3, 'is controlled by')
            self.elements.append(Element(full, kind, nodes, value=number(tokens[5]), control=control))
        elif kind in 'FH':
            if count != 5:
                raise ValueError(f'{where}: {full} takes exactly n+ n- <branch element> value')
            self.elements.append(Element(full, kind, nodes, value=number(tokens[4]), controller=(prefix + tokens[3],)))
        else:
            if count != 4 or any('=' in token for token in tokens):
                raise ValueError(f'{where}: {full} takes exactly n+ n- <feature> (a field device), or names a '
                                 '.subckt last (an instance); no .subckt is named '
                                 f'{[t for t in tokens if "=" not in t][-1]!r}')
            self.elements.append(Element(full, kind, nodes, device=tokens[3]))

    def tuned_element(self, where, tokens, full, prefix, nodes, number) -> Element:
        if prefix:
            raise ValueError(f'{where}: {full}: a tuned capacitor (TUNED_AT) stands at the top level of the netlist, '
                             'not in a .subckt')
        if any(token.upper().startswith('IC=') for token in tokens):
            raise ValueError(f'{where}: {full}: a tuned capacitor takes no IC= (a harmonic solve has no start)')
        values = dict(_assignments(tokens[3:], where, full))
        kind = values.get('TYPE', SERIES).upper()
        if not (values.keys() <= {'TUNED_AT', 'COIL', 'TYPE'} and 'COIL' in values and kind in TUNED_TYPES):
            raise ValueError(f'{where}: {full} takes n+ n- TUNED_AT=hertz COIL=<X element> '
                             f"[TYPE={' or '.join(TUNED_TYPES)}], got {' '.join(tokens[3:])}")
        frequency = number(values['TUNED_AT'], ' TUNED_AT')
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{where}: {full} TUNED_AT must be finite and > 0 Hz, got {frequency}')
        return Element(full, 'C', nodes, tuning=Tuning(frequency, values['COIL'], kind))

    def line_element(self, where, tokens, full, pair, number) -> Element:
        given = {token.partition('=')[0].upper() for token in tokens[5:]}
        if 'IC' in given:
            raise ValueError(f'{where}: {full}: a transmission line takes no IC= (a run starts with the line at rest '
                             'or at the operating point)')
        if len(tokens) < 7 or any('=' in token for token in tokens[1:5]):
            raise ValueError(f'{where}: {full} takes a+ a- b+ b- Z0=value and TD=value, or F=value [NL=value]')
        values = {key: number(value, f' {key}') for key, value in _assignments(tokens[5:], where, full)}
        if not (values.keys() <= {'Z0', 'TD', 'F', 'NL'} and 'Z0' in values and ('TD' in values) != ('F' in values)
                and ('NL' not in values or 'F' in values)):
            raise ValueError(f'{where}: {full} takes Z0=value and either TD=value or F=value [NL=value], got '
                             f'{" ".join(tokens[5:])}')
        for key, value in values.items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f'{where}: {full} {key} must be finite and > 0, got {value}')
        delay = values['TD'] if 'TD' in values else values.get('NL', DEFAULT_WAVELENGTHS) / values['F']
        return Element(full, 'T', pair(1, 'connects') + pair(3, 'connects'), value=values['Z0'], delay=delay)

    def device_element(self, where, tokens, full, kind, index, pair, scope) -> Element:
        count = len(tokens)
        if kind == 'S':
            waveform = ' '.join(tokens[4:])
            if count >= 5 and _SWITCH_WAVEFORM.fullmatch(waveform):
                name, model = self.model_of(where, full, kind, tokens[3])
                nodes = pair(1, 'connects')
                source = parse_source(_substitute(tokens[4:], scope, f'{where} {full}'), f'{where} {full}',
                                      self.model_check)
                levels = source.pulse[:2] if source.pulse is not None else source.pwm[:2]
                if source.is_constant or not min(levels) <= SWITCH_ON_LEVEL < max(levels):
                    raise ValueError(f'{where}: {full}: the control waveform (levels {levels[0]:g} / {levels[1]:g}) '
                                     f'is constant or never crosses {SWITCH_ON_LEVEL:g}: the switch never changes '
                                     'state')
                return Element(full, kind, nodes, source=source, model=model, model_name=name)
            control = _SWITCH_CONTROL.fullmatch(waveform)
            if control is not None:
                name, model = self.model_of(where, full, kind, tokens[3])
                return Element(full, kind, pair(1, 'connects'), source=SwitchControl(control.group(2)), model=model,
                               model_name=name)
            if count != 6:
                raise ValueError(f'{where}: {full} takes n+ n- nc+ nc- model (voltage-controlled), n+ n- model '
                                 'PULSE(...) / PWM(...) (time-controlled) or n+ n- model CONTROL(<switch>) (by a '
                                 'threshold switch of the model)')
            name, model = self.model_of(where, full, kind, tokens[5])
            return Element(full, kind, pair(1, 'connects'), control=pair(3, 'is controlled by'), model=model,
                           model_name=name)
        terminals = DEVICE_TERMINALS[MODEL_DEVICES[kind]]
        if count != len(terminals) + 2:
            extra = ' (W, L and every other parameter belong on the .model card)' if count > len(terminals) + 2 else ''
            raise ValueError(f'{where}: {full} takes exactly {" ".join(terminals)} model{extra}')
        if kind == 'D':
            nodes = pair(1, 'connects')
        else:
            nodes = tuple(index(position) for position in range(1, len(terminals) + 1))
            if nodes[0] == nodes[2]:   # drain / source, collector / emitter
                raise ValueError(f'{where}: {full} connects {terminals[0]} and {terminals[2]} to the same node '
                                 f'{tokens[1]!r}')
        name, model = self.model_of(where, full, kind, tokens[-1])
        return Element(full, kind, nodes, model=model, model_name=name)

    def _check_passive(self) -> None:
        """Refusal (model_check) unless the coupled inductors store energy >= 0 for every set of currents: the matrix
        of their coupling factors (1 on the diagonal, k_ij of the K lines, 0 for a pair without one) is positive
        semidefinite. |k| <= 1 per pair is enough for two inductors only."""
        rows = {}
        for coupling in self.couplings:
            for inductor in coupling.controller:
                rows.setdefault(inductor.upper(), (len(rows), inductor))
        if len(rows) < 3:
            return
        matrix = np.eye(len(rows))
        pairs = []
        for coupling in self.couplings:
            a, b = (rows[inductor.upper()][0] for inductor in coupling.controller)
            matrix[a, b] = matrix[b, a] = coupling.value
            pairs.append((a, b))
        eigenvalues, vectors = np.linalg.eigh(matrix)
        if eigenvalues[0] >= -_PASSIVE_ROUNDING * len(rows):
            return
        involved = np.abs(vectors[:, 0]) > 1e-6   # the currents of the negative energy
        lines = [coupling for coupling, (a, b) in zip(self.couplings, pairs) if involved[a] and involved[b]]
        self.model_check.refuse(
            f'{self.lines[lines[0].name.upper()]}: {", ".join(line.name for line in lines)} couple the '
            f'inductors {", ".join(name for row, name in rows.values() if involved[row])} into a set that is not '
            f'passive (smallest eigenvalue {eigenvalues[0]:.4g} of the matrix of coupling factors, < 0): it would '
            'release energy and its currents would grow without limit; check the signs (dots) and sizes of k, and '
            'give a K line to every pair of a tightly coupled set',
            'the circuit is solved with these K lines as written; its magnetic energy can be negative, so currents of '
            'a transient run may grow without limit and powers and losses are unreliable')

    def netlist(self) -> Netlist:
        """The flat Netlist after the cross-reference checks (F / H controllers, K inductors, devices)."""
        label = self.label
        if not self.elements:
            raise ValueError(f'{label}: the netlist has no element')
        kinds = {element.name.upper(): element.kind for element in self.elements}
        for element in self.elements:
            if element.kind in 'FH':
                controller = element.controller[0]
                if kinds.get(controller.upper(), '?') not in BRANCH_KINDS or controller.upper() == element.name.upper():
                    raise ValueError(f'{self.lines[element.name.upper()]}: {element.name} names {controller!r}, which '
                                     f'is no other element with a branch current ({", ".join(BRANCH_KINDS)})')
        ports = {element.name.upper(): element for element in self.elements if element.kind == 'X'}
        for element in self.elements:
            if element.tuning is None:
                continue
            where, port = self.lines[element.name.upper()], ports.get(element.tuning.port.upper())
            if port is None:
                names = ', '.join(f'{item.name} ({item.device})' for item in ports.values())
                raise ValueError(f'{where}: {element.name} is tuned to COIL={element.tuning.port}, which is no field '
                                 f"device; X elements: {names or 'none'}")
            if element.tuning.kind == SERIES and set(element.nodes) == set(port.nodes):
                raise ValueError(f'{where}: {element.name} lies straight across {port.name}, so it is no series '
                                 f'capacitor: write TYPE={PARALLEL}, or put it in the line to the coil')
        coupled = set()
        negative = {element.name.upper() for element in self.elements if element.kind == 'L' and element.value < 0.0}
        for coupling in self.couplings:
            first, second = (inductor.upper() for inductor in coupling.controller)
            where = self.lines[coupling.name.upper()]
            if kinds.get(first) != 'L' or kinds.get(second) != 'L' or first == second:
                raise ValueError(f'{where}: {coupling.name} must name two different inductors, got '
                                 f'{coupling.controller[0]!r}, {coupling.controller[1]!r}')
            if first in negative or second in negative:
                raise ValueError(f'{where}: {coupling.name} couples a negative inductance: M = k sqrt(La Lb) needs '
                                 'both > 0')
            if frozenset((first, second)) in coupled:
                raise ValueError(f'{where}: {coupling.name} couples a pair of inductors coupled before')
            coupled.add(frozenset((first, second)))
        self._check_passive()
        devices = [element.device for element in self.elements if element.kind == 'X']
        if len(set(devices)) != len(devices):
            raise ValueError(f'{label}: a feature is named by more than one X element')
        if not self.nodes:
            raise ValueError(f'{label}: every element connects ground to ground')
        return Netlist(tuple(self.nodes), tuple(self.elements), tuple(self.couplings),
                       {key: record for key, (_, record) in self.models.items()})


def parse_netlist(text, label='netlist', model_check=STRICT) -> Netlist:
    """Flat Netlist of the text (module header grammar); ValueError naming the line on any error (also a K naming no
    inductor, an F / H naming no branch element, a pair coupled twice, an unknown model or one of another device, a
    pin-count mismatch, a recursive subcircuit, an unknown card). A negative R, L or C, a non-passive set of couplings
    and a PWM modulation above half its carrier go to model_check.refuse (core.model_check: an error unless
    overridden). Every .subckt is checked, instantiated or not."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'{label}: the netlist is empty')
    lines = _logical_lines(text, label)
    if not lines:
        raise ValueError(f'{label}: the netlist has no element')
    params, models, subckts, body = _split_cards(lines, label)
    flattener = _Flattener(label, params, models, subckts, model_check)
    flattener.expand(body, '', {}, params, ())
    netlist = flattener.netlist()
    for subckt in subckts.values():   # check the bodies of the subcircuits no instance reached
        if not subckt.used:
            check = _Flattener(f'{label} .subckt {subckt.name}', params, models, subckts, model_check)
            check.expand([(subckt.where, (f'X({subckt.name})', *subckt.pins, subckt.name))], '', {}, params, ())
            check.netlist()
    return netlist
