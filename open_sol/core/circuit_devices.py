"""Nonlinear circuit device models (numpy only, no MNA knowledge): diode, voltage-controlled switch, level-1 MOSFET,
Gummel-Poon-lite BJT and level-1 JFET evaluated for a charge-oriented engine F(x) + dQ(x)/dt = 0, the SPICE3 Newton
limiters (pnjlim, fetlim, limvds) and the validated model table (MODEL_PARAMETERS, make_model).

Terminals and signs. An evaluator takes the terminal (node) voltages v[..., n] in the order DEVICE_TERMINALS[device]
and returns a DeviceEval:
    current      [..., n]     current flowing from the external node INTO the device at each terminal (sums to 0)
    conductance  [..., n, n]  d current[k] / d v[l]
    charge       [..., n]     charge stored at each terminal (sums to 0); d charge / dt is the displacement current
                              into that terminal
    capacitance  [..., n, n]  d charge[k] / d v[l]
    junctions    [..., k]     the controlling voltages the device was evaluated at, in the polarity-normalised frame
                              (names DEVICE_JUNCTIONS[device]); pass them back as limit_from on the next Newton iterate
    limited      [...]        bool: Newton limiting moved a junction voltage this call
The engine adds current[k] to the KCL residual row of terminal k's node, conductance[k, l] to G at (node k, node l),
charge[k] to Q of node k and capacitance[k, l] to C; ground rows / columns are dropped as for any element. Rows and
columns of conductance and capacitance sum to zero (only voltage differences matter).

Polarity. pmos / pnp / pjf devices are evaluated as nmos / npn / njf on the normalised junctions j = polarity *
(M v) (M the fixed junction-incidence matrix of the device); currents and charges are multiplied by polarity on
return, the Jacobians are unchanged. A pmos threshold is given as in SPICE: VTO < 0 for an enhancement pmos (normalised
threshold polarity * VTO). A JFET's VTO is, as in SPICE, a value of the normalised frame for both types: VTO < 0 is
a depletion device (conducting at vgs = 0) for njf and pjf alike.

Newton limiting (SPICE3 semantics). With limit_from (the junctions of the previous evaluation of the same instance)
the junction voltages are limited (pnjlim on exponential junctions, fetlim + limvds on MOSFET gate / drain, both
pnjlim and fetlim on the JFET's gate junctions), the device is evaluated at the limited point j_lim and linearised
back to the actual voltages:
current = I(j_lim) + dI/dj (j - j_lim), charge likewise, so the engine assembles a consistent Newton system without
knowing about limiting. A Newton iterate with any `limited` True is not converged (SPICE noncon): the engine iterates
on, and Q histories / accepted states are only taken from an evaluation with limited all False (or limit_from None).
limit_from None evaluates unlimited (first iterate, finite-difference checks). Shapes of limit_from follow junctions.

Exponentials are linearised beyond EXP_ARG_MAX (value and slope continuous), so no evaluation overflows. The thermal
voltage is the constant THERMAL_VOLTAGE = k T / q at T_NOMINAL = 300.15 K: the models carry no temperature.
gmin (keyword, default 0) adds a conductance across every pn junction (diode; BJT b-e and b-c; MOSFET body diode;
JFET g-s and g-d) and across the MOSFET channel (drain-source), for gmin stepping.

Series resistances (DEVICE_SERIES: diode RS, JFET RD / RS) are NOT inside the evaluators: for each one > 0 the engine
adds an internal node per instance, a linear resistor between the terminal's node and it, and evaluates the device on
the internal node (series_resistances).

Devices (normalised frame):
- diode (anode, cathode): i = IS (exp(vd / N VT) - 1) - IBV (exp(-(vd + BV) / N VT) - exp(-BV / N VT)) (the
  breakdown term only for finite BV; i(0) = 0, i(-BV) ~ -IBV); q = TT IS (exp(vd / N VT) - 1) + depletion charge of
  CJO, VJ, M, linearised in C beyond FC VJ (SPICE).
- switch (p, n), control (cp, cn) draws no current: resistor RON when state is True, ROFF when False; no smoothing,
  the control voltage does not enter the Jacobian. switch_next_state gives the state the control voltage implies
  (on above VT + VH, off below VT - VH, else unchanged); switch_threshold the control level of the next flip.
- mosfet (drain, gate, source, bulk), Shichman-Hodges level 1: beta = KP W / L, vth = VTO_n + GAMMA (sqrt(PHI - vbs)
  - sqrt(PHI)) (SPICE continuation for vbs > 0), ids = beta (vgst - vds / 2) vds (1 + LAMBDA vds) in the linear,
  beta / 2 vgst^2 (1 + LAMBDA vds) in the saturation region, 0 for vgst <= 0; drain and source swap roles for
  vds < 0. Bulk junctions carry no DC current; constant capacitances CGSO W (g-s), CGDO W (g-d), CBD (b-d), CBS
  (b-s). BODY = 1 adds the body diode bulk -> drain (nmos anode bulk; pmos anode drain) with BIS, BN, diffusion
  charge BTT i.
- bjt (collector, base, emitter), Gummel-Poon without VAR / IKR / leakage: if = IS (exp(vbe / NF VT) - 1),
  ir = IS (exp(vbc / NR VT) - 1), qb = q1 (1 + sqrt(1 + 4 if / IKF)) / 2 with q1 = 1 / (1 - vbc / VAF);
  ic = (if - ir) / qb - ir / BR, ib = if / BF + ir / BR; charges qbe = CJE vbe + TF if / qb, qbc = CJC vbc + TR ir.
  q1's denominator is clamped at EARLY_DENOMINATOR_MIN (vbc near VAF is outside the model; slope 0 there).
- jfet (drain, gate, source), Shichman-Hodges level 1: with vgst = vgs - VTO, ids = BETA vgst^2 (1 + LAMBDA vds) in the
  saturation (vgst <= vds), BETA vds (2 vgst - vds) (1 + LAMBDA vds) in the linear region, 0 for vgst <= 0; drain and
  source swap roles for vds < 0. Gate junctions gate -> source and gate -> drain: IS (exp(v / N VT) - 1) each, with
  depletion charges of CGS, CGD (PB, FC, grading JFET_GRADING). No temperature, no noise, no breakdown, no doping tail.

Models: make_model(model_type, params) with SPICE model types MODEL_TYPES ('d', 'sw', 'nmos', 'pmos', 'npn', 'pnp',
'njf', 'pjf'; case-insensitive), parameter names case-insensitive; unknown names, non-numbers, NaN and values outside
MODEL_PARAMETERS[device][name] bounds (inclusive) raise ValueError naming them. VAF / IKF = 0 mean infinite (SPICE).
The record is an immutable namedtuple: device, model_type, polarity, then the parameters (upper-case attributes)."""
import math
from collections import namedtuple

import numpy as np

from .constants import ELEMENTARY_CHARGE, K_B

T_NOMINAL = 300.15                                   # [K] fixed device temperature
THERMAL_VOLTAGE = K_B * T_NOMINAL / ELEMENTARY_CHARGE   # kT/q [V] at T_NOMINAL (~25.86 mV)
EXP_ARG_MAX = 80.0               # exp(x) is continued linearly beyond this argument (overflow protection)
EARLY_DENOMINATOR_MIN = 0.1      # clamp of 1 - vbc / VAF in the BJT base charge
JFET_GRADING = 0.5               # grading coefficient of the JFET gate junctions (fixed in SPICE level 1)
FLAG_UNIT = 'flag'               # unit of 0 / 1 switches in MODEL_PARAMETERS
_SQRT2 = math.sqrt(2.0)
_INF = math.inf

ModelParameter = namedtuple('ModelParameter', 'default lower upper unit description')
DeviceEval = namedtuple('DeviceEval', 'current conductance charge capacitance junctions limited')

DEVICE_TERMINALS = {
    'diode': ('anode', 'cathode'),
    'switch': ('p', 'n'),                 # control terminals SWITCH_CONTROL draw no current
    'mosfet': ('drain', 'gate', 'source', 'bulk'),
    'bjt': ('collector', 'base', 'emitter'),
    'jfet': ('drain', 'gate', 'source'),
}
SWITCH_CONTROL = ('cp', 'cn')
DEVICE_JUNCTIONS = {
    'diode': ('vd',),
    'switch': ('vpn',),
    'mosfet': ('vgs', 'vds', 'vbs'),
    'bjt': ('vbe', 'vbc'),
    'jfet': ('vgs', 'vgd'),
}
# series resistance parameter -> (position in DEVICE_TERMINALS, suffix of the internal node's name)
DEVICE_SERIES = {
    'diode': {'RS': (0, '#internal')},
    'jfet': {'RD': (0, '#drain'), 'RS': (2, '#source')},
}
# junction-incidence matrices: junctions = polarity * (M @ v)
_INCIDENCE = {
    'diode': np.array([[1.0, -1.0]]),
    'switch': np.array([[1.0, -1.0]]),
    'mosfet': np.array([[0.0, 1.0, -1.0, 0.0],      # vgs
                        [1.0, 0.0, -1.0, 0.0],      # vds
                        [0.0, 0.0, -1.0, 1.0]]),    # vbs
    'bjt': np.array([[0.0, 1.0, -1.0],              # vbe
                     [-1.0, 1.0, 0.0]]),            # vbc
    'jfet': np.array([[0.0, 1.0, -1.0],             # vgs
                      [-1.0, 1.0, 0.0]]),           # vgd
}

MODEL_TYPES = {     # SPICE .model type -> (device, polarity)
    'd': ('diode', 1),
    'sw': ('switch', 1),
    'nmos': ('mosfet', 1),
    'pmos': ('mosfet', -1),
    'npn': ('bjt', 1),
    'pnp': ('bjt', -1),
    'njf': ('jfet', 1),
    'pjf': ('jfet', -1),
}

_P = ModelParameter
MODEL_PARAMETERS = {
    'diode': {
        'IS': _P(1e-14, 1e-50, 1.0, 'A', 'saturation current'),
        'N': _P(1.0, 0.1, 100.0, '', 'emission coefficient'),
        'RS': _P(0.0, 0.0, _INF, 'ohm', 'series resistance (engine adds an internal node when > 0)'),
        'BV': _P(_INF, 1e-3, _INF, 'V', 'reverse breakdown voltage (inf = no breakdown)'),
        'IBV': _P(1e-3, 1e-30, _INF, 'A', 'reverse current at -BV'),
        'CJO': _P(0.0, 0.0, _INF, 'F', 'zero-bias junction capacitance'),
        'VJ': _P(1.0, 0.01, 10.0, 'V', 'junction potential'),
        'M': _P(0.5, 0.0, 0.9, '', 'grading coefficient'),
        'FC': _P(0.5, 0.0, 0.95, '', 'forward-bias depletion capacitance coefficient'),
        'TT': _P(0.0, 0.0, _INF, 's', 'transit time (diffusion charge TT i)'),
    },
    'switch': {
        'RON': _P(1.0, 1e-12, _INF, 'ohm', 'on resistance'),
        'ROFF': _P(1e12, 1e-12, _INF, 'ohm', 'off resistance (> RON)'),
        'VT': _P(0.0, -_INF, _INF, 'V', 'threshold control voltage'),
        'VH': _P(0.0, 0.0, _INF, 'V', 'hysteresis half-width: on above VT + VH, off below VT - VH'),
    },
    'mosfet': {
        'VTO': _P(0.0, -_INF, _INF, 'V', 'zero-bias threshold (negative for an enhancement pmos)'),
        'KP': _P(2e-5, 0.0, _INF, 'A/V^2', 'transconductance parameter'),
        'LAMBDA': _P(0.0, 0.0, 10.0, '1/V', 'channel-length modulation'),
        'GAMMA': _P(0.0, 0.0, 10.0, 'V^0.5', 'body-effect coefficient'),
        'PHI': _P(0.6, 0.01, 5.0, 'V', 'surface potential'),
        'W': _P(1e-4, 1e-12, _INF, 'm', 'channel width'),
        'L': _P(1e-4, 1e-12, _INF, 'm', 'channel length'),
        'CGSO': _P(0.0, 0.0, _INF, 'F/m', 'gate-source overlap capacitance per width'),
        'CGDO': _P(0.0, 0.0, _INF, 'F/m', 'gate-drain overlap capacitance per width'),
        'CBD': _P(0.0, 0.0, _INF, 'F', 'bulk-drain capacitance (constant)'),
        'CBS': _P(0.0, 0.0, _INF, 'F', 'bulk-source capacitance (constant)'),
        'BODY': _P(0.0, 0.0, 1.0, FLAG_UNIT, '1 = body diode bulk-drain (nmos anode bulk)'),
        'BIS': _P(1e-14, 1e-50, 1.0, 'A', 'body diode saturation current'),
        'BN': _P(1.0, 0.1, 100.0, '', 'body diode emission coefficient'),
        'BTT': _P(0.0, 0.0, _INF, 's', 'body diode transit time'),
    },
    'bjt': {
        'IS': _P(1e-16, 1e-50, 1.0, 'A', 'transport saturation current'),
        'BF': _P(100.0, 1e-6, _INF, '', 'ideal forward beta'),
        'BR': _P(1.0, 1e-6, _INF, '', 'ideal reverse beta'),
        'NF': _P(1.0, 0.1, 100.0, '', 'forward emission coefficient'),
        'NR': _P(1.0, 0.1, 100.0, '', 'reverse emission coefficient'),
        'VAF': _P(_INF, 0.0, _INF, 'V', 'forward Early voltage (0 or inf = infinite)'),
        'IKF': _P(_INF, 0.0, _INF, 'A', 'forward beta high-current knee (0 or inf = infinite)'),
        'CJE': _P(0.0, 0.0, _INF, 'F', 'base-emitter capacitance (constant)'),
        'CJC': _P(0.0, 0.0, _INF, 'F', 'base-collector capacitance (constant)'),
        'TF': _P(0.0, 0.0, _INF, 's', 'forward transit time'),
        'TR': _P(0.0, 0.0, _INF, 's', 'reverse transit time'),
    },
    'jfet': {
        'VTO': _P(-2.0, -_INF, _INF, 'V', 'threshold (pinch-off) voltage: < 0 = depletion device, njf and pjf alike'),
        'BETA': _P(1e-4, 0.0, _INF, 'A/V^2', 'transconductance parameter (saturation BETA (vgs - VTO)^2)'),
        'LAMBDA': _P(0.0, 0.0, 10.0, '1/V', 'channel-length modulation'),
        'RD': _P(0.0, 0.0, _INF, 'ohm', 'drain resistance (engine adds an internal node when > 0)'),
        'RS': _P(0.0, 0.0, _INF, 'ohm', 'source resistance (engine adds an internal node when > 0)'),
        'CGS': _P(0.0, 0.0, _INF, 'F', 'zero-bias gate-source junction capacitance'),
        'CGD': _P(0.0, 0.0, _INF, 'F', 'zero-bias gate-drain junction capacitance'),
        'PB': _P(1.0, 0.01, 10.0, 'V', 'gate junction potential'),
        'FC': _P(0.5, 0.0, 0.95, '', 'forward-bias depletion capacitance coefficient'),
        'IS': _P(1e-14, 1e-50, 1.0, 'A', 'gate junction saturation current'),
        'N': _P(1.0, 0.1, 100.0, '', 'gate junction emission coefficient'),
    },
}
del _P
_ZERO_MEANS_INFINITE = frozenset(('VAF', 'IKF'))
_RECORDS = {device: namedtuple(device.capitalize() + 'Model', ('device', 'model_type', 'polarity') + tuple(table))
            for device, table in MODEL_PARAMETERS.items()}


def make_model(model_type, params=None):
    """Validated immutable model record of SPICE model type `model_type` (MODEL_TYPES, case-insensitive) with the
    given parameters (name -> number; names case-insensitive, missing ones take their defaults). Raises ValueError
    naming an unknown type or parameter, a duplicate name, a non-number, NaN or a value outside its bounds."""
    key = str(model_type).strip().lower()
    if key not in MODEL_TYPES:
        raise ValueError(f"unknown device model type {model_type!r}: expected one of {', '.join(MODEL_TYPES)}")
    device, polarity = MODEL_TYPES[key]
    table = MODEL_PARAMETERS[device]
    values = {name: spec.default for name, spec in table.items()}
    given = set()
    for raw_name, raw_value in (params or {}).items():
        name = str(raw_name).strip().upper()
        if name not in table:
            raise ValueError(f"{key} model: unknown parameter {raw_name!r} (known: {', '.join(table)})")
        if name in given:
            raise ValueError(f"{key} model: parameter {name} given twice")
        given.add(name)
        spec = table[name]
        if isinstance(raw_value, (bool, np.bool_)) and spec.unit != FLAG_UNIT:
            raise ValueError(f"{key} model: {name} must be a number, got {raw_value!r}")
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} model: {name} must be a number, got {raw_value!r}") from None
        if math.isnan(value) or not spec.lower <= value <= spec.upper:
            unit = f' {spec.unit}' if spec.unit and spec.unit != FLAG_UNIT else ''
            raise ValueError(f"{key} model: {name} = {value!r} outside [{spec.lower!r}, {spec.upper!r}]{unit} "
                             f"({spec.description})")
        if spec.unit == FLAG_UNIT and value not in (0.0, 1.0):
            raise ValueError(f"{key} model: {name} is a flag (0 or 1), got {raw_value!r}")
        if name in _ZERO_MEANS_INFINITE and value == 0.0:
            value = _INF
        values[name] = value
    if device == 'switch' and not values['ROFF'] > values['RON']:
        raise ValueError(f"{key} model: ROFF = {values['ROFF']!r} must exceed RON = {values['RON']!r}")
    return _RECORDS[device](device, key, polarity, **values)


def series_resistances(model) -> tuple:
    """((terminal position, resistance [ohm], internal node suffix), ...) of a model's series resistances > 0
    (DEVICE_SERIES; () for None or a device without any)."""
    if model is None:
        return ()
    return tuple((position, getattr(model, name), suffix)
                 for name, (position, suffix) in DEVICE_SERIES.get(model.device, {}).items()
                 if getattr(model, name) > 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# limiting helpers (SPICE3 DEVpnjlim / DEVfetlim / DEVlimvds, vectorised; scalars in -> numpy scalars out)

def junction_vcrit(saturation_current, vt):
    """Critical voltage vt ln(vt / (sqrt(2) IS)) of an exponential junction (pnjlim's vcrit)."""
    return vt * math.log(vt / (_SQRT2 * saturation_current))


def pnjlim(vnew, vold, vt, vcrit):
    """SPICE3 pn-junction limiting -> (v_limited, limited mask). Above vcrit a step larger than 2 vt is replaced by a
    logarithmic one. Where vold <= 0 the start vt ln(vnew / vt) is taken at no less than 0 (differs from SPICE only
    when vcrit < vt, i.e. IS > ~0.7 vt)."""
    vnew = np.asarray(vnew, dtype=float)
    vold = np.asarray(vold, dtype=float)
    active = (vnew > vcrit) & (np.abs(vnew - vold) > 2.0 * vt)
    arg = 1.0 + (vnew - vold) / vt
    from_on = np.where(arg > 0.0, vold + vt * np.log(np.maximum(arg, 1e-300)), vcrit)
    from_off = vt * np.log(np.maximum(vnew, vt) / vt)
    limited = np.where(active, np.where(vold > 0.0, from_on, from_off), vnew)
    return limited[()], active[()]


def fetlim(vnew, vold, vto):
    """SPICE3 FET gate-voltage limiting of vgs (or vgd) around the threshold vto -> limited value."""
    vnew, vold, vto = np.broadcast_arrays(np.asarray(vnew, dtype=float), np.asarray(vold, dtype=float),
                                          np.asarray(vto, dtype=float))
    vtsthi = np.abs(2.0 * (vold - vto)) + 2.0
    vtstlo = 0.5 * vtsthi + 2.0
    vtox = vto + 3.5
    delv = vnew - vold
    going_off = np.where(vnew >= vtox, np.where(-delv > vtstlo, vold - vtstlo, vnew), np.maximum(vnew, vto + 2.0))
    staying_on = np.where(delv >= vtsthi, vold + vtsthi, vnew)
    strongly_on = np.where(delv <= 0.0, going_off, staying_on)
    middle = np.where(delv <= 0.0, np.maximum(vnew, vto - 0.5), np.minimum(vnew, vto + 4.0))
    on = np.where(vold >= vtox, strongly_on, middle)
    vtemp = vto + 0.5
    off_decreasing = np.where(-delv > vtsthi, vold - vtsthi, vnew)
    off_increasing = np.where(vnew <= vtemp, np.where(delv > vtstlo, vold + vtstlo, vnew), vtemp)
    off = np.where(delv <= 0.0, off_decreasing, off_increasing)
    return np.where(vold >= vto, on, off)[()]


def limvds(vnew, vold):
    """SPICE3 drain-source voltage limiting (vds >= 0 side; the reverse mode calls it on -vds)."""
    vnew = np.asarray(vnew, dtype=float)
    vold = np.asarray(vold, dtype=float)
    high = np.where(vnew > vold, np.minimum(vnew, 3.0 * vold + 2.0),
                    np.where(vnew < 3.5, np.maximum(vnew, 2.0), vnew))
    low = np.where(vnew > vold, np.minimum(vnew, 4.0), np.maximum(vnew, -0.5))
    return np.where(vold >= 3.5, high, low)[()]


# ---------------------------------------------------------------------------------------------------------------------
# shared numerics

def _exp_linear(x):
    """(exp(x), d exp / dx) continued linearly beyond EXP_ARG_MAX."""
    clipped = np.minimum(x, EXP_ARG_MAX)
    slope = np.exp(clipped)
    return slope * (1.0 + (x - clipped)), slope


def _vector(entries, shape):
    return np.stack([np.broadcast_to(e, shape) for e in entries], axis=-1)


def _matrix(rows, shape):
    return np.stack([_vector(row, shape) for row in rows], axis=-2)


def _junctions(device, v, polarity):
    v = np.asarray(v, dtype=float)
    incidence = _INCIDENCE[device]
    if v.ndim < 1 or v.shape[-1] != incidence.shape[1]:
        raise ValueError(f"{device}: terminal voltages need a last axis of {incidence.shape[1]} "
                         f"({', '.join(DEVICE_TERMINALS[device])}), got shape {v.shape}")
    return polarity * (v @ incidence.T)


def _previous(device, limit_from, j):
    old = np.asarray(limit_from, dtype=float)
    if old.shape[-1:] != j.shape[-1:]:
        raise ValueError(f"{device}: limit_from needs a last axis of {j.shape[-1]} "
                         f"({', '.join(DEVICE_JUNCTIONS[device])}), got shape {old.shape}")
    return np.broadcast_to(old, j.shape)


def _finish(device, polarity, j, j_eval, current, didj, charge, dqdj):
    """Linearise the evaluation at j_eval back to j, map to terminals and physical polarity."""
    dj = j - j_eval
    if limited_any := bool(np.any(dj)):
        current = current + (didj @ dj[..., None])[..., 0]
        charge = charge + (dqdj @ dj[..., None])[..., 0]
    incidence = _INCIDENCE[device]
    if polarity < 0:
        current = -current
        charge = -charge
    limited = np.any(dj != 0.0, axis=-1) if limited_any else np.zeros(j.shape[:-1], dtype=bool)
    return DeviceEval(current, didj @ incidence, charge, dqdj @ incidence, j_eval, limited)


def _check_model(model, device):
    if getattr(model, 'device', None) != device:
        raise TypeError(f"{device} evaluator needs a {device} model from make_model, got {model!r}")


def _depletion(vd, cj0, vj, m, fc):
    """Junction depletion charge and capacitance (SPICE, linear C beyond fc vj)."""
    if cj0 == 0.0:
        zero = np.zeros_like(vd)
        return zero, zero
    v_fc = fc * vj
    base = 1.0 - np.minimum(vd, v_fc) / vj
    q_low = cj0 * vj * (1.0 - base ** (1.0 - m)) / (1.0 - m)
    c_low = cj0 * base ** (-m)
    f1 = vj * (1.0 - (1.0 - fc) ** (1.0 - m)) / (1.0 - m)
    f2 = (1.0 - fc) ** (1.0 + m)
    f3 = 1.0 - fc * (1.0 + m)
    q_high = cj0 * f1 + cj0 / f2 * (f3 * (vd - v_fc) + 0.5 * m / vj * (vd * vd - v_fc * v_fc))
    c_high = cj0 / f2 * (f3 + m * vd / vj)
    low = vd < v_fc
    return np.where(low, q_low, q_high), np.where(low, c_low, c_high)


def _pn_current(vd, saturation_current, vtn):
    """Ideal exponential junction current and conductance."""
    e, slope = _exp_linear(vd / vtn)
    return saturation_current * (e - 1.0), saturation_current * slope / vtn


# ---------------------------------------------------------------------------------------------------------------------
# diode

def diode(v, model, *, limit_from=None, gmin=0.0):
    """Diode junction (anode, cathode) at terminal voltages v[..., 2] -> DeviceEval (module docstring), without
    model.RS (series_resistances)."""
    _check_model(model, 'diode')
    j = _junctions('diode', v, 1)
    vd = j[..., 0]
    vtn = model.N * THERMAL_VOLTAGE
    breakdown = math.isfinite(model.BV)
    if limit_from is not None:
        vd_old = _previous('diode', limit_from, j)[..., 0]
        vd, _ = pnjlim(vd, vd_old, vtn, junction_vcrit(model.IS, vtn))
        if breakdown:   # reflected pnjlim on -(vd + BV) (ngspice); untouched values keep their exact bits
            reflected, active = pnjlim(-(vd + model.BV), -(vd_old + model.BV), vtn,
                                       junction_vcrit(model.IBV, vtn))
            vd = np.where(active, -(reflected + model.BV), vd)
        vd = np.asarray(vd, dtype=float)
    shape = vd.shape
    i_exp, g_exp = _pn_current(vd, model.IS, vtn)
    current = i_exp + gmin * vd
    conductance = g_exp + gmin
    if breakdown:
        e, slope = _exp_linear(-(vd + model.BV) / vtn)
        current = current - model.IBV * (e - math.exp(-model.BV / vtn))
        conductance = conductance + model.IBV * slope / vtn
    q_dep, c_dep = _depletion(vd, model.CJO, model.VJ, model.M, model.FC)
    charge = model.TT * i_exp + q_dep
    capacitance = model.TT * g_exp + c_dep
    return _finish('diode', 1, j, vd[..., None],
                   _vector((current, -current), shape), _matrix(((conductance,), (-conductance,)), shape),
                   _vector((charge, -charge), shape), _matrix(((capacitance,), (-capacitance,)), shape))


# ---------------------------------------------------------------------------------------------------------------------
# voltage-controlled switch

def switch(v, model, state):
    """Switch (p, n) at terminal voltages v[..., 2] in discrete `state` (bool, True = on, broadcast over instances)
    -> DeviceEval with zero charge; the control terminals carry no current and do not enter the Jacobian."""
    _check_model(model, 'switch')
    j = _junctions('switch', v, 1)
    vpn = j[..., 0]
    g = np.where(np.asarray(state, dtype=bool), 1.0 / model.RON, 1.0 / model.ROFF)
    shape = np.broadcast_shapes(vpn.shape, g.shape)
    i = g * vpn
    return DeviceEval(_vector((i, -i), shape), _matrix(((g, -g), (-g, g)), shape), np.zeros(shape + (2,)),
                      np.zeros(shape + (2, 2)), np.broadcast_to(j, shape + (1,)), np.zeros(shape, dtype=bool))


def switch_next_state(vc, state, model):
    """State implied by control voltage vc = v(cp) - v(cn) from `state`: on above VT + VH, off below VT - VH, else
    unchanged (bool, numpy scalar for scalar input)."""
    _check_model(model, 'switch')
    vc = np.asarray(vc, dtype=float)
    state = np.asarray(state, dtype=bool)
    return np.where(vc > model.VT + model.VH, True, np.where(vc < model.VT - model.VH, False, state))[()]


def switch_threshold(state, model):
    """Control voltage at which a switch in `state` flips next (VT - VH when on, VT + VH when off); the engine
    interpolates its crossing for event location."""
    _check_model(model, 'switch')
    return np.where(np.asarray(state, dtype=bool), model.VT - model.VH, model.VT + model.VH)[()]


# ---------------------------------------------------------------------------------------------------------------------
# MOSFET level 1

def _mos_sqrt_phi(vbs, phi):
    """sqrt(PHI - vbs) and its vbs derivative, SPICE continuation for vbs > 0 (clamped at 0)."""
    root_phi = math.sqrt(phi)
    reverse = np.sqrt(np.maximum(phi - vbs, 0.0))
    d_reverse = -0.5 / np.maximum(reverse, 1e-300)
    forward = root_phi - 0.5 * vbs / root_phi
    d_forward = np.where(forward > 0.0, -0.5 / root_phi, 0.0)
    forward = np.maximum(forward, 0.0)
    biased = vbs <= 0.0
    return np.where(biased, reverse, forward), np.where(biased, d_reverse, d_forward)


def _mos_threshold(vbs, model):
    """Normalised threshold and its vbs derivative."""
    vto = model.polarity * model.VTO
    if model.GAMMA == 0.0:
        return vto + np.zeros_like(vbs), np.zeros_like(vbs)
    sarg, d_sarg = _mos_sqrt_phi(vbs, model.PHI)
    return vto + model.GAMMA * (sarg - math.sqrt(model.PHI)), model.GAMMA * d_sarg


def _mos_limit(j, old, model):
    """SPICE mos1load limiting of (vgs, vds) by fetlim / limvds and of the body diode vbd by pnjlim."""
    vgs, vds, vbs = j[..., 0], j[..., 1], j[..., 2]
    vgs_o, vds_o, vbs_o = old[..., 0], old[..., 1], old[..., 2]
    normal_old = vds_o >= 0.0
    von, _ = _mos_threshold(np.where(normal_old, vbs_o, vbs_o - vds_o), model)
    vgd = vgs - vds
    vgd_o = vgs_o - vds_o
    # untouched voltages keep their exact bits (a round-off change would read as limited)
    vgs_n = fetlim(vgs, vgs_o, von)
    vds_n = limvds(np.where(vgs_n == vgs, vds, vgs_n - vgd), vds_o)
    vgd_r = fetlim(vgd, vgd_o, von)
    vds_r = -limvds(-np.where(vgd_r == vgd, vds, vgs - vgd_r), -vds_o)
    vgs_r = np.where((vgd_r == vgd) & (vds_r == vds), vgs, vgd_r + vds_r)
    vds_l = np.where(normal_old, vds_n, vds_r)
    vgs_l = np.where(normal_old, vgs_n, vgs_r)
    vbs_l = vbs
    if model.BODY:
        vtn = model.BN * THERMAL_VOLTAGE
        vbd_l, active = pnjlim(vbs - vds_l, vbs_o - vds_o, vtn, junction_vcrit(model.BIS, vtn))
        vbs_l = np.where(active, vbd_l + vds_l, vbs)
    return np.stack(np.broadcast_arrays(vgs_l, vds_l, vbs_l), axis=-1)


def mosfet(v, model, *, limit_from=None, gmin=0.0):
    """Level-1 MOSFET (drain, gate, source, bulk) at terminal voltages v[..., 4] -> DeviceEval (module docstring);
    junctions are the normalised (vgs, vds, vbs)."""
    _check_model(model, 'mosfet')
    p = model.polarity
    j = _junctions('mosfet', v, p)
    j_eval = j if limit_from is None else _mos_limit(j, _previous('mosfet', limit_from, j), model)
    vgs, vds, vbs = j_eval[..., 0], j_eval[..., 1], j_eval[..., 2]
    shape = vgs.shape
    reverse = vds < 0.0
    # effective (drain-side) operating point: drain and source swap for vds < 0
    vgs_e = np.where(reverse, vgs - vds, vgs)
    vds_e = np.abs(vds)
    vbs_e = np.where(reverse, vbs - vds, vbs)
    vth, dvth = _mos_threshold(vbs_e, model)
    vgst = vgs_e - vth
    beta = model.KP * model.W / model.L
    lam = model.LAMBDA
    clm = 1.0 + lam * vds_e
    on = vgst > 0.0
    saturated = vgst <= vds_e
    ids = np.where(saturated, 0.5 * beta * vgst * vgst * clm, beta * vds_e * (vgst - 0.5 * vds_e) * clm)
    gm = np.where(saturated, beta * vgst * clm, beta * vds_e * clm)
    gds = np.where(saturated, 0.5 * beta * vgst * vgst * lam,
                   beta * (vgst - vds_e) * clm + beta * vds_e * (vgst - 0.5 * vds_e) * lam)
    ids = np.where(on, ids, 0.0)
    gm = np.where(on, gm, 0.0)
    gds = np.where(on, gds, 0.0)
    gmb = -gm * dvth
    # drain current and its derivatives in (vgs, vds, vbs)
    i_d = np.where(reverse, -ids, ids) + gmin * vds
    d_vgs = np.where(reverse, -gm, gm)
    d_vds = np.where(reverse, gm + gds + gmb, gds) + gmin
    d_vbs = np.where(reverse, -gmb, gmb)
    i_b = np.zeros(shape)
    q_b = np.zeros(shape)
    body_g = body_c = 0.0
    if model.BODY:   # anode bulk, cathode drain on vbd = vbs - vds
        vbd = vbs - vds
        i_exp, g_exp = _pn_current(vbd, model.BIS, model.BN * THERMAL_VOLTAGE)
        i_b = i_exp + gmin * vbd
        body_g = g_exp + gmin
        i_d = i_d - i_b
        d_vds = d_vds + body_g
        d_vbs = d_vbs - body_g
        q_b = model.BTT * i_exp
        body_c = model.BTT * g_exp
    zero = 0.0
    didj = _matrix(((d_vgs, d_vds, d_vbs),
                    (zero, zero, zero),
                    (-d_vgs, -d_vds + body_g, -d_vbs - body_g),
                    (zero, -body_g, body_g)), shape)
    current = _vector((i_d, np.zeros(shape), -(i_d + i_b), i_b), shape)
    cgs = model.CGSO * model.W
    cgd = model.CGDO * model.W
    cbd = model.CBD
    cbs = model.CBS
    q_g = (cgs + cgd) * vgs - cgd * vds
    q_d = -cgd * vgs + (cgd + cbd) * vds - cbd * vbs - q_b
    q_bulk = -cbd * vds + (cbd + cbs) * vbs + q_b
    charge = _vector((q_d, q_g, -(q_g + q_d + q_bulk), q_bulk), shape)
    dqdj = _matrix(((-cgd, cgd + cbd + body_c, -cbd - body_c),
                    (cgs + cgd, -cgd, zero),
                    (-cgs, zero, -cbs),
                    (zero, -cbd - body_c, cbd + cbs + body_c)), shape)
    return _finish('mosfet', p, j, j_eval, current, didj, charge, dqdj)


# ---------------------------------------------------------------------------------------------------------------------
# BJT (Gummel-Poon lite)

def bjt(v, model, *, limit_from=None, gmin=0.0):
    """Gummel-Poon-lite BJT (collector, base, emitter) at terminal voltages v[..., 3] -> DeviceEval (module
    docstring); junctions are the normalised (vbe, vbc)."""
    _check_model(model, 'bjt')
    p = model.polarity
    j = _junctions('bjt', v, p)
    vtf = model.NF * THERMAL_VOLTAGE
    vtr = model.NR * THERMAL_VOLTAGE
    if limit_from is None:
        j_eval = j
    else:
        old = _previous('bjt', limit_from, j)
        vbe_l, _ = pnjlim(j[..., 0], old[..., 0], vtf, junction_vcrit(model.IS, vtf))
        vbc_l, _ = pnjlim(j[..., 1], old[..., 1], vtr, junction_vcrit(model.IS, vtr))
        j_eval = np.stack(np.broadcast_arrays(vbe_l, vbc_l), axis=-1)
    vbe, vbc = j_eval[..., 0], j_eval[..., 1]
    shape = vbe.shape
    cbe, gbe = _pn_current(vbe, model.IS, vtf)
    cbc, gbc = _pn_current(vbc, model.IS, vtr)
    # base charge qb = q1 (1 + sqrt(1 + 4 cbe / IKF)) / 2
    if math.isfinite(model.VAF):
        denominator = 1.0 - vbc / model.VAF
        clamped = denominator < EARLY_DENOMINATOR_MIN
        q1 = 1.0 / np.maximum(denominator, EARLY_DENOMINATOR_MIN)
        dq1_dvbc = np.where(clamped, 0.0, q1 * q1 / model.VAF)
    else:
        q1 = np.ones(shape)
        dq1_dvbc = np.zeros(shape)
    if math.isfinite(model.IKF):
        sqarg = np.sqrt(np.maximum(1.0 + 4.0 * cbe / model.IKF, 1e-12))
        half = 0.5 * (1.0 + sqarg)
        qb = q1 * half
        dqb_dvbe = q1 * gbe / (model.IKF * sqarg)
    else:
        half = 1.0
        qb = q1
        dqb_dvbe = np.zeros(shape)
    dqb_dvbc = dq1_dvbc * half
    it = (cbe - cbc) / qb
    dit_dvbe = (gbe - it * dqb_dvbe) / qb
    dit_dvbc = (-gbc - it * dqb_dvbc) / qb
    i_c = it - cbc / model.BR - gmin * vbc
    i_b = cbe / model.BF + cbc / model.BR + gmin * (vbe + vbc)
    dic = (dit_dvbe, dit_dvbc - gbc / model.BR - gmin)
    dib = (gbe / model.BF + gmin, gbc / model.BR + gmin)
    didj = _matrix((dic, dib, (-dic[0] - dib[0], -dic[1] - dib[1])), shape)
    current = _vector((i_c, i_b, -(i_c + i_b)), shape)
    # charges: qbe = CJE vbe + TF cbe / qb, qbc = CJC vbc + TR cbc
    q_be = model.CJE * vbe
    c_be_e = model.CJE + np.zeros(shape)
    c_be_c = np.zeros(shape)
    if model.TF:
        diffusion = cbe / qb
        q_be = q_be + model.TF * diffusion
        c_be_e = c_be_e + model.TF * (gbe - diffusion * dqb_dvbe) / qb
        c_be_c = -model.TF * diffusion * dqb_dvbc / qb
    q_bc = model.CJC * vbc + model.TR * cbc
    c_bc_c = model.CJC + model.TR * gbc
    charge = _vector((-q_bc, q_be + q_bc, -q_be), shape)
    dqdj = _matrix(((0.0, -c_bc_c), (c_be_e, c_be_c + c_bc_c), (-c_be_e, -c_be_c)), shape)
    return _finish('bjt', p, j, j_eval, current, didj, charge, dqdj)


# ---------------------------------------------------------------------------------------------------------------------
# JFET level 1

def jfet(v, model, *, limit_from=None, gmin=0.0):
    """Level-1 JFET (drain, gate, source) at terminal voltages v[..., 3] -> DeviceEval (module docstring), without
    model.RD / RS (series_resistances); junctions are the normalised (vgs, vgd)."""
    _check_model(model, 'jfet')
    p = model.polarity
    j = _junctions('jfet', v, p)
    vtn = model.N * THERMAL_VOLTAGE
    if limit_from is None:
        j_eval = j
    else:   # SPICE jfetload: pnjlim, then fetlim, on both gate junctions (untouched voltages keep their exact bits)
        old = _previous('jfet', limit_from, j)
        vcrit = junction_vcrit(model.IS, vtn)
        j_eval = np.stack(np.broadcast_arrays(*(
            fetlim(pnjlim(j[..., k], old[..., k], vtn, vcrit)[0], old[..., k], model.VTO) for k in (0, 1))), axis=-1)
    vgs, vgd = j_eval[..., 0], j_eval[..., 1]
    shape = vgs.shape
    vds = vgs - vgd
    reverse = vds < 0.0
    # effective (drain-side) operating point: drain and source swap for vds < 0
    vgst = np.where(reverse, vgd, vgs) - model.VTO
    vds_e = np.abs(vds)
    beta, lam = model.BETA, model.LAMBDA
    clm = 1.0 + lam * vds_e
    on = vgst > 0.0
    saturated = vgst <= vds_e
    ids = np.where(saturated, beta * vgst * vgst * clm, beta * vds_e * (2.0 * vgst - vds_e) * clm)
    gm = np.where(saturated, 2.0 * beta * vgst * clm, 2.0 * beta * vds_e * clm)
    gds = np.where(saturated, beta * vgst * vgst * lam,
                   2.0 * beta * (vgst - vds_e) * clm + beta * vds_e * (2.0 * vgst - vds_e) * lam)
    ids, gm, gds = (np.where(on, values, 0.0) for values in (ids, gm, gds))
    # channel current drain -> source and its derivatives in (vgs, vgd), vds = vgs - vgd
    channel = np.where(reverse, -ids, ids)
    d_vgs = np.where(reverse, gds, gm + gds)
    d_vgd = np.where(reverse, -(gm + gds), -gds)
    igs, ggs = _pn_current(vgs, model.IS, vtn)
    igd, ggd = _pn_current(vgd, model.IS, vtn)
    igs, ggs = igs + gmin * vgs, ggs + gmin
    igd, ggd = igd + gmin * vgd, ggd + gmin
    current = _vector((channel - igd, igs + igd, -channel - igs), shape)
    didj = _matrix(((d_vgs, d_vgd - ggd), (ggs, ggd), (-d_vgs - ggs, -d_vgd)), shape)
    q_gs, c_gs = _depletion(vgs, model.CGS, model.PB, JFET_GRADING, model.FC)
    q_gd, c_gd = _depletion(vgd, model.CGD, model.PB, JFET_GRADING, model.FC)
    charge = _vector((-q_gd, q_gs + q_gd, -q_gs), shape)
    dqdj = _matrix(((0.0, -c_gd), (c_gs, c_gd), (-c_gs, 0.0)), shape)
    return _finish('jfet', p, j, j_eval, current, didj, charge, dqdj)


EVALUATORS = {'diode': diode, 'mosfet': mosfet, 'bjt': bjt, 'jfet': jfet}   # every device but the switch
