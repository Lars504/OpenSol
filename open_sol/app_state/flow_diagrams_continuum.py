"""Solve flow teaching pictures: continuum family (registered in app_state.flow_diagrams; its docstring is the
contract). Finite-volume cell balance, skin depth, drift-diffusion junction and Scharfetter-Gummel flux, bias
continuation, coupled exchange, the D2Q9 lattice, elastic elements, mode shapes, a frequency sweep and a tensioned
membrane. Each takes the model's numbers from the context when present (cell counts, unknowns, frequencies) and draws
the generic case otherwise. Pure Python, no imports beyond the registry."""
import math

from .flow_diagrams import diagram

_W, _H = 360, 220
_FONT = 'font-family="sans-serif"'
# names of the unknowns / coefficients the physics pass as params (TeX-ish words) -> the letter drawn
_GREEK = {'psi': 'ψ', 'phi': 'φ', 'varphi': 'φ', 'varepsilon': 'ε', 'epsilon': 'ε', 'sigma': 'σ', 'mu': 'μ',
          'nu': 'ν', 'kappa': 'κ', 'lambda': 'λ', 'rho': 'ρ', 'theta': 'θ', 'omega': 'ω', 'eta': 'η'}
_DIAGRAM_COLOURS = tuple(f'var(--dg-{index})' for index in range(1, 5))


# ---- small SVG helpers (numbers rounded to 0.1: deterministic, short) ----

def _n(value) -> str:
    text = f'{float(value):.1f}'
    return text[:-2] if text.endswith('.0') else text


def _svg(body, width=_W, height=_H) -> str:
    return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" {_FONT}>'
            + ''.join(body) + '</svg>')


def _escape(words) -> str:
    return str(words).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def _text(x, y, words, size=11, colour='var(--ink)', anchor='middle', weight='', italic=False) -> str:
    """A text; `words` may hold subscripts written as base_{sub} (drawn lowered, at least 10 units high)."""
    style = (f' font-weight="{weight}"' if weight else '') + (' font-style="italic"' if italic else '')
    parts, rest = [], str(words)
    while '_{' in rest:
        head, _, tail = rest.partition('_{')
        sub, _, rest = tail.partition('}')
        parts.append(_escape(head) + f'<tspan baseline-shift="sub" font-size="10">{_escape(sub)}</tspan>')
    parts.append(_escape(rest))
    return (f'<text x="{_n(x)}" y="{_n(y)}" font-size="{max(int(size), 10)}" fill="{colour}" '
            f'text-anchor="{anchor}"{style}>{"".join(parts)}</text>')


def _line(x1, y1, x2, y2, colour='var(--ink-2)', width=1.2, dash='') -> str:
    dashed = f' stroke-dasharray="{dash}"' if dash else ''
    return (f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" stroke="{colour}" '
            f'stroke-width="{width}"{dashed}/>')


def _rect(x, y, width, height, fill='var(--panel-2)', stroke='var(--rule)', stroke_width=1.0, opacity=None) -> str:
    alpha = f' fill-opacity="{opacity}"' if opacity is not None else ''
    return (f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(width)}" height="{_n(height)}" fill="{fill}"{alpha} '
            f'stroke="{stroke}" stroke-width="{stroke_width}"/>')


def _circle(x, y, radius, fill='var(--ink)', stroke='none', stroke_width=1.0) -> str:
    return (f'<circle cx="{_n(x)}" cy="{_n(y)}" r="{_n(radius)}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width}"/>')


def _path(points, colour='var(--ink)', width=1.5, fill='none', dash='', closed=False) -> str:
    data = 'M' + ' L'.join(f'{_n(x)} {_n(y)}' for x, y in points) + (' Z' if closed else '')
    dashed = f' stroke-dasharray="{dash}"' if dash else ''
    return (f'<path d="{data}" fill="{fill}" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round"'
            f'{dashed}/>')


def _arrow(x1, y1, x2, y2, colour='var(--accent)', width=1.6, head=6.0) -> str:
    """A line from (x1, y1) with a filled head at (x2, y2) (no markers: their ids would clash between pictures)."""
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0.0:
        return ''
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    bx, by = x2 - head * ux, y2 - head * uy
    left = (bx - 0.45 * head * uy, by + 0.45 * head * ux)
    right = (bx + 0.45 * head * uy, by - 0.45 * head * ux)
    return (_line(x1, y1, bx, by, colour, width)
            + f'<polygon points="{_n(x2)},{_n(y2)} {_n(left[0])},{_n(left[1])} {_n(right[0])},{_n(right[1])}" '
              f'fill="{colour}"/>')


def _flag(params, key) -> bool:
    """A 0 / 1 param (absent = 0); ValueError for another value."""
    value = params.get(key, '0')
    if value not in ('0', '1'):
        raise ValueError(f"flow diagram param {key}={value!r}: expected 0 or 1")
    return value == '1'


def _known(params, allowed, name) -> None:
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ValueError(f"flow diagram '{name}': unknown param(s) {', '.join(unknown)} (takes "
                         f"{', '.join(allowed) or 'none'})")


def _symbol(params, key, default) -> str:
    """A symbol param ('T', 'psi', 'varepsilon') as the letter drawn; ValueError for anything but a short word."""
    value = params.get(key, default)
    if not value or len(value) > 12 or not value.replace('_', '').isalnum():
        raise ValueError(f"flow diagram param {key}={value!r}: expected a symbol name such as T or psi")
    return _GREEK.get(value, value)


def _count(context, key):
    """A positive integer of the context, or None (absent / not a positive number)."""
    value = context.get(key)
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _param_count(params, key, name):
    """A positive integer param (the physics' own numbers, e.g. unknowns=12000), None when absent; ValueError else."""
    value = params.get(key)
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"flow diagram '{name}': {key}={value!r} is no integer") from None
    if number <= 0:
        raise ValueError(f"flow diagram '{name}': {key}={value!r} must be positive")
    return number


def _grid_caption(context) -> str:
    """'one cell of your 200 x 80 cells' from the context's nx / ny (/ nz), '' without them."""
    sizes = [_count(context, key) for key in ('nx', 'ny', 'nz')]
    sizes = [size for size in sizes if size is not None]
    if len(sizes) < 2:
        return ''
    return 'one cell of your ' + ' x '.join(f'{size:,}' for size in sizes) + ' cells'


# ---- finite volumes: one cell and its neighbours ----

@diagram('balance_cell', 'Finite-volume balance: a cell P, its four neighbours and the flux through each shared face '
                         '(params u, c: the unknown and coefficient names; storage=1: the transient storage; '
                         'boundary=1: a cell on a boundary face).')
def _balance_cell(params, context):
    _known(params, ('u', 'c', 'storage', 'boundary'), 'balance_cell')
    u, c = _symbol(params, 'u', 'u'), _symbol(params, 'c', 'c')
    storage, boundary = _flag(params, 'storage'), _flag(params, 'boundary')
    size, x0, y0 = 56, 100, 16
    half = size / 2
    px, py = x0 + 1.5 * size, y0 + 1.5 * size          # the centre of cell P
    body = []
    cells = {'P': (1, 1), 'W': (0, 1), 'N': (1, 0), 'S': (1, 2)}
    if not boundary:
        cells['E'] = (2, 1)
    for name, (col, row) in cells.items():
        own = name == 'P'
        body.append(_rect(x0 + col * size, y0 + row * size, size, size,
                          fill='var(--accent)' if own else 'var(--panel-2)', opacity=0.16 if own else None,
                          stroke='var(--ink-2)' if own else 'var(--rule)', stroke_width=1.6 if own else 1.0))
        cx, cy = x0 + (col + 0.5) * size, y0 + (row + 0.5) * size
        body.append(_circle(cx, cy, 3.2, fill='var(--ink)'))
        body.append(_text(cx + 6, cy - 6, f'{u}_{{{name}}}', size=12, italic=True, anchor='start'))
    body.append(_text(x0 + 2 * size - 4, y0 + 2 * size - 2, f'{c}_{{P}}', size=11, colour='var(--ink-2)',
                      italic=True, anchor='end'))
    # face fluxes P -> neighbours: accent arrows across each shared face (vertical ones left of the labels)
    for dx, dy in ((-1, 0), (0, -1), (0, 1)) + (() if boundary else ((1, 0),)):
        sx, sy = (px - 12, py) if dy else (px, py + 12)
        body.append(_arrow(sx + dx * (half - 10), sy + dy * (half - 10), sx + dx * (half + 9),
                           sy + dy * (half + 9)))
    body.append(_text(x0 - 6, py - 8, 'flux through', size=10, colour='var(--accent)', anchor='end'))
    body.append(_text(x0 - 6, py + 5, 'each face', size=10, colour='var(--accent)', anchor='end'))
    body.append(_text(x0 - 6, py + 20, f'g ({u}_{{P}} − {u}_{{W}})', size=10, colour='var(--accent)', anchor='end'))
    right = x0 + 3 * size + 8
    if boundary:
        bx = x0 + 2 * size
        body.append(_line(bx, y0 + size - 12, bx, y0 + 2 * size + 12, 'var(--ink)', 2.4))
        for k in range(6):
            yy = y0 + size - 6 + k * 13
            body.append(_line(bx, yy, bx + 8, yy - 7, 'var(--ink-3)', 1.0))
        body.append(_arrow(px + half - 10, py + 12, bx + 10, py + 12))
        body.append(_line(px, y0 + size + 7, bx, y0 + size + 7, 'var(--ink-3)', 1.0, dash='3 2'))
        body.append(_text((px + bx) / 2, y0 + size - 3, 'w/2', size=10, colour='var(--ink-3)'))
        for k, words in enumerate(('boundary face:', f'held {u}_{{b}}, or', 'h and outside', f'{u}_{{∞}}, or a set',
                                   'inward flux')):
            body.append(_text(bx + 14, py - 26 + 13 * k, words, size=10, colour='var(--ink-2)', anchor='start'))
    else:
        for k, words in enumerate(('w: cell width.', f'{c} in each half', 'cell, in series')):
            body.append(_text(right, y0 + 0.5 * size - 6 + 13 * k, words, size=10, colour='var(--ink-2)',
                              anchor='start'))
    if storage:
        body.append(_text(_W / 2, y0 + 3 * size + 14, f'+ storage ρc V ({u}_{{P}} new − {u}_{{P}} old) / Δt',
                          size=10, colour='var(--dg-2)'))
    caption = _grid_caption(context) or 'flux out = source inside, for every cell'
    body.append(_text(_W / 2, _H - 4, caption, size=10, colour='var(--ink-3)'))
    return _svg(body)


# ---- eddy currents: skin depth ----

@diagram('eddy_skin', 'Skin effect: an alternating field drives currents that fall off with depth into a conductor, '
                      'as exp(-x / delta) (param f: the frequency in Hz).')
def _eddy_skin(params, context):
    _known(params, ('f',), 'eddy_skin')
    frequency = params.get('f')
    if frequency is not None:
        try:
            frequency = float(frequency)
        except ValueError:
            raise ValueError(f"flow diagram 'eddy_skin': f={params['f']!r} is no frequency") from None
        if not frequency > 0.0:
            raise ValueError(f"flow diagram 'eddy_skin': f={frequency} must be > 0")
    body = []
    # the conductor (left), shaded deeper where the current is weaker
    x0, y0, width, height = 22, 34, 110, 140
    for k in range(10):
        body.append(_rect(x0 + k * width / 10, y0, width / 10 + 0.3, height, fill='var(--accent)', stroke='none',
                          opacity=round(0.55 * math.exp(-k / 2.5) + 0.04, 3)))
    body.append(_rect(x0, y0, width, height, fill='none', stroke='var(--ink-2)', stroke_width=1.2))
    body.append(_text(x0 + width / 2, y0 - 8, 'conductor', size=11))
    for k in range(4):
        body.append(_arrow(x0 - 16, y0 + 22 + k * 32, x0 - 2, y0 + 22 + k * 32, colour='var(--dg-1)', width=1.4))
    body.append(_text(x0 - 4, y0 + height + 14, 'field', size=10, colour='var(--dg-1)', anchor='start'))
    # the decay curve (right)
    gx, gy, gw, gh = 170, 34, 170, 140
    body.append(_line(gx, gy + gh, gx + gw, gy + gh, 'var(--ink-2)'))
    body.append(_line(gx, gy, gx, gy + gh, 'var(--ink-2)'))
    points = [(gx + gw * t / 40, gy + gh - (gh - 10) * math.exp(-4.0 * t / 40)) for t in range(41)]
    body.append(_path(points, colour='var(--accent)', width=2.0))
    delta_x = gx + gw / 4
    body.append(_line(delta_x, gy + gh, delta_x, gy + gh - (gh - 10) / math.e, 'var(--ink-3)', 1.0, dash='3 2'))
    body.append(_text(delta_x, gy + gh + 13, 'δ', size=12, italic=True))
    body.append(_text(gx + gw, gy + gh + 13, 'depth x', size=10, colour='var(--ink-2)', anchor='end'))
    body.append(_text(gx + 6, gy + 6, '|J|', size=11, anchor='start', italic=True))
    body.append(_text(delta_x + 8, gy + gh - (gh - 10) / math.e - 4, '1/e', size=10, colour='var(--ink-3)',
                      anchor='start'))
    note = 'δ = √(2 / ωμσ)'
    if frequency is not None:
        note += f' at f = {_hertz(frequency)}'
    body.append(_text(_W / 2, _H - 6, note, size=11, colour='var(--ink-2)'))
    return _svg(body)


def _hertz(value) -> str:
    for factor, unit in ((1e12, 'THz'), (1e9, 'GHz'), (1e6, 'MHz'), (1e3, 'kHz')):
        if abs(value) >= factor:
            return f'{value / factor:.3g} {unit}'
    return f'{value:.3g} Hz'


# ---- semiconductors ----

@diagram('drift_diffusion', 'A p-n junction: band edges bent by the built-in field, electrons and holes on either '
                            'side (bias=0: in equilibrium, one flat Fermi level); flux=1: the Scharfetter-Gummel '
                            'flux between two neighbouring nodes; unknowns=<count>: the model\'s unknowns in the '
                            'caption.')
def _drift_diffusion(params, context):
    _known(params, ('bias', 'flux', 'unknowns'), 'drift_diffusion')
    if params.get('bias', '0') != '0' and params.get('bias') is not None:
        raise ValueError(f"flow diagram 'drift_diffusion': bias={params['bias']!r} (only bias=0 is drawn)")
    if _flag(params, 'flux'):
        return _scharfetter_gummel(context)
    equilibrium = 'bias' in params
    body = []
    x0, x1, xj = 20, 340, 180

    def band(level_p, level_n, t):
        """Band edge at x: level_p on the p side, level_n on the n side, a smooth step around the junction."""
        return level_p + (level_n - level_p) / (1.0 + math.exp(-(t - xj) / 18.0))

    xs = [x0 + (x1 - x0) * k / 64 for k in range(65)]
    conduction = [(x, band(46, 96, x)) for x in xs]
    valence = [(x, band(126, 176, x)) for x in xs]
    body.append(_path(conduction, colour='var(--ink)', width=2.0))
    body.append(_path(valence, colour='var(--ink)', width=2.0))
    body.append(_text(x0, conduction[0][1] - 6, 'conduction band', size=10, colour='var(--ink-2)', anchor='start'))
    body.append(_text(x1, valence[-1][1] - 6, 'valence band', size=10, colour='var(--ink-2)', anchor='end'))
    fermi_y = 106
    body.append(_line(x0, fermi_y, x1, fermi_y, 'var(--dg-3)', 1.2, dash='5 3'))
    body.append(_text(x0 + 4, fermi_y - 4, 'Fermi level' + (' (flat: no bias)' if equilibrium else ''), size=10,
                      colour='var(--dg-3)', anchor='start'))
    for k in range(6):   # electrons on the n side (just above its conduction band), holes on the p side
        body.append(_circle(250 + 15 * k, 89, 3.4, fill='var(--dg-1)'))
        body.append(_circle(34 + 15 * k, 133, 3.4, fill='var(--panel)', stroke='var(--dg-2)', stroke_width=1.6))
    body.append(_text(296, 76, 'electrons n', size=10, colour='var(--dg-1)'))
    body.append(_text(72, 150, 'holes p', size=10, colour='var(--dg-2)'))
    body.append(_line(xj, 30, xj, 190, 'var(--rule)', 1.0, dash='2 3'))
    body.append(_text(100, 200, 'p side', size=11, weight='bold'))
    body.append(_text(260, 200, 'n side', size=11, weight='bold'))
    body.append(_text(xj, 24, 'junction: the field bends the bands', size=10, colour='var(--ink-2)'))
    unknowns = _param_count(params, 'unknowns', 'drift_diffusion')
    if unknowns is not None:
        body.append(_text(_W / 2, _H - 4, f'ψ, n, p at every node: {unknowns:,} unknowns', size=10,
                          colour='var(--ink-3)'))
    return _svg(body)


def _scharfetter_gummel(context):
    body = []
    # two nodes and the face between them
    ax, bx, y = 40, 170, 70
    body.append(_line(ax, y, bx, y, 'var(--rule)', 1.4))
    body.append(_circle(ax, y, 5, fill='var(--ink)'))
    body.append(_circle(bx, y, 5, fill='var(--ink)'))
    body.append(_text(ax, y - 12, 'node i', size=10, colour='var(--ink-2)'))
    body.append(_text(bx, y - 12, 'node i+1', size=10, colour='var(--ink-2)'))
    body.append(_text(ax, y + 20, 'ψ_{i}, n_{i}', size=11, italic=True))
    body.append(_text(bx, y + 20, 'ψ_{i+1}, n_{i+1}', size=11, italic=True))
    body.append(_arrow(ax + 30, y + 36, bx - 30, y + 36, colour='var(--accent)'))
    body.append(_text((ax + bx) / 2, y + 52, 'carrier flux through the face', size=10, colour='var(--accent)'))
    # the exact profile n(x) between the nodes for a constant field, against the straight line
    gx, gy, gw, gh = 40, 140, 130, 60
    body.append(_line(gx, gy + gh, gx + gw, gy + gh, 'var(--ink-3)'))
    straight = [(gx, gy + 6), (gx + gw, gy + gh - 6)]
    body.append(_path(straight, colour='var(--ink-3)', width=1.2, dash='4 3'))
    curve = []
    for k in range(31):
        t = k / 30
        shape = (math.exp(4.0 * t) - 1.0) / (math.exp(4.0) - 1.0)
        curve.append((gx + gw * t, gy + 6 + (gh - 12) * shape))
    body.append(_path(curve, colour='var(--accent)', width=2.0))
    body.append(_text(gx + gw + 6, gy + gh - 4, 'n(x)', size=10, colour='var(--accent)', anchor='start',
                      italic=True))
    body.append(_text(gx, gy - 4, 'exact for a constant field', size=10, colour='var(--ink-2)', anchor='start'))
    # the Bernoulli function weight
    px, py, pw, ph = 222, 40, 120, 120
    body.append(_line(px, py + ph, px + pw, py + ph, 'var(--ink-2)'))
    body.append(_line(px + pw / 2, py, px + pw / 2, py + ph, 'var(--ink-2)'))
    points = []
    for k in range(41):
        x = -4.0 + 8.0 * k / 40
        value = 1.0 if abs(x) < 1e-9 else x / math.expm1(x)
        points.append((px + pw * k / 40, py + ph - ph * value / 4.2))
    body.append(_path(points, colour='var(--dg-1)', width=2.0))
    body.append(_text(px + pw / 2, py - 8, 'B(x) = x / (eˣ − 1)', size=11, colour='var(--dg-1)'))
    body.append(_text(px + pw, py + ph + 13, 'x = Δψ', size=10, colour='var(--ink-2)', anchor='end'))
    body.append(_text(px + pw / 2 + 4, py + ph - ph / 4.2 - 4, '1', size=10, colour='var(--ink-3)', anchor='start'))
    body.append(_text(px + pw / 2, py + ph + 30, 'upwind weights: no wiggles', size=10, colour='var(--ink-3)'))
    return _svg(body)


@diagram('continuation', 'Bias continuation: the applied voltage raised in steps from 0 to the set value, each step '
                         'a few Newton rounds starting from the last solution (param steps: their number).')
def _continuation(params, context):
    _known(params, ('steps',), 'continuation')
    try:
        steps = int(params.get('steps', '6'))
    except ValueError:
        raise ValueError(f"flow diagram 'continuation': steps={params['steps']!r} is no integer") from None
    if steps < 1:
        raise ValueError(f"flow diagram 'continuation': steps={steps} must be >= 1")
    shown = min(steps, 12)
    gx, gy, gw, gh = 50, 26, 280, 150
    body = [_line(gx, gy + gh, gx + gw, gy + gh, 'var(--ink-2)'), _line(gx, gy, gx, gy + gh, 'var(--ink-2)')]
    step_width, rise = gw / shown, gh / shown
    stairs = [(gx, gy + gh)]
    for k in range(1, shown + 1):   # step k holds the bias k / shown of the set value over its column
        level = gy + gh - rise * k
        stairs += [(gx + (k - 1) * step_width, level), (gx + k * step_width, level)]
        for round_ in range(3):     # the solution's Newton rounds climb from the last step's to this one's
            xr = gx + (k - 1) * step_width + step_width * (0.25 + 0.25 * round_)
            body.append(_circle(xr, level + rise * 0.45 ** (round_ + 1), 2.2, fill='var(--dg-1)'))
    body.append(_path(stairs, colour='var(--accent)', width=2.0))
    body.append(_text(gx - 6, gy + 4, 'V_{set}', size=10, colour='var(--ink-2)', anchor='end'))
    body.append(_text(gx - 6, gy + gh, '0', size=10, colour='var(--ink-2)', anchor='end'))
    label = f'{steps} bias steps' if steps == shown else f'{steps} bias steps (12 drawn)'
    body.append(_text(gx + gw, gy + gh + 14, label, size=10, colour='var(--accent)', anchor='end'))
    body.append(_circle(gx + 6, gy + gh + 22, 2.2, fill='var(--dg-1)'))
    body.append(_text(gx + 12, gy + gh + 26, 'Newton rounds of a step, from the last solution', size=10,
                      colour='var(--dg-1)', anchor='start'))
    return _svg(body)


# ---- couplings ----

@diagram('coupling_exchange', 'Coupled physics solved in turn: each solve hands its field to the other, until neither '
                              'changes (params a, b: short names of the two physics).')
def _coupling_exchange(params, context):
    _known(params, ('a', 'b'), 'coupling_exchange')
    names = []
    for key, default in (('a', 'this physics'), ('b', 'coupled physics')):
        value = params.get(key, default)
        if not value or len(value) > 20:
            raise ValueError(f"flow diagram 'coupling_exchange': {key}={value!r} must be a short name")
        names.append(value)
    body = []
    for index, (x, name) in enumerate(((30, names[0]), (210, names[1]))):
        body.append(_rect(x, 62, 120, 56, fill='var(--panel-2)', stroke=_DIAGRAM_COLOURS[index], stroke_width=1.6))
        body.append(_text(x + 60, 94, name, size=11))
    body.append(_arrow(150, 76, 210, 76, colour='var(--dg-1)'))
    body.append(_text(180, 70, 'field', size=10, colour='var(--dg-1)'))
    body.append(_arrow(210, 104, 150, 104, colour='var(--dg-2)'))
    body.append(_text(180, 120, 'field', size=10, colour='var(--dg-2)'))
    loop = [(90, 62), (90, 36), (270, 36), (270, 62)]
    body.append(_path(loop[:3], colour='var(--ink-3)', width=1.2, dash='4 3'))
    body.append(_arrow(270, 36, 270, 60, colour='var(--ink-3)', width=1.2))
    body.append(_text(180, 30, 'repeat', size=10, colour='var(--ink-3)'))
    body.append(_text(180, 150, 'solve one, pass its result, solve the other ...', size=10, colour='var(--ink-2)'))
    body.append(_text(180, 166, 'until the change between rounds is small', size=10, colour='var(--ink-2)'))
    return _svg(body)


# ---- lattice Boltzmann ----

@diagram('lbm_d2q9', 'The D2Q9 lattice: every cell holds 9 populations, at rest, along the axes and the diagonals; '
                     'each lattice step moves them one cell along their direction and relaxes them.')
def _lbm_d2q9(params, context):
    _known(params, (), 'lbm_d2q9')
    body = []
    # left: one cell with the 9 directions and weights
    cx, cy, spacing = 92, 102, 58
    for k in range(-1, 2):   # lattice lines through the cell centres (the nodes)
        body.append(_line(cx - 1.4 * spacing, cy + k * spacing, cx + 1.4 * spacing, cy + k * spacing,
                          'var(--rule)', 0.8))
        body.append(_line(cx + k * spacing, cy - 1.4 * spacing, cx + k * spacing, cy + 1.4 * spacing,
                          'var(--rule)', 0.8))
    directions = ((1, 0), (0, -1), (-1, 0), (0, 1), (1, -1), (-1, -1), (-1, 1), (1, 1))
    for dx, dy in directions:
        body.append(_circle(cx + dx * spacing, cy + dy * spacing, 2.6, fill='var(--ink-3)'))
    for index, (dx, dy) in enumerate(directions):
        colour = 'var(--dg-1)' if index < 4 else 'var(--dg-2)'
        body.append(_arrow(cx, cy, cx + dx * (spacing - 6), cy + dy * (spacing - 6), colour=colour, width=1.6))
    body.append(_circle(cx, cy, 5, fill='var(--accent)'))
    body.append(_text(cx + 20, cy - 8, '4/9', size=10, colour='var(--accent)', anchor='start'))
    body.append(_text(cx + spacing + 6, cy + 14, '1/9', size=10, colour='var(--dg-1)', anchor='start'))
    body.append(_text(cx + spacing + 6, cy - spacing + 14, '1/36', size=10, colour='var(--dg-2)', anchor='start'))
    body.append(_text(cx, 16, 'one cell: 9 populations', size=11))
    body.append(_text(cx, _H - 10, 'weights w_{q}', size=10, colour='var(--ink-3)'))
    # right: stream then collide
    rx = 210
    body.append(_text(rx + 60, 16, 'each lattice step', size=11))
    body.append(_rect(rx, 34, 52, 52, fill='var(--panel-2)', stroke='var(--rule)'))
    body.append(_rect(rx + 70, 34, 52, 52, fill='var(--panel-2)', stroke='var(--rule)'))
    body.append(_arrow(rx + 26, 60, rx + 96, 60, colour='var(--dg-1)'))
    body.append(_text(rx + 60, 104, '1. stream: move to the', size=10, colour='var(--ink-2)'))
    body.append(_text(rx + 60, 117, 'neighbour cell', size=10, colour='var(--ink-2)'))
    body.append(_rect(rx + 35, 132, 52, 52, fill='var(--accent)', stroke='var(--ink-2)', opacity=0.16))
    for dx, dy in directions[:4]:
        body.append(_arrow(rx + 61 + dx * 22, 158 + dy * 22, rx + 61 + dx * 6, 158 + dy * 6, colour='var(--accent)',
                           width=1.3, head=5))
    body.append(_text(rx + 60, 200, '2. collide: relax towards', size=10, colour='var(--ink-2)'))
    body.append(_text(rx + 60, 213, 'the local equilibrium', size=10, colour='var(--ink-2)'))
    return _svg(body)


# ---- solid mechanics: elements, modes, sweeps ----

_ELEMENT_WORDS = {
    'q1': ('bilinear rectangle', 4, 2), 'brick': ('trilinear brick', 8, 3), 'p1': ('linear triangle', 3, 2),
    'p2': ('quadratic triangle', 6, 2), 'tet1': ('linear tetrahedron', 4, 3), 'tet2': ('quadratic tetrahedron', 10, 3),
}


@diagram('elastic_element', 'One element of the solid: its nodes, the displacement unknowns at each node and a '
                            'deformed shape (param mesh: q1, brick, p1, p2, tet1 or tet2; absent: from the context\'s '
                            'mesh_kind; unknowns=<count>: the model\'s displacement unknowns in the caption).')
def _elastic_element(params, context):
    _known(params, ('mesh', 'unknowns'), 'elastic_element')
    mesh = params.get('mesh') or _context_element(context)
    if mesh not in _ELEMENT_WORDS:
        raise ValueError(f"flow diagram 'elastic_element': mesh={mesh!r} (one of {', '.join(_ELEMENT_WORDS)})")
    words, nodes, components = _ELEMENT_WORDS[mesh]
    body = []
    if mesh in ('q1', 'p1', 'p2'):
        if mesh == 'q1':
            corners = [(60, 170), (210, 170), (210, 50), (60, 50)]
            moved = [(60, 170), (222, 176), (236, 62), (66, 50)]
        else:
            corners = [(60, 175), (230, 165), (110, 40)]
            moved = [(60, 175), (244, 172), (126, 46)]
        body.append(_path(corners, colour='var(--ink)', width=1.8, fill='var(--panel-2)', closed=True))
        body.append(_path(moved, colour='var(--accent)', width=1.4, dash='5 3', closed=True))
        points = list(corners)
        if mesh == 'p2':
            points += [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(corners, corners[1:] + corners[:1])]
        mid_x = sum(x for x, _ in corners) / len(corners)
        mid_y = sum(y for _, y in corners) / len(corners)
        for x, y in points:   # the two displacement unknowns of every node, drawn outward: clear of the edges
            sx, sy = (1 if x >= mid_x else -1), (1 if y <= mid_y else -1)
            body.append(_arrow(x, y, x + 22 * sx, y, colour='var(--dg-1)', width=1.4, head=5))
            body.append(_arrow(x, y, x, y - 22 * sy, colour='var(--dg-2)', width=1.4, head=5))
        for index, (x, y) in enumerate(points):
            edge = index >= len(corners)
            body.append(_circle(x, y, 4.2, fill='var(--panel)' if edge else 'var(--ink)', stroke='var(--ink)',
                                stroke_width=1.4))
        legend_x = 262
        body.append(_text(legend_x, 70, 'u_{x}', size=11, colour='var(--dg-1)', anchor='start', italic=True))
        body.append(_text(legend_x, 86, 'u_{y}', size=11, colour='var(--dg-2)', anchor='start', italic=True))
        body.append(_text(legend_x, 108, 'deformed', size=10, colour='var(--accent)', anchor='start'))
        if mesh == 'p2':
            body.append(_text(legend_x, 126, 'open: edge', size=10, colour='var(--ink-2)', anchor='start'))
            body.append(_text(legend_x, 139, 'nodes', size=10, colour='var(--ink-2)', anchor='start'))
    else:
        body += _element_3d(mesh)
    per_element = nodes * components
    body.append(_text(_W / 2, 18, f'{words}: {nodes} nodes x {components} = {per_element} unknowns', size=11))
    unknowns = _param_count(params, 'unknowns', 'elastic_element')
    footer = (f'your model: {unknowns:,} displacement unknowns' if unknowns is not None
              else 'neighbouring elements share their nodes')
    body.append(_text(_W / 2, _H - 5, footer, size=10, colour='var(--ink-3)'))
    return _svg(body)


def _context_element(context) -> str:
    """The linear element of the context's mesh_kind (no mesh param; flow_diagrams docstring): rectangular cells /
    bricks by the dimension, triangles, tetrahedra; absent: rectangular cells."""
    kind = context.get('mesh_kind') or 'tensor'
    if kind == 'tensor':
        return 'brick' if _count(context, 'dimension') == 3 else 'q1'
    if kind == 'triangles':
        return 'p1'
    if kind == 'tetrahedra':
        return 'tet1'
    raise ValueError(f"flow diagram 'elastic_element': context mesh_kind={kind!r} (tensor, triangles or tetrahedra)")


def _project(x, y, z) -> tuple:
    """Oblique projection of a unit-cube point into the picture."""
    return 90 + 120 * x + 52 * y, 180 - 120 * z - 34 * y


def _element_3d(mesh) -> list:
    body = []
    if mesh == 'brick':
        corners = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
        edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
                 if sum(abs(p - q) for p, q in zip(corners[a], corners[b])) == 1]
        hidden = {2}   # the back-bottom-left corner: its edges dashed
    else:
        corners = [(0, 0, 0), (1, 0, 0), (0.35, 1, 0), (0.4, 0.35, 1)]
        edges = [(a, b) for a in range(4) for b in range(a + 1, 4)]
        hidden = {2}
    points = [_project(*corner) for corner in corners]
    for a, b in edges:
        dash = '4 3' if a in hidden or b in hidden else ''
        body.append(_line(*points[a], *points[b], 'var(--ink)', 1.6, dash=dash))
    nodes = list(points)
    if mesh == 'tet2':
        nodes += [((points[a][0] + points[b][0]) / 2, (points[a][1] + points[b][1]) / 2) for a, b in edges]
    for index, (x, y) in enumerate(nodes):
        edge = index >= len(points)
        body.append(_circle(x, y, 4.0, fill='var(--panel)' if edge else 'var(--ink)', stroke='var(--ink)',
                            stroke_width=1.4))
    x, y = points[1]
    body.append(_arrow(x, y, x + 30, y, colour='var(--dg-1)', width=1.5, head=6))
    body.append(_arrow(x, y, x + 19, y - 13, colour='var(--dg-3)', width=1.5, head=6))
    body.append(_arrow(x, y, x, y - 30, colour='var(--dg-2)', width=1.5, head=6))
    body.append(_text(300, 70, 'u_{x}  u_{y}  u_{z}', size=11, colour='var(--ink-2)', italic=True))
    body.append(_text(300, 86, 'at every node', size=10, colour='var(--ink-2)'))
    if mesh == 'tet2':
        body.append(_text(300, 106, 'open: edge nodes', size=10, colour='var(--ink-2)'))
    return body


@diagram('mode_shapes', 'Vibration modes: the first shapes a structure vibrates in, each at its own frequency '
                        '(param kind: solid, a clamped beam; membrane, a square drum).')
def _mode_shapes(params, context):
    _known(params, ('kind',), 'mode_shapes')
    kind = params.get('kind', 'solid')
    if kind not in ('solid', 'membrane'):
        raise ValueError(f"flow diagram 'mode_shapes': kind={kind!r} (solid or membrane)")
    body = []
    if kind == 'solid':
        # cantilever beam modes: clamped at x = 0 (exact shapes of the Euler-Bernoulli beam)
        roots = (1.8751, 4.6941, 7.8548)
        for index, root in enumerate(roots):
            y0 = 46 + index * 60
            body.append(_rect(18, y0 - 18, 10, 36, fill='var(--ink-3)', stroke='none'))
            sigma = (math.cosh(root) + math.cos(root)) / (math.sinh(root) + math.sin(root))
            points = []
            for k in range(61):
                t = k / 60
                s = root * t
                value = math.cosh(s) - math.cos(s) - sigma * (math.sinh(s) - math.sin(s))
                points.append((28 + 250 * t, y0 - 9.0 * value))
            body.append(_line(28, y0, 278, y0, 'var(--rule)', 1.0, dash='3 3'))
            body.append(_path(points, colour=_DIAGRAM_COLOURS[index], width=2.2))
            ratio = (root / roots[0]) ** 2
            body.append(_text(292, y0 + 4, f'f{index + 1}' + ('' if index == 0 else f' = {ratio:.2f} f1'), size=11,
                              colour=_DIAGRAM_COLOURS[index], anchor='start'))
        body.append(_text(_W / 2, _H - 4, 'clamped beam: the lowest three modes', size=10, colour='var(--ink-3)'))
    else:
        for index, (m, n) in enumerate(((1, 1), (2, 1), (2, 2))):
            x0, y0, size = 18 + index * 116, 40, 96
            cells = 8
            for i in range(cells):
                for j in range(cells):
                    value = math.sin(math.pi * m * (i + 0.5) / cells) * math.sin(math.pi * n * (j + 0.5) / cells)
                    body.append(_rect(x0 + i * size / cells, y0 + j * size / cells, size / cells + 0.2,
                                      size / cells + 0.2, fill='var(--dg-1)' if value > 0 else 'var(--dg-2)',
                                      stroke='none', opacity=round(0.12 + 0.6 * abs(value), 3)))
            body.append(_rect(x0, y0, size, size, fill='none', stroke='var(--ink-2)', stroke_width=1.4))
            for k in range(1, m):
                body.append(_line(x0 + size * k / m, y0, x0 + size * k / m, y0 + size, 'var(--ink)', 1.2, '4 3'))
            for k in range(1, n):
                body.append(_line(x0, y0 + size * k / n, x0 + size, y0 + size * k / n, 'var(--ink)', 1.2, '4 3'))
            ratio = math.sqrt((m * m + n * n) / 2.0)
            body.append(_text(x0 + size / 2, y0 + size + 18, f'f{index + 1}' + ('' if index == 0
                                                                                 else f' = {ratio:.2f} f1'), size=11))
        body.append(_text(_W / 2, 22, 'up and down in opposite colours; dashed: lines at rest', size=10,
                          colour='var(--ink-2)'))
        body.append(_text(_W / 2, _H - 4, 'square drum: the lowest modes', size=10, colour='var(--ink-3)'))
    return _svg(body)


@diagram('frequency_sweep', 'A frequency sweep: one complex solve per frequency of the study, tracing the response '
                            'through a resonance (dots: the frequencies; the context\'s frequencies when known).')
def _frequency_sweep(params, context):
    _known(params, (), 'frequency_sweep')
    count = _count(context, 'frequencies') or 25   # the context's number of frequency points
    gx, gy, gw, gh = 44, 22, 290, 150
    body = [_line(gx, gy + gh, gx + gw, gy + gh, 'var(--ink-2)'), _line(gx, gy, gx, gy + gh, 'var(--ink-2)')]

    def response(t):   # one damped resonance at t = 0.55 of the band (quality factor about 12)
        ratio = t / 0.55
        return 1.0 / math.sqrt((1.0 - ratio * ratio) ** 2 + (ratio / 12.0) ** 2)

    peak = response(0.55)
    curve = [(gx + gw * k / 200, gy + gh - (gh - 8) * response(max(k / 200, 1e-3)) / peak) for k in range(201)]
    body.append(_path(curve, colour='var(--accent)', width=1.6))
    dots = min(count, 60)
    for k in range(dots):
        t = (k + 0.5) / dots
        body.append(_circle(gx + gw * t, gy + gh - (gh - 8) * response(t) / peak, 2.4, fill='var(--dg-1)'))
    body.append(_text(gx + gw, gy + gh + 14, 'frequency f', size=10, colour='var(--ink-2)', anchor='end'))
    body.append(_text(gx - 6, gy + 10, '|u|', size=11, anchor='end', italic=True))
    label = f'{count} frequencies' + ('' if dots == count else f' ({dots} drawn)')
    body.append(_text(gx + 6, gy + gh + 30, f'{label}: one complex solve each', size=10, colour='var(--dg-1)',
                      anchor='start'))
    return _svg(body)


# ---- membrane ----

@diagram('membrane_drum', 'A tensioned membrane: a film held at its edges, pulled flat by its tension and pushed by a '
                          'pressure (bending=1: a plate that also resists bending; line=1: a strip, drawn in '
                          'section).')
def _membrane_drum(params, context):
    _known(params, ('bending', 'line'), 'membrane_drum')
    bending, line = _flag(params, 'bending'), _flag(params, 'line')
    body = []
    left, right, y0 = 50, 310, 110
    for x in (left, right):   # the clamped edges
        body.append(_rect(x - 14 if x == left else x, y0 - 30, 14, 60, fill='var(--ink-3)', stroke='none'))
    points = [(left + (right - left) * k / 60, y0 + 42 * math.sin(math.pi * k / 60)) for k in range(61)]
    body.append(_path(points, colour='var(--accent)', width=3.0 if bending else 2.0))
    body.append(_line(left, y0, right, y0, 'var(--rule)', 1.0, dash='3 3'))
    for k in range(1, 8):   # the pressure
        x = left + (right - left) * k / 8
        body.append(_arrow(x, y0 - 62, x, y0 - 22, colour='var(--dg-1)', width=1.3, head=5))
    body.append(_text((left + right) / 2, y0 - 70, 'pressure p', size=11, colour='var(--dg-1)'))
    # the tension pulls the film towards each support, along the film (arrows set just above it)
    slope = 42 * math.pi / (right - left)
    tx, ty = 1 / math.hypot(1, slope), slope / math.hypot(1, slope)
    for sign, end in ((1, left), (-1, right)):
        start = (end + sign * 46 * tx + 8 * ty * sign, y0 + 46 * ty - 8 * tx)
        tip = (end + sign * 10 * tx + 8 * ty * sign, y0 + 10 * ty - 8 * tx)
        body.append(_arrow(*start, *tip, colour='var(--dg-2)', width=1.8))
    body.append(_text(left - 7, y0 + 46, 'tension T', size=10, colour='var(--dg-2)'))
    body.append(_text((left + right) / 2, y0 + 60, 'deflection w, mass ρ_{s} per area', size=10,
                      colour='var(--accent)'))
    if bending:
        body.append(_text((left + right) / 2, y0 + 76, 'plate: bending stiffness D resists curving', size=10,
                          colour='var(--ink-2)'))
    body.append(_text(_W / 2, _H - 4, 'a strip, in section' if line else 'section through the film', size=10,
                      colour='var(--ink-3)'))
    return _svg(body)
