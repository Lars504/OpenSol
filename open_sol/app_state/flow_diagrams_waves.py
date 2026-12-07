"""Solve flow teaching pictures: waves family (registered in app_state.flow_diagrams; its docstring is the
contract)."""
# Yee and velocity-stress cells, leap-frog time line, absorbing layer, running Fourier sums, dispersive poles,
# axisymmetric half-plane, Nedelec edges, guided mode profiles, EME sections, sphere multipole shells and nonlinear
# harmonic channels; the specs name them in physics.em / em3d / eme / nlfd / acoustics (keep both in step).
import math
from html import escape

from .flow_diagrams import diagram

W, H = 360, 220
_FONT = 'system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif'
_E_COLOUR, _H_COLOUR, _THIRD_COLOUR, _FOURTH_COLOUR = 'var(--dg-1)', 'var(--dg-2)', 'var(--dg-3)', 'var(--dg-4)'


# ---- helpers ---------------------------------------------------------------------------------------------------------

def _svg(body, height=H) -> str:
    return (f'<svg viewBox="0 0 {W} {int(height)}" xmlns="http://www.w3.org/2000/svg" font-family="{_FONT}" '
            f'font-size="11">{"".join(body)}</svg>')


def _text(x, y, content, size=11, fill='var(--ink-2)', anchor='start', weight='normal') -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{max(size, 10)}" fill="{fill}" text-anchor="{anchor}"'
            + (f' font-weight="{weight}"' if weight != 'normal' else '') + f'>{escape(content)}</text>')


def _symbol(x, y, main, sub='', sup='', size=12, fill='var(--ink)', anchor='middle') -> str:
    """A field symbol with a subscript / superscript (each at least 10 units)."""
    parts = [escape(main)]
    if sub:
        parts.append(f'<tspan dy="3" font-size="10">{escape(sub)}</tspan>')
    if sup:
        parts.append(f'<tspan dy="{-8 if sub else -5}" font-size="10">{escape(sup)}</tspan>')
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-style="italic">{"".join(parts)}</text>')


def _line(x1, y1, x2, y2, stroke='var(--rule)', width=1.0, dash='') -> str:
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{width}"' + (f' stroke-dasharray="{dash}"' if dash else '') + '/>')


def _rect(x, y, w, h, fill='none', stroke='var(--rule)', width=1.0, rx=0.0, opacity=1.0) -> str:
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}"' + (f' rx="{rx}"' if rx else '')
            + (f' fill-opacity="{opacity:.2f}"' if opacity < 1.0 else '') + '/>')


def _circle(x, y, r, fill='none', stroke='none', width=1.0) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'


def _path(d, stroke='var(--ink-2)', width=1.5, fill='none', dash='') -> str:
    return (f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round"'
            + (f' stroke-dasharray="{dash}"' if dash else '') + '/>')


def _arrow(x1, y1, x2, y2, colour='var(--ink-2)', width=1.6, head=5.0) -> str:
    """A straight arrow from (x1, y1) to (x2, y2) with a filled head (no markers: no ids on the page)."""
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        raise ValueError('flow diagram arrow of zero length')
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    bx, by = x2 - head * ux, y2 - head * uy
    px, py = -uy * head * 0.55, ux * head * 0.55
    return (_line(x1, y1, bx, by, colour, width)
            + f'<polygon points="{x2:.1f},{y2:.1f} {bx + px:.1f},{by + py:.1f} {bx - px:.1f},{by - py:.1f}" '
              f'fill="{colour}"/>')


def _polyline(points, stroke='var(--ink-2)', width=1.5, dash='') -> str:
    return _path('M ' + ' L '.join(f'{x:.1f} {y:.1f}' for x, y in points), stroke, width, dash=dash)


def _check_keys(name, params, allowed):
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ValueError(f"flow diagram '{name}': unknown parameter(s) {', '.join(unknown)} "
                         f"(allowed: {', '.join(allowed) or 'none'})")


def _int(name, params, key, default, low, high):
    """Integer parameter `key` in [low, high] (default when absent); ValueError otherwise."""
    if key not in params:
        return default
    try:
        value = int(params[key])
    except ValueError:
        raise ValueError(f"flow diagram '{name}': {key}={params[key]!r} is no integer") from None
    if not low <= value <= high:
        raise ValueError(f"flow diagram '{name}': {key}={value} outside {low} .. {high}")
    return value


def _positive(name, params, key):
    """Positive finite float parameter `key`, None when absent; ValueError otherwise."""
    if key not in params:
        return None
    try:
        value = float(params[key])
    except ValueError:
        raise ValueError(f"flow diagram '{name}': {key}={params[key]!r} is no number") from None
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"flow diagram '{name}': {key}={value} must be positive")
    return value


def _choice(name, params, key, choices):
    value = params.get(key, choices[0])
    if value not in choices:
        raise ValueError(f"flow diagram '{name}': {key}={value!r}, expected one of {', '.join(choices)}")
    return value


def _length_text(metres) -> str:
    for unit, scale in (('km', 1e3), ('m', 1.0), ('mm', 1e-3), ('um', 1e-6), ('nm', 1e-9), ('pm', 1e-12)):
        if abs(metres) >= scale:
            return f'{metres / scale:.3g} {unit}'
    return f'{metres:.3g} m'


def _time_text(seconds) -> str:
    for unit, scale in (('s', 1.0), ('ms', 1e-3), ('us', 1e-6), ('ns', 1e-9), ('ps', 1e-12), ('fs', 1e-15),
                        ('as', 1e-18)):
        if abs(seconds) >= scale:
            return f'{seconds / scale:.3g} {unit}'
    return f'{seconds:.3g} s'


def _grid_caption(context, what='cell') -> str:
    """'one of your 200 x 100 cells of 10 nm' from the context (generic without it)."""
    counts = [context.get(key) for key in ('nx', 'ny', 'nz') if context.get(key)]
    sizes = [context.get(key) for key in ('dx', 'dy', 'dz') if context.get(key)]
    if not counts:
        return f'one {what} of the grid'
    text = f"one of your {' x '.join(f'{int(count):,}' for count in counts)} cells"
    if sizes:
        size = min(float(value) for value in sizes)
        text += f' (smallest {_length_text(size)})'
    return text


# ---- Yee cell and velocity-stress cell -------------------------------------------------------------------------------

def _cell_grid(x0, y0, size, count=2):
    body = [_rect(x0, y0, size * count, size * count, 'var(--panel-2)', 'var(--ink-3)', 1.2)]
    for k in range(1, count):
        body.append(_line(x0 + k * size, y0, x0 + k * size, y0 + count * size, 'var(--ink-3)', 1.0))
        body.append(_line(x0, y0 + k * size, x0 + count * size, y0 + k * size, 'var(--ink-3)', 1.0))
    return body


def _yee_2d(pol, stepped, context):
    x0, y0, size = 22, 30, 72
    body = _cell_grid(x0, y0, size)
    centre_colour, face_colour = (_E_COLOUR, _H_COLOUR) if pol == 'ez' else (_H_COLOUR, _E_COLOUR)
    centre, face = ('E', 'H') if pol == 'ez' else ('H', 'E')
    for i in range(2):
        for j in range(2):
            cx, cy = x0 + (i + 0.5) * size, y0 + (j + 0.5) * size
            body.append(_circle(cx, cy, 5, centre_colour))
            body.append(_symbol(cx + 13, cy - 7, centre, 'z', fill=centre_colour))
    for i in range(3):   # x components on the horizontal edges, y components on the vertical edges
        for j in range(2):
            fx, fy = x0 + (j + 0.5) * size, y0 + i * size
            body.append(_arrow(fx - 13, fy, fx + 13, fy, face_colour, 2.0))
            gx, gy = x0 + i * size, y0 + (j + 0.5) * size
            body.append(_arrow(gx, gy + 13, gx, gy - 13, face_colour, 2.0))
    body.append(_symbol(x0 + 0.5 * size, y0 - 7, face, 'x', fill=face_colour))
    body.append(_symbol(x0 - 12, y0 + 0.5 * size + 4, face, 'y', fill=face_colour))
    lx = 190
    body += [_circle(lx + 5, 48, 5, centre_colour),
             _text(lx + 16, 52, f'{centre}z at the cell centres', 11, 'var(--ink)'),
             _arrow(lx - 2, 74, lx + 14, 74, face_colour, 2.0),
             _text(lx + 20, 78, f'{face}x, {face}y on the cell faces', 11, 'var(--ink)'),
             _text(22, 205, _grid_caption(context), 11, 'var(--ink-3)')]
    if stepped:   # FDTD: both fields are stepped in time
        body += [_text(lx, 104, 'Each value is updated from its', 11),
                 _text(lx, 118, 'nearest neighbours of the other', 11),
                 _text(lx, 132, 'field, half a cell away.', 11),
                 _text(lx, 156, 'E is updated at whole steps,', 11),
                 _text(lx, 170, 'H half a step later.', 11)]
    else:         # FDFD: the centre field is the unknown, the face field its differences
        body += [_text(lx, 104, f'{centre}z at the cell centres is', 11),
                 _text(lx, 118, 'the unknown, one per cell;', 11),
                 _text(lx, 142, f'{face} on the faces follows from', 11),
                 _text(lx, 156, f'the differences of {centre}z', 11),
                 _text(lx, 170, 'between neighbouring cells.', 11)]
    return _svg(body)


def _yee_3d(context):
    # oblique cube: front square, back square shifted up-right
    s, dx, dy, x0, y0 = 96, 40, -30, 40, 72
    front = [(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s)]
    back = [(x + dx, y + dy) for x, y in front]
    body = [_path('M ' + ' L '.join(f'{x} {y}' for x, y in (front[0], back[0], back[1], front[1])) + ' Z',
                  'var(--ink-3)', 1.0, 'var(--panel-2)'),
            _path('M ' + ' L '.join(f'{x} {y}' for x, y in (front[1], back[1], back[2], front[2])) + ' Z',
                  'var(--ink-3)', 1.0, 'var(--panel-2)'),
            _rect(x0, y0, s, s, 'var(--panel)', 'var(--ink-3)', 1.2)]
    body.append(_line(back[3][0], back[3][1], back[0][0], back[0][1], 'var(--ink-3)', 1.0, '3 3'))
    body.append(_line(back[3][0], back[3][1], back[2][0], back[2][1], 'var(--ink-3)', 1.0, '3 3'))
    body.append(_line(back[3][0], back[3][1], front[3][0], front[3][1], 'var(--ink-3)', 1.0, '3 3'))
    # E normal to the faces: front face (along -z, drawn toward the viewer), right face (x), top face (y)
    fcx, fcy = x0 + s / 2, y0 + s / 2
    body.append(_arrow(fcx + 12, fcy - 9, fcx - 12, fcy + 9, _E_COLOUR, 2.2))
    body.append(_symbol(fcx + 16, fcy - 12, 'E', 'z', fill=_E_COLOUR))
    rcx, rcy = x0 + s + dx / 2, y0 + s / 2 + dy / 2
    body.append(_arrow(rcx - 10, rcy, rcx + 16, rcy, _E_COLOUR, 2.2))
    body.append(_symbol(rcx + 24, rcy + 4, 'E', 'x', fill=_E_COLOUR))
    tcx, tcy = x0 + s / 2 + dx / 2, y0 + dy / 2
    body.append(_arrow(tcx, tcy + 9, tcx, tcy - 15, _E_COLOUR, 2.2))
    body.append(_symbol(tcx + 12, tcy - 10, 'E', 'y', fill=_E_COLOUR))
    # H along three edges
    body.append(_arrow(x0 + s * 0.3, y0 + s, x0 + s * 0.7, y0 + s, _H_COLOUR, 2.2))
    body.append(_symbol(x0 + s / 2, y0 + s + 15, 'H', 'x', fill=_H_COLOUR))
    body.append(_arrow(x0, y0 + s * 0.7, x0, y0 + s * 0.3, _H_COLOUR, 2.2))
    body.append(_symbol(x0 - 12, y0 + s / 2 + 4, 'H', 'y', fill=_H_COLOUR))
    ex, ey = front[1]
    body.append(_arrow(ex + dx * 0.25, ey + dy * 0.25, ex + dx * 0.75, ey + dy * 0.75, _H_COLOUR, 2.2))
    body.append(_symbol(ex + dx * 0.5 + 12, ey + dy * 0.5 + 4, 'H', 'z', fill=_H_COLOUR))
    lx = 212
    body += [_arrow(lx, 48, lx + 16, 48, _E_COLOUR, 2.0), _text(lx + 22, 52, 'E across the faces', 11, 'var(--ink)'),
             _arrow(lx, 70, lx + 16, 70, _H_COLOUR, 2.0), _text(lx + 22, 74, 'H along the edges', 11, 'var(--ink)'),
             _text(lx, 100, 'H circulates around', 11), _text(lx, 114, 'each E, and E around', 11),
             _text(lx, 128, 'each H: the two curl', 11), _text(lx, 142, 'equations as differences.', 11),
             _text(22, 205, _grid_caption(context), 11, 'var(--ink-3)')]
    return _svg(body)


@diagram('yee_cell', 'Yee cell: where the electric and magnetic field components sit (pol = ez, hz or 3d; time = '
                     'yes: both stepped in time (FDTD), no: the centre field is the unknown of a frequency-domain '
                     'solve)')
def yee_cell(params, context):
    _check_keys('yee_cell', params, ('pol', 'time'))
    pol = _choice('yee_cell', params, 'pol', ('ez', 'hz', '3d'))
    stepped = _choice('yee_cell', params, 'time', ('yes', 'no')) == 'yes'
    return _yee_3d(context) if pol == '3d' else _yee_2d(pol, stepped, context)


@diagram('velocity_stress_grid', 'Staggered elastic grid: normal stresses at the centres, velocities on the faces, '
                                 'shear stress at the corners')
def velocity_stress_grid(params, context):
    _check_keys('velocity_stress_grid', params, ())
    x0, y0, size = 22, 30, 72
    body = _cell_grid(x0, y0, size)
    for i in range(2):
        for j in range(2):
            cx, cy = x0 + (i + 0.5) * size, y0 + (j + 0.5) * size
            body.append(_circle(cx, cy, 5, _E_COLOUR))
    for i in range(3):
        for j in range(2):
            gx, gy = x0 + i * size, y0 + (j + 0.5) * size   # vertical faces: v_x
            body.append(_arrow(gx - 12, gy, gx + 12, gy, _H_COLOUR, 2.0))
            fx, fy = x0 + (j + 0.5) * size, y0 + i * size   # horizontal faces: v_y
            body.append(_arrow(fx, fy + 12, fx, fy - 12, _H_COLOUR, 2.0))
    for i in range(3):
        for j in range(3):
            body.append(_rect(x0 + i * size - 4, y0 + j * size - 4, 8, 8, _THIRD_COLOUR, 'none'))
    body.append(_symbol(x0 + 2 * size + 12, y0 + 0.5 * size - 12, 'v', 'x', fill=_H_COLOUR))
    body.append(_symbol(x0 + 0.5 * size + 12, y0 - 6, 'v', 'y', fill=_H_COLOUR))
    lx = 190
    body += [_circle(lx + 5, 46, 5, _E_COLOUR), _text(lx + 16, 50, 'σxx, σyy: cell centres', 11, 'var(--ink)'),
             _arrow(lx - 2, 68, lx + 14, 68, _H_COLOUR, 2.0),
             _text(lx + 20, 72, 'vx, vy: cell faces', 11, 'var(--ink)'),
             _rect(lx + 1, 86, 8, 8, _THIRD_COLOUR, 'none'), _text(lx + 16, 94, 'σxy: cell corners', 11, 'var(--ink)'),
             _text(lx, 120, 'Forces (stress differences)', 11), _text(lx, 134, 'move the velocities; velocity', 11),
             _text(lx, 148, 'differences change the stresses,', 11), _text(lx, 162, 'half a time step later.', 11),
             _text(22, 205, _grid_caption(context), 11, 'var(--ink-3)')]
    return _svg(body)


# ---- time line -------------------------------------------------------------------------------------------------------

@diagram('leapfrog', 'Leap-frog time line: one field at whole steps, the other at half steps (fields = em or elastic, '
                     'dt in seconds)')
def leapfrog(params, context):
    _check_keys('leapfrog', params, ('dt', 'fields'))
    fields = _choice('leapfrog', params, 'fields', ('em', 'elastic'))
    dt = _positive('leapfrog', params, 'dt') or (float(context['dt']) if context.get('dt') else None)
    whole, half = (('E', 'H') if fields == 'em' else ('σ', 'v'))
    top, bottom, x0, step = 70, 140, 40, 92
    body = [_line(20, top, 340, top, 'var(--ink-3)', 1.2), _line(20, bottom, 340, bottom, 'var(--ink-3)', 1.2),
            _text(14, 24, f'{whole} at whole steps', 11, 'var(--ink)'),
            _text(14, 188, f'{half} at half steps', 11, 'var(--ink)')]
    labels = ('n', 'n+1', 'n+2')
    for k, label in enumerate(labels):
        x = x0 + k * step + step / 2
        body += [_circle(x, top, 6, _E_COLOUR), _symbol(x, top - 10, whole, sup=label, fill=_E_COLOUR)]
    for k, label in enumerate(('n-1/2', 'n+1/2', 'n+3/2')):
        x = x0 + k * step
        body += [_circle(x, bottom, 6, _H_COLOUR), _symbol(x, bottom + 22, half, sup=label, fill=_H_COLOUR)]
    for k in range(3):   # half -> next whole, whole -> next half: the zig-zag of the updates
        xh, xw = x0 + k * step, x0 + k * step + step / 2
        body.append(_arrow(xh + 4, bottom - 6, xw - 4, top + 7, 'var(--ink-3)', 1.3))
        if k < 2:
            body.append(_arrow(xw + 4, top + 7, xw + step / 2 - 4, bottom - 6, 'var(--ink-3)', 1.3))
    caption = (f'one step Δt = {_time_text(dt)}: each field is updated from the other one'
               if dt else 'each field is updated from the other one, half a step earlier')
    body.append(_text(14, 210, caption, 11, 'var(--ink-3)'))
    return _svg(body)


# ---- absorbing layer -------------------------------------------------------------------------------------------------

@diagram('pml', 'Absorbing layer: the damping grows with the depth into the layer and the outgoing wave fades '
                'before the model edge (cells, order)')
def pml(params, context):
    _check_keys('pml', params, ('cells', 'order'))
    cells = _int('pml', params, 'cells', 0, 1, 10000)
    order = _int('pml', params, 'order', 3, 1, 8)
    shown = min(cells, 10) if cells else 8
    x_in, x_layer, x_end, base, top = 16, 176, 344, 150, 30
    width = (x_end - x_layer) / shown
    body = [_rect(x_layer, top, x_end - x_layer, base - top, 'var(--panel-2)', 'none'),
            _line(x_layer, top - 4, x_layer, base + 6, 'var(--ink-3)', 1.2, '4 3'),
            _line(x_end, top - 4, x_end, base + 6, 'var(--ink)', 2.0),
            _line(x_in, base, x_end, base, 'var(--ink-3)', 1.0),
            _text(x_in, 22, 'model', 11, 'var(--ink-2)'),
            _text(x_layer + 4, 22, 'absorbing layer', 11, 'var(--ink-2)'),
            _text(x_end - 2, 22, 'edge', 11, 'var(--ink-2)', 'end')]
    for k in range(shown):   # damping per cell, (depth)^order at the cell middle
        depth = (k + 0.5) / shown
        height = (base - top - 22) * depth ** order
        body.append(_rect(x_layer + k * width + 1.5, base - height, width - 3, height, _H_COLOUR, 'none'))
    # outgoing wave: unit amplitude in the model, decaying as exp(-integral of the damping) in the layer
    points, mid, amplitude = [], 82, 30.0
    strength = 9.0 * (order + 1)
    for i in range(0, 329):
        x = x_in + i
        if x > x_end:
            break
        depth = max(0.0, (x - x_layer) / (x_end - x_layer))
        envelope = math.exp(-strength * depth ** (order + 1) / (order + 1))
        points.append((x, mid - amplitude * envelope * math.sin(2 * math.pi * (x - x_in) / 52.0)))
    body.append(_polyline(points, _E_COLOUR, 1.8))
    body.append(_arrow(40, 128, 92, 128, 'var(--ink-3)', 1.3))
    body.append(_text(40, 142, 'outgoing', 10, 'var(--ink-3)'))
    caption = (f'{cells} cells; damping grows as (depth)^{order}' if cells else
               f'damping grows as (depth)^{order}')
    body += [_text(x_layer + 4, base + 22, 'damping per cell', 10, _H_COLOUR),
             _text(16, 192, caption + ',', 11, 'var(--ink-3)'),
             _text(16, 207, 'so the wave fades before it can reflect at the edge', 11, 'var(--ink-3)')]
    return _svg(body)


# ---- running Fourier transform ---------------------------------------------------------------------------------------

@diagram('dft_phasor', 'Running Fourier transform: each time step adds the field times a turning phase to the sum '
                       'of each frequency (count = frequencies)')
def dft_phasor(params, context):
    _check_keys('dft_phasor', params, ('count',))
    count = _int('dft_phasor', params, 'count', 0, 1, 100000)
    body = [_text(16, 20, 'field F at the steps', 11, 'var(--ink)'), _line(16, 88, 168, 88, 'var(--ink-3)', 1.0)]
    samples = 12
    for n in range(samples):
        x = 22 + n * 12.5
        value = math.cos(2 * math.pi * n / 8.0) * math.exp(-0.06 * n)
        body.append(_line(x, 88, x, 88 - 44 * value, _E_COLOUR, 2.2))
        body.append(_circle(x, 88 - 44 * value, 2.4, _E_COLOUR))
    body.append(_text(16, 148, 'times e^(-jωt_n) Δt, summed', 11, 'var(--ink-2)'))
    # phasor circle: the running sum walks by one rotated sample per step
    cx, cy, r = 268, 92, 62
    body += [_circle(cx, cy, r, 'none', 'var(--rule)', 1.2), _line(cx - r - 8, cy, cx + r + 8, cy, 'var(--rule)'),
             _line(cx, cy - r - 8, cx, cy + r + 8, 'var(--rule)'),
             _text(cx + r + 4, cy - 4, 'Re', 10, 'var(--ink-3)'), _text(cx + 4, cy - r - 2, 'Im', 10, 'var(--ink-3)')]
    x, y = cx - 44, cy
    for n in range(8):
        value = math.cos(2 * math.pi * n / 8.0) * math.exp(-0.06 * n)
        angle = -2 * math.pi * n / 8.0
        nx_, ny_ = x + 22.0 * value * math.cos(angle), y - 22.0 * value * math.sin(angle)
        if math.hypot(nx_ - x, ny_ - y) > 1.0:
            body.append(_arrow(x, y, nx_, ny_, _H_COLOUR, 1.6, 4.0))
        x, y = nx_, ny_
    body.append(_text(cx, cy + r + 20, 'the sum grows only at', 10, 'var(--ink-3)', 'middle'))
    body.append(_text(cx, cy + r + 32, 'the frequency ω', 10, 'var(--ink-3)', 'middle'))
    caption = (f'{count} frequencies, each with its own running sum' if count and count > 1 else
               'one running sum per frequency; no time series is stored')
    body.append(_text(16, 210, caption, 11, 'var(--ink-3)'))
    return _svg(body)


# ---- dispersive materials --------------------------------------------------------------------------------------------

@diagram('dispersion_poles', 'Permittivity against frequency of a Drude metal and a Lorentz resonance (drude, '
                             'lorentz = how many of each the model has)')
def dispersion_poles(params, context):
    _check_keys('dispersion_poles', params, ('drude', 'lorentz'))
    drude = _int('dispersion_poles', params, 'drude', 1, 0, 1000)
    lorentz = _int('dispersion_poles', params, 'lorentz', 1, 0, 1000)
    if not drude and not lorentz:
        drude = lorentz = 1   # generic: both kinds
    x0, x1, y_zero, scale = 40, 340, 104, 18.0
    body = [_line(x0, 24, x0, 180, 'var(--ink-3)', 1.0), _line(x0, y_zero, x1, y_zero, 'var(--ink-3)', 1.0),
            _text(x1, y_zero + 14, 'ω', 12, 'var(--ink-2)', 'end'), _text(x0 + 4, 22, 'Re ε', 11, 'var(--ink-2)')]

    def curve(function, colour):
        runs, points = [], []
        for i in range(601):
            w = 0.05 + 2.95 * i / 600
            value = function(w)
            if abs(value) <= 4.2:
                points.append((x0 + (x1 - x0) * i / 600, y_zero - scale * value))
            elif points:
                runs.append(points)
                points = []
        runs.append(points)
        return ''.join(_polyline(run, colour, 2.0) for run in runs if len(run) > 1)

    if drude:   # eps_inf - wp^2 / (w^2 - j g w), wp = 1.6, g = 0.1: the real part
        body.append(curve(lambda w: 1.0 - 1.6 ** 2 * w ** 2 / ((w ** 2) ** 2 + (0.1 * w) ** 2), _E_COLOUR))
        body.append(_line(x0 + (x1 - x0) * (1.6 - 0.05) / 2.95, y_zero - 3, x0 + (x1 - x0) * (1.6 - 0.05) / 2.95,
                          y_zero + 3, _E_COLOUR, 2.0))
        body.append(_text(x0 + (x1 - x0) * (1.6 - 0.05) / 2.95 + 4, y_zero - 6, 'ωp', 10, _E_COLOUR))
        body.append(_text(x0 + 6, 196, f'Drude ({drude}): negative below ωp, as in a metal', 11, _E_COLOUR))
    if lorentz:   # 1 + d w0^2 (w0^2 - w^2) / ((w0^2 - w^2)^2 + (g w)^2), w0 = 2.2, d = 0.8, g = 0.15
        body.append(curve(lambda w: 1.0 + 0.8 * 2.2 ** 2 * (2.2 ** 2 - w ** 2)
                          / ((2.2 ** 2 - w ** 2) ** 2 + (0.15 * w) ** 2), _H_COLOUR))
        body.append(_text(x0 + (x1 - x0) * (2.2 - 0.05) / 2.95 + 4, 36, 'ω0', 10, _H_COLOUR))
        body.append(_text(x0 + 6, 212 if drude else 196, f'Lorentz ({lorentz}): a resonance at ω0', 11,
                          _H_COLOUR))
    return _svg(body)


# ---- axisymmetric half-plane -----------------------------------------------------------------------------------------

@diagram('bor_half_plane', 'Body of revolution: the field around the axis is one Fourier order m, so only the (r, z) '
                           'half-plane is solved (m = the order)')
def bor_half_plane(params, context):
    _check_keys('bor_half_plane', params, ('m',))
    m = _int('bor_half_plane', params, 'm', -1, 0, 1000)
    ax, top, bottom = 110, 26, 170
    body = [_line(ax, top - 8, ax, bottom + 10, 'var(--ink-3)', 1.2, '6 4'),
            _text(ax - 4, top - 10, 'axis', 10, 'var(--ink-3)', 'end'),
            # the body: two ellipses joined (a disk seen at an angle)
            f'<ellipse cx="{ax}" cy="{top + 40}" rx="80" ry="18" fill="var(--panel-2)" stroke="var(--ink-3)"/>',
            f'<ellipse cx="{ax}" cy="{bottom - 40}" rx="80" ry="18" fill="none" stroke="var(--ink-3)" '
            'stroke-dasharray="3 3"/>',
            _line(ax - 80, top + 40, ax - 80, bottom - 40, 'var(--ink-3)'),
            _line(ax + 80, top + 40, ax + 80, bottom - 40, 'var(--ink-3)'),
            # the solved half-plane
            _rect(ax, top + 22, 96, bottom - top - 44, 'none', 'var(--accent)', 2.0),
            _text(ax + 48, top + 18, 'solved here', 11, 'var(--accent)', 'middle'),
            _arrow(ax, bottom + 2, ax + 96, bottom + 2, 'var(--ink-2)', 1.2), _text(ax + 100, bottom + 6, 'r', 11),
            _path(f'M {ax - 36} {top + 52} A 40 12 0 0 0 {ax + 30} {top + 54}', 'var(--ink-2)', 1.2),
            _text(ax - 46, top + 64, 'φ', 12, 'var(--ink-2)')]
    lx = 222
    lines = (['The model turns about', 'its axis, so every field', 'is a sum of terms', 'e^(-jmφ).', '',
              'Each order m is a 2D', 'problem on the (r, z)', 'half-plane.'])
    for k, line in enumerate(lines):
        body.append(_text(lx, 42 + 14 * k, line, 11, 'var(--ink)' if k < 4 else 'var(--ink-2)'))
    caption = (f"here m = {m}: the field repeats {'once' if m == 1 else f'{m} times'} around the axis"
               if m > 0 else
               'here m = 0: the field is the same all around' if m == 0 else
               'one order m at a time; the orders are added up')
    body.append(_text(16, 206, caption, 11, 'var(--ink-3)'))
    return _svg(body)


# ---- Nedelec edge elements -------------------------------------------------------------------------------------------

@diagram('nedelec_edge', 'Edge elements on a tetrahedron: the unknowns are the field along the edges (order 1) or '
                         'two per edge and two per face (order 2)')
def nedelec_edge(params, context):
    _check_keys('nedelec_edge', params, ('order',))
    order = _int('nedelec_edge', params, 'order', 1, 1, 2)
    a, b, c, d = (40, 168), (200, 176), (138, 34), (112, 120)   # d: the hidden corner behind the front face
    body = [_path(f'M {a[0]} {a[1]} L {b[0]} {b[1]} L {c[0]} {c[1]} Z', 'var(--ink-3)', 1.2, 'var(--panel-2)'),
            _line(a[0], a[1], d[0], d[1], 'var(--ink-3)', 1.0, '3 3'),
            _line(b[0], b[1], d[0], d[1], 'var(--ink-3)', 1.0, '3 3'),
            _line(c[0], c[1], d[0], d[1], 'var(--ink-3)', 1.0, '3 3')]
    edges = ((a, b), (b, c), (c, a), (a, d), (b, d), (c, d))
    for p, q in edges:
        fractions = (0.5,) if order == 1 else (0.32, 0.68)
        for f in fractions:
            mx, my = p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])
            length = math.hypot(q[0] - p[0], q[1] - p[1])
            ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
            body.append(_arrow(mx - 9 * ux, my - 9 * uy, mx + 9 * ux, my + 9 * uy, _E_COLOUR, 2.2))
    if order == 2:   # two face unknowns on the front face
        fx, fy = (a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3
        body.append(_arrow(fx - 10, fy + 4, fx + 10, fy + 4, _H_COLOUR, 2.2))
        body.append(_arrow(fx, fy + 12, fx, fy - 8, _H_COLOUR, 2.2))
    lx = 216
    lines = (['one number per edge: the', 'field along that edge', '', 'the field inside follows', 'from the six edges']
             if order == 1 else
             ['two numbers per edge', 'and two per face', '(quadratic inside)', '', '20 numbers per', 'tetrahedron'])
    body.append(_arrow(lx, 34, lx + 16, 34, _E_COLOUR, 2.0))
    body.append(_text(lx + 22, 38, 'edge unknown', 11, 'var(--ink)'))
    if order == 2:
        body.append(_arrow(lx, 54, lx + 16, 54, _H_COLOUR, 2.0))
        body.append(_text(lx + 22, 58, 'face unknown', 11, 'var(--ink)'))
    for k, line in enumerate(lines):
        body.append(_text(lx, 84 + 14 * k, line, 11))
    body.append(_text(16, 206, 'neighbours share the edge values: E along a face is continuous', 11,
                      'var(--ink-3)'))
    return _svg(body)


# ---- guided modes ----------------------------------------------------------------------------------------------------

@diagram('mode_profile', 'Guided modes of a cross-section: the field across the guide of the first modes (modes = '
                         'how many are kept)')
def mode_profile(params, context):
    _check_keys('mode_profile', params, ('modes',))
    modes = _int('mode_profile', params, 'modes', 0, 1, 100000)
    core_lo, core_hi, x0, x1, y0, y1 = 140, 220, 20, 340, 40, 160
    body = [_rect(x0, y0, x1 - x0, y1 - y0, 'var(--panel-2)', 'none'),
            _rect(core_lo, y0, core_hi - core_lo, y1 - y0, 'var(--accent)', 'none', opacity=0.16),
            _text(core_lo + 4, y0 - 6, 'core (high index)', 10, 'var(--ink-3)'),
            _text(x0, y0 - 6, 'cladding', 10, 'var(--ink-3)'),
            _line(x0, y1, x1, y1, 'var(--ink-3)', 1.0)]
    half = (core_hi - core_lo) / 2
    centre = (core_lo + core_hi) / 2
    shown = min(modes, 3) if modes else 3
    colours = (_E_COLOUR, _H_COLOUR, _THIRD_COLOUR)
    for k in range(shown):   # symmetric slab-like profiles: cos / sin inside, exponential tails outside
        points = []
        q, kappa = 0.78 * (k + 1) * math.pi / 2, 2.4 / (k + 1)   # inside: cos / sin; outside: a decaying tail
        for i in range(321):
            x = x0 + i
            s = (x - centre) / half
            inside = max(-1.0, min(1.0, s))
            value = math.cos(q * inside - k * math.pi / 2) * math.exp(-kappa * max(0.0, abs(s) - 1.0))
            points.append((x, (y0 + y1) / 2 - 42 * value))
        body.append(_polyline(points, colours[k], 2.0))
        body.append(_text(x1 - 4, 60 + 14 * k, f'mode {k + 1}', 10, colours[k], 'end'))
    caption = (f'{modes} modes kept, highest effective index first' if modes else
               'modes ranked by effective index, highest first')
    body += [_text(16, 182, 'Each mode keeps its shape along the guide and only', 11, 'var(--ink-2)'),
             _text(16, 196, 'changes phase, as e^(-jβz).', 11, 'var(--ink-2)'),
             _text(16, 212, caption, 11, 'var(--ink-3)')]
    return _svg(body)


# ---- eigenmode expansion ---------------------------------------------------------------------------------------------

@diagram('eme_sections', 'Eigenmode expansion: the device cut into sections of constant cross-section, modes '
                         'matched at each interface (modes = per section)')
def eme_sections(params, context):
    _check_keys('eme_sections', params, ('modes',))
    modes = _int('eme_sections', params, 'modes', 0, 1, 100000)
    widths = (16, 22, 30, 40, 52)
    x0, step, mid = 26, 62, 92
    body = [_rect(x0, mid - 62, step * len(widths), 124, 'var(--panel-2)', 'none')]
    for k, half in enumerate(widths):   # the staircase of a taper
        body.append(_rect(x0 + k * step, mid - half, step, 2 * half,
                          'var(--accent)', 'none', opacity=0.18))
        body.append(_text(x0 + k * step + step / 2, mid + 4, f'{k + 1}', 11, 'var(--ink-2)', 'middle'))
        if k:
            body.append(_line(x0 + k * step, mid - 68, x0 + k * step, mid + 68, 'var(--ink-3)', 1.2, '4 3'))
    for k in range(1, len(widths)):   # forward and backward amplitudes at the interfaces
        xi = x0 + k * step
        body.append(_arrow(xi - 18, mid - 46, xi - 2, mid - 46, _E_COLOUR, 1.8))
        body.append(_arrow(xi + 2, mid + 46, xi - 14, mid + 46, _H_COLOUR, 1.8))
    body += [_text(x0, 22, 'sections (same cross-section inside each)', 11, 'var(--ink)'),
             _text(x0, 176, 'forward a (top) and backward b (bottom) amplitudes;', 11, _E_COLOUR),
             _text(x0, 190, 'each interface: an S matrix, chained end to end', 11, 'var(--ink-2)'),
             _text(x0, 206, f'{modes} modes per section' if modes else 'a few modes per section', 11,
                   'var(--ink-3)')]
    return _svg(body)


# ---- sphere multipoles -----------------------------------------------------------------------------------------------

@diagram('multipoles', 'Sphere multipoles: concentric shells, one radial line of unknowns per multipole term (shells, '
                       'terms)')
def multipoles(params, context):
    _check_keys('multipoles', params, ('shells', 'terms'))
    shells = _int('multipoles', params, 'shells', 0, 1, 10 ** 8)
    terms = _int('multipoles', params, 'terms', 0, 1, 10 ** 6)
    cx, cy = 92, 104
    radii = (26, 44, 60, 74)
    body = []
    for k, r in enumerate(reversed(radii)):
        body.append(_circle(cx, cy, r, 'var(--accent)', 'var(--ink-3)', 1.0).replace(
            '/>', f' fill-opacity="{0.08 + 0.06 * k:.2f}"/>'))
    body.append(_circle(cx, cy, 90, 'none', 'var(--ink-3)', 1.0).replace('/>', ' stroke-dasharray="4 4"/>'))
    nodes = [0, 13, 26, 35, 44, 52, 60, 67, 74]
    body.append(_line(cx, cy, cx + 74, cy, _E_COLOUR, 1.6))
    for r in nodes:
        body.append(_circle(cx + r, cy, 3.2, _E_COLOUR))
    body.append(_arrow(cx + 62, cy - 62, cx + 84, cy - 84, _H_COLOUR, 1.8))
    body.append(_text(cx + 86, 24, 'outgoing wave', 10, _H_COLOUR))
    lx = 214
    lines = ['Every term (dipole,', 'quadrupole, ...) varies', 'only along the radius:', 'one line of unknowns,',
             'three entries per row.']
    for k, line in enumerate(lines):
        body.append(_text(lx, 40 + 14 * k, line, 11, 'var(--ink)'))
    body.append(_circle(lx + 4, 124, 3.2, _E_COLOUR))
    body.append(_text(lx + 12, 128, 'radial unknown', 11, 'var(--ink-2)'))
    counts = []
    if shells:
        counts.append(f'{shells:,} shells')
    if terms:
        counts.append(f'{terms:,} terms')
    caption = ', '.join(counts) + ': one small matrix per term' if counts else 'one small matrix per term'
    body.append(_text(16, 210, caption, 11, 'var(--ink-3)'))
    return _svg(body)


# ---- nonlinear channels ----------------------------------------------------------------------------------------------

@diagram('harmonic_channels', 'Nonlinear frequency channels: the inputs and the frequencies their products generate, '
                              'each solved as its own linear problem (count = channels)')
def harmonic_channels(params, context):
    _check_keys('harmonic_channels', params, ('count',))
    count = _int('harmonic_channels', params, 'count', 2, 1, 1000)
    shown = min(count, 5)
    x0, x1, base = 30, 340, 140
    body = [_arrow(x0, base, x1, base, 'var(--ink-3)', 1.2), _text(x1, base + 16, 'ω', 12, 'var(--ink-2)', 'end')]
    labels = ('ω1', 'ω2', 'ω3', 'ω4', 'ω5')
    for k in range(shown):
        x = x0 + 50 + 56 * k
        height = 86 / (1 + 1.6 * k)
        colour = _E_COLOUR if k == 0 else _H_COLOUR
        body.append(_line(x, base, x, base - height, colour, 6.0))
        body.append(_text(x, base + 16, labels[k] if count > 1 else 'ω', 11, colour, 'middle'))
        if k:
            body.append(_path(f'M {x0 + 50} {base - 92} Q {(x0 + 50 + x) / 2} {base - 118} {x} {base - height - 6}',
                              'var(--ink-3)', 1.0, dash='3 3'))
    body += [_text(x0, 22, 'input', 11, _E_COLOUR), _text(x0 + 44, 22, 'generated channels', 11, _H_COLOUR),
             _text(16, 186, 'Each channel is one linear problem at its frequency;', 11, 'var(--ink-2)'),
             _text(16, 202, f'{count} channel{"s" if count != 1 else ""}, coupled only through their sources', 11,
                   'var(--ink-3)')]
    return _svg(body)
