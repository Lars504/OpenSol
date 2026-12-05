"""Solve flow teaching pictures: general family (registered in app_state.flow_diagrams; its docstring is the
contract and lists the context keys): meshes and stencils (fv_stencil, fd_grid, fem_p1, fem_p2, fem_tet,
mesh_patch), matrices (sparsity, dense_vs_sparse, factorisation, nested_dissection), solvers (iteration, multigrid,
newton, eigen_spectrum) and time stepping (time_steps). Each picture draws a toy case and labels it with this
model's numbers from the context."""
import html
import math

from .flow_diagrams import diagram

INK, INK2, INK3, RULE, PANEL, PANEL2, ACCENT = (f'var(--{name})' for name in
                                                ('ink', 'ink-2', 'ink-3', 'rule', 'panel', 'panel-2', 'accent'))
DG1, DG2, DG3, DG4 = (f'var(--dg-{index})' for index in range(1, 5))
FONT = 11      # text size in viewBox units (>= 10: the contract)
SMALL = 10


# ---- SVG pieces -----------------------------------------------------------------------------------------------------

def _n(value) -> str:
    return f'{value:.1f}'.rstrip('0').rstrip('.')


def _svg(width, height, parts, label) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_n(width)} {_n(height)}" class="flow-diagram" '
            f'role="img" aria-label="{html.escape(label)}" font-size="{FONT}" fill="{INK2}">' + ''.join(parts)
            + '</svg>')


def _text(x, y, text, size=FONT, color=INK2, anchor='start', weight='', italic=False) -> str:
    extra = (f' font-weight="{weight}"' if weight else '') + (' font-style="italic"' if italic else '')
    return (f'<text x="{_n(x)}" y="{_n(y)}" font-size="{size}" fill="{color}" text-anchor="{anchor}"{extra}>'
            f'{html.escape(str(text))}</text>')


def _line(x1, y1, x2, y2, color=INK3, width=1.0, dash='') -> str:
    dashed = f' stroke-dasharray="{dash}"' if dash else ''
    return (f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" stroke="{color}" '
            f'stroke-width="{_n(width)}"{dashed}/>')


def _rect(x, y, width, height, fill='none', stroke='none', opacity=1.0, stroke_width=1.0, radius=0.0) -> str:
    alpha = f' fill-opacity="{_n(opacity)}"' if opacity < 1.0 else ''
    rounded = f' rx="{_n(radius)}"' if radius else ''
    return (f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(width)}" height="{_n(height)}" fill="{fill}"{alpha} '
            f'stroke="{stroke}" stroke-width="{_n(stroke_width)}"{rounded}/>')


def _circle(x, y, radius, fill=INK2, stroke='none', stroke_width=1.0) -> str:
    return (f'<circle cx="{_n(x)}" cy="{_n(y)}" r="{_n(radius)}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{_n(stroke_width)}"/>')


def _polygon(points, fill, opacity=1.0, stroke='none', stroke_width=1.0) -> str:
    alpha = f' fill-opacity="{_n(opacity)}"' if opacity < 1.0 else ''
    return (f'<polygon points="{" ".join(f"{_n(x)},{_n(y)}" for x, y in points)}" fill="{fill}"{alpha} '
            f'stroke="{stroke}" stroke-width="{_n(stroke_width)}" stroke-linejoin="round"/>')


def _polyline(points, color=DG1, width=1.6, dash='') -> str:
    dashed = f' stroke-dasharray="{dash}"' if dash else ''
    return (f'<polyline points="{" ".join(f"{_n(x)},{_n(y)}" for x, y in points)}" fill="none" stroke="{color}" '
            f'stroke-width="{_n(width)}" stroke-linejoin="round" stroke-linecap="round"{dashed}/>')


def _arrow(x1, y1, x2, y2, color=DG2, width=1.6, head=6.0) -> str:
    """A straight arrow from (x1, y1) to (x2, y2) with a filled head."""
    length = math.hypot(x2 - x1, y2 - y1) or 1.0
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    bx, by = x2 - ux * head, y2 - uy * head
    return (_line(x1, y1, bx, by, color, width)
            + _polygon(((x2, y2), (bx - uy * head * 0.5, by + ux * head * 0.5),
                        (bx + uy * head * 0.5, by - ux * head * 0.5)), color))


def _lines_of_text(x, y, lines, size=FONT, color=INK2, step=None, anchor='start') -> str:
    step = step or size + 4
    return ''.join(_text(x, y + index * step, line, size, color, anchor) for index, line in enumerate(lines) if line)


# ---- params and context ---------------------------------------------------------------------------------------------

def _params(name, params, allowed) -> dict:
    """params checked against allowed {key: (parser, default)}: an unknown key or a bad value raises ValueError."""
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ValueError(f"flow diagram '{name}': unknown parameter(s) {', '.join(unknown)} "
                         f"(it takes {', '.join(sorted(allowed)) or 'none'})")
    out = {}
    for key, (parser, default) in allowed.items():
        if key not in params:
            out[key] = default
            continue
        try:
            out[key] = parser(params[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"flow diagram '{name}': bad {key}={params[key]!r} ({exc})") from None
    return out


def _choice(*choices):
    def parse(value):
        if value not in choices:
            raise ValueError(f"one of {', '.join(choices)}")
        return value
    return parse


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise ValueError('a whole number above 0')
    return number


def _dimension(value):
    number = int(value)
    if number not in (1, 2, 3):
        raise ValueError('1, 2 or 3')
    return number


def _ctx_int(context, key):
    value = context.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return None
    return int(value)


def _ctx_float(context, key):
    value = context.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def _count(value) -> str:
    """'12,345', '1.2 million'."""
    if value >= 10_000_000:
        return f'{value / 1e6:.0f} million'
    if value >= 1_000_000:
        return f'{value / 1e6:.1f} million'
    return f'{int(value):,}'


def _length(metres) -> str:
    """'1.2 mm', '50 µm', '3 nm'."""
    for factor, unit in ((1.0, 'm'), (1e-2, 'cm'), (1e-3, 'mm'), (1e-6, 'µm'), (1e-9, 'nm'), (1e-12, 'pm')):
        if metres >= factor * 0.9999 or unit == 'pm':
            return f'{metres / factor:.3g} {unit}'
    return f'{metres:.3g} m'


def _seconds(value) -> str:
    for factor, unit in ((1.0, 's'), (1e-3, 'ms'), (1e-6, 'µs'), (1e-9, 'ns'), (1e-12, 'ps'), (1e-15, 'fs')):
        if value >= factor * 0.9999 or unit == 'fs':
            return f'{value / factor:.3g} {unit}'
    return f'{value:.3g} s'


def _bytes(value) -> str:
    for factor, unit in ((1024 ** 4, 'TiB'), (1024 ** 3, 'GiB'), (1024 ** 2, 'MiB'), (1024, 'KiB')):
        if value >= factor:
            return f'{value / factor:.3g} {unit}'
    return f'{int(value)} B'


def _dimension_of(context, given=None) -> int:
    if given is not None:
        return given
    value = _ctx_int(context, 'dimension')
    return value if value in (1, 2, 3) else 2


def _your_mesh(context) -> str:
    """'your mesh: 100 × 10 cells' / '12,345 triangles' from the context ('' when it has no mesh numbers)."""
    kind = context.get('mesh_kind')
    if kind == 'tensor':
        axes = [_ctx_int(context, key) for key in ('nx', 'ny', 'nz')[:_dimension_of(context)]]
        if all(axes):
            return 'your mesh: ' + ' × '.join(str(axis) for axis in axes) + ' cells'
    elements = _ctx_int(context, 'elements')
    if elements:
        noun = 'tetrahedra' if kind == 'tetrahedra' else 'triangles' if kind == 'triangles' else 'elements'
        return f'your mesh: {_count(elements)} {noun}'
    return ''


# ---- meshes and stencils --------------------------------------------------------------------------------------------

@diagram('fv_stencil', 'Cell-centred finite volumes on a small patch of the grid: one value per cell centre, the '
                       'flux through each face of a cell from its neighbours (5-point stencil in 2D, 7-point in 3D), '
                       "labelled with the model's cell counts and sizes (context nx ny nz dx dy dz). Params: "
                       'dim=1|2|3 (default: the model).')
def fv_stencil(params, context):
    p = _params('fv_stencil', params, {'dim': (_dimension, None)})
    dim = _dimension_of(context, p['dim'])
    size, x0, y0 = 40.0, 14.0, 30.0
    columns, rows = (5, 1) if dim == 1 else (5, 3)
    if dim == 1:
        y0 = 70.0
    ci, cj = 2, rows // 2
    parts = []
    for j in range(rows):
        for i in range(columns):
            neighbour = abs(i - ci) + abs(j - cj) == 1
            fill, opacity = (DG1, 0.28) if (i, j) == (ci, cj) else (DG1, 0.1) if neighbour else (PANEL2, 1.0)
            parts.append(_rect(x0 + i * size, y0 + j * size, size, size, fill, INK3, opacity, 0.8))
    for j in range(rows):
        for i in range(columns):
            parts.append(_circle(x0 + (i + 0.5) * size, y0 + (j + 0.5) * size, 2.6 if (i, j) == (ci, cj) else 2.0,
                                 INK if (i, j) == (ci, cj) else INK3))
    cx, cy = x0 + (ci + 0.5) * size, y0 + (cj + 0.5) * size
    faces = [(-1, 0), (1, 0)] + ([] if dim == 1 else [(0, -1), (0, 1)])
    for dx, dy in faces:   # the face fluxes: arrows across each face of the centre cell
        fx, fy = cx + dx * size * 0.5, cy + dy * size * 0.5
        parts.append(_arrow(fx - dx * 9 - dy * 0, fy - dy * 9, fx + dx * 9, fy + dy * 9, DG2, 1.8, 5.0))
    parts.append(_text(cx + 4, cy + 13, 'uᵢ', SMALL, INK, weight='600'))
    if dim == 3:   # front and back neighbours: drawn offset
        for offset in (-1, 1):
            ox, oy = offset * 13, -offset * 13
            parts.append(_rect(x0 + ci * size + ox + 6, y0 + cj * size + oy + 6, size - 12, size - 12, DG1, DG1, 0.08,
                               0.8))
    points = {1: 3, 2: 5, 3: 7}[dim]
    right = x0 + columns * size + 14
    lines = ['one value per cell', '(at its centre •)', '', 'flux through a face', '∝ (u_next − uᵢ) / Δx', '',
             f'{points} numbers per equation'] + (['(+ the cells in front', ' and behind)'] if dim == 3 else [])
    parts.append(_lines_of_text(right, 40, lines, SMALL))
    numbers = []
    mesh = _your_mesh(context)
    if mesh:
        numbers.append(mesh)
    sizes = [(axis, _ctx_float(context, f'd{axis}')) for axis in 'xyz'[:dim]]
    if all(value for _axis, value in sizes):
        numbers.append(', '.join(f'Δ{axis} = {_length(value)}' for axis, value in sizes))
    parts.append(_lines_of_text(x0, 178 if dim > 1 else 150, numbers, SMALL, INK))
    height = 196 if dim > 1 else 168
    return _svg(340, height, parts, f'finite-volume stencil, {points} points')


@diagram('fd_grid', 'Node-based finite differences: values on the grid nodes, a derivative from the differences of '
                    'neighbouring nodes (the 5-point cross in 2D), labelled with the grid spacing of the model '
                    '(context dx dy, nx ny). Params: dim=1|2 (default: the model, 3D drawn as 2D).')
def fd_grid(params, context):
    p = _params('fd_grid', params, {'dim': (_dimension, None)})
    dim = min(_dimension_of(context, p['dim']), 2)
    size, x0, y0 = 38.0, 22.0, 34.0
    columns, rows = 5, (1 if dim == 1 else 4)
    if dim == 1:
        y0 = 80.0
    parts = []
    for j in range(rows):
        parts.append(_line(x0, y0 + j * size, x0 + (columns - 1) * size, y0 + j * size, RULE, 1.2))
    for i in range(columns):
        if rows > 1:
            parts.append(_line(x0 + i * size, y0, x0 + i * size, y0 + (rows - 1) * size, RULE, 1.2))
    ci, cj = 2, (0 if dim == 1 else 1)
    cx, cy = x0 + ci * size, y0 + cj * size
    neighbours = [(-1, 0), (1, 0)] + ([] if dim == 1 else [(0, -1), (0, 1)])
    for dx, dy in neighbours:
        parts.append(_line(cx, cy, cx + dx * size, cy + dy * size, DG2, 2.4))
    for j in range(rows):
        for i in range(columns):
            centre = (i, j) == (ci, cj)
            near = (i - ci, j - cj) in neighbours
            parts.append(_circle(x0 + i * size, y0 + j * size, 4.0 if centre else 3.2 if near else 2.4,
                                 DG1 if centre else DG2 if near else INK3))
    parts.append(_text(cx + 6, cy - 6, 'uᵢ' if dim == 1 else 'uᵢ,ⱼ', SMALL, INK, weight='600'))
    parts.append(_text(cx + size + 4, cy + 14, 'uᵢ₊₁' if dim == 1 else 'uᵢ₊₁,ⱼ', SMALL, INK2))
    parts.append(_text(cx - size - 4, cy + 14, 'uᵢ₋₁' if dim == 1 else 'uᵢ₋₁,ⱼ', SMALL, INK2, anchor='end'))
    if dim == 2:
        parts.append(_text(cx + 6, cy - size + 14, 'uᵢ,ⱼ₊₁', SMALL, INK2))
    right = x0 + (columns - 1) * size + 26
    lines = ['values on the nodes', '', 'second derivative:', '(uᵢ₊₁ − 2uᵢ + uᵢ₋₁) / Δx²', '',
             f'{3 if dim == 1 else 5} numbers per equation']
    parts.append(_lines_of_text(right, 40, lines, SMALL))
    numbers = [_your_mesh(context)]
    spacing = _ctx_float(context, 'dx')
    if spacing:
        numbers.append(f'Δx = {_length(spacing)}')
    parts.append(_lines_of_text(x0 - 8, 178 if dim == 2 else 140, [', '.join(item for item in numbers if item)],
                                SMALL, INK))
    return _svg(340, 192 if dim == 2 else 156, parts, 'finite-difference grid')


# a small triangle patch: a hexagon of six triangles around node 0 and six more outside (unit coordinates)
_HEX = [(math.cos(math.pi / 3 * k), math.sin(math.pi / 3 * k)) for k in range(6)]
_OUTER = [(1.75 * math.cos(math.pi / 3 * (k + 0.5)), 1.75 * math.sin(math.pi / 3 * (k + 0.5))) for k in range(6)]


def _triangle_patch(cx, cy, scale, order):
    """Triangles of the patch, the support of node 0 shaded, nodes (P2: edge midpoints too)."""
    def point(p):
        return cx + scale * p[0], cy - scale * p[1]
    centre = (0.0, 0.0)
    inner = [(centre, _HEX[k], _HEX[(k + 1) % 6]) for k in range(6)]
    outer = [(_HEX[k], _OUTER[k], _HEX[(k + 1) % 6]) for k in range(6)]
    parts = []
    for tri in outer:
        parts.append(_polygon([point(p) for p in tri], PANEL2, 1.0, INK3, 0.9))
    for tri in inner:
        parts.append(_polygon([point(p) for p in tri], DG1, 0.22, INK3, 0.9))
    vertices = [centre] + _HEX + _OUTER
    if order == 2:
        edges = set()
        for tri in inner + outer:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                key = tuple(sorted((tri[a], tri[b])))
                edges.add(key)
        for a, b in sorted(edges):
            x, y = point(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
            parts.append(_circle(x, y, 2.6, PANEL, DG2, 1.4))
    for p in vertices:
        x, y = point(p)
        parts.append(_circle(x, y, 4.0 if p == centre else 2.8, DG1 if p == centre else INK2))
    x, y = point(centre)
    parts.append(_text(x + 6, y - 5, 'i', FONT, INK, weight='600', italic=True))
    return parts


def _hat_profile(x0, y0, width, height, order):
    """The basis function of node i along a line through it: a tent (P1) or the quadratic vertex function (P2)."""
    parts = [_line(x0, y0, x0 + width, y0, INK3, 1.0)]
    half = width / 2
    if order == 1:
        points = [(x0, y0), (x0 + half, y0 - height), (x0 + width, y0)]
    else:   # (1 - s)(1 - 2s) on each side, s = distance / half
        points = []
        for k in range(41):
            t = -1.0 + k / 20.0
            s = abs(t)
            points.append((x0 + half + t * half, y0 - height * (1 - s) * (1 - 2 * s)))
    parts.append(_polyline(points, DG1, 2.0))
    parts.append(_line(x0 + half, y0 + 3, x0 + half, y0 - height, INK3, 0.8, '2 2'))
    parts.append(_text(x0 + half, y0 + 13, 'node i', SMALL, INK2, 'middle'))
    parts.append(_text(x0 + half + 4, y0 - height + 2, '1', SMALL, INK2))
    parts.append(_text(x0, y0 + 24, 'next node', SMALL, INK3))
    parts.append(_text(x0 + width, y0 + 24, 'next node', SMALL, INK3, 'end'))
    return parts


def _fem_triangles(name, params, context, order):
    _params(name, params, {})
    parts = _triangle_patch(90, 80, 42, order)
    parts += _hat_profile(196, 88, 128, 50, order)
    parts.append(_text(260, 30, 'basis function φᵢ', SMALL, INK, 'middle', '600'))
    nodes = 'nodes: corners' if order == 1 else 'nodes: corners + edge middles'
    lines = [f"{nodes} ({3 if order == 1 else 6} per triangle)",
             'φᵢ = 1 at node i, 0 at every other node;',
             'the field is u = Σ uᵢ φᵢ (shaded: where φᵢ ≠ 0)']
    parts.append(_lines_of_text(16, 172, lines, SMALL))
    mesh = _your_mesh(context)
    nodes_count = _ctx_int(context, 'nodes')
    if mesh:
        parts.append(_text(16, 215, mesh + (f', {_count(nodes_count)} corner nodes' if nodes_count else ''), SMALL,
                           INK))
    return _svg(340, 220 if mesh else 206, parts, f'P{order} triangle elements and a basis function')


@diagram('fem_p1', 'A few triangles of an element mesh with their nodes (the corners: linear elements) and one basis '
                   "('hat') function: 1 at its node, 0 at the others, the field a sum of them; the model's element "
                   'count (context elements, nodes). No params.')
def fem_p1(params, context):
    return _fem_triangles('fem_p1', params, context, 1)


@diagram('fem_p2', 'As fem_p1 for quadratic elements: corner and edge-middle nodes, the quadratic basis function of a '
                   'corner. No params.')
def fem_p2(params, context):
    return _fem_triangles('fem_p2', params, context, 2)


@diagram('fem_tet', 'A tetrahedron of a 3D element mesh with its nodes: 4 corners (linear) or 4 corners and 6 edge '
                    'middles (quadratic), the hidden edge dashed; the model\'s element count. Params: order=1|2 '
                    '(default: context element_order, else 1).')
def fem_tet(params, context):
    p = _params('fem_tet', params, {'order': (_choice('1', '2'), None)})
    order = int(p['order'] or (context.get('element_order') if context.get('element_order') in (1, 2) else 1))
    a, b, c, d = (40.0, 150.0), (150.0, 172.0), (110.0, 26.0), (196.0, 128.0)
    parts = [_polygon((a, b, c), DG1, 0.16, 'none'), _polygon((b, d, c), DG1, 0.26, 'none')]
    for p1, p2, dashed in ((a, b, False), (b, c, False), (c, a, False), (b, d, False), (d, c, False), (a, d, True)):
        parts.append(_line(*p1, *p2, INK2, 1.4, '4 3' if dashed else ''))
    if order == 2:
        for p1, p2 in ((a, b), (b, c), (c, a), (b, d), (d, c), (a, d)):
            parts.append(_circle((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, 3.0, PANEL, DG2, 1.6))
    for point in (a, b, c, d):
        parts.append(_circle(*point, 4.2, DG1))
    nodes = 4 if order == 1 else 10
    lines = [f'{nodes} nodes per element', 'corners' + (' + edge middles' if order == 2 else ''), '',
             'inside, the field is a', 'mix of the node values:', 'u = Σ uᵢ φᵢ']
    parts.append(_lines_of_text(222, 46, lines, SMALL))
    mesh = _your_mesh(context)
    if mesh:
        parts.append(_text(16, 200, mesh, SMALL, INK))
    return _svg(340, 208 if mesh else 186, parts, f'tetrahedral element, {nodes} nodes')


@diagram('mesh_patch', "A corner of this model's mesh: on a grid the first cells with their real widths (the whole "
                       'absorbing / padding layer shaded, then cells of the region), on an element mesh a patch of triangles; with the cell or '
                       'element counts (context mesh_kind nx ny nz cells padding dx dy x_widths y_widths elements '
                       'nodes). No params.')
def mesh_patch(params, context):
    _params('mesh_patch', params, {})
    kind = context.get('mesh_kind', 'tensor')
    parts = []
    if kind == 'tensor':
        # the whole low-side layer (padding_<axis> cells, to scale) and up to 14 / 8 cells of the region after it
        pad_x, pad_y = int(context.get('padding_x') or 0), int(context.get('padding_y') or 0)
        x_all = [float(value) for value in context.get('x_widths') or ()]
        y_all = [float(value) for value in context.get('y_widths') or ()]
        if len(x_all) < pad_x or len(y_all) < pad_y:
            raise ValueError(f"flow diagram 'mesh_patch': {len(x_all)} x / {len(y_all)} y widths do not cover the "
                             f'{pad_x} / {pad_y} layer cells')
        x_widths = x_all[:pad_x + 14] if x_all else [1.0] * 12
        y_widths = y_all[:pad_y + 8] if y_all else [1.0] * 7
        if _dimension_of(context) == 1:
            y_widths = [max(x_widths[pad_x:] or x_widths) * 1.5]
            pad_y = 0
        scale = min(300.0 / sum(x_widths), 130.0 / sum(y_widths))
        xs = [16.0]
        for width in x_widths:
            xs.append(xs[-1] + width * scale)
        ys = [150.0]
        for width in y_widths:
            ys.append(ys[-1] - width * scale)
        # a tensor grid: every column shares its width, every row its height; fills first, then the grid lines
        parts.append(_rect(xs[pad_x], ys[-1], xs[-1] - xs[pad_x], ys[pad_y] - ys[-1], DG1, 'none', 0.06))
        if pad_x:
            parts.append(_rect(xs[0], ys[-1], xs[pad_x] - xs[0], ys[0] - ys[-1], DG4, 'none', 0.18))
        if pad_y:
            parts.append(_rect(xs[pad_x], ys[pad_y], xs[-1] - xs[pad_x], ys[0] - ys[pad_y], DG4, 'none', 0.18))

        def visible(edges, index, layer):   # inner layer lines closer than 2.5 px are left out (the band reads)
            return (index in (0, layer, len(edges) - 1) or index > layer
                    or abs(edges[1] - edges[0]) >= 2.5)
        for index, x in enumerate(xs):
            if visible(xs, index, pad_x):
                parts.append(_line(x, ys[0], x, ys[-1], INK3, 1.1 if index == pad_x and pad_x else 0.7))
        for index, y in enumerate(ys):
            if visible(ys, index, pad_y):
                parts.append(_line(xs[0], y, xs[-1], y, INK3, 1.1 if index == pad_y and pad_y else 0.7))
        layers = {axis: f'{count} cells = {_length(sum(widths[:count]))}'
                  for axis, count, widths in (('x', pad_x, x_widths), ('y', pad_y, y_widths)) if count}
        if layers:
            same = len(layers) == 2 and layers['x'] == layers['y']
            text = layers['x'] if same else ', '.join(f'{axis}: {value}' for axis, value in layers.items())
            parts.append(_text(xs[0] + 2, ys[-1] - 6, f'shaded: absorbing / padding layer, {text}', SMALL, INK3))
        caption = ('the corner of your grid' + (' with its whole layer' if layers else '')
                   + ', cells drawn to scale')
        parts.append(_text(16, 170, caption, SMALL, INK2))
    else:
        parts += _triangle_patch(100, 82, 44, 1)[: -2]
        parts.append(_text(16, 170, 'a patch of triangles (drawn as an example)', SMALL, INK2))
    numbers = []
    mesh = _your_mesh(context)
    if mesh:
        numbers.append(mesh)
    cells = _ctx_int(context, 'cells')
    if kind == 'tensor' and cells:
        numbers.append(f'{_count(cells)} cells with the padding')
    nodes = _ctx_int(context, 'nodes')
    if kind != 'tensor' and nodes:
        numbers.append(f'{_count(nodes)} corner nodes')
    parts.append(_text(16, 186, '; '.join(numbers), SMALL, INK))
    return _svg(340, 196, parts, 'a corner of the mesh')


# ---- matrices -------------------------------------------------------------------------------------------------------

def _grid_pattern(nx, ny, nz=1, stencil='5'):
    """Boolean nonzero pattern (list of sets) of a grid's matrix in natural order (x fastest): the 5 / 7-point
    neighbours, 9 / 27 with the diagonals, 'fem': a triangulated grid (7 per row)."""
    count = nx * ny * nz

    def index(i, j, k):
        return i + nx * (j + ny * k)
    offsets = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    if stencil == '5':
        offsets = offsets[:5]
    elif stencil in ('9', '27'):
        span = (-1, 0, 1)
        offsets = [(a, b, c) for a in span for b in span for c in (span if stencil == '27' else (0,))]
    elif stencil == 'fem':
        offsets = offsets[:5] + [(1, 1, 0), (-1, -1, 0)]
    rows = [set() for _ in range(count)]
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                for a, b, c in offsets:
                    if 0 <= i + a < nx and 0 <= j + b < ny and 0 <= k + c < nz:
                        rows[index(i, j, k)].add(index(i + a, j + b, k + c))
    return rows


def _pattern_svg(rows, x0, y0, size, fill=None, extra=None):
    """A matrix pattern drawn in a size x size square (extra: {(row, column): colour} drawn over it)."""
    count = len(rows)
    cell = size / count
    parts = [_rect(x0, y0, size, size, PANEL2, INK3, 1.0, 0.8)]
    for row, columns in enumerate(rows):
        for column in sorted(columns):
            colour = INK if row == column else (fill or DG1)
            parts.append(_rect(x0 + column * cell, y0 + row * cell, cell, cell, colour))
    for (row, column), colour in sorted((extra or {}).items()):
        parts.append(_rect(x0 + column * cell, y0 + row * cell, cell, cell, colour))
    return ''.join(parts)


@diagram('sparsity', "The nonzero pattern of the matrix of a tiny version of this model's mesh (its first few cells "
                     'in each direction, numbered row by row): mostly zeros, a few entries per row near the diagonal, '
                     'the bandwidth set by the row length; with the size of the full matrix (context nx ny nz, '
                     'unknowns or cells). Params: dim=1|2|3, stencil=3|5|7|9|27|fem (default: 3 / 5 / 7 by dim), '
                     'unknowns=<count of the full matrix>.')
def sparsity(params, context):
    p = _params('sparsity', params, {'dim': (_dimension, None), 'stencil': (_choice('3', '5', '7', '9', '27', 'fem'),
                                                                            None),
                                     'unknowns': (_positive_int, None)})
    dim = _dimension_of(context, p['dim'])
    element = {'triangles': 'fem', 'tetrahedra': '27'}.get(context.get('mesh_kind'))
    stencil = p['stencil'] or element or {1: '3', 2: '5', 3: '7'}[dim]
    if dim == 1:
        nx, ny, nz = min(_ctx_int(context, 'nx') or 16, 16), 1, 1
    elif dim == 2:
        nx, ny, nz = min(_ctx_int(context, 'nx') or 6, 6), min(_ctx_int(context, 'ny') or 4, 4), 1
    else:
        nx, ny, nz = (min(_ctx_int(context, key) or 3, 3) for key in ('nx', 'ny', 'nz'))
    rows = _grid_pattern(nx, ny, nz, {'3': '5', '27': '27'}.get(stencil, stencil))
    count = len(rows)
    parts = [_pattern_svg(rows, 14, 14, 168)]
    per_row = max(len(columns) for columns in rows)
    band = max(abs(row - column) for row, columns in enumerate(rows) for column in columns)
    patch = ' × '.join(str(axis) for axis in (nx, ny, nz)[:dim])
    lines = [f'the matrix of a {patch} patch:', f'{count} unknowns, {count} × {count}', '',
             f'≤ {per_row} entries in a row', '(one per neighbour,', ' plus the diagonal ■)', '',
             f'bandwidth {band}: one row of', 'the grid away']
    parts.append(_lines_of_text(196, 26, lines, SMALL))
    full = p['unknowns'] or _ctx_int(context, 'unknowns') or _ctx_int(context, 'cells')
    if full:
        nonzeros = full * per_row
        share = nonzeros / float(full) ** 2 * 100.0
        parts.append(_lines_of_text(196, 156, [f'your matrix: {_count(full)} rows,',
                                               f'≈ {_count(nonzeros)} entries ({share:.2g} % filled)'], SMALL, INK))
    return _svg(340, 196, parts, 'sparsity pattern of the matrix')


@diagram('dense_vs_sparse', 'Why only the nonzeros are stored: a full (dense) matrix of N rows needs N² numbers, the '
                            "sparse one a few per row; the two memory sizes for this model's unknowns (context "
                            'unknowns or cells). Params: per_row=<entries per row> (default 5), unknowns=<count>, '
                            'bytes=<per number, default 8>.')
def dense_vs_sparse(params, context):
    p = _params('dense_vs_sparse', params, {'per_row': (_positive_int, 5), 'unknowns': (_positive_int, None),
                                            'bytes': (_positive_int, 8)})
    rows = _grid_pattern(5, 4, 1, '5')
    parts = [_rect(14, 26, 100, 100, DG2, INK3, 0.35, 0.8), _text(64, 18, 'dense: every entry', SMALL, INK2, 'middle'),
             _pattern_svg(rows, 150, 26, 100), _text(200, 18, 'sparse: nonzeros only', SMALL, INK2, 'middle')]
    full = p['unknowns'] or _ctx_int(context, 'unknowns') or _ctx_int(context, 'cells')
    if full:
        dense = float(full) ** 2 * p['bytes']
        sparse = float(full) * p['per_row'] * (p['bytes'] + 4)   # the column index beside each value
        parts.append(_lines_of_text(14, 146, [f'N = {_count(full)} unknowns:', f'N² numbers: {_bytes(dense)}'],
                                    SMALL, INK))
        parts.append(_lines_of_text(150, 146, ['', f'{p["per_row"]}N numbers + indices: {_bytes(sparse)}'], SMALL,
                                    INK))
    else:
        parts.append(_lines_of_text(14, 146, ['N rows: N² numbers'], SMALL, INK))
        parts.append(_lines_of_text(150, 146, [f'about {p["per_row"]}N numbers'], SMALL, INK))
    return _svg(300, 176, parts, 'dense versus sparse matrix storage')


def _factor_patterns(rows):
    """(L rows, fill-in set) of the symbolic elimination of a symmetric pattern (natural order)."""
    count = len(rows)
    lower = [set(column for column in rows[row] if column <= row) for row in range(count)]
    filled = set()
    for pivot in range(count):
        below = sorted(row for row in range(pivot + 1, count) if pivot in lower[row])
        for a in below:
            for b in below:
                if b < a and b not in lower[a]:
                    lower[a].add(b)
                    filled.add((a, b))
    return lower, filled


@diagram('factorisation', 'A = L·U (or L·D·Lᵀ, L·Lᵀ, Q·R) on the matrix of a small grid: the triangular factors, '
                          'their original entries and the fill-in (entries that were zero in A and are not in the '
                          'factors), which makes the factors the largest object of a direct solve. Params: '
                          'kind=lu|ldlt|cholesky|qr (default lu).')
def factorisation(params, context):
    p = _params('factorisation', params, {'kind': (_choice('lu', 'ldlt', 'cholesky', 'qr'), 'lu')})
    kind = p['kind']
    rows = _grid_pattern(4, 3, 1, '5')
    count = len(rows)
    lower, filled = _factor_patterns(rows)
    upper = [set() for _ in range(count)]
    for row, columns in enumerate(lower):
        for column in columns:
            upper[column].add(row)
    size, top = 66.0, 34.0
    fill_colour = DG2

    def triangle(pattern, transpose_fill):
        extra = {}
        for a, b in filled:
            extra[(b, a) if transpose_fill else (a, b)] = fill_colour
        return pattern, extra
    pieces = [('A', rows, {})]
    if kind == 'lu':
        pieces += [('L', *triangle(lower, False)), ('U', *triangle(upper, True))]
    elif kind == 'ldlt':
        pieces += [('L', *triangle(lower, False)), ('D', [{row} for row in range(count)], {}),
                   ('Lᵀ', *triangle(upper, True))]
    elif kind == 'cholesky':
        pieces += [('L', *triangle(lower, False)), ('Lᵀ', *triangle(upper, True))]
    else:   # Q is dense, R the upper triangle with fill
        pieces += [('Q', [set(range(count)) for _ in range(count)], {}), ('R', *triangle(upper, True))]
    gap = 22.0
    width = len(pieces) * size + (len(pieces) - 1) * gap + 28
    parts = []
    x = 14.0
    for index, (name, pattern, extra) in enumerate(pieces):
        colour = DG3 if name == 'Q' else DG1
        parts.append(_pattern_svg(pattern, x, top, size, colour, extra))
        parts.append(_text(x + size / 2, top - 8, name, FONT, INK, 'middle', '600'))
        if index < len(pieces) - 1:
            parts.append(_text(x + size + gap / 2, top + size / 2 + 4, '=' if index == 0 else '·', 14, INK,
                               'middle'))
        x += size + gap
    parts.append(_rect(14, top + size + 16, 9, 9, DG2))
    parts.append(_text(28, top + size + 24, f'fill-in: {len(filled)} new entries (in each triangle) on this '
                                            f'4 × 3 grid', SMALL, INK2))
    parts.append(_text(14, top + size + 40, 'it grows faster than the grid: the factors are the big array', SMALL,
                       INK3))
    return _svg(max(width, 300), top + size + 50, parts, f'{kind} factorisation with fill-in')


@diagram('nested_dissection', 'Nested dissection on a 7 × 7 grid: cut it in two by a line of nodes, cut each half '
                              'again, number the pieces first and the cuts last; the matrix in that order keeps its '
                              'blocks apart, so the factors fill in less. No params.')
def nested_dissection(params, context):
    _params('nested_dissection', params, {})
    n = 7
    level = {}
    for j in range(n):
        for i in range(n):
            level[(i, j)] = 0 if i == 3 else 1 if j == 3 else 2
    # order: the four 3 x 3 pieces, then the two half cuts, then the middle cut
    pieces = []
    for xs in (range(0, 3), range(4, 7)):
        for ys in (range(0, 3), range(4, 7)):
            pieces.append([(i, j) for j in ys for i in xs])
    halves = [[(i, 3) for i in range(0, 3)], [(i, 3) for i in range(4, 7)]]
    middle = [(3, j) for j in range(n)]
    order = [node for group in pieces + halves + [middle] for node in group]
    number = {node: index for index, node in enumerate(order)}
    colours = {0: DG2, 1: DG3, 2: DG1}
    size, x0, y0 = 20.0, 16.0, 22.0
    parts = []
    for j in range(n):
        for i in range(n):
            parts.append(_rect(x0 + i * size + 1, y0 + j * size + 1, size - 2, size - 2, colours[level[(i, j)]], 'none',
                               0.35 if level[(i, j)] == 2 else 0.6, radius=2))
            parts.append(_text(x0 + (i + 0.5) * size, y0 + (j + 0.5) * size + 3.5, number[(i, j)] + 1, SMALL,
                               INK, 'middle'))
    rows = [set() for _ in order]
    for (i, j), row in number.items():
        for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            if (i + a, j + b) in number:
                rows[row].add(number[(i + a, j + b)])
    parts.append(_pattern_svg(rows, 182, 22, 140))
    parts.append(_text(x0, 178, 'numbered: the pieces (blue) first,', SMALL, INK2))
    parts.append(_text(x0, 192, 'then the cuts (green), the first cut last', SMALL, INK2))
    parts.append(_text(252, 178, 'the matrix in', SMALL, INK2, 'middle'))
    parts.append(_text(252, 192, 'that order', SMALL, INK2, 'middle'))
    return _svg(340, 200, parts, 'nested dissection ordering')


# ---- solvers --------------------------------------------------------------------------------------------------------

def _measured_rounds(context):
    """Rounds per solve of the last run (context measured_iterations over measured_solves, else estimated_solves);
    None without a measured count."""
    iterations = _ctx_float(context, 'measured_iterations')
    solves = _ctx_float(context, 'measured_solves') or _ctx_float(context, 'estimated_solves') or 1.0
    if not iterations or iterations <= 0:
        return None
    return max(1, min(int(round(iterations / solves)), 5000))


_TYPICAL_RATES = {'cg': 0.62, 'jacobi': 0.93, 'multigrid': 0.12, 'gmres': 0.55, 'anderson': 0.45,
                  'fixed_point': 0.7}


def _typical_residuals(method, tolerance):
    if method == 'newton':
        values, value = [1.0], 0.3
        while value > tolerance * 1e-2 and len(values) < 8:
            values.append(value)
            value = value * value * 3.0
        values.append(max(value, 1e-16))
        return values
    rate = _TYPICAL_RATES[method]
    values, value, k = [1.0], 1.0, 0
    while value > tolerance and k < 200:
        k += 1
        wobble = 1.0 + 0.25 * math.sin(1.7 * k)   # deterministic, CG-like unevenness
        value *= rate ** wobble
        values.append(value)
    return values


@diagram('iteration', "How an iteration converges: the remaining error (residual, relative) after each round on a "
                      'log axis down to the tolerance; the measured rounds of the last run when the context has them '
                      "(residuals), else a typical curve of the method, labelled 'typical'. Params: "
                      'method=cg|jacobi|multigrid|gmres|newton|anderson|fixed_point (default cg), tol=<tolerance> '
                      '(default context tolerance, else 1e-8).')
def iteration(params, context):
    p = _params('iteration', params, {'method': (_choice('cg', 'jacobi', 'multigrid', 'gmres', 'newton', 'anderson',
                                                         'fixed_point'), 'cg'), 'tol': (float, None)})
    tolerance = p['tol'] or _ctx_float(context, 'tolerance') or 1e-8
    if not 0.0 < tolerance < 1.0:
        raise ValueError(f"flow diagram 'iteration': tol must be between 0 and 1, got {tolerance}")
    measured = [float(value) for value in context.get('residuals') or () if isinstance(value, (int, float))
                and value > 0 and math.isfinite(value)]
    rounds_run = _measured_rounds(context) if not measured else None
    if measured:
        values = measured
    elif rounds_run:   # the measured number of rounds, the shape of the method's curve
        typical = _typical_residuals(p['method'], tolerance)
        scale = (len(typical) - 1) / rounds_run
        values = [typical[min(int(round(k * scale)), len(typical) - 1)] for k in range(rounds_run + 1)]
        values[-1] = min(values[-1], tolerance * 0.9)
    else:
        values = _typical_residuals(p['method'], tolerance)
    x0, y0, width, height = 46.0, 16.0, 270.0, 132.0
    low = min(min(values), tolerance) * 0.5
    top_decade, low_decade = math.ceil(math.log10(max(values))), math.floor(math.log10(low))
    span = max(top_decade - low_decade, 1)

    def y_of(value):
        return y0 + (top_decade - math.log10(value)) / span * height

    def x_of(index):
        return x0 + index / max(len(values) - 1, 1) * width
    parts = [_line(x0, y0, x0, y0 + height, INK3), _line(x0, y0 + height, x0 + width, y0 + height, INK3)]
    step = max(1, span // 5)
    for decade in range(low_decade, top_decade + 1, step):
        y = y_of(10.0 ** decade)
        parts.append(_line(x0 - 3, y, x0 + width, y, RULE, 0.8))
        parts.append(_text(x0 - 5, y + 3.5, f'1e{decade}' if decade else '1', SMALL, INK3, 'end'))
    y_tol = y_of(tolerance)
    parts.append(_line(x0, y_tol, x0 + width, y_tol, DG2, 1.2, '5 3'))
    parts.append(_text(x0 + 6, y_tol - 4, f'tolerance {tolerance:.0e}', SMALL, DG2))
    parts.append(_polyline([(x_of(index), y_of(value)) for index, value in enumerate(values)], DG1, 1.8))
    if len(values) <= 30:
        for index, value in enumerate(values):
            parts.append(_circle(x_of(index), y_of(value), 2.2, DG1))
    rounds = len(values) - 1
    if rounds_run:
        label, corner = f'round ({_count(rounds_run)} per solve in your last run)', 'rounds measured, shape typical'
    else:
        label = f'round (here {rounds})'
        corner = 'measured in your last run' if measured else 'typical curve'
    parts.append(_text(x0 + width / 2, y0 + height + 16, label, SMALL, INK2, 'middle'))
    parts.append(_text(x0 + width, y0 + 10, corner, SMALL, INK if measured or rounds_run else INK3, 'end', '600'))
    parts.append(f'<text x="12" y="{_n(y0 + height / 2)}" font-size="{SMALL}" fill="{INK2}" text-anchor="middle" '
                 f'transform="rotate(-90 12 {_n(y0 + height / 2)})">remaining error</text>')
    return _svg(330, 172, parts, f'convergence of {p["method"]}')


@diagram('multigrid', 'One multigrid V-cycle: smooth the error on the fine grid, move what is left to a coarser grid '
                      '(half the cells per direction), again down to a tiny grid solved exactly, then add the '
                      'corrections back on the way up. Params: levels=<2..6> (default 4).')
def multigrid(params, context):
    p = _params('multigrid', params, {'levels': (_positive_int, 4)})
    levels = p['levels']
    if not 2 <= levels <= 6:
        raise ValueError(f"flow diagram 'multigrid': levels must be 2 .. 6, got {levels}")
    x0, y0, width, depth = 92.0, 22.0, 220.0, 122.0
    step_y = depth / (levels - 1)
    parts = []
    for level in range(levels):   # a grid icon per level: 8, 4, 2, ... cells across
        y = y0 + level * step_y
        cells = max(8 >> level, 1)
        size = 30.0
        cell = size / cells
        gx, gy = 16.0, y - size / 2
        parts.append(_rect(gx, gy, size, size, DG1, INK3, 0.12, 0.8))
        for k in range(1, cells):
            parts.append(_line(gx + k * cell, gy, gx + k * cell, gy + size, INK3, 0.5))
            parts.append(_line(gx, gy + k * cell, gx + size, gy + k * cell, INK3, 0.5))
        parts.append(_text(54, y + 4, 'fine' if level == 0 else 'coarsest' if level == levels - 1 else '', SMALL,
                           INK3))
    half = width / 2
    points = [(x0 + half * level / (levels - 1), y0 + level * step_y) for level in range(levels)]
    points += [(x0 + half + half * level / (levels - 1), y0 + (levels - 1 - level) * step_y)
               for level in range(1, levels)]
    for index in range(len(points) - 1):
        (xa, ya), (xb, yb) = points[index], points[index + 1]
        parts.append(_arrow(xa, ya, xb, yb, DG2 if yb > ya else DG3, 1.6, 6.0))
    for index, (x, y) in enumerate(points):
        bottom = index == levels - 1
        parts.append(_circle(x, y, 5.5 if bottom else 4.0, DG4 if bottom else DG1))
    parts.append(_text(x0 + half, y0 + depth + 17, 'solve exactly (tiny grid)', SMALL, DG4, 'middle'))
    parts.append(_text(x0 - 6, y0 - 8, 'smooth, coarsen ↘', SMALL, DG2))
    parts.append(_text(x0 + width + 6, y0 - 8, '↗ correct, smooth', SMALL, DG3, 'end'))
    parts.append(_text(x0 + half, y0 + depth + 33, 'one round of the iteration (a V-cycle)', SMALL, INK, 'middle',
                       '600'))
    return _svg(340, 186, parts, 'multigrid V-cycle')


@diagram('newton', 'Newton iteration on one equation F(u) = 0: from a guess follow the tangent to zero, take that as '
                   'the next guess; close to the solution the error is squared each round. With many unknowns the '
                   "tangent is the matrix J and each round is one linear solve J δu = −F. Params: damped=yes|no "
                   '(default no: a damped round goes only part of the way).')
def newton(params, context):
    p = _params('newton', params, {'damped': (_choice('yes', 'no'), 'no')})
    x0, y0, width, height = 24.0, 14.0, 200.0, 130.0

    def f(u):   # F(u) = u^3 / 3 + u - 1.2 on u in [0, 2.4], root near 0.93
        return u ** 3 / 3.0 + u - 1.2

    def df(u):
        return u * u + 1.0

    def x_of(u):
        return x0 + u / 2.4 * width

    def y_of(value):   # F from -1.2 (u = 0) to 5.2 (u = 2.4) over the height
        return y0 + height * 0.81 - value / 5.3 * height * 0.81
    axis = y_of(0.0)
    parts = [_line(x0, axis, x0 + width, axis, INK3), _text(x0 + width + 2, axis + 4, 'u', SMALL, INK2, italic=True)]
    parts.append(_polyline([(x_of(u), y_of(f(u))) for u in (k * 0.04 for k in range(61))], INK2, 1.6))
    u = 2.3
    factor = 0.6 if p['damped'] == 'yes' else 1.0
    for index in range(3):
        nxt = u - factor * f(u) / df(u)
        parts.append(_line(x_of(u), axis, x_of(u), y_of(f(u)), INK3, 0.9, '2 2'))
        parts.append(_line(x_of(u), y_of(f(u)), x_of(u - f(u) / df(u)), axis, DG2, 1.5))
        parts.append(_circle(x_of(u), y_of(f(u)), 3.0, DG2))
        parts.append(_text(x_of(u), axis + 13, f'u{"₀₁₂"[index]}', SMALL, INK, 'middle'))
        u = nxt
    root = 0.9332
    parts.append(_circle(x_of(root), axis, 3.6, DG1))
    parts.append(_text(x_of(root) - 4, axis - 7, 'F = 0', SMALL, DG1, 'end'))
    lines = ['each round:', 'tangent → its zero', '', 'many unknowns:', 'J δu = −F(u)', '= one linear solve',
             'per round']
    if p['damped'] == 'yes':
        lines += ['', 'damped: only part', 'of the step']
    parts.append(_lines_of_text(240, 30, lines, SMALL))
    return _svg(340, 170, parts, 'Newton iteration')


_SPECTRUM = (0.07, 0.16, 0.22, 0.31, 0.37, 0.405, 0.44, 0.48, 0.535, 0.57, 0.63, 0.69, 0.74, 0.79, 0.86, 0.93)
SPECTRUM_DRAWN_MAX = 8           # wanted eigenvalues drawn at most (the title says how many are wanted)
# symbols=: how the step's equations write the shift and the eigenvalue (shift_invert_steps' PencilNotation)
_SPECTRUM_SYMBOLS = {'sigma': ('σ', 'λ'), 'stiffness_mass': ('s', 'ω²')}


@diagram('eigen_spectrum', 'Eigenvalues of the matrix on an axis (many, most not wanted), the target (shift) and '
                           'the few nearest it that the solver finds; below, the same after shift-invert, '
                           '1 / (eigenvalue − shift): the wanted ones become the largest. Params: count=<wanted, '
                           f'default context wanted or 4; at most {SPECTRUM_DRAWN_MAX} drawn>, axis=<name of the axis, '
                           'default frequency>, target=middle|lowest (lowest: the shift at 0, the lowest wanted), '
                           'symbols=sigma|stiffness_mass (σ and λ, or s and ω²; default sigma).')
def eigen_spectrum(params, context):
    p = _params('eigen_spectrum', params, {'count': (_positive_int, None), 'axis': (str, 'frequency'),
                                           'target': (_choice('middle', 'lowest'), 'middle'),
                                           'symbols': (_choice(*_SPECTRUM_SYMBOLS), 'sigma')})
    wanted = p['count'] or _ctx_int(context, 'wanted') or 4
    drawn = min(wanted, SPECTRUM_DRAWN_MAX)
    shift, value_name = _SPECTRUM_SYMBOLS[p['symbols']]
    axis_name = p['axis'].replace('_', ' ')
    lowest = p['target'] == 'lowest'
    target = 0.0 if lowest else 0.5
    nearest = sorted(_SPECTRUM, key=lambda value: abs(value - target))[:drawn]
    x0, width = 20.0, 300.0
    top = 44.0
    parts = [_line(x0, top, x0 + width, top, INK3, 1.0), _text(x0 + width, top + 26, axis_name, SMALL, INK2, 'end')]
    for value in _SPECTRUM:
        chosen = value in nearest
        parts.append(_line(x0 + value * width, top - (9 if chosen else 6), x0 + value * width,
                           top + (9 if chosen else 6), DG1 if chosen else INK3, 2.4 if chosen else 1.2))
    tx = x0 + target * width
    parts.append(_polygon(((tx, top + 12), (tx - 5, top + 21), (tx + 5, top + 21)), DG2))
    parts.append(_text(tx, top + 33, f'shift {shift} = 0' if lowest else f'target {shift}', SMALL, DG2,
                       'start' if lowest else 'middle'))
    which = 'lowest' if lowest else 'nearest the target'
    count_text = f'the {wanted} {which} are wanted' + (f' ({drawn} drawn)' if drawn < wanted else '')
    parts.append(_text(x0, 16, f'eigenvalues {value_name}: {count_text}', SMALL, INK, weight='600'))
    # shift-invert: 1 / (value - shift), on a symmetric axis around 0 (all positive for the shift at 0)
    base = 130.0
    parts.append(_line(x0, base, x0 + width, base, INK3, 1.0))
    parts.append(_line(x0 + width / 2, base - 4, x0 + width / 2, base + 4, INK3, 1.0))
    parts.append(_text(x0 + width / 2, base + 16, '0', SMALL, INK3, 'middle'))
    scale = max(1.0 / abs(value - target) for value in _SPECTRUM)
    for value in _SPECTRUM:
        mapped = 1.0 / (value - target) / scale
        chosen = value in nearest
        x = x0 + width / 2 + mapped * width / 2 * 0.96
        parts.append(_line(x, base - (9 if chosen else 6), x, base + (9 if chosen else 6), DG1 if chosen else INK3,
                           2.4 if chosen else 1.2))
    parts.append(_text(x0, base - 22, f'after shift-invert, 1 / ({value_name} − {shift}): the wanted ones are the '
                                      'largest', SMALL, INK, weight='600'))
    parts.append(_text(x0, base + 30, 'and an iteration finds the largest first', SMALL, INK2))
    return _svg(340, 170, parts, 'eigenvalues, the shift and shift-invert')


# ---- time stepping --------------------------------------------------------------------------------------------------

@diagram('time_steps', "A time line of the run: what one time step does. implicit_euler: one linear solve per step "
                       '(stable for any step length); explicit: an update from the neighbours, no solve, the step '
                       'limited by the Courant limit; leapfrog: two fields updated in turn half a step apart. '
                       "With the model's step and step count (context dt steps duration). Params: "
                       'scheme=implicit_euler|explicit|leapfrog (default implicit_euler).')
def time_steps(params, context):
    p = _params('time_steps', params, {'scheme': (_choice('implicit_euler', 'explicit', 'leapfrog'),
                                                  'implicit_euler')})
    scheme = p['scheme']
    x0, y, step = 24.0, 104.0, 92.0
    parts = [_arrow(x0 - 6, y, x0 + 3 * step + 26, y, INK3, 1.2, 7.0),
             _text(x0 + 3 * step + 26, y - 6, 'time', SMALL, INK3, 'end')]
    labels = ('tⁿ⁻¹', 'tⁿ', 'tⁿ⁺¹', 'tⁿ⁺²')
    for index, label in enumerate(labels):
        x = x0 + index * step
        parts.append(_line(x, y - 5, x, y + 5, INK2, 1.4))
        parts.append(_text(x, y + 18, label, SMALL, INK2, 'middle'))
    if scheme == 'leapfrog':
        upper, lower = 52.0, 150.0
        for index in range(4):
            x = x0 + index * step
            parts.append(_circle(x, upper, 5.0, DG1))
            if index < 3:
                parts.append(_circle(x + step / 2, lower, 5.0, DG2))
                parts.append(_arrow(x + 5, upper + 4, x + step / 2 - 4, lower - 6, INK3, 1.0, 5.0))
                parts.append(_arrow(x + step / 2 + 4, lower - 6, x + step - 5, upper + 5, INK3, 1.0, 5.0))
        parts.append(_text(x0 - 8, upper - 10, 'field 1 (e.g. E) at whole steps', SMALL, DG1))
        parts.append(_text(x0 - 8, lower + 20, 'field 2 (e.g. H) half a step later', SMALL, DG2))
        height = 190.0
    else:
        for index in range(3):
            x = x0 + index * step
            box_y = 36.0
            if scheme == 'implicit_euler':
                parts.append(_rect(x + 8, box_y, step - 16, 40, DG1, DG1, 0.14, 1.0, 5))
                parts.append(_text(x + step / 2, box_y + 17, 'solve', FONT, INK, 'middle', '600'))
                parts.append(_text(x + step / 2, box_y + 31, '1 linear system', SMALL, INK2, 'middle'))
            else:
                parts.append(_rect(x + 8, box_y, step - 16, 40, DG3, DG3, 0.14, 1.0, 5))
                parts.append(_text(x + step / 2, box_y + 17, 'update', FONT, INK, 'middle', '600'))
                parts.append(_text(x + step / 2, box_y + 31, 'no solve', SMALL, INK2, 'middle'))
            parts.append(_arrow(x + 2, y - 8, x + step - 4, y - 8, DG2, 1.4, 5.0))
        parts.append(_text(x0 + step / 2, y - 14, 'Δt', FONT, DG2, 'middle', '600'))
        note = ('stable for any Δt; accuracy needs short steps' if scheme == 'implicit_euler'
                else 'cheap steps, but Δt must stay below the Courant limit')
        parts.append(_text(x0 - 8, y + 54, note, SMALL, INK2))
        height = 186.0
    numbers = []
    dt, steps, duration = _ctx_float(context, 'dt'), _ctx_int(context, 'steps'), _ctx_float(context, 'duration')
    if dt:
        numbers.append(f'Δt = {_seconds(dt)}')
    measured_steps = _ctx_int(context, 'measured_steps')
    if measured_steps:
        numbers.append(f'{_count(measured_steps)} steps (measured)')
    elif steps:
        numbers.append(f'{_count(steps)} steps')
    elif dt and duration:
        numbers.append(f'≈ {_count(math.ceil(duration / dt))} steps')
    if numbers:
        parts.append(_text(x0 - 8, height - 4, 'your run: ' + ', '.join(numbers), SMALL, INK))
        height += 8
    return _svg(340, height, parts, f'time stepping, {scheme}')
