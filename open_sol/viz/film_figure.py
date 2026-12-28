"""Print figures of a helium film (film_scene.FilmScene): thickness, waves, traps of vortices, flow with vortices,
moments of a run in time; a strip as its section, a plane, a turned outline (with its section) and
faces in 3D as lit surfaces (film_render)."""
# Heights are drawn `lift` times as high as they are, said on every picture; the wave of a resonance has no height of
# its own, so the peak drawn is said too. Solver data only: what a picture adds (the side of a plate) is named in its
# caption.
import math
import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..core.constants import K_B
from .common import length_unit, time_unit
from .film_render import Camera, Surface, render
from .film_scene import (ABSENT, BULK_COLOR, ENERGY_BELOW, ENERGY_COLORS, FREE, LIGHT_COLOR, MASS_NOTE, NOT_DRAWN,
                         NOT_JOINED, ROUGH, SPEED_COLORS, THICKNESS_COLORS, VORTEX_COLORS, WAVE_COLORS, surface_points,
                         turned, turned_cells, wave_values)

WIDTH, DPI = 4.6, 330          # inches; the pictures inside are drawn at that many points per inch
TEXT = 9.0                     # [pt] smallest text: 6.2 pt where a figure is printed 8 cm wide
MOST_WAVES = 6                 # figures of a run; any other wave by its name
MOMENTS = 6                    # of a run in time
TRAP_RANGE = 2.5               # x the depth of the deepest trap: end of the colours of the vortex energy
SHORT_WAY = 0.3                # x the size of the film: moving vortices that stay within are shown in a window
BRIGHT = 0.8                   # x the brightest place: what is outlined as a bright spot
AROUND = 144                   # directions of a turned outline, at least 14 per crest
FILM_SHARE = {'planar': 0.10, 'outline': 0.05, 'surface': 0.05}     # drawn thickness / size of the body
GAP_SHARE = 0.4                # and at most this share of the free space over the film
WAVE_SHARE = 0.7               # drawn peak of a wave / thinnest film
SWAY_SHARE = 0.10              # x the size of the film: the farthest that a solid is drawn to swing
EVEN = 2e-3                    # relative spread below which a thickness counts as the same everywhere
_FACTORS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
INK, MUTED, FAINT = '#1f1f1d', '#63625d', '#b9b7af'
HELIUM = '#a9cdf5'
CUT = '#a2a7ac'                # where a film ends: a colour of no scale
_PREFIXES = ((1e9, 'G'), (1e6, 'M'), (1e3, 'k'), (1.0, ''), (1e-3, 'm'), (1e-6, 'u'), (1e-9, 'n'), (1e-12, 'p'),
             (1e-15, 'f'), (1e-18, 'a'))


def film_pictures(scene) -> list:
    """Names of the figures a scene gives: 'thickness', 'traps', 'flow', 'moving', 'wave_<number>', 'time'."""
    names = ['thickness'] + (['traps'] if scene.traps else [])
    if scene.flow is not None or scene.vortices or scene.pins:
        names.append('flow')
    if scene.moving_flow is not None and scene.kind == 'planar':
        names.append('moving')
    names += [f'wave_{wave.number}' for wave in scene.waves[:MOST_WAVES]]
    return names + (['time'] if scene.snapshots is not None else [])


def save_film_figure(scene, path, picture='thickness', title='', subject='') -> str:
    """One picture of film_pictures (any wave_<number> of the scene), in the format of the path's suffix (PNG, SVG,
    PDF); title: over the picture instead of its own; subject: which film, before its own heading. Creates the parent
    directory; returns str(path)."""
    kind, _, number = picture.partition('_')
    if kind == 'wave':
        wave = next((wave for wave in scene.waves if str(wave.number) == number), None)
        if wave is None:
            known = ', '.join(str(wave.number) for wave in scene.waves) or 'none'
            raise ValueError(f'no film wave {number!r}; there are {known}')
        sheet = _draw_wave(scene, wave)
    elif picture in _DRAWERS:
        sheet = _DRAWERS[picture](scene)
    else:
        raise ValueError(f"unknown film picture {picture!r}; this film has {', '.join(film_pictures(scene))}")
    return sheet.save(path, title or (f'{subject}: {sheet.heading}' if subject else ''))


# ---- texts ----
def _number(value, unit, digits=4) -> str:
    """'81.8 kHz'."""
    value = float(value)
    if value == 0.0 or not math.isfinite(value):
        return f'{value:g} {unit}'
    size = float(f'{abs(value):.3e}')
    scale, prefix = next(((scale, prefix) for scale, prefix in _PREFIXES if size >= scale), (1e-18, 'a'))
    if size >= 1e12 or size < 1e-18:
        return f'{value:.{digits}g} {unit}'
    return f'{value / scale:.{digits}g} {prefix}{unit}'


def _nice(value, steps=(1.0, 2.0, 5.0)) -> float:
    """The largest of `steps` x 10^k not above value."""
    power = 10.0 ** math.floor(math.log10(value))
    return max(step for step in steps if step * power <= value * (1.0 + 1e-9)) * power


def _times(lift) -> str:
    return f'{lift:,.0f}' if lift >= 1.0 else f'{lift:g}'


def _unit(size) -> tuple:
    scale, unit = length_unit(size)
    return scale, unit if unit.isascii() else 'u' + unit[1:]


def _colormap(colors):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('film', list(colors))


# ---- the sheet: heading, picture, colour bar, caption ----
def _wide(text, size=TEXT) -> float:
    """Width [pt] of a line of text."""
    from matplotlib.textpath import TextPath
    return float(TextPath((0.0, 0.0), text, size=size).get_extents().width) if text.strip() else 0.0


def _wrapped(parts, joint) -> list:
    """Lines of texts joined as long as they fit the figure."""
    lines = []
    for part in parts:
        if lines and _wide(lines[-1] + joint + part) < 72.0 * 0.93 * WIDTH:
            lines[-1] += joint + part
        else:
            lines.append(part)
    return lines


class _Sheet:
    """A figure WIDTH wide; `room` [inches] is the height of the picture, whose shares all axes are given in. save adds
    the room for heading, facts and legend above it and for the captions below."""

    def __init__(self, heading, facts=(), room=2.7):
        from matplotlib.figure import Figure
        self.figure = Figure(figsize=(WIDTH, room), facecolor='white')
        self.width, self.height = WIDTH, room
        self.heading, self.facts, self.captions, self.marks = heading, [fact for fact in facts if fact], [], []
        self.corner_note = ''

    def axes(self, left, bottom, width, height, frame=False):
        axes = self.figure.add_axes((left, bottom, width, height))
        if not frame:
            axes.set_axis_off()
        axes.tick_params(colors=MUTED, labelsize=TEXT, width=0.6, length=3)
        for spine in axes.spines.values():
            spine.set_color(FAINT)
            spine.set_linewidth(0.7)
        return axes

    def color_bar(self, cmap, limits, label, ticks=None, norm=None, floor=0.0, beyond='', hole=''):
        """Bar at the right with its label (three lines) above it, from the share `floor` of the room on. Below it:
        beyond, two lines about helium off the scale; hole, how a hole full of helium looks ('wave' or another)."""
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        if hole:
            self._hole_key(floor, hole)
            floor += 0.60 / self.height
        if beyond:
            self.figure.text(0.885, floor + 0.04 / self.height, beyond, fontsize=TEXT, color=INK, ha='center',
                             va='bottom', linespacing=1.15)
            floor += 0.40 / self.height
        floor += 0.10 / self.height
        axes = self.axes(0.865, floor, 0.024, 1.0 - 0.62 / self.height - floor, frame=True)
        bar = self.figure.colorbar(ScalarMappable(norm or Normalize(*limits), cmap), cax=axes, ticks=ticks)
        bar.outline.set_visible(False)
        axes.tick_params(colors=MUTED, labelsize=TEXT, width=0.6, length=3)
        axes.minorticks_off()
        axes.annotate(label, (0.5, 1.0), (0, 6), xycoords='axes fraction', textcoords='offset points', fontsize=TEXT,
                      color=INK, ha='center', va='bottom', linespacing=1.15)
        return bar

    def _hole_key(self, floor, what):
        """How a hole full of helium looks: filled, in a wave figure a ring with a dot."""
        from matplotlib.patches import Ellipse
        axes = self.axes(0.80, floor, 0.17, 0.60 / self.height)
        axes.set_xlim(0.0, 72.0 * 0.17 * self.width)                            # points
        axes.set_ylim(0.0, 72.0 * 0.60)
        place = 0.5 * axes.get_xlim()[1], 35.0
        axes.add_patch(Ellipse(place, 20.0, 12.0, facecolor='white' if what == 'wave' else BULK_COLOR,
                               edgecolor=BULK_COLOR, linewidth=2.2))
        if what == 'wave':
            axes.add_patch(Ellipse(place, 6.0, 4.0, facecolor=BULK_COLOR, linewidth=0))
        axes.text(place[0], 25.0, 'hole full\nof helium', fontsize=TEXT, color=INK, ha='center', va='top',
                  linespacing=1.1)

    def save(self, path, title='') -> str:
        figure, room, left, line = self.figure, self.height, 0.025, 0.165
        facts = [text for fact in _wrapped(self.facts, '   |   ') for text in _wrapped(fact.split(' '), ' ')]
        captions = [text for caption in self.captions for text in _wrapped(caption.split(), ' ')]
        headings = textwrap.wrap(title or self.heading, 48)
        rows = math.ceil(len(self.marks) / 2)
        head = 0.10 + 0.21 * len(headings) + line * len(facts) + 0.19 * rows + 0.08
        foot = 0.12 + line * len(captions) + 0.04
        height = head + room + foot
        for axes in figure.axes:
            box = axes.get_position(original=True)
            axes.set_position((box.x0, (foot + box.y0 * room) / height, box.width, box.height * room / height))
        for text in figure.texts:
            text.set_y((foot + text.get_position()[1] * room) / height)
        figure.set_size_inches(self.width, height)

        down = 0.10
        for text in headings:
            figure.text(left, 1.0 - (down + 0.105) / height, text, fontsize=11.5, color=INK, weight='bold',
                        va='center_baseline')
            down += 0.21
        for text in facts:
            figure.text(left, 1.0 - (down + 0.09) / height, text, fontsize=TEXT, color=MUTED, va='center_baseline')
            down += line
        if self.marks:
            figure.legend(handles=self.marks, loc='upper left', bbox_to_anchor=(left - 0.01, 1.0 - down / height),
                          fontsize=TEXT, frameon=False, labelcolor=INK, handletextpad=0.5, labelspacing=0.4,
                          borderpad=0.2, borderaxespad=0.0, ncols=2, columnspacing=1.5)
        for number, text in enumerate(captions):
            figure.text(left, (foot - 0.12 - line * (number + 0.5)) / height, text, fontsize=TEXT, color=MUTED,
                        va='center_baseline')
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=DPI, facecolor='white')
        return str(path)


def _points(axes) -> float:
    """Length of the data of axes with equal scales that a point (1/72 inch) covers; limits and place must be set."""
    box, points = axes.get_window_extent(), 72.0 / axes.figure.dpi
    return max(np.ptp(axes.get_xlim()) / (box.width * points), np.ptp(axes.get_ylim()) / (box.height * points))


def _scale_bar(axes, scale, unit, low, high):
    """A bar of a round length at the lower left of axes whose data are lengths in `unit`."""
    from matplotlib.patheffects import withStroke
    left, right = axes.get_xlim()
    bottom, top = axes.get_ylim()
    length = _nice(0.24 * (right - left))
    x, y = left + low * (right - left), bottom + high * (top - bottom)
    axes.plot([x, x + length], [y, y], color=INK, linewidth=2.2, solid_capstyle='butt', zorder=20,
              path_effects=[withStroke(linewidth=4.2, foreground='white')])
    axes.annotate(f'{length:g} {unit}', (x + 0.5 * length, y), (0, 3), textcoords='offset points', ha='center',
                  va='bottom', fontsize=TEXT, color=INK, zorder=20,
                  path_effects=[withStroke(linewidth=2, foreground='white')])


# ---- geometry ----
def _mirrored(scene, points, cells, *values) -> tuple:
    """Points (n, 3), cells and node values with their images behind every mirror plane."""
    values = list(values)
    for mirror in scene.mirrors:
        image, count = points.copy(), len(points)
        image[:, mirror.axis] = 2.0 * mirror.position - image[:, mirror.axis]
        points = np.concatenate([points, image])
        cells = np.concatenate([cells, cells[:, ::-1] + count])
        values = [np.concatenate([value, value]) for value in values]
    return (points, cells, *values)


def _azimuths(scene) -> np.ndarray:
    count = max(AROUND, 2 * (7 * abs(scene.azimuthal_order))) if scene.kind == 'outline' else 1
    return 2.0 * np.pi * np.arange(count) / count


def _rims(scene) -> np.ndarray:
    """(k, 2) edges (3D cells) or (k, 1) ends (segments) where the film stops, those on mirror planes and the axis
    left out."""
    film = scene.cells[~scene.free_surface]
    pairs = film.reshape(-1, 1) if film.shape[1] == 2 else film[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    ranked = np.sort(pairs, axis=1)
    _, first, count = np.unique(ranked, axis=0, return_index=True, return_counts=True)
    rims = pairs[first[count == 1]]
    near = 1e-6 * scene.size()
    planes = [(mirror.axis, mirror.position) for mirror in scene.mirrors]
    if scene.kind == 'outline':
        planes.append((0, 0.0))
    for axis, position in planes:
        rims = rims[(np.abs(scene.positions[rims, axis] - position) > near).any(axis=1)]
    if scene.free_surface.any():                                                # a full hole goes on there
        mouths = np.zeros(len(scene.positions), dtype=bool)
        mouths[scene.cells[scene.free_surface].ravel()] = True
        rims = rims[~mouths[rims].all(axis=1)]
    return rims


def _free_space(scene) -> float:
    """[m] radius of the ball that fits over most of the film (the tightest tenth left out): gaps, holes, grooves."""
    if scene.kind == 'planar':
        return math.inf
    nodes = np.flatnonzero(scene.film_nodes())
    nodes = nodes[np.unique(np.linspace(0, len(nodes) - 1, min(len(nodes), 1200)).round().astype(int))]
    places, up = scene.positions[nodes], scene.normals[nodes]
    up = up / np.maximum(np.linalg.norm(up, axis=1), 1e-300)[:, None]
    apart = places[None] - places[:, None]
    height = np.einsum('ijc,ic->ij', apart, up)
    square = np.einsum('ijc,ijc->ij', apart, apart)
    with np.errstate(divide='ignore', invalid='ignore'):
        ball = np.where(height > 0.05 * np.sqrt(square), square / (2.0 * height), np.inf)
    return float(np.quantile(ball.min(axis=1), 0.1, method='lower'))


def _lift(scene, largest) -> float:
    """Round factor on heights at which `largest` [m] is well seen and stays clear of the film across."""
    drawn = min(FILM_SHARE[scene.kind] * scene.size(), GAP_SHARE * _free_space(scene))
    return _nice(drawn / largest, _FACTORS)


def _mouths(scene) -> list:
    """[(cells, rim, centre node)] of every mouth of a hole full of helium; rim: (e, 2) edges of its triangles or
    (e, 1) end nodes of its segments, those on mirror planes and the axis left out."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    cells = scene.cells[scene.free_surface]
    if not len(cells):
        return []
    count, wide, near = len(scene.positions), cells.shape[1], 1e-6 * scene.size()
    pairs = np.concatenate([cells[:, [k, (k + 1) % wide]] for k in range(wide)])
    _, part = connected_components(coo_matrix((np.ones(len(pairs)), tuple(pairs.T)), shape=(count, count)), False)
    planes = [(mirror.axis, mirror.position) for mirror in scene.mirrors]
    if scene.kind == 'outline':
        planes.append((0, 0.0))
    result = []
    for number in np.unique(part[cells[:, 0]]):
        own = cells[part[cells[:, 0]] == number]
        rim = own.reshape(-1, 1) if wide == 2 else own[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        _, first, times = np.unique(np.sort(rim, axis=1), axis=0, return_index=True, return_counts=True)
        rim, nodes = rim[first[times == 1]], np.unique(own)
        low, high = scene.positions[nodes].min(axis=0), scene.positions[nodes].max(axis=0)
        middle = 0.5 * (low + high)
        for axis, position in planes:                                           # a plane through the hole: half of it
            rim = rim[(np.abs(scene.positions[rim, axis] - position) > near).any(axis=1)]
            if min(abs(low[axis] - position), abs(high[axis] - position)) < near:
                middle[axis] = position
        result.append((own, rim, nodes[np.linalg.norm(scene.positions[nodes] - middle, axis=1).argmin()]))
    return result


def _drawn_heights(scene, heights) -> np.ndarray:
    """Heights (k, n) with the inside of a mouth on the mean height of its rim: the liquid surface of a full hole keeps
    its own, slight bend instead of a dent as deep as the raised film."""
    heights = np.array(heights, dtype=np.float64)
    for cells, rim, _ in _mouths(scene):
        inside = np.setdiff1d(cells, rim)
        heights[:, inside] += scene.thickness[np.unique(rim)].mean() - scene.thickness[inside]
    return heights


def _mouth_marks(scene, points) -> list:
    """Surfaces of a ring along the rim and a dot in the middle of every mouth, points (k, n, 3) drawn places."""
    result = []
    for _, rim, centre in _mouths(scene):
        middle, up = points[:, centre], scene.normals[centre]
        reach = np.linalg.norm(scene.positions[rim.ravel()] - scene.positions[centre], axis=1).max()
        if len(points) > 1:
            up = turned(up[None], _azimuths(scene))[:, 0]
        above = 0.025 * reach * up / np.linalg.norm(up, axis=-1, keepdims=True)
        for outer, inner in ((1.05, 0.86), (0.24, 0.0)):
            bands = []
            for share in (outer, inner):
                edge = points[:, rim]                                           # (k, e, 1 | 2, 3)
                edge = middle[:, None, None] + share * (edge - middle[:, None, None])
                bands.append(edge + (above[:, None, None] if len(points) > 1 else above))
            if len(points) > 1:
                for end in range(rim.shape[0]):
                    line = np.stack([bands[0][:, end, 0], bands[1][:, end, 0]], axis=1).reshape(-1, 3)
                    result.append((line, turned_cells([[0, 1]], 2, len(points))))
            else:
                a, b, c, d = bands[0][0, :, 0], bands[0][0, :, 1], bands[1][0, :, 1], bands[1][0, :, 0]
                here = np.arange(len(a))
                e = len(a)
                result.append((np.concatenate([a, b, c, d]),
                               np.concatenate([np.stack([here, here + e, here + 2 * e], axis=1),
                                               np.stack([here, here + 2 * e, here + 3 * e], axis=1)])))
    return [Surface(*_mirrored(scene, *mark), color=_rgb(BULK_COLOR)) for mark in result]


def _film_surfaces(scene, heights, lift, values, cmap, limits, what, fillets=None) -> list:
    """Surfaces of the film at heights (k, n) [m] over the k azimuths (k = 1: not turned), coloured by values (k, n);
    what: 'thickness', 'speed' or 'wave' (nodal lines; its sides, being no part of the wave, without its colours);
    fillets: _fillet_values."""
    phi, count, wave = _azimuths(scene), len(scene.positions), what == 'wave'
    film, mouths, rims = scene.cells[~scene.free_surface], scene.cells[scene.free_surface], _rims(scene)
    base = np.tile(scene.positions, (len(phi), 1, 1)) if len(phi) == 1 else turned(scene.positions, phi)
    up = scene.normals[None] if len(phi) == 1 else turned(scene.normals, phi)
    places = base + lift * _drawn_heights(scene, heights)[..., None] * up
    points = places.reshape(-1, 3)
    if len(phi) > 1:
        film, mouths = (turned_cells(cells, count, len(phi)) for cells in (film, mouths))
        steps = np.arange(len(phi))
        rims = np.concatenate([np.stack([steps * count + rim, (steps + 1) % len(phi) * count + rim], axis=1)
                               for rim in rims[:, 0]]) if len(rims) else np.zeros((0, 2), dtype=int)
    colors = np.asarray(values, dtype=np.float64).reshape(-1)
    scaled = {'cmap': cmap, 'limits': limits}
    result = [Surface(*_mirrored(scene, points, film, colors), **scaled, gloss=0.14, nodal_line=wave)]
    if len(mouths) and wave:
        result.append(Surface(*_mirrored(scene, points, mouths, colors), **scaled, gloss=0.04))
        result += _mouth_marks(scene, places)
    elif len(mouths):
        result.append(Surface(*_mirrored(scene, points, mouths), color=_rgb(BULK_COLOR), gloss=0.04))
    if len(rims):
        total = len(points)
        both = np.concatenate([base.reshape(-1, 3), points])
        a, b = rims.T
        side = np.concatenate([np.stack([a, b, b + total], axis=1), np.stack([a, b + total, a + total], axis=1)])
        result.append(Surface(*_mirrored(scene, both, side), color=_rgb(CUT)) if wave else
                      Surface(*_mirrored(scene, both, side, np.tile(colors, 2)), **scaled))
    return result + _fillet_surfaces(scene, fillets or _fillet_values(scene, values, limits, what), cmap, limits)


def _fillet_values(scene, values, limits, what) -> list:
    """Per corner the values (k azimuths, points) that colour its helium: the thick end of the colours of a thickness,
    else the value of the film (k, n) at the corner. Of a wave it is the rise of the round surface: _rises."""
    from scipy.spatial import cKDTree
    values, tree = np.asarray(values), cKDTree(scene.positions) if scene.corners else None
    return [np.full((len(values), len(corner.line)), float(limits[1])) if what == 'thickness' else
            values[:, tree.query(corner.line)[1]] for corner in scene.corners]


def _rises(scene, wave, phase) -> list:
    index = next(index for index, own in enumerate(scene.waves) if own is wave)
    return [np.atleast_2d(wave_values(scene, wave, corner.rise[index], phase, _azimuths(scene)))
            for corner in scene.corners]


def _fillet_surfaces(scene, fillets, cmap, limits) -> list:
    """The round surfaces of the helium in corners, true to scale, coloured by _fillet_values."""
    phi, result = _azimuths(scene), []
    for corner, values in zip(scene.corners, fillets):
        arcs = _arcs(corner)
        count, wide = arcs.shape[:2]
        if scene.kind == 'outline':
            strip = np.column_stack([np.arange(wide - 1), np.arange(1, wide)])
            points, cells = turned(arcs[0], phi).reshape(-1, 3), turned_cells(strip, wide, len(phi))
            own = np.repeat(values[:, 0], wide)
        else:
            here = (np.arange(count - 1)[:, None] * wide + np.arange(wide - 1)).ravel()
            points = arcs.reshape(-1, 3)
            cells = np.concatenate([np.stack([here, here + 1, here + wide + 1], axis=1),
                                    np.stack([here, here + wide + 1, here + wide], axis=1)])
            own = np.repeat(values[0], wide)
        result.append(Surface(*_mirrored(scene, points, cells, own), cmap=cmap, limits=limits, gloss=0.14))
    return result


def _rgb(color) -> tuple:
    from matplotlib.colors import to_rgb
    return to_rgb(color)


def _arcs(corner, steps=10) -> np.ndarray:
    """(k, steps + 2, 3) places round the helium in a corner: foot on the first wall, the round surface, foot on the
    second one. The arc is centred over both feet and ends a little above the walls, at the height of the film."""
    first, second = corner.sides[:, 0], corner.sides[:, 1]
    cosine = (first * second).sum(axis=1)[:, None]
    away = [a - cosine * b for a, b in ((second, first), (first, second))]                      # from the walls
    away = [value / np.linalg.norm(value, axis=1)[:, None] for value in away]
    middle = first + second
    middle /= np.linalg.norm(middle, axis=1)[:, None]
    centre = corner.line + (corner.depth + corner.radius)[:, None] * middle
    share = np.linspace(0.0, 1.0, steps)[None, :, None]
    arc = -(1.0 - share) * away[0][:, None] - share * away[1][:, None]
    arc = centre[:, None] + corner.radius[:, None, None] * arc / np.linalg.norm(arc, axis=-1, keepdims=True)
    feet = [(corner.line + corner.foot[:, None] * side)[:, None] for side in (first, second)]
    return np.concatenate([feet[0], arc, feet[1]], axis=1)


def _uncovered(scene, points, cells) -> np.ndarray:
    """The cells of a body that carry no film: the others are never seen."""
    from scipy.spatial import cKDTree
    distance, _ = cKDTree(scene.positions[scene.cells].mean(axis=1)).query(points[cells].mean(axis=1))
    return cells[distance > 1e-7 * scene.size()]


def _solid_surfaces(scene) -> list:
    """Surfaces of the solid bodies; a plane gets a side of a few percent of its size."""
    phi, result = _azimuths(scene), []
    for body in scene.bodies:
        points, cells = np.asarray(body.positions), np.asarray(body.cells)
        if body.kind == 'helium' and scene.kind != 'outline':
            continue                                                            # seen through its mouths only
        if body.whole:
            cells = _uncovered(scene, points, cells)
        elif scene.kind == 'planar':
            total, depth = len(points), 0.018 * scene.size()
            a, b = np.asarray(body.edges).T
            points = np.concatenate([points, points - [0.0, 0.0, depth]])
            cells = np.concatenate([_uncovered(scene, points[:total], cells), np.stack([a, b, b + total], axis=1),
                                    np.stack([a, b + total, a + total], axis=1)])
        elif scene.kind == 'outline':
            if body.kind == 'helium':
                continue
            cells = turned_cells(_uncovered(scene, points, body.edges), len(points), len(phi))
            points = turned(points, phi).reshape(-1, 3)
        else:
            cells = _uncovered(scene, points, cells)
        result.append(Surface(*_mirrored(scene, points, cells), color=_rgb(body.color)))
    return result


def _swing(scene, amplitudes) -> float:
    """Largest displacement [m] over a period of a solid that moves with complex amplitudes (s,)."""
    moved = np.tensordot(amplitudes, scene.solid_shapes, 1)
    real, imaginary = (moved.real ** 2).sum(axis=1), (moved.imag ** 2).sum(axis=1)
    mixed = (moved.real * moved.imag).sum(axis=1)
    return float(np.sqrt(0.5 * (real + imaginary) + np.hypot(0.5 * (real - imaginary), mixed)).max())


def _sway(scene, largest, peak, lift) -> tuple:
    """(factor, sentence) of the displacements of a solid, `largest` [m] at most: drawn as the changes of the film,
    `peak` [m] at most, unless it would leave the picture."""
    if not largest:
        return 0.0, ''
    factor = min(lift, SWAY_SHARE * scene.size() / largest)
    return factor, (f' The solid moves too, up to {largest / peak:.2g} times as far as the film gets thicker or thinner'
                    + ('.' if factor == lift else f', drawn {largest * factor / (peak * lift):.2g} times as far.'))


def _swayed(scene, amplitudes, factor):
    """The scene with its solid, film and vortices displaced: factor x what the real amplitudes (s,) give."""
    from scipy.spatial import cKDTree
    moved, first, bodies = factor * np.tensordot(amplitudes, scene.solid_shapes, 1), len(scene.positions), []
    for body in scene.bodies:
        if body.whole:
            bodies.append(replace(body, positions=body.positions + moved[first:first + len(body.positions)]))
            first += len(body.positions)
        else:
            bodies.append(body)
    tree = cKDTree(scene.positions)
    vortices = [replace(own, position=own.position + moved[tree.query(own.position)[1]])
                if np.isfinite(own.position).all() else own for own in scene.vortices]
    return replace(scene, positions=scene.positions + moved[:len(scene.positions)], bodies=bodies, vortices=vortices)


# ---- views ----
def _camera(scene) -> Camera:
    return Camera(*{'planar': (36.0, -62.0), 'outline': (27.0, -60.0), 'surface': (30.0, -58.0)}[scene.kind])


def _seen(camera, surfaces) -> np.ndarray:
    """((left, bottom), (right, top)) [m] of the surfaces in the camera plane."""
    seen = np.concatenate([camera.project(surface.points[np.unique(surface.cells)])[:, :2] for surface in surfaces])
    return np.stack([seen.min(axis=0), seen.max(axis=0)])


def _show_body(sheet, scene, surfaces, place, camera=None, bar=True, window=None):
    """Axes with the lit picture of the surfaces in a length unit; returns (axes, camera, unit scale)."""
    camera = camera or _camera(scene)
    window = _seen(camera, surfaces) if window is None else window
    axes = sheet.axes(*place)
    box = axes.get_position()
    wide, tall = box.width * sheet.width, box.height * sheet.height
    middle, half = window.mean(axis=0), 0.52 * np.ptp(window, axis=0)
    half = np.array([max(half[0], half[1] * wide / tall), max(half[1], half[0] * tall / wide)])
    sides = middle[0] - half[0], middle[0] + half[0], middle[1] - half[1], middle[1] + half[1]
    picture = render(surfaces, camera, sides, int(round(wide * DPI)))
    scale, unit = _unit(2.0 * half[0])
    extent = [value / scale for value in sides]
    axes.imshow(picture, extent=extent, interpolation='antialiased', aspect='auto')
    axes.set_xlim(extent[:2])
    axes.set_ylim(extent[2:])
    if bar:
        _scale_bar(axes, scale, unit, 0.02, 0.04)
    return axes, camera, scale


def _clipped(polygon, place, across) -> np.ndarray:
    """The part of a polygon (k, 2) on the side of a line through place that `across` points to (Sutherland,
    Hodgman)."""
    side = (polygon - place) @ across
    result = []
    for point, after, here, there in zip(polygon, np.roll(polygon, -1, axis=0), side, np.roll(side, -1)):
        if here >= 0.0:
            result.append(point)
        if (here >= 0.0) != (there >= 0.0):
            result.append(point + here / (here - there) * (after - point))
    return np.array(result)


def _joined(scene, quads, scale, side) -> list:
    """The film quads (c, 4, 2) of a cut, those near an inner corner ended at the line that halves it: the raised films
    of its two walls meet there instead of crossing."""
    result, base = list(quads), quads[:, :2].mean(axis=1)
    tall = np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1).max()
    for corner in scene.corners:
        place, walls = corner.line[0][[0, 2]] * side, corner.sides[0][:, [0, 2]] * side * scale
        apart, away = walls[0] - walls[1], base - place
        reach = np.linalg.norm(away, axis=1)
        near = reach < 1.7 * tall * max(1.0, np.linalg.norm(walls.sum(axis=0)) / np.linalg.norm(apart))
        for wall, across in zip(walls, (apart, -apart)):
            for index in np.flatnonzero(near & (away @ wall > 0.85 * reach)):   # on this wall, not on a face behind it
                result[index] = _clipped(result[index], place, across)
    return [quad if len(quad) > 2 else quads[index] * np.nan for index, quad in enumerate(result)]


def _cut(axes, scene, scale, side, heights, lift, colors, fillets, line=0.7):
    """Half a cut along the axis in axes in units of scale, side (2,): signs of (r, z); film at heights (n,) with
    colours (c, 4) per cell, fillets: colour of each corner. One outline round all helium: its surfaces are drawn as
    broad lines first, then covered by the fillings up to their outer halves, and the solid lies over both. Returns
    the places drawn."""
    from matplotlib.collections import LineCollection, PolyCollection
    side = np.asarray(side) / scale
    base, cells = scene.positions[:, [0, 2]] * side, scene.cells
    top = surface_points(scene, _drawn_heights(scene, heights[None])[0], lift)[:, [0, 2]] * side
    arcs = [_arcs(corner, 48)[0][:, [0, 2]] * side for corner in scene.corners]
    ends = (np.bincount(cells.ravel(), minlength=len(base)) == 1)[cells].any(axis=1)       # no cap where the film ends
    for lines, cap in (([*top[cells[~ends]], *(arc[1:-1] for arc in arcs)], 'round'), (top[cells[ends]], 'butt')):
        axes.add_collection(LineCollection(lines, colors=INK, linewidths=2.0 * line, zorder=2, capstyle=cap))
    quads = np.stack([base[cells[:, 0]], base[cells[:, 1]], top[cells[:, 1]], top[cells[:, 0]]], axis=1)
    axes.add_collection(PolyCollection(_joined(scene, quads, scale, side), facecolors=colors, edgecolors=colors,
                                       linewidths=0.3, zorder=3))
    for corner, arc, color in zip(scene.corners, arcs, fillets):
        axes.add_collection(PolyCollection([np.vstack([corner.line[0][[0, 2]] * side, arc])], facecolors=color,
                                           edgecolors='none', zorder=3.05))
    everything = [base, top]
    for body in scene.bodies:
        places, liquid = np.asarray(body.positions)[:, [0, 2]] * side, body.kind == 'helium'
        everything.append(places)
        color = BULK_COLOR if liquid else body.color
        axes.add_collection(PolyCollection(places[body.cells], facecolors=color, edgecolors=color, linewidths=0.3,
                                           zorder=3.2 if liquid else 4))
        if not liquid:
            axes.add_collection(LineCollection(places[body.edges], colors=MUTED, linewidths=0.7, zorder=4.1,
                                               capstyle='round'))
    return np.concatenate(everything)


def _section(sheet, scene, place, heights, lift, values, cmap, limits, fillets):
    """The cut of the turned body along its axis: bodies, the film at phi = 0 (right) and pi (left) with heights and
    values (2, n), helium in corners (fillets: values (2, points) of each) and holes."""
    axes, everything = sheet.axes(*place), []
    scale, _ = _unit(scene.size())
    for half, sign in enumerate((1.0, -1.0)):
        def color(value):
            return cmap((value - limits[0]) / (limits[1] - limits[0]))
        everything.append(_cut(axes, scene, scale, (sign, 1.0), heights[half], lift,
                               color(values[half][scene.cells].mean(axis=1)), [color(own[half, 0]) for own in fillets]))
    everything = np.concatenate(everything)
    low, high = everything.min(axis=0), everything.max(axis=0)
    room = 0.03 * float(np.ptp(everything, axis=0).max())
    axes.plot([0.0, 0.0], [low[1] - room, high[1] + room], color=MUTED, linewidth=0.8, dashes=(8, 2, 1.5, 2), zorder=7)
    axes.set_xlim(low[0] - room, high[0] + room)
    axes.set_ylim(low[1] - 1.5 * room, high[1] + 1.2 * room)
    axes.set_aspect('equal')
    sheet.figure.text(0.025, place[1] + place[3], 'Cut along the axis', fontsize=TEXT, color=MUTED, va='bottom')
    return axes


def _corner_inset(sheet, scene, place, section=None):
    """The corner with the largest surface radius as the solver takes it (straight walls), film and fillet at the same
    scale; the same frame in the section."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon, Rectangle
    from scipy.spatial import cKDTree
    corner, at = max(((corner, at) for corner in scene.corners for at in range(len(corner.radius))),
                     key=lambda pair: (round(pair[0].radius[pair[1]] / scene.size(), 6), pair[0].line[pair[1]][2]))
    radius, foot, sides, spot = float(corner.radius[at]), float(corner.foot[at]), corner.sides[at], corner.line[at]
    if scene.kind == 'outline':
        walls = sides[:, [0, 2]]
    else:                                                                       # the plane across its line
        half = 0.5 * math.acos(float(np.clip((sides[0] * sides[1]).sum(), -1.0, 1.0)))
        walls = np.array([[-math.sin(half), math.cos(half)], [math.sin(half), math.cos(half)]])
    normals = walls[::-1] - (walls[0] @ walls[1]) * walls
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    tree = cKDTree(scene.positions)
    thick = scene.thickness[tree.query(spot + foot * sides)[1]]
    joint = np.linalg.solve(normals, thick)                                     # where the two film surfaces meet
    single = type(corner)(np.zeros((1, 3)), corner.radius[at:at + 1], corner.foot[at:at + 1],
                          np.insert(walls, 1, 0.0, axis=1)[None])
    arc = _arcs(single, 60)[0][:, [0, 2]]

    axes = sheet.axes(*place, frame=True)
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)
    box = axes.get_position()
    slim = box.height * sheet.height / (box.width * sheet.width)                # height of the window / its width
    around = foot * np.vstack([np.zeros(2), walls])
    middle, span = 0.5 * (around.min(axis=0) + around.max(axis=0)), np.ptp(around, axis=0)
    wide = 1.5 * max(span[0], span[1] / slim)
    low, high = middle - 0.5 * wide * np.array([1.0, slim]), middle + 0.5 * wide * np.array([1.0, slim])
    scale, unit = _unit(wide)
    far = 4.0 * wide
    solids = [body for body in scene.bodies if body.kind != 'helium']
    axes.set_facecolor(min(solids, key=lambda body: cKDTree(body.positions).query(spot)[0]).color if solids else FAINT)
    wall = np.vstack([far * walls[0], np.zeros(2), far * walls[1]]) / scale
    surface = np.vstack([joint + far * walls[0], joint, joint + far * walls[1]]) / scale
    axes.add_patch(Polygon(np.vstack([wall, far * walls.sum(axis=0) / scale]), color='white', linewidth=0, zorder=1))
    axes.add_collection(LineCollection([surface, arc[1:-1] / scale], colors=INK, linewidths=1.4, zorder=2))
    axes.add_patch(Polygon(np.vstack([wall, surface[::-1]]), color=BULK_COLOR, linewidth=0, zorder=3))
    axes.add_patch(Polygon(np.vstack([np.zeros(2), arc]) / scale, color=BULK_COLOR, linewidth=0, zorder=3))
    behind = -2.0 * far * walls.sum(axis=0) / np.linalg.norm(walls.sum(axis=0)) / scale
    axes.add_patch(Polygon(np.vstack([wall, wall[2] + behind, wall[0] + behind]), color=axes.get_facecolor(),
                           linewidth=0, zorder=3.5))                            # over the inner halves of the lines
    axes.add_collection(LineCollection([wall], colors=MUTED, linewidths=0.7, zorder=4))
    axes.set_xlim(low[0] / scale, high[0] / scale)
    axes.set_ylim(low[1] / scale, high[1] / scale)

    axes.text(0.0, 1.04, 'Corner, true proportions', transform=axes.transAxes, fontsize=TEXT, color=INK, va='bottom')
    length = _nice(0.4 * wide / scale)
    share, below = length * scale / wide, -8.0 / (72.0 * box.height * sheet.height)
    axes.plot([0.0, share], [below, below], transform=axes.transAxes, color=INK, linewidth=2.2, clip_on=False,
              solid_capstyle='butt')
    axes.text(share + 0.03, below, f'{length:g} {unit}', transform=axes.transAxes, fontsize=TEXT, color=INK,
              va='center_baseline')
    axes.text(0.0, 1.9 * below, f'surface radius {_number(radius, "m")}', transform=axes.transAxes,
              fontsize=TEXT, color=MUTED, va='top')
    ends = scene.positions[tree.query(spot + foot * sides)[1]] - spot
    if np.linalg.norm(ends - (ends * sides).sum(axis=1)[:, None] * sides, axis=1).max() > 0.05 * foot:
        sheet.corner_note = ' Enlarged corner: straight walls, as in the model.'
    if section is not None:
        own = _unit(scene.size())[0]
        section.add_patch(Rectangle((low + spot[[0, 2]]) / own, *((high - low) / own), fill=False, edgecolor=INK,
                                    linewidth=0.8, zorder=8))


def _room(scene) -> float:
    """[inches] for the picture _show draws."""
    return 3.1 if scene.kind == 'outline' or scene.corners else 2.7


def _bar(sheet, scene, what, cmap, limits, label, ticks=None, beyond=''):
    """The colour bar beside a picture of _show, above the enlarged corner."""
    return sheet.color_bar(cmap, limits, label, ticks, floor=0.40 if scene.corners else 0.0,
                           beyond=beyond if scene.corners else '', hole=what if scene.free_surface.any() else '')


def _show(sheet, scene, heights, lift, values, cmap, limits, what, fillets=None):
    """The body with its film (k, n), of an outline its section at phi = 0 too, of helium in corners a true view."""
    fillets = fillets or _fillet_values(scene, values, limits, what)
    surfaces = _solid_surfaces(scene) + _film_surfaces(scene, heights, lift, values, cmap, limits, what, fillets)
    inset = 0.645, 0.13, 0.325, 0.18
    if scene.kind != 'outline':
        seen = _seen(_camera(scene), surfaces)
        if scene.corners:
            shown = _show_body(sheet, scene, surfaces, (0.01, 0.40, 0.80, 0.60))
            _corner_inset(sheet, scene, inset)
            return shown
        if np.ptp(seen[:, 1]) > 0.45 * np.ptp(seen[:, 0]) or scene.kind == 'planar':
            return _show_body(sheet, scene, surfaces, (0.01, 0.0, 0.80, 1.0))
        shown = _show_body(sheet, scene, surfaces, (0.01, 0.44, 0.80, 0.56))    # long: its middle again, larger
        middle, part = seen.mean(axis=0), 0.5 * np.ptp(seen, axis=0) / 3.2
        axes, _, _ = _show_body(sheet, scene, surfaces, (0.01, 0.0, 0.80, 0.42),
                                window=np.stack([middle - part, middle + part]))
        axes.text(0.01, 0.97, 'The middle, larger', transform=axes.transAxes, fontsize=TEXT, color=INK, va='top',
                  bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2.0})
        return shown
    span = np.ptp(np.concatenate([np.asarray(body.positions)[:, [0, 2]] for body in scene.bodies]
                                 or [scene.positions[:, [0, 2]]]), axis=0)
    if span[1] > 0.9 * span[0]:
        places = (0.36, 0.40, 0.45, 0.60) if scene.corners else (0.36, 0.0, 0.45, 1.0), (0.01, 0.06, 0.33, 0.84)
    else:
        places = (0.01, 0.41, 0.80, 0.59), (0.01, 0.0, 0.60 if scene.corners else 0.78, 0.335)
    shown = _show_body(sheet, scene, surfaces, places[0])
    opposite = [0, len(heights) // 2]
    section = _section(sheet, scene, places[1], heights[opposite], lift, values[opposite], cmap, limits,
                       [own[opposite] for own in fillets])
    if scene.corners:
        _corner_inset(sheet, scene, inset, section)
    return shown


def _strip_axes(sheet, place, scene, top_nm, label=True, low_nm=None):
    """Section of a strip: x against height [nm] from the solid below 0, or from low_nm in the film."""
    axes = sheet.axes(*place, frame=True)
    scale, unit = _unit(scene.size())
    x = scene.positions[:, 0] / scale
    axes.set_xlim(x.min(), x.max())
    axes.set_ylim(-0.12 * top_nm if low_nm is None else low_nm, top_nm)
    if low_nm is None:
        axes.axhspan(-0.12 * top_nm, 0.0, color=scene.bodies[0].color if scene.bodies else FAINT, linewidth=0)
    for side in ('top', 'right'):
        axes.spines[side].set_visible(False)
    if label:
        axes.set_xlabel(f'x ({unit})', fontsize=TEXT, color=INK)
        axes.set_ylabel('height above the solid (nm)', fontsize=TEXT, color=INK)
    return axes, x


def _strip_film(axes, scene, x, height, **style):
    """The film of a strip filled up to height [m]."""
    order = np.argsort(x)
    x, h = x[order], 1e9 * height[order]
    film = np.zeros(len(x) - 1, dtype=bool)                          # cells between neighbours that carry film
    place = np.empty(len(x), dtype=int)
    place[order] = np.arange(len(x))
    film[place[scene.cells].min(axis=1)] = True
    for run in np.split(np.arange(len(film)), np.flatnonzero(np.diff(film.astype(int))) + 1):
        if film[run[0]]:
            own = slice(run[0], run[-1] + 2)
            axes.fill_between(x[own], 0.0, h[own], color=style.get('color', HELIUM), linewidth=0)
            axes.plot(x[own], h[own], color='#1757ac', linewidth=1.4)


def _stretch(axes, scene, sheet) -> float:
    """How many times the heights of a strip's section are stretched against its length."""
    box = axes.get_position()
    left, right = np.ptp(scene.positions[:, 0]), np.ptp(axes.get_ylim()) * 1e-9
    return (box.height * sheet.height / right) / (box.width * sheet.width / left)


# ---- the pictures ----
def _thickness_text(scene) -> str:
    low, high = (1e9 * value for value in scene.thickness_range())
    text = f'film {0.5 * (low + high):.3g} nm' if high - low <= EVEN * high else f'film {low:.3g} to {high:.3g} nm'
    return text + (f', up to {_number(scene.corner_depth, "m", 3)} in corners' if scene.corners else '')


def _limits(low, high) -> tuple:
    """Limits of the colours of a thickness: an even film gets one colour, not its rounding errors in full contrast."""
    if high - low > EVEN * high:
        return low, high
    middle = 0.5 * (low + high)
    return middle * (1.0 - 0.05), middle * (1.0 + 0.05)


def _notes(sheet, scene, skip=(), paths=False):
    """Notes of the scene without those with a word of skip; paths: the figure draws the paths of vortices."""
    skip = skip if paths else (*skip, NOT_DRAWN, NOT_JOINED)
    sheet.captions += [note.rstrip('.') + '.' for note in scene.notes if not any(word in note for word in skip)]


def _corner_text(sheet, scene) -> str:
    return ' Helium in corners is drawn to scale, not raised.' + sheet.corner_note if scene.corners else ''


def _body_note(scene) -> str:
    if scene.kind == 'planar' and not any(body.whole for body in scene.bodies):
        return ' The side of the plate is no part of the model.'
    return ''


def _draw_thickness(scene):
    low, high = scene.thickness_range()
    sheet = _Sheet('Helium film at rest', [_thickness_text(scene), f'slowest third sound {scene.critical_speed:.3g} m/s'
                                           if scene.critical_speed else ''], _room(scene))
    if scene.kind == 'strip':
        axes, x = _strip_axes(sheet, (0.14, 0.16, 0.83, 0.82), scene, 1.35e9 * high)
        _strip_film(axes, scene, x, scene.thickness)
        sheet.captions.append(f'Section of a strip; heights stretched x {_times(_nice(_stretch(axes, scene, sheet)))} '
                              'against the length (about).')
        _notes(sheet, scene, ('masses', 'moments'))
        return sheet
    lift, cmap, limits = _lift(scene, high), _colormap(THICKNESS_COLORS), _limits(low, high)
    heights = np.tile(scene.thickness, (len(_azimuths(scene)), 1))
    _show(sheet, scene, heights, lift, heights, cmap, limits, 'thickness')
    _bar(sheet, scene, 'thickness', cmap, (1e9 * limits[0], 1e9 * limits[1]), 'film\nthickness\n(nm)',
         beyond=f'up to {_number(scene.corner_depth, "m", 3)}\nin corners')
    sheet.captions.append(f'Film thickness drawn x {_times(lift)}.{_body_note(scene)}{_corner_text(sheet, scene)}')
    _notes(sheet, scene, ('vibrates', 'masses', 'velocity', 'moments'))
    return sheet


def _wave_facts(scene, wave) -> list:
    across = '/m' if scene.kind == 'strip' else ''
    facts = [f'f = {_number(wave.frequency, "Hz")}', '' if wave.q_factor is None else f'Q = {wave.q_factor:.4g}',
             '' if wave.effective_mass is None else f'm_eff = {_number(1e3 * wave.effective_mass, "g" + across)}',
             '' if wave.g0 is None else f'g0/2pi = {_number(wave.g0, "Hz")}']
    if scene.azimuthal_order:
        facts.append(f'{abs(scene.azimuthal_order)} crests around the axis')
    return facts + [wave.direction_text]


def _draw_wave(scene, wave):
    heading = 'Driven film wave' if wave.amplitude_text == 'driven' else f'Film wave {wave.number}'
    sheet = _Sheet(heading, _wave_facts(scene, wave), _room(scene))
    mass = [] if wave.effective_mass is None else [MASS_NOTE]
    thinnest, thickest = scene.thickness_range()
    peak = _nice(WAVE_SHARE * thinnest)
    phase = -float(np.angle(wave.eta[np.argmax(np.abs(wave.eta))]))             # the moment of the highest crest
    real = '' if wave.amplitude is None else f'; {wave.amplitude_text}: {_number(wave.amplitude, "m")}'
    drawn = f'The wave is drawn with a peak of {_number(peak, "m")}{real}.'
    if scene.kind == 'strip':
        axes, x = _strip_axes(sheet, (0.14, 0.16, 0.83, 0.82), scene, 1e9 * (thickest + 1.6 * peak))
        _strip_film(axes, scene, x, scene.thickness + peak * wave_values(scene, wave, wave.eta, phase))
        order = np.argsort(x)
        later = peak * wave_values(scene, wave, wave.eta, phase + np.pi)
        for values, style, text in ((0.0, (0, (5, 3)), 'at rest'), (later, 'solid', 'half a period later')):
            line = 1e9 * (scene.thickness + values)[order]
            axes.plot(x[order], line, color=MUTED, linewidth=1.0, linestyle=style, label=text)
        axes.legend(loc='upper right', fontsize=TEXT, frameon=False, labelcolor=INK, ncols=2)
        sheet.captions.append(f'Section of a strip; heights stretched x {_times(_nice(_stretch(axes, scene, sheet)))} '
                              f'against the length (about). {drawn}')
        sheet.captions += mass
        _notes(sheet, scene)
        return sheet
    lift, cmap = _lift(scene, thickest), _colormap(WAVE_COLORS)
    eta = np.atleast_2d(wave_values(scene, wave, wave.eta, phase, _azimuths(scene)))
    if scene.kind != 'outline':
        eta = eta[:1]
    rises = _rises(scene, wave, phase)
    moved, swaying = scene, ''
    if scene.solid_shapes is not None:
        swing = peak * np.asarray(wave.solid_amplitudes)
        factor, swaying = _sway(scene, _swing(scene, swing), peak, lift)
        moved = _swayed(scene, (swing * np.exp(1j * phase)).real, factor)
    axes, camera, scale = _show(sheet, moved, scene.thickness + peak * eta, lift, eta, cmap, (-1.0, 1.0), 'wave', rises)
    if wave.direction:
        _rim_arrow(axes, camera, scale, scene, lift * thickest, wave.direction)
    if scene.kind == 'planar' and scene.vortices:
        _vortices_on_wave(axes, camera, scale, moved, scene.thickness + peak * eta[0], lift)
        _vortex_legend(sheet, scene, marks_only=True)
    largest = max((float(np.abs(own).max()) for own in rises), default=0.0)
    beyond = f'{largest:.3g} x peak' if wave.amplitude is None else _number(largest * wave.amplitude, 'm', 3)
    bar = _bar(sheet, scene, 'wave', cmap, (-1.0, 1.0), 'height\nof wave\n/ its peak', (-1.0, -0.5, 0.0, 0.5, 1.0),
               f'up to {beyond}\nin corners')
    bar.ax.set_yticklabels(['-1', '-0.5', '0', '0.5', '1'])
    sheet.captions.append(f'Heights drawn x {_times(lift)}. {drawn}{swaying}'
                          + (' Grey: where the film ends.' if scene.kind != 'outline' and len(_rims(scene)) else '')
                          + _body_note(scene) + _corner_text(sheet, scene))
    sheet.captions += mass
    _notes(sheet, scene)
    return sheet


def _draw_flow(scene):
    if scene.kind == 'planar':
        return _draw_vortices(scene)
    speed = np.linalg.norm(scene.flow, axis=1)
    sheet = _Sheet('Steady flow of the film', [current.text for current in scene.currents]
                   + ([f"{len(scene.vortices)} vort{'ex' if len(scene.vortices) == 1 else 'ices'}"] if scene.vortices else [])
                   + [f'fastest {_number(speed[scene.film_nodes()].max(), "m/s")}'], _room(scene))
    lift, cmap = _lift(scene, scene.thickness_range()[1]), _colormap(SPEED_COLORS)
    limits = (0.0, float(speed[scene.film_nodes()].max()) or 1.0)
    heights, values = (np.tile(array, (len(_azimuths(scene)), 1)) for array in (scene.thickness, speed))
    axes, camera, scale = _show(sheet, scene, heights, lift, values, cmap, limits, 'speed')
    for current in scene.currents:
        around = np.sign(current.quanta) * np.radians(np.linspace(0.0, 300.0, 121))
        if scene.kind == 'outline':
            middle, reach = (0.0, 0.0), max(1.35 * current.radius, 0.45 * scene.positions[:, 0].max())
        else:
            middle, reach = current.center[:2], 1.35 * current.radius
        height = current.center[2] + 1.6 * lift * scene.thickness_range()[1]
        ring = np.column_stack([middle[0] + reach * np.cos(around), middle[1] + reach * np.sin(around),
                                np.full(len(around), height)])
        _arrow(axes, camera.project(ring)[:, :2] / scale)
    ways = scene.kind == 'surface' and _ways_over_faces(axes, camera, scale, scene, lift)
    _vortices_on_wave(axes, camera, scale, scene, scene.thickness, lift)
    _bar(sheet, scene, 'speed', cmap, limits, 'speed of\nthe flow\n(m/s)')
    sheet.captions.append(f'Film thickness drawn x {_times(lift)}. Arrows: sense of the flow'
                          + (' around the axis.' if scene.kind == 'outline' else '.')
                          + (' Vortices on the far side are not marked.' if scene.vortices or scene.kind != 'outline' else '')
                          + (f' Pinning sites ({len(scene.pins)}) are not marked.' if scene.pins else '')
                          + (' Coloured lines: ways of the vortices, where they are seen from here.' if ways else ''))
    _notes(sheet, scene, ('vibrates', 'masses', 'velocity', 'moments'))
    return sheet


def _arrow(axes, line, color=INK, width=1.6, head=11, zorder=12):
    """A line (k, 2) with an arrow head that follows it: tip at its end, the middle of the base on the line too; white
    behind both. head: length [pt] of about twice the drawn one, as in matplotlib. Limits and size of the axes, whose
    two scales are equal, must be set."""
    from matplotlib.patches import Polygon
    line, unit = np.asarray(line, dtype=np.float64), _points(axes)
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    left = np.append(np.cumsum(steps[::-1])[::-1], 0.0)                         # way to the end, falling
    length = min(0.62 * head * unit, 0.6 * left[0])
    base = np.array([np.interp(length, left[::-1], line[::-1, axis]) for axis in (0, 1)])
    along = line[-1] - base
    across = 0.42 * np.array([-along[1], along[0]])
    shaft = np.vstack([line[left > length], base + 0.2 * along])
    wedge = np.stack([line[-1], base + across, base - across])
    style = {'solid_capstyle': 'butt', 'solid_joinstyle': 'round', 'clip_on': axes.axison}   # cut by a frame only
    axes.plot(*shaft.T, color='white', linewidth=width + 1.8, zorder=zorder, **style)
    axes.add_patch(Polygon(wedge, facecolor='white', edgecolor='white', linewidth=2.0, joinstyle='round',
                           clip_on=axes.axison, zorder=zorder))
    axes.plot(*shaft.T, color=color, linewidth=width, zorder=zorder + 0.1, **style)
    axes.add_patch(Polygon(wedge, facecolor=color, edgecolor='none', clip_on=axes.axison, zorder=zorder + 0.1))


def _rim_arrow(axes, camera, scale, scene, high, sense):
    """An arrow along the rim of the film nearest to the viewer, the way a wave runs; high: drawn height of the
    film."""
    middle, planar = scene.middle, scene.kind == 'planar'
    away = scene.positions[:, :2] - middle[:2]
    outer = np.linalg.norm(away, axis=1).argmax()
    reach = np.linalg.norm(away[outer]) + (0.0 if planar else 1.05 * high)
    around = np.radians(camera.azimuth + sense * np.linspace(-26.0, 26.0, 61))
    height = 0.5 * high if planar else scene.positions[outer, 2]
    ring = middle + np.column_stack([reach * np.cos(around), reach * np.sin(around),
                                     np.full(len(around), height - middle[2])])
    _arrow(axes, camera.project(ring)[:, :2] / scale, width=2.0, head=13)


def _vortices_on_wave(axes, camera, scale, scene, height, lift, size=1.0):
    """Small marks, `size` x their usual one, of the vortices on the raised film at heights (n,) [m]; the arrows lie in
    the film."""
    from scipy.spatial import cKDTree
    ring = 17.0 * size * _points(axes) * scale
    for vortex in scene.vortices:
        if not np.isfinite(vortex.position).all():
            continue
        spot = vortex.position
        if scene.kind == 'outline':                                             # the film is given at one angle
            spot = np.array([np.hypot(*spot[:2]), 0.0, spot[2]])
        sign, node = 1 if vortex.quanta > 0 else -1, cKDTree(scene.positions).query(spot)[1]
        place = vortex.position + lift * height[node] * (
            vortex.normal if scene.kind == 'outline' else scene.normals[node])
        around = sign * np.radians(np.linspace(20.0, 290.0, 61))
        up = vortex.normal
        if scene.kind != 'planar' and up @ camera.axes[2] <= 0.0:
            continue
        first = np.eye(3)[np.argmin(np.abs(up))]                                # of the film's plane: x where it is flat
        first = first - (first @ up) * up
        first /= np.linalg.norm(first)
        turn = place + ring * (np.cos(around)[:, None] * first + np.sin(around)[:, None] * np.cross(up, first))
        _arrow(axes, camera.project(turn)[:, :2] / scale, width=1.2, head=8)
        _vortex_mark(axes, camera.project(place)[:2] / scale, vortex.quanta, 14.5 * size)


def _ways_over_faces(axes, camera, scale, scene, lift) -> bool:
    """The ways of the vortices over the faces of a solid, on the raised film where it looks at the viewer; True: any."""
    from scipy.spatial import cKDTree
    tree, moved = cKDTree(scene.positions), [vortex for vortex in scene.vortices if vortex.path is not None]
    for vortex in moved:
        path = np.asarray(vortex.path, dtype=np.float64)
        there = np.isfinite(path).all(axis=1)
        nodes = tree.query(np.where(there[:, None], path, 0.0))[1]
        line = camera.project(path + lift * scene.thickness[nodes, None] * scene.normals[nodes])[:, :2] / scale
        line[~there | (scene.normals[nodes] @ camera.axes[2] <= 0.0)] = np.nan
        for color, width, order in (('white', 2.8, 11.0), (VORTEX_COLORS[1 if vortex.quanta > 0 else -1], 1.4, 11.1)):
            axes.plot(*line.T, color=color, linewidth=width, solid_joinstyle='round', clip_on=axes.axison, zorder=order)
    return bool(moved)


def _vortex_mark(axes, place, quanta, large=14.5):
    axes.plot(*place, marker='o' if quanta > 0 else 's', markersize=large if quanta > 0 else 0.88 * large,
              color=VORTEX_COLORS[1 if quanta > 0 else -1], markeredgecolor='white', markeredgewidth=1.2,
              clip_on=axes.axison, zorder=14)
    if large < 12.0:                           # no room for the number at a size that can be read
        return
    axes.text(*place, f'{quanta:+d}', ha='center', va='center_baseline', fontsize=TEXT, weight='bold',
              color=INK, zorder=15)


def _triangles(scene, scale, flow=None):
    """Film nodes and cells in the drawing plane, images behind mirror planes included, with the flow (None: the
    scene's) there."""
    if flow is None:
        flow = np.zeros_like(scene.positions) if scene.flow is None else scene.flow
    points, cells, parts = scene.positions, scene.cells, flow
    for mirror in scene.mirrors:
        image, turned_flow = points.copy(), parts.copy()
        image[:, mirror.axis] = 2.0 * mirror.position - image[:, mirror.axis]
        turned_flow[:, mirror.axis] *= -1.0
        cells = np.concatenate([cells, cells[:, ::-1] + len(points)])
        points, parts = np.concatenate([points, image]), np.concatenate([parts, turned_flow])
    return points[:, :2] / scale, cells, parts[:, :2]


def _plan_axes(sheet, scene, place, points, scale, window=None):
    """Axes of a view from above with the bodies; returns (axes, half the larger side in drawing units). window: middle
    (2,) and half the side of a square part of it instead of the whole film."""
    from matplotlib.collections import LineCollection, PolyCollection
    low, high = points.min(axis=0), points.max(axis=0)
    middle, half = 0.5 * (low + high), (0.54 if scene.vortices else 0.52) * (high - low)       # room for their marks
    axes = sheet.axes(*place, frame=window is not None)
    if window is not None:
        middle, half = window[0], np.full(2, window[1])
        axes.set_xticks([])
        axes.set_yticks([])
    axes.set_aspect('equal')
    axes.set_xlim(middle[0] - half[0], middle[0] + half[0])
    axes.set_ylim(middle[1] - half[1], middle[1] + half[1])
    for body in scene.bodies:
        places = np.asarray(body.positions)[:, :2] / scale
        axes.add_collection(PolyCollection(places[body.cells], facecolors=body.color, edgecolors=body.color,
                                           linewidths=0.3))
        axes.add_collection(LineCollection(places[body.edges], colors=INK, linewidths=0.9, zorder=4,
                                           capstyle='round'))
    if any(body.whole for body in scene.bodies):                                # no edges of a cross-section
        _draw_rim(axes, points, _triangles(scene, scale)[1])
    return axes, float(half.max())


# ---- traps ----
def _raster(axes, mesh, values, steps=520) -> tuple:
    """(x, y, values (y, x)) of nodal values on a grid over axes, masked off the film."""
    from matplotlib.tri import LinearTriInterpolator
    x, y = np.linspace(*axes.get_xlim(), steps), np.linspace(*axes.get_ylim(), steps)
    return x, y, LinearTriInterpolator(mesh, values)(*np.meshgrid(x, y))


def _energy_map(axes, mesh, energy, light, limits, cmap, bright, width) -> tuple:
    """Energy (n,) in the units of limits over axes and, with light (n,), outlines round what is brighter than
    `bright`; hatched where the energy is not known; returns its _raster."""
    from matplotlib.collections import PolyCollection
    x, y, values = _raster(axes, mesh, energy)
    if mesh.mask is not None and mesh.mask.any():
        places = np.stack([mesh.x, mesh.y], axis=1)
        axes.add_collection(PolyCollection(places[mesh.triangles[mesh.mask]], facecolors='white', edgecolors=MUTED,
                                           linewidths=0.0, hatch='/////', zorder=1.4))
    axes.imshow(values, extent=(x[0], x[-1], y[0], y[-1]), origin='lower', cmap=cmap, vmin=limits[0], vmax=limits[1],
                interpolation='bilinear', zorder=1.5, aspect='equal')
    if light is not None:
        axes.contour(x, y, _raster(axes, mesh, light)[2], levels=[bright], colors=[LIGHT_COLOR], linewidths=width,
                     zorder=5)
    return x, y, values


def _shown_trap(scene):
    """(trap to enlarge, path (k, 2) of a vortex near it or None): where a vortex ends, else the deepest one."""
    for vortex in scene.vortices:
        if vortex.path is None:
            continue
        path = np.asarray(vortex.path)[:, :2]
        path = path[np.isfinite(path).all(axis=1)]
        near = [trap for trap in scene.traps if trap.sense in (0, np.sign(vortex.quanta))]
        if near:
            trap = min(near, key=lambda own: np.linalg.norm(own.position[:2] - path[-1]))
            if np.linalg.norm(trap.position[:2] - path[-1]) < 2.0 * np.linalg.norm(trap.pass_position - trap.position):
                return trap, path, vortex
    return scene.traps[0], None, None


def _draw_traps(scene):
    """Energy of one vortex over its place: the whole film from above and one trap enlarged."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.tri import Triangulation
    trap, path, vortex = _shown_trap(scene)
    own = scene.energy_of(trap)
    alike = [other for other in scene.traps if other.sense == trap.sense]
    deepest = alike[0]
    scale, unit = _unit(scene.size())
    points, cells, _ = _triangles(scene, scale)
    copies = len(points) // len(scene.positions)
    energy = np.tile((np.asarray(own.energy, dtype=np.float64) - own.bottom) / K_B, copies)
    light = None if scene.light is None else np.tile(scene.light, copies)
    known = np.isfinite(energy)
    mesh = Triangulation(*points.T, cells, mask=~known[cells].all(axis=1))
    lowest = min(_lowest(points, energy, other.position[:2] / scale, other.pass_position[:2] / scale)
                 for other in alike)
    limits = min(lowest, 0.0) - 0.02 * deepest.depth_kelvin, TRAP_RANGE * deepest.depth_kelvin
    cmap = _colormap(ENERGY_COLORS)
    cmap.set_under(ENERGY_BELOW)
    cmap.set_over(ENERGY_COLORS[-1])

    heat = deepest.depth_over_heat
    facts = [f"{len(alike)} trap{'s' * (len(alike) > 1)}" + {1: ' for counter-clockwise vortices',
                                                            -1: ' for clockwise vortices', 0: ''}[own.sense],
             f"{'the deepest:' if len(alike) > 1 else 'depth'} {deepest.depth_kelvin:.3g} K"
             + (f' = {heat:.3g} k_B T at {deepest.temperature:.3g} K' if math.isfinite(heat) else ''),
             *scene.holding_text(deepest).replace(', ', ',\n').splitlines()]       # cut at the comma
    sheet = _Sheet('Light holds vortices: bright repels, dark holds' if light is not None else
                   'Where the film holds a vortex', facts, 2.86)

    # ---- the whole film
    wide = 0.385
    whole, _ = _plan_axes(sheet, scene, (0.012, 1.0 - 2.13 / sheet.height, wide, 1.93 / sheet.height), points, scale)
    (left, right), (bottom, top) = whole.get_xlim(), whole.get_ylim()
    whole.set_ylim(bottom - 0.1 * max(right - left, top - bottom), top)         # room for the scale bar
    _energy_map(whole, mesh, energy, light, limits, cmap, BRIGHT, 0.5)
    _draw_rim(whole, points, cells)
    whole.set_title('whole film', fontsize=TEXT, color=INK, pad=3)
    _scale_bar(whole, scale, unit, 0.02, 0.015)
    bar = sheet.axes(0.035, 0.40 / sheet.height, wide - 0.045, 0.11 / sheet.height, frame=True)
    marks = sheet.figure.colorbar(ScalarMappable(Normalize(*limits), cmap), cax=bar, orientation='horizontal',
                                  extend='both', extendfrac=0.09)
    step = _nice(limits[1] / 2.0)
    marks.set_ticks(np.arange(0.0, limits[1] * 1.001, step))
    marks.outline.set_color(FAINT)
    marks.outline.set_linewidth(0.7)
    bar.tick_params(colors=MUTED, labelsize=TEXT, width=0.6, length=3)
    bar.annotate('energy of a vortex (K)', (0.5, 1.0), (0, 4), xycoords='axes fraction', textcoords='offset points',
                 fontsize=TEXT, color=INK, ha='center', va='bottom')
    for share, text, side in ((0.0, 'held', 'left'), (1.0, 'pushed out', 'right')):
        bar.annotate(text, (share, 0.0), (0, -17), xycoords='axes fraction', textcoords='offset points', fontsize=TEXT,
                     color=INK, ha=side, va='top')

    # ---- one trap
    place, out = trap.position[:2] / scale, trap.pass_position[:2] / scale
    reach = 1.3 * np.linalg.norm(out - place)
    shown = [place, out]
    if light is not None:                      # up to the next bright spot
        bright = points[light > 0.97]
        shown.append(bright[np.linalg.norm(bright - place, axis=1).argmin()])
    if path is not None:
        shown += list(path / scale)
    shown = np.array(shown)
    middle = 0.5 * (shown.min(axis=0) + shown.max(axis=0))
    middle, half = _window(points, middle, max(0.62 * float(np.ptp(shown, axis=0).max()), reach))
    size = 2.6
    axes, _ = _plan_axes(sheet, scene, (0.42, 1.0 - (0.2 + size) / sheet.height, size / sheet.width,
                                        size / sheet.height), points, scale, (middle, half))
    x, y, values = _energy_map(axes, mesh, energy, light, limits, cmap, BRIGHT, 2.0)
    base = _lowest(points, energy, place, out)
    depth = (scene.pass_energy(trap) - own.bottom) / K_B - base                         # on the map, as the colours
    _draw_rim(axes, points, cells)
    values = _around(x, y, values, place, base + 2.2 * depth)
    axes.contour(x, y, values, levels=base + depth * np.array([0.25, 0.5, 0.75, 1.5, 2.0]), colors='white',
                 linewidths=0.6, zorder=4)
    axes.contour(x, y, values, levels=[base + depth], colors='white', linewidths=1.5, linestyles='dashed', zorder=4)
    axes.set_title('one trap enlarged', fontsize=TEXT, color=INK, pad=3)
    whole.add_patch(_frame(middle, half))
    if path is not None:
        color = VORTEX_COLORS[1 if vortex.quanta > 0 else -1]
        way, gap = _way(vortex, scale)
        _draw_way(axes, way, gap, color, 1.8)
        axes.plot(*way[0], marker='o', markersize=7, color='white', markeredgecolor=color, markeredgewidth=1.8,
                  zorder=10)
        axes.plot(*way[-1], marker='o', markersize=13, color=color, markeredgecolor='white', markeredgewidth=1.2,
                  zorder=11)
    style = {'linestyle': 'none', 'markeredgecolor': INK, 'zorder': 12}
    passes = np.array([other.pass_position[:2] / scale for other in alike])
    inside = (np.abs(passes - middle) < half).all(axis=1)
    axes.plot(*passes[inside].T, marker='D', markersize=6.5, color='white', markeredgewidth=1.2, **style)
    places = np.array([other.position[:2] / scale for other in alike])
    inside = (np.abs(places - middle) < half).all(axis=1)
    _trap_marks(axes, places[inside])
    _scale_bar(axes, scale, unit, 0.04, 0.035)

    sheet.marks = [_trap_key(),
                   Line2D([], [], marker='D', markersize=6.5, color='white', markeredgecolor=INK, linestyle='none',
                          label='pass: the way out')]
    if light is not None:
        sheet.marks.append(Line2D([], [], color=LIGHT_COLOR, linewidth=2.0, label='bright spot of the light'))
    if path is not None:
        key = {'marker': 'o', 'markevery': [1], 'markersize': 7,
               **_path_key([vortex], 'path of a vortex, dot: its end')}
        sheet.marks.append(Line2D([], [], color=VORTEX_COLORS[1 if vortex.quanta > 0 else -1], linewidth=2.0, **key))
    sheet.captions.append('Energy / k_B of one vortex placed there, above that in the deepest trap. Grey: lower still, '
                          'where the edge pulls it off the film.' + ('' if known.all() else ' Hatched: not known.')
                          + ' Dashed: as high as the pass.')
    if light is not None:
        sheet.captions[-1] += ' Bright light makes the film thicker, and a vortex costs more energy in thicker film.'
    if not trap.number:
        sheet.captions.append('The enlarged trap is not in the trap table: its places are estimates.')
    sheet.captions += [note.rstrip('.') + '.' for note in own.notes if 'listed' not in note]    # all are drawn here
    return sheet


def _window(points, middle, half) -> tuple:
    """(middle (2,), half its side) of a square, moved and cut so that it does not leave the film points (n, 2)."""
    low, high = points.min(axis=0), points.max(axis=0)
    centre, half = 0.5 * (low + high), min(half, 0.5 * float((high - low).max()))
    return np.clip(middle, np.minimum(low + half, centre), np.maximum(high - half, centre)), half


def _draw_rim(axes, points, cells):
    """The edges of the film."""
    from matplotlib.collections import LineCollection
    ends, times = np.unique(np.sort(cells[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
    axes.add_collection(LineCollection(points[ends[times == 1]], colors=INK, linewidths=0.9, zorder=6,
                                       capstyle='round'))


def _frame(middle, half):
    from matplotlib.patches import Rectangle
    return Rectangle(middle - half, 2.0 * half, 2.0 * half, fill=False, edgecolor=INK, linewidth=1.2, zorder=9)


def _trap_marks(axes, places, size=6.5):
    for color, width, zorder in ((INK, 0.55 * size, 12), ('white', 0.26 * size, 12.5)):
        axes.plot(*places.T, marker='x', markersize=size, markeredgecolor=color, markeredgewidth=width,
                  linestyle='none', zorder=zorder)


def _trap_key():
    from matplotlib.lines import Line2D
    return Line2D([], [], marker='x', markersize=7, color=INK, markeredgewidth=1.8, linestyle='none', label='trap')


def _around(x, y, values, place, top):
    """The raster masked outside the connected part below `top` that holds the place."""
    from scipy.ndimage import label
    parts, _ = label(np.ma.filled(values, np.inf) < top)
    at = parts[np.abs(y - place[1]).argmin(), np.abs(x - place[0]).argmin()]
    return np.ma.masked_where(parts != at, values)


def _lowest(points, energy, place, out) -> float:
    """Energy at the bottom of a trap on the map: the lowest value within half the way to its pass."""
    near = np.linalg.norm(points - place, axis=1)
    inside = near <= max(0.5 * np.linalg.norm(out - place), near.min() * 1.001)
    return float(np.nanmin(energy[inside]))


def _speed_colors(scene, flows) -> tuple:
    """(norm, colormap, tick values) of the speed of flows (.., c) on a logarithmic scale, capped at the sound speed."""
    from matplotlib.colors import LogNorm
    speed = np.linalg.norm(flows, axis=-1)
    top = min(float(speed.max()), scene.critical_speed or np.inf)
    bottom = max(float(np.quantile(speed, 0.02)), 1e-3 * top)
    ticks = [step * 10.0 ** power for power in range(-12, 4) for step in (1, 2, 5)
             if bottom <= step * 10.0 ** power <= top and (step == 1 or top < 30.0 * bottom)]
    return LogNorm(bottom, top, clip=True), _colormap(SPEED_COLORS[:5]), ticks


def _flow_map(axes, points, cells, flow, colors, density=0.85):
    """Speed in grey with streamlines."""
    from matplotlib.tri import LinearTriInterpolator, Triangulation
    norm, cmap, _ = colors
    mesh = Triangulation(*points.T, cells)
    speed = np.clip(np.linalg.norm(flow, axis=1), norm.vmin, norm.vmax)
    axes.tripcolor(mesh, speed, norm=norm, cmap=cmap, shading='gouraud', rasterized=True)
    (left, right), (bottom, top) = axes.get_xlim(), axes.get_ylim()
    side = 220 / max(right - left, top - bottom)
    x, y = (np.linspace(low, high, max(int(side * (high - low)), 24)) for low, high in ((left, right), (bottom, top)))
    u, v = (LinearTriInterpolator(mesh, flow[:, axis])(*np.meshgrid(x, y)) for axis in (0, 1))
    axes.streamplot(x, y, u, v, density=density, color='#3c3b37', linewidth=0.6, arrowsize=0.7,
                    arrowstyle='-|>', zorder=3)


def _speed_bar(sheet, colors, **more):
    norm, cmap, ticks = colors
    bar = sheet.color_bar(cmap, None, 'speed of\nthe flow\n(m/s)', ticks, norm, **more)
    bar.ax.set_yticklabels([f'{tick:.0e}'.replace('e-0', 'e-') if tick < 9e-4 else f'{tick:g}' for tick in ticks])
    sheet.captions.append('Colour: speed on a logarithmic scale; lines: the way the helium flows.')


def _pins_and_currents(axes, scene, scale, size, quanta=None):
    """Rings of the pins, and per current its sense and quanta (c,) (None: those of the scene)."""
    from matplotlib.patches import Circle
    for pin in scene.pins:
        axes.add_patch(Circle(pin.position[:2] / scale, max(pin.radius / scale, 6.5 * _points(axes)), fill=False,
                              edgecolor=INK, linewidth=1.3, linestyle=(0, (2, 1.4)), zorder=8))
    for number, current in enumerate(scene.currents):
        own = int(current.quanta if quanta is None else quanta[number])
        if not own:
            continue
        around = np.sign(own) * np.radians(np.linspace(-60.0, 210.0, 91))
        reach = max(0.66 * current.radius, 11.0 * _points(axes) * scale)          # round the number
        ring = current.center[:2] + reach * np.column_stack([np.cos(around), np.sin(around)])
        if current.radius / scale > 0.05 * size:
            _arrow(axes, ring / scale, width=1.4, head=9)
        axes.text(*(current.center[:2] / scale), f'{own:+d}', ha='center', va='center', fontsize=TEXT,
                  color=INK, weight='bold', zorder=13)


def _draw_vortices(scene):
    scale, unit = _unit(scene.size())
    points, cells, flow = _triangles(scene, scale)
    count = len(scene.vortices)
    pinned = sum(vortex.pinned for vortex in scene.vortices)
    facts = [f"{count or 'no'} {'vortex' if count == 1 else 'vortices'}"
             + (', pinned' if count and pinned == count else f', {pinned} of them pinned' if pinned else '')]
    facts += [current.text for current in scene.currents if current.quanta]
    sheet, span = _Sheet('Vortices and flow of the film', facts, 3.6), np.ptp(points, axis=0)
    share = min(0.79, 0.98 * sheet.height / sheet.width * span[0] / span[1])
    axes, size = _plan_axes(sheet, scene, (0.01 + 0.5 * (0.79 - share), 0.0, share, 1.0), points, scale)
    if flow.any():
        colors = _speed_colors(scene, flow)
        _flow_map(axes, points, cells, flow, colors)
        _speed_bar(sheet, colors)
    _pins_and_currents(axes, scene, scale, size)
    for vortex in scene.vortices:
        _draw_vortex(axes, vortex, scale, size)
    _vortex_legend(sheet, scene)
    _scale_bar(axes, scale, unit, 0.03, 0.015)
    moving = [vortex for vortex in scene.vortices if vortex.path is not None and np.isfinite(vortex.position).all()]
    if moving:
        moment = 'end' if any(_at_end(vortex) for vortex in moving) else 'start'
        sheet.captions.append(f'Vortex marks and flow: at the {moment} of the paths.')
    _notes(sheet, scene, ('vibrates', 'masses', 'velocity of', 'moments', 'below'), paths=True)
    return sheet


def _state_text(scene, held, places) -> str:
    """What holds the vortices (v,) at places (v, 3) of a moment: 'held at start', 'in a light trap', '2 free, 1
    pinned'."""
    there = held[held != ABSENT]
    if not len(there):
        return 'no vortex'
    trapped = sum(own == FREE and scene.trap_holding(place, vortex.quanta) is not None
                  for vortex, own, place in zip(scene.vortices, held, places))
    trap = 'in a trap' if scene.light is None else 'in a light trap'
    if len(there) == 1:
        return (trap if trapped else 'free' if there[0] == FREE else 'held, rough wall' if there[0] == ROUGH
                else f"held at '{scene.pins[there[0]].label}'")
    free = int((there == FREE).sum())
    counts = ((free - trapped, 'free'), (trapped, trap), (len(there) - free, 'pinned'))
    return ', '.join(f'{number} {text}' for number, text in counts if number)


def _draw_moving(scene):
    """The flow while the vortices move, at four moments a like part of their way apart; where they move little against
    the size of the film, in a window round their ways, with a small map of the whole film."""
    states = scene.moving_flow
    chosen = np.unique(np.linspace(0, len(states.times) - 1, 4).round().astype(int))
    scale, unit = _unit(scene.size())
    seconds, second = time_unit(float(states.times[-1]) or 1.0)
    second = second if second.isascii() else 'u' + second[1:]
    maps = [_triangles(scene, scale, states.velocity[index]) for index in chosen]
    points, cells, _ = maps[0]
    known = not any(vortex.path_gap is not None for vortex in scene.vortices)            # the way between the places
    moved = max(np.nansum(np.linalg.norm(np.diff(vortex.path, axis=0), axis=1))
                for vortex in scene.vortices if vortex.path is not None)
    sheet = _Sheet('Moving vortices', [f'{states.times[0] / seconds:.3g} to {states.times[-1] / seconds:.3g} {second}',
                                       *([f'longest way {_number(moved, "m", 3)}'] * known)], 4.05)
    ways = np.concatenate([np.asarray(vortex.path)[:, :2] for vortex in scene.vortices if vortex.path is not None])
    low, high = np.nanmin(ways, axis=0) / scale, np.nanmax(ways, axis=0) / scale
    window, shown, near = None, np.ones(len(points), dtype=bool), cells
    if (high - low).max() < SHORT_WAY * np.ptp(points, axis=0).max():
        window = _window(points, 0.5 * (low + high), 0.8 * float((high - low).max()))
        shown = (np.abs(points - window[0]) < 1.1 * window[1]).all(axis=1)
        near = cells[shown[cells].any(axis=1)]
    colors = _speed_colors(scene, np.concatenate([flow[shown] for _, _, flow in maps]))
    for number, (index, (_, _, flow)) in enumerate(zip(chosen, maps)):
        column, row = number % 2, number // 2
        axes, size = _plan_axes(sheet, scene, (0.005 + 0.41 * column, 0.50 * (1 - row), 0.395, 0.44), points, scale,
                                window)
        _flow_map(axes, points, near, flow, colors, density=0.5)
        _pins_and_currents(axes, scene, scale, size, states.current_quanta[index])
        for vortex, place in zip(scene.vortices, states.positions[index]):
            _draw_vortex(axes, vortex, scale, size, place, states.times[index])
        state = _state_text(scene, states.held[index], states.positions[index])
        axes.set_title(f't = {states.times[index] / seconds:.3g} {second}: {state}',
                       fontsize=TEXT, color=INK, pad=3 if window is not None else 7)
        if window is not None and scene.traps:
            _trap_marks(axes, np.array([trap.position[:2] / scale for trap in scene.traps]))
        if not number:
            starts = states.positions[index][:, :2] / scale                    # the bar on the side without them
            left = window is None or not (starts < window[0] - [0.1 * window[1], 0.3 * window[1]]).all(axis=1).any()
            _scale_bar(axes, scale, unit, 0.03 if left else 0.72, 0.03 if window else 0.015)
    _speed_bar(sheet, colors, floor=0.0 if window is None else 0.26)
    _vortex_legend(sheet, scene)
    if window is not None:
        side = 0.15
        whole, _ = _plan_axes(sheet, scene, (0.835, 0.04, side, side * sheet.width / sheet.height), points, scale)
        _draw_rim(whole, points, cells)
        whole.add_patch(_frame(*window))
        sheet.figure.text(0.835 + 0.5 * side, 0.05 + side * sheet.width / sheet.height, 'whole film', fontsize=TEXT,
                          color=INK, ha='center', va='bottom')
        sheet.captions.append(f'A window {_number(2.0 * window[1] * scale, "m", 3)} wide round the paths: the frame in '
                              'the small map.')
        sheet.marks += [_trap_key()] * bool(scene.traps)
    _notes(sheet, scene, ('vibrates', 'masses', 'velocity of', 'moments of the run', 'below'), paths=True)
    return sheet


def _at_end(vortex) -> bool:
    """Whether the mark of a moving vortex shows it at the end of its path (a run in time) and not at the start."""
    path = np.asarray(vortex.path)
    path = path[np.isfinite(path).all(axis=1)]
    return bool(np.linalg.norm(vortex.position - path[-1]) < np.linalg.norm(vortex.position - path[0]))


def _way(vortex, scale) -> tuple:
    """(places (k, 2) of its path in the unit of the figure, (k,) bool: no line from the place before)."""
    path = np.asarray(vortex.path)[:, :2] / scale
    there = np.isfinite(path).all(axis=1)
    gap = np.zeros(len(path), dtype=bool) if vortex.path_gap is None else np.asarray(vortex.path_gap) != 0
    return path[there], gap[there]


def _path_key(vortices, text) -> dict:
    """Legend of the paths: with gaps in one of them also its dots."""
    if all(vortex.path_gap is None for vortex in vortices):
        return {'label': text}
    return {'label': 'its path; dots: places', 'marker': 'o', 'markersize': 3.2, 'markevery': None}


def _draw_way(axes, path, gap, color, width) -> None:
    """The line of a path, cut at its gaps; a place with a gap on both sides is a dot."""
    cut = np.flatnonzero(gap)
    line = np.insert(path, cut, np.nan, axis=0)
    dots = path[gap & np.append(gap[1:], True)]
    for own, wide, order in (('white', 2.0 * width, 9), (color, width, 9.5)):
        axes.plot(*line.T, color=own, linewidth=wide, zorder=order, solid_capstyle='round')
        axes.plot(*dots.T, linestyle='none', marker='o', markersize=1.6 * wide, markeredgewidth=0.0, color=own,
                  zorder=order)


def _draw_vortex(axes, vortex, scale, size, place=None, time=None):
    """Mark of one vortex: colour and shape by its sense, its quanta, an arrow the way it turns, its path. place (3,)
    [m] and time [s]: there and with the path so far, instead of the place of the scene and the whole path."""
    sign = 1 if vortex.quanta > 0 else -1
    color, mark = VORTEX_COLORS[sign], vortex.position if place is None else place
    if vortex.path is not None:
        path, gap = _way(vortex, scale)
        if time is not None:
            there = np.asarray(vortex.path_times)[np.isfinite(vortex.path).all(axis=1)] <= time
            path, gap = path[there], gap[there]
        new = gap | np.append(True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6 * size)[:len(path)]
        path, gap = path[new], gap[new]
        _draw_way(axes, path, gap, color, 2.0)
        path = path[np.flatnonzero(np.append(True, gap[1:]))[-1]:] if len(path) else path        # joined with the end
        if time is None and len(path) > 1:
            if _at_end(vortex):                                                 # the mark hides the end of the line
                path = path[:max(2 * len(path) // 3, 2)]
            moved = np.linalg.norm(path - path[-1], axis=1) > 0.05 * size
            if moved.any():
                _arrow(axes, path[np.flatnonzero(moved)[-1]:], color=color, width=2.0, head=15, zorder=10)
    if not np.isfinite(mark).all():
        if vortex.path is not None and len(path):
            axes.plot(*path[-1], **_gone_mark(color))
        return
    place = mark[:2] / scale
    around = sign * np.radians(np.linspace(20.0, 290.0, 61))
    _arrow(axes, place + 11.5 * _points(axes) * np.column_stack([np.cos(around), np.sin(around)]), width=1.2, head=8)
    _vortex_mark(axes, place, vortex.quanta)


def _gone_mark(color) -> dict:
    """The last place of a vortex that has left the film or met its opposite."""
    return {'marker': 'X', 'linestyle': 'none', 'markersize': 9, 'color': color, 'markeredgecolor': 'white',
            'zorder': 10}


def _vortex_legend(sheet, scene, marks_only=False):
    from matplotlib.lines import Line2D
    marks, signs = [], {1 if vortex.quanta > 0 else -1 for vortex in scene.vortices}
    for sign, shape, text in ((1, 'o', 'counter-clockwise'), (-1, 's', 'clockwise')):
        if sign in signs:
            marks.append(Line2D([], [], marker=shape, linestyle='none', markersize=9, color=VORTEX_COLORS[sign],
                                markeredgecolor='white', label=f'vortex, {text}'))
    if not marks_only and any(vortex.path is not None for vortex in scene.vortices):
        marks.append(Line2D([], [], color=VORTEX_COLORS[1 if 1 in signs else -1], linewidth=2.0,
                            **_path_key(scene.vortices, 'its path')))
        if any(vortex.path is not None and np.isnan(vortex.path[-1]).any() for vortex in scene.vortices):
            marks.append(Line2D([], [], label='vortex gone from here',
                                **_gone_mark(VORTEX_COLORS[1 if 1 in signs else -1])))
    if scene.pins and not marks_only:
        marks.append(Line2D([], [], marker='o', linestyle='none', markersize=11, markerfacecolor='none',
                            markeredgecolor=INK, markeredgewidth=1.2, label='pinning site (not to scale)'))
    sheet.marks = marks


def _at_time(scene, time):
    """The scene with its vortices where they are at a time [s] of the run; NaN: not there."""
    vortices = [own if own.path is None else
                replace(own, position=np.asarray(own.path)[np.abs(np.asarray(own.path_times) - time).argmin()])
                for own in scene.vortices]
    return replace(scene, vortices=vortices)


def _draw_time(scene):
    states = scene.snapshots
    chosen = np.unique(np.linspace(0, len(states.times) - 1, min(MOMENTS, len(states.times))).round().astype(int))
    scale, unit = time_unit(float(states.times[-1]) or 1.0)
    unit = unit if unit.isascii() else 'u' + unit[1:]
    change = np.asarray(states.thickness, dtype=np.float64)[chosen] - scene.thickness
    film = scene.film_nodes()
    peak = float(np.abs(change[:, film]).max()) or 1e-12
    sheet = _Sheet('Film in motion', [f'{states.times[0] / scale:.4g} to {states.times[-1] / scale:.4g} {unit}',
                                      f'largest change {_number(peak, "m")}'], 4.2)
    labels = [f't = {states.times[index] / scale:.3g} {unit}' for index in chosen]
    thickest = float((scene.thickness + change)[:, film].max())
    if scene.kind == 'strip':
        height, rest = 0.9 / len(chosen), scene.thickness[film]
        near = peak < 0.25 * rest.min()                                         # else the wave is lost in the thickness
        low = 1e9 * (rest.min() - 1.4 * peak) if near else None
        top = 1e9 * (rest.max() + 1.7 * peak) if near else 1.25e9 * thickest
        for row, (delta, label) in enumerate(zip(change, labels)):
            axes, x = _strip_axes(sheet, (0.14, 1.0 - (row + 1) * height, 0.83, 0.82 * height), scene,
                                  top, label=False, low_nm=low)
            _strip_film(axes, scene, x, scene.thickness + delta)
            axes.axhline(1e9 * float(np.median(scene.thickness)), color=MUTED, linewidth=0.7, linestyle=(0, (4, 3)))
            axes.text(0.99, 0.97, label, transform=axes.transAxes, ha='right', va='top', fontsize=TEXT, color=INK)
            if row < len(chosen) - 1:
                axes.set_xticklabels([])
        axes.set_xlabel(f'x ({_unit(scene.size())[1]})', fontsize=TEXT, color=INK)
        sheet.figure.text(0.025, 0.55, 'height above the solid (nm)', rotation=90, va='center', fontsize=TEXT,
                          color=INK)
        sheet.captions.append(f'Section of a strip; heights stretched x {_times(_nice(_stretch(axes, scene, sheet)))} '
                              'against the length (about). Dashed: the film at rest.'
                              + (' Only the top of the film is shown: the solid lies at 0.' if near else ''))
        return sheet
    lift, cmap = _lift(scene, thickest), _colormap(WAVE_COLORS)
    marked = scene.kind == 'planar' and bool(scene.vortices)
    moved = [_at_time(scene, states.times[index]) if marked else scene for index in chosen]
    around, swaying = len(_azimuths(scene)), ''
    if scene.solid_shapes is not None:
        ways = np.asarray(states.solid_amplitudes)
        factor, swaying = _sway(scene, max(_swing(scene, own) for own in ways), peak, lift)
        moved = [_swayed(own, ways[index], factor) for own, index in zip(moved, chosen)]
    solids = _solid_surfaces(scene)
    pictures = [(solids if own.bodies is scene.bodies else _solid_surfaces(own))
                + _film_surfaces(own, np.tile(scene.thickness + delta, (around, 1)), lift,
                                 np.tile(delta, (around, 1)), cmap, (-peak, peak), 'wave')
                for own, delta in zip(moved, change)]
    camera = _camera(scene)
    window = _seen(camera, [surface for own in pictures for surface in own])
    columns, rows = 2, math.ceil(len(chosen) / 2)
    for number, (surfaces, label) in enumerate(zip(pictures, labels)):
        column, row = number % columns, number // columns
        place = 0.005 + 0.41 * column, 1.0 - (row + 1) / rows, 0.395, (0.85 if marked else 0.91) / rows   # marks: room
        axes, _, unit_scale = _show_body(sheet, scene, surfaces, place, camera, bar=number == 0, window=window)
        if marked:
            _vortices_on_wave(axes, camera, unit_scale, moved[number], scene.thickness + change[number], lift, 0.65)
        axes.annotate(label, (0.5, 1.0), (0, 8 if marked else 0), xycoords='axes fraction', textcoords='offset points',
                      ha='center', va='bottom', fontsize=TEXT, color=INK)
    _bar(sheet, scene, 'wave', cmap, (-1e9 * peak, 1e9 * peak), 'change of\nthickness\n(nm)')
    if marked:
        _vortex_legend(sheet, scene, marks_only=True)
    sheet.captions.append(f'Heights drawn x {_times(lift)}.{swaying}{_body_note(scene)}')
    _notes(sheet, scene, ('moments',))
    return sheet


_DRAWERS = {'thickness': _draw_thickness, 'traps': _draw_traps, 'flow': _draw_flow, 'moving': _draw_moving,
            'time': _draw_time}
