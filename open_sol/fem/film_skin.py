"""Film meshes without tetrahedra: second-order triangles on the faces of the drawn solids alone, in the data class of a
tetrahedron mesh. By external gmsh runs on the .geo text of fem.gmsh3d, or by turning the outline of round bodies."""
# Every face triangle carries one flat loose tetrahedron per side, only so that whatever reads faces, masks per element
# and regions of a TetrahedronMesh works unchanged (`TetrahedronMesh.film_only`). They fill nothing: no volume, no
# field between the faces. Their centroids lie LIFT x sqrt(area) off the bent face.
#
# gmsh runs `-2` with ElementOrder 2 (middle nodes on the exact faces), a tenth of a second each:
#   1  coarse: which faces and curves there are, how much they bend, where closed rings are;
#   2  the same text with planes through the axes of narrow closed rings: gmsh lays rows of elements only on faces with
#      3 or 4 sides, and a ring has none. A plane is a rectangle from inside the ring to a little outside it, at the
#      seam and across;
#   3  numbers of elements per curve (Transfinite Curve), rows on narrow bent faces (Transfinite Surface), a size on
#      other bent ones; again with smaller elements around holes, necks and bridges (narrow_nodes) and where an edge
#      line bends more than elsewhere (_tight_ends).
# Entity tags are those of the run before as long as only rows after the BooleanFragments row differ.
import math
import os
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .film_edges import refine_edges
from .mesh3d import build_tetrahedron_mesh, one_sided

TURN = math.pi / 6.0          # an element of a bent face turns by this at most: 3 across a quarter-round rim
KINK = 0.018                  # rad: two elements of a smooth edge line may meet at (even ones of TURN: 0.009)
AROUND = 12                   # elements around every closed edge line at least: 4 across a round hole
NARROW = 2.0                  # rows of long elements where they are more than this longer than wide, else even ones
CORNER = math.radians(40.0)   # the border of a face turns by more than this at a corner
LIFT = 0.02
OUTSIDE = 0                   # tag of the space around the solids (gmsh's start at 1)
REACHES = 6.0, 5.0, 4.0       # longest edges at a node, within one of which the faces must be one piece without a hole:
#                               what the map of the film around a moving vortex needs
BORDER = 15.0                 # N of them around it lie N / (2 pi) of them away in the map
_CHUNK = 256
ROUNDS = 6                    # runs that make holes, necks and bridges finer
FINER = 0.6                   # element size there against the run before
CLOSED = 1e-9                 # two outline ends this close (of the longest window side) are one
_TRIANGLE, _LINE, _POINT = 9, 8, 15                                # element types of a .msh file


# ---- faces of one gmsh run ----
@dataclass(eq=False)
class FaceMesh:
    """What `gmsh -2` wrote: nodes (n, 3) (normalised), triangles (m, 6) (corners, middles of ab, bc, ca), face (m,)
    surface tag, points {tag: node}, curves {tag: nodes along it, middles included}, bounds {surface tag: curve tags},
    volumes {tag: surface tags}."""
    nodes: np.ndarray
    triangles: np.ndarray
    face: np.ndarray
    points: dict
    curves: dict
    bounds: dict
    volumes: dict

    @cached_property
    def _rows(self) -> dict:
        order = np.argsort(self.face, kind='stable')
        tags, starts = np.unique(self.face[order], return_index=True)
        return dict(zip(tags.tolist(), np.split(order, starts[1:])))

    def rows(self, surface) -> np.ndarray:
        return self._rows.get(surface, np.zeros(0, dtype=np.int64))


def _corner_normals(nodes) -> np.ndarray:
    """(k, 3, 3) of nodes (k, 6, 3)."""
    a, b, c, ab, bc, ca = nodes.transpose(1, 0, 2)
    ways = []
    for corner, first, second, one, two in ((a, b, c, ab, ca), (b, c, a, bc, ab), (c, a, b, ca, bc)):
        ways.append(np.cross(4.0 * one - 3.0 * corner - first, 4.0 * two - 3.0 * corner - second))
    normals = np.stack(ways, axis=1)
    return normals / np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-300)


def read_face_mesh(path) -> FaceMesh:
    """FaceMesh of a .msh 4.1 ASCII file with second-order elements."""
    from .gmsh_io import node_index, read_msh_blocks, read_msh_entities
    tags, nodes, _, blocks = read_msh_blocks(path)
    index = node_index(tags)
    triangles = [(entity, index[rows]) for entity, kind, rows in blocks if kind == _TRIANGLE]
    if not triangles:
        raise RuntimeError('the mesh has no second-order triangles')
    curves = {entity: np.append(index[rows[:, [0, 2]]].ravel(), index[rows[-1, 1]])
              for entity, kind, rows in blocks if kind == _LINE}
    _, _, bounds, volumes = read_msh_entities(path)
    return FaceMesh(nodes, np.concatenate([rows for _, rows in triangles]),
                    np.concatenate([np.full(len(rows), entity, dtype=np.int64) for entity, rows in triangles]),
                    {entity: int(index[rows[0, 0]]) for entity, kind, rows in blocks if kind == _POINT},
                    curves, {tag: sorted({abs(curve) for curve in own} & set(curves)) for tag, own in bounds.items()},
                    {tag: sorted({abs(surface) for surface in own}) for tag, own in volumes.items()})


# ---- volumes: which side of a face, a place inside ----
def _crossings(starts, ways, corners) -> tuple:
    """(how often, how far to the first) rays (r, 3), unit ways, cross flat triangles (t, 3, 3)."""
    middle = corners.mean(axis=1)
    reach = ((corners - middle[:, None]) ** 2).sum(axis=2).max(axis=1)
    along = ways @ middle.T - np.einsum('rc,rc->r', starts, ways)[:, None]
    apart = (starts ** 2).sum(axis=1)[:, None] + (middle ** 2).sum(axis=1) - 2.0 * starts @ middle.T
    ray, own = np.nonzero(apart - along ** 2 <= reach * (1.0 + 1e-9) + 1e-12)
    a, ab, ac = corners[own, 0], corners[own, 1] - corners[own, 0], corners[own, 2] - corners[own, 0]
    across, away = np.cross(ways[ray], ac), starts[ray] - a
    turned = np.cross(away, ab)
    with np.errstate(divide='ignore', invalid='ignore'):
        size = 1.0 / np.einsum('kc,kc->k', across, ab)
        u, v = np.einsum('kc,kc->k', away, across) * size, np.einsum('kc,kc->k', turned, ways[ray]) * size
        far = np.einsum('kc,kc->k', turned, ac) * size
        hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (far > 1e-9)
    nearest = np.full(len(starts), np.inf)
    np.minimum.at(nearest, ray[hit], far[hit])
    return np.bincount(ray[hit], minlength=len(starts)), nearest


def _flat_pieces(mesh, rows) -> np.ndarray:
    """(4 k, 3, 3) flat triangles between the nodes of the second-order ones."""
    parts = np.array([(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)])
    return mesh.nodes[mesh.triangles[rows][:, parts]].reshape(-1, 3, 3)


def _open_edges(triangles) -> int:
    """Edges that an odd number of triangles share."""
    ends = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    return int((np.unique(ends, axis=0, return_counts=True)[1] % 2).sum())


def volume_sides(mesh, volume, surfaces) -> tuple:
    """(place (3,) well inside the volume, {surface tag: +1 the volume lies on the side its triangles' normals point to,
    -1 on the other}); RuntimeError when its faces do not close."""
    parts = [mesh.rows(surface) for surface in surfaces]
    rows = np.concatenate(parts)
    corners = mesh.triangles[rows][:, :3]
    gaps = _open_edges(corners)
    if gaps or not len(rows):
        raise RuntimeError(f'the faces around volume {volume} do not close ({gaps} edges of triangles have no partner):'
                           ' the drawing has a gap or a face that crosses itself there. Repair the solid in the CAD '
                           'program, or mesh the model with tetrahedra')
    own = np.repeat(np.arange(len(surfaces)), [len(part) for part in parts])
    ends = np.stack([corners, np.roll(corners, -1, axis=1)], axis=2).reshape(-1, 2)     # neighbours run through an edge
    edge_own, ahead = np.repeat(own, 3), ends[:, 0] < ends[:, 1]                    # in opposite ways when both normals
    order = np.lexsort(np.sort(ends, axis=1).T)                                     # point out
    one, other = order[::2], order[1::2]
    relative = np.where(ahead[one] != ahead[other], 1, -1)
    beside = {}
    for a, b, sign in np.unique(np.stack([edge_own[one], edge_own[other], relative], axis=1), axis=0).tolist():
        beside.setdefault(a, []).append((b, sign))
        beside.setdefault(b, []).append((a, sign))
    pieces, shell, signs = _flat_pieces(mesh, rows), np.full(len(surfaces), -1), np.zeros(len(surfaces), dtype=int)
    while (shell < 0).any():
        waiting = [int(np.argmin(shell))]
        shell[waiting[0]], signs[waiting[0]] = shell.max() + 1, 1
        while waiting:
            at = waiting.pop()
            for following, sign in beside[at]:
                if signs[following] == 0:
                    shell[following], signs[following] = shell[at], sign * signs[at]
                    waiting.append(following)
                elif signs[following] != sign * signs[at]:
                    raise RuntimeError(f'the outside of volume {volume} is not clear at surface {surfaces[at]}: faces '
                                       'of the drawing meet in one line, or a coarse mesh of them folds')
    for number in range(shell.max() + 1):                    # out of what the shell holds; a hole inside: the other way
        mine = np.repeat(shell[own] == number, 4)
        a, b, c = (pieces[mine] - pieces[mine][0, 0]).transpose(1, 0, 2)
        size = (np.repeat(signs[own], 4)[mine] * np.einsum('tc,tc->t', a, np.cross(b, c))).sum()
        inner = not mine.all() and holds(pieces[mine][0].mean(axis=0), pieces[~mine])
        signs[shell == number] *= (1 if size > 0.0 else -1) * (-1 if inner else 1)
    nodes = mesh.nodes[mesh.triangles[rows]]
    normals = np.cross(nodes[:, 4] - nodes[:, 3], nodes[:, 5] - nodes[:, 3])
    sizes = np.linalg.norm(normals, axis=1)
    largest = np.argsort(-sizes)[:60]
    ways = -(signs[own[largest]] / sizes[largest])[:, None] * normals[largest]
    middle = nodes[largest][:, 3:].mean(axis=1)
    times, far = _crossings(middle, ways, pieces)
    far = np.where(times % 2 == 1, far, 0.0)
    best = int(np.argmax(far))
    if not far[best] > 0.0:
        raise RuntimeError(f'no place inside volume {volume} found: its faces cross each other')
    return middle[best] + 0.5 * far[best] * ways[best], dict(zip(surfaces, (-signs).tolist()))


def holds(place, corners) -> bool:
    """Whether closed faces, flat triangles (t, 3, 3), hold a place: most of a few rays cross them an odd number of
    times."""
    turns = np.arange(15) + 0.5
    height, around = 1.0 - 2.0 * turns / 15.0, math.pi * (1.0 + math.sqrt(5.0)) * turns
    flat = np.sqrt(1.0 - height ** 2)
    ways = np.stack([flat * np.cos(around), flat * np.sin(around), height], axis=1)
    odd = int((_crossings(np.broadcast_to(place, ways.shape), ways, corners)[0] % 2).sum())
    if 5 <= odd <= 10:
        raise RuntimeError('it is not clear which side of the drawn faces a place lies on: a solid does not close')
    return odd > 10


# ---- how much faces and lines bend, elements per line ----
def _angles(first, second) -> np.ndarray:
    return 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(first - second, axis=-1), 0.0, 1.0))


def bend_size(mesh, surface) -> float:
    """Size of an element of a surface that turns by TURN [normalised]."""
    nodes, steepest = mesh.nodes[mesh.triangles[mesh.rows(surface)]], 0.0
    normals = _corner_normals(nodes)
    flat = np.cross(nodes[:, 1] - nodes[:, 0], nodes[:, 2] - nodes[:, 0])
    whole = (np.einsum('kpc,kc->kp', normals, flat) > 0.0).all(axis=1)       # a coarse triangle between two bent lines
    if whole.any():                                                          # may fold: no measure of the face
        nodes, normals = nodes[whole], normals[whole]
    for first, second, middle in ((0, 1, 3), (1, 2, 4), (2, 0, 5)):
        length = (np.linalg.norm(nodes[:, middle] - nodes[:, first], axis=1)
                  + np.linalg.norm(nodes[:, second] - nodes[:, middle], axis=1))
        steepest = max(steepest, float((_angles(normals[:, first], normals[:, second]) / length).max()))
    return TURN / steepest if steepest > 0.0 else math.inf


def _element_ways(mesh, curve) -> tuple:
    """Unit ways (n, 3) into the start and out of the end of every element of a curve."""
    nodes = mesh.nodes[mesh.curves[curve]]
    a, middle, b = nodes[:-2:2], nodes[1::2], nodes[2::2]
    starts, ends = 4.0 * middle - 3.0 * a - b, 3.0 * b + a - 4.0 * middle
    starts /= np.linalg.norm(starts, axis=1, keepdims=True)
    ends /= np.linalg.norm(ends, axis=1, keepdims=True)
    return starts, ends


def _curve_ways(mesh, curve) -> tuple:
    """(length, angle it turns by, unit way into its first end, out of its last)."""
    starts, ends = _element_ways(mesh, curve)
    turn = _angles(starts, ends).sum() + _angles(ends[:-1], starts[1:]).sum()
    length = np.linalg.norm(np.diff(mesh.nodes[mesh.curves[curve]], axis=0), axis=1).sum()
    return float(length), float(turn), starts[0], ends[-1]


def border_loops(mesh, surface) -> list:
    """[[(curve tag, forward)]] of a surface, each loop in order; a line that both sides of the face share (the seam of
    a ring, a line that ends inside the face) belongs to none."""
    rows = mesh.rows(surface)
    triangles = mesh.triangles[rows]
    used = np.bincount(triangles[:, 3:].ravel(), minlength=len(mesh.nodes))
    left = [curve for curve in mesh.bounds[surface] if used[mesh.curves[curve][1]] == 1]
    loops = []
    while left:
        loop, end = [(left[0], True)], mesh.curves[left[0]][-1]
        start = mesh.curves[left.pop(0)][0]
        while end != start:
            for number, curve in enumerate(left):
                nodes = mesh.curves[curve]
                if end in (nodes[0], nodes[-1]):
                    loop.append((curve, end == nodes[0]))
                    end = nodes[-1] if end == nodes[0] else nodes[0]
                    left.pop(number)
                    break
            else:
                raise RuntimeError(f'the border of surface {surface} does not close')
        loops.append(loop)
    return loops


def _sides(mesh, loop, ways) -> tuple:
    """([[(curve, forward)] of one side] in order, [corner node at the start of each]) of a loop: cut where it turns
    sharply."""
    def way(entry, last):
        curve, forward = entry
        start, end = ways[curve][2:]
        return (end if last else start) if forward else (-start if last else -end)
    count = len(loop)
    sharp = [number for number in range(count)
             if _angles(way(loop[number - 1], True), way(loop[number], False)) > CORNER]
    sides = [[loop[(begin + step) % count] for step in range((following - begin) % count or count)]
             for begin, following in zip(sharp, sharp[1:] + sharp[:1])]
    starts = [int(mesh.curves[loop[number][0]][0 if loop[number][1] else -1]) for number in sharp]
    return sides, starts


@dataclass
class Plan:
    """Rows after the BooleanFragments of the .geo text: counts {curve: elements}, rows {surface: (corner nodes, sides:
    [[(curve, forward)]])}, sizes
    {surface: element size}, rings [surfaces in rows that still have two or more border lines]."""
    counts: dict
    rows: dict
    sizes: dict
    rings: list


def plan_faces(mesh, surfaces, at_least=None) -> Plan:
    """Elements per line and rows of the faces to mesh; at_least {curve: elements} of an earlier round."""
    ways = {}
    counts, sizes, rows, rings = {}, {}, {}, []
    bends = {surface: bend_size(mesh, surface) for surface in surfaces}
    loops = {surface: border_loops(mesh, surface) for surface in surfaces}
    for surface in surfaces:
        for curve in mesh.bounds[surface]:
            if curve not in ways:
                ways[curve] = _curve_ways(mesh, curve)
                counts[curve] = max(len(mesh.curves[curve]) // 2, math.ceil(ways[curve][1] / TURN - 1e-3),
                                    (at_least or {}).get(curve, 0))
    for surface in surfaces:
        for loop in loops[surface]:
            whole = sum(ways[curve][0] for curve, _ in loop)
            for curve, _ in loop:
                counts[curve] = max(counts[curve], math.ceil(AROUND * ways[curve][0] / whole - 1e-6))
    pairs = []
    for surface in surfaces:
        bend, own = bends[surface], loops[surface]
        inside = [curve for loop in own for curve, _ in loop]
        if not inside:                                          # a whole sphere or torus
            sizes[surface] = bend
            continue
        longest = max(ways[curve][0] / counts[curve] for curve in inside)
        if longest <= NARROW * bend:
            sizes[surface] = bend
            continue
        if len(own) > 1:
            rings.append(surface)
            continue
        sides, corners = _sides(mesh, own[0], ways)
        if len(sides) not in (3, 4):
            sizes[surface] = bend
            continue
        rows[surface] = corners, sides
        names = [[curve for curve, _ in side] for side in sides]
        pairs += [(names[0], names[2]), (names[1], names[3])] if len(sides) == 4 else [names[:2], names[1:]]
    for _ in range(4 * len(pairs) + 1):                         # opposite sides need equal numbers
        uneven = False
        for one, other in pairs:
            first, second = (sum(counts[curve] for curve in side) for side in (one, other))
            if first != second:
                fewer = one if first < second else other
                longest = max(fewer, key=lambda curve: ways[curve][0] / counts[curve])
                counts[longest] += abs(first - second)
                uneven = True
        if not uneven:
            break
    else:
        raise RuntimeError('the rows of elements on narrow faces do not fit together')
    return Plan(counts, rows, sizes, rings)


# ---- closed rings ----
@dataclass
class _Ring:
    """Half planes from an axis: centre, along (unit), way (unit, to the first cut), reaches along it and the axis."""
    centre: np.ndarray
    along: np.ndarray
    way: np.ndarray
    radii: list
    heights: list


def ring_cuts(mesh, plan) -> list:
    """[(4, 3) corners] of rectangles through the axes of plan.rings: at the seam and across from it."""
    groups = []
    for surface in plan.rings:
        loops = border_loops(mesh, surface)
        loop = np.concatenate([mesh.curves[curve] for curve, _ in loops[0]])
        nodes = mesh.nodes[np.unique(loop)]
        centre = nodes.mean(axis=0)
        along = np.linalg.svd(nodes - centre)[2][2]
        along *= 1.0 if along[np.argmax(np.abs(along))] > 0.0 else -1.0
        way = mesh.nodes[loop[0]] - centre
        way -= (way @ along) * along
        way /= np.linalg.norm(way)
        places = mesh.nodes[np.unique(mesh.triangles[mesh.rows(surface)])] - centre
        height = places @ along
        radius = np.linalg.norm(places - height[:, None] * along, axis=1)
        inside = [curve for own in loops for curve, _ in own]
        margin = min(max(_curve_ways(mesh, curve)[0] / plan.counts[curve] for curve in inside), 0.5 * radius.min())
        ring = _Ring(centre, along, way, [radius.min() - margin, radius.max() + margin],
                     [height.min() - margin, height.max() + margin])
        for other in groups:
            apart = ring.centre - other.centre
            lift = float(apart @ other.along)
            one_axis = (min(abs(other.along @ along), abs(other.way @ way)) > 1.0 - 1e-6
                        and np.linalg.norm(apart - lift * other.along) < 1e-3 * radius.min())
            if one_axis and ring.radii[0] < other.radii[1] and other.radii[0] < ring.radii[1]:
                other.radii = [min(ring.radii[0], other.radii[0]), max(ring.radii[1], other.radii[1])]
                other.heights = [min(ring.heights[0] + lift, other.heights[0]),
                                 max(ring.heights[1] + lift, other.heights[1])]
                break
        else:
            groups.append(ring)
    return [np.array([ring.centre + sign * r * ring.way + z * ring.along for r, z in (
        (ring.radii[0], ring.heights[0]), (ring.radii[1], ring.heights[0]),
        (ring.radii[1], ring.heights[1]), (ring.radii[0], ring.heights[1]))])
            for ring in groups for sign in (1.0, -1.0)]


def cut_rows(cuts) -> list:
    """.geo rows of plane rectangles that join cuts[]."""
    from .gmsh_io import geo_number
    rows = ['cuts[] = {};'] if cuts else []
    for index, corners in enumerate(cuts):
        for k, corner in enumerate(corners):
            place = ', '.join(geo_number(value) for value in corner)
            rows.append(f'k{index}_{k} = newp; Point(k{index}_{k}) = {{{place}}};')
        rows += [f'q{index}_{k} = newc; Line(q{index}_{k}) = {{k{index}_{k}, k{index}_{(k + 1) % 4}}};'
                 for k in range(4)]
        rows += [f"w{index} = newcl; Curve Loop(w{index}) = {{{', '.join(f'q{index}_{k}' for k in range(4))}}};",
                 f'f{index} = news; Plane Surface(f{index}) = {{w{index}}};', f'cuts[] += {{f{index}}};']
    return rows


def _on_cuts(places, cuts) -> bool:
    """All places (n, 3) in one of the rectangles."""
    for corners in cuts:
        first, second = corners[1] - corners[0], corners[3] - corners[0]
        away = places - corners[0]
        one, two = away @ first / (first @ first), away @ second / (second @ second)
        if (np.linalg.norm(away - one[:, None] * first - two[:, None] * second, axis=1).max() < 1e-7
                and min(one.min(), two.min()) > -1e-6 and max(one.max(), two.max()) < 1.0 + 1e-6):
            return True
    return False


def _middles_in_rows(mesh, plan) -> None:
    """gmsh puts the middle of an edge inside a face at the projection of its chord, which on a narrow ring lies beside
    where it belongs. In rows the bow of the long edges (over their chord) goes from that of one border to that of the
    other, exact on rings, and a diagonal's middle is that of the four-sided patch (a Coons patch of its bent sides)."""
    for surface, (_, sides) in plan.rows.items():
        if len(sides) != 4:
            continue
        beside, middles = {}, {}
        for number, row in zip(mesh.rows(surface).tolist(), mesh.triangles[mesh.rows(surface)].tolist()):
            for at, ends in enumerate(((0, 1), (1, 2), (2, 0))):
                key = frozenset(row[end] for end in ends)
                middles[key] = row[3 + at]
                beside.setdefault(key, []).append((number, row[({0, 1, 2} - set(ends)).pop()]))

        def line(side, backwards=False):
            """(corner nodes, middles) along a side."""
            parts = [mesh.curves[curve][::1 if forward else -1] for curve, forward in side]
            found = np.concatenate([part[:-1] for part in parts] + [parts[-1][-1:]])[::-1 if backwards else 1].tolist()
            return found[::2], found[1::2]

        def long(side):
            return np.linalg.norm(np.diff(mesh.nodes[line(side)[0]], axis=0), axis=1).mean()
        if long(sides[0]) < long(sides[1]):
            sides = sides[1:] + sides[:1]
        rows, done = [line(sides[0])[0]], set()
        for start in line(sides[3], True)[0][1:]:
            following = [start]
            for p, q in zip(rows[-1][:-1], rows[-1][1:]):
                s = following[-1]
                (number, third), = [entry for entry in beside[frozenset((p, q))] if entry[0] not in done]
                diagonal = frozenset((q, s) if third == s else (p, third))
                (other, last), = [entry for entry in beside[diagonal] if entry[0] != number]
                following.append(last if third == s else third)
                if {p, q, *following[-2:]} != {p, q, third, last}:
                    raise RuntimeError(f'the film mesh: the elements of surface {surface} are not in rows')
                done.update((number, other))
            rows.append(following)
        rows, nodes = np.array(rows), mesh.nodes
        chords = nodes[rows[:, 1:]] - nodes[rows[:, :-1]]
        lengths = np.linalg.norm(chords, axis=2, keepdims=True)
        straight = 0.5 * (nodes[rows[:, 1:]] + nodes[rows[:, :-1]])
        along = np.array([[middles[frozenset(ends)] for ends in zip(row[:-1], row[1:])] for row in rows.tolist()])
        bows = [(nodes[along[at]] - straight[at]) / lengths[at] for at in (0, -1)]
        share = np.linspace(0.0, 1.0, len(rows))[1:-1, None, None]
        nodes[along[1:-1]] = straight[1:-1] + lengths[1:-1] * ((1.0 - share) * bows[0] + share * bows[1])
        across = np.array([[middles[frozenset(ends)] for ends in zip(one, other)]
                           for one, other in zip(rows[:-1].tolist(), rows[1:].tolist())])
        centres = (0.5 * (nodes[along[:-1]] + nodes[along[1:]] + nodes[across[:, :-1]] + nodes[across[:, 1:]])
                   - 0.25 * (nodes[rows[:-1, :-1]] + nodes[rows[:-1, 1:]] + nodes[rows[1:, :-1]] + nodes[rows[1:, 1:]]))
        for j, (one, other) in enumerate(zip(rows[:-1].tolist(), rows[1:].tolist())):
            for i in range(len(one) - 1):
                key = frozenset((one[i + 1], other[i]))
                nodes[middles[key if key in middles else frozenset((one[i], other[i + 1]))]] = centres[j, i]


# ---- places with too few elements across ----
def narrow_nodes(points, triangles) -> np.ndarray:
    """Corner nodes whose surroundings are no simple patch: the triangles within each of REACHES longest edges at the
    node, on ways along the faces, close around a hole or a bridge, reach the end of the faces on two sides or, on a
    small body, have a border shorter than BORDER such edges. points (n, 3), triangles (m, 3 or more) corners first;
    faces end where not two triangles meet."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    used, corners = np.unique(triangles[:, :3], return_inverse=True)
    corners = corners.reshape(-1, 3)
    count, number = len(used), len(corners)
    ends = np.sort(corners[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, own, meet = np.unique(ends, axis=0, return_inverse=True, return_counts=True)
    own = own.reshape(-1, 3)
    lengths = np.linalg.norm(points[used[edges[:, 0]]] - points[used[edges[:, 1]]], axis=1)
    longest = np.zeros(count)
    np.maximum.at(longest, edges.ravel(), np.repeat(lengths, 2))
    ways = csr_matrix((lengths, edges.T), shape=(count, count))
    of_edge = csr_matrix((np.ones(3 * number), (own.ravel(), np.repeat(np.arange(number), 3))),
                         shape=(len(edges), number))
    wall = edges[meet != 2]
    free = np.where(meet == 2, lengths, 0.0)
    found, order = [], np.argsort(longest, kind='stable')
    for start in range(0, count, _CHUNK):
        chosen = order[start:start + _CHUNK]
        away = dijkstra(ways, directed=False, indices=chosen, limit=float(REACHES[0] * longest[chosen].max()))
        for reach in REACHES:                                                                 # one good patch is enough
            near = away <= reach * longest[chosen][:, None]                                   # (chosen, nodes)
            inside = near[:, corners].all(axis=2)                                             # (chosen, triangles)
            nodes_in = np.zeros((len(chosen), count), dtype=bool)
            row, triangle = np.nonzero(inside)
            nodes_in[row[:, None], corners[triangle]] = True
            meet_in = of_edge @ inside.T.astype(np.float32)                                   # (edges, chosen)
            euler = nodes_in.sum(axis=1) - (meet_in > 0).sum(axis=0) + inside.sum(axis=1)
            border, lines = free @ (meet_in == 1), np.zeros(len(chosen), dtype=np.int64)
            if len(wall):
                starts, stops = (nodes_in[:, wall[:, side]] for side in (0, 1))
                lines = nodes_in[:, np.unique(wall)].sum(axis=1) - (starts & stops).sum(axis=1)
                border = np.where(starts.any(axis=1), 2.0 * border, border)
            bad = (euler != 1) | (lines > 1) | (border < BORDER * longest[chosen])
            chosen, away = chosen[bad], away[bad]
            if not len(chosen):
                break
        found.append(chosen)
    return used[np.sort(np.concatenate(found))]


# ---- gmsh runs ----
_FACE_CACHE = OrderedDict()          # (gmsh, .geo text) -> FaceMesh
_FACE_LOCK = threading.Lock()


def _gmsh_faces(executable, geo, timeout) -> FaceMesh:
    key = (os.path.abspath(executable), geo)
    with _FACE_LOCK:
        if key in _FACE_CACHE:
            _FACE_CACHE.move_to_end(key)
            return _FACE_CACHE[key]
    from .gmsh_io import gmsh_errors
    with tempfile.TemporaryDirectory(prefix='open_sol_skin_') as folder:
        with open(os.path.join(folder, 'model.geo'), 'w', encoding='ascii') as handle:
            handle.write(geo)
        completed = subprocess.run([executable, 'model.geo', '-2', '-format', 'msh41', '-o', 'model.msh', '-v', '2'],
                                   cwd=folder, capture_output=True, text=True, timeout=timeout)
        path = os.path.join(folder, 'model.msh')
        said = f'{completed.stdout}\n{completed.stderr}'.splitlines()
        if completed.returncode or not os.path.isfile(path) or any(row.lstrip().startswith('Error') for row in said):
            raise RuntimeError(f'the film mesh: gmsh -2 failed with exit code {completed.returncode}; gmsh says: '
                               f'{gmsh_errors(completed)}')
        try:
            found = read_face_mesh(path)
        except (ValueError, RuntimeError, IndexError) as error:
            raise RuntimeError(f'the film mesh: unreadable gmsh output ({error}); gmsh says: '
                               f'{gmsh_errors(completed)}') from None
    with _FACE_LOCK:
        _FACE_CACHE[key] = found
        while len(_FACE_CACHE) > 12:
            _FACE_CACHE.popitem(last=False)
    return found


_OPTIONS = 'Mesh.ElementOrder = 2;\nMesh.MeshSizeFromCurvature = 0;\nMesh.MeshSizeExtendFromBoundary = 1;\n'


def _plan_rows(mesh, plan, shown) -> str:
    """.geo rows of a Plan; only the faces shown are meshed."""
    rows = [f'Transfinite Curve{{{curve}}} = {plan.counts[curve] + 1};' for curve in _fixed_curves(mesh, plan)]
    points = {int(node): tag for tag, node in mesh.points.items()}
    rows += [f"Transfinite Surface{{{surface}}} = {{{', '.join(str(points[node]) for node in corners)}}};"
             for surface, (corners, _) in sorted(plan.rows.items(), key=lambda entry: entry[0])]
    hidden = sorted(set(mesh.bounds) - set(shown))
    if hidden:
        rows += [f"Hide {{ Surface{{{', '.join(map(str, hidden))}}}; }}", 'Mesh.MeshOnlyVisible = 1;']
    return '\n'.join(rows) + '\n'


def _parts(mesh, cuts, n_cad) -> tuple:
    """({volume tag: (place inside, sides)}, {volume tag: cad volumes that hold it (n_cad,)}), the
    rectangles of the ring cuts left out of the faces."""
    from .gmsh3d import CAD_COPY_SHIFT
    cut = {surface for surface in mesh.bounds if cuts and len(mesh.rows(surface))
           and _on_cuts(mesh.nodes[np.unique(mesh.triangles[mesh.rows(surface)])], cuts)}
    kept, copies = {}, {}
    for volume, surfaces in mesh.volumes.items():
        own = [surface for surface in surfaces if surface not in cut]
        place, sides = volume_sides(mesh, volume, own)
        if place[0] > 0.5 * CAD_COPY_SHIFT:
            number = int(round(place[0] / CAD_COPY_SHIFT)) - 1
            copies[number] = _flat_pieces(mesh, np.concatenate([mesh.rows(surface) for surface in own]))
        else:
            kept[volume] = place, sides
    if sorted(copies) != list(range(n_cad)):
        raise RuntimeError(f'the film mesh: expected the copies of {n_cad} CAD volumes, found {sorted(copies)}')
    held = {volume: np.array([holds(place + np.array([(number + 1) * CAD_COPY_SHIFT, 0.0, 0.0]), copies[number])
                              for number in range(n_cad)], dtype=bool) for volume, (place, _) in kept.items()}
    return kept, held


def skin_with_gmsh(window, solids, h_max, *, solid_volumes, h_min=None, growth=None, executable=None, timeout=None,
                   sized_faces=(), size_points=None, sized_regions=(), sized_surfaces=(), cad_imports=(), timings=None,
                   edges=None):
    """The film mesh of the faces between the solids of a window (x0, y0, z0, x1, y1, z1) [m]; sizes as
    gmsh3d.mesh_solids_with_gmsh. solid_volumes(places (n, 3) [m], cad volumes (n, k)) -> bool (n,): whether a film may
    lie on the volume there: faces between such a volume and one that is none get rows and finer holes and bridges.
    edges: None or (size [m], even) of film_edges.refine_edges."""
    from .gmsh3d import _frame, cad_volume_bounds, geo_text
    from .gmsh_io import GMSH_ENVIRONMENT, GMSH_TIMEOUT, find_gmsh
    executable = executable or find_gmsh()
    if executable is None:
        raise RuntimeError('a mesh of the film faces alone needs the free program gmsh, which was not found. Install '
                           "it, for example with 'pip install gmsh' or 'conda install -c conda-forge gmsh', or set "
                           f'{GMSH_ENVIRONMENT} to its path; or switch film_only off')
    timeout = GMSH_TIMEOUT if timeout is None else timeout
    window = tuple(float(value) for value in window)
    origin, scale = _frame(window)
    unit_window = tuple((np.array(corner) - origin) / scale for corner in (window[:3], window[3:]))
    n_cad = sum(len(cad_volume_bounds(cad.path, executable, timeout)) for cad in cad_imports)
    started = time.perf_counter()

    def run(cuts=(), surface_sizes=(), rows='', near=np.zeros((0, 4))):
        text = geo_text(window, window, solids, float(h_max), h_max / 100.0 if h_min is None else float(h_min),
                        2.0 * h_max, growth, 0, (), sized_faces, size_points, sized_regions, sized_surfaces, (),
                        cad_imports, cut_rows(cuts), [(tag, size * scale) for tag, size in surface_sizes], near)
        return _gmsh_faces(executable, text + _OPTIONS + rows, timeout)

    def at_window(mesh, surface):
        places = mesh.nodes[np.unique(mesh.triangles[mesh.rows(surface)])]
        return any(np.abs(places[:, axis] - corner[axis]).max() < 1e-7 for axis in range(3) for corner in unit_window)

    def sorted_out(mesh, cuts):
        """(volumes, cad volumes that hold them, {face: volumes beside it}, faces to mesh, faces a film may lie on)."""
        kept, held = _parts(mesh, cuts, n_cad)
        tags = list(kept)
        inside = np.array([kept[tag][0] for tag in tags]) * scale + origin
        holding = np.array([held[tag] for tag in tags]).reshape(len(tags), n_cad)
        solid = dict(zip(tags, np.asarray(solid_volumes(inside, holding)).tolist()))
        beside = {}
        for tag in tags:
            for surface in kept[tag][1]:
                beside.setdefault(surface, []).append(tag)
        for surface, own in beside.items():
            if len(own) == 1 and not at_window(mesh, surface):
                own.append(OUTSIDE)
        solid[OUTSIDE] = False
        film = [surface for surface, own in beside.items() if len(own) == 2 and solid[own[0]] != solid[own[1]]]
        if not film:
            raise RuntimeError('the film mesh: no solid of the drawing has a free face in the window')
        return kept, held, beside, sorted(beside), sorted(film)

    mesh, cuts = run(), []
    parts = sorted_out(mesh, cuts)
    plan = plan_faces(mesh, parts[4])
    if plan.rings:
        cuts = ring_cuts(mesh, plan)
        mesh = run(cuts)
        parts = sorted_out(mesh, cuts)
        plan = plan_faces(mesh, parts[4])
        plan.sizes.update({surface: bend_size(mesh, surface) for surface in plan.rings})
    kept, held, beside, shown, film = parts
    first, near, finer = mesh, np.zeros((0, 4)), {}
    for left in range(ROUNDS, -1, -1):
        sizes = [(surface, size) for surface, size in sorted(plan.sizes.items()) if size * scale < h_max]
        mesh = run(cuts, sizes, _plan_rows(first, plan, shown), near)
        narrow = narrow_nodes(mesh.nodes, np.concatenate([mesh.triangles[mesh.rows(surface)] for surface in film]))
        fixed = set(_fixed_curves(first, plan))
        places, touched = _tight_ends(mesh, film, fixed)
        if not left or not (len(narrow) or len(places) or touched):
            break
        if len(narrow):
            more, others = _finer(mesh, film, narrow, fixed)
            places = np.concatenate([places, more])
            touched = {curve: max(touched.get(curve, 0), others.get(curve, 0)) for curve in {*touched, *others}}
        near = np.concatenate([near, np.column_stack([places[:, :3] * scale + origin, places[:, 3] * scale])])
        finer.update({curve: max(finer.get(curve, 0), count) for curve, count in touched.items()})
        plan = plan_faces(first, film, finer)
        plan.sizes.update({surface: bend_size(first, surface) for surface in plan.rings})
    if timings is not None:
        timings['gmsh'] = time.perf_counter() - started
    _check_closed(mesh, kept, beside, film)
    _middles_in_rows(mesh, plan)
    rows = np.concatenate([mesh.rows(surface) for surface in shown])
    used, triangles = np.unique(mesh.triangles[rows], return_inverse=True)
    points = mesh.nodes[used] * scale + origin
    slack = 1e-9 * scale
    for axis in range(3):
        for value in (window[axis], window[3 + axis]):
            points[np.abs(points[:, axis] - value) <= slack, axis] = value
    sides = np.full((len(rows), 2), -1, dtype=np.int64)                         # volume on the normal's side, behind it
    for surface in shown:
        own = mesh.face[rows] == surface
        inner, *outer = beside[surface]
        column = 0 if kept[inner][1][surface] > 0 else 1
        sides[own, column] = inner
        if outer:
            sides[own, 1 - column] = outer[0]
    found = points, triangles.reshape(-1, 6), sides
    if edges is not None:
        inner = np.array([kept[tag][0] for tag in kept]) * scale + origin
        solid = solid_volumes(inner, np.array([held[tag] for tag in kept]).reshape(len(kept), n_cad))
        found = refine_edges(*found, {**dict(zip(kept, np.asarray(solid).tolist())), OUTSIDE: False}, *edges, window)
    return skin_mesh(*found, window,
                     {**held, OUTSIDE: np.zeros(n_cad, dtype=bool)} if n_cad else None)


def _fixed_curves(mesh, plan) -> list:
    """Curves whose number of elements the plan gives; the others follow the sizes of the mesh."""
    in_rows = {curve for surface in plan.rows for curve in mesh.bounds[surface]}
    return [curve for curve, count in sorted(plan.counts.items())
            if curve in in_rows or count != len(mesh.curves[curve]) // 2]


def _tight_ends(mesh, film, fixed) -> tuple:
    """As _finer, for the elements of edge lines that turn by more than TURN, or meet at KINK or more: a line that bends
    unevenly (an oval) has them though its elements would do on average."""
    excess = {}
    for surface in film:
        for loop in border_loops(mesh, surface):
            parts = [_element_ways(mesh, curve) for curve, _ in loop]
            parts = [(starts, ends) if forward else (-ends[::-1], -starts[::-1])
                     for (starts, ends), (_, forward) in zip(parts, loop)]
            starts, ends = (np.concatenate(ways) for ways in zip(*parts))
            turns, kinks = _angles(starts, ends) / TURN, _angles(ends, np.roll(starts, -1, axis=0))
            kinks = np.maximum(kinks, np.roll(kinks, 1)) / KINK
            kinks[(turns < 0.25) | (kinks > CORNER / KINK)] = 0.0                       # drawn, not of long elements
            own = np.maximum(turns, np.minimum(np.sqrt(kinks), 2.0))
            for (curve, forward), part in zip(loop, np.split(own, np.cumsum([len(ways) for ways, _ in parts])[:-1])):
                excess[curve] = np.maximum(excess.get(curve, 0.0), part if forward else part[::-1])
    places, counts = [np.zeros((0, 4))], {}
    for curve, own in excess.items():
        steep, nodes = own > 1.05, mesh.curves[curve]
        nodes = np.stack([nodes[:-2:2], nodes[1::2], nodes[2::2]], axis=1)[steep]
        if curve in fixed and len(nodes):
            counts[curve] = math.ceil(len(own) * own.max())
        elif len(nodes):
            sizes = np.linalg.norm(mesh.nodes[nodes[:, 2]] - mesh.nodes[nodes[:, 0]], axis=1) / own[steep]
            places.append(np.column_stack([mesh.nodes[nodes].reshape(-1, 3), np.repeat(sizes, 3)]))
    return np.concatenate(places), counts


def _finer(mesh, film, narrow, fixed) -> tuple:
    """([x, y, z, size], {curve of `fixed`: elements}) for the narrow nodes with the largest elements around them:
    small ones beside them may do once those are finer."""
    from scipy.spatial import cKDTree
    triangles = np.concatenate([mesh.triangles[mesh.rows(surface)] for surface in film])
    longest = np.zeros(len(mesh.nodes))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        length = np.linalg.norm(mesh.nodes[triangles[:, a]] - mesh.nodes[triangles[:, b]], axis=1)
        np.maximum.at(longest, triangles[:, a], length)
        np.maximum.at(longest, triangles[:, b], length)
    places = mesh.nodes[narrow]
    beside = cKDTree(places).query_ball_point(places, REACHES[-1] * longest[narrow])
    narrow = narrow[[longest[node] > FINER * longest[narrow[near]].max() for node, near in zip(narrow, beside)]]
    marked, counts = np.zeros(len(mesh.nodes)), {}
    marked[narrow] = longest[narrow]
    for curve in {curve for surface in film for curve in mesh.bounds[surface]} & fixed:
        nodes = mesh.curves[curve]
        length = np.linalg.norm(np.diff(mesh.nodes[nodes], axis=0), axis=1).sum()
        cells = len(nodes) // 2
        if length / cells > FINER * marked[nodes].max() > 0.0:                    # a line of short elements is not why
            counts[curve] = math.ceil(cells / FINER)
    return np.column_stack([mesh.nodes[narrow], FINER * longest[narrow]]), counts


def _check_closed(mesh, kept, beside, film) -> None:
    """The faces of a film side end only where a volume or the window does; RuntimeError where gmsh left one out."""
    for surface in film:
        if not len(mesh.rows(surface)):
            raise RuntimeError(f'the film mesh: gmsh made no elements on surface {surface}')
    for volume, (_, sides) in kept.items():
        shown = [surface for surface in sides if surface in beside and len(mesh.rows(surface))]
        if len(shown) == len(sides):
            gaps = _open_edges(np.concatenate([mesh.triangles[mesh.rows(surface)] for surface in shown])[:, :3])
            if gaps:
                raise RuntimeError(f'the film mesh: {gaps} edges of the faces around volume {volume} have no partner')


# ---- the data class ----
def skin_mesh(points, triangles, sides, window, cad_volumes=None):
    """TetrahedronMesh (film_only) of bent triangles (m, 6) (corners, middles of ab, bc, ca) into points (n, 3) [m];
    sides (m, 2) volume tags on the side of the normal (b - a) x (c - a) and behind it, -1 none; cad_volumes
    {tag: bool (k,)}."""
    corners, middles = triangles[:, :3], triangles[:, 3:]
    used, flat = np.unique(corners, return_inverse=True)
    flat, nodes = flat.reshape(-1, 3), points[triangles]
    a, b, c = nodes[:, 0], nodes[:, 1], nodes[:, 2]
    normal = np.cross(b - a, c - a)
    area = np.linalg.norm(normal, axis=1)
    normal /= area[:, None]
    if (np.einsum('kpc,kc->kp', _corner_normals(nodes), normal) <= 0.0).any():
        raise RuntimeError('the film mesh: bent triangles fold over: choose a smaller element size')
    middle = (a + b + c) / 3.0
    bulge = np.einsum('kc,kc->k', (4.0 * nodes[:, 3:].sum(axis=1) - nodes[:, :3].sum(axis=1)) / 9.0 - middle, normal)
    lift = LIFT * np.sqrt(area)
    tops, tets, entities = [], [], []
    for side, sign in ((0, 1.0), (1, -1.0)):
        own = np.flatnonzero(sides[:, side] >= 0)
        height = sign * (lift + np.maximum(sign * bulge, 0.0))[own]              # beyond the bent face and the flat one
        first = len(used) + sum(map(len, tops))
        tops.append(middle[own] + 4.0 * height[:, None] * normal[own])
        tets.append(np.column_stack([flat[own], first + np.arange(len(own))]))
        entities.append(sides[own, side])
    entities = np.concatenate(entities)
    mesh = build_tetrahedron_mesh(np.concatenate([points[used], *tops]), np.concatenate(tets), window=window,
                                  entities=entities)
    bent = mesh.points[mesh.edges].mean(axis=1)
    count = len(mesh.points)
    keys = mesh.edges[:, 0].astype(np.int64) * count + mesh.edges[:, 1]                # ascending, as edges are
    for number, (one, other) in enumerate(((0, 1), (1, 2), (2, 0))):
        ends = np.sort(flat[:, [one, other]], axis=1)
        bent[np.searchsorted(keys, ends[:, 0].astype(np.int64) * count + ends[:, 1])] = points[middles[:, number]]
    real = (mesh.faces < len(used)).all(axis=1)
    tags = {}
    for axis in range(3):
        for name, value in (('lo', window[axis]), ('hi', window[3 + axis])):
            on_side = (mesh.points[mesh.faces][:, :, axis] == value).all(axis=1) & real
            tags[f"{'xyz'[axis]}_{name}"] = np.flatnonzero(on_side).astype(np.int32)
    held = None if cad_volumes is None else np.array([cad_volumes[tag] for tag in entities.tolist()], dtype=bool)
    return replace(mesh, edge_midpoints=bent, face_tags=tags, cad_volumes=held, film_only=True)


def enclosed_volume(mesh, inside) -> float:
    """Volume [m^3] within the faces of a film_only mesh around the volumes whose loose elements are `inside` (bool)."""
    from .dofs3d import face_entities
    faces = mesh.drawn_faces[one_sided(mesh.face_elements[mesh.drawn_faces], inside)]
    if not len(faces):
        return 0.0
    nodes = np.concatenate([mesh.points, mesh.edge_midpoints])[face_entities(mesh, 2, faces)]          # a b c ab ac bc
    nodes = nodes - nodes.mean(axis=(0, 1))
    pieces = nodes[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2], [3, 5, 4]]]
    beside = mesh.face_elements[faces]
    inner = np.where((beside[:, 0] >= 0) & inside[beside[:, 0]], beside[:, 0], beside[:, 1])
    corners = mesh.points[mesh.faces[faces]]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outward = np.sign(np.einsum('kc,kc->k', normal, corners[:, 0] - mesh.centroids(inner)))
    return float(outward @ np.linalg.det(pieces).sum(axis=1)) / 6.0


# ---- round bodies: the outline turned around the axis ----
def round_axis(window, solids):
    """(axis 0 / 1 / 2, its place (2,) in the plane across) when all solids are spheres and cylinders on one axis,
    inside the window but for flat ends; else None."""
    from .gmsh3d import FRAME_AXES
    if not solids or any(solid.kind not in ('cylinder', 'sphere') for solid in solids):
        return None
    axis = next((solid.axis for solid in solids if solid.kind == 'cylinder'), 2)
    first, second, along = FRAME_AXES[axis]
    low, high = np.array(window[:3]), np.array(window[3:])
    slack, centre = CLOSED * (high - low).max(), None
    for solid in solids:
        own = solid.values[:2] if solid.kind == 'cylinder' else (solid.values[first], solid.values[second])
        if solid.kind == 'cylinder' and solid.axis != axis:
            return None
        if centre is not None and np.abs(np.subtract(own, centre)).max() > slack:
            return None
        centre = own
        below, above = solid.bounds()
        if any(below[k] < low[k] - slack or above[k] > high[k] + slack for k in (first, second)) or (
                solid.kind == 'sphere' and (below[along] < low[along] - slack or above[along] > high[along] + slack)):
            return None
    return axis, np.array(centre, dtype=np.float64)


def _outline(solids, axis, low, high) -> list:
    """[(place(t (n,)) -> (n, 2) (r, z), t0, t1, turned angle, length, inside: bits of the solids on the left and
    right, centre z of a sphere or None)] of the pieces between crossings; low / high: the window along the axis."""
    lines = []
    for solid in solids:
        if solid.kind == 'sphere':
            z, radius = solid.values[axis], solid.values[3]
            lines.append((lambda t, z=z, radius=radius: np.stack(
                [radius * np.sin(math.pi * t), z + radius * np.cos(math.pi * t)], axis=-1), math.pi,
                math.pi * radius, z))
            continue
        _, _, start, radius, length = solid.values
        bottom, top = max(start, low), min(start + length, high)
        corners = (0.0, top), (radius, top), (radius, bottom), (0.0, bottom)
        for one, other in zip(corners[:-1], corners[1:]):
            one, other = np.array(one), np.array(other)
            lines.append((lambda t, one=one, other=other: one + np.asarray(t)[..., None] * (other - one), 0.0,
                          float(np.linalg.norm(other - one)), None))
    size = max(length for _, _, length, _ in lines)

    def bits(places):
        found = np.zeros(len(places), dtype=np.int64)
        for number, solid in enumerate(solids):
            if solid.kind == 'sphere':
                own = np.hypot(places[:, 0], places[:, 1] - solid.values[axis]) < solid.values[3]
            else:
                own = ((places[:, 0] < solid.values[3]) & (places[:, 1] > max(solid.values[2], low))
                       & (places[:, 1] < min(solid.values[2] + solid.values[4], high)))
            found |= own.astype(np.int64) << number
        return found
    pieces, seen = [], []
    for place, turn, length, round_about in lines:
        cuts = [0.0, 1.0]
        for solid in solids:                                    # where the line crosses the border of another solid
            if solid.kind == 'sphere':
                centre, radius = np.array([0.0, solid.values[axis]]), solid.values[3]
                cuts += _roots(lambda t: np.hypot(*(place(t) - centre).T) - radius, 1e-10 * size)
            else:
                _, _, start, radius, length = solid.values
                for column, value in ((0, radius), (1, start), (1, start + length)):
                    cuts += _roots(lambda t: place(t)[:, column] - value, 1e-10 * size)
        cuts = np.unique(cuts)
        cuts = cuts[np.concatenate([[True], np.diff(cuts) * length > CLOSED * size])]
        cuts[-1] = 1.0
        for t0, t1 in zip(cuts[:-1], cuts[1:]):
            middle = place(np.array([t0, 0.5 * (t0 + t1), t1]))
            way = place(np.array([0.5 * (t0 + t1) - 1e-6, 0.5 * (t0 + t1) + 1e-6]))
            way = way[1] - way[0]
            aside = 1e-7 * size * np.array([-way[1], way[0]]) / np.linalg.norm(way)
            left, right = bits(np.stack([middle[1] + aside, middle[1] - aside]))
            if left == right or any(np.abs(other - middle[1]).max() < 1e-6 * size for other in seen):
                continue                                        # inside a body, or drawn twice
            seen.append(middle[1])
            pieces.append((place, t0, t1, turn * (t1 - t0), length * (t1 - t0), left, right, round_about))
    return pieces


def _roots(function, nothing) -> list:
    """Places in (0, 1) where a function changes its sign, by halving; values below `nothing` are 0."""
    t = np.linspace(0.0, 1.0, 129)
    values = function(t)
    values[np.abs(values) < nothing] = 0.0
    found = t[1:-1][values[1:-1] == 0.0].tolist() if values.any() else []
    for at in np.flatnonzero(values[:-1] * values[1:] < 0.0):
        one, other = t[at], t[at + 1]
        for _ in range(60):
            middle = 0.5 * (one + other)
            if function(np.array([middle]))[0] * values[at] > 0.0:
                one = middle
            else:
                other = middle
        found.append(0.5 * (one + other))
    return found


def turned_skin(window, solids, h_max, edges=None, solid_volumes=None):
    """The film mesh of round bodies (round_axis), all nodes and middles on their faces; an object's own element size on
    its faces. edges, solid_volumes: as in skin_with_gmsh."""
    from .gmsh3d import FRAME_AXES
    axis, centre = round_axis(window, solids)
    first, second, along = FRAME_AXES[axis]
    pieces = _outline(solids, axis, window[along], window[3 + along])
    if not pieces:
        raise RuntimeError('the film mesh: no solid of the drawing has a free face in the window')
    size = max(piece[4] for piece in pieces)
    own_size = [min(solid.size or h_max, h_max) for solid in solids]
    pieces = [(*piece, min(h for number, h in enumerate(own_size) if (piece[5] | piece[6]) >> number & 1))
              for piece in pieces]
    points, rings, triangles, sides, lefts, on_spheres = [], {}, [], [], [], []

    def turned(place, angle):
        points.append((place[0] * math.cos(angle), place[0] * math.sin(angle), place[1]))
        return len(points) - 1

    def ring(place, h):
        """(corner nodes, middles) around the axis at a place (r, z), the same for all pieces that meet there."""
        for (r, z), found in rings.items():
            if abs(r - place[0]) + abs(z - place[1]) < 1e-7 * size:
                return found
        count = max(AROUND, math.ceil(2.0 * math.pi * place[0] / h))
        found = ([turned((0.0, place[1]), 0.0)], []) if place[0] < 1e-7 * size else tuple(
            [turned(place, 2.0 * math.pi * (k + shift) / count) for k in range(count)] for shift in (0.0, 0.5))
        rings[tuple(place)] = found
        return found
    pieces.sort(key=lambda piece: piece[-1])                                   # where pieces meet the finer one decides
    for place, t0, t1, turn, length, left, right, round_about, h in pieces:
        cells = max(1, math.ceil(length / h - 1e-6), math.ceil(turn / TURN - 1e-6))
        t = np.linspace(t0, t1, cells + 1)
        ends, halves = place(t), place(0.5 * (t[:-1] + t[1:]))
        for cell in range(cells):
            (one, one_middles), (other, other_middles) = ring(ends[cell], h), ring(ends[cell + 1], h)
            n, m = len(one_middles), len(other_middles)          # 0: the axis
            i = j = 0
            lines = [(0, 0)]                                     # edges from ring to ring, in turn
            while i < n or j < m:
                if j == m or i < n and (i + 0.5) / n <= (j + 0.5) / m:
                    i += 1
                else:
                    j += 1
                lines.append((i, j))
            angles = [[number / count for number, count in ((i, n), (j, m)) if count] for i, j in lines[:-1]]
            middles = [turned(halves[cell], 2.0 * math.pi * sum(own) / len(own)) for own in angles]
            for k, ((i, j), (following, _)) in enumerate(zip(lines[:-1], lines[1:])):
                a, b, start, end = one[i % max(n, 1)], other[j % max(m, 1)], middles[k], middles[(k + 1) % len(middles)]
                triangles.append((a, b, one[(i + 1) % n], start, end, one_middles[i]) if following > i
                                 else (a, b, other[(j + 1) % m], start, other_middles[j], end))
                if round_about is not None:
                    on_spheres.append((start, a, b, round_about))
            if round_about is not None and cell:                 # the first and last rings are lines of the drawing
                on_spheres += [(node, one[k], one[(k + 1) % n], round_about) for k, node in enumerate(one_middles)]
            sides += [(left, right)] * len(middles)
            way = ends[cell + 1] - ends[cell]
            lefts += [(-way[1], way[0])] * len(middles)
    points, triangles, sides, lefts = (np.array(part) for part in (points, triangles, sides, lefts))
    if on_spheres:                                              # on the shortest way between two corners, else the bend
        *nodes, heights = np.array(on_spheres).T                # of second-order triangles is off by O(1)
        node, a, b = (column.astype(np.int64) for column in nodes)
        centres = np.column_stack([np.zeros((len(node), 2)), heights])
        ways = 0.5 * (points[a] + points[b]) - centres
        radius = np.linalg.norm(points[a] - centres, axis=1) / np.linalg.norm(ways, axis=1)
        points[node] = centres + radius[:, None] * ways
    corners = points[triangles[:, :3]]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    middle = corners[:, :, :2].mean(axis=1)
    outwards = np.einsum('kc,kc->k', normals[:, :2], middle) / np.linalg.norm(middle, axis=1)
    facing = lefts[:, 0] * outwards + lefts[:, 1] * normals[:, 2]
    sides = np.where((facing > 0.0)[:, None], sides, sides[:, ::-1])
    placed = np.empty(points.shape)
    placed[:, [first, second, along]] = points + np.array([*centre, 0.0])
    if axis == 1:                                               # its frame is left-handed
        sides = sides[:, ::-1]
    slack = 1e-9 * max(window[3 + k] - window[k] for k in range(3))
    for value in (window[along], window[3 + along]):
        at = np.abs(placed[:, along] - value) <= slack
        placed[at, along] = value
    inner = np.where(np.abs(points[triangles[:, :3], 2] - window[along]).max(axis=1) <= slack, True,
                     np.abs(points[triangles[:, :3], 2] - window[3 + along]).max(axis=1) <= slack)
    sides = np.where(inner[:, None] & (sides == OUTSIDE), -1, sides)                     # nothing beyond the window
    found = placed, triangles, sides
    if edges is not None:
        found = refine_edges(*found, _solid_tags(*found, solid_volumes), *edges, window)
    return skin_mesh(*found, window)


def _solid_tags(points, triangles, sides, solid_volumes) -> dict:
    """{volume tag: whether solid_volumes says so} from a place just off one triangle of each."""
    solid = {}
    corners = points[triangles[:, :3]]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.sqrt(np.linalg.norm(normals, axis=1))
    middles = points[triangles[:, 3:]].mean(axis=1) * 4.0 / 3.0 - corners.mean(axis=1) / 3.0
    for column, sign in ((0, 1.0), (1, -1.0)):
        for tag in set(np.unique(sides[:, column]).tolist()) - set(solid) - {-1}:
            row = int(np.argmin(np.where(sides[:, column] == tag, size, np.inf)))
            place = middles[row] + sign * LIFT * normals[row] / size[row]
            solid[tag] = bool(solid_volumes(place[None], np.zeros((1, 0), dtype=bool))[0])
    return solid
