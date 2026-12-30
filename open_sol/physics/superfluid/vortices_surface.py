"""SurfaceVortices: the vortices and persistent currents of a superfluid film on a 3D solid: where they sit, their
flow (vortex_flow_surface), what it does to the waves (vortices.FilmVortices) and how they move. Host numpy."""
# `quanta`, `positions`, line_quanta and handle_quanta are those drawn, also after a motion, and so is the flow that the waves
# feel. Motion (vortex_motion_surface) has its own flow (`charts`) on the same film at rest: over a duration (`trajectories`)
# or in a run in time (`advance`: `present`, `history`), always from the drawn places. A vortex of n > 0 quanta turns
# counter-clockwise seen from outside the solid at its place, a current of n > 0 seen from the + side of the axis (x, y or
# z) nearest to the normal of the line it runs along.
#
# Which currents there are: one around every edge line (a hole of the film, a foot or post that carries none) and, per
# handle (a hole through a coated body), two around loops, one through the hole and one around the solid beside it. The sum
# rule (vortex_flow_surface) ties the edge lines of a film part to its vortices: the longest line that no persistent_current
# names takes the rest. A loop around a handle that none names carries 0, counted along the loop surface_loops found (listed in
# the vortex_table): with a vortex between two such loops it matters which one is meant.
#
# A place typed for a current marks, of the edge lines that go around it (seen along their axis) and the cuts of planes
# through it with the film that enclose it and go around a handle, the smallest. An object marks the edge line it touches all
# along, else its centre marks.
#
# Splitting. Nothing says that a body is round, and a rigid turn is then no guide to pairs. The flow is: within a set of
# resonances that lie close, H of the flow (vortices header) is j x an antisymmetric matrix, +-W with eigenvectors u and
# conj(u), whose Re u and Im u are the two standing waves that it turns into running ones. (The waves of l = 1 on a sphere:
# one pair around the axis of the flow, one wave without partner.) The axis of a pair: t_c = Im H_01 of a rigid turn about
# c = x, y, z; t / |t| with its largest component > 0. A pair that turns about none (waves around the tube of a ring) has no
# axis: > 0 is then the sense of a positive quantum of the first source that acts on it.
#
# On a vibrating solid a pair may be mostly solid: H of the turn is then that of a pattern that turns with film and
# solid, not of a film that turns over the solid. The film's part is m (rho_s / rho) x its share of the energy, the
# solid's, with D_c u = ((c x X) . grad) u - c x u and s_a the solid_share, is
#   (j / 2) (A - A^H)_ab,   A_ab = sqrt(s_a s_b) int u_a* . D_c u_b dA / sqrt(int |u_a|^2 dA int |u_b|^2 dA),
# m s_a in a pair of a round body, ring by ring, so the coated surface tells it as well as the volume.
#
# Where a film wave crosses one of the solid, two groups of equal joint modes lie side by side, both part film: the flow
# couples each to the other as strongly as within itself. Partners are then looked for within a group of EQUAL_MODES
# first.
#
# An earlier run on a flat film (_lay_start). Its film is one level face F of the body, seen from above. The rest of
# the film
# falls into pieces that hang on the closed edge lines of F. A piece that hangs on the line of one hole alone carries
# the
# current of the hole to the one edge line it has (a hole whose bottom is coated: none, so there is no current); one
# that
# also hangs on another line of F (a coated bore) lets the current run around a handle. What ran along the outer edge of
# the flat film goes on to the other edge lines, by the rule for lines above.
#
# Equal waves. A body of high symmetry has more than two waves of one frequency (2 l + 1 on a sphere); with some of them missing
# the flow between the others gives a wrong splitting. _modes_at_rest takes whole groups only.
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import K_B
from .laws import CIRCULATION_QUANTUM
from .modes import EXTRA_PAIRS, solve_film_modes
from .surface_loops import SurfaceLoops, place_of
from .vortex_energy import friction_doubts
from .vortex_flow_charts import QUADRATIC, ChartFlow
from .vortex_flow_surface import SurfaceFlow
from .vortex_light import film_temperature, is_warmed, pulling_light, return_flow_texts
from .vortex_light_path import sources_along
from .vortex_motion_surface import MovingVortices, SurfaceHistory, SurfaceMotion, SurfaceSites
from .vortex_pairs_surface import SurfacePairs
from .vortex_pinning import FREE, Pinning
from .vortex_start import SAME_FILM, free_note, same_place
from .vortices import AT_REST, CORE_RADIUS, EXTRA_MODES, MIN_EDGE_CORES, FilmVortices, _Site
from .wall_motion import surface_motion

LEAST_FLOW = 1e-3              # x the largest coupling by the flow: below it two waves are no pair
FAR_PAIR = 0.3                 # relative distance at rest up to which two standing waves may be called a pair held apart
OFF_FILM = 0.25                # x the size of a film element: a vortex typed this far off the film still lies on it
EQUAL_MODES = 3e-3             # relative distance below which waves may belong together (degree 2 of a sphere, R / 6: 3e-4)
UNSURE, COARSE = 0.2, 3e-4     # x the drift, x its own flow at the distance of the next edge: errors of a drift above both warn
LEVEL = 1e-6                   # x the size of the body: nodes that lie in one level face
CLEAR_OF_EDGES = 0.2           # x the size of a film element: closer to an edge the core of a vortex hangs over it (_cores)
MODE_TRIES = 4                 # solves at rest, each for half as many modes again
TURNED = 0.5                   # least cosine between the normals of the film within a site
WIDENS = 1e-3                  # rad: total turn of an edge line towards the film from which on the film widens from it
FACETS = 0.02                  # rad: largest tip of the mesh away from drawn edges below which its faces count as bent
THIN_ELEMENT = 10.0            # film thicknesses: length of the elements beside a sharp bend above which a note says so
UNBALANCED = 1e-2              # of the energy: errors of the mesh in it (SurfaceHistory.mesh_error) that bring a warning
_AXES = 'xyz'


@dataclass(frozen=True, eq=False)
class _SurfaceSite(_Site):
    @property
    def text(self) -> str:
        return f"the site of pin_site '{self.feature}' at {place_of(self.position)}"


class SurfaceVortices(FilmVortices):
    """Module header; solver: a SurfaceFilmPhysics."""

    no_place = (None, None, None)

    def __init__(self, solver):
        super().__init__(solver)
        self.loops = None
        self.start_rows = []                               # rows of the table of earlier_vortices
        self._charts = self._mover = self.pairs = None                  # (flow, ChartFlow), SurfaceMotion of a run in time

    def add_vortices(self, name, positions, quanta) -> None:
        self._points.append((name, np.asarray(positions, dtype=np.float64).reshape(-1, 3), np.asarray(quanta, dtype=np.int64)))

    def add_pins(self, name, places, *, radius, strength, capture_radius=None, quanta=0) -> None:
        reach = float(radius) if capture_radius is None else float(capture_radius)
        self._sites += [_SurfaceSite(name, place, float(radius), tuple(strength), reach, int(quanta))
                        for place in np.asarray(places, dtype=np.float64).reshape(-1, 3)]

    def add_hole_currents_at(self, name, points, quanta) -> None:
        self._marked_holes.append((name, np.asarray(points, dtype=np.float64).reshape(-1, 3), [int(own) for own in quanta]))

    # ---- set-up on the finished film ----
    def _place(self) -> None:
        if self.loops is not None:
            return
        loops = SurfaceLoops(self.solver.static_space, self.label)
        lines, handles = ({}, {}) if self._start is None else self._lay_start(loops)
        self._place_vortices(loops)
        self._place_currents(loops, lines, handles)
        if self._start is not None:
            self._tell_start(loops, lines)
        self.loops = loops

    # ---- an earlier run on a flat film ----
    def _level_face(self, loops, what) -> tuple:
        """((m,) bool film elements, height [m], +-1: looks up or down) of the level face at face_height (None: the highest
        that looks up)."""
        space = loops.space
        size = float(np.ptp(space.dof_points, axis=0).max())
        z, up = loops.nodes[:, :, 2], space.normals[..., 2].mean(axis=1)
        level, heights = np.ptp(z, axis=1) < LEVEL * size, z.mean(axis=1)
        wanted = self._where.get('face_height')
        if wanted is None:
            if not (level & (up > 0.0)).any():
                raise ValueError(f'{what}: no level face of this body that looks up carries film: the vortices of a flat '
                                 "film have no place here. Give them by a 'vortex' feature")
            wanted = heights[level & (up > 0.0)].max()
        face = level & (np.abs(heights - wanted) < LEVEL * size)
        if not face.any():
            raise ValueError(f'{what}: no level face at the height {wanted:.6g} m carries film; there are some at '
                             f"{', '.join(f'{z:.6g}' for z in np.unique(heights[level].round(12))) or 'none'} m")
        if (up[face] > 0.0).any() and (up[face] < 0.0).any():
            raise ValueError(f'{what}: at the height {wanted:.6g} m film looks up and down: an earlier run has one of the '
                             'two only. Draw the bodies at different heights')
        return face, float(wanted), 1 if (up[face] > 0.0).all() else -1

    @staticmethod
    def _face_lines(loops, face) -> list:
        """Closed lines around the level face `face` (m,) bool: dicts edges, nodes, middle (2,), area [m^2] (> 0: an outer
        one)."""
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        beside = np.where(loops.edge_elements >= 0, face[loops.edge_elements], False)
        chosen = np.flatnonzero(beside[:, 0] != beside[:, 1])
        side = np.where(beside[chosen, 0], 0, 1)
        ends = np.where(loops._left[chosen, side, None] > 0, loops.edges[chosen], loops.edges[chosen, ::-1])     # F on the left
        graph = scipy.sparse.coo_matrix((np.ones(len(chosen)), (ends[:, 0], ends[:, 1])), shape=(loops.space.n_dofs,) * 2)
        labels = connected_components(graph, directed=False)[1][ends[:, 0]]
        middles = loops.nodes[loops.edge_elements[chosen, side], 3 + loops._local[chosen, side]]
        places, result = loops.space.dof_points, []
        for label in np.unique(labels):
            own = np.flatnonzero(labels == label)
            line = loops._walk(np.stack([places[ends[own, 0]], middles[own], places[ends[own, 1]]], axis=1))[:, :2]
            origin = line.mean(axis=0)
            a, b = line - origin, np.roll(line, -1, axis=0) - origin
            turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            result.append({'edges': chosen[own], 'nodes': np.unique(ends[own]), 'area': 0.5 * float(turn.sum()),
                           'middle': origin + ((a + b) * turn[:, None]).sum(axis=0) / (3.0 * turn.sum())})
        return result

    def _lay_start(self, loops) -> tuple:
        """(lines, handles) of _place_currents for the holes of an earlier flat film; its vortices become _points."""
        name, start = self._start
        what, source = f"{self.label}: '{name}'", f"the film of '{start.state['title']}'"
        if any(own[0] != name for own in self._points):
            raise ValueError(f'{what} brings the vortices of an earlier run, another feature places some too, which may be the '
                             'same ones: keep one of the two')
        space, (face, height, sense) = loops.space, self._level_face(loops, what)
        nodes = loops.nodes[face][..., :2].reshape(-1, 2)
        own, flat = np.concatenate([nodes.min(axis=0), nodes.max(axis=0)]), start.state['film']
        box, area = np.array(flat['box']), float(space.weights[face].sum())
        middles = 0.5 * (own[:2] + own[2:]), 0.5 * (box[:2] + box[2:])
        given = self._where.get('axis_position')
        shift = middles[0] - middles[1] if given is None else -np.asarray(given, dtype=np.float64)
        size, miss = float(max(own[2:] - own[:2])), box + np.tile(shift, 2) - own
        if np.abs((box[2:] - box[:2]) - (own[2:] - own[:2])).max() > SAME_FILM * size or abs(flat['area'] - area) > SAME_FILM * area:
            raise ValueError(f"{what}: {source} covers {flat['area']:.4g} m^2 in a box of {box[2] - box[0]:.4g} x "
                             f'{box[3] - box[1]:.4g} m, the face at the height {height:.6g} m {area:.4g} m^2 in one of '
                             f'{own[2] - own[0]:.4g} x {own[3] - own[1]:.4g} m: give both the same shape, or name the '
                             'face that is meant by face_height')
        if np.abs(miss).max() > SAME_FILM * size:
            x, y = middles[1] - middles[0]
            raise ValueError(f'{what}: axis_position ({given[0]:.6g}, {given[1]:.6g}) m puts {source} up to '
                             f'{np.abs(miss).max():.3g} m beside the face at the height {height:.6g} m: give the '
                             f'point of the flat drawing that lies at x = y = 0 of this model, ({x:.6g}, {y:.6g}) m, '
                             'or leave it empty')
        points = np.column_stack([start.positions + shift, np.full(len(start.quanta), height)])
        least = self._where.get('edge_distance')
        edges, own_part = loops.rims | loops.creases, []
        for number, point in zip(start.numbers, points):
            away, element, _, place = loops.locate(point)
            where = f'{what}: vortex {number} of {source} at {place_of(point)}'
            if not face[element] or away > OFF_FILM * self.solver.element_sizes[element]:
                raise ValueError(f'{where} lies outside the face at the height {height:.6g} m: give both models the same shape')
            own_part.append(int(loops.part_of_element[element]))
            near = CLEAR_OF_EDGES * float(self.solver.element_sizes[element]) if least is None else float(least)
            distance = loops.distance_to(place, edges)
            if distance < near:
                raise ValueError(f'{where} lies {distance:.3g} m from an edge of the face, nearer than {near:.3g} m'
                                 + (f' ({CLEAR_OF_EDGES:g} film elements): the waves would feel its core hang over the edge. '
                                    'Refine the mesh there, or allow it by edge_distance' if least is None else
                                    ' (edge_distance)'))
        lines, handles = self._start_currents(loops, face, height, sense, shift, what, source)
        for part in np.unique(loops.part_of_element[face]).tolist():
            around = [number for number, line in enumerate(loops.lines) if line['part'] == part]
            left = sense * int(start.quanta[np.array(own_part, dtype=np.int64) == part].sum())
            left -= sum(lines[number][1] * loops.axis_of_line(number)[1] for number in around if number in lines)
            if left and all(number in lines for number in around):
                raise ValueError(f'{what}: {sense * left:+d} of the quanta along the outer edge of {source} have nothing to run '
                                 'around here: the film goes on around the rim and closes there. Let it end at a post '
                                 '(uncoated_solid), or at a face that is not coated')
        self._points = [(name, points, sense * start.quanta)] if len(points) else []
        self._start_face, self._laid = np.flatnonzero(face), (points, sense, shift, height)
        return lines, handles

    def _start_currents(self, loops, face, height, sense, shift, what, source) -> tuple:
        """(lines, handles) of _place_currents: what carries the current around every hole of the flat film (module header)."""
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        lines, handles, found = {}, {}, self._face_lines(loops, face)
        both = (loops.edge_elements[:, 1] >= 0) & ~face[loops.edge_elements].any(axis=1)
        pairs = loops.edge_elements[both]
        graph = scipy.sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(face),) * 2)
        piece = connected_components(graph, directed=False)[1]
        behind = []                                                    # the piece that hangs on each line, -1: film ends
        for line in found:
            beside = loops.edge_elements[line['edges']]
            other = np.where(face[beside[:, 0]], beside[:, 1], beside[:, 0])
            behind.append(-1 if (other < 0).all() else int(piece[other[other >= 0][0]]))
            if (other < 0).any() and (other >= 0).any():
                raise ValueError(f"{what}: around ({line['middle'][0]:.6g}, {line['middle'][1]:.6g}) m the face at the height "
                                 f'{height:.6g} m ends partly at film and partly at bare solid, which no flat film has')
        holes = [index for index, line in enumerate(found) if sense * line['area'] < 0.0]
        wanted = [line for line in self._start[1].state['edges'] if line['kind'] == 'hole']
        if len(holes) != len(wanted):
            raise ValueError(f'{what}: {source} has {len(wanted)} hole(s), the face at the height {height:.6g} m has '
                             f'{len(holes)}: give both the same shape')
        for line in wanted:
            fits = [index for index in holes
                    if same_place(line, found[index]['middle'] - shift, abs(found[index]['area']))]
            at, quanta = f"({line['x']:.6g}, {line['y']:.6g}) m", int(line['quanta'])
            if len(fits) != 1:
                raise ValueError(f'{what}: the face has no hole where {source} has one, around {at}: give both the same shape')
            index, hole = fits[0], f"the hole {line['number']} of {source} at {at}"
            if behind[index] < 0:
                ends = [int(loops.line_of_node[found[index]['nodes'][0]])]
            elif behind.count(behind[index]) > 1:                       # a bore
                place = np.append(found[index]['middle'], height - sense * 10.0 * LEVEL * float(np.ptp(loops.nodes[..., 2])))
                around = [section for section in loops.sections(place) if section['axis'] == 2
                          and (piece[section['loop'][0]] == behind[index]).all()]
                if not around:
                    raise RuntimeError(f'{what}: no closed line around {hole}')
                section = min(around, key=lambda section: section['area'])
                if loops.goes_around_handle(section['loop'], section['part']):
                    handles.setdefault(section['part'], []).append((hole, quanta, section))
                    continue
                raise ValueError(f'{what}: the film from {hole} goes on to another edge of the face without a bore between: '
                                 "place the currents by 'persistent_current' features")
            else:
                ends = [number for number, own in enumerate(loops.lines)
                        if piece[loops.edge_elements[own['edges'][0], 0]] == behind[index]]
            if len(ends) != 1 and quanta:
                raise ValueError(f'{what}: {quanta:+d} quanta run around {hole}. Here film covers what lies in it and '
                                 + ('has no edge there: nothing holds such a current. Leave the post or the bottom bare '
                                    '(uncoated_solid)' if not ends else
                                    f'ends at {len(ends)} edges: how they share the current is not known'))
            for number in ends:
                lines[number] = hole, quanta
        return lines, handles

    def _tell_start(self, loops, lines) -> None:
        """Rows and notes of what the earlier run left and where its currents go."""
        start, (points, sense, shift, height) = self._start[1], self._laid
        self.start_warnings = []
        self.start_rows = [('vortex', index + 1, start.numbers[index], *map(float, point), int(self.quanta[index]), row['held'],
                            row['x'], row['y'])
                           for index, (point, row) in enumerate(zip(points, start.state['vortices']))]
        for line in start.state['edges']:
            if line['kind'] == 'hole' and line['quanta']:
                self.start_rows.append(('current', None, line['number'], line['x'] + float(shift[0]), line['y'] + float(shift[1]),
                                        height, line['quanta'], '', line['x'], line['y']))
        notes = [f"the flat film lies on the face that looks {'up' if sense > 0 else 'down'} at the height {height:.6g} m, "
                 f'moved by ({shift[0]:.6g}, {shift[1]:.6g}) m'
                 + ('' if sense > 0 else '; seen from outside, from below, its vortices turn the other way: quantum_number '
                                         'has the opposite sign')]
        parts = np.unique(loops.part_of_element[self._start_face])
        if len(loops.lines):
            for part in parts.tolist():
                own = [number for number, line in enumerate(loops.lines) if line['part'] == part and number not in lines]
                free = self._free_lines[part]
                if free in own and self.line_quanta[free]:
                    axis, turn = loops.axis_of_line(free)
                    notes.append(f"{turn * int(self.line_quanta[free]):+d} quanta, seen from the + side of {_AXES[axis]}, run "
                                 f"around the edge of the film near {place_of(loops.lines[free]['centre'])}: what the "
                                 'vortices and holes of the flat film send along its outer edge')
                if len(own) > 1:
                    self.start_warnings.append(
                        f'the film has {len(own)} edges that the flat film did not have: how a current shares itself '
                        f"among them is not known from that run. The longest, near "
                        f"{place_of(loops.lines[free]['centre'])}, "
                        "takes what is left, those without a 'persistent_current' feature have none")
        if len(self.handles):
            notes.append(f'{len(self.handles)} loops around handles of the film (holes through the body and arms around them): '
                         'only the holes of the flat film brought a current')
        self.start_notes = [*notes, *free_note(start)]
        for text in self.start_warnings:
            self.solver.warn_once('currents of an earlier run', text)

    def _place_vortices(self, loops) -> None:
        self._place_sites(loops)
        on_site = [index for index, site in enumerate(self._sites) if site.quanta]
        points = self._points + [(self._sites[index].feature, self._sites[index].position[None],
                                  np.array([self._sites[index].quanta], dtype=np.int64)) for index in on_site]
        self.quanta = np.concatenate([np.empty(0, dtype=np.int64)] + [quanta for _, _, quanta in points])
        self.held = np.full(len(self.quanta), FREE, dtype=np.int64)                   # the site of each, FREE: none
        self.held[len(self.quanta) - len(on_site):] = on_site
        self._spots, places, self._edge_distances = [], [], []
        least = MIN_EDGE_CORES * CORE_RADIUS
        for name, points, _ in points:
            for point in points:
                away, element, share, place = loops.locate(point)
                what = f"{self.label}: the vortex of '{name}' at {place_of(point)}"
                if away > OFF_FILM * self.solver.element_sizes[element]:
                    raise ValueError(f'{what} does not lie on the film, the nearest coated face is {away:.3g} m away: put it on '
                                     'the surface of the coated object (the flow of a vortex pinned in a hole is a '
                                     'persistent_current)')
                rim, crease = (loops.distance_to(place, chosen) for chosen in (loops.rims, loops.creases))
                if min(rim, crease) < least:
                    raise ValueError(f"{what} lies on an edge of the {'film' if rim < least else 'solid'}: move it at least "
                                     f'{least:.3g} m away')
                for number, other in enumerate(places):
                    if np.linalg.norm(place - other) < least:
                        raise ValueError(f'{what} lies within a few core radii of vortex {number + 1}: their flow cannot be told '
                                         'apart; place one vortex with the sum of their quantum numbers, or move them')
                self._spots.append((element, share))
                places.append(place)
                self._edge_distances.append(rim if math.isfinite(rim) else None)
        self.positions = np.array(places).reshape(-1, 3)

    def _place_sites(self, loops) -> None:
        """The sites on the film, each on one face, clear of its ends."""
        self._site_spots = []
        for index, site in enumerate(self._sites):
            away, element, share, place = loops.locate(site.position)
            if away > OFF_FILM * self.solver.element_sizes[element]:
                raise ValueError(f'{self.label}: {site.text} does not lie on the film, the nearest coated face is {away:.3g} m '
                                 'away: put it on the surface of the coated object')
            if site.radius <= self._pin_core:
                raise ValueError(f'{self.label}: {site.text} has a radius of {site.radius:.3g} m, not more than the vortex core '
                                 f'({self._pin_core:.3g} m): enlarge it')
            rim, crease = (loops.distance_to(place, chosen) for chosen in (loops.rims, loops.creases))
            if rim < site.radius:
                raise ValueError(f'{self.label}: {site.text} reaches over the edge of the film ({rim:.3g} m away, radius '
                                 f'{site.radius:.3g} m): move it away from there or make it smaller')
            if crease < site.radius:
                raise ValueError(f'{self.label}: {site.text} reaches over a sharp edge of the solid ({crease:.3g} m away, radius '
                                 f'{site.radius:.3g} m), where a distance on the film from one face to the other is not well '
                                 'defined: draw the rounding of the edge, move the site onto one face, or make it smaller')
            normals = np.cross(loops.nodes[:, 1] - loops.nodes[:, 0], loops.nodes[:, 2] - loops.nodes[:, 0])
            normals *= np.sign((normals * loops.space.normals.mean(axis=1)).sum(axis=1))[:, None]
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            from .solver_surface import _nearest_on_triangles
            near = _nearest_on_triangles(place, loops.nodes[:, :3])[0] < site.radius
            if (normals[near] @ normals[element] < TURNED).any():
                raise ValueError(f'{self.label}: {site.text} has a radius of {site.radius:.3g} m, within which the film bends by '
                                 'more than 60 degrees or lies on another face (the far side of a thin plate): its distances '
                                 'are straight ones. Make it smaller')
            self._sites[index] = replace(site, position=place)
            self._site_spots.append((element, share))

    def _place_currents(self, loops, lines, handles) -> None:
        """Quanta of every edge line (film on the left) and of every loop around a handle; lines {number: (what, quanta)}
        and handles {part: [(what, quanta, section)]}: those known before, completed here."""
        for name, mask, quanta in self._holes:
            what = f"the object of persistent_current '{name}'"
            if not mask.any():
                raise ValueError(f'{self.label}: {what} holds no mesh element')
            mark = self._line_touched(loops, mask, what)
            self._mark(loops, lines, handles, self._centre(mask) if mark is None else mark, what, quanta)
        for name, points, quanta in self._marked_holes:
            for index, (point, own) in enumerate(zip(points, quanta)):
                self._mark(loops, lines, handles, point, f"position {index + 1} of persistent_current '{name}', "
                                                         f'{place_of(point)},', own)
        count = loops.space.n_components
        vortices = np.bincount(loops.part_of_element[[element for element, _ in self._spots]].astype(np.int64), self.quanta,
                               minlength=count).astype(np.int64)
        self.line_quanta, self._free_lines = np.zeros(len(loops.lines), dtype=np.int64), []
        for number, (_, quanta) in lines.items():
            self.line_quanta[number] = quanta * loops.axis_of_line(number)[1]
        self.handles, self.handle_quanta = [], []                                              # sections (dicts) and quanta
        for part in range(count):
            self._free_lines.append(self._free_line(loops, part, lines, int(vortices[part])))
            marked = handles.get(part, [])
            found, repeated = loops.handle_loops(part, [section['loop'] for _, _, section in marked])
            if repeated is not None:
                raise ValueError(f'{self.label}: {marked[repeated][0]} and {marked[repeated - 1][0]} give the current around '
                                 'the same hole, or it follows from the currents marked before: keep one of them')
            self.handles += [section for _, _, section in marked] + [self._section(loops, loop) for loop in found[len(marked):]]
            self.handle_quanta += [quanta for _, quanta, _ in marked] + [0] * (len(found) - len(marked))
        self.handle_quanta = np.array(self.handle_quanta, dtype=np.int64)

    def _free_line(self, loops, part, lines, vortices) -> int:
        """The edge line of a part that takes what vortices and named lines leave (booked here), -1 for a closed part."""
        own = [number for number, line in enumerate(loops.lines) if line['part'] == part]
        where = f'film part {part + 1}' if loops.space.n_components > 1 else 'the film'
        if not own:
            if vortices:
                raise ValueError(
                    f'{self.label}: {where} is closed (it has no edge), so the quanta of its vortices must add up to 0, not '
                    f'{vortices:+d}: every line around a vortex is also a line around all the others. Add a partner of '
                    f'{-vortices:+d}, e.g. on the underside, or an uncoated_solid (a post) that the film ends at')
            return -1
        rest = vortices - int(sum(self.line_quanta[number] for number in own))
        free = [number for number in own if number not in lines]
        if not free:
            if rest:
                raise ValueError(
                    f'{self.label}: the currents around the edges of {where} do not fit its vortices ({vortices:+d} quanta in '
                    'all). ' + (f'It has one edge, near {place_of(loops.lines[own[0]]["centre"])}, whose current is that of '
                                'the vortices: leave out the persistent_current, or add vortices' if len(own) == 1 else
                                'What comes in around one edge has to go around another: leave out one persistent_current, it '
                                'follows from the others'))
            return own[0]
        line = max(free, key=lambda number: loops.lines[number]['length'])
        self.line_quanta[line] = rest
        return line

    # ---- marks of currents ----
    def _line_touched(self, loops, mask, what):
        """The one edge line that the masked elements touch all along; None: none."""
        nodes = np.unique(self.solver.mesh.tets[mask])
        entities = loops.space.dof_entities
        found = [number for number, line in enumerate(loops.lines) if np.isin(entities[line['nodes']], nodes).all()]
        if len(found) > 1:
            raise ValueError(f'{self.label}: {what} touches {len(found)} edges of the film, near '
                             + ' and '.join(place_of(loops.lines[number]['centre']) for number in found[:4])
                             + ': type a position in or beside the one that is meant')
        return found[0] if found else None

    def _centre(self, mask) -> np.ndarray:
        mesh, chosen = self.solver.mesh, np.flatnonzero(mask)
        volumes = mesh.volumes(chosen)
        return volumes @ mesh.centroids(chosen) / volumes.sum()

    def _mark(self, loops, lines, handles, mark, what, quanta) -> None:
        """Book a current around an edge line (number) or around what a place (3,) marks (module header)."""
        if not isinstance(mark, int):
            around = loops.lines_around(mark)
            candidates = [(size, 'line', number) for size, number, _, _ in around]
            candidates += [(section['area'], 'handle', section) for section in loops.sections(mark)
                           if loops.goes_around_handle(section['loop'], section['part'])]
            if not candidates:
                raise ValueError(f'{self.label}: {what} marks no hole: neither an edge of the film goes around it nor the film '
                                 'of a hole or arm of a coated object. Put it in the middle of the hole, at the height of its '
                                 'edge or wall. (A hole with a coated bottom has no current of its own, only that of the '
                                 'vortices in it)')
            _, kind, mark = min(candidates, key=lambda entry: entry[0])
            if kind == 'handle':
                handles.setdefault(mark['part'], []).append((what, int(quanta), mark))
                return
            part = loops.lines[mark]['part']
            others = [line['length'] for number, line in enumerate(loops.lines) if line['part'] == part and number != mark]
            if len(around) == 1 and others and loops.lines[mark]['length'] > max(others):
                raise ValueError(f'{self.label}: {what} lies in no hole of the film, only its outer edge goes around it. Put it '
                                 'in the hole; the current along the outer edge follows from the vortices and holes')
        if mark in lines:
            raise ValueError(f'{self.label}: {lines[mark][0]} and {what} give the current around the same edge of the film: keep '
                             'one of them')
        lines[mark] = what, int(quanta)

    @staticmethod
    def _section(loops, loop) -> dict:
        """What the tables say of a loop that no plane cut out."""
        places = loops.nodes[loop[0], :3].mean(axis=1)
        centre = places.mean(axis=0)
        area = 0.5 * np.cross(places - centre, np.roll(places, -1, axis=0) - centre).sum(axis=0)
        axis = int(np.argmax(np.abs(area)))
        if area[axis] < 0.0:
            loop = loop[0][::-1], np.roll(loop[1][::-1], -1)
        return {'loop': loop, 'centre': centre, 'axis': axis}

    # ---- flow ----
    def _new_flow(self, density) -> SurfaceFlow:
        return SurfaceFlow(self.loops, density, self._spots, [section['loop'] for section in self.handles],
                           self._free_lines, solver=self.solver.linear_solver)

    @property
    def solution(self):
        """SurfaceFlowSolution of all vortices and currents."""
        if self._solution is None:
            self._solution = self.flow.solve(self.quanta, CIRCULATION_QUANTUM * self.line_quanta, self.handle_quanta)
        return self._solution

    def _sources(self) -> tuple:
        lines, currents = self.line_quanta.copy(), None
        lines[[line for line in self._free_lines if line >= 0]] = 0
        if len(self.quanta) and (lines.any() or self.handle_quanta.any()):
            currents = self.flow.solve(np.zeros(len(self.quanta)), CIRCULATION_QUANTUM * lines, self.handle_quanta)
        return self.positions, self.flow.elements, self.quanta, self.flow.mass, currents

    def _currents(self):
        """(number, centre, axis, quanta counter-clockwise about it, index of the line or None, of the loop or None)."""
        for index, line in enumerate(self.loops.lines):
            axis, sense = self.loops.axis_of_line(index)
            yield index + 1, line['centre'], axis, sense * int(self.line_quanta[index]), index, None
        for index, section in enumerate(self.handles):
            yield len(self.loops.lines) + index + 1, section['centre'], section['axis'], int(self.handle_quanta[index]), None, index

    def drawn_currents(self):
        """(number in the vortex_table, centre, axis, quanta, radius [m]) of every line with a current."""
        self._require_flow()
        for number, centre, axis, quanta, line, loop in self._currents():
            if quanta:
                places = (self.loops.lines[line]['points'][:, 0] if loop is None else
                          self.loops.nodes[self.handles[loop]['loop'][0], :3].mean(axis=1))
                yield number, centre, axis, quanta, float(np.linalg.norm(places - centre, axis=1).mean())

    def single_flows(self):
        """As FilmVortices, with (kind, number, x, y, z, quanta). A vortex of a closed film counts with its return flow spread
        over the part; with edges, with what it sends around the one that takes the rest."""
        self._require_flow()
        cores, still = self._cores(self.flow.elements, self.quanta), (np.zeros(len(self.loops.lines)),
                                                                     np.zeros(len(self.handles)))
        for index, (place, quanta) in enumerate(zip(self.positions, self.quanta)):
            own = np.zeros(len(self.quanta))
            own[index] = quanta
            yield (('vortex', index + 1, *map(float, place), int(quanta)),
                   self.flow.solve(own, *still, spread=True).velocity(cores))
        none = np.zeros(len(self.quanta))
        for number, centre, _, quanta, line, loop in self._currents():
            if not quanta or line in self._free_lines:
                continue
            lines, loops = (values.copy() for values in still)
            if line is None:
                loops[loop] = quanta
            else:
                lines[line] = CIRCULATION_QUANTUM * self.line_quanta[line]
            yield (('current', number, *map(float, centre), quanta), self.flow.solve(none, lines, loops).velocity(cores))

    def totals(self, core_radius) -> dict:
        """Kinetic energy [J], angular momentum (3,) [kg m^2/s]."""
        self._require_flow()
        return {'kinetic_energy': self.solution.energy(core_radius), 'angular_momentum': self.solution.angular_momentum()}

    def rows(self, core_radius) -> list:
        """(kind, number, x, y, z, quanta, axis, speed x, y, z, distance to the nearest edge, error of the speed) of every
        vortex, then of the current around every edge line and handle; None where a value has no meaning."""
        self._require_flow()
        speeds, errors = self.solution.vortex_velocities(core_radius)
        rows = [('vortex', index + 1, *map(float, place), int(quanta), None, *map(float, speed), away, float(error))
                for index, (place, quanta, speed, away, error) in enumerate(zip(self.positions, self.quanta, speeds,
                                                                                self._edge_distances, errors))]
        return rows + [('edge' if loop is None else 'handle', number, *map(float, centre), quanta, _AXES[axis], None, None,
                        None, None, None) for number, centre, axis, quanta, _, loop in self._currents()]

    def _corner_remedy(self) -> str:
        # bent faces have such corners where an edge line of the solid bends more than their elements follow
        return ('Make the elements smaller where the edges of the solid bend most' if self.solver.mesh.film_only else
                'Set geometry_order 2 in the mesh, which bends the faces of round shapes; those from a CAD file stay '
                'flat: refine the mesh there')

    def unsure_speeds(self, core_radius) -> list:
        """Warnings on vortices whose drift the mesh leaves open."""
        speeds, errors = self.solution.vortex_velocities(core_radius)
        sizes, own = np.linalg.norm(speeds, axis=1), np.abs(self.quanta)
        flow, false, warnings = self.flow, own * self.flow.corner_speeds()[0], []
        least = COARSE * CIRCULATION_QUANTUM * own / (2.0 * math.pi * flow.reaches)
        unsure = np.flatnonzero((false > UNSURE * sizes) & (false > least))
        if len(unsure):
            worst = unsure[np.argmax(false[unsure])]
            _, away, missing = (float(value[worst]) for value in flow.corner_speeds())
            warnings.append(
                f'{len(unsure)} vortex(es) lie too near to a corner of the mesh, e.g. vortex {worst + 1}: '
                f'{away * 1e9:.3g} nm from one where the elements of the mesh make a tip of '
                f'{math.degrees(missing):.2g} degrees that a smooth body does not have. About '
                f'{false[worst]:.2g} m/s of its {sizes[worst]:.2g} m/s come from there and are false (in '
                f'velocity_error). {self._corner_remedy()}, and keep vortices half an element away from its corners')
        errors = errors - false
        unsure = np.flatnonzero((errors > UNSURE * sizes) & (errors > least))
        if not len(unsure):
            return warnings
        worst = unsure[np.argmax(errors[unsure])]
        return [*warnings, f'the drift of {len(unsure)} vortex(es) is not resolved, e.g. of vortex {worst + 1}: '
                f'{np.linalg.norm(speeds[worst]):.2g} m/s with an error of about {errors[worst]:.2g} m/s '
                '(velocity_error). Refine the mesh of the surface around them']

    # ---- pins ----
    def _set_pins(self) -> None:
        self._pin_sites = None
        if not self._sites:
            return
        elements, mass, thickness = self._at_sites()
        depths = self._site_depths(self._sites, mass, thickness, self._speeds[elements].mean(axis=1))
        self._pin_sites = SurfaceSites([site.position for site in self._sites], [site.radius for site in self._sites], depths,
                                       [site.capture_radius for site in self._sites],
                                       [f'{index + 1} ({site.feature})' for index, site in enumerate(self._sites)])
        held = np.flatnonzero(self.held != FREE)
        if not len(held):
            return
        speeds = np.linalg.norm(self.solution.vortex_velocities(self._pin_core)[0][held], axis=1)
        limits = self._pin_sites.critical_speed(self.held[held], self.quanta[held], mass[self.held[held]])
        for number, site, speed, limit in zip(held + 1, self.held[held], speeds, limits):
            if speed > limit:
                self.solver.warn_once(f'pin {site}', (
                    f'{self._sites[site].text} cannot hold its vortex (number {number}): the flow of the others passes it at '
                    f'{speed:.3g} m/s, its critical velocity is {limit:.3g} m/s. What is drawn is no state of rest, a '
                    'vortex_motion releases it at once'))

    def normal_at(self, element) -> np.ndarray:
        """(3,) outward normal of the film in the middle of an element."""
        normal = self.solver.static_space.normals[element].mean(axis=0)
        return normal / np.linalg.norm(normal)

    def _at_sites(self, *fields) -> tuple:
        """(film elements (p,), D [kg/m^2], thickness [m], every further nodal field (n_dofs,)) at the sites."""
        from ...fem.assembly3d import _face_basis
        space, elements = self.solver.static_space, np.array([element for element, _ in self._site_spots], dtype=np.int64)
        basis = _face_basis(space.order, np.array([share for _, share in self._site_spots]))
        return elements, *((basis * np.asarray(own)[space.element_dofs[elements]]).sum(axis=1)
                           for own in (self._density, self._rest_thickness, *fields))

    def states(self) -> list:
        return ['free' if held == FREE else 'pinned' for held in self.held] + [None] * (len(self.loops.lines) + len(self.handles))

    def pin_rows(self, core_radius) -> list:
        """As in the base class for every site, then its z."""
        self._require_flow()
        if not self._sites:
            return []
        sites, places = self._pin_sites, np.arange(len(self._sites))
        _, mass, _, warm = self._at_sites(film_temperature(self.solver))
        holder = np.full(len(places), -1, dtype=np.int64)
        on_site = np.flatnonzero(self.held != FREE)
        holder[self.held[on_site]] = on_site
        taken, speeds = holder >= 0, np.zeros(len(places))
        quanta = np.where(taken, self.quanta[holder] if len(self.quanta) else 0, 1)
        if taken.any():
            speeds[taken] = np.linalg.norm(self.solution.vortex_velocities(core_radius)[0][holder[taken]], axis=1)
        limits, orbits = sites.critical_speed(places, quanta, mass), sites.orbit_rate(places, quanta, mass)
        offsets = np.linalg.norm(sites.rest_offset(places, quanta, mass, np.stack([speeds, 0.0 * speeds], axis=1)), axis=1)
        barriers, rows = sites.barrier(places, quanta, mass, speeds), []
        for k, site in enumerate(self._sites):
            held, attracts, heat = bool(taken[k]), sites.depths[k] > 0.0, K_B * float(warm[k])
            x, y, z = map(float, site.position)
            rows.append(('site', k + 1, site.feature, x, y, site.radius, float(sites.depths[k]),
                         float(sites.depths[k]) / heat if heat else None, float(limits[k]) if attracts else None,
                         float(orbits[k]) / (2.0 * math.pi) if attracts else None, int(holder[k]) + 1 if held else None,
                         int(quanta[k]) if held else 0, float(speeds[k]) if held else None,
                         float(speeds[k] / limits[k]) if held else None, float(offsets[k]) if held else None,
                         float(barriers[k]) if attracts else None,
                         float(barriers[k]) / heat if attracts and heat else None, z))
        return rows

    # ---- motion ----
    @property
    def charts(self) -> ChartFlow:
        """The flow for vortices that move, on the film at rest."""
        self._require_flow()
        if self._charts is None or self._charts[0] is not self.flow:
            self._charts = self.flow, ChartFlow(self.loops, self._density, [section['loop'] for section in self.handles],
                                                self._free_lines)
        return self._charts[1]

    def _solve_rest(self, space) -> None:
        super()._solve_rest(space)
        if self.motion is None or self.path.duration is None and self.solver.time_stepper is None:
            return
        if space.order != 2:
            raise ValueError(f'{self.label}: vortices that move on a 3D solid need the setting discretization '
                             "'quadratic'")

    def _outer_lines(self) -> list:
        """Per edge line whether the film ends there at its outer edge: it does not widen from there (as from a post)."""
        flow = self.charts
        inside = np.bincount(flow.faces.corners.ravel(), flow.faces.angles.ravel(), minlength=len(flow.loops.line_of_node))
        turns = [float((math.pi - inside[np.unique(self.loops.edges[line['edges']])]).sum()) for line in self.loops.lines]
        return [turn > WIDENS for turn in turns]

    def _begin_motion(self, end) -> tuple:
        """(SurfaceMotion, MovingVortices as drawn, SurfaceHistory with the start)."""
        motion, flow, pinning = self.motion, self.charts, None
        if self.has_pins:
            pinning = Pinning(self._pin_sites, self._surface, capture=self._capture,
                              temperature=self.solver.helium.temperature, seed=self._seed)
        pairs = None if motion.pairs is None else SurfacePairs(flow, motion.pairs.velocity, motion.pairs.most, motion.capture)
        self.pairs = pairs
        mover = SurfaceMotion(flow, motion.friction, motion.transverse, motion.core_radius, motion.capture, pinning=pinning,
                              release_velocity=motion.release_velocity, edge_nucleation=motion.edge_nucleation,
                              outer=self._outer_lines() if motion.release_velocity is not None else (), pairs=pairs, end=end,
                              warn=self.solver.warn_once)
        vortices = MovingVortices(flow, flow.locate(self.positions), self.quanta, self.line_quanta, self.handle_quanta,
                                  motion.core_radius, self.held)
        history = SurfaceHistory(len(self.quanta))
        mover.start(vortices, 0.0)
        mover.record(history, vortices, 0.0)
        return mover, vortices, history

    def trajectories(self, duration, samples) -> SurfaceHistory:
        """The vortices over `duration` [s] on the film at rest, from their drawn places."""
        mover, vortices, history = self._begin_motion(float(duration))
        mover.advance(vortices, np.linspace(0.0, float(duration), int(samples) + 1), history)
        history.path = mover.path
        return history

    def flow_energies(self, history, density, core) -> np.ndarray:
        flow = ChartFlow(self.loops, density, [section['loop'] for section in self.handles], self._free_lines)
        return np.array([flow.solve(flow.locate(places), quanta, CIRCULATION_QUANTUM * lines, loops).energy(core)
                         for (places, quanta), lines, loops in zip(sources_along(history), history.line_quanta,
                                                                   history.loop_quanta)])

    def read_at(self, field, places) -> np.ndarray:
        found, space = self.charts.locate(places), self.loops.space
        return (QUADRATIC.read(found.shares)[0] * field[space.element_dofs[found.element]]).sum(axis=1)

    def drawn_quanta(self, history) -> np.ndarray:
        """(t, lines and loops) quanta as in the vortex_table: counter-clockwise about the + side of the axis of each."""
        senses = [self.loops.axis_of_line(number)[1] for number in range(len(self.loops.lines))]
        lines = np.array(history.line_quanta).reshape(len(history.times), -1) * np.array(senses, dtype=np.int64)
        return np.concatenate([lines, np.array(history.loop_quanta).reshape(len(history.times), -1)], axis=1).astype(np.int64)

    def motion_warnings(self, history) -> list:
        """What the mesh leaves open of the speeds."""
        flow, found = self.charts, []
        faces = flow.faces
        tips = np.abs(faces.tips[np.unique(faces.corners)])
        if tips.max(initial=0.0) > FACETS:
            found.append('the faces of the mesh do not follow the round solid (corners of up to '
                         f'{math.degrees(tips.max()):.2g} degrees that it does not have). What they do to a vortex '
                         'nearby is spread over the elements around, but speeds are off by some per cent: on a sphere '
                         'of 600 (1800) flat faces by 6 % (3 %) at a typical place and up to 37 % (7 %) at some, '
                         'with bent ones by up to 0.5 % (0.1 %). '
                         f'{self._corner_remedy()} until the paths no longer change')
        if self.pairs is not None:
            found += self.pairs.doubts.values()
        found += history.doubts.values()
        if is_warmed(self.solver):
            steps, spans = np.linalg.norm(np.diff(history.positions, axis=0), axis=2), np.diff(history.times)
            fastest = float(np.nan_to_num(steps[spans > 0.0] / spans[spans > 0.0][:, None]).max(initial=0.0))
            found += return_flow_texts(self.solver, [], beside=fastest)[1]
        off = history.mesh_error()
        if off > UNBALANCED:
            found.append(f'the mesh gets {off:.2g} of the energy along the ways wrong (energy_balance, mesh_work_sum): the '
                         'elements are too large for how the thickness of the film changes on the way of the vortices (thin '
                         'at the sharp edges of the solid, above all). Refine the mesh there')
        return found + friction_doubts(history, history.losses[-1], self.motion.friction)

    def motion_notes(self) -> list:
        loops, notes = self.loops, ['the film is at rest, and the arrows of its flow in the picture are those of the start']
        light = pulling_light(self.solver)
        if light or is_warmed(self.solver):
            causes = [f"'{name}' (light)" for name in light] + ['the heat of the solid'] * is_warmed(self.solver)
            notes.append(f"the film on which the vortices move is shaped by {' and '.join(causes)}, the same all "
                         'the time')
        beside = np.unique(loops.edge_elements[loops.creases])
        if len(beside) and not self.charts.uniform:
            size, thickness = float(np.median(self.solver.element_sizes[beside])), self.mean_thickness(beside)
            if size > THIN_ELEMENT * thickness:
                notes.append(f'the film elements at the sharp edges of the solid are {size:.2g} m long, the film there is '
                             f'{thickness:.2g} m thick: how much thinner it gets at an edge, and with that whether the edge '
                             'holds a vortex, is resolved with elements of a few film thicknesses there, or with the '
                             'rounding of the edge drawn')
        return notes

    # time participant (still_film.StillFilm)
    def advance(self, solver, state, t, dt) -> None:
        if self._mover is None or t < self.history.times[-1] - 0.5 * dt:                    # the first step, or a new start
            self._mover, self.present, self.history = self._begin_motion(math.inf)
        self._mover.advance(self.present, [t, t + dt], self.history)
        self.history.path = self._mover.path

    def dt_limit(self) -> float:
        return math.inf

    # ---- snapshots ----
    def solution_state(self) -> dict | None:
        if self._mover is None:
            return None
        return {'mover': self._mover.solution_state(), 'present': self.present.copy(), 'history': self.history.copy()}

    def restore_solution(self, state) -> None:
        self._mover = self.present = self.history = None
        if state is not None:
            self._mover, *_ = self._begin_motion(math.inf)
            self._mover.restore_solution(state['mover'])
            self.present, self.history = state['present'].copy(), state['history'].copy()

    # ---- splitting (module header) ----
    def splitting(self, eigen_solve) -> tuple:
        self._require_flow()
        if not (self.quanta.any() or self.line_quanta.any() or self.handle_quanta.any()):
            return [], ['no row: the film has no vortex and no current, and only a flow makes pairs of waves that run in '
                        'opposite senses']
        return super().splitting(eigen_solve)

    def _rigid_rotations(self, space) -> list:
        """Rigid turns about x, y and z: the part along the surface."""
        flows = [np.cross(axis, space.points) for axis in np.eye(3)]
        return [flow - (flow * space.normals).sum(axis=-1, keepdims=True) * space.normals for flow in flows]

    def _solid_turns(self, rest, modes) -> list:
        """The part of the vibrating solid in H_ab of the rigid rotations (module header)."""
        space = rest.space
        moved = np.stack([rest.wall.shapes @ mode.extra['solid'] for mode in modes])                   # (k, n_dofs, 3)
        sizes, products = np.empty(len(modes)), np.empty((3, len(modes), len(modes)), dtype=moved.dtype)
        for index, (mode, shape) in enumerate(zip(modes, moved)):
            values, slopes = surface_motion(space, shape)
            sizes[index] = math.sqrt(mode.solid_share / space.integral((np.abs(values) ** 2).sum(axis=-1)))
            for product, axis in zip(products, np.eye(3)):
                turned = np.einsum('mqcd,mqd->mqc', slopes, np.cross(axis, space.points)) - np.cross(axis, values)
                loads = np.stack([space.load(turned[..., c]) for c in range(3)], axis=1)
                product[:, index] = np.einsum('knc,nc->k', moved.conj(), loads)
        products *= sizes[:, None] * sizes
        return [0.5j * (product - product.conj().T) for product in products]

    def _modes_at_rest(self, rest, asked):
        """Modes at rest with all their equals: more than asked for where many crowd, without those at the end of the
        list, whose equals may lie beyond it. `beyond`: whole groups that the search met anyway."""
        solver, wanted = self.solver, asked + EXTRA_MODES
        for _ in range(MODE_TRIES):
            found = solve_film_modes(rest, solver.target_frequency, wanted, eigen_solver=solver.eigen_solver,
                                     report=solver.search_report, what=AT_REST, beyond=EXTRA_PAIRS)
            omega = np.array([mode.omega.real for mode in found.modes])
            away = np.abs(omega - 2.0 * math.pi * solver.target_frequency)
            whole = away < away.max() - EQUAL_MODES * omega
            if len(omega) < wanted or whole[np.argsort(away, kind='stable')[:asked]].all():
                break
            wanted += max(4, wanted // 2)
        else:
            solver.warn_once('crowded waves', f'more than {len(omega)} waves crowd at the end of the resonances asked for: '
                                              'their splitting is left out, ask the study for more resonances')
        if len(omega) < wanted:                                                 # all the film has
            return found
        if not whole.any():
            raise ValueError(f'{self.label}: no splitting: all {len(omega)} waves near {solver.target_frequency:.6g} Hz have '
                             'the same frequency. Ask the study for more resonances')
        # the last group asked for is whole where the search met another one behind it
        met = (*found.modes, *found.beyond)
        away = [abs(mode.omega.real - 2.0 * math.pi * solver.target_frequency) for mode in met]
        last = max(away)
        whole = [far < last - EQUAL_MODES * mode.omega.real for far, mode in zip(away, met)]
        count = len(found.modes)
        return replace(found, modes=tuple(mode for mode, kept in zip(met[:count], whole) if kept),
                       beyond=tuple(mode for mode, kept in zip(met[count:], whole[count:]) if kept), cut_multiplet=False)

    def _find_pairs(self, omega, turns, total, least, notes, asked) -> list:
        # equal pairs (m = 1 and 2 of l = 2 on a sphere) part by the turn that is most like the flow
        shares = np.array([np.vdot(turn, total).real for turn in turns])
        if not shares.any():
            shares = np.sqrt([1.0, 2.0, 3.0])
        uneven = sum(share * turn for share, turn in zip(shares / np.abs(shares).max(), turns))
        least = LEAST_FLOW * float(np.abs(total).max())
        if self.solver.solid_name is not None:
            order = np.argsort(omega, kind='stable')
            group = np.empty(len(omega), dtype=np.int64)
            group[order] = np.concatenate([[0], np.cumsum(np.diff(omega[order]) > EQUAL_MODES * omega[order][1:])])
            beside = group[:, None] == group
            partner = (beside & (np.abs(total) >= least)).any(axis=1)
            total = np.where(beside | ~(partner[:, None] & partner), total, 0.0)
        return self._pairs(omega, total, uneven, least, notes, asked)

    @staticmethod
    def _partner_coupling(omega, turns, total, fraction) -> tuple:
        # over the distance, as any two waves may couple here
        distance = np.abs(omega[:, None] - omega) / np.maximum(omega[:, None], omega)
        near = (distance < FAR_PAIR) & (np.abs(total) >= LEAST_FLOW * float(np.abs(total).max()))
        return (np.where(near, total, 0.0) / (distance + EQUAL_MODES),
                np.finfo(float).tiny)

    @staticmethod
    def _sense_of(within, turns, least, sources, parts) -> tuple:
        turns = [within(turn) for turn in turns]
        about = np.array([turn[0, 1].imag for turn in turns])
        size = float(np.linalg.norm(about))
        if size >= least:
            axis = about / size
            axis = axis * math.copysign(1.0, axis[np.argmax(np.abs(axis))])
            return sum(own * turn for own, turn in zip(axis, turns)), *map(float, axis)
        parts = [within(part) / source[-1] for source, part in zip(sources, parts)]
        strengths = [abs(part[0, 1]) for part in parts]
        first = next(index for index, strength in enumerate(strengths) if strength >= LEAST_FLOW * max(strengths))
        return parts[first], None, None, None
