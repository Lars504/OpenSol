"""SurfaceTraps: where the uneven thickness of a superfluid film on a 3D solid holds a vortex, how firmly and for how long:
the search of vortex_traps.py on bent faces. Host numpy."""
# Energy, rates, basins, rings and the columns: header of vortex_traps.py. What is different here:
#
# Flow. vortex_flow_charts.ChartFlow, that of the vortices that move. A vortex alone needs an edge line around which its
# flow comes back: a closed film has no trap_table. On a film with several edges the longest that no persistent_current
# names takes it (vortices_surface.py), so near the middle of a bar with two bare ends W has the slope of that choice.
# A film with handles (coated walls of holes that go through the solid) is refused: a vortex that goes around such a hole
# comes back to the same place with another current through it, so W is no function of the place.
#
# Map. Exact solves at all corners of the mesh. Between two of them W follows from both values and slopes (cubic along the
# mesh edge); beside sharp bends and edge lines, where slopes jump or grow, the middles are solved too.
#
# Ways on the film. A step in the plane that touches the film at a place is walked on the film in pieces of PACE x the
# shortest side of the element, each laid back onto the film, its direction turned with the film: the straightest way,
# around rounded edges too. It ends at edge lines and sharp bends.
#
# Sharp bends of the solid hold vortices by themselves (thin film, and the kink that the bend gives W): vortex_motion
# holds them there. Minima on one are no rows of the table, `sharp_edge` is the way out into them.
#
# Beside a sharp bend, where surface tension thins the film within some 100 nm. Exact solves on top of a disk (3 um, sharp
# rim) less the curve of the round film (vortex_outline.py), both from 1.5 um inside on, in e0 D; W falls by 1.3 to 90 nm:
#   distance to the rim [nm]                  350     250     175     125     90      60     40     25     15     8
#   10 nm film, elements 61 nm at the rim, 150 inside -.005 -.008 -.010 -.014 -.02 -.05 +.20 +.09 -.22 -.36
#               70 everywhere                -.001   -.001   -.001   +.002   +.001   +.01   +.02   +.12   +.02   -.15
#   20 nm film, 150 nm everywhere            +.06    +.08    +.11    +.16    +.49    +.31   -.04   -.28   -.34   -.29
# So from BESIDE elements on W is good to 2 to 3 % of what it fell by, nearer it is off by up to UNSURE e0 D: a warning.
import math

import numpy as np

from .film_charts import QUADRATIC
from .laws import CIRCULATION_QUANTUM
from .surface_loops import SurfaceLoops, place_of
from .vortex_flow_charts import ChartFlow, Places, TooCoarse
from .vortex_light import film_mass
from .vortex_traps import LINE_POINTS, RAY_POINTS, VortexTraps, _Search

NEAREST = 3                    # elements of those around that a point is laid on, to take the nearest
PACE = 0.25                    # x the shortest side of an element: pieces of a way on the film
FAN = 96                       # least number of rays of the map (_Waves tells waves of a third as many)
BEYOND = 3.0                   # x the distance to the pass: how far the rays around a point trap go
JUMPS = 1e-3                   # x e0 D: what the energies of two charts are apart, no hollow
BESIDE = 2.0                   # elements to a sharp bend below which the mesh does not resolve how the film gets thin there ..
UNSURE = 0.5                   # .. and x e0 D, by how much the energy is off then
SHARP_EDGE = 'sharp_edge'


class SurfaceTraps(VortexTraps):
    """Module header, for one solver of a film on a 3D solid (`solver.vortex_traps`)."""

    own_columns = (('z', 'm'), ('pass_z', 'm'))

    def check_film(self) -> None:
        """ValueError for a film that has no energy of one vortex, before anything is solved."""
        vortices = self.solver.vortices
        self._refuse(SurfaceLoops(self.solver.static_space, self.solver.label) if vortices is None else vortices.loops)

    def _flow(self) -> tuple:
        """(ChartFlow, circulations around the edge lines [m^2/s], thickness (n_dofs,)) of the film at rest."""
        solver, profile, vortices = self.solver, self.solver.profile, self.solver.vortices
        if vortices is not None:
            vortices._require_flow()
            if self._own is None or self._own[0] is not profile:
                self._refuse(vortices.loops)
                circulations = CIRCULATION_QUANTUM * vortices.line_quanta.astype(np.float64)
                circulations[[line for line in vortices._free_lines if line >= 0]] = 0.0      # follow in ChartFlow.solve
                self._own = profile, vortices.charts, circulations
            return *self._own[1:], vortices._rest_thickness
        if self._own is None or self._own[0] is not profile:
            loops = SurfaceLoops(solver.static_space, solver.label) if self._own is None else self._own[1].loops
            self._refuse(loops)
            free = [max((number for number, line in enumerate(loops.lines) if line['part'] == part),
                        key=lambda number: loops.lines[number]['length']) for part in range(loops.space.n_components)]
            self._own = (profile, ChartFlow(loops, film_mass(solver, profile.thickness), free_lines=free),
                         np.zeros(len(loops.lines)))
        return *self._own[1:], profile.thickness

    def _refuse(self, loops) -> None:
        if self.solver.filled is not None or self.solver.corner_turn is not None:
            raise ValueError(f'{self.label}: filled volumes and helium in inner corners are left out of the flow around a '
                             'vortex, so traps beside them are not known. Remove or disable filled_volume and corner_helium, '
                             'or this trap_table')
        if loops.space.order != 2:
            raise ValueError(f'{self.label}: traps on a 3D solid need the setting discretization \'quadratic\'')
        with_edge = {line['part'] for line in loops.lines}
        closed = [part + 1 for part in range(loops.space.n_components) if part not in with_edge]
        if closed:
            raise ValueError(f'{self.label}: the film is closed (part {closed[0]} of {loops.space.n_components}, no edge), and '
                             'there is no single vortex on a closed film, so no energy of one. Let the film end at a post or '
                             'foot (uncoated_solid)')
        if (np.asarray(loops.genus) > 0).any():
            raise ValueError(f'{self.label}: the film runs through a hole of the solid. A vortex that goes around such a hole '
                             'comes back with another current through it: its energy is no function of the place, so there '
                             'is no trap_table here. vortex_motion follows vortices on such a film. Leave the '
                             'wall of the hole bare, or take a body without the hole')

    def edges(self):
        return self._flow()[0].loops

    def _search(self, *film) -> '_SurfaceSearch':
        return _SurfaceSearch(self, *film)

    def _energies(self, mass, traps, circulations) -> np.ndarray:
        flow = self._flow()[0]
        other = ChartFlow(flow.loops, mass, free_lines=flow.free_lines)
        return np.array([np.subtract(*(other.solve(other.locate(place[None]), [sense], circulations).energy(self.core)
                                       for place in (trap.outlet, trap.place))) for sense, trap in traps])

    @staticmethod
    def _mass_of(flow) -> np.ndarray:
        return flow.mass_field

    def _own_values(self, trap) -> tuple:
        return float(trap.place[2]), float(trap.outlet[2])


class _Edges:
    """What _Search asks of vortex_flow.FilmEdges."""

    def __init__(self, loops):
        self.loops, self.n_loops = loops, len(loops.lines)
        self.hole_of_loop = np.arange(self.n_loops)
        self.dofs = [np.unique(np.concatenate([line['nodes'], self.middles(line['edges'])])) for line in loops.lines]
        self.ends = loops.rims | loops.creases

    def middles(self, edges) -> np.ndarray:
        """Film dofs in the middles of mesh edges."""
        loops = self.loops
        return loops.space.element_dofs[loops.edge_elements[edges, 0], 3 + loops._local[edges, 0]]

    def locate(self, points) -> tuple:
        """(elements (n,), -1: not a place, barycentrics (n, 3))."""
        found = [(0.0, -1, np.zeros(3)) if np.isnan(point).any() else self.loops.locate(point)[:3] for point in points]
        return np.array([own[1] for own in found], dtype=np.int64), np.array([own[2] for own in found])

    def nearest(self, points) -> tuple:
        """((n,) [m] to the next edge line or sharp bend,)."""
        return (np.array([self.loops.distance_to(point, self.ends) for point in points]),)


class _SurfaceSearch(_Search):
    """The traps of one sense on bent faces."""

    pieces = {6: ((0, 3, 4), (1, 3, 5), (2, 4, 5), (3, 4, 5))}                # edges ab, ac, bc of space_surface.py

    def __init__(self, owner, flow, circulations, thickness, sense):
        self.owner, self.flow, self.circulations, self.sense = owner, flow, circulations, sense
        self.thickness, self.core, self.space = thickness, owner.core, flow.film
        self.faces, self.loops, self.edges = flow.faces, flow.loops, _Edges(flow.loops)
        self._set_film(owner.solver)
        around = np.argsort(self.faces.corners.ravel(), kind='stable')                     # elements that share a corner
        starts = np.concatenate([[0], np.cumsum(np.bincount(self.faces.corners.ravel(), minlength=self.space.n_dofs))])
        beside = [np.unique(np.concatenate([around[starts[node]:starts[node + 1]] // 3 for node in nodes]))
                  for nodes in self.faces.corners]
        self._beside = np.full((len(beside), max(map(len, beside))), -1, dtype=np.int64)
        for row, own in zip(self._beside, beside):
            row[:len(own)] = own
        chords = self.faces.nodes[:, [1, 2, 2]] - self.faces.nodes[:, [0, 0, 1]]
        self._shortest = np.linalg.norm(chords, axis=-1).min(axis=1)
        self._ends = self.edges.ends[self.loops.element_edges]                             # (m, 3): opposite c, b, a

    # ---- the film ----
    def _rest(self) -> None:
        self.still = 0.0
        self.still = self._gone(self.circulations)

    def _solve(self, element, shares) -> tuple:
        """(W [J], grad W (3,) [J/m], D) of the vortex at a place of an element."""
        found = self.flow.solve(self.flow._places(np.array([element]), shares[None]), [self.sense], self.circulations)
        mass = float(found.roots[0]) ** 2
        slope = CIRCULATION_QUANTUM * self.sense * mass * np.cross(self._normals(np.array([element]), shares[None])[0],
                                                                   found.vortex_velocities(self.core)[0])
        return found.energy(self.core) - self.still, slope, mass

    def exact(self, place) -> tuple | None:
        if np.isnan(place).any():
            return None
        _, element, shares, _ = self.loops.locate(place)
        try:
            energy, slope, mass = self._solve(element, shares)
        except TooCoarse:
            return None
        return energy, slope, mass, float(self._read(self.thickness, np.array([element]), shares[None])[0]), float(
            self.sizes[element])

    def _read(self, values, elements, reference) -> np.ndarray:
        return (QUADRATIC.read(reference)[0] * values[self.space.element_dofs[elements]]).sum(axis=1)

    def _normals(self, elements, shares) -> np.ndarray:
        """(n, 3) unit vectors out of the solid."""
        tangents = np.einsum('nka,nkc->nac', QUADRATIC.read(shares)[1], self.faces.nodes[elements])
        normals = np.cross(tangents[:, 0], tangents[:, 1]) * self.faces.sides[elements][:, None]
        return normals / np.linalg.norm(normals, axis=1)[:, None]

    def _frame(self, place) -> np.ndarray:
        _, element, shares, _ = self.loops.locate(place)
        normal = self._normals(np.array([element]), shares[None])[0]
        first = np.eye(3)[int(np.argmin(np.abs(normal).round(6)))]
        first = first - (first @ normal) * normal
        first /= np.linalg.norm(first)
        return np.stack([first, np.cross(normal, first)])

    # ---- ways on the film ----
    def _nearest(self, points, elements) -> tuple:
        """(elements (n,), shares (n, 3), places (n, 3)) nearest to points (n, 3), among those beside elements (n,)."""
        candidates = self._beside[elements]
        rows, columns = np.nonzero(candidates >= 0)
        own = candidates[rows, columns]
        table = np.full(candidates.shape, -np.inf)                                  # how far inside, as flat triangles
        table[rows, columns] = self._laid(points[rows], own, np.full((len(own), 3), 1.0 / 3.0)).min(axis=1)
        best = np.argsort(-table, axis=1, kind='stable')[:, :NEAREST]
        rows = np.repeat(np.arange(len(points)), best.shape[1])
        own, target = candidates[rows, best.ravel()], points[rows]
        shares = np.full((len(own), 3), 1.0 / 3.0)
        for _ in range(8):                                                                 # as SurfaceLoops.locate
            shares = np.maximum(self._laid(target, own, shares), 0.0)
            shares /= shares.sum(axis=1, keepdims=True)
        places = np.einsum('kn,knc->kc', QUADRATIC.read(shares)[0], self.faces.nodes[own])
        away = np.where(own >= 0, np.linalg.norm(places - target, axis=1), np.inf).reshape(best.shape)
        kept = np.arange(len(points)) * best.shape[1] + np.argmin(away, axis=1)
        return own[kept], shares[kept], places[kept]

    def _laid(self, points, elements, shares) -> np.ndarray:
        """(k, 3) shares after one Newton step towards the feet of points (k, 3) on elements (k,), also outside of them."""
        values, slopes = QUADRATIC.read(shares)
        nodes = self.faces.nodes[elements]
        away = points - np.einsum('kn,knc->kc', values, nodes)
        one, two = np.moveaxis(np.einsum('kna,knc->kac', slopes, nodes), 1, 0)
        g11, g12, g22 = (one * one).sum(axis=1), (one * two).sum(axis=1), (two * two).sum(axis=1)
        p, q, size = (one * away).sum(axis=1), (two * away).sum(axis=1), g11 * g22 - g12 ** 2
        s, t = (g22 * p - g12 * q) / size, (g11 * q - g12 * p) / size
        return shares + np.stack([-s - t, s, t], axis=1)

    def _walk(self, elements, places, rays, lengths) -> tuple:
        """(elements (n,), -1: over an end of the film or a sharp bend, shares, places, unit vectors) after ways of lengths
        (n,), not 0, from places in directions `rays` (n, 3); of a length 0: the place itself."""
        elements, places, rays, left = elements.copy(), places.copy(), rays.copy(), np.array(lengths, dtype=np.float64)
        shares = np.zeros((len(elements), 3))
        way = np.sign(left)
        rays, left = rays * way[:, None], np.abs(left)
        still = (elements >= 0) & (left == 0.0)
        if still.any():
            elements[still], shares[still], places[still] = self._nearest(places[still], elements[still])
        going = (elements >= 0) & ~still
        while going.any():
            rows = np.flatnonzero(going)
            step = np.minimum(left[rows], PACE * self._shortest[elements[rows]])
            targets = places[rows] + step[:, None] * rays[rows]
            own, share, place = self._nearest(targets, elements[rows])
            at_end = ((share[:, [2, 1, 0]] < 1e-12) & self._ends[own]).any(axis=1)
            over = at_end & (np.linalg.norm(targets - place, axis=1) > 1e-9 * step)
            normals = self._normals(own, share)
            turned = rays[rows] - (rays[rows] * normals).sum(axis=1)[:, None] * normals
            size = np.linalg.norm(turned, axis=1)
            over |= size < 0.1                                                             # no smooth way on
            rays[rows] = turned / np.where(size > 0.0, size, 1.0)[:, None]
            elements[rows], shares[rows], places[rows] = np.where(over, -1, own), share, place
            left[rows] -= step
            going[rows] = ~over & (left[rows] > 1e-12 * step)
        places[elements < 0] = np.nan
        return elements, shares, places, rays * np.where(way == 0.0, 1.0, way)[:, None]

    def _start(self, centre, count) -> tuple:
        _, element, _, place = self.loops.locate(centre)
        return np.full(count, element, dtype=np.int64), np.tile(place, (count, 1))

    def _go(self, place, steps) -> np.ndarray:
        steps = np.asarray(steps, dtype=np.float64)
        lengths = np.linalg.norm(steps, axis=1)
        rays = steps / np.where(lengths > 0.0, lengths, 1.0)[:, None] @ self._frame(place)
        return self._walk(*self._start(place, len(steps)), rays, lengths)[2]

    def _fan(self, centre, angles, radii) -> tuple:
        rays = np.stack([np.cos(angles), np.sin(angles)], axis=1) @ self._frame(centre)
        return self._walk(*self._start(centre, len(rays)), rays, radii)[2:]

    def _girth(self, places, angles, radii):
        flat = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
        own, plane = (np.linalg.norm(np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0), axis=1) for line in (places, flat))
        return own / plane

    def _middle(self, hill, centre) -> np.ndarray:
        return self.loops.locate(centre)[3]

    def _outside(self, piece) -> np.ndarray:
        """Those with every edge line of their film part: a ring has some on either side, or the whole film on one."""
        found = {}
        for line, dofs in zip(self.loops.lines, self.edges.dofs):
            own = set(np.unique(piece[dofs]).tolist())
            found[line['part']] = found.get(line['part'], own) & own
        return np.array(sorted(set().union(*found.values())), dtype=np.int64)

    def _towards(self, centre, places, radii, point) -> tuple:
        away = np.nan_to_num(np.linalg.norm(places - point, axis=2), nan=np.inf)
        ray, step = np.unravel_index(int(np.argmin(away)), away.shape)
        return int(ray), float(radii[step])

    def _rays(self, values, centre, reach=None) -> tuple:
        size = float(np.median(self.sizes))
        far = (0.5 * math.pi * float(np.ptp(self.space.dof_points, axis=0).max()) if reach is None else BEYOND * reach)
        count = 2 * int(min(max(FAN, 2.0 * math.pi * far / size), LINE_POINTS[0])) // 2
        angles = 2.0 * math.pi * np.arange(count) / count
        radii = np.linspace(0.0, far, max(RAY_POINTS, int(2.0 * far / size)))
        elements, places = self._start(centre, count)
        rays = np.stack([np.cos(angles), np.sin(angles)], axis=1) @ self._frame(centre)
        kept = []
        for step in np.diff(radii, prepend=0.0):
            elements, shares, places, rays = self._walk(elements, places, rays, np.full(count, step))
            kept.append((elements.copy(), shares, places))
        elements, shares, places = (np.stack(own, axis=1) for own in zip(*kept))
        found, on = np.full(elements.shape, np.nan), elements >= 0
        found[on] = self._read(values, elements[on], shares[on])
        return radii, found, elements, shares, places

    def _steepest(self, place, outlet) -> float:
        """NaN where no way straight towards the pass leads there."""
        elements, at = self._start(place, 1)
        way, length = [(place, 0.0)], float(np.linalg.norm(outlet - place))
        step = min(length / 24.0, PACE * float(self._shortest[elements[0]]))
        while np.linalg.norm(outlet - at[0]) > 1.5 * step:
            ray = outlet - at[0]
            normal = self._normals(elements, self._nearest(at, elements)[1])[0]
            ray = ray - (ray @ normal) * normal
            size = float(np.linalg.norm(ray))
            if way[-1][1] > 4.0 * length or not size > 0.0:
                return math.nan
            elements, _, at, _ = self._walk(elements, at, ray[None] / size, [step])
            if elements[0] < 0:
                return math.nan
            way.append((at[0], way[-1][1] + step))
        places, along = np.array([own for own, _ in way] + [outlet]), np.array([own for _, own in way])
        along = np.append(along, along[-1] + float(np.linalg.norm(outlet - places[-2])))
        shares = np.linspace(0.0, along[-1], 9)[1:-1]
        slopes = [0.0]
        for share in shares:
            index = int(np.searchsorted(along, share))
            ahead = places[index] - places[index - 1]
            part = (share - along[index - 1]) / (along[index] - along[index - 1])
            found = self.exact(places[index - 1] + part * ahead)
            if found is None:
                return math.nan
            slopes.append(float(found[1] @ ahead) / float(np.linalg.norm(ahead)))
        return self._largest(np.array([*slopes, 0.0]))

    # ---- map ----
    def _estimate(self) -> tuple:
        """W by exact solves (module header), with the size of the basins that are none."""
        flow, loops, edges = self.flow, self.loops, self.edges
        count = self.space.n_dofs
        values, slopes = np.full(count, np.nan), np.zeros((count, 3))
        for number, dofs in enumerate(edges.dofs):                          # over the edge line: gone, with its quantum
            joined = self.circulations.copy()
            joined[number] -= CIRCULATION_QUANTUM * self.sense
            values[dofs] = self._gone(joined)
        spots = np.eye(3)
        for element, nodes in enumerate(self.faces.corners):
            for corner in np.flatnonzero(np.isnan(values[nodes]) & (slopes[nodes] == 0.0).all(axis=1)):
                try:
                    values[nodes[corner]], slopes[nodes[corner]], _ = self._solve(element, spots[corner])
                except TooCoarse:
                    slopes[nodes[corner]] = np.inf
        ends = np.zeros(count, dtype=bool)
        ends[loops.edges[edges.ends].ravel()] = True
        for edge, (first, second) in enumerate(loops.edges):
            middle = edges.middles(np.array([edge]))[0]
            if not np.isnan(values[middle]):
                continue
            if ends[first] or ends[second]:
                try:
                    values[middle] = self._solve(int(loops.edge_elements[edge, 0]),
                                                 self.faces.edge_shares(int(loops._local[edge, 0]), np.array([0.5]))[0])[0]
                except TooCoarse:
                    pass
            elif not np.isnan(values[[first, second]]).any():
                points = self.space.dof_points
                way, beside = points[second] - points[first], points[middle] - 0.5 * (points[first] + points[second])
                values[middle] = 0.5 * (values[first] + values[second]
                                        + float((slopes[first] - slopes[second]) @ way) / 4.0
                                        + float((slopes[first] + slopes[second]) @ beside))
        values, missing = self._filled(values)
        if missing:
            self.warnings.append(f'at {missing} of {count} points of the film the mesh is too coarse to follow a vortex: '
                                 'their energies are those of the points around, traps there are not seen. Give the object '
                                 'a smaller dx where it bends or narrows')
        return values, JUMPS * self.unit * float(flow.mass_field.max())

    def _gone(self, circulations) -> float:
        """W of a vortex that left over an edge line."""
        none = Places(np.empty(0, dtype=np.int64), np.empty(0, dtype=complex), np.empty(0, dtype=np.int64), np.empty((0, 3)))
        return self.flow.solve(none, [], circulations).energy(self.core) - self.still

    def _filled(self, values) -> tuple:
        """(values with means of the neighbours for NaN, how many)."""
        number, graph = int(np.isnan(values).sum()), self.adjacency
        for _ in range(len(values)):
            known = ~np.isnan(values)
            if known.all():
                break
            counts = graph @ known.astype(np.float64)
            fresh = ~known & (counts > 0.0)
            if not fresh.any():
                raise ValueError(f'{self.owner.label}: the mesh is too coarse to follow a vortex anywhere on the film: take '
                                 'smaller elements')
            values = np.where(fresh, (graph @ np.where(known, values, 0.0)) / np.maximum(counts, 1.0), values)
        return values, number

    def _warn(self, traps) -> None:
        super()._warn(traps)
        if self.flow.uniform or not self.loops.creases.any():
            return
        found = {}
        for number, trap in enumerate(traps, 1):
            for name, place in (('minimum', trap.place), ('pass', trap.outlet)):
                away = self.loops.distance_to(place, self.loops.creases)
                if away < BESIDE * float(self.sizes[self.loops.locate(place)[1]]):
                    found.setdefault(number, []).append(f'{name} {away:.2g} m')
        if found:
            unsure = UNSURE * self.unit * float(self.flow.mass_field.max())
            self.warnings.append(
                'too near to a sharp edge of the solid for this mesh: '
                + ', '.join(f"trap {number} ({', '.join(own)} from it)" for number, own in found.items())
                + f'. Within {BESIDE:g} elements of such an edge, where the film gets thin, the energy of a vortex is off by up '
                f'to about {unsure:.2g} J, and the depth and the times held with it. From there on it is right to 2 to 3 % of '
                'what it falls by towards the edge. Smaller elements beside the edge, or the rounding of the edge drawn, help')

    # ---- names ----
    def _aside(self, values, basins) -> dict:
        points = np.zeros(self.space.n_dofs, dtype=bool)
        bends = np.flatnonzero(self.loops.creases)
        points[self.loops.edges[bends].ravel()] = True
        points[self.edges.middles(bends)] = True
        found = {label: SHARP_EDGE for label in range(basins.n_edges, len(basins.parent)) if points[basins.point[label]]}
        if found:
            self.notes.append(f'the sharp edges of the solid hold vortices too: that is not in this table (way_out {SHARP_EDGE}: '
                              'into them), a vortex_motion holds vortices there')
        return found

    def _edge_name(self, loop) -> str:
        return f'edge {loop + 1}'

    @staticmethod
    def _text(point) -> str:
        return place_of(point)
