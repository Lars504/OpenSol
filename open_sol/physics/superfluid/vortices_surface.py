"""SurfaceVortices: the vortices and persistent currents of a superfluid film on a 3D solid: where they sit, their
flow (vortex_flow_surface) and what it does to the waves (vortices.FilmVortices). Host numpy."""
# Vortices stay where they are. A vortex of n > 0 quanta turns counter-clockwise seen from outside the solid at its place, a
# current of n > 0 seen from the + side of the axis (x, y or z) nearest to the normal of the line it runs along.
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
# Equal waves. A body of high symmetry has more than two waves of one frequency (2 l + 1 on a sphere); with some of them missing
# the flow between the others gives a wrong splitting. _modes_at_rest takes whole groups only.
import math
from dataclasses import replace

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .modes import solve_film_modes
from .surface_loops import SurfaceLoops, place_of
from .vortex_flow_surface import SurfaceFlow
from .vortices import AT_REST, CORE_RADIUS, EXTRA_MODES, MIN_EDGE_CORES, FilmVortices
from .wall_motion import surface_motion

LEAST_FLOW = 1e-3              # x the largest coupling by the flow: below it two waves are no pair
OFF_FILM = 0.25                # x the size of a film element: a vortex typed this far off the film still lies on it
EQUAL_MODES = 3e-3             # relative distance below which waves may belong together (degree 2 of a sphere, R / 6: 3e-4)
UNSURE, COARSE = 0.2, 3e-4     # x the drift, x its own flow at the distance of the next edge: errors of a drift above both warn
MODE_TRIES = 4                 # solves at rest, each for half as many modes again
_AXES = 'xyz'


class SurfaceVortices(FilmVortices):
    """Module header; solver: a SurfaceFilmPhysics."""

    no_place = (None, None, None)

    def __init__(self, solver):
        super().__init__(solver)
        self.loops = None

    def add_vortices(self, name, positions, quanta) -> None:
        self._points.append((name, np.asarray(positions, dtype=np.float64).reshape(-1, 3), np.asarray(quanta, dtype=np.int64)))

    def add_hole_currents_at(self, name, points, quanta) -> None:
        self._marked_holes.append((name, np.asarray(points, dtype=np.float64).reshape(-1, 3), [int(own) for own in quanta]))

    # ---- set-up on the finished film ----
    def _place(self) -> None:
        if self.loops is not None:
            return
        loops = SurfaceLoops(self.solver.static_space, self.label)
        self._place_vortices(loops)
        self._place_currents(loops)
        self.loops = loops

    def _place_vortices(self, loops) -> None:
        self.quanta = np.concatenate([np.empty(0, dtype=np.int64)] + [quanta for _, _, quanta in self._points])
        self._spots, places, self._edge_distances = [], [], []
        least = MIN_EDGE_CORES * CORE_RADIUS
        for name, points, _ in self._points:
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

    def _place_currents(self, loops) -> None:
        """Quanta of every edge line (film on the left) and of every loop around a handle."""
        lines, handles = {}, {}                                   # number -> (what, quanta); part -> [(what, quanta, section)]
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

    def unsure_speeds(self, core_radius) -> list:
        """Warnings on vortices whose drift the mesh leaves open."""
        speeds, errors = self.solution.vortex_velocities(core_radius)
        own = CIRCULATION_QUANTUM * np.abs(self.quanta) / (2.0 * math.pi * self.flow.reaches)
        unsure = np.flatnonzero((errors > UNSURE * np.linalg.norm(speeds, axis=1)) & (errors > COARSE * own))
        if not len(unsure):
            return []
        worst = unsure[np.argmax(errors[unsure])]
        return [f'the drift of {len(unsure)} vortex(es) is not resolved, e.g. of vortex {worst + 1}: '
                f'{np.linalg.norm(speeds[worst]):.2g} m/s with an error of about {errors[worst]:.2g} m/s '
                '(velocity_error). Refine the mesh of the surface around them']

    # ---- snapshots: nothing moves ----
    def solution_state(self) -> None:
        return None

    def restore_solution(self, state) -> None:
        pass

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
        list, whose equals may lie beyond it."""
        solver, wanted = self.solver, asked + EXTRA_MODES
        for _ in range(MODE_TRIES):
            found = solve_film_modes(rest, solver.target_frequency, wanted, eigen_solver=solver.eigen_solver,
                                     report=solver.search_report, what=AT_REST)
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
        return replace(found, modes=tuple(mode for mode, kept in zip(found.modes, whole) if kept), cut_multiplet=False)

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
    def _partner_coupling(turns, total, fraction) -> tuple:
        return total, LEAST_FLOW * float(np.abs(total).max())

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
