"""OutlineVortices: single vortices, currents and spread vortices of a film on an outline (axisymmetric film type);
their motion over the round body and the rings that hold them (OutlineTraps)."""
# What the waves feel is the flow averaged around the axis (vortex_flow.RingFlow). For a wave of one azimuthal order m
# that is all of a single vortex to first order: its flow couples the waves +m and -m only through its part of order 2
# m, and that coupling is zero in the order of the splitting (the part of order 0 gives +-m opposite shifts; checked
# against single vortices of the 3D type, 2e-3). So a vortex at a place splits a pair as a ring of vortices there does.
# Energy, speed and motion need the whole flow: vortex_outline.RoundFilm on the film at rest, for each film part by
# itself. Of vortices spread around the axis only the mean flow is known, so they do not go with single ones.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import K_B
from .filling import FACET_TURN
from .laws import CIRCULATION_QUANTUM
from .space_curve import drawn_bends
from .vortex_flow import AXIS_REACH, RingFlow
from .vortex_light import SHARE_COLUMNS, LightShares, film_mass, film_temperature, is_warmed, return_flow_texts
from .vortex_outline import LONGEST, RoundFilm
from .vortex_outline_motion import RoundHistory, RoundMotion, RoundVortices
from .vortex_start import SAME_FILM, free_note, round_start
from .vortices import CORE_RADIUS, MIN_EDGE_CORES, FilmVortices

NOT_WITH_SPREAD = ('of spread_vortices only the mean flow around the axis is known, so nobody can say how they move '
                   "the single ones of a 'vortex' feature. For the waves both do the same: use spread_vortices alone "
                   'for those, or place every vortex by a vortex feature')
ONLY_RADII = ('of the vortices of an earlier run a round body knows the radius only, spread around the axis: nobody '
              "can say how they move. Remove one of the two, or place every vortex by a 'vortex' feature with its "
              "angle")
NOT_IN_CORNERS = ('corner_helium carries flow along inner corners, which the energy and the motion of single vortices '
                  'do not know: leave corner_helium out, or use spread_vortices for the waves alone')
NOT_IN_VOLUMES = ('the flow of single vortices through filled volumes is not modelled: leave the holes empty')
NOT_AROUND_A_POLE = ('a persistent_current on a film that reaches the axis is a vortex that sits there, and next to '
                     "others it would move. Give a 'vortex' feature a place on the axis (x = 0) instead, for a body "
                     'coated all round one of each sense at its two ends')
OFF_OUTLINE = 1e-3             # x the length of the outline: a place this close to it lies on it
SAME_HEIGHT = 1e-6             # x the size of the body: ends of film elements that lie on one level face
THIN = 3e-9                    # [m] a film thinner than this at a vortex: about eight atomic layers
LONG_ELEMENT = 10.0            # x the film thickness at a sharp rim: elements beyond it bring a warning
ENERGY_SHARES = ('energy_by_pull', 'energy_by_heat')       # of `profile` on a film that heat warms


@dataclass(frozen=True, eq=False)
class _Single:
    """A vortex as placed: feature, quanta, angle [rad], film part (0-based), distance s [m] along the outline of it,
    place (r, z) [m] on it."""
    feature: str
    quanta: int
    angle: float
    part: int
    arc: float
    place: np.ndarray


class OutlineVortices(FilmVortices):
    """FilmVortices of an AxisymmetricFilmPhysics. add_singles: vortices at places (n, 2) of the drawing on the outline
    and angles (n,) [rad]; everything else as in the base class, whose rings they join."""

    def __init__(self, solver):
        super().__init__(solver)
        self._given, self.singles = [], {}     # (feature, places, angles, quanta); {number of its ring: _Single}
        self._ring_flow = None                             # `rings`, also while the vortices are placed
        self._films = None                                 # (static profile, {part: RoundFilm})
        self._light_shares = None                          # (static profile, LightShares)
        self.start_rows = []                               # rows of the table of earlier_vortices

    def add_singles(self, name, places, angles, quanta) -> None:
        self._given.append((name, np.asarray(places, dtype=np.float64).reshape(-1, 2),
                            np.asarray(angles, dtype=np.float64), int(quanta)))

    # ---- places ----
    def _place(self) -> None:
        if self.rings is not None:
            return
        rings = self._ring_flow = RingFlow(self.solver.static_space, self.label)
        if self._start is not None:
            self._lay_start(rings)
        for name, _, radii, part in self._rings:
            try:
                if radii is None:
                    rings.add_current(part)
                else:
                    rings.add_vortices(*radii, part)
            except ValueError as error:
                raise ValueError(f"{error} (feature '{name}')") from error
        for name, places, angles, quanta in self._given:
            for place, angle in zip(places, angles):
                self._add_single(rings, name, place, float(angle), quanta)
        self._refuse_neighbours()
        rings.require_balance([quanta for _, quanta, _, _ in self._rings])
        if self._start is not None:
            self._check_start(rings)
        self.rings = rings

    # ---- an earlier run on a flat film ----
    def _level_face(self, rings, what) -> tuple:
        """(film elements, inner, outer radius [m], height [m]) of the level face that looks up at face_height (None:
        the highest)."""
        space = rings.space
        ends, size = space.dof_points[space.element_dofs[:, :2]], float(np.ptp(space.dof_points, axis=0).max())
        heights = ends[:, :, 1].mean(axis=1)
        level = (np.ptp(ends[:, :, 1], axis=1) < SAME_HEIGHT * size) & (space.normals[..., 1].mean(axis=1) > 0.0)
        if not level.any():
            raise ValueError(f'{what}: no level face of this body carries film on top: the vortices of a flat film '
                             "have no place here. Give them by 'spread_vortices' features")
        wanted = self._where.get('face_height')
        found = np.flatnonzero(level & (np.abs(heights - (heights[level].max() if wanted is None else wanted))
                                        < SAME_HEIGHT * size))
        if not len(found):
            raise ValueError(f'{what}: no level face that looks up carries film at the height {wanted:.6g} m; there '
                             f"are some at {', '.join(f'{z:.6g}' for z in np.unique(heights[level].round(12)))} m")
        radii = ends[found, :, 0] - self._axis
        inner, outer = max(float(radii.min()), 0.0), float(radii.max())
        covered = np.abs(np.diff(radii, axis=1)).sum()
        if covered < (1.0 - SAME_HEIGHT) * (outer - inner) or len(np.unique(rings.part[found])) > 1:
            raise ValueError(f'{what}: the film at the height {heights[found[0]]:.6g} m is several rings between r = '
                             f'{inner:.6g} and {outer:.6g} m: a flat film is one. Give the vortices by '
                             "'spread_vortices' features")
        return found, inner, outer, float(heights[found[0]])

    def _lay_start(self, rings) -> None:
        """The vortices of an earlier flat film as rings, its current around a hole as that of the film part."""
        name, start = self._start
        what = f"{self.label}: '{name}'"
        if self._given or any(own[0] != name for own in self._rings):
            raise ValueError(f'{what} brings the vortices and currents of an earlier run, another feature places some '
                             'too, which may be the same ones: keep one of the two')
        flat = round_start(start, self._where.get('axis_position'), what)
        face, inner, outer, height = self._level_face(rings, what)
        source = f"the film of '{start.state['title']}'"
        if max(abs(flat.outer - outer), abs(flat.inner - inner)) > SAME_FILM * outer:
            raise ValueError(f'{what}: {source} reaches from r = {flat.inner:.6g} to {flat.outer:.6g} m, the face at '
                             f'the height {height:.6g} m from {inner:.6g} to {outer:.6g} m: give both the same size, '
                             'or name the face that is meant by face_height')
        part, total = int(rings.part[face[0]]), int(start.quanta.sum())
        starts, stops = rings._poles(part)
        for radius, number in zip(flat.radii.tolist(), start.numbers):
            if not inner <= radius <= outer:
                raise ValueError(f'{what}: vortex {number} of {source}, {radius:.6g} m from the axis, lies outside the '
                                 f'face, r = {inner:.6g} .. {outer:.6g} m: give both models the same size')
            if rings._on_top(radius, part) not in face:
                raise ValueError(f'{what}: another face lies above the one at the height {height:.6g} m at r = '
                                 f'{radius:.6g} m, where vortex {number} shall sit: use superfluid_film_3d')
        if rings._chains[part].closed and len(flat.radii):
            raise ValueError(f'{what}: this film closes on itself around the ring: rings of vortices on it are not '
                             'known here, use superfluid_film_3d')
        around = f'{flat.hole_quanta:+d} quanta around the hole in the middle of {source}'
        if stops and flat.hole_quanta:
            raise ValueError(f'{what}: {around} have nothing to run around here, the film covers the axis on top. '
                             'Leave the post free (uncoated_solid), as on the flat film')
        if starts and total + flat.hole_quanta:
            raise ValueError(f'{what}: {total + flat.hole_quanta:+d} quanta run along the outer edge of {source}. '
                             'Here the film goes on around the rim and closes below, where they have nothing to run '
                             'around. Let it end at a post below (uncoated_solid), or at a face that is not coated')
        laid = [(name, int(quanta), (radius, radius), part + 1)
                for radius, quanta in zip(flat.radii.tolist(), start.quanta)]
        if flat.hole_quanta and not starts:                  # with a pole below the vortices leave it by themselves
            laid.append((name, flat.hole_quanta, None, part + 1))
        self._rings, self._start_face, self._laid = laid, face, (flat, inner)
        self.start_rows = [
            ('vortex', index + 1, start.numbers[index], radius, height, int(start.quanta[index]), row['held'], row['x'],
             row['y'])
            for index, (radius, row) in enumerate(zip(flat.radii.tolist(), start.state['vortices']))]
        if flat.hole_quanta:
            line = next(line for line in start.state['edges'] if line['kind'] == 'hole')
            self.start_rows.append(('current', len(laid) if not starts else None, line['number'], None, None,
                                    flat.hole_quanta, '', line['x'], line['y']))
        notes = [f'axis at ({flat.axis[0]:.6g}, {flat.axis[1]:.6g}) m of the flat drawing, face at the height '
                 f'{height:.6g} m']
        if len(flat.radii):
            notes.append('each vortex is spread around the axis at its radius: its angle (earlier_x, earlier_y) is not '
                         'used. The splitting of a wave of one azimuthal order does not depend on it in first order; '
                         'energies and speeds of the single vortices do')
        if total + flat.hole_quanta and rings.order[face].min() > 0 and not rings._chains[part].closed:
            notes.append(f'{total + flat.hole_quanta:+d} quanta run on over the rim and the underside to the end of '
                         'the film, which the flat film did not have')
        self.start_notes = [*notes, *free_note(start)]

    def _check_start(self, rings) -> None:
        """The flow at every radius of the face is that of the flat film: its hole and the vortices inside."""
        (flat, _), (_, start) = self._laid, self._start
        found = rings.circulation([quanta for _, quanta, _, _ in self._rings])[self._start_face] / CIRCULATION_QUANTUM
        radius = rings.space.radius[self._start_face]
        ends = np.stack([radius.min(axis=1), radius.max(axis=1)], axis=1)          # between quadrature points
        inside = flat.radii < ends[:, :1]
        reach = np.ptp(rings.space.dof_points[rings.space.element_dofs[self._start_face, :2], 0], axis=1)
        middle = ends.mean(axis=1)
        clear = ~(np.abs(flat.radii - middle[:, None]) <= 0.5 * reach[:, None] * (1.0 + 1e-9)).any(axis=1)
        wanted = flat.hole_quanta + inside @ start.quanta
        miss = np.abs(found - wanted[:, None])[clear].max(initial=0.0)
        if miss > 1e-6:
            raise RuntimeError(f'{self.label}: the vortices laid on the round film turn it by {miss:.3g} quanta '
                               'otherwise than on the flat one')

    def _add_single(self, rings, name, place, angle, quanta) -> None:
        """Project a place onto the outline and add its mean flow as a source of the rings."""
        space, axis = rings.space, self._axis
        ends = space.dof_points[space.element_dofs[:, :2]]
        start = np.where(space.forward[:, None], ends[:, 0], ends[:, 1])
        along = np.where(space.forward[:, None], ends[:, 1], ends[:, 0]) - start
        share = np.clip(((place - start) * along).sum(axis=1) / (along ** 2).sum(axis=1), 0.0, 1.0)
        away = np.linalg.norm(place - start - share[:, None] * along, axis=1)
        element = int(np.argmin(away))
        length = float(space.edge_lengths.sum())
        if away[element] > OFF_OUTLINE * length:
            r, z = start[element] + share[element] * along[element]
            raise ValueError(f"{self.label}: ({place[0]:.6g}, {place[1]:.6g}) m of vortex '{name}' does not lie on the "
                             f'film ({away[element]:.3g} m away, nearest: ({r:.6g}, {z:.6g}) m): x is the distance '
                             'from the axis, y the height; give a point of the drawn outline that carries film')
        part, order = int(rings.part[element]), rings.order
        chain = rings._chains[part]
        if chain.closed:
            raise ValueError(f"{self.label}: vortex '{name}' lies on a film part that closes on itself around the "
                             'ring: it would need a partner of the opposite sense, and its energy is not known here. '
                             'Use superfluid_film_3d')
        own, here = rings.part == part, float(share[element])
        pattern = np.where(own & (order < order[element]), 1.0, 0.0)[:, None] * np.ones(space.weights.shape)
        pattern[element] = here                              # exact on average, as for a narrow ring
        starts, stops = rings._poles(part)
        if starts:
            pattern[own] -= 1.0
        lengths = space.edge_lengths[chain.elements]
        arc = float(lengths[:order[element]].sum() + here * lengths[order[element]])
        spot = start[element] + here * along[element]
        radius = max(float(spot[0]) - axis, 0.0)
        self.singles[len(self._rings)] = _Single(name, quanta, angle, part, arc, spot)
        self._rings.append((name, quanta, (radius, radius), part + 1))
        rings.patterns.append(pattern)
        rings.radii.append(radius)
        rings._returning.append(part if starts and stops else -1)

    @property
    def _axis(self) -> float:
        space = self.solver.static_space
        return float(np.mean(space.points[..., 0] - space.radius))

    def _refuse_neighbours(self) -> None:
        """What single vortices do not go with, and two at one place."""
        if self.singles and any(radii is not None and index not in self.singles
                                for index, (_, _, radii, _) in enumerate(self._rings)):
            raise ValueError(f'{self.label}: {NOT_WITH_SPREAD}')
        for part in {single.part for single in self.singles.values()}:
            self.current(part)
            total = sum(single.quanta for single in self.singles.values() if single.part == part)
            if total and all(self._ring_flow._poles(part)):
                raise ValueError(f'{self.label}: the film covers the whole body and has no edge, so the quanta of its '
                                 f'vortices must add up to 0, not {total:+d}: give a vortex feature of the opposite '
                                 'sense its place, or let the film end at a post (uncoated_solid) or at a face that is '
                                 'not coated')
        found = list(self.singles.items())
        for place, (first, one) in enumerate(found):
            for second, two in found[:place]:
                r, s = one.place[0] - self._axis, two.place[0] - self._axis
                apart = math.sqrt(max(r * r + s * s - 2.0 * r * s * math.cos(one.angle - two.angle), 0.0)
                                  + (one.place[1] - two.place[1]) ** 2)
                if one.part == two.part and apart < MIN_EDGE_CORES * CORE_RADIUS:
                    raise ValueError(f'{self.label}: vortices {second + 1} and {first + 1} lie {apart:.3g} m apart, '
                                     'within a few core radii: their flow cannot be told apart. Give them different '
                                     'angles or places, or place one vortex with the sum of their quantum numbers')

    # ---- the whole flow ----
    def film(self, part) -> RoundFilm:
        """RoundFilm of film part `part` (0-based) at rest without the pressure of the flow."""
        self._require_flow()
        solver, profile = self.solver, self.solver._profile
        if solver.corner_turn is not None and solver.corners is not None:
            raise ValueError(f'{solver.label}: {NOT_IN_CORNERS}')
        if solver.filled is not None:
            raise ValueError(f'{solver.label}: {NOT_IN_VOLUMES}')
        if self._films is None or self._films[0] is not profile:
            self._films = profile, {}
        if part not in self._films[1]:
            if not 0 <= part < self.solver.static_space.n_components:
                raise ValueError(f'{self.label}: film part {part + 1} does not exist (there are '
                                 f'{self.solver.static_space.n_components})')
            self._films[1][part] = self._round_film(part, self._rest_thickness, film_mass(solver, self._rest_thickness))
        return self._films[1][part]

    def _round_film(self, part, thickness, mass) -> RoundFilm:
        return RoundFilm(self.solver.static_space, self.rings._chains[part], mass, thickness, self._axis, self.label)

    def light_shares(self) -> LightShares | None:
        """What pull and heat of light do to the film; None on a film that no heat warms."""
        self._require_flow()
        profile = self.solver._profile
        if not is_warmed(self.solver):
            return None
        if self._light_shares is None or self._light_shares[0] is not profile:
            self._light_shares = profile, LightShares(self.solver, self._rest_thickness)
        return self._light_shares[1]

    def heat_notes(self) -> list:
        """What the heat does to the energy of a vortex; [] on a film that none warms."""
        shares = self.light_shares()
        return [] if shares is None else [shares.note(self.solver)]

    def energies_by(self, part, u, core_radius, sense) -> tuple:
        """((k,) [J] by the pull, by the heat of light) of the energy of one vortex at places u of film part `part`."""
        def energy(film):
            return self._round_film(part, *film).alone(u, core_radius, self.current(part), sense)[0]
        shares = self.light_shares()
        return shares.of(energy((shares.thickness, shares.mass)), energy)

    def current(self, part) -> int:
        """Quanta of the persistent currents through a film part (0-based) around its posts."""
        quanta = sum(quanta for _, quanta, radii, own in self._rings if radii is None and own == part + 1)
        if quanta and any(self._ring_flow._poles(part)):
            raise ValueError(f'{self.label}: {NOT_AROUND_A_POLE}')
        return quanta

    def round_vortices(self, part) -> RoundVortices:
        """The single vortices of a film part as placed, numbered as in the vortex_table."""
        film = self.film(part)
        own = [(index, single) for index, single in self.singles.items() if single.part == part]
        return RoundVortices(film, [film.at_arc(single.arc) for _, single in own], [single.angle for _, single in own],
                             [single.quanta for _, single in own], [index + 1 for index, _ in own], self.current(part))

    # ---- results ----
    def single_flows(self):
        for (kind, number, x, y, quanta), velocity in super().single_flows():
            single = self.singles.get(number - 1)
            yield ((kind, number, x, y, quanta) if single is None else
                   ('vortex', number, *map(float, single.place), quanta)), velocity

    def rows(self, core_radius) -> list:
        """As in the base class; with single vortices each row also has the angle [deg] and the speed around the
        axis."""
        rows = super().rows(core_radius)
        if not self.singles:
            return rows
        rows = [(*row, None, None) for row in rows]
        for part in sorted({single.part for single in self.singles.values()}):
            film, vortices = self.film(part), self.round_vortices(part)
            speeds = film.state(vortices.u, vortices.angle, vortices.quanta, core_radius,
                                vortices.current).flow(vortices.quanta)
            s = film.arc(vortices.u)
            for number, own, speed in zip(vortices.numbers, s, speeds):
                single, crease = self.singles[int(number) - 1], film.crease_at(film.at_arc(float(own)))
                away = min([float(own)] * (not film.poles[0]) + [film.length - float(own)] * (not film.poles[1]),
                           default=None)
                if crease is not None:                                              # it has two values there
                    across = around = None
                else:
                    tangent = self._tangent(film, float(own))
                    across, around = [float(speed[0]) * float(value) for value in tangent], float(speed[1])
                rows[int(number) - 1] = ('vortex', int(number), *map(float, single.place), single.quanta,
                                         *(across or (None, None)), away, math.degrees(single.angle), around)
        return rows

    @staticmethod
    def _tangent(film, arc) -> np.ndarray:
        step = 1e-4 * film.length
        low, high = film.at_arc(max(arc - step, 0.0)), film.at_arc(min(arc + step, film.length))
        (r0, z0), (r1, z1) = film.points(np.array(low)), film.points(np.array(high))
        way = np.array([r1 - r0, z1 - z0], dtype=np.float64)
        return way / max(float(np.linalg.norm(way)), 1e-300)

    @property
    def extra_columns(self) -> tuple:
        """Columns that `rows` adds at the end."""
        return (('angle', 'deg'), ('velocity_around', 'm/s')) if self.singles else ()

    def totals(self, core_radius) -> dict:
        """As in the base class; the energy of single vortices is that of their whole flow."""
        result = super().totals(core_radius)
        if not self.singles:
            return result
        energy = 0.0
        for part in sorted(self.rings._chains):
            vortices = self.round_vortices(part) if any(own.part == part for own in self.singles.values()) else None
            if vortices is None:
                quanta = np.array([own if ring == part + 1 else 0 for _, own, _, ring in self._rings])
                energy += self.rings.energy(self.rings.circulation(quanta), self.mass_at_quadrature, core_radius)
            else:
                energy += vortices.film.state(vortices.u, vortices.angle, vortices.quanta, core_radius,
                                              vortices.current).energy
        return {**result, 'kinetic_energy': float(energy)}

    # ---- motion ----
    def trajectories(self, duration, samples) -> RoundHistory:
        """RoundHistory of the single vortices over duration [s] on the film at rest."""
        self._require_flow()
        motion, movers = self.motion, []
        times = np.linspace(0.0, float(duration), int(samples) + 1)
        for part in self._moving_parts():
            film, vortices = self.film(part), self.round_vortices(part)
            heat = self.heat(film)
            rings = {sense: film.rings(motion.core_radius, heat, vortices.current, sense) if not all(film.poles) else []
                     for sense in (1, -1)}
            mover = RoundMotion(film, motion.friction, motion.transverse, motion.core_radius, motion.capture, rings,
                                self.label)
            mover.run(vortices, times)
            movers.append((mover, vortices))
        return RoundHistory(times, max(self.singles) + 1, movers)

    def _moving_parts(self) -> list:
        return sorted({single.part for single in self.singles.values()})

    def motion_notes(self) -> list:
        return list(dict.fromkeys(text for part in self._moving_parts() for text in self.thin_notes(part)))

    def motion_warnings(self) -> list:
        return list(dict.fromkeys(text for part in self._moving_parts() for text in self.mesh_warnings(part)))

    def heat(self, film):
        """f(u) -> k_B T [J] of the film there."""
        temperature = film_temperature(self.solver)[film.chain.dofs]
        return lambda u: K_B * float(np.interp(float(film.arc(np.array(u))), film.chain.arc_length, temperature))

    # ---- along the outline ----
    def profile(self, part, core_radius, sense) -> dict:
        """Energy of one vortex and its speed against the distance along film part `part` (0-based): columns distance,
        energy [J], velocity_around [m/s], circling_frequency [Hz], thickness, x, y [m], on a warmed film also
        ENERGY_SHARES [J]; energy less that of the currents alone."""
        film = self.film(part)
        line = film.curve(core_radius, self.current(part), sense)
        knots = np.searchsorted(film.u, line['u'])
        reach = 1e-9 * film.length
        nodes = np.abs(line['s'][:, None] - film.chain.arc_length).min(axis=1) < reach     # points of the film
        first = np.diff(line['u'], prepend=-1.0) > 0.0                                    # one of a crease
        kept = nodes & first
        for pole, end in zip(film.poles, (0, -1)):
            if pole:
                kept[end] = True
        places = line['u'][kept]
        line = {name: values[kept] for name, values in line.items() if name not in ('u', 'cell')}
        speed = sense * line['slope'] / (CIRCULATION_QUANTUM * line['mass'])
        crease = np.isin(knots[kept], film.crease_knots)
        speed[crease] = 0.0                                                          # held there it does not circle
        shares = {}
        if is_warmed(self.solver):
            shares = dict(zip(ENERGY_SHARES, self.energies_by(part, places, core_radius, sense)))
        r = np.where(line['r'] > AXIS_REACH * line['r'].max(), line['r'], np.inf)
        return {'distance': line['s'], 'energy': line['energy'], 'velocity_around': speed,
                'circling_frequency': speed / (2.0 * math.pi * r), 'thickness': line['thickness'],
                'x': line['r'] + self._axis, 'y': line['z'], **shares}

    def thin_notes(self, part) -> list:
        """What a number near the sharp rims of a film part is worth; none without a sharp convex bend."""
        film = self.film(part)
        convex = film.crease_knots[film.bends > 0.0]
        if not len(convex):
            return []
        thin = min(float(film.thickness(film.u[knot])) for knot in convex)
        text = (f'An estimate: at the sharp rims the film is {1e9 * thin:.2g} nm thin, and a vortex there has the '
                'energy of thin film theory, with the core and the superfluid fraction of thicker films. A real rim is '
                'rounded: a radius of 20 nm takes about 5 % off the depth of the trap and half off its escape_speed, a '
                'wider one more of both. Draw your rounding')
        return [text] if thin < THIN else []

    def mesh_warnings(self, part) -> list:
        """Elements at a sharp rim that are too long for the film there."""
        film, space = self.film(part), self.solver.static_space
        lengths = space.edge_lengths[film.chain.elements]
        per = (len(film.chain.dofs) - 1) // len(lengths)
        worst = 0.0
        for index, turn in zip(film.creases_at, film.bends):
            if turn > 0.0:
                element = index // per
                worst = max(worst, float(lengths[[element - 1, element]].max()) / float(
                    self._rest_thickness[film.chain.dofs[index]]))
        if worst <= LONG_ELEMENT:
            return []
        return [f'the elements at a sharp rim are {worst:.2g} times as long as the film there is thick: the film '
                'beside it comes out wavy, which can make traps that do not exist, and the escape_speed of the rim too '
                f'low. Refine the mesh at the rim to at most {LONG_ELEMENT:g} times']


class OutlineTraps:
    """The rings of a round film that hold a single vortex (`solver.vortex_traps` of an outline). friction,
    transverse_friction None: those of its vortex_motion."""

    def __init__(self, solver, name, vortices, *, core_radius, friction=None, transverse_friction=None):
        if solver.vortex_traps is not None:
            raise ValueError(f"{solver.label}: '{name}' and '{solver.vortex_traps.name}' are both a trap_table: one "
                             "per film")
        self.solver, self.name, self.vortices, self.core = solver, name, vortices, float(core_radius)
        self._friction, self._transverse, self._found = friction, transverse_friction, None
        solver.vortex_traps = self

    def friction(self) -> tuple:
        """(a or None when nobody gives it, a')."""
        motion = self.vortices.motion
        first = self._friction if self._friction is not None or motion is None else motion.friction
        second = self._transverse if self._transverse is not None or motion is None else motion.transverse
        return first, 0.0 if second is None else second

    def rings(self) -> list:
        """[(part, sense (0: both alike), RoundFilm, [Ring])]."""
        vortices, profile = self.vortices, self.solver.profile
        if self._found is None or self._found[0] is not profile:
            vortices._require_flow()
            found = []
            for part, chain in sorted(vortices.rings._chains.items()):
                if chain.closed:
                    continue
                film, current = vortices.film(part), vortices.current(part)
                for sense in (1, -1) if current else (0,):
                    found.append((part, sense, film,
                                  film.rings(self.core, vortices.heat(film), current, sense or 1)))
            self._found = profile, found
        return self._found[1]

    @property
    def deepest(self) -> float:
        """[J] depth of the deepest trap that has a way out, 0 without one."""
        return max((ring.barrier for *_, found in self.rings() for ring in found if ring.exits), default=0.0)

    @property
    def extra_columns(self) -> tuple:
        """Columns that `table` adds at the end."""
        return SHARE_COLUMNS if is_warmed(self.solver) else ()

    def _depth_by(self, part, ring, sense) -> list:
        """[J] of the depth of a ring by the pull and by the heat of light."""
        if not ring.exits:
            return [None, None]
        return [float(own[1] - own[0]) for own in self.vortices.energies_by(
            part, np.array([ring.u, ring.pass_u]), self.core, sense)]

    def table(self) -> tuple:
        """(rows of COLUMNS, the columns of the outline and `extra_columns`, notes, warnings)."""
        friction, transverse = self.friction()
        rows, notes, warnings, bends = [], [], [], drawn_bends(self.solver.static_space, FACET_TURN)
        warmed = is_warmed(self.solver)
        for part, sense, film, found in self.rings():
            current, heat_at = self.vortices.current(part), self.vortices.heat(film)
            if found:
                notes += [text for text in self.vortices.thin_notes(part) if text not in notes]
                warnings += [text for text in self.vortices.mesh_warnings(part) if text not in warnings]
            for number, ring in enumerate(found, start=1):
                depth = float(ring.barrier) if ring.exits else None
                heat = heat_at(ring.u)
                regime, held, orbit = ring.regime(heat, friction), None, None
                if not ring.exits:
                    regime = 'no_way_out'
                elif not regime:
                    log = film.escape_time(ring, heat, friction, self.core, current, sense or 1)
                    regime, held = ('practically_for_ever', None) if log > LONGEST else ('ring', math.exp(log))
                if ring.point:
                    orbit = (1.0 - transverse) * ring.curvature / (CIRCULATION_QUANTUM * ring.mass) / (2.0 * math.pi)
                x, y = ring.radius + self.vortices._axis, ring.height
                kind, own = ring.way_out.split() if ring.exits else ('', 0)                 # edges as in hole_quanta_k
                way_out = f'{kind} {2 * part + int(own)}' if kind == 'edge' else ring.way_out
                way = ((depth, None if heat == 0.0 else depth / heat, way_out,
                        ring.pass_radius + self.vortices._axis, ring.pass_height) if ring.exits else (None,) * 5)
                rows.append([number, {0: 'either', 1: 'counter_clockwise', -1: 'clockwise'}[sense], x, y,
                             ring.thickness,
                             heat / K_B, *way, orbit,
                             ring.steepest / (CIRCULATION_QUANTUM * ring.mass) if ring.exits else None,
                             ring.settling_time(friction) if ring.exits or ring.turn is None else None, None,
                             held, held, regime,
                             'point' if ring.point else 'ring', None if ring.point else ring.radius,
                             part + 1, ring.arc, self._edge_radius(ring, film, bends),
                             *(self._depth_by(part, ring, sense or 1) if warmed else ())])
        if not rows:
            notes.append('the film holds no trap: nowhere does the energy of a vortex have a minimum along the outline')
        if rows and friction is None:
            notes.append('no times: nobody gives the mutual friction (friction here or in a vortex_motion)')
        if warmed:
            axis = self.vortices._axis
            told = return_flow_texts(self.solver, [
                ((ring.radius + axis, ring.height), (ring.pass_radius + axis, ring.pass_height),
                 ring.steepest / (CIRCULATION_QUANTUM * ring.mass)) if ring.exits else (None, None, math.inf)
                for *_, found in self.rings() for ring in found])
            notes += [*self.vortices.heat_notes(), *told[0]]
            warnings += told[1]
        if any(all(film.poles) for _, _, film, _ in self.rings()):
            notes.append('The film covers the whole body: one vortex alone has its return flow spread evenly over it')
        return rows, notes, warnings

    @staticmethod
    def _edge_radius(ring, film, bends) -> float | None:
        """[m] of the drawn rounding at the ring: 0 a sharp edge, None where the outline is flat or hollow."""
        if ring.turn is not None:
            return 0.0 if ring.turn > 0.0 else None
        chain, space = film.chain, film.space
        ends = np.cumsum(space.edge_lengths[chain.elements])
        element = chain.elements[min(int(np.searchsorted(ends, ring.arc)), len(ends) - 1)]
        bend = float(space.curvatures[element, :, 0].mean()) + float(bends[element])
        return -1.0 / bend if bend < 0.0 else None
