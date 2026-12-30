"""OutlineVortices: single vortices, currents and spread vortices of a film on an outline (axisymmetric film type);
their motion over the round body and the rings that hold them (OutlineTraps)."""
# What the waves feel is the flow averaged around the axis (vortex_flow.RingFlow). For a wave of one azimuthal order m
# that is all of a single vortex to first order: its flow couples the waves +m and -m only through its part of order 2
# m, and that coupling is zero in the order of the splitting (the part of order 0 gives +-m opposite shifts; checked
# against single vortices of the 3D type, 2e-3). So a vortex at a place splits a pair as a ring of vortices there does.
# Energy, speed and motion need the whole flow: vortex_outline.RoundFilm on the film at rest, for each film part by
# itself. Of vortices spread around the axis only the mean flow is known, so they do not go with single ones.
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import K_B
from .filling import FACET_TURN
from .laws import CIRCULATION_QUANTUM
from .space_curve import drawn_bends
from .vortex_dent import missing_on_outline
from .vortex_flow import AXIS_REACH, RingFlow
from .vortex_light import SHARE_COLUMNS, LightShares, film_mass, film_temperature, is_warmed, return_flow_texts
from .vortex_motion import quanta_at
from .vortex_outline import LONGEST, RoundFilm
from .vortex_outline_motion import RoundHistory, RoundMotion, RoundVortices
from .vortex_outline_pinning import RoundSites
from .vortex_pinning import FREE, Pinning
from .vortex_start import SAME_FILM, free_note, round_start
from .vortices import CORE_RADIUS, MIN_EDGE_CORES, FilmVortices, _Site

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
BENT_SITE = 0.05               # error of the distances in a site on a curved face from which it is told
ENERGY_SHARES = ('energy_by_pull', 'energy_by_heat')       # of `profile` on a film that heat warms


@dataclass(frozen=True, eq=False)
class _Single:
    """A vortex as placed: feature, quanta, angle [rad], film part (0-based), distance s [m] along the outline of it,
    place (r, z) [m] on it; site: index of the pinning site that holds it at the start, FREE without."""
    feature: str
    quanta: int
    angle: float
    part: int
    arc: float
    place: np.ndarray
    site: int = FREE


@dataclass(frozen=True, eq=False)
class _RoundSite(_Site):
    """A pinning site at `position` (x, y) of the drawing and an angle [rad]; film part and distance [m] along it are
    known once it is placed, `position` is then on the outline."""
    angle: float = 0.0
    part: int = -1
    arc: float = math.nan

    @property
    def text(self) -> str:
        return f'{super().text}, {math.degrees(self.angle):.6g} deg'


class OutlineVortices(FilmVortices):
    """FilmVortices of an AxisymmetricFilmPhysics. add_singles: vortices at places (n, 2) of the drawing on the outline
    and angles (n,) [rad]; everything else as in the base class, whose rings they join."""

    def __init__(self, solver):
        super().__init__(solver)
        self._given, self.singles = [], {}     # (feature, places, angles, quanta); {number of its ring: _Single}
        self._ring_flow = None                             # `rings`, also while the vortices are placed
        self._films = None                                 # (static profile, {part: RoundFilm})
        self._light_shares = None                          # (static profile, LightShares)
        self._round_sites = {}                             # {part: RoundSites} on the film at rest now
        self.start_rows = []                               # rows of the table of earlier_vortices

    def add_singles(self, name, places, angles, quanta) -> None:
        self._given.append((name, np.asarray(places, dtype=np.float64).reshape(-1, 2),
                            np.asarray(angles, dtype=np.float64), int(quanta)))

    def add_sites(self, name, places, angles, *, radius, strength, capture_radius=None, quanta=0) -> None:
        """Pinning sites at places as in add_singles; the rest as in add_pins."""
        reach = float(radius) if capture_radius is None else float(capture_radius)
        self._sites += [_RoundSite(name, place, float(radius), tuple(strength), reach, int(quanta), float(angle))
                        for place, angle in zip(np.asarray(places, dtype=np.float64).reshape(-1, 2), angles)]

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
                self._add_single(rings, f"vortex '{name}'", name, place, float(angle), quanta)
        for index, site in enumerate(self._sites):
            *_, part, arc, spot = self._on_outline(rings, f"pin_site '{site.feature}'", site.position)
            self._sites[index] = site = replace(site, part=part, arc=arc, position=spot)
            if site.quanta:
                self._add_single(rings, f"pin_site '{site.feature}'", site.feature, spot, site.angle, site.quanta, index)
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
        if self._given or any(own[0] != name for own in self._rings) or any(site.quanta for site in self._sites):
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

    def _on_outline(self, rings, what, place) -> tuple:
        """(element, share of its length, film part, distance [m] along that, point (2,) [m]) nearest to a place."""
        space = rings.space
        ends = space.dof_points[space.element_dofs[:, :2]]
        start = np.where(space.forward[:, None], ends[:, 0], ends[:, 1])
        along = np.where(space.forward[:, None], ends[:, 1], ends[:, 0]) - start
        share = np.clip(((place - start) * along).sum(axis=1) / (along ** 2).sum(axis=1), 0.0, 1.0)
        away = np.linalg.norm(place - start - share[:, None] * along, axis=1)
        element = int(np.argmin(away))
        length = float(space.edge_lengths.sum())
        if away[element] > OFF_OUTLINE * length:
            r, z = start[element] + share[element] * along[element]
            raise ValueError(f"{self.label}: ({place[0]:.6g}, {place[1]:.6g}) m of {what} does not lie on the "
                             f'film ({away[element]:.3g} m away, nearest: ({r:.6g}, {z:.6g}) m): x is the distance '
                             'from the axis, y the height; give a point of the drawn outline that carries film')
        part = int(rings.part[element])
        chain = rings._chains[part]
        if chain.closed:
            raise ValueError(f'{self.label}: {what} lies on a film part that closes on itself around the ring: a vortex '
                             'there would need a partner of the opposite sense, and its energy is not known here. '
                             'For vortices that stay where they are use superfluid_film_3d')
        lengths, here = space.edge_lengths[chain.elements], float(share[element])
        arc = float(lengths[:rings.order[element]].sum() + here * lengths[rings.order[element]])
        return element, here, part, arc, start[element] + here * along[element]

    def _add_single(self, rings, what, name, place, angle, quanta, site=FREE) -> None:
        """A vortex at a place (held by a site) and its mean flow as a source of the rings."""
        space, order = rings.space, rings.order
        element, here, part, arc, spot = self._on_outline(rings, what, place)
        own = rings.part == part
        pattern = np.where(own & (order < order[element]), 1.0, 0.0)[:, None] * np.ones(space.weights.shape)
        pattern[element] = here                              # exact on average, as for a narrow ring
        starts, stops = rings._poles(part)
        if starts:
            pattern[own] -= 1.0
        radius = max(float(spot[0]) - self._axis, 0.0)
        self.singles[len(self._rings)] = _Single(name, quanta, angle, part, arc, spot, site)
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
        for part in self._moving_parts():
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

    def _missing_square(self, space, velocity):
        """As in the base class, of the square of the mean flow around the axis: vortices off the axis dent the film by
        far more than that."""
        rings, quanta = self.rings, np.array([own for _, own, _, _ in self._rings])
        if not quanta.any():
            return 0.0
        singles = [own for own in self.singles.values() if own.quanta]
        circulation, spread = rings.circulation(quanta), []
        for index, (_, own, radii, part) in enumerate(self._rings):
            if index in self.singles or radii is None:
                continue
            filled = np.flatnonzero(np.ptp(rings.patterns[index], axis=1) > 0.0)
            if len(filled):
                spread.append((part - 1, own, None, filled))
                continue
            radius = 0.5 * sum(radii)
            element = rings._on_top(radius, part - 1)
            first, last = (float(ends[element]) for ends in rings._ends())
            chain, order = rings._chains[part - 1], rings.order[element]
            lengths = space.edge_lengths[chain.elements]
            arc = float(lengths[:order].sum() + (first - radius) / (first - last) * lengths[order])
            spread.append((part - 1, own, arc, None))
        cores, slower = self._axis_cores(quanta), 0.0
        resolved = np.minimum(cores, self._mesh_cores(np.arange(space.n_elements))[:, None])
        if (resolved < cores).any():                            # as in the base class
            whole = rings.velocity(circulation, resolved)
            slower, velocity, cores = (whole ** 2).sum(axis=-1) - (velocity ** 2).sum(axis=-1), whole, resolved
        return slower + missing_on_outline(
            rings, [(own.part, own.quanta, own.arc, own.angle) for own in singles], spread, circulation, velocity, cores,
            lambda element, own, on_axis=False: float(self._dent_cores(np.array([element]), np.array([own]), on_axis)[0]),
            lambda element: float(self._drawn(np.array([element]))[0]))

    # ---- the whole flow ----
    def film(self, part) -> RoundFilm:
        """RoundFilm of film part `part` (0-based) at rest without the pressure of the flow."""
        self._require_flow()
        solver, profile = self.solver, self.solver._profile
        self._refuse_volumes()
        if self._films is None or self._films[0] is not profile:
            self._films = profile, {}
        if part not in self._films[1]:
            if not 0 <= part < self.solver.static_space.n_components:
                raise ValueError(f'{self.label}: film part {part + 1} does not exist (there are '
                                 f'{self.solver.static_space.n_components})')
            self._films[1][part] = self._round_film(part, self._rest_thickness, film_mass(solver, self._rest_thickness))
        return self._films[1][part]

    def _refuse_volumes(self) -> None:
        if self.solver.corner_turn is not None and self.solver.corners is not None:
            raise ValueError(f'{self.label}: {NOT_IN_CORNERS}')
        if self.solver.filled is not None:
            raise ValueError(f'{self.label}: {NOT_IN_VOLUMES}')

    # ---- pins ----
    def _solve_rest(self, space) -> None:
        super()._solve_rest(space)
        if self._sites:
            self._set_pins()

    def _set_pins(self) -> None:
        """The sites on the film at rest as it is now."""
        self._refuse_volumes()
        rings, thickness, self._round_sites = self.rings, self._rest_thickness, {}
        mass = film_mass(self.solver, thickness)
        for part in sorted({site.part for site in self._sites}):
            film, own = self._round_film(part, thickness, mass), [
                index for index, site in enumerate(self._sites) if site.part == part]
            sites = [self._sites[index] for index in own]
            for site in sites:
                self._check_site(film, site)
            arcs = np.array([site.arc for site in sites])
            chain, u = rings._chains[part], np.array([film.at_arc(arc) for arc in arcs])
            ends = np.cumsum(rings.space.edge_lengths[chain.elements])
            elements = chain.elements[np.minimum(np.searchsorted(ends, arcs), len(ends) - 1)]
            depths = self._site_depths(sites, film.mass_at(u), film.thickness(u), self._speeds[elements].mean(axis=1))
            found = self._round_sites[part] = RoundSites(
                film, arcs, [site.angle for site in sites], [site.radius for site in sites], depths,
                [site.capture_radius for site in sites], [f'{index + 1} ({self._sites[index].feature})' for index in own],
                np.array(own) + 1)
            for site, error in zip(sites, found.distance_error(film)):
                if error > BENT_SITE:
                    self.solver.warn_once(f'bent {site.text}', (
                        f'{site.text}: the face bends so much within its radius ({site.radius:.3g} m) that distances '
                        f'in it, and with them its force, are off by about {100.0 * error:.2g} %. Make it smaller, or '
                        'move it to a flatter place'))
            self._warn_torn(film, found, part)

    def _check_site(self, film, site) -> None:
        """A site keeps its radius from the ends of the film and from sharp bends."""
        if site.radius <= self._pin_core:
            raise ValueError(f'{self.label}: {site.text} has a radius of {site.radius:.3g} m, not more than the vortex '
                             f'core ({self._pin_core:.3g} m): enlarge it')
        ends = [arc for arc, pole in zip((0.0, film.length), film.poles) if not pole]
        away = min((abs(site.arc - end) for end in ends), default=math.inf)
        if away < site.radius:
            raise ValueError(f'{self.label}: {site.text} reaches over the edge of the film ({away:.3g} m away, radius '
                             f'{site.radius:.3g} m): move it away from there or make it smaller')
        bends = np.abs(film.chain.arc_length[film.creases_at] - site.arc)
        if len(bends) and bends.min() < site.radius:
            raise ValueError(f'{self.label}: {site.text} reaches over a sharp bend of the outline ({bends.min():.3g} m '
                             f'away, radius {site.radius:.3g} m), where a distance on the film from one face to the '
                             'other is not well defined: draw the rounding of the edge, move the site onto one face, '
                             'or make it smaller. A sharp rim holds vortices without a site (trap_table)')

    def _warn_torn(self, film, sites, part) -> None:
        """Vortices that their site cannot hold in the flow of the others."""
        own = [(number + 1, single) for number, single in self.singles.items() if single.part == part]
        held = np.array([single.site != FREE for _, single in own], dtype=bool)
        if not held.any():
            return
        speeds, mass = self._speeds_past(film, part, self._pin_core)
        for (number, single), speed, own_mass in zip([one for one, there in zip(own, held) if there], speeds[held],
                                                     mass[held]):
            index = np.flatnonzero(sites.numbers == single.site + 1)
            limit = float(sites.critical_speed(index, np.array([single.quanta]), own_mass)[0])
            if speed > limit:
                self.solver.warn_once(f'pin {single.site}', (
                    f'{self._sites[single.site].text} cannot hold its vortex (number {number}): the flow passes it at '
                    f'{speed:.3g} m/s, its critical velocity is {limit:.3g} m/s. What is drawn is no state of rest, a '
                    'vortex_motion releases it at once'))

    def _speeds_past(self, film, part, core_radius) -> tuple:
        """((n,) speed [m/s] of the superflow, (n,) D [kg/m^2]) at the single vortices of a film part."""
        vortices = self._as_placed(film, part)
        state = film.state(vortices.u, vortices.angle, vortices.quanta, core_radius, vortices.current)
        return np.linalg.norm(state.flow(vortices.quanta), axis=1), state.mass

    def states(self) -> list:
        """'pinned' (by a site) or 'free' of every single vortex, else None, in the order of `rows`."""
        return [None if index not in self.singles else 'free' if self.singles[index].site == FREE else 'pinned'
                for index in range(len(self._rings))]

    def pin_rows(self, core_radius) -> list:
        """As in the base class for every site, then its angle [deg], distance along the film [m] and film part; the
        rings that hold vortices are in the trap_table."""
        self._require_flow()
        rows = {}
        for part, sites in self._round_sites.items():
            film, own = self.film(part), sites.numbers - 1
            holder = {single.site: number for number, single in self.singles.items() if single.site != FREE}
            taken = np.array([index in holder for index in own])
            quanta = np.array([self._sites[index].quanta or 1 for index in own], dtype=np.int64)
            speeds, mass, places = np.zeros(len(own)), film.mass_at(sites.u), np.arange(len(own))
            if taken.any():
                past = self._speeds_past(film, part, core_radius)[0]
                rank = {number: row for row, number in enumerate(
                    number for number, single in self.singles.items() if single.part == part)}
                speeds[taken] = [past[rank[holder[index]]] for index in own[taken]]
            limits, orbits = sites.critical_speed(places, quanta, mass), sites.orbit_rate(places, quanta, mass)
            offsets = np.linalg.norm(sites.rest_offset(places, quanta, mass, np.stack([speeds, 0.0 * speeds], axis=1)),
                                     axis=1)
            barriers, heat = sites.barrier(places, quanta, mass, speeds), self.heat(film)
            for k, index in enumerate(own):
                site, held, attracts, warm = self._sites[index], bool(taken[k]), sites.depths[k] > 0.0, heat(sites.u[k])

                def over_heat(energy, warm=warm):
                    return None if warm == 0.0 else float(energy) / warm
                rows[int(index)] = (
                    'site', int(index) + 1, site.feature, *map(float, site.position), site.radius,
                    float(sites.depths[k]), over_heat(sites.depths[k]), float(limits[k]) if attracts else None,
                    float(orbits[k]) / (2.0 * math.pi) if attracts else None, holder[index] + 1 if held else None,
                    int(quanta[k]) if held else 0, float(speeds[k]) if held else None,
                    float(speeds[k] / limits[k]) if held else None, float(offsets[k]) if held else None,
                    float(barriers[k]) if attracts else None, over_heat(barriers[k]) if attracts else None,
                    math.degrees(site.angle), site.arc, part + 1)
        return [rows[index] for index in sorted(rows)]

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
        return self._as_placed(self.film(part), part)

    def _as_placed(self, film, part) -> RoundVortices:
        own = [(index, single) for index, single in self.singles.items() if single.part == part]
        held = [FREE] * len(own)
        if part in self._round_sites:
            place = {int(number) - 1: k for k, number in enumerate(self._round_sites[part].numbers)}
            held = [place.get(single.site, FREE) for _, single in own]
        return RoundVortices(film, [film.at_arc(single.arc) for _, single in own], [single.angle for _, single in own],
                             [single.quanta for _, single in own], [index + 1 for index, _ in own], self.current(part),
                             held)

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
        motion, movers, count = self.motion, [], max(self.singles, default=-1) + 1
        times = np.linspace(0.0, float(duration), int(samples) + 1)
        for part in self._moving_parts():
            film, vortices = self.film(part), self.round_vortices(part)
            vortices.next_number = count + 1
            heat = self.heat(film)
            rings = {sense: film.rings(motion.core_radius, heat, vortices.current, sense) if not all(film.poles) else []
                     for sense in (1, -1)}
            pinning = None
            if self.has_pins:
                pinning = Pinning(self._round_sites.get(part), self._surface, capture=self._capture,
                                  temperature=self.solver.helium.temperature, seed=self._seed + part)
            mover = RoundMotion(film, motion.friction, motion.transverse, motion.core_radius, motion.capture, rings,
                                self.label, pinning, motion.release_velocity, motion.edge_nucleation, 2 * len(movers))
            mover.run(vortices, times)
            movers.append((mover, vortices))
            count = vortices.next_number - 1
        return RoundHistory(times, count, movers)

    def flow_energies(self, history, density, core) -> np.ndarray:
        """Of the film parts whose vortices move."""
        found, places = np.zeros(len(history.times)), history.places
        for index, part in enumerate(self._moving_parts()):
            film = self._round_film(part, self._rest_thickness, density)
            for k, time in enumerate(history.times):
                quanta = quanta_at(history, time)
                rows = np.flatnonzero(np.isfinite(places[k, :, 0]) & (quanta != 0) & (history.parts == index))
                total = int(quanta[rows].sum())
                first, last = history.edge_quanta[k, 2 * index:2 * index + 2]
                current = 0 if all(film.poles) else last + total if film.poles[0] else first - total
                found[k] += film.state([film.at_arc(arc) for arc in places[k, rows, 3]], np.radians(places[k, rows, 2]),
                                       quanta[rows], core, current).energy
        return found

    def read_at(self, field, places) -> np.ndarray:
        chains, points, found = self.rings._chains, self.solver.static_space.dof_points, []
        for x, y, _, arc in places:                            # a row does not name its film part: the one that is there
            there = [[np.interp(arc, chain.arc_length, values[chain.dofs]) for values in (points[:, 0], points[:, 1], field)]
                     for chain in chains.values()]
            found.append(min(there, key=lambda own: math.hypot(own[0] - x, own[1] - y))[2])
        return np.array(found)

    def resting_shift(self, response) -> float:
        solver, space = self.solver, self.solver.static_space
        rest = ~np.isin(space.component_of_dof[space.element_dofs[:, 0]], self._moving_parts())
        if not rest.any():
            return 0.0
        return -float(response @ space.load(solver.helium.density * self._flow_potential(space) * rest[:, None]))

    def _moving_parts(self) -> list:
        """Film parts (0-based) with vortices, or with a current whose post may release some."""
        parts = {single.part for single in self.singles.values()}
        if self.motion is not None and self.motion.release_velocity is not None:
            parts |= {part - 1 for _, quanta, radii, part in self._rings if radii is None and quanta
                      and not self._ring_flow._chains[part - 1].closed}
        return sorted(parts)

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
        """Elements at a sharp rim that are too long for the film there; none where nothing thins the film at a rim."""
        if self.solver.edge_force is None:
            return []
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
        return [f'the elements at a sharp rim are {worst:.3g} times as long as the film there is thick: the film '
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
        if self.vortices._sites:
            notes.append('the energy along the outline is that without the pinning sites: pin_table lists those')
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
