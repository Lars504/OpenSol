"""HoleStates: holes that fill and empty by themselves (hole_filling 'automatic'). Which empty pieces of the mesh are holes,
and which of them are full of helium at the amount of helium of a solve."""
# Places are masks of the drawing (definition_filling.hole_places): what a difference cuts out of a solid, and objects
# painted empty. A piece (elements connected by nodes) beside a coated solid is a hole when it passes, filled, every check of a
# drawn filled volume (filling.mouth_problems: flat free surfaces, flush, film at the rim).
#
# State of a hole at rest, by the way there (hysteresis of filling.py):
#   adding    every solve starts with all holes open. A hole is full once no film stays on its wall (filling.failing_walls,
#             films that meet: solver._closed_walls), or, closed at one end, once a meniscus holds in it: slope < LARGEST_SLOPE.
#             A hole whose wall has inner corners, or is round on flat mesh faces (3D), has no bend there in the film law:
#             helium gathers in the corners (seen by the waves with corner_helium only) until round gas alone is left,
#             of the radius of the largest circle in the mouth. It is full from the limit of a long round hole of that
#             radius on, as a wall on which no film stays.
#             The sharp rims of a hole hold its film back (convex_edges): one that is short against its width stays open
#             beyond the limit of a long one (limits), whatever the film if height / diameter < 0.66 (catenoid).
#   removing  every solve starts with all holes full. A hole empties where the meniscus slope reaches LARGEST_SLOPE.
# A state changes one way only, so a solve takes at most one pass per hole; at a known chemical potential removing needs one
# solve in all, adding one more only after a wall failed. With a held amount mu follows from each pass; when the holes share
# one volume of helium (VOLUME) each change moves mu for the others, so only the weakest hole changes per pass.
# Nothing of the previous solve enters, not even its thickness: a sweep gives the same numbers in any order.
#
# A change of state exchanges the film space with all that hangs on it (solver.space_parts) and never touches the mesh or
# the stored element fields. The last KEPT_SPACES of them are kept.
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from .filling import (LARGEST_SLOPE, VolumeEmpties, cole_saam_limit, connected_pieces, faceted_bends, failing_walls,
                      inner_corners, largest_circle, meniscus_limit, mouth_problems, mouth_slope, place_text)
from .laws import WallFills

ADDING, REMOVING = 'adding', 'removing'
HISTORIES = (ADDING, REMOVING)
KEPT_SPACES = 4
CROSSED_SHARE = 0.1             # of the elements of a piece on the outline of its shape: the mesh does not follow it
_MEETS = 'meets a filled_volume: select the whole hole there, or take its object out of that feature'
_NAMED = 3                      # reasons spelled out in one warning
_NARROW = 0.1                   # wall bent so much more than a round hole of the same A / P: it has narrow ends
_NM = 1e-9
_WAYS_OUT = "take less helium, draw the filled holes yourself (hole_filling 'drawn') or leave that feature out"


@dataclass(frozen=True, eq=False)
class HolePlace:
    """Empty mesh elements that may hold a hole: mask and crossed (the outline of the shape runs through the element), bool
    per mesh element; cut: taken out by a difference (False: an object painted empty)."""
    name: str
    mask: np.ndarray
    cut: bool
    crossed: np.ndarray


@dataclass(frozen=True, eq=False)
class Hole:
    """A hole, or a volume a feature keeps full (number -1), as the film space with every hole full shows it."""
    number: int
    name: str
    first_element: int
    centre: np.ndarray              # [m]
    volume: float                   # [m^3]
    mouths: tuple                   # filling.Mouth
    rims: tuple                     # mesh facets of the film beside the rim of each mouth
    closed_end: bool                # one mouth, nothing behind it
    width: float                    # [m] shortest side across the first mouth
    bend: float                     # [1/m] strongest hollow of the coated wall; nan: no film on the wall
    inner: float                    # [m] largest circle in its mouths where corners or flat faces hide the bend, else inf

    @property
    def mouth(self):
        """The one that empties first: largest A / P."""
        return max(self.mouths, key=lambda mouth: mouth.radius)


class HoleStates:
    """Module header. places: [HolePlace]; refused: texts of features that do not work with filled holes. After find:
    holes [Hole], names, hole_of (n mesh elements,) hole number or -1, full (n,) bool of the present film space."""

    def __init__(self, history, places, refused=()):
        if history not in HISTORIES:
            raise ValueError(f"superfluid film: helium_history must be {', '.join(HISTORIES)}, got {history!r}")
        self.history, self.places, self.refused = history, list(places), tuple(refused)
        self.holes, self.names = [], []
        self.hole_of, self.full = None, np.zeros(0, dtype=bool)
        self.passes = 0                        # of the last settle
        self._spaces, self._key = {}, None     # {numbers of the full holes: solver.space_parts}, that of the present ones
        self._at_rest = None                   # (mu of the hole [m^2/s^2] < 0 (n,), slope (n,)) of `holes`, last settle
        self._live = None                      # (profile, waves) left by restore_solution

    # ---- which pieces are holes ----
    def find(self, solver) -> None:
        """Holes of the drawing; leaves the solver on the film space a solve starts from."""
        if not (solver.helium.surface_tension > 0.0 and solver.wall_curvature):
            raise ValueError(f"{solver.label}: hole_filling 'automatic' needs a surface tension > 0 and wall_curvature: they "
                             'decide when a hole fills and when it empties')
        from ...fem.mesh3d import TetrahedronMesh
        self._mesh = mesh = solver.mesh
        self._cells, pairs = ((mesh.tets, mesh.face_elements) if isinstance(mesh, TetrahedronMesh)
                              else (mesh.triangles, mesh.edge_elements))
        self.hole_of = np.full(mesh.n_elements, -1)
        window = np.asarray(to_host(solver.domain.window_elements()), dtype=bool)
        coated, drawn = solver.region_mask & window, solver.filled_mask
        taken = ~window | coated | drawn
        for mask in (*solver._uncoated, *(mask for _, mask in solver._others)):
            taken = taken | np.asarray(to_host(mask), dtype=bool)
        self.enter(solver, self.full)                                        # every hole open
        if solver.filled is not None:
            for _, text in mouth_problems(solver.filled):
                raise ValueError(f'{solver.label}: {text}')
        beside = np.zeros(mesh.n_elements, dtype=bool)                       # shares a facet with the coated solid
        inner = pairs[(pairs[:, 1] >= 0)]
        beside[inner[coated[inner[:, 0]], 1]] = beside[inner[coated[inner[:, 1]], 0]] = True
        self._drawn = self._nodes(drawn)
        pieces, reasons = self._choose(solver, taken, beside, coated)
        self._set(sorted(pieces, key=lambda piece: piece[0]))
        self._describe(solver)
        self._report(solver, reasons)
        if self.history == REMOVING and len(self.full):
            self._refuse(solver, len(self.full))
        self.enter(solver, np.full(len(self.full), self.history == REMOVING))

    def _choose(self, solver, taken, beside, coated) -> tuple:
        """([elements of a hole], [(elements, reason)] of the other pieces beside the coated solid)."""
        points = self._mesh.points[np.unique(self._cells[coated])]
        box = points.min(axis=0), points.max(axis=0)
        cut, painted = np.zeros(len(taken), dtype=bool), []
        for place in self.places:
            mask = np.asarray(to_host(place.mask), dtype=bool) & ~taken
            if place.cut:
                cut |= mask
                continue
            for piece in connected_pieces(self._cells, mask):
                if beside[piece].any() and not self._surrounds(piece, box):
                    painted.append(piece)
        mask = cut.copy()
        for piece in painted:
            mask[piece] = True
        everything = [piece for piece in connected_pieces(self._cells, mask) if beside[piece].any()]
        found, reasons = self._try(solver, everything, [])
        if reasons:                    # a cut that a painted object goes on from: each source on its own
            left = np.zeros(len(taken), dtype=bool)
            for piece, _ in reasons:
                left[piece] = True
            cuts = [piece for piece in connected_pieces(self._cells, cut & left) if beside[piece].any()]
            for group in (cuts, *([piece] for piece in painted)):
                near = self._nodes(np.concatenate(found)) if found else np.zeros(len(self._mesh.points), dtype=bool)
                seen = {piece.tobytes() for piece, _ in reasons}
                group = [piece for piece in group if left[piece].all() and piece.tobytes() not in seen
                         and not near[self._cells[piece]].any()]
                if group:
                    found, more = self._try(solver, group, found)
                    reasons += more
        kept, claimed = [], np.zeros(len(taken), dtype=bool)
        for piece in found:
            claimed[piece] = True
        for piece, text in sorted(reasons, key=lambda entry: len(entry[0])):   # the smallest piece tells the reason
            if text is _MEETS and cut[piece].any():
                raise ValueError(f"{solver.label}: the hole '{self._place_name(piece)}' near {self._place(piece)} {text}")
            if not claimed[piece].any():
                kept.append((piece, text))
                claimed[piece] = True
        return found, kept

    def _surrounds(self, piece, box) -> bool:
        """The space around the chip rather than a hole: beyond the box of the coated solid along one axis, and as wide
        as it along all others. In an outline the axis is never outside."""
        points = self._mesh.points[self._cells[piece].reshape(-1)]
        low, high = points.min(axis=0), points.max(axis=0)
        slack = 1e-9 * (box[1] - box[0]).max()
        under, spans = low < box[0] - slack, (low <= box[0] + slack) & (high >= box[1] - slack)
        under[0] &= len(low) == 3
        beyond = under | (high > box[1] + slack)
        return any(beyond[axis] and np.delete(spans, axis).all() for axis in range(len(low)))

    def _try(self, solver, pieces, kept) -> tuple:
        """(kept and the pieces that pass every check of a filled volume, [(piece, reason)] of the others)."""
        reasons = [(piece, _MEETS) for piece in pieces if self._drawn[self._cells[piece]].any()]
        pieces = [piece for piece in pieces if not self._drawn[self._cells[piece]].any()]
        while pieces:
            self._set(kept + pieces)
            try:
                self.enter(solver, np.ones(len(self.full), dtype=bool))
                problems = {}
                for volume, text in mouth_problems(solver.filled):
                    problems.setdefault(int(self.hole_of[solver.filled.first_elements[volume]]), text)
            except ValueError as error:        # no film space with these pieces full: which one is it
                if len(pieces) == 1:
                    return kept, reasons + [(pieces[0], str(error).removeprefix(f'{solver.label}: '))]
                alone = [self._try(solver, [piece], []) for piece in pieces]
                bad = [reason for _, reason in alone if reason]
                if not bad:
                    raise
                reasons += [entry for reason in bad for entry in reason]
                pieces = [piece for piece, (_, reason) in zip(pieces, alone) if not reason]
                continue
            if -1 in problems:                 # a drawn volume
                raise ValueError(f'{solver.label}: {problems[-1]}')
            spoiled = [number for number in problems if number < len(kept)]
            if spoiled:                        # a new piece spoils an accepted one: keep the accepted ones
                return kept, reasons + [(piece, problems[spoiled[0]]) for piece in pieces]
            if not problems:
                return kept + pieces, reasons
            reasons += [(pieces[number - len(kept)], text) for number, text in problems.items()]
            pieces = [piece for number, piece in enumerate(pieces, len(kept)) if number not in problems]
        return kept, reasons

    def _set(self, pieces) -> None:
        """Make these pieces the holes 0, 1, ..; film spaces with a hole full belong to other pieces and go."""
        self._spaces = {key: parts for key, parts in self._spaces.items() if key == ()}
        if self._key != ():
            self._key = None
        self.hole_of = np.full(self._mesh.n_elements, -1)
        for number, piece in enumerate(pieces):
            self.hole_of[piece] = number
        self.names = [self._place_name(piece) for piece in pieces]
        self.full = np.zeros(len(pieces), dtype=bool)

    def _place_name(self, piece) -> str:
        """Of the place that holds most of a piece, a cut before a painted object."""
        shares = [int(to_host(place.mask[piece].sum())) for place in self.places]
        return max(zip(shares, self.places), key=lambda entry: (entry[0], entry[1].cut))[1].name

    def _place(self, piece) -> str:
        points = self._mesh.points[self._cells[piece].reshape(-1)]
        return place_text(0.5 * (points.min(axis=0) + points.max(axis=0)))

    def _nodes(self, elements) -> np.ndarray:
        """Bool per mesh node: on one of the elements (indices or a mask)."""
        nodes = np.zeros(len(self._mesh.points), dtype=bool)
        nodes[self._cells[elements]] = True
        return nodes

    def _describe(self, solver) -> None:
        """self.holes, from the film spaces with every hole open and with every hole full."""
        self.enter(solver, np.zeros(len(self.full), dtype=bool))
        at = self._hole_at(solver)
        bends, solid = _wall_bends(solver), solver.static_space.kind == 'surface'
        corners, along = (inner_corners(solver.static_space, solver.mirror_axes) if solid
                          else (np.zeros(0, dtype=int), None))
        self.enter(solver, np.ones(len(self.full), dtype=bool))
        volumes, full = solver.filled, solver.static_space
        self.holes = []
        if volumes is None:
            return
        numbers = self.hole_of[volumes.first_elements]
        for index in np.argsort(np.where(numbers < 0, len(numbers), numbers), kind='stable'):
            mouths = tuple(mouth for mouth in volumes.mouths if mouth.volume == index)
            wall = bends[at == numbers[index]] if numbers[index] >= 0 else np.zeros(0)
            own = at[corners] == numbers[index]
            hidden = solid and len(wall) and (not solver.mesh.curved
                                              or (np.abs(along[own] @ mouths[0].normal) > 0.5).any())
            self.holes.append(Hole(
                number=int(numbers[index]), name=volumes.names[index], first_element=int(volumes.first_elements[index]),
                centre=volumes.centres[index], volume=float(volumes.volumes[index]), mouths=mouths,
                rims=tuple(full.element_entities[mouth.rim] for mouth in mouths),
                closed_end=not any(volumes.goes_through(mouth) for mouth in mouths),
                width=_width(volumes, index, mouths[0]), bend=float(wall.max()) if len(wall) else np.nan,
                inner=min(largest_circle(full, mouth) for mouth in mouths) if hidden else np.inf))

    def _report(self, solver, reasons) -> None:
        """Notes and warnings of finalize; ValueError for a hole the mesh does not follow."""
        crossed = np.zeros(self._mesh.n_elements, dtype=bool)
        for place in self.places:
            crossed |= np.asarray(to_host(place.crossed), dtype=bool)
        for piece, text in reasons:
            count = int(crossed[piece].sum())
            if count > CROSSED_SHARE * len(piece):
                raise ValueError(f"{solver.label}: the outline of the hole '{self._place_name(piece)}' near "
                                 f'{self._place(piece)} is not in the mesh: it runs through {count} of its {len(piece)} elements, '
                                 f"so the hole has no clean mouth ({text}). Use the mesher 'gmsh', or put grid planes on the "
                                 "faces of the hole and of the solid, or set hole_filling to 'drawn'")
        if reasons:
            told = [f"'{self._place_name(piece)}' near {self._place(piece)}: {text}" for piece, text in reasons]
            more = f'; and {len(told) - _NAMED} more' if len(told) > _NAMED else ''
            solver.finalize_warnings.append(
                f'{len(told)} empty place(s) of the drawing cannot fill with helium and stay open: '
                f"{'; '.join(told[:_NAMED])}{more}")
        rough = [name for number, name in enumerate(self.names)
                 if crossed[self.hole_of == number].sum() > CROSSED_SHARE * (self.hole_of == number).sum()]
        if rough:
            solver.finalize_warnings.append(
                f"the mesh does not follow the outline of {len(rough)} hole(s) ({', '.join(sorted(set(rough))[:_NAMED])}): their "
                "walls are steps, which changes radius, rim and the films at which they fill and empty. Use the mesher "
                "'gmsh' (geometry order 2)")
        bare = [hole for hole in self.holes if hole.number >= 0 and np.isnan(hole.bend) and not hole.closed_end]
        if bare and self.history == ADDING:
            solver.finalize_warnings.append(
                f"{len(bare)} hole(s) have no film on their wall and never fill while helium is added: "
                f"{', '.join(sorted({hole.name for hole in bare}))}. Coat the wall (coat_side, coated_faces) to let them fill")
        count = len(self.full)
        if not count:
            solver.finalize_warnings.append("hole_filling 'automatic' found no hole in the drawing: it looks at what a "
                                            'difference cuts out of a solid and at objects with the material vacuum or helium_4')
            return
        names = list(dict.fromkeys(self.names))
        solver.finalize_notes.append(
            f"{count} hole{'s' if count > 1 else ''} may fill with helium ({', '.join(names[:_NAMED])}"
            f"{', ..' if len(names) > _NAMED else ''}); every solve starts with all of them "
            f"{'open' if self.history == ADDING else 'full'} (helium_history '{self.history}')")

    # ---- the present state ----
    def full_mask(self) -> np.ndarray:
        """Bool per mesh element: in a full hole."""
        return np.append(self.full, False)[self.hole_of] if self.full.size else np.zeros(len(self.hole_of), dtype=bool)

    def name_at(self, element) -> str:
        return self.names[self.hole_of[element]]

    def surroundings(self, pairs) -> np.ndarray:
        """Bool per mesh element: in a hole or beside one (pairs: the elements on both sides of each mesh facet)."""
        inside = self.hole_of >= 0
        inner = pairs[pairs[:, 1] >= 0]
        marked = inside.copy()
        marked[inner[inside[inner].any(axis=1)]] = True
        return marked

    def _hole_at(self, solver) -> np.ndarray:
        """(film elements,) hole whose wall it is, or -1 (free surfaces too)."""
        space = solver.static_space
        return np.where(space.free_surface, -1, self.hole_of[space.outer_elements])

    def enter(self, solver, full) -> None:
        """Put the solver on the film space with these holes full; everything solved on another one is dropped."""
        key = tuple(np.flatnonzero(full).tolist())
        if key == self._key:
            return
        parts = type(solver).space_parts
        if self._key is not None:
            self._spaces.pop(self._key, None)
            self._spaces[self._key] = {name: getattr(solver, name) for name in parts}
        solver.invalidate()
        self.full, self._key = np.array(full, dtype=bool), None              # None: no space to keep if this fails
        kept = self._spaces.pop(key, None)
        if kept is None:
            for name in parts:
                if name not in ('static_space', 'space'):                    # those stay until the new ones exist
                    setattr(solver, name, None)
            solver.build_spaces()
            solver.filled = solver.new_volumes()
        else:
            for name, value in kept.items():
                setattr(solver, name, value)
        self._key = key
        while len(self._spaces) >= KEPT_SPACES:
            self._spaces.pop(next(iter(self._spaces)))

    def _refuse(self, solver, count) -> None:
        """ValueError with a feature that does not work with `count` full holes."""
        text = next(iter(self.refused), None)
        if text is None:
            try:
                solver.refuse_volumes()
            except ValueError as error:
                text = str(error).removeprefix(f'{solver.label}: ')
        if text is not None:
            how = 'starts with every hole full' if self.history == REMOVING else 'fills them at this amount of helium'
            raise ValueError(f"{solver.label}: {text}. hole_filling 'automatic' ({self.history}) {how} ({count} hole(s)): "
                             f'{_WAYS_OUT}')

    # ---- the state at an amount of helium ----
    def settle(self, solver) -> tuple:
        """solver.rest_state in the state the history leads to (module header)."""
        from .solver import MEAN_THICKNESS, VOLUME
        self._live, self.passes = None, 0
        self._one_by_one = solver.filling.kind == VOLUME
        self._known = solver.filling.kind not in (MEAN_THICKNESS, VOLUME)    # mu before the solve
        result = (self._drain if self.history == REMOVING else self._fill)(solver)
        profile, slopes, potential = result
        self._at_rest = self._rest(solver, profile.chemical_potential, potential, slopes)
        return result

    def _fill(self, solver) -> tuple:
        full, wrong = np.zeros(len(self.full), dtype=bool), np.zeros(len(self.full), dtype=bool)
        by_end = np.zeros(len(self.full), dtype=bool)          # full from a closed end or corners; wrong: not for long
        self.enter(solver, full)
        ends = np.zeros(len(self.full), dtype=bool)
        ends[[hole.number for hole in self.holes if hole.number >= 0 and (hole.closed_end or hole.inner < np.inf)]] = True

        def from_ends(chemical_potential, potential):
            if not (ends & ~full & ~wrong).any():
                return []
            return [hole.number for hole, pull, slope in zip(self.holes, *self._rest(solver, chemical_potential, potential))
                    if hole.number >= 0 and (ends & ~full & ~wrong)[hole.number] and slope < LARGEST_SLOPE
                    and (hole.closed_end or pull > self._long_limit(solver, hole, hole.inner))]
        if self._known and ends.any():
            amount = solver._held_amount(solver.static_potential(solver.static_space))
            new = from_ends(np.full(solver.static_space.n_components, amount['chemical_potential']), amount['potential'])
            full[new] = by_end[new] = True
        while True:
            if full.any():
                self._refuse(solver, int(full.sum()))
            self.enter(solver, full)
            self.passes += 1
            try:
                profile, slopes, potential = solver.rest_state(warn=False)
            except WallFills as error:
                full[self._failed(solver, error)] = True
                continue
            except VolumeEmpties as error:
                steep = self._steep(solver, error.slopes, error)
                if not by_end[steep].all():
                    raise ValueError(self._impossible(solver, steep[~by_end[steep]][0], error)) from error
                full[steep], by_end[steep], wrong[steep] = False, False, True
                continue
            new = self._closed(solver, profile, potential)
            if not len(new):
                new = from_ends(profile.chemical_potential, potential)
                by_end[new] = True
            if not len(new):
                return profile, slopes, potential
            full[new[:1] if self._one_by_one else new] = True
            by_end &= full

    def _drain(self, solver) -> tuple:
        full = np.ones(len(self.full), dtype=bool)
        while True:
            self.enter(solver, full)
            self.passes += 1
            try:
                profile, slopes, potential = solver.rest_state(warn=False)
            except VolumeEmpties as error:
                steep, slopes = self._steep(solver, error.slopes, error), error.slopes
            except WallFills as error:
                hole = int(self._hole_at(solver)[error.film_element])
                if hole < 0:
                    raise
                raise ValueError(self._impossible(solver, hole, error)) from error
            except RuntimeError as error:      # a held amount: the iteration may fail on menisci that are too steep
                if solver.filled is None or not hasattr(error, 'chemical_potential'):
                    raise
                slopes = solver._mouth_slopes(error.chemical_potential, error.potential)
                if not slopes.max(initial=0.0) >= LARGEST_SLOPE:
                    raise
                steep = self._steep(solver, slopes, error)
            else:
                new = self._closed(solver, profile, potential)
                if len(new):
                    raise ValueError(self._impossible(solver, new[0], None))
                return profile, slopes, potential
            full[steep[:1] if self._one_by_one else steep] = False

    def _steep(self, solver, slopes, error) -> np.ndarray:
        """Full holes with a free surface at the limit, the steepest first; `error` again for a drawn volume."""
        order = np.argsort(-slopes, kind='stable')
        order = order[slopes[order] >= LARGEST_SLOPE]
        volumes = np.array([solver.filled.mouths[index].volume for index in order])
        numbers = self.hole_of[solver.filled.first_elements[volumes]]
        if (numbers < 0).any():
            raise error
        return numbers[np.sort(np.unique(numbers, return_index=True)[1])]

    def _failed(self, solver, error) -> np.ndarray:
        """Open holes on whose wall no film stays, that of the WallFills `error` first; `error` again for another wall."""
        at = self._hole_at(solver)
        worst = int(at[error.film_element])
        if worst < 0:
            raise error
        if self._one_by_one:
            return np.array([worst])
        space, helium = solver.static_space, solver.helium
        numbers = np.unique(at[at >= 0])
        given = {}
        if self._known:
            given = {'potential': error.potential,
                     'chemical_potential': error.chemical_potential[space.component_of_element][:, None]}
        failed = failing_walls(space, solver.law, helium.density, helium.surface_tension, error.thickness,
                               [np.flatnonzero(at == number) for number in numbers],
                               edges=solver.edge_force, **given)
        return np.unique(np.append(numbers[failed], worst))

    def _closed(self, solver, profile, potential) -> np.ndarray:
        """Open holes that films which meet, or the bend of a wall of flat mesh faces, close; the error for another gap."""
        at, found = self._hole_at(solver), []
        for elements, error in solver._closed_walls(profile, potential):
            numbers = np.unique(at[elements])
            if not (numbers >= 0).any():
                raise error
            found.append(numbers[numbers >= 0])
        return np.unique(np.concatenate(found)) if found else np.zeros(0, dtype=np.int64)

    def _impossible(self, solver, number, error) -> str:
        """Text of a hole that is neither open nor full."""
        hole = next(hole for hole in self.holes if hole.number == number)
        fills, empties = self.limits(solver, hole)
        narrow = hole.bend * hole.mouth.radius > 1.0 + _NARROW
        window = (f' (so it is for films of about {fills / _NM:.3g} to {empties / _NM:.3g} nm on flat faces)' if fills < empties
                  else f' (open below about {fills / _NM:.3g} nm on flat faces if it is long, full above {empties / _NM:.3g} nm)')
        cause = ('its narrow ends, bent with a radius of '
                 f'{1.0 / hole.bend / _NM:.3g} nm, fill first, while its middle (2 A / P = {hole.mouth.radius / _NM:.3g} nm) '
                 'still empties. A real hole then keeps helium in the ends alone, which this model does not hold' if narrow
                 else 'open, no film stays on its wall; full, its free surface retreats')
        told = '' if error is None else f'. The solve said: {str(error).removeprefix(solver.label + ": ")}'
        flat = (", or see it open without the helium in its ends (hole_filling 'drawn', no filled_volume, wall_curvature off)"
                if narrow else '')
        return (f"{solver.label}: the hole '{hole.name}' near {place_text(hole.centre)} can be neither open nor full at this "
                f'amount of helium{window}: {cause}. Take more helium for a full hole, less for an open one{flat}; when all the '
                f'helium shares one volume, give the gas pressure or a dose instead{told}')

    def _rest(self, solver, chemical_potential, potential, slopes=None) -> tuple:
        """(mu less V at the rims (n,), slope (n,)) of every entry of `holes`; full ones with the slopes of the solve. The
        slope of the others is that of a free surface that goes on in the bend of the face around it (_face_pull)."""
        space, tension, density = solver.static_space, solver.helium.surface_tension, solver.helium.density
        pull = chemical_potential[space.component_of_element] - space.element_average(potential)
        solved = {}
        if slopes is not None and solver.filled is not None:
            for mouth, slope in zip(solver.filled.mouths, slopes):
                element = int(solver.filled.first_elements[mouth.volume])
                solved[element] = max(solved.get(element, 0.0), float(slope))
        order = np.argsort(space.element_entities)
        pulls, steepness = np.empty(len(self.holes)), np.empty(len(self.holes))
        for index, hole in enumerate(self.holes):
            values = []
            for mouth, rim in zip(hole.mouths, hole.rims):
                beside = order[np.searchsorted(space.element_entities, rim, sorter=order)]
                mean = float(np.average(pull[beside], weights=space.element_areas[beside]))
                bent = mean - self._face_pull(solver, beside)
                values.append((float(mouth_slope(bent, mouth.area, mouth.perimeter, tension, density)), mean))
            steepness[index], pulls[index] = max(values)
            steepness[index] = solved.get(hole.first_element, steepness[index])
        return pulls, steepness

    def _face_pull(self, solver, beside) -> float:
        """-(sigma / rho) sum kappa [m^2/s^2] of the face around a mouth (0: flat), mean over the film elements beside it."""
        space, helium = solver.static_space, solver.helium
        bend = space.element_average(space.curvatures.sum(axis=-1))[beside]
        return -helium.surface_tension / helium.density * float(np.average(bend, weights=space.element_areas[beside]))

    # ---- results ----
    def limits(self, solver, hole) -> tuple:
        """(flat film [m] above which an open hole fills, below which a full one empties): of a long hole with the strongest
        bend of the wall, with corners of the largest circle in it, or films that meet across the shortest side; closed at
        one end: one limit."""
        space, helium = solver.static_space, solver.helium
        element = self._beside(solver, hole)
        lowest = max(self._face_pull(solver, np.flatnonzero(np.isin(space.element_entities, rim))) - LARGEST_SLOPE * float(
            meniscus_limit(mouth.area, mouth.perimeter, helium.surface_tension, helium.density))
            for mouth, rim in zip(hole.mouths, hole.rims))
        empties = solver.flat_film(element, lowest) if lowest < 0.0 else np.inf
        if hole.closed_end:
            return empties, empties
        if np.isnan(hole.bend):
            return np.nan, empties
        fills = 0.5 * hole.width
        if hole.bend > 0.0:
            fills = min(fills, solver.flat_film(element, self._long_limit(solver, hole, 1.0 / hole.bend)))
        if hole.inner < np.inf:                # from its corners, but not before the free surfaces hold
            fills = min(fills, max(solver.flat_film(element, self._long_limit(solver, hole, hole.inner)), empties))
        return fills, empties

    def _beside(self, solver, hole) -> int:
        """A film element at the rim of a hole."""
        return int(np.flatnonzero(solver.static_space.element_entities == hole.rims[0][0])[0])

    def _long_limit(self, solver, hole, radius) -> float:
        """mu [m^2/s^2] above which a long round hole of a radius [m] fills, in the solid around a hole."""
        return float(cole_saam_limit(radius, float(solver.law.alpha[self._beside(solver, hole), 0]),
                                     solver.helium.surface_tension, solver.helium.density)[1])

    def is_full(self, hole) -> bool:
        return hole.number < 0 or bool(self.full[hole.number])

    def scalars(self) -> dict:
        full = sum(self.is_full(hole) for hole in self.holes)
        return {'holes_full': float(full), 'holes_open': float(len(self.holes) - full)}

    def table(self, solver) -> list:
        """One dict per hole and drawn volume, at the last solve."""
        solver.profile
        rows = []
        for hole, pull, slope in zip(self.holes, *self._at_rest):
            fills, empties = self.limits(solver, hole)
            element = self._beside(solver, hole)
            film, full, mouth = solver.flat_film(element, float(pull)), self.is_full(hole), hole.mouth
            other = film < fills if full else slope < LARGEST_SLOPE
            rows.append({'name': hole.name, 'centre': hole.centre, 'radius': mouth.radius, 'area': mouth.area,
                         'perimeter': mouth.perimeter, 'mouths': len(hole.mouths), 'volume': hole.volume, 'full': float(full),
                         'both_states': float(bool(other) and not hole.closed_end), 'fills_above': fills,
                         'empties_below': empties, 'flat_film': film, 'slope': float(slope)})
        return rows

    # ---- snapshots ----
    def solution_state(self) -> tuple:
        return self.full.copy(), self._at_rest

    def restore_solution(self, solver, state, profile) -> None:
        """Back to the film space of a solution_state; the waves of the solve left first return with its profile."""
        full, at_rest = state
        waves = ('eigen_solve', 'response', 'selected_resonance')
        if self._live is None and (solver.eigen_solve is not None or solver.response is not None):
            self._live = solver._profile, {name: getattr(solver, name) for name in waves}
        self.enter(solver, full)
        self._at_rest = at_rest
        if self._live is not None and self._live[0] is profile:
            for name, value in self._live[1].items():
                setattr(solver, name, value)
            self._live = None


def _wall_bends(solver) -> np.ndarray:
    """(film elements,) strongest hollow [1/m] of the wall, that of a round wall on flat mesh faces included."""
    space = solver.static_space
    bends = space.element_average(space.curvatures.max(axis=-1))
    if space.kind == 'surface' and not solver.mesh.curved:
        labels, turned = faceted_bends(space)
        bends = np.maximum(bends, turned[labels])
    return np.maximum(np.where(bends * np.sqrt(space.element_areas) > 1e-9, bends, 0.0), 0.0)


def _width(volumes, index, mouth) -> float:
    """[m] shortest side of the box around a volume across the normal of a mouth, mirror images included."""
    low, high = volumes.low[index], volumes.high[index]
    sides = (high - low) * (1 + volumes.cut[index])
    axis_x = volumes.bulk.axis_x
    if axis_x is not None and low[0] - axis_x <= 1e-9 * (high[0] - axis_x):
        sides[0] *= 2.0                        # a hole on the axis: its diameter
    across = sides[np.abs(mouth.normal) < 0.5]
    return float(across.min()) if len(across) else 2.0 * mouth.radius
