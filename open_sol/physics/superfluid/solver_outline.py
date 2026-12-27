"""AxisymmetricFilmPhysics: the superfluid film on the outline of solids of revolution, drawn in the (r, z) plane on a
triangle mesh, at one azimuthal order m."""
# The film is a set of mesh edges, no element belongs to it. The fields shown over the drawing are therefore those of the
# elements on both sides of each film edge (one value per element, the mean of the edges it touches); exact values along
# the film come from the film_profile feature (arc_profile).
# A face of the solid carries film where the other side is neither solid nor another object that is solid and uncoated
# (uncoated_solid features, objects with a solid's material data) nor the absorbing ring of an optical model. A selected
# object that another material makes empty (a hole painted as vacuum) is empty there: its wall carries film. Edges on the
# window sides have no vacuum: a film that reaches one ends there with no flux, as on a mirror plane.
# Objects full of helium (add_filled, not part of the solid) carry no film on their walls; their free edges are liquid surfaces
# and belong to the film whatever the film features coat (space.free_surface).
# Order m: fields ~ exp(-j m phi), energies and masses are those of the travelling wave (space_curve header).
import math

import numpy as np

from ...core.backend import to_host
from ...fem.renderer import FEMFieldRenderer
from .filling import FACET_BEND, FACET_TURN, cole_saam_limit, place_text
from .renderer import film_field_infos
from .solver import SuperfluidFilmBase, film_numbers
from .solver_flat import held_edge_dofs
from .space import exposed_facets, facet_sides
from .space_curve import drawn_bends, outline_film_space

TOP, SIDE, UNDERSIDE = 0, 1, 2
_FACING_COSINE = math.sqrt(0.5) - 1e-9     # a face within 45 degrees of horizontal is a top or an underside
_OPPOSITE = -0.5                           # n_i . n_j below which two faces look at each other


class AxisymmetricFilmPhysics(SuperfluidFilmBase):
    """Module header. x of the drawing = r, y = z (up); held data: mesh edges of a window side the film ends on; solids:
    bool per element, objects that are solid (they carry no film unless a film feature selects them); empty: bool per
    element, places a material makes empty; others: (name, bool per element) of materials that say nothing about being
    solid."""

    name = 'superfluid_film_axisymmetric'
    axisymmetric = True
    holds_volumes = True
    space_parts = (*SuperfluidFilmBase.space_parts, '_edges', '_bends')

    def __init__(self, domain, *, azimuthal_order=0, solids=None, empty=None, others=(), **settings):
        if int(azimuthal_order) != azimuthal_order or azimuthal_order < 0:
            raise ValueError(f'superfluid film: azimuthal_order must be an integer >= 0, got {azimuthal_order!r}')
        self.azimuthal_order = int(azimuthal_order)
        self._faces = {}                   # film feature -> (top, side, underside) bool
        self._uncoated = [] if solids is None else [np.asarray(to_host(solids), dtype=bool)]
        self._empty = None if empty is None else np.asarray(to_host(empty), dtype=bool)
        self._others = tuple(others)
        self._edges = self._bends = self._shown_elements = None
        super().__init__(domain, **settings)

    def prepare(self, domain) -> None:
        super().prepare(domain)
        self.mesh = domain.mesh

    def add_region(self, name, mask, alpha=None, faces=(True, True, True)) -> None:
        """Solid (bool per element) whose free top, side and underside faces (faces: bool each) carry the film."""
        if not any(faces):
            raise ValueError(f"{self.label}: '{name}' coats no face (coat_top, coat_side or coat_underside)")
        mask = self._window_values(mask).astype(bool)
        if self._empty is not None:
            mask = mask & ~self._empty
        if not mask.any():
            raise ValueError(f"{self.label}: '{name}' selects no solid element (its objects lie outside the drawing or "
                             'hold vacuum, air or helium)')
        super().add_region(name, mask, alpha)
        self._faces[name] = tuple(bool(face) for face in faces)

    def add_uncoated(self, mask) -> None:
        """Solid that carries no film: faces against it are not free (bool per element)."""
        self._check_open('uncoated solid')
        mask = self._window_values(mask).astype(bool)
        self._uncoated.append(mask if self._empty is None else mask & ~self._empty)

    @property
    def n_grid_elements(self) -> int:
        return self.mesh.n_elements

    def _bodies(self) -> tuple:
        """(coated solid, full of helium or None), bool per element inside the window."""
        window = np.asarray(to_host(self.domain.window_elements()), dtype=bool)
        return self.region_mask & window, self._filled_elements(window, self._uncoated)

    def _bulk_potential(self, elements):
        from .volume import BulkPotential
        return BulkPotential(self.mesh, elements, self.order, self.azimuthal_order, axis_x=float(self.mesh.window[0]))

    def _film_edges(self) -> np.ndarray:
        """Int64 mesh edges that carry the film, free surfaces of filled volumes included."""
        if self._edges is not None:
            return self._edges
        mesh = self.mesh
        window = np.asarray(to_host(self.domain.window_elements()), dtype=bool)
        solid, filled = self._bodies()
        body = solid if filled is None else solid | filled
        covered = ~window
        for mask in self._uncoated:
            covered = covered | mask
        edges = exposed_facets(mesh.edge_elements, body, covered)
        inner, _ = facet_sides(mesh.edge_elements, edges, body)
        mouths = np.zeros(len(edges), dtype=bool) if filled is None else filled[inner]
        if mouths.all():
            raise ValueError(f'{self.label}: the objects of the film features have no free face inside the drawing')
        ends = mesh.points[mesh.edges[edges]]                                                    # (k, 2, 2)
        tangents = ends[:, 1] - ends[:, 0]
        normals = np.stack([tangents[:, 1], -tangents[:, 0]], axis=1)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        outward = ends.mean(axis=1) - mesh.points[mesh.triangles[inner]].mean(axis=1)
        upward = normals[:, 1] * np.sign((normals * outward).sum(axis=1))
        facing = np.full(len(edges), SIDE)
        facing[upward >= _FACING_COSINE] = TOP
        facing[upward <= -_FACING_COSINE] = UNDERSIDE
        coated = np.zeros(len(edges), dtype=bool)
        for name, mask, _ in self._regions:
            coated |= mask[inner] & np.array(self._faces[name])[facing]
        coated &= ~mouths
        if not coated.any():
            raise ValueError(f'{self.label}: no free face of the selected objects points the way the film features coat '
                             '(coat_top, coat_side, coat_underside)')
        self._edges = edges[coated | mouths]
        return self._edges

    def _new_space(self, azimuthal_order):
        solid, filled = self._bodies()
        return outline_film_space(self.mesh, self._film_edges(), solid, azimuthal_order=azimuthal_order,
                                  axis_x=float(self.mesh.window[0]), order=self.order, filled_elements=filled)

    def _film_ready(self) -> None:
        space = self.static_space
        self.element_sizes = space.edge_lengths
        self.display = (np.concatenate([space.parent_elements, space.outer_elements]),
                        np.tile(np.arange(space.n_elements), 2))

    def _film_notes(self) -> None:
        space = self.static_space
        for name, mask in self._others:
            touching = int(np.asarray(to_host(mask), dtype=bool)[space.outer_elements].sum())
            if touching:
                self.finalize_warnings.append(
                    f"{touching} film edges border the material '{name}', which has no solid data and is taken as empty "
                    'space: if it is a solid, select its objects in an uncoated_solid feature')
        parts = len(space.chains)
        self.finalize_notes.append(f'{space.n_elements} mesh edges carry the film ({parts} connected part'
                                   f"{'s' if parts > 1 else ''}, length {space.edge_lengths.sum():.4g} m, area "
                                   f'{space.area:.4g} m^2)')

    def _held_dofs(self, space) -> np.ndarray:
        return held_edge_dofs(self, space, self._held)

    def _height(self, points):
        return points[..., 1]

    # ---- gaps and round walls ----
    def _wall_bends(self):
        space = self.static_space
        if self._bends is None:
            self._bends = drawn_bends(space, FACET_TURN if self.corner_turn is None else self.corner_turn)
        return np.maximum(super()._wall_bends(), np.abs(self._bends))

    def _static_checks(self, profile) -> None:
        super()._static_checks(profile)
        for _, error in self._closed_walls(profile, self._rest_potential):
            raise error
        self._check_polygons(profile)

    def _check_polygons(self, profile) -> None:
        """A warning where arcs drawn as polygons (splines, r(phi) curves) miss a bend that counts, first where it would
        fill them."""
        sigma, density, space = self.helium.surface_tension, self.helium.density, self.static_space
        if not (self.wall_curvature and sigma > 0.0):
            return
        if self._bends is None:
            self._bends = drawn_bends(space, FACET_TURN if self.corner_turn is None else self.corner_turn)
        round_walls = np.flatnonzero(self._bends)
        if not round_walls.size:
            return
        bends = self._bends[round_walls]
        pull = (profile.chemical_potential[space.component_of_element] - space.element_average(self._rest_potential))[
            round_walls]
        share = np.abs(bends) * sigma / density / np.maximum(np.abs(pull), 1e-300)
        if not share.max() > FACET_BEND:
            return
        fills = np.zeros(len(bends), dtype=bool)
        hollow = np.flatnonzero(bends > 0.0)
        if hollow.size:
            fills[hollow] = pull[hollow] > cole_saam_limit(1.0 / bends[hollow], self.law.alpha[round_walls[hollow], 0],
                                                           sigma, density)[1]
        worst = int(np.argmax(np.where(fills, share + share.max(), share)))
        place = place_text(space.points[round_walls[worst]].mean(axis=0))
        self.warn_once('polygon', (
            f'the round wall near {place} is drawn with straight lines (polygon, spline or r(phi) curve), so the film '
            f'does not feel its curvature (radius {1.0 / abs(bends[worst]):.3g} m: {share[worst]:.2g} x the '
            'attraction of the wall at this film). '
            + ('Over a long hollow of this radius the helium closes at this amount, which this run does not see. '
               if fills[worst] else '')
            + 'Draw it with circles, ellipses or rounded rectangles, also as a difference of such shapes. Where flat '
              'sides are meant nothing is wrong'))

    def _closed_walls(self, profile, potential):
        """Where the films of two faces that look at each other would meet and fill the gap."""
        from scipy.spatial import cKDTree
        space, mesh, coated = self.static_space, self.mesh, self.film_elements
        middles = mesh.points[mesh.edges[space.element_entities[coated]]].mean(axis=1)
        normals = space.normals[coated].mean(axis=1)
        lengths = space.edge_lengths[coated]
        thickness = space.element_means(profile.thickness)[coated]
        pairs = cKDTree(middles).query_pairs(2.0 * profile.maximum + float(lengths.max()), output_type='ndarray')
        if not len(pairs):
            return
        first, second = pairs[:, 0], pairs[:, 1]
        apart = middles[second] - middles[first]
        gap = (apart * normals[first]).sum(axis=1)
        aside = np.linalg.norm(apart - gap[:, None] * normals[first], axis=1)
        closed = (((normals[first] * normals[second]).sum(axis=1) < _OPPOSITE) & (gap > 0.0)
                  & (aside < 0.5 * (lengths[first] + lengths[second]))
                  & (thickness[first] + thickness[second] >= gap))
        if closed.any():
            worst = int(np.argmin(np.where(closed, gap, np.inf)))
            r, z = middles[first[worst]]
            yield (film_numbers(coated, space.n_elements)[np.concatenate([first[closed], second[closed]])], ValueError(
                f'{self.label}: a gap of {gap[worst]:.3g} m near (r, z) = ({r:.6g}, {z:.6g}) m is filled '
                f'by the films of its two sides ({thickness[first[worst]]:.3g} and '
                f'{thickness[second[worst]]:.3g} m thick): it fills. Draw the helium in it as an object flush '
                'with the faces around the gap and select it in a filled_volume feature, coat other faces, or '
                'take less helium'))

    # ---- fields ----
    def field_dofs(self, name):
        """P0 DofMap of the state arrays (the transfer contract)."""
        if name not in self.fields:
            raise ValueError(f"{self.label} has no element field '{name}'")
        from ...fem.dofs import lagrange_dofs
        return lagrange_dofs(self.mesh, 0)

    def renderer(self):
        return FEMFieldRenderer(self, self.name, film_field_infos(('s', 'phi'), self.wave_study, self.in_time),
                                self.shown_label)

    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients): one value per element beside the film."""
        from ...fem.dofs import lagrange_dofs
        if self._shown_elements is None:       # the same ones whichever holes are full
            shown = np.isin(np.arange(self.mesh.n_elements), self.display[0]) | self.filled_mask
            if self.holes is not None:
                shown |= self.holes.surroundings(self.mesh.edge_elements)
            self._shown_elements = np.flatnonzero(shown)
        elements = self._shown_elements
        return lagrange_dofs(self.mesh, 0, elements), self.grid_field(component)[elements]
