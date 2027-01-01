"""Design variables of the nonlinear media (optimization study): chi(2) / chi(3) media whose strength follows the
density of the design regions on their cells, and poling regions whose density is the domain sign of chi(2) media."""
# A linked medium has cell_factor = drawn x strength x scale on its box (MediumDesign), rewritten in place whenever a
# region sets its densities, so every source, Jacobian product, carrier and power reads the present design:
#   drawn     the factor of the build: poling sign (chi(2)), n0^2 or 1 (chi(3)); |sign| on the cells of a poling region.
#             n0^2 (n2 / beta), the carrier n0 and Miller's chi1 of a following medium are those of the material that
#             holds chi (eps_max or eps_min of the region and its sigma_e; poles of the cell as painted), never of the
#             mixture: they are constants of the optimisation.
#   strength  DesignResponse.strength(rho_bar) = rho_bar^p ('solid') or (1 - rho_bar)^p ('void'), 1 off the regions
#   scale     d = -1 + 2 rho_bar of a poling region in [-1, 1] (+1 / -1 domains; between: their unresolved average)
# P is linear in the factor f of a cell, so with the cotangents of adjoint.py (dJ = 2 Re(c . dP)) the final gradient
# sweep gives dJ/df = 2 Re sum_targets c . P(f = 1) (adjoint.add_factor_gradients, nl.factor_gradients), and
#   dJ/d rho_bar = dJ/df x drawn x scale x d strength / d rho_bar    (density region, beside its dJ/d eps)
#   dJ/d d       = dJ/df x drawn x strength                          (poling region)
# go through the projection and the transposed filter of the region's DesignMap. The study asks a region for its
# density gradient after the solve; the region fetches dJ/df itself (nl.factor_gradient), so the study only knows eps.
from dataclasses import replace

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, EPS0
from ...core.design_density import POLING_LENGTHS_TEXT, DesignMap, DesignRegion, design_region_result
from ..em.harmonic import cell_permittivity

POLING_PATTERNS = ('uniform', 'periodic', 'medium')
DOMAIN_WALLS = ('along_y', 'along_x', 'free')   # strips with one density per column / row, or one per cell


# ---- the media ----
class MediumDesign:
    """Factors of one linked BulkMedium (module header): `medium` is the one the solver uses (its float32 cell_factor
    written here), `unit` its copy with factor 1 on the selected cells (P per unit factor)."""

    def __init__(self, medium, xp):
        inside = medium.cell_factor != 0 if medium.inside is None else medium.inside
        self._xp = xp
        self.drawn = medium.cell_factor.astype(DTYPE)      # a copy
        self.strength = None      # float32 box, once a density region is linked
        self.scale = None         # float32 box, once a poling region is linked
        # (box part, bool mask, eps and sigma_e (None: as painted) of the material holding chi) per density region
        self.carrying = []
        self.medium = replace(medium, cell_factor=self.drawn.copy())
        self.unit = replace(medium, cell_factor=inside.astype(xp.int8))

    @property
    def inside(self):
        """Box array != 0 on the selected cells."""
        return self.unit.cell_factor

    def factor(self, name):
        """The 'strength' or 'scale' array, 1 everywhere when first asked for."""
        if getattr(self, name) is None:
            setattr(self, name, self._xp.ones(self.drawn.shape, dtype=DTYPE))
        return getattr(self, name)

    def refresh(self, part):
        """cell_factor = drawn x strength x scale on a part of the box."""
        values = self.drawn[part]
        for factor in (self.strength, self.scale):
            if factor is not None:
                values = values * factor[part]
        self.medium.cell_factor[part] = values

    def set_carrier_index(self, index):
        """Replace the carriers' n0 (float32 box)."""
        carriers = replace(self.medium.carriers, index=index)
        self.medium = replace(self.medium, carriers=carriers)
        self.unit = replace(self.unit, carriers=carriers)


class _DesignLink:
    """The common cells of a region and a linked medium: their slices in both boxes and the bool mask on them; `name` =
    the factor the region drives ('strength' or 'scale')."""

    def __init__(self, region, design, name, region_part, medium_part, mask):
        self.region, self.design, self.name = region, design, name
        self.region_part, self.medium_part, self.mask = region_part, medium_part, mask

    def write(self, values):
        """Set the factor from host values (one per design cell)."""
        design, xp = self.design, self.region.domain_xp
        xp.copyto(design.factor(self.name)[self.medium_part], self.region.box_values(values)[self.region_part],
                  where=self.mask)
        design.refresh(self.medium_part)

    def gradient(self, factor_gradient):
        """Host dJ/d factor per design cell of dJ/d cell_factor on the medium's box (0 off the medium)."""
        design, xp = self.design, self.region.domain_xp
        values = factor_gradient[self.medium_part] * design.drawn[self.medium_part]
        other = design.scale if self.name == 'strength' else design.strength
        if other is not None:
            values = values * other[self.medium_part]
        box = np.zeros(self.region.host_mask.shape)
        box[self.region_part] = to_host(xp.where(self.mask, values, 0.0))
        return box[self.region.host_mask]


def _common_cells(region, box, inside, xp):
    """(region box part, medium box part, bool mask) of the cells a region shares with a medium, None without one."""
    region_part, medium_part = [], []
    for mine, theirs in zip(region.box, box):
        start, stop = max(mine.start, theirs.start), min(mine.stop, theirs.stop)
        if start >= stop:
            return None
        region_part.append(slice(start - mine.start, stop - mine.start))
        medium_part.append(slice(start - theirs.start, stop - theirs.start))
    region_part, medium_part = tuple(region_part), tuple(medium_part)
    mask = region.box_mask[region_part] & (inside[medium_part] != 0)
    return (region_part, medium_part, mask) if bool(xp.any(mask)) else None


# ---- the regions ----
class _LinkedRegion(DesignRegion):
    """DesignRegion that also drives a factor of the media linked to it."""

    def __init__(self, nonlinear_physics, mask, array_names, value_min, value_max, **settings):
        self.nl = nonlinear_physics
        self.links = []
        super().__init__(nonlinear_physics.domain, mask, array_names, value_min, value_max, **settings)

    @property
    def domain_xp(self):
        return self._xp

    def box_values(self, values):
        """Run-backend float32 box array of values (one per design cell), 0 off the region."""
        return self._box_values(values)

    def is_linked(self, name) -> bool:
        """Whether medium `name` is linked already."""
        return any(link.design.medium.name == name for link in self.links)

    def factor_values(self, link):
        """Host factor per design cell of a linked medium at the current densities."""
        raise NotImplementedError

    def write_factors(self):
        """The factors of the linked media from the current densities; the next solve recomputes every source."""
        if not self.links:
            return
        for link in self.links:
            link.write(self.factor_values(link))
        self.nl.store.touch()
        self.nl._dirty = True

    def _link_gradient(self, link):
        """Host dJ/d factor (link.name) per design cell of the last solve."""
        return link.gradient(self.nl.factor_gradient(link.design.medium.name))


class ChiDesignRegion(_LinkedRegion):
    """The design_region of em_fdfd_nonlinear: eps as every DesignRegion, and the strength of the media on its cells
    that follow the density. Without such a medium exactly a DesignRegion."""

    def factor_values(self, link):
        return link.design.medium.design.strength(self.physical_density())

    def write(self):
        super().write()
        self.write_factors()

    def _physical_gradient(self):
        """dJ/d rho_bar per design cell through the strengths of the linked media."""
        physical = self.map.projected(self.map.filtered(self.density))[0]
        return sum(self._link_gradient(link) * link.design.medium.design.slope(physical) for link in self.links)

    def density_gradient(self, eps_gradient):
        gradient = super().density_gradient(eps_gradient)
        if not self.links:
            return gradient
        return gradient + self.map.physical_gradient(self.density, self._physical_gradient())

    def eta_gradient(self, eps_gradient) -> float:
        gradient = super().eta_gradient(eps_gradient)   # NaN without a projection or for a binary design
        if not self.links:
            return gradient
        return gradient + self.map.physical_eta_gradient(self.density, self._physical_gradient())


class PolingRegion(_LinkedRegion):
    """Domain orientation of chi(2) media as a design: d = -1 + 2 rho_bar per cell (walls 'free') or per column / row of
    the box (walls 'along_y' / 'along_x': strips, as electrodes pole them); writes no permittivity. media: names of the
    media (empty = every chi(2) medium on its cells). Start: d = initial_scale x a pattern: 1 ('uniform'), +1 / -1 with
    `period`, `duty_cycle` (share of +1) and `offset` (start of a +1 domain [m], None = the region's lower edge) along x
    ('along_x': y), or the medium's drawn sign ('medium', strips: its mean over the strip; set when it is linked)."""

    lengths_refusal = POLING_LENGTHS_TEXT

    def __init__(self, nonlinear_physics, mask, media=(), walls='along_y', filter_radius=0.0, projection_beta=0.0,
                 projection_eta=0.5, pattern='uniform', initial_scale=1.0, period=None, duty_cycle=0.5, offset=None):
        if walls not in DOMAIN_WALLS:
            raise ValueError(f"poling design: walls must be one of {', '.join(DOMAIN_WALLS)}, got {walls!r}")
        if pattern not in POLING_PATTERNS:
            raise ValueError(f"poling design: pattern must be one of {', '.join(POLING_PATTERNS)}, got {pattern!r}")
        if not -1.0 <= float(initial_scale) <= 1.0:
            raise ValueError(f'poling design: initial_scale must be in [-1, 1], got {initial_scale!r}')
        settings = dict(projection_beta=projection_beta, projection_eta=projection_eta)
        super().__init__(nonlinear_physics, mask, (), -1.0, 1.0, bound_names=('d_scale_min', 'd_scale_max'),
                         filter_radius=filter_radius if walls == 'free' else 0.0, **settings)
        self.media = tuple(media)
        self.walls, self.pattern, self.initial_scale = walls, pattern, float(initial_scale)
        cells = [index + part.start for index, part in zip(np.nonzero(self.host_mask), self.box)]   # density order
        widths = [values[index] for values, index in zip(nonlinear_physics.domain.cell_widths(), cells)]
        self._cell_areas = widths[0] * widths[1]
        self._axis = 1 if walls == 'along_x' else 0   # the domains follow one another along it
        self._variable = np.arange(self.n_cells)      # density of each design cell
        if walls != 'free':
            self._make_strips(cells, [values[index] for values, index in zip(
                nonlinear_physics.domain.cell_centers(), cells)], float(filter_radius), settings)
        self.density = np.full(self.n_variables, 0.5 * (1.0 + self.initial_scale))
        if pattern == 'periodic':
            self.density = 0.5 * (1.0 + self.initial_scale * self._periodic_signs(period, duty_cycle, offset))

    def _make_strips(self, cells, centres, filter_radius, settings):
        """One density per grid column (walls along y) or row over the whole box: DesignMap.extruded with one strip cell
        across, every cell placed at mid height (the filter acts along the axis alone)."""
        across = 1 - self._axis
        edges = [self._cell_edges[axis][part.start:part.stop + 1] for axis, part in enumerate(self.box)]
        edges[across] = edges[across][[0, -1]]
        centres[across] = np.full(self.n_cells, 0.5 * (edges[across][0] + edges[across][1]))
        self.map = DesignMap.extruded(np.column_stack(centres), self._cell_areas, *edges, -1.0, 1.0,
                                      filter_radius=filter_radius, **settings)
        layout = self.map.layout
        strips = layout.cell_i if self._axis == 0 else layout.cell_j
        lookup = np.full(layout.shape[self._axis], -1, dtype=np.int64)
        lookup[strips] = np.arange(self.n_variables)
        self._variable = lookup[cells[self._axis] - self.box[self._axis].start]

    def _spans(self):
        """(lower, upper) edges [m] of every density along the axis."""
        layout = self.map.layout
        edges, index = ((layout.x_edges, layout.cell_i) if self._axis == 0 else (layout.y_edges, layout.cell_j))
        return edges[index], edges[index + 1]

    def _periodic_signs(self, period, duty_cycle, offset):
        """Mean sign of the periodic pattern over every density's span (exact shares of the cells a wall crosses)."""
        if period is None or not float(period) > 0.0:
            raise ValueError(f"poling design: pattern 'periodic' needs a period > 0, got {period!r}")
        duty = float(duty_cycle)
        if not 0.0 < duty < 1.0:
            raise ValueError(f'poling design: duty_cycle must lie between 0 and 1, got {duty_cycle!r}')
        lower, upper = self._spans()
        start = float(lower.min()) if offset is None else float(offset)

        def positive_length(position):   # in periods, from `start`
            turns = (position - start) / float(period)
            whole = np.floor(turns)
            return whole * duty + np.minimum(turns - whole, duty)
        share = (positive_length(upper) - positive_length(lower)) * float(period) / (upper - lower)
        return 2.0 * np.clip(share, 0.0, 1.0) - 1.0

    def take_medium_signs(self, link):
        """Start from the drawn poling of the medium of `link` (its cells; +1 off it)."""
        box = np.ones(self.host_mask.shape)
        drawn = to_host(link.design.drawn[link.medium_part])
        box[link.region_part] = np.where(to_host(link.mask) & (drawn < 0.0), -1.0, 1.0)
        area = np.bincount(self._variable, self._cell_areas, minlength=self.n_variables)
        signs = np.bincount(self._variable, self._cell_areas * box[self.host_mask], minlength=self.n_variables)
        signs = np.divide(signs, area, out=np.ones(self.n_variables), where=area > 0.0)   # a strip without a cell: +1
        self.density = np.clip(0.5 * (1.0 + self.initial_scale * signs), 0.0, 1.0)

    # --- DesignRegion, without a material array ---

    def overlaps(self, other) -> bool:
        """Two poling regions of one physics must not share cells (a permittivity region may lie on the same ones)."""
        return isinstance(other, PolingRegion) and other.nl is self.nl and self.shares_cells(other)

    def factor_values(self, link):
        return self.map.permittivity(self.density)   # d (the bounds of the map are -1 and 1)

    def write(self):
        self.write_factors()

    def _scale_gradient(self):
        """dJ/d d per design cell."""
        return sum((self._link_gradient(link) for link in self.links), np.zeros(self.n_cells))

    def density_gradient(self, eps_gradient):
        return self.map.density_gradient(self.density, self._scale_gradient())

    def eta_gradient(self, eps_gradient) -> float:
        return self.map.eta_gradient(self.density, self._scale_gradient())

    def layout_result(self) -> dict:
        """DesignLayout.result of the +1 domains; overlay: a mask over the crystal, which stays in its own layer."""
        return {**super().layout_result(), 'overlay': True}

    def domain_walls(self):
        """Positions [m] where d changes sign between neighbouring strips along the axis (linear between their centres);
        None for free domains."""
        if self.walls == 'free':
            return None
        lower, upper = self._spans()
        order = np.argsort(lower)
        centres = 0.5 * (lower + upper)[order]
        first = np.full(self.n_variables, -1, dtype=np.int64)
        first[self._variable[::-1]] = np.arange(self.n_cells)[::-1]   # a cell of each strip
        filled = first[order] >= 0
        values = self.map.permittivity(self.density)[first[order][filled]]
        centres = centres[filled]
        crossing = np.flatnonzero((values[:-1] > 0.0) != (values[1:] > 0.0))
        before, after = values[crossing], values[crossing + 1]
        return centres[crossing] + (centres[crossing + 1] - centres[crossing]) * before / (before - after)


def poling_region_result(region) -> dict:
    """design_region_result of a PolingRegion (bounds d_scale_min / d_scale_max = -1 / 1, fill_fraction = the share of
    +1 domains) plus, for strips, domain_walls [m] and wall_axis ('x' / 'y': the axis they are positions on)."""
    walls = region.domain_walls()
    extras = {} if walls is None else {'domain_walls': walls, 'wall_axis': 'xy'[region._axis]}
    return {**design_region_result(region), **extras}


# ---- linking (solver._build_mixing) ----
def link_designs(nl) -> None:
    """Link the media that follow a density and those under a poling region to the regions (once per pair; nl.media then
    holds the linked media, before the sources read them). ValueError for a following medium without a design cell, a
    poling region without a chi(2) medium and a named medium it cannot act on."""
    changed = []
    for medium in tuple(nl.media):
        if medium.design is not None:
            changed += _link_strength(nl, medium)
    for region in nl.design_regions:
        if isinstance(region, PolingRegion):
            changed += _link_poling(nl, region)
    for region in dict.fromkeys(changed):
        region.write_factors()


def _medium_design(nl, medium):
    """The MediumDesign of a medium (its linked twin takes the medium's place in nl.media)."""
    design = nl.medium_designs.get(medium.name)
    if design is None:
        design = nl.medium_designs[medium.name] = MediumDesign(medium, nl.xp)
        _put_medium(nl, design.medium)
    return design


def _put_medium(nl, medium):
    index = next(index for index, other in enumerate(nl.media) if other.name == medium.name)
    nl.media[index] = medium


def _link_strength(nl, medium) -> list:
    """Regions newly linked to a medium that follows the density."""
    regions = [region for region in nl.design_regions if isinstance(region, ChiDesignRegion)]
    changed = [region for region in regions if not region.is_linked(medium.name)]
    linked = len(changed) < len(regions)
    design, new = _medium_design(nl, medium), []
    for region in changed:
        common = _common_cells(region, design.medium.box, design.inside, nl.xp)
        if common is None:
            continue
        region.links.append(_DesignLink(region, design, 'strength', *common))
        design.factor('strength')
        pick = medium.design.carrying_value
        design.carrying.append((common[1], common[2], pick(region.map.eps_min, region.map.eps_max),
                                None if region.loss is None else pick(*region.loss)))
        new.append(region)
    if not new:
        if not linked:
            raise ValueError(f"nonlinear medium {medium.name!r}: design_response '{medium.design.carrier}' follows the "
                             'density of a design_region of the same physics, but none covers a cell of it; set '
                             "design_response 'full'")
        return []
    omega = medium.design.index_omega
    if omega is not None and (medium.design.index_scaled or medium.carriers is not None):
        index_squared = nl.xp.sqrt(medium_permittivity(nl, design.medium, omega)).real ** 2
        if medium.design.index_scaled:
            for part, mask, *_ in design.carrying:
                nl.xp.copyto(design.drawn[part], index_squared[part].astype(DTYPE), where=mask)
        if medium.carriers is not None:
            index = design.medium.carriers.index.copy()
            for part, mask, *_ in design.carrying:
                nl.xp.copyto(index[part], nl.xp.sqrt(index_squared[part]).astype(DTYPE), where=mask)
            design.set_carrier_index(index)
            _put_medium(nl, design.medium)
    return new


def _link_poling(nl, region) -> list:
    """[region] when a poling region found new chi(2) media, else []."""
    by_name = {medium.name: medium for medium in nl.media}
    for name in region.media:
        if name not in by_name or by_name[name].order != 2:
            raise ValueError(f'poling design: {name!r} is not a chi2 medium; chi2 media: '
                             f"{', '.join(medium.name for medium in nl.media if medium.order == 2) or 'none'}")
    known = len(region.links)
    for medium in tuple(nl.media):
        if medium.order != 2 or region.is_linked(medium.name) or (region.media and medium.name not in region.media):
            continue
        inside = medium.cell_factor if medium.name not in nl.medium_designs else nl.medium_designs[medium.name].inside
        common = _common_cells(region, medium.box, inside, nl.xp)
        if common is None:
            if region.media:
                raise ValueError(f'poling design: chi2 medium {medium.name!r} has no cell in the region')
            continue
        design = _medium_design(nl, medium)
        link = _DesignLink(region, design, 'scale', *common)
        if region.pattern == 'medium' and not region.links:
            region.take_medium_signs(link)
        design.factor('scale')
        drawn = design.drawn[link.medium_part]
        nl.xp.copyto(drawn, nl.xp.abs(drawn), where=link.mask)   # the region's sign replaces the drawn one
        region.links.append(link)
    if not region.links:
        raise ValueError('poling design: no chi2 medium covers a cell of the region')
    return [region] if len(region.links) > known else []


def medium_permittivity(nl, medium, omega):
    """complex128 eps(omega) on the medium's box, poles and sigma_e included; the design cells of a medium that follows
    their density hold the material carrying chi (not the present mixture)."""
    materials = nl.domain.materials
    name = 'eps_r' if 'eps_r' in materials.property_names() else 'eps_xx'
    permittivity = cell_permittivity(materials, name, nl.channel_physics[0].dispersive_regions, float(omega),
                                     xp=nl.xp)[medium.box]
    design = nl.medium_designs.get(medium.name)
    if design is not None and design.carrying:
        present = materials.device_array(name, medium.box)
        for part, mask, value, conductivity in design.carrying:
            change = value - present[part]
            if conductivity is not None:
                change = change - 1j * (conductivity - materials.device_array('sigma_e', medium.box)[part]) / (
                    float(omega) * EPS0)
            nl.xp.copyto(permittivity[part], permittivity[part] + change, where=mask)
    return permittivity
