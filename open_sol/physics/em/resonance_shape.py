"""Which mode a solved body-of-revolution resonance is, from its field (host numpy): the share of its energy in the
solids, the number of field maxima along r and along z there and the share of E_z (ResonanceShape); the extra columns of
the em_fdfd_bor resonance table and the warnings for whoever chose a resonance by its number."""
# Solids: the cells whose permittivity lies above that of the surroundings, the lowest positive one in the window: above
# SOLID_CONTRAST x that, or above the middle between lowest and highest where nothing is so dense (a fibre). So the
# silicon post of a silica disk counts as well as the disk, helium gas around it does not; metals (Re eps < 0, or 1 with
# a conductivity) and perfect conductors never. Energy: int |Re eps_c| |E_c|^2 dV over the window without the PML.
#
# Maxima. The leading field component, E_z where it holds most of the energy in the solids, else E_r (at order 0 E_phi
# where that is larger; E_phi of light of order M >= 1 has its maxima between those of E_r). |E_c|^2 r summed over z
# gives a profile along r, summed over r one along z. Sums, not values on a line through the largest point: that sits in
# a sharp corner of the body often enough. A maximum counts above LOWEST_PEAK x the largest, behind a dip below DIP x
# the lower of its neighbours. The fundamental mode of an order and polarisation has one maximum each way; the sums of
# light around a ball mix the two ways for higher modes, which still show more than one. A mirror plane of the drawing:
# maxima of the drawn half.
from dataclasses import dataclass

import numpy as np

SOLID_CONTRAST = 1.1
LOWEST_PEAK, DIP = 0.1, 0.8
SHAPE_COLUMNS = (('solid_energy_fraction', '1'), ('radial_maxima', '1'), ('axial_maxima', '1'), ('ez_fraction', '1'))
OUTSIDE_FRACTION = 0.1        # solid_energy_fraction below which a resonance belongs to something else ..
INSIDE_FRACTION = 0.3         # .. where another one has more than this
_GRID = (128, 64)             # sample points along r, z on triangles
_TAIL = 5e-3                  # energy left out on each side of the sampled box
_DEGREE = 4                   # quadrature of the energies on triangles
_CHUNK_ELEMENTS = 16384
_COMPONENTS = ('r', 'phi', 'z')


@dataclass(frozen=True, eq=False)
class ResonanceShape:
    """solid_fraction (share of the electric energy in the solids), radial_maxima and axial_maxima (counts, or nan
    without a solid), ez_fraction (share of E_z in the energy in the solids; near 0: field in the plane of a disk)."""
    solid_fraction: float
    radial_maxima: float
    axial_maxima: float
    ez_fraction: float

    @property
    def fundamental(self) -> bool:
        return self.radial_maxima == self.axial_maxima == 1

    def row(self) -> list:
        return [self.solid_fraction, self.radial_maxima, self.axial_maxima, self.ez_fraction]


def solid_cells(eps, usable) -> np.ndarray:
    """bool per cell of the solids (module header): eps {'r', 'phi', 'z'} complex cell arrays, usable: window, no
    PEC."""
    mean = sum(np.real(value) for value in eps.values()) / 3.0
    counted = usable & (mean > 0.0)
    if not counted.any():
        return np.zeros(mean.shape, dtype=bool)
    low, high = float(mean[counted].min()), float(mean[counted].max())
    if not high > low * (1.0 + 1e-6):
        return np.zeros(mean.shape, dtype=bool)
    return counted & (mean > min(SOLID_CONTRAST * low, 0.5 * (low + high)))


def count_maxima(profile) -> int:
    """Maxima of non-negative values along a line, ends included (module header)."""
    profile = np.asarray(profile, dtype=np.float64)
    floor, count, rising = LOWEST_PEAK * profile.max(), 0, True
    peak = lowest = float(profile[0])
    for value in profile:
        if rising:
            peak = max(peak, value)
            if value < DIP * peak:
                count += peak >= floor
                rising, lowest = False, value
        else:
            lowest = min(lowest, value)
            if lowest < DIP * value and value >= floor:
                rising, peak = True, value
    return int(count + (rising and peak >= floor))


def _shape(energies, total, squares, radius, widths) -> ResonanceShape:
    """energies (3,) of E_r, E_phi, E_z in the solids, total: in the window; squares (n_r, n_z): |E_c|^2 of the leading
    component in the solids, 0 elsewhere, at radius (n_r,), widths: (n_r,) and (n_z,) of the samples."""
    solid = float(energies.sum())
    density = squares * radius[:, None]
    return ResonanceShape(solid / total, count_maxima(density @ widths[1]), count_maxima(widths[0] @ density),
                          float(energies[2]) / solid)


def _leading(energies, order) -> int:
    """Index of the component whose maxima count (module header)."""
    if energies[2] > 0.5 * energies.sum():
        return 2
    return 1 if order == 0 and energies[1] > energies[0] else 0


def _without_solid(energies, total) -> ResonanceShape:
    return ResonanceShape(float(energies.sum()) / total, np.nan, np.nan, np.nan)


def cell_shape(assembly, resonance) -> ResonanceShape:
    """Of a BORResonance on rectangular cells (body_of_revolution.BORAssembly)."""
    from .body_of_revolution import e_squared_cells
    radius, widths = assembly.r_axis.real_centres, (assembly.dr_cells, assembly.dz_cells)
    window = np.outer(assembly.r_axis.window_centres, assembly.z_axis.window_centres) & ~assembly.pec
    solid = solid_cells(assembly.cell_eps, window)
    e_squared = e_squared_cells(assembly.e_fields(resonance.azimuthal_order, resonance.field))
    volumes = np.outer(radius * widths[0], widths[1])
    parts = [np.abs(assembly.cell_eps[name].real) * e_squared[name] * volumes for name in _COMPONENTS]
    energies = np.array([part[solid].sum() for part in parts])
    total = float(sum(part[window].sum() for part in parts))
    if not energies.sum() > 0.0:
        return _without_solid(energies, total)
    squares = e_squared[_COMPONENTS[_leading(energies, resonance.azimuthal_order)]]
    return _shape(energies, total, np.where(solid, squares, 0.0), radius, widths)


def element_shape(assembly, resonance) -> ResonanceShape:
    """Of a BORResonance on triangles (fem_bor.FEMBORAssembly)."""
    from ...fem.quadrature import triangle_rule
    from ...fem.sampling import locator
    from .fem_bor import electric_field_at, resonance_coefficients
    layout, order = assembly.layout, int(resonance.azimuthal_order)
    mesh, axis_x = layout.mesh, float(layout.axis_x)
    eps = {name: assembly.materials.component(name) for name in _COMPONENTS}
    weights = np.abs(np.stack([eps[name].real for name in _COMPONENTS], axis=-1))
    window = (np.asarray(mesh.pml_faces) == 0) & ~np.asarray(assembly.materials.pec, dtype=bool)
    solid = solid_cells(eps, window)
    coefficients = resonance_coefficients(layout, order, resonance.field)
    rule, elements = triangle_rule(_DEGREE), np.flatnonzero(window)
    corners = mesh.points[mesh.triangles[elements]]                                               # (k, 3, 2)
    sides = corners[:, 1:] - corners[:, :1]
    areas = np.abs(sides[:, 0, 0] * sides[:, 1, 1] - sides[:, 0, 1] * sides[:, 1, 0])
    parts = np.empty((len(elements), 3))
    for start in range(0, len(elements), _CHUNK_ELEMENTS):
        chunk = slice(start, start + _CHUNK_ELEMENTS)
        own = elements[chunk]
        field, points = electric_field_at(assembly, coefficients, order, own,
                                          np.broadcast_to(rule.points, (len(own),) + rule.points.shape))
        rings = rule.weights * (points[..., 0] - axis_x) * areas[chunk, None]
        parts[chunk] = np.einsum('kq,kqc->kc', rings, np.abs(field) ** 2) * weights[own]
    inside = solid[elements]
    energies, total = parts[inside].sum(axis=0), float(parts.sum())
    if not energies.sum() > 0.0:
        return _without_solid(energies, total)
    # a grid over the part of the solids that holds the light: the box of the elements between the tails
    middles, held, box = corners[inside].mean(axis=1), parts[inside].sum(axis=1), []
    for axis in range(2):
        rank = np.argsort(middles[:, axis])
        share = np.cumsum(held[rank]) / held.sum()
        kept = corners[inside][rank[(share > _TAIL) & (share < 1.0 - _TAIL)], :, axis]
        low, high = (kept.min(), kept.max()) if kept.size else (corners[inside][:, :, axis].min(),
                                                                corners[inside][:, :, axis].max())
        box.append(low + (high - low) * (np.arange(_GRID[axis]) + 0.5) / _GRID[axis])
    found = locator(mesh, layout.nedelec.geometry_order).locate(
        np.stack(np.meshgrid(*box, indexing='ij'), axis=-1).reshape(-1, 2))
    seen = found.found & solid[np.maximum(found.element, 0)]
    squares = np.zeros(len(seen))
    squares[seen] = np.abs(electric_field_at(assembly, coefficients, order, found.element[seen],
                                             found.reference[seen][:, None])[0][:, 0, _leading(energies, order)]) ** 2
    return _shape(energies, total, squares.reshape(_GRID), box[0] - axis_x, tuple(np.ones(count) for count in _GRID))


# ---- the choice of a resonance ----
def choice_messages(optical, number) -> list:
    """[(level, text)] about resonance `number` (1-based) that someone chose by its number from the last eigen solve of
    `optical`: a warning where it belongs to something else than the solids and another one does not, or where it is not
    the fundamental mode of its order and polarisation and that one was found too. [] for physics without
    resonance_shapes."""
    if not hasattr(optical, 'resonance_shapes'):
        return []
    shapes, resonances = optical.resonance_shapes(), optical.eigen_solve.resonances
    own, chosen = shapes[number - 1], resonances[number - 1]
    alike = [index for index, other in enumerate(resonances) if other.azimuthal_order == chosen.azimuthal_order]
    name = f"optical resonance {number} of '{optical.name}' ({chosen.text()})"
    if own.solid_fraction < OUTSIDE_FRACTION:
        best = max(alike, key=lambda index: shapes[index].solid_fraction)
        if shapes[best].solid_fraction > INSIDE_FRACTION:
            return [('warning', f'{name} has {own.solid_fraction:.2g} of its energy in the solids (solid_energy_fraction): '
                                'it belongs to the space around them, its walls or the absorbing layer. Resonance '
                                f'{best + 1} ({resonances[best].text()}) has {shapes[best].solid_fraction:.2g}: if you '
                                f'mean a mode of the body, set optical_mode {best + 1}')]
        return []
    if own.radial_maxima * own.axial_maxima > 1:                  # nan without a solid
        for index in alike:
            other = shapes[index]
            if (other.fundamental and other.solid_fraction > own.solid_fraction
                    and (other.ez_fraction > 0.5) == (own.ez_fraction > 0.5)):
                return [('warning', f'{name} is not the fundamental mode: its field has {own.radial_maxima} maxima along r '
                                    f'and {own.axial_maxima} along z in the solids. The fundamental one of the same order '
                                    f'and polarisation is resonance {index + 1} ({resonances[index].text()}): if you mean '
                                    f'that, set optical_mode {index + 1}')]
    return []
