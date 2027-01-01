"""The two materials of an EM density design region that differ in more than one real number: permittivity per axis,
loss and dispersion poles. A cell of density rho_bar holds (1 - rho_bar) of the density 0 material and rho_bar of the
density 1 one, so eps(omega) = (1 - rho_bar) eps_0(omega) + rho_bar eps_1(omega) at every frequency that reads the
cell."""
# The constant parts (permittivity arrays, sigma_e) go into the MaterialGrid arrays. The poles join the
# dispersive_regions of every solver on that grid as (pole, box, share), share = one live float64 box array per material
# (rho_bar and 1 - rho_bar on the design cells, 0 off them) in place of a bool mask, so the assembly, the ports, the
# nonlinear media and the absorption need nothing else. MaterialGrid.design_mixtures lists the mixtures; a solver takes
# their poles over in adopt_design_poles (when a region is added to it, and at finalize for the regions of others).
# Gradient: dJ = sum_arrays 2 Re(c d eps) with the complex cell cotangents c of one solve at omega, so dJ / d rho_bar =
# sum_arrays 2 Re(c (eps_1 - eps_0)(omega)) per cell (MIXTURE_GRADIENT); channels and physics add up with their own
# contrast. The subpixel averages see the real background + undamped poles only, so their part has that contrast.
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host
from ...core.constants import EPS0
from .harmonic import cell_permittivity
from .materials import PERMITTIVITY_ARRAY_AXES, pole_of_arrays, poles_along
from .undamped_poles import undamped_chi

LOSS_ARRAY = 'sigma_e'


@dataclass(frozen=True)
class DesignMaterial:
    """One end of a design: background permittivity per array, sigma_e [S/m], the DrudePole / LorentzPole / AxisPole
    list, mu_r and sigma_m (None: those painted on the cells stay) and the name for messages and results."""
    name: str
    permittivity: dict          # {'eps_r': ..., 'eps_xx': ..., 'eps_yy': ...} as far as known
    conductivity: float = 0.0
    poles: tuple = ()
    magnetic: dict = field(default_factory=dict)   # {'mu_r': ..., 'sigma_m': ...} or {}

    def poles_of(self, array) -> list:
        """The plain poles that act on a permittivity array."""
        return [entry[0] for entry in poles_along([(pole,) for pole in self.poles], PERMITTIVITY_ARRAY_AXES[array])]

    def value(self, array, omega) -> complex:
        """eps(omega) the assembly gives a pure cell of this material."""
        return (self.permittivity[array] - 1j * self.conductivity / (float(omega) * EPS0)
                + sum(complex(pole.susceptibility(omega)) for pole in self.poles_of(array)))

    def transparent_value(self, array, omega) -> float:
        """The real part subpixel smoothing averages: background and undamped poles."""
        return self.permittivity[array] + sum(
            undamped_chi(pole, omega) for pole in self.poles_of(array) if float(pole.gamma) == 0.0)


class MaterialMixture:
    """The materials at density 0 and 1 of one DesignRegion (mixture= of its constructor): writes the cells, holds the
    pole shares and gives the contrast of the gradient. arrays: the permittivity arrays the region writes; omega
    [rad/s]: where its bounds are quoted; replaces_poles False: a typed loss, the painted poles stay on the cells."""

    def __init__(self, void, solid, arrays, omega, replaces_poles=True):
        self.ends = (void, solid)
        self.permittivity_arrays = tuple(arrays)
        self.array_names = (*self.permittivity_arrays, LOSS_ARRAY)
        self.omega = float(omega)
        self.replaces_poles = bool(replaces_poles)
        for end in self.ends:
            missing = [array for array in self.permittivity_arrays if array not in end.permittivity]
            values = [*end.permittivity.values(), end.conductivity, *end.magnetic.values()]
            if missing or not all(math.isfinite(float(value)) for value in values):
                raise ValueError(f'design material {end.name!r} needs one finite permittivity for each of '
                                 f"{', '.join(self.permittivity_arrays)}")
            if end.conductivity < 0.0:
                raise ValueError(f'design material {end.name!r}: sigma_e must be >= 0, got {end.conductivity!r}')
            if end.poles and not self.replaces_poles:
                raise ValueError('a typed loss takes no poles')
        if void.magnetic != solid.magnetic:
            raise ValueError(f'the design materials {void.name!r} and {solid.name!r} differ in mu_r or sigma_m, which '
                             'a density design does not vary: use materials with the same magnetic properties')
        if all(self._contrast(array, self.omega) == 0.0 for array in self.permittivity_arrays):
            raise ValueError(f'the design materials {void.name!r} and {solid.name!r} are the same at the wavelength of '
                             'the solve: there is nothing to design')
        self.region = self._materials = self.shares = None
        # the array the bounds are quoted for and the dispersive_regions beside it: those of the first solver
        self._shown_array, self._shown_regions = self.permittivity_arrays[0], None

    # --- the cells ---

    def attach(self, region, materials):
        """Called by the region once its cells are known: registers with the grid and makes the pole shares."""
        self.region, self._materials = region, materials
        for name, value in self.ends[0].magnetic.items():
            materials.assign_window(name, region.box, region.box_mask, value)
        if self.replaces_poles and any(end.poles for end in self.ends):
            self.shares = tuple(materials.backend.xp.zeros(region.host_mask.shape, dtype=np.float64)
                                for _ in self.ends)
        materials.design_mixtures.append(self)

    def write(self, physical):
        """The cells of the densities rho_bar (one per design cell)."""
        region = self.region
        for name in self.array_names:
            lower, upper = ((end.conductivity if name == LOSS_ARRAY else end.permittivity[name]) for end in self.ends)
            self._materials.assign_window(name, region.box, region.box_mask,
                                          region._box_values(lower + physical * (upper - lower)))
        if self.shares is not None:
            box_share = np.zeros(region.host_mask.shape)
            for share, values in zip(self.shares, (1.0 - physical, physical)):
                box_share[region.host_mask] = values
                share[...] = self._materials.backend.xp.asarray(box_share)

    def bounds(self) -> tuple:
        """Real permittivity of the two materials at the reference frequency (along the axis shown)."""
        return tuple(end.value(self._shown_array, self.omega).real for end in self.ends)

    def surrounding_permittivity(self, spans):
        """Host real permittivity at the reference frequency of the grid cells `spans` (the structure around the
        design, its poles included)."""
        values = cell_permittivity(self._materials, self._shown_array, self._shown_regions or (), self.omega,
                                   xp=self._materials.backend.xp)
        return to_host(values[spans].real)

    def result(self) -> dict:
        """Extras of the design_region result: the materials and their complex permittivity at the wavelength quoted."""
        if not self.replaces_poles:
            return {'sigma_e_min': self.ends[0].conductivity, 'sigma_e_max': self.ends[1].conductivity}
        return {'design_materials': [end.name for end in self.ends], 'permittivity_omega': self.omega,
                'permittivities': np.array([end.value(self._shown_array, self.omega) for end in self.ends])}

    # --- solvers on the grid ---

    def show_for(self, solver):
        """Quote the permittivities the first solver on the grid reads."""
        read = [array for array in self.permittivity_arrays if array in solver.permittivity_arrays]
        if self._shown_regions is None and read:
            self._shown_array, self._shown_regions = read[0], solver.dispersive_regions

    def pole_entries(self, arrays) -> list:
        """dispersive_regions entries (pole, box, share) for a solver with these permittivity arrays."""
        if self.shares is None:
            return []
        entries = []
        for end, share in zip(self.ends, self.shares):
            for pole in end.poles:
                seen = pole_of_arrays(pole, arrays)
                if seen is not None:
                    entries.append((seen, self.region.box, share))
        return entries

    # --- gradient ---

    def _contrast(self, array, omega) -> complex:
        void, solid = self.ends
        if array not in self.permittivity_arrays:   # a typed loss of an E_z region seen by an H_z physics
            return -1j * (solid.conductivity - void.conductivity) / (float(omega) * EPS0)
        return solid.value(array, omega) - void.value(array, omega)

    def _transparent_contrast(self, array, omega) -> float:
        if array not in self.permittivity_arrays:
            return 0.0
        void, solid = self.ends
        return solid.transparent_value(array, omega) - void.transparent_value(array, omega)

    def add_gradient(self, total, cotangents, smoothing, omega):
        """total (full-grid float64) += dJ/d rho_bar on the cells of this region."""
        box, mask = self.region.box, self.region.box_mask
        for array, cotangent in cotangents.items():
            contrast = self._contrast(array, omega)
            total[box] += mask * (2.0 * (cotangent[box].real * contrast.real - cotangent[box].imag * contrast.imag))
        for array, cotangent in smoothing.items():
            total[box] += mask * ((2.0 * self._transparent_contrast(array, omega)) * cotangent[box].real)


def region_mixture(arrays, eps_min, eps_max, omega, loss=None, materials=None):
    """MaterialMixture of a design_region's settings, None for two plain permittivities: loss = typed (sigma_e at
    density 0, at density 1) [S/m] beside eps_min / eps_max; materials = two DesignMaterial in place of all four."""
    if materials is not None:
        if loss is not None:
            raise ValueError('a design region takes two materials or a typed loss, not both')
        return MaterialMixture(*materials, arrays, omega)
    if loss is None:
        return None
    return MaterialMixture(*(DesignMaterial(name, {array: float(value) for array in arrays}, float(conductivity))
                             for name, value, conductivity in zip(('eps_min', 'eps_max'), (eps_min, eps_max), loss)),
                           arrays, omega, replaces_poles=False)


def mixture_gradient(materials, cotangents, smoothing, omega):
    """float64 full-grid dJ/d rho_bar of every mixture on the grid at one solve: cotangents {array: complex c per cell,
    dJ = 2 Re(c d eps)}, smoothing {array: the part through the subpixel averages}."""
    xp = materials.backend.xp
    total = xp.zeros(materials.shape, dtype=xp.float64)
    for mixture in materials.design_mixtures:
        mixture.add_gradient(total, cotangents, smoothing, float(omega))
    return total


def adopt_design_poles(solver, adopted) -> bool:
    """Give a solver's live dispersive_regions the poles of the design materials on its grid and take the painted poles
    off those cells; adopted: the solver's list of the mixtures it has already (extended). True when something changed.
    ValueError for a solver reading a permittivity the design does not write."""
    changed = False
    for mixture in solver.domain.materials.design_mixtures:
        if any(mixture is other for other in adopted):
            continue
        unwritten = [array for array in solver.permittivity_arrays if array not in mixture.permittivity_arrays]
        if mixture.replaces_poles and unwritten:
            raise ValueError(f"a design_region between two materials writes {', '.join(mixture.permittivity_arrays)}, "
                             f"but a physics on its mesh reads {', '.join(unwritten)}: give that physics a mesh of its "
                             'own (or use em_fdfd_nonlinear, whose design regions write every entry)')
        adopted.append(mixture)
        mixture.show_for(solver)
        if not mixture.replaces_poles:
            continue
        solver.dispersive_regions[:] = [
            *_without_cells(solver.dispersive_regions, mixture.region, solver.domain.xp, solver.domain.materials.shape),
            *mixture.pole_entries(solver.permittivity_arrays)]
        changed = True
    return changed


def _without_cells(entries, region, xp, shape):
    """dispersive_regions entries without the cells of a design region (bool masks copied where they change)."""
    kept = []
    for pole, box, mask in entries:
        if mask is not None and mask.dtype.kind == 'f':   # of another design region: they never share cells
            kept.append((pole, box, mask))
            continue
        full_box = tuple(slice(0, count) for count in shape) if box is None else box
        overlap = [(max(mine.start, theirs.start), min(mine.stop, theirs.stop))
                   for mine, theirs in zip(full_box, region.box)]
        if any(start >= stop for start, stop in overlap):
            kept.append((pole, box, mask))
            continue
        remaining = (xp.ones(tuple(part.stop - part.start for part in full_box), dtype=xp.bool_) if mask is None
                     else mask.copy())
        own = tuple(slice(start - part.start, stop - part.start) for (start, stop), part in zip(overlap, full_box))
        theirs = tuple(slice(start - part.start, stop - part.start) for (start, stop), part in zip(overlap, region.box))
        remaining[own] &= ~region.box_mask[theirs]
        if bool(remaining.any()):
            kept.append((pole, full_box, remaining))
    return kept
