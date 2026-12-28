"""DesignIndex3D: the ids of the design cells (core.design_density.TensorDesignRegion3D) in the uint16 material index of
em_fdtd_3d, so that a new design rewrites a few table entries instead of rebuilding the index."""
# Layout of the ids: [materials of the other cells (material_index3d) | design values | PEC]. Cells of a region that
# always hold the same value (DesignMap.value_codes: an extruded design's cells over one another) share one id, so an
# update writes only the design entries of the three permittivity tables. Designs with more values than ids are left use
# a fixed ladder of LADDER_LEVELS values between eps_min and eps_max per model instead (eps off by at most half a step,
# (eps_max - eps_min) / (2 LEVELS)); then an update rewrites the ids of the design cells. Design cells are lossless and
# non-magnetic (checked where the region is added). The ghost cells behind a mirror plane hold the ids of the design
# cells they mirror: a face on the plane averages the two.
import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ..em.materials import loss_is_stepped
from .boundaries3d import mirror_planes

RESERVED_IDS = 4096            # ids kept for the other materials (more distinct ones are re-quantised)
LADDER_LEVELS = 32768          # values of the ladder over every region together


class _WithoutDesign:
    """A permittivity array whose design cells read `value` (material_index3d reads array[(x slice,)] only)."""

    def __init__(self, array, regions, value):
        self.array, self.regions, self.value = array, regions, float(value)

    def __getitem__(self, key):
        values = self.array[key]
        rows = key[0]
        copied = False
        for region in self.regions:
            xs, ys, zs = region.box
            start, stop = max(rows.start, xs.start), min(rows.stop, xs.stop)
            if start >= stop:
                continue
            if not copied:
                values, copied = values.copy(), True
            region._xp.copyto(values[start - rows.start:stop - rows.start, ys, zs], DTYPE(self.value),
                              where=region.box_mask[start - xs.start:stop - xs.start])
        return values


class DesignIndex3D:
    """Ids and permittivity values of the design regions of one engine; n_ids of them (fixed for the build)."""

    def __init__(self, regions, limit):
        self.regions = list(regions)
        codes = [region.map.value_codes() for region in self.regions]
        room = int(limit) - RESERVED_IDS
        self.ladder = sum(count for _, count in codes) > room
        counts = [max(2, min(LADDER_LEVELS, room) // len(codes)) if self.ladder else count for _, count in codes]
        self.offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        self._codes = [None if self.ladder else code for code, _ in codes]   # per cell, density order

    @property
    def n_ids(self) -> int:
        return int(self.offsets[-1])

    @property
    def quantisation_error(self) -> float:
        """Largest |eps - table eps| of a ladder (0 with an id per value)."""
        if not self.ladder:
            return 0.0
        return max(abs(region.map.eps_max - region.map.eps_min) / (2.0 * (stop - start - 1))
                   for region, start, stop in zip(self.regions, self.offsets[:-1], self.offsets[1:]))

    def without_design(self, name, array):
        """array for the index of the other cells: the design cells of a permittivity array read one constant."""
        regions = [region for region in self.regions if name in region.array_names]
        return _WithoutDesign(array, regions, regions[0].map.eps_min) if regions else array

    def table_values(self) -> np.ndarray:
        """float32 (n_ids,) permittivity per design id at the current densities (a ladder: fixed)."""
        values = np.empty(self.n_ids, dtype=DTYPE)
        for index, region in enumerate(self.regions):
            part = slice(int(self.offsets[index]), int(self.offsets[index + 1]))
            if self.ladder:
                values[part] = np.linspace(region.map.eps_min, region.map.eps_max, part.stop - part.start)
            else:
                own = np.empty(part.stop - part.start, dtype=np.float64)
                own[self._codes[index]] = region.map.permittivity(region.density)
                values[part] = own
        return values

    def _cell_codes(self, index):
        if not self.ladder:
            return self._codes[index]
        region = self.regions[index]
        low, span = region.map.eps_min, region.map.eps_max - region.map.eps_min
        if span == 0.0:
            return np.zeros(region.n_cells, dtype=np.int64)
        steps = int(self.offsets[index + 1] - self.offsets[index]) - 1
        share = (region.map.permittivity(region.density) - low) / span
        return np.clip(np.rint(share * steps), 0, steps).astype(np.int64)

    def write_ids(self, material_id, first_id, config, window):
        """The ids first_id + code of every design cell and of its mirror ghosts, in place."""
        for index, region in enumerate(self.regions):
            box_ids = np.zeros(region.host_mask.shape, dtype=np.uint16)
            box_ids[region.host_mask] = (first_id + int(self.offsets[index]) + self._cell_codes(index)).astype(
                np.uint16)
            region._xp.copyto(material_id[region.box], region._xp.asarray(box_ids), where=region.box_mask)
            for axis, _, ghost, inner, _ in mirror_planes(config, window):
                cells = region.box[axis]
                if not cells.start <= inner < cells.stop:
                    continue
                layer = tuple(inner - cells.start if other == axis else slice(None) for other in range(3))
                target = tuple(ghost if other == axis else region.box[other] for other in range(3))
                region._xp.copyto(material_id[target], region._xp.asarray(box_ids[layer]),
                                  where=region.box_mask[layer])


def check_design_cells(materials, region, dt) -> None:
    """ValueError when a design cell is lossy (a sigma_e that the update keeps at the time step dt [s]:
    loss_is_stepped), magnetic or outside eps >= 1 (the update rewrites eps alone, and the time step must hold for every
    design)."""
    lowest = min(region.map.eps_min, region.map.eps_max)
    if not lowest >= 1.0:
        raise ValueError(f'design region of em_fdtd_3d: eps_min and eps_max must be >= 1 (got {lowest:g}): the time '
                         'step has to stay stable for every design')
    for name, neutral, text in (('sigma_e', 0.0, 'conducting (sigma_e)'), ('mu_r', 1.0, 'magnetic (mu_r)'),
                                ('sigma_m', 0.0, 'magnetically lossy (sigma_m)')):
        if name not in materials.property_names():
            continue
        values = np.asarray(to_host(materials.device_array(name, region.box)))[region.host_mask]
        if np.any(loss_is_stepped(values, lowest, dt) if name == 'sigma_e' else values != DTYPE(neutral)):
            raise ValueError(f'design region of em_fdtd_3d: some design cells are {text}; the design sets their '
                             'permittivity only, so draw it on a lossless, non-magnetic material')
