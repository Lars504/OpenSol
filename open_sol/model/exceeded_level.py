"""Operation 'exceeded_level' of derived values: the smallest level L such that the samples above L measure at most the
allowed part of the selection (an area, a volume or a fraction of it). Unlike the maximum, which grows without bound
with the mesh at a sharp edge, it settles once the allowed part spans a few cells."""
import math
from dataclasses import dataclass

from ..core.backend import to_host

LEVEL_BINS = 4096       # bins per pass of level_by_parts
LEVEL_PASSES = 3        # passes: the level to (largest - smallest) / LEVEL_BINS ** LEVEL_PASSES
FEW_CELLS = 4.0         # an allowed part of fewer cells is a maximum still: derived value warning


@dataclass(frozen=True)
class AllowedPart:
    """The part of the selection that may lie above the level: `size` [m^2; 3D and axisymmetric m^3; along an interface
    m, axisymmetric m^2] of the unfolded selection, or `fraction` of it (0 .. 1); one of them None."""
    size: float | None = None
    fraction: float | None = None

    def measure(self, total) -> float:
        """The allowed measure of a selection of measure `total`."""
        if self.fraction is not None:
            return self.fraction * total
        if self.size >= total:
            raise ValueError(f'exceeded_level: the allowed size {self.size:.6g} is not below the size of the selection '
                             f'({total:.6g}, mirror images included), so no level is defined')
        return self.size


def few_cells_text(cells) -> str:
    """Warning text of an allowed part of about `cells` mesh cells."""
    return (f'the level is exceeded over about {cells:.1f} mesh cells only, so it still changes with the mesh like a '
            'maximum: refine the mesh there, or allow a larger part (exceeded_size, exceeded_fraction)')


def _checked(level) -> float:
    if not math.isfinite(level):
        raise ValueError(f'exceeded_level: the expression is not finite in the selection (level {level})')
    return level


def level_of(values, weights, allowed, xp) -> tuple:
    """(level, samples in the allowed part) of device sample arrays: `weights` the measure of each sample."""
    values, weights = values.ravel(), weights.ravel()
    order = xp.argsort(-values)   # NaN last
    measured = xp.cumsum(weights[order])
    total = float(measured[-1])
    part = allowed.measure(total)
    count = min(int(xp.searchsorted(measured, xp.asarray(part * (1.0 + 1e-12)), side='right')), values.size - 1)
    if bool(xp.isnan(values[order[-1]])):
        raise ValueError('exceeded_level: the expression is not a number in a part of the selection')
    return _checked(float(values[order[count]])), count


def level_by_parts(parts, allowed, xp) -> tuple:
    """level_of for sample arrays held one part at a time: parts() yields (values, weights) device arrays again at every
    call. A pass over the extremes, then LEVEL_PASSES weighted histograms of the bin that holds the level; one host sync
    per pass."""
    lows, highs, totals, counts = [], [], [], []
    for values, weights in parts():
        inside = weights > 0.0
        lows.append(xp.where(inside, values, math.inf).min())
        highs.append(xp.where(inside, values, -math.inf).max())
        totals.append(weights.sum())
        counts.append(inside.sum())
    low, high, total, count = (float(value) for value in to_host(xp.stack(
        [xp.stack(lows).min().astype(float), xp.stack(highs).max().astype(float), xp.stack(totals).sum(),
         xp.stack(counts).sum().astype(float)])))
    _checked(low)
    _checked(high)
    part = allowed.measure(total) * (1.0 + 1e-12)
    count *= part / total   # a uniform expression: no pass follows
    for _ in range(LEVEL_PASSES):
        width = (high - low) / LEVEL_BINS
        if not width > 0.0 or not low + width > low:
            break
        above = xp.zeros(2)                      # measure, samples above `high`
        histogram = xp.zeros((2, LEVEL_BINS))    # measure, samples per bin of [low, high]
        for values, weights in parts():
            values = values.ravel().astype(float)
            weights = weights.ravel()
            over = (values > high) & (weights > 0.0)
            above += xp.stack([xp.where(over, weights, 0.0).sum(), over.sum().astype(float)])
            held = (values >= low) & (values <= high) & (weights > 0.0)
            # every sample adds to some bin with weight 0 outside [low, high]: no device-to-host shape sync
            bins = xp.clip((xp.where(held, values, low) - low) / width, 0, LEVEL_BINS - 1).astype(int)
            histogram[0] += xp.bincount(bins, weights=xp.where(held, weights, 0.0), minlength=LEVEL_BINS)
            histogram[1] += xp.bincount(bins, weights=held.astype(float), minlength=LEVEL_BINS)
        above, histogram = to_host(above), to_host(histogram)
        measured = above[0] + histogram[0, ::-1].cumsum()   # of the samples in this bin and above it
        row = int((measured > part).argmax()) if measured[-1] > part else LEVEL_BINS - 1
        chosen = LEVEL_BINS - 1 - row
        before = float(measured[row] - histogram[0, chosen])
        filled = (part - before) / histogram[0, chosen] if histogram[0, chosen] > 0.0 else 0.0
        count = float(above[1] + histogram[1, chosen + 1:].sum() + min(max(filled, 0.0), 1.0) * histogram[1, chosen])
        low, high = low + chosen * width, high if chosen == LEVEL_BINS - 1 else low + (chosen + 1) * width
    return high, count
