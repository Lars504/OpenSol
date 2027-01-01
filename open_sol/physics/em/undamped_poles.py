"""Real susceptibility of the undamped (gamma 0) Drude / Lorentz poles: a solver at one angular frequency counts it as
permittivity in its subpixel average and in the reference index of the index couplings, so a transparent dispersive
material acts as a plain one of permittivity eps(omega). Damped poles (metals, nk_fit) are never counted."""
import numpy as np

from ...core.backend import array_module_of, to_host
from .materials import AxisPole, poles_along


def undamped_regions(regions, axis=None):
    """The (pole, box, mask) entries of dispersive_regions whose pole is undamped; [] for None. axis: only the poles
    that act on E along it, as plain poles; None: of every axis, an AxisPole as it is (to ask whether there is one)."""
    regions = regions or ()
    if axis is not None:
        regions = poles_along(regions, axis)
    return [region for region in regions
            if float((region[0].pole if isinstance(region[0], AxisPole) else region[0]).gamma) == 0.0]


def undamped_chi(pole, omega) -> float:
    """chi(omega) of an undamped pole: real (ValueError at its resonance, where it is infinite)."""
    omega = float(omega)
    if omega == float(getattr(pole, 'omega_0', 0.0)):
        raise ValueError(f'{type(pole).__name__} without damping: its susceptibility is infinite at its resonance '
                         f'{omega:.6g} rad/s; solve at another wavelength or give the pole a gamma')
    return complex(pole.susceptibility(omega)).real


def undamped_susceptibility(regions, omega, cells):
    """float64 (n,) sum of undamped_chi of `regions` (undamped_regions; box = slices per axis or None = everywhere) at
    the cells (one integer index array per axis, on the masks' backend)."""
    xp = array_module_of(cells[0])
    total = xp.zeros(cells[0].shape, dtype=xp.float64)
    for pole, box, mask in regions:
        chi = undamped_chi(pole, omega)
        if box is None:
            total += chi
            continue
        inside = xp.ones(cells[0].shape, dtype=xp.bool_)
        for index, extent in zip(cells, box):
            inside &= (index >= extent.start) & (index < extent.stop)
        # outside cells look up entry 0 of the crop; `inside` drops them
        local = tuple(xp.where(inside, index - extent.start, 0) for index, extent in zip(cells, box))
        total += chi * xp.where(inside, mask[local], 0)   # bool mask, or the shares of a design material (float)
    return total


def undamped_chi_grid(regions, axis, omega, shape, xp=np, dtype=np.float64):
    """`dtype` cell array (xp numpy: masks fetched, or cupy) of the summed chi(omega) of the undamped poles acting on E
    along `axis`, None without such a pole in dispersive_regions entries (pole, box or None, mask or None)."""
    regions = undamped_regions(regions, axis)
    if not regions:
        return None
    total = xp.zeros(shape, dtype=dtype)
    for pole, box, mask in regions:
        part = total if box is None else total[box]   # a view
        chi = dtype(undamped_chi(pole, omega))
        part += chi if mask is None else chi * (to_host(mask) if xp is np else mask)
    return total
