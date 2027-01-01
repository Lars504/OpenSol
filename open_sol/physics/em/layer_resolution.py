"""What the absorbing layer of an element mesh can resolve: the largest coordinate stretch per face (one rule for every
element solver of the EM physics) and the reflection its element layers leave. Host numpy."""
# The CPML grading s = kappa + sigma / (alpha + j omega eps0) turns an element layer of thickness t in a medium of index
# n into kappa n t / lambda wavelengths. Grids have 15 cells of 1/20 wavelength there, element layers are a fifth of a
# wavelength thick: the grids' kappa of 15 makes one element several wavelengths long, and it mirrors the wave it should
# absorb (half of the power at the default settings). resolved_stretch therefore lowers kappa per face to
#     kappa = LAYER_WAVELENGTHS[degree] lambda / max over the layer's elements (n t),   1 <= kappa <= pml_kappa_max,
# continuous in the frequency and in the materials (a sweep sees no steps). em_modes needs it for another reason too: a
# stretched element holds modes of its own just below the highest index, where the guided ones are searched. sigma
# stays: the attenuation it sets does not depend on the layer's width, and the discrete reflection hardly moves between
# half and twice its value.
# A kappa of 1 does not help where one element layer alone is too thick for the medium: layer_warning solves the layer
# as the 1D problem it is (normal incidence, the real number of element layers, the solver's degree) and names the
# remedy.
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import C0, EPS0
from .boundaries import _grading_values

# Largest stretched thickness of one element layer [wavelengths in its medium] per element degree: the optimum of the 1D
# layer at 0 .. 75 degrees for layers of 0.05 .. 0.4 wavelengths
LAYER_WAVELENGTHS = {1: 0.25, 2: 0.5}
REFLECTION_WARNING = 0.01       # amplitude reflection of the discrete layer from which layer_warning speaks
_FILM_WAVELENGTHS = 0.25        # a medium thinner than this along the face does not guide the wave in its own index
_GAUSS = tuple(0.5 * (values + shift) for values, shift in zip(np.polynomial.legendre.leggauss(6), (1.0, 0.0)))


def element_index(components, mu, pec, shear=None) -> np.ndarray:
    """Float64 (n_elements,) largest Re sqrt(eps mu) of the permittivity components (sequence of (n,) arrays; shear: the
    entry between the first two, whose principal values count), 0 in PEC elements."""
    usable = ~np.asarray(pec, dtype=bool)
    mu = np.asarray(mu, dtype=np.complex128)[usable]
    components = [np.asarray(eps, dtype=np.complex128)[usable] for eps in components]
    if shear is not None:
        mean, half = 0.5 * (components[0] + components[1]), 0.5 * (components[0] - components[1])
        split = np.sqrt(half ** 2 + np.asarray(shear, dtype=np.complex128)[usable] ** 2)
        components += [mean + split, mean - split]
    index = np.zeros(usable.size)
    index[usable] = np.max([np.sqrt(eps * mu).real for eps in components], axis=0)
    return index


def resolved_stretch(layer, index, omega, order):
    """The layer (fem_modes.PMLRing / em3d PMLShell3D) with kappa_max per face lowered to what its elements of degree
    `order` resolve at omega [rad/s] (module header); index = element_index of the whole mesh. The same object when
    nothing changes."""
    wavelength = 2.0 * math.pi * C0 / float(omega)
    kappa = dict(layer.kappa_max)
    for face, own in layer.elements.items():
        optical = float(np.max(own.extents * index[own.elements], initial=0.0))
        if optical > 0.0:
            kappa[face] = max(1.0, min(kappa[face], LAYER_WAVELENGTHS[order] * wavelength / optical))
    return layer if kappa == layer.kappa_max else replace(layer, kappa_max=kappa)


@dataclass(frozen=True, eq=False)
class LayerElements:
    """The elements of one face's absorbing layer."""
    elements: np.ndarray    # int64 mesh elements
    extents: np.ndarray     # [m] along the face normal: the thickness a wave crosses in one element
    sizes: np.ndarray       # area [m^2] (triangles) or volume [m^3]
    dimensions: int         # 2 triangles, 3 tetrahedra


def layer_elements(points, corners, mask, axis, sizes) -> LayerElements:
    """LayerElements of the elements in the bool (m,) mask, one face's layer: points (n, d) [m], corners (m, d + 1) int,
    axis = the face normal, sizes (m,) element areas / volumes."""
    elements = np.flatnonzero(mask)
    return LayerElements(elements, np.ptp(points[corners[elements], axis], axis=1), np.asarray(sizes)[elements],
                         points.shape[1])


def discrete_reflection(layer, face, index, step, omega, order) -> float:
    """Amplitude reflection at normal incidence of the face's layer in a medium of `index`, cut into equal element
    layers of about `step` [m] and solved with elements of degree `order` (1 / 2); a perfect conductor behind it."""
    width = layer.widths[face]
    count = max(int(round(width / step)), 1)
    nodes, weights = _GAUSS
    if order == 1:
        values, slopes = np.array([1.0 - nodes, nodes]), np.array([-np.ones_like(nodes), np.ones_like(nodes)])
    else:
        values = np.array([(1.0 - nodes) * (1.0 - 2.0 * nodes), 4.0 * nodes * (1.0 - nodes),
                           nodes * (2.0 * nodes - 1.0)])
        slopes = np.array([4.0 * nodes - 3.0, 4.0 - 8.0 * nodes, 4.0 * nodes - 1.0])
    wave_number = float(omega) / C0 * float(index)
    size = width / count
    matrix = np.zeros((order * count + 1,) * 2, dtype=np.complex128)
    for cell in range(count):
        sigma, kappa, alpha = _grading_values((cell + nodes) / count, layer.sigma_max[face], layer.kappa_max[face],
                                              layer.alpha_max, layer.grading_order)
        stretch = kappa + sigma / (alpha + 1j * float(omega) * EPS0)
        rows = slice(order * cell, order * cell + order + 1)
        matrix[rows, rows] += ((slopes * (weights / stretch)) @ slopes.T / size
                               - wave_number ** 2 * size * (values * (weights * stretch)) @ values.T)
    matrix[0, 0] += 1j * wave_number
    load = np.zeros(order * count, dtype=np.complex128)
    load[0] = 2j * wave_number
    return float(abs(np.linalg.solve(matrix[:-1, :-1], load)[0] - 1.0))


def _wave_medium(own, index, width, wavelength):
    """(index, mean extent [m]) of the densest medium of a layer that is wide enough along the face to hold a wave of
    its own index (_FILM_WAVELENGTHS per direction): a thin film in the layer carries the slower wave around it."""
    values = index[own.elements]
    live = values > 0.0
    if not live.any():
        return None
    order = np.argsort(-values[live], kind='stable')
    values, sizes, extents = values[live][order], own.sizes[live][order], own.extents[live][order]
    filled = np.cumsum(sizes)
    directions = own.dimensions - 1
    wide = np.flatnonzero(filled / width >= (_FILM_WAVELENGTHS * wavelength / values) ** directions)
    chosen = float(values[wide[0]]) if wide.size else float(values[-1])
    same = values >= chosen * (1.0 - 1e-9)
    return chosen, float(np.sum((sizes * extents)[same]) / np.sum(sizes[same]))


def layer_warning(layer, index, omega, order, remedy):
    """Text when the discrete layer of a face reflects more than REFLECTION_WARNING of the wave's amplitude at normal
    incidence (the worst face, in its densest medium: _wave_medium), else None; remedy: what the mesh kind offers."""
    wavelength = 2.0 * math.pi * C0 / float(omega)
    worst = None
    for face, own in layer.elements.items():
        medium = _wave_medium(own, index, layer.widths[face], wavelength)
        if medium is None:
            continue
        reflection = discrete_reflection(layer, face, *medium, omega, order)
        if worst is None or reflection > worst[0]:
            worst = (reflection, face, *medium)
    if worst is None or worst[0] <= REFLECTION_WARNING:
        return None
    reflection, face, medium_index, step = worst
    count = int(round(layer.widths[face] / step))
    return (f'the absorbing layer on {face} sends part of the wave back: with {count} element layers of '
            f'{step * 1e9:.3g} nm, each {step * medium_index / wavelength:.2g} wavelengths in its medium of index '
            f'{medium_index:.3g}, about {100.0 * reflection:.2g} % of the amplitude '
            f'({100.0 * reflection ** 2:.2g} % of the power) of a wave straight onto it returns; {remedy}')
