"""Where the light of one optical resonance turns into heat: the absorbed part of its linewidth and the heat per mesh
element of an em_fdfd_bor model on triangles or an em_fdfd_3d model on tetrahedra (host numpy)."""
# What is heat. The energy N hbar omega of N photons is absorbed at the rate kappa_abs = the material part of the loss
# budget (em.resonance_budget.element_budget: kappa_absorption): conductivity sigma_e, damped Drude and Lorentz poles,
# in 3D also magnetic loss and surface impedances, all at the frequency the solve was aimed at. Light that leaves
# through ports, by scattering or into the absorbing layers is no heat. All material loss counts as heat at the place
# where it happens: a model knows no light that is given off again and no carriers that run away before they recombine;
# where that matters type the rate that turns into heat. A medium that gains light (Im eps > 0) is refused: its loss is
# no heat source of this kind.
#
# Per element, with e the field of the resonance:  P_e / P = int -Im(eps) |e|^2 dV / sum of these. A typed rate keeps
# this pattern; without loss in the materials it is that of an even loss tangent, Re(eps) |e|^2 in the solids.
#
# Everything here is 1 W in the DRAWN part (a body of revolution: the whole ring, 2 pi r). Whoever counts the photons
# of the whole body divides by its mirror factor.
import math
from dataclasses import dataclass

import numpy as np

SOLID_PERMITTIVITY = 1.2      # a typed rate heats elements above it (no gas, no helium) where no material absorbs
_GAIN = 1e-12                 # x the largest stored energy of an element: a negative loss beyond it is gain
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True, eq=False)
class ElementHeat:
    """Heat of one optical resonance per mesh element (module header): 1 W in the drawn part."""
    rate: float               # kappa_abs [rad/s], energy: N photons give N hbar omega rate [W]
    density: np.ndarray       # float64 (n_elements,) [W/m^3] per W
    power: np.ndarray         # float64 (n_elements,) [W] per W: its integrals
    energy_density: np.ndarray   # float64 (n_elements,) [1/m^3] Re(eps) |e|^2 (counter_propagating: as power), over
    #                              the forward integral over the window
    permittivity: np.ndarray  # float64 (n_elements,) mean Re(eps) where there is light, else 0
    rate_text: str            # where the rate comes from
    place_text: str           # where the place comes from, a further clause of rate_text
    messages: tuple = ()      # (log level, text)


def element_heat(optical, resonance, number, rate=None, counter_propagating=False) -> ElementHeat:
    """ElementHeat of a solved `resonance`, `number` (1-based) of its em_fdfd_bor physics on triangles or em_fdfd_3d
    physics on tetrahedra. rate [rad/s]: typed kappa_abs, None: from the losses of the materials; counter_propagating
    (bodies of revolution): the pattern of the light and its partner that runs the other way together, E_phi^2 with a
    minus sign, over the forward sum. ValueError without a loss or a typed rate, with gain or without elements."""
    from ..em.eigenfrequency import q_is_bound
    from ..em.resonance_budget import TARGET_OFFSET_WARNING, element_budget
    name = f"optical resonance {number} of '{optical.name}'"
    if optical.type_label == 'em_fdfd_bor':
        elements, stored, absorbed, eps, volumes, count, omega_target = _bor_elements(optical, resonance, name)
        signs = np.array([1.0, -1.0, 1.0]) if counter_propagating else np.ones(3)
    elif optical.type_label == 'em_fdfd_3d' and getattr(optical, 'fem', None) is not None:
        elements, stored, absorbed, eps, volumes, count, omega_target = _tetrahedra(optical, resonance)
        signs = np.ones(1)
    else:
        raise ValueError(f"absorbed light: '{optical.name}' ({optical.type_label}) has no elements to heat: use "
                         'em_fdfd_bor on a triangles mesh or em_fdfd_3d on a tetrahedra mesh')
    if absorbed.min(initial=0.0) < -_GAIN * float(np.abs(stored).max()):
        raise ValueError(f'absorbed light: a material in {name} amplifies light (Im eps > 0): what heats then is not '
                         'known from the loss of light. Take the gain out of the light model and type absorption_rate')
    total = float(absorbed.sum())
    lossy, messages, pattern, place = total > 0.0, [], absorbed, ', heat where the materials absorb'
    if rate is None:
        if not lossy:
            raise ValueError(
                f'absorbed light: no material in {name} absorbs light (no sigma_e, no damped pole), so nothing is '
                'heated. Give the solid a sigma_e, take a library material with loss (materials.variants_with(library, '
                'name) lists the variants), or type absorption_rate, the absorbed part of the measured linewidth')
        budget = element_budget(resonance.omega, float(stored.sum()), total, omega_target, number)
        rate = budget['kappa_absorption']
        text = f'absorption rate {rate / _TWO_PI:.4g} Hz from the losses of the materials (loss budget of {name})'
        if not q_is_bound(resonance):          # else the solved decay rate, which the notes compare with, is round-off
            messages += [('warning', note) for note in budget['notes']]
        if budget['target_offset'] > TARGET_OFFSET_WARNING:
            messages.append(('warning', 'the materials absorb as at the frequency the light was solved for, '
                                        f"{budget['target_offset']:.2g} (relative) from {name}: for an exact "
                                        'absorption rate set the wavelength closer'))
    elif lossy:
        text = f'absorption rate {rate / _TWO_PI:.4g} Hz typed'
    else:
        pattern = np.where((eps > SOLID_PERMITTIVITY)[:, None], stored, 0.0)
        total = float(pattern.sum())
        if not total > 0.0:
            raise ValueError(f'absorbed light: {name} has no light in a solid: nothing there can absorb')
        text = f'absorption rate {rate / _TWO_PI:.4g} Hz typed'
        place = ', no material of the light model absorbs: heat spread like the electric energy in the solids'
    power, density, energy, permittivity = (np.zeros(count) for _ in range(4))
    power[elements] = (pattern * signs).sum(axis=1) / total
    density[elements] = power[elements] / volumes
    energy[elements] = (stored * signs).sum(axis=1) / float(stored.sum()) / volumes
    permittivity[elements] = eps
    return ElementHeat(float(rate), density, power, energy, permittivity, text, place, tuple(messages))


def absorption_rate(optical, number):
    """kappa_abs [rad/s] of solved resonance `number` (1-based) by the losses of its materials, as in element_heat: 0.0
    where nothing absorbs, None where it is not known (typed or other light models, gain); a saved light
    (saved_light.SavedLight) brings that of its solve."""
    from ..em.resonance_budget import element_budget
    saved = getattr(optical, 'absorption_rates', None)
    if saved is not None:
        return saved[number - 1]
    solve, on_triangles = getattr(optical, 'eigen_solve', None), getattr(optical, 'type_label', '') == 'em_fdfd_bor'
    on_tetrahedra = getattr(optical, 'type_label', '') == 'em_fdfd_3d' and getattr(optical, 'fem', None) is not None
    if solve is None or not (on_triangles or on_tetrahedra):
        return None
    resonance = solve.resonances[number - 1]
    try:
        _, stored, absorbed, *_, omega_target = (_bor_elements(optical, resonance, f'resonance {number}')
                                                 if on_triangles else _tetrahedra(optical, resonance))
    except ValueError:                         # rectangular cells, magnetic loss: said by light_heating
        return None
    if absorbed.min(initial=0.0) < -_GAIN * float(np.abs(stored).max()):
        return None
    total = float(absorbed.sum())
    if not total > 0.0:
        return 0.0
    return float(element_budget(resonance.omega, float(stored.sum()), total, omega_target, number)['kappa_absorption'])


def resonance_coefficients(fem, resonance) -> np.ndarray:
    """Complex128 (n_dofs,) Nedelec coefficients of a resonance on tetrahedra (its field: the free dofs), fixed dofs
    0."""
    system = fem.system
    if system.prolongation is not None:
        return np.asarray(system.prolongation @ resonance.field, dtype=np.complex128)
    coefficients = np.zeros(fem.dofs.n_dofs, dtype=np.complex128)
    coefficients[system.free] = resonance.field
    return coefficients


def _bor_elements(optical, resonance, name) -> tuple:
    """(elements (k,), stored, absorbed (k, 3) [V^2 m], real eps (k,), ring volumes (k,) [m^3], n_elements, omega of
    the solve)."""
    from ..em.fem_bor import FEMBORAssembly, element_electric_energy, resonance_coefficients
    assembly = optical.assembly
    if not isinstance(assembly, FEMBORAssembly):
        raise ValueError(f"absorbed light: '{optical.name}' (em_fdfd_bor) runs on rectangular cells: use a triangles "
                         'mesh')
    if np.any(np.imag(assembly.mu[assembly.layout.nedelec.elements]) != 0.0):
        raise ValueError(f'absorbed light: a magnetic loss (mu_r, sigma_m) in {name} is not split off on triangles: '
                         'remove it')
    order = int(resonance.azimuthal_order)
    elements, stored, absorbed, volumes = element_electric_energy(
        assembly, resonance_coefficients(assembly.layout, order, resonance.field), order)
    eps = np.mean([assembly.materials.component(component)[elements].real for component in ('r', 'phi', 'z')], axis=0)
    return elements, stored, absorbed, eps, _TWO_PI * volumes, assembly.layout.mesh.n_elements, assembly.omega


def _tetrahedra(optical, resonance) -> tuple:
    """_bor_elements on tetrahedra, energies (k, 1)."""
    from .fem_absorption3d import element_electric_energy
    fem = optical.fem
    stored, absorbed = element_electric_energy(fem, resonance_coefficients(fem, resonance))
    elements = np.flatnonzero((stored != 0.0) | (absorbed != 0.0))
    eps = np.asarray(fem.element_materials(fem.omega)[0])[elements].real.mean(axis=1)
    return (elements, stored[elements, None], absorbed[elements, None], eps, fem.mesh.volumes(elements),
            fem.mesh.n_elements, fem.omega)
