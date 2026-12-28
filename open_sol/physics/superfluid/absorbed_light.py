"""Heat that one optical resonance leaves in the solid under a superfluid film: the absorbed part of its linewidth and
where the light is absorbed, in the mesh elements and at the coated surface (host numpy)."""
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
# A part `surface_share` may be absorbed AT the surface (adsorbates, a damaged layer), which the materials do not know:
# it is spread like |E|^2 just outside the coated faces, sample by sample. All of it goes to the samples given.
#
# Normalisation. Volume and surface part together are 1 W of the WHOLE body, as the photon number of optics.py counts
# the whole body; so W per element or sample is multiplied by N hbar omega kappa_abs. The drawn part of a model with
# mirror planes takes 1 / mirror_factor of it, the density per volume is that of the body. A body of revolution is
# integrated over the whole ring (2 pi r).
#
# Counter-propagating light (optics.py header): the field a_+ e exp(-j M phi) + a_- e' exp(+j M phi), e' = (E_r, -E_phi,
# E_z), |a|^2 = photons, is absorbed with the density
#   hbar omega kappa_abs [ (|a_+|^2 + |a_-|^2) q + 2 Re(conj(a_+) a_- exp(+2 j M phi)) q_x ],
#   q = sum_c -Im(eps_c) |E_c|^2 / P,   q_x = sum_c -Im(eps_c) (|E_r|^2 - |E_phi|^2 + |E_z|^2) / P,   the SAME P,
# the signs of B_x. counter_propagating gives q_x: signed, |total| <= 1 W. The chemical potential of the same light has
# the pattern 2 Re(conj(a_+) a_- exp(+2 j M phi)) hbar pull_density(counter_propagating) / rho, so heat and radiation
# pressure of the pair compare as q_x and that density, with no factor 1/2 in either (G has it from the ring integral).
import math
from dataclasses import dataclass

import numpy as np

SOLID_PERMITTIVITY = 1.2      # a typed rate heats elements above it (no gas, no helium) where no material absorbs
_GAIN = 1e-12                 # x the largest stored energy of an element: a negative loss beyond it is gain
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True, eq=False)
class AbsorbedLight:
    """Heat of one optical resonance (module header): volume and surface together are 1 W of the whole body."""
    rate: float               # kappa_abs [rad/s], energy: N photons give N hbar omega rate [W]
    volume: np.ndarray | None    # float64 (n_elements,) [W/m^3] per W; None: a typed resonance, the place is not known
    element_power: np.ndarray | None   # float64 (n_elements,) [W] per W in the drawn part (whole ring): its integrals
    surface: np.ndarray | None   # float64 (k, q) [W] per W at the surface samples given (their weights are in it)
    source_text: str          # where rate and place come from
    messages: tuple = ()      # (log level, text)
    counter_propagating: bool = False   # q_x of the header


def absorbed_light(optical, number, surface_share=0.0, rate=None, *, samples=None, mirror_factor=None,
                   counter_propagating=False) -> AbsorbedLight:
    """AbsorbedLight of resonance `number` (1-based) of a solved em_fdfd_bor physics on triangles, em_fdfd_3d physics on
    tetrahedra or a typed_light.TypedResonance. surface_share (0..1): the part absorbed at the coated surface; rate
    [rad/s]: typed kappa_abs, None: from the losses of the materials; samples: optics.SurfaceOpticalSamples of that
    resonance (needed for a surface_share); mirror_factor: whole body / drawn part (None: that of the samples, else 1);
    counter_propagating: the pattern of the two waves around the axis together (module header). ValueError without a
    loss or a typed rate."""
    from .optomechanics import solved_resonance
    from .typed_light import TypedResonance
    resonance = solved_resonance(optical, int(number), 'absorbed light')
    name = f"optical resonance {number} of '{optical.name}'"
    share = float(surface_share)
    if not 0.0 <= share <= 1.0:
        raise ValueError(f'absorbed light: surface_share must lie between 0 and 1, got {surface_share!r}')
    if rate is not None and not (math.isfinite(rate) and rate >= 0.0):
        raise ValueError(f'absorbed light: the typed absorption rate must be >= 0, got {rate!r} rad/s')
    if share and samples is None:
        raise ValueError('absorbed light: a surface_share needs the samples of the light on the film')
    if mirror_factor is None:
        mirror_factor = 1.0 if samples is None else samples.mirror_factor
    elif samples is not None and mirror_factor != samples.mirror_factor:
        raise ValueError(f'absorbed light: mirror_factor {mirror_factor!r}, but the samples have '
                         f'{samples.mirror_factor!r}')
    order = getattr(resonance, 'azimuthal_order', None)
    if counter_propagating and not order:
        raise ValueError(f'absorbed light: {name} does not travel around an axis: it has no partner that runs the '
                         'other way (counter-propagating light needs em_fdfd_bor of an azimuthal order >= 1)')
    if isinstance(optical, TypedResonance):
        text = _typed(optical, rate, name)
        volume = power = None
        messages = ()
    else:
        rate, volume, power, text, place, messages = _solved(optical, resonance, int(number), name, rate,
                                                             counter_propagating)
        volume, power = (part * ((1.0 - share) / mirror_factor) for part in (volume, power))
        if share < 1.0:
            text += place
    surface = None
    if samples is not None:
        surface = share / mirror_factor * _surface_pattern(samples, counter_propagating)
        if share:
            text += f'; {share:.3g} of it at the coated surface, spread like the squared field there'
    return AbsorbedLight(rate=float(rate), volume=volume, element_power=power, surface=surface, source_text=text,
                         messages=messages, counter_propagating=bool(counter_propagating))


def _typed(optical, rate, name) -> str:
    """The source text of a typed resonance."""
    if rate is None:
        raise ValueError(f'absorbed light: {name} is typed, no material tells how much of it is absorbed: type '
                         'absorption_rate')
    if rate > optical.linewidth * _TWO_PI:
        raise ValueError(f'absorbed light: the absorption rate {rate / _TWO_PI:.4g} Hz is larger than the whole '
                         f'linewidth {optical.linewidth:.4g} Hz of {name}')
    return f'absorption rate {rate / _TWO_PI:.4g} Hz typed, light typed: its place in the solid is not known'


def _solved(optical, resonance, number, name, rate, counter) -> tuple:
    """(rate, volume, element_power, text of the rate, text of the place, messages) of 1 W in the drawn part."""
    from ..em.eigenfrequency import q_is_bound
    from ..em.resonance_budget import TARGET_OFFSET_WARNING, element_budget
    if optical.type_label == 'em_fdfd_bor':
        elements, stored, absorbed, eps, volumes, count, omega_target = _bor_elements(optical, resonance, name)
        signs = np.array([1.0, -1.0, 1.0]) if counter else np.ones(3)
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
    power, density = np.zeros(count), np.zeros(count)
    power[elements] = (pattern * signs).sum(axis=1) / total
    density[elements] = power[elements] / volumes
    return rate, density, power, text, place, tuple(messages)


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
    from ..em3d.fem_absorption3d import element_electric_energy
    from .optics_3d import resonance_coefficients
    fem = optical.fem
    stored, absorbed = element_electric_energy(fem, resonance_coefficients(fem, resonance))
    elements = np.flatnonzero((stored != 0.0) | (absorbed != 0.0))
    eps = np.asarray(fem.element_materials(fem.omega)[0])[elements].real.mean(axis=1)
    return (elements, stored[elements, None], absorbed[elements, None], eps, fem.mesh.volumes(elements),
            fem.mesh.n_elements, fem.omega)


def _surface_pattern(samples, counter) -> np.ndarray:
    """(k, q) shares of |E|^2 just outside the surface, sum 1; counter: E_phi^2 with a minus sign, over the same sum."""
    squares = np.abs(samples.tangential) ** 2
    normal = samples.normal_squared / samples.eps_ambient ** 2
    whole = float(np.sum(samples.weights * (squares.sum(axis=-1) + normal)))
    if not whole > 0.0:
        raise ValueError('absorbed light: the resonance has no field at the coated surface')
    parallel = squares[..., 0] - squares[..., 1] if counter else squares.sum(axis=-1)
    return samples.weights * (parallel + normal) / whole


def index_weight(optical, number) -> np.ndarray:
    """(n_elements,) [1/m^3] of a solved resonance: a warming T(x) that raises the refractive index n of the solids by
    (dn/dT) T shifts it by -omega dn/dT int weight T dV over the drawn part (first order in dn/dT; weight = stored
    electric energy per volume / that of the whole drawn part / n)."""
    from .optomechanics import solved_resonance
    resonance = solved_resonance(optical, int(number), 'absorbed light')
    name = f"optical resonance {number} of '{optical.name}'"
    elements, stored, _, eps, volumes, count, _ = (_bor_elements(optical, resonance, name)
                                                   if optical.type_label == 'em_fdfd_bor' else
                                                   _tetrahedra(optical, resonance))
    weight, stored = np.zeros(count), stored.sum(axis=1)
    solid = eps > SOLID_PERMITTIVITY
    weight[elements[solid]] = stored[solid] / (float(stored.sum()) * volumes[solid] * np.sqrt(eps[solid]))
    return weight
