"""Heat that one optical resonance leaves in the solid under a superfluid film: the absorbed part of its linewidth and
where the light is absorbed, in the mesh elements and at the coated surface (host numpy)."""
# What is heat, its rate and its place in the elements: em3d.absorbed_light (light alone, any solid reads it).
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

from ..em3d.absorbed_light import SOLID_PERMITTIVITY, element_heat   # noqa: F401 (the threshold: re-export)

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
        heat = element_heat(optical, resonance, int(number), rate, counter_propagating)
        rate, text, messages = heat.rate, heat.rate_text, heat.messages
        volume, power = (part * ((1.0 - share) / mirror_factor) for part in (heat.density, heat.power))
        if share < 1.0:
            text += heat.place_text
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
