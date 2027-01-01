"""Library materials *_DISPERSIVE (silicon, silica, silicon nitride; per cut lithium niobate, lithium tantalate,
aluminium nitride, KDP, ZnGeP2 and GaSe, with poles per crystal axis): the published index formula of each as undamped
poles, with the sigma_e of the plain entry as absorption, so EM solves get the right index at every
wavelength and the right group index; DISPERSIVE_FORMULAS (the formula behind each) and the closed-form pole helpers."""
# Entries of their own: the plain ones keep one 1.55 um index, which existing models read. The poles follow from the
# formula coefficients in closed form at import (no fit), with
#   - eps_inf >= 1 and non-negative strengths (a stable FDTD update; Im eps = 0 exactly, as gamma = 0),
#   - no resonance inside or near the transparent range (an undamped one would ring in a broadband FDTD pulse),
#   - the ultraviolet resonances as few and as slow as the accuracy allows: the FDTD step limit falls with
#     delta_eps (omega_0 dt)^2 / (4 - (omega_0 dt)^2) of each pole.
# A uniaxial crystal has one set of poles per axis (AxisPole): that of n_e on the optic axis, that of n_o on the others.
# Thermal, mechanical and electrical data are those of the plain entries.
import math
import re
from dataclasses import replace

from ..core.constants import C0
from ..physics.em.materials import POLE_AXES, AxisPole, DrudePole, LorentzPole
from ._base import Material
from .aluminum_nitride import (ALUMINUM_NITRIDE_EXTRAORDINARY_INDEX, ALUMINUM_NITRIDE_EXTRAORDINARY_TERMS,
                               ALUMINUM_NITRIDE_ORDINARY_INDEX, ALUMINUM_NITRIDE_ORDINARY_TERMS,
                               ALUMINUM_NITRIDE_Z_CUT)
from .index_formulas import REFERENCE_WAVELENGTH, IndexFormula, sellmeier
from .lithium_niobate import (LITHIUM_NIOBATE_820NM_ABSORPTION_TEXT, LITHIUM_NIOBATE_EXTRAORDINARY_INDEX,
                              LITHIUM_NIOBATE_EXTRAORDINARY_TERMS, LITHIUM_NIOBATE_FORMULA_TEXT,
                              LITHIUM_NIOBATE_ORDINARY_INDEX, LITHIUM_NIOBATE_ORDINARY_TERMS,
                              LITHIUM_NIOBATE_PHOTOREFRACTIVE_TEXT, LITHIUM_NIOBATE_X_CUT, LITHIUM_NIOBATE_Z_CUT,
                              LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION)
from .lithium_tantalate import (LITHIUM_TANTALATE_EXTRAORDINARY_COEFFICIENTS, LITHIUM_TANTALATE_EXTRAORDINARY_INDEX,
                                LITHIUM_TANTALATE_ORDINARY_COEFFICIENTS, LITHIUM_TANTALATE_ORDINARY_INDEX,
                                LITHIUM_TANTALATE_X_CUT, LITHIUM_TANTALATE_Z_CUT)
from .gallium_selenide import (GALLIUM_SELENIDE_EXTRAORDINARY_COEFFICIENTS, GALLIUM_SELENIDE_EXTRAORDINARY_INDEX,
                               GALLIUM_SELENIDE_ORDINARY_COEFFICIENTS, GALLIUM_SELENIDE_ORDINARY_INDEX,
                               GALLIUM_SELENIDE_Z_CUT)
from .kdp import (KDP_EXTRAORDINARY_COEFFICIENTS, KDP_EXTRAORDINARY_INDEX, KDP_INFRARED_RESONANCE,
                  KDP_ORDINARY_COEFFICIENTS, KDP_ORDINARY_INDEX, KDP_Z_CUT_1064NM)
from .silica import SILICA, SILICA_INDEX, SILICA_INFRARED_TERM, SILICA_ULTRAVIOLET_TERMS
from .silicon import SILICON
from .silicon_nitride import SILICON_NITRIDE
from .zinc_germanium_phosphide import (ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_INDEX,
                                       ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_TERMS,
                                       ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_INDEX,
                                       ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_TERMS, ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_4UM)

ONE_WAVELENGTH_NAME = re.compile(r'_\d+(nm|um)$')   # ending of an entry named after its wavelength (kdp_z_cut_1064nm)


# ---- poles of index formulas: terms (B [1], C [um^2]) of n^2 = constant + sum B lambda^2 / (lambda^2 - C) ----
def _angular_frequency(wavelength_um):
    """2 pi c0 / lambda [rad/s] of a vacuum wavelength [um]."""
    return 2.0 * math.pi * C0 / (wavelength_um * 1e-6)


def sellmeier_pole(strength, resonance):
    """The undamped LorentzPole equal to one Sellmeier term: delta_eps = B, omega_0 = 2 pi c0 / sqrt(C)."""
    return LorentzPole(delta_eps=strength, omega_0=_angular_frequency(math.sqrt(resonance)), gamma=0.0)


def merged_ultraviolet_term(terms):
    """(B, C, constant) of one term plus a constant >= 0 that equal the sum of `terms` (all C far below lambda^2) up
    to order 1 / lambda^4: with S = sum B C and K = sum B C^2, C = K / S, B = S^2 / K, constant = sum B_i - B."""
    first = sum(strength * resonance for strength, resonance in terms)
    second = sum(strength * resonance ** 2 for strength, resonance in terms)
    merged_strength = first ** 2 / second
    return merged_strength, second / first, sum(strength for strength, _ in terms) - merged_strength


def far_infrared_pole(strength, resonance, eps_inf):
    """The undamped DrudePole (with eps_inf) of a term whose resonance lies far above the wavelengths: B lambda^2 /
    (lambda^2 - C) = -omega_p^2 / omega^2 with omega_p = 2 pi c0 sqrt(B / C), to the relative error lambda^2 / C. As a
    LorentzPole its delta_eps = B (tens of thousands) would count as static permittivity in the mesh checks."""
    return DrudePole(omega_p=_angular_frequency(math.sqrt(resonance / strength)), gamma=0.0, eps_inf=eps_inf)


def single_oscillator_term(constant, slope, wavelength_um):
    """(B, C) of n^2 = 1 + B lambda^2 / (lambda^2 - C) equal to constant + slope / lambda^2 [um] in value and in
    wavelength derivative (so in n and group index) at wavelength_um."""
    inverse_square = 1.0 / wavelength_um ** 2
    susceptibility = constant + slope * inverse_square - 1.0
    ratio = slope / susceptibility
    resonance = ratio / (1.0 + ratio * inverse_square)
    return susceptibility * (1.0 - resonance * inverse_square), resonance


# ---- silicon ----
# H. H. Li, "Refractive index of silicon and germanium and its wavelength and temperature derivatives", J. Phys. Chem.
# Ref. Data 9, 561 (1980): n^2 = eps(T) + L(T) / lambda^2 [um], 1.2-14 um, at 293 K (its thermal-expansion factor of L
# is 1 there). The coefficients are not checked against the paper; they give the 293 K values refractiveindex.info
# lists for it (1.2, 1.55, 1.7, 3 and 14 um) to all 4 decimals. 1 / lambda^2 is no pole of positive strength on
# eps_inf >= 1, hence the oscillator matched at 1.55 um.
_SILICON_TEMPERATURE = 293.0   # [K]
_SILICON_CONSTANT = (11.4445 + 2.7739e-4 * _SILICON_TEMPERATURE + 1.7050e-6 * _SILICON_TEMPERATURE ** 2
                     - 8.1347e-10 * _SILICON_TEMPERATURE ** 3)
_SILICON_SLOPE = 0.8948 + 4.3977e-4 * _SILICON_TEMPERATURE + 7.3835e-8 * _SILICON_TEMPERATURE ** 2   # [um^2]


def _silicon_n_squared(wavelength):
    return _SILICON_CONSTANT + _SILICON_SLOPE / wavelength ** 2


SILICON_INDEX = IndexFormula(_silicon_n_squared, 1.2, 14.0,
                             'Li, J. Phys. Chem. Ref. Data 9, 561 (1980), silicon at 293 K')

# ---- silicon nitride ----
# K. Luke, Y. Okawachi, M. R. E. Lamont, A. L. Gaeta and M. Lipson, "Broadband mid-infrared frequency comb generation in
# a Si3N4 microresonator", Opt. Lett. 40, 4823 (2015), 0.31-5.504 um: B and the resonance wavelengths [um]. Checked
# against the refractiveindex.info entry, not the paper.
_NITRIDE_ULTRAVIOLET_TERM = (3.0249, 0.1353406 ** 2)
_NITRIDE_INFRARED_TERM = (40314.0, 1239.842 ** 2)
SILICON_NITRIDE_INDEX = IndexFormula(sellmeier(1.0, (_NITRIDE_ULTRAVIOLET_TERM, _NITRIDE_INFRARED_TERM)), 0.31, 5.504,
                                     'Luke et al., Opt. Lett. 40, 4823 (2015)')

_SILICA_STRENGTH, _SILICA_RESONANCE, _SILICA_CONSTANT = merged_ultraviolet_term(SILICA_ULTRAVIOLET_TERMS)

# caveats every entry shares (what the solvers do with poles)
_POLE_TEXT_START = (' The poles are undamped: the only absorption is sigma_e, the value of the plain entry (its source '
                    'and what films and devices add are described there), measured near 1.55 um.')
_POLE_TEXT_REST = (
    ' eps_r / eps_inf is only the constant part under the poles: do not set eps_r to n^2 on this entry. FDTD usually '
    'needs a lower courant_factor than its default (the error names the largest stable one). In the frequency-domain '
    'solvers (em_modes, em_fdfd_*, em_eme, em_eme_3d) the entry acts at each wavelength as a plain material of '
    'permittivity n^2 there, for subpixel smoothing and for the index couplings (thermo-optic, strain-optic, '
    'carriers, Pockels). In FDTD both act on the constant part only: put the faces of the structure on cell edges, '
    'and scale the coupling as validation says; em_fdfd_nonlinear takes only the couplings that way (it has no '
    'subpixel smoothing).')
_NO_ABSORPTION_TEXT = ' The poles are undamped and no absorption is known here: set sigma_e for your sample.'
_POLE_TEXT = _POLE_TEXT_START + _POLE_TEXT_REST
_SUMMARY_END = ('Use it for group index, ring resonances and spectra. The plain entry is simpler and faster for work '
                'at 1550 nm only.\n\nTime-domain waves need a smaller time step factor with it.')

SILICON_DISPERSIVE = Material(
    name='silicon_dispersive',
    variant_of='silicon', variant='index changes with wavelength (1.2 to 14 um)',
    em=sellmeier_pole(*single_oscillator_term(_SILICON_CONSTANT, _SILICON_SLOPE, REFERENCE_WAVELENGTH * 1e6)),
    optical=dict(eps_r=1.0, sigma_e=SILICON.optical['sigma_e']),   # eps_r: eps_inf of the oscillator
    thermal=dict(SILICON.thermal),
    nonlinear=SILICON.nonlinear,
    strength=SILICON.strength,
    mechanical=dict(SILICON.mechanical),
    electrical=dict(SILICON.electrical),
    film=dict(SILICON.film),
    description='Crystalline silicon with its transparent-range dispersion (n = 3.476, group index 3.60 at 1.55 um): '
                "one lossless Lorentz pole with the index and group index of Li's 1980 formula (293 K, 1.2-14 um) at "
                '1.55 um. Against that formula n is within 1e-4 over 1.45-1.7 um, 1.1e-3 high at 1.2 um and at most '
                '2.5e-3 high up to 14 um (the group index 0.012 high at 1.2 um); the formula itself is stated to '
                '2e-3. Real silicon absorbs below ~1.1-1.2 um: use an nk_fit entry on the plain silicon there. Its '
                "table is Li's formula itself (k = 0). Formula coefficients checked against tabulated values of it, "
                'not against the paper. Other data as in silicon.' + _POLE_TEXT,
    summary='Crystalline silicon whose refractive index changes with wavelength as measured (1.2 to 14 micrometres), '
            'with the tiny absorption of the purest crystals at 1550 nm.\n\n' + _SUMMARY_END,
    nk_table=SILICON_INDEX.nk_table(),
)

SILICA_DISPERSIVE = Material(
    name='silica_dispersive',
    variant_of='silica', variant='index changes with wavelength (0.4 to 3.7 um)',
    em=(sellmeier_pole(_SILICA_STRENGTH, _SILICA_RESONANCE), sellmeier_pole(*SILICA_INFRARED_TERM)),
    optical=dict(eps_r=1.0 + _SILICA_CONSTANT, sigma_e=SILICA.optical['sigma_e']),
    thermal=dict(SILICA.thermal),
    nonlinear=SILICA.nonlinear,
    strength=SILICA.strength,
    mechanical=dict(SILICA.mechanical),
    electrical=dict(SILICA.electrical),
    film=dict(SILICA.film),
    description='Fused silica with its dispersion (n = 1.4440, group index 1.4626 at 1.55 um): the Malitson 1965 '
                'Sellmeier formula (20 C, 0.21-3.71 um) as two lossless Lorentz poles, its infrared term unchanged and '
                'its two ultraviolet terms merged into one (faster, with a larger FDTD time step). n is within 1e-6 '
                'of the formula above 0.8 um, 2e-5 at 0.4 um and 4e-4 at 0.25 um. Its table is the formula itself (k = '
                '0). Other data as in silica.' + _POLE_TEXT,
    summary='Fused silica glass whose refractive index changes with wavelength as measured (0.4 to 3.7 micrometres), '
            'with the tiny loss of fibre glass at 1550 nm.\n\n' + _SUMMARY_END,
    nk_table=SILICA_INDEX.nk_table(),
)

SILICON_NITRIDE_DISPERSIVE = Material(
    name='silicon_nitride_dispersive',
    variant_of='silicon_nitride', variant='index changes with wavelength (0.31 to 5.5 um)',
    # no eps_r: the background is the eps_inf = 1 of the Drude pole
    optical=dict(sigma_e=SILICON_NITRIDE.optical['sigma_e']),
    em=(far_infrared_pole(*_NITRIDE_INFRARED_TERM, eps_inf=1.0), sellmeier_pole(*_NITRIDE_ULTRAVIOLET_TERM)),
    thermal=dict(SILICON_NITRIDE.thermal),
    nonlinear=SILICON_NITRIDE.nonlinear,
    strength=SILICON_NITRIDE.strength,
    mechanical=dict(SILICON_NITRIDE.mechanical),
    electrical=dict(SILICON_NITRIDE.electrical),
    description='Stoichiometric LPCVD silicon nitride (Si3N4) with its dispersion (n = 1.996, group index 2.040 at '
                '1.55 um): the Sellmeier formula of Luke et al. 2015 (0.31-5.504 um) as one lossless Lorentz pole and '
                'a lossless Drude pole, which stands for the far-infrared term (no free carriers; within 1e-5 of the '
                'formula in n). Film index varies with the deposition by about 0.01 and more: scale delta_eps of the '
                'Lorentz pole to your measured film. Its table is the formula itself (k = 0). Coefficients checked '
                'against refractiveindex.info, not against the paper. Other data as in silicon_nitride.' + _POLE_TEXT,
    summary='Silicon nitride film whose refractive index changes with wavelength as measured (0.31 to 5.5 '
            'micrometres), with the lowest absorption measured at 1550 nm.\n\n' + _SUMMARY_END,
    nk_table=SILICON_NITRIDE_INDEX.nk_table(),
)


# ---- uniaxial crystals: poles per axis, each equal to its formula (no approximation) ----
def _axis_poles(optic_axis, ordinary, extraordinary):
    """AxisPoles of a uniaxial crystal: the poles of n_e along `optic_axis`, those of n_o along the other two."""
    return tuple(AxisPole(pole, axis) for axis in POLE_AXES
                 for pole in (extraordinary if axis == optic_axis else ordinary))


def _axis_formulas(optic_axis, ordinary, extraordinary):
    return {axis: extraordinary if axis == optic_axis else ordinary for axis in POLE_AXES}


def _abedin_poles(constant, ultraviolet, resonance, infrared):
    """Poles equal to n^2 = A + B / (lambda^2 - C^2) - D lambda^2 [um]: B / (lambda^2 - C^2) is the Sellmeier term of
    strength B / C^2 minus that strength, -D lambda^2 a Drude pole, whose eps_inf holds the constant A - B / C^2."""
    strength = ultraviolet / resonance ** 2
    return (DrudePole(omega_p=_angular_frequency(1.0) * math.sqrt(infrared), gamma=0.0, eps_inf=constant - strength),
            sellmeier_pole(strength, resonance ** 2))


_AXIS_TEXT = (' The poles of n_e act along the optic axis alone, those of n_o along the other two (the axis of a pole, '
              'in the model axes), so every type with a permittivity per axis has both indices at every wavelength, '
              'the group index and walk-off included; isotropic types (em_fdfd_sphere, thin_film, RCWA) refuse the '
              'entry. A run at two wavelengths (shg_overlap of em_modes, em_fdfd_nonlinear) takes the phase mismatch '
              'and the poling period from it. In FDTD a pole of one axis stores one component, so nine of them take '
              'the memory of three ordinary poles. For a crystal turned against the axes use a crystal entry with its '
              'indices at one wavelength: poles do not turn.')


def _uniaxial(parent, optic_axis, where, poles, background, wavelengths, description, summary):
    """The dispersive entry beside the cut `parent`: poles = (those of n_o, those of n_e), background = the permittivity
    properties under them; where, wavelengths: words of the list text; all other data those of the parent, its sigma_e
    (or none) included. A parent named after its wavelength loses that ending: the entry is then no variant of it."""
    cut, sigma_e = ONE_WAVELENGTH_NAME.sub('', parent.name), parent.optical.get('sigma_e')
    family = dict(variant_of=parent.variant_of or parent.name,
                  variant=f'optic axis along {where}, index changes with wavelength ({wavelengths})')
    return replace(
        parent, name=f'{cut}_dispersive', **(family if cut == parent.name else {}),
        em=_axis_poles(optic_axis, *poles), optical={**background, **({} if sigma_e is None else {'sigma_e': sigma_e})},
        description=f'{description}{_AXIS_TEXT} Other data as in {parent.name}.'
                    + (_POLE_TEXT if sigma_e is not None else _NO_ABSORPTION_TEXT + _POLE_TEXT_REST),
        summary=f'{summary}\n\n{_SUMMARY_END}')


def _lithium_niobate(parent, optic_axis, where, note=''):
    return _uniaxial(
        parent, optic_axis, where,
        [[sellmeier_pole(*term) for term in terms]
         for terms in (LITHIUM_NIOBATE_ORDINARY_TERMS, LITHIUM_NIOBATE_EXTRAORDINARY_TERMS)],
        dict(eps_r=1.0), '0.4 to 5 um',   # eps_r: the 1 of the formulas
        f'Congruent lithium niobate film with its dispersion, optic axis along {where}. {LITHIUM_NIOBATE_FORMULA_TEXT}'
        'The three terms of each are three lossless Lorentz poles, equal to the formula to 1e-7. '
        f'{note}{LITHIUM_NIOBATE_820NM_ABSORPTION_TEXT}'
        'sigma_e stays the 1.55 um value at every wavelength: set that number for a run at 775 nm alone. The '
        'second-order coefficients are those of a 1.064 um pump, dndT those near 1.55 um: none was found at 775 nm. '
        f'{LITHIUM_NIOBATE_PHOTOREFRACTIVE_TEXT.strip()}',
        f'Lithium niobate film with its optic axis along {where}, whose two refractive indices change with wavelength '
        'as measured (0.4 to 5 micrometres). Use it for frequency doubling: light and its second harmonic each see '
        'their own index.')


_PLAIN_NIOBATE_NOTE = ('At 1.55 um its n_e is 4e-4 below the rounded value of {name}. ')
LITHIUM_NIOBATE_X_CUT_DISPERSIVE = _lithium_niobate(
    LITHIUM_NIOBATE_X_CUT, 'x', 'x', _PLAIN_NIOBATE_NOTE.format(name=LITHIUM_NIOBATE_X_CUT.name))
LITHIUM_NIOBATE_Z_CUT_DISPERSIVE = _lithium_niobate(
    LITHIUM_NIOBATE_Z_CUT, 'z', 'z (out of the plane)', _PLAIN_NIOBATE_NOTE.format(name=LITHIUM_NIOBATE_Z_CUT.name))
LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION_DISPERSIVE = _lithium_niobate(
    LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION, 'y', 'y (waveguide cross-section)')


def _lithium_tantalate(parent, optic_axis, where):
    return _uniaxial(
        parent, optic_axis, where,
        [_abedin_poles(*coefficients) for coefficients in (LITHIUM_TANTALATE_ORDINARY_COEFFICIENTS,
                                                           LITHIUM_TANTALATE_EXTRAORDINARY_COEFFICIENTS)],
        {}, '0.4 to 4 um',   # no eps_r: each axis has the eps_inf of its Drude pole as background
        f'Congruent lithium tantalate film with its dispersion, optic axis along {where}: the Abedin and Ito 1996 '
        'formulas (0.4-4.0 um, room temperature; within 8e-4 of the values listed by Casson et al. 2004 at 633-1558 '
        'nm) as one lossless Lorentz pole and one lossless Drude pole per axis, equal to the formula to 1e-6; the '
        'Drude pole stands for the infrared term, not for free carriers.',
        f'Lithium tantalate film with its optic axis along {where}, whose two refractive indices change with '
        'wavelength as measured (0.4 to 4 micrometres). Use it for frequency conversion.')


LITHIUM_TANTALATE_X_CUT_DISPERSIVE = _lithium_tantalate(LITHIUM_TANTALATE_X_CUT, 'x', 'x')
LITHIUM_TANTALATE_Z_CUT_DISPERSIVE = _lithium_tantalate(LITHIUM_TANTALATE_Z_CUT, 'z', 'z (out of the plane)')

ALUMINUM_NITRIDE_Z_CUT_DISPERSIVE = _uniaxial(
    ALUMINUM_NITRIDE_Z_CUT, 'z', 'z (out of the plane)',
    [[sellmeier_pole(*term) for term in terms]
     for _, terms in (ALUMINUM_NITRIDE_ORDINARY_TERMS, ALUMINUM_NITRIDE_EXTRAORDINARY_TERMS)],
    dict(eps_r=ALUMINUM_NITRIDE_ORDINARY_TERMS[0], eps_zz=ALUMINUM_NITRIDE_EXTRAORDINARY_TERMS[0]), '0.22 to 5 um',
    'Aluminium nitride (wurtzite AlN) with its dispersion, optic axis along z: the single-crystal formulas of '
    'Pastrnak and Roskovcova 1966 (0.22-5.0 um, as quoted by refractiveindex.info, unverified against the paper) as '
    'two lossless Lorentz poles per axis, equal to the formula to 1e-7. Film indices depend on the deposition: scale '
    'delta_eps of the poles to your measured film. Absorption at 780 nm: 24.5 dB/m in the same single-crystal film '
    '(4.6 dB/m at 1.55 um, the value sigma_e gives).',
    'Aluminium nitride film with its crystal axis out of the plane, whose two refractive indices change with '
    'wavelength as measured on single crystals (0.22 to 5 micrometres). Use it for frequency conversion.')


def _conversion_crystal(parent, poles, background, wavelengths, source, name):
    """A z cut for frequency conversion: poles and background as in _uniaxial."""
    return _uniaxial(
        parent, 'z', 'z', poles, background, wavelengths,
        f'{name} with its dispersion, optic axis along z: {source} as two lossless Lorentz poles per axis, equal to '
        'the formula to 1e-6.',
        f'{name} with its crystal axis along z, whose two refractive indices change with wavelength as measured '
        f'({wavelengths.replace("um", "micrometres")}). Use it for frequency conversion.')


def _shifted_poles(constant, *terms):
    """(constant - sum b / C, poles) equal to n^2 = constant + sum b / (lambda^2 - C) [um], terms (b [um^2], C)."""
    return (constant - sum(numerator / resonance for numerator, resonance in terms),
            [sellmeier_pole(numerator / resonance, resonance) for numerator, resonance in terms])


def _zernike_poles(constant, ultraviolet, resonance, infrared):
    background, poles = _shifted_poles(constant, (ultraviolet, resonance))
    return background, [*poles, sellmeier_pole(infrared, KDP_INFRARED_RESONANCE)]


def _kato_poles(constant, ultraviolet, resonance, infrared, lattice):
    return _shifted_poles(constant, (ultraviolet, resonance), (infrared, lattice))


_KDP_ORDINARY = _zernike_poles(*KDP_ORDINARY_COEFFICIENTS)   # (background, poles)
_KDP_EXTRAORDINARY = _zernike_poles(*KDP_EXTRAORDINARY_COEFFICIENTS)
KDP_Z_CUT_DISPERSIVE = _conversion_crystal(
    KDP_Z_CUT_1064NM, (_KDP_ORDINARY[1], _KDP_EXTRAORDINARY[1]),
    dict(eps_r=_KDP_ORDINARY[0], eps_zz=_KDP_EXTRAORDINARY[0]), '0.21 to 1.53 um',
    'the Zernike 1964 formulas (0.2138-1.529 um, 24.8 C)', 'Potassium dihydrogen phosphate (KDP) crystal')

ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_DISPERSIVE = _conversion_crystal(
    ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_4UM,
    [[sellmeier_pole(*term) for term in terms]
     for _, terms in (ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_TERMS, ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_TERMS)],
    dict(eps_r=ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_TERMS[0], eps_zz=ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_TERMS[0]),
    '2 to 9 um',
    'the Zelmon et al. 2001 formulas (2-9 um, 21-22 C)', 'Zinc germanium phosphide (ZGP) crystal')

_GASE_ORDINARY = _kato_poles(*GALLIUM_SELENIDE_ORDINARY_COEFFICIENTS)
_GASE_EXTRAORDINARY = _kato_poles(*GALLIUM_SELENIDE_EXTRAORDINARY_COEFFICIENTS)
GALLIUM_SELENIDE_Z_CUT_DISPERSIVE = _conversion_crystal(
    GALLIUM_SELENIDE_Z_CUT, (_GASE_ORDINARY[1], _GASE_EXTRAORDINARY[1]),
    dict(eps_r=_GASE_ORDINARY[0], eps_zz=_GASE_EXTRAORDINARY[0]), '0.8 to 16 um',
    'the Kato et al. 2013 formulas (0.8-16 um, 20 C)', 'Gallium selenide (layered crystal)')

# library entry -> the IndexFormula its poles reproduce, {axis: IndexFormula} for a uniaxial one (materials.selftests
# checks one against the other). Not in INDEX_FORMULAS, whose optical values equal the formula at one wavelength: here
# eps_r is the part under the poles.
DISPERSIVE_FORMULAS = {
    SILICON_DISPERSIVE.name: SILICON_INDEX,
    SILICA_DISPERSIVE.name: SILICA_INDEX,
    SILICON_NITRIDE_DISPERSIVE.name: SILICON_NITRIDE_INDEX,
    **{entry.name: _axis_formulas(axis, LITHIUM_NIOBATE_ORDINARY_INDEX, LITHIUM_NIOBATE_EXTRAORDINARY_INDEX)
       for entry, axis in ((LITHIUM_NIOBATE_X_CUT_DISPERSIVE, 'x'), (LITHIUM_NIOBATE_Z_CUT_DISPERSIVE, 'z'),
                           (LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION_DISPERSIVE, 'y'))},
    **{entry.name: _axis_formulas(axis, LITHIUM_TANTALATE_ORDINARY_INDEX, LITHIUM_TANTALATE_EXTRAORDINARY_INDEX)
       for entry, axis in ((LITHIUM_TANTALATE_X_CUT_DISPERSIVE, 'x'), (LITHIUM_TANTALATE_Z_CUT_DISPERSIVE, 'z'))},
    ALUMINUM_NITRIDE_Z_CUT_DISPERSIVE.name: _axis_formulas('z', ALUMINUM_NITRIDE_ORDINARY_INDEX,
                                                           ALUMINUM_NITRIDE_EXTRAORDINARY_INDEX),
    KDP_Z_CUT_DISPERSIVE.name: _axis_formulas('z', KDP_ORDINARY_INDEX, KDP_EXTRAORDINARY_INDEX),
    ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_DISPERSIVE.name: _axis_formulas('z', ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_INDEX,
                                                                   ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_INDEX),
    GALLIUM_SELENIDE_Z_CUT_DISPERSIVE.name: _axis_formulas('z', GALLIUM_SELENIDE_ORDINARY_INDEX,
                                                           GALLIUM_SELENIDE_EXTRAORDINARY_INDEX),
}
