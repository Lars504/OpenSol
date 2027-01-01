"""Library material GALLIUM_SELENIDE_Z_CUT: epsilon-GaSe (class -6m2), optic axis along z, at 1.55 um from the Kato 2013
Sellmeier formulas (n_o, n_e), with its second-order coefficient; optical data only."""
from ._base import Material, NonlinearData, SecondOrderData
from .index_formulas import IndexFormula


def _kato(constant, ultraviolet, resonance, infrared, lattice):
    """n^2(wavelength [um]) = constant + ultraviolet / (lambda^2 - resonance) + infrared / (lambda^2 - lattice)."""
    def n_squared(wavelength):
        square = wavelength * wavelength
        return constant + ultraviolet / (square - resonance) + infrared / (square - lattice)
    return n_squared


# K. Kato, F. Tanno and N. Umemura, "Sellmeier and thermo-optic dispersion formulas for GaSe (Revisited)", Appl. Opt.
# 52, 2325 (2013), 20 C; coefficients as quoted by refractiveindex.info
GALLIUM_SELENIDE_ORDINARY_COEFFICIENTS = (10.6409, 0.3788, 0.1232, 7090.7, 2216.3)   # the arguments of _kato
GALLIUM_SELENIDE_EXTRAORDINARY_COEFFICIENTS = (8.2477, 0.2881, 0.1669, 4927.5, 1990.1)
GALLIUM_SELENIDE_ORDINARY_INDEX = IndexFormula(
    _kato(*GALLIUM_SELENIDE_ORDINARY_COEFFICIENTS), 0.8, 16.0,
    'Kato et al., Appl. Opt. 52, 2325 (2013), ordinary, 20 C')
GALLIUM_SELENIDE_EXTRAORDINARY_INDEX = IndexFormula(
    _kato(*GALLIUM_SELENIDE_EXTRAORDINARY_COEFFICIENTS), 0.8, 16.0,
    'Kato et al., Appl. Opt. 52, 2325 (2013), extraordinary, 20 C')

GALLIUM_SELENIDE_Z_CUT = Material(
    name='gallium_selenide_z_cut',
    # n_o = 2.7576 in plane (E_x, E_y), n_e = 2.4285 along the optic axis z (E_z)
    optical=dict(eps_r=GALLIUM_SELENIDE_ORDINARY_INDEX.permittivity(),
                 eps_zz=GALLIUM_SELENIDE_EXTRAORDINARY_INDEX.permittivity()),
    description='Gallium selenide (epsilon-GaSe, a layered crystal that cleaves perpendicular to its optic axis) at '
                '1.55 um and 20 C, optic axis along z: eps_zz = n_e^2 is seen by E_z, eps_r = n_o^2 by E_x / E_y. '
                'No measured absorption was found (set sigma_e for your sample); transparent from about 0.65 to 18 '
                'um. Bulk values: a film of a few layers differs. n_o and '
                'n_e from the Kato et al. 2013 formulas (used here from 0.8 to 16 um; coefficients as quoted by '
                'refractiveindex.info). Non-dispersive: for another wavelength, a group index or frequency '
                'conversion use gallium_selenide_z_cut_dispersive. No table (an nk_fit '
                'entry would drop eps_zz). Optical data only.',
    summary='Gallium selenide, a layered crystal for infrared and terahertz frequency conversion, at 1550 nm with its '
            'crystal axis along z: refractive index 2.758 for the electric field in the plane, 2.428 along z, no '
            'loss.\n\nCarries its second-order coefficient.',
    nonlinear=NonlinearData(chi2=SecondOrderData(
        '-6m2', {'d22': 54.0e-12}, wavelength=10.6e-6, optic_axis='z',
        uncertainty='quoted values lie between 37e-12 and 75e-12 m/V',
        reference="handbook value (Nikogosyan, 'Nonlinear Optical Crystals', 2005) and crystal suppliers, 10.6 um")),
)
