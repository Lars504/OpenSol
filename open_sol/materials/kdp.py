"""Library material KDP_Z_CUT_1064NM: potassium dihydrogen phosphate (KDP, class -42m), optic axis along z, at 1.064 um
from the Zernike 1964 formulas (n_o, n_e), with its second-order coefficients; optical data only."""
from ._base import Material, NonlinearData, SecondOrderData
from .index_formulas import IndexFormula

KDP_WAVELENGTH = 1.064e-6   # [m]: wavelength of the optical dict (the formulas end at 1.529 um)


KDP_INFRARED_RESONANCE = 400.0   # [um^2]: of the infrared term, the same in both formulas


def _zernike(constant, ultraviolet, resonance, infrared):
    """n^2(wavelength [um]) = constant + ultraviolet / (lambda^2 - resonance) + infrared lambda^2 / (lambda^2 -
    KDP_INFRARED_RESONANCE)."""
    def n_squared(wavelength):
        square = wavelength * wavelength
        return constant + ultraviolet / (square - resonance) + infrared * square / (square - KDP_INFRARED_RESONANCE)
    return n_squared


# F. Zernike Jr., "Refractive indices of ammonium dihydrogen phosphate and potassium dihydrogen phosphate between 2000 A
# and 1.5 u", J. Opt. Soc. Am. 54, 1215 (1964), 24.8 C; coefficients as quoted by refractiveindex.info
KDP_ORDINARY_COEFFICIENTS = (2.259276, 0.01008956, 0.0129426, 13.00522)   # the arguments of _zernike
KDP_EXTRAORDINARY_COEFFICIENTS = (2.132668, 0.008637494, 0.0122810, 3.2279924)
KDP_ORDINARY_INDEX = IndexFormula(_zernike(*KDP_ORDINARY_COEFFICIENTS), 0.2138, 1.529,
                                  'Zernike, J. Opt. Soc. Am. 54, 1215 (1964), ordinary, 24.8 C')
KDP_EXTRAORDINARY_INDEX = IndexFormula(_zernike(*KDP_EXTRAORDINARY_COEFFICIENTS), 0.2138, 1.529,
                                       'Zernike, J. Opt. Soc. Am. 54, 1215 (1964), extraordinary, 24.8 C')

KDP_Z_CUT_1064NM = Material(
    name='kdp_z_cut_1064nm',
    # n_o = 1.4938 in plane (E_x, E_y), n_e = 1.4599 along the optic axis z (E_z)
    optical=dict(eps_r=KDP_ORDINARY_INDEX.permittivity(KDP_WAVELENGTH),
                 eps_zz=KDP_EXTRAORDINARY_INDEX.permittivity(KDP_WAVELENGTH)),
    description='Potassium dihydrogen phosphate (KH2PO4, KDP) at 1.064 um and 24.8 C, optic axis along z: eps_zz = '
                'n_e^2 is seen by E_z, eps_r = n_o^2 by E_x / E_y. No measured absorption was found (set sigma_e for '
                'your sample); KDP starts to absorb above about 1.2 um. '
                'n_o and n_e from the Zernike 1964 formulas (0.2138-1.529 um; coefficients as quoted by '
                'refractiveindex.info). Non-dispersive: for another wavelength (the second harmonic at 532 nm), a '
                'group index or frequency conversion use kdp_z_cut_dispersive. No table (an nk_fit '
                'entry would drop eps_zz). Optical data only: no thermal, elastic, piezoelectric or DC data.',
    summary='KDP (potassium dihydrogen phosphate) crystal at 1064 nm with its crystal axis along z: refractive index '
            '1.494 for the electric field in the plane, 1.460 along z, its absorption not known here.\n\n'
            'Carries its second-order coefficient for frequency doubling.',
    # d14 = d36 by Kleinman symmetry
    nonlinear=NonlinearData(chi2=SecondOrderData(
        '-42m', {'d14': 0.38e-12, 'd36': 0.38e-12}, wavelength=1.064e-6, optic_axis='z',
        uncertainty='better than 10 % after its authors; other sources give 0.39e-12 to 0.44e-12 m/V',
        reference='d36: Eckardt et al., IEEE J. Quantum Electron. 26, 922 (1990), 1.064 um')),
)
