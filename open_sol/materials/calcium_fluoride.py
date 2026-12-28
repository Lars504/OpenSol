"""Library material CALCIUM_FLUORIDE: CaF2 crystal (cubic, isotropic) at 1.55 um from the Malitson 1963 Sellmeier
formula (0.23-9.7 um table for nk_fit), with thermal, elastic, DC and helium film data and the absorption of polished
resonators."""
from ._base import Material, absorption_conductivity, quality_factor_absorption
from .index_formulas import IndexFormula, sellmeier

# I. H. Malitson, "A redetermination of some optical properties of calcium fluoride", Appl. Opt. 2, 1103 (1963):
# B and the resonance wavelengths [um] (C = wavelength^2), 24 C
CALCIUM_FLUORIDE_INDEX = IndexFormula(
    sellmeier(1.0, ((0.5675888, 0.050263605 ** 2), (0.4710914, 0.1003909 ** 2), (3.8484723, 34.649040 ** 2))),
    0.23, 9.7, 'Malitson, Appl. Opt. 2, 1103 (1963), 24 C')

# Intrinsic Q at 1.555 um of a polished disk (scattering in it, so the absorption is at most this): arXiv:1603.07305
# (2016). At 1.064 um the crystal reaches Q 1.2e10 (arXiv:0911.1178).
CALCIUM_FLUORIDE_Q = 1.8e9

CALCIUM_FLUORIDE = Material(
    name='calcium_fluoride',
    optical=dict(eps_r=CALCIUM_FLUORIDE_INDEX.permittivity(),   # n = 1.4260 at 1.55 um
                 sigma_e=absorption_conductivity(
                     quality_factor_absorption(CALCIUM_FLUORIDE_Q, CALCIUM_FLUORIDE_INDEX.permittivity(), 1.555e-6),
                     CALCIUM_FLUORIDE_INDEX.permittivity())),
    # typical crystal-supplier data (room temperature); dndT is a visible-band value
    thermal=dict(k=9.71, rho=3180.0, cp_=854.0, dndT=-1.06e-5, alpha=1.885e-5),
    mechanical=dict(youngs_modulus=7.58e10, poisson_ratio=0.26),
    electrical=dict(eps_dc=6.76),
    film=dict(alpha_vdw=2.2e-24),   # helium-4 film, not retarded; source, convention: silica.py
    description='Calcium fluoride (CaF2) single crystal, cubic (optically isotropic), transparent over its 0.23-9.7 um '
                'formula range. sigma_e: at most 3.2e-3 1/m at 1.55 um, the loss of a polished disk of bulk crystal '
                '(Q 1.8e9, arXiv:1603.07305). eps_r from the Malitson 1963 Sellmeier formula (24 C, n_d 1.4338); its '
                'table (formula '
                'values, k = 0) serves an nk_fit entry. Thermal, elastic and DC (1 MHz) data are typical crystal '
                'supplier values; dndT (negative) is a visible-band value. Cubic crystal: the '
                'isotropic elastic data ignore its anisotropy. alpha_vdw: helium-4 film, Baker et al. 2016.',
    summary='Calcium fluoride crystal, a low-index window and lens material from the ultraviolet to the mid '
            'infrared: refractive index 1.426 at 1550 nm, with the tiny loss of polished crystals.\n\n'
            'For other wavelengths (230 nm to 9.7 micrometres) add a tabulated-data fit pole.',
    nk_table=CALCIUM_FLUORIDE_INDEX.nk_table(),
)
