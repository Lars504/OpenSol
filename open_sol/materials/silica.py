"""Library material SILICA: fused silica at 1.55 um (n = 1.444, lossless, non-dispersive) with thermal, elastic,
photoelastic and DC data and its Malitson 1965 formula table."""
from ..core.raman import SILICA_RAMAN_FRACTION, SILICA_RAMAN_TIMES
from ._base import Material, NonlinearData, RamanData, StrengthData, ThirdOrderData
from .index_formulas import IndexFormula, sellmeier

# I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica", J. Opt. Soc. Am. 55, 1205
# (1965): B and the resonance wavelengths [um] (C = wavelength^2), 20 C; `dispersive` builds poles from the terms
SILICA_ULTRAVIOLET_TERMS = ((0.6961663, 0.0684043 ** 2), (0.4079426, 0.1162414 ** 2))
SILICA_INFRARED_TERM = (0.8974794, 9.896161 ** 2)
SILICA_INDEX = IndexFormula(sellmeier(1.0, (*SILICA_ULTRAVIOLET_TERMS, SILICA_INFRARED_TERM)), 0.21, 3.71,
                            'Malitson, J. Opt. Soc. Am. 55, 1205 (1965), 20 C')
SILICA_NONLINEAR = NonlinearData(chi3=ThirdOrderData(
    n2=2.42e-20, tpa_beta=0.0, wavelength=1.55e-6, index=1.444,
    uncertainty='about 10-15 % between sources (Milam, Appl. Opt. 37, 546 (1998), assesses (2.74 +- 0.17)e-20 m^2/W at '
                '1.053 um); doped fibre glass differs',
    reference='Flom et al., Appl. Opt. 54, F123 (2015), 1.55 um, 97 fs Z-scan'), raman=RamanData(
    fraction=SILICA_RAMAN_FRACTION, times=SILICA_RAMAN_TIMES,
    uncertainty='published fractions run from about 0.15 to 0.25; one damped oscillator for a broad, structured '
                'spectrum: right near the 13.2 THz peak to some 10 %, too weak below about 5 THz and without the '
                'shoulder at 15 THz',
    reference='fraction: Stolen et al., J. Opt. Soc. Am. B 6, 1159 (1989); times: Blow and Wood, IEEE J. Quantum '
              'Electron. 25, 2665 (1989)'))

SILICA = Material(
    name='silica',
    optical=dict(eps_r=2.085),   # n = 1.444 at 1.55 um (Malitson 1.44402)
    thermal=dict(k=1.38, rho=2200.0, cp_=746.0, dndT=1.0e-5, alpha=5.5e-7),
    mechanical=dict(youngs_modulus=7.3e10, poisson_ratio=0.17, photoelastic_p11=0.121, photoelastic_p12=0.270),
    electrical=dict(eps_dc=3.9),
    description='Fused silica (SiO2 glass), n = 1.444 lossless (about 1.46 in the visible), the same at every '
                'wavelength: silica_dispersive holds the dispersion (group index, spectra, other wavelengths). Its '
                'table (the Malitson 1965 Sellmeier formula, 20 C, 0.21-3.71 um, k = 0) serves an nk_fit entry. '
                'Elastic data of bulk fused silica (deposited oxide films are often softer, 60-70 GPa).',
    summary='Fused silica glass at 1550 nm: refractive index 1.444 at every wavelength, no loss, an electrical '
            'insulator.\n\n'
            "For group index, spectra or other wavelengths use 'silica_dispersive'.",
    nk_table=SILICA_INDEX.nk_table(),
    nonlinear=SILICA_NONLINEAR,
    strength=StrengthData(
        condition='plasma-deposited (PECVD) oxide film, 1 um thick, microtensile test at room temperature (mean '
                  'fracture stress)', tensile_strength=3.64e8,
        uncertainty='+- 57 MPa; thermal oxide and pristine glass surfaces are stronger, scratched bulk glass much '
                    'weaker, and moisture lowers the strength under a lasting load',
        reference='Sharpe et al. (2007), Society for Experimental Mechanics'),
)
