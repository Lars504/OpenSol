"""Library material IN89_GA11_AS24_P76_980NM: the alloy In(0.89)Ga(0.11)As(0.24)P(0.76), lattice-matched to InP, at 980
nm, where it absorbs, from the Adachi 1989 model dielectric function (207-1036 nm n, k table for nk_fit)."""
from ._base import Material
from .nk_data import INGAASP_Y24_ADACHI_1989

INGAASP_WAVELENGTH = 980e-9   # [m]: the wavelength of this entry's optical dict

IN89_GA11_AS24_P76_980NM = Material(
    name='in89_ga11_as24_p76_980nm',
    optical=INGAASP_Y24_ADACHI_1989.optical_at(INGAASP_WAVELENGTH),   # n = 3.439, k = 0.129
    description='In(1-x)Ga(x)As(y)P(1-y) with y = 0.24, x = 0.11, lattice-matched to InP, gap 1.18 eV (1.05 um), '
                'absorbing: optical data at 980 nm, NOT at 1.55 um, where this alloy is transparent. eps_r and '
                'sigma_e (the absorption, exact at 980 nm only) from the model dielectric function of Adachi 1989 '
                '(room temperature, undoped): calculated values, not a measurement; the same model of InP is up to '
                'about 25 % off the measured absorption (Aspnes and Studna 1983) at 400-800 nm. The table (207-1036 '
                'nm) serves an nk_fit entry and stops at the gap: below it the model gives a false absorption tail, '
                'so no transparent data are held here. Other compositions have another gap: this entry is no stand-in '
                'for the 1.3 or 1.55 um alloys. No thermal, elastic, DC or drift-diffusion data.',
    summary='Indium gallium arsenide phosphide matched to indium phosphide, with a band gap at 1050 nm, for light it '
            'absorbs; its optical values are those at 980 nm and come from a model, not a measurement.\n\n'
            'For other wavelengths (207 to 1036 nm) add a tabulated-data fit pole. The alloys of 1300 and 1550 nm '
            'lasers have another composition and absorb differently.',
    nk_table=INGAASP_Y24_ADACHI_1989,
)
