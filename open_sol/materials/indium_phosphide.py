"""Library materials INDIUM_PHOSPHIDE (InP at 1.55 um from the Pettit and Turner 1965 Sellmeier formula, 0.95-10 um
table for nk_fit) and INDIUM_PHOSPHIDE_633NM (absorbing InP, Aspnes and Studna 1983 n, k table 207-827 nm), with
thermal, elastic and drift-diffusion data."""
from ._base import Material
from .index_formulas import IndexFormula, sellmeier
from .nk_data import INDIUM_PHOSPHIDE_ASPNES_1983

# G. D. Pettit and W. J. Turner, "Refractive index of InP", J. Appl. Phys. 36, 2081 (1965): A, B and the resonance
# wavelengths [um] (C = wavelength^2), room temperature
INDIUM_PHOSPHIDE_INDEX = IndexFormula(
    sellmeier(7.255, ((2.316, 0.6263 ** 2), (2.765, 32.935 ** 2))), 0.95, 10.0,
    'Pettit and Turner, J. Appl. Phys. 36, 2081 (1965), room temperature')

INDIUM_PHOSPHIDE = Material(
    name='indium_phosphide',
    optical=dict(eps_r=INDIUM_PHOSPHIDE_INDEX.permittivity()),   # n = 3.1649 at 1.55 um
    # Ioffe semiconductor database (300 K)
    thermal=dict(k=68.0, rho=4810.0, cp_=310.0, alpha=4.6e-6),
    # isotropic (Hill) average of the cubic c11 101.1, c12 56.1, c44 45.6 GPa (Ioffe)
    mechanical=dict(youngs_modulus=8.87e10, poisson_ratio=0.292),
    # drift_diffusion: n_i at 300 K, low-doping mobilities, radiative B (Ioffe; lifetimes are device-specific: unset)
    electrical=dict(eps_dc=12.5, n_intrinsic=1.3e13, mobility_n=0.54, mobility_p=0.02,
                    radiative_recombination=1.2e-16),
    description='Undoped indium phosphide at 1.55 um, lossless (transparent below the 1.34 eV gap, i.e. above about '
                '0.92 um). eps_r from the Pettit and Turner 1965 Sellmeier formula (room temperature, 0.95-10 um); '
                'its table (formula values, k = 0) serves an nk_fit entry and refuses fit ranges below 0.95 um, where '
                'InP absorbs (absorbing data: library indium_phosphide_633nm). No dndT (about 2e-4 1/K near 1.55 um: '
                'set it from a measurement for thermo-optic models). Thermal, DC and drift-diffusion data (300 K, lightly doped '
                'mobilities, radiative recombination) from the Ioffe semiconductor database; no sigma_dc (set it for '
                'doped InP). Elastic data: an isotropic average of the cubic crystal.',
    summary='Indium phosphide, the substrate of telecom lasers, at 1550 nm: refractive index 3.165 at every '
            'wavelength and no loss; it absorbs below about 920 nm.\n\n'
            'For other wavelengths (950 nm to 10 micrometres) add a tabulated-data fit pole. Undoped: set an '
            'electrical conductivity for doped material.',
    nk_table=INDIUM_PHOSPHIDE_INDEX.nk_table(),
)

INDIUM_PHOSPHIDE_WAVELENGTH = 633e-9   # [m]: the wavelength of the absorbing entry's optical dict

INDIUM_PHOSPHIDE_633NM = Material(
    name='indium_phosphide_633nm',
    optical=INDIUM_PHOSPHIDE_ASPNES_1983.optical_at(INDIUM_PHOSPHIDE_WAVELENGTH),   # n = 3.536, k = 0.307
    # library indium_phosphide's (copies, so the two entries cannot drift)
    thermal=dict(INDIUM_PHOSPHIDE.thermal),
    mechanical=dict(INDIUM_PHOSPHIDE.mechanical),
    electrical=dict(INDIUM_PHOSPHIDE.electrical),
    description='Undoped indium phosphide above its 1.34 eV gap, absorbing: optical data at 633 nm, NOT at 1.55 um '
                '(library indium_phosphide is the transparent 1.55 um entry). eps_r and sigma_e (the absorption, '
                'exact at 633 nm only) from the ellipsometric n, k of Aspnes and Studna 1983 (undoped, room '
                'temperature); the table (207-827 nm) serves an nk_fit entry. It ends at 1.5 eV: the band edge '
                'between 827 and 950 nm is in neither entry. Doping shifts and reshapes the absorption edge (not '
                'modelled). Thermal, elastic, DC and drift-diffusion data as library indium_phosphide.',
    summary='Indium phosphide for visible and ultraviolet light, which it absorbs, with its optical values at 633 nm. '
            'For telecom wavelengths, where it is transparent, use indium_phosphide.\n\n'
            'For other wavelengths (207 to 827 nm) add a tabulated-data fit pole.',
    nk_table=INDIUM_PHOSPHIDE_ASPNES_1983,
)
