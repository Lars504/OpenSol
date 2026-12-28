"""Library materials INDIUM_PHOSPHIDE (InP at 1.55 um from the Pettit and Turner 1965 Sellmeier formula, 0.95-10 um
table for nk_fit, with thermal, elastic and drift-diffusion data) and its variant INDIUM_PHOSPHIDE_633NM (visible light,
which InP absorbs: Aspnes and Studna 1983 n, k table, 0.207-0.827 um)."""
from ._base import Material, NonlinearData, ThirdOrderData, variant
from .index_formulas import IndexFormula, sellmeier
from .nk_data import INDIUM_PHOSPHIDE_ASPNES_1983

# band edges at 300 K [eV] (Ioffe): the InGaAs(P) entries place theirs against these (ingaasp.lattice_matched_affinity)
INDIUM_PHOSPHIDE_GAP = 1.344
INDIUM_PHOSPHIDE_AFFINITY = 4.38

# G. D. Pettit and W. J. Turner, "Refractive index of InP", J. Appl. Phys. 36, 2081 (1965): A, B and the resonance
# wavelengths [um] (C = wavelength^2), room temperature
INDIUM_PHOSPHIDE_INDEX = IndexFormula(
    sellmeier(7.255, ((2.316, 0.6263 ** 2), (2.765, 32.935 ** 2))), 0.95, 10.0,
    'Pettit and Turner, J. Appl. Phys. 36, 2081 (1965), room temperature')
INDIUM_PHOSPHIDE_NONLINEAR = NonlinearData(chi3=ThirdOrderData(
    n2=1.8e-17, tpa_beta=0.0, wavelength=2.0e-6, index=round(INDIUM_PHOSPHIDE_INDEX.index(2.0e-6), 4),
    uncertainty='a single source (2.4e-17 m^2/W at 3.9 um there); sources for GaAs differ by nearly a factor of two',
    reference='Ensley and Bambha, Opt. Express 27, 37940 (2019), 2.0 um, 100 fs Z-scan',
    half_gap_wavelength=1.845e-6))   # 2 h c / 1.344 eV

INDIUM_PHOSPHIDE = Material(
    name='indium_phosphide',
    optical=dict(eps_r=INDIUM_PHOSPHIDE_INDEX.permittivity()),   # n = 3.1649 at 1.55 um
    # Ioffe semiconductor database (300 K)
    thermal=dict(k=68.0, rho=4810.0, cp_=310.0, alpha=4.6e-6),
    # isotropic (Hill) average of the cubic c11 101.1, c12 56.1, c44 45.6 GPa (Ioffe)
    mechanical=dict(youngs_modulus=8.87e10, poisson_ratio=0.292),
    # drift_diffusion: n_i at 300 K, low-doping mobilities, radiative B (Ioffe; lifetimes are device-specific: unset);
    # band data at 300 K (sqrt(N_c N_v) exp(-E_g / 2 kT) = 1.29e13, consistent with n_i), S / Si / Sn donors, Zn
    # acceptors
    electrical=dict(eps_dc=12.5, n_intrinsic=1.3e13, mobility_n=0.54, mobility_p=0.02,
                    radiative_recombination=1.2e-16, dos_conduction=5.7e23, dos_valence=1.1e25,
                    electron_affinity=INDIUM_PHOSPHIDE_AFFINITY, band_gap=INDIUM_PHOSPHIDE_GAP,
                    donor_ionization_energy=0.0057, acceptor_ionization_energy=0.035,
                    # temperature_laws: Varshni gap (Vurgaftman et al., J. Appl. Phys. 89, 5815 (2001)); lattice-
                    # mobility exponents as tabulated in V. Palankovski, thesis, TU Wien (2000), not checked further
                    varshni_a=3.63e-4, varshni_b=162.0, mobility_n_exponent=1.9, mobility_p_exponent=1.2),
    description='Undoped indium phosphide at 1.55 um; no measured absorption was found (set sigma_e for your '
                'sample); transparent below the 1.34 eV gap (above about 0.92 um). eps_r from the Pettit and Turner '
                '1965 Sellmeier formula (room temperature, 0.95-10 um); '
                'its table (formula values, k = 0) serves an nk_fit entry and refuses fit ranges below 0.95 um, where '
                'InP absorbs (absorbing data, 0.207-0.827 um: indium_phosphide_633nm). No dndT (about 2e-4 1/K near '
                '1.55 um: set it from a measurement for thermo-optic models). Thermal, DC and drift-diffusion data '
                '(300 K, lightly doped mobilities, radiative recombination) from the Ioffe semiconductor database; no '
                'sigma_dc (set it for doped InP). Band edges (affinity, gap, densities of states, ionisation '
                'energies of S / Si / Sn donors and Zn acceptors) from the same database, for band_model '
                'band_edges: heterojunctions with in53_ga47_as and the ingaasp_* entries, whose affinities are set '
                'against this one. Auger (feature auger_recombination): about 9e-43 m^6/s (Ioffe). Elastic data: an '
                'isotropic average of the cubic crystal.',
    summary='Indium phosphide, the substrate of telecom lasers, at 1550 nm: refractive index 3.165 at every '
            'wavelength, its small absorption not known here; it absorbs strongly below about 920 nm.\n\n'
            'For other wavelengths (950 nm to 10 micrometres) add a tabulated-data fit pole; for visible light use '
            'indium_phosphide_633nm. Undoped: set an electrical conductivity for doped material.',
    nk_table=INDIUM_PHOSPHIDE_INDEX.nk_table(),
    nonlinear=INDIUM_PHOSPHIDE_NONLINEAR,
)

INDIUM_PHOSPHIDE_633NM_WAVELENGTH = 633e-9   # [m]: the wavelength of this entry's optical dict

INDIUM_PHOSPHIDE_633NM = variant(
    INDIUM_PHOSPHIDE, 'indium_phosphide_633nm', 'optical data for visible light, which it absorbs',
    'Undoped indium phosphide above its 1.34 eV gap: eps_r and sigma_e at 633 nm, NOT at 1.55 um, where the crystal is '
    'transparent (indium_phosphide), from the ellipsometric n, k table of Aspnes and Studna 1983 (undoped, room '
    'temperature, 0.207-0.827 um). At another wavelength override both with table values (eps_r = n^2 - k^2, sigma_e = '
    '2 n k omega eps0; materials.INDIUM_PHOSPHIDE_633NM.nk_table.optical(wavelength)); an nk_fit entry serves a '
    'broadband model. The table ends at 1.5 eV: the band edge between 0.827 and 0.95 um is in neither entry. Doping '
    'shifts and broadens the edge (not modelled). No nonlinear data: those of indium_phosphide hold for light below '
    'half the gap.',
    'Indium phosphide for visible light, which it absorbs within a fraction of a micrometre, with its optical values '
    'at 633 nm. For telecom wavelengths, where it is transparent, use indium_phosphide.\n\n'
    'For other wavelengths (207 to 827 nm) add a tabulated-data fit pole.',
    optical=INDIUM_PHOSPHIDE_ASPNES_1983.optical(INDIUM_PHOSPHIDE_633NM_WAVELENGTH),   # n = 3.536, k = 0.307
    absorption_wavelength=INDIUM_PHOSPHIDE_633NM_WAVELENGTH,
    nk_table=INDIUM_PHOSPHIDE_ASPNES_1983,
    nonlinear=None,
)
