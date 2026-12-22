"""Library material IN53_GA47_AS: InGaAs lattice-matched to InP, the absorber of 1.0-1.65 um photodiodes, at 1.55 um
with its Adachi 1989 n, k table (0.81-1.65 um), thermal data and complete drift-diffusion data."""
from ._base import Material
from .index_formulas import REFERENCE_WAVELENGTH
from .ingaasp import lattice_matched_affinity
from .nk_data import INGAAS_ADACHI_1989

# Absorption at 1.55 um: the table gives (linear between its 1.528 and 1.586 um rows) k = 0.0764, alpha = 4 pi k /
# lambda = 6.19e3 1/cm; values quoted for real layers are 6.8e3 (0.68 1/um, the common one) to 8e3 1/cm
# (arXiv:2612.15813): the entry is 10-20 % low.
IN53_GA47_AS_GAP = 0.74   # [eV] at 300 K (Goetz et al. 1983, as quoted by Ioffe)

IN53_GA47_AS = Material(
    name='in53_ga47_as',
    optical=INGAAS_ADACHI_1989.optical(REFERENCE_WAVELENGTH),   # n = 3.531, k = 0.0764 at 1.55 um
    # Ioffe semiconductor database (300 K)
    thermal=dict(k=5.0, rho=5500.0, cp_=300.0, alpha=5.66e-6),
    # drift_diffusion: Ioffe semiconductor database, 300 K (n_i of Paul et al. 1991; upper-limit mobilities of pure
    # layers; Si / Sn donors, Mg acceptors); lifetimes are device-specific: unset. Affinity from the band offset to InP,
    # not Ioffe's 4.5 eV (which would halve the offset).
    electrical=dict(eps_dc=13.9, n_intrinsic=6.3e17, mobility_n=1.2, mobility_p=0.03,
                    radiative_recombination=0.96e-16, dos_conduction=2.1e23, dos_valence=7.7e24,
                    band_gap=IN53_GA47_AS_GAP, electron_affinity=round(lattice_matched_affinity(IN53_GA47_AS_GAP), 4),
                    donor_ionization_energy=0.005, acceptor_ionization_energy=0.025),
    description='Undoped In(0.53)Ga(0.47)As, lattice-matched to InP, the absorber of 1.0-1.65 um photodiodes: eps_r '
                'and sigma_e at 1.55 um from its n, k table (Adachi 1989 model dielectric function, room temperature, '
                '0.81-1.65 um). alpha = 6.2e3 1/cm at 1.55 um, 10-20 % below measured layers (6.8e3-8e3 1/cm), and n = '
                '3.53 where others give 3.53-3.6: for a quantitative responsivity set eps_r and sigma_e from a '
                'measurement (sigma_e = eps0 c0 n alpha). The table ends at the gap: beyond 1.65 um the model has a '
                'spurious tail of about 1000 1/cm where the crystal is transparent (those rows are left out). At '
                'another wavelength override both values with those of the table '
                '(materials.IN53_GA47_AS.nk_table.optical(wavelength)); an nk_fit entry serves a broadband model. '
                'Drift-diffusion data at 300 K (Ioffe semiconductor database, mobilities of pure layers) complete for '
                'every carrier model. The electron affinity puts 39 % of the gap difference to library '
                'indium_phosphide into the conduction band (Forrest et al., Appl. Phys. Lett. 45, 1199 (1984)): '
                'offsets 0.236 eV (conduction) and 0.368 eV (valence), as for the ingaasp_* entries. band_model '
                'band_edges gets n_i = 7.7e17 from N_c, N_v and the gap, 23 % above the quoted n_intrinsic (dark '
                'currents ~n_i^2 differ by 1.5). The mid-gap SRH lifetime is device-specific and unset (1e-6 s then). '
                'Features: Auger about 7e-41 m^6/s (Ioffe, one coefficient); hole saturation velocity 4.8e4 m/s (Hill '
                'et al., Appl. Phys. Lett. 50, 1260 (1987)); doping dependence as caughey_thomas with (minimum, '
                'maximum mobility, reference density, exponent) 0.03, 1.4 m^2/(V s), 1.3e23 1/m^3, 0.48 for electrons '
                'and 0.001, 0.032, 4.9e23, 0.403 for holes (Sotoodeh et al., J. Appl. Phys. 87, 2890 (2000)). No '
                'elastic data, no dndT. Thermal data from Ioffe.',
    summary='Indium gallium arsenide matched to indium phosphide, the absorber of telecom photodiodes, at 1550 nm: '
            'refractive index 3.53 and an absorption length of about 1.6 micrometres. It also holds the semiconductor '
            'data.\n\n'
            'For other wavelengths (810 to 1650 nm) add a tabulated-data fit pole. Real layers absorb 10 to 20 percent '
            'more at 1550 nm.',
    nk_table=INGAAS_ADACHI_1989,
)
