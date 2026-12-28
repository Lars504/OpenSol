"""Library materials INGAASP_GAP_1100NM / INGAASP_GAP_1300NM: InGaAsP lattice-matched to InP with its gap at 1.1 / 1.3
um (guiding / confinement layers), transparent at 1.55 um (index_formulas.broberg_ingaasp, any composition), and the
band edges, masses and static permittivity of the alloy series by arsenic fraction (in53_ga47_as and InP share them)."""
import math

from ..core.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, HBAR, K_B
from ._base import Material
from .index_formulas import (REFERENCE_WAVELENGTH, broberg_ingaasp, ingaasp_arsenic_fraction,
                             ingaasp_gallium_fraction, ingaasp_gap)
from .indium_phosphide import INDIUM_PHOSPHIDE_AFFINITY, INDIUM_PHOSPHIDE_GAP

# S. R. Forrest, P. H. Schmidt, R. B. Wilson and M. L. Kaplan, "Relationship between the conduction-band
# discontinuities and band-gap differences of InGaAsP/InP heterojunctions", Appl. Phys. Lett. 45, 1199 (1984):
# Delta E_c = 0.39 Delta E_g for every lattice-matched composition from InP to In(0.53)Ga(0.47)As (type I)
CONDUCTION_BAND_SHARE = 0.39
_TEMPERATURE = 300.0


def lattice_matched_affinity(band_gap):
    """Electron affinity [eV] of an alloy lattice-matched to InP from its gap [eV]: that of library InP (4.38) plus the
    conduction band offset 0.39 (E_g,InP - E_g) of Forrest 1984, so the band_edges model gets the measured offsets."""
    return INDIUM_PHOSPHIDE_AFFINITY + CONDUCTION_BAND_SHARE * (INDIUM_PHOSPHIDE_GAP - float(band_gap))


def densities_of_states(arsenic_fraction):
    """(N_c, N_v) [1/m^3] at 300 K of In(1-x)Ga(x)As(y)P(1-y) lattice-matched to InP, 2 (m k T / 2 pi hbar^2)^1.5 of its
    band edge masses (light and heavy holes added)."""
    # masses / m_0 as given by F. Fiedler and A. Schlachetzki, Solid-State Electron. 30, 73 (1987)
    y = float(arsenic_fraction)
    electron = 0.07 - 0.0308 * y
    heavy_hole = 0.6 - 0.218 * y + 0.07 * y * y
    light_hole = 0.12 - 0.078 * y + 0.002 * y * y
    free = 2.0 * (ELECTRON_MASS * K_B * _TEMPERATURE / (2.0 * math.pi * HBAR ** 2)) ** 1.5   # 2.51e25 1/m^3
    return free * electron ** 1.5, free * (heavy_hole ** 1.5 + light_hole ** 1.5)


def _band_data(arsenic_fraction):
    """Electrical properties the composition fixes: static permittivity, gap, affinity, N_c, N_v and their n_i."""
    y = float(arsenic_fraction)
    gap = ingaasp_gap(y)
    conduction, valence = densities_of_states(y)
    thermal_energy = K_B * _TEMPERATURE / ELEMENTARY_CHARGE   # [eV]
    intrinsic = math.sqrt(conduction * valence) * math.exp(-gap / (2.0 * thermal_energy))
    return dict(eps_dc=round(12.5 + 1.44 * y, 2),   # Ioffe semiconductor database, 300 K
                band_gap=round(gap, 4), electron_affinity=round(lattice_matched_affinity(gap), 4),
                dos_conduction=float(f'{conduction:.3g}'), dos_valence=float(f'{valence:.3g}'),
                n_intrinsic=float(f'{intrinsic:.3g}'))


def _entry(gap_wavelength_nm, mobility_n, mobility_p, radiative, auger_text, index_text, use_text):
    """(Material, IndexFormula) of the lattice-matched alloy with its gap at gap_wavelength_nm."""
    y = ingaasp_arsenic_fraction(gap_wavelength_nm * 1e-9)
    x = ingaasp_gallium_fraction(y)
    formula = broberg_ingaasp(y)
    gap = ingaasp_gap(y)
    offset = lattice_matched_affinity(gap) - INDIUM_PHOSPHIDE_AFFINITY
    range_text = f'{formula.wavelength_min_um:.3f}-{formula.wavelength_max_um:.2f}'
    material = Material(
        name=f'ingaasp_gap_{gap_wavelength_nm}nm',
        optical=dict(eps_r=formula.permittivity()),   # at 1.55 um
        electrical=dict(_band_data(y), mobility_n=mobility_n, mobility_p=mobility_p,
                        radiative_recombination=radiative, donor_ionization_energy=0.003,
                        acceptor_ionization_energy=0.035),
        description=f'Undoped In({1.0 - x:.3f})Ga({x:.3f})As({y:.3f})P({1.0 - y:.3f}), lattice-matched to InP, gap '
                    f'{gap:.3f} eV = {gap_wavelength_nm / 1000:g} um (Nahory et al. 1978): {use_text}. The name gives '
                    'the gap wavelength; the optical data are for 1.55 um; no measured absorption was found (set '
                    'sigma_e for your sample). eps_r from the modified single '
                    'oscillator of Broberg and Lindgren 1984 (room temperature), valid only below the gap: '
                    f'{range_text} um here, refused outside; its table (formula values, k = 0) serves an nk_fit entry. '
                    f'{index_text} Other compositions: materials.index_formulas.broberg_ingaasp(y)'
                    '.permittivity(lambda), y from ingaasp_arsenic_fraction(gap wavelength). No absorbing data (above '
                    'the gap set eps_r and sigma_e yourself). Drift-diffusion data at 300 K: gap as above; N_c, N_v '
                    'from the band edge masses (Fiedler and Schlachetzki 1987) and n_i from them; the electron '
                    'affinity puts 39 % of the gap difference to library indium_phosphide into the conduction band '
                    f'(Forrest et al. 1984: {offset * 1e3:.0f} meV here), as for in53_ga47_as, so use the three '
                    'together in band_model band_edges; mobilities (light doping) from the interpolation of Sotoodeh '
                    'et al., J. Appl. Phys. 87, 2890 (2000); eps_dc, radiative recombination (nearest tabulated '
                    'composition), donor (Si, S, Sn) and acceptor (Mg) energies from the Ioffe semiconductor database. '
                    f'{auger_text} Lifetimes unset (device-specific). No thermal or elastic data, no dndT.',
        summary='Indium gallium arsenide phosphide matched to indium phosphide, transparent beyond about '
                f'{gap_wavelength_nm} nm: refractive index {formula.index(REFERENCE_WAVELENGTH):.3f} at 1550 nm and no '
                f'loss. Used as {use_text}.\n\n'
                f'For other wavelengths ({range_text} micrometres) add a tabulated-data fit pole. It also holds '
                'semiconductor data, undoped.',
        nk_table=formula.nk_table(),
    )
    return material, formula


# mobilities [m^2/(V s)]: Sotoodeh 2000, (y mu_InGaAs(x) + (1 - y) mu_InGaP(x)) / (1 + 6 y (1 - y)) of the maximum
# (undoped) mobilities, each quadratic in x through InAs 34000 / 530, In(0.53)Ga(0.47)As 14000 / 320, GaAs 9400 / 491.5
# and InP 5200 / 170, In(0.49)Ga(0.51)P 4300 / 150, GaP 152 / 147 (electrons / holes, cm^2/(V s)): 5200 / 107 at y =
# 0.327 and 5914 / 117 at y = 0.613
_INDEX_SCATTER = 'Other index models of the alloy (Adachi 1982, Henry 1985) agree within 0.01 at 1.55 um.'
INGAASP_GAP_1100NM, INGAASP_GAP_1100NM_INDEX = _entry(
    1100, 0.52, 0.0107, 1.2e-16,
    'Auger (feature auger_recombination): about 1.1e-43 m^6/s at y = 0.24 (Ioffe), steeply rising with y.',
    _INDEX_SCATTER, 'the guiding layer of indium phosphide modulators and passive waveguides')
INGAASP_GAP_1300NM, INGAASP_GAP_1300NM_INDEX = _entry(
    1300, 0.59, 0.0117, 1.1e-16,
    'Auger (feature auger_recombination): about 2.9e-42 m^6/s at y = 0.6 (Ioffe).',
    _INDEX_SCATTER + ' Measurements of neighbouring compositions lie 0.02-0.04 above this formula (Bernard et al., J. '
    'Opt. Soc. Am. B 35, C25 (2018): 3.391 at y = 0.55, 3.445 at y = 0.70, 1.55 um): use a measured index where mode '
    'counts or gratings depend on it.',
    'the confinement layer of 1550 nm lasers and the core of strongly guiding waveguides')
