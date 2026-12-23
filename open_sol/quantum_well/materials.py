"""Band parameters of the quantum-well package: the Semiconductor record with its strained band edges (Pikus-Bir),
In(1-x)Ga(x)As(y)P(1-y) at any composition from the binaries InP, GaP, InAs and GaAs, and Al(x)Ga(1-x)As.

Data: I. Vurgaftman, J. R. Meyer and L. R. Ram-Mohan, "Band parameters for III-V compound semiconductors and their
alloys", J. Appl. Phys. 89, 5815 (2001): gaps (Varshni), offsets, masses, Luttinger parameters, Kane energies,
deformation potentials, elastic constants and the bowing of the four ternaries and of AlGaAs.

Quaternary: bilinear between the binaries minus the bowing of the four ternary edges,
    P(x, y) = (1-x)(1-y) P_InP + x(1-y) P_GaP + (1-x) y P_InAs + x y P_GaAs
              - x(1-x) [y C_GaInAs + (1-y) C_GaInP] - y(1-y) [x C_GaAsP + (1-x) C_InAsP],
exact on every ternary edge. Hole data interpolate the (001) masses 1 / (gamma1 -+ 2 gamma2) and gamma3 - gamma2, as the
paper recommends.

Strain on a (001) substrate, e = (a_substrate - a) / a (negative: compressive), e_zz = -2 (C12 / C11) e, Tr = 2 e +
e_zz:
    E_c = E_c0 + a_c Tr,   E_hh = E_v0 + a_v Tr - Q,   E_lh = E_v0 + a_v Tr + Q,   Q = -b (e - e_zz).
Sign of a_v: the shift of the valence edge itself (S. L. Chuang's a_v > 0 of these compounds). The paper lists the
opposite sign (its gap potential is a_c + a_v); the numbers below are converted. The split-off band is left out, so its
admixture to the strained light holes is too."""
import math
from dataclasses import dataclass

OFFSET_RULES = ('forrest', 'vurgaftman')   # ingaasp(offsets=...)
_ROOM_TEMPERATURE = 300.0


@dataclass(frozen=True)
class Semiconductor:
    """Band parameters of one bulk zincblende layer material, unstrained; dataclasses.replace overrides any of them.

    Energies in eV on one common scale for all materials of a stack; masses in free electron masses."""
    name: str
    band_gap: float            # direct gap [eV] at `temperature`
    valence_edge: float        # valence band edge [eV]; the conduction edge is valence_edge + band_gap
    electron_mass: float       # conduction band edge mass [m_0]
    gamma1: float              # Luttinger parameters [1]
    gamma2: float
    gamma3: float
    kane_energy: float         # E_P = 2 |<S|p_x|X>|^2 / m_0 [eV]: the strength of the optical transitions
    lattice_constant: float    # [m]
    a_c: float                 # shift of the conduction edge per unit volume strain [eV] (< 0)
    a_v: float                 # shift of the valence edge per unit volume strain [eV] (> 0: module header)
    b: float                   # shear deformation potential [eV] (< 0)
    c11: float                 # elastic constants [Pa]
    c12: float
    temperature: float = _ROOM_TEMPERATURE   # [K]; every layer of a stack must share it

    def __post_init__(self):
        for key, value in vars(self).items():
            if key != 'name' and not math.isfinite(value):
                raise ValueError(f"semiconductor '{self.name}': {key} must be finite, got {value!r}")
        for key in ('band_gap', 'electron_mass', 'kane_energy', 'lattice_constant', 'c11', 'temperature'):
            if getattr(self, key) <= 0.0:
                raise ValueError(f"semiconductor '{self.name}': {key} must be > 0, got {getattr(self, key)!r}")
        if self.gamma1 <= 2.0 * abs(self.gamma2) or self.gamma3 < 0.0:
            raise ValueError(f"semiconductor '{self.name}': the hole masses 1 / (gamma1 -+ 2 gamma2) must be positive "
                             f'and gamma3 >= 0, got gamma1 = {self.gamma1:g}, gamma2 = {self.gamma2:g}, gamma3 = '
                             f'{self.gamma3:g}')

    @property
    def conduction_edge(self):
        """Unstrained conduction band edge [eV]."""
        return self.valence_edge + self.band_gap

    def strain(self, substrate_lattice):
        """In-plane strain e of the layer grown on a substrate of that lattice constant [m] (negative: compressive)."""
        return float(substrate_lattice) / self.lattice_constant - 1.0

    def edges(self, substrate_lattice):
        """(conduction, heavy-hole, light-hole) band edges [eV] of the strained layer."""
        in_plane = self.strain(substrate_lattice)
        normal = -2.0 * self.c12 / self.c11 * in_plane
        volume = 2.0 * in_plane + normal
        shear = -self.b * (in_plane - normal)
        valence = self.valence_edge + self.a_v * volume
        return self.conduction_edge + self.a_c * volume, valence - shear, valence + shear


# ---- In(1-x)Ga(x)As(y)P(1-y) (Vurgaftman et al. 2001) ----
# columns InP, GaP, InAs, GaAs
_BINARIES = {
    'valence_edge': (-0.94, -1.27, -0.59, -0.80),         # [eV]
    'electron_mass': (0.0795, 0.13, 0.026, 0.067),
    'gamma1': (5.08, 4.05, 20.0, 6.98),
    'gamma2': (1.60, 0.49, 8.5, 2.06),
    'gamma3': (2.10, 1.25, 9.2, 2.93),
    'kane_energy': (20.7, 31.4, 21.5, 28.8),              # [eV]
    'lattice_constant': (5.8697e-10, 5.4505e-10, 6.0583e-10, 5.65325e-10),   # [m] at 300 K (used at every temperature)
    'a_c': (-6.0, -8.2, -5.08, -7.17),                    # [eV]
    'a_v': (0.6, 1.7, 1.00, 1.16),                        # [eV], sign of the module header
    'b': (-2.0, -1.6, -1.8, -2.0),                        # [eV]
    'c11': (101.1e9, 140.5e9, 83.29e9, 122.1e9),          # [Pa]
    'c12': (56.1e9, 62.03e9, 45.26e9, 56.6e9),
}
# bowing C of the ternaries GaInP, GaInAs, InAsP, GaAsP (P = linear - x (1 - x) C); zero where not listed. The light
# hole mass bowing 0.0202 reproduces the paper's own In(0.53)Ga(0.47)As parameters 11.01 / 4.18 / 4.84
_BOWING = {
    'band_gap': (0.65, 0.477, 0.10, 0.19),                # [eV]
    'valence_edge': (0.0, -0.38, 0.0, 0.0),               # [eV]
    'electron_mass': (0.051, 0.0091, 0.0, 0.0),
    'heavy_hole': (0.0, -0.145, 0.0, 0.0),                # (001) masses
    'light_hole': (0.0, 0.0202, 0.0, 0.0),
    'gamma_difference': (0.0, 0.481, 0.0, 0.0),           # gamma3 - gamma2
    'kane_energy': (0.0, -1.48, 0.0, 0.0),                # [eV]
    'a_c': (0.0, 2.61, 0.0, 0.0),                         # [eV]
}
INP_LATTICE_CONSTANT = _BINARIES['lattice_constant'][0]   # [m], the default substrate


def _binary_gaps(temperature):
    """Direct gaps [eV] of InP, GaP, InAs and GaAs at a temperature [K]."""
    def varshni(gap, alpha, beta):
        return gap - alpha * temperature ** 2 / (temperature + beta)
    gallium_phosphide = 2.886 + 0.1081 * (1.0 - 1.0 / math.tanh(164.0 / temperature))
    return (varshni(1.4236, 0.363e-3, 162.0), gallium_phosphide, varshni(0.417, 0.276e-3, 93.0),
            varshni(1.519, 0.5405e-3, 204.0))


def _interpolate(x, y, binaries, bowing=(0.0, 0.0, 0.0, 0.0)):
    """Quaternary value from (InP, GaP, InAs, GaAs) and the ternary bowings (GaInP, GaInAs, InAsP, GaAsP)."""
    indium_p, gallium_p, indium_as, gallium_as = binaries
    gainp, gainas, inasp, gaasp = bowing
    linear = ((1.0 - x) * (1.0 - y) * indium_p + x * (1.0 - y) * gallium_p + (1.0 - x) * y * indium_as
              + x * y * gallium_as)
    return (linear - x * (1.0 - x) * (y * gainas + (1.0 - y) * gainp)
            - y * (1.0 - y) * (x * gaasp + (1.0 - x) * inasp))


def ingaasp(gallium, arsenic, temperature=_ROOM_TEMPERATURE, band_gap=None, offsets='forrest', name=None):
    """Semiconductor of In(1-x)Ga(x)As(y)P(1-y), x = gallium, y = arsenic (InGaAs: y = 1), any lattice mismatch.

    band_gap: unstrained gap [eV] to use instead of the interpolated one (0.737 for In(0.53)Ga(0.47)As, 1.353 for InP at
    300 K; the interpolation is about 0.01 eV below the measured lattice-matched quaternaries: matched_ingaasp).
    offsets: 'forrest' puts 39 % of the unstrained gap difference to InP into the conduction band, as the library's
    ingaasp_* / in53_ga47_as entries do (measured for lattice-matched layers; strained ones extrapolate it);
    'vurgaftman' takes the valence band offsets of the paper (44 % for In(0.53)Ga(0.47)As on InP). Any other offset:
    dataclasses.replace(..., valence_edge=...). Only the gap follows the temperature [K]."""
    x, y, temperature = float(gallium), float(arsenic), float(temperature)
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f'ingaasp needs fractions 0-1, got gallium = {gallium!r}, arsenic = {arsenic!r}')
    if offsets not in OFFSET_RULES:
        raise ValueError(f"ingaasp offsets must be one of {', '.join(OFFSET_RULES)}, got {offsets!r}")
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f'ingaasp needs a temperature > 0 K, got {temperature!r}')
    gaps = _binary_gaps(temperature)
    gap = _interpolate(x, y, gaps, _BOWING['band_gap']) if band_gap is None else float(band_gap)
    values = {key: _interpolate(x, y, _BINARIES[key], _BOWING.get(key, (0.0,) * 4))
              for key in _BINARIES if not key.startswith('gamma')}
    gamma1, gamma2, gamma3 = (_BINARIES[key] for key in ('gamma1', 'gamma2', 'gamma3'))
    heavy = _interpolate(x, y, [1.0 / (g1 - 2.0 * g2) for g1, g2 in zip(gamma1, gamma2)], _BOWING['heavy_hole'])
    light = _interpolate(x, y, [1.0 / (g1 + 2.0 * g2) for g1, g2 in zip(gamma1, gamma2)], _BOWING['light_hole'])
    difference = _interpolate(x, y, [g3 - g2 for g2, g3 in zip(gamma2, gamma3)], _BOWING['gamma_difference'])
    values['gamma1'] = 0.5 * (1.0 / light + 1.0 / heavy)
    values['gamma2'] = 0.25 * (1.0 / light - 1.0 / heavy)
    values['gamma3'] = values['gamma2'] + difference
    if offsets == 'forrest':
        from ..materials.ingaasp import CONDUCTION_BAND_SHARE
        values['valence_edge'] = _BINARIES['valence_edge'][0] + (1.0 - CONDUCTION_BAND_SHARE) * (gaps[0] - gap)
    return Semiconductor(name=name or f'In({1.0 - x:.4g})Ga({x:.4g})As({y:.4g})P({1.0 - y:.4g})', band_gap=gap,
                         temperature=temperature, **values)


def indium_phosphide(temperature=_ROOM_TEMPERATURE):
    """Semiconductor of InP (the usual cladding and the default substrate)."""
    return ingaasp(0.0, 0.0, temperature, name='InP')


def matched_ingaasp(gap_wavelength, temperature=_ROOM_TEMPERATURE, offsets='forrest'):
    """Semiconductor of the InGaAsP lattice-matched to InP whose 300 K gap has the vacuum wavelength `gap_wavelength`
    [m] ('Q1.3' = 1.3e-6): composition and gap by the measured formulas of the material library
    (materials.index_formulas), moved to another temperature as the interpolated gap moves."""
    from ..materials.index_formulas import ingaasp_arsenic_fraction, ingaasp_gallium_fraction, ingaasp_gap
    y = ingaasp_arsenic_fraction(gap_wavelength)
    x = ingaasp_gallium_fraction(y)
    change = ingaasp(x, y, temperature).band_gap - ingaasp(x, y).band_gap
    return ingaasp(x, y, temperature, band_gap=ingaasp_gap(y) + change, offsets=offsets,
                   name=f'Q{float(gap_wavelength) * 1e6:.4g}')


# ---- Al(x)Ga(1-x)As (Vurgaftman et al. 2001), on the scale of ingaasp(offsets='vurgaftman') ----
_ALUMINIUM_ARSENIDE = {
    'valence_edge': -1.33, 'electron_mass': 0.15, 'gamma1': 3.76, 'gamma2': 0.82, 'gamma3': 1.42, 'kane_energy': 21.1,
    'lattice_constant': 5.6611e-10, 'a_c': -5.64, 'a_v': 2.47, 'b': -2.3, 'c11': 125.0e9, 'c12': 53.4e9}
_ALUMINIUM_ARSENIDE_GAP = (3.099, 0.885e-3, 530.0)        # Varshni: gap at 0 K [eV], [eV/K], [K]
GAAS_LATTICE_CONSTANT = _BINARIES['lattice_constant'][3]  # [m]: the substrate of AlGaAs and InGaAs / GaAs stacks


def algaas(aluminium, temperature=_ROOM_TEMPERATURE, band_gap=None, name=None):
    """Semiconductor of Al(x)Ga(1-x)As, x = aluminium, for wells and barriers of a stack on GaAs
    (Stack(substrate_lattice=GAAS_LATTICE_CONSTANT)); combine it with ingaasp(..., offsets='vurgaftman') only, whose
    energy scale it shares (algaas(0) is ingaasp(1, 1, offsets='vurgaftman')).

    The gap is the direct (Gamma) one with the composition-dependent bowing -0.127 + 1.310 x eV; above x of about 0.45
    the X valley lies lower and holds the electrons of the real alloy, which no band model here knows: refused. Masses
    1 / (gamma1 -+ 2 gamma2) and the other data are linear in x. band_gap: a measured gap [eV] instead; the valence
    edge stays."""
    x, temperature = float(aluminium), float(temperature)
    if not 0.0 <= x <= 0.45:
        raise ValueError(f'algaas needs an aluminium fraction of 0-0.45 (above it the gap is indirect), got '
                         f'{aluminium!r}')
    gallium_arsenide = ingaasp(1.0, 1.0, temperature, offsets='vurgaftman')
    aluminium_arsenide = _ALUMINIUM_ARSENIDE

    def linear(key):
        return (1.0 - x) * getattr(gallium_arsenide, key) + x * aluminium_arsenide[key]

    def mass(sign):   # (001) hole mass 1 / (gamma1 -+ 2 gamma2)
        return ((1.0 - x) / (gallium_arsenide.gamma1 + sign * 2.0 * gallium_arsenide.gamma2)
                + x / (aluminium_arsenide['gamma1'] + sign * 2.0 * aluminium_arsenide['gamma2']))

    if band_gap is None:
        zero, alpha, beta = _ALUMINIUM_ARSENIDE_GAP
        direct = zero - alpha * temperature ** 2 / (temperature + beta)
        band_gap = ((1.0 - x) * gallium_arsenide.band_gap + x * direct - x * (1.0 - x) * (-0.127 + 1.310 * x))
    heavy, light = mass(-1.0), mass(1.0)
    gamma2 = 0.25 * (1.0 / light - 1.0 / heavy)
    difference = ((1.0 - x) * (gallium_arsenide.gamma3 - gallium_arsenide.gamma2)
                  + x * (aluminium_arsenide['gamma3'] - aluminium_arsenide['gamma2']))
    return Semiconductor(
        name=name or f'Al({x:.4g})Ga({1.0 - x:.4g})As', band_gap=float(band_gap), temperature=temperature,
        gamma1=0.5 * (1.0 / light + 1.0 / heavy), gamma2=gamma2, gamma3=gamma2 + difference,
        **{key: linear(key) for key in aluminium_arsenide if not key.startswith('gamma')})
