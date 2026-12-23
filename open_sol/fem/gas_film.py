"""Closed gas-film formulas of the thin-film damping features: mean free path from the gas state, the flow leak of a
perforated plate, free-molecular impedances of an oscillating face and the impedance of a sliding gas film. Plain
numbers in SI units; no package import but core.constants."""
# exp(+j omega t). An impedance Z [Pa s/m] is the drag per face area and velocity: the gas pushes the face with -Z v.
#
# Mean free path (kinetic theory, hard spheres): lambda = (mu / p) sqrt(pi R T / (2 M)): air at 293 K and 101325 Pa
# gives ~66 nm. mu does not depend on p, so lambda ~ 1 / p.
#
# Perforated plate (homogenised leak of the Reynolds equation; the cell model of Bao, Yang, Sun and French, J.
# Micromech. Microeng. 13, 795-800, 2003, and Skvor's cell): round holes r_0 on a regular pitch, one cell of area A_c
# replaced by a disc r_c = sqrt(A_c / pi). A pressure p above ambient pushes the volume flow Q = p / (R_film + R_hole)
# out of each cell, so the film loses g p per area with g = 1 / (A_c (R_film + R_hole)) [m / (Pa s)]:
#   R_film = 3 mu_eff K(b) / (2 pi H^3), K = 4 b^2 - b^4 - 4 ln b - 3, b = r_0 / r_c (radial flow to the hole edge: the
#            mean pressure of the cell per flow of a uniformly closing gap)
#   R_hole = 8 mu h_eff / (pi r_0^4 (1 + 4 lambda / r_0)), h_eff = h + 3 pi r_0 / 8 (Poiseuille flow with first-order
#            slip; the end correction is Sampson's orifice resistance 3 mu / r_0^3 in series)
# Assumed: ambient pressure behind the plate, no inertia or compression of the gas in the holes, many holes across the
# footprint, a uniform motion of the plate over one cell. Slip flow in the holes holds for lambda / r_0 up to ~0.1;
# beyond it (HOLE_KNUDSEN_LIMIT) the hole resistance is an estimate: diffuse free-molecular flow through a long tube
# passes ~1.7 x the slip term.
#
# Free-molecular range (lambda >> the lengths of the plate and gap: molecules hit the face without hitting each other):
#   free face (Christian, Vacuum 16, 175-178, 1966; no wall nearby): one side of a plate carries Z = 2 sqrt(2 / pi) p
#            sqrt(M / (R T)); two sides give Q = (pi / 2)^(3/2) rho h f sqrt(R T / M) / p.
#   energy transfer (Bao, Yang, Yin and Sun, J. Micromech. Microeng. 12, 341-346, 2002; a wall at the gap d_0): Q = (2
#            pi)^(3/2) rho h omega (d_0 / L) sqrt(R T / M) / p with the perimeter L of the plate, so Z = (2 pi)^(-3/2)
#            (L / d_0) p sqrt(M / (R T)): one uniform impedance over the face.
#
# Sliding film (motion along the wall, gap d): Couette flow Z = mu_c / d with the rarefied mu_c = mu / (1 + 2 Kn + 0.2
# Kn^0.788 exp(-Kn / 10)) of Veijola and Turowski, J. Microelectromech. Syst. 10, 263-273, 2001. Stokes flow keeps the
# gas inertia: q = sqrt(j omega rho / mu), first-order slip u - U = lambda du/dy at both walls:
#   Z = mu q (1 + lambda q T) / ((1 + lambda^2 q^2) T + 2 lambda q), T = tanh(q d)
# -> mu / (d + 2 lambda) for q d -> 0, mu q / (1 + lambda q) without a wall (T = 1: the viscous depth delta = sqrt(2 mu
# / (rho omega)) is reached before the wall).
import cmath
import math

from ..core.constants import GAS_CONSTANT

HOLE_PATTERNS = ('square', 'hexagonal')
SLIDE_MODELS = ('couette', 'stokes', 'stokes_open')
HOLE_KNUDSEN_LIMIT = 1.0   # lambda / r_0 above which the slip flow in the holes is far outside its range (warning)


def mean_free_path(viscosity, pressure, temperature, molar_mass) -> float:
    """lambda [m] = (mu / p) sqrt(pi R T / (2 M)) of a gas (mu Pa s, p Pa, T K, M kg/mol)."""
    if not (viscosity > 0.0 and pressure > 0.0 and temperature > 0.0 and molar_mass > 0.0):
        raise ValueError(f'mean_free_path needs viscosity, pressure, temperature and molar mass > 0, got {viscosity!r} '
                         f'Pa s, {pressure!r} Pa, {temperature!r} K, {molar_mass!r} kg/mol')
    return float(viscosity) / float(pressure) * math.sqrt(math.pi * GAS_CONSTANT * float(temperature)
                                                          / (2.0 * float(molar_mass)))


def gas_density(pressure, temperature, molar_mass) -> float:
    """Ideal-gas density p M / (R T) [kg/m^3]."""
    return float(pressure) * float(molar_mass) / (GAS_CONSTANT * float(temperature))


def free_face_impedance(pressure, temperature, molar_mass) -> float:
    """Z [Pa s/m] of one side of a face moving along its normal in a free-molecular gas without a wall (header)."""
    return 2.0 * math.sqrt(2.0 / math.pi) * float(pressure) * math.sqrt(
        float(molar_mass) / (GAS_CONSTANT * float(temperature)))


def energy_transfer_impedance(pressure, temperature, molar_mass, perimeter, gap) -> float:
    """Z [Pa s/m] of a plate of the given perimeter [m] over a wall at gap [m], free-molecular gas (header)."""
    return (2.0 * math.pi) ** -1.5 * float(perimeter) / float(gap) * float(pressure) * math.sqrt(
        float(molar_mass) / (GAS_CONSTANT * float(temperature)))


def hole_cell_area(pitch, pattern) -> float:
    """Plate area per hole [m^2]: pitch^2 (square) or sqrt(3) / 2 pitch^2 (hexagonal)."""
    if pattern not in HOLE_PATTERNS:
        raise ValueError(f"hole pattern must be one of {', '.join(HOLE_PATTERNS)}, got {pattern!r}")
    return float(pitch) ** 2 * (1.0 if pattern == 'square' else 0.5 * math.sqrt(3.0))


def perforation_leak(hole_radius, pitch, plate_thickness, gap, viscosity, film_viscosity, free_path=0.0,
                     pattern='square') -> float:
    """Leak g [m / (Pa s)] of a perforated plate (header): the film loses g p of volume flow per plate area; viscosity
    mu of the gas in the holes, film_viscosity the slip-corrected one of the gap, free_path 0 = no slip in the holes."""
    radius, pitch, thickness, gap = float(hole_radius), float(pitch), float(plate_thickness), float(gap)
    if not (radius > 0.0 and thickness > 0.0 and gap > 0.0 and pitch > 2.0 * radius):
        raise ValueError(f'perforation_leak needs hole radius, plate thickness and gap > 0 and a pitch above the hole '
                         f'diameter, got radius {radius!r}, thickness {thickness!r}, gap {gap!r}, pitch {pitch!r} m')
    cell = hole_cell_area(pitch, pattern)
    ratio = radius / math.sqrt(cell / math.pi)
    shape = 4.0 * ratio ** 2 - ratio ** 4 - 4.0 * math.log(ratio) - 3.0
    film = 3.0 * float(film_viscosity) * shape / (2.0 * math.pi * gap ** 3)
    hole = (8.0 * float(viscosity) * (thickness + 0.375 * math.pi * radius)
            / (math.pi * radius ** 4 * (1.0 + 4.0 * float(free_path) / radius)))
    return 1.0 / (cell * (film + hole))


def couette_viscosity(viscosity, gap, free_path=0.0) -> float:
    """Rarefied viscosity [Pa s] of a sliding film (header; free_path 0: mu)."""
    knudsen = float(free_path) / float(gap)
    return float(viscosity) / (1.0 + 2.0 * knudsen + 0.2 * knudsen ** 0.788 * math.exp(-knudsen / 10.0))


def slide_impedance(model, omega, viscosity, gap, density=0.0, free_path=0.0) -> complex:
    """Z(omega) [Pa s/m] of a face sliding along a wall at gap [m] (header): 'couette', 'stokes' (gas inertia, density
    kg/m^3) or 'stokes_open' (no wall; the gap is not read)."""
    if model == 'couette':
        return complex(couette_viscosity(viscosity, gap, free_path) / float(gap))
    if model not in SLIDE_MODELS:
        raise ValueError(f"slide model must be one of {', '.join(SLIDE_MODELS)}, got {model!r}")
    if not (omega > 0.0 and density > 0.0):
        raise ValueError(f'slide_impedance: {model} needs omega and the gas density > 0, got {omega!r}, {density!r}')
    wave = cmath.sqrt(1j * float(omega) * float(density) / float(viscosity))
    slip = float(free_path) * wave
    if model == 'stokes_open':
        return float(viscosity) * wave / (1.0 + slip)
    decay = cmath.tanh(wave * float(gap))
    return float(viscosity) * wave * (1.0 + slip * decay) / ((1.0 + slip * slip) * decay + 2.0 * slip)
