"""Self-test checks of the quantum-well package (CPU, no model run) against closed forms: subbands (infinite and finite
wells, heavy and light holes at k = 0, the in-plane heavy-hole mass of an infinite well by perturbation theory, the two
hole blocks against the 4x4 matrix built from the X, Y, Z functions, strain, Stark shift) and gain (quasi-Fermi level,
absorption steps with their TE / TM strengths, transparency, spontaneous emission, Kramers-Kronig pair), plus one
InGaAs / InP well as a range check. The SelfTestCases that run them live in model.selftests_analytic, which passes its
SubChecks.add (quantum_well imports no model)."""
import math
import warnings
from dataclasses import replace

import numpy as np

from ..core.constants import C0, ELEMENTARY_CHARGE, EPS0, HBAR

# Tolerances and why (reasoned, not calibrated):
_SUBBAND = 1e-4        # fourth-order spectral elements of 1 nm, up to 2 rad of the wave per element: < 1e-5 expected
_IN_PLANE_MASS = 1e-3  # next order in (k L)^2 = 3e-4
_BLOCKS = 1e-8         # [eV] the same matrices in another basis: round-off of eigenvalues up to ~1e3 eV
_STARK = 1e-2          # second-order perturbation theory: next order (e F L / E_1)^2 = 2e-2 times a small factor
_FERMI = 1e-6          # k integral with 0.1 k T steps
_STEP = 1e-4           # absorption plateau more than 15 line widths above its step
_EMISSION = 5e-3       # r_sp integral against narrow lines: shift of the mean photon energy width^2 / (k T E)
_KRAMERS_KRONIG = 1e-3   # oscillator tail beyond 10 x its energy left out
_LATTICE = 5.87e-10    # [m] substrate of the made-up materials


def _add_close(add, name, value, expected, tolerance, scale=None):
    """Pass when max |value - expected| / scale (default |expected| per entry) is finite and <= tolerance."""
    value, expected = np.asarray(value, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if value.shape != expected.shape:
        add(name, False, message=f'shapes {value.shape} and {expected.shape}')
        return
    error = float(np.max(np.abs(value - expected) / (np.abs(expected) if scale is None else scale)))
    add(name, math.isfinite(error) and error <= tolerance, value=float(value) if value.ndim == 0 else None,
        error=error, tolerance=tolerance)


def _add_range(add, name, value, low, high):
    add(name, bool(low <= float(value) <= high), value=float(value), lower_bound=low, upper_bound=high)


def _add_raises(add, name, function, exceptions=ValueError):
    try:
        function()
    except exceptions as exc:
        add(name, True, message=str(exc))
        return
    add(name, False, message='nothing raised')


def _material(name='well', **values):
    """A made-up unstrained material; keywords override its parameters."""
    from .materials import Semiconductor
    data = dict(band_gap=0.8, valence_edge=0.0, electron_mass=0.05, gamma1=11.0, gamma2=4.2, gamma3=4.9,
                kane_energy=25.0, lattice_constant=_LATTICE, a_c=-6.0, a_v=1.0, b=-2.0, c11=1.0e11, c12=0.5e11)
    return Semiconductor(name=name, **dict(data, **values))


def _box(material, thickness, substrate=_LATTICE):
    """One well between hard walls."""
    from .bands import Layer, Stack
    return Stack((Layer(thickness, material, well=True),), substrate)


def _finite_well_energies(well_mass, barrier_mass, depth, width, barrier_width):
    """Bound energies [eV] of a well between barriers that end on hard walls: with p = k_w / m_w and q = (kappa / m_b)
    coth(kappa L_b), even states p sin(k_w L / 2) = q cos(k_w L / 2), odd ones p cos(k_w L / 2) = -q sin(k_w L / 2)."""
    from scipy.optimize import brentq
    from .bands import HBAR2_2M

    def condition(energy, odd):
        inside = math.sqrt(well_mass * energy / HBAR2_2M)
        outside = math.sqrt(barrier_mass * (depth - energy) / HBAR2_2M)
        p, q = inside / well_mass, outside / barrier_mass / math.tanh(outside * barrier_width)
        sine, cosine = math.sin(0.5 * inside * width), math.cos(0.5 * inside * width)
        return p * cosine + q * sine if odd else p * sine - q * cosine

    grid = np.linspace(1e-6, 1.0 - 1e-6, 2001) * depth
    energies = []
    for odd in (False, True):
        values = [condition(energy, odd) for energy in grid]
        energies += [brentq(condition, a, b, args=(odd,), xtol=1e-14) for a, b, fa, fb in
                     zip(grid[:-1], grid[1:], values[:-1], values[1:]) if fa * fb < 0.0]
    return np.sort(energies)


def _full_hole_energies(stack, wavenumber, field, count):
    """Lowest hole energies [eV] of the 4x4 Hamiltonian at k along x, projected from the functions X, Y, Z times spin
    (H_XX = L k_x^2 + M (k_y^2 + k_z^2), H_XZ = k_x N+ k_z + k_z N- k_x, spin-orbit splitting infinite)."""
    from .bands import HBAR2_2M, _Operators
    operators = _Operators(stack, 4, 1e-9)
    gamma1, gamma2, gamma3, edge = np.array([(layer.material.gamma1, layer.material.gamma2, layer.material.gamma3,
                                              layer.material.valence_edge) for layer in stack.layers]).T
    along, across = -(gamma1 + 4.0 * gamma2), -(gamma1 - 2.0 * gamma2)       # L, M in units of hbar^2 / 2 m_0
    minus = across - 1.0
    plus = -6.0 * gamma3 - minus
    potential = np.diag(operators.diagonal(edge) + field * operators.z)
    k = wavenumber

    def diagonal_block(in_plane, normal):
        return HBAR2_2M * (k ** 2 * np.diag(operators.diagonal(in_plane)) + operators.stiffness(normal)) + potential

    mixed = -1j * k * HBAR2_2M * (operators.gradient(plus) - operators.gradient(minus).T)
    zero = np.zeros_like(potential)
    orbital = [[diagonal_block(along, across), zero, mixed],
               [zero, diagonal_block(across, across), zero],
               [mixed.conj().T, zero, diagonal_block(across, along)]]
    a, b, c = 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(6.0), math.sqrt(2.0 / 3.0)
    # columns 3/2, 1/2, -1/2, -3/2; rows X, Y, Z with spin up, then with spin down
    states = np.array([[-a, 0, b, 0], [-1j * a, 0, -1j * b, 0], [0, c, 0, 0],
                       [0, -b, 0, a], [0, -1j * b, 0, -1j * a], [0, 0, c, 0]])
    blocks = [[sum(states[3 * spin + i, m].conj() * states[3 * spin + j, n] * orbital[i][j]
                   for spin in range(2) for i in range(3) for j in range(3)) for n in range(4)] for m in range(4)]
    return np.sort(-np.linalg.eigvalsh(np.block(blocks)))[:count]


def check_quantum_well_bands(add):
    """Subband energies, counts, in-plane mass, hole blocks, strain and Stark shift against closed forms."""
    from ..core.model_check import reported_elsewhere
    from .bands import HBAR2_2M, Layer, Stack, quantum_wells, solve_bands
    from .materials import indium_phosphide, ingaasp, matched_ingaasp
    small = dict(n_k=4, k_max=6.0e6)

    # infinite well: E_n = u pi^2 n^2 / (m L^2), holes with the (001) masses
    material, length = _material(), 8e-9
    bands = solve_bands(_box(material, length), electron_subbands=3, hole_subbands=1, **small)
    unit = HBAR2_2M * (math.pi / length) ** 2
    _add_close(add, 'infinite_well', bands.electron[:, 0] - 0.8, unit / 0.05 * np.arange(1, 4) ** 2, _SUBBAND)
    # energy-dependent mass there: E (1 + a E) = E_n, a = (1 - m)^2 / E_g
    bend, parabolic = 0.95 ** 2 / 0.8, unit / 0.05 * np.arange(1, 3) ** 2
    slower = solve_bands(_box(material, length), electron_subbands=2, hole_subbands=1, nonparabolicity=True, **small)
    _add_close(add, 'nonparabolic_electrons', slower.electron[:, 0] - 0.8,
               (np.sqrt(1.0 + 4.0 * bend * parabolic) - 1.0) / (2.0 * bend), _SUBBAND)
    # heavy-hole in-plane mass of the infinite well: g1 + g2 - (192 g3^2 / pi^2) sum over even n of the light holes
    even = np.arange(2, 400, 2)
    coupling = np.sum(even ** 2 / ((even ** 2 - 1.0) ** 2 * (19.4 * even ** 2 - 2.6)))
    inverse_mass = 11.0 + 4.2 - 192.0 * 4.9 ** 2 / math.pi ** 2 * coupling
    _add_close(add, 'heavy_hole_in_plane_mass', (bands.hole[0, 0, 1] - bands.hole[0, 0, 0])
               / (HBAR2_2M * bands.k[1] ** 2), inverse_mass, _IN_PLANE_MASS)

    # finite well, all bound states of electrons and of heavy and light holes
    width, outer = 12e-9, 10e-9
    barrier = _material('barrier', band_gap=1.4, valence_edge=-0.35, electron_mass=0.08, gamma1=5.1, gamma2=1.6,
                        gamma3=2.1)
    stack = quantum_wells(material, width, barrier, outer_thickness=outer, substrate_lattice=_LATTICE)
    bands = solve_bands(stack, **small)
    _add_close(add, 'finite_well_electrons', bands.electron[:, 0] - 0.8,
               _finite_well_energies(0.05, 0.08, 0.25, width, outer), _SUBBAND)
    heavy = _finite_well_energies(1.0 / 2.6, 1.0 / 1.9, 0.35, width, outer)
    light = _finite_well_energies(1.0 / 19.4, 1.0 / 8.3, 0.35, width, outer)
    _add_close(add, 'finite_well_holes', bands.hole[0, :, 0], np.sort(np.concatenate([heavy, light])), _SUBBAND)
    pure = bands.heavy_fraction[0, :, 0]
    add('heavy_and_light_decouple', int(np.sum(pure > 0.5)) == heavy.size and np.max(np.minimum(pure, 1 - pure)) < 1e-9,
        value=int(np.sum(pure > 0.5)))

    # both hole blocks against the 4x4 matrix in the X, Y, Z basis (g2 = g3: there the axial form is exact)
    well, wall = replace(material, gamma3=4.2), Layer(4e-9, replace(barrier, gamma3=1.6))
    step = replace(well, gamma1=9.0, gamma2=3.0, gamma3=3.0, valence_edge=-0.1)
    k_test = 0.8e9
    for name, layers, field in (
            ('hole_blocks_symmetric', (wall, Layer(6e-9, well, True), wall), 0.0),
            ('hole_blocks_asymmetric', (wall, Layer(6e-9, well, True), Layer(2e-9, step), wall), 5e6)):
        stack = Stack(layers, _LATTICE)
        bands = solve_bands(stack, k_max=k_test, n_k=4, electron_subbands=1, hole_subbands=8, field=field,
                            model_check=reported_elsewhere())     # the upper states sit in the barriers
        blocks = np.sort(np.repeat(bands.hole[:, :, -1].ravel(), int(bands.block_weight)))[:8]
        _add_close(add, name, blocks, _full_hole_energies(stack, k_test, field, 8), _BLOCKS, scale=1.0)

    # strain: edges written out for 1 % compression with C12 / C11 = 1/2 (e_zz = +1 %, volume -1 %)
    strained = _material(lattice_constant=_LATTICE / 0.99)
    _add_close(add, 'strained_edges', strained.edges(_LATTICE), (0.8 + 0.06, -0.01 + 0.04, -0.01 - 0.04), 1e-9,
               scale=1.0)
    free, moved = (solve_bands(_box(layer, length), electron_subbands=1, hole_subbands=1, **small)
                   for layer in (material, strained))
    _add_close(add, 'strained_gap', moved.transition_energies - free.transition_energies, [[0.03]], 1e-7, scale=1.0)

    # Stark shift of the infinite well: -(15 - pi^2) / (24 pi^4) m (e F)^2 L^4 / hbar^2
    length, field = 10e-9, 1.0e6
    levels = [solve_bands(_box(material, length), electron_subbands=1, hole_subbands=1, field=value,
                          **small).electron[0, 0] for value in (0.0, field, -2.0 * field)]
    shift = -(15.0 - math.pi ** 2) / (24.0 * math.pi ** 4) * 0.05 * (field * length ** 2) ** 2 / (2.0 * HBAR2_2M)
    _add_close(add, 'stark_shift', np.subtract(levels[1:], levels[0]), [shift, 4.0 * shift], _STARK)

    # parameters: the published In(0.53)Ga(0.47)As values, library offsets, lattice match
    ingaas = ingaasp(0.47, 1.0)
    _add_close(add, 'ingaas_parameters', (ingaas.gamma1, ingaas.gamma2, ingaas.gamma3, ingaas.electron_mass),
               (11.01, 4.18, 4.84, 0.043), 0.01)
    quaternary, phosphide = matched_ingaasp(1.3e-6), indium_phosphide()
    _add_close(add, 'quaternary_gap', 2.0 * math.pi * HBAR * C0 / ELEMENTARY_CHARGE / quaternary.band_gap, 1.3e-6, 1e-4)
    _add_close(add, 'conduction_share', (phosphide.conduction_edge - quaternary.conduction_edge)
               / (phosphide.band_gap - quaternary.band_gap), 0.39, 1e-9)
    add('lattice_match', abs(quaternary.strain(phosphide.lattice_constant)) < 1e-3,
        value=quaternary.strain(phosphide.lattice_constant))
    _add_raises(add, 'no_barrier', lambda: solve_bands(_box(material, length)))
    _add_raises(add, 'nothing_bound', lambda: solve_bands(quantum_wells(barrier, width, material,
                                                                       substrate_lattice=_LATTICE)))


def check_quantum_well_gain(add):
    """Quasi-Fermi levels, absorption steps, transparency, spontaneous emission, Kramers-Kronig, one real well."""
    from .bands import HBAR2_2M, quantum_wells, solve_bands
    from .gain import GainModel, confinement_factors, index_change
    from .materials import indium_phosphide, ingaasp

    # an ideal well: hard walls, g2 = g3 = 0 (uncoupled parabolic holes of mass 0.1), light holes 80 meV below by strain
    index, length = 3.5, 10e-9
    ideal = _material(gamma1=10.0, gamma2=0.0, gamma3=0.0, lattice_constant=_LATTICE / 0.99, a_c=0.0, a_v=0.0)
    bands = solve_bands(_box(ideal, length), electron_subbands=1, hole_subbands=2)
    model = GainModel(bands, index, intraband_time=3e-13)
    thermal = model.thermal
    edge, light_edge = bands.transition_energies[0]
    _add_close(add, 'light_hole_step', light_edge - edge, 0.08, 1e-6)

    # quasi-Fermi levels from the 2D density of states m k T / (pi hbar^2) = m k T / (2 pi u)
    densities = np.array([1e22, 1e24, 4e24])
    electron_level, hole_level = model.fermi_levels(densities)
    states = thermal / (2.0 * math.pi * HBAR2_2M)
    _add_close(add, 'electron_fermi_level', electron_level, bands.electron[0, 0] + thermal * np.log(
        np.expm1(densities * length / (0.05 * states))), _FERMI, scale=thermal)
    holes = sum(0.1 * states * np.log1p(np.exp((hole_level - energy) / thermal)) for energy in bands.hole[0, :, 0])
    _add_close(add, 'hole_density', holes, densities * length, _FERMI)

    # absorption of the empty well above each step: e^2 s m_r / (2 n eps0 c hbar L E), s = E_P x (1/2, 1/6 | 0, 2/3)
    photons = np.array([edge + 0.045, edge + 0.14])
    wavelengths = 2.0 * math.pi * HBAR * C0 / ELEMENTARY_CHARGE / photons
    empty = model.gain_map(wavelengths, 1e15)
    step = (ELEMENTARY_CHARGE ** 2 * 25.0 * (0.05 * 0.1 / 0.15)
            / (2.0 * index * EPS0 * C0 * HBAR * length * photons))
    _add_close(add, 'absorption_te', empty.gain_te[:, 0], -step * np.array([1.0 / 2.0, 2.0 / 3.0]), _STEP)
    _add_close(add, 'absorption_tm', empty.gain_tm[:, 0], -step * np.array([0.0, 2.0 / 3.0]), _STEP, scale=step)

    # transparency at the quasi-Fermi separation; r_sp / gain by detailed balance; its integral against the k sum
    density = 3e24
    separation = float(np.sum(model.fermi_levels(density)))
    around = separation + np.array([-2e-3, 0.0, 2e-3])
    gains = model.gain_map(2.0 * math.pi * HBAR * C0 / ELEMENTARY_CHARGE / around, density)
    te = gains.gain_te[:, 0]
    add('transparency', bool(te[0] > 0.0 > te[2] and abs(te[1]) < 1e-9 * te[0]), value=te.tolist())
    _add_close(add, 'fermi_separation', gains.fermi_separation, [separation], 1e-9)
    photons = np.linspace(edge - 0.07, edge + 0.7, 1001)
    spectrum = model.gain_map(2.0 * math.pi * HBAR * C0 / ELEMENTARY_CHARGE / photons, density)
    joule = photons * ELEMENTARY_CHARGE
    mean = (2.0 * spectrum.gain_te + spectrum.gain_tm)[:, 0] / 3.0
    away = np.abs(photons - separation) > 1e-3
    balance = (index ** 2 * joule ** 2 / (math.pi ** 2 * HBAR ** 3 * C0 ** 2) * ELEMENTARY_CHARGE * mean
               / -np.expm1((photons - separation) / thermal))
    emission = spectrum.spontaneous_emission[:, 0]
    _add_close(add, 'reciprocity', emission[away], balance[away], 1e-6, scale=float(np.max(emission)))
    _add_close(add, 'spontaneous_rate', np.trapezoid(emission, photons), spectrum.spontaneous_rate[0], _EMISSION)

    # Kramers-Kronig pair of a Lorentz oscillator: alpha = E chi'' / (n hbar c), dn = chi' / (2 n)
    grid = 4e-3 * np.arange(1, 2001)
    response = 1.0 / (0.8 ** 2 - grid ** 2 - 0.04j * grid)
    photon_length = HBAR * C0 / ELEMENTARY_CHARGE
    change = index_change(grid, -grid * response.imag / (index * photon_length))
    near = (grid > 0.5) & (grid < 1.2)
    expected = response.real / (2.0 * index)
    _add_close(add, 'kramers_kronig', change[near], expected[near], _KRAMERS_KRONIG, scale=float(np.max(expected)))

    # In(0.53)Ga(0.47)As / InP, 7 nm: ranges only (material gain ~1e3 1/cm at a few 1e18 1/cm^3)
    stack = quantum_wells(ingaasp(0.4672, 1.0), 7e-9, indium_phosphide(), outer_thickness=12e-9)
    model = GainModel(solve_bands(stack), index)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)      # the estimate of carriers in the barriers may warn
        real = model.gain_map(np.linspace(1.30e-6, 1.70e-6, 100), np.linspace(0.5e24, 4e24, 8))
        peak, fit = real.peak('te'), real.log_fit('te')
        middle = 5                                           # 3e24 1/m^3
        enhancement = model.linewidth_enhancement(peak.wavelength[middle], real.densities[middle])
    _add_range(add, 'ingaas_peak_gain', peak.gain[middle], 5e4, 6e5)
    _add_range(add, 'ingaas_peak_wavelength', peak.wavelength[middle], 1.45e-6, 1.62e-6)
    _add_range(add, 'ingaas_transparency_density', fit.transparency_density, 0.5e24, 2.5e24)
    _add_range(add, 'ingaas_radiative_coefficient', real.radiative_coefficient[middle], 2e-17, 5e-16)
    _add_range(add, 'ingaas_linewidth_enhancement', enhancement.alpha[0, 0], 0.5, 10.0)
    add('ingaas_tm_below_te', bool(np.max(real.gain_tm[:, middle]) < np.max(real.gain_te[:, middle])))
    rise = (real.gain_te[:, middle + 1] - real.gain_te[:, middle - 1]) / (real.densities[2] - real.densities[0])
    row = int(np.argmin(np.abs(real.wavelengths - peak.wavelength[middle])))
    _add_close(add, 'differential_gain', real.differential_te[row, middle], rise[row], 0.15)

    z = np.linspace(-1e-6, 1e-6, 2001)
    _add_close(add, 'confinement_uniform', confinement_factors(stack, z, np.ones_like(z)), [7e-9 / 2e-6], 1e-9)
    _add_raises(add, 'beyond_k_range', lambda: GainModel(solve_bands(
        stack, k_max=2e8, n_k=8), index).gain_map(1.2e-6, 1e22))
    _add_raises(add, 'line_too_wide', lambda: GainModel(model.bands, index, intraband_time=1e-14))


def check_quantum_well_device(add):
    """device_table: the bulk parameters of a well (F_1/2(0), the dilute limit of N_c and N_v, edges, the matched
    quasi-Fermi separation) and the rows of a gain map, on the ideal well of check_quantum_well_gain."""
    from .bands import HBAR2_2M, solve_bands
    from .device_table import _fermi_half, gain_table, well_material
    from .gain import GainModel
    length = 10e-9
    ideal = _material(gamma1=10.0, gamma2=0.0, gamma3=0.0, lattice_constant=_LATTICE / 0.99, a_c=0.0, a_v=0.0)
    bands = solve_bands(_box(ideal, length), electron_subbands=1, hole_subbands=1)
    model = GainModel(bands, 3.5, intraband_time=3e-13, gap_shift=-0.02)
    _add_close(add, 'fermi_half_zero', _fermi_half(0.0), 0.7651470246, 1e-9)   # (1 - 1 / sqrt(2)) zeta(3/2)

    # few carriers: N_c = m k T / (pi hbar^2 L), the 2D density of states per well thickness
    dilute = well_material(model, density=1e19)
    states = model.thermal / (2.0 * math.pi * HBAR2_2M) / length
    _add_close(add, 'dilute_densities_of_states', (dilute.dos_conduction, dilute.dos_valence),
               (0.05 * states, 0.1 * states), 1e-4)
    _add_close(add, 'band_gap', dilute.band_gap, bands.transition_energies[0, 0] - 0.02, 1e-9)
    add('no_barrier_no_steps', dilute.conduction_step is None and dilute.valence_step is None)

    # matched at transparency: the separation is the photon energy, the gain there 0, the rows cross 0 there
    photon = bands.transition_energies[0, 0] + 0.02
    wavelength = 2.0 * math.pi * HBAR * C0 / ELEMENTARY_CHARGE / photon
    matched = well_material(model, wavelength=wavelength)
    _add_close(add, 'transparent_separation', matched.fermi_separation, photon, 1e-9)
    densities = matched.density * np.array([0.5, 1.0, 2.0])
    gains = model.gain_map(np.linspace(wavelength, 1.05 * wavelength, 3), densities)
    rows, rates = gain_table(gains, wavelength)
    add('gain_rows', bool(rows[0][1] < 0.0 < rows[2][1] and abs(rows[1][1]) < 1e-6 * rows[2][1]), value=rows)
    _add_close(add, 'rate_rows', [rate for _, rate in rates], gains.spontaneous_rate, 1e-12)
    _add_raises(add, 'outside_the_map', lambda: gain_table(gains, 2.0 * wavelength))
    _add_raises(add, 'below_the_gap', lambda: well_material(model, wavelength=2.0 * wavelength))
    _add_raises(add, 'wavelength_and_density', lambda: well_material(model, wavelength, 1e24))
