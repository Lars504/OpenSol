"""
Open_sol example: quantum noise of lumped modes (open_sol.quantum on plain numbers)
==================================================================================

Five small studies of quantum noise in which every mode is entered by hand (frequency, linewidth, mass, coupling):
no field solve, no GPU; numpy (and scipy inside the quantum package) on the CPU, a few seconds in all. A model run
(study 'quantum_noise') computes the same quantities from a field solve; this script shows the physics underneath.

Physics
-------
1. Resolved-sideband cooling: a laser tuned below an optical cavity resonance (red detuning) scatters photons up to
   the resonance, each taking one quantum of motion (phonon) from a mechanical mode. Final occupation vs detuning,
   exact (linearised Gaussian model) against the weak-coupling formula, and the displacement noise budget of a
   resonant readout against the standard quantum limit (SQL).
2. Membrane in the middle: a silicon-nitride membrane inside a Fabry-Perot cavity. Its effective mass comes from the
   overlap of the drum mode with the laser spot (a beam-spot effective mass), its coupling g0 from the membrane
   reflectivity; then the same cooling numbers.
3. Degenerate parametric oscillator (DPO) below threshold: squeezed light, one quadrature of the output quieter
   than vacuum noise, with escape, detection and fibre losses.
4. Feedback cooling of a levitated nanoparticle: the scattered light measures the position, a filtered copy of the
   signal damps the motion. Closed-loop occupations vs the rotating-wave closed forms.
5. Quantum Cramer-Rao bound: the best possible precision to read the lateral position of a laser beam, the share a
   split detector and a homodyne reach, and the gain of squeezed light.

Units (as in open_sol.quantum): optomechanics and parametric take Hz (frequency, linewidth = kappa / 2 pi, g0 / 2 pi,
detuning); gaussian and feedback take rad/s; levitated takes plain 1/s (rates in quanta per second).
Spectra are in shot-noise units (vacuum = 1) or m^2/Hz (one-sided).

Output: PNG figures in the working directory and a printed summary with each closed-form check; a check outside its
tolerance raises RuntimeError.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from open_sol.core.constants import C0, HBAR
from open_sol.quantum import (DecayChannel, Drive, LevitatedAxis, MechanicalMode, after_loss,
                              degenerate_parametric_oscillator, detection_efficiency, dipole_detection_efficiency,
                              dipole_recoil_heating, dpo_spectrum_reference, epstein_damping, homodyne_fisher_rate,
                              intensity_fisher_rate, optomechanics, quantum_fisher_rate, resolved_sideband_limit,
                              squeezed_fisher_rate, squeezing_after_loss_db, static_pull, to_db, total_efficiency)
from open_sol.quantum.feedback import DEFAULT_FILTER_FACTOR

TWO_PI = 2.0 * math.pi


def relative_deviation(value, expected):
    """max |value / expected - 1| (value a number or an array)."""
    return float(np.max(np.abs(np.asarray(value, dtype=np.float64) / expected - 1.0)))


def check(name, deviation, tolerance):
    """Fail loudly: RuntimeError when a closed-form check deviates by more than its tolerance (NaN fails too)."""
    if not deviation <= tolerance:
        raise RuntimeError(f'check {name!r} failed: deviation {deviation!r} above its tolerance {tolerance:g}')


def drive_power(optical_frequency, linewidth, port_linewidth, detuning, photons, pull):
    """Input power [W] that holds `photons` in the cavity at the effective detuning [Hz] (closed form of the
    classical steady state: n (Delta^2 + kappa^2 / 4) = kappa_in P / (hbar omega_L), omega_L = omega_c + Delta - s
    n)."""
    kappa, kappa_in, delta = TWO_PI * linewidth, TWO_PI * port_linewidth, TWO_PI * detuning
    omega_laser = TWO_PI * optical_frequency + delta - pull * photons
    return photons * HBAR * omega_laser * (delta ** 2 + 0.25 * kappa ** 2) / kappa_in


# --- 1. resolved-sideband cooling ------------------------------------------------------------------------------------

OPTICAL_FREQUENCY = 193.4e12   # Hz (1550 nm)
SB_FREQUENCY = 1e6             # mechanical frequency [Hz]
SB_Q = 3e5                     # mechanical quality factor
SB_G0 = 30.0                   # vacuum optomechanical coupling g0 / 2 pi [Hz]
SB_MASS = 1e-12                # effective mass [kg]
SB_TEMPERATURE = 0.1           # bath temperature [K] (dilution refrigerator)
SB_LINEWIDTH = 1e5             # cavity linewidth kappa / 2 pi [Hz]: kappa / Omega_m = 0.1, resolved sidebands
SB_ESCAPE = 0.8                # share of kappa through the input / output port (the rest is absorption)
SB_PHOTONS = 1e5               # intracavity photons at Delta = -Omega_m (sets the drive power of the scan)
SB_READ_PHOTONS = 1e4          # intracavity photons of the resonant (Delta = 0) readout of the noise budget


def sideband_cooling():
    channels = (DecayChannel('port', SB_ESCAPE * SB_LINEWIDTH),
                DecayChannel('loss', (1.0 - SB_ESCAPE) * SB_LINEWIDTH, kind='absorption'))
    mode = MechanicalMode('m', SB_FREQUENCY, SB_Q, SB_G0, temperature=SB_TEMPERATURE, effective_mass=SB_MASS)
    pull = static_pull((mode,))
    power = drive_power(OPTICAL_FREQUENCY, SB_LINEWIDTH, SB_ESCAPE * SB_LINEWIDTH, -SB_FREQUENCY, SB_PHOTONS, pull)

    # occupation vs detuning at fixed power (red side only: blue detuning amplifies and goes unstable)
    ratios = np.linspace(-3.0, -0.25, 45)
    exact, weak, backaction, photons = [], [], [], []
    for ratio in ratios:
        system = optomechanics(OPTICAL_FREQUENCY, channels, mode, Drive('port', power, ratio * SB_FREQUENCY))
        results = system.mode_results('m')
        exact.append(results['occupation'])
        weak.append(results['occupation_weak'])
        backaction.append(results['backaction_occupation_weak'])
        photons.append(system.n_cav)
    at_sideband = optomechanics(OPTICAL_FREQUENCY, channels, mode, Drive('port', power, -SB_FREQUENCY))
    summary = at_sideband.mode_results('m')

    # displacement noise budget of a resonant readout of the phase quadrature (angle pi / 2)
    read_power = drive_power(OPTICAL_FREQUENCY, SB_LINEWIDTH, SB_ESCAPE * SB_LINEWIDTH, 0.0, SB_READ_PHOTONS, pull)
    readout = optomechanics(OPTICAL_FREQUENCY, channels, mode, Drive('port', read_power, 0.0))
    analysis = SB_FREQUENCY + np.linspace(-200.0, 200.0, 801)
    budget = readout.noise_budget('m', 'port', analysis, angle=0.5 * math.pi)
    product = budget['imprecision'] * budget['backaction'] / (0.5 * budget['sql']) ** 2
    return {'ratios': ratios, 'exact': np.array(exact), 'weak': np.array(weak), 'backaction': np.array(backaction),
            'photons': np.array(photons), 'summary': summary, 'n_cav': at_sideband.n_cav,
            'limit': resolved_sideband_limit(TWO_PI * SB_LINEWIDTH, TWO_PI * SB_FREQUENCY), 'power': power,
            'analysis': analysis, 'budget': budget, 'product': product, 'read_power': read_power}


# --- 2. membrane in the middle ---------------------------------------------------------------------------------------

MEMBRANE_SIDE = 1e-3          # square membrane side a [m]
MEMBRANE_THICKNESS = 50e-9    # [m]
MEMBRANE_DENSITY = 3100.0     # silicon nitride [kg/m^3]
MEMBRANE_STRESS = 1e9         # tensile stress [Pa]
MEMBRANE_INDEX = 2.0
MEMBRANE_Q = 1e6
MEMBRANE_TEMPERATURE = 4.0    # [K]
SPOT_WAIST = 100e-6           # 1/e^2 intensity radius of the laser spot, centred on the membrane [m]
CAVITY_LENGTH = 50e-3         # [m]
CAVITY_FINESSE = 1e4
CAVITY_WAVELENGTH = 1064e-9   # [m]
CAVITY_ESCAPE = 0.8
MEMBRANE_POWER = 1e-4         # input power [W], drive at Delta = -Omega_m
GRID_CELLS = 1000             # midpoint grid per side for the overlap integrals


def beam_spot_mass(waist):
    """(m_eff from the midpoint grid, its closed form) [kg] of the (1, 1) drum mode u = sin(pi x / a) sin(pi y / a)
    read by a centred Gaussian spot I = 2 / (pi w^2) exp(-2 r^2 / w^2): overlap O = int I u dA, m_eff = rho_s int u^2
    dA / O^2; closed form rho_s a^2 / 4 / O^2 with O = exp(-pi^2 w^2 / (4 a^2)) (spot well inside the membrane)."""
    side = MEMBRANE_SIDE
    step = side / GRID_CELLS
    centres = (np.arange(GRID_CELLS) + 0.5) * step
    u_axis = np.sin(math.pi * centres / side)
    spot_axis = math.sqrt(2.0 / math.pi) / waist * np.exp(-2.0 * (centres - 0.5 * side) ** 2 / waist ** 2)
    overlap = (np.sum(spot_axis * u_axis) * step) ** 2          # both separate in x and y
    areal_density = MEMBRANE_DENSITY * MEMBRANE_THICKNESS
    mass_grid = areal_density * (np.sum(u_axis ** 2) * step) ** 2 / overlap ** 2
    mass_closed = areal_density * 0.25 * side ** 2 / math.exp(-math.pi ** 2 * waist ** 2 / (4.0 * side ** 2)) ** 2
    return mass_grid, mass_closed


def membrane_in_the_middle():
    frequency = math.sqrt(MEMBRANE_STRESS / MEMBRANE_DENSITY) * math.sqrt(2.0) / (2.0 * MEMBRANE_SIDE)
    mass, mass_closed = beam_spot_mass(SPOT_WAIST)
    waists = np.array([50e-6, 100e-6, 150e-6, 200e-6, 250e-6])
    masses = np.array([beam_spot_mass(waist) for waist in waists])
    # membrane reflectivity (lossless dielectric slab) and the largest cavity pull 2 |r| omega_c / L
    phase = MEMBRANE_INDEX * TWO_PI / CAVITY_WAVELENGTH * MEMBRANE_THICKNESS
    n2 = MEMBRANE_INDEX ** 2
    reflectivity = abs((n2 - 1.0) * math.sin(phase)) / abs(
        (n2 + 1.0) * math.sin(phase) + 2j * MEMBRANE_INDEX * math.cos(phase))
    optical_frequency = C0 / CAVITY_WAVELENGTH
    pull = 2.0 * reflectivity * TWO_PI * optical_frequency / CAVITY_LENGTH     # d omega_c / dx [rad/(s m)]
    x_zpf = math.sqrt(HBAR / (2.0 * mass * TWO_PI * frequency))
    g0 = pull * x_zpf / TWO_PI
    linewidth = C0 / (2.0 * CAVITY_LENGTH * CAVITY_FINESSE)
    channels = (DecayChannel('port', CAVITY_ESCAPE * linewidth),
                DecayChannel('loss', (1.0 - CAVITY_ESCAPE) * linewidth, kind='absorption'))
    mode = MechanicalMode('membrane', frequency, MEMBRANE_Q, g0, temperature=MEMBRANE_TEMPERATURE,
                          effective_mass=mass)
    system = optomechanics(optical_frequency, channels, mode, Drive('port', MEMBRANE_POWER, -frequency))
    return {'frequency': frequency, 'mass': mass, 'mass_closed': mass_closed,
            'physical_mass': MEMBRANE_DENSITY * MEMBRANE_THICKNESS * MEMBRANE_SIDE ** 2, 'waists': waists,
            'masses': masses, 'reflectivity': reflectivity, 'x_zpf': x_zpf, 'g0': g0, 'linewidth': linewidth,
            'n_cav': system.n_cav, 'results': system.mode_results('membrane')}


# --- 3. degenerate parametric oscillator -----------------------------------------------------------------------------

DPO_LINEWIDTH = 10e6              # kappa / 2 pi [Hz]
DPO_ESCAPE = 0.95                 # escape efficiency kappa_out / kappa
DPO_DETECTION = 0.9               # homodyne detection efficiency
DPO_FIBRE = 0.8                   # transmission of a fibre link after the detector position
DPO_PUMPS = (0.3, 0.6, 0.9)       # pump parameter sigma = sqrt(P / P_threshold)


def parametric_squeezing():
    channels = (DecayChannel('out', DPO_ESCAPE * DPO_LINEWIDTH),
                DecayChannel('loss', (1.0 - DPO_ESCAPE) * DPO_LINEWIDTH, kind='absorption'))
    analysis = np.linspace(0.0, 3.0 * DPO_LINEWIDTH, 121)
    eta = DPO_ESCAPE * DPO_DETECTION
    curves, worst = {}, 0.0
    for sigma in DPO_PUMPS:
        dpo = degenerate_parametric_oscillator(channels, pump_parameter=sigma)
        squeezed = dpo.spectrum('out', analysis, 0.5 * math.pi, DPO_DETECTION)     # P quadrature: squeezed
        antisqueezed = dpo.spectrum('out', analysis, 0.0, DPO_DETECTION)          # X quadrature: amplified
        for quadrature, values in (('squeezed', squeezed), ('antisqueezed', antisqueezed)):
            reference = dpo_spectrum_reference(analysis, DPO_LINEWIDTH, sigma, eta, quadrature)
            worst = max(worst, float(np.max(np.abs(values / reference - 1.0))))
        curves[sigma] = (squeezed, antisqueezed)
    # a further vacuum loss (fibre) on the best squeezing: two routes to the same number
    sigma = DPO_PUMPS[-1]
    best = float(dpo_spectrum_reference(0.0, DPO_LINEWIDTH, sigma, eta))
    through_fibre = after_loss(best, DPO_FIBRE)
    direct = float(dpo_spectrum_reference(0.0, DPO_LINEWIDTH, sigma,
                                          total_efficiency(DPO_ESCAPE, DPO_DETECTION, DPO_FIBRE)))
    return {'analysis': analysis, 'curves': curves, 'worst': worst, 'best_db': to_db(best),
            'fibre_db': to_db(through_fibre), 'fibre_check': abs(through_fibre / direct - 1.0),
            'fibre_db_check': squeezing_after_loss_db(-to_db(best), DPO_FIBRE) + to_db(through_fibre)}


# --- 4. feedback cooling of a levitated nanoparticle -----------------------------------------------------------------

BEAD_RADIUS = 50e-9          # silica sphere [m]
BEAD_DENSITY = 2200.0        # [kg/m^3]
TRAP_FREQUENCIES = np.array([150e3, 170e3, 50e3])   # (x, y, z) [Hz]: x along the polarisation, z along the beam
TRAP_WAVELENGTH = 1064e-9    # [m]
TRAP_NA = 0.9                # numerical aperture of the trapping (and backward collecting) lens
SCATTERED_POWER = 5e-9       # power scattered by the particle [W] (hand-entered; a field solve gives it). Low enough
#                              that the optimal Gamma_fb omega_f / Omega_z^2 (~0.05) keeps the loop near the rotating wave
GAS_PRESSURE = 1e-8          # [Pa]
GAS_TEMPERATURE = 300.0      # [K]


def levitated_feedback():
    mass = 4.0 / 3.0 * math.pi * BEAD_RADIUS ** 3 * BEAD_DENSITY
    gouy = 1.0 - 0.5 * TRAP_NA ** 2      # A = 1 - 1 / (k z_R) with the paraxial z_R = lambda / (pi NA^2)
    recoil = dipole_recoil_heating(SCATTERED_POWER, TRAP_WAVELENGTH, mass, TRAP_FREQUENCIES, gouy)
    efficiency = dipole_detection_efficiency(TRAP_NA, 'backward', gouy)
    gas = epstein_damping(BEAD_RADIUS, BEAD_DENSITY, GAS_PRESSURE, GAS_TEMPERATURE)
    axis = LevitatedAxis(mass, gas, GAS_TEMPERATURE, recoil[2], efficiency[2], frequency=TRAP_FREQUENCIES[2])
    results = axis.results()
    optimum = results['optimal_feedback_damping_rwa']   # the rotating-wave scan and references below centre on it
    # the loop's derivative filter (bandwidth omega_f = 30 Omega_z) passes broadband imprecision noise: the closed loop
    # leaves the rotating-wave forms by ~Gamma_fb omega_f / Omega_z^2 (open_sol.quantum.feedback), far sooner than
    # Gamma_fb / Omega_z; the curves part at the top of the scan below
    loop_deviation = optimum * DEFAULT_FILTER_FACTOR / axis.omega
    if loop_deviation > 0.1:
        raise ValueError(f'optimal feedback damping {optimum:.3g} 1/s gives Gamma_fb omega_f / Omega_z^2 = '
                         f'{loop_deviation:.3g} > 0.1: the rotating-wave references below no longer apply; lower '
                         'SCATTERED_POWER')
    dampings = optimum * np.geomspace(0.05, 10.0, 25)
    closed_loop = axis.cold_damping_occupations(dampings)
    rwa = np.array([axis.cold_damping_occupation_rwa(value) for value in dampings])
    return {'mass': mass, 'gouy': gouy, 'recoil': recoil, 'efficiency': efficiency, 'gas': gas, 'axis': axis,
            'results': results, 'loop_deviation': loop_deviation, 'dampings': dampings, 'closed_loop': closed_loop,
            'rwa': rwa}


# --- 5. quantum Cramer-Rao bound of a beam position ------------------------------------------------------------------

BEAM_POWER = 1e-3            # [W]
BEAM_WAVELENGTH = 1064e-9    # [m]
BEAM_WAIST = 10e-6           # 1/e^2 intensity radius w [m]
BEAM_PIXELS = 400            # detector pixels across +-4 w (one transverse axis)
HOMODYNE_EFFICIENCY = 0.9
SQUEEZING_DB = np.linspace(0.0, 15.0, 61)
SQUEEZING_OVERLAPS = (1.0, 0.95, 0.8)   # overlap of the squeezed mode with the detected mode
AVERAGING_TIME = 1e-3        # [s]


def position_sensing():
    flux = BEAM_POWER * BEAM_WAVELENGTH / (TWO_PI * HBAR * C0)     # photons / s
    step = 8.0 * BEAM_WAIST / BEAM_PIXELS
    x = (np.arange(BEAM_PIXELS) + 0.5 - 0.5 * BEAM_PIXELS) * step
    profile = (2.0 / math.pi) ** 0.25 / math.sqrt(BEAM_WAIST) * np.exp(-(x / BEAM_WAIST) ** 2)
    field = math.sqrt(flux * step) * profile                         # sqrt(photons / s) per pixel
    derivative = (2.0 * x / BEAM_WAIST ** 2) * field                 # d field(x - delta) / d delta
    quantum = quantum_fisher_rate(derivative)
    split = intensity_fisher_rate(field, derivative, np.sign(x))
    homodyne = homodyne_fisher_rate(derivative, derivative, None, HOMODYNE_EFFICIENCY)
    squeezed = {overlap: np.array([squeezed_fisher_rate(homodyne, value, overlap, HOMODYNE_EFFICIENCY)
                                   for value in SQUEEZING_DB]) for overlap in SQUEEZING_OVERLAPS}
    return {'flux': flux, 'quantum': quantum, 'quantum_closed': 4.0 * flux / BEAM_WAIST ** 2, 'split': split,
            'split_efficiency': detection_efficiency(derivative, split), 'homodyne': homodyne, 'squeezed': squeezed,
            'bound': math.sqrt(1.0 / (quantum * AVERAGING_TIME))}


def plot(cooling, membrane, dpo, levitated, sensing):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plots")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.semilogy(cooling['ratios'], cooling['exact'], 'b-', linewidth=2, label='exact (Gaussian model)')
    ax.semilogy(cooling['ratios'], cooling['weak'], 'r--', label='weak coupling')
    ax.semilogy(cooling['ratios'], cooling['backaction'], 'g:', label='backaction limit (infinite power)')
    ax.axhline(cooling['limit'], color='k', linewidth=0.8, label='(kappa / 4 Omega_m)^2')
    ax.set_xlabel('Detuning / mechanical frequency')
    ax.set_ylabel('Phonon occupation')
    ax.set_title(f'Sideband cooling at fixed power {cooling["power"] * 1e6:.3g} uW')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax = axes[1]
    offset = cooling['analysis'] - SB_FREQUENCY
    budget = cooling['budget']
    for key, style in (('measured', 'k-'), ('imprecision', 'b--'), ('backaction', 'r--'), ('thermal', 'm:'),
                       ('zero_point', 'c:'), ('sql', 'g-')):
        ax.semilogy(offset, np.sqrt(budget[key]), style, label=key)
    ax.set_xlabel('Analysis frequency - mechanical frequency (Hz)')
    ax.set_ylabel('Displacement noise (m / sqrt(Hz))')
    ax.set_title('Noise budget, resonant phase readout')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('quantum_lumped_sideband_cooling.png', dpi=150)
    plt.close()
    print("Saved quantum_lumped_sideband_cooling.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(membrane['waists'] * 1e6, membrane['masses'][:, 0] * 1e12, 'bo', label='midpoint grid')
    ax.plot(membrane['waists'] * 1e6, membrane['masses'][:, 1] * 1e12, 'r-', label='closed form (spot inside)')
    ax.axhline(0.25 * membrane['physical_mass'] * 1e12, color='k', linewidth=0.8, label='M / 4 (point spot)')
    ax.set_xlabel('Spot radius w (um)')
    ax.set_ylabel('Effective mass (ng)')
    ax.set_title('Membrane (1, 1) mode: beam-spot effective mass')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('quantum_lumped_membrane.png', dpi=150)
    plt.close()
    print("Saved quantum_lumped_membrane.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for sigma, (squeezed, antisqueezed) in dpo['curves'].items():
        line, = ax.plot(dpo['analysis'] / DPO_LINEWIDTH, to_db(squeezed), '-', label=f'sigma = {sigma}')
        ax.plot(dpo['analysis'] / DPO_LINEWIDTH, to_db(antisqueezed), '--', color=line.get_color())
    ax.axhline(0.0, color='k', linewidth=0.8)
    ax.set_xlabel('Analysis frequency / cavity linewidth')
    ax.set_ylabel('Noise relative to vacuum (dB)')
    ax.set_title(f'DPO output, escape {DPO_ESCAPE}, detection {DPO_DETECTION} (solid: squeezed)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('quantum_lumped_dpo.png', dpi=150)
    plt.close()
    print("Saved quantum_lumped_dpo.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(levitated['dampings'], levitated['closed_loop'], 'bo-', label='closed loop (filtered feedback)')
    ax.loglog(levitated['dampings'], levitated['rwa'], 'r--', label='rotating-wave closed form')
    ax.axhline(levitated['results']['minimum_occupation'], color='k', linewidth=0.8,
               label='(1 / sqrt(eta) - 1) / 2')
    ax.axvline(levitated['results']['optimal_feedback_damping'], color='g', linewidth=0.8, label='optimum')
    ax.set_xlabel('Feedback damping (1/s)')
    ax.set_ylabel('Phonon occupation (z axis)')
    ax.set_title('Feedback cooling of a levitated silica sphere')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig('quantum_lumped_levitated_feedback.png', dpi=150)
    plt.close()
    print("Saved quantum_lumped_levitated_feedback.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for overlap, rates in sensing['squeezed'].items():
        ax.semilogy(SQUEEZING_DB, np.sqrt(2.0 / rates), label=f'homodyne + squeezing, overlap {overlap}')
    ax.axhline(math.sqrt(2.0 / sensing['quantum']), color='k', linewidth=1.0, label='quantum limit (coherent light)')
    ax.axhline(math.sqrt(2.0 / sensing['split']), color='r', linestyle='--', label='split detector')
    ax.set_xlabel('Input squeezing (dB)')
    ax.set_ylabel('Position imprecision (m / sqrt(Hz))')
    ax.set_title(f'Beam position, {BEAM_POWER * 1e3:g} mW, detection efficiency {HOMODYNE_EFFICIENCY}')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig('quantum_lumped_sensing.png', dpi=150)
    plt.close()
    print("Saved quantum_lumped_sensing.png")


def run_quantum_lumped_modes():
    cooling = sideband_cooling()
    summary = cooling['summary']
    print("\n--- 1. Resolved-sideband cooling ---")
    print(f"drive {cooling['power'] * 1e6:.3g} uW -> {cooling['n_cav']:.6g} photons at Delta = -Omega_m "
          f"(target {SB_PHOTONS:g}; closed form, round-off)")
    print(f"g = {summary['g']:.4g} Hz, cooperativity {summary['cooperativity']:.4g}, "
          f"thermal occupation {summary['thermal_occupation']:.4g}")
    print(f"occupation {summary['occupation']:.4g} (weak-coupling formula {summary['occupation_weak']:.4g}; "
          f"differ by ~4 g^2 / kappa^2 = {4.0 * (summary['g'] / SB_LINEWIDTH) ** 2:.2g})")
    print(f"backaction limit {summary['backaction_occupation_weak']:.4g} = (kappa / 4 Omega_m)^2 = "
          f"{cooling['limit']:.4g} (exact)")
    print(f"lowest occupation of the scan {np.min(cooling['exact']):.4g} at Delta / Omega_m = "
          f"{cooling['ratios'][np.argmin(cooling['exact'])]:.3g}")
    print(f"noise budget: imprecision x backaction / (SQL / 2)^2 = {np.min(cooling['product']):.6g} .. "
          f"{np.max(cooling['product']):.6g} (expected 1 / escape = {1.0 / SB_ESCAPE:.6g}, exact at Delta = 0)")
    check('sideband photon number vs drive_power', relative_deviation(cooling['n_cav'], SB_PHOTONS), 1e-9)
    check('backaction limit vs (kappa / 4 Omega_m)^2',
          relative_deviation(summary['backaction_occupation_weak'], cooling['limit']), 1e-9)
    check('imprecision x backaction / (SQL / 2)^2 vs 1 / escape',
          relative_deviation(cooling['product'], 1.0 / SB_ESCAPE), 1e-6)

    membrane = membrane_in_the_middle()
    results = membrane['results']
    print("\n--- 2. Membrane in the middle ---")
    print(f"(1, 1) mode {membrane['frequency'] / 1e3:.4g} kHz, physical mass {membrane['physical_mass'] * 1e12:.4g} ng")
    print(f"beam-spot effective mass {membrane['mass'] * 1e12:.5g} ng (closed form "
          f"{membrane['mass_closed'] * 1e12:.5g} ng, relative difference "
          f"{abs(membrane['mass'] / membrane['mass_closed'] - 1.0):.2g})")
    print(f"|r| = {membrane['reflectivity']:.4g}, x_zpf = {membrane['x_zpf']:.4g} m, g0 = {membrane['g0']:.4g} Hz, "
          f"linewidth {membrane['linewidth'] / 1e3:.4g} kHz")
    print(f"{MEMBRANE_POWER * 1e6:g} uW at Delta = -Omega_m: {membrane['n_cav']:.4g} photons, cooperativity "
          f"{results['cooperativity']:.4g}, quantum cooperativity {results['quantum_cooperativity']:.3g}")
    print(f"occupation {results['occupation']:.4g} from {results['thermal_occupation']:.4g} "
          f"(weak coupling {results['occupation_weak']:.4g})")
    check('beam-spot effective mass vs closed form', relative_deviation(membrane['mass'], membrane['mass_closed']),
          1e-6)

    dpo = parametric_squeezing()
    print("\n--- 3. Degenerate parametric oscillator ---")
    print(f"max relative deviation from the closed-form spectra: {dpo['worst']:.2g} (exact model: round-off)")
    print(f"sigma = {DPO_PUMPS[-1]}: {dpo['best_db']:.3f} dB at zero frequency, {dpo['fibre_db']:.3f} dB after the "
          f"fibre (transmission {DPO_FIBRE})")
    print(f"fibre loss two ways: relative difference {dpo['fibre_check']:.2g}, dB difference "
          f"{dpo['fibre_db_check']:.2g} (round-off)")
    check('DPO spectra vs closed form', dpo['worst'], 1e-8)
    check('fibre loss two ways (relative)', dpo['fibre_check'], 1e-10)
    check('fibre loss two ways (dB)', abs(dpo['fibre_db_check']), 1e-9)

    levitated = levitated_feedback()
    results = levitated['results']
    axis = levitated['axis']
    print("\n--- 4. Feedback cooling of a levitated particle (z axis) ---")
    print(f"mass {levitated['mass']:.4g} kg, Gouy factor {levitated['gouy']:.3g}")
    print(f"recoil heating (x, y, z) {np.array2string(levitated['recoil'], precision=4)} quanta/s, backward "
          f"detection efficiency (x, y, z) {np.array2string(levitated['efficiency'], precision=4)}")
    print(f"gas damping {levitated['gas']:.4g} 1/s, gas heating {levitated['gas'] * axis.n_thermal:.4g} quanta/s")
    print(f"equilibrium occupation {results['equilibrium_occupation']:.4g} (n_th + Gamma_rec / Gamma_gas)")
    print(f"conditional occupation {results['conditional_occupation']:.4g} "
          f"(rotating wave {results['conditional_occupation_rwa']:.4g})")
    print(f"optimal feedback damping {results['optimal_feedback_damping']:.4g} 1/s (rotating wave "
          f"{results['optimal_feedback_damping_rwa']:.4g} 1/s): occupation {results['feedback_occupation']:.4g} "
          f"(rotating wave {results['feedback_occupation_rwa']:.4g})")
    print(f"measurement limit (1 / sqrt(eta) - 1) / 2 = {results['minimum_occupation']:.4g}; loop deviation "
          f"Gamma_fb omega_f / Omega_z^2 = {levitated['loop_deviation']:.3g}")
    # n + 1/2 compared, as in the quantum self-tests (n itself is small near the measurement limit)
    check('conditional occupation vs rotating wave',
          relative_deviation(results['conditional_occupation'] + 0.5, results['conditional_occupation_rwa'] + 0.5),
          1e-2)
    check('cold damping at the optimum vs rotating wave',
          relative_deviation(results['feedback_occupation'] + 0.5, results['feedback_occupation_rwa'] + 0.5), 5e-2)

    sensing = position_sensing()
    print("\n--- 5. Quantum Cramer-Rao bound of a beam position ---")
    print(f"photon flux {sensing['flux']:.4g} /s; quantum Fisher rate {sensing['quantum']:.6g} vs 4 N / w^2 = "
          f"{sensing['quantum_closed']:.6g} 1/(m^2 s)")
    print(f"split detector extracts {sensing['split_efficiency']:.4f} of it (2 / pi = {2.0 / math.pi:.4f}; pixel "
          f"error ~1e-4); matched homodyne {sensing['homodyne'] / sensing['quantum']:.4f} (= efficiency)")
    print(f"imprecision: quantum limit {math.sqrt(2.0 / sensing['quantum']):.4g} m/sqrt(Hz); with 10 dB squeezing "
          f"(overlap 1) {math.sqrt(2.0 / np.interp(10.0, SQUEEZING_DB, sensing['squeezed'][1.0])):.4g} m/sqrt(Hz)")
    print(f"Cramer-Rao bound after {AVERAGING_TIME * 1e3:g} ms: {sensing['bound']:.4g} m")
    check('quantum Fisher rate vs 4 N / w^2', relative_deviation(sensing['quantum'], sensing['quantum_closed']), 1e-9)
    # midpoint rule on x exp(-2 x^2 / w^2) over a half axis: relative error (step / w)^2 / 3 ~ 1.3e-4
    check('split detector share vs 2 / pi', relative_deviation(sensing['split_efficiency'], 2.0 / math.pi), 1e-3)
    check('matched homodyne share vs efficiency',
          relative_deviation(sensing['homodyne'] / sensing['quantum'], HOMODYNE_EFFICIENCY), 1e-9)

    plot(cooling, membrane, dpo, levitated, sensing)


if __name__ == '__main__':
    run_quantum_lumped_modes()
