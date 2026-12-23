"""
Open_sol example: supercontinuum from a femtosecond pulse in a photonic crystal fibre (open_sol.circuit)
=======================================================================================================

A 50 fs pulse at 835 nm with 10 kW of peak power enters 15 cm of photonic crystal fibre and leaves as white light. No
model file and no field solve: the pulse equation along the fibre on the CPU, with dispersion up to the tenth order,
Kerr effect, delayed Raman response and self-steepening.

What happens
------------
1. The pulse holds a soliton of order N = 8.7: it first shortens, and after about a fission length L_D / N = 8 mm it
   breaks up into single solitons.
2. Every soliton sheds a wave at the blue side, where the fibre carries it in step with the soliton.
3. The Raman response pulls the solitons to longer wavelengths, the more the shorter they are.

Reference: J. M. Dudley, G. Genty, S. Coen, Rev. Mod. Phys. 78, 1135 (2006), the case of their Fig. 3; the numbers
below are those of the published script for that case (test_Dudley.m, chapter 3 of 'Supercontinuum Generation in Optical
Fibers', Cambridge University Press 2010), a time window of 12.5 ps with 2^13 points
included (the pulse starts earlier in it here).

What to expect (estimates by hand; this script was not run when it was written)
-------------------------------------------------------------------------------
- Zero dispersion at 780 nm. The first soliton to leave (35.5 kW, 1.7 fs by the ideal formula) sheds its wave near 616
  nm. The real one is longer and weaker, so expect the blue wave within some tens of nm of that.
- Published simulations of this case span more than an octave. Details inside the spectrum depend on the noise (--seed).
- The number of photons stays; the energy falls by some per cent, the part the Raman response leaves in the glass.
- Run time: about a minute, guessed.

Usage: python fibre_supercontinuum.py [--seed 1] [--tolerance 1e-6]
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from open_sol.circuit import (NonlinearGuide, dispersion_length, dispersion_operator, dispersive_wave_offsets,
                              sech_pulse, shot_noise, soliton_order, time_grid)
from open_sol.core.constants import C0, HBAR

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'fibre_supercontinuum_out')

WAVELENGTH = 835e-9                      # m
PEAK_POWER = 1e4                         # W
T0 = 28.4e-15                            # s, sech width of a 50 fs pulse
LENGTH = 0.15                            # m
GAMMA = 0.11                             # 1/(W m)
BETAS = (-1.1830e-26, 8.1038e-41, -9.5205e-56, 2.0737e-70, -5.3943e-85, 1.3486e-99, -2.5495e-114, 3.0524e-129,
         -1.7140e-144)                   # s^k/m, k = 2 .. 10
RAMAN_FRACTION = 0.18                    # response times 12.2 and 32 fs: the default of NonlinearGuide
POINTS, WINDOW = 2 ** 13, 12.5e-12       # samples, s
LAUNCH = -4e-12                          # s, pulse in the window: all other colours fall behind (1200 nm by 5.3 ps)
RECORDS = 150                            # spectra saved along the fibre


def blue_wave(omega0):
    """Wavelength [m] of the wave shed by the first soliton of the fission, from phase matching with the soliton at the
    pump wavelength; the root nearest to the pump on the blue side."""
    order = soliton_order(PEAK_POWER, T0, BETAS[0], GAMMA)
    first_power = PEAK_POWER * ((2.0 * order - 1.0) / order) ** 2
    offsets = dispersive_wave_offsets(BETAS, 0.5 * GAMMA * first_power)
    return 2.0 * math.pi * C0 / (omega0 + np.min(offsets[offsets > 0.0]))


def spectral_density(spectra, omega, omega0):
    """(wavelength (m,) ascending [m], energy per wavelength (..., m) [J/m]) of line spectra (..., n) in FFT order."""
    order = np.argsort(-omega)
    frequency = (omega0 + omega)[order]
    energy = np.abs(spectra[..., order]) ** 2 * WINDOW                     # J per line
    spacing = 2.0 * math.pi / WINDOW                                      # rad/s
    return 2.0 * math.pi * C0 / frequency, energy / spacing * frequency ** 2 / (2.0 * math.pi * C0)


def width_at(wavelength, density, level):
    """Outermost wavelengths [m] where the density reaches `level` of its maximum."""
    bright = np.flatnonzero(density >= level * np.max(density))
    return wavelength[bright[0]], wavelength[bright[-1]]


def save_figure(z, wavelength, density):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not available, no figure')
        return
    shown = (wavelength > 450e-9) & (wavelength < 1400e-9)
    level = 10.0 * np.log10(np.maximum(density[:, shown] / np.max(density), 1e-12))
    figure, (above, below) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, constrained_layout=True)
    above.plot(wavelength[shown] * 1e9, level[-1], lw=0.8)
    above.set_ylim(-60, 3)
    above.set_ylabel('Energy per wavelength (dB)')
    above.set_title(f'Spectrum behind {LENGTH * 100:g} cm of fibre')
    image = below.pcolormesh(wavelength[shown] * 1e9, z * 100, level, vmin=-40, vmax=0, shading='nearest',
                             rasterized=True)
    below.set_xlabel('Wavelength (nm)')
    below.set_ylabel('Distance (cm)')
    figure.colorbar(image, ax=below, label='dB')
    path = os.path.join(OUT_DIR, 'supercontinuum.png')
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f'Saved {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--seed', type=int, default=1, help='seed of the shot noise')
    parser.add_argument('--tolerance', type=float, default=1e-6, help='error per step, relative')
    arguments = parser.parse_args()
    omega0 = 2.0 * math.pi * C0 / WAVELENGTH
    times, dt = time_grid(POINTS, WINDOW)
    order = soliton_order(PEAK_POWER, T0, BETAS[0], GAMMA)
    probe = 2.0 * math.pi * C0 / np.linspace(700e-9, 834e-9, 1341) - omega0
    bend = np.gradient(np.gradient(dispersion_operator(BETAS, probe), probe), probe)        # beta2 at the wavelength
    zero = 2.0 * math.pi * C0 / (omega0 + probe[2:-2][np.argmin(np.abs(bend[2:-2]))])
    print(f'Soliton order {order:.2f}, dispersion length {dispersion_length(T0, BETAS[0]) * 100:.1f} cm, fission after '
          f'about {dispersion_length(T0, BETAS[0]) / order * 1e3:.1f} mm')
    print(f'Zero dispersion at {zero * 1e9:.0f} nm, blue wave of the first soliton near '
          f'{blue_wave(omega0) * 1e9:.0f} nm')

    guide = NonlinearGuide(omega0, GAMMA, BETAS, raman_fraction=RAMAN_FRACTION)
    pulse = sech_pulse(times - LAUNCH, T0, PEAK_POWER) + shot_noise(POINTS, dt, omega0, arguments.seed)
    run = guide.propagate(pulse, dt, LENGTH, arguments.tolerance, n_records=RECORDS)
    print(f"{run['steps']} steps ({run['rejected']} rejected)")

    spectra = np.fft.fft(run['records'], axis=-1, norm='forward')
    wavelength, density = spectral_density(spectra, run['omega'], omega0)
    for level in (1e-2, 1e-3):
        low, high = width_at(wavelength, density[-1], level)
        print(f'Spectrum at {10.0 * math.log10(level):.0f} dB: {low * 1e9:.0f} .. {high * 1e9:.0f} nm '
              f'({high / low:.2f} : 1)')
    photons = run['action'] / (HBAR * omega0)
    print(f"Photons {photons[0]:.4g} -> {photons[-1]:.4g} (relative change {photons[-1] / photons[0] - 1.0:.1e}), "
          f"energy {run['energy'][0] * 1e9:.4f} -> {run['energy'][-1] * 1e9:.4f} nJ")

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, 'supercontinuum.npz')
    np.savez(path, z=run['z'], wavelength=wavelength, density=density, times=times, envelope=run['envelope'])
    print(f'Saved {path}')
    save_figure(run['z'], wavelength, density)


if __name__ == '__main__':
    main()
