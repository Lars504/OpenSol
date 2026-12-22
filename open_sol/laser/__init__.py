"""Semiconductor-laser package on host numpy (numba for the time loops when installed): a laser diode as plain numbers
or from a computed quantum-well gain map, its light-current curve, modulation response, noise and transients with chirp
(lumped rate equations), and a travelling-wave model of Fabry-Perot, distributed-feedback and amplifier sections;
imports only core.constants, core.model_check and itself at module level (core.kernels inside functions).

Scripting API (SI units; gains per thickness of the active layers, powers in W, envelopes in sqrt(W)):

    from open_sol import laser, quantum_well as qw
    gains = qw.GainModel(qw.solve_bands(stack), refractive_index=3.5).gain_map(wavelengths, densities)
    diode = laser.diode_from_gain_map(gains, wells=5, confinement=0.05, length=300e-6, width=2e-6, group_index=3.7,
                                      internal_loss=1000.0, defect=1e8, auger=5e-41, refractive_index=3.5,
                                      left_reflectivity=0.32, right_reflectivity=0.6, linewidth_enhancement=3.0)
    lumped = laser.LumpedLaser(diode)
    curve = lumped.light_current(np.linspace(0.0, 40e-3, 81))         # currents, left_power, right_power, density
    lumped.small_signal(20e-3).bandwidth
    output = lumped.transient(currents, time_step=1e-12).right        # envelope, time_step, reference_frequency
    waves = laser.TravellingWaveLaser(diode, cells=40, gain_bandwidth=5e12)
    waves.light_current([10e-3, 20e-3]); waves.run(20e-3, 1e-9).right
"""
from .diode import LaserDiode, LogGain, Recombination, TabulatedGain, diode_from_gain_map
from .lumped import LumpedLaser, LumpedState, LumpedTransient, SmallSignal
from .travelling_wave import Grating, TravellingWaveLaser, WaveState, WaveTransient, quarter_wave_mirror_loss
from .waveform import LightCurrent, OpticalWaveform

__all__ = [
    'LaserDiode', 'LogGain', 'TabulatedGain', 'Recombination', 'diode_from_gain_map',
    'LumpedLaser', 'LumpedState', 'LumpedTransient', 'SmallSignal',
    'TravellingWaveLaser', 'Grating', 'WaveState', 'WaveTransient', 'quarter_wave_mirror_loss',
    'OpticalWaveform', 'LightCurrent',
]
