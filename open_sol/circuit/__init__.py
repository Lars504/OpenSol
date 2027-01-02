"""Circuit package: classical coupled-mode circuit numerics on host numpy (Kerr / Duffing resonators, coupled-resonator
networks with ports, splitters, diodes, delay lines and thermal noise: phononic circuits; nonlinear Schrodinger
envelopes along a guide, pulses with higher-order dispersion, Raman response, self-steepening, two-photon absorption or
their second harmonic, Lugiato-Lefever Kerr frequency combs of microrings, photonic circuits of S-parameter components)
fed by plain numbers from the solid's port S-parameters, band dispersion, Kerr and Duffing tables, a mode solver's
integrated dispersion and the shared S-parameter results of the solvers; imports only core.constants, core.sparameters
and numpy at module level (scipy inside functions)."""
from .envelope import (SECH_FWHM, attenuation_from_quality, beta2_from_curvature, dispersion_length,
                       fundamental_soliton, nonlinear_length, propagate, sech_pulse, soliton_order, soliton_period,
                       soliton_power, time_grid, wavenumber_kerr)
from .lugiato_lefever import (SILICA_RAMAN_FRACTION, SILICA_RAMAN_TIMES, MicroringComb, NormalisedLLE,
                              dispersion_from_resonances, fft_mode_numbers, integrated_dispersion, kerr_from_gamma,
                              kerr_from_nonlinear_index, kerr_from_photon_coefficient, raman_delay, raman_spectrum,
                              soliton_approximation)
from .network import CircuitNetwork, DelayLine, guide_line, line_from_s21
from .network_dynamics import end_states
from .pulse_propagation import (NonlinearGuide, dispersion_operator, dispersive_wave_offsets, nonlinear_coefficient,
                                poling_walls, propagate_second_harmonic, second_harmonic_coefficient, shot_noise,
                                tabulated_wavenumber)
from .sparameter_network import (Circuit, CircuitWaves, Component, directional_coupler, isolator,
                                 partial_reflector, phase_shifter, ring_add_drop, ring_all_pass, tabulated,
                                 termination, touchstone_component, waveguide, y_splitter)
from .resonators import (GEOMETRIES, KerrResonator, decay_rate, drive_rate_from_force, fit_resonance,
                         fold_scaled_detunings, fold_scaled_powers, force_from_drive_rate, input_rate,
                         kerr_from_coefficient, modal_amplitude, modal_energy, scaled_roots)

__all__ = [
    'KerrResonator', 'GEOMETRIES', 'decay_rate', 'kerr_from_coefficient', 'modal_energy', 'modal_amplitude',
    'drive_rate_from_force', 'force_from_drive_rate', 'input_rate', 'scaled_roots', 'fold_scaled_powers',
    'fold_scaled_detunings', 'fit_resonance',
    'CircuitNetwork', 'DelayLine', 'guide_line', 'line_from_s21', 'end_states',
    'propagate', 'wavenumber_kerr', 'beta2_from_curvature', 'attenuation_from_quality', 'dispersion_length',
    'nonlinear_length', 'soliton_power', 'soliton_order', 'soliton_period', 'sech_pulse', 'fundamental_soliton',
    'time_grid', 'SECH_FWHM',
    'NonlinearGuide', 'propagate_second_harmonic', 'dispersion_operator', 'tabulated_wavenumber',
    'dispersive_wave_offsets', 'shot_noise', 'nonlinear_coefficient', 'second_harmonic_coefficient', 'poling_walls',
    'MicroringComb', 'NormalisedLLE', 'fft_mode_numbers', 'integrated_dispersion', 'dispersion_from_resonances',
    'raman_spectrum', 'raman_delay', 'kerr_from_nonlinear_index', 'kerr_from_gamma', 'kerr_from_photon_coefficient',
    'soliton_approximation', 'SILICA_RAMAN_FRACTION', 'SILICA_RAMAN_TIMES',
    'Circuit', 'CircuitWaves', 'Component', 'tabulated', 'touchstone_component', 'waveguide', 'phase_shifter',
    'directional_coupler', 'y_splitter', 'partial_reflector', 'isolator', 'termination', 'ring_all_pass',
    'ring_add_drop',
]
