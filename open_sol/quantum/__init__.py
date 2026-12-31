"""Quantum package: Gaussian quantum-noise numerics on host numpy (linear open systems, covariances, spectra, conditional
states, feedback) and assemblers from plain numbers for cavity optomechanics, light scattered backwards by running sound
waves, the delayed force of absorbed light that heats, piezo-optomechanical transducers, squeezed-light sources,
levitated particles and quantum-limited sensing;
imports only core.constants and numpy at module level (scipy inside functions)."""
from .counter_propagating import CounterPropagatingLight, RunningWave
from .feedback import (cold_damping, cold_damping_filter, cold_damping_occupation_rwa, conditional_occupation_rwa,
                       conditional_state, minimum_occupation, optimal_feedback_damping_rwa, transduction)
from .gaussian import (DecayChannel, GaussianSystem, LinearModel, NoiseInput, UnstableSystemError, input_covariance,
                       physical_check, rotated_input, squeezed_input, thermal_input, vacuum_input)
from .levitated import (LevitatedAxis, dipole_detection_efficiency, dipole_recoil_heating, epstein_damping)
from .measures import (extremes_over_angle, fdt_energy, fdt_prefactor, fdt_sideband_prefactors, from_db,
                       logarithmic_negativity, occupation, occupation_temperature, purity, quadrature_variance,
                       symplectic_eigenvalues, symplectic_form, thermal_occupation, to_db, variance_extremes)
from .optomechanics import (Drive, MechanicalMode, OptomechanicalSystem, classical_steady_state,
                            dissipative_force_noise, dissipative_spring_weak, optical_damping_weak,
                            optical_spring_weak, optomechanics, resolved_sideband_limit,
                            sideband_cooling_occupation, sideband_rates, static_pull)
from .parametric import (LightSource, after_loss, degenerate_parametric_oscillator, dpo_spectrum_reference,
                         kerr_parametric_pair, kerr_squeezer, nondegenerate_parametric_oscillator,
                         nondegenerate_threshold, squeezing_after_loss_db, total_efficiency)
from .photon_bath import PhotonBath
from .photothermal import (ABSORPTION_CHANNEL, Oscillation, PhotothermalSystem, heat_gain, heat_number,
                           heated_occupation, heated_rates, onset_photon_number, oscillation,
                           signed_onset_photon_number, vibration_response)
from .sensing import (detection_efficiency, homodyne_fisher_rate, imprecision, intensity_fisher_rate,
                      quantum_fisher_rate, squeezed_fisher_rate, squeezed_noise)
from .transducer import (MicrowaveResonator, Transducer, TransducerMode, TransmissionLine, coupling_from_frequencies,
                         electromechanical_coupling, line_coupling, motional_capacitance, resonator_capacitance)

__all__ = [
    'GaussianSystem', 'LinearModel', 'NoiseInput', 'DecayChannel', 'UnstableSystemError',
    'vacuum_input', 'thermal_input', 'squeezed_input', 'input_covariance', 'rotated_input', 'physical_check',
    'occupation', 'quadrature_variance', 'variance_extremes', 'extremes_over_angle', 'to_db', 'from_db', 'purity',
    'symplectic_eigenvalues', 'symplectic_form', 'logarithmic_negativity', 'thermal_occupation',
    'occupation_temperature', 'PhotonBath', 'fdt_energy',
    'fdt_prefactor', 'fdt_sideband_prefactors',
    'optomechanics', 'OptomechanicalSystem', 'MechanicalMode', 'Drive', 'classical_steady_state', 'static_pull',
    'sideband_rates', 'optical_damping_weak', 'optical_spring_weak', 'sideband_cooling_occupation',
    'resolved_sideband_limit', 'dissipative_force_noise', 'dissipative_spring_weak',
    'cold_damping', 'cold_damping_filter', 'conditional_state', 'transduction', 'cold_damping_occupation_rwa',
    'optimal_feedback_damping_rwa', 'conditional_occupation_rwa', 'minimum_occupation',
    'LightSource', 'degenerate_parametric_oscillator', 'nondegenerate_parametric_oscillator', 'kerr_squeezer',
    'kerr_parametric_pair', 'nondegenerate_threshold', 'dpo_spectrum_reference', 'after_loss', 'total_efficiency',
    'squeezing_after_loss_db',
    'LevitatedAxis', 'epstein_damping', 'dipole_recoil_heating', 'dipole_detection_efficiency',
    'quantum_fisher_rate', 'homodyne_fisher_rate', 'intensity_fisher_rate', 'detection_efficiency', 'imprecision',
    'squeezed_noise', 'squeezed_fisher_rate',
    'Transducer', 'TransducerMode', 'MicrowaveResonator', 'TransmissionLine', 'electromechanical_coupling',
    'coupling_from_frequencies', 'line_coupling', 'motional_capacitance', 'resonator_capacitance',
    'CounterPropagatingLight', 'RunningWave',
    'PhotothermalSystem', 'Oscillation', 'ABSORPTION_CHANNEL', 'heat_number', 'heated_rates', 'heated_occupation',
    'heat_gain', 'onset_photon_number', 'signed_onset_photon_number', 'oscillation', 'vibration_response',
]
