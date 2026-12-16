"""Circuit package: classical coupled-mode circuit numerics on host numpy (Kerr / Duffing resonators, coupled-resonator
networks with ports and delay lines, nonlinear Schrodinger envelopes along a guide) fed by plain numbers from the
solid's port S-parameters, band dispersion, Kerr and Duffing tables; imports only core.constants and numpy at module
level (scipy inside functions)."""
from .envelope import (SECH_FWHM, attenuation_from_quality, beta2_from_curvature, dispersion_length,
                       fundamental_soliton, nonlinear_length, propagate, sech_pulse, soliton_order, soliton_period,
                       soliton_power, time_grid, wavenumber_kerr)
from .network import CircuitNetwork, DelayLine, guide_line, line_from_s21
from .resonators import (GEOMETRIES, KerrResonator, decay_rate, drive_rate_from_force, fit_resonance,
                         fold_scaled_detunings, fold_scaled_powers, force_from_drive_rate, input_rate,
                         kerr_from_coefficient, modal_amplitude, modal_energy, scaled_roots)

__all__ = [
    'KerrResonator', 'GEOMETRIES', 'decay_rate', 'kerr_from_coefficient', 'modal_energy', 'modal_amplitude',
    'drive_rate_from_force', 'force_from_drive_rate', 'input_rate', 'scaled_roots', 'fold_scaled_powers',
    'fold_scaled_detunings', 'fit_resonance',
    'CircuitNetwork', 'DelayLine', 'guide_line', 'line_from_s21',
    'propagate', 'wavenumber_kerr', 'beta2_from_curvature', 'attenuation_from_quality', 'dispersion_length',
    'nonlinear_length', 'soliton_power', 'soliton_order', 'soliton_period', 'sech_pulse', 'fundamental_soliton',
    'time_grid', 'SECH_FWHM',
]
