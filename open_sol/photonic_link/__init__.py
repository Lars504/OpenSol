"""Optical link package on host numpy (numba for the ring's time loop when installed): bit patterns and drive waveforms,
continuous-wave light, phase, Mach-Zehnder and microring modulators, S-parameter blocks and fibre in the time domain, a
noisy receiver, eye diagrams and bit error rates, and Verilog-A modules of the parts for a circuit simulator; imports
only core.constants, core.model_check and itself at module level (core.kernels and scipy inside functions).

A script chains functions on plain arrays that hold one period of a repeating pattern: drive voltages [V], light as the
complex envelope [sqrt(W)] around a reference frequency [Hz], exp(+j omega t) as in open_sol.circuit and open_sol.laser.
The chain is feed-forward: light reflected back into the laser or between two parts is not in it (module propagation);
open_sol.photonic_circuit solves the same parts as a circuit with light in both directions.

    from open_sol import photonic_link as link
    symbols, samples, rate = link.symbols_from_bits(link.prbs(7)), 32, 25e9
    step, carrier = 1.0 / (rate * samples), 193.4e12
    drive = link.drive_waveform(symbols, (-1.5, 1.5), samples, rise=0.3)                  # [V]
    light = link.continuous_wave(1e-4, drive.size, step, linewidth=1e6)
    #   or LumpedLaser.transient(currents, step).right.envelope, carrier = its reference_frequency
    arm = link.PhaseSection((0.0, math.pi / 4.0), response=link.first_order(30e9))        # V_pi = 4 V
    sent = link.MachZehnder(arm, arm, bias_phase=-0.5 * math.pi).modulate(light, 0.5 * drive, -0.5 * drive, step)
    received = link.fibre(sent, step, carrier, 10e3, loss_db_per_m=2e-4, dispersion=17e-6)
    receiver = link.Receiver(0.8, link.bessel_thomson(0.75 * rate), noise_current=15e-12)
    detected = receiver.detect(received, step)
    estimate = link.estimate_ber(detected.signal, detected.noise, symbols, samples, skip=2)
    estimate.ber, estimate.levels.q_factors, estimate.equivalent_q
    noisy = detected.signal + receiver.draw_noise(received, step, repeats=100)
    link.count_errors(noisy, symbols, samples, estimate.levels, skip=2)                   # errors, bits, lower, upper
    link.eye_diagram(noisy, samples, estimate.levels).histogram

Travelling-wave modulator, from the cross-section of its electrode to the eye. One planar model holds the metals and
dielectrics (whole cross-section, no symmetry plane between unlike conductors) with two uncoupled physics on one mesh,
swept over the frequency f of both: magnetic_fields_ac 'magnetic' with a solid coil, drive current, per conductor and an
impedance_matrix 'Z', the metal skin resolved by the mesh; electric_currents_ac 'currents' with a terminal of the same
name per conductor and an admittance_matrix 'Y'.

    line = link.line_from_fields(results.sweep_result('magnetic', 'Z'), results.sweep_result('currents', 'Y'),
                                 signal='s', ground=('g1', 'g2'))
    # or from one non-magnetic model without a sweep: electric_currents_ac with grounds and a line_parameters 'rlgc'
    line = link.line_from_parameters(results.result('currents', 'rlgc'), signal='s')
    line = line.loaded(link.series_junction(resistance, capacitance, fill=0.9, period=200e-6))   # [ohm m], [F/m]
    line.characteristic_impedance(f), line.index(f), line.loss_db_per_m(f), line.s_parameters(f, length)
    electrode = link.Electrode(line, length, group_index, source_impedance=50.0, termination=45.0)
    electrode.bandwidth(), electrode.longest(50e9)                        # 3 dB electro-optic [Hz], [m]
    arm = link.phase_section_from_modes(bias, n_eff, 0.9 * length, wavelength, response=electrode.time_response())
    source = electrode.dc_transfer * drive                 # drive: open-circuit voltage of the source
    text = link.electrode_section_verilog_a('travelling', dataclasses.replace(arm, response=None), electrode, bias)
"""
from .eye import (BitErrorCount, BitErrorEstimate, EyeDiagram, EyeLevels, count_errors, estimate_ber, eye_diagram,
                  eye_levels, find_delay, sensitivity)
from .line_extraction import (inductance_from_vacuum, line_from_fields, line_from_parameters, loop_admittance,
                              loop_impedance)
from .modulators import (MachZehnder, PhaseSection, RingModulator, RingResponse, continuous_wave,
                         phase_section_from_modes, ring_modulator, voltage_table)
from .propagation import apply_transmission, fibre, fibre_transmission, resample
from .rational import RationalResponse, rational_response
from .receiver import DetectedSignal, Receiver, resistor_noise
from .signals import (PRBS_TAPS, BandLimitedResponse, bessel_thomson, drive_waveform, filtered, first_order, prbs,
                      second_order, symbols_from_bits, tabulated_response)
from .travelling_wave import (Electrode, ShuntLoad, TransmissionLine, line_from_wave, series_junction,
                              tabulated_load)
from .verilog_a import (coupler_verilog_a, electrode_section_verilog_a, phase_section_verilog_a, photodiode_verilog_a,
                        ring_modulator_verilog_a)

__all__ = [
    'prbs', 'PRBS_TAPS', 'symbols_from_bits', 'drive_waveform', 'filtered', 'first_order', 'second_order',
    'bessel_thomson', 'tabulated_response', 'BandLimitedResponse',
    'continuous_wave', 'PhaseSection', 'phase_section_from_modes', 'MachZehnder', 'RingModulator', 'RingResponse',
    'ring_modulator',
    'voltage_table',
    'apply_transmission', 'fibre', 'fibre_transmission', 'resample',
    'Receiver', 'DetectedSignal', 'resistor_noise',
    'find_delay', 'eye_levels', 'EyeLevels', 'eye_diagram', 'EyeDiagram', 'estimate_ber', 'BitErrorEstimate',
    'count_errors', 'BitErrorCount', 'sensitivity',
    'TransmissionLine', 'ShuntLoad', 'series_junction', 'tabulated_load', 'line_from_wave', 'Electrode',
    'line_from_fields', 'line_from_parameters', 'loop_impedance', 'loop_admittance', 'inductance_from_vacuum',
    'rational_response', 'RationalResponse',
    'phase_section_verilog_a', 'electrode_section_verilog_a', 'ring_modulator_verilog_a', 'photodiode_verilog_a',
    'coupler_verilog_a',
]
