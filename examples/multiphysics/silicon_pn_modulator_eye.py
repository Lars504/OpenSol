"""
Open_sol example: a silicon pn modulator from its doping to the eye diagram (drift-diffusion + modes + link), headless
======================================================================================================================

A voltage on a reverse-biased pn junction pulls holes out of a silicon waveguide. The light in it then runs a little
slower. Two such guides side by side (a Mach-Zehnder interferometer) turn that delay into bright and dark light, and so
into bits. silicon_pn_modulator.json holds the cross-section of one guide; this script does the rest.

The script
1. runs the model as it is: carriers and guided mode at reverse biases from 0 to 8 V. The result is the phase shift per
   mm, the loss per mm and the efficiency V_pi L (voltage times length for a phase shift of pi);
2. runs the same cross-section once more without the light, now with a small alternating voltage on the junction, for
   its capacitance and series resistance. The mode solver has no such study, so the script switches the study of a copy
   of the model (small_signal_model) and one file still holds the whole device;
3. drives one arm of the interferometer with 40 Gbit/s on-off data, holds the other, equal arm at the mean voltage and
   sends the light to a standard receiver filter;
4. prints the tables and saves the figures in silicon_pn_modulator_eye_out.

Options: --reuse reads both saved runs instead of running them again; --electrode replaces the lumped junction by a
travelling-wave electrode, whose line data (LINE below) are assumed and belong to no published device.

Definitions
-----------
- phase shift per length: 2 pi (n_eff(V) - n_eff(0)) / lambda. n_eff rises with the reverse bias.
- V_pi L between the drive levels V1 and V2: lambda (V2 - V1) / (2 (n_eff(V2) - n_eff(V1))).
- small signal: Y = j w C / (1 + j w R C) per length; C = Im Y / w at 1 GHz, R = Re(1 / Y) at 10 GHz, corner frequency
  1 / (2 pi R C). R leaves out the contact resistance, as the published number does.
- eye: the drive goes from V1 = 0.5 V to V1 + swing, always reverse biased (a bias tee). The working point is the steep
  half-way point of the interferometer at the mean phase of the two levels. The extinction ratio is mean 'one' over
  mean 'zero' power behind the receiver filter. There is no noise, hence no bit error rate.

Reference: D. J. Thomson, F. Y. Gardes, G. T. Reed et al., "High contrast 40Gbit/s optical modulation in silicon",
Optics Express 19(12), 11507-11516 (2011); the numbers are in PUBLISHED. Its dopings are used here. Its rib size, slab
thickness, junction position and contact distances were not available: the model file marks those as assumed.

What to expect
--------------
Written before the first run: the numbers here are hand estimates, not results.
- V_pi L: 2 to 4 V cm against the published 2.7 V cm. The first number to look at; the assumed geometry decides it.
- Loss: about 1 dB/mm against 4 dB/mm. The model has only the absorption by free carriers, no rough walls, no damage by
  the implants and no doping that is spread out or misplaced. A simulated loss near 4 dB/mm would be a reason for doubt.
- 1 / R: about 150 S/m against 154 S/m. It follows from the doping and the assumed distance to the contacts.
- C: 0.6e-10 to 1.4e-10 F/m at 4 V. The script prints a plate capacitor beside it: slab height and full rib height.
- Eye: better than the published 3.5 dB (1 mm) and 10 dB (3.5 mm) where V_pi L is about 2.7 V cm or less. Electrode,
  driver, unequal arms and noise of the real device are missing, and the junction alone hardly slows 40 Gbit/s down
  (corner near 200 GHz). The source gives two drive voltages; which one belongs to the extinction ratios is not known
  here, so each row shows the same published value.
- The junction does not break down in the model, but a real one may at the higher voltages.
Both runs take some minutes on the CPU (a guess).
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from open_sol import api
from open_sol import photonic_link as link
from open_sol.core.constants import ELEMENTARY_CHARGE, EPS0, K_B
from open_sol.model.expressions import evaluate_parameters
from open_sol.model.spec import StudySpec, SweepSpec

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, 'silicon_pn_modulator.json')
OUT_DIR = os.path.join(HERE, 'silicon_pn_modulator_eye_out')

PUBLISHED = {'v_pi_l': 0.027, 'loss': 4.0, 'conductance': 154.0,         # V m, dB/mm, S/m
             'extinction': {1.0e-3: 3.5, 3.5e-3: 10.0}}                  # dB at 40 Gbit/s, by length [m]

# small-signal run
AC_BIASES = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]                               # V
AC_FREQUENCIES = [1e9, 1e10, 1e11]                                       # Hz: C at the first, R at the second

# drive and link
BIT_RATE = 40e9                                                          # published
SWINGS = (4.0, 6.5)                                                      # V peak to peak, published
LENGTHS = tuple(PUBLISHED['extinction'])                                 # m
LOWEST_BIAS = 0.5                                                        # V, assumed: keeps the junction depleted
RISE_TIME = 10e-12                                                       # s, 0 to 100 % of a driver edge, assumed
SAMPLES = 32                                                             # per bit

# --electrode: an assumed coplanar line of about 60 ohm without the junction, not data of a published device
LINE = {'inductance': 4.0e-7, 'capacitance': 1.1e-10,                    # H/m outside the metal, F/m
        'resistance': 900.0, 'skin_corner': 1e9,                         # ohm/m at 0 Hz; above the corner ~ sqrt(f)
        'highest': 3e11, 'source': 50.0, 'termination': 50.0}            # Hz, ohm, ohm


# ---- runs ----
def completed_run(spec, name, reuse):
    """Results of `spec`, new or saved under `name`; stops the script unless every bias was solved."""
    run_dir = os.path.join(OUT_DIR, name)
    if reuse:
        results = api.Results.load(run_dir)
    else:
        results = api.run(spec, out_dir=run_dir, progress=True)
    if results.status != 'completed' or any(done is False for done in results.sweep()['converged'] or []):
        sys.exit(f'{name}: the run did not complete at every bias: {results.status} (log in {run_dir})')
    return results


def small_signal_model(spec):
    """The model without its light, as a frequency_response study of the junction over AC_BIASES."""
    model = spec.copy()
    model.title = 'Silicon pn modulator: capacitance and series resistance (small signal)'
    model.physics = [model.physics_by_name('semiconductor')]
    model.couplings, model.derived_values = [], []
    del model.material('doped_silicon').properties['sigma_e']            # read by the mode solver only
    for feature in model.physics[0].features:
        if feature.name == 'admittance':
            feature.enabled = True
    model.study = StudySpec('frequency_response', {'frequencies': list(AC_FREQUENCIES), 'snapshots': 'last'},
                            ['semiconductor.V'], SweepSpec('V_R', list(AC_BIASES), reuse_build=True))
    return model


# ---- tables ----
def mode_tables(results):
    """Arrays over the bias: voltage [V], effective index, loss [dB/m] and group index."""
    sweep = results.sweep()
    derived = {name: np.asarray(values, dtype=np.float64) for name, values in sweep['derived'].items()}
    tables = {'voltage': np.asarray(sweep['values'], dtype=np.float64), 'n_eff': derived['n_eff_1'],
              'loss': 100.0 * derived['loss_1'], 'n_group': derived['n_group_1']}
    for name, values in tables.items():
        if not np.all(np.isfinite(values)):
            sys.exit(f'{name} is not finite at every bias: {values}')
    if np.min(derived['te_fraction_1']) < 0.8:
        sys.exit(f"mode 1 is not the quasi-TE mode (te_fraction {derived['te_fraction_1']}): raise n_modes and pick it")
    if np.any(np.diff(tables['n_eff']) <= 0.0):
        sys.exit(f"the effective index does not rise with the reverse bias: {tables['n_eff']}")
    return tables


def junction_tables(results):
    """Arrays over AC_BIASES: capacitance [F/m] at the first frequency and series resistance [ohm m] at the others."""
    capacitance, resistance = [], []
    for run in results.sweep_result('semiconductor', 'admittance'):
        if run is None or not np.allclose(run['x'], AC_FREQUENCIES, rtol=1e-9, atol=0.0):
            sys.exit('the small-signal run lacks a bias or a frequency (saved with other settings?)')
        admittance = np.asarray(run['series']['Y_re']) + 1j * np.asarray(run['series']['Y_im'])
        capacitance.append(admittance[0].imag / (2.0 * math.pi * AC_FREQUENCIES[0]))
        resistance.append((1.0 / admittance[1:]).real)
    capacitance, resistance = np.array(capacitance), np.array(resistance)
    if not (np.all(capacitance > 0.0) and np.all(resistance > 0.0)):
        sys.exit(f'capacitance or series resistance not above 0: {capacitance}, {resistance}')
    return {'voltage': np.array(AC_BIASES), 'capacitance': capacitance, 'resistance': resistance[:, 0],
            'resistance_high': resistance[:, 1]}


def plate_capacitance(parameters, voltage):
    """Depletion capacitance [F/m] of an abrupt junction as high as the slab and as high as the rib."""
    donors, acceptors = parameters['N_D'], parameters['N_A']
    thermal = K_B * 300.0 / ELEMENTARY_CHARGE
    built_in = thermal * math.log(donors * acceptors / parameters['n_i'] ** 2)
    permittivity = EPS0 * parameters['eps_si']
    width = np.sqrt(2.0 * permittivity * (built_in + voltage - 2.0 * thermal) / ELEMENTARY_CHARGE
                    * (1.0 / donors + 1.0 / acceptors))
    return permittivity * parameters['h_slab'] / width, permittivity * parameters['h_si'] / width


def print_modes(tables, wavelength):
    voltage, n_eff = tables['voltage'], tables['n_eff']
    print('\nbias [V]   n_eff      phase [rad/mm]   loss [dB/mm]')
    for row, index in enumerate(n_eff):
        phase = 2.0 * math.pi * (index - n_eff[0]) / wavelength * 1e-3
        print(f"{voltage[row]:7.2f}   {index:.6f}   {phase:10.4f}   {tables['loss'][row] * 1e-3:12.3f}")
    law = link.voltage_table(voltage, n_eff)
    print('\ndrive [V]       V_pi L [V cm]')
    for swing in SWINGS:
        high = LOWEST_BIAS + swing
        product = wavelength * swing / (2.0 * float(law(high) - law(LOWEST_BIAS)))
        print(f'{LOWEST_BIAS:.1f} to {high:.1f}   {product * 100.0:10.2f}')
    print(f"published       {PUBLISHED['v_pi_l'] * 100.0:10.2f}   and {PUBLISHED['loss']:.1f} dB/mm loss, which holds "
          'more than the absorption by carriers')


def print_junction(junction, parameters):
    print(f'\nbias [V]   C [F/m]     plates: slab, rib [F/m]   1/R [S/m]   1/R at {AC_FREQUENCIES[2] * 1e-9:.0f} GHz   '
          'corner [GHz]')
    for row, voltage in enumerate(junction['voltage']):
        capacitance, resistance = junction['capacitance'][row], junction['resistance'][row]
        slab, rib = plate_capacitance(parameters, voltage)
        print(f"{voltage:7.2f}   {capacitance:.3e}   {slab:.2e}  {rib:.2e}      {1.0 / resistance:9.1f}   "
              f"{1.0 / junction['resistance_high'][row]:14.1f}   "
              f'{1e-9 / (2.0 * math.pi * resistance * capacitance):12.0f}')
    print(f"published theory, without contacts:             {PUBLISHED['conductance']:9.1f}")


# ---- link ----
def assumed_line():
    """TransmissionLine of LINE with the skin effect R sqrt(1 + 2 j f / f_c), whose imaginary part is the inductance
    inside the metal."""
    frequency = np.linspace(0.0, math.sqrt(LINE['highest']), 120) ** 2
    corner = LINE['skin_corner']
    skin = LINE['resistance'] * np.sqrt(1.0 + 2j * frequency / corner)
    internal = np.full(frequency.size, LINE['resistance'] / (2.0 * math.pi * corner))
    internal[1:] = skin.imag[1:] / (2.0 * math.pi * frequency[1:])
    return link.TransmissionLine(frequency, skin.real, LINE['inductance'] + internal, 0.0, LINE['capacitance'])


def electrical_response(tables, junction, bias, length, electrode):
    """(response from the drive to the junction, its 3 dB bandwidth [Hz]) with C and R at the mean bias."""
    capacitance = float(link.voltage_table(junction['voltage'], junction['capacitance'])(bias))
    resistance = float(link.voltage_table(junction['voltage'], junction['resistance'])(bias))
    if not electrode:
        corner = 1.0 / (2.0 * math.pi * resistance * capacitance)
        return link.first_order(corner), corner
    line = assumed_line().loaded(link.series_junction(resistance, capacitance))
    group_index = float(link.voltage_table(tables['voltage'], tables['n_group'])(bias))
    wave = link.Electrode(line, length, group_index, LINE['source'], LINE['termination'])
    return wave.time_response(), wave.bandwidth()


def modulated_eye(tables, junction, wavelength, length, swing, electrode):
    """One arm driven between LOWEST_BIAS and LOWEST_BIAS + swing, the other held at the mean: dict of the eye."""
    symbols = link.symbols_from_bits(link.prbs(7))
    step = 1.0 / (BIT_RATE * SAMPLES)
    levels = np.array([LOWEST_BIAS, LOWEST_BIAS + swing])
    middle = float(np.mean(levels))
    response, bandwidth = electrical_response(tables, junction, middle, length, electrode)
    arm = link.phase_section_from_modes(tables['voltage'], tables['n_eff'], length, wavelength,
                                        loss_db_per_m=tables['loss'], response=response)
    # sum port: |exp(-j (phase_1 + bias)) + exp(-j phase_2)|^2, so the power rises with phase_1 at -pi/2
    working_point = -0.5 * math.pi - float(np.mean(arm.phase(levels)) - arm.phase(middle))
    interferometer = link.MachZehnder(arm, arm, bias_phase=working_point)
    drive = link.drive_waveform(symbols, levels, SAMPLES, rise=RISE_TIME * BIT_RATE)
    light = link.continuous_wave(1.0, drive.size, step)                  # 1 W: powers are shares of the input
    sent = interferometer.modulate(light, drive, np.full(drive.size, middle), step)
    receiver = link.Receiver(1.0, link.bessel_thomson(0.75 * BIT_RATE))
    signal = receiver.detect(sent, step).signal
    eye = link.eye_levels(signal, symbols, SAMPLES)
    return {'length': length, 'swing': swing, 'bandwidth': bandwidth, 'arm_loss': float(arm.loss_db(middle)),
            'one': float(np.max(eye.means)), 'extinction': 10.0 * math.log10(eye.extinction_ratio),
            'static': 10.0 * math.log10(static_extinction(interferometer, levels, middle)),
            'diagram': link.eye_diagram(signal, SAMPLES, eye)}


def static_extinction(interferometer, levels, middle):
    """Power ratio of the two levels when the voltage has settled."""
    field, _ = interferometer.transmission(levels, np.full(levels.size, middle))
    power = np.abs(field) ** 2
    return float(np.max(power) / np.min(power))


def print_eyes(eyes):
    print(f'\n{BIT_RATE * 1e-9:.0f} Gbit/s, one arm driven:')
    print('length [mm]   swing [V]   bandwidth [GHz]   arm loss [dB]   loss of a one [dB]   extinction [dB]: slow   '
          'eye   published')
    for eye in eyes:
        print(f"{eye['length'] * 1e3:8.1f}   {eye['swing']:9.1f}   {eye['bandwidth'] * 1e-9:12.0f}   "
              f"{eye['arm_loss']:13.2f}   {-10.0 * math.log10(eye['one']):15.2f}   {eye['static']:22.1f}   "
              f"{eye['extinction']:6.1f}   {PUBLISHED['extinction'][eye['length']]:7.1f}")


# ---- figures ----
def save_figures(results, tables, junction, eyes, parameters):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def save(figure, name):
        figure.savefig(os.path.join(OUT_DIR, name), dpi=150)
        plt.close(figure)
        print(f'saved {os.path.join(OUT_DIR, name)}')

    voltage = tables['voltage']
    figure, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), layout='constrained')
    phase = 2.0 * math.pi * (tables['n_eff'] - tables['n_eff'][0]) / parameters['lambda0'] * 1e-3
    axes[0, 0].plot(voltage, phase, 'o-')
    axes[0, 0].set_ylabel('phase shift (rad/mm)')
    axes[0, 1].plot(voltage, tables['loss'] * 1e-3, 'o-')
    axes[0, 1].set_ylabel('loss by carriers (dB/mm)')
    slab, rib = plate_capacitance(parameters, voltage)
    axes[1, 0].plot(junction['voltage'], junction['capacitance'] * 1e10, 'o-', label='simulated')
    axes[1, 0].plot(voltage, slab * 1e10, '--', color='0.4', label='plates, slab height')
    axes[1, 0].plot(voltage, rib * 1e10, ':', color='0.4', label='plates, rib height')
    axes[1, 0].set_ylabel('capacitance (pF/cm)')
    axes[1, 1].plot(junction['voltage'], 1.0 / junction['resistance'], 'o-', label='simulated')
    axes[1, 1].axhline(PUBLISHED['conductance'], color='0.4', linestyle='--', label='published theory')
    axes[1, 1].set_ylabel('series conductance (S/m)')
    for axis in axes.flat:
        axis.set_xlabel('reverse bias (V)')
        axis.grid(alpha=0.3)
    for axis in axes[1]:
        axis.legend(frameon=False)
    save(figure, 'tables.png')

    figure, axes = plt.subplots(3, 1, figsize=(7.0, 6.0), sharex=True, layout='constrained')
    maps = [('semiconductor.P', 0, f'holes at {voltage[0]:g} V (1/cm³)', 1e-6),
            ('semiconductor.P', -1, f'holes at {voltage[-1]:g} V (1/cm³)', 1e-6),
            ('modes.sz', 0, 'light: power density of 1 W (W/um²)', 1e-12)]
    for axis, (name, index, title, unit) in zip(axes, maps):
        data = results.sweep_field(index, name)
        limit = parameters['N_A'] * 1e-6 if name == 'semiconductor.P' else None
        image = axis.pcolormesh(data.x_centers * 1e6, data.y_centers * 1e6, data.values.T * unit, vmin=0.0, vmax=limit,
                                shading='nearest', cmap='magma', rasterized=True)
        axis.set(title=title, ylabel='y (um)', aspect='equal', ylim=(0.5, 1.12),
                 xlim=((parameters['x_left'] - 3e-7) * 1e6, (parameters['x_right'] + 3e-7) * 1e6))
        figure.colorbar(image, ax=axis)
    axes[-1].set_xlabel('x (um)')
    save(figure, 'maps.png')

    figure, axes = plt.subplots(len(LENGTHS), len(SWINGS), figsize=(9.0, 6.4), sharex=True, squeeze=False,
                                layout='constrained')
    for axis, eye in zip(axes.flat, eyes):
        diagram = eye['diagram']
        axis.plot(diagram.times / BIT_RATE * 1e12, diagram.traces.T, color='tab:blue', linewidth=0.6, alpha=0.4)
        axis.set_title(f"{eye['length'] * 1e3:g} mm, {eye['swing']:g} V: {eye['extinction']:.1f} dB", fontsize=10)
        axis.set_ylim(bottom=0.0)
        axis.grid(alpha=0.3)
    for axis in axes[-1]:
        axis.set_xlabel('time (ps)')
    for axis in axes[:, 0]:
        axis.set_ylabel('received power / laser power')
    save(figure, 'eyes.png')


def main():
    parser = argparse.ArgumentParser(description='Silicon pn modulator from the doping to the eye diagram.')
    parser.add_argument('--reuse', action='store_true', help='read the saved runs instead of running the models')
    parser.add_argument('--electrode', action='store_true',
                        help='travelling-wave electrode with assumed line data instead of a lumped junction')
    options = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    spec = api.load(MODEL_FILE)
    parameters = evaluate_parameters(spec.parameters)
    with completed_run(small_signal_model(spec), 'small_signal_run', options.reuse) as results:
        junction = junction_tables(results)
    with completed_run(spec, 'bias_run', options.reuse) as results:
        tables = mode_tables(results)
        print_modes(tables, parameters['lambda0'])
        print_junction(junction, parameters)
        eyes = [modulated_eye(tables, junction, parameters['lambda0'], length, swing, options.electrode)
                for length in LENGTHS for swing in SWINGS]
        print_eyes(eyes)
        save_figures(results, tables, junction, eyes, parameters)


if __name__ == '__main__':
    main()
