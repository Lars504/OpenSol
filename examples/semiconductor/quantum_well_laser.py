"""
Open_sol example: a quantum-well laser from its layers to the light-current curve (drift-diffusion), headless
=============================================================================================================

A quantum well is a layer so thin that the electrons in it have only a few allowed energies. Its thickness therefore
sets the colour of the light it gives off. quantum_well_laser.json holds a 7 nm well of indium gallium arsenide in a
1.52 um laser diode; the program works out the energy levels, the gain and the light emission from the layers.

The script
1. runs the model as it is: a voltage sweep through the laser threshold. It prints current, power and gain, and fits
   threshold current and slope to the points above threshold;
2. runs the same diode as an LED (no mirrors, no chosen wavelength) for wells of 5 to 9 nm, and prints the wavelength of
   the lowest transition beside a direct calculation with open_sol.quantum_well, the package behind the model;
3. saves the light-current curve and the gain spectrum in quantum_well_laser_out.

Option: --reuse reads both saved runs instead of running them again.

What to expect
--------------
Written before the first run: the numbers here are hand estimates, not results.
- Transition of the 7 nm well: near 0.8 eV (1.55 um); a thinner well has a shorter wavelength.
- Threshold: where the modal gain reaches the loss of 1640 1/m, near 0.9 V, at 0.2 to 1 kA/cm^2 (4 to 20 mA for the
  stripe of 2 um x 1 mm). Auger recombination and the assumed mode width decide it.
- Slope: at most 0.57 W/A from both mirrors together, less by the electrons that recombine outside the well.
- The mode width, the internal loss, the dopings, the guiding layers and the intraband time are assumed. The drawing is
  one-dimensional: no current spreads sideways, nothing heats up.
Both runs take a few minutes on the CPU at most (a guess).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from open_sol import api
from open_sol import quantum_well as qw
from open_sol.core.constants import C0, ELEMENTARY_CHARGE, PLANCK
from open_sol.model.expressions import evaluate_parameters
from open_sol.model.spec import SweepSpec

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, 'quantum_well_laser.json')
OUT_DIR = os.path.join(HERE, 'quantum_well_laser_out')

THICKNESSES = [5e-9, 6e-9, 7e-9, 8e-9, 9e-9]    # m
LED_VOLTAGE = 0.8                               # V


# ---- runs ----
def completed_run(spec, name, reuse):
    """Results of `spec`, new or saved under `name`; stops the script unless every sweep value was solved."""
    run_dir = os.path.join(OUT_DIR, name)
    if reuse:
        results = api.Results.load(run_dir)
    else:
        results = api.run(spec, out_dir=run_dir, progress=True)
    if results.status != 'completed' or any(done is False for done in results.sweep()['converged'] or []):
        sys.exit(f'{name}: the run did not complete at every value: {results.status} (log in {run_dir})')
    return results


def thickness_model(spec):
    """The diode as an LED at LED_VOLTAGE, swept over the well thickness."""
    model = spec.copy()
    model.title = 'Quantum-well LED: transition against the well thickness'
    for feature in model.physics_by_name('semiconductor').features:
        if feature.name == 'light':
            feature.params = {'mode': 'led', 'length': 'L_cavity'}
        elif feature.name == 'anode':
            feature.params = {'voltage': LED_VOLTAGE}
        elif feature.name in ('spectrum', 'gain_of_density', 'levels'):
            feature.enabled = False
    model.derived_values = [value for value in model.derived_values if value.name == 'transition_nm']
    model.study.sweep = SweepSpec('t_well', list(THICKNESSES))
    return model


def derived_table(results):
    """{name: array over the sweep} with the swept values under 'values'."""
    sweep = results.sweep()
    table = {name: np.asarray(values, dtype=np.float64) for name, values in sweep['derived'].items()}
    return {'values': np.asarray(sweep['values'], dtype=np.float64), **table}


# ---- laser ----
def fit_threshold(table, parameters):
    """(threshold current [mA], slope [W/A]) of the line through the points whose gain is clamped at the loss; None
    with fewer than two of them."""
    lasing = table['modal_gain'] > 0.995 * parameters['loss_total']
    if np.count_nonzero(lasing) < 2:
        return None
    slope, offset = np.polyfit(table['current_mA'][lasing], table['power_mW'][lasing], 1)
    return -offset / slope, slope


def print_laser(table, wells, fit, parameters):
    print(f"\nwell: lowest transition {table['transition_nm'][0]:.1f} nm, transparent at "
          f"{parameters['lambda0'] * 1e9:.0f} nm from {table['transparency_density'][0]:.3g} 1/m^3 on, "
          f"{wells['electron_subbands']:.0f} electron and {wells['hole_subbands']:.0f} hole levels")
    print('\nvoltage [V]   J [A/cm^2]   current [mA]   power [mW]   modal gain [1/m]')
    for row, voltage in enumerate(table['values']):
        print(f"{voltage:9.2f}   {table['current_density_A_cm2'][row]:10.3g}   {table['current_mA'][row]:12.3g}   "
              f"{table['power_mW'][row]:10.3g}   {table['modal_gain'][row]:14.1f}")
    print(f"cavity loss {parameters['loss_total']:.1f} 1/m")
    if fit is None:
        print('no threshold inside the sweep: raise the last voltages')
    else:
        print(f"threshold {fit[0]:.3g} mA, slope {fit[1]:.3f} W/A (at most {parameters['slope_limit']:.3f})")


# ---- thickness ----
def scripted_transition(thickness):
    """Wavelength [m] of the lowest transition of the same well, straight from open_sol.quantum_well."""
    stack = qw.quantum_wells(qw.ingaasp(0.4672, 1.0), thickness, qw.matched_ingaasp(1.1e-6), outer_thickness=12e-9)
    energy = float(np.min(qw.solve_bands(stack).transition_energies))
    return PLANCK * C0 / (energy * ELEMENTARY_CHARGE)


def print_thickness(table):
    print('\nthickness [nm]   transition [nm]: model   script')
    for thickness, transition in zip(table['values'], table['transition_nm']):
        print(f'{thickness * 1e9:14.1f}   {transition:22.2f}   {scripted_transition(thickness) * 1e9:6.2f}')


# ---- figures ----
def save_figures(table, spectrum, fit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8), layout='constrained')
    left.plot(table['current_mA'], table['power_mW'], 'o-')
    if fit is not None:
        left.axvline(fit[0], color='0.4', linestyle='--', label=f'threshold {fit[0]:.3g} mA')
        left.legend(frameon=False)
    left.set(xlabel='current (mA)', ylabel='power, both mirrors (mW)')
    wavelength = np.asarray(spectrum['x'], dtype=np.float64) * 1e9
    for name, values in spectrum['series'].items():
        if name.startswith('te '):
            right.plot(wavelength, np.asarray(values, dtype=np.float64) * 1e-2, label=f'{name[3:]} 1/m³')
    right.axhline(0.0, color='0.4', linewidth=0.8)
    right.set(xlabel='wavelength (nm)', ylabel='material gain, TE (1/cm)')
    right.legend(frameon=False, fontsize=8)
    for axis in (left, right):
        axis.grid(alpha=0.3)
    path = os.path.join(OUT_DIR, 'laser.png')
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f'saved {path}')


def main():
    parser = argparse.ArgumentParser(description='Quantum-well laser from its layers to the light-current curve.')
    parser.add_argument('--reuse', action='store_true', help='read the saved runs instead of running the models')
    options = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    spec = api.load(MODEL_FILE)
    parameters = evaluate_parameters(spec.parameters)
    with completed_run(spec, 'voltage_run', options.reuse) as results:
        table = derived_table(results)
        fit = fit_threshold(table, parameters)
        print_laser(table, results.sweep_result('semiconductor', 'wells')[0], fit, parameters)
        save_figures(table, results.sweep_result('semiconductor', 'spectrum')[-1], fit)
    with completed_run(thickness_model(spec), 'thickness_run', options.reuse) as results:
        print_thickness(derived_table(results))


if __name__ == '__main__':
    main()
