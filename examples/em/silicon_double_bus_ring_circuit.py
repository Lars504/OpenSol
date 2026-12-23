"""
Open_sol example: a complete silicon ring filter from one simulated coupler (3D FDTD + photonic circuit), headless
==================================================================================================================

silicon_ring_coupler_port_sweep_3d.json simulates a straight guide beside half a ring of 3 um radius and gives its S
matrix (what leaves each of the four ports per wave sent into any port). Two copies of that half make a whole ring
between two guides, the second copy turned by 180 degrees:

        drop <- ===== b ===== <- add          a.ring_left  joins b.ring_right
                    (   )                     a.ring_right joins b.ring_left
          in -> ===== a ===== -> through

A field simulation of the whole ring would have to follow light that goes round about a hundred times. The circuit
solver adds up all round trips at once, so the spectrum takes a second.

The script
1. runs the coupler model (about 6 minutes on a GPU, estimated; --reuse reads the last run instead);
2. moves the ring ports back to the ends of the half ring: the model measures them d_ring = 50 nm further out, which
   would make the ring 200 nm longer. Each wave is multiplied by exp(+j beta d), beta from the port's own mode;
3. joins two copies with api.run_circuit and finds the wavelengths where the drop port is brightest;
4. prints coupling, resonances and group index and saves the spectrum.

Reference: measured rings of this size (R 3 um, gap 100 nm, two guides; University of British Columbia, data files of
the SiEPIC ubcpdk package): drop peaks at 1523.70 and 1553.71 nm, 30.0 nm apart. The group index follows from two
neighbouring peaks, n_g = l1 l2 / ((l2 - l1) 2 pi R) = 4.18.

What to expect
--------------
- Compare the group index, or the spacing it gives at the measured wavelengths: the spacing itself grows with the
  wavelength. The absolute peak wavelengths depend on nanometres of width and thickness and are no test.
- The field model has constant indices (its description says why), so the bending of light with wavelength inside
  silicon is missing. A mode calculation of the straight strip gives n_g = 4.06 with constant and 4.19 with real,
  wavelength-dependent indices. The script therefore prints two rows: 'as simulated' (n_g about 4.05, 31 nm) and 'with
  material dispersion', where DISPERSION_GROUP_INDEX is added to the ring's group index by hand (about 4.19, 30 nm).
  That number comes from the mode calculation, not from the field simulation.
- Cells of 20 nm slow the light a little and may raise the group index by about 1 %.
"""

import argparse
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from open_sol import api
from open_sol.core.constants import C0
from open_sol.core.sparameters import SParameters, write_sparameters
from open_sol.model.expressions import evaluate_parameters

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, 'silicon_ring_coupler_port_sweep_3d.json')
OUT_DIR = os.path.join(HERE, 'silicon_double_bus_ring_circuit_out')
RUN_DIR = os.path.join(OUT_DIR, 'coupler_run')

RING_PORTS = ('ring_left', 'ring_right')
MEASURED_PEAKS = (1523.70e-9, 1553.71e-9)   # m
DISPERSION_GROUP_INDEX = 0.136              # n_g of the 500 x 220 nm strip: 4.191 dispersive - 4.055 constant indices
DISPERSION_WAVELENGTH = 1.55e-6             # m, where the constant indices are right
SPECTRUM = {'start': 1.501e-6, 'stop': 1.599e-6, 'points': 9801}   # 0.01 nm steps, inside the simulated range


def coupler_results(reuse):
    """Results of the coupler model: a new run, or the saved one."""
    if reuse:
        results = api.Results.load(RUN_DIR)
    else:
        results = api.run(api.load(MODEL_FILE), out_dir=RUN_DIR, progress=True)
    if results.status != 'completed':
        sys.exit(f'the coupler run did not complete: {results.status} (log in {RUN_DIR})')
    return results


def half_ring_matrix(results, group_index_change):
    """S matrix of the coupler with the ring ports at the ends of the half ring, and the ring radius [m];
    group_index_change is added to the group index of the half ring, with no phase at DISPERSION_WAVELENGTH."""
    parameters = evaluate_parameters(results.spec.parameters)
    radius, ring_end = parameters['R_ring'], parameters['y_ring']
    measured = results.sparameters('em', 'smatrix')
    frequency = measured.frequency
    delay = group_index_change * math.pi * radius / C0                       # s, over the half ring
    factors = np.ones((frequency.size, measured.n_ports), dtype=np.complex128)
    planes = list(measured.reference_planes)
    for name in RING_PORTS:
        index = measured.port_index(name)
        plane = re.fullmatch(r'y = (\S+) m', planes[index])
        if plane is None:
            raise ValueError(f'port {name}: expected a plane y = ... m, got {planes[index]!r}')
        distance = float(plane.group(1)) - ring_end
        if not 0.0 < distance < 0.2e-6:
            raise ValueError(f'port {name}: plane {distance:g} m beyond the half ring, expected a few cells')
        monitor = results.result('em', name)
        order = np.argsort(monitor['frequency'])
        if order.size != frequency.size or not np.allclose(np.asarray(monitor['frequency'])[order], frequency,
                                                           rtol=1e-9, atol=0.0):
            raise ValueError(f'port {name}: the S matrix lacks some wavelengths of the mode monitor')
        beta = 2.0 * math.pi * frequency / C0 * np.asarray(monitor['n_eff'])[order]
        # half of the extra delay at each end of the half ring
        extra_phase = math.pi * (frequency - C0 / DISPERSION_WAVELENGTH) * delay
        factors[:, index] = np.exp(1j * (beta * distance - extra_phase))
        planes[index] = f'y = {ring_end:.6g} m'
    s = factors[:, :, None] * measured.s * factors[:, None, :]
    return SParameters(frequency, s, measured.ports, measured.modes, planes, measured.normalization,
                       phase_reference=measured.phase_reference, source=measured.source), radius


def ring_circuit(file_name):
    """Circuit file content: the half ring of a Touchstone file twice, joined to a ring between two guides."""
    half = {'type': 's_parameter_file', 'parameters': {'file': file_name}}
    return {
        'format': 'open_sol.photonic_circuit', 'version': 1,
        'title': 'Silicon ring between two guides',
        'description': 'Two copies of one simulated half-ring coupler, the upper one turned by 180 degrees.',
        'instances': [{'name': 'a', 'x': 200.0, 'y': 300.0, **half}, {'name': 'b', 'x': 200.0, 'y': 100.0, **half}],
        'connections': [{'first': 'a.ring_left', 'second': 'b.ring_right'},
                        {'first': 'a.ring_right', 'second': 'b.ring_left'}],
        'external_ports': [{'name': 'input', 'port': 'a.bus_in'}, {'name': 'through', 'port': 'a.bus_out'},
                           {'name': 'add', 'port': 'b.bus_in'}, {'name': 'drop', 'port': 'b.bus_out'}],
        'analysis': {'type': 'spectrum', 'common': {}, 'spectrum': dict(SPECTRUM), 'link': {}}}


def drop_peaks(wavelength, drop):
    """Wavelengths [m], ascending, where the drop power has a local maximum above half its largest value, refined by
    a parabola through the three highest samples."""
    order = np.argsort(wavelength)
    wavelength, drop = wavelength[order], drop[order]
    inner = drop[1:-1]
    peaks = []
    for index in np.flatnonzero((inner > drop[:-2]) & (inner >= drop[2:]) & (inner > 0.5 * drop.max())) + 1:
        before, at, after = drop[index - 1:index + 2]
        step = 0.5 * (wavelength[index + 1] - wavelength[index - 1])
        peaks.append(wavelength[index] + 0.5 * step * (before - after) / (before - 2.0 * at + after))
    return np.array(peaks)


def group_index(first, second, radius):
    """Group index of the ring from two neighbouring resonances [m]."""
    return first * second / (abs(second - first) * 2.0 * math.pi * radius)


def report(label, peaks, radius):
    """Peaks and the group index of the pair of neighbours nearest the measured one."""
    print(f"\n{label}: drop peaks at {', '.join(f'{peak * 1e9:.2f}' for peak in peaks)} nm")
    if peaks.size < 2:
        print('  fewer than two resonances found: no spacing')
        return
    middles = 0.5 * (peaks[1:] + peaks[:-1])
    pair = int(np.argmin(np.abs(middles - np.mean(MEASURED_PEAKS))))
    n_g = group_index(peaks[pair], peaks[pair + 1], radius)
    spacing = MEASURED_PEAKS[0] * MEASURED_PEAKS[1] / (n_g * 2.0 * math.pi * radius)
    print(f'  spacing {(peaks[pair + 1] - peaks[pair]) * 1e9:.2f} nm between {peaks[pair] * 1e9:.2f} and '
          f'{peaks[pair + 1] * 1e9:.2f} nm: group index {n_g:.3f}')
    print(f'  at the measured wavelengths this is {spacing * 1e9:.2f} nm '
          f'(measured {(MEASURED_PEAKS[1] - MEASURED_PEAKS[0]) * 1e9:.2f} nm, group index '
          f'{group_index(*MEASURED_PEAKS, radius):.3f})')


def save_spectra(spectra, path):
    """Through and drop power [dB] of each variant with the measured drop peaks as dotted lines."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(spectra), 1, figsize=(8.0, 3.2 * len(spectra)), sharex=True, squeeze=False)
    for axis, (label, wavelength, through, drop) in zip(axes[:, 0], spectra):
        for name, power in (('through', through), ('drop', drop)):
            axis.plot(wavelength * 1e9, 10.0 * np.log10(np.maximum(power, 1e-8)), label=name, linewidth=1.0)
        for index, peak in enumerate(MEASURED_PEAKS):
            axis.axvline(peak * 1e9, color='0.5', linestyle=':', label='measured drop peaks' if index == 0 else None)
        axis.set_title(label)
        axis.set_ylabel('Power (dB)')
        axis.set_ylim(-50.0, 3.0)
        axis.legend(loc='lower right', fontsize=8)
    axes[-1, 0].set_xlabel('Wavelength (nm)')
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f'\nSaved {path}')


def run_double_bus_ring(reuse=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    spectra = []
    with coupler_results(reuse) as results:
        coupler = results.sparameters('em', 'smatrix')
        nearest = int(np.argmin(np.abs(C0 / coupler.frequency - 1.55e-6)))
        into_ring = coupler.power_transfer()[nearest, coupler.port_index('ring_right'), coupler.port_index('bus_in')]
        print(f'\nPower into the ring at 1550 nm: {into_ring:.4f} (published 0.0266)')
        for label, change, stem in (('as simulated', 0.0, 'half_ring'),
                                    ('with material dispersion', DISPERSION_GROUP_INDEX, 'half_ring_dispersive')):
            matrix, radius = half_ring_matrix(results, change)
            table = write_sparameters(os.path.join(OUT_DIR, f'{stem}.s4p'), matrix)
            circuit = ring_circuit(str(table))
            api.save_circuit(ring_circuit(table.name), os.path.join(OUT_DIR, f'{stem}_circuit.json'))
            spectrum = api.run_circuit(circuit)
            for issue in spectrum.issues:
                print(f'{issue.level}: {issue.message}')
            wavelength = C0 / spectrum.sparameters.frequency
            through, drop = spectrum.transmission('through', 'input'), spectrum.transmission('drop', 'input')
            report(label, drop_peaks(wavelength, drop), radius)
            spectra.append((label, wavelength, through, drop))
    save_spectra(spectra, os.path.join(OUT_DIR, 'silicon_double_bus_ring_circuit.png'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Silicon ring filter from one simulated coupler')
    parser.add_argument('--reuse', action='store_true', help='read the last coupler run instead of simulating again')
    run_double_bus_ring(parser.parse_args().reuse)
