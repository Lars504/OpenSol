"""
Open_sol example: how much light a silicon grating coupler puts into an optical fibre (3D FDTD + mode overlap), headless
========================================================================================================================

silicon_grating_coupler_3d.json simulates a grating of 20 grooves in a 220 nm silicon film: light arrives in the film
and leaves mostly upwards and downwards. This script finds the share of it that enters a fibre above the grating. The
fibre carries one mode, a round Gaussian spot of 10.4 um diameter, and takes only light whose shape and phase match it.

The script
1. runs the model (about 11 minutes on a GPU, estimated; --coarse about 1 minute; --reuse reads the last run instead)
   and saves the complex E_y and H_x on the horizontal plane 'up', 1 um above the film;
2. computes the overlap of that field with the fibre mode for every wavelength, fibre angle and fibre position;
3. prints the best angle and position at 1550 nm, the efficiency and where the rest of the light goes, and saves a
   figure with the spectrum and the map of angle and position.

One pulse holds all of it: angle and position only change the mode the field is compared with, not the simulation.

The overlap
-----------
A fibre tilted by theta from the vertical towards +x, in a material of index n, has the mode (e^(+j omega t))

    E_f = y^ psi,   H_fx = -(n / eta0) cos(theta) psi,
    psi = exp(-((d cos(theta))^2 + y^2) / w^2) exp(-j k0 n d sin(theta)),   d = x - x_fibre,  w = 5.2 um.

Above the grating the simulated field is a sum of upward waves, E = a E_f + (waves orthogonal to the fibre mode). The
form X = int (E x H_f* + E_f* x H) . z^ dx dy picks out a: orthogonal waves give zero, and E = E_f gives 2 S_f with
S_f = int Re(E_f x H_f*) . z^ dx dy = (n / eta0) pi w^2 / 2. So a = X / (2 S_f), the fibre receives |a|^2 S_f, and

    efficiency = |X|^2 / (4 S_f S_in),   X = int psi* [(n / eta0) cos(theta) E_y - H_x] dx dy,

S_in being the launched power in the guide. All powers here are Re(E x H*) without the factor 1/2, which cancels. The
tilt needs no factor of its own: the footprint on the plane is 1 / cos(theta) longer, the vertical flux cos(theta)
smaller. The fibre can never take more than the plane 'up' transmits; the script stops if it does.

By reciprocity the same share of light goes from the fibre into the guide's lowest mode.

Reference: R. Marchetti, C. Lacava, L. Carroll, K. Gradkowski, P. Minzioni, "Coupling strategies for silicon photonics
integrated chips", Photonics Research 7(2), 201-239 (2019), doi 10.1364/PRJ.7.000201. Uniform gratings in 220 nm silicon
on 2 um oxide stay below 60 %; simulated losses with a 10.4 um fibre mode are about 3.6 to 4.7 dB (44 to 34 %).

What to expect
--------------
- The efficiency of this model is not known yet. 30 to 60 % agrees with the reference. Fibre angle, material above the
  film and peak wavelength of the published gratings are not known here: oxide above the film is assumed, angle and
  position are searched.
- Hand estimate of the angle from the grating equation: about 10 degrees from the vertical in the oxide, which is 15
  degrees in air.
- Left out: the end face of the fibre (its glass has the index of the oxide), the spreading of the fibre mode over the
  1 um between fibre and film (it is flat over tens of um), and the taper that narrows the guide to 0.5 um.
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from open_sol import api
from open_sol.core.constants import C0, ETA0
from open_sol.model.expressions import evaluate_parameters

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, 'silicon_grating_coupler_3d.json')
OUT_DIR = os.path.join(HERE, 'silicon_grating_coupler_3d_out')
RUN_DIR = os.path.join(OUT_DIR, 'grating_run')
PLANE_FILE = os.path.join(OUT_DIR, 'plane_up.npz')

MODE_FIELD_DIAMETER = 10.4e-6            # m, 1/e^2 power diameter of the fibre mode (standard fibre, as published)
PUBLISHED_LOSS = (3.6, 4.7)              # dB, uniform gratings
PUBLISHED_LIMIT = 0.60                   # uniform grating without mirror below it
WAVELENGTH = 1.55e-6                     # m, where the fibre is aligned
ANGLES = np.arange(-100, 301) * 0.1      # deg from the vertical, inside the material above the film
POSITION_STEP = 50e-9                    # m, along the grating
FLUX_MARGIN = 1.03                       # the fibre may exceed the upward flux by this much (sampling), not more


def plane_field(results):
    """Complex E_y and H_x (n_wavelengths, n_x, n_y) of the flux plane 'up' of a live run with coordinates, area
    weights and the factor that adds the mirrored half."""
    monitor = results.session.features[('em', 'up')]
    domain = results.session.domain
    for pair, e_field, h_field in monitor.host_pairs():
        if (pair['e'], pair['h']) == ('ey', 'hx'):
            break
    else:
        raise RuntimeError("the flux plane 'up' holds no E_y / H_x samples: is its normal still z?")
    faces = pair['face_slice']   # face f lies on cell edge f + 1
    area = np.array(pair['area'], dtype=np.float64)
    if faces.start == 0:
        # the monitor has no samples on the mirror plane (edge 0) and leaves out the half cell beside it, about 1 % of
        # the efficiency; E_y and H_x are even there, so the first sample stands for it
        widths = np.diff(domain.cell_edges()[1][:3])
        area[:, 0] *= 1.0 + widths[0] / (widths[0] + widths[1])
    return {'frequency': np.asarray(monitor.frequencies, dtype=np.float64),
            'x': np.asarray(domain.cell_centers()[0][pair['cell_slice']], dtype=np.float64),
            'y': np.asarray(domain.cell_edges()[1][faces.start + 1:faces.stop + 1], dtype=np.float64),
            'area': area,
            'mirror_factor': float(results.result('em', 'up')['mirror_factor']),
            'e_y': e_field.astype(np.complex64), 'h_x': h_field.astype(np.complex64)}


def grating_run(reuse, coarse):
    """(parameters, {feature: result}, plane field) of a new run or of the saved one."""
    if reuse:
        results = api.Results.load(RUN_DIR)
        with np.load(PLANE_FILE) as saved:
            plane = {name: saved[name] for name in saved.files}
    else:
        os.makedirs(OUT_DIR, exist_ok=True)
        if os.path.exists(PLANE_FILE):   # never beside a newer run that failed
            os.remove(PLANE_FILE)
        results = api.run(api.load(MODEL_FILE), out_dir=RUN_DIR, progress=True,
                          parameters={'coarse': '2'} if coarse else None)
    with results:
        if results.status != 'completed':
            sys.exit(f'the grating run did not complete: {results.status} (log in {RUN_DIR})')
        if not reuse:
            plane = plane_field(results)
            np.savez(PLANE_FILE, **plane)
        features = {name: results.result('em', name) for name in ('guide_in', 'through', 'up', 'down', 'pattern')}
        parameters = evaluate_parameters(results.spec.parameters)
    for name in ('guide_in', 'through', 'up', 'down'):
        if not np.allclose(features[name]['frequency'], plane['frequency'], rtol=1e-9, atol=0.0):
            raise ValueError(f"'{name}' and the saved plane have different wavelengths: run without --reuse")
    return parameters, features, plane


def fibre_efficiency(plane, launched, index, mode_diameter, positions):
    """Share of the launched power entering the fibre mode (n_wavelengths, n_angles, n_positions); module docstring."""
    waist = 0.5 * mode_diameter
    admittance = index / ETA0
    fibre_power = admittance * math.pi * waist ** 2 / 2.0
    x, wavenumber = plane['x'], 2.0 * math.pi * plane['frequency'] / C0 * index
    # psi is a product of an x and a y factor: sum over y once
    weights = plane['mirror_factor'] * plane['area'] * np.exp(-(plane['y'] / waist) ** 2)
    e_line = np.einsum('fxy,xy->fx', plane['e_y'], weights)
    h_line = np.einsum('fxy,xy->fx', plane['h_x'], weights)
    offsets = positions[:, None] - x[None, :]
    efficiency = np.empty((plane['frequency'].size, ANGLES.size, positions.size))
    for number, angle in enumerate(np.radians(ANGLES)):
        # the phase k x_fibre sin(angle) of psi* is the same for all x and drops out of |X|
        field = ((admittance * math.cos(angle) * e_line - h_line)
                 * np.exp(1j * math.sin(angle) * wavenumber[:, None] * x[None, :]))
        spot = np.exp(-(offsets * math.cos(angle) / waist) ** 2).T
        efficiency[:, number] = (field.real @ spot) ** 2 + (field.imag @ spot) ** 2
    return efficiency / (4.0 * fibre_power * launched[:, None, None])


def bandwidth_1db(wavelength, spectrum):
    """(width [m] within 1 dB of the peak, whether both edges lie inside the simulated range); wavelength ascending."""
    level, peak = spectrum.max() * 10.0 ** -0.1, int(np.argmax(spectrum))
    edges, inside = [], True
    for step, end in ((-1, 0), (1, spectrum.size - 1)):
        index = peak
        while index != end and spectrum[index] >= level:
            index += step
        if spectrum[index] >= level:
            edges.append(wavelength[index])
            inside = False
        else:
            edges.append(np.interp(level, [spectrum[index], spectrum[index - step]],
                                   [wavelength[index], wavelength[index - step]]))
    return edges[1] - edges[0], inside


def decibel(share):
    return -10.0 * math.log10(share)


def report(parameters, features, plane, mode_diameter):
    """Prints the results; returns what the figure needs."""
    launched = np.asarray(features['guide_in']['series']['power_positive'])
    shares = {'up, towards the fibre': np.asarray(features['up']['power']) / launched,
              'down, into the wafer': -np.asarray(features['down']['power']) / launched,
              'reflected in the guide': np.asarray(features['guide_in']['series']['power_negative']) / launched,
              'still in the guide behind the grating':
                  np.asarray(features['through']['series']['power_positive']) / launched}
    index, start = parameters['n_clad'], parameters['x_grating']
    length = parameters['n_periods'] * parameters['period']
    positions = start + np.linspace(0.0, length, round(length / POSITION_STEP) + 1)
    efficiency = fibre_efficiency(plane, launched, index, mode_diameter, positions)

    upward = shares['up, towards the fibre']
    best = efficiency.max(axis=(1, 2))
    if np.any(best > FLUX_MARGIN * upward):
        worst = int(np.argmax(best / upward))
        raise RuntimeError(f'the fibre would take {best[worst]:.4f} of the light at '
                           f"{C0 / plane['frequency'][worst] * 1e9:.1f} nm, but only {upward[worst]:.4f} goes up: the "
                           'overlap or its normalisation is wrong')

    wavelength = C0 / plane['frequency']
    centre = int(np.argmin(np.abs(wavelength - WAVELENGTH)))
    angle_number, position_number = np.unravel_index(np.argmax(efficiency[centre]), efficiency[centre].shape)
    if angle_number in (0, ANGLES.size - 1) or position_number in (0, positions.size - 1):
        print('Warning: the best fibre lies at the edge of the searched angles or positions, a better one may exist')
    angle, position = ANGLES[angle_number], positions[position_number]
    aligned = efficiency[:, angle_number, position_number]
    order = np.argsort(wavelength)
    ascending, spectrum = wavelength[order], aligned[order]
    peak = int(np.argmax(spectrum))
    width, inside = bandwidth_1db(ascending, spectrum)

    print(f"\nCell size factor {parameters['coarse']:g}, index above the film {index:g}, fibre mode "
          f'{mode_diameter * 1e6:.1f} um')
    sine = index * math.sin(math.radians(angle))
    in_air = f' ({math.degrees(math.asin(sine)):.1f} in air)' if index != 1.0 and abs(sine) < 1.0 else ''
    print(f'Best fibre at {wavelength[centre] * 1e9:.1f} nm: {angle:.1f} degrees from the vertical{in_air}, '
          f'{(position - start) * 1e6:.2f} um behind the first groove')
    print(f'  efficiency {aligned[centre]:.3f}, loss {decibel(aligned[centre]):.2f} dB '
          f'(published: loss {PUBLISHED_LOSS[0]} to {PUBLISHED_LOSS[1]} dB, efficiency below {PUBLISHED_LIMIT:.2f})')
    print(f'  = share going up {upward[centre]:.3f} x match with the fibre mode '
          f'{aligned[centre] / upward[centre]:.3f}')
    print(f'This fibre against wavelength: peak {spectrum[peak]:.3f} at {ascending[peak] * 1e9:.1f} nm, '
          f"1 dB bandwidth {'' if inside else 'more than '}{width * 1e9:.0f} nm")
    print(f'\nWhere the light goes at {wavelength[centre] * 1e9:.1f} nm:')
    for label, share in shares.items():
        print(f'  {label:<40}{share[centre]:7.3f}')
    print(f"  {'rest (other modes, sides, errors)':<40}{1.0 - sum(share[centre] for share in shares.values()):7.3f}")

    pattern = features['pattern']
    nearest = int(np.argmin(np.abs(np.asarray(pattern['frequency']) - plane['frequency'][centre])))
    if not math.isclose(pattern['frequency'][nearest], plane['frequency'][centre], rel_tol=1e-6):
        raise ValueError(f"'pattern' has no result at {wavelength[centre] * 1e9:.1f} nm: give it that wavelength")
    print(f"Light within the cone of a fibre (NA {parameters['cone_na']:g}) tilted by {parameters['cone_angle']:g} "
          f"degrees: {pattern['cone_power'][nearest] / launched[centre]:.3f}\n  It has the right direction, but not "
          'all of it has the shape of the fibre mode: no efficiency.')
    return {'wavelength': ascending, 'aligned': spectrum, 'best': best[order], 'upward': upward[order],
            'map': efficiency[centre], 'positions': positions - start, 'angle': angle, 'position': position - start,
            'map_wavelength': wavelength[centre]}


def save_figure(data, path):
    """Efficiency against wavelength with the published range, and the map over fibre position and angle."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    nanometres = data['wavelength'] * 1e9
    left.plot(nanometres, data['aligned'], label=f"fibre fixed at {data['angle']:.1f} degrees")
    left.plot(nanometres, data['best'], linestyle='--', label='fibre aligned at each wavelength')
    left.plot(nanometres, data['upward'], color='0.4', linestyle=':', label='all light going up')
    low, high = (10.0 ** (-loss / 10.0) for loss in reversed(PUBLISHED_LOSS))
    left.axhspan(low, high, color='0.85', zorder=0, label='published, uniform gratings (3.6 to 4.7 dB)')
    left.set_xlabel('Wavelength (nm)')
    left.set_ylabel('Share of the launched light')
    left.set_ylim(0.0, 1.0)
    left.legend(loc='upper right', fontsize=8)
    image = right.imshow(data['map'], origin='lower', aspect='auto', cmap='viridis', vmin=0.0,
                         extent=(data['positions'][0] * 1e6, data['positions'][-1] * 1e6, ANGLES[0], ANGLES[-1]))
    right.plot(data['position'] * 1e6, data['angle'], marker='+', color='red', markersize=12)
    right.set_xlabel('Fibre position behind the first groove (um)')
    right.set_ylabel('Fibre angle from the vertical (degrees)')
    right.set_title(f"Efficiency at {data['map_wavelength'] * 1e9:.0f} nm")
    figure.colorbar(image, ax=right)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f'\nSaved {path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Efficiency of a silicon grating coupler into an optical fibre')
    parser.add_argument('--reuse', action='store_true', help='read the last run instead of simulating again')
    parser.add_argument('--coarse', action='store_true', help='cells twice as large, for a first look')
    parser.add_argument('--mfd', type=float, default=MODE_FIELD_DIAMETER * 1e6,
                        help='mode field diameter of the fibre in um (default %(default)s)')
    arguments = parser.parse_args()
    if arguments.reuse and arguments.coarse:
        parser.error('--coarse changes the simulation: leave out --reuse')
    if not arguments.mfd > 0.0:
        parser.error('--mfd must be greater than 0')
    figure_data = report(*grating_run(arguments.reuse, arguments.coarse), arguments.mfd * 1e-6)
    save_figure(figure_data, os.path.join(OUT_DIR, 'silicon_grating_coupler_3d.png'))
