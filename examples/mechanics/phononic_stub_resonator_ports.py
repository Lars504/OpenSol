"""
Open_sol Example: Side-Coupled Phononic Stub Resonator Between Two Waveguide Ports
==================================================================================

A free silicon-like bar (0.4 x 0.25 um section) carries elastic waves along x
between two waveguide ports. Each port sits in front of an elastic PML. A thin
cantilever stub (0.1 x 0.25 um section, 0.8 um long) stands on the bar's
y_hi side at mid-length and acts as a side-coupled resonator: its in-plane
bending mode leaks into the bar's guided modes.

Two runs, the second placed from the first:
1. Eigenfrequency study with the PMLs: the damped stub mode (Re f, radiation
   Q) near the clamped-free beam estimate.
2. Frequency-response study with the two waveguide ports at Re f + (-4..4) x
   f / (2 Q) (25 points): the scattering matrix S(f).

The transmission channel with the largest swing is fitted with one complex
pole plus a quadratic background (S = a + b x + c x^2 + r / (x - p), x the
offset in half-widths). The pole must match the eigenvalue. The script prints
both and raises when the centre or the full width at half maximum (FWHM) is
off by more than the tolerances below.

Model notes
-----------
- solid_mechanics_3d on quadratic builtin tetrahedra (50 nm Kuhn cubes), CPU.
  The two waveguide ports carry the bar's 4 propagating modes (two flexural,
  torsion, longitudinal: the next mode cuts on near ~6 GHz), all excited, so
  S = B A^-1 removes the PML's residual reflection.
- Tolerances: centre within 0.05 FWHM, FWHM within 5 %. The eigenvalue sees the
  PML reflection Gamma (nominal 1e-3 for the fastest wave, more for the slow
  flexural waves on 12 layers). The de-embedded S does not, so their poles
  differ by ~|Gamma| linewidths. The complex fit absorbs the Fano background
  (the stub's non-resonant scattering). The quadratic background covers the
  e^{-j k L} phase over the 8 half-widths of the sweep.
- The stub's Q is not set by hand: the run reads it. The design aims at
  Q ~ 50-500; outside that the script still runs and prints a note (the
  present geometry gives Q ~ 27 at Re f ~ 196 MHz).
- Cost on a 4-core CPU: ~1 min for the eigenvalue run, ~11 min for the sweep
  (~27 s per frequency). The memory check estimates ~12.5 GiB of host memory
  for the sweep (mostly the complex SuperLU factor), so it needs a 16 GiB
  machine. The guide length and PML_CELLS are sized for that.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from open_sol import api
from open_sol.core.constants import TETRAHEDRON_MESH
from open_sol.model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY
from open_sol.model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                                 PhysicsSpec, StudySpec)

UM = 1e-6
YOUNGS, POISSON, DENSITY = 170e9, 0.28, 2330.0   # silicon-like, isotropic
GUIDE_LENGTH = 2.0 * UM                         # along x, between the ports (PMLs outside)
GUIDE_WIDTH = 0.4 * UM                          # y
THICKNESS = 0.25 * UM                           # z (guide and stub)
STUB_WIDTH = 0.1 * UM                           # x: the in-plane bending thickness
STUB_LENGTH = 0.8 * UM                          # y, standing on the guide's y_hi side
STEP = 0.05 * UM
PML_CELLS = 12
PML_REFLECTION = 1e-3
N_MODES = 4                                     # propagating modes of the bar below ~6 GHz
N_RESONANCES = 8
Q_RANGE = (10.0, 1e5)                           # damped modes outside are PML / guide continuum, not the stub
FREQUENCY_WINDOW = (0.5, 1.5)                   # x the beam estimate
SWEEP_HALF_WIDTHS = 4.0
N_SWEEP = 25
CENTRE_TOLERANCE = 0.05                         # x FWHM
WIDTH_TOLERANCE = 0.05                          # relative
SOLID = 'solid'
PORTS = ('port_lo', 'port_hi')


def stub_estimate():
    """First in-plane bending frequency [Hz] of the stub as a clamped-free Euler-Bernoulli beam."""
    radius_of_gyration = STUB_WIDTH / math.sqrt(12.0)
    return 1.8751 ** 2 / (2.0 * math.pi) * radius_of_gyration * math.sqrt(YOUNGS / DENSITY) / STUB_LENGTH ** 2


def model_spec(target, study, ports):
    """The bar + stub with PMLs on x_lo / x_hi at target_frequency target [Hz] (the same stretch in both runs)."""
    settings = {'discretization': 'quadratic', 'target_frequency': target, 'pml_x_lo': True, 'pml_x_hi': True,
                'pml_cells': PML_CELLS, 'pml_reflection': PML_REFLECTION}
    if ports:
        features = [FeatureSpec(name, 'waveguide_port', [], {'face': face, 'n_modes': N_MODES})
                    for name, face in zip(PORTS, ('x_lo', 'x_hi'))]
    else:
        features = [FeatureSpec('resonances', 'resonance_table')]
    centre = 0.5 * GUIDE_LENGTH
    return ModelSpec(
        title='side-coupled stub resonator between waveguide ports',
        domain=DomainSpec(size_x=GUIDE_LENGTH, size_y=GUIDE_WIDTH + STUB_LENGTH, size_z=THICKNESS),
        geometry=[GeometrySpec('guide', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': GUIDE_LENGTH,
                                                'y1': GUIDE_WIDTH, 'z1': THICKNESS}),
                  GeometrySpec('stub', 'box', {'x0': centre - 0.5 * STUB_WIDTH, 'y0': GUIDE_WIDTH, 'z0': 0.0,
                                               'x1': centre + 0.5 * STUB_WIDTH, 'y1': GUIDE_WIDTH + STUB_LENGTH,
                                               'z1': THICKNESS})],
        materials=[MaterialSpec('silicon', properties={'youngs_modulus': YOUNGS, 'poisson_ratio': POISSON,
                                                       'rho': DENSITY}, selection=['guide', 'stub'])],
        physics=[PhysicsSpec(SOLID, 'solid_mechanics_3d', settings=settings, features=features)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=STEP, mesher='builtin')],
        study=study)


def stub_mode(estimate):
    """(Re f [Hz], Q) of the damped stub mode: the highest-Q resonance in the window around the estimate."""
    spec = model_spec(estimate, StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': N_RESONANCES}),
                      ports=False)
    with api.run(spec, progress=True) as results:
        table = results.result(SOLID, 'resonances')
    columns = table['columns']
    rows = [(float(row[columns.index('frequency')]), float(row[columns.index('q_factor')])) for row in table['rows']]
    print('\nDamped modes (f [Hz], Q):')
    for frequency, quality in sorted(rows):
        print(f'  {frequency:12.6g}  {quality:10.4g}')
    low, high = FREQUENCY_WINDOW[0] * estimate, FREQUENCY_WINDOW[1] * estimate
    candidates = [(quality, frequency) for frequency, quality in rows
                  if low <= frequency <= high and Q_RANGE[0] <= quality <= Q_RANGE[1]]
    if not candidates:
        raise RuntimeError(f'no damped mode with {Q_RANGE[0]:g} <= Q <= {Q_RANGE[1]:g} between {low:.4g} and '
                           f'{high:.4g} Hz (beam estimate {estimate:.4g} Hz)')
    quality, frequency = max(candidates)
    print(f'Stub mode: Re f = {frequency:.6g} Hz, Q = {quality:.4g} (beam estimate {estimate:.4g} Hz)')
    if not 50.0 <= quality <= 500.0:
        print(f'note: Q {quality:.4g} is outside the design range 50-500 (the comparison still holds)')
    return frequency, quality


def scattering(table):
    """(frequencies [Hz] ascending, S (n_f, n, m), channels, excitations) of a waveguide_port result."""
    columns = table['columns']
    at = {name: columns.index(name) for name in ('frequency', 'out_label', 'in_label', 's_re', 's_im')}
    channels, excitations = list(table['channels']), list(table['excitations'])
    frequencies = np.asarray(sorted(table['frequency']), dtype=np.float64)
    matrices = np.full((frequencies.size, len(channels), len(excitations)), np.nan, dtype=np.complex128)
    for row in table['rows']:
        index = int(np.argmin(np.abs(frequencies - row[at['frequency']])))
        matrices[index, channels.index(row[at['out_label']]), excitations.index(row[at['in_label']])] = (
            row[at['s_re']] + 1j * row[at['s_im']])
    return frequencies, matrices, channels, excitations


def fit_pole(frequencies, values, centre, half_width):
    """(f_0 [Hz], FWHM [Hz], relative rms residual) of S = a + b x + c x^2 + r / (x - p), x = (f - centre) /
    half_width: variable projection (a, b, c, r linear) over the complex pole p, started at +-j."""
    from scipy.optimize import least_squares
    offsets = (frequencies - centre) / half_width

    def design(pole):
        return np.stack([np.ones_like(offsets), offsets, offsets ** 2, 1.0 / (offsets - pole)], axis=1)

    def residual(parameters):
        matrix = design(parameters[0] + 1j * parameters[1])
        coefficients = np.linalg.lstsq(matrix, values, rcond=None)[0]
        difference = matrix @ coefficients - values
        return np.concatenate([difference.real, difference.imag])

    best = min((least_squares(residual, [0.0, sign]) for sign in (1.0, -1.0)), key=lambda solution: solution.cost)
    pole = best.x[0] + 1j * best.x[1]
    spread = np.sqrt(np.mean(np.abs(values - values.mean()) ** 2))
    misfit = np.sqrt(2.0 * best.cost / values.size) / spread
    return centre + half_width * pole.real, 2.0 * half_width * abs(pole.imag), float(misfit)


def response(frequency, quality, target):
    """Fit of the transmission channel with the largest swing over the sweep around the stub mode (target_frequency
    target [Hz] as in the eigenfrequency run)."""
    half_width = frequency / (2.0 * quality)
    sweep = frequency + half_width * np.linspace(-SWEEP_HALF_WIDTHS, SWEEP_HALF_WIDTHS, N_SWEEP)
    spec = model_spec(target, StudySpec(type=FREQUENCY_RESPONSE_STUDY,
                                              settings={'frequencies': [float(f) for f in sweep]}), ports=True)
    with api.run(spec, progress=True) as results:
        table = results.result(SOLID, PORTS[0])
        warnings = {name: results.result(SOLID, name)['warnings'] for name in PORTS}
    frequencies, matrices, channels, excitations = scattering(table)
    for name, texts in warnings.items():
        for text in texts:
            print(f'{name} warning: {text}')
    swings = {}
    for mode in range(1, N_MODES + 1):
        through = matrices[:, channels.index(f'{PORTS[1]}:{mode}'), excitations.index(f'{PORTS[0]}:{mode}')]
        swings[mode] = (float(np.ptp(np.abs(through))), through)
        print(f'  |S({PORTS[1]}:{mode}, {PORTS[0]}:{mode})|: min {np.abs(through).min():.4f}, '
              f'max {np.abs(through).max():.4f}')
    mode = max(swings, key=lambda key: swings[key][0])
    centre, width, misfit = fit_pole(frequencies, swings[mode][1], frequency, half_width)
    print(f'Fit of channel {mode}: f_0 = {centre:.6g} Hz, FWHM = {width:.4g} Hz (relative misfit {misfit:.2g})')
    return centre, width, misfit


def run_stub_resonator():
    target = stub_estimate()
    frequency, quality = stub_mode(target)
    centre, width, _ = response(frequency, quality, target)
    expected_width = frequency / quality
    centre_error = abs(centre - frequency) / expected_width
    width_error = abs(width / expected_width - 1.0)
    print('\n--- eigenvalue vs scattering pole ---')
    print(f'  centre: {centre:.6g} Hz vs Re f {frequency:.6g} Hz: {centre_error:.3g} FWHM '
          f'(tolerance {CENTRE_TOLERANCE:g})')
    print(f'  FWHM:   {width:.4g} Hz vs Re f / Q {expected_width:.4g} Hz: {width_error:.3g} '
          f'(tolerance {WIDTH_TOLERANCE:g})')
    failed = [name for name, error, tolerance in (('centre', centre_error, CENTRE_TOLERANCE),
                                                  ('FWHM', width_error, WIDTH_TOLERANCE))
              if not (math.isfinite(error) and error <= tolerance)]
    if failed:
        raise RuntimeError(f"the scattering pole misses the eigenvalue: {', '.join(failed)}")
    print('passed')


if __name__ == '__main__':
    run_stub_resonator()
