"""Self-tests of definitions_two_photon: the pair rate of two-photon absorption against closed forms, drift_diffusion
driven by it against the fixed-lifetime carriers of chi3_medium, the light -> carriers -> light loop, and the
refusals. cpu backend; registered by definitions_two_photon."""
import math

import numpy as np

from ..core.constants import C0, EPS0, HBAR
from ..model.schema import NONLINEAR_STUDY, SelfTestCase
from ..model.selftest_helpers import (PERIODIC_Y, SubChecks, cpu_defaults, max_relative_error, no_runs, probe_phasor,
                                      random_complex)
from ..model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec,
                          ModelSpec, PhysicsSpec, StudySpec)

_PHYSICS = 'nl'
_CARRIERS = 'semiconductor'

# ---- two_photon_pair_rate (no run) ----
# Photon-pair terms of a scalar chi (all fields E_z): every transition takes two photons of total frequency s, so with
# the pair amplitude A_s = sum of E_x E_y over the ordered pairs (x, y) of channels with w_x + w_y = s,
#   G = (3 / 16) (eps0 |Im chi| / hbar) sum_s |A_s|^2          (one channel: beta I^2 / (2 hbar w)).
# Channels a, b, i = 2 a - b, h = 3 a: the sums are 2 a = b + i; a + b; a + i; 2 b; 2 i; 2 h; h + a; h + b; h + i.
_PAIR_CHI = 1e-19 - 3e-21j          # m^2/V^2
_PAIR_FIELD = 1e8                   # V/m
_PAIR_TOLERANCE = 1e-12             # complex128 sums


def _check_pair_rate(_results):
    from ..physics.nlfd.absorption import pair_rate, photon_pair_terms
    from ..physics.nlfd.media import bulk_medium
    from ..physics.nlfd.mixing import ChannelSpec, build_mixing_table, resolve_channels
    from ..physics.nlfd.tensors import chi3_isotropic
    checks = SubChecks()
    channels, _ = resolve_channels((ChannelSpec('a', wavelength=1.55e-6), ChannelSpec('b', wavelength=1.6e-6),
                                    ChannelSpec('i', combination='2 a - b'), ChannelSpec('h', combination='3 a')))
    shape = (5, 4)
    mask = np.ones(shape, dtype=bool)
    mask[0] = False
    rng = np.random.default_rng(3)
    fields = {index: (None, None, random_complex(rng, shape, _PAIR_FIELD)) for index in range(len(channels))}

    def rate(chi, process_scales=()):
        medium = bulk_medium('kerr', 3, chi3_isotropic(chi), mask, xp=np, process_scales=process_scales)
        table = build_mixing_table(channels, [medium.mixing_tensor()])
        terms = {target: photon_pair_terms([term for term in table.terms if term.target == target])
                 for target in range(len(channels))}
        return pair_rate(terms, channels, fields, {'kerr': medium}, shape, np)

    a, b, i, h = (fields[index][2] for index in range(4))
    amplitudes = (a * a + 2 * b * i, 2 * a * b, 2 * a * i, b * b, i * i, h * h, 2 * h * a, 2 * h * b, 2 * h * i)
    expected = (3.0 / 16.0) * EPS0 * abs(_PAIR_CHI.imag) / HBAR * sum(np.abs(value) ** 2 for value in amplitudes) * mask
    checks.add_error('pairs of a, b, 2a - b, 3a', max_relative_error(rate(_PAIR_CHI), expected), _PAIR_TOLERANCE)
    lossless = float(np.max(np.abs(rate(_PAIR_CHI.real)))) * abs(_PAIR_CHI.imag / _PAIR_CHI.real)
    checks.add_error('real chi3 makes none', lossless / float(np.max(expected)), _PAIR_TOLERANCE)
    checks.add_error('no pairs from third harmonic terms',
                     max_relative_error(rate(_PAIR_CHI, (('THG', 5.0), ('TFG', 5.0))), expected), _PAIR_TOLERANCE)
    return checks.result()


# ---- two_photon_carriers (three runs) ----
# y-periodic strip (4 rows, CPML along x, 10 nm cells, eps_r 12.08 everywhere: no interface), line sources in cell 20,
# a silicon-like slab on cells [40, 140) with n2 / beta, a linear loss and an exaggerated carrier response
# (dn = -1.35e-24 N, alpha = 1e-17 N: free-carrier absorption ~200 x the two-photon one), probes in cell 160.
# drift_diffusion: the same slab, n_i 1e16, tau_n = tau_p = 5e-14 s, an ohmic contact on its last 5 cells. High
# injection (N ~ 1e22 >> n_i): SRH R = (N - n_i) / (tau_n + tau_p), so away from the contact N - n_i = (tau_n + tau_p)
# G, which is the medium's own N with carrier_lifetime = tau_n + tau_p; the diffusion length is ~1.4 cells.
#   single: one channel, own lifetime carriers in the light, drift_diffusion driven one way.
#   own:    channels a (1.55 um) and b (1.50 um) at equal amplitudes, otherwise as single.
#   loop:   as own, the medium's carriers off, those of drift_diffusion in the light (electron coefficients only).
# loop against own: the light differs only by the carriers missing at the contact, to first order
#   ln(E_loop / E_own) behind the slab = s (-sigma / 2 + j k0 a) h sum_x (N_loop - N_own),   s = (lambda / 1.55 um)^2.
_CELL = 10e-9                       # m
_ROWS = 4
_SOURCE_CELL, _SLAB_START, _SLAB_END, _PROBE_CELL, _N_X = 20, 40, 140, 160, 180
_CONTACT_CELLS = 5
_FREE = slice(_SLAB_START + 5, _SLAB_END - 25)   # slab cells compared (20 cells from the contact)
_REFERENCE_WAVELENGTH = 1.55e-6
_WAVELENGTHS = {'a': 1.55e-6, 'b': 1.50e-6}
_EPS_R = 12.08
_N2, _BETA = 4.5e-18, 8e-12         # m^2/W, m/W
_LINEAR_SIGMA = 10.0                # S/m: ~1e3 1/m of one-photon loss, which makes no pairs here
_LIFETIME = 5e-14                   # s, each carrier
_N_INTRINSIC = 1e16
_INDEX_COEFFICIENT, _CROSS_SECTION = 1.35e-24, 1e-17   # m^3, m^2
_PEAK_DENSITY = 1e22                # 1/m^3, target of the amplitudes
_RUNS = {'single': (('a',), False), 'own': (('a', 'b'), False), 'loop': (('a', 'b'), True)}
_STUDY = {'tolerance': 1e-5, 'max_iterations': 20, 'feedback_rounds': 30}
_NL_TOLERANCE = 1e-8
_RATE_TOLERANCE = 1e-4              # float32 |E|^4 and G
_LOOP_RATE_TOLERANCE = 1e-3         # G of the round before the last light solve
_DENSITY_TOLERANCE = 1e-2           # estimate: ~2e-3 of the 1 % standing-wave ripple of I^2 smoothed by diffusion
_POWER_TOLERANCE = 1e-4             # float32 fields
_LIGHT_TOLERANCE = 1e-2             # of the whole carrier effect: second-order terms


def _im_chi3():
    """|Im chi3| of beta at the reference wavelength: (2 / 3) eps0 c^2 n0^2 beta / omega."""
    return 2.0 / 3.0 * EPS0 * C0 ** 2 * _EPS_R * _BETA / (2.0 * math.pi * C0 / _REFERENCE_WAVELENGTH)


def _amplitude(n_channels):
    """|E| per channel for N = _PEAK_DENSITY: G = (3 / 16) (eps0 |Im chi3| / hbar) |E|^4 x 1 or (1 + 1 + 4)."""
    rate = _PEAK_DENSITY / (2.0 * _LIFETIME)
    return (rate * 16.0 * HBAR / (3.0 * EPS0 * _im_chi3() * (1.0 if n_channels == 1 else 6.0))) ** 0.25


def _strip_spec(run):
    names, loop = _RUNS[run]
    size_y = _ROWS * _CELL
    source_x, probe_x = (_SOURCE_CELL + 0.5) * _CELL, (_PROBE_CELL + 0.5) * _CELL

    def slab_rectangle(name, first, last):
        return GeometrySpec(name, 'rectangle', {'x0': first * _CELL, 'y0': 0.0, 'x1': last * _CELL, 'y1': size_y})

    kerr = {'n2': _N2, 'tpa_beta': _BETA, 'reference_wavelength': _REFERENCE_WAVELENGTH}
    if not loop:
        kerr.update(free_carriers=True, carrier_lifetime=2.0 * _LIFETIME, fcd_coefficient=_INDEX_COEFFICIENT,
                    fca_cross_section=_CROSS_SECTION)
    features = [FeatureSpec('kerr', 'chi3_medium', ['slab'], kerr)]
    for name in names:
        features += [FeatureSpec(name, 'harmonic_channel', [], {'definition': 'wavelength', 'polarization': 'ez',
                                                                'wavelength': _WAVELENGTHS[name]}),
                     FeatureSpec(f'source_{name}', 'line_source', ['source_line'],
                                 {'channel': name, 'amplitude': _amplitude(len(names)), 'phase': 0.0}),
                     FeatureSpec(f'probe_{name}', 'field_probe', ['probe'], {'channel': name, 'component': 'ez'})]
    couplings = [CouplingSpec('pairs', 'em_semiconductor_two_photon_generation', _PHYSICS, _CARRIERS)]
    if loop:
        couplings.append(CouplingSpec('response', 'semiconductor_em_free_carriers', _CARRIERS, _PHYSICS, params={
            'electron_coefficient': _INDEX_COEFFICIENT, 'hole_coefficient': 0.0,
            'electron_absorption': _CROSS_SECTION, 'hole_absorption': 0.0,
            'reference_wavelength': _REFERENCE_WAVELENGTH}))
    return ModelSpec(
        title=f'Self-test: two-photon carriers in drift_diffusion ({run})',
        domain=DomainSpec(size_x=_N_X * _CELL, size_y=size_y),
        geometry=[GeometrySpec('source_line', 'line', {'x0': source_x, 'y0': 0.0, 'x1': source_x, 'y1': size_y}),
                  GeometrySpec('probe', 'point', {'x': probe_x, 'y': 1.5 * _CELL}),
                  slab_rectangle('slab', _SLAB_START, _SLAB_END),
                  slab_rectangle('pad', _SLAB_END - _CONTACT_CELLS, _SLAB_END)],
        materials=[MaterialSpec('cladding', properties={'eps_r': _EPS_R, 'eps_dc': 11.7}, selection=['all']),
                   MaterialSpec('silicon', properties={
                       'eps_r': _EPS_R, 'sigma_e': _LINEAR_SIGMA, 'eps_dc': 11.7, 'n_intrinsic': _N_INTRINSIC,
                       'mobility_n': 0.135, 'mobility_p': 0.048, 'lifetime': _LIFETIME}, selection=['slab'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_nonlinear', features=features, settings={
                     **PERIODIC_Y, 'coupling_mode': 'pump_depleted', 'tolerance': _NL_TOLERANCE,
                     'max_iterations': 100}),
                 PhysicsSpec(_CARRIERS, 'drift_diffusion', settings={'max_iterations': 100}, features=[
                     FeatureSpec('contact', 'ohmic_contact', ['pad'], {'voltage': 0.0})])],
        couplings=couplings,
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=NONLINEAR_STUDY, settings=dict(_STUDY)),
        derived_values=[DerivedValueSpec('P_tpa', f'{_PHYSICS}_nonlinear_absorption', [], 'mean'),
                        DerivedValueSpec('P_fca', f'{_PHYSICS}_free_carrier_absorption', [], 'mean')])


def _strip_specs():
    return {run: _strip_spec(run) for run in _RUNS}


def _profile(field):
    """float64 mean over the rows of a window field."""
    values = np.asarray(field.values, dtype=np.float64)
    if values.shape != (_N_X, _ROWS):
        raise ValueError(f'expected the window shape {(_N_X, _ROWS)}, got {values.shape}')
    return values.mean(axis=1)


def _channel_profiles(results, names):
    """{channel: |E| per column} from the snapshot labelled with the channel."""
    labels = [label or '' for _, label, _ in results.snapshots()]
    profiles = {}
    for name in names:
        indices = [index for index, label in enumerate(labels) if f'channel {name}:' in label]
        if len(indices) != 1:
            raise ValueError(f'expected one snapshot of channel {name}, labels {labels}')
        profiles[name] = _profile(results.snapshot_field(indices[0], 'e_abs', physics=_PHYSICS))
    return profiles


def _carrier_scale(name):
    return (_WAVELENGTHS[name] / _REFERENCE_WAVELENGTH) ** 2


def _check_run(checks, results, run):
    """Pair rate, density and powers of one run -> its N per column seen by the light."""
    names, loop = _RUNS[run]
    fields = _channel_profiles(results, names)
    generation = _profile(results.field(f'{_CARRIERS}.generation'))
    density = _profile(results.field(f'{_CARRIERS}.N'))
    factor = 3.0 / 16.0 * EPS0 * _im_chi3() / HBAR
    slab = slice(_SLAB_START, _SLAB_END)
    total = sum(values ** 4 for values in fields.values())
    if len(names) == 2:
        total = total + 4.0 * (fields['a'] * fields['b']) ** 2
    expected = np.zeros(_N_X)
    expected[slab] = factor * total[slab]
    checks.add_error(f'{run}: pair rate', max_relative_error(generation, expected),
                     _LOOP_RATE_TOLERANCE if loop else _RATE_TOLERANCE)
    derived = {name: float(value) for name, value in results.summary()['derived'].items()}
    area = _CELL * _ROWS * _CELL
    if run == 'single':
        intensity = 0.5 * math.sqrt(_EPS_R) * C0 * EPS0 * fields['a'] ** 2
        photon = HBAR * 2.0 * math.pi * C0 / _WAVELENGTHS['a']
        checks.add_error('single: beta I^2 / (2 hbar omega)', max_relative_error(
            generation[slab], _BETA * intensity[slab] ** 2 / (2.0 * photon)), _RATE_TOLERANCE)
        checks.add_relative('single: sum G 2 hbar omega = nonlinear_absorption',
                            2.0 * photon * float(np.sum(generation)) * area, derived['P_tpa'], _POWER_TOLERANCE)
        checks.add_bound('single: free-carrier absorption >> two-photon', derived['P_fca'] / derived['P_tpa'], 20.0,
                         at_least=True)
    seen = density if loop else _profile(results.field(f'{_PHYSICS}.carrier_density'))
    absorption = sum(_CROSS_SECTION * _carrier_scale(name) * 0.5 * math.sqrt(_EPS_R) * C0 * EPS0
                     * float(np.sum(seen[slab] * values[slab] ** 2)) * area for name, values in fields.items())
    checks.add_relative(f'{run}: free_carrier_absorption', derived['P_fca'], absorption, _POWER_TOLERANCE)
    if not loop:
        checks.add_error(f'{run}: drift-diffusion N = own N', max_relative_error(
            density[_FREE] - _N_INTRINSIC, seen[_FREE]), _DENSITY_TOLERANCE, peak=float(np.max(seen)))
    return seen


def _check_carriers(results_by_name):
    checks = SubChecks()
    densities = {run: _check_run(checks, results_by_name[run], run) for run in _RUNS}
    difference = float(np.sum(densities['loop'] - densities['own'])) * _CELL
    whole = float(np.sum(densities['own'])) * _CELL
    for name in _RUNS['loop'][0]:
        response = _carrier_scale(name) * (-0.5 * _CROSS_SECTION
                                           + 2j * math.pi / _WAVELENGTHS[name] * _INDEX_COEFFICIENT)
        ratio = (probe_phasor(results_by_name['loop'], _PHYSICS, f'probe_{name}')
                 / probe_phasor(results_by_name['own'], _PHYSICS, f'probe_{name}'))
        checks.add_error(f'loop / own light, channel {name}',
                         abs(np.log(ratio) - response * difference) / abs(response * whole), _LIGHT_TOLERANCE)
    feedback = results_by_name['loop'].summary().get('feedback') or {}
    checks.add('loop: converged in more than one round', feedback.get('converged') and feedback.get('rounds', 0) > 1,
               value=feedback)
    return checks.result(density_ratio=1.0 + difference / whole)


# ---- two_photon_refusals (validation only) ----
def _check_refusals(_results):
    from ..model.validate import validate

    def errors(spec, path):
        return [issue.message for issue in validate(spec) if issue.level == 'error' and issue.path[:2] == path]

    checks = SubChecks()

    def expect(label, spec, path, text):
        messages = errors(spec, path)
        checks.add(label, any(text in message for message in messages), value=messages)

    for run in _RUNS:
        messages = [issue.message for issue in validate(_strip_spec(run)) if issue.level == 'error']
        checks.add(f'{run} is valid', not messages, value=messages)
    pairs, response = ('coupling', 'pairs'), ('coupling', 'response')

    spec = _strip_spec('single')
    spec.physics_by_name(_PHYSICS).settings['coupling_mode'] = 'undepleted'
    expect('undepleted light', spec, pairs, 'pump_depleted')

    spec = _strip_spec('loop')
    next(feature for feature in spec.physics_by_name(_PHYSICS).features if feature.name == 'kerr').params.update(
        free_carriers=True, carrier_lifetime=1e-9)
    expect('own lifetime carriers beside the coupled ones', spec, response, 'counted twice')

    spec = _strip_spec('loop')
    spec.couplings.append(CouplingSpec('plasma', 'semiconductor_em_plasma_dispersion', _CARRIERS, _PHYSICS))
    expect('plasma dispersion beside the coupled carriers', spec, response, 'counted twice')

    spec = _strip_spec('loop')
    spec.materials[1].properties['sigma_e'] = f'1e-23 * {_CARRIERS}_N'
    expect('sigma_e following N beside the coupled carriers', spec, ('material', 'silicon'), 'counted twice')

    spec = _strip_spec('single')
    spec.couplings = [CouplingSpec('pairs', 'em_semiconductor_generation', _PHYSICS, _CARRIERS,
                                   params={'photon_wavelength': _REFERENCE_WAVELENGTH})]
    expect('one pair per photon of two-photon absorption', spec, pairs, 'two photons make one pair')
    return checks.result()


TWO_PHOTON_SELFTESTS = (
    SelfTestCase(
        name='two_photon_pair_rate',
        label='Two-photon pair rate of four mixing channels (CPU)',
        description='No run. Random complex E_z fields on channels a, b, 2a - b and 3a in a complex isotropic chi3: '
                    'the pair rate of absorption.pair_rate = (3 / 16) (eps0 |Im chi3| / hbar) x the sum over the photon '
                    'pair frequencies of |pair amplitude|^2 (SPM, XPM and four-wave mixing; one pair per two photons); '
                    'a real chi3 makes none, and scaling the third-harmonic terms changes nothing. error = number of '
                    'failed checks (1e-12 relative), tolerance 0.',
        specs=no_runs, check=_check_pair_rate),
    SelfTestCase(
        name='two_photon_carriers',
        label='Two-photon carriers: drift-diffusion against a fixed lifetime',
        description='Index-matched y-periodic silicon-like slab (1 um, 10 nm cells) with two-photon absorption and an '
                    'exaggerated carrier response, cpu. single / own: the light keeps the fixed-lifetime carriers of '
                    'chi3_medium and em_semiconductor_two_photon_generation drives drift_diffusion one way; checks G = '
                    'beta I^2 / (2 hbar omega) and its two-wavelength form from |E| (1e-4) although free-carrier '
                    'absorption is far larger and a linear loss acts too, and N of drift_diffusion with tau_n + tau_p '
                    '= carrier_lifetime in high injection against the N of the medium (1e-2: diffusion '
                    'smooths the standing-wave ripple). loop: semiconductor_em_free_carriers brings N back instead; '
                    'the transmitted phasor of both wavelengths against the own-lifetime run, corrected for the '
                    'carriers missing at the contact (1e-2 of the carrier effect), '
                    'nl_free_carrier_absorption = the sum of alpha_k I_k with alpha ~ lambda^2 (1e-4), and '
                    'converged feedback rounds. error = number of failed checks, tolerance 0.',
        specs=_strip_specs, check=_check_carriers),
    SelfTestCase(
        name='two_photon_refusals',
        label='Two-photon carriers: refused combinations (CPU)',
        description='No run. The specs of two_photon_carriers validate without an error; undepleted light, carriers '
                    'that would act twice (chi3_medium free_carriers, plasma dispersion or a sigma_e following N '
                    'beside semiconductor_em_free_carriers) and em_semiconductor_generation from a two-photon absorber '
                    'are errors at the right path. error = number of failed checks, tolerance 0.',
        specs=no_runs, check=_check_refusals),
)
