"""Self-tests of superfluid films with light: a coated sphere (shift by a uniform film, by the lowest wave, scattering into
the counter-propagating partner, deformation by stored light), a laser-driven film wave in the quantum_noise study, a
disk with sharp edges, a coated slab in 3D with and without a mirror plane, and a strip under typed light; cpu-backend
model runs."""
# Sphere: radius R, eps_s, resonance TE with l = M = 12 (pec equator). Closed forms of the open sphere:
#   uniform film of permittivity eps_h: a film of eps_s is a larger sphere, d omega / dR = -omega / R for every resonance
#   (one length scale); a TE field is all tangential, so eps_h only scales it by (eps_h - 1) / (eps_s - 1).
#   Fields of l = M on the sphere: |E_theta|^2 = s^(2M-2), |E_phi|^2 = s^(2M-2) c^2 (s, c = sin, cos of the polar angle),
#   so with I(n) = int_0^pi sin^n the shapes 1, P_2 = 1 - 3 s^2 / 2 (the lowest even film wave, largest at the pole) and
#   s^(2M) (film wave l = m = 2 M) weigh 2 I(23) - I(25), 2 I(23) - 4 I(25) + 3/2 I(27) and, scattering (E_phi with a minus
#   sign, half the forward weight), I(49) / 2 at M = 12.
# Stored light and the waves: at rest N photons push wave k by 2 N g_k x_k / Omega_k, which shifts the light by -2 N g_k^2 /
#   Omega_k; the static film equation has to give the sum over the waves (at a held volume the uniform shape is no wave).
# Slab in 3D: selftests_optomechanics_3d (E_y = sin(pi x / a) f(z), both faces moving out: 2 d omega / dT). Film on the top
#   face alone: half of it; the wave cos(2 pi x / a) has int sin^2 cos / int sin^2 = -1/2 of that.
import math
from dataclasses import replace

import numpy as np

from ...core.constants import HBAR, K_B, TETRAHEDRON_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, OPTOMECHANICS_STUDY, QUANTUM_NOISE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, PhysicsSpec, RefinementSpec,
                           StudySpec)
from .selftests import (_FLAT, _OUTLINE, _PHYSICS, _TYPED, _column, _film, _mass, _omega, _sphere_omega, _spec,
                        _triangles)

_LIGHT, _COUPLING, _SHIFT, _PUSH, _BATH, _DRIVE, _BUDGET = 'em', 'g0', 'shift', 'push', 'bath', 'drive', 'budget'
_LINES = 'lines'
_TWO_PI = 2.0 * math.pi

# ---- superfluid_film_light_sphere: 1.5 um radius, n = 2, Q about 1e4; band of 75 nm elements around the surface (8 per
# wavelength in the sphere)
_RADIUS, _EPS, _ORDER, _WINDOW = 1.5e-6, 4.0, 12, 3.0e-6
_WAVELENGTHS = {'pec': 1.18e-6, 'pmc': 1.12e-6}        # near the lowest TE (pec equator) and TM (pmc) resonance l = 12
_BAND, _FINE, _COARSE = (1.0e-6, 1.8e-6), 75e-9, 250e-9
_PHOTONS, _WAVES = 300.0, 10                           # waves l = 2, 4 .. 20: the light on the film is 0.3 rad wide
_G_TOLERANCE, _WAVE_TOLERANCE = 5e-3, 1e-2


def _light(name, **params):
    return FeatureSpec(name, 'optomechanical_coupling', params={'optical_physics': _LIGHT, 'optical_mode': 1, **params})


def _sphere_model(title, study, settings, features, equator='pec', film=None, light=()):
    """The quarter disk: em_fdfd_bor of order _ORDER and an axisymmetric film on the sphere."""
    inner, outer = _BAND
    circles = [GeometrySpec(name, 'circle', {'cx': 0.0, 'cy': 0.0, 'r': radius})
               for name, radius in (('sphere', _RADIUS), ('band_outer', outer), ('band_inner', inner))]
    mesh = _triangles(_COARSE)
    mesh.mode = 'nonuniform'                             # uniform ignores refinements
    mesh.refinements = [RefinementSpec('band', _FINE)]
    spec = _spec(title, DomainSpec(size_x=_WINDOW, size_y=_WINDOW), mesh, _OUTLINE, film or {},
                 [_film('sphere'), *features], StudySpec(type=study, settings=settings),
                 [*circles, GeometrySpec('band', 'difference', {'base': 'band_outer', 'subtract': ['band_inner']})],
                 [MaterialSpec('glass', properties={'eps_r': _EPS}, selection=['sphere'])])
    spec.physics.insert(0, PhysicsSpec(_LIGHT, 'em_fdfd_bor', features=list(light), settings={
        'azimuthal_order': _ORDER, 'wavelength': _WAVELENGTHS[equator], 'discretization': 'quadratic', 'bc_x_hi': 'cpml',
        'bc_y_lo': equator, 'bc_y_hi': 'cpml', 'pml_cells': 5, 'pml_kappa_max': 1.0}))
    return spec


def _counts(waves):
    return {'n_mechanical_modes': waves, 'n_optical_resonances': 2}


def _scatter_model(*features, **coupling):
    """The film wave of twice the light's order between the two light waves around the axis."""
    return _sphere_model('film waves that reflect light around a sphere', OPTOMECHANICS_STUDY, _counts(1),
                         [_light(_COUPLING, scattering='counter_propagating', **coupling), *features],
                         film={'azimuthal_order': 2 * _ORDER})


def _sphere_specs():
    push = FeatureSpec(_PUSH, 'optical_deformation', params={'optical_physics': _LIGHT, 'optical_mode': 1,
                                                             'drive': 'photon_number', 'photon_number': _PHOTONS})
    return {
        'shift': _sphere_model('film waves and stored light on a sphere', OPTOMECHANICS_STUDY, _counts(_WAVES),
                               [_light(_COUPLING), push]),
        'normal': _sphere_model('sphere with a film of its own permittivity', OPTOMECHANICS_STUDY, _counts(1),
                                [_light(_COUPLING, helium_permittivity=_EPS)], equator='pmc'),
        'scatter': _scatter_model(_light(_SHIFT))}


def _sine_integral(power):
    """I(n) of the header."""
    return math.sqrt(math.pi) * math.exp(math.lgamma(0.5 * (power + 1)) - math.lgamma(0.5 * power + 1.0))


def _shape_ratios():
    """(P_2, counter-propagating sin^(2M)) pull relative to the uniform film (header)."""
    first, second, third = (_sine_integral(2 * _ORDER - 1 + 2 * step) for step in range(3))
    uniform = 2.0 * first - second
    return ((2.0 * first - 4.0 * second + 1.5 * third) / uniform,
            0.5 * _sine_integral(4 * _ORDER + 1) / uniform)


def _check_sphere(results_by_name):
    checks = SubChecks()
    wave_ratio, scatter_ratio = _shape_ratios()
    shift, normal, scatter = (results_by_name[name].result(_PHYSICS, _COUPLING) for name in ('shift', 'normal', 'scatter'))
    for name, table in (('tangential', shift), ('normal', normal)):
        scaling = -_TWO_PI * table['optical_frequency'] / _RADIUS * (table['helium_permittivity'] - 1.0) / (_EPS - 1.0)
        checks.add_relative(f'uniform_film_{name}', table['uniform_g_om'], scaling, _G_TOLERANCE,
                            wavelength=table['optical_wavelength'], q_factor=table['optical_q_factor'])
    results = results_by_name['shift']
    frequency, pull = _column(results, 'frequency', _COUPLING), _column(results, 'g_om', _COUPLING)
    g0, moved = _column(results, 'g0', _COUPLING), _column(results, 'zero_point_motion', _COUPLING)
    checks.add('waves_found', len(frequency) == _WAVES, len(frequency))
    checks.add_relative('lowest_wave_frequency', frequency[0], float(_sphere_omega(2, _RADIUS)) / _TWO_PI, 2e-3)
    checks.add_relative('lowest_wave_pull', abs(pull[0] / shift['uniform_g_om']), abs(wave_ratio), _WAVE_TOLERANCE)
    # half a sphere is drawn and no mirror plane declared: int P_2^2 dA = 2 pi R^2 / 5
    mass = _mass(math.sqrt(6.0) / _RADIUS, _TWO_PI * _RADIUS ** 2 / 5.0)
    checks.add_relative('lowest_wave_zero_point', moved[0], math.sqrt(HBAR / (2.0 * mass * _TWO_PI * frequency[0])), 3e-3)
    checks.add_relative('rate', abs(g0[0]), abs(pull[0]) * moved[0] / _TWO_PI, 1e-9)
    pushed = _column(results, 'optical_shift', _PUSH)[0]
    checks.add_relative('light_on_the_film_at_rest', pushed, -2.0 * _PHOTONS * float(np.sum(g0 ** 2 / frequency)),
                        _WAVE_TOLERANCE)
    results = results_by_name['scatter']
    rate, moved = (_column(results, name, _COUPLING)[0] for name in ('counter_propagating_rate', 'zero_point_motion'))
    checks.add_relative('scattering_rate', 0.5 * _TWO_PI * rate / moved / abs(scatter['uniform_g_om']), scatter_ratio,
                        _WAVE_TOLERANCE)
    checks.add('scattering_is_no_shift', bool(np.isnan(_column(results, 'g0', _COUPLING)).all())
               and not scatter['dispersive'])
    checks.add('ring_waves_only', bool((_column(results, 'g0', _SHIFT) == 0.0).all()))
    checks.add_error('no_sharp_edge', float(np.abs(_column(results, 'edge_error', _COUPLING)).max()), 0.0)
    _check_absorbed(checks, results)
    _check_choice(checks, results)
    _check_absent(checks, results)
    _check_standing(checks, results, rate)
    return checks.result()


def _check_choice(checks, results):
    """The resonance is the fundamental TE one (E_z at the equator); others chosen by number warn and name it."""
    from types import SimpleNamespace
    from ..em.resonance_shape import choice_messages, count_maxima
    light = results.session.physics[_LIGHT]
    own, resonances = light.resonance_shapes()[0], light.eigen_solve.resonances
    checks.add('fundamental_mode', own.fundamental and own.solid_fraction > 0.8 and own.ez_fraction > 0.9, own.row())
    checks.add('fundamental_is_silent', choice_messages(light, 1) == [])
    shapes = [replace(own, solid_fraction=0.01), replace(own, radial_maxima=2, solid_fraction=0.7),
              replace(own, radial_maxima=2, solid_fraction=0.7, ez_fraction=0.1), own]
    mixed = SimpleNamespace(name=_LIGHT, resonance_shapes=lambda: shapes,
                            eigen_solve=SimpleNamespace(resonances=[resonances[0]] * len(shapes)))
    texts = [' '.join(text for _, text in choice_messages(mixed, number)) for number in range(1, 5)]
    checks.add('choice_named', 'optical_mode 4' in texts[0] and 'solid_energy_fraction' in texts[0]
               and 'not the fundamental' in texts[1] and 'optical_mode 4' in texts[1] and texts[2:] == ['', ''], texts)
    counts = [count_maxima(values) for values in ([1, 2, 3], [3, 1, 2, 0], [0, 5, 4.5, 5, 0], [9, 1, 0.5], [1, 1])]
    checks.add('maxima_counted', counts == [1, 2, 1, 1, 1], counts)


def _check_absorbed(checks, results):
    """A resonance with much of its energy in the absorbing layer warns and names the first one with little."""
    from types import SimpleNamespace
    from ..mechanics.optomechanics_open import absorbed_messages
    own, checked = results.session.physics[_LIGHT].eigen_solve.resonances[0], []
    for shares in ((0.25, 0.4, 6e-3, 1e-4), (0.25, 0.2), (6e-3, 1e-4)):
        light = SimpleNamespace(name=_LIGHT, eigen_solve=SimpleNamespace(
            resonances=[replace(own, pml_fraction=share) for share in shares]))
        checked.append(' '.join(text for _, text in absorbed_messages(light, 1)))
    checks.add('absorbed_warns', 'optical_mode 3' in checked[0] and 'No other' in checked[1] and not checked[2]
               and 'absorbing layer' not in ' '.join(results.summary().get('warnings') or []), checked)


def _check_absent(checks, results):
    """A resonance that was not found: the coupling that uses it gets empty rows in the form of the other one, and
    without another one the run fails."""
    from types import SimpleNamespace
    from ...model.study_optomechanics import _absent_couplings, _empty_table
    physics, table = results.session.physics, results.result(_PHYSICS, _COUPLING)
    found = SimpleNamespace(name='found', optical_physics=_LIGHT, optical_mode=1, typed_light=None)
    gone = SimpleNamespace(name='gone', optical_physics=_LIGHT, optical_mode=99, typed_light=None)
    absent = _absent_couplings(physics, _PHYSICS, SimpleNamespace(optomechanical_couplings=[gone, found]))
    checks.add('absent_named', list(absent) == ['gone'] and 'resonance 99' in absent['gone'], absent)
    empty = _empty_table(gone, table, absent['gone'])
    values = [value for row in empty['rows'] for value in row[2:]] + [empty['uniform_g_om'], empty['optical_frequency']]
    checks.add('absent_rows_empty', empty['absent'] and empty['optical_mode'] == 99 and np.isnan(values).all()
               and [row[:2] for row in empty['rows']] == [row[:2] for row in table['rows']])
    try:
        _absent_couplings(physics, _PHYSICS, SimpleNamespace(optomechanical_couplings=[gone]))
        refused = ''
    except ValueError as error:
        refused = str(error)
    checks.add('absent_alone_refused', 'resonance 99' in refused, refused)


def _check_standing(checks, results, rate):
    """The pattern at rest on the solved film of 'scatter' (rate [Hz]: of the travelling wave), then refused with one
    quantum of flow around the axis; last, because it changes the solver."""
    from .optomechanics import COUNTER_PROPAGATING, FilmOptomechanicalCoupling, relative_splitting
    from .vortices import film_vortices
    solver, optical = (results.session.physics[name] for name in (_PHYSICS, _LIGHT))
    standing = FilmOptomechanicalCoupling(
        'standing', _LIGHT, 1, eps_helium=results.result(_PHYSICS, _COUPLING)['helium_permittivity'],
        scattering=COUNTER_PROPAGATING, film_wave='standing', film_order=2 * _ORDER)
    table = standing.evaluate(optical, solver)
    checks.add_relative('standing_rate', table['rows'][0][table['columns'].index('counter_propagating_rate')],
                        rate / math.sqrt(2.0), 1e-9)
    vortices = film_vortices(solver)
    vortices.add_ring('current', 1, 1)
    solve = solver.solve_eigenfrequencies(1)
    total = vortices.splitting(solve)[0][0]              # .., first-order splitting, solved splitting [Hz]
    wave = solve.modes[0]
    checks.add_relative('splitting_by_a_quantum', relative_splitting(solver.film, wave) * wave.frequency,
                        abs(total[-1]), 1e-2, first_order=total[-2])
    try:
        standing.evaluate(optical, solver)
        refused = ''
    except ValueError as error:
        refused = str(error)
    checks.add('standing_refused_with_flow', 'no pattern stands still' in refused, refused)


# ---- superfluid_film_quantum: the sphere's lowest wave under a laser on resonance (no damping, no cooling there): photon
# number of the total and external linewidth, thermal quanta at the film's own temperature. With 2 M crests the wave
# turns the light around instead (quantum.counter_propagating has the formulas): one quantum of circulation makes the
# wave with the light faster than the one against it, and with the circulation reversed the two change places
_POWER, _EXTERNAL, _QUALITY = 1e-4, 5e10, 1e4          # W, Hz, 1
_TURNED, _TURNED_POWER = ('forth', 'back'), 1e-5       # one quantum of circulation, minus one


def _turned_model(quanta=1, film=(), extra=(), drive=None, **coupling):
    """The wave of 2 M crests with a current, under the laser of _quantum_model."""
    spec = _quantum_model({'azimuthal_order': 2 * _ORDER}, **{'scattering': 'counter_propagating', **coupling})
    light, helium = spec.physics
    helium.features += [FeatureSpec('current', 'persistent_current', params={'quantum_number': quanta}), *film]
    light.features[-1].params.update({'power': _TURNED_POWER, **(drive or {})})
    light.features += [FeatureSpec(_LINES, 'sideband_spectrum'), *extra]
    return spec


def _quantum_model(film=None, **coupling):
    return _sphere_model(
        'film wave on a sphere driven by a laser', QUANTUM_NOISE_STUDY,
        {**_counts(1), 'frequency_start': 1e5, 'frequency_stop': 1e7, 'n_frequencies': 21},
        [_light(_COUPLING, mechanical_quality_factor=_QUALITY, **coupling),
         FeatureSpec(_BATH, 'mechanical_bath', params={'first_mode': 1, 'n_modes': 1})], film=film,
        light=[FeatureSpec(_BUDGET, 'loss_budget'),
               FeatureSpec(_DRIVE, 'cavity_drive', params={'optical_mode': 1, 'external_linewidth': _EXTERNAL,
                                                           'power': _POWER, 'detuning': 0.0})])


def _check_quantum(results_by_name):
    from ...model.validate import validate
    checks, results = SubChecks(), results_by_name['driven']
    drive, coupling = results.result(_LIGHT, _DRIVE), results.result(_PHYSICS, _COUPLING)
    losses = results.result(_LIGHT, _BUDGET)
    row = dict(zip(losses['columns'], losses['rows'][0]))
    checks.add_relative('solved_linewidth', row['linewidth'], coupling['optical_frequency'] / coupling['optical_q_factor'],
                        1e-9)
    checks.add_error('no_absorption', abs(row['linewidth_absorption']) / row['linewidth'], 1e-9)
    checks.add_relative('drive_linewidth', drive['linewidth'], row['linewidth'] + _EXTERNAL, 1e-9)
    kappa, external = _TWO_PI * drive['linewidth'], _TWO_PI * drive['external_linewidth']
    checks.add_relative('photon_number', drive['series']['photon_number'][0],
                        4.0 * external * _POWER / (HBAR * _TWO_PI * drive['frequency'] * kappa ** 2), 1e-4)
    frequency = _column(results, 'frequency', _BATH)[0]
    checks.add_relative('bath_temperature', _column(results, 'bath_temperature', _BATH)[0], _TYPED['temperature'], 1e-12)
    checks.add_relative('bath_quality', _column(results, 'quality_factor', _BATH)[0], _QUALITY, 1e-12)
    thermal = 1.0 / math.expm1(HBAR * _TWO_PI * frequency / (K_B * _TYPED['temperature']))
    checks.add_relative('thermal_quanta', _column(results, 'thermal_occupation', _BATH)[0], thermal, 1e-9)
    checks.add_relative('driven_quanta', drive['series'][f'occupation:{_PHYSICS}:1'][0], thermal, 1e-2)
    _check_turned(checks, results_by_name)
    readout = FeatureSpec('readout', 'quantum_readout')
    for name, text, model in (
            ('dispersive_too', 'the two in one run', _turned_model(film=[_light(_SHIFT)])),
            ('readout', 'works on one resonance', _turned_model(extra=[readout])),
            ('standing', 'film_wave standing', _turned_model(film_wave='standing')),
            ('squeezed', 'only an ideal laser', _turned_model(drive={'input_state': 'squeezed', 'squeezing_db': 3.0})),
            ('bare', 'detuning_reference bare', _turned_model(drive={'detuning_reference': 'bare'})),
            ('phase', 'the phase between', _turned_model(drive={'backward_power': 1e-6, 'mode_splitting': 1e9})),
            ('uneven', 'the uneven rim and the', _turned_model(drive={'mode_splitting': 1e9, 'wave_splitting': 1e3})),
            ('nothing_turned', 'has an effect only where', _turned_model(scattering='forward',
                                                                         drive={'mode_splitting': 1e9}))):
        found = [issue.message for issue in validate(model) if issue.level == 'error']
        checks.add(f'refused_{name}', any(text in message for message in found), found)

    def current(name, quanta):
        return FeatureSpec(name, 'persistent_current', params={'quantum_number': quanta})

    def vortices(name, quanta, radius):
        return FeatureSpec(name, 'spread_vortices', params={'net_quanta': quanta, 'inner_radius': radius})
    for name, wave, still, flows in (
            ('current', 'standing', False, [current('one', 1)]),
            ('rings', 'standing', False, [vortices('near', 1, 0.3 * _RADIUS), vortices('far', -1, 0.6 * _RADIUS)]),
            ('cancelled', 'standing', True, [current('one', 1), current('two', -1)]),
            ('travelling', 'travelling', True, [current('one', 1)])):
        found = [issue.message for issue in validate(_scatter_model(*flows, film_wave=wave)) if issue.level == 'error']
        expected = not found if still else len(found) == 1 and 'no pattern stands still' in found[0]
        checks.add(f'standing_{name}', expected, found)
    return checks.result()


def _check_turned(checks, results_by_name):
    """The models of _TURNED: the partner wave against the one solved with the flow reversed, spectrum and occupations
    against the closed forms on resonance with a broad line."""
    rows = {name: {key.split(':')[0]: values[0] for key, values in results.result(_LIGHT, _DRIVE)['series'].items()}
            for name, results in ((name, results_by_name[name]) for name in _TURNED)}
    columns = {name: (lambda key, results=results_by_name[name]: _column(results, key, _BATH)[0]) for name in _TURNED}
    forth, back = columns['forth'], columns['back']
    for key in ('frequency', 'scattering_rate'):
        for sense, other in (('with', 'against'), ('against', 'with')):
            checks.add_relative(f'{key}_{sense}', forth(f'{key}_{sense}'), back(f'{key}_{other}'), 1e-6)
    checks.add('flow_speeds_up', forth('frequency_with') > forth('frequency_against'))
    row, drive = rows['forth'], results_by_name['forth'].result(_LIGHT, _DRIVE)
    for sense, sign in (('with', 1.0), ('against', 0.0)):
        frequency = forth(f'frequency_{sense}')
        strength = 4.0 * forth(f'coupling_rate_{sense}') ** 2 / drive['linewidth']
        damping = frequency / _QUALITY
        thermal = 1.0 / math.expm1(HBAR * _TWO_PI * frequency / (K_B * _TYPED['temperature']))
        expected = (damping * thermal + sign * strength) / (damping + (1.0 - 2.0 * sign) * strength)
        checks.add_relative(f'quanta_{sense}', row[f'occupation_{sense}'], expected, 1e-3)
        checks.add_relative(f'photons_{sense}', row[f'sideband_rate_{sense}'], drive['escape_efficiency'] * _TWO_PI
                            * strength * (expected + sign), 1e-3)
    spectrum = results_by_name['forth'].result(_LIGHT, _LINES)
    for line, side in zip(spectrum['sidebands'], ('red', 'blue')):
        checks.add_relative(f'peak_{side}', float(np.max(spectrum['series'][f'backward_{side}'])), line['height'], 1e-3)


# ---- superfluid_film_light_edges: silicon disk, radius 1 um, 0.22 um thick, film order 0; the light converges slowly
# at its sharp edges (sharp_edges.py). Wave 1 is odd about the middle of the disk and dark, wave 2 even. wall_curvature
# off: the film goes evenly over the edges, else the wave hardly moves where the light peaks
_DISK, _THICK, _SILICON, _DISK_ORDER = 1.0e-6, 0.22e-6, 12.08, 5
_TIPS = {'coarse': 25e-9, 'fine': 1e-9}                 # element size at the edges


def _disk_model(tip):
    window, middle = 1.8e-6, 0.8e-6
    mesh = _triangles(100e-9)
    mesh.mode, mesh.h_min = 'nonuniform', tip
    mesh.size_points = [[_DISK, middle + side * _THICK, tip] for side in (-0.5, 0.5)]
    spec = _spec('coated silicon disk with sharp edges', DomainSpec(size_x=window, size_y=2.0 * middle), mesh, _OUTLINE,
                 {'wall_curvature': False}, [_film('disk'), _light(_COUPLING)],
                 StudySpec(type=OPTOMECHANICS_STUDY, settings=_counts(2)),
                 [GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': middle - 0.5 * _THICK, 'x1': _DISK,
                                                     'y1': middle + 0.5 * _THICK})],
                 [MaterialSpec('silicon_like', properties={'eps_r': _SILICON}, selection=['disk'])])
    spec.physics.insert(0, PhysicsSpec(_LIGHT, 'em_fdfd_bor', settings={
        'azimuthal_order': _DISK_ORDER, 'wavelength': 1.5e-6, 'discretization': 'quadratic', 'bc_x_hi': 'cpml',
        'bc_y_lo': 'cpml', 'bc_y_hi': 'cpml', 'pml_cells': 5, 'pml_kappa_max': 1.0}))
    return spec


def _check_edges(results_by_name):
    from .optomechanics import film_samples
    from .sharp_edges import EDGE_ERROR, edge_errors, edge_field
    checks = SubChecks()
    for name, eps in (('silica', 2.085), ('silicon', _SILICON), ('conductor', 1e8)):       # 90 deg in vacuum
        exponent = edge_field((0.5 * math.pi, 1.5 * math.pi), (eps, 1.0), ())[0]
        checks.add_relative(f'exponent_{name}', math.sin(math.pi * exponent),
                            abs((eps - 1.0) / (eps + 1.0) * math.sin(0.5 * math.pi * exponent)), 1e-6,
                            exponent=exponent)
    pulls = {}
    for name in ('coarse', 'fine'):
        solver, optical = (results_by_name[name].session.physics[key] for key in (_PHYSICS, _LIGHT))
        table = results_by_name[name].result(_PHYSICS, _COUPLING)
        edges = edge_errors(solver, optical, film_samples(solver, optical, 1, table['helium_permittivity']))
        checks.add(f'{name}_edges', len(edges) == 2, len(edges))
        pulls[name] = table['uniform_g_om'], table['uniform_g_om'] + float(edges.missing.sum())
        warned = [text for text in results_by_name[name].summary()['warnings'] if 'sharp edges' in text]
        error = _column(results_by_name[name], 'edge_error', _COUPLING)[1]
        checks.add(f'{name}_warning', len(warned) == (name == 'coarse') == (error >= EDGE_ERROR),
                   {'edge_error': error, 'warnings': warned})
    truth = pulls['fine'][1]
    checks.add_bound('coarse_misses', abs(pulls['coarse'][0] / truth - 1.0), 0.02, at_least=True)
    checks.add_relative('estimated_missing_part', pulls['coarse'][1] - pulls['coarse'][0], truth - pulls['coarse'][0],
                        0.3)
    return checks.result()


# ---- superfluid_film_light_3d: the slab of selftests_optomechanics_3d (1.0 x 0.4 x 0.6 um box, 0.2 um thick) on quadratic
# tetrahedra, film on its top face; 'half' is drawn up to the mirror plane x = a / 2; 'moving': its
# glass is so soft that the wave of the slab along x runs _SOFT x as fast as that of the film (coupling
# solid_superfluid_motion): the mode is still the film's, with a little motion of the solid
_CELL_3D, _TOLERANCE_3D, _SOFT = 0.1e-6, 5e-3, 1.3


def _slab_model(half, moving=False):
    from ..mechanics.selftests_optomechanics_3d import _BOX, _EPS as slab_eps, _SLAB, _TARGET_FACTOR, _reference
    width, depth, height = _BOX
    wavelength, _ = _reference(width, height)
    drawn = 0.5 * width if half else width
    walls = {f'bc_{axis}_{side}': 'pec' for axis in 'xyz' for side in ('lo', 'hi')}
    if half:
        walls['bc_x_hi'] = 'symmetric'                   # E_y, along the plane, is even
    spec = _spec(
        'coated slab in a closed box (3D)', DomainSpec(size_x=drawn, size_y=depth, size_z=height),
        MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL_3D, mesher='builtin'),
        'superfluid_film_3d', {},
        [_film('slab', coated_faces='direction', direction_z=1.0, direction_angle=10.0),
         _light(_COUPLING, helium_permittivity=slab_eps)],
        StudySpec(type=OPTOMECHANICS_STUDY, settings={'n_mechanical_modes': 1 if half else 2, 'n_optical_resonances': 1}),
        [GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': _SLAB[0], 'x1': drawn, 'y1': depth, 'z1': _SLAB[1]})],
        [MaterialSpec('glass', properties={'eps_r': slab_eps}, selection=['slab'])])
    spec.physics.insert(0, PhysicsSpec(_LIGHT, 'em_fdfd_3d', settings={
        **walls, 'wavelength': _TARGET_FACTOR * wavelength, 'discretization': 'quadratic'}))
    if moving:
        wavenumber, density, poisson = _TWO_PI / width, 2200.0, 0.25
        frequency = float(_omega(wavenumber)) / _TWO_PI
        spec.materials[0].properties.update(rho=density, poisson_ratio=poisson, youngs_modulus=density * (
            1.0 - poisson ** 2) * (_SOFT * _TWO_PI * frequency / wavenumber) ** 2)
        spec.physics[1].settings['target_frequency'] = frequency
        spec.physics.append(PhysicsSpec(
            'solid', 'solid_mechanics_3d', settings={'target_frequency': _SOFT * frequency, 'discretization': 'quadratic'},
            features=[FeatureSpec('walls', 'roller', ['x_lo', 'y_lo', 'y_hi']), FeatureSpec('middle', 'symmetry', ['x_hi']),
                      _light(_COUPLING, photoelastic=False)]))
        spec.couplings.append(CouplingSpec('ride', 'solid_superfluid_motion', 'solid', _PHYSICS))
    return spec


def _check_slab(results_by_name):
    from ..mechanics.selftests_optomechanics_3d import _BOX, _SLAB, _reference
    from .optics import fields_at
    from .optomechanics import film_samples
    checks, (width, depth, height) = SubChecks(), _BOX
    _, both_faces = _reference(width, height)
    wavenumber = _TWO_PI / width
    omega = float(_omega(wavenumber))
    mass = _mass(wavenumber, 0.5 * width * depth)       # of the whole film, drawn or not
    zero_point = math.sqrt(HBAR / (2.0 * mass * omega))
    for name in ('full', 'half'):
        results = results_by_name[name]
        table = results.result(_PHYSICS, _COUPLING)
        checks.add_error(f'{name}_no_sharp_edge', float(np.abs(_column(results, 'edge_error', _COUPLING)).max()), 0.0)
        checks.add_relative(f'{name}_uniform_film', table['uniform_g_om'], 0.5 * both_faces, _TOLERANCE_3D)
        last = [_column(results, column, _COUPLING)[-1] for column in ('frequency', 'effective_mass', 'g0')]
        for column, value, expected in zip(('frequency', 'mass', 'rate'), last,
                                           (omega / _TWO_PI, mass, 0.25 * abs(both_faces) * zero_point / _TWO_PI)):
            checks.add_relative(f'{name}_{column}', abs(value), expected, _TOLERANCE_3D)
    # the field at points in the air, E_y = sin(pi x / a) f(z), and what is not air: slab, outside
    solver, optical = (results_by_name['half'].session.physics[name] for name in (_PHYSICS, _LIGHT))
    above = _SLAB[1] + 0.3 * (height - _SLAB[1])
    field, seen = fields_at(film_samples(solver, optical, 1, 1.05), optical, 1, np.array(
        [[0.45 * width, 0.4 * depth, above], [0.2 * width, 0.6 * depth, above],
         [0.2 * width, 0.5 * depth, 0.5 * sum(_SLAB)], [0.6 * width, 0.5 * depth, above]]))
    checks.add('points_seen', seen.tolist() == [True, True, False, False], seen.tolist())
    checks.add_relative('point_fields', float(np.abs(field[1, 1] / field[0, 1])),
                        math.sin(0.2 * math.pi) / math.sin(0.45 * math.pi), 2e-2)
    checks.add_error('point_directions', float(np.abs(field[:2, [0, 2]]).max() / np.abs(field[0, 1])), 2e-2)
    odd = _column(results_by_name['full'], 'g0', _COUPLING)
    checks.add_error('odd_wave_is_dark', abs(odd[0] / odd[-1]), 1e-2)
    # on the moving slab: amplitude a of its one mode (W, g0_bare) from its share of the energy, a^2 (W^2 + omega^2) / 2 omega^2
    results = results_by_name['moving']
    joint = {name: float(_column(results, name, _COUPLING)[0])
             for name in ('frequency', 'g0_film', 'g0_solid', 'g0', 'solid_share')}
    table = results.result('solid', _COUPLING)
    bare = dict(zip(table['columns'], table['rows'][0]))
    ratio = bare['frequency'] / joint['frequency']
    amplitude = math.sqrt(2.0 * joint['solid_share'] / (1.0 + ratio ** 2))
    checks.add_bound('moving_share', joint['solid_share'], 1e-5, at_least=True, bare=ratio)
    checks.add_relative('moving_solid_part', abs(joint['g0_solid']), abs(bare['g0']) * math.sqrt(ratio) * amplitude, 1e-6)
    checks.add_relative('moving_film_part', abs(joint['g0_film']), 0.25 * abs(both_faces) * zero_point / _TWO_PI, 1e-2)
    checks.add_relative('moving_sum', joint['g0_film'] + joint['g0_solid'], joint['g0'], 1e-12)
    return checks.result()


# ---- superfluid_film_typed_light: strip of length L (1D), waves cos(n pi x / L), under light typed with the pattern
# 1 + cos(2 pi x / L): wave 1 is dark, wave 2 takes int cos (1 + cos) / int (1 + cos) = 1/2 of the uniform shift
_STRIP, _ACROSS, _TYPED_SHIFT, _TYPED_LIGHT = 10e-6, 3e-6, -3.0e18, 'typed_light'


def _typed_specs():
    waves = _typed_strip()
    waves.physics[0].features.pop()                      # no coupling: the result light_coupling comes by itself
    waves.study = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2})
    return {'strip': _typed_strip(), 'waves': waves}


def _typed_strip():
    light = FeatureSpec(_TYPED_LIGHT, 'typed_optical_resonance', params={
        'optical_frequency': 1.934e14, 'shift_per_thickness': _TYPED_SHIFT, 'linewidth': 1e9, 'width_across': _ACROSS,
        'light_profile': f'1 + cos(2*pi*x/{_STRIP:g})'})
    coupling = FeatureSpec(_COUPLING, 'optomechanical_coupling', params={
        'typed_resonance': f'{_PHYSICS}.{_TYPED_LIGHT}'})
    return _spec('strip of a film under typed light (1D)', DomainSpec(size_x=_STRIP, size_y=None),
                 MeshSpec(mode='uniform', dx=_STRIP / 40), _FLAT, {}, [_film('all'), light, coupling],
                 StudySpec(type=OPTOMECHANICS_STUDY, settings={'n_mechanical_modes': 2}))


def _check_typed(results_by_name):
    checks, results = SubChecks(), results_by_name['strip']
    g0, mass = _column(results, 'g0', _COUPLING), _column(results, 'effective_mass', _COUPLING)
    wavenumber = _TWO_PI / _STRIP
    expected = _mass(wavenumber, 0.5 * _STRIP * _ACROSS)
    zero_point = math.sqrt(HBAR / (2.0 * expected * float(_omega(wavenumber))))
    checks.add_relative('mass_of_the_strip', mass[1], expected, 1e-4)
    checks.add_relative('rate', abs(g0[1]), 0.5 * abs(_TYPED_SHIFT) * zero_point, 1e-4)
    checks.add_error('dark_wave', abs(g0[0] / g0[1]), 1e-6)
    checks.add_relative('uniform_film', results.result(_PHYSICS, _COUPLING)['uniform_g_om'], _TWO_PI * _TYPED_SHIFT,
                        1e-12)
    table = results_by_name['waves'].result(_PHYSICS, 'light_coupling')
    dark, seen = (dict(zip(table['columns'], row)) for row in table['rows'])
    checks.add_relative('by_itself_rate', seen['g0'], g0[1], 1e-12)
    checks.add_relative('by_itself_per_nm', abs(seen['light_shift_per_nm']), 0.5 * abs(_TYPED_SHIFT) * 1e-9, 1e-4)
    checks.add('by_itself_reason', (dark['seen_by_light'], seen['seen_by_light'], seen['reason']) == ('no', 'yes', '')
               and 'cancel' in dark['reason'], dark['reason'])
    return checks.result()


SUPERFLUID_LIGHT_CASES = (
    SelfTestCase(
        'superfluid_film_typed_light', 'Superfluid film: waves of a strip under typed light',
        'A light resonance typed by its frequency, linewidth and shift per film thickness, with the pattern '
        '1 + cos(2 pi x / L) on a strip (1D): the wave cos(2 pi x / L) shifts it by half the uniform shift per metre, '
        'the wave cos(pi x / L) not at all; mass and g0 are those of the strip of the typed width. '
        'An eigenfrequency study without a coupling gives the same g0 by itself (light_coupling), with the reason for '
        'the dark wave.',
        _typed_specs, _check_typed, max_wall_time=120.0, backends=('cpu',)),
    SelfTestCase(
        'superfluid_film_light_sphere', 'Superfluid film: shift and scattering of light on a sphere',
        f'A sphere (n = 2, whispering-gallery resonances l = m = {_ORDER}, triangles): a uniform film shifts the light like '
        f'a larger sphere (-omega / R, TE and TM, {_G_TOLERANCE:g}); the lowest wave P_2 and the wave of order {2 * _ORDER} '
        'that reflects the light around the axis against integrals of sines; waves of an order >= 1 give exactly no shift; '
        'a pattern at rest scatters 1 / sqrt(2) as strongly and is refused once one quantum flows around the axis; '
        f'the film pushed by {_PHOTONS:g} photons shifts the light by the sum of 2 N g0^2 / Omega over its waves '
        f'({_WAVE_TOLERANCE:g}).',
        _sphere_specs, _check_sphere, max_wall_time=900.0, heavy=True, backends=('cpu',)),
    SelfTestCase(
        'superfluid_film_quantum', 'Superfluid film: a film wave in the quantum noise study',
        'The lowest wave on that sphere with a laser on resonance: linewidth from the loss budget on triangles, photon '
        'number, thermal quanta at the temperature of the film, occupation without cooling at zero detuning. A wave '
        'that turns the light around, with a flow: the partner against the flow is the wave of the reversed flow, its '
        'quanta and the light that comes back follow the closed forms (1e-3). Refused: such light together with a '
        'coupling that shifts the resonance, a readout or squeezed light, a standing film wave on a film with a net '
        'flow.',
        lambda: {'driven': _quantum_model(), **{name: _turned_model(quanta) for name, quanta in zip(_TURNED, (1, -1))}},
        _check_quantum, backends=('cpu',)),
    SelfTestCase(
        'superfluid_film_light_edges', 'Superfluid film: light at the sharp edges of a disk',
        'What the mesh misses of the pull at the sharp edges of a silicon disk: exponents of the field at 90 deg edges '
        'against the closed relation; the estimated missing part of the pull on coarse elements against '
        'fine elements at the edges; the warning is there on the coarse elements only.',
        lambda: {name: _disk_model(tip) for name, tip in _TIPS.items()}, _check_edges, backends=('cpu',)),
    SelfTestCase(
        'superfluid_film_light_3d', 'Superfluid film 3D: coated slab in a closed box',
        'A slab across a closed box (tetrahedra) with a film on its top: shift per uniform thickness from the layered '
        'cavity, frequency, mass and coupling rate of the wave cos(2 pi x / a), the same numbers from half the drawing with '
        f'a mirror plane, to {_TOLERANCE_3D:g}; no shift by the odd wave; on a soft slab that moves with it (coupling '
        'solid_superfluid_motion) the parts of film and solid in the rate.',
        lambda: {'full': _slab_model(False), 'half': _slab_model(True), 'moving': _slab_model(True, True)}, _check_slab,
        max_wall_time=900.0, heavy=True, backends=('cpu',)),
)
