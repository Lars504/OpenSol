"""Self-tests of the couplings of definitions_superfluid.py. heat_superfluid_temperature: films above a bath on solids
that are warmer at one end, planar, on the wall of a cylinder (r, z) and on top of a slab in 3D.
superfluid_heat_evaporation: the same shapes cooled by evaporation."""
# The solid conducts between two held sides, so its temperature is linear and the film at height H above the bath has
#   h = (alpha / (g H - int_T0^T s dT'))^(1/3):
# at equal chemical potential the warm film is thicker (helium flows towards heat), about 4 % here. Without surface tension
# the thickness follows the temperature point by point; its extremes lie on the held sides.
import math
from dataclasses import replace

import numpy as np

from ..core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, with_exact_cg
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

_HEAT, _FILM = 'heat', 'film'
_COLD, _WARM = 0.5, 0.6                      # K
_ALPHA, _GRAVITY, _HEIGHT = 2.6e-24, 9.80665, 0.1
_SIDE = 2e-6                                 # m
_TOLERANCE = 1e-5                            # float32 conductivity, a linear temperature is exact


def _spec(film_type, size, held, geometry=(), heat_settings=None, **coating):
    """held: the cold and the warm side; coating: params of the film feature."""
    solid = [geometry[0].name] if geometry else ['all']
    three_d = 'size_z' in size
    return with_exact_cg(ModelSpec(
        title=f'Self-test: film on a warm solid ({film_type})', domain=DomainSpec(**size), geometry=list(geometry),
        materials=[MaterialSpec('substrate', properties={'k': 1.0, 'alpha_vdw': _ALPHA}, selection=solid)],
        physics=[PhysicsSpec(_HEAT, 'heat', settings={'T0': _COLD, **(heat_settings or {})}, features=[
                     FeatureSpec(f'held_{side}', 'temperature', [side], {'temperature': temperature})
                     for side, temperature in zip(held, (_COLD, _WARM))]),
                 PhysicsSpec(_FILM, film_type, settings={
                     'temperature': _COLD, 'filling': 'reservoir_height', 'reservoir_height': _HEIGHT,
                     'gravity': _GRAVITY, 'surface_tension': False}, features=[
                         FeatureSpec('coating', 'film', solid, {'alpha_vdw': _ALPHA, **coating}),
                         FeatureSpec('rest', 'film_table')])],
        couplings=[CouplingSpec('warming', 'heat_superfluid_temperature', _HEAT, _FILM)],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform',
                         dx=_SIDE / (4 if three_d else 10), mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY)), (_HEAT,))


def _specs():
    plane = {'size_x': _SIDE, 'size_y': _SIDE}
    return {
        'plane': _spec('superfluid_film', plane, ('x_lo', 'x_hi')),
        'plane_linear': _spec('superfluid_film', plane, ('x_lo', 'x_hi'), heat_settings={'discretization': 'linear'}),
        'cylinder': _spec('superfluid_film_axisymmetric', plane, ('y_lo', 'y_hi'),
                          [GeometrySpec('post', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 0.5 * _SIDE, 'y1': _SIDE})],
                          {'geometry': 'axisymmetric'}, coat_top=False, coat_underside=False),
        'slab': _spec('superfluid_film_3d', {**plane, 'size_z': _SIDE}, ('x_lo', 'x_hi'),
                      [GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _SIDE, 'y1': _SIDE,
                                                    'z1': 0.5 * _SIDE})])}


# height [m] of the cold and of the warm end above the origin of the drawing
_ENDS = {'plane': (0.0, 0.0), 'plane_linear': (0.0, 0.0), 'cylinder': (0.0, _SIDE), 'slab': (0.5 * _SIDE, 0.5 * _SIDE)}


def _check(results_by_name):
    from ..physics.superfluid.helium_data import entropy_integral
    from ..physics.superfluid.warm_solid import apart_solids
    checks = SubChecks()
    lift = entropy_integral(_WARM) - entropy_integral(_COLD)
    checks.add_relative('phonon_entropy', lift, 1.73 * (_WARM ** 4 - _COLD ** 4), 0.05)
    for name, (cold, warm) in _ENDS.items():
        table = results_by_name[name].result(_FILM, 'rest')
        thin, thick = (float(table['rows'][0][table['columns'].index(f'thickness_{end}')]) for end in ('min', 'max'))
        checks.add_relative(f'{name}_cold', thin, float(np.cbrt(_ALPHA / (_GRAVITY * (_HEIGHT + cold)))), _TOLERANCE)
        checks.add_relative(f'{name}_warm', thick, float(np.cbrt(_ALPHA / (_GRAVITY * (_HEIGHT + warm) - lift))),
                            _TOLERANCE)
        checks.add_bound(f'{name}_thicker_where_warm', thick / thin, 1.03, at_least=True)
        film = results_by_name[name].session.physics[_FILM]                         # the waves: the mean, its helium
        checks.add_relative(f'{name}_waves', film.film_heat.temperature, 0.5 * (_COLD + _WARM), _TOLERANCE)
        film.other_solids = lambda name=name: [results_by_name[name].session.physics[_HEAT]]       # as if not coupled
        said = apart_solids(film)
        checks.add(f'{name}_solid_apart', len(said) == 1 and 'under the film' in said[0][1], said)
        checks.add(f'{name}_helium', film.helium.temperature == film.film_heat.temperature, film.helium.temperature)
    return checks.result()


# ---- superfluid_heat_evaporation: heat against a scalar equation (by bisection), the fin against cosh ----
# With b = (L_f + T0 s) / (R T0) - 5/2, L_f = L - mu, and nu_0 the emission at T0 (all typed constants):
#   nu(T) = nu_0 (T / T0)^2 exp(b (1 - T0 / T)),  J = nu - x nu_0,  q = R ((2 T + b T0) nu - (2 + b) T0 x nu_0).
# 'plate' (planar, large cell, both couplings, fed from an edge): Q t = q(T) = G (T_s - T); thickness at T; rho_s d v =
# J x. 'sealed' (planar, closed, its edges in the thermal radiation of a warm room): uniform, so J = 0:
#   Q t + sigma (T_room^4 - T_s^4) x 4 t / side = 2 R nu(T) (T - T0) = G (T_s^4 - T^4) / (4 T0^3), G growing as T^3.
# 'post' (r, z), wall coated, large cell: q(T_s) = Q radius / 2.
# 'slab' (tetrahedra), top coated, closed: k (T_b - T_s) / H = G (T_s - T) = 2 R nu(T) (T - T0).
# 'fin' (planar, closed), one side held at T0 + dT, small: q = q' theta - a <theta>, J = nu' (theta - <theta>), <> the
# mean:
#   theta = A cosh(m (L - x)) + (a / q') <theta>, m^2 = q' / (k t).
_EVAPORATION = 'superfluid_heat_evaporation'
_GAS_CONSTANT = 1.380649e-23 / 6.64647908e-27       # k_B / m4 [J/(kg K)]
_START, _RHO, _FRACTION, _FILM_THICKNESS = 1.0, 145.0, 0.9, 5e-9
_LATENT, _PRESSURE, _ENTROPY, _ACCOMMODATION = 1.8e4, 0.03, 16.0, 0.7    # little vapour: larger effects
_CONDUCTANCE, _PLATE, _K = 60.0, 1e-7, 1e-2         # W/(m^2 K), m, W/(m K)
_DEEP = 5.0                                         # m above the bath: a film the warmth thickens by some 10 %
_SMALL = 1e-6                                       # K, small signal
_ROOM, _STEFAN = 130.0, 5.670374419e-8               # K, W/(m^2 K^4)
_FIN = 2e-5                                         # m
_FLUXES = {'plate': 3.0, 'sealed': 3.0, 'post': 6.0}   # W/m^2 into the film
_BLOCK_WARM = 1.1                                   # K, bottom of the slab
_SHARP, _FIN_TOLERANCE = 1e-6, 2e-4                # float32 conductivity; the fin: linear and quadratic cells of L / 20


def _thickness_potential() -> float:
    return -_ALPHA / _FILM_THICKNESS ** 3


def _emission(potential) -> tuple:
    """(nu_0, b) of the header."""
    thermal = _GAS_CONSTANT * _START
    return (_ACCOMMODATION * _PRESSURE * math.exp(potential / thermal) / math.sqrt(2.0 * math.pi * thermal),
            (_LATENT - potential + _START * _ENTROPY) / thermal - 2.5)


def _emitted(temperature, potential) -> float:
    start, steepness = _emission(potential)
    return start * (temperature / _START) ** 2 * math.exp(steepness * (1.0 - _START / temperature))


def _open_heat(temperature, potential) -> float:
    """q(T) with x = 1."""
    start, steepness = _emission(potential)
    return _GAS_CONSTANT * ((2.0 * temperature + steepness * _START) * _emitted(temperature, potential)
                            - (2.0 + steepness) * _START * start)


def _sealed_heat(temperature, potential) -> float:
    """q(T) with J = 0."""
    return 2.0 * _GAS_CONSTANT * _emitted(temperature, potential) * (temperature - _START)


def _root(function) -> float:
    from scipy.optimize import brentq
    return brentq(function, _START, 2.0, xtol=1e-15, rtol=1e-14)


def _cooled(film_type, size, *, gas, filling, geometry=(), heat=(), film=(), conductance=None, plate=None, both=False,
            critical=None, kind=TRIANGLE_MESH, dx, k=_K, settings=None, coating=None, law='constant'):
    """A solid with the features `heat` whose film evaporates."""
    solid = [geometry[0].name] if geometry else ['all']
    contact = [] if conductance is None else [FeatureSpec('contact', 'substrate_conductance', solid,
                                                          {'conductance': conductance, 'temperature_law': law})]
    options = {'gas': gas, **({} if plate is None else {'plate_thickness': plate}),
               **({} if critical is None else {'critical_velocity': critical})}
    return with_exact_cg(ModelSpec(
        title=f'Self-test: evaporation cooling ({film_type})', domain=DomainSpec(**size), geometry=list(geometry),
        materials=[MaterialSpec('substrate', properties={'k': k, 'alpha_vdw': _ALPHA}, selection=solid)],
        physics=[PhysicsSpec(_HEAT, 'heat', settings={'T0': _START, **(settings or {})}, features=list(heat)),
                 PhysicsSpec(_FILM, film_type, settings={
                     'helium_properties': 'typed', 'helium_density': _RHO, 'superfluid_fraction': _FRACTION,
                     'temperature': _START, 'gravity': _GRAVITY, 'surface_tension': False, **filling}, features=[
                         FeatureSpec('coating', 'film', solid, {'alpha_vdw': _ALPHA, **(coating or {})}),
                         FeatureSpec('warmth', 'film_temperature', [], {'entropy': _ENTROPY, 'specific_heat': 100.0}),
                         FeatureSpec('vapour', 'evaporation', [], {
                             'latent_heat': _LATENT, 'vapour_pressure': _PRESSURE,
                             'accommodation_coefficient': _ACCOMMODATION}), *contact, *film])],
        couplings=[CouplingSpec('cooling', _EVAPORATION, _FILM, _HEAT, params=options),
                   *([CouplingSpec('warming', 'heat_superfluid_temperature', _HEAT, _FILM)] if both else [])],
        meshes=[MeshSpec(name='mesh', kind=kind, mode='uniform', dx=dx, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY)), (_HEAT,))


def _source(density):
    return FeatureSpec('light', 'heat_source', ['all'], {'Q': density})


def _cooled_specs():
    plane = {'size_x': _SIDE, 'size_y': _SIDE}
    bath = {'filling': 'reservoir_height', 'reservoir_height': _DEEP}
    typed = {'filling': 'mean_thickness', 'mean_thickness': _FILM_THICKNESS}
    slab = GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _SIDE, 'y1': _SIDE, 'z1': 0.5 * _SIDE})
    post = GeometrySpec('post', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 0.5 * _SIDE, 'y1': _SIDE})
    return {
        'plate': _cooled('superfluid_film', plane, gas='reservoir', filling=bath, both=True, conductance=_CONDUCTANCE,
                         critical=1e-12, plate=_PLATE, heat=[_source(_FLUXES['plate'] / _PLATE)], dx=_SIDE / 5,
                         film=[FeatureSpec('fed', 'held_edge', ['x_hi'])]),
        'sealed': _cooled('superfluid_film', plane, gas='closed', filling=typed, conductance=_CONDUCTANCE, plate=_PLATE,
                          heat=[_source(_FLUXES['sealed'] / _PLATE), FeatureSpec(
                              'room', 'radiation', ['x_lo', 'x_hi', 'y_lo', 'y_hi'],
                              {'emissivity': 1.0, 'T_amb': _ROOM})],
                          dx=_SIDE / 5, k=1e4, law='cubic',
                          settings={'discretization': 'linear'}),
        'post': _cooled('superfluid_film_axisymmetric', plane, gas='reservoir', filling=typed, geometry=[post],
                        heat=[FeatureSpec('light', 'heat_source', ['post'], {'Q': 4.0 * _FLUXES['post'] / _SIDE})],
                        dx=_SIDE / 8, settings={'geometry': 'axisymmetric'},
                        coating={'coat_top': False, 'coat_underside': False}),
        'slab': _cooled('superfluid_film_3d', {**plane, 'size_z': _SIDE}, gas='closed', filling=typed, geometry=[slab],
                        conductance=_CONDUCTANCE, kind=TETRAHEDRON_MESH, dx=_SIDE / 4, k=1e-4,
                        heat=[FeatureSpec('hot', 'temperature', ['z_lo'], {'temperature': _BLOCK_WARM})]),
        'fin': _cooled('superfluid_film', {'size_x': _FIN, 'size_y': _FIN / 10}, gas='closed', filling=typed,
                       plate=_PLATE, dx=_FIN / 60, heat=[
                           FeatureSpec('hot', 'temperature', ['x_lo'], {'temperature': _START + _SMALL})])}


def _scalars(results) -> dict:
    return results.session.physics[_HEAT].scalars()


def _check_uniform(checks, results_by_name):
    bath, typed = 0.0, _thickness_potential()           # mu counts from the surface of the bath
    area, rate = _SIDE ** 2, _emission(bath)[0]

    flux = _FLUXES['plate']                                                         # plate
    film = _root(lambda T: _open_heat(T, bath) - flux)
    evaporated = _emitted(film, bath) - rate
    found, results = _scalars(results_by_name['plate']), results_by_name['plate']
    checks.add_relative('plate: heat', found['film_heat'], flux * area, _SHARP)
    checks.add_relative('plate: warming of the film', found['film_temperature_max'] - _START, film - _START, _SHARP)
    checks.add_relative('plate: evaporated', found['film_evaporation'], evaporated * area, _SHARP)
    solid = results.session.physics[_HEAT]._surface_law.temperature()
    checks.add_relative('plate: warming of the solid', solid.max() - _START,
                        film + flux / _CONDUCTANCE - _START, _SHARP)
    lift = _ENTROPY * (film - _START)                                               # typed entropy: constant
    solver = results.session.physics[_FILM]
    thickness = float(np.cbrt(_ALPHA / (_GRAVITY * _DEEP - lift)))
    checks.add_error('plate: thickness', np.abs(solver.profile.thickness / thickness - 1.0).max(), _TOLERANCE)
    checks.add_bound('plate: thicker where warm', thickness / float(np.cbrt(_ALPHA / (_GRAVITY * _DEEP))), 1.005,
                     at_least=True)
    velocity, points = solver.evaporation.return_flow(), solver.static_space.points
    flow = _RHO * _FRACTION * thickness
    checks.add_error('plate: return flow', np.abs(velocity[..., 0] + evaporated * points[..., 0] / flow).max()
                     / (evaporated * _SIDE / flow), 2e-5)

    def warmed(T):                                                                  # sealed
        solid = (T ** 4 + 4.0 * _START ** 3 * _sealed_heat(T, typed) / _CONDUCTANCE) ** 0.25
        return _FLUXES['sealed'] + _STEFAN * (_ROOM ** 4 - solid ** 4) * 4.0 * _PLATE / _SIDE
    film = _root(lambda T: _sealed_heat(T, typed) - warmed(T))
    flux = warmed(film)
    checks.add_bound('sealed: radiation counts', flux / _FLUXES['sealed'], 1.5, at_least=True)
    found = _scalars(results_by_name['sealed'])
    checks.add_relative('sealed: heat', found['film_heat'], flux * area, _SHARP)
    checks.add_relative('sealed: warming', found['film_temperature_max'] - _START, film - _START, _SHARP)
    checks.add_error('sealed: nothing evaporates', found['film_evaporation'] / (_emitted(film, typed) * area), _SHARP)

    flux = _FLUXES['post']                                                          # post
    film = _root(lambda T: _open_heat(T, typed) - flux)
    wall = 2.0 * math.pi * 0.5 * _SIDE * _SIDE
    found = _scalars(results_by_name['post'])
    checks.add_relative('post: heat', found['film_heat'], flux * wall, _SHARP)
    checks.add_relative('post: warming', found['film_temperature_max'] - _START, film - _START, _SHARP)
    checks.add_relative('post: evaporated', found['film_evaporation'],
                        (_emitted(film, typed) - _emission(typed)[0]) * wall, 1e-5)

    resistance = 0.5 * _SIDE / 1e-4 + 1.0 / _CONDUCTANCE                            # slab
    film = _root(lambda T: _sealed_heat(T, typed) * resistance - (_BLOCK_WARM - T))
    found = _scalars(results_by_name['slab'])
    checks.add_relative('slab: heat', found['film_heat'], _sealed_heat(film, typed) * area, _SHARP)
    checks.add_relative('slab: warming', found['film_temperature_max'] - _START, film - _START, _SHARP)


def _check_fin(checks, results):
    potential = _thickness_potential()
    rate, steepness = _emission(potential)
    emitted_slope = rate * (2.0 + steepness) / _START
    gas_heat = _GAS_CONSTANT * (2.0 + steepness) * _START * emitted_slope                      # a of the header
    slope = _GAS_CONSTANT * rate * (2.0 + (2.0 + steepness) ** 2)
    m, share = math.sqrt(slope / (_K * _PLATE)), gas_heat / slope
    mean_shape = math.sinh(m * _FIN) / (m * _FIN)
    shape_share = share * mean_shape / (1.0 - share)                                # (a / q') <theta> / A
    scale = _SMALL / (math.cosh(m * _FIN) + shape_share)
    mean = scale * mean_shape / (1.0 - share)
    heat = results.session.physics[_HEAT]
    points = heat.domain.mesh.points[:, 0]
    rise = heat.system.values[:len(points)]
    checks.add_error('fin: temperature', np.abs(rise - scale * (np.cosh(m * (_FIN - points)) + shape_share)).max()
                     / _SMALL, _FIN_TOLERANCE)
    found = _scalars(results)
    checks.add_relative('fin: heat', found['film_heat'],
                        _K * _PLATE * _FIN / 10 * scale * m * math.sinh(m * _FIN), _FIN_TOLERANCE)
    checks.add_bound('fin: shaped by the film', m * _FIN, 2.0, at_least=True)
    solver = results.session.physics[_FILM]
    law = solver.evaporation
    checks.add_relative('fin: gas', law.gas_ratio[0] - 1.0, emitted_slope * mean / rate, _FIN_TOLERANCE)
    checks.add_error('fin: no net loss', abs(law.areas @ law.evaporating) / found['film_evaporation'], 1e-7)
    x = solver.static_space.points[..., 0]

    def carried(x):
        """int_0^x J dx / (nu' A)."""
        return (math.sinh(m * _FIN) - np.sinh(m * (_FIN - x))) / m - mean_shape * x
    along = np.linspace(0.0, _FIN, 2001)
    unit = emitted_slope * scale / (_RHO * _FRACTION * _FILM_THICKNESS)
    peak = unit * carried(along).max()
    checks.add_error('fin: return flow', np.abs(law.return_flow()[..., 0] + unit * carried(x)).max() / peak, 1e-3)
    checks.add_relative('fin: return speed', found['film_return_speed'], peak, 1e-3)


def _check_vapour(checks):
    """The closed form of the header against p_sat(T) exp((mu + int s) / (R T)) of the helium tables."""
    from ..physics.superfluid import helium_data
    cold, warm = 0.5, 0.7
    heat = float(helium_data.latent_heat(cold)) + cold * float(helium_data.entropy(cold))
    steepness = heat / (_GAS_CONSTANT * cold) - 2.5
    lift = float(helium_data.entropy_integral(warm)) - float(helium_data.entropy_integral(cold))
    checks.add_relative('vapour of the film', (warm / cold) ** 2.5 * math.exp(steepness * (1.0 - cold / warm)),
                        float(helium_data.vapour_pressure(warm)) / float(helium_data.vapour_pressure(cold))
                        * math.exp(lift / (_GAS_CONSTANT * warm)), 1e-3)


def _check_refusals(checks):
    from ..model.validate import validate

    def errors(change):
        spec = _cooled_specs()['sealed']
        change(spec)
        return ' | '.join(issue.message for issue in validate(spec) if issue.level == 'error')

    def without_vapour(spec):
        spec.physics[1].features = [feature for feature in spec.physics[1].features if feature.type != 'evaporation']

    def second_film(spec):
        spec.physics.append(replace(spec.physics[1], name='other'))
        spec.couplings.append(replace(spec.couplings[0], name='too', source='other'))
    checks.add('refused: two films on one solid', 'one film per heat physics' in errors(second_film))
    checks.add('refused: no plate thickness', 'plate thickness' in errors(
        lambda spec: spec.couplings[0].params.pop('plate_thickness')))
    checks.add('refused: no evaporation feature', "'evaporation'" in errors(without_vapour))


def _check_warnings(checks, results_by_name):
    def warned(name):
        return ' | '.join(results_by_name[name].session.physics[_FILM].runtime_warnings)
    checks.add('plate: faster than the critical velocity', 'critical velocity' in warned('plate'), warned('plate'))
    checks.add('post: nothing feeds the film', 'held_edge' in warned('post'), warned('post'))
    checks.add('slab: a steady state', 'held_edge' not in warned('slab'), warned('slab'))
    checks.add('slab: 0.1 K warmer than its setting', 'heat_superfluid_temperature' in warned('slab'), warned('slab'))
    law = results_by_name['slab'].session.physics[_FILM].evaporation
    checks.add('sealed: much warmer than its setting', 'superfluid fraction' in warned('sealed'), warned('sealed'))
    checks.add_raises('refused: warmer than superfluid', lambda: law.settle(np.full(len(law.entities), 50.0)))


def _check_snapshot(checks, results):
    """A kept solution brings back the state of the law on both physics."""
    solvers = [results.session.physics[name] for name in (_FILM, _HEAT)]
    heat, law = solvers[1], solvers[0].evaporation
    kept, before = [solver.solution_state() for solver in solvers], _scalars(results)
    slopes = law.linearise(heat._surface_law.temperature())
    heat.system.values += 0.01
    law.gas_ratio = 2.0 * law.gas_ratio
    law.settle(heat._surface_law.temperature())
    checks.add('snapshot: another state', _scalars(results)['film_temperature_max'] != before['film_temperature_max'])
    for solver, state in zip(solvers, kept):
        solver.restore_solution(state)
    again = law.linearise(heat._surface_law.temperature())
    checks.add('snapshot: restored', _scalars(results) == before
               and all(np.array_equal(one, other) for one, other in zip(slopes, again)))


def _check_cooled(results_by_name):
    checks = SubChecks()
    _check_warnings(checks, results_by_name)
    _check_uniform(checks, results_by_name)
    _check_fin(checks, results_by_name['fin'])
    _check_vapour(checks)
    _check_refusals(checks)
    _check_snapshot(checks, results_by_name['slab'])
    return checks.result()


SUPERFLUID_COUPLING_CASES = (
    SelfTestCase(
        'heat_superfluid_temperature', 'Heat -> superfluid film: thicker where the solid is warm',
        'Solids between a side at 0.5 K and one at 0.6 K, coated with a film fed from a bath 0.1 m below: smallest and '
        "largest thickness against h = (alpha / (g H - int s dT))^(1/3) on a plane (quadratic and linear heat elements), on "
        f'the wall of a cylinder (r, z) and on top of a slab of tetrahedra, to {_TOLERANCE:g}. Waves would take the '
        'helium of the mean temperature.',
        specs=_specs, check=_check),
    SelfTestCase(
        _EVAPORATION, 'Superfluid film -> heat: evaporation cools the solid',
        'Heat drawn, temperatures, mass and return flow of evaporating films against q(T) of an ideal gas solved by '
        'hand: heated plate (large cell; closed gas and thermal radiation; boundary resistance, both couplings as a '
        f'loop), heated post (r, z), slab of tetrahedra, to {_SHARP:g}; a fin in a closed gas against cosh, to '
        f'{_FIN_TOLERANCE:g}.',
        specs=_cooled_specs, check=_check_cooled),
)
