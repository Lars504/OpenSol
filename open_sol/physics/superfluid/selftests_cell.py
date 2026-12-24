"""Self-tests of helium given as in an experiment (helium_cell): fills of gas shared between films, gas and pool of a
cell, the mean film on its walls, and the fillings gas_pressure and helium_dose of the film types."""
# D(h) = alpha / h^3 (1 + h / l)^-1 = g z - mu, R = k_B / m_4. One fill of p V_l at T_l: m_1 = p V_l M / (R_gas T_l); 7
# mbar x 0.5 l at 293 K: 0.35 J / (8.314463 J/(mol K) x 293 K) = 1.43670e-4 mol x 4.002603 g/mol = 5.75054e-7 kg. All
# walls at the height of the sample, no gas: fills m_1 = rho A h, so h grows in proportion to the fills up to
# (alpha / (g z))^(1/3) = 31.27 nm (0.9e-24, 3 mm). With gas the fills that give a chosen h follow forwards from (3) of
# helium_cell. At 10 mK the vapour is down by exp(-L / (R T)) = exp(-720): 1e-313 Pa. Walls spread over 0 .. H above a
# pool of level L:
# int h dz = (3/2) (alpha / g)^(1/3) (H - L)^(2/3). Mean over deficits a .. b of the retarded law: int h dD = [h D + U],
# U = VanDerWaals.potential_energy.
import math

import numpy as np

from ...core.constants import K_B, TETRAHEDRON_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ParameterSpec, StudySpec,
                           SweepSpec)
from .selftests import _FLAT, _GRAVITY, _OUTLINE, _PHYSICS, _RHO, _film, _spec, _triangles

_ALPHA, _HEIGHT, _VOLUME, _AREA = 0.9e-24, 3e-3, 1e-3, 26.4
_FILL = 5.75054e-7                         # [kg] m_1 of the header
_SATURATED = (_ALPHA / (_GRAVITY * _HEIGHT)) ** (1.0 / 3.0)
_WARM = 1.0                                # [K] here the gas takes about a third of the helium
_ROUND_OFF = 1e-12
_SCALARS = ('helium_chemical_potential', 'gas_pressure', 'helium_in_films', 'helium_in_gas', 'helium_in_pool',
            'adsorbing_area', 'saturated_thickness')


def _thermal(temperature):
    """R T [J/kg]."""
    from .laws import HELIUM_4_MASS
    return K_B * temperature / HELIUM_4_MASS


def _fill() -> float:
    """m_1 [kg] with all digits."""
    return 700.0 * 0.5e-3 / _thermal(293.0)


def _gas(chemical_potential, temperature=_WARM) -> float:
    """[kg] of gas in the cell."""
    from .helium_data import vapour_pressure
    thermal = _thermal(temperature)
    return float(vapour_pressure(temperature)) * math.exp(chemical_potential / thermal) * _VOLUME / thermal


def _fills_for(thickness, temperature=_WARM) -> float:
    """Fills that give `thickness` [m] on a sample and walls at one height."""
    return (_RHO * _AREA * thickness + _gas(_potential(thickness), temperature)) / _fill()


def _potential(thickness) -> float:
    """mu [m^2/s^2] of a film on the sample."""
    return _GRAVITY * _HEIGHT - _ALPHA / thickness ** 3


def _dose(area=_AREA, **changes):
    from .helium_cell import HeliumDose
    source = {'area_from': 'cell_area', 'cell_area': area} if area is not None else {
        'area_from': 'measured_point', 'measured_fills': 10.0, 'measured_thickness': 1.5e-9}
    return HeliumDose(**{'fill_pressure': 700.0, 'fill_volume': 0.5e-3, 'fill_temperature': 293.0,
                         'cell_volume': _VOLUME, 'sample_height': _HEIGHT, **source, **changes})


def _state(dose, fills, temperature=0.0, length=None, alpha=_ALPHA):
    from .helium_cell import dose_state
    return dose_state(dose, fills, alpha, length, density=_RHO, temperature=temperature, gravity=_GRAVITY)


# ---- superfluid_film_cell (no runs)
def _check_cell(results_by_name):
    from .helium_cell import gas_deficit, mean_thickness
    from .laws import VanDerWaals
    checks = SubChecks()
    checks.add_relative('one_fill', _dose().mass(1.0), _FILL, 1e-5)

    # area from a measured point, cold: h in proportion to the fills; 10 mK as 0 K
    for name, temperature in (('zero', 0.0), ('10mK', 0.01)):
        point, later = (_state(_dose(None), fills, temperature) for fills in (10.0, 20.0))
        checks.add_relative(f'{name}_point', point.thickness, 1.5e-9, _ROUND_OFF)
        checks.add_relative(f'{name}_area', point.area, 10.0 * _FILL / (_RHO * 1.5e-9), 1e-5)
        checks.add_relative(f'{name}_twice', later.thickness, 3.0e-9, _ROUND_OFF)
        checks.add(f'{name}_no_gas', later.pool == 0.0 and later.gas < 1e-300 and later.pressure < 1e-300,
                   later.scalars())
    checks.add_relative('typed_area', _state(_dose(point.area), 20.0).thickness, later.thickness, _ROUND_OFF)

    # warm: gas counts, also at the measured point; close to saturation and one layer thin
    for name, thickness in (('warm', 3e-9), ('almost_saturated', _SATURATED * (1.0 - 1e-9)), ('thin', 0.4e-9)):
        state = _state(_dose(), _fills_for(thickness), _WARM)
        checks.add_relative(f'{name}_thickness', state.thickness, thickness, _ROUND_OFF)
        checks.add_relative(f'{name}_gas', state.gas, _gas(_potential(thickness)), _ROUND_OFF)
        checks.add_relative(f'{name}_sum', state.films + state.gas, _fills_for(thickness) * _fill(), _ROUND_OFF)
    checks.add_bound('gas_matters', _gas(_potential(3e-9)) / (_fills_for(3e-9) * _fill()), 0.3, at_least=True)
    measured = _dose(None, measured_fills=_fills_for(3e-9), measured_thickness=3e-9, measured_temperature=_WARM)
    checks.add_relative('measured_warm', _state(measured, 40.0).area, _AREA, _ROUND_OFF)

    # saturated: the rest fills the pool, whose level lowers the height
    state = _state(_dose(), 1000.0)
    checks.add_relative('saturated_thickness', state.thickness, 3.127e-8, 1e-3)
    checks.add_relative('saturated_reported', state.saturated_thickness, state.thickness, _ROUND_OFF)
    checks.add_relative('pool', state.pool, 1000.0 * _fill() - _RHO * _AREA * _SATURATED, _ROUND_OFF)
    checks.add('saturated_potential', state.chemical_potential == 0.0, state.chemical_potential)
    top, level = 0.1, 1e-3
    walls = _AREA * 1.5 * (_ALPHA / _GRAVITY) ** (1.0 / 3.0) * (top - level) ** (2.0 / 3.0) / top
    pool = _VOLUME * level / top
    state = _state(_dose(cell_height=top), _RHO * (walls + pool) / _fill())
    checks.add_relative('level', state.level, level, _ROUND_OFF)
    checks.add_relative('level_thickness', state.thickness, (_ALPHA / (_GRAVITY * (_HEIGHT - level))) ** (1.0 / 3.0),
                        _ROUND_OFF)
    checks.add_relative('level_films', state.films, _RHO * walls, _ROUND_OFF)

    # mean over the height of the walls: plain closed form as printed, retarded antiderivative, plain and thin limits
    span, plain = _GRAVITY * top, VanDerWaals(_ALPHA)
    for name, lowest in (('pool', 0.0), ('film', 0.4), ('near_pool', 1e-6)):
        closed = 1.5 * _ALPHA ** (1.0 / 3.0) * ((span + lowest) ** (2.0 / 3.0) - lowest ** (2.0 / 3.0)) / span
        checks.add_relative(f'mean_{name}', mean_thickness(plain, lowest, lowest + span), closed, _ROUND_OFF)
        checks.add_relative(f'mean_{name}_plain_limit', mean_thickness(VanDerWaals(_ALPHA, 1.0), lowest, lowest + span),
                            closed, 1e-6)
        law, total = VanDerWaals(_ALPHA, 23e-9), 0.0
        for sign, deficit in ((1.0, lowest + span), (-1.0, lowest)):
            if deficit > 0.0:                                                        # h D + U -> 0 at the pool
                h = float(law.equilibrium_thickness(deficit))
                total += sign * (h * deficit + float(law.potential_energy(h)))
        checks.add_relative(f'mean_{name}_retarded', mean_thickness(law, lowest, lowest + span), total / span, 1e-10)
    for name, law in (('plain', plain), ('retarded', VanDerWaals(_ALPHA, 23e-9))):      # error ~ (span / D)^2 / 20
        checks.add_relative(f'mean_thin_{name}', mean_thickness(law, 1e6, 1e6 + span),
                            float(law.equilibrium_thickness(1e6 + 0.5 * span)), 1e-11)
    spread = _state(_dose(cell_height=top), 50.0, length=23e-9)                 # below the saturated 4.75e-5 kg
    checks.add_relative('spread_sum', spread.films, 50.0 * _fill(), _ROUND_OFF)

    refused = {
        'no_fills': lambda: _state(_dose(), 0.0), 'below_a_layer': lambda: _state(_dose(), 1.0),
        'measured_all_gas': lambda: _state(_dose(None), 40.0, _WARM),
        'measured_saturated': lambda: _state(_dose(None, measured_thickness=32e-9), 40.0),
        'submerged': lambda: _state(_dose(cell_height=top), 1e4), 'overfull': lambda: _state(_dose(), 1e6),
        'several_coefficients': lambda: _state(_dose(), 40.0, alpha=None),
        'above_the_cell': lambda: _dose(cell_height=1e-3), 'negative': lambda: _dose(fill_volume=-1.0),
        'saturated_gas': lambda: gas_deficit(20.0, _WARM), 'no_vapour': lambda: gas_deficit(1e-20, 0.01)}
    for name, call in refused.items():
        checks.add_raises(name, call)
    return checks.result()


# ---- superfluid_film_dose: a 10 mm wall (1D, up = x) under each filling against the equivalent older one; fills swept
# on triangles; an outline and a slab of 0.5 um: their own height is negligible.
_WALL, _FILM = 10e-3, 4e-9                 # [m] of film at the origin of the drawing
_SWEEP = (10.0, 20.0, 1000.0)              # 1.5 nm, 3 nm, saturated
_SIDE = 1e-6
_CELL = {'gravity': _GRAVITY, 'surface_tension': False, 'filling': 'helium_dose'}
_TYPED_AREA = {**_CELL, 'area_from': 'cell_area', 'cell_area': _AREA}


def _wall_spec(**settings):
    return _spec('helium given to a cell', DomainSpec(size_x=_WALL, size_y=None),
                 MeshSpec(mode='uniform', dx=0.1 * _WALL), _FLAT,
                 {'up_direction': 'x', 'temperature': _WARM, 'gravity': _GRAVITY, 'surface_tension': False, **settings},
                 [_film('all', alpha_vdw=_ALPHA), FeatureSpec('along', 'film_profile')],
                 StudySpec(type=STATIONARY_STUDY))


def _with_scalars(spec, *names):
    spec.derived_values = [DerivedValueSpec(name, f'{_PHYSICS}_{name}') for name in ('mean_thickness', *names)]
    return spec


def _dose_specs():
    from .helium_data import vapour_pressure
    study, coating = StudySpec(type=STATIONARY_STUDY), _film('body', alpha_vdw=_ALPHA)
    drop = _ALPHA / _FILM ** 3 / _thermal(_WARM)                       # -mu_0 / (R T) of the film at the origin
    square, half = DomainSpec(size_x=_SIDE, size_y=_SIDE), 0.5 * _SIDE
    specs = {
        'ratio': _wall_spec(filling='pressure_ratio', pressure_ratio=0.9),
        'gas': _with_scalars(_wall_spec(filling='gas_pressure', gas_pressure=0.9 * float(vapour_pressure(_WARM))),
                             'helium_chemical_potential', 'gas_pressure'),
        'bath': _wall_spec(filling='reservoir_height', reservoir_height=_HEIGHT),
        'full': _with_scalars(_wall_spec(**{**_TYPED_AREA, 'fills': 1000.0}), *_SCALARS),
        'dose_ratio': _wall_spec(filling='pressure_ratio', pressure_ratio=math.exp(-drop)),
        'dose': _with_scalars(_wall_spec(**{**_TYPED_AREA, 'fills': _fills_for(_FILM)}), *_SCALARS),
        'sweep': _with_scalars(_spec('fills', square, _triangles(0.5 * _SIDE), _FLAT,
                                     {**_CELL, 'fills': 'n_fills', 'temperature': 0.01},
                                     [_film('all', alpha_vdw=_ALPHA)],
                                     StudySpec(type=STATIONARY_STUDY, sweep=SweepSpec('n_fills', list(_SWEEP)))),
                               *_SCALARS),
        'outline': _with_scalars(_spec(
            'dose on a post', square, _triangles(0.25 * _SIDE), _OUTLINE, {**_CELL, 'temperature': 0.01},
            [coating], study, [GeometrySpec('body', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': half, 'y1': half})]),
            *_SCALARS),
        'solid': _with_scalars(_spec(
            'dose on a slab', DomainSpec(size_x=_SIDE, size_y=_SIDE, size_z=_SIDE),
            MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=0.5 * _SIDE, mesher='builtin'),
            'superfluid_film_3d', {**_CELL, 'temperature': 0.01}, [coating], study,
            [GeometrySpec('body', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _SIDE, 'y1': _SIDE, 'z1': half})]),
            *_SCALARS)}
    specs['sweep'].parameters = [ParameterSpec('n_fills', _SWEEP[0])]
    return specs


def _planar_film(coefficients, dose, fills, side=_SIDE):
    """A film on a square in halves of the given coefficients, solved at 0 K."""
    from ...fem.domain import TriangleDomain
    from ...fem.selftests_harmonic import _rectangle_mesh
    from .solver import ALPHA_ARRAY, HELIUM_DOSE, Filling, HeliumState
    from .solver_flat import PlanarFilmPhysics
    mesh = _rectangle_mesh(np.linspace(0.0, side, 5), np.linspace(0.0, side, 3))
    domain = TriangleDomain(mesh, backend='cpu')
    domain.materials.add_property(ALPHA_ARRAY)
    film = PlanarFilmPhysics(domain, gravity=_GRAVITY, filling=Filling(HELIUM_DOSE, fills, dose),
                             helium=HeliumState(0.0, _RHO, 0.0, lambda local: np.ones(np.shape(local))))
    left = mesh.points[mesh.triangles].mean(axis=1)[:, 0] < 0.5 * side
    for name, mask, alpha in zip(('left', 'right'), (left, ~left), coefficients):
        film.add_region(name, mask, alpha)
    film.finalize()
    film.step()
    return film


def _check_dose(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()

    def profile(name):
        series = results_by_name[name].result(_PHYSICS, 'along')['series']
        return np.asarray(series['thickness']), np.asarray(series['x'])

    def derived(name):
        return {key: float(value) for key, value in results_by_name[name].summary()['derived'].items()}
    for name, twin in (('gas', 'ratio'), ('full', 'bath'), ('dose', 'dose_ratio')):
        difference = np.abs(profile(name)[0] / profile(twin)[0] - 1.0).max()
        checks.add_error(f'{name}_as_{twin}', float(difference), _ROUND_OFF)
    thickness, x = profile('dose')
    expected = np.cbrt(_ALPHA / (_ALPHA / _FILM ** 3 + _GRAVITY * x))
    checks.add_error('dose_wall', float(np.abs(thickness / expected - 1.0).max()), 1e-5)
    gas = derived('gas')
    checks.add_relative('gas_potential', gas['helium_chemical_potential'], _thermal(_WARM) * math.log(0.9), _ROUND_OFF)
    dose = derived('dose')
    for name, expected in (('helium_chemical_potential', _potential(_FILM)), ('helium_in_films', _RHO * _AREA * _FILM),
                           ('helium_in_gas', _gas(_potential(_FILM))), ('adsorbing_area', _AREA),
                           ('saturated_thickness', _SATURATED)):
        checks.add_relative(f'dose_{name}', dose[name], expected, _ROUND_OFF)
    checks.add_relative('full_sum', sum(derived('full')[f'helium_in_{place}'] for place in ('films', 'gas', 'pool')),
                        1000.0 * _fill(), _ROUND_OFF)

    sweep = results_by_name['sweep'].summary()['sweep']
    table = {name: np.array(values, dtype=np.float64) for name, values in sweep['derived'].items()}
    area = 10.0 * _fill() / (_RHO * 1.5e-9)
    films = np.array([1.5e-9, 3.0e-9, _SATURATED])
    for name, expected in (('mean_thickness', films), ('helium_in_films', _RHO * area * films),
                           ('adsorbing_area', np.full(3, area)),
                           ('helium_chemical_potential', np.array([_potential(1.5e-9), _potential(3.0e-9), 0.0]))):
        checks.add_error(f'sweep_{name}', float(np.abs(table[name] - expected).max() / np.abs(expected).max()), 1e-9)
    pool = 1000.0 * _fill() - _RHO * area * _SATURATED
    checks.add_error('sweep_pool', float(np.abs(table['helium_in_pool'] / pool - [0.0, 0.0, 1.0]).max()), 1e-9)
    for name in ('outline', 'solid'):                                  # 20 fills; heights up to 0.5 um: 1e-8 of h
        checks.add_relative(f'{name}_thickness', derived(name)['mean_thickness'], 3.0e-9, 1e-6)

    # solver: a drawing that holds much of the dose, several coefficients, what a snapshot brings back
    small = _planar_film((_ALPHA, _ALPHA), _dose(cell_area=20.0 * _SIDE ** 2), 4e-11)      # 7.9 nm on 20 squares
    warned = list(small.runtime_warnings)
    checks.add('test_body_warns', any('small beside' in text for text in warned), warned)
    several = _planar_film((_ALPHA, 8.0 * _ALPHA), _dose(cell_alpha=_ALPHA), 20.0)
    checks.add('test_body_quiet', not any('small beside' in text for text in several.runtime_warnings))
    checks.add_relative('several_potential', several.scalars()['helium_chemical_potential'],
                        _potential(20.0 * _fill() / (_RHO * _AREA)), _ROUND_OFF)
    checks.add_raises('several_refused', lambda: _planar_film((_ALPHA, 2.0 * _ALPHA), _dose(), 20.0))
    small.restore_solution(several.solution_state())
    checks.add('restored', small.scalars()['adsorbing_area'] == _AREA)

    def errors(**settings):
        issues = validate(_wall_spec(**settings))
        return ' | '.join(issue.message for issue in issues if issue.level == 'error')
    for name, text, settings in (
            ('no_fills', 'fills must be > 0', {**_TYPED_AREA, 'fills': 0.0}),
            ('no_gravity', 'gravity > 0', {**_TYPED_AREA, 'gravity': 0.0}),
            ('submerged', 'submerged', {**_TYPED_AREA, 'fills': 1e4, 'cell_height': 0.1}),
            ('measured_saturated', 'saturated film', {**_CELL, 'measured_thickness': 32e-9, 'temperature': 0.5}),
            ('gas_saturated', 'must lie below', {'filling': 'gas_pressure', 'gas_pressure': 20.0}),
            ('gas_cold', 'helium_dose', {'filling': 'gas_pressure', 'gas_pressure': 1e-3, 'temperature': 0.01})):
        found = errors(**settings)
        checks.add(f'invalid_{name}', text in found, found)
    return checks.result()


# ---- superfluid_film_dose_sweeps: what an experiment turns, swept through a model (1D, a horizontal strip): the temperature
# of a cell whose area was measured cold, of a gas at one pressure, and that pressure
_WARMING, _PRESSURES, _LATER = (0.01, _WARM), (0.9, 0.97), 3e-9       # [K], p / p_sat, [m] of film when warm


def _swept_strip(name, values, **settings):
    spec = _with_scalars(_wall_spec(**{'up_direction': 'out_of_plane', name: 'swept', **settings}))
    spec.parameters, spec.study.sweep = [ParameterSpec('swept', values[0])], SweepSpec('swept', list(values))
    return spec


def _sweep_specs():
    from .helium_data import vapour_pressure
    saturated = float(vapour_pressure(_WARM))
    area = 10.0 * _fill() / (_RHO * 1.5e-9)
    dose = {**_CELL, 'measured_temperature': _WARMING[0],
            'fills': (_RHO * area * _LATER + _gas(_potential(_LATER))) / _fill()}
    return {'cell_warmed': _swept_strip('temperature', _WARMING, **dose),
            'gas_warmed': _swept_strip('temperature', (_WARM, 1.02 * _WARM), filling='gas_pressure',
                                       gas_pressure=0.95 * saturated),
            'gas_added': _swept_strip('gas_pressure', [share * saturated for share in _PRESSURES], filling='gas_pressure')}


def _check_sweeps(results_by_name):
    from .helium_data import vapour_pressure
    checks = SubChecks()
    sweeps = {name: results.summary()['sweep'] for name, results in results_by_name.items()}
    saturated, warmer = (float(vapour_pressure(temperature)) for temperature in (_WARM, 1.02 * _WARM))

    def film(ratio, temperature):
        return np.cbrt(_ALPHA / (-_thermal(temperature) * math.log(ratio)))
    cold = _LATER + _gas(_potential(_LATER)) * 1.5e-9 / (10.0 * _fill())          # the gas joins the films
    for name, expected in (('cell_warmed', [cold, _LATER]),
                           ('gas_warmed', [film(0.95, _WARM), film(0.95 * saturated / warmer, 1.02 * _WARM)]),
                           ('gas_added', [film(share, _WARM) for share in _PRESSURES])):
        found = np.array(sweeps[name]['derived']['mean_thickness'], dtype=np.float64)
        checks.add_error(name, float(np.abs(found / expected - 1.0).max()), 1e-9, value=found.tolist())
    return checks.result()


CELL_CASES = (
    SelfTestCase(
        'superfluid_film_cell', 'Superfluid film: helium of a cell in films, gas and pool',
        'Fills of 7 mbar x 0.5 l: 5.7505e-7 kg each; the area from a measured point returns that point, at 0 K and 10 '
        'mK h in proportion to the fills; at 1 K, with a third of the helium as gas, almost saturated and one layer '
        'thin the chosen thickness to 1e-12; the pool, its level and the walls above it; the mean film over the height '
        'against its closed forms, plain and retarded; refusals.',
        no_runs, _check_cell),
    SelfTestCase(
        'superfluid_film_dose', 'Superfluid film: gas pressure and fills of gas as fillings',
        'A 10 mm wall under gas_pressure, a saturated and an unsaturated dose against the equivalent pressure_ratio '
        'and reservoir_height (1e-12); fills swept over saturation on triangles with every amount as a derived value; a '
        'dose on an outline and on a slab; warning and refusals.',
        _dose_specs, _check_dose),
    SelfTestCase(
        'superfluid_film_dose_sweeps', 'Superfluid film: sweeps of temperature and gas pressure',
        'A strip in a cell of measured area warmed to 1 K, where a third of the helium becomes gas, a gas of one pressure '
        'warmed by 2 %, and two gas pressures: films against alpha / h^3 = (R T) ln(p_sat / p) and the balance of the cell.',
        _sweep_specs, _check_sweeps),
)
