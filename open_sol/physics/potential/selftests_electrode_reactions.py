"""Analytic self-tests of the electrode_reaction feature of electric_currents (definition_electrode_reactions.py,
electrode_reactions.py) on a handful of elements. A straight cell of length L between two electrodes with different
kinetics: V is linear in x (in every element space) and the current density i solves the scalar equation
    V_a - V_c = (E_a + eta_a(i)) - (E_c + eta_c(-i)) + i L / sigma,
eta = s + R_f i with the activation overpotential s of the kinetics inverted here by bisection; at overpotentials of a
few mV, of 62 thermal voltages R T / F, and with the total current given (then V_a is the result). An axisymmetric rod
electrode of radius a (an object) in an electrolyte that ends at r = b at 0 V: the ohmic term is i a ln(b / a) / sigma
(ln r is not in the element space). An electrode under an edge has no closed form: the currents must add up to zero, the
electric power must be the Joule loss plus the activation losses (discrete identities), the iteration must converge at
high overpotential, and at a large Wagner number the current must become even. Specs built fresh, cpu backend;
registered by definition."""
import math

from ...core.constants import FARADAY, GAS_CONSTANT, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

_PHYSICS = 'electric_currents'
_FEATURE = 'electrode_reaction'
_TEMPERATURE = 298.15               # K
_RATE = FARADAY / (GAS_CONSTANT * _TEMPERATURE)   # F / (R T) [1/V]
# V in the element space: the reported current is off the law by the square of the default tolerance 1e-6, the rest is
# the host solve
_EXACT = 1e-8
_BALANCE = 1e-9                     # sum of the electrode currents over the largest (linearised: round-off)
_MOST_ROUNDS = 40                   # per solve: the point rounds of the default limit (100) end at 50

# ---- the straight cell ----
_LENGTH, _WIDTH = 1e-2, 5e-3        # m
_CELL_ELEMENT = 5e-3                # m
_SIGMA = 10.0                       # S/m


def _kinetics(kinetics='butler_volmer', i0=1.0, alpha_a=0.5, alpha_c=0.5, limit=0.0, film=0.0, branch='anodic') -> dict:
    return {'kinetics': kinetics, 'tafel_branch': branch, 'exchange_current_density': i0, 'alpha_a': alpha_a,
            'alpha_c': alpha_c, 'temperature': _TEMPERATURE, 'limiting_current_density': limit, 'film_resistance': film}


# run -> (mesh, discretization, V_a, (E_a, anode kinetics), (E_c, cathode kinetics)); the cathode at 0 V
_CELLS = {
    # about 10 mV on each electrode
    'low_linear_elements': ('triangles', 'linear', 0.65, (0.4, _kinetics(i0=20.0, alpha_a=1.5)),
                            (-0.2, _kinetics('linear', i0=30.0))),
    # anode: s = 1.6 V = 62 R T / F; cathode with a limiting current and a film
    'high_linear_elements': ('triangles', 'linear', 4.0, (0.4, _kinetics(i0=1e-24, alpha_a=1.0, alpha_c=1.0)),
                             (-0.2, _kinetics(i0=1e-3, limit=1500.0, film=1e-4))),
    'high_quadratic_elements': ('triangles', 'quadratic', 4.0, (0.4, _kinetics(i0=1e-24, alpha_a=1.0, alpha_c=1.0)),
                                (-0.2, _kinetics(i0=1e-3, limit=1500.0, film=1e-4))),
    'high_tetrahedra': ('tetrahedra', 'linear', 4.0, (0.4, _kinetics('tafel', i0=1e-24, alpha_a=1.0)),
                        (-0.2, _kinetics('tafel', i0=1e-3, branch='cathodic', film=1e-4))),
    'tetrahedra_quadratic': ('tetrahedra', 'quadratic', 1.5, (0.4, _kinetics(i0=1e-3)), (-0.2, _kinetics(i0=5.0))),
}
_GIVEN_DENSITY = 400.0              # A/m^2 of the run with a given total current ...
_GIVEN = ((0.4, _kinetics(i0=1e-6, alpha_a=1.5)), (-0.2, _kinetics(i0=1e-3)))
_GIVEN_RUN = 'given_current'        # ... half a cell under a symmetry plane: the current of the whole one


def _bisect(residual, low, high) -> float:
    """The root of a rising function in [low, high]."""
    for _ in range(90):
        middle = 0.5 * (low + high)
        if residual(middle) < 0.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _overpotential(law, current) -> float:
    """eta [V] at the current density `current`: the kinetics inverted by bisection."""
    def density(state):
        rise, fall = math.exp(law['alpha_a'] * _RATE * state), math.exp(-law['alpha_c'] * _RATE * state)
        if law['kinetics'] == 'linear':
            return law['exchange_current_density'] * (law['alpha_a'] + law['alpha_c']) * _RATE * state
        if law['kinetics'] == 'tafel':
            return law['exchange_current_density'] * (rise if law['tafel_branch'] == 'anodic' else -fall)
        return law['exchange_current_density'] * (rise - fall)

    limit = law['limiting_current_density']
    wanted = current / (1.0 - abs(current) / limit) if limit > 0.0 else current
    return (_bisect(lambda state: density(state) - wanted, -5.0, 5.0)
            + law['film_resistance'] * current)


def _cell_voltage(current, anode, cathode, resistance) -> float:
    """V_a - V_c of the module docstring at i = `current` (resistance: V per A/m^2)."""
    return ((anode[0] + _overpotential(anode[1], current)) - (cathode[0] + _overpotential(cathode[1], -current))
            + current * resistance)


def _cell_current(voltage, anode, cathode, resistance) -> float:
    """i > 0 of the cell voltage (below the current whose ohmic drop alone takes the whole voltage)."""
    highest = (voltage - anode[0] + cathode[0]) / resistance
    limits = [side[1]['limiting_current_density'] for side in (anode, cathode)]
    highest = min([highest, *(limit * (1.0 - 1e-9) for limit in limits if limit > 0.0)])
    return _bisect(lambda current: _cell_voltage(current, anode, cathode, resistance) - voltage, 1e-9 * highest,
                   highest)


def _reaction(name, face, equilibrium_potential, law, **drive) -> FeatureSpec:
    return FeatureSpec(name, _FEATURE, [face], {'equilibrium_potential': equilibrium_potential, **law, **drive})


def _model(title, size, features, discretization, mesh, objects=(), derived=(), sigma=_SIGMA, **settings) -> ModelSpec:
    domain = DomainSpec(**dict(zip(('size_x', 'size_y', 'size_z'), size)))
    return ModelSpec(
        title=f'Self-test: {title}', domain=domain, geometry=list(objects),
        materials=[MaterialSpec('electrolyte', properties={'sigma_dc': sigma}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'electric_currents', settings={'discretization': discretization, **settings},
                             features=list(features))],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=list(derived))


def _mesh(kind, size) -> MeshSpec:
    if kind == 'tetrahedra':
        return MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=size, mesher='builtin')
    return MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=size)


def _cell_specs() -> dict:
    specs = {}
    for run, (kind, order, voltage, anode, cathode) in _CELLS.items():
        size = (_LENGTH, _WIDTH, _WIDTH) if kind == 'tetrahedra' else (_LENGTH, _WIDTH)
        specs[run] = _model(
            f'electrolytic cell between two electrode reactions ({run})', size,
            [_reaction('anode', 'x_lo', *anode, voltage=voltage), _reaction('cathode', 'x_hi', *cathode, voltage=0.0)],
            order, _mesh(kind, _CELL_ELEMENT))
    anode, cathode = _GIVEN
    specs[_GIVEN_RUN] = _model(
        'electrolytic cell with a given total current, half under a symmetry plane', (_LENGTH, _WIDTH),
        [_reaction('anode', 'x_lo', *anode, drive='current', current=_GIVEN_DENSITY * 2.0 * _WIDTH),
         _reaction('cathode', 'x_hi', *cathode, voltage=0.0), FeatureSpec('mirror', 'symmetry', ['y_lo'], {})],
        'linear', _mesh('triangles', _CELL_ELEMENT))
    return specs


def _check_rounds(checks, run, results) -> None:
    counters = results.summary()['solvers'][_PHYSICS]['counters']
    rounds = {name: int(counters[f'nonlinear_{name}']) for name in ('runs', 'iterations', 'unconverged')}
    checks.add(f'{run}_converged', rounds['runs'] >= 1 and rounds['unconverged'] == 0
               and rounds['iterations'] <= _MOST_ROUNDS * rounds['runs'], rounds)


def _check_cells(results_by_name):
    """i, both overpotentials and the current balance of every cell; V_a of the given current."""
    resistance = _LENGTH / float32_value(_SIGMA)
    checks = SubChecks()
    for run, results in results_by_name.items():
        anode_result, cathode_result = (results.result(_PHYSICS, name) for name in ('anode', 'cathode'))
        if run == _GIVEN_RUN:
            anode, cathode = _GIVEN
            current, area = _GIVEN_DENSITY, 2.0 * _WIDTH
            checks.add_relative(f'{run}_voltage', anode_result['voltage'],
                                _cell_voltage(current, anode, cathode, resistance), _EXACT)
        else:
            kind, _, voltage, anode, cathode = _CELLS[run]
            current = _cell_current(voltage, anode, cathode, resistance)
            area = _WIDTH ** 2 if kind == 'tetrahedra' else _WIDTH
        checks.add_relative(f'{run}_current', anode_result['current'], current * area, _EXACT)
        checks.add_relative(f'{run}_largest_density', cathode_result['max_current_density'], current, _EXACT)
        checks.add_relative(f'{run}_anode_overpotential', anode_result['overpotential'],
                            _overpotential(anode[1], current), _EXACT)
        checks.add_relative(f'{run}_cathode_overpotential', cathode_result['overpotential'],
                            _overpotential(cathode[1], -current), _EXACT)
        checks.add_error(f'{run}_balance', abs(float(anode_result['current']) + float(cathode_result['current']))
                         / (current * area), _BALANCE)
        _check_rounds(checks, run, results)
    return checks.result()


# ---- the rod electrode in an annulus of electrolyte ----
_ROD_RADIUS, _OUTER_RADIUS, _HEIGHT = 1e-2, 2e-2, 2.5e-3   # m
_ANNULUS_ELEMENT = 2.5e-3           # m: 4 quadratic elements across, energy error of ln r (h / r)^4 / 200 ~ 2e-5
_ROD = (0.4, _kinetics(i0=1e-3, alpha_a=1.0))
_ROD_VOLTAGE = 2.0                  # V, r = b at 0 V
_ANNULUS_TOLERANCE = 1e-4


def _annulus_specs() -> dict:
    return {'rod': _model(
        'rod electrode in an annulus of electrolyte (axisymmetric)', (_OUTER_RADIUS, _HEIGHT),
        [_reaction('rod', 'metal', *_ROD, voltage=_ROD_VOLTAGE),
         FeatureSpec('outer', 'voltage', ['x_hi'], {'voltage': 0.0})],
        'quadratic', _mesh('triangles', _ANNULUS_ELEMENT), geometry='axisymmetric', objects=[GeometrySpec(
            'metal', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _ROD_RADIUS, 'y1': _HEIGHT})])}


def _check_annulus(results_by_name):
    """i on the rod against the scalar equation with i a ln(b / a) / sigma; the current of the outer face."""
    results = results_by_name['rod']
    resistance = _ROD_RADIUS * math.log(_OUTER_RADIUS / _ROD_RADIUS) / float32_value(_SIGMA)
    voltage = _ROD_VOLTAGE - _ROD[0]
    current = _bisect(lambda density: _overpotential(_ROD[1], density) + density * resistance - voltage,
                      1e-9 * voltage / resistance, voltage / resistance)
    total = current * 2.0 * math.pi * _ROD_RADIUS * _HEIGHT
    rod, outer = results.result(_PHYSICS, 'rod'), results.result(_PHYSICS, 'outer')
    checks = SubChecks()
    checks.add_relative('current', rod['current'], total, _ANNULUS_TOLERANCE)
    checks.add_error('balance', abs(float(rod['current']) + float(outer['current'])) / total, _BALANCE)
    _check_rounds(checks, 'rod', results)
    return checks.result()


# ---- a plate electrode with an edge ----
_BATH = 1e-2                        # m: square bath, counter electrode on y_hi
_PLATE = {'x0': 0.0, 'y0': 0.0, 'x1': 5e-3, 'y1': 2.5e-3}   # a solid plate in its corner
_EDGE_ELEMENT = 1.25e-3             # m
_COUNTER = (0.4, _kinetics(i0=1e-6, alpha_a=1.0))
_FAST = _kinetics(i0=10.0)          # drawn 500 A/m^2: the ohmic drop of the bath decides
_PLATING_CURRENT = -3.75            # A/m on 7.5 mm of plate surface
_EVEN_SIGMA = 1e4                   # S/m: Wagner number sigma (R T / (alpha F)) / (L i) ~ 100 ...
_EVEN_RATIO = 1.02                  # ... largest over mean current density
_POWER_TOLERANCE = 1e-6             # q_joule is float32 per element


def _edge_specs() -> dict:
    plate = GeometrySpec('plate', 'rectangle', dict(_PLATE))
    joule = DerivedValueSpec('joule', 'q_joule', [], 'integral')
    specs = {}
    for run, order, law, sigma in (('edge_linear', 'linear', _FAST, _SIGMA),
                                   ('edge_quadratic', 'quadratic', _FAST, _SIGMA),
                                   ('even', 'linear', _kinetics(i0=1e-3), _EVEN_SIGMA)):
        specs[run] = _model(
            f'plate electrode with an edge ({run})', (_BATH, _BATH),
            [_reaction('plate_surface', 'plate', 0.34, law, drive='current', current=_PLATING_CURRENT),
             _reaction('counter', 'y_hi', *_COUNTER, voltage=2.0)],
            order, _mesh('triangles', _EDGE_ELEMENT), objects=[plate], derived=[joule], sigma=sigma)
    return specs


def _check_edge(results_by_name):
    """Prescribed current, balance, sum I (V_m - E_eq) = Joule loss + activation losses, the evenness of i."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        plate, counter = results.result(_PHYSICS, 'plate_surface'), results.result(_PHYSICS, 'counter')
        size = abs(_PLATING_CURRENT)
        checks.add_relative(f'{run}_given_current', plate['current'], _PLATING_CURRENT, _BALANCE)
        checks.add_error(f'{run}_balance', abs(float(plate['current']) + float(counter['current'])) / size, _BALANCE)
        fed = (float(plate['current']) * (float(plate['voltage']) - 0.34)
               + float(counter['current']) * (float(counter['voltage']) - _COUNTER[0]))
        spent = (float(results.summary()['derived']['joule']) + float(plate['activation_loss'])
                 + float(counter['activation_loss']))
        checks.add_relative(f'{run}_power', spent, fed, _POWER_TOLERANCE)
        ratio = float(plate['max_current_density']) / abs(float(plate['mean_current_density']))
        if run == 'even':
            checks.add_bound('even_ratio', ratio, _EVEN_RATIO)
        else:
            checks.add_bound(f'{run}_concentration', ratio, 1.2, at_least=True)
        _check_rounds(checks, run, results)
    return checks.result()


ELECTRODE_REACTION_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_electrode_reaction_cell',
        label='Electric currents: electrolytic cell between two electrode reactions',
        description=(f'electrode_reaction on both ends of a {_LENGTH * 1e3:g} mm electrolyte ({_SIGMA:g} S/m): '
                     'Butler-Volmer, Tafel and linear kinetics, a limiting current density and a film resistance, on '
                     'triangles and tetrahedra (linear and quadratic), at overpotentials of about 10 mV and up to 62 '
                     'thermal voltages R T / F, and with a given total current on half a cell under a symmetry plane. '
                     'The current density (or the electrode voltage) against the scalar equation V_a - V_c = E_a - E_c '
                     f'+ eta_a(i) - eta_c(-i) + i L / sigma, exact to {_EXACT:g} (V lies in the element space); the '
                     f'currents add up to zero within {_BALANCE:g}; at most {_MOST_ROUNDS} rounds per solve.'),
        specs=_cell_specs, check=_check_cells),
    SelfTestCase(
        name='currents_electrode_reaction_annulus',
        label='Electric currents: rod electrode with a reaction in an annulus of electrolyte',
        description=('Axisymmetric triangles (quadratic): a solid rod (an object: its elements leave the solve) of '
                     f'radius a = {_ROD_RADIUS * 1e3:g} mm at {_ROD_VOLTAGE:g} V with Butler-Volmer kinetics in an '
                     f'electrolyte that ends at r = b = {_OUTER_RADIUS * 1e3:g} mm at 0 V: V - E_eq = eta(i) + i a '
                     f'ln(b / a) / sigma within {_ANNULUS_TOLERANCE:g} (4 elements across for ln r), and the current '
                     f'of the outer face within {_BALANCE:g}.'),
        specs=_annulus_specs, check=_check_annulus),
    SelfTestCase(
        name='currents_electrode_reaction_edge',
        label='Electric currents: plating current at the edge of a plate electrode',
        description=('A solid plate in the corner of a square bath takes a given total current from a counter '
                     'electrode with a voltage, both with Butler-Volmer kinetics (linear and quadratic triangles). No '
                     'closed form: the given current is met and the currents add up to zero, sum I (V_m - E_eq) equals '
                     f'the Joule loss plus the activation losses within {_POWER_TOLERANCE:g} (a discrete identity), '
                     'the current concentrates at the edge with fast kinetics, and with slow kinetics in a well '
                     f'conducting electrolyte the largest current density stays below {_EVEN_RATIO:g} of the mean.'),
        specs=_edge_specs, check=_check_edge),
)
