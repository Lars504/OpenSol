"""Self-tests of superfluid films at finite wave heights: small waves in time, energy and volume, a simple wave, a solitary
wave, the frequency shift of a strip against its closed form and against runs in time, and of a disk in two film types."""
# d film at rest, f = 3 alpha / d^4, r = rho_s / rho, xi = sqrt(sigma / (rho f)), c^2 = r d f.
# Simple wave (sigma = 0, r = 1): c(h) = sqrt(3 alpha / h^3), v = (2/3)(c - c(h)); a height h travels at lambda = v + c(h) =
#   (2 c + c(h)) / 3, d lambda / dh = -c / (2 d): crests lag, h(x, t) = h0(x - lambda(h) t) until the rear breaks.
# Solitary wave of height A d, u = (h - d) / d, speed V: mass gives v = (V / r)(1 - d / h), Bernoulli
#   xi^2 u'^2 = u^2 (A - u) / (3 (1 + A)(1 + u)^2),   V^2 = c^2 (1 + 2 A / 3) / (1 + A):   a crest slower than sound. With
#   s = sqrt(1 - u / A): |x| = xi sqrt(3 (1 + A)) [2 artanh(s) / sqrt(A) + 2 sqrt(A) s], phi = (V / r) xi sqrt(3 (1 + A)) 2
#   sqrt(A) s sign(x). Tail: exp(-kappa x) with V^2 = c^2 (1 - xi^2 kappa^2), the dispersion relation.
# Shift of a strip: mode_nonlinearity.strip_shift. It needs surface tension of some weight (s = sigma k^2 / (rho f) of 0.1 to
#   1): long waves have the exact resonance omega(2 k) = 2 omega(k) and no shift at all.
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import HBAR
from ...model.schema import EIGENFREQUENCY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, StudySpec
from .selftests import (_ALPHA, _FLAT, _FRACTION, _OUTLINE, _PHYSICS, _RHO, _SIGMA, _THICKNESS, _column, _film, _omega,
                        _spec, _triangles)

_FORCE = 3.0 * _ALPHA / _THICKNESS ** 4                     # f
_HEALING = math.sqrt(_SIGMA / (_RHO * _FORCE))              # xi


# ---- superfluid_film_time: a tiny standing wave (1D), a driven damped one of finite height (1D), one on a disk
_SMALL_LENGTH, _SMALL_HEIGHT, _SMALL_STEPS, _SMALL_PERIODS = 1e-6, 1e-13, 40, 5
_PUSH_LENGTH, _PUSH, _PUSH_CYCLES = 10e-6, 5.0, 5
_DISK, _DISK_HEIGHT = 0.4e-6, 0.05 * _THICKNESS
# a warm end: theta = A cos k x exp(-((t - 4 W) / W)^2), run up to its peak. The film follows as an oscillator far below its
#   frequency omega: eta = s A / (f + sigma k^2 / rho) x sum over n of (2 n)! / n! (omega W)^(-2 n); A small: linear
_WARM, _WARM_WIDTH, _WARM_STEPS = 1e-5, 2, 30                # [K], W and steps per period of the strip 'small'


def _period(wavenumber) -> float:
    return 2.0 * math.pi / float(_omega(wavenumber))


def _run(duration) -> StudySpec:
    return StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration, 'n_snapshots': 2})


def _time_specs():
    small, push = _period(math.pi / _SMALL_LENGTH), _period(math.pi / _PUSH_LENGTH)
    turn = _period(3.8317059702 / _DISK)
    energy = FeatureSpec('energy', 'energy_history')
    warmth = {'temperature_change': f'{_WARM!r} * cos({math.pi / _SMALL_LENGTH!r} * x)', 'signal': 'gaussian_pulse',
              'width': _WARM_WIDTH * small, 'delay': 4 * _WARM_WIDTH * small}
    pressure = {'pressure': f'{_PUSH!r} * cos({math.pi / _PUSH_LENGTH!r} * x)', 'signal': 'tone_burst',
                'frequency': 1.0 / push, 'cycles': _PUSH_CYCLES}
    return {
        'small': _spec('small wave in time', DomainSpec(size_x=_SMALL_LENGTH, size_y=None),
                       MeshSpec(mode='uniform', dx=_SMALL_LENGTH / 40), _FLAT, {'time_step': small / _SMALL_STEPS},
                       [_film('all'), FeatureSpec('start', 'initial_mode', [], {'amplitude': _SMALL_HEIGHT}),
                        FeatureSpec('height', 'thickness_history', ['end'])],
                       _run(_SMALL_PERIODS * small), [GeometrySpec('end', 'point', {'x': 0.0, 'y': 0.0})]),
        'warm': _spec('warm end of a strip in time', DomainSpec(size_x=_SMALL_LENGTH, size_y=None),
                      MeshSpec(mode='uniform', dx=_SMALL_LENGTH / 20), _FLAT, {'time_step': small / _WARM_STEPS},
                      [_film('all'), FeatureSpec('heat', 'heat_signal', ['all'], warmth), energy,
                       FeatureSpec('height', 'thickness_history', ['end'])],
                      _run(4 * _WARM_WIDTH * small), [GeometrySpec('end', 'point', {'x': 0.0, 'y': 0.0})]),
        'driven': _spec('driven damped wave in time', DomainSpec(size_x=_PUSH_LENGTH, size_y=None),
                        MeshSpec(mode='uniform', dx=_PUSH_LENGTH / 40), _FLAT, {'time_step': push / 80},
                        [_film('all'), FeatureSpec('push', 'pressure_signal', ['all'], pressure),
                         FeatureSpec('friction', 'linear_damping', [], {'rate': 2.0 * math.pi / push / 50.0}), energy,
                         FeatureSpec('height', 'thickness_history', ['end']),
                         FeatureSpec('along', 'profile_history', [], {'count': 3})],
                        _run((_PUSH_CYCLES + 3) * push), [GeometrySpec('end', 'point', {'x': 0.0, 'y': 0.0})]),
        'disk': _spec('wave on a disk in time', DomainSpec(size_x=2.2 * _DISK, size_y=2.2 * _DISK), _triangles(_DISK / 6.0),
                      _FLAT, {'time_step': turn / 40}, [
                          _film('disk'), energy,
                          FeatureSpec('start', 'initial_mode', [], {'amplitude': _DISK_HEIGHT, 'phase': 40.0})],
                      _run(turn), [GeometrySpec('disk', 'circle', {'cx': 1.1 * _DISK, 'cy': 1.1 * _DISK, 'r': _DISK})])}


def _check_small(checks, results):
    """The run 'small' against its standing wave."""
    record = results.result(_PHYSICS, 'height')
    times, heights = np.asarray(record['t']), np.asarray(record['values'])
    step, omega = float(np.diff(times).mean()), float(_omega(math.pi / _SMALL_LENGTH))
    checks.add('steps', len(times) >= _SMALL_PERIODS * _SMALL_STEPS, len(times))
    checks.add_error('even_steps', float(np.abs(np.diff(times) / step - 1.0).max()), 1e-6)
    # the implicit midpoint step turns a linear wave by 2 atan(omega a / 2)
    expected = np.cos(2.0 * math.atan(0.5 * omega * step) * np.arange(len(times)))
    sign = math.copysign(1.0, heights[0])
    checks.add_error('small_wave', float(np.abs(sign * heights / _SMALL_HEIGHT - expected).max()), 1e-4)


def _check_warm(checks, results):
    """The run 'warm' against a film that follows a slow change of its temperature: thicker where it is warm."""
    from .helium_data import entropy
    k = math.pi / _SMALL_LENGTH
    slow = 1.0 / (2.0 * math.pi * _WARM_WIDTH) ** 2                                     # 1 / (omega W)^2
    follows = sum(math.factorial(2 * n) / math.factorial(n) * slow ** n for n in range(5))
    wanted = float(entropy(0.5)) * _WARM / (_FORCE + _SIGMA * k ** 2 / _RHO) * follows
    checks.add_relative('warm_end', float(results.result(_PHYSICS, 'height')['values'][-1]), wanted, 2e-4)


def _check_time(results_by_name):
    checks = SubChecks()
    _check_small(checks, results_by_name['small'])
    _check_warm(checks, results_by_name['warm'])
    for name, area in (('warm', _SMALL_LENGTH), ('driven', _PUSH_LENGTH), ('disk', math.pi * _DISK ** 2)):
        energy = results_by_name[name].result(_PHYSICS, 'energy')
        total, work, loss = (np.asarray(energy[key]) for key in ('values', 'work', 'loss'))
        checks.add_error(f'{name}_energy', float(np.abs(total - total[0] - work + loss).max() / total.max()), 1e-7)
        checks.add_error(f'{name}_volume', float(np.abs(energy['volume_change']).max()) / (area * _THICKNESS), 1e-12)
        parts = sum(np.asarray(energy[key]) for key in ('kinetic', 'attraction', 'tension'))
        checks.add_error(f'{name}_energy_parts', float(np.abs(parts - total).max() / total.max()), 1e-12)
        if name == 'driven':
            checks.add('damping_takes_energy', loss[-1] > 0.0 and work[-1] > loss[-1], [float(work[-1]), float(loss[-1])])
    height = np.asarray(results_by_name['driven'].result(_PHYSICS, 'height')['values'])
    checks.add_bound('driven_height', float(np.abs(height).max()) / _THICKNESS, 0.02, at_least=True)
    checks.add('profiles', len(results_by_name['driven'].result(_PHYSICS, 'along')['series']) == 4)
    return checks.result()


# ---- the time stepper and the shifts on a strip: the film solver of a 1D model, without a model
def _strip(length, cells, tension, fraction, terms=()):
    """LineFilmPhysics on `cells` equal cells, film ends free; terms: names of linear terms that do nothing."""
    from ...core.constants import FACES
    from ...core.domain import Domain
    from ...core.material_grid import MaterialGrid
    from ...core.mesh import NonUniformGrid2D
    from .solver import MEAN_THICKNESS, Filling, HeliumState
    from .solver_flat import LineFilmPhysics
    grid = NonUniformGrid2D(np.full(cells, length / cells), np.full(1, length / cells), verbose=False)
    domain = Domain(grid, MaterialGrid(cells, 1, backend='cpu'), size_x=grid.size_x, size_y=grid.size_y,
                    non_uniform=True, npml_sides=dict.fromkeys(FACES, 0))
    strip = LineFilmPhysics(domain, filling=Filling(MEAN_THICKNESS, _THICKNESS), wave_study=False, in_time=True,
                            helium=HeliumState(0.5, _RHO, tension, lambda h: np.full(np.shape(h), fraction)))
    domain.materials.add_properties(strip.material_schema)
    strip.add_region('film', np.ones((cells, 1), dtype=bool), alpha=_ALPHA)
    for name in terms:
        strip.add_linear_term(name, lambda *given: None)
    strip.finalize()
    return strip


def _stepper(strip, step, eta, phi):
    """FilmTimeStepper from dof values at t = 0."""
    from .nonlinear import FilmTimeStepper
    stepper = FilmTimeStepper(strip, time_step=step)
    stepper.add_initial('start', lambda solver, space: (eta, phi))
    stepper.start()
    return stepper


def _crest(x, eta) -> float:
    """Place of the largest value, by a parabola through its three points."""
    order = np.argsort(x)
    x, eta = x[order], eta[order]
    top = int(np.argmax(eta))
    curve = np.polyfit((x[top - 1:top + 2] - x[top]) / (x[top + 1] - x[top]), eta[top - 1:top + 2] / eta[top], 2)
    return float(x[top] - 0.5 * curve[1] / curve[0] * (x[top + 1] - x[top]))


# evaporation at a typed temperature. A wave a cos k x under a lasting theta cos k x, both tiny: with m = rho_s d and thermal's
#   K, L* of a frequency study, rho a' = m k^2 b - K ((f + sigma k^2 / rho) a + L* theta / T0),
#   b' = -(f + sigma k^2 / rho) a + s theta for phi = b cos k x, stepped by the midpoint rule. An even film at T thins in
#   t = int rho dh / J, J = nu_0 (tau^2 exp(b (1 - 1 / tau) + (mu(h) - mu_0 - int s dT) / (R T)) - 1)
_GAS_START, _GAS_VAPOUR = 1.4, (2.1e4, 290.0, 0.7)               # T0 [K]; L [J/kg], p_sat [Pa], accommodation


def _evaporating(strip, step, change, eta, damping=0.0, push=None, power=None, conductance=None, gas=True):
    """A stepper whose film has T0 + change(x) for good, or takes power(x) [W/m^2] for good and passes on conductance."""
    from ..acoustics.signals import Signal
    from .evaporation import GasExchange
    from .heating import SolvedHeat, TypedHeat
    from .nonlinear import FilmTimeStepper, SignalPattern
    from .warming import FilmPower, FilmWarming
    warming, strip.damping_rates = (FilmWarming if power is None else FilmPower)(_GAS_START, 1e-3), {'friction': damping}
    lasting, pattern = Signal('gaussian_pulse', 1.0, delay=0.0, width=1.0), change if power is None else power
    warming.add('heat', SignalPattern(lasting, lambda solver, points: pattern(points[..., 0]), strip.region_mask,
                                      [0.0]))
    stepper = FilmTimeStepper(strip, time_step=step)

    def heat(solver, space):
        exchange = (GasExchange(space.component_of_element, solver.profile.chemical_potential, _GAS_VAPOUR, _GAS_START)
                    if gas else None)
        if power is None:
            warming.evaporates = gas
            return TypedHeat(warming, exchange)
        return SolvedHeat(solver, space, warming, exchange, conductance or 0.0)
    stepper.set_heat(heat)
    if power is None:
        stepper.add_drive('heat', warming)
    if push is not None:
        stepper.add_drive('push', lambda solver, space, time: push(space.points[..., 0]))
    stepper.add_initial('start', lambda solver, space: (eta, 0.0 * eta))
    stepper.start()
    return stepper


def _check_evaporation(checks):
    from . import helium_data
    from .helium_data import SPECIFIC_GAS_CONSTANT
    from .thermal import vapour_exchange
    length = 1e-6
    strip, k, entropy = _strip(length, 20, _SIGMA, _FRACTION), math.pi / length, float(helium_data.entropy(_GAS_START))
    x, rest = strip.space.dof_points[:, 0], float(strip.profile.chemical_potential[0])

    # a tiny wave with the coefficients of the frequency studies
    pattern, height, warmth = np.cos(k * x), 1e-13, 1e-7
    exchange, force = vapour_exchange(_GAS_START, *_GAS_VAPOUR, rest), _FORCE + _SIGMA * k ** 2 / _RHO
    step = _period(k) / 40.0
    stepper = _evaporating(strip, step, lambda x: warmth * np.cos(k * x), height * pattern)
    system = np.array([[-exchange.mobility * force / _RHO, _FRACTION * _THICKNESS * k ** 2], [-force, 0.0]])
    source = np.array([-exchange.mobility * exchange.heat * warmth / _GAS_START / _RHO, entropy * warmth])
    state, half = np.array([height, 0.0]), 0.5 * step * system
    for number in range(60):
        stepper.step(strip, number * step, step)
        state = np.linalg.solve(np.eye(2) - half, state + half @ state + step * source)
    checks.add_error('gas_small_wave', float(np.abs(stepper.thickness_change - state[0] * pattern).max()) / height, 1e-4,
                     free=[state[0] / height])

    # an even film: time to lose 60 % of its thickness, then dry
    warm = _GAS_START + 0.7
    thermal, heights = SPECIFIC_GAS_CONSTANT * warm, np.linspace(0.4, 1.0, 2001) * _THICKNESS
    pressure = _GAS_VAPOUR[1] * math.exp(rest / (SPECIFIC_GAS_CONSTANT * _GAS_START))
    hits = _GAS_VAPOUR[2] * pressure / math.sqrt(2.0 * math.pi * SPECIFIC_GAS_CONSTANT * _GAS_START)
    steepness = (_GAS_VAPOUR[0] - rest + _GAS_START * entropy) / (SPECIFIC_GAS_CONSTANT * _GAS_START) - 2.5
    lifted = (_ALPHA / _THICKNESS ** 3 - _ALPHA / heights ** 3
              - float(helium_data.entropy_integral(warm) - helium_data.entropy_integral(_GAS_START)))
    slowness = _RHO / hits / ((warm / _GAS_START) ** 2 * np.exp(steepness * (1.0 - _GAS_START / warm) + lifted / thermal)
                              - 1.0)
    span = float(np.sum(0.5 * (slowness[1:] + slowness[:-1]) * np.diff(heights)))
    stepper = _evaporating(strip, span / 50, lambda x: np.full(np.shape(x), warm - _GAS_START), 0.0 * x)
    stepper.step(strip, 0.0, span)
    checks.add_relative('even_film_thins', float(stepper.thickness.min()), 0.4 * _THICKNESS, 1e-4)
    checks.add_raises('dry', lambda: stepper.step(strip, span, 5.0 * span), RuntimeError)

    # ledgers of steep waves with a pressure and damping
    step = _period(k) / 40.0
    stepper = _evaporating(strip, step, lambda x: 0.2 * np.exp(-(x / 2e-7) ** 2), 0.1 * _THICKNESS * pattern, 2e6,
                           lambda x: 0.02 * _FORCE * _THICKNESS * np.sin(k * x))
    stepper.step(strip, 0.0, 40 * step)
    energy, volume = stepper.conservation_records()
    checks.add_error('gas_energy', energy['residual'], 1e-9, **energy['terms'])
    checks.add_error('gas_mass', volume['residual'], 1e-9, **volume['terms'])
    checks.add('gas_takes', stepper.evaporated > 0.0 and stepper.evaporation_heat > 0.0 and stepper.loss > 0.0)


def _check_solved_heat(checks):
    from scipy.integrate import quad
    from . import helium_data
    from .thermal import vapour_exchange
    length = 1e-6
    strip, k, entropy = _strip(length, 20, _SIGMA, _FRACTION), math.pi / length, float(helium_data.entropy(_GAS_START))
    x, rest = strip.space.dof_points[:, 0], float(strip.profile.chemical_potential[0])

    # a tiny wave with the coefficients of the frequency studies
    pattern, height, conductance, step = np.cos(k * x), 1e-13, 2e3, _period(k) / 40.0
    exchange, force = vapour_exchange(_GAS_START, *_GAS_VAPOUR, rest), _FORCE + _SIGMA * k ** 2 / _RHO
    capacity = (_RHO * _THICKNESS * float(helium_data.specific_heat(_GAS_START))
                + float(helium_data.surface_heat_capacity(_GAS_START)))
    stepper = _evaporating(strip, step, None, height * pattern, power=lambda x: 0.0 * x, conductance=conductance)
    flux = exchange.mobility * np.array([force, 0.0, exchange.heat / _GAS_START])                # J of (eta, phi, theta)
    rise = np.array([0.0, _FRACTION * _THICKNESS * k ** 2, 0.0]) - flux / _RHO
    taken = (exchange.heat + _GAS_START * entropy) * flux + np.array([0.0, 0.0, exchange.gas_conductance + conductance])
    system = np.array([rise, [-force, 0.0, entropy], -(taken + _RHO * _GAS_START * entropy * rise) / capacity])
    state, half = np.array([height, 0.0, 0.0]), 0.5 * step * system
    for number in range(60):
        stepper.step(strip, number * step, step)
        state = np.linalg.solve(np.eye(3) - half, state + half @ state)
    checks.add_error('heat_small_wave', float(np.abs(stepper.thickness_change - state[0] * pattern).max()) / height, 1e-4,
                     free=[state[0] / height])
    checks.add_error('heat_small_warmth',                                              # averaged over elements
                     float(np.abs(stepper.temperature_change - state[2] * pattern).max() / abs(state[2])), 2e-2)

    # an even film: one step keeps the heat, a long one ends in balance with the solid
    power, span = 1e4, 2e-7
    stepper = _evaporating(strip, span, None, 0.0 * x, power=lambda x: power + 0.0 * x, gas=False)
    stepper.step(strip, 0.0, span)
    heat, _ = quad(lambda T: _RHO * _THICKNESS * float(helium_data.specific_heat(T))
                   + float(helium_data.surface_heat_capacity(T)), _GAS_START, _GAS_START + stepper.largest_warming)
    checks.add_relative('even_film_warms', heat, power * span, 1e-5)
    stepper = _evaporating(strip, 2e-8, None, 0.0 * x, power=lambda x: power + 0.0 * x, gas=False, conductance=3e4)
    stepper.step(strip, 0.0, 4e-6)
    checks.add_relative('solid_takes_all', _GAS_START + stepper.largest_warming,
                        (_GAS_START ** 4 + 4.0 * _GAS_START ** 3 * power / 3e4) ** 0.25, 1e-6)

    # balances of steep waves with evaporation, solid, pressure and damping; too much heat
    stepper = _evaporating(strip, step, None, 0.1 * _THICKNESS * pattern, 2e6, lambda x: 0.02 * _FORCE * _THICKNESS
                           * np.sin(k * x), power=lambda x: 3e4 * np.exp(-(x / 2e-7) ** 2), conductance=conductance)
    stepper.step(strip, 0.0, 40 * step)
    for name, record in zip(('heat_energy', 'heat_balance', 'heat_mass'), stepper.conservation_records()):
        checks.add_error(name, record['residual'], 1e-9, **record['terms'])
    checks.add('heat_warms', stepper.largest_warming > 0.05 and stepper.converted != 0.0, stepper.largest_warming)
    stepper = _evaporating(strip, step, None, 0.0 * x, power=lambda x: 1e7 + 0.0 * x, gas=False)
    checks.add_raises('too_much_heat', lambda: stepper.step(strip, 0.0, 40 * step), ValueError)


# ---- superfluid_film_steep_waves (no runs). Simple wave: travel of 8 widths, the rear would break after 23; the step lags
# by (omega a)^2 / 12 ~ 5e-5 of the 16 rad of the pulse's waves. Solitary wave: cells of one healing length, 100 of them run
_PULSE, _PULSE_WIDTH, _PULSE_START, _PULSE_TRAVEL = 0.1, 2e-6, 8e-6, 16e-6
_SOLITON, _SOLITON_LENGTH, _SOLITON_TRAVEL = 0.2, 300, 100         # height / d, lengths / xi


def _check_steep(results_by_name):
    from ..acoustics.signals import Signal
    from . import helium_data
    from .nonlinear import SignalPattern
    from .warming import FilmWarming
    checks = SubChecks()
    # simple wave
    strip = _strip(30e-6, 300, 0.0, 1.0)
    x, sound = strip.space.dof_points[:, 0], math.sqrt(3.0 * _ALPHA / _THICKNESS ** 3)

    def start(points):
        return _PULSE * _THICKNESS * np.exp(-((points - _PULSE_START) / _PULSE_WIDTH) ** 2)

    def speed(eta):
        """lambda of the height d + eta."""
        return (2.0 * sound + sound * (1.0 + eta / _THICKNESS) ** -1.5) / 3.0
    fine = np.linspace(0.0, 30e-6, 20001)
    velocity = 2.0 * (sound - (3.0 * speed(start(fine)) - 2.0 * sound)) / 3.0
    potential = np.concatenate([[0.0], np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * np.diff(fine))])
    span = _PULSE_TRAVEL / sound
    stepper = _stepper(strip, 0.0125 * _PULSE_WIDTH / sound, start(x), np.interp(x, fine, potential))
    stepper.step(strip, 0.0, span)
    expected = start(x - sound * span)
    for _ in range(80):                                         # contracts by travel / breaking distance ~ 0.35
        expected = start(x - speed(expected) * span)
    top = _PULSE * _THICKNESS
    checks.add_error('simple_wave_shape', float(np.abs(stepper.thickness_change - expected).max()) / top, 5e-3)
    lag = _PULSE_START + _PULSE_TRAVEL - _crest(x, stepper.thickness_change)
    checks.add_relative('crest_lags', lag, (sound - speed(top)) * span, 0.03)

    # solitary wave
    length, strip = _SOLITON_LENGTH * _HEALING, _strip(_SOLITON_LENGTH * _HEALING, _SOLITON_LENGTH, _SIGMA, _FRACTION)
    x, width = strip.space.dof_points[:, 0], _HEALING * math.sqrt(3.0 * (1.0 + _SOLITON))
    sound = math.sqrt(_FRACTION * _THICKNESS * _FORCE)
    velocity = sound * math.sqrt((1.0 + 2.0 * _SOLITON / 3.0) / (1.0 + _SOLITON))
    q = np.linspace(0.0, 80.0, 400001)                          # artanh(s)
    places = width * (2.0 * q / math.sqrt(_SOLITON) + 2.0 * math.sqrt(_SOLITON) * np.tanh(q))

    def soliton(middle):
        """(eta, phi) with the crest there."""
        s = np.tanh(np.interp(np.abs(x - middle), places, q))
        return (_THICKNESS * _SOLITON * (1.0 - s ** 2),
                np.sign(x - middle) * velocity / _FRACTION * width * 2.0 * math.sqrt(_SOLITON) * s)
    first, span = length / 3.0, _SOLITON_TRAVEL * _HEALING / velocity
    stepper = _stepper(strip, 0.1 * _HEALING / sound, *soliton(first))
    energy = stepper.energy['total']
    stepper.step(strip, 0.0, span)
    top = _SOLITON * _THICKNESS
    checks.add_error('solitary_wave_shape',
                     float(np.abs(stepper.thickness_change - soliton(first + velocity * span)[0]).max()) / top, 5e-3)
    checks.add_relative('solitary_wave_speed', (_crest(x, stepper.thickness_change) - first) / span, velocity, 5e-4)
    checks.add_error('solitary_wave_energy', abs(stepper.energy['total'] / energy - 1.0), 1e-7)
    checks.add_error('solitary_wave_volume', abs(stepper.volume_change) / (length * _THICKNESS), 1e-12)

    # typed temperatures: they add up inside the integral of s; what they leave out is told; refusals
    strip = _strip(1e-6, 10, _SIGMA, _FRACTION)
    warned = []
    strip.warn_once = lambda key, text: warned.append(key)
    space, pulse = strip.space, {'kind': 'gaussian_pulse', 'delay': 1e-6, 'width': 5e-7}

    def warmed(start, *changes):
        """(V, T) of the drive half a width after the peak."""
        drive = FilmWarming(start, 2e-6)
        for number, change in enumerate(changes):
            drive.add(f'heat {number}', SignalPattern(Signal(**pulse), lambda solver, points, change=change:
                                                      change * points[..., 0] / 1e-6, strip.region_mask, [0.0]))
        return (drive(strip, space, 1.25e-6),
                start + sum(changes) * space.points[..., 0] / 1e-6 * math.exp(-0.25))
    potential, warm = warmed(0.4, 0.05, 0.1)
    integral = helium_data.entropy_integral(warm) - float(helium_data.entropy_integral(0.4))
    checks.add_error('temperatures_add', float(np.abs(potential + integral).max() / integral.max()), 2e-4)
    checks.add('mild_heat_quiet', not warned, warned)
    warmed(1.0, 0.3)
    checks.add('hot_film_told', set(warned) == {'evaporating film'}, warned)
    checks.add_raises('beyond_lambda', lambda: warmed(1.0, 1.2))
    checks.add_raises('below_zero', lambda: warmed(0.3, -0.4))
    _check_evaporation(checks)
    _check_solved_heat(checks)
    checks.add_raises('ruptured_start', lambda: _stepper(strip, 1e-9, np.full(strip.space.n_dofs, -_THICKNESS),
                                                         np.zeros(strip.space.n_dofs)))
    strip = _strip(1e-6, 10, _SIGMA, _FRACTION, terms=('something else',))
    checks.add_raises('unknown_term', lambda: _stepper(strip, 1e-9, np.zeros(strip.space.n_dofs),
                                                       np.zeros(strip.space.n_dofs)))
    return checks.result()


# ---- superfluid_film_frequency_shift. In time: from eta = eps cos k x + second-order wave, phi = 0, frequency between the
# first and the last fall through zero of the cos k x part. The same step for a tiny wave takes the lag of the step out;
# (4 C(eps) - C(2 eps)) / 3 takes the fourth order out of C = (omega / omega_small - 1) / eps^2, the rest is ~ (eps / d)^2.
_SHIFT_LENGTH, _SHIFT_HEIGHTS = 0.5e-6, (0.06, 0.12)


def _measured_omega(strip, wavenumber, height, second):
    """omega of the standing wave of this height [m] in time; second: its second-order part, x eps^2 cos 2 k x."""
    x, steps, periods = strip.space.dof_points[:, 0], 100, 5
    omega = float(_omega(wavenumber))
    step = 2.0 * math.pi / (steps * omega)
    stepper = _stepper(strip, step, height * np.cos(wavenumber * x) + height ** 2 * second * np.cos(2.0 * wavenumber * x),
                       np.zeros(len(x)))
    pattern = strip.space.load(np.cos(wavenumber * strip.space.points[..., 0]))
    parts = [float(pattern @ stepper.thickness_change)]
    for number in range(steps * periods + steps // 2):
        stepper.step(strip, number * step, step)
        parts.append(float(pattern @ stepper.thickness_change))
    parts = np.array(parts)
    falls = np.flatnonzero((parts[:-1] > 0.0) & (parts[1:] <= 0.0))
    places = falls + parts[falls] / (parts[falls] - parts[falls + 1])
    return 2.0 * math.pi * (len(places) - 1) / (step * (places[-1] - places[0]))


_ROUND_ORDERS = (0, 1)


def _shift_specs():
    size = _DISK
    study = {count: StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': count}) for count in (1, 5)}
    shift = FeatureSpec('shift', 'mode_nonlinearity')
    specs = {'plane': _spec('frequency shift of a disk', DomainSpec(size_x=2.2 * size, size_y=2.2 * size),
                            _triangles(size / 10.0), _FLAT, {}, [_film('disk'), shift], study[5],
                            [GeometrySpec('disk', 'circle', {'cx': 1.1 * size, 'cy': 1.1 * size, 'r': size}),
                             GeometrySpec('centre', 'point', {'x': 1.1 * size, 'y': 1.1 * size})])}
    for order in _ROUND_ORDERS:
        specs[f'm{order}'] = _spec(
            'frequency shift of a disk (r, z)', DomainSpec(size_x=1.4 * size, size_y=0.6 * size), _triangles(size / 20.0),
            _OUTLINE, {'azimuthal_order': order},
            [_film('disk', coat_top=True, coat_side=False, coat_underside=False), shift], study[1],
            [GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': 0.2 * size, 'x1': size, 'y1': 0.3 * size})])
    return specs


def _check_shift(results_by_name):
    from .laws import VanDerWaals
    from .linear import film_about
    from .mode_nonlinearity import ModeNonlinearity, strip_shift
    from .modes import solve_film_modes
    checks, law = SubChecks(), VanDerWaals(_ALPHA)

    # closed form: the two lowest waves of a strip (s = 0.12 and 0.49)
    strip = _strip(_SHIFT_LENGTH, 40, _SIGMA, _FRACTION)
    film = film_about(strip.space, _THICKNESS, law, density=_RHO, superfluid_density=_FRACTION * _RHO,
                      surface_tension=_SIGMA)
    solve = SimpleNamespace(modes=solve_film_modes(film, 0.0, 2).modes)
    work = ModeNonlinearity(strip)
    rows, _ = work.shifts(solve)
    work.release()
    for number, (standing, travelling) in enumerate(rows, 1):
        k = number * math.pi / _SHIFT_LENGTH
        wanted = strip_shift(k, _THICKNESS, law, _SIGMA, _RHO)
        frequency = float(_omega(k)) / (2.0 * math.pi)
        checks.add_relative(f'strip_{number}', standing.per_square, wanted * frequency, 2e-4)
        # one phonon: E1 eps^2 = hbar omega, E1 = m_eff omega^2 / 2, m_eff = rho (L / 2) / (r d k^2)
        square = 4.0 * math.pi * HBAR * frequency / (0.5 * _RHO * _SHIFT_LENGTH / (_FRACTION * _THICKNESS * k ** 2)
                                                     * (2.0 * math.pi * frequency) ** 2)
        checks.add_relative(f'strip_{number}_phonon', standing.kerr, wanted * frequency * square, 1e-3)
        checks.add(f'strip_{number}_no_travelling_wave', travelling is None)

    # against runs in time, second wave
    k = 2.0 * math.pi / _SHIFT_LENGTH
    s = (_HEALING * k) ** 2
    second = ((5.0 + s) / (8.0 * (1.0 + 4.0 * s)) + (1.0 - 3.0 * s) / (24.0 * s)) / _THICKNESS
    small = _measured_omega(strip, k, 1e-4 * _THICKNESS, second)
    found = [(_measured_omega(strip, k, height * _THICKNESS, second) / small - 1.0) / (height * _THICKNESS) ** 2
             for height in _SHIFT_HEIGHTS]
    wanted = strip_shift(k, _THICKNESS, law, _SIGMA, _RHO)
    checks.add_relative('in_time', (4.0 * found[0] - found[1]) / 3.0, wanted, 0.03, single=[found[0] / wanted,
                                                                                            found[1] / wanted])

    # a disk on triangles (order 0, no angles) against its outline (spaces of order 0 and 2 m): two derivations. A crest on
    # the rim between two mesh points: 2e-3 of the shift
    plane = results_by_name['plane']
    order = np.argsort(_column(plane, 'frequency', 'shift'))
    for m, index in ((1, 0), (0, 4)):
        outline = results_by_name[f'm{m}']
        for wave in ('standing', 'travelling')[:1 + m]:
            value = _column(outline, f'{wave}_relative_shift', 'shift')[0]
            checks.add_relative(f'disk_m{m}_{wave}', _column(plane, f'{wave}_relative_shift', 'shift')[order[index]], value,
                                0.02)
    return checks.result()


NONLINEAR_FILM_CASES = (
    SelfTestCase(
        'superfluid_film_time', 'Superfluid film in time: small waves, energy and volume',
        f'A tiny standing wave of a 1 um strip over {_SMALL_PERIODS} periods against cos with the frequency of the implicit '
        'step, (2 / a) atan(omega a / 2), to 1e-4; a strip with a warm end (heat_signal) against s dT / f '
        'to 2e-4; a damped strip under a tone burst of pressure and a wave of 5 % of the thickness on a disk (triangles): '
        'energy = start + work - loss to 1e-7, volume to 1e-12.',
        _time_specs, _check_time),
    SelfTestCase(
        'superfluid_film_steep_waves', 'Superfluid film in time: simple wave and solitary wave',
        'A pulse of 10 % of the thickness that runs one way without surface tension: exact shape h0(x - lambda(h) t) to 5e-3 '
        'of its height (its crest lags, speed change -c / (2 d) per height); an exact solitary wave of 20 % over 100 healing '
        'lengths: shape to 5e-3, speed to 5e-4, energy to 1e-7, volume to 1e-12; the potential of two typed '
        'temperatures against -int s dT of their sum. With evaporation: a tiny wave in a warm pattern against the coefficients '
        'of the frequency studies (1e-4), an even film against its scalar equation (1e-4) until it dries, energy and mass of '
        'a steep wave with pressure and damping to 1e-9. With absorbed power: a tiny wave with evaporation and heat into '
        'the solid against the same coefficients (1e-4), an even film against the heat capacity (1e-5) and T^4 radiation '
        '(1e-6), energy, heat and mass of a steep wave to 1e-9. A dry start, an unknown linear term and temperatures '
        'beyond the superfluid are refused.',
        no_runs, _check_steep),
    SelfTestCase(
        'superfluid_film_frequency_shift', 'Superfluid film: frequency shift with the wave height',
        'Second-order shift of the two lowest waves of a 0.5 um strip against a closed form (2e-4) and, for the second one, '
        f'against runs in time at {_SHIFT_HEIGHTS[0]:g} and {_SHIFT_HEIGHTS[1]:g} of the thickness, extrapolated to zero '
        'height (3 %: the next order left is about the square of the height); shift per phonon; standing and travelling waves '
        'of a disk on triangles against its outline (2 %).',
        _shift_specs, _check_shift),
)
