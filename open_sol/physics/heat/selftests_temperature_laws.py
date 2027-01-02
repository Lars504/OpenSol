"""Self-test heat_temperature_laws: heat that follows the temperature where no example covers it (the busbar example has
natural convection, radiation and a current on triangles): a closed enclosure of low emissivity from a cold start,
steady and in one long step; a current through half a bar on a mirror plane of a tensor mesh; h as an expression; the
air formulas against textbook numbers; thermal runaway; the energy of many short steps, which adds up what each of them
leaves out of the exchange or of the change of a resistance. Cpu backend, registered by definition.register."""
import math

import numpy as np

from ...core.constants import STEFAN_BOLTZMANN, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_contact_layers import _heat

HEAT_TYPE_NAME = 'heat'      # = definition.PHYSICS_TYPE_NAME (definition imports this module)
PHYSICS_NAME = 'heat'
CELL = 1e-3                  # m
CONDUCTIVITY = 1e4           # W/(m K): every solid isothermal to ~1e-5 of its rise
# two plates across a gap, every face beside the gap in the enclosure
GAP_CELLS = 4                # along x and y
GREY = 0.05                  # emissivity of both: the exchange is 39 / 40 of what a patch emits
COLD = 300.0                 # K, the held plate and the start
POWER = 2e6                  # W/m^3 in the other one: T ~ 1100 K
# a bar 4 x 2 cells, half of it drawn
CURRENT, SIGMA, ALPHA = 100.0, 5e7, 4e-3   # A, S/m, 1/K at 293.15 K
COOLING = 20.0               # W/(m^2 K) on the outline
AIR = 293.15                 # K
TOLERANCE = 1e-4             # of the rise: isothermal solids, float32 temperatures
# short steps: temperatures that change by less than nonlinear.STEP_TOLERANCE in each
SHORT_STEP, SHORT_STEPS = 10.0, 20   # s: two free plates, one heated by SHORT_POWER
SHORT_START, SHORT_POWER = 900.0, 1e6   # K, W/m^3
LATENT = 2e4                 # J/kg over 20 K: the bar melts in the middle of its short steps
TEXTBOOK_TOLERANCE = 0.01    # Nusselt numbers of three digits, other air data
# F. P. Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed., ch. 9: a glass door 0.71 m high at 232 C
# (Nu = 147, k = 0.0338 W/(m K)) and a steam pipe of 0.1 m at 165 C (Nu = 23.3, k = 0.0313), both in air of 23 C;
# by shape (air_convection.SHAPES)
TEXTBOOK = {'air_vertical_plate': (505.15, 296.15, 0.71, 147.0 * 0.0338 / 0.71),
            'air_horizontal_cylinder': (438.15, 296.15, 0.1, 23.3 * 0.0313 / 0.1)}


def _gap_spec(kind, step=None):
    """Plates of one cell at y_lo (heated) and y_hi (held), the gap between them closed."""
    size = GAP_CELLS * CELL
    plates = {'heated': (0.0, CELL), 'held': (CELL + size, 2.0 * CELL + size)}
    shared = {'emissivity': GREY, 'side': 'outside', 'enclosure': 'closed'}
    settings = {'T0': COLD}
    study = StudySpec(type=STATIONARY_STUDY)
    if step is not None:
        settings.update(time_mode='transient', time_step=step)
        study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': step})
    return ModelSpec(
        title=f'Self-test: closed gap of low emissivity ({kind})',
        domain=DomainSpec(size_x=size, size_y=size + 2.0 * CELL),
        geometry=[GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': low, 'x1': size, 'y1': high})
                  for name, (low, high) in plates.items()],
        materials=[MaterialSpec('vacuum', properties={'k': 0.0}, selection=['all']),
                   MaterialSpec('plates', properties={'k': CONDUCTIVITY, 'rho': 8000.0, 'cp': 500.0},
                                selection=list(plates))],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings=settings, features=[
            FeatureSpec('source', 'heat_source', ['heated'], {'Q': POWER}),
            FeatureSpec('sink', 'fixed_temperature_domain', ['held'], {'temperature': COLD}),
            FeatureSpec('grey', 'surface_to_surface_radiation', list(plates), shared)])],
        meshes=[MeshSpec(name='mesh', kind=kind, mode='uniform', dx=CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study,
        derived_values=[DerivedValueSpec('temperature', f'{PHYSICS_NAME}_T', ['heated'], 'mean')])


def _short_gap_spec():
    """The gap with both plates hot and free: whatever they exchange, they store the heat of the source."""
    spec = _gap_spec('tensor', step=SHORT_STEP)
    spec.physics[0].settings['T0'] = SHORT_START
    source, _, grey = spec.physics[0].features
    source.params['Q'] = SHORT_POWER
    spec.physics[0].features = [source, grey]
    spec.study.settings['duration'] = SHORT_STEP * SHORT_STEPS
    spec.derived_values.append(DerivedValueSpec('held_temperature', f'{PHYSICS_NAME}_T', ['held'], 'mean'))
    return spec


def _gap_temperature() -> float:
    """Parallel plates: q = sigma (T^4 - T_held^4) / (1 / eps + 1 / eps - 1)."""
    return (COLD ** 4 + POWER * CELL * (2.0 / GREY - 1.0) / STEFAN_BOLTZMANN) ** 0.25


def _bar_spec(convection, current):
    """The right half of the bar (x_lo its mirror plane) on 2 x 2 cells."""
    names = [f'bar_{suffix}' for suffix in ('heat_per_length', 'voltage_per_length', 'resistance_per_length')]
    return ModelSpec(
        title='Self-test: current through half a bar', domain=DomainSpec(size_x=2.0 * CELL, size_y=2.0 * CELL),
        materials=[MaterialSpec('metal', properties={
            'k': CONDUCTIVITY, 'sigma_dc': SIGMA, 'resistivity_temperature_coefficient': ALPHA}, selection=['all'])],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings={'T0': AIR}, features=[
            FeatureSpec('bar', 'current_heating', ['all'], {'current': current}),
            FeatureSpec('air', 'convection', ['x_hi', 'y_lo', 'y_hi'], {'T_ext': AIR, **convection}),
            FeatureSpec('middle', 'symmetry', ['x_lo'], {})])],
        meshes=[MeshSpec(name='mesh', mode='uniform', dx=CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('temperature', f'{PHYSICS_NAME}_T', ['all'], 'mean')]
        + [DerivedValueSpec(name, f'{PHYSICS_NAME}_{name}', [], 'expression') for name in names])


def _cooling() -> tuple:
    """(heat per length and kelvin to the air, resistance per length at 293.15 K) of the whole bar."""
    return COOLING * 12.0 * CELL, 1.0 / (SIGMA * 8.0 * CELL * CELL)


def _bar_rise(slope=0.0) -> float:
    """T - AIR with h = COOLING (1 + slope (T - T_ext)): h P u = I^2 R (1 + alpha u)."""
    loss, resistance = _cooling()
    heat = CURRENT ** 2 * resistance
    linear = loss - heat * ALPHA
    if not slope:
        return heat / linear
    return (math.sqrt(linear * linear + 4.0 * loss * slope * heat) - linear) / (2.0 * loss * slope)


def _runaway_step(factor):
    """A steady step of a cooled bar at `factor` times the current above which the heat outgrows the cooling."""
    from ...core.fv_diffusion import BCSide
    from .current_heating import ResistivityLaw, SectionConductivity
    heat = _heat([np.full(4, CELL), np.full(2, CELL)], (CONDUCTIVITY, CONDUCTIVITY))
    for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi'):
        heat.set_face_bc(face, BCSide('robin', h=COOLING, external=AIR))
    cells = np.arange(8)
    loss, resistance = _cooling()
    current = factor * math.sqrt(loss / (resistance * ALPHA))
    law = ResistivityLaw(SIGMA, ALPHA, AIR)
    heat.add_current_heating(cells, SectionConductivity([(cells, law)], 'bar'), current, 1.0, 'bar')
    heat.step(0.0, math.inf)


def _short_steps(latent) -> tuple:
    """(heat stored, heat of the current) [J/m] of an insulated bar over short steps: implicit Euler takes the heat of
    a step at its end temperature."""
    from .current_heating import ResistivityLaw, SectionConductivity
    from .phase_change import phase_fraction
    rho_cp, step, steps = 4e6, 1.0, 40
    heat = _heat([np.full(4, CELL), np.full(2, CELL)], (CONDUCTIVITY, CONDUCTIVITY), time_mode='transient',
                 time_step=step)
    materials = heat.domain.materials
    materials.rho[...], materials.cp[...] = 8000.0, 500.0
    heat.materials_changed(('rho', 'cp'))
    if latent:
        heat.add_phase_change(np.ones(materials.rho.shape, dtype=bool), COLD + 20.0, 20.0, latent)
    cells = np.arange(8)
    area = 8.0 * CELL * CELL
    resistance = _cooling()[1]
    current = math.sqrt(1.2 * rho_cp * area / (resistance * step))   # 1.2 K in the first step
    heat.add_current_heating(cells, SectionConductivity([(cells, ResistivityLaw(SIGMA, ALPHA, COLD))], 'bar'), current,
                             1.0, 'bar')
    supplied = 0.0
    for index in range(steps):
        heat.step(index * step, step)
        rise = float(np.mean(heat.system.unknown2d))
        supplied += step * current ** 2 * resistance * (1.0 + ALPHA * rise)
    liquid = float(phase_fraction(rise, 20.0, 20.0, np)[0])
    return area * (rho_cp * rise + 8000.0 * latent * liquid), supplied


_SLOPE = 0.01   # 1/K, h = COOLING (1 + _SLOPE (T - T_ext)) in the expression run


def _specs():
    return {'gap_tensor': _gap_spec('tensor'), 'gap_triangles': _gap_spec(TRIANGLE_MESH),
            'gap_long_step': _gap_spec('tensor', step=1e9), 'gap_short_steps': _short_gap_spec(),
            'bar': _bar_spec({'h': COOLING}, CURRENT),
            'bar_expression': _bar_spec({'h_from': 'expression',
                                         'h_expression': f'{COOLING!r}*(1 + {_SLOPE!r}*(T - T_ext))'}, CURRENT)}


def _check(results_by_name):
    from .air_convection import natural_coefficient
    checks = SubChecks()
    derived = {name: results.summary()['derived'] for name, results in results_by_name.items()}
    for name in ('gap_tensor', 'gap_triangles', 'gap_long_step'):
        checks.add_relative(name, derived[name]['temperature'] - COLD, _gap_temperature() - COLD, TOLERANCE)
    short = derived['gap_short_steps']
    checks.add_relative('gap_short_steps', short['temperature'] + short['held_temperature'] - 2.0 * SHORT_START,
                        SHORT_POWER * SHORT_STEP * SHORT_STEPS / 4e6, TOLERANCE)
    for name, latent in (('current_short_steps', 0.0), ('melting_short_steps', LATENT)):
        checks.add_relative(name, *_short_steps(latent), TOLERANCE)
    resistance = _cooling()[1]
    for name, slope in (('bar', 0.0), ('bar_expression', _SLOPE)):
        rise = _bar_rise(slope)
        hot = resistance * (1.0 + ALPHA * rise)
        checks.add_relative(name, derived[name]['temperature'] - AIR, rise, TOLERANCE)
        for quantity, expected in (('heat', CURRENT ** 2 * hot), ('voltage', CURRENT * hot), ('resistance', hot)):
            checks.add_relative(f'{name}_{quantity}', derived[name][f'bar_{quantity}_per_length'], expected, TOLERANCE)
    for shape, (surface, air, length, expected) in TEXTBOOK.items():
        checks.add_relative(shape, natural_coefficient(shape, np.array([surface]), air, length)[0], expected,
                            TEXTBOOK_TOLERANCE)
    checks.add_raises('runaway', lambda: _runaway_step(1.05), RuntimeError)
    checks['runaway']['passed'] &= 'thermal runaway' in checks['runaway']['message']
    _runaway_step(0.9)   # below it a steady state exists: must not raise
    return checks.result()


TEMPERATURE_LAW_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_temperature_laws', label='Heat: losses and a current that follow the temperature',
        description=(f'Steady heat on a few cells (cpu). Two plates of emissivity {GREY:g} across a closed gap, one '
                     f'heated, one held at {COLD:g} K, from a start at {COLD:g} K on rectangular cells and triangles, '
                     'and in one time step of 1e9 s: q = sigma (T1^4 - T2^4) / (2 / eps - 1), which needs the '
                     f'exchange inside the Newton step. Half a bar on a mirror plane with {CURRENT:g} A in the whole '
                     f'bar and rho = (1 + {ALPHA:g} (T - 293.15 K)) / sigma, cooled by a fixed h (linear balance) and '
                     f'by h = {COOLING:g} (1 + {_SLOPE:g} (T - T_ext)) (quadratic): temperature rise, heat, voltage '
                     'and resistance per length of the whole bar. Natural convection in air against two textbook '
                     f'examples ({TEXTBOOK_TOLERANCE:g}). A current 5 % above the one whose heat outgrows the cooling '
                     f'must end as thermal runaway, one 10 % below must settle. Short steps store the heat they '
                     f'are given: {SHORT_STEPS} of two free plates at {SHORT_START:g} K, 40 of an insulated bar with a '
                     'current, without and with melting. Tolerance {TOLERANCE:g} of the rise.'),
        specs=_specs, check=_check),
)
