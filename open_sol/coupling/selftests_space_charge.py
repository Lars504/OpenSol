"""Self-tests of the beam space charge (coupling particles_electrostatics_space_charge, physics/particles/emission.py
and residence.py): a planar vacuum diode with a space-charge-limited emitter against the Child-Langmuir law (triangles
planar and axisymmetric, tetrahedra) and with a prescribed current below the limit against the exact one-dimensional
solution, plus the charge balance of the deposit. Specs built fresh; registered by definitions_space_charge."""
import math

from ..core.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import scaled_worst_result
from ..model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec,
                          PhysicsSpec, SolverDefaultsSpec, StudySpec)

SPACE_CHARGE_COUPLING = 'particles_electrostatics_space_charge'   # = definitions_space_charge (not imported)
_FIELD, _BEAM, _CATHODE = 'electrostatics', 'beam', 'cathode'
_GAP = 12e-3                   # m, cathode - anode
_VOLTAGE = 1000.0              # V: q V / (m c^2) = 0.002, the relativistic change of the limit is 2e-4
_CELLS = 12                    # across the gap (tetrahedra: _CELLS_3D), two across the beam; P2 potential
_CELLS_3D = 10
_LAYERS = 3                    # cells of the virtual diode
_RAYS = 4                      # per mesh face
_MAX_TIME = 2e-8               # s, about ten transit times
_LOAD = 0.2                    # prescribed current over the Child-Langmuir limit
# The mesh correction of the emitter counts the shift of the gap charge as if the anode were far away: too much by the
# share d / D of ~0.08 of the gap voltage, which the self-consistent loop (gain 1.5 ((D / d)^(1/3) - 1) = 0.9) turns
# into about +1.6 % of current (tetrahedra, d / D = 0.3: +2 %) and -1.2 % of the potential at half the gap.
_CURRENT_TOLERANCE = 0.04
_POTENTIAL_TOLERANCE = 0.03
_COARSE_TOLERANCE = 0.06       # axisymmetric, tetrahedra: also the few paths per element
# prescribed current: an even charge per element moves the charge of the first cell out by h / 6, 4e-4 V0 at half the
# gap where the space charge lowers V by 0.018 V0; the transit time follows V (and + 5e-4 relativistic)
_DIP_TOLERANCE = 0.06
_TRANSIT_TOLERANCE = 3e-3
_BALANCE_TOLERANCE = 1e-5      # float32 densities


def _limit() -> float:
    """Child-Langmuir current density [A/m^2] of the diode."""
    return 4.0 / 9.0 * EPS0 * math.sqrt(2.0 * ELEMENTARY_CHARGE / ELECTRON_MASS) * _VOLTAGE ** 1.5 / _GAP ** 2


def _root(function, low, high) -> float:
    """Zero of an increasing function in [low, high] by bisection."""
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if function(middle) < 0.0 else (low, middle)
    return 0.5 * (low + high)


def _below_limit(load) -> tuple:
    """(V(D / 2) / V0, transit time [s]) of the diode from rest at load x the limit. With tau = t / T and theta =
    T v / D (v the speed at the anode): x / D = (1 - c) tau^2 + c tau^3, c = theta - 2 = load theta^3 / 27,
    V / V0 = (speed / v)^2."""
    theta = _root(lambda value: value - 2.0 - load * value ** 3 / 27.0, 2.0, 2.9)
    cubic = theta - 2.0
    tau = _root(lambda value: value * value * ((1.0 - cubic) + cubic * value) - 0.5, 0.0, 1.0)
    speed = (2.0 * (1.0 - cubic) * tau + 3.0 * cubic * tau * tau) / theta
    return speed * speed, theta * _GAP / math.sqrt(2.0 * ELEMENTARY_CHARGE * _VOLTAGE / ELECTRON_MASS)


def _diode_spec(kind, release, relaxation, tolerance):
    """Cathode (0 V) and anode (V0) across x (axisymmetric: across z, a disc of radius 2 h), two cells wide."""
    axisymmetric, three_d = kind == 'axisymmetric', kind == 'tetrahedra'
    cell = _GAP / (_CELLS_3D if three_d else _CELLS)
    width = 2.0 * cell
    size = {'size_x': width, 'size_y': _GAP} if axisymmetric else {'size_x': _GAP, 'size_y': width}
    middle = {'x': 0.0 if axisymmetric else _GAP / 2.0, 'y': _GAP / 2.0 if axisymmetric else cell}
    if three_d:
        size['size_z'], middle['z'] = width, cell
    low, high = ('y_lo', 'y_hi') if axisymmetric else ('x_lo', 'x_hi')
    geometry = {'geometry': 'axisymmetric'} if axisymmetric else {}
    emission = {'emitter': FeatureSpec(_CATHODE, 'space_charge_limited_emitter', [low], {
                    'rays_per_face': _RAYS, 'virtual_distance': _LAYERS * cell}),
                'fixed': FeatureSpec(_CATHODE, 'boundary_release', [low], {
                    'count': 2 * _RAYS, 'energy': 0.0, 'direction': 'normal', 'placement': 'even',
                    'current': _LOAD * _limit() * width})}[release]
    mesh = (MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin') if three_d
            else MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell))
    return ModelSpec(
        title=f'Self-test: vacuum diode with beam space charge ({kind}, {release})',
        domain=DomainSpec(**size),
        geometry=[GeometrySpec('p_middle', 'point', middle)],
        physics=[PhysicsSpec(_FIELD, 'electrostatics', settings=dict(geometry), features=[
                     FeatureSpec('low', 'voltage', [low], {'voltage': 0.0}),
                     FeatureSpec('high', 'voltage', [high], {'voltage': _VOLTAGE})]),
                 PhysicsSpec(_BEAM, 'charged_particle_tracing', settings={
                     'electric_field_physics': _FIELD, 'max_time': _MAX_TIME, 'trajectory_points': 2, **geometry},
                     features=[emission])],
        couplings=[CouplingSpec('space_charge', SPACE_CHARGE_COUPLING, _BEAM, _FIELD)],
        meshes=[mesh],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY, settings={'relaxation': relaxation, 'tolerance': tolerance,
                                                         'max_iterations': 40}),
        derived_values=[DerivedValueSpec('V_middle', 'V', [], 'at', point='p_middle'),
                        DerivedValueSpec('charge', f'{_BEAM}_space_charge', [], 'integral'),
                        *(DerivedValueSpec(name, f'{_BEAM}_{name}', [], 'expression')
                          for name in ('emitted_current', 'beam_charge'))])


def _derived(results) -> dict:
    """Derived values of a converged run; a loop that did not converge fails the case."""
    summary = results.summary()
    if not summary['fixed_point']['converged']:
        raise RuntimeError('the space-charge iteration did not converge')
    return summary['derived']


# ---- space_charge_limited_diode ----
def _limited_specs() -> dict:
    return {'planar': _diode_spec('planar', 'emitter', 0.5, 1e-5),
            'axisymmetric': _diode_spec('axisymmetric', 'emitter', 0.5, 1e-3),
            'tetrahedra': _diode_spec('tetrahedra', 'emitter', 0.5, 1e-3)}


def _check_limited(results_by_name):
    """Emitted currents against the Child-Langmuir law, V at half the planar gap against V0 (1 / 2)^(4/3), the
    integrated deposit against the charge in flight."""
    width, side = 2.0 * _GAP / _CELLS, 2.0 * _GAP / _CELLS_3D
    area = {'planar': width, 'axisymmetric': math.pi * width ** 2, 'tetrahedra': side ** 2}
    errors, tolerances, measured = {}, {}, {}
    for name, results in results_by_name.items():
        derived = _derived(results)
        measured[name] = derived['emitted_current'] / (-_limit() * area[name])   # electrons: negative
        errors[f'{name}_current'] = abs(measured[name] - 1.0)
        tolerances[f'{name}_current'] = _CURRENT_TOLERANCE if name == 'planar' else _COARSE_TOLERANCE
        errors[f'{name}_charge'] = abs(derived['charge'] / derived['beam_charge'] - 1.0)
        tolerances[f'{name}_charge'] = _BALANCE_TOLERANCE
        if name == 'planar':
            errors['planar_potential'] = abs(derived['V_middle'] / (_VOLTAGE * 0.5 ** (4.0 / 3.0)) - 1.0)
            tolerances['planar_potential'] = _POTENTIAL_TOLERANCE
    return scaled_worst_result(errors, tolerances, current_over_limit=measured, limit=_limit())


# ---- space_charge_below_limit ----
def _check_below_limit(results_by_name):
    """V at half the gap, the transit time of every path and the charge I T against the exact solution / the table."""
    results = results_by_name['planar']
    derived = _derived(results)
    table = results.result(_BEAM, _CATHODE)
    times = [row[table['columns'].index('end_time')] for row in table['rows']]
    ratio, transit = _below_limit(_LOAD)
    current = -_LOAD * _limit() * 2.0 * _GAP / _CELLS
    flown = current * sum(times) / len(times)   # equal shares of the current
    errors = {'dip': abs((derived['V_middle'] / _VOLTAGE - ratio) / (0.5 - ratio)),
              'transit': max(abs(time / transit - 1.0) for time in times),
              'current': abs(derived['emitted_current'] / current - 1.0),
              'charge': abs(derived['charge'] / flown - 1.0)}
    tolerances = {'dip': _DIP_TOLERANCE, 'transit': _TRANSIT_TOLERANCE, 'current': 1e-9,
                  'charge': _BALANCE_TOLERANCE}
    return scaled_worst_result(errors, tolerances, potential=derived['V_middle'], expected_potential=ratio * _VOLTAGE,
                               expected_transit=transit)


SPACE_CHARGE_CASES = (
    SelfTestCase(
        name='space_charge_limited_diode',
        label='Beam space charge: current of a space-charge-limited diode',
        description=(f'Electrons from rest across {_GAP * 1e3:g} mm at {_VOLTAGE:g} V, {_CELLS} cells along the gap '
                     f'({_CELLS_3D} on tetrahedra) and two across, {_RAYS} paths per mesh face, virtual diode of '
                     f'{_LAYERS} cells; field and trace iterated at relaxation 0.5 (cpu). The current is the '
                     'Child-Langmuir limit (4 eps0 / 9) sqrt(2 e / m) V0^(3/2) / D^2 x the cathode area: planar strip '
                     f'({_CURRENT_TOLERANCE:g} relative: mesh correction of the virtual diode for a distant anode), '
                     f'disc in an axisymmetric model and square on tetrahedra ({_COARSE_TOLERANCE:g}: also few paths '
                     f'per element); V at half the planar gap = V0 (1 / 2)^(4/3) ({_POTENTIAL_TOLERANCE:g}); the '
                     f'integral of space_charge is the charge in flight ({_BALANCE_TOLERANCE:g}, single precision). '
                     'error = the worst deviation over its tolerance.'),
        specs=_limited_specs,
        check=_check_limited),
    SelfTestCase(
        name='space_charge_below_limit',
        label='Beam space charge: diode with a prescribed current',
        description=(f'The planar diode of space_charge_limited_diode with a boundary release of {_LOAD:g} x the '
                     'limiting current (evenly spaced paths from rest, no damping, cpu) against the exact solution x '
                     '/ D = (1 - c) tau^2 + c tau^3, tau = t / T, c = theta - 2 = 0.2 theta^3 / 27, T = theta D / '
                     f'v(V0): the space-charge dip of V at half the gap ({_DIP_TOLERANCE:g} of the dip: charge even '
                     f'within an element), the transit time ({_TRANSIT_TOLERANCE:g}) and the integral of space_charge '
                     f'= current x flight time ({_BALANCE_TOLERANCE:g}, single precision). error = the worst '
                     'deviation over its tolerance.'),
        specs=lambda: {'planar': _diode_spec('planar', 'fixed', 1.0, 1e-5)},
        check=_check_below_limit),
)
