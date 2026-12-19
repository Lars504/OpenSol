"""Self-tests of the Curie law (curie.py, coupling heat_magnetic_curie of coupling/definitions_curie.py): the law and
the scaled B-H table evaluations without a run (against tables rebuilt with the scaled magnetisation), a winding pair
around a linear core in magnetostatics on P2 triangles held at a uniform temperature by a heat physics (the core field,
so the winding's inductance, from the iron value through the Curie law to the air value above T_c), and a permanent
magnet in an ideal-iron circuit (perfect magnetic conductor faces) of magnetic_fields_transient whose flux density
follows B_r(T) = B_r0 (1 + alpha_Br (T - T_ref)) and drops to the floor above T_c. Registered by
coupling/definitions_curie."""
import numpy as np

from ...core.constants import MU0, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, no_runs
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests import MAGNETOSTATICS_TYPE_NAME, _table_rows
from .selftests_transient import TRANSIENT_TYPE_NAME

CURIE_COUPLING = 'heat_magnetic_curie'   # = coupling/definitions_curie.CURIE_COUPLING_NAME (not imported)
_HEAT, _MAGNETIC = 'heat', 'magnetic'
_HEAT_TYPE = 'heat'
_FLOOR = 1e-6                     # = curie.SCALE_FLOOR (the magnet values above T_c)

# ---- curie_law_tables (no run) ----
_LAW = {'curie': 1043.0, 'exponent': 0.36, 'reference': 293.15, 'weiss': 2.0}   # K, 1, K, K
_LAW_TOLERANCE = 1e-13            # closed forms of the law, float64
_TABLE_TOLERANCE = 1e-11          # scaled evaluation vs the rebuilt table (the same piecewise-linear curve)
_EFFECTIVE_TOLERANCE = 1e-5       # AC fundamental: log-log interpolation of the base grid (~1e-6) vs the exact one
_SCALES = (1.0, 0.6, 0.05, 0.0)


def _rebuilt_rows(rows, scale):
    """bh_curve rows with the magnetisation scaled at fixed H: B = mu0 H + s (B - mu0 H)."""
    return [[field, MU0 * field + scale * (flux - MU0 * field)] for field, flux in rows]


def _check_law(results_by_name):
    """m(T) and the (s, r, h) factors against their closed forms; scaled tabulated_curve_terms /
    tabulated_reluctivity against the rebuilt table at every scale (inside, at nodes, beyond the last row); the scaled
    'effective_curve' reluctivity against the exact fundamental of the rebuilt table at its H0."""
    from .ac_nonlinear import EffectiveTable, table_flux
    from .curie import CurieParameters, magnetization_ratio
    from .saturation import bh_curve, tabulated_curve_terms, tabulated_reluctivity

    checks = SubChecks()
    curie, exponent, reference, weiss = (_LAW[key] for key in ('curie', 'exponent', 'reference', 'weiss'))
    temperatures = np.array([250.0, reference, 700.0, 1042.0, curie, 1100.0, 2000.0])
    expected = np.where(temperatures < curie,
                        (np.maximum(curie - temperatures, 0.0) / (curie - reference)) ** exponent, 0.0)
    ratio = magnetization_ratio(temperatures, curie, exponent, reference)
    checks.add_error('magnetization_ratio', float(np.max(np.abs(ratio - expected))), _LAW_TOLERANCE)
    count = temperatures.size
    law = CurieParameters(np.full(count, curie), np.full(count, exponent), np.full(count, reference),
                          np.full(count, weiss), np.full(count, -0.0012), np.zeros(count), label='law')
    susceptibility = 999.0
    scale, remanence, coercivity = law.factors(temperatures, np.full(count, susceptibility))
    above = temperatures >= curie
    paramagnetic = np.minimum(weiss / np.where(temperatures > curie, temperatures - curie, 1.0) / susceptibility, 1.0)
    expected_scale = np.where(above, np.where(temperatures > curie, paramagnetic, 0.0), expected)
    checks.add_error('scale', float(np.max(np.abs(scale - expected_scale))), _LAW_TOLERANCE)
    expected_remanence = np.where(above, 0.0, np.maximum(1.0 - 0.0012 * (temperatures - reference), 0.0))
    checks.add_error('remanence_linear', float(np.max(np.abs(remanence - expected_remanence))), _LAW_TOLERANCE)
    checks.add_error('coercivity_follows_magnetization', float(np.max(np.abs(coercivity - expected))),
                     _LAW_TOLERANCE)
    checks.add_raises('reference_above_curie', lambda: CurieParameters([500.0], [0.36], [600.0], [0.0], [0.0], [0.0],
                                                                     label='law'))

    rows = _table_rows()
    base = bh_curve(rows)
    nodes = np.array([row[1] for row in rows])
    errors = {'secant': 0.0, 'differential': 0.0, 'energy': 0.0, 'reluctivity': 0.0, 'effective': 0.0}
    for scale_value in _SCALES:
        rebuilt = bh_curve(_rebuilt_rows(rows, scale_value))
        scaled_nodes = np.array([row[1] for row in _rebuilt_rows(rows, scale_value)])
        flux = np.concatenate((np.linspace(0.0, 1.3 * scaled_nodes[-1], 57), scaled_nodes,
                               scaled_nodes[-1] + np.array([1e-3, 0.5])))
        terms = tabulated_curve_terms(flux, base, np, np.full(flux.size, scale_value))
        reference_terms = tabulated_curve_terms(flux, rebuilt, np)
        for name, value, exact in zip(('secant', 'differential', 'energy'), terms, reference_terms):
            scale_of = np.maximum(np.abs(exact), 1e-300)
            errors[name] = max(errors[name], float(np.max(np.abs(value - exact) / scale_of)))
        fields = np.concatenate(([0.0], np.geomspace(1.0, 3.0 * rows[-1][0], 41)))
        relative = (tabulated_reluctivity(fields, base, np, np.full(fields.size, scale_value))
                    / tabulated_reluctivity(fields, rebuilt, np) - 1.0)
        errors['reluctivity'] = max(errors['reluctivity'], float(np.max(np.abs(relative))))
        peaks = np.geomspace(1e-3, 1.2 * max(nodes[-1], 1e-2), 23)
        effective = EffectiveTable(base).reluctivity(peaks, np.full(peaks.size, scale_value))
        fundamental = table_flux(effective * peaks, rebuilt)
        errors['effective'] = max(errors['effective'], float(np.max(np.abs(fundamental / peaks - 1.0))))
    for name in ('secant', 'differential', 'energy', 'reluctivity'):
        checks.add_error(f'table_{name}', errors[name], _TABLE_TOLERANCE)
    checks.add_error('effective_fundamental', errors['effective'], _EFFECTIVE_TOLERANCE)
    return checks.result(errors=errors)


# ---- magnetostatics_curie_core: a winding pair (current sheets +-J) around a linear core in the 1D layout ----
# Planar, insulation on x_lo (A = 0, the anchor), symmetry (field normal: H_y = 0) on x_hi and the y faces: no field
# outside the pair, between the sheets H_y = J t exactly, B_y = mu0 mu_r(T) J t; P2 holds A exactly (quadratic in the
# sheets, linear in the core), so the core mean is exact up to float32 storage. (Insulation on both x faces would force
# zero net flux, a return path through the air.)
_CORE_SIZE, _CORE_ELEMENT = (1e-3, 5e-5), 2.5e-5   # m: 40 x 2 squares, every edge on an element edge
_GO, _CORE, _RETURN = (0.2e-3, 0.3e-3), (0.3e-3, 0.7e-3), (0.7e-3, 0.8e-3)   # m, x ranges
_DENSITY = 1e6                    # A/m^2: H_y = J t = 100 A/m in the core
_CORE_LAW = {'mu_dc': 1000.0, 'curie_temperature': 1043.0, 'curie_reference_temperature': 300.0,
             'curie_exponent': 0.5}   # every value and temperature exact in float32
_CORE_TEMPERATURES = {'cold': 300.0, 'warm': 900.0, 'hot': 1100.0}   # K: the reference, below and above T_c
_CORE_TOLERANCE = 1e-6            # float32 field values


def _heat_physics(temperature):
    """Steady heat with x_lo at T and the other faces insulated, no source: T uniform (x_lo is no magnetic mirror
    plane in either case, so no heat feature lies on one)."""
    return PhysicsSpec(_HEAT, _HEAT_TYPE, features=[
        FeatureSpec('wall', 'temperature', ['x_lo'], {'temperature': temperature})])


def _rectangle(name, x_range, height):
    return GeometrySpec(name, 'rectangle', {'x0': x_range[0], 'y0': 0.0, 'x1': x_range[1], 'y1': height})


def _core_spec(temperature):
    length, height = _CORE_SIZE
    return ModelSpec(
        title=f'Self-test: Curie law, core of a winding pair at {temperature:g} K (magnetostatics)',
        domain=DomainSpec(size_x=length, size_y=height),
        geometry=[_rectangle('go', _GO, height), _rectangle('core', _CORE, height),
                  _rectangle('ret', _RETURN, height)],
        materials=[MaterialSpec('background', properties={'k': 1.0}, selection=['all']),
                   MaterialSpec('iron', properties={**_CORE_LAW, 'k': 1.0}, selection=['core'])],
        physics=[_heat_physics(temperature),
                 PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_TYPE_NAME, settings={'discretization': 'quadratic'},
                             features=[FeatureSpec('wall', 'magnetic_insulation', ['x_lo']),
                                       FeatureSpec('mirror', 'symmetry', ['x_hi', 'y_lo', 'y_hi']),
                                       FeatureSpec('go', 'current_source', ['go'], {'density': _DENSITY}),
                                       FeatureSpec('ret', 'current_source', ['ret'], {'density': -_DENSITY})])],
        couplings=[CouplingSpec('curie', CURIE_COUPLING, _HEAT, _MAGNETIC)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CORE_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('B_core', 'abs(B_y)', ['core'], 'mean')])


def _core_permeability(temperature):
    """mu_r of the core at T as the writer stores it (float32): 1 + m(T) (mu_ref - 1), m = 0 above T_c."""
    law = {key: float32_value(value) for key, value in _CORE_LAW.items()}
    curie, reference = law['curie_temperature'], law['curie_reference_temperature']
    ratio = ((curie - temperature) / (curie - reference)) ** law['curie_exponent'] if temperature < curie else 0.0
    return float32_value(1.0 + ratio * (law['mu_dc'] - 1.0))


def _check_core(results_by_name):
    """Core B_y per run against mu0 mu_r(T) J t; hot / cold = 1 / mu_ref (the air value: the winding's inductance
    falls by the same ratio)."""
    checks = SubChecks()
    sheet = _DENSITY * (_GO[1] - _GO[0])   # A/m
    measured = {}
    for run, temperature in _CORE_TEMPERATURES.items():
        measured[run] = float(results_by_name[run].summary()['derived']['B_core'])
        checks.add_relative(f'{run}_core_field', measured[run], MU0 * _core_permeability(temperature) * sheet,
                            _CORE_TOLERANCE, temperature=temperature)
    checks.add_relative('air_ratio', measured['hot'] / measured['cold'], 1.0 / _CORE_LAW['mu_dc'], _CORE_TOLERANCE)
    return checks.result(measured=measured)


# ---- magnetic_transient_curie_magnet: a magnet filling a perfect-magnetic-conductor box (H = 0, B = B_r(T)) ----
_MAGNET_SIZE, _MAGNET_ELEMENT = (4e-3, 4e-3), 1e-3   # m
_MAGNET = {'mu_dc': 1.05, 'remanence_x': 1.2, 'magnet_coercivity': 5e5, 'magnet_knee_width': 5e4,
           'curie_temperature': 583.0, 'curie_reference_temperature': 300.0,
           'remanence_temperature_coefficient': -0.0012, 'coercivity_temperature_coefficient': -0.006}
_MAGNET_TEMPERATURES = {'reference': 300.0, 'hot': 400.0, 'above': 700.0}   # K (exact in float32)
_MAGNET_STEP, _MAGNET_STEPS = 1e-3, 2   # s: the first step runs at the reference values (transfer after the heat)
_MAGNET_TOLERANCE = 1e-9          # of B_r0: H = 0 exactly, B = J(0) = B_r(T) of float32 values


def _magnet_spec(temperature):
    length, height = _MAGNET_SIZE
    return ModelSpec(
        title=f'Self-test: Curie law, magnet remanence at {temperature:g} K (magnetic fields transient)',
        domain=DomainSpec(size_x=length, size_y=height),
        geometry=[GeometrySpec('centre', 'point', {'x': 2.3e-3, 'y': 2.2e-3})],
        materials=[MaterialSpec('ndfeb', properties={**_MAGNET, 'k': 9.0}, selection=['all'])],
        physics=[_heat_physics(temperature),
                 PhysicsSpec(_MAGNETIC, TRANSIENT_TYPE_NAME,
                             settings={'time_step': _MAGNET_STEP, 'nonlinear_tolerance': 1e-12},
                             features=[FeatureSpec('faces', 'perfect_magnetic_conductor',
                                                   ['x_lo', 'x_hi', 'y_lo', 'y_hi']),
                                       FeatureSpec('loop', 'bh_loop', ['centre'], {'axis': 'x'})])],
        couplings=[CouplingSpec('curie', CURIE_COUPLING, _HEAT, _MAGNETIC)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_MAGNET_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _MAGNET_STEPS * _MAGNET_STEP}))


def _magnet_remanence(temperature):
    """B_r(T) as the writer stores it: float32(B_r0 max(1 + alpha_Br (T - T_ref), 1e-6)) below T_c, B_r0 1e-6 above."""
    law = {key: float32_value(value) for key, value in _MAGNET.items()}
    if temperature < law['curie_temperature']:
        ratio = max(1.0 + law['remanence_temperature_coefficient'] * (temperature
                                                                     - law['curie_reference_temperature']), _FLOOR)
    else:
        ratio = _FLOOR
    return float32_value(law['remanence_x'] * ratio)


def _check_magnet(results_by_name):
    """The last step's B_x against B_r(T) and H_x = 0 per run."""
    checks = SubChecks()
    scale = _MAGNET['remanence_x']
    for run, temperature in _MAGNET_TEMPERATURES.items():
        loop = results_by_name[run].result(_MAGNETIC, 'loop')
        flux, field = float(loop['series']['B_x'][-1]), float(loop['x'][-1])
        expected = _magnet_remanence(temperature)
        checks.add_error(f'{run}_remanence', abs(flux - expected) / scale, _MAGNET_TOLERANCE, measured=flux,
                         expected=expected, temperature=temperature)
        checks.add_error(f'{run}_field', abs(field) / _MAGNET['magnet_coercivity'], _MAGNET_TOLERANCE)
    return checks.result()


_CORE_TEXT = (f"mu_dc {_CORE_LAW['mu_dc']:g}, T_c {_CORE_LAW['curie_temperature']:g} K, T_ref "
              f"{_CORE_LAW['curie_reference_temperature']:g} K, beta {_CORE_LAW['curie_exponent']:g}")
CURIE_CASES = (
    SelfTestCase(
        name='curie_law_tables',
        label='Curie law: magnetisation ratio, magnet factors and scaled B-H tables',
        description=('curie.py and the scaled table evaluations without a model run: m(T) = ((T_c - T) / (T_c - '
                     f'T_ref))^beta, the scale with a Curie-Weiss tail and the linear remanence ratio ({_LAW}) against '
                     f'their closed forms ({_LAW_TOLERANCE:g}), T_ref >= T_c refused; for scales {_SCALES} the '
                     'scaled tabulated_curve_terms (secant, slope, energy) and tabulated_reluctivity of the '
                     'magnetostatics test table against the table rebuilt with B = mu0 H + s (B - mu0 H) '
                     f'({_TABLE_TOLERANCE:g}), and the scaled effective_curve reluctivity against the exact '
                     f'fundamental of the rebuilt table at its H0 ({_EFFECTIVE_TOLERANCE:g}).'),
        specs=no_runs, check=_check_law),
    SelfTestCase(
        name='magnetostatics_curie_core',
        label='Curie law: core of a winding pair from iron to air (magnetostatics, heat)',
        description=(f'magnetostatics on P2 triangles ({_CORE_ELEMENT * 1e6:g} um, 1D layout {_CORE_SIZE[0] * 1e3:g} '
                     f'x {_CORE_SIZE[1] * 1e3:g} mm, symmetry y faces) with current sheets +-{_DENSITY:g} A/m^2 at '
                     f'x = {_GO} and {_RETURN} m around a core ({_CORE_TEXT}); insulation on x_lo, symmetry on x_hi '
                     '(no field outside the pair); a steady heat physics with x_lo at T holds T uniform and '
                     'heat_magnetic_curie writes mu_dc. Core mean |B_y| per run against mu0 (1 + m(T) (mu_dc - 1)) '
                     'J t (float32 mu_r) at '
                     f'{_CORE_TEMPERATURES} K and hot / cold = 1 / mu_dc (the air value above T_c: the winding '
                     f'inductance follows the same ratio), tolerance {_CORE_TOLERANCE:g}.'),
        specs=lambda: {run: _core_spec(value) for run, value in _CORE_TEMPERATURES.items()},
        check=_check_core),
    SelfTestCase(
        name='magnetic_transient_curie_magnet',
        label='Curie law: magnet remanence with temperature (magnetic fields transient, heat)',
        description=(f'magnetic_fields_transient: a nonlinear magnet ({_MAGNET}) fills a '
                     f'{_MAGNET_SIZE[0] * 1e3:g} mm square of {_MAGNET_ELEMENT * 1e3:g} mm triangles with perfect '
                     'magnetic conductor faces (an ideal-iron circuit: H = 0, B = B_r); a steady heat physics with '
                     'x_lo at T holds T uniform and heat_magnetic_curie scales the magnet arrays after each heat '
                     f'step; {_MAGNET_STEPS} steps (the first at the reference values). The last B_x against B_r0 (1 + '
                     'alpha_Br (T - T_ref)) (float32) below T_c and B_r0 1e-6 above, H_x = 0, at '
                     f'{_MAGNET_TEMPERATURES} K; tolerance {_MAGNET_TOLERANCE:g}.'),
        specs=lambda: {run: _magnet_spec(value) for run, value in _MAGNET_TEMPERATURES.items()},
        check=_check_magnet),
)
