"""Self-tests of the Curie law (curie.py, coupling heat_magnetic_curie of coupling/definitions_curie.py): the law and
the scaled B-H table evaluations without a run (against tables rebuilt with the scaled magnetisation), a winding pair
around a linear core in magnetostatics on P2 triangles held at a uniform temperature by a heat physics (the core field,
so the winding's inductance, from the iron value through the Curie law to the air value above T_c), a permanent
magnet in an ideal-iron circuit (perfect magnetic conductor faces) of magnetic_fields_transient whose flux density
follows B_r(T) = B_r0 (1 + alpha_Br (T - T_ref)) from the first step on and drops to the floor above T_c, the
induction heating of a conducting iron slab under a surface field in magnetic_fields_ac on P2 triangles with boundary
layers (surface impedance against the skin-depth closed form below and above T_c), and an iron box in a uniform
applied field in magnetostatics_3d on Kuhn tetrahedra (B = mu_r(T) B_ext). Registered by coupling/definitions_curie."""
import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, last_value, no_runs
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshBoundaryLayerSpec, MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests import _Y_MIRROR_FACTOR, MAGNETOSTATICS_TYPE_NAME, _scalar_value, _table_rows
from .selftests_3d import MAGNETOSTATICS_3D_TYPE_NAME
from .selftests_ac import MAGNETIC_AC_TYPE_NAME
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
# sheets, linear in the core), so the core B_y = (A(x_a) - A(x_b)) / (x_b - x_a) of two points inside the core is exact
# up to float32 storage (the published B is averaged to the nodes, mixing the core's with the sheets' at its edges).
# (Insulation on both x faces would force zero net flux, a return path through the air.)
_CORE_SIZE, _CORE_ELEMENT = (1e-3, 5e-5), 2.5e-5   # m: 40 x 2 squares, every edge on an element edge
_GO, _CORE, _RETURN = (0.2e-3, 0.3e-3), (0.3e-3, 0.7e-3), (0.7e-3, 0.8e-3)   # m, x ranges
_DENSITY = 1e6                    # A/m^2: H_y = J t = 100 A/m in the core
_CORE_LAW = {'mu_dc': 1000.0, 'curie_temperature': 1043.0, 'curie_reference_temperature': 300.0,
             'curie_exponent': 0.5}   # every value and temperature exact in float32
_CORE_TEMPERATURES = {'cold': 300.0, 'warm': 900.0, 'hot': 1100.0}   # K: the reference, below and above T_c
_CORE_PROBES = (0.35e-3, 0.65e-3)   # m: x of the A probes inside the core (on element nodes, at mid-height)
_CORE_TOLERANCE = 1e-6            # float32 field values


def _heat_physics(temperature, face='x_lo'):
    """Steady heat with `face` at T and the other faces insulated, no source: T uniform (the face is no magnetic
    mirror plane in any case, so no heat feature lies on one)."""
    return PhysicsSpec(_HEAT, _HEAT_TYPE, features=[
        FeatureSpec('wall', 'temperature', [face], {'temperature': temperature})])


def _rectangle(name, x_range, height):
    return GeometrySpec(name, 'rectangle', {'x0': x_range[0], 'y0': 0.0, 'x1': x_range[1], 'y1': height})


def _core_spec(temperature):
    length, height = _CORE_SIZE
    return ModelSpec(
        title=f'Self-test: Curie law, core of a winding pair at {temperature:g} K (magnetostatics)',
        domain=DomainSpec(size_x=length, size_y=height),
        geometry=[_rectangle('go', _GO, height), _rectangle('core', _CORE, height),
                  _rectangle('ret', _RETURN, height),
                  *(GeometrySpec(f'probe_{index}', 'point', {'x': x, 'y': 0.5 * height})
                    for index, x in enumerate(_CORE_PROBES))],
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
        derived_values=[DerivedValueSpec(f'A_{index}', 'A', operation='at', point=f'probe_{index}')
                        for index in range(len(_CORE_PROBES))])


def _core_permeability(temperature, law=_CORE_LAW):
    """mu_r at T of a material with the law's mu_dc and curie_* values as the writer stores it (float32): 1 + m(T)
    (mu_ref - 1), m = 0 above T_c (no Curie-Weiss constant)."""
    law = {key: float32_value(value) for key, value in law.items()}
    curie, reference = law['curie_temperature'], law['curie_reference_temperature']
    ratio = ((curie - temperature) / (curie - reference)) ** law['curie_exponent'] if temperature < curie else 0.0
    return float32_value(1.0 + ratio * (law['mu_dc'] - 1.0))


def _check_core(results_by_name):
    """Core B_y = -dA/dx (the two A probes) per run against mu0 mu_r(T) J t; hot / cold = 1 / mu_ref (the air value:
    the winding's inductance falls by the same ratio)."""
    checks = SubChecks()
    sheet = _DENSITY * (_GO[1] - _GO[0])   # A/m
    measured = {}
    for run, temperature in _CORE_TEMPERATURES.items():
        derived = results_by_name[run].summary()['derived']
        measured[run] = (float(derived['A_0']) - float(derived['A_1'])) / (_CORE_PROBES[1] - _CORE_PROBES[0])
        checks.add_relative(f'{run}_core_field', measured[run], MU0 * _core_permeability(temperature) * sheet,
                            _CORE_TOLERANCE, temperature=temperature)
    checks.add_relative('air_ratio', measured['hot'] / measured['cold'], 1.0 / _CORE_LAW['mu_dc'], _CORE_TOLERANCE)
    return checks.result(measured=measured)


# ---- magnetic_transient_curie_magnet: a magnet filling a perfect-magnetic-conductor box (H = 0, B = B_r(T)) ----
_MAGNET_SIZE, _MAGNET_ELEMENT = (4e-3, 4e-3), 1e-3   # m
_MAGNET = {'mu_dc': 1.05, 'remanence_x': 1.2, 'magnet_coercivity': 5e5, 'magnet_knee_width': 5e4,
           'curie_temperature': 583.0, 'curie_reference_temperature': 300.0,
           'remanence_temperature_coefficient': -0.0012, 'coercivity_temperature_coefficient': -0.006}
_MAGNET_HEAT = {'k': 9.0, 'rho': 7500.0, 'cp': 450.0}   # W/(m K), kg/m^3, J/(kg K): any (T is uniform and constant)
_MAGNET_TEMPERATURES = {'reference': 300.0, 'hot': 400.0, 'above': 700.0,   # K (exact in float32)
                        'transient_heat': 400.0}   # this one starts and stays there in transient heat, T0 = T
_MAGNET_STEP, _MAGNET_STEPS = 1e-3, 2   # s: the heat's start temperature reaches the first step (initial transfer)
_MAGNET_TOLERANCE = 1e-9          # of B_r0: H = 0 exactly, B = J(0) = B_r(T) of float32 values


def _magnet_spec(run):
    length, height = _MAGNET_SIZE
    temperature = _MAGNET_TEMPERATURES[run]
    heat = _heat_physics(temperature)
    if run == 'transient_heat':
        heat.settings.update(T0=temperature, time_mode='transient', time_step=_MAGNET_STEP)
    return ModelSpec(
        title=f'Self-test: Curie law, magnet remanence at {temperature:g} K (magnetic fields transient, {run})',
        domain=DomainSpec(size_x=length, size_y=height),
        geometry=[GeometrySpec('centre', 'point', {'x': 2.3e-3, 'y': 2.2e-3})],
        materials=[MaterialSpec('ndfeb', properties={**_MAGNET, **_MAGNET_HEAT}, selection=['all'])],
        physics=[heat,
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
    """Every step's B_x against B_r(T) and H_x = 0 per run (the first step too: the initial transfer)."""
    checks = SubChecks()
    scale = _MAGNET['remanence_x']
    for run, temperature in _MAGNET_TEMPERATURES.items():
        loop = results_by_name[run].result(_MAGNETIC, 'loop')
        flux, field = (np.asarray(values, dtype=np.float64) for values in (loop['series']['B_x'], loop['x']))
        checks.add(f'{run}_steps', flux.size == _MAGNET_STEPS, {'steps': int(flux.size)})
        expected = _magnet_remanence(temperature)
        checks.add_error(f'{run}_remanence', float(np.max(np.abs(flux - expected), initial=0.0)) / scale,
                         _MAGNET_TOLERANCE, measured=flux.tolist(), expected=expected, temperature=temperature)
        checks.add_error(f'{run}_field', float(np.max(np.abs(field), initial=0.0)) / _MAGNET['magnet_coercivity'],
                         _MAGNET_TOLERANCE)
    return checks.result()


# ---- magnetic_ac_curie_induction_slab: induction heating of an iron slab below / above T_c (1D layout in x) ----
# A current sheet J in air on [0, t] beside the symmetry face x_lo puts H_y = J t on the slab face x = t by Ampere,
# whatever the slab does; the slab [t, t + S] ends on magnetic insulation (A = 0) and the y faces are symmetry, so
# A = c sinh(k (t + S - x)) in the slab, k = (1 + j) / delta: surface impedance Z = j omega mu tanh(k S) / k (the half
# space (1 + j) / (sigma delta) within ~1e-3 at S / delta = 3.8 above T_c). Heat holds T on x_hi (x_lo is a magnetic
# mirror plane). P2 holds the sheet's quadratic A exactly; boundary layers resolve the skin below T_c (rows from 2 um,
# delta 76 um), the 200 um elements behind them the one above (delta 1.6 mm).
_INDUCTION_LAW = {**_CORE_LAW, 'sigma_dc': 1e7}   # S/m (float32-exact)
_INDUCTION_FREQUENCY = 1e4         # Hz
_INDUCTION_SHEET, _INDUCTION_SLAB, _INDUCTION_HEIGHT = 1e-4, 6e-3, 2e-4   # m: sheet t, slab S, slice height (= dx)
_INDUCTION_DENSITY = 1e6           # A/m^2: H0 = J t = 100 A/m
_INDUCTION_LAYERS = (2e-6, 1.1, 45)   # first [m], growth, rows: 2 .. 133 um over the first 1.44 mm of the slab
_INDUCTION_MIRROR = 2.0 * _Y_MIRROR_FACTOR   # symmetry x_lo, y_lo, y_hi: totals x 2 per plane
_LAW_TEMPERATURES = {'below': 900.0, 'above': 1100.0}   # K: mu_r 439.3 (core law) and 1 (exact in float32)
_INDUCTION_TOLERANCE = 1e-3        # relative R_s, X_s: P2 discretisation (rows <= 10 um over the first skin depth)


def _induction_spec(temperature):
    end = _INDUCTION_SHEET + _INDUCTION_SLAB
    first, growth, rows = _INDUCTION_LAYERS
    return ModelSpec(
        title=f'Self-test: Curie law, induction heating of an iron slab at {temperature:g} K (magnetic fields AC)',
        domain=DomainSpec(size_x=end, size_y=_INDUCTION_HEIGHT),
        geometry=[_rectangle('sheet', (0.0, _INDUCTION_SHEET), _INDUCTION_HEIGHT),
                  _rectangle('slab', (_INDUCTION_SHEET, end), _INDUCTION_HEIGHT)],
        materials=[MaterialSpec('background', properties={'k': 1.0}, selection=['all']),
                   MaterialSpec('iron', properties={**_INDUCTION_LAW, 'k': 1.0}, selection=['slab'])],
        physics=[_heat_physics(temperature, 'x_hi'),
                 PhysicsSpec(_MAGNETIC, MAGNETIC_AC_TYPE_NAME,
                             settings={'frequency': _INDUCTION_FREQUENCY, 'discretization': 'quadratic'},
                             features=[FeatureSpec('mirror', 'symmetry', ['x_lo', 'y_lo', 'y_hi']),
                                       FeatureSpec('back', 'magnetic_insulation', ['x_hi']),
                                       FeatureSpec('sheet', 'current_source', ['sheet'],
                                                   {'density': _INDUCTION_DENSITY})])],
        couplings=[CouplingSpec('curie', CURIE_COUPLING, _HEAT, _MAGNETIC)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_INDUCTION_HEIGHT,
                         boundary_layers=[MeshBoundaryLayerSpec('slab', first, growth, rows, 'inside', 'x_lo')])],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[_scalar_value('P', f'{_MAGNETIC}_eddy_loss'), _scalar_value('W', f'{_MAGNETIC}_energy')])


def _surface_impedance(temperature):
    """(Z [Ohm], delta [m]) of the slab at T: j omega mu tanh(k S) / k with the float32 mu_r(T) and sigma."""
    omega = 2.0 * np.pi * _INDUCTION_FREQUENCY
    mu = MU0 * _core_permeability(temperature, _INDUCTION_LAW)
    delta = float(np.sqrt(2.0 / (omega * mu * float32_value(_INDUCTION_LAW['sigma_dc']))))
    k = (1.0 + 1.0j) / delta
    return complex(1j * omega * mu * np.tanh(k * _INDUCTION_SLAB) / k), delta


def _check_induction(results_by_name):
    """Per run the surface resistance R_s = 2 P / H0^2 and reactance X_s = 4 omega W_slab / H0^2 per area of the
    unfolded slab face (eddy_loss and energy / (mirror factor x height); W_slab = energy less the sheet's mu0 J^2 t^3 /
    12) against Re / Im of Z; the details give R_s sigma delta (1 for the half space) and the below / above loss ratio
    (~ sqrt(mu_r) under the same H0: the induction heating the iron loses at T_c)."""
    checks = SubChecks()
    omega = 2.0 * np.pi * _INDUCTION_FREQUENCY
    field = _INDUCTION_DENSITY * _INDUCTION_SHEET
    area = _INDUCTION_MIRROR * _INDUCTION_HEIGHT
    sheet_energy = MU0 * _INDUCTION_DENSITY ** 2 * _INDUCTION_SHEET ** 3 / 12.0
    sigma = float32_value(_INDUCTION_LAW['sigma_dc'])
    losses = {}
    for run, temperature in _LAW_TEMPERATURES.items():
        derived = results_by_name[run].summary()['derived']
        loss, energy = float(derived['P']), float(derived['W'])
        impedance, delta = _surface_impedance(temperature)
        resistance = 2.0 * loss / (area * field ** 2)
        reactance = 4.0 * omega * (energy / area - sheet_energy) / field ** 2
        losses[run] = loss
        checks.add_relative(f'{run}_surface_resistance', resistance, impedance.real, _INDUCTION_TOLERANCE,
                            temperature=temperature, skin_depth=delta, half_space_ratio=resistance * sigma * delta)
        checks.add_relative(f'{run}_surface_reactance', reactance, impedance.imag, _INDUCTION_TOLERANCE)
    return checks.result(loss_ratio=losses['below'] / losses['above'])


# ---- magnetostatics_3d_curie_box: an iron box in a uniform applied field on Kuhn tetrahedra ----
# external_field holds phi_m = -B_ext . r / mu0 on every window face, so H = B_ext / mu0 in the uniform iron and B =
# mu_r(T) B_ext exactly (linear phi_m is in the element space). magnetic_fields_ac_3d and magnetic_fields_transient_3d
# read the same written arrays (materials_changed: mu_dc rebuilds their operators) and have no run of their own.
_BOX_CELL, _BOX_CELLS = 1e-4, 2   # m: 2 x 2 x 2 Kuhn cubes (48 tetrahedra)
_BOX_FIELD = 1e-3                 # T, applied B_x
_BOX_PROBE = (0.7e-4, 1.1e-4, 0.9e-4)   # m, inside one element (B is uniform anyway)
_BOX_TOLERANCE = 1e-6             # float32 mu_r and probe samples


def _box_spec(temperature):
    size = _BOX_CELLS * _BOX_CELL
    return ModelSpec(
        title=f'Self-test: Curie law, iron box in a uniform field at {temperature:g} K (magnetostatics 3D)',
        domain=DomainSpec(size_x=size, size_y=size, size_z=size),
        geometry=[GeometrySpec('centre', 'point', dict(zip('xyz', _BOX_PROBE)))],
        materials=[MaterialSpec('iron', properties={**_CORE_LAW, 'k': 1.0}, selection=['all'])],
        physics=[_heat_physics(temperature),
                 PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_3D_TYPE_NAME, settings={'discretization': 'linear'},
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   {'B_x': _BOX_FIELD, 'B_y': 0.0, 'B_z': 0.0}),
                                       FeatureSpec('probe', 'probe', ['centre'], {'component': 'B_abs'})])],
        couplings=[CouplingSpec('curie', CURIE_COUPLING, _HEAT, _MAGNETIC)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_BOX_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _check_box(results_by_name):
    """The B_abs probe per run against mu_r(T) B_ext (float32 mu_r)."""
    checks = SubChecks()
    for run, temperature in _LAW_TEMPERATURES.items():
        checks.add_relative(f'{run}_flux_density', last_value(results_by_name[run], _MAGNETIC, 'probe'),
                            _core_permeability(temperature) * _BOX_FIELD, _BOX_TOLERANCE, temperature=temperature)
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
                     'heat_magnetic_curie writes mu_dc. Core B_y = -dA/dx from A at x = '
                     f'{_CORE_PROBES} m (P2: exact) per run against mu0 (1 + m(T) (mu_dc - 1)) J t (float32 mu_r) at '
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
                     'x_lo at T holds T uniform (transient_heat: a transient one starting at T0 = T) and '
                     'heat_magnetic_curie scales the magnet arrays before the first step (initial transfer) and after '
                     f'each heat step; {_MAGNET_STEPS} steps. B_x of every step, the first included, against B_r0 (1 '
                     '+ alpha_Br (T - T_ref)) (float32) below T_c and B_r0 1e-6 above, H_x = 0, at '
                     f'{_MAGNET_TEMPERATURES} K; tolerance {_MAGNET_TOLERANCE:g}.'),
        specs=lambda: {run: _magnet_spec(run) for run in _MAGNET_TEMPERATURES},
        check=_check_magnet),
    SelfTestCase(
        name='magnetic_ac_curie_induction_slab',
        label='Curie law: induction heating of an iron slab below and above T_c (magnetic fields AC, heat)',
        description=('magnetic_fields_ac on P2 triangles, 1D layout in x: a current sheet '
                     f'{_INDUCTION_DENSITY:g} A/m^2 in air on [0, {_INDUCTION_SHEET * 1e3:g}] mm beside the symmetry '
                     f'face x_lo (H0 = J t on the slab face), an iron slab {_INDUCTION_SLAB * 1e3:g} mm thick '
                     f"(sigma_dc {_INDUCTION_LAW['sigma_dc']:g} S/m, {_CORE_TEXT}) to magnetic insulation on x_hi, "
                     f'symmetry y faces, f = {_INDUCTION_FREQUENCY:g} Hz; a {_INDUCTION_HEIGHT * 1e6:g} um slice of '
                     f'{_INDUCTION_HEIGHT * 1e6:g} um elements with {_INDUCTION_LAYERS[2]} boundary-layer rows on the '
                     f'slab face (first {_INDUCTION_LAYERS[0] * 1e6:g} um, growth {_INDUCTION_LAYERS[1]:g}). A steady '
                     'heat physics with x_hi at T holds T uniform and heat_magnetic_curie writes mu_dc. Per run the '
                     'surface resistance 2 P / H0^2 and reactance 4 omega W_slab / H0^2 per area of the unfolded face '
                     '(eddy_loss and energy over the mirror factor 8 x the height, less the sheet energy) against '
                     'j omega mu tanh(k S) / k, k = (1 + j) / delta, float32 mu_r(T) and sigma, at '
                     f'{_LAW_TEMPERATURES} K (delta 76 um below T_c, 1.6 mm above); tolerance '
                     f'{_INDUCTION_TOLERANCE:g} (P2 discretisation).'),
        specs=lambda: {run: _induction_spec(value) for run, value in _LAW_TEMPERATURES.items()},
        check=_check_induction),
    SelfTestCase(
        name='magnetostatics_3d_curie_box',
        label='Curie law: iron box in a uniform field (magnetostatics 3D on tetrahedra, heat)',
        description=(f'magnetostatics_3d, linear elements on {_BOX_CELLS} x {_BOX_CELLS} x {_BOX_CELLS} Kuhn cubes '
                     f'of {_BOX_CELL * 1e6:g} um filled with iron ({_CORE_TEXT}) in an external_field B_x = '
                     f'{_BOX_FIELD:g} T (held on every window face: H = B_ext / mu0 in the uniform iron); a steady '
                     'heat physics on the same tetrahedra with x_lo at T holds T uniform and heat_magnetic_curie '
                     'writes mu_dc. B_abs probe per run against mu_r(T) B_ext (float32 mu_r) at '
                     f'{_LAW_TEMPERATURES} K; tolerance {_BOX_TOLERANCE:g}. magnetic_fields_ac_3d and '
                     'magnetic_fields_transient_3d read the same written arrays.'),
        specs=lambda: {run: _box_spec(value) for run, value in _LAW_TEMPERATURES.items()},
        check=_check_box),
)
