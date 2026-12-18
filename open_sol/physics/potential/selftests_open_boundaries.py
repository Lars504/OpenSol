"""Analytic self-tests of the open boundaries of the potential types (open_boundaries.py): an isolated sphere at 1 V in
an infinite-element layer (electrostatics, axisymmetric triangles: C = 2 pi eps0 a of the half model), a periodic
parallel-plate cell with dielectric columns across the periodic cut (electrostatics, planar triangles: between two
plates, and with the upper plate replaced by a cartesian layer at a finite pole distance) and a sphere in a lossy
medium (electric_currents_ac, axisymmetric triangles: Y = 2 pi a (sigma + j omega eps0 eps) of the half model, the
layer's share of joule_loss / electric_energy) and, for electric_currents_transient, the same sphere charged by a
constant current (C = tau G, also in the stretched layer, makes phi_n = a_n phi_DC exactly: the backward-Euler
recursion of a_n) plus the periodic column cell switched onto a voltage (uniform field per column: exact). Specs built
fresh, cpu backend, Automatic solvers; registered by definition (electrostatics cases), definition_ac (the AC case)
and definition_transient (the transient case)."""
import math

from ...core.constants import EPS0, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_ac import _admittivity, _derived, _spec, _terminal
from .selftests_transient import _derived as _transient_derived, _spec as _transient_spec, _table as _transient_table

_ELECTROSTATICS = 'electrostatics'   # physics name and type

# Sphere layout (both sphere cases): radius a centred at the origin of an axisymmetric (r, z) window [0, 2.4 a]^2 (the
# half model z >= 0: z = 0 insulating, an exact symmetry of the sphere), the spherical layer 1.6 a .. 2.2 a about the
# origin (pole_distance 0: its outer surface at infinity, the window corner beyond it held at 0 V), P2 triangles 0.1 a.
_RADIUS = 1e-3                     # m, a
_HALF = 2.4 * _RADIUS              # m, window side
_LAYER = (1.6 * _RADIUS, 2.2 * _RADIUS)   # m, inner / outer radius of the spherical layer
_ELEMENT = 0.1 * _RADIUS           # m, uniform triangles
_SPHERE_TOLERANCE = 5e-3           # relative: faceted outline (chord sagitta h^2 / 8 a), P2 in the rational layer map

# Periodic cell: width W (x, periodic x_lo -> x_hi), plate gap h; eps_dc 4 columns on x in [0, W / 4] and [3 W / 4, W]
# (one column split by the periodic cut), vacuum between; the lower plate (y_lo) at 1 V. 'plates': the upper plate
# (y_hi) at 0 V: each column holds a uniform field, exact in P2 (a discrete identity). 'open': the window grows by a
# cartesian layer of depth w with pole_distance P = 3 w, columns through it: its outer surface is a grounded plate at
# w P / (P - w) = 1.5 w beyond the inner one.
_CELL_WIDTH = 1e-3                 # m, W
_GAP = 1e-3                        # m, h
_LAYER_DEPTH = 0.5e-3              # m, w
_POLE = 3.0 * _LAYER_DEPTH         # m, P
_CELL_ELEMENT = 5e-5               # m, uniform triangles (every column edge and the layer face on a node line)
_COLUMN_EPS = 4.0
_CELL_EXACT = 1e-6                 # relative (host direct solve, float64 reactions)
_CELL_LAYER_TOLERANCE = 2e-3       # relative: P2 across the rational depth map s P / (P - s)

# AC sphere: lossy medium everywhere (sigma ~ omega eps0 eps at the frequency)
_AC_SIGMA, _AC_EPS = 1e-3, 80.0
_AC_FREQUENCY = 2e5                # Hz

# Transient sphere: the AC medium, a constant current I into the sphere from rest, backward Euler, 5 steps per tau
# (tau = eps0 eps / sigma), duration 2 tau. Transient cell: the periodic plate cell ('plates' layout) with conducting
# columns (sigma, eps_c) and an insulating gap (sigma 0, eps 1), the y_lo terminal switched to 1 V from rest, BDF2.
_TR_CURRENT = 1e-3                 # A (whole ring of the half model)
_TR_STEPS_PER_TAU, _TR_TAUS = 5, 2.0
_TR_EXACT = 1e-8                   # relative: phi_n = a_n phi_DC (float64 solves and sums only)
_TR_CELL_SIGMA = 1e-3              # S/m in the columns
_TR_CELL_ELEMENT = 1.25e-4         # m (column edges and plates on node lines)
_TR_CELL_STEP, _TR_CELL_STEPS = 1e-9, 4   # s, steps


# ---- shared geometry ----
def _circle(name, radius):
    return GeometrySpec(name, 'circle', {'cx': 0.0, 'cy': 0.0, 'r': radius})


def _spherical_layer():
    """Geometry 'layer' = circle(2.2 a) - circle(1.6 a) about the origin, and its infinite_elements feature."""
    geometry = [_circle('layer_outer', _LAYER[1]), _circle('layer_hole', _LAYER[0]),
                GeometrySpec('layer', 'difference', {'base': 'layer_outer', 'subtract': ['layer_hole']})]
    return geometry, FeatureSpec('open_space', 'infinite_elements', ['layer'],
                                 {'geometry_type': 'spherical', 'center_x': 0.0, 'center_y': 0.0})


def _electrostatics_model(title, size, features, materials, geometry, settings, mesh_size):
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_ELECTROSTATICS, _ELECTROSTATICS, settings={'discretization': 'quadratic', **settings},
                             features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=mesh_size)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


# ---- electrostatics: isolated sphere ----
def _sphere_spec():
    """Terminal 'sphere' at 1 V (every node of its elements), capacitance_matrix 'C' (the reference: infinity)."""
    geometry, layer = _spherical_layer()
    return _electrostatics_model(
        'Self-test: isolated sphere in an infinite-element layer (electrostatics, axisymmetric)', (_HALF, _HALF),
        [FeatureSpec('sphere', 'terminal', ['sphere'], {'voltage': 1.0}), layer,
         FeatureSpec('C', 'capacitance_matrix', [], {'convention': 'maxwell'})],
        [MaterialSpec('vacuum', properties={'eps_dc': 1.0}, selection=['all'])],
        [_circle('sphere', _RADIUS), *geometry], {'geometry': 'axisymmetric'}, _ELEMENT)


def _check_sphere(results_by_name):
    """Held charge of the 1 V sphere and its 1 x 1 Maxwell capacitance against 2 pi eps0 a (the half model)."""
    results = results_by_name['sphere']
    expected = 2.0 * math.pi * EPS0 * _RADIUS
    checks = SubChecks()
    checks.add_relative('sphere_charge', results.result(_ELECTROSTATICS, 'sphere')['charge'], expected,
                        _SPHERE_TOLERANCE)
    matrix = results.result(_ELECTROSTATICS, 'C')['capacitance']
    checks.add_relative('sphere_capacitance', matrix[0][0], expected, _SPHERE_TOLERANCE)
    return checks.result(expected_capacitance=expected)


# ---- electrostatics: periodic plate cell ----
def _column(name, x0, x1, height):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x1, 'y1': height})


def _cell_spec(run):
    """'plates' or 'open' (module comment); periodic_condition 'cut' (x_lo -> x_hi), voltage 'bottom' on y_lo."""
    open_run = run == 'open'
    height = _GAP + (_LAYER_DEPTH if open_run else 0.0)
    geometry = [_column('column_cut_lo', 0.0, 0.25 * _CELL_WIDTH, height),
                _column('column_cut_hi', 0.75 * _CELL_WIDTH, _CELL_WIDTH, height)]
    features = [FeatureSpec('cut', 'periodic_condition', ['x_hi'], {'source_face': 'x_lo'}),
                FeatureSpec('bottom', 'voltage', ['y_lo'], {'voltage': 1.0})]
    if open_run:
        geometry.append(GeometrySpec('layer', 'rectangle', {'x0': 0.0, 'y0': _GAP, 'x1': _CELL_WIDTH, 'y1': height}))
        features.append(FeatureSpec('open_space', 'infinite_elements', ['layer'],
                                    {'geometry_type': 'cartesian', 'center_x': 0.5 * _CELL_WIDTH, 'center_y': 0.0,
                                     'pole_distance': _POLE}))
    else:
        features.append(FeatureSpec('top', 'voltage', ['y_hi'], {'voltage': 0.0}))
    return _electrostatics_model(
        f'Self-test: periodic plate cell with dielectric columns ({run}, electrostatics)', (_CELL_WIDTH, height),
        features, [MaterialSpec('vacuum', properties={'eps_dc': 1.0}, selection=['all']),
                   MaterialSpec('column', properties={'eps_dc': _COLUMN_EPS},
                                selection=['column_cut_lo', 'column_cut_hi'])],
        geometry, {}, _CELL_ELEMENT)


def _check_cell(results_by_name):
    """Charge per metre of the 1 V plate: eps0 (eps_c W / 2 + W / 2) / d, d = h ('plates') or h + w P / (P - w)
    ('open')."""
    checks = SubChecks()
    permittance = EPS0 * (float32_value(_COLUMN_EPS) + 1.0) * 0.5 * _CELL_WIDTH
    distances = {'plates': _GAP, 'open': _GAP + _LAYER_DEPTH * _POLE / (_POLE - _LAYER_DEPTH)}
    tolerances = {'plates': _CELL_EXACT, 'open': _CELL_LAYER_TOLERANCE}
    for run, distance in distances.items():
        charge = results_by_name[run].result(_ELECTROSTATICS, 'bottom')['charge']
        checks.add_relative(f'{run}_charge', charge, permittance / distance, tolerances[run])
    return checks.result(distances=distances)


# ---- electric_currents_ac: sphere in a lossy medium ----
def _ac_sphere_spec():
    """Terminal 'drive' at 1 V on the sphere outline, the medium everywhere, no ground: infinity is the reference."""
    geometry, layer = _spherical_layer()
    return _spec('AC currents: sphere in a lossy medium, infinite-element layer (axisymmetric triangles)',
                 (_HALF, _HALF), [FeatureSpec('drive', 'terminal', ['sphere'], {'drive': 'voltage', 'voltage': 1.0}),
                                  layer],
                 MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT),
                 [MaterialSpec('medium', properties={'sigma_dc': _AC_SIGMA, 'eps_dc': _AC_EPS}, selection=['all'])],
                 geometry=[_circle('sphere', _RADIUS), *geometry],
                 settings={'frequency': _AC_FREQUENCY, 'discretization': 'quadratic', 'geometry': 'axisymmetric'})


def _check_ac_sphere(results_by_name):
    """Y = 2 pi a (sigma + j omega eps0 eps); the terminal power = joule_loss = pi a sigma |V|^2 (half model, peak
    phasors) and electric_energy = pi a eps0 eps |V|^2 / 2, both including the layer's share."""
    results = results_by_name['sphere']
    expected = 2.0 * math.pi * _RADIUS * _admittivity(_AC_SIGMA, _AC_EPS, _AC_FREQUENCY)
    voltage, current, power = _terminal(results, 'drive')
    admittance = current / voltage
    checks = SubChecks()
    checks.add_error('admittance', abs(admittance - expected) / abs(expected), _SPHERE_TOLERANCE,
                     measured=[admittance.real, admittance.imag], expected=[expected.real, expected.imag])
    square = abs(voltage) ** 2
    joule = _derived(results, 'joule_loss')
    checks.add_relative('power_identity', power, joule, _SPHERE_TOLERANCE)
    checks.add_relative('joule_loss', joule, math.pi * _RADIUS * float32_value(_AC_SIGMA) * square, _SPHERE_TOLERANCE)
    checks.add_relative('electric_energy', _derived(results, 'electric_energy'),
                        0.5 * math.pi * _RADIUS * EPS0 * float32_value(_AC_EPS) * square, _SPHERE_TOLERANCE)
    return checks.result(expected_admittance=[expected.real, expected.imag])


# ---- electric_currents_transient: sphere charged by a current; periodic column cell ----
def _tau():
    return EPS0 * float32_value(_AC_EPS) / float32_value(_AC_SIGMA)


def _transient_sphere_spec():
    """Terminal 'drive' (current) on the sphere outline, the medium everywhere, no ground (infinity is the
    reference)."""
    geometry, layer = _spherical_layer()
    tau = _tau()
    return _transient_spec(
        'Transient currents: sphere charged by a current, infinite-element layer (axisymmetric triangles)',
        (_HALF, _HALF), [FeatureSpec('drive', 'terminal', ['sphere'], {'drive': 'current', 'current': _TR_CURRENT}),
                         layer],
        MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT),
        [MaterialSpec('medium', properties={'sigma_dc': _AC_SIGMA, 'eps_dc': _AC_EPS}, selection=['all'])],
        [_circle('sphere', _RADIUS), *geometry],
        {'time_step': tau / _TR_STEPS_PER_TAU, 'time_scheme': 'backward_euler', 'discretization': 'quadratic',
         'geometry': 'axisymmetric'}, _TR_TAUS * tau)


def _transient_cell_spec():
    """The 'plates' cell of _cell_spec as electric_currents_transient: terminal 'bottom' (y_lo, 1 V from rest), ground
    'top' (y_hi), periodic_condition 'cut' (x_lo -> x_hi)."""
    geometry = [_column('column_cut_lo', 0.0, 0.25 * _CELL_WIDTH, _GAP),
                _column('column_cut_hi', 0.75 * _CELL_WIDTH, _CELL_WIDTH, _GAP)]
    features = [FeatureSpec('cut', 'periodic_condition', ['x_hi'], {'source_face': 'x_lo'}),
                FeatureSpec('bottom', 'terminal', ['y_lo'], {'drive': 'voltage', 'voltage': 1.0}),
                FeatureSpec('top', 'ground', ['y_hi'])]
    materials = [MaterialSpec('gap', properties={'eps_dc': 1.0}, selection=['all']),
                 MaterialSpec('column', properties={'sigma_dc': _TR_CELL_SIGMA, 'eps_dc': _COLUMN_EPS},
                              selection=['column_cut_lo', 'column_cut_hi'])]
    return _transient_spec('Transient currents: periodic column cell switched onto 1 V', (_CELL_WIDTH, _GAP), features,
                           MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_TR_CELL_ELEMENT),
                           materials, geometry, {'time_step': _TR_CELL_STEP, 'time_scheme': 'bdf2',
                                                 'discretization': 'quadratic'},
                           _TR_CELL_STEPS * _TR_CELL_STEP)


def _check_transient(results_by_name):
    """Sphere: with C = tau G (homogeneous medium, the layer stretched alike) the potential is a_n phi_DC with the
    backward-Euler recursion a_n = (1 + r a_n-1) / (1 + r), r = tau / dt_n, on the run's own times: the terminal
    voltage ratios V_n / V_N and the conduction share of the current against a_n (exact), the total current I at every
    step, V_N against a_N I / (2 pi sigma a) (the half model's DC resistance to infinity), joule_loss = V_N x its
    conduction current and electric_energy = tau / 2 joule_loss (exact identities: the exterior included). Cell: the
    terminal current (G + C / dt_1) V0 at the first step and G V0 after (G, C of the columns and the gap, uniform field:
    exact), the ground current its negative."""
    checks = SubChecks()
    tau = _tau()
    times, table = _transient_table(results_by_name['sphere'], 'drive')
    levels = [0.0]
    for n in range(1, len(times)):
        ratio = tau / (times[n] - times[n - 1])
        levels.append((1.0 + ratio * levels[-1]) / (1.0 + ratio))
    voltages, final = table['voltage'], levels[-1]
    checks.add_error('sphere_voltage_shape', max(abs(v / voltages[-1] - a / final)
                                                 for v, a in zip(voltages[1:], levels[1:])), _TR_EXACT,
                     steps=len(times) - 1)
    checks.add_error('sphere_conduction_share', max(abs(c / _TR_CURRENT - a) for c, a in
                                                    zip(table['conduction_current'][1:], levels[1:])), _TR_EXACT)
    checks.add_error('sphere_current', max(abs(c / _TR_CURRENT - 1.0) for c in table['current'][1:]), _TR_EXACT)
    resistance = 1.0 / (2.0 * math.pi * float32_value(_AC_SIGMA) * _RADIUS)
    checks.add_relative('sphere_voltage', voltages[-1], final * _TR_CURRENT * resistance, _SPHERE_TOLERANCE)
    results = results_by_name['sphere']
    joule = _transient_derived(results, 'joule_loss')
    checks.add_relative('sphere_joule_loss', joule, voltages[-1] * table['conduction_current'][-1], _TR_EXACT)
    checks.add_relative('sphere_electric_energy', _transient_derived(results, 'electric_energy'), 0.5 * tau * joule,
                        _TR_EXACT)
    times, table = _transient_table(results_by_name['cell'], 'bottom')
    _, ground = _transient_table(results_by_name['cell'], 'top')
    half = 0.5 * _CELL_WIDTH / _GAP   # per metre of depth (thickness 1 m), per material half of the width
    conductance = float32_value(_TR_CELL_SIGMA) * half
    capacitance = EPS0 * (float32_value(_COLUMN_EPS) + 1.0) * half
    expected = [0.0, conductance + capacitance / (times[1] - times[0])] + [conductance] * (len(times) - 2)
    scale = max(expected)
    checks.add_error('cell_current', max(abs(a - b) for a, b in zip(table['current'], expected)) / scale, _CELL_EXACT,
                     steps=len(times) - 1)
    checks.add_error('cell_current_balance', max(abs(a + b) for a, b in zip(table['current'], ground['current']))
                     / scale, _CELL_EXACT)
    return checks.result(tau=tau, final_level=final)


_SPHERE_LAYOUT = (f'sphere radius a = {_RADIUS * 1e3:g} mm at the origin of the axisymmetric window [0, '
                  f'{_HALF / _RADIUS:g} a]^2 (the half model z >= 0; z = 0 insulating, an exact symmetry), spherical '
                  f'infinite-element layer {_LAYER[0] / _RADIUS:g} a .. {_LAYER[1] / _RADIUS:g} a (pole_distance 0), '
                  f'P2 triangles of {_ELEMENT / _RADIUS:g} a')

OPEN_BOUNDARY_SELFTEST_CASES = (
    SelfTestCase(
        name='potential_infinite_sphere_capacitance',
        label='Electrostatics on triangles: infinite elements, isolated sphere (axisymmetric)',
        description=(f'An isolated sphere at 1 V in open space: {_SPHERE_LAYOUT}; a terminal on the sphere and a '
                     'capacitance_matrix (Maxwell, reference = the ground at infinity). The held charge and the 1 x 1 '
                     'matrix against C = 2 pi eps0 a (half of 4 pi eps0 a), relative tolerance '
                     f'{_SPHERE_TOLERANCE:g}.'),
        specs=lambda: {'sphere': _sphere_spec()}, check=_check_sphere),
    SelfTestCase(
        name='potential_periodic_plate_cell',
        label='Electrostatics on triangles: periodic plate cell, cartesian layer at a finite pole',
        description=(f'A planar cell {_CELL_WIDTH * 1e3:g} mm wide (periodic_condition x_lo -> x_hi) with eps_dc '
                     f'{_COLUMN_EPS:g} columns on x in [0, W / 4] and [3 W / 4, W] (one column split by the cut), '
                     f'vacuum between, the y_lo plate at 1 V, P2 triangles of {_CELL_ELEMENT * 1e6:g} um. Run '
                     f"'plates': the y_hi plate at 0 V a gap h = {_GAP * 1e3:g} mm above (uniform field per column: a "
                     f"discrete identity, tolerance {_CELL_EXACT:g}); run 'open': the window grows by a cartesian "
                     f'infinite-element layer of depth w = {_LAYER_DEPTH * 1e3:g} mm, pole_distance P = 3 w, columns '
                     'through it, so its outer surface is a grounded plate w P / (P - w) beyond the inner one '
                     f'(tolerance {_CELL_LAYER_TOLERANCE:g}). Charge per metre of the lower plate against eps0 (eps_c '
                     'W / 2 + W / 2) / d, d = h or h + w P / (P - w).'),
        specs=lambda: {run: _cell_spec(run) for run in ('plates', 'open')}, check=_check_cell),
)

OPEN_BOUNDARY_TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_transient_open_boundaries',
        label='Electric currents in time: infinite-element sphere charged by a current, periodic column cell',
        description=(f'Run sphere: a current terminal ({_TR_CURRENT:g} A) on a sphere in a lossy medium (sigma_dc '
                     f'{_AC_SIGMA:g} S/m, eps_dc {_AC_EPS:g}), no ground (the layer grounds infinity), from rest, '
                     f'backward Euler, {_TR_STEPS_PER_TAU} steps per tau = eps0 eps / sigma for {_TR_TAUS:g} tau: '
                     f'{_SPHERE_LAYOUT}. Homogeneous medium: C = tau G, also in the stretched layer, so phi_n = a_n '
                     'phi_DC exactly (a_n the backward-Euler recursion): the terminal voltage shape, the conduction '
                     'share a_n of the current and the total current I, joule_loss = V I_cond and electric_energy = '
                     f'tau / 2 joule_loss (exterior included) within {_TR_EXACT:g}; V at the end against a_N I / (2 '
                     f'pi sigma a) within {_SPHERE_TOLERANCE:g} (the current to infinity closes the conservation '
                     'check). Run cell: the periodic plate cell (x_lo -> x_hi, columns split by the cut) with '
                     f'sigma_dc {_TR_CELL_SIGMA:g} S/m, eps_dc {_COLUMN_EPS:g} columns and an insulating gap (eps_dc '
                     '1), the y_lo terminal switched to 1 V from rest, ground on y_hi, BDF2, {_TR_CELL_STEPS} steps of '
                     f'{_TR_CELL_STEP:g} s, P2 triangles of {_TR_CELL_ELEMENT * 1e6:g} um: the terminal current (G + '
                     'C / dt) V at the first step, G V after, and the ground current its negative (uniform field per '
                     f'column: exact within {_CELL_EXACT:g}).'),
        specs=lambda: {'sphere': _transient_sphere_spec(), 'cell': _transient_cell_spec()},
        check=_check_transient),
)

OPEN_BOUNDARY_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_ac_infinite_sphere',
        label='Electric currents AC axisymmetric: infinite elements, sphere in a lossy medium',
        description=(f'A 1 V terminal on a sphere in a lossy medium (sigma_dc {_AC_SIGMA:g} S/m, eps_dc {_AC_EPS:g}) at '
                     f'{_AC_FREQUENCY:g} Hz, no ground (the infinite-element layer grounds infinity): '
                     f'{_SPHERE_LAYOUT}. The admittance against Y = 2 pi a (sigma + j omega eps0 eps) (half of 4 pi '
                     'a), joule_loss = the terminal power = pi a sigma |V|^2 and electric_energy = pi a eps0 eps |V|^2 '
                     f'/ 2 (each with the layer share), relative tolerance {_SPHERE_TOLERANCE:g}.'),
        specs=lambda: {'sphere': _ac_sphere_spec()}, check=_check_ac_sphere),
)
