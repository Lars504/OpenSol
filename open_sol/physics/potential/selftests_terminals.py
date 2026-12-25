"""Analytic self-test of the terminal drives and matrices of electric_currents / electrostatics (definition_terminals):
a three-electrode chain (left at 1 V, a floating / charge-driven middle block, right at 0 V) on rectangular cells,
triangles and tetrahedra, against the series-capacitor / resistor closed forms; model runs read through feature results
(held tables, matrix tables, the subcircuit export) and scalar outputs. Also the reciprocity and passivity of the
capacitance, conductance and admittance (electric_currents_ac) matrices of three unequal conductors in a grounded box
on planar P2 triangles, against runs driving one conductor at a time. Registered by definition.register."""
import numpy as np

from ...core.constants import EPS0, FACES, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error, relative_error, with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_ac import CURRENTS_AC_TYPE_NAME

CURRENTS_TYPE_NAME = 'electric_currents'       # = definition.CURRENTS_TYPE_NAME (definition imports this module)
ELECTROSTATICS_TYPE_NAME = 'electrostatics'

# Chain along x (insulated y / z faces: 1D): electrode blocks 'left' [0, 0.1], 'middle' [0.45, 0.55] and 'right'
# [0.9, 1.0] mm over the full cross-section, material a on x < 0.5 mm and b beyond, so each 0.35 mm gap holds one
# material: link a = coefficient_a A / L, link b = coefficient_b A / L (A = the cross-section per m of depth in 2D, the
# 3D area). Every block edge lies on a cell edge (10 um cells) or a node plane (50 um elements), so the linear profiles
# are exact in the finite volumes and in P1 / P2: the closed forms are discrete identities up to the solve.
_LENGTH = 1e-3                     # m, x extent
_WIDTH = 1e-4                      # m, y extent (and z extent in 3D)
_BLOCKS = {'left': (0.0, 0.1e-3), 'middle': (0.45e-3, 0.55e-3), 'right': (0.9e-3, 1.0e-3)}
_INTERFACE = 0.5e-3                # m, material a | b (inside the middle block)
_GAP = 0.35e-3                     # m, each gap
_CELL = 1e-5                       # m, rectangular cells
_ELEMENT = 5e-5                    # m, triangles / tetrahedra
_SIGMA = (10.0, 30.0)              # S/m, materials a, b
_EPS = (2.0, 6.0)                  # eps_dc, materials a, b
_VOLTAGE = 1.0                     # V on left, 0 V on right
_CHARGE = {False: 5e-12, True: 5e-16}   # C/m (2D) / C (3D) on the charge-driven middle block
_NAMES = ('left', 'middle', 'right')
_CG_RUN = 'tetrahedra_cg'          # the tetrahedra by CG: no matrix column may keep the rounding of the one before
_RUNS = {'tensor': None, 'triangles': TRIANGLE_MESH, 'tetrahedra': TETRAHEDRON_MESH,   # run -> mesh kind
         _CG_RUN: TETRAHEDRON_MESH}
# exact discrete identities: the float64 CG to 1e-12 (x a condition number ~1e4) on cells, the direct solve on
# elements, float32 eps0 eps_dc (~3e-8)
_TOLERANCE = 1e-6


def _box(name, x0, x1, three_d):
    if three_d:
        return GeometrySpec(name, 'box', {'x0': x0, 'y0': 0.0, 'z0': 0.0, 'x1': x1, 'y1': _WIDTH, 'z1': _WIDTH})
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x1, 'y1': _WIDTH})


def chain_spec(mesh_kind=None) -> ModelSpec:
    """Twin chain (electric_currents + electrostatics, uncoupled, cpu): terminals left (1 V), middle (currents:
    floating, electrostatics: charge _CHARGE), right (0 V); conductance_matrix 'G' (maxwell) and capacitance_matrix
    'C' (mutual); derived V_floating / V_charged = the voltage_middle scalars. mesh_kind None: 10 um rectangular cells
    (float64 CG); triangles (P2) / tetrahedra (builtin Kuhn, P1): 50 um elements (host direct)."""
    three_d = mesh_kind == TETRAHEDRON_MESH
    geometry = [_box(name, x0, x1, three_d) for name, (x0, x1) in _BLOCKS.items()]
    geometry += [_box('half_a', 0.0, _INTERFACE, three_d), _box('half_b', _INTERFACE, _LENGTH, three_d)]
    settings = {'discretization': 'linear'} if three_d else {}
    if mesh_kind is None:
        mesh = MeshSpec(mode='uniform', dx=_CELL)
    else:
        mesh = MeshSpec(name=mesh_kind, kind=mesh_kind, mode='uniform', dx=_ELEMENT,
                        **({'mesher': 'builtin'} if three_d else {}))

    def physics(name, type_name, middle, matrix, convention):
        return PhysicsSpec(name, type_name, settings=dict(settings), features=[
            FeatureSpec('left', 'terminal', ['left'], {'voltage': _VOLTAGE}),
            FeatureSpec('middle', 'terminal', ['middle'], middle),
            FeatureSpec('right', 'terminal', ['right'], {'voltage': 0.0}),
            FeatureSpec(matrix[0], matrix[1], [], {'convention': convention})])

    spec = ModelSpec(
        title=f"Self-test: floating / charge-driven electrode chain and terminal matrices ({mesh_kind or 'cells'})",
        domain=DomainSpec(size_x=_LENGTH, size_y=_WIDTH, size_z=_WIDTH if three_d else None),
        geometry=geometry,
        materials=[MaterialSpec('material_a', properties={'sigma_dc': _SIGMA[0], 'eps_dc': _EPS[0]},
                                selection=['half_a']),
                   MaterialSpec('material_b', properties={'sigma_dc': _SIGMA[1], 'eps_dc': _EPS[1]},
                                selection=['half_b'])],
        physics=[physics('currents', CURRENTS_TYPE_NAME, {'drive': 'floating'}, ('G', 'conductance_matrix'),
                         'maxwell'),
                 physics('electrostatics', ELECTROSTATICS_TYPE_NAME, {'drive': 'charge', 'charge': _CHARGE[three_d]},
                         ('C', 'capacitance_matrix'), 'mutual')],
        meshes=[mesh],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('V_floating', 'currents_voltage_middle', [], 'mean'),
                        DerivedValueSpec('V_charged', 'electrostatics_voltage_middle', [], 'mean')])
    return with_exact_cg(spec) if mesh_kind is None else spec


def _chain_runs():
    runs = {run: chain_spec(kind) for run, kind in _RUNS.items()}
    with_exact_cg(runs[_CG_RUN])
    return runs


def _expected(three_d):
    """{kind: (link a, link b, middle potential, held fluxes left / middle / right, Maxwell matrix)}."""
    area = _WIDTH * (_WIDTH if three_d else 1.0)
    expected = {}
    for kind, (a, b), target in (('currents', _SIGMA, 0.0), ('electrostatics', _EPS, _CHARGE[three_d])):
        scale = EPS0 if kind == 'electrostatics' else 1.0
        link_a, link_b = scale * a * area / _GAP, scale * b * area / _GAP
        middle = (target + link_a * _VOLTAGE) / (link_a + link_b)   # floating: target 0
        fluxes = (link_a * (_VOLTAGE - middle), target, -link_b * middle)
        maxwell = np.array([[link_a, -link_a, 0.0], [-link_a, link_a + link_b, -link_b], [0.0, -link_b, link_b]])
        expected[kind] = (link_a, link_b, middle, fluxes, maxwell)
    return expected


def _check_chain(results_by_name):
    """Per run and kind: the middle potential (held result and scalar output), the three held fluxes, the Maxwell and
    mutual matrices, the leading table column of the convention and the subcircuit export."""
    checks = SubChecks()
    details = {}
    for run, mesh_kind in _RUNS.items():
        results = results_by_name[run]
        derived = results.summary()['derived']
        for kind, (link_a, link_b, middle, fluxes, maxwell) in _expected(mesh_kind == TETRAHEDRON_MESH).items():
            quantity, flux, matrix_name, scalar = (('conductance', 'current', 'G', 'V_floating') if kind == 'currents'
                                                   else ('capacitance', 'charge', 'C', 'V_charged'))
            physics = kind
            held = {name: results.result(physics, name) for name in _NAMES}
            checks.add_relative(f'{run}_{kind}_middle_voltage', held['middle']['voltage'], middle, _TOLERANCE)
            checks.add_relative(f'{run}_{kind}_middle_scalar', derived[scalar], middle, _TOLERANCE)
            flux_scale = abs(fluxes[0])
            for name, value in zip(_NAMES, fluxes):
                checks.add_error(f'{run}_{kind}_{name}_{flux}', abs(float(held[name][flux]) - value) / flux_scale,
                                 _TOLERANCE, value=float(held[name][flux]), expected=value)
            table = results.result(physics, matrix_name)
            mutual_key = f'mutual_{quantity}'
            measured = np.asarray(table[quantity], dtype=np.float64)
            mutual = np.asarray(table[mutual_key], dtype=np.float64)
            mutual_expected = -maxwell.copy()
            np.fill_diagonal(mutual_expected, maxwell.sum(axis=1))
            checks.add('_'.join((run, kind, 'names')), list(table['names']) == list(_NAMES), value=table['names'])
            checks.add_error(f'{run}_{kind}_maxwell', max_relative_error(measured, maxwell, link_a + link_b),
                             _TOLERANCE, value=measured.tolist())
            checks.add_error(f'{run}_{kind}_mutual', max_relative_error(mutual, mutual_expected, link_a + link_b),
                             _TOLERANCE)
            leading = quantity if kind == 'currents' else mutual_key   # G: maxwell, C: mutual first
            checks.add(f'{run}_{kind}_convention', table['columns'][2] == leading, value=table['columns'])
            checks.add(f'{run}_{kind}_subcircuit', 'export_text' in table,
                       value=table.get('export_note', table.get('export_file')))
            details[f'{run}_{kind}'] = {'links': [link_a, link_b], 'middle_expected': middle,
                                        'middle_error': relative_error(float(held['middle']['voltage']), middle)}
    return checks.result(**details)


# ---- reciprocity and passivity: three unequal conductors in a grounded box (planar P2 triangles) ----
# No mirror symmetry: a round wire 'a' and a thin round wire 'c' below the media interface, a flat bar 'b' above it,
# unequal sizes and spacings, so a swapped row / column or a flux counted at the wrong terminal shows (the symmetric
# chain above can hide both). Both media share one relaxation time eps0 eps_dc / sigma_dc, so the AC admittivity is
# (1 + j omega tau) sigma_dc in every element: Y = (1 + j omega tau) G, i.e. Re Y = G and Im Y = omega C exactly.
# Material values are float32-exact.
_RECIPROCITY_BOX = (4e-3, 3e-3)       # m, window; its four faces are the grounded box
_CONDUCTORS = (('a', 'circle', {'cx': 1.1e-3, 'cy': 0.9e-3, 'r': 0.4e-3}),
               ('b', 'rectangle', {'x0': 2.4e-3, 'y0': 1.9e-3, 'x1': 3.4e-3, 'y1': 2.4e-3}),
               ('c', 'circle', {'cx': 2.7e-3, 'cy': 0.7e-3, 'r': 0.2e-3}))
_CONDUCTOR_NAMES = tuple(name for name, _, _ in _CONDUCTORS)
_BOX_NAME = 'box'                     # the four faces: a 0 V voltage feature (static kinds: a fourth terminal) / ground
_LAYER_Y = 1.5e-3                     # m, interface of the two media (crosses no conductor)
_MEDIA = (('lower', 2.0, 2.0 ** -10), ('upper', 6.0, 3.0 * 2.0 ** -10))   # (object, eps_dc, sigma_dc [S/m])
_RECIPROCITY_ELEMENT = 2e-4           # m, P2 triangles (curved along the circles)
_RECIPROCITY_FREQUENCY = 1e7          # Hz, near 1 / (2 pi tau) = 8.8 MHz: G and omega C of one size
_HOT = 'a'                            # at 1 V in the matrix run
_TIED = 'b'                           # tied in the matrix run: floating (electrostatics: charge _TIED_CHARGE)
_TIED_CHARGE = 5e-12                  # C/m
_AC_PHYSICS = 'currents_ac'
_AC_MATRIX = 'Y'
# physics name -> (type, matrix feature, its type, full-matrix key, held flux key)
_STATIC_KINDS = {'electrostatics': (ELECTROSTATICS_TYPE_NAME, 'C', 'capacitance_matrix', 'capacitance', 'charge'),
                 'currents': (CURRENTS_TYPE_NAME, 'G', 'conductance_matrix', 'conductance', 'current')}
_MATRIX_RUN = 'matrix'
# identities of one symmetric Galerkin operator whose fluxes are reactions K u (float64 host direct solves)
_ROUND_OFF = 1e-9
# Re Y = G and Im Y / omega = C across the physics: both kinds read the same float32 material values (measured ~1e-14)
_ACROSS_PHYSICS = _ROUND_OFF


def _drive_run(name) -> str:
    return f'drive_{name}'


def reciprocity_spec(driven=None) -> ModelSpec:
    """Electrostatics, electric_currents and electric_currents_ac (frequency _RECIPROCITY_FREQUENCY, thickness 1 m)
    uncoupled on one mesh of P2 triangles (cpu, host direct): conductors 'a', 'b', 'c' held on their outlines (voltage
    / terminal features), the four box faces at 0 V (voltage 'box' / ground 'box'). driven: that conductor at 1 V and
    the other two at 0 V, every drive a voltage, no matrix; None: the matrix run, _HOT at 1 V, _TIED tied (floating;
    electrostatics: charge _TIED_CHARGE), the third at 0 V, with capacitance_matrix 'C', conductance_matrix 'G' and
    admittance_matrix 'Y'."""
    matrix = driven is None
    hot = _HOT if matrix else driven
    width, height = _RECIPROCITY_BOX
    geometry = [GeometrySpec(name, kind, dict(params)) for name, kind, params in _CONDUCTORS]
    geometry += [GeometrySpec('lower', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': width, 'y1': _LAYER_Y}),
                 GeometrySpec('upper', 'rectangle', {'x0': 0.0, 'y0': _LAYER_Y, 'x1': width, 'y1': height})]
    settings = {'discretization': 'quadratic'}

    def voltage(name):
        return 1.0 if name == hot else 0.0

    def static(physics_name, type_name, matrix_name, matrix_type):
        features = []
        for name in _CONDUCTOR_NAMES:
            if matrix and name == _TIED:
                params = ({'drive': 'charge', 'charge': _TIED_CHARGE} if type_name == ELECTROSTATICS_TYPE_NAME
                          else {'drive': 'floating'})
            else:
                params = {'drive': 'voltage', 'voltage': voltage(name)}
            features.append(FeatureSpec(name, 'voltage', [name], params))
        features.append(FeatureSpec(_BOX_NAME, 'voltage', list(FACES), {'voltage': 0.0}))
        if matrix:
            features.append(FeatureSpec(matrix_name, matrix_type, [], {'convention': 'maxwell'}))
        return PhysicsSpec(physics_name, type_name, settings=dict(settings), features=features)

    ac_features = [FeatureSpec(name, 'terminal', [name], {'drive': 'floating'} if matrix and name == _TIED
                               else {'drive': 'voltage', 'voltage': voltage(name)})
                   for name in _CONDUCTOR_NAMES]
    ac_features.append(FeatureSpec(_BOX_NAME, 'ground', list(FACES), {}))
    if matrix:
        ac_features.append(FeatureSpec(_AC_MATRIX, 'admittance_matrix', []))
    physics = [static(name, type_name, matrix_name, matrix_type)
               for name, (type_name, matrix_name, matrix_type, _, _) in _STATIC_KINDS.items()]
    physics.append(PhysicsSpec(_AC_PHYSICS, CURRENTS_AC_TYPE_NAME,
                               settings={**settings, 'frequency': _RECIPROCITY_FREQUENCY, 'thickness': 1.0},
                               features=ac_features))
    return ModelSpec(
        title=('Self-test: reciprocity and passivity of the terminal matrices of three unequal conductors ('
               + ('matrices' if matrix else f'{driven} at 1 V') + ')'),
        domain=DomainSpec(size_x=width, size_y=height),
        geometry=geometry,
        materials=[MaterialSpec(f'medium_{name}', properties={'eps_dc': eps, 'sigma_dc': sigma}, selection=[name])
                   for name, eps, sigma in _MEDIA],
        physics=physics,
        meshes=[MeshSpec(name=TRIANGLE_MESH, kind=TRIANGLE_MESH, mode='uniform', dx=_RECIPROCITY_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY))


def _reciprocity_runs():
    return {_MATRIX_RUN: reciprocity_spec(), **{_drive_run(name): reciprocity_spec(name) for name in _CONDUCTOR_NAMES}}


def _phasor(result, part) -> complex:
    """<part>_re + j <part>_im of an electric_currents_ac terminal / ground result."""
    return complex(float(result[f'{part}_re']), float(result[f'{part}_im']))


def _driven_columns(results_by_name, read) -> np.ndarray:
    """(4, 3): column j = read(results, feature) of the run driving conductor j, rows the conductors then the box."""
    return np.array([[read(results_by_name[_drive_run(column)], name) for column in _CONDUCTOR_NAMES]
                     for name in (*_CONDUCTOR_NAMES, _BOX_NAME)])


def _record(matrix):
    """JSON-able matrix (complex: {'re', 'im'})."""
    matrix = np.asarray(matrix)
    if np.iscomplexobj(matrix):
        return {'re': matrix.real.tolist(), 'im': matrix.imag.tolist()}
    return matrix.tolist()


def _add_network_checks(checks, label, driven, matrix, scale) -> None:
    """Reciprocity of the single-drive runs (driven (4, 3): the fluxes of the conductors and the box, conductor j at
    1 V in column j), their flux balance (every column sums to 0: all flux ends on the held conductors), the matrix
    feature's columns against them (static kinds: the 4 x 4 Maxwell matrix, box included; AC: the 3 x 3 admittance,
    the ground its reference) and its own symmetry; errors relative to `scale` (the largest diagonal entry)."""
    n = len(_CONDUCTOR_NAMES)
    for i in range(n):
        for j in range(i + 1, n):
            checks.add_error(f'{label}_reciprocity_{_CONDUCTOR_NAMES[i]}{_CONDUCTOR_NAMES[j]}',
                             abs(driven[i, j] - driven[j, i]) / scale, _ROUND_OFF,
                             value=_record(driven[i, j]), mirrored=_record(driven[j, i]))
    checks.add_error(f'{label}_flux_balance', float(np.max(np.abs(driven.sum(axis=0)))) / scale, _ROUND_OFF)
    rows = matrix.shape[0]
    checks.add_error(f'{label}_matrix_columns', max_relative_error(matrix[:, :n], driven[:rows], scale), _ROUND_OFF)
    checks.add_error(f'{label}_matrix_symmetric', max_relative_error(matrix, matrix.T, scale), _ROUND_OFF)


def _add_passivity_checks(checks, label, block) -> None:
    """A passive real 3 x 3 terminal block, the box the reference: diagonal > 0, every coupling < 0 (each pair sees
    the other), row sums > 0 (each conductor's coupling to the box: strict diagonal dominance), eigenvalues > 0."""
    n = block.shape[0]
    couplings = block[~np.eye(n, dtype=bool)]
    row_sums = block.sum(axis=1)
    eigenvalues = np.linalg.eigvalsh(0.5 * (block + block.T))
    checks.add(f'{label}_diagonal_positive', bool(np.all(np.diag(block) > 0.0)), value=np.diag(block).tolist())
    checks.add(f'{label}_couplings_negative', bool(np.all(couplings < 0.0)), value=couplings.tolist())
    checks.add(f'{label}_row_sums_positive', bool(np.all(row_sums > 0.0)), value=row_sums.tolist())
    checks.add(f'{label}_positive_definite', bool(np.all(eigenvalues > 0.0)), value=eigenvalues.tolist())


def _check_reciprocity(results_by_name):
    """Per static kind: reciprocity of the drive runs, the Maxwell matrix against their columns, its symmetry, zero
    row sums and signs, the tied terminal's potential of the matrix run from the drive columns; AC the same on Y with
    the passivity of Re Y and Im Y; then Re Y = G and Im Y / omega = C across the physics."""
    checks = SubChecks()
    n = len(_CONDUCTOR_NAMES)
    hot, tied = _CONDUCTOR_NAMES.index(_HOT), _CONDUCTOR_NAMES.index(_TIED)
    matrix_run = results_by_name[_MATRIX_RUN]
    blocks, details = {}, {}
    for physics, (type_name, matrix_name, _, quantity, flux) in _STATIC_KINDS.items():
        def read(results, name, physics=physics, flux=flux):
            return float(results.result(physics, name)[flux])
        driven = _driven_columns(results_by_name, read)
        table = matrix_run.result(physics, matrix_name)
        maxwell = np.asarray(table[quantity], dtype=np.float64)
        scale = float(np.max(np.diag(maxwell)))
        checks.add(f'{physics}_names', list(table['names']) == [*_CONDUCTOR_NAMES, _BOX_NAME],
                   value=list(table['names']))
        _add_network_checks(checks, physics, driven, maxwell, scale)
        checks.add_error(f'{physics}_matrix_row_sums', float(np.max(np.abs(maxwell.sum(axis=1)))) / scale, _ROUND_OFF)
        _add_passivity_checks(checks, physics, maxwell[:n, :n])
        checks.add(f'{physics}_box_couplings_negative', bool(np.all(maxwell[n, :n] < 0.0)), value=maxwell[n].tolist())
        target = _TIED_CHARGE if type_name == ELECTROSTATICS_TYPE_NAME else 0.0
        expected = (target - driven[tied, hot]) / driven[tied, tied]   # q_b = C_ba 1 V + C_bb V_b
        checks.add_relative(f'{physics}_tied_voltage', matrix_run.result(physics, _TIED)['voltage'], expected,
                            _ROUND_OFF)
        blocks[physics] = maxwell[:n, :n]
        details[physics] = {'maxwell': _record(maxwell), 'driven': _record(driven)}
    omega = 2.0 * np.pi * _RECIPROCITY_FREQUENCY
    driven = _driven_columns(results_by_name,
                             lambda results, name: _phasor(results.result(_AC_PHYSICS, name), 'current'))
    table = matrix_run.result(_AC_PHYSICS, _AC_MATRIX)
    conductance = np.asarray(table['conductance'], dtype=np.float64)
    capacitance = np.asarray(table['capacitance'], dtype=np.float64)   # Im Y / omega
    admittance = conductance + 1j * omega * capacitance
    checks.add('ac_names', list(table['names']) == list(_CONDUCTOR_NAMES), value=list(table['names']))
    _add_network_checks(checks, 'ac', driven, admittance, float(np.max(np.abs(np.diag(admittance)))))
    _add_passivity_checks(checks, 'ac_conductance', conductance)
    _add_passivity_checks(checks, 'ac_capacitance', capacitance)
    measured = _phasor(matrix_run.result(_AC_PHYSICS, _TIED), 'voltage')
    expected = -driven[tied, hot] / driven[tied, tied]   # floating: 0 = Y_ba 1 V + Y_bb V_b
    checks.add_error('ac_tied_voltage', relative_error(measured, expected), _ROUND_OFF,
                     value=_record(measured), expected=_record(expected))
    for name, values, static in (('conductance', conductance, blocks['currents']),
                                 ('capacitance', capacitance, blocks['electrostatics'])):
        checks.add_error(f'ac_{name}_vs_static', max_relative_error(values, static, np.max(np.diag(static))),
                         _ACROSS_PHYSICS)
    details['ac'] = {'admittance': _record(admittance), 'driven': _record(driven)}
    return checks.result(**details)


TERMINAL_SELFTEST_CASES = (
    SelfTestCase(
        name='potential_drives_matrices',
        label='Electric currents + electrostatics: floating and charge-driven electrodes, terminal matrices',
        description=(
            f'An insulated chain {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm (3D: x {_WIDTH * 1e3:g} mm) with terminal '
            f"blocks left [0, 0.1] mm at {_VOLTAGE:g} V, middle [0.45, 0.55] mm and right [0.9, 1.0] mm at 0 V over "
            f'the whole cross-section A, material a (sigma_dc {_SIGMA[0]:g} S/m, eps_dc {_EPS[0]:g}) below x = '
            f'{_INTERFACE * 1e3:g} mm and b ({_SIGMA[1]:g} S/m, {_EPS[1]:g}) beyond, so each {_GAP * 1e3:g} mm gap is '
            'one material: links a = c_a A / L, b = c_b A / L (c = sigma_dc or eps0 eps_dc). Twin uncoupled physics '
            'on one mesh: electric_currents with the middle drive floating (V_m = a V / (a + b), currents a (V - '
            'V_m), 0, -b V_m) and a conductance_matrix (maxwell); electrostatics with the middle drive charge Q = '
            f'{_CHARGE[False]:g} C/m (3D {_CHARGE[True]:g} C) (V_m = (Q + a V) / (a + b), charges a (V - V_m), Q, '
            '-b V_m) and a capacitance_matrix (mutual). Maxwell matrix of the chain [[a, -a, 0], [-a, a + b, -b], '
            '[0, -b, b]], mutual: diagonal = row sums (0: no reference beyond the terminals), off-diagonal a, b, 0. '
            f'Four runs: rectangular cells {_CELL * 1e6:g} um (float64 CG to 1e-12: unit solves of the drive '
            f'superposition, unit-solve matrix columns), triangles {_ELEMENT * 1e6:g} um P2 and builtin Kuhn '
            'tetrahedra P1 (host direct: tied electrode, difference matrix columns, maxwell_from_hybrid), and the '
            'tetrahedra by the CG (the unit charge gives 1e15 V, the next column 1 V). Every block '
            'and material edge lies on a cell edge / node plane: the linear profiles are exact, so each comparison '
            f'is a discrete identity. Sub-checks per run and kind (tolerance {_TOLERANCE:g}, relative; fluxes and '
            'matrices against |I_left| / a + b): middle potential from the held result and the voltage_middle '
            'scalar, the three held fluxes, both matrices, the names, the convention leading the table, a '
            'subcircuit export_text. error = number of failed sub-checks, tolerance 0.'),
        specs=_chain_runs, check=_check_chain),
    SelfTestCase(
        name='potential_matrix_reciprocity',
        label='Electrostatics + electric currents (DC and AC): reciprocity and passivity of the terminal matrices',
        description=(
            f'Three unequal conductors without mirror symmetry in a {_RECIPROCITY_BOX[0] * 1e3:g} x '
            f'{_RECIPROCITY_BOX[1] * 1e3:g} mm box whose four faces are held at 0 V: round wire a (r 0.4 mm), flat '
            'bar b (1 x 0.5 mm), thin wire c (r 0.2 mm), held on their outlines; two media split at y = '
            f'{_LAYER_Y * 1e3:g} mm (eps_dc 2 / 6, sigma_dc 2^-10 / 3 x 2^-10 S/m: one relaxation time tau). '
            'electrostatics, electric_currents and electric_currents_ac '
            f'({_RECIPROCITY_FREQUENCY:g} Hz, near 1 / (2 pi tau); thickness 1 m) uncoupled on one mesh of '
            f'{_RECIPROCITY_ELEMENT * 1e6:g} um P2 triangles (curved along the circles), host direct solves. Four '
            'runs: one per conductor at 1 V with the others at 0 V (plain voltage drives: the held charges / '
            'currents are Maxwell column j through the ordinary solve and its reactions), and a matrix run (a at 1 '
            'V, b tied: floating, electrostatics charge '
            f'{_TIED_CHARGE:g} C/m; c at 0 V) with capacitance_matrix and conductance_matrix (Maxwell, the box a '
            'fourth terminal) and admittance_matrix (Y, the ground the reference). The matrix features build each '
            'column by its own unit solve (no symmetrisation, the tied terminal through maxwell_from_hybrid), so '
            'the drive runs are an independent route. Every flux is a reaction K u of one symmetric Galerkin '
            f'operator, so these identities hold to round-off (tolerance {_ROUND_OFF:g} relative to the largest '
            'diagonal entry): reciprocity X_ij = X_ji of the drive runs (three pairs per physics), their flux '
            'balance (each column sums to 0 with the box / ground), the matrix columns against the drive runs, the '
            "matrix's own symmetry, the static rows summing to 0, the tied terminal's potential of the matrix run "
            'from the drive columns (q_b = X_ba 1 V + X_bb V_b). Passivity of the 3 x 3 conductor blocks (C, G, '
            'Re Y, Im Y / omega): positive diagonal, negative couplings (every pair sees the other), positive row '
            'sums (the coupling to the box: diagonal dominance), positive eigenvalues; the box couplings of C and G '
            'negative. Across the physics with one tau: Re Y = G and Im Y / omega = C (tolerance '
            f'{_ACROSS_PHYSICS:g}: the same float32 material values). error = number of failed '
            'sub-checks, tolerance 0.'),
        specs=_reciprocity_runs, check=_check_reciprocity),
)
