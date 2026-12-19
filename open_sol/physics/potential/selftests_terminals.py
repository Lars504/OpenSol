"""Analytic self-test of the terminal drives and matrices of electric_currents / electrostatics (definition_terminals):
a three-electrode chain (left at 1 V, a floating / charge-driven middle block, right at 0 V) on rectangular cells,
triangles and tetrahedra, against the series-capacitor / resistor closed forms; model runs read through feature results
(held tables, matrix tables, the subcircuit export) and scalar outputs. Registered by definition.register."""
import numpy as np

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error, relative_error, with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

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
_RUNS = {'tensor': None, 'triangles': TRIANGLE_MESH, 'tetrahedra': TETRAHEDRON_MESH}   # run -> mesh kind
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
    return {run: chain_spec(kind) for run, kind in _RUNS.items()}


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
            f'Three runs: rectangular cells {_CELL * 1e6:g} um (float64 CG to 1e-12: unit solves of the drive '
            f'superposition, unit-solve matrix columns), triangles {_ELEMENT * 1e6:g} um P2 and builtin Kuhn '
            'tetrahedra P1 (host direct: tied electrode, difference matrix columns, maxwell_from_hybrid). Every block '
            'and material edge lies on a cell edge / node plane: the linear profiles are exact, so each comparison '
            f'is a discrete identity. Sub-checks per run and kind (tolerance {_TOLERANCE:g}, relative; fluxes and '
            'matrices against |I_left| / a + b): middle potential from the held result and the voltage_middle '
            'scalar, the three held fluxes, both matrices, the names, the convention leading the table, a '
            'subcircuit export_text. error = number of failed sub-checks, tolerance 0.'),
        specs=_chain_runs, check=_check_chain),
)
