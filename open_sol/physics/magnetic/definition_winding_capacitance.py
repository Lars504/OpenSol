"""FeatureTypes 'winding_capacitance' and 'winding_capacitance_matrix' of magnetic_fields_ac_3d: the capacitance between
the turns of a coil, from its geometry and wire data, across the coil's terminals, and the capacitance matrix between
the terminals of several such coils. Physics: winding_capacitance.py; placement and results: solver_ac_fem3d
(add_winding_capacitance, winding_capacitance_results and their _matrix twins)."""
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate
from ...fem.diffusion import lagrange_entries_per_dof
from ...model.definition_helpers import element_order, linear_solver_cudss, plain_number
from ...model.schema import FeatureType, Issue, Param, feature_path
from ...solvers.direct_estimates import mesh_superlu_bytes
from .winding_capacitance import (CAPACITANCE_RESULT_KEYS, GROUNDED_TERMINALS, LAYER_ORDERS, POSITIVE_TERMINALS,
                                  SURROUNDINGS, WindingLayout, matrix_value_names)

WINDING_CAPACITANCE_FEATURE = 'winding_capacitance'
WINDING_CAPACITANCE_MATRIX_FEATURE = 'winding_capacitance_matrix'
_UNITS = ('F', 'Hz', 'A', 'A', 'Ohm', 'H', 'Ohm')   # of CAPACITANCE_RESULT_KEYS
_LAYOUT_PARAMS = ('layers', 'layer_order', 'wire_diameter', 'insulation_thickness', 'insulation_permittivity',
                  'layer_insulation', 'layer_insulation_permittivity', 'surroundings', 'grounded_terminal',
                  'positive_terminal')
_GROUNDED = (('surroundings', ('grounded',)),)

_DESCRIPTION = (
    'Capacitance of the winding of one coil (param coil; one feature per coil) as a capacitor across its terminals: '
    'C = 2 W / V^2, W the electric energy when the voltage V falls uniformly along the wire from the start of the '
    'winding to its end, which holds below about the first self-resonance (a warning above it). The start is at the '
    'low end of the axis in the innermost layer. Needs a ring winding with two flat ends normal to the coil axis '
    '(param axis of the coil, also with a computed path) and a uniform mean build; its height, build and turn lengths '
    'come from the drawn object, the turns from the coil: turns / layers per layer, spread evenly. '
    'Inside the winding: round wires in a square arrangement, straight flux tubes over +-45 deg through both enamels, '
    'the filling and the layer insulation in series: per length (eps0 eps_m / 2) int d theta / (A - cos theta), A = 1 '
    '+ (eps_m ln(D / d) / insulation_permittivity) + (gap - f + eps_m f / eps_f) / D (d bare, D = d + 2 '
    'insulation_thickness, f the layer insulation, eps_m the eps_dc of the winding\'s own material: the potting, unset '
    '= air). Neighbours in a layer differ by V / turns, neighbours in adjacent layers by a mean square of 4 V^2 / (3 '
    'layers^2) (alternating) or V^2 / layers^2 (same_side). Expect 10 - 30 % for a neat winding; a random-wound one '
    'has no layers to describe. '
    'Outside: one electrostatic solve on the same tetrahedra (Lagrange elements of the discretization order) with the '
    'eps_dc of the materials (unset = 1), the turn potentials on the winding surface and natural outer faces (no '
    'electric field through them); with infinite_elements the solve ends at the inside of the layer. Every connected '
    'conductor (sigma_dc > 0 on any axis, impedance_boundary objects, laminated cores, solid conductors and the other '
    'windings) is one equipotential, param surroundings: the voltages of other windings are ignored (between coils: '
    'feature winding_capacitance_matrix, which reads the layers and wire given here). It '
    'must not touch the winding (an error: draw the bobbin or an air gap). Solved once per geometry '
    'and eps_dc, never per frequency. '
    "Result 'table': one row [feature, " + ', '.join(CAPACITANCE_RESULT_KEYS) + '] of the latest solve (also scalars '
    '<feature>_<key>): capacitance; self_resonance = 1 / (2 pi sqrt(L C)) with L the coil result\'s inductance at the '
    'solve frequency (nan unless L > 0); the terminal current I_t = I + j omega C V and terminal impedance Z_t = V / '
    'I_t = Z / (1 + j omega C Z) (resistance Re, inductance Im / omega, negative above the resonance, and |Z_t|). '
    "Extras inside_capacitance, outside_capacitance [F]. The field and the coil's own results stay those of the "
    'winding current I (drive current: I is the set current, the source delivers I_t; the impedance_matrix is also '
    'without C). A coil with drive circuit: an element C_<coil> joins the external_circuit across the coil (a row of '
    'its table), the X element keeps the winding current; with the network of a winding_capacitance_matrix in the '
    'circuit, that takes its place, and this table still gives the coil alone. '
    'Mirror planes: the winding must reach every one; C belongs to the unfolded coil. Symmetry on a plane normal to '
    'the coil axis (the drawn half has half the turns; the plane is the middle of the winding), antisymmetry on planes '
    'along the axis; other combinations are errors. Not beside periodic_condition, thin_layer or an impedance_boundary '
    'on outer faces. The setting displacement_current refuses eps_dc on insulators: leave it off to give the bobbin '
    'its eps_dc.')


def _permittivity(name, label, default, help_text, tip):
    return Param(name, 'float', default, label=label, unit='1', min=0.0, min_exclusive=True, soft_min=1.0,
                 soft_consequence='a relative permittivity below that of vacuum is used as given', help=help_text,
                 tip=tip)


_PARAMS = (
    Param('coil', 'str', 'coil', label='Coil',
          help='Name of the coil feature of this physics whose winding is meant.',
          tip='Name of the coil whose winding capacitance is computed.'),
    Param('layers', 'int', 1, label='Number of layers', min=1,
          help='Layers of turns from the inside to the outside of the winding (turns / layers per layer; need not be '
               'whole). More layers than turns: an error.',
          tip='How many layers of wire lie on top of each other.'),
    Param('layer_order', 'choice', 'alternating', label='Layer order', choices=LAYER_ORDERS,
          choice_labels=(('alternating', 'Back and forth'), ('same_side', 'Every layer starts at the same end')),
          help="'alternating': the wire turns round at the end of a layer (the usual way); 'same_side': it is led back "
               'and every layer starts at the low end of the axis (less capacitance). No effect with one layer.',
          tip='How the wire goes from one layer to the next. Starting every layer at the same end lowers the '
              'capacitance.'),
    Param('wire_diameter', 'float', 5e-4, label='Wire diameter', unit='m', min=0.0, min_exclusive=True,
          help='Bare (copper) diameter d; a litz winding: the diameter of the whole bundle.',
          tip='Diameter of the metal wire without its insulation.'),
    Param('insulation_thickness', 'float', 3e-5, label='Insulation thickness', unit='m', min=0.0, min_exclusive=True,
          help='Thickness of the wire insulation on one side: insulated diameter D = d + 2 x this. D must fit the '
               'height per turn and the build per layer of the drawn winding (5 % slack; the layers may nest), else '
               'an error (solver_defaults.model_check \'warning\': touching wires).',
          tip='Thickness of the lacquer on the wire, on one side.\n\nTypical: 10 to 50 um for enamelled wire.'),
    _permittivity('insulation_permittivity', 'Insulation permittivity', 3.5,
                  'Relative permittivity of the wire insulation: polyurethane / polyester enamel 3 - 4, polyimide 3.4, '
                  'PTFE 2.1.', 'Relative permittivity of the lacquer on the wire.\n\nTypical: 3 to 4.'),
    Param('layer_insulation', 'float', 0.0, label='Layer insulation thickness', unit='m', min=0.0,
          help='Film between two layers (tape, paper); 0: none. No effect with one layer.',
          tip='Thickness of the tape or paper between two layers; 0 for none.'),
    _permittivity('layer_insulation_permittivity', 'Layer insulation permittivity', 3.3,
                  'Relative permittivity of the film between layers: polyester tape 3.3, polyimide 3.4, paper 2 - 4.',
                  'Relative permittivity of the tape or paper between two layers.\n\nTypical: 2 to 4.'),
    Param('surroundings', 'choice', 'floating', label='Conductors around the coil', choices=SURROUNDINGS,
          choice_labels=(('floating', 'Not connected'), ('grounded', 'Grounded')),
          help="Cores, shields and other windings (sigma_dc > 0): 'floating' each at the potential where it carries no "
               "net charge; 'grounded' all at 0 V.",
          tip='Whether the core, shields and other windings near the coil are connected to ground.'),
    Param('grounded_terminal', 'choice', 'start', label='Grounded coil terminal', choices=GROUNDED_TERMINALS,
          visible_if=_GROUNDED,
          choice_labels=(('start', 'Start (innermost layer)'), ('end', 'End (outermost layer)'),
                         ('none', 'None (isolated source)')),
          help="Only with surroundings 'grounded': the winding terminal held at the same 0 V. 'none': the winding "
               'carries no net charge (a source without a connection to ground).',
          tip='Which end of the wire is connected to ground.'),
    Param('positive_terminal', 'choice', 'start', label='Current enters at', choices=POSITIVE_TERMINALS,
          choice_labels=(('start', 'Start (innermost layer)'), ('end', 'End (outermost layer)')),
          help="The end of the wire where a positive coil current (counter-clockwise seen from +axis) enters, n+ of "
               "the coil's X element: 'start' when the wire winds counter-clockwise from its start on, 'end' when "
               'clockwise. Read by the circuit network of a winding_capacitance_matrix only.',
          tip='At which end of the wire a positive current enters. Matters only for the capacitance between coils in '
              'an external circuit.'),
)


def _apply(ctx, solver, feature_spec, values, selection):
    return solver.add_winding_capacitance(feature_spec.name, str(values['coil']),
                                          WindingLayout(**{name: values[name] for name in _LAYOUT_PARAMS}))


def _result(session, solver, item, feature_spec, options):
    """One table row [feature, CAPACITANCE_RESULT_KEYS...] of the latest solve, plus the two parts of C."""
    result = solver.winding_capacitance_results(item)
    return {'kind': 'table', 'columns': ['feature', *CAPACITANCE_RESULT_KEYS], 'units': ['', *_UNITS],
            'rows': [[item.name, *(result[key] for key in CAPACITANCE_RESULT_KEYS)]],
            'frequency': solver.frequency, **result}


def _validate(vctx, physics_spec, feature_spec, values):
    """The coil exists and has no other winding_capacitance, at least one turn per layer, no feature the electrostatic
    solve cannot take."""
    path = feature_path(physics_spec, feature_spec)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    name = str(values.get('coil'))
    coils = {feature.name: feature for feature in enabled if feature.type == 'coil'}
    issues = []
    if name not in coils:
        issues.append(Issue('error', path, f'no enabled coil named {name!r} in this physics (coils: '
                                           f"{', '.join(coils) or 'none'})"))
    elif isinstance(coils[name].params, dict):
        turns = plain_number(coils[name].params.get('turns'), vctx.parameters)
        if turns is not None and values.get('layers') is not None and int(values['layers']) > turns:
            issues.append(Issue('error', path, f"{values['layers']} layers for the {turns:g} drawn turns of coil "
                                               f'{name!r}: a layer needs at least one turn'))
    twins = [feature.name for feature in enabled if feature.type == WINDING_CAPACITANCE_FEATURE
             and isinstance(feature.params, dict) and str(feature.params.get('coil', 'coil')) == name]
    if len(twins) > 1 and twins[0] != feature_spec.name:
        issues.append(Issue('error', path, f'coil {name!r} already has the winding capacitance {twins[0]!r}'))
    for kind in ('periodic_condition', 'thin_layer'):
        beside = [feature.name for feature in enabled if feature.type == kind]
        if beside:
            issues.append(Issue('error', path, f"not available beside {kind} ({', '.join(beside)})"))
    return issues


def _memory(values, n_selected_cells, mesh, context):
    """Host only, transient (freed before the field factor): the Lagrange map, stiffness and its reduced copies on the
    whole mesh, and the real factor (SuperLU's, counted; on cuDSS nothing, as the solid conductors' potential)."""
    order = element_order(context.physics_spec.settings if isinstance(context.physics_spec.settings, dict) else {})
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    matrix = FLOAT64_CSR_ENTRY_BYTES * lagrange_entries_per_dof(mesh, order) * dofs
    items = [('winding capacitance: electrostatic stiffness, its reduced copies and dof points (float64, host, '
              'transient)', int(3.0 * matrix) + 3 * FLOAT64_BYTES * dofs)]
    if not linear_solver_cudss(context.solvers):
        items.append(('winding capacitance: electrostatic factor (float64, host, transient)',
                      mesh_superlu_bytes(mesh, order, dofs, lagrange_entries_per_dof(mesh, order) * dofs)))
    return MemoryEstimate.from_items(host_items=tuple(items))


_MATRIX_DESCRIPTION = (
    'Capacitances between the ends of several windings (transformer primary to secondary, coupled coils) and to '
    'grounded conductors. Every coil in it needs a winding_capacitance feature: its layers, wire and potting are read '
    'there, with the same geometry rules, refusals and mirror planes. Each winding carries the linear turn potential '
    'between its two terminals <coil>_start and <coil>_end (start: innermost layer, low end of the axis), so W = 1/2 '
    'v . C v in the 2 n terminal potentials: C is the Maxwell capacitance matrix (the charge a terminal delivers per '
    'volt on another; off-diagonal entries are mostly negative, but start against end of one winding may be positive). '
    'One electrostatic solve on the same tetrahedra for all entries (two with a mirror plane normal to the axes), '
    'solved once per geometry and eps_dc. The other conductors (cores, shields, solid conductors, coils left out): '
    'param surroundings. Floating: every row of C sums to 0. Symmetry, row sums and a non-negative energy are checked '
    'to 1e-8 of the largest entry (an error beyond), nothing is symmetrised. The winding_capacitance results do not '
    'change; their C follows from the matrix with both ends of every other coil joined (floating: charge-free, '
    'grounded: at 0 V). '
    "Result 'table': one row and column per terminal [F]; extras terminals, capacitance_matrix, asymmetry, in_circuit "
    'and the scalars <feature>_<terminal>_<terminal> (upper triangle), <feature>_<coil>_<coil> (between two windings, '
    'the ends of each joined: what a bridge measures) and, grounded, <feature>_<coil>_ground (from the whole winding '
    'to ground with all windings at one voltage). '
    'External circuit (param in_circuit; every coil of the matrix has drive circuit): a capacitor between every two '
    'terminals and, grounded, to node 0, which together are exactly the matrix, join the external_circuit as rows '
    'C_<coil>, C_<terminal>_<terminal> and C_<terminal>_0 of its table and replace the capacitors of the '
    'winding_capacitance features. Single branches can be negative (two facing single layers of C0: C0 / 3 between '
    'corresponding ends, C0 / 6 crosswise, -C0 / 6 across each winding); the network as a whole is passive. The '
    'field, the coil results and the impedance_matrix hold the winding currents, without these capacitances. '
    'Current-driven coils: the matrix is only reported. Valid below about the first resonance of the windings.')

_MATRIX_PARAMS = (
    Param('coils', 'names', (), label='Coils',
          help='Names of the coils in the matrix, in the order of its rows, each with an enabled winding_capacitance; '
               'empty = every coil that has one.',
          tip='The coils whose mutual capacitances are computed. Each needs its own winding capacitance feature.\n\n'
              'Empty uses every coil that has one.'),
    Param('surroundings', 'choice', 'floating', label='Other conductors', choices=SURROUNDINGS,
          choice_labels=(('floating', 'Not connected'), ('grounded', 'Grounded')),
          help="Cores, shields and coils that are not in the matrix: 'floating' each at the potential where it carries "
               "no net charge; 'grounded' all at 0 V (node 0 of the external circuit).",
          tip='Whether the core, shields and coils left out of the matrix are connected to ground.'),
    Param('in_circuit', 'bool', True, label='Use in the external circuit',
          help='With circuit-driven coils: put the matrix into the external_circuit as capacitors in place of those of '
               'the winding_capacitance features (at most one matrix per physics; an error when the circuit drives '
               'only some of its coils). Off, or with current-driven coils: only report the matrix.',
          tip='Adds these capacitances to the external circuit that drives the coils. Off: they are only reported.'),
)


def _apply_matrix(ctx, solver, feature_spec, values, selection):
    return solver.add_winding_capacitance_matrix(feature_spec.name, tuple(values['coils']), values['surroundings'],
                                                 values['in_circuit'])


def _matrix_result(session, solver, item, feature_spec, options):
    """The matrix as a table [terminal, one column per terminal], plus winding_capacitance_matrix_results."""
    result = solver.winding_capacitance_matrix_results(item)
    terminals = list(result['terminals'])
    matrix = result['capacitance_matrix'].tolist()
    return {**result, 'kind': 'table', 'columns': ['terminal', *terminals], 'units': ['', *('F' for _ in terminals)],
            'rows': [[terminal, *row] for terminal, row in zip(terminals, matrix)], 'terminals': terminals,
            'capacitance_matrix': matrix}


def _capacitance_coils(physics_spec) -> list:
    """Coil names of the enabled winding_capacitance features, in order."""
    return [str(feature.params.get('coil', 'coil')) for feature in physics_spec.features
            if feature.enabled and feature.type == WINDING_CAPACITANCE_FEATURE and isinstance(feature.params, dict)]


def _matrix_coils(physics_spec, feature) -> list:
    """Coil names of a winding_capacitance_matrix feature, its row order."""
    names = feature.params.get('coils') if isinstance(feature.params, dict) else None
    return [str(name) for name in names] if isinstance(names, (list, tuple)) and names else (
        _capacitance_coils(physics_spec))


def _validate_matrix(vctx, physics_spec, feature_spec, values):
    """Every coil has a winding_capacitance and stands once; in the circuit: all of them driven by it, one matrix."""
    path = feature_path(physics_spec, feature_spec)
    names = _matrix_coils(physics_spec, feature_spec)
    known = _capacitance_coils(physics_spec)
    issues = []
    missing = [name for name in names if name not in known]
    if missing or not names:
        issues.append(Issue('error', path, f"{', '.join(missing) or 'no coil'} without an enabled winding_capacitance "
                                           'feature, which describes the layers and the wire of a coil: add one per '
                                           'coil'))
    if len(set(names)) < len(names):
        issues.append(Issue('error', path, f"a coil stands twice in the matrix: {', '.join(names)}"))
    if not values.get('in_circuit', True):
        return issues
    drives = {feature.name: feature.params.get('drive', 'current') for feature in physics_spec.features
              if feature.enabled and feature.type == 'coil' and isinstance(feature.params, dict)}
    on_circuit = [name for name in names if drives.get(name) == 'circuit']
    if on_circuit and len(on_circuit) < len(names):
        issues.append(Issue('error', path, f"the external circuit drives {', '.join(on_circuit)} but not every coil of "
                                           f"the matrix ({', '.join(names)}): drive them all by the circuit, or switch "
                                           'in_circuit off to report the matrix only'))
    placed = [feature.name for feature in physics_spec.features
              if feature.enabled and feature.type == WINDING_CAPACITANCE_MATRIX_FEATURE
              and isinstance(feature.params, dict) and feature.params.get('in_circuit', True)
              and any(drives.get(name) == 'circuit' for name in _matrix_coils(physics_spec, feature))]
    if on_circuit and len(placed) > 1 and placed[0] != feature_spec.name:
        issues.append(Issue('error', path, f'the external circuit already takes the capacitances of {placed[0]!r}: '
                                           'switch in_circuit off in all but one'))
    return issues


def _matrix_memory(values, n_selected_cells, mesh, context):
    """_memory of its own solve plus the dense columns (boundary values, loads, solutions, potentials and their
    product with the stiffness; two per coil)."""
    order = element_order(context.physics_spec.settings if isinstance(context.physics_spec.settings, dict) else {})
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    columns = 2 * len(values.get('coils') or _capacitance_coils(context.physics_spec))
    solve = _memory(values, n_selected_cells, mesh, context)
    return MemoryEstimate.from_items(host_items=(*solve.host_items, (
        'winding capacitance matrix: boundary values, loads and potentials, two columns per coil (float64, host, '
        'transient)', 5 * FLOAT64_BYTES * columns * dofs)))


WINDING_CAPACITANCE_MATRIX = FeatureType(
    WINDING_CAPACITANCE_MATRIX_FEATURE, 'Winding capacitance matrix', 'monitor', None, result_kind='table',
    params=_MATRIX_PARAMS,
    summary='Capacitances between the ends of several coils and to grounded parts, for example from the primary to the '
            'secondary of a transformer.',
    description=_MATRIX_DESCRIPTION, apply=_apply_matrix, result=_matrix_result, validate=_validate_matrix,
    memory_estimate=_matrix_memory, memory_estimate_context=True, grids=(TETRAHEDRON_MESH,))

WINDING_CAPACITANCE = FeatureType(
    WINDING_CAPACITANCE_FEATURE, 'Winding capacitance', 'monitor', None, result_kind='table', params=_PARAMS,
    summary='Capacitance between the turns of a coil, computed from its shape and wire: gives the self-resonance and '
            'the impedance seen at the terminals.',
    description=_DESCRIPTION, apply=_apply, result=_result, validate=_validate, memory_estimate=_memory,
    memory_estimate_context=True, grids=(TETRAHEDRON_MESH,))


def winding_capacitance_scalar_names(physics_spec) -> list:
    """<feature>_<key> scalar outputs of the enabled winding_capacitance, then of the winding_capacitance_matrix
    features (matrix_value_names)."""
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    names = [f'{feature.name}_{key}' for feature in enabled if feature.type == WINDING_CAPACITANCE_FEATURE
             for key in CAPACITANCE_RESULT_KEYS]
    for feature in enabled:
        if feature.type == WINDING_CAPACITANCE_MATRIX_FEATURE:
            grounded = isinstance(feature.params, dict) and feature.params.get('surroundings') == 'grounded'
            names += [f'{feature.name}_{key}'
                      for key in matrix_value_names(tuple(dict.fromkeys(_matrix_coils(physics_spec, feature))),
                                                   grounded)]
    return names


WINDING_CAPACITANCE_SCALARS_HELP = ('per enabled winding_capacitance <feature>_' + ', <feature>_'.join(
    CAPACITANCE_RESULT_KEYS) + ' as its table result (the coil with its capacitance across the terminals); per enabled '
    'winding_capacitance_matrix [F] <feature>_<terminal>_<terminal> (upper triangle; terminals <coil>_start, '
    '<coil>_end), <feature>_<coil>_<coil> per pair of coils (the ends of each joined) and, grounded, '
    '<feature>_<coil>_ground; ')
