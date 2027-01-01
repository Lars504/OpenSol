"""Model-layer 'winding' feature of magnetic_fields_h_transient (h_winding.py: a homogenised series winding of tapes or
wires): its Params, how its domains become turns (winding_cells), its validation, its turn table and the number of
turns for the estimates. Imports no cupy."""
import numpy as np

from ...core.backend import to_host
from ...model.definition_helpers import plain_number
from ...model.geometry import bounding_box, expand_entities, resolve_geometry
from ...model.schema import FeatureType, Issue, Param, feature_path
from ..circuit_feature import validate_circuit_drive
from .definition_waveforms import waveform_from_values, waveform_issues, waveform_params
from .h_winding import TURN_COLUMNS, turn_cells

WINDING_FEATURE = 'winding'
TRANSPORT_FEATURES = ('conductor', WINDING_FEATURE)   # the 2D H type's features with a prescribed or circuit current
_FACTOR_VARIABLES = ('turn', 'i', 'j', 'x', 'y')
_CURRENT = (('drive', ('current',)),)
_PARAMS = (
    Param('drive', 'choice', 'current', label='Drive', choices=('current', 'circuit'),
          choice_labels=(('current', 'Current waveform'), ('circuit', 'External circuit')),
          help="'current': the current below x the waveform through every turn; 'circuit': an external_circuit feature "
               'naming this winding (X element, current from n+ into it = along +z) sets the current; its voltage is '
               'the sum over the turns.',
          tip='Whether the current is given or set by an external circuit.'),
    Param('current', 'float', 0.0, label='Current per turn', unit='A', visible_if=_CURRENT,
          help='Amplitude of the current of one turn along +z (axisymmetric +phi), times the waveform; all '
               'tapes_parallel of the turn carry it together. Negative: into the plane (the return side '
               'of a coil as a second winding).',
          tip='Current that runs through every turn in series.'),
    *waveform_params(_CURRENT),
    Param('turns_x', 'int', 1, label='Turns along x', unit='1', min=1,
          help='Every selected rectangle (every copy of an array) holds turns_x x turns_y turns in equal cells: the '
               'pitch is its width / turns_x and its height / turns_y.',
          tip='Turns side by side along x in each selected rectangle. The pitch follows from its width.'),
    Param('turns_y', 'int', 1, label='Turns along y', unit='1', min=1,
          help='As turns_x, along y (axisymmetric: z).',
          tip='Turns above each other in each selected rectangle. The pitch follows from its height.'),
    Param('conductor_width', 'float', None, label='Conductor width', unit='m', min=0.0, min_exclusive=True,
          optional=True,
          help='With conductor_thickness the cross-section of one tape or wire, that critical_current_density and '
               'sigma_dc refer to (a REBCO tape: its layer of ~1 um with the J_c of the layer, or the whole tape with '
               'its engineering J_c). Its share of the cell of a turn scales J_c and the conductivity. Empty (both): '
               'the conductor fills its cell. Which side lies along x does not matter here: the anisotropy of J_c is '
               'set by tape_angle of the superconductor.',
          tip='Width of one tape or wire. Leave width and thickness empty when the conductor fills the whole turn.'),
    Param('conductor_thickness', 'float', None, label='Conductor thickness', unit='m', min=0.0, min_exclusive=True,
          optional=True, help='See conductor_width.', tip='Thickness of one tape or wire.'),
    Param('tapes_parallel', 'int', 1, label='Tapes in parallel', unit='1', min=1,
          help='Tapes or wires that share the current of a turn (needs conductor_width and conductor_thickness). The '
               'current divides freely within the cell of the turn, as between tapes soldered along their length. Also '
               'the way to take neighbouring turns together when the mesh is coarser than one: m times fewer turns, '
               'current and tapes_parallel m times as large (the voltage is then that of one turn of each group).',
          tip='Number of tapes that carry the current of one turn together.'),
    Param('critical_current_factor', 'expression', '1', label='Critical current factor', unit='1',
          variables=_FACTOR_VARIABLES,
          help='Factor of the J_c of each turn (> 0): a number or an expression of turn (1, 2, ... through the '
               'winding), i and j (its column and row in its rectangle, from 1), x and y [m] (its centre), e.g. '
               'where(turn == 7, 0.5, 1) for a damaged turn. Reaches the superconductor feature over the winding.',
          tip='Makes single turns weaker or stronger than the rest, for example where(turn == 7, 0.5, 1).'),
)
_DESCRIPTION = (
    'A winding of turns_x x turns_y turns in series in every selected rectangle (the copies of an array count as '
    'rectangles of their own, in the order of the selection, i fastest), each turn carrying the same current; a 1 x 1 '
    'winding takes domains of any shape. Homogenised: the tapes are not drawn or meshed. J is the mean over the cell '
    'of a turn and the conductor share fill = tapes_parallel x conductor_width x conductor_thickness / cell area '
    'scales J_c, sigma_dc and 1 / normal_resistivity, so |J| / J_c, E, losses and voltages are those of the tapes. '
    'Each turn has its own current constraint, as its own conductor feature would (screening currents circulate within '
    'a turn, not from turn to turn), so the AC loss of a stack of thin tapes is that of the tapes as long as its pitch '
    'is small against the tape width; not resolved: currents across the thickness of one tape (the loss of a field '
    'along its face) and the field between single tapes near the edges of the stack. A turn that is a normal conductor '
    'is solid metal spread over its cell: strands that force an even current (litz) are not modelled. '
    'The material of the domains: sigma_dc of the metal, or 0 with a superconductor feature over the same domains. '
    'Mesh the rectangles with elements no longer than a turn is high or wide (the cells need not follow the mesh; '
    'turns that it cannot tell apart are an error); several elements across the tape width resolve its loss. Blocks '
    'with the opposite current are a second winding feature with the negative current (in a circuit: a second X '
    'element with its nodes exchanged). Periodic conditions, held outer faces and infinite elements treat a turn as a '
    'conductor feature. An even mirror plane (symmetry) at a rectangle with one turn along its normal cuts that turn: '
    'current, conductor_width and conductor_thickness are those of the whole turn; beside several turns in a row it is '
    'the boundary between the first and its image, which are turns of their own (in no row and not in _voltage; loss '
    'and energy of the scalars count them). Scalars <feature>_current [A] (per turn), _voltage [V] (sum over the '
    'turns), _loss [W], _energy, _cycle_loss [J], _magnetization_x / _y [A/m] of the whole winding. An element that '
    'two turns share divides its loss between them. Result table: a row per turn at the '
    'latest step [' + ', '.join(name for name, _ in TURN_COLUMNS) + '], J_ratio the largest |J| / J_c of the turn, '
    'J_ratio_max that of the whole run (0 in a normal conductor); beside it the series times, winding_current, '
    'winding_voltage, winding_loss and winding_energy with a value per accepted step.')
_SERIES = ('winding_current', 'winding_voltage', 'winding_loss', 'winding_energy')


def _blocks(names, shapes) -> list:
    """The names with every array replaced by its copies (in order)."""
    blocks = []
    for name in names:
        shape = shapes[name]
        array = shape.kind == 'array' or shape.values.get('varied')
        blocks.extend(_blocks(shape.values['inputs'], shapes) if array else [name])
    return blocks


def winding_cells(ctx, label, names, turns_x, turns_y) -> list:
    """[((block, i, j, x, y), (mesh elements, shares))] per turn of the domain objects `names`; ValueError
    for blocks that are no rectangles (more than one turn) or reach out of the window."""
    mesh = ctx.domain.mesh
    cells = []
    for block in _blocks(names, ctx.resolved_geometry):
        window, inside = ctx.masks.object_mask(block)
        elements = np.arange(mesh.triangles.shape[0])[window][to_host(inside)]
        if not elements.size:
            raise ValueError(f"{label}: '{block}' covers no mesh element")
        corners = mesh.points[mesh.triangles[elements]].astype(np.float64)
        sides = corners[:, 1:] - corners[:, :1]
        area = 0.5 * np.abs(sides[:, 0, 0] * sides[:, 1, 1] - sides[:, 0, 1] * sides[:, 1, 0])
        box = bounding_box(block, ctx.resolved_geometry)
        if turns_x * turns_y > 1:
            kind, drawn = ctx.resolved_geometry[block].kind, (box[2] - box[0]) * (box[3] - box[1])
            if kind != 'rectangle':
                raise ValueError(f"{label}: '{block}' is a {kind}; {turns_x} x {turns_y} turns divide rectangles along "
                                 'x and y (draw rectangles, or set one turn per domain)')
            if abs(area.sum() / drawn - 1.0) > 1e-3:
                raise ValueError(f"{label}: '{block}' reaches out of the window ({area.sum() / drawn:.3g} of it is "
                                 'meshed): its turns would be cut. Draw it inside (at a mirror plane: up to it)')
        centres = corners.mean(axis=1)
        for index, (inside, share) in enumerate(turn_cells(corners, box, turns_x, turns_y)):
            covered = share @ area[inside]
            if not covered > 0.0:
                raise ValueError(f"{label}: a turn of '{block}' covers no mesh element")
            x, y = (share * area[inside]) @ centres[inside] / covered
            cells.append(((block, index % turns_x + 1, index // turns_x + 1, float(x), float(y)),
                          (elements[inside], share)))
    return cells


def _apply_winding(ctx, solver, feature_spec, values, selection):
    label = f"winding '{feature_spec.name}'"
    cells = winding_cells(ctx, label, selection.objects, values['turns_x'], values['turns_y'])
    places = np.array([cell[1:] for cell, _ in cells])
    names = dict(zip(_FACTOR_VARIABLES, (np.arange(1.0, len(cells) + 1.0), *places.T)))
    factors = np.broadcast_to(np.asarray(values['critical_current_factor'].evaluate({**ctx.parameters, **names}),
                                         dtype=np.float64), (len(cells),))
    bad = np.flatnonzero(~(factors > 0.0))
    if bad.size:
        raise ValueError(f"{label}: critical_current_factor = '{values['critical_current_factor'].text}' gives "
                         f'{factors[bad[0]]:g} in turn {bad[0] + 1}; it must be > 0 (a dead turn: a small number)')
    section = (None if values['conductor_width'] is None
               else values['tapes_parallel'] * values['conductor_width'] * values['conductor_thickness'])
    # a mirror plane that cuts a lone turn joins it with its image; turns in a row beside the plane are whole ones
    joins = tuple(axis for axis, count in (('x', values['turns_x']), ('y', values['turns_y'])) if count == 1)
    circuit = values['drive'] == 'circuit'
    return solver.add_winding(feature_spec.name, cells, 0.0 if circuit else values['current'],
                              'constant' if circuit else waveform_from_values(values, ctx.parameters),
                              drive=values['drive'], section=section, factors=factors,
                              joins=[joins] * len(cells))


def _validate_winding(vctx, physics_spec, feature_spec, values):
    """Errors: one of conductor_width / _thickness without the other, tapes_parallel without them, 'all' as its
    domains, a circuit drive without a circuit (validate_circuit_drive); drive 'current': the waveform checks."""
    path = feature_path(physics_spec, feature_spec)
    issues = validate_circuit_drive(vctx, physics_spec, feature_spec, values)
    if values.get('drive', 'current') == 'current':
        issues = issues + waveform_issues(vctx, physics_spec, feature_spec, values)
    sized = [values.get(name) is not None for name in ('conductor_width', 'conductor_thickness')]
    if sized[0] != sized[1]:
        issues.append(Issue('error', path, 'set both conductor_width and conductor_thickness, or neither (the '
                                           'conductor then fills the cell of its turn)'))
    elif not sized[0] and (values.get('tapes_parallel') or 1) > 1:
        issues.append(Issue('error', path, 'tapes_parallel counts conductors of conductor_width x '
                                           'conductor_thickness: set both'))
    if 'all' in feature_spec.selection:
        issues.append(Issue('error', path, "select the drawn domains of the winding, not 'all'"))
    return issues


def _winding_result(session, solver, winding, feature_spec, options):
    """One table row per turn at the latest step (TURN_COLUMNS), the winding's totals as keys and its series."""
    scalars = solver.scalars()
    scale = solver.region_scale(winding) if scalars else 1.0
    history = winding.history
    series = (winding.joined * np.asarray(history.currents), np.asarray(history.voltages),
              scale * np.asarray(history.losses), scale * np.asarray(history.energies))
    return {'kind': 'table', 'columns': [name for name, _ in TURN_COLUMNS], 'units': [unit for _, unit in TURN_COLUMNS],
            'rows': winding.rows(solver.depth) if scalars else [],
            **{key: scalars.get(f'{winding.name}_{key}', 0.0)
               for key in ('current', 'voltage', 'loss', 'energy', 'cycle_loss')},
            'time': solver.time, 'times': list(history.times),
            **{name: values.tolist() for name, values in zip(_SERIES, series)}}


def driven_transport(physics_spec, parameters) -> list:
    """The enabled conductor / winding features whose current may be nonzero (an amplitude, or drive 'circuit')."""
    return [feature for feature in physics_spec.features if may_drive(feature, parameters)]


def may_drive(feature, parameters) -> bool:
    if not feature.enabled or feature.type not in TRANSPORT_FEATURES:
        return False
    params = feature.params if isinstance(feature.params, dict) else {}
    return params.get('drive', 'current') == 'circuit' or plain_number(params.get('current', 0.0), parameters) != 0.0


def winding_turns(context) -> int:
    """Turns of the enabled windings (estimates); a winding whose numbers or domains do not evaluate counts 1."""
    windings = [feature for feature in context.physics_spec.features
                if feature.enabled and feature.type == WINDING_FEATURE]
    if not windings:
        return 0
    shapes = resolve_geometry(context.spec, context.parameters, errors={})
    turns = 0
    for feature in windings:
        per_block = [plain_number(feature.params.get(name, 1), context.parameters) for name in ('turns_x', 'turns_y')]
        names = [name for name in expand_entities(context.spec, feature.selection) if name in shapes]
        turns += max(1, int((per_block[0] or 1) * (per_block[1] or 1)) * len(_blocks(names, shapes)))
    return turns


def winding_feature(grids) -> FeatureType:
    return FeatureType(WINDING_FEATURE, 'Winding', 'domain_condition', 'domain', params=_PARAMS, result_kind='table',
                       summary='Many turns of tape or wire in series inside the selected rectangles, without drawing '
                               'them one by one; reports current, voltage and loss per turn.',
                       description=_DESCRIPTION, apply=_apply_winding, result=_winding_result,
                       validate=_validate_winding, grids=grids)
