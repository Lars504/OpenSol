"""Features of the FEM solids (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra) that reduce an
eigenfrequency study to a small model: reduced_model (oscillators with an electrical port, written as a SPICE subcircuit
or a Verilog-A module; runtime reduced_model.py, reduced_model_export.py) and component_reduction (Craig-Bampton
matrices on interface faces; runtime craig_bampton.py): params, apply, results, validation, memory."""
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...core.verilog_a_text import RESERVED_WORDS
from ...fem.diffusion import lagrange_entries_per_dof
from ...model.definition_helpers import EXPORT_CLASH_NOTE, element_order
from ...model.geometry import expand_entities
from ...model.schema import EIGENFREQUENCY_STUDY, FeatureType, Issue, Param, feature_path
from ...solvers.direct_estimates import mesh_superlu_bytes
from .craig_bampton import FREQUENCY_MARGIN
from .craig_bampton import TABLE_COLUMNS as COMPONENT_COLUMNS
from .definition_common import SUPPORT_FEATURES, _solid_settings, background_context, modal_kept_count, solid_part
from .definition_electromechanical import _electrode_connections, _mirror_issues
from .definition_interface_layer import SPRING_FEATURE
from .definition_modal_response import _direction, _direction_issues, _direction_params, _require_fem
from .definition_rotating_frame import displacement_dofs, modal_study_warning, refusal_issues, symmetry_axes
from .reduced_model import SPICE, TABLE_COLUMNS, VERILOG_A

REDUCED_MODEL, COMPONENT_REDUCTION = 'reduced_model', 'component_reduction'
_TRANSDUCER = 'electrostatic_transducer'
_PERIODIC = ('periodic_x', 'periodic_y', 'periodic_z')
_AXES = 'xyz'


# ---- params ----
def _points(dimensions, use) -> Param:
    axes = _AXES[:dimensions]
    return Param('points', 'table', None, label='Output points', optional=True,
                 columns=tuple((axis, 'm') for axis in axes),
                 help=f"Rows of {', '.join(axes)}: the displacement of the solid's mesh node nearest to row k {use}",
                 tip='Places whose motion you want to see at the outside of the small model.')


def _model_params(dimensions) -> tuple:
    base = (('base_acceleration', (True,)),)
    depth = () if dimensions == 3 else (
        Param('depth', 'float', None, label='Depth', unit='m', min=0.0, min_exclusive=True, optional=True,
              help='Length of a planar solid out of the plane, so that masses, charges and currents are those of the '
                   'device. Empty: per metre of depth. Not with a thickness setting (which is used) or axisymmetric.',
              tip='How deep the device is out of the drawing. Leave it empty to get values per metre of depth.'),)
    return (
        Param('mode_numbers', 'float_list', None, label='Modes', unit='1', min=1.0, optional=True,
              help='Resonance numbers to keep (resonance_table), distinct integers. Empty: every mode solved. The '
                   'others count with their response at rest.',
              tip='Which vibrations the small model contains. Leave it empty to use all that were found.'),
        Param('damping_ratio', 'float', 0.01, label='Damping ratio', unit='1', min=1e-9, max=0.99,
              help='Damping ratio zeta of every mode (quality factor Q = 1 / (2 zeta)). The default is a placeholder.',
              tip='How strongly the vibrations are damped, as a fraction of critical damping: 0.5 divided by the '
                  'quality factor.'),
        Param('damping_table', 'table', None, label='Damping per mode', optional=True, min=0.0,
              columns=(('resonance_number', '1'), ('damping_ratio', '1')),
              help='Rows of resonance number and damping ratio (> 0, < 1) that replace damping_ratio.',
              tip='Give single vibrations their own damping, for example from a gas film or a measurement.'),
        Param('base_acceleration', 'bool', True, label='Input: acceleration of the base',
              help='An input pin for the acceleration of all supports along the direction; displacements are relative '
                   'to them.',
              tip='Lets the circuit shake the part, as for an accelerometer.'),
        *_direction_params(dimensions, base),
        Param('use_loads', 'bool', False, label='Input: loads of the solid',
              help='An input pin that multiplies every load of this solid (tractions, pressures, body forces, frame '
                   'loads) by one factor. Not with stress_stiffening, geometric_nonlinearity or an '
                   'electrostatic_transducer, where the loads make the static state.',
              tip='Lets the circuit switch or modulate the forces you put on the part, all together.'),
        Param('electrode', 'str', '', label='Electrode',
              help='Name of the electrode whose voltage drives the solid and whose current the port draws: an '
                   'electrode feature (connection voltage) of a piezoelectric solid, or the electrode of its '
                   'electrostatic_transducer (small_signal constant_voltage; the voltage is then the change on top of '
                   'the bias). Empty: no electrical port.',
              tip='Name of the electrode that is connected to the circuit. Leave it empty for a purely mechanical '
                  'model.'),
        *depth,
        _points(dimensions, "is the output u<k>_x, u<k>_y .. (one pin per component)."),
        Param('file_format', 'choice', SPICE, label='File', choices=(SPICE, VERILOG_A),
              choice_labels=((SPICE, 'SPICE subcircuit'), (VERILOG_A, 'Verilog-A module')),
              help='spice: <feature>.sub with R, L, C, linear controlled sources and 0 V sources only; verilog_a: '
                   '<feature>.va. Same equations and pins; use two features for both.',
              tip='The kind of file your circuit simulator reads.'),
        Param('displacement_scale', 'float', 1e-9, label='Displacement per volt', unit='m/V', min=0.0,
              min_exclusive=True,
              help='1 V inside the file and at the output pins stands for this displacement. Near the expected '
                   'amplitude: simulators resolve about 1e-6 V.',
              tip='Choose about the size of the motion you expect, so that the circuit simulator works with voltages '
                  'around 1 V.'),
        Param('acceleration_scale', 'float', 1.0, label='Acceleration per volt', unit='m/s^2/V', min=0.0,
              min_exclusive=True, visible_if=base,
              help='1 V at the pin acceleration stands for this acceleration (9.80665: 1 V = 1 g).',
              tip='How much acceleration one volt at the input means.'))


# ---- apply and results ----
def _apply_model(dimensions):
    def apply(ctx, solver, feature_spec, values, selection):
        from .reduced_model import ReducedModelFeature
        _require_fem(solver, feature_spec)
        if values['electrode'].strip() and solver.piezoelectric and mirror_faces(ctx.spec):
            raise ValueError(f"{REDUCED_MODEL} '{feature_spec.name}': a piezoelectric vibration is not modelled across "
                             'a mirror plane: draw the full structure')
        return ReducedModelFeature(
            feature_spec.name, file_format=values['file_format'], displacement_scale=values['displacement_scale'],
            acceleration_scale=values['acceleration_scale'], mode_numbers=values['mode_numbers'] or None,
            damping_ratio=values['damping_ratio'], damping_table=tuple(values['damping_table'] or ()),
            direction=_direction(values, dimensions) if values['base_acceleration'] else None,
            loads=values['use_loads'], electrode=values['electrode'].strip(), points=tuple(values['points'] or ()),
            depth=values.get('depth'))
    return apply


def _apply_component(ctx, solver, feature_spec, values, selection):
    from .craig_bampton import CraigBamptonFeature
    _require_fem(solver, feature_spec)
    tetrahedra = ctx.domain.grid_kind == TETRAHEDRON_MESH
    outer = solver.system.face_faces if tetrahedra else solver.system.face_edges
    drawn = ctx.boundary_faces if tetrahedra else ctx.boundary_edges
    interfaces = [(name, outer(name)) for name in selection.outer_faces]
    interfaces += [(name, drawn([name])) for name in selection.objects]
    return CraigBamptonFeature(feature_spec.name, interfaces, values['n_modes'], values['points'] or ())


def _result(session, solver, runtime, feature_spec, options):
    return runtime.result(solver)


# ---- validation ----
def _common_issues(vctx, physics_spec, feature_spec, extra=()) -> list:
    path = feature_path(physics_spec, feature_spec)
    issues = (refusal_issues(vctx, physics_spec, feature_spec, (*_PERIODIC, *extra))
              + modal_study_warning(vctx, physics_spec, feature_spec))
    if _solid_settings(vctx, physics_spec).get('out_of_plane') == 'generalized_plane_strain':
        issues.append(Issue('error', path, f'{feature_spec.type} is not available with out_of_plane '
                                           'generalized_plane_strain'))
    return issues


def _transducers(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == _TRANSDUCER]


def _electrode_issues(vctx, physics_spec, path, name) -> list:
    """Errors for an electrode that gives no port."""
    if _solid_settings(vctx, physics_spec).get('piezoelectric'):
        issues = _mirror_issues(vctx, path)
        connections = _electrode_connections(vctx, physics_spec)
        if name not in connections:
            issues.append(Issue('error', path, f"electrode '{name}' is no enabled electrode of '{physics_spec.name}' "
                                               f"(enabled: {', '.join(connections) or 'none'})"))
        elif connections[name] not in (None, 'voltage'):
            issues.append(Issue('error', path, f"electrode '{name}' has connection {connections[name]}: set voltage; "
                                               'the circuit around it goes into the netlist'))
        elif not any(connection in (None, 'voltage') for other, connection in connections.items() if other != name):
            issues.append(Issue('error', path, f"'{name}' is the only voltage electrode: a second one (the ground) "
                                               'must take the opposite charge'))
        return issues
    transducers = _transducers(physics_spec)
    if not transducers:
        return [Issue('error', path, f"electrode '{name}' needs the piezoelectric setting or an {_TRANSDUCER} feature "
                                     'on the solid')]
    params = transducers[0].params if isinstance(transducers[0].params, dict) else {}
    issues = []
    if params.get('electrode', '') != name:
        issues.append(Issue('error', path, f"the solid's transducer '{transducers[0].name}' drives the electrode "
                                           f"'{params.get('electrode', '')}', not '{name}'"))
    if params.get('small_signal', 'constant_voltage') != 'constant_voltage':
        issues.append(Issue('error', path, f"set small_signal constant_voltage on '{transducers[0].name}': the circuit "
                                           'sets the voltage of this port'))
    return issues


def _validate_model(dimensions):
    def validate(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        settings = _solid_settings(vctx, physics_spec)
        issues = _common_issues(vctx, physics_spec, feature_spec)
        name = values['electrode'].strip()
        if values['base_acceleration']:
            issues += _direction_issues(vctx, physics_spec, feature_spec, values, dimensions)
        elif not name and not values['use_loads']:
            issues.append(Issue('error', path, 'the model has no input: switch base_acceleration or use_loads on, or '
                                               'name an electrode'))
        if name:
            issues += _electrode_issues(vctx, physics_spec, path, name)
        if values['use_loads'] and (settings.get('stress_stiffening') or settings.get('geometric_nonlinearity')
                                    or _transducers(physics_spec)):
            issues.append(Issue('error', path, 'use_loads with stress_stiffening, geometric_nonlinearity or an '
                                               f'{_TRANSDUCER}: the loads would be the static state of the modes and '
                                               'an input at once'))
        modes = list(values['mode_numbers'] or ())
        kept = modal_kept_count(vctx) if background_context(vctx, physics_spec).study_type == EIGENFREQUENCY_STUDY \
            else None
        if any(number != int(number) for number in modes) or len(set(modes)) != len(modes):
            issues.append(Issue('error', path, 'mode_numbers must be distinct integers'))
        elif modes and kept is not None and max(modes) > kept:
            issues.append(Issue('error', path, f'mode {int(max(modes))} exceeds the {kept} mode(s) the study keeps: '
                                               'raise n_resonances'))
        rows = [tuple(row) for row in values['damping_table'] or ()]
        if any(not 0.0 < ratio < 1.0 for _, ratio in rows) or len({number for number, _ in rows}) != len(rows):
            issues.append(Issue('error', path, 'damping_table needs one row per mode with a ratio above 0 and below 1'))
        elif any(number != int(number) or number < 1 or (modes and number not in modes) or (kept or number) < number
                 for number, _ in rows):
            issues.append(Issue('error', path, 'damping_table names a mode that is not in the model'))
        if values.get('depth') is not None and (settings.get('thickness') is not None
                                                or settings.get('geometry') == 'axisymmetric'):
            issues.append(Issue('error', path, 'depth is for a planar solid without a thickness setting: leave it '
                                               'empty'))
        if values['file_format'] == VERILOG_A and feature_spec.name in RESERVED_WORDS:
            issues.append(Issue('error', path, f"'{feature_spec.name}' is a word of Verilog-A and cannot name the "
                                               'module: rename the feature'))
        if symmetry_axes(vctx, physics_spec):
            issues.append(Issue('info', path, 'the solid is cut at symmetry planes: the model holds its symmetric '
                                              'modes only; masses and loads are those of the drawn part (with a '
                                              'transducer: of the whole device)'))
        return issues
    return validate


def _validate_component(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _common_issues(vctx, physics_spec, feature_spec, ('piezoelectric',))
    if _transducers(physics_spec):
        issues.append(Issue('error', path, f'{COMPONENT_REDUCTION} is not available with an {_TRANSDUCER}'))
    try:
        chosen = set(expand_entities(vctx.spec, feature_spec.selection))
        for feature in physics_spec.features:
            if feature.enabled and feature.type in SUPPORT_FEATURES and feature.type != SPRING_FEATURE:
                shared = sorted(chosen.intersection(expand_entities(vctx.spec, feature.selection)))
                if shared:
                    issues.append(Issue('error', path, f"'{feature.name}' holds {', '.join(shared)}: an interface must "
                                                       'be free to move, the system model holds it'))
    except (ValueError, TypeError):   # an unresolved selection is reported at its feature
        pass
    return issues


# ---- memory ----
def _factor_items(mesh, context) -> list:
    nodes = displacement_dofs(mesh, context)[0]
    settings = context.physics_spec.settings if isinstance(context.physics_spec.settings, dict) else {}
    components = (3 if mesh.kind == TETRAHEDRON_MESH else 2) + bool(settings.get('piezoelectric'))
    order, unknowns = element_order(settings), components * nodes
    return [('reduced model: factor of the static shapes (host, counted fill)', mesh_superlu_bytes(
        mesh, order, unknowns, components * lagrange_entries_per_dof(mesh, order) * unknowns, components,
        part=solid_part(context.spec, mesh, settings)))]


def _model_memory(values, n_selected_cells, mesh, context):
    return MemoryEstimate.from_items(host_items=tuple(_factor_items(mesh, context)))


def _component_memory(values, n_selected_cells, mesh, context):
    dimensions = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    columns = int(values['n_modes']) + 12
    basis = 3 * FLOAT64_BYTES * columns * dimensions * displacement_dofs(mesh, context)[0]
    return MemoryEstimate.from_items(host_items=(
        *_factor_items(mesh, context), ('component reduction: constraint and vibration shapes', basis)))


# ---- features ----
_LIMITS = ('Not with an elastic PML, periodic axes, azimuthal or guided modes, generalized plane strain, the mixed '
           'formulation or modes damped by the material (mechanical_loss_factor). ')


def reduced_model_features(grid, dimensions) -> tuple:
    """The reduced_model and component_reduction FeatureTypes of a 2D / 3D solid on its mesh kind `grid`."""
    motions = ('x, y, z and the rotations rx, ry, rz' if dimensions == 3 else
               'x, y and the rotation rz; axisymmetric: only y')
    return (
        FeatureType(
            REDUCED_MODEL, 'Reduced model for circuits', 'monitor', None, result_kind='table', grids=(grid,),
            params=_model_params(dimensions),
            summary='Turns the vibrations of a part into a small model for a circuit simulator: a SPICE subcircuit or '
                    'a Verilog-A module with the electrode as its port.',
            description=('One oscillator per mode of the eigenfrequency study, driven by the acceleration of the base, '
                         'the loads of the solid and the voltage of one electrode; outputs are displacements at '
                         'points and the current of the electrode. The modes left out answer as at rest (residual '
                         'flexibility and the correct low-frequency capacitance, from one more factorisation of the '
                         'solid when the result is read), so the model is exact at rest; the error of that part grows '
                         'as (f / left_out_frequency)^2. The solid needs supports that stop every rigid motion. '
                         "Result 'table' per mode: "
                         f"{', '.join(TABLE_COLUMNS)} (modes scaled to a peak of 1; electrode_charge is also the modal "
                         'force per volt; NaN without that input). Extras left_out_frequency (weighted mean of the '
                         'left-out modes, the lowest input), static_capacitance, residual_capacitance (static less '
                         'the motional ones), warnings. File (export_file, written into the run directory; '
                         f'{EXPORT_CLASH_NOTE}): pins p, n (with an electrode), acceleration, loads, then u<k>_x .. '
                         'per point, voltages to node 0 with the scales below; its header states bias, modes and '
                         'limits. Linear about the present state: no pull-in, no amplitude-dependent stiffness, no '
                         'noise. The file is checked with small solvers of this package only, never with a real '
                         f'circuit simulator. {_LIMITS}'),
            apply=_apply_model(dimensions), result=_result, validate=_validate_model(dimensions),
            memory_estimate=_model_memory, memory_estimate_context=True),
        FeatureType(
            COMPONENT_REDUCTION, 'Component reduction (Craig-Bampton)', 'monitor', 'boundary', result_kind='table',
            grids=(grid,),
            params=(
                Param('n_modes', 'int', 10, label='Fixed-interface modes', min=1, max=1000,
                      help='Lowest vibration modes with every interface held that the matrices keep. Rule of thumb: '
                           f'up to {FREQUENCY_MARGIN:g} times the highest frequency of interest or more.',
                      tip='More modes make the reduced part right up to higher frequencies.'),
                _points(dimensions, 'is a row u<k>_x .. of the matrix recovery.')),
            summary='Reduces a part to small stiffness and mass matrices on the faces where it is attached, for a '
                    'model of the whole assembly.',
            description=(f'Each selected face or outline is one interface that moves as a rigid body ({motions}, about '
                         'the centre of the box around its nodes): right where something much stiffer is attached, '
                         'too stiff otherwise. Stiffness and mass on these motions (static shapes of the part) and on '
                         'the lowest n_modes modes with the interfaces held; the static stiffness between the '
                         'interfaces is exact for rigid ones, frequencies converge from above. Interfaces must not '
                         'touch each other or a held face; the part may otherwise be free (target_frequency > 0 '
                         "then). Needs an eigenfrequency study, whose modes check the result: 'table' "
                         f"{', '.join(COMPONENT_COLUMNS)} compares each with the reduced mode of the closest shape, "
                         'interfaces free (shape_match 1 = same shape). File <feature>.json (export_file): dofs, '
                         'stiffness, mass, load (the loads of the solid), recovery (displacement of the points) in SI '
                         'units, planar per metre of depth or times thickness; interface rotations in rad, mode '
                         'amplitudes with modal mass 1. No OpenSol physics reads the matrices; from Python: '
                         f'craig_bampton.CraigBamptonModel. No damping. {_LIMITS}Not piezoelectric.'),
            apply=_apply_component, result=_result, validate=_validate_component,
            memory_estimate=_component_memory, memory_estimate_context=True))
