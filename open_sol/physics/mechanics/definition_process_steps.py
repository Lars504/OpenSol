"""Features of the linear FEM solids (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra) for layers that
are deposited, etched and released in sequence: process_step (one feature per step) and process_history (curvature and
bow of a face after every step); params, apply, results, validation, estimates (runtime: process_steps.py)."""
import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import FACES_3D
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...model.definition_helpers import element_order, is_axisymmetric
from ...model.geometry import expand_entities
from ...model.schema import (EIGENFREQUENCY_STUDY, STATIONARY_STUDY, FeatureType, Issue, Param, feature_path)
from .definition_common import SYMMETRY_FEATURE, solid_scalar_dofs
from .definition_rotating_frame import displacement_dofs

PROCESS_STEP, PROCESS_HISTORY = 'process_step', 'process_history'
DEPOSIT, REMOVE, TEMPERATURE = 'deposit', 'remove', 'temperature'   # = process_steps.ACTIONS
_UPPER, _LOWER = 'upper', 'lower'
_AXES = 'xyz'
_STUDIES = (STATIONARY_STUDY, EIGENFREQUENCY_STUDY)
_DOMAIN_HOLDS = ('fixed_domain', 'prescribed_displacement_domain')
_BOUNDARY_FEATURES = ('fixed', 'roller', SYMMETRY_FEATURE, 'displacement', 'boundary_load')
# what knows (or need not know) that elements come and go; every other feature refuses the steps
_COMPATIBLE = frozenset({PROCESS_STEP, PROCESS_HISTORY, *_DOMAIN_HOLDS, *_BOUNDARY_FEATURES, 'segment_load',
                         'body_force', 'acceleration_load', 'solid_probe', 'resonance_table', 'safety_factor'})
_LOCAL_NODES = {(2, 1): 3, (2, 2): 6, (3, 1): 4, (3, 2): 10}         # (dimensions, order): nodes of an element
_ENTRIES_PER_UNKNOWN = {(2, 1): 14, (2, 2): 23, (3, 1): 45, (3, 2): 84}   # stiffness matrix, rounded

_STEP_PARAMS = (
    Param('action', 'choice', DEPOSIT, label='What happens', choices=(DEPOSIT, REMOVE, TEMPERATURE),
          choice_labels=((DEPOSIT, 'Deposit the selected domains'), (REMOVE, 'Etch or release the selected domains'),
                         (TEMPERATURE, 'Change the temperature only')),
          help="deposit: the selected domains come into being with the stress initial_stress_* of their material, on "
               'the structure as deformed by then. remove: they vanish with stiffness, stress and loads. temperature: '
               'nothing but the temperature changes (no domains).',
          tip='Whether this step adds the selected material, takes it away, or only heats or cools the structure.'),
    Param('temperature', 'float', 293.15, label='Temperature', unit='K', min=0.0, min_exclusive=True,
          help='Temperature of the whole structure during and after this step, until a later step sets another. A '
               'deposited domain has no thermal strain at the temperature of its deposit; domains present from the '
               'start have none at that of the first step. Works through alpha of the materials.',
          tip='Process temperature. Finish with a step at room temperature to see the cooled part.'),
)


def _history_params(dimensions) -> tuple:
    axes = tuple(_AXES[:dimensions])
    return (
        Param('normal', 'choice', axes[-1], label='Face normal to', choices=axes,
              help='Axis the fitted flat face stands normal to (axisymmetric: y, the axis of the rings).',
              tip='Direction in which the bow is measured: across the layers.'),
        Param('side', 'choice', _LOWER, label='Side', choices=(_UPPER, _LOWER),
              choice_labels=((_UPPER, 'Upper face (largest coordinate)'), (_LOWER, 'Lower face')),
              help='upper / lower: the flat part of the selected outlines with the largest / smallest coordinate along '
                   'the normal.',
              tip='Which face of the selected body is fitted. The underside of the substrate is always there.'),
        Param('fit_share', 'float', 1.0, label='Fitted share of the width', unit='1', min=0.05, max=1.0,
              help='Central part of the face (per direction) whose nodes the fit uses; below 1 it leaves out the free '
                   'edges, where the film stress builds up over about one thickness.',
              tip='Use 0.6 or so to keep the edges out of the fit.'),
        Param('span', 'float', None, label='Width for the bow', unit='m', min=0.0, min_exclusive=True, optional=True,
              help='Width or wafer diameter D the bow refers to: bow = -(mean curvature) D^2 / 8. Empty: the width of '
                   'the face (3D: its middle above its corners).',
              tip='Diameter of the whole wafer if only a part of it is modelled. Empty: the modelled width.'),
    )


# ---- apply and results ----
def _host_mask(mask) -> np.ndarray:
    return np.asarray(to_host(mask), dtype=bool).reshape(-1)


def _sequence(solver, feature_spec):
    from .solver_fem import SolidMechanicsFEMPhysics
    from .solver_fem3d import SolidMechanicsFEMPhysics3D
    if not isinstance(solver, (SolidMechanicsFEMPhysics, SolidMechanicsFEMPhysics3D)):
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}' needs a linear solid on a triangle or tetrahedron "
                         'mesh')
    return solver.process_sequence()


def _apply_step(ctx, solver, feature_spec, values, selection):
    from .process_steps import ProcessStep
    parts = {name: _host_mask(ctx.domain_mask([name])) for name in selection.objects}
    return _sequence(solver, feature_spec).add(ProcessStep(feature_spec.name, values['action'], values['temperature'],
                                                          parts))


def _apply_history(dimensions):
    def apply(ctx, solver, feature_spec, values, selection):
        from .process_steps import BowProfile, flat_face
        sequence = _sequence(solver, feature_spec)
        system = solver.system
        if dimensions == 3:
            nodes, full = system.dofs_of_faces(ctx.boundary_faces(selection.entities)), system.full
        else:
            nodes, full = system.global_ids_of_edges(ctx.boundary_edges(selection.entities)), system.full_dofs
        points = full.dof_points()[nodes]
        axis = _AXES.index(values['normal'])
        try:
            face = flat_face(points, axis, values['side'] == _UPPER)
        except ValueError as exc:
            raise ValueError(f"process_history '{feature_spec.name}': {exc}") from None
        return sequence.add_profile(BowProfile(
            feature_spec.name, nodes[face], points[face], axis, values['fit_share'], values['span'],
            dimensions == 2 and solver.axisymmetric))
    return apply


def _step_result(session, solver, step, feature_spec, options):
    return solver.process_steps.step_table(step)


def _history_result(session, solver, profile, feature_spec, options):
    return solver.process_steps.history_table(profile)


# ---- validation ----
def _enabled(physics_spec, kind) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == kind]


def _names(vctx, feature) -> list:
    """Entities of a selection; [] when it does not resolve (reported elsewhere)."""
    try:
        return expand_entities(vctx.spec, feature.selection)
    except (ValueError, TypeError):
        return []


def _validate_step(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    names = _names(vctx, feature_spec)
    if 'all' in names:
        return [Issue('error', path, "process_step: name the domains of the step instead of 'all'")]
    if values['action'] == TEMPERATURE and names:
        return [Issue('error', path, 'process_step: a temperature step acts on the whole structure: clear its '
                                     'selection, or choose deposit or remove')]
    if values['action'] != TEMPERATURE and not names:
        return [Issue('error', path, f"process_step: select the domains to {values['action']} (or choose the action "
                                     'temperature)')]
    return []


def _validate_history(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if not _enabled(physics_spec, PROCESS_STEP):
        issues.append(Issue('error', path, 'process_history lists the states of process_step features: add them'))
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if is_axisymmetric(settings) and values['normal'] != 'y':
        issues.append(Issue('error', path, "process_history: an axisymmetric solid bows along its axis: normal 'y'"))
    return issues


def _action(feature) -> str:
    return (feature.params or {}).get('action', DEPOSIT)


def _sequence_issues(vctx, physics_spec, steps) -> tuple:
    """(issues, names of the domains some step deposits or removes): a deposit of what is there, a removal of what is
    not, by the domain names (overlapping drawings are found at the build)."""
    issues, present = [], {}
    for step in steps:
        action = _action(step)
        if action == TEMPERATURE:
            continue
        for name in _names(vctx, step):
            there = present.get(name, action != DEPOSIT)   # a domain first met in a removal was there from the start
            if there == (action == DEPOSIT):
                state = 'there already' if there else 'not there'
                issues.append(Issue('error', feature_path(physics_spec, step),
                                    f"process_step: '{name}' is {state} at this step ({action}); the steps run in the "
                                    'order of the features'))
            present[name] = action == DEPOSIT
    return issues, set(present)


def _refused_settings(settings) -> list:
    named = (('geometric_nonlinearity', 'geometric_nonlinearity'), ('piezoelectric', 'piezoelectric'),
             ('axial_wavenumber', 'axial_wavenumber (guided modes)'), ('azimuthal_order', 'azimuthal_order > 0'))
    refused = [text for name, text in named if settings.get(name)]
    if settings.get('formulation') == 'mixed':
        refused.append('formulation mixed')
    if settings.get('out_of_plane') == 'generalized_plane_strain':
        refused.append('out_of_plane generalized_plane_strain')
    if any(settings.get(f'periodic_{axis}') for axis in _AXES):
        refused.append('periodic axes')
    if any(name.startswith('pml_') and value is True for name, value in settings.items()):
        refused.append('an elastic PML')
    return refused


def _refers_to(vctx, physics_spec) -> list:
    """'physics.feature' of the enabled features of other physics that read this solid."""
    found = []
    for other in vctx.spec.physics:
        if other.name == physics_spec.name:
            continue
        try:
            physics_type = vctx.registry.physics_type(other.type)
        except KeyError:
            continue   # an unknown type is reported elsewhere
        types = {feature_type.name: feature_type for feature_type in physics_type.features}
        for feature in other.features:
            params = types[feature.type].params if feature.enabled and feature.type in types else ()
            if any(param.ref_kind == 'physics' and (feature.params or {}).get(param.name) == physics_spec.name
                   for param in params):
                found.append(f'{other.name}.{feature.name}')
    return found


def process_issues(vctx, physics_spec, settings_values, path, fem) -> list:
    """Physics-level rules of a solid with process steps (fem: it runs on its triangle / tetrahedron mesh)."""
    steps = _enabled(physics_spec, PROCESS_STEP)
    if not (steps and fem):
        return []   # another mesh: refused by the grids of the features
    issues, moving = _sequence_issues(vctx, physics_spec, steps)
    if vctx.study_type not in _STUDIES:
        issues.append(Issue('error', path, f"process steps are solved in {' and '.join(_STUDIES)} studies, not in "
                                           f'{vctx.study_type}'))
    elif vctx.study_type == EIGENFREQUENCY_STUDY and not settings_values.get('stress_stiffening'):
        issues.append(Issue('warning', path, 'process steps: without the setting stress_stiffening the modes know '
                                             'which domains are left but not their stress; the step tables stay empty'))
    refused = _refused_settings(settings_values)
    refused += sorted({feature.type for feature in physics_spec.features
                       if feature.enabled and feature.type not in _COMPATIBLE})
    refused += [f"the coupling '{coupling.name}'" for coupling in vctx.spec.couplings
                if coupling.enabled and physics_spec.name in (coupling.source, coupling.target)]
    refused += [f'the feature {name}' for name in _refers_to(vctx, physics_spec)]
    study = vctx.spec.study
    if study.adaptation is not None:
        refused.append('mesh adaptation')
    if any(part is not None and getattr(part, 'reuse_build', False) for part in (study.sweep, study.parameter_study)):
        refused.append('reuse_build of a sweep')
    if refused:
        issues.append(Issue('error', path, f"process steps are not available with {', '.join(refused)}"))
    for feature in physics_spec.features:
        if not feature.enabled or feature.type not in (*_DOMAIN_HOLDS, *_BOUNDARY_FEATURES):
            continue
        names = [name for name in _names(vctx, feature) if name not in FACES_3D]
        if feature.type in _DOMAIN_HOLDS and 'all' in names:
            names = sorted(moving)
        shared = [name for name in names if name in moving]
        if shared:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} on '{', '.join(shared)}': a process step deposits or removes it, but "
                                'a hold or surface load stays at every step and would act on what is left beside it; '
                                'use an outer face of the model or a domain that is always there'))
    return issues


# ---- estimates ----
def _step_memory(dimensions):
    def memory_estimate(values, n_selected_cells, mesh, context):
        if values['action'] != DEPOSIT:
            return MemoryEstimate.from_items()
        _, order = displacement_dofs(mesh, context)
        return MemoryEstimate.from_items(host_items=(
            ('process step: displacement at the deposit per element',
             int(FLOAT64_BYTES * dimensions * _LOCAL_NODES[dimensions, order] * n_selected_cells)),))
    return memory_estimate


def with_process_time(estimate, fem_kind, dimensions):
    """time_estimate of a solid type: `estimate` + an assembly, factorisation and solve per process step, a second one
    per deposit (the displacement of the film's own nodes)."""
    def time_estimate(settings_values, mesh, context):
        base = estimate(settings_values, mesh, context)
        steps = _enabled(context.physics_spec, PROCESS_STEP)
        if mesh.kind != fem_kind or not steps:
            return base
        order = element_order(settings_values)
        unknowns = dimensions * float(solid_scalar_dofs(context.spec, mesh, settings_values))
        entries = _ENTRIES_PER_UNKNOWN[dimensions, order] * unknowns
        actions = [_action(step) for step in steps]
        assemblies = 1.0 + sum(action != TEMPERATURE for action in actions)
        factors = assemblies + actions.count(DEPOSIT)
        item = te.TimeItem('process steps: assembly and stresses (guess)', 'step', assemblies, 'guess',
                           (te.HostStream(20.0 * FLOAT64_BYTES * entries), te.PythonCalls(300.0)))
        return te.combine((base, te.TimeEstimate((item,)), context.solver_work(
            'linear', unknowns=unknowns, nnz=entries, value_bytes=FLOAT64_BYTES, dimensions=dimensions,
            solves=2.0 * len(steps) + 1.0, factorizations=factors)))
    return time_estimate


# ---- features ----
def process_features(grid, dimensions) -> tuple:
    """The process_step and process_history FeatureTypes of a 2D / 3D solid on its mesh kind `grid`."""
    stresses = 'xx, yy, zz, xy' if dimensions == 2 else 'xx, yy, zz, xy, xz, yz'
    return (
        FeatureType(
            PROCESS_STEP, 'Process step', 'domain_condition', 'domain', params=_STEP_PARAMS, min_entities=0,
            result_kind='table', grids=(grid,),
            summary='One step of making a layered part: deposit a film with its built-in stress, etch or release a '
                    'domain, or change the temperature.',
            description=('The process_step features of a solid run in the order of the list. All domains are drawn on '
                         'one mesh; a domain whose first step is a deposit is absent before it, every other one is '
                         'there from the start. Each step solves the static equilibrium of what is present, with every '
                         'load and support that touches it. Film stress: initial_stress_xx, _yy, _zz, ... of the '
                         'material of the film (give each film its own material), the stress right after the deposit '
                         'at the temperature of the step. A film is laid on the structure as deformed by then, so its '
                         'stress changes only with what happens afterwards: stress = initial_stress + C (strain since '
                         'the deposit - alpha (T - T_deposit)), and the order of the steps matters. Absent domains '
                         'have no stiffness, mass or stress (0 in every field); the displacement of a film counts '
                         'from the undeformed drawing. Small strains and rotations: no stiffening of a released '
                         'membrane by its own stress. stationary, or eigenfrequency with stress_stiffening: the modes '
                         'of what is left under its remaining stress. The other results show the state after the last '
                         'step; '
                         "strain fields count from the deposit of each domain. Result 'table' of this step: largest "
                         'displacement and von Mises stress and the volume means of '
                         f'stress_{stresses} of the whole structure and of every domain present. Supports, surface '
                         'loads: on outer faces or on domains that are always there; a free structure after a release '
                         'is refused.'),
            apply=_apply_step, result=_step_result, validate=_validate_step, memory_estimate=_step_memory(dimensions),
            memory_estimate_context=True),
        FeatureType(
            PROCESS_HISTORY, 'Bow after each step', 'monitor', 'boundary', params=_history_params(dimensions),
            result_kind='table', grids=(grid,),
            summary='Lists curvature, bow and stress of the part after every process step.',
            description=('One row per state (0 = before the first step): temperature, largest displacement, largest '
                         'von Mises stress and a least-squares parabola through the displacement along the normal of '
                         'the flat upper or lower face of the selected domain, over its drawn shape. curvature [1/m] '
                         '> 0: the edges stand higher along +normal than the middle; radius = 1 / curvature'
                         + (' (3D: of the mean of both curvatures)' if dimensions == 3 else '') +
                         '; bow [m] = height of the middle above the edges of the span, < 0 for a positive curvature; '
                         'fit_residual [m] = rms misfit. nan while a part of the face is absent. Extras: the values '
                         'after the last step.'),
            apply=_apply_history(dimensions), result=_history_result, validate=_validate_history),
    )
