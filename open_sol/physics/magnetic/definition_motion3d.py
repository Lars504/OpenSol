"""Model-layer definition of the 3D 'moving_conductor' feature (solver side: motion3d): the pieces
magnetic_fields_transient_3d and magnetic_fields_ac_3d share (Params, the motion text, the apply call, the validation of
the axis and of shared objects) and magnetic_fields_ac_3d's FeatureType, scalar names and memory items; the LU cost
helpers are definition_motion2d's. Imports no cupy at module level."""
from ...core.body_totals import FORCE_SUFFIXES
from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES
from ...fem.quadrature3d import tetrahedron_rule
from ...model.definition_helpers import enabled_feature_entities
from ...model.schema import FeatureType, Issue, Param, feature_path
from .ac_nonlinear import SMALL_SIGNAL
from .definition_motion2d import MOVING_FEATURE, motion_term_features, moving_features

MOTION_DESCRIPTION_3D = (
    'Prescribed rigid motion of the selected conducting domains, Eulerian (the mesh does not move): J = sigma_dc (E + '
    'v x B) there, v = the velocity (translation) or omega x (r - centre) about the axis through centre at speed '
    '(rotation, right-handed about +axis). Valid only where the conductor is invariant under its own motion: a body '
    'of revolution spinning about its own axis (a disc, a drum), a bar or plate translating along a direction in which '
    'it and its conductivity do not change inside the window (an induction brake, a conveyor plate, a linear motor '
    'secondary). The build checks this coarsely (check_invariance, on by default): the region\'s boundary faces moved '
    'by test rotations about the axis (0.7 and 1.1 rad, both ways) or shifts along v (0.21 and 0.5 of its length '
    'along v, both ways) must land within about one element of the region or leave the window through a side the '
    'region reaches (it runs on beyond it); a rotating region\'s per-axis sigma_dc and mu_dc must be isotropic across '
    'the axis. A misfit below about one element, and the spatial distribution of sigma / mu inside the region, are '
    'not checked. Turn the check off only for a snapshot of a non-invariant body at low magnetic Reynolds number. '
    'The element Peclet number mu sigma '
    '|v| h / 2 (h the longest edge, mu the initial permeability) must stay <= max_peclet (default 1; Galerkin '
    "oscillates beyond), else the build refuses; with stabilization 'streamline' an artificial reluctivity across v "
    '(the streamline diffusion of A, first order) damps the oscillation and max_peclet only warns. ')
# what a feature sharing a domain object with a moving conductor would need (motion_issues_3d; the builds refuse the
# elements too)
_SHARED_REASONS = {
    'coil': 'a stranded winding carries no eddy current',
    'solid_conductor': 'its terminal potential would have to move with it',
    'laminated_core': 'its homogenized sheets carry no eddy current of their own',
    'core_loss': 'its elements see the lab-frame B, not the waveform of the moving iron (a rotor in a '
                 'sliding_interface of magnetic_fields_transient_3d sees its own frame)',
    'impedance_boundary': 'an impedance conductor is not solved inside',
    'thin_layer': 'thin layers stay off moving conductors',
    MOVING_FEATURE: 'one velocity per element',
}
AC_3D_SHARED_FEATURES = tuple(_SHARED_REASONS)
RESULT_COLUMNS = ('power', 'loss', *FORCE_SUFFIXES, 'axis_torque', 'peclet')
_RESULT_UNITS = ('W', 'W', 'N', 'N', 'N', 'N m', 'N m', 'N m', 'N m', '1')
_BASIS_VALUES = 9      # float64 per rule point and local dof of a motion block chunk: W, curl W, v x curl W (3 each)
_ELEMENT_VALUES = 12   # float64 / int64 per element: the checked sigma (3), mu_dc (3) and initial mu, the region index,
#                        the regions' element lists and sigma (4)


def motion_params_3d(upwind_note) -> tuple:
    """The prescribed-motion Params of the 3D moving_conductor (motion, velocity_*, axis_*, centre_*, speed, max_peclet,
    stabilization; INVARIANCE_PARAM_3D goes last in the feature); upwind_note: what the streamline term does to this
    type's energy balance."""
    return (
        Param('motion', 'choice', 'translation', label='Motion', choices=('translation', 'rotation'),
              choice_labels=(('translation', 'Translation'), ('rotation', 'Rotation about an axis')),
              help="'translation': a uniform velocity; 'rotation': a spin about the axis through centre.",
              tip='Whether the conductor slides or spins.'),
        *(Param(f'velocity_{axis}', 'float', 0.0, label=f'Velocity {axis}', unit='m/s',
                visible_if=(('motion', ('translation',)),), help='Of the translation.',
                tip=f'Speed of the conductor along {axis}.') for axis in 'xyz'),
        *(Param(f'axis_{axis}', 'float', 1.0 if axis == 'z' else 0.0, label=f'Axis direction {axis}',
              unit='1', visible_if=(('motion', ('rotation',)),),
              help='Rotation axis direction (normalised; right-handed spin about it).',
              tip=f'{axis} component of the rotation axis direction.') for axis in 'xyz'),
        *(Param(f'centre_{axis}', 'float', 0.0, label=f'Axis point {axis}', unit='m',
                visible_if=(('motion', ('rotation',)),), help='A point on the rotation axis.',
                tip=f'{axis} of a point on the rotation axis.') for axis in 'xyz'),
        Param('speed', 'float', 0.0, label='Speed', unit='rpm', visible_if=(('motion', ('rotation',)),),
              help='Prescribed rotation speed, right-handed about the axis direction.',
              tip='Rotation speed in revolutions per minute.'),
        Param('max_peclet', 'float', 1.0, label='Largest Peclet number', unit='1', min=0.0,
              min_exclusive=True,
              help="stabilization 'none': the build refuses an element with mu sigma |v| h / 2 above "
                   "it (Galerkin oscillates beyond 1); 'streamline': above it the build warns (the "
                   'artificial term grows like Pe: an O(h) change of the answer there).',
              tip='Mesh-fineness limit for the motion term; refine the mesh rather than raising it.'),
        Param('stabilization', 'choice', 'none', label='Stabilization',
              choices=('none', 'streamline'),
              choice_labels=(('none', 'None (refuse coarse elements)'),
                             ('streamline', 'Streamline (artificial reluctivity)')),
              help="'streamline': a first-order upwind-type artificial reluctivity nu_a = xi(Pe) "
                   'sigma |v|_max h / 2 (xi = coth Pe - 1 / Pe) on the B components across v, the '
                   'tensor nu_a (|v|^2 I - v v^T) / |v|_max^2 per rule point: in a 2D-like field it is '
                   'exactly the streamline diffusion of A along v. Inconsistent (first order where Pe '
                   f'> 1), {upwind_note}; no SUPG for edge elements.',
              tip='Lets the moving conductor run on meshes too coarse for its speed, at some loss of '
                  'accuracy there.'))


INVARIANCE_PARAM_3D = Param(
    'check_invariance', 'bool', True, label='Check invariance',
    help='The build refuses a region visibly not invariant under its motion (its boundary moved by test rotations / '
         "shifts must stay within about one element of it, a rotating region's sigma_dc / mu_dc must be isotropic "
         'across the axis). Off only for a snapshot of a non-invariant body (e.g. a square bar spinning) at low '
         'magnetic Reynolds number: the result is that of the drawn instant.',
    tip='Refuse conductors that change shape as they move; turn off only knowingly.')


def apply_motion_3d(ctx, solver, feature_spec, values, selection, **dynamics):
    """solver.add_moving_conductor of the feature (both 3D types; dynamics: the transient's keywords)."""
    return solver.add_moving_conductor(feature_spec.name, ctx.domain_mask(selection.entities), values['motion'],
                                       tuple(values[f'velocity_{axis}'] for axis in 'xyz'),
                                       tuple(values[f'axis_{axis}'] for axis in 'xyz'),
                                       tuple(values[f'centre_{axis}'] for axis in 'xyz'), values['speed'],
                                       values['max_peclet'], bool(values['check_invariance']),
                                       stabilization=values['stabilization'], **dynamics)


def motion_issues_3d(vctx, physics_spec, feature_spec, values, shared_features) -> list:
    """Errors: a zero rotation axis (literal values) and an enabled feature of shared_features (keys of
    _SHARED_REASONS) on a domain object the moving conductor selects (or either on 'all'; outer faces do not count)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    selections = [(feature, set(entities) - set(FACES_3D)) for feature, entities
                  in enabled_feature_entities(vctx, physics_spec, {MOVING_FEATURE, *shared_features})]
    own = next((entities for feature, entities in selections if feature.name == feature_spec.name), set())
    for feature, entities in selections:
        if feature.name == feature_spec.name or feature.type not in shared_features or not (own and entities):
            continue
        if own & entities or 'all' in own | entities:
            issues.append(Issue('error', path, f"{feature.type} '{feature.name}' shares objects with this moving "
                                               f'conductor: {_SHARED_REASONS[feature.type]}'))
    if values.get('motion') == 'rotation':
        axis = [values.get(f'axis_{axis}') for axis in 'xyz']
        if all(isinstance(value, (int, float)) for value in axis) and not any(axis):
            issues.append(Issue('error', path, 'the rotation axis (axis_x, axis_y, axis_z) is zero: give its '
                                               'direction'))
    return issues


# ---- magnetic_fields_ac_3d ----
def _validate(vctx, physics_spec, feature_spec, values):
    """motion_issues_3d; ac_nonlinearity 'small_signal' beside a moving region: a warning (the bias has no motion)."""
    issues = motion_issues_3d(vctx, physics_spec, feature_spec, values, AC_3D_SHARED_FEATURES)
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if settings.get('ac_nonlinearity') == SMALL_SIGNAL and any(
            feature.name == feature_spec.name for feature in motion_term_features(physics_spec)):
        issues.append(Issue('warning', feature_path(physics_spec, feature_spec),
                            "ac_nonlinearity 'small_signal': the static bias field of magnetostatics_3d leaves out the "
                            'currents this conductor carries by moving through it (their field, drag and loss); right '
                            'only where the bias field in the conductor is negligible'))
    return issues


def _result(session, solver, region, feature_spec, options):
    """One table row [feature, power, loss, force_x .. torque_z, axis_torque (rotation; NaN for a translation), largest
    element Peclet number] of the latest solve (the scalars of the region)."""
    scalars = solver.scalars()
    row = tuple(float(scalars.get(f'{region.name}_{column}', float('nan'))) for column in RESULT_COLUMNS[:-1])
    row += (region.peclet,)
    return {'kind': 'table', 'columns': ['feature', *RESULT_COLUMNS], 'units': ['', *_RESULT_UNITS],
            'rows': [[region.name, *row]], **dict(zip(RESULT_COLUMNS, row))}


_AC_DESCRIPTION = (
    MOTION_DESCRIPTION_3D + 'Harmonic: the steady state of a conductor moving at constant speed through the field of '
    'the frequency, J = sigma_dc (-j omega A + v x B). Every total is a time average of peak phasors. The operator '
    'becomes nonsymmetric (an LU factor) unless the conductor stands still: at speed 0 (velocity 0) there is no motion '
    'term, and the scalars still give the loss, force and torque of its eddy currents (a locked-rotor point of a '
    'speed sweep), with power 0. The prescribed speed is constant (no equation of motion here: use '
    'magnetic_fields_transient_3d). Not on a coil, solid conductor, laminated core, core_loss region, '
    'impedance-boundary conductor, the infinite-element layer or another moving conductor, not under a thin layer or '
    'impedance boundary, no thin gap inside it; elements without sigma_dc stand still (a warning, an error when none '
    'has it). On a model mirror plane a translation must run along it and a rotation axis be normal to it; on a '
    'periodic cut the velocity must repeat across it. displacement_current: the conduction current takes E + v x B, '
    'the displacement current E alone. effective_curve: the curve acts on |B| of the element as at rest; mu_dc_loss '
    "there is applied at the lab frequency (a warning). Result 'table': [feature, power, loss, force_x .. torque_z, "
    'axis_torque, peclet]; scalars <feature>_power [W] = int v . Re(J x B*) / 2 dV (the field\'s mean work rate on '
    'the conductor: negative for a drag, whose drive delivers the negative of it), _loss [W] = int |J|^2 / (2 '
    'sigma_dc) dV (part of eddy_loss, q_eddy and the heat), _force_x .. _torque_z (torque about the model origin), '
    '_axis_torque [N m] (rotation, about its axis), each with the mirror images the conductor joins; '
    'mechanical_power their sum over the unfolded model. Balance: the mean power Re(V I*) / 2 of the coils and '
    'conductors = their R_dc losses + eddy_loss + magnetic_loss + mechanical_power (+ thin-layer and '
    'impedance-boundary losses).')

MOVING_CONDUCTOR_AC_3D = FeatureType(
    MOVING_FEATURE, 'Moving conductor', 'domain_condition', 'domain', result_kind='table',
    params=(*motion_params_3d('its power is purely reactive here: it enters no loss and no mechanical power'),
            INVARIANCE_PARAM_3D),
    summary='Moves a conductor (a spinning disc, a sliding plate) at a set speed through the alternating field and '
            'reports the mean drag force, torque, power and loss.',
    description=_AC_DESCRIPTION, apply=apply_motion_3d, result=_result, validate=_validate, grids=(TETRAHEDRON_MESH,))


def moving_scalar_names_3d(physics_spec) -> list:
    """mechanical_power, then per enabled moving_conductor the names of motion3d.harmonic_scalars."""
    features = moving_features(physics_spec)
    names = ['mechanical_power'] if features else []
    for feature in features:
        names += [f'{feature.name}_{column}' for column in ('power', 'loss', *FORCE_SUFFIXES)]
        params = feature.params if isinstance(feature.params, dict) else {}
        if params.get('motion', 'translation') == 'rotation':
            names.append(f'{feature.name}_axis_torque')
    return names


def moving_memory_items_3d(physics_spec, elements, entries, order, local) -> tuple:
    """Host items of magnetic_fields_ac_3d's moving conductors (all elements counted: an upper bound); () without."""
    if not moving_features(physics_spec):
        return ()
    items = (('moving conductors: checked materials and element lists (host)', _ELEMENT_VALUES * FLOAT64_BYTES
              * elements),)
    if motion_term_features(physics_spec):
        from .motion3d import VELOCITY_CHUNK   # lazy: the FEM modules
        points = tetrahedron_rule(2 * order).weights.size
        items += (('moving conductors: motion term (float64 CSR: the full matrix and its kept free block)',
                   2 * FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('moving conductors: rule-point basis of one motion block chunk (host float64)',
                   _BASIS_VALUES * points * local * FLOAT64_BYTES * min(elements, VELOCITY_CHUNK)))
    return items
