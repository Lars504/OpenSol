"""Features of the FEM solids (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra) in an accelerated or
turning frame: acceleration_load (base excitation, gravity), centrifugal_load and gyroscope_coupling (Coriolis coupling
of two vibration modes): params, apply, results, validation, memory (runtime: rotating_frame.py)."""
import numpy as np

from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...model.definition_helpers import element_order, is_axisymmetric
from ...model.expressions import TIME_NAMES, ExpressionError, referenced_names
from ...model.schema import (EIGENFREQUENCY_STUDY, OPTIMIZATION_STUDY, STATIONARY_STUDY,
                             TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path)
from ...model.varied_values import stays_idle
from .definition_common import (SYMMETRY_FEATURE, _solid_settings, background_context, follow_load, following,
                                outer_faces)
from .definition_dynamics import follow_time_loads, steps_in_time, time_values, timed

ACCELERATION_LOAD, CENTRIFUGAL_LOAD, GYROSCOPE = 'acceleration_load', 'centrifugal_load', 'gyroscope_coupling'
_AXES = 'xyz'
_FACES = tuple(f'{axis}_{side}' for axis in _AXES for side in ('lo', 'hi'))
_ENTRIES_PER_ROW = {(2, 1): 7, (2, 2): 12, (3, 1): 15, (3, 2): 30}   # mass matrix, (dimensions, order): rounded up
_PLANE_TOLERANCE = 1e-9   # normal acceleration at a mirror plane relative to the largest in the solid


def _rotation_axes(dimensions) -> str:
    return 'xyz' if dimensions == 3 else 'z'


def _acceleration_names(dimensions) -> tuple:
    return (*(f'a_{axis}' for axis in _AXES[:dimensions]), *(f'alpha_{axis}' for axis in _rotation_axes(dimensions)))


def _centre_params(dimensions, what) -> tuple:
    return tuple(Param(f'center_{axis}', 'float', 0.0, label=f'{what} {axis}', unit='m',
                       help=f'{axis} of a point on the axis of rotation.',
                       tip=f'Position of the rotation axis along {axis}.') for axis in _AXES[:dimensions])


def _acceleration_params(dimensions) -> tuple:
    names = _acceleration_names(dimensions)
    linear = tuple(
        Param(f'a_{axis}', 'float', 9.80665 if axis == _AXES[dimensions - 1] else 0.0, label=f'Acceleration {axis}',
              unit='m/s^2',
              help=f'Acceleration of the frame (of the supports) along +{axis}. Gravity pulling along -{axis} is '
                   f'+9.80665 here. frequency_response: the amplitude (phase 0); time_dependent: may use t.',
              tip=f'How fast the base speeds up along {axis}. Weight is the same thing: for gravity pointing down '
                  f'(-{axis}) enter +9.81.') for axis in _AXES[:dimensions])
    angular = tuple(
        Param(f'alpha_{axis}', 'float', 0.0, label=f'Angular acceleration about {axis}', unit='rad/s^2',
              help=f'Rate of change of the frame\'s angular velocity about {axis} through the centre (Euler force '
                   '-rho alpha x d). The centrifugal and Coriolis forces of the speed itself are not included.',
              tip=f'How fast the base starts to turn about {axis}.') for axis in _rotation_axes(dimensions))
    return timed(following(linear + angular, names), names) + _centre_params(dimensions, 'Rotation centre')


def _centrifugal_names(dimensions) -> tuple:
    return tuple(f'omega_{axis}' for axis in _rotation_axes(dimensions))


def _centrifugal_params(dimensions) -> tuple:
    planar = ('; an axisymmetric solid turns about its axis whatever the label says' if dimensions == 2 else '')
    params = tuple(
        Param(f'omega_{axis}', 'float', 100.0 if axis == 'z' else 0.0, label=f'Angular velocity about {axis}',
              unit='rad/s', help=f'Steady angular velocity about {axis} (2 pi x revolutions per second){planar}. The '
                                 'default is a placeholder.',
              tip='Speed of rotation in radians per second: revolutions per minute times 0.1047.')
        for axis in _rotation_axes(dimensions))
    return following(params, _centrifugal_names(dimensions)) + _centre_params(dimensions, 'Rotation axis')


def _gyroscope_params(dimensions) -> tuple:
    return (
        Param('drive_mode', 'int', 1, label='Drive mode', min=1,
              help='Resonance number (row of the resonance_table, 1-based) of the mode kept vibrating.',
              tip='Number of the vibration that is driven, from the resonance table.'),
        Param('sense_mode', 'int', 2, label='Sense mode', min=1,
              help='Resonance number of the mode the Coriolis force excites.',
              tip='Number of the vibration that shows the rotation, from the resonance table.'),
        Param('quality_factor', 'float', 1000.0, label='Quality factor of the sense mode', unit='1', min=0.0,
              min_exclusive=True, help='Q of the sense mode (the modes are undamped); it limits the sensitivity of '
                                       'matched modes. The default is a placeholder.',
              tip='How weakly the sense vibration is damped. Matters when both frequencies are nearly equal.'),
        *(Param(f'rate_{axis}', 'float', 0.0, label=f'Rate about {axis}', unit='rad/s',
                help=f'Angular rate about {axis} at which the frequencies of all solved modes are reported (extra '
                     'rotating_frequencies); 0: not computed. angular_gain and sensitivity are per unit rate and do '
                     'not use it.',
                tip=f'Turning speed about {axis} for the list of shifted frequencies. Leave 0 if you do not need it.')
          for axis in _rotation_axes(dimensions)))


# ---- apply ----
def _angular(values, dimensions) -> np.ndarray:
    """(3,) vector of the rotation components `values` (planar: about z)."""
    return np.array([0.0, 0.0, *values], dtype=np.float64) if dimensions == 2 else np.array(values, dtype=np.float64)


def _centre(values, dimensions) -> np.ndarray:
    return np.array([values[f'center_{axis}'] for axis in _AXES[:dimensions]], dtype=np.float64)


def _require_fem(solver, feature_spec) -> None:
    from .structural_dynamics import DynamicSolid
    if not isinstance(solver, DynamicSolid):
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}' needs the solid on a triangle or tetrahedron mesh")


def _apply_acceleration(dimensions):
    names = _acceleration_names(dimensions)

    def apply(ctx, solver, feature_spec, values, selection):
        from .rotating_frame import AccelerationLoad
        _require_fem(solver, feature_spec)
        values, functions = time_values(ctx, values, names)
        numbers = [values[name] for name in names]
        load = solver.add_frame_load(AccelerationLoad(
            feature_spec.name, numbers[:dimensions], _angular(numbers[dimensions:], dimensions),
            _centre(values, dimensions)))

        def add_change(*changes):
            load.change(changes[:dimensions], _angular(changes[dimensions:], dimensions))
            solver.inertial_loads.changed()
        if not follow_time_loads(solver, functions, names, values, add_change,
                                 f"{ACCELERATION_LOAD} '{feature_spec.name}'"):
            follow_load(ctx, solver, feature_spec, values, names, add_change)
        return load
    return apply


def _check_mirror_planes(ctx, solver, feature_spec, load, dimensions) -> None:
    """ValueError when the centrifugal force pushes across a symmetry face: the axis must lie in the plane or stand on
    it at a right angle."""
    from ...model.geometry import expand_entities
    owner = next(physics for physics in ctx.spec.physics
                 if any(feature is feature_spec for feature in physics.features))
    points = solver.domain.mesh.points[:, :dimensions]
    size = None
    for feature in owner.features:
        if not (feature.enabled and feature.type == SYMMETRY_FEATURE):
            continue
        for face in expand_entities(ctx.spec, feature.selection):
            if face not in _FACES:
                continue
            axis = _AXES.index(face[0])
            coordinate = points[:, axis].min() if face.endswith('lo') else points[:, axis].max()
            near = np.abs(points[:, axis] - coordinate) <= 1e-9 * np.ptp(points[:, axis])
            field = np.abs(load.frame_acceleration(points[near])[:, axis]).max()
            size = np.abs(load.frame_acceleration(points)).max() if size is None else size
            if field > _PLANE_TOLERANCE * size:
                raise ValueError(f"{CENTRIFUGAL_LOAD} '{feature_spec.name}': the force pushes across the symmetry "
                                 f'plane {face}, whose mirror image would push the other way: the rotation axis must '
                                 'lie in the plane or be normal to it (or model the full structure)')


def _apply_centrifugal(dimensions):
    names = _centrifugal_names(dimensions)

    def vector(solver, numbers):
        axisymmetric = dimensions == 2 and solver.system.axisymmetric
        return np.array([0.0, numbers[0], 0.0]) if axisymmetric else _angular(numbers, dimensions)

    def apply(ctx, solver, feature_spec, values, selection):
        from .rotating_frame import CentrifugalLoad
        _require_fem(solver, feature_spec)
        load = CentrifugalLoad(feature_spec.name, vector(solver, [values[name] for name in names]),
                               _centre(values, dimensions))
        _check_mirror_planes(ctx, solver, feature_spec, load, dimensions)
        solver.add_frame_load(load)

        def add_change(*changes):
            load.change(vector(solver, changes))
            solver.inertial_loads.changed()
        follow_load(ctx, solver, feature_spec, values, names, add_change)
        return load
    return apply


def _load_result(session, solver, load, feature_spec, options):
    return solver.inertial_loads.result(load)


def _apply_gyroscope(dimensions):
    def apply(ctx, solver, feature_spec, values, selection):
        from .rotating_frame import GyroscopeCoupling
        _require_fem(solver, feature_spec)
        rate = [values[f'rate_{axis}'] for axis in _rotation_axes(dimensions)]
        return GyroscopeCoupling(feature_spec.name, values['drive_mode'], values['sense_mode'],
                                 values['quality_factor'], _angular(rate, dimensions))
    return apply


def _gyroscope_result(session, solver, coupling, feature_spec, options):
    return coupling.result(solver)


# ---- validation ----
def refused_settings(settings, extra=()) -> list:
    """What of the solid's resolved settings keeps the frame loads and the superposition of modes out, + the flags
    named in `extra`."""
    refused = [name for name in extra if settings.get(name)]
    if any(name.startswith('pml_') and value is True for name, value in settings.items()):
        refused.append('an elastic PML')
    if settings.get('azimuthal_order') and is_axisymmetric(settings):
        refused.append('azimuthal_order > 0')
    if settings.get('axial_wavenumber') is not None:
        refused.append('axial_wavenumber (guided modes)')
    return refused


def refusal_issues(vctx, physics_spec, feature_spec, extra=()) -> list:
    refused = refused_settings(_solid_settings(vctx, physics_spec), extra)
    return ([Issue('error', feature_path(physics_spec, feature_spec),
                   f"{feature_spec.type} is not available with {', '.join(refused)}")] if refused else [])


def one_per_solid(physics_spec, feature_spec) -> list:
    """Error on every enabled feature of this type but the first."""
    same = [feature for feature in physics_spec.features if feature.enabled and feature.type == feature_spec.type]
    if len(same) < 2 or same[0] is feature_spec:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec), f'only one {feature_spec.type} per solid; '
                                                                     f"'{same[0].name}' is already there")]


def symmetry_axes(vctx, physics_spec) -> list:
    """Axes normal to the mirror planes of the solid's enabled symmetry features."""
    return sorted({face[0] for feature in physics_spec.features if feature.enabled and feature.type == SYMMETRY_FEATURE
                   for face in outer_faces(vctx, feature, _FACES)})


def _nonzero(value) -> bool:
    return not (isinstance(value, (int, float)) and value == 0.0)


def _uses_time(value) -> bool:
    try:
        return isinstance(value, str) and not referenced_names(value).isdisjoint(TIME_NAMES)
    except ExpressionError:   # reported at the value
        return False


def _validate_acceleration(dimensions):
    def validate(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        issues = refusal_issues(vctx, physics_spec, feature_spec) + one_per_solid(physics_spec, feature_spec)
        names = _acceleration_names(dimensions)
        moving = [name for name in names if _nonzero(values[name])]
        if not moving and stays_idle(vctx, feature_spec.params, names):
            issues.append(Issue('warning', path, 'every acceleration is 0: it does nothing'))
        settings = _solid_settings(vctx, physics_spec)
        if is_axisymmetric(settings):
            across = [name for name in moving if name != 'a_y']
            if across:
                issues.append(Issue('error', path, f"{', '.join(across)}: an axisymmetric solid takes an acceleration "
                                                   'along its axis (a_y) only; model the full body in 3D'))
        for axis in symmetry_axes(vctx, physics_spec):   # a rotation about the plane's normal keeps the mirror image
            across = [name for name in moving
                      if name == f'a_{axis}' or (name.startswith('alpha_') and name != f'alpha_{axis}')]
            if across:
                issues.append(Issue('error', path, f"{', '.join(across)}: the inertia force pushes across the symmetry "
                                                   f'plane normal to {axis}, whose mirror image would be pushed the '
                                                   'other way; model the full structure'))
        study = background_context(vctx, physics_spec).study_type
        others = {feature.type for feature in physics_spec.features if feature.enabled}
        if 'brillouin_scattering' in others:
            issues.append(Issue('error', path, 'brillouin_scattering needs its drive to be the only load of the solid'))
        if 'kerr_coefficients' in others and settings.get('geometric_nonlinearity'):
            issues.append(Issue('error', path, 'kerr_coefficients is about the undeformed state: with '
                                               'geometric_nonlinearity this load would deform it'))
        prestressed = (settings.get('stress_stiffening') or settings.get('geometric_nonlinearity')
                       or 'electrostatic_transducer' in others)
        if study == EIGENFREQUENCY_STUDY and not prestressed:
            issues.append(Issue('info', path, 'vibration modes do not depend on the loads: acceleration_load acts in '
                                              'an eigenfrequency study only through its static state '
                                              '(stress_stiffening) or as the load of a random_vibration with '
                                              "excitation 'loads'"))
        if study != TIME_DEPENDENT_STUDY and any(_uses_time(feature_spec.params.get(name)) for name in names):
            issues.append(Issue('warning', path, f'a value uses t, but this {study} study takes it at t = 0'))
        return issues
    return validate


def _validate_centrifugal(dimensions):
    def validate(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        issues = (refusal_issues(vctx, physics_spec, feature_spec, ('stress_stiffening', 'geometric_nonlinearity'))
                  + one_per_solid(physics_spec, feature_spec))
        settings = _solid_settings(vctx, physics_spec)
        study = background_context(vctx, physics_spec).study_type
        if study not in (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, OPTIMIZATION_STUDY):
            issues.append(Issue('error', path, f'{CENTRIFUGAL_LOAD} is a static load for {STATIONARY_STUDY}, '
                                               f'{TIME_DEPENDENT_STUDY} and {OPTIMIZATION_STUDY} studies, not for '
                                               f'{study}: the changes of the stiffness and the Coriolis force of a '
                                               'turning solid are not in its '
                                               f'equations ({GYROSCOPE}: their effect on the vibration modes)'))
        elif study == TIME_DEPENDENT_STUDY and steps_in_time(settings):
            issues.append(Issue('error', path, f'{CENTRIFUGAL_LOAD} needs time_integration quasi_static: the Coriolis '
                                               'force of a moving, turning solid is not in the equations'))
        if any(feature.enabled and feature.type == 'electrostatic_transducer' for feature in physics_spec.features):
            issues.append(Issue('error', path, 'not available with an electrostatic_transducer'))
        names = _centrifugal_names(dimensions)
        if not any(_nonzero(values[name]) for name in names) and stays_idle(vctx, feature_spec.params, names):
            issues.append(Issue('warning', path, 'the angular velocity is 0: it does nothing'))
        if is_axisymmetric(settings) and _nonzero(values['center_x']):
            issues.append(Issue('error', path, 'an axisymmetric solid turns about its own axis: set center_x to 0'))
        return issues
    return validate


def modal_study_warning(vctx, physics_spec, feature_spec) -> list:
    study = background_context(vctx, physics_spec).study_type
    if study == EIGENFREQUENCY_STUDY:
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f'{feature_spec.type} combines the modes of an {EIGENFREQUENCY_STUDY} study (this model runs '
                  f'{study}): its result will be missing')]


def _validate_gyroscope(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = (refusal_issues(vctx, physics_spec, feature_spec, ('piezoelectric', 'periodic_x', 'periodic_y',
                                                               'periodic_z'))
              + modal_study_warning(vctx, physics_spec, feature_spec))
    if values['drive_mode'] == values['sense_mode']:
        issues.append(Issue('error', path, 'drive_mode and sense_mode are the same mode: a mode does not couple to '
                                           'itself through the Coriolis force'))
    if is_axisymmetric(_solid_settings(vctx, physics_spec)):
        issues.append(Issue('error', path, 'an axisymmetric solid has torsion-free modes only, which the Coriolis '
                                           'force does not couple: model the body in 3D'))
    if symmetry_axes(vctx, physics_spec):
        issues.append(Issue('warning', path, 'the solid is cut at symmetry planes: only modes of the same mirror '
                                             'symmetry are found, and the pairs a rotation couples usually differ in '
                                             'it; model the full structure'))
    return issues


# ---- memory ----
def displacement_dofs(mesh, context) -> tuple:
    """(scalar dofs of the solid's P1 / P2 map, element order)."""
    settings = context.physics_spec.settings if isinstance(context.physics_spec.settings, dict) else {}
    order = element_order(settings)
    return int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0), order


def _load_memory(dimensions):
    def memory_estimate(values, n_selected_cells, mesh, context):
        nodes, order = displacement_dofs(mesh, context)
        entries = dimensions * nodes * _ENTRIES_PER_ROW[dimensions, order]
        return MemoryEstimate.from_items(host_items=(
            ('frame load: consistent mass matrix (host, estimate)', (FLOAT64_BYTES + 4) * entries),
            ('frame load: acceleration field and dof points', 3 * dimensions * FLOAT64_BYTES * nodes)))
    return memory_estimate


# ---- features ----
_G = '9.80665 m/s^2'


def frame_features(grid, dimensions) -> tuple:
    """The acceleration_load, centrifugal_load and gyroscope_coupling FeatureTypes of a 2D / 3D solid on its triangle /
    tetrahedron mesh kind `grid`."""
    forces = ', '.join(f'F_{axis}' for axis in _AXES[:dimensions])
    depth = ' (planar: per m of depth, or times thickness)' if dimensions == 2 else ''
    return (
        FeatureType(
            ACCELERATION_LOAD, 'Acceleration', 'domain_condition', None, result_kind='table', grids=(grid,),
            params=_acceleration_params(dimensions),
            summary='Loads the whole solid with its own weight or with the shaking of its base.',
            description=('Inertia force -rho (a + alpha x (X - centre)) on every solid element (each with its own rho '
                         '> 0) of a solid whose supports move with the acceleration a; displacements are relative to '
                         f'the supports, stresses are the true ones. Gravity g pointing down = a of {_G} upwards. '
                         'stationary: a steady acceleration; frequency_response: the amplitude of a shaking base, all '
                         'components in phase; time_dependent: may use t (end of each step). A body_force of -rho a '
                         'gives the same force material by material. Springs to ground are springs to the moving '
                         f"base. Result 'table': mass and total force {forces} of the solid{depth}; after a "
                         'frequency_response one row [probe, frequency, transmissibility, phase] per frequency_probe '
                         'and frequency: size and phase of the absolute acceleration a - omega^2 u there over the '
                         'acceleration of the base. The whole reaction is the result of the supports. For supports '
                         'that move differently from each other use displacement features.'),
            apply=_apply_acceleration(dimensions), result=_load_result, validate=_validate_acceleration(dimensions),
            memory_estimate=_load_memory(dimensions), memory_estimate_context=True),
        FeatureType(
            CENTRIFUGAL_LOAD, 'Centrifugal force', 'domain_condition', None, result_kind='table', grids=(grid,),
            params=_centrifugal_params(dimensions),
            summary='Loads a steadily spinning part with its centrifugal force.',
            description=('Force rho (omega^2 d - omega (omega . d)), d the vector from the rotation axis, on every '
                         'solid element; displacements are seen from the turning frame. stationary and quasi-static '
                         'time_dependent studies. The force is that of the drawn shape: its growth with the '
                         'displacement (spin softening) is left out, and the result compares it with the elastic '
                         f"force. Result 'table': mass, {forces} (net force{depth}; axisymmetric: F_x the radial "
                         'force summed over the ring) and softening_ratio = int rho |omega x u|^2 / (u . K u); the '
                         f'displacement is too small by about that share, with a warning above {0.01:g}.'),
            apply=_apply_centrifugal(dimensions), result=_load_result, validate=_validate_centrifugal(dimensions),
            memory_estimate=_load_memory(dimensions), memory_estimate_context=True),
        FeatureType(
            GYROSCOPE, 'Gyroscope coupling', 'monitor', None, result_kind='table', grids=(grid,),
            params=_gyroscope_params(dimensions),
            summary='Tells how strongly a rotation couples two vibrations of a gyroscope and how large the sense '
                    'signal is.',
            description=('eigenfrequency study: Coriolis coupling of two modes phi_d, phi_s for a rotation of the '
                         f"frame about {'each axis' if dimensions == 3 else 'z'}. Result 'table', one row per axis e: "
                         'coriolis_mass gamma = int rho phi_s . (e x phi_d) dV (modes scaled to a peak of 1), '
                         'angular_gain = gamma / sqrt(m_s m_d), between -1 and 1 (two equal modes: the vibration '
                         'pattern turns at -angular_gain x rate, the frequencies split by 2 |angular_gain| rate in '
                         'rad/s); sensitivity [s] and sensitivity_phase: peak sense displacement per peak drive '
                         'displacement and per rad/s, |2 (gamma / m_s) omega_d / (omega_s^2 - omega_d^2 + j omega_d '
                         'omega_s / Q)| for a slow rotation; both frequencies. The sign of a mode is arbitrary, so '
                         'only products of signs mean something. Extras angular_gain, sensitivity and best_axis of '
                         'the strongest axis; with a rate: rotating_frequencies [Hz] of all solved modes with the '
                         'Coriolis and spin-softening terms projected on them (the modes that were not solved are '
                         'missing, so solve more of them until the values settle; the stiffening by the centrifugal '
                         'stress is not included). Equal modes come in an arbitrary combination: the coupling does '
                         'not depend on it.'),
            apply=_apply_gyroscope(dimensions), result=_gyroscope_result, validate=_validate_gyroscope))
