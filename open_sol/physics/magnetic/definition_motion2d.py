"""Model-layer definition of the 2D 'moving_conductor' feature of magnetic_fields_transient and magnetic_fields_ac on
triangles (solver side: motion2d; the 3D feature: definition_motion3d): its FeatureType (moving_conductor_feature_2d),
validation, scalar names and the memory / time items with the LU factor cost the motion term brings. Imports no cupy
at module level."""
from ...core import time_estimate as te
from ...core.body_totals import force_suffixes
from ...core.constants import AXISYMMETRIC, GEOMETRY_SETTING, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES, INT64_BYTES
from ...fem.quadrature import triangle_rule
from ...model.definition_helpers import linear_solver_cudss, numpy_calls
from ...model.schema import PERIODIC_STEADY_STATE_STUDY, FeatureType, Issue, Param, feature_path, refusal_issue
from ...solvers.direct_estimates import CUDSS_LU_OVER_LDLT
from ...solvers.sparse_direct import expected_back_end
from .periodic import PERIODIC_FEATURE

MOVING_FEATURE = 'moving_conductor'
_GRIDS = (TRIANGLE_MESH,)
_TRANSLATION = (('motion', ('translation',)),)
_ROTATION = (('motion', ('rotation',)),)
# host bytes per moving element and rule point / local dof pair of the motion terms (motion2d.MotionPart: the
# sub-block's points, weights and curl operator, the EMF per basis function, C and the streamline blocks) and of one
# evaluation of the totals (J, e, B at the points and their products); uncalibrated, counted from the code
_PART_VALUES_PER_POINT = 4          # points (2), weights, sigma-weighted temporaries
_OPERATOR_VALUES_PER_POINT_DOF = 2  # the sub-block's curl operator (every part, still ones too)
_EMF_VALUES_PER_POINT_DOF = 1       # EMF (moving parts only)
_PART_VALUES_PER_DOF_PAIR = 3       # C, streamline, their sum (moving parts only)
_OUTPUT_VALUES_PER_POINT = 12       # local A, e, B (2), J, the force / power / loss products
_MOTION_NUMPY_CALLS = 60            # motion_terms per region and block chunk (element_peclet, the einsums, the blocks)
_OUTPUT_NUMPY_CALLS = 40            # record_outputs and part_forces per part


def _axisymmetric(physics_spec) -> bool:
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    return settings.get(GEOMETRY_SETTING) == AXISYMMETRIC


def moving_features(physics_spec) -> list:
    """The enabled moving_conductor features."""
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == MOVING_FEATURE]


def _plain_zero(params, key) -> bool:
    value = params.get(key, 0.0)
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0.0


def motion_term_features(physics_spec) -> list:
    """The enabled moving_conductor features (2D or 3D) that add a motion term (the regions' `still` False): a still
    one (speed 0 for a rotation, velocity 0 for a translation, as plain numbers) adds none, so the solvers keep a
    symmetric factor and build only its output parts (motion2d.still_parts); a value that is not a plain number counts
    as moving (upper bound)."""
    moving = []
    for feature in moving_features(physics_spec):
        params = feature.params if isinstance(feature.params, dict) else {}
        keys = (('speed',) if params.get('motion', 'translation') == 'rotation'
                else ('velocity_x', 'velocity_y', 'velocity_z'))   # (a 2D feature has no velocity_z: reads 0)
        if not all(_plain_zero(params, key) for key in keys):
            moving.append(feature)
    return moving


def moving_scalar_names(physics_spec, axisymmetric, work=False) -> list:
    """mechanical_power (and with work the transient mechanical_energy), then per enabled moving_conductor the names of
    motion2d.region_scalars: <feature>_power, _loss, the force / torque suffixes of the layout, _axis_torque
    (rotation), _work (work: magnetic_fields_transient)."""
    features = moving_features(physics_spec)
    if not features:
        return []
    names = ['mechanical_power'] + (['mechanical_energy'] if work else [])
    for feature in features:
        names += [f'{feature.name}_power', f'{feature.name}_loss']
        names += [f'{feature.name}_{suffix}' for suffix in force_suffixes(2, axisymmetric)]
        params = feature.params if isinstance(feature.params, dict) else {}
        if params.get('motion', 'translation') == 'rotation':
            names.append(f'{feature.name}_axis_torque')
        if work:
            names.append(f'{feature.name}_work')
    return names


def _apply(ctx, solver, feature_spec, values, selection):
    region = solver.add_moving_conductor(feature_spec.name, ctx.domain_mask(selection.entities), values['motion'],
                                         (values['velocity_x'], values['velocity_y']),
                                         (values['centre_x'], values['centre_y']), values['speed'],
                                         values['max_peclet'], bool(values['check_invariance']),
                                         values['stabilization'], values['dynamics'])
    region.radial = False   # _validate refused it, or reported it overridden
    return region


def _result(session, solver, region, feature_spec, options):
    """One table row [feature, power, loss, the force / torque suffixes, axis_torque (rotation; NaN for a translation),
    largest element Peclet number] of the latest solve (the scalars of the region)."""
    scalars = solver.scalars()
    columns = ('power', 'loss', *force_suffixes(2, bool(solver.axisymmetric)), 'axis_torque')
    units = {'power': 'W', 'loss': 'W', 'axis_torque': 'N m', 'torque_z': 'N m'}
    row = tuple(float(scalars.get(f'{region.name}_{column}', float('nan'))) for column in columns) + (region.peclet,)
    columns += ('peclet',)
    return {'kind': 'table', 'columns': ['feature', *columns],
            'units': ['', *(units.get(column, 'N') if column != 'peclet' else '1' for column in columns)],
            'rows': [[region.name, *row]], 'time': getattr(solver, 'time', None), **dict(zip(columns, row))}


def _validate(vctx, physics_spec, feature_spec, values):
    """dynamics 'dynamic' (not built in 2D), axisymmetric a rotation or a radial velocity, a moving_band, a
    periodic_condition or the periodic_steady_state study beside it (errors, the radial velocity overridable by
    model_check; the solver refuses them at the build too)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if values.get('dynamics') == 'dynamic':
        issues.append(Issue('error', path, "dynamics 'dynamic' is not built in 2D: prescribe the speed (the equation "
                                           'of motion of a moving conductor exists in magnetic_fields_transient_3d, '
                                           'of a rotor in the moving_band feature)'))
    if _axisymmetric(physics_spec):
        if values.get('motion') == 'rotation':
            issues.append(Issue('error', path, 'axisymmetric: a rotation about the symmetry axis drives no azimuthal '
                                               "current (no electric potential here) and no other rotation is "
                                               "axisymmetric: use geometry 'planar' or an axial translation"))
        velocity_r = values.get('velocity_x')
        if values.get('motion') == 'translation' and isinstance(velocity_r, (int, float)) and velocity_r != 0.0:
            from .motion2d import radial_motion_refusal   # lazy: the FEM modules, only for this refusal
            issues.append(refusal_issue(vctx.spec, path, *radial_motion_refusal(velocity_r)))
    beside = [feature.name for feature in physics_spec.features
              if feature.enabled and feature.type in ('moving_band', PERIODIC_FEATURE)]
    if beside:
        issues.append(Issue('error', path, f"beside {', '.join(beside)}: not built (a moving band's rotor and a "
                                           'periodic image would have to move with the conductor)'))
    if getattr(vctx.spec.study, 'type', None) == PERIODIC_STEADY_STATE_STUDY:
        issues.append(Issue('error', path, 'the periodic_steady_state study does not take the motion term: use a '
                                           'time_dependent study (or magnetic_fields_ac for a sinusoidal steady '
                                           'state)'))
    return issues


_DESCRIPTION = (
    'Prescribed rigid motion of the selected conducting domains, Eulerian (the mesh does not move): J = sigma_dc (E + '
    '(v x B) . e_out) there. Planar: a translation at (velocity_x, velocity_y) or a rotation about the z axis through '
    '(centre_x, centre_y) at speed (counter-clockwise > 0); axisymmetric: an axial translation only (velocity_y = '
    'v_z; a rotation about the axis drives no azimuthal current and is refused; a radial velocity changes the ring: '
    "refused, with solver_defaults.model_check 'warning' and check_invariance off a snapshot at the drawn radius). "
    'Valid only '
    'where the conductor is invariant under its own motion: a disc or annulus spinning about its centre, a strip '
    'translating along itself through the window (an eddy-current brake, a conveyor plate, a linear-motor secondary, '
    'a tube sliding along its axis). The build checks this coarsely (check_invariance, on by default): the region\'s '
    'boundary edges moved by test rotations (0.7 and 1.1 rad, both ways) or shifts along v (0.21 and 0.5 of its '
    'length, both ways) must land within about one element of it or leave the window through a side it reaches; a '
    "rotating region's mu_dc must be isotropic in the plane. The element Peclet number mu sigma |v| h / 2 (h the "
    'longest edge, mu the initial permeability) must stay <= max_peclet (default 1; Galerkin oscillates beyond), '
    "else the build refuses; with stabilization 'streamline' an artificial streamline diffusion of A along v (first "
    'order, its work numerical dissipation) damps it and max_peclet only warns. Not on a coil, solid conductor, '
    'laminated core / litz winding, superconductor, Jiles-Atherton, nonlinear-magnet or remanent material '
    "(magnetic_fields_transient: a remanence runs with the solver setting model_check 'warning', B_r then stays fixed "
    'in space), a held region, an impedance-boundary conductor, the infinite-element layer, under a thin layer / gap / '
    'impedance boundary or on another moving conductor; every element needs sigma_dc > 0. Not beside a moving band, a '
    'periodic condition or the periodic_steady_state study; on a model mirror plane a translation must run along '
    'it and a rotation is refused. The operator becomes nonsymmetric (an LU factor) unless the conductor stands still: '
    'at speed 0 (velocity 0) there is no motion term, and the scalars still give the loss, force and torque of its '
    'eddy currents (a locked-rotor point of a speed sweep), with power 0. Scalars: <feature>_power [W] = '
    'int v . (J x B) dV (the field\'s work rate on the conductor: negative for a drag, the drive delivers its '
    'negative), _loss [W] = int J^2 / sigma dV of its currents, _force_x / _force_y / _torque_z (axisymmetric '
    '_force_z), _axis_torque [N m] (rotation, about its centre), transient also _work [J] (cumulative int power dt '
    'since the start); mechanical_power the sum (x the mirror images). At steady state -power = loss. '
    'magnetic_fields_ac: time averages of the steady state at the frequency (the conductor moves at constant speed '
    'through the time-harmonic field). Result \'table\': [feature, power, loss, force / torque, axis_torque, '
    'peclet].')


def moving_conductor_feature_2d(transient) -> FeatureType:
    """The 2D moving_conductor FeatureType (transient: magnetic_fields_transient's wording of the results)."""
    when = 'at every step' if transient else 'at every solve'
    return FeatureType(
        MOVING_FEATURE, 'Moving conductor', 'domain_condition', 'domain', result_kind='table',
        params=(Param('motion', 'choice', 'translation', label='Motion', choices=('translation', 'rotation'),
                      choice_labels=(('translation', 'Translation'), ('rotation', 'Rotation about z (planar)')),
                      help="'translation': a uniform in-plane velocity (axisymmetric: axial only); 'rotation' "
                           '(planar): a spin about the z axis through centre.',
                      tip='Whether the conductor slides or spins.'),
                *(Param(f'velocity_{axis}', 'float', 0.0, label=f'Velocity {axis}', unit='m/s',
                        visible_if=_TRANSLATION,
                        help='Of the translation (axisymmetric: velocity_x = v_r must be 0, refused unless '
                             'model_check is overridden; velocity_y = v_z).',
                        tip=f'Speed of the conductor along {axis}.') for axis in 'xy'),
                *(Param(f'centre_{axis}', 'float', 0.0, label=f'Centre {axis}', unit='m', visible_if=_ROTATION,
                        help='The rotation axis (parallel to z) passes here.', tip=f'{axis} of the rotation centre.')
                  for axis in 'xy'),
                Param('speed', 'float', 0.0, label='Speed', unit='rpm', visible_if=_ROTATION,
                      help='Prescribed rotation speed, counter-clockwise > 0.',
                      tip='Rotation speed in revolutions per minute.'),
                Param('max_peclet', 'float', 1.0, label='Largest Peclet number', unit='1', min=0.0,
                      min_exclusive=True,
                      help="stabilization 'none': the build refuses an element with mu sigma |v| h / 2 above it "
                           "(Galerkin oscillates beyond 1); 'streamline': above it the build warns.",
                      tip='Mesh-fineness limit for the motion term; refine the mesh rather than raising it.'),
                Param('stabilization', 'choice', 'none', label='Stabilization', choices=('none', 'streamline'),
                      choice_labels=(('none', 'None (refuse coarse elements)'),
                                     ('streamline', 'Streamline (artificial diffusion)')),
                      help="'streamline': the artificial reluctivity nu_a = xi(Pe) sigma |v|_max h / 2 (xi = coth Pe "
                           '- 1 / Pe) as the tensor nu_a (|v|^2 I - v v^T) / |v|_max^2 on B: the streamline diffusion '
                           'of A along v. Inconsistent (first order where Pe > 1), its work is numerical '
                           'dissipation.',
                      tip='Lets the moving conductor run on meshes too coarse for its speed, at some loss of '
                          'accuracy there.'),
                Param('dynamics', 'choice', 'prescribed', label='Speed from', choices=('prescribed', 'dynamic'),
                      choice_labels=(('prescribed', 'Prescribed speed'),
                                     ('dynamic', 'Equation of motion (not in 2D)')),
                      help="Only 'prescribed' is built in 2D ('dynamic' is a validation error).",
                      tip='The conductor moves at the set speed.'),
                Param('check_invariance', 'bool', True, label='Check invariance',
                      help='The build refuses a region visibly not invariant under its motion. Off only for a '
                           'snapshot of a non-invariant body at low magnetic Reynolds number.',
                      tip='Refuse conductors that change shape as they move; turn off only knowingly.')),
        summary=f'Moves a conductor (a spinning disc, a sliding plate) through the field and reports the drag force, '
                f'torque, power and loss {when}.',
        description=_DESCRIPTION, apply=_apply, result=_result, validate=_validate, grids=_GRIDS)


def _points(order, axisymmetric, transient) -> int:
    """Rule points per element of the motion terms: the transient's degree-2 rule (axisymmetric its degree-4), the AC
    curl quadrature (degree 2 / 4 by order, +1 axisymmetric)."""
    if transient:
        degree = 4 if axisymmetric else 2
    else:
        degree = (4 if order == 2 else 2) + int(axisymmetric)
    return len(triangle_rule(degree).weights)


def moving_memory_items(physics_spec, mesh, order, axisymmetric, transient) -> tuple:
    """Host items of the moving conductors (all elements counted: an upper bound): the MotionParts (still regions only
    their sub-blocks: motion2d.still_parts), one evaluation of their totals and, magnetic_fields_ac with a motion term,
    the complex CSR of C (its COO and the pattern_sum copy); () without."""
    if not moving_features(physics_spec):
        return ()
    elements = int(mesh.n_elements)
    local = 6 if order == 2 else 3
    points = _points(order, axisymmetric, transient)
    terms = bool(motion_term_features(physics_spec))
    per_point_dof = _OPERATOR_VALUES_PER_POINT_DOF + (_EMF_VALUES_PER_POINT_DOF if terms else 0)
    per_element = (FLOAT64_BYTES * (_PART_VALUES_PER_POINT * points + per_point_dof * points * local
                                    + (_PART_VALUES_PER_DOF_PAIR * local * local if terms else 0) + 1)
                   + INT64_BYTES * local)
    value_bytes = FLOAT64_BYTES if transient else 2 * FLOAT64_BYTES
    items = (('moving conductors: motion term blocks (host, all elements counted, uncalibrated)', per_element * elements),
             ('moving conductors: totals of one evaluation (host, all elements counted)',
              _OUTPUT_VALUES_PER_POINT * value_bytes * points * elements))
    if terms and not transient:
        items += (('moving conductors: complex CSR of the motion term (COO and the summed copy)',
                   2 * COMPLEX128_CSR_ENTRY_BYTES * local * local * elements),)
    return items


def moving_time_items(physics_spec, mesh, order, axisymmetric, transient, count=1.0, count_kind='exact',
                      per_step=False) -> tuple:
    """TimeItems of the moving conductors (all elements counted): the motion blocks once per build (regions with a
    motion term: motion_term_features), the motion-term products and totals `count` times (transient: per step, the
    Newton residuals and the accepted step; still regions their totals too: motion2d.still_parts); () without."""
    if not moving_features(physics_spec):
        return ()
    elements = float(mesh.n_elements)
    local = 6 if order == 2 else 3
    points = _points(order, axisymmetric, transient)
    regions = float(len(moving_features(physics_spec)))
    terms = float(len(motion_term_features(physics_spec)))
    block_flops = 4.0 * points * local * local + 6.0 * points * local
    block_bytes = FLOAT64_BYTES * (3 * points * local + 3 * local * local + 4 * points) * 2.0
    output_bytes = FLOAT64_BYTES * (2 * points * local + _OUTPUT_VALUES_PER_POINT * points + 2 * local * local)
    items = ()
    if terms:
        items += (te.TimeItem('moving-conductor motion blocks', 'build', 1.0, 'exact',
                              (te.DenseFlops(block_flops * elements, host=True), te.HostStream(block_bytes * elements),
                               numpy_calls(_MOTION_NUMPY_CALLS * terms))),)
    return items + (te.TimeItem('moving-conductor terms and totals', 'step' if transient else 'solve', count,
                                count_kind, (te.DenseFlops(6.0 * points * local * elements, host=True),
                                             te.HostStream(output_bytes * elements),
                                             numpy_calls(_OUTPUT_NUMPY_CALLS * regions)), per_step=per_step),)


def lu_factor_scale(physics_spec, context, unknowns) -> float:
    """factor_scale of the 'linear' work with moving conductors: their nonsymmetric operator is an LU, which a host
    back end that would take LDL^T (PARDISO, MUMPS) pays about CUDSS_LU_OVER_LDLT x for (SuperLU is an LU either way;
    cuDSS ignores the scale: lu_not_estimated); 1 without a motion term (no moving conductor, or every one still)."""
    if not motion_term_features(physics_spec) or linear_solver_cudss(context.solvers):
        return 1.0
    resolved = (context.solvers or {}).get('linear')
    choice = 'auto' if resolved is None else resolved.values.get('back_end', 'auto')
    return 1.0 if expected_back_end(choice, 'cpu', n_unknowns=unknowns) == 'scipy_splu' else CUDSS_LU_OVER_LDLT


def lu_not_estimated(physics_spec, context) -> tuple:
    """The unpriced part of the LU (moving conductors on cuDSS: its time fit prices an LDL^T)."""
    if motion_term_features(physics_spec) and linear_solver_cudss(context.solvers):
        return ('the extra work of the unsymmetric (LU) cuDSS factorisation of moving conductors (the cuDSS time fit '
                'prices an LDL^T)',)
    return ()
