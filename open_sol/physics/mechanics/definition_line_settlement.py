"""Prescribed support displacements of the beam and frame types (runtime: line_settlement.py): their parameters on the
supports and the checks of the studies that take them."""
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY, Issue, Param,
                             feature_path)

SETTLEMENT_TEXT = (' at the prescribed values (0 = held in place; stationary and quasi_static states, may use t; also '
                   'the static state of linear_buckling, scaled with the loads unless constant_load is ticked, and of '
                   'prestressed_modes)')
_DYNAMIC = ('newmark', 'generalized_alpha')
_LABELS = {'u_x': ('Displacement x', 'm', 'along global x'), 'u_y': ('Displacement y', 'm', 'along global y'),
           'u_z': ('Displacement z', 'm', 'along global z'),
           'rotation': ('Rotation', 'rad', 'counterclockwise'), 'rotation_x': ('Rotation x', 'rad', 'about global x'),
           'rotation_y': ('Rotation y', 'rad', 'about global y'), 'rotation_z': ('Rotation z', 'rad', 'about global z'),
           'displacement': ('Displacement', 'm', 'along the held direction')}


def settlement_params(names) -> tuple:
    """The time-dependent parameters (default 0) of the prescribed displacements and rotations named."""
    return tuple(Param(
        name, 'float', 0.0, label=_LABELS[name][0], unit=_LABELS[name][1], time_dependent=True,
        help=f'Prescribed {"rotation" if name.startswith("rotation") else "displacement"} {_LABELS[name][2]} of the '
             'support (settlement; may use t). Not in dynamic time steps.',
        tip='Moves the support by this much, such as ground that settles. 0 keeps it in place.') for name in names)


def settlement_values(ctx, values, names, time_function) -> tuple:
    """Per name None (a plain 0) or a callable of t [m, rad]."""
    return tuple(None if isinstance(values[name], (int, float)) and values[name] == 0
                 else time_function(ctx, values[name]) for name in names)


def settlement_issues(vctx, physics_spec, settings_values, support_types, plain) -> list:
    """Errors for moving supports in dynamic steps and with large_rotation, a warning where the study ignores them.
    plain(raw): the number of a raw value or None."""
    issues = []
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type in support_types and isinstance(feature.params, dict)):
            continue
        moved = [name for name in _LABELS if feature.params.get(name) is not None and plain(feature.params[name]) != 0]
        if not moved:
            continue
        path, what = feature_path(physics_spec, feature), ', '.join(moved)
        if vctx.study_type == TIME_DEPENDENT_STUDY and settings_values.get('time_integration') in _DYNAMIC:
            issues.append(Issue('error', path, f'{what}: a support moving in the newmark / generalized_alpha steps is '
                                               'not built: use quasi_static or set 0'))
        elif settings_values.get('large_rotation'):
            issues.append(Issue('error', path, f'{what}: prescribed support displacements are not built with '
                                               'large_rotation: load the point instead, or switch large_rotation off'))
        elif (vctx.study_type in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY)
              and not settings_values.get('prestressed_modes')):
            issues.append(Issue('warning', path, f'{what} has no effect in this {vctx.study_type} study (it is static '
                                                 'and does not drive): prestressed_modes adds the axial forces it '
                                                 'causes'))
    return issues
