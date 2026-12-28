"""The feature response_tensor of the superfluid film types (3D and (r, z): on a drawn solid; planar: on its face): how
far a vibrating solid moves along one direction per force along another, with its film and the flow in it
(driven_wall.py)."""
from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.harmonic_probe import harmonic_probe_result
from ...core.mirror import mirror_faces
from ...core.solver_base import ResultNotSolved
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import (AXISYMMETRIC_TYPE_NAME, FILM_TYPE_NAME, MOTION_COUPLING, SURFACE_TYPE_NAME,
                                TENSOR_FEATURE,
                                enabled, on_vibrating_solid)
from .driven_wall import FORCE, PLANES, SHAKING, ResponseTensor

_READ_AT = Param(
    'read_at', 'ref', None, label='Read the motion at', ref_kind='geometry', optional=True,
    help='Point or object of the solid whose (mean) displacement is read. Empty: the objects the force acts on. With '
         'another place, or with shaken supports, chi_odd costs a second solve per frequency with the flow turned '
         'around. Around an axis a point stands for its whole ring.',
    tip='Where the motion is measured.\n\nEmpty: where the force acts.')
_DRIVE = Param(
    'drive', 'choice', FORCE, label='Drive', choices=(FORCE, SHAKING),
    choice_labels=((FORCE, 'Force on the objects'), (SHAKING, 'All supports are shaken')),
    help='force: 1 N, spread evenly over the volume of the selected objects; the entries are in m/N. shaking: '
         'everything that holds the solid (fixed, prescribed) moves by 1 m along the direction; entries in m/m, the '
         'motion of the support included.',
    tip='What makes the body move: a force on it, or its support that is shaken.')
_PLANE = Param(
    'plane', 'choice', PLANES[0], label='Directions', choices=PLANES,
    choice_labels=(('xy', 'x and y'), ('yz', 'y and z'), ('zx', 'z and x')),
    help='The two directions, first and second; the names of the entries follow them.',
    tip='The two directions of force and motion: across the axis of the flow.')


def _place(ctx, name) -> dict:
    """One named object or point as driven_wall.ResponseTensor takes it."""
    shape = ctx.resolved_geometry.get(name)
    if shape is None or shape.kind != 'point':
        return {'name': name, 'elements': to_host(ctx.domain_mask([name])).astype(bool)}
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        return {'name': name, 'elements': None, 'node': ctx.point_node(name)}
    elements, reference = ctx.domain.locate([ctx.point_position(name)])
    if elements[0] < 0:
        raise ValueError(f"{TENSOR_FEATURE}: the point '{name}' lies outside the mesh")
    return {'name': name, 'elements': None, 'element': elements, 'reference': reference}


def _apply_tensor(ctx, solver, feature_spec, values, selection):
    place = {'name': ', '.join(selection.objects),
             'elements': to_host(ctx.domain_mask(selection.entities)).astype(bool)}
    read = None if not values['read_at'] else _place(ctx, values['read_at'])
    if read is None and values['drive'] == SHAKING:
        read = place
    tensor = ResponseTensor(f"{TENSOR_FEATURE} '{feature_spec.name}'", values['drive'], place, read,
                            values.get('plane', PLANES[0]))
    solver.response_tensors.append(tensor)
    return tensor


def _tensor_result(session, solver, tensor, feature_spec, options):
    if solver.driven_wall is None or not len(tensor.record):
        raise ResultNotSolved(f"{TENSOR_FEATURE} '{feature_spec.name}': run a {FREQUENCY_RESPONSE_STUDY} study")
    return {**harmonic_probe_result(tensor.record), 'notes': [solver.driven_wall.text(), *solver.wall_notes()]}


def _validate_tensor(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY:
        return [Issue('warning', path, f'records the {FREQUENCY_RESPONSE_STUDY} study only (this model runs '
                                       f'{vctx.study_type}): its result will be empty')]
    issues = []
    if not on_vibrating_solid(vctx, physics_spec):
        issues.append(Issue('error', path, 'reads the motion of the solid under the film: add the coupling '
                                           f'{MOTION_COUPLING} from that solid to this film'))
    if physics_spec.type != SURFACE_TYPE_NAME:
        solids = [coupling.source for coupling in vctx.spec.couplings if coupling.enabled
                  and coupling.type == MOTION_COUPLING and coupling.target == physics_spec.name]
        carrier = (physics_spec if physics_spec.type == AXISYMMETRIC_TYPE_NAME else
                   next((other for other in vctx.spec.physics if other.name in solids), None))
        order = 1 if carrier is None else carrier.settings.get('azimuthal_order', 0)
        if order != 1:
            issues.append(Issue('error', path, 'a force across the axis moves a round body in waves of azimuthal_order '
                                               f'1 only (it is {order}): set it to 1 in ' + (
                                                   f"'{carrier.name}'" if physics_spec.type == FILM_TYPE_NAME else
                                                   'the film and in the solid')))
    elif mirror_faces(vctx.spec):
        issues.append(Issue('error', path, 'needs the whole body: across a mirror plane it could not move. Draw both '
                                           'halves and remove the symmetry'))
    return issues


def _feature(type_name):
    plane = type_name == SURFACE_TYPE_NAME
    directions = 'two directions x and y across the axis' if not plane else 'two directions'
    return FeatureType(
        TENSOR_FEATURE, 'Response tensor (force and motion across)', 'monitor', 'domain',
        params=(_DRIVE, _READ_AT, *((_PLANE,) if plane else ())), result_kind='xy',
        summary='How far the body moves along x and y when a force along x or y shakes it. With vortices in the film a '
                'push along x also moves it along y, one way or the other with their sense.',
        description=f'In a {FREQUENCY_RESPONSE_STUDY} study with the coupling {MOTION_COUPLING}: solid, film and flow '
                    f'answer together, for {directions}. chi_xy: motion along x per force along y. Series <entry>_re, '
                    '_im, _abs, _phase (exp(+j omega t)) vs frequency [Hz]; notes: what the shapes in use leave out of '
                    'the motion. chi_odd = (chi_xy - chi_yx) / 2 is the part that changes its sign with the flow: 0 '
                    'without vortices, however uneven the body is, while chi_xy and chi_yx alone are not. On a '
                    'resonance chi_odd / chi_xx is about splitting / line width as long as that is small. Read '
                    'elsewhere than where the force acts, or with shaken supports, also an uneven body at rest gives '
                    'chi_xy other than chi_yx; chi_odd then is half the change of (chi_xy - chi_yx) / 2 when the flow '
                    'is turned around. Other drives of the model are solved beside it and shown as fields; without '
                    'any, the fields show the response to the first direction. '
                    + {SURFACE_TYPE_NAME: 'Not with mirror planes. ',
                       FILM_TYPE_NAME: 'azimuthal_order 1 of the solid; the objects are those of its section, x and y '
                                       'are the axes of the film seen from above. ',
                       AXISYMMETRIC_TYPE_NAME:
                           'azimuthal_order 1: the force is the sum of two waves that turn in opposite senses and feel '
                           'opposite flows, the fields show the one that turns counter-clockwise. '}[type_name]
                    + 'Every further drive costs little: one factorisation per frequency holds for both directions.',
        apply=_apply_tensor, result=_tensor_result, validate=_validate_tensor, grids=(TRIANGLE_MESH,))


FLAT_FEATURES, AXISYMMETRIC_FEATURES, SURFACE_FEATURES = (
    (_feature(name),) for name in (FILM_TYPE_NAME, AXISYMMETRIC_TYPE_NAME, SURFACE_TYPE_NAME))


def validate(vctx, physics_spec, values) -> list:
    """What drives a film on a vibrating solid."""
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY or not on_vibrating_solid(vctx, physics_spec):
        return []
    return [Issue('error', feature_path(physics_spec, feature), 'a potential also pulls on the helium that the solid '
                                                                'carries, which is not known on a vibrating solid: '
                                                                'give a pressure, or disable the coupling')
            for feature in enabled(physics_spec, 'pressure_drive')
            if (feature.params or {}).get('potential', 0.0) not in (0, '0', None)]
