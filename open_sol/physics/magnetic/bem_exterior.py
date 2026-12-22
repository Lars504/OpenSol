"""The 'bem_exterior' features of magnetostatics (planar, triangles: BEM_EXTERIOR_2D) and magnetostatics_3d (tetrahedra:
BEM_EXTERIOR_3D): open space (air) beyond the selected window faces without an air mesh, by the FEM-BEM exterior of
fem.bem_coupling (solver side set_bem_exterior of MagneticFEMPhysics / MagneticFEMPhysics3D), over the shared parts of
model.definition_bem_exterior: texts, application, face rules and estimates. Imports no cupy at module level."""
from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import MemoryEstimate
from ...core.mirror import mirror_faces
from ...model.definition_bem_exterior import (BEM_EXTERIOR_FEATURE, BEM_EXTERIOR_LABEL, MAX_BOUNDARY_PARAM,
                                              enabled_exterior, exterior_memory, exterior_solve_text, exterior_time,
                                              one_open_boundary_issues, opposite_plane_issues, selected_entities,
                                              surface_faces)
from ...model.definition_helpers import element_order, is_axisymmetric
from ...model.schema import FeatureType, Issue, feature_path

_FACE_FEATURES = ('magnetic_insulation', 'symmetry')


def _conditioned_faces(spec, physics_spec) -> set:
    """Window faces a magnetic_insulation / symmetry feature of the physics sets, and the model mirror planes."""
    faces = set(mirror_faces(spec, physics_spec.name))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _FACE_FEATURES:
            faces |= selected_entities(spec, feature.selection)
    return faces


def exterior_faces(spec, physics_spec, feature) -> tuple:
    """(exterior faces, plane faces) of a bem_exterior feature: its selected window faces (none selected: every one
    that carries no magnetic_insulation / symmetry feature and is no model mirror plane) and the other window faces
    (infinite planes by images)."""
    window = surface_faces(spec.is_3d)
    selected = selected_entities(spec, feature.selection) & set(window)
    if not selected:
        selected = set(window) - _conditioned_faces(spec, physics_spec)
    return (tuple(face for face in window if face in selected),
            tuple(face for face in window if face not in selected))


# ---- application ----
def _apply(ctx, solver, feature_spec, values, selection):
    """solver.set_bem_exterior on the feature's exterior faces."""
    setter = getattr(solver, 'set_bem_exterior', None)
    if setter is None:
        raise ValueError(f"{BEM_EXTERIOR_FEATURE} '{feature_spec.name}' needs a "
                         f"{'tetrahedron' if ctx.spec.is_3d else 'triangle'} mesh")
    physics_spec = next(physics for physics in ctx.spec.physics
                        if any(feature is feature_spec for feature in physics.features))
    faces, _ = exterior_faces(ctx.spec, physics_spec, feature_spec)
    setter(faces, max_boundary_dofs=values['max_boundary_dofs'])
    return None


# ---- validation ----
def _issues(vctx, physics_spec, feature_spec, values):
    """Planar in 2D; one open boundary per physics; an exterior face carries no face feature, mirror plane or coil
    terminals; the window faces left out are infinite planes, one per axis, and an external field runs along those that
    are no mirror plane (mirror planes: external_field's own rule)."""
    path = feature_path(physics_spec, feature_spec)
    physics_type = vctx.registry.physics_type(physics_spec.type)
    if not vctx.spec.is_3d and is_axisymmetric(vctx.values(physics_type.settings, physics_spec.settings)):
        return [Issue('error', path, 'the open exterior needs planar geometry: the axisymmetric vector potential obeys '
                                     'another equation than the boundary elements solve; use infinite_elements or a '
                                     'larger window')]
    issues = one_open_boundary_issues(physics_spec, feature_spec, path)
    faces, planes = exterior_faces(vctx.spec, physics_spec, feature_spec)
    if not faces:
        return issues + [Issue('error', path, 'no outer face is left for the open exterior: every one is a mirror '
                                              'plane or carries a magnetic_insulation / symmetry feature')]
    issues.extend(opposite_plane_issues(planes, path))
    mirrors = mirror_faces(vctx.spec, physics_spec.name)
    on_mirror = [face for face in faces if face in mirrors]
    if on_mirror:
        issues.append(Issue('error', path, f"{', '.join(on_mirror)}: a model mirror plane, beyond which the mirror "
                                           'image lies, is no exterior face: leave it out of the selection (the '
                                           'exterior images it)'))
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        if feature.type in _FACE_FEATURES:
            shared = sorted((selected_entities(vctx.spec, feature.selection) & set(faces)) - set(on_mirror))
            if shared:
                issues.append(Issue('error', path, f"{feature.type} '{feature.name}' sits on the exterior faces "
                                                   f"{', '.join(shared)}: open space lies beyond them (no other face "
                                                   'condition)'))
        elif feature.type == 'coil':
            coil = vctx.values(physics_type.feature_type('coil').params, feature.params) or {}
            if (coil.get('path') == 'computed' and coil.get('terminal') == 'window_face'
                    and coil.get('terminal_face') in faces):
                issues.append(Issue('error', path, f"coil '{feature.name}' has its terminals on the exterior face "
                                                   f"{coil['terminal_face']}: its current would leave into the open "
                                                   'space there. Leave that face out of the exterior (it is then an '
                                                   'insulating plane), or close the winding inside the model'))
        elif feature.type == 'external_field':
            field = vctx.values(physics_type.feature_type('external_field').params, feature.params) or {}
            crossed = [face for face in planes if face not in mirrors and field.get(f'B_{face[0]}')]
            if crossed:
                issues.append(Issue('error', path, f"the external field '{feature.name}' crosses "
                                                   f"{', '.join(crossed)}, a magnetic insulation plane outside the "
                                                   'exterior: the field must run along it (normal component 0), or '
                                                   'the face must join the exterior'))
    return issues


# ---- estimates ----
_ELEMENT_MESHES = (TRIANGLE_MESH, TETRAHEDRON_MESH)


def _memory(values, n_selected_cells, mesh, context):
    """The shared items (model.definition_bem_exterior.exterior_memory) at the physics' element order."""
    features = enabled_exterior(context.physics_spec)
    if not features or getattr(mesh, 'kind', None) not in _ELEMENT_MESHES:
        return MemoryEstimate()
    faces, planes = exterior_faces(context.spec, context.physics_spec, features[0])
    return exterior_memory(faces, planes, mesh, element_order(context.physics_spec.settings))


def exterior_build_time(settings_values, mesh, context, shapes):
    """build_time_estimate of magnetostatics and magnetostatics_3d (model.definition_bem_exterior.exterior_time);
    empty without the feature or on a tensor mesh."""
    features = enabled_exterior(context.physics_spec)
    if not features or mesh.kind not in _ELEMENT_MESHES:
        return te.TimeEstimate()
    faces, planes = exterior_faces(context.spec, context.physics_spec, features[0])
    return exterior_time(faces, planes, mesh, element_order(settings_values))


# ---- the features ----
_SUMMARY = ('Open space around the model without meshing the air: the magnetic field leaves the selected outer faces '
            'as if air continued forever, so the drawn region can end close to, or right at, the magnets and iron.')
_DESCRIPTION_2D = (
    'FEM-BEM coupling (fem.bem_coupling), triangles and planar geometry only (an axisymmetric A_phi obeys another '
    'equation: validation error): beyond the selected outer faces lies unbounded air (mu_r = 1), whose vector '
    'potential is solved exactly by boundary elements on those faces and enters the matrix as one dense symmetric '
    'block on the face dofs (no extra unknowns; 8 n^2 bytes, refused beyond max_boundary_dofs or the free host '
    'memory). None selected: every outer face without a magnetic_insulation or symmetry feature that is no model '
    'mirror plane. An alternative to infinite_elements without a layer to mesh: the faces may lie directly on magnets, '
    'coils and linear or saturating iron. The outer faces left out are infinite planes by images, at most one per '
    'axis: magnetic insulation (A = 0, also a face without a feature; the image currents are opposite) or symmetry '
    '(equal image currents). Without an insulation plane A_z is defined up to a constant: it is reported as 0 at '
    'infinity, or at 1 m distance when the drawn currents have a net sum (A = -mu0 I ln(r / 1 m) / (2 pi) far away, '
    'mirror images counted in I); a fixed_potential region sets the level instead, and then carries no net current '
    '(with a net coil current <coil>_inductance then counts from the held value, inductance_matrix still from 1 m). '
    'The net current of coils, current_source and coupled currents is allowed: the fields are exact, but the energy '
    'per metre of such a line grows with the logarithm of the distance, so energy, flux linkages and inductances count '
    'the field out to 1 m (a run warning); a go and return pair is free of that. external_field is applied at infinity '
    '(A -> B_x y - B_y x, from the lower window corner or an insulation / symmetry plane) and no outer face is held: '
    'it must run along an insulation plane and cross a symmetry plane at right angles. Totals: the energy includes the '
    'field outside (with external_field the energy of the scattered field there), so energy = flux_linkage current / 2 '
    'of one coil holds over all space. force_calculation: a body on an exterior face takes the stress of the air just '
    'outside it, but no fixed_potential region there. Fields are shown in the drawn window only. Not with '
    'infinite_elements, periodic conditions or rectangular cells; one per physics.')
_DESCRIPTION_3D = (
    'FEM-BEM coupling (fem.bem_coupling), tetrahedra only: beyond the selected outer faces lies unbounded air (mu_r = '
    '1), whose reduced scalar potential is solved exactly by boundary elements on those faces and enters the matrix as '
    'one dense symmetric block on the face dofs (no extra unknowns; 8 n^2 bytes, refused beyond max_boundary_dofs or '
    'the free host memory). None selected: every outer face without a magnetic_insulation or symmetry feature that is '
    'no model mirror plane. An alternative to infinite_elements without a layer to mesh: the faces may lie directly on '
    'magnets, linear or saturating iron and ideal iron. The outer faces left out are infinite planes by images, at '
    'most one per axis: magnetic insulation (B.n = 0, also a face without a feature) or symmetry (phi_m = 0). phi_m = '
    '0 at infinity, no corner anchor; ideal_iron potentials are measured against infinity, and iron held at a '
    'potential may then send a net flux to infinity, which a real body cannot (a run warning). Coils: the coil field T '
    '(winding and hole) must not run along an exterior face: keep the side of a winding one element layer inside, its '
    'ends may be flush (build error otherwise); no coil terminals on an exterior face. external_field is applied at '
    'infinity (phi_m -> -B . r / mu0, r from the lower window corner or a symmetry plane, which also places the zero '
    'of ideal_iron potentials; the exterior carries what the model adds) and must run along an insulation plane. '
    'Totals: the energy includes the field outside (with external_field the energy of the scattered field '
    'there), so energy = flux_linkage current / 2 of one coil holds over all space. force_calculation: a body on an '
    'exterior face takes the stress of the air just outside it, but no ideal iron there. Fields are shown in the '
    'drawn window only. Not with infinite_elements, periodic conditions or rectangular cells; one per physics.')


def _feature_type(mesh_kind, description) -> FeatureType:
    return FeatureType(
        BEM_EXTERIOR_FEATURE, BEM_EXTERIOR_LABEL, 'boundary_condition', 'boundary', params=(MAX_BOUNDARY_PARAM,),
        allow_interior=False, min_entities=0,   # none: every free window face (exterior_faces)
        summary=_SUMMARY, description=description, apply=_apply, validate=_issues, memory_estimate=_memory,
        memory_estimate_context=True, grids=(mesh_kind,))


BEM_EXTERIOR_2D = _feature_type(TRIANGLE_MESH, _DESCRIPTION_2D)
BEM_EXTERIOR_3D = _feature_type(TETRAHEDRON_MESH, _DESCRIPTION_3D)

__all__ = ('BEM_EXTERIOR_2D', 'BEM_EXTERIOR_3D', 'BEM_EXTERIOR_FEATURE', 'enabled_exterior', 'exterior_build_time',
           'exterior_faces', 'exterior_solve_text')
