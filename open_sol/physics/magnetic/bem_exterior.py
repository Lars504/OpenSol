"""The 'bem_exterior' features of magnetostatics (triangles, planar or axisymmetric: BEM_EXTERIOR_2D),
magnetic_fields_ac and magnetic_fields_transient (triangles, planar closed at a return distance, or axisymmetric, which
needs none: BEM_EXTERIOR_AC_2D, BEM_EXTERIOR_TRANSIENT_2D),
magnetostatics_3d (tetrahedra: BEM_EXTERIOR_3D), magnetic_fields_ac_3d (tetrahedra: BEM_EXTERIOR_AC_3D) and
magnetic_fields_transient_3d (tetrahedra: BEM_EXTERIOR_TRANSIENT_3D): open space (air) beyond the selected window faces
without an air mesh, by the FEM-BEM exterior of fem.bem_coupling (solver side set_bem_exterior of MagneticFEMPhysics /
MagneticACFEMPhysics / MagneticTransientFEMPhysics / MagneticFEMPhysics3D / MagneticACFEMPhysics3D /
MagneticTransientFEMPhysics3D), over the shared parts of model.definition_bem_exterior: texts, application, face rules
and estimates. Imports no cupy at module level."""
import math

from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import MemoryEstimate
from ...core.mirror import mirror_faces
from ...model.definition_bem_exterior import (BEM_EXTERIOR_FEATURE, BEM_EXTERIOR_LABEL, MAX_BOUNDARY_PARAM,
                                              enabled_exterior, exterior_memory, exterior_sizes, exterior_solve_text,
                                              exterior_time, one_open_boundary_issues, opposite_plane_issues,
                                              selected_entities, surface_faces)
from ...model.definition_helpers import element_order, is_axisymmetric, plain_number
from ...model.schema import FeatureType, Issue, Param, feature_path
from .definition_winding_capacitance import WINDING_CAPACITANCE_FEATURE, WINDING_CAPACITANCE_MATRIX_FEATURE
from .displacement import DISPLACEMENT_SETTING

_NATURAL_PLANE = 'perfect_magnetic_conductor'   # the field crosses it at right angles, no mirror plane by itself
# the face conditions of all types (antisymmetry: the edge-element types only; the last two: these and
# magnetic_fields_transient)
_FACE_FEATURES = ('magnetic_insulation', 'symmetry', 'antisymmetry', _NATURAL_PLANE, 'magnetic_field')


def _conditioned_faces(spec, physics_spec) -> set:
    """Window faces a face feature (_FACE_FEATURES) of the physics sets, and the model mirror planes."""
    faces = set(mirror_faces(spec, physics_spec.name))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _FACE_FEATURES:
            faces |= selected_entities(spec, feature.selection)
    return faces


def _faces_of(spec, physics_spec, feature_type) -> set:
    """Window faces the enabled features of feature_type select."""
    return {face for feature in physics_spec.features if feature.enabled and feature.type == feature_type
            for face in selected_entities(spec, feature.selection)}


def exterior_faces(spec, physics_spec, feature) -> tuple:
    """(exterior faces, plane faces) of a bem_exterior feature: its selected window faces (none selected: every one
    that carries no face feature and is no model mirror plane) and the other window faces
    (infinite planes by images); axisymmetric without the axis x_lo."""
    window = surface_faces(spec.is_3d, is_axisymmetric(physics_spec.settings))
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
    closed = {}   # the return distance of the planar AC / transient types (axisymmetric: no net current, unused)
    if 'return_distance' in values and not is_axisymmetric(physics_spec.settings):
        closed['return_distance'] = values['return_distance']
    setter(faces, max_boundary_dofs=values['max_boundary_dofs'], **closed)
    return None


# ---- validation ----
def _issues(vctx, physics_spec, feature_spec, values):
    """One open boundary per physics; axisymmetric: the cylinder x_hi belongs to the exterior (the axis is a selection
    error of the type); an exterior face carries no face feature, mirror plane or coil terminals; the window faces left
    out are infinite planes, one per axis, and an external field runs along those that are no mirror plane (mirror
    planes: external_field's own rule)."""
    path = feature_path(physics_spec, feature_spec)
    physics_type = vctx.registry.physics_type(physics_spec.type)
    issues = one_open_boundary_issues(physics_spec, feature_spec, path)
    faces, planes = exterior_faces(vctx.spec, physics_spec, feature_spec)
    if not faces:
        return issues + [Issue('error', path, 'no outer face is left for the open exterior: every one is a mirror '
                                              'plane or carries another face feature')]
    issues.extend(opposite_plane_issues(planes, path))
    if is_axisymmetric(physics_spec.settings) and 'x_hi' not in faces:
        issues.append(Issue('error', path, 'the cylinder x_hi (r = r_max) lies outside the exterior faces: in '
                                           'axisymmetric geometry it is no mirror plane that boundary elements could '
                                           'image. Add x_hi to the selection (and remove a face feature from it)'))
    mirrors = mirror_faces(vctx.spec, physics_spec.name)
    on_mirror = [face for face in faces if face in mirrors]
    if on_mirror:
        issues.append(Issue('error', path, f"{', '.join(on_mirror)}: a model mirror plane, beyond which the mirror "
                                           'image lies, is no exterior face: leave it out of the selection (the '
                                           'exterior images it)'))
    natural = _faces_of(vctx.spec, physics_spec, _NATURAL_PLANE)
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
            crossed = [face for face in planes if face not in mirrors and face not in natural
                       and field.get(f'B_{face[0]}')]
            if crossed:
                issues.append(Issue('error', path, f"the external field '{feature.name}' crosses "
                                                   f"{', '.join(crossed)}, a magnetic insulation plane outside the "
                                                   'exterior: the field must run along it (normal component 0), or '
                                                   'the face must join the exterior'))
    return issues


_ONE_SIDED_FEATURES = ('thin_layer', 'impedance_boundary')


def _harmonic_issues(vctx, physics_spec, feature_spec, values):
    """_issues plus the rules of the time-harmonic and transient types: quasi-static (displacement_current off), no
    one-sided sheet / impedance condition on an outer face."""
    issues = _issues(vctx, physics_spec, feature_spec, values)
    path = feature_path(physics_spec, feature_spec)
    physics_type = vctx.registry.physics_type(physics_spec.type)
    settings = vctx.values(physics_type.settings, physics_spec.settings) or {}
    if settings.get(DISPLACEMENT_SETTING):
        issues.append(Issue('error', path, 'the open exterior is quasi-static empty space (no displacement current, '
                                           'no radiation): switch displacement_current off, or use em_fdfd_ez for '
                                           'fields that radiate'))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _ONE_SIDED_FEATURES:
            outer = sorted(selected_entities(vctx.spec, feature.selection) & set(surface_faces(vctx.spec.is_3d)))
            if outer:
                issues.append(Issue('error', path, f"{feature.type} '{feature.name}' lies on the outer face(s) "
                                                   f"{', '.join(outer)}: beside the open exterior every outer face is "
                                                   'open space or an infinite image plane of it. Draw the sheet or '
                                                   'conductor inside the window'))
    return issues


def _ac_issues(vctx, physics_spec, feature_spec, values):
    """_harmonic_issues plus, planar, a return distance outside the circle about the unfolded window (without an
    insulation plane, whose image returns every current; system_fem.closed_exterior checks it again)."""
    issues = _harmonic_issues(vctx, physics_spec, feature_spec, values)
    if is_axisymmetric(physics_spec.settings):   # no net current: return_distance is unused
        return issues
    path = feature_path(physics_spec, feature_spec)
    faces, planes = exterior_faces(vctx.spec, physics_spec, feature_spec)
    symmetric = (_faces_of(vctx.spec, physics_spec, 'symmetry')
                 | _faces_of(vctx.spec, physics_spec, _NATURAL_PLANE))   # the even planes
    distance = (values or {}).get('return_distance')
    sizes = [plain_number(getattr(vctx.spec.domain, f'size_{axis}'), vctx.parameters) for axis in 'xy']
    if faces and distance is not None and set(planes) <= symmetric and None not in sizes:
        for face in planes:
            sizes['xy'.index(face[0])] *= 2.0
        radius = 0.5 * math.hypot(*sizes)
        if not distance > radius:
            issues.append(Issue('error', path, f'return_distance {distance:.4g} m lies inside the model: a net current '
                                               'can return only outside the circle about the window (radius '
                                               f'{radius:.4g} m, mirror images included). Raise return_distance'))
    return issues


def _applied_field_issues(vctx, physics_spec, feature_spec, feature, axes) -> list:
    """Beside the exterior: no magnetic_field (applied tangential H) on any outer face; an external field crosses every
    perfect_magnetic_conductor plane outside the exterior at right angles (axes: its components)."""
    path = feature_path(physics_spec, feature_spec)
    if feature.type == 'magnetic_field':
        return [Issue('error', path, f"magnetic_field '{feature.name}' beside the open exterior: every outer face is "
                                     'open space or an infinite image plane of it, which no applied field can hold. '
                                     'Use external_field, applied at infinity')]
    if feature.type != 'external_field':
        return []
    _, planes = exterior_faces(vctx.spec, physics_spec, feature_spec)
    natural = sorted(_faces_of(vctx.spec, physics_spec, _NATURAL_PLANE) & set(planes)
                     - set(mirror_faces(vctx.spec, physics_spec.name)))   # mirror planes: external_field's own rule
    physics_type = vctx.registry.physics_type(physics_spec.type)
    field = vctx.values(physics_type.feature_type('external_field').params, feature.params) or {}
    tilted = [face for face in natural if any(field.get(f'B_{axis}') for axis in axes if axis != face[0])]
    if not tilted:
        return []
    return [Issue('error', path, f"the external field '{feature.name}' runs along {', '.join(tilted)}, a perfect "
                                 'magnetic conductor plane outside the exterior: the field must cross it at right '
                                 'angles, or the face must join the exterior')]


def _transient_issues(vctx, physics_spec, feature_spec, values):
    """_ac_issues plus the applied fields' rules (layers, conductors and a moving band that reach the exterior faces:
    the build, MagneticTransientFEMPhysics._bind_exterior)."""
    issues = _ac_issues(vctx, physics_spec, feature_spec, values)
    for feature in physics_spec.features:
        if feature.enabled:
            issues.extend(_applied_field_issues(vctx, physics_spec, feature_spec, feature, 'xy'))
    return issues


def _ac3d_issues(vctx, physics_spec, feature_spec, values):
    """_harmonic_issues plus the rules of the edge-element types: the planes outside the exterior carry no applied
    tangential H, an external field crosses a perfect_magnetic_conductor plane at right angles, no winding capacitance
    (solid-conductor terminals: definition_ac3d.validate_solid_conductor; layers that reach the exterior faces, coils
    whose T runs along them, conductors moving through them: the build)."""
    issues = _harmonic_issues(vctx, physics_spec, feature_spec, values)
    path = feature_path(physics_spec, feature_spec)
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        issues.extend(_applied_field_issues(vctx, physics_spec, feature_spec, feature, 'xyz'))
        if feature.type in (WINDING_CAPACITANCE_FEATURE, WINDING_CAPACITANCE_MATRIX_FEATURE):
            issues.append(Issue('error', path, f"{feature.type} '{feature.name}' beside the open exterior is not "
                                               'available: its electric field would end on the exterior faces. Close '
                                               'the window (infinite_elements or more air) for it'))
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


def _ac_memory(values, n_selected_cells, mesh, context):
    """_memory with the real block in a complex operator."""
    features = enabled_exterior(context.physics_spec)
    if not features or getattr(mesh, 'kind', None) not in _ELEMENT_MESHES:
        return MemoryEstimate()
    faces, planes = exterior_faces(context.spec, context.physics_spec, features[0])
    return exterior_memory(faces, planes, mesh, element_order(context.physics_spec.settings), complex_operator=True)


def _transient_memory(values, n_selected_cells, mesh, context):
    """_memory of magnetic_fields_transient: linear elements (no discretization setting), a real operator (the four
    float64 vectors per node of an external field at infinity are not listed)."""
    features = enabled_exterior(context.physics_spec)
    if not features or getattr(mesh, 'kind', None) not in _ELEMENT_MESHES:
        return MemoryEstimate()
    faces, planes = exterior_faces(context.spec, context.physics_spec, features[0])
    return exterior_memory(faces, planes, mesh, 1)


def exterior_trace_dofs(mesh, context, order=1) -> float:
    """Guessed trace dofs on the exterior faces at element order `order` (0 without the feature): the dense block has
    their square of entries (the transient types: the work per step beside exterior_build_time)."""
    features = enabled_exterior(context.physics_spec)
    if not features or mesh.kind not in _ELEMENT_MESHES:
        return 0.0
    faces, planes = exterior_faces(context.spec, context.physics_spec, features[0])
    return float(exterior_sizes(faces, planes, mesh, order)[1])


def exterior_build_time(settings_values, mesh, context, shapes, complex_operator=False, order=None):
    """build_time_estimate of magnetostatics and magnetostatics_3d (model.definition_bem_exterior.exterior_time), with
    complex_operator the part of the time-harmonic types; order: the element order of a type without the
    discretization setting (magnetic_fields_transient: 1); empty without the feature or on a tensor mesh."""
    features = enabled_exterior(context.physics_spec)
    if not features or mesh.kind not in _ELEMENT_MESHES:
        return te.TimeEstimate()
    faces, planes = exterior_faces(context.spec, context.physics_spec, features[0])
    return exterior_time(faces, planes, mesh, element_order(settings_values) if order is None else order,
                         ring=is_axisymmetric(context.physics_spec.settings), complex_operator=complex_operator)


# ---- the features ----
_SUMMARY = ('Open space around the model without meshing the air: the magnetic field leaves the selected outer faces '
            'as if air continued forever, so the drawn region can end close to, or right at, the magnets and iron.')
_DESCRIPTION_2D = (
    'FEM-BEM coupling (fem.bem_coupling), triangles only, planar or axisymmetric: beyond the selected outer faces '
    'lies unbounded air (mu_r = 1), whose vector potential is solved exactly by boundary elements on those faces and '
    'enters the matrix as one dense symmetric block on the face dofs (no extra unknowns; 8 n^2 bytes, refused beyond '
    'max_boundary_dofs or the free host memory). None selected: every outer face without a magnetic_insulation or '
    'symmetry feature that is no model mirror plane. An alternative to infinite_elements without a layer to mesh: '
    'the faces may lie directly on magnets, coils and linear or saturating iron. The outer faces left out are '
    'infinite planes by images, at most one per axis: magnetic insulation (A = 0, also a face without a feature; the '
    'image currents are opposite) or symmetry (equal image currents). Without an insulation plane A_z is defined up '
    'to a constant: it is reported as 0 at infinity, or at 1 m distance when the drawn currents have a net sum (A = '
    '-mu0 I ln(r / 1 m) / (2 pi) far away, mirror images counted in I); a fixed_potential region sets the level '
    'instead, and then carries no net current (with a net coil current <coil>_inductance then counts from the held '
    'value, inductance_matrix still from 1 m). The net current of coils, current_source and coupled currents is '
    'allowed: the fields are exact, but the energy per metre of such a line grows with the logarithm of the '
    'distance, so energy, flux linkages and inductances count the field out to 1 m (a run warning); a go and return '
    'pair is free of that. external_field is applied at infinity (A -> B_x y - B_y x, from the lower window corner '
    'or an insulation / symmetry plane) and no outer face is held: it must run along an insulation plane and cross a '
    'symmetry plane at right angles. Totals: the energy includes the field outside (with external_field the energy '
    'of the scattered field there), so energy = flux_linkage current / 2 of one coil holds over all space. '
    'force_calculation: a body on an exterior face takes the stress of the air just outside it, but no '
    'fixed_potential region there. Axisymmetric (A_phi of ring currents, ring boundary elements with complete '
    'elliptic integrals): the exterior always contains x_hi, and y_lo / y_hi are open or image planes (insulation: '
    'opposite image rings; symmetry: equal ones, e.g. half a solenoid); the axis x_lo is neither, and the window '
    'must start at r = 0. Every ring current closes on itself, so there is no net current and no 1 m distance: A is '
    '0 at infinity, and energy, flux linkages and inductances count all space. external_field is axial (B_y only: '
    'A_phi -> B_y r / 2). Fields are shown in the drawn window only. Not with infinite_elements, periodic conditions '
    'or rectangular cells; one per physics.')
# axisymmetric magnetic_fields_ac / magnetic_fields_transient, the end of both descriptions
_RING_RULES = (
    'Axisymmetric (A_phi of ring currents, ring boundary elements with complete elliptic integrals): the exterior '
    'always contains x_hi, and y_lo / y_hi are open or image planes (insulation: opposite image rings; an even plane: '
    'equal ones, e.g. half a solenoid); the axis x_lo is neither, and the window must start at r = 0. Every ring '
    'current closes on itself, so there is no net current: return_distance is unused, there is no exterior_current '
    'output, A is 0 at infinity, voltages, flux linkages and energy count all space, ')
_DESCRIPTION_AC_2D = (
    'FEM-BEM coupling (fem.bem_coupling), triangles only, planar or axisymmetric (its rules at the end): beyond the '
    'selected outer faces lies unbounded quasi-static air '
    '(mu_r = 1, no current, no radiation), whose vector potential is solved exactly by boundary elements on those '
    'faces. The block is that of magnetostatics: real, symmetric, the same at every frequency, built once per '
    'geometry (8 n^2 bytes on the face dofs, refused beyond max_boundary_dofs or the free host memory), so a '
    'frequency sweep with a reused build and the nonlinear loop pay only the sparse factorisation. None selected: '
    'every outer face without a magnetic_insulation or symmetry feature that is no model mirror plane. An '
    'alternative to infinite_elements without a layer to mesh: the faces may lie directly on conductors, coils and '
    'iron. The outer faces left out are infinite planes by images, at most one per axis: magnetic insulation (A = 0, '
    'also a face without a feature; the image currents are opposite) or symmetry (equal image currents). Net '
    'current: it is an outcome of the solve (voltage-driven, circuit and induced currents included) and returns at '
    'return_distance R, where A = 0 (far field A = -mu0 I ln(r / R) / (2 pi), mirror images counted in I); scalars '
    'exterior_current_re / _im [A, peak] with all images. Voltages, inductances and energy then depend on R as ln R '
    '(a run warning); models whose currents add up to zero, and those with an insulation plane, do not depend on R. '
    'A passive conductor (sigma_dc without a coil) counts as connected to that return at both ends, so it picks up a '
    'net current: a bar with open ends is a solid coil with current 0. A fixed_potential region holds A against the '
    'potential at R and may carry a net current. external_field is applied at infinity (A -> B_x (y - c_y) - B_y (x '
    '- c_x), c the centre of the window or an insulation / symmetry plane) and no outer face is held: it must run '
    'along an insulation plane and cross a symmetry plane at right angles. Totals: energy includes the field '
    'outside, out to R (with external_field the energy of the scattered field there), so V I* / 2 of one coil = its '
    'losses + 2 j omega energy holds over all space; eddy_loss is unchanged (the outside has none). '
    'force_calculation: a body on an exterior face takes the stress of the air just outside it, but no '
    'fixed_potential region there. Not on the exterior faces: thin_layer ends, impedance_boundary conductors (one '
    'element layer of air between), moving conductors that would run through them. Not with displacement_current, '
    'infinite_elements, periodic conditions, one-sided thin_layer / impedance_boundary on an outer face or '
    'rectangular cells; one per physics. Fields are shown in the drawn window only. ' + _RING_RULES
    + 'and V I* / 2 = losses + 2 j omega energy holds without a return distance; a passive ring conductor is a closed '
    'turn, an open one a solid coil with current 0. external_field is axial (B_y only: A_phi -> B_y r / 2, phase 0).')
_DESCRIPTION_TRANSIENT_2D = (
    'FEM-BEM coupling (fem.bem_coupling), triangles only, planar or axisymmetric (its rules at the end): beyond the '
    'selected outer faces lies unbounded quasi-static air '
    '(mu_r = 1, no current, no radiation), whose vector potential is solved exactly by boundary elements on those '
    'faces. The block is that of magnetostatics: real, symmetric, constant in time, built once per geometry (8 n^2 '
    'bytes on the face nodes, refused beyond max_boundary_dofs or the free host memory); it joins the stiffness of '
    'every step like an infinite-element layer, so the time scheme, the Newton loop and the reuse of the factor are '
    'unchanged. None selected: every outer face without another face feature that is no model mirror plane. An '
    'alternative to infinite_elements without a layer to mesh: the faces may lie directly on conductors, coils, '
    'permanent magnets and linear, saturating or hysteretic iron. The outer faces left out are infinite planes by '
    'images, at most one per axis: magnetic insulation (A = 0, also a face without a feature; the image currents are '
    'opposite), symmetry or perfect_magnetic_conductor (equal image currents). Net current: it is an outcome of '
    'every step (voltage-driven, circuit and induced currents included) and returns at return_distance R, where A = '
    '0 (far field A = -mu0 I ln(r / R) / (2 pi), mirror images counted in I); scalar exterior_current [A] with all '
    'images. Voltages, flux linkages and energies then depend on R as ln R (a run warning); models whose currents '
    'add up to zero, and those with an insulation plane, do not depend on R. A passive conductor (sigma_dc without a '
    'feature) counts as connected to that return at both ends, so it picks up a net current while the field changes: '
    'a bar with open ends is a solid_conductor of current 0. external_field is applied at infinity with its waveform '
    '(A -> f(t) (B_x (y - c_y) - B_y (x - c_x)), c the centre of the window or an insulation / even plane) and no '
    'outer face is held: it must run along an insulation plane and cross a symmetry / perfect_magnetic_conductor '
    'plane at right angles. Energy: magnetic_energy includes the field outside, out to R (with external_field the '
    'energy of the scattered field there); the bookkeeping stays exact (energy_balance_error). moving_band: inside '
    'the window, one element layer off the exterior faces. force_calculation: a body on an exterior face takes the '
    'stress of the air just outside it. Not on the exterior faces: thin_layer ends, impedance_boundary conductors '
    '(one element layer of air between), moving conductors that would run through them. Not with '
    'displacement_current, magnetic_field, infinite_elements, periodic conditions (so no linear_moving_band) or a '
    'one-sided thin_layer / impedance_boundary on an outer face; one per physics. Periodic steady state: the block '
    'is the same at every harmonic, external_field acts with the harmonics of its waveform (a ramped start is '
    'ignored). Fields are shown in the drawn window only. ' + _RING_RULES
    + 'and the bookkeeping stays exact; a passive ring conductor is a closed turn, an open one a solid_conductor of '
    'current 0. external_field is axial (B_y only: A_phi -> f(t) B_y r / 2). No moving band beside it (moving_band is '
    'planar, linear_moving_band needs a periodic condition).')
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
_DESCRIPTION_AC_3D = (
    'FEM-BEM coupling (fem.bem_coupling), tetrahedra only: beyond the selected outer faces lies unbounded quasi-static '
    'air (mu_r = 1, no current, no radiation), mu0 H = B0 - grad u with one scalar u per node (quadratic elements: and '
    'edge midpoint) of those faces, solved exactly by boundary elements (piecewise linear u). Tangential H and normal '
    'B are continuous: u joins the edge-element system as extra unknowns with one dense real block that is the same at '
    'every frequency and built once per geometry (8 n^2 bytes, refused beyond max_boundary_dofs or the free host '
    'memory); the operator stays complex symmetric. None selected: every outer face without another face feature that '
    'is no model mirror plane. An alternative to infinite_elements without a layer to mesh: the faces may lie directly '
    'on conductors and linear or saturating iron. No current crosses them: eddy currents turn there, solid_conductor '
    'terminals lie on the other faces. The outer faces left out are infinite planes by images, at most one per axis: '
    'magnetic_insulation / antisymmetry (B along the plane, also a face without a feature) or '
    'perfect_magnetic_conductor / symmetry (B normal to it). Coils: the coil field T (winding and hole) must not run '
    'along an exterior face: keep the side of a winding one element layer inside, its ends may be flush (build error '
    'otherwise); no coil terminals on an exterior face. external_field is applied at infinity and no face is held: it '
    'must run along an insulation plane and cross a symmetry / perfect magnetic conductor plane at right angles. '
    'Totals: energy includes the field outside (with external_field the energy of the scattered field there), so V I* '
    '/ 2 of the drives = losses + 2 j omega energy holds over all space without one; eddy_loss is unchanged (none '
    'outside). force_calculation: a body on an exterior face takes the stress of the air just outside it. Not on the '
    'exterior faces: edges of an interior thin_layer, impedance_boundary conductors (one element layer of air '
    'between), moving conductors that would run through them. Not with displacement_current, magnetic_field, '
    'infinite_elements, periodic conditions, winding capacitances or a thin_layer / impedance_boundary on an outer '
    'face; one per physics. Fields are shown in the drawn window only.')
_DESCRIPTION_TRANSIENT_3D = (
    'FEM-BEM coupling (fem.bem_coupling), tetrahedra only: beyond the selected outer faces lies unbounded quasi-static '
    'air (mu_r = 1, no current, no radiation), mu0 H = B0(t) - grad u with one scalar u per node (quadratic elements: '
    'and edge midpoint) of those faces, solved exactly by boundary elements (piecewise linear u). Tangential H and '
    'normal B are continuous at every step end: u joins the edge-element system as extra unknowns with one dense real '
    'block that is constant in time and built once per geometry (8 n^2 bytes, refused beyond max_boundary_dofs or the '
    'free host memory). The step operator stays symmetric (LDL^T; LU with moving conductors); a factor kept between '
    'steps or Newton iterations is reused as without the exterior, by GMRES instead of CG. Every new factorisation '
    'also factorises the dense block (n^3 / 3 flops). None selected: every outer face without another face feature '
    'that is no model mirror plane. An alternative to infinite_elements without a layer to mesh: the faces may lie '
    'directly on conductors, permanent magnets and linear, saturating or hysteretic iron. No current crosses them: '
    'eddy currents turn there, solid_conductor terminals lie on the other faces. The outer faces left out are infinite '
    'planes by images, at most one per axis: magnetic_insulation / antisymmetry (B along the plane, also a face '
    'without a feature) or perfect_magnetic_conductor / symmetry (B normal to it). Coils (current, voltage or '
    'circuit): the coil field T (winding and hole) must not run along an exterior face: keep the side of a winding one '
    'element layer inside, its ends may be flush (build error otherwise); no coil terminals on an exterior face. '
    'external_field is applied at infinity with its waveform and no face is held: it must run along an insulation '
    'plane and cross a symmetry / perfect magnetic conductor plane at right angles. Energy: energy includes the field '
    'outside (with external_field the energy of the scattered field there), input_energy the work of the applied '
    'field on it; the bookkeeping stays exact (energy_balance_error). force_calculation: a body on an exterior face '
    'takes the stress of the air just outside it. moving_conductor: inside the window, or moving along an exterior '
    'face, not through it. Not on the exterior faces: edges of an interior thin_layer, impedance_boundary conductors '
    '(one element layer of air between). Not with a sliding_interface, displacement_current, magnetic_field, '
    'infinite_elements, periodic conditions or a thin_layer / impedance_boundary on an outer face; one per physics. '
    'Periodic steady state: the block is the same at every harmonic and sits in the factor of each; an external_field '
    'is applied at infinity with every harmonic of its waveform. Fields are shown in the drawn window only.')


_AC_SUMMARY = ('Open space around the model without meshing the air: the alternating magnetic field leaves the '
               'selected outer faces as if air continued forever, so the drawn region can end close to, or right at, '
               'the conductors, coils and iron.')
_TRANSIENT_SUMMARY = ('Open space around the model without meshing the air: the changing magnetic field leaves the '
                      'selected outer faces as if air continued forever, so the drawn region can end close to, or '
                      'right at, the conductors, coils, magnets and iron.')
RETURN_DISTANCE_PARAM = Param(
    'return_distance', 'float', 1.0, label='Return distance', unit='m', min=0.0, min_exclusive=True,
    help='Radius R at which a net current of the model returns: A = 0 there, far field -mu0 I ln(r / R) / (2 pi). '
         'Outside the circle about the window with its mirror images (error). Inductances per metre of a net current '
         'grow by 0.2 uH/m x ln(R2 / R1); no effect when the currents add up to zero or beside a magnetic insulation '
         'plane. A very large R suppresses the net current of voltage-driven and passive conductors. Unused '
         'axisymmetric (ring currents close on themselves).',
    tip='How far away the current flows back when the drawn currents do not add up to zero.\n\n'
        'It does not matter for a go and return pair of conductors. For a single conductor, set it to the distance of '
        'the real return path.\n\nNot used in axisymmetric models, where every current runs around the axis and closes '
        'on itself.')


def _feature_type(mesh_kind, description, summary=_SUMMARY, extra_params=(), validate=_issues,
                  memory_estimate=_memory) -> FeatureType:
    return FeatureType(
        BEM_EXTERIOR_FEATURE, BEM_EXTERIOR_LABEL, 'boundary_condition', 'boundary',
        params=(*extra_params, MAX_BOUNDARY_PARAM),
        allow_interior=False, min_entities=0,   # none: every free window face (exterior_faces)
        summary=summary, description=description, apply=_apply, validate=validate, memory_estimate=memory_estimate,
        memory_estimate_context=True, grids=(mesh_kind,))


BEM_EXTERIOR_2D = _feature_type(TRIANGLE_MESH, _DESCRIPTION_2D)
BEM_EXTERIOR_AC_2D = _feature_type(TRIANGLE_MESH, _DESCRIPTION_AC_2D, _AC_SUMMARY, (RETURN_DISTANCE_PARAM,),
                                   _ac_issues, _ac_memory)
BEM_EXTERIOR_TRANSIENT_2D = _feature_type(TRIANGLE_MESH, _DESCRIPTION_TRANSIENT_2D, _TRANSIENT_SUMMARY,
                                          (RETURN_DISTANCE_PARAM,), _transient_issues, _transient_memory)
BEM_EXTERIOR_3D = _feature_type(TETRAHEDRON_MESH, _DESCRIPTION_3D)
BEM_EXTERIOR_AC_3D = _feature_type(TETRAHEDRON_MESH, _DESCRIPTION_AC_3D, _AC_SUMMARY, (), _ac3d_issues, _ac_memory)
# (a sliding_interface beside it: definition_sliding3d's validation)
BEM_EXTERIOR_TRANSIENT_3D = _feature_type(TETRAHEDRON_MESH, _DESCRIPTION_TRANSIENT_3D, _TRANSIENT_SUMMARY, (),
                                          _ac3d_issues)

__all__ = ('BEM_EXTERIOR_2D', 'BEM_EXTERIOR_3D', 'BEM_EXTERIOR_AC_2D', 'BEM_EXTERIOR_AC_3D', 'BEM_EXTERIOR_FEATURE',
           'BEM_EXTERIOR_TRANSIENT_2D', 'BEM_EXTERIOR_TRANSIENT_3D', 'enabled_exterior', 'exterior_build_time',
           'exterior_faces', 'exterior_solve_text', 'exterior_trace_dofs')
