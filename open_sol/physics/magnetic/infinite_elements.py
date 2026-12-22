"""The 'infinite_elements' feature of the magnetic types (magnetostatics, magnetic_fields_ac, magnetic_fields_transient
and magnetic_fields_h_transient on triangles, magnetostatics_3d, magnetic_fields_ac_3d, magnetic_fields_transient_3d
and magnetic_fields_h_transient_3d on tetrahedra; magnetostatics also on planar rectangular cells, a 'cartesian' frame:
solver.MagneticPhysics.set_infinite_elements): its FeatureTypes (2D, 2D triangles only, 2D transient, 2D H formulation,
3D scalar potential, the two 3D edge-element A types, the 3D H formulation) over the shared factory of
model.definition_infinite (Params, apply, shared validation) with the magnetic texts, the external-field centring rule,
the entity rules and the memory estimates; the map itself is fem.infinite_elements, the solvers apply it in their
assembly (system_fem / solver_ac_fem curl blocks, solver_transient_fem layer blocks, h_formulation mapped Whitney
masses and curl weights, solver_fem3d stiffness, nedelec_common3d mapped curl / mass coefficients, h_formulation3d
mapped Whitney masses and curl tensors). Imports no cupy at module level."""
from functools import partial

from ...core.memory_estimate import (BOOL_BYTES, COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES, MemoryEstimate)
from ...core.mirror import mirror_faces
from ...model.definition_helpers import is_axisymmetric, plain_number
from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...model.definition_infinite import (INFINITE_ELEMENTS_FEATURE, has_infinite_elements,
                                          infinite_elements_feature_type, on_tensor_mesh, tensor_layer_memory)
from ...model.definition_periodic import PERIODIC_FEATURE
from ...model.geometry import expand_entities
from ...model.schema import PERIODIC_STEADY_STATE_STUDY, Issue

__all__ = ('INFINITE_ELEMENTS_2D', 'INFINITE_ELEMENTS_2D_TRIANGLES', 'INFINITE_ELEMENTS_3D', 'INFINITE_ELEMENTS_AC_3D',
           'INFINITE_ELEMENTS_FEATURE', 'INFINITE_ELEMENTS_H_2D', 'INFINITE_ELEMENTS_H_3D',
           'INFINITE_ELEMENTS_TRANSIENT_2D',
           'INFINITE_ELEMENTS_TRANSIENT_3D', 'has_infinite_elements')

_DESCRIPTION = (
    'Infinite-element domain: the selected domain objects form a layer around the modelled region (a frame of '
    "rectangles / boxes for 'cartesian', a ring / spherical or cylindrical shell for the others, e.g. a difference of "
    'two circles / spheres) whose coordinates are stretched onto the unbounded exterior, so the open-space field is '
    'modelled in a small window. Map: depth s into the layer from its inner surface (inner box face, or inner radius r0 '
    "about the centre) -> s' = s P / (P - s), P = pole_distance (0 = the layer thickness: the outer surface lies at "
    "infinity, the default; a larger P puts it at the finite distance w P / (P - w)); slope 1 at the inner surface, so "
    "the metric is continuous there. 'cartesian' stretches each axis beyond the inner box (faces without a layer, e.g. "
    "mirror planes, are not stretched); 'cylindrical': planar 2D radial about (center_x, center_y), axisymmetric r and "
    "z separately (a cylinder shell and its end caps), 3D radial about the line through the centre along `axis` plus "
    "the end caps along it; 'spherical': 3D radial about the centre, axisymmetric radial in the (r, z) plane about a "
    'centre on the axis (center_x = 0; planar 2D: an error). The inner surface of a radial layer must be a circle / '
    'sphere about the centre (else refused at build, overridable by model_check). Elements beyond the outer surface '
    '(the corners of a ring inscribed in '
    'the window) are held at the far-field value 0. Weak forms: the mapped Jacobian F enters the element assembly '
    "(2D: B' = F B / det F, dV' = det F dV, axisymmetric the A / r term at the mapped radius; 3D: mu det F F^-1 F^-T) at "
    'a rule 2 degrees higher; the layer must be air (mu_dc = 1, up to 1e-3 off it a warning, no remanence, saturation, '
    'current, conductor, ideal iron or held potential there: build error; '
    "solver_defaults.model_check 'warning' runs another mu_dc (in the static and AC types) and, in magnetic_fields_ac "
    'on triangles, a sigma_dc there as an unbounded exterior of that medium, not beside external_field; '
    'magnetic_fields_transient ignores both there). With external_field the field is applied at '
    'infinity: the unknown is the total potential in the modelled region and the reduced one (total minus the '
    'applied A = B_x (y - c_y) - B_y (x - c_x) / axisymmetric B_y r / 2 / 3D phi_m = -B . (x - c) / mu0, c = the '
    'centre) in the '
    'layer, coupled by a load on the dofs next to the inner surface; a magnetic insulation face the layer does not '
    'reach then holds the '
    'total applied potential, and a symmetry face (2D) or insulation face (3D) the layer does not reach must be crossed '
    'normally / passed tangentially by the applied field (build error; with this feature external_field may be combined '
    'with mirror planes). Totals: energy and losses include the layer (the exterior energy; with external_field the '
    'energy of the scattered field there). Element fields (B, H, w_mag) read 0 in the layer; plots there show the field '
    'in the stretched coordinates, and probes / derived values placed in the layer read those, not the physical field. '
    'One per physics; no time-dependent conductors in the layer. Rectangular cells (magnetostatics only, planar '
    "Cartesian): a 'cartesian' frame, the window minus one inner box of cells, each reached side stretched through "
    'the cell lengths along it and the face areas across it (cell values act as nodes: the outermost half cell ends '
    'at the outer face, held at A = 0); no external_field beside it; magnetic_fields_ac and magnetostatics_3d take '
    'no layer on rectangular cells (triangles / tetrahedra).')
_SUMMARY = ('Turns the selected outer layer of the model into open space reaching to infinity, so the magnetic field '
            'can spread out freely and the drawn region can be kept small.')
_CENTRE_NOTE = ' (also the origin of the applied potential of an external field)'
_MIRROR_REASON = ('a radial layer cut by a mirror plane, or the origin of the applied potential of an external field, '
                  'is centred on it')


def _external_field(vctx, physics_spec):
    """Beside an external field every layer (also 'cartesian') is centred on the mirror planes: its centre is the
    origin of the applied potential."""
    return any(feature.enabled and feature.type == 'external_field' for feature in physics_spec.features)


def _memory(values, n_selected_cells, mesh):
    """Host bool masks of the layer, its inner region and outside (per element) and the cached background lift /
    load (float64 per element as a dof bound); the layer's higher-degree quadrature is not booked (a thin shell).
    Rectangular cells: model.definition_infinite.tensor_layer_memory."""
    if getattr(mesh, 'kind', None) == TENSOR_MESH:
        return tensor_layer_memory(mesh)
    elements = int(getattr(mesh, 'n_elements', 0))
    return MemoryEstimate.from_items(host_items=(
        ('infinite-element masks (host bool)', 3 * BOOL_BYTES * elements),
        ('infinite-element background lift and load (float64)', 2 * FLOAT64_BYTES * elements)))


_magnetic_feature_type = partial(infinite_elements_feature_type, summary=_SUMMARY, description=_DESCRIPTION,
                                 centre_note=_CENTRE_NOTE, mirror_reason=_MIRROR_REASON,
                                 centred_on_mirrors=_external_field, memory_estimate=_memory)


def _tensor_issues(vctx, physics_spec, feature_spec, values, path):
    """Rectangular cells: no external_field beside the layer (its applied-at-infinity reduction is built on triangles
    only)."""
    if not on_tensor_mesh(vctx, physics_spec) or not _external_field(vctx, physics_spec):
        return []
    return [Issue('error', path, 'external_field beside an infinite-element layer on rectangular cells: the field '
                                 'applied at infinity is built on triangle meshes only (use a triangle mesh, or drop '
                                 'the layer and hold the field on the window faces)')]


# magnetostatics (rectangular cells too); magnetic_fields_ac takes INFINITE_ELEMENTS_2D_TRIANGLES (no tensor layer)
INFINITE_ELEMENTS_2D = _magnetic_feature_type(three_d=False, grids=(TENSOR_MESH, TRIANGLE_MESH),
                                              validate=_tensor_issues)
INFINITE_ELEMENTS_2D_TRIANGLES = _magnetic_feature_type(three_d=False)
INFINITE_ELEMENTS_3D = _magnetic_feature_type(three_d=True)


# ---- the 3D edge-element (Nedelec A) types: magnetic_fields_ac_3d, magnetic_fields_transient_3d ----
_NEDELEC_LOCAL_DOFS = 20      # dofs per tetrahedron at Nedelec degree 2 (the upper figure of the layer's matrices)
_NEDELEC_DOFS_PER_ELEMENT = 7   # ~2 (edges + faces) / elements at degree 2: the lift and load vectors (upper figure)
_LAYER_CHUNK = 5_000          # = nedelec_common3d.LAYER_CHUNK (that module imports cupy)
_NEDELEC_MAP = (
    'Infinite-element domain (3D edge elements): the selected domain objects form a layer around the modelled region '
    "(a frame of boxes for 'cartesian', a spherical or cylindrical shell for the others, e.g. a difference of two "
    'spheres) whose coordinates are stretched onto the unbounded exterior, so the open-space field is modelled in a '
    'small window. Map: depth s into the layer from its inner surface -> s P / (P - s), P = pole_distance (0 = the '
    'layer thickness: the outer surface at infinity, the default; a larger P puts it at the finite distance w P / (P - '
    "w)); slope 1 at the inner surface. 'cartesian' stretches each axis beyond the inner box (faces without a layer, "
    "e.g. mirror planes, are not stretched); 'cylindrical' radially about the line through the centre along `axis` "
    "plus the end caps; 'spherical' radially about the centre. The inner surface of a radial layer must be a sphere / "
    'cylinder about the centre (else refused at build, overridable by model_check). Weak form: in the layer A is the '
    'covariant pullback F^T A\' (F = '
    "dx'/dx; tangential traces, so the edge dofs, unchanged), the curl-curl term takes F^T nu F / det F and the mass "
    'terms (the gauge regularisation) det F F^-1 m F^-T, at a rule 2 degrees higher; the tangential dofs of the outer '
    'surface are held at 0 (the far field) and the elements beyond it (the corners of a shell inscribed in the window) '
    'leave the solve. The layer is source-free lossless linear air: mu_dc = 1 (up to 1e-3 off it a '
    'warning; further off refused, overridable by model_check without an applied field), no sigma_dc '
    '(never overridable here), coil (winding '
    'or its opening), solid or moving conductor, saturating, '
    'hysteretic or magnet material there or beyond it, no applied-field face on it (build errors; features '
    'sharing domain objects with the layer: validation errors), and window faces on its outer surface stay magnetic '
    "insulation. Totals: the energy includes the layer (the exterior field energy, from the layer's mapped curl "
    "matrix). Element fields: B in the layer is the pulled-back curl A = det F "
    "F^-1 B' (equal to the field at the inner surface, not the physical field deeper in), w_mag and H read 0 there; "
    'probes placed in the layer read the pulled-back B. One per physics.')
_AC_3D_DESCRIPTION = (
    _NEDELEC_MAP + ' magnetic_fields_ac_3d: no mu_dc_loss, laminated core, core_loss, effective_curve / small_signal '
    'material, impedance boundary or thin layer on the layer either. With external_field the field is applied at '
    'infinity: the unknown is the total A in the modelled region and the reduced one (total minus A0 = B x (r - c) / '
    '2, c = the layer centre) in the layer, coupled by a load on the dofs next to the inner surface; insulation faces '
    'the layer does not reach hold the total A0, natural faces of the modelled region keep their condition on the '
    'total field, natural faces of the layer (e.g. a symmetry plane through it) must be crossed normally by the field, '
    'and the centre lies on every mirror plane; the energy then counts the scattered field in the layer, and its B '
    'display and probes there show the pulled-back reduced field. Not beside a periodic / sector condition.')
_TRANSIENT_3D_DESCRIPTION = (
    _NEDELEC_MAP + ' magnetic_fields_transient_3d: with external_field the field is applied at infinity as in '
    'magnetic_fields_ac_3d (the total A in the modelled region, the reduced one in the layer, its waveform scaling the '
    'lift; natural faces of the layer crossed normally, the centre on every mirror plane; the energy counts the '
    'scattered field in the layer). Beside a periodic / sector condition the layer must be stretched alike on both '
    'sides of each cut (a cartesian layer not stretching the cut faces, a radial one about the rotation axis; checked '
    'at build).')
_NEDELEC_SUMMARY = ('Turns the selected outer layer of the model into open space reaching to infinity, so the '
                    'magnetic field of coils and conductors can spread out freely and the drawn region can be kept '
                    'small.')
# features whose domain objects may not be part of the layer (validation; the solver refuses the elements at build)
_AC_3D_DOMAIN_FEATURES = ('coil', 'solid_conductor', 'moving_conductor', 'laminated_core', 'core_loss',
                          'impedance_boundary')
_TRANSIENT_3D_DOMAIN_FEATURES = ('coil', 'solid_conductor', 'moving_conductor', 'core_loss')


def _entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


def _nedelec_issues(vctx, physics_spec, feature_spec, values, path, domain_features=(), external_field=True,
                    periodic=False) -> list:
    """Domain features sharing objects with the layer, (periodic False) a periodic / sector condition beside it, and
    (external_field False) an external field beside it: errors."""
    layer = _entities(vctx.spec, feature_spec.selection) - {'all'}
    issues = []
    for feature in physics_spec.features:
        if not feature.enabled or feature is feature_spec:
            continue
        if feature.type in domain_features:
            shared = sorted(layer & _entities(vctx.spec, feature.selection))
            if shared:
                issues.append(Issue('error', path, f"{feature.type} '{feature.name}' shares {', '.join(shared)} with "
                                                   'the infinite-element layer, which must be source-free air: keep '
                                                   'it inside the layer'))
        elif feature.type == PERIODIC_FEATURE and not periodic:
            issues.append(Issue('error', path, f"{PERIODIC_FEATURE} '{feature.name}' beside infinite elements is not "
                                               'supported'))
        elif feature.type == 'external_field' and not external_field:
            issues.append(Issue('error', path, f"external_field '{feature.name}' beside infinite elements is not "
                                               'supported by this physics (drive the field by coils inside the '
                                               'layer)'))
    return issues


def _nedelec_memory(values, n_selected_cells, mesh, complex_values=True):
    """Host bool masks of the layer, its inner region and outside (per element); the layer's own mapped matrices
    (AC: curl and mass, complex128; transient: curl, float64) at n_local^2 entries per layer element (an upper figure,
    degree 2) with one chunk of their COO temporaries; AC also the applied-field lift and load (complex128 per dof)."""
    elements = int(getattr(mesh, 'n_elements', 0))
    layer = int(n_selected_cells)
    entries = _NEDELEC_LOCAL_DOFS * _NEDELEC_LOCAL_DOFS
    chunk = min(layer, _LAYER_CHUNK) * entries
    if complex_values:
        items = (('infinite-element layer curl and mass matrices (complex128 CSR)',
                  2 * COMPLEX128_CSR_ENTRY_BYTES * entries * layer),
                 ('infinite-element applied-field lift and load (complex128)',
                  2 * COMPLEX128_BYTES * _NEDELEC_DOFS_PER_ELEMENT * elements),
                 ('infinite-element layer blocks of one chunk and their COO indices',
                  chunk * (2 * COMPLEX128_BYTES + 2 * INT64_BYTES)))
    else:
        items = (('infinite-element layer curl matrix (float64 CSR)', FLOAT64_CSR_ENTRY_BYTES * entries * layer),
                 ('infinite-element layer blocks of one chunk and their COO indices',
                  chunk * (2 * FLOAT64_BYTES + 2 * INT64_BYTES)))
    return MemoryEstimate.from_items(host_items=(
        ('infinite-element masks (host bool)', 3 * BOOL_BYTES * elements), *items))


INFINITE_ELEMENTS_AC_3D = infinite_elements_feature_type(
    three_d=True, summary=_NEDELEC_SUMMARY, description=_AC_3D_DESCRIPTION, centre_note=_CENTRE_NOTE,
    mirror_reason=_MIRROR_REASON, centred_on_mirrors=_external_field,
    validate=partial(_nedelec_issues, domain_features=_AC_3D_DOMAIN_FEATURES),
    memory_estimate=_nedelec_memory)
INFINITE_ELEMENTS_TRANSIENT_3D = infinite_elements_feature_type(
    three_d=True, summary=_NEDELEC_SUMMARY, description=_TRANSIENT_3D_DESCRIPTION, centre_note=_CENTRE_NOTE,
    mirror_reason=_MIRROR_REASON, centred_on_mirrors=_external_field,
    validate=partial(_nedelec_issues, domain_features=_TRANSIENT_3D_DOMAIN_FEATURES, periodic=True),
    memory_estimate=partial(_nedelec_memory, complex_values=False))


# ---- magnetic_fields_transient (2D, P1 triangles) ----
_TRANSIENT_2D_DESCRIPTION = (
    _DESCRIPTION + ' magnetic_fields_transient: the layer and the elements beyond it leave the time-stepped elements; '
    'the layer adds only its constant mapped curl-curl matrix to the stiffness of every step (no eddy '
    'current, no mass term: sigma_dc != 0 in it or beyond it is refused by default, with solver_defaults.model_check '
    "'warning' it is ignored there), so the step operators and their cache are unchanged otherwise. "
    'No coil, solid conductor, superconductor, laminated core, core_loss region, bh_loop point, bh_curve, '
    'Jiles-Atherton or magnet material there (build errors; features sharing domain objects with the layer: '
    'validation errors); a moving band must not touch it. Not beside periodic / sector conditions or thin layers, gaps '
    'and impedance boundaries. With external_field the field is applied at infinity as in magnetostatics, its waveform '
    'scaling the lift and the load; the energy then counts the scattered field in the layer and the bookkeeping stays '
    'exact; not beside a moving band, and not in a periodic_steady_state study (the harmonic balance takes the layer '
    'without an external field).')
_TRANSIENT_2D_DOMAIN_FEATURES = ('coil', 'solid_conductor', 'superconductor', 'laminated_core', 'core_loss')
_TRANSIENT_2D_REFUSED = ('thin_layer', 'thin_gap', 'impedance_boundary')
_TRANSIENT_LAYER_RULE_POINTS = 7    # the layer's rule (Dunavant degree 5, axisymmetric; planar 4: 6 points)
_TRANSIENT_LAYER_POINT_VALUES = 30  # float64 per layer rule point at its assembly: Q', gradients, F, weights, tangent
_TRANSIENT_LIFT_VECTORS = 4         # float64 per dof beside an external field: unit lift, applied load, two lifts


def _transient_2d_issues(vctx, physics_spec, feature_spec, values, path) -> list:
    """The edge-element rules without the periodic one's exception (domain features sharing objects with the layer,
    a periodic / sector condition beside it), thin layers / gaps / impedance boundaries beside it, and beside an
    external field a moving band or a periodic_steady_state study (errors)."""
    issues = _nedelec_issues(vctx, physics_spec, feature_spec, values, path,
                             domain_features=_TRANSIENT_2D_DOMAIN_FEATURES)
    enabled = [feature for feature in physics_spec.features if feature.enabled and feature is not feature_spec]
    externals = [feature.name for feature in enabled if feature.type == 'external_field']
    for feature in enabled:
        if feature.type in _TRANSIENT_2D_REFUSED:
            issues.append(Issue('error', path, f"{feature.type} '{feature.name}' beside infinite elements is not "
                                               'supported by this physics (the sheet dof split and the layer share no '
                                               'numbering)'))
        elif feature.type == 'moving_band' and externals:
            issues.append(Issue('error', path, f"moving band '{feature.name}' beside infinite elements and "
                                               f"external_field '{externals[0]}' is not supported (the applied "
                                               "field's load of the modelled region would miss the band annulus)"))
    if externals and getattr(vctx.spec.study, 'type', None) == PERIODIC_STEADY_STATE_STUDY:
        issues.append(Issue('error', path, f"external_field '{externals[0]}' beside infinite elements in a periodic "
                                           'steady-state study is not supported (the lift of the field applied at '
                                           'infinity moves with time); run the time-dependent study'))
    return issues


def _transient_2d_memory(values, n_selected_cells, mesh):
    """Host bool masks of the layer, its inner region and outside (per element); the layer's element blocks (3 x 3),
    their CSR and block rows; its rule-point arrays of the one assembly pass; beside an external field the lift,
    applied load and the committed / trial lifts (float64 per dof; elements as their upper bound)."""
    elements = int(getattr(mesh, 'n_elements', 0))
    layer = int(n_selected_cells)
    return MemoryEstimate.from_items(host_items=(
        ('infinite-element masks (host bool)', 3 * BOOL_BYTES * elements),
        ('infinite-element layer blocks, CSR and block rows (host)',
         layer * (9 * FLOAT64_BYTES + 9 * FLOAT64_CSR_ENTRY_BYTES + 4 * INT64_BYTES) + INT64_BYTES * elements),
        ('infinite-element layer quadrature of its assembly (host float64)',
         _TRANSIENT_LAYER_RULE_POINTS * _TRANSIENT_LAYER_POINT_VALUES * FLOAT64_BYTES * layer),
        ('infinite-element external-field lifts and load (host float64)',
         _TRANSIENT_LIFT_VECTORS * FLOAT64_BYTES * elements)))


INFINITE_ELEMENTS_TRANSIENT_2D = infinite_elements_feature_type(
    three_d=False, summary=_SUMMARY, description=_TRANSIENT_2D_DESCRIPTION, centre_note=_CENTRE_NOTE,
    mirror_reason=_MIRROR_REASON, centred_on_mirrors=_external_field, validate=_transient_2d_issues,
    memory_estimate=_transient_2d_memory)


# ---- magnetic_fields_h_transient (2D H formulation, Whitney edges) ----
_H_2D_DESCRIPTION = (
    'Infinite-element domain (H formulation): the selected domain objects form a layer around the modelled region (a '
    "frame of rectangles for 'cartesian', a ring for 'cylindrical', an axisymmetric spherical shell for 'spherical', "
    'e.g. a difference of two circles) whose coordinates are stretched onto the unbounded exterior, so the open-space '
    "field is modelled in a small window. Map: depth s into the layer from its inner surface -> s' = s P / (P - s), P "
    '= pole_distance (0 = the layer thickness: the outer surface at infinity, the default); slope 1 at the inner '
    "surface. 'cartesian' stretches each axis beyond the inner box (faces without a layer, e.g. mirror planes, are not"
    " stretched); 'cylindrical': planar radial about (center_x, center_y), axisymmetric r and z separately; "
    "'spherical' (axisymmetric only) radial in the (r, z) plane about a centre on the axis. The inner surface of a "
    'radial layer must be a circle about the centre (else refused at build, overridable by model_check). Weak form: in '
    'the layer H is the pullback F^T '
    "H' (the edge circulations unchanged), so its edge-element mass takes mu0 det F F^-1 F^-T and its curl term "
    "rho_air / det F (the 2D curl is a density; axisymmetric with r' / r), at a rule 2 degrees higher; the layer joins"
    ' the constant part of the step operator (the kept factor and its reuse are unchanged). The tangential field of '
    'the outer surface and every edge of the elements beyond it (the corners of a ring inscribed in the window) are '
    'held at 0; magnetic_insulation on a stretched window face is a build error. The layer is air (mu_dc = 1, sigma_dc'
    " = 0: only the air_resistivity; others are refused by default, with solver_defaults.model_check 'warning' both "
    'are ignored and the layer stays air), no superconductor, conductor, saturating material or probe in it or beyond '
    'it '
    '(build errors; features sharing domain objects with the layer: validation errors), no periodic / sector '
    'condition. Transport currents: the layer carries their field to infinity (no held line field); planar currents '
    'must sum to zero at every time (a go and a return conductor: a net 2D current has a logarithmically divergent '
    'inductance; one driven conductor is a validation error, a nonzero sum a run-time error), unless an odd mirror '
    'plane (magnetic insulation of another physics) images each with the opposite current; axisymmetric ring currents '
    'are free (a dipole far field); the conductor voltage is then -lambda x depth (the multiplier). With '
    'external_field the field is applied at infinity: the unknown is the total H in the modelled region and the '
    'reduced H - f(t) B0 / mu0 in the layer, joined by a lift on the interface edges; the applied field enters through'
    ' its Faraday field E0 = df/dt (B_y (x - c_x) - B_x (y - c_y)) (axisymmetric -df/dt B_z r / 2; c = the layer '
    'centre) on the interface, so normal B and tangential E stay continuous without an integral over the exterior. '
    'Faces of the modelled region that hold the field keep it; a magnetic_insulation / odd mirror face needs the field'
    ' along it and the centre on its line, a perfect_magnetic_conductor / symmetry face of the modelled region a field'
    ' crossing it at right angles (build errors). Totals: energies and losses include the layer (with external_field '
    'the energy of the reduced field there, the input the work of the applied field through the interface: the energy '
    'balance stays exact). Element fields read 0 in the layer and beyond. One per physics.')
_H_2D_DOMAIN_FEATURES = ('superconductor', 'conductor')


def _h_2d_issues(vctx, physics_spec, feature_spec, values, path) -> list:
    """The edge-element rules (superconductor / conductor domains sharing objects with the layer, a periodic / sector
    condition beside it) and, planar without an odd mirror plane, a single conductor that may carry a transport
    current (its net current has no open-space limit; errors)."""
    issues = _nedelec_issues(vctx, physics_spec, feature_spec, values, path, domain_features=_H_2D_DOMAIN_FEATURES)
    settings = vctx.registry.physics_type(physics_spec.type).settings
    odd = any(sign < 0 for sign in mirror_faces(vctx.spec, physics_spec.name).values())
    if is_axisymmetric(vctx.values(settings, physics_spec.settings)) or odd:
        return issues
    driven = [feature.name for feature in physics_spec.features
              if feature.enabled and feature.type == 'conductor'
              and (feature.params.get('drive', 'current') == 'circuit'
                   or plain_number(feature.params.get('current', 0.0), vctx.parameters) != 0.0)]
    if len(driven) == 1:
        issues.append(Issue('error', path, f"conductor '{driven[0]}' carries a transport current beside infinite "
                                           'elements with no return conductor: a net current in planar 2D has a field '
                                           'decaying as 1 / r and a logarithmically divergent inductance (no '
                                           'open-space limit); add the return conductor (the currents must sum to '
                                           'zero at every time) or truncate the window without the layer'))
    return issues


_H_RULE_POINTS = 7          # the layer's rule (Dunavant degree 5, axisymmetric; planar 4: 6 points)
_H_POINT_VALUES = 24        # float64 per layer rule point at its assembly: points, Whitney functions, F, F^-1, det F,
#                             mapped point, the tensor factor, weights
_H_LIFT_VECTORS = 4         # float64 per dof beside an external field: the lift, M_layer g, the interface load, the sum


def _h_2d_memory(values, n_selected_cells, mesh):
    """Host bool masks of the layer, its inner region and outside (per element); the layer's unit-mu0 mapped Whitney
    masses (3 x 3 per layer element), the positions; its rule-point arrays of the one assembly pass; beside an
    external field the lift, M_layer g, the interface load and their difference (float64 per edge) and the lift's J
    (float64 per element). The mapped curl weights overwrite the solver's own element arrays."""
    elements = int(getattr(mesh, 'n_elements', 0))
    edges = int(getattr(mesh, 'n_edges', 0)) or 2 * elements
    layer = int(n_selected_cells)
    return MemoryEstimate.from_items(host_items=(
        ('infinite-element masks (host bool)', 3 * BOOL_BYTES * elements),
        ('infinite-element mapped Whitney masses and positions (host)',
         layer * 9 * FLOAT64_BYTES + 3 * INT64_BYTES * elements),
        ('infinite-element layer quadrature of its assembly (host float64)',
         _H_RULE_POINTS * _H_POINT_VALUES * FLOAT64_BYTES * layer),
        ('infinite-element external-field lift, interface load and lift J (host float64)',
         FLOAT64_BYTES * (_H_LIFT_VECTORS * edges + elements))))


INFINITE_ELEMENTS_H_2D = infinite_elements_feature_type(
    three_d=False, summary=_NEDELEC_SUMMARY, description=_H_2D_DESCRIPTION, centre_note=_CENTRE_NOTE,
    mirror_reason=_MIRROR_REASON, centred_on_mirrors=_external_field, validate=_h_2d_issues,
    memory_estimate=_h_2d_memory)


# ---- magnetic_fields_h_transient_3d (3D H formulation, Whitney edges) ----
_H_3D_DESCRIPTION = (
    'Infinite-element domain (3D H formulation): the selected domain objects form a layer around the modelled region '
    "(a frame of boxes for 'cartesian', a spherical or cylindrical shell for the others, e.g. a difference of two "
    'spheres) whose coordinates are stretched onto the unbounded exterior, so the open-space field is modelled in a '
    "small window. Map: depth s into the layer from its inner surface -> s' = s P / (P - s), P = pole_distance (0 = "
    "the layer thickness: the outer surface at infinity, the default); slope 1 at the inner surface. 'cartesian' "
    "stretches each axis beyond the inner box (faces without a layer, e.g. mirror planes, are not stretched); "
    "'cylindrical' radially about the line through the centre along `axis` plus the end caps; 'spherical' radially "
    'about the centre. The inner surface of a radial layer must be a sphere / cylinder about the centre (else refused '
    "at build, overridable by model_check). Weak form: in the layer H is the covariant pullback F^T H' (the edge "
    'circulations unchanged) and J = curl '
    "H the contravariant det F F^-1 J', so its edge-element mass takes mu0 det F F^-1 F^-T and its curl term rho_air "
    'F^T F / det F, at a rule 2 degrees higher; the layer joins the constant part of the step operator (the kept '
    'factor and its reuse are unchanged). The tangential field of the outer surface and every edge of the elements '
    'beyond it (the corners of a shell inscribed in the window) are held at 0; magnetic_insulation on a stretched '
    'window face is a build error. The layer is air (mu_dc = 1, sigma_dc = 0: only the air_resistivity; others are '
    "refused by default, with solver_defaults.model_check 'warning' both are ignored and the layer stays air), no "
    'superconductor, saturating material or probe in it or beyond it (build errors; features sharing domain objects '
    'with the layer: validation errors); no conductor feature crossing the window (which the layer closes; a closed '
    'ring inside the modelled region may be driven) and no periodic / sector condition beside it. With external_field '
    'the field is applied at infinity: the unknown is the total H in the modelled region and the reduced H - f(t) B0 '
    '/ mu0 in the layer, joined by a lift on the interface edges; the applied field enters through its Faraday field '
    'E0 = -df/dt B0 x (x - c) / 2 (c = the layer centre) on the interface faces, so normal B and tangential E stay '
    'continuous without an integral over the exterior. Faces of the modelled region that hold the field keep it; a '
    'magnetic_insulation / odd mirror face needs the field along it and the centre on its plane, a '
    'perfect_magnetic_conductor / symmetry / even mirror face a field crossing it at right angles (build errors). Its '
    "DC limit is the magnetostatics_3d field with the same layer ('linear' discretization). Totals: energies and "
    'losses include the layer (with external_field the energy of the reduced field there, the input the work of the '
    'applied field through the interface: the energy balance stays exact); the magnetic moment is that of the '
    'modelled region. Element fields '
    'read 0 in the layer and beyond. One per physics.')
_H_3D_DOMAIN_FEATURES = ('superconductor', 'conductor')
_H_3D_LAYER_CHUNK = 10_000   # = h_formulation3d.LAYER_CHUNK (layer elements per rule-point stack)
_H_3D_RULE_POINTS = 14       # the layer's rule (degree 4: the 14-point tetrahedron rule)
_H_3D_POINT_VALUES = 62      # float64 per layer rule point of one stack: points, mapped points, Whitney functions (18),
#                              F, F^-1, the mass and curl tensor factors (9 each), weights


def _h_3d_issues(vctx, physics_spec, feature_spec, values, path) -> list:
    """The edge-element rules (superconductor / conductor domains sharing objects with the layer, a periodic / sector
    condition beside it) and a conductor feature that crosses the window beside the layer (errors; closed rings are
    allowed: definition_h3d.ring_conductors)."""
    from .definition_h3d import ring_conductors   # lazy: it imports this module
    rings = ring_conductors(vctx, physics_spec)
    issues = _nedelec_issues(vctx, physics_spec, feature_spec, values, path, domain_features=_H_3D_DOMAIN_FEATURES)
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'conductor' and feature.name not in rings:
            issues.append(Issue('error', path, f"conductor '{feature.name}' reaches an outer face beside infinite "
                                               'elements: a 3D transport conductor crosses the window, which the layer '
                                               'closes (not supported): truncate the window without the layer, or keep '
                                               'a closed ring inside the modelled region'))
    return issues


def _h_3d_memory(values, n_selected_cells, mesh):
    """Host bool masks of the layer, its inner region and outside (per element) and the solver's position masks; the
    layer's unit-mu0 mapped Whitney masses (6 x 6), curl tensors and mapped resistivities (3 x 3 each) per layer
    element; the rule-point arrays of one LAYER_CHUNK stack; beside an external field the lift, M_layer g, the
    interface load and their difference (float64 per edge), the lift's J (3 float64 per element) and the interface
    search over the mesh faces (int64 element pairs and masks, ~2 faces per element)."""
    elements = int(getattr(mesh, 'n_elements', 0))
    edges = int(getattr(mesh, 'n_edges', 0)) or 2 * elements
    faces = int(getattr(mesh, 'n_faces', 0)) or 2 * elements
    layer = int(n_selected_cells)
    return MemoryEstimate.from_items(host_items=(
        ('infinite-element masks (host bool)', 5 * BOOL_BYTES * elements + BOOL_BYTES * edges),
        ('infinite-element mapped Whitney masses and curl tensors (host float64)',
         layer * (36 + 9 + 9) * FLOAT64_BYTES + 3 * INT64_BYTES * elements),
        ('infinite-element layer quadrature of one stack (host float64)',
         min(layer, _H_3D_LAYER_CHUNK) * _H_3D_RULE_POINTS * _H_3D_POINT_VALUES * FLOAT64_BYTES),
        ('infinite-element external-field lift, interface load and lift J (host float64)',
         FLOAT64_BYTES * (_H_LIFT_VECTORS * edges + 3 * elements)),
        ('infinite-element interface-face search (host int64)', 5 * INT64_BYTES * faces)))


INFINITE_ELEMENTS_H_3D = infinite_elements_feature_type(
    three_d=True, summary=_NEDELEC_SUMMARY, description=_H_3D_DESCRIPTION, centre_note=_CENTRE_NOTE,
    mirror_reason=_MIRROR_REASON, centred_on_mirrors=_external_field, validate=_h_3d_issues,
    memory_estimate=_h_3d_memory)
