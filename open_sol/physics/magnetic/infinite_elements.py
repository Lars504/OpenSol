"""The 'infinite_elements' feature of the magnetic types on element meshes (magnetostatics and magnetic_fields_ac on
triangles, magnetostatics_3d on tetrahedra): its FeatureTypes (2D, 3D) over the shared factory of
model.definition_infinite (Params, apply, shared validation) with the magnetic texts, the external-field centring rule
and the memory estimate; the map itself is fem.infinite_elements, the solvers apply it in their assembly (system_fem /
solver_ac_fem curl blocks, solver_fem3d stiffness). Imports no cupy at module level."""
from functools import partial

from ...core.memory_estimate import BOOL_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...model.definition_infinite import (INFINITE_ELEMENTS_FEATURE, has_infinite_elements,
                                          infinite_elements_feature_type)

__all__ = ('INFINITE_ELEMENTS_2D', 'INFINITE_ELEMENTS_3D', 'INFINITE_ELEMENTS_FEATURE', 'has_infinite_elements')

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
    'sphere about the centre (checked at build). Elements beyond the outer surface (the corners of a ring inscribed in '
    'the window) are held at the far-field value 0. Weak forms: the mapped Jacobian F enters the element assembly '
    "(2D: B' = F B / det F, dV' = det F dV, axisymmetric the A / r term at the mapped radius; 3D: mu det F F^-1 F^-T) at "
    'a rule 2 degrees higher; the layer must be air (mu_dc = 1, no remanence, saturation, current, conductor, ideal '
    'iron or held potential there: build error). With external_field the field is applied at infinity: the unknown is '
    'the total potential in the modelled region and the reduced one (total minus the applied A = B_x (y - c_y) - B_y '
    '(x - c_x) / axisymmetric B_y r / 2 / 3D phi_m = -B . (x - c) / mu0, c = the centre) in the layer, coupled by a '
    'load on the dofs next to the inner surface; a magnetic insulation face the layer does not reach then holds the '
    'total applied potential, and a symmetry face (2D) or insulation face (3D) the layer does not reach must be crossed '
    'normally / passed tangentially by the applied field (build error; with this feature external_field may be combined '
    'with mirror planes). Totals: energy and losses include the layer (the exterior energy; with external_field the '
    'energy of the scattered field there). Element fields (B, H, w_mag) read 0 in the layer; plots there show the field '
    'in the stretched coordinates, and probes / derived values placed in the layer read those, not the physical field. '
    'Not on tensor meshes; one per physics; no time-dependent conductors in the layer.')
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
    load (float64 per element as a dof bound); the layer's higher-degree quadrature is not booked (a thin shell)."""
    elements = int(getattr(mesh, 'n_elements', 0))
    return MemoryEstimate.from_items(host_items=(
        ('infinite-element masks (host bool)', 3 * BOOL_BYTES * elements),
        ('infinite-element background lift and load (float64)', 2 * FLOAT64_BYTES * elements)))


_magnetic_feature_type = partial(infinite_elements_feature_type, summary=_SUMMARY, description=_DESCRIPTION,
                                 centre_note=_CENTRE_NOTE, mirror_reason=_MIRROR_REASON,
                                 centred_on_mirrors=_external_field, memory_estimate=_memory)
INFINITE_ELEMENTS_2D = _magnetic_feature_type(three_d=False)
INFINITE_ELEMENTS_3D = _magnetic_feature_type(three_d=True)
