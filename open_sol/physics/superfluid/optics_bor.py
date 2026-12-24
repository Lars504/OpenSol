"""Surface samples of an axisymmetric (em_fdfd_bor) resonance on the film-bearing edges of its triangle mesh, for the
superfluid film optics (host numpy)."""
# r = x - axis_x, z = y; the energy, the frequencies and the choice of the open-cavity form are those of the g0 tables
# (mechanics.optomechanics_fem.bor_optical_samples), so a film and a vibration of the same body are normalised alike.
# The field comes from the element outside the solid only (optics.py header), so the solid may be a perfect conductor.
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...fem.indicators import edge_sides
from ..mechanics.optomechanics_fem import INTERFACE_DEGREE, bor_optical_samples, element_rule
from .optics import SurfaceOpticalSamples, ambient_permittivity, film_facets, is_ambient


def bor_surface_samples(optical, number, film, solid_elements, eps_helium, eps_ambient, mirror_factor,
                        optical_normalisation, degree) -> SurfaceOpticalSamples:
    """SurfaceOpticalSamples of resonance `number` of a solved em_fdfd_bor physics on triangles; arguments as
    optics.surface_optical_samples (the entry to call: it checks them); degree + 2 is integrated on quadratic edges."""
    from ..em.fem_bor import electric_field_at, resonance_coefficients
    overlap = bor_optical_samples(optical, number, optical_normalisation).overlap
    resonance = optical.eigen_solve.resonances[number - 1]
    order = int(resonance.azimuthal_order)
    assembly = optical.assembly
    layout, materials = assembly.layout, assembly.materials
    mesh = layout.mesh
    usable = (np.asarray(mesh.pml_faces) == 0) & ~np.asarray(materials.pec, dtype=bool)
    edges, outside = film_facets(mesh.edge_elements, film, solid_elements, usable, 'edge')
    element_eps = np.stack([materials.component(name)[outside] for name in ('r', 'phi', 'z')], axis=-1)
    ambient = ambient_permittivity(element_eps, eps_ambient)

    inside = np.zeros(mesh.n_elements, dtype=bool)
    inside[outside] = True   # never a solid element, so side 0 of every edge is its ambient element
    sides = edge_sides(mesh, edges, inside, layout.nedelec.geometry_order,
                       INTERFACE_DEGREE if degree is None else degree)
    coefficients = resonance_coefficients(layout, order, resonance.field)
    field = electric_field_at(assembly, coefficients, order, outside, sides.reference_points(0))[0]   # E_r, E_phi, E_z
    normals = -sides.normals   # edge_sides: out of side 0
    normal_r, normal_z = normals[..., 0], normals[..., 1]
    radius = sides.points[..., 0] - float(layout.axis_x)
    opened = overlap.open
    return SurfaceOpticalSamples(
        mesh=mesh, mesh_kind=TRIANGLE_MESH, facets=edges, elements=outside, reference=sides.t, points=sides.points,
        normals=normals, weights=2.0 * math.pi * radius * sides.weights,
        tangential=np.stack([normal_r * field[..., 2] - normal_z * field[..., 0], field[..., 1]], axis=-1),
        normal=normal_r * element_eps[:, None, 0] * field[..., 0] + normal_z * element_eps[:, None, 2] * field[..., 2],
        eps_helium=eps_helium, eps_ambient=ambient, omega=overlap.omega, energy=overlap.energy,
        q_factor=overlap.q_factor, azimuthal_order=order, radius=radius, mirror_factor=mirror_factor,
        open_omega=None if opened is None else opened.omega, open_energy=None if opened is None else opened.energy,
        open_reason=overlap.open_reason)


def bor_field_squares(optical, number, elements) -> tuple:
    """(int |E|^2 dV over each element [V^2 m] (full ring), diagonal eps (k, 3)) of resonance `number` of a solved
    em_fdfd_bor physics on mesh elements (int indices)."""
    from ..em.fem_bor import electric_field_at, resonance_coefficients
    assembly, resonance = optical.assembly, optical.eigen_solve.resonances[number - 1]
    order, layout = int(resonance.azimuthal_order), assembly.layout
    reference, points, weights = element_rule(layout.mesh, elements, geometry_order=layout.nedelec.geometry_order)
    field = electric_field_at(assembly, resonance_coefficients(layout, order, resonance.field), order, elements, reference)[0]
    weights = 2.0 * math.pi * (points[..., 0] - float(layout.axis_x)) * weights
    eps = np.stack([assembly.materials.component(name)[elements] for name in ('r', 'phi', 'z')], axis=-1)
    return (weights * (np.abs(field) ** 2).sum(axis=-1)).sum(axis=1), np.asarray(eps, dtype=np.complex128)


def bor_point_fields(optical, number, points, eps_ambient) -> tuple:
    """optics.fields_at on triangles: points (p, 2) of the drawing plane."""
    from ...fem.sampling import locator
    from ..em.fem_bor import electric_field_at, resonance_coefficients
    assembly, resonance = optical.assembly, optical.eigen_solve.resonances[number - 1]
    order, layout = int(resonance.azimuthal_order), assembly.layout
    found = locator(layout.mesh, layout.nedelec.geometry_order).locate(points)
    materials, elements = assembly.materials, np.maximum(found.element, 0)
    eps = np.stack([materials.component(name)[elements] for name in ('r', 'phi', 'z')], axis=-1)
    seen = ((found.element >= 0) & (np.asarray(layout.mesh.pml_faces) == 0)[elements]
            & ~np.asarray(materials.pec, dtype=bool)[elements] & is_ambient(eps, eps_ambient))
    field = np.zeros((len(elements), 3), dtype=np.complex128)
    if seen.any():
        field[seen] = electric_field_at(assembly, resonance_coefficients(layout, order, resonance.field), order,
                                        elements[seen], found.reference[seen][:, None])[0][:, 0]
    return field, seen
