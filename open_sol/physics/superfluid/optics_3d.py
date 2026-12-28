"""Surface samples of an em_fdfd_3d resonance on the film-bearing faces of its tetrahedron mesh, for the superfluid film
optics (host numpy)."""
# Energy, frequencies and the choice of the open-cavity form are those of the g0 tables (mechanics.optomechanics_3d.
# nedelec_overlap; its volume samples are not wanted: the solid's box is put outside the mesh). The field comes from the
# element outside the solid only (optics.py header), at the face's own barycentric points, so curved faces need no point
# location.
import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ..mechanics.optomechanics_3d import INTERFACE_DEGREE, VOLUME_DEGREE, _element_samples, nedelec_overlap
from .optics import SurfaceOpticalSamples, ambient_permittivity, film_facets, is_ambient

MAX_FACE_DEGREE = 6        # highest rule of fem.quadrature3d.triangle_face_rule (it caps silently)
_CHUNK_POINTS = 1 << 16    # points per Nedelec evaluation block


def tetrahedra_surface_samples(optical, number, film, solid_elements, eps_helium, eps_ambient, mirror_factor,
                               optical_normalisation, degree) -> SurfaceOpticalSamples:
    """SurfaceOpticalSamples of resonance `number` of a solved em_fdfd_3d physics on tetrahedra; arguments as
    optics.surface_optical_samples (the entry to call: it checks them)."""
    from ...fem.elements3d import LOCAL_FACES, REFERENCE_VERTICES_3D
    from ...fem.nedelec_faces3d import face_set
    from ...fem.quadrature3d import triangle_face_rule
    from ...fem.sampling3d import nedelec_at_reference
    degree = INTERFACE_DEGREE if degree is None else int(degree)
    if not 1 <= degree <= MAX_FACE_DEGREE:
        raise ValueError(f'superfluid film: the face quadrature degree must be 1 to {MAX_FACE_DEGREE}, got {degree}')
    fem = optical.fem
    mesh = fem.mesh
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    beyond = 2.0 * bounds[3:] - bounds[:3]
    overlap = nedelec_overlap(optical, number, (beyond, beyond), optical_normalisation)
    element_eps, _, pec = fem.element_materials(fem.omega)
    usable = np.asarray(mesh.window_elements(), dtype=bool) & ~np.asarray(pec, dtype=bool)
    chosen, outside = film_facets(mesh.face_elements, film, solid_elements, usable, 'face')
    element_eps = np.asarray(element_eps, dtype=np.complex128)[outside]
    ambient = ambient_permittivity(element_eps, eps_ambient)

    faces = face_set(mesh, chosen, outside)
    points, weights = faces.rule_points(degree)
    normals = -faces.point_normals(degree)   # face_set: out of the owner, here the ambient element
    barycentric, _ = triangle_face_rule(degree)
    reference = np.einsum('qi,kic->kqc', barycentric, REFERENCE_VERTICES_3D[np.array(LOCAL_FACES)[faces.local_faces]])
    field = _field(fem, optical.eigen_solve.resonances[number - 1], outside, reference, nedelec_at_reference)
    along_normal = np.einsum('kqc,kqc->kq', normals, field)
    opened = overlap.open
    return SurfaceOpticalSamples(
        mesh=mesh, mesh_kind=TETRAHEDRON_MESH, facets=chosen, elements=outside, reference=barycentric, points=points,
        normals=normals, weights=weights, tangential=field - along_normal[..., None] * normals,
        normal=np.einsum('kqc,kc,kqc->kq', normals, element_eps, field), eps_helium=eps_helium, eps_ambient=ambient,
        omega=overlap.omega, energy=overlap.energy, q_factor=overlap.q_factor, mirror_factor=mirror_factor,
        open_omega=None if opened is None else opened.omega, open_energy=None if opened is None else opened.energy,
        open_reason=overlap.open_reason)


def tetrahedra_field_squares(optical, number, elements) -> tuple:
    """(int |E|^2 dV over each element [V^2 m], diagonal eps (k, 3)) of resonance `number` of a solved em_fdfd_3d physics on
    mesh elements (int indices)."""
    from ...fem.quadrature3d import tetrahedron_rule
    from ...fem.sampling3d import nedelec_at_reference
    fem, rule = optical.fem, tetrahedron_rule(VOLUME_DEGREE)
    _, weights = _element_samples(fem.mesh, elements, rule)
    reference = np.broadcast_to(rule.points, (len(elements),) + rule.points.shape)
    field = _field(fem, optical.eigen_solve.resonances[number - 1], elements, reference, nedelec_at_reference)
    return ((weights * (np.abs(field) ** 2).sum(axis=-1)).sum(axis=1),
            np.asarray(fem.element_materials(fem.omega)[0], dtype=np.complex128)[elements])


def tetrahedra_point_fields(optical, number, points, eps_ambient) -> tuple:
    """optics.fields_at on tetrahedra: points (p, 3)."""
    from ...fem.sampling3d import evaluate_nedelec_3d
    fem = optical.fem
    found, reference = fem.locate(points)
    element_eps, _, pec = fem.element_materials(fem.omega)
    elements = np.maximum(found, 0)
    seen = ((found >= 0) & np.asarray(fem.mesh.window_elements(), dtype=bool)[elements]
            & ~np.asarray(pec, dtype=bool)[elements] & is_ambient(np.asarray(element_eps)[elements], eps_ambient))
    field = np.zeros((len(elements), 3), dtype=np.complex128)
    if seen.any():
        field[seen] = _field(fem, optical.eigen_solve.resonances[number - 1], elements[seen], reference[seen][:, None],
                             evaluate_nedelec_3d)[:, 0]
    return field, seen


def resonance_coefficients(fem, resonance) -> np.ndarray:
    """Complex128 (n_dofs,) Nedelec coefficients of a resonance (its field: the free dofs), fixed dofs 0."""
    system = fem.system
    if system.prolongation is not None:
        return np.asarray(system.prolongation @ resonance.field, dtype=np.complex128)
    coefficients = np.zeros(fem.dofs.n_dofs, dtype=np.complex128)
    coefficients[system.free] = resonance.field
    return coefficients


def _field(fem, resonance, elements, reference, evaluate) -> np.ndarray:
    """Complex Cartesian E (k, q, 3) [V/m] of a resonance at reference points (k, q, 3) of the elements (k,)."""
    dofs, coefficients = fem.dofs, resonance_coefficients(fem, resonance)
    count = reference.shape[1]
    repeated, flat = np.repeat(elements, count), reference.reshape(-1, 3)
    field = np.empty((len(repeated), 3), dtype=np.complex128)
    for start in range(0, len(repeated), _CHUNK_POINTS):
        block = slice(start, start + _CHUNK_POINTS)
        field[block] = evaluate(dofs, coefficients, repeated[block], flat[block])[0]
    return field.reshape(reference.shape)
