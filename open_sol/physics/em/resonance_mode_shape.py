"""The field of an optical resonance as a shape that is recognised again after a parameter changed (solver_hooks
ModeShapeSolver of the EM solvers): (points (n, d) [m], values (n, c), weights (n,)). Host numpy."""
# values = sqrt(|eps_c|) E_c (H_z light: H_z), weights = the volume of each point inside the window, 0 in the absorbing
# layers: sum(weights a* b) is the energy product, in which different resonances of high Q are nearly orthogonal. The
# points are those of the solve (cell centres, nodes, quadrature points), so on an unchanged mesh nothing is sampled.

import numpy as np

from ...core.backend import to_host

_DEGREE = 2   # triangle quadrature (3 points per element): the shapes are compared, not integrated


def _points(axes) -> np.ndarray:
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, len(axes))


def _energy_values(components, permittivities) -> np.ndarray:
    """(n, 3) sqrt(|eps_c|) E_c of three components and their permittivities (arrays of one shape)."""
    return np.stack([(np.sqrt(np.abs(eps)) * field).ravel() for field, eps in zip(components, permittivities)], axis=1)


def _in_window(domain, shape) -> np.ndarray:
    inside = np.zeros(shape, dtype=np.float64)
    inside[domain.physical_window()] = 1.0
    return inside


# ---- rectangular cells ----
def scalar_grid_shape(domain, mass, cell_areas, resonance) -> tuple:
    """Of em_fdfd_ez / _hz: mass (n,) eps (hz: mu) of the cells, 0 where the field is held; polar grids in (r, phi)."""
    field = np.asarray(to_host(resonance.field), dtype=np.complex128)
    return (_points(domain.cell_centers()), (np.sqrt(np.abs(mass)) * field.ravel())[:, None],
            (cell_areas * _in_window(domain, field.shape)).ravel())


def bor_grid_shape(assembly, resonance) -> tuple:
    """Of a BORResonance (body_of_revolution.BORAssembly)."""
    yee = assembly.e_fields(resonance.azimuthal_order, resonance.field)
    components = (0.5 * (yee['er'][:-1] + yee['er'][1:]), yee['ephi'], 0.5 * (yee['ez'][:, :-1] + yee['ez'][:, 1:]))
    r_axis, z_axis = assembly.r_axis, assembly.z_axis
    inside = np.outer(r_axis.window_centres, z_axis.window_centres) & ~assembly.pec
    heights = np.cumsum(assembly.dz_cells) - 0.5 * assembly.dz_cells
    return (_points((r_axis.real_centres, heights)),
            _energy_values(components, [assembly.cell_eps[name] for name in ('r', 'phi', 'z')]),
            (np.outer(r_axis.real_centres * assembly.dr_cells, assembly.dz_cells) * inside).ravel())


def conical_grid_shape(domain, system, materials, cell_widths, resonance) -> tuple:
    """Of a ConicalResonance (conical.ConicalSystem and its CrossSectionMaterials)."""
    from .conical import centre_phasors
    phasors, _ = centre_phasors(system, resonance.fields)
    return (_points(domain.cell_centers()),
            _energy_values([phasors[name] for name in ('ex', 'ey', 'ez')],
                           [materials.eps_xx, materials.eps_yy, materials.eps_zz]),
            (np.outer(*cell_widths) * _in_window(domain, system.shape)).ravel())


def yee_grid_shape(domain, system, cell_eps, resonance) -> tuple:
    """Of em_fdfd_3d on the Yee grid: the cell means of its face fields, cell_eps (3, nx, ny, nz)."""
    shape = cell_eps.shape[1:]
    e_faces = np.asarray(system.live.prolongation @ resonance.field, dtype=np.complex128).reshape((3,) + shape)
    # each cell owns its hi face; the lo one belongs to the neighbour before it (the outermost cells: a wall or, on
    # a periodic axis, the image, whose phase is not needed for a comparison: the hi face alone)
    components = []
    for axis, faces in enumerate(e_faces):
        centred = faces.copy()
        later, before = [slice(None)] * 3, [slice(None)] * 3
        later[axis], before[axis] = slice(1, None), slice(None, -1)
        centred[tuple(later)] = 0.5 * (faces[tuple(later)] + faces[tuple(before)])
        components.append(centred)
    widths = domain.cell_widths()
    volumes = np.asarray(widths[0])[:, None, None] * np.asarray(widths[1])[:, None] * np.asarray(widths[2])
    return (_points(domain.cell_centers()), _energy_values(components, cell_eps),
            (volumes * _in_window(domain, shape)).ravel())


# ---- triangles (tetrahedra: em3d.fem_solver3d) ----
def scalar_triangle_shape(system, resonance) -> tuple:
    """Of em_fdfd_ez / _hz on triangles (fem_fdfd.FEMFDFDSystem): the unknowns, the diagonal of the mass as weights."""
    layout = system.layout
    return (layout.dofs.dof_points()[layout.free], np.asarray(resonance.field)[:, None],
            np.abs(system.mass.diagonal()) * layout.in_window)


def bor_triangle_shape(assembly, resonance) -> tuple:
    """Of a BORResonance on triangles (fem_bor.FEMBORAssembly)."""
    from ...fem.quadrature import triangle_rule
    from .fem_bor import electric_field_at, resonance_coefficients
    layout, order, rule = assembly.layout, int(resonance.azimuthal_order), triangle_rule(_DEGREE)
    mesh = layout.mesh
    elements = np.flatnonzero((np.asarray(mesh.pml_faces) == 0) & ~np.asarray(assembly.materials.pec, dtype=bool))
    field, points = electric_field_at(assembly, resonance_coefficients(layout, order, resonance.field), order, elements,
                                      np.broadcast_to(rule.points, (len(elements),) + rule.points.shape))
    eps = np.stack([assembly.materials.component(name)[elements] for name in ('r', 'phi', 'z')], axis=1)
    weights = np.abs(mesh.areas()[elements])[:, None] * rule.weights * (points[..., 0] - float(layout.axis_x))
    return (points.reshape(-1, 2), (np.sqrt(np.abs(eps))[:, None, :] * field).reshape(-1, 3), weights.ravel())


def conical_triangle_shape(system, resonance) -> tuple:
    """Of em_fdfd_conical on triangles (fem_conical.FEMConicalSystem)."""
    from .fem_conical import resonance_field
    layout, materials = system.layout, system.materials
    samples, elements = layout.samples, layout.nedelec.elements
    coefficients, n_tangential = resonance_field(system, resonance.field).coefficients, layout.nedelec.n_dofs
    tangential = np.einsum('mqnc,mn->mqc', samples.nedelec_vectors,
                           coefficients[:n_tangential][layout.nedelec.element_dofs])
    axial = np.einsum('qn,mn->mq', samples.lagrange_values, coefficients[n_tangential:][layout.lagrange.element_dofs])
    field = np.concatenate((tangential, axial[..., None]), axis=-1)
    eps = np.stack([getattr(materials, name)[elements] for name in ('eps_xx', 'eps_yy', 'eps_zz')], axis=1)
    return (samples.points.reshape(-1, 2), (np.sqrt(np.abs(eps))[:, None, :] * field).reshape(-1, 3),
            (samples.weights * samples.in_window[:, None]).ravel())
