"""Surface mode shapes of the tetrahedra solid (feature mode_shapes, result kind 'mode_shapes'): the boundary
triangles of the solid window elements at the displacement's Lagrange resolution and the complex nodal displacement of
every resonance of the last eigenfrequency solve on them, with the Bloch wavenumbers and periods of the cell; per the
feature's `fields` also the complex modal stress (and strain) at those nodes, the basis the mode player derives its
quantities from (components, von Mises, principal stresses, energy densities). Host numpy."""
# Surface = the faces with exactly one solid window element (fem.mesh3d.interface_faces of solid_elements & window:
# solid / void interfaces, the outer box faces of solid elements, the window side of a PML shell). Nodes = the scalar
# full-numbering Lagrange dofs of those faces (P2: the three vertices and the three edge dofs n_points + edge; P1:
# vertices only), renumbered compactly in ascending dof order; positions = vertices / edge midpoints (affine elements:
# straight-sided). P2 splits each face 1 -> 4 at its edge midpoints, so the quadratic displacement is drawn at its own
# resolution; every triangle is counter-clockwise seen from outside the solid (normal out of the solid element).
# Displacement = rows of the resonance's (n_dofs, 3) block (a piezoelectric potential dropped), the solver's
# normalisation kept (peak node |u| = 1 m, its largest component real positive): no interpolation, no copy of the
# volume vectors. The surface is cached on the feature's ModeShapes per (dof map, solid set). Stress / strain = the
# solver's nodal averages at the surface dofs (SolidMechanicsFEMPhysics3D.mode_surface_tensors); complex like the
# displacement (a Bloch mode's stress has its own phase). The faces of elements at an outline between two bodies get
# nodes of their own with the values of that element (as the numbers of the GUI fields), else both sides would mix there.
from dataclasses import dataclass

import numpy as np

from ...fem.mesh3d import interface_faces

MODE_SHAPES_KIND = 'mode_shapes'
# fem.dofs.bloch_master_map: each hi-side dof is its lo-side partner times exp(-j k L) per crossed period
PHASE_CONVENTION = 'u(x + L) = u(x) exp(-j k L), time exp(+j omega t)'
_COMPONENTS = 3   # interleaved displacement dofs 3 d + component
# feature setting 'fields': what each resonance keeps besides the displacement
FIELDS_CHOICES = ('displacement', 'stress', 'stress_strain')
DEFAULT_FIELDS = 'stress'
TENSOR_COMPONENTS = ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')   # column order of stress_* / strain_* (tensor shear strain)


@dataclass(frozen=True, eq=False)
class SolidSurface:
    """Display surface of the solid: scalar dof per node, node positions and the (split) triangles."""
    dofs: np.ndarray        # int64 (n,) full-numbering scalar Lagrange dof of each node (ascending where shared)
    elements: np.ndarray    # int64 (n,) the element whose own values a node takes (at an outline), -1: shared node
    nodes: np.ndarray       # float64 (n, 3) [m]
    triangles: np.ndarray   # int32 (m, 3) indices into nodes, counter-clockwise seen from outside the solid


def solid_surface(dofs, solid, own=None) -> SolidSurface:
    """SolidSurface of a Lagrange P1 / P2 DofMap3D over the elements where solid (bool per element) is set; own (int64
    (k,)): the elements whose faces get their own nodes. ValueError when no face bounds a solid element."""
    mesh = dofs.mesh
    solid = np.asarray(solid, dtype=bool)
    faces = interface_faces(mesh, solid)
    if faces.size == 0:
        raise ValueError('mode shapes: the solid has no surface (no element with stiffness in the window)')
    local = dofs.face_local_dofs(faces)   # (k, 3 | 6): nodes a < b < c, then (P2) edges ab, ac, bc
    elements = mesh.face_elements[faces].astype(np.int64)
    owner = np.where(solid[elements[:, 0]], elements[:, 0], elements[:, 1])   # the face's one solid element
    corners = mesh.points[local[:, :3]]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outward = corners.mean(axis=1) - mesh.centroids(owner)
    flip = np.einsum('ij,ij->i', normal, outward) < 0.0   # (a, c, b) is counter-clockwise from outside
    local = local.astype(np.int64)
    if own is not None and len(own):   # node id: the dof, of an own node n_dofs (1 + its element's row) more
        row = np.full(mesh.n_elements, -1, dtype=np.int64)
        row[own] = np.arange(len(own))
        local += dofs.n_dofs * (1 + row[owner])[:, None]
    first = local[:, 0]
    second, third = np.where(flip, local[:, 2], local[:, 1]), np.where(flip, local[:, 1], local[:, 2])
    if dofs.order == 1:
        triangles = np.stack([first, second, third], axis=1)
    else:
        ab, ac, bc = local[:, 3], local[:, 4], local[:, 5]
        mid_12, mid_23, mid_31 = np.where(flip, ac, ab), bc, np.where(flip, ab, ac)
        triangles = np.concatenate([np.stack(corner, axis=1) for corner in (
            (first, mid_12, mid_31), (mid_12, second, mid_23), (mid_31, mid_23, third), (mid_12, mid_23, mid_31))])
    used, inverse = np.unique(triangles.ravel(), return_inverse=True)
    owned, used = used // dofs.n_dofs, used % dofs.n_dofs
    vertex = used < mesh.n_points
    nodes = np.empty((used.size, 3))
    nodes[vertex] = mesh.points[used[vertex]]
    edge_ids = used[~vertex] - mesh.n_points
    if getattr(dofs, 'isoparametric', False):   # curved elements: the edge nodes lie on the curved surface
        nodes[~vertex] = mesh.edge_midpoints[edge_ids]
    else:
        nodes[~vertex] = mesh.points[mesh.edges[edge_ids]].mean(axis=1)
    node_elements = np.full(used.size, -1, dtype=np.int64)
    if owned.any():
        node_elements[owned > 0] = np.asarray(own)[owned[owned > 0] - 1]
    return SolidSurface(dofs=used.astype(np.int64), elements=node_elements, nodes=nodes,
                        triangles=np.asarray(inverse).reshape(-1, 3).astype(np.int32))


class ModeShapes:
    """Runtime object of a mode_shapes feature: its `fields` setting and the SolidSurface of the last (dof map, solid
    set, elements at outlines), rebuilt when one changes."""

    def __init__(self, fields=DEFAULT_FIELDS):
        if fields not in FIELDS_CHOICES:
            raise ValueError(f"mode_shapes fields must be one of {', '.join(FIELDS_CHOICES)}, got {fields!r}")
        self.fields = fields
        self._key = None
        self._surface = None

    def surface(self, dofs, solid, own) -> SolidSurface:
        solid = np.asarray(solid, dtype=bool)
        if (self._key is None or self._key[0] is not dofs or not np.array_equal(self._key[1], solid)
                or not np.array_equal(self._key[2], own)):
            self._surface = solid_surface(dofs, solid, own)
            self._key = (dofs, solid.copy(), own)
        return self._surface


def mode_shapes_result(solver, shapes) -> dict:
    """'mode_shapes' result (schema.RESULT_KIND_DOCS) of the last eigenfrequency solve of a SolidMechanicsFEMPhysics3D
    on the surface of its solid window elements; ValueError before such a solve."""
    solve = solver.eigen_solve
    if solve is None:
        raise ValueError('not solved yet: mode shapes need an eigenfrequency (or optomechanics) study')
    system = solver.system
    mesh = solver.domain.mesh
    surface = shapes.surface(system.full, solver.solid_elements & np.asarray(mesh.window_elements(), dtype=bool),
                             solver.surface_outlines())
    resonances = list(solve.resonances)
    n_vector = _COMPONENTS * system.n_dofs
    real = np.zeros((len(resonances), surface.dofs.size, _COMPONENTS), dtype=np.float32)
    imaginary = np.zeros_like(real)
    for index, resonance in enumerate(resonances):
        block = np.asarray(resonance.displacement)[:n_vector].reshape(-1, _COMPONENTS)[surface.dofs]
        real[index] = block.real
        if np.iscomplexobj(block):
            imaginary[index] = block.imag
    bloch = system.bloch
    periodic = (False,) * 3 if bloch is None else bloch.periodic
    wavenumbers = (0.0,) * 3 if bloch is None else bloch.wavenumbers
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    result = {'kind': MODE_SHAPES_KIND, 'nodes': surface.nodes.copy(), 'triangles': surface.triangles.copy(),
              'resonance_number': np.arange(1, len(resonances) + 1, dtype=np.int32),
              'frequency': np.array([resonance.frequency for resonance in resonances], dtype=np.float64),
              'q_factor': np.array([resonance.q_factor if resonance.frequency_imag else np.nan
                                    for resonance in resonances], dtype=np.float64),
              'displacement_re': real, 'displacement_im': imaginary,
              'bloch_k': np.array(wavenumbers, dtype=np.float64), 'periodic': np.array(periodic, dtype=np.int8),
              'period': bounds[3:] - bounds[:3], 'window': np.array(mesh.window, dtype=np.float64),
              'phase_convention': PHASE_CONVENTION, 'unit': 'm',
              'periodic_shift': 0.0 if bloch is None else float(bloch.shift),
              'density': solver.mode_surface_density(surface)}
    if shapes.fields == 'displacement':
        return result
    tensors = solver.mode_surface_tensors(surface, strain=shapes.fields == 'stress_strain')
    for name, values in tensors.items():
        result[f'{name}_re'] = values.real.astype(np.float32)
        result[f'{name}_im'] = values.imag.astype(np.float32)
    potential = solver.mode_surface_potential(surface.dofs)
    if potential is not None:
        result['potential_re'] = potential.real.astype(np.float32)
        result['potential_im'] = potential.imag.astype(np.float32)
    return result
