"""NedelecMagnetics3D: the shared space and helpers of the tetrahedron vector-potential solvers (Nedelec first kind
degree 1 / 2 on the window elements): dof maps and outer faces, face kinds, the gauge-consistent coil load int T .
curl W, coil resistance and current density, conductivities, constraints, probes and the P0 display map. Subclasses
set type_label, material_schema, value_dtype (float64 time domain, complex128 harmonic), probe_components and keep
self._element_values (name -> host per-element values) and self._host_dirty. Used by magnetic_fields_transient_3d;
magnetic_fields_ac_3d (solver_ac_fem3d) still holds its own copies of the same code (to be switched to this base)."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import FACES_3D
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver
from ...fem.assembly3d import rule_values_3d
from ...fem.dofs3d import lagrange_dofs_3d, nedelec_degree_prolongation, nedelec_dofs_3d
from ...fem.elements3d import nedelec_basis_3d, piola_curls_3d, tetrahedron_geometry
from ...fem.fixed_pattern import scatter_add
from ...fem.mesh3d import window_faces
from ...fem.nedelec_faces3d import assemble_tangential_load, region_faces
from ...fem.quadrature3d import tetrahedron_rule

ORDERS = {'quadratic': 2, 'linear': 1}   # setting discretization -> Nedelec degree
POST_CHUNK = 20_000        # elements per post-processing / load block (bounds the (m, q, n, 3) rule temporaries)
FACE_KINDS = ('insulation', 'perfect_magnetic_conductor', 'magnetic_field')
AXES = 'xyz'
PERMEABILITY_NAMES = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
CONDUCTIVITY_NAMES = ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')


class NedelecMagnetics3D(PhysicsSolver):
    """Base of the Nedelec vector-potential solvers on a fem.domain3d.TetrahedronDomain (affine elements only)."""

    name = 'magnetic'
    type_label = ''
    material_schema = {}
    value_dtype = np.float64
    probe_components = ()

    def _prepare_space(self, domain, order) -> None:
        """Register the material arrays, build the dof maps (order: Nedelec degree), window elements and outer faces;
        clear coils, probes and face kinds (all insulation)."""
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        if mesh.edge_midpoints is not None and mesh.curved_elements().any():
            raise NotImplementedError(f'{self.type_label}: curved (second-order geometry) tetrahedra are not supported '
                                      '(the coil load and post-processing use the affine map): mesh with straight '
                                      'elements')
        self.order = int(order)
        self.window = mesh.window_elements()
        self.elements = np.flatnonzero(self.window)
        if self.elements.size == 0:
            raise ValueError(f'{self.type_label}: the mesh has no window element')
        self.dofs = nedelec_dofs_3d(mesh, self.order)
        self.edge_map = self.dofs if self.order == 1 else nedelec_dofs_3d(mesh, 1)
        self._prolongation = None if self.order == 1 else nedelec_degree_prolongation(self.dofs)
        self.element_map = lagrange_dofs_3d(mesh, 0)
        self.outer_faces = np.unique(np.concatenate([window_faces(mesh, face) for face in FACES_3D]))
        self._face_kind = np.zeros(self.outer_faces.size, dtype=np.int8)   # FACE_KINDS index, 0 insulation
        x0, y0, z0, x1, y1, z1 = (float(value) for value in mesh.window)
        self._centre = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
        self._diagonal = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
        self.coils = []
        self.probes = []             # (FieldProbe, element, reference)

    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    def _face_positions(self, faces, kind) -> np.ndarray:
        """Positions in outer_faces of mesh faces for a `kind` condition; ValueError for an unknown kind, an empty
        selection or a face that is no outer window face."""
        if kind not in FACE_KINDS:
            raise ValueError(f'{self.type_label}: face kind must be one of {FACE_KINDS}, got {kind!r}')
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        if faces.size == 0:
            raise ValueError(f'{self._label()}: a {kind} condition selects no mesh face')
        positions = np.minimum(np.searchsorted(self.outer_faces, faces), self.outer_faces.size - 1)
        if not np.array_equal(self.outer_faces[positions], faces):
            raise ValueError(f'{self._label()}: {kind} conditions apply to outer window faces only '
                             f'({int((self.outer_faces[positions] != faces).sum())} selected faces are not)')
        return positions

    def add_probe_at(self, point, component='B_abs') -> FieldProbe:
        """A probe of `component` (probe_components) at (x, y, z) [m] in a window element, sampled when step
        records."""
        if component not in self.probe_components:
            raise ValueError(f'{self.type_label} probe component must be one of {self.probe_components}, got '
                             f'{component!r}')
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        if elements[0] < 0 or not self.window[elements[0]]:
            raise ValueError(f'magnetic probe at {tuple(float(value) for value in point)} m lies outside the window '
                             'elements')
        probe = FieldProbe(int(elements[0]), 0, component)
        self.probes.append((probe, int(elements[0]), np.array(reference[0])))
        return probe

    def lagrange_field(self, component) -> tuple:
        """(P0 DofMap3D, host per-element values) of a renderer component."""
        if component in self._element_values:
            return self.element_map, self._element_values[component]
        if component in self.material_schema:
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)), dtype=np.float64)
        raise KeyError(f"{self.type_label} '{self.name}' has no field '{component}'")

    def _host_material(self, name):
        return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64)

    def _permeabilities(self):
        """(n_elements, 3) mu_dc per axis, checked finite and > 0 on the window, 1 off it."""
        mu = np.stack([self._host_material(name) for name in PERMEABILITY_NAMES], axis=1)
        if not (np.isfinite(mu[self.window]).all() and (mu[self.window] > 0.0).all()):
            raise ValueError(f'{self._label()}: mu_dc_xx / _yy / _zz must be finite and > 0 in every window element')
        return np.where(self.window[:, None], mu, 1.0)

    def _conductivities(self):
        """(n_elements, 3) sigma_dc per axis, checked finite and >= 0 on the window, 0 off it."""
        sigma = np.stack([self._host_material(name) for name in CONDUCTIVITY_NAMES], axis=1)
        if not (np.isfinite(sigma[self.window]).all() and (sigma[self.window] >= 0.0).all()):
            raise ValueError(f'{self._label()}: sigma_dc must be finite and >= 0 in every window element')
        return np.where(self.window[:, None], sigma, 0.0)

    def _to_solve_map(self, edge_values):
        """Nedelec-1 coefficients (n_edges,) on the solve's map (exact prolongation for degree 2)."""
        return edge_values if self._prolongation is None else self._prolongation @ edge_values

    def _curl_load(self, edge_values):
        """(n_dofs,) int T . curl W_i dV over the window elements (T: Nedelec-1 coefficients), the gauge-consistent
        coil load (orthogonal to every gradient); exact for affine elements (rule degree 2 x degree)."""
        mesh = self.domain.mesh
        dofs = self.dofs
        touched = np.zeros(mesh.n_edges, dtype=bool)
        touched[np.flatnonzero(edge_values)] = True
        support = self.elements[touched[mesh.element_edges[self.elements]].any(axis=1)]
        load = np.zeros(dofs.n_dofs)
        degree = 2 * self.order
        _, reference_curls = nedelec_basis_3d(self.order, tetrahedron_rule(degree).points)
        for start in range(0, support.size, POST_CHUNK):
            chunk = support[start:start + POST_CHUNK]
            field, _, weights = rule_values_3d(self.edge_map, edge_values, chunk, degree)
            curls = piola_curls_3d(reference_curls, tetrahedron_geometry(mesh, chunk))
            scatter_add(load, dofs.element_dofs[chunk], np.einsum('mqnc,mqc,mq->mn', curls, field, weights))
        return load

    def _coil_resistance(self, coil, sigma):
        """R_dc [Ohm] = int sum_c J_c^2 / (fill sigma_c) per ampere^2 over the winding elements conducting on every
        axis (0 elsewhere: an ideal winding)."""
        elements = np.flatnonzero(coil.winding)
        total = 0.0
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            _, curls, weights = rule_values_3d(self.edge_map, coil.per_ampere, chunk, 1)
            conducting = (sigma[chunk] > 0.0).all(axis=1)
            safe = np.where(sigma[chunk] > 0.0, sigma[chunk], 1.0)
            density = np.einsum('mc,mc->m', curls[:, 0, :] ** 2, 1.0 / safe) * weights[:, 0]
            total += float(density[conducting].sum())
        return total / coil.fill_factor

    def _held_dofs(self) -> np.ndarray:
        """Sorted dofs held by the constraints: the insulation faces' tangential dofs and every dof no window element
        touches."""
        dofs = self.dofs
        held = dofs.face_dofs(self.outer_faces[self._face_kind == 0])
        fixed_mask = np.ones(dofs.n_dofs, dtype=bool)
        fixed_mask[dofs.element_dofs[self.elements].ravel()] = False
        fixed_mask[held] = True
        return np.flatnonzero(fixed_mask)

    def _field_face_load(self, rows, field):
        """(n_dofs,) -int W . (n x H) dS of a uniform applied H (3,) over the outer faces at positions `rows`, in the
        dtype of field."""
        field = np.asarray(field).reshape(3)
        faces = region_faces(self.domain.mesh, self.window, self.outer_faces[rows])
        return assemble_tangential_load(faces, self.dofs, lambda points, _faces, value=field: np.broadcast_to(
            value, points.shape).astype(value.dtype), kind='cross')

    def _coil_density(self):
        """(n_elements, 3) coil current density in value_dtype (constant per element: curl of the Nedelec-1 T) of
        every coil's solved_current."""
        density = np.zeros((self.window.size, 3), dtype=self.value_dtype)
        for coil in self.coils:
            current = coil.solved_current
            if current == 0:
                continue
            elements = np.flatnonzero(coil.winding)
            for start in range(0, elements.size, POST_CHUNK):
                chunk = elements[start:start + POST_CHUNK]
                _, curls, _ = rule_values_3d(self.edge_map, coil.per_ampere, chunk, 1)
                density[chunk] += current * curls[:, 0, :]
        return density
