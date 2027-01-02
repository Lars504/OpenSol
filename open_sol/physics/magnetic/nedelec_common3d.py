"""NedelecMagnetics3D: the shared space and helpers of the tetrahedron vector-potential solvers (Nedelec first kind
degree 1 / 2 on the window elements): dof maps and outer faces, face kinds, the gauge-consistent coil load int T . curl
W, coil resistance and current density, conductivities, constraints, probes and the P0 display map, the solid-conductor
terminal potentials (phi0 of two terminal faces) and the model mirror planes (MirrorTotals: face kinds on the planes,
coil and conductor image factors) and the infinite-element layer (set_infinite_elements: the mapped curl / mass
coefficients, the held outer surface, the layer's own matrices and the shared build refusals) and the surface terms
(SurfaceTerm3D: impedance boundaries and thin layers on outer faces and interior sheets; their geometry, refusals and
the one-time Nedelec dof split along interior sheets: _surface_parts, _split_sheets; each subclass turns the
SurfacePart3D face masses into its own operator) and the thin gaps on interior faces (thin_layers.ThinGap3D:
add_thin_gap, _gap_dofs; a real face stiffness each subclass adds to its curl part) and the BEM exterior's faces, image
planes and refusals (set_bem_exterior, _exterior_planes; edge_exterior3d's border rows come last in each subclass's
system) and the periodic / sector ties of
the edge and degree-2 face dofs (add_periodic_condition, _tie_classes; the reduction P by _periodic_split, P^T and P by
_restrict and _prolong). Subclasses set type_label,
material_schema, value_dtype (float64 time domain, complex128 harmonic), probe_components and keep self._element_values
(name -> host per-element values), self._host_dirty and self.conductors. Used by magnetic_fields_ac_3d (solver_ac_fem3d)
and magnetic_fields_transient_3d (solver_transient_fem3d)."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import FACES_3D, MU0
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver
from ...fem.assembly import pattern_sum
from ...fem.assembly3d import SplitCoefficient, assemble_nedelec_3d, nedelec_blocks_3d, rule_values_3d
from ...fem.dissection import element_mask, expect_order, solved_rows
from ...fem.dofs3d import lagrange_dofs_3d, nedelec_degree_prolongation, nedelec_dofs_3d
from ...fem.elements3d import nedelec_basis_3d, piola_curls_3d, tetrahedron_geometry
from ...fem.fixed_pattern import scatter_add
from ...fem.interface_layers import split_dof_map_3d, split_nedelec_interface
from ...fem.mesh import one_sided, side_members
from ...fem.mesh3d import window_faces
from ...fem.nedelec_faces3d import (assemble_tangential_load, face_local_dofs, face_set, region_faces,
                                    tangential_mass_blocks)
from ...fem.quadrature3d import tetrahedron_rule
from .displacement import permittivity_columns
from .edge_exterior3d import EdgeExterior3D
from .materials import PERMITTIVITY_3D_ARRAYS, check_vacuum_layer
from .mirror_totals import MirrorTotals, element_touched_faces
from .thin_layers import LAYER_BACKINGS, thin_gap_3d

ORDERS = {'quadratic': 2, 'linear': 1}   # setting discretization -> Nedelec degree
POST_CHUNK = 20_000        # elements per post-processing / load block (bounds the (m, q, n, 3) rule temporaries)
CONDUCTOR_CHUNK = 50_000   # conductor elements per sigma-mass assembly block (bounds the (m, n, n) block stacks)
LAYER_CHUNK = 5_000        # infinite-element layer elements per block of its own matrices (complex (m, n, n) stacks)
FACE_KINDS = ('insulation', 'perfect_magnetic_conductor', 'magnetic_field')
AXES = 'xyz'
PERMEABILITY_NAMES = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
CONDUCTIVITY_NAMES = ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')


@dataclass(frozen=True, eq=False)
class SurfaceTerm3D:
    """Runtime object of a surface term on the solved region: 'impedance' (Leontovich, a good conductor beyond the
    faces; excluded: host bool conductor elements left out of the solve, None) or 'thin_layer' (a sheet of thickness
    d: on outer faces one-sided with backing behind ('insulation' / 'symmetry'); on `interior` mesh faces between two
    window elements the two-port on the doubled tangential traces); faces: whole outer window faces (mesh faces,
    perfect_magnetic_conductor numerics underneath). magnetic_fields_ac_3d: the exact admittances at its frequency
    (thin_layers); magnetic_fields_transient_3d: the time-domain model of transient_surfaces, an impedance carrying
    its fit (surface_impedance_fit.AdmittanceFit of sqrt(s)) and kappa = sqrt(sigma / (mu0 mu_r))."""
    name: str
    kind: str
    faces: np.ndarray
    excluded: np.ndarray | None
    sigma: float
    mu_r: float
    thickness: float = 0.0
    backing: str = ''
    interior: np.ndarray | None = None
    fit: object = None
    kappa: float = math.nan


@dataclass(frozen=True, eq=False)
class SurfacePart3D:
    """One face set of a SurfaceTerm3D on the current (split) dof map: sides (one FaceSet; an interior sheet: the
    two, owned by face_elements[:, 0] / [:, 1], each its own side of the split map), local (face_local_dofs (k, m) per
    side), mass (k, m, m) the real tangential trace mass int W_t,i . W_t,j dS (face data only: alike from both sides),
    heated (k, 2) the elements taking half of each face's loss (the conductor's own element across an impedance
    conductor's surface, else the solved element beside an outer face, twice; both elements of an interior sheet
    face)."""
    term: SurfaceTerm3D
    sides: tuple
    local: tuple
    mass: np.ndarray
    heated: np.ndarray

    @property
    def interior(self) -> bool:
        return len(self.sides) == 2


class NedelecMagnetics3D(MirrorTotals, PhysicsSolver):
    """Base of the Nedelec vector-potential solvers on a fem.domain3d.TetrahedronDomain (affine elements only); every
    total of the subclasses counts the model mirror images (MirrorTotals: set_mirror_faces before the features)."""

    name = 'magnetic'
    type_label = ''
    material_schema = {}
    value_dtype = np.float64
    probe_components = ()
    periodic_layers = False   # periodic / sector ties beside an infinite-element layer (its stretch repeating)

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
        self._side_faces = {face: window_faces(mesh, face) for face in FACES_3D}   # mesh faces per window side
        self.outer_faces = np.unique(np.concatenate(list(self._side_faces.values())))
        self._face_kind = np.zeros(self.outer_faces.size, dtype=np.int8)   # FACE_KINDS index, 0 insulation
        x0, y0, z0, x1, y1, z1 = (float(value) for value in mesh.window)
        self._centre = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
        self._diagonal = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
        self.coils = []
        self.probes = []             # (FieldProbe, element, reference)
        # periodic / sector conditions (add_periodic_condition): mesh-edge pairs (destination, source, sign x
        # orientation; edges at either degree, no dof ids), the PeriodicConstraints on self.dofs (_tie_classes), the
        # positions in outer_faces of their faces; MirrorTotals' copy factor reset with them
        self._periodic_pairs = []
        self._periodic_conditions = []   # (PeriodicCondition, destination edges, source edges): the layer's check
        self._periodic = None
        self._reduction = None           # MasterSlaveReduction of the last build's free dofs (None without ties)
        self._periodic_positions = np.zeros(0, dtype=np.int64)
        self.periodic_faces, self.antiperiodic_faces = frozenset(), frozenset()
        self.sector_factor, self.sector_rotation = 1, False
        # infinite-element layer (set_infinite_elements): its map, outer-surface mesh faces and their held dofs
        self._infinite = None
        self._infinite_faces = np.zeros(0, dtype=np.int64)
        self._infinite_dofs = np.zeros(0, dtype=np.int64)
        self._exterior = None            # edge_exterior3d.EdgeExterior3D (set_bem_exterior), None: a closed window
        self.bem_faces = frozenset()     # its window sides
        # surface terms (impedance boundaries, thin layers) and the dof split of interior sheets
        self._surface_terms = []     # SurfaceTerm3D in apply order
        self._sheet_split = None     # fem InterfaceSplit of the interior sheets (self.dofs is its split map), None
        self._split_done = False     # the first build fixed the dof map (_split_sheets)
        self.gaps = []               # thin_layers.ThinGap3D (add_thin_gap), in apply order
        self._gap_local = []         # their face-local dofs (k, n) on the dof map of the last build (_gap_dofs)

    def add_periodic_condition(self, condition) -> None:
        """Periodic / sector condition (periodic.PeriodicCondition), A(T x) = sign R A(x): every edge of the source side
        pairs with the edge between the images of its nodes on the destination side
        (fem.periodic_constraints.nedelec_edge_pairs, within MATCH_TOLERANCE x the longest window side; a differently
        triangulated side raises); their dofs, at degree 2 the cut faces' too, are tied by _tie_classes. The faces
        become natural (perfect magnetic conductor numerics, no other face condition), held dofs propagate through the
        classes, the solve runs on the class roots (_periodic_split). An external field, a curved mesh and coils /
        conductors added before it raise. Beside an infinite-element layer (periodic_layers types only) the layer's
        stretch must repeat across the cut (_check_layer_periodic)."""
        from ...fem.periodic_constraints import MATCH_TOLERANCE, nedelec_edge_pairs
        faces = tuple(condition.faces)
        bad = [face for face in faces if face not in FACES_3D]
        if bad:
            raise ValueError(f"{self._label()}: periodic condition {condition.name!r} needs faces of {FACES_3D}, got "
                             f"{', '.join(bad)}")
        if getattr(self, '_external', None) is not None:
            raise ValueError(f"{self._label()}: periodic condition {condition.name!r} cannot join a uniform external "
                             'field (it holds the cut faces; a uniform field is no periodic image of itself)')
        if getattr(self, 'conductors', None):
            raise ValueError(f'{self._label()}: add the periodic condition {condition.name!r} before the solid '
                             'conductors')
        if self._infinite is not None and not self.periodic_layers:
            raise ValueError(f'{self._label()}: a periodic / sector condition beside infinite elements is not '
                             'supported')
        if self.bem_faces:
            raise ValueError(f'{self._label()}: a periodic / sector condition beside a BEM exterior is not supported')
        if self.dofs.copy_origin is not None:
            raise ValueError(f'{self._label()}: add the periodic condition {condition.name!r} before the first build '
                             '(the dof map is split there: interior thin layers, a sliding interface)')
        self._register_periodic(condition)
        mesh = self.domain.mesh
        source = self.edge_map.face_dofs(self._side_faces[condition.source_face])   # degree 1: dof = mesh edge
        destination = np.unique(np.concatenate([self.edge_map.face_dofs(self._side_faces[face])
                                                for face in condition.destination_faces]))
        x0, y0, z0, x1, y1, z1 = (float(value) for value in mesh.window)
        destination_ids, source_ids, orientation = nedelec_edge_pairs(
            mesh, source, destination, condition.symmetry, MATCH_TOLERANCE * max(x1 - x0, y1 - y0, z1 - z0),
            f'{self._label()} periodic condition {condition.name!r}')
        self._periodic_pairs.append((destination_ids, source_ids, float(condition.sign) * orientation))
        self._periodic_conditions.append((condition, destination_ids, source_ids))
        self._check_layer_periodic(self._infinite)
        self._periodic = self._tie_classes()
        positions = np.concatenate([self._face_positions(self._side_faces[face], 'perfect_magnetic_conductor')
                                    for face in faces])
        self._face_kind[positions] = FACE_KINDS.index('perfect_magnetic_conductor')
        self._periodic_positions = np.union1d(self._periodic_positions, positions)
        self._host_dirty = True

    def _tie_classes(self):
        """PeriodicConstraints of the periodic / sector conditions on self.dofs (no condition: no ties), rebuilt on
        every new dof map (a split keeps the originals' numbers; its copies stay untied here): dof_dst = sign x
        orientation x dof_src of the edge pairs; degree 2: each pair's two dofs and, attached, the cut faces' dofs by
        the 2 x 2 matrix of the image's node order (fem.periodic_constraints.nedelec_degree_2_ties), so that some rows
        of P hold two entries."""
        from ...fem.periodic_constraints import PeriodicConstraints, nedelec_degree_2_ties
        n_dofs = self.dofs.n_dofs
        if not self._periodic_pairs:
            empty = np.zeros(0, dtype=np.int64)
            return PeriodicConstraints(n_dofs, empty, empty, np.zeros(0), label=self._label)
        if self.order == 1:
            return PeriodicConstraints(n_dofs, *(np.concatenate(parts) for parts in zip(*self._periodic_pairs)),
                                       label=self._label)
        edge_ties, face_ties = zip(*(nedelec_degree_2_ties(
            self.domain.mesh, self._side_faces[condition.source_face],
            np.concatenate([self._side_faces[face] for face in condition.destination_faces]), pairs, condition.sign,
            f'{self._label()} periodic condition {condition.name!r}')
            for (condition, _, _), pairs in zip(self._periodic_conditions, self._periodic_pairs)))
        classes = PeriodicConstraints(n_dofs, *(np.concatenate(parts) for parts in zip(*edge_ties)), label=self._label)
        destination, source, sign, second = zip(*face_ties)
        return classes.attached(np.concatenate(destination), np.concatenate(source), np.concatenate(sign),
                                [np.concatenate(parts) for parts in zip(*second)])

    def _check_layer_periodic(self, mapping) -> None:
        """ValueError unless the infinite-element layer `mapping` (None: nothing to check) is stretched alike on both
        sides of every periodic cut (InfiniteElementMap.check_symmetry at the tied mesh edges' midpoints)."""
        if mapping is None or not self._periodic_conditions:
            return
        mesh = self.domain.mesh
        x0, y0, z0, x1, y1, z1 = (float(value) for value in mesh.window)
        extent = max(x1 - x0, y1 - y0, z1 - z0)
        for condition, destination, source in self._periodic_conditions:
            mapping.check_symmetry(0.5 * mesh.points[mesh.edges[source]].sum(axis=1),
                                   0.5 * mesh.points[mesh.edges[destination]].sum(axis=1), condition.symmetry,
                                   extent, f'{self._label()} periodic condition {condition.name!r}')

    def _check_periodic_homogenization(self) -> None:
        """Overridable refusals of the homogenized windings and cores a periodic / sector condition need not repeat: a
        lamination whose normal a sector rotation turns, a litz winding (its strand directions)."""
        label, check = self._label(), model_check_of(self.domain)
        for condition, _, _ in self._periodic_conditions:
            symmetry = condition.symmetry
            for core in self.laminations:
                if symmetry.kind == 'rotation' and symmetry.axis != AXES.index(core.normal):
                    check.refuse(
                        f"{label}: laminated_core '{core.name}' has its normal '{core.normal}' across the rotation "
                        f"axis '{AXES[symmetry.axis]}' of sector condition {condition.name!r} (the copies would turn "
                        'the sheets): only a normal along the axis repeats',
                        'each copy of the sector has its sheets turned with it: right for a core built of such turned '
                        'stacks, wrong for one straight stack through the whole machine')
        for coil in self.coils:
            if self._periodic_conditions and coil.winding_model == 'litz':
                check.refuse(
                    f"{label}: litz coil '{coil.name}' beside the periodic / sector condition "
                    f'{self._periodic_conditions[0][0].name!r}: the strand directions need not repeat across the cut; '
                    'model the whole winding',
                    'the winding and its strands repeat under the periodic map: right when the drawn strand directions '
                    'at the two cuts are images of each other, else the strands kink at the cut and the loss and field '
                    'near it are wrong')

    def _refuse_periodic_positions(self, positions) -> None:
        """ValueError when a face condition selects a face of a periodic / sector condition."""
        if self._periodic_positions.size and np.isin(positions, self._periodic_positions).any():
            raise ValueError(f'{self._label()}: a face condition selects a face of a periodic / sector condition; no '
                             'other face condition applies there')

    def _periodic_split(self, fixed) -> tuple:
        """(fixed, free, MasterSlaveReduction or None) of the sorted held dofs `fixed` (every held value 0: no external
        field beside the ties): with periodic ties a class holding a held member is held whole, the free dofs solve on
        their class roots."""
        if self._periodic is None:
            free_mask = np.ones(self.dofs.n_dofs, dtype=bool)
            free_mask[fixed] = False
            return fixed, np.flatnonzero(free_mask), None
        values = np.full(self.dofs.n_dofs, np.nan)
        values[fixed] = 0.0
        held = ~np.isnan(self._periodic.propagate(values))
        free = np.flatnonzero(~held)
        return np.flatnonzero(held), free, self._periodic.reduction(free)

    def _expect_order(self, free, border=0) -> None:
        """The counted elimination order (fem.dissection) of the operator on the free dofs (their class roots), alone
        and with `border` rows behind, for the host solver's SuperLU."""
        rows = solved_rows(self.dofs.n_dofs, free, self._reduction)
        n_field = int(rows.max(initial=-1)) + 1
        elements = element_mask(self.dofs.mesh, self.elements)
        for n_rows in {n_field, n_field + border}:
            expect_order(self.host_solver, self.dofs, rows, n_rows=n_rows, elements=elements)

    def _restrict(self, vector, absolute=False):
        """A free-set vector in the solve's unknowns: P^T r with periodic ties (absolute: the sum of the members' |r|
        per class root, a magnitude bound), unchanged without."""
        reduction = self._reduction
        if reduction is None:
            return vector
        if absolute:
            return reduction.restrict_absolute(vector)
        return reduction.restrict(vector)

    def _prolong(self, reduced):
        """Free-set values of the solve's unknowns (P y with periodic ties)."""
        return reduced if self._reduction is None else self._reduction.prolong(reduced)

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

    def _permittivity(self, sigma, insulators=False):
        """displacement_current (AC 3D, transient 3D): (n_elements, 3) eps_dc per axis (1 off the window), None when no
        material set eps_dc (vacuum); ValueError where eps_dc != 1 on a window element axis with sigma_dc = 0 (an
        insulator: no displacement current there in this A formulation) unless insulators (AC 3D displacement_region
        'everywhere': they carry it too)."""
        materials = self.domain.materials
        window = self.window
        values = permittivity_columns(materials, PERMITTIVITY_3D_ARRAYS,
                                      lambda name: np.where(window, self._host_material(name), 1.0), self._label())
        if values is None:
            return None
        insulating = window[:, None] & (sigma == 0.0)
        if not insulators and (values[insulating] != 1.0).any():
            raise ValueError(f'{self._label()}: eps_dc != 1 on an insulator (sigma_dc = 0 on that axis): with '
                             'displacement_current the A formulation adds the displacement current only where '
                             'sigma_dc > 0 (in insulators A is fixed only by the gauge regularisation); keep eps_dc '
                             'unset there or model the dielectric with em_fdfd_3d (full wave)')
        return values

    def _to_solve_map(self, edge_values):
        """Nedelec-1 coefficients (n_edges,) of a continuous field on the solve's map (exact prolongation for degree 2;
        on a map split along interior sheets the copies take their originals' values)."""
        values = edge_values if self._prolongation is None else self._prolongation @ edge_values
        origin = self.dofs.copy_origin
        return values if origin is None else np.concatenate([values, values[origin]])

    def _curl_load(self, edge_values, elements=None):
        """(n_dofs,) int T . curl W_i dV over the solved elements (elements: int64 ascending subset, None = all; T:
        Nedelec-1 coefficients), the gauge-consistent coil load (orthogonal to every gradient); exact for affine
        elements (rule degree 2 x degree)."""
        mesh = self.domain.mesh
        dofs = self.dofs
        touched = np.zeros(mesh.n_edges, dtype=bool)
        touched[np.flatnonzero(edge_values)] = True
        elements = self.elements if elements is None else np.asarray(elements, dtype=np.int64)
        support = elements[touched[mesh.element_edges[elements]].any(axis=1)]
        load = np.zeros(dofs.n_dofs)
        degree = 2 * self.order
        _, reference_curls = nedelec_basis_3d(self.order, tetrahedron_rule(degree).points)
        for start in range(0, support.size, POST_CHUNK):
            chunk = support[start:start + POST_CHUNK]
            field, _, weights = rule_values_3d(self.edge_map, edge_values, chunk, degree)
            curls = piola_curls_3d(reference_curls, tetrahedron_geometry(mesh, chunk))
            scatter_add(load, dofs.element_dofs[chunk], np.einsum('mqnc,mqc,mq->mn', curls, field, weights))
        return load

    def _bind_coil_resistance(self, coil, sigma):
        """Set coil.resistance = R_dc [Ohm] = int sum_c J_c^2 / (fill sigma_c) per ampere^2 over the winding elements
        conducting on every axis (0 elsewhere: an ideal winding), and coil.loss_density (k,) float32 [W/(m^3 A^2)],
        that integrand per winding element in flatnonzero order (what heats them per R I^2)."""
        elements = np.flatnonzero(coil.winding)
        coil.loss_density = np.zeros(elements.size, dtype=np.float32)
        total = 0.0
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            _, curls, weights = rule_values_3d(self.edge_map, coil.per_ampere, chunk, 1)
            conducting = (sigma[chunk] > 0.0).all(axis=1)
            safe = np.where(sigma[chunk] > 0.0, sigma[chunk], 1.0)
            density = np.einsum('mc,mc->m', curls[:, 0, :] ** 2, 1.0 / safe) * conducting
            coil.loss_density[start:start + chunk.size] = density / coil.fill_factor
            total += float(density @ weights[:, 0])
        coil.resistance = total / coil.fill_factor

    def _held_dofs(self) -> np.ndarray:
        """Sorted dofs held by the constraints: the insulation faces' tangential dofs, the outer surface of an
        infinite-element layer and every dof no solved element touches (the elements beyond the layer)."""
        dofs = self.dofs
        held = dofs.face_dofs(self.outer_faces[self._face_kind == 0])
        fixed_mask = np.ones(dofs.n_dofs, dtype=bool)
        fixed_mask[dofs.element_dofs[self.elements].ravel()] = False
        fixed_mask[held] = True
        fixed_mask[self._infinite_dofs] = True
        return np.flatnonzero(fixed_mask)

    def _applied_potential_dofs(self, field, centre=None) -> np.ndarray:
        """Solve-map dofs of the uniform applied field's A0 = B0 x (r - c) / 2 (field: B0 (3,) [T]): Nedelec-1 edge
        line integrals at the edge midpoints (exact: A0 lies in degree 1), prolongated for degree 2. c = centre (3,)
        [m], None = mirror_fields.reference_point: on every odd model mirror plane (n x A0 = 0 there), else the window
        centre; a field that misfits a plane raises (mirror_fields.check_external_field)."""
        from .mirror_fields import check_external_field, reference_point
        field = np.asarray(field, dtype=np.float64).reshape(3)
        check_external_field(self.mirror_faces, field, 'vector_3d', self._label())
        mesh = self.domain.mesh
        if centre is None:
            x0, y0, z0, x1, y1, z1 = (float(value) for value in mesh.window)
            centre = reference_point(self.mirror_faces, ((x0, x1), (y0, y1), (z0, z1)), self._centre)
        centre = np.asarray(centre, dtype=np.float64).reshape(3)
        start, end = mesh.points[mesh.edges[:, 0]], mesh.points[mesh.edges[:, 1]]
        potential = 0.5 * np.cross(field, 0.5 * (start + end) - centre)
        return self._to_solve_map(np.einsum('ec,ec->e', potential, end - start))

    def _field_face_load(self, rows, field):
        """(n_dofs,) -int W . (n x H) dS of a uniform applied H (3,) over the outer faces at positions `rows`, in the
        dtype of field."""
        field = np.asarray(field).reshape(3)
        faces = region_faces(self.domain.mesh, self.window, self.outer_faces[rows])
        return assemble_tangential_load(faces, self.dofs, lambda points, _faces, value=field: np.broadcast_to(
            value, points.shape).astype(value.dtype), kind='cross')

    def _strand_directions(self, name, winding, per_ampere, turns) -> tuple:
        """((k, 3) unit curl T per winding element in flatnonzero order (zero rows where curl T = 0), the mean winding
        cross-section turns V / int |curl T| dV [m^2]) of a litz coil (curl T per ampere = turns / section; both 3D A
        types)."""
        elements = np.flatnonzero(winding)
        directions = np.zeros((elements.size, 3))
        carried = volume = 0.0
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            _, curls, weights = rule_values_3d(self.edge_map, per_ampere, chunk, 1)
            density = curls[:, 0, :]
            magnitude = np.sqrt(np.einsum('mc,mc->m', density, density))
            directions[start:start + chunk.size] = density / np.where(magnitude > 0.0, magnitude, 1.0)[:, None]
            carried += float(magnitude @ weights[:, 0])
            volume += float(weights[:, 0].sum())
        if not carried > 0.0:
            raise ValueError(f"coil '{name}': the litz winding carries no current (curl T = 0 on every element)")
        return directions, turns * volume / carried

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

    # --- infinite-element layer (fem.infinite_elements) ---------------------------------------------------------
    def set_infinite_elements(self, mask, kind: str, center, axis: str = 'z', pole_distance: float = 0.0):
        """Infinite-element layer on the masked window elements (fem.infinite_elements.infinite_element_map: kind
        'cartesian' / 'cylindrical' (about `axis`) / 'spherical', centre (x, y, z) [m], pole_distance [m], 0 = the
        outer surface at infinity): the layer's curl and mass terms integrate over the mapped exterior (_mapped: A is
        the covariant pullback F^T A' there), the tangential dofs of its outer surface are held at 0 (the far field)
        and the elements beyond it (`outside`, window corners of a radial layer) leave the solve (their dofs held at
        0). Source-free lossless air only: the build refuses anything else (_check_infinite_layer). Returns the map."""
        from ...fem.infinite_elements import infinite_element_map
        if self._periodic is not None and not self.periodic_layers:
            raise ValueError(f'{self._label()}: infinite elements beside a periodic / sector condition are not '
                             'supported')
        if self._infinite is not None:
            raise ValueError(f'{self._label()}: one infinite-element layer per physics (select every part of it in '
                             'one feature)')
        if self.bem_faces:
            raise ValueError(f'{self._label()}: infinite elements and a BEM exterior are two open boundaries; keep '
                             'one')
        mesh = self.domain.mesh
        layer = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        mapping = infinite_element_map(mesh.points, mesh.tets, self.window, layer, kind, center, axis=axis,
                                       pole_distance=float(pole_distance), label=f'{self._label()} infinite elements',
                                       model_check=model_check_of(self.domain))
        # faces of the layer towards the outside elements or no element (never the inner region), of those the ones
        # on the outer surface. Window faces count only on the sides a cartesian layer stretches: a face on a mirror
        # plane (or another unstretched side) whose corners each touch some outer face (a frame corner) is no part of
        # it, and its inner edges are not at infinity
        sides = mesh.face_elements
        candidates = np.flatnonzero(one_sided(sides, mapping.layer | mapping.inner))
        first, second = side_members(sides[candidates], mapping.layer)
        candidates = candidates[first | second]
        unstretched = [self._side_faces[face] for face in FACES_3D if face not in mapping.layer_faces]
        if unstretched:
            candidates = np.setdiff1d(candidates, np.concatenate(unstretched))
        outer = candidates[mapping.on_outer_surface(mesh.points[mesh.faces[candidates]]).all(axis=1)]
        if not outer.size:
            raise ValueError(f'{self._label()}: the infinite-element layer has no outer surface on the mesh (it must '
                             'end on the window edge or on elements beyond it)')
        self._check_layer_periodic(mapping)
        self._infinite = mapping
        self._infinite_faces = outer.astype(np.int64)
        self._infinite_dofs = self.dofs.face_dofs(self._infinite_faces)
        self.elements = np.flatnonzero(self._solvable_mask())
        self._host_dirty = True
        return mapping

    def _solvable_mask(self) -> np.ndarray:
        """Host bool (n_elements,) window elements that take part in the solve: all but those beyond an
        infinite-element layer."""
        if self._infinite is None:
            return self.window
        return self.window & ~self._infinite.outside

    def _mapped(self, curl, mass) -> tuple:
        """(curl, mass) coefficients of fem.assembly3d.nedelec_blocks_3d: per-element nu / mass ((n,), (n, 3) or
        (n, 3, 3); None passes through) as SplitCoefficients mapped on an infinite-element layer (F^T nu F / det F,
        det F F^-1 m F^-T at the layer's raised rule degree), unchanged without a layer."""
        mapping = self._infinite
        if mapping is None:
            return curl, mass
        degree = mapping.quadrature_degree(2 * self.order)
        if curl is not None:
            curl = SplitCoefficient(curl, mapping.curl_coefficient(curl), mapping.layer, degree=degree)
        if mass is not None:
            mass = SplitCoefficient(mass, mapping.vector_mass_coefficient(mass), mapping.layer, degree=degree)
        return curl, mass

    def _layer_matrices(self, curl, mass=None) -> tuple:
        """(K, M or None) scipy CSR (n_dofs, n_dofs) over the infinite-element layer's elements alone with the mapped
        coefficients (_mapped; M None without mass): its energy and the coupling of an applied field's lift. The
        layer is a thin shell: blocks in LAYER_CHUNK chunks, summed by COO."""
        import scipy.sparse   # lazy (module rule)
        curl, mass = self._mapped(curl, mass)
        dofs = self.dofs
        n_dofs, n_local = dofs.n_dofs, dofs.n_local
        layer = np.flatnonzero(self._infinite.layer)
        matrices = [None, None]
        for start in range(0, layer.size, LAYER_CHUNK):
            chunk = layer[start:start + LAYER_CHUNK]
            _, curl_blocks, mass_blocks = nedelec_blocks_3d(dofs, curl, mass, chunk)
            local = dofs.element_dofs[chunk]
            rows = np.repeat(local[:, :, None], n_local, axis=2).ravel()
            columns = np.repeat(local[:, None, :], n_local, axis=1).ravel()
            for index, blocks in enumerate((curl_blocks, mass_blocks)):
                if blocks is None:
                    continue
                part = scipy.sparse.csr_matrix((blocks.ravel(), (rows, columns)), shape=(n_dofs, n_dofs))
                matrices[index] = part if matrices[index] is None else matrices[index] + part
        return tuple(matrices)

    def _outer_face_owners(self) -> np.ndarray:
        """(n_outer_faces,) int64: the window element of each outer face."""
        pairs = self.domain.mesh.face_elements[self.outer_faces]
        first, _ = side_members(pairs, self.window)
        return np.where(first, pairs[:, 0], pairs[:, 1]).astype(np.int64)

    def _check_infinite_layer(self, permeability, sigma) -> None:
        """ValueError unless the infinite-element layer is source-free air: mu_dc = 1 on every axis (check_vacuum_layer:
        a warning up to NEAR_VACUUM, beyond it overridable without an external field), no sigma_dc (final: the eddy
        mass is assembled unmapped), coil (winding or its field T), solid conductor there or beyond it,
        no applied-field face on it and only magnetic insulation on its outer surface (held at the far field).
        permeability, sigma: (n_elements, 3)."""
        mapping = self._infinite
        label = self._label()
        layer = mapping.layer & self.window
        beyond = (mapping.layer | mapping.outside) & self.window
        # AC keeps one applied field in _external, the transient type its waveforms in external_fields
        applied_field = getattr(self, '_external', None) is not None or bool(getattr(self, 'external_fields', ()))
        check_vacuum_layer(permeability[layer], label, model_check_of(self.domain), applied_field)
        if (sigma[beyond] != 0.0).any():
            raise ValueError(f'{label}: sigma_dc is non-zero in the infinite-element layer or beyond it: the layer is '
                             'non-conducting air (keep conductors inside it)')
        edges = self.domain.mesh.element_edges[beyond]
        for coil in self.coils:
            if (coil.winding & beyond).any() or np.any(coil.per_ampere[edges] != 0.0):
                raise ValueError(f"{label}: coil '{coil.name}' has its winding or its field T in the infinite-element "
                                 'layer or beyond it (the layer cuts through its winding or hole): keep coils inside '
                                 'the layer')
        for conductor in self.conductors:
            if (conductor.mask & beyond).any():
                raise ValueError(f"{label}: solid conductor '{conductor.name}' reaches the infinite-element layer: "
                                 'keep it inside')
        on_layer = layer[self._outer_face_owners()]   # faces beyond the layer: their dofs are held at 0 anyway
        applied = on_layer & (self._face_kind == FACE_KINDS.index('magnetic_field'))
        if applied.any():
            raise ValueError(f'{label}: {int(applied.sum())} applied-magnetic-field face(s) lie on the infinite-element '
                             'layer (stretched coordinates: the face load would need the map): keep magnetic_field '
                             'faces off it')
        held = np.isin(self.outer_faces, self._infinite_faces) & (self._face_kind != 0)
        if held.any():
            found = ', '.join(sorted({FACE_KINDS[kind] for kind in self._face_kind[held].tolist()}))
            raise ValueError(f'{label}: {int(held.sum())} window face(s) on the outer surface of the infinite-element '
                             f'layer carry {found}, but the outer surface is held at the far field (n x A = 0): leave '
                             'magnetic insulation there')

    # --- BEM exterior (edge_exterior3d; bem_exterior.py) -----------------------------------------------------------
    def set_bem_exterior(self, faces, max_boundary_dofs=None) -> None:
        """Empty space beyond the window sides `faces` (edge_exterior3d: the dense Laplace block of fem.bem_coupling on
        their scalar trace dofs, refused above max_boundary_dofs of them, None: bem_coupling.MAX_BOUNDARY_DOFS, or the
        free host memory; built at the next assembly, once). The other sides are infinite planes by images, one per axis
        at most: insulation (B along the plane) or perfect magnetic conductor (B normal to it). An external field is
        applied at infinity. Any material may lie on the faces, a solid conductor carries no current through them. No
        mirror plane and no other condition there; once per physics; not beside infinite elements, a periodic / sector
        condition, displacement current, an applied H or a thin layer / impedance boundary on an outer face."""
        label = self._label()
        if self._exterior is not None:
            raise ValueError(f'{label}: one BEM exterior per physics (select all of its faces in one feature)')
        if self._infinite is not None:
            raise ValueError(f'{label}: a BEM exterior and infinite elements are two open boundaries; keep one')
        if self.periodic_faces:
            raise ValueError(f'{label}: a BEM exterior beside a periodic / sector condition is not supported (it '
                             'images the other window faces as infinite planes, which a periodic cell has not)')
        if self.displacement:
            raise ValueError(f'{label}: a BEM exterior is quasi-static empty space (no displacement current, no '
                             'radiation) and needs displacement_current off')
        exterior = EdgeExterior3D(label, self.domain.mesh, self.order, faces, self._side_faces, max_boundary_dofs,
                                  dtype=self.value_dtype)
        taken = [face for face in exterior.faces if face in self.mirror_faces]
        if taken:
            raise ValueError(f"{label}: the BEM exterior faces {', '.join(taken)} are model mirror planes (open space "
                             'must lie beyond them)')
        positions = np.searchsorted(self.outer_faces, exterior.mesh_faces)
        if self._face_kind[positions].any():
            raise ValueError(f'{label}: the BEM exterior faces already carry another face condition (open space must '
                             'lie beyond them)')
        self._face_kind[positions] = FACE_KINDS.index('perfect_magnetic_conductor')   # natural: the border adds n x H
        self._exterior = exterior
        self.bem_faces = frozenset(exterior.faces)
        self._host_dirty = True

    def exterior_stress_faces(self) -> tuple | None:
        """(mesh faces, mu0) of the BEM exterior for the Maxwell-stress totals (SurfaceFaces.set_gaps): a body on an
        exterior face takes the stress of the air outside, B_n and H_t continuous; None without an exterior."""
        if self._exterior is None:
            return None
        faces = self._exterior.mesh_faces
        return faces, np.full(faces.size, MU0)

    def _refuse_exterior_positions(self, positions, kind) -> None:
        """ValueError when a face condition selects a face of the BEM exterior."""
        if self._exterior is not None and np.isin(self.outer_faces[positions], self._exterior.mesh_faces).any():
            raise ValueError(f'{self._label()}: a {kind} condition selects faces of the BEM exterior (open space lies '
                             'beyond them): no other face condition applies there')

    def _exterior_planes(self) -> tuple:
        """The image planes ((face, sign), ...) of the BEM exterior: the other window sides by their face kind
        (insulation +1, perfect magnetic conductor -1). Refuses what no image plane or empty space can stand beside."""
        label = self._label()
        for term in self._surface_terms:
            if term.faces.size:
                raise ValueError(f"{label}: '{term.name}' lies on outer window faces beside a BEM exterior, whose "
                                 'other window faces must be ideal planes (images): magnetic insulation or a '
                                 'symmetry plane')
        for conductor in self.conductors:
            for side in (conductor.plus_face, conductor.minus_face):
                if side in self.bem_faces:
                    raise ValueError(f"{label}: solid conductor '{conductor.name}' has a terminal on the BEM exterior "
                                     f'face {side}, but no current leaves into the open space beyond it: end the '
                                     'conductor on insulating planes, or close it inside the model')
        self._exterior.check_coils(self.coils, self.edge_map)
        self._exterior.check_sheets(self._surface_terms, self.edge_map)
        signs = {FACE_KINDS.index('insulation'): 1.0, FACE_KINDS.index('perfect_magnetic_conductor'): -1.0}
        planes = []
        for face in FACES_3D:
            if face in self.bem_faces:
                continue
            kinds = np.unique(self._face_kind[np.searchsorted(self.outer_faces, self._side_faces[face])])
            if kinds.size != 1 or int(kinds[0]) not in signs:
                found = ', '.join(FACE_KINDS[int(kind)] for kind in kinds)
                raise ValueError(f'{label}: the window face {face} beside a BEM exterior is taken as an infinite '
                                 'plane, which needs magnetic insulation / antisymmetry or perfect_magnetic_conductor '
                                 f'/ symmetry on all of it, but it has {found}: use one of them or put {face} in the '
                                 'exterior')
            planes.append((face, signs[int(kinds[0])]))
        return tuple(planes)

    # --- surface terms: impedance boundaries, thin layers (outer faces and interior sheets) ---------------------------
    def _impedance_term(self, name, conductor_mask=None, faces=(), sigma=5.8e7, mu_r=1.0, **fields) -> SurfaceTerm3D:
        """Validated SurfaceTerm3D 'impedance' (fields: the subclass's extras, e.g. fit / kappa), added: on outer
        window faces (mesh faces: the conductor beyond the window; they become perfect_magnetic_conductor numerics)
        and on the surface of the masked conductor elements, which leave the solve (no field inside; dofs only they
        touch held at 0)."""
        if not (float(sigma) > 0.0 and float(mu_r) > 0.0):
            raise ValueError(f"impedance boundary '{name}': sigma > 0 and mu_r > 0 needed")
        excluded = None
        if conductor_mask is not None:
            excluded = np.asarray(to_host(conductor_mask), dtype=bool).reshape(-1) & self.window
            if not excluded.any():
                raise ValueError(f"{self._label()}: impedance boundary '{name}': the conductor selects no window "
                                 'element')
        faces = self._claim_surface_faces(name, faces)
        if excluded is None and not faces.size:
            raise ValueError(f"{self._label()}: impedance boundary '{name}' selects no conductor and no outer face")
        return self._add_surface_term(SurfaceTerm3D(name, 'impedance', faces, excluded, float(sigma), float(mu_r),
                                                    **fields))

    def add_thin_layer(self, name: str, faces, thickness: float, sigma: float, mu_r: float = 1.0,
                       backing: str = 'insulation', interior_faces=()) -> SurfaceTerm3D:
        """Conducting / magnetic sheet of `thickness` [m], sigma [S/m], mu_r: on outer window faces (mesh faces; they
        become perfect_magnetic_conductor numerics) one-sided with `backing` behind it ('insulation' n x A = 0,
        'symmetry' n x H = 0); on `interior_faces` (mesh faces, e.g. object interfaces: those without a window element
        on both sides are dropped) the two-port on doubled tangential traces (the first build splits the Nedelec dofs
        there: _split_sheets; add every sheet before it). The build refuses interior sheets beside coils (winding or
        drive field T), solid conductors, impedance conductors, an infinite-element layer, on periodic cuts and where
        three sides meet. magnetic_fields_ac_3d: exact for any d / delta through the thickness;
        magnetic_fields_transient_3d: the low-order sheet model (transient_surfaces), valid while d is small against
        the skin depth of the drive and the step."""
        if backing not in LAYER_BACKINGS:
            raise ValueError(f"thin layer '{name}': backing must be one of {', '.join(LAYER_BACKINGS)}, got "
                             f'{backing!r}')
        if not (float(thickness) > 0.0 and float(sigma) >= 0.0 and float(mu_r) > 0.0):
            raise ValueError(f"thin layer '{name}': thickness > 0, sigma >= 0 and mu_r > 0 needed")
        interior = np.unique(np.asarray(interior_faces, dtype=np.int64))
        if interior.size:
            if self._split_done:
                raise RuntimeError(f"{self._label()}: thin layer '{name}': interior sheets must be added before the "
                                   'first build (the dof split is fixed there)')
            first, second = side_members(self.domain.mesh.face_elements[interior], self.window)
            interior = interior[first & second]
        faces = self._claim_surface_faces(name, faces)
        if not (faces.size or interior.size):
            raise ValueError(f"{self._label()}: thin layer '{name}' selects no outer window face and no interior "
                             'face between two window elements')
        return self._add_surface_term(SurfaceTerm3D(name, 'thin_layer', faces, None, float(sigma), float(mu_r),
                                                    float(thickness), backing, interior if interior.size else None))

    def add_thin_gap(self, name, faces, thickness, mu_r=1.0):
        """Thin low-permeability gap (thickness [m], relative permeability mu_r) on interior window faces (mesh faces,
        e.g. a sheet object's): its face stiffness d nu int (n . curl W_i)(n . curl W_j) dS joins the curl part of the
        operator (A, so B_n, single-valued; the gap's magnetic potential drop H_n d stores d nu B_n^2 / 2 per area).
        ValueError for no face, a duplicate name or a face without a window element on both sides (an outer face: a
        gap there is its face condition); the builds refuse the rest (_gap_dofs)."""
        if any(gap.name == name for gap in self.gaps):
            raise ValueError(f"{self._label()}: duplicate thin gap name '{name}'")
        mesh = self.domain.mesh
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        if faces.size == 0:
            raise ValueError(f"{self._label()}: thin gap '{name}' selects no mesh face")
        if faces[0] < 0 or faces[-1] >= mesh.n_faces:
            raise ValueError(f"{self._label()}: thin gap '{name}': mesh face index out of range")
        first, second = side_members(mesh.face_elements[faces], self.window)
        if not (first & second).all():
            raise ValueError(f"{self._label()}: thin gap '{name}': {int((~(first & second)).sum())} of its "
                             f'{faces.size} faces lie on the window surface; a thin gap needs interior faces with a '
                             'window element on both sides (on an outer face set the face condition it stands for)')
        gap = thin_gap_3d(name, mesh, faces, thickness, mu_r, self.order)
        self.gaps.append(gap)
        self._host_dirty = True
        return gap

    def _gap_dofs(self) -> list:
        """At each build, after the surface layout (self.elements = the solved elements, the dof map final): the
        face-local dofs (k, n) of every thin gap on the current map (self._gap_local, returned). ValueError for a gap
        face beside an element left out of the solve (an impedance conductor, beyond an infinite-element layer), in
        or beside the infinite-element layer (stretched coordinates), on an interior thin layer or a sliding surface
        (its two elements on different sides of a dof split)."""
        mesh, label = self.domain.mesh, self._label()
        solved = np.zeros(self.window.size, dtype=bool)
        solved[self.elements] = True
        layer = None if self._infinite is None else self._infinite.layer | self._infinite.outside
        sheets = [term.interior for term in self._surface_terms if term.interior is not None]
        sheets = np.concatenate(sheets) if sheets else np.zeros(0, dtype=np.int64)
        self._gap_local = []
        for gap in self.gaps:
            faces = gap.faces.faces
            pairs = mesh.face_elements[faces].astype(np.int64)
            if not solved[pairs].all():
                raise ValueError(f"{label}: thin gap '{gap.name}' lies beside elements left out of the solve (an "
                                 'impedance-boundary conductor, or beyond an infinite-element layer): a gap needs '
                                 'solved elements on both sides')
            if layer is not None and layer[pairs].any():
                raise ValueError(f"{label}: thin gap '{gap.name}' touches the infinite-element layer (stretched "
                                 'coordinates): keep it inside')
            if np.isin(faces, sheets).any():
                raise ValueError(f"{label}: thin gap '{gap.name}' lies on an interior thin layer: give the sheet its "
                                 'own faces')
            local = face_local_dofs(gap.faces, self.dofs)
            if self.dofs.copy_origin is not None and not np.array_equal(
                    local, face_local_dofs(face_set(mesh, faces, pairs[:, 1]), self.dofs)):
                raise ValueError(f"{label}: thin gap '{gap.name}' lies on a dof split (an interior thin layer or a "
                                 'sliding surface): its two sides carry different traces')
            self._gap_local.append(local)
        return self._gap_local

    def _refuse_gap_faces(self, member, what) -> None:
        """ValueError when a thin gap has a face with both elements in `member` (host bool per element; `what` names
        them and why)."""
        mesh = self.domain.mesh
        for gap in self.gaps:
            inside = member[mesh.face_elements[gap.faces.faces]].all(axis=1)
            if inside.any():
                raise ValueError(f"{self._label()}: thin gap '{gap.name}' has {int(inside.sum())} faces inside {what}")

    def _claim_surface_faces(self, name, faces) -> np.ndarray:
        """Sorted outer mesh faces of a surface term, made natural (perfect_magnetic_conductor numerics; the build
        checks that no later condition took them)."""
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        if faces.size:
            self.set_boundary(faces, 'perfect_magnetic_conductor')
        return faces

    def _add_surface_term(self, term):
        if any(item.name == term.name for item in self._surface_terms):
            raise ValueError(f"{self._label()}: duplicate impedance / thin layer name '{term.name}'")
        self._surface_terms.append(term)
        self._host_dirty = True
        return term

    def _surface_parts(self) -> tuple:
        """(solved: host bool (n_elements,), [[SurfacePart3D] per surface term]) on the current dof map: the solvable
        window minus the impedance conductors (the first call splits the dofs along the interior sheets on it:
        _split_sheets), per term its interior sheet (_interior_sheet_part) and its outer / conductor-surface faces
        with their tangential trace masses and heated elements. Refuses faces another condition or a mirror plane
        took, conductors overlapping coils or solid conductors or reaching one side of a periodic cut only
        (_check_excluded_periodic), a coil's drive field T inside a conductor and a term without a face against the
        solved region."""
        mesh = self.domain.mesh
        label = self._label()
        excluded = np.zeros(self.window.size, dtype=bool)
        for term in self._surface_terms:
            if term.excluded is not None:
                excluded |= term.excluded
        owners = [(coil.name, coil.winding) for coil in self.coils]
        owners += [(conductor.name, conductor.mask) for conductor in self.conductors]
        for name, mask in owners:
            if (mask & excluded).any():
                raise ValueError(f"{label}: '{name}' overlaps an impedance-boundary conductor, which is not solved")
        if excluded.any():
            self._check_excluded_periodic(excluded)
            excluded_edges = np.unique(mesh.element_edges[excluded])
            for coil in self.coils:   # its load int T . curl W would need the conductor surface term
                if np.any(coil.per_ampere[excluded_edges] != 0.0):
                    raise NotImplementedError(f"{label}: coil '{coil.name}' has its drive field T inside an "
                                              'impedance-boundary conductor (in its opening): keep the conductor out '
                                              'of the coil opening')
        solved = self._solvable_mask() & ~excluded
        if not solved.any():
            raise ValueError(f'{label}: the impedance-boundary conductors fill the window')
        self._split_sheets(solved)
        pmc = FACE_KINDS.index('perfect_magnetic_conductor')
        mirror = np.concatenate([self._side_faces[face] for face in self.mirror_faces] or [np.zeros(0, np.int64)])
        parts = []
        for term in self._surface_terms:
            term_parts = []
            if term.interior is not None:
                term_parts.append(self._interior_sheet_part(term, solved, excluded))
            if term.faces.size:
                positions = self._face_positions(term.faces, 'perfect_magnetic_conductor')
                if ((self._face_kind[positions] != pmc).any() or np.isin(term.faces, mirror).any()
                        or np.isin(positions, self._periodic_positions).any()):
                    raise ValueError(f"{label}: '{term.name}' needs its outer faces free, but another face condition, "
                                     'a mirror plane or a periodic / sector cut holds them')
            faces = [term.faces]
            if term.excluded is not None:
                first, second = side_members(mesh.face_elements, solved)
                inner_first, inner_second = side_members(mesh.face_elements, term.excluded)
                faces.append(np.flatnonzero((first & inner_second) | (second & inner_first)))
            faces = np.unique(np.concatenate(faces))
            if faces.size:
                side = region_faces(mesh, solved, faces)
                heated = side.elements
                if term.excluded is not None:
                    pairs = mesh.face_elements[side.faces].astype(np.int64)
                    other = np.where(pairs[:, 0] == heated, pairs[:, 1], pairs[:, 0])
                    heated = np.where((other >= 0) & term.excluded[np.maximum(other, 0)], other, heated)
                term_parts.append(SurfacePart3D(term, (side,), (face_local_dofs(side, self.dofs),),
                                                tangential_mass_blocks(side, self.dofs),
                                                np.stack([heated, heated], axis=1).astype(np.int64)))
            if not term_parts:
                raise ValueError(f"{label}: '{term.name}' has no face against the solved region")
            parts.append(term_parts)
        return solved, parts

    def _check_excluded_periodic(self, excluded) -> None:
        """The impedance conductors (excluded: their elements) must hold image faces on the two sides of every periodic
        / sector cut (one object through the cell or several): against a solved image face the cut would carry no
        surface impedance, and the edges held at 0 inside the conductor would tie their images in the air to 0. Faces,
        not edges: a contact of one face can leave every edge shared."""
        mesh = self.domain.mesh
        for (condition, destination, source), (_, _, relative) in zip(self._periodic_conditions, self._periodic_pairs):
            taken = []
            for sides in ((condition.source_face,), condition.destination_faces):
                faces = np.unique(np.concatenate([self._side_faces[face] for face in sides]))
                inside = np.logical_or(*side_members(mesh.face_elements[faces], excluded))
                taken.append(mesh.faces[faces[inside]].astype(np.int64))
            if not any(len(rows) for rows in taken):
                continue
            ends = mesh.edges[destination].astype(np.int64)
            forward = relative * float(condition.sign) > 0.0   # relative = sign x orientation of the image edge
            image_of = np.full(mesh.n_points, -1, dtype=np.int64)
            image_of[mesh.edges[source]] = np.where(forward[:, None], ends, ends[:, ::-1])
            rows = np.concatenate([np.sort(image_of[taken[0]], axis=1), taken[1]])   # nodes ascending, as mesh.faces
            single = int((np.unique(rows, axis=0, return_counts=True)[1] == 1).sum())
            if single:
                raise ValueError(
                    f"{self._label()}: an impedance-boundary conductor touches the periodic condition "
                    f"{condition.name!r} on one side only: {single} of its cut faces have no conductor at their image "
                    f"({len(taken[0])} on {condition.source_face}, {len(taken[1])} on "
                    f"{', '.join(condition.destination_faces)}). Draw its periodic image on the other cut too, or keep "
                    'it off the cuts')

    def _split_sheets(self, solved) -> None:
        """Once, at the first build: the Nedelec dofs of every thin layer's interior faces doubled
        (fem.interface_layers.split_nedelec_interface grouped on the solved elements: an edge in a sheet keeps its dof
        on the side of its lowest element and gets a copy on the other, degree 2 each face's own dofs too; rim edges
        where a sheet ends inside the window stay shared, so the tangential A is continuous across the rim; three
        sides at an edge raise; a sheet reaching the window sides is split up to them), self.dofs replaced by the
        split map (originals keep their numbers, copies after them: held / tied ids taken before stay valid) and every
        dof-sized array of the features re-derived on it (the coil loads, the periodic constraints, the infinite
        layer's held dofs; the subclass's own state: _dofs_split). The single-valued maps (edge_map of T, the degree
        prolongation, the Lagrange maps of the terminal potentials) stay unsplit: their fields are continuous
        (_to_solve_map copies the values)."""
        if self._split_done:
            return
        self._split_done = True
        faces = [term.interior for term in self._surface_terms if term.interior is not None]
        if not faces:
            return
        split = split_nedelec_interface(self.domain.mesh, self.order, np.concatenate(faces), solved, junctions=False,
                                        label=f'{self._label()} thin layer')
        if self._periodic is not None and np.isin(split.origin, self._periodic.tied).any():
            raise ValueError(f'{self._label()}: an interior thin layer reaches a periodic / sector cut (its doubled '
                             'edges would need ties side by side): keep the sheet off the cut faces')
        self.dofs = split_dof_map_3d(self.dofs, split)
        self._sheet_split = split
        for coil in self.coils:
            coil.load = self._curl_load(coil.per_ampere)
        if self._periodic is not None:
            self._periodic = self._tie_classes()
        if self._infinite is not None:
            self._infinite_dofs = self.dofs.face_dofs(self._infinite_faces)
        self._dofs_split()

    def _dofs_split(self) -> None:
        """Subclass hook of _split_sheets: re-size its own dof-sized state on the split map (A at rest)."""
        raise NotImplementedError(f'{self.type_label}: interior thin layers need _dofs_split')

    def _interior_sheet_part(self, term, solved, excluded) -> SurfacePart3D:
        """SurfacePart3D of an interior sheet: per face the traces of its two elements (face_elements[:, 0] / [:, 1],
        each its own side of the split map) and the real tangential face mass. Refuses a face beside an unsolved
        element (impedance conductor, beyond an infinite layer), a coil winding or its drive field T (int T . curl W
        would carry a sheet term), a solid conductor (E has a terminal part there), the infinite-element layer, and a
        face whose traces were not split (a sheet face whose edges all end inside)."""
        label, mesh = self._label(), self.domain.mesh
        faces = term.interior
        pairs = mesh.face_elements[faces].astype(np.int64)
        if (pairs < 0).any() or not solved[np.maximum(pairs, 0)].all():
            reason = ('an impedance-boundary conductor' if excluded[np.maximum(pairs, 0)].any()
                      else 'an element outside the solve (beyond an infinite-element layer)')
            raise ValueError(f"{label}: interior thin layer '{term.name}' lies beside {reason}: a sheet needs solved "
                             'elements on both sides')
        sides = (face_set(mesh, faces, pairs[:, 0]), face_set(mesh, faces, pairs[:, 1]))
        edges = np.unique(sides[0].edges)
        for coil in self.coils:
            if coil.winding[pairs].any() or np.any(coil.per_ampere[edges] != 0.0):
                raise ValueError(f"{label}: interior thin layer '{term.name}' touches coil '{coil.name}' (its winding "
                                 'or its drive field T, which fills the winding and its opening): keep the sheet out '
                                 'of both')
        for conductor in self.conductors:
            if conductor.mask[pairs].any():
                raise ValueError(f"{label}: interior thin layer '{term.name}' touches solid conductor "
                                 f"'{conductor.name}' (its E carries the terminal term): keep the sheet off it")
        if self._infinite is not None and (self._infinite.layer | self._infinite.outside)[pairs].any():
            raise ValueError(f"{label}: interior thin layer '{term.name}' lies in the infinite-element layer "
                             '(stretched coordinates): keep it inside')
        local = tuple(face_local_dofs(side, self.dofs) for side in sides)
        if (local[0] == local[1]).all(axis=1).any():
            raise ValueError(f"{label}: interior thin layer '{term.name}': a face kept one trace on both sides (its "
                             'dofs were not split: a sheet face whose edges all end inside the window)')
        return SurfacePart3D(term, sides, local, tangential_mass_blocks(sides[0], self.dofs), pairs)

    def _check_infinite_surfaces(self) -> None:
        """ValueError when an impedance conductor reaches the infinite-element layer (or beyond) or a surface term
        lies on the layer's outer faces (stretched coordinates); interior sheets are checked by _interior_sheet_part."""
        mapping = self._infinite
        if mapping is None or not self._surface_terms:
            return
        label = self._label()
        layer = mapping.layer & self.window
        beyond = (mapping.layer | mapping.outside) & self.window
        owners = self._outer_face_owners()
        for term in self._surface_terms:
            if term.excluded is not None and (term.excluded & beyond).any():
                raise ValueError(f"{label}: impedance boundary '{term.name}' has its conductor in the infinite-element "
                                 'layer: keep it inside')
            if term.faces.size and layer[owners[np.searchsorted(self.outer_faces, term.faces)]].any():
                raise ValueError(f"{label}: '{term.name}' lies on faces of the infinite-element layer (stretched "
                                 'coordinates): keep impedance boundaries and thin layers off it')

    # --- model mirror planes (core.mirror; MirrorTotals) ------------------------------------------------------------
    def set_mirror_faces(self, faces) -> None:
        """MirrorTotals.set_mirror_faces ({face: sign}, the sign of A: +1 = tangential A even, the perfect magnetic
        conductor / symmetry face n x H = 0; -1 = tangential A odd, the insulation / antisymmetry face n x A = 0);
        before any coil or solid conductor (their image factors are fixed when they are added)."""
        if getattr(self, 'conductors', None):
            raise ValueError(f'{self._label()}: set the mirror faces before adding solid conductors (their image '
                             'factors are fixed when they are added)')
        super().set_mirror_faces(faces)

    def _touched_mirror_faces(self, elements) -> set:
        """Model mirror and periodic faces on which an element of the host bool (n_elements,) mask has a face."""
        owners = self.domain.mesh.face_elements
        return element_touched_faces(elements, {face: owners[self._side_faces[face]]
                                                for face in (*self.mirror_faces, *self.periodic_faces)})

    def _coil_touched_faces(self, winding, per_ampere) -> set:
        """_touched_mirror_faces of a coil's winding plus the periodic faces its T (winding and hole, Nedelec-1
        per_ampere) reaches: H = T - ... is tied across a cut, so T must stay off it."""
        touched = self._touched_mirror_faces(winding)
        if self.periodic_faces:
            mesh = self.domain.mesh
            nodes = np.unique(mesh.edges[np.flatnonzero(per_ampere)])
            touched |= {face for face in self.periodic_faces
                        if np.isin(nodes, mesh.faces[self._side_faces[face]]).any()}
        return touched

    def _check_coil_terminals(self) -> None:
        """ValueError unless every face where a 'window_face' coil's T is free and nonzero (coil.terminal) is
        insulation (n x A = 0): elsewhere its load int T . curl W would miss a boundary term."""
        for coil in self.coils:
            if coil.terminal is None:
                continue
            side, faces = coil.terminal
            kinds = self._face_kind[np.searchsorted(self.outer_faces, faces)]
            if (kinds != 0).any():
                found = ', '.join(sorted({FACE_KINDS[kind] for kind in kinds[kinds != 0].tolist()}))
                raise ValueError(f"{self._label()}: coil '{coil.name}' has its terminals on the window side {side}, "
                                 'which must be magnetic insulation (n x A = 0) where the coil field T reaches it, '
                                 f'but has {found} there: set magnetic_insulation / antisymmetry on {side}')

    def _check_mirror_face_kinds(self) -> None:
        """ValueError unless every outer face on a model mirror plane carries the face kind of the plane's sign: odd
        (-1) insulation (n x A = 0), even (+1) perfect magnetic conductor (n x H = 0); an applied tangential H is no
        mirror condition."""
        wanted = {-1: FACE_KINDS.index('insulation'), 1: FACE_KINDS.index('perfect_magnetic_conductor')}
        for face, sign in sorted(self.mirror_faces.items()):
            positions = np.searchsorted(self.outer_faces, self._side_faces[face])
            kinds = self._face_kind[positions]
            if (kinds != wanted[sign]).any():
                found = ', '.join(sorted({FACE_KINDS[kind] for kind in kinds.tolist()}))
                raise ValueError(f'{self._label()}: {face} is a model mirror plane of sign {sign:+d} (tangential A '
                                 f"{'even' if sign > 0 else 'odd'}), which needs "
                                 f'{FACE_KINDS[wanted[sign]]} on all its faces, but it has {found}: set the matching '
                                 'face feature there (symmetry / perfect_magnetic_conductor for an even plane, '
                                 'antisymmetry / magnetic_insulation for an odd one)')

    def _conductor_mirror_factors(self, name, elements, plus_face, minus_face) -> tuple:
        """(current_factor, voltage_factor) of a solid conductor on the host bool element mask: 2 per even (+1) mirror
        plane it reaches (its image carries the same current in parallel) into current_factor, 2 per odd (-1) plane
        holding one of its terminals (the plane is the equipotential middle of the unfolded conductor: its image is in
        series) into voltage_factor. ValueError for an odd plane it reaches elsewhere (its current would be odd), an
        even plane at a terminal (a terminal needs n x A = 0) or terminals on two mirror planes (no finite unfolded
        conductor)."""
        reached = self._touched_mirror_faces(elements)
        cut = sorted(reached & set(self.periodic_faces))
        if cut:
            raise ValueError(f"{self._label()}: solid conductor '{name}' reaches the periodic / sector cut "
                             f"{', '.join(cut)}: keep it inside the sector (each copy is then its own conductor)")
        terminals = (plus_face, minus_face)
        current_factor = voltage_factor = 1.0
        if all(face in reached for face in terminals):
            raise ValueError(f"{self._label()}: solid conductor '{name}' has both terminals ({plus_face}, {minus_face}) "
                             'on model mirror planes: its unfolded image is an endless chain of conductors. Put one '
                             'terminal on a window side that is no mirror plane')
        for face in sorted(reached):
            sign = self.mirror_faces[face]
            if face in terminals and sign > 0:
                raise ValueError(f"{self._label()}: solid conductor '{name}' has its terminal {face} on an even mirror "
                                 'plane (n x H = 0), but a terminal needs n x A = 0 (an electrode): put the terminal on '
                                 'an odd mirror plane (antisymmetry), or on a window side that is no mirror plane')
            if face in terminals:
                voltage_factor *= 2.0
            elif sign < 0:
                raise ValueError(f"{self._label()}: solid conductor '{name}' reaches the odd mirror plane {face} (n x A "
                                 '= 0) along its current: its image would carry the opposite current, which one '
                                 'conductor cannot. Use an even mirror plane there (symmetry), keep the conductor off '
                                 'the plane, or make the plane one of its terminals')
            else:
                current_factor *= 2.0
        return current_factor, voltage_factor

    # --- solid conductors (terminal potentials) -----------------------------------------------------------------
    def _terminal_faces(self, conductor, side, conductor_faces) -> np.ndarray:
        """Mesh faces of the window side `side` on the conductor's elements; ValueError when none or one is not an
        insulation face."""
        faces = np.intersect1d(self._side_faces[side], conductor_faces)
        if faces.size == 0:
            raise ValueError(f"{self._label()}: solid conductor '{conductor.name}' does not reach the window side "
                             f"'{side}' (its terminal)")
        positions = self._face_positions(faces, 'insulation')
        if (self._face_kind[positions] != 0).any():
            raise ValueError(f"{self._label()}: solid conductor '{conductor.name}': its terminal faces on '{side}' "
                             'must be magnetic insulation (an electrode: n x A = 0)')
        return faces

    def _bind_conductor(self, index, conductor, sigma_eddy, winding, gradient_matrix, lagrange) -> None:
        """Elements, phi0 (G^T M_sigma,k G phi0 = 0 with phi0 = 1 / 0 on the plus / minus terminal faces, through the
        role's real factorisation, released after), g = G phi0, c = M_sigma,k g and G_c = g . c of one conductor
        (sigma_eddy: (n_elements, 3) conductivities without the coil windings; the mass on the operator's rule);
        marks self._conductor_of."""
        mesh = self.domain.mesh
        dofs = self.dofs
        elements = np.flatnonzero(conductor.mask)
        if elements.size == 0:
            raise ValueError(f"{self._label()}: solid conductor '{conductor.name}' selects no window element")
        if (winding[elements]).any() or (self._conductor_of[elements] >= 0).any():
            raise ValueError(f"{self._label()}: solid conductor '{conductor.name}' overlaps a coil winding or another "
                             'solid conductor')
        if not (sigma_eddy[elements] > 0.0).all():
            raise ValueError(f"{self._label()}: solid conductor '{conductor.name}' needs sigma_dc > 0 on every axis "
                             '(or a london_depth with superconductivity on) in every element')
        self._conductor_of[elements] = index
        conductor_faces = np.unique(mesh.element_faces[elements])
        plus = lagrange.face_dofs(self._terminal_faces(conductor, conductor.plus_face, conductor_faces))
        minus = lagrange.face_dofs(self._terminal_faces(conductor, conductor.minus_face, conductor_faces))
        if np.intersect1d(plus, minus).size:
            raise ValueError(f"{self._label()}: solid conductor '{conductor.name}': its plus and minus terminal faces "
                             'touch')
        mass = pattern_sum([assemble_nedelec_3d(dofs, None, sigma_eddy, elements[start:start + CONDUCTOR_CHUNK])[1]
                            for start in range(0, elements.size, CONDUCTOR_CHUNK)])
        stiffness = (gradient_matrix.T @ (mass @ gradient_matrix)).tocsr()   # int sigma grad phi_i . grad phi_j
        nodes = np.unique(lagrange.element_dofs[elements])
        interior = np.setdiff1d(nodes, np.union1d(plus, minus))
        potential = np.zeros(lagrange.n_dofs)
        potential[plus] = 1.0
        if interior.size:
            rows = stiffness[interior]
            rhs = -np.asarray(rows[:, plus].sum(axis=1)).ravel()
            expect_order(self.host_solver, lagrange, solved_rows(lagrange.n_dofs, interior), elements=conductor.mask)
            factor = self.host_solver.factorize_host(rows[:, interior].tocsr(), real=True, symmetric=True,
                                                     positive_definite=True)
            try:
                potential[interior] = np.real(factor.solve_host(rhs))
            finally:
                release = getattr(factor, 'release', None)
                if release is not None:
                    release()
        gradient = gradient_matrix @ potential
        coupling = mass @ gradient
        conductance = float(gradient @ coupling)
        if not (math.isfinite(conductance) and conductance > 0.0):
            raise ValueError(f"{self._label()}: solid conductor '{conductor.name}' has no conductance between its "
                             f'terminals (got {conductance})')
        conductor.elements, conductor.potential = elements, potential
        conductor.gradient, conductor.coupling, conductor.conductance = gradient, coupling, conductance

    def _subtract_conductor_fields(self, field, chunk, degree, voltages) -> np.ndarray:
        """field (m, q, 3) at the tetrahedron_rule(degree) points of chunk minus V_k grad phi0_k on the elements of
        solid conductor k (voltages: the drawn terminal voltage per conductor, in self.conductors order); in place."""
        owners = self._conductor_of[chunk]
        for index in np.unique(owners[owners >= 0]):
            rows = owners == index
            gradient, _, _ = rule_values_3d(self.dofs, self.conductors[index].gradient, chunk[rows], degree)
            field[rows] -= voltages[index] * gradient
        return field
