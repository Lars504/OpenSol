"""Drift-diffusion on a triangle mesh: the box method on the P1 nodes of the window elements (vertex-centred finite
volumes = edge-averaged finite elements). Edge coefficients from the affine P1 stiffness of each element (cot / 2
weights x the element's eps or mobility, Scharfetter-Gummel along the edge), control volumes = the lumped P1 mass;
the Newton core is DriftDiffusionCore. Host numpy float64. Dimension-generic through class data and the
_window_corners / _build_geometry / _poisson_weights hooks (drift_diffusion_tet: tetrahedra)."""
import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, EPS0
from ...fem.assembly import p1_edge_weights, p1_gradients, p1_lumped_weights
from ...fem.diffusion import RING_ANGLE
from ...fem.mesher import MERGE_TOLERANCE
from .carrier_models import OPTIONAL_ARRAYS, ionization_rate, tunneling_field_factor
from .drift_diffusion import DriftDiffusionCore, sg_bernoulli
from .magnetic_transport import HallTransport
from .thermal_models import check_law_values

_NEGATIVE_WEIGHT_RTOL = 1e-9   # face coefficient below -this x the largest one counts as negative (non-Delaunay)
NODAL_OUTPUTS = ('V', 'N', 'P', 'phi_n', 'phi_p', 'E_c', 'E_v')   # per site (P1 nodal), the rest per element


class FEMDriftDiffusionSystem(DriftDiffusionCore):
    """Drift-diffusion on the nodes of the window elements of a fem TriangleMesh: sites = those nodes, faces = mesh
    edges of window elements; doping / contacts / gates per element; outputs nodal and per element (full mesh)."""

    _corners = 3                                  # nodes per element (the component axis of the unknowns stays 3)
    _local_edge_nodes = ((1, 2), (2, 0), (0, 1))  # local nodes of mesh.element_edges column k (opposite node k)
    _axes = 'xy'                                  # output vector components (E_x, J_y, ...)

    def __init__(self, mesh, label, tolerance=1e-8, max_newton_iterations=50, max_bias_step=0.1, axisymmetric=False,
                 linear_solver=None):
        super().__init__(label, tolerance, max_newton_iterations, max_bias_step, linear_solver)
        self.mesh = mesh
        self.axisymmetric = bool(axisymmetric)
        # whole rings in (r, z): every weight x 2 pi, so contact currents / gate charges are ring totals (A, C)
        self.ring_factor = RING_ANGLE if self.axisymmetric else 1.0
        self.elements, corner_nodes = self._window_corners(mesh)   # window elements (a PML ring is not solved)
        self.nodes = np.unique(corner_nodes)                    # site -> mesh node
        node_site = np.full(mesh.n_points, -1, dtype=np.int64)
        node_site[self.nodes] = np.arange(self.nodes.size)
        self.n_cells = int(self.nodes.size)
        self.element_sites = node_site[corner_nodes]            # (m, corners) site of local node k
        local_edges = mesh.element_edges[self.elements]         # (m, edges) mesh edge of local edge k
        edge_ids = np.unique(local_edges)
        edge_face = np.full(mesh.n_edges, -1, dtype=np.int64)
        edge_face[edge_ids] = np.arange(edge_ids.size)
        self.element_faces = edge_face[local_edges]             # (m, edges) face of local edge k
        self.face_lo = node_site[mesh.edges[edge_ids, 0]]       # mesh edge order: lower node first
        self.face_hi = node_site[mesh.edges[edge_ids, 1]]
        self.n_faces = int(edge_ids.size)
        tangent = mesh.points[mesh.edges[edge_ids, 1]] - mesh.points[mesh.edges[edge_ids, 0]]
        self.face_length = np.sqrt(np.einsum('fc,fc->f', tangent, tangent))   # edge length h [m] (lo -> hi)
        self.face_tangent = tangent / self.face_length[:, None]
        self._build_geometry()                                  # unit_weights, lumped, gradients, _tangent_solve
        self.cell_area = self._site_sum(self.lumped)            # control volume [m^2 per m; m^3 per ring; m^3]
        self.element_doping = np.zeros((2, mesh.n_elements))    # N_D, N_A [1/m^3] of the doping features (summed)
        self.element_auger = np.zeros((2, mesh.n_elements))     # Auger C_n, C_p [m^6/s] per mesh element
        self.saturation_inputs = np.zeros((4, mesh.n_elements))   # field_dependent_mobility v_sat,n / _p, beta_n / _p
        self._held = []          # ('contact' | 'gate', index, host bool per mesh element), later entries win shared nodes
        self.negative_faces = 0  # faces with a negative Poisson or carrier coefficient at the last set_inputs
        # stress effects (stress_effects, planar triangles; host float64 per mesh element, None: none), read by
        # set_inputs: band edge shifts (2, n) dE_c, dE_v [eV]; mobility over its unstrained value (2 carriers, n, 2, 2);
        # polarisation (2, n) [C/m^2], and whether surface charge cancels its bound charge where the polar region ends
        self.band_edge_shift = None
        self.mobility_change = None
        self.polarization = None
        self.compensated_polarization = False
        self.hall_features = []   # hall_effect (magnetic_transport): [mask per mesh element, (r_n, r_p), B (3)]

    # --- setup ------------------------------------------------------------------

    @staticmethod
    def _window_corners(mesh) -> tuple:
        """(window element indices, their (m, corners) mesh nodes): the elements outside the PML ring."""
        elements = np.flatnonzero(mesh.pml_faces == 0)
        return elements, mesh.triangles[elements]

    def _build_geometry(self):
        """Per window element: unit_weights (m, edges), the edge coefficient per unit eps / mobility; lumped (m,
        corners), the control-volume shares; gradients (m, corners, dim) of the P1 basis; _tangent_solve (m, dim,
        edges), the least-squares map of the edge projections J . t_k to the element vector J (exact for constant J).
        Here the affine P1 stiffness (cot / 2 weights) and the lumped mass, x 2 pi when axisymmetric."""
        mesh, elements = self.mesh, self.elements
        self.unit_weights = self.ring_factor * p1_edge_weights(mesh, elements, axisymmetric=self.axisymmetric)
        self.lumped = self.ring_factor * p1_lumped_weights(mesh, elements, axisymmetric=self.axisymmetric)
        self.gradients, _ = p1_gradients(mesh, elements)   # (m, 3, 2): E = -grad psi per element
        tangents = self.face_tangent[self.element_faces]   # (m, 3, 2)
        self._tangent_solve = np.linalg.solve(np.einsum('mkc,mkd->mcd', tangents, tangents),
                                              np.transpose(tangents, (0, 2, 1)))   # (m, 2, 3)

    def _poisson_weights(self, values):
        """(m, edges) Poisson coefficients [F] of the window elements from their material values {name: (m,)}: the P1
        stiffness of eps0 diag(eps_xx, eps_yy) on every window element (gates are held nodes)."""
        permittivity = EPS0 * np.stack([values['eps_dc_xx'], values['eps_dc_yy']], axis=1)
        return self.ring_factor * p1_edge_weights(self.mesh, self.elements, permittivity,
                                                  axisymmetric=self.axisymmetric)

    def _site_sum(self, local_values):
        """Per-site sum of (m, corners) element-corner values."""
        return np.bincount(self.element_sites.ravel(), np.asarray(local_values, dtype=np.float64).ravel(), self.n_cells)

    def _face_sum_of(self, local_values):
        """Per-face sum of (m, edges) element-edge values."""
        return np.bincount(self.element_faces.ravel(), np.asarray(local_values, dtype=np.float64).ravel(), self.n_faces)

    def add_doping(self, donors, acceptors):
        """Add N_D and N_A [1/m^3] per mesh element (0 outside the feature)."""
        self.element_doping[0] += np.asarray(donors, dtype=np.float64)
        self.element_doping[1] += np.asarray(acceptors, dtype=np.float64)

    def clear_doping(self):
        """Doping 0 everywhere (DriftDiffusionPhysics.set_doping adds every feature again)."""
        self.element_doping[...] = 0.0

    def set_auger(self, mask, electron_coefficient, hole_coefficient):
        """Auger coefficients C_n, C_p [m^6/s] on the masked mesh elements (a later feature takes shared elements)."""
        self.element_auger[:, np.asarray(mask, dtype=bool)] = np.array([[electron_coefficient], [hole_coefficient]],
                                                                      dtype=np.float64)

    def add_contact(self, name, mask, voltage) -> int:
        """Hold every node of the masked semiconductor elements as an ohmic contact at `voltage` [V] (a later contact or
        gate takes shared nodes); returns its index."""
        index = len(self.contact_names)
        self.contact_names.append(name)
        self.contact_voltages.append(float(voltage))
        self._held.append(('contact', index, np.asarray(mask, dtype=bool).copy()))
        return index

    def add_gate(self, name, mask, voltage, work_function_difference) -> int:
        """Hold psi = voltage - work_function_difference [V] on every node of the masked (insulating) elements."""
        index = len(self.gate_names)
        self.gate_names.append(name)
        self.gate_voltages.append(float(voltage))
        self.gate_offsets.append(float(work_function_difference))
        self._held.append(('gate', index, np.asarray(mask, dtype=bool).copy()))
        return index

    # --- inputs -------------------------------------------------------------------

    def set_inputs(self, materials, generation, thermal_voltage):
        """Per-solve inputs: materials {schema array: float64 per mesh element}, generation [1/(m^3 s)] per mesh element
        and V_T [V]; node values are semiconductor-volume means of the element values. ValueError for invalid material
        values or held regions."""
        self.vt = float(thermal_voltage)
        elements = self.elements
        values = {name: np.asarray(array, dtype=np.float64)[elements] for name, array in materials.items()}
        semiconductor_elements = values['n_intrinsic'] > 0.0
        if not semiconductor_elements.any():
            raise ValueError(f'{self.label()}: no window element has n_intrinsic > 0 (assign a semiconductor material)')
        for name in ('mobility_n', 'mobility_p', 'radiative_recombination'):
            if np.any(values[name][semiconductor_elements] < 0.0):
                raise ValueError(f'{self.label()}: {name} must be >= 0 in every semiconductor element')
        for name in ('lifetime_n', 'lifetime_p'):
            if not np.all(values[name][semiconductor_elements] > 0.0):
                raise ValueError(f'{self.label()}: {name} must be > 0 in every semiconductor element')
        self.semiconductor_elements = semiconductor_elements
        semiconductor_weight = np.where(semiconductor_elements[:, None], self.lumped, 0.0)
        semiconductor_volume = self._site_sum(semiconductor_weight)
        semiconductor = semiconductor_volume > 0.0
        safe_volume = np.where(semiconductor, semiconductor_volume, 1.0)

        def node_mean(element_values):
            """Semiconductor-volume mean at the sites (0 off the semiconductor)."""
            total = self._site_sum(semiconductor_weight * np.where(semiconductor_elements, element_values, 0.0)[:, None])
            return np.where(semiconductor, total / safe_volume, 0.0)

        self.semiconductor = semiconductor
        self.charge_fraction = semiconductor_volume / self.cell_area
        # band parameters of the node means (a heterojunction node takes the mean of both materials' chi, E_g, N_c, N_v;
        # a coupled lattice temperature: the node mean of the elements' T, the laws applied at the node)
        if self.temperature_laws:   # per element: a mean would hide a material without the coefficients
            check_law_values(values, semiconductor_elements, self.label)
        lattice = self.lattice_temperature
        self.element_temperature = self._checked_lattice_temperature(
            None if lattice is None else np.asarray(lattice)[elements], semiconductor_elements)
        self._set_bands({name: node_mean(values[name]) for name in ('n_intrinsic', *OPTIONAL_ARRAYS) if name in values},
                        semiconductor,
                        None if self.element_temperature is None else np.where(
                            semiconductor, node_mean(self.element_temperature), self.reference_temperature),
                        None if self.band_edge_shift is None else np.stack(
                            [node_mean(shift[elements]) for shift in self.band_edge_shift]))
        self.donors, self.acceptors = (node_mean(part[elements]) for part in self.element_doping)
        self.lifetime_n = np.where(semiconductor, node_mean(values['lifetime_n']), 1.0)
        self.lifetime_p = np.where(semiconductor, node_mean(values['lifetime_p']), 1.0)
        self.radiative = node_mean(values['radiative_recombination'])
        self.auger_n, self.auger_p = (node_mean(coefficients[elements]) for coefficients in self.element_auger)
        self._resolve_held(semiconductor_elements)

        self.poisson_conductance = self._face_sum_of(self._poisson_weights(values))
        # SG face coefficients d = V_T sum over the edge's elements of mu_K w_K [m^2/s] (edge-averaged FE)
        element_doping = self.element_doping[:, elements].sum(axis=0)   # N_D + N_A of doping_dependent_mobility
        self.mobility_n, self.mobility_p = self._mobility_overrides(
            *self._law_mobilities(values, semiconductor_elements, self.element_temperature), element_doping,
            semiconductor_elements, index=elements, temperature=self.element_temperature)
        self._hall = None
        if self.hall_features:
            self._refuse_scalar_mobility_features('the direction-dependent mobility of a magnetic field; drop one of '
                                                  'the features')
            if self.mobility_change is not None:
                raise ValueError(f'{self.label()}: hall_effect takes the mobility of an unstressed crystal; drop it or '
                                 'the mobility part of the stress coupling')
            hall = HallTransport(self, self.hall_features)
            self._hall = hall if hall.active else None
        self.carrier_n = self.vt * self._face_sum_of(self._carrier_weights(self.mobility_n, 0))
        self.carrier_p = self.vt * self._face_sum_of(self._carrier_weights(self.mobility_p, 1))
        self.bound_charge = self._polarization_charge(materials)
        # field_dependent_mobility: a node saturates when every semiconductor element at it has the feature (values:
        # their means); mu0 = c / (V_T sum of the edge weights), E = V_T |du| / edge length
        inputs = self.saturation_inputs[:, elements]
        covered = node_mean((inputs[0] > 0.0).astype(np.float64)) > 1.0 - 1e-12
        self.site_saturation = np.where(covered, np.stack([node_mean(row) for row in inputs]), 0.0)
        self.face_mobility_weight = self._face_sum_of(self.unit_weights)
        self.face_field_length = self.face_length
        self.negative_faces = int(sum(np.count_nonzero(face < -_NEGATIVE_WEIGHT_RTOL * max(float(np.max(face)), 0.0))
                                      for face in (self.poisson_conductance, self.carrier_n, self.carrier_p)))
        # generation of the free semiconductor elements, lumped to the nodes, per control volume
        free_weight = np.where((semiconductor_elements & ~self.contact_elements)[:, None], self.lumped, 0.0)
        element_generation = np.asarray(generation, dtype=np.float64)[elements]
        self.generation = self._site_sum(free_weight * element_generation[:, None]) / self.cell_area
        self._finish_inputs()

    # --- stress effects (stress_effects) ----------------------------------------------------------

    def _carrier_weights(self, mobility, carrier):
        """(m, edges) edge coefficients of the element mobilities [m^2/(V s)] of carrier 0 (electrons) / 1 (holes): the
        P1 stiffness, with mobility_change of the full tensor mobility x change (exact for a uniform field). ValueError
        for a tensor beside a feature that needs one mobility per element or edge."""
        if self.mobility_change is None:
            if self._hall is not None:   # the scalar part of the magnetic tensor; the rest: HallTransport.face_fluxes
                mobility = mobility * self._hall.along[carrier]
            return mobility[:, None] * self.unit_weights
        self._refuse_scalar_mobility_features('the direction-dependent mobility of a stressed crystal; drop the '
                                              'feature or the mobility part of the stress coupling')
        tensor = mobility[:, None, None] * self.mobility_change[carrier][self.elements]
        return self.ring_factor * p1_edge_weights(self.mesh, self.elements, tensor, axisymmetric=self.axisymmetric)

    def _refuse_scalar_mobility_features(self, reason):
        """ValueError for a feature that needs one mobility per element or edge ('... takes one mobility, not
        <reason>')."""
        for name, active in (('impact_ionization', bool(self.impact_features)),
                             ('field_dependent_mobility', bool(np.any(self.saturation_inputs))),
                             ('surface_mobility', bool(self.surface_mobility_features))):
            if active:
                raise ValueError(f'{self.label()}: {name} takes one mobility, not {reason}')

    def _polarization_charge(self, materials):
        """Bound charge [C/m; C] per site of the element polarisation P (stress + pyroelectric), sum over K of |K| P .
        grad phi_i (weak -div P: its sum is 0, the sheet charge P . n lies on the nodes where P ends), or None without
        one. compensated_polarization, of the stress part (planar meshes): a surface charge cancels P . n on
        every edge of the polar elements without a polar element behind it (|K| P . grad phi_k more on both nodes of an edge opposite node k)."""
        rising = self._pyroelectric_polarization(materials, self.gradients.shape[2])
        thermal = None if rising is None else self._site_sum(self.lumped.sum(axis=1)[:, None] * np.einsum(
            'mc,mkc->mk', rising[:, self.elements].T, self.gradients))
        if self.polarization is None:
            return thermal
        vector = self.polarization[:, self.elements].T
        area = self.lumped.sum(axis=1)
        local = area[:, None] * np.einsum('mc,mkc->mk', vector, self.gradients)
        if self.compensated_polarization:
            polar = np.any(vector != 0.0, axis=1)
            neighbours = np.bincount(self.element_faces[polar].ravel(), minlength=self.n_faces)
            ends = np.where(polar[:, None] & (neighbours[self.element_faces] == 1), local, 0.0)   # per local edge
            local = local.copy()
            for edge, nodes in enumerate(self._local_edge_nodes):
                local[:, nodes] += ends[:, edge, None]
        return self._site_sum(local) + (0.0 if thermal is None else thermal)

    def element_heat(self, site_heat):
        """Heat density [W/m^3] per mesh element of heat_power's site values [W/m; W]: each site's heat spread over the
        semiconductor elements around it by their lumped control-volume shares (the integral is kept)."""
        weight = np.where(self.semiconductor_elements[:, None], self.lumped, 0.0)
        volume = self.cell_area * self.charge_fraction
        density = np.where(volume > 0.0, site_heat, 0.0) / np.where(volume > 0.0, volume, 1.0)
        heat = np.zeros(self.mesh.n_elements)
        heat[self.elements] = (weight * density[self.element_sites]).sum(axis=1) / self.lumped.sum(axis=1)
        return heat

    def site_generation(self, generation):
        """Per-site generation [1/(m^3 s)] of a per-element array as set_inputs takes it (the free semiconductor
        elements lumped to their nodes, per control volume; transient generation waveforms)."""
        free_weight = np.where((self.semiconductor_elements & ~self.contact_elements)[:, None], self.lumped, 0.0)
        element_generation = np.asarray(generation, dtype=np.float64)[self.elements]
        rate = self._site_sum(free_weight * element_generation[:, None]) / self.cell_area
        return rate if self.contact_recombination is None else self.contact_recombination.free_generation(self, rate)

    # --- surfaces (surface_states) ----------------------------------------------------------------

    def _surface_facets(self, mask, outer):
        """DriftDiffusionSystem._surface_facets on the element facets (triangle edges, tetrahedron faces) between a
        selected semiconductor element and an insulator element: one entry per facet node (the node lies on the
        interface: share 1) with its P1 share of the facet area (whole rings when axisymmetric)."""
        chosen, semiconductor = mask[self.elements], self.semiconductor_elements
        insulator = ~semiconductor
        if np.any(chosen & insulator):
            insulator = chosen & insulator
        facets, nodes, areas = self._element_facets()
        count = nodes.shape[0]
        own = np.bincount(facets[chosen & semiconductor].ravel(), minlength=count)
        member = (own == 1) & (np.bincount(facets[insulator].ravel(), minlength=count) > 0)
        if outer:
            member |= (own == 1) & (np.bincount(facets.ravel(), minlength=count) == 1) & ~self._mirrored_facets(nodes)
        sites = nodes[member].ravel()
        return sites, np.full(sites.size, -1), areas[member].ravel(), np.ones(sites.size)

    def _feature_volumes(self, mask, values=None):
        """DriftDiffusionCore._feature_volumes with the lumped shares of the selected semiconductor elements."""
        selected = np.asarray(mask, dtype=bool)[self.elements] & self.semiconductor_elements
        shares = self.lumped if values is None else self.lumped * values[self.elements][:, None]
        return self._site_sum(np.where(selected[:, None], shares, 0.0))

    def _element_facets(self):
        """(facet per (element, opposite corner), (facets, corners - 1) sites, P1 area shares): the mesh edges here."""
        nodes = np.stack([self.face_lo, self.face_hi], axis=1)
        areas = np.repeat(0.5 * self.face_length[:, None], 2, axis=1)
        if self.axisymmetric:   # int r phi_i ds = L (2 r_i + r_j) / 6
            radii = self.mesh.points[self.nodes[nodes], 0]
            areas = self.ring_factor * self.face_length[:, None] * (radii + radii.sum(axis=1)[:, None]) / 6.0
        return self.element_faces, nodes, areas

    def _mirrored_facets(self, nodes):
        """bool per facet: every node on one of the mirror planes of the window edge."""
        window = np.asarray(self.mesh.window, dtype=np.float64)
        dimensions = window.size // 2
        slack = MERGE_TOLERANCE * float(np.max(window[dimensions:] - window[:dimensions]))
        points = self.mesh.points[self.nodes[nodes]]
        mirrored = np.zeros(nodes.shape[0], dtype=bool)
        for face in self.mirror_faces:
            axis = 'xyz'.index(face[0])
            plane = window[axis + (dimensions if face.endswith('hi') else 0)]
            mirrored |= np.all(np.abs(points[..., axis] - plane) <= slack, axis=1)
        return mirrored

    # --- surface (Lombardi) mobility -----------------------------------------------------------

    def _feature_faces(self, mask):
        """bool per face of a feature mask (per mesh element): the edges of its semiconductor window elements."""
        selected = np.asarray(mask, dtype=bool)[self.elements] & self.semiconductor_elements
        faces = np.zeros(self.face_lo.size, dtype=bool)
        faces[self.element_faces[selected].ravel()] = True
        return faces

    def _surface_normal_field(self, u):
        """|E| perpendicular to each edge [V/m]: the mean over its semiconductor window elements of |E_K - (E_K . t) t|
        (the exact P1 field of the element; 0 on edges of no semiconductor element)."""
        vector = -self.vt * np.einsum('mk,mkc->mc', u[self.element_sites], self.gradients)
        tangent = self.face_tangent[self.element_faces]   # (m, edges, dim)
        along = np.einsum('mc,mec->me', vector, tangent)
        normal = np.linalg.norm(vector[:, None, :] - along[..., None] * tangent, axis=2)   # no |E|^2 - (E.t)^2 cancel
        weight = np.broadcast_to(self.semiconductor_elements[:, None], normal.shape).astype(np.float64)
        counts = self._face_sum_of(weight)
        return np.where(counts > 0.0, self._face_sum_of(normal * weight) / np.maximum(counts, 1.0), 0.0)

    # --- field of a site (surface_states: field-assisted release of bulk traps) --------------------

    def site_field_faces(self, sites):
        """DriftDiffusionCore.site_field_faces on elements: (sites, faces of the semiconductor elements around them, and
        per such face the vectors w (dim, faces) [1/m] of its lower / upper site): grad psi of a site, the mean of its
        semiconductor elements weighted with their volume, is the sum over its faces of w V_T (u_hi - u_lo) (a constant
        psi has no gradient, so the differences to the neighbours are enough)."""
        touched = np.zeros(self.n_cells, dtype=bool)
        touched[sites] = True
        around = np.flatnonzero(self.semiconductor_elements & touched[self.element_sites].any(axis=1))
        corner_sites, edges = self.element_sites[around], self.element_faces[around]
        volume = self.lumped[around].sum(axis=1)
        total = np.bincount(corner_sites.ravel(), np.repeat(volume, self._corners), self.n_cells)
        faces, position = np.unique(edges, return_inverse=True)
        position = position.ravel()
        first, second = np.array(self._local_edge_nodes).T
        first_is_lo = (corner_sites[:, first] == self.face_lo[edges])[:, :, None]
        weighted = volume[:, None, None] * self.gradients[around]   # |K| grad phi of the corners
        of_hi = np.where(first_is_lo, weighted[:, second], weighted[:, first])
        of_lo = np.where(first_is_lo, weighted[:, first], weighted[:, second])
        vectors = [np.stack([np.bincount(position, part[:, :, axis].ravel(), faces.size)
                             for axis in range(part.shape[2])]) for part in (of_hi, -of_lo)]
        return sites, faces, vectors[0] / total[self.face_lo[faces]], vectors[1] / total[self.face_hi[faces]]

    def site_field(self, data, u):
        """(gradient (dim, sites of the mesh), |grad psi| [V/m] per site) of site_field_faces data."""
        sites, faces, at_lo, at_hi = data
        lo, hi = self.face_lo[faces], self.face_hi[faces]
        step = self.vt * (u[hi] - u[lo])
        gradient = np.stack([np.bincount(lo, lower * step, self.n_cells) + np.bincount(hi, upper * step, self.n_cells)
                             for lower, upper in zip(at_lo, at_hi)])
        return gradient, np.sqrt(np.sum(gradient[:, sites] ** 2, axis=0))

    def _along_field(self, data, gradient):
        """DriftDiffusionCore._along_field of the element means."""
        _, faces, at_lo, at_hi = data
        return tuple(self.vt * np.einsum('df,df->f', gradient[:, side[faces]], vectors)
                     for side, vectors in ((self.face_lo, at_lo), (self.face_hi, at_hi)))

    # --- element-based field generation ---------------------------------------------------

    def _element_incidence(self, chosen):
        """Nodes and edges of the window elements `chosen`: their sites and faces, per local edge the lo / hi local
        nodes (one-hot (m, edge, node)), and the ordered (row node, column node) pairs of different nodes with the face
        between them (every node pair of a simplex is an edge: _ELEMENT_FIELD_BLOCKS) and whether the row node is its
        lower site."""
        sites, faces = self.element_sites[chosen], self.element_faces[chosen]
        # local edge k joins local nodes _local_edge_nodes[k]; which of them is the face's lower site
        first, second = np.array(self._local_edge_nodes).T
        first_is_lo = sites[:, first] == self.face_lo[faces]
        lo_local = np.where(first_is_lo, first, second)
        hi_local = np.where(first_is_lo, second, first)
        nodes = np.arange(self._corners)
        pair_rows, pair_columns = np.nonzero(~np.eye(self._corners, dtype=bool))
        edge_of_pair = np.full((self._corners, self._corners), -1)
        edge_of_pair[first, second] = np.arange(first.size)
        edge_of_pair[second, first] = np.arange(first.size)
        pair_edges = edge_of_pair[pair_rows, pair_columns]
        return {'sites': sites, 'faces': faces,
                'lower': (lo_local[:, :, None] == nodes).astype(np.float64),
                'upper': (hi_local[:, :, None] == nodes).astype(np.float64),
                'pair_rows': pair_rows, 'pair_columns': pair_columns, 'pair_faces': faces[:, pair_edges],
                'pair_is_lo': lo_local[:, pair_edges] == pair_rows}

    def _prepare_field_generation(self):
        """Element data of impact_ionization / band_to_band_tunneling (None without): element-based on triangles (the
        tensor meshes' edge-based form counts each edge's own projection of E and J, which depends on the edge
        directions here). Per selected semiconductor window element: its sites and faces, per local edge the lo / hi
        local nodes (one-hot), 1 / length, the corner weights (the lumped control-volume shares; 0 at a node held by a
        contact, which keeps contact_currents exact face sums), the P1 gradients, the least-squares edge map, the
        mobilities and the model coefficients (0 on elements of the other feature)."""
        self._impact = self._tunneling = None
        self._element_field = None
        if not (self.impact_features or self.tunneling_features):
            return
        elements = self.elements
        selected = np.zeros(elements.size, dtype=bool)
        impact = tunneling = None
        if self.impact_features:
            impact = np.zeros((6, elements.size))   # a_n, b_n, a_p, b_p, field exponent k, exponent m
            for mask, model, coefficients in self.impact_features:
                where = np.asarray(mask, dtype=bool)[elements]
                self._write_impact_coefficients(impact, where, model, coefficients, self.element_temperature)
                selected |= where
        if self.tunneling_features:
            tunneling = np.zeros((3, elements.size))   # A, B, P
            for mask, prefactor, field, power in self.tunneling_features:
                where = np.asarray(mask, dtype=bool)[elements]
                tunneling[:, where] = np.array([prefactor, field, power])[:, None]
                selected |= where
        chosen = np.flatnonzero(selected & self.semiconductor_elements)
        if not chosen.size:
            return
        free = (self.semiconductor & ~self.contact_cells).astype(np.float64)
        incidence = self._element_incidence(chosen)
        self._element_field = {
            **incidence,
            'inverse_length': 1.0 / self.face_length[incidence['faces']],
            'weights': self.lumped[chosen] * free[incidence['sites']],
            'gradients': self.gradients[chosen],
            'tangent_solve': self._tangent_solve[chosen],
            'mobility': (self.mobility_n[chosen], self.mobility_p[chosen]),
            'impact': None if impact is None else impact[:, chosen],
            'tunneling': None if tunneling is None else tunneling[:, chosen],
        }

    def _element_field_terms(self, u, n, p, terms, jacobian=True):
        """DriftDiffusionCore._element_field_terms on triangles. Per element K: E_K = -V_T sum_k u_k grad phi_k (exact
        P1 gradient); impact ionisation G_K = alpha_n(|E_K|) |F_n,K| + alpha_p(|E_K|) |F_p,K| with F the element's
        particle flux density vector from its three SG edge terms (the least-squares map of the outputs' currents),
        -G_K x weight_k to each corner; band-to-band tunnelling A h(|E_K|) D_k x weight_k with each corner's own D.
        The derivatives are exact (through the P1 gradient, the edge map, the SG terms incl. degeneracy and the
        field_dependent_mobility factor)."""
        data = self._element_field
        sites, weights, gradients = data['sites'], data['weights'], data['gradients']
        vt, scale, cells = self.vt, self.scale, self.n_cells
        count = sites.shape[0]
        vector = -vt * np.einsum('mk,mkc->mc', u[sites], gradients)   # E_K [V/m]
        field = np.sqrt(np.einsum('mc,mc->m', vector, vector))
        live = field > 0.0
        # d|E_K| / du_j = -V_T (E . grad phi_j) / |E| (0 at E = 0)
        field_du = np.where(live[:, None], -vt * np.einsum('mc,mjc->mj', vector, gradients)
                            / np.where(live, field, 1.0)[:, None], 0.0)
        corners = self._corners
        node_source = np.zeros((count, corners))
        local = np.zeros((count, corners, corners, 3)) if jacobian else None   # [element, row, column node, component]
        if data['impact'] is not None:
            a_n, b_n, a_p, b_p, power, exponent = data['impact']
            alpha_n, dalpha_n = ionization_rate(field, a_n, b_n, power, exponent)
            alpha_p, dalpha_p = ionization_rate(field, a_p, b_p, power, exponent)
            unit_n, unit_p = self._unit_fluxes(u, n, p, terms)
            faces, lower, upper, solve = data['faces'], data['lower'], data['upper'], data['tangent_solve']
            rate = np.zeros(count)
            rate_derivative = np.zeros((count, corners, 3)) if jacobian else None   # d G_K / d(node, component)
            for alpha, dalpha, mobility, (q, d_lo, d_hi, d_du), component in (
                    (alpha_n, dalpha_n, data['mobility'][0], unit_n, 1),
                    (alpha_p, dalpha_p, data['mobility'][1], unit_p, 2)):
                coefficient = vt * mobility[:, None] * data['inverse_length']   # flux density per unit q, per edge
                flux = np.einsum('mce,me->mc', solve, coefficient * q[faces])   # scaled 1/(m^2 s)
                magnitude = np.sqrt(np.einsum('mc,mc->m', flux, flux))
                rate += alpha * magnitude
                if not jacobian:
                    continue
                present = magnitude > 0.0
                slope = np.where(present[:, None], np.einsum('mc,mce->me', flux, solve) * coefficient
                                 / np.where(present, magnitude, 1.0)[:, None], 0.0)   # d|F| / dq_e
                weight = alpha[:, None] * slope
                rate_derivative[:, :, 0] += ((dalpha * magnitude)[:, None] * field_du
                                             + np.einsum('me,mej->mj', weight * d_du[faces], upper - lower))
                rate_derivative[:, :, component] += (np.einsum('me,mej->mj', weight * d_lo[faces], lower)
                                                     + np.einsum('me,mej->mj', weight * d_hi[faces], upper))
            node_source -= weights * rate[:, None]
            if jacobian:
                local -= weights[:, :, None, None] * rate_derivative[:, None, :, :]
        if data['tunneling'] is not None:
            prefactor, field_b, power = data['tunneling']
            factor, dfactor = tunneling_field_factor(field, field_b, power)
            ratio, dratio_dn, dratio_dp = self._tunneling_ratio(n, p, terms)
            strength = weights * prefactor[:, None]
            node_source += strength * factor[:, None] * ratio[sites] / scale
            if jacobian:
                local[..., 0] += ((strength * ratio[sites] / scale)[:, :, None]
                                  * (dfactor[:, None] * field_du)[:, None, :])
                diagonal = np.arange(corners)
                local[:, diagonal, diagonal, 1] += strength * factor[:, None] * dratio_dn[sites]
                local[:, diagonal, diagonal, 2] += strength * factor[:, None] * dratio_dp[sites]
        flat_sites = sites.ravel()
        source = np.bincount(flat_sites, node_source.ravel(), cells)
        if not jacobian:
            return source, None, None, None
        diagonal = np.arange(corners)
        own = tuple(np.bincount(flat_sites, local[:, diagonal, diagonal, component].ravel(), cells)
                    for component in range(3))
        values = local[:, data['pair_rows'], data['pair_columns'], :]   # (m, ordered pairs, 3 components)
        is_lo, pair_faces, n_faces = data['pair_is_lo'], data['pair_faces'].ravel(), self.face_lo.size
        lower_rows = tuple(np.bincount(pair_faces, np.where(is_lo, values[..., component], 0.0).ravel(), n_faces)
                           for component in range(3))
        upper_rows = tuple(np.bincount(pair_faces, np.where(is_lo, 0.0, values[..., component]).ravel(), n_faces)
                           for component in range(3))
        return source, own, lower_rows, upper_rows

    def tunneling_exchange(self, u):
        """DriftDiffusionCore.tunneling_exchange with the element fields."""
        data = self._element_field
        if data is None or data['tunneling'] is None:
            return None
        prefactor, field_b, power = data['tunneling']
        field = self.vt * np.sqrt(np.sum(np.einsum('mk,mkc->mc', u[data['sites']], data['gradients']) ** 2, axis=1))
        strength = data['weights'] * (prefactor * tunneling_field_factor(field, field_b, power)[0])[:, None]
        return np.bincount(data['sites'].ravel(), strength.ravel(), self.n_cells)

    def _resolve_held(self, semiconductor_elements):
        """contact / gate index per site from the held element masks in feature order (later ones win shared nodes);
        contact_elements = the semiconductor elements of the contacts."""
        contact_index = np.full(self.n_cells, -1, dtype=np.int64)
        gate_index = np.full(self.n_cells, -1, dtype=np.int64)
        self.contact_elements = np.zeros(self.elements.size, dtype=bool)
        for kind, index, mask in self._held:
            selected = mask[self.elements]
            if kind == 'contact':
                selected &= semiconductor_elements
                self.contact_elements |= selected
                sites = np.unique(self.element_sites[selected])
                contact_index[sites], gate_index[sites] = index, -1
            else:
                if np.any(selected & semiconductor_elements):
                    raise ValueError(f"{self.label()}: gate '{self.gate_names[index]}' selects semiconductor elements "
                                     '(n_intrinsic > 0); a gate is an electrode on an insulator (use an ohmic contact '
                                     'on a semiconductor)')
                sites = np.unique(self.element_sites[selected])
                gate_index[sites], contact_index[sites] = index, -1
        for index, name in enumerate(self.contact_names):
            if not np.any(contact_index == index):
                raise ValueError(f"{self.label()}: ohmic contact '{name}' holds no semiconductor element (n_intrinsic "
                                 '> 0); select elements of a semiconductor material')
        self.contact_index, self.gate_index = contact_index, gate_index
        self.contact_cells = contact_index >= 0
        self.gate_cells = gate_index >= 0

    # --- outputs --------------------------------------------------------------------

    def outputs(self) -> tuple:
        """(nodal, element) float64 arrays of the last solve on the full mesh: nodal NODAL_OUTPUTS (0 on nodes
        of no window element); per element E, Jn, Jp, J (x, y), net_doping, space_charge and recombination (0 off the
        window / semiconductor elements; J from the element's own Scharfetter-Gummel edge currents)."""
        mesh = self.mesh
        state = self._require_state()
        site_values = self.site_outputs()
        psi, electrons, holes = site_values['V'], site_values['N'], site_values['P']
        nodal = {}
        for name in NODAL_OUTPUTS:
            nodal[name] = np.zeros(mesh.n_points)
            nodal[name][self.nodes] = site_values[name]
        more = {**({} if self.geiger is None else self.geiger.report.fields()), **self.bulk_trap_fields()}
        for name, values in more.items():
            nodal[name] = np.zeros(mesh.n_points)
            nodal[name][self.nodes] = values

        sites, semiconductor = self.element_sites, self.semiconductor_elements
        field = -np.einsum('mk,mkc->mc', psi[sites], self.gradients)
        d_n, d_p = self.face_arguments()
        (bn_plus, bn_minus), (bp_plus, bp_minus) = sg_bernoulli(d_n[self.element_faces], d_p[self.element_faces])
        lo, hi = self.face_lo[self.element_faces], self.face_hi[self.element_faces]
        length = self.face_length[self.element_faces]
        # particle flux densities along t (lo -> hi) of the element's own SG currents (x the edge's field_dependent_mobility
        # factor); J_n = -q F_n, J_p = q F_p
        factor_n, factor_p = (factor[self.element_faces] for factor in self.face_mobility_factors())
        if self.statistics.tau is not None:   # local temperature: the terms take n tau (_face_carriers)
            electrons, holes = electrons * self.statistics.tau, holes * self.statistics.tau
        flux_n = (self.vt * self.mobility_n[:, None] * factor_n * (electrons[lo] * bn_minus - electrons[hi] * bn_plus)
                  / length)
        flux_p = self.vt * self.mobility_p[:, None] * factor_p * (holes[lo] * bp_plus - holes[hi] * bp_minus) / length
        current_n = -ELEMENTARY_CHARGE * np.einsum('mck,mk->mc', self._tangent_solve, flux_n)
        current_p = ELEMENTARY_CHARGE * np.einsum('mck,mk->mc', self._tangent_solve, flux_p)
        if self.mobility_change is not None:   # J = mu0 (mu / mu0) . G, G the driving force of the edge terms
            change_n, change_p = (change[self.elements] for change in self.mobility_change)
            current_n = np.einsum('mcd,md->mc', change_n, current_n)
            current_p = np.einsum('mcd,md->mc', change_p, current_p)
        if self._hall is not None:   # J = T J0 (magnetic_transport)
            current_n = np.einsum('mcd,md->mc', self._hall.tensor[0], current_n)
            current_p = np.einsum('mcd,md->mc', self._hall.tensor[1], current_p)
        rate, _, _ = self._recombination(state[:, 1], state[:, 2], weight=self.semiconductor.astype(np.float64),
                                         terms=self._carrier_terms(state[:, 1], state[:, 2]))
        if self._has_field_source():   # + band-to-band tunnelling - impact ionisation, per semiconductor volume
            fraction = np.where(self.charge_fraction > 0.0, self.charge_fraction, 1.0)
            rate = rate + self.field_generation() / (fraction * self.scale)
        lumped = self.lumped
        # element R = lumped-weighted mean of the node rates: its integral is the sum the continuity rows use
        recombination = np.where(semiconductor, (lumped * rate[sites]).sum(axis=1) / lumped.sum(axis=1), 0.0)
        # space charge: the element's own doping + the node means of P - N and of the ionisation deficit (N_D+ - N_A-)
        # - (N_D - N_A) (0 with full ionisation), by the lumped shares: its integral is the charge of the Poisson rows
        node_charge = site_values['charge_density'] - self.doping
        share = lumped / lumped.sum(axis=1)[:, None]
        element_density = np.where(semiconductor, (share * node_charge[sites]).sum(axis=1), 0.0)
        if self.bulk_trap_features:   # the traps of a feature in its own elements alone
            for feature, _, charge in self.surfaces.bulk_charges(self, self.trap_occupation):
                element_density += np.where(semiconductor & feature.mask[self.elements],
                                            (share * charge[sites]).sum(axis=1) / ELEMENTARY_CHARGE, 0.0)
        doping = np.where(semiconductor, self.element_doping[0, self.elements] - self.element_doping[1, self.elements],
                          0.0)
        local = {'net_doping': doping, 'space_charge': ELEMENTARY_CHARGE * (element_density + doping),
                 'recombination': recombination * self.scale}
        for axis, name in enumerate(self._axes):   # E, Jn, Jp, J per component
            local.update({f'E_{name}': field[:, axis], f'Jn_{name}': current_n[:, axis],
                          f'Jp_{name}': current_p[:, axis], f'J_{name}': current_n[:, axis] + current_p[:, axis]})
        element = {}
        for name, values in local.items():
            element[name] = np.zeros(mesh.n_elements)
            element[name][self.elements] = np.where(semiconductor | name.startswith('E_'), values, 0.0)
        return nodal, element
