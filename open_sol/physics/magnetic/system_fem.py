"""MagneticFEMSystem: 2D magnetostatics of A (planar A_z [T m], axisymmetric A_phi [T m]) on a triangle mesh:
Lagrange P1 / P2 on the window elements in B-space (fem.magnetostatics), Dirichlet faces on
the window edge, the axis A = 0, held elements, the external field as nodal Dirichlet values; linear per-axis nu with a
remanence load, or isotropic saturating curves nu(|B|); the minimum of the convex energy W(a) = int w(B) dV - loads . a
by exact-tangent Newton with an Armijo line search on W (one linear solve without saturating elements), each step
solved by the 'linear' role runtime on the run backend. Open space beyond window faces by the dense FEM-BEM Steklov
block (set_bem_exterior; planar and axisymmetric). Host float64 numpy, scipy inside functions."""
# BEM exterior (planar A_z; fem.bem_coupling has the block's formulation): int H . B(v) dV - int J v dV = -oint H_t v ds
# with H_t = H . (n turned by +90 deg) on the window edge, n outward. H_t is continuous and the outside is air: -H_t =
# (1 / mu0) dA/dn of the outside, so the exterior coefficient is c = 1 / mu0 and a(A, v) + c <D A, v> = loads, whatever
# lies inside Gamma (iron, saturation, a magnet: its remanence load is an element integral and only the total H_t meets
# Gamma). W gains c A . D A / 2.
# Net current I [A] of the window (the J load's sum; neutral blocks, i.e. no odd image plane): Ampere fixes the flux
# int dA/dn ds = -mu0 I into the outside, so the load gains -I e (e = ExteriorBlock.equilibrium): exact for the
# block's trace space, the sum of all loads is then 0. Far away A = -(mu0 / 2 pi) N I ln(r / 1 m), N I with the image
# planes' currents.
# Level: a neutral block has the constants in its kernel. Unless a held region fixes A, one trace dof is pinned during
# the solve and the far constant A_inf = e . (A - g) - mu0 I rho (rho = ExteriorBlock.robin) subtracted afterwards, so
# A counts from 0 at 1 m distance (no net current: from 0 at infinity). The coil matrix always counts from there.
# Closed exterior (return_distance R; the AC and transient types, whose net current follows from the solve): the far
# potential vanishes at R, e . (A - g) - mu0 I rho_R = 0 with rho_R = rho + N ln(R / 1 m) / 2 pi, so the current
# returns there. With I eliminated the outside is D' = D + e e^T / rho_R in place of D: symmetric, positive definite
# for R outside the unfolded window (its circumradius bounds the logarithmic capacity), no load, pin or level shift, and
# I = e . (A - g) / (mu0 rho_R). R = 1 m is the level above; R -> infinity suppresses the net current. Outside energy
# c (A - g) . D' (A - g) / 2, out to R. A held region counts its value from the return and may carry net current. The
# applied g is 0 on the window's centre (or the plane): a passive conductor sees E = -j omega A, so its level counts.
# Applied field B0 at infinity: g = B_x (y - c_y) - B_y (x - c_x) is harmonic, the outside carries A - g and the load
# gains c (D g + int dg/dn v ds); no window face is held.
# Outside energy (stored_energy, the drawn share beside image planes): c ((A - g) . D (A - g) + (mu0 I)^2 rho) / 2, of
# the scattered field A - g and with a net current out to r = 1 m; then W_total = flux linkage x I / 2 holds exactly.
# Axisymmetric A_phi: B = (-dA/dz, (1 / r) d(r A)/dr), so per radian int H . B(v) r dr dz - int J v r dr dz =
# -oint H_t v r ds with -mu0 H_t = t = (1 / r) d(r A)/dn = n_r B_z - n_z B_r of the outside, and -t = D A with the
# vector-potential block of fem.bem_coupling (per radian): again a(A, v) + c <D A, v> = loads, c = 1 / mu0. Gamma is
# x_hi and the exterior y faces (x_lo is the axis, A = 0: it must lie at r = 0); image planes z = const only, A = 0 odd
# (-1), symmetry even (+1). Every ring current closes on itself: the outside field is a dipole's or weaker, so there is
# no net current, far level, pin or return distance (refused), and the outside energy c (A - g) . D (A - g) / 2 is that
# of all space. The AC and transient types take this block as it is (closed_exterior returns it: anchored, no
# equilibrium, so closed_net_current is 0). Applied axial field: g = B_z r / 2, t_g = B_z n_r (only x_hi loads): c (D g
# + int t_g v r ds).
from dataclasses import replace

import numpy as np

from ...core.backend import array_module, sparse_module, to_host
from ...core.constants import MU0
from ...core.damped_iteration import DampingSettings
from ...core.model_check import STRICT
from ...fem.assembly import assemble_edge_load, assemble_load, nodal_average, pattern_sum
from ...fem.diffusion import floating_region_count, ring_dof_locations, window_face_edges
from ...fem.dissection import expect_order, solved_rows
from ...fem.dofs import lagrange_dofs
from ...fem.elasticity import CENTROID, local_dof_points
from ...fem.elements import lagrange_basis
from ...fem.fixed_pattern import FixedPatternCsr
from ...fem.magnetostatics import (assemble_curl_tangent, curl_quadrature, curl_tangent_blocks, curl_vector,
                                   element_integrals, local_flux_density, quadrature_flux_density, quadrature_integral,
                                   quadrature_values)
from ...fem.mesher import window_inset
from ...fem.sampling import evaluate
from .materials import check_vacuum_layer

FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
ARMIJO_FRACTION = 1e-4                      # sufficient decrease of W per unit of the predicted R . delta
MIN_STEP = DampingSettings.min_relaxation   # smallest line-search step before the loop gives up
ENERGY_ROUNDING = 1e-12                     # relative slack of the energy test (round-off of W near the minimum)
DEFAULT_RETURN_DISTANCE = 1.0               # [m] of a planar closed exterior (the feature's default)


# ---- BEM exterior, shared with magnetic_fields_transient (module header) ----
def exterior_return_distance(value, axisymmetric, label):
    """Return distance [m] of a closed exterior (None: DEFAULT_RETURN_DISTANCE); None in axisymmetric geometry, where
    no net current exists (module header). ValueError for a value that is not finite and > 0, or any value there."""
    if axisymmetric:
        if value is not None:
            raise ValueError(f'{label}: an axisymmetric BEM exterior has no return distance (every ring current closes '
                             f'on itself, no net current leaves the model), got {value!r}')
        return None
    distance = DEFAULT_RETURN_DISTANCE if value is None else float(value)
    if not (np.isfinite(distance) and distance > 0.0):
        raise ValueError(f'{label}: return_distance must be finite and > 0 m, got {value!r}')
    return distance


def check_ring_exterior(faces, window, label) -> None:
    """ValueError unless the exterior `faces` of an axisymmetric (r, z) window are x_hi and any y faces and the window
    starts on the axis (module header)."""
    from ...fem.bem_coupling import on_axis
    if not on_axis(window):
        raise ValueError(f'{label}: an axisymmetric BEM exterior needs a window that starts on the axis r = 0, got r = '
                         f'{float(window[0]):g} m')
    if 'x_lo' in faces or 'x_hi' not in faces:
        raise ValueError(f'{label}: the axisymmetric BEM exterior needs the cylinder x_hi (r = const is no mirror '
                         'plane) and takes y_lo / y_hi, not the axis x_lo; got ' + ', '.join(faces))


def closed_exterior(block, window, distance, label):
    """The closed form D + e e^T / rho_R of a neutral ExteriorBlock at return distance `distance` [m]: positive
    definite, `robin` rho_R (R outside the circle about the unfolded window (x0, y0, x1, y1), else ValueError: rho_R >
    0), equilibrium e kept; an anchored block (an insulation plane, axisymmetric: distance None) is returned as it
    is."""
    if not block.neutral:
        return block
    x0, y0, x1, y1 = (float(value) for value in window[:4])
    sizes = [x1 - x0, y1 - y0]
    for face, _ in block.planes:   # neutral: even planes, each doubles the window
        sizes['xy'.index(face[0])] *= 2.0
    radius = 0.5 * float(np.hypot(*sizes))
    if not distance > radius:
        raise ValueError(f'{label}: return_distance {distance:.4g} m lies inside the model: a net current can return '
                         f'only outside the circle about the window (radius {radius:.4g} m, the mirror images '
                         'included). Raise return_distance')
    robin = block.robin + 2 ** len(block.planes) * float(np.log(distance)) / (2.0 * np.pi)
    if not robin > 0.0:
        raise RuntimeError(f'{label}: the return impedance rho = {robin:.3g} is not positive')
    unit = np.outer(block.equilibrium, block.equilibrium)
    unit /= robin
    unit += block.unit
    return replace(block, unit=unit, anchors=True, neutral=False, row_sums=None, robin=robin)


def closed_net_current(block, trace):
    """Net current [A] of the drawn window that returns at the return distance of a closed_exterior block, from A - g on
    its trace dofs; 0 with an insulation plane (its image returns it) and in axisymmetric geometry."""
    return 0.0 if block.equilibrium is None else (block.equilibrium @ trace) / (MU0 * block.robin)


def exterior_incident(faces, planes, flux, dofs, positions, face_edges, centred, label, axisymmetric=False) -> tuple:
    """(reference point c, g = B_x (y - c_y) - B_y (x - c_x) on the trace dofs `positions` of `dofs`, load (n_dofs,)
    int dg/dn v ds over the exterior `faces`, without the factor 1 / mu0) of the applied field flux = (B_x, B_y) at
    infinity. planes {face: sign of A} of the other window faces: ValueError when the field does not fit one, c by them;
    centred: c on the window's centre instead of its lower corner where they leave it free (closed exterior: the field
    returns alike on every side). face_edges(face) -> mesh edges. axisymmetric: g = B_y r / 2 and the load int (1 / r)
    d(r g)/dn v r ds (module header)."""
    from .mirror_fields import check_external_field, reference_point
    planes = {face: int(sign) for face, sign in planes.items()}
    B_x, B_y = flux
    check_external_field(planes, (B_x, B_y), 'vector_2d', label)
    x0, y0, x1, y1 = (float(value) for value in dofs.mesh.window[:4])
    free = (0.5 * (x0 + x1), 0.5 * (y0 + y1)) if centred else (x0, y0)
    origin = tuple(reference_point(planes, ((x0, x1), (y0, y1)), free))
    points = dofs.dof_points()[positions]
    if axisymmetric:
        load = np.zeros(dofs.n_dofs)
        for face in faces:   # t_g = B_y n_r
            if face[0] == 'x' and B_y != 0.0:
                load += assemble_edge_load(dofs, face_edges(face), B_y if face.endswith('hi') else -B_y,
                                           axisymmetric=True)
        return origin, 0.5 * B_y * points[:, 0], load
    incident = B_x * (points[:, 1] - origin[1]) - B_y * (points[:, 0] - origin[0])
    load = np.zeros(dofs.n_dofs)
    for face in faces:   # dg/dn, grad g = (-B_y, B_x)
        slope = (-B_y if face[0] == 'x' else B_x) * (1.0 if face.endswith('hi') else -1.0)
        if slope != 0.0:
            load += assemble_edge_load(dofs, face_edges(face), slope)
    return origin, incident, load


class MagneticFEMSystem:
    """Magnetostatics of one TriangleMesh: `values` = A in the full-mesh numbering (nodes, then n_points + edge for
    P2; the PML layer ring holds the window field at the clamped position), `dofs` the window-element map, `blocks` its
    cached curl quadrature. The owner sets faces / held regions / the external field and the materials (set_materials),
    then solve(current density per element). Integrals are per radian when axisymmetric."""

    def __init__(self, mesh, order, axisymmetric, label, linear_solver=None, backend='cpu',
                 anchor_text='magnetic insulation face, held potential or external field', remedy_text='',
                 model_check=lambda: STRICT):
        from ...solvers.diffusion_direct import DiffusionDirectSolver
        from ...solvers.sparse_direct import SparseDirectSolver
        if order not in (1, 2):
            raise ValueError(f'{label()}: element order must be 1 or 2, got {order!r}')
        if linear_solver is None:   # scripts: the triangle Automatic
            linear_solver = SparseDirectSolver(backend=backend)
        if isinstance(linear_solver, SparseDirectSolver):
            linear_solver = DiffusionDirectSolver(linear_solver)
        if getattr(linear_solver, 'backend', backend) != backend:
            raise ValueError(f'{label()}: the linear solver runs on the {linear_solver.backend} backend, the mesh on '
                             f'the {backend} one')
        linear_solver.label = label
        self.linear_solver = linear_solver
        self.mesh = mesh
        self.order = int(order)
        self.geometry_order = 1 if self.order == 1 else 2   # D6: isoparametric P2 on curved elements
        self.axisymmetric = bool(axisymmetric)
        self.backend = backend
        self.label = label
        self._model_check = model_check   # () -> the ModelCheck of the solver's domain
        self.anchor_text = anchor_text
        self.remedy_text = remedy_text
        self.full = lagrange_dofs(mesh, self.order, geometry_order=self.geometry_order)
        self.element_map = lagrange_dofs(mesh, 0, geometry_order=self.geometry_order)
        self.window_elements = mesh.pml_faces == 0
        self.dofs = lagrange_dofs(mesh, self.order, self.window_elements, geometry_order=self.geometry_order)
        self._window_index = np.searchsorted(self.full.global_ids, self.dofs.global_ids)   # dofs -> full numbering
        self.exterior = None          # fem.bem_coupling.ExteriorBlock of open space beyond window faces, or None
        self._exterior_setup = None   # (faces, max_boundary_dofs) of set_bem_exterior
        self._return_distance = None  # [m] of a closed exterior (set_bem_exterior), None: the net-current load
        self._exterior_positions = None   # window dof of every trace dof of the block
        self._incident = None         # (applied potential g on the trace dofs, its load (n_dofs,)), None without
        self._pin = None              # trace dof held during a solve whose level nothing else fixes
        self.net_current = 0.0        # [A] sum of the J load of the last _loads (the drawn window's; planar)
        self.infinite = None          # fem.infinite_elements.InfiniteElementMap of an infinite-element layer, or None
        self._background = None       # (lift, load) of the applied field with infinite elements (cached)
        self._set_blocks()
        self.values = np.zeros(self.full.n_dofs)
        self.started = False          # values hold a solution (or a seeded one): Newton starts from them
        self._tolerance = window_inset(mesh.window)   # points this close to the axis lie on it
        # conditions (later ones win shared dofs: faces < external field < held elements < the axis)
        # 'dirichlet' (A = 0), 'natural' (symmetry), 'periodic' (natural, tied to its image: add_periodic_pairs) or
        # 'exterior' (natural, open space beyond it: set_bem_exterior)
        self.face_kinds = dict.fromkeys(FACES, 'dirichlet')
        self.external_field = None    # (B_x, B_y) [T]
        self.external_faces = ()      # window faces holding the external potential (not the mirror planes)
        self.external_origin = None   # reference point (x, y) [m] of the external potential (mirror_fields)
        self.held = []                # (host bool element mask, held value: planar A, axisymmetric psi = r A)
        self._pairs = []              # (destination dofs, source dofs, sign) of the periodic / sector conditions
        self.periodic = None          # fem.periodic_constraints.PeriodicConstraints of every pair, None: none
        self.reduction = None         # its MasterSlaveReduction of the free dofs (None: x_free solved directly)
        # materials (set_materials): per-axis linear nu, remanence, saturating curves per element
        self.reluctivity = None       # float64 (n_elements, 2) [m/H]
        self.remanence = None         # float64 (n_elements, 2) [T] or None
        self.curves = ()              # callables (|B| (k, q), mesh elements (k,)) -> (nu, nu_d, w)
        self.curve_index = np.full(mesh.n_elements, -1, dtype=np.int64)
        self.magnet = None            # magnet_law.MagnetLaw of the nonlinear magnets (rows: magnet_row), else None
        self.magnet_row = np.full(mesh.n_elements, -1, dtype=np.int64)
        self.operator_dirty = True    # constraints changed
        self._free = self._fixed = self._fixed_values = None
        self._remanence_load = np.zeros(self.dofs.n_dofs)
        self._linear_matrix = None    # assembled K of a model without saturating elements (factor kept)
        self.surface_matrix = None    # constant CSR (n_dofs, n_dofs) of thin gaps (thin_layers.gap_matrix) or None
        self._surface_free = None     # (free dofs, its free-free CSR) of the Newton tangent
        self._tangent_pattern = None  # (blocks, free, FixedPatternCsr, constant data) of the Newton tangent
        self._ring = None
        self._state = None            # (B, D or None, H_curve, w) point lists of the last solve
        self.n_solves = 0
        self.n_runs = 0               # Newton loops
        self.total_iterations = 0
        self.total_backtracks = 0
        self.n_unconverged = 0
        self.last_iterations = 0
        self.last_residuals = []      # max |R_free| / scale per iterate of the last Newton loop (initial first)
        self.last_energies = []       # W per iterate of the last Newton loop
        self.last_warning = None

    def _set_blocks(self) -> None:
        """The curl quadrature (mapped on an infinite-element layer) and its mesh-constant integrals (read-only)."""
        self.blocks = curl_quadrature(self.dofs, self.axisymmetric, self.infinite)
        count = self.mesh.n_elements
        self.element_measure = element_integrals(self.blocks, [np.ones(block.weights.shape) for block in self.blocks],
                                                 count)   # int dV per element (per radian when axisymmetric)
        self.element_area = element_integrals(self.blocks, [1.0 / block.points[..., 0] if self.axisymmetric
                                                            else np.ones(block.weights.shape) for block in self.blocks],
                                              count)      # plain x-y / r-z area
        for array in (self.element_measure, self.element_area):
            array.flags.writeable = False

    # ---- conditions ----
    def set_infinite_elements(self, mapping) -> None:
        """Make the mapping's layer elements an infinite-element layer (fem.infinite_elements: mapped curl blocks, its
        outside elements held at 0 = the far field). Air only there (set_materials / solve refuse anything else); with
        an external field the unknown is the total A in the inner region and the reduced A - A_ext in the layer
        (background_terms). One layer per system."""
        if self.periodic is not None:
            raise ValueError(f'{self.label()}: infinite elements beside a periodic / sector condition are not supported')
        if self.infinite is not None:
            raise ValueError(f'{self.label()}: one infinite-element layer per physics (select every part of it in one '
                             'feature)')
        if self._exterior_setup is not None:
            raise ValueError(f'{self.label()}: a BEM exterior and infinite elements are two open boundaries; keep one')
        if mapping.dimensions != 2:
            raise ValueError(f'{self.label()}: a 2D model needs a 2D infinite-element map')
        self.infinite = mapping
        self._set_blocks()
        self._tangent_pattern = None
        self._background = None
        self.operator_dirty = True

    def set_bem_exterior(self, faces, max_boundary_dofs=None, return_distance=None) -> None:
        """Unbounded air beyond the window faces `faces` (module header; axisymmetric: x_hi and any y faces, never the
        axis x_lo): the dense Steklov block of fem.bem_coupling at coefficient 1 / mu0 on their dofs, built at the next
        assembly (refused above max_boundary_dofs dofs, None: bem_coupling.MAX_BOUNDARY_DOFS, or the free host memory)
        and kept while the other faces keep their kind. Those are infinite planes by images, one per axis at most: A = 0
        odd (-1), symmetry even (+1). An external field applies at infinity. Once per system; not beside infinite
        elements or a periodic / sector condition; the faces take no other condition. return_distance [m]: the closed
        exterior (module header: A = 0 at that distance, the net current an outcome of the solve; magnetic_fields_ac,
        planar only: refused axisymmetric), None: solve()'s load of the prescribed net current, A counted from 1 m
        (axisymmetric: no net current, A from 0 at infinity)."""
        from ...fem.bem_coupling import MAX_BOUNDARY_DOFS
        if self._exterior_setup is not None:
            raise ValueError(f'{self.label()}: one BEM exterior per physics (select all of its faces in one feature)')
        if self.infinite is not None:
            raise ValueError(f'{self.label()}: a BEM exterior and infinite elements are two open boundaries; keep one')
        if self._pairs or 'periodic' in self.face_kinds.values():
            raise ValueError(f'{self.label()}: a BEM exterior beside a periodic / sector condition is not supported '
                             '(it images the other window faces as infinite planes, which a periodic cell has not)')
        requested = set(faces)
        unknown = sorted(requested - set(FACES))
        faces = tuple(face for face in FACES if face in requested)
        if unknown or not faces:
            raise ValueError(f"{self.label()}: the BEM exterior needs window faces of {FACES}, got "
                             f"{', '.join(unknown) or 'none'}")
        if self.axisymmetric:
            check_ring_exterior(faces, self.mesh.window, self.label())
        taken = [face for face in faces if self.face_kinds[face] != 'dirichlet']
        if taken:
            raise ValueError(f"{self.label()}: the BEM exterior faces {', '.join(taken)} carry a symmetry condition "
                             '(open space must lie beyond them)')
        limit = MAX_BOUNDARY_DOFS if max_boundary_dofs is None else int(max_boundary_dofs)
        if limit < 1:
            raise ValueError(f'{self.label()}: max_boundary_dofs must be >= 1, got {max_boundary_dofs!r}')
        self._return_distance = (None if return_distance is None else
                                 exterior_return_distance(return_distance, self.axisymmetric, self.label()))
        self._exterior_setup = (faces, limit)
        for face in faces:
            self.face_kinds[face] = 'exterior'
        self.operator_dirty = True

    def set_face(self, face, kind) -> None:
        """'dirichlet' (A = 0: magnetic insulation), 'natural' (dA/dn = 0: symmetry) or 'periodic' (natural, its dofs
        tied by add_periodic_pairs) on an outer face's window edge; a periodic or BEM exterior face keeps its
        kind."""
        if kind not in ('dirichlet', 'natural', 'periodic'):
            raise ValueError(f"{self.label()}: face kind must be 'dirichlet', 'natural' or 'periodic', got {kind!r}")
        if self.face_kinds[face] == 'periodic' and kind != 'periodic':
            raise ValueError(f'{self.label()}: {face} is a face of a periodic / sector condition; no other face '
                             'condition applies there')
        if self.face_kinds[face] == 'exterior':
            raise ValueError(f'{self.label()}: {face} is a face of the BEM exterior; no other face condition applies '
                             'there')
        self.face_kinds[face] = kind
        self.operator_dirty = True

    def set_external_field(self, B_x, B_y, mirror_faces=None) -> None:
        """Uniform applied flux density [T]: A = B_x (y - c_y) - B_y (x - c_x) (axisymmetric A_phi = B_y r / 2) on
        every window-edge dof of the faces that are no model mirror plane (mirror_faces {face: sign of A}: those keep
        their own face condition); c = mirror_fields.reference_point (on every odd plane, else the window's x_lo / y_lo
        corner). ValueError when the field does not fit a plane (mirror_fields.check_external_field). With a BEM
        exterior no face is held: the field applies at infinity, c by the block's image planes (_exterior_incident)."""
        from .mirror_fields import check_external_field, reference_point
        if self.axisymmetric and B_x != 0.0:
            raise ValueError(f'{self.label()}: an axisymmetric external field is axial only (B_x = B_r must be 0, got '
                             f'{B_x})')
        mirror_faces = dict(mirror_faces or {})
        check_external_field(mirror_faces, (B_x, B_y), 'vector_2d', self.label())
        x0, y0, x1, y1 = (float(value) for value in self.mesh.window[:4])
        if self._pairs:
            raise ValueError(f'{self.label()}: an external field holds every window-edge dof, also on the faces of the '
                             'periodic / sector condition (a uniform field is no antiperiodic image of itself, and A '
                             'of a uniform field is not periodic): model the field by coils or magnets instead')
        self.external_field = (float(B_x), float(B_y))
        self._background = None
        self.external_faces = tuple(face for face in FACES if face not in mirror_faces)
        self.external_origin = tuple(reference_point(mirror_faces, ((x0, x1), (y0, y1)), (x0, y0)))
        self.operator_dirty = True

    def add_held(self, element_mask, value) -> None:
        """Hold every dof of the masked elements at the planar A_z [T m] or the axisymmetric flux function psi = r
        A_phi [T m^2] (A_phi = psi / r there; psi != 0 on the axis is refused at assembly)."""
        self.held.append((np.asarray(element_mask, dtype=bool).copy(), float(value)))
        self.operator_dirty = True

    def add_periodic_pairs(self, destination, source, sign) -> None:
        """Tie window dofs x_destination = sign x_source (+1 periodic, -1 antiperiodic; fem.periodic_constraints):
        the free dofs are eliminated onto their class roots (P^T K P), fixed values propagate through the classes."""
        from ...fem.periodic_constraints import PeriodicConstraints
        if self.infinite is not None:
            raise ValueError(f'{self.label()}: a periodic / sector condition beside infinite elements is not supported')
        if self.external_field is not None:
            raise ValueError(f'{self.label()}: a periodic / sector condition cannot join an external field (its held '
                             'window edge is no periodic image of itself)')
        if self._exterior_setup is not None:
            raise ValueError(f'{self.label()}: a periodic / sector condition beside a BEM exterior is not supported')
        destination = np.asarray(destination, dtype=np.int64)
        self._pairs.append((destination, np.asarray(source, dtype=np.int64),
                            np.broadcast_to(np.asarray(sign, dtype=np.float64), destination.shape)))
        self.periodic = PeriodicConstraints(self.dofs.n_dofs, *(np.concatenate(parts) for parts in zip(*self._pairs)),
                                            label=self.label)
        self.operator_dirty = True

    def reduce_free(self, matrix):
        """The free-free block of the solve: P^T K_ff P with periodic pairs, else K_ff itself."""
        return matrix if self.reduction is None else self.reduction.reduce(matrix)

    def restrict_free(self, vector) -> np.ndarray:
        """A free-set right-hand side in the solve's unknowns (P^T r with periodic pairs)."""
        return vector if self.reduction is None else self.reduction.restrict(vector)

    def prolong_free(self, reduced) -> np.ndarray:
        """Free-set values of the solve's unknowns (P y with periodic pairs)."""
        return reduced if self.reduction is None else self.reduction.prolong(reduced)

    def _solve_start(self, free_values) -> np.ndarray:
        return free_values if self.reduction is None else self.reduction.masters(free_values)

    def face_edges(self, face) -> np.ndarray:
        return window_face_edges(self.mesh, face)

    def held_elements(self) -> np.ndarray:
        """Bool (n_elements,) window elements of every held region (and those beyond an infinite-element layer)."""
        held = np.zeros(self.mesh.n_elements, dtype=bool)
        for mask, _ in self.held:
            held |= mask
        if self.infinite is not None:
            held |= self.infinite.outside
        return held & self.window_elements

    def constraints(self) -> tuple:
        """(free, fixed, fixed values) of the window dof map, re-derived after a condition change (magnetic_fields_ac
        assembles its own complex operator on them)."""
        if self.operator_dirty:
            self._constrain()
        return self._free, self._fixed, self._fixed_values

    # ---- materials ----
    def set_materials(self, reluctivity, remanence=None, curves=(), curve_index=None, magnet=None,
                      magnet_elements=None) -> None:
        """Per-axis linear nu (n_elements, 2) [m/H], remanence (n_elements, 2) [T] or None, saturating curves (callables
        (|B|, elements) -> (nu, nu_d, w)) with curve_index per element (-1 linear); a magnet_law.MagnetLaw of the
        nonlinear magnet elements `magnet_elements` (its rows in that order; their remanence must be 0 here: the law
        holds it)."""
        self.magnet = magnet
        self.magnet_row = np.full(self.mesh.n_elements, -1, dtype=np.int64)
        if magnet is not None:
            magnet_elements = np.asarray(magnet_elements, dtype=np.int64)
            if magnet_elements.size != magnet.size:
                raise ValueError(f'{self.label()}: {magnet_elements.size} magnet elements for a law of {magnet.size}')
            self.magnet_row[magnet_elements] = np.arange(magnet.size)
        self.reluctivity = np.asarray(reluctivity, dtype=np.float64)
        self.remanence = None if remanence is None else np.asarray(remanence, dtype=np.float64)
        self.curves = tuple(curves)
        self.curve_index = (np.full(self.mesh.n_elements, -1, dtype=np.int64) if curve_index is None
                            else np.asarray(curve_index, dtype=np.int64))
        if self.infinite is not None:
            self._check_layer_materials()
        self._remanence_load = np.zeros(self.dofs.n_dofs)
        if self.remanence is not None and self.remanence.any():
            drives = [np.broadcast_to((self.reluctivity[block.elements] * self.remanence[block.elements])[:, None, :],
                                      block.weights.shape + (2,)) for block in self.blocks]
            self._remanence_load = curl_vector(self.blocks, drives, self.dofs.n_dofs)
        self._linear_matrix = None

    def set_surface_matrix(self, matrix) -> None:
        """Constant symmetric CSR (n_dofs, n_dofs) on the window map added to K, R and W (W += a . S a / 2): the thin
        gaps' energy d nu int B_n^2 ds; None: none."""
        if matrix is not None and matrix.shape != (self.dofs.n_dofs, self.dofs.n_dofs):
            raise ValueError(f'{self.label()}: surface matrix of shape {matrix.shape}, expected the window map\'s '
                             f'({self.dofs.n_dofs}, {self.dofs.n_dofs})')
        self.surface_matrix = None if matrix is None else matrix.tocsr()
        self._surface_free = None
        self._linear_matrix = None

    def _surface_energy(self, potential) -> float:
        """a . S a / 2 of the surface matrix (0 without one)."""
        if self.surface_matrix is None:
            return 0.0
        return 0.5 * float(potential @ (self.surface_matrix @ potential))

    @property
    def nonlinear(self) -> bool:
        """True when an element follows a saturating curve (Newton runs)."""
        return (bool(self.curves) and bool((self.curve_index >= 0).any())) or self.magnet is not None

    def constitutive(self, elements, flux, tangent=True, frozen=False):
        """(H_curve = dw/dB (m, q, 2), D = dH/dB (m, q, 2, 2) or None, w (m, q)) at flux densities (m, q, 2) of mesh
        elements: linear diag(nu) B and B . diag(nu) B / 2, saturating nu(|B|) B with D = nu I + (nu_d - nu) e e^T
        (e = B / |B|; nu I at B = 0), nonlinear magnets their MagnetLaw (remanence included). Remanence of the linear
        elements is a load, not part of this law. frozen: D = nu(|B|) I (the secant) on the curve elements instead (the
        frozen-permeability operator of the coil matrix; magnets keep their tangent)."""
        nu = self.reluctivity[elements][:, None, :]
        field = nu * flux
        energy = 0.5 * np.sum(field * flux, axis=-1)
        stiffness = None
        if tangent:
            stiffness = np.zeros(flux.shape + (2,))
            stiffness[..., 0, 0] = nu[..., 0]
            stiffness[..., 1, 1] = nu[..., 1]
        curve_index = self.curve_index[elements]
        for index, curve in enumerate(self.curves):
            rows = np.flatnonzero(curve_index == index)
            if not rows.size:
                continue
            local = flux[rows]
            magnitude = np.sqrt(np.sum(local * local, axis=-1))
            secant, differential, curve_energy = curve(magnitude, elements[rows])
            field[rows] = secant[..., None] * local
            energy[rows] = curve_energy
            if tangent:   # nu I + (nu_d - nu) e e^T written per component (no (k, q, 2, 2) temporaries)
                safe = np.where(magnitude > 0.0, magnitude, 1.0)
                along_x, along_y = local[..., 0] / safe, local[..., 1] / safe
                excess = np.zeros_like(secant) if frozen else differential - secant
                cross = excess * along_x * along_y
                block = np.empty(local.shape + (2,))
                block[..., 0, 0] = secant + excess * along_x * along_x
                block[..., 1, 1] = secant + excess * along_y * along_y
                block[..., 0, 1] = cross
                block[..., 1, 0] = cross
                stiffness[rows] = block
        if self.magnet is not None:
            magnet_rows = self.magnet_row[elements]
            rows = np.flatnonzero(magnet_rows >= 0)
            if rows.size:
                magnet_field, magnet_stiffness, magnet_energy, _ = self.magnet.evaluate(magnet_rows[rows], flux[rows],
                                                                                        tangent=tangent)
                field[rows] = magnet_field
                energy[rows] = magnet_energy
                if tangent:
                    stiffness[rows] = magnet_stiffness
        return field, stiffness, energy

    def commit_magnets(self) -> bool:
        """Lower the magnet caps to the lowest H along the easy axis of the last solve per element (its quadrature
        points); True when a cap moved (the fields of the solve stay: the operating point lies on both curves)."""
        magnet = self.magnet
        if magnet is None or self._state is None:
            return False
        caps = magnet.cap.copy()
        for block, flux in zip(self.blocks, self._state[0]):
            magnet_rows = self.magnet_row[block.elements]
            rows = np.flatnonzero(magnet_rows >= 0)
            if rows.size:
                along = magnet.evaluate(magnet_rows[rows], flux[rows], tangent=False)[3]
                caps = np.minimum(caps, magnet.caps_after(magnet_rows[rows], along))
        if not (caps < magnet.cap).any():
            return False
        magnet.commit(caps)
        return True

    # ---- assembly and solve ----
    def _constrain(self) -> None:
        """Fixed dofs and values: Dirichlet faces, the external field, held elements, the axis (later wins); with a BEM
        exterior its block, the applied field's load there and the pinned dof when nothing else fixes the level."""
        dofs, mesh = self.dofs, self.mesh
        fixed_value = np.full(dofs.n_dofs, np.nan)
        points = dofs.dof_points()
        x0 = mesh.window[0]
        lift = None if self.infinite is None or self.external_field is None else self.background_terms()[0]
        for face, kind in self.face_kinds.items():
            if kind == 'dirichlet':   # with infinite elements and a field: the wall holds the total background A
                ids = dofs.edge_dofs(self.face_edges(face))
                fixed_value[ids] = 0.0 if lift is None else lift[ids]
        if self.infinite is not None:
            outside = self.infinite.outside & self.window_elements
            if outside.any():   # beyond the layer's outer surface: the far field (reduced A = 0)
                fixed_value[dofs.edge_dofs(mesh.element_edges[outside].ravel())] = 0.0
        if self._exterior_setup is not None:
            self._update_exterior()
        elif self.external_field is not None and self.infinite is None and self.external_faces:
            B_x, B_y = self.external_field
            ids = np.unique(np.concatenate([dofs.edge_dofs(self.face_edges(face)) for face in self.external_faces]))
            if self.axisymmetric:
                fixed_value[ids] = 0.5 * B_y * (points[ids, 0] - x0)
            else:
                x, y = points[ids, 0] - self.external_origin[0], points[ids, 1] - self.external_origin[1]
                fixed_value[ids] = B_x * y - B_y * x
        for mask, value in self.held:
            if self.infinite is not None and (mask & (self.infinite.layer | self.infinite.outside)).any():
                raise ValueError(f'{self.label()}: a held region (fixed potential) reaches into the infinite-element '
                                 'layer or beyond it: keep held regions inside the modelled region')
            ids = dofs.edge_dofs(mesh.element_edges[mask & self.window_elements].ravel())
            if self.axisymmetric:
                radius = points[ids, 0]
                on_axis = radius <= self._tolerance
                if value != 0.0 and on_axis.any():
                    raise ValueError(f'{self.label()}: a held region at psi = {value:g} T m^2 touches the axis, where '
                                     'psi = r A_phi is 0: hold 0 there or keep the region off the axis')
                fixed_value[ids] = np.where(on_axis, 0.0, value / np.where(on_axis, 1.0, radius))
            else:
                fixed_value[ids] = value
        if self.axisymmetric:
            fixed_value[dofs.edge_dofs(self.face_edges('x_lo'))] = 0.0
        if self.periodic is not None:   # a class with a fixed member is fixed as a whole (its images)
            fixed_value = self.periodic.propagate(fixed_value)
        self._pin = None
        if self.exterior is not None and self.exterior.neutral and np.isnan(fixed_value).all():
            self._pin = int(self._exterior_positions[0])
            fixed_value[self._pin] = 0.0
        self._fixed = np.flatnonzero(~np.isnan(fixed_value))
        self._free = np.flatnonzero(np.isnan(fixed_value))
        if not self._free.size:
            raise ValueError(f'{self.label()}: every vector-potential dof is held, nothing is solved')
        self._fixed_values = fixed_value[self._fixed]
        self.reduction = None if self.periodic is None else self.periodic.reduction(self._free)
        self.expect_order(self.linear_solver)
        self._linear_matrix = None
        self.operator_dirty = False

    # ---- BEM exterior ----
    def _update_exterior(self) -> None:
        """The exterior block for the current planes (kept while they repeat), its window dofs, the incident terms."""
        from ...fem.bem_coupling import exterior_block, exterior_surface
        label = f'{self.label()} BEM exterior'
        faces, limit = self._exterior_setup
        signs = {'dirichlet': -1.0, 'natural': 1.0}
        planes = tuple((face, signs[self.face_kinds[face]]) for face in FACES
                       if face not in faces and not (self.axisymmetric and face == 'x_lo'))   # the axis: no surface
        if self.exterior is None or self.exterior.planes != planes:
            surface = exterior_surface(self.mesh, self.order, {face: self.face_edges(face) for face in faces}, planes,
                                       label=label, axisymmetric=self.axisymmetric, vector_potential=self.axisymmetric)
            self.exterior = self._closed_exterior(exterior_block(surface, 1.0 / MU0, max_boundary_dofs=limit,
                                                                 label=label), label)
            positions = np.searchsorted(self._window_index, self.exterior.full_ids)
            if positions.max() >= self.dofs.n_dofs or (self._window_index[positions] != self.exterior.full_ids).any():
                raise RuntimeError(f'{label}: a trace dof lies outside the window dof map')
            self._exterior_positions = positions
        self._incident = None if self.external_field is None else self._exterior_incident(dict(planes))

    def _closed_exterior(self, block, label):
        """closed_exterior at the system's return_distance; without one the block itself."""
        if self._return_distance is None:
            return block
        return closed_exterior(block, self.mesh.window, self._return_distance, label)

    def exterior_terms(self) -> tuple:
        """(window dof of every trace dof of `exterior`, the applied field's load (n_dofs,) or None without one) of the
        constrained system, for an owner that assembles its own operator (magnetic_fields_ac)."""
        if self.exterior is None or self.operator_dirty:
            raise RuntimeError(f'{self.label()}: the BEM exterior terms need constraints() first')
        return self._exterior_positions, None if self._incident is None else self._incident[1]

    def closed_exterior_outcome(self, potential) -> tuple:
        """(c Re (A - g)^H D' (A - g) [J/m; per radian axisymmetric], net current [A] of the drawn window (complex; 0
        with an insulation plane, whose image returns it, and axisymmetric)) of window dof values with a closed or
        anchored exterior (module header). Mean outside energy of a peak phasor: a quarter of the first."""
        block = self.exterior
        trace = potential[self._exterior_positions]
        if self._incident is not None:
            trace = trace - self._incident[0]
        # two real products: a complex vector would cast the dense real block to complex
        quadratic = block.coefficient * sum(float(part @ (block.unit @ part)) for part in (trace.real, trace.imag))
        return quadratic, complex(closed_net_current(block, trace))

    def _exterior_incident(self, planes) -> tuple:
        """(g on the trace dofs, load (n_dofs,)) of the applied field at infinity (module header); planes {face: sign of
        A}: ValueError when the field does not fit one, their reference point as origin."""
        block, positions = self.exterior, self._exterior_positions
        self.external_origin, incident, load = exterior_incident(
            block.faces, planes, self.external_field, self.dofs, positions, self.face_edges,
            self._return_distance is not None, f'{self.label()} BEM exterior', self.axisymmetric)
        load[positions] += block.unit @ incident
        return incident, block.coefficient * load

    def _exterior_force(self, potential) -> np.ndarray:
        """c D A on the trace dofs (_exterior_positions)."""
        block = self.exterior
        return block.coefficient * (block.unit @ potential[self._exterior_positions])

    def _exterior_quadratic(self, potential) -> float:
        """c A . D A / 2 of W (0 without an exterior)."""
        if self.exterior is None:
            return 0.0
        return 0.5 * float(potential[self._exterior_positions] @ self._exterior_force(potential))

    def _exterior_level(self, trace, net_current):
        """A_inf (module header) of a neutral block: the constant of A = A_inf - (mu0 / 2 pi) N I ln(r / 1 m) + O(1 / r)
        (plus g) outside; trace (..., n trace dofs) A - g, net_current (...) [A]."""
        block = self.exterior
        return trace @ block.equilibrium - net_current * block.robin / block.coefficient

    def _exterior_energy(self) -> float:
        """Energy outside the BEM exterior faces of the last solve (module header; the drawn share, 0 without one)."""
        if self.exterior is None:
            return 0.0
        block = self.exterior
        trace = self.values[self._window_index[self._exterior_positions]]
        if self._incident is not None:
            trace = trace - self._incident[0]
        energy = 0.5 * block.coefficient * float(trace @ (block.unit @ trace))
        if block.neutral:
            energy += 0.5 * self.net_current ** 2 * block.robin / block.coefficient
        return energy

    def solve(self, current_density, tolerance=1e-6, max_iterations=100) -> bool:
        """Minimise W for the current density J [A/m^2] per element (P0 load int J phi dV) plus the remanence load,
        from the last solution (fixed dofs at their values): one linear solve without saturating elements, else
        Newton; writes `values` (PML ring: clamped window values) and the point state; False when Newton stopped
        unconverged (last_warning)."""
        if self.reluctivity is None:
            raise RuntimeError(f'{self.label()}: set_materials before solve')
        if self.operator_dirty:
            self._constrain()
        loads = self._loads(current_density)
        potential = self.values[self._window_index].copy()
        if self._pin is not None:   # the start in the pinned dof's gauge
            potential -= potential[self._pin]
        potential[self._fixed] = self._fixed_values
        converged = True
        if self.nonlinear:
            potential, converged = self._newton(potential, loads, tolerance, max_iterations)
        else:
            potential = self._linear_solve(potential, loads)
        if self._pin is not None:   # B and the point state do not see the constant
            trace = potential[self._exterior_positions]
            potential -= self._exterior_level(trace if self._incident is None else trace - self._incident[0],
                                              self.net_current)
        self.values[self._window_index] = potential
        self._extend_into_ring(self.values)
        self.n_solves += 1
        self.started = True
        return converged

    def _loads(self, current_density) -> np.ndarray:
        """(n_dofs,) remanence load + int J phi dV of a per-element current density (None: none) on the window, with a
        BEM exterior its net-current and applied-field loads (module header); sets net_current."""
        loads = self._remanence_load.copy()
        self.net_current = 0.0
        if current_density is not None:
            density = np.asarray(current_density, dtype=np.float64)
            if density.any():
                self.check_layer_sources(density)
                current_load = assemble_load(self.dofs, np.where(self.window_elements, density, 0.0),
                                             axisymmetric=self.axisymmetric)
                self.net_current = float(current_load.sum())
                loads += current_load
        if self.exterior is not None:
            if self.exterior.neutral:
                loads[self._exterior_positions] -= self.net_current * self.exterior.equilibrium
            if self._incident is not None:
                loads += self._incident[1]
        if self.infinite is not None and self.external_field is not None:
            loads += self.background_terms()[1]
        return loads

    # ---- infinite elements ----
    def check_layer_sources(self, density) -> None:
        """ValueError when a per-element source (real or complex) is non-zero in the infinite-element layer or beyond
        it (the layer is source-free air)."""
        if self.infinite is None:
            return
        beyond = (self.infinite.layer | self.infinite.outside) & self.window_elements
        if np.any(np.asarray(density)[beyond] != 0.0):
            raise ValueError(f'{self.label()}: a current density (source, coil or coupling) is non-zero in the '
                             'infinite-element layer or beyond it: the layer represents empty space; move the source '
                             'inside it')

    def _check_layer_materials(self) -> None:
        """The layer is air: nu = 1 / mu0 on both axes, no remanence, no saturating curve (ValueError otherwise;
        check_vacuum_layer: a warning up to NEAR_VACUUM, beyond it overridable without an external field)."""
        layer = self.infinite.layer & self.window_elements
        check_vacuum_layer(1.0 / (MU0 * self.reluctivity[layer]), self.label(), self._model_check(),
                           self.external_field is not None)
        if self.remanence is not None and self.remanence[layer].any():
            raise ValueError(f'{self.label()}: a remanence reaches the infinite-element layer: keep magnets inside it')
        if (self.curve_index[layer] >= 0).any():
            raise ValueError(f'{self.label()}: a saturating material reaches the infinite-element layer: keep it inside')

    def background_lift(self) -> np.ndarray:
        """(n_dofs,) window values g of the applied field's potential (relative to the layer centre: planar A = B_x (y
        - c_y) - B_y (x - c_x), axisymmetric A_phi = B_y r / 2) on the dofs of the inner region, 0 on the other dofs:
        the unknown is A = A_red + g (total in the inner region, reduced in the layer)."""
        return self.background_terms()[0]

    def background_terms(self) -> tuple:
        """(lift g, load) of the applied field with infinite elements (cached): the reduced energy over all space is
        int_inner w(B(a)) - int_inner nu0 B_ext . B(a) + int_layer nu0 |B'(a - g)|^2 / 2, so the load adds int_inner
        nu0 Q^T B_ext dV (only interface / mirror-face dofs feel it) and K_layer g (only the dofs next to the inner
        surface): neither term reaches the outer surface, where test functions decay too slowly for a uniform-field
        integral to converge."""
        if self._background is not None:
            return self._background
        mapping, dofs = self.infinite, self.dofs
        B_x, B_y = self.external_field
        points = dofs.dof_points()
        inner_rows = np.flatnonzero(mapping.inner[dofs.elements])
        ids = np.unique(dofs.element_dofs[inner_rows])
        for face, kind in self.face_kinds.items():   # symmetry faces of the inner region: crossed normally
            tangential = B_y if face[0] == 'x' else B_x
            if (kind == 'natural' and tangential != 0.0
                    and np.intersect1d(dofs.edge_dofs(self.face_edges(face)), ids).size):
                raise ValueError(f'{self.label()}: the external field has a component along the symmetry face {face} '
                                 '(field normal there): with infinite elements the applied field must cross every '
                                 'symmetry face of the modelled region at right angles')
        lift = np.zeros(dofs.n_dofs)
        center_x, center_y = mapping.center
        lift[ids] = (0.5 * B_y * points[ids, 0] if self.axisymmetric
                     else B_x * (points[ids, 1] - center_y) - B_y * (points[ids, 0] - center_x))
        air = 1.0 / MU0
        layer_blocks = [block for block in self.blocks if mapping.layer[block.elements].all()]   # pure (curl_quadrature)
        other_blocks = [block for block in self.blocks if not mapping.layer[block.elements].any()]
        field = air * np.array([0.0, B_y] if self.axisymmetric else [B_x, B_y])
        load = curl_vector(other_blocks, [mapping.inner[block.elements][:, None, None] * field
                                          * np.ones(block.weights.shape + (1,)) for block in other_blocks], dofs.n_dofs)
        if layer_blocks:
            tangents = [np.broadcast_to(air * np.eye(2), block.weights.shape + (2, 2)) for block in layer_blocks]
            load += assemble_curl_tangent(layer_blocks, tangents, dofs.n_dofs).tocsr() @ lift
        self._background = (lift, load)
        return self._background

    def weak_form(self, potential, current_density=None, tangent=True) -> tuple:
        """(W, R = internal force - loads, K_t CSR or None) at dof values of the window map, unconstrained: the energy
        functional, its gradient and Hessian on one quadrature (the self-test's finite-difference check)."""
        if self.reluctivity is None:
            raise RuntimeError(f'{self.label()}: set_materials before weak_form')
        if self._exterior_setup is not None and self.operator_dirty:   # the block
            self._constrain()
        state, residual, energy, _ = self._evaluate(np.asarray(potential, dtype=np.float64),
                                                    self._loads(current_density))
        matrix = self._with_constant_terms(assemble_curl_tangent(self.blocks, state[1], self.dofs.n_dofs).tocsr()
                                           ) if tangent else None
        return energy, residual, matrix

    def _with_constant_terms(self, matrix):
        """The curl matrix (CSR) plus the thin gaps' surface matrix and the BEM exterior's block."""
        terms = [matrix]
        if self.surface_matrix is not None:
            terms.append(self.surface_matrix)
        if self.exterior is not None:
            terms.append(self.exterior.csr(self._exterior_positions, self.dofs.n_dofs))
        return matrix if len(terms) == 1 else pattern_sum(terms)

    def prepare_solve(self) -> None:
        """Constraints and, without saturating elements, the assembled, anchor-checked and factorised K (build-time
        failures surface before the first solve)."""
        if self.reluctivity is None:
            raise RuntimeError(f'{self.label()}: set_materials before prepare_solve')
        if self.operator_dirty:
            self._constrain()
        if not self.nonlinear and self._linear_matrix is None:
            self._linear_matrix = self._assemble_linear()

    def _assemble_linear(self):
        """K = int Q^T D(B = 0) Q dV (the linear operator; the B = 0 limit of saturating curves), anchor check and
        factor of its free block; returns K."""
        tangents = [self.constitutive(block.elements, np.zeros(block.weights.shape + (2,)))[1]
                    for block in self.blocks]
        matrix = self._with_constant_terms(assemble_curl_tangent(self.blocks, tangents, self.dofs.n_dofs).tocsr())
        reduced = self.reduce_free(matrix[self._free][:, self._free].tocsr())
        self.check_anchors(reduced)
        self._factorize(reduced)
        return matrix

    def _lifted_solve(self, matrix, potential, loads):
        """potential with its free dofs = the factorised K_ff^-1 (loads_f - K_fc a_c) (periodic pairs: P (P^T K_ff P)^-1
        P^T (...))."""
        rhs = self.restrict_free(loads[self._free] - matrix[self._free][:, self._fixed] @ potential[self._fixed])
        potential[self._free] = self.prolong_free(self._solve_factorized(rhs, self._solve_start(potential[self._free])))
        return potential

    def _linear_solve(self, potential, loads):
        """K a = loads on the free dofs with the fixed values lifted; K assembled and factorised once per change."""
        if self._linear_matrix is None:
            self._linear_matrix = self._assemble_linear()
        potential = self._lifted_solve(self._linear_matrix, potential, loads)
        self._state = self._point_state(potential)
        return potential

    def compliance_matrix(self, densities) -> np.ndarray:
        """(n, n) G_ij = b_i . K^-1 b_j of per-element current densities (n, n_elements) [A/m^2] (b = their loads int J
        phi dV, per radian when axisymmetric), every fixed dof at 0 and no other load (remanence, external field, the
        solve's sources): the superposition columns of a coil matrix. K is the operator of the last solve: linear, the
        kept factor (n back-substitutions, no refactorisation); saturating or nonlinear magnets, the frozen operator at
        the last solve's B (constitutive(frozen=True): curves their secant nu(|B|) I, magnets their tangent), assembled
        and factorised once (the next Newton step refactorises anyway). A neutral BEM exterior: every column carries
        its net current's load and counts from A = 0 at 1 m distance (module header), also beside held regions (they
        carry no net current, so their level is free); G stays symmetric. values, the point state and n_solves are not
        touched. Symmetric up to the solve's round-off / tolerance (the caller checks)."""
        if self.n_solves == 0 or self.operator_dirty or self.reluctivity is None:
            raise RuntimeError(f'{self.label()}: the coil matrix needs a solve of the current model first')
        densities = np.asarray(densities, dtype=np.float64)
        loads = np.zeros((densities.shape[0], self.dofs.n_dofs))
        for row, density in enumerate(densities):
            self.check_layer_sources(density)
            loads[row] = assemble_load(self.dofs, np.where(self.window_elements, density, 0.0),
                                       axisymmetric=self.axisymmetric)
        neutral = self.exterior is not None and self.exterior.neutral
        driven = loads
        if neutral:
            currents, driven = loads.sum(axis=1), loads.copy()
            driven[:, self._exterior_positions] -= currents[:, None] * self.exterior.equilibrium
        if self.nonlinear:
            flux = quadrature_flux_density(self.blocks, self.values[self._window_index])
            self._factorize(self._reduced_tangent([self.constitutive(block.elements, block_flux, frozen=True)[1]
                                                   for block, block_flux in zip(self.blocks, flux)]))
        elif self._linear_matrix is None:
            self._linear_matrix = self._assemble_linear()
        free = self._free
        responses = np.zeros_like(loads)
        for row, load in enumerate(driven):
            rhs = self.restrict_free(load[free])
            responses[row, free] = self.prolong_free(self._solve_factorized(rhs, np.zeros(rhs.shape[0])))
        if neutral:
            responses -= self._exterior_level(responses[:, self._exterior_positions], currents)[:, None]
        return loads @ responses.T

    def _newton(self, potential, loads, tolerance, max_iterations):
        """Exact-tangent Newton on W with the Armijo test W(a + s d) <= W(a) + ARMIJO_FRACTION s R . d (+ round-off
        slack), s halved down to MIN_STEP; stop when max |s d| <= tol max |a| and max |R_free| <= tol x max(|loads|,
        |internal force|). Without a previous solution (started False) it starts from the B = 0 limit solve."""
        free = self._free
        self.n_runs += 1
        self.last_warning = None
        anchors_checked = not self.started   # _assemble_linear checks them on the same pattern
        if anchors_checked:
            potential = self._lifted_solve(self._assemble_linear(), potential, loads)
        state, residual, energy, scale = self._evaluate(potential, loads)
        self.last_residuals = [float(np.abs(self.restrict_free(residual[free])).max(initial=0.0)) / scale]
        self.last_energies = [energy]
        iterations, converged = 0, False
        while iterations < max_iterations:
            reduced = self._reduced_tangent(state[1])
            if iterations == 0 and not anchors_checked:
                self.check_anchors(reduced)
            self._factorize(reduced)
            step_free = self.prolong_free(self._solve_factorized(-self.restrict_free(residual[free]),
                                                                 np.zeros(reduced.shape[0])))
            direction = np.zeros_like(potential)
            direction[free] = step_free
            slope = float(residual[free] @ step_free)   # < 0 for the SPD tangent
            if not slope < 0.0:
                if self.last_residuals[-1] <= tolerance:   # already at the minimum (an unchanged re-solve)
                    converged = True
                    break
                self.last_warning =(f'{self.label()}: Newton step {iterations + 1} is no descent direction (R . d = '
                                     f'{slope:.3g}); stopped')
                break
            slack = ENERGY_ROUNDING * (abs(energy) + abs(float(loads @ potential)) + abs(slope))
            step = 1.0
            while True:
                trial = potential + step * direction
                trial_energy = self._energy(trial, loads)
                if trial_energy <= energy + ARMIJO_FRACTION * step * slope + slack:
                    break
                if step <= MIN_STEP:
                    break
                step *= 0.5
                self.total_backtracks += 1
            if trial_energy > energy + slack:
                self.last_warning = (f'{self.label()}: the line search of Newton step {iterations + 1} found no '
                                     f'energy decrease down to step {MIN_STEP:g}; stopped')
                break
            potential = trial
            iterations += 1
            state, residual, energy, scale = self._evaluate(potential, loads)
            relative_residual = float(np.abs(self.restrict_free(residual[free])).max(initial=0.0)) / scale
            self.last_residuals.append(relative_residual)
            self.last_energies.append(energy)
            change = step * float(np.abs(step_free).max(initial=0.0))
            if (change <= tolerance * float(np.abs(potential).max(initial=0.0))
                    and relative_residual <= tolerance):
                converged = True
                break
        else:
            self.last_warning = (f'{self.label()}: Newton did not converge in {max_iterations} steps (relative '
                                 f'residual {self.last_residuals[-1]:.3g}); the fields are those of the last step')
        self.last_iterations = iterations
        self.total_iterations += iterations
        if not converged:
            self.n_unconverged += 1
            if self.last_warning is None:
                self.last_warning = f'{self.label()}: Newton stopped unconverged'
        self._state = state
        return potential, converged

    def _reduced_tangent(self, tangents):
        """Canonical free-free CSR of int Q^T D Q dV: element blocks summed into a FixedPatternCsr kept while the
        blocks and the free set stay (no COO sort and row / column slicing per Newton step). The dense BEM exterior
        block is summed into its slots once per pattern (one more group over the trace dofs), each step starts from
        it."""
        kept = self._tangent_pattern
        if kept is None or kept[0] is not self.blocks or kept[1] is not self._free:
            free_mask = np.zeros(self.dofs.n_dofs, dtype=bool)
            free_mask[self._free] = True
            groups = [block.element_dofs for block in self.blocks]
            if self.exterior is not None:
                groups.append(self._exterior_positions[None, :])
            pattern = FixedPatternCsr(self.dofs.n_dofs, groups, free=free_mask)
            constant = pattern.zeros()
            if self.exterior is not None:
                pattern.add(constant, len(groups) - 1, self.exterior.coefficient * self.exterior.unit[None])
            kept = self._tangent_pattern = (self.blocks, self._free, pattern, constant)
        pattern = kept[2]
        data = kept[3].copy()
        for group, local in enumerate(curl_tangent_blocks(self.blocks, tangents)):
            pattern.add(data, group, local)
        reduced = pattern.reduced(data)
        if self.surface_matrix is not None:
            if self._surface_free is None or self._surface_free[0] is not self._free:
                self._surface_free = (self._free, self.surface_matrix[self._free][:, self._free].tocsr())
            reduced = pattern_sum([reduced.tocsr(), self._surface_free[1]])
        return self.reduce_free(reduced)

    def _evaluate(self, potential, loads):
        """((B, D, H_curve, w) point lists, residual R = internal - loads, W, residual scale) at dof values."""
        flux = quadrature_flux_density(self.blocks, potential)
        laws = [self.constitutive(block.elements, block_flux) for block, block_flux in zip(self.blocks, flux)]
        fields = [law[0] for law in laws]
        internal = curl_vector(self.blocks, fields, self.dofs.n_dofs)
        if self.surface_matrix is not None:
            internal = internal + self.surface_matrix @ potential
        energy = (quadrature_integral(self.blocks, [law[2] for law in laws]) + self._surface_energy(potential)
                  - float(loads @ potential))
        if self.exterior is not None:
            force = self._exterior_force(potential)
            internal[self._exterior_positions] += force
            energy += 0.5 * float(potential[self._exterior_positions] @ force)
        scale = max(float(np.abs(loads).max(initial=0.0)), float(np.abs(internal).max(initial=0.0)), 1e-300)
        return (flux, [law[1] for law in laws], fields, [law[2] for law in laws]), internal - loads, energy, scale

    def _energy(self, potential, loads) -> float:
        """W(a) = int w(B) dV - loads . a (one quadrature, no tangent)."""
        flux = quadrature_flux_density(self.blocks, potential)
        energies = [self.constitutive(block.elements, block_flux, tangent=False)[2]
                    for block, block_flux in zip(self.blocks, flux)]
        return (quadrature_integral(self.blocks, energies) + self._surface_energy(potential)
                + self._exterior_quadratic(potential) - float(loads @ potential))

    def _point_state(self, potential):
        flux = quadrature_flux_density(self.blocks, potential)
        laws = [self.constitutive(block.elements, block_flux, tangent=False) for block, block_flux
                in zip(self.blocks, flux)]
        return flux, None, [law[0] for law in laws], [law[2] for law in laws]

    def expect_order(self, runtime, border=0) -> None:
        """The counted elimination order (fem.dissection) of the free operator, alone and with `border` rows behind,
        for a runtime's SuperLU."""
        rows = solved_rows(self.dofs.n_dofs, self._free, self.reduction)
        n_field = int(rows.max(initial=-1)) + 1
        for n_rows in {n_field, n_field + border}:
            expect_order(runtime, self.dofs, rows, n_rows=n_rows)

    def check_anchors(self, reduced) -> None:
        """Planar only (the axisymmetric A / r term anchors every region): a free region of row sums ~0 is singular."""
        if self.axisymmetric:
            return
        floating = floating_region_count(reduced)
        if floating:
            raise ValueError(f'{self.label()}: {floating} connected region(s) of the vector potential touch no '
                             f'{self.anchor_text}, so the system is singular. {self.remedy_text}')

    def _solve_dtype(self):
        return np.float32 if getattr(self.linear_solver, 'precision', 'double') == 'single' else np.float64

    def _factorize(self, reduced) -> None:
        from ...solvers.pcg import PCGSolver
        if isinstance(self.linear_solver, PCGSolver):   # the previous run-backend operator goes before the new copy
            self.linear_solver.release_operator()
        # gpu: one device copy (no host cast copy of a float64 operator first); cpu: an owned copy for the solver
        self.linear_solver.factorize(sparse_module(self.backend).csr_matrix(
            reduced.astype(self._solve_dtype(), copy=self.backend != 'gpu')))

    def _solve_factorized(self, rhs, initial) -> np.ndarray:
        """Host float64 solution of the factorised reduced system (iterative solvers start from `initial`)."""
        xp = array_module(self.backend)
        dtype = self._solve_dtype()
        solution = xp.asarray(initial, dtype=dtype)
        self.linear_solver.solve(xp.asarray(rhs, dtype=dtype), solution)
        return np.asarray(to_host(solution), dtype=np.float64)

    def full_values(self, potential) -> np.ndarray:
        """Full-mesh array (real or complex) of window dof values; the PML ring dofs take the clamped window values."""
        potential = np.asarray(potential)
        values = np.zeros(self.full.n_dofs, dtype=np.result_type(potential.dtype, np.float64))
        values[self._window_index] = potential
        self._extend_into_ring(values)
        return values

    def nodal_flux_density(self, potential, dofs=None) -> np.ndarray:
        """Full-mesh (n_dofs, 2) nodal average of B = curl A of window dof values (real or complex) from the element
        values at their local dof points (axis points: the A / r limit), ring-extended; dofs: a split map of the
        window elements (thin layers: values of its numbering, each side averaged apart, the window side shown)."""
        dofs = self.dofs if dofs is None else dofs
        flux = self.local_flux(dofs, np.asarray(potential))
        complex_flux = np.iscomplexobj(flux)
        averaged = nodal_average(dofs, np.concatenate([flux.real, flux.imag], axis=-1) if complex_flux else flux)
        averaged = averaged[:self.dofs.n_dofs]
        if complex_flux:
            averaged = averaged[:, :2] + 1j * averaged[:, 2:]
        return np.stack([self.full_values(averaged[:, column]) for column in range(2)], axis=1)

    def local_flux(self, dofs, potential) -> np.ndarray:
        """B (m, n_local, 2) of dof values `potential` at the element nodes, each from its element of the map `dofs`."""
        return local_flux_density(dofs, potential, local_dof_points(self.order), self.axisymmetric, self._tolerance)

    def local_fields(self, dofs) -> np.ndarray:
        """(B_x, B_y, H_x, H_y) (m, n_local, 4) of the last solve at the nodes of the elements of `dofs` (the window map
        or some of its elements), each from its own element."""
        flux = self.local_flux(dofs, self.values[self._window_index])
        field, _, _ = self.constitutive(dofs.elements, flux, tangent=False)
        if self.remanence is not None:
            field = field - (self.reluctivity[dofs.elements] * self.remanence[dofs.elements])[:, None, :]
        return np.concatenate([flux, field], axis=-1)

    def _extend_into_ring(self, values) -> None:
        """PML ring dofs of a full-mesh nodal field = its value at the position clamped into the window."""
        if self._ring is None:
            self._ring = ring_dof_locations(self.full)
        ids, location = self._ring
        if ids.size:
            values[ids] = evaluate(self.full, values, location=location)

    # ---- post-processing ----
    def physical_fields(self):
        """(B, H) point lists of the last solve: H = H_curve - nu B_r (remanence of the linear elements)."""
        flux, _, fields, _ = self._state
        if self.remanence is None:
            return flux, fields
        physical = [field - self.reluctivity[block.elements][:, None, :] * self.remanence[block.elements][:, None, :]
                    for block, field in zip(self.blocks, fields)]
        return flux, physical

    def active_elements(self) -> np.ndarray:
        """Float (n_elements,) 1 on window elements outside held regions, else 0 (held axisymmetric psi / r
        interpolates to a spurious B; tensor held cells read 0 too)."""
        return np.where(self.window_elements & ~self.held_elements(), 1.0, 0.0)

    def field_elements(self) -> np.ndarray:
        """active_elements without an infinite-element layer (its mapped fields are no values at the drawn points; its
        energy still counts in stored_energy)."""
        active = self.active_elements()
        return active if self.infinite is None else np.where(self.infinite.layer, 0.0, active)

    def element_means(self) -> dict:
        """Per mesh element (0 off the window): 'A' at the centroid, means of 'B' (n, 2), 'H' (n, 2) and 'w' of the
        last solve (0 in held elements)."""
        count = self.mesh.n_elements
        flux, field = self.physical_fields()
        measure = self.element_measure
        scale = self.field_elements() / np.where(measure > 0.0, measure, 1.0)
        means = {'B': element_integrals(self.blocks, flux, count) * scale[:, None],
                 'H': element_integrals(self.blocks, field, count) * scale[:, None],
                 'w': element_integrals(self.blocks, self._state[3], count) * scale}
        means['A'] = np.where(self.window_elements,   # ring dofs hold clamped window values: no ring state
                              self.values[self.full.element_dofs] @ lagrange_basis(self.order, CENTROID)[0][0], 0.0)
        return means

    def stored_energy(self) -> float:
        """int w(B) dV over the active elements of the last solve (per radian when axisymmetric): the energy of B,
        remanence load and held elements excluded; an infinite-element layer adds the exterior's energy (with an
        external field that of the scattered field A - g there, the inner region's of the total field), a BEM
        exterior that beyond its faces (_exterior_energy: of the scattered field A - g with an external field, out to 1
        m distance with a net current) and the thin gaps add a . S a / 2."""
        active = self.active_elements()
        reduced = self.infinite is not None and self.external_field is not None
        if reduced:   # the layer's unknown is total next to the inner surface: its energy is that of A - g
            active = np.where(self.infinite.layer, 0.0, active)
        energy = quadrature_integral(self.blocks, [energy * active[block.elements][:, None]
                                                   for block, energy in zip(self.blocks, self._state[3])])
        if reduced:
            layer_blocks = [block for block in self.blocks if self.infinite.layer[block.elements].all()]
            flux = quadrature_flux_density(layer_blocks, self.values[self._window_index] - self.background_terms()[0])
            energy += quadrature_integral(layer_blocks, [0.5 / MU0 * np.sum(point * point, axis=-1) for point in flux])
        # + the thin gaps' a . S a / 2 and the energy beyond the BEM exterior
        return energy + self._surface_energy(self.values[self._window_index]) + self._exterior_energy()

    def region_integrals(self, element_mask) -> tuple:
        """(int A dV, int dA) over the masked window elements of the last solve: A per radian when axisymmetric (r
        weights), the plain x-y / r-z area."""
        mask = np.asarray(element_mask, dtype=bool)
        count = self.mesh.n_elements
        potential = self.values[self._window_index]
        integral = element_integrals(self.blocks, quadrature_values(self.blocks, potential), count)
        return float(integral[mask].sum()), float(self.element_area[mask].sum())

    def nodal_fields(self) -> dict:
        """Full-mesh nodal display values of the last solve: 'B_x', 'B_y', 'H_x', 'H_y' averaged from the element
        values at their local dof points over the window elements (axis points: the A / r limit), ring-extended."""
        averaged = nodal_average(self.dofs, self.local_fields(self.dofs))
        result = {}
        for column, name in enumerate(('B_x', 'B_y', 'H_x', 'H_y')):
            values = np.zeros(self.full.n_dofs)
            values[self._window_index] = averaged[:, column]
            self._extend_into_ring(values)
            result[name] = values
        return result
