"""electric_currents_ac on triangle (planar / axisymmetric) or tetrahedron meshes (PotentialACFEMPhysics): the
time-harmonic potential -div((sigma + j omega eps0 eps) grad V) = 0 by complex Lagrange P1 / P2 on the window
elements, a diagonal admittivity per axis from the sigma_dc / eps_dc arrays (a full conductivity tensor sigma_dc (I +
Delta)^-1 where the resistivity_change slot of solid_currents_piezoresistive sets Delta: a static strain under the AC
small signal, piezoresistive.strained_conductivity) and, per frequency, the materials' dielectric dispersion (core.dielectric_dispersion: eps_dc is the static permittivity; constant loss, Havriliak-Negami
relaxation, Debye / Lorentz poles, Drude carriers; the operator is re-assembled per frequency). Grounds (V = 0) and
terminals sit on boundaries (outer faces or object outlines / interfaces); prescribed currents (add_current_density
on boundaries, add_current_source in elements: boundary_currents.CurrentSourceHost) join the right-hand side only. A
voltage terminal holds its dofs at V e^(j phase); a current, floating (net current 0) or circuit terminal ties its dofs
to one floating unknown (an equipotential electrode: a fem.periodic_constraints class, shared with periodic pairs)
whose row carries the injected current. One complex symmetric host factor per operator through the 'linear'
sparse_direct role (magnetic.circuit RecycledFactor: LDL^T, recycled GMRES after a material change). Terminal and
ground currents are the reactions of the full operator, minus a source's share on their dofs (terminals + grounds +
sources sum to zero to the solve precision: conservation_records); fields are per element (D12: element means), V
nodal for display. External circuits (circuit drive) use the port protocol circuit_ports / circuit_solve.
admittance_matrix: the terminals' complex Maxwell admittance matrix (grounds = reference) from unit columns on the kept
factor (terminal_network). Open boundaries (open_boundaries.py; OpenBoundaryHost, shared with the transient solver):
periodic conditions tie dofs in the same classes as the electrodes (add_periodic_condition); an infinite-element
layer (set_infinite_elements) stretches the admittivity onto the open exterior and holds its outer surface at 0
(ground at infinity). Contact layers (add_contact_layer,
contact_layers.ContactLayerHost): thin films / contact resistances as a jump of V with the admittance G + j omega C per
area, on dofs doubled along them at create. Current shells (add_current_shell, shells.ShellHost): thin conducting /
dielectric shells as the tangential term (G_s + j omega C_s) grad_t V . grad_t v on facets. Dispersion inputs (pole
tables, ElementDispersion of the arrays): DispersionHost, shared with the transient solver (which steps them as poles:
dispersion_transient). A conductivity that depends on |E| (add_field_law: field_law_ac.ACFieldLaws): the host is built
without it, its Newton iteration finds sigma_eff per element for the amplitude of the field, and the solve then runs on
the operator with those values; without such a law nothing of it is touched. Moving mesh (set_mesh_displacement:
moving_geometry.MovingMeshHost): the small signal is solved on the deformed elements, standing still over a period."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, EPS0, FACES, FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.dielectric_dispersion import ElementDispersion, PoleTerms
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.model_check import ERROR, ModelCheck, model_check_of, reported_elsewhere
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.assembly import SplitCoefficient, assemble_stiffness, pattern_sum, stiffness_degree
from ...fem.assembly3d import assemble_lagrange_stiffness_3d, rule_values_3d
from ...fem.diffusion import ReducedSplit, layer_outer_surface, window_face_edges
from ...fem.dissection import element_mask, expect_order, solved_rows
from ...fem.dofs import lagrange_dofs
from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.elements import barycentric, element_geometry, lagrange_basis
from ...fem.elements3d import barycentric_3d, lagrange_basis_3d, tetrahedron_geometry
from ...fem.indicators import lagrange_at
from ...fem.mesh3d import PLANE_TOLERANCE, sliver_warnings, window_faces
from ...fem.mesher import MERGE_TOLERANCE
from ...fem.periodic_constraints import PeriodicConstraints, electrode_pairs
from ...fem.quadrature import triangle_rule
from ...fem.quadrature3d import TETRAHEDRON_MAX_DEGREE, tetrahedron_rule
from ...fem.renderer import FEMFieldRenderer
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_lagrange_3d
from ...solvers.direct_estimates import SPLU_3D_LIMIT_UNKNOWNS, SPLU_LIMIT_UNKNOWNS, runtime_superlu_sized
from ...solvers.host_direct import host_library_remedy
from ...solvers.sparse_direct import SparseDirectSolver
from ..magnetic.circuit import RecycledFactor
from .boundary_currents import CurrentSourceHost, SourceRegion
from .field_law_ac import ACFieldLaws
from .contact_layers import (AC_FILM_SCALAR_KEYS, ContactLayerHost, contact_layer_notes, contact_layer_warnings,
                             film_flux, film_jump, film_quadratic)
from .shells import ShellHost
from .moving_geometry import MovingMeshHost
from .piezoresistive import RESISTIVITY_CHANGE_SLOT, strained_conductivity
from .fields_ac import (AC_OPERATOR_ARRAYS, CONDUCTIVITY_ARRAYS, CURRENTS_AC_3D_FIELD_INFOS, CURRENTS_AC_FIELD_INFOS,
                        CURRENTS_AC_SCHEMA, DISPERSION_ARRAYS, EXTERIOR_CURRENT_KEYS, NEGATIVE_EPS_INF_CONSEQUENCE,
                        NODAL_FIELDS, PERMITTIVITY_ARRAYS, PROBE_COMPONENTS, RELAXATION_ARRAYS, SOURCE_RESULT_KEYS,
                        TERMINAL_DRIVES, TERMINAL_RESULT_KEYS, element_field_names)
from .solver import ElementMirrorPlanes
from .terminal_network import maxwell_from_hybrid, principal_pivot

ORDERS = {'quadratic': 2, 'linear': 1}   # setting discretization -> Lagrange order
POST_CHUNK = 20_000                       # elements per post-processing block (bounds the (m, q, n) temporaries)
RENDERER_NAME = 'currents_ac'
_NAN = complex(math.nan, math.nan)


# --- terminal rules shared with the transient solver (solver_transient_fem): call these, never a copy ---------------
def claim_boundary(owner, boundaries, dofs, name, label) -> np.ndarray:
    """Claim the dofs of a new ground / terminal `name` in owner ((n_dofs,) int64, -1 = free; index into the list
    boundaries of names, appended here); ValueError when it selects none or shares dofs with an earlier one (touching
    electrodes would short)."""
    if dofs.size == 0:
        raise ValueError(f"{label}: '{name}' selects no boundary of the mesh")
    owners = owner[dofs]
    if (owners >= 0).any():
        other = boundaries[int(owners[owners >= 0][0])]
        raise ValueError(f"{label}: '{name}' shares {int((owners >= 0).sum())} mesh dofs with '{other}' (touching "
                         'grounds / terminals are one electrode): separate them or merge the selections')
    owner[dofs] = len(boundaries)
    boundaries.append(name)
    return dofs


def terminal_ties(n_dofs, tied, periodic_pairs, label) -> PeriodicConstraints:
    """Tie classes on the full numbering: every tied (current / floating / circuit) terminal's dofs +1 to its lowest dof
    (electrode_pairs; tied: objects with .dofs and .name) plus the periodic (destination, source, sign) pairs."""
    pairs = [electrode_pairs([terminal.dofs for terminal in tied], [terminal.name for terminal in tied], label=label),
             *periodic_pairs]
    return PeriodicConstraints(n_dofs, *(np.concatenate(parts) for parts in zip(*pairs)), label=label)


def terminal_partition(element_dofs, elements, constraints, held_dofs, tied, label) -> tuple:
    """(held, seed, free, fixed, roots) of one assembly: held (n_dofs,) bool = the held_dofs (ground / voltage terminal
    dof arrays) plus dofs no window element touches (element_dofs[elements]) unless tied; a tie class with a held member
    (or an antiperiodic zero class) is held as a whole (seed = the held mask before that propagation, else None); free /
    fixed sorted int64; roots = the tied terminals' lowest dofs. ValueError when a tied terminal's class is held."""
    held = np.ones(constraints.n_dofs, dtype=bool)
    held[element_dofs[elements].ravel()] = False   # dofs no window element touches stay held
    held[constraints.tied] = False   # unless tied: the class stands for them (its other members carry the rows)
    for dofs in held_dofs:
        held[dofs] = True
    seed = None
    if constraints.tied.size:
        propagated = ~np.isnan(constraints.propagate(np.where(held, 0.0, np.nan)))   # incl. zero classes
        if propagated[constraints.tied].any():
            seed, held = held, propagated
    roots = np.array([terminal.dofs[0] for terminal in tied], dtype=np.int64)
    if held[roots].any():
        name = tied[int(np.argmax(held[roots]))].name
        raise ValueError(f"{label}: {name!r} (a current / floating / circuit terminal) is tied through a periodic "
                         'condition to a ground, a voltage terminal or an antiperiodic zero: its potential is not '
                         'floating; move it off the periodic boundary or drive it by voltage')
    return held, seed, np.flatnonzero(~held), np.flatnonzero(held), roots


def propagated_held(values, constraints, seed, held) -> np.ndarray:
    """Held values (n_dofs,) real or complex (set on the held terminals' own dofs, 0 elsewhere) propagated through the
    tie classes when a tied dof is held (seed not None), 0 off the held set."""
    if seed is None:
        return values
    if np.iscomplexobj(values):
        real, imag = (constraints.propagate(np.where(seed, part, np.nan)) for part in (values.real, values.imag))
        return np.where(held, real + 1j * imag, 0.0)
    return np.where(held, constraints.propagate(np.where(seed, values, np.nan)), 0.0)


# --- host set-up shared with the transient solver: the solver object is the AC or transient one ---------------------
def prepare_window(solver, domain) -> None:
    """The shared part of prepare: domain, xp and the material_schema arrays; per mesh kind (straight tetrahedra, or
    triangles planar / axisymmetric) dimensions, the window elements (and their sorted ids `elements`), the Lagrange
    dofs of solver.order, the P0 element_map and the totals' scale (2D planar: thickness, axisymmetric: 2 pi, 3D: 1);
    the post-processing rule degree, the run's conductivity / permittivity names and empty ground / terminal claims.
    ValueError on another mesh kind, axisymmetric tetrahedra, curved tetrahedra or a mesh without window element."""
    solver.domain = domain
    solver.xp = domain.xp
    domain.materials.add_properties(solver.material_schema)
    mesh = domain.mesh
    label = solver.type_label
    if domain.grid_kind == TETRAHEDRON_MESH:
        if solver.axisymmetric:
            raise ValueError(f"{label}: geometry 'axisymmetric' needs a 2D triangle mesh")
        if mesh.edge_midpoints is not None and mesh.curved_elements().any():
            raise NotImplementedError(f'{label}: curved (second-order geometry) tetrahedra are not supported '
                                      '(post-processing uses the affine map): mesh with straight elements')
        solver.dimensions = 3
        solver.window = np.asarray(mesh.window_elements(), dtype=bool)
        solver.dofs = lagrange_dofs_3d(mesh, solver.order)
        solver.element_map = lagrange_dofs_3d(mesh, 0)
        solver.scale = 1.0
    elif domain.grid_kind == TRIANGLE_MESH:
        solver.dimensions = 2
        solver.window = np.asarray(mesh.pml_faces == 0, dtype=bool)
        solver.dofs = lagrange_dofs(mesh, solver.order)
        solver.element_map = lagrange_dofs(mesh, 0)
        solver.scale = 2.0 * math.pi if solver.axisymmetric else solver.thickness
    else:
        raise ValueError(f'{label} runs on triangle or tetrahedron meshes, got {domain.grid_kind!r}')
    solver.elements = np.flatnonzero(solver.window)
    if solver.elements.size == 0:
        raise ValueError(f'{label}: the mesh has no window element')
    solver._post_degree = 2 * solver.order + int(solver.axisymmetric)
    d = solver.dimensions
    solver._material_names = (*CONDUCTIVITY_ARRAYS[:d], *PERMITTIVITY_ARRAYS[:d])
    solver._owner = np.full(solver.dofs.n_dofs, -1, dtype=np.int64)   # index into _boundaries per held / tied dof
    solver._boundaries = []        # grounds and terminals in add order
    solver.terminals = []
    solver.grounds = []


def finalize_checks(solver) -> None:
    """finalize's shared refusals before the host build: a terminal with drive 'circuit' that no external circuit
    names or that misses a model mirror plane (MirrorHost._check_circuit_mirrors), a potential without reference (no
    ground, voltage terminal, infinite-element layer or antiperiodic condition); sets finalize_warnings (3D slivers,
    contact layers) and finalize_notes."""
    unbound = [terminal.name for terminal in solver.terminals
               if terminal.drive == 'circuit' and (solver.circuit is None or not solver.circuit.drives(terminal))]
    if unbound:
        raise ValueError(f"{solver._label()}: terminal(s) {', '.join(unbound)} have drive 'circuit' but no "
                         'external_circuit feature names them')
    solver._check_circuit_mirrors()
    if (not solver.grounds and not any(terminal.drive == 'voltage' for terminal in solver.terminals)
            and not solver._open_reference()):
        raise ValueError(f'{solver._label()} needs a ground, a voltage-driven terminal, infinite elements or an '
                         'antiperiodic condition: without one the potential has no reference')
    solver.finalize_warnings = ((sliver_warnings(solver.domain.mesh) if solver.dimensions == 3 else [])
                                + contact_layer_warnings(solver.contact_layers, solver._label()))
    solver.finalize_notes = contact_layer_notes(solver.contact_layers, solver._label())


def boundary_dofs(dofs, dimensions, entities) -> np.ndarray:
    """Sorted int64 dofs of a Lagrange map on mesh boundary entities: triangle mesh edges or tetrahedron mesh
    faces."""
    entities = np.asarray(entities, dtype=np.int64)
    if dimensions == 3:
        return dofs.face_dofs(entities)
    return dofs.edge_dofs(entities)


def add_periodic_pairs(solver, destination, source, sign) -> None:
    """Tie full-numbering dofs V_destination = sign V_source (+1 periodic, -1 antiperiodic; fem.periodic_constraints)
    in the same classes as the tied terminals' electrode ties (solver._periodic_pairs; the classes and the host are
    rebuilt); none on dofs a contact layer doubles."""
    destination = np.asarray(destination, dtype=np.int64).reshape(-1)
    solver._refuse_film_ties(destination, source)
    solver._periodic_pairs.append((destination, np.asarray(source, dtype=np.int64).reshape(-1),
                                   np.broadcast_to(np.asarray(sign, dtype=np.float64), destination.shape)))
    solver._constraints = None
    solver._host_dirty = True


def tie_constraints(solver) -> PeriodicConstraints:
    """The tie classes on the full numbering (terminal_ties of the current / floating / circuit terminals and the
    periodic pairs), kept in solver._constraints until a tied terminal or a pair is added (which reset it to None)."""
    if solver._constraints is None:
        solver._constraints = terminal_ties(solver.dofs.n_dofs, [terminal for terminal in solver.terminals
                                                                 if terminal.drive != 'voltage'],
                                            solver._periodic_pairs, solver._label)
    return solver._constraints


def host_material(domain, name) -> np.ndarray:
    """A material array as host float64 (n_elements,)."""
    return np.asarray(to_host(getattr(domain.materials, name)), dtype=np.float64).reshape(-1)


def validated_check(domain) -> ModelCheck:
    """The ModelCheck of values a model build has already judged (validation and the builder: soft ranges, waveforms):
    the domain's own, silent when overridden on a model build (domain.mesh_name set), which reported them."""
    check = model_check_of(domain)
    return reported_elsewhere() if check.level != ERROR and getattr(domain, 'mesh_name', '') else check


def window_materials(solver) -> tuple:
    """(sigma_dc, eps_dc) host float64 (n_elements, d) per axis of the run; ValueError unless sigma_dc is finite and
    >= 0 and eps_dc finite and > 0 in every window element."""
    d = solver.dimensions
    sigma = np.stack([host_material(solver.domain, name) for name in CONDUCTIVITY_ARRAYS[:d]], axis=1)
    eps = np.stack([host_material(solver.domain, name) for name in PERMITTIVITY_ARRAYS[:d]], axis=1)
    window = solver.window
    if not (np.isfinite(sigma[window]).all() and (sigma[window] >= 0.0).all()):
        raise ValueError(f'{solver._label()}: sigma_dc must be finite and >= 0 in every window element')
    if not (np.isfinite(eps[window]).all() and (eps[window] > 0.0).all()):
        raise ValueError(f'{solver._label()}: eps_dc must be finite and > 0 in every window element')
    return sigma, eps


def held_reduction(solver, constraints, tied, unknowns='unknowns') -> tuple:
    """(held, seed, free, fixed, roots, reduction) of one host build: terminal_partition with the held dofs of the
    grounds, the voltage terminals and an infinite-element layer's outer surface (ground at infinity), the
    MasterSlaveReduction of the free dofs; hints the host solver at the reduced size + the external circuit's rows and
    refuses a host (not cuDSS) system over the SuperLU limit (unknowns: their name in that message)."""
    held_dofs = [ground.dofs for ground in solver.grounds] + [terminal.dofs for terminal in solver.terminals
                                                             if terminal.drive == 'voltage']
    if solver._infinite is not None:
        held_dofs.append(solver._infinite_dofs)   # ground at infinity
    held, seed, free, fixed, roots = terminal_partition(solver.dofs.element_dofs, solver.elements, constraints,
                                                        held_dofs, tied, solver._label())
    reduction = constraints.reduction(free)
    size = reduction.n_reduced + (0 if solver.circuit is None else solver.circuit.n_rows)
    solver.host_solver.hint_unknowns(size)
    rows, elements = solved_rows(solver.dofs.n_dofs, free, reduction), element_mask(solver.dofs.mesh, solver.elements)
    for n_rows in {reduction.n_reduced, size}:
        expect_order(solver.host_solver, solver.dofs, rows, n_rows=n_rows, elements=elements)
    limit = SPLU_3D_LIMIT_UNKNOWNS if solver.dimensions == 3 else SPLU_LIMIT_UNKNOWNS
    if size > limit and runtime_superlu_sized(solver.host_solver, size):
        raise ValueError(f'{solver._label()}: {size:,} {unknowns} exceed the {limit:,} limit of the host direct '
                         'solver: coarsen the mesh, use linear elements or run on the gpu with cuDSS, or take '
                         f'{host_library_remedy()}')
    return held, seed, free, fixed, roots, reduction


def element_rule_values(dofs, vectors, chunk, degree, dimensions, axisymmetric=False) -> tuple:
    """([(V (m, q), grad V (m, q, d)) per nodal vector of `vectors`], weights (m, q): rule weight x det J, x r when
    axisymmetric) at the triangle_rule / tetrahedron_rule(degree) points of mesh elements `chunk` (sorted)."""
    if dimensions == 3:
        parts = [rule_values_3d(dofs, vector, chunk, degree) for vector in vectors]
        return [(potential, gradient) for potential, gradient, _ in parts], parts[0][2]
    rule = triangle_rule(degree)
    reference = np.ascontiguousarray(np.broadcast_to(rule.points, (chunk.size, *rule.points.shape)))
    parts = [lagrange_at(dofs, vector, chunk, reference) for vector in vectors]
    geometry = element_geometry(dofs.mesh, chunk, rule.points, dofs.geometry_order)
    weights = rule.weights[None, :] * geometry.determinant
    if axisymmetric:
        weights = weights * geometry.points[..., 0]
    return parts, weights


class ElementRuleCache:
    """element_rule_values with the mesh-constant part kept: for a fixed sorted element list of one dof map the rule
    weights (x det J, x r axisymmetric) and inverse Jacobians (2D per point (m, q, 2, 2): curved elements map
    isoparametrically; 3D affine (m, 3, 3)) are built once, the reference basis is shared, so values() costs one
    gather and two thin contractions per vector. Keyed by the dof map OBJECT: the owner rebuilds it when `dofs` is
    another object (contact layers split the map at create). Memory per element: 5 q (2D) / 9 + q (3D) float64 +
    one int64 (rule_cache_bytes)."""

    def __init__(self, dofs, elements, degree, dimensions, axisymmetric=False):
        elements = np.asarray(elements, dtype=np.int64)
        self.dofs = dofs
        self.elements = elements
        self.dimensions = dimensions
        mesh = dofs.mesh
        if dimensions == 3:
            rule = tetrahedron_rule(min(max(int(degree), 1), TETRAHEDRON_MAX_DEGREE))
            basis, reference_gradients = lagrange_basis_3d(dofs.order, rule.points)
            self._rows = elements                              # dofs.element_dofs is indexed by mesh element
            self.inverse = np.empty((elements.size, 3, 3))
        else:
            rule = triangle_rule(degree)
            basis, reference_gradients = lagrange_basis(dofs.order, rule.points)
            positions = dofs.element_position[elements]
            if (positions < 0).any():
                raise ValueError('ElementRuleCache: elements outside the dof map')
            self._rows = positions
            self.inverse = np.empty((elements.size, rule.weights.size, 2, 2))
        self.weights = np.empty((elements.size, rule.weights.size))
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            if dimensions == 3:
                geometry = tetrahedron_geometry(mesh, chunk)
                self.inverse[start:start + chunk.size] = geometry.inverse
                self.weights[start:start + chunk.size] = np.abs(geometry.determinant)[:, None] * rule.weights[None, :]
                continue
            geometry = element_geometry(mesh, chunk, rule.points, dofs.geometry_order)
            weights = rule.weights[None, :] * geometry.determinant
            if axisymmetric:
                weights = weights * geometry.points[..., 0]
            self.weights[start:start + chunk.size] = weights
            self.inverse[start:start + chunk.size] = geometry.inverse
        self.corners = (barycentric_3d if dimensions == 3 else barycentric)(rule.points)   # (q, d + 1), linear fields
        self._basis = np.ascontiguousarray(np.asarray(basis).T)   # (n, q)
        n_local, q, d = basis.shape[-1], rule.weights.size, dimensions
        self._gradient_basis = np.ascontiguousarray(np.asarray(reference_gradients).transpose(1, 0, 2)).reshape(
            n_local, q * d)                                     # (n, q d)

    def values(self, vectors, rows) -> tuple:
        """([(V (m, q), grad V (m, q, d)) per nodal vector of `vectors`], weights (m, q)) at cached elements `rows` (a
        slice or index array into the cache's element list), as element_rule_values."""
        inverse = self.inverse[rows]
        if self.dimensions == 3:
            inverse = inverse[:, None]                          # (m, 1, 3, 3): affine, every point alike
        dof_rows = self.dofs.element_dofs[self._rows[rows]]
        count, d = dof_rows.shape[0], self.dimensions
        parts = []
        for vector in vectors:
            local = np.asarray(vector)[dof_rows]                # (m, n)
            # einsum, not a BLAS GEMM: thin products (n <= 10 columns) on which a threaded BLAS spins
            potential = np.einsum('mn,nq->mq', local, self._basis)
            reference = np.einsum('mn,nk->mk', local, self._gradient_basis).reshape(count, -1, d)
            gradient = reference[..., 0, None] * inverse[..., 0, :]   # rows x J^-1 (physical_gradients)
            for axis in range(1, d):
                gradient += reference[..., axis, None] * inverse[..., axis, :]
            parts.append((potential, gradient))
        return parts, self.weights[rows]


def rule_cache_bytes(n_elements, dimensions, order, axisymmetric=False) -> int:
    """Host bytes of an ElementRuleCache over n_elements at the post-processing degree 2 order (+1 axisymmetric)."""
    degree = 2 * order + int(axisymmetric)
    if dimensions == 3:
        points = tetrahedron_rule(min(max(degree, 1), TETRAHEDRON_MAX_DEGREE)).weights.size
        return int(n_elements) * (8 * (9 + points) + 8)
    points = triangle_rule(degree).weights.size
    return int(n_elements) * (8 * 5 * points + 8)


def locate_window_point(domain, window, dimensions, point, label) -> tuple:
    """(element, reference point (d,)) of a point [m] ((x, y) or (x, y, z)) in a window element; ValueError outside."""
    point = np.asarray(point, dtype=np.float64).reshape(-1)
    if dimensions == 3:
        elements, reference = domain.locate(point[:3].reshape(1, 3))
    else:
        location = domain.located(point[:2].reshape(1, 2)).location
        elements, reference = location.element, location.reference
    element = int(elements[0])
    if element < 0 or not window[element]:
        raise ValueError(f'{label}: probe at {tuple(float(value) for value in point)} m lies outside the window '
                         'elements')
    return element, np.array(reference[0], dtype=np.float64)


class MirrorHost(ElementMirrorPlanes):
    """Model mirror planes of PotentialACFEMPhysics and PotentialTransientFEMPhysics on solver.ElementMirrorPlanes
    (the plane tests of every potential solver on elements). The potential is even across every plane: its face there
    is the insulated default, no ground / terminal acts on it (validation), so the drawn window is half (a quarter, ...)
    of the unfolded device. Totals count the unfolded device as the DC types do: a ground / terminal reaching a plane
    joins its image in parallel (`mirror_factor` 2 per reached plane: its current, a current drive's value and a
    circuit port's current are the unfolded terminal's; its image off a plane is another terminal), window totals x
    window_mirror_factor, films, shells and volume sources x the factor of their nodes; the current balance is checked
    on the drawn values. Set once at create before any feature. The host gives domain, dimensions, axisymmetric,
    scale, dofs, terminals, _boundaries, contact_layers, current_shells, _periodic and _label()."""

    @property
    def _axes(self) -> str:
        return 'xyz'[:self.dimensions]

    @property
    def _plane_tolerance(self) -> float:
        return PLANE_TOLERANCE if self.dimensions == 3 else MERGE_TOLERANCE

    def set_mirror_faces(self, faces) -> None:
        """Model mirror planes on the window edge (core.mirror.mirror_faces(spec, physics): every plane is even for this
        type). RuntimeError after a ground, terminal, source, contact layer, shell or periodic condition (their factors
        and checks read the planes); ValueError for a face of an axis the mesh lacks and for x_lo / x_hi of an
        axisymmetric model (the rotation axis and the r_max cylinder are no mirror planes)."""
        faces = frozenset(str(face) for face in faces)
        if (self._boundaries or self.contact_layers or self.current_shells or self._periodic
                or getattr(self, 'sources', ())):
            raise RuntimeError(f'{self._label()}: set the mirror faces before any ground, terminal, source, contact '
                               'layer, current shell or periodic condition')
        bad = sorted(face for face in faces if face[:1] not in self._axes or face[1:] not in ('_lo', '_hi'))
        if bad:
            raise ValueError(f"{self._label()}: mirror faces {', '.join(bad)} are no outer faces of this "
                             f'{self.dimensions}D mesh')
        if self.axisymmetric and faces & {'x_lo', 'x_hi'}:
            raise ValueError(f"{self._label()}: x_lo (the rotation axis) and x_hi (the r_max cylinder) of an "
                             'axisymmetric model are no mirror planes')
        super().set_mirror_faces(faces)

    def _boundary_mirror_factor(self, dofs) -> float:
        """Mirror factor of a ground / terminal on full-numbering dofs: 2 per plane one of its dof points lies on."""
        if not self.mirror_faces:
            return 1.0
        return self._mirror_factor_of(self.dofs.dof_points()[np.asarray(dofs, dtype=np.int64)])

    def _element_mirror_factor(self, mask) -> float:
        """Mirror factor of a set of elements ((n_elements,) bool): 2 per plane one of their nodes lies on."""
        if not self.mirror_faces:
            return 1.0
        mesh = self.domain.mesh
        nodes = (mesh.tets if self.dimensions == 3 else mesh.triangles)[np.asarray(mask, dtype=bool)]
        return self._mirror_factor_of(mesh.points[np.unique(nodes)])

    def _unfolded_scale(self, boundary) -> float:
        """scale x the mirror factor of a ground / terminal: its unfolded current per unit drawn reaction (a current
        drive / circuit port loads its class row with I / this; the port voltage scale is this)."""
        return self.scale * boundary.mirror_factor

    @property
    def total_scale(self) -> float:
        """scale x window_mirror_factor: the unfolded device's share of a quadratic form over the whole window."""
        return self.scale * self.window_mirror_factor

    def _check_circuit_mirrors(self) -> None:
        """ValueError for a circuit terminal that misses a model mirror plane: its image across that plane is a
        separate electrode of the unfolded device, which the netlist (one X device per terminal) cannot connect."""
        window = self.window_mirror_factor
        partial = [terminal.name for terminal in self.terminals
                   if terminal.drive == 'circuit' and terminal.mirror_factor != window]
        if partial:
            raise ValueError(f"{self._label()}: circuit terminal(s) {', '.join(partial)} do not reach every model "
                             f"mirror plane ({', '.join(sorted(self.mirror_faces))}): an image across a plane it "
                             'misses is a separate electrode the external circuit cannot connect (one port per '
                             'terminal); let the terminal reach every plane, or draw the whole model')


class OpenBoundaryHost:
    """Periodic conditions and the infinite-element layer (open_boundaries.py) of PotentialACFEMPhysics and
    PotentialTransientFEMPhysics: one implementation, never a copy. The host gives domain, dimensions, order,
    axisymmetric, window, dofs, grounds, terminals, boundary_dofs, add_periodic_pairs, _refuse_film_layer
    (ContactLayerHost), _host_dirty and _label(); it calls _init_open_boundaries in prepare, assembles every operator
    through _stiffness (stretched in the layer), holds _infinite_dofs at 0 in its partition, calls
    _check_layer_boundaries per host build and counts the current to infinity (reactions on _infinite_dofs) in its
    balance."""

    def _init_open_boundaries(self) -> None:
        """Periodic conditions (PeriodicCondition, destination, source); the infinite-element map, its held dofs (outer
        surface and beyond: 0 V), the dofs inside it and the last current to infinity."""
        self._periodic = []
        self._infinite = None
        self._infinite_dofs = np.zeros(0, dtype=np.int64)
        self._layer_dofs = np.zeros(0, dtype=np.int64)
        self._infinity_current = 0j

    def _open_reference(self) -> bool:
        """An infinite-element layer (ground at infinity) or an antiperiodic condition (no constant mode) fixes the
        potential level."""
        return self._infinite is not None or any(condition.sign < 0.0 for condition, _, _ in self._periodic)

    def _layer_elements(self):
        """(n_elements,) bool: the layer and the elements beyond it (fields read 0 there), None without a layer."""
        return None if self._infinite is None else self._infinite.layer | self._infinite.outside

    def _window_side(self, face) -> np.ndarray:
        """Int64 window edges (2D) / faces (3D) of an outer face."""
        mesh = self.domain.mesh
        return window_faces(mesh, face) if self.dimensions == 3 else window_face_edges(mesh, face)

    def add_periodic_condition(self, condition) -> None:
        """Periodic / sector condition (model.definition_periodic.PeriodicCondition): every V dof on the source face's
        window edge / faces ties to the dof at its image on the destination face, V_dst = sign V_src
        (add_periodic_pairs: the same tie classes as the electrodes; open_boundaries.periodic_face_pairs, unmatched
        points raise); results stay those of the drawn window. Axisymmetric: a translation along z only; beside an
        infinite-element layer its stretch must repeat across the cut; not on a model mirror plane, no rotation beside
        one (ValueError)."""
        from .open_boundaries import check_stretch_periodic, periodic_face_pairs
        faces = tuple(condition.faces)
        clash = sorted(set(faces) & set(self.mirror_faces))
        if clash or (condition.symmetry.kind == 'rotation' and self.mirror_faces):
            raise ValueError(f'{self._label()}: periodic condition {condition.name!r} '
                             + (f"sits on the model mirror plane(s) {', '.join(clash)}" if clash else
                                'is a rotational sector beside model mirror planes (the images would not tile)'))
        if self.axisymmetric and (condition.symmetry.kind == 'rotation' or {'x_lo', 'x_hi'} & set(faces)):
            raise ValueError(f'{self._label()}: an axisymmetric model takes a periodic condition only as a translation '
                             f'along z (y_lo -> y_hi); {condition.name!r} is a {condition.symmetry.kind} on '
                             f"{', '.join(faces)}")
        points = self.dofs.dof_points()
        window = tuple(float(value) for value in self.domain.mesh.window)
        destination, source = periodic_face_pairs(
            condition, points, lambda face: self.boundary_dofs(self._window_side(face)), window, self._label())
        check_stretch_periodic(self._infinite, points, [(condition, destination, source)], window, self._label())
        self.add_periodic_pairs(destination, source, condition.sign)
        self._periodic.append((condition, destination, source))

    def set_infinite_elements(self, mask, kind: str, center, axis: str = 'z', pole_distance: float = 0.0):
        """Infinite-element layer on the masked window elements (fem.infinite_elements.infinite_element_map: kind
        'cartesian' / 'cylindrical' / 'spherical', centre [m] (2 or 3 values), axis (3D cylinders), pole_distance [m],
        0 = the outer surface at infinity): the admittivity there is stretched onto the open exterior (det F F^-1 Y
        F^-T, x r' / r axisymmetric; complex kept), its outer surface (fem.diffusion.layer_outer_surface: window sides
        the layer does not stretch left out) and the elements beyond it are held at V = 0, ground at infinity (a
        reference: no ground feature needed); grounds and terminals inside it or on its outer surface raise at the
        host build. One per physics; returns the map."""
        from ...fem.infinite_elements import infinite_element_map
        from .open_boundaries import check_stretch_periodic, layer_only
        if self._infinite is not None:
            raise ValueError(f'{self._label()}: one infinite-element layer per physics (select every part of it in one '
                             'feature)')
        mesh = self.domain.mesh
        layer = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if layer.size != mesh.n_elements:
            raise ValueError(f'{self._label()} infinite elements: mask has {layer.size} values, expected one per '
                             f'element ({mesh.n_elements})')
        element_nodes = mesh.tets if self.dimensions == 3 else mesh.triangles
        mapping = infinite_element_map(mesh.points, element_nodes, self.window, layer & self.window, kind, center,
                                       axis=axis, pole_distance=float(pole_distance), axisymmetric=self.axisymmetric,
                                       label=f'{self._label()} infinite elements',
                                       model_check=model_check_of(self.domain))
        faces = FACES_3D if self.dimensions == 3 else FACES
        outer = layer_outer_surface(mesh, mapping, [self._window_side(face) for face in faces
                                                    if face not in mapping.layer_faces])
        if not outer.size:
            raise ValueError(f'{self._label()}: the infinite-element layer has no outer surface on the mesh (it must '
                             'end on the window edge or on elements beyond it)')
        self._refuse_film_layer(mapping)
        held = [self.boundary_dofs(outer)]
        if mapping.outside.any():
            held.append(np.unique(self.dofs.element_dofs[mapping.outside]))
        window = tuple(float(value) for value in mesh.window)
        check_stretch_periodic(mapping, self.dofs.dof_points(), self._periodic, window, self._label())
        self._infinite = mapping
        self._infinite_dofs = np.unique(np.concatenate(held))
        self._layer_dofs = layer_only(self.dofs.element_dofs, mapping.layer, mapping.inner)
        self._host_dirty = True
        return mapping

    def _check_layer_boundaries(self) -> None:
        """ValueError for a ground or terminal with dofs inside the layer or on its held outer surface."""
        inside = np.union1d(self._layer_dofs, self._infinite_dofs)
        for name, dofs in [(ground.name, ground.dofs) for ground in self.grounds] + [
                (terminal.name, terminal.dofs) for terminal in self.terminals]:
            if np.isin(dofs, inside).any():
                raise ValueError(f"{self._label()}: '{name}' lies in the infinite-element layer or on its outer surface "
                                 '(source-free open space, ground at infinity): keep grounds and terminals inside the '
                                 'modelled region')

    def _stretched(self, coefficient):
        """SplitCoefficient of a per-element diagonal (n_elements, d) or full (n_elements, d, d) coefficient (real or
        complex; full: a piezoresistive conductivity) with the layer's stretched tensors, and the 3D rule degree (2D:
        None, the split carries it)."""
        mapping = self._infinite
        d = self.dimensions
        if coefficient.ndim == 3:
            tensor = coefficient
        else:
            tensor = np.zeros((coefficient.shape[0], d, d), dtype=coefficient.dtype)
            tensor[:, np.arange(d), np.arange(d)] = coefficient
        function = mapping.stiffness_coefficient(tensor, self.axisymmetric)
        if d == 3:
            return SplitCoefficient(coefficient, function, mapping.layer), mapping.quadrature_degree(2 * self.order)
        degree = mapping.quadrature_degree(stiffness_degree(self.dofs, self.axisymmetric))
        return SplitCoefficient(coefficient, function, mapping.layer, degree=degree), None

    def _stiffness(self, coefficient, elements_mask):
        """Lagrange stiffness of a diagonal (n_elements, d) or full (n_elements, d, d) per-element coefficient over the
        masked elements (stretched in the layer)."""
        degree = None
        if self._infinite is not None:
            coefficient, degree = self._stretched(coefficient)
        if self.dimensions == 3:
            return assemble_lagrange_stiffness_3d(self.dofs, coefficient, elements=np.flatnonzero(elements_mask),
                                                  degree=degree)
        return assemble_stiffness(self.dofs, coefficient, axisymmetric=self.axisymmetric, elements=elements_mask)


class DispersionHost:
    """Dielectric dispersion inputs of PotentialACFEMPhysics and PotentialTransientFEMPhysics: the materials' pole
    tables per region (add_dispersion_poles, from definition_ac.apply_pole_tables at create) and the window's
    core.dielectric_dispersion.ElementDispersion of the allocated dispersion arrays (_dispersion, per host build). One
    implementation, never a copy. The host gives window, domain, _host_material, _host_dirty and _label(); it calls
    _init_dispersion in prepare."""

    def _init_dispersion(self) -> None:
        self._pole_regions = []      # (elements (n_elements,) bool, PoleTerms) per material region with pole tables

    def add_dispersion_poles(self, mask, debye_poles=(), lorentz_poles=(), name='') -> bool:
        """Debye poles [(delta_eps, tau [s]), ...] and Lorentz poles [(delta_eps, omega_0 [rad/s], gamma [rad/s]),
        ...] (core.dielectric_dispersion.PoleTerms; ValueError on bad rows, negative values: _dispersion_check) added
        to eps_r(omega) of the masked window elements ((n_elements,) bool, a material region): eps_inf = eps_dc - their
        delta_eps (and the relaxation's) must stay > 0. False (nothing added) when the mask covers no window
        element or there are no poles."""
        terms = PoleTerms(debye_poles, lorentz_poles, label=f"{self._label()} material '{name}' dispersion poles",
                          model_check=self._dispersion_check())
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if elements.size != self.window.size:
            raise ValueError(f'{self._label()}: dispersion pole mask has {elements.size} values, expected one per '
                             f'element ({self.window.size})')
        elements = elements & self.window
        if terms.empty or not elements.any():
            return False
        self._pole_regions.append((elements, terms))
        self._host_dirty = True
        return True

    def _dispersion_check(self) -> ModelCheck:
        """Judges an active medium (negative loss, strength or Lorentz damping) in the frequency domain."""
        return validated_check(self.domain)

    def _dispersion(self):
        """ElementDispersion of the window (core.dielectric_dispersion) from the allocated dispersion arrays (host
        float64 copies) and the pole regions; None when the materials set none (or every term is 0)."""
        allocated = set(self.domain.materials.property_names())
        arrays = {name: self._host_material(name) for name in DISPERSION_ARRAYS if name in allocated}
        if not arrays and not self._pole_regions:
            return None
        relaxation = None
        if RELAXATION_ARRAYS[0] in arrays:   # the four arrays are allocated together; scripts may skip some
            defaults = {'relaxation_tau': 0.0, 'relaxation_alpha': 0.0, 'relaxation_beta': 1.0}
            relaxation = tuple(arrays[name] if name in arrays else np.full(self.window.size, defaults[name])
                               for name in RELAXATION_ARRAYS)
        dispersion = ElementDispersion(self.window, eps_loss=arrays.get('eps_dc_loss'), relaxation=relaxation,
                                       drude_tau=arrays.get('drude_tau'), poles=self._pole_regions,
                                       label=self._label(), model_check=self._dispersion_check())
        return None if dispersion.empty else dispersion


@dataclass(eq=False)
class ACTerminal:
    """A terminal on boundary dofs (sorted int64, full numbering): drive 'voltage' (value = V [V], held), 'current'
    (value = I [A] injected into the domain, a floating equipotential), 'floating' (an equipotential with net current 0,
    value 0; its potential is solved) or 'circuit' (an external circuit sets circuit_current); voltage / current hold
    the last solved phasors (current > 0 into the domain; whole device: 2D planar x thickness, axisymmetric the whole
    ring, x mirror_factor: 2 per model mirror plane it reaches, its image joining it in parallel; a current drive's
    value and a circuit's current are of that unfolded terminal too)."""
    name: str
    dofs: np.ndarray
    drive: str
    value: complex
    circuit_current: complex = 0j
    voltage: complex = _NAN
    current: complex = _NAN
    mirror_factor: float = 1.0


@dataclass(eq=False)
class ACGround:
    """V = 0 on boundary dofs; current holds the last solved current into the domain there [A] (x mirror_factor, as
    ACTerminal)."""
    name: str
    dofs: np.ndarray
    current: complex = _NAN
    mirror_factor: float = 1.0


@dataclass(eq=False)
class ACSource:
    """A prescribed current: density value [A/m^2] on the facets or [A/m^3] in the elements of `region`
    (boundary_currents.SourceRegion), total (conduction + displacement), > 0 into the domain; the last solve's area /
    volume mean of V and the injected current (whole device: value x region.total) as phasors."""
    region: SourceRegion
    value: complex
    voltage: complex = _NAN
    current: complex = _NAN

    @property
    def name(self) -> str:
        return self.region.name


def _phasor(amplitude, phase) -> complex:
    return complex(float(amplitude) * np.exp(1j * math.radians(float(phase))))


def _tensor_admittivity(conductivity, diagonal, window) -> np.ndarray:
    """(n_elements, d, d) complex admittivity: the full conductivity tensor (n_elements, d, d) plus the per-axis
    diagonal (n_elements, d) (j omega eps0 eps), 0 off the window."""
    dims = diagonal.shape[1]
    admittivity = conductivity.astype(np.complex128)
    admittivity[:, np.arange(dims), np.arange(dims)] += diagonal
    return np.where(window[:, None, None], admittivity, 0.0)


@dataclass(frozen=True, eq=False)
class _HostSystem:
    """Host arrays of one assembly: the full complex operator over the window elements (reactions), its free x held
    coupling block, the tie classes (PeriodicConstraints) and the MasterSlaveReduction of the free dofs onto their
    class roots, the solved matrix P^T K_ff P, the sorted free / held dofs and the held mask, seed (the held mask before
    propagation through the classes when a tied dof is held, else None: held values then propagate per solve), the
    tied (current / floating / circuit) terminals with their reduced columns, the per-element admittivity
    (n_elements, d) [S/m] ((n_elements, d, d) with a piezoresistive change) and, with an infinite-element layer, its real stretched loss (Re Y) / permittivity (eps0 Re
    eps) matrices and the dielectric-loss one (omega eps0 (-Im eps), None when the layer has none) (layer elements
    only: the exterior's share of joule_loss, dielectric_loss and electric_energy), else None."""
    operator: object
    coupling: object
    constraints: object
    reduction: object
    matrix: object
    free: np.ndarray
    fixed: np.ndarray
    held: np.ndarray
    seed: object
    floating: tuple
    columns: np.ndarray
    admittivity: np.ndarray
    layer_terms: object = None

    @property
    def n_unknowns(self) -> int:
        return self.reduction.n_reduced


class PotentialACFEMPhysics(MirrorHost, CurrentSourceHost, OpenBoundaryHost, ContactLayerHost, ShellHost,
                            DispersionHost, MovingMeshHost, PhysicsSolver):
    """-div(Y grad V) = 0, Y = sigma + j omega eps0 eps, at one frequency on a fem.domain.TriangleDomain (planar per
    `thickness` of depth, or axisymmetric) or fem.domain3d.TetrahedronDomain (window elements; dofs no window element
    touches are held at 0): host complex factor of the reduced system, GMRES on the old factor after an operator
    change; a frequency change rebuilds. Model mirror planes: MirrorHost."""

    name = 'currents_ac'
    type_label = 'electric_currents_ac'
    material_schema = dict(CURRENTS_AC_SCHEMA)

    def __init__(self, domain, frequency: float, discretization: str = 'quadratic', axisymmetric: bool = False,
                 thickness: float = 1.0, host_solver=None):
        if not (math.isfinite(frequency) and frequency >= 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency >= 0 Hz (0: DC conduction), got {frequency}')
        if discretization not in ORDERS:
            raise ValueError(f"discretization must be one of {', '.join(ORDERS)}, got {discretization!r}")
        if not (math.isfinite(thickness) and thickness > 0.0):
            raise ValueError(f'{self.type_label}: thickness must be finite and > 0 m, got {thickness}')
        self.frequency = float(frequency)
        self.omega = 2.0 * math.pi * self.frequency
        self.order = ORDERS[discretization]
        self.axisymmetric = bool(axisymmetric)
        self.thickness = float(thickness)
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver)
        self.circuit = None          # external circuit coupling (core.circuit FieldCircuit), None without one
        self.finalize_warnings = []
        self.runtime_warnings = []   # append-only (field laws); the studies log new ones
        self._field_laws = None      # field_law_ac.ACFieldLaws of add_field_law, None without
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the conductivity / permittivity arrays, build the dof maps (clears grounds, terminals, sources and
        probes); assembly is deferred."""
        prepare_window(self, domain)
        self._init_sources()         # prescribed currents (boundary_currents.CurrentSourceHost): ACSource
        self._field_names = element_field_names(self.dimensions)
        self.probes = []             # (FieldProbe, element, reference)
        self.values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        self._init_contact_layers()  # films split self.dofs at create (contact_layers.ContactLayerHost)
        self._init_shells()          # current shells (shells.ShellHost): tangential terms, no renumbering
        self._init_moving_mesh()     # moving mesh (moving_geometry.MovingMeshHost): self.dofs on the deformed view
        self._periodic_pairs = []    # (destination, source, sign) full-numbering ties (add_periodic_pairs)
        self._constraints = None     # PeriodicConstraints of the electrode ties + periodic pairs, None: rebuild
        self._split = ReducedSplit()   # free x free / free x held slot maps kept across re-assemblies
        self._host = None
        self._host_dirty = True
        self._source_dirty = True
        self._operator_revision = 0
        self._n_harmonic_solves = 0
        self._totals = {}
        self._init_dispersion()     # pole tables of the material regions (DispersionHost)
        self._permittivity = None    # (n_elements, d) eps0 Re eps(omega) of the last assembly (w_e, forces)
        # Delta rho / rho0 of the resistivity_change slot (float32 (6, n_elements) on the run backend), None until a
        # solid_currents_piezoresistive transfer: sigma_dc becomes a full tensor at the next assembly
        self._resistivity_change = None
        self._dielectric_loss = None   # (n_elements, d) omega eps0 (-Im eps) [S/m], None without dielectric loss
        self._init_open_boundaries()
        n_elements = domain.mesh.n_elements
        self._element_values = {name: np.zeros(n_elements) for name in self._field_names}
        self._state = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in self._field_names}

    def finalize(self) -> None:
        """Build the host system early (bad materials, oversized systems fail before the first solve). Errors: no
        ground, voltage terminal, infinite-element layer or antiperiodic condition (no reference potential), a circuit
        terminal no external circuit names (finalize_checks)."""
        finalize_checks(self)
        self._build_host()

    def materials_changed(self, names) -> None:
        if set(names) & AC_OPERATOR_ARRAYS:
            self._host_dirty = True

    def set_frequency(self, frequency) -> None:
        """New frequency [Hz] (a reused sweep build): the operator is re-assembled (the dispersion evaluated at the
        new frequency; the slot maps of the reduction are kept), RecycledFactor solves by GMRES on the old factor or
        refactorises (a factor never serves another frequency exactly)."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency >= 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency >= 0 Hz (0: DC conduction), got {frequency}')
        if frequency != self.frequency:
            self.frequency = frequency
            self.omega = 2.0 * math.pi * frequency
            self._host_dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next step re-solves when an input changed."""
        for probe, _element, _reference in self.probes:
            probe.clear()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when materials, terminals, sources or the frequency changed (always at the first call); probes
        sample after a re-solve and at every dt = inf call."""
        quasi_static_step(t, dt, self._host_dirty or self._source_dirty or self._n_harmonic_solves == 0,
                          self._re_solve, self._record_probes)

    def _re_solve(self):
        if self._host_dirty:
            self._build_host()
        if self._field_laws is not None:
            self._host = self._field_laws.solve()
            self._operator_changed()
        self._solve()
        self._publish()
        self._source_dirty = False

    # --- field-dependent conductivity (field_law_ac.py) -----------------------------------
    def add_field_law(self, law) -> None:
        """Solve sigma_dc of law.elements from the law sigma(|E|) (field_law.FieldLaw) inside every solve; laws on
        disjoint elements. What it does not go with raises at the host build (ACFieldLaws.linear_part, set_rest) or at
        the solve (an external circuit at 0 Hz)."""
        if self._field_laws is None:
            self._field_laws = ACFieldLaws(self)
        self._field_laws.add(law)
        self._host_dirty = True

    def field_law_arrays(self, property_name) -> tuple:
        """The material arrays a field law of property_name must set (one per axis of the run)."""
        return tuple(name for name in self._material_names if name.startswith(property_name))

    @property
    def field_law_window(self) -> np.ndarray:
        """(n_elements,) bool host: where a field law may sit."""
        return self.window

    def field_law_inputs_changed(self) -> None:
        """The other quantities a field law reads were re-set (FieldLaw.set_inputs): solve again at the next step."""
        self._source_dirty = True

    @property
    def last_converged(self) -> bool:
        return self._field_laws is None or self._field_laws.last_converged

    @property
    def last_warning(self):
        return None if self._field_laws is None else self._field_laws.last_warning

    @property
    def n_unconverged(self) -> int:
        return 0 if self._field_laws is None else self._field_laws.n_unconverged

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        """The per-element fields plus the conductivity / (static) permittivity arrays of the run's axes."""
        state = dict(self._state)
        for array_name in self._material_names:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        """RESISTIVITY_CHANGE_SLOT only: Delta rho / rho0 per element, (6, n_elements) Voigt xx, yy, zz, yz, xz, xy on
        this mesh (solid_currents_piezoresistive), copied into a float32 buffer; the operator is re-assembled and
        refactorised at the next step."""
        if name != RESISTIVITY_CHANGE_SLOT:
            raise ValueError(f"{self._label()} accepts the source '{RESISTIVITY_CHANGE_SLOT}' only; got '{name}'")
        xp = self.xp
        shape = (6, self.domain.mesh.n_elements)
        if tuple(array.shape) != shape:
            raise ValueError(f"{self._label()}: source '{RESISTIVITY_CHANGE_SLOT}' of shape {tuple(array.shape)}, "
                             f'expected {shape} (Voigt Delta per element, same mesh)')
        if self._resistivity_change is None:
            self._resistivity_change = xp.zeros(shape, dtype=DTYPE)
        xp.copyto(self._resistivity_change, xp.asarray(array, dtype=DTYPE), casting='same_kind')
        self._host_dirty = True

    def renderer(self):
        def label():
            return f'f = {self.frequency:.4g} Hz, solve {self.n_solves}'
        if self.dimensions == 3:
            return LagrangeSampleRenderer(self, RENDERER_NAME, CURRENTS_AC_3D_FIELD_INFOS, label)
        return FEMFieldRenderer(self, RENDERER_NAME, CURRENTS_AC_FIELD_INFOS, label)

    # --- properties and records ------------------------------------------------
    @property
    def n_solves(self) -> int:
        return self._n_harmonic_solves

    @property
    def host_factor_bytes(self):
        """Host factor bytes of the last factorisation (Simulation.memory_report), None before one."""
        return self._factor.factor_bytes

    def scalars(self) -> dict:
        """joule_loss [W] (time average int Re(Y) |E|^2 / 2: conduction Re sigma(omega) plus dielectric omega eps0
        (-Im eps(omega))), dielectric_loss [W] (its dielectric part), electric_energy [J] (time average int eps0
        Re eps(omega) |E|^2 / 4), per terminal <terminal>_<TERMINAL_RESULT_KEYS>, per ground <ground>_current_re /
        _im, per prescribed current <source>_<SOURCE_RESULT_KEYS>, with infinite elements exterior_current_re / _im [A]
        (the current to infinity, > 0 out); whole device (2D planar x thickness, axisymmetric whole ring, the images
        over the model mirror planes: MirrorHost); {} before a solve."""
        if self._n_harmonic_solves == 0:
            return {}
        values = dict(self._totals)
        for terminal in self.terminals:
            result = self.terminal_results(terminal)
            values.update({f'{terminal.name}_{key}': result[key] for key in TERMINAL_RESULT_KEYS})
        for ground in self.grounds:
            values[f'{ground.name}_current_re'] = ground.current.real
            values[f'{ground.name}_current_im'] = ground.current.imag
        for source in self.sources:
            result = self.source_results(source)
            values.update({f'{source.name}_{key}': result[key] for key in SOURCE_RESULT_KEYS})
        for layer in self.contact_layers:
            result = self.contact_layer_results(layer)
            values.update({f'{layer.name}_{key}': result[key] for key in AC_FILM_SCALAR_KEYS})
        values.update(self._shell_scalars(self.values, self._mean_square()))   # <shell>_loss [W], _energy [J]
        if self._infinite is not None:   # the current to infinity, > 0 out (_infinity_current: drawn, flows in)
            exterior = -self.window_mirror_factor * self._infinity_current
            values.update(zip(EXTERIOR_CURRENT_KEYS, (exterior.real, exterior.imag)))
        return values

    def contact_layer_results(self, layer) -> dict:
        """current_re / current_im [A]: the phasor through the film from its inner to its outer side, int (G + j omega
        C) (V_in - V_out) dS; loss [W]: time average int G |V_in - V_out|^2 / 2 dS; energy [J]: time average int C
        |V_in - V_out|^2 / 4 dS (0 Hz: DC values, G dV^2 and C dV^2 / 2) of the last solve; whole device (2D planar x
        thickness, axisymmetric the whole ring, x the mirror factor of its nodes: the unfolded film). Part of
        joule_loss / electric_energy; the loss also in q_joule (contact_layers header "Heat")."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: contact layer '{layer.name}' needs a solve first")
        first, second, (conductance, capacitance) = self._film_terms(layer)
        jump = film_jump(self.values, first, second)
        scale = self.scale * self._facet_mirror_factor(layer.facets)
        current = scale * (film_flux(jump, conductance) + 1j * self.omega * film_flux(jump, capacitance))
        mean_square = self._mean_square()
        return {'current_re': float(np.real(current)), 'current_im': float(np.imag(current)),
                'loss': scale * mean_square * film_quadratic(jump, conductance),
                'energy': 0.5 * scale * mean_square * film_quadratic(jump, capacitance)}

    def work_counters(self) -> dict:
        """Solves; factorisations / recycled GMRES are the 'linear' role's record, or added here for a private
        (script) solver."""
        counters = {'solves': self._n_harmonic_solves}
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        if self._field_laws is not None:
            counters.update(self._field_laws.work_counters())
        return counters

    def solve_summary(self):
        """One log line: back end, unknowns, circuit rows, solves, factorisations and recycled solves."""
        if self._host is None:
            return None
        solver = self.host_solver
        rows = 0 if self.circuit is None else self.circuit.n_rows
        mesh = 'tetrahedra' if self.dimensions == 3 else 'triangles'
        laws = ('' if self._field_laws is None else
                f', {self._field_laws.n_iterations} field-dependent material Newton iterations')
        return (f'{solver.back_end} P{self.order} {mesh} at {self.frequency:.4g} Hz, {self._host.n_unknowns:,} '
                f'unknowns + {rows} circuit rows, {self._n_harmonic_solves} solves, {solver.n_factorizations} '
                f'factorisations, {solver.n_recycled_solves} recycled ({solver.total_recycled_iterations} GMRES '
                'iterations)' + laws)

    def conservation_records(self):
        """ConservationSolver: terminal_current_sum of the last solve, |sum of the terminal, ground and prescribed
        currents| / their gross (every other boundary is insulating, so it is the solve's residual; each source counts
        in the gross by itself, so sources that balance each other keep the scale), on the drawn window (each
        current / its mirror factor: the unfolded sums are that times the window's images); [] before a solve."""
        if self._n_harmonic_solves == 0:
            return []
        currents = [boundary.current / boundary.mirror_factor for boundary in (*self.terminals, *self.grounds)]
        currents += [source.value * source.region.drawn for source in self.sources]
        if self._infinite is not None:   # the current to infinity (the layer's held outer surface)
            currents.append(self._infinity_current)
        check = 'terminal_current_sum'
        if len(currents) < 2:
            return [{'check': check, 'skipped': 'fewer than two terminals / grounds / sources'}]
        gross = float(sum(abs(current) for current in currents))
        if not gross > 0.0:
            return [{'check': check, 'skipped': 'no current flows in the last solve'}]
        total = complex(sum(currents))
        return [{'check': check, 'residual': abs(total) / gross, 'label': f'{self.frequency:.6g} Hz',
                 'terms': {'sum_re': total.real, 'sum_im': total.imag, 'gross': gross},
                 'note': 'complex phasor currents into the domain [A] (whole depth / ring of the drawn window); '
                         'residual = |sum| / sum |I|'}]

    # --- potential API (the definition callbacks) ---------------------------------
    def boundary_dofs(self, entities) -> np.ndarray:
        """Sorted int64 dofs on mesh boundary entities: triangle mesh edges or tetrahedron mesh faces."""
        return boundary_dofs(self.dofs, self.dimensions, entities)

    def add_ground(self, name: str, entities) -> ACGround:
        """V = 0 on boundary entities (triangle edges / tetrahedron faces)."""
        dofs = self._claim(name, entities)
        ground = ACGround(name, dofs, mirror_factor=self._boundary_mirror_factor(dofs))
        self.grounds.append(ground)
        self._host_dirty = True
        return ground

    def add_terminal(self, name: str, entities, drive: str = 'voltage', voltage: float = 1.0, current: float = 1e-3,
                     phase: float = 0.0) -> ACTerminal:
        """Terminal on boundary entities: drive 'voltage' (V = voltage e^(j phase deg)), 'current' (I = current e^(j
        phase deg) into the domain, whole device; a floating equipotential), 'floating' (an equipotential with net
        current 0, its potential solved; voltage / current / phase ignored) or 'circuit' (set by an external
        circuit). Reaching model mirror planes, the current (given and solved) is the unfolded terminal's."""
        if drive not in TERMINAL_DRIVES:
            raise ValueError(f"terminal '{name}': drive must be one of {TERMINAL_DRIVES}, got {drive!r}")
        amplitude = {'voltage': voltage, 'current': current}.get(drive, 0.0)
        value = _phasor(amplitude, phase)
        dofs = self._claim(name, entities)
        terminal = ACTerminal(name, dofs, drive, value, mirror_factor=self._boundary_mirror_factor(dofs))
        self.terminals.append(terminal)
        if drive != 'voltage':
            self._constraints = None   # a new electrode class
        self._host_dirty = True
        return terminal

    def add_current_density(self, name: str, facets, value: float, phase: float = 0.0, outlines=()) -> ACSource:
        """Prescribed normal current density J_n = value e^(j phase deg) [A/m^2] (total: conduction + displacement), > 0
        into the domain: on mesh boundary entities `facets` (outer faces; triangle edges / tetrahedron faces) and as a
        sheet source on object `outlines` (their parts on mirror planes and periodic faces left out). Refusals:
        boundary_currents. The current leaves through a ground, a terminal or infinity (finalize needs one)."""
        return self._add_source(self._boundary_region(name, facets, outlines), value, phase)

    def add_current_source(self, name: str, mask, value: float, phase: float = 0.0) -> ACSource:
        """Volume current source q = value e^(j phase deg) [A/m^3] (-div J = q, J total) on the window elements where
        mask ((n_elements,) bool) is set."""
        return self._add_source(self._volume_region(name, mask), value, phase)

    def _add_source(self, region, value, phase) -> ACSource:
        source = ACSource(region, 0j)
        self.set_source_value(source, value, phase)
        self.sources.append(source)
        self._host_dirty = True   # _check_sources runs per host build
        return source

    def set_source_value(self, source: ACSource, amplitude: float, phase: float = 0.0) -> None:
        """New density amplitude and phase [deg] of a prescribed current (swept feature values): the right-hand side
        only."""
        if not (math.isfinite(amplitude) and math.isfinite(phase)):
            raise ValueError(f"{self._label()}: {source.region.kind} '{source.name}': amplitude and phase must be "
                             f'finite, got {amplitude}, {phase}')
        source.value = _phasor(amplitude, phase)
        self._source_dirty = True

    def source_results(self, source: ACSource) -> dict:
        """SOURCE_RESULT_KEYS of the last solve: the area / volume mean of V, the injected current I (whole device) and
        S = V I* / 2 (0 Hz: V I), exactly int V J_n* / 2 dS as the density is uniform: power Re S (> 0: fed into the
        domain) and reactive_power Im S [var] (< 0: capacitive)."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: {source.region.kind} '{source.name}' needs a solve first")
        voltage, current = source.voltage, source.current
        apparent = self._mean_square() * voltage * np.conj(current)
        return {'voltage_re': voltage.real, 'voltage_im': voltage.imag, 'current_re': current.real,
                'current_im': current.imag, 'power': float(apparent.real), 'reactive_power': float(apparent.imag)}

    def add_periodic_pairs(self, destination, source, sign) -> None:
        """Tie full-numbering dofs V_destination = sign V_source (+1 periodic, -1 antiperiodic;
        fem.periodic_constraints) in the same classes as the current / circuit terminals' electrode ties; held values
        (grounds, voltage terminals) propagate through the classes. None on dofs a contact layer doubles."""
        add_periodic_pairs(self, destination, source, sign)

    def set_terminal_value(self, terminal: ACTerminal, amplitude: float, phase: float = 0.0) -> None:
        """New voltage [V] or current [A] amplitude (phase [deg]) of a voltage / current terminal (swept feature
        values)."""
        if terminal.drive == 'circuit':
            raise ValueError(f"terminal '{terminal.name}' is driven by an external circuit; its current is solved")
        if terminal.drive == 'floating':
            raise ValueError(f"terminal '{terminal.name}' is floating: its net current is 0 and its potential solved")
        terminal.value = _phasor(amplitude, phase)
        self._source_dirty = True

    def terminal_results(self, terminal: ACTerminal) -> dict:
        """TERMINAL_RESULT_KEYS of the last solve: voltage and current phasors, Z = V / I (other drives and prescribed
        currents included, as they act), power Re(V I*) / 2 (> 0: the domain absorbs), plus drive. A floating terminal's
        current is the solve residual (~0) and its impedance NaN."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: terminal '{terminal.name}' needs a solve first")
        voltage, current = terminal.voltage, terminal.current
        impedance = voltage / current if current != 0 and terminal.drive != 'floating' else _NAN
        return {'voltage_re': voltage.real, 'voltage_im': voltage.imag, 'current_re': current.real,
                'current_im': current.imag, 'impedance_re': impedance.real, 'impedance_im': impedance.imag,
                'power': self._mean_square() * (voltage * np.conj(current)).real, 'drive': terminal.drive}

    def admittance_matrix(self) -> tuple:
        """(names, Y): the complex Maxwell admittance matrix [S] of every terminal in add order (voltage, current,
        floating and circuit drives alike; grounds are the reference at 0 V), I = Y V with I the currents into the
        domain (whole device: 2D planar x thickness, axisymmetric the whole ring; each row x its terminal's
        mirror_factor, the unfolded terminal's current with every image at its potential: mixed factors make Y
        nonsymmetric, terminal_network) at the operator of the last solve
        (0 Hz: the real conductance matrix in complex dtype). Re Y: conductance [S], Im Y / omega: capacitance [F].
        Built on the kept factor without refactorising: one hybrid column per terminal (a voltage terminal at 1 V, a
        tied terminal fed 1 A, every other terminal input 0, prescribed currents off, an external circuit open), all
        solved as one block, then
        terminal_network.maxwell_from_hybrid with the tied terminals flipped on the drawn values, rows scaled by the
        mirror factors. The columns are the operator's own unit responses (the prescribed currents never enter them), so
        the solved fields, terminal phasors and solve count stay as they are. Without a
        ground the rows sum to 0 (Y singular). RuntimeError before a solve or after an unsolved operator change;
        ValueError without terminals, when a tied terminal couples to nothing or with a field-dependent material."""
        if self._field_laws is not None:
            raise ValueError(f'{self._label()}: an admittance matrix needs materials that do not depend on the field '
                             f'({self._field_laws.names} does): current and voltage are not proportional')
        host = self._solved_host('admittance_matrix')
        terminals = list(self.terminals)
        if not terminals:
            raise ValueError(f'{self._label()}: admittance_matrix needs at least one terminal')
        flip = np.array([terminal.drive != 'voltage' for terminal in terminals], dtype=bool)
        return ([terminal.name for terminal in terminals],
                maxwell_from_hybrid(self._hybrid_matrix(host, terminals), flip,
                                    [terminal.mirror_factor for terminal in terminals]))

    def impedance_matrix(self) -> tuple:
        """(names, Z = Y^-1) [Ohm] of admittance_matrix: open-circuit impedances, V = Z I (terminal potentials for
        currents fed into the domain, every terminal current-driven). Needs a ground (without one Y is singular);
        ValueError when Y is singular all the same."""
        if not self.grounds:
            raise ValueError(f'{self._label()}: impedance_matrix needs a ground (the reference): with terminals only '
                             'the admittance matrix is singular')
        names, admittance = self.admittance_matrix()
        return names, principal_pivot(admittance, np.ones(len(names), dtype=bool))

    def add_probe_at(self, point, component: str = 'V_abs') -> FieldProbe:
        """Record |V| [V], arg V [deg], |E| [V/m] or |J| [A/m^2] at a point [m] ((x, y) or (x, y, z)) whenever step
        records."""
        if component not in PROBE_COMPONENTS:
            raise ValueError(f'{self.type_label} probe component must be one of {PROBE_COMPONENTS}, got '
                             f'{component!r}')
        element, reference = locate_window_point(self.domain, self.window, self.dimensions, point, self._label())
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, element, reference))
        return probe

    def fem_field(self, component) -> tuple:
        """(DofMap, host values) of a renderer component: V nodal (re, im, abs), the rest per element (P0 map)."""
        if component in NODAL_FIELDS:
            parts = {'V_re': self.values.real, 'V_im': self.values.imag, 'V_abs': np.abs(self.values)}
            return self.reference_dofs, parts[component]
        if component in self._element_values:
            return self.element_map, self._element_values[component]
        if component in self.material_schema:
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)),
                                                dtype=np.float64).reshape(-1)
        raise KeyError(f"{self._label()} has no field '{component}'")

    lagrange_field = fem_field   # the tetrahedron renderer's name of the same read

    def solution_state(self, materials=False) -> dict:
        """Host copies of what the display, scalars and results read: V, the element fields and totals, the terminal,
        ground and source phasors, the circuit currents, the displacement of a moving mesh; materials: the
        conductivity / permittivity arrays (always with a field law, whose solve rewrites them)."""
        state = {'values': self.values.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'totals': dict(self._totals),
                 'terminals': [(terminal.voltage, terminal.current, terminal.circuit_current)
                               for terminal in self.terminals],
                 'grounds': [ground.current for ground in self.grounds],
                 'sources': [(source.voltage, source.current) for source in self.sources],
                 'infinity': self._infinity_current, 'geometry': self._geometry_state()}
        if materials or self._field_laws is not None:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def restore_solution(self, state) -> None:
        self._restore_geometry(state.get('geometry'))
        self.values = state['values'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        self._totals = dict(state['totals'])
        for terminal, (voltage, current, circuit_current) in zip(self.terminals, state['terminals']):
            terminal.voltage, terminal.current, terminal.circuit_current = voltage, current, circuit_current
        for ground, current in zip(self.grounds, state['grounds']):
            ground.current = current
        for source, (voltage, current) in zip(self.sources, state['sources']):
            source.voltage, source.current = voltage, current
        self._infinity_current = state['infinity']
        xp = self.xp
        for name in self._field_names:
            self._state[name][...] = xp.asarray(self._element_values[name], dtype=DTYPE)
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(terminal, column (n_unknowns,), voltage_scale, series, offset)] of the circuit terminals: the field rhs
        gains column x I, the port voltage is voltage_scale (column . x) + series I + offset (the floating unknown: the
        reduced column of the terminal's class root). I is the unfolded terminal's current (its images in parallel:
        the class row takes I / (scale x mirror_factor), voltage_scale = that product, so the port voltage is the
        terminal potential)."""
        ports = []
        for terminal, index in zip(host.floating, host.columns.tolist()):
            if terminal.drive == 'circuit':
                column = np.zeros(host.n_unknowns, dtype=np.complex128)
                scale = self._unfolded_scale(terminal)
                column[index] = 1.0 / scale
                ports.append((terminal, column, scale, 0.0, 0.0))
        return ports

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution of the reduced system for a host rhs (n_unknowns,) on the current factor."""
        return self._factor.solve(self._host.matrix, rhs, self._operator_revision)

    # --- internals ----------------------------------------------------------------
    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    def _dofs_resized(self) -> None:
        """ContactLayerHost: the dofs were split (V restarts at 0 on the new numbering)."""
        self.values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)

    def _claim(self, name, entities) -> np.ndarray:
        """Dofs of a new ground / terminal (claim_boundary); none on a contact layer between two regions (it would short
        the film); under a film on an electrode the film's electrode side (boundary_dofs of the split map)."""
        self._refuse_film_entities(name, entities)
        dofs = claim_boundary(self._owner, self._boundaries, self.boundary_dofs(entities), name, self._label())
        self._note_electrode(name, entities)
        return dofs

    def _material_arrays(self) -> dict:
        """The conductivity / permittivity arrays of the run's axes and the allocated dispersion arrays."""
        materials = self.domain.materials
        allocated = set(materials.property_names())
        names = (*self._material_names, *(name for name in DISPERSION_ARRAYS if name in allocated))
        return {name: getattr(materials, name) for name in names}

    def _host_material(self, name):
        return host_material(self.domain, name)

    def _admittivity(self):
        """admittivity_at the solver's frequency; keeps its permittivity (_permittivity: w_e, forces) and loss
        (_dielectric_loss)."""
        admittivity, self._permittivity, self._dielectric_loss = self.admittivity_at(self.omega)
        return admittivity

    def admittivity_at(self, omega) -> tuple:
        """(Y, permittivity, loss) at omega [rad/s]: (n_elements, d) complex Y = sigma(omega) + j omega eps0 eps(omega)
        per axis, checked on the window (0 off it): sigma_dc / eps_dc static, the dispersion (_dispersion) evaluated at
        this frequency; (n_elements, d, d) when a piezoresistive change is set (sigma_dc (I + Delta)^-1 x the Drude
        factor, plus the diagonal j omega eps0 eps); sigma_dc is 0 in the elements of a field law; eps0 Re eps and
        omega eps0 (-Im eps) (None without a loss)."""
        sigma, eps = window_materials(self)
        window = self.window
        if omega == 0.0 and not (sigma[window] > 0.0).all():
            raise ValueError(f'{self._label()}: at 0 Hz (DC conduction) every window element needs sigma_dc > 0 on '
                             'every axis: an insulator leaves its potential undetermined (mesh only the conductors, '
                             'or use a frequency > 0)')
        dispersion = self._dispersion()
        if self._field_laws is not None:
            sigma = self._field_laws.linear_part(sigma, dispersion)
        strained = strained_conductivity(np.where(window[:, None], sigma, 0.0),
                                         None if self._resistivity_change is None
                                         else to_host(self._resistivity_change), self._label())
        if dispersion is None:
            permittivity = np.where(window[:, None], EPS0 * eps, 0.0)   # w_e (the admittivity has none at 0 Hz)
            if strained is not None:
                return _tensor_admittivity(strained, 1j * omega * EPS0 * eps, window), permittivity, None
            return np.where(window[:, None], sigma + 1j * omega * EPS0 * eps, 0.0), permittivity, None
        eps_inf = eps - dispersion.strength()[:, None]
        if not (eps_inf[window] > 0.0).all():
            model_check_of(self.domain).refuse(
                f'{self._label()}: eps_dc is the static (low-frequency) permittivity eps_s = eps_inf + the relaxation '
                '/ pole strengths delta_eps, but eps_inf = eps_dc - sum delta_eps is '
                f'{float(eps_inf[window].min()):g} <= 0 in some window element: set eps_dc to the static value (not '
                'eps_inf) or lower the strengths', NEGATIVE_EPS_INF_CONSEQUENCE, key=(self.name, 'eps_inf'))
        permittivity = eps + dispersion.permittivity_shift(omega)[:, None]   # (n_elements, d) complex eps_r
        factor = dispersion.conductivity_factor(omega)   # Drude: sigma(omega) / sigma_dc
        if strained is not None:
            admittivity = _tensor_admittivity(strained if factor is None else strained * factor[:, None, None],
                                              1j * omega * EPS0 * permittivity, window)
        else:
            conductivity = sigma if factor is None else sigma * factor[:, None]
            admittivity = np.where(window[:, None], conductivity + 1j * omega * EPS0 * permittivity, 0.0)
        if not np.isfinite(admittivity).all():
            raise ValueError(f'{self._label()}: the dispersive admittivity is not finite at {omega / (2.0 * math.pi):g} Hz (an '
                             'undamped Lorentz pole at its resonance: give it a damping gamma > 0)')
        loss = np.where(window[:, None], -omega * EPS0 * permittivity.imag, 0.0)
        return admittivity, np.where(window[:, None], EPS0 * permittivity.real, 0.0), loss if loss.any() else None

    @property
    def stationary(self) -> bool:
        """0 Hz: DC conduction; the 'phasors' are the DC values, so squared magnitudes are not halved (q_joule = sigma
        E^2, w_e = eps E^2 / 2, power V I) and external circuits use their sources' DC values."""
        return self.omega == 0.0

    def _mean_square(self) -> float:
        """Time average of a squared phasor magnitude: 1 / 2 (peak phasors), 1 at 0 Hz (DC values)."""
        return 1.0 if self.stationary else 0.5

    def _build_host(self):
        """Complex operator over the window elements; held dofs (grounds, voltage terminals, untied dofs no window
        element touches; a class with a held member is held: propagate), the free dofs reduced onto their class roots
        (MasterSlaveReduction, pattern-stable P^T K_ff P: one column per floating terminal and periodic class) and the
        free x held coupling of the rhs (ReducedSplit gathers while pattern and held set repeat)."""
        self._apply_mesh_displacement()   # first: everything below reads self.dofs
        self._check_sources()
        admittivity = self._admittivity()
        operator = self._stiffness(admittivity, self.window).tocsr()
        films = self._film_matrices()
        if films is not None:   # contact layers: (G + j omega C) on the jump (one pattern whatever the frequency)
            if self.omega == 0.0:
                self._refuse_insulating_films('at 0 Hz (DC conduction)')
            operator = pattern_sum([operator, films[0], films[1] * (1j * self.omega)])
        shells = self._shell_matrices()
        if shells is not None:   # current shells: (G_s + j omega C_s) on the tangential gradient
            operator = pattern_sum([operator, shells[0], shells[1] * (1j * self.omega)])
        layer_terms = None
        if self._infinite is not None:   # the exterior's dissipation / stored energy: stretched real layer matrices
            self._check_layer_boundaries()
            layer = self._infinite.layer
            dielectric = self._dielectric_loss
            layer_terms = (self._stiffness(np.ascontiguousarray(admittivity.real), layer).tocsr(),
                           self._stiffness(self._permittivity, layer).tocsr(),
                           None if dielectric is None or not dielectric[layer].any()
                           else self._stiffness(dielectric, layer).tocsr())
        constraints = tie_constraints(self)
        floating = tuple(terminal for terminal in self.terminals if terminal.drive != 'voltage')
        held, seed, free, fixed, roots, reduction = held_reduction(self, constraints, floating, 'complex unknowns')
        reduced, coupling = self._split.split(operator, free, fixed)
        matrix = reduction.reduce(reduced)
        self._host = _HostSystem(operator, coupling, constraints, reduction, matrix, free, fixed, held, seed, floating,
                                 reduction.column_of(roots), admittivity, layer_terms)
        if self._field_laws is not None:
            self._field_laws.set_rest(self._host)
        self._operator_changed()
        self._host_dirty = False
        self._source_dirty = True

    def _operator_changed(self) -> None:
        """self._host is a new operator: no factor and no port response of the last one serves it."""
        self._operator_revision += 1
        if self.circuit is not None:
            self.circuit.operator_changed()

    def _held_values(self, host):
        """(n_dofs,) complex: the voltage terminals' values on their dofs (propagated through the tie classes when a
        tied dof is held), 0 elsewhere."""
        values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        for terminal in self.terminals:
            if terminal.drive == 'voltage':
                values[terminal.dofs] = terminal.value
        return propagated_held(values, host.constraints, host.seed, host.held)

    def _source_load(self):
        """(n_dofs,) complex load of the prescribed currents (int J_n phi_i dS, int q phi_i dV; per depth / radian),
        None without sources."""
        if not self.sources:
            return None
        load = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        for source in self.sources:
            source.region.add_load(load, source.value)
        return load

    def _right_hand_side(self, host) -> tuple:
        """(held values (n_dofs,), load of the prescribed currents or None, reduced right-hand side) of the present
        drives, external circuits left out."""
        held_values = self._held_values(host)
        rhs = -host.reduction.restrict(host.coupling @ held_values[host.fixed])
        load = self._source_load()
        if load is not None:
            rhs += host.reduction.restrict(load[host.free])
        for terminal, column in zip(host.floating, host.columns.tolist()):
            if terminal.drive == 'current':   # the unfolded terminal's current: its drawn share
                rhs[column] += terminal.value / self._unfolded_scale(terminal)
        return held_values, load, rhs

    def _solve(self):
        """Solve the reduced system (through the external circuit when one drives terminals), then the terminal and
        ground phasors from the reactions K V - the sources' load (x scale x mirror_factor: unfolded) and the sources'
        mean potentials and currents."""
        host = self._host
        held_values, load, rhs = self._right_hand_side(host)
        if self.circuit is None:
            solution = self._factor.solve(host.matrix, rhs, self._operator_revision)
        else:
            solution = (self.circuit.solve_stationary(self, host, rhs) if self.stationary
                        else self.circuit.solve_harmonic(self, host, rhs))
        solution = np.asarray(solution)[:host.n_unknowns]
        values = held_values   # 0 on the free dofs
        values[host.free] = host.reduction.prolong(solution)
        self.values = values
        reactions = host.operator @ values
        if load is not None:   # the share fed on held / tied dofs is the sources', not the electrodes'
            reactions -= load
        for terminal in self.terminals:
            terminal.voltage = complex(values[terminal.dofs[0]])
            terminal.current = complex(self._unfolded_scale(terminal) * reactions[terminal.dofs].sum())
        for ground in self.grounds:
            ground.current = complex(self._unfolded_scale(ground) * reactions[ground.dofs].sum())
        for source in self.sources:
            source.voltage = complex(source.region.mean_potential(values))
            source.current = source.value * source.region.total
        if self._infinite is not None:   # drawn (scalars: x window_mirror_factor)
            self._infinity_current = complex(self.scale * reactions[self._infinite_dofs].sum())
        self._n_harmonic_solves += 1

    def _solved_host(self, what) -> _HostSystem:
        """The host system of the last solve; RuntimeError before a solve or after an operator change not yet solved
        (a matrix read must describe the published solution's operator)."""
        if self._host is None or self._host_dirty or self._n_harmonic_solves == 0:
            raise RuntimeError(f'{self._label()}: {what} needs a solve of the current operator first (step after a '
                               'material, terminal or frequency change)')
        return self._host

    def _hybrid_matrix(self, host, terminals) -> np.ndarray:
        """(n, n) complex hybrid matrix (terminal_network convention) of the terminals: column j = terminal j at 1 V
        (voltage drive: a lift, propagated through tie classes like _held_values) or fed 1 A (tied: a unit load on its
        reduced column), every other input 0; row i = the current into the domain of a voltage terminal i (scale x the
        reaction sum), the potential of a tied one. One block solve for all columns."""
        n = len(terminals)
        n_dofs = self.dofs.n_dofs
        lifts = np.zeros((n_dofs, n))
        rhs = np.zeros((host.n_unknowns, n), dtype=np.complex128)
        tied_columns = {id(terminal): column for terminal, column in zip(host.floating, host.columns.tolist())}
        for j, terminal in enumerate(terminals):
            if terminal.drive == 'voltage':
                lift = lifts[:, j]
                lift[terminal.dofs] = 1.0
                lift[...] = propagated_held(lift, host.constraints, host.seed, host.held)
            else:
                rhs[tied_columns[id(terminal)], j] = 1.0 / self.scale
        prolongation = host.reduction.prolongation   # a property (host CSR P)
        rhs -= prolongation.T @ (host.coupling @ lifts[host.fixed])
        values = lifts.astype(np.complex128)   # 0 on the free dofs
        values[host.free] = prolongation @ self._block_solve(host, rhs)
        reactions = host.operator @ values
        hybrid = np.empty((n, n), dtype=np.complex128)
        for i, terminal in enumerate(terminals):
            hybrid[i] = (self.scale * reactions[terminal.dofs].sum(axis=0) if terminal.drive == 'voltage'
                         else values[terminal.dofs[0]])
        return hybrid

    def _block_solve(self, host, rhs) -> np.ndarray:
        """(n_unknowns, k) solutions of the reduced field system (no circuit rows) for a host block on the kept
        factor: one block solve when it belongs to the current operator, else column by column through RecycledFactor
        (recycled GMRES on the older factor), its GMRES start of the next physics solve restored."""
        factor = self._factor
        if factor.factorization is not None and factor.revision == self._operator_revision:
            return np.asarray(factor.factorization.solve_host_block(rhs))
        start = factor.last_solution
        columns = [factor.solve(host.matrix, np.ascontiguousarray(rhs[:, column]), self._operator_revision)
                   for column in range(rhs.shape[1])]
        factor.last_solution = start
        return np.stack(columns, axis=1)

    def _rule_values(self, chunk):
        """(V (m, q), grad V (m, q, d), weights (m, q)) at the post-processing rule of mesh elements `chunk`."""
        ((potential, gradient),), weights = element_rule_values(self.dofs, (self.values,), chunk, self._post_degree,
                                                                self.dimensions, self.axisymmetric)
        return potential, gradient, weights

    def _publish(self):
        """Element means of V, E, J = Y E, the densities q_joule = Re(Y) |E|^2 / 2 (conduction + dielectric loss) and
        w_e = eps0 Re(eps) |E|^2 / 4 (0 Hz: sigma E^2 and eps0 eps E^2 / 2) and the totals joule_loss, dielectric_loss
        (omega eps0 (-Im eps) |E|^2 / 2, part of joule_loss) and electric_energy (x scale); float32 state copies.
        With an infinite-element layer E, J, q_joule and w_e read 0 in it and beyond it, and its share of the totals
        is V^H K V of the stretched layer matrices (the exterior's physical integrals); the contact layers add V^H K V
        of their jump terms (their G loss also into q_joule, half to each element beside a film facet:
        contact_layers.ContactLayerHost._film_heat), the current shells V^H K V of theirs (their loss also into q_joule
        of the elements beside them: shells.ShellHost._shell_heat), so q_joule integrates to joule_loss (less the
        infinite-element layer's share). Totals x total_scale (the images over the model mirror planes)."""
        admittivity = self._host.admittivity
        off = self._layer_elements()
        mean_square = self._mean_square()
        values = {name: np.zeros(self.window.size) for name in self._field_names}
        joule = energy = dielectric = 0.0
        dielectric_loss = self._dielectric_loss
        axes = 'xyz'[:self.dimensions]
        for start in range(0, self.elements.size, POST_CHUNK):
            chunk = self.elements[start:start + POST_CHUNK]
            potential, gradient, weights = self._rule_values(chunk)
            volume = weights.sum(axis=1)
            local = admittivity[chunk]
            mean_potential = np.einsum('mq,mq->m', potential, weights) / volume
            mean_field = -np.einsum('mqc,mq->mc', gradient, weights) / volume[:, None]
            if off is not None:   # stretched coordinates: no physical field there (the totals take the layer terms)
                mean_field = np.where(off[chunk][:, None], 0.0, mean_field)
                gradient = np.where(off[chunk][:, None, None], 0.0, gradient)
            squared = np.abs(gradient) ** 2
            if local.ndim == 3:   # piezoresistive tensor: J = Y E, loss Re(E^H Y E) = E^H Re(Y) E (Y symmetric)
                mean_current = np.einsum('mcd,md->mc', local, mean_field)
                joule_density = mean_square * np.einsum('mqc,mcd,mqd,mq->m', gradient.conj(), local.real, gradient,
                                                        weights).real
            else:
                mean_current = local * mean_field
                joule_density = mean_square * np.einsum('mqc,mc,mq->m', squared, local.real, weights)
            energy_density = 0.5 * mean_square * np.einsum('mqc,mc,mq->m', squared, self._permittivity[chunk],
                                                           weights)
            values['V_re'][chunk] = mean_potential.real
            values['V_im'][chunk] = mean_potential.imag
            values['V_abs'][chunk] = np.abs(mean_potential)
            for axis, name in enumerate(axes):
                for field, mean in (('E', mean_field), ('J', mean_current)):
                    values[f'{field}_{name}_re'][chunk] = mean[:, axis].real
                    values[f'{field}_{name}_im'][chunk] = mean[:, axis].imag
            values['E_abs'][chunk] = np.sqrt(np.sum(np.abs(mean_field) ** 2, axis=1))
            values['J_abs'][chunk] = np.sqrt(np.sum(np.abs(mean_current) ** 2, axis=1))
            values['q_joule'][chunk] = joule_density / volume
            values['w_e'][chunk] = energy_density / volume
            joule += float(joule_density.sum())
            energy += float(energy_density.sum())
            if dielectric_loss is not None:
                dielectric += mean_square * float(np.einsum('mqc,mc,mq->', squared, dielectric_loss[chunk], weights))
        if self._host.layer_terms is not None:
            conductance, permittivity, dielectric_layer = self._host.layer_terms
            joule += mean_square * float(np.vdot(self.values, conductance @ self.values).real)
            energy += 0.5 * mean_square * float(np.vdot(self.values, permittivity @ self.values).real)
            if dielectric_layer is not None:
                dielectric += mean_square * float(np.vdot(self.values, dielectric_layer @ self.values).real)
        films = self._film_matrices()
        if films is not None:   # the contact layers' loss (also in q_joule beside them) and stored energy
            joule += mean_square * float(np.vdot(self.values, films[0] @ self.values).real)
            energy += 0.5 * mean_square * float(np.vdot(self.values, films[1] @ self.values).real)
            film_heat = self._film_heat(self.values, mean_square)
            if film_heat is not None:
                values['q_joule'] += film_heat
        shells = self._shell_matrices()
        if shells is not None:   # the current shells' loss (also in q_joule beside them) and stored energy
            joule += mean_square * float(np.vdot(self.values, shells[0] @ self.values).real)
            energy += 0.5 * mean_square * float(np.vdot(self.values, shells[1] @ self.values).real)
            shell_heat = self._shell_heat(self.values, mean_square)
            if shell_heat is not None:
                values['q_joule'] += shell_heat
        self._element_values = values
        scale = self.total_scale
        self._totals = {'joule_loss': scale * joule, 'dielectric_loss': scale * dielectric,
                        'electric_energy': scale * energy}
        xp = self.xp
        for name in self._field_names:
            self._state[name][...] = xp.asarray(values[name], dtype=DTYPE)

    def _point_values(self, element, reference):
        """(V, grad V (d,)) complex at one located point."""
        if self.dimensions == 3:
            potential, gradient = evaluate_lagrange_3d(self.dofs, self.values, np.array([element]), reference[None, :])
            return complex(potential[0]), gradient[0]
        potential, gradient = lagrange_at(self.dofs, self.values, np.array([element]), reference[None, None, :])
        return complex(potential[0, 0]), gradient[0, 0]

    def _record_probes(self, time, replace_same_time) -> None:
        for probe, element, reference in self.probes:
            potential, gradient = self._point_values(element, reference)
            component = probe.field_component
            if component == 'V_abs':
                value = abs(potential)
            elif component == 'V_phase':
                value = math.degrees(math.atan2(potential.imag, potential.real))
            elif component == 'E_abs':
                value = float(np.sqrt(np.sum(np.abs(gradient) ** 2)))
            else:
                admittivity = self._host.admittivity[element]
                current = admittivity @ gradient if admittivity.ndim == 2 else admittivity * gradient
                value = float(np.sqrt(np.sum(np.abs(current) ** 2)))
            probe.record_value(np.float32(value), time, replace_same_time)
