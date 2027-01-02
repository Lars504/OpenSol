"""membrane on a triangle mesh (MembraneFEMPhysics): complex Lagrange P1 / P2 w of D (1 + j eta) del^4 w - div(T (1 +
j eta) grad w) - rho_s omega^2 w = p on MembraneTriangleSystem (fem.harmonic.ScalarHarmonicSystem + the C0 interior
penalty plate terms + port Dirichlet-to-Neumann terms per frequency), clamped / simply supported / mirror faces and outlines,
pressure, line and point forces, ports (also on sections of a face; resonances with ports: port_resonances.py), an
optional fem.pml ring, Bloch cells (eigenfrequency); state per element (D12), display by fem_field."""
# Bloch (periodic_x / _y, fem.dofs.bloch_masters on the ACTIVE DofMap): K and M of the free dofs (+ the bending seam
# terms, added before the reduction: without them the hi-side slope is a hinge) are reduced by
# the prolongation P to P^H K P, P^H M P (complex Hermitian with a complex phase: the 'general' resonance pencil; real
# when every k L is a multiple of pi). Ports (ports.py; a plate face plate_ports.PlatePort, chosen in _new_system from D
# at the port elements, its block on every P2 dof of those elements): the DtN block depends on omega, so it is kept
# out of the HarmonicPencil; its pattern sits in K as explicit zeros, so every frequency's reduced operator keeps one
# pattern (cuDSS plan reuse) and MembraneTriangleSystem.frequency_terms (the HarmonicSystemBase per-omega hook) adds the
# values per frequency. A port's strip and trace map are rebuilt at every assembly, its guide (the per-edge medium set
# by _apply_coefficients, which always precedes an assembly: set_coefficients dirties the operator) with them; twin
# guides are linked after all ports are assembled. An eigenfrequency study with ports solves the nonlinear eigenproblem
# of port_resonances.py (one target_frequency > 0; no search targets / band, no Bloch cell).
import math
import warnings

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FACES, TRIANGLE_MESH
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.model_check import model_check_of
from ...fem.assembly import SplitCoefficient, _to_csr
from ...fem.diffusion import window_face_edges
from ...fem.dofs import bloch_masters, bloch_prolongation, lagrange_dofs
from ...fem.elasticity import local_dof_points
from ...fem.elements import element_geometry, lagrange_basis
from ...fem.harmonic import HarmonicCondition, ScalarHarmonicSystem
from ...fem.indicators import edge_sides
from ...fem.mesh import FACE_BITS, element_places
from ...fem.outline_fields import OutlineFieldsMixin
from ...fem.pml import DEFAULT_PML_REFLECTION, pml_ring
from ...fem.quadrature import triangle_rule
from ...fem.renderer import FEMFieldRenderer
from .bending_check import FALSE_REFUSE, FALSE_WARN, ROUGH_GOAL, ROUGH_WARN, BendingJudge, Curvatures
from .bending_fem import EDGE_DEGREE, assemble_plate_bending, assemble_seam_bending, seam_phases
from .bending_loss import (TENSION_JUMP, assemble_film_bending_loss, clamped_layer_ratios, normal_tension, seam_part,
                           tension_borders)
from .guide_modes import link_twin_guides
from .plate_ports import PlatePort
from .port_sparameters import PortScattering, beside_mirror_texts
from .ports import (HELD_PORT_ADVICE, HELD_PORT_CONSEQUENCE, PORT_UNIFORM_RTOL, MembranePort, ProjectionRecord,
                    folded_mode, guide_tolerance, mode_projector, port_edges, unfolded_modes)
from .rest_shape import ExtendedSystem
from .renderer import MEMBRANE_FIELD_INFOS, PHASOR_FIELD_NAMES, shown_label
from .materials import BENDING_LOSS_ARRAY, COUPLED_TENSION_SLOTS
from .solver_common import (RESONANCE_LABEL, SEAM_JUMP, MembraneBase, _modes_text, complex_amplitude,
                            pencil_shift_solver)
from .tension_field import tension_field
from .squeeze_film import BLOCH_FILM_CONSEQUENCE
from .transient import PLATE_PORT_CONSEQUENCE

_ELECTRODE_DEGREE = 4   # triangle rule of 1 / gap^2 x a shape function
_CENTROID = np.array([[1.0 / 3.0, 1.0 / 3.0]])
_CLAMPED = HarmonicCondition('dirichlet', 0.0)
SIDE_PULL = 0.1       # tension across a free edge / largest tension there: less is a slanted edge or the mesh
SIDE_SHARE = 0.1      # of the length of the free edges: pulled on less, a small hole or a rounded end
_SHAPE_BLOCK = 8192   # elements whose quadrature points _shape_samples holds at a time


class MembraneTriangleSystem(ExtendedSystem, ScalarHarmonicSystem):
    """ScalarHarmonicSystem with the plate bending form (bending_fem: rigidity D (1 + j eta), Poisson ratio, slope-held
    edges) in K and port DtN terms added per frequency (module header)."""

    def __init__(self, mesh, order=2, linear_solver=None, *, pml=None, label=lambda: 'membrane fem'):
        super().__init__(mesh, order, linear_solver, pml=pml, label=label)
        self.bending = None                          # (rigidity (n_elements,), poisson (n_elements,)) or None
        self.bending_damping = None                  # viscous beta D (n_elements,) of the damping C, or None
        self.film_loss_matrix = None                 # L of the last assembly
        self.film_loss = None                        # f(dofs) -> real CSR L of bending_loss.py (j L in K), or None
        self.absorbing_faces = ()                    # time domain: faces whose layer ring is a damping layer
        self.slope_edges = np.zeros(0, dtype=np.int64)
        self.ports = []                              # MembranePort / PlatePort
        self._port_layout = None                     # (key, entry slots, indptr, indices) of the DtN pattern

    def set_bending(self, rigidity, poisson) -> None:
        if self.order != 2:
            raise ValueError(f'{self.label()}: plate bending needs quadratic elements (discretization quadratic)')
        self.bending = (np.asarray(rigidity).copy(), np.asarray(poisson, dtype=np.float64).copy())
        self.operator_dirty = True

    @property
    def dissection_element(self):
        return None if self.bending is None else 'penalty'

    def set_bending_damping(self, rigidity) -> None:
        """Viscous bending damping beta D per element (real; None or all 0 = none): the plate form of D with rigidity
        beta D, assembled into the damping C."""
        if rigidity is not None and np.any(np.asarray(rigidity) != 0.0):
            if self.order != 2:
                raise ValueError(f'{self.label()}: plate bending needs quadratic elements (discretization quadratic)')
            self.bending_damping = np.asarray(rigidity, dtype=np.float64).copy()
        else:
            self.bending_damping = None
        self.operator_dirty = True

    def set_film_loss(self, assemble) -> None:
        """Bending loss of a film without plate elements: assemble(dofs) -> the real loss form L (None: none)."""
        self.film_loss = assemble
        self.operator_dirty = True

    def set_absorbing_faces(self, faces) -> None:
        """Time domain: faces whose PML ring is a damping layer (no stretch): their face conditions act on the ring's
        outer side as a PML face's do (face_entities)."""
        self.absorbing_faces = tuple(faces)
        self.operator_dirty = True

    def face_entities(self, face) -> np.ndarray:
        """ScalarHarmonicSystem.face_entities, but an absorbing face's condition acts on its ring's outer side."""
        if face in self.absorbing_faces:
            return np.asarray(self.mesh.edge_tags.get(face, np.zeros(0)), dtype=np.int64)
        return super().face_entities(face)

    def set_slope_edges(self, edges) -> None:
        """Mesh edges whose slope dw/dn is held with bending (clamped / symmetry faces and outlines, PML outer sides)."""
        self.slope_edges = np.unique(np.asarray(edges, dtype=np.int64))
        self.operator_dirty = True

    def add_port(self, port) -> None:
        self.ports.append(port)
        self.operator_dirty = True

    def _assemble_terms(self) -> dict:
        terms = super()._assemble_terms()
        if self.bending is not None:
            rigidity, poisson = self.bending
            terms['stiffness'].append(assemble_plate_bending(self.dofs, rigidity, poisson, self.slope_edges,
                                                             stretch=self.pml))
            if self.bending_damping is not None:   # linear in the rigidity (Nitsche terms included): beta K_bending
                terms['damping'].append(assemble_plate_bending(self.dofs, self.bending_damping, poisson,
                                                               self.slope_edges, stretch=self.pml))
        if self.film_loss is not None:
            self.film_loss_matrix = self.film_loss(self.dofs)   # kept: the energy of the bending (dilution_factors)
            terms['stiffness'].append(1j * self.film_loss_matrix)
        if self.ports:   # explicit zeros: the DtN pattern, so the reduced operator's pattern is the same every omega
            rows, cols = [], []
            for port in self.ports:
                try:
                    port.assemble(self.dofs)   # strip, positions, trace map and the guide of its medium
                except ValueError as exc:
                    raise ValueError(f'{self.label()}: {exc}') from None
                count = len(port.positions)
                rows.append(np.repeat(port.positions, count))
                cols.append(np.tile(port.positions, count))
            link_twin_guides(self.ports)   # ports of equal guides share their per-frequency strip modes
            size = self.dofs.n_dofs
            terms['stiffness'].append(_to_csr(rows, cols, [np.zeros(len(part)) for part in rows], (size, size)))
        return self._extended(terms)

    def _source_load(self) -> np.ndarray:
        return self._padded(super()._source_load())

    def _element_rows(self, element_mask) -> np.ndarray:
        return self._padded(super()._element_rows(element_mask))

    def expect_order(self, runtime) -> None:
        if not self.extra_count:   # the counted order knows the dofs of w alone
            super().expect_order(runtime)

    def _port_terms(self, omega) -> tuple:
        """(system CSR of every port's DtN block, system load of the incident modes) at omega [rad/s]: the blocks summed
        into the canonical pattern kept per assembly (only the data per omega; same index arrays every omega)."""
        import scipy.sparse
        size = len(self.global_ids)
        slots, indptr, indices = self._port_pattern(size)
        values = []
        load = np.zeros(size, dtype=np.complex128)
        for port in self.ports:
            block, port_load = port.terms(omega)
            values.append(np.asarray(block, dtype=np.complex128).ravel())
            load[port.positions] += port_load   # positions are unique within a port
        values = np.concatenate(values)
        data = (np.bincount(slots, weights=values.real, minlength=indices.size)
                + 1j * np.bincount(slots, weights=values.imag, minlength=indices.size))
        return scipy.sparse.csr_matrix((data, indices, indptr), shape=(size, size)), load

    def _port_pattern(self, size) -> tuple:
        """(slot of every block entry, indptr, indices) of the summed port DtN blocks (block entries row-major, port
        after port), kept while the ports' positions (set per assembly) are unchanged."""
        key = tuple(port.positions for port in self.ports)   # held: identity stays meaningful
        kept = self._port_layout
        if (kept is None or kept[0][0] != size or len(kept[0][1]) != len(key)
                or any(old is not new for old, new in zip(kept[0][1], key))):
            rows = np.concatenate([np.repeat(port.positions, len(port.positions)) for port in self.ports])
            cols = np.concatenate([np.tile(port.positions, len(port.positions)) for port in self.ports])
            entries, slots = np.unique(rows.astype(np.int64) * size + cols, return_inverse=True)
            index_dtype = np.int32 if size < 2 ** 31 else np.int64
            indptr = np.concatenate(([0], np.cumsum(np.bincount(entries // size, minlength=size)))).astype(index_dtype)
            self._port_layout = ((size, key), slots.reshape(-1), indptr, (entries % size).astype(index_dtype))
        return self._port_layout[1:]

    def frequency_terms(self, omega) -> tuple:
        """HarmonicSystemBase hook: the port DtN blocks and incident loads of this omega (pattern in K: module header)."""
        if not self.ports:
            return None, None
        if not omega > 0.0:
            raise ValueError(f'{self.label()}: ports need an angular frequency > 0, got {omega!r} rad/s')
        return self._port_terms(omega)

    def port_outputs(self, omega) -> dict:
        """{port name: MembranePort.outputs} of the last solve."""
        if self.solution is None:
            raise RuntimeError(f'{self.label()}: solve before reading port outputs')
        return {port.name: port.outputs(omega, self.solution) for port in self.ports}


class MembraneFEMPhysics(OutlineFieldsMixin, MembraneBase):
    """Membrane on a fem.domain.TriangleDomain: the window elements without a hole (with a PML: also the ring on the
    pml faces, the stretch set at the reference frequency for the fastest wave of the ring); host complex factors
    through the 'linear' role (driven) and the 'eigen' role (resonances); a plate when a material sets
    bending_stiffness (quadratic only; with a PML the stretched plate form; ports with D > 0 at their face take the
    numeric strip modes of plate_ports.py); Bloch cells on periodic axes (eigenfrequency only)."""

    def __init__(self, domain, *, linear_solver=None, eigen_solver=None, target_frequency=0.0,
                 discretization='quadratic', pml_faces=(), pml_reflection=DEFAULT_PML_REFLECTION, pml_frequency=None,
                 periodic=(False, False), bloch_k=(0.0, 0.0), dynamics=None):
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError('membrane: MembraneFEMPhysics needs a triangle mesh (fem TriangleDomain); a 1D model uses '
                             'MembraneLinePhysics')
        unknown = [face for face in pml_faces if face not in FACES]
        if unknown:
            raise ValueError(f"membrane: unknown PML face(s) {', '.join(unknown)}; expected {', '.join(FACES)}")
        if not 0.0 < float(pml_reflection) < 1.0:
            raise ValueError(f'membrane: pml_reflection must lie in (0, 1), got {pml_reflection!r}')
        self.pml_faces = tuple(face for face in FACES if face in pml_faces)
        self.pml_reflection = float(pml_reflection)
        self.bloch_wavenumbers = {axis: float(bloch_k[axis]) for axis in (0, 1) if periodic[axis]}   # set_bloch_k
        ringed = [face for face in self.pml_faces if 'xy'.index(face[0]) in self.bloch_wavenumbers]
        if ringed:
            raise ValueError(f"membrane: PML on the periodic face(s) {', '.join(ringed)}")
        if dynamics is not None and self.bloch_wavenumbers:
            raise ValueError('membrane: periodic axes (Bloch cells) are eigenfrequency only, not time domain')
        super().__init__(domain, linear_solver=linear_solver, eigen_solver=eigen_solver,
                         target_frequency=target_frequency, discretization=discretization, pml_frequency=pml_frequency,
                         dynamics=dynamics)

    outline_jumps = dict.fromkeys((*PHASOR_FIELD_NAMES, 'w_velocity'), ())   # w ends at a free edge beside a hole
    _ribbon_hint = ('. A ribbon with free sides is always so, since nothing pulls it across: a plate, or a 1D model '
                    'with ribbon_width')

    # --- geometry hooks -------------------------------------------------------------
    def _prepare_geometry(self) -> None:
        mesh = self.domain.mesh
        if self.bending and self.order != 2:
            raise ValueError(f'{self._label()}: a plate (bending_stiffness) needs discretization quadratic')
        geometry_order = 1 if self.order == 1 else 2   # D6: isoparametric P2, as ScalarHarmonicSystem
        self.full_dofs = lagrange_dofs(mesh, self.order, geometry_order=geometry_order)
        self.element_map = lagrange_dofs(mesh, 0, geometry_order=geometry_order)
        self._window = np.asarray(mesh.pml_faces == 0, dtype=bool)
        self._face_clamps = set()
        self._face_supports = set()  # simply supported faces (w held, slope free)
        self._face_symmetries = set()  # even mirror faces (slope held with bending, w free)
        self._face_odd_mirrors = set()   # antisymmetry faces (in _face_supports too; a squeeze film vents there)
        self._face_forces = {}      # face -> complex force per length [N/m]
        self._edge_conditions = []  # (mesh edges, HarmonicCondition), in apply order
        self._odd_edge_sets = []    # antisymmetry outlines (in _edge_conditions too; the same arrays)
        self._slope_edge_sets = []  # clamped and symmetry outline edges (slope held with bending)
        self._clamp_edge_sets = []  # clamped outlines and lines alone
        self._symmetry_edge_sets = []   # symmetry outline edges (a squeeze film is sealed there)
        self.beam_spots = []        # beam_spot.BeamSpotCoupling, checked against the film at finalize
        self.squeeze_films = []     # squeeze_film.MembraneSqueezeFilm, evaluated after every eigen solve
        self._point_forces = []     # ((x, y), complex force [N])
        # port dicts: name, face, section ((start, end) [m] along the face or None = the whole face), mode_count,
        # incidents [(unfolded mode, complex amplitude [m])], tension_tolerance (largest shear |T_xy| / |T_nn|),
        # sector_drive (a parity-sector copy: core.mirror.SECTOR_FEATURE_PARAMS)
        self._ports = []
        self._port_records = {}     # name -> (amplitude record, power record)
        self._scattering = None     # port_sparameters.PortScattering of an sparameters feature
        self._seams = None          # (coefficients, SeamPart per periodic axis) of _seam_parts
        self._projections = {}      # mode_projection name -> (ModeProjector, ProjectionRecord per driven frequency)
        self._port_resonance_counts = [0, 0]   # residual inverse iterations, factorisations (port_resonances.py)
        self._pressure = np.zeros(mesh.n_elements, dtype=np.complex128)   # [Pa] per window element
        self._centroid_basis = lagrange_basis(self.order, _CENTROID)[0][0]
        self._phasor_maps = None   # (coefficients, full_dofs, xp element dofs, basis, solved) of _publish

    def _field_shape(self) -> tuple:
        return (int(self.domain.mesh.n_elements),)

    def _n_elements(self) -> int:
        return int(self.domain.mesh.n_elements)

    def _n_full(self) -> int:
        return int(self.full_dofs.n_dofs)

    def _element_values(self, array) -> np.ndarray:
        return np.asarray(array, dtype=np.float64).reshape(-1)

    def _field_array(self, values) -> np.ndarray:
        return np.asarray(values)

    def _stretch_window(self) -> np.ndarray:
        return self._window

    def _element_measures(self, system) -> np.ndarray:
        return np.asarray(self.domain.element_areas(), dtype=np.float64)

    def _solved_elements(self) -> np.ndarray:
        return self._default_elements()

    def _element_places(self, elements) -> str:
        return element_places(self.domain.mesh, elements)

    def _bare_neighbours(self, elements, others) -> np.ndarray:
        mesh = self.domain.mesh
        pairs = np.asarray(mesh.edge_elements)
        first, second = pairs[:, 0], pairs[:, 1]
        inner = (first >= 0) & (second >= 0)
        for edges, condition in self._edge_conditions:
            if condition.kind == 'dirichlet':
                inner[edges] = False
        found = [other[inner & elements[one] & others[other]] for one, other in ((first, second), (second, first))]
        return np.unique(np.concatenate(found))

    def _film_dofs(self, system) -> np.ndarray:
        return self.full_dofs.element_dofs[system.active_elements()]

    def _face_dofs(self, system, face) -> np.ndarray:
        return np.unique(self.domain.mesh.edges[system.face_entities(face)])

    def _pad_pieces(self, system, pad) -> list:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        mesh, active = self.domain.mesh, system.active_elements()
        edges = np.asarray(system.face_entities(pad.face) if pad.face else pad.edges, dtype=np.int64)
        beside = np.asarray(mesh.edge_elements)[edges]
        edges = edges[((beside >= 0) & active[beside]).any(axis=1)]   # those of the film
        nodes, local = np.unique(mesh.edges[edges], return_inverse=True)
        local = local.reshape(-1, 2)
        count, piece = connected_components(coo_matrix((np.ones(len(edges)), (local[:, 0], local[:, 1])),
                                                       shape=(nodes.size, nodes.size)), directed=False)
        middle = mesh.n_points + edges if self.order == 2 else edges[:0]   # P2: a dof per edge after those of the points
        return [np.concatenate((nodes[piece == number], middle[piece[local[:len(middle), 0]] == number]))
                for number in range(count)]

    def _shape_samples(self, system, fields):
        rule = triangle_rule(4)
        basis = lagrange_basis(self.order, rule.points)[0]                             # (q, n)
        density = self._read_coefficients().density
        elements = np.flatnonzero(system.active_elements() & self._window)
        for start in range(0, elements.size, _SHAPE_BLOCK):
            block = elements[start:start + _SHAPE_BLOCK]
            geometry = element_geometry(self.domain.mesh, block, rule.points, order=self.order)
            dofs = self.full_dofs.element_dofs[block]
            values = np.stack([field[dofs] for field in fields]) @ basis.T              # (modes, m, q)
            yield (values.reshape(len(fields), -1), (geometry.determinant * rule.weights).ravel(),
                   np.repeat(density[block], rule.weights.size), geometry.points.reshape(-1, 2))

    def _electrode_points(self, system, elements) -> tuple:
        import scipy.sparse
        rule = triangle_rule(_ELECTRODE_DEGREE)
        basis = lagrange_basis(self.order, rule.points)[0]                             # (q, n)
        ids, dofs = np.flatnonzero(elements), system.dofs
        weights = element_geometry(self.domain.mesh, ids, rule.points, order=self.order).determinant * rule.weights
        columns = np.repeat(dofs.element_dofs[dofs.element_position[ids]][:, None], rule.weights.size, axis=1)
        values = np.broadcast_to(basis, columns.shape)
        matrix = scipy.sparse.csr_matrix((values.ravel(), columns.ravel(), np.arange(0, values.size + 1, basis.shape[1])),
                                         shape=(weights.size, dofs.n_dofs))
        return matrix, weights.ravel(), np.repeat(ids, rule.weights.size)

    def _new_stretching(self, system, elements, modulus, poisson, condense=True):
        """FilmStretching with the in-plane conditions of the film's edges: held where w is held, at port cuts and on the
        outer side of an absorbing ring; a mirror face or outline (even or odd: the strain is even for both) holds the
        normal component only; other edges are free of traction."""
        from .stretching import FilmStretching
        held = [system.face_entities(face) for face in self.pml_faces]
        active = self._default_elements() & ~self._read_coefficients().hole
        held += [self._port_span(port, active)[0] for port in self._ports]   # a static system is built without them
        mirrors = []
        for face in FACES:
            if face in self.pml_faces:
                continue
            if face in self._face_clamps or face in self._face_supports - self._face_odd_mirrors:
                held.append(system.face_entities(face))
            elif face in self._face_odd_mirrors | self._face_symmetries:
                mirrors.append(system.face_entities(face))
        odd = {id(edges) for edges in self._odd_edge_sets}
        held += [edges for edges, condition in self._edge_conditions
                 if condition.kind == 'dirichlet' and id(edges) not in odd]
        mirrors += self._odd_edge_sets + self._symmetry_edge_sets
        return FilmStretching(
            system.dofs, system.film_free, elements, modulus, poisson, self._window,
            np.concatenate(held) if held else np.zeros(0, dtype=np.int64), mirrors,
            self._static_factorizer(system), self._read_coefficients().density, self._stretching_loss(),
            label=self._label(), condense=condense)

    def _static_factorizer(self, system):
        solver = self.eigen_solver if self.linear_solver is None and not self._owns_eigen_solver else system.linear_solver
        return lambda matrix: solver.factorize_host(matrix, real=True, symmetric=True)

    def _default_elements(self) -> np.ndarray:
        """Bool per element of the solved region before holes: every element with a PML, else the window ones."""
        if self.pml_faces:
            return np.ones(self._n_elements(), dtype=bool)
        return self._window

    def _new_system(self, pml, ports=True):
        """The MembraneTriangleSystem of the conditions and loads (ports False: without the ports, a region copy);
        pml None (time domain, rest shape): the PML faces absorbing (rings of film, outer sides held), no stretch."""
        system = MembraneTriangleSystem(self.domain.mesh, self.order, self.linear_solver, pml=pml, label=self._label)
        absorbing = self.pml_faces if pml is None else ()
        if absorbing:
            system.set_absorbing_faces(absorbing)
        for face in FACES:
            if face in self._face_clamps or face in self._face_supports or face in absorbing:
                system.set_face_condition(face, _CLAMPED)
            elif face in self._face_forces:
                system.set_face_condition(face, HarmonicCondition('neumann', self._face_forces[face]))
        for edges, condition in self._edge_conditions:
            system.add_boundary_condition(edges, condition)
        for point, force in self._point_forces:
            system.add_point_load(point, force)
        pressure = self._total_pressure()
        if np.any(pressure != 0.0):
            system.set_source(pressure)
        if self.bending:   # a PML face's outer side is clamped: w by the system (pml_outer), the slope here
            ringed = set(pml.faces) if pml is not None else set(absorbing)
            held = ([system.face_entities(face) for face in sorted(self._face_clamps | self._face_symmetries | ringed)]
                    + list(self._slope_edge_sets))
            system.set_slope_edges(np.concatenate(held) if held else np.zeros(0, dtype=np.int64))
        if self._ports and ports:
            if self.dynamics is not None:
                raise ValueError(f"{self._label()}: frequency-domain ports in a time_dependent study: use "
                                 'time_domain_port features')
            coefficients = self._read_coefficients()
            active = self._default_elements() & ~coefficients.hole
            for port in self._ports:
                name, face = port['name'], port['face']
                if bool(((self.domain.mesh.pml_faces & FACE_BITS[face]) != 0).any()):
                    raise ValueError(f"{self._label()}: port '{name}' on {face}, which has a PML ring")
                edges, start, width, inner = self._port_span(port, active)
                cross_axis = 1 if face[0] == 'x' else 0
                mirror_walls = self._mirror_walls(cross_axis, start, start + width)
                if self.bending and self._plate_port(edges, coefficients):   # numeric strip modes (plate_ports.py)
                    if port['sector_drive'] and any(wall is not None for wall in mirror_walls):
                        raise ValueError(f"{self._label()}: port '{name}': parity_sectors cannot combine plate ports "
                                         '(their modes are numbered on the drawn half guide); run the full model')
                    walls = self._plate_wall_kinds(cross_axis, start, start + width, edges, f"port '{name}'", inner)
                    system.add_port(PlatePort(name, face, edges, start, width, port['mode_count'], walls,
                                              incidents=port['incidents'], mirror_walls=mirror_walls,
                                              tension_tolerance=port['tension_tolerance']))
                    continue
                # a section end inside the membrane edge (inner) is no window corner: _free_walls holds it (clamped)
                free_walls = self._free_walls(cross_axis, start, start + width, f"port '{name}'")
                incidents, scale = self._folded_incidents(port, cross_axis, mirror_walls)
                system.add_port(MembranePort(name, face, edges, start, width, port['mode_count'],
                                             tension_tolerance=port['tension_tolerance'], free_walls=free_walls,
                                             incidents=incidents, mirror_walls=mirror_walls, drive_scale=scale))
        for name, (projector, _) in self._projections.items():
            end = projector.cross_start + projector.width
            if not self.bending:   # a plate projection: its strip walls and media per coefficient update
                projector.set_free_walls(self._free_walls(projector.cross_axis, projector.cross_start, end,
                                                          f"mode_projection '{name}'"))
            projector.mirror_walls = self._mirror_walls(projector.cross_axis, projector.cross_start, end)
        if self._scattering is not None:
            self._refuse_ports_beside_mirror(system)
        return system

    def _port_span(self, port, active) -> tuple:
        """ports.port_edges of a port on the solved elements."""
        try:
            return port_edges(self.domain.mesh, port['face'], active, port['section'])
        except ValueError as exc:
            raise ValueError(f"{self._label()}: port '{port['name']}': {exc}") from None

    def _check_held_ports(self) -> None:
        """model_check of the holds on every port (_refuse_held_port), once, at the end of the build."""
        if not self._ports and not self.time_ports:
            return
        active = self._default_elements() & ~self._read_coefficients().hole
        for port in self._ports:
            self._refuse_held_port(self._port_span(port, active)[0], port['face'], f"port '{port['name']}'")
        for port in self.time_ports:
            edges = port_edges(self.domain.mesh, port.face, active)[0]
            self._refuse_held_port(edges, port.face, f"time-domain port '{port.name}'", drive_line=True)

    def _refuse_held_port(self, edges, face, what, drive_line=False) -> None:
        """model_check refusal of a port whose edges are held (w = 0, or a mirror's slope): there it neither drives nor
        absorbs. The two ends (the side walls of the guide) may be held; a wall that ends between them is a warning.
        drive_line: the port edges are the window edge before a ring, whose outer side the face conditions hold."""
        mesh, port_edges_held = self.domain.mesh, np.zeros(len(edges), dtype=bool)
        if not drive_line and face in self._face_clamps | self._face_supports | self._face_symmetries:
            port_edges_held[:] = True
        sets = [held for held, condition in self._edge_conditions if condition.kind == 'dirichlet']
        sets += self._slope_edge_sets if self.bending else []
        held = np.concatenate(sets) if sets else np.zeros(0, dtype=np.int64)
        port_edges_held |= np.isin(edges, held)
        check = model_check_of(self.domain)
        tangent = 1 if face[0] == 'x' else 0
        if port_edges_held.any():
            along = mesh.points[mesh.edges[edges[port_edges_held]]][:, :, tangent]
            share = 'all' if port_edges_held.all() else 'part'
            check.refuse(f"{self._label()}: {what}: {share} of its cross-section on {face} is held ({'xy'[tangent]} = "
                         f'{along.min():.6g} to {along.max():.6g} m, by a clamped, simply supported or mirror feature '
                         f'on the face or on an outline or line that runs along it). {HELD_PORT_ADVICE}',
                         HELD_PORT_CONSEQUENCE)
            return
        ends = mesh.points[mesh.edges[edges]][:, :, tangent]
        inside = np.setdiff1d(mesh.edges[edges], mesh.edges[edges].ravel()[[np.argmin(ends), np.argmax(ends)]])
        walls = np.intersect1d(inside, mesh.edges[held])
        if walls.size:
            places = ', '.join(f'{value:.6g}' for value in sorted(mesh.points[walls, tangent])[:4])
            check.warn(f"{self._label()}: {what}: a held line or outline ends on its cross-section on {face} at "
                       f"{'xy'[tangent]} = {places} m", 'the guide beyond the port has no wall there (one wide guide '
                       'whose modes cross it); for separate guides give each its own port (section_start / '
                       'section_end)')

    def _guide_wall_faces(self, cross_axis, start, end) -> tuple:
        """(window face at start or None, at end or None) of a guide cross-section [start, end] [m] along cross_axis
        (0 x / 1 y): the walls lying on the window edge."""
        x0, y0, x1, y1 = self.domain.mesh.window
        low, high = (x0, x1) if cross_axis == 0 else (y0, y1)
        tolerance = guide_tolerance(self.domain.mesh.window)
        axis = 'xy'[cross_axis]
        return (f'{axis}_lo' if abs(float(start) - low) <= tolerance else None,
                f'{axis}_hi' if abs(float(end) - high) <= tolerance else None)

    def _free_walls(self, cross_axis, start, end, what) -> tuple:
        """(free at start, free at end) of a guide cross-section [start, end] [m] along cross_axis (0 x / 1 y): a wall on
        a window face with symmetry and no hold (clamped / simply supported / antisymmetry) is free, any other clamped."""
        mirrors = self._face_symmetries - self._face_clamps - self._face_supports
        free_walls = tuple(face is not None and face in mirrors
                           for face in self._guide_wall_faces(cross_axis, start, end))
        if all(free_walls):
            raise ValueError(f'{self._label()}: {what} spans two symmetry faces: a guide with two free walls has a '
                             'constant mode (not supported); hold one wall')
        return free_walls

    def _mirror_walls(self, cross_axis, start, end) -> tuple:
        """(sign or None at start, at end) of a guide's walls on mirror faces: +1 a free symmetry face (even), -1 an
        antisymmetry face or a held symmetry face (odd: w = 0); ports.unfolded_modes numbers its modes from them."""
        mirrors = self._face_symmetries | self._face_odd_mirrors
        held = self._face_clamps | self._face_supports
        return tuple(None if face is None or face not in mirrors else (-1 if face in held else 1)
                     for face in self._guide_wall_faces(cross_axis, start, end))

    def _port_elements(self, edges) -> np.ndarray:
        """Window element of each port edge (the cut whose medium the port uses)."""
        pairs = self.domain.mesh.edge_elements[edges]
        return np.where(self._window[pairs[:, 0]], pairs[:, 0], pairs[:, 1])

    def _plate_port(self, edges, coefficients) -> bool:
        """A port is a plate port (plate_ports.PlatePort) when any of its elements has bending_stiffness != 0."""
        return bool(np.any(coefficients.bending[self._port_elements(edges)] != 0.0))

    def _plate_wall_kinds(self, cross_axis, start, end, edges, what, inner=(False, False)) -> tuple:
        """Strip wall kinds ('clamped' | 'supported' | 'symmetry' | 'free', at start, at end) of a plate port guide:
        'clamped' at a section end inside the membrane edge (inner: the outside guide of a section has clamped walls),
        else the hold of the window face a wall lies on, else of the outline edges at the guide's corner node (none:
        free)."""
        mesh = self.domain.mesh
        nodes = np.unique(mesh.edges[edges])
        along = mesh.points[nodes, cross_axis]
        corners = (int(nodes[np.argmin(along)]), int(nodes[np.argmax(along)]))
        empty = np.zeros(0, dtype=np.int64)
        held = [edges_of for edges_of, condition in self._edge_conditions if condition.kind == 'dirichlet']
        held = np.concatenate(held) if held else empty
        slopes = np.concatenate(self._slope_edge_sets) if self._slope_edge_sets else empty

        def touches(edge_set, corner):
            return bool(edge_set.size) and bool((mesh.edges[edge_set] == corner).any())
        kinds = []
        for face, corner, inside in zip(self._guide_wall_faces(cross_axis, start, end), corners, inner):
            if inside:
                kinds.append('clamped')
                continue
            if face is not None:
                if face in self.pml_faces:
                    raise ValueError(f'{self._label()}: {what}: a guide wall on the PML face {face} (the guide must end '
                                     'on held, mirror or free walls)')
                kinds.append('clamped' if face in self._face_clamps else 'supported' if face in self._face_supports
                             else 'symmetry' if face in self._face_symmetries else 'free')
                continue
            value_held, slope_held = touches(held, corner), touches(slopes, corner)
            kinds.append('clamped' if value_held and slope_held else 'supported' if value_held
                         else 'symmetry' if slope_held else 'free')
        return tuple(kinds)

    def _folded_incidents(self, port, cross_axis, mirror_walls) -> tuple:
        """([(half-guide mode, complex amplitude)], drive scale) of a port's incidents given in the unfolded numbering.
        On a guide with one mirror wall a mode of the other parity cannot enter (ValueError; a parity-sector copy,
        sector_drive, leaves it to the sector of its parity), and a sector copy drives 2 A (the sector mean is A)."""
        single = sum(wall is not None for wall in mirror_walls) == 1
        scale = 2.0 if single and port['sector_drive'] else 1.0
        folded = []
        for number, amplitude in port['incidents']:
            mode = folded_mode(mirror_walls, number)
            if mode is None:
                if port['sector_drive']:
                    continue
                side = 0 if mirror_walls[0] is not None else 1
                face = f"{'xy'[cross_axis]}_{('lo', 'hi')[side]}"
                parity = 'odd' if mirror_walls[side] > 0 else 'even'
                raise ValueError(f"{self._label()}: port '{port['name']}': incident mode {number} (numbered on the "
                                 f'unfolded guide) is {parity} about the mirror plane {face}, so it cannot enter this '
                                 'half model; use the study setting parity_sectors (each mode in the run of its '
                                 'parity) or the other mirror feature on that face')
            index, sign = mode
            if index > port['mode_count']:
                raise ValueError(f"{self._label()}: port '{port['name']}': incident mode {number} is mode {index} of "
                                 f"this half guide, beyond its mode_count {port['mode_count']}")
            folded.append((index, sign * scale * amplitude))
        return folded, scale

    def _apply_coefficients(self, system, coefficients) -> None:
        """Tension tensor (1 + j eta) per element, areal density as the mass, the active elements without holes, the
        bending rigidity D (1 + j eta), the port media."""
        n_elements = self._n_elements()
        dtype = np.complex128 if coefficients.lossy else np.float64
        tensor = np.zeros((n_elements, 2, 2), dtype=dtype)
        tensor[:, 0, 0] = coefficients.tension_xx
        tensor[:, 1, 1] = coefficients.tension_yy
        tensor[:, 0, 1] = tensor[:, 1, 0] = coefficients.tension_xy
        if coefficients.lossy:
            tensor *= (1.0 + 1j * coefficients.loss)[:, None, None]
        tensor = self._varying_tensor(tensor, coefficients,
                                      (1.0 + 1j * coefficients.loss) if coefficients.lossy else None)
        active = self._default_elements() & ~coefficients.hole
        if not active.any():
            raise ValueError(f'{self._label()}: every element of the solved region is a hole (no tension, no areal '
                             'density)')
        damping, damping_a = self._damping_coefficients(coefficients)
        system.set_coefficients(a=tensor, b=0.0, mass=coefficients.density.copy(), damping=damping,
                                damping_a=damping_a)
        system.set_active(active)
        if self.bending:
            system.set_bending(coefficients.complex_bending(), coefficients.poisson)
            system.set_bending_damping(coefficients.beta * coefficients.bending if coefficients.viscous else None)
        self._apply_bending_loss(system, coefficients)
        for port in system.ports:
            self._set_port_medium(port, self._guide_coefficients(coefficients))
        if self.bending and system is self.system:   # not of a masked copy: the projections are those of the film
            for name, (projector, _) in self._projections.items():
                self._set_plate_projection(name, projector, coefficients)

    def _tension_field(self, material, coupled, hole, raised=None):
        mesh = self.domain.mesh
        origins = mesh.centroids()
        regions = np.where(self._window, self._material_regions(hole), -1)   # the ring keeps one value per element
        curved = element_geometry(mesh, np.arange(mesh.n_elements), _CENTROID, 2).points[:, 0]
        inner = self._inner_edges()
        ends = mesh.points[mesh.edges[inner].astype(np.int64)]
        parts, balanced = [(origins, material)], None
        points = self._coupled_points
        if points is None:
            parts.append((curved, coupled))
        if raised is not None:   # the stretching at rest, in equilibrium too
            points = raised[:, :6] if points is None else points + raised[:, :6]
        if points is not None:
            along = ends[:, 1] - ends[:, 0]
            balanced = (element_geometry(mesh, np.arange(mesh.n_elements), local_dof_points(2), 2).points,
                        points, np.stack([along[:, 1], -along[:, 0]], axis=1) / np.linalg.norm(along, axis=1)[:, None])
        return tension_field(mesh.triangles.astype(np.int64), regions, origins, parts, mesh.edge_elements[inner],
                             ends.mean(axis=1), balanced)

    def _varying_tensor(self, tensor, coefficients, factor):
        """The (n_elements, 2, 2) tensor as it is, or with a TensionField a SplitCoefficient of it and the field (x
        factor per element) on the elements where it varies (with a PML a plain callable, whose stretch comes on top); the
        rule of the elements, degree 2, keeps the order of the P2 elements."""
        field = coefficients.tension_field
        if field is None:
            return tensor

        def at_points(points, elements):
            values = field.tensor(points, elements)
            return values if factor is None else values * factor[elements][:, None, None, None]
        if self.pml_faces:
            return at_points
        return SplitCoefficient(tensor, at_points, field.varying)

    def _clamped_edges(self, system) -> np.ndarray:
        """Mesh edges of the clamped faces, outlines and lines (no mirror plane, no outer side of a ring)."""
        faces = [system.face_entities(face) for face in sorted(self._face_clamps) if face not in self.pml_faces]
        held = faces + self._clamp_edge_sets
        return np.unique(np.concatenate(held)) if held else np.zeros(0, dtype=np.int64)

    def _apply_bending_loss(self, system, coefficients) -> None:
        """Loss of the bending term alone (bending_loss.py): a plate has it in its D, so its mesh is judged against the
        clamped edge layers; a film takes the closed-form terms of its clamps, kinks (supported lines, line forces,
        borders of the tension) and curvature."""
        if not coefficients.bending_lossy:
            system.set_film_loss(None)
            return
        if self.bending:
            tensor, clamped = coefficients.tension_tensor_at(), self._clamped_edges(system)
            solved = self._default_elements() & ~coefficients.hole
            self._judge_layers(*clamped_layer_ratios(self.domain.mesh, solved, coefficients.bending,
                                                     coefficients.bending_loss, tensor, clamped))
            return
        system.set_film_loss(lambda dofs: self._triangle_loss_form(system, dofs, coefficients, coefficients.bending_loss))

    def _film_loss_form(self, system, coefficients, loss, layers=True, stored=False):
        return self._triangle_loss_form(system, system.dofs, coefficients, loss, layers, stored)

    def _triangle_loss_form(self, system, dofs, coefficients, loss, layers=True, stored=False):
        clamped = kinks = np.zeros(0, dtype=np.int64)
        tensor = coefficients.tension_tensor_at()
        if layers:
            clamped = self._clamped_edges(system)
            kinks = np.unique(np.concatenate([edges for edges, _ in self._edge_conditions] + [
                tension_borders(self.domain.mesh, self._window & ~coefficients.hole, tensor,
                                None if coefficients.tension_field is None else coefficients.tension_field.regions)]))
        return assemble_film_bending_loss(dofs, coefficients.film_bending, loss, coefficients.poisson, tensor,
                                          clamped, kinks, None if stored else self._refuse_slack_layer,
                                          self._seam_kinks(coefficients, tensor) if layers else (), stored)

    def _judge_bending(self, solve, omega=None) -> None:
        coefficients, system = self._read_coefficients(), self.system
        if not coefficients.bending_lossy or self._bending_told:
            return
        states = ([(float(np.real(resonance.omega)), self._free_vector(system, resonance.field))
                   for resonance in solve.resonances] if omega is None
                  else [(omega, np.asarray(system.solution)[system.pencil.free])])
        if not states:
            return
        kept = self._judge
        if omega is None or kept is None or kept[0] is not system or kept[1] is not coefficients:
            kept = (system, coefficients, self._new_judge(system, coefficients))
            self._judge = None if omega is None else kept   # a sweep has one for its frequencies
        shares = zip(*(kept[2].shares(*state) for state in states))
        self._report_bending([omega / (2.0 * np.pi) for omega, _ in states], [np.array(part) for part in shares],
                             solve is not None)

    def _false_bending(self, system, coefficients, form, states) -> np.ndarray:
        if not coefficients.at_rest:
            return super()._false_bending(system, coefficients, form, states)
        judge = self._new_judge(system, coefficients, form)
        return np.minimum([judge.shares(*state)[0] for state in states], 1.0)

    def _new_judge(self, system, coefficients, total=None) -> BendingJudge:
        """The judge of the bending loss (total: its free x free form, None: that of the system)."""
        mesh, stiff = self.domain.mesh, coefficients.bending + coefficients.film_bending
        film = (stiff * coefficients.bending_loss > 0.0) & self._default_elements() & self._window & ~coefficients.hole
        layers = None
        if not self.bending:   # the closed-form layers alone
            total = self._free_block(system, system.film_loss_matrix) if total is None else total
            layers = total - self._free_block(
                system, self._film_loss_form(system, coefficients, coefficients.bending_loss, layers=False))
        edges = [self._clamped_edges(system)] + [edges for edges, _ in self._edge_conditions]
        held = np.zeros(len(mesh.points), dtype=bool)
        held[mesh.edges[np.concatenate(edges)]] = True
        # where the film goes on (the other side of a cell, a guide), the force of a tilt is that of one side alone
        cuts = [system.face_entities(f"{'xy'[axis]}_{end}") for axis in self.bloch_wavenumbers for end in ('lo', 'hi')]
        cuts += [port.edges for port in system.ports]
        return BendingJudge(
            system, Curvatures(system.dofs, film, stiff * coefficients.bending_loss, coefficients.poisson), layers,
            self._material_numbers(), held[mesh.triangles].any(axis=1), float(coefficients.bending_loss.max()),
            coefficients.tension_field.tensor if coefficients.at_rest else None,
            system.dofs.edge_dofs(np.concatenate(cuts)) if cuts else None)

    def _report_bending(self, frequencies, shares, resonances) -> None:
        """Refuse resonances whose bending loss is mostly false (BendingJudge.shares), warn about smaller shares
        and about driven motion, with the place and the element size that would do."""
        false, tilted, rough, coarse = shares
        sizes, check = np.sqrt(self._element_sizes_squared()), model_check_of(self.domain)
        bad = np.flatnonzero((false > FALSE_WARN) & (false + rough > FALSE_REFUSE))
        doubtful = np.flatnonzero(false > FALSE_WARN)
        if doubtful.size:
            shown = bad if bad.size else doubtful
            worst = tilted[shown[np.argmax(false[shown])]]
            self._bending_told = True
            modes = _modes_text([(frequencies[i], false[i]) for i in shown])
            cause = ('one value per element of the solid does not follow it' if self._coupled_points is None else
                     'a body force on the solid along its plane is the likely cause (the share is then real)')
            text = (f'{self._label()}: {BENDING_LOSS_ARRAY}: a part of the bending loss of {modes} '
                    'comes from the mesh, not from the film: even a uniform tilt, which bends nothing, makes the share in '
                    f'brackets, most {self._places_text(np.array([worst]))}. The tension there is not in equilibrium on '
                    f'the mesh: {cause}')
            advice = ("give the solid that supplies the tension discretization 'quadratic' (its stress then balances on "
                      f'this mesh), or make the elements there, now {sizes[worst]:.3g} m, at least 4 x smaller')
            result = 'Q is too low, often by orders of magnitude; the frequencies are hardly changed'
            if bad.size and resonances:
                check.refuse(f'{text}. Cure: {advice}', result, key=(self.name, 'false bending', self._reruns))
            else:
                check.warn(text, f'{result}: {advice}', key=(self.name, 'false bending', self._reruns))
        coarsely = np.flatnonzero((rough > ROUGH_WARN) & (false <= FALSE_WARN))
        if coarsely.size:
            worst = coarsely[np.argmax(rough[coarsely])]
            self._bending_told = True
            modes = _modes_text([(frequencies[i], rough[i]) for i in coarsely])
            needed = sizes[coarse[worst]] * math.sqrt(ROUGH_GOAL / rough[worst])   # the share falls as h^2
            check.warn(
                f'{self._label()}: {BENDING_LOSS_ARRAY}: the mesh does not resolve the curvature of {modes}: '
                'in brackets the share of the bending loss in the jumps of the curvature '
                f'between elements, most {self._places_text(coarse[worst:worst + 1])}',
                f'the loss may be wrong by several times that share: elements of about {needed:.2g} m there (now '
                f'{sizes[coarse[worst]]:.2g} m) would do', key=(self.name, 'rough bending', self._reruns))

    def _seam_parts(self, coefficients) -> dict:
        """{periodic axis: bending_loss.SeamPart of its film} (kept with the coefficients)."""
        if self._seams is None or self._seams[0] is not coefficients:
            film = self._default_elements() & ~coefficients.hole
            self._seams = (coefficients, {axis: seam_part(self.domain.mesh, axis, film, self.bloch_wavenumbers)
                                          for axis in sorted(self.bloch_wavenumbers)})
        return self._seams[1]

    def _torn_seam(self, coefficients, axis):
        """(rms jump of T n / mean tension, largest, its edge row) across a periodic pair of sides where one material lies
        on both, when the rms is above SEAM_JUMP; None: the tension continues."""
        part, numbers = self._seam_parts(coefficients)[axis], self._material_numbers()
        rows = np.flatnonzero(numbers[part.hi.elements[:, 0]] == numbers[part.lo.elements[:, 0]])
        if coefficients.tension_field is None or not rows.size:   # one tension per material
            return None
        film = self._default_elements() & ~coefficients.hole
        highest = coefficients.tension_xx + coefficients.tension_yy - coefficients.lowest_tension()
        mean = float(np.average(np.abs(highest)[film], weights=self._element_measures(self.system)[film]))
        hi, lo, _ = part.tension(coefficients.tension_tensor_at())
        jumps = np.linalg.norm((hi - lo)[rows].mean(axis=1), axis=1) / max(mean, 1e-300)
        rms = math.sqrt(float(np.average(jumps ** 2, weights=part.hi.lengths[rows])))
        return (rms, float(jumps.max()), int(rows[np.argmax(jumps)])) if rms > SEAM_JUMP else None

    def _check_periodic_tension(self, coefficients) -> None:
        for axis in self.bloch_wavenumbers:
            torn = self._torn_seam(coefficients, axis)
            if torn is None:
                continue
            rms, largest, row = torn
            name, x_y = 'xy'[axis], self._seam_parts(coefficients)[axis].hi.points[row].mean(axis=0)
            coupled = any(np.any(self._host_array(self.fields[slot]) != 0.0) for slot in COUPLED_TENSION_SLOTS)
            model_check_of(self.domain).warn(
                f'{self._label()}: the tension does not continue across the periodic sides {name}_lo and {name}_hi: the '
                f'force per width across them differs by {100.0 * rms:.0f} % of the mean tension (rms), most near '
                f'({x_y[0]:.4g}, {x_y[1]:.4g}) m, {100.0 * largest:.0f} %',
                'the frequencies and the bending loss are those of a film with this jump in its tension, not of the crystal. '
                + (f'Usual cause: the solid that gives the tension must be periodic too (periodic_{name}), not held by '
                   'rollers or free there' if coupled else 'Use an expression that takes the same value on both sides'),
                key=(self.name, 'periodic tension', axis))

    def _seam_kinks(self, coefficients, tensor) -> list:
        """The seam edges where the film kinks: T_nn jumps by more than TENSION_JUMP of the tension there, between two
        materials or where the tension of one does not continue at all (_torn_seam: else it is what the mesh leaves)."""
        found, numbers = [], self._material_numbers()
        for axis, part in self._seam_parts(coefficients).items():
            other = numbers[part.hi.elements[:, 0]] != numbers[part.lo.elements[:, 0]]
            if not other.any() and self._torn_seam(coefficients, axis) is None:
                continue
            stiff = np.minimum(coefficients.film_bending[part.hi.elements[:, 0]],
                               coefficients.film_bending[part.lo.elements[:, 0]]) > 0.0
            hi, lo, size = part.tension(tensor)
            jump = np.abs(np.einsum('kqc,kqc->kq', hi - lo, part.hi.normals)).max(axis=1)
            rows = np.flatnonzero(stiff & (jump > TENSION_JUMP * size)
                                  & (other | (self._torn_seam(coefficients, axis) is not None)))
            if rows.size:
                found.append(part.select(rows))
        return found

    def _seam_operator(self, system, rigidity):
        if not (self.bending and self.bloch_wavenumbers):
            return None
        dofs = system.dofs
        return self._free_block(system, sum(
            assemble_seam_bending(dofs, rigidity, self._read_coefficients().poisson, axis,
                                  seam_phases(dofs.mesh, axis, self.bloch_wavenumbers), stretch=system.pml).tocsr()
            for axis in sorted(self.bloch_wavenumbers)))

    def _free_sides(self, system, film):
        """EdgeSides of the mesh edges where the bool film of the window ends free: not held, no mirror, no periodic side, no
        port, no absorbing ring and no load there."""
        pairs = np.asarray(self.domain.mesh.edge_elements, dtype=np.int64)
        beside = (pairs >= 0) & film[np.maximum(pairs, 0)]
        edges = np.flatnonzero((beside.sum(axis=1) == 1) & (beside & self._window[np.maximum(pairs, 0)]).any(axis=1))
        faces = {*self.pml_faces, *self._face_clamps, *self._face_supports, *self._face_symmetries, *self._face_forces}
        faces |= {f"{'xy'[axis]}_{end}" for axis in self.bloch_wavenumbers for end in ('lo', 'hi')}
        taken = [system.face_entities(face) for face in sorted(faces)] + [port.edges for port in system.ports]
        taken += [edges for edges, _ in self._edge_conditions] + self._symmetry_edge_sets
        if taken:
            edges = np.setdiff1d(edges, np.concatenate(taken))
        return edge_sides(self.domain.mesh, edges, film, 2, EDGE_DEGREE)

    def _check_pulled_sides(self, system, coefficients) -> None:
        if not coefficients.typed:   # the stress of a solid ends at its own free edges
            return
        film = self._default_elements() & ~coefficients.hole
        sides = self._free_sides(system, film)
        if not len(sides.edges):
            return
        elements = sides.elements[:, 0]
        pull = normal_tension(sides, coefficients.tension_tensor_at(), 0, np.arange(len(elements))).mean(axis=1)
        highest = np.abs(coefficients.tension_xx + coefficients.tension_yy - coefficients.lowest_tension())[elements]
        pulled = np.abs(pull) > SIDE_PULL * highest
        share = float(sides.lengths[pulled].sum() / sides.lengths.sum())
        if share <= SIDE_SHARE:
            return
        worst = np.argmax(np.where(pulled, np.abs(pull), 0.0))
        ratio = float(coefficients.poisson[elements[worst]])
        example = f' ({100.0 * (1.0 / math.sqrt(1.0 - ratio) - 1.0):.2g} % at nu = {ratio:.3g})' if ratio > 0.0 else ''
        plate = '' if self.bending else ' with bending_stiffness'
        model_check_of(self.domain).warn(
            f'{self._label()}: the tension typed in the materials pulls across free edges of the film, with up to '
            f'{pull[worst]:.3g} N/m, on {100.0 * share:.3g} % of their length, {self._places_text(elements[[worst]])}',
            'nothing holds a free edge, so a real film gives way there until that pull is gone. The frequencies are those of '
            f'the film before it gives way: of a released ribbon too high by 1 / sqrt(1 - nu){example}, its twisting modes '
            'far too high. Cures: the tension from solid_mechanics (coupling solid_membrane_tension); for a ribbon along x '
            f'tension_xx alone{plate}, or a 1D model with ribbon_width',
            key=(self.name, 'pulled sides'))

    def _inner_edges(self) -> np.ndarray:
        return np.flatnonzero(self.domain.mesh.edge_elements[:, 1] >= 0)

    def _element_sizes_squared(self) -> np.ndarray:
        return 2.0 * self._element_measures(self.system)

    def _holds_inner_node(self, elements) -> bool:
        mesh = self.domain.mesh
        count = int(mesh.triangles.max()) + 1
        missing = np.bincount(mesh.triangles[~elements].ravel(), minlength=count)
        missing[mesh.edges[mesh.edge_elements[:, 1] < 0].ravel()] = 1
        missing[np.bincount(mesh.triangles.ravel(), minlength=count) == 0] = 1
        return bool((missing == 0).any())

    def _region_width(self, elements) -> float:
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        mesh = self.domain.mesh
        inner = self._inner_edges()
        pairs = mesh.edge_elements[inner]
        joined = pairs[elements[pairs].all(axis=1)]
        _, piece = connected_components(scipy.sparse.csr_matrix(
            (np.ones(len(joined)), (joined[:, 0], joined[:, 1])), shape=(mesh.n_elements,) * 2), directed=False)
        lengths = np.linalg.norm(np.diff(mesh.points[mesh.edges.astype(np.int64)], axis=1)[:, 0], axis=1)
        outline = np.zeros(mesh.n_elements)
        for side in (0, 1):
            beside, other = mesh.edge_elements[:, side], mesh.edge_elements[:, 1 - side]
            rows = np.flatnonzero((beside >= 0) & elements[beside] & ~((other >= 0) & elements[other]))
            np.add.at(outline, piece[beside[rows]], lengths[rows])
        areas = np.bincount(piece, self._element_measures(self.system) * elements, mesh.n_elements)
        return float((4.0 * areas[outline > 0.0] / outline[outline > 0.0]).max(initial=0.0))

    def _damping_coefficients(self, coefficients) -> tuple:
        """(mass-type damping coefficient: rho_s alpha per element, plus in the time domain the absorbing layer's
        graded rho_s sigma(x) as a callable of the quadrature points; gradient damping beta T tensor per element, or
        0.0) of the system's C."""
        damping = coefficients.damping_density() if np.any(coefficients.alpha != 0.0) else 0.0
        layer = self._absorbing_layer(coefficients)
        if layer is not None:
            uniform = damping

            def damping(points, elements, uniform=uniform, layer=layer, density=coefficients.density):
                values = density[elements][:, None] * layer(points)
                return values + (uniform[elements][:, None] if np.ndim(uniform) else 0.0)
        damping_a = 0.0
        if np.any(coefficients.beta != 0.0):
            beta = coefficients.beta
            damping_a = np.zeros((self._n_elements(), 2, 2))
            damping_a[:, 0, 0] = beta * coefficients.tension_xx
            damping_a[:, 1, 1] = beta * coefficients.tension_yy
            damping_a[:, 0, 1] = damping_a[:, 1, 0] = beta * coefficients.tension_xy
            damping_a = self._varying_tensor(damping_a, coefficients, beta)
        return damping, damping_a

    def _absorbing_layer(self, coefficients):
        """Time domain with PML faces: sigma(points) [1/s] of the rings as graded damping layers (transient.
        absorbing_profile for the fastest wave of the ring at the absorbing reference frequency, 0 Hz = the film
        speed), else None."""
        if self.dynamics is None or not self.pml_faces:
            return None
        from ...fem.pml import ring_widths
        from .transient import absorbing_profile
        frequency = self.dynamics.absorbing_frequency
        omega = 0.0 if frequency is None else 2.0 * math.pi * float(frequency)
        ring = ~self._window & ~coefficients.hole
        speed = coefficients.wave_speed(ring, omega) or coefficients.wave_speed(~coefficients.hole, omega)
        if not speed > 0.0:
            raise ValueError(f'{self._label()}: the absorbing ring needs a wave speed > 0: tension > 0 there, or set '
                             'pml_frequency for a plate without tension')
        widths = {face: width for face, width in ring_widths(self.domain.mesh).items() if face in self.pml_faces}
        return absorbing_profile(self.domain.mesh.window, widths, speed, self.dynamics.absorbing_reflection)

    def _set_port_medium(self, port, coefficients) -> None:
        """Per port edge (its window element: the cut) T_nn, T_ss (1 + j eta), rho_s (a plate port also D (1 + j eta),
        nu) into the port's guide (numeric strip modes: tension, density, loss and D may vary across the port);
        ValueError when the shear |T_xy| / |T_nn| exceeds the port's tension_tolerance (above PORT_UNIFORM_RTOL within
        it: a RuntimeWarning and port.medium_warning); port.tension_spread = the relative spread of T_nn (a record)."""
        elements = self._port_elements(port.edges)
        plate = isinstance(port, PlatePort)
        if plate != self._plate_port(port.edges, coefficients):
            raise ValueError(f"{self._label()}: port '{port.name}': bending_stiffness at the port changed between 0 and "
                             '> 0 after the system was built (film and plate ports differ); rebuild the model')
        normal, transverse, shear_tension = self._cut_tension(port.edges, elements, port.face, coefficients)
        magnitude = np.abs(normal)
        scale = max(float(magnitude.max()), 1e-300)
        shear = float(np.max(np.abs(shear_tension) / np.maximum(magnitude, 1e-300 * scale)))
        tolerance = port.tension_tolerance
        text = (f'shear tension tension_xy reaches {shear:.3g} of the normal tension at the port (the strip modes '
                'assume principal axes along the face)')
        if shear > tolerance:
            raise ValueError(f"{self._label()}: port '{port.name}': {text}, above its tension_tolerance {tolerance:.3g} "
                             '(raise tension_tolerance to drop the shear in the outside guide, e.g. a tension coupled '
                             'from a solid)')
        port.tension_spread = float(np.ptp(normal)) / scale
        port.medium_warning = ''
        if shear > PORT_UNIFORM_RTOL:
            port.medium_warning = (f"port '{port.name}': {text}; accepted (tension_tolerance {tolerance:.3g}) without "
                                   'the shear: expect reflections of the order of the shear ratio')
            warnings.warn(f'{self._label()}: {port.medium_warning}', RuntimeWarning, stacklevel=2)
        factor = (1.0 + 1j * coefficients.loss[elements]) if coefficients.lossy else 1.0
        medium = (normal * factor, transverse * factor, coefficients.density[elements])
        try:
            if plate:
                port.set_medium(*medium, coefficients.complex_bending()[elements], coefficients.poisson[elements])
            else:
                port.set_medium(*medium)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None

    def _cut_tension(self, edges, elements, face, coefficients) -> tuple:
        """(T_nn, T_ss, T_ns) [N/m] in the middle of each edge of a port cut, in its element."""
        mesh = self.domain.mesh
        middles = mesh.points[mesh.edges[edges].astype(np.int64)].mean(axis=1)
        xx, yy, xy = coefficients.tension_at(middles, elements)
        return (xx, yy, xy) if face[0] == 'x' else (yy, xx, xy)

    def _set_plate_projection(self, name, projector, coefficients) -> None:
        """Plate strip guides of a mode projection (ports.py header): a Hermite strip on its quadrature segments, walls
        by the window face they lie on (else clamped), per position the medium of each segment's midpoint element
        (T_xy ignored), one guide per distinct cut; ValueError off the mesh or where bending_stiffness is 0."""
        from .plate_ports import plate_guide, plate_projection_profiles, plate_strip
        what = f"mode_projection '{name}'"
        elements = projector.segment_elements
        if (elements < 0).any():
            raise ValueError(f'{self._label()}: {what}: a segment midpoint of its cross-section lies outside the mesh')
        kinds = []
        for face in self._guide_wall_faces(projector.cross_axis, projector.cross_start,
                                           projector.cross_start + projector.width):
            if face is not None and face in self.pml_faces:
                raise ValueError(f'{self._label()}: {what}: a guide wall on the PML face {face}')
            kinds.append('clamped' if face is None or face in self._face_clamps
                         else 'supported' if face in self._face_supports
                         else 'symmetry' if face in self._face_symmetries else 'free')
        strip = plate_strip(projector.segment_edges, tuple(kinds))
        middles = np.empty((*elements.shape, 2))
        middles[..., 1 - projector.cross_axis] = projector.positions[:, None]
        middles[..., projector.cross_axis] = 0.5 * (projector.segment_edges[:-1] + projector.segment_edges[1:])
        xx, yy, _ = coefficients.tension_at(middles, elements)
        normal, transverse = (xx, yy) if projector.cross_axis == 1 else (yy, xx)
        factor = (1.0 + 1j * coefficients.loss[elements]) if coefficients.lossy else 1.0
        lossy = coefficients.lossy or coefficients.bending_lossy
        dtype = np.complex128 if lossy else np.float64
        media = np.stack([np.asarray(values, dtype=dtype) for values in (
            normal * factor, transverse * factor, coefficients.density[elements],
            coefficients.complex_bending()[elements], coefficients.poisson[elements])])   # (5, positions, segments)
        rows = np.ascontiguousarray(np.moveaxis(media, 1, 0).reshape(elements.shape[0], -1))
        _, first, inverse = np.unique(rows.view(np.float64) if lossy else rows, axis=0,
                                      return_index=True, return_inverse=True)
        try:
            guides = [plate_guide(strip, *media[:, index]) for index in first]
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {what}: {exc}') from None
        projector.set_plate(guides, np.asarray(inverse).reshape(-1), plate_projection_profiles)
        projector.plate_walls = tuple(kinds)

    def _pml(self, omega_reference, coefficients):
        """fem.pml ring stretch of the pml faces for the fastest wave of the ring at omega_reference (sqrt(T / rho_s),
        with bending the propagating plate wave: MembraneCoefficients.wave_speed); None without."""
        if not self.pml_faces or self.dynamics is not None:   # time domain: the ring is a damping layer instead
            return None
        if not omega_reference > 0.0:
            raise ValueError(f'{self._label()}: a PML needs a reference frequency > 0: set target_frequency > 0 (or '
                             'pml_frequency) for an eigenfrequency study')
        ring = ~self._window & ~coefficients.hole
        speed = (coefficients.wave_speed(ring, omega_reference)
                 or coefficients.wave_speed(~coefficients.hole, omega_reference))
        if not speed > 0.0:
            raise ValueError(f'{self._label()}: the PML needs elements with areal_density > 0 and tension > 0 or '
                             'bending_stiffness > 0 (its strength is set for their wave speed)')
        return pml_ring(self.domain.mesh, speed, omega_reference, self.pml_reflection, faces=self.pml_faces)

    def _probe_value(self, probe, values) -> complex:
        return complex(values[probe.location])

    def _publish(self) -> None:
        """MembraneBase._publish, the complex w at every element's centroid (0 on holes and elements outside the solved
        region) formed on the Domain's xp (cupy: the element maps kept until the coefficients or dofs change, a direct
        cuDSS solve's device values when kept, else one upload of values): a sweep publishes each frequency its field
        policy asks for."""
        xp = self.xp
        coefficients = self._read_coefficients()
        maps = self._phasor_maps
        if maps is None or maps[0] is not coefficients or maps[1] is not self.full_dofs:
            solved = self._default_elements() & ~coefficients.hole
            self._phasor_maps = None   # the previous maps go first
            element_dofs = self.full_dofs.element_dofs
            if xp is not np:   # int32 device element dofs (the host keeps its int64 map)
                if self.full_dofs.n_dofs >= 2 ** 31:
                    raise ValueError(f'membrane: {self.full_dofs.n_dofs} dofs exceed the int32 device element dofs '
                                     '(< 2^31)')
                element_dofs = element_dofs.astype(np.int32)
            maps = self._phasor_maps = (coefficients, self.full_dofs, xp.asarray(element_dofs),
                                        xp.asarray(self._centroid_basis, dtype=np.float64), xp.asarray(solved))
        _, _, element_dofs, basis, solved = maps
        values = self._device_values if self._device_values is not None else xp.asarray(self.values)
        phasors = xp.where(solved, values[element_dofs] @ basis, 0.0)
        for name, values in (('w_re', phasors.real), ('w_im', phasors.imag), ('w_abs', xp.abs(phasors))):
            xp.copyto(self.fields[name], values.astype(DTYPE))

    # --- eigenfrequency: Bloch cells ---------------------------------------------------
    def solve_eigenfrequencies(self, n_resonances):
        """MembraneBase.solve_eigenfrequencies, on the Bloch-reduced pencil when an axis is periodic; with ports the
        nonlinear eigenproblem (port_resonances.py: complex omega, radiation Q); then the gas damping of every squeeze
        film per resonance."""
        self._eigen_preflight()
        if self._ports:
            return self._port_resonances(n_resonances)
        if not self.bloch_wavenumbers:
            solve = super().solve_eigenfrequencies(n_resonances)
            self._evaluate_squeeze_films(solve)
            return solve
        self.eigen_solve = None
        reference = self.pml_frequency if self.pml_frequency is not None else self.target_frequency
        system = self._ready_system(2.0 * math.pi * reference)
        solve_at, _ = self._shift_solver(system)
        self.eigen_solve = solve_at(self.target_frequency, n_resonances)
        self.selected_resonance = None
        self._judge_resonances(self.eigen_solve)
        self._evaluate_squeeze_films(self.eigen_solve)
        return self.eigen_solve

    def set_bloch_k(self, bloch_k) -> None:
        """New Bloch wave vector (k_x, k_y) [rad/m] for the next eigen solve (a reused sweep build): the prolongation
        and the plate seams are formed per solve, so the system stays, but for the loss of a film whose kinks at the
        periodic sides carry the phase."""
        values = tuple(float(value) for value in bloch_k)
        if len(values) != 2 or not all(math.isfinite(value) for value in values):
            raise ValueError(f'{self._label()}: set_bloch_k needs 2 finite wavenumbers [rad/m], got {bloch_k!r}')
        wavenumbers = {axis: values[axis] for axis in self.bloch_wavenumbers}
        if wavenumbers == self.bloch_wavenumbers:
            return
        self.bloch_wavenumbers = wavenumbers
        self.eigen_solve = None   # modes of the previous k
        if self._seams is not None:
            coefficients, parts = self._seams
            self._seams = (coefficients, {axis: part.with_phases(self.domain.mesh, axis, wavenumbers)
                                          for axis, part in parts.items()})
            if (self.system is not None and self.system.film_loss is not None
                    and self._seam_kinks(coefficients, coefficients.tension_tensor_at())):
                self.system.operator_dirty = True

    def _multi_shift_solve(self, reference, search):
        """MembraneBase._multi_shift_solve (search targets / band) with squeeze films; refused
        with ports (their resonances are refined one target at a time: port_resonances.py)."""
        self._eigen_preflight()
        if self._ports:
            raise ValueError(f'{self._label()}: an eigenfrequency study with ports takes one target_frequency (no '
                             'search_targets / band search: the port terms are frozen at the target for the seeds)')
        solve = super()._multi_shift_solve(reference, search)
        self._evaluate_squeeze_films(solve)
        return solve

    def _port_resonances(self, n_resonances):
        """port_resonances.solve_port_resonances on the system built for the PML reference (pml_frequency, else the
        target) -> HarmonicResonanceSolve kept as eigen_solve (complex omega; squeeze films evaluated after)."""
        from .port_resonances import solve_port_resonances
        self.eigen_solve = None
        reference = self.pml_frequency if self.pml_frequency is not None else self.target_frequency
        system = self._ready_system(2.0 * math.pi * reference)
        if system.pencil.has_damping:
            raise ValueError(f'{self._label()}: an eigenfrequency study with ports takes no rayleigh_alpha / '
                             'rayleigh_beta (the port refinement solves K - omega^2 M + Z(omega), without j omega C); '
                             'use loss_factor for the material loss there')
        if self.resonance_region is not None:
            raise ValueError(f'{self._label()}: an eigenfrequency study with ports takes no resonance_table region '
                             '(min_region_fraction / region_energy_fraction are not evaluated by the port refinement)')
        solve = solve_port_resonances(system, self.target_frequency, n_resonances, eigen_solver=self.eigen_solver,
                                      label=RESONANCE_LABEL, physics=self.name, buckling_cause=self.buckling_cause)
        self._port_resonance_counts[0] += int(solve.info['nonlinear_iterations'])
        self._port_resonance_counts[1] += int(solve.info['nonlinear_factorizations'])
        self.eigen_solve = solve
        self.selected_resonance = None
        self._judge_resonances(solve)
        self._evaluate_squeeze_films(solve)
        return solve

    def work_counters(self) -> dict:
        """MembraneBase.work_counters + port_resonance_iterations / port_resonance_factorizations (host SuperLU
        factors of T(omega)) of the eigen solves with ports (the estimate's port refinement items)."""
        counters = super().work_counters()
        if self._ports:
            counters['port_resonance_iterations'], counters['port_resonance_factorizations'] = \
                self._port_resonance_counts
        return counters

    def _eigen_preflight(self) -> None:
        """Refuse ports and (through model_check) squeeze films in a Bloch cell; reset the film rows."""
        if self._ports and self.bloch_wavenumbers:
            raise ValueError(f'{self._label()}: ports are not available in a Bloch cell (periodic axes)')
        for film in self.squeeze_films:
            film.rows = None
            if self.bloch_wavenumbers:
                (film.model_check or model_check_of(self.domain)).refuse(
                    f"{self._label()}: squeeze film '{film.name}' in a Bloch cell (periodic axes) has no periodic "
                    'pressure condition', BLOCH_FILM_CONSEQUENCE)

    def _shift_solver(self, system):
        """MembraneBase._shift_solver, or on a Bloch cell that of _bloch_shift_solver."""
        if not self.bloch_wavenumbers:
            return super()._shift_solver(system)
        return self._bloch_shift_solver(system)

    def _bloch_shift_solver(self, system):
        """pencil_shift_solver of P^H K P, P^H M P (+ the bending seam terms; with viscous damping P^H C P, whose
        bending part takes the seam terms of beta D) on the free Bloch masters."""
        filters = self._region_filters()
        eigen = system.eigen_pencil(filters.get('region_elements'), damped=True)
        pencil, dofs = system.pencil, system.dofs
        master, phase = bloch_masters(dofs, self.bloch_wavenumbers)
        free = np.zeros(dofs.n_dofs, dtype=bool)
        free[pencil.free] = True
        columns, prolongation = bloch_prolongation(master, phase, free)
        reduce = prolongation.tocsr()[pencil.free]
        stiffness, damping = eigen.stiffness, eigen.damping
        coefficients = self._read_coefficients()
        if self.bending:
            viscous_bending = coefficients.beta * coefficients.bending
            for axis in sorted(self.bloch_wavenumbers):
                phases = seam_phases(dofs.mesh, axis, self.bloch_wavenumbers)
                seam = assemble_seam_bending(dofs, coefficients.complex_bending(), coefficients.poisson, axis, phases,
                                             stretch=system.pml).tocsr()
                seam = seam[pencil.free][:, pencil.free]
                stiffness = stiffness + (seam if np.any(seam.data.imag) else seam.real)
                if damping is not None and np.any(viscous_bending != 0.0):
                    seam = assemble_seam_bending(dofs, viscous_bending, coefficients.poisson, axis, phases,
                                                 stretch=system.pml).tocsr()[pencil.free][:, pencil.free]
                    damping = damping + (seam if np.any(seam.data.imag) else seam.real)
        adjoint = reduce.conj().T.tocsr()
        reduced_stiffness = (adjoint @ stiffness @ reduce).tocsr()
        reduced_mass = (adjoint @ eigen.mass @ reduce).tocsr()
        reduced_damping = None if damping is None else (adjoint @ damping @ reduce).tocsr()
        kind = 'general' if np.iscomplexobj(reduce.data) else 'auto'
        in_region = None
        if eigen.in_region is not None:   # a master row is in the region when any dof it gathers is
            in_region = np.asarray(abs(reduce).T @ eigen.in_region.astype(np.float64) > 0.0).ravel()
        return pencil_shift_solver(
            reduced_stiffness, reduced_mass, self.eigen_solver, pencil=kind, damping=reduced_damping,
            buckling_cause=self.buckling_cause,
            in_window=system.in_window[columns], in_region=in_region,
            min_region_fraction=filters.get('min_region_fraction', 0.0),
            energy_weights=np.asarray(abs(reduced_mass).sum(axis=1), dtype=np.float64).ravel(),
            field_of=lambda vector: eigen.spread(reduce @ vector))

    # --- beam spots (beam_spot.py) ---------------------------------------------------------
    def add_beam_spot(self, spot):
        """Register a beam_spot.BeamSpotCoupling (its film_warnings go into finalize_warnings); returns it."""
        self.beam_spots.append(spot)
        return spot

    def finalize(self) -> None:
        """MembraneBase.finalize, then the ports that are held and the warnings of beam spots that mostly miss the film
        (the coefficients and holes are known now)."""
        super().finalize()
        self._check_held_ports()
        self.finalize_warnings = [text for spot in self.beam_spots for text in spot.film_warnings(self)]

    # --- squeeze films (squeeze_film.py) -------------------------------------------------
    def add_squeeze_film(self, film):
        """Register a squeeze_film.MembraneSqueezeFilm (evaluated after every eigenfrequency solve); returns it."""
        self.squeeze_films.append(film)
        return film

    def _film_seals(self) -> tuple:
        """(always-sealed mesh edges: window edges of clamped / supported / symmetry faces and symmetry outlines, held
        edges sealed where membrane lies on both sides) of the squeeze films' 'open_edges' vents."""
        mesh = self.domain.mesh
        faces = self._face_clamps | self._face_symmetries | (self._face_supports - self._face_odd_mirrors)
        sealed = [window_face_edges(mesh, face) for face in sorted(faces)] + list(self._symmetry_edge_sets)
        holds = [edges for edges, condition in self._edge_conditions if condition.kind == 'dirichlet']
        empty = np.zeros(0, dtype=np.int64)
        return (np.concatenate(sealed) if sealed else empty), (np.concatenate(holds) if holds else empty)

    def _evaluate_squeeze_films(self, solve) -> None:
        """Rows per resonance of every squeeze film: the 1 m-peak mode on the film's own numbering, Re omega and m_eff =
        Re(psi^H M psi) with the pencil mass rho_s."""
        if not self.squeeze_films:
            return
        system = self.system
        coefficients = self._read_coefficients()
        membrane_active = self._default_elements() & ~coefficients.hole
        free_ids = system.global_ids[system.pencil.free]
        mass = system.pencil.part('mass')
        shapes, omegas, masses = [], [], []
        for resonance in solve.resonances:
            field = np.array(resonance.field, dtype=np.complex128)
            film = field[:self._n_full()]
            peak = film[int(np.argmax(np.abs(film)))] if film.size else 0.0
            shape = field / peak if peak != 0.0 else field
            free_shape = shape[free_ids]
            shapes.append(shape[:film.size])
            omegas.append(float(resonance.omega.real))
            masses.append(float(np.real(np.vdot(free_shape, mass @ free_shape))))
        sealed, holds = self._film_seals()
        mesh = self.domain.mesh
        for film in self.squeeze_films:
            active = film.active_footprint(membrane_active, self._window, self.pml_faces)
            vents = film.vent_edges(mesh, active, sealed, holds, membrane_active)
            film.evaluate(film.build(mesh, active, vents, self.order), shapes, omegas, masses)

    # --- ports ----------------------------------------------------------------------
    def _record_frequency(self, frequency) -> None:
        for name, (projector, record) in self._projections.items():   # A4: from L V after a fields-free reduced solve
            projector.set_frequency(2.0 * math.pi * float(frequency))  # plate profiles (the samples: any frequency)
            samples = self.system.linear_output(('mode_projection', name),
                                                lambda values: projector.samples(values[:self._n_full()]))
            record.record(frequency, projector.project(samples))
        system = self.system
        if system is None or not system.ports:
            return
        omega = 2.0 * math.pi * float(frequency)
        outputs = system.port_outputs(omega)
        incident = sum(output['incident_power'] for output in outputs.values())
        for name, output in outputs.items():
            amplitudes, powers = self._port_records[name]
            amplitudes.record(frequency, {f'mode_{number}': complex(value)
                                          for number, value in enumerate(output['outgoing'], start=1)})
            values = {f'power_{number}': complex(value) for number, value in enumerate(output['power'], start=1)}
            values['incident_power'] = complex(incident)
            values['port_incident_power'] = complex(output['incident_power'])   # this port's (sector combination)
            powers.record(frequency, values)
        if self._scattering is not None:
            self._scattering.record(frequency, system)

    def _reset_records(self) -> None:
        for amplitudes, powers in self._port_records.values():
            amplitudes.clear()
            powers.clear()
        if self._scattering is not None:
            self._scattering.clear()
        for _, record in self._projections.values():
            record.clear()

    # --- membrane API (the definition callbacks) --------------------------------------
    def symmetry_edges(self, edges) -> None:
        """Even mirror plane on mesh edges (straight object outlines): with bending dw/dn = 0 on each active side."""
        self._slope_edge_sets.append(np.asarray(edges, dtype=np.int64))
        self._symmetry_edge_sets.append(np.asarray(edges, dtype=np.int64))
        self._discard_system()

    def clamp_edges(self, edges) -> None:
        """Hold w = 0 (with bending also dw/dn = 0 on each active side) on mesh edges (object outlines, the constraint
        edges of line objects)."""
        edges = np.asarray(edges, dtype=np.int64)
        self._edge_conditions.append((edges, _CLAMPED))
        self._slope_edge_sets.append(edges)
        self._clamp_edge_sets.append(edges)
        self._discard_system()

    def support_edges(self, edges, odd_mirror=False) -> None:
        """Hold w = 0 on mesh edges (object outlines, line objects), their slope free (an interior line: the slope
        stays continuous across it through the interior penalty); odd_mirror: an antisymmetry outline, along which the
        stretched film may slide."""
        edges = np.asarray(edges, dtype=np.int64)
        self._edge_conditions.append((edges, _CLAMPED))
        if odd_mirror:
            self._odd_edge_sets.append(edges)
        self._discard_system()

    def add_edge_force(self, edges, force, time_function=None) -> None:
        """Add a transverse force per length [N/m] (complex amplitude; time domain: x time_function(t)) on mesh edges
        (object outlines, interior line objects: integrated once along the line)."""
        edges = np.asarray(edges, dtype=np.int64)
        self._edge_conditions.append((edges, HarmonicCondition('neumann', complex(force))))
        self._record_load(time_function, 'edges', edges, complex(force))
        self._discard_system()

    def add_pressure(self, mask, pressure, phase=0.0, time_function=None) -> None:
        """Add a pressure amplitude [Pa] (number or per-element array) at phase [deg] on the window elements under the
        element mask (the PML ring takes none); time domain: x time_function(t) (None = 1)."""
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self._window
        values = np.asarray(to_host(pressure), dtype=np.float64)
        values = np.broadcast_to(values.reshape(-1) if values.ndim else values, elements.shape)
        added = np.where(elements, complex_amplitude(values, phase), 0.0)
        self._pressure += added
        self._record_load(time_function, 'pressure', added)
        self._discard_system()

    def add_point_force(self, point, force, phase=0.0, time_function=None) -> None:
        """Add a transverse point force [N] at phase [deg] at (x, y) [m]; time domain: x time_function(t)."""
        point, value = tuple(float(value) for value in point), complex(complex_amplitude(force, phase))
        self._point_forces.append((point, value))
        self._record_load(time_function, 'point', point, value)
        self._discard_system()

    # --- time domain hooks (solver_common) ----------------------------------------------------
    def _dof_points(self) -> np.ndarray:
        return self.full_dofs.dof_points()

    def _probe_row(self, probe):
        import scipy.sparse
        return scipy.sparse.csr_matrix(([1.0], ([0], [int(probe.location)])), shape=(1, self._n_full()))

    def _group_load(self, system, items) -> np.ndarray:
        """System-numbering load of one time-function group: its pressure and point forces through the system's
        source load, face / edge forces as edge loads (a held face drops its force, as in _new_system)."""
        from ...fem.assembly import assemble_edge_load
        load = np.zeros(len(system.global_ids), dtype=np.complex128)
        pressure = np.zeros(self._n_elements(), dtype=np.complex128)
        points = []
        held = self._face_clamps | self._face_supports | set(system.absorbing_faces)
        for kind, payload in items:
            if kind == 'pressure':
                pressure += payload[0]
            elif kind == 'point':
                points.append((np.asarray(payload[0], dtype=np.float64), complex(payload[1])))
            elif kind == 'face':
                if payload[0] not in held:
                    load += assemble_edge_load(system.dofs, system.face_entities(payload[0]), payload[1])
            elif kind == 'edges':
                load += assemble_edge_load(system.dofs, payload[0], payload[1])
            else:
                raise RuntimeError(f'{self._label()}: unknown load kind {kind!r}')
        saved = (system.source, system.point_loads)
        system.source, system.point_loads = (pressure if np.any(pressure != 0.0) else None), points
        try:
            load += system._source_load()
        finally:
            system.source, system.point_loads = saved
            system._load = None
        return load

    def _initial_rows(self, system, elements, value) -> tuple:
        rows = np.flatnonzero(system._element_rows(elements))
        if callable(value):
            values = np.asarray(value(system.dofs.dof_points()[rows]), dtype=np.float64)
            values = np.broadcast_to(values, rows.shape)
        else:
            values = np.full(rows.size, float(value))
        return rows, values

    def add_time_port(self, port, model_check=None):
        """A transient.TimeDomainPort on a PML face (its ring the absorbing layer of the drive) -> the port; on a plate
        through model_check (None: the domain's)."""
        if port.face not in self.pml_faces:
            raise ValueError(f"{self._label()}: time-domain port '{port.name}' needs pml_{port.face} on (the ring "
                             'absorbs the outgoing waves behind the drive line)')
        if any(other.face == port.face for other in self.time_ports):
            raise ValueError(f'{self._label()}: one time-domain port per face ({port.face} has one already)')
        if self.bending:
            (model_check or model_check_of(self.domain)).refuse(
                f"{self._label()}: time-domain port '{port.name}': film guides only (the plate line-force drive also "
                'launches evanescent waves)', PLATE_PORT_CONSEQUENCE)
        self.time_ports.append(port)
        self._discard_system()
        return port

    def _setup_time_port(self, system, port) -> None:
        """The drive line (window edge of the port face), its walls and mean medium (uniform within
        port.tension_tolerance), then port.setup on the system dofs."""
        coefficients = self._read_coefficients()
        active = self._default_elements() & ~coefficients.hole
        edges, start, width, _ = port_edges(self.domain.mesh, port.face, active)
        cross_axis = 1 if port.face[0] == 'x' else 0
        free_walls = self._free_walls(cross_axis, start, start + width, f"time-domain port '{port.name}'")
        mirror_walls = self._mirror_walls(cross_axis, start, start + width)
        elements = self._port_elements(edges)
        normal, transverse, _ = self._cut_tension(edges, elements, port.face, coefficients)
        for what, values in (('normal tension', normal), ('transverse tension', transverse),
                             ('areal density', coefficients.density[elements])):
            spread = float(np.ptp(values)) / max(float(np.abs(values).max()), 1e-300)
            if spread > port.tension_tolerance:
                raise ValueError(f"{self._label()}: time-domain port '{port.name}': the {what} varies by {spread:.3g} "
                                 f'along the drive line (above tension_tolerance {port.tension_tolerance:.3g})')
        port.setup(system.dofs, edges, start, width, free_walls, mirror_walls, float(np.mean(normal)),
                   float(np.mean(transverse)), float(np.mean(coefficients.density[elements])))

    def error_indicator(self):
        """eta^2 per element (float64 (n_elements,)) of the shown solution for mesh refinement: Kelly jumps h_E / T_K
        int_E |[T grad w . n]|^2 ds over edges between solved elements (1/2 per side; T_K the mean diagonal tension),
        one-sided on free (natural) outer edges and hole outlines, none on held edges, 0 in a PML ring; complex w by
        its modulus. Film only (a plate is refused)."""
        from ...fem.indicators import CHUNK_ITEMS, add_edge_terms, edge_sides, lagrange_at
        if self.bending:
            raise ValueError(f'{self._label()}: the error indicator is built for films (no bending_stiffness) only')
        self._sync_shown()
        if self.system is None or (self.selected_resonance is None and self.response_frequency is None
                                   and self.stepper is None):
            raise ValueError(f'{self._label()}: the error indicator needs a solve')
        mesh = self.domain.mesh
        coefficients = self._read_coefficients()
        tensor = coefficients.tension_tensor_at()

        def normal_flux(sides, side, rows, gradients):
            """(k, q) n . T grad w at the edge points, in the element on `side` of the rows."""
            elements = sides.elements[rows, side]
            values = tensor(sides.points[rows], elements) if callable(tensor) else tensor[elements][:, None]
            return np.einsum('kqc,kqcd,kqd->kq', sides.normals[rows], np.broadcast_to(
                values, (*gradients.shape[:2], 2, 2)), gradients)
        solved = self._default_elements() & ~coefficients.hole   # the ring too: its edge with the window is interior
        diagonal = 0.5 * (coefficients.tension_xx + coefficients.tension_yy)
        compliance = np.where(diagonal > 0.0, 1.0 / np.where(diagonal > 0.0, diagonal, 1.0), 0.0)
        held = np.zeros(mesh.n_edges, dtype=bool)
        for face in self._face_clamps | self._face_supports:
            held[window_face_edges(mesh, face)] = True
        for edges, condition in self._edge_conditions:
            if condition.kind == 'dirichlet':
                held[edges] = True
        values = np.asarray(self.values, dtype=np.complex128)
        eta_squared = np.zeros(mesh.n_elements)
        candidates = np.unique(mesh.element_edges[solved])
        for start in range(0, candidates.size, CHUNK_ITEMS):
            sides = edge_sides(mesh, candidates[start:start + CHUNK_ITEMS], solved, self.full_dofs.geometry_order)
            keep = ~held[sides.edges]
            if not keep.any():
                continue
            sides = sides.select(keep)
            _, gradients = lagrange_at(self.full_dofs, values, sides.elements[:, 0], sides.reference_points(0))
            jump = normal_flux(sides, 0, np.arange(len(sides.edges)), gradients)
            rows = np.flatnonzero(sides.two_sided)
            if rows.size:
                _, other = lagrange_at(self.full_dofs, values, sides.elements[rows, 1], sides.reference_points(1, rows))
                jump[rows] -= normal_flux(sides, 1, rows, other)
            add_edge_terms(eta_squared, sides, np.sum(np.abs(jump) ** 2 * sides.weights, axis=1), compliance)
        return np.where(self._window, eta_squared, 0.0)

    def add_probe_node(self, name, node):
        """Harmonic probe of w at a mesh node (a point object's node)."""
        node = int(node)
        if not 0 <= node < self.domain.mesh.n_points:
            raise ValueError(f'membrane probe node {node} is not a mesh node')
        return self._new_probe(name, node)

    def add_port(self, name, face, mode_count, incident_mode=0, amplitude=0.0, phase=0.0,
                 tension_tolerance=PORT_UNIFORM_RTOL, incidents=None, sector_drive=False, section=None) -> str:
        """Port on an outer face or a section (start, end) [m] of it along the face (ports.py; with bending_stiffness
        != 0 at the face plate_ports.py, decided at the system build): every strip mode absorbed exactly, mode_count
        reported, incident mode (0 = none; a film port numbers it on the unfolded guide when a wall is a mirror face)
        of amplitude [m] at phase [deg], or incidents [(mode, amplitude [m], phase [deg])]; shear accepted up to
        tension_tolerance; sector_drive: a parity-sector copy (_folded_incidents). Ports on one face must not overlap
        (touching ends are fine: separate guides with clamped walls there). Returns its name."""
        self._check_face(face)
        if section is not None:
            section = tuple(float(value) for value in section)
            if len(section) != 2 or not all(math.isfinite(value) for value in section) or not section[1] > section[0]:
                raise ValueError(f"{self._label()}: port '{name}': section must be (start, end) [m] with end > start, "
                                 f'got {section!r}')
        tolerance = guide_tolerance(self.domain.mesh.window)
        for other in self._ports:
            if other['face'] != face:
                continue
            if section is None or other['section'] is None:
                raise ValueError(f"{self._label()}: port '{name}' and port '{other['name']}' both cover {face}: a port "
                                 'on a face shared with another port needs section_start / section_end')
            if min(section[1], other['section'][1]) - max(section[0], other['section'][0]) > tolerance:
                raise ValueError(f"{self._label()}: port '{name}' overlaps port '{other['name']}' on {face} (sections "
                                 f"{section} and {other['section']} m)")
        if 'xy'.index(face[0]) in self.bloch_wavenumbers:
            raise ValueError(f'{self._label()}: port on the periodic face {face}')
        mode_count, tension_tolerance = int(mode_count), float(tension_tolerance)
        if not (math.isfinite(tension_tolerance) and tension_tolerance > 0.0):
            raise ValueError(f'{self._label()}: port tension_tolerance must be a finite value > 0, got '
                             f'{tension_tolerance!r}')
        if incidents is None:
            incidents = [(incident_mode, amplitude, phase)] if int(incident_mode) else []
        drives = []
        for number, value, angle in incidents:
            if float(number) != int(number) or int(number) < 1:
                raise ValueError(f"{self._label()}: port '{name}': incident modes are whole numbers >= 1, got "
                                 f'{number!r}')
            drives.append((int(number), complex(complex_amplitude(value, angle))))
        self._ports.append({'name': str(name), 'face': face, 'section': section, 'mode_count': mode_count,
                            'incidents': drives,
                            'tension_tolerance': tension_tolerance, 'sector_drive': bool(sector_drive)})
        modes = tuple(f'mode_{number}' for number in range(1, mode_count + 1))
        self._port_records[str(name)] = (
            HarmonicProbeRecord(modes, unit='m', label=f'outgoing mode amplitudes at {name}'),
            HarmonicProbeRecord(tuple(f'power_{number}' for number in range(1, mode_count + 1))
                                + ('incident_power', 'port_incident_power'), unit='W', label=f'mode powers at {name}'))
        self._discard_system()
        return str(name)

    def add_port_scattering(self, name):
        """The port_sparameters.PortScattering recorded per driven frequency: the S matrix between every guided mode of
        every port (one more solve per mode). ValueError for a second one."""
        if self._scattering is not None:
            raise ValueError(f"{self._label()}: S-parameters '{name}': '{self._scattering.name}' already records the "
                             'matrix of every port')
        self._scattering = PortScattering(name)
        return self._scattering

    def _refuse_ports_beside_mirror(self, system) -> None:
        """model_check refusal of S-parameters with a port that does not end on every mirror plane of the model (the
        half model drives its image along)."""
        mirrors = sorted(self._face_symmetries | self._face_odd_mirrors)
        beside = [port.name for port in system.ports
                  if any(face[0] == port.face[0] for face in mirrors)
                  or sum(wall is not None for wall in port.mirror_walls) < len(mirrors)]
        if beside:
            model_check_of(self.domain).refuse(*beside_mirror_texts(beside, mirrors))

    def port_records(self, name) -> tuple:
        """(outgoing amplitude record, power record) of port `name`."""
        return self._port_records[name]

    def port_medium(self, name) -> dict:
        """{'tension_spread' (relative spread of the normal tension across the port, NaN before a solve),
        'tension_tolerance', 'medium_warning' ('' none), 'section' ([start, end] [m] of the guide, None before a
        solve), 'free_walls' ([at start, at end]), 'mirror_walls' (sign or None each), 'sector_modes' / 'sector_signs'
        (ports.unfolded_modes; None for a plate port: no sector combination), 'sector_drive_scale', 'plate_walls'
        (strip wall kinds of a plate port, None for a film port)} of port `name` (the result extras; None before a
        solve)."""
        tolerance = next(port['tension_tolerance'] for port in self._ports if port['name'] == name)
        port = next((port for port in (self.system.ports if self.system is not None else ()) if port.name == name), None)
        if port is None:
            return {'tension_spread': math.nan, 'tension_tolerance': tolerance, 'medium_warning': '', 'section': None,
                    'free_walls': None, 'mirror_walls': None, 'sector_modes': None, 'sector_signs': None,
                    'sector_drive_scale': None, 'plate_walls': None}
        plate = isinstance(port, PlatePort)
        numbers, signs = (None, None) if plate else unfolded_modes(port.mirror_walls, port.mode_count)
        return {'tension_spread': float(port.tension_spread), 'tension_tolerance': tolerance,
                'section': [port.start, port.start + port.width],
                'medium_warning': port.medium_warning, 'free_walls': list(port.free_walls),
                'mirror_walls': list(port.mirror_walls), 'sector_modes': None if plate else numbers.tolist(),
                'sector_signs': None if plate else signs.tolist(), 'sector_drive_scale': port.drive_scale,
                'plate_walls': list(port.wall_kinds) if plate else None}

    def add_mode_projection(self, name, guide_axis, cross_start, cross_end, positions, mode_count) -> tuple:
        """Mode projection along guide_axis (0 x / 1 y) at positions [m], located once (ports.mode_projector) and
        recorded per driven frequency; returns (ModeProjector, ProjectionRecord); shown_mode_projection(name) = the
        shown solution's a_n. With bending the plate strip modes per frequency (ports.py header)."""
        projector = mode_projector(self.domain.mesh, self.full_dofs, guide_axis, cross_start, cross_end, positions,
                                   mode_count)
        self._projections[str(name)] = (projector, ProjectionRecord())
        return self._projections[str(name)]

    def shown_mode_projection(self, name) -> np.ndarray:
        """Complex (mode_count, points) a_n of the shown solution for mode projection `name` (a plate projection at the
        shown frequency: the driven one, or Re omega / 2 pi of the shown resonance)."""
        projector, _ = self._projections[name]
        if projector.plate:
            if self.selected_resonance is not None:
                omega = float(self.eigen_solve.resonances[self.selected_resonance - 1].omega.real)
            elif self.response_frequency is not None:
                omega = 2.0 * math.pi * float(self.response_frequency)
            else:
                raise ValueError(f"{self._label()}: mode_projection '{name}': no solution shown yet")
            projector.set_frequency(omega)
        return projector.apply(self.film_values)

    # --- display ----------------------------------------------------------------------
    def renderer(self):
        return FEMFieldRenderer(self, 'membrane', MEMBRANE_FIELD_INFOS, lambda: shown_label(self))

    def field_dofs(self, name):
        """fem DofMap of state field or source slot `name` (the transfer contract): every one is per element (P0)."""
        if name not in self.state() and name not in self.source_slots:
            raise ValueError(f"{self._label()} has no state field or source slot '{name}'")
        return self.element_map

    def outline_materials(self) -> tuple:
        return {}, ~self._default_elements() | self._read_coefficients().hole

    def outline_shown(self):
        self._sync_shown()
        return self.film_values

    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients): the w phasor parts (time domain: w(t)) and w_velocity on the full P1 / P2 map,
        tension / areal density per element."""
        self._sync_shown()
        if component == 'w_velocity':
            return self.full_dofs, self.velocity_values()
        if component in PHASOR_FIELD_NAMES:
            values = self.film_values
            parts = {'w_re': values.real, 'w_im': values.imag, 'w_abs': np.abs(values), 'w_phase': np.angle(values)}
            return self.full_dofs, parts[component]
        if component in MEMBRANE_FIELD_INFOS:
            return self.element_map, self._display_values(component)
        raise KeyError(f"{self._label()} has no field '{component}'")
