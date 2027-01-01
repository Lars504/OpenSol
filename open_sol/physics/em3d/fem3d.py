"""FEMPhysics3D: 3D EM on a TetrahedronMesh: Nedelec first kind degree 1 / 2, materials and a Cartesian PML
shell at omega; resonances by the em_fdfd_3d eigen layer (eigenfrequency.solve_resonances, squared Cayley map, sparse
mass, host SuperLU or a cuDSS factor, frozen at the target omega) and driven solves with volume sources and boundary
terms (fem_driven3d, one factor per frequency). Scripts use it directly; em_fdfd_3d on a 'tetrahedra' mesh wraps it
(fem_solver3d.FEMResonancePhysics3D)."""
# Formulation (exp(+j omega t), unconjugated Galerkin: complex symmetric with PML / loss): curl (Lambda / mu)^-1 curl E
# = k^2 eps Lambda E, k = omega / C0, Lambda = diag(s_y s_z / s_x, s_x s_z / s_y, s_x s_y / s_z) of the complex
# coordinate stretches s = kappa + sigma / (alpha + j omega_t eps0) (em3d CPML grading over the shell width beyond each
# cpml window face, sigma_max = cpml_sigma_max at width / cpml_npml); Lambda = 1 in the window. K = int curl W . nu'
# curl W, M = int W . eps' W; A = -K + k_t^2 M on the free dofs (eigenfrequency.py sign, B = -M sparse). Walls:
# pec / antisymmetric faces and the outer side of a PML shell (the industry-standard default exterior) fix the
# tangential dofs; pmc / symmetric faces are natural (mirror planes = window faces); PEC elements drop out with every
# dof they touch; zero-thickness PEC sheets (TetrahedronMesh.sheets, kind pec) fix the dofs on their faces (_pinned).
# Periodic faces (Bloch): the mesh's two sides must match node for node with the same node order (the builtin Kuhn split does; fem.dofs3d.periodic_dof_partners raises otherwise); each hi-side dof stands
# for its lo-side master times e^{-j k L} per crossed period (fem.dofs3d.bloch_masters: F(x + L) = F(x) e^{-j k L}, L =
# the node extent), u = P u_free, and the test space is the conjugate one, so A_free = P^H A P (likewise K, M, W):
# Hermitian without loss / PML, not complex symmetric once a phase is complex (LU, no LDL^T or Rayleigh polish); k = 0
# keeps P real and the system symmetric. A master is pinned with any dof it stands for. set_bloch_k replaces the phases
# on the kept dof pairs (a periodic port at an incidence angle sets k per frequency: fem_driven_terms3d `bloch_k`). Elements hold the material of
# their region (fem.mesh3d: the last solid at the centroid clamped into the window, so the shell
# extrudes the window-edge materials). PML share: the per-row energy of W = int W . |Re eps| W (no stretch), window
# rows = dofs whose entity centre lies in the closed window. Equilibration of a cuDSS / MUMPS / PARDISO factor:
# (|diag K| + k_t^2 |diag M|)^-1/2 (cudss_factor header). Rule degree 2 x degree, + 2 in PML elements (varying Lambda).
# Eigen solves add the passive boundary terms (surface impedances: n_excitations 0) frozen at the target omega to K
# (_with_passive_terms; complex B makes the resonances lossy: Q from Im omega); ports stay driven-only.
# Driven solves (fem_driven3d header) assemble the same K, M at the solve's omega (no energy matrix / window rows) and
# keep that system per omega beside the eigen one; omega (the wavelength setting) stays the eigen target (every
# assembly streams its blocks into the dof map's kept pattern: fem.assembly3d.assemble_nedelec_parts_3d; a frequency
# sweep sums by kept slot maps from its NEDELEC_REUSE_CALLS-th assembly on, while the PEC / PML element sets stay).
# The shown field (renderers, fields_at) is the selected resonance or one column of the last driven solve, H taken at
# its own omega (complex for a resonance) with the 1 / mu of the materials it was solved with.
# Beam envelope (set_envelope, fem_envelope3d header; driven solves only): the driven assembly adds the envelope blocks
# (fem.envelope3d) of the frequency's wave vector to the curl blocks of the window and the PML shell (the system is
# then Hermitian-like, symmetric False: general LU); the coefficients are the envelope A, so fields_at multiplies by
# e^{-j k . x} (H from curl A - j k x A). Refused with periodic faces (a Bloch phase and an envelope phase on one
# axis are not combined), in the eigen path and with the nedelec_krylov solver (its gradient smoother assumes the
# plain curl's null space). Generated harmonics (solve_generated, fem_nonlinear3d): the same driven core at n omega
# with twin boundary terms and the nonlinear polarisation source, beside the pump solve (self.driven stays the pump).
# Off-diagonal permittivity (crystals at an angle, gyrotropic media: fem_tensor3d header, element_tensors): blocks added
# to the diagonal mass blocks of the elements that have it. A gyration sets symmetric False (general LU, no polish);
# the energy matrix W keeps |Re eps| of the diagonal (a positive measure for the PML share, not an energy).
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0, MU0
from ...core.model_check import model_check_of
from ...fem.assembly3d import assemble_nedelec_parts_3d, nedelec_blocks_3d
from ...fem.dissection import expect_order, prolongation_rows, solved_rows
from ...fem.dofs import bloch_master_map, bloch_prolongation
from ...fem.dofs3d import (axis_dof_partners, bloch_masters, nedelec_degree_prolongation, nedelec_dofs_3d,
                           nedelec_gradient_matrix)
from ...fem.elements3d import tetrahedron_geometry
from ...fem.envelope3d import envelope_blocks_3d
from ...fem.mesh3d import OUTER_FACES_3D
from ...fem.sampling3d import PointLocator3D, evaluate_nedelec_3d
from ...fem.sheets3d import sheet_dofs
from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver, pattern_combination
from ...solvers.cudss_factor import is_cudss_factor
from ...solvers.direct_estimates import runtime_size_issue, vector_3d_size_issue
from ...solvers.host_direct import is_host_direct_factor
from ...solvers.nedelec_krylov import NedelecKrylovSolver
from ...solvers.reduced_basis import ResidualReducedBasis
from ...solvers.sparse_direct import SYMMETRIC_OPTION_BACK_ENDS, SparseDirectSolver
from ..em.boundaries import _grading_values, cpml_sigma_max
from ..em.eigenfrequency import solve_resonances
from ..em.layer_resolution import element_index, layer_elements, layer_warning, resolved_stretch
from ..em.solvers.kept_factor import KeptFactor
from .fdfd3d import ARNOLDI_BASIS_PER_WANTED, ARPACK_TOLERANCE_FLOOR
from .fem_driven3d import DrivenSource3D, prepare_driven_3d, solve_driven_3d, solve_driven_channel_3d
from .fem_driven_terms3d import DrivenBoundaryTerm3D
from .fem_envelope3d import BeamEnvelope3D, envelope_points_phase
from .fem_tensor3d import face_types_of, mirror_refusal, tensor_materials

ELEMENT_ORDERS = (1, 2)
FIELD_CACHE_POINTS = 500_000   # sampled points whose E / H (96 B each) fields_located keeps per selected resonance
_FIXED_FACE_TYPES = frozenset(('pec', 'antisymmetric', 'cpml'))   # tangential E 0 on the mesh's outer side
# host SuperLU size rule: FEM unknowns x this ~ the Yee E unknowns of equal fill (denser
# rows: ~18 / ~45 nonzeros vs Yee's 13); uncalibrated first figures
YEE_EQUIVALENT_UNKNOWNS = {1: 1.5, 2: 3.5}


@dataclass(frozen=True)
class FEMMaterial3D:
    """Material of a mesh region: eps_r (number or (xx, yy, zz) diagonal), sigma_e [S/m], mu_r, sigma_m [ohm/m];
    pec=True makes the region a perfect conductor (its elements and every dof they touch drop out). eps_off_diagonal
    (eps_xy, eps_xz, eps_yz) of a symmetric tensor and the gyration vector (g_x, g_y, g_z) of a magneto-optic medium,
    D = eps E + j E x g (fem_tensor3d header), real or complex."""
    eps_r: object = 1.0
    sigma_e: float = 0.0
    mu_r: float = 1.0
    sigma_m: float = 0.0
    pec: bool = False
    eps_off_diagonal: object = None
    gyration: object = None

    def eps_at(self, omega) -> np.ndarray:
        """(3,) complex eps_r - j sigma_e / (omega eps0) on the diagonal."""
        return np.broadcast_to(np.asarray(self.eps_r, dtype=np.complex128), (3,)) - 1j * self.sigma_e / (omega * EPS0)

    def mu_at(self, omega) -> complex:
        return complex(self.mu_r) - 1j * self.sigma_m / (omega * MU0)


SHELL_REMEDY = ('raise pml_cells (a thicker layer), or make the mesh finer there (a smaller maximum element size, or a '
                'size on the object that runs into the layer)')


@dataclass(frozen=True, eq=False)
class PMLShell3D:
    """Complex coordinate stretch of the mesh's PML shell: thickness and peak conductivity per outer face (0 without a
    shell there) with the em3d CPML grading; tensor() = Lambda at points."""
    window: tuple                 # (x0, y0, z0, x1, y1, z1) [m]
    widths: dict                  # face -> shell thickness [m]
    sigma_max: dict               # face -> peak conductivity [S/m]
    kappa_max: dict               # face -> peak stretch: pml_kappa_max, or what the elements resolve of it (shell_at)
    alpha_max: float              # [S/m]
    grading_order: int
    elements: dict                # face with a shell -> layer_resolution.LayerElements

    @property
    def active(self) -> bool:
        return any(width > 0.0 for width in self.widths.values())

    def stretches(self, points, omega) -> tuple:
        """Complex128 (s_x, s_y, s_z) of shape points.shape[:-1] (1 inside the window)."""
        points = np.asarray(points, dtype=np.float64)
        result = []
        for axis, name in enumerate('xyz'):
            coordinate = points[..., axis]
            stretch = np.ones(coordinate.shape, dtype=np.complex128)
            for face, depth in ((f'{name}_lo', self.window[axis] - coordinate),
                                (f'{name}_hi', coordinate - self.window[3 + axis])):
                width = self.widths[face]
                inside = depth > 0.0
                if width <= 0.0 or not inside.any():
                    continue
                sigma, kappa, alpha = _grading_values(np.clip(depth[inside] / width, 0.0, 1.0), self.sigma_max[face],
                                                      self.kappa_max[face], self.alpha_max, self.grading_order)
                stretch[inside] = kappa + sigma / (alpha + 1j * float(omega) * EPS0)
            result.append(stretch)
        return tuple(result)

    def tensor(self, points, omega) -> np.ndarray:
        """(..., 3) diagonal Lambda = (s_y s_z / s_x, s_x s_z / s_y, s_x s_y / s_z) at points."""
        s_x, s_y, s_z = self.stretches(points, omega)
        return np.stack([s_y * s_z / s_x, s_x * s_z / s_y, s_x * s_y / s_z], axis=-1)


def pml_shell_3d(mesh, boundary_config) -> PMLShell3D:
    """PMLShell3D of the mesh's shell (node extent beyond the window per face) with the CPML settings of a
    BoundaryConfig3D; ValueError when a shell face and the cpml faces disagree."""
    bounds = mesh.bounds
    window = tuple(float(value) for value in mesh.window)
    slack = 1e-9 * max(bounds[3] - bounds[0], bounds[4] - bounds[1], bounds[5] - bounds[2])
    widths, sigma_max, elements = {}, {}, {}
    centroids = mesh.points[mesh.tets].mean(axis=1)
    volumes = None
    for axis, name in enumerate('xyz'):
        extents = ((f'{name}_lo', window[axis] - bounds[axis]), (f'{name}_hi', bounds[3 + axis] - window[3 + axis]))
        for face, width in extents:
            width = width if width > slack else 0.0
            if (width > 0.0) != (getattr(boundary_config, face) == 'cpml'):
                raise ValueError(f"tetrahedron mesh PML shell on {face}: {'present' if width > 0.0 else 'missing'}, "
                                 f"but the face is {getattr(boundary_config, face)}; mesh and boundary settings "
                                 'disagree')
            widths[face] = width
            sigma_max[face] = cpml_sigma_max(boundary_config, width / int(boundary_config.cpml_npml)) if width else 0.0
            if width:
                volumes = np.abs(mesh.volumes()) if volumes is None else volumes
                beyond = (centroids[:, axis] < window[axis] if face.endswith('lo')
                          else centroids[:, axis] > window[3 + axis])
                elements[face] = layer_elements(mesh.points, mesh.tets, beyond, axis, volumes)
    return PMLShell3D(window=window, widths=widths, sigma_max=sigma_max,
                      kappa_max=dict.fromkeys(widths, float(boundary_config.cpml_kappa_max)),
                      alpha_max=float(boundary_config.cpml_alpha_max), grading_order=int(boundary_config.cpml_order),
                      elements=elements)


@dataclass(frozen=True, eq=False)
class BlochIdentification:
    """Periodic dof identification (module header): master (n_dofs,) int64 = the dof each dof stands for (itself off
    the hi sides), phase (n_dofs,) complex128 with u = phase x u_master."""
    master: np.ndarray
    phase: np.ndarray

    @property
    def complex_phase(self) -> bool:
        return bool(np.any(self.phase != 1.0))


def _shifted_operator(mass, curl, target_squared):
    """CSR target_squared M - K keeping every stored entry: values only when M and K share one pattern
    (canonical, assemble_nedelec_parts_3d), else pattern_combination (Bloch P^H A P)."""
    if (mass.has_canonical_format and curl.has_canonical_format and np.array_equal(mass.indptr, curl.indptr)
            and np.array_equal(mass.indices, curl.indices)):
        import scipy.sparse
        operator = scipy.sparse.csr_matrix((target_squared * mass.data - curl.data, mass.indices.copy(),
                                            mass.indptr.copy()), shape=mass.shape)
        operator.has_canonical_format = True
        return operator
    return pattern_combination((mass, curl), (target_squared, -1.0))


def bloch_identification(dofs, boundary_config):
    """BlochIdentification of the periodic axes of a BoundaryConfig3D (bloch_k [rad/m], period = the node extent
    along the axis); None without periodic faces; ValueError when the mesh sides do not match."""
    axes = [axis for axis, name in enumerate('xyz') if boundary_config.periodic(name)]
    if not axes:
        return None
    master, phase = bloch_masters(dofs, {axis: float(boundary_config.bloch_k[axis]) for axis in axes})
    return BlochIdentification(master=master, phase=phase)


@dataclass(frozen=True, eq=False)
class FEMSystem3D:
    """Host system of one assembly at omega [rad/s] on the free dofs: operator A, curl-curl K, mass M, energy matrix W
    (CSR), in_window (n,), equilibration (n,), free (n,) int64 dof indices (Bloch: the free masters), prolongation
    (n_dofs, n) CSR u = P u_free with the Bloch phases (None: plain selection of `free`), symmetric (A^T = A). A driven
    assembly (FEMPhysics3D.driven_system) leaves operator, energy, in_window and equilibration None."""
    omega: float
    free: np.ndarray
    operator: object
    curl: object
    mass: object
    energy: object
    in_window: np.ndarray
    equilibration: np.ndarray
    prolongation: object = None
    symmetric: bool = True
    definite_mass: bool = False   # M of positive real eps on every non-PEC element (definite when real)
    wave_vector: object = None    # beam-envelope k (3,) tuple [rad/m] of a driven assembly, None = full field


class FEMPhysics3D:
    """Resonances and driven solves of a TetrahedronMesh (module header): materials {region name: FEMMaterial3D}
    (background for untagged elements) or a callable omega -> ((m, 3) complex eps, (m,) complex 1 / mu, (m,) bool pec)
    per element (the model path, em3d fem_solver3d), a BoundaryConfig3D (cpml faces need the mesh's PML shell, periodic
    faces matching mesh sides; bloch_k as em_fdfd_3d), element_order 1 / 2, the target wavelength [m];
    solve_eigenfrequencies / select_resonance as em_fdfd_3d; add_source / add_boundary_term, then solve_driven(omega)
    (linear_solver: a SparseDirectSolver, None = a private host SuperLU one); fields_at samples the shown resonance or
    driven column; invalidate() after a material change; release() frees a kept cuDSS / host direct factor.
    tensor_materials: with a callable `materials`, omega -> fem_tensor3d.TensorMaterials3D or None (the off-diagonal
    permittivity and gyration per element)."""

    def __init__(self, mesh, boundary_config, materials=None, background=None, element_order=2, wavelength=1.55e-6,
                 eigen_solver=None, linear_solver=None, tensor_materials=None):
        if element_order not in ELEMENT_ORDERS:
            raise ValueError(f'FEMPhysics3D element_order must be 1 or 2, got {element_order!r}')
        wavelength = float(wavelength)
        if not (math.isfinite(wavelength) and wavelength > 0.0):
            raise ValueError(f'FEMPhysics3D wavelength must be finite and > 0 [m], got {wavelength!r}')
        unknown = [] if callable(materials) else sorted(set(materials or {}) - set(mesh.region_names))
        if unknown:
            raise ValueError(f'FEMPhysics3D: materials for regions the mesh does not have: {unknown}')
        self.mesh = mesh
        self.model_check = None         # core.model_check.ModelCheck of the terms and solves (None: STRICT)
        self.boundary_config = boundary_config
        self.materials = materials if callable(materials) else dict(materials or {})
        if tensor_materials is not None and not callable(materials):
            raise ValueError('FEMPhysics3D: tensor_materials goes with a callable materials; named regions take '
                             'FEMMaterial3D.eps_off_diagonal / gyration')
        self._tensor_materials = tensor_materials
        self.background = FEMMaterial3D() if background is None else background
        self.element_order = int(element_order)
        self.omega = 2.0 * math.pi * C0 / wavelength
        self._owns_eigen_solver = eigen_solver is None
        self.eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
        if linear_solver is not None and not isinstance(linear_solver, (SparseDirectSolver, NedelecKrylovSolver)):
            raise TypeError(f'FEMPhysics3D driven solves factorise with a sparse_direct SparseDirectSolver (or iterate '
                            f'with a NedelecKrylovSolver), got {type(linear_solver).__name__}')
        if isinstance(linear_solver, NedelecKrylovSolver) and int(element_order) != 2:
            raise ValueError('the nedelec_krylov linear solver needs quadratic elements (its coarse level is the '
                             'linear one); use a sparse_direct linear solver for linear elements')
        self._hierarchy = None          # fem.dofs3d.nedelec_degree_prolongation (nedelec_krylov), built once
        self._gradients = None          # fem.dofs3d.nedelec_gradient_matrix (nedelec_krylov hybrid smoother), once
        self._window_dofs = None        # bool (n_dofs,): a window element reaches the dof (nedelec_krylov coarse space)
        self._owns_linear_solver = linear_solver is None
        self.linear_solver = SparseDirectSolver('scipy_splu', backend='cpu') if linear_solver is None else linear_solver
        self.dofs = nedelec_dofs_3d(mesh, self.element_order)
        self.pml = pml_shell_3d(mesh, boundary_config)   # with the stretch of the settings; the solves take shell_at
        self._shell = None             # (omega, PMLShell3D) of the last shell_at
        self.shell_issue = None        # layer_resolution.layer_warning of the first solve ('' once judged and fine)
        self.bloch = bloch_identification(self.dofs, boundary_config)   # None without periodic faces
        self._bloch_k = tuple(float(k) if boundary_config.periodic(name) else 0.0
                              for name, k in zip('xyz', boundary_config.bloch_k))   # of self.bloch (set_bloch_k)
        self._bloch_partners = None     # {axis: fem.dofs3d.axis_dof_partners}, kept by set_bloch_k
        self.system = None             # FEMSystem3D of the last eigen assembly (at omega)
        self._driven_system = None      # FEMSystem3D of the last driven assembly (at its own omega)
        self.eigen_solve = None
        self.selected_resonance = None  # 1-based
        self.resonance_region = None    # eigenfrequency.ResonanceRegion (cells = bool per element), None = none
        self.min_q_factor = 0.0         # of the resonances that the eigen solve keeps (0: all)
        self.boundary_terms = []        # fem_driven_terms3d.DrivenBoundaryTerm3D, labels unique (add_boundary_term)
        self.sources = []               # fem_driven3d.DrivenSource3D volume sources (add_source)
        self.driven = None              # fem_driven3d.DrivenSolve3D of the last driven solve
        self.shown_column = None        # column of self.driven shown (None: a resonance or nothing)
        self.coefficients = None        # complex (n_dofs,) Nedelec coefficients of the shown field
        self._field_omega = None        # omega of the shown field (complex for a resonance): H = j curl E / (omega mu)
        self._inverse_mu = None         # (m,) complex 1 / mu per element of the shown field's materials
        # cuDSS / MUMPS / PARDISO factors kept for plan reuse, one KeptFactor per slot (_factorize): 'driven' = the
        # pump solve and the generated harmonics (refactorised in place), ('mixing', label, channel) = the further
        # channels of a nonlinear mixing, alive beside the pump's during its iteration and kept across wavelengths
        self._kept_factors = {}
        self.driven_channel = None      # fem_driven3d.DrivenChannel3D of solve_driven(keep_channel=True), else None
        self._reduced_settings = None   # (tolerance, max_basis) while a reduced sweep runs (start_reduced)
        self._reduced = None            # its solvers.reduced_basis.ResidualReducedBasis (built at the first solve)
        self._locator = None
        self._field_cache = {}          # (id(elements), id(reference)) -> (elements, reference, read-only fields)
        self._field_cache_points = 0
        self._counters = {'assemblies': 0, 'assembly_seconds': 0.0, 'driven_solves': 0, 'generated_solves': 0,
                          'mixing_factorizations': 0}
        self.envelope = None            # fem_envelope3d.BeamEnvelope3D of the driven solves (set_envelope), None
        self._field_wave_vector = None  # beam-envelope k of the shown field (fields_at applies e^{-j k . x}), None
        # inverse design: fem_design3d.DesignSystems3D, whose kept driven assemblies are refreshed on the design
        # elements only (driven_system returns them while set), None
        self.design_systems = None

    # ---- materials and walls ----
    def element_materials(self, omega):
        """((m, 3) complex eps_r, (m,) complex 1 / mu_r, (m,) bool pec) per element at omega [rad/s] (boundary terms
        read them in prepare: fem_driven_terms3d header)."""
        if callable(self.materials):
            return self.materials(omega)
        names = self.mesh.region_names
        table = [self.materials.get(name, self.background) for name in names] + [self.background]
        region = np.where(self.mesh.region >= 0, self.mesh.region, len(names))
        eps = np.array([material.eps_at(omega) for material in table])[region]
        inverse_mu = (1.0 / np.array([material.mu_at(omega) for material in table]))[region]
        pec = np.array([material.pec for material in table])[region]
        return eps, inverse_mu, pec

    def element_tensors(self, omega):
        """fem_tensor3d.TensorMaterials3D of the non-PEC elements with off-diagonal permittivity or a gyration at omega
        [rad/s], None without any (element_materials then says everything). Every reader of element_materials that
        uses eps adds these terms or refuses them."""
        if callable(self.materials):
            return None if self._tensor_materials is None else self._tensor_materials(omega)
        names = self.mesh.region_names
        table = [self.materials.get(name, self.background) for name in names] + [self.background]
        if all(material.eps_off_diagonal is None and material.gyration is None for material in table):
            return None
        region = np.where(self.mesh.region >= 0, self.mesh.region, len(names))

        def values(attribute):
            rows = [getattr(material, attribute) for material in table]
            if all(row is None for row in rows):
                return None
            rows = [np.zeros(3) if row is None else np.asarray(row) for row in rows]
            if any(row.shape != (3,) for row in rows):
                raise ValueError(f'FEMMaterial3D.{attribute} needs three numbers')
            return np.array(rows)[region]
        return tensor_materials(values('eps_off_diagonal'), values('gyration'),
                                np.array([material.pec for material in table])[region])

    def shell_at(self, omega) -> PMLShell3D:
        """The PML shell of a solve at omega [rad/s]: its stretch lowered to what the elements resolve
        (layer_resolution.resolved_stretch); kept until invalidate() or another omega."""
        omega = float(omega)
        if not self.pml.active:
            return self.pml
        if self._shell is None or self._shell[0] != omega:
            eps, inverse_mu, pec = self.element_materials(omega)
            pec = np.asarray(pec, dtype=bool)
            mu = np.ones(len(pec), dtype=np.complex128)
            mu[~pec] = 1.0 / np.asarray(inverse_mu)[~pec]
            index = element_index(np.moveaxis(np.asarray(eps), 1, 0), mu, pec)
            shell = resolved_stretch(self.pml, index, omega, self.element_order)
            if self.shell_issue is None:
                self.shell_issue = layer_warning(shell, index, omega, self.element_order, SHELL_REMEDY) or ''
            self._shell = (omega, shell)
        return self._shell[1]

    def pec_elements(self) -> np.ndarray:
        """Bool per element: perfect conductor (frequency independent)."""
        return np.asarray(self.element_materials(self.omega)[2], dtype=bool)

    def locate(self, points) -> tuple:
        """(elements (p,) int64, -1 outside; reference coordinates (p, 3)) of points (p, 3) [m] (one kept
        PointLocator3D)."""
        if self._locator is None:
            self._locator = PointLocator3D(self.mesh)
        return self._locator.locate(points)

    def _pinned(self, pec_elements, eigen=False):
        """Sorted int64 pinned dofs: those of PEC elements (minus the boundary terms' claimed_dofs; eigen: only the
        passive terms', as only they enter the eigen system: an interior port's plane stays PEC-backed there), of no
        active element, on fixed outer faces and on the mesh's PEC sheets (fem.sheets3d.sheet_dofs: tangential E 0 on
        their faces)."""
        dofs = self.dofs
        pec_dofs = dofs.element_dofs_of(pec_elements)
        terms = [term for term in self.boundary_terms if not eigen or int(term.n_excitations) == 0]
        claimed = [np.asarray(values, dtype=np.int64).reshape(-1)
                   for values in (term.claimed_dofs(self) for term in terms) if values is not None]
        if claimed:   # interior ports backed by PEC (fem_driven_terms3d header): free although PEC elements touch them
            pec_dofs = np.setdiff1d(pec_dofs, np.concatenate(claimed))
        pinned = [pec_dofs]
        used = np.zeros(dofs.n_dofs, dtype=bool)
        used[dofs.element_dofs[~pec_elements].ravel()] = True
        pinned.append(np.flatnonzero(~used))
        for face in OUTER_FACES_3D:
            if getattr(self.boundary_config, face) in _FIXED_FACE_TYPES:
                pinned.append(dofs.face_dofs(self.mesh.face_tags[face]))
        pinned.append(sheet_dofs(dofs))
        return np.unique(np.concatenate(pinned))

    @property
    def bloch_k(self) -> tuple:
        """(kx, ky, kz) [rad/m] of the current Bloch phases (the BoundaryConfig3D's until set_bloch_k; 0 on
        non-periodic axes)."""
        return self._bloch_k

    def set_bloch_k(self, bloch_k) -> None:
        """New Bloch wave vector (kx, ky, kz) [rad/m] of the periodic axes (other components ignored): the phases of the
        kept dof pairs are recomputed and both systems re-assemble at their next use (a no-op for the current k);
        ValueError without periodic faces or for a non-finite k."""
        values = tuple(float(value) for value in bloch_k)
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            raise ValueError(f'set_bloch_k needs a finite (kx, ky, kz) [rad/m], got {bloch_k!r}')
        axes = [axis for axis, name in enumerate('xyz') if self.boundary_config.periodic(name)]
        if not axes:
            raise ValueError('set_bloch_k: the boundary config has no periodic faces')
        values = tuple(values[axis] if axis in axes else 0.0 for axis in range(3))
        if values == self._bloch_k:
            return
        if self._bloch_partners is None:   # the node matching is mesh work: once
            self._bloch_partners = {axis: axis_dof_partners(self.dofs, axis)
                                    for axis in axes}
        bounds = self.mesh.bounds
        master, phase = bloch_master_map(self.dofs.n_dofs, [bounds[3 + axis] - bounds[axis] for axis in range(3)],
                                         {axis: values[axis] for axis in axes}, self._bloch_partners.__getitem__,
                                         self.mesh.periodic_shift)
        self.bloch = BlochIdentification(master=master, phase=phase)
        self._bloch_k = values
        self.invalidate()

    def _follow_bloch_k(self, omega) -> None:
        """set_bloch_k from the boundary terms that need one at omega (fem_driven_terms3d `bloch_k`); ValueError when
        they disagree."""
        wanted = {}
        for term in self.boundary_terms:
            value = term.bloch_k(self, omega)
            if value is not None:
                wanted[term.label] = tuple(float(component) for component in value)
        if not wanted:
            return
        if len(set(wanted.values())) > 1:
            raise ValueError(f'driven solve: boundary terms need different Bloch wave vectors {wanted} [rad/m]')
        self.set_bloch_k(next(iter(wanted.values())))

    # ---- assembly ----
    def invalidate(self):
        """Materials changed: the next solve re-assembles (the shown field stays until then)."""
        self._shell = None
        self.system = None
        self._driven_system = None

    def _refresh_system(self):
        if self.system is None:
            self.system = self._assemble(self.omega)
        return self.system

    def driven_system(self, omega, wave_vector=None) -> FEMSystem3D:
        """FEMSystem3D (K, M, free, prolongation; no eigen extras) at omega [rad/s] and the beam-envelope wave vector
        (3,) [rad/m] (None: full field), kept until invalidate() or another omega / wave vector."""
        key = None if wave_vector is None else tuple(float(value) for value in np.asarray(wave_vector).reshape(3))
        if self.design_systems is not None:
            if key is not None:
                raise ValueError('a design region does not combine with the beam envelope (its operator is not '
                                 'complex symmetric: the adjoint cannot reuse the forward factor)')
            return self.design_systems.system(omega)
        system = self._driven_system
        if system is None or system.omega != float(omega) or system.wave_vector != key:
            self._driven_system = None   # the old matrices go before the new ones are assembled
            self._driven_system = system = self._assemble(float(omega), eigen=False, wave_vector=key)
        return system

    def assemble_driven(self, omega) -> FEMSystem3D:
        """A fresh full-field driven FEMSystem3D at omega [rad/s] (no cache: fem_design3d keeps its own)."""
        return self._assemble(float(omega), eigen=False)

    def set_envelope(self, envelope) -> None:
        """Solve every later driven frequency as a beam envelope (fem_envelope3d.BeamEnvelope3D; None = full field
        again); TypeError for another object, ValueError with periodic faces (module header)."""
        if envelope is not None and not isinstance(envelope, BeamEnvelope3D):
            raise TypeError(f'set_envelope needs a BeamEnvelope3D or None, got {type(envelope).__name__}')
        if envelope is not None and self.bloch is not None:
            raise ValueError('the beam envelope does not combine with periodic (Bloch) faces (module header)')
        if envelope is not None and isinstance(self.linear_solver, NedelecKrylovSolver):
            raise ValueError('the beam envelope needs a sparse_direct linear solver (the nedelec_krylov smoother '
                             "assumes the plain curl's gradient null space)")
        self.envelope = envelope
        self._driven_system = None

    def envelope_wave_vector(self, omega, terms=None):
        """(3,) float64 beam-envelope k [rad/m] at omega (the boundary terms prepared at omega; terms None: the
        boundary_terms, else that term list, e.g. a mixing input's twins), None without an envelope."""
        if self.envelope is None:
            return None
        wave_vector = np.asarray(self.envelope.wave_vector(self, omega, terms), dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(wave_vector)):
            raise ValueError(f"beam envelope '{self.envelope.label}': wave vector {wave_vector.tolist()} is not finite")
        return wave_vector

    def _assemble(self, omega, eigen=True, wave_vector=None) -> FEMSystem3D:
        """FEMSystem3D at omega (module header); eigen False skips the operator, energy matrix, window rows and
        equilibration (the driven solve forms its own); wave_vector: the beam-envelope k (3,) of a driven assembly
        (its blocks join the curl blocks; module header)."""
        if eigen and wave_vector is not None:
            raise ValueError('the beam envelope is a driven-only formulation (no eigenfrequency assembly)')
        started = time.perf_counter()
        mesh, dofs = self.mesh, self.dofs
        eps, inverse_mu, pec = self.element_materials(omega)
        tensors = self.element_tensors(omega)   # None: diagonal materials only
        if tensors is not None:
            refusal = mirror_refusal(tensors.drawn_names(), face_types_of(self.boundary_config))
            if refusal is not None:
                model_check_of(self).refuse(*refusal, key='tensor permittivity mirror')
        in_pml = ~mesh.window_elements() if self.pml.active else np.zeros(mesh.n_elements, dtype=bool)
        degree = 2 * self.element_order
        energy_eps = np.abs(eps.real)
        # K, M and W blocks of the window elements, then the PML shell's, streamed per chunk into one kept pattern
        # (fem.assembly3d.assemble_nedelec_parts_3d: no block stacks, the slot map kept across frequencies; the
        # pattern is value-free, explicit zeros kept) with one free restriction for all three
        enveloped = wave_vector is not None and any(value != 0.0 for value in wave_vector)
        window = ~pec & ~in_pml
        same_energy = np.array_equal(energy_eps[window], eps[window])   # real eps >= 0: W blocks = M blocks (a view)

        def window_blocks(chunk):
            _, curl, mass = nedelec_blocks_3d(dofs, inverse_mu, eps, elements=chunk, degree=degree)
            if enveloped:   # same element order as the curl blocks (fem.envelope3d)
                curl = curl + envelope_blocks_3d(dofs, inverse_mu, wave_vector, elements=chunk, degree=degree)[1]
            energy = None
            if eigen:
                energy = (mass.real if same_energy else
                          nedelec_blocks_3d(dofs, None, energy_eps, elements=chunk, degree=degree)[2])
            if tensors is not None:   # a new array where it adds: the energy may view the diagonal blocks
                mass = tensors.added(mass, dofs, chunk, degree=degree)
            return curl, mass, energy
        parts = [(window, window_blocks)]
        if in_pml.any():
            shell = self.shell_at(omega)

            def stretched_nu(points, elements):
                return inverse_mu[elements][:, None, None] / shell.tensor(points, omega)

            def stretched_eps(points, elements):
                return eps[elements][:, None, :] * shell.tensor(points, omega)

            def stretches(points):
                return np.stack(shell.stretches(points, omega), axis=-1)

            def pml_blocks(chunk):
                _, curl, mass = nedelec_blocks_3d(dofs, stretched_nu, stretched_eps, elements=chunk,
                                                  degree=degree + 2)
                if tensors is not None:
                    mass = tensors.added(mass, dofs, chunk, stretches, degree=degree + 2)
                if enveloped:
                    curl = curl + envelope_blocks_3d(dofs, stretched_nu, wave_vector, elements=chunk,
                                                     degree=degree + 2)[1]
                energy = nedelec_blocks_3d(dofs, None, energy_eps, elements=chunk, degree=degree)[2] if eigen else None
                return curl, mass, energy
            parts.append((~pec & in_pml, pml_blocks))
        pinned = self._pinned(pec, eigen)
        prolongation = None
        if self.bloch is None:
            free = np.setdiff1d(np.arange(dofs.n_dofs), pinned)
            curl, mass, energy = assemble_nedelec_parts_3d(dofs, parts, free=free)
        else:
            curl, mass, energy = assemble_nedelec_parts_3d(dofs, parts)
            unpinned = np.ones(dofs.n_dofs, dtype=bool)
            unpinned[pinned] = False   # a master is pinned with any dof it stands for (PEC or wall on either side)
            free, prolongation = bloch_prolongation(self.bloch.master, self.bloch.phase, unpinned)
            adjoint = prolongation.conj().T.tocsr()
            curl, mass, energy = (None if matrix is None else (adjoint @ matrix @ prolongation).tocsr()
                                  for matrix in (curl, mass, energy))
        operator = equilibration = in_window = None
        # envelope and gyration: Hermitian-like without loss, never complex symmetric
        symmetric = ((self.bloch is None or not self.bloch.complex_phase) and not enveloped
                     and not (tensors is not None and tensors.gyrotropic))
        definite_mass = bool(np.all(eps[~pec].real > 0.0)) and (tensors is None or tensors.positive_definite(eps))
        if eigen:
            curl, symmetric = self._with_passive_terms(curl, omega, free, prolongation, symmetric)
            target_squared = (omega / C0) ** 2
            operator = _shifted_operator(mass, curl, target_squared)   # every entry kept: cuDSS plan reuse
            equilibration = 1.0 / np.sqrt(np.abs(curl.diagonal()) + target_squared * np.abs(mass.diagonal()))
            in_window = mesh.in_window(dofs.dof_points()[free])
        self._counters['assemblies'] += 1
        self._counters['assembly_seconds'] += time.perf_counter() - started
        return FEMSystem3D(omega=float(omega), free=free, operator=operator, curl=curl, mass=mass, energy=energy,
                           in_window=in_window, equilibration=equilibration, prolongation=prolongation,
                           symmetric=symmetric, wave_vector=wave_vector,
                           definite_mass=definite_mass)   # eigenfrequency "Real spectra"

    def _with_passive_terms(self, curl, omega, free, prolongation, symmetric):
        """(K of the eigen system plus the passive boundary terms (n_excitations 0: surface impedances) frozen at the
        target omega, symmetric and every such term's flag): their B(omega_t) restricted like K, every entry kept;
        ports are left out (driven-only). ValueError for a passive term with low_rank (the eigen path has no border)."""
        from .fem_driven3d import _term_matrix, restrict_matrix
        from ...fem.assembly import pattern_sum
        frozen = []
        for term in self.boundary_terms:
            if int(term.n_excitations) != 0:
                continue
            term.prepare(self, omega)
            if term.low_rank(omega) is not None:
                raise ValueError(f"boundary term '{term.label}': a passive low-rank term cannot enter the "
                                 'eigenfrequency system (no border there); give it a sparse matrix()')
            matrix = _term_matrix(term, omega, self.dofs.n_dofs)
            if matrix is not None:
                frozen.append(restrict_matrix(matrix, free, prolongation))
                symmetric = symmetric and bool(term.symmetric)
        return (curl if not frozen else pattern_sum([curl.astype(np.complex128)] + frozen)), symmetric

    def expect_order(self, runtime, system, n_rows) -> None:
        """The counted elimination order (fem.dissection) of a system's operator with its port border behind (n_rows in
        all) for a runtime's SuperLU."""
        rows = (solved_rows(self.dofs.n_dofs, system.free) if system.prolongation is None
                else prolongation_rows(system.prolongation))
        expect_order(runtime, self.dofs, rows, n_rows=n_rows)

    # ---- eigenfrequency study ----
    def solve_eigenfrequencies(self, n_resonances, shift_request=None):
        """Up to n_resonances resonances nearest the wavelength (squared-Cayley shift-invert of A on the free dofs;
        host SuperLU under the 3D size rule at YEE_EQUIVALENT_UNKNOWNS, or a cuDSS / MUMPS / PARDISO factor) ->
        EigenSolve; shift_request: solve_resonances'."""
        self.eigen_solve = None
        system = self._refresh_system()
        n_free = len(system.free)
        issue = runtime_size_issue(vector_3d_size_issue(int(n_free * YEE_EQUIVALENT_UNKNOWNS[self.element_order])),
                                   self.eigen_solver, n_free, symmetric=system.symmetric)
        if issue is not None and issue[0] == 'error':
            raise ValueError(f'eigenfrequency solve ({n_free:,} Nedelec degree-{self.element_order} unknowns): '
                             f'{issue[1]}')
        region = self.resonance_region
        region_options = {}
        if region is not None:   # the free rows (Bloch: masters) of every dof the region's elements touch
            touched = np.zeros(self.dofs.n_dofs, dtype=bool)
            touched[self.dofs.element_dofs[np.asarray(region.cells, dtype=bool)].ravel()] = True
            region_options = {'in_region': touched[system.free], 'min_region_fraction': region.min_fraction}
        self.expect_order(self.eigen_solver, system, n_free)
        self.eigen_solve = solve_resonances(
            system.operator, system.mass, system.omega, system.energy, system.in_window, n_resonances,
            spectral_map='squared_cayley', warnings=() if issue is None else (issue[1],), eigen_solver=self.eigen_solver,
            tolerance_floor=ARPACK_TOLERANCE_FLOOR if self.pml.active else 0.0,
            basis_per_wanted=ARNOLDI_BASIS_PER_WANTED, symmetric=system.symmetric, equilibration=system.equilibration,
            definite_mass=system.definite_mass, min_q_factor=self.min_q_factor,
            shift_request=shift_request, **region_options)
        return self.eigen_solve

    def select_resonance(self, number):
        """Resonance `number` (1-based) of the last solve becomes the sampled field (Bloch: hi-side dofs phased)."""
        resonance = self.eigen_solve.resonances[number - 1]
        if self.system.prolongation is not None:
            coefficients = np.asarray(self.system.prolongation @ resonance.field, dtype=np.complex128)
        else:
            coefficients = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
            coefficients[self.system.free] = resonance.field
        _, inverse_mu, _ = self.element_materials(self.omega)   # of the solved materials: H of fields_at
        self._show(coefficients, complex(resonance.omega), inverse_mu, None)
        self.selected_resonance = number
        self.shown_column = None

    def _show(self, coefficients, omega, inverse_mu, wave_vector):
        """The sampled field: coefficients (n_dofs,), its omega (H), the 1 / mu it was solved with and its beam-envelope
        wave vector (3,) tuple (None: full field); caches reset."""
        self.coefficients = coefficients
        self._field_omega = omega
        self._inverse_mu = inverse_mu
        self._field_wave_vector = None if wave_vector is None else np.asarray(wave_vector, dtype=np.float64).reshape(3)
        self._field_cache.clear()
        self._field_cache_points = 0

    # ---- driven solves ----
    def add_boundary_term(self, term):
        """Attach a fem_driven_terms3d.DrivenBoundaryTerm3D (port, lumped port, surface impedance); TypeError for
        another object, ValueError for an empty label or one already used by a term or source. Every driven solve
        prepares the terms in this order (= the S matrix order)."""
        if not isinstance(term, DrivenBoundaryTerm3D):
            raise TypeError(f'add_boundary_term needs a DrivenBoundaryTerm3D, got {type(term).__name__}')
        self._check_new_label(term.label, f'boundary term {type(term).__name__}')
        self.boundary_terms.append(term)
        return term

    def add_source(self, source):
        """Attach a fem_driven3d.DrivenSource3D (PointDipole3D, VolumeCurrent3D); labels as add_boundary_term."""
        if not isinstance(source, DrivenSource3D):
            raise TypeError(f'add_source needs a DrivenSource3D, got {type(source).__name__}')
        self._check_new_label(source.label, f'driven source {type(source).__name__}')
        self.sources.append(source)
        return source

    def _check_new_label(self, label, what):
        if not isinstance(label, str) or not label:
            raise ValueError(f'{what} needs a non-empty label, got {label!r}')
        if label in self.driven_labels():
            raise ValueError(f"{what}: label '{label}' is already used (labels are unique per physics: terms and "
                             'sources name result columns)')

    def driven_labels(self) -> tuple:
        """Labels of the boundary terms, then of the sources; ValueError when one is empty or repeated (finalize)."""
        labels = tuple(term.label for term in self.boundary_terms) + tuple(source.label for source in self.sources)
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        if repeated or not all(isinstance(label, str) and label for label in labels):
            raise ValueError(f'driven boundary terms and sources need unique non-empty labels; repeated: {repeated}')
        return labels

    def driven_size_issue(self, n_unknowns):
        """(level, text) of the 3D SuperLU size rule for a driven factor of n_unknowns (None on another back end, or
        within the rule)."""
        return runtime_size_issue(vector_3d_size_issue(int(n_unknowns * YEE_EQUIVALENT_UNKNOWNS[self.element_order])),
                                  self.linear_solver, n_unknowns)

    def solve_driven(self, omega, keep_channel=False):
        """Driven solve at omega [rad/s] (fem_driven3d.solve_driven_3d): one factorisation by the linear solver (a
        cuDSS / MUMPS / PARDISO factor is kept and refactorised in place by the next frequency's), every column solved
        on it; shows column 0 (the sources, else the first excitation) -> DrivenSolve3D (also self.driven).
        keep_channel: self.driven_channel keeps its DrivenChannel3D (loads, operator, factor: the pump channel of a
        nonlinear mixing, fem_mixing3d) until the next solve_driven or release_channel()."""
        self.driven = None
        self.driven_channel = None
        warnings = []
        self._follow_bloch_k(omega)   # periodic ports at an incidence angle: k_t of this omega

        def factorize(operator, symmetric, row_scale):
            return self._factorize(operator, symmetric, row_scale, omega, warnings)

        reduced = None
        if self._reduced_settings is not None:
            if self._reduced is None:   # sized on the free dofs of the first assembly (kept by driven_system)
                tolerance, max_basis = self._reduced_settings
                self._reduced = ResidualReducedBasis(len(self.driven_system(omega).free), np, tolerance, max_basis,
                                                     label='em_fdfd_3d reduced sweep')
            reduced = self._reduced
        solve, channel = solve_driven_channel_3d(self, omega, factorize, reduced)
        solve.info.update(warnings=tuple(warnings), back_end=self.linear_solver.back_end)
        if isinstance(self.linear_solver, NedelecKrylovSolver) and not solve.info.get('reduced'):
            solve.info['iterations'] = tuple(self.linear_solver.last_iterations)   # GMRES per column
        self.driven = solve
        if keep_channel:
            self.driven_channel = channel
        del channel
        self._counters['driven_solves'] += 1
        self.show_driven_column(0)
        return solve

    def _factorize(self, operator, symmetric, row_scale, omega, warnings, slot='driven'):
        """Factor of a driven operator by the linear solver (solve_driven_3d's factorize; host SuperLU equilibrated by
        row_scale): the 3D size rule (ValueError past it, else its warning appended to `warnings`); a cuDSS / MUMPS /
        PARDISO factor is kept in `slot` and refactorised in place by the next call of that slot (same pattern: the
        pump and the harmonics share 'driven'; every further mixing channel has its own slot)."""
        if isinstance(self.linear_solver, NedelecKrylovSolver):   # iterative: a preconditioner, no full factor
            return self._krylov_preconditioner(operator, symmetric, row_scale, omega)
        issue = self.driven_size_issue(operator.shape[0])
        if issue is not None:
            if issue[0] == 'error':
                raise ValueError(f'driven solve ({operator.shape[0]:,} Nedelec degree-{self.element_order} '
                                 f'unknowns): {issue[1]}')
            warnings.append(issue[1])
        kept = self._kept_factors.setdefault(slot, KeptFactor())
        previous = kept.take_previous()
        if previous is not None and self.linear_solver.back_end not in SYMMETRIC_OPTION_BACK_ENDS:
            previous.release()   # an 'auto' runtime fell back to SuperLU (B1b)
            previous = None
        # symmetric_known: the canonical operator is complex symmetric by construction (no Bloch phase, symmetric
        # terms, no envelope, no gyration): no canonicalising copy or asymmetry check; SuperLU ignores it.
        # scale_superlu: SuperLU factors R A R (solvers sub file): the port border rows carry other units than the
        # field rows, and unscaled its 0.1 diagonal-pivot threshold took a near-zero pivot (SHG guide on a
        # mirror-symmetric mesh: residual 3e12)
        factor = self.linear_solver.factorize_host(operator, symmetric=symmetric, row_scale=row_scale,
                                                   previous=previous, symmetric_known=symmetric, scale_superlu=True)
        if is_cudss_factor(factor) or is_host_direct_factor(factor):
            kept.keep(factor)
        return factor

    def solve_generated(self, omega, terms, sources, wave_vector):
        """Driven solve at omega [rad/s] driven only by `sources` (fem_nonlinear3d: the nonlinear polarisation of a
        pump solve) with the boundary `terms` (twins of the pump's: fem_driven_terms3d harmonic_twin) and the
        beam-envelope wave vector (3,) or None -> DrivenSolve3D (the sources column alone; its outgoing waves and
        source powers). Leaves self.driven, the shown field and a reduced sweep alone; the factor is kept like
        solve_driven's."""
        warnings = []

        def factorize(operator, symmetric, row_scale):
            return self._factorize(operator, symmetric, row_scale, omega, warnings)

        solve = solve_driven_3d(self, omega, factorize, None, terms=terms, sources=sources, excite=False,
                                wave_vector=wave_vector)
        solve.info.update(warnings=tuple(warnings), back_end=self.linear_solver.back_end)
        self._counters['generated_solves'] += 1
        return solve

    def prepare_mixing_channel(self, omega, terms, wave_vector, slot, excite=False):
        """Factored fem_driven3d.DrivenChannel3D of a nonlinear-mixing channel at omega [rad/s] (fem_mixing3d): the
        boundary `terms` (twins of the pump's), no volume source, the excitation loads of the terms when excite (a
        second input channel), the beam-envelope wave vector (3,), None (full field) or fem_driven3d.FROM_FEM (the
        envelope's own, read from `terms`); its factor kept in `slot` (cuDSS / MUMPS / PARDISO: refactorised in place
        at the next wavelength). channel.warnings: the size-rule texts. ValueError with the nedelec_krylov solver."""
        issue = self.mixing_solver_issue()
        if issue is not None:
            raise ValueError(issue)
        warnings = []
        channel = prepare_driven_3d(self, omega, terms=terms, sources=[], excite=excite, wave_vector=wave_vector,
                                    allow_undriven=True)
        channel.factorize(lambda operator, symmetric, row_scale: self._factorize(operator, symmetric, row_scale, omega,
                                                                                 warnings, slot))
        channel.warnings = tuple(warnings)
        self._counters['mixing_factorizations'] += 1
        return channel

    def mixing_solver_issue(self):
        """Why the nonlinear mixing cannot run on the linear solver (None: a sparse_direct factor)."""
        if isinstance(self.linear_solver, NedelecKrylovSolver):
            return ('nonlinear mixing needs a sparse_direct linear solver: every iteration back-substitutes on each '
                    'channel factor (nedelec_krylov would rerun GMRES per channel solve)')
        return None

    def release_channel(self) -> None:
        """Drop the kept pump DrivenChannel3D (its factor stays in the 'driven' slot when kept there)."""
        self.driven_channel = None

    def start_reduced(self, tolerance, max_basis):
        """Reduced frequency sweep (solvers.reduced_basis, fem_driven3d header): from now on every solve_driven first
        tries the minimal-residual solution of all its columns over the earlier exact solutions, accepted only when
        every column's true relative residual ||b - S x|| / ||b|| is <= tolerance (S(omega) assembled exactly, ports'
        matrices included), else factorises and adds the exact columns. Materials must stay fixed over the sweep. The
        solves stay in sweep order (no out-of-order snapshots: wave ports track their modes and phases from the
        previous frequency, so a different path would change the S phases)."""
        ResidualReducedBasis(1, np, tolerance, max_basis)   # checks the settings now (ValueError)
        self._reduced_settings = (float(tolerance), int(max_basis))
        self._reduced = None

    def finish_reduced(self) -> dict:
        """End the reduced sweep: its record (ResidualReducedBasis.record), basis freed; {} when none ran."""
        sweep, self._reduced = self._reduced, None
        self._reduced_settings = None
        if sweep is None:
            return {}
        record = sweep.record()
        sweep.release()
        return record

    def show_driven_column(self, column):
        """Column `column` (index or label) of the last driven solve becomes the sampled field."""
        if self.driven is None:
            raise RuntimeError('FEMPhysics3D: show_driven_column before a driven solve')
        if isinstance(column, str):
            if column not in self.driven.labels:
                raise ValueError(f'driven column {column!r} is not one of {self.driven.labels}')
            column = self.driven.labels.index(column)
        _, inverse_mu, _ = self.element_materials(self.driven.omega)
        self._show(self.driven.solutions[:, int(column)], complex(self.driven.omega), inverse_mu,
                   self.driven.info.get('wave_vector'))
        self.shown_column = int(column)
        self.selected_resonance = None

    def show_generated(self, solve):
        """The sources column of a solve_generated result (its omega, materials and envelope wave vector) becomes the
        sampled field; self.driven stays the pump solve (shown_column None)."""
        self.show_field(solve.solutions[:, 0], solve.omega, solve.info.get('wave_vector'))

    def show_field(self, coefficients, omega, wave_vector):
        """Full-numbering coefficients (n_dofs,) solved at omega [rad/s] with the beam-envelope wave vector (3,) or
        None become the sampled field (a generated harmonic, a mixing channel); self.driven stays the pump solve."""
        _, inverse_mu, _ = self.element_materials(omega)
        self._show(np.asarray(coefficients, dtype=np.complex128), complex(omega), inverse_mu, wave_vector)
        self.shown_column = None
        self.selected_resonance = None

    @property
    def field_omega(self):
        """omega [rad/s] of the shown field (complex for a resonance), None before one is shown."""
        return self._field_omega

    def shown_state(self) -> dict:
        """Host copies of the shown field (snapshot solutions: fem_solver3d.solution_state)."""
        return {'coefficients': None if self.coefficients is None else self.coefficients.copy(),
                'field_omega': self._field_omega,
                'inverse_mu': None if self._inverse_mu is None else self._inverse_mu.copy(),
                'wave_vector': None if self._field_wave_vector is None else tuple(self._field_wave_vector.tolist()),
                'selected_resonance': self.selected_resonance, 'shown_column': self.shown_column}

    def restore_shown(self, state) -> None:
        """Write a shown_state back (field caches reset; the systems are not reassembled)."""
        coefficients, inverse_mu = state['coefficients'], state['inverse_mu']
        self._show(None if coefficients is None else coefficients.copy(), state['field_omega'],
                   None if inverse_mu is None else inverse_mu.copy(), state.get('wave_vector'))
        self.selected_resonance = state['selected_resonance']
        self.shown_column = state['shown_column']

    def release(self) -> None:
        """Free every kept driven factor (outside the cupy pool / numpy: root "GPU memory and session lifetime") and the
        kept pump channel."""
        self.driven_channel = None
        for kept in self._kept_factors.values():
            kept.release()
        if isinstance(self.linear_solver, NedelecKrylovSolver):
            self.linear_solver.release()

    def _krylov_preconditioner(self, operator, symmetric, row_scale, omega):
        """solvers.nedelec_krylov KrylovSolve of the free-dof operator: the degree-1 prolongation on the free dofs
        (an edge is free with both its slots); the r border unknowns of low-rank terms (fem_driven3d header: the
        operator then has n_free + r rows) stay in the coarse space as identity columns, so the coarse operator is the
        bordered degree-1 system. With a PML shell the coarse space is degree 1 only on the window: the degree-2 dofs no
        window element reaches are identity columns (the shell exact on the coarse level, nedelec_krylov header "PML
        shell"); the degree-1 columns are the edges of window elements (their window slots keep them independent of
        the identity columns, and the shell-only edges lie in their span). ValueError on Bloch faces (P^H A P free
        numbering: not built)."""
        import scipy.sparse
        system = self.driven_system(omega)
        if system.prolongation is not None:
            raise ValueError('the nedelec_krylov linear solver does not support periodic (Bloch) faces; use a '
                             'sparse_direct linear solver')
        if self._hierarchy is None:
            self._hierarchy = nedelec_degree_prolongation(self.dofs)
            self._gradients = nedelec_gradient_matrix(self.dofs)
            window_dofs = np.ones(self.dofs.n_dofs, dtype=bool)
            if self.pml.active:
                window_dofs[:] = False
                window_dofs[self.dofs.element_dofs[self.mesh.window_elements()].ravel()] = True
            self._window_dofs = window_dofs
        free = system.free
        edges = free[(free < 2 * self.mesh.n_edges) & (free % 2 == 0)] // 2
        edges = edges[self._window_dofs[2 * edges]]
        shell = np.flatnonzero(~self._window_dofs[free])   # free positions of the shell-only degree-2 dofs
        prolongation = scipy.sparse.hstack(
            [self._hierarchy[free][:, edges],
             scipy.sparse.csr_matrix((np.ones(shell.size), (shell, np.arange(shell.size))),
                                     shape=(len(free), shell.size))], format='csr')
        border = operator.shape[0] - len(free)
        if border < 0:
            raise ValueError(f'nedelec_krylov: operator of {operator.shape[0]} rows for {len(free)} free dofs')
        potential = self._gradients[free]   # gradient potentials of the hybrid smoother (border rows: 0)
        shift_operator = ((omega / C0) ** 2 * system.mass).tocsr()   # the V-cycle's complex shift j b k0^2 M
        if border:
            prolongation = scipy.sparse.block_diag(
                [prolongation, scipy.sparse.identity(border, dtype=prolongation.dtype)], format='csr')
            potential = scipy.sparse.vstack([potential, scipy.sparse.csr_matrix((border, potential.shape[1]))],
                                            format='csr')
            shift_operator = scipy.sparse.block_diag(
                [shift_operator, scipy.sparse.csr_matrix((border, border))], format='csr')
        return self.linear_solver.prepare(operator, row_scale, prolongation, symmetric, potential=potential,
                                          shift_operator=shift_operator)

    @property
    def resonance_omega(self) -> complex:
        """Complex omega [rad/s] of the selected resonance."""
        return complex(self.eigen_solve.resonances[self.selected_resonance - 1].omega)

    def fields_at(self, points) -> dict:
        """{'e': (p, 3), 'h': (p, 3)} complex fields of the shown field at points (p, 3) [m] (NaN outside the mesh): E
        from the coefficients, H = j curl E / (omega mu0 mu) at its omega (unstretched: window)."""
        return self.fields_located(*self.locate(points))

    def fields_located(self, elements, reference) -> dict:
        """fields_at of points already located (PointLocator3D.locate: elements (p,), reference (p, 3)); read-only
        arrays, kept per located array pair until the next select_resonance (renderers read one plane per component)."""
        if self.coefficients is None:
            raise RuntimeError('FEMPhysics3D: fields before select_resonance or a driven solve')
        key = (id(elements), id(reference))
        cached = self._field_cache.get(key)
        if cached is not None and cached[0] is elements and cached[1] is reference:
            return cached[2]
        e_field, curl = evaluate_nedelec_3d(self.dofs, self.coefficients, elements, reference)
        element_inverse_mu = np.where(elements >= 0, self._inverse_mu[np.maximum(elements, 0)], np.nan)
        if self._field_wave_vector is not None:   # envelope A: E = A e^{-j k.x}, curl E = (curl A - j k x A) e^{-j k.x}
            phase = envelope_points_phase(self._points_of(elements, reference), self._field_wave_vector)
            curl = (curl - 1j * np.cross(self._field_wave_vector, e_field)) * phase[:, None]
            e_field = e_field * phase[:, None]
        h_field = 1j * curl * element_inverse_mu[:, None] / (self._field_omega * MU0)
        e_field.flags.writeable = False
        h_field.flags.writeable = False
        fields = {'e': e_field, 'h': h_field}
        # only read-only located arrays (TetrahedronDomain.locate) can be keyed by identity: a writable pair may be
        # refilled in place by the caller
        if not (elements.flags.writeable or reference.flags.writeable) and len(elements) <= FIELD_CACHE_POINTS:
            if self._field_cache_points + len(elements) > FIELD_CACHE_POINTS:
                self._field_cache.clear()
                self._field_cache_points = 0
            self._field_cache[key] = (elements, reference, fields)   # holds the arrays: their ids stay unique
            self._field_cache_points += len(elements)
        return fields

    def _points_of(self, elements, reference) -> np.ndarray:
        """(p, 3) physical points of located points (affine reference coordinates of PointLocator3D, also on curved
        elements: fem.sampling3d.evaluate_nedelec_3d); NaN rows where the element is -1."""
        points = np.full((len(elements), 3), np.nan)
        found = np.flatnonzero(np.asarray(elements) >= 0)
        if found.size:
            geometry = tetrahedron_geometry(self.mesh, np.asarray(elements)[found])
            points[found] = geometry.origin + np.einsum('pcd,pd->pc', geometry.jacobian,
                                                        np.asarray(reference, dtype=np.float64)[found])
        return points

    def work_counters(self) -> dict:
        """Assemblies and their host seconds, driven solves (+ the eigen / linear solver's counters when private)."""
        counters = dict(self._counters)
        if self._owns_eigen_solver:
            counters.update(self.eigen_solver.work_counters())
        if self._owns_linear_solver:
            counters.update({f'linear_{name}': value for name, value in self.linear_solver.work_counters().items()})
        return counters

    @property
    def n_unknowns(self) -> int:
        """Free Nedelec dofs of the last assembly (assembles when needed)."""
        return int(len(self._refresh_system().free))
