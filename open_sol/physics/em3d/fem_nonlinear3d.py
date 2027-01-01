"""Undepleted harmonic generation of the driven tetrahedral Nedelec solve (em_fdfd_3d on tetrahedra, frequency_domain,
features chi2_medium / chi3_medium / harmonic_generation): bulk chi(2) / chi(3) media, the nonlinear polarisation of a
pump column at n omega as a volume source, and the generated-harmonic solve beside every pump frequency (3D
counterpart of the 2D nlfd undepleted SHG / THG path)."""
# Convention (nlfd.tensors header, exp(+j omega t)): P_k(n omega) = eps0 2^(1-n) chi(n)_{k j1..jn} E_j1 .. E_jn of the
# one ordered source tuple (omega, .., omega): SHG P(2w) = eps0 (1/2) chi2 : E E = eps0 d E^2, THG P(3w) = eps0 (1/4)
# chi3 E^3 (times the medium's 'THG' process scale: the chi3_medium thg_scale). chi is symmetrised over its source
# indices (as nlfd.tensors.symmetrize_sources, inlined here; the coupled solve fem_mixing3d uses the nlfd mixing table
# and iteration loops). Its current in the FDTD sign of the driven core
# (fem_driven3d DrivenSource3D: J_F = -J_std, J_std = j n omega P):
#   g_i = int W_i . J_F dV = -j n omega int W_i . P dV,
# so the core's source power 1/2 Re(e^T conj(g)) is the power the polarisation delivers to the harmonic field (=
# outgoing port powers + absorbed power: the identity the self-tests check). Undepleted: the pump is not reduced and
# sees no back-action (no SPM / XPM); chi2 media give no cascaded THG. Depletion, Kerr, SFG / DFG: fem_mixing3d.
# Quadrature (MediumChunk3D, shared with fem_mixing3d): the fields at the points of a rule exact for W . P on straight
# elements, degree (n + 1) p (n = medium order, p = Nedelec degree; capped at TETRAHEDRON_MAX_DEGREE: THG of degree-2
# elements is exact only to degree 8 < 9), +2 on curved elements (P2 map, capped likewise); every process of one medium
# uses the same points (the discrete power identities of fem_mixing3d need it). Per chunk: E = J^-T (a W^) by one GEMM
# over the reference basis, P by one GEMM of the source products with the tensor, J^-1 P weighted back through the
# reference basis by one GEMM; PEC elements drop out (their dofs are pinned).
import itertools
import math

import numpy as np

from ...core.constants import C0, EPS0
from ...fem.curved3d import p2_geometry
from ...fem.elements3d import nedelec_basis_3d, tetrahedron_geometry
from ...fem.fixed_pattern import scatter_add
from ...fem.quadrature3d import TETRAHEDRON_MAX_DEGREE, tetrahedron_rule
from ..em.wavelength_rerun import PerSolveRecords
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .fem_driven3d import DrivenSource3D

HARMONIC_ORDERS = (2, 3)            # SHG (chi2 media), THG (chi3 media)
CURVED_EXTRA_DEGREE = 2             # rule degree added on curved (P2) elements
POLARIZATION_CHUNK_ELEMENTS = 4_096   # elements per quadrature chunk: (m, q, 3^n) complex temporaries ~80 MB (THG)
ENVELOPE_RTOL = 1e-12               # the harmonic solve's wave vector vs n k of the pump (envelope_moments)
HARMONIC_PROCESSES = {2: 'SHG', 3: 'THG'}   # nlfd.mixing process name of each harmonic (NonlinearMedium3D scales)


def _symmetrized(tensor) -> np.ndarray:
    """Mean over the permutations of the source indices (all but the first)."""
    permutations = list(itertools.permutations(range(1, tensor.ndim)))
    return sum(np.transpose(tensor, (0, *permutation)) for permutation in permutations) / len(permutations)


def nonlinear_boundary_issue(face_types, bloch_k):
    """Why a nonlinear solve (harmonic_generation, nonlinear_mixing) refuses these boundaries, None when it does not:
    face_types {face: type} (FACES_3D), bloch_k {axis: k [rad/m]} of the periodic axes. A mirror face cuts the model in
    half (the harmonic's mirror parity is the product of the source parities times (-1)^(number of mirror-normal
    indices of the tensor component), not the face setting; a half model at 1 W is 2 W in the full structure) and a
    Bloch k != 0 needs n k at the harmonic (the channels would solve with the pump's phase): neither is built."""
    mirrors = sorted(face for face, kind in face_types.items() if kind in MIRROR_TYPES_3D)
    if mirrors:
        return (f"mirror faces {', '.join(mirrors)} ({' / '.join(MIRROR_TYPES_3D)}): the nonlinear polarisation has "
                'its own mirror parity per tensor component and the half model halves the pump power; model the full '
                'structure (pec / pmc walls or cpml)')
    phased = sorted(axis for axis, k in bloch_k.items() if float(k) != 0.0)
    if phased:
        return (f"Bloch k != 0 on the periodic axes {', '.join(phased)}: the generated channels need the combined "
                'Bloch phase (n k for a harmonic), which the solve does not build; set bloch_k to 0')
    return None


def boundary_config_issue(boundary_config):
    """nonlinear_boundary_issue of a boundaries3d.BoundaryConfig3D."""
    faces = {face: getattr(boundary_config, face) for face in boundary_config.ghost_faces}
    bloch = {axis: k for axis, k in zip(AXES, boundary_config.bloch_k) if boundary_config.periodic(axis)}
    return nonlinear_boundary_issue(faces, bloch)


class NonlinearMedium3D:
    """Bulk chi(order) medium (module header): `tensor` (3,)*(order + 1) [m/V or m^2/V^2] in model axes (symmetrised
    over its source indices here), on the elements of a bool mask (n_elements,), times an optional per-element real
    factor (poling sign, n0^2 scale; None = 1); process_scales ((nlfd.mixing process name, real factor), ...)
    multiply that process's terms only (('THG', thg_scale) of a chi3_medium: the Kerr terms keep the tensor)."""

    def __init__(self, label, order, tensor, elements, factor=None, process_scales=()):
        if order not in HARMONIC_ORDERS:
            raise ValueError(f"nonlinear medium '{label}': order must be 2 (chi2) or 3 (chi3), got {order!r}")
        tensor = np.asarray(tensor)
        if tensor.shape != (3,) * (order + 1) or not np.all(np.isfinite(tensor)):
            raise ValueError(f"nonlinear medium '{label}': a chi{order} tensor needs a finite shape "
                             f'{(3,) * (order + 1)}, got {tensor.shape}')
        self.label = str(label)
        self.order = int(order)
        self.tensor = _symmetrized(np.asarray(tensor, dtype=np.complex128))
        self.elements = np.asarray(elements, dtype=bool)
        if not self.elements.any():
            raise ValueError(f"nonlinear medium '{label}': no elements selected")
        self.process_scales = tuple((str(process), float(scale)) for process, scale in process_scales)
        if not all(math.isfinite(scale) for _, scale in self.process_scales):
            raise ValueError(f"nonlinear medium '{label}': process scales must be finite, got {self.process_scales}")
        if factor is None:
            self.factor = None
        else:
            factor = np.asarray(factor, dtype=np.float64)
            factor = np.broadcast_to(factor, self.elements.shape) if factor.ndim == 0 else factor
            if factor.shape != self.elements.shape or not np.all(np.isfinite(factor)):
                raise ValueError(f"nonlinear medium '{label}': the per-element factor must be finite with shape "
                                 f'{self.elements.shape}, got {factor.shape}')
            self.factor = np.ascontiguousarray(factor)


class HarmonicGeneration3D(PerSolveRecords):
    """The generated-harmonic solve of one pump column (module header): harmonic 2 (SHG, chi2 media) or 3 (THG, chi3
    media), pump = the driven column label (None: column 0, the sources or the first excitation), show = the renderer
    shows the generated field after every frequency. records: pump omega [rad/s] -> generated record
    (FEMResonancePhysics3D.solve_harmonic)."""
    record_names = ('records',)

    def __init__(self, label, harmonic, pump=None, show=False):
        if harmonic not in HARMONIC_ORDERS:
            raise ValueError(f"harmonic generation '{label}': harmonic must be 2 or 3, got {harmonic!r}")
        if pump is not None and (not isinstance(pump, str) or not pump):
            raise ValueError(f"harmonic generation '{label}': pump must be a column label or None, got {pump!r}")
        self.label = str(label)
        self.harmonic = int(harmonic)
        self.pump = pump
        self.show = bool(show)
        self.twins = None    # [DrivenBoundaryTerm3D] of the harmonic solves (made at the first one)
        self.records = {}

    def clear(self):
        super().clear()
        self.twins = None   # new ones: their wave ports rank their modes again


def polarization_rule_degree(order, harmonic, curved) -> int:
    """Rule degree of int W . P for Nedelec degree `order` (module header "Quadrature")."""
    degree = (harmonic + 1) * int(order) + (CURVED_EXTRA_DEGREE if curved else 0)
    return min(degree, TETRAHEDRON_MAX_DEGREE)


class MediumChunk3D:
    """One chunk of a medium's quadrature (module header "Quadrature"): elements (m,) int, curved flag, the reference
    basis (n_local, q 3), J^-1 per element (m, 3, 3) or per point (m, q, 3, 3) (curved), weights (m, q) = |det J| x
    rule weight x the medium's per-element factor."""

    def __init__(self, elements, curved, basis, n_points, inverse, weights):
        self.elements, self.curved, self.basis, self.n_points = elements, curved, basis, n_points
        self.inverse, self.weights = inverse, weights

    def field(self, dofs, coefficients) -> np.ndarray:
        """(m, q, 3) complex128 physical field of full-numbering Nedelec coefficients (n_dofs,) at the points."""
        local = coefficients[dofs.element_dofs[self.elements]]                       # (m, n)
        field = (local @ self.basis).reshape(len(self.elements), self.n_points, 3)  # reference components a W^
        if self.curved:
            return np.einsum('mqji,mqj->mqi', self.inverse, field)                  # J^-T per point
        return np.einsum('mji,mqj->mqi', self.inverse, field)

    def add_moments(self, moments, dofs, polarization, scale) -> None:
        """moments (n_dofs,) += scale int W_i . P dV of a polarisation (m, q, 3) at the points (W_i . P = W^_i . J^-1 P,
        weighted, one GEMM through the reference basis, scattered)."""
        if self.curved:
            pulled = np.einsum('mqji,mqi->mqj', self.inverse, polarization)
        else:
            pulled = np.einsum('mji,mqi->mqj', self.inverse, polarization)
        pulled *= (scale * self.weights)[:, :, None]
        scatter_add(moments, dofs.element_dofs[self.elements], pulled.reshape(len(self.elements), -1) @ self.basis.T)


def medium_elements(fem, medium, pec=None) -> np.ndarray:
    """int64 elements of a NonlinearMedium3D outside perfect conductors (pec: bool per element, None: the fem's);
    ValueError when its mask does not match the mesh."""
    n_elements = fem.mesh.n_elements
    if medium.elements.shape != (n_elements,):
        raise ValueError(f"nonlinear medium '{medium.label}': mask {medium.elements.shape} does not match the "
                         f'{n_elements} elements')
    pec = fem.pec_elements() if pec is None else pec
    return np.flatnonzero(medium.elements & ~pec)


def medium_chunks(fem, medium, elements):
    """MediumChunk3D of a medium's `elements` (medium_elements) in chunks of POLARIZATION_CHUNK_ELEMENTS, straight
    then curved, on the rule of degree polarization_rule_degree(p, medium.order, curved)."""
    dofs, mesh = fem.dofs, fem.mesh
    curved_all = mesh.curved_elements()
    for curved in (False, True):
        part = elements[curved_all[elements] == curved]
        if part.size == 0:
            continue
        rule = tetrahedron_rule(polarization_rule_degree(dofs.order, medium.order, curved))
        reference, _ = nedelec_basis_3d(dofs.order, rule.points)        # (q, n, 3)
        n_points, n_local = reference.shape[0], reference.shape[1]
        basis = np.ascontiguousarray(reference.transpose(1, 0, 2).reshape(n_local, -1))   # (n, q 3)
        for start in range(0, part.size, POLARIZATION_CHUNK_ELEMENTS):
            chunk = part[start:start + POLARIZATION_CHUNK_ELEMENTS]
            if curved:
                _, _, determinant, inverse = p2_geometry(mesh, chunk, rule.points)   # per point (m, q, ...)
                weights = np.abs(determinant) * rule.weights[None, :]
            else:
                geometry = tetrahedron_geometry(mesh, chunk)
                inverse = geometry.inverse
                weights = np.abs(geometry.determinant)[:, None] * rule.weights[None, :]
            if medium.factor is not None:
                weights = weights * medium.factor[chunk][:, None]
            yield MediumChunk3D(chunk, curved, basis, n_points, inverse, weights)


def _contracted(tensor, field, harmonic) -> np.ndarray:
    """(m, q, 3) chi : E..E (no prefactor) of fields (m, q, 3): the source products (m q, 3^n) @ chi (3^n, 3)."""
    count = field.shape[0] * field.shape[1]
    flat = field.reshape(count, 3)
    products = flat[:, :, None] * flat[:, None, :]                       # (m q, 3, 3)
    if harmonic == 3:
        products = products[:, :, :, None] * flat[:, None, None, :]      # (m q, 3, 3, 3)
    matrix = tensor.reshape(3, -1).T                                    # (3^n, 3): row (j1..jn), column k
    return (products.reshape(count, -1) @ matrix).reshape(field.shape)


def polarization_moments(fem, coefficients, media, harmonic) -> np.ndarray:
    """(n_dofs,) complex128 int W_i . P dV [C m] of the harmonic polarisation (module header) of the pump field with
    full-numbering Nedelec coefficients (n_dofs,) (the envelope A under a beam envelope) over every medium (times its
    SHG / THG process scale); PEC elements excluded. ValueError when no medium has a non-PEC element."""
    dofs = fem.dofs
    coefficients = np.asarray(coefficients, dtype=np.complex128)
    pec = fem.pec_elements()
    moments = np.zeros(dofs.n_dofs, dtype=np.complex128)
    active = 0
    for medium in media:
        if medium.order != harmonic:
            raise ValueError(f"nonlinear medium '{medium.label}' is chi{medium.order}; harmonic {harmonic} needs "
                             f'chi{harmonic} media')
        elements = medium_elements(fem, medium, pec)
        active += elements.size
        scale = EPS0 * 2.0 ** (1 - harmonic) * dict(medium.process_scales).get(HARMONIC_PROCESSES[harmonic], 1.0)
        for chunk in medium_chunks(fem, medium, elements):
            polarization = _contracted(medium.tensor, chunk.field(dofs, coefficients), harmonic)   # without eps0 ..
            chunk.add_moments(moments, dofs, polarization, scale)
    if active == 0:
        raise ValueError(f'harmonic {harmonic}: no chi{harmonic} medium element outside perfect conductors')
    return moments


class NonlinearPolarizationSource3D(DrivenSource3D):
    """The harmonic polarisation of a pump solution as a driven volume source at omega_h = harmonic x omega_pump
    (module header): moments -j omega_h int W . P; wave_vector = the harmonic solve's envelope n k (None: full
    field)."""

    def __init__(self, label, media, harmonic, pump_coefficients, omega_harmonic, wave_vector=None):
        super().__init__()
        self.label = str(label)
        self.media = list(media)
        self.harmonic = int(harmonic)
        self.pump_coefficients = pump_coefficients
        self.omega_harmonic = float(omega_harmonic)
        if not (math.isfinite(self.omega_harmonic) and self.omega_harmonic > 0.0):
            raise ValueError(f"harmonic source '{label}': omega must be finite and > 0, got {omega_harmonic!r}")
        self.wave_vector = None if wave_vector is None else np.asarray(wave_vector, dtype=np.float64).reshape(3)

    def current_moments(self, fem) -> np.ndarray:
        if self.wave_vector is not None:
            raise ValueError(f"harmonic source '{self.label}': its pump is a beam envelope, so it drives only an "
                             'envelope solve with n k')
        return self._moments(fem)

    def _moments(self, fem) -> np.ndarray:
        return -1j * self.omega_harmonic * polarization_moments(fem, self.pump_coefficients, self.media,
                                                                self.harmonic)

    def envelope_moments(self, fem, wave_vector) -> np.ndarray:
        """The polarisation of the pump envelope itself (module header "Beam envelope"): exact for the envelope wave
        vector n k of the pump; ValueError for any other."""
        wave_vector = np.asarray(wave_vector, dtype=np.float64).reshape(3)
        if self.wave_vector is None or not np.allclose(wave_vector, self.wave_vector, rtol=ENVELOPE_RTOL,
                                                       atol=ENVELOPE_RTOL * float(np.abs(self.wave_vector).max())):
            raise ValueError(f"harmonic source '{self.label}': the envelope solve's wave vector {wave_vector.tolist()} "
                             f'is not {self.harmonic} x the pump envelope\'s')
        if self._cached is None or self._cached[0] is not fem.dofs:
            moments = self._moments(fem)
            if not np.all(np.isfinite(moments)):
                raise ValueError(f"harmonic source '{self.label}': non-finite polarisation moments")
            moments.flags.writeable = False
            self._cached = (fem.dofs, moments)
        return self._cached[1]


def harmonic_wavelength(omega_pump, harmonic) -> float:
    """Vacuum wavelength [m] of harmonic x omega_pump [rad/s]."""
    return 2.0 * math.pi * C0 / (harmonic * float(omega_pump))
