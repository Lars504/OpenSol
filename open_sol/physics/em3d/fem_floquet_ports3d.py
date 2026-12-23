"""FloquetPort3D: periodic (Floquet) ports of the driven tetrahedral Nedelec solve (em_fdfd_3d on tetrahedra,
frequency_domain) on a z face of a cell periodic in x and y: the plane-wave harmonics (diffraction orders) of the
port medium as port modes, their low-rank boundary operator, s / p plane-wave excitations at an incidence angle (the
Bloch wave vector set per frequency), outgoing power waves, and the amplitude and direction of every order (gratings,
metasurfaces); FloquetOrders and the grating-equation helpers."""
# Cell: x and y faces periodic (Bloch: F(x + L) = F(x) e^{-j k L}, fem3d header; L = the node extent), the port on the
# outer z_lo / z_hi face of type pmc (natural: the port condition replaces it), in a homogeneous, isotropic, lossless
# medium (eps_r, mu_r of the owner elements of the port triangles: one value; a loss up to SMALL_LOSS warns, differing
# or anisotropic media and a larger loss are refused (fem.model_check: overridden, the port waves are those of the real
# parts of the medium covering the largest area), metal always). xi = -n is the
# inward normal (z_lo: +z, z_hi: -z), the incident wave travels along xi, outgoing waves along n.
# Harmonics (orders (m, n)): k_t = (kx0 + 2 pi m / Lx, ky0 + 2 pi n / Ly) with (kx0, ky0) the Bloch wave vector of the
# periodic axes, k = k0 sqrt(eps_r mu_r), kz = sqrt(k^2 - |k_t|^2) (Re >= 0, Im <= 0: propagating for k^2 > |k_t|^2,
# else decaying away from the port). Transverse shapes psi = e exp(-j k_t . r) (x, y from the model origin) with the
# unit vectors s = z x k_t^ and p = k_t^ (k_t^ = k_t / |k_t|, or (cos azimuth, sin azimuth) of the incidence for k_t = 0:
# s perpendicular to the plane of incidence, the transverse E of p in it); both directions share them, and a wave
# travelling along d = +-z has d x H_t = -Y E_t (signed z: z x H_t = -+ Y E_t) with the admittances
#   Y_s = kz / (omega mu0 mu_r),   Y_p = omega eps0 eps_r / kz   (real for propagating, imaginary for decaying orders).
# Port condition (exp(+j omega t), unconjugated Galerkin as fem_driven_terms3d): on the port n x H_t = sum_h Y_h (2 a_h -
# c_h) psi_h, a_h the incident and c_h = (1 / A) int E_t . conj(psi_h) dS the total field amplitude of harmonic h (A =
# Lx Ly; the psi are orthogonal under the conjugated product over the cell), so the natural term -j omega mu0 int W .
# (n x H) dS gives
#   u_h,i = int W_i . psi_h dS,   B = sum_h (j omega mu0 Y_h / A) u_h conj(u_h)^T,   f = 2 j omega mu0 sum_h Y_h a_h u_h:
# B = U D V^T with V = conj(U) (fem_driven_terms3d "Low-rank terms": not symmetric, the core factors a general LU; on
# the Bloch numbering it borders with P^H U and V^T P). Only the modelled harmonics carry the condition: every other
# tangential field sees the natural (PMC-like) one, so keep the port where the omitted evanescent orders have decayed
# (evanescent_orders more rows / columns of orders beyond the propagating ones, default 1).
# Normalisation: a propagating harmonic of field amplitude c carries 1/2 Re(Y) |c|^2 A [W] through the cell, so the
# power wave is b = c / scale with scale = sqrt(2 / (Re(Y) A)) (|b|^2 = W); a decaying one uses sqrt(2 / (|Y| A)) (b is
# then a field amplitude, carrying no power). An excitation (the (0, 0) order, s or p) drives a = scale_00 (1 W
# incident). Outgoing amplitudes b_h = (c_h - a_h) / scale_h. With a lossless interior the discrete balance is exact:
# Im(e^H (K - k0^2 M) e) = 0, so sum_h |b_h|^2 over the propagating orders of every port = 1 per excitation to
# round-off (Y real: D anti-Hermitian part = the outgoing power; decaying orders: D real, reactive).
# Phases: b refers to the port plane and to x, y from the model origin (a phase convention of psi); efficiencies |b|^2
# do not depend on it. Direction of an outgoing order: polar angle asin(|k_t| / k) from the outward normal n, azimuth
# atan2(ky, kx) of k_t.
# Incidence: an incident port with angles (theta from the inward normal xi, azimuth phi from +x toward +y, in its own
# medium) sets the Bloch wave vector of the periodic axes at every omega (bloch_k: k_t = k0 n sin(theta) (cos phi,
# sin phi), FEMPhysics3D.set_bloch_k re-phases the hi-side dofs before the assembly), so a wavelength sweep keeps the
# angle; without angles the physics' bloch_k settings stay fixed. Every port has two excitations (s, p of its (0, 0)
# order, labels '<label>:s', '<label>:p'), so the S matrix of two ports is the 4 x 4 zero-order polarisation matrix.
# Orders of every column: the port is also a DrivenMonitor3D (record after each solve: the column solutions exist only
# then) keeping b of every harmonic per column and omega (`records`).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0, MU0
from ...core.model_check import model_check_of
from ...fem.mesh3d import plane_slack
from ...fem.nedelec_faces3d import FACE_CHUNK, face_local_dofs, plane_faces, tangential_traces
from .fem_driven_terms3d import SMALL_LOSS, DrivenBoundaryTerm3D, DrivenMonitor3D, surface_medium
from .fem_tensor3d import refuse_tensor_face

PORT_FACE_TYPE = 'pmc'         # boundary type a periodic port face needs (natural: the port condition replaces it)
PORT_FACES = ('z_lo', 'z_hi')
PERIODIC_AXES = ('x', 'y')     # both pairs of faces must be periodic
POLARIZATIONS = ('s', 'p')
RULE_DEGREE = 6                # face rule of the harmonic loads (the largest triangle_face_rule: exp(-j k_t . r))
MEDIUM_RTOL = 1e-9             # port-face eps / mu: one value (and isotropic) within this share
LOSSLESS_RTOL = 1e-12          # |Im| / |Re| of the port medium's eps and mu above which it counts lossy
AREA_RTOL = 1e-9               # port face area vs Lx Ly of the node extent
GRAZING_RTOL = 1e-6            # |kz| / k below which an order grazes the port (Rayleigh anomaly: refused)
NORMAL_RTOL = 1e-12            # |k_t| / k below which an order's plane of incidence is the incidence azimuth
BORDER_WARNING_RANK = 400      # border unknowns (2 per harmonic) above which the port warns (dense border rows)
CHUNK_ENTRIES = 2_000_000      # complex entries of the per-chunk temporaries of the harmonic vectors (~32 MB)
MAX_WARNINGS = 20


def incidence_wave_vector(k, theta, phi) -> tuple:
    """(kx, ky) [rad/m] of a plane wave of wavenumber k [rad/m] in the incidence medium at polar angle theta [deg]
    from the inward normal and azimuth phi [deg] from +x toward +y; ValueError outside 0 <= theta < 90."""
    theta, phi = float(theta), float(phi)
    if not (math.isfinite(theta) and 0.0 <= theta < 90.0 and math.isfinite(phi)):
        raise ValueError(f'incidence angles: theta must lie in [0, 90) deg and phi be finite, got {theta!r}, {phi!r}')
    transverse = float(k) * math.sin(math.radians(theta))
    return transverse * math.cos(math.radians(phi)), transverse * math.sin(math.radians(phi))


def order_range(k, k0t, period, extra) -> tuple:
    """(lo, hi) order indices m of the harmonics k0t + 2 pi m / period [rad/m] reaching |k_t| <= k [rad/m] (0 always
    included), widened by `extra` orders on both sides."""
    step = 2.0 * math.pi / float(period)
    lo = math.ceil((-float(k) - float(k0t)) / step)
    hi = math.floor((float(k) - float(k0t)) / step)
    return min(lo, 0) - int(extra), max(hi, 0) + int(extra)


@dataclass(frozen=True, eq=False)
class FloquetOrders:
    """Harmonics of one port at one omega (module header): m, n (h,) int64 order indices, kx, ky (h,) [rad/m], kz (h,)
    complex [rad/m], propagating (h,) bool, vectors (h, 2, 2) transverse unit vectors [pol s / p, (x, y)], admittance
    (h, 2) complex [S] (Y_s, Y_p), scale (h, 2) field amplitude of a unit power wave [V/m], k [rad/m], eps_r, mu_r, area
    A [m^2], zero (index of the (0, 0) order)."""
    m: np.ndarray
    n: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    kz: np.ndarray
    propagating: np.ndarray
    vectors: np.ndarray
    admittance: np.ndarray
    scale: np.ndarray
    k: float
    eps_r: float
    mu_r: float
    area: float
    zero: int

    def __len__(self) -> int:
        return int(self.m.size)

    def directions(self) -> tuple:
        """(theta, phi) [deg] (h,) of the outgoing orders: polar angle from the port's outward normal, azimuth of k_t
        (NaN for decaying orders)."""
        transverse = np.hypot(self.kx, self.ky)
        theta = np.degrees(np.arcsin(np.clip(transverse / self.k, 0.0, 1.0)))
        phi = np.degrees(np.arctan2(self.ky, self.kx))
        return np.where(self.propagating, theta, np.nan), np.where(self.propagating, phi, np.nan)

    def index(self, m, n) -> int:
        """Row of order (m, n); -1 when the set lacks it."""
        rows = np.flatnonzero((self.m == int(m)) & (self.n == int(n)))
        return int(rows[0]) if rows.size else -1


def floquet_orders(omega, eps_r, mu_r, bloch_k, periods, area, azimuth=0.0, extra=1) -> FloquetOrders:
    """FloquetOrders at omega [rad/s] in a medium eps_r, mu_r (real, > 0) for the Bloch wave vector bloch_k = (kx0, ky0)
    [rad/m] of a cell of periods (Lx, Ly) [m] and port area [m^2]: every order of the rectangle reaching |k_t| <= k on
    each axis widened by `extra` orders (order_range), azimuth [deg] the plane of incidence of k_t = 0 orders;
    ValueError for a grazing order (|kz| < GRAZING_RTOL k: a Rayleigh anomaly, shift the wavelength)."""
    omega, eps_r, mu_r = float(omega), float(eps_r), float(mu_r)
    k = omega / C0 * math.sqrt(eps_r * mu_r)
    kx0, ky0 = (float(value) for value in bloch_k)
    lx, ly = (float(value) for value in periods)
    m_lo, m_hi = order_range(k, kx0, lx, extra)
    n_lo, n_hi = order_range(k, ky0, ly, extra)
    m, n = (grid.ravel().astype(np.int64) for grid in np.meshgrid(np.arange(m_lo, m_hi + 1),
                                                                   np.arange(n_lo, n_hi + 1), indexing='ij'))
    kx = kx0 + 2.0 * math.pi * m / lx
    ky = ky0 + 2.0 * math.pi * n / ly
    transverse = np.hypot(kx, ky)
    squared = k ** 2 - transverse ** 2
    kz = np.where(squared >= 0.0, np.sqrt(np.abs(squared)) + 0j, -1j * np.sqrt(np.abs(squared)))
    grazing = np.abs(kz) < GRAZING_RTOL * k
    if grazing.any():
        orders = ', '.join(f'({a}, {b})' for a, b in zip(m[grazing], n[grazing]))
        raise ValueError(f'periodic port: order(s) {orders} graze the port plane at {omega / (2.0 * math.pi):.9g} Hz '
                         f'(|k_t| = k within {GRAZING_RTOL:g}: a Rayleigh anomaly, where the order admittance is 0 or '
                         'infinite); shift the wavelength or the angle slightly')
    propagating = squared > 0.0
    along = np.empty((m.size, 2))
    along[:] = (math.cos(math.radians(azimuth)), math.sin(math.radians(azimuth)))
    oblique = transverse > NORMAL_RTOL * k
    along[oblique] = np.stack([kx[oblique], ky[oblique]], axis=1) / transverse[oblique, None]
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)          # z x k_t^
    vectors = np.stack([across, along], axis=1)                      # (h, pol, xy)
    admittance = np.stack([kz / (omega * MU0 * mu_r), omega * EPS0 * eps_r / kz], axis=1)
    magnitude = np.where(propagating[:, None], np.abs(admittance.real), np.abs(admittance))
    scale = np.sqrt(2.0 / (magnitude * float(area)))
    zero = int(np.flatnonzero((m == 0) & (n == 0))[0])
    return FloquetOrders(m=m, n=n, kx=kx, ky=ky, kz=kz, propagating=propagating, vectors=vectors,
                         admittance=admittance, scale=scale, k=k, eps_r=eps_r, mu_r=mu_r, area=float(area), zero=zero)


@dataclass(frozen=True, eq=False)
class OrderRecord:
    """Orders of every column of one driven solve (FloquetPort3D.record): the FloquetOrders, column labels (n_c,)
    (the DrivenSolve3D's) and amplitudes (n_c, h, 2) complex outgoing power waves b [W^0.5] per column, order and
    polarisation (s, p; decaying orders: field amplitudes, module header)."""
    orders: FloquetOrders
    labels: tuple
    amplitudes: np.ndarray


def order_tag(m, n) -> str:
    """Identifier-safe name of order (m, n): 'x<m>_y<n>' with a leading 'n' for a negative index ('xn1_y0' = (-1, 0))."""
    def part(value):
        return f'n{-int(value)}' if int(value) < 0 else str(int(value))
    return f'x{part(m)}_y{part(n)}'


class FloquetPort3D(DrivenBoundaryTerm3D, DrivenMonitor3D):
    """Periodic port (module header) on 'z_lo' / 'z_hi' (boundary type pmc, x / y faces periodic): incident True with
    angles (theta, phi) [deg] sets the Bloch wave vector per frequency from its own medium (incident True with angles
    None: the physics' bloch_k settings, frequency independent); evanescent_orders extra order rows / columns beyond the
    propagating ones; jones (a_s, a_p) an incidence the results combine from the s / p columns (jones_amplitudes). Two excitations (s, p of the (0, 0) order); `records` {omega: OrderRecord} of every recorded
    solve (record(fem, solve): the model path's driven monitor hook; scripts call it after solve_driven)."""

    symmetric = False   # B = U D conj(U)^T

    def __init__(self, label, face, incident=False, angles=None, evanescent_orders=1, jones=None):
        if face not in PORT_FACES:
            raise ValueError(f"periodic port '{label}': face must be one of {PORT_FACES}, got {face!r}")
        if angles is not None and not incident:
            raise ValueError(f"periodic port '{label}': incidence angles need incident=True")
        if isinstance(evanescent_orders, bool) or not isinstance(evanescent_orders, (int, np.integer)) \
                or evanescent_orders < 0:
            raise ValueError(f"periodic port '{label}': evanescent_orders must be an integer >= 0, got "
                             f'{evanescent_orders!r}')
        self.label = str(label)
        self.face = face
        self.incident = bool(incident)
        self.angles = None
        if angles is not None:
            theta, phi = (float(value) for value in angles)
            incidence_wave_vector(1.0, theta, phi)   # ValueError outside the range
            self.angles = (theta, phi)
        self.evanescent_orders = int(evanescent_orders)
        self.jones = None if jones is None else tuple(complex(value) for value in jones)   # (a_s, a_p): results only
        self.faces = None             # nedelec_faces3d.FaceSet of the port face (first prepare; the mesh is fixed)
        self.port_dofs = None         # sorted int64 3D dofs of the port face
        self._local_rows = None       # int64 (k, n_local): position of each face-local dof in port_dofs
        self._geometry = None         # (rule points x, y (k, q) each, weighted traces (k, q, n_local, 2))
        self._periods = None          # (Lx, Ly) [m] node extent (the Bloch period)
        self._area = None             # [m^2]
        self._state = None            # (omega, FloquetOrders, U local (p, 2h), (U CSC, D, V CSC))
        self.records = {}             # omega -> OrderRecord
        self.warnings = []
        self._pending_warnings = []
        self._loss_reported = False   # the lossy-medium warning is given once, not per frequency

    @property
    def n_excitations(self) -> int:
        return 2

    def excitation_labels(self) -> tuple:
        return tuple(f'{self.label}:{polarization}' for polarization in POLARIZATIONS)

    def _warn(self, text) -> None:
        if text in self.warnings:
            return
        self.warnings.append(text)
        del self.warnings[:-MAX_WARNINGS]
        self._pending_warnings.append(text)

    def take_warnings(self) -> list:
        pending, self._pending_warnings = self._pending_warnings, []
        return pending

    # ---- geometry (once per mesh) ----
    def _build(self, fem):
        mesh, config = fem.mesh, fem.boundary_config
        kind = getattr(config, self.face)
        if kind != PORT_FACE_TYPE:
            raise ValueError(f"periodic port '{self.label}' on {self.face}: the face is {kind}; a periodic port face "
                             f'must be {PORT_FACE_TYPE} (the port condition replaces that natural one)')
        for axis in PERIODIC_AXES:
            if not config.periodic(axis):
                raise ValueError(f"periodic port '{self.label}': the {axis} faces are "
                                 f"{getattr(config, f'{axis}_lo')} / {getattr(config, f'{axis}_hi')}; a periodic port "
                                 'needs periodic x and y faces (one unit cell of the lattice)')
        bounds, window = mesh.bounds, mesh.window
        slack = plane_slack(bounds)
        offset = 2 if self.face == 'z_lo' else 5
        if abs(window[offset] - bounds[offset]) > slack:
            raise ValueError(f"periodic port '{self.label}': the mesh extends beyond the window at {self.face} (a PML "
                             'shell); a port face needs the mesh to end on it')
        faces = plane_faces(mesh, 2, float(bounds[offset]))
        if faces.curved is not None and faces.curved.any():
            raise ValueError(f"periodic port '{self.label}': {int(faces.curved.sum())} port faces are curved; a port "
                             'face must be flat')
        periods = (float(bounds[3] - bounds[0]), float(bounds[4] - bounds[1]))
        area = float(faces.areas.sum())
        if abs(area / (periods[0] * periods[1]) - 1.0) > AREA_RTOL:
            raise ValueError(f"periodic port '{self.label}': the port faces cover {area:.6g} of the {periods[0]:.6g} x "
                             f'{periods[1]:.6g} m^2 cell')
        local = face_local_dofs(faces, fem.dofs)
        port_dofs, inverse = np.unique(local, return_inverse=True)
        points, weights = faces.rule_points(RULE_DEGREE)
        traces = tangential_traces(faces, fem.dofs.order, RULE_DEGREE)[..., :2]    # z faces: (x, y) components
        self.faces, self.port_dofs = faces, port_dofs
        self._local_rows = inverse.reshape(local.shape).astype(np.int64)
        self._geometry = (np.ascontiguousarray(points[..., 0]), np.ascontiguousarray(points[..., 1]),
                          traces * weights[:, :, None, None])
        self._periods, self._area = periods, area

    def _medium(self, fem, omega) -> tuple:
        """(eps_r, mu_r) real of the port medium at omega; ValueError for a PEC or eps_r / mu_r <= 0; differing or
        anisotropic media and a loss above SMALL_LOSS through fem.model_check (below it one warning)."""
        check = model_check_of(fem)
        eps, inverse_mu, pec = fem.element_materials(omega)
        owners = self.faces.elements
        if np.asarray(pec, dtype=bool)[owners].any():
            raise ValueError(f"periodic port '{self.label}': a perfect conductor touches the port face; the port needs "
                             'a homogeneous dielectric medium there (add a layer of it in front of the structure)')
        value, mu, problem = surface_medium(np.asarray(eps)[owners], np.asarray(inverse_mu)[owners], self.faces.areas,
                                            MEDIUM_RTOL)
        if problem:
            check.refuse(f"periodic port '{self.label}': the port face does not lie in one homogeneous isotropic "
                         f'medium ({problem}); add a uniform layer between the structure and the port',
                         f'the port waves are those of a uniform medium with eps_r {value:.6g}: where the face differs '
                         'the port reflects part of every order, so amplitudes, efficiencies and the incidence angle '
                         'are unreliable', key=('periodic port medium', self.label))
        refuse_tensor_face(check, fem, np.asarray(owners, dtype=np.int64), omega, f"periodic port '{self.label}'",
                           key=('periodic port tensor permittivity', self.label))
        if not (value.real > 0.0 and mu.real > 0.0):
            raise ValueError(f"periodic port '{self.label}': the port medium (eps_r {value:.6g}, mu_r {mu:.6g}) needs "
                             'positive eps_r and mu_r (diffraction orders need a real wavenumber)')
        loss = max(abs(value.imag) / value.real, abs(mu.imag) / mu.real)
        if loss > SMALL_LOSS:
            check.refuse(f"periodic port '{self.label}': the port medium (eps_r {value:.6g}, mu_r {mu:.6g}) must be "
                         f'lossless (|Im| / Re up to {SMALL_LOSS:g} is accepted): diffraction orders need a real '
                         'wavenumber',
                         'the port waves use the real parts: order amplitudes and phases are off by about the loss '
                         'ratio |Im| / Re, and the absorption between the structure and the port counts in the '
                         'reported loss', key=('periodic port loss', self.label))
        elif loss > LOSSLESS_RTOL and not self._loss_reported:
            self._loss_reported = True
            self._warn(f"periodic port '{self.label}': the port medium is slightly lossy (eps_r {value:.6g}, mu_r "
                       f'{mu:.6g}); the port waves use the real parts, so the order amplitudes are off by about the '
                       'loss ratio |Im| / Re, and the absorption between the structure and the port counts in the '
                       'reported loss')
        return value.real, mu.real

    # ---- incidence ----
    def bloch_k(self, fem, omega):
        """Incident port with angles: (kx, ky, 0) [rad/m] of the incidence at omega in this port's medium
        (fem_driven_terms3d: the core sets it before the assembly); else None."""
        if not self.incident or self.angles is None:
            return None
        if self.faces is None:
            self._build(fem)
        eps_r, mu_r = self._medium(fem, omega)
        kx, ky = incidence_wave_vector(float(omega) / C0 * math.sqrt(eps_r * mu_r), *self.angles)
        return kx, ky, 0.0

    @staticmethod
    def _azimuth(fem) -> float:
        """Plane of incidence [deg] of the k_t = 0 orders: the incident port's phi (0 without angles)."""
        for term in fem.boundary_terms:
            if isinstance(term, FloquetPort3D) and term.incident and term.angles is not None:
                return term.angles[1]
        return 0.0

    # ---- per frequency ----
    def prepare(self, fem, omega) -> None:
        """Port face (first call), medium and orders at omega (the Bloch wave vector fem holds), the harmonic vectors
        u_h (dense on the port dofs) and the low-rank operator (module header)."""
        omega = float(omega)
        if self.faces is None:
            self._build(fem)
        eps_r, mu_r = self._medium(fem, omega)
        bloch = tuple(float(value) for value in fem.bloch_k[:2])
        orders = floquet_orders(omega, eps_r, mu_r, bloch, self._periods, self._area, azimuth=self._azimuth(fem),
                                extra=self.evanescent_orders)
        if 2 * len(orders) > BORDER_WARNING_RANK:
            self._warn(f"periodic port '{self.label}': {len(orders)} orders ({2 * len(orders)} border unknowns, each a "
                       'dense row over the port face): lower evanescent_orders or the period / wavelength ratio if the '
                       'factorisation grows large')
        if not orders.propagating[orders.zero]:
            self._warn(f"periodic port '{self.label}': the (0, 0) order decays in the port medium at "
                       f'{omega / (2.0 * math.pi):.6g} Hz (beyond the critical angle): its S entries are field '
                       'amplitudes, not power waves')
        vectors = self._harmonic_vectors(orders)
        self._state = (omega, orders, vectors, self._operator(fem, orders, vectors, omega))

    def _harmonic_vectors(self, orders) -> np.ndarray:
        """(p, 2 h) complex u = int W . psi dS on the port dofs, columns (order, polarisation) order-major: per face
        chunk (CHUNK_ENTRIES bounds its temporaries) the phases exp(-j kx x) exp(-j ky y) at the rule points times the
        weighted traces (one small GEMM per face), dotted with the s / p vectors, then a one-hot gather into the port
        dofs."""
        import scipy.sparse
        x, y, weighted = self._geometry
        count, n_local = self._local_rows.shape
        n_points = x.shape[1]
        harmonics = len(orders)
        result = np.zeros((self.port_dofs.size, 2 * harmonics), dtype=np.complex128)
        unique_x, x_index = np.unique(orders.kx, return_inverse=True)
        unique_y, y_index = np.unique(orders.ky, return_inverse=True)
        chunk = max(1, min(FACE_CHUNK, CHUNK_ENTRIES // (harmonics * max(n_points, 2 * n_local))))
        for start in range(0, count, chunk):
            rows = slice(start, min(start + chunk, count))
            phases = (np.exp(-1j * unique_x[:, None, None] * x[None, rows])[x_index]
                      * np.exp(-1j * unique_y[:, None, None] * y[None, rows])[y_index])     # (h, c, q)
            local = weighted[rows]                                                         # (c, q, l, 2)
            moments = np.matmul(np.ascontiguousarray(phases.transpose(1, 0, 2)),
                                local.reshape(local.shape[0], n_points, 2 * n_local))     # (c, h, l 2)
            moments = moments.reshape(local.shape[0], harmonics, n_local, 2)
            projected = np.einsum('chla,hpa->clhp', moments, orders.vectors)              # (c, l, h, pol)
            chunk_rows = self._local_rows[rows].ravel()
            gather = scipy.sparse.csr_matrix((np.ones(chunk_rows.size), (chunk_rows, np.arange(chunk_rows.size))),
                                             shape=(self.port_dofs.size, chunk_rows.size))
            result += gather @ projected.reshape(chunk_rows.size, 2 * harmonics)
        return result

    def _operator(self, fem, orders, vectors, omega) -> tuple:
        """(U CSC (n_dofs, 2 h), D (2 h,), V = conj(U) CSC) of B = U diag(D) V^T, D = j omega mu0 Y / A (every port
        dof stored: the pattern is fixed per mesh and order count)."""
        import scipy.sparse
        count, columns = vectors.shape
        indptr = np.arange(0, count * columns + 1, count, dtype=np.int64)
        indices = np.tile(self.port_dofs.astype(np.int64), columns)
        values = np.ascontiguousarray(vectors.T.ravel())
        shape = (fem.dofs.n_dofs, columns)
        u = scipy.sparse.csc_matrix((values, indices, indptr), shape=shape)
        v = scipy.sparse.csc_matrix((np.conj(values), indices.copy(), indptr.copy()), shape=shape)
        middle = 1j * omega * MU0 * orders.admittance.reshape(-1) / orders.area
        return u, middle, v

    def _prepared(self, omega) -> tuple:
        if self._state is None or self._state[0] != float(omega):
            raise RuntimeError(f"periodic port '{self.label}': used at omega {omega!r} before prepare(fem, omega)")
        return self._state

    @property
    def orders(self):
        """FloquetOrders of the last prepare (None before)."""
        return None if self._state is None else self._state[1]

    def projections(self, omega, solutions) -> np.ndarray:
        """(h, 2, n_c) complex field amplitudes c = (1 / A) int E_t . conj(psi) dS of every order and polarisation of
        full-numbering solutions (n_dofs,) or (n_dofs, n_c) at the prepared omega."""
        _, orders, vectors, _ = self._prepared(omega)
        local = np.asarray(solutions, dtype=np.complex128)
        local = (local[:, None] if local.ndim == 1 else local)[self.port_dofs]
        return (np.conj(vectors).T @ local).reshape(len(orders), 2, -1) / orders.area

    # ---- DrivenBoundaryTerm3D ----
    def matrix(self, omega):
        return None   # low_rank gives B

    def low_rank(self, omega):
        """(U, D, V) of B = U D V^T (module header): one border unknown per order and polarisation."""
        return self._prepared(omega)[3]

    def load(self, omega, excitation) -> np.ndarray:
        """f = 2 j omega mu0 Y a u of the (0, 0) order, polarisation s (0) / p (1), a = its unit-power amplitude."""
        _, orders, vectors, factors = self._prepared(omega)
        polarization = int(excitation)
        zero = orders.zero
        result = np.zeros(factors[0].shape[0], dtype=np.complex128)
        result[self.port_dofs] = (2j * float(omega) * MU0 * orders.admittance[zero, polarization]
                                  * orders.scale[zero, polarization] * vectors[:, 2 * zero + polarization])
        return result

    def wave_amplitudes(self, omega, e, excitation) -> np.ndarray:
        """(b_s, b_p) of the (0, 0) order (power waves; field amplitudes when it decays), minus the unit incident wave
        of the driven polarisation."""
        _, orders, vectors, _ = self._prepared(omega)
        zero = orders.zero
        local = np.asarray(e, dtype=np.complex128)[self.port_dofs]
        values = (np.conj(vectors[:, 2 * zero:2 * zero + 2]).T @ local) / (orders.area * orders.scale[zero])
        if excitation is not None:
            values[int(excitation)] -= 1.0
        return values

    def result(self, omega) -> dict:
        """Per polarisation (s, p) of the (0, 0) order: n_medium, kz [rad/m], propagating (1 / 0), impedance [ohm] (1 /
        Y: the Touchstone reference; NaN when it decays) and the order count."""
        orders = self._prepared(omega)[1]
        zero = orders.zero
        admittance = orders.admittance[zero]
        propagating = bool(orders.propagating[zero])
        return {'n_medium': math.sqrt(orders.eps_r * orders.mu_r), 'kz': complex(orders.kz[zero]),
                'propagating': np.full(2, float(propagating)),
                'impedance': (1.0 / admittance.real) if propagating else np.full(2, np.nan),
                'n_orders': len(orders)}

    # ---- DrivenMonitor3D ----
    def record(self, fem, solve) -> None:
        """Keep the outgoing power waves of every order, polarisation and column of this frequency's solve (the
        port's own excitation columns minus their incident wave)."""
        omega = float(solve.omega)
        orders = self._prepared(omega)[1]
        projected = self.projections(omega, solve.solutions)                       # (h, 2, n_c)
        for polarization, label in enumerate(self.excitation_labels()):
            if label in solve.labels:
                projected[orders.zero, polarization, solve.labels.index(label)] -= orders.scale[orders.zero,
                                                                                               polarization]
        amplitudes = np.moveaxis(projected / orders.scale[:, :, None], 2, 0)        # (n_c, h, 2)
        self.records[omega] = OrderRecord(orders=orders, labels=tuple(solve.labels), amplitudes=amplitudes)

    def record_items(self) -> list:
        """[(wavelength [m], omega [rad/s] (the records key), OrderRecord)] ascending in wavelength."""
        return sorted(((2.0 * math.pi * C0 / omega, omega, record) for omega, record in self.records.items()),
                      key=lambda item: item[0])


def incident_port(terms):
    """The FloquetPort3D with incident=True among boundary terms (ValueError for several), else the first
    FloquetPort3D, None without any."""
    ports = [term for term in terms if isinstance(term, FloquetPort3D)]
    incident = [port for port in ports if port.incident]
    if len(incident) > 1:
        raise ValueError(f"periodic ports {[port.label for port in incident]} are all incident; one port sets the "
                         'incidence')
    return incident[0] if incident else (ports[0] if ports else None)


def jones_amplitudes(jones_s, jones_p, phase) -> tuple:
    """(a_s, a_p) complex of a Jones vector |a_s| : |a_p| with the p phase [deg] relative to s, normalised to |a|^2 = 1
    (1 W incident); ValueError for a zero vector."""
    first, second = float(jones_s), float(jones_p)
    norm = math.hypot(first, second)
    if not (math.isfinite(norm) and norm > 0.0 and first >= 0.0 and second >= 0.0):
        raise ValueError(f'Jones vector: amplitudes must be >= 0 and not both 0, got {jones_s!r}, {jones_p!r}')
    return first / norm + 0j, second / norm * complex(np.exp(1j * math.radians(float(phase))))
