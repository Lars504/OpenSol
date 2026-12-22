"""RCWAResult: diffraction efficiencies, complex order amplitudes, Jones matrices and order directions of an RCWA solve
over wavelengths x incidence angles (package convention exp(+j omega t)).

Array axes: [wavelength, angle, input polarisation (s, p), ...]; 'r' = reflection (superstrate side), 't' =
transmission (substrate side). Amplitudes are field ratios to the unit incident field: reflected ones referred to the
top of the stack (z = 0), transmitted ones to its bottom (z = total thickness). The s / p basis of an order with
in-plane wave vector (kx, ky): s = (-ky, kx, 0) / |k_par| (the incident s at |k_par| = 0), p = s x k / (k0 n) for its
own (reflected or transmitted) wave vector; with it r_p = (n2 cos1 - n1 cos2) / (n2 cos1 + n1 cos2) at a bare
interface (the H-continuity convention) and r_s = (n1 cos1 - n2 cos2) / (n1 cos1 + n2 cos2). Efficiencies are
z-fluxes 1/2 Re(E x H*) per order over the incident flux, so they hold in a lossy substrate too."""
from dataclasses import dataclass

import numpy as np

SIDES = ('r', 't')
POLARIZATIONS = ('s', 'p')


@dataclass(frozen=True, eq=False)
class RCWAResult:
    """Solve result; see the module docstring for axes and conventions.

    wavelengths (nw,) [m]; theta_deg / phi_deg (na,) incidence polar angle from the stack normal and azimuth from x;
    orders (nh, 2) diffraction orders (m, n) (n = 0 for 1D gratings); kx / ky (nw, na, nh) in-plane wave vectors
    [rad/m]; kz_r / kz_t (nw, na, nh) complex |z| wave numbers of the reflected / transmitted orders [rad/m]
    (exp(+j omega t): Im <= 0 decays away from the stack; a substrate with gain: Im > 0); eps_superstrate /
    eps_substrate (nw,); e_r / h_r / e_t / h_t (nw, na, 2 in, 2 (x, y), nh) tangential Fourier amplitudes of E [V/m per
    V/m incident] and of Z0 H [V/m]; amplitudes_r / amplitudes_t (nw, na, 2 in, 2 out (s, p), nh); incident_flux (nw,
    na, 2) 1/2 Re(E x Z0 H*)_z of the unit incident wave."""
    wavelengths: np.ndarray
    theta_deg: np.ndarray
    phi_deg: np.ndarray
    orders: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    kz_r: np.ndarray
    kz_t: np.ndarray
    eps_superstrate: np.ndarray
    eps_substrate: np.ndarray
    e_r: np.ndarray
    h_r: np.ndarray
    e_t: np.ndarray
    h_t: np.ndarray
    amplitudes_r: np.ndarray
    amplitudes_t: np.ndarray
    incident_flux: np.ndarray
    factorization: str
    thickness: float

    # ---- orders ----
    def index(self, m, n=0) -> int:
        """Index of order (m, n) along the order axis; KeyError when it was not kept."""
        found = np.flatnonzero((self.orders[:, 0] == int(m)) & (self.orders[:, 1] == int(n)))
        if found.size != 1:
            raise KeyError(f'order ({m}, {n}) was not kept ({len(self.orders)} harmonics)')
        return int(found[0])

    # ---- efficiencies ----
    @property
    def R(self) -> np.ndarray:
        """Reflection efficiency per order (nw, na, 2 in, nh)."""
        return -_flux(self.e_r, self.h_r) / self.incident_flux[..., None]

    @property
    def T(self) -> np.ndarray:
        """Transmission efficiency per order (nw, na, 2 in, nh)."""
        return _flux(self.e_t, self.h_t) / self.incident_flux[..., None]

    @property
    def R_total(self) -> np.ndarray:
        """Total reflectance (nw, na, 2 in)."""
        return self.R.sum(axis=-1)

    @property
    def T_total(self) -> np.ndarray:
        """Total transmittance (nw, na, 2 in)."""
        return self.T.sum(axis=-1)

    @property
    def absorption(self) -> np.ndarray:
        """1 - R_total - T_total (nw, na, 2 in): the power the layers absorb."""
        return 1.0 - self.R_total - self.T_total

    def efficiency(self, side, polarization=(1.0, 0.0)) -> np.ndarray:
        """Efficiency per order (nw, na, nh) of `side` ('r' / 't') for an input Jones vector (a_s, a_p) (complex,
        normalised here) or 's' / 'p'."""
        weights = jones_vector(polarization)
        e, h = (self.e_r, self.h_r) if _side(side) == 'r' else (self.e_t, self.h_t)
        e = np.einsum('i,wair->war', weights, e.reshape(*e.shape[:3], -1)).reshape(*e.shape[:2], *e.shape[3:])
        h = np.einsum('i,wair->war', weights, h.reshape(*h.shape[:3], -1)).reshape(*h.shape[:2], *h.shape[3:])
        flux = 0.5 * np.real(e[:, :, 0] * np.conj(h[:, :, 1]) - e[:, :, 1] * np.conj(h[:, :, 0]))
        incident = (np.abs(weights) ** 2 * self.incident_flux).sum(axis=-1)
        return (-flux if _side(side) == 'r' else flux) / incident[..., None]

    # ---- amplitudes ----
    def amplitudes(self, side) -> np.ndarray:
        """Complex s / p amplitudes (nw, na, 2 in, 2 out, nh) of `side`."""
        return self.amplitudes_r if _side(side) == 'r' else self.amplitudes_t

    def jones(self, side='t', m=0, n=0) -> np.ndarray:
        """Jones matrix (nw, na, 2 out, 2 in) of order (m, n) in its s / p basis: [[ss, sp], [ps, pp]] with entry
        [out, in] (e.g. [1, 0] = p out for s in); the metasurface phase / polarisation response of the zero order."""
        return np.swapaxes(self.amplitudes(side)[..., self.index(m, n)], -1, -2)

    # ---- directions ----
    def propagating(self, side) -> np.ndarray:
        """True where an order propagates (nw, na, nh) on `side` (Re eps - |k_par|^2 / k0^2 > 0 of its medium)."""
        eps = self.eps_superstrate if _side(side) == 'r' else self.eps_substrate
        k0 = 2.0 * np.pi / self.wavelengths
        k_par = (self.kx ** 2 + self.ky ** 2) / (k0[:, None, None] ** 2)
        return np.real(eps)[:, None, None] - k_par > 0.0

    def directions(self, side):
        """(theta_deg, phi_deg) of each order's direction (nw, na, nh), NaN where it does not propagate: theta from the
        stack normal on that side (0 = along -z for 'r', +z for 't'), phi = atan2(ky, kx)."""
        kz = self.kz_r if _side(side) == 'r' else self.kz_t
        theta = np.degrees(np.arctan2(np.hypot(self.kx, self.ky), np.abs(np.real(kz))))
        phi = np.degrees(np.arctan2(self.ky, self.kx))
        mask = self.propagating(side)
        return np.where(mask, theta, np.nan), np.where(mask, phi, np.nan)


def _flux(e, h):
    """1/2 Re(E x H*)_z per order (..., nh) of tangential amplitudes (..., 2, nh)."""
    return 0.5 * np.real(e[..., 0, :] * np.conj(h[..., 1, :]) - e[..., 1, :] * np.conj(h[..., 0, :]))


def _side(side):
    if side not in SIDES:
        raise ValueError(f"side must be 'r' (reflection) or 't' (transmission), got {side!r}")
    return side


def jones_vector(polarization) -> np.ndarray:
    """Normalised complex (a_s, a_p) of 's', 'p' or a pair."""
    if isinstance(polarization, str):
        if polarization not in POLARIZATIONS:
            raise ValueError(f"polarization must be 's', 'p' or a Jones pair (a_s, a_p), got {polarization!r}")
        return np.array([1.0, 0.0] if polarization == 's' else [0.0, 1.0], dtype=np.complex128)
    vector = np.asarray(polarization, dtype=np.complex128)
    if vector.shape != (2,) or not np.all(np.isfinite(vector)):
        raise ValueError(f'a Jones vector is a finite pair (a_s, a_p), got {polarization!r}')
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError('a Jones vector cannot be zero')
    return vector / norm
