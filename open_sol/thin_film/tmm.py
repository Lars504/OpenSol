"""Transfer-matrix solver of planar thin-film stacks (host numpy, vectorised over wavelength x angle, a Python loop
only over layers): reflection / transmission amplitudes and powers, absorption per layer, field and absorbed-power
profiles, ellipsometric psi / delta and the group delay / GDD of reflection or transmission, for coherent layers mixed
with incoherent (thick) ones.

Conventions (sub file): exp(+j omega t) and N = n - j k (absorbing: Im N < 0); k_z = k0 sqrt(eps - beta^2), beta = n_a
sin(angle) conserved, on the branch Im k_z <= 0 (decay along +z; Re k_z >= 0 when real), which also fixes evanescent
and complex-angle waves beyond the critical angle (a substrate with gain: `_solve`). The field quantity psi is E_y for s
and eta0 H_y for p; r_p is the H_y ratio (= -r_s at normal incidence: Delta = 180 deg for a bare substrate below
Brewster, the ellipsometry convention); t_s / t_p are E amplitude ratios (t_p = H_y ratio x n_ambient / n_substrate).
Powers are z fluxes normalised to the incident one.

Numerics: no transfer matrix is multiplied out. A backward sweep carries the bounded ratio Gamma = B / A of backward
to forward amplitude (Airy / Parratt recursion; every layer factor is exp(-j k_z d) with |.| <= 1), a forward sweep
the forward amplitudes; so thick absorbing or evanescent layers underflow to zero instead of overflowing. Incoherent
layers split the stack into coherent groups, solved from both sides and combined by an intensity recursion of the same
bounded form (net-radiation / intensity-matrix method)."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import C0
from ..core.model_check import SCRIPT_STRICT
from .stack import Stack, _wavelength_array

POLARISATIONS = ('s', 'p')
COEFFICIENTS = ('r', 't')
DEFAULT_RELATIVE_STEP = 1e-5   # group_delay: omega (1 +- h); truncation ~ (h omega tau)^2, round-off ~ 1e-16 / h^2


def _angle_array(angles):
    """1D float64 copy of incidence angles [rad] in [0, pi / 2)."""
    values = np.atleast_1d(np.asarray(angles, dtype=np.float64))
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f'angles must be a number or a non-empty 1D array [rad], got shape {values.shape}')
    if not np.all(np.isfinite(values) & (values >= 0.0) & (values < 0.5 * math.pi)):
        raise ValueError('incidence angles must be finite, in [0, pi / 2) radians (grazing incidence carries no '
                         'power)')
    return values


def normal_wavenumber(permittivity, beta_squared):
    """k_z / k0 = sqrt(eps - beta^2) on the branch Im <= 0 (decay along +z in exp(+j omega t)) with Re >= 0 where the
    root is real; numpy broadcasting."""
    root = np.sqrt(np.asarray(permittivity, dtype=np.complex128) - beta_squared)
    flip = (root.imag > 0.0) | ((root.imag == 0.0) & (root.real < 0.0))
    return np.where(flip, -root, root)


def _flux(forward, backward, admittance):
    """z flux Re(Y) (|A|^2 - |B|^2) + 2 Im(Y) Im(B conj(A)) of forward / backward amplitudes A, B of psi at one plane
    (both polarisations; constant factors 1 / (2 omega mu0), 1 / (2 omega eps0) cancel in the ratios)."""
    return (admittance.real * (np.abs(forward) ** 2 - np.abs(backward) ** 2)
            + 2.0 * admittance.imag * (backward * np.conj(forward)).imag)


@dataclass(frozen=True, eq=False)
class _Group:
    """Coherent solution of media 0..L-1 (0 = incidence side, L-1 = exit side) for a unit forward amplitude psi = 1
    arriving at the first interface: amplitudes per medium (forward at the top, backward at the bottom) and the powers
    normalised to the incident single-wave flux Re(Y_0)."""
    r: np.ndarray            # B / A at the first interface
    t: np.ndarray            # forward amplitude at the top of the exit medium
    forward_top: np.ndarray  # (L, ...) forward amplitude at the top of each medium (unused for medium 0)
    backward_bottom: np.ndarray   # (L, ...) backward amplitude at the bottom of each medium (0 for the exit)
    reflectance: np.ndarray  # 1 - (flux into the first layer) / Re(Y_0): |r|^2 for a lossless incidence medium
    transmittance: np.ndarray
    absorption: np.ndarray   # (L - 2, ...) per inner medium


def _solve_group(kz, admittance, thickness, k0, incident_power):
    """_Group of media given top to bottom: kz, admittance (L, W, A) complex, thickness (L,) [m], k0 (W, 1) [rad/m],
    incident_power = Re(Y_0) with zeros already replaced (the caller masks those entries)."""
    count = kz.shape[0]
    phase = np.ones_like(kz)
    for j in range(1, count - 1):
        phase[j] = np.exp(-1j * k0 * kz[j] * thickness[j])
    interface = (admittance[:-1] - admittance[1:]) / (admittance[:-1] + admittance[1:])   # r of interface j / j+1
    gamma_top = np.zeros_like(kz)    # B / A at the top of each medium (0 in the exit)
    rho_bottom = np.zeros_like(kz)   # B / A at the bottom of each medium
    for j in range(count - 2, -1, -1):
        below = gamma_top[j + 1]
        rho_bottom[j] = (interface[j] + below) / (1.0 + interface[j] * below)
        if j > 0:
            gamma_top[j] = rho_bottom[j] * phase[j] ** 2
    forward_top = np.zeros_like(kz)
    forward_bottom = np.zeros_like(kz)
    forward_bottom[0] = 1.0
    for j in range(count - 1):
        forward_top[j + 1] = (1.0 + interface[j]) * forward_bottom[j] / (1.0 + interface[j] * gamma_top[j + 1])
        forward_bottom[j + 1] = forward_top[j + 1] * phase[j + 1]
    backward_bottom = rho_bottom * forward_bottom
    r = rho_bottom[0]
    t = forward_top[-1]
    reflectance = np.abs(r) ** 2 - 2.0 * admittance[0].imag * r.imag / incident_power
    transmittance = admittance[-1].real * np.abs(t) ** 2 / incident_power
    if count > 2:
        inner = slice(1, count - 1)
        top = _flux(forward_top[inner], gamma_top[inner] * forward_top[inner], admittance[inner])
        bottom = _flux(forward_bottom[inner], backward_bottom[inner], admittance[inner])
        absorption = (top - bottom) / incident_power
    else:
        absorption = np.zeros((0, *kz.shape[1:]), dtype=np.float64)
    return _Group(r, t, forward_top, backward_bottom, reflectance, transmittance, absorption)


@dataclass(frozen=True, eq=False)
class _Polarisation:
    """Everything one polarisation's results and profiles need (shapes: M media, W wavelengths, A angles)."""
    admittance: np.ndarray       # (M, W, A): k_z / k0 (s) or k_z / (k0 eps) (p)
    positions: tuple             # media bounding the coherent groups: 0, incoherent layers, M - 1
    above: tuple                 # _Group per group lit from above
    below: tuple                 # _Group per group lit from below (reversed media), None for the last group
    down: tuple                  # intensity arriving at each group from above (1 for the first)
    up: tuple                    # intensity arriving at each group from below (0 for the last)
    entering: tuple              # intensity entering each incoherent layer at its top (one per group but the last)
    reflect_below: tuple         # total reflectance seen downward from each group's top medium
    carried: np.ndarray          # (M, W, A) bool: a single wave in the medium carries power (Re Y > 0)
    R: np.ndarray
    T: np.ndarray
    A: np.ndarray                # (M - 2, W, A)


@dataclass(frozen=True, eq=False)
class _Solution:
    stack: Stack
    wavelengths: np.ndarray
    angles: np.ndarray
    k0: np.ndarray               # (W, 1) [rad/m]
    beta: np.ndarray             # (W, A) n_ambient sin(angle)
    index: np.ndarray            # (M, W, 1) n - j k
    permittivity: np.ndarray     # (M, W, 1)
    kz: np.ndarray               # (M, W, A) k_z / k0
    thickness: np.ndarray        # (M,) [m]
    s: _Polarisation
    p: _Polarisation

    def polarisation(self, name):
        if name not in POLARISATIONS:
            raise ValueError(f"polarisation must be one of {', '.join(POLARISATIONS)}, got {name!r}")
        return self.s if name == 's' else self.p

    @property
    def coherent(self):
        return len(self.s.positions) == 2


def _solve_polarisation(kz, admittance, thickness, coherent, k0):
    """_Polarisation of one admittance set: the coherent groups between incoherent layers and the intensity recursion
    X_g = R_g + T_g T'_g a^2 X_{g+1} / (1 - R'_g a^2 X_{g+1}) (a = single-pass power attenuation of the incoherent
    layer below group g; primes: the group lit from below)."""
    count = kz.shape[0]
    positions = (0, *(j for j in range(1, count - 1) if not coherent[j]), count - 1)
    carried = admittance.real > 0.0
    # single-pass power attenuation of each incoherent layer: 0 where it carries no propagating power or the power
    # underflows across it (then nothing crosses it: the groups it would light are masked, never fed inf x 0)
    attenuation = [None] + [np.where(carried[position], np.exp(2.0 * k0 * kz[position].imag * thickness[position]),
                                     0.0) for position in positions[1:-1]] + [None]
    lit = [carried[0]] + [value > 0.0 for value in attenuation[1:-1]]
    above, below = [], []
    for number in range(len(positions) - 1):
        top, bottom = positions[number], positions[number + 1]
        members = slice(top, bottom + 1)
        above.append(_masked_group(kz[members], admittance[members], thickness[members], k0, lit[number]))
        if bottom < count - 1:
            reverse = slice(bottom, top - 1 if top > 0 else None, -1)
            below.append(_masked_group(kz[reverse], admittance[reverse], thickness[reverse], k0, lit[number + 1]))
        else:
            below.append(None)
    groups = len(above)
    reflect_below = [None] * groups
    reflect_below[-1] = above[-1].reflectance
    for number in range(groups - 2, -1, -1):
        returned = attenuation[number + 1] ** 2 * reflect_below[number + 1]
        reflect_below[number] = above[number].reflectance + (above[number].transmittance * below[number].transmittance
                                                             * returned / (1.0 - below[number].reflectance * returned))
    down = [np.ones_like(above[0].reflectance)]
    up, entering = [], []
    absorption = np.zeros((count - 2, *kz.shape[1:]), dtype=np.float64)
    for number in range(groups - 1):
        returned = attenuation[number + 1] ** 2 * reflect_below[number + 1]
        leaving = above[number].transmittance * down[number] / (1.0 - below[number].reflectance * returned)
        up.append(returned * leaving)
        entering.append(leaving)
        down.append(attenuation[number + 1] * leaving)
        layer = positions[number + 1]
        absorption[layer - 1] = leaving * (1.0 - attenuation[number + 1]) * (
            1.0 + attenuation[number + 1] * reflect_below[number + 1])
    up.append(np.zeros_like(down[-1]))
    for number in range(groups):
        top, bottom = positions[number], positions[number + 1]
        for local in range(1, bottom - top):
            value = above[number].absorption[local - 1] * down[number]
            if below[number] is not None:
                value = value + below[number].absorption[bottom - top - local - 1] * up[number]
            absorption[top + local - 1] = value
    transmittance = above[-1].transmittance * down[-1]
    return _Polarisation(admittance, positions, tuple(above), tuple(below), tuple(down), tuple(up), tuple(entering),
                         tuple(reflect_below), carried, reflect_below[0], transmittance, absorption)


def _masked_group(kz, admittance, thickness, k0, lit):
    """_solve_group with its powers zeroed where the incidence medium carries no propagating power (an evanescent
    incoherent layer: nothing reaches the group from that side)."""
    incident_power = np.where(lit, admittance[0].real, 1.0)
    group = _solve_group(kz, admittance, thickness, k0, incident_power)
    if np.all(lit):
        return group
    return _Group(group.r, group.t, group.forward_top, group.backward_bottom, np.where(lit, group.reflectance, 0.0),
                  np.where(lit, group.transmittance, 0.0), np.where(lit, group.absorption, 0.0))


def _solve(stack, wavelengths, angles, model_check):
    """_Solution of a Stack over vacuum wavelengths [m] x incidence angles [rad] (both pre-checked 1D arrays);
    model_check: Stack.indices."""
    if not isinstance(stack, Stack):
        raise TypeError(f'stack must be a thin_film.Stack, got {type(stack).__name__}')
    index = stack.indices(wavelengths, model_check)                 # (M, W)
    permittivity = (index ** 2)[:, :, None]                         # (M, W, 1)
    if np.any(permittivity == 0.0):
        raise ValueError('a medium has permittivity exactly 0: the p admittance k_z / eps is undefined')
    k0 = (2.0 * math.pi / wavelengths)[:, None]                     # (W, 1)
    beta = index[0].real[:, None] * np.sin(angles)[None, :]         # (W, A)
    kz = normal_wavenumber(permittivity, beta ** 2)                 # (M, W, A)
    # a layer's result does not depend on the sign of its k_z; a substrate with gain needs the wave that leaves the
    # stack (Re k_z > 0, growing) where the lossless one propagates, not the decaying one coming from infinity
    incoming = (permittivity[-1].real > beta ** 2) & (kz[-1].real < 0.0)
    kz[-1] = np.where(incoming, -kz[-1], kz[-1])
    thickness = stack.thicknesses
    coherent = stack.coherent_flags
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        admittance_p = kz / permittivity
        s = _solve_polarisation(kz, kz, thickness, coherent, k0)
        p = _solve_polarisation(kz, admittance_p, thickness, coherent, k0)
    for name, polarisation in (('s', s), ('p', p)):
        if not (np.all(np.isfinite(polarisation.R)) and np.all(np.isfinite(polarisation.T))
                and np.all(np.isfinite(polarisation.A))):
            raise FloatingPointError(f'{name} polarisation: non-finite reflectance / transmittance (a pole of the '
                                     f'stack response at a real k_x: a lossless guided resonance or two lossless '
                                     f'mirrors around an incoherent layer); add a little loss or move the angle')
    return _Solution(stack, wavelengths, angles, k0, beta, index[:, :, None], permittivity, kz, thickness, s, p)


@dataclass(frozen=True, eq=False)
class ThinFilmResult:
    """solve() output; arrays are (n_wavelengths, n_angles) float64, per-layer arrays (n_layers, n_wavelengths,
    n_angles). Powers (R, T, A) are fractions of the incident power; R + T + sum(A) = 1. Amplitudes (complex128) exist
    only for fully coherent stacks (None otherwise): r_s = E_y ratio, r_p = H_y ratio (= -r_s at normal incidence),
    t_s / t_p = E amplitude ratios, phases in exp(+j omega t) at the plane z = 0 (r) and the last interface (t)."""
    wavelengths: np.ndarray   # [m] vacuum
    angles: np.ndarray        # [rad] in the ambient
    R_s: np.ndarray
    R_p: np.ndarray
    T_s: np.ndarray
    T_p: np.ndarray
    A_s: np.ndarray           # absorbed per layer (incoherent layers included)
    A_p: np.ndarray
    r_s: np.ndarray | None
    r_p: np.ndarray | None
    t_s: np.ndarray | None
    t_p: np.ndarray | None

    @property
    def coherent(self):
        return self.r_s is not None

    @property
    def R(self):
        """Unpolarised reflectance (R_s + R_p) / 2."""
        return 0.5 * (self.R_s + self.R_p)

    @property
    def T(self):
        """Unpolarised transmittance (T_s + T_p) / 2."""
        return 0.5 * (self.T_s + self.T_p)

    @property
    def A(self):
        """Unpolarised absorption per layer (A_s + A_p) / 2."""
        return 0.5 * (self.A_s + self.A_p)

    @property
    def absorption_s(self):
        """Total s absorption (sum over layers; the substrate's share is in T_s)."""
        return self.A_s.sum(axis=0)

    @property
    def absorption_p(self):
        return self.A_p.sum(axis=0)

    @property
    def absorption(self):
        return self.A.sum(axis=0)

    def _ratio(self):
        if not self.coherent:
            raise ValueError('ellipsometric psi / delta need the reflection amplitudes, which an incoherent stack '
                             'has no phase for; mark the layers coherent')
        return self.r_p, self.r_s

    @property
    def psi(self):
        """Ellipsometric psi [rad] = arctan(|r_p| / |r_s|) (pi / 4 at normal incidence)."""
        r_p, r_s = self._ratio()
        return np.arctan2(np.abs(r_p), np.abs(r_s))

    @property
    def delta(self):
        """Ellipsometric Delta [rad] in (-pi, pi]: arg(r_p / r_s) with rho = r_p / r_s = tan(psi) exp(j Delta) in the
        exp(+j omega t), n - j k convention (pi for a bare transparent substrate below Brewster, 0 above)."""
        r_p, r_s = self._ratio()
        return np.angle(r_p * np.conj(r_s))


def solve(stack, wavelengths, angles=0.0, model_check=SCRIPT_STRICT):
    """Reflectance, transmittance, absorption per layer (and, for a coherent stack, the complex amplitudes) of a Stack
    for every vacuum wavelength [m] x incidence angle [rad] in the ambient (scalars or 1D arrays; outputs always
    (n_wavelengths, n_angles)); s and p are both solved (unpolarised = their mean). model_check (core.model_check;
    ModelCheck('warning') overrides) decides on an absorbing ambient (its real index; k / n <=
    stack.SMALL_AMBIENT_LOSS only warns), gain (Im N > 0) and wavelengths outside a library n, k table. Raises for
    angles outside [0, pi / 2) and non-finite responses."""
    wavelengths = _wavelength_array(wavelengths)
    angles = _angle_array(angles)
    solution = _solve(stack, wavelengths, angles, model_check)
    amplitudes = {'r_s': None, 'r_p': None, 't_s': None, 't_p': None}
    if solution.coherent:
        index = solution.index
        amplitudes = {'r_s': solution.s.above[0].r, 'r_p': solution.p.above[0].r, 't_s': solution.s.above[0].t,
                      't_p': solution.p.above[0].t * index[0] / index[-1]}
    return ThinFilmResult(wavelengths, angles, solution.s.R, solution.p.R, solution.s.T, solution.p.T, solution.s.A,
                          solution.p.A, **amplitudes)


@dataclass(frozen=True, eq=False)
class ThinFilmProfile:
    """field_profile() output: z [m] (n_z,) and per polarisation |E|^2 relative to the incident |E|^2 and the absorbed
    power density [1/m] = absorbed W/m^3 per incident W/m^2 (its integral over a layer is that layer's A), each
    (n_wavelengths, n_angles, n_z). Incoherent layers and the light they return add as intensities (no interference)."""
    z: np.ndarray
    wavelengths: np.ndarray
    angles: np.ndarray
    e2_s: np.ndarray
    e2_p: np.ndarray
    absorbed_s: np.ndarray
    absorbed_p: np.ndarray

    @property
    def e2(self):
        """Unpolarised |E|^2 (mean of s and p)."""
        return 0.5 * (self.e2_s + self.e2_p)

    @property
    def absorbed(self):
        """Unpolarised absorbed power density [1/m]."""
        return 0.5 * (self.absorbed_s + self.absorbed_p)


def _field_energy(forward, backward, kz, permittivity, beta, polarisation):
    """|E|^2 of psi amplitudes: s |A + B|^2; p (|k_z (A - B)|^2 + beta^2 |A + B|^2) / |eps|^2 (k_z, beta / k0)."""
    total = np.abs(forward + backward) ** 2
    if polarisation == 's':
        return total
    return (np.abs(kz) ** 2 * np.abs(forward - backward) ** 2 + beta ** 2 * total) / np.abs(permittivity) ** 2


def _wave_energy(kz, permittivity, beta, polarisation):
    """|E|^2 of a single wave of unit psi amplitude (1 for s)."""
    if polarisation == 's':
        return np.ones_like(kz.real)
    return (np.abs(kz) ** 2 + beta ** 2) / np.abs(permittivity) ** 2


def _group_energy(group, local, depth, kz, thickness, k0, permittivity, beta, polarisation):
    """|E|^2 (W, A, n) of a group's inner medium `local` at depths [m] (n,) below its top."""
    kz_ = kz[..., None]
    forward = group.forward_top[local][..., None] * np.exp(-1j * k0[..., None] * kz_ * depth)
    backward = group.backward_bottom[local][..., None] * np.exp(-1j * k0[..., None] * kz_ * (thickness - depth))
    return _field_energy(forward, backward, kz_, permittivity[..., None], beta[..., None], polarisation)


def _profile_energy(solution, polarisation, z):
    """(|E|^2 (W, A, n_z) of one polarisation relative to the incident |E|^2, medium index per position)."""
    state = solution.polarisation(polarisation)
    kz, permittivity, beta, k0, thickness = (solution.kz, solution.permittivity, solution.beta, solution.k0,
                                             solution.thickness)
    count = kz.shape[0]
    edges = solution.stack.interfaces
    medium = np.searchsorted(edges, z, side='right')   # 0 ambient, j layer j, count - 1 substrate
    tops = np.concatenate(([0.0], edges))              # top of medium j (the ambient: its bottom, z = 0)
    energy = np.zeros((*kz.shape[1:], z.size), dtype=np.float64)
    # |psi|^2 of the incident wave of unit |E|: 1 (s), eps_a (p: psi = eta0 H_y = n_a E)
    incident = np.ones_like(permittivity[0].real) if polarisation == 's' else permittivity[0].real   # (W, 1)
    power_unit = state.admittance[0].real * incident   # incident flux in psi units
    with np.errstate(divide='ignore', invalid='ignore'):
        # |psi|^2 per unit intensity (fraction of the incident power) of a single wave in each medium
        scale = np.where(state.carried, power_unit / np.where(state.carried, state.admittance.real, 1.0), 0.0)
    # coherent layers: each group lit from above, plus (incoherently) from below
    for number, (top, bottom) in enumerate(zip(state.positions[:-1], state.positions[1:])):
        above, below = state.above[number], state.below[number]
        for local in range(1, bottom - top):
            j = top + local
            chosen = np.flatnonzero(medium == j)
            if chosen.size == 0:
                continue
            depth = z[chosen] - tops[j]
            values = (scale[top] * state.down[number])[..., None] * _group_energy(
                above, local, depth, kz[j], thickness[j], k0, permittivity[j], beta, polarisation)
            if below is not None:
                values = values + (scale[bottom] * state.up[number])[..., None] * _group_energy(
                    below, bottom - top - local, thickness[j] - depth, kz[j], thickness[j], k0, permittivity[j],
                    beta, polarisation)
            energy[..., chosen] = values
    # incoherent layers: intensities down and up, no interference
    for number, j in enumerate(state.positions[1:-1]):
        chosen = np.flatnonzero(medium == j)
        if chosen.size == 0:
            continue
        depth = z[chosen] - tops[j]
        decay = 2.0 * (k0 * kz[j].imag)[..., None]     # <= 0
        down = state.entering[number][..., None] * np.exp(decay * depth)
        up = (state.reflect_below[number + 1] * state.down[number + 1])[..., None] * np.exp(
            decay * (thickness[j] - depth))
        energy[..., chosen] = ((down + up) * scale[j][..., None]
                               * _wave_energy(kz[j], permittivity[j], beta, polarisation)[..., None])
    # ambient: incident + coherent reflection of the first group, plus the intensity the deeper stack returns
    chosen = np.flatnonzero(medium == 0)
    if chosen.size:
        phase = np.exp(1j * (k0 * kz[0])[..., None] * (-z[chosen]))   # k_z real in the ambient
        amplitude = np.sqrt(incident)[..., None]
        values = _field_energy(amplitude * phase, amplitude * state.above[0].r[..., None] * np.conj(phase),
                               kz[0][..., None], permittivity[0][..., None], beta[..., None], polarisation)
        if state.below[0] is not None:
            values = values + (state.below[0].transmittance * state.up[0])[..., None]
        energy[..., chosen] = values
    # substrate: the last group's transmitted wave
    chosen = np.flatnonzero(medium == count - 1)
    if chosen.size:
        depth = z[chosen] - edges[-1]
        intensity = scale[state.positions[-2]] * state.down[-1] * np.abs(state.above[-1].t) ** 2
        energy[..., chosen] = (intensity[..., None] * np.exp(2.0 * (k0 * kz[-1].imag)[..., None] * depth)
                               * _wave_energy(kz[-1], permittivity[-1], beta, polarisation)[..., None])
    return energy, medium


def field_profile(stack, wavelengths, angles, z, model_check=SCRIPT_STRICT):
    """|E|^2(z) and the absorbed power density through a Stack (ThinFilmProfile) for vacuum wavelengths [m] x
    incidence angles [rad] at positions z [m] (1D; z = 0 the ambient / first-layer interface, z < 0 the ambient with
    the incident and reflected waves, z beyond the last interface the substrate). A position on an interface belongs
    to the medium below it. model_check: `solve`."""
    wavelengths = _wavelength_array(wavelengths)
    angles = _angle_array(angles)
    z = np.atleast_1d(np.asarray(z, dtype=np.float64))
    if z.ndim != 1 or not np.all(np.isfinite(z)):
        raise ValueError('field_profile needs finite positions z as a 1D array [m]')
    solution = _solve(stack, wavelengths, angles, model_check)
    kz0 = solution.kz[0].real[..., None]                    # n_a cos(angle), > 0
    k0 = solution.k0[..., None]
    loss = -solution.permittivity.imag                      # (M, W, 1), >= 0 (gain: < 0)
    outputs = {}
    for polarisation in POLARISATIONS:
        energy, medium = _profile_energy(solution, polarisation, z)
        outputs[f'e2_{polarisation}'] = energy
        outputs[f'absorbed_{polarisation}'] = k0 * _loss_at(loss, medium) * energy / kz0
    return ThinFilmProfile(z, wavelengths, angles, **outputs)


def _loss_at(loss, medium):
    """-Im eps of the medium of each position, shaped (W, 1, n_z)."""
    return np.moveaxis(loss[medium], 0, -1)


@dataclass(frozen=True, eq=False)
class GroupDelay:
    """group_delay() output, each (n_wavelengths, n_angles): tau = -d arg(c) / d omega [s] and GDD = d tau / d omega
    [s^2] of the coefficient c (r or t) per polarisation, exp(+j omega t) (a positive tau is a delay)."""
    wavelengths: np.ndarray
    angles: np.ndarray
    coefficient: str
    tau_s: np.ndarray
    tau_p: np.ndarray
    gdd_s: np.ndarray
    gdd_p: np.ndarray


def group_delay(stack, wavelengths, angles=0.0, coefficient='r', relative_step=DEFAULT_RELATIVE_STEP,
                model_check=SCRIPT_STRICT):
    """Group delay and group-delay dispersion of the reflection ('r') or transmission ('t') amplitude of a coherent
    Stack at fixed incidence angles [rad], by central differences at omega (1 +- relative_step) (one vectorised solve
    of 3 x n_wavelengths; material dispersion enters through the media's index per wavelength). The step must resolve
    the narrowest spectral feature (relative linewidth >> relative_step); near a zero of the coefficient its phase,
    and so tau, is undefined. model_check: `solve`."""
    if coefficient not in COEFFICIENTS:
        raise ValueError(f"coefficient must be one of {', '.join(COEFFICIENTS)}, got {coefficient!r}")
    step = float(relative_step)
    if not (0.0 < step < 1e-2):
        raise ValueError(f'relative_step must be in (0, 1e-2), got {relative_step!r}')
    wavelengths = _wavelength_array(wavelengths)
    angles = _angle_array(angles)
    count = wavelengths.size
    stacked = np.concatenate((wavelengths, wavelengths / (1.0 + step), wavelengths / (1.0 - step)))
    result = solve(stack, stacked, angles, model_check)
    if not result.coherent:
        raise ValueError('group_delay needs a coherent stack (incoherent layers carry no phase)')
    omega = (2.0 * math.pi * C0 / wavelengths)[:, None]
    outputs = {}
    for polarisation in POLARISATIONS:
        values = getattr(result, f'{coefficient}_{polarisation}')
        centre, plus, minus = values[:count], values[count:2 * count], values[2 * count:]
        rise = np.angle(plus * np.conj(centre))     # phase(omega (1 + h)) - phase(omega)
        fall = np.angle(minus * np.conj(centre))    # phase(omega (1 - h)) - phase(omega)
        outputs[f'tau_{polarisation}'] = -(rise - fall) / (2.0 * step * omega)
        outputs[f'gdd_{polarisation}'] = -(rise + fall) / (step * omega) ** 2
    return GroupDelay(wavelengths, angles, coefficient, **outputs)
