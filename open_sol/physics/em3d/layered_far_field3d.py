"""Far field of equivalent surface currents in a planar layer stack (interfaces normal to z), shared by em_fdtd_3d and
em_fdfd_3d on tetrahedra: LayerStack, the stack fields of a plane wave from an observation direction (StackWaves),
the far field of surface samples, half-space and cone quadratures; host numpy, plain numbers."""
# Method (reciprocity; the same formula as the stationary-phase far field of the layered Green's function): a test
# dipole of moment u far away toward r in a lossless half space (k, eta of that half space) makes at the structure the
# plane wave -j k eta / (4 pi) e^{-jkr} / r x (e, h), where (e, h) is the complete field (incident + reflected or
# transmitted, standing waves in the layers) of the unit wave u e^{+j k r.r'} arriving at the undisturbed stack. The
# reaction with the currents J = n x H, M = -n x E of a surface (near_to_far3d) is therefore
#     (r E_far) . u = -j k eta / (4 pi) int (J . e - M . h) dS,   u = theta (p wave) or phi (s wave),
# for currents in any layer, lossy layers included. In a uniform stack e = u e^{..}, h = -(r x u) e^{..} / eta and this
# is near_to_far3d's -j k / (4 pi) [eta N_perp - r x L] . u.
# Fields (exp(+j omega t)); kappa = k sin(theta) and t = (cos phi, sin phi, 0) of the observation direction, common
# factor e^{+j kappa t.rho'}, phi = z x t, kz_m = sqrt(k0^2 eps_m mu_m - kappa^2) with Im kz <= 0:
#     s: e = phi V(z), h_t = -j V' / (omega mu0 mu_r), h_z = -kappa V / (omega mu0 mu_r);
#     p: h = phi I(z), e_t = +j I' / (omega eps0 eps_r), e_z = +kappa I / (omega eps0 eps_r).
# The incident waves are V = e^{j k cos(theta) z} and I = -e^{j k cos(theta) z} / eta (theta from +z, also in the lower
# half space: cos(theta) < 0 there). psi = V or -eta I and psi' / w (w = mu_r for s, eps_r for p) are continuous, so V,
# h_t, I, e_t are continuous everywhere and 1 / eps_r, 1 / mu_r enter only with J_z and M_z.
# Recursion over the media q = 0 (observation) .. M (other half space) in depth d from the first interface: psi = D_q
# [e^{-j kz (d - d_q)} + rho_q p_q e^{-j kz (d_{q+1} - d)}], p_q = e^{-j kz_q t_q}, |p_q| <= 1: no growing factor, thick
# lossy or evanescent layers underflow to 0. With Y = kz / w, g = rho_{q+1} p_{q+1}^2 (0 in the last medium):
#     rho_q = [Y_q (1 + g) - Y_{q+1} (1 - g)] / [Y_q (1 + g) + Y_{q+1} (1 - g)],
#     D_{q+1} = 2 Y_q p_q D_q / [the same denominator].
# On the horizon (cos theta = 0) a stack with an interface has rho_0 = -1 and radiates nothing; |cos theta| is kept
# above HORIZON_COSINE so that the limit is evaluated and never 0 / 0.
# Half spaces: a lossless one radiates; a loss |Im| / Re up to SMALL_LOSS warns and its real part is used; a lossier
# one (doped silicon, a metal, a perfect conductor as PEC_PERMITTIVITY) absorbs or reflects everything: no far field on
# that side (0), the other side stays exact.
# Open planes (surface 'planes'): only the z faces of the surface, each radiating into its own half space. The field
# above a plane follows from the currents on the whole plane alone; what lies below it does not matter (the reflected
# part of the test wave travels upward like the field itself and their reaction over the full plane is 0), so
# everything on the device side is taken as the medium at the plane (LayerStack.side): no layer knowledge, side walls
# or closed box are needed there and guides may leave through the sides. Price: the field beyond the edge of the plane
# is missing. With a share d of the plane's power outside, the pattern is off by about sqrt(d) of its peak amplitude,
# the lobe width is that of the cut aperture, directions flatter than the line from the device to the edge of the
# plane are not covered, and the evanescent field of a guide that crosses the edge ends there abruptly, which radiates
# a little (rim_level warns).
# What is not radiated: power guided along the layers (slab and strip modes) passes through the side faces of a closed
# surface but has no far field, so the surface flux exceeds the sum of the half-space powers by the guided power and by
# the loss in lossy layers outside the surface.
# Mirrors in x / y: the stack is invariant, so the image currents' far field is S E_drawn(R r) e^{2 j k p r_a} (S =
# core.mirror.image_sign of a polar vector). A z mirror would need the unfolded stack: refused, except in a uniform one.
import itertools
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, ETA0
from ...core.mirror import image_sign
from ...core.model_check import SCRIPT_STRICT
from ..em.materials import LOSSLESS_TANGENT
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .fem_driven_terms3d import SMALL_LOSS

BACKGROUNDS = ('homogeneous', 'materials', 'layers')   # exterior of a far-field surface: one medium, read, given
SURFACES = ('box', 'planes')      # closed surface, or its z faces (each radiates into its own half space only)
MERGE_RTOL = 1e-6                 # adjacent media equal to this are one (float32 material arrays)
PEC_PERMITTIVITY = 1.0 - 1e14j    # stands for a perfect conductor (surface impedance ~1e-7 of vacuum)
HORIZON_COSINE = 1e-9             # smallest |cos(theta)| evaluated (module header)
PHASE_ENTRIES = 1_000_000         # directions x points per block of the point path (complex128 blocks, ~6 at once)
RIM_FRACTION = 0.05               # rim of an open plane: this share of its width at every open side
RIM_LEVEL_WARNING = 0.1           # warn above this |E| at the rim / peak |E| of the plane
LAYER_RTOL = 0.02                 # eps_r / mu_r of a border material may differ this much from its layer (index 1 %)
_CONE_NODES_MAX = (64, 256)       # polar, azimuth nodes of a cone (cone_grid)


@dataclass(frozen=True, eq=False)
class LayerStack:
    """Media of a planar stack at one frequency, bottom to top: interfaces (m,) ascending heights [m], eps_r / mu_r
    (m + 1,) complex (the first and last: the half spaces, real where they radiate), radiating (below, above); planes:
    heights [m] of the (lower, upper) open plane, None for a closed surface. Build with layer_stack (merging,
    half-space checks)."""
    interfaces: np.ndarray
    eps_r: np.ndarray
    mu_r: np.ndarray
    radiating: tuple = (True, True)
    planes: tuple = None

    @property
    def uniform(self) -> bool:
        return self.interfaces.size == 0

    def medium(self, z) -> np.ndarray:
        """Index of the medium at heights z (an interface belongs to the medium above it)."""
        return np.searchsorted(self.interfaces, np.asarray(z, dtype=np.float64), side='right')

    def side(self, up) -> 'LayerStack':
        """The stack the currents radiating into the upper / lower half space see: all of it for a closed surface; for
        open planes the layers beyond that side's plane, the medium at the plane everywhere on the device side."""
        if self.planes is None or self.uniform:
            return self
        height = self.planes[int(bool(up))]
        slack = 1e-9 * max(abs(height), float(np.max(np.abs(self.interfaces))))
        if up:
            first = int(np.count_nonzero(self.interfaces <= height + slack))
            return LayerStack(self.interfaces[first:], self.eps_r[first:], self.mu_r[first:], self.radiating)
        count = int(np.count_nonzero(self.interfaces < height - slack))
        return LayerStack(self.interfaces[:count], self.eps_r[:count + 1], self.mu_r[:count + 1], self.radiating)

    def half_space(self, up) -> tuple:
        """(refractive index, impedance [ohm]) of the upper / lower half space; NaN where nothing radiates."""
        if not self.radiating[int(bool(up))]:
            return math.nan, math.nan
        medium = -1 if up else 0
        eps, mu = float(self.eps_r[medium].real), float(self.mu_r[medium].real)
        return math.sqrt(eps * mu), float(ETA0) * math.sqrt(mu / eps)


def layer_stack(interfaces, eps_r, mu_r=None, check=SCRIPT_STRICT, what='far field', planes=None) -> LayerStack:
    """LayerStack from ascending interface heights [m] and one eps_r (mu_r, default 1) per medium, bottom to top: equal
    neighbours merged, half spaces judged (module header; warnings through the ModelCheck `check`). ValueError for
    unordered heights, wrong counts, non-finite values or two half spaces that do not radiate."""
    heights = np.asarray(interfaces, dtype=np.float64).reshape(-1)
    eps = np.asarray(eps_r, dtype=np.complex128).reshape(-1).copy()
    mu = np.ones(eps.size) if mu_r is None else mu_r
    mu = np.asarray(mu, dtype=np.complex128).reshape(-1).copy()
    if eps.size != heights.size + 1 or mu.size != eps.size:
        raise ValueError(f'{what}: a stack with {heights.size} interfaces needs {heights.size + 1} media, got '
                         f'{eps.size} eps_r and {mu.size} mu_r')
    if not (np.all(np.isfinite(heights)) and np.all(np.isfinite(eps)) and np.all(np.isfinite(mu))):
        raise ValueError(f'{what}: the interface heights and media of the stack must be finite')
    if np.any(np.diff(heights) <= 0.0):
        raise ValueError(f'{what}: the interface heights must ascend, got {heights.tolist()} m')
    keep = [index for index in range(heights.size)
            if not (_close(eps[index], eps[index + 1]) and _close(mu[index], mu[index + 1]))]
    media = [*keep, eps.size - 1]   # of a run of equal media the last one stands for all
    heights, eps, mu = heights[keep], eps[media], mu[media]
    radiating = []
    for medium, side in ((0, 'lower'), (-1, 'upper')):
        value, permeability = complex(eps[medium]), complex(mu[medium])
        loss = (max(abs(value.imag) / value.real, abs(permeability.imag) / permeability.real)
                if value.real > 0.0 and permeability.real > 0.0 else math.inf)
        radiating.append(loss <= SMALL_LOSS)
        if loss > SMALL_LOSS:
            check.warn(f'{what}: the {side} half space (eps_r {value:.4g}, mu_r {permeability:.4g}) is lossy or a '
                       'conductor', 'no light travels to infinity there, so the pattern and the power on that side are '
                       '0; the other side is not affected', key=f'{what} {side} opaque')
            continue
        if loss > LOSSLESS_TANGENT:
            check.warn(f'{what}: the {side} half space (eps_r {value:.4g}, mu_r {permeability:.4g}) is slightly lossy',
                       'its real part is used, without the absorption on the way out', key=f'{what} {side} loss')
        eps[medium], mu[medium] = value.real, permeability.real
    if not any(radiating):
        raise ValueError(f'{what}: neither half space of the stack is lossless, so there is no far field')
    return LayerStack(heights, eps, mu, tuple(radiating), None if planes is None else tuple(map(float, planes)))


def _close(first, second) -> bool:
    return abs(first - second) <= MERGE_RTOL * max(abs(first), abs(second))


def explicit_stack_values(heights, indices, extinctions=None) -> tuple:
    """(heights (m,), eps_r (m + 1,) complex) of refractive indices n and extinction coefficients k (bottom to top;
    eps_r = (n - j k)^2); ValueError naming the mismatch."""
    heights = [] if heights is None else [float(value) for value in heights]
    indices = [] if indices is None else [float(value) for value in indices]
    if len(indices) != len(heights) + 1:
        raise ValueError(f'layer_indices needs one value more than layer_heights (the media below, between and above '
                         f'the {len(heights)} interfaces), got {len(indices)}')
    if any(upper <= lower for lower, upper in zip(heights[:-1], heights[1:])):
        raise ValueError(f'layer_heights must ascend (bottom to top), got {heights}')
    extinctions = [0.0] * len(indices) if not extinctions else [float(value) for value in extinctions]
    if len(extinctions) != len(indices):
        raise ValueError(f'layer_extinctions needs one value per layer index ({len(indices)}), got {len(extinctions)}')
    if any(value <= 0.0 for value in indices) or any(value < 0.0 for value in extinctions):
        raise ValueError('layer_indices must be > 0 and layer_extinctions >= 0')
    return np.array(heights, dtype=np.float64), (np.array(indices) - 1j * np.array(extinctions)) ** 2


class StackMoments:
    """The six current integrals of a surface per direction (n,): with the phase P = e^{j kappa t.rho'}, the profiles V,
    h_t, I, e_t of StackWaves and J, M the weighted currents: j_s = sum P V J_xy, m_s = sum P h_t M_xy, mz = sum P V
    M_z / mu_r (s wave); j_p = sum P e_t J_xy, m_p = sum P I M_xy, jz = sum P I J_z / eps_r (p wave)."""

    def __init__(self, count):
        self.j_s, self.m_s, self.j_p, self.m_p = (np.zeros((count, 2), dtype=np.complex128) for _ in range(4))
        self.jz, self.mz = (np.zeros(count, dtype=np.complex128) for _ in range(2))


class StackWaves:
    """The stack's fields under unit plane waves from the directions (n, 3) of ONE half space (up: d_z >= 0): the depth
    profiles and the far field of accumulated moments. Every array of z is (n, n_z)."""

    def __init__(self, stack, omega, directions, up):
        directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
        self.stack, self.up = stack, bool(up)
        self.omega = float(omega)
        index, self.impedance = stack.half_space(up)
        self.wavenumber = self.omega / C0 * index
        self.directions = directions
        self._sine = np.hypot(directions[:, 0], directions[:, 1])
        on_axis = self._sine < 1e-12                       # as fem_far_field3d.spherical_components
        scale = np.where(on_axis, 1.0, self._sine)
        self._cos_phi = np.where(on_axis, 1.0, directions[:, 0] / scale)
        self._sin_phi = np.where(on_axis, 0.0, directions[:, 1] / scale)
        cosines, self._row = np.unique(np.abs(directions[:, 2]), return_inverse=True)   # equal rows of a theta grid
        self._row = np.ravel(self._row)
        self._cosine = cosines if stack.uniform else np.maximum(cosines, HORIZON_COSINE)
        # omega mu0 and omega eps0 through k0 and eta0, as the homogeneous transforms (equal to round-off)
        self._omega_mu0, self._omega_eps0 = self.omega / C0 * float(ETA0), self.omega / C0 / float(ETA0)
        self._solve()

    @property
    def transverse_wavevectors(self) -> np.ndarray:
        """(n, 2) kappa t [rad/m]."""
        return self.wavenumber * self.directions[:, :2]

    def _solve(self) -> None:
        """kz, layer factors, rho_q and D_q of both polarisations (module header), media in depth order."""
        stack, order = self.stack, slice(None, None, -1 if self.up else 1)
        eps, mu = stack.eps_r[order], stack.mu_r[order]
        k0 = self.omega / C0
        last = eps.size - 1
        kz = [self.wavenumber * self._cosine + 0j]
        if last:
            kappa2 = self.wavenumber ** 2 * (1.0 - self._cosine) * (1.0 + self._cosine)
            for medium in range(1, last + 1):
                root = np.sqrt(k0 ** 2 * eps[medium] * mu[medium] - kappa2 + 0j)
                kz.append(np.where((root.imag > 0.0) | ((root.imag == 0.0) & (root.real < 0.0)), -root, root))
            faces = stack.interfaces[-1] - stack.interfaces[::-1] if self.up else stack.interfaces - stack.interfaces[0]
            self._reference = float(stack.interfaces[-1 if self.up else 0])
        else:
            faces, self._reference = np.zeros(0), 0.0
        self._kz, self._entry = kz, np.concatenate(([0.0], faces))   # entry depth of medium q >= 1: faces[q - 1]
        factor = [np.ones_like(kz[0])] + [np.exp(-1j * kz[q] * (faces[q] - faces[q - 1])) for q in range(1, last)]
        if last:   # the far half space returns nothing (rho 0)
            factor.append(np.ones_like(kz[0]))
        sign = 1.0 if self.up else -1.0
        incident = np.exp(1j * sign * self.wavenumber * self._cosine * self._reference)
        self._waves = []   # per polarisation (s, p): per medium (D, rho x p, Y)
        for weight in (mu, eps):
            admittance = [kz[q] / weight[q] for q in range(last + 1)]
            rho, through = [None] * (last + 1), [None] * last
            rho[last] = np.zeros_like(kz[0])
            for q in range(last - 1, -1, -1):
                back = rho[q + 1] * factor[q + 1] ** 2 if q + 1 < last else rho[q + 1]
                own, other = admittance[q] * (1.0 + back), admittance[q + 1] * (1.0 - back)
                rho[q] = (own - other) / (own + other)
                through[q] = 2.0 * admittance[q] / (own + other)
            amplitude = [incident]
            for q in range(last):
                amplitude.append(amplitude[q] * factor[q] * through[q])
            if not all(np.all(np.isfinite(values)) for values in amplitude):
                raise ValueError('far field: the layer stack has no finite plane-wave response in some direction')
            self._waves.append([(amplitude[q], rho[q] * factor[q], admittance[q]) for q in range(last + 1)])

    def profiles(self, z, rows=slice(None)) -> tuple:
        """(V, h_t, I, e_t) complex (n_rows, n_z) at heights z [m] for the directions `rows` (module header)."""
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        cosines, gather = np.unique(self._row[rows], return_inverse=True)
        gather = np.ravel(gather)
        stack = self.stack
        last = stack.interfaces.size
        medium = stack.medium(z)
        medium = last - medium if self.up else medium
        depth = self._reference - z if self.up else z - self._reference
        psi = [np.empty((cosines.size, z.size), dtype=np.complex128) for _ in range(2)]
        flow = [np.empty_like(psi[0]) for _ in range(2)]   # Y (forward - backward) = j d psi / d depth / w
        for q in np.unique(medium):
            columns = np.flatnonzero(medium == q)
            exponent = -1j * self._kz[q][cosines][:, None]
            forward = np.exp(exponent * (depth[columns] - self._entry[q])[None, :])
            if q == last:
                backward = None
            else:   # exit depth of medium q = entry depth of q + 1 (medium 0 ends at depth 0)
                backward = np.exp(exponent * (self._entry[q + 1] - depth[columns])[None, :])
            for kind, waves in enumerate(self._waves):
                amplitude, returned, admittance = (values[cosines][:, None] for values in waves[q])
                echo = 0.0 if backward is None else returned * backward
                psi[kind][:, columns] = amplitude * (forward + echo)
                flow[kind][:, columns] = amplitude * admittance * (forward - echo)
        sign = 1.0 if self.up else -1.0
        impedance = self.impedance
        return (psi[0][gather], (sign / self._omega_mu0) * flow[0][gather], (-1.0 / impedance) * psi[1][gather],
                (sign / (self._omega_eps0 * impedance)) * flow[1][gather])

    def field(self, moments) -> np.ndarray:
        """Complex Cartesian (n, 3) r E_far [V] (e^{-jkr} removed) of the accumulated StackMoments."""
        cos_phi, sin_phi, sine = self._cos_phi, self._sin_phi, self._sine
        kappa = self.wavenumber * sine

        def along(values):    # t . v
            return cos_phi * values[:, 0] + sin_phi * values[:, 1]

        def across(values):   # phi . v
            return cos_phi * values[:, 1] - sin_phi * values[:, 0]
        prefactor = -1j * self.wavenumber * self.impedance / (4.0 * math.pi)
        e_phi = prefactor * (across(moments.j_s) - along(moments.m_s) + kappa / self._omega_mu0 * moments.mz)
        e_theta = prefactor * (along(moments.j_p) + kappa / self._omega_eps0 * moments.jz - across(moments.m_p))
        cosine = self.directions[:, 2]
        return np.stack([e_theta * cosine * cos_phi - e_phi * sin_phi, e_theta * cosine * sin_phi + e_phi * cos_phi,
                         -e_theta * sine], axis=1)


def half_space_field(stack, omega, directions, accumulate) -> np.ndarray:
    """Complex (n, 3) r E_far toward unit directions of both half spaces: accumulate(waves, moments, up) adds the
    current integrals of the surfaces radiating into that half space to a StackMoments; 0 where nothing radiates."""
    directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    field = np.zeros(directions.shape, dtype=np.complex128)
    for up in (True, False):
        rows = np.flatnonzero((directions[:, 2] >= 0.0) == up)
        if not rows.size or not stack.radiating[int(up)]:
            continue
        waves = StackWaves(stack.side(up), omega, directions[rows], up)
        moments = StackMoments(rows.size)
        accumulate(waves, moments, up)
        field[rows] = waves.field(moments)
    return field


def check_stack_mirrors(mirrors, uniform) -> None:
    """ValueError for mirrors ((axis, ...), ...) the exterior cannot unfold (uniform: one homogeneous medium)."""
    axes = [mirror[0] for mirror in mirrors]
    if 2 in axes and not uniform:
        raise ValueError('far field: a mirror face normal to z would fold the layer stack too; a layered exterior '
                         'works with mirrors normal to x and y only (model the full height)')
    if len(set(axes)) != len(axes):
        raise ValueError('far field: mirrors on both faces of one axis have infinitely many images')


def unfolded_field(drawn, stack, omega, directions, mirrors) -> np.ndarray:
    """drawn(directions) -> (n, 3) r E_far plus its images over every combination of the mirrors ((axis, plane
    [m], E parity +-1), ...) (module header; axis 2 in a uniform stack only)."""
    check_stack_mirrors(mirrors, stack.uniform)
    directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    if not mirrors:
        return drawn(directions)
    wavenumbers = np.array([np.nan_to_num(stack.half_space(up)[0]) for up in (False, True)]) * float(omega) / C0
    wavenumber = wavenumbers[(directions[:, 2] >= 0.0).astype(np.int64)]
    total = np.zeros(directions.shape, dtype=np.complex128)
    for flips in itertools.product((False, True), repeat=len(mirrors)):
        image, signs = directions.copy(), np.ones(3)
        phase = np.ones(len(directions), dtype=np.complex128)
        for (axis, plane, sign), flip in zip(mirrors, flips):
            if not flip:
                continue
            image[:, axis] *= -1.0
            phase *= np.exp(2j * wavenumber * plane * directions[:, axis])
            signs *= [image_sign(f'polar_{component}', AXES[axis], sign) for component in AXES]
        total += phase[:, None] * drawn(image) * signs
    return total


def direction_impedances(stack, directions) -> np.ndarray:
    """(n,) wave impedance [ohm] of the half space of each direction; inf where nothing radiates (intensity 0)."""
    values = np.nan_to_num(np.array([stack.half_space(up)[1] for up in (False, True)]), nan=np.inf)
    return values[(np.asarray(directions)[..., 2] >= 0.0).astype(np.int64)]


# ---- surface samples at arbitrary points (tetrahedra, self-tests) ----
class SurfaceSamples:
    """Currents of a surface part: points (p, 3) [m], J = n x H and M = -n x E times the weights [m^2], both (p, 3)
    complex; side: None radiates into both half spaces (part of a closed surface), True / False only up / down (an open
    plane above / below the structure)."""

    def __init__(self, points, normals, weights, e_field, h_field, side=None):
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        weights = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
        self.current_j = np.cross(normals, h_field) * weights
        self.current_m = -np.cross(normals, e_field) * weights
        self.side = side
        # samples of z-normal faces share a few heights: one profile per direction instead of one per point
        flat = np.abs(np.asarray(normals, dtype=np.float64)[:, 2]) > 1.0 - 1e-9
        self.groups = []   # (point rows, common height or None)
        scale = 1e-9 * max(float(np.ptp(self.points)) if self.points.size else 0.0, 1e-30)
        levels = np.round(self.points[flat, 2] / scale)
        flat_rows = np.flatnonzero(flat)
        for level in np.unique(levels):
            rows = flat_rows[levels == level]
            self.groups.append((rows, float(np.mean(self.points[rows, 2]))))
        if not flat.all():
            self.groups.append((np.flatnonzero(~flat), None))

    def add(self, waves, moments) -> None:
        """Add this part's integrals toward the directions of `waves` to `moments`."""
        stack, wavevectors = waves.stack, waves.transverse_wavevectors
        for rows, height in self.groups:
            points = self.points[rows]
            medium = stack.medium(points[:, 2])
            j_xy, m_xy = self.current_j[rows, :2], self.current_m[rows, :2]
            j_z = self.current_j[rows, 2:3] / stack.eps_r[medium][:, None]
            m_z = self.current_m[rows, 2:3] / stack.mu_r[medium][:, None]
            step = max(1, PHASE_ENTRIES // max(len(rows), 1))
            for start in range(0, len(wavevectors), step):
                block = slice(start, start + step)
                phase = np.exp(1j * (wavevectors[block] @ points[:, :2].T))   # (c, p)
                if height is not None:   # the profiles leave the sum
                    v, h_t, i, e_t = waves.profiles([height], block)
                    electric, magnetic = phase @ np.hstack((j_xy, j_z)), phase @ np.hstack((m_xy, m_z))
                    moments.j_s[block] += v * electric[:, :2]
                    moments.j_p[block] += e_t * electric[:, :2]
                    moments.jz[block] += i[:, 0] * electric[:, 2]
                    moments.m_s[block] += h_t * magnetic[:, :2]
                    moments.m_p[block] += i * magnetic[:, :2]
                    moments.mz[block] += v[:, 0] * magnetic[:, 2]
                    continue
                v, h_t, i, e_t = waves.profiles(points[:, 2], block)
                s_sum = (phase * v) @ np.hstack((j_xy, m_z))
                p_sum = (phase * i) @ np.hstack((m_xy, j_z))
                moments.j_s[block] += s_sum[:, :2]
                moments.mz[block] += s_sum[:, 2]
                moments.m_p[block] += p_sum[:, :2]
                moments.jz[block] += p_sum[:, 2]
                moments.m_s[block] += (phase * h_t) @ m_xy
                moments.j_p[block] += (phase * e_t) @ j_xy


def stack_far_field(samples, stack, omega, directions, mirrors=()) -> np.ndarray:
    """Complex (n, 3) r E_far [V] (e^{-jkr} removed) toward unit directions of SurfaceSamples parts in a LayerStack;
    mirrors ((axis 0 / 1, plane [m], E parity +-1), ...) add their images."""
    def drawn(wanted):
        def accumulate(waves, moments, up):
            for part in samples:
                if part.side is None or bool(part.side) == up:
                    part.add(waves, moments)
        return half_space_field(stack, omega, wanted, accumulate)
    return unfolded_field(drawn, stack, omega, directions, mirrors)


# ---- quadratures and powers ----
def half_space_weights(directions, weights) -> tuple:
    """(below, above) solid-angle weights of a direction grid; directions on the horizon count half on each side."""
    cosine = np.asarray(directions)[..., 2]
    horizon = np.abs(cosine) < HORIZON_COSINE
    above = np.where(horizon, 0.5, (cosine > 0.0).astype(np.float64))
    return weights * (1.0 - above), weights * above


def cone_grid(theta, phi, half_angle, extent_phase) -> tuple:
    """(unit directions (n, 3), weights (n,) of int dOmega, resolved) of the cone of half_angle [rad] about the axis
    (theta, phi) [rad]: Gauss-Legendre in the cosine to the axis, uniform in azimuth, with nodes for a pattern of a
    radiator of phase extent k D = extent_phase (resolved False when the node limit cuts them)."""
    phase = float(extent_phase) * math.sin(min(half_angle, 0.5 * math.pi))
    wanted = (math.ceil(0.25 * phase) + 8, math.ceil(phase) + 12)
    n_polar, n_azimuth = (min(count, limit) for count, limit in zip(wanted, _CONE_NODES_MAX))
    nodes, node_weights = np.polynomial.legendre.leggauss(n_polar)
    low = math.cos(half_angle)
    cosine = low + 0.5 * (1.0 - low) * (nodes + 1.0)
    sine = np.sqrt((1.0 - cosine) * (1.0 + cosine))
    azimuth = 2.0 * math.pi * np.arange(n_azimuth) / n_azimuth
    axis = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])
    first = np.array([math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), -math.sin(theta)])
    second = np.array([-math.sin(phi), math.cos(phi), 0.0])
    directions = (cosine[:, None, None] * axis
                  + sine[:, None, None] * (np.cos(azimuth)[None, :, None] * first
                                           + np.sin(azimuth)[None, :, None] * second))
    weights = np.repeat(0.5 * (1.0 - low) * node_weights * 2.0 * math.pi / n_azimuth, n_azimuth)
    return directions.reshape(-1, 3), weights, wanted == (n_polar, n_azimuth)


def grid_issue(extent, wavelength, stack, n_theta, n_phi) -> str:
    """'' or a text when a (theta, phi) grid is too coarse for the finest lobes a radiating surface of horizontal extent
    [m] can make in the media of the half spaces (width ~ wavelength / (n extent))."""
    index = max(value for value in (stack.half_space(False)[0], stack.half_space(True)[0]) if math.isfinite(value))
    step = wavelength / (index * extent)
    needed = (math.ceil(math.pi / step) + 1, math.ceil(2.0 * math.pi / step))
    if n_theta >= needed[0] and n_phi >= needed[1]:
        return ''
    return (f'the direction grid ({n_theta} x {n_phi}) may be too coarse: a radiating surface {extent * 1e6:.3g} um '
            f'wide can make lobes {math.degrees(step):.2g} degrees wide (index {index:.3g}), so radiated_power and the '
            f'directivity may be off; about {needed[0]} polar x {needed[1]} azimuth angles are enough')


def rim_level(coordinates, magnitude, bounds) -> float:
    """Largest |E| in the rim (RIM_FRACTION of the width at every open side) of an open plane over its largest |E|:
    coordinates (two arrays (p,)), magnitude (p,), bounds ((lo, hi, lo open, hi open), ...) of the two axes."""
    magnitude = np.asarray(magnitude, dtype=np.float64)
    peak = float(np.max(magnitude)) if magnitude.size else 0.0
    if not peak > 0.0:
        return 0.0
    rim = np.zeros(magnitude.shape, dtype=bool)
    for values, (low, high, low_open, high_open) in zip(coordinates, bounds):
        width = RIM_FRACTION * (high - low)
        rim |= (low_open & (values <= low + width)) | (high_open & (values >= high - width))
    return float(np.max(magnitude[rim])) / peak if rim.any() else 0.0


def rim_warning(side, level) -> str:
    """Text for an open plane whose field has not decayed at its rim, '' below RIM_LEVEL_WARNING."""
    if not level > RIM_LEVEL_WARNING:
        return ''
    return (f'the field at the edge of the {side} plane is {level:.0%} of its largest value: the part beyond the plane '
            'is missing, so the pattern has ripples and its power is off; make the plane wider, or move it away from a '
            'guide that crosses its edge')


def pattern_powers(intensity, stack, directions, weights) -> dict:
    """{'radiated_power_down', 'radiated_power_up', 'radiated_power' (their sum)} [the unit of intensity x sr] of one
    pattern on a direction grid with solid-angle weights (0 on a side that does not radiate)."""
    below, above = half_space_weights(directions, weights)
    down, up = (float(np.sum(intensity * part)) if radiates else 0.0
                for part, radiates in zip((below, above), stack.radiating))
    return {'radiated_power_down': down, 'radiated_power_up': up, 'radiated_power': down + up}


# ---- the exterior of a far-field feature ----
def exterior_face_problems(kinds, exterior, closed_walls=True) -> list:
    """[(face, kind, text)] of the outer faces {'x_lo': kind, ...} a FarFieldExterior cannot radiate through. x / y:
    cpml or a mirror (closed_walls False: pec / pmc walls too, beside open planes); z: cpml or, with the layers read
    from the materials, pec (a conducting ground plane), a mirror only with a homogeneous background."""
    problems = []
    for face, kind in kinds.items():
        if kind == 'cpml':
            continue
        if kind == 'periodic':
            text = 'the neighbour cells radiate too (no array factor, no Floquet orders); make it cpml'
        elif kind in MIRROR_TYPES_3D:
            if face[0] != 'z' or exterior.background == 'homogeneous':
                continue
            text = ('it would mirror the layers as well; a layered exterior works with mirrors normal to x and y only: '
                    'model the full height')
        elif face[0] == 'z':
            if kind == 'pec' and exterior.background == 'materials':
                continue
            text = ('light must leave through it; make it cpml' if kind != 'pec' else
                    "a conducting ground plane belongs to the layers: set background to 'materials', or make it cpml")
        else:
            if not closed_walls:
                continue
            text = 'light must leave through it; make it cpml or a mirror face'
        problems.append((face, kind, text))
    return problems


@dataclass(frozen=True)
class FarFieldExterior:
    """What a far-field feature assumes outside its surface: surface (SURFACES), background (BACKGROUNDS), the explicit
    layers of 'layers' (heights [m] ascending, refractive indices n and extinctions k bottom to top, eps_r = (n -
    j k)^2) and an optional collecting cone: numerical aperture cone_na (0: none) about the axis cone_theta, cone_phi
    [rad]."""
    surface: str = 'box'
    background: str = 'homogeneous'
    layer_heights: tuple = ()
    layer_indices: tuple = ()
    layer_extinctions: tuple = ()
    cone_na: float = 0.0
    cone_theta: float = 0.0
    cone_phi: float = 0.0

    def __post_init__(self):
        if self.surface not in SURFACES:
            raise ValueError(f'far field: surface must be one of {SURFACES}, got {self.surface!r}')
        if self.background not in BACKGROUNDS:
            raise ValueError(f'far field: background must be one of {BACKGROUNDS}, got {self.background!r}')
        if self.background == 'layers':
            explicit_stack_values(self.layer_heights, self.layer_indices, self.layer_extinctions)
        if not self.cone_na >= 0.0:
            raise ValueError(f'far field: cone_na must be >= 0, got {self.cone_na!r}')

    @property
    def layered(self) -> bool:
        """The powers come from the two half-space patterns (else from the flux through one closed surface)."""
        return self.surface != 'box' or self.background != 'homogeneous'

    @property
    def extended(self) -> bool:
        """The layered path computes the result (else the homogeneous transform as before)."""
        return self.layered or self.cone_na > 0.0

    def explicit(self) -> tuple:
        """(heights, eps_r) of the given layers (explicit_stack_values)."""
        return explicit_stack_values(self.layer_heights, self.layer_indices, self.layer_extinctions)

    def cone_half_angle(self, stack) -> float:
        """Half angle [rad] of the cone in the half space it points into, asin(NA / n) (0 without radiation there);
        ValueError when it does not fit into that half space."""
        up = math.cos(self.cone_theta) >= 0.0
        index = stack.half_space(up)[0]
        if not math.isfinite(index):
            return 0.0
        if self.cone_na > index:
            raise ValueError(f'far field: cone_na {self.cone_na:g} is larger than the index {index:.4g} of the '
                             f"{'upper' if up else 'lower'} half space")
        half_angle = math.asin(self.cone_na / index)
        tilt = self.cone_theta if up else math.pi - self.cone_theta
        if tilt + half_angle > 0.5 * math.pi + 1e-9:
            raise ValueError(f'far field: the cone (axis {math.degrees(self.cone_theta):.4g} degrees from +z, half '
                             f'angle {math.degrees(half_angle):.4g} degrees) reaches below the horizon')
        return half_angle

    def cone_power(self, stack, omega, extent, intensity) -> tuple:
        """(power in the cone, half angle [rad], '' or a warning): the integral of intensity(directions) (n,) over the
        cone; extent [m] of the radiating surface sets the number of directions."""
        half_angle = self.cone_half_angle(stack)
        if half_angle == 0.0:
            return 0.0, half_angle, ''
        index = stack.half_space(math.cos(self.cone_theta) >= 0.0)[0]
        directions, weights, resolved = cone_grid(self.cone_theta, self.cone_phi, half_angle,
                                                  float(omega) / C0 * index * extent)
        text = '' if resolved else (f'cone_power uses {len(weights)} directions, fewer than the finest lobes a surface '
                                    f'{extent * 1e6:.3g} um wide can make need: it may be off for a wide emitter')
        return float(np.sum(intensity(directions) * weights)), half_angle, text


POWER_BALANCE = ('radiated_power = radiated_power_up + radiated_power_down (pattern integrals). surface_power, the '
                 'flux through the surface, is larger by the power guided along the layers and by the absorption in '
                 'lossy layers outside the surface; the grid error is in the difference too.')
PLANE_POWER_BALANCE = ('radiated_power = radiated_power_up + radiated_power_down (pattern integrals of the two '
                       'planes). surface_power is the flux through the planes: the two agree up to grid error and the '
                       'power in evanescent and cut-off parts. Power that leaves through the open sides (guides, slab '
                       'modes, flat angles) is in neither.')


def stack_result_keys(stacks) -> dict:
    """Result entries describing the stacks of the wavelengths (one LayerStack each): the indices of the half spaces
    (NaN: no radiation there), the interfaces and eps_r of the first one and how to read the power balance."""
    first = stacks[0]
    return {'index_below': np.array([stack.half_space(False)[0] for stack in stacks]),
            'index_above': np.array([stack.half_space(True)[0] for stack in stacks]),
            'layer_heights': np.array(first.interfaces), 'layer_eps_r_re': first.eps_r.real.copy(),
            'layer_eps_r_im': first.eps_r.imag.copy(),
            'power_balance': POWER_BALANCE if first.planes is None else PLANE_POWER_BALANCE}
