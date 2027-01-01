"""Interface roughness scattering loss of cross-section modes (em_modes feature 'roughness_loss'): the volume-current
(Payne-Lacey / Marcuse) radiation of the polarisation a rough wall adds, from the solved mode's fields on the walls of
the selected domains into a homogeneous cladding, the symmetric-slab closed form, the monitor and its result; host
numpy (scipy inside functions)."""
# Model (help of the feature): a wall of the selected domains moves by f(z) along its outward normal, f a stationary
# random process of variance sigma^2 and autocorrelation R(u) (exponential sigma^2 exp(-|u| / L_c) or gaussian sigma^2
# exp(-u^2 / L_c^2)), the same f over the whole wall (vertical striations), independent between walls. To first order
# the moved shell is a sheet of dipoles per unit area (Johnson et al., PRE 65 066611, 2002: the normal component through
# the continuous D)
#   p / eps0 = f [ (eps_in - eps_out) E_t + (eps_in - eps_out) / (eps_in eps_out) D_n / eps0 ]      (per component)
# with the unperturbed mode's fields on the wall (tangential E averaged to the face, normal D = face eps x E_n of the
# Yee face). Radiated into a homogeneous medium of index n_c (k = n_c k0, eta = eta0 / n_c; the core and other layers
# are ignored for the scattered light, Payne-Lacey's and Marcuse's approximation), the power per unit guide length is
#   P / L = eta k^2 omega^2 / (32 pi^2) int_0^pi sin(theta) dtheta int_0^2pi dphi |r x A|^2 R~(beta - k cos theta)
#   A(theta, phi) = sum_i p_i l_i exp(j k sin(theta) (cos(phi) x_i + sin(phi) y_i))      (l_i: face length)
# (far field of the dipole line, the z integral of f exp(-j beta z) giving the spectral density R~(Omega) = int R(u)
# exp(-j Omega u) du: 2 sigma^2 L_c / (1 + L_c^2 Omega^2) exponential, sqrt(pi) sigma^2 L_c exp(-L_c^2 Omega^2 / 4)
# gaussian). A wall spanning a periodic axis of period L is infinite: the sum over periods leaves the order q = 0 (the
# others are evanescent while 2 pi / L > k, which is required), giving per period
#   P / L = eta k omega^2 / (16 pi L) int_0^pi dtheta R~(beta - k cos theta) sum_+- |r_+- x A_+-|^2
# with r_+- the two directions normal to the periodic axis. alpha = sum_walls (P / L) / P_mode (power, 1/m). For the TE
# mode of a symmetric slab this is exactly the Payne-Lacey form alpha = phi^2(d) (n1^2 - n2^2)^2 k0^3 / (4 pi n_eff)
# int_0^pi R~(beta - n2 k0 cos theta) dtheta per rough interface (payne_lacey_slab_loss; Payne and Lacey, Opt. Quantum
# Electron. 26, 977 (1994), with the exact TE mode power n_eff where they write n1).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0, ETA0
from ...core.model_check import model_check_of
from .cross_section_modes import to_centres

BEND_MESSAGE = 'roughness_loss is computed for straight guides only: set bend_radius 0'
BEND_CONSEQUENCE = ('the fields of the bent mode on its walls enter the straight-guide radiation formula. The shift '
                    'of the mode toward the outer wall counts, the curved path of the walls does not: a relative error '
                    'of about the distance of the walls from bend_reference_x / bend_radius. The radiation loss of the '
                    'bend itself is not in this number (see loss_db_per_cm)')
AUTOCORRELATIONS = ('exponential', 'gaussian')
WALL_SETS = ('vertical', 'horizontal', 'all')   # normals x, y, both (the chip plane is xz, y vertical)
_WALL_NORMALS = {'vertical': (0,), 'horizontal': (1,), 'all': (0, 1)}
ROUGHNESS_COLUMNS = ('mode_number', 'n_eff', 'roughness_loss_db_per_cm', 'roughness_alpha')
ROUGHNESS_UNITS = ('1', '1', 'dB/cm', '1/m')
_DB_PER_NEPER_POWER = 10.0 / math.log(10.0)   # dB of a power attenuation coefficient alpha [1/m] per metre
_EVANESCENT_POWER = 1e-3        # |mode power| [W] below which the mode is evanescent (NaN loss)
_UNIFORM_CLADDING_RTOL = 1e-6   # outer cell eps (all three components, all faces) equal to this: one cladding index
_MAX_ANGLE_NODES = 8192         # theta / phi quadrature nodes beyond which the wall is refused (raise, never truncate)
_CHUNK_ENTRIES = 2_000_000      # complex phase entries per theta chunk (32 MB)


def roughness_spectrum(spatial_frequency, sigma, correlation_length, autocorrelation):
    """Power spectral density R~(Omega) [m^3] = int R(u) exp(-j Omega u) du of an exponential (2 sigma^2 L_c / (1 +
    L_c^2 Omega^2)) or gaussian (sqrt(pi) sigma^2 L_c exp(-L_c^2 Omega^2 / 4)) autocorrelation; Omega [1/m]."""
    omega = np.asarray(spatial_frequency, dtype=np.float64)
    sigma, length = float(sigma), float(correlation_length)
    if autocorrelation == 'exponential':
        return 2.0 * sigma ** 2 * length / (1.0 + (length * omega) ** 2)
    if autocorrelation == 'gaussian':
        return math.sqrt(math.pi) * sigma ** 2 * length * np.exp(-0.25 * (length * omega) ** 2)
    raise ValueError(f"autocorrelation must be one of {', '.join(AUTOCORRELATIONS)}, got {autocorrelation!r}")


def _check_roughness(sigma, correlation_length, autocorrelation):
    """ValueError unless sigma >= 0 and L_c > 0 are finite [m] and the autocorrelation is known."""
    if not (math.isfinite(float(sigma)) and float(sigma) >= 0.0):
        raise ValueError(f'rms roughness sigma must be finite and >= 0 [m], got {sigma!r}')
    if not (math.isfinite(float(correlation_length)) and float(correlation_length) > 0.0):
        raise ValueError(f'correlation length must be finite and > 0 [m], got {correlation_length!r}')
    if autocorrelation not in AUTOCORRELATIONS:
        raise ValueError(f"autocorrelation must be one of {', '.join(AUTOCORRELATIONS)}, got {autocorrelation!r}")


# ---- symmetric slab closed form ----
def payne_lacey_slab_loss(wavelength, thickness, core_index, cladding_index, sigma, correlation_length,
                          autocorrelation='exponential', interfaces=2) -> dict:
    """Closed form of the TE0 mode (E parallel to the interfaces) of a lossless symmetric slab [m, 1]: alpha =
    interfaces x phi^2(d) (n1^2 - n2^2)^2 k0^3 / (4 pi n_eff) int_0^pi R~(beta - n2 k0 cos theta) dtheta (module
    header), phi^2(d) = |E(edge)|^2 / int |E|^2 dx of the exact mode; returns n_eff, edge_field_squared [1/m], alpha
    [1/m], loss_db_per_cm. The dispersion relation x tan x = sqrt(V^2 - x^2) is solved by bisection to round-off."""
    _check_roughness(sigma, correlation_length, autocorrelation)
    k0 = 2.0 * math.pi / float(wavelength)
    n1, n2 = float(core_index), float(cladding_index)
    if not (n1 > n2 > 0.0 and float(thickness) > 0.0):
        raise ValueError(f'payne_lacey_slab_loss needs core_index > cladding_index > 0 and thickness > 0, got '
                         f'{core_index!r}, {cladding_index!r}, {thickness!r}')
    half = 0.5 * float(thickness)
    v_number = k0 * half * math.sqrt(n1 ** 2 - n2 ** 2)
    low, high = 0.0, min(0.5 * math.pi, v_number)
    for _ in range(200):
        x = 0.5 * (low + high)
        if x * math.tan(x) - math.sqrt(max(v_number ** 2 - x ** 2, 0.0)) < 0.0:
            low = x
        else:
            high = x
    x = 0.5 * (low + high)
    kappa, gamma = x / half, math.sqrt(v_number ** 2 - x ** 2) / half
    n_eff = math.sqrt(n1 ** 2 - (kappa / k0) ** 2)
    norm = half + math.sin(2.0 * x) / (2.0 * kappa) + math.cos(x) ** 2 / gamma   # int |E|^2 dx, E = cos(kappa x) inside
    edge = math.cos(x) ** 2 / norm
    from scipy.integrate import quad
    beta = n_eff * k0
    integral, _error = quad(lambda angle: float(roughness_spectrum(beta - n2 * k0 * math.cos(angle), sigma,
                                                                   correlation_length, autocorrelation)),
                            0.0, math.pi, limit=400, epsabs=0.0, epsrel=1e-12)
    alpha = int(interfaces) * edge * (n1 ** 2 - n2 ** 2) ** 2 * k0 ** 3 / (4.0 * math.pi * n_eff) * integral
    return {'n_eff': n_eff, 'edge_field_squared': edge, 'alpha': alpha,
            'loss_db_per_cm': _DB_PER_NEPER_POWER * alpha / 100.0}


# ---- walls of a cell mask ----
@dataclass(frozen=True, eq=False)
class WallFaces:
    """One wall: Yee faces between inner and outer cells along normal_axis (0: x-normal, 1: y-normal), one run along
    the other axis at a fixed face index; lo / hi cell indices along the normal (hi wraps on a periodic axis), the
    tangential cell indices, inner_lo (the inner cell is the lo one), face centres (n, 2) [m], lengths (n,) [m] and
    period [m] when the run spans a periodic axis (None: a finite wall)."""
    normal_axis: int
    lo: int
    hi: int
    cells: np.ndarray
    inner_lo: bool
    positions: np.ndarray
    lengths: np.ndarray
    period: float | None


def _runs(flags):
    """[(start, stop)] of the True runs of a 1D bool array."""
    padded = np.concatenate(([0], np.asarray(flags, dtype=np.int8), [0]))
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def wall_faces(mask, edges, centres, widths, window, periodic, walls='vertical', pec=None,
               owner='roughness_loss') -> list:
    """WallFaces of the host bool (nx, ny) cell mask inside the physical window (both cells of a face in it) on the
    normals of `walls` (WALL_SETS); full grid edges / centres / widths per axis [m] (Domain coordinates), periodic =
    (x, y). A run touching both ends of a periodic tangential axis wraps (one wall); covering it whole, it spans the
    period. ValueError (naming the feature `owner`) for a face next to a pec cell (a wall of metal is not modelled)."""
    if walls not in WALL_SETS:
        raise ValueError(f"walls must be one of {', '.join(WALL_SETS)}, got {walls!r}")
    mask = np.asarray(mask, dtype=bool)
    result = []
    for axis in _WALL_NORMALS[walls]:
        other = 1 - axis
        inside = mask if axis == 0 else mask.T
        blocked = None if pec is None else (np.asarray(pec, dtype=bool) if axis == 0 else np.asarray(pec, dtype=bool).T)
        n_normal, n_tangential = inside.shape
        lo = np.arange(n_normal) if periodic[axis] else np.arange(n_normal - 1)
        hi = (lo + 1) % n_normal
        normal_window, tangential_window = window[axis], window[other]
        in_window = ((lo >= normal_window.start) & (lo < normal_window.stop)
                     & (hi >= normal_window.start) & (hi < normal_window.stop))
        tangential_ok = np.zeros(n_tangential, dtype=bool)
        tangential_ok[tangential_window] = True
        period = float(np.sum(widths[other])) if periodic[other] else None
        for row in np.flatnonzero(in_window):
            low_cell, high_cell = int(lo[row]), int(hi[row])
            differs = (inside[low_cell] != inside[high_cell]) & tangential_ok
            if not np.any(differs):
                continue
            if blocked is not None and np.any(differs & (blocked[low_cell] | blocked[high_cell])):
                raise ValueError(f'{owner}: a wall of the selected domains borders a pec_domain cell; '
                                 'a wall of metal is not modelled (select only dielectric interfaces)')
            for inner_lo in (True, False):
                flags = differs & (inside[low_cell] if inner_lo else inside[high_cell])
                runs = _runs(flags)
                if not runs:
                    continue
                wrap = (periodic[other] and len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == n_tangential)
                groups = [np.arange(start, stop) for start, stop in runs]
                spans = [None] * len(groups)
                if len(runs) == 1 and periodic[other] and runs[0] == (0, n_tangential):
                    spans[0] = period
                shifts = [np.zeros(len(group)) for group in groups]
                if wrap:   # the first run continues the last one across the periodic wrap
                    groups[-1] = np.concatenate((groups[-1], groups[0]))
                    shifts[-1] = np.concatenate((shifts[-1], np.full(len(groups[0]), period)))
                    groups, shifts, spans = groups[1:], shifts[1:], spans[1:]
                for cells, shift, span in zip(groups, shifts, spans):
                    normal_position = float(edges[axis][low_cell + 1])
                    tangential = np.asarray(centres[other], dtype=np.float64)[cells] + shift
                    positions = np.empty((cells.size, 2))
                    positions[:, axis] = normal_position
                    positions[:, other] = tangential
                    result.append(WallFaces(normal_axis=axis, lo=low_cell, hi=high_cell, cells=cells,
                                            inner_lo=inner_lo, positions=positions,
                                            lengths=np.asarray(widths[other], dtype=np.float64)[cells], period=span))
    return result


def _at_wall(values, wall, widths, eps, periodic) -> np.ndarray:
    """(n,) a field continuous at the wall with a kink there, from its (n_normal, n_tangential) centre values: the
    linear extrapolation from either side (its next cell of the same eps; else the near value), averaged."""
    total = np.zeros(wall.cells.size, dtype=np.complex128)
    for near, step in ((wall.lo, -1), (wall.hi, 1)):
        beyond = near + step
        value = values[near, wall.cells]
        if periodic or 0 <= beyond < len(widths):
            beyond %= len(widths)
            slope = (value - values[beyond, wall.cells]) * widths[near] / (widths[near] + widths[beyond])
            value = value + np.where(eps[near, wall.cells] == eps[beyond, wall.cells], slope, 0.0)
        total += 0.5 * value
    return total


def wall_fields(wall, mode, point_materials, periodic, wrap_factors=(1.0, 1.0), extrapolated=False) -> tuple:
    """Complex fields of a CrossSectionMode on the faces of a WallFaces: normal D / eps0 (n,), E along the wall in the
    cross-section (n,), E_z (n,), and the (n, 3) eps (xx, yy, zz) of the inner and of the outer cells. The last two
    fields: the mean of the cells on both sides, first order where the field has a kink (E_z, p modes); extrapolated:
    to the wall from each side (needs Bloch k = 0)."""
    axis = wall.normal_axis
    cells = wall.cells

    def along(array):   # (n_normal, n_tangential) view of an (nx, ny) array
        return array if axis == 0 else array.T

    normal_name, tangential_name = ('ex', 'ey') if axis == 0 else ('ey', 'ex')
    face_eps = point_materials.eps_x_faces if axis == 0 else point_materials.eps_y_faces
    normal_field = along(getattr(mode, normal_name))[wall.lo, cells]
    normal_d = along(face_eps)[wall.lo, cells] * normal_field
    tangential_centres = to_centres(getattr(mode, tangential_name), 1 - axis, bool(periodic[1 - axis]),
                                    wrap_factors[1 - axis])
    if extrapolated:
        widths = point_materials.dx_cells if axis == 0 else point_materials.dy_cells
        tangential, along_z = (_at_wall(along(values), wall, widths, along(point_materials.cell_eps_zz),
                                        bool(periodic[axis])) for values in (tangential_centres, mode.ez))
    else:
        tangential, along_z = (0.5 * (along(values)[wall.lo, cells] + along(values)[wall.hi, cells])
                               for values in (tangential_centres, mode.ez))
    cell_eps = (point_materials.cell_eps_xx, point_materials.cell_eps_yy, point_materials.cell_eps_zz)
    inner, outer = (wall.lo, wall.hi) if wall.inner_lo else (wall.hi, wall.lo)
    eps_in, eps_out = (np.stack([along(values)[side, cells] for values in cell_eps], axis=1)
                       for side in (inner, outer))
    return normal_d, tangential, along_z, eps_in, eps_out


def wall_dipoles(wall, mode, point_materials, periodic, wrap_factors=(1.0, 1.0)):
    """(dipoles (n, 3) complex [C/m per m of wall displacement]: eps0 l (delta eps_t E_t, delta eps_n / (eps_in eps_out)
    D_n) in x, y, z, outer eps (n, 3) complex (xx, yy, zz)) of a WallFaces on a CrossSectionMode with its solve's
    ModePointMaterials (module header)."""
    axis = wall.normal_axis
    normal_d, tangential, along_z, eps_in, eps_out = wall_fields(wall, mode, point_materials, periodic, wrap_factors)
    step, scale = eps_in - eps_out, EPS0 * wall.lengths
    dipoles = np.empty((wall.cells.size, 3), dtype=np.complex128)
    dipoles[:, axis] = scale * step[:, axis] / (eps_in[:, axis] * eps_out[:, axis]) * normal_d
    dipoles[:, 1 - axis] = scale * step[:, 1 - axis] * tangential
    dipoles[:, 2] = scale * step[:, 2] * along_z
    return dipoles, eps_out


def wall_radiated_power(wall, dipoles, omega, beta, cladding_index, sigma, correlation_length, autocorrelation):
    """Power per unit guide length [W/m] the dipoles (n, 3) of one wall radiate into the cladding (module header: finite
    wall or one spanning a periodic axis); Gauss-Legendre in theta, the trapezoid rule in phi, node counts from k, the
    wall extent and L_c; ValueError for a period admitting propagating diffraction orders or a wall too large to
    sample."""
    k = float(cladding_index) * float(omega) / C0
    eta = ETA0 / float(cladding_index)
    positions = wall.positions - wall.positions.mean(axis=0)
    extent = float(np.max(np.hypot(positions[:, 0], positions[:, 1]), initial=0.0))
    n_theta = 64 + int(math.ceil(2.0 * k * extent)) + int(math.ceil(16.0 * k * float(correlation_length)))
    if n_theta > _MAX_ANGLE_NODES:
        raise ValueError(f'roughness_loss: {n_theta} polar angles needed (wall extent {extent:.3g} m, correlation '
                         f'length {correlation_length:.3g} m at k = {k:.4g} 1/m) exceed {_MAX_ANGLE_NODES}')
    nodes, weights = np.polynomial.legendre.leggauss(n_theta)
    theta = 0.5 * math.pi * (nodes + 1.0)
    weights = 0.5 * math.pi * weights
    spectrum = roughness_spectrum(float(beta) - k * np.cos(theta), sigma, correlation_length, autocorrelation)
    if wall.period is not None:
        if 2.0 * math.pi / wall.period <= k:
            raise ValueError(f'roughness_loss: a wall spans the periodic axis of period {wall.period:.4g} m >= '
                             f'lambda / n_cladding = {2.0 * math.pi / k:.4g} m, so higher diffraction orders would '
                             'radiate (not modelled); use a shorter period (a uniform slab needs only a few cells)')
        span_axis = 1 - wall.normal_axis
        if span_axis == 1:   # x-normal wall along y: directions phi = 0, pi
            in_plane = np.array([[1.0, 0.0], [-1.0, 0.0]])
        else:                # y-normal wall along x: phi = +-pi / 2
            in_plane = np.array([[0.0, 1.0], [0.0, -1.0]])
        total = 0.0
        sines = np.sin(theta)
        for direction in in_plane:
            radial = sines[:, None] * direction[None, :]                            # (n_theta, 2)
            phases = np.exp(1j * k * radial @ positions.T)                          # (n_theta, n)
            amplitude = phases @ dipoles                                            # (n_theta, 3)
            unit = np.column_stack((radial, np.cos(theta)))
            power = (np.sum(np.abs(amplitude) ** 2, axis=1)
                     - np.abs(np.sum(unit * amplitude, axis=1)) ** 2)
            total += float(np.sum(weights * spectrum * power))
        return eta * k * float(omega) ** 2 / (16.0 * math.pi * wall.period) * total
    n_phi = 32 + 4 * int(math.ceil(k * extent))
    if n_phi > _MAX_ANGLE_NODES:
        raise ValueError(f'roughness_loss: {n_phi} azimuths needed (wall extent {extent:.3g} m) exceed '
                         f'{_MAX_ANGLE_NODES}')
    phi = 2.0 * math.pi * np.arange(n_phi) / n_phi
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    chunk = max(1, _CHUNK_ENTRIES // max(n_phi * positions.shape[0], 1))
    total = 0.0
    for start in range(0, n_theta, chunk):
        part = slice(start, min(start + chunk, n_theta))
        sines, cosines = np.sin(theta[part]), np.cos(theta[part])
        unit = np.stack((sines[:, None] * cos_phi[None, :], sines[:, None] * sin_phi[None, :],
                         np.broadcast_to(cosines[:, None], (sines.size, n_phi))), axis=-1)   # (t, phi, 3)
        phases = np.exp(1j * k * (unit[..., 0, None] * positions[:, 0] + unit[..., 1, None] * positions[:, 1]))
        amplitude = phases @ dipoles                                                        # (t, phi, 3)
        power = np.sum(np.abs(amplitude) ** 2, axis=-1) - np.abs(np.sum(unit * amplitude, axis=-1)) ** 2
        total += float(np.sum(weights[part] * sines * spectrum[part] * power.sum(axis=1)))
    total *= 2.0 * math.pi / n_phi
    return eta * k ** 2 * float(omega) ** 2 / (32.0 * math.pi ** 2) * total


def cladding_index_of(outer_eps):
    """sqrt(Re eps) of the outer cells of every wall face (complex (n, 3) eps xx, yy, zz) when they agree to
    _UNIFORM_CLADDING_RTOL; ValueError otherwise (the feature then needs cladding_index)."""
    values = np.asarray(outer_eps, dtype=np.complex128)
    mean = complex(np.mean(values))
    if mean.real <= 0.0 or np.max(np.abs(values - mean)) > _UNIFORM_CLADDING_RTOL * abs(mean):
        raise ValueError('roughness_loss: the cells outside the selected walls differ in permittivity (e.g. air above, '
                         'oxide below, or an anisotropic cladding): set cladding_index, the index of the medium the '
                         'scattered light radiates into (one value: the model ignores layered claddings)')
    return math.sqrt(mean.real)


def mode_roughness_alpha(mode, point_materials, walls, periodic, sigma, correlation_length, autocorrelation,
                         cladding_index=None, wrap_factors=(1.0, 1.0)):
    """(alpha [1/m] power attenuation of a CrossSectionMode from the uncorrelated walls (WallFaces list), the cladding
    index used); NaN for an evanescent mode; ValueError without walls or for a mirror-cut mode."""
    if not walls:
        raise ValueError('roughness_loss: the selected domains have no wall of the chosen orientation inside the '
                         'window (an interface with another material)')
    if float(mode.mirror_factor) != 1.0:
        raise ValueError('roughness_loss needs the whole cross-section: the mode is cut by mirror faces')
    parts = [wall_dipoles(wall, mode, point_materials, periodic, wrap_factors) for wall in walls]
    index = (cladding_index_of(np.concatenate([outer for _, outer in parts])) if cladding_index is None
             else float(cladding_index))
    if abs(float(mode.power)) < _EVANESCENT_POWER:
        return math.nan, index
    beta = complex(mode.beta).real
    radiated = sum(wall_radiated_power(wall, dipoles, mode.omega, beta, index, sigma, correlation_length,
                                       autocorrelation) for wall, (dipoles, _outer) in zip(walls, parts))
    return radiated / abs(float(mode.power)), index


class RoughnessLossMonitor:
    """Roughness loss of every mode of the last solve on the walls of a host bool (nx, ny) cell mask: sigma [m],
    correlation_length [m], autocorrelation, walls (WALL_SETS), cladding_index (None: from the outer cells)."""

    def __init__(self, cell_mask, sigma, correlation_length, autocorrelation='exponential', walls='vertical',
                 cladding_index=None, model_check=None):
        _check_roughness(sigma, correlation_length, autocorrelation)
        if walls not in WALL_SETS:
            raise ValueError(f"roughness_loss walls must be one of {', '.join(WALL_SETS)}, got {walls!r}")
        if cladding_index is not None and not (math.isfinite(float(cladding_index)) and float(cladding_index) > 0.0):
            raise ValueError(f'roughness_loss cladding_index must be finite and > 0, got {cladding_index!r}')
        self.mask = np.asarray(cell_mask, dtype=bool)
        self.sigma, self.correlation_length = float(sigma), float(correlation_length)
        self.autocorrelation, self.walls = autocorrelation, walls
        self.cladding_index = None if cladding_index is None else float(cladding_index)
        self._model_check = model_check   # of a bent guide (None: the domain's)
        self._walls = None      # WallFaces list (geometry of the mask, built at the first record)
        self.rows = None
        self.omega = None
        self.used_cladding_index = math.nan

    def record(self, physics):
        """Rows of the last solve (ROUGHNESS_COLUMNS); ValueError for mirror faces or a Bloch phase;
        model_check decides on a bend."""
        bc = physics.boundary_config
        if bc.ghost_faces:
            raise ValueError(f"roughness_loss needs the whole cross-section: mirror faces {', '.join(bc.ghost_faces)} "
                             'would hide the walls beyond them')
        if bc.has_bloch_phase:
            raise ValueError('roughness_loss needs Bloch k = 0 (a wall spanning a periodic axis radiates in phase)')
        if physics.bend is not None:
            check = model_check_of(physics.domain) if self._model_check is None else self._model_check
            check.refuse(BEND_MESSAGE, BEND_CONSEQUENCE)
        periodic = (bool(bc.periodic_x), bool(bc.periodic_y))
        domain = physics.domain
        if self._walls is None:
            pec = None if physics.pec_cells is None else _host(physics.pec_cells)
            self._walls = wall_faces(self.mask, domain.cell_edges(), domain.cell_centers(), domain.cell_widths(),
                                     domain.physical_window(), periodic, self.walls, pec)
        point_materials = physics.point_materials()
        rows, index = [], math.nan
        for number, mode in enumerate(physics.modes, start=1):
            alpha, index = mode_roughness_alpha(mode, point_materials, self._walls, periodic, self.sigma,
                                                self.correlation_length, self.autocorrelation, self.cladding_index,
                                                physics.wrap_factors)
            rows.append([number, complex(mode.n_eff).real, _DB_PER_NEPER_POWER * alpha / 100.0, alpha])
        self.omega, self.rows, self.used_cladding_index = physics.solved_omega, rows, index


# host bytes per cell of one record: ModePointMaterials (six complex128 arrays) with the cross-section materials it is
# built from (~five), the tangential E collocated to the centres (one)
_RECORD_COMPLEX_PER_CELL = 12
_CHUNK_BYTES_PER_ENTRY = 48     # phase argument (float64, 2 terms + sum) and its complex exponential, per chunk entry


def roughness_loss_bytes(n_cells) -> list:
    """[(label, host bytes)] of one RoughnessLossMonitor record on a grid of n_cells (memory estimate)."""
    return [('roughness_loss permittivities of the E points (complex128)',
             _RECORD_COMPLEX_PER_CELL * 16 * int(n_cells)),
            ('roughness_loss radiation angle chunk (complex128 phases)', _CHUNK_BYTES_PER_ENTRY * _CHUNK_ENTRIES)]


def _host(array):
    """Host numpy copy of a run-backend array."""
    from ...core.backend import to_host
    return np.asarray(to_host(array))


def roughness_loss_result(monitor) -> dict:
    """'table' of a RoughnessLossMonitor (ROUGHNESS_COLUMNS, one row per mode); extras wavelength [m], cladding_index,
    n_walls, n_faces, sigma, correlation_length [m], autocorrelation; ValueError before the first solve."""
    if monitor.rows is None:
        raise ValueError('not solved yet: roughness_loss has no solve (run a mode_analysis or frequency_domain study)')
    walls = monitor._walls or []
    return {'kind': 'table', 'columns': list(ROUGHNESS_COLUMNS), 'units': list(ROUGHNESS_UNITS),
            'rows': [list(row) for row in monitor.rows], 'wavelength': float(2.0 * math.pi * C0 / monitor.omega),
            'cladding_index': float(monitor.used_cladding_index), 'n_walls': len(walls),
            'n_faces': int(sum(wall.cells.size for wall in walls)), 'sigma': monitor.sigma,
            'correlation_length': monitor.correlation_length, 'autocorrelation': monitor.autocorrelation}
