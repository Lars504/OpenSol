"""Gaussian and focused beam sources of em_fdtd_3d: the beam frame (tilt, azimuth, polarisation), the paraxial Gaussian
and the Debye (Richards-Wolf) focused fields at arbitrary points (host numpy; scipy inside the Debye integrals), the
mirror-parity and truncation rules, and BeamSource3D, the one-sided TFSF plane that injects them."""
# Conventions: exp(+j omega t) (a phasor A drives Re(-j A e^{j omega t}) = Re(A) s(t) + Im(A) quadrature(t), as the
# mode source), SI units, unit amplitude fields (the source scales them to its power).
#
# Frame. The source plane is normal to grid axis d (unit vector n); the beam leaves it toward sigma n (sigma = +1 for
# '+d', -1 for '-d'); (u, v) = mode_ports3d.port_axes(d) are the plane's axes (cyclic, so (u, v, d) is right-handed).
# With the tilt angle theta (from sigma n), the tilt azimuth phi (in the plane, from +u toward +v) and the
# polarisation angle psi (from the tilt plane):
#   a = cos(phi) u + sin(phi) v                  (tilt direction in the plane)
#   k = sin(theta) a + sigma cos(theta) n        (beam axis, the direction of travel)
#   e_s = -sin(phi) u + cos(phi) v               (normal to the tilt plane spanned by n and k)
#   e_p = cos(theta) a - sigma sin(theta) n      (in the tilt plane, normal to k)
#   pol = cos(psi) e_p + sin(psi) e_s,  e2 = k x pol
# (pol, e2, k) is right-handed; a point r has beam coordinates x_b = (r - f).pol, y_b = (r - f).e2, zeta = (r - f).k
# about the focus f (the waist centre). At tilt 0 and azimuth 0, psi = 0 puts E along +u and psi = 90 deg along +v.
#
# Paraxial Gaussian (waist radius w0 = 1/e field radius, k = n omega / C0 of the plane medium, z_R = k w0^2 / 2,
# q = zeta + j z_R, eta = eta0 sqrt(mu_r / eps_r)), with the first-order (Lax) longitudinal parts that make the
# field divergence-free to O(1 / (k w0)^2):
#   g = (j z_R / q) exp(-j k (x_b^2 + y_b^2) / (2 q)) exp(-j k zeta)   (|g| = w0 / w(zeta) exp(-rho^2 / w^2); Gouy
#                                                                      phase +atan(zeta / z_R))
#   E = g (pol - (x_b / q) k),   H = (g / eta) (e2 - (y_b / q) k)
# It solves Maxwell's equations to O(1 / (k w0)^2) (residual in the self-test em3d_beam_fields); below w0 ~ lambda / n
# use the focused profile, an exact superposition of plane waves.
#
# Focused (Debye / Richards-Wolf field of an aplanatic lens with a Gaussian pupil, physics.em.bor_focused_beam header:
# its integrals I00, I01, I02 at rho = sqrt(x_b^2 + y_b^2), d = zeta, sin(theta_max) = NA / n, fill factor f0), the
# pupil polarised along pol, in the frame (pol, e2, k) with phi_b = atan2(y_b, x_b):
#   E = (I00 + I02 cos 2 phi_b) pol + I02 sin 2 phi_b e2 + 2 j I01 cos phi_b k
#   H = [I02 sin 2 phi_b pol + (I00 - I02 cos 2 phi_b) e2 + 2 j I01 sin phi_b k] / eta
# (Novotny & Hecht eqs. 3.66 / 3.67 conjugated to exp(+j omega t)). Both profiles are real and positive at the focus.
#
# Injection (as mode_ports3d.ModeSource3D, a one-sided TFSF plane): cell layer c is the first total-field layer, the
# interface H layer is h = c - 1 ('+d') or c ('-d'), so the H edges at d = edges[h + 1] are scattered field. Window
# cells a, b along u, v; E_u / H_v sit at (u edge a + 1, v centre b), E_v / H_u at (u centre a, v edge b + 1); E at
# d = centre c, H at d = edges[h + 1]. Corrections (D = the dual spacing at the interface, w = width of cell c):
#   H_u -= db sigma E_v / D,  H_v += db sigma E_u / D   (from the incident E at t, the E time)
#   E_u += cb sigma H_v / w,  E_v -= cb sigma H_u / w   (from the incident H at t + dt / 2)
# Only the physical window's transverse cells are injected (nothing in the CPML), and the ghost cell of a lo mirror
# face: its edge samples lie on the mirror plane (the engine's mirror rows overwrite the rest of it; the samples on a
# hi mirror plane belong to the last window cell). The beam should have decayed at the window rim (rim level = largest
# tangential |E| on the rim over its peak on the plane; above RIM_WARN_LEVEL it warns: the cut beam still carries
# `power`, but its edge diffracts; rims on mirror faces do not count). The plane medium (eps, mu of the cell where the beam
# axis crosses layer c) must be lossless (losses warn) and uniform over the beam (warns otherwise) and should be
# isotropic (refused, or overridden (core.model_check): the beam of eps = sum_i pol_i^2 eps_i).
#
# Power: the flux a PlaneFlux3D at the interface would read from the incident field, i.e. the mean of the E of the two
# layers around the H plane times H, times cos(omega dt / 2) (the E / H half-step, as the mode source's flux factor),
# summed over the window (ghost cells at zero width, so samples on a mirror plane count their half dual cell; x 2 per
# transverse mirror face: the unfolded power). The source scales its unit field so
# that this is `power` at f0: a flux plane downstream in the lossless plane medium reads it (power_per_cw) up to the
# launch error. Profiles are evaluated at f0 only: the other frequencies of a gaussian pulse carry the f0 profile (the
# waist and focus drift with the wavelength by O(bandwidth)).
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import C0, DTYPE, ETA0
from ...core.model_check import model_check_of
from ..em.mode_ports import _quadrature_warnings
from .boundaries3d import AXES
from .mode_ports3d import _mode_port_pair_3d, _plane, plane_coefficients, plane_pair_launch, port_axes

BEAM_PROFILES = ('gaussian', 'focused')
RIM_WARN_LEVEL = 1e-2       # tangential |E| on the window rim / its peak on the plane: warn above
#                             (the truncation diffracts ~ the rim level's fraction of the field)
MAX_RAY_ANGLE_DEG = 80.0    # largest angle between the source normal and the beam's plane waves (tilt + spread)
PARAXIAL_SPREAD = 2.0       # gaussian spread angle = this x the far-field half-angle atan(lambda / (pi n w0))
SIGNIFICANT_LEVEL = 1e-3    # |E_t| / peak above which a plane cell counts as lit (uniform-medium check)
FOCUS_TOLERANCE = 1e-6      # x the cell width: a focus this close to a mirror plane lies on it
MIRROR_TOLERANCE = 1e-9     # direction cosines this close to 0 / 1 count as exact (mirror parity)
UNIFORM_TOLERANCE = 1e-6    # relative eps difference of the E components below which the medium is isotropic
VALIDATION_RIM_SAMPLES = 129     # samples per window rim side of the validation estimate
VALIDATION_GRID_SAMPLES = 41     # samples per axis of the coarse peak search of the validation estimate
# what an overridden refusal (core.model_check) runs instead, for the validation and the build
PERIODIC_BEAM_CONSEQUENCE = (
    'periodic faces across the beam make an array of beams, one per period, that interfere where they overlap; along '
    'the beam it wraps around and enters again behind the source plane, so the fields do not leave and a cw run keeps '
    'building up')
MIRROR_BEAM_CONSEQUENCE = (
    'the drawn part of the beam and its mirror image are launched together, with the field forced to the parity of the '
    'mirror on its plane; power is the sum of both, so this is not the one beam described')
RAY_ANGLE_CONSEQUENCE = (
    'the part of the beam that runs along the source plane or back through it is launched wrongly: it leaks to both '
    'sides, and the power, focus and shape of the beam are unreliable')
HOST_BYTES_PER_POINT = 216       # field evaluation: points (24) + E, H (96) + the six kept planes (96) per plane cell


def _unit(axis):
    vector = np.zeros(3)
    vector[axis] = 1.0
    return vector


@dataclass(frozen=True, eq=False)
class BeamFrame:
    """Beam axis k (direction of travel), pupil polarisation pol and e2 = k x pol (unit 3-vectors, grid x / y / z
    components) and the focus [m] (module header)."""
    k: np.ndarray
    pol: np.ndarray
    e2: np.ndarray
    focus: np.ndarray

    def coordinates(self, points):
        """(x_b, y_b, zeta) float64 (p,) beam coordinates of (p, 3) points [m]."""
        offsets = np.asarray(points, dtype=np.float64) - self.focus
        return offsets @ self.pol, offsets @ self.e2, offsets @ self.k


def beam_frame(normal_axis, sign, focus, tilt_deg=0.0, azimuth_deg=0.0, polarization_deg=0.0) -> BeamFrame:
    """BeamFrame of a beam leaving the plane normal to grid axis normal_axis toward sign (+1 / -1) x that axis, tilted
    by tilt_deg from it toward the in-plane azimuth azimuth_deg (from +u toward +v), E at polarization_deg from the
    tilt plane, focused at focus (x, y, z) [m] (module header); ValueError for a tilt outside [0, 90) deg."""
    tilt = math.radians(float(tilt_deg))
    if not 0.0 <= tilt < 0.5 * math.pi:
        raise ValueError(f'beam tilt_angle must lie in [0, 90) deg, got {tilt_deg!r}')
    sigma = 1.0 if sign > 0 else -1.0
    azimuth, psi = math.radians(float(azimuth_deg)), math.radians(float(polarization_deg))
    u, v = port_axes(int(normal_axis))
    n, eu, ev = _unit(int(normal_axis)), _unit(u), _unit(v)
    along = math.cos(azimuth) * eu + math.sin(azimuth) * ev
    k = math.sin(tilt) * along + sigma * math.cos(tilt) * n
    e_s = -math.sin(azimuth) * eu + math.cos(azimuth) * ev
    e_p = math.cos(tilt) * along - sigma * math.sin(tilt) * n
    pol = math.cos(psi) * e_p + math.sin(psi) * e_s
    focus = np.asarray(focus, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(focus)):
        raise ValueError(f'beam focus must be finite, got {tuple(focus)}')
    return BeamFrame(k=k, pol=pol, e2=np.cross(k, pol), focus=focus)


@dataclass(frozen=True, eq=False)
class BeamProfile:
    """Unit-amplitude beam of one kind in one homogeneous lossless medium (module header): wavenumber [rad/m],
    impedance [Ohm]; gaussian: waist [m]; focused: sin_max = NA / n and fill_factor."""
    kind: str
    frame: BeamFrame
    wavenumber: float
    impedance: float
    waist: float = None
    sin_max: float = None
    fill_factor: float = None

    @property
    def rayleigh_range(self) -> float:
        """z_R = k w0^2 / 2 [m] (gaussian only)."""
        return 0.5 * self.wavenumber * self.waist ** 2

    def spread_angle(self) -> float:
        """Half-angle [rad] of the beam's angular spectrum about its axis: PARAXIAL_SPREAD x atan(2 / (k w0))
        (gaussian), theta_max (focused)."""
        if self.kind == 'gaussian':
            return PARAXIAL_SPREAD * math.atan(2.0 / (self.wavenumber * self.waist))
        return math.asin(self.sin_max)

    def fields(self, points):
        """(E, H) complex128 (p, 3) of the unit beam at (p, 3) points [m], grid x / y / z components."""
        x_b, y_b, zeta = self.frame.coordinates(points)
        if self.kind == 'gaussian':
            return self._paraxial(x_b, y_b, zeta)
        return self._debye(x_b, y_b, zeta)

    def _paraxial(self, x_b, y_b, zeta):
        k, frame = self.wavenumber, self.frame
        q = zeta + 1j * self.rayleigh_range
        g = (1j * self.rayleigh_range / q) * np.exp(-1j * k * (x_b * x_b + y_b * y_b) / (2.0 * q) - 1j * k * zeta)
        electric = g[:, None] * (frame.pol[None, :] - (x_b / q)[:, None] * frame.k[None, :])
        magnetic = (g / self.impedance)[:, None] * (frame.e2[None, :] - (y_b / q)[:, None] * frame.k[None, :])
        return electric, magnetic

    def _debye(self, x_b, y_b, zeta):
        from ..em.bor_focused_beam import debye_integrals, debye_rule
        frame = self.frame
        rho = np.hypot(x_b, y_b)
        angle = np.arctan2(y_b, x_b)
        rule = debye_rule(self.wavenumber, self.sin_max, self.fill_factor, float(np.max(rho, initial=0.0)),
                          float(np.max(np.abs(zeta), initial=0.0)))
        integrals = debye_integrals(rule, self.wavenumber, rho, zeta, (0, 1, 2))
        i0, i1, i2 = integrals[0], integrals[1], integrals[2]
        cos2, sin2, cos1, sin1 = np.cos(2.0 * angle), np.sin(2.0 * angle), np.cos(angle), np.sin(angle)
        parts_e = (i0 + i2 * cos2, i2 * sin2, 2j * i1 * cos1)
        parts_h = (i2 * sin2 / self.impedance, (i0 - i2 * cos2) / self.impedance, 2j * i1 * sin1 / self.impedance)
        basis = (frame.pol, frame.e2, frame.k)
        electric = sum(part[:, None] * vector[None, :] for part, vector in zip(parts_e, basis))
        magnetic = sum(part[:, None] * vector[None, :] for part, vector in zip(parts_h, basis))
        return electric, magnetic


def beam_profile(kind, frame, omega, index, impedance, waist=None, numerical_aperture=None, fill_factor=None,
                 label='beam') -> BeamProfile:
    """BeamProfile of `kind` at omega [rad/s] in a medium of real index and impedance [Ohm]; ValueError for a missing or
    invalid waist (gaussian) / numerical_aperture or fill_factor (focused: NA < n)."""
    if kind not in BEAM_PROFILES:
        raise ValueError(f"{label}: profile must be one of {', '.join(BEAM_PROFILES)}, got {kind!r}")
    index = float(index)
    wavenumber = float(omega) / float(C0) * index
    if kind == 'gaussian':
        if waist is None or not (math.isfinite(float(waist)) and float(waist) > 0.0):
            raise ValueError(f'{label}: a gaussian beam needs a waist_radius > 0, got {waist!r}')
        return BeamProfile('gaussian', frame, wavenumber, float(impedance), waist=float(waist))
    from ..em.bor_focused_beam import aperture_sine
    if numerical_aperture is None or fill_factor is None:
        raise ValueError(f'{label}: a focused beam needs numerical_aperture and fill_factor')
    fill_factor = float(fill_factor)
    if not (math.isfinite(fill_factor) and fill_factor > 0.0):
        raise ValueError(f'{label}: fill_factor must be finite and > 0, got {fill_factor!r}')
    return BeamProfile('focused', frame, wavenumber, float(impedance),
                       sin_max=aperture_sine(numerical_aperture, index, label), fill_factor=fill_factor)


def ray_angle_issue(profile, frame, normal_axis, sign):
    """Problem text when the beam's plane waves reach MAX_RAY_ANGLE_DEG or more from the source plane normal (tilt plus
    spread_angle): part of it would run along the plane or back through it; else None."""
    normal = _unit(int(normal_axis)) * (1.0 if sign > 0 else -1.0)
    tilt = math.acos(max(-1.0, min(1.0, float(frame.k @ normal))))
    edge = math.degrees(tilt + profile.spread_angle())
    if edge < MAX_RAY_ANGLE_DEG:
        return None
    what = 'a narrow waist' if profile.kind == 'gaussian' else 'the numerical aperture'
    spread = math.degrees(profile.spread_angle())
    return (f'its tilt ({math.degrees(tilt):.3g} deg) plus its angular spread ({spread:.3g} deg, from {what}) reaches '
            f'{edge:.3g} deg from the source plane normal, at or above {MAX_RAY_ANGLE_DEG:g} deg: part of the beam '
            'would run along the plane; lower the tilt, widen the waist or lower the numerical aperture, or launch '
            'from a plane normal to another axis')


def paraxial_issue(profile):
    """Warning text when a gaussian waist is below one wavelength in the medium (the paraxial field errs by
    ~1 / (k w0)^2), else None."""
    if profile.kind != 'gaussian' or profile.wavenumber * profile.waist >= 2.0 * math.pi:
        return None
    return (f'waist_radius {profile.waist:.4g} m is below one wavelength in the medium '
            f'({2.0 * math.pi / profile.wavenumber:.4g} m): the paraxial Gaussian errs by ~1 / (k w0)^2 = '
            f'{1.0 / (profile.wavenumber * profile.waist) ** 2:.2g} and leaks backward; use the focused beam source '
            '(an exact angular spectrum) for tight foci')


def mirror_issue(frame, face, plane_sign, plane_coordinate, cell_width):
    """Problem text when the beam may not touch the transverse mirror face `face` ('x_lo', ...; plane at
    plane_coordinate [m], E parity plane_sign +1 symmetric / -1 antisymmetric), else None: the beam axis must lie in
    the mirror plane (focus on it, axis parallel to it) with E (pol) along its normal (antisymmetric) or in it
    (symmetric), so the beam has the face's parity (module header frame: e2 or pol is then the normal)."""
    axis = AXES.index(face[0])
    if abs(float(frame.k[axis])) > MIRROR_TOLERANCE:
        return (f'touches the {face} mirror plane, but its axis is not parallel to that plane (tilt toward {face[0]}): '
                'the mirrored beam would be a second, crossing beam; tilt within the mirror plane (tilt_azimuth) or '
                'make the face cpml')
    if abs(float(frame.focus[axis]) - float(plane_coordinate)) > FOCUS_TOLERANCE * float(cell_width):
        return (f'touches the {face} mirror plane at {face[0]} = {plane_coordinate:.6g} m, but its focus lies at '
                f'{face[0]} = {frame.focus[axis]:.6g} m: a mirrored structure needs the beam centred on the plane '
                f'(focus_{face[0]} = {plane_coordinate:.6g} m)')
    along = abs(float(frame.pol[axis]))
    if MIRROR_TOLERANCE < along < 1.0 - MIRROR_TOLERANCE:
        return (f'touches the {face} mirror plane with E neither along its normal nor in it: set polarization_angle so '
                f'that E is along {face[0]} (an antisymmetric face) or perpendicular to it (a symmetric face)')
    needed = -1 if along >= 1.0 - MIRROR_TOLERANCE else 1
    if int(plane_sign) != needed:
        wanted = 'antisymmetric' if needed < 0 else 'symmetric'
        return (f'has E {"along" if needed < 0 else "perpendicular to"} the normal of the {face} mirror plane, so the '
                f'face must be {wanted} (E mirror-{"odd" if needed < 0 else "even"} there)')
    return None


def rim_level(magnitude, open_sides):
    """Largest of `magnitude` (n_u, n_v) on its outer rows over its peak; open_sides: rims not counted
    ('u_lo', 'u_hi', 'v_lo', 'v_hi', e.g. mirror faces); 0 for a zero field."""
    peak = float(np.max(magnitude, initial=0.0))
    if not peak > 0.0:
        return 0.0
    rims = {'u_lo': magnitude[0, :], 'u_hi': magnitude[-1, :], 'v_lo': magnitude[:, 0], 'v_hi': magnitude[:, -1]}
    edge = max((float(np.max(values)) for side, values in rims.items() if side not in open_sides), default=0.0)
    return edge / peak


def estimated_rim_level(profile, normal_axis, plane_coordinate, bounds, open_sides,
                        rim_samples=VALIDATION_RIM_SAMPLES, grid_samples=VALIDATION_GRID_SAMPLES) -> float:
    """rim_level of |E| (all components) on the window rectangle bounds = ((u_lo, u_hi), (v_lo, v_hi)) [m] of the plane
    at plane_coordinate [m], from rim_samples per side and a grid_samples^2 peak search (plus the axis crossing point
    when it lies inside): the validation estimate of the build's check."""
    u, v = port_axes(int(normal_axis))
    (u_lo, u_hi), (v_lo, v_hi) = bounds
    along_u, along_v = np.linspace(u_lo, u_hi, rim_samples), np.linspace(v_lo, v_hi, rim_samples)
    grid_u, grid_v = np.meshgrid(np.linspace(u_lo, u_hi, grid_samples), np.linspace(v_lo, v_hi, grid_samples),
                                 indexing='ij')
    sides = {'u_lo': (np.full(rim_samples, u_lo), along_v), 'u_hi': (np.full(rim_samples, u_hi), along_v),
             'v_lo': (along_u, np.full(rim_samples, v_lo)), 'v_hi': (along_u, np.full(rim_samples, v_hi))}
    sets = [(grid_u.ravel(), grid_v.ravel())]
    crossing = _axis_crossing(profile.frame, normal_axis, plane_coordinate)
    if crossing is not None and u_lo <= crossing[u] <= u_hi and v_lo <= crossing[v] <= v_hi:
        sets.append((np.array([crossing[u]]), np.array([crossing[v]])))
    names = [side for side in sides if side not in open_sides]
    sets += [sides[side] for side in names]
    points = []
    for us, vs in sets:
        block = np.empty((us.size, 3))
        block[:, int(normal_axis)], block[:, u], block[:, v] = plane_coordinate, us, vs
        points.append(block)
    electric, _ = profile.fields(np.concatenate(points))
    magnitude = np.sqrt(np.sum(np.abs(electric) ** 2, axis=1))
    peak = float(np.max(magnitude, initial=0.0))
    if not peak > 0.0:
        return 0.0
    rim_start = sum(us.size for us, _ in sets[:len(sets) - len(names)])
    return float(np.max(magnitude[rim_start:], initial=0.0)) / peak


def _axis_crossing(frame, normal_axis, plane_coordinate):
    """Point [m] where the beam axis crosses the plane normal_axis = plane_coordinate (None when parallel to it)."""
    along = float(frame.k[int(normal_axis)])
    if abs(along) < MIRROR_TOLERANCE:
        return None
    return frame.focus + (float(plane_coordinate) - float(frame.focus[int(normal_axis)])) / along * frame.k


class BeamSource3D:
    """One-sided TFSF plane launching `power` [W] of a Gaussian or focused beam (BeamSpec-like `beam` dict: kind,
    frame, waist / numerical_aperture / fill_factor) toward sign x normal from cell layer `cell` (total field from it
    downstream) over the physical window's transverse cells; mirrors = {transverse side 'u_lo' ...: plane sign} of the
    mirror faces it touches (their rims do not count, power unfolded x 2 each); model_check: the ModelCheck of the ray
    angle (None: the domain's)."""

    def __init__(self, physics, normal_axis, cell, sign, beam, temporal, power, label, mirrors=None, model_check=None):
        if not hasattr(temporal, 'quadrature'):
            raise TypeError(f'{label} needs a gaussian or cw waveform (the complex profile needs the quadrature '
                            f'carrier), got {type(temporal).__name__}')
        if not float(power) > 0.0:
            raise ValueError(f'{label} power must be > 0 W, got {power!r}')
        if beam['kind'] not in BEAM_PROFILES:
            raise ValueError(f"{label}: profile must be one of {', '.join(BEAM_PROFILES)}, got {beam['kind']!r}")
        self.physics = physics
        self.label = label
        self._model_check = model_check_of(physics.domain) if model_check is None else model_check
        self.normal_axis = int(normal_axis)
        self.cell = int(cell)
        self.sign = 1 if sign > 0 else -1
        self.beam = dict(beam)
        self.temporal = temporal
        self.power = float(power)
        self.mirrors = dict(mirrors or {})
        self.h_layer = self.cell - 1 if self.sign > 0 else self.cell   # the interface H layer (scattered side)
        window = physics.domain.physical_window()
        u, v = port_axes(self.normal_axis)
        # window cells, from the ghost cell on a lo mirror side (its edge samples lie on the mirror plane)
        self.origin = tuple(window[axis].start - int(side in self.mirrors) for axis, side in ((u, 'u_lo'),
                                                                                              (v, 'v_lo')))
        self.extents = (window[u].stop - self.origin[0], window[v].stop - self.origin[1])
        self._omega = 2.0 * math.pi * float(temporal.f0)
        self.profile = None
        self.medium = None          # (index, impedance [Ohm]) of the last evaluation
        self.amplitude = None
        self.rim_level = None
        self.warnings = []
        self._key = None            # (eps, mu, dt) of the evaluated planes
        self._incident = None       # [(component, layer, coefficient key, re, im)] device float32 planes
        self._coefficients = {}
        self._launches = {}

    # ---- calibration ----
    def calibrate(self, engine):
        """Evaluate the beam planes in the plane medium until the first step (again only when that medium or dt
        changed), then refresh the live db / cb planes of the window."""
        if self._incident is None or engine.n_step == 0:
            self._evaluate(engine)
        self._coefficients = plane_coefficients(engine, self.normal_axis, self.cell, self.h_layer, self.origin,
                                                self.extents)
        self._launches = {}

    def _medium(self, engine, crossing_cell):
        """(eps, mu, losses) of the table entry of crossing_cell; ValueError for PEC, anisotropy through the domain's
        model_check (eps along the polarisation: exact for one along a principal axis)."""
        material = engine.material_id[tuple(crossing_cell)]
        eps_x, eps_y, eps_z, mu, sigma_e, sigma_m = (float(value) for value in to_host(engine.xp.stack([
            table[material] for table in (engine.table_eps_x, engine.table_eps_y, engine.table_eps_z, engine.table_mu,
                                          engine.table_sigma, engine.table_sigma_m)])))
        if min(eps_x, eps_y, eps_z) <= 0.0:
            raise ValueError(f'{self.label}: the cell where the beam axis crosses the source plane is a perfect '
                             'conductor; the beam needs a dielectric background there')
        if max(eps_x, eps_y, eps_z) - min(eps_x, eps_y, eps_z) > UNIFORM_TOLERANCE * max(eps_x, eps_y, eps_z):
            eps = float(np.dot(self.beam['frame'].pol ** 2, (eps_x, eps_y, eps_z)))
            model_check_of(self.physics.domain).refuse(
                f'{self.label}: the source plane medium is anisotropic (eps_xx, eps_yy, eps_zz = {eps_x:.6g}, '
                f'{eps_y:.6g}, {eps_z:.6g}); the beam is that of an isotropic medium: launch it from an isotropic '
                'layer',
                f'the beam is launched for the permittivity {eps:.6g} along its polarisation: right on its axis for a '
                'polarisation along x, y or z, but its spread and focus are those of an isotropic medium and the '
                'launch leaks', key=(self.label, 'anisotropic plane'))
            return eps, mu, (sigma_e, sigma_m)
        return eps_z, mu, (sigma_e, sigma_m)

    def _crossing_cell(self, edges):
        """Grid cell of layer `cell` where the beam axis crosses the source plane (clamped to the window)."""
        d = self.normal_axis
        u, v = port_axes(d)
        centres = 0.5 * (edges[d][self.cell] + edges[d][self.cell + 1])
        frame = self.beam['frame']
        crossing = _axis_crossing(frame, d, centres)
        cell = [0, 0, 0]
        cell[d] = self.cell
        for axis, first, count in ((u, self.origin[0], self.extents[0]), (v, self.origin[1], self.extents[1])):
            position = frame.focus[axis] if crossing is None else crossing[axis]
            index = int(np.searchsorted(edges[axis], position, side='right')) - 1
            cell[axis] = min(max(index, first), first + count - 1)
        return cell

    def _power_widths(self, widths):
        """Cell widths [m] along u and v for the power sum: the grid's, the ghost cells of mirror sides at 0."""
        window = self.physics.domain.physical_window()
        result = []
        for axis, side in zip(port_axes(self.normal_axis), 'uv'):
            values = np.array(widths[axis], dtype=np.float64)
            if f'{side}_lo' in self.mirrors:
                values[window[axis].start - 1] = 0.0
            if f'{side}_hi' in self.mirrors:
                values[window[axis].stop] = 0.0
            result.append(values)
        return result

    def _evaluate(self, engine):
        """Unit beam planes at the Yee positions (module header), power normalisation, rim and medium checks, then the
        four device incident planes (re / im)."""
        domain = self.physics.domain
        edges = domain.cell_edges()
        centres = domain.cell_centers()
        eps, mu, losses = self._medium(engine, self._crossing_cell(edges))
        key = (eps, mu, float(engine.dt))
        if key == self._key and self._incident is not None:
            return
        index, impedance = math.sqrt(eps * mu), float(ETA0) * math.sqrt(mu / eps)
        frame = self.beam['frame']
        profile = beam_profile(self.beam['kind'], frame, self._omega, index, impedance,
                               waist=self.beam.get('waist'), numerical_aperture=self.beam.get('numerical_aperture'),
                               fill_factor=self.beam.get('fill_factor'), label=self.label)
        issue = ray_angle_issue(profile, frame, self.normal_axis, self.sign)
        if issue is not None:
            # validation judges the vacuum beam: a medium of index < 1 spreads it further than what it saw
            check = self._model_check if index >= 1.0 else model_check_of(self.physics.domain)
            check.refuse(f'{self.label}: {issue}', RAY_ANGLE_CONSEQUENCE, key=(self.label, 'ray angle'))
        warnings = []
        paraxial = paraxial_issue(profile)
        if paraxial is not None:
            warnings.append(f'{self.label}: {paraxial}')
        if any(loss != 0.0 for loss in losses):
            warnings.append(f'{self.label}: the source plane medium is lossy (sigma_e / sigma_m '
                            f'{", ".join(f"{loss:.4g}" for loss in losses)}), but the beam is that of a lossless '
                            f'medium of index {index:.6g}: the launch leaks and its power is approximate')
        d, sigma = self.normal_axis, self.sign
        u, v = port_axes(d)
        (u0, v0), (n_u, n_v) = self.origin, self.extents
        widths = engine.widths
        cells_u, cells_v = np.arange(u0, u0 + n_u), np.arange(v0, v0 + n_v)
        face_u, face_v = edges[u][cells_u + 1], edges[v][cells_v + 1]
        centre_u, centre_v = centres[u][cells_u], centres[v][cells_v]
        e_height, upstream_height = centres[d][self.cell], centres[d][self.cell - sigma]
        h_height = edges[d][self.h_layer + 1]

        def plane(along_u, along_v, height, component):
            """Unit (E, H) components (axes `component`) on the (n_u, n_v) points (along_u x along_v) at height."""
            points = np.empty((n_u, n_v, 3))
            points[..., u], points[..., v] = along_u[:, None], along_v[None, :]
            points[..., d] = height
            electric, magnetic = profile.fields(points.reshape(-1, 3))
            return tuple(values[:, axis].reshape(n_u, n_v) for values, axis in zip((electric, magnetic), component))

        e_u, h_v = plane(face_u, centre_v, e_height, (u, v))          # E_u at the E layer; H_v ignored there
        e_v, _ = plane(centre_u, face_v, e_height, (v, u))
        upstream_u, _ = plane(face_u, centre_v, upstream_height, (u, v))
        upstream_v, _ = plane(centre_u, face_v, upstream_height, (v, u))
        _, h_v = plane(face_u, centre_v, h_height, (u, v))
        _, h_u = plane(centre_u, face_v, h_height, (v, u))
        width_u, width_v = self._power_widths(widths)
        dual_u = 0.5 * (width_u[cells_u] + width_u[np.minimum(cells_u + 1, width_u.size - 1)])
        dual_v = 0.5 * (width_v[cells_v] + width_v[np.minimum(cells_v + 1, width_v.size - 1)])
        area_u, area_v = np.outer(dual_u, width_v[cells_v]), np.outer(width_u[cells_u], dual_v)
        mean_u, mean_v = 0.5 * (e_u + upstream_u), 0.5 * (e_v + upstream_v)
        flux = 0.5 * float(np.sum(np.real(mean_u * np.conj(h_v)) * area_u) - np.sum(np.real(mean_v * np.conj(h_u))
                                                                                  * area_v))
        unit_power = sigma * flux * math.cos(0.5 * self._omega * float(engine.dt)) * 2.0 ** len(self.mirrors)
        if not unit_power > 0.0:
            raise ValueError(f'{self.label}: the beam carries no power through its source plane toward '
                             f'{"+" if sigma > 0 else "-"}{AXES[d]} inside the window (its axis misses the window, or '
                             'it travels the other way)')
        open_sides = {side for side in self.mirrors}
        level = rim_level(np.maximum(np.abs(e_u), np.abs(e_v)), open_sides)
        if level > RIM_WARN_LEVEL:
            warnings.append(f'{self.label}: the window cuts the beam: its field on the window rim of the source plane '
                            f'is {level:.3g} of its peak (above {RIM_WARN_LEVEL:g}). The cut beam is scaled to the '
                            'full power and its edge diffracts by about that share of the field, so the focus and the '
                            'field around it differ from those of the whole beam; widen the domain across the beam, '
                            'move the source plane toward the focus or narrow the beam')
        warnings += self._uniformity_warnings(engine, np.maximum(np.abs(e_u), np.abs(e_v)))
        amplitude = math.sqrt(self.power / unit_power)
        inverse_h = 1.0 / (0.5 * float(widths[d][self.h_layer] + widths[d][self.h_layer + 1]))
        inverse_e = 1.0 / float(widths[d][self.cell])
        corrections = (('h' + AXES[u], self.h_layer, 'db', -sigma * inverse_h * amplitude * e_v),
                       ('h' + AXES[v], self.h_layer, 'db', sigma * inverse_h * amplitude * e_u),
                       ('e' + AXES[u], self.cell, 'cb_u', sigma * inverse_e * amplitude * h_v),
                       ('e' + AXES[v], self.cell, 'cb_v', -sigma * inverse_e * amplitude * h_u))
        xp = engine.xp
        self._incident = [(component, layer, coefficient,
                           xp.ascontiguousarray(xp.asarray(np.real(values), dtype=DTYPE)),
                           xp.ascontiguousarray(xp.asarray(np.imag(values), dtype=DTYPE)))
                          for component, layer, coefficient, values in corrections]
        self.warnings = warnings + _quadrature_warnings(self.temporal, self.label)
        self.profile, self.medium, self.amplitude, self.rim_level = profile, (index, impedance), amplitude, level
        self._key = key

    def _uniformity_warnings(self, engine, magnitude):
        """Warning when the two cell layers around the interface hold more than one material where the beam is lit
        (|E_t| above SIGNIFICANT_LEVEL of its peak) or a dispersive region reaches them (one transfer)."""
        d = self.normal_axis
        (u0, v0), (n_u, n_v) = self.origin, self.extents
        layers = [to_host(_plane(engine.material_id, d, layer)[u0:u0 + n_u, v0:v0 + n_v])
                  for layer in sorted({self.cell, self.cell - self.sign})]
        lit = magnitude >= SIGNIFICANT_LEVEL * float(np.max(magnitude, initial=0.0))
        values = np.unique(np.concatenate([np.asarray(layer)[lit] for layer in layers]))
        warnings = []
        if values.size > 1:
            warnings.append(f'{self.label}: the cell layers on both sides of the source plane hold {values.size} '
                            'materials where the beam is lit; it is launched as the beam of the medium on its axis, so '
                            'the launch leaks where the plane crosses another material (keep the plane in one uniform '
                            'medium, e.g. the cladding above a grating)')
        layers_span = (min(self.cell, self.cell - self.sign), max(self.cell, self.cell - self.sign) + 1)
        for _, window, _ in self.physics.dispersive_regions:
            start, stop = window[d].start or 0, window[d].stop
            if stop is None or (start < layers_span[1] and layers_span[0] < stop):
                warnings.append(f'{self.label}: a dispersive material region reaches the source plane layers; the '
                                'beam uses the background eps only (keep the plane outside dispersive media)')
                break
        return warnings

    # ---- stepping ----
    def inject_magnetic(self, fields, t):
        """H corrections from the incident E at t (the E time)."""
        self._correct(fields, t, 'h')

    def inject(self, fields, t):
        """E corrections from the incident H at t (the E update centre)."""
        self._correct(fields, t, 'e')

    def _correct(self, fields, t, kind):
        """Both corrections of `kind` in one launch (fixed arguments cached per field set)."""
        if self._incident is None:
            return
        launch = self._launches.get(kind)
        if launch is None or launch[0] is not fields:
            launch = self._launches[kind] = (fields, *plane_pair_launch(
                fields, self._incident, self._coefficients, kind, self.normal_axis, self.label, self.origin))
        _, grid, block, args = launch
        _mode_port_pair_3d(grid, block, (*args, DTYPE(self.temporal(t)), DTYPE(self.temporal.quadrature(t))))

    # ---- result ----
    def summary_row(self):
        """BEAM_TABLE_COLUMNS values of the evaluated beam (ValueError before the first calibration)."""
        if self.profile is None:
            raise ValueError(f'{self.label}: not evaluated yet: finalize or step first')
        profile = self.profile
        index, impedance = self.medium
        electric, _ = profile.fields(profile.frame.focus[None, :])
        focus_field = self.amplitude * float(np.sqrt(np.sum(np.abs(electric[0]) ** 2)))
        rayleigh = profile.rayleigh_range if profile.kind == 'gaussian' else math.nan
        return [index, impedance, 2.0 * math.pi / profile.wavenumber, rayleigh, math.degrees(profile.spread_angle()),
                self.rim_level, focus_field]


BEAM_TABLE_COLUMNS = ('plane_index', 'plane_impedance', 'wavelength_in_medium', 'rayleigh_range', 'spread_angle',
                      'rim_level', 'focus_field')
BEAM_TABLE_UNITS = ('1', 'Ohm', 'm', 'm', 'deg', '1', 'V/m')


def beam_source_result_3d(source) -> dict:
    """'table' of one row (BEAM_TABLE_COLUMNS): the plane medium's index and impedance, the wavelength in it, the
    Rayleigh range (gaussian; NaN focused), the spread angle, the rim level and the peak |E| at the focus of the
    homogeneous beam; extras wavelength, power, profile."""
    return {'kind': 'table', 'columns': list(BEAM_TABLE_COLUMNS), 'units': list(BEAM_TABLE_UNITS),
            'rows': [source.summary_row()], 'wavelength': float(C0 / source.temporal.f0), 'power': source.power,
            'profile': source.beam['kind']}
