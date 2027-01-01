"""FarField3D: far field of the driven tetrahedral Nedelec solution (em_fdfd_3d on tetrahedra, frequency_domain):
equivalent currents on the PML window faces, the homogeneous-medium radiation integrals with mirror images, E_theta /
E_phi patterns, radiation intensity, directivity, gain, realized gain, radiated power (surface flux and pattern
integral) and axial ratio per frequency (a DrivenMonitor3D)."""
# Surface: the window faces of every cpml outer face (the inner side of the PML shell: mesh faces whose owner is the
# window element, outward normals), mirror faces (symmetric / antisymmetric) dropped and unfolded by images, other face
# types (pec, pmc, periodic) refused. Fields there from the owner element (Nedelec basis in the volume, so H is the
# owner's): E, H = j curl E / (omega mu0 mu_r) (curl E = -j omega mu0 mu_r H); J = n x H, M = -n x E (Balanis).
# Radiation (exp(+j omega t), e^{-jkr} outgoing; as near_to_far3d): N = int J e^{+j k r.r'} dS, L = int M e^{+j k r.r'}
# dS, r E_far = -j k / (4 pi) [eta (N - (N.r) r) - r x L] with k, eta of the background (the material of the owner
# elements, which the PML shell extrudes outward: it should be one lossless isotropic material over the whole surface; a
# loss up to SMALL_LOSS warns, conductors, differing materials and a larger loss are refused (background_medium)), U =
# |r E|^2 / (2 eta) [W/sr]. Mirrors at the window planes: reflecting r' about x_a = p maps a current
# to its image with core.mirror.image_sign (J polar, M axial), N_image(r) = S N_drawn(R r) e^{2 j k p r_a}; one image
# per combination of the mirrors (at most one per axis); the surface flux counts each image's equal share (x 2 per
# mirror).
# Powers of the analysed column: radiated P_rad = 1/2 Re int (E x H*) . n dS (unfolded), P_far = int U dOmega on the
# (theta, phi) grid (trapezoid in theta, uniform phi: a check of the grid and the surface); the sources column: incident
# = accepted = the delivered source power; a port excitation: incident 1 W (power waves), accepted 1 - |S_jj|^2 (NaN
# for an evanescent wave-port mode: no power wave); both unfolded x 2 per mirror like P_rad (the images deliver alike).
# Directivity 4 pi U / P_rad, gain 4 pi U / P_accepted, realized gain 4 pi U / P_incident (dimensionless, not dB).
# Other exteriors (FarFieldExterior of layered_far_field3d: a layer stack outside, the two z faces instead of the closed
# surface, a collecting cone): fields and powers from layered_fem_far_field3d; with layers or open planes radiated_power
# is the pattern integral over both half spaces (the surface flux, surface_power, holds guided power too).
# Axial ratio 10 log10((a + b) / (a - b)) dB, a = |E_theta|^2 + |E_phi|^2, b = |E_theta^2 + E_phi^2| (capped).
import itertools
import math

import numpy as np

from ...core.constants import C0, ETA0, MU0
from ...core.mirror import MIRROR_SIGNS, image_sign
from ...core.model_check import model_check_of
from ...fem.elements3d import LOCAL_FACES, REFERENCE_VERTICES_3D
from ...fem.mesh3d import OUTER_FACES_3D, window_faces
from ...fem.nedelec_faces3d import region_faces
from ...fem.quadrature3d import triangle_face_rule
from ...fem.sampling3d import nedelec_at_reference
from ..em.materials import LOSSLESS_TANGENT
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .fem_driven3d import SOURCES_COLUMN
from .fem_driven_terms3d import SMALL_LOSS, DrivenMonitor3D, surface_medium
from .fem_tensor3d import refuse_tensor_face
from .layered_far_field3d import FarFieldExterior, LayerStack, stack_result_keys
from .layered_fem_far_field3d import fem_layer_stack, layered_far_field, layered_surface
from .near_to_far3d import CUT_PLANES, cut_plane_directions

SURFACE_RULE_DEGREE = 6        # face rule of the surface currents (the largest Dunavant rule: e^{jk r.r'} varies)
FACE_CHUNK = 4096              # surface faces per vectorised field evaluation
DIRECTION_ENTRIES = 4_000_000  # directions x surface points per phase-matrix block (complex128: 64 MB)
BACKGROUND_RTOL = 1e-9         # eps / mu of the surface owners must agree to this (one homogeneous background)
AXIAL_RATIO_MAX_DB = 100.0     # linear polarisation (a = b) is reported as this many dB
FAR_FIELD_QUANTITY_FEM = 'radiation intensity U'


def theta_phi_grid(n_theta, n_phi) -> tuple:
    """(theta (n_t,) [0, pi], phi (n_p,) [0, 2 pi), unit directions (n_t, n_p, 3), weights (n_t, n_p) of int dOmega:
    trapezoid in theta x sin(theta), uniform in phi)."""
    n_theta, n_phi = int(n_theta), int(n_phi)
    if n_theta < 3 or n_phi < 4:
        raise ValueError(f'far field grid needs n_theta >= 3 and n_phi >= 4, got {n_theta}, {n_phi}')
    theta = np.linspace(0.0, math.pi, n_theta)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    sin_t, cos_t = np.sin(theta)[:, None], np.cos(theta)[:, None]
    directions = np.stack([sin_t * np.cos(phi)[None, :], sin_t * np.sin(phi)[None, :],
                           np.broadcast_to(cos_t, (n_theta, n_phi))], axis=-1)
    step = theta[1] - theta[0]
    trapezoid = np.full(n_theta, step)
    trapezoid[[0, -1]] = 0.5 * step
    weights = (trapezoid * np.sin(theta))[:, None] * np.full(n_phi, 2.0 * math.pi / n_phi)[None, :]
    return theta, phi, directions, weights


def spherical_components(field, directions) -> tuple:
    """(E_theta, E_phi) of Cartesian fields (..., 3) toward unit directions (..., 3)."""
    x, y, z = directions[..., 0], directions[..., 1], directions[..., 2]
    rho = np.hypot(x, y)
    on_axis = rho < 1e-12
    cos_p = np.where(on_axis, 1.0, x / np.where(on_axis, 1.0, rho))
    sin_p = np.where(on_axis, 0.0, y / np.where(on_axis, 1.0, rho))
    theta_hat = np.stack([z * cos_p, z * sin_p, -rho], axis=-1)
    phi_hat = np.stack([-sin_p, cos_p, np.zeros_like(rho)], axis=-1)
    return np.sum(field * theta_hat, axis=-1), np.sum(field * phi_hat, axis=-1)


def surface_far_field(points, normals, weights, e_field, h_field, wavenumber, impedance, directions,
                      mirrors=()) -> np.ndarray:
    """Complex (n_dir, 3) r E_far (e^{-jkr} removed) [V] toward unit directions (n_dir, 3) of the equivalent currents
    J = n x H, M = -n x E of surface samples (points (p, 3) [m], normals (p, 3), weights (p,) [m^2], E / H (p, 3)) in a
    homogeneous medium (wavenumber [1/m], impedance [ohm]); mirrors ((axis 0 / 1 / 2, plane [m], E parity +-1), ...):
    one image per combination (module header)."""
    directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
    current_j = np.cross(normals, h_field) * weights
    current_m = -np.cross(normals, e_field) * weights
    radiation_n = np.zeros((len(directions), 3), dtype=np.complex128)
    radiation_l = np.zeros_like(radiation_n)
    axes = [axis for axis, _, _ in mirrors]
    if len(set(axes)) != len(axes):
        raise ValueError('far field: mirrors on both faces of one axis have infinitely many images')
    for flips in itertools.product((False, True), repeat=len(mirrors)):
        image = directions.copy()
        phase = np.ones(len(directions), dtype=np.complex128)
        signs_j, signs_m = np.ones(3), np.ones(3)
        for (axis, plane, sign), flip in zip(mirrors, flips):
            if not flip:
                continue
            image[:, axis] *= -1.0
            phase *= np.exp(2j * wavenumber * plane * directions[:, axis])
            signs_j *= [image_sign(f'polar_{component}', AXES[axis], sign) for component in AXES]
            signs_m *= [image_sign(f'axial_{component}', AXES[axis], sign) for component in AXES]
        drawn_n, drawn_l = _drawn_vectors(points, current_j, current_m, image, wavenumber)
        radiation_n += phase[:, None] * drawn_n * signs_j
        radiation_l += phase[:, None] * drawn_l * signs_m
    along = np.sum(radiation_n * directions, axis=1, keepdims=True)
    return (-1j * wavenumber / (4.0 * math.pi)) * (impedance * (radiation_n - along * directions)
                                                   - np.cross(directions, radiation_l))


def _drawn_vectors(points, current_j, current_m, directions, wavenumber) -> tuple:
    """(N, L) (n_dir, 3) of the drawn currents: phase blocks e^{j k d.r'} of DIRECTION_ENTRIES entries."""
    rows = max(1, DIRECTION_ENTRIES // max(len(points), 1))
    radiation_n = np.empty((len(directions), 3), dtype=np.complex128)
    radiation_l = np.empty_like(radiation_n)
    for start in range(0, len(directions), rows):
        block = slice(start, start + rows)
        phase = np.exp(1j * wavenumber * (directions[block] @ points.T))   # (c, p)
        radiation_n[block] = phase @ current_j
        radiation_l[block] = phase @ current_m
    return radiation_n, radiation_l


def surface_power(normals, weights, e_field, h_field, n_mirrors=0) -> float:
    """1/2 Re int (E x H*) . n dS [W] of surface samples, times 2 per mirror (the images' equal shares)."""
    flux = np.sum(np.cross(e_field, np.conj(h_field)) * normals, axis=1)
    return 0.5 * float(np.real(np.sum(flux * np.asarray(weights).reshape(-1)))) * 2.0 ** int(n_mirrors)


def axial_ratio_db(e_theta, e_phi) -> np.ndarray:
    """10 log10((a + b) / (a - b)) [dB] (module header), AXIAL_RATIO_MAX_DB where the field is linear or zero."""
    a = np.abs(e_theta) ** 2 + np.abs(e_phi) ** 2
    b = np.abs(e_theta ** 2 + e_phi ** 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = 10.0 * np.log10((a + b) / (a - b))
    return np.where(np.isfinite(ratio), np.minimum(ratio, AXIAL_RATIO_MAX_DB), AXIAL_RATIO_MAX_DB)


def far_field_surface(fem) -> tuple:
    """(FaceSet of the window faces of the cpml outer faces, mirrors ((axis, plane [m], parity), ...)); ValueError for
    another face type, no cpml face or mirrors on both faces of an axis."""
    mesh, config = fem.mesh, fem.boundary_config
    faces, mirrors = [], []
    for face in OUTER_FACES_3D:
        kind = getattr(config, face)
        axis = AXES.index(face[0])
        if kind == 'cpml':
            faces.append(window_faces(mesh, face))
        elif kind in MIRROR_TYPES_3D:
            mirrors.append((axis, float(mesh.window[axis + (0 if face.endswith('lo') else 3)]), MIRROR_SIGNS[kind]))
        else:
            raise ValueError(f'far field: the {face} face is {kind}; the radiating surface needs cpml faces (the '
                             'window faces of the PML shell) or mirror faces everywhere')
    if not faces:
        raise ValueError('far field: no cpml face, so no radiating surface (the PML window faces)')
    if len({axis for axis, _, _ in mirrors}) != len(mirrors):
        raise ValueError('far field: mirrors on both faces of one axis have infinitely many images; make one cpml')
    return region_faces(mesh, mesh.window_elements(), np.unique(np.concatenate(faces))), tuple(mirrors)


def surface_fields(fem, faces, coefficients, omega, degree=SURFACE_RULE_DEGREE) -> tuple:
    """(points (p, 3), normals (p, 3), weights (p,), E (p, 3), H (p, 3)) at the face rule points of a FaceSet from the
    owner elements' Nedelec field (coefficients (n_dofs,)): H = j curl E / (omega mu0 mu_r); curved owners and faces
    through their P2 maps (sampling3d.nedelec_at_reference, FaceSet rule points / point normals)."""
    dofs = fem.dofs
    _, inverse_mu, _ = fem.element_materials(omega)
    bary, _ = triangle_face_rule(degree)
    points, weights = faces.rule_points(degree)
    normals = faces.point_normals(degree)
    local_corners = REFERENCE_VERTICES_3D[np.array(LOCAL_FACES)[faces.local_faces]]   # (k, 3, 3)
    e_field = np.empty(points.shape, dtype=np.complex128)
    h_field = np.empty_like(e_field)
    for start in range(0, len(faces), FACE_CHUNK):
        rows = slice(start, start + FACE_CHUNK)
        elements = np.repeat(faces.elements[rows], len(bary))
        reference = np.einsum('qi,kic->kqc', bary, local_corners[rows]).reshape(-1, 3)
        values, curl = nedelec_at_reference(dofs, coefficients, elements, reference)
        e_field[rows] = values.reshape(-1, len(bary), 3)
        h_field[rows] = (1j * curl * np.asarray(inverse_mu)[elements][:, None] / (float(omega) * MU0)).reshape(
            -1, len(bary), 3)
    return (points.reshape(-1, 3), normals.reshape(-1, 3), weights.reshape(-1), e_field.reshape(-1, 3),
            h_field.reshape(-1, 3))


def background_medium(fem, faces, omega) -> tuple:
    """(wavenumber [1/m], impedance [ohm], eps_r, mu_r) of the exterior the surface radiates into: the real parts of the
    material covering the largest part of it (surface_medium). Conductors on the surface, differing or anisotropic
    materials and a loss above SMALL_LOSS go through the fem's model_check; ValueError without a dielectric face or with
    eps_r / mu_r <= 0."""
    check = model_check_of(fem)
    eps, inverse_mu, pec = fem.element_materials(omega)
    metal = np.asarray(pec, dtype=bool)[faces.elements]
    if metal.all():
        raise ValueError('far field: perfect conductors cover every PML window face: no exterior to radiate into')
    if metal.any():
        check.refuse('far field: perfect conductors touch the PML window faces; keep conductors inside the window (the '
                     'radiating surface must lie in the homogeneous exterior)',
                     'only the dielectric window faces radiate and the metal outside the window is left out, so the '
                     'pattern, directivity and gain are unreliable; radiated_power (the flux through the faces) is not '
                     'affected', key='far field metal')
    owners = faces.elements[~metal]
    eps_b, mu_b, problem = surface_medium(np.asarray(eps)[owners], np.asarray(inverse_mu)[owners],
                                          np.asarray(faces.areas)[~metal], BACKGROUND_RTOL)
    if problem:
        check.refuse(f'far field: the PML window faces do not lie in one isotropic medium ({problem}); the radiation '
                     'integrals need a homogeneous exterior: keep substrates and objects off the window faces, or set '
                     "background to 'materials' for flat layers normal to z",
                     f'every window face radiates into the medium of the largest area (eps_r {eps_b:.6g}): refraction '
                     'and reflection at the interfaces outside the window are left out, so the pattern, directivity '
                     'and gain are unreliable; radiated_power (the flux through the faces) is not affected',
                     key='far field medium')
    refuse_tensor_face(check, fem, np.asarray(owners, dtype=np.int64), omega, 'far field (the PML window faces)',
                       key='far field tensor permittivity')
    if not (eps_b.real > 0.0 and mu_b.real > 0.0):
        raise ValueError(f'far field: the background eps_r {eps_b:.6g}, mu_r {mu_b:.6g} is not positive; no wave '
                         'radiates in it')
    loss = max(abs(eps_b.imag) / eps_b.real, abs(mu_b.imag) / mu_b.real)
    if loss > SMALL_LOSS:
        check.refuse(f'far field: the background eps_r {eps_b:.6g}, mu_r {mu_b:.6g} is lossy (|Im| / Re up to '
                     f'{SMALL_LOSS:g} is accepted); the far field needs a lossless exterior',
                     'the surface radiates into a lossless medium of the real parts: the absorption on the way out is '
                     'left out and the wave impedance is off by about |Im| / (2 Re)', key='far field loss')
    elif loss > LOSSLESS_TANGENT:
        check.warn(f'far field: the background is slightly lossy (eps_r {eps_b:.6g}, mu_r {mu_b:.6g})',
                   'the far field takes the real parts, without the absorption outside the window',
                   key='far field small loss')
    eps_r, mu_r = eps_b.real, mu_b.real
    return float(omega) / C0 * math.sqrt(eps_r * mu_r), float(ETA0) * math.sqrt(mu_r / eps_r), eps_r, mu_r


def _port_incident_power(fem, column_label, omega) -> float:
    """Incident power [W] of the drawn port behind S column `column_label`: 1 W (power waves), NaN for an evanescent
    wave-port mode (normalised to |N| / 2 = 1: a field amplitude, no power, so gain / efficiency are undefined)."""
    for term in fem.boundary_terms:
        labels = term.excitation_labels()
        if column_label not in labels:
            continue
        propagating = term.result(omega).get('propagating')
        if propagating is not None and not propagating[labels.index(column_label)]:
            return math.nan
        return 1.0
    raise ValueError(f"far field: no boundary term owns the S column {column_label!r}")


class FarField3D(DrivenMonitor3D):
    """Far field of one column of every driven solve (module header): column None = column 0 (the sources column, else
    the first excitation), else a column label ('sources' or an excitation label); the (theta, phi) grid of n_theta x
    n_phi directions and a cut plane ('xz', 'yz', 'xy') of n_angles directions; exterior: layers outside, open planes
    or a cone (module header); records keyed by omega."""
    record_names = ('records',)

    def __init__(self, label, column=None, n_theta=37, n_phi=72, cut_plane='xz', n_angles=360, exterior=None):
        if cut_plane not in CUT_PLANES:
            raise ValueError(f"far field '{label}': cut_plane must be one of {tuple(CUT_PLANES)}, got {cut_plane!r}")
        self.label = str(label)
        self.column = None if column in (None, '') else str(column)
        self.theta, self.phi, self._directions, self._weights = theta_phi_grid(n_theta, n_phi)
        self.cut_plane = cut_plane
        self.angles, self._cut_directions = cut_plane_directions(cut_plane, n_angles)
        self.exterior = FarFieldExterior() if exterior is None else exterior
        self._surface = None        # (FaceSet, mirrors) of the mesh
        self.records = {}           # omega [rad/s] -> record dict (far_field_record)

    @property
    def grid_directions(self) -> np.ndarray:
        """(n_theta, n_phi, 3) unit directions of the pattern grid; grid_weights (n_theta, n_phi) of int dOmega."""
        return self._directions

    @property
    def grid_weights(self) -> np.ndarray:
        return self._weights

    @property
    def all_directions(self) -> np.ndarray:
        """(n_theta n_phi + n_angles, 3): the pattern grid, then the cut plane."""
        return np.concatenate([self._directions.reshape(-1, 3), self._cut_directions])

    def record(self, fem, solve) -> None:
        extended = self.exterior.extended
        if self._surface is None:
            self._surface = layered_surface(fem, self.exterior) if extended else far_field_surface(fem)
        faces, mirrors = self._surface
        omega = float(solve.omega)
        if self.column is None:
            index = 0
        elif self.column in solve.labels:
            index = solve.labels.index(self.column)
        else:
            raise ValueError(f"far field '{self.label}': column {self.column!r} is not one of {solve.labels}")
        label = solve.labels[index]
        stack, wavenumber, impedance = self._exterior_medium(fem, faces, omega)
        samples = surface_fields(fem, faces, solve.solutions[:, index], omega)
        points, normals, weights, e_field, h_field = samples
        radiated = surface_power(normals, weights, e_field, h_field, len(mirrors))
        grid_count = self._directions.shape[0] * self._directions.shape[1]
        extra = {}
        if extended:
            field, impedance, extra = layered_far_field(fem, self, mirrors, stack, samples, omega)
            extra.update(surface_power=radiated, stack=stack)
            if self.exterior.layered:   # the flux holds guided power too
                radiated = extra['radiated_power']
            grid_impedance, cut_impedance = (impedance[:grid_count].reshape(self._directions.shape[:2]),
                                             impedance[grid_count:, None])
        else:
            field = surface_far_field(points, normals, weights, e_field, h_field, wavenumber, impedance,
                                      self.all_directions, mirrors)
            grid_impedance = cut_impedance = impedance
        grid, cut = field[:grid_count].reshape(self._directions.shape), field[grid_count:]
        intensity = np.sum(np.abs(grid) ** 2, axis=-1) / (2.0 * grid_impedance)
        e_theta, e_phi = spherical_components(grid, self._directions)
        # powers of the drawn part, unfolded like radiated (x 2 per mirror: every image source / port delivers as much)
        unfold = 2.0 ** len(mirrors)
        if label == SOURCES_COLUMN:
            incident = accepted = unfold * float(sum(solve.source_powers.values()))
        else:
            labels = solve.scattering.labels
            own = labels.index(label)
            port_power = _port_incident_power(fem, label, omega)
            incident = unfold * port_power
            accepted = unfold * (port_power - float(abs(solve.scattering.s[own, own]) ** 2))
        far = float(np.sum(intensity * self._weights))

        def ratio(power):
            return 4.0 * math.pi * intensity / power if power > 0.0 else np.full(intensity.shape, np.nan)

        self.records[omega] = {
            **extra, 'column': label, 'e_theta': e_theta, 'e_phi': e_phi, 'intensity': intensity,
            'cut_amplitude': cut / np.sqrt(2.0 * cut_impedance), 'directivity': ratio(radiated),
            'gain': ratio(accepted), 'realized_gain': ratio(incident), 'axial_ratio_db': axial_ratio_db(e_theta, e_phi),
            'radiated_power': radiated, 'radiated_power_far': far, 'accepted_power': accepted,
            'incident_power': incident}

    def _exterior_medium(self, fem, faces, omega) -> tuple:
        """(LayerStack or None, wavenumber, impedance of the homogeneous exterior or None) at omega."""
        exterior = self.exterior
        if exterior.background != 'homogeneous':
            stack, wavenumber, impedance = fem_layer_stack(fem, faces, omega, exterior), None, None
        else:
            wavenumber, impedance, eps_r, mu_r = background_medium(fem, faces, omega)
            planes = None if exterior.surface == 'box' else (float(fem.mesh.window[2]), float(fem.mesh.window[5]))
            stack = LayerStack(np.zeros(0), np.array([eps_r + 0j]), np.array([mu_r + 0j]), planes=planes)
        return stack, wavenumber, impedance


def far_field_result_fem(monitor) -> dict:
    """'far_field' (near_to_far3d keys where they apply) versus ascending wavelength: cut 'angles' and 'power' (n_f,
    n_angles) = U [W/sr] (amplitude_re / _im: r E / sqrt(2 eta), Cartesian), the (theta, phi) patterns (n_f, n_t, n_p):
    directivity, gain, realized_gain (linear), e_theta / e_phi _re / _im [V], axial_ratio_db, and per wavelength
    radiated_power (surface) / radiated_power_far (pattern integral) / accepted_power / incident_power [W],
    directivity_max, gain_max, realized_gain_max, radiation_efficiency (radiated / accepted); ValueError before a
    solve. An extended exterior (module header) adds radiated_power_up / _down, surface_power [W], cone_power /
    cone_half_angle and stack_result_keys."""
    if not monitor.records:
        raise ValueError(f"far field '{monitor.label}': no driven solve yet (run the frequency_domain study)")
    omegas = sorted(monitor.records, reverse=True)   # ascending wavelength
    records = [monitor.records[omega] for omega in omegas]
    frequency = np.array(omegas) / (2.0 * math.pi)

    def stack(name):
        return np.stack([record[name] for record in records])

    def scalars(name):
        return np.array([record[name] for record in records], dtype=np.float64)

    amplitude = stack('cut_amplitude')
    first, second = CUT_PLANES[monitor.cut_plane]
    radiated, accepted = scalars('radiated_power'), scalars('accepted_power')
    extra = {}
    if monitor.exterior.extended:
        names = ['radiated_power_up', 'radiated_power_down', 'surface_power']
        names += ['cone_power', 'cone_half_angle'] if monitor.exterior.cone_na > 0.0 else []
        extra = {**{name: scalars(name) for name in names}, 'surface': monitor.exterior.surface,
                 **stack_result_keys([record['stack'] for record in records])}
    return {'kind': 'far_field', 'frequency': frequency, 'wavelength': C0 / frequency, 'angles': monitor.angles,
            'power': np.sum(np.abs(amplitude) ** 2, axis=2), 'amplitude_re': amplitude.real,
            'amplitude_im': amplitude.imag, 'unit': 'W/sr', 'quantity': FAR_FIELD_QUANTITY_FEM,
            'cut_plane': monitor.cut_plane, 'angle_axes': (AXES[first], AXES[second]), 'theta': monitor.theta,
            'phi': monitor.phi, 'directivity': stack('directivity'), 'gain': stack('gain'),
            'realized_gain': stack('realized_gain'), 'e_theta_re': stack('e_theta').real,
            'e_theta_im': stack('e_theta').imag, 'e_phi_re': stack('e_phi').real, 'e_phi_im': stack('e_phi').imag,
            'axial_ratio_db': stack('axial_ratio_db'), 'radiated_power': radiated,
            'radiated_power_far': scalars('radiated_power_far'), 'accepted_power': accepted,
            'incident_power': scalars('incident_power'),
            'directivity_max': np.array([np.nanmax(record['directivity']) for record in records]),
            'gain_max': np.array([np.nanmax(record['gain']) for record in records]),
            'realized_gain_max': np.array([np.nanmax(record['realized_gain']) for record in records]),
            'radiation_efficiency': np.where(accepted > 0.0, radiated / np.where(accepted > 0.0, accepted, 1.0),
                                             np.nan),
            'column': records[-1]['column'], **extra}
