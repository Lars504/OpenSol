"""Motional currents of the inductionless (low magnetic Reynolds number) MHD couplings on the electric_currents
solvers: the 'motional_drive' slot (u x B and B), its EMF as a drive of the potential solve, the Lorentz force density
J x B and the Joule heat |J|^2 / sigma; planar 2D on the tensor grid (MotionalCurrents: in-plane EMF as a face drive,
the out-of-plane current J_z under the end condition of the z circuit), planar 2D on triangles (MotionalCurrentsFEM2D:
the same model with the in-plane EMF as the element gradient load of the tetrahedra) and 3D on tetrahedra
(MotionalCurrentsFEM3D); the couplings and their rules: coupling/definitions_mhd.py.

Model (2D planar, u = (u_x, u_y, 0), B uniform or from a planar magnetostatics; B is never changed by J: Rm << 1):
    J = sigma (-grad V + u x B) in the plane,  div J = 0  ->  -div(sigma grad V) = -div(sigma u x B),
    J_z = sigma_zz ((u x B)_z + E_z),  E_z one constant over the window (z invariance: curl E = 0),
    f = J x B (x, y components into the flow; the z component must vanish: refused otherwise).
The in-plane EMF enters as a face drive (core.fv_diffusion_3d.face_drive_terms_3d: each half cell carries its own
sigma e L / 2, held cells none), so the drive, the potential and the published J use the same face conductances and
the current through an insulating outer face is exactly 0. E_z: 'open' = zero net J_z over the conducting window
cells (insulating end plates far along z: the Hartmann problem), 'shorted' = E_z 0 (ideally conducting end plates).
Triangles (u and B per element: the flow's velocity interpolated at the element centroids, B uniform or the element
means of a planar magnetostatics on the same triangles): the in-plane EMF is the load int sigma (u x B) . grad v as on
tetrahedra below, J_z and E_z as on the tensor grid with sigma_zz x element area weights over the window elements.

3D on tetrahedra (u = (u_x, u_y, u_z) and B per element: the flow's velocity interpolated at the element centroids,
B uniform or the element means of a magnetostatics_3d on the same mesh):
    J = sigma (-grad V + u x B),  -div(sigma grad V) = -div(sigma u x B)  (weak: the load int sigma (u x B) . grad v),
    f = J x B (all three components into fluid_flow_3d).
No z circuit: the current closes inside the modelled volume (insulating walls: sigma_dc 0 or the insulated outer faces;
conducting walls: their sigma_dc; electrodes / end plates: voltage features, floating ones read the open-circuit EMF).
The element-constant drive makes the load exact for P0 u x B on the affine elements; q_joule = |J|^2 / sigma is the
exact element mean (the dissipation of sigma E plus 2 (sigma e) . E and e . sigma e with the element-mean E)."""
import math

import numpy as np

from ...core.backend import array_module_of, to_host
from ...core.constants import DTYPE, MU0
from ...core.fv_diffusion import edge_extension_views
from ...core.fv_diffusion_3d import face_drive_divergence_3d, face_drive_terms_3d, face_terms_at_centres_3d

MOTIONAL_DRIVE_SLOT = 'motional_drive'   # float32 (6, nx, ny): rows 0-2 u x B [V/m], rows 3-5 B [T]
MOTIONAL_DRIVE_ROWS = 6
EMF_COUPLING = 'flow_currents_motional_emf'      # writes the slot (coupling.definitions_mhd)
FORCE_COUPLING = 'currents_flow_lorentz_force'   # reads lorentz_force_x / _y (coupling.definitions_mhd)
OUT_OF_PLANE_CIRCUITS = ('open', 'shorted')
# state / renderer fields while a motional drive is enabled (J_z, the force density x / y)
CURRENT_Z_FIELD = 'J_z'
FORCE_FIELDS = ('lorentz_force_x', 'lorentz_force_y')
FORCE_FIELDS_3D = FORCE_FIELDS + ('lorentz_force_z',)   # tetrahedra (MotionalCurrentsFEM3D; triangles: FORCE_FIELDS)
MHD_SCALARS = ('joule_loss', 'hartmann_number', 'magnetic_reynolds_number')
# max |f_z| (J_x B_y - J_y B_x, dropped by the planar flow) above this fraction of the in-plane max |f| raises
OUT_OF_PLANE_FORCE_TOLERANCE = 1e-3
RM_WARNING = 0.1   # magnetic Reynolds number mu0 sigma U L above which the inductionless model is warned about
MOTIONAL_RHS_PHASE = 'motional rhs'
FLUX_PHASE = 'flux post-processing'   # = core.memory_estimate diffusion_system_estimate's phase (publish runs in it)
# float values per window cell alive in one publish (drive terms (2 face arrays), their centre averages, the
# out-of-plane shift, J_z, the force rows, the Joule terms, the masks of the checks) and in the rhs (terms + divergence)
PUBLISH_WINDOW_VALUES = 14
RHS_WINDOW_VALUES = 5
# element meshes, {dimensions: (float32 device values per element held beside the solver, float32 values per element
# of the EMF coupling's buffers, host float64 values per element of one solve's motional work)}. Tetrahedra: device
# drive 6 + force 3; coupling: its transform buffer 6 + the interpolated u_x / u_y / u_z view buffers 3; host: the drive
# copy (6), sigma (u x B) (3), the Joule cross terms (2), J x B (3), the checks' sigma / |B| / fluid mask (3).
# Triangles: device drive 6 + force 2 + J_z 1; coupling: buffer 6 + u_x / u_y 2; host: the drive copy (6), sigma (u x B)
# in plane (2), sigma_zz / its window copy / the circuit weights / J_z (4), the Joule cross terms and J_z^2 / sigma (3),
# J x B and the dropped f_z (3), the checks' sigma / |B| / fluid mask (3) and the kept element areas (1)
FEM_ELEMENT_VALUES = {3: (MOTIONAL_DRIVE_ROWS + 3, MOTIONAL_DRIVE_ROWS + 3, 17),
                      2: (MOTIONAL_DRIVE_ROWS + 3, MOTIONAL_DRIVE_ROWS + 2, 22)}

class MotionalCurrents:
    """The motional part of a tensor-grid electric_currents solve (PotentialPhysics.enable_motional_emf): full-grid
    float32 drive (6, nx, ny), J_z (nx, ny) and force (2, nx, ny) on the solver's array module; velocity = the flow's
    (u_x, u_y) full-grid state arrays (read only by the checks: Rm). length_scale [m] of the Hartmann number (0: half
    the smaller window side)."""

    def __init__(self, physics, circuit: str, length_scale: float, velocity):
        if circuit not in OUT_OF_PLANE_CIRCUITS:
            raise ValueError(f"out_of_plane_circuit must be one of {', '.join(OUT_OF_PLANE_CIRCUITS)}, got "
                             f'{circuit!r}')
        if not (math.isfinite(float(length_scale)) and float(length_scale) >= 0.0):
            raise ValueError(f'length_scale must be finite and >= 0, got {length_scale!r}')
        self.circuit = circuit
        self.requested_length = float(length_scale)
        self.velocity = tuple(velocity)
        self.stats = None        # host (max |f_x|, |f_y|, |f_z|, |u|, sigma, |B|, viscosity) of the last publish
        self.rm_warned = False
        self.allocate(physics)

    def allocate(self, physics) -> None:
        """(Re)allocate the arrays on the solver's grid and window (PotentialPhysics.prepare)."""
        xp = physics.xp
        nx, ny = physics.domain.grid.nx, physics.domain.grid.ny
        self.xp = xp
        self.shape = (nx, ny)
        self.drive = xp.zeros((MOTIONAL_DRIVE_ROWS, nx, ny), dtype=DTYPE)
        self.current_z = xp.zeros((nx, ny), dtype=DTYPE)
        self.force = xp.zeros((2, nx, ny), dtype=DTYPE)
        window = physics.system.window
        x_range = (window[0].start, window[0].stop)
        y_range = (window[1].start, window[1].stop)
        self.pml_copies = [pair for array in (self.current_z, self.force[0], self.force[1])
                           for pair in edge_extension_views(array, x_range, y_range)]
        system = physics.system
        sides = (float(np.sum(system.dx_window)), float(np.sum(system.dy_window)))
        self.window_length = max(sides)   # L of the magnetic Reynolds number
        self.length_scale = self.requested_length or 0.5 * min(sides)

    def inject(self, array) -> None:
        """Copy a motional_drive value (u x B rows 0-2, B rows 3-5; float32-castable) into the drive."""
        xp = self.xp
        shape = getattr(array, 'shape', ())
        if tuple(shape) != (MOTIONAL_DRIVE_ROWS, *self.shape):
            raise ValueError(f"'{MOTIONAL_DRIVE_SLOT}' takes a ({MOTIONAL_DRIVE_ROWS}, {self.shape[0]}, "
                             f'{self.shape[1]}) array (u x B, B), got shape {tuple(shape)}')
        xp.copyto(self.drive, xp.asarray(array, dtype=DTYPE))

    # --- in-plane EMF: a face drive of the potential solve ---
    def _drive_terms(self, system):
        if system.cross is not None:
            raise NotImplementedError(f"{system.label()}: a motional EMF needs sigma_dc_xy = 0 (the face drive has no "
                                      'cross term)')
        window = system.window
        return face_drive_terms_3d((self.drive[0][window], self.drive[1][window]), system.face_conductances,
                                   system.face_terms, system.face_geometry, ~system.fixed_user)

    def add_rhs(self, system) -> None:
        """Add -div(sigma (u x B)) of the in-plane EMF to the rhs build_rhs wrote (free rows) and to rhs_full (the face
        terms are dropped before the solve and rebuilt by add_centre_flux: nothing window-sized lives through it)."""
        divergence = face_drive_divergence_3d(self._drive_terms(system))
        system.rhs2d += system.free * divergence
        system.rhs_full += divergence

    def add_centre_flux(self, system, flux_x, flux_y) -> None:
        """Add the motional part sigma (u x B) of J to the operator's centre fluxes (window arrays, in place)."""
        motional_x, motional_y = face_terms_at_centres_3d(self._drive_terms(system), system.face_geometry,
                                                          ~system.fixed_user)
        flux_x += motional_x
        flux_y += motional_y

    # --- out-of-plane current, force, Joule heat, checks ---
    def publish(self, physics) -> None:
        """J_z (the z circuit's E_z), f = J x B, q_joule = |J|^2 / sigma at the cell centres (the in-plane J of the
        fields, after add_centre_flux) on the window, edge-extended; then the checks (one host read): non-finite
        values raise FloatingPointError, an out-of-plane force the planar flow cannot take raises ValueError, a
        magnetic Reynolds number above RM_WARNING warns once (physics.runtime_warnings)."""
        xp = self.xp
        system = physics.system
        window = system.window
        materials = physics.domain.materials
        fields = physics.fields
        sigma_xx, sigma_yy, sigma_zz = (getattr(materials, name)[window]
                                        for name in ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'))
        current_x, current_y = fields.flux_x[window], fields.flux_y[window]
        emf_z = self.drive[2][window]
        if self.circuit == 'open':   # zero net J_z over the conducting cells
            weight = sigma_zz * system.geometric_cell_area
            total = xp.sum(weight)
            shift = -xp.sum(weight * emf_z) / xp.where(total > 0, total, 1.0)
            current_z = (sigma_zz * (emf_z + shift)).astype(DTYPE, copy=False)
            del weight
        else:
            current_z = sigma_zz * emf_z
        self.current_z[window] = current_z
        flux_x_b, flux_y_b, flux_z_b = (self.drive[row][window] for row in (3, 4, 5))
        force_x = current_y * flux_z_b - current_z * flux_y_b
        force_y = current_z * flux_x_b - current_x * flux_z_b
        self.force[0][window] = force_x
        self.force[1][window] = force_y
        dropped = xp.abs(current_x * flux_y_b - current_y * flux_x_b)

        def joule(current, sigma):
            conducting = sigma > 0
            return xp.where(conducting, current * current / xp.where(conducting, sigma, 1.0), 0.0)
        fields.q_joule[window] = joule(current_x, sigma_xx) + joule(current_y, sigma_yy) + joule(current_z, sigma_zz)
        for destination, source in self.pml_copies:
            xp.copyto(destination, source)

        viscosity = getattr(materials, 'viscosity', None)
        fluid = viscosity[window] > 0 if viscosity is not None else xp.ones(sigma_zz.shape, dtype=bool)
        u_x, u_y = (component[window] for component in self.velocity)
        flux_density = xp.sqrt(flux_x_b * flux_x_b + flux_y_b * flux_y_b + flux_z_b * flux_z_b)
        zero = DTYPE(0.0)
        stats = xp.stack([xp.max(xp.abs(force_x)), xp.max(xp.abs(force_y)), xp.max(dropped),
                          xp.max(xp.sqrt(u_x * u_x + u_y * u_y)),
                          xp.max(xp.where(fluid, xp.maximum(sigma_xx, sigma_zz), zero)),
                          xp.max(xp.where(fluid, flux_density, zero)),
                          xp.max(viscosity[window]) if viscosity is not None else xp.zeros((), dtype=DTYPE)])
        self.stats = np.asarray(to_host(stats), dtype=np.float64)
        self._check(physics)

    def _check(self, physics) -> None:
        force_x, force_y, dropped, speed, sigma, _, _ = self.stats
        label = f"electric currents '{physics.name}'"
        if not np.all(np.isfinite(self.stats)):
            raise FloatingPointError(f'{label}: the motional current or the Lorentz force is not finite (a diverging '
                                     'MHD loop: lower the field or the coupling interval, or use Anderson mixing / '
                                     'relaxation < 1 in a stationary study)')
        in_plane = max(force_x, force_y)
        if in_plane > 0.0 and dropped > OUT_OF_PLANE_FORCE_TOLERANCE * in_plane:
            raise ValueError(f'{label}: an in-plane current crosses an in-plane B: the out-of-plane Lorentz force '
                             f'(max {dropped:.3g} N/m^3 vs {in_plane:.3g} in-plane) cannot act on the planar flow. '
                             'With an in-plane B the only current must be J_z: hold one potential (0 V) and no '
                             'electrode drive; with B_z no in-plane B')
        reynolds = MU0 * sigma * speed * self.window_length
        if reynolds > RM_WARNING and not self.rm_warned:
            self.rm_warned = True
            physics.runtime_warnings.append(
                f'magnetic Reynolds number mu0 sigma U L = {reynolds:.3g} > {RM_WARNING:g} (U = max |u| = '
                f'{speed:.3g} m/s, L = {self.window_length:.3g} m): the induced field is no longer small against B; '
                'the inductionless MHD model (B unchanged by J) loses accuracy')

    def scalars(self, physics) -> dict:
        """joule_loss [W/m] (window integral of q_joule), hartmann_number B L sqrt(sigma / mu) and
        magnetic_reynolds_number mu0 sigma U L_window from the fluid-cell maxima of the last publish."""
        if self.stats is None:
            return {}
        system = physics.system
        window = system.window
        loss = float(self.xp.sum(physics.fields.q_joule[window] * system.geometric_cell_area, dtype=self.xp.float64))
        _, _, _, speed, sigma, flux_density, viscosity = self.stats
        hartmann = flux_density * self.length_scale * math.sqrt(sigma / viscosity) if viscosity > 0 else math.nan
        return {'joule_loss': loss, 'hartmann_number': float(hartmann),
                'magnetic_reynolds_number': float(MU0 * sigma * speed * self.window_length)}

    def state(self) -> dict:
        return {CURRENT_Z_FIELD: self.current_z, FORCE_FIELDS[0]: self.force[0], FORCE_FIELDS[1]: self.force[1]}

    def solution_arrays(self) -> dict:
        return {'motional_current_z': self.current_z, 'motional_force': self.force}


def motional_memory_items(cells: int, window_cells: int, solve_bytes: int) -> tuple:
    """(build items, run items, transient items) of a motional drive on a tensor-grid electric_currents: the drive, J_z
    and force arrays (enable_motional_emf, build), the EMF transform's buffer and the two force contributors' buffers
    (first transfer), the rhs / publish temporaries per solve (solve dtype)."""
    float32 = 4
    build = ((f'motional drive, J_z and Lorentz force ({MOTIONAL_DRIVE_ROWS + 3} x float32)',
              (MOTIONAL_DRIVE_ROWS + 3) * float32 * cells),)
    run = ((f'motional drive transfer buffer ({MOTIONAL_DRIVE_ROWS} x float32) and Lorentz force contributor buffers '
            '(2 x float32)', (MOTIONAL_DRIVE_ROWS + 2) * float32 * cells),)
    transient = ((MOTIONAL_RHS_PHASE, 'motional face drive and its divergence', RHS_WINDOW_VALUES * solve_bytes
                  * window_cells),
                 (FLUX_PHASE, 'motional current, force and Joule temporaries',
                  PUBLISH_WINDOW_VALUES * solve_bytes * window_cells))
    return build, run, transient


class MotionalCurrentsFEM3D:
    """The motional part of an electric_currents solve on tetrahedra (FEMPotentialPhysics3D.enable_motional_emf):
    float32 drive (6, n_elements) (rows 0-2 u x B [V/m], rows 3-5 B [T], element constants) and force (3, n_elements)
    [N/m^3] on the solver's array module; velocity = the flow's (u_x, u_y, u_z) state arrays on its own grid (read only
    by the checks: Rm); length_scale [m] of the Hartmann number (0: half the smallest window side). The solver calls
    load before each solve and joule_terms / publish from FEMPotentialMixin._publish_fields; the solve, the load and
    the published J share the operator tensor (sigma_dc, a piezoresistive change included), so div J = 0 holds weakly
    and an insulating outer face carries no current. MotionalCurrentsFEM2D (triangles) changes `axes` (the components
    of u x B the potential carries), the force rows and adds the z circuit."""

    axes = 3                         # components of u, of the u x B the potential solve carries and of the published J
    force_fields = FORCE_FIELDS_3D
    mesh_text = 'tetrahedra'

    def __init__(self, physics, length_scale: float, velocity):
        if not (math.isfinite(float(length_scale)) and float(length_scale) >= 0.0):
            raise ValueError(f'length_scale must be finite and >= 0, got {length_scale!r}')
        if len(velocity) != self.axes:
            names = ', '.join(f'u_{axis}' for axis in 'xyz'[:self.axes])
            raise ValueError(f'enable_motional_emf on {self.mesh_text}: velocity must be the ({names}) arrays of the '
                             'flow')
        self.requested_length = float(length_scale)
        self.velocity = tuple(velocity)
        self.stats = None        # host (max |u|, sigma, |B|, viscosity over the fluid elements) of the last publish
        self.joule_loss = 0.0    # [W] (triangles: W/m) of the last publish
        self.rm_warned = False
        self.emf = None          # host float64 (n_elements, axes) u x B of the last load (the potential's components)
        self.flux_density = None   # host float64 (n_elements, 3) B of the last load
        self.flux = None         # host float64 (n_elements, axes) sigma (u x B) of the last load; None: none
        self.allocate(physics)

    def allocate(self, physics) -> None:
        """(Re)allocate the drive and force arrays on the solver's mesh (FEMPotentialMixin.prepare)."""
        xp = physics.xp
        count = int(physics.domain.mesh.n_elements)
        self.xp = xp
        self.n_elements = count
        self.drive = xp.zeros((MOTIONAL_DRIVE_ROWS, count), dtype=DTYPE)
        self.force = xp.zeros((len(self.force_fields), count), dtype=DTYPE)
        window = physics.domain.mesh.window   # (x0, y0, z0, x1, y1, z1); triangles (x0, y0, x1, y1)
        half = len(window) // 2
        sides = tuple(float(window[axis + half]) - float(window[axis]) for axis in range(half))
        self.window_length = max(sides)   # L of the magnetic Reynolds number
        self.length_scale = self.requested_length or 0.5 * min(sides)

    def inject(self, array) -> None:
        """Copy a motional_drive value (u x B rows 0-2, B rows 3-5 per element; float32-castable) into the drive."""
        shape = tuple(getattr(array, 'shape', ()))
        if shape != (MOTIONAL_DRIVE_ROWS, self.n_elements):
            raise ValueError(f"'{MOTIONAL_DRIVE_SLOT}' takes a ({MOTIONAL_DRIVE_ROWS}, {self.n_elements}) array (u x B, "
                             f'B per element of this {self.mesh_text} mesh), got shape {shape}')
        self.xp.copyto(self.drive, self.xp.asarray(array, dtype=DTYPE))

    def load(self, physics):
        """Full-numbering load int sigma (u x B) . grad v (after the assembly: physics.operator_tensor(); sets emf,
        flux_density and flux); None (flux None) when sigma (u x B) is 0 everywhere. FloatingPointError on a non-finite
        drive; NotImplementedError when the motional current reaches an infinite-element layer (not mapped)."""
        host = np.asarray(to_host(self.drive), dtype=np.float64)
        label = f"electric currents '{physics.name}'"
        if not np.isfinite(host).all():
            raise FloatingPointError(f'{label}: the motional drive u x B or B is not finite (a diverging MHD loop: '
                                     'lower the field or the coupling interval, or use Anderson mixing / relaxation '
                                     '< 1 in a stationary study)')
        self.emf = host[:self.axes].T
        self.flux_density = host[3:].T
        self._out_of_plane(physics, host)
        self.flux = None
        if not self.emf.any():
            return None
        flux = np.einsum('mcd,md->mc', physics.operator_tensor(), self.emf)
        infinite = physics.infinite
        if infinite is not None and flux[infinite.layer | infinite.outside].any():
            raise NotImplementedError(f'{label}: a motional current inside the infinite-element layer is not mapped '
                                      '(keep the conducting fluid in the modelled region)')
        if not flux.any():
            return None
        self.flux = flux
        return physics.system.gradient_load(flux)

    def _out_of_plane(self, physics, host) -> None:
        """The part of the drive the potential does not carry (tetrahedra: none)."""

    def joule_terms(self, electric):
        """Host (n_elements,) 2 (sigma e) . E + e . sigma e of the last load (e = u x B, E the element-mean field):
        added to the sigma E . E dissipation density they make |J|^2 / sigma; None without a motional current."""
        if self.flux is None:
            return None
        return 2.0 * np.einsum('mc,mc->m', self.flux, electric) + np.einsum('mc,mc->m', self.flux, self.emf)

    def publish(self, physics, current, density, measure) -> None:
        """Force J x B per element from the published element-mean J (current: host (n_elements, 3), J = sigma (E + u x
        B)) and the drive's B (0 in an infinite-element layer), joule_loss = sum of q_joule (density) x element
        measure; then the checks: non-finite values raise FloatingPointError, a magnetic Reynolds number above
        RM_WARNING warns once (physics.runtime_warnings)."""
        self._require_load(physics)
        force = np.cross(current, self.flux_density)
        infinite = physics.infinite
        if infinite is not None:
            force[infinite.layer | infinite.outside] = 0.0
        self._write_force(force)
        self._record(physics, density, measure, np.isfinite(force).all())
        self._warn_reynolds(physics)

    # --- shared publish steps ---
    def _require_load(self, physics) -> None:
        if self.flux_density is None:   # no load yet (load runs before every solve)
            raise RuntimeError(f"electric currents '{physics.name}': motional publish before its load")

    def _write_force(self, force) -> None:
        """Host (n_elements, rows) J x B into the float32 force rows."""
        xp = self.xp
        for axis in range(len(self.force_fields)):
            self.force[axis][...] = xp.asarray(force[:, axis], dtype=DTYPE)

    def _record(self, physics, density, measure, finite) -> None:
        """joule_loss = sum of q_joule (density) x element measure and the fluid-element stats (fluid: the painted
        partner viscosity > 0); FloatingPointError unless `finite` and both are finite."""
        self.joule_loss = float(np.sum(density * measure)) if density is not None else 0.0
        materials = physics.domain.materials
        sigma = np.maximum.reduce([np.asarray(to_host(getattr(materials, name)), dtype=np.float64)
                                   for name in ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')])
        viscosity = getattr(materials, 'viscosity', None)   # painted on the mesh by the EMF coupling (partner_materials)
        viscosity = (np.zeros(self.n_elements) if viscosity is None
                     else np.asarray(to_host(viscosity), dtype=np.float64))
        fluid = viscosity > 0.0
        magnitude = np.sqrt(np.einsum('mc,mc->m', self.flux_density, self.flux_density))
        velocity_xp = array_module_of(self.velocity[0])
        speed = math.sqrt(float(velocity_xp.max(sum(component * component for component in self.velocity))))

        def fluid_max(values):
            return float(np.max(values[fluid])) if fluid.any() else 0.0
        self.stats = np.array([speed, fluid_max(sigma), fluid_max(magnitude), fluid_max(viscosity)])
        if not (finite and np.isfinite(self.stats).all() and math.isfinite(self.joule_loss)):
            raise FloatingPointError(f"electric currents '{physics.name}': the motional current or the Lorentz force "
                                     'is not finite (a diverging MHD loop: lower the field or the coupling interval, '
                                     'or use Anderson mixing / relaxation < 1 in a stationary study)')

    def _warn_reynolds(self, physics) -> None:
        speed, sigma = self.stats[0], self.stats[1]
        reynolds = MU0 * sigma * speed * self.window_length
        if reynolds > RM_WARNING and not self.rm_warned:
            self.rm_warned = True
            physics.runtime_warnings.append(
                f'magnetic Reynolds number mu0 sigma U L = {reynolds:.3g} > {RM_WARNING:g} (U = max |u| = '
                f'{speed:.3g} m/s, L = {self.window_length:.3g} m): the induced field is no longer small against B; '
                'the inductionless MHD model (B unchanged by J) loses accuracy')

    def scalars(self) -> dict:
        """joule_loss [W] (triangles: W/m; sum of q_joule over the elements), hartmann_number B L sqrt(sigma / mu) and
        magnetic_reynolds_number mu0 sigma U L_window from the fluid-element maxima of the last publish ({} before
        one; hartmann_number NaN without fluid elements)."""
        if self.stats is None:
            return {}
        speed, sigma, flux_density, viscosity = self.stats
        hartmann = flux_density * self.length_scale * math.sqrt(sigma / viscosity) if viscosity > 0 else math.nan
        return {'joule_loss': self.joule_loss, 'hartmann_number': float(hartmann),
                'magnetic_reynolds_number': float(MU0 * sigma * speed * self.window_length)}

    def state(self) -> dict:
        return {name: self.force[axis] for axis, name in enumerate(self.force_fields)}

    def solution_arrays(self) -> dict:
        """Device arrays a snapshot solution keeps (FEMPotentialMixin.solution_state)."""
        return {'motional_force': self.force}


class MotionalCurrentsFEM2D(MotionalCurrentsFEM3D):
    """The motional part of a planar electric_currents solve on triangles (FEMPotentialPhysics.enable_motional_emf):
    the tensor model of MotionalCurrents on P0 element values. Float32 drive (6, n_elements) (rows 0-2 u x B, rows 3-5
    B per element), J_z (n_elements,) and force (2, n_elements) on the solver's array module; velocity = the flow's
    (u_x, u_y) state arrays on its own grid (Rm). The in-plane EMF (rows 0-1) is the gradient load of the potential
    (as on tetrahedra); (u x B)_z gives J_z = sigma_zz ((u x B)_z + E_z), independent of the potential, at each load:
    'open' E_z = zero net J_z weighted by sigma_zz x element area over the window elements (walls with sigma_dc carry
    return current), 'shorted' E_z = 0; J_z = 0 off the window and in an infinite-element layer. q_joule adds
    J_z^2 / sigma_zz; force f_x = J_y B_z - J_z B_y, f_y = J_z B_x - J_x B_z; the dropped f_z = J_x B_y - J_y B_x
    raises above OUT_OF_PLANE_FORCE_TOLERANCE of the in-plane force (as MotionalCurrents)."""

    axes = 2
    force_fields = FORCE_FIELDS
    mesh_text = 'triangles'

    def __init__(self, physics, circuit: str, length_scale: float, velocity):
        if circuit not in OUT_OF_PLANE_CIRCUITS:
            raise ValueError(f"out_of_plane_circuit must be one of {', '.join(OUT_OF_PLANE_CIRCUITS)}, got "
                             f'{circuit!r}')
        self.circuit = circuit
        self.current_z_host = None   # host float64 (n_elements,) J_z of the last load
        self.joule_z = None          # host float64 (n_elements,) J_z^2 / sigma_zz of the last load
        super().__init__(physics, length_scale, velocity)

    def allocate(self, physics) -> None:
        """(Re)allocate the drive, J_z and force arrays (FEMPotentialMixin.prepare); the element areas are taken at the
        next load."""
        super().allocate(physics)
        self.current_z = self.xp.zeros(self.n_elements, dtype=DTYPE)
        self.areas = None   # host float64 (n_elements,) element areas (weights of the 'open' circuit)

    def _out_of_plane(self, physics, host) -> None:
        """J_z = sigma_zz ((u x B)_z + E_z) on the window elements outside an infinite-element layer, E_z of the z
        circuit; current_z_host and joule_z (NotImplementedError: (u x B)_z in conducting layer elements)."""
        materials = physics.domain.materials
        sigma_zz = np.asarray(to_host(materials.sigma_dc_zz), dtype=np.float64)
        emf_z = host[2]
        inside = physics.system.window_elements
        infinite = physics.infinite
        if infinite is not None:
            off = infinite.layer | infinite.outside
            if (sigma_zz * emf_z)[off].any():
                raise NotImplementedError(f"electric currents '{physics.name}': a motional current inside the "
                                          'infinite-element layer is not mapped (keep the conducting fluid in the '
                                          'modelled region)')
            inside = inside & ~off
        conductance = np.where(inside, sigma_zz, 0.0)
        shift = 0.0
        if self.circuit == 'open':   # zero net J_z over the conducting window elements
            if self.areas is None:
                self.areas = np.asarray(physics.domain.element_areas(physics.system.geometry_order), dtype=np.float64)
            weight = conductance * self.areas
            total = float(weight.sum())
            shift = -float(np.dot(weight, emf_z)) / total if total > 0.0 else 0.0
        field = emf_z + shift
        self.current_z_host = conductance * field
        self.joule_z = self.current_z_host * field   # J_z^2 / sigma_zz

    def joule_terms(self, electric):
        """The in-plane terms of MotionalCurrentsFEM3D.joule_terms plus J_z^2 / sigma_zz; None before a load."""
        terms = super().joule_terms(electric)
        if self.joule_z is None:
            return terms
        return self.joule_z if terms is None else terms + self.joule_z

    def publish(self, physics, current, density, measure) -> None:
        """J_z and the force J x B per element (current: host (n_elements, 2) in-plane J, the drive's B; 0 in an
        infinite-element layer), joule_loss [W/m]; then the checks: non-finite values raise FloatingPointError, an
        out-of-plane force the planar flow cannot take raises ValueError, a magnetic Reynolds number above RM_WARNING
        warns once (physics.runtime_warnings)."""
        self._require_load(physics)
        current_z = self.current_z_host
        flux_x, flux_y, flux_z = self.flux_density.T
        force = np.empty((self.n_elements, 2))
        force[:, 0] = current[:, 1] * flux_z - current_z * flux_y
        force[:, 1] = current_z * flux_x - current[:, 0] * flux_z
        dropped = np.abs(current[:, 0] * flux_y - current[:, 1] * flux_x)
        infinite = physics.infinite
        if infinite is not None:
            off = infinite.layer | infinite.outside
            force[off] = 0.0
            dropped[off] = 0.0
        self._write_force(force)
        self.current_z[...] = self.xp.asarray(current_z, dtype=DTYPE)
        self._record(physics, density, measure, np.isfinite(force).all() and np.isfinite(dropped).all())
        in_plane = float(np.max(np.abs(force))) if force.size else 0.0
        largest_dropped = float(np.max(dropped)) if dropped.size else 0.0
        if in_plane > 0.0 and largest_dropped > OUT_OF_PLANE_FORCE_TOLERANCE * in_plane:
            raise ValueError(f"electric currents '{physics.name}': an in-plane current crosses an in-plane B: the "
                             f'out-of-plane Lorentz force (max {largest_dropped:.3g} N/m^3 vs {in_plane:.3g} in-plane) '
                             'cannot act on the planar flow. With an in-plane B the only current must be J_z: hold '
                             'one potential (0 V) and no electrode drive; with B_z no in-plane B')
        self._warn_reynolds(physics)

    def state(self) -> dict:
        return {CURRENT_Z_FIELD: self.current_z, **super().state()}

    def solution_arrays(self) -> dict:
        return {**super().solution_arrays(), 'motional_current_z': self.current_z}


def motional_fem_memory_items(n_elements: int, dimensions: int = 3) -> tuple:
    """(build items, run items, host items) of a motional drive on an element-mesh electric_currents (dimensions 3:
    tetrahedra, 2: triangles): the drive, force (and J_z) arrays (enable_motional_emf, build), the EMF transform's
    buffer and the interpolated velocity buffers (first transfer), the host float64 work of one solve (beside
    fem.diffusion.gradient_load_estimates' load temporaries; triangles: with the kept element areas)."""
    float32, float64 = 4, 8
    device, run, host = FEM_ELEMENT_VALUES[dimensions]
    build = ((f'motional drive and Lorentz force{" and J_z" if dimensions == 2 else ""} ({device} x float32 per '
              'element)', device * float32 * n_elements),)
    run = ((f'motional drive transfer buffer and interpolated flow velocity ({run} x float32 per element)',
            run * float32 * n_elements),)
    host = ((f'motional drive, current and force work per solve (host, {host} x float64 per element)',
             host * float64 * n_elements),)
    return build, run, host
