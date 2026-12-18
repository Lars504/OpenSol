"""Motional currents of the inductionless (low magnetic Reynolds number) MHD couplings on the tensor-grid
electric_currents solver: the 'motional_drive' slot (u x B and B), its in-plane EMF as a face drive of the potential
solve, the out-of-plane current J_z of an in-plane B under the end condition of the z circuit, the Lorentz force
density J x B and the Joule heat |J|^2 / sigma; the couplings and their rules: coupling/definitions_mhd.py.

Model (2D planar, u = (u_x, u_y, 0), B uniform or from a planar magnetostatics; B is never changed by J: Rm << 1):
    J = sigma (-grad V + u x B) in the plane,  div J = 0  ->  -div(sigma grad V) = -div(sigma u x B),
    J_z = sigma_zz ((u x B)_z + E_z),  E_z one constant over the window (z invariance: curl E = 0),
    f = J x B (x, y components into the flow; the z component must vanish: refused otherwise).
The in-plane EMF enters as a face drive (core.fv_diffusion_3d.face_drive_terms_3d: each half cell carries its own
sigma e L / 2, held cells none), so the drive, the potential and the published J use the same face conductances and
the current through an insulating outer face is exactly 0. E_z: 'open' = zero net J_z over the conducting window
cells (insulating end plates far along z: the Hartmann problem), 'shorted' = E_z 0 (ideally conducting end plates)."""
import math

import numpy as np

from ...core.backend import to_host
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
