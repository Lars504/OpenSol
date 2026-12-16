"""TwoPhaseFluidPhysics: the laminar_flow FluidPhysics with two immiscible fluids (multiphase 'phase_field'): a
conservative Allen-Cahn phase field (phase_field.py, three fused launches per lattice step) around the velocity-based
phase-field lattice step (lattice_phase.py), with surface tension, gravity, a density and viscosity contrast and a
wetting contact angle on walls and solids; transient only."""
import math

import numpy as np

from ...core.backend import array_module_of, host_copy, to_host, write_host_into
from ...core.constants import DTYPE, FACES
from .lattice import FACE_PERIODIC, FACE_PRESSURE, STORE_BOUNDARY
from .lattice_phase import N_PHASE_PARAMS, phase_step_kernel
from .phase_field import (MAX_MOBILITY, MIN_INTERFACE_WIDTH, N_PHASE_DERIVATIVES, phase_advance_2d,
                          phase_derivatives_2d, phase_extend_2d)
from .solver import (_AXIS_FACES, GRAPH_STEPS, MIN_TAU_OFFSET, TAU_OFFSET_WARNING, FluidPhysics, steady_march_steps,
                     to_physical)

MULTIPHASE_MODELS = ('none', 'phase_field')
PHASE_RANGE_SLACK = 1e-6      # initial phase values outside [-slack, 1 + slack] are an error


class TwoPhaseFluidPhysics(FluidPhysics):
    """2D laminar flow of two immiscible fluids (transient only; one fluid material = phase 1, phase = 1): a second
    fluid of density second_density (0 = the material's: density matched) and dynamic viscosity second_viscosity
    (phase = 0), surface_tension sigma [N/m], interface_width W [cells], phase_mobility M [lattice units, <= 1/4], the
    contact_angle [deg] through phase 1 on wall faces and solid cells, gravity (gravity_x, _y [m/s^2], the force rho(phi)
    g). Velocity-based phase-field LBM (Fakhari et al. 2017): the populations carry p* = p / (rho c_s^2) and u (so
    `_deviation` is p*), rho and the dynamic viscosity (linear in phi) are local; the published pressure is p* c_s^2
    rho(phi). Not here: pressure faces (the face rule's neighbour velocities lack the neighbours' phase forces: close the
    domain with wall / slip / inlet faces), interpolated (Bouzidi) walls, half_storage populations, a numba twin (cpu =
    numpy twins), several fluid materials. set_initial_phase places the fluids (default: phase 1 everywhere)."""

    def __init__(self, domain, time_mode: str = 'transient', relaxation_time: float = 1.0, tolerance: float = 1e-6,
                 max_steps: int = 0, precision: str = 'single', surface_tension: float = 0.0,
                 interface_width: float = 4.0, phase_mobility: float = 0.02, contact_angle: float = 90.0,
                 second_viscosity: float = 1e-3, second_density: float = 0.0, gravity_x: float = 0.0,
                 gravity_y: float = 0.0):
        if time_mode != 'transient':
            raise ValueError("multiphase 'phase_field' needs time_mode 'transient' (in a time-dependent study): the "
                             'interfaces move, a steady march has no fixed point to stop at')
        if precision != 'single':
            raise ValueError(f"multiphase 'phase_field' runs float32 populations only (stepper precision 'single'), got "
                             f'{precision!r}')
        gravity = (float(gravity_x), float(gravity_y))
        bad = [text for text, good in (
            (f'surface_tension = {surface_tension} (>= 0)', surface_tension >= 0.0),
            (f'interface_width = {interface_width} cells (>= {MIN_INTERFACE_WIDTH:g})',
             interface_width >= MIN_INTERFACE_WIDTH),
            (f'phase_mobility = {phase_mobility} (in (0, {MAX_MOBILITY:.4g}]: the explicit diffusion limit)',
             0.0 < phase_mobility <= MAX_MOBILITY),
            (f'contact_angle = {contact_angle} deg (in (0, 180))', 0.0 < contact_angle < 180.0),
            (f'second_viscosity = {second_viscosity} Pa s (> 0)', second_viscosity > 0.0),
            (f'second_density = {second_density} kg/m^3 (>= 0; 0 = the material density)', second_density >= 0.0),
            (f'gravity = {gravity} m/s^2 (finite)', all(math.isfinite(value) for value in gravity)))
            if not good]
        if bad:
            raise ValueError(f"multiphase 'phase_field' needs {', '.join(bad)}")
        self.multiphase = 'phase_field'
        self.surface_tension = float(surface_tension)
        self.interface_width = float(interface_width)
        self.phase_mobility = float(phase_mobility)
        self.contact_angle = float(contact_angle)
        self.second_viscosity = float(second_viscosity)
        self.second_density = float(second_density)
        self.gravity = gravity
        # kernel scalars: wetting cos(theta) 4 / W of the ghost values, sharpening 4 / W, mobility
        self._wetting = DTYPE(math.cos(math.radians(self.contact_angle)) * 4.0 / self.interface_width)
        self._sharpen = DTYPE(4.0 / self.interface_width)
        self._mobility = DTYPE(self.phase_mobility)
        self._initial_phase = None       # window phase of set_initial_phase until finalize applies it
        self._phase_viscosities = None   # kinematic viscosity (phase 1, phase 2) [m^2/s] (lattice refresh)
        self._density_ratio = 1.0        # rho2 / rho1 (lattice refresh)
        self._fluid_density = None       # rho1: the one fluid material's density [kg/m^3] (lattice refresh)
        self._phase = None
        super().__init__(domain, time_mode=time_mode, relaxation_time=relaxation_time, tolerance=tolerance,
                         max_steps=max_steps, precision=precision)

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """The FluidPhysics lattice, then the phase field: the phase (1 = the material's fluid) in two buffers
        (phase_advance_2d writes the other, then they swap), the wetting-extended phase, its derivatives (d/dx, d/dy,
        Laplacian) and the kernel constants; the per-cell relaxation rates of FluidPhysics are not kept (the step
        computes the rates of the phase)."""
        super().prepare(domain)
        xp = self.xp
        shape = self.window_shape
        self._omega_plus = self._omega_minus = None
        self._phase = xp.ones(shape, dtype=DTYPE)
        self._phase_spare = xp.zeros(shape, dtype=DTYPE)
        self._phase_extended = xp.zeros(shape, dtype=DTYPE)
        self._phase_derivatives = xp.zeros((N_PHASE_DERIVATIVES,) + shape, dtype=DTYPE)
        self._model_params = xp.zeros(N_PHASE_PARAMS, dtype=DTYPE)
        if self._initial_phase is not None and (self._initial_phase.shape != shape
                                                or array_module_of(self._initial_phase) is not xp):
            self._initial_phase = None

    def finalize(self) -> None:
        """FluidPhysics.finalize with the initial phase applied before the initial flow (its pressure needs the phase
        density)."""
        self._step_graphs.label = self._graph_label()
        self._refresh_lattice()
        if self._initial_phase is not None:
            self._start_from_initial_phase()
        if self._initial_flow is not None:
            self._start_from_initial_flow()

    def solution_state(self, materials=False) -> dict:
        state = super().solution_state(materials)
        state['phase'] = host_copy(self._phase)
        return state

    def restore_solution(self, state) -> None:
        super().restore_solution(state)
        if 'phase' in state:
            write_host_into(self._phase, state['phase'])

    # --- two-fluid API --------------------------------------------------------

    def set_initial_phase(self, mask, phase) -> None:
        """Initial phase (scalar or full-grid array in [0, 1]: 1 = the material's fluid, 0 = the second fluid; a tanh
        profile of width interface_width starts at equilibrium) on the window cells under the full-grid mask (later
        calls win their cells; other cells start at 1), applied at finalize."""
        xp = self.xp
        mask = xp.asarray(mask)
        if mask.shape != (self.fields.nx, self.fields.ny):
            raise ValueError(f'initial phase mask must be a full-grid {(self.fields.nx, self.fields.ny)} array, got '
                             f'{mask.shape}')
        if self._initial_phase is None:
            self._initial_phase = xp.ones(self.window_shape, dtype=DTYPE)
        values = xp.asarray(phase, dtype=DTYPE)
        xp.copyto(self._initial_phase, values[self.window] if values.ndim else values, where=mask[self.window])

    def set_conformal_boundaries(self, locator):
        """Interpolated walls are not built with a phase field (no wetting rule on Bouzidi links): None only."""
        if locator is not None:
            raise ValueError(f"laminar flow '{self.name}': multiphase 'phase_field' takes no conformal boundaries "
                             '(interpolated walls have no contact-angle rule): turn solver_defaults.'
                             'conformal_boundaries off (solids stay halfway bounce-back walls with the wetting ghost '
                             'values)')
        super().set_conformal_boundaries(None)

    def phase_window(self):
        """(wx, wy) float32 phase of the latest step (1 = the material's fluid, 0 = the second fluid, 0 on solids)."""
        return self._phase

    def solve_summary(self) -> str:
        return (super().solve_summary() + f', phase field (sigma {self.surface_tension:.4g} N/m, W '
                f'{self.interface_width:g} cells, M {self.phase_mobility:g}, contact angle {self.contact_angle:g} deg, '
                f'density ratio {self._density_ratio:.4g}, gravity {self.gravity} m/s^2)')

    # --- internals ------------------------------------------------------------

    def _refresh_lattice(self):
        """FluidPhysics._refresh_lattice, then the two fluids: one fluid material (phase 1: uniform viscosity and
        density), the density ratio, both kinematic viscosities; dt_lbm and the check interval follow the larger one
        (relaxation_time is tau+ of that fluid); the phase is zeroed off the fluid cells."""
        super()._refresh_lattice()
        xp = self.xp
        density = self._mass_density
        rho_min, rho_max = (float(value) for value in to_host(xp.stack([
            xp.where(self._fluid, density, DTYPE(np.inf)).min(), density.max()])))
        nu = self._uniform_viscosity
        if nu is None or rho_min != rho_max:
            raise ValueError(f"laminar flow '{self.name}': multiphase 'phase_field' needs one fluid material (the "
                             'material is phase 1, the second fluid is set by second_viscosity / second_density), got '
                             f'several kinematic viscosities or densities {rho_min:.4g} .. {rho_max:.4g} kg/m^3')
        self._fluid_density = rho_max
        second_density = self.second_density if self.second_density > 0.0 else rho_max
        self._density_ratio = second_density / rho_max
        second = self.second_viscosity / second_density
        self._phase_viscosities = (nu, second)
        nu_max, nu_min = max(nu, second), min(nu, second)
        self.dt_lbm = (self.relaxation_time - 0.5) * self.dx ** 2 / (3.0 * nu_max)
        periodic_axes = tuple(self.faces[lo].kind == FACE_PERIODIC for lo, _ in _AXIS_FACES.values())
        self._check_interval, self._largest_check_interval, self._max_steps = steady_march_steps(
            self.window_shape, self._shear_free_counts(), periodic_axes, self.relaxation_time, nu_min / nu_max,
            self.max_steps)
        self._phase *= self._fluid

    def _update_relaxation(self, dt):
        """model_params of lbm_phase_step for time step dt: density ratio, 4 beta = 48 sigma_lat / W, kappa = 3 sigma_lat
        W / 2 (sigma_lat = sigma dt^2 / (rho1 dx^3)), gravity g dt^2 / dx, 3 nu dt / dx^2 of both fluids; checks the
        smaller tau+ - 1/2 (the per-cell value lies between the two)."""
        offsets = tuple(3.0 * nu * dt / self.dx ** 2 for nu in self._phase_viscosities)
        smallest = min(offsets)
        if smallest < MIN_TAU_OFFSET:
            raise ValueError(f"laminar flow '{self.name}': time step {dt:.4g} s gives a lattice relaxation time tau = "
                             f'0.5 + {smallest:.3g} in the less viscous fluid (needs > 0.5 + {MIN_TAU_OFFSET:g}); a '
                             'shorter step than the fluids can take, or kinematic viscosities that differ too much '
                             'between the two fluids')
        if smallest < TAU_OFFSET_WARNING:
            self.runtime_warnings.append(f'lattice relaxation time 0.5 + {smallest:.3g} in the less viscous fluid: '
                                         'close to the stability limit (raise relaxation_time)')
        sigma = self.surface_tension * dt * dt / (self._fluid_density * self.dx ** 3)
        params = np.zeros(N_PHASE_PARAMS, dtype=DTYPE)
        params[0] = self._density_ratio
        params[1] = 48.0 * sigma / self.interface_width
        params[2] = 1.5 * sigma * self.interface_width
        params[3:5] = [value * dt * dt / self.dx for value in self.gravity]
        params[5:7] = offsets
        write_host_into(self._model_params, params)
        self._relaxation_dt = dt

    def _update_face_values(self, dt):
        """FluidPhysics._update_face_values; pressure faces are refused (the pressure rule's TRT shear term rebuilds
        the neighbours' velocity from their populations and external force only, missing their phase forces)."""
        pressure = [face for face in FACES if self.faces[face].kind == FACE_PRESSURE]
        if pressure:
            raise ValueError(f"laminar flow '{self.name}': multiphase 'phase_field' takes no pressure faces (got "
                             f"{', '.join(pressure)}); close the domain with wall / slip faces (velocity inlets are "
                             'allowed: the inflow carries the edge phase)')
        super()._update_face_values(dt)

    def _phase_density(self):
        """(wx, wy) float32 mass density [kg/m^3] of the phase: rho1 phi + rho2 (1 - phi) (clipped phase), 0 on solids."""
        clipped = self._phase.clip(0.0, 1.0)
        ratio = DTYPE(self._density_ratio)
        return self.xp.where(self._fluid, DTYPE(self._fluid_density) * (clipped + (DTYPE(1.0) - clipped) * ratio),
                             DTYPE(0.0))

    def _start_from_initial_phase(self):
        """The set_initial_phase values on the fluid cells (raises outside [0, 1] beyond PHASE_RANGE_SLACK)."""
        xp = self.xp
        values = self._initial_phase
        self._initial_phase = None
        fluid = self._fluid
        low, high = (float(value) for value in to_host(xp.stack([xp.where(fluid, values, DTYPE(np.inf)).min(),
                                                                  xp.where(fluid, values, DTYPE(-np.inf)).max()])))
        if not (low >= -PHASE_RANGE_SLACK and high <= 1.0 + PHASE_RANGE_SLACK):
            raise ValueError(f"laminar flow '{self.name}': the initial phase spans {low:.4g} .. {high:.4g} on the "
                             'fluid cells; it must lie in [0, 1] (1 = the material, 0 = the second fluid)')
        xp.copyto(self._phase, xp.where(fluid, values.clip(0.0, 1.0), DTYPE(0.0)))

    def _start_from_initial_flow(self):
        """FluidPhysics._start_from_initial_flow with p* = 3 p (dt / dx)^2 / rho(phi) (the phase density)."""
        xp = self.xp
        dt = self.dt_lbm
        velocity_scale = DTYPE(dt / self.dx)
        velocity_x, velocity_y, pressure = self._initial_flow
        self._initial_flow = None
        fluid = self._fluid
        density = self._phase_density()
        xp.copyto(self._lattice_x, xp.where(fluid, velocity_x * velocity_scale, DTYPE(0.0)))
        xp.copyto(self._lattice_y, xp.where(fluid, velocity_y * velocity_scale, DTYPE(0.0)))
        xp.copyto(self._deviation, xp.where(fluid, DTYPE(3.0) * pressure * velocity_scale * velocity_scale
                                            / xp.where(fluid, density, DTYPE(1.0)), DTYPE(0.0)))
        del velocity_x, velocity_y, pressure, density
        self._store_equilibrium()
        self._lattice_dt = dt
        self._publish()

    def _publish(self):
        """SI velocity, its magnitude and pressure p* c_s^2 rho(phi) on the window, edge-extended into the PML ring."""
        velocity_scale = self.dx / self._lattice_dt
        to_physical(self._lattice_x, self._lattice_y, self._deviation, self._fluid, self._phase_density(),
                    DTYPE(velocity_scale), DTYPE(velocity_scale ** 2 / 3.0), *self._field_windows)
        self._extend_into_ring()

    def _step_launches(self, source, target, phase, spare, store_mode):
        """((twin, arguments), ...) of one lattice step: wetting extension and derivatives of `phase`, the flow step
        from populations source to target (macros on every fluid cell; store_mode STORE_PUBLISHED publishes), the phase
        advanced by the new velocity into `spare`."""
        wx, wy, face_length = self._grid_args
        fluid, face_kind = self._fluid, self._face_kind
        uniform_force = not self._force_stride
        if store_mode == STORE_BOUNDARY:
            scales = (DTYPE(0.0), DTYPE(0.0))
        else:
            velocity_scale = self.dx / self._lattice_dt
            scales = (DTYPE(velocity_scale), DTYPE(velocity_scale ** 2 / 3.0))
        fields = self.fields
        step = (source, target, self._lattice_x, self._lattice_y, self._deviation, fluid,
                self._uniform_force_x if uniform_force else self._force_lattice_x,
                self._uniform_force_y if uniform_force else self._force_lattice_y,
                face_kind, self._face_values, wx, wy, face_length, self._force_stride, phase,
                self._phase_derivatives, self._model_params, np.int32(store_mode), fields.u_x, fields.u_y,
                fields.u_abs, fields.pressure, self._mass_density, *self._publish_grid, *scales)
        return ((phase_extend_2d, (phase, fluid, face_kind, self._wetting, wx, wy, self._phase_extended)),
                (phase_derivatives_2d, (self._phase_extended, fluid, face_kind, self._wetting, wx, wy,
                                        self._phase_derivatives)),
                (phase_step_kernel(), step),
                (phase_advance_2d, (phase, self._lattice_x, self._lattice_y, self._phase_derivatives, fluid,
                                    face_kind, self._mobility, self._sharpen, wx, wy, spare)))

    def _run_steps(self, n_steps, final_mode):
        """n_steps lattice steps of four launches each (phase_extend_2d, phase_derivatives_2d, lbm_phase_step,
        phase_advance_2d); the populations and the phase buffers swap after each. All but the last publish nothing (on
        the gpu in CUDA graphs of an even number of steps: both buffer pairs end where they started), the last at
        final_mode."""
        launch = self._launch
        silent_steps = n_steps - 1
        if silent_steps > 0:
            first, second = self._populations
            forward = self._step_launches(first, second, self._phase, self._phase_spare, STORE_BOUNDARY)
            backward = self._step_launches(second, first, self._phase_spare, self._phase, STORE_BOUNDARY)

            def run(launches):
                for twin, arguments in launches:
                    twin(*launch, arguments)
            if self.use_step_graphs and silent_steps >= 2:
                def block_of(count):
                    def block():   # fixed arguments, no sync, no allocation
                        for index in range(count):
                            run(backward if index % 2 else forward)
                    return block
                forward_arguments = tuple(value for _, arguments in forward for value in arguments)
                backward_arguments = tuple(value for _, arguments in backward for value in arguments)
                argument_key = ('phase', *(id(twin) for twin, _ in forward),
                                *(value.item() if isinstance(value, np.generic) else id(value)
                                  for value in forward_arguments))
                graph_steps = GRAPH_STEPS
                while graph_steps >= 2:
                    while silent_steps >= graph_steps:
                        # kept[1]: the forward arguments (_drop_cell_arrays drops graphs holding a freed force array)
                        self._fixed_block((graph_steps, *argument_key), (forward, forward_arguments, backward_arguments),
                                          block_of(graph_steps))
                        silent_steps -= graph_steps
                        self.total_steps += graph_steps
                    graph_steps //= 2
            for index in range(silent_steps):
                run(backward if index % 2 else forward)
                self._populations.reverse()
                self._phase, self._phase_spare = self._phase_spare, self._phase
                self.total_steps += 1
        source, target = self._populations
        for twin, arguments in self._step_launches(source, target, self._phase, self._phase_spare, final_mode):
            twin(*launch, arguments)
        self._populations.reverse()
        self._phase, self._phase_spare = self._phase_spare, self._phase
        self.total_steps += 1

