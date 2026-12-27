"""Incompressible 3D flow on the physical window of a Domain3D by a D3Q19 lattice-Boltzmann method (TRT, He-Luo, Guo
forcing; lattice3d kernels): steady (march to a steady state per solve) or transient (lattice steps per runner step);
arrays on the Domain's array module (gpu and cpu backends). Optional turbulence closures relax each cell at its own
rate (molecular + eddy viscosity from the local strain rate): 'les_smagorinsky' (LES, filter width = the cell) and
'mixing_length' (zero-equation RANS, Prandtl mixing length kappa d to the nearest no-slip surface) and 'k_epsilon'
(standard two-equation RANS with equilibrium wall functions on the wall faces, rans3d; steady, or transient URANS
from set_initial_turbulence). multiphase
'phase_field': two immiscible fluids (conservative Allen-Cahn phase field in fused kernels, phase_field3d; velocity-based
hydrodynamics with a density ratio, lattice3d MULTIPHASE) with surface tension, gravity, a viscosity contrast and a
wetting contact angle (transient only). Porous media (add_porous_medium):
Brinkman-Darcy-Forchheimer by the Guo-Zhao generalized lattice Boltzmann model (POROUS step kernel). Interior solids:
halfway bounce-back, or with set_conformal_boundaries the linear interpolated (Bouzidi) bounce-back at the drawn
walls (bouzidi.wall_links_3d, BOUZIDI step kernel); scalars() gives their momentum-exchange force.
The SI fields are published by the read of `fields`; runs of lattice steps write their macros once (_run_steps)."""
import math

import numpy as np

from ...core.backend import array_module_of, host_copy, to_host, write_host_into
from ...core.box_values import BoxValues
from ...core.constants import DTYPE, FACES_3D
from ...core.half_storage import half_bits
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver
from .lattice import (BLOCK_SIZE, FACE_KIND_NAMES, FACE_PERIODIC, FACE_PRESSURE, FACE_SLIP, FACE_VELOCITY, FACE_WALL,
                      MAGIC_LAMBDA, POPULATION_DTYPES, POPULATION_SCALE, STORE_BOUNDARY, STORE_LATTICE,
                      force_to_lattice, store_populations)
from .bouzidi import HALFWAY, N_LINKS_3D, wall_links_3d
from .lattice3d import (N_DIRECTIONS_3D, N_FACE_VALUES, N_POROUS_VALUES, VELOCITY_CHECK_BLOCKS_3D,
                        WALL_FORCE_KERNELS_3D, equilibrium_directions_3d, step_kernel_3d, to_physical_3d,
                        to_physical_two_phase_3d, velocity_check_3d)
from .rans3d import (C_MU, K_FLOOR, EPS_FLOOR, KE_CFL, KE_MODE_INITIALIZE, KE_MODE_MIXING, KE_MODE_TRANSPORT,
                     KE_MODE_URANS, N_KE_PARAMS, NU_T_MAX, SIGMA_K, ke_params, ke_update)
from .phase_field3d import (MAX_MOBILITY, MIN_INTERFACE_WIDTH, N_PHASE_DERIVATIVES, phase_advance, phase_derivatives,
                            phase_extend)
from .renderer import FluidRenderer3D
from .solver import (FLOAT32_STALL_CHANGE, FLUID_SCHEMA, MACH_LIMIT, MACH_WARNING, MIN_CHECK_DECAY, MIN_TAU_OFFSET,
                     NOISE_FLOOR_GROWTH, TAU_OFFSET_WARNING, TIME_MODES, FaceCondition, decay_per_check,
                     steady_march_steps)

FORCE_SLOTS_3D = ('body_force_x', 'body_force_y', 'body_force_z')
PROBE_QUANTITIES_3D = {'u_abs': 'm/s', 'u_x': 'm/s', 'u_y': 'm/s', 'u_z': 'm/s', 'pressure': 'Pa'}
_PUBLISHED = ('u_x', 'u_y', 'u_z', 'u_abs', 'pressure')
_SHOWN_FIELDS_3D = _PUBLISHED + FORCE_SLOTS_3D
_AXIS_FACES_3D = {'x': ('x_lo', 'x_hi'), 'y': ('y_lo', 'y_hi'), 'z': ('z_lo', 'z_hi')}
# turbulence closures: name -> the step kernel's TURBULENCE code (lattice3d.step_kernel_3d)
TURBULENCE_MODELS = {'none': 0, 'les_smagorinsky': 1, 'mixing_length': 2, 'k_epsilon': 3}
KARMAN_CONSTANT = 0.41
# generalized Newtonian viscosities: name -> the step kernel's VISCOSITY_MODEL code; the material viscosity is the
# power-law cap, the Carreau zero-shear mu0 or the Bingham plastic viscosity mu_p
VISCOSITY_MODELS = {'newtonian': 0, 'power_law': 1, 'carreau': 2, 'bingham': 3}
TAU_CEILING = 1e30            # local tau+ cap (no physical cap: reaching it is a blow-up)
# model_params: [0] Smagorinsky C_s^2 [cells^2], [1] / [2] tau+ clamp, [3] power-law K / Carreau nu_inf / Bingham yield
# stress, [4] n, [5] Carreau lambda / Papanastasiou m (lattice units); phase field: [6] density ratio r = rho2 / rho1,
# [7] 4 beta, [8] kappa (lattice surface tension), [9:12] gravity (lattice acceleration), [12] / [13] 3 nu of phase 1 /
# phase 2 (lattice tau+ - 1/2); [14:] reserved
N_MODEL_PARAMS = 16
MULTIPHASE_MODELS = ('none', 'phase_field')
PHASE_RANGE_SLACK = 1e-6      # initial phase values outside [-slack, 1 + slack] are an error


def face_axis(face) -> int:
    """0 / 1 / 2 of an outer face name (FACES_3D)."""
    return 'xyz'.index(face[0])


class FluidFields3D:
    """Full-grid float32 SI fields: velocity u_x, u_y, u_z and its magnitude u_abs [m/s], pressure [Pa] and the coupled
    body forces body_force_x / _y / _z [N/m^3], on array module xp."""

    def __init__(self, nx: int, ny: int, nz: int, xp):
        self.shape = (nx, ny, nz)
        for name in _SHOWN_FIELDS_3D:
            setattr(self, name, xp.zeros((nx, ny, nz), dtype=DTYPE))


class FluidPhysics3D(PhysicsSolver):
    """3D incompressible flow on the physical window (uniform cubic cells): cells with viscosity > 0 are fluid, the rest
    no-slip solids (halfway bounce-back); outer faces default to no-slip walls.

    turbulence_model: 'none' (laminar / DNS), 'les_smagorinsky' (LES: nu_t = (C_s dx)^2 |S|, C_s =
    smagorinsky_constant, no wall damping) or 'mixing_length' (algebraic RANS: nu_t = l^2 |S|, l = min(kappa d,
    mixing_length_max) with d the distance to the nearest solid cell or wall face, no van Driest damping; 0 = no cap).
    |S| = sqrt(2 S:S) comes from the local non-equilibrium stress, so tau+ solves tau = tau0 + 3 nu_t(tau) per cell and
    step (no extra launch). 'k_epsilon': standard k-epsilon (C_mu 0.09, C1 1.44, C2 1.92,
    sigma_k 1, sigma_eps 1.3) transported by one fused kernel per lattice step (rans3d.ke_update, local pseudo time
    step), nu_t = C_mu k^2 / eps into tau+ per cell; equilibrium wall functions on the wall faces (log law kappa 0.41, B
    5.2 at y1 = dx/2: the lattice step treats wall faces as free slip and the wall shear rho u_tau^2 enters as a force
    in the first cells); no wall function on interior solid cells (no-slip bounce-back, resolved), stationary walls
    only, no velocity inlets (no inlet turbulence boundary), zero-gradient k and eps through pressure faces. The march
    starts with the mixing-length closure, initializes k and eps from its local equilibrium, then marches k-epsilon.
    Transient (URANS): k and eps start from set_initial_turbulence (required) and advance in physical time with the
    lattice steps (KE_MODE_URANS: point-implicit, sub-stepped so that each sub-step stays within the explicit
    advection-diffusion limit; the sub-step count follows the largest coefficient sum read at the velocity checks); k
    and eps follow a change of the lattice time step (k ~ dt^2, eps ~ dt^3 in lattice units).
    The molecular tau+ may lie below 0.5 + MIN_TAU_OFFSET (high Reynolds numbers): the eddy viscosity carries the
    stability, cells with too little are clamped (counted).

    viscosity_model (not with a turbulence model; one fluid: uniform viscosity and density): 'newtonian', 'power_law'
    (mu = K |S|^(n-1) [consistency_index K Pa s^n, flow_index n], capped at the material viscosity), 'carreau' (mu =
    mu_inf + (mu0 - mu_inf) (1 + (lambda |S|)^2)^((n-1)/2), mu0 = the material viscosity [viscosity_infinity,
    carreau_time lambda s, flow_index n]) or 'bingham' (Papanastasiou: mu = mu_p + tau_y (1 - exp(-m |S|)) / |S|, mu_p =
    the material viscosity [yield_stress tau_y Pa, regularisation_time m s]); |S| from the local non-equilibrium stress
    with two fixed-point passes per step from the previous step's viscosity. dt_lbm follows the material viscosity.

    multiphase 'phase_field' (transient only; one fluid material = phase 1, phase = 1; no turbulence or viscosity
    model, no porous media): a second immiscible fluid of density second_density (0 = the material's: density matched)
    and dynamic viscosity second_viscosity (phase = 0), surface_tension sigma [N/m], interface_width W [cells],
    phase_mobility M [lattice units, <= 1/6], the contact_angle [deg] through phase 1 on walls and solids and gravity
    (gravity_x, _y, _z [m/s^2], the force rho(phi) g). Velocity-based phase-field LBM (Fakhari et al. 2017): the
    populations carry p* = p / (rho c_s^2) and u, the density rho = phi rho1 + (1 - phi) rho2 and the dynamic
    viscosity (linear in phi) are local, the force density adds mu_phi grad phi (surface tension), rho g, -p* c_s^2
    grad rho and the viscous term nu (grad u + grad u^T) . grad rho; the published pressure is p* c_s^2 rho(phi). No
    pressure faces with a density ratio (their p* needs the phase at the face: use slip / wall faces). set_initial_phase
    places the fluids (default: phase 1 everywhere).

    precision: storage of the populations ('single': float32; 'half_storage': fp16 x lattice.POPULATION_SCALE,
    arithmetic float32, gpu only) for the transient plain Newtonian flow; ValueError for a steady march (already at the
    float32 floor), a turbulence closure or viscosity model (their rate is |Pi| of the non-equilibrium populations, a
    small difference the 2^-11 relative rounding biases upwards), a phase field and porous media."""

    name = 'fluid'
    type_label = 'fluid flow 3D'
    # True: every lattice step writes all macros and every runner step publishes the SI fields (the comparison path of
    # tools_profilers profiler_solver_fluid_flow_3d; same results)
    _store_every_step = False

    def __init__(self, domain, time_mode: str = 'stationary', relaxation_time: float = 1.0, tolerance: float = 1e-6,
                 max_steps: int = 0, turbulence_model: str = 'none', smagorinsky_constant: float = 0.17,
                 mixing_length_max: float = 0.0, viscosity_model: str = 'newtonian', consistency_index: float = 0.0,
                 flow_index: float = 1.0, carreau_time: float = 0.0, viscosity_infinity: float = 0.0,
                 yield_stress: float = 0.0, regularisation_time: float = 0.0, multiphase: str = 'none',
                 surface_tension: float = 0.0, interface_width: float = 4.0, phase_mobility: float = 0.02,
                 contact_angle: float = 90.0, second_viscosity: float = 0.0, second_density: float = 0.0,
                 gravity_x: float = 0.0, gravity_y: float = 0.0, gravity_z: float = 0.0, precision: str = 'single'):
        if time_mode not in TIME_MODES:
            raise ValueError(f"time_mode must be one of {TIME_MODES}, got {time_mode!r}")
        if not 0.5 < relaxation_time:
            raise ValueError(f"relaxation_time must be > 0.5, got {relaxation_time}")
        if not tolerance > 0.0 or int(max_steps) < 0:
            raise ValueError(f"need tolerance > 0 and max_steps >= 0, got {tolerance}, {max_steps}")
        if turbulence_model not in TURBULENCE_MODELS:
            raise ValueError(f"turbulence_model must be one of {tuple(TURBULENCE_MODELS)}, got {turbulence_model!r}")
        if not smagorinsky_constant > 0.0 or not mixing_length_max >= 0.0:
            raise ValueError(f'need smagorinsky_constant > 0 and mixing_length_max >= 0, got {smagorinsky_constant}, '
                             f'{mixing_length_max}')
        self.turbulence_model = turbulence_model
        self.smagorinsky_constant = float(smagorinsky_constant)
        self.mixing_length_max = float(mixing_length_max)
        self._turbulence_code = TURBULENCE_MODELS[turbulence_model]
        self._check_viscosity_model(viscosity_model, consistency_index, flow_index, carreau_time, viscosity_infinity,
                                    yield_stress, regularisation_time)
        self.viscosity_model = viscosity_model
        self.consistency_index = float(consistency_index)
        self.flow_index = float(flow_index)
        self.carreau_time = float(carreau_time)
        self.viscosity_infinity = float(viscosity_infinity)
        self.yield_stress = float(yield_stress)
        self.regularisation_time = float(regularisation_time)
        self._viscosity_code = VISCOSITY_MODELS[viscosity_model]
        self._local_relaxation = bool(self._turbulence_code or self._viscosity_code)
        self._check_multiphase(multiphase, time_mode, surface_tension, interface_width, phase_mobility, contact_angle,
                               second_viscosity, second_density, (gravity_x, gravity_y, gravity_z))
        self._check_precision(precision, time_mode, turbulence_model, viscosity_model, multiphase)
        self.precision = precision
        self.multiphase = multiphase
        self.surface_tension = float(surface_tension)
        self.interface_width = float(interface_width)
        self.phase_mobility = float(phase_mobility)
        self.contact_angle = float(contact_angle)
        self.second_viscosity = float(second_viscosity)
        self.second_density = float(second_density)
        self.gravity = tuple(float(value) for value in (gravity_x, gravity_y, gravity_z))
        self._multiphase = multiphase == 'phase_field'
        self._initial_phase = None    # window phase of set_initial_phase until finalize applies it
        self._phase_viscosities = None   # kinematic viscosity (phase 1, phase 2) [m^2/s] (lattice refresh)
        self._density_ratio = 1.0        # rho2 / rho1 of the phase field (lattice refresh)
        # porous media: window (permeability K_x, K_y, K_z [m^2] (inf = open), porosity eps, Forchheimer c_F) of the
        # porous_medium features (first add allocates) and their lattice (D_x, D_y, D_z, E, eps) per cell for the
        # POROUS kernel
        self._porous_fields = None
        self._porous = None
        self._porous_dirty = False
        self._fluid_density = None    # the one fluid density of a viscosity model / phase field [kg/m^3] (refresh)
        self.n_clamped = 0            # cell-steps whose local tau+ hit a clamp (read at the velocity checks)
        self._clamp_warned = False
        # URANS (transient k_epsilon): the window (k [m^2/s^2], eps [m^2/s^3]) of set_initial_turbulence until finalize
        # applies it, the lattice dt the k / eps buffers are expressed in, the ke_update sub-steps per lattice step
        self._initial_turbulence = None
        self._ke_started = False
        self._ke_dt = None
        self._ke_substeps = 1
        self._ke_nu_lattice = None
        self._ke_resolution_warned = False
        self.time_mode = time_mode
        self.relaxation_time = float(relaxation_time)
        self.tolerance = float(tolerance)
        self.max_steps = int(max_steps)
        self.material_schema = dict(FLUID_SCHEMA)
        self.faces = {face: FaceCondition(FACE_WALL) for face in FACES_3D}
        self.probes = []
        self.runtime_warnings = []
        self.n_solves = 0
        self.n_unconverged = 0
        self.last_warning = None
        self.total_steps = 0
        self.last_march_steps = 0
        self.last_remaining = math.nan
        self.peak_mach = 0.0
        self.dt_lbm = None
        self._fields = None
        self._publish_due = False     # the lattice is newer than _fields (published by the next read of `fields`)
        self._fluid = None
        self._applied_force = None    # window (3, wx, wy, wz) float32 of the body_force features (first add allocates)
        self._initial_flow = None     # window (u_x, u_y, u_z, p) of set_initial_flow until finalize applies them
        self._force_present = False
        self._mach_warned = False
        # Interpolated walls (solver_defaults.conformal_boundaries): the geometry locator (None = halfway); the wall
        # tables (bouzidi.wall_links_3d) of the host fluid mask / periodic spans they were built for, located or
        # halfway (the momentum-exchange force of halfway walls builds them on first use)
        self._locator = None
        self.n_wall_links = 0
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the material arrays, check the window has uniform cubic cells, allocate fields and lattice."""
        self.domain = domain
        self.xp = xp = domain.xp
        if getattr(domain, 'dimensions', 2) != 3:
            raise ValueError(f"{self.type_label} '{self.name}' needs a 3D domain (size_z)")
        if self.precision == 'half_storage' and xp is np:
            raise ValueError(f"{self.type_label} '{self.name}': half_storage (fp16 populations) runs on the gpu "
                             "backend only (use precision 'single')")
        domain.materials.add_properties(self.material_schema)
        grid_shape = tuple(int(count) for count in domain.materials.shape)
        window = tuple(slice(*axis_window.indices(count)[:2]) for axis_window, count in
                       zip(domain.physical_window(), grid_shape))
        self.window = window
        self.window_shape = tuple(axis_window.stop - axis_window.start for axis_window in window)
        widths = np.concatenate([np.asarray(axis_widths)[axis_window]
                                 for axis_widths, axis_window in zip(domain.cell_widths(), window)])
        if not np.allclose(widths, widths[0], rtol=1e-6, atol=0.0):
            raise ValueError(f"{self.type_label} '{self.name}' needs a uniform mesh with cubic cells on the physical "
                             f'window (cell widths from {widths.min():.4g} to {widths.max():.4g} m): set the mesh mode '
                             'to uniform')
        self.dx = float(widths[0])
        wx, wy, wz = self.window_shape
        self.n_cells = wx * wy * wz
        self.face_lengths = {face: (wy * wz, wx * wz, wx * wy)[face_axis(face)] for face in FACES_3D}
        self.face_length = max(self.face_lengths.values())
        if (self._fields is None or self._fields.shape != grid_shape or array_module_of(self._fields.u_x) is not xp):
            self._fields = FluidFields3D(*grid_shape, xp)
        self._publish_due = False
        shape = self.window_shape
        # stored populations (float32, or fp16 x POPULATION_SCALE): written by the step kernel and _store_equilibrium,
        # read by the step and wall-force kernels, all through one storage preamble (lattice3d.population_storage)
        population_dtype = POPULATION_DTYPES[self.precision]
        self._populations = [xp.zeros((N_DIRECTIONS_3D,) + shape, dtype=population_dtype) for _ in range(2)]
        # velocity in two buffers: a step reads the previous one (pressure faces: neighbour velocities) and writes the
        # other
        self._velocities = [xp.zeros((3,) + shape, dtype=DTYPE) for _ in range(2)]
        self._deviation = xp.zeros(shape, dtype=DTYPE)
        self._saved = xp.zeros((3,) + shape, dtype=DTYPE) if self.time_mode == 'stationary' else None
        # [0:2] the velocity check maxima, [2] the clamp counter of the local relaxation, [3] the largest k-epsilon
        # coefficient sum of URANS (float bits): one host read per check
        self._counters = xp.zeros(4, dtype=np.uint32)
        self._check_maxima = self._counters[:2]
        self._clamp_count = self._counters[2:]
        self._check_launch = ((min(VELOCITY_CHECK_BLOCKS_3D, (self.n_cells + BLOCK_SIZE - 1) // BLOCK_SIZE),),
                              (BLOCK_SIZE,))
        self._fluid = xp.zeros(shape, dtype=np.bool_)
        self._mass_density = xp.zeros(shape, dtype=DTYPE)
        self._omega_plus = self._omega_minus = None      # per-cell rates (several fluid viscosities)
        self._uniform_omega_plus = xp.ones(1, dtype=DTYPE)
        self._uniform_omega_minus = xp.ones(1, dtype=DTYPE)
        self._relaxation_stride = np.int32(0)
        self._force_lattice = None                        # per-cell lattice acceleration (3, wx, wy, wz)
        self._uniform_force = xp.zeros(3, dtype=DTYPE)
        self._force_stride = np.int32(0)
        self._face_kind = xp.zeros(len(FACES_3D), dtype=np.int32)
        self._face_values = xp.zeros((len(FACES_3D), N_FACE_VALUES, self.face_length), dtype=DTYPE)
        self._face_values_host = np.zeros((len(FACES_3D), N_FACE_VALUES, self.face_length), dtype=DTYPE)
        # local relaxation (turbulence): the rate each cell relaxed with in the last step (read back by the pressure
        # faces' shear term and the effective viscosity), the per-cell mixing length^2 and the model constants;
        # 1-element placeholders the kernel never reads otherwise
        placeholder = xp.zeros(1, dtype=DTYPE)
        self._omega_effective = xp.ones(shape, dtype=DTYPE) if self._local_relaxation else placeholder
        self._k_epsilon = self.turbulence_model == 'k_epsilon'
        self._urans = self._k_epsilon and self.time_mode == 'transient'
        self._mixing_length_sq = (xp.zeros(shape, dtype=DTYPE) if self.turbulence_model == 'mixing_length'
                                  or (self._k_epsilon and not self._urans) else placeholder)
        # k-epsilon: k and eps in two buffers each (ke_update writes the other), the lattice eddy viscosity, the per-cell
        # force (body forces + wall shear), the constants, the face kinds with the walls (the step gets them as slip)
        # and the stage of the march (KE_MODE_*)
        ke = self._k_epsilon
        self._ke_k = [xp.zeros(shape, dtype=DTYPE) for _ in range(2)] if ke else None
        self._ke_eps = [xp.ones(shape, dtype=DTYPE) for _ in range(2)] if ke else None
        self._eddy_viscosity = xp.zeros(shape, dtype=DTYPE) if ke else placeholder
        self._ke_force = xp.zeros((3,) + shape, dtype=DTYPE) if ke else None
        self._ke_params = xp.zeros(N_KE_PARAMS, dtype=DTYPE) if ke else None
        self._ke_face_kind = xp.zeros(len(FACES_3D), dtype=np.int32) if ke else None
        self._ke_mode = KE_MODE_URANS if self._urans else KE_MODE_MIXING
        self._ke_started = False
        self._ke_dt = None
        if self._initial_turbulence is not None and (self._initial_turbulence.shape[1:] != shape
                                                     or array_module_of(self._initial_turbulence) is not xp):
            self._initial_turbulence = None
        self._model_params = xp.zeros(N_MODEL_PARAMS, dtype=DTYPE)
        # phase field: the phase (1 = the material's fluid) in two buffers (phase_advance writes the other), the phase
        # with the wetting values on solid cells and its derivatives (d/dx, d/dy, d/dz, Laplacian) of each step
        self._phase = xp.ones(shape, dtype=DTYPE) if self._multiphase else placeholder
        self._phase_spare = xp.zeros(shape, dtype=DTYPE) if self._multiphase else None
        self._phase_extended = xp.zeros(shape, dtype=DTYPE) if self._multiphase else None
        self._phase_derivatives = (xp.zeros((N_PHASE_DERIVATIVES,) + shape, dtype=DTYPE) if self._multiphase
                                   else placeholder)
        if self._initial_phase is not None and (self._initial_phase.shape != shape
                                                or array_module_of(self._initial_phase) is not xp):
            self._initial_phase = None
        if self._porous_fields is not None and (self._porous_fields[0].shape != shape
                                                or array_module_of(self._porous_fields[0]) is not xp):
            self._porous_fields = None
        self._porous = (xp.zeros((N_POROUS_VALUES,) + shape, dtype=DTYPE) if self._porous_fields is not None
                        else placeholder)
        self._porous_dirty = self._porous_fields is not None
        self._edge_density = None
        self._grid_args = (np.int32(wx), np.int32(wy), np.int32(wz), np.int32(self.face_length))
        self._launch = ((self.n_cells + BLOCK_SIZE - 1) // BLOCK_SIZE,), (BLOCK_SIZE,)
        self._field_windows = tuple(getattr(self._fields, name)[window] for name in _PUBLISHED)
        if self._applied_force is not None and (self._applied_force.shape[1:] != shape
                                                or array_module_of(self._applied_force) is not xp):
            self._applied_force = None
            self._force_present = False
        self._lattice_dt = None
        self._relaxation_dt = None
        self._uniform_viscosity = None
        self._check_interval = self._largest_check_interval = 100
        self._max_steps = 0
        self._last_check_step = 0
        self._no_wall_row = xp.full(1, -1, dtype=np.int32)    # kernel stand-ins while halfway
        self._no_wall_fraction = xp.full(N_LINKS_3D, HALFWAY, dtype=DTYPE)
        self._wall_key = None            # (host fluid mask, periodic spans, located) the wall tables were built for
        self._wall_row = self._wall_cells = self._wall_fraction = self._wall_force = None
        self._n_wall_rows = 0
        self._force_ready = False        # the populations hold a lattice step (the wall force is defined)
        self._lattice_dirty = self._force_dirty = self._solution_dirty = self._faces_dirty = True

    def finalize(self) -> None:
        self._refresh_lattice()
        if self._initial_phase is not None:
            self._start_from_initial_phase()
        if self._initial_flow is not None:
            self._start_from_initial_flow()
        if self._initial_turbulence is not None:
            self._start_from_initial_turbulence()

    def materials_changed(self, names) -> None:
        if set(FLUID_SCHEMA) & set(names):
            self._lattice_dirty = self._force_dirty = self._solution_dirty = self._faces_dirty = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """stationary: march to a steady state when the materials, forces or faces changed (always at the first call);
        transient: advance dt in ceil(dt / dt_lbm) lattice steps."""
        t = 0.0 if t is None else float(t)
        finite_step = dt is not None and math.isfinite(dt)
        if self.time_mode == 'transient':
            n_steps = self._begin_transient(dt)
            self._run_steps(n_steps)
            self._check_health()
            self._lattice_advanced()
            self.n_solves += 1
            self._record_probes(t + dt)
            return
        if self._lattice_dirty:
            self._refresh_lattice()
        re_solve = self._solution_dirty or self.n_solves == 0
        if re_solve:
            self._prepare_lattice(self.dt_lbm)
            self._march_to_steady()
            self._lattice_advanced()
            self.n_solves += 1
            self._solution_dirty = False
        if re_solve or not finite_step:
            self._record_probes(t)

    def advance_ticks(self, n_ticks, t, dt, stop_time):
        """MultiphysicsRunner hand-off: up to n_ticks steps of dt while t < stop_time, the ticks of the step loop (same
        lattice steps, health checks at the same step counts); returns (ticks run, t after them). Between two checks
        only the last lattice step writes every macro (_run_steps). A steady solve and a run with probes (they record
        every tick) go tick by tick."""
        n_ticks, t, dt = int(n_ticks), float(t), float(dt)
        n_run = 0
        if self.time_mode == 'stationary' or self.probes or self._store_every_step:
            while n_run < n_ticks and t < stop_time:
                self.step(t, dt)
                t += dt
                n_run += 1
            return n_run, t
        while n_run < n_ticks and t < stop_time:
            t += dt
            n_run += 1
        if n_run:
            n_steps = self._begin_transient(dt)
            remaining = n_run
            while remaining:
                to_check = self._check_interval - (self.total_steps - self._last_check_step)
                ticks = min(remaining, max(1, -(-to_check // n_steps)))
                self._run_steps(ticks * n_steps)
                self._check_health()
                remaining -= ticks
            self._lattice_advanced()
            self.n_solves += n_run
        return n_run, t

    def _begin_transient(self, dt) -> int:
        """Lattice steps per runner step of dt, the lattice ready for them (refreshed, scaled to dt / steps)."""
        if self._lattice_dirty:
            self._refresh_lattice()
        if dt is None or not math.isfinite(dt):
            raise ValueError(f"{self.type_label} '{self.name}' is transient: step needs a finite dt (use "
                             "time_mode 'stationary' for a steady solve)")
        if self._urans and not self._ke_started:
            raise ValueError(f"{self.type_label} '{self.name}': transient turbulence_model 'k_epsilon' (URANS) "
                             'needs the starting k and epsilon: add an initial_turbulence feature')
        n_steps = max(1, math.ceil(dt / self.dt_lbm * (1.0 - 1e-9)))
        self._prepare_lattice(dt / n_steps)
        return n_steps

    def _check_health(self):
        """NaN / Mach check (one host read) when _check_interval lattice steps passed since the last one."""
        if self.total_steps - self._last_check_step >= self._check_interval:
            self._velocity_change()

    def _lattice_advanced(self):
        """The lattice holds a new state: the SI fields are published by the next read of `fields`."""
        self._publish_due = True
        if self._store_every_step:
            self._publish()

    def dt_limit(self) -> float:
        if self.time_mode == 'stationary':
            return math.inf
        if self._lattice_dirty:
            self._refresh_lattice()
        return self.dt_lbm

    @property
    def fields(self) -> FluidFields3D:
        """The SI fields of the current lattice state (published here when it advanced since the last read)."""
        if self._publish_due:
            self._publish()
        return self._fields

    def state(self) -> dict:
        fields = self.fields
        return {**{name: getattr(fields, name) for name in _SHOWN_FIELDS_3D},
                'viscosity': self.domain.materials.viscosity}

    def inject_source(self, name: str, array) -> None:
        if name not in FORCE_SLOTS_3D:
            raise ValueError(f"{self.type_label} '{self.name}' accepts sources {list(FORCE_SLOTS_3D)}; got '{name}'")
        self.xp.copyto(getattr(self._fields, name), self.xp.asarray(array, dtype=DTYPE))
        self._force_dirty = self._solution_dirty = self._force_present = True

    def renderer(self):
        return FluidRenderer3D(self)

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ------------------
    def solution_state(self, materials=False) -> dict:
        state = {'fields': {name: host_copy(getattr(self.fields, name)) for name in _SHOWN_FIELDS_3D},
                 'total_steps': self.total_steps}
        if self._multiphase:
            state['phase'] = host_copy(self._phase)
        if self._k_epsilon and self._ke_mode in (KE_MODE_TRANSPORT, KE_MODE_URANS):
            state['k_epsilon'] = (host_copy(self._ke_k[0]), host_copy(self._ke_eps[0]))
        if materials:
            state['viscosity'] = host_copy(self.domain.materials.viscosity)
            state['fluid'] = host_copy(self._fluid)
        return state

    def restore_solution(self, state) -> None:
        self._publish_due = False   # the stored fields replace the published ones; the lattice stays live
        for name, values in state['fields'].items():
            write_host_into(getattr(self._fields, name), values)
        self.total_steps = state['total_steps']
        if 'phase' in state:
            write_host_into(self._phase, state['phase'])
        if 'k_epsilon' in state and self._k_epsilon:
            write_host_into(self._ke_k[0], state['k_epsilon'][0])
            write_host_into(self._ke_eps[0], state['k_epsilon'][1])
            self._ke_mode = KE_MODE_URANS if self._urans else KE_MODE_TRANSPORT
        if 'viscosity' in state:
            write_host_into(self.domain.materials.viscosity, state['viscosity'])
            write_host_into(self._fluid, state['fluid'])

    # --- fluid API (features, scripts) -------------------------------------------

    def set_wall(self, face: str, velocity=(0.0, 0.0, 0.0)) -> None:
        """No-slip wall on an outer face moving along itself at velocity (u_x, u_y, u_z) [m/s] (each a scalar, an
        (nx, ny, 1) / full-grid array or BoxValues); the component normal to the face must be 0."""
        axis = self._check_face(face)
        if len(velocity) != 3:
            raise ValueError(f'wall velocity needs three components (u_x, u_y, u_z), got {len(velocity)}')
        profile = np.stack([self._face_profile(face, value) for value in velocity])
        if np.any(profile[axis] != 0.0):
            raise ValueError(f"{self.type_label} '{self.name}': the wall on {face} has a velocity component normal to "
                             f"the face (u_{'xyz'[axis]} up to {np.max(np.abs(profile[axis])):.4g} m/s); a wall moves "
                             'along itself only (use inlet_velocity for flow through a face)')
        self._set_face(face, FaceCondition(FACE_WALL, profile))

    def set_slip(self, face: str) -> None:
        """Free-slip face: specular reflection (no normal flow, no shear)."""
        self._set_face(face, FaceCondition(FACE_SLIP))

    def set_velocity_inlet(self, face: str, normal_velocity) -> None:
        """Prescribed inward normal velocity [m/s] (scalar, (nx, ny, 1) / full-grid array or BoxValues)."""
        self._set_face(face, FaceCondition(FACE_VELOCITY, self._face_profile(face, normal_velocity)))

    def set_pressure(self, face: str, pressure) -> None:
        """Prescribed gauge pressure [Pa] (scalar, (nx, ny, 1) / full-grid array or BoxValues) on an outer face."""
        self._set_face(face, FaceCondition(FACE_PRESSURE, self._face_profile(face, pressure)))

    def set_periodic(self, axis: str) -> None:
        """Periodic pair of faces along axis 'x', 'y' or 'z'."""
        if axis not in _AXIS_FACES_3D:
            raise ValueError(f"axis must be one of {tuple(_AXIS_FACES_3D)}, got {axis!r}")
        for face in _AXIS_FACES_3D[axis]:
            self._set_face(face, FaceCondition(FACE_PERIODIC))

    def set_face_value(self, face: str, value) -> None:
        """New SI value (scalar or array) of a velocity inlet / pressure face that keeps its kind (a value of t): the
        lattice face values refresh before the next step."""
        self._check_face(face)
        condition = self.faces[face]
        if condition.kind not in (FACE_VELOCITY, FACE_PRESSURE):
            raise ValueError(f"{self.type_label} '{self.name}': face {face} ({FACE_KIND_NAMES[condition.kind]}) has no "
                             'scalar value to set (velocity inlet and pressure faces have)')
        condition.profile = self._face_profile(face, value)
        self._faces_dirty = self._solution_dirty = True

    def set_initial_flow(self, mask, u_x=0.0, u_y=0.0, u_z=0.0, pressure=0.0) -> None:
        """Initial velocity [m/s] and gauge pressure [Pa] (scalars, arrays or BoxValues) on the window cells under the
        full-grid mask (later calls win their cells), applied at finalize (equilibrium populations at dt_lbm)."""
        xp = self.xp
        mask_window = self._window_mask(mask, 'initial flow')
        if self._initial_flow is None:
            self._initial_flow = tuple(xp.zeros(self.window_shape, dtype=DTYPE) for _ in range(4))
        for target, value in zip(self._initial_flow, (u_x, u_y, u_z, pressure)):
            if isinstance(value, BoxValues):
                value.copy_masked_to(target, mask_window, self.window)
            else:
                xp.copyto(target, xp.asarray(self._window_values(value), dtype=DTYPE), where=mask_window)

    def set_initial_phase(self, mask, phase) -> None:
        """Initial phase (scalar, array or BoxValues in [0, 1]: 1 = the material's fluid, 0 = the second fluid; a tanh
        profile of width interface_width starts at equilibrium) on the window cells under the full-grid mask (later
        calls win their cells; other cells start at 1), applied at finalize. Needs multiphase 'phase_field'."""
        if not self._multiphase:
            raise ValueError(f"{self.type_label} '{self.name}': an initial phase needs multiphase 'phase_field' (got "
                             f'{self.multiphase!r})')
        xp = self.xp
        mask_window = self._window_mask(mask, 'initial phase')
        if self._initial_phase is None:
            self._initial_phase = xp.ones(self.window_shape, dtype=DTYPE)
        if isinstance(phase, BoxValues):
            phase.copy_masked_to(self._initial_phase, mask_window, self.window)
        else:
            xp.copyto(self._initial_phase, xp.asarray(self._window_values(phase), dtype=DTYPE), where=mask_window)

    def set_initial_turbulence(self, mask, k, epsilon) -> None:
        """Starting turbulent kinetic energy k [m^2/s^2] and dissipation rate epsilon [m^2/s^3] (scalars, arrays or
        BoxValues; k >= 0, epsilon > 0) of a transient k_epsilon run (URANS) on the window cells under the full-grid
        mask (later calls win their cells; other cells start at the floors, i.e. laminar), applied at finalize."""
        if not self._urans:
            raise ValueError(f"{self.type_label} '{self.name}': initial turbulence needs turbulence_model 'k_epsilon' "
                             "in a transient run (time_mode 'transient' in a time-dependent study); the steady march "
                             'starts k and epsilon from the mixing-length equilibrium')
        xp = self.xp
        mask_window = self._window_mask(mask, 'initial turbulence')
        if self._initial_turbulence is None:
            self._initial_turbulence = xp.zeros((2,) + self.window_shape, dtype=DTYPE)
        for target, value in zip(self._initial_turbulence, (k, epsilon)):
            if isinstance(value, BoxValues):
                value.copy_masked_to(target, mask_window, self.window)
            else:
                xp.copyto(target, xp.asarray(self._window_values(value), dtype=DTYPE), where=mask_window)

    def turbulence_window(self, quantity):
        """(wx, wy, wz) float32 SI k [m^2/s^2] ('k') or epsilon [m^2/s^3] ('epsilon') of k_epsilon (0 on solids, 0
        before k and eps exist; zeros without k_epsilon)."""
        xp = self.xp
        units_dt = self._ke_dt if self._urans else self._lattice_dt
        if not self._k_epsilon or units_dt is None or self._ke_mode == KE_MODE_MIXING:
            return xp.zeros(self.window_shape, dtype=DTYPE)
        if quantity == 'k':
            return self._ke_k[0] * DTYPE((self.dx / units_dt) ** 2)
        if quantity == 'epsilon':
            return self._ke_eps[0] * DTYPE(self.dx ** 2 / units_dt ** 3)
        raise ValueError(f"turbulence quantity must be 'k' or 'epsilon', got {quantity!r}")

    def add_porous_medium(self, mask, permeability, porosity=1.0, forchheimer=0.0, permeability_x=0.0,
                          permeability_y=0.0, permeability_z=0.0) -> None:
        """Porous medium on the window fluid cells under the full-grid mask (later calls win their cells): permeability
        K [m^2] > 0, porosity eps in (0, 1], Forchheimer coefficient c_F >= 0 (scalars, arrays or BoxValues);
        permeability_x / _y / _z: a diagonal (anisotropic) permeability along the axes (a plain 0 takes the isotropic
        permeability for that axis). Guo-Zhao generalized lattice Boltzmann: the published velocity is the superficial
        (Darcy) velocity, the drag eps nu / K_a u_a + eps c_F / sqrt(K) |u| u_a (K = (K_x K_y K_z)^(1/3) in the
        Forchheimer term) is implicit in the step; the Brinkman viscosity is the fluid's (with les_smagorinsky /
        mixing_length plus the eddy viscosity, the Darcy drag keeping the molecular one; with a viscosity model the
        effective viscosity of the previous step in both). Principal axes along x, y, z only (no rotated tensor). Not
        with k_epsilon (no porous k / eps source terms), a phase field or half_storage populations."""
        if self.precision != 'single':
            raise ValueError(f"{self.type_label} '{self.name}': a porous medium runs with the single-precision stepper "
                             f'only, got {self.precision}')
        if self._k_epsilon or self._multiphase:
            model = "turbulence_model 'k_epsilon'" if self._k_epsilon else f'multiphase {self.multiphase!r}'
            raise ValueError(f"{self.type_label} '{self.name}': a porous medium takes no {model} (k-epsilon has no "
                             'porous k / eps source terms; the phase field no porous momentum)')
        xp = self.xp
        mask_window = self._window_mask(mask, 'porous medium')
        if self._porous_fields is None:
            shape = self.window_shape
            self._porous_fields = (*(xp.full(shape, np.inf, dtype=DTYPE) for _ in range(3)),
                                   xp.ones(shape, dtype=DTYPE), xp.zeros(shape, dtype=DTYPE))
            self._porous = xp.zeros((N_POROUS_VALUES,) + shape, dtype=DTYPE)

        def isotropic_axis(value):
            return (np.ndim(value) == 0 and not isinstance(value, BoxValues) and array_module_of(value) is np
                    and float(value) == 0.0)
        axes = tuple(permeability if isotropic_axis(value) else value
                     for value in (permeability_x, permeability_y, permeability_z))
        for target, value in zip(self._porous_fields, (*axes, porosity, forchheimer)):
            if isinstance(value, BoxValues):
                value.copy_masked_to(target, mask_window, self.window)
            else:
                xp.copyto(target, xp.asarray(self._window_values(value), dtype=DTYPE), where=mask_window)
        *permeabilities, porosity_w, forchheimer_w = self._porous_fields
        bad = [int(value) for value in to_host(xp.stack([
            sum((mask_window & ~(values > 0.0)).sum() for values in permeabilities),
            (mask_window & ~((porosity_w > 0.0) & (porosity_w <= 1.0))).sum(),
            (mask_window & ~(forchheimer_w >= 0.0)).sum()]))]
        if any(bad):
            raise ValueError(f"{self.type_label} '{self.name}': porous medium values out of range on "
                             f'{bad[0]} cell-axes (permeability <= 0), {bad[1]} cells (porosity outside (0, 1]), '
                             f'{bad[2]} cells (forchheimer < 0)')
        self._porous_dirty = self._solution_dirty = True

    def add_body_force(self, mask, f_x=0.0, f_y=0.0, f_z=0.0) -> None:
        """Add a body force density [N/m^3] (scalars, (nx, ny, 1) / full-grid arrays or BoxValues) on the window cells
        under the full-grid mask."""
        xp = self.xp
        mask_window = self._window_mask(mask, 'body force')
        for component, value in enumerate((f_x, f_y, f_z)):
            if np.ndim(value) == 0 and not isinstance(value, BoxValues) and array_module_of(value) is np \
                    and float(value) == 0.0:
                continue
            if self._applied_force is None:
                self._applied_force = xp.zeros((3,) + self.window_shape, dtype=DTYPE)
            target = self._applied_force[component]
            if isinstance(value, BoxValues):
                value.add_masked_to(target, mask_window, self.window)
            else:
                target += xp.where(mask_window, xp.asarray(self._window_values(value), dtype=DTYPE), DTYPE(0.0))
            self._force_present = True
        self._force_dirty = self._solution_dirty = True

    def add_probe(self, ix: int, iy: int, iz: int, component: str = 'u_abs') -> FieldProbe:
        """Record `component` (PROBE_QUANTITIES_3D) at full-grid window cell (ix, iy, iz) whenever step records."""
        if component not in PROBE_QUANTITIES_3D:
            raise ValueError(f"probe component must be one of {list(PROBE_QUANTITIES_3D)}, got {component!r}")
        if not all(axis_window.start <= index < axis_window.stop for axis_window, index in
                   zip(self.window, (ix, iy, iz))):
            raise ValueError(f'flow probe cell ({ix}, {iy}, {iz}) lies outside the physical window')
        probe = FieldProbe(ix, iy, component, iz=iz)
        self.probes.append(probe)
        return probe

    def add_probe_at(self, x: float, y: float, z: float, component: str = 'u_abs') -> FieldProbe:
        self.domain.validate_physical_pos(x, y, z, 'Flow probe')
        return self.add_probe(*self.domain.pos_to_cell(x, y, z), component)

    def set_conformal_boundaries(self, locator) -> None:
        """Interpolated (Bouzidi) bounce-back at the drawn solid walls: locator.material_index(x, y, z) (model.
        boundary_locator.GeometryLocator, duck-typed) locates each wall along its links; None = halfway."""
        self._locator = locator
        self._wall_key = None
        self._lattice_dirty = self._solution_dirty = True

    def scalars(self) -> dict:
        """Momentum-exchange force on the interior solid cells of the window [N] (solid_force_x, _y, _z: the fluid's
        pull on every solid cell, of the latest lattice step; outer-face walls not included); empty before the first
        step and with a phase field (its pressure carries the phase density)."""
        if not self._force_ready or self._multiphase:
            return {}
        self._wall_tables(located=self._locator is not None)
        if self._n_wall_rows == 0:
            return {'solid_force_x': 0.0, 'solid_force_y': 0.0, 'solid_force_z': 0.0}
        wx, wy, wz = self._grid_args[:3]
        launch = ((self._n_wall_rows + BLOCK_SIZE - 1) // BLOCK_SIZE,), (BLOCK_SIZE,)
        WALL_FORCE_KERNELS_3D[self.precision](*launch, (
            self._populations[1], self._fluid, self._face_kind, self._wall_cells, self._wall_fraction,
            self._mass_density, np.int32(self._n_wall_rows), wx, wy, wz, self._wall_force))
        totals = to_host(self._wall_force.sum(axis=1, dtype=np.float64))
        scale = self.dx ** 4 / self._lattice_dt ** 2
        return {f'solid_force_{axis}': float(value) * scale for axis, value in zip('xyz', totals)}

    @property
    def fluid_mask(self):
        """bool window mask of the fluid cells (valid after finalize)."""
        return self._fluid

    @property
    def lattice_velocity(self):
        """(3, wx, wy, wz) float32 lattice velocity of the latest step (renderer, diagnostics)."""
        return self._velocities[0]

    def effective_viscosity_window(self):
        """(wx, wy, wz) dynamic viscosity [Pa s] the latest step relaxed with: rho (1/omega+ - 1/2) dx^2 / (3 dt) of the
        local rates (molecular + eddy viscosity), 0 on solids; a phase field: the viscosity interpolated in the phase;
        otherwise the materials' viscosity."""
        xp = self.xp
        if self._multiphase and self._fluid_density is not None:
            first = self._fluid_density * self._phase_viscosities[0]
            second = self.second_viscosity
            return xp.where(self._fluid, DTYPE(second) + DTYPE(first - second) * self._phase.clip(0.0, 1.0),
                            DTYPE(0.0))
        if not self._local_relaxation or self._lattice_dt is None:
            return self.domain.materials.viscosity[self.window]
        scale = DTYPE(self.dx ** 2 / (3.0 * self._lattice_dt))
        return xp.where(self._fluid, self._mass_density * (DTYPE(1.0) / self._omega_effective - DTYPE(0.5)) * scale,
                        DTYPE(0.0))

    def phase_window(self):
        """(wx, wy, wz) float32 phase of the latest step (1 = the material's fluid, 0 = the second fluid, 0 on solids);
        without a phase field 1 on the fluid cells."""
        if self._multiphase:
            return self._phase
        return self._fluid.astype(DTYPE)

    def work_counters(self) -> dict:
        return {'lattice_steps': self.total_steps, 'solves': self.n_solves}

    def solve_summary(self) -> str:
        dt_text = 'not set (before finalize)' if self.dt_lbm is None else f'{self.dt_lbm:.4g} s'
        n_fluid = 0 if self._fluid is None else int(self._fluid.sum())
        closure = '' if not self._local_relaxation else f', {self._local_model_label}'
        if self._multiphase:
            closure += (f', phase field (sigma {self.surface_tension:.4g} N/m, W {self.interface_width:g} cells, '
                        f'contact angle {self.contact_angle:g} deg, density ratio {self._density_ratio:.4g}, gravity '
                        f'{self.gravity} m/s^2)')
        if self._porous_fields is not None:
            finite = self.xp.isfinite
            n_porous = int((self._fluid & (finite(self._porous_fields[0]) | finite(self._porous_fields[1])
                                           | finite(self._porous_fields[2]))).sum())
            closure += f', porous media (Guo-Zhao) on {n_porous} cells'
        clamped = f', {self.n_clamped} clamped cell-steps' if self.n_clamped else ''
        if self._locator is not None:
            closure += f', {self.n_wall_links} interpolated (Bouzidi) wall links'
        storage = ', fp16 populations' if self.precision == 'half_storage' else ''
        return (f'lattice Boltzmann D3Q19 TRT{storage}{closure}, {n_fluid} fluid cells, dt_lbm = {dt_text}, '
                f'{self.total_steps} lattice steps (last steady march {self.last_march_steps}), peak lattice Mach '
                f'{self.peak_mach:.3g}{clamped}')

    # --- internals ------------------------------------------------------------

    @property
    def _local_model_label(self):
        if self._turbulence_code:
            return f'turbulence {self.turbulence_model}'
        return f'viscosity model {self.viscosity_model}'

    @staticmethod
    def _check_precision(precision, time_mode, turbulence_model, viscosity_model, multiphase):
        """half_storage runs the transient plain Newtonian flow only (class docstring; porous media: add_porous_medium,
        the cpu: prepare)."""
        if precision not in POPULATION_DTYPES:
            raise ValueError(f"precision must be one of {', '.join(POPULATION_DTYPES)}, got {precision!r}")
        if precision == 'single':
            return
        if time_mode != 'transient':
            raise ValueError('half_storage (fp16 populations) runs transient flow only: the steady march already sits '
                             'at the float32 rounding floor')
        models = [f'{name} {value!r}' for name, value, plain in
                  (('turbulence_model', turbulence_model, 'none'), ('viscosity_model', viscosity_model, 'newtonian'),
                   ('multiphase', multiphase, 'none')) if value != plain]
        if models:
            raise ValueError(f"half_storage (fp16 populations) takes no {' / '.join(models)}: these models read small "
                             "differences of the populations (use precision 'single')")

    def _check_viscosity_model(self, model, consistency_index, flow_index, carreau_time, viscosity_infinity,
                               yield_stress, regularisation_time):
        if model not in VISCOSITY_MODELS:
            raise ValueError(f"viscosity_model must be one of {tuple(VISCOSITY_MODELS)}, got {model!r}")
        if model != 'newtonian' and self._turbulence_code:
            raise ValueError(f"viscosity_model {model!r} and turbulence_model {self.turbulence_model!r}: a "
                             'generalized Newtonian fluid takes no turbulence closure (pick one)')
        needs = {'power_law': (('consistency_index', consistency_index, 0.0), ('flow_index', flow_index, 0.0)),
                 'carreau': (('carreau_time', carreau_time, 0.0), ('flow_index', flow_index, 0.0)),
                 'bingham': (('yield_stress', yield_stress, 0.0), ('regularisation_time', regularisation_time, 0.0)),
                 'newtonian': ()}[model]
        bad = [f'{name} = {value}' for name, value, low in needs if not value > low]
        if model == 'carreau' and not viscosity_infinity >= 0.0:
            bad.append(f'viscosity_infinity = {viscosity_infinity}')
        if bad:
            raise ValueError(f"viscosity_model {model!r} needs positive {', '.join(bad)}")

    def _check_multiphase(self, model, time_mode, surface_tension, interface_width, phase_mobility, contact_angle,
                          second_viscosity, second_density, gravity):
        if model not in MULTIPHASE_MODELS:
            raise ValueError(f"multiphase must be one of {MULTIPHASE_MODELS}, got {model!r}")
        if not all(math.isfinite(float(value)) for value in gravity):
            raise ValueError(f'gravity must be finite, got {tuple(gravity)}')
        if model == 'none':
            if any(float(value) != 0.0 for value in gravity):
                raise ValueError(f'gravity {tuple(gravity)} m/s^2 acts through the phase field (multiphase '
                                 "'phase_field'); for one fluid add a body force rho g instead")
            return
        if time_mode != 'transient':
            raise ValueError("multiphase 'phase_field' needs time_mode 'transient' (in a time-dependent study): the "
                             'interfaces move, a steady march has no fixed point to stop at')
        if self._local_relaxation:
            raise ValueError(f"multiphase 'phase_field' takes no {self._local_model_label} (pick one)")
        bad = [text for text, good in (
            (f'surface_tension = {surface_tension} (>= 0)', surface_tension >= 0.0),
            (f'interface_width = {interface_width} cells (>= {MIN_INTERFACE_WIDTH:g})',
             interface_width >= MIN_INTERFACE_WIDTH),
            (f'phase_mobility = {phase_mobility} (in (0, {MAX_MOBILITY:.4g}]: the explicit diffusion limit)',
             0.0 < phase_mobility <= MAX_MOBILITY),
            (f'contact_angle = {contact_angle} deg (in (0, 180))', 0.0 < contact_angle < 180.0),
            (f'second_viscosity = {second_viscosity} Pa s (> 0)', second_viscosity > 0.0),
            (f'second_density = {second_density} kg/m^3 (>= 0; 0 = the material density)', second_density >= 0.0))
            if not good]
        if bad:
            raise ValueError(f"multiphase 'phase_field' needs {', '.join(bad)}")

    def _check_face(self, face):
        if face not in FACES_3D:
            raise ValueError(f"unknown face {face!r}; expected one of {FACES_3D}")
        return face_axis(face)

    def _set_face(self, face, condition):
        self._check_face(face)
        self.faces[face] = condition
        self._faces_dirty = self._solution_dirty = self._lattice_dirty = True

    def _window_mask(self, mask, what):
        mask = self.xp.asarray(mask)
        if mask.shape != self._fields.shape:
            raise ValueError(f'{what} mask must be a full-grid {self._fields.shape} array, got {mask.shape}')
        return mask[self.window]

    def _window_values(self, value):
        """A host scalar, or the window part of an (nx, ny, 1) / full-grid array / BoxValues (window-broadcastable)."""
        if isinstance(value, BoxValues):
            return value.window_array(self.window)
        if np.ndim(value) == 0:
            return float(value) if array_module_of(value) is np else value
        array = self.xp.asarray(value, dtype=DTYPE)
        nx, ny, nz = self._fields.shape
        if array.shape == (nx, ny, 1):
            return array[self.window[0], self.window[1], :]
        if array.shape == (nx, ny, nz):
            return array[self.window]
        raise ValueError(f'values must be a scalar, an (nx, ny, 1) or a full-grid {self._fields.shape} array or '
                         f'BoxValues, got shape {array.shape}')

    def _face_profile(self, face, value):
        """Host float64 values along the face (positions j wz + k on x faces, i wz + k on y faces, i wy + j on z
        faces) of a scalar (no device work) or an array's boundary layer of the window."""
        length = self.face_lengths[face]
        values = self._window_values(value)
        if np.ndim(values) == 0:
            return np.full(length, float(values), dtype=np.float64)
        layer = self.xp.broadcast_to(values, self.window_shape)
        index = 0 if face.endswith('lo') else -1
        layer = (layer[index, :, :], layer[:, index, :], layer[:, :, index])[face_axis(face)]
        return np.array(to_host(layer), dtype=np.float64).ravel()

    def _refresh_lattice(self):
        """Fluid mask, SI mass density and kinematic viscosity from the materials; dt_lbm; reset cells that became
        fluid to rest. Raises when no cell is fluid or a fluid cell has no density. SI fields of the lattice before the
        change are published first when due (its density goes)."""
        if self._publish_due:
            self._publish()
        xp = self.xp
        materials = self.domain.materials
        fluid = materials.viscosity[self.window] > 0.0
        density = materials.rho[self.window]
        n_fluid, n_without_density = (int(value) for value in
                                      to_host(xp.stack([fluid.sum(), (fluid & ~(density > 0.0)).sum()])))
        if n_fluid == 0:
            raise ValueError(f"{self.type_label} '{self.name}': no window cell has a viscosity > 0; assign a fluid "
                             'material (viscosity and rho) to the flow region')
        if n_without_density:
            raise ValueError(f"{self.type_label} '{self.name}': {n_without_density} fluid cells (viscosity > 0) have "
                             'no density rho > 0; set rho on every fluid material')
        keep = fluid & self._fluid
        for array in (*self._populations, *self._velocities, self._deviation):
            stored = half_bits(array)   # fp16 bits x keep: 0 bits = +0.0, no cupy float16 kernel
            stored *= keep
        xp.copyto(self._fluid, fluid)
        xp.copyto(self._mass_density, xp.where(fluid, density, DTYPE(0.0)))
        self._refresh_edge_density()
        kinematic = self._kinematic_viscosity()
        nu_max = kinematic.max()
        xp.copyto(kinematic, np.inf, where=~fluid)
        nu_max, nu_min = (float(value) for value in to_host(xp.stack([nu_max, kinematic.min()])))
        del kinematic
        self._uniform_viscosity = nu_max if nu_max == nu_min else None
        if self._viscosity_code or self._multiphase or self._k_epsilon:
            self._check_one_fluid(nu_max, nu_min)
        if self._multiphase:
            # phase 2 (density second_density, 0 = matched): dt_lbm and the march limits follow the phase of larger
            # kinematic viscosity
            second_density = self.second_density if self.second_density > 0.0 else self._fluid_density
            self._density_ratio = second_density / self._fluid_density
            second = self.second_viscosity / second_density
            self._phase_viscosities = (nu_max, second)
            nu_max, nu_min = max(nu_max, second), min(nu_min, second)
            self._phase *= self._fluid
        self.dt_lbm = (self.relaxation_time - 0.5) * self.dx ** 2 / (3.0 * nu_max)
        periodic_axes = tuple(self.faces[lo].kind == FACE_PERIODIC for lo, _ in _AXIS_FACES_3D.values())
        self._check_interval, self._largest_check_interval, self._max_steps = steady_march_steps(
            self.window_shape, self._shear_free_counts(), periodic_axes, self.relaxation_time, nu_min / nu_max,
            self.max_steps)
        self._last_check_step = self.total_steps
        if self.turbulence_model == 'mixing_length' or (self._k_epsilon and not self._urans):
            self._refresh_mixing_length()
        if self._locator is not None:
            self._wall_tables(located=True)
        self._force_ready = False
        self._lattice_dirty = False
        self._relaxation_dt = None
        self._force_dirty = self._faces_dirty = True

    def _wall_tables(self, located):
        """Wall rows / cells / fractions of the current fluid mask (bouzidi.wall_links_3d; located: host bisection on
        the drawn geometry, else halfway fractions for the force alone; skipped while the mask, the periodic axes and
        the kind are unchanged). A material is solid where most of its window cells have viscosity 0."""
        fluid = to_host(self._fluid).copy()   # a copy: on the cpu to_host returns the live mask itself
        periodic_spans = tuple(
            (float(edges[window.start]), float(edges[window.stop]))
            if self.faces[axis_faces[0]].kind == FACE_PERIODIC else None
            for edges, window, axis_faces in zip(self.domain.cell_edges(), self.window, _AXIS_FACES_3D.values()))
        key = self._wall_key
        if (key is not None and key[1] == periodic_spans and key[2] == located and np.array_equal(fluid, key[0])):
            return
        centres = solid = None
        if located:
            centres = tuple(np.asarray(axis_centres, dtype=np.float64)[window]
                            for axis_centres, window in zip(self.domain.cell_centers(), self.window))
            index = self._locator.material_index(centres[0][:, None, None], centres[1][None, :, None],
                                                 centres[2][None, None, :]).ravel()
            cells = np.bincount(index)
            fluid_material = np.bincount(index, weights=fluid.ravel(), minlength=cells.size) > 0.5 * cells
            del index
            locator = self._locator

            def solid(x, y, z):
                material = locator.material_index(x, y, z)
                return (~fluid_material[np.minimum(material, fluid_material.size - 1)]
                        | (material >= fluid_material.size))
        rows, cells, fractions = wall_links_3d(fluid, centres, solid, periodic_spans)
        xp = self.xp
        self._wall_key = (fluid, periodic_spans, located)
        self._n_wall_rows = int(cells.size)
        if located:
            self.n_wall_links = int(np.count_nonzero(fractions != HALFWAY))
        self._wall_row = xp.asarray(rows)
        self._wall_cells = xp.asarray(cells) if cells.size else xp.zeros(1, dtype=np.int32)
        self._wall_fraction = (xp.asarray(fractions) if fractions.size
                               else xp.full(N_LINKS_3D, HALFWAY, dtype=DTYPE))
        self._wall_force = xp.zeros((3, max(1, cells.size)), dtype=DTYPE)

    def _check_one_fluid(self, nu_max, nu_min):
        """A viscosity model or a phase field needs one fluid material (uniform viscosity and density: the model
        constants are scalars; the phase field's phase 1); sets _fluid_density. Carreau needs viscosity_infinity below
        the material viscosity mu0."""
        xp = self.xp
        density = self._mass_density
        rho_min, rho_max = (float(value) for value in to_host(xp.stack([
            xp.where(self._fluid, density, DTYPE(np.inf)).min(), density.max()])))
        if nu_max != nu_min or rho_min != rho_max:
            model = (f"multiphase {self.multiphase!r} (the material is phase 1)" if self._multiphase
                     else "turbulence_model 'k_epsilon'" if self._k_epsilon
                     else f'viscosity_model {self.viscosity_model!r}')
            raise ValueError(f"{self.type_label} '{self.name}': {model} needs one fluid material (uniform viscosity "
                             f'and density), got kinematic viscosity {nu_min:.4g} .. {nu_max:.4g} m^2/s and density '
                             f'{rho_min:.4g} .. {rho_max:.4g} kg/m^3')
        self._fluid_density = rho_max
        if self.viscosity_model == 'carreau' and not self.viscosity_infinity < nu_max * rho_max:
            raise ValueError(f"{self.type_label} '{self.name}': carreau viscosity_infinity {self.viscosity_infinity:.4g} "
                             f'Pa s must lie below the zero-shear viscosity mu0 = the material viscosity '
                             f'{nu_max * rho_max:.4g} Pa s')

    def _refresh_mixing_length(self):
        """Per-cell l^2 [cells^2] of the mixing-length closure: l = kappa d (capped at mixing_length_max), d the
        distance from the cell centre to the nearest no-slip surface: a solid cell's face or a wall face (halfway
        bounce-back: half a cell beyond the nearest solid / ghost centre). Periodic axes wrap, slip faces mirror the
        geometry, inlet / pressure faces are open (not walls). Host Euclidean distance transform (scipy) at each
        refresh: stair-stepped for oblique walls."""
        from scipy.ndimage import distance_transform_edt
        fluid = np.asarray(to_host(self._fluid), dtype=bool)
        padded = fluid
        start = []
        for axis, (lo, hi) in enumerate(_AXIS_FACES_3D.values()):
            size = fluid.shape[axis]
            before = 0
            if self.faces[lo].kind == FACE_PERIODIC:
                widths = [(0, 0)] * 3
                widths[axis] = (size, size)
                padded = np.pad(padded, widths, mode='wrap')
                start.append(size)
                continue
            for side, face in enumerate((lo, hi)):
                kind = self.faces[face].kind
                if kind not in (FACE_WALL, FACE_SLIP):
                    continue
                width = 1 if kind == FACE_WALL else size
                widths = [(0, 0)] * 3
                widths[axis] = (width, 0) if side == 0 else (0, width)
                padded = (np.pad(padded, widths, mode='constant', constant_values=False) if kind == FACE_WALL
                          else np.pad(padded, widths, mode='symmetric'))
                if side == 0:
                    before = width
            start.append(before)
        cap = self.mixing_length_max / self.dx
        if padded.all():
            if cap <= 0.0:
                raise ValueError(f"{self.type_label} '{self.name}': turbulence_model 'mixing_length' needs a no-slip "
                                 'surface (a solid cell or a wall face) to measure the wall distance, or a '
                                 'mixing_length_max > 0 as the length everywhere')
            length = np.full(fluid.shape, cap)
        else:
            distance = distance_transform_edt(padded)
            crop = tuple(slice(first, first + size) for first, size in zip(start, fluid.shape))
            length = KARMAN_CONSTANT * (distance[crop] - 0.5)
            if cap > 0.0:
                np.minimum(length, cap, out=length)
        write_host_into(self._mixing_length_sq, np.where(fluid, length * length, 0.0).astype(DTYPE))

    def _refresh_edge_density(self):
        """Host boundary layers of the mass density (> 0 exactly on fluid cells) per face: one transfer."""
        density = self._mass_density
        layers = {'x_lo': density[0], 'x_hi': density[-1], 'y_lo': density[:, 0], 'y_hi': density[:, -1],
                  'z_lo': density[:, :, 0], 'z_hi': density[:, :, -1]}
        flat = np.array(to_host(self.xp.concatenate([layers[face].ravel() for face in FACES_3D])))
        offsets = np.cumsum([0] + [self.face_lengths[face] for face in FACES_3D])
        self._edge_density = {face: flat[offsets[index]:offsets[index + 1]] for index, face in enumerate(FACES_3D)}

    def _kinematic_viscosity(self):
        """float64 window kinematic viscosity viscosity / rho [m^2/s], 0 off the fluid mask (rebuilt at each use)."""
        xp = self.xp
        materials = self.domain.materials
        fluid = self._fluid
        kinematic = materials.viscosity[self.window].astype(np.float64)
        kinematic /= xp.where(fluid, materials.rho[self.window], DTYPE(1.0)).astype(np.float64)
        xp.copyto(kinematic, 0.0, where=~fluid)
        return kinematic

    def _shear_free_counts(self):
        return tuple(sum(self.faces[face].kind in (FACE_SLIP, FACE_PRESSURE) for face in axis_faces)
                     for axis_faces in _AXIS_FACES_3D.values())

    def _prepare_lattice(self, dt):
        if self._lattice_dt is not None and abs(dt - self._lattice_dt) > 1e-12 * dt:
            self._rescale_populations(self._lattice_dt, dt)
        if self._urans and self._ke_dt is not None and abs(dt - self._ke_dt) > 1e-12 * dt:
            # lattice k = k dt^2 / dx^2, eps = eps dt^3 / dx^2: the same SI turbulence on the new step
            ratio = dt / self._ke_dt
            self._ke_k[0] *= DTYPE(ratio * ratio)
            self._ke_eps[0] *= DTYPE(ratio ** 3)
            self._ke_dt = dt
        self._lattice_dt = dt
        if self._relaxation_dt != dt:
            self._update_relaxation(dt)
            self._porous_dirty = self._porous_fields is not None
        if self._porous_dirty:
            self._refresh_porous(dt)
        if self._force_dirty:
            self._refresh_forces(dt)
        if self._faces_dirty:
            self._update_face_values(dt)
            self._faces_dirty = False

    def _update_relaxation(self, dt):
        """TRT rates: tau+ = 1/2 + 3 nu dt / dx^2, (tau+ - 1/2)(tau- - 1/2) = 3/16; one fluid viscosity: the 1-element
        rates (stride 0), else per-cell float32 arrays; a phase field: the kernel's per-cell rates of the phase from the
        lattice constants in model_params (_multiphase_params)."""
        xp = self.xp
        if self._multiphase:
            self._multiphase_params(dt)
            self._relaxation_dt = dt
            return
        if self._uniform_viscosity is not None:
            smallest = largest = 3.0 * self._uniform_viscosity * dt / self.dx ** 2
            tau_offset = None
        else:
            tau_offset = self._kinematic_viscosity()
            tau_offset *= 3.0 * dt / self.dx ** 2
            smallest, largest = (float(value) for value in to_host(xp.stack([
                xp.where(self._fluid, tau_offset, np.inf).min(), xp.where(self._fluid, tau_offset, -np.inf).max()])))
        self._check_tau_offset(dt, smallest)
        if smallest == largest:
            self._uniform_omega_plus.fill(DTYPE(1.0 / (0.5 + smallest)))
            self._uniform_omega_minus.fill(DTYPE(1.0 / (0.5 + MAGIC_LAMBDA / smallest)))
            self._omega_plus = self._omega_minus = None
            self._relaxation_stride = np.int32(0)
        else:
            xp.copyto(tau_offset, 0.5, where=~self._fluid)
            rate = tau_offset + 0.5
            xp.divide(1.0, rate, out=rate)
            self._omega_plus = rate.astype(DTYPE)
            xp.divide(MAGIC_LAMBDA, tau_offset, out=rate)
            rate += 0.5
            xp.divide(1.0, rate, out=rate)
            self._omega_minus = rate.astype(DTYPE)
            self._relaxation_stride = np.int32(1)
        if self._local_relaxation:
            # the lagged rate starts at the molecular one (the first step's pressure faces); the model constants
            if self._omega_plus is None:
                self._omega_effective.fill(DTYPE(1.0 / (0.5 + smallest)))
            else:
                xp.copyto(self._omega_effective, self._omega_plus)
            params = np.zeros(N_MODEL_PARAMS, dtype=DTYPE)
            params[0] = self.smagorinsky_constant ** 2
            params[1] = 0.5 + MIN_TAU_OFFSET
            params[2] = TAU_CEILING
            params[3:6] = self._viscosity_model_params(dt)
            write_host_into(self._model_params, params)
            if self._k_epsilon:
                self._ke_nu_lattice = smallest / 3.0
                self._write_ke_params()
        self._relaxation_dt = dt

    def _write_ke_params(self):
        """ke_update constants of the molecular lattice viscosity, with the URANS sub-step 1 / _ke_substeps."""
        params = ke_params(self._ke_nu_lattice, KARMAN_CONSTANT)
        params[N_KE_PARAMS - 1] = 1.0 / self._ke_substeps
        write_host_into(self._ke_params, params)

    def _ke_substeps_for(self, largest):
        """Sub-steps per lattice step that keep the URANS transport within KE_CFL of the explicit limit."""
        return max(1, math.ceil(largest / KE_CFL))

    def _start_from_initial_turbulence(self):
        """Lattice k = k (dt/dx)^2, eps = eps dt^3 / dx^2 of set_initial_turbulence at dt_lbm (floors on uncovered
        cells, 0 on solids); the first sub-step count from the largest eddy diffusivity and speed. Raises on k < 0,
        epsilon <= 0 or non-finite values on fluid cells."""
        xp = self.xp
        dt = self.dt_lbm
        k, epsilon = self._initial_turbulence
        self._initial_turbulence = None
        fluid = self._fluid
        bad = int(to_host((fluid & ~(xp.isfinite(k) & xp.isfinite(epsilon) & (k >= 0.0) & (epsilon > 0.0))).sum()))
        if bad:
            raise ValueError(f"{self.type_label} '{self.name}': initial turbulence needs finite k >= 0 and epsilon > 0 "
                             f'on every fluid cell ({bad} cells fail; uncovered cells start at the floors)')
        k_lattice = xp.maximum(k * DTYPE((dt / self.dx) ** 2), DTYPE(K_FLOOR))
        eps_lattice = xp.maximum(epsilon * DTYPE(dt ** 3 / self.dx ** 2), DTYPE(EPS_FLOOR))
        del k, epsilon
        xp.copyto(self._ke_k[0], xp.where(fluid, k_lattice, DTYPE(0.0)))
        xp.copyto(self._ke_eps[0], xp.where(fluid, eps_lattice, DTYPE(0.0)))
        nu_t = xp.where(fluid, xp.minimum(DTYPE(C_MU) * k_lattice * k_lattice / eps_lattice, DTYPE(NU_T_MAX)),
                        DTYPE(0.0))
        del k_lattice, eps_lattice
        largest_nu_t, largest_speed = (float(value) for value in to_host(xp.stack([
            nu_t.max(), xp.abs(self._velocities[0]).max()])))
        del nu_t
        nu = (self.relaxation_time - 0.5) / 3.0   # the molecular lattice viscosity at dt_lbm (largest fluid viscosity)
        self._ke_substeps = self._ke_substeps_for(6.0 * (nu + largest_nu_t / SIGMA_K) + 6.0 * largest_speed)
        self._ke_dt = dt
        self._ke_started = True

    def _refresh_porous(self, dt):
        """Lattice (D_x, D_y, D_z, E, eps) per cell of the POROUS kernel for time step dt: D_a = eps nu dt / K_a (nu
        the cell's kinematic viscosity), E = eps c_F dx / sqrt(K), K = (K_x K_y K_z)^(1/3); open cells (K = inf) D = E =
        0, eps = 1."""
        xp = self.xp
        *permeabilities, porosity, forchheimer = self._porous_fields
        kinematic = self._kinematic_viscosity()
        kinematic *= dt
        kinematic *= porosity
        for axis, values in enumerate(permeabilities):
            xp.copyto(self._porous[axis], (kinematic / values).astype(DTYPE))
        del kinematic
        mean = xp.cbrt(permeabilities[0].astype(np.float64) * permeabilities[1] * permeabilities[2])
        xp.copyto(self._porous[3], (porosity * forchheimer * self.dx / xp.sqrt(mean)).astype(DTYPE))
        del mean
        xp.copyto(self._porous[4], porosity)
        self._porous_dirty = False

    def _check_tau_offset(self, dt, smallest):
        """Raise below MIN_TAU_OFFSET, warn below TAU_OFFSET_WARNING (smallest lattice tau+ - 1/2); k_epsilon: warn
        only (the eddy viscosity carries the stability; the step clamps cells below the limit)."""
        if self._k_epsilon and smallest < TAU_OFFSET_WARNING:
            self.runtime_warnings.append(
                f'molecular lattice relaxation time 0.5 + {smallest:.3g} (k_epsilon): stable only where the eddy '
                f'viscosity lifts tau+ above 0.5 + {MIN_TAU_OFFSET:g}; cells below are clamped (counted in the '
                'summary): a high-Reynolds-number RANS run on a coarse mesh')
            return
        if smallest < MIN_TAU_OFFSET:
            raise ValueError(f"{self.type_label} '{self.name}': time step {dt:.4g} s gives a lattice relaxation time "
                             f'tau = 0.5 + {smallest:.3g} in the least viscous fluid (needs > 0.5 + '
                             f'{MIN_TAU_OFFSET:g}): a shorter step than the fluid can take, or viscosities that differ '
                             'too much between the fluids')
        if smallest < TAU_OFFSET_WARNING:
            self.runtime_warnings.append(f'lattice relaxation time 0.5 + {smallest:.3g} in the least viscous fluid: '
                                         'close to the stability limit (raise relaxation_time)')

    def _multiphase_params(self, dt):
        """model_params of the MULTIPHASE kernel for time step dt: density ratio, 4 beta = 48 sigma_lat / W, kappa = 3
        sigma_lat W / 2 (sigma_lat = sigma dt^2 / (rho1 dx^3)), gravity g dt^2 / dx, 3 nu dt / dx^2 of both phases;
        checks the smaller tau+ - 1/2 (the per-cell value lies between the two)."""
        offsets = tuple(3.0 * nu * dt / self.dx ** 2 for nu in self._phase_viscosities)
        self._check_tau_offset(dt, min(offsets))
        self._omega_plus = self._omega_minus = None
        self._relaxation_stride = np.int32(0)
        sigma = self.surface_tension * dt * dt / (self._fluid_density * self.dx ** 3)
        params = np.zeros(N_MODEL_PARAMS, dtype=DTYPE)
        params[6] = self._density_ratio
        params[7] = 48.0 * sigma / self.interface_width
        params[8] = 1.5 * sigma * self.interface_width
        params[9:12] = [value * dt * dt / self.dx for value in self.gravity]
        params[12:14] = offsets
        write_host_into(self._model_params, params)

    def _phase_density(self):
        """(wx, wy, wz) float32 mass density [kg/m^3] of the phase: rho1 phi + rho2 (1 - phi) (clipped phase), 0 on
        solids."""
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
            raise ValueError(f"{self.type_label} '{self.name}': the initial phase spans {low:.4g} .. {high:.4g} on the "
                             'fluid cells; it must lie in [0, 1] (1 = the material, 0 = the second fluid)')
        xp.copyto(self._phase, xp.where(fluid, values.clip(0.0, 1.0), DTYPE(0.0)))

    def _viscosity_model_params(self, dt):
        """model_params[3:6] of the viscosity model in lattice units for time step dt (nu_lat = nu dt / dx^2, rate_lat
        = rate dt): power law (K / rho dt^(2-n) / dx^2, n, 0), Carreau (mu_inf / rho dt / dx^2, n, lambda / dt), Bingham
        (tau_y / rho dt^2 / dx^2, 0, m / dt)."""
        if not self._viscosity_code:
            return (0.0, 0.0, 0.0)
        rho, dx2 = self._fluid_density, self.dx ** 2
        if self.viscosity_model == 'power_law':
            return (self.consistency_index / rho * dt ** (2.0 - self.flow_index) / dx2, self.flow_index, 0.0)
        if self.viscosity_model == 'carreau':
            return (self.viscosity_infinity / rho * dt / dx2, self.flow_index, self.carreau_time / dt)
        return (self.yield_stress / rho * dt * dt / dx2, 0.0, self.regularisation_time / dt)

    def _refresh_forces(self, dt):
        """Lattice acceleration a = F dt^2 / (rho dx) of the coupled and applied force densities on the fluid cells:
        none (stride 0, zeros), one value on every fluid cell (steady: stride 0, one host sync per refresh) or per
        cell."""
        xp = self.xp
        if not self._force_present:
            self._uniform_force.fill(0.0)
            self._force_lattice = None
            self._force_stride = np.int32(0)
            self._force_dirty = False
            return
        if self._force_lattice is None:
            self._force_lattice = xp.empty((3,) + self.window_shape, dtype=DTYPE)
        scale = DTYPE(dt * dt / self.dx)
        applied = self._applied_force
        for component, slot in enumerate(FORCE_SLOTS_3D):
            force_to_lattice(getattr(self._fields, slot)[self.window],
                             DTYPE(0.0) if applied is None else applied[component], self._fluid, self._mass_density,
                             scale, self._force_lattice[component])
        self._force_stride = np.int32(1)
        if self.time_mode == 'stationary':
            fluid = self._fluid
            extremes = [float(value) for value in to_host(xp.stack([
                reduction(xp.where(fluid, self._force_lattice[component], fill)) for component in range(3)
                for reduction, fill in ((xp.min, DTYPE(np.inf)), (xp.max, DTYPE(-np.inf)))]))]
            if all(extremes[2 * c] == extremes[2 * c + 1] for c in range(3)):
                self._uniform_force[...] = xp.asarray([extremes[0], extremes[2], extremes[4]], dtype=DTYPE)
                self._force_lattice = None
                self._force_stride = np.int32(0)
        self._force_dirty = False

    def _update_face_values(self, dt):
        """Face kinds and lattice face values (u_x, u_y, u_z, density deviation) for time step dt: built on the host,
        one upload."""
        velocity_scale = dt / self.dx
        values_host = self._face_values_host
        values_host.fill(0.0)
        kinds = []
        for index, face in enumerate(FACES_3D):
            condition = self.faces[face]
            kinds.append(condition.kind)
            profile = condition.profile
            if profile is None:
                continue
            values = values_host[index]
            length = self.face_lengths[face]
            if condition.kind == FACE_WALL:
                values[:3, :length] = profile * velocity_scale
            elif condition.kind == FACE_VELOCITY:
                axis = face_axis(face)
                values[axis, :length] = profile * (1.0 if face.endswith('lo') else -1.0) * velocity_scale
            elif condition.kind == FACE_PRESSURE:
                density = self._edge_density[face].astype(np.float64)
                values[3, :length] = np.where(density > 0.0, 3.0 * profile * velocity_scale ** 2
                                              / np.where(density > 0.0, density, 1.0), 0.0)
        if self._multiphase and self._density_ratio != 1.0 and FACE_PRESSURE in kinds:
            raise ValueError(f"{self.type_label} '{self.name}': multiphase 'phase_field' with a density ratio "
                             f'({self._density_ratio:.4g}) takes no pressure faces (p* = p / (rho c_s^2) needs the '
                             'phase at the face); close the domain with wall / slip faces or match the densities')
        for axis, (lo, hi) in _AXIS_FACES_3D.items():
            if (self.faces[lo].kind == FACE_PERIODIC) != (self.faces[hi].kind == FACE_PERIODIC):
                raise ValueError(f"{self.type_label} '{self.name}': periodic {axis} needs both {lo} and {hi} "
                                 f'periodic, got {FACE_KIND_NAMES[self.faces[lo].kind]} / '
                                 f'{FACE_KIND_NAMES[self.faces[hi].kind]}')
        write_host_into(self._face_values, values_host)
        if self._k_epsilon:
            self._check_wall_function_faces()
            write_host_into(self._ke_face_kind, np.asarray(kinds, dtype=np.int32))
            kinds = [FACE_SLIP if kind == FACE_WALL else kind for kind in kinds]   # the wall function replaces no-slip
        write_host_into(self._face_kind, np.asarray(kinds, dtype=np.int32))

    def _check_wall_function_faces(self):
        """k_epsilon: stationary wall faces only (the wall function takes the cell velocity relative to a wall at
        rest), no velocity inlets (no inlet turbulence boundary)."""
        for face, condition in self.faces.items():
            if condition.kind == FACE_WALL and condition.profile is not None and np.any(condition.profile != 0.0):
                raise ValueError(f"{self.type_label} '{self.name}': turbulence_model 'k_epsilon' takes stationary walls "
                                 f'only (the wall function on {face} assumes a wall at rest)')
            if condition.kind == FACE_VELOCITY:
                raise ValueError(f"{self.type_label} '{self.name}': turbulence_model 'k_epsilon' takes no velocity "
                                 f'inlet ({face}): no inlet turbulence boundary is built; drive the flow by a body '
                                 'force or pressure faces')

    def _rescale_populations(self, old_dt, new_dt):
        """Re-equilibrate the populations at the same SI velocity and pressure for a new lattice time step."""
        ratio = new_dt / old_dt
        self._deviation *= DTYPE(ratio * ratio)
        self._velocities[0] *= DTYPE(ratio)
        self._store_equilibrium()
        self._force_dirty = self._faces_dirty = True

    def _store_equilibrium(self):
        """Shifted equilibrium populations of the lattice macros, 0 off the fluid mask, into the current buffer
        (half_storage: g x POPULATION_SCALE as fp16 bits, the scale of lattice3d.population_storage)."""
        scale = DTYPE(POPULATION_SCALE if self.precision == 'half_storage' else 1.0)
        stored = half_bits(self._populations[0])
        for q, values in equilibrium_directions_3d(self._deviation, self._velocities[0]):
            store_populations(values * self._fluid, scale, stored[q])
        self._force_ready = False

    def _start_from_initial_flow(self):
        """Equilibrium populations of the set_initial_flow velocity / pressure on the fluid cells for dt_lbm."""
        xp = self.xp
        dt = self.dt_lbm
        velocity_scale = DTYPE(dt / self.dx)
        *velocity, pressure = self._initial_flow
        self._initial_flow = None
        fluid = self._fluid
        for component, values in enumerate(velocity):
            xp.copyto(self._velocities[0][component], xp.where(fluid, values * velocity_scale, DTYPE(0.0)))
        density = self._phase_density() if self._multiphase else self._mass_density
        xp.copyto(self._deviation, xp.where(fluid, DTYPE(3.0) * pressure * velocity_scale * velocity_scale
                                            / xp.where(fluid, density, DTYPE(1.0)), DTYPE(0.0)))
        del density
        del velocity, pressure
        self._store_equilibrium()
        self._lattice_dt = dt
        self._lattice_advanced()

    def _step_arguments(self, store_mode):
        uniform = not self._relaxation_stride
        g_in, g_out = self._populations
        v_in, v_out = self._velocities
        if self._k_epsilon:
            force, force_stride, turbulence_field = self._ke_force, np.int32(1), self._eddy_viscosity
        else:
            force = self._uniform_force if not self._force_stride else self._force_lattice
            force_stride, turbulence_field = self._force_stride, self._mixing_length_sq
        return (g_in, g_out, v_in, v_out, self._deviation, self._fluid,
                self._uniform_omega_plus if uniform else self._omega_plus,
                self._uniform_omega_minus if uniform else self._omega_minus,
                force, self._face_kind, self._face_values, *self._grid_args, self._relaxation_stride,
                force_stride, self._omega_effective, turbulence_field, self._model_params,
                self._clamp_count, self._porous, self._phase, self._phase_derivatives,
                self._wall_row if self._locator is not None else self._no_wall_row,
                self._wall_fraction if self._locator is not None else self._no_wall_fraction, np.int32(store_mode))

    @property
    def _macros_every_step(self) -> bool:
        """Whether every lattice step writes all macros: another kernel reads the whole velocity between two steps
        (k-epsilon transport, phase advance). Every other reader follows a run of steps (_run_steps) or reads the
        velocity next to the pressure faces only, which STORE_BOUNDARY writes."""
        return self._k_epsilon or self._multiphase or self._store_every_step

    def _run_steps(self, n_steps):
        """n_steps lattice steps (one launch each); the populations and velocities swap buffers after each. The last one
        writes every macro (STORE_LATTICE: velocity and deviation are complete after a run), the ones before it only the
        velocity the pressure faces read (STORE_BOUNDARY), unless _macros_every_step. A phase
        field adds three launches per step: the wetting extension and the phase derivatives before the flow step, the
        phase advanced by the new velocity (into the spare buffer, then swapped) after it."""
        launch = self._launch
        kernel = step_kernel_3d(self._turbulence_code, self._viscosity_code, self._porous_fields is not None,
                                self._multiphase, self._locator is not None, self.precision)
        inner_mode = STORE_LATTICE if self._macros_every_step else STORE_BOUNDARY
        if self._multiphase:
            wx, wy, wz = self._grid_args[:3]
            wetting = DTYPE(math.cos(math.radians(self.contact_angle)) * 4.0 / self.interface_width)
            mobility, sharpen = DTYPE(self.phase_mobility), DTYPE(4.0 / self.interface_width)
            fluid, face_kind = self._fluid, self._face_kind
            extended, derivatives = self._phase_extended, self._phase_derivatives
        for index in range(n_steps):
            if self._k_epsilon:
                self._ke_step()
            if self._multiphase:
                phase_extend(*launch, (self._phase, fluid, face_kind, wetting, wx, wy, wz, extended))
                phase_derivatives(*launch, (extended, fluid, face_kind, wetting, wx, wy, wz, derivatives))
            kernel(*launch, self._step_arguments(STORE_LATTICE if index == n_steps - 1 else inner_mode))
            self._populations.reverse()
            self._velocities.reverse()
            self.total_steps += 1
            self._force_ready = True
            if self._multiphase:
                phase_advance(*launch, (self._phase, self._velocities[0], derivatives, fluid, face_kind, mobility,
                                        sharpen, wx, wy, wz, self._phase_spare))
                self._phase, self._phase_spare = self._phase_spare, self._phase

    def _ke_step(self):
        """One k-epsilon update (rans3d.ke_update) from the latest velocity (URANS: _ke_substeps updates of 1 /
        _ke_substeps lattice steps each): eddy viscosity and force of the next lattice step, k and eps into the spare
        buffers (swapped); the initialization stage turns into transport."""
        body = self._uniform_force if not self._force_stride else self._force_lattice
        for _ in range(self._ke_substeps if self._ke_mode == KE_MODE_URANS else 1):
            ke_update(*self._launch, (self._velocities[0], self._ke_k[0], self._ke_eps[0], self._ke_k[1],
                                      self._ke_eps[1], self._eddy_viscosity, self._ke_force, body, self._force_stride,
                                      self._fluid, self._ke_face_kind, self._mixing_length_sq, self._ke_params,
                                      np.int32(self._ke_mode), *self._grid_args[:3], self._clamp_count))
            self._ke_k.reverse()
            self._ke_eps.reverse()
        if self._ke_mode == KE_MODE_INITIALIZE:
            self._ke_mode = KE_MODE_TRANSPORT

    def _velocity_change(self):
        """(max |u - u_saved| over the components, peak |u|) in lattice units: one pass, one 12-byte host read (with
        the clamp counter of the local relaxation); saves u, checks NaN and the lattice Mach number."""
        maxima = self._check_maxima
        maxima.fill(0)
        velocity = self._velocities[0]
        saved = self._saved if self._saved is not None else velocity
        velocity_check_3d(*self._check_launch, (velocity, saved, maxima, np.int32(self.n_cells)))
        counters = np.array(to_host(self._counters))
        change, speed_squared = (float(value) for value in counters[:2].view(np.float32))
        self._last_check_step = self.total_steps
        if self._urans and counters[3]:
            self._counters[3:].fill(0)
            self._update_ke_substeps(float(counters[3:].view(np.float32)[0]))
        if counters[2]:
            self._clamp_count.fill(0)
            self.n_clamped += int(counters[2])
            if not self._clamp_warned:
                self._clamp_warned = True
                self.runtime_warnings.append(
                    f'{int(counters[2])} cell-steps of the {self._local_model_label} had their local relaxation time '
                    f'clamped to [0.5 + {MIN_TAU_OFFSET:g}, {TAU_CEILING:g}] (a local viscosity too small for the '
                    'lattice, e.g. a power law thinning below the stable limit, or a blow-up): the flow there is not '
                    "the model's; raise relaxation_time, lower the drive or refine the mesh")
        if not (math.isfinite(change) and math.isfinite(speed_squared)):
            raise RuntimeError(f"{self.type_label} '{self.name}' diverged (NaN / inf velocity after {self.total_steps} "
                               'lattice steps): lower the inlet velocities, pressures or forces, or relaxation_time')
        peak = float(np.sqrt(np.float32(speed_squared)))
        mach = math.sqrt(3.0) * peak
        self.peak_mach = max(self.peak_mach, mach)
        if mach > MACH_LIMIT:
            raise RuntimeError(f"{self.type_label} '{self.name}': lattice Mach number {mach:.3g} > {MACH_LIMIT:g} (the "
                               'lattice-Boltzmann equilibrium fails); lower relaxation_time, refine the mesh or lower '
                               'the driving velocity / pressure / force')
        if mach > MACH_WARNING and not self._mach_warned:
            self._mach_warned = True
            self.runtime_warnings.append(f'lattice Mach number {mach:.3g} > {MACH_WARNING:g}: compressibility errors '
                                         'grow as Ma^2; lower relaxation_time or refine the mesh')
        return change, peak

    def _update_ke_substeps(self, largest):
        """URANS: the sub-step count of the largest coefficient sum since the last check (warn once when the steps
        since then ran with too few: the k / eps transport there lagged physical time)."""
        if not math.isfinite(largest):
            raise RuntimeError(f"{self.type_label} '{self.name}': the k-epsilon transport diverged (NaN / inf "
                               f'coefficients after {self.total_steps} lattice steps)')
        needed = self._ke_substeps_for(largest)
        if needed > self._ke_substeps and not self._ke_resolution_warned:
            self._ke_resolution_warned = True
            self.runtime_warnings.append(
                f'URANS k-epsilon: the eddy diffusivity grew to a coefficient sum {largest:.3g} per lattice step, '
                f'{needed} sub-steps per step from now (was {self._ke_substeps}); the steps before this check '
                'advanced k and epsilon with a lagged (point-implicit) diffusion')
        if needed != self._ke_substeps:
            self._ke_substeps = needed
            self._write_ke_params()

    def _march_to_steady(self):
        """The steady march; k_epsilon from a fresh start: a mixing-length march first (its count of unconverged
        marches and warning are not kept), then k and eps from its local equilibrium and the k-epsilon march."""
        if not self._k_epsilon or self._ke_mode != KE_MODE_MIXING:
            self._march_stage()
            return
        unconverged, warning = self.n_unconverged, self.last_warning
        self._march_stage()
        warm_steps = self.last_march_steps
        self.n_unconverged, self.last_warning = unconverged, warning
        self._ke_mode = KE_MODE_INITIALIZE
        self._march_stage()
        self.last_march_steps += warm_steps

    def _march_stage(self):
        """Lattice steps until the extrapolated remaining velocity change is <= tolerance * peak (or the change stalled
        at the float32 noise floor) on two checks in a row; else max steps (FluidPhysics._march_to_steady's rule)."""
        self.xp.copyto(self._saved, self._velocities[0])
        steps, previous_change, previous_batch, converged_checks = 0, None, None, 0
        interval = self._check_interval
        remaining, peak = math.inf, 0.0
        floor_reference = None
        while steps < self._max_steps:
            batch = min(interval, self._max_steps - steps)
            self._run_steps(batch)
            steps += batch
            change, peak = self._velocity_change()
            decay = (None if previous_change is None or previous_change == 0.0
                     else decay_per_check(change / previous_change, batch / previous_batch))
            at_floor = change == 0.0 or (batch == previous_batch
                                         and previous_change <= change <= FLOAT32_STALL_CHANGE * peak)
            if at_floor and floor_reference is not None and change > NOISE_FLOOR_GROWTH * floor_reference:
                at_floor = False
            if not at_floor:
                floor_reference = None
            elif floor_reference is None:
                floor_reference = change if previous_change is None else previous_change
            if at_floor:
                remaining = change
            elif decay is not None:
                remaining = change * decay / (1.0 - decay)
            else:
                remaining = math.inf
            previous_change, previous_batch = change, batch
            converged_checks = converged_checks + 1 if at_floor or remaining <= self.tolerance * peak else 0
            if converged_checks >= 2 or peak == 0.0:
                break
            if (not converged_checks and decay is not None and decay > math.exp(-MIN_CHECK_DECAY)
                    and interval < self._largest_check_interval):
                interval = min(2 * interval, self._largest_check_interval)
        self.last_march_steps = steps
        self.last_remaining = remaining / peak if peak > 0.0 else 0.0
        if converged_checks < 2 and peak > 0.0:
            self.n_unconverged += 1
            self.last_warning = (f"{self.type_label} '{self.name}': the steady march did not converge in {steps} "
                                 f'lattice steps (estimated remaining relative change {self.last_remaining:.3g} > '
                                 f'tolerance {self.tolerance:g}); raise max_steps or relaxation_time, or the flow is '
                                 'unsteady (run time_dependent)')

    def _publish(self):
        """SI velocity, its magnitude and pressure on the window from the lattice state (the PML ring stays 0)."""
        self._publish_due = False
        velocity_scale = self.dx / self._lattice_dt
        lattice = (*self._velocities[0], self._deviation, self._fluid)
        scales = (DTYPE(velocity_scale), DTYPE(velocity_scale ** 2 / 3.0))
        if self._multiphase:
            to_physical_two_phase_3d(*lattice, self._phase, DTYPE(self._fluid_density), DTYPE(self._density_ratio),
                                     *scales, *self._field_windows)
        else:
            to_physical_3d(*lattice, self._mass_density, *scales, *self._field_windows)

    def _record_probes(self, t):
        for probe in self.probes:
            probe.record(self.fields, t)
