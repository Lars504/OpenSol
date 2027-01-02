"""FluidModelPhysics: laminar_flow (D2Q9, FluidPhysics) with the models of fluid_flow_3d: turbulence closures relaxing
each cell at its own rate ('les_smagorinsky', 'mixing_length', 'k_epsilon' with equilibrium wall functions on the wall
faces, steady only), generalized Newtonian viscosities ('power_law', 'carreau', 'bingham' (Papanastasiou)) and porous
media (add_porous_medium: Guo-Zhao Brinkman-Darcy-Forchheimer with a diagonal permeability). The step is
lattice_models.model_step_kernel (the lattice.py step plus the local relaxation / porous macros), k-epsilon the
rans3d.ke_update twin on the window as a one-cell-deep 3D box (z faces slip, u_z = 0: the 2D arithmetic exactly).
Stepper precision 'single' or 'double' ('double' without a turbulence closure, refuse_turbulence_precision).
definition._create_flow builds it when a model setting or a porous_medium feature asks
for one (else the plain FluidPhysics)."""
import math

import numpy as np

from ...core.backend import array_module_of, host_copy, to_host, write_host_into
from ...core.constants import DTYPE, FACES
from ...core.model_check import model_check_of
from .lattice import (FACE_PERIODIC, FACE_PRESSURE, FACE_SLIP, FACE_VELOCITY, FACE_WALL, MAGIC_LAMBDA, MAXIMA_DTYPES,
                      N_DIRECTIONS, velocity_check)
from .lattice_models import N_POROUS_VALUES_2D, model_step_kernel
from .rans3d import KE_MODE_INITIALIZE, KE_MODE_MIXING, KE_MODE_TRANSPORT, N_KE_PARAMS, ke_params, ke_update
from .solver import (_AXIS_FACES, GRAPH_STEPS, MACH_LIMIT, MACH_WARNING, MIN_TAU_OFFSET, STORE_LATTICE,
                     TAU_OFFSET_WARNING, FluidPhysics, refuse_mach)
from .solver3d import (KARMAN_CONSTANT, N_MODEL_PARAMS, TAU_CEILING, TURBULENCE_MODELS, VISCOSITY_MODELS,
                       FluidPhysics3D, refuse_turbulence_precision)

# DIRECTION tables of the wall points (lattice.DIRECTION_X / _Y order)
_LINK_X = (0, 1, 0, -1, 0, 1, -1, -1, 1)
_LINK_Y = (0, 0, 1, 0, -1, 1, 1, -1, -1)
POROUS_PRESSURE_ROWS = 2   # porous cells this close to a pressure face are refused (_check_porous_faces)


class FluidModelPhysics(FluidPhysics):
    """FluidPhysics with a turbulence closure, a generalized Newtonian viscosity or porous media (the 3D models in 2D;
    the plain FluidPhysics step when none is active)."""

    def __init__(self, domain, time_mode: str = 'stationary', relaxation_time: float = 1.0, tolerance: float = 1e-6,
                 max_steps: int = 0, precision: str = 'single', turbulence_model: str = 'none',
                 smagorinsky_constant: float = 0.17, mixing_length_max: float = 0.0,
                 viscosity_model: str = 'newtonian', consistency_index: float = 0.0, flow_index: float = 1.0,
                 carreau_time: float = 0.0, viscosity_infinity: float = 0.0, yield_stress: float = 0.0,
                 regularisation_time: float = 0.0):
        if precision == 'half_storage':
            raise ValueError('laminar flow with a turbulence closure, viscosity model or porous medium runs no '
                             "half_storage model step (stepper precision 'single' or 'double')")
        if turbulence_model not in TURBULENCE_MODELS:
            raise ValueError(f"turbulence_model must be one of {tuple(TURBULENCE_MODELS)}, got {turbulence_model!r}")
        if not smagorinsky_constant > 0.0 or not mixing_length_max >= 0.0:
            raise ValueError(f'need smagorinsky_constant > 0 and mixing_length_max >= 0, got {smagorinsky_constant}, '
                             f'{mixing_length_max}')
        if turbulence_model == 'k_epsilon' and time_mode != 'stationary':
            raise ValueError("turbulence_model 'k_epsilon' needs time_mode 'stationary' (steady RANS: the k-epsilon "
                             'transport uses a local pseudo time step)')
        refuse_turbulence_precision(turbulence_model, precision)
        self.turbulence_model = turbulence_model
        self.smagorinsky_constant = float(smagorinsky_constant)
        self.mixing_length_max = float(mixing_length_max)
        self._turbulence_code = TURBULENCE_MODELS[turbulence_model]
        # the 3D checks and lattice constants read the same attributes (turbulence_model, _turbulence_code, the GNF
        # constants, _viscosity_code, _fluid_density, dx)
        FluidPhysics3D._check_viscosity_model(self, viscosity_model, consistency_index, flow_index, carreau_time,
                                              viscosity_infinity, yield_stress, regularisation_time)
        self.viscosity_model = viscosity_model
        self.consistency_index = float(consistency_index)
        self.flow_index = float(flow_index)
        self.carreau_time = float(carreau_time)
        self.viscosity_infinity = float(viscosity_infinity)
        self.yield_stress = float(yield_stress)
        self.regularisation_time = float(regularisation_time)
        self._viscosity_code = VISCOSITY_MODELS[viscosity_model]
        self._local_relaxation = bool(self._turbulence_code or self._viscosity_code)
        self._k_epsilon = turbulence_model == 'k_epsilon'
        # porous media: window (K_x, K_y [m^2] (inf = open), porosity eps, Forchheimer c_F) of the porous_medium
        # features (first add allocates) and their lattice (D_x, D_y, E, eps) per cell (_refresh_porous)
        self._porous_fields = None
        self._porous = None
        self._porous_dirty = False
        self._fluid_density = None   # the one fluid density of a viscosity model / k-epsilon [kg/m^3] (refresh)
        self.n_clamped = 0           # cell-steps whose local tau+ (or k-epsilon nu_t) hit a clamp (velocity checks)
        self._clamp_warned = False
        super().__init__(domain, time_mode, relaxation_time, tolerance, max_steps, precision)

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """FluidPhysics.prepare, then the model arrays: the rate each cell relaxed with (local relaxation), l^2 of the
        mixing length (mixing_length, k_epsilon), the model constants, the clamp counter (with the velocity check
        maxima: one host read per check), k-epsilon's buffers, the porous arrays (kept across a re-prepare of the same
        window)."""
        super().prepare(domain)
        xp = self.xp
        shape = self.window_shape
        placeholder = xp.zeros(1, dtype=self.dtype)
        # the 3 velocity check maxima (bits of the lattice values, velocity_check writes them), then the uint32 clamp
        # counter of the model step / ke_update
        bits = np.dtype(MAXIMA_DTYPES[np.dtype(self.dtype)])
        self._maxima_words = 3 * bits.itemsize // 4
        self._counters = xp.zeros(self._maxima_words + bits.itemsize // 4, dtype=np.uint32)
        self._check_maxima = self._counters[:self._maxima_words].view(bits)
        self._clamp_count = self._counters[self._maxima_words:]
        self._omega_effective = xp.ones(shape, dtype=self.dtype) if self._local_relaxation else placeholder
        self._turbulence_field = (xp.zeros(shape, dtype=self.dtype) if self.turbulence_model in ('mixing_length',
                                                                                            'k_epsilon')
                                  else placeholder)
        self._model_params = xp.zeros(N_MODEL_PARAMS, dtype=self.dtype)
        ke = self._k_epsilon
        if ke:
            # ke_update reads the velocity as (3, wx, wy): the lattice macros become views of it, u_z stays 0
            self._ke_velocity = xp.zeros((3,) + shape, dtype=self.dtype)
            self._lattice_x, self._lattice_y = self._ke_velocity[0], self._ke_velocity[1]
        else:
            self._ke_velocity = None
        self._ke_k = [xp.zeros(shape, dtype=self.dtype) for _ in range(2)] if ke else None
        self._ke_eps = [xp.ones(shape, dtype=self.dtype) for _ in range(2)] if ke else None
        self._eddy_viscosity = xp.zeros(shape, dtype=self.dtype) if ke else placeholder
        self._ke_force = xp.zeros((3,) + shape, dtype=self.dtype) if ke else None   # step force: body + wall shear
        self._ke_body = xp.zeros((3,) + shape, dtype=self.dtype) if ke else None    # lattice body force
        self._ke_params = xp.zeros(N_KE_PARAMS, dtype=self.dtype) if ke else None
        self._ke_face_kind = xp.zeros(len(FACES) + 2, dtype=np.int32) if ke else None   # + z faces (slip)
        self._ke_mode = KE_MODE_MIXING
        if self._porous_fields is not None and (self._porous_fields[0].shape != shape
                                                or array_module_of(self._porous_fields[0]) is not xp):
            self._porous_fields = None
        self._porous = (xp.zeros((N_POROUS_VALUES_2D,) + shape, dtype=self.dtype) if self._porous_fields is not None
                        else placeholder)
        self._porous_dirty = self._porous_fields is not None

    def solution_state(self, materials=False) -> dict:
        """FluidPhysics.solution_state plus the local rates (the effective_viscosity output) and k / eps."""
        state = super().solution_state(materials)
        if self._local_relaxation:
            state['omega_effective'] = host_copy(self._omega_effective)
        if self._k_epsilon and self._ke_mode == KE_MODE_TRANSPORT:
            state['k_epsilon'] = (host_copy(self._ke_k[0]), host_copy(self._ke_eps[0]))
        return state

    def restore_solution(self, state) -> None:
        super().restore_solution(state)
        if 'omega_effective' in state and self._local_relaxation:
            write_host_into(self._omega_effective, state['omega_effective'])
        if 'k_epsilon' in state and self._k_epsilon:
            write_host_into(self._ke_k[0], state['k_epsilon'][0])
            write_host_into(self._ke_eps[0], state['k_epsilon'][1])
            self._ke_mode = KE_MODE_TRANSPORT

    # --- model API ------------------------------------------------------------

    def add_porous_medium(self, mask, permeability, porosity=1.0, forchheimer=0.0, permeability_x=0.0,
                          permeability_y=0.0) -> None:
        """Porous medium on the window fluid cells under the full-grid mask (later calls win their cells): permeability
        K [m^2] > 0, porosity eps in (0, 1], Forchheimer coefficient c_F >= 0 (scalars or full-grid arrays);
        permeability_x / _y: a diagonal (anisotropic) permeability along the axes (a plain 0 takes the isotropic
        permeability for that axis). Guo-Zhao generalized lattice Boltzmann: the published velocity is the superficial
        (Darcy) velocity, the drag eps nu / K_a u_a + eps c_F / sqrt(K) |u| u_a (K = sqrt(K_x K_y) in the Forchheimer
        term) is implicit in the step; the Brinkman viscosity is the fluid's. Principal axes along x, y only. Not with a
        turbulence closure or a viscosity model."""
        if self._local_relaxation:
            raise ValueError(f"laminar flow '{self.name}': a porous medium takes no {self._local_model_label} (the "
                             'porous step has no local relaxation)')
        xp = self.xp
        mask = xp.asarray(mask)
        if mask.shape != (self.fields.nx, self.fields.ny):
            raise ValueError(f'porous medium mask must be a full-grid {(self.fields.nx, self.fields.ny)} array, got '
                             f'{mask.shape}')
        mask_window = mask[self.window]
        if self._porous_fields is None:
            shape = self.window_shape
            self._porous_fields = (xp.full(shape, np.inf, dtype=self.dtype), xp.full(shape, np.inf, dtype=self.dtype),
                                   xp.ones(shape, dtype=self.dtype), xp.zeros(shape, dtype=self.dtype))
            self._porous = xp.zeros((N_POROUS_VALUES_2D,) + shape, dtype=self.dtype)

        def isotropic_axis(value):
            return np.ndim(value) == 0 and array_module_of(value) is np and float(value) == 0.0
        axes = tuple(permeability if isotropic_axis(value) else value for value in (permeability_x, permeability_y))
        for target, value in zip(self._porous_fields, (*axes, porosity, forchheimer)):
            values = xp.asarray(value, dtype=self.dtype)
            if values.ndim and values.shape != (self.fields.nx, self.fields.ny):
                raise ValueError(f'porous medium values must be scalars or full-grid arrays, got shape {values.shape}')
            xp.copyto(target, values[self.window] if values.ndim else values, where=mask_window)
        permeability_x_w, permeability_y_w, porosity_w, forchheimer_w = self._porous_fields
        bad = [int(value) for value in to_host(xp.stack([
            (mask_window & ~(permeability_x_w > 0.0)).sum() + (mask_window & ~(permeability_y_w > 0.0)).sum(),
            (mask_window & ~((porosity_w > 0.0) & (porosity_w <= 1.0))).sum(),
            (mask_window & ~(forchheimer_w >= 0.0)).sum()]))]
        if any(bad):
            raise ValueError(f"laminar flow '{self.name}': porous medium values out of range on {bad[0]} cell-axes "
                             f'(permeability <= 0), {bad[1]} cells (porosity outside (0, 1]), {bad[2]} cells '
                             '(forchheimer < 0)')
        self._porous_dirty = self._solution_dirty = self._faces_dirty = True

    def effective_viscosity_window(self):
        """(wx, wy) dynamic viscosity [Pa s] the latest step relaxed with: rho (1/omega+ - 1/2) dx^2 / (3 dt) of the
        local rates (molecular + eddy viscosity, or the generalized Newtonian one), 0 on solids; without local
        relaxation the materials' viscosity."""
        if not self._local_relaxation or self._lattice_dt is None:
            return super().effective_viscosity_window()
        xp = self.xp
        scale = self.dtype(self.dx ** 2 / (3.0 * self._lattice_dt))
        tau_offset = self.dtype(1.0) / self._omega_effective - self.dtype(0.5)
        return xp.where(self._fluid, self._mass_density * tau_offset * scale, self.dtype(0.0)).astype(DTYPE, copy=False)

    def solve_summary(self) -> str:
        closure = f', {self._local_model_label}' if self._local_relaxation else ''
        if self._porous_fields is not None:
            finite = self.xp.isfinite
            n_porous = int((self._fluid & (finite(self._porous_fields[0]) | finite(self._porous_fields[1]))).sum())
            closure += f', porous media (Guo-Zhao) on {n_porous} cells'
        clamped = f', {self.n_clamped} clamped cell-steps' if self.n_clamped else ''
        return super().solve_summary().replace('D2Q9 TRT', f'D2Q9 TRT{closure}', 1) + clamped

    # --- internals ------------------------------------------------------------

    @property
    def _local_model_label(self):
        if self._turbulence_code:
            return f'turbulence {self.turbulence_model}'
        return f'viscosity model {self.viscosity_model}'

    @property
    def _model_step(self) -> bool:
        """Whether the steps run lattice_models' model step (a local relaxation or porous media)."""
        return self._local_relaxation or self._porous_fields is not None

    def _refresh_lattice(self):
        """FluidPhysics._refresh_lattice (fluid mask, wall links, dt_lbm), then one fluid for a viscosity model /
        k-epsilon, the mixing length and the porous arrays (rebuilt at the next _prepare_lattice)."""
        super()._refresh_lattice()
        if self._viscosity_code or self._k_epsilon:
            self._check_one_fluid()
        if self.turbulence_model in ('mixing_length', 'k_epsilon'):
            self._refresh_mixing_length()
        self._porous_dirty = self._porous_fields is not None

    def _check_one_fluid(self):
        """A viscosity model or k-epsilon needs one fluid material (uniform viscosity and density: the model constants
        are scalars); sets _fluid_density, and checks Carreau's mu_inf."""
        xp = self.xp
        density = self._mass_density
        rho_min, rho_max = (float(value) for value in to_host(xp.stack([
            xp.where(self._fluid, density, self.dtype(np.inf)).min(), density.max()])))
        if self._uniform_viscosity is None or rho_min != rho_max:
            model = "turbulence_model 'k_epsilon'" if self._k_epsilon else f'viscosity_model {self.viscosity_model!r}'
            raise ValueError(f"laminar flow '{self.name}': {model} needs one fluid material (uniform viscosity and "
                             f'density), got several kinematic viscosities or density {rho_min:.4g} .. {rho_max:.4g} '
                             'kg/m^3')
        self._fluid_density = rho_max
        if self.viscosity_model == 'carreau':
            FluidPhysics3D._check_carreau(self, self._uniform_viscosity * rho_max, 'laminar flow')

    def _refresh_mixing_length(self):
        """Per-cell l^2 [cells^2] of the mixing length: l = kappa d (capped at mixing_length_max), d the distance from
        the cell centre to the nearest no-slip surface, sampled as wall points (_wall_points: the wall position on every
        link into a solid cell, at its Bouzidi fraction with interpolated walls, else halfway; wall faces; periodic
        axes wrap, slip faces mirror, inlet / pressure faces are open). Host k-d tree (scipy) at each lattice refresh:
        exact for walls along the axes, within ~0.1 cell next to oblique / curved ones."""
        from scipy.spatial import cKDTree
        fluid = np.array(to_host(self._fluid), dtype=bool)
        cap = self.mixing_length_max / self.dx
        points = self._wall_points(fluid)
        if not len(points):
            if cap <= 0.0:
                raise ValueError(f"laminar flow '{self.name}': turbulence_model '{self.turbulence_model}' needs a "
                                 'no-slip surface (a solid cell or a wall face) to measure the wall distance, or a '
                                 'mixing_length_max > 0 as the length everywhere')
            length = np.full(fluid.shape, cap)
        else:
            cells = np.argwhere(fluid).astype(np.float64)
            distance, _ = cKDTree(points).query(cells, workers=-1)
            length = np.zeros(fluid.shape)
            length[fluid] = KARMAN_CONSTANT * distance
            if cap > 0.0:
                np.minimum(length, cap, out=length)
        write_host_into(self._turbulence_field, np.where(fluid, length * length, 0.0).astype(self.dtype))

    def _wall_points(self, fluid):
        """(P, 2) float64 wall sample points in cell units (cell (i, j) centred at (i, j)): fluid cell - delta c_q on
        each link q into a window solid (Bouzidi delta of the link, else 1/2) and every half cell along the wall faces;
        then mirrored across the slip faces and repeated one period either way along periodic axes."""
        wx, wy = fluid.shape
        kinds = {face: self.faces[face].kind for face in FACES}
        periodic = (kinds['x_lo'] == FACE_PERIODIC, kinds['y_lo'] == FACE_PERIODIC)
        if self._wall_row is not None:
            rows = np.asarray(to_host(self._wall_row))
            fractions = np.asarray(to_host(self._wall_fraction), dtype=np.float64).reshape(-1, N_DIRECTIONS - 1)
        pieces = []
        cell_i, cell_j = np.nonzero(fluid)
        for q in range(1, N_DIRECTIONS):
            source_i, source_j = cell_i - _LINK_X[q], cell_j - _LINK_Y[q]
            if periodic[0]:
                source_i = source_i % wx
            if periodic[1]:
                source_j = source_j % wy
            inside = (source_i >= 0) & (source_i < wx) & (source_j >= 0) & (source_j < wy)
            solid = inside & ~fluid[np.clip(source_i, 0, wx - 1), np.clip(source_j, 0, wy - 1)]
            if not solid.any():
                continue
            i, j = cell_i[solid], cell_j[solid]
            delta = np.full(i.size, 0.5)
            if self._wall_row is not None:
                row = rows[i, j]
                linked = row >= 0
                delta[linked] = fractions[row[linked], q - 1]
            pieces.append(np.stack([i - delta * _LINK_X[q], j - delta * _LINK_Y[q]], axis=1))
        half_x, half_y = np.arange(2 * wx + 1) / 2.0 - 0.5, np.arange(2 * wy + 1) / 2.0 - 0.5
        for face, (line, fixed) in {'x_lo': (half_y, -0.5), 'x_hi': (half_y, wx - 0.5), 'y_lo': (half_x, -0.5),
                                    'y_hi': (half_x, wy - 0.5)}.items():
            if kinds[face] == FACE_WALL:
                constant = np.full(line.size, fixed)
                pieces.append(np.stack([constant, line] if face[0] == 'x' else [line, constant], axis=1))
        points = np.concatenate(pieces) if pieces else np.zeros((0, 2))
        for axis, (lo, hi) in enumerate(_AXIS_FACES.values()):
            size = (wx, wy)[axis]
            if periodic[axis]:
                shift = np.zeros(2)
                shift[axis] = size
                points = np.concatenate([points, points + shift, points - shift])
                continue
            for face, plane in ((lo, -0.5), (hi, size - 0.5)):
                if kinds[face] == FACE_SLIP and len(points):
                    mirrored = points.copy()
                    mirrored[:, axis] = 2.0 * plane - mirrored[:, axis]
                    points = np.concatenate([points, mirrored])
        return points

    def _prepare_lattice(self, dt):
        if self._relaxation_dt != dt:
            self._porous_dirty = self._porous_fields is not None
        super()._prepare_lattice(dt)
        if self._porous_dirty:
            self._refresh_porous(dt)

    def _update_relaxation(self, dt):
        """FluidPhysics._update_relaxation (k_epsilon: one fluid, the uniform rates without the MIN_TAU_OFFSET raise:
        the eddy viscosity carries the stability, cells without enough are clamped and counted), then the lagged rate's
        start and the model constants (model_params, k-epsilon's ke_params) of dt."""
        if not self._k_epsilon:
            super()._update_relaxation(dt)
        else:
            smallest = 3.0 * self._uniform_viscosity * dt / self.dx ** 2   # one fluid: _check_one_fluid
            if smallest < TAU_OFFSET_WARNING:
                self.runtime_warnings.append(
                    f'molecular lattice relaxation time 0.5 + {smallest:.3g} (k_epsilon): stable only where the eddy '
                    f'viscosity lifts tau+ above 0.5 + {MIN_TAU_OFFSET:g}; cells below are clamped (counted in the '
                    'summary): a high-Reynolds-number RANS run on a coarse mesh')
            self._uniform_omega_plus.fill(self.dtype(1.0 / (0.5 + smallest)))
            self._uniform_omega_minus.fill(self.dtype(1.0 / (0.5 + MAGIC_LAMBDA / smallest)))
            self._drop_cell_arrays('_omega_plus', '_omega_minus')
            self._relaxation_stride = np.int32(0)
            self._relaxation_dt = dt
            write_host_into(self._ke_params, ke_params(smallest / 3.0, KARMAN_CONSTANT))
        if not self._local_relaxation:
            return
        # the lagged rate starts at the molecular one (the first step's pressure faces and GNF guess)
        xp = self.xp
        xp.copyto(self._omega_effective, self._omega_plus if self._relaxation_stride else self._uniform_omega_plus)
        params = np.zeros(N_MODEL_PARAMS, dtype=self.dtype)
        params[0] = self.smagorinsky_constant ** 2
        params[1] = 0.5 + MIN_TAU_OFFSET
        params[2] = TAU_CEILING
        params[3:6] = FluidPhysics3D._viscosity_model_params(self, dt)
        write_host_into(self._model_params, params)

    def _refresh_porous(self, dt):
        """Lattice (D_x, D_y, E, eps) per cell of the POROUS step for time step dt: D_a = eps nu dt / K_a (nu the cell's
        kinematic viscosity), E = eps c_F dx / sqrt(K), K = sqrt(K_x K_y); open cells (K = inf) D = E = 0, eps = 1."""
        xp = self.xp
        permeability_x, permeability_y, porosity, forchheimer = self._porous_fields
        kinematic = self._kinematic_viscosity()
        kinematic *= dt
        kinematic *= porosity
        for axis, values in enumerate((permeability_x, permeability_y)):
            xp.copyto(self._porous[axis], (kinematic / values).astype(self.dtype))
        del kinematic
        mean = xp.sqrt(permeability_x.astype(np.float64) * permeability_y)
        xp.copyto(self._porous[2], (porosity * forchheimer * self.dx / xp.sqrt(mean)).astype(self.dtype))
        del mean
        xp.copyto(self._porous[3], porosity)
        self._porous_dirty = False

    def _refresh_forces(self, dt):
        """FluidPhysics._refresh_forces; k_epsilon: the lattice body force per cell into ke_update's input (the step
        reads ke_update's force: body + wall shear)."""
        super()._refresh_forces(dt)
        if self._k_epsilon:
            xp = self.xp
            if self._force_stride:
                xp.copyto(self._ke_body[0], self._force_lattice_x)
                xp.copyto(self._ke_body[1], self._force_lattice_y)
            else:
                xp.copyto(self._ke_body[0], self._uniform_force_x)
                xp.copyto(self._ke_body[1], self._uniform_force_y)

    def _update_face_values(self, dt):
        """FluidPhysics._update_face_values; porous cells next to a pressure face are refused; k_epsilon: the walls
        kept for ke_update (_ke_face_kind, z faces slip) and handed to the step as slip (the wall function replaces
        no-slip)."""
        super()._update_face_values(dt)
        if self._porous_fields is not None:
            self._check_porous_faces()
        if self._k_epsilon:
            self._check_wall_function_faces()
            kinds = [self.faces[face].kind for face in FACES]
            self._ke_face_kind[...] = self.xp.asarray(kinds + [FACE_SLIP, FACE_SLIP], dtype=np.int32)
            step_kinds = tuple(FACE_SLIP if kind == FACE_WALL else kind for kind in kinds)
            if step_kinds != self._uploaded_face_kinds:   # the base uploaded the walls: rewrite (in place: graphs)
                self._face_kind[...] = self.xp.asarray(step_kinds, dtype=np.int32)
                self._uploaded_face_kinds = step_kinds

    def _check_porous_faces(self):
        """Porous cells (finite K or eps < 1) within POROUS_PRESSURE_ROWS of a pressure face are refused (model_check):
        the face rule's TRT shear term rebuilds the neighbours' velocity as m - G / 2 (lattice.neighbour_velocity), not
        the Guo-Zhao u (one host read per face refresh)."""
        faces = [face for face in FACES if self.faces[face].kind == FACE_PRESSURE]
        if not faces:
            return
        xp = self.xp
        permeability_x, permeability_y, porosity, _ = self._porous_fields
        porous = self._fluid & (xp.isfinite(permeability_x) | xp.isfinite(permeability_y) | (porosity < 1.0))
        rows = POROUS_PRESSURE_ROWS
        edges = {'x_lo': porous[:rows], 'x_hi': porous[-rows:], 'y_lo': porous[:, :rows], 'y_hi': porous[:, -rows:]}
        counts = [int(value) for value in to_host(xp.stack([edges[face].sum() for face in faces]))]
        touching = [face for face, count in zip(faces, counts) if count]
        if touching:
            model_check_of(self.domain).refuse(
                f"laminar flow '{self.name}': porous medium within {rows} cells of the pressure face(s) "
                f"{', '.join(touching)}: the pressure rule needs plain fluid there; leave a gap of open fluid, or "
                'drive the flow by a body force / velocity inlet',
                'the pressure rule takes the velocity gradient beside those faces without the porous drag: pressure '
                'and velocity are off in the first cells there (the more, the lower the permeability), and with them '
                'the flow rate the pressure drives', key=(self.name, 'porous pressure face'))

    def _check_wall_function_faces(self):
        """k_epsilon: stationary wall faces only (the wall function takes the cell velocity relative to a wall at
        rest), no velocity inlets (no inlet turbulence boundary)."""
        for face, condition in self.faces.items():
            if condition.kind == FACE_WALL and condition.profile is not None and np.any(condition.profile != 0.0):
                raise ValueError(f"laminar flow '{self.name}': turbulence_model 'k_epsilon' takes stationary walls "
                                 f'only (the wall function on {face} assumes a wall at rest)')
            if condition.kind == FACE_VELOCITY:
                raise ValueError(f"laminar flow '{self.name}': turbulence_model 'k_epsilon' takes no velocity inlet "
                                 f'({face}): no inlet turbulence boundary is built; drive the flow by a body force or '
                                 'pressure faces')

    def _step_kernel(self):
        if not self._model_step:
            return super()._step_kernel()
        return model_step_kernel(self._turbulence_code, self._viscosity_code, self._porous_fields is not None,
                                 self._wall_row is not None)

    def _step_arguments(self, source, target, store_mode):
        """lbm_trt_step arguments (k_epsilon: ke_update's per-cell force at stride 1) + the model step's extras."""
        arguments = super()._step_arguments(source, target, store_mode)
        if not self._model_step:
            return arguments
        if self._k_epsilon:
            arguments = (*arguments[:8], self._ke_force[0], self._ke_force[1], *arguments[10:18], np.int32(1),
                         *arguments[19:])
        field = self._eddy_viscosity if self._k_epsilon else self._turbulence_field
        return (*arguments, self._omega_effective, field, self._model_params, self._clamp_count, self._porous)

    def _ke_arguments(self, side):
        """ke_update arguments from the k / eps buffer `side` into the other one."""
        wx, wy = self.window_shape
        return (self._ke_velocity, self._ke_k[side], self._ke_eps[side], self._ke_k[1 - side], self._ke_eps[1 - side],
                self._eddy_viscosity, self._ke_force, self._ke_body, np.int32(1), self._fluid, self._ke_face_kind,
                self._turbulence_field, self._ke_params, np.int32(self._ke_mode), np.int32(wx), np.int32(wy),
                np.int32(1), self._clamp_count)

    def _run_steps(self, n_steps, final_mode):
        """FluidPhysics._run_steps; k_epsilon: a ke_update launch before every lattice step (nu_t, k / eps, the force
        of the step), every step at STORE_LATTICE (ke_update reads every cell's velocity); silent pairs replay as CUDA
        graphs as in the base (k / eps and populations swap together: even blocks end where they started)."""
        if not self._k_epsilon:
            super()._run_steps(n_steps, final_mode)
            return
        kernel = self._step_kernel()
        launch = self._launch
        remaining = n_steps
        if remaining and self._ke_mode == KE_MODE_INITIALIZE:   # its mode argument changes after one step
            self._ke_eager_step(kernel, final_mode if remaining == 1 else STORE_LATTICE)
            remaining -= 1
        if not remaining:
            return
        silent_steps = remaining - 1
        if self.use_step_graphs and silent_steps >= 2:
            first, second = self._populations
            forward = (self._ke_arguments(0), self._step_arguments(first, second, STORE_LATTICE))
            backward = (self._ke_arguments(1), self._step_arguments(second, first, STORE_LATTICE))

            def block_of(count):
                def block():
                    for index in range(count):
                        ke_arguments, step_arguments = backward if index % 2 else forward
                        ke_update(*launch, ke_arguments)
                        kernel(*launch, step_arguments)
                return block
            # flat argument tuples as the base keeps them (_drop_cell_arrays scans kept[1] for freed arrays)
            kept_forward, kept_backward = (*forward[0], *forward[1]), (*backward[0], *backward[1])
            argument_key = (id(kernel), id(ke_update),
                            *(value.item() if isinstance(value, np.generic) else id(value)
                              for value in kept_forward))
            graph_steps = GRAPH_STEPS
            while graph_steps >= 2:
                while silent_steps >= graph_steps:
                    self._fixed_block((graph_steps, *argument_key), (kernel, kept_forward, kept_backward),
                                      block_of(graph_steps))
                    silent_steps -= graph_steps
                    self.total_steps += graph_steps
                graph_steps //= 2
        for _ in range(silent_steps):
            self._ke_eager_step(kernel, STORE_LATTICE)
        self._ke_eager_step(kernel, final_mode)

    def _ke_eager_step(self, kernel, store_mode):
        """One ke_update and one lattice step (launched now); the buffers swap; initialization turns into transport."""
        ke_update(*self._launch, self._ke_arguments(0))
        self._ke_k.reverse()
        self._ke_eps.reverse()
        if self._ke_mode == KE_MODE_INITIALIZE:
            self._ke_mode = KE_MODE_TRANSPORT
        source, target = self._populations
        kernel(*self._launch, self._step_arguments(source, target, store_mode))
        self._populations.reverse()
        self.total_steps += 1

    def _velocity_change(self):
        """FluidPhysics._velocity_change with the clamp counter read in the same host read (one warning)."""
        counters = self._counters
        self._check_maxima.fill(0)
        velocity_check(*self._check_launch, (self._lattice_x, self._lattice_y, self._saved_x, self._saved_y,
                                             self._check_maxima, np.int32(self._lattice_x.size)))
        values = np.array(to_host(counters))
        change_x, change_y, speed_squared = (float(value) for value in values[:self._maxima_words].view(self.dtype))
        self._last_check_step = self.total_steps
        n_clamped = int(values[self._maxima_words])
        if n_clamped:
            self._clamp_count.fill(0)
            self.n_clamped += n_clamped
            if not self._clamp_warned:
                self._clamp_warned = True
                self.runtime_warnings.append(
                    f'{n_clamped} cell-steps of the {self._local_model_label} had their local relaxation time '
                    f'(or k-epsilon eddy viscosity) clamped to [0.5 + {MIN_TAU_OFFSET:g}, {TAU_CEILING:g}] (a local '
                    'viscosity too small for the lattice, e.g. a power law thinning below the stable limit, or a '
                    "blow-up): the flow there is not the model's; raise relaxation_time, lower the drive or refine "
                    'the mesh')
        if not (math.isfinite(change_x) and math.isfinite(change_y) and math.isfinite(speed_squared)):
            raise RuntimeError(f"laminar flow '{self.name}' diverged (NaN / inf velocity after {self.total_steps} "
                               'lattice steps): lower the inlet velocities, pressures or forces, or relaxation_time')
        change, peak = max(change_x, change_y), float(np.sqrt(self.dtype(speed_squared)))
        mach = math.sqrt(3.0) * peak
        self.peak_mach = max(self.peak_mach, mach)
        if mach > MACH_LIMIT:
            refuse_mach(self, f"laminar flow '{self.name}'", mach)
        elif mach > MACH_WARNING and not self._mach_warned:
            self._mach_warned = True
            self.runtime_warnings.append(f'lattice Mach number {mach:.3g} > {MACH_WARNING:g}: compressibility errors '
                                         'grow as Ma^2; lower relaxation_time or refine the mesh')
        return change, peak

    def _march_to_steady(self):
        """FluidPhysics._march_to_steady; k_epsilon from a fresh start: a mixing-length march first (its count of
        unconverged marches and warning are not kept), then k and eps from its local equilibrium and the k-epsilon
        march (fluid_flow_3d's stages)."""
        if not self._k_epsilon or self._ke_mode != KE_MODE_MIXING:
            super()._march_to_steady()
            return
        unconverged, warning = self.n_unconverged, self.last_warning
        super()._march_to_steady()
        warm_steps = self.last_march_steps
        self.n_unconverged, self.last_warning = unconverged, warning
        self._ke_mode = KE_MODE_INITIALIZE
        super()._march_to_steady()
        self.last_march_steps += warm_steps
