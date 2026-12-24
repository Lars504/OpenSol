"""SuperfluidFilmBase: the solver every superfluid film type shares (static thickness, third-sound resonances, driven
response, shown fields) over a FilmSpace, with the registration points through which features and topic modules extend
it. The surfaces that carry a film are in solver_flat (planar triangles, 1D lines), solver_outline ((r, z) outlines) and
solver_surface (faces of solids in 3D)."""
# Chain of lazily solved objects, each built from the one before and dropped by invalidate():
#   static_space  film space of azimuthal order 0 without held dofs (finalize)
#   space         film space of the waves: order m, held dofs at 0; same dofs, elements and quadrature points
#   profile       static thickness d on static_space (static_profile.solve_static_profile)
#   film          LinearFilm about d on `space`, with the terms of the registered contributors
#   eigen_solve   FilmResonanceSolve of an eigenfrequency study, or `response` of a driven solve
# Registration points (every callable gets this solver first; `name` = the feature, unique per point):
#   add_static_potential(name, f)   f(solver, space) -> V [m^2/s^2], coefficient of the static film equation
#   add_linear_term(name, f)        f(solver, film): calls film.add_field / add_rate_term / add_background_flow / ...
#                                   (an attribute runs_last = True: after the others, for terms that read theirs)
#   optical_loads.append(load)      with load.potential as such a potential: the optomechanics studies give it the solved
#                                   light (apply_optical_loads) before the resonances
#   add_drive(name, f)              f(solver, film, omega) -> {equation: load vector (dofs,)}, peak phasors
#   add_mode_observer(name, f)      f(solver, eigen_solve) after every resonance solve, before a resonance is shown
#   add_response_observer(name, f)  f(solver, response) after every driven solve
#   add_source_slot(name, f)        f(solver, array): inject_source(name, array) of a coupling; call invalidate()
#   set_time_stepper(stepper)       .step(solver, t, dt), .dt_limit(), .scalars(solver): a time-dependent run
#   add_time_participant(name, p)   p.advance(solver, state, t, dt) after every step [t, t + dt] of the film, state = the
#                                   nonlinear.FilmState at t + dt; p.dt_limit() [s] (math.inf: none), read before a step
#   set_background_velocity(name, f)  f(solver, space) -> v0 (m, q, c) [m/s] at the quadrature points of a space of this film:
#                                   the steady flow of vortices and persistent currents, rho_s d v0 divergence-free; one
#                                   provider. Read it with background_velocity(space), again whenever vortices moved. Its
#                                   pressure (d(rho_s h)/dh / rho) |v0|^2 / 2 is a static potential the same feature adds:
#                                   static_potential holds it, a time stepper adds v0 . grad phi and |grad phi|^2 / 2 only
# What a contributor returns may depend on coupled fields: it calls invalidate() when they change.
#
# Potentials: V = g x (height coordinate) + the registered ones, mu_0 = 0 for bulk helium at the coordinate -H
# (reservoir_height), mu_0 < 0 for a gas below saturation (pressure_ratio), else mu_0 follows from the held volume.
# Phasors exp(+j omega t), peak values; a resonance is scaled to a largest thickness change of 1 m.
import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...core.solver_base import ONE_LONG_STEP, SUB_STEPS, PhysicsSolver, ResultNotSolved, quasi_static_step
from .laws import (VanDerWaals, atomic_layers, crossover_wavelength, dispersion_wavenumber, healing_length,
                   pressure_deficit, third_sound_speed)
from .linear import DrivenFilm, film_about
from .modes import solve_film_modes
from .renderer import STATE_FIELD_NAMES
from .static_profile import solve_static_profile

ALPHA_ARRAY = 'alpha_vdw'                  # MaterialGrid array [m^5/s^2]
MEAN_THICKNESS, RESERVOIR_HEIGHT = 'mean_thickness', 'reservoir_height'
PRESSURE_RATIO, VOLUME = 'pressure_ratio', 'volume'
FILLINGS = (MEAN_THICKNESS, RESERVOIR_HEIGHT, PRESSURE_RATIO, VOLUME)
MIN_ATOMIC_LAYERS = 3.0                    # thinner: a continuous superfluid film is doubtful
NON_RETARDED_LIMIT = 10e-9                 # [m] thicker: the plain 1 / h^3 law misses 12 % or more of c3
TYPICAL_RETARDATION = 23e-9                # [m] of silicon (materials/silica.py), for the size of that error only
FEW_ELEMENTS = {1: 10.0, 2: 4.0}           # elements per wavelength below which a warning follows, by element order
LOST_ELEMENTS = 2.0                        # below: no wave of that length on the mesh
RESOLVED_HEALING = 1.0                     # elements longer than this x the healing length blur a thickness step


@dataclass(frozen=True)
class HeliumState:
    """The liquid at one temperature. superfluid_fraction(h) -> rho_s / rho at the local thickness h [m] (an array),
    of its shape."""
    temperature: float                     # [K]
    density: float                         # [kg/m^3]
    surface_tension: float                 # [N/m], 0: left out
    superfluid_fraction: object


@dataclass(frozen=True)
class Filling:
    """What fixes the amount of helium: kind (FILLINGS) and its value [m], [m], [1] or [m^3]."""
    kind: str
    value: float

    def __post_init__(self):
        if self.kind not in FILLINGS:
            raise ValueError(f"superfluid film: unknown filling {self.kind!r}; valid: {', '.join(FILLINGS)}")


@dataclass(frozen=True, eq=False)
class FilmResonance:
    """One numbered resonance (1 = nearest the target) around its modes.FilmMode."""
    number: int
    mode: object

    @property
    def omega(self) -> float:
        """Real part of the angular frequency [rad/s]."""
        return self.mode.omega.real

    @property
    def frequency(self) -> float:
        return self.mode.frequency

    @property
    def frequency_imag(self) -> float:
        return self.mode.omega.imag / (2.0 * math.pi)

    @property
    def q_factor(self) -> float:
        return self.mode.q_factor

    def text(self) -> str:
        quality = '' if math.isinf(self.q_factor) else f', Q = {self.q_factor:.4g}'
        return f'f = {self.frequency:.6g} Hz{quality}'


@dataclass(frozen=True, eq=False)
class FilmResonanceSolve:
    """Resonances of one eigen solve, nearest the target first; info: target_frequency [Hz], requested, n_unknowns,
    operator_applications, warnings (list of texts)."""
    label: str
    resonances: tuple
    info: dict = field(default_factory=dict)

    @property
    def modes(self) -> tuple:
        """The FilmModes in resonance order."""
        return tuple(resonance.mode for resonance in self.resonances)

    def summary(self) -> str:
        info = self.info
        found = ', '.join(resonance.text() for resonance in self.resonances) or 'none'
        return (f"{len(self.resonances)} film resonance(s) nearest {info['target_frequency']:.6g} Hz: {found} "
                f"({info['n_unknowns']:,} unknowns, {info['operator_applications']} operator applications)")


@dataclass(frozen=True, eq=False)
class ShownWave:
    """The wave the fields show: dof arrays of the thickness change eta and of phi^ (potential = j phi^), and of the
    temperature change with a film_temperature feature."""
    eta: np.ndarray
    phi_amplitude: np.ndarray
    label: str
    resonance: int | None = None
    temperature: np.ndarray | None = None

    @property
    def velocity_potential(self) -> np.ndarray:
        return 1j * np.asarray(self.phi_amplitude)


class SuperfluidFilmBase(PhysicsSolver):
    """Module header. A family implements _new_space, _held_dofs, _film_ready, _height, renderer and may extend
    _static_checks; it sets `element_sizes` (longest edge [m] of each film element) and `display` in _film_ready."""

    name = 'superfluid_film'
    type_text = 'superfluid film'
    long_step = ONE_LONG_STEP
    coordinate_grids = ('cartesian',)
    azimuthal_order = 0
    mirror_factor = 1.0        # whole film / drawn part (2 per mirror plane): effective masses of the whole film take it

    def __init__(self, domain, *, helium, filling, gravity=0.0, order=2, retardation_length=None, target_frequency=0.0,
                 wave_study=True, linear_solver=None, eigen_solver=None):
        if not (math.isfinite(gravity) and gravity >= 0.0):
            raise ValueError(f'{self.type_text}: gravity must be >= 0 (the setting for the up direction gives its '
                             f'sense), got {gravity!r}')
        if not (math.isfinite(filling.value) and filling.value > 0.0):
            raise ValueError(f'{self.type_text}: {filling.kind} must be > 0, got {filling.value!r}')
        self.helium, self.filling = helium, filling
        self.gravity, self.order = float(gravity), int(order)
        self.retardation_length = retardation_length
        self.target_frequency = float(target_frequency)
        self.wave_study = bool(wave_study)     # the study solves a wave: its field is the first one shown
        self.linear_solver, self.eigen_solver = linear_solver, eigen_solver
        self.material_schema = {ALPHA_ARRAY: 0.0}
        self.runtime_warnings, self.finalize_warnings, self.finalize_notes = [], [], []
        self.n_solves = 0                      # static solves
        self.state_revision = 0                # changes of the shown state (coupling_term.state_revisions)
        self.counters = {'static_solves': 0, 'newton_iterations': 0, 'eigen_solves': 0, 'operator_applications': 0,
                         'driven_solves': 0}
        self.records = []                      # .reset(), .sample(solver, response) per driven frequency
        self._regions = []                     # (feature, bool per mesh element / window cell, typed alpha or None)
        self._held = []                        # (feature, family data of _held_dofs)
        self._static_potentials, self._linear_terms, self._drives = {}, {}, {}
        self._mode_observers, self._response_observers, self._source_slots = {}, {}, {}
        self.time_stepper = None
        self.damping_rates = {}                # linear_damping feature -> rate [1/s], also a term of the linear film
        self.time_participants = {}            # name -> object that moves with the film (module header)
        self._background = None                # (feature, f) of set_background_velocity
        self.vortices = None                   # vortices.FilmVortices, made by the first vortex feature
        self.optomechanical_couplings = []     # filled by a feature of that name; studies and tables read it
        self.film_heat = None                  # thermal.FilmHeatModel, set by definition_thermal before the features
        self.quantum_features = []             # definition_quantum.QuantumFeatureRecord of the quantum features
        self.optical_loads = []                # optomechanics.OpticalDeformation: static potentials made by light
        self.static_space = self.space = None
        self._last_thickness = None            # the next static solve starts from it
        self._warned = set()
        self._law = self._profile = self._film = self._driven = None
        self.eigen_solve = self.response = self.shown = self.selected_resonance = None
        self.fields, self._fields_outdated = {}, False
        self.prepare(domain)

    # ---- family hooks ----
    def _new_space(self, azimuthal_order):
        """A fresh FilmSpace of the coated region at that order, the family's own held dofs included."""
        raise NotImplementedError

    def _held_dofs(self, space) -> np.ndarray:
        """Bool (n_dofs,) dofs the held_edge features fix at 0 in the waves; ValueError for one without film."""
        raise NotImplementedError

    def _film_ready(self) -> None:
        """After static_space exists: element_sizes and display ((element of the grid, film element) int arrays)."""
        raise NotImplementedError

    def _height(self, points):
        """(m, q) height coordinate [m] of quadrature points along the direction gravity points against, or 0.0."""
        raise NotImplementedError

    @property
    def n_grid_elements(self) -> int:
        """Mesh elements (window cells of a line)."""
        raise NotImplementedError

    # ---- PhysicsSolver contract ----
    def prepare(self, domain) -> None:
        if self.static_space is not None and domain is not self.domain:
            raise RuntimeError(f'{self.label}: cannot move to another domain after finalize')
        self.domain = domain
        self.xp = domain.xp

    def finalize(self) -> None:
        """The film spaces and the substrate check, once every feature has registered."""
        if self.static_space is not None:
            return
        if not self._regions:
            raise ValueError(f'{self.label}: no feature says where the film lies (add a film feature)')
        self.static_space = self._new_space(0)
        self._film_ready()
        held = self._held_dofs(self.static_space)
        if self.azimuthal_order or held.any():
            self.space = self._new_space(self.azimuthal_order)
            if held.any():
                self.space.hold_dofs(held)
        else:
            self.space = self.static_space
        self.law                               # refuses a film on objects without a van der Waals coefficient
        self._publish()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Static thickness (again only after invalidate); a time stepper takes over in a time-dependent run."""
        self._require_built()
        if self.time_stepper is not None:
            self.time_stepper.step(self, 0.0 if t is None else float(t), dt)
            return
        quasi_static_step(t, dt, self._profile is None, self._solve_static, lambda time, replace: None)

    def dt_limit(self) -> float:
        if self.time_stepper is None:
            return math.inf
        self.time_stepper.start()              # a run shows and stores the state it starts from
        return self.time_stepper.dt_limit()

    def state(self) -> dict:
        if self.time_stepper is not None and self.static_space is not None:
            self.time_stepper.start()
            if self._fields_outdated:
                self._publish()
        return dict(self.fields)

    def materials_changed(self, names) -> None:
        if ALPHA_ARRAY in names:
            self.invalidate()

    def inject_source(self, name, array) -> None:
        if name not in self._source_slots:
            raise ValueError(f"{self.label} accepts sources {', '.join(self._source_slots) or 'none'}; got '{name}'")
        self._source_slots[name](self, array)

    def scalars(self) -> dict:
        """PhysicsType.scalar_outputs; empty before the static solve."""
        if self._profile is None:
            return {}
        profile, areas = self._profile, self.part_areas
        thickness = float(profile.volume.sum() / areas.sum())
        speed = np.sqrt(self.static_space.integral(self.sound_speed() ** 2) / self.static_space.area)
        values = {'film_area': float(areas.sum()), 'film_volume': float(profile.volume.sum()),
                  'mean_thickness': thickness, 'min_thickness': profile.minimum, 'max_thickness': profile.maximum,
                  'third_sound_speed': float(speed)}
        if self.time_stepper is not None:
            values.update(self.time_stepper.scalars(self))
        return values

    def conservation_records(self) -> list:
        """solver_hooks.ConservationSolver: the balances of a time-dependent run."""
        return [] if self.time_stepper is None else self.time_stepper.conservation_records()

    def work_counters(self) -> dict:
        return dict(self.counters)

    @property
    def label(self) -> str:
        return f"{self.type_text} '{self.name}'"

    # ---- registration ----
    def add_region(self, name, mask, alpha=None) -> None:
        """Coated part of the grid: bool per element (cell), full grid; alpha [m^5/s^2]: typed, else the material's."""
        self._check_open(name)
        self._regions.append((name, self._window_values(mask).astype(bool), alpha))

    def add_static_potential(self, name, contributor) -> None:
        self._register(self._static_potentials, name, contributor)

    def add_linear_term(self, name, contributor) -> None:
        self._register(self._linear_terms, name, contributor)

    def add_drive(self, name, contributor) -> None:
        self._register(self._drives, name, contributor)

    def add_mode_observer(self, name, contributor) -> None:
        self._register(self._mode_observers, name, contributor)

    def add_response_observer(self, name, contributor) -> None:
        self._register(self._response_observers, name, contributor)

    def add_source_slot(self, name, handler) -> None:
        self._register(self._source_slots, name, handler)

    def set_time_stepper(self, stepper) -> None:
        if self.time_stepper is not None:
            raise ValueError(f'{self.label}: only one time stepper per film')
        self.time_stepper = stepper
        self.long_step = SUB_STEPS

    def add_time_participant(self, name, participant) -> None:
        """Object that moves with the film in a time-dependent run (e.g. vortices), once per name (module header)."""
        if name in self.time_participants:
            raise ValueError(f"{self.label}: '{name}' is registered twice")
        for method in ('advance', 'dt_limit'):
            if not callable(getattr(participant, method, None)):
                raise TypeError(f"{self.label}: the time participant '{name}' needs a method {method}")
        self.time_participants[name] = participant

    def set_background_velocity(self, name, provider) -> None:
        """Steady flow v0 under the waves: provider(solver, space) -> (m, q, c) [m/s] (module header)."""
        if self._background is not None:
            raise ValueError(f"{self.label}: '{name}' and '{self._background[0]}' both set the background flow; one "
                             'feature must describe it as a whole')
        if not callable(provider):
            raise TypeError(f"{self.label}: '{name}' must register a callable")
        self._background = (name, provider)
        self.invalidate()

    def background_velocity(self, space):
        """(m, q, c) steady flow v0 [m/s], components space.gradient_names, at the quadrature points of static_space or
        space; None: the film is at rest. Fresh at every call (vortices may move)."""
        if self._background is None:
            return None
        name, provider = self._background
        velocity = np.asarray(provider(self, space), dtype=np.float64)
        shape = (space.n_elements, space.n_points, len(space.gradient_names))
        if velocity.shape != shape:
            raise ValueError(f"{self.label}: the background flow of '{name}' has shape {velocity.shape}, expected {shape}")
        if not np.isfinite(velocity).all():
            raise ValueError(f"{self.label}: the background flow of '{name}' is not finite")
        return velocity

    @property
    def linear_term_names(self) -> tuple:
        """Names of the add_linear_term registrations."""
        return tuple(self._linear_terms)

    @property
    def background_name(self) -> str | None:
        """Name of the set_background_velocity registration."""
        return None if self._background is None else self._background[0]

    def add_held(self, name, data) -> None:
        """Film edge held at 0 in the waves (data: what the family's _held_dofs reads)."""
        self._check_open(name)
        self._held.append((name, data))

    def add_record(self, record):
        self.records.append(record)
        return record

    def _register(self, table, name, contributor) -> None:
        if name in table:
            raise ValueError(f"{self.label}: '{name}' is registered twice")
        if not callable(contributor):
            raise TypeError(f"{self.label}: '{name}' must register a callable")
        table[name] = contributor
        self.invalidate()

    def _check_open(self, what) -> None:
        if self.static_space is not None:
            raise RuntimeError(f"{self.label}: '{what}' added after finalize")

    def _require_built(self) -> None:
        if self.static_space is None:
            raise RuntimeError(f'{self.label}: not finalized')

    def invalidate(self) -> None:
        """Forget everything solved: an input of the static thickness or of the waves changed."""
        if self._driven is not None:
            self._driven.release()
        self._law = self._profile = self._film = self._driven = None
        self.eigen_solve = self.response = self.selected_resonance = None
        if self.time_stepper is None:          # a run in time goes on from the state it shows
            self.shown = None

    def warn_once(self, key, text) -> None:
        """A run warning (logged by the study), once per key."""
        if key not in self._warned:
            self._warned.add(key)
            self.runtime_warnings.append(text)

    # ---- grid values ----
    def _window_values(self, values) -> np.ndarray:
        """Host (n_grid_elements,) of a full-grid array (a line: its window cells)."""
        values = np.asarray(to_host(values)).reshape(-1)
        if values.shape != (self.n_grid_elements,):
            raise ValueError(f'{self.label}: an element array of {values.size} entries, expected '
                             f'{self.n_grid_elements}')
        return values

    def _grid_array(self, values):
        """float32 state array on the domain's backend of (n_grid_elements,) values."""
        return self.xp.asarray(values, dtype=DTYPE)

    @property
    def region_mask(self) -> np.ndarray:
        """Bool per grid element: the coated objects (planar, line: the film itself)."""
        mask = np.zeros(self.n_grid_elements, dtype=bool)
        for _, region, _ in self._regions:
            mask |= region
        return mask

    def elements_in(self, mask) -> np.ndarray:
        """Bool (m,) film elements on the masked grid elements (an outline: on the masked solids)."""
        return self._window_values(mask).astype(bool)[self.static_space.parent_elements]

    # ---- film law ----
    @property
    def law(self):
        """VanDerWaals of the substrate under every film element (alpha (m, 1))."""
        if self._law is None:
            self._require_built()
            parents = self.static_space.parent_elements
            local = self._window_values(getattr(self.domain.materials, ALPHA_ARRAY)).astype(np.float64)[parents]
            for _, mask, alpha in self._regions:
                if alpha is not None:
                    local[mask[parents]] = alpha
            if not (np.isfinite(local).all() and (local > 0.0).all()):
                bare = [name for name, mask, _ in self._regions
                        if (mask[parents] & ~(local > 0.0)).any()]
                raise ValueError(f"{self.label}: the film of {', '.join(repr(name) for name in bare)} lies on an object "
                                 'whose material has no van der Waals coefficient. Type alpha_vdw [m^5/s^2] in the film '
                                 'feature or the material (the library has it for silica, silicon and calcium fluoride)')
            self._law = VanDerWaals(local[:, None], self.retardation_length)
        return self._law

    # ---- static thickness ----
    def static_potential(self, space) -> np.ndarray:
        """(m, q) V [m^2/s^2] of the static equation: gravity and the registered potentials."""
        potential = np.zeros((space.n_elements, space.n_points))
        if self.gravity:
            potential = potential + self.gravity * self._height(space.points)
        for name, contributor in self._static_potentials.items():
            part = space.at_quadrature(contributor(self, space))
            if np.iscomplexobj(part):
                raise ValueError(f"{self.label}: the static potential of '{name}' must be real")
            potential = potential + part
        return potential

    @property
    def part_areas(self) -> np.ndarray:
        """(n_components,) area [m^2] of each film part."""
        return self.static_space.component_sums(self.static_space.load(1.0))

    @property
    def profile(self):
        """StaticProfile, solved on first use."""
        if self._profile is None:
            self._solve_static()
        return self._profile

    def _held_amount(self, potential) -> dict:
        """solve_static_profile's chemical_potential or volume (and the potential it goes with) for the filling."""
        kind, value = self.filling.kind, self.filling.value
        if kind == MEAN_THICKNESS:             # each part keeps its own helium
            return {'potential': potential, 'volume': value * self.part_areas}
        if kind == VOLUME:                     # the parts share it through the vapour
            return {'potential': potential, 'volume': value}
        if kind == PRESSURE_RATIO:
            return {'potential': potential, 'chemical_potential': -float(pressure_deficit(value,
                                                                                         self.helium.temperature))}
        if not self.gravity:
            raise ValueError(f'{self.label}: a film fed from a reservoir needs gravity > 0 (its thickness follows from '
                             'the height above the level)')
        lowest = value + float(np.min(self._height(self.static_space.points)))
        if not lowest > 0.0:
            raise ValueError(f'{self.label}: part of the film lies {-lowest:.3g} m below the level of the reservoir; '
                             'raise reservoir_height (the height of the coordinate origin above the level)')
        return {'potential': potential + self.gravity * value, 'chemical_potential': 0.0}

    def _solve_static(self) -> None:
        self._require_built()
        space = self.static_space
        amount = self._held_amount(self.static_potential(space))
        try:
            profile = solve_static_profile(space, self.law, self.helium.density, self.helium.surface_tension,
                                           start=self._last_thickness, solver=self.linear_solver, name=self.label,
                                           **amount)
        except RuntimeError as error:
            raise RuntimeError(f'{error}. A potential or substrate that changes steeply within an element does this: '
                               "refine the mesh there, or set discretization 'linear'") from error
        self._profile, self._last_thickness = profile, profile.thickness
        self._film = None
        self.n_solves += 1
        self.state_revision += 1
        self.counters['static_solves'] += 1
        self.counters['newton_iterations'] += profile.iterations
        self._static_checks(profile)
        self._publish()

    def _static_checks(self, profile) -> None:
        """Run warnings about the range of the model."""
        layers = float(atomic_layers(profile.minimum, self.helium.density))
        if layers < MIN_ATOMIC_LAYERS:
            self.warn_once('thin', f'the film is only {layers:.2g} atomic layers thick ({profile.minimum:.3g} m) at its '
                                   'thinnest: the first layers are solid and superfluidity in such a film differs from '
                                   'the bulk values used here')
        if profile.maximum > 1.01 * NON_RETARDED_LIMIT and self.retardation_length is None:   # 1 %: round-off
            ratio = profile.maximum / TYPICAL_RETARDATION
            error = 1.0 - math.sqrt(1.0 + 4.0 / 3.0 * ratio) / (1.0 + ratio)     # of c3 ~ sqrt(h U''), laws.py
            self.warn_once('thick', f'the film is up to {profile.maximum:.3g} m thick and its attraction is taken as '
                                    '1 / h^3, which is exact for a few nm only: with a retardation length of '
                                    f'{TYPICAL_RETARDATION:.2g} m (silicon) third sound would be {100.0 * error:.0f} % '
                                    'slower at this thickness. Set retardation_length, with the alpha_vdw that was '
                                    'measured together with it')
        alpha = self.law.alpha[:, 0]
        if profile.healing_length > 0.0 and np.ptp(alpha) > 1e-6 * alpha.max():
            size = float(self.element_sizes.max())
            if size > RESOLVED_HEALING * profile.healing_length:
                self.warn_once('step', f'the substrate changes along the film: the thickness steps there over about '
                                       f'{profile.healing_length:.3g} m, elements are up to {size:.3g} m long. The '
                                       'shape of the step is blurred (thickness and volume away from it are right); '
                                       'refine the mesh at the change to resolve it')

    # ---- waves ----
    @property
    def film(self):
        """LinearFilm about the static thickness with every registered term."""
        if self._film is None:
            self._film = self.new_film()
        return self._film

    def new_film(self, terms=True):
        """A fresh LinearFilm about the static thickness; terms False: without the registered ones (no flow, no damping)."""
        profile, space, helium = self.profile, self.space, self.helium
        local = space.values_at_quadrature(profile.thickness)
        film = film_about(space, profile.thickness, self.law, density=helium.density,
                          superfluid_density=helium.density * np.asarray(helium.superfluid_fraction(local)),
                          surface_tension=helium.surface_tension, name=self.label)
        contributors = self._linear_terms.values() if terms else ()
        for contributor in sorted(contributors, key=lambda entry: getattr(entry, 'runs_last', False)):
            contributor(self, film)
        return film

    def _local(self) -> tuple:
        """((m, q) static thickness, superfluid fraction) at the quadrature points."""
        local = self.static_space.values_at_quadrature(self.profile.thickness)
        return local, np.broadcast_to(self.helium.superfluid_fraction(local), local.shape)

    def sound_speed(self) -> np.ndarray:
        """(m, q) speed c3 [m/s] of long waves."""
        local, fraction = self._local()
        return third_sound_speed(local, self.law, fraction)

    def wavelength(self, frequency) -> np.ndarray:
        """(m, q) wavelength [m] of a plane wave at a frequency [Hz] > 0, surface tension included."""
        local, fraction = self._local()
        return 2.0 * math.pi / dispersion_wavenumber(2.0 * math.pi * float(frequency), local, self.law, fraction,
                                                     self.helium.surface_tension, self.helium.density)

    def elements_per_wavelength(self, frequency) -> float:
        """Fewest elements (longest edge) per wavelength over the film."""
        return float((self.wavelength(frequency).min(axis=1) / self.element_sizes).min())

    def _resolution_text(self, frequency) -> str:
        """'' when the mesh carries waves of that frequency, else what is wrong."""
        count = self.elements_per_wavelength(frequency)
        if count >= FEW_ELEMENTS[self.order]:
            return ''
        return (f'the mesh has only {count:.2g} elements per wavelength at {frequency:.6g} Hz '
                f'(wanted: {FEW_ELEMENTS[self.order]:g} or more with '
                f"{'quadratic' if self.order == 2 else 'linear'} elements): refine it along the film")

    def solve_eigenfrequencies(self, n_resonances) -> FilmResonanceSolve:
        """The n resonances nearest target_frequency (0: the lowest), nearest first; resonance 1 is shown."""
        requested = int(n_resonances)
        film, notes = self.film, []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            found = solve_film_modes(film, self.target_frequency, requested, eigen_solver=self.eigen_solver)
        notes += [str(entry.message) for entry in caught if issubclass(entry.category, RuntimeWarning)]
        if len(found.modes) < requested and not found.crowded:
            notes.append(f'only {len(found.modes)} of the {requested} wanted resonances exist on this mesh '
                         f'({found.n_unknowns} unknowns): refine it to get more')
        if found.cut_multiplet:
            notes.append('the last resonance has a partner at the same frequency that is not in the list: ask for one '
                         'more resonance')
        modes = sorted(found.modes, key=lambda mode: abs(mode.frequency - self.target_frequency))
        highest = max((mode.frequency for mode in modes), default=0.0)
        text = self._resolution_text(highest) if highest > 0.0 else ''
        if text:
            notes.append(text)
        self.response = None
        self.eigen_solve = FilmResonanceSolve(
            self.label, tuple(FilmResonance(number, mode) for number, mode in enumerate(modes, 1)),
            {'target_frequency': self.target_frequency, 'requested': requested, 'n_unknowns': found.n_unknowns,
             'operator_applications': found.operator_applications, 'converged': found.converged,
             'warnings': notes})
        self.counters['eigen_solves'] += 1
        self.counters['operator_applications'] += found.operator_applications
        for observer in self._mode_observers.values():
            observer(self, self.eigen_solve)
        if modes:
            self.select_resonance(1)
        return self.eigen_solve

    def select_resonance(self, number) -> None:
        """Show resonance `number` (1-based), largest thickness change 1 m."""
        solve = self.eigen_solve
        if solve is None or not 1 <= int(number) <= len(solve.resonances):
            raise ValueError(f'{self.label}: no resonance {number} (solve an eigenfrequency study first)')
        resonance = solve.resonances[int(number) - 1]
        self.selected_resonance = int(number)
        self.show(ShownWave(resonance.mode.eta, resonance.mode.phi_amplitude,
                            f'resonance {number}: {resonance.text()}', int(number),
                            resonance.mode.extra.get('temperature')))

    def reset_frequency_response(self) -> None:
        """Forget the records of an earlier sweep."""
        for record in self.records:
            record.reset()
        self.eigen_solve = self.selected_resonance = self.response = None

    def solve_frequency_response(self, frequency) -> None:
        """Driven response at a frequency [Hz] > 0 to every registered drive."""
        if not self._drives:
            raise ValueError(f'{self.label}: nothing drives the film (add a pressure_drive or another drive feature)')
        film, omega = self.film, 2.0 * math.pi * float(frequency)
        if self.elements_per_wavelength(frequency) < LOST_ELEMENTS:
            raise ValueError(f'{self.label}: {self._resolution_text(frequency)}')
        text = self._resolution_text(frequency)
        if text:
            self.warn_once('resolution', text)
        if self._driven is None:
            self._driven = DrivenFilm(film, self.linear_solver)
        sources = {}
        for contributor in self._drives.values():
            for equation, load in contributor(self, film, omega).items():
                sources[equation] = sources[equation] + load if equation in sources else np.asarray(load)
        self.response = self._driven.solve(omega, sources)
        self.counters['driven_solves'] += 1
        for record in self.records:
            record.sample(self, self.response)
        for observer in self._response_observers.values():
            observer(self, self.response)
        self.show(ShownWave(self.response.eta, self.response.phi_amplitude, f'f = {float(frequency):.6g} Hz',
                            temperature=self.response.extra.get('temperature')))

    # ---- light and heat bath (model.solver_hooks: OptomechanicalSolver, OpticalLoadSolver, MechanicalBathSolver) ----
    def set_axial_wavenumber(self, wavenumber) -> None:
        """A film wave has no wavenumber along an axis: only None."""
        if wavenumber is not None:
            raise ValueError(f'{self.label}: film waves take no axial wavenumber (got {wavenumber!r} rad/m)')

    def apply_optical_loads(self, physics_by_name) -> list:
        """Hand the solved light to the optical_deformation features: the next static thickness contains it -> [(log
        level, text)]."""
        from .optomechanics import apply_optical_loads
        return apply_optical_loads(self, physics_by_name)

    def mode_weights(self, number, weighting) -> tuple:
        """(points (n, d) [m], weights (n,)) of the energy of resonance `number` (optomechanics.film_mode_weights)."""
        from .optomechanics import film_mode_weights
        return film_mode_weights(self, number, weighting)

    def resonance_quality(self, number) -> float:
        """Q of resonance `number` from the damping in the film (inf: undamped); ValueError for a growing wave."""
        from .optomechanics import solved_mode
        quality = float(solved_mode(self, number).q_factor)
        if quality < 0.0:
            raise ValueError(f'{self.label}: resonance {number} grows (Q = {quality:.4g}): it has no thermal state')
        return quality

    # ---- shown fields ----
    def show(self, wave) -> None:
        """Make a ShownWave (None: no wave) the one the fields show."""
        self.shown = wave
        self.state_revision += 1
        self._publish()

    def show_later(self, wave) -> None:
        """show(), with the element fields computed when state() is read (every step of a time-dependent run)."""
        self.shown, self._fields_outdated = wave, True
        self.state_revision += 1

    def shown_label(self) -> str | None:
        if self.shown is not None:
            return self.shown.label
        return 'static film' if self._profile is not None else 'not solved'

    def nodal_field(self, component) -> np.ndarray:
        """Real (n_dofs,) values of a nodal component of renderer.NODAL_COMPONENTS (0 before a solve; film_thickness in a
        time-dependent run: h now, else at rest)."""
        if component == 'film_thickness':
            if self.time_stepper is not None and self.shown is not None:
                return self.time_stepper.thickness
            return np.zeros(self.static_space.n_dofs) if self._profile is None else self._profile.thickness
        if self.shown is None:
            return np.zeros(self.static_space.n_dofs)
        name, part = component.rsplit('_', 1)
        values = self._shown_values(name)
        return {'re': np.real, 'im': np.imag, 'abs': np.abs, 'phase': np.angle}[part](values)

    def _shown_values(self, name) -> np.ndarray:
        """(n_dofs,) phasors of the shown wave: film_eta, film_potential or film_temperature (0 without that field)."""
        if name == 'film_temperature':
            return np.zeros(self.static_space.n_dofs) if self.shown.temperature is None else self.shown.temperature
        return self.shown.eta if name == 'film_eta' else self.shown.velocity_potential

    def element_field(self, component) -> np.ndarray:
        """Real (m,) values per film element of any component: means of nodal ones, or the velocity's."""
        if component == 'film_velocity_background':        # of the flow at rest (0 before the static solve)
            if self.time_stepper is not None and self.shown is not None:
                flow = self.time_stepper.background_velocity
            else:
                flow = None if self._profile is None else self.background_velocity(self.static_space)
            return (np.zeros(self.static_space.n_elements) if flow is None else
                    np.sqrt(self.static_space.element_average((flow ** 2).sum(axis=-1))))
        if not component.startswith('film_velocity'):
            if component.endswith(('_abs', '_phase')) and self.shown is not None:     # of the mean phasor
                mean = self.space.element_means(self._shown_values(component.rsplit('_', 1)[0]))
                return np.abs(mean) if component.endswith('_abs') else np.angle(mean)
            return self.static_space.element_means(self.nodal_field(component))
        if self.shown is None:
            return np.zeros(self.static_space.n_elements)
        velocity = self.space.gradients_at_quadrature(self.shown.velocity_potential)            # (m, q, c)
        if component == 'film_velocity_abs':
            return np.sqrt(self.space.element_average((np.abs(velocity) ** 2).sum(axis=-1)))
        axis, part = component.removeprefix('film_velocity_').rsplit('_', 1)
        if axis not in self.space.gradient_names:                                               # y on a line
            return np.zeros(self.static_space.n_elements)
        mean = self.space.element_average(velocity[..., self.space.gradient_names.index(axis)])
        return {'re': np.real, 'im': np.imag}[part](mean)

    def on_grid(self, values) -> np.ndarray:
        """(n_grid_elements,) values per film element drawn on the grid elements beside them (area means where
        several touch one), 0 elsewhere."""
        elements, sources = self.display
        weights = self.static_space.element_areas[sources]
        total = np.bincount(elements, weights=weights * values[sources], minlength=self.n_grid_elements)
        area = np.bincount(elements, weights=weights, minlength=self.n_grid_elements)
        return np.divide(total, area, out=np.zeros_like(total), where=area > 0.0)

    def _publish(self) -> None:
        self.fields = {name: self._grid_array(self.on_grid(self.element_field(name))) for name in STATE_FIELD_NAMES}
        self._fields_outdated = False

    # ---- snapshot solutions (solver_hooks.SolutionStateSolver) ----
    def solution_state(self, materials=False) -> dict:
        """Host arrays of what the renderer shows."""
        shown = self.shown
        return {'thickness': None if self._profile is None else self._profile.thickness,
                'eta': None if shown is None else shown.eta,
                'phi_amplitude': None if shown is None else shown.phi_amplitude,
                'label': None if shown is None else shown.label,
                'resonance': None if shown is None else shown.resonance, 'profile': self._profile,
                'temperature': None if shown is None else shown.temperature,
                'vortices': None if self.vortices is None else self.vortices.solution_state(),
                'time_stepper': None if self.time_stepper is None else self.time_stepper.solution_state()}

    def restore_solution(self, state) -> None:
        if state['profile'] is not None and state['profile'] is not self._profile:
            if self._driven is not None:       # the wave system belongs to the other thickness
                self._driven.release()
            self._film = self._driven = None
            self._profile, self._last_thickness = state['profile'], state['profile'].thickness
        if self.vortices is not None:
            self.vortices.restore_solution(state['vortices'])
        if self.time_stepper is not None:
            self.time_stepper.restore_solution(state['time_stepper'])
        self.shown = (None if state['eta'] is None else
                      ShownWave(state['eta'], state['phi_amplitude'], state['label'], state['resonance'],
                                state['temperature']))
        self.state_revision += 1
        self._publish()

    # ---- reads of the features ----
    def dof_of_entity(self, entity, what) -> int:
        """Film dof at a mesh node (space.dof_entities); ValueError when no film lies there."""
        entities = self.static_space.dof_entities
        found = int(np.searchsorted(entities, int(entity)))
        if found >= len(entities) or entities[found] != int(entity):
            raise ValueError(f'{self.label}: {what} does not lie on the film')
        return found

    def film_chain(self, part):
        """space_curve.FilmChain of film part `part` (1-based, as film_parts) of a line or an outline."""
        chains = getattr(self.static_space, 'chains', None)
        if chains is None:
            raise ValueError(f'{self.label}: a film on a plane has no arc length')
        if not 1 <= int(part) <= len(chains):
            raise ValueError(f'{self.label}: film part {part} does not exist (there are {len(chains)})')
        labels = self.static_space.component_of_dof
        return next(chain for chain in chains if labels[chain.dofs[0]] == int(part) - 1)

    def arc_profile(self, part) -> dict:
        """Along film part `part` (film_chain): arc_length [m], points (p, d) [m], thickness [m], eta (complex, None without
        a shown wave), closed."""
        chain = self.film_chain(part)
        if self._profile is None:
            raise ResultNotSolved(f'{self.label}: the film profile needs a solve first')
        return {'arc_length': chain.arc_length, 'points': self.static_space.dof_points[chain.dofs],
                'thickness': self.nodal_field('film_thickness')[chain.dofs], 'closed': chain.closed,
                'eta': None if self.shown is None else np.asarray(self.shown.eta)[chain.dofs]}

    def film_parts(self) -> list:
        """One dict per connected film part: area, volume, thickness (min, mean, max), layers, speed, lengths,
        chemical potential, superfluid fraction."""
        if self._profile is None:
            raise ResultNotSolved(f'{self.label}: the film table needs a solve first')
        space, profile, helium = self.static_space, self._profile, self.helium
        labels, count = space.component_of_element, space.n_components
        local, fraction = self._local()
        areas = self.part_areas
        lowest, highest = np.full(count, np.inf), np.zeros(count)
        np.minimum.at(lowest, labels, local.min(axis=1))
        np.maximum.at(highest, labels, local.max(axis=1))
        np.minimum.at(lowest, space.component_of_dof, profile.thickness)
        np.maximum.at(highest, space.component_of_dof, profile.thickness)

        def mean(values):
            weighted = (space.weights * np.broadcast_to(values, local.shape)).sum(axis=1)
            return np.bincount(labels, weights=weighted, minlength=count) / areas
        speeds = mean(third_sound_speed(local, self.law, fraction))
        healing = mean(healing_length(local, self.law, helium.surface_tension, helium.density))
        crossover = mean(crossover_wavelength(local, self.law, helium.surface_tension, helium.density))
        fractions = mean(fraction)
        rows = []
        for part in range(count):
            thickness = float(profile.volume[part] / areas[part])
            rows.append({'part': part + 1, 'area': float(areas[part]), 'volume': float(profile.volume[part]),
                         'thickness_min': float(lowest[part]), 'thickness_mean': thickness,
                         'thickness_max': float(highest[part]),
                         'atomic_layers': float(atomic_layers(thickness, helium.density)),
                         'superfluid_fraction': float(fractions[part]), 'third_sound_speed': float(speeds[part]),
                         'healing_length': float(healing[part]), 'crossover_wavelength': float(crossover[part]),
                         'chemical_potential': float(profile.chemical_potential[part])})
        return rows
