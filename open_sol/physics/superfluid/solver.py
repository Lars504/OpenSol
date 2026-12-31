"""SuperfluidFilmBase: the solver every superfluid film type shares (static thickness, third-sound resonances, driven
response, shown fields) over a FilmSpace, with the registration points through which features and topic modules extend
it. The surfaces that carry a film are in solver_flat (planar triangles, 1D lines), solver_outline ((r, z) outlines) and
solver_surface (faces of solids in 3D)."""
# Chain of lazily solved objects, each built from the one before and dropped by invalidate():
#   static_space  film space of azimuthal order 0 without held dofs (finalize)
#   space         film space of the waves: order m, held dofs at 0; same dofs, elements and quadrature points
#   profile       static thickness d on static_space (static_profile.solve_static_profile)
#   film          LinearFilm about d on `space`, with the terms of the registered contributors
#   filled        filling.FilledVolumes (None: no object is full of helium), the free surfaces are film elements of both spaces
#                 (space.free_surface: "mouths"); their thickness is a height over the face around them, of either sign
#   corners       corners.CornerLines of the film space, found with or without the feature corner_helium (then only for
#                 a warning); corner_turn [deg]: with it their helium (corner_helium()) flows in the waves and counts in
#                 `volume`
#   convex        convex_edges.SharpEdges of the film space (None: flat films); edge_force: with the film law, None
#                 without an edge that is sharp for the film or without wall_curvature; edges_at_rest(): about the
#                 profile. Whatever builds the energy or stiffness of the film from the law adds it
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
# (reservoir_height), mu_0 < 0 for a gas below saturation (pressure_ratio, gas_pressure); helium_dose: mu_0 of the cell,
# 0 at the surface of its pool (helium_cell); else mu_0 follows from the held volume. Areas, mean thickness, speeds and
# wavelengths are those of the film without mouths; the helium inside filled volumes, up to the plane of the mouths,
# belongs to the setting `volume` alone.
# Phasors exp(+j omega t), peak values; a resonance is scaled to a largest thickness change of 1 m.
import math
import warnings
from dataclasses import dataclass, field, replace

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...core.solver_base import ONE_LONG_STEP, SUB_STEPS, PhysicsSolver, ResultNotSolved, quasi_static_step
from ...fem.harmonic_resonances import searched_text
from .convex_edges import edge_force, sharp_edges_of
from .corners import check_feet, check_speed, corner_lines, missed_text, volume_with_corners
from .filling import (FACET_TURN, LARGEST_SLOPE, SMALL_SLOPE, FilledVolumes, VolumeEmpties, check_mouths,
                      cole_saam_limit, cylinder_meniscus_limit, meniscus_limit, mouth_slope, place_text,
                      wall_goes_around)
from .helium_cell import MEASURED_POINT, dose_state, gas_deficit
from .laws import (NoFiniteFilm, SurfaceLaw, VanDerWaals, WallFills, atomic_layers, crossover_wavelength,
                   dispersion_wavenumber, healing_length, pressure_deficit, third_sound_speed)
from .linear import DrivenFilm, film_about
from .modes import SearchReport, solve_film_band, solve_film_modes
from .renderer import STATE_FIELD_NAMES
from .static_profile import solve_static_profile
from .thin_film import thickness_texts
from .warm_solid import apart_solids

ALPHA_ARRAY = 'alpha_vdw'                  # MaterialGrid array [m^5/s^2]
MEAN_THICKNESS, RESERVOIR_HEIGHT = 'mean_thickness', 'reservoir_height'
PRESSURE_RATIO, VOLUME = 'pressure_ratio', 'volume'
GAS_PRESSURE, HELIUM_DOSE = 'gas_pressure', 'helium_dose'
FILLINGS = (MEAN_THICKNESS, RESERVOIR_HEIGHT, PRESSURE_RATIO, VOLUME, GAS_PRESSURE, HELIUM_DOSE)
LARGE_SHARE = 0.01                         # drawn film / helium of a dose above which a warning follows
MIN_ATOMIC_LAYERS = 3.0                    # thinner: a continuous superfluid film is doubtful
NON_RETARDED_LIMIT = 10e-9                 # [m] thicker: the plain 1 / h^3 law misses 12 % or more of c3
TYPICAL_RETARDATION = 23e-9                # [m] of silicon (materials/silica.py), for the size of that error only
FEW_ELEMENTS = {1: 10.0, 2: 4.0}           # elements per wavelength below which a warning follows, by element order
_NEAR_TARGET = 0.1                         # targets of film and solid this close (relative) are the same place
LOST_ELEMENTS = 2.0                        # below: no wave of that length on the mesh
QUIET_ENERGY = 1e-3                        # energy per area / its largest, below which a wave needs no fine mesh there
RESOLVED_EDGE, RESOLVED_VORTEX = 1.1, 1.5  # elements at a convex edge, x the healing length: across it; along it
RESOLVED_HEALING = 1.0                     # elements longer than this x the healing length blur a thickness step
NEAREST_ONLY = ('vortex_splitting, vortex_count and swing compare the waves nearest target_frequency with and without '
                'the flow: they need the search nearest the target, not a band')
SUPERFLUID_BULK = 0.99                     # smallest rho_s / rho of helium in filled volumes with vibrating walls
FIRST_SOUND_SPEED = 238.0                  # [m/s] of bulk helium at low temperature
COMPRESSIBLE = 0.01                        # (omega l / c1)^2 of a filled volume above which a warning follows
_BULK_THICKNESS = 1.0                      # [m] a film this thick is bulk helium, for HeliumState.superfluid_fraction
_NM = 1e-9


@dataclass(frozen=True)
class HeliumState:
    """The liquid at one temperature. superfluid_fraction(h) -> rho_s / rho at the local thickness h [m] (an array),
    of its shape; superfluid_fraction(h, at=T): that at T [K] of the same shape (a typed one stays as it is)."""
    temperature: float                     # [K]
    density: float                         # [kg/m^3]
    surface_tension: float                 # [N/m], 0: left out
    superfluid_fraction: object


@dataclass(frozen=True)
class Filling:
    """What fixes the amount of helium: kind (FILLINGS) and its value [m], [m], [1], [m^3], [Pa] or fills [1] of `dose`
    (helium_cell.HeliumDose, for helium_dose alone)."""
    kind: str
    value: float
    dose: object = None

    def __post_init__(self):
        if self.kind not in FILLINGS:
            raise ValueError(f"superfluid film: unknown filling {self.kind!r}; valid: {', '.join(FILLINGS)}")
        if (self.dose is None) != (self.kind != HELIUM_DOSE):
            raise ValueError(f'superfluid film: a HeliumDose belongs to the filling {HELIUM_DOSE}, and only to it')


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
    operator_applications, warnings (list of texts), searched [(low, high)] [Hz] in which no wave is missing and its
    searched_text; of a band (ascending in frequency): band, shifts, target_frequency nan. beyond: FilmModes behind the
    requested ones (solver.partner_modes), as the search found them: only to know the partner of a resonance, in no
    table and not stored."""
    label: str
    resonances: tuple
    info: dict = field(default_factory=dict)
    beyond: tuple = ()

    @property
    def modes(self) -> tuple:
        """The FilmModes in resonance order."""
        return tuple(resonance.mode for resonance in self.resonances)

    def summary(self) -> str:
        info = self.info
        found = ', '.join(resonance.text() for resonance in self.resonances) or 'none'
        where = (f"nearest {info['target_frequency']:.6g} Hz" if info.get('band') is None else
                 f"in f = {info['band'][0]:.6g} - {info['band'][1]:.6g} Hz, {info['shifts']} shifts")
        return (f"{len(self.resonances)} film resonance(s) {where}: {found} "
                f"({info['n_unknowns']:,} unknowns, {info['operator_applications']} operator applications)"
                + info.get('at_rest', ''))


@dataclass(frozen=True, eq=False)
class ShownWave:
    """The wave the fields show: dof arrays of the thickness change eta and of phi^ (potential = j phi^), and of the
    temperature change with a film_temperature feature."""
    eta: np.ndarray
    phi_amplitude: np.ndarray
    label: str
    resonance: int | None = None
    temperature: np.ndarray | None = None
    bulk: np.ndarray | None = None         # phi^ at the interior dofs of filled volumes

    @property
    def velocity_potential(self) -> np.ndarray:
        return 1j * np.asarray(self.phi_amplitude)


def film_numbers(coated, count) -> np.ndarray:
    """Film element numbers of an index of SuperfluidFilmBase.film_elements among `count`."""
    return np.arange(count)[coated]


def _passed_on(error, cause, potential):
    """error with what `cause` knows of the place and the iterate, and V (m, q)."""
    vars(error).update(vars(cause), potential=potential)
    return error


class SuperfluidFilmBase(PhysicsSolver):
    """Module header. A family implements _new_space, _held_dofs, _film_ready, _height, renderer and may extend
    _static_checks, _film_notes and _closed_walls; it sets `element_sizes` (longest edge [m] of each film element) and
    `display` in _film_ready and names in space_parts what else it keeps of the film space."""

    name = 'superfluid_film'
    type_text = 'superfluid film'
    long_step = ONE_LONG_STEP
    coordinate_grids = ('cartesian',)
    azimuthal_order = 0
    mirror_factor = 1.0        # whole film / drawn part (2 per mirror plane): effective masses of the whole film take it
    mirror_axes = ()           # axes of the drawing across those planes, one entry per plane
    mirror_sides = ()          # sides of the drawing on mirror planes ('x_lo', ..), for pictures (film_view)
    wall_curvature = True      # the surface energy of films on bent walls and at edges (laws.SurfaceLaw, convex_edges)
    holds_volumes = False      # families with a volume mesh take add_filled
    beside_solid = False       # drawn beside its vibrating solid, whose material it takes in follow_solid
    # change with holes
    space_parts = ('static_space', 'space', 'filled', 'element_sizes', 'display', 'corners', 'convex')

    def __init__(self, domain, *, helium, filling, gravity=0.0, order=2, retardation_length=None, target_frequency=0.0,
                 wave_study=True, in_time=False, linear_solver=None, eigen_solver=None, free_scale=False):
        if not (math.isfinite(gravity) and gravity >= 0.0):
            raise ValueError(f'{self.type_text}: gravity must be >= 0 (the setting for the up direction gives its '
                             f'sense), got {gravity!r}')
        if not (math.isfinite(filling.value) and filling.value > 0.0):
            raise ValueError(f'{self.type_text}: {filling.kind} must be > 0, got {filling.value!r}')
        self.helium, self.filling = helium, filling
        self.cell_temperature = helium.temperature             # [K] of gas and reservoir, also if light warms the film
        self.gravity, self.order = float(gravity), int(order)
        self.retardation_length = retardation_length
        self.target_frequency = float(target_frequency)
        self.wave_study = bool(wave_study)     # the study solves a wave: its field is the first one shown
        self.in_time = bool(in_time)           # labels of the fields
        self.free_scale = bool(free_scale)     # labels of the fields: they are modes
        self.linear_solver, self.eigen_solver = linear_solver, eigen_solver
        self.material_schema = {ALPHA_ARRAY: 0.0}
        self.runtime_warnings, self.finalize_warnings, self.finalize_notes = [], [], []
        self.n_solves = 0                      # static solves
        self.state_revision = 0                # changes of the shown state (coupling_term.state_revisions)
        self.counters = {'static_solves': 0, 'newton_iterations': 0, 'eigen_solves': 0, 'operator_applications': 0,
                         'driven_solves': 0}
        self.records = []                      # .reset(), .sample(solver, response) per driven frequency
        # (feature, bool per mesh element / window cell, typed alpha: None, a number or one per element / cell)
        self._regions = []
        self._held = []                        # (feature, family data of _held_dofs)
        self._filled = []                      # (feature, bool per mesh element) of add_filled
        self.holes = None                      # hole_states.HoleStates: holes that fill and empty by themselves
        self.helium_regions = []               # (material, bool per mesh element) painted as liquid helium
        self.filled = None                     # filling.FilledVolumes, made by finalize
        self.corners = None                    # corners.CornerLines of the present film space (None: no inner corner)
        self.convex = None                     # convex_edges.SharpEdges of the present film space
        self.corner_turn = None                # [deg] smallest turn of an inner corner, set by add_corner_helium
        self._corner_state = None              # (profile, lines, CornerHelium) of corner_helium()
        self._static_potentials, self._linear_terms, self._drives = {}, {}, {}
        self._mode_observers, self._response_observers, self._source_slots = {}, {}, {}
        self.partner_modes = 0                 # modes kept behind the requested ones: FilmResonanceSolve.beyond
        self.wave_searches = 1                 # mode searches of one eigen solve: a feature that adds some counts them
        self.search_report, self._eigen_progress = None, None      # modes.SearchReport while somebody listens
        self.solved_crests = None              # crests.resonance_crests: (eigen solve, Crests)
        self.splitting_record = None           # of vortex_splitting and vortex_count features, for resonance_table
        self.vortex_count = None               # vortex_count.VortexCount of a vortex_count feature
        self.time_stepper = None
        self.damping_rates = {}                # linear_damping feature -> rate [1/s], also a term of the linear film
        self.time_participants = {}            # name -> object that moves with the film (module header)
        self._background = None                # (feature, f) of set_background_velocity
        self.vortices = None                   # vortices.FilmVortices, made by the first vortex feature
        self.vortex_traps = None               # vortex_traps.VortexTraps of a trap_table feature
        self.optomechanical_couplings = []     # filled by a feature of that name; studies and tables read it
        self.solid_name = self.solid_physics = None      # solid whose vibrations move the wall (follow_solid), its solver
        self.solid_face = None                 # face_motion.SolidFace of a planar film on a solid drawn as a section
        self._physics = {}                     # the live physics by name (follow_solid)
        self.driven_wall = self._driven_solid = None     # driven_wall.DrivenWall of a frequency response with it
        self.response_tensors = []             # driven_wall.ResponseTensor of the features of that name
        self.solid_modes = self.wall_motion = None       # wall_motion.SolidModes of this study, WallMotion of the present film
        self.film_heat = None                  # thermal.FilmHeatModel, set by definition_thermal before the features
        self.evaporation = None                # evaporation.FilmEvaporation of a coupled heat physics
        self.view_materials = ()               # film_view: (name, bool per element, is a solid) of the drawn materials
        self.view_states = None                # film_view.FilmStates of a time-dependent run
        self.quantum_features = []             # definition_quantum.QuantumFeatureRecord of the quantum features
        self.optical_loads = []                # optomechanics.OpticalDeformation: static potentials made by light
        self.typed_lights = {}                 # typed_light.TypedResonance by feature name
        self.light_coupling = None             # light_coupling.LightCoupling of an eigenfrequency study with light
        self.shift_per_displacement = None     # [Hz/m] of typed light by the solid below (solver_flat.follow_solid)
        self.light_heating = self.light_drive = None     # light_heating.LightHeating, LightDrive of these features
        self.other_solids = tuple              # () -> heat physics of the model that the film does not follow
        self.warm_solid = None                 # warm_solid.WarmSolid (a light_heating is one) that warms with the waves
        self.static_space = self.space = None
        self._last_thickness = None            # the next static solve starts from it
        self.mouth_slopes = np.zeros(0)        # of the free surfaces of filled volumes at rest (filling.mouth_slope)
        self._rest_potential = None            # (m, q) V of the last static solve
        self.helium_amounts = {}               # scalars of the fillings gas_pressure and helium_dose (_held_amount)
        self._warned = set()
        self._calls = 0                        # of step in a run in time
        self._law = self._edge_force = self._profile = self._film = self._driven = None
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

    def _film_notes(self) -> None:
        """finalize_warnings and finalize_notes about the film, once."""

    def _closed_walls(self, profile, potential):
        """Yields (film elements, ValueError) where films that the static equation allows meet or fill a hole; potential: V of
        that solve."""
        return ()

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
        if self.holes is None:
            self.build_spaces()
        else:
            self.holes.find(self)
        self._film_notes()
        if self.corner_turn is not None:
            self.finalize_notes.append(
                f'no inner corner of {self.corner_turn:g} degrees or more holds helium' if self.corners is None else
                f'helium in {self.corners.count} inner corner line(s), {self.corners.lengths.sum():.4g} m long')
        self._find_volumes()
        if not self.beside_solid:
            self.law                           # refuses a film on objects without a van der Waals coefficient
        self._publish()

    def build_spaces(self) -> None:
        """The space_parts of the elements that are full of helium now (filled: _find_volumes, hole_states)."""
        self.static_space = self._new_space(0)
        self._film_ready()
        held = self._held_dofs(self.static_space)
        if self.azimuthal_order or held.any():
            self.space = self._new_space(self.azimuthal_order)
            if held.any():
                self.space.hold_dofs(held)
        else:
            self.space = self.static_space
        self.corners = self._find_corners()
        self.convex = (sharp_edges_of(self.static_space, self.mirror_axes)
                       if self.static_space.kind in ('outline', 'surface') else None)

    def _find_corners(self):
        """corners.CornerLines of static_space; without the feature None too where they are not clear."""
        if self.static_space.kind not in ('outline', 'surface'):
            return None
        try:
            return corner_lines(self.static_space, self.mirror_axes,
                                FACET_TURN if self.corner_turn is None else self.corner_turn)
        except ValueError as error:
            if self.corner_turn is None:
                return None
            raise ValueError(f'{self.label}: {error}') from error

    def new_volumes(self):
        """FilledVolumes of static_space, None when nothing is full."""
        full = self.filled_mask
        if not full.any():
            return None
        return FilledVolumes(self.static_space, self._bulk_potential(full), self._volume_name, self.mirror_axes)

    def _volume_name(self, element) -> str:
        """Name of the feature or shape that fills a mesh element."""
        return next((name for name, mask in self._filled if mask[element]), None) or self.holes.name_at(element)

    def _find_volumes(self) -> None:
        """self.filled with the checks of the drawing: what filled volumes refuse, mouths, helium painted but not filled."""
        space = self.static_space
        full = self.filled_mask
        if self.holes is not None:             # holes that may fill are full or open at an amount of helium, not by drawing
            full = full | (self.holes.hole_of >= 0)
        for name, mask in self.helium_regions:
            beside = int((self._window_values(mask).astype(bool) & ~full)[space.outer_elements].sum()
                         if self.holds_volumes else 0)
            if beside:
                self.finalize_warnings.append(
                    f"the material '{name}' is liquid helium and lies beside {beside} film elements, but the film takes it as "
                    'empty space with a film on the walls: select its objects in a filled_volume feature if they are full')
        if not self._filled:
            return
        self.refuse_volumes()
        if self.holes is None:                 # else done by holes.find
            self.filled = self.new_volumes()
            check_mouths(self.filled, self.label)
            self.finalize_notes.append(self.filled.text())

    def refuse_volumes(self) -> None:
        """ValueError with a feature that knows the thin film only."""
        if self.time_stepper is not None:
            raise ValueError(f'{self.label}: a time-dependent run knows the thin film only, no filled volumes')
        if self.film_heat is not None and self.film_heat.name is not None:
            raise ValueError(f"{self.label}: '{self.film_heat.name}' (film temperature) does not work with filled volumes")
        if not self.helium.surface_tension > 0.0:
            raise ValueError(f'{self.label}: the free surface of a filled volume needs a surface tension > 0')
        if self._background is not None or self.vortices is not None:     # vortices.py divides by the thickness of the film
            raise ValueError(f'{self.label}: vortices and persistent currents do not work with filled volumes: their flow '
                             'inside the volumes is not modelled')

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Static thickness (again only after invalidate); a time stepper takes over in a time-dependent run."""
        self._require_built()
        if self.time_stepper is not None:
            self.time_stepper.step(self, 0.0 if t is None else float(t), dt)
            self._calls += 1
            if self._calls & (self._calls - 1) == 0:           # 1, 2, 4, ...: a heat physics solves later, or warms
                self._warn_apart()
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
        speed = np.sqrt(self.static_space.integral(self.sound_speed() ** 2) / areas.sum())
        values = {'film_area': float(areas.sum()), 'film_volume': float(profile.volume.sum()),
                  'mean_thickness': thickness, 'min_thickness': profile.minimum, 'max_thickness': profile.maximum,
                  'third_sound_speed': float(speed)}
        shifts = ('helium_optical_shift', 'helium_wavelength_shift')
        if self.holds_volumes:
            values.update(bulk_volume=self.bulk_volume, mouth_slope=float(self.mouth_slopes.max(initial=0.0)))
            if self.corner_turn is not None:
                values['helium_in_corners'] = self.corner_volume
            shifts = ('filling_optical_shift', *shifts)
            if self.holes is not None:
                values.update(self.holes.scalars())
        table = next((coupling.table for coupling in self.optomechanical_couplings if coupling.table is not None), None)
        if table is not None:
            values.update({name: table[name] for name in shifts})
        values.update(self.helium_amounts)
        if self.vortex_traps is not None:
            values['trap_depth'] = self.vortex_traps.deepest
        if self.vortex_count is not None:
            values.update(self.vortex_count.scalars())
        if self.time_stepper is not None:
            values.update(self.time_stepper.scalars(self))
        if self.light_drive is not None:
            values.update(self.light_drive.scalars())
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
        """Coated part of the grid: bool per element (cell), full grid; alpha [m^5/s^2]: typed (a number or one per
        element, full grid), else the material's."""
        self._check_open(name)
        self._regions.append((name, self._window_values(mask).astype(bool), self._alpha_values(alpha)))

    def _alpha_values(self, alpha):
        """A typed coefficient on the elements of a region's mask: None and a number unchanged."""
        return self._window_values(alpha).astype(np.float64) if np.ndim(alpha) else alpha

    def add_filled(self, name, mask) -> None:
        """Objects full of helium: bool per element, full grid."""
        self._check_open(name)
        if not self.holds_volumes:
            raise ValueError(f"{self.label}: '{name}': a flat film has no volume that helium could fill; use the 3D or the "
                             'axisymmetric film')
        self._filled.append((name, self._window_values(mask).astype(bool)))

    def add_corner_helium(self, name, smallest_turn=FACET_TURN) -> None:
        """Helium in the inner corners where two coated faces turn by smallest_turn [deg] or more (corners.py)."""
        self._check_open(name)
        if self.corner_turn is not None:
            raise ValueError(f"{self.label}: '{name}': the helium in corners is there already; keep one such feature")
        if not (math.isfinite(smallest_turn) and 0.0 < smallest_turn < 180.0):
            raise ValueError(f"{self.label}: '{name}' needs a smallest turn between 0 and 180 degrees, "
                             f"got {smallest_turn!r}")
        self.corner_turn = float(smallest_turn)

    def refuse_corners(self) -> None:
        """ValueError with what does not know the helium in corners (corners.py)."""
        if self.corner_turn is None:
            return
        reasons = ((not self.helium.surface_tension > 0.0, 'without surface tension nothing rounds the helium in a '
                                                           'corner'),
                   (self.time_stepper is not None, 'a time-dependent run knows the thin film only'),
                   ((self._background is not None or self.vortices is not None)
                    and (self.static_space.kind != 'outline' or self.solid_name is not None),
                    'the steady flow of vortices and currents along corners is known on outlines (axisymmetric film) '
                    'with the solid at rest only'))
        for found, text in reasons:
            if found:
                raise ValueError(f'{self.label}: helium in inner corners (corner_helium) does not work here: {text}')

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
        self._law = self._edge_force = self._profile = self._film = self._driven = None
        self.eigen_solve = self.response = self.selected_resonance = None
        if self.time_stepper is None:          # a run in time goes on from the state it shows
            self.shown = None

    @property
    def runtime_notes(self) -> list:
        """What the log should say about the waves shown now, nothing before some are solved."""
        if self.film_heat is None or self.eigen_solve is None and self.response is None:
            return []
        return [text for level, text in self.film_heat.rest_messages(self) if level == 'info']

    def _warn_apart(self) -> None:
        for name, text in apart_solids(self):
            self.warn_once(('solid apart', name), text)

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

    @property
    def filled_mask(self) -> np.ndarray:
        """Bool per grid element: full of helium."""
        mask = np.zeros(self.n_grid_elements, dtype=bool) if self.holes is None else self.holes.full_mask()
        for _, region in self._filled:
            mask |= region
        return mask

    def _filled_elements(self, window, solids):
        """filled_mask inside the window (bool per element), None without a filled volume; ValueError where a feature selects
        nothing or a solid. solids: masks of the solids without film."""
        if not self._filled and (self.holes is None or not self.holes.full.any()):
            return None
        for name, region in self._filled:
            inside = region & window
            if not inside.any():
                raise ValueError(f"{self.label}: '{name}' selects no mesh element inside the drawing")
            solid = inside & np.logical_or.reduce([self.region_mask, *solids])
            if solid.any():
                raise ValueError(f"{self.label}: {int(solid.sum())} of the {int(inside.sum())} mesh elements '{name}' fills "
                                 'with helium are solid (coated, uncoated or of a solid material): draw the helium as its own '
                                 'object with the material vacuum or helium_4, listed after the solid')
        return self.filled_mask & window

    def _bulk_potential(self, elements):
        """volume.BulkPotential of the waves' azimuthal order on the filled elements (bool)."""
        raise NotImplementedError

    @property
    def film_elements(self):
        """Index of the film elements without the free surfaces of filled volumes: a bool mask, or all of them."""
        free = self.static_space.free_surface
        return ~free if free.any() else slice(None)

    def elements_in(self, mask) -> np.ndarray:
        """Bool (m,) film elements on the masked grid elements (an outline: on the masked solids; the free surface of a
        filled volume: on its objects)."""
        return self._window_values(mask).astype(bool)[self.static_space.parent_elements]

    # ---- film law ----
    @property
    def law(self):
        """The substrate under every film element (alpha (m, 1); on free surfaces of filled volumes a stand-in, their law is 0):
        laws.VanDerWaals, or laws.SurfaceLaw with bent walls or filled volumes."""
        if self._law is None:
            self._require_built()
            parents = self.static_space.parent_elements
            local = self._window_values(getattr(self.domain.materials, ALPHA_ARRAY)).astype(np.float64)[parents]
            for _, mask, alpha in self._regions:
                if alpha is not None:
                    chosen = parents[mask[parents]]
                    local[mask[parents]] = alpha[chosen] if np.ndim(alpha) else alpha
            if self.solid_face is not None:    # drawn beside its solid, without a material of its own
                local = np.where(local == 0.0, self.solid_face.below(self._window_values(
                    getattr(self.domain.materials, ALPHA_ARRAY)).astype(np.float64)), local)
            free = self.static_space.free_surface
            local[free] = local[~free].min() if not free.all() else 1.0
            if not (np.isfinite(local).all() and (local > 0.0).all()):
                bare = [name for name, mask, _ in self._regions
                        if (mask[parents] & ~(local > 0.0)).any()]
                raise ValueError(f"{self.label}: the film of {', '.join(repr(name) for name in bare)} lies on an object "
                                 'whose material has no van der Waals coefficient. Type alpha_vdw [m^5/s^2] in the film '
                                 'feature or the material (the library has it for silica, silicon and calcium fluoride)')
            self._law = SurfaceLaw.on_space(self.static_space, VanDerWaals(local[:, None], self.retardation_length),
                                            self.helium.surface_tension, self.helium.density,
                                            curvature=self.wall_curvature)
        return self._law

    @property
    def edge_force(self):
        """convex_edges.EdgeForce of the film at convex edges, None without one."""
        if self._edge_force is None and self.convex is not None and self.wall_curvature:
            self._edge_force = edge_force(self.static_space, self.convex, self.law, self._corner_tension)
        return self._edge_force

    def edges_at_rest(self):
        """convex_edges.EdgesAtRest of the film at rest, None without a convex edge."""
        profile, edges = self.profile, self.edge_force         # in this order: a solve may exchange the film space
        return None if edges is None else edges.at_rest(profile.thickness, profile.chemical_potential,
                                                        self._rest_potential, self.helium.density)

    # ---- static thickness ----
    def static_potential(self, space) -> np.ndarray:
        """(m, q) V [m^2/s^2] of the static equation: gravity, the registered potentials, and on the free surface of a filled
        volume in a bent face the capillary pressure of that bend (the law is 0 there)."""
        potential = np.zeros((space.n_elements, space.n_points))
        if self.wall_curvature and space.free_surface.any():
            bend = -self.helium.surface_tension / self.helium.density * space.curvatures.sum(axis=-1)
            potential = potential + np.where(space.free_surface[:, None], bend, 0.0)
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
        """(n_components,) coated area [m^2] of each film part, without the mouths of filled volumes."""
        space = self.static_space
        return space.component_sums(space.load(1.0 if self.filled is None else (~space.free_surface).astype(np.float64)))

    @property
    def bulk_volume(self) -> float:
        """[m^3] of helium inside filled volumes, up to the plane of their mouths."""
        return 0.0 if self.filled is None else self.filled.volume

    @property
    def profile(self):
        """StaticProfile, solved on first use."""
        if self._profile is None:
            self._solve_static()
        return self._profile

    def _held_amount(self, potential) -> dict:
        """solve_static_profile's chemical_potential or volume (and the potential it goes with) for the filling."""
        kind, value = self.filling.kind, self.filling.value
        self.helium_amounts = {}
        if kind == MEAN_THICKNESS:             # each part keeps its own helium
            return {'potential': potential, 'volume': value * self.part_areas}
        if kind == VOLUME:                     # the parts share it through the vapour
            if not value > self.bulk_volume:             # with corner_helium rest_state takes their share off
                raise ValueError(f'{self.label}: the filled volumes alone hold {self.bulk_volume:.4g} m^3, all the helium is '
                                 f'{value:.4g} m^3: nothing is left for the film. Give more helium or fill fewer holes')
            return {'potential': potential, 'volume': value - self.bulk_volume}
        if kind == PRESSURE_RATIO:
            deficit = float(pressure_deficit(value, self.cell_temperature))
            return {'potential': potential, 'chemical_potential': -deficit}
        if kind == GAS_PRESSURE:
            deficit = gas_deficit(value, self.cell_temperature)
            self.helium_amounts = {'helium_chemical_potential': -deficit, 'gas_pressure': value}
            return {'potential': potential, 'chemical_potential': -deficit}
        if kind == HELIUM_DOSE:
            return self._dosed_amount(potential)
        if not self.gravity:
            raise ValueError(f'{self.label}: a film fed from a reservoir needs gravity > 0 (its thickness follows from '
                             'the height above the level)')
        lowest = value + float(np.min(self._height(self.static_space.points)))
        if not lowest > 0.0:
            raise ValueError(f'{self.label}: part of the film lies {-lowest:.3g} m below the level of the reservoir; '
                             'raise reservoir_height (the height of the coordinate origin above the level)')
        return {'potential': potential + self.gravity * value, 'chemical_potential': 0.0}

    def _dosed_amount(self, potential) -> dict:
        """_held_amount of a dose of gas shared with the cell (helium_cell): the drawn film is a test body at its mu."""
        dose, helium = self.filling.dose, self.helium
        alpha = self.law.alpha[self.film_elements, 0]
        single = float(np.ptp(alpha)) <= 1e-6 * float(alpha.max())
        try:
            state = dose_state(dose, self.filling.value, float(alpha[0]) if single else None, self.retardation_length,
                               density=helium.density, temperature=self.cell_temperature, gravity=self.gravity)
        except ValueError as error:
            raise ValueError(f'{self.label}: {error}') from error
        if not single and dose.area_from == MEASURED_POINT:
            self.warn_once('measured point', 'the drawn film lies on solids with different van der Waals coefficients: '
                                             'measured_thickness is read as that of a film on a solid with cell_alpha')
        above = dose.sample_height - state.level
        lowest = above + float(np.min(self._height(self.static_space.points)))
        if not lowest > 0.0:
            raise ValueError(f'{self.label}: part of the drawn film lies {-lowest:.3g} m below the liquid level or the '
                             'bottom of the cell; raise sample_height (the height of the coordinate origin above the '
                             'bottom)')
        self.helium_amounts = state.scalars()
        return {'potential': potential + self.gravity * above, 'chemical_potential': state.chemical_potential}

    def _check_dose(self, profile) -> None:
        """A warning where the drawn helium is no small part of a dose, which leaves it out (a line has no mass)."""
        if self.filling.kind != HELIUM_DOSE or self.static_space.kind == 'line':
            return
        volume = float(profile.volume.sum()) + self.bulk_volume + self.corner_volume
        drawn = self.helium.density * self.mirror_factor * volume
        given = self.filling.dose.mass(self.filling.value)
        if drawn > LARGE_SHARE * given:
            where = 'film and filled volumes' if self.corner_turn is None else 'film, filled volumes and corners'
            self.warn_once('dose', f'the drawn {where} hold {drawn:.3g} kg, '
                                   f'{100.0 * drawn / given:.2g} % of the helium given ({given:.3g} kg): helium_dose takes '
                                   'the drawing as small beside the walls of the cell. Use the filling volume for a sealed '
                                   'cell that is drawn completely')

    # ---- helium in inner corners ----
    @property
    def _corner_tension(self) -> float:
        return self.helium.surface_tension / self.helium.density

    def corner_helium(self):
        """corners.CornerHelium of the film at rest; None without the feature corner_helium or an inner corner."""
        if self.corner_turn is None or self.corners is None:
            return None
        profile, kept = self.profile, self._corner_state
        if kept is None or kept[0] is not profile or kept[1] is not self.corners:
            held = self._fillets(profile.chemical_potential, self._rest_potential)
            if held is None:
                raise ValueError(f'{self.label}: at an inner corner the film is not below saturation: the helium there '
                                 'has no rounded surface of its own. Take less helium')
            if not ((held.fillet.area > 0.0).all() and (held.fillet.compliance > 0.0).all()):
                raise ValueError(f'{self.label}: the film is as thick as the helium in an inner corner is round, '
                                 'or the radius of that corner line smaller than the rounding: such a corner is not '
                                 'known (leave corner_helium out, or change the amount of helium)')
            self._corner_state = kept = profile, self.corners, held
        return kept[2]

    def _fillets(self, chemical_potential, potential):
        """corners.CornerHelium at mu_0 (parts,) and V (m, q), None where it is not below saturation. Light acts where
        the arcs lie, taken as they are without it at that mu_0 (corners.py "Light")."""
        given = self.static_space, self.law, chemical_potential
        loads = [load for load in self.optical_loads if load.values is not None]
        if not loads:
            return self.corners.at_rest(*given, potential, self._corner_tension)
        dark = potential - sum(load.potential(self, self.static_space) for load in loads)
        held = self.corners.at_rest(*given, dark, self._corner_tension)
        return None if held is None else self.corners.at_rest(
            *given, dark, self._corner_tension, pushed=sum(load.corner_potential(self, held) for load in loads))

    @property
    def corner_volume(self) -> float:
        """[m^3] of helium in inner corners beyond the film, drawn part (0 without corner_helium)."""
        held = self.corner_helium()
        return 0.0 if held is None else float(held.volumes.sum())

    def _check_corners(self, profile) -> None:
        if self.corners is None:
            return
        held, text = self.corner_helium(), ''
        if held is not None:
            text = check_feet(self.corners, held, self.helium, self.label)
        elif self.corner_turn is None:
            text = missed_text(self.static_space, self.law, self.corners, self.helium, profile, self._rest_potential)
        if text:
            self.warn_once('corners', text)

    def _corner_speed_text(self, omega, change, phi, total) -> str:
        """check_speed for a wave with the peak energies `total` (surface + flow) [J]."""
        held = self.corner_helium()
        if held is None:
            return ''
        energies = held.energies(change, phi, self.helium.density, self.helium.density * self.bulk_fraction,
                                 self.azimuthal_order)
        return check_speed(self.corners, held, self.helium, omega, energies, total, self.label)

    def _corner_heat_text(self, heat, omega, wave, loss_rate=None) -> tuple:
        """thermal.corner_heat_text for a FilmMode, or (loss_rate None) a DrivenResponse, with a film temperature."""
        from .thermal import TEMPERATURE, corner_heat_text
        held = self.corner_helium()
        if held is None or heat is None or TEMPERATURE not in wave.extra:
            return 0.0, ''
        fields = [wave.eta, wave.phi_amplitude, wave.extra[TEMPERATURE]]
        if 'solid' in wave.extra:
            fields.append((wave.extra['solid'], wave.extra['solid_rate']))
        energy, driven = sum(heat.energy(*fields, corner=wave.extra['corner'])), loss_rate is None
        if driven:
            lost = sum(heat.losses(*fields, beneath=heat.beneath(wave.extra)).values())
            loss_rate = lost / (2.0 * energy) if energy > 0.0 else 0.0
        return corner_heat_text(heat, held, self.law.restoring(heat.film.thickness), omega, wave.extra['corner'],
                                energy, loss_rate, driven)

    def corner_share(self, mode) -> float:
        """Energy of the helium in corners / total of a modes.FilmMode."""
        held = self.corner_helium()
        if held is None:
            return 0.0
        energies = held.energies(mode.extra['corner'], mode.phi_amplitude, self.helium.density,
                                 self.helium.density * self.bulk_fraction, self.azimuthal_order)
        return float(energies.sum()) / (mode.surface_energy + mode.kinetic_energy)

    def _solve_static(self) -> None:
        self._require_built()
        self.refuse_corners()
        if self.holes is None:
            profile, slopes, potential = self.rest_state(start=self._last_thickness)
        else:                                  # from the rule of the holes alone: a sweep gives the same in any order
            profile, slopes, potential = self.holes.settle(self)
        self.mouth_slopes, self._rest_potential = slopes, potential
        self._profile, self._last_thickness = profile, profile.thickness
        self._film = None
        self.state_revision += 1
        try:
            self._static_checks(profile)
        except ValueError:                     # refused: no later read may take it for the film at rest
            self._profile = None
            raise
        self._publish()

    def rest_state(self, start=None, warn=True) -> tuple:
        """(StaticProfile, slopes of the free surfaces, V (m, q)) of the present film space. VolumeEmpties and WallFills; an
        error of the iteration carries its iterate (solve_static_profile) and V as `potential`. warn: of steep menisci."""
        space, places = self.static_space, []
        amount = self._held_amount(self.static_potential(space))
        if 'chemical_potential' in amount:     # known before the solve, which finds no meniscus that steep
            self._check_menisci(self._mouth_slopes(np.full(space.n_components, amount['chemical_potential']),
                                                   amount['potential']), warn)

        def wall_name(element):
            places.append(element)
            parent = space.parent_elements[element]
            return 'the film ' + ', '.join(f"'{name}'" for name, mask, _ in self._regions if mask[parent])

        def solve(start, **amount):
            return solve_static_profile(space, self.law, self.helium.density, self.helium.surface_tension,
                                        start=start, solver=self.linear_solver, name=self.label,
                                        wall_name=wall_name, edges=self.edge_force, **amount)
        try:
            if self.filling.kind == VOLUME and self.corner_turn is not None and self.corners is not None:
                profile = volume_with_corners(
                    self.corners, space, self.law, self._corner_tension, amount['volume'], amount['potential'],
                    lambda volume, start: solve(start, potential=amount['potential'], volume=volume), self._fillets)
            else:
                profile = solve(start, **amount)
        except WallFills as error:
            raise _passed_on(WallFills(str(error) + self._filling_text(places)), error, amount['potential']) from error
        except NoFiniteFilm as error:
            raise NoFiniteFilm(f'{error}{self.heat_to_blame(error, amount)}') from error
        except RuntimeError as error:
            hot = self.heat_to_blame(error, amount)
            if hot:
                raise _passed_on(RuntimeError(f'{error}{hot}'), error, amount['potential']) from error
            steep = ('' if self.filled is None else ', and so does a filled volume whose liquid surface is about to retreat '
                                                    'into it (too little helium)')
            raise _passed_on(RuntimeError(
                f'{error}. A potential or substrate that changes steeply within an element does this{steep}: '
                "refine the mesh there, or set discretization 'linear'"), error, amount['potential']) from error
        slopes = self._mouth_slopes(profile.chemical_potential, amount['potential'])
        self._check_menisci(slopes, warn)
        self.n_solves += 1
        self.counters['static_solves'] += 1
        self.counters['newton_iterations'] += profile.iterations
        return profile, slopes, amount['potential']

    def heat_to_blame(self, error, amount) -> str:
        """FilmHeatModel.blame for a film at rest that was not found."""
        return '' if self.film_heat is None else self.film_heat.blame(self, error, amount)

    # ---- holes that fill and empty ----
    def flat_film(self, element, chemical_potential) -> float:
        """[m] thickness on a flat face of the substrate under a film element at mu [m^2/s^2] < 0."""
        return float(VanDerWaals(float(self.law.alpha[element, 0]), self.retardation_length)
                     .equilibrium_thickness(-chemical_potential))

    def _filling_text(self, places) -> str:
        """After laws.WallFills: what to do, and the limits of a long hole with the bend of that wall."""
        text = (". To fill it: draw the helium in the hole as an object flush with the faces around it and select it in a "
                "filled_volume feature, or let holes fill by themselves (hole_filling 'automatic')")
        bend = float(self.static_space.curvatures[places[-1]].max()) if places else 0.0
        if not bend > 0.0:
            return text
        element, radius = places[-1], 1.0 / bend
        given = float(self.law.alpha[element, 0]), self.helium.surface_tension, self.helium.density
        thickness, fills = cole_saam_limit(radius, *given)
        empties = cylinder_meniscus_limit(radius, *given)[1]
        return (f'{text}. A long hole of radius {radius:.3g} m fills when the film on its wall reaches {thickness / _NM:.3g} nm '
                f'({self.flat_film(element, fills) / _NM:.3g} nm on flat faces); once full it stays full down to '
                f'{self.flat_film(element, empties) / _NM:.3g} nm on flat faces')

    def _mouth_slopes(self, chemical_potential, potential) -> np.ndarray:
        """Slope of every free surface at its rim (filling.mouth_slope); chemical_potential (n_components,), potential (m, q)
        of the static equation."""
        space = self.static_space
        if self.filled is None:
            return np.zeros(0)
        means = space.element_average(potential)
        slopes = []
        for mouth in self.filled.mouths:
            areas = space.element_areas[mouth.elements]
            pull = (chemical_potential[space.component_of_element[mouth.elements[0]]]
                    - float(areas @ means[mouth.elements]) / mouth.area)
            slopes.append(float(mouth_slope(pull, mouth.area, mouth.perimeter, self.helium.surface_tension,
                                            self.helium.density)))
        return np.array(slopes)

    def _check_menisci(self, slopes, warn=True) -> None:
        """VolumeEmpties where a filled volume empties, a warning where its free surface is steep."""
        if not slopes.size:
            return
        worst = int(np.argmax(slopes))
        slope, mouth = float(slopes[worst]), self.filled.mouths[worst]
        limit = LARGEST_SLOPE * float(meniscus_limit(mouth.area, mouth.perimeter, self.helium.surface_tension,
                                                     self.helium.density))
        thinnest = self.flat_film(mouth.rim[0], -limit) / _NM
        where = f"the filled volume of '{self.filled.names[mouth.volume]}' near {place_text(mouth.centre)}"
        if slope >= LARGEST_SLOPE:
            error = VolumeEmpties(
                f'{self.label}: {where} empties below a film of {thinnest:.3g} nm on flat faces: with this little '
                f'helium its free surface (area {mouth.area:.3g} m^2, rim {mouth.perimeter:.3g} m) would meet the '
                f'rim at a slope of {slope:.2g} and retreats into the hole. Take more helium, or leave the hole '
                'open (take its object out of the filled_volume feature)')
            error.slopes = slopes
            raise error
        if warn and slope > SMALL_SLOPE:
            self.warn_once('meniscus', f'{where}: its free surface meets the rim at a slope of {slope:.2g}, the model takes it '
                                       f'as nearly flat (error about {100.0 * slope ** 2:.0f} % at this mouth). It empties '
                                       f'below a film of {thinnest:.3g} nm on flat faces')

    def _check_two_states(self, profile) -> None:
        """A note where the other state of a hole, open or filled, is stable as well."""
        space, given = self.static_space, (self.helium.surface_tension, self.helium.density)
        if not self.helium.surface_tension > 0.0:
            return
        pull = profile.chemical_potential[space.component_of_element] - space.element_average(self._rest_potential)
        for mouth in () if self.filled is None else self.filled.mouths:
            element = mouth.rim[0]
            fills = cole_saam_limit(mouth.radius, float(self.law.alpha[element, 0]), *given)[1]
            if float(pull[mouth.elements].mean()) < fills and self.filled.goes_through(mouth):
                self.warn_once('two states', f"the filled volume of '{self.filled.names[mouth.volume]}' near "
                                             f'{place_text(mouth.centre)} could as well be open with a film on its wall: at '
                                             'this amount of helium both states are stable (a through hole fills only above '
                                             f'{self.flat_film(element, fills) / _NM:.3g} nm on flat faces). The drawing '
                                             'decides')
                break
        bends = getattr(self.law, 'bends', ())
        if not bends:
            return
        bend = np.where(space.free_surface, 0.0, space.element_average(np.max(
            [np.broadcast_to(kappa, (space.n_elements, space.n_points)) for kappa in bends], axis=0)))
        hollow = np.flatnonzero(bend > 0.0)
        if not hollow.size:
            return
        empties = cylinder_meniscus_limit(1.0 / bend[hollow], self.law.alpha[hollow, 0], *given)[1]
        full = hollow[pull[hollow] > empties]
        full = full[wall_goes_around(space, full, bend)] if full.size else full
        if full.size:
            element = int(full[np.argmax(bend[full])])
            self.warn_once('two states', f'the hollow wall of radius {1.0 / bend[element]:.3g} m near '
                                         f'{place_text(space.points[element].mean(axis=0))} carries a film, but at this '
                                         'amount of helium a hole of this size could as well be full: both states are stable, the '
                                         'drawing decides (filled_volume fills it)')

    def _wall_bends(self) -> np.ndarray:
        """(m,) largest curvature [1/m], unsigned, of the wall under each film element."""
        return np.abs(self.static_space.curvatures).max(axis=(1, 2))

    def _at_steps(self, alpha) -> np.ndarray:
        """Bool per film element: it touches one with another alpha (per film element)."""
        space = self.static_space
        dofs, count = space.element_dofs, space.element_dofs.shape[1]
        low, high = np.full(space.n_dofs, np.inf), np.full(space.n_dofs, -np.inf)
        np.minimum.at(low, dofs.ravel(), np.repeat(alpha, count))
        np.maximum.at(high, dofs.ravel(), np.repeat(alpha, count))
        return ((high - low)[dofs] > 1e-6 * alpha.max()).any(axis=1)

    def _static_checks(self, profile) -> None:
        """Run warnings about the range of the model."""
        if self.holes is None:                 # else the hole_table tells it
            self._check_two_states(profile)
        self._check_dose(profile)
        self._check_corners(profile)
        space, wall = self.static_space, ~self.static_space.free_surface
        for key, text in thickness_texts(space, wall, space.element_means(profile.thickness), self.part_areas,
                                         self._wall_bends(), self.mirror_axes, place_text):
            self.warn_once(key, text)
        layers = float(atomic_layers(profile.minimum, self.helium.density))
        if layers < MIN_ATOMIC_LAYERS:
            self.warn_once('thin', f'the film is only {layers:.2g} atomic layers thick ({profile.minimum:.3g} m) at its '
                                   'thinnest: the first layers are solid, and such a film is less superfluid than '
                                   'the bulk values used here and stops being superfluid at a lower temperature')
        if profile.maximum > 1.01 * NON_RETARDED_LIMIT and self.retardation_length is None:   # 1 %: round-off
            ratio = profile.maximum / TYPICAL_RETARDATION
            error = 1.0 - math.sqrt(1.0 + 4.0 / 3.0 * ratio) / (1.0 + ratio)     # of c3 ~ sqrt(h U''), laws.py
            self.warn_once('thick', f'the film is up to {profile.maximum:.3g} m thick and its attraction is taken as '
                                    '1 / h^3, which is exact for a few nm only: with a retardation length of '
                                    f'{TYPICAL_RETARDATION:.2g} m (silicon) third sound would be {100.0 * error:.0f} % '
                                    'slower at this thickness. Set retardation_length, with the alpha_vdw that was '
                                    'measured together with it')
        alpha = self.law.alpha[self.film_elements, 0]
        if profile.healing_length > 0.0 and np.ptp(alpha) > 1e-6 * alpha.max():
            size = float(self.element_sizes[self._at_steps(alpha)]
                         .max(initial=0.0))                    # 0: on parts that do not touch
            if size > RESOLVED_HEALING * profile.healing_length:
                self.warn_once('step', f'the substrate changes along the film: the thickness steps there over about '
                                       f'{profile.healing_length:.3g} m, elements there are up to {size:.3g} m long. '
                                       'The shape of the step is blurred (thickness and volume away from it are right); '
                                       'refine the mesh at the change to resolve it')
        if self.edge_force is not None:
            self._check_edges(profile)

    def _check_edges(self, profile) -> None:
        """A warning where the elements at convex edges are longer than the film there needs."""
        elements, healing = np.unique(self.edge_force.element), profile.healing_length
        along = across = self.element_sizes[elements]
        surface = self.static_space.kind == 'surface'
        if surface:                                            # rows of long elements beside an edge resolve the film
            across = 2.0 * self.static_space.element_areas[elements] / along
        wide, long, vortices = float(across.max()), float(along.max()), self.vortices is not None
        ridge = wide > RESOLVED_EDGE * healing
        moving = surface and vortices and self.vortices.motion is not None
        if not ridge and not (moving and long > RESOLVED_VORTEX * healing):
            return
        text = (f'surface tension thins the film to {profile.minimum:.2g} m along the convex edges, within about '
                f'{healing:.2g} m; elements there are up to ')
        if ridge:
            text += (f'{wide:.2g} m wide. The film then has a ridge beside the edge that is not real (about 10 % too '
                     'thick with elements of 1.5 times that length, 25 % with 5 times), and frequencies and splittings '
                     'are off by up to some percent. ')
            text += 'The ridge can hold vortices or turn them back. ' if vortices else ''
        else:
            text += (f'{long:.2g} m long along the edge. That is too long for moving vortices: some are held or '
                     'turned back beside the edge that really go on. ')
        size = f'{0.95 * healing:.2g} m'
        if surface:
            text += (f"Give the coated objects a mesh refinement along their edges (where 'edges', {size}; mesher "
                     'gmsh, mode nonuniform; long edges take many elements)')
        else:
            text += f'Make the elements at the edges {size} long (size_points there)'
        self.warn_once('edges', f'{text}, draw the edges rounded as real ones are, or switch wall_curvature off if the '
                                'edges do not matter')

    # ---- waves ----
    @property
    def film(self):
        """LinearFilm about the static thickness with every registered term."""
        if self._film is None:
            self._film = self.new_film()
        return self._film

    def drop_film(self) -> None:
        """Forget the linear film, not the static thickness: a contributor changed its terms."""
        if self._driven is not None:
            self._driven.release()
        self._film = self._driven = None

    def new_film(self, terms=True, even=False):
        """A fresh LinearFilm about the static thickness, with the helium in filled volumes; terms False: without the
        registered ones (no flow, no damping); even: of azimuthal order 0 on a solid at rest, whatever the waves are."""
        profile, space, helium = self.profile, self.static_space if even else self.space, self.helium
        film = film_about(space, profile.thickness, self.law, density=helium.density,
                          superfluid_density=helium.density * self._local()[1],
                          surface_tension=helium.surface_tension, name=self.label)
        edges, held = self.edges_at_rest(), self.corner_helium()
        if edges is not None:
            film.add_restoring_matrix(edges.matrix(space))
        if held is not None:
            self.refuse_corners()
            film.add_corners(held.terms(helium.density, helium.density * self.bulk_fraction,
                                        0 if even else self.azimuthal_order))
        if self.filled is not None:
            film.extend_potential(*self.filled.bulk.coupling(space, helium.density * self.bulk_fraction))
        if self.solid_name is not None and not even:
            self._add_wall_motion(film)
        contributors = self._linear_terms.values() if terms else ()
        for contributor in sorted(contributors, key=lambda entry: getattr(entry, 'runs_last', False)):
            contributor(self, film)
        return film

    def follow_solid(self, physics_name, physics=None) -> None:
        """The film lies on the vibrating solid of that mechanics physics (coupling solid_superfluid_motion); physics:
        the live {name: solver} of the simulation, read by a frequency response (of the planar family: there, with the
        place of the film on the solid)."""
        if self.solid_name is not None:
            raise ValueError(f"{self.label}: the film moves with '{self.solid_name}' already; one solid physics must hold all "
                             'bodies that vibrate under one film')
        self.solid_name, self._physics = physics_name, {} if physics is None else physics

    def _checked_solid(self, physics_by_name):
        """The solver of the solid the film follows, on the same mesh and of the same symmetry."""
        solid = physics_by_name[self.solid_name]
        if solid.system.mesh is not self.static_space.mesh:
            raise ValueError(f"{self.label}: the film and the solid '{self.solid_name}' must share one mesh")
        self._match_solid(solid)
        return solid

    def _match_solid(self, solid) -> None:
        """ValueError for a solid that does not vibrate as the film does."""
        order = int(getattr(solid, 'azimuthal_order', 0) or 0)
        if order != self.azimuthal_order or getattr(solid, 'axisymmetric', False) != getattr(self, 'axisymmetric', False):
            raise ValueError(f"{self.label}: the solid '{self.solid_name}' vibrates with another symmetry or azimuthal order "
                             f'({order}) than the waves of the film ({self.azimuthal_order})')

    def join_modes(self, physics_by_name) -> list:
        """model.solver_hooks.JointModeSolver: take the solved modes of the solid as unknowns of the next eigen
        solve."""
        if self.solid_name is None:
            return []
        from .wall_motion import solid_modes
        solid = self._checked_solid(physics_by_name)
        if solid.eigen_solve is not None and not solid.eigen_solve.resonances:
            raise ValueError(f"{self.label}: the search found no vibration of the solid '{self.solid_name}' in its "
                             'range, so there is nothing to join to the waves of the film: widen it, or disable the '
                             'coupling')
        bare = solid_modes(solid, self.solid_name)
        self.solid_physics, self.solid_modes = solid, bare if self.solid_face is None else self.solid_face.modes(bare)
        self._film = self.wall_motion = None
        self.eigen_solve = self.selected_resonance = None
        frequencies = bare.frequencies
        notes = [('info', f"{len(frequencies)} vibration modes of '{self.solid_name}' ({frequencies.min():.6g} to "
                          f'{frequencies.max():.6g} Hz) join the waves of the film')]
        if self.solid_face is not None:
            notes.append(('info', self.solid_face.text()))
        # the solid has the modes nearest its own target: all of them within `reach`, none known beyond
        centre, wanted = float(solid.target_frequency), self.target_frequency
        reach = float(np.abs(frequencies - centre).max())
        listed = solid.eigen_solve.info.get('band') or solid.eigen_solve.info.get('targets')
        if listed:                             # a search of its own range: not about the target of the solid
            searched = solid.eigen_solve.info['searched']
            if not any(low <= wanted <= high for low, high in searched):
                notes.append(('warning', f"'{self.solid_name}' was not searched for vibrations near {wanted:.6g} Hz, "
                                         'the target_frequency of the film: modes there may be missing here. Widen the '
                                         'search'))
        elif abs(wanted - centre) > max(reach, _NEAR_TARGET * wanted):
            notes.append(('warning', f"modes are wanted near {wanted:.6g} Hz, but '{self.solid_name}' was solved near "
                                     f'{centre:.6g} Hz and knows all its vibrations only from '
                                     f'{max(centre - reach, 0.0):.6g} to {centre + reach:.6g} Hz: one near the wanted '
                                     'frequency would be missing here. Bring its target_frequency closer, or '
                                     'ask for more modes'))
        free = int(solid.system.n_rigid_motions)
        if free:
            notes.append(('info', f"{free} rigid motion(s) of '{self.solid_name}' are free and left out: the body does "
                                  'not recoil when the helium sloshes on it (relative error of such waves about mass '
                                  'of helium / mass of solid). A soft support and more modes bring them in'))
        return notes

    def wall_notes(self) -> list:
        """What the results on a vibrating solid leave out, for their tables."""
        return []

    def _add_wall_motion(self, film) -> None:
        from .wall_motion import WallMotion
        if self.solid_modes is None:
            raise ValueError(f"{self.label}: the modes of the solid '{self.solid_name}' are not solved: only the eigenfrequency, "
                             'frequency_response, optomechanics and quantum_noise studies join them to the film')
        bulk = None if self.filled is None else self.filled.bulk
        if bulk is not None and self.bulk_fraction < SUPERFLUID_BULK:
            raise ValueError(f'{self.label}: {100.0 * (1.0 - self.bulk_fraction):.2g} % of the helium in filled volumes is normal: '
                             'its motion between vibrating walls is not described. Lower the temperature (below about 1 K)')
        known = self.wall_motion                       # own_frequencies builds many films on one space
        if known is None or known.space is not self.space or known.modes is not self.solid_modes or known.bulk is not bulk:
            self.wall_motion = WallMotion(self.space, self.solid_modes, bulk, self.mirror_axes)
        film.add_wall_motion(self.wall_motion.wall(film, self.gravity_vector()))

    def gravity_vector(self) -> np.ndarray:
        """(components,) g [m/s^2] against the weight along each axis of the motion of the wall."""
        return self.gravity * np.asarray(self._height(np.eye(self.space.dof_points.shape[1])))

    @property
    def bulk_fraction(self) -> float:
        """rho_s / rho of the helium in filled volumes."""
        return float(self.helium.superfluid_fraction(np.array(_BULK_THICKNESS)))

    def _local(self) -> tuple:
        """((m, q) static thickness, superfluid fraction) at the quadrature points; on the free surface of filled volumes
        _BULK_THICKNESS and the fraction of the bulk."""
        space = self.static_space
        local = space.values_at_quadrature(self.profile.thickness)
        local = np.where(space.free_surface[:, None], _BULK_THICKNESS, local)
        return local, np.broadcast_to(self.helium.superfluid_fraction(local), local.shape)

    def sound_speed(self) -> np.ndarray:
        """(m, q) speed c3 [m/s] of long waves (0 on the free surface of filled volumes)."""
        local, fraction = self._local()
        return third_sound_speed(local, self.law, fraction)

    def wavelength(self, frequency) -> np.ndarray:
        """(film elements, q) wavelength [m] of a plane wave at a frequency [Hz] > 0, surface tension included; without the
        free surface of filled volumes (film_elements)."""
        return 2.0 * math.pi / self.wavenumber(2.0 * math.pi * float(frequency))[self.film_elements]

    def wavenumber(self, omega) -> np.ndarray:
        """(m, q) k [rad/m] of an isothermal plane wave at a real omega [rad/s] >= 0 (no meaning on the free surface
        of filled volumes)."""
        local, fraction = self._local()
        return dispersion_wavenumber(omega, local, self.law, fraction, self.helium.surface_tension, self.helium.density)

    def elements_per_wavelength(self, frequency, wave=None) -> float:
        """Fewest elements (longest edge) per wavelength over the film; wave (FilmMode or FilmResponse): where it moves
        the film (QUIET_ENERGY; one with many crests around leaves the middle still)."""
        counts = self.wavelength(frequency).min(axis=1) / self.element_sizes[self.film_elements]
        return float((counts if wave is None else counts[self._moved_elements(wave)]).min())

    def _moved_elements(self, wave) -> np.ndarray:
        """Bool (film elements,): where the energy per area of a wave is not below QUIET_ENERGY of its largest."""
        space, (local, fraction) = self.space, self._local()
        slope, flow = ((np.abs(space.gradients_at_quadrature(part)) ** 2).sum(axis=-1)
                       for part in (wave.eta, wave.phi_amplitude))
        density = (self.helium.density * (np.maximum(self.law.restoring(local), 0.0)
                                          * np.abs(space.values_at_quadrature(wave.eta)) ** 2 + fraction * local * flow)
                   + self.helium.surface_tension * slope)[self.film_elements].max(axis=1)
        return density >= QUIET_ENERGY * density.max()

    def _resolution_text(self, frequency, wave=None) -> str:
        """'' when the mesh carries waves of that frequency (this one), else what is wrong."""
        count = self.elements_per_wavelength(frequency, wave)
        if count >= FEW_ELEMENTS[self.order]:
            return ''
        return (f'the mesh has only {count:.2g} elements per wavelength at {frequency:.6g} Hz '
                f'(wanted: {FEW_ELEMENTS[self.order]:g} or more with '
                f"{'quadratic' if self.order == 2 else 'linear'} elements): refine it along the film")

    def _compression_text(self, frequency) -> str:
        """'' where the helium in filled volumes is as good as incompressible at a frequency [Hz], else a warning."""
        if self.filled is None:
            return ''
        error = (2.0 * math.pi * frequency * float(self.filled.extents.max()) / FIRST_SOUND_SPEED) ** 2
        if error <= COMPRESSIBLE:
            return ''
        return (f'the helium in filled volumes is taken as incompressible: with volumes up to '
                f'{self.filled.extents.max():.3g} m long the error at {frequency:.6g} Hz is about {100.0 * error:.0f} % (first '
                'sound: pressure_acoustics)')

    def report_eigen_progress(self, progress) -> None:
        """model.solver_hooks.EigenProgressSolver: progress(fraction, text) during solve_eigenfrequencies, None: nobody
        listens."""
        self._eigen_progress = progress
        self.search_report = None

    def solve_eigenfrequencies(self, n_resonances) -> FilmResonanceSolve:
        """The n resonances nearest target_frequency (0: the lowest), nearest first; resonance 1 is shown."""
        return self._solve_waves(int(n_resonances))

    def solve_eigenfrequencies_band(self, f_lo, f_hi, n_per_slice, max_resonances) -> FilmResonanceSolve:
        """model.solver_hooks.BandEigenSolver: every resonance with f_lo <= f < f_hi [Hz], the lowest max_resonances,
        ascending (modes.solve_film_band); resonance 1 is shown."""
        if self.splitting_record is not None or self.vortex_count is not None:
            raise ValueError(f'{self.label}: {NEAREST_ONLY}')
        return self._solve_waves(int(n_per_slice), (float(f_lo), float(f_hi), int(max_resonances)))

    def _solve_waves(self, requested, band=None) -> FilmResonanceSolve:
        """The eigen solve of both searches; band: (f_lo, f_hi [Hz], most resonances), `requested` then per shift."""
        notes = []
        if self.light_heating is not None:
            notes += [text for level, text in self.light_heating.rest_state(self) if level == 'warning']
        if self.warm_solid is not None:        # searched with the solid at rest, settled below
            self.warm_solid.take_solid(self, False)
        if self.film_heat is not None:
            notes += [text for level, text in self.film_heat.rest_messages(self) if level == 'warning']
            notes += [text for _, text in apart_solids(self)]
        film = self.film
        self.search_report = None if self._eigen_progress is None else SearchReport(self._eigen_progress,
                                                                                    self.wave_searches)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            if band is None:
                found = solve_film_modes(film, self.target_frequency, requested, eigen_solver=self.eigen_solver,
                                         report=self.search_report, beyond=max(self.partner_modes, 1))
                own, left_out = found.listed_window()
                searched, least_quality = [] if own is None else [own], found.least_quality()
                found = replace(found, beyond=found.beyond[:self.partner_modes])
            else:
                found, info = solve_film_band(film, *band[:2], requested, band[2], eigen_solver=self.eigen_solver,
                                              report=self.search_report)
                notes += info['warnings']
                searched, left_out, least_quality = info['searched'], [], info['least_quality']
        notes += [str(entry.message) for entry in caught if issubclass(entry.category, RuntimeWarning)]
        if band is None and len(found.modes) < requested and not found.crowded:
            notes.append(f'only {len(found.modes)} of the {requested} wanted resonances exist on this mesh '
                         f'({found.n_unknowns} unknowns): refine it to get more')
        if found.cut_multiplet and not found.beyond:      # else vortex_splitting has the partner, or says that it has not
            notes.append('the last resonance has a partner at the same frequency that is not in the list: ask for one '
                         'more resonance')
        modes = found.modes if self.film_heat is None else self.film_heat.own_frequencies(self, found.modes)
        if self.warm_solid is not None:
            modes = self.warm_solid.settled(self, modes)
        modes = sorted(modes, key=lambda mode: (abs(mode.frequency - self.target_frequency) if band is None else
                                                mode.frequency))
        if self.wall_motion is not None:
            from .wall_motion import compression_texts
            notes += compression_texts(self, modes, FIRST_SOUND_SPEED)
        if self.corner_turn is not None and self.corners is not None:
            notes += list(dict.fromkeys(filter(None, (self._corner_speed_text(
                mode.omega.real, mode.extra['corner'], mode.phi_amplitude, mode.surface_energy + mode.kinetic_energy)
                for mode in modes))))
            if self.film_heat is not None:
                told = [self._corner_heat_text(self.film_heat.heat_of(mode), mode.omega.real, mode, mode.omega.imag)
                        for mode in modes if mode.omega.real > 0.0]
                notes += [text for _, text in sorted(entry for entry in told if entry[1])[-1:]]      # the worst wave
        highest = max((mode.frequency for mode in modes), default=0.0)
        text = self._resolution_text(highest) if highest > 0.0 else ''
        if text:
            worst = min((mode for mode in modes if mode.frequency > 0.0),
                        key=lambda mode: self.elements_per_wavelength(mode.frequency, mode))
            text = self._resolution_text(worst.frequency, worst)
        notes += [entry for entry in (text, self._compression_text(highest)) if entry]
        self.response = None
        self.eigen_solve = FilmResonanceSolve(
            self.label, tuple(FilmResonance(number, mode) for number, mode in enumerate(modes, 1)),
            {'target_frequency': self.target_frequency if band is None else math.nan, 'requested': requested,
             'n_unknowns': found.n_unknowns, 'operator_applications': found.operator_applications,
             'converged': found.converged, 'warnings': notes, 'searched': searched,
             'searched_text': searched_text(searched, least_quality, left_out),
             **({} if band is None else {'band': band[:2], 'shifts': info['shifts']})}, found.beyond)
        warm = {} if self.light_heating is None else self.light_heating.rest_numbers
        if warm:                               # the only word on it where a study makes no g0 table
            self.eigen_solve.info['at_rest'] = (f"; steady heat of {warm['steady_photons']:.4g} photons, helium of "
                                                f"{warm['film_temperature']:.6g} K")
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
                            resonance.mode.extra.get('temperature'), resonance.mode.extra.get('bulk')))

    def solve_window_resonances(self, n_resonances):
        """model.solver_hooks.ResonanceWindowSolver: the resonances of the film alone; reset_frequency_response drops
        them."""
        if self.solid_name is not None:
            raise ValueError(f"{self.label}: a film that is driven together with its solid '{self.solid_name}' gives "
                             'no resonance for the frequency window: type the frequencies')
        solve = self.solve_eigenfrequencies(n_resonances)
        return (solve, [self.mode_shape(resonance) for resonance in solve.resonances],
                [resonance.q_factor for resonance in solve.resonances])

    def mode_shape(self, resonance) -> tuple:
        """model.solver_hooks.ModeShapeSolver: the thickness change, the diagonal of the restoring matrix."""
        return (self.film.space.dof_points, np.asarray(resonance.mode.eta)[:, None],
                np.abs(self.film.restoring_matrix.diagonal()))

    def response_shape(self) -> np.ndarray:
        """model.solver_hooks.ResonanceWindowSolver: the complex thickness change of the last driven solve."""
        return np.asarray(self.response.eta)[:, None]

    def reset_frequency_response(self) -> None:
        """Forget the records of an earlier sweep; a film on a vibrating solid is driven together with it from now
        on."""
        for record in (*self.records, *self.response_tensors):
            record.reset()
        self.eigen_solve = self.selected_resonance = self.response = None
        if self.driven_wall is not None:
            self.driven_wall.release()
        self.driven_wall = self._driven_solid = None
        if self.solid_name is not None:
            self._driven_solid = self._checked_solid(self._physics)
            self._driven_solid.harmonic_coupling = None
        if self.light_drive is not None:
            self.light_drive.reset()

    def plan_frequency_response(self, frequencies, options) -> None:
        """model.solver_hooks.ReducedSweepSolver: the frequencies [Hz] to come (every one is solved and shown)."""
        if options['method'] != 'direct':
            raise ValueError(f"{self.label}: only sweep_method 'direct' solves a film")
        if self._driven_solid is not None:
            from .driven_wall import DrivenWall
            self.driven_wall = DrivenWall(self, self._driven_solid, frequencies)
            self._driven_solid.harmonic_coupling = self.driven_wall

    def publish_frequency_response(self) -> None:
        """Every solve shows its fields already."""

    def drive_sources(self, film, omega) -> tuple:
        """({equation: load}, force on the wall (n_dofs, 3) or None) of all registered drives (LinearFilm.wall: they
        push it too, key 'wall')."""
        sources = {}
        for contributor in self._drives.values():
            for equation, load in contributor(self, film, omega).items():
                sources[equation] = sources[equation] + load if equation in sources else np.asarray(load)
        return sources, sources.pop('wall', None)

    def solve_frequency_response(self, frequency) -> None:
        """Driven response at a frequency [Hz] > 0 to every registered drive, on a vibrating solid
        (plan_frequency_response) also to those of the solid and jointly with it."""
        joint = self.driven_wall
        if joint is None and self.solid_name is not None:
            raise ValueError(f'{self.label}: plan_frequency_response comes before a driven solve on a vibrating solid')
        if joint is None and not self._drives and self.light_drive is None:
            raise ValueError(f'{self.label}: nothing drives the film (add a pressure_drive or another drive feature)')
        omega = 2.0 * math.pi * float(frequency)
        for level, text in () if self.light_heating is None else self.light_heating.rest_state(self):
            if level == 'warning':
                self.warn_once(('film at rest', text), text)
        for level, text in () if self.film_heat is None else self.film_heat.rest_messages(self):
            if level == 'warning':
                self.warn_once(('film at rest', text), text)
        self._warn_apart()
        if self.film_heat is not None and self.film_heat.at_frequency(omega):      # a term that depends on omega
            self.drop_film()
        if self.warm_solid is not None:
            self.warm_solid.take_solid(self, True)
        self.response = None                   # a refused one is never shown
        if joint is not None:
            response = joint.film_response(omega)
        film = self.film
        text = self._compression_text(float(frequency)) or ('' if joint is None else self._driven_sound_text(omega))
        if text:
            self.warn_once('compressible', text)
        if joint is None:
            if self._driven is None:
                self._driven = DrivenFilm(film, self.linear_solver)
            sources = self.drive_sources(film, omega)[0]
            response = (self._driven.solve(omega, sources) if self.light_drive is None else
                        self.light_drive.respond(self, self._driven, omega, sources))
        self.counters['driven_solves'] += 1
        if self._resolution_text(frequency):
            text = self._resolution_text(frequency, response)
            if joint is None and self.elements_per_wavelength(frequency, response) < LOST_ELEMENTS:
                raise ValueError(f'{self.label}: {text}')
            if text:
                self.warn_once('resolution', text)
        if film.corners is not None:
            change, eta, phi = response.extra['corner'], response.eta, response.phi_amplitude
            flow = np.concatenate([phi, response.extra['bulk']]) if film.extended else phi
            total = 0.5 * float((np.vdot(eta, film.restoring_matrix @ eta)
                                 + np.vdot(change, film.corners.restoring @ change)
                                 + np.vdot(flow, film.potential_stiffness @ flow)).real)
            text = self._corner_speed_text(omega, change, phi, total)
            if text:
                self.warn_once('corner speed', text)
            text = '' if self.film_heat is None else self._corner_heat_text(self.film_heat.heat, omega, response)[1]
            if text:
                self.warn_once('corner heat', text)
        self.response = response
        for record in self.records:
            record.sample(self, self.response)
        for observer in self._response_observers.values():
            observer(self, self.response)
        self.show(ShownWave(self.response.eta, self.response.phi_amplitude, f'f = {float(frequency):.6g} Hz',
                            temperature=self.response.extra.get('temperature'),
                            bulk=self.response.extra.get('bulk')))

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
    @property
    def field_labels(self) -> tuple:
        """What renderer.film_field_infos wants to know of the study."""
        return self.wave_study, self.in_time, self.free_scale

    def _driven_sound_text(self, omega) -> str:
        """'' while sound crosses the film fast enough to go with a driven solid (wall_motion.compression_texts)."""
        from .wall_motion import WARN_COMPRESSION
        ratio = omega * self.profile.maximum / FIRST_SOUND_SPEED
        if ratio <= WARN_COMPRESSION:
            return ''
        text = (f'at {omega / (2.0 * math.pi):.6g} Hz the film ({self.profile.maximum:.3g} m) on the solid is not '
                f'incompressible: omega h / c1 = {ratio:.2g} (c1 = {FIRST_SOUND_SPEED:g} m/s)')
        if ratio > 1.0:
            raise ValueError(f'{self.label}: {text}. The model does not hold above 1: use a thinner film or a lower '
                             'frequency')
        return f'{text}, relative error of its mass about {ratio ** 2:.1g}'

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
        if component == 'vortex_energy':                  # 0 without a trap_table
            traps = None if self._profile is None else self.vortex_traps
            return np.zeros(self.static_space.n_dofs) if traps is None else traps.energy_map()
        if self.shown is None:
            return np.zeros(self.static_space.n_dofs)
        if component == 'vortex_signal':                  # 0 without a splitting_record or a partner of this wave
            pair = None if self.splitting_record is None else self.splitting_record.pairs.get(self.shown.resonance)
            response = None if pair is None or self.vortices is None else self.vortices.response
            return np.zeros(self.static_space.n_dofs) if response is None else response.pair_map(pair[0])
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
        if component == 'film_velocity_return':         # feeds the evaporation (0 without that coupling or its solve)
            law = self.evaporation
            return (np.zeros(self.static_space.n_elements) if law is None or law.evaporating is None else
                    np.sqrt(self.static_space.element_average((law.return_flow() ** 2).sum(axis=-1))))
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

    def grid_field(self, component) -> np.ndarray:
        """(n_grid_elements,) shown values of a component: on_grid(element_field), and in filled volumes the velocity potential
        and the speed of the helium inside (means over each element; 3D: also the velocity components)."""
        values = self.on_grid(self.element_field(component))
        shown = self.shown
        if self.filled is None or shown is None or shown.bulk is None or not component.startswith(
                ('film_potential', 'film_velocity')) or component in (
                'film_velocity_background', 'film_velocity_return'):
            return values
        bulk = self.filled.bulk
        means, gradients, squares = bulk.element_flow(1j * bulk.dof_values(self.space, shown.phi_amplitude, shown.bulk))
        axis, part = component.removeprefix('film_').rsplit('_', 1)
        axis = axis.removeprefix('velocity_')
        if component == 'film_velocity_abs':
            values[bulk.elements] = np.sqrt(squares)
        elif axis == 'potential' or axis in ('x', 'y', 'z') and bulk.solid:
            inside = means if axis == 'potential' else gradients[:, 'xyz'.index(axis)]
            values[bulk.elements] = inside.real if part == 're' else inside.imag
        return values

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
                'rest': (self.mouth_slopes, self._rest_potential), 'helium_amounts': self.helium_amounts,
                'corners': self._corner_state,
                'holes': None if self.holes is None else self.holes.solution_state(),
                'temperature': None if shown is None else shown.temperature,
                'evaporation': None if self.evaporation is None else self.evaporation.solution_state(),
                'bulk': None if shown is None else shown.bulk,
                'vortices': None if self.vortices is None else self.vortices.solution_state(),
                'time_stepper': None if self.time_stepper is None else self.time_stepper.solution_state()}

    def restore_solution(self, state) -> None:
        if state['profile'] is not None and state['profile'] is not self._profile:
            if self._driven is not None:       # the wave system belongs to the other thickness
                self._driven.release()
            self._film = self._driven = None
            if self.holes is not None:         # the film space of that state
                self.holes.restore_solution(self, state['holes'], state['profile'])
            self._profile, self._last_thickness = state['profile'], state['profile'].thickness
            self.mouth_slopes, self._rest_potential = state['rest']
            self.helium_amounts = state['helium_amounts']
            if state['corners'] is not None and state['corners'][0] is self._profile:
                # as solved: the light on them may be another one by now
                self._corner_state, self.corners = state['corners'], state['corners'][1]
        if self.evaporation is not None:
            self.evaporation.restore_solution(state['evaporation'])
        if self.vortices is not None:
            self.vortices.restore_solution(state['vortices'])
        if self.time_stepper is not None:
            self.time_stepper.restore_solution(state['time_stepper'])
        self.shown = (None if state['eta'] is None else
                      ShownWave(state['eta'], state['phi_amplitude'], state['label'], state['resonance'],
                                state['temperature'], state.get('bulk')))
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
        chemical potential, superfluid fraction; free surfaces of filled volumes only join the parts (their meniscus counts
        in the volume)."""
        if self._profile is None:
            raise ResultNotSolved(f'{self.label}: the film table needs a solve first')
        space, profile, helium = self.static_space, self._profile, self.helium
        coated, coated_dofs = self.film_elements, slice(None) if self.filled is None else space.film_dofs
        labels, count = space.component_of_element[coated], space.n_components
        local, fraction = self._local()
        areas = self.part_areas
        lowest, highest = np.full(count, np.inf), np.zeros(count)
        np.minimum.at(lowest, labels, local[coated].min(axis=1))
        np.maximum.at(highest, labels, local[coated].max(axis=1))
        np.minimum.at(lowest, space.component_of_dof[coated_dofs], profile.thickness[coated_dofs])
        np.maximum.at(highest, space.component_of_dof[coated_dofs], profile.thickness[coated_dofs])

        def mean(values):
            weighted = (space.weights * np.broadcast_to(values, local.shape))[coated].sum(axis=1)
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
