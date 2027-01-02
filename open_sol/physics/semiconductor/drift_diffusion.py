"""Host (numpy float64) drift-diffusion: Poisson + electron / hole continuity in scaled variables (u = psi / V_T, n / C_s,
p / C_s), Scharfetter-Gummel face fluxes with band / degeneracy offsets, Boltzmann or Fermi-Dirac statistics and
incomplete ionisation (carrier_models.CarrierStatistics), Newton with bias / generation continuation on a graph of
control volumes and faces (DriftDiffusionCore); DriftDiffusionSystem = the window cells of a 2D tensor mesh (3D:
drift_diffusion_3d.py, triangles: drift_diffusion_fem.py); linear solves through the sparse direct back ends
(solvers.sparse_direct)."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, EPS0, K_B
from ...core.damped_iteration import AndersonHistory
from ...core.iteration_log import IterationStream, active_log
from ...core.metric import CARTESIAN, window_metric
from ...core.model_check import STRICT
from ...solvers.cudss_factor import CUDSS_REFUSALS, CudssAccuracyError
from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS, HOST_DIRECT_REFUSALS, HostDirectAccuracyError
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from ..potential.pyroelectric import PYROELECTRIC_ARRAYS
from .bulk_traps import BULK_TRAPS
from .carrier_models import (BAND_EDGES, CAUGHEY_THOMAS, CHYNOWETH, DOPING_MOBILITY_MODELS, IMPACT_MODELS,
                             VAN_OVERSTRAETEN, CarrierModels, CarrierStatistics, band_parameters, doping_mobility,
                             impact_coefficients, ionization_rate, saturation_factor, trap_tunneling_factor,
                             trap_tunneling_field, tunneling_field_factor)
from .density_gradient import QUANTUM_FIELDS, DensityGradient
from .nonlocal_tunneling import NonlocalBandToBand, SchottkyBarriers
from .surface_states import INTERFACE_TRAPS, SURFACE_RECOMBINATION, SurfaceFeature, SurfaceStates
from .thermal_models import (REFERENCE_TEMPERATURE, check_law_values, mobility_ratio, reciprocal_log_mean,
                             scaled_band_values)

# back ends whose factor is kept per unknown count and refactorised through previous= (cuDSS plan / MUMPS / PARDISO
# analysis reuse); the others (scipy_splu, cusolver_qr) factorise afresh per Newton step
KEPT_FACTOR_BACK_ENDS = CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS
# state columns per cell (0 u, 1 n, 2 p). The unknowns of the coupled system are interleaved: index components * cell +
# component, with core.components = 3, or 3 + the quantum potentials of the density-gradient correction
COMPONENTS = 3
TRIGGER_FIELDS = ('trigger_n', 'trigger_p', 'trigger_pair')   # result fields of geiger_mode (geiger.py)
PERMITTIVITY_ARRAYS = ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz')   # per face axis (tensor meshes: the first 2 in 2D)
_SERIES_LIMIT = 1e-4              # |x| below which B(x) and B'(x) use their Taylor series
_MIN_STEP_FRACTION = 1.0 / 64.0   # continuation step (fraction of the first one) below which a continuation fails
_CARRIER_FLOOR = 1e-280           # scaled n, p floor of a Newton update (n exp(dn / n) never underflows to 0 / subnormal)
# smallest scaled neutral minority density above which the Newton system keeps its absolute carrier unknowns; below (wide
# gaps) they are solved as dn / n, dp / p: the round-off of the potential column (~1e-16) would else drown them
_RELATIVE_CARRIERS = 1e-20
_UNRESOLVED_BARRIER = 'the cells at a schottky_contact are thinner than its lowered barrier'
_LOST_CURRENT = 'the current is below the round-off of the drift and diffusion parts that cancel in a contact'
_CURRENT_ROUND_OFF = 1e-12        # of the gross current of a contact (contact_current_gross)
_SMALLEST_SCALE = 1e10            # density scale [1/m^3] of a material without doping and with hardly any carriers
_LARGEST_DENSITY_LOG = 65.0       # ln of 1.7e28 1/m^3: a barrier beyond the gap (refused) must not set the scale
_UNIFORM_LOG_RATIO = 1e-12        # |band offset| below which a face counts as one material (round-off of node means)
_THERMIONIC_MIN_STEP = 1e-6       # |theta step| [V_T] above which a thermionic_emission face is a heterointerface
# surface_mobility (Lombardi) takes the normal field of the last converged state (lagged): solve re-solves until the
# largest change of a face's mobility factor stays below the tolerance, at most this many times (then it raises)
_SURFACE_MOBILITY_TOLERANCE = 1e-7
_SURFACE_MOBILITY_RESOLVES = 40
# lagged tunnelling terms re-solved in the same loop (Anderson-mixed, depth _LAGGED_MIXING_DEPTH): the Schottky
# thermionic-field factors until max |d ln factor| and the non-local band-to-band sources until max |d s| / max |s| settle
# below these
_SCHOTTKY_FACTOR_TOLERANCE = 1e-7
_NONLOCAL_SOURCE_TOLERANCE = 1e-6
_LAGGED_MIXING_DEPTH = 3
# secant predictor of a continuation step: carriers extrapolate in ln n (clipped: no overflow / underflow); Newton from
# the prediction gets this share of the iteration limit before the step restarts from the last converged state
_PREDICTOR_MAX_LOG_CHANGE = 200.0
_PREDICTED_NEWTON_SHARE = 0.5
# chord steps: once an update is <= _CHORD_START (scaled: V_T units, relative carrier change) the next Newton steps solve
# on the last factorised Jacobian (residual + one solve: no Jacobian values, no factorisation) while each update shrinks
# to <= _CHORD_CONTRACTION of the one before; an update that grows is dropped and the Jacobian factorised again
_CHORD_START = 1e-2
_CHORD_CONTRACTION = 0.25
# block layout of a Newton system's COO values: (row side, row component, column side, column component) per block, a
# side being the face's lower site, its upper site or every site; face blocks hold one value per face, site blocks one
# per site, concatenated in layout order (_PinnedPattern expands the scalar site graph from it). A new Jacobian term is
# a block here plus its values at the same position in _coupled_system / _poisson_system, and changes the entry counts
# the estimates price (definition._COO_ENTRIES_PER_FACE / _base_csr_entries / _newton_system)
_LO, _HI, _SITE = 0, 1, 2
_POISSON_LAYOUT = ((_LO, 0, _LO, 0), (_LO, 0, _HI, 0), (_HI, 0, _HI, 0), (_HI, 0, _LO, 0), (_SITE, 0, _SITE, 0))
_COUPLED_LAYOUT = (
    # Poisson faces (rows u_lo / u_hi) and site charge terms
    (_LO, 0, _LO, 0), (_LO, 0, _HI, 0), (_HI, 0, _HI, 0), (_HI, 0, _LO, 0), (_SITE, 0, _SITE, 1), (_SITE, 0, _SITE, 2),
    # electron flux term: + on row n_lo, - on row n_hi
    (_LO, 1, _LO, 1), (_LO, 1, _HI, 1), (_LO, 1, _HI, 0), (_LO, 1, _LO, 0),
    (_HI, 1, _LO, 1), (_HI, 1, _HI, 1), (_HI, 1, _HI, 0), (_HI, 1, _LO, 0),
    # hole flux term
    (_LO, 2, _LO, 2), (_LO, 2, _HI, 2), (_LO, 2, _HI, 0), (_LO, 2, _LO, 0),
    (_HI, 2, _LO, 2), (_HI, 2, _HI, 2), (_HI, 2, _HI, 0), (_HI, 2, _LO, 0),
    # recombination of both continuity rows; the potential diagonal (explicit zero) keeps every row's diagonal
    (_SITE, 1, _SITE, 1), (_SITE, 1, _SITE, 2), (_SITE, 2, _SITE, 1), (_SITE, 2, _SITE, 2), (_SITE, 0, _SITE, 0),
)
# impact ionisation (newton_layout appends it when a face has the feature): -P / 2 on the rows n_lo, n_hi, p_lo, p_hi of
# every face, P a function of u, n and p of both sites (adds the neighbour-p / -n columns to the carrier rows)
_IMPACT_COLUMNS = ((_LO, 0), (_HI, 0), (_LO, 1), (_HI, 1), (_LO, 2), (_HI, 2))
_IMPACT_BLOCKS = tuple((side, row, column_side, column) for side, row in ((_LO, 1), (_HI, 1), (_LO, 2), (_HI, 2))
                       for column_side, column in _IMPACT_COLUMNS)
# band-to-band tunnelling: + Q_lo on rows n_lo, p_lo (of u_lo, u_hi, n_lo, p_lo), + Q_hi on n_hi, p_hi (of u_hi, u_lo,
# n_hi, p_hi)
_TUNNELING_BLOCKS = tuple((side, row, column_side, column)
                          for side, other in ((_LO, _HI), (_HI, _LO)) for row in (1, 2)
                          for column_side, column in ((side, 0), (other, 0), (side, 1), (side, 2)))
# trap-assisted tunnelling: the field of a site is the gradient of psi over its faces, so its rate depends on u of the
# neighbours; per face d Delta_lo / d(u_hi, u_lo) on rows n_lo, p_lo and d Delta_hi / d(u_hi, u_lo) on n_hi, p_hi (the
# site's own n / p derivatives join the recombination site blocks; no new pattern entry)
_TRAP_TUNNELING_BLOCKS = tuple((side, row, column_side, 0) for row in (1, 2) for side in (_LO, _HI)
                               for column_side in (_HI, _LO))
# field-assisted release from bulk traps: the same field of a site, which changes the trapped charge and both captures;
# per face d value_lo / d(u_hi, u_lo) on the rows u, n, p of the lower site and d value_hi / d(u_hi, u_lo) of the upper
_FIELD_RELEASE_BLOCKS = tuple((side, row, column_side, 0) for row in (0, 1, 2) for side in (_LO, _HI)
                              for column_side in (_HI, _LO))
# element-based field generation (triangle meshes: drift_diffusion_fem): a source of a site depends on u, n, p of every
# node of its elements; per face the neighbour columns (row lo of hi's u, n, p; row hi of lo's) of both continuity rows,
# and the own u column as a site block (the own n / p derivatives join the recombination site blocks)
_ELEMENT_FIELD_BLOCKS = tuple(block for row in (1, 2)
                              for block in ((_LO, row, _HI, 0), (_LO, row, _HI, 1), (_LO, row, _HI, 2),
                                            (_HI, row, _LO, 0), (_HI, row, _LO, 1), (_HI, row, _LO, 2),
                                            (_SITE, row, _SITE, 0)))


# iteration log streams: (task, solve label) per kind
_ITERATION_TASKS = {
    'newton': ('solving the coupled potential and carrier equations at each applied bias', 'bias step'),
    'equilibrium': ('finding the equilibrium potential (no applied voltage)', 'solve'),
}


class ContinuationFailed(Exception):
    """Newton did not converge even on the smallest continuation step (message: where it stopped)."""


def bernoulli(x):
    """B(x) = x / (exp(x) - 1), B(0) = 1 (B(-x) = B(x) + x); overflow-safe for large |x|."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < _SERIES_LIMIT
    safe = np.where(small, 1.0, x)
    with np.errstate(over='ignore'):
        value = safe / np.expm1(safe)
    return np.where(small, 1.0 - 0.5 * x + x * x / 12.0, value)


def sg_bernoulli(electron, hole):
    """((B(d_n), B(-d_n)), (B(d_p), B(-d_p))) of the SG face arguments d_n = electron, d_p = hole (the same array object:
    evaluated once); each B(-d) evaluated, never B(d) + d (cancels for d < -37)."""
    pair = (bernoulli(electron), bernoulli(-electron))
    return pair, (pair if hole is electron else (bernoulli(hole), bernoulli(-hole)))


def bernoulli_derivative(x, b):
    """dB/dx = B (1 - B - x) / x at x with b = B(x) (-1/2 + x / 6 near 0)."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < _SERIES_LIMIT
    safe = np.where(small, 1.0, x)
    return np.where(small, -0.5 + x / 6.0, b * (1.0 - b - safe) / safe)


def _face_offset(site_offset, semiconductor, lo, hi):
    """Per-face hi - lo difference of a per-site band offset where both sites are semiconductor (else 0; round-off of
    one material's node means zeroed), or None when every face has none."""
    both = semiconductor[lo] & semiconductor[hi]
    offset = np.where(both, site_offset[hi] - site_offset[lo], 0.0)
    offset[np.abs(offset) < _UNIFORM_LOG_RATIO] = 0.0
    return offset if np.any(offset) else None


def _series_conductance(c_lo, c_hi, width_lo, width_hi, length):
    """Face conductance L / (w_lo / 2 c_lo + w_hi / 2 c_hi); 0 when either coefficient is 0."""
    denominator = width_lo * c_hi + width_hi * c_lo
    return np.where(denominator > 0.0, 2.0 * c_lo * c_hi * length / np.where(denominator > 0.0, denominator, 1.0), 0.0)


class DriftDiffusionCore:
    """Newton / continuation core of a drift-diffusion problem on a graph of sites (control volumes) and faces (lo, hi):
    held sites (ohmic contacts, gates), per-solve inputs and the last converged state; solve() continues from that
    state. Subclasses give the geometry (n_cells, face_lo / face_hi, cell_area) and set_inputs (see _finish_inputs)."""

    def __init__(self, label, tolerance=1e-8, max_newton_iterations=50, max_bias_step=0.1, linear_solver=None):
        self.label = label                                   # () -> message prefix, e.g. "drift_diffusion 'semi'"
        # solvers.sparse_direct.SparseDirectSolver of every Newton step (None: a private default one)
        self.linear_solver = SparseDirectSolver() if linear_solver is None else linear_solver
        self.tolerance = float(tolerance)
        self.max_newton_iterations = int(max_newton_iterations)
        self.max_bias_step = float(max_bias_step)
        self.contact_names, self.contact_voltages = [], []
        self.gate_names, self.gate_voltages, self.gate_offsets = [], [], []
        self.iteration_physics = None   # () -> physics name of the iteration log streams (None: the label)
        self._iteration_streams = {}    # (stream kind, physics name) -> IterationStream
        self.newton_iterations = 0
        self.continuation_steps = 0
        self.cold_starts = 0
        self.rejected_predictions = 0   # continuation steps whose secant prediction did not converge
        self.chord_steps = 0            # coupled Newton iterations solved on the last factorised Jacobian
        self.host_factor_bytes = None
        # KEPT_FACTOR_BACK_ENDS (cuDSS, MUMPS, PARDISO): the last factor per unknown count (Poisson n, coupled 3 n),
        # refactorised with previous= so its plan / analysis is reused while the pattern (the pinned set) holds; memory
        # outside the cupy pool / numpy (released by release_kept_factors)
        self._kept_factors = {}
        # _PinnedPattern per (layout, unknown count) (Poisson n, coupled 3 n): CSR pattern + slot maps of a Newton system,
        # kept while the pinned set holds; each expands the scalar _SiteGraph (faces fixed at construction: built once)
        self._patterns = {}
        self._graph = None
        self._inputs_ready = False
        self._converged = None   # physical state + the applied voltages / generation it was converged for
        self._state = None       # scaled (N, 3) state of the last solve
        self.models = CarrierModels()   # statistics / ionisation / band model (set_carrier_models)
        self.doping_mobility = []   # (mask, model, electron, hole coefficients) per doping_dependent_mobility feature
        self._saturation = None     # per-carrier face data of field_dependent_mobility (_prepare_saturation)
        # field-driven generation features (mask, parameters) and their face data (_prepare_field_generation): impact
        # ionisation (mask, model, (a_n, b_n, a_p, b_p) or None per entry) and band-to-band tunnelling (mask, A, B, P)
        self.impact_features = []
        self.tunneling_features = []
        self._impact = None
        self._tunneling = None
        # trap_assisted_tunneling features (mask, m*_n / m_0, m*_p / m_0) and their site / face data
        self.trap_tunneling_features = []
        self._trap_tunneling = None
        # element-based impact ionisation / band-to-band tunnelling data of meshes without edge-based field generation
        # (drift_diffusion_fem._prepare_field_generation; its _element_field_terms evaluates them)
        self._element_field = None
        # magnetic part of the carrier fluxes (magnetic_transport.HallTransport; element meshes' set_inputs), None: none
        self._hall = None
        # surface_mobility (Lombardi) features (mask, electron (B, C, lambda, delta), hole (...)), their face data
        # (_prepare_surface_mobility) and the lagged normal field (faces, E_perp [V/m]) kept across set_inputs
        self.surface_mobility_features = []
        self._surface = None
        self._surface_field = None
        self.surface_factor_n = self.surface_factor_p = None   # per-face Lombardi factors (None without the feature)
        # thermionic_emission features (mask, Richardson A*_n, A*_p) and their faces (_prepare_thermionic)
        self.thermionic_features = []
        self._thermionic = None
        # transient step (transient.TransientIntegrator): (coefficient c [1/s], history h (N, 2) scaled) adds c S(x) + h
        # to the carrier rows of _coupled_system (S = carrier_storage: the small-signal M integrated) and c dS / dx to
        # their own-carrier diagonal; None outside a step (stationary solves, the small-signal Jacobian)
        self.time_term = None
        # circuit_drive.CircuitDrive: the voltages of its contacts / gates come from an external circuit (_ramp); None:
        # every terminal has its applied voltage
        self.circuit_drive = None
        # light_emission.LightEmission of the active region: recombination of its sites and, for a laser, the photon
        # balance as a bordered row of _newton (its photons go with the last accepted state); None: no light
        self.light = None
        self.geiger = None   # geiger.GeigerMode of a geiger_mode feature: evaluated on every solved state
        # schottky_contact: contact index -> {option: number} (set_schottky; nan: none); their held cells, the per-carrier
        # thermionic base coefficients (heterointerface faces first, then the Schottky faces from _schottky_offset), the lagged factor
        # evaluator (nonlocal_tunneling.SchottkyBarriers) and the lagged ln factors (2, faces), kept across set_inputs
        self.schottky_contacts = {}
        self.schottky_cells = None
        # ohmic_contact with velocity_n / velocity_p: contact index -> (S_n, S_p) [m/s] (set_contact_recombination) and
        # the contact_recombination.ContactRecombination of the current inputs (None: every contact ideal)
        self.contact_velocities = {}
        self.contact_recombination = None
        self._thermionic_base = None
        self._schottky = None
        self._schottky_offset = (0, 0)
        self._schottky_log = None
        # nonlocal_band_to_band_tunneling features (mask, axis, m_r / m_0, prefactor scale, max length [m]), their
        # evaluator (nonlocal_tunneling.NonlocalBandToBand) and the lagged sources (N, 2) (scaled, area-integrated pair
        # generation of the electron / hole rows), kept across set_inputs, zeroed on a cold start
        self.nonlocal_tunneling_features = []
        self._nonlocal = None
        self._lagged_sources = None
        self._mixing = {}                # lagged term name -> AndersonHistory of the current solve
        self.runtime_warnings = []       # append-only run warnings (DriftDiffusionPhysics.runtime_warnings)
        self.model_check = STRICT        # core.model_check.ModelCheck (the physics hands over its domain's)
        # temperature laws and local lattice temperature (thermal_models; carrier_models header): temperature_laws
        # scales the 300 K material values; lattice_temperature = K per cell / mesh element (None: uniform, vt q / k_B),
        # read by set_inputs, which sets site_temperature (per site, None: uniform); absolute_bands: N_c, N_v also where
        # the carrier models do without (Peltier heat). vt stays the one scaling voltage of u
        self.temperature_laws = False
        self.lattice_temperature = None
        self.site_temperature = None
        # a transient whose lattice temperature moves keeps the density scale of its start (set_inputs would take a new
        # one once n_i(T) exceeds the doping, and the scaled history would no longer fit); None: the set_inputs rule
        self.held_scale = None
        self._material_edges = None   # (E_c, E_v) / V_T per site at 300 K (thermionic_emission at a local temperature)
        self.absolute_bands = False
        self.face_slope = None   # 1 / tau_f per face (None: uniform temperature)
        # density-gradient quantum correction: its density_gradient.QuantumModel (None: off, set before set_inputs), the
        # {material array: m* / m_0 per site} set_inputs hands over, and the DensityGradient of those inputs
        self.quantum_model = None
        self.quantum_masses = {}
        self.quantum = None
        # quantum_well_layer.QuantumWellLayer: the band data of its cells and the laws of `light` there (None: no wells;
        # set before set_inputs, tensor meshes)
        self.well = None
        # stress effects (stress_effects; set before set_inputs, triangle meshes): bound charge -div P of a polarisation
        # integrated over each control volume [C/m] (None: no polarisation) and the same in the scaled Poisson rows
        self.bound_charge = None
        self._bound_density = None
        self.components = COMPONENTS   # unknowns per site of the coupled system
        # interface charge, surface recombination and interface traps (surface_states): the features, their SurfaceStates
        # at the current inputs (None without any) and the window edges that are mirror planes (no surface there); per
        # trap entry the occupation f and rate df/dt [1/s] of the last state (rate None: steady), and in a transient
        # stage trap_time = (c, h) beside time_term, df/dt = c f + h
        self.surface_features = []
        self.pyroelectric_features = []   # (mask, reference temperature [K]) of pyroelectric_polarization
        self.surfaces = None
        self.mirror_faces = frozenset()
        self.trap_occupation = self.trap_rate = None
        self.trap_time = None
        # light on the bulk traps: the factor of each surface feature's photon rates in the present equations (None:
        # dark); hold_trap_filling: traps with a given initial filling keep it and capture nothing (the start solve of a
        # transient, which goes on from there)
        self.trap_light = None
        self._trap_light_path = None   # its (start, end) along the ramp of a solve
        self.hold_trap_filling = False

    @property
    def surface_recombination_features(self) -> list:
        return [feature for feature in self.surface_features if feature.kind == SURFACE_RECOMBINATION]

    @property
    def interface_trap_features(self) -> list:
        return [feature for feature in self.surface_features if feature.kind == INTERFACE_TRAPS]

    @property
    def bulk_trap_features(self) -> list:
        return [feature for feature in self.surface_features if feature.kind == BULK_TRAPS]

    @property
    def bulk_owners(self) -> np.ndarray:
        """Whether each surface feature is a bulk_traps one (indexed by the entries' owner)."""
        return np.array([feature.kind == BULK_TRAPS for feature in self.surface_features], dtype=bool)

    def _trap_light_factors(self):
        """Light factor per surface feature (the photon rates of bulk_traps), None without lit traps."""
        if not any(feature.illuminated for feature in self.surface_features):
            return None
        return np.array([feature.light if feature.illuminated else 0.0 for feature in self.surface_features])

    def apply_trap_light(self) -> None:
        """The light factors of the features count in the equations now (a transient stage: no ramp)."""
        self.trap_light = self._trap_light_factors()

    def add_surface_feature(self, kind, name, mask, outer, values) -> SurfaceFeature:
        """Register a surface_states.SurfaceFeature (applied by the next set_inputs; its values may be replaced)."""
        feature = SurfaceFeature(kind, name, np.asarray(mask, dtype=bool), bool(outer), dict(values))
        self.surface_features.append(feature)
        return feature

    @property
    def state_trap_time(self):
        """(c, h) of the traps in the last state: (0, df/dt), None when steady."""
        return None if self.trap_rate is None else (0.0, self.trap_rate)

    def set_carrier_models(self, models) -> None:
        """carrier_models.CarrierModels of the next set_inputs (the physics settings)."""
        if not isinstance(models, CarrierModels):
            raise TypeError(f'{self.label()}: set_carrier_models needs a CarrierModels, got {type(models).__name__}')
        self.models = models
        self._inputs_ready = False

    # --- inputs -------------------------------------------------------------------

    @property
    def reference_temperature(self) -> float:
        """Temperature [K] of the scaling voltage vt: the lattice temperature unless site_temperature is set."""
        return self.vt * ELEMENTARY_CHARGE / K_B

    def _set_bands(self, site_values, semiconductor, temperature=None, edge_shift=None):
        """n_intrinsic and the band parameters per site (carrier_models.band_parameters of the site values {material
        array: float64 per site} under self.models; ValueError for a missing / invalid required array), after the
        temperature laws (thermal_models) at `temperature`, the local lattice temperature per site [K] (None: the
        uniform reference_temperature), and with the band data of the quantum wells (`well`) in their cells.
        edge_shift: (2, sites) shifts dE_c, dE_v [eV] of the band edges by strain (0 off the semiconductor); the dopant
        levels move with their band edge."""
        self.site_temperature = temperature
        self._material_edges = None
        if temperature is not None and self.thermionic_features and self.models.band_model == BAND_EDGES:
            # material steps: the T-dependent edges differ between any two cells of a graded temperature
            affinity, gap = (site_values.get(name) for name in ('electron_affinity', 'band_gap'))
            if affinity is not None and gap is not None:   # None: band_parameters raises below
                self._material_edges = (-affinity / self.vt, -(affinity + gap) / self.vt)
        if self.temperature_laws:
            check_law_values(site_values, semiconductor, self.label)
            site_values = scaled_band_values(site_values, semiconductor,
                                             self.reference_temperature if temperature is None else temperature)
        elif temperature is not None:
            raise ValueError(f'{self.label()}: a local lattice temperature needs temperature_laws (n_i, the band gap '
                             'and the mobilities would keep their 300 K values)')
        if self.well is not None:
            site_values = self.well.site_values(self, site_values, semiconductor)
        if temperature is None:
            self.bands = band_parameters(site_values, semiconductor, self.models, self.vt, self.label,
                                         absolute=self.absolute_bands)
        else:
            tau = np.where(semiconductor, temperature / self.reference_temperature, 1.0)
            self.bands = band_parameters(site_values, semiconductor, self.models, self.vt * tau, self.label,
                                         absolute=True)
            growth = 1.5 * np.log(np.where(semiconductor, temperature, REFERENCE_TEMPERATURE) / REFERENCE_TEMPERATURE)
            self.bands.update({'tau': tau, 'dos_growth_log': growth})
        if edge_shift is not None:   # theta_n = -E_c / kT, theta_p = E_v / kT, n_i^2 = N_c N_v exp(theta_n + theta_p)
            thermal = self.vt if temperature is None else self.vt * tau
            shift_n, shift_p = -edge_shift[0] / thermal, edge_shift[1] / thermal
            self.bands['band_n'] = self.bands['band_n'] + shift_n
            self.bands['band_p'] = self.bands['band_p'] + shift_p
            self.bands['n_intrinsic'] = self.bands['n_intrinsic'] * np.exp(0.5 * (shift_n + shift_p))
        self.n_intrinsic = self.bands['n_intrinsic']

    def _density_scale(self) -> float:
        """Density [1/m^3] of the scaling: the largest doping, n_i or majority density of a Schottky contact, at least
        _SMALLEST_SCALE (an undoped insulator; it only sets the size of the numbers)."""
        densities = [np.max(self.donors), np.max(self.acceptors), np.max(self.n_intrinsic), _SMALLEST_SCALE]
        for index, values in self.schottky_contacts.items():
            if self.models.band_model != BAND_EDGES:   # refused by _schottky_equilibrium
                break
            member = self.contact_cells & (self.contact_index == index) & self.semiconductor
            barrier = values['barrier'] / self.vt
            electrons = np.log(self.bands['dos_n'][member]) - barrier
            pairs = 2.0 * np.log(self.n_intrinsic[member])   # ln(n p)
            densities += [math.exp(min(float(np.max(log, initial=-math.inf)), _LARGEST_DENSITY_LOG))
                          for log in (electrons, pairs - electrons)]
        return float(max(densities))

    def _check_contact_densities(self) -> None:
        """Run warning for ohmic contacts without carriers (an undoped wide-gap material): they inject nothing."""
        empty = []
        for index, name in enumerate(self.contact_names):
            member = self.contact_cells & (self.contact_index == index)
            if index in self.schottky_contacts or not np.any(member):
                continue
            if max(np.max(self.n_equilibrium[member]), np.max(self.p_equilibrium[member])) < 1.0:   # [1/m^3]
                empty.append(name)
        text = (f"{self.label()}: ohmic_contact {', '.join(empty)} holds less than one carrier per m^3 (undoped material "
                'with a wide gap), so it takes carriers out but supplies none: for injection use a schottky_contact with '
                'the barrier of the electrode, or dope the contact layer (an electrode that supplies as many carriers as '
                'the material can carry)')
        if empty and text not in self.runtime_warnings:
            self.runtime_warnings.append(text)

    def _pyroelectric_polarization(self, materials, axes):
        """P = p (T - T_ref) (axes, cells / mesh elements) [C/m^2] of the pyroelectric features at the lattice temperature
        (without a coupled one reference_temperature everywhere; a later feature takes shared cells), None without."""
        columns = [materials.get(name) for name in PYROELECTRIC_ARRAYS[:axes]]
        if not self.pyroelectric_features or all(column is None for column in columns):
            return None
        rise = np.zeros(next(column.size for column in columns if column is not None))
        for mask, reference in self.pyroelectric_features:
            rise[mask] = (self.reference_temperature if self.lattice_temperature is None
                          else self.lattice_temperature[mask]) - reference
        polarization = np.stack([np.zeros(rise.size) if column is None else column * rise for column in columns])
        if not np.all(np.isfinite(polarization)):
            raise ValueError(f'{self.label()}: the pyroelectric polarisation p (T - T_ref) is not finite in some cell')
        return polarization

    def _checked_lattice_temperature(self, values, semiconductor):
        """The lattice temperature [K] of the cells / elements (float64), or None; ValueError unless finite and > 0 on
        the semiconductor, and with a feature that takes one uniform temperature."""
        if values is None:
            return None
        temperature = np.asarray(values, dtype=np.float64)
        selected = temperature[semiconductor]
        if not np.all(np.isfinite(selected) & (selected > 0.0)):
            raise ValueError(f'{self.label()}: the lattice temperature must be finite and > 0 K in every semiconductor '
                             'cell')
        for name, active in (('nonlocal_band_to_band_tunneling', self.nonlocal_tunneling_features),
                             ('the density-gradient correction', self.quantum_model), ('quantum_well', self.well)):
            if active:
                raise ValueError(f'{self.label()}: {name} takes one uniform temperature, no coupled lattice '
                                 'temperature')
        return np.where(semiconductor, temperature, self.reference_temperature)

    def _law_mobilities(self, values, semiconductor, temperature):
        """(mobility_n, mobility_p) [m^2/(V s)] of the cell / element material values (0 off the semiconductor), scaled
        by the power laws of temperature_laws at `temperature` (None: reference_temperature); keeps the two ratios for
        the 300 K Caughey-Thomas doping mobility (_mobility_overrides)."""
        mobilities = [np.where(semiconductor, values[name], 0.0) for name in ('mobility_n', 'mobility_p')]
        self._mobility_ratios = (None, None)
        if self.temperature_laws:
            check_law_values(values, semiconductor, self.label)
            lattice = self.reference_temperature if temperature is None else temperature
            self._mobility_ratios = tuple(mobility_ratio(lattice, values[name], semiconductor)
                                          for name in ('mobility_n_exponent', 'mobility_p_exponent'))
            mobilities = [mobility * ratio for mobility, ratio in zip(mobilities, self._mobility_ratios)]
        return mobilities

    def _finish_inputs(self):
        """Scale, carrier statistics, equilibrium and pinned unknowns, once set_inputs has written the per-site arrays
        vt, semiconductor (bool), charge_fraction (semiconductor share of the control volume), bands / n_intrinsic
        (_set_bands), donors, acceptors (0 off the semiconductor), lifetime_n / _p, radiative, auger_n / _p, generation
        (per control volume), contact_cells / contact_index, gate_cells / gate_index, and the face arrays
        poisson_conductance, carrier_n, carrier_p."""
        semiconductor = self.semiconductor
        self.donors = np.where(semiconductor, self.donors, 0.0)
        self.acceptors = np.where(semiconductor, self.acceptors, 0.0)
        self.doping = self.donors - self.acceptors
        self.scale = self._density_scale() if self.held_scale is None else self.held_scale
        self._bound_density = (None if self.bound_charge is None
                               else self.bound_charge / (ELEMENTARY_CHARGE * self.scale * self.cell_area))
        self.statistics = CarrierStatistics(self.models, self.bands, self.donors, self.acceptors, semiconductor,
                                            self.scale, self.label)
        self.surfaces = SurfaceStates(self, self.surface_features) if self.surface_features else None
        if self.surfaces is not None and self.surfaces.fixed_charge is not None:
            self._bound_density = self.surfaces.fixed_charge + (0.0 if self._bound_density is None
                                                                else self._bound_density)
        u_neutral, n_neutral, p_neutral = self.statistics.neutral()
        self.u_equilibrium = u_neutral
        self.n_equilibrium, self.p_equilibrium = n_neutral * self.scale, p_neutral * self.scale
        self._schottky_equilibrium()
        # Newton carrier error floor (scaled): min(n_i, the neutral density), so a minority carrier far below n_i is
        # converged relative to its own level, not to n_i (0 off the semiconductor)
        self.carrier_error_floor = np.stack([np.minimum(self.n_intrinsic, self.n_equilibrium),
                                             np.minimum(self.n_intrinsic, self.p_equilibrium)], axis=1) / self.scale
        smallest = float(np.min(self.carrier_error_floor[semiconductor], initial=1.0))
        if not smallest > 1e3 * _CARRIER_FLOOR:
            raise ValueError(f'{self.label()}: a minority carrier density of {smallest * self.scale:.3g} 1/m^3 beside a '
                             f'largest density of {self.scale:.3g} 1/m^3 is too small for the arithmetic (the gap is too '
                             'wide for the temperature): raise n_intrinsic (with band_model band_edges: a smaller '
                             'band_gap), which changes nothing as long as the carriers that matter come from contacts, '
                             'doping, traps or light')
        self.relative_carriers = smallest < _RELATIVE_CARRIERS
        self._check_contact_densities()
        # SG band offsets per face where the bands vary (else None): electrons drift in u + theta_n + ln N_c (+ g_n),
        # holes in u - theta_p - ln N_v (- g_p), so a flat quasi-Fermi level carries no current (carrier_models header;
        # homojunction Boltzmann: +-ln(n_i,hi / n_i,lo))
        lo, hi = self.face_lo, self.face_hi
        self.face_offset_n = _face_offset(self.statistics.offset_n, semiconductor, lo, hi)
        self.face_offset_p = _face_offset(self.statistics.offset_p, semiconductor, lo, hi)
        self.face_slope = None
        if self.site_temperature is not None:   # local temperature: d_n, d_p of the carrier_models header
            tau, both = self.statistics.tau, semiconductor[lo] & semiconductor[hi]
            self.face_slope = reciprocal_log_mean(tau[lo], tau[hi])
            shifts = [np.where(both, (shift[hi] - shift[lo]) * self.face_slope, 0.0)
                      for shift in (self.statistics.shift_n, self.statistics.shift_p)]
            self.face_offset_n = shifts[0] + (0.0 if self.face_offset_n is None else self.face_offset_n)
            self.face_offset_p = shifts[1] + (0.0 if self.face_offset_p is None else self.face_offset_p)
        # the doping / material SG coefficients before the surface mobility factor (outputs and per-unit fluxes)
        self.bulk_carrier_n, self.bulk_carrier_p = self.carrier_n, self.carrier_p
        self._prepare_surface_mobility()
        self._prepare_saturation()
        self._prepare_field_generation()
        self._prepare_trap_tunneling()
        self._prepare_thermionic()
        self._prepare_nonlocal()
        self.contact_recombination = None
        if self.contact_velocities:
            from .contact_recombination import ContactRecombination   # imports this module
            self.contact_recombination = ContactRecombination(self, self.contact_velocities)
            self.generation = self.contact_recombination.free_generation(self, self.generation)
        # block layout of the coupled Newton values (_coupled_system): the field-driven generation terms append theirs
        self.newton_layout = (_COUPLED_LAYOUT + (_IMPACT_BLOCKS if self._impact is not None else ())
                              + (_TUNNELING_BLOCKS if self._tunneling is not None else ())
                              + (_TRAP_TUNNELING_BLOCKS if self._trap_tunneling is not None else ())
                              + (_FIELD_RELEASE_BLOCKS if self._field_release() else ())
                              + (_ELEMENT_FIELD_BLOCKS if self._element_field is not None else ()))
        self.pinned = np.zeros((self.n_cells, COMPONENTS), dtype=bool)
        self.pinned[self.contact_cells, :] = True
        self.pinned[self.gate_cells, 0] = True
        self.pinned[~self.semiconductor, 1:] = True
        self.quantum, self.components, self.pinned_unknowns = None, COMPONENTS, self.pinned
        if self.quantum_model is not None:   # lambda per site beside u, n, p (held at 0 where the carriers are held)
            self.quantum = DensityGradient(self, self.quantum_model, self.quantum_masses)
            self.components = COMPONENTS + self.quantum.count
            self.newton_layout += self.quantum.layout
            held = np.repeat(~self.quantum.free[:, None], self.quantum.count, axis=1)
            self.pinned_unknowns = np.hstack([self.pinned, held])
        if self.light is not None:
            if not self.supports_light_emission:
                raise ValueError(f'{self.label()}: light_emission works on tensor meshes only')
            self.light.prepare(self)
        self._inputs_ready = True

    def _field_release(self) -> bool:
        """Whether a bulk trap has field-assisted release (_FIELD_RELEASE_BLOCKS)."""
        return self.surfaces is not None and self.surfaces.traps is not None and self.surfaces.traps.release is not None

    def _feature_volumes(self, mask, values=None):
        """Volume of the selected semiconductor (flat mask over cells / mesh elements) in every control volume, or the
        integral of `values` (per cell / element) over it."""
        selected = np.asarray(mask, dtype=bool) & self.semiconductor
        return np.where(selected, self.cell_area if values is None else self.cell_area * values, 0.0)

    def _qr_grid(self, components):
        """(nx, ny) index grid of the cusolver_qr back end (geometries on a grid override it)."""
        raise ValueError(f"{self.label()}: back_end 'cusolver_qr' needs a tensor mesh; use 'auto' or 'scipy_splu'")

    # --- solve ------------------------------------------------------------------

    def solve(self):
        """Converge the state for the current inputs (_solve_state); with lagged terms (surface_mobility first, then the
        Schottky thermionic-field factors and the non-local band-to-band sources) re-solve with the terms
        of each converged state until every term settles (_lagged_terms: its change over its tolerance < 1; RuntimeError
        after _SURFACE_MOBILITY_RESOLVES re-solves). A state outside the gain tables of `light` is refused. `geiger`
        follows the voltage ramp and evaluates the state."""
        if self.geiger is not None:
            self.geiger.start(self)
        self._solve_state()
        self._settle_lagged_terms()
        if self.relative_carriers and len(set(self.contact_voltages)) > 1:
            self._check_contact_currents()
        if self.light is not None:
            self.light.check_density(self, self._state)
        if self.geiger is not None:
            self.geiger.finish(self)

    def _check_contact_currents(self) -> None:
        """Run warning when an insulator carries less current than the round-off of a contact's drift and diffusion parts,
        which cancel almost completely where the contact holds many carriers."""
        names = [name for index, name in enumerate(self.contact_names)
                 if abs(sum(self.contact_currents(index))) < _CURRENT_ROUND_OFF * self.contact_current_gross(index)]
        if not names or any(_LOST_CURRENT in text for text in self.runtime_warnings):
            return
        others = [name for name in self.contact_names if name not in names]
        self.runtime_warnings.append(
            f"{self.label()}: {_LOST_CURRENT} (contact {', '.join(names)}): its value is numerical noise there. "
            + (f"Read it at {', '.join(others)}" if others else 'The fields and the trapped charge hold; the true current '
               'is at most of this size'))

    def _settle_lagged_terms(self) -> None:
        """The re-solves of solve() with lagged terms (nothing without any)."""
        terms = self._lagged_terms()
        if not terms:
            return
        self._mixing = {name: AndersonHistory(_LAGGED_MIXING_DEPTH) for name, _ in terms}
        worst = math.inf
        for _ in range(_SURFACE_MOBILITY_RESOLVES):
            changes = {name: update(self._state) for name, update in terms}   # every term updated
            worst = max(changes.values())
            if worst < 1.0:
                return
            self._solve_state()
        names = ', '.join(name for name, _ in terms)
        raise RuntimeError(f'{self.label()}: the lagged terms ({names}, taken from the previous state) did not settle '
                           f'within {_SURFACE_MOBILITY_RESOLVES} re-solves (largest change {worst:.3g} x its '
                           'tolerance); for tunnelling try a smaller max_bias_step or a coarser path')

    def _lagged_terms(self):
        """(name, update(state) -> change / tolerance) of the lagged terms in solve order."""
        terms = []
        if self._surface is not None:
            terms.append(('surface_mobility', lambda state: self._update_surface_mobility(state[:, 0])
                          / _SURFACE_MOBILITY_TOLERANCE))
        if self._schottky is not None and self._schottky.lagged:
            terms.append(('schottky_contact', self._update_schottky))
        if self._nonlocal is not None:
            terms.append(('nonlocal_band_to_band_tunneling', self._update_nonlocal))
        return terms

    def _mixed(self, name, current, update, scale):
        """current + the Anderson-mixed step of `update` (the term's history of this solve; plain when none)."""
        history = self._mixing.get(name)
        if history is None:
            return current + update
        return current + history.step(current, update, scale, 1.0)

    def _reset_lagged(self):
        """Cold start: the lagged tunnelling terms restart from zero sources and unit Schottky factors."""
        if self._lagged_sources is not None:
            self._lagged_sources = np.zeros_like(self._lagged_sources)
        if self._schottky_log is not None:
            self._schottky_log = np.zeros_like(self._schottky_log)
            self._apply_schottky_factor()
        self._mixing = {name: AndersonHistory(_LAGGED_MIXING_DEPTH) for name in self._mixing}

    def _solve_state(self):
        """Converge the state for the current inputs: continuation from the last converged state (applied voltages and
        generation ramped from their previous values), else (or when that fails) from equilibrium."""
        if not self._inputs_ready:
            raise RuntimeError(f'{self.label()}: set_inputs before solve')
        end_voltages = np.array(self.contact_voltages + self.gate_voltages, dtype=np.float64)
        end_generation = self.generation
        light = self._trap_light_factors()
        if self._converged is not None:
            if light is not None:   # a state kept from a run without this light was dark
                kept = self._converged.get('trap_light')
                self._trap_light_path = (np.zeros_like(light) if kept is None or kept.shape != light.shape else kept, light)
            start_state = self._scaled_state(self._converged['psi'], self._converged['n'], self._converged['p'])
            if self.light is not None:
                self.light.start(self, start_state, self._converged.get('photons'))
            try:
                state, end = self._ramp(start_state, self._converged['voltages'], self._converged['generation'],
                                        end_voltages, end_generation)
                self._finish(state, end, end_generation)
                return
            except ContinuationFailed:
                pass   # restart from equilibrium below
        self.cold_starts += 1
        if light is not None:
            self._trap_light_path = (np.zeros_like(light), light)
        if self.circuit_drive is not None:
            self.circuit_drive.forget()
        self._reset_lagged()
        # a coupled factor kept by an earlier solve (a failed continuation, a doping change) goes first: the Poisson LU
        # never sits beside it (the estimates book it as a phase before the coupled one; the coupled re-plan takes the
        # kept cuDSS ordering)
        self.release_kept_factors()
        start_voltages = np.zeros_like(end_voltages)
        try:
            state = self._equilibrium_state()
            if self.quantum is not None:
                state = self.quantum.equilibrium_state(state)
        finally:
            self.release_kept_factors(self.n_cells)   # the Poisson factor serves the cold start only
        if self.light is not None:
            self.light.start(self, state)
        try:
            state, end = self._ramp(state, start_voltages, np.zeros_like(end_generation), end_voltages,
                                    end_generation)
        except ContinuationFailed as exc:
            if self.light is not None and self._converged is not None:   # the photons of the state that is kept
                self.light.restore(self._converged.get('photons'))
            raise RuntimeError(f'{self.label()}: Newton did not converge ({exc}); try a smaller max_bias_step, a '
                               f'larger max_iterations (Newton iteration limit), a finer mesh near junctions or a smaller generation '
                               f'rate') from None
        self._finish(state, end, end_generation)

    def _ramp(self, state, start_voltages, start_generation, end_voltages, end_generation):
        """(state, terminal voltages) at the end voltages and generation: _continue, or with a circuit_drive the
        operating point the device and its circuit agree on (the end voltages of the driven terminals are ignored).
        The light on the traps ramps with them from that of the start state."""
        drive = self.circuit_drive
        if drive is None:
            return (self._continue(state, start_voltages, start_generation, end_voltages, end_generation), end_voltages)
        # the drive ramps voltages and generation only: first the light of an amplifier and on traps
        if self.light is not None or self._trap_light_path is not None:
            state = self._continue(state, start_voltages, start_generation, start_voltages, start_generation)
        state, voltages = drive.solve_operating_point(state, start_voltages, start_generation, end_voltages,
                                                      end_generation)
        drive.publish(voltages)
        return state, voltages

    def _finish(self, state, voltages, generation):
        """Keep the converged state (scaled, and physical for the next continuation)."""
        self._state = state
        self._converged = {'psi': state[:, 0] * self.vt, 'n': state[:, 1] * self.scale, 'p': state[:, 2] * self.scale,
                           'voltages': voltages.copy(), 'generation': generation.copy()}
        if self.light is not None:
            self._converged['photons'] = np.array(self.light.photons)
        if self.trap_light is not None:
            self._converged['trap_light'] = self.trap_light.copy()
        traps = None if self.surfaces is None else self.surfaces.traps
        self.trap_rate = None   # steady; a transient step sets its own afterwards
        self.trap_occupation = None
        unresolved = 0.0 if self._schottky is None else self._schottky.unresolved(self, state[:, 0])
        if unresolved and not any(_UNRESOLVED_BARRIER in text for text in self.runtime_warnings):
            self.runtime_warnings.append(f'{self.label()}: {_UNRESOLVED_BARRIER}: the cells there should be at least '
                                         f'{unresolved:.2g} m thick at this field, else the image force lowers the '
                                         'barrier less than it does in a real contact')
        if traps is not None:
            arguments = (self, *state.T, self._carrier_terms(state[:, 1], state[:, 2]))
            self.trap_occupation = traps.occupation(*arguments)
            if self.hold_trap_filling:   # they start to empty or fill from here
                self.trap_rate = traps.rate(*arguments, self.trap_occupation)

    def converged_state(self):
        """Copy of the last converged state {'psi', 'n', 'p', 'generation'} (per site, physical) + 'voltages' (contacts
        then gates) + 'photons' (per metre of the mode, travelling_light: per plane; with `light` only), or None before
        a solve."""
        return None if self._converged is None else {key: value.copy() for key, value in self._converged.items()}

    def seed_converged_state(self, converged) -> bool:
        """Continue the next solve from `converged` (a converged_state of another build on the same sites, contacts and
        gates); False, nothing kept, when a size differs."""
        sites = (self.n_cells,)
        held = (len(self.contact_names) + len(self.gate_names),)
        shapes = {'psi': sites, 'n': sites, 'p': sites, 'generation': sites, 'voltages': held}
        if not converged or any(np.shape(converged.get(key)) != shape for key, shape in shapes.items()):
            return False
        self._converged = {key: np.array(converged[key], dtype=np.float64) for key in shapes}
        if self.light is not None and 'photons' in converged:
            self._converged['photons'] = np.array(converged['photons'], dtype=np.float64)
        if 'trap_light' in converged:
            self._converged['trap_light'] = np.array(converged['trap_light'], dtype=np.float64)
        return True

    def forget_converged_state(self) -> None:
        """The next solve starts cold from equilibrium (a doping change moves the equilibrium itself, so no
        continuation of the voltages / generation reaches it)."""
        self._converged = None

    def _scaled_state(self, psi, n, p):
        """(N, 3) scaled state of physical psi [V], n, p [1/m^3]; carriers reset to equilibrium where non-positive."""
        state = np.empty((self.n_cells, COMPONENTS))
        state[:, 0] = psi / self.vt
        semiconductor = self.semiconductor
        state[:, 1] = np.where(semiconductor & (n > 0.0), n, self.n_equilibrium) / self.scale
        state[:, 2] = np.where(semiconductor & (p > 0.0), p, self.p_equilibrium) / self.scale
        state[~semiconductor, 1:] = 0.0
        return state

    def _targets(self, voltages):
        """(N, 3) values of the pinned unknowns for the applied voltages (contacts first, then gates) [V]."""
        targets = np.zeros((self.n_cells, COMPONENTS))
        n_contacts = len(self.contact_names)
        contacts = self.contact_cells
        contact_voltage = voltages[:n_contacts][self.contact_index[contacts]] if n_contacts else 0.0
        targets[contacts, 0] = self.u_equilibrium[contacts] + contact_voltage / self.vt
        targets[contacts, 1] = self.n_equilibrium[contacts] / self.scale
        targets[contacts, 2] = self.p_equilibrium[contacts] / self.scale
        gates = self.gate_cells
        if self.gate_names:
            gate_index = self.gate_index[gates]
            offsets = np.asarray(self.gate_offsets)
            targets[gates, 0] = (voltages[n_contacts:][gate_index] - offsets[gate_index]) / self.vt
        return targets

    def _iteration_stream(self, kind):
        """core.iteration_log stream of the coupled Newton solves ('newton') or the equilibrium Poisson
        ('equilibrium')."""
        physics = (self.iteration_physics or self.label)()
        stream = self._iteration_streams.get((kind, physics))
        if stream is None:
            task, solve_label = _ITERATION_TASKS[kind]
            stream = self._iteration_streams[kind, physics] = IterationStream(
                f'{physics}/{kind}', physics, task, 'Newton iteration (chord steps near convergence)',
                'largest Newton update |du| (thermal voltages) or |dn| / n (relative carrier change)',
                tolerance=self.tolerance, solve_label=solve_label)
        return stream

    def _continue(self, state, start_voltages, start_generation, end_voltages, end_generation):
        """Newton along voltages / generation (an amplifier's light, the light on traps) = start + s (end - start), s from 0 (state
        converged there) to 1; the step is at most max_bias_step in every applied voltage, halved on failure
        (ContinuationFailed below 1/64).
        From the second converged step Newton starts from the secant prediction of the last two (the bias change
        would otherwise reach the interior only through log-damped updates: ~10 iterations per V); a prediction that
        does not converge falls back to the last converged state and ends the predictions of this ramp."""
        voltage_change = float(np.max(np.abs(end_voltages - start_voltages))) if end_voltages.size else 0.0
        first_step = 1.0 if voltage_change <= self.max_bias_step else self.max_bias_step / voltage_change
        position, step = 0.0, first_step
        earlier = None   # (position, state) converged before `position`, for the secant prediction
        predict = True
        while position < 1.0:
            trial = min(1.0, position + step)
            voltages = start_voltages + trial * (end_voltages - start_voltages)
            generation = (start_generation + trial * (end_generation - start_generation)) / self.scale
            targets = self._targets(voltages)
            if self.light is not None:
                self.light.follow(trial)
            if self._trap_light_path is not None:
                dim, full = self._trap_light_path
                self.trap_light = full if trial == 1.0 else dim + trial * (full - dim)
            converged = False
            if predict and earlier is not None:
                converged, candidate = self._newton(
                    self._predicted_state(earlier, (position, state), trial), targets, generation,
                    max(1, int(_PREDICTED_NEWTON_SHARE * self.max_newton_iterations)))
                if not converged:
                    self.rejected_predictions += 1
                    predict = False
            if not converged:
                converged, candidate = self._newton(state, targets, generation)
            if converged:
                earlier = (position, state)
                position, state = trial, candidate
                if self.geiger is not None:
                    self.geiger.watch(self, state, voltages)
                self.continuation_steps += 1
                step = min(first_step, 2.0 * step)
                continue
            step *= 0.5
            if step < _MIN_STEP_FRACTION * first_step:
                raise ContinuationFailed(f'stuck at {100.0 * position:.3g} % of the ramp of the applied voltages and '
                                         f'generation (step {100.0 * step:.2g} %)')
        return state

    @staticmethod
    def _predicted_state(earlier, latest, position):
        """Scaled state at ramp `position` extrapolated from two converged (position, state) points: u linearly,
        carriers linearly in ln n / ln p where both points hold them (else the latest value), floored."""
        (earlier_position, earlier_state), (latest_position, latest_state) = earlier, latest
        ratio = (position - latest_position) / (latest_position - earlier_position)
        predicted = latest_state.copy()
        predicted[:, 0] += ratio * (latest_state[:, 0] - earlier_state[:, 0])
        carriers, earlier_carriers = latest_state[:, 1:], earlier_state[:, 1:]
        both = (carriers > 0.0) & (earlier_carriers > 0.0)
        log_change = ratio * (np.log(np.where(both, carriers, 1.0)) - np.log(np.where(both, earlier_carriers, 1.0)))
        growth = np.exp(np.clip(log_change, -_PREDICTOR_MAX_LOG_CHANGE, _PREDICTOR_MAX_LOG_CHANGE))
        predicted[:, 1:] = np.where(both, np.maximum(carriers * growth, _CARRIER_FLOOR), carriers)
        return predicted

    def _equilibrium_state(self):
        """Scaled equilibrium state at zero applied voltage (gates at -work_function_difference): nonlinear Poisson
        with the carriers and ionised dopants of Fermi level 0 (self.statistics), Newton (chord steps near convergence)
        from the charge-neutral guess."""
        voltages = np.zeros(len(self.contact_names) + len(self.gate_names))
        targets = self._targets(voltages)[:, 0]
        pinned = self.pinned[:, 0]
        u = np.where(pinned, targets, self.u_equilibrium)
        chord, last_error = None, math.inf   # _linear_solve's, of the last factorised Jacobian; its update size
        log = active_log()
        stream = self._iteration_stream('equilibrium') if log is not None else None
        # a log-damped update moves u by ln(1 + du) only: a wide gap (contacts ~100 V_T above the bulk) needs more of them
        limit = self.max_newton_iterations + int(0.5 * np.ptp(np.where(pinned, targets, self.u_equilibrium)))
        for iteration in range(1, limit + 1):
            delta, chord_step = None, chord is not None and last_error <= _CHORD_START
            if chord_step:
                residual, _ = self._poisson_system(u, jacobian=False)
                residual[pinned] = u[pinned] - targets[pinned]
                delta = self._chord_solve(chord, -residual)
                chord_step = delta is not None
            if delta is None:
                chord = None   # dropped before the next factorisation: one SuperLU factor alive at a time
                residual, values = self._poisson_system(u)
                residual[pinned] = u[pinned] - targets[pinned]
                delta, chord = self._linear_solve(values, _POISSON_LAYOUT, pinned, -residual, 1)
            finite = bool(np.all(np.isfinite(delta)))
            error = float(np.max(np.abs(np.where(pinned, 0.0, delta)))) if finite else math.inf
            if log is not None:
                log.add(stream, iteration, error)
            if chord_step:
                if error > last_error:   # the frozen Jacobian no longer contracts: drop the update, factorise again
                    chord = None
                    continue
                if error > _CHORD_CONTRACTION * last_error:
                    chord = None
            elif not finite:
                break
            u = u + np.where(pinned, delta, _log_damped(delta))
            last_error = error
            if error <= self.tolerance:
                electrons, holes, _, _ = self.statistics.equilibrium(u)
                state = np.zeros((self.n_cells, COMPONENTS))
                state[:, 0] = u
                state[:, 1] = electrons
                state[:, 2] = holes
                return state
        raise RuntimeError(f'{self.label()}: the equilibrium (nonlinear Poisson) solve did not converge in {limit} Newton '
                           'iterations')

    def _poisson_system(self, u, jacobian=True):
        """(residual, COO values in _POISSON_LAYOUT order) of the scaled equilibrium Poisson equation in u alone (n, p
        and the ionised dopants of Fermi level 0); values None without jacobian (a chord step)."""
        lo, hi = self.face_lo, self.face_hi
        g = self.poisson_conductance * self.vt / (ELEMENTARY_CHARGE * self.scale)
        flux = g * (u[lo] - u[hi])
        area = self.cell_area
        fraction = self.charge_fraction
        _, _, charge, charge_slope = self.statistics.equilibrium(u)
        residual = _face_sum(lo, hi, flux, self.n_cells) / area - fraction * charge
        if self._bound_density is not None:
            residual -= self._bound_density
        traps = None if self.surfaces is None else self.surfaces.traps
        if traps is not None:
            cells, trapped, trapped_slope = traps.equilibrium_charge(self, u)
            residual[cells] -= trapped
        if not jacobian:
            return residual, None
        diagonal = -fraction * charge_slope
        if traps is not None:
            diagonal[cells] -= trapped_slope
        g_lo, g_hi = g / area[lo], g / area[hi]
        return residual, self._layout_values(_POISSON_LAYOUT, (g_lo, -g_lo, g_hi, -g_hi, diagonal))

    def _layout_values(self, layout, blocks):
        """Concatenated COO values of `blocks` (an array or scalar per layout block: per face, or per site), written by
        slice into one buffer (no broadcast views: ~9 us each of 27 per coupled call)."""
        sizes = (self.face_lo.size, self.face_lo.size, self.n_cells)   # indexed by the row side _LO / _HI / _SITE
        values = np.empty(sum(sizes[block[0]] for block in layout))
        start = 0
        for block, block_values in zip(layout, blocks):
            stop = start + sizes[block[0]]
            values[start:stop] = block_values
            start = stop
        return values

    def _newton(self, state, targets, generation, max_iterations=None):
        """(converged, state) of _newton_iterations; without convergence the photons of `light` are again those of the
        last accepted state."""
        light = self.light
        photons = None if light is None else light.photons
        converged, state = self._newton_iterations(state, targets, generation, max_iterations)
        if light is not None and not converged:
            light.photons = photons
        return converged, state

    def _photon_border(self, state, values, chord, column, row, diagonal):
        """(light.border, chord) of the photon rows (light.photon_system: row, column b, diagonal; several unknowns: a
        column each) beside the Jacobian `values` of `state` whose factor is `chord` (None or gone: factorised again)."""
        columns = column.reshape(column.shape[0], -1)
        responses = np.empty(columns.shape, order='F')
        for index in range(columns.shape[1]):
            response = None if chord is None else self._chord_solve(chord, columns[:, index])
            if response is None:
                response, chord = self._linear_solve(values, self.newton_layout, self.pinned.ravel(),
                                                     columns[:, index], COMPONENTS, self.unknown_scale(state))
            responses[:, index] = np.ravel(response)
        return self.light.border(row, responses.reshape(column.shape), diagonal), chord

    def _newton_iterations(self, state, targets, generation, max_iterations=None):
        """(converged, state) of Newton on the coupled system from `state`: log-damped potential updates, carrier
        updates n exp(dn / n) when negative (floored); converged when max |du| and max |dn| / (n + n_i) (p likewise)
        over the free unknowns are <= tolerance (n_i: carrier_error_floor, below it for a minority carrier); a non-finite
        system or update is not converged. Chord steps (the last factor, no Jacobian) once an update is <= _CHORD_START.
        A laser's photons are one more unknown (bordered row, light_emission header; |ds| / s joins the error), light
        that travels along a 3D device several (travelling_light).
        max_iterations: None = max_newton_iterations. The quantum potentials of the density-gradient correction start at
        lambda(n) and take log-damped updates as u (|dlambda| n / (n + n_i) joins the error); the state is u, n, p."""
        laser = self.light if self.light is not None and self.light.solved else None
        border, sigma = None, 0.0
        pinned, pinned_unknowns = self.pinned, self.pinned_unknowns
        error_floor = self.carrier_error_floor
        state = state.copy()
        state[pinned] = targets[pinned]
        quantum = self.quantum
        potentials = None if quantum is None else quantum.potentials(state[:, 1], state[:, 2])
        potential_scale = None   # densities of the last factorised Jacobian (its unknown is n dlambda)
        chord, last_error = None, math.inf   # _linear_solve's, of the last factorised Jacobian; its update size
        log = active_log()
        stream = self._iteration_stream('newton') if log is not None else None
        for iteration in range(1, (self.max_newton_iterations if max_iterations is None else max_iterations) + 1):
            delta, chord_step = None, chord is not None and last_error <= _CHORD_START
            if chord_step:
                residual, _ = self._coupled_system(state, generation, jacobian=False, potentials=potentials)
                if not np.all(np.isfinite(residual)):
                    return False, state
                residual[pinned_unknowns] = 0.0
                delta = self._chord_solve(chord, -residual.ravel())
                chord_step = delta is not None
                if chord_step and laser is not None:
                    delta, sigma = border.correct(delta.ravel(), laser.photon_residual(state))
            if delta is None:
                chord = None   # dropped before the next factorisation: one SuperLU factor alive at a time
                residual, values = self._coupled_system(state, generation, potentials=potentials)
                if not (np.all(np.isfinite(residual)) and np.all(np.isfinite(values))):
                    return False, state   # never factorise NaN / inf (SuperLU reports it as singular)
                residual[pinned_unknowns] = 0.0
                delta, chord = self._linear_solve(values, self.newton_layout, pinned_unknowns.ravel(),
                                                  -residual.ravel(), self.components, self.unknown_scale(state))
                if quantum is not None:
                    potential_scale = quantum.densities(state)
                if laser is not None:
                    photon_residual, row, column, diagonal = laser.photon_system(state)
                    border, chord = self._photon_border(state, values, chord, column, row, diagonal)
                    delta, sigma = border.correct(np.asarray(delta).ravel(), photon_residual)
            self.newton_iterations += 1
            self.chord_steps += int(chord_step)
            delta = delta.reshape(self.n_cells, self.components)
            if not (np.all(np.isfinite(delta)) and np.all(np.isfinite(sigma))):
                if chord_step:
                    chord = None
                    continue
                return False, state
            delta[pinned_unknowns] = 0.0
            carriers = state[:, 1:]
            carrier_delta = delta[:, 1:COMPONENTS]
            relative = carrier_delta / np.where(carriers > 0.0, carriers, 1.0)
            reference = carriers + error_floor
            error = max(float(np.max(np.abs(delta[:, 0]))),
                        float(np.max(np.abs(carrier_delta) / np.where(reference > 0.0, reference, 1.0))))
            if quantum is not None:
                potential_delta = delta[:, COMPONENTS:] / potential_scale
                error = max(error, quantum.update_error(potential_delta, state, error_floor))
            if laser is not None:
                error = max(error, float(np.max(np.abs(sigma))))
            if log is not None:
                log.add(stream, iteration, error)
            if chord_step:
                if error > last_error:   # the frozen Jacobian no longer contracts: drop the update, factorise again
                    chord = None
                    continue
                if error > _CHORD_CONTRACTION * last_error:
                    chord = None
            # np.where evaluates both branches: exp only sees the (selected) non-positive arguments
            carriers_updated = np.maximum(np.where(relative >= 0.0, carriers * (1.0 + relative),
                                                   carriers * np.exp(np.minimum(relative, 0.0))), _CARRIER_FLOOR)
            if not np.all(np.isfinite(carriers_updated)):
                if chord_step:
                    chord = None
                    continue
                return False, state
            state[:, 0] += _log_damped(delta[:, 0])
            state[:, 1:] = carriers_updated
            state[pinned] = targets[pinned]
            if quantum is not None:
                potentials = potentials + _log_damped(potential_delta)
            if laser is not None:
                laser.advance(sigma)
            last_error = error
            if error <= self.tolerance:
                return True, state
        return False, state

    def _coupled_system(self, state, generation, jacobian=True, potentials=None):
        """(residual (N, components), COO values in newton_layout order) of the scaled coupled system: Poisson rows
        (charge per control volume), electron / hole continuity rows (SG face terms + volume (R - G)), then the quantum
        potential rows (density_gradient; potentials (N, count): lambda of a Newton iterate, None: lambda(n), whose rows
        are then 0); pinned rows are replaced by the caller. Values None without jacobian (a chord step)."""
        u, n, p = state[:, 0], state[:, 1], state[:, 2]
        lo, hi = self.face_lo, self.face_hi
        area = self.cell_area
        fraction = self.charge_fraction
        terms = self._carrier_terms(n, p, potentials)
        g = self.poisson_conductance * self.vt / (ELEMENTARY_CHARGE * self.scale)
        flux_u = g * (u[lo] - u[hi])
        d_n, d_p = self._sg_arguments(u, terms)
        (bn_plus, bn_minus), (bp_plus, bp_minus) = sg_bernoulli(d_n, d_p)
        n_lo, n_hi, p_lo, p_hi = self._face_carriers(n, p)
        c_n, c_p, dc_n, dc_p = self._face_coefficients(u)
        shape_n = n_lo * bn_minus - n_hi * bn_plus   # flux / c
        shape_p = p_lo * bp_plus - p_hi * bp_minus
        flux_n = c_n * shape_n
        flux_p = c_p * shape_p
        # thermionic emission replaces the SG term on heterointerface faces (fluxes here, derivatives below)
        thermionic = (None if self._thermionic is None
                      else self._thermionic_override(u, n, p, d_n, d_p, flux_n, flux_p))
        if self._hall is not None:
            flux_n, flux_p = (flux + part for flux, part in zip((flux_n, flux_p),
                                                                self._hall.face_fluxes((shape_n, shape_p))))
        recombination, dr_dn, dr_dp = self._recombination(n, p, terms=terms)
        source = area * (recombination - generation)

        residual = np.empty((self.n_cells, self.components))
        residual[:, 0] = _face_sum(lo, hi, flux_u, self.n_cells) / area - fraction * self._charge(n, p, terms)
        if self._bound_density is not None:   # polarisation, interface charge: constant, no Jacobian term
            residual[:, 0] -= self._bound_density
        residual[:, 1] = _face_sum(lo, hi, flux_n, self.n_cells) + source
        residual[:, 2] = _face_sum(lo, hi, flux_p, self.n_cells) + source
        # field-driven generation (impact ionisation, band-to-band tunnelling): same source on both continuity rows
        impact = None if self._impact is None else self._impact_terms(u, flux_n, flux_p)
        tunneling = None if self._tunneling is None else self._tunneling_terms(u, n, p, terms)
        trap = None if self._trap_tunneling is None else self._trap_tunneling_terms(u, n, p, terms)
        if impact is not None or tunneling is not None or trap is not None:
            residual[:, 1:COMPONENTS] += self._site_source(impact, tunneling, trap)[:, None]
        if self._lagged_sources is not None:   # lagged non-local band-to-band tunnelling: no Jacobian term
            residual[:, 1] -= self._lagged_sources[:, 0]
            residual[:, 2] -= self._lagged_sources[:, 1]
        element = (None if self._element_field is None
                   else self._element_field_terms(u, n, p, terms, jacobian=jacobian))
        if element is not None:
            residual[:, 1:COMPONENTS] += element[0][:, None]
        traps = None if self.surfaces is None else self.surfaces.traps
        if traps is not None:   # own electron and hole captures: a transient stage fills or empties them
            trapped, captured_n, captured_p, trap_charge, trap_n, trap_p = traps.evaluate(
                self, u, n, p, terms, None if self.time_term is None else self.trap_time, slopes=jacobian)
            cells = traps.cells
            residual[cells, 0] -= trapped
            residual[cells, 1] += area[cells] * captured_n
            residual[cells, 2] += area[cells] * captured_p
        storage_slope = None
        if self.time_term is not None:   # transient step: + c S(x) + h on both continuity rows
            time_coefficient, history = self.time_term
            stored, storage_slope = self.carrier_storage(n, p, terms)
            residual[:, 1:COMPONENTS] += time_coefficient * stored + history
        if self.quantum is not None:
            residual[:, COMPONENTS:] = 0.0 if potentials is None else self.quantum.rows(n, p, potentials)
        if not jacobian:
            return residual, None

        # S_n = c_n (n_lo B(-d_n) - n_hi B(d_n)), d_n = du + offset_n + g_n,hi - g_n,lo (lam = dg / dn): dS_n / dd_n =
        # -K_n; S_p = c_p (p_lo B(d_p) - p_hi B(-d_p)), d_p = du - offset_p - (g_p,hi - g_p,lo): dS_p / dd_p = K_p; a
        # field-dependent c (a function of du alone) adds shape dc / du_hi
        k_n = c_n * (n_lo * bernoulli_derivative(-d_n, bn_minus) + n_hi * bernoulli_derivative(d_n, bn_plus))
        k_p = c_p * (p_lo * bernoulli_derivative(d_p, bp_plus) + p_hi * bernoulli_derivative(-d_p, bp_minus))
        dn_dnlo, dn_dnhi, dn_duhi = c_n * bn_minus, -c_n * bn_plus, -k_n
        dp_dplo, dp_dphi, dp_duhi = c_p * bp_plus, -c_p * bp_minus, k_p
        if self.face_slope is not None:   # local temperature: d (n tau) / dn = tau, dd / du_hi = 1 / tau_f
            tau_lo, tau_hi = self.statistics.tau[lo], self.statistics.tau[hi]
            dn_dnlo, dn_dnhi, dn_duhi = dn_dnlo * tau_lo, dn_dnhi * tau_hi, dn_duhi * self.face_slope
            dp_dplo, dp_dphi, dp_duhi = dp_dplo * tau_lo, dp_dphi * tau_hi, dp_duhi * self.face_slope
        if dc_n is not None:
            dn_duhi = dn_duhi + shape_n * dc_n
            dp_duhi = dp_duhi + shape_p * dc_p
        if terms is not None and terms.lam_n is not None:
            dn_dnlo = dn_dnlo + k_n * terms.lam_n[lo]
            dn_dnhi = dn_dnhi - k_n * terms.lam_n[hi]
            dp_dplo = dp_dplo + k_p * terms.lam_p[lo]
            dp_dphi = dp_dphi - k_p * terms.lam_p[hi]
        if thermionic is not None:   # d_n: + g_n,hi - g_n,lo; d_p: - (g_p,hi - g_p,lo) (lam = dg / d carrier)
            (faces_n, n_lower, n_upper, n_du, n_slope), (faces_p, p_lower, p_upper, p_du, p_slope) = thermionic
            dn_dnlo, dn_dnhi, dn_duhi = (np.array(values, dtype=np.float64) for values in (dn_dnlo, dn_dnhi, dn_duhi))
            dp_dplo, dp_dphi, dp_duhi = (np.array(values, dtype=np.float64) for values in (dp_dplo, dp_dphi, dp_duhi))
            dn_dnlo[faces_n], dn_dnhi[faces_n], dn_duhi[faces_n] = n_lower, n_upper, n_du
            dp_dplo[faces_p], dp_dphi[faces_p], dp_duhi[faces_p] = p_lower, p_upper, p_du
            if terms is not None and terms.lam_n is not None:
                dn_dnlo[faces_n] -= n_slope * terms.lam_n[lo[faces_n]]
                dn_dnhi[faces_n] += n_slope * terms.lam_n[hi[faces_n]]
                dp_dplo[faces_p] += p_slope * terms.lam_p[lo[faces_p]]
                dp_dphi[faces_p] -= p_slope * terms.lam_p[hi[faces_p]]
        # Poisson charge p - n + N_D+ - N_A-: d / dn = -(1 - dN_D+ / dn), d / dp = 1 - dN_A- / dp (residual -fraction x)
        charge_n, charge_p = fraction, -fraction
        if terms is not None and terms.d_donors_dn is not None:
            charge_n = fraction * (1.0 - terms.d_donors_dn)
            charge_p = -fraction * (1.0 - terms.d_acceptors_dp)
        g_lo, g_hi = g / area[lo], g / area[hi]
        volume_dr_dn, volume_dr_dp = area * dr_dn, area * dr_dp   # n row, both columns
        if trap is not None:   # the trap-assisted tunnelling excess joins the SRH site derivatives
            sites, _, trap_dn, trap_dp, _ = trap
            volume_dr_dn[sites] += trap_dn
            volume_dr_dp[sites] += trap_dp
        if element is not None:   # element-based field generation: its own-site n / p derivatives
            volume_dr_dn += element[1][1]
            volume_dr_dp += element[1][2]
        own_n, own_p = volume_dr_dn, volume_dr_dp   # the n row's n column, the p row's p column
        if storage_slope is not None:   # transient step: c dS / dx on the own-carrier diagonal
            own_n = volume_dr_dn + time_coefficient * storage_slope[:, 0]
            own_p = volume_dr_dp + time_coefficient * storage_slope[:, 1]
        cross_n, cross_p = volume_dr_dp, volume_dr_dn   # the n row's p column, the p row's n column
        if traps is not None:
            charge_n, charge_p = np.array(charge_n), np.array(charge_p)
            charge_n[cells] -= trap_charge[0]
            charge_p[cells] -= trap_charge[1]
            own_n, cross_n, cross_p, own_p = (np.array(values) for values in (own_n, cross_n, cross_p, own_p))
            for values, slope in ((own_n, trap_n[0]), (cross_n, trap_n[1]), (cross_p, trap_p[0]), (own_p, trap_p[1])):
                values[cells] += area[cells] * slope
        blocks = (   # _COUPLED_LAYOUT order
            g_lo, -g_lo, g_hi, -g_hi, charge_n, charge_p,
            dn_dnlo, dn_dnhi, dn_duhi, -dn_duhi, -dn_dnlo, -dn_dnhi, -dn_duhi, dn_duhi,
            dp_dplo, dp_dphi, dp_duhi, -dp_duhi, -dp_dplo, -dp_dphi, -dp_duhi, dp_duhi,
            own_n, cross_n, cross_p, own_p, 0.0,
        )
        if self._hall is not None:
            blocks = self._hall.add_blocks(blocks, self._unit_fluxes(u, n, p, terms))
        if impact is not None:
            blocks += self._impact_blocks(impact, flux_n, flux_p, (dn_duhi, dn_dnlo, dn_dnhi, dp_duhi, dp_dplo, dp_dphi))
        if tunneling is not None:
            blocks += self._tunneling_blocks(tunneling)
        if trap is not None:
            blocks += self._trap_tunneling_blocks(trap)
        if traps is not None and traps.release is not None:   # residual -charge, + volume x capture
            volume = area[cells]
            lower, upper = traps.face_slopes(self, u, np.stack([-trap_charge[2], volume * trap_n[2],
                                                                volume * trap_p[2]]))
            for low, high in zip(lower, upper):
                blocks += (low, -low, high, -high)
        if element is not None:   # _ELEMENT_FIELD_BLOCKS: the same values on the n and p rows
            _, own, lower, upper = element
            blocks += (*lower, *upper, own[0]) * 2
        if self.quantum is not None:
            blocks += self.quantum.blocks(n, p, k_n, k_p, area * self._equilibrium_pair_rate(n, p, terms))
        return residual, self._layout_values(self.newton_layout, blocks)

    def _impact_blocks(self, impact, flux_n, flux_p, flux_derivatives):
        """_IMPACT_BLOCKS values (per face, 0 off the impact faces): -dP/dx / 2 for the four carrier rows of a face, x
        in _IMPACT_COLUMNS order; P = length (alpha_n |S_n| + alpha_p |S_p|) with dS / dx the SG blocks."""
        faces, _, (alpha_n, alpha_p, field_slope) = impact
        length = self._impact[1]
        dn_duhi, dn_dnlo, dn_dnhi, dp_duhi, dp_dplo, dp_dphi = (values[faces] for values in flux_derivatives)
        weight_n = length * alpha_n * np.sign(flux_n[faces])   # d P / d S_n
        weight_p = length * alpha_p * np.sign(flux_p[faces])
        du_hi = field_slope + weight_n * dn_duhi + weight_p * dp_duhi   # both parts are functions of du alone
        columns = (-du_hi, du_hi, weight_n * dn_dnlo, weight_n * dn_dnhi, weight_p * dp_dplo, weight_p * dp_dphi)
        values = []
        for column in columns:
            full = np.zeros(self.face_lo.size)
            full[faces] = -0.5 * column
            values.append(full)
        return tuple(values) * 4   # rows n_lo, n_hi, p_lo, p_hi share them

    def _tunneling_blocks(self, tunneling):
        """_TUNNELING_BLOCKS values (per face, 0 off the tunnelling faces): dQ_lo / d(u_lo, u_hi, n_lo, p_lo) on rows
        n_lo, p_lo, dQ_hi / d(u_hi, u_lo, n_hi, p_hi) on rows n_hi, p_hi."""
        faces, _, _, (slope_lo, slope_hi, dn_lo, dp_lo, dn_hi, dp_hi) = tunneling
        size = self.face_lo.size

        def full(values):
            array = np.zeros(size)
            array[faces] = values
            return array

        lo_side = (full(-slope_lo), full(slope_lo), full(dn_lo), full(dp_lo))
        hi_side = (full(slope_hi), full(-slope_hi), full(dn_hi), full(dp_hi))
        return lo_side * 2 + hi_side * 2

    def _trap_tunneling_blocks(self, trap):
        """_TRAP_TUNNELING_BLOCKS values (per face, 0 off the faces touching a trap-assisted tunnelling site): d Delta_lo
        / d(u_hi, u_lo) = (c_lo, -c_lo) on rows n_lo, p_lo and d Delta_hi / d(u_hi, u_lo) = (c_hi, -c_hi) on n_hi, p_hi."""
        lower, upper = trap[4]
        return (lower, -lower, upper, -upper) * 2

    def _face_coefficients(self, u):
        """(c_n, c_p, dc_n / du_hi, dc_p / du_hi) per face: the SG coefficients carrier_n / _p, times the Caughey-Thomas
        high-field factor phi(mu0 E / v_sat) on the faces of field_dependent_mobility (E = V_T |du| / face length;
        the derivatives None without any), limited at contacts with a recombination velocity (contact_recombination)."""
        coefficients = self._mobility_coefficients(u)
        if self.contact_recombination is None:
            return coefficients
        return self.contact_recombination.limit(self, u, *coefficients)

    def _mobility_coefficients(self, u):
        """_face_coefficients without the contacts."""
        saturation = self._saturation
        if saturation is None:
            return self.carrier_n, self.carrier_p, None, None
        delta = u[self.face_hi] - u[self.face_lo]
        coefficients = []
        for base, (faces, slope, beta) in zip((self.carrier_n, self.carrier_p), saturation):
            selected = delta[faces]
            factor, factor_slope = saturation_factor(slope * np.abs(selected), beta)
            coefficient, derivative = base.copy(), np.zeros(base.size)
            coefficient[faces] = base[faces] * factor
            derivative[faces] = base[faces] * factor_slope * slope * np.sign(selected)
            coefficients.append((coefficient, derivative))
        (c_n, dc_n), (c_p, dc_p) = coefficients
        return c_n, c_p, dc_n, dc_p

    def _prepare_saturation(self):
        """Per-carrier (faces, x / |du| slope, beta) of field_dependent_mobility from the per-site site_saturation
        (4, N) [v_sat,n, v_sat,p, beta_n, beta_p] (0 = none): a face saturates where both sites have the feature, with
        the mean v_sat and beta of its sites and mu0 = c / (V_T face_mobility_weight), so x = mu0 E / v_sat = c |du| /
        (weight length v_sat); None without the feature."""
        site = getattr(self, 'site_saturation', None)
        self._saturation = None
        if site is None or not np.any(site[:2] > 0.0):
            return
        lo, hi = self.face_lo, self.face_hi
        weight = self.face_mobility_weight
        parts = []
        for carrier, base in enumerate((self.carrier_n, self.carrier_p)):
            velocity, beta = site[carrier], site[2 + carrier]
            faces = np.flatnonzero((velocity[lo] > 0.0) & (velocity[hi] > 0.0) & (weight > 0.0) & (base > 0.0))
            face_velocity = 0.5 * (velocity[lo[faces]] + velocity[hi[faces]])
            face_beta = 0.5 * (beta[lo[faces]] + beta[hi[faces]])
            if np.any(face_beta < 1.0):
                raise ValueError(f'{self.label()}: field_dependent_mobility beta must be >= 1')
            slope = base[faces] / (weight[faces] * self.face_field_length[faces] * face_velocity)
            parts.append((faces, slope, face_beta))
        self._saturation = tuple(parts)

    def face_mobility_factors(self):
        """(phi_n, phi_p) per face of the last state: the surface_mobility times the field_dependent_mobility factors
        (relative to the bulk mobility; 1 without)."""
        state = self._require_state()
        c_n, c_p, _, _ = self._face_coefficients(state[:, 0])
        factors = []
        for coefficient, base, surface in ((c_n, self.carrier_n, self.surface_factor_n),
                                           (c_p, self.carrier_p, self.surface_factor_p)):
            positive = base > 0.0
            factor = np.where(positive, coefficient / np.where(positive, base, 1.0), 1.0)
            factors.append(factor if surface is None else factor * surface)
        return tuple(factors)

    # --- surface (Lombardi) mobility ------------------------------------------------------------

    def set_surface_mobility(self, mask, electron, hole):
        """A surface_mobility feature (Lombardi: 1 / mu = 1 / mu_bulk + 1 / mu_ac + 1 / mu_sr, mu_ac = B / E + C (N /
        1e6 m^-3)^lambda / ((T / 300 K) E^(1/3)), mu_sr = delta / E^2, E the field normal to the face) on the mask
        (flat window cells; triangles: mesh elements; a later feature takes shared faces): electron / hole (B [m/s],
        C [m^(5/3) V^(-2/3) s^-1], lambda, delta [V/s])."""
        parts = []
        for carrier, values in (('electron', electron), ('hole', hole)):
            values = tuple(float(value) for value in values)
            if not (len(values) == 4 and all(math.isfinite(value) for value in values) and values[0] > 0.0
                    and values[1] >= 0.0 and values[2] >= 0.0 and values[3] > 0.0):
                raise ValueError(f'{self.label()}: surface_mobility {carrier} parameters (B > 0, C >= 0, lambda >= 0, '
                                 f'delta > 0) are invalid: {values}')
            parts.append(values)
        self.surface_mobility_features.append((np.asarray(mask, dtype=bool).copy(), *parts))

    def _feature_faces(self, mask):
        """bool per face of a feature mask (per site): both sites selected and semiconductor."""
        selected = np.asarray(mask, dtype=bool) & self.semiconductor
        return selected[self.face_lo] & selected[self.face_hi]

    def _prepare_surface_mobility(self):
        """Face data of surface_mobility (None without): the faces of the features, per carrier the bulk mobility
        mu_b = bulk coefficient / (V_T face_mobility_weight) (0 where either is not positive: factor 1), B, C (N /
        N0)^lambda / (T / 300 K) and delta; applies the factors of the kept normal field (0 on a first build or when the
        faces changed). ValueError when no face is selected."""
        self._surface = None
        self.surface_factor_n = self.surface_factor_p = None
        if not self.surface_mobility_features:
            self._surface_field = None
            return
        n_faces = self.face_lo.size
        values = np.zeros((8, n_faces))
        selected = np.zeros(n_faces, dtype=bool)
        for mask, electron, hole in self.surface_mobility_features:
            where = self._feature_faces(mask)
            values[:, where] = np.array([*electron, *hole])[:, None]
            selected |= where
        faces = np.flatnonzero(selected)
        if not faces.size:
            raise ValueError(f'{self.label()}: surface_mobility selects no face between two semiconductor cells')
        lo, hi = self.face_lo[faces], self.face_hi[faces]
        doping = 0.5 * (self.donors[lo] + self.acceptors[lo] + self.donors[hi] + self.acceptors[hi])
        local = self.site_temperature
        temperature = self.reference_temperature if local is None else 0.5 * (local[lo] + local[hi])
        weight = self.face_mobility_weight[faces]
        parts = []
        for offset, bulk in ((0, self.bulk_carrier_n), (4, self.bulk_carrier_p)):
            b, c, power, delta = values[offset:offset + 4, faces]
            usable = (bulk[faces] > 0.0) & (weight > 0.0)
            mobility = np.where(usable, bulk[faces] / (self.vt * np.where(usable, weight, 1.0)), 0.0)
            parts.append((mobility, b, c * (doping / 1e6) ** power / (temperature / 300.0), delta))
        self._surface = (faces, *parts)
        kept = self._surface_field
        field = (kept[1] if kept is not None and np.array_equal(kept[0], faces) else np.zeros(faces.size))
        self._apply_surface_mobility(field)

    def _apply_surface_mobility(self, field):
        """Set carrier_n / _p = bulk x the Lombardi factor 1 / (1 + mu_b / mu_ac + mu_b / mu_sr) of the normal field
        [V/m] per surface face (kept as the lagged field); returns the largest factor change."""
        faces = self._surface[0]
        field = np.asarray(field, dtype=np.float64)
        change = 0.0
        results = []
        for bulk, previous, (mobility, b, c, delta) in zip((self.bulk_carrier_n, self.bulk_carrier_p),
                                                           (self.surface_factor_n, self.surface_factor_p),
                                                           self._surface[1:]):
            # mu_b / mu_ac = mu_b E / (B + C' E^(2/3)) (mu_ac = B / E + C' / E^(1/3)): no singularity at E = 0
            ratio = mobility * field / (b + c * np.cbrt(field) ** 2) + mobility * field * field / delta
            factor = np.ones(bulk.size)
            factor[faces] = 1.0 / (1.0 + ratio)
            if previous is not None:
                change = max(change, float(np.max(np.abs(factor[faces] - previous[faces]))))
            else:
                change = math.inf
            results.append((bulk * factor, factor))
        (self.carrier_n, self.surface_factor_n), (self.carrier_p, self.surface_factor_p) = results
        self._surface_field = (faces, field.copy())
        return change

    def _update_surface_mobility(self, u):
        """Apply the Lombardi factors of the normal field of scaled potential u (re-preparing field_dependent_mobility
        on the new low-field mobility); returns the largest factor change."""
        change = self._apply_surface_mobility(self._surface_normal_field(u)[self._surface[0]])
        self._prepare_saturation()
        return change

    def _surface_normal_field(self, u):
        """|E| perpendicular to each face's axis at the face [V/m] (tensor meshes): per site the cell-centred gradient
        over its faces to semiconductor neighbours only (one-sided at an insulator: the field inside the
        semiconductor), the two sites' components along the other axes averaged."""
        lo, hi, axis = self.face_lo, self.face_hi, self.face_axis
        cells, axes = self.n_cells, len(self.shape)
        inner = (self.semiconductor[lo] & self.semiconductor[hi]).astype(np.float64)
        component = inner * self.vt * (u[hi] - u[lo]) / self.face_field_length
        keys_lo, keys_hi = axis * cells + lo, axis * cells + hi
        counts = (np.bincount(keys_lo, inner, axes * cells) + np.bincount(keys_hi, inner, axes * cells))
        sums = np.bincount(keys_lo, component, axes * cells) + np.bincount(keys_hi, component, axes * cells)
        gradient = (sums / np.maximum(counts, 1.0)).reshape(axes, cells)
        mean = 0.5 * (gradient[:, lo] + gradient[:, hi])   # (axes, faces)
        mean[axis, np.arange(lo.size)] = 0.0
        return np.sqrt(np.sum(mean * mean, axis=0))

    def _mobility_overrides(self, mobility_n, mobility_p, total_doping, selected, index=None, temperature=None):
        """Mobilities [m^2/(V s)] with the doping_dependent_mobility features applied in order (a later one wins) on
        their masks (taken at `index`: window elements of a mesh mask) & selected (the semiconductor cells / elements), of
        the total doping N_D + N_A there at `temperature` [K] per cell / element (None: reference_temperature). arora
        and masetti hold their own temperature dependence; caughey_thomas is a 300 K fit and takes the material's power
        law of temperature_laws (_law_mobilities)."""
        temperature = self.reference_temperature if temperature is None else temperature
        for mask, model, electron, hole in self.doping_mobility:
            where = (mask if index is None else mask[index]) & selected
            if not np.any(where):
                continue
            fitted = [doping_mobility(model, total_doping, temperature, carrier, coefficients)
                      for carrier, coefficients in (('electron', electron), ('hole', hole))]
            if model == CAUGHEY_THOMAS and self.temperature_laws:
                fitted = [mobility * ratio for mobility, ratio in zip(fitted, self._mobility_ratios)]
            mobility_n = np.where(where, fitted[0], mobility_n)
            mobility_p = np.where(where, fitted[1], mobility_p)
        return mobility_n, mobility_p

    def set_doping_mobility(self, mask, model, electron_coefficients=None, hole_coefficients=None):
        """A doping_dependent_mobility feature on the mask (per cell / per mesh element): carrier_models.doping_mobility
        model (caughey_thomas coefficients (mu_min, mu_max, N_ref, alpha) per carrier, None = silicon)."""
        if model not in DOPING_MOBILITY_MODELS:
            raise ValueError(f'{self.label()}: doping mobility model must be one of {DOPING_MOBILITY_MODELS}, got '
                             f'{model!r}')
        self.doping_mobility.append((np.asarray(mask, dtype=bool).copy(), model, electron_coefficients,
                                     hole_coefficients))

    def set_field_mobility(self, mask, saturation_velocity_n, saturation_velocity_p, beta_n, beta_p):
        """A field_dependent_mobility feature on the mask (per cell / per mesh element; a later feature takes shared
        ones): v_sat [m/s] > 0 and beta >= 1 per carrier."""
        values = np.array([saturation_velocity_n, saturation_velocity_p, beta_n, beta_p], dtype=np.float64)
        if not (np.all(values[:2] > 0.0) and np.all(values[2:] >= 1.0) and np.all(np.isfinite(values))):
            raise ValueError(f'{self.label()}: field_dependent_mobility needs v_sat > 0 and beta >= 1, got {values}')
        self.saturation_inputs[:, np.asarray(mask, dtype=bool)] = values[:, None]

    def set_impact_ionization(self, mask, model, coefficients=None):
        """An impact_ionization feature on the flat window mask (a later feature takes shared cells):
        carrier_models.IMPACT_MODELS model, coefficients (a_n, b_n, a_p, b_p) [1/m, V/m] for chynoweth /
        van_overstraeten_de_man (None, or a None entry: the silicon value; okuto_crowell takes none)."""
        if model not in IMPACT_MODELS:
            raise ValueError(f'{self.label()}: impact ionisation model must be one of {IMPACT_MODELS}, got {model!r}')
        if coefficients is not None:
            if len(coefficients) != 4 or not all(value is None or (math.isfinite(float(value)) and float(value) > 0.0)
                                                 for value in coefficients):
                raise ValueError(f'{self.label()}: impact ionisation coefficients (a_n, b_n, a_p, b_p) must be finite '
                                 f'and > 0 (or None), got {coefficients!r}')
            coefficients = tuple(None if value is None else float(value) for value in coefficients)
            if model not in (CHYNOWETH, VAN_OVERSTRAETEN) and any(value is not None for value in coefficients):
                raise ValueError(f'{self.label()}: impact ionisation model {model!r} takes no coefficients (silicon)')
        self.impact_features.append((np.asarray(mask, dtype=bool).copy(), model, coefficients))

    def set_band_to_band_tunneling(self, mask, prefactor, field, power):
        """A band_to_band_tunneling feature (Hurkx: R = A D (E / 1 V/m)^P exp(-B / E)) on the flat window mask (a later
        feature takes shared cells): A = prefactor [1/(m^3 s)] >= 0, B = field [V/m] > 0, P = power >= 0."""
        values = (float(prefactor), float(field), float(power))
        if not (all(math.isfinite(value) for value in values) and values[0] >= 0.0 and values[1] > 0.0
                and values[2] >= 0.0):
            raise ValueError(f'{self.label()}: band_to_band_tunneling needs A >= 0, B > 0 and P >= 0, got {values}')
        self.tunneling_features.append((np.asarray(mask, dtype=bool).copy(), *values))

    def set_trap_assisted_tunneling(self, mask, electron_mass, hole_mass):
        """A trap_assisted_tunneling feature (Hurkx field enhancement of SRH: tau / (1 + Gamma(E))) on the flat window
        mask (a later feature takes shared cells): tunnelling masses m* / m_0 > 0 of electrons and holes."""
        values = (float(electron_mass), float(hole_mass))
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError(f'{self.label()}: trap_assisted_tunneling needs tunnelling masses > 0, got {values}')
        self.trap_tunneling_features.append((np.asarray(mask, dtype=bool).copy(), *values))

    supports_field_generation = False   # the edge-volume weighting of the field-driven terms holds on tensor meshes
    # thermionic emission replaces the face term between two cell-centred materials (tensor meshes); the box method's
    # nodes sit on the interface (one node, mixed material: no face across it)
    supports_interface_emission = False
    supports_light_emission = False   # active region and mode profile are given per cell (tensor meshes)
    supports_density_gradient = False   # quantum correction: interface nodes of elements would need their own wall term

    def set_thermionic_emission(self, mask, richardson_n, richardson_p):
        """A thermionic_emission feature on the mask (per cell; a later feature takes shared cells): Richardson
        constants A*_n, A*_p [A/(m^2 K^2)] > 0 of the selected materials."""
        values = (float(richardson_n), float(richardson_p))
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError(f'{self.label()}: thermionic_emission needs Richardson constants > 0, got {values}')
        self.thermionic_features.append((np.asarray(mask, dtype=bool).copy(), *values))

    def _prepare_thermionic(self):
        """Per carrier (faces, c) of thermionic_emission and the Schottky contact faces (None without either):
        heterointerface faces between two free semiconductor sites of the features whose band edge steps (|d theta| >
        _THERMIONIC_MIN_STEP: a heterointerface for that carrier; with a local temperature the 300 K edges of the
        materials decide, since the edges at T differ between any two cells), c = v face_length with the Richardson
        velocity v = A* T^2 / (q N) of the barrier side (the higher band edge for the carrier: smaller theta_n /
        theta_p, the carrier_models conventions), per flux direction with a local temperature (_richardson_face); faces
        touching a contact keep Scharfetter-Gummel, except the Schottky faces (_prepare_schottky) appended after them.
        ValueError off tensor meshes, without band_model band_edges or (for thermionic_emission) without any
        heterointerface face."""
        self._thermionic = self._thermionic_base = None
        has_schottky = self.schottky_cells is not None and bool(np.any(self.schottky_cells))
        if not (self.thermionic_features or has_schottky):
            self._schottky = self._schottky_log = None
            return
        if not self.supports_interface_emission:
            raise ValueError(f'{self.label()}: thermionic_emission and schottky_contact run on tensor meshes only (a '
                             'face between two cell-centred materials)')
        if self.models.band_model != BAND_EDGES:
            raise ValueError(f"{self.label()}: thermionic_emission and schottky_contact need band_model 'band_edges' "
                             '(the band offsets and N_c / N_v of each material)')
        lo, hi = self.face_lo, self.face_hi
        free = self.semiconductor & ~self.contact_cells
        none = np.zeros(0, dtype=np.int64)
        parts = [(none, self._richardson_face(none, none, none, self.bands[name])) for name in ('dos_n', 'dos_p')]
        if self.thermionic_features:
            richardson = np.zeros((2, self.n_cells))
            for mask, richardson_n, richardson_p in self.thermionic_features:
                richardson[:, mask] = np.array([[richardson_n], [richardson_p]])
            candidate = free[lo] & free[hi] & (richardson[0, lo] > 0.0) & (richardson[0, hi] > 0.0)
            bands = (self.statistics.band_n, self.statistics.band_p)
            if self._material_edges is not None:   # theta_n / _p up to a constant: -E_c, E_v
                bands = (-self._material_edges[0], self._material_edges[1])
            for carrier, band, dos in ((0, bands[0], self.bands['dos_n']), (1, bands[1], self.bands['dos_p'])):
                step = band[hi] - band[lo]
                faces = np.flatnonzero(candidate & (np.abs(step) > _THERMIONIC_MIN_STEP))
                barrier = np.where(step[faces] < 0.0, hi[faces], lo[faces])
                parts[carrier] = (faces, self._richardson_face(faces, barrier, richardson[carrier, barrier], dos))
            if not any(faces.size for faces, _ in parts):
                raise ValueError(f'{self.label()}: thermionic_emission finds no heterointerface (a band edge step '
                                 'between two free semiconductor cells of its selection, contacts excluded)')
        if has_schottky:
            self._thermionic_base = self._prepare_schottky(parts, free)
        else:
            self._thermionic_base = parts
            self._schottky = self._schottky_log = None
        self._apply_schottky_factor()

    def _richardson_face(self, faces, barrier, richardson, dos):
        """c = v face_length [m^3/s; m^2/s per unit length] of thermionic faces, v = A* T^2 / (q N(T)) with N the
        density of states `dos` of the site `barrier` per face. With a local temperature (2, faces): the flux leaving
        the lower / upper site at that site's own T (N(T) = N_300 (T / 300 K)^1.5 of the barrier side's material)."""
        area = self.face_length[faces]
        if self.site_temperature is None:
            velocity = richardson * self.reference_temperature ** 2 / (ELEMENTARY_CHARGE * dos[barrier])
            return velocity * area
        temperature = self.site_temperature
        sides = np.stack([temperature[self.face_lo[faces]], temperature[self.face_hi[faces]]])
        return richardson * np.sqrt(sides) * temperature[barrier] ** 1.5 / (ELEMENTARY_CHARGE * dos[barrier]) * area

    def set_schottky(self, index, barrier_height, richardson_n, richardson_p, image_force=False, tunneling_mass=None,
                     tunneling_length=3e-8, image_permittivity=None, field_emission_mass_n=None,
                     field_emission_mass_p=None):
        """Make contact `index` (add_contact) a Schottky contact: its held cells sit at the metal equilibrium of barrier
        height Phi_B [eV] (E_c - E_F at the contact; holes E_g - Phi_B) and its faces to free cells carry thermionic
        emission with Richardson constants A*_n, A*_p [A/(m^2 K^2)]; image_force: image-force barrier lowering
        (image_permittivity, relative; None: the static one); field_emission_mass_n / _p m* / m_0 (None: off):
        Fowler-Nordheim emission of that carrier from the metal; tunneling_mass m* / m_0 (None: off): thermionic-field
        emission through the barrier along the face axis within tunneling_length [m] (lagged; holds the field emission
        of a thin barrier: not with field_emission_mass)."""
        values = {'barrier': barrier_height, 'richardson_n': richardson_n, 'richardson_p': richardson_p,
                  'tunneling_mass': tunneling_mass, 'tunneling_length': tunneling_length,
                  'image_permittivity': image_permittivity, 'field_emission_mass_n': field_emission_mass_n,
                  'field_emission_mass_p': field_emission_mass_p}
        if not all(value is None or (math.isfinite(float(value)) and float(value) > 0.0) for value in values.values()):
            raise ValueError(f'{self.label()}: every number of a schottky_contact must be > 0, got {values}')
        if tunneling_mass is not None and (field_emission_mass_n is not None or field_emission_mass_p is not None):
            raise ValueError(f'{self.label()}: tunneling_mass and field_emission_mass of a schottky_contact both tunnel '
                             'through the same barrier; give one of them')
        values = {name: math.nan if value is None else float(value) for name, value in values.items()}
        if not 0 <= int(index) < len(self.contact_names):
            raise ValueError(f'{self.label()}: schottky_contact index {index} is no contact')
        self.schottky_contacts[int(index)] = {**values, 'image_force': float(bool(image_force))}
        self._inputs_ready = False

    def set_contact_recombination(self, index, velocity_n, velocity_p):
        """Surface recombination velocities S_n, S_p [m/s] >= 0 of ohmic contact `index` (None: unlimited, the ideal
        contact; both None: as if never set)."""
        values = tuple(math.inf if value is None else float(value) for value in (velocity_n, velocity_p))
        if not all(value >= 0.0 for value in values):
            raise ValueError(f"{self.label()}: velocity_n and velocity_p of ohmic_contact '{self.contact_names[index]}' "
                             f'must be >= 0 m/s, got {velocity_n!r}, {velocity_p!r}')
        if values == (math.inf, math.inf):
            self.contact_velocities.pop(int(index), None)
        else:
            self.contact_velocities[int(index)] = values
        self._inputs_ready = False

    def _schottky_equilibrium(self):
        """Hold the Schottky contact cells at the metal equilibrium of their barrier (u = -Phi_B / V_T - theta_n, tau
        theta_n with a local temperature: E_c - E_F = Phi_B at every T; n and p of statistics.equilibrium there;
        _targets, pinning and the equilibrium start are then unchanged); sets schottky_cells. ValueError without
        band_model band_edges; Phi_B >= E_g is refused (model_check)."""
        self.schottky_cells = np.zeros(self.n_cells, dtype=bool)
        if not self.schottky_contacts:
            return
        if self.models.band_model != BAND_EDGES:
            raise ValueError(f"{self.label()}: schottky_contact needs band_model 'band_edges' (the barrier height is "
                             'measured from the conduction band edge)')
        barrier = np.full(self.n_cells, np.nan)
        for index, values in self.schottky_contacts.items():
            barrier[self.contact_cells & (self.contact_index == index)] = values['barrier']
        cells = np.isfinite(barrier)
        edge_n, edge_p = self.statistics.edge_shifts()
        gap = -self.vt * (edge_n + edge_p)
        if np.any(barrier[cells] >= gap[cells]):
            self.model_check.refuse(
                f'{self.label()}: a schottky_contact barrier height must be below the band gap of its cells (the hole '
                'barrier is E_g - Phi_B)',
                'the metal Fermi level lies in the valence band, so the contact cells hold a hole density above N_v '
                "(far too high with statistics 'boltzmann'), there is no hole barrier and no hole tunnelling, "
                'and the solve may not converge')
        self.schottky_cells = cells
        u = np.where(cells, -np.where(cells, barrier, 0.0) / self.vt - edge_n, self.u_equilibrium)
        electrons, holes, _, _ = self.statistics.equilibrium(u)
        self.u_equilibrium = u
        self.n_equilibrium = np.where(cells, electrons * self.scale, self.n_equilibrium)
        self.p_equilibrium = np.where(cells, holes * self.scale, self.p_equilibrium)

    def _prepare_schottky(self, parts, free):
        """parts with the Schottky faces (one Schottky-held, one free semiconductor site) appended per carrier, c = A*
        T^2 / (q N_c / N_v of the held cell) face_length (_richardson_face; times the lagged factor,
        _apply_schottky_factor); sets the
        factor evaluator and keeps the lagged ln factors when the faces did not change. ValueError without such a
        face."""
        held, lo, hi = self.schottky_cells, self.face_lo, self.face_hi
        faces = np.flatnonzero((held[lo] & free[hi]) | (held[hi] & free[lo]))
        if not faces.size:
            raise ValueError(f'{self.label()}: schottky_contact holds no cell next to a free semiconductor cell')
        held_site = np.where(held[lo[faces]], lo[faces], hi[faces])
        free_site = np.where(held[lo[faces]], hi[faces], lo[faces])
        options, contact = {}, self.contact_index[held_site]
        for name in next(iter(self.schottky_contacts.values())):
            table = np.full(len(self.contact_names), np.nan)
            for index, values in self.schottky_contacts.items():
                table[index] = values[name]
            options[name] = table[contact]
        richardson_n, richardson_p = options['richardson_n'], options['richardson_p']
        self._schottky_offset = (parts[0][0].size, parts[1][0].size)
        extended, metal_side = [], np.where(held_site == lo[faces], 0, 1)
        for (hetero, coefficient), richardson, dos, density, name in (
                (parts[0], richardson_n, self.bands['dos_n'], self.n_equilibrium, 'metal_flux_n'),
                (parts[1], richardson_p, self.bands['dos_p'], self.p_equilibrium, 'metal_flux_p')):
            emission = self._richardson_face(faces, held_site, richardson, dos)
            extended.append((np.concatenate([hetero, faces]), np.concatenate([coefficient, emission], axis=-1)))
            leaving = emission if emission.ndim == 1 else emission[metal_side, np.arange(faces.size)]
            options[name] = ELEMENTARY_CHARGE * leaving * density[held_site] / self.face_length[faces]
        previous = self._schottky
        self._schottky = SchottkyBarriers(self, faces, held_site, free_site, options)
        if (previous is None or self._schottky_log is None or not np.array_equal(previous.faces, faces)
                or not self._schottky.lagged):
            self._schottky_log = np.zeros((2, faces.size))
        return extended

    def _apply_schottky_factor(self):
        """_thermionic = the base coefficients times exp(the lagged ln factor) on the Schottky faces."""
        base = self._thermionic_base
        if base is None:
            self._thermionic = None
            return
        if self._schottky is None:
            self._thermionic = tuple(base)
            return
        parts = []
        for carrier, (faces, coefficient) in enumerate(base):
            factor = np.ones(faces.size)
            factor[self._schottky_offset[carrier]:] = np.exp(self._schottky_log[carrier])
            parts.append((faces, coefficient * factor))
        self._thermionic = tuple(parts)

    def _update_schottky(self, state):
        """Lagged Schottky factors of `state` (Anderson-mixed in ln factor); returns max |d ln factor| / tolerance."""
        factor, warnings = self._schottky.factors(self, state)
        for text in warnings:
            if text not in self.runtime_warnings:
                self.runtime_warnings.append(text)
        current = self._schottky_log
        update = np.log(factor) - current
        change = float(np.max(np.abs(update))) if update.size else 0.0
        self._schottky_log = self._mixed('schottky_contact', current, update, 1.0)
        self._apply_schottky_factor()
        return change / _SCHOTTKY_FACTOR_TOLERANCE

    def set_nonlocal_tunneling(self, mask, axis, reduced_mass, prefactor_scale=1.0, max_length=2e-8):
        """A nonlocal_band_to_band_tunneling feature on the flat window mask (a later feature takes shared start
        cells): paths along grid axis 0 / 1 / 2, reduced mass m_r / m_0 > 0, prefactor scale s >= 0, path length
        max_length [m] > 0 (lagged; tensor meshes, band_model band_edges)."""
        values = (float(reduced_mass), float(prefactor_scale), float(max_length))
        if not (int(axis) in (0, 1, 2) and all(math.isfinite(value) for value in values) and values[0] > 0.0
                and values[1] >= 0.0 and values[2] > 0.0):
            raise ValueError(f'{self.label()}: nonlocal_band_to_band_tunneling needs axis 0 / 1 / 2, m_r > 0, scale >= '
                             f'0 and max_length > 0, got {axis!r}, {values}')
        self.nonlocal_tunneling_features.append((np.asarray(mask, dtype=bool).copy(), int(axis), *values))
        self._inputs_ready = False

    def _prepare_nonlocal(self):
        """The non-local band-to-band evaluator (None without the feature); keeps the lagged sources across set_inputs
        (zeros when the site count changed). ValueError off tensor meshes, without band_model band_edges, or where local
        band_to_band_tunneling shares a start cell."""
        self._nonlocal = None
        if not self.nonlocal_tunneling_features:
            self._lagged_sources = None
            return
        if not self.supports_interface_emission:
            raise ValueError(f'{self.label()}: nonlocal_band_to_band_tunneling runs on tensor meshes only (paths along '
                             'a grid axis)')
        if self.models.band_model != BAND_EDGES:
            raise ValueError(f"{self.label()}: nonlocal_band_to_band_tunneling needs band_model 'band_edges' (E_c and "
                             'E_v of each material)')
        self._nonlocal = NonlocalBandToBand(self, self.nonlocal_tunneling_features)
        for mask, *_ in self.tunneling_features:
            if np.any(mask & self._nonlocal.start_cells):
                raise ValueError(f'{self.label()}: band_to_band_tunneling and nonlocal_band_to_band_tunneling share '
                                 'cells (the generation would count twice); select disjoint domains')
        kept = self._lagged_sources
        if kept is None or kept.shape != (self.n_cells, 2):
            self._lagged_sources = np.zeros((self.n_cells, 2))

    def _update_nonlocal(self, state):
        """Lagged non-local band-to-band sources of `state` (Anderson-mixed); returns max |d s| / max |s| / tolerance
        (|s| floored at 1e-3 of one cell's intrinsic thermal generation)."""
        proposal = self._nonlocal.sources(self, state)
        current = self._lagged_sources
        update = proposal - current
        thermal = np.where(self.semiconductor, self.cell_area * self.n_intrinsic
                           / np.minimum(self.lifetime_n, self.lifetime_p), 0.0)
        scale = max(float(np.max(np.abs(proposal))), 1e-3 * float(np.max(thermal)) / self.scale, 1e-300)
        change = float(np.max(np.abs(update))) / scale
        self._lagged_sources = self._mixed('nonlocal_band_to_band_tunneling', current, update, scale)
        return change / _NONLOCAL_SOURCE_TOLERANCE

    def nonlocal_tunneling_rates(self):
        """(electron, hole) pair generation [1/(m^3 s)] per site of non-local band-to-band tunnelling evaluated on the
        last state (not the lagged sources the solve applied); zeros without the feature."""
        state = self._require_state()
        if self._nonlocal is None:
            return np.zeros(self.n_cells), np.zeros(self.n_cells)
        sources = self._nonlocal.sources(self, state) * self.scale
        area = np.where(self.cell_area > 0.0, self.cell_area, 1.0)
        return sources[:, 0] / area, sources[:, 1] / area

    def _thermionic_override(self, u, n, p, d_n, d_p, flux_n, flux_p):
        """Write the thermionic-emission face terms into flux_n / flux_p (scaled or physical carriers alike: linear in
        them) on the thermionic faces; returns per carrier (faces, dS/dlo, dS/dhi, dS/du_hi, dS/dg) with g added to the
        SG argument (the electron d_n, the hole d_p). Electrons: S = c (n_lo e^min(a, 0) - n_hi e^min(-a, 0)), a = d_n
        (n_hi / n_lo = e^a at a flat quasi-Fermi level, as the SG term); holes the same in p with a = -d_p. Local
        temperature: each direction with the c and the a of the side it leaves (_thermionic_sides), so it is A* T^2
        exp(-(E_top - E_F) / kT) of that side."""
        parts = []
        for carrier, (carriers, argument, flux, sign) in enumerate(((n, d_n, flux_n, 1.0), (p, d_p, flux_p, -1.0))):
            faces, forward, backward, a, inverse, gains = self._thermionic_sides(carrier, u, argument)
            lower, upper = carriers[self.face_lo[faces]], carriers[self.face_hi[faces]]
            flux[faces] = forward * lower - backward * upper
            rising, falling = np.where(a[0] < 0.0, forward * lower, 0.0), np.where(a[1] < 0.0, 0.0, backward * upper)
            slope = rising + falling   # dS / da of a common shift of both arguments
            along = slope if inverse is None else rising * inverse[0] + falling * inverse[1]   # dS / d(sign u_hi)
            along = sign * along
            if gains is not None:   # the factors of the contact field: dS / du_hi = S_side d ln(factor) / du_hi
                start = self._schottky_offset[carrier]
                along[start:] += (forward * lower)[start:] * gains[0] - (backward * upper)[start:] * gains[1]
            parts.append((faces, forward, -backward, along, sign * slope))
        return tuple(parts)

    def _thermionic_sides(self, carrier, u, argument):
        """(faces, c_lo e^min(a_lo, 0), c_hi e^min(-a_hi, 0), (a_lo, a_hi), (1 / tau_lo, 1 / tau_hi), gains) of the
        thermionic faces of `carrier` (0 electrons, 1 holes) for its SG argument per face: a = d_n or -d_p, the same for both
        sides and 1 / tau None at a uniform temperature. Local temperature: the SG argument divides the band edge difference D
        = -+ d(E_c, E_v) / V_T by the face mean tau_f, a_side = a + D (1 / tau_side - 1 / tau_f) by the temperature of
        the side the carriers leave. gains: (2, Schottky faces) d ln(factor) / du_hi of the field factors (image force,
        field emission) that the coefficients of the Schottky faces (the last ones) hold per side, None without."""
        faces, coefficient = self._thermionic[carrier]
        gains = None
        if self._schottky is not None and self._schottky.fields:
            leaving, entering = self._schottky.field_factors(self, carrier, u)
            upward = self._schottky.free > self._schottky.held   # the lower site is the metal
            factors = np.ones((2, faces.size))
            start = self._schottky_offset[carrier]
            factors[:, start:] = np.where(upward, (leaving[0], entering[0]), (entering[0], leaving[0]))
            slopes = np.where(upward, (leaving[1], entering[1]), (-entering[1], -leaving[1]))
            gains = slopes / factors[:, start:]
            coefficient = coefficient * factors   # (2, faces): per side
        a = argument[faces] if carrier == 0 else -argument[faces]
        if self.site_temperature is None:
            lower, upper = coefficient if coefficient.ndim == 2 else (coefficient, coefficient)
            return (faces, lower * np.exp(np.minimum(a, 0.0)), upper * np.exp(np.minimum(-a, 0.0)), (a, a), None,
                    gains)
        lo, hi = self.face_lo[faces], self.face_hi[faces]
        statistics = self.statistics
        edge = u + statistics.shift_n if carrier == 0 else statistics.shift_p - u
        step, slope = edge[hi] - edge[lo], self.face_slope[faces]
        inverse = (1.0 / statistics.tau[lo], 1.0 / statistics.tau[hi])
        a_lo, a_hi = (a + step * (value - slope) for value in inverse)
        return (faces, coefficient[0] * np.exp(np.minimum(a_lo, 0.0)), coefficient[1] * np.exp(np.minimum(-a_hi, 0.0)),
                (a_lo, a_hi), inverse, gains)

    def _prepare_trap_tunneling(self):
        """(site_field_faces data, Hurkx fields F_Gamma (2, sites) of electrons and holes) of trap_assisted_tunneling
        (None without) at the free semiconductor sites of the features (contacts excluded). ValueError off tensor
        meshes."""
        self._trap_tunneling = None
        if not self.trap_tunneling_features:
            return
        if not self.supports_field_generation:
            raise ValueError(f'{self.label()}: trap_assisted_tunneling runs on tensor meshes only (the site field '
                             'is the per-axis face gradient)')
        masses = np.zeros((2, self.n_cells))
        for mask, electron_mass, hole_mass in self.trap_tunneling_features:
            masses[:, mask] = np.array([[electron_mass], [hole_mass]])
        sites = np.flatnonzero(self.semiconductor & ~self.contact_cells & (masses[0] > 0.0))
        if not sites.size:
            return
        temperature = self.reference_temperature if self.site_temperature is None else self.site_temperature[sites]
        reference = trap_tunneling_field(temperature, masses[:, sites])   # (2, sites): F_Gamma of electrons, holes
        self._trap_tunneling = (self.site_field_faces(sites), reference)

    def site_field_faces(self, sites):
        """Data of site_field at `sites` (sorted): (sites, faces touching them, their axis, per face 1 / (the number of
        faces of that axis at its lower / upper site))."""
        lo, hi, axis = self.face_lo, self.face_hi, self.face_axis
        axes, cells = len(self.shape), self.n_cells
        counts = (np.bincount(axis * cells + lo, minlength=axes * cells)
                  + np.bincount(axis * cells + hi, minlength=axes * cells)).reshape(axes, cells)
        inverse = 1.0 / np.maximum(counts, 1)
        touched = np.zeros(cells, dtype=bool)
        touched[sites] = True
        faces = np.flatnonzero(touched[lo] | touched[hi])
        face_axis = axis[faces]
        return sites, faces, face_axis, inverse[face_axis, lo[faces]], inverse[face_axis, hi[faces]]

    def site_field(self, data, u):
        """(gradient (axes, cells) at the sites' faces, |grad psi| [V/m] per site) of site_field_faces data: per axis the
        mean of the face fields V_T du / length along +axis (sign of -E): the central-difference gradient."""
        sites, faces, axis, inverse_lo, inverse_hi = data
        lo, hi = self.face_lo[faces], self.face_hi[faces]
        cells, axes = self.n_cells, len(self.shape)
        component = self.vt * (u[hi] - u[lo]) / self.face_field_length[faces]
        gradient = (np.bincount(axis * cells + lo, component * inverse_lo, axes * cells)
                    + np.bincount(axis * cells + hi, component * inverse_hi, axes * cells)).reshape(axes, cells)
        return gradient, np.sqrt(np.sum(gradient[:, sites] ** 2, axis=0))

    def site_field_slopes(self, data, u, per_field):
        """(d value_lo / du_hi, d value_hi / du_hi) per face of the mesh (..., faces) for values of the sites with the
        given derivatives (..., sites) by |grad psi|; d / du_lo is the negative. d|E| / du_hi of a face = grad psi .
        (d grad psi / du_hi) / |E|; 0 at E = 0."""
        sites, faces = data[:2]
        gradient, field = self.site_field(data, u)
        per_cell = np.zeros((*per_field.shape[:-1], self.n_cells))
        per_cell[..., sites] = np.where(field > 0.0, per_field / np.where(field > 0.0, field, 1.0), 0.0)
        slopes = []
        for side, along in zip((self.face_lo[faces], self.face_hi[faces]), self._along_field(data, gradient)):
            full = np.zeros((*per_field.shape[:-1], self.face_lo.size))
            full[..., faces] = per_cell[..., side] * along
            slopes.append(full)
        return tuple(slopes)

    def _along_field(self, data, gradient):
        """grad psi . (d grad psi / du_hi) at the lower and at the upper site of the faces of site_field_faces data."""
        _, faces, axis, inverse_lo, inverse_hi = data
        base = self.vt / self.face_field_length[faces]
        return (gradient[axis, self.face_lo[faces]] * base * inverse_lo,
                gradient[axis, self.face_hi[faces]] * base * inverse_hi)

    def trap_tunneling_enhancement(self, u):
        """(sites, Gamma_n, Gamma_p) of trap_assisted_tunneling: the lifetimes there are tau / (1 + Gamma)."""
        data, reference = self._trap_tunneling
        _, field = self.site_field(data, u)
        return data[0], *(trap_tunneling_factor(field, value)[0] for value in reference)

    def _trap_tunneling_terms(self, u, n, p, terms):
        """(sites, Delta, dDelta/dn, dDelta/dp, (c_lo, c_hi)) of trap-assisted tunnelling: Delta = volume (R_tat -
        R_srh) / C_s per site, the SRH rate with tau_n / (1 + Gamma_n(E)), tau_p / (1 + Gamma_p(E)) minus the plain one
        (a recombination term; < 0 generation where depleted), E = |grad psi| of the site (per axis the mean of its face
        fields V_T du / length); d/dn, d/dp per scaled carrier (the recombination site blocks) and c = dDelta_site /
        du_hi of each face for its lower / upper site (dDelta / du_lo = -c)."""
        data, reference = self._trap_tunneling
        sites = data[0]
        _, field = self.site_field(data, u)
        gamma_n, dgamma_n = trap_tunneling_factor(field, reference[0])
        gamma_p, dgamma_p = trap_tunneling_factor(field, reference[1])
        scale = self.scale
        electrons, holes, n_i = n[sites] * scale, p[sites] * scale, self.n_intrinsic[sites]
        degeneracy = None if terms is None else terms.degeneracy_product()
        equilibrium = n_i * n_i if degeneracy is None else n_i * n_i * degeneracy[sites]
        excess = electrons * holes - equilibrium
        tau_n, tau_p = self.lifetime_n[sites], self.lifetime_p[sites]
        shift_n, shift_p = electrons + n_i, holes + n_i
        plain = tau_p * shift_n + tau_n * shift_p
        short_n, short_p = tau_n / (1.0 + gamma_n), tau_p / (1.0 + gamma_p)
        effective = short_p * shift_n + short_n * shift_p
        weight = self.cell_area[sites] * self.charge_fraction[sites]
        difference = 1.0 / effective - 1.0 / plain
        delta = weight * excess * difference / scale
        dexcess_dn, dexcess_dp = holes, electrons
        if degeneracy is not None:   # d(n_i^2 gamma) / d(physical n) = n_i^2 gamma lam_n / C_s
            dexcess_dn = holes - equilibrium * terms.lam_n[sites] / scale
            dexcess_dp = electrons - equilibrium * terms.lam_p[sites] / scale
        # per scaled carrier = per physical carrier of the physical rate (C_s cancels)
        d_dn = weight * (dexcess_dn * difference - excess * (short_p / effective ** 2 - tau_p / plain ** 2))
        d_dp = weight * (dexcess_dp * difference - excess * (short_n / effective ** 2 - tau_n / plain ** 2))
        # d effective / dE = -(short_p shift_n Gamma_p' / (1 + Gamma_p) + short_n shift_p Gamma_n' / (1 + Gamma_n))
        d_effective = -(short_p * shift_n * dgamma_p / (1.0 + gamma_p) + short_n * shift_p * dgamma_n / (1.0 + gamma_n))
        d_field = -weight * excess * d_effective / (effective ** 2 * scale)   # d Delta / d|E|
        return sites, delta, d_dn, d_dp, self.site_field_slopes(data, u, d_field)

    def _prepare_field_generation(self):
        """Face data of the impact_ionization / band_to_band_tunneling features (None without): faces between two free
        semiconductor sites (contacts excluded, so no generation falls into a held site and the contact currents stay
        exact face sums) that both carry the feature, with the means of their sites' parameters, the face field length
        (E = V_T |du| / length) and the edge volume length x face area (each site takes half). ValueError on a mesh
        without supports_field_generation, or for one face between two impact models."""
        self._impact = self._tunneling = None
        if not (self.impact_features or self.tunneling_features):
            return
        if not self.supports_field_generation:
            raise ValueError(f'{self.label()}: impact_ionization and band_to_band_tunneling run on tensor meshes only')
        free = self.semiconductor & ~self.contact_cells
        lo, hi = self.face_lo, self.face_hi
        length = self.face_field_length
        if self.impact_features:
            site = np.zeros((6, self.n_cells))   # a_n, b_n, a_p, b_p, field exponent k, exponent m
            selected = np.zeros(self.n_cells, dtype=bool)
            for mask, model, coefficients in self.impact_features:
                self._write_impact_coefficients(site, mask, model, coefficients, self.site_temperature)
                selected |= mask
            faces = np.flatnonzero(free[lo] & free[hi] & selected[lo] & selected[hi] & (length > 0.0))
            if faces.size:
                face_lo, face_hi = lo[faces], hi[faces]
                if np.any(site[4:, face_lo] != site[4:, face_hi]):
                    raise ValueError(f'{self.label()}: impact_ionization features of different models share a face; '
                                     'separate them by a cell or use one model')
                mean = 0.5 * (site[:4, face_lo] + site[:4, face_hi])
                self._impact = (faces, length[faces], *mean, site[4, face_lo], site[5, face_lo])
        if self.tunneling_features:
            site = np.zeros((3, self.n_cells))   # A, B, P
            selected = np.zeros(self.n_cells, dtype=bool)
            for mask, prefactor, field, power in self.tunneling_features:
                site[:, mask] = np.array([prefactor, field, power])[:, None]
                selected |= mask
            faces = np.flatnonzero(free[lo] & free[hi] & selected[lo] & selected[hi] & (length > 0.0))
            if faces.size:
                face_lo, face_hi = lo[faces], hi[faces]
                mean = 0.5 * (site[:, face_lo] + site[:, face_hi])
                self._tunneling = (faces, length[faces], length[faces] * self.face_length[faces], *mean)

    def _write_impact_coefficients(self, table, mask, model, coefficients, temperature):
        """Rows (a_n, b_n, a_p, b_p, field exponent k, exponent m) of an impact_ionization feature written into the
        masked columns of `table` (6, cells / elements) at the local `temperature` [K] (None: reference_temperature)."""
        lattice = self.reference_temperature if temperature is None else temperature[mask]
        given = (None,) * 4 if coefficients is None else coefficients
        a_n, b_n, k, m = impact_coefficients(model, lattice, 'electron', given[0], given[1])
        a_p, b_p, _, _ = impact_coefficients(model, lattice, 'hole', given[2], given[3])
        for row, values in enumerate((a_n, b_n, a_p, b_p, k, m)):
            table[row, mask] = values

    def _impact_terms(self, u, flux_n, flux_p):
        """(faces, P, field factor) of impact ionisation: P = length (alpha_n(E) |S_n| + alpha_p(E) |S_p|) scaled pairs
        per s on each impact face (S the scaled SG face terms, E = V_T |du| / length: the edge-based rate alpha |J| /
        q times the edge volume), and (alpha_n, alpha_p, dP/d|du| at fixed S) for the Jacobian."""
        faces, length, a_n, b_n, a_p, b_p, k, m = self._impact
        delta = u[self.face_hi[faces]] - u[self.face_lo[faces]]
        field = self.vt * np.abs(delta) / length
        alpha_n, dalpha_n = ionization_rate(field, a_n, b_n, k, m)
        alpha_p, dalpha_p = ionization_rate(field, a_p, b_p, k, m)
        s_n, s_p = np.abs(flux_n[faces]), np.abs(flux_p[faces])
        pairs = length * (alpha_n * s_n + alpha_p * s_p)
        field_slope = self.vt * (dalpha_n * s_n + dalpha_p * s_p) * np.sign(delta)   # d P / d du_hi at fixed S
        return faces, pairs, (alpha_n, alpha_p, field_slope)

    def _tunneling_terms(self, u, n, p, terms):
        """(faces, Q_lo, Q_hi, derivative parts) of band-to-band tunnelling (Hurkx): Q = (volume / 2) A D h(E) / C_s
        on the n and p rows of each site of a tunnelling face, D = (n p - n_i^2 gamma) / ((n + n_i)(p + n_i)) of that
        site (< 0: generation), h = E^P exp(-B / E), E = V_T |du| / length."""
        faces, length, volume, prefactor, field_b, power = self._tunneling
        lo, hi = self.face_lo[faces], self.face_hi[faces]
        delta = u[hi] - u[lo]
        field = self.vt * np.abs(delta) / length
        factor, dfactor = tunneling_field_factor(field, field_b, power)
        weight = 0.5 * volume * prefactor
        scale = self.scale
        ratio, dratio_dn, dratio_dp = self._tunneling_ratio(n, p, terms)
        q_lo = weight * factor * ratio[lo] / scale
        q_hi = weight * factor * ratio[hi] / scale
        slope = weight * dfactor * self.vt * np.sign(delta) / length / scale   # d (weight h) / d du_hi, / C_s
        parts = (slope * ratio[lo], slope * ratio[hi], weight * factor * dratio_dn[lo], weight * factor * dratio_dp[lo],
                 weight * factor * dratio_dn[hi], weight * factor * dratio_dp[hi])
        return faces, q_lo, q_hi, parts

    def tunneling_exchange(self, u):
        """Integral per control volume [1/s] of A h(E) of band-to-band tunnelling: x the Hurkx factor D the net rate
        (_tunneling_terms); None without the feature."""
        if self._tunneling is None:
            return None
        faces, length, volume, prefactor, field_b, power = self._tunneling
        lo, hi = self.face_lo[faces], self.face_hi[faces]
        half = 0.5 * volume * prefactor * tunneling_field_factor(self.vt * np.abs(u[hi] - u[lo]) / length, field_b,
                                                                 power)[0]
        return np.bincount(lo, half, self.n_cells) + np.bincount(hi, half, self.n_cells)

    def _tunneling_ratio(self, n, p, terms):
        """(D, dD/dn, dD/dp) per site of the Hurkx band-to-band factor D = (n p - n_i^2 gamma) / ((n + n_i)(p + n_i))
        (physical carriers from scaled n, p; the derivatives per physical carrier = per scaled carrier of D / C_s)."""
        scale = self.scale
        electrons, holes, n_i = n * scale, p * scale, self.n_intrinsic
        degeneracy = None if terms is None else terms.degeneracy_product()
        equilibrium = n_i * n_i if degeneracy is None else n_i * n_i * degeneracy
        excess = electrons * holes - equilibrium
        denominator = np.where(self.semiconductor, (electrons + n_i) * (holes + n_i), 1.0)
        ratio = excess / denominator
        dexcess_dn, dexcess_dp = holes, electrons
        if degeneracy is not None:
            dexcess_dn = holes - equilibrium * terms.lam_n / scale
            dexcess_dp = electrons - equilibrium * terms.lam_p / scale
        dratio_dn = (dexcess_dn - ratio * (holes + n_i)) / denominator
        dratio_dp = (dexcess_dp - ratio * (electrons + n_i)) / denominator
        return ratio, dratio_dn, dratio_dp

    def _unit_fluxes(self, u, n, p, terms):
        """Per face the Scharfetter-Gummel terms per unit bulk coefficient, q = phi x shape (S = bulk_carrier_n / _p x
        q; phi the surface_mobility times the field_dependent_mobility factor, 1 without), of scaled u, n, p, with their
        derivatives: ((q_n, dq_n /
        dn_lo, dq_n / dn_hi, dq_n / du_hi), (q_p, dq_p / dp_lo, dq_p / dp_hi, dq_p / du_hi)) (d / du_lo = -d / du_hi;
        Fermi-Dirac degeneracy included). For per-element currents: the base coefficient of a face sums the elements'
        weights, which can vanish (right angles), so per-element terms cannot divide S by it."""
        lo, hi = self.face_lo, self.face_hi
        d_n, d_p = self._sg_arguments(u, terms)
        (bn_plus, bn_minus), (bp_plus, bp_minus) = sg_bernoulli(d_n, d_p)
        n_lo, n_hi, p_lo, p_hi = self._face_carriers(n, p)
        shape_n = n_lo * bn_minus - n_hi * bn_plus
        shape_p = p_lo * bp_plus - p_hi * bp_minus
        # d shape_n / d d_n = -k_n, d shape_p / d d_p = k_p (the K / c of _coupled_system)
        k_n = n_lo * bernoulli_derivative(-d_n, bn_minus) + n_hi * bernoulli_derivative(d_n, bn_plus)
        k_p = p_lo * bernoulli_derivative(d_p, bp_plus) + p_hi * bernoulli_derivative(-d_p, bp_minus)
        dn_lo, dn_hi, dn_du = bn_minus, -bn_plus, -k_n
        dp_lo, dp_hi, dp_du = bp_plus, -bp_minus, k_p
        if self.face_slope is not None:   # local temperature, as _coupled_system
            tau_lo, tau_hi = self.statistics.tau[lo], self.statistics.tau[hi]
            dn_lo, dn_hi, dn_du = dn_lo * tau_lo, dn_hi * tau_hi, dn_du * self.face_slope
            dp_lo, dp_hi, dp_du = dp_lo * tau_lo, dp_hi * tau_hi, dp_du * self.face_slope
        if terms is not None and terms.lam_n is not None:
            dn_lo = dn_lo + k_n * terms.lam_n[lo]
            dn_hi = dn_hi - k_n * terms.lam_n[hi]
            dp_lo = dp_lo + k_p * terms.lam_p[lo]
            dp_hi = dp_hi - k_p * terms.lam_p[hi]
        c_n, c_p, dc_n, dc_p = self._face_coefficients(u)
        parts = []
        for base, coefficient, slope, surface, (shape, d_lo, d_hi, d_du) in (
                (self.carrier_n, c_n, dc_n, self.surface_factor_n, (shape_n, dn_lo, dn_hi, dn_du)),
                (self.carrier_p, c_p, dc_p, self.surface_factor_p, (shape_p, dp_lo, dp_hi, dp_du))):
            if slope is not None:   # saturation faces have base > 0 (_prepare_saturation); phi = 1 elsewhere
                positive = base > 0.0
                safe = np.where(positive, base, 1.0)
                factor = np.where(positive, coefficient / safe, 1.0)
                d_du = factor * d_du + shape * np.where(positive, slope / safe, 0.0)
                shape, d_lo, d_hi = factor * shape, factor * d_lo, factor * d_hi
            if surface is not None:   # the (lagged, constant) Lombardi factor relative to the bulk coefficient
                shape, d_lo, d_hi, d_du = surface * shape, surface * d_lo, surface * d_hi, surface * d_du
            parts.append((shape, d_lo, d_hi, d_du))
        return tuple(parts)

    def field_generation(self):
        """Per-site net rate [1/(m^3 s)] of the last state from band-to-band tunnelling plus the trap-assisted
        tunnelling excess over SRH minus impact ionisation (recombination positive), per control volume, minus the mean
        of the lagged non-local band-to-band electron and hole generation of the site; zeros without the features."""
        state = self._require_state()
        source = self._field_source(state[:, 0], state[:, 1], state[:, 2],
                                    self._carrier_terms(state[:, 1], state[:, 2]))
        area = np.where(self.cell_area > 0.0, self.cell_area, 1.0)
        rate = np.zeros(self.n_cells) if source is None else source * self.scale / area
        if self._lagged_sources is not None:
            rate = rate - 0.5 * (self._lagged_sources[:, 0] + self._lagged_sources[:, 1]) * self.scale / area
        return rate

    def _field_source(self, u, n, p, terms, fluxes=None):
        """Scaled per-site source (+ = recombination; area-integrated, as `area (R - G)` of the continuity rows) of the
        field-driven terms, or None without them; fluxes: the scaled SG face terms (S_n, S_p) when known."""
        if not self._has_field_source():
            return None
        impact = None
        if self._impact is not None:
            impact = self._impact_terms(u, *(self._scaled_fluxes(u, n, p, terms) if fluxes is None else fluxes))
        tunneling = None if self._tunneling is None else self._tunneling_terms(u, n, p, terms)
        trap = None if self._trap_tunneling is None else self._trap_tunneling_terms(u, n, p, terms)
        source = self._site_source(impact, tunneling, trap)
        if self._element_field is not None:
            source += self._element_field_terms(u, n, p, terms, jacobian=False)[0]
        return source

    def _has_field_source(self):
        """Whether a field-driven site term (impact ionisation, band-to-band or trap-assisted tunnelling, edge- or
        element-based) is active."""
        return (self._impact is not None or self._tunneling is not None or self._trap_tunneling is not None
                or self._element_field is not None)

    def _element_field_terms(self, u, n, p, terms, jacobian=True):
        """(scaled per-site source, own-site (d/du, d/dn, d/dp) per site, per face (d source_lo / d(u, n, p)_hi),
        (d source_hi / d(u, n, p)_lo)) of element-based field generation; derivatives None without jacobian. Only
        meshes that set _element_field implement it."""
        raise NotImplementedError(f'{self.label()}: element-based field generation is not available on this mesh')

    def _site_source(self, impact, tunneling, trap=None):
        """Scaled per-site source of _impact_terms / _tunneling_terms / _trap_tunneling_terms results (any None): -P / 2
        to both sites of an impact face, Q_lo / Q_hi to the sites of a tunnelling face, Delta to a trap-assisted
        tunnelling site."""
        source = np.zeros(self.n_cells)
        lo, hi = self.face_lo, self.face_hi
        if impact is not None:
            faces, pairs, _ = impact
            half = 0.5 * pairs
            source -= np.bincount(lo[faces], half, self.n_cells) + np.bincount(hi[faces], half, self.n_cells)
        if tunneling is not None:
            faces, q_lo, q_hi, _ = tunneling
            source += np.bincount(lo[faces], q_lo, self.n_cells) + np.bincount(hi[faces], q_hi, self.n_cells)
        if trap is not None:
            sites, delta = trap[0], trap[1]
            source[sites] += delta
        return source

    def _scaled_fluxes(self, u, n, p, terms):
        """Scaled face terms (S_n, S_p) of a scaled state (the continuity rows' face fluxes: SG, thermionic emission on
        its faces)."""
        return self._carrier_fluxes(u, n, p, terms)

    def _carrier_fluxes(self, u, n, p, terms):
        """Face terms (S_n, S_p) of scaled u and carriers n, p (scaled or physical: the terms are linear in them)."""
        d_n, d_p = self._sg_arguments(u, terms)
        (bn_plus, bn_minus), (bp_plus, bp_minus) = sg_bernoulli(d_n, d_p)
        n_lo, n_hi, p_lo, p_hi = self._face_carriers(n, p)
        c_n, c_p, _, _ = self._face_coefficients(u)
        shape_n, shape_p = n_lo * bn_minus - n_hi * bn_plus, p_lo * bp_plus - p_hi * bp_minus
        flux_n, flux_p = c_n * shape_n, c_p * shape_p
        if self._thermionic is not None:
            self._thermionic_override(u, n, p, d_n, d_p, flux_n, flux_p)
        if self._hall is not None:   # scalar mobility per element (HallTransport): the shapes are the unit terms
            flux_n, flux_p = (flux + part for flux, part in zip((flux_n, flux_p),
                                                                self._hall.face_fluxes((shape_n, shape_p))))
        return flux_n, flux_p

    def _carrier_terms(self, n, p, potentials=None):
        """carrier_models.CarrierTerms of scaled n, p, or None under Boltzmann statistics with full ionisation (the
        classic terms: no per-iteration work). With the density-gradient correction always terms, which hold its
        quantum potentials (N, count): `potentials`, or lambda(n) of the densities."""
        if self.quantum is not None:
            return self.quantum.attach(self.statistics.terms(n, p),
                                       self.quantum.potentials(n, p) if potentials is None else potentials)
        return None if self.statistics.trivial else self.statistics.terms(n, p)

    def _full_terms(self, n, p):
        """_carrier_terms, with plain statistics.terms where those are None (outputs: eta, quasi-Fermi potentials)."""
        terms = self._carrier_terms(n, p)
        return self.statistics.terms(n, p) if terms is None else terms

    def _face_carriers(self, n, p):
        """(n_lo, n_hi, p_lo, p_hi) per face as the Scharfetter-Gummel terms take them: the densities, x tau with a
        local temperature (the carrier pressure n k T)."""
        lo, hi, tau = self.face_lo, self.face_hi, self.statistics.tau
        if tau is not None:
            n, p = n * tau, p * tau
        return n[lo], n[hi], p[lo], p[hi]

    def _sg_arguments(self, u, terms):
        """(d_n, d_p) per face: du + offset_n + dg_n and du - offset_p - dg_p (the same array when both are du); du over
        tau_f with a local temperature."""
        lo, hi = self.face_lo, self.face_hi
        delta = u[hi] - u[lo]
        if self.face_slope is not None:
            delta = delta * self.face_slope
        d_n = delta if self.face_offset_n is None else delta + self.face_offset_n
        d_p = delta if self.face_offset_p is None else delta - self.face_offset_p
        if terms is not None and terms.g_n is not None:
            d_n = d_n + (terms.g_n[hi] - terms.g_n[lo])
            d_p = d_p - (terms.g_p[hi] - terms.g_p[lo])
        return d_n, d_p

    def carrier_storage(self, n, p, terms):
        """(S, dS) (N, 2) of scaled n, p: the stored carriers of each control volume V (n - N_D+), V (p - N_A-) (V =
        cell_area x charge_fraction; full ionisation V n, V p) and their own-carrier derivatives V (1 - dN_D+ / dn),
        V (1 - dN_A- / dp): the small-signal carrier storage M (dopant ionisation instantaneous). Continuity in time is
        dS / dt + F = 0 on the free carrier rows."""
        volume = self.cell_area * self.charge_fraction
        stored, slope = np.empty((self.n_cells, 2)), np.empty((self.n_cells, 2))
        if terms is None or terms.ionized_donors is None:
            stored[:, 0], stored[:, 1] = volume * n, volume * p
            slope[:, 0] = slope[:, 1] = volume
        else:
            stored[:, 0] = volume * (n - terms.ionized_donors)
            stored[:, 1] = volume * (p - terms.ionized_acceptors)
            slope[:, 0] = volume * (1.0 - terms.d_donors_dn)
            slope[:, 1] = volume * (1.0 - terms.d_acceptors_dp)
        return stored, slope

    def _charge(self, n, p, terms):
        """Scaled space charge p - n + N_D+ - N_A- per site (full ionisation: the doping)."""
        if terms is None or terms.ionized_donors is None:
            return p - n + self.doping / self.scale
        return p - n + terms.ionized_donors - terms.ionized_acceptors

    def _recombination(self, n, p, weight=None, terms=None):
        """(R / C_s, dR/dn, dR/dp) of SRH (mid-gap trap) + radiative + Auger recombination, R = (n p - n_i^2 gamma_n
        gamma_p) (1 / (tau_p (n + n_i) + tau_n (p + n_i)) + B + C_n n + C_p p) (gamma: the Fermi-Dirac degeneracy
        factors of `terms`, 1 for Boltzmann: zero at equilibrium); scaled n, p in, times weight (default
        charge_fraction: per control volume; only then with the surface_recombination of its surface). Physical
        float64 products (C ~1e-43 m^6/s stays normal). `light` adds the spontaneous (instead of B) and stimulated
        emission of its active region."""
        scale = self.scale
        electrons, holes, n_i = n * scale, p * scale, self.n_intrinsic
        degeneracy = None if terms is None else terms.degeneracy_product()
        equilibrium = n_i * n_i if degeneracy is None else n_i * n_i * degeneracy
        excess = electrons * holes - equilibrium
        rate, denominator = self._pair_rate(electrons, holes)
        per_volume = weight is None
        weight = self.charge_fraction if per_volume else weight
        recombination = weight * excess * rate
        dexcess_dn, dexcess_dp = holes, electrons
        if degeneracy is not None:   # d(n_i^2 gamma) / d(physical n) = n_i^2 gamma lam_n / C_s
            dexcess_dn = holes - equilibrium * terms.lam_n / scale
            dexcess_dp = electrons - equilibrium * terms.lam_p / scale
        dr_dn = weight * (dexcess_dn * rate - excess * self.lifetime_p / (denominator * denominator)
                          + excess * self.auger_n)
        dr_dp = weight * (dexcess_dp * rate - excess * self.lifetime_n / (denominator * denominator)
                          + excess * self.auger_p)
        if self.light is not None:
            self.light.add_recombination(electrons, holes, excess, (dexcess_dn, dexcess_dp), recombination, dr_dn,
                                         dr_dp, weight)
        recombination = recombination / scale
        if per_volume and self.surfaces is not None:
            self.surfaces.add_recombination(self, n, p, terms, recombination, dr_dn, dr_dp)
        return recombination, dr_dn, dr_dp

    def _pair_rate(self, electrons, holes):
        """(rate [m^3/s], SRH denominator [s/m^3]) of _recombination for physical densities: R = excess x rate."""
        n_i = self.n_intrinsic
        denominator = self.lifetime_p * (electrons + n_i) + self.lifetime_n * (holes + n_i)
        denominator = np.where(self.semiconductor, denominator, 1.0)
        auger = self.auger_n * electrons + self.auger_p * holes
        return 1.0 / denominator + self.radiative + auger, denominator

    def _equilibrium_pair_rate(self, n, p, terms):
        """n_i^2 gamma_n gamma_p x rate / C_s per control volume: d(R / C_s) / d lambda of either quantum potential (the
        equilibrium product falls as exp(-lambda))."""
        rate, _ = self._pair_rate(n * self.scale, p * self.scale)
        return self.charge_fraction * self.n_intrinsic ** 2 * terms.degeneracy_product() * rate / self.scale

    def _site_graph(self):
        """_SiteGraph of the sites and faces (built on first use; faces are fixed at construction)."""
        if self._graph is None:
            self._graph = _SiteGraph(self.face_lo, self.face_hi, self.n_cells)
        return self._graph

    def _pattern(self, layout, components, pinned_rows):
        """The kept _PinnedPattern of (layout, unknown count), rebuilt when the pinned set changed."""
        key = (layout, components * self.n_cells)
        pattern = self._patterns.get(key)
        if pattern is None or not np.array_equal(pattern.pinned_rows, pinned_rows):
            pattern = self._patterns[key] = _PinnedPattern(self._site_graph(), layout, components, pinned_rows)
        return pattern

    def unknown_scale(self, state):
        """Scale of the coupled Newton unknowns of a state for _linear_solve (flat): with relative_carriers
        the reference of their convergence test, 1 elsewhere; None: no scaling."""
        if not self.relative_carriers:
            return None
        scale = np.ones((self.n_cells, self.components))
        reference = state[:, 1:COMPONENTS] + self.carrier_error_floor
        scale[:, 1:COMPONENTS] = np.where(reference > 0.0, reference, 1.0)
        return scale.ravel()

    def _linear_solve(self, values, layout, pinned_rows, rhs, components, unknown_scale=None):
        """(solution, chord) of the sparse system of COO values in `layout` order (pinned rows as identity rows) on the
        kept _PinnedPattern, rows L1-equilibrated, through the linear solver's back end (counted there): real cuDSS /
        MUMPS / PARDISO LU on KEPT_FACTOR_BACK_ENDS, else a real SuperLU (or cusolver_qr) solve; a refusal of the cuDSS
        or PARDISO back end an 'auto' runtime chose switches it to SuperLU (B1b) and the system is solved again there (a
        chosen back end raises). unknown_scale: column scales (the factored system is that of solution / scale). chord =
        (factor, row norms, column scales) for _chord_solve, None on cusolver_qr (QR keeps no factor)."""
        size = rhs.size
        pattern = self._pattern(layout, components, pinned_rows)
        data = pattern.csr_values(values)
        if unknown_scale is not None:
            data *= unknown_scale[pattern.indices]
        row_norm = np.add.reduceat(np.abs(data), pattern.indptr[:-1])   # every row holds an entry
        row_norm = np.where(row_norm > 0.0, row_norm, 1.0)
        data /= row_norm[pattern.slot_rows]   # a take: np.repeat by per-row counts was ~2x slower
        rhs = rhs / row_norm
        # the resonance warning of a frequency_response (solvers.rounding) judges the driven solves, no Newton step: far
        # from the solution carriers change by many orders of magnitude, |x| / |b| ~ 1e19 without a resonance
        driven_residual = self.linear_solver.superlu_residual
        try:
            try:
                solution, factor = self._factor_solve(pattern, data, rhs, components)
            except CUDSS_REFUSALS + HOST_DIRECT_REFUSALS as exc:   # a deferred check at solve_host (a reused plan)
                if not self.linear_solver.fall_back(exc, size):   # B1b: an 'auto' runtime -> SuperLU for good
                    raise
                self.release_kept_factors()
                solution, factor = self._factor_solve(pattern, data, rhs, components)
        except (CudssAccuracyError, HostDirectAccuracyError) as exc:   # probe missed after refinement: not a zero pivot
            raise ValueError(f'{self.label()}: {exc}') from exc
        except RuntimeError as exc:   # SuperLU 'Factor is exactly singular', Cudss- / HostDirectSingularError
            raise ValueError(f'{self.label()}: linear solve of the Newton step failed '
                             f'({type(exc).__name__}: {exc})') from exc
        self.linear_solver.superlu_residual = driven_residual
        back_end = self.linear_solver.back_end
        self.host_factor_bytes = None if back_end in CUDSS_BACK_ENDS else factor.host_bytes
        if unknown_scale is not None:
            solution = solution * unknown_scale
        return solution, (None if back_end == 'cusolver_qr' else (factor, row_norm, unknown_scale))

    @staticmethod
    def _chord_solve(chord, rhs):
        """Solution of the last factorised (equilibrated) Jacobian for a new right-hand side (a chord step: one solve,
        no assembly or factorisation); None when its factor is gone or refuses the solve (the caller factorises)."""
        factor, row_norm, unknown_scale = chord
        if not getattr(factor, 'valid', True):
            return None
        try:
            solution = factor.solve_host(rhs / row_norm)
        except CUDSS_REFUSALS + HOST_DIRECT_REFUSALS:
            return None
        return solution if unknown_scale is None else solution * unknown_scale

    def _factor_solve(self, pattern, data, rhs, components):
        """(solution, factor) of the equilibrated system (CSR data on `pattern`) on the runtime's current back end: a
        real cuDSS / MUMPS / PARDISO LU (the kept factor of this size refactorised in place), a real host SuperLU or
        cusolver_qr on the grid."""
        size = rhs.size
        self.linear_solver.hint_unknowns(self.components * self.n_cells)   # the coupled size, also for the Poisson LU
        back_end = self.linear_solver.back_end
        if back_end in KEPT_FACTOR_BACK_ENDS:
            previous = self._kept_factors.pop(size, None)
            # values on the canonical pattern (identity-matched): no host CSR canonicalising / asymmetry check per step;
            # defer_check: a refactorisation on the kept plan / analysis skips its probe solve, the Newton solve below is
            # the check (an accuracy refusal then comes from solve_host: _linear_solve handles it as at the factorisation)
            factor = self.linear_solver.factorize_values(data, pattern.indptr, pattern.indices, real=True,
                                                         previous=previous, defer_check=True)
            if self.linear_solver.back_end in KEPT_FACTOR_BACK_ENDS:
                self._kept_factors[size] = factor
            else:   # B1b: factorize_values of an 'auto' runtime fell back to SuperLU: free every cuDSS factor
                if previous is not None:
                    previous.release()
                self.release_kept_factors()
            return factor.solve_host(rhs), factor
        if back_end == 'scipy_splu':
            factor = self.linear_solver.factorize_host(pattern.host_csr(data), real=True)
            return factor.solve_host(rhs), factor
        if back_end != 'cusolver_qr':   # a new back end with a kept factor joins KEPT_FACTOR_BACK_ENDS
            raise ValueError(f"{self.label()}: no Newton solve path for the 'linear' back end {back_end!r}")
        import cupy as cp
        import cupyx.scipy.sparse
        grid_x, grid_y = self._qr_grid(components)
        matrix = cupyx.scipy.sparse.csr_matrix(
            (cp.asarray(data), cp.asarray(pattern.indices), cp.asarray(pattern.indptr)), shape=(size, size))
        factor = self.linear_solver.factorize(matrix, grid_x, grid_y, False, False)
        return cp.asnumpy(factor.solve(cp.asarray(rhs))), factor

    def release_kept_factors(self, unknowns=None) -> None:
        """Free the kept cuDSS / MUMPS / PARDISO factor of the system of `unknowns` unknowns (n_cells: the Poisson one;
        None: all)."""
        sizes = list(self._kept_factors) if unknowns is None else [unknowns]
        for size in sizes:
            factor = self._kept_factors.pop(size, None)
            if factor is not None:
                factor.release()

    # --- outputs --------------------------------------------------------------------

    def _face_fluxes(self):
        """Physical face terms (T_n, T_p) [1/(m s) per unit z length; 1/s per ring in (r, z); 1/s in 3D] of the last
        state (SG, thermionic emission on its faces): the electron current out of the lower site is -q T_n, the hole
        current q T_p."""
        state = self._require_state()
        return self._carrier_fluxes(state[:, 0], state[:, 1] * self.scale, state[:, 2] * self.scale,
                                    self._carrier_terms(state[:, 1], state[:, 2]))

    def face_arguments(self):
        """(d_n, d_p) per face of the last state (the SG arguments of _sg_arguments)."""
        state = self._require_state()
        return self._sg_arguments(state[:, 0], self._carrier_terms(state[:, 1], state[:, 2]))

    def site_outputs(self) -> dict:
        """{name: per-site float64} of the last state: V, N, P, phi_n, phi_p [V], the band edges E_c, E_v [eV] (0 off the
        semiconductor, and everywhere when the models read no density of states: CarrierModels.needs_densities_of_states)
        and the space-charge density rho / q = P - N + N_D+ - N_A- [1/m^3] (0 off the semiconductor); with the
        density-gradient correction also Lambda_n, Lambda_p [eV] (0 for a carrier without it): the carriers see E_c +
        Lambda_n and E_v - Lambda_p."""
        state = self._require_state()
        u = state[:, 0]
        terms = self._full_terms(state[:, 1], state[:, 2])
        semiconductor = self.semiconductor
        phi_n, phi_p = self.statistics.quasi_fermi(u, terms)
        psi = u * self.vt
        if self.site_temperature is not None:
            band_c = np.where(semiconductor, -psi - self.vt * self.statistics.shift_n, 0.0)
            band_v = np.where(semiconductor, -psi + self.vt * self.statistics.shift_p, 0.0)
        elif self.models.needs_densities_of_states or self.absolute_bands:
            band_c = np.where(semiconductor, -psi - self.vt * self.statistics.band_n, 0.0)
            band_v = np.where(semiconductor, -psi + self.vt * self.statistics.band_p, 0.0)
        else:
            band_c = band_v = np.zeros(self.n_cells)
        charge = np.where(semiconductor, self._charge(state[:, 1], state[:, 2], terms) * self.scale, 0.0)
        outputs = {'V': psi, 'N': state[:, 1] * self.scale, 'P': state[:, 2] * self.scale, 'phi_n': phi_n * self.vt,
                   'phi_p': phi_p * self.vt, 'E_c': band_c, 'E_v': band_v, 'charge_density': charge}
        if self.quantum is not None:
            outputs.update({'Lambda_n': terms.potential_n * self.vt, 'Lambda_p': terms.potential_p * self.vt})
        return outputs

    def contact_currents(self, index):
        """(electron, hole) current [A/m per unit z length; A of the whole ring in (r, z)] flowing out of ohmic contact
        `index` into the domain: the continuity reaction of its held sites (faces to other sites + their volume (R - G);
        the latter is 0 for tensor cells, which hold equilibrium and get no generation)."""
        state = self._require_state()
        flux_n, flux_p = self._face_fluxes()
        member = self.contact_cells & (self.contact_index == index)
        out_of_lo = member[self.face_lo] & ~member[self.face_hi]
        out_of_hi = member[self.face_hi] & ~member[self.face_lo]
        # per control volume, / C_s
        recombination, _, _ = self._recombination(state[:, 1], state[:, 2],
                                                  terms=self._carrier_terms(state[:, 1], state[:, 2]))
        volume_source = float(np.sum(self.cell_area[member] * (recombination[member] * self.scale
                                                                - self.generation[member])))
        lagged_n = lagged_p = 0.0   # non-local tunnelling electrons / holes placed in a held site (lagged sources)
        if self._lagged_sources is not None:
            lagged_n, lagged_p = (float(value) * self.scale for value in np.sum(self._lagged_sources[member], axis=0))
        electron = -ELEMENTARY_CHARGE * (float(np.sum(flux_n[out_of_lo])) - float(np.sum(flux_n[out_of_hi]))
                                         + volume_source - lagged_n)
        hole = ELEMENTARY_CHARGE * (float(np.sum(flux_p[out_of_lo])) - float(np.sum(flux_p[out_of_hi]))
                                    + volume_source - lagged_p)
        return electron, hole

    def heat_power(self, radiative_escape=0.0, peltier=False):
        """(heat [W/m per unit z length; W of the ring / in 3D] per site, escaping light [W/m; W]) of the last state:
        the steady energy balance of each control volume,
            H = J_n . grad E_Fn / q + J_p . grad E_Fp / q + (R - G)(E_Fn - E_Fp),   E_F = -q phi,
        per face q (T_n (phi_n,hi - phi_n,lo) + T_p (phi_p,lo - phi_p,hi)) (T: the particle face terms lo -> hi, the
        currents of the continuity rows), half to each site, plus each row's volume term. The sum over the sites is the
        terminal power sum(I V) exactly (summation by parts with the continuity rows). radiative_escape: fraction of
        the net radiative recombination that leaves as light, q (phi_p - phi_n) per pair; the region of `light` has
        its own balance instead (light_emission.LightEmission.light_leaving: h nu per photon). peltier: minus the
        divergence of Pi_n J_n + Pi_p J_p, Pi_n,p = -+(k T / q)(5/2 - eta) (carrier_models header; face means): moves
        heat between the sites, its sum is 0; needs absolute_bands or a local temperature."""
        state = self._require_state()
        u, scale = state[:, 0], self.scale
        terms = self._full_terms(state[:, 1], state[:, 2])
        phi_n, phi_p = (phi * self.vt for phi in self.statistics.quasi_fermi(u, terms))
        flux_n, flux_p = self._face_fluxes()
        lo, hi, cells = self.face_lo, self.face_hi, self.n_cells
        faces = 0.5 * (flux_n * (phi_n[hi] - phi_n[lo]) + flux_p * (phi_p[lo] - phi_p[hi]))
        heat = np.bincount(lo, faces, cells) + np.bincount(hi, faces, cells)
        carrier_terms = self._carrier_terms(state[:, 1], state[:, 2])
        recombination, _, _ = self._recombination(state[:, 1], state[:, 2], terms=carrier_terms)
        source = self.cell_area * (recombination * scale - self.generation)   # net pairs lost per s
        field = self._field_source(u, state[:, 1], state[:, 2], carrier_terms)
        if field is not None:
            source = source + field * scale
        split = phi_p - phi_n
        heat += source * split
        if self.surfaces is not None and self.surfaces.traps is not None:   # each capture at its own Fermi level
            traps = self.surfaces.traps
            _, captured_n, captured_p, _, _, _ = traps.evaluate(self, u, state[:, 1], state[:, 2], carrier_terms,
                                                                self.state_trap_time, slopes=False)
            cells = traps.cells
            heat[cells] += self.cell_area[cells] * scale * (phi_p[cells] * captured_p - phi_n[cells] * captured_n)
        if self._lagged_sources is not None:   # non-local tunnelling: electrons and holes appear at different sites
            heat += scale * (phi_n * self._lagged_sources[:, 0] - phi_p * self._lagged_sources[:, 1])
        light = 0.0
        if self.light is not None:   # the photon energy of the active region that leaves (radiative is 0 there)
            leaving = self.light.light_leaving(self, state, carrier_terms)
            heat -= leaving
            light = ELEMENTARY_CHARGE * float(np.sum(leaving))
        if radiative_escape > 0.0:
            degeneracy = terms.degeneracy_product()
            equilibrium = self.n_intrinsic ** 2 * (1.0 if degeneracy is None else degeneracy)
            pairs = self.cell_area * self.charge_fraction * self.radiative * (
                state[:, 1] * state[:, 2] * scale * scale - equilibrium)
            escaping = radiative_escape * pairs * split
            heat -= escaping
            light += ELEMENTARY_CHARGE * float(np.sum(escaping))
        if peltier:
            if not (self.site_temperature is not None or self.absolute_bands or self.models.needs_densities_of_states):
                raise ValueError(f'{self.label()}: the Peltier heat needs the densities of states (absolute_bands)')
            tau = 1.0 if self.statistics.tau is None else self.statistics.tau
            carried_n = self.vt * tau * (2.5 - terms.eta_n)   # |Pi_n|, Pi_p [V]
            carried_p = self.vt * tau * (2.5 - terms.eta_p)
            heat -= _face_sum(lo, hi, 0.5 * (flux_n * (carried_n[lo] + carried_n[hi])
                                             + flux_p * (carried_p[lo] + carried_p[hi])), cells)
        return ELEMENTARY_CHARGE * heat, light

    def storage_power(self, rate):
        """(power [W/m; W], its magnitude scale) that the carriers and the field take up in the last state's transient
        step, rate = dS/dt (N, 2) of it (scaled, carrier_storage): -q sum(phi_n dS_n/dt - phi_p dS_p/dt). Summation by
        parts with the continuity rows dS/dt + F = 0: sum(heat_power) = sum(V I) over the contacts' conduction currents
        (storage of the held cells included) - storage_power exactly (the free energy: reversible, 0 over a cycle)."""
        state = self._require_state()
        terms = self._full_terms(state[:, 1], state[:, 2])
        phi_n, phi_p = (phi * self.vt for phi in self.statistics.quasi_fermi(state[:, 0], terms))
        parts_n, parts_p = phi_n * rate[:, 0], phi_p * rate[:, 1]
        charge = ELEMENTARY_CHARGE * self.scale
        return (charge * float(np.sum(parts_p) - np.sum(parts_n)),
                charge * float(np.sum(np.abs(parts_n)) + np.sum(np.abs(parts_p))))

    def storage_heat(self, rate):
        """Reversible heat [W/m; W] per site of the carriers that accumulate at rate dS/dt (N, 2) (scaled): each brings
        k T (5/2 - eta) with the Peltier heat and keeps the internal energy k T (3/2 - eta) above its Fermi level,
        H = -k T (3/2 - eta_n) dS_n/dt - k T (3/2 - eta_p) dS_p/dt (Boltzmann carriers; belongs to
        heat_power(peltier=True)). Left out: the carriers' heat capacity 3/2 k n dT/dt and the ionisation energy of the
        dopants."""
        state = self._require_state()
        terms = self._full_terms(state[:, 1], state[:, 2])
        thermal = self.vt * (1.0 if self.statistics.tau is None else self.statistics.tau)
        heat = thermal * ((1.5 - terms.eta_n) * rate[:, 0] + (1.5 - terms.eta_p) * rate[:, 1])
        return -ELEMENTARY_CHARGE * self.scale * np.where(self.semiconductor, heat, 0.0)

    def terminal_power(self):
        """(sum(I V) over the ohmic contacts, its round-off scale) [W/m per unit z length; W of the ring / in 3D] of the
        last state: the power the contacts deliver, and the gross contact currents x the largest voltage difference."""
        voltages = self._converged['voltages'][:len(self.contact_names)]
        if not voltages.size:
            return 0.0, 0.0
        currents = [sum(self.contact_currents(index)) for index in range(voltages.size)]
        gross = [self.contact_current_gross(index) for index in range(voltages.size)]
        return float(np.dot(currents, voltages)), float(np.sum(gross) * (np.max(voltages) - np.min(voltages)))

    def contact_current_gross(self, index):
        """Gross [A/m; A in (r, z)] of contact `index`'s currents: q x the summed magnitudes of the SG drift and
        diffusion parts of its boundary faces + its volume terms (>= |electron| + |hole|); near equilibrium the net
        currents cancel to roundoff of this (the conservation check's scale)."""
        state = self._require_state()
        n, p = state[:, 1] * self.scale, state[:, 2] * self.scale
        terms = self._carrier_terms(state[:, 1], state[:, 2])
        member = self.contact_cells & (self.contact_index == index)
        boundary = member[self.face_lo] != member[self.face_hi]
        d_n, d_p = self._sg_arguments(state[:, 0], terms)
        (bn_plus, bn_minus), (bp_plus, bp_minus) = sg_bernoulli(d_n[boundary], d_p[boundary])
        c_n, c_p, _, _ = self._face_coefficients(state[:, 0])
        n_lo, n_hi, p_lo, p_hi = (values[boundary] for values in self._face_carriers(n, p))
        gross_n = np.abs(c_n[boundary]) * (n_lo * bn_minus + n_hi * bn_plus)
        gross_p = np.abs(c_p[boundary]) * (p_lo * bp_plus + p_hi * bp_minus)
        if self._thermionic is not None:   # Schottky faces: the two thermionic flux directions
            selected = np.flatnonzero(boundary)
            for carrier, (gross, carriers, argument) in enumerate(((gross_n, n, d_n), (gross_p, p, d_p))):
                faces, forward, backward, *_ = self._thermionic_sides(carrier, state[:, 0], argument)
                position = np.full(boundary.size, -1)
                position[faces] = np.arange(faces.size)
                hit = position[selected] >= 0
                chosen = position[selected[hit]]
                face = faces[chosen]
                gross[hit] = (forward[chosen] * carriers[self.face_lo[face]]
                              + backward[chosen] * carriers[self.face_hi[face]])
        recombination, _, _ = self._recombination(state[:, 1], state[:, 2], terms=terms)
        volume = np.sum(self.cell_area[member] * (np.abs(recombination[member]) * self.scale
                                                  + np.abs(self.generation[member])))
        if self._lagged_sources is not None:
            volume = volume + 0.5 * np.sum(np.abs(self._lagged_sources[member])) * self.scale
        return ELEMENTARY_CHARGE * float(np.sum(gross_n) + np.sum(gross_p) + 2.0 * volume)

    def gate_charge(self, index):
        """Free charge [C/m per unit z length; C of the whole ring in (r, z)] on gate `index`: the D flux out of its
        sites (Gauss), D with the polarisation of the elements at the gate."""
        state = self._require_state()
        psi = state[:, 0] * self.vt
        flux = self.poisson_conductance * (psi[self.face_lo] - psi[self.face_hi])
        member = self.gate_cells & (self.gate_index == index)
        out_of_lo = member[self.face_lo] & ~member[self.face_hi]
        out_of_hi = member[self.face_hi] & ~member[self.face_lo]
        bound = 0.0 if self.bound_charge is None else float(np.sum(self.bound_charge[member]))
        return float(np.sum(flux[out_of_lo])) - float(np.sum(flux[out_of_hi])) - bound

    def surface_totals(self) -> dict:
        """SurfaceStates.totals of the last state ({} without surface features)."""
        state = self._require_state()
        if self.surfaces is None:
            return {}
        return self.surfaces.totals(self, state[:, 0], state[:, 1], state[:, 2],
                                    self._carrier_terms(state[:, 1], state[:, 2]))

    def bulk_trap_fields(self) -> dict:
        """SurfaceStates.bulk_fields of the last state ({} without bulk_traps)."""
        self._require_state()
        return self.surfaces.bulk_fields(self, self.trap_occupation) if self.bulk_trap_features else {}

    def _require_state(self):
        if self._state is None:
            raise RuntimeError(f'{self.label()}: no solve yet')
        return self._state


class DriftDiffusionSystem(DriftDiffusionCore):
    """Drift-diffusion on the window cells of a tensor mesh (flat index i * wy + j; interior x faces then y faces): face
    geometry, held cells (ohmic contacts, gates), doping and set_inputs; the Newton core in DriftDiffusionCore."""

    # x faces and y faces each tile the window once with their edge volumes (face distance x face area), so the
    # edge-based field-driven terms are exact for fields / currents along a grid axis
    supports_field_generation = True
    supports_interface_emission = True   # a material interface lies on cell faces (3D: inherited)
    supports_light_emission = True
    supports_density_gradient = True     # needs insulators that end on cell faces, and face widths

    def __init__(self, dx_window, dy_window, label, tolerance=1e-8, max_newton_iterations=50, max_bias_step=0.1,
                 axisymmetric=False, linear_solver=None):
        super().__init__(label, tolerance, max_newton_iterations, max_bias_step, linear_solver)
        self.dx = np.asarray(dx_window, dtype=np.float64)
        self.dy = np.asarray(dy_window, dtype=np.float64)
        self.shape = (self.dx.size, self.dy.size)
        self.n_cells = self.dx.size * self.dy.size
        # (r, z): x = r from the window's x_lo edge (the axis); face areas, widths and exact ring volumes from the
        # core.metric WindowMetric (as the DiffusionSystem)
        self.axisymmetric = bool(axisymmetric)
        self.metric = window_metric(self.dx, self.dy, CARTESIAN, self.axisymmetric)
        # cell area [m^2] per unit z length, or ring volume [m^3] when axisymmetric
        self.cell_area = self.metric.volume.full().ravel()
        self._build_faces()
        self._allocate_cell_inputs()

    def _allocate_cell_inputs(self):
        """Per-cell feature inputs (doping, Auger, saturation, held cells), once n_cells is known."""
        self.doping_parts = np.zeros((2, self.n_cells))   # N_D, N_A [1/m^3] of the doping features (summed)
        self.auger = np.zeros((2, self.n_cells))   # Auger C_n, C_p [m^6/s] of the auger_recombination features
        self.saturation_inputs = np.zeros((4, self.n_cells))   # field_dependent_mobility v_sat,n / _p, beta_n / _p
        self.contact_index = np.full(self.n_cells, -1, dtype=np.int64)   # ohmic contact holding a cell, -1 none
        self.gate_index = np.full(self.n_cells, -1, dtype=np.int64)

    # --- setup ------------------------------------------------------------------

    def _qr_grid(self, components):
        """The interleaved unknowns as a (wx, components * wy) grid (a valid index order of cusolver_qr)."""
        wx, wy = self.shape
        return wx, components * wy

    def _build_faces(self):
        """Interior x faces then y faces: lower / upper cell, face length (ring face area when axisymmetric), the two
        cell widths along the normal."""
        wx, wy = self.shape
        index = np.arange(self.n_cells).reshape(wx, wy)
        self.n_x_faces = (wx - 1) * wy
        self.face_lo = np.concatenate([index[:-1, :].ravel(), index[:, :-1].ravel()])
        self.face_hi = np.concatenate([index[1:, :].ravel(), index[:, 1:].ravel()])
        metric = self.metric
        x_length, y_length = metric.x_length.full(), metric.y_length.full()   # physical cell widths
        self.face_length = np.concatenate([metric.x_face_area.full()[1:-1, :].ravel(),
                                           metric.y_face_area.full()[:, 1:-1].ravel()])
        self.face_width_lo = np.concatenate([x_length[:-1, :].ravel(), y_length[:, :-1].ravel()])
        self.face_width_hi = np.concatenate([x_length[1:, :].ravel(), y_length[:, 1:].ravel()])
        self.face_distance = 0.5 * (self.face_width_lo + self.face_width_hi)
        self.face_axis = (np.arange(self.face_lo.size) >= self.n_x_faces).astype(np.int64)   # 0 x, 1 y

    def add_doping(self, donors, acceptors):
        """Add N_D and N_A [1/m^3] (flat window arrays, 0 outside the feature)."""
        self.doping_parts[0] += np.asarray(donors, dtype=np.float64)
        self.doping_parts[1] += np.asarray(acceptors, dtype=np.float64)

    def clear_doping(self):
        """Doping 0 everywhere (DriftDiffusionPhysics.set_doping adds every feature again)."""
        self.doping_parts[...] = 0.0

    def set_auger(self, mask, electron_coefficient, hole_coefficient):
        """Auger coefficients C_n, C_p [m^6/s] on the flat window mask (a later feature takes shared cells)."""
        self.auger[:, np.asarray(mask, dtype=bool)] = np.array([[electron_coefficient], [hole_coefficient]],
                                                               dtype=np.float64)

    def add_contact(self, name, mask, voltage) -> int:
        """Hold the semiconductor cells of the flat window mask as an ohmic contact at `voltage` [V]; returns its index
        (a later contact or gate takes shared cells)."""
        index = len(self.contact_names)
        self.contact_names.append(name)
        self.contact_voltages.append(float(voltage))
        self.contact_index[mask] = index
        self.gate_index[mask] = -1
        return index

    def add_gate(self, name, mask, voltage, work_function_difference) -> int:
        """Hold psi = voltage - work_function_difference [V] on the (insulating) cells of the flat window mask."""
        index = len(self.gate_names)
        self.gate_names.append(name)
        self.gate_voltages.append(float(voltage))
        self.gate_offsets.append(float(work_function_difference))
        self.gate_index[mask] = index
        self.contact_index[mask] = -1
        return index

    def set_inputs(self, materials, generation, thermal_voltage):
        """Per-solve inputs: materials {schema array: flat window float64}, generation [1/(m^3 s)] (flat) and V_T [V];
        ValueError for invalid material values or held regions."""
        self.vt = float(thermal_voltage)
        n_intrinsic = materials['n_intrinsic']
        semiconductor = n_intrinsic > 0.0
        if not semiconductor.any():
            raise ValueError(f'{self.label()}: no window cell has n_intrinsic > 0 (assign a semiconductor material)')
        for name in ('mobility_n', 'mobility_p', 'radiative_recombination'):
            if np.any(materials[name][semiconductor] < 0.0):
                raise ValueError(f'{self.label()}: {name} must be >= 0 in every semiconductor cell')
        for name in ('lifetime_n', 'lifetime_p'):
            if not np.all(materials[name][semiconductor] > 0.0):
                raise ValueError(f'{self.label()}: {name} must be > 0 in every semiconductor cell')
        self.semiconductor = semiconductor
        self.charge_fraction = semiconductor.astype(np.float64)   # a cell is wholly semiconductor or insulator
        temperature = self._checked_lattice_temperature(self.lattice_temperature, semiconductor)
        self._set_bands(materials, semiconductor, temperature)
        if self.quantum_model is not None:
            self.quantum_masses = {name: materials.get(name) for name in self.quantum_model.required_arrays()}
        self.donors, self.acceptors = self.doping_parts.copy()
        self.contact_cells = (self.contact_index >= 0) & semiconductor
        self.gate_cells = self.gate_index >= 0
        for index, name in enumerate(self.contact_names):
            if not np.any(self.contact_cells & (self.contact_index == index)):
                raise ValueError(f"{self.label()}: ohmic contact '{name}' holds no semiconductor cell (n_intrinsic > 0); "
                                 'select cells of a semiconductor material')
        for index, name in enumerate(self.gate_names):
            if np.any(semiconductor & (self.gate_index == index)):
                raise ValueError(f"{self.label()}: gate '{name}' selects semiconductor cells (n_intrinsic > 0); a gate "
                                 'is an electrode on an insulator (use an ohmic contact on a semiconductor)')

        lo, hi = self.face_lo, self.face_hi
        length, width_lo, width_hi = self.face_length, self.face_width_lo, self.face_width_hi
        # eps0 eps_dc of each face's axis (eps_dc_xx / _yy / _zz) in both cells
        permittivity = EPS0 * np.stack([materials[name] for name in PERMITTIVITY_ARRAYS[:len(self.shape)]])
        self.site_permittivity = permittivity   # (axes, cells) [F/m]: the tunnelling path profiles' face potentials
        eps_lo, eps_hi = permittivity[self.face_axis, lo], permittivity[self.face_axis, hi]
        gate_lo, gate_hi = self.gate_cells[lo], self.gate_cells[hi]
        # gates are ideal conductors: their potential sits on their faces (free half cell only), as potential terminals
        self.poisson_conductance = np.where(
            gate_lo & ~gate_hi, 2.0 * eps_hi * length / width_hi,
            np.where(gate_hi & ~gate_lo, 2.0 * eps_lo * length / width_lo,
                     _series_conductance(eps_lo, eps_hi, width_lo, width_hi, length)))   # F/m (F per ring in (r, z))
        self.bound_charge = self._polarization_charge(materials, eps_lo, eps_hi, gate_lo, gate_hi)
        mobility_n, mobility_p = self._law_mobilities(materials, semiconductor, temperature)
        mobility_n, mobility_p = self._mobility_overrides(mobility_n, mobility_p, self.donors + self.acceptors,
                                                          semiconductor, temperature=temperature)
        # SG face coefficients d = D_face L / h [m^2/s] (D = mu V_T, half-cell harmonic mean of the two mobilities)
        self.carrier_n = self.vt * _series_conductance(mobility_n[lo], mobility_n[hi], width_lo, width_hi, length)
        self.carrier_p = self.vt * _series_conductance(mobility_p[lo], mobility_p[hi], width_lo, width_hi, length)
        # field_dependent_mobility: mu0 = c / (V_T L / d) on a face of uniform mobility, E = V_T |du| / d
        self.site_saturation = np.where(semiconductor, self.saturation_inputs, 0.0)
        self.face_mobility_weight = self.face_length / self.face_distance
        self.face_field_length = self.face_distance
        self.lifetime_n = np.where(semiconductor, materials['lifetime_n'], 1.0)
        self.lifetime_p = np.where(semiconductor, materials['lifetime_p'], 1.0)
        self.radiative = np.where(semiconductor, materials['radiative_recombination'], 0.0)
        self.auger_n, self.auger_p = np.where(semiconductor, self.auger, 0.0)
        self.generation = np.where(semiconductor & ~self.contact_cells, np.asarray(generation, dtype=np.float64), 0.0)
        self._finish_inputs()

    def _polarization_charge(self, materials, eps_lo, eps_hi, gate_lo, gate_hi):
        """Bound charge [C/m; C] per cell of the pyroelectric polarisation, None without one. D continuous across a face
        of two half cells in series: D L = G (psi_lo - psi_hi) + P_f L with P_f the mean of both P by their voltage
        shares w / 2 eps (a gate: the free half cell's P); the cells' bound charge is -+P_f L, its sum 0."""
        polarization = self._pyroelectric_polarization(materials, len(self.shape))
        if polarization is None:
            return None
        lo, hi, axis = self.face_lo, self.face_hi, self.face_axis
        share_lo = np.where(gate_lo, 0.0, self.face_width_lo / eps_lo)
        share_hi = np.where(gate_hi, 0.0, self.face_width_hi / eps_hi)
        total = share_lo + share_hi
        flux = self.face_length * ((share_lo * polarization[axis, lo] + share_hi * polarization[axis, hi])
                                   / np.where(total > 0.0, total, 1.0))
        return np.bincount(hi, flux, self.n_cells) - np.bincount(lo, flux, self.n_cells)

    def site_generation(self, generation):
        """Per-site generation [1/(m^3 s)] of a flat window array as set_inputs takes it (free semiconductor cells only;
        transient generation waveforms)."""
        return np.where(self.semiconductor & ~self.contact_cells, np.asarray(generation, dtype=np.float64), 0.0)

    def _surface_facets(self, mask, outer):
        """(site, other, area, share) of the surface pieces of a feature mask (surface_states header): the faces between
        a selected semiconductor cell and an insulator (only the selected ones when the mask holds any), and with
        `outer` the selected cells' outer window faces (other -1) that are no mirror plane."""
        semiconductor, lo, hi = self.semiconductor, self.face_lo, self.face_hi
        chosen, insulator = mask & semiconductor, ~semiconductor
        if np.any(mask & insulator):
            insulator = mask & insulator
        sites, others, areas, shares = [], [], [], []
        for own, other, width, other_width in ((lo, hi, self.face_width_lo, self.face_width_hi),
                                               (hi, lo, self.face_width_hi, self.face_width_lo)):
            faces = np.flatnonzero(chosen[own] & insulator[other])
            own, other, axis = own[faces], other[faces], self.face_axis[faces]
            near = self.site_permittivity[axis, own] / width[faces]
            far = self.site_permittivity[axis, other] / other_width[faces]
            sites.append(own)
            others.append(other)
            areas.append(self.face_length[faces])
            shares.append(near / (near + far))
        if outer:
            for face, (cells, area) in self._outer_faces().items():
                selected = chosen[cells] & (face not in self.mirror_faces)
                sites.append(cells[selected])
                others.append(np.full(int(np.count_nonzero(selected)), -1))
                areas.append(area[selected])
                shares.append(np.ones(int(np.count_nonzero(selected))))
        return tuple(np.concatenate(parts) for parts in (sites, others, areas, shares))

    def _outer_faces(self) -> dict:
        """{window face name: (flat cells, face areas)} of the outer window faces."""
        index = np.arange(self.n_cells).reshape(self.shape)
        x_area, y_area = self.metric.x_face_area.full(), self.metric.y_face_area.full()
        return {'x_lo': (index[0], x_area[0]), 'x_hi': (index[-1], x_area[-1]),
                'y_lo': (index[:, 0], y_area[:, 0]), 'y_hi': (index[:, -1], y_area[:, -1])}

    # --- outputs --------------------------------------------------------------------

    def outputs(self) -> dict:
        """{field: window-shaped float64} of the last solve: V, N, P, E, J (total, electron, hole; x, y and in 3D z),
        quasi-Fermi potentials, band edges, net doping, space charge (ionised dopants) and recombination (0 outside the
        free semiconductor cells)."""
        state = self._require_state()
        shape = self.shape
        sites = self.site_outputs()
        psi = sites['V']
        flux_n, flux_p = self._face_fluxes()
        lo, hi = self.face_lo, self.face_hi
        current_n = -ELEMENTARY_CHARGE * flux_n / self.face_length    # A/m^2 along +axis (lower -> upper cell)
        current_p = ELEMENTARY_CHARGE * flux_p / self.face_length
        field = -(psi[hi] - psi[lo]) / self.face_distance
        recombination, _, _ = self._recombination(state[:, 1], state[:, 2],
                                                  terms=self._carrier_terms(state[:, 1], state[:, 2]))
        free = self.semiconductor & ~self.contact_cells
        recombination = recombination * self.scale
        # + tunnelling (band-to-band local and non-local, trap-assisted excess) - impact ionisation (net)
        if self._has_field_source() or self._lagged_sources is not None:
            recombination = recombination + self.field_generation()
        outputs = {name: sites[name] for name in ('V', 'N', 'P', 'phi_n', 'phi_p', 'E_c', 'E_v')}
        if self.quantum is not None:
            outputs.update({name: sites[name] for name in QUANTUM_FIELDS})
        if self.geiger is not None:
            outputs.update(self.geiger.report.fields())
        trapped = self.bulk_trap_fields()
        outputs.update(trapped)
        outputs.update({'net_doping': self.doping,
                        'space_charge': ELEMENTARY_CHARGE * sites['charge_density'] + trapped.get('trapped_charge', 0.0),
                        'recombination': np.where(free, recombination, 0.0)})
        outputs = {name: values.reshape(shape) for name, values in outputs.items()}
        for axis, field_part, electron_part, hole_part in zip('xyz', self._face_average(field),
                                                              self._face_average(current_n),
                                                              self._face_average(current_p)):
            outputs[f'E_{axis}'], outputs[f'Jn_{axis}'], outputs[f'Jp_{axis}'] = field_part, electron_part, hole_part
            outputs[f'J_{axis}'] = electron_part + hole_part
        return outputs

    def _face_average(self, face_values):
        """Cell-centre components per axis: the mean of each cell's two faces along the axis (outer faces carry 0); the
        faces of axis a are the a-th block of face_values, C order of the window shape with one cell fewer along a."""
        dimensions = len(self.shape)
        components, start = [], 0
        for axis in range(dimensions):
            face_shape = tuple(count - (other == axis) for other, count in enumerate(self.shape))
            stop = start + math.prod(face_shape)
            faces = face_values[start:stop].reshape(face_shape)
            start = stop
            lower = tuple(slice(None, -1) if other == axis else slice(None) for other in range(dimensions))
            upper = tuple(slice(1, None) if other == axis else slice(None) for other in range(dimensions))
            centre = np.zeros(self.shape)
            centre[lower] += faces
            centre[upper] += faces
            components.append(0.5 * centre)
        return tuple(components)


def _face_sum(lo, hi, face_values, n_cells):
    """Per-cell sum of a face term entering the lower cell with + and the upper cell with -."""
    return np.bincount(lo, face_values, n_cells) - np.bincount(hi, face_values, n_cells)


def _log_damped(delta):
    """sign(d) log(1 + |d|): Newton potential update limited to logarithmic growth (in V_T units)."""
    return np.sign(delta) * np.log1p(np.abs(delta))


class _SiteGraph:
    """Scalar CSR pattern of the site graph (every site and its face neighbours, columns ascending): the position of
    each face's two entries and of each site's diagonal within their rows, which _PinnedPattern expands per unknown
    component. One face per pair of different sites."""

    def __init__(self, face_lo, face_hi, n_sites):
        lo, hi = np.asarray(face_lo, dtype=np.int64), np.asarray(face_hi, dtype=np.int64)
        n_faces = lo.size
        sites = np.arange(n_sites, dtype=np.int64)
        rows = np.concatenate([lo, hi, sites])
        keys = rows * n_sites + np.concatenate([hi, lo, sites])
        order = np.argsort(keys)
        if np.any(lo == hi) or np.any(np.diff(keys[order]) == 0):
            raise ValueError('drift_diffusion: every face must join two different sites, at most one face per pair')
        rank = np.empty(keys.size, dtype=np.int64)
        rank[order] = np.arange(keys.size)
        self.row_counts = np.bincount(rows, minlength=n_sites)   # face neighbours + 1 per site
        position = rank - (np.cumsum(self.row_counts) - self.row_counts)[rows]   # column rank within the row
        self.lo_hi, self.hi_lo = position[:n_faces], position[n_faces:2 * n_faces]
        self.diagonal = position[2 * n_faces:]
        self.face_lo, self.face_hi, self.n_sites = lo, hi, int(n_sites)


class _PinnedPattern:
    """Canonical CSR pattern (sorted, no duplicates, explicit zeros kept) of a Newton system with the pinned rows as
    identity rows, built once per pinned set by expanding the _SiteGraph per unknown component (no sort of the COO
    entries): the CSR slot of every COO value of the block layout (values of pinned rows go to the dummy slot nnz), so
    a Newton step only sums its values by one bincount. A free row (site s, component a) holds, per scalar column c of
    s in ascending order, the components the layout couples a to: of a face neighbour when c != s, of s itself when
    c == s."""

    def __init__(self, graph, layout, components, pinned_rows):
        self.pinned_rows = np.array(pinned_rows, dtype=bool)
        n_sites = graph.n_sites
        self.size = n_sites * components
        if any(_SITE in (side, column_side) and side != column_side for side, _, column_side, _ in layout):
            raise ValueError('_PinnedPattern: a site block couples a site with itself only')
        free = ~self.pinned_rows.reshape(n_sites, components)
        # column components of a face neighbour / of the own site per row component (ascending = CSR column order)
        neighbour = [sorted({b for side, a, column_side, b in layout if a == row and side != column_side})
                     for row in range(components)]
        own = [sorted({b for side, a, column_side, b in layout if a == row and side == column_side})
               for row in range(components)]
        neighbour_width = np.array([len(columns) for columns in neighbour], dtype=np.int64)
        own_width = np.array([len(columns) for columns in own], dtype=np.int64)
        degree = graph.row_counts - 1
        self.row_counts = np.where(free, degree[:, None] * neighbour_width + own_width, 1).ravel()
        if np.any(self.row_counts == 0):
            raise ValueError('_PinnedPattern: a free row without entries')
        indptr = np.concatenate([[0], np.cumsum(self.row_counts)])
        self.nnz = int(indptr[-1])
        start = indptr[:-1].reshape(n_sites, components)
        diagonal = graph.diagonal

        def neighbour_slots(row, sites, positions):
            """Slot of the first column of the face neighbour at scalar `positions` in the rows (sites, row)."""
            wider = (own_width[row] - neighbour_width[row]) * (positions > diagonal[sites])   # the own site before it
            return start[sites, row] + positions * neighbour_width[row] + wider

        def own_slots(row, sites):
            """Slot of the first own-site column in the rows (sites, row)."""
            return start[sites, row] + diagonal[sites] * neighbour_width[row]

        indices = np.empty(self.nnz, dtype=np.int64)
        face_sites = np.concatenate([graph.face_lo, graph.face_hi])
        face_columns = np.concatenate([graph.face_hi, graph.face_lo])
        face_positions = np.concatenate([graph.lo_hi, graph.hi_lo])
        all_sites = np.arange(n_sites)
        for row in range(components):
            kept = free[face_sites, row]
            base, columns = neighbour_slots(row, face_sites[kept], face_positions[kept]), face_columns[kept]
            for offset, component in enumerate(neighbour[row]):
                indices[base + offset] = components * columns + component
            sites = all_sites[free[:, row]]
            base = own_slots(row, sites)
            for offset, component in enumerate(own[row]):
                indices[base + offset] = components * sites + component
        pinned_index = np.flatnonzero(self.pinned_rows)
        self.pinned_slots = indptr[:-1][pinned_index]   # the only entry of each pinned row
        indices[self.pinned_slots] = pinned_index
        index_dtype = np.int32 if max(self.size, self.nnz) < 2 ** 31 else np.int64
        self.indices, self.indptr = indices.astype(index_dtype), indptr.astype(index_dtype)
        # row of every CSR slot (the L1 equilibration's take of the row norms)
        self.slot_rows = np.repeat(np.arange(self.size, dtype=index_dtype), self.row_counts)
        slots = []   # CSR slot of every COO value in layout order
        for side, row, column_side, component in layout:
            sites = all_sites if side == _SITE else (graph.face_lo if side == _LO else graph.face_hi)
            if side == column_side:
                slot = own_slots(row, sites) + own[row].index(component)
            else:
                positions = graph.lo_hi if side == _LO else graph.hi_lo
                slot = neighbour_slots(row, sites, positions) + neighbour[row].index(component)
            slots.append(np.where(free[sites, row], slot, self.nnz))
        self.slots = np.concatenate(slots)

    def csr_values(self, values):
        """Float64 CSR data (nnz,) of COO values in layout order (pinned rows: 1 on the diagonal)."""
        data = np.bincount(self.slots, values, self.nnz + 1)[:self.nnz]
        data[self.pinned_slots] = 1.0
        return data

    def host_csr(self, data):
        """Canonical scipy CSR of data on this pattern (the index arrays shared, never modified downstream)."""
        import scipy.sparse
        matrix = scipy.sparse.csr_matrix((data, self.indices, self.indptr), shape=(self.size, self.size))
        matrix.has_canonical_format = True
        return matrix


def thermal_voltage(temperature):
    """k_B T / q [V] at temperature [K]."""
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f'temperature must be finite and > 0 K, got {temperature!r}')
    return K_B * temperature / ELEMENTARY_CHARGE
