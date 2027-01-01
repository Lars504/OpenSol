"""Quasi-static potential solvers on the DiffusionSystem: electric currents (-div(sigma_dc grad V) = s) and
electrostatics (-div(eps0 eps_dc grad V) = rho_free + rho_ion, rho_ion of linearised or Boltzmann electrolytes, the
nonlinear one by damped Newton), 2D per unit z length or axisymmetric (r, z) whole rings (3D box grids: the
subclass solver_3d.PotentialPhysics3D)."""
import functools
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import cp, to_host
from ...core.constants import DTYPE, EPS0
from ...core.cut_cells import locate_held_edges
from ...core.damped_iteration import DampedIteration, DampingSettings
from ...core.mirror import touch_factor
from ...core.fv_adjoint import DiffusionDesignMixin
from ...core.fv_diffusion import (BCSide, DiffusionPhysicsBase, DiffusionSystem, FieldSnapshots, ScalarBoundaryConfig,
                                  edge_extension_views)
from ...core.kernels import twin
from ...core.monitors import probe_counts, rewind_probes
from ...core.solver_base import quasi_static_step
from ...core.sources import ContinuousWave, GaussianPulse, RickerWavelet
from .contact_layers import facet_nodes
from .electrolyte import (ELECTROLYTE_MODELS, MAX_BOLTZMANN_EXPONENT, boltzmann_terms, number_densities,
                          screening_coefficient, species_concentration, thermal_voltage)
from .fields import PotentialFields2D
from .mhd import MOTIONAL_DRIVE_SLOT, MotionalCurrents
from .piezoresistive import PIEZORESISTIVE_ARRAYS
from .charge_traps import TRAP_ARRAYS
from .photovoltaic import LIGHT_ARRAYS
from .pyroelectric import PYROELECTRIC_ARRAYS
from .renderer import CurrentsRenderer, ElectrostaticsRenderer
from .terminal_network import UnitSolve, mirror_drawn


@dataclass(frozen=True)
class KindSpec:
    """Vocabulary of one potential kind: coefficient arrays and their scale, source slot / field, flux names, units."""
    label: str
    coefficient_scale: float    # multiplies the coefficient arrays at assembly (1 for sigma_dc, eps0 for eps_dc)
    coefficient_arrays: tuple   # MaterialGrid arrays (xx, yy, xy) the operator reads
    schema: dict                # MaterialGrid defaults of those arrays (electrostatics: + POCKELS_SCHEMA)
    slot: str                   # inject_source name (the coupled source)
    flux_names: tuple           # state / renderer names of flux_x, flux_y
    source_field: str           # state / renderer name of the coupled source (applied: '<name>_ext')
    with_joule: bool            # q_joule allocated and computed
    with_ions: bool             # electrolytes allowed, rho_ion allocated
    flux_unit: str             # unit of a held-region flux per unit z length
    ring_flux_unit: str         # unit of a held-region flux of the whole ring (axisymmetric)
    anchor_text: str            # anchor list of the singular-system message


# Pockels coefficients [m/V] per optical component (diagonal of r for one applied direction), read only by the
# electrostatics_em_pockels coupling; registered with the electrostatics arrays so scripts see the same schema.
POCKELS_SCHEMA = {'r_xx': 0.0, 'r_yy': 0.0, 'r_zz': 0.0}
# In-plane Pockels tensor of a crystal in model axes (pockels_r<I><k>: index-ellipsoid row I = 1 xx, 2 yy, 3 zz, 6 xy
# vs the field component k = 1 x, 2 y) [m/V]: optional electrostatics MaterialGrid arrays (any one set allocates all
# eight, default 0), read only by electrostatics_em_pockels (both E components, beside r_ii E_k; row 6 = eps_xy).
POCKELS_TENSOR_ARRAYS = ('pockels_r11', 'pockels_r12', 'pockels_r21', 'pockels_r22', 'pockels_r31', 'pockels_r32',
                         'pockels_r61', 'pockels_r62')
# The third column (k = 3: the field along z), read by electrostatics_em_pockels in 3D models only (E_z = 0 in 2D): its
# own trigger group, so a material without it allocates (and computes) nothing more. No row 6: no 3D EM type has an
# eps_xy slot.
POCKELS_Z_ARRAYS = ('pockels_r13', 'pockels_r23', 'pockels_r33')
OPTIONAL_POCKELS_SCHEMA = {**{name: (0.0, POCKELS_TENSOR_ARRAYS) for name in POCKELS_TENSOR_ARRAYS},
                           **{name: (0.0, POCKELS_Z_ARRAYS) for name in POCKELS_Z_ARRAYS}}
# electric_currents and electric_currents_transient as the coupling's source: the diagonal too only where a material
# sets a Pockels value (one of either group: the transform always reads r_ii).
CURRENTS_POCKELS_SCHEMA = {**{name: (0.0, (*POCKELS_SCHEMA, *POCKELS_TENSOR_ARRAYS, *POCKELS_Z_ARRAYS, 'r'))
                              for name in POCKELS_SCHEMA}, **OPTIONAL_POCKELS_SCHEMA}

# Seebeck coefficient S [V/K] per element: an optional electric_currents MaterialGrid array allocated only by the
# heat_currents_seebeck coupling (no trigger property: a material's S alone allocates nothing), read on element meshes
# with the grad T of the 'temperature_gradient' slot: J = sigma (E - S grad T).
SEEBECK_ARRAY = 'seebeck'
SEEBECK_SLOT = 'temperature_gradient'
SEEBECK_COUPLING = 'heat_currents_seebeck'   # the coupling filling the slot (coupling.definitions_thermoelectric)
OPTIONAL_SEEBECK_SCHEMA = {SEEBECK_ARRAY: (0.0, ())}

# The schemas also hold the zz component (sigma_dc_zz / eps_dc_zz, read by the 3D solvers FEMPotentialPhysics3D and
# PotentialPhysics3D; the 2D operator ignores it, as heat's k_zz; the 2D MHD motional drive's J_z reads sigma_dc_zz).
KINDS = {
    'currents': KindSpec('electric currents', 1.0, ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_xy'),
                         {'sigma_dc_xx': 0.0, 'sigma_dc_yy': 0.0, 'sigma_dc_xy': 0.0, 'sigma_dc_zz': 0.0},
                         'current_source', ('J_x', 'J_y'), 'current_source', True, False, 'A/m', 'A',
                         'voltage boundary or terminal cell'),
    'electrostatics': KindSpec('electrostatics', EPS0, ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_xy'),
                               {'eps_dc_xx': 1.0, 'eps_dc_yy': 1.0, 'eps_dc_xy': 0.0, 'eps_dc_zz': 1.0,
                                **POCKELS_SCHEMA},
                               'charge_density', ('D_x', 'D_y'), 'rho_free', False, True, 'C/m', 'C',
                               'voltage boundary, terminal cell or electrolyte cell'),
}

# Material property -> MaterialGrid arrays it writes (isotropic entries expand to xx, yy and zz; r to all three).
POTENTIAL_PROPERTY_ARRAYS = {
    'sigma_dc': ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'), 'sigma_dc_xx': ('sigma_dc_xx',),
    'sigma_dc_yy': ('sigma_dc_yy',), 'sigma_dc_zz': ('sigma_dc_zz',), 'sigma_dc_xy': ('sigma_dc_xy',),
    'eps_dc': ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz'), 'eps_dc_xx': ('eps_dc_xx',), 'eps_dc_yy': ('eps_dc_yy',),
    'eps_dc_zz': ('eps_dc_zz',), 'eps_dc_xy': ('eps_dc_xy',),
    'r': tuple(POCKELS_SCHEMA), 'r_xx': ('r_xx',), 'r_yy': ('r_yy',), 'r_zz': ('r_zz',),
    **{name: (name,) for name in (*POCKELS_TENSOR_ARRAYS, *POCKELS_Z_ARRAYS)},
    SEEBECK_ARRAY: (SEEBECK_ARRAY,),
    **{name: (name,) for name in PIEZORESISTIVE_ARRAYS},   # read by solid_currents_piezoresistive (piezoresistive.py)
    **{name: (name,) for name in PYROELECTRIC_ARRAYS},   # P = p dT on element meshes (pyroelectric.py)
    **{name: (name,) for name in TRAP_ARRAYS},   # charge traps of the transient currents (charge_traps.py)
    **{name: (name,) for name in LIGHT_ARRAYS},   # light on element meshes (photovoltaic.py)
}

# Scalar output (E5) prefix per kind: <prefix><feature> = held_flux of a voltage / terminal region [A/m | C/m].
HELD_SCALAR_PREFIXES = {'currents': 'current_', 'electrostatics': 'charge_'}
# Drives of a held region per kind (HeldRegion.drive): 'voltage' holds region.voltage (x its waveform); the others
# make the region an ideal conductor at the one potential whose flux hits region.target ('floating': 0), solved by
# superposition of unit (1 V) solves on tensor meshes.
HELD_DRIVES = {'currents': ('voltage', 'floating', 'current'), 'electrostatics': ('voltage', 'floating', 'charge')}
_ALL_DRIVES = frozenset(drive for drives in HELD_DRIVES.values() for drive in drives)
# Scalar output prefix of a non-voltage drive: voltage_<feature> = its solved potential [V] (PotentialPhysics.voltage).
DRIVE_VOLTAGE_PREFIX = 'voltage_'
# Scalar of the element meshes' open boundary (a bem_exterior or an infinite-element layer): the flux the window sends
# into the unbounded exterior / to infinity (> 0 out; FEMPotentialMixin._exterior_scalars).
EXTERIOR_SCALAR_NAMES = {'currents': 'exterior_current', 'electrostatics': 'exterior_charge'}
# Scalar output [J] of 3D electrostatics (box cells and tetrahedra; 2D reports none): stored_energy() of the solver.
STORED_ENERGY_SCALAR = 'stored_energy'
# Scalar outputs of an electrolyte feature: <prefix><feature> = the ElectrolyteRegion attribute.
ELECTROLYTE_SCALAR_PREFIXES = {'ionic_strength_': 'ionic_strength', 'debye_length_': 'debye_length'}

# Newton step cap of the nonlinear electrolyte: max |dV| per iteration in units of min V_T / max |z|.
NEWTON_MAX_STEP = 4.0

REMEDY_TEXT = 'Add a voltage or terminal feature touching every conducting region.'
RENDERERS = {'currents': CurrentsRenderer, 'electrostatics': ElectrostaticsRenderer}


class LazyState(dict):
    """A solver's state() whose entries `computed` ({name: callable}) are made on first read (E_abs: most readers of
    the state never ask for it); `in` answers for them, iteration does not list them."""

    def __init__(self, fields, **computed):
        super().__init__(fields)
        self._computed = computed

    def __contains__(self, name) -> bool:
        return super().__contains__(name) or name in self._computed

    def __missing__(self, name):
        if name not in self._computed:
            raise KeyError(name)
        self[name] = value = self._computed[name]()
        return value


TERMINAL_WAVEFORMS = ('none', 'ricker', 'gaussian', 'cw')   # 'none' = held at the voltage (the DC part)
_DRIVEN_QUANTITIES = 5   # V, E_x, E_y, flux_x, flux_y per basis solution

# V, E, D = basis_dc + sum_w s_w(t) basis_w, written straight into the five window views of the fields (no
# superposition buffer), one launch per waveform: the first non-zero one also copies the DC planes, the others add.
_PLANES = range(_DRIVEN_QUANTITIES)


def _superpose_basis_host(*arguments):
    """numpy twin of _superpose_basis (5 DC planes, 5 basis planes, value; outputs the 5 field views)."""
    dc, basis, value, fields = arguments[:5], arguments[5:10], arguments[10], arguments[11:]
    for dc_plane, basis_plane, field in zip(dc, basis, fields):
        field[...] = dc_plane + value * basis_plane


def _add_basis_host(*arguments):
    """numpy twin of _add_basis (5 basis planes, value; outputs the 5 field views)."""
    basis, value, fields = arguments[:5], arguments[5], arguments[6:]
    for basis_plane, field in zip(basis, fields):
        field += value * basis_plane


_superpose_basis = twin('potential.superpose_basis', cp.ElementwiseKernel(
    ', '.join([*(f'float32 dc{k}' for k in _PLANES), *(f'float32 basis{k}' for k in _PLANES), 'float32 value']),
    ', '.join(f'float32 field{k}' for k in _PLANES),
    ' '.join(f'field{k} = dc{k} + value * basis{k};' for k in _PLANES),
    'potential_superpose_basis'), _superpose_basis_host)

_add_basis = twin('potential.add_basis', cp.ElementwiseKernel(
    ', '.join([*(f'float32 basis{k}' for k in _PLANES), 'float32 value']),
    ', '.join(f'float32 field{k}' for k in _PLANES),
    ' '.join(f'field{k} += value * basis{k};' for k in _PLANES),
    'potential_add_basis'), _add_basis_host)


@dataclass(frozen=True)
class TerminalWaveform:
    """Time factor s(t) of a driven voltage / terminal (the elastic_waves source vocabulary): 'ricker', 'gaussian' (sin
    carrier, relative bandwidth) or 'cw' (ramped sin) at frequency [Hz]; equal waveforms share one basis solve."""
    kind: str
    frequency: float
    bandwidth: float = 0.5

    def __post_init__(self):
        if self.kind not in TERMINAL_WAVEFORMS[1:]:
            raise ValueError(f"terminal waveform must be one of {', '.join(TERMINAL_WAVEFORMS[1:])}, got {self.kind!r}")
        if not (self.frequency > 0.0 and self.bandwidth > 0.0):
            raise ValueError(f'terminal waveform needs frequency > 0 and bandwidth > 0, got {self.frequency!r}, '
                             f'{self.bandwidth!r}')

    def __call__(self, t) -> float:
        return float(_temporal(self)(t))


@functools.lru_cache(maxsize=None)
def _temporal(waveform):
    """core.sources waveform object of a TerminalWaveform."""
    if waveform.kind == 'ricker':
        return RickerWavelet(waveform.frequency)
    if waveform.kind == 'gaussian':
        return GaussianPulse(waveform.frequency, waveform.bandwidth)
    return ContinuousWave(waveform.frequency)


@dataclass(eq=False)
class HeldRegion:
    """Runtime object of a voltage / terminal feature: held outer faces and / or held window cells at one voltage
    (times its waveform when driven), the faces behind a Stern layer when stern_capacitance > 0; not frozen:
    set_held_voltage re-sets voltage, set_drive_target target (a reused sweep build). drive != 'voltage'
    (HELD_DRIVES): the region floats at the potential whose flux is target (PotentialPhysics.add_drive_region;
    voltage unused, no waveform or Stern layer)."""
    name: str
    voltage: float
    faces: tuple            # outer faces held by a Dirichlet (Stern layer: Robin) condition
    mask_window: object     # cupy bool window mask of the held cells, or None
    waveform: object = None   # TerminalWaveform, None = held at the voltage
    stern_capacitance: float = 0.0   # C_S [F/m^2] of the faces' Stern layer, 0 = none
    drive: str = 'voltage'  # HELD_DRIVES entry of the kind
    target: float = 0.0     # charge / current drive: flux [flux_unit] of the unfolded region (x mirror images)

    def __post_init__(self):
        if self.drive not in _ALL_DRIVES:
            raise ValueError(f"held region '{self.name}': drive must be one of {sorted(_ALL_DRIVES)}, got "
                             f"{self.drive!r}")
        self.target = float(self.target)
        if not math.isfinite(self.target):
            raise ValueError(f"held region '{self.name}': target must be finite, got {self.target!r}")
        if self.drive == 'voltage':
            return
        if self.waveform is not None or self.stern_capacitance > 0.0:
            raise ValueError(f"held region '{self.name}': drive {self.drive} takes no waveform and no Stern layer (its "
                             'potential is solved, not set)')
        if self.drive == 'floating' and self.target != 0.0:
            raise ValueError(f"held region '{self.name}': a floating region has target 0 (use drive charge / current "
                             f'for {self.target!r})')


def held_face_bc(voltage, stern_capacitance=0.0) -> BCSide:
    """BC of a voltage face: Dirichlet at the face, or behind a Stern layer (C_S > 0) Robin h = C_S, external = voltage
    (C_S in series with the half-cell conductance)."""
    if stern_capacitance > 0.0:
        return BCSide('robin', h=stern_capacitance, external=voltage)
    return BCSide('dirichlet', value=voltage)


def _face_held_by(bc, region) -> bool:
    """True while `bc` is still the voltage face BC of `region` (no later feature replaced it)."""
    if region.stern_capacitance > 0.0:
        return bc.kind == 'robin' and bc.external == region.voltage and bc.h == region.stern_capacitance
    return bc.kind == 'dirichlet' and bc.value == region.voltage


def _scaled_bc(bc, scale) -> BCSide:
    """`bc` with its value (dirichlet value, robin external, neumann flux) times `scale`; bc itself at scale 1."""
    return bc if scale == 1.0 else _valued_bc(bc, scale * _bc_value(bc))


def _valued_bc(bc, value) -> BCSide:
    """`bc` with the value _bc_value reads set to `value` (kind, h and conductance factor kept: a value-only change)."""
    if bc.kind == 'dirichlet':
        return BCSide('dirichlet', value=value, conductance_factor=bc.conductance_factor)
    if bc.kind == 'robin':
        return BCSide('robin', h=bc.h, external=value, conductance_factor=bc.conductance_factor)
    return BCSide('neumann', value=value)


def _bc_value(bc) -> float:
    """The value _scaled_bc scales (robin: external)."""
    return bc.external if bc.kind == 'robin' else bc.value


@dataclass(frozen=True)
class ElectrolyteRegion:
    """Runtime object of an electrolyte feature: ionic strength [mol/L] and Debye length [m] (mean eps_dc at build)."""
    name: str
    ionic_strength: float
    debye_length: float


@dataclass(frozen=True, eq=False)
class IonicMedium:
    """Ion species of one add_electrolyte call on its window cells (model 'linear': rho_ion = -coefficient (V -
    bulk_potential); 'nonlinear': the Boltzmann sum of electrolyte.boltzmann_terms)."""
    mask_window: object        # cupy bool window mask (triangles: host bool per element)
    model: str
    concentrations: tuple      # bulk c_i [mol/L]
    densities: tuple           # n_i [1/m^3]
    valences: tuple
    temperature: float         # K
    bulk_potential: float      # V
    coefficient: float         # linearised screening k [F/m^3]


def ionic_medium(mask_window, model, concentrations, valences, temperature, bulk_potential) -> IonicMedium:
    """IonicMedium of add_electrolyte arguments (both mesh kinds); ValueError unless every concentration is finite
    >= 0 with one non-zero valence and temperature > 0 (the caller checks the model)."""
    concentrations = tuple(float(value) for value in concentrations)
    valences = tuple(float(value) for value in valences)
    if (not concentrations or len(concentrations) != len(valences) or 0.0 in valences
            or not all(math.isfinite(value) and value >= 0.0 for value in concentrations)):
        raise ValueError(f"electrolyte needs one non-zero valence per finite concentration >= 0, got "
                         f"{concentrations} and {valences}")
    if not float(temperature) > 0.0:
        raise ValueError(f"electrolyte temperature must be > 0 K, got {temperature}")
    return IonicMedium(mask_window, model, concentrations, number_densities(concentrations), valences,
                       float(temperature), float(bulk_potential),
                       screening_coefficient(concentrations, valences, temperature))


def electrolyte_scalars(regions) -> dict:
    """ionic_strength_<feature> [mol/L] / debye_length_<feature> [m] of ElectrolyteRegions (both mesh kinds)."""
    return {f'{name_prefix}{region.name}': getattr(region, attribute)
            for region in regions for name_prefix, attribute in ELECTROLYTE_SCALAR_PREFIXES.items()}


def faces_touch_mirror(mirror, faces) -> bool:
    """True when a held outer face of `faces` lies on the mirror plane `mirror` or meets it (any face but the
    opposite one); mirror_factor of both mesh kinds."""
    opposite = mirror[0] + ('_hi' if mirror.endswith('lo') else '_lo')
    return any(face != opposite for face in faces)


class ElementMirrorPlanes:
    """Model mirror planes of the potential solvers on element meshes: FEMPotentialMixin (electric_currents /
    electrostatics on triangles and tetrahedra) and, through solver_ac_fem.MirrorHost, the electric_currents_ac /
    _transient solvers. One implementation of the plane tests, never a copy. The host gives domain (mesh.window: lo...,
    hi... per axis), _axes ('xy' / 'xyz') and _plane_tolerance (x the longest window side: a node this close to a window
    plane lies on it); faces are set once at create, before any feature (set_mirror_faces)."""

    mirror_faces = frozenset()   # model mirror faces on the window edge (set_mirror_faces): totals join their images

    def set_mirror_faces(self, faces) -> None:
        """Mirror planes of the model on the window edge (core.mirror.mirror_faces: EM mirror faces, symmetry feature
        faces; this physics' face there is the even, insulated mirror): totals join their images (x 2 per touched
        face)."""
        self.mirror_faces = frozenset(faces)

    @property
    def window_mirror_factor(self) -> float:
        """2 per model mirror plane: the window reaches every plane, so a total over the whole window (energies,
        losses, the current to infinity) counts every image."""
        return touch_factor(self.mirror_faces, self.mirror_faces) if self.mirror_faces else 1.0

    def _window_planes(self):
        """(face, axis index, plane coordinate) per mirror face, and the plane tolerance [m]."""
        window = self.domain.mesh.window   # (lo..., hi...) per axis of _axes
        dimensions = len(self._axes)
        low, high = window[:dimensions], window[dimensions:]
        tolerance = self._plane_tolerance * max(hi - lo for lo, hi in zip(low, high))
        planes = []
        for mirror in sorted(self.mirror_faces):
            axis = self._axes.index(mirror[0])
            planes.append((mirror, axis, low[axis] if mirror.endswith('lo') else high[axis]))
        return planes, tolerance

    def _mirror_factor_of(self, points, faces=()) -> float:
        """touch_factor of the mirror faces met by outer faces `faces` (faces_touch_mirror) or points (n, d) on their
        window plane."""
        if not self.mirror_faces:
            return 1.0
        planes, tolerance = self._window_planes()
        points = np.asarray(points)
        touched = set()
        for mirror, axis, plane in planes:
            if faces_touch_mirror(mirror, faces) or bool((np.abs(points[:, axis] - plane) <= tolerance).any()):
                touched.add(mirror)
        return touch_factor(self.mirror_faces, touched)

    def _facet_mirror_factor(self, facets) -> float:
        """_mirror_factor_of the corner nodes of mesh facets (2D edges, 3D faces): a contact layer / current shell
        reaching a plane joins its image."""
        if not self.mirror_faces:
            return 1.0
        mesh = self.domain.mesh
        return self._mirror_factor_of(mesh.points[facet_nodes(mesh, facets).ravel()])

    def _refuse_mirror_shell(self, shell, label) -> None:
        """ValueError when a shell facet (a current_shell's CurrentShell) lies in a model mirror plane (its image would
        be itself)."""
        if not self.mirror_faces:
            return
        mesh = self.domain.mesh
        points = mesh.points[facet_nodes(mesh, shell.facets)]   # (k, corners, d)
        planes, tolerance = self._window_planes()
        for mirror, axis, plane in planes:
            if (np.abs(points[..., axis] - plane) <= tolerance).all(axis=1).any():
                raise ValueError(f"{label}: lies in the model mirror plane '{mirror}' (its image is itself): model the "
                                 'full shell without the mirror, or move it off the plane')


class PotentialPhysics(FieldSnapshots, DiffusionDesignMixin, DiffusionPhysicsBase):
    """2D quasi-static potential V on the physical window (electric currents or electrostatics, `kind`; planar or
    axisymmetric (r, z); azimuthal_order m != 0: V is the amplitude of V cos(m phi)): one DiffusionSystem solve per
    change of operator or sources (a damped Newton loop of them with a nonlinear electrolyte); outputs edge-extended
    into PML. Floating / charge / current-driven regions (add_drive_region; the DiffusionSystem cannot tie cells to
    one unknown) are drive units: one unit (1 V) solve each, their potentials from the small terminal_network Schur
    solve (_solve_drives; with waveforms one stored basis each, _step_superposed). Optimization study (2D, linear, no
    driven terminals or drive regions): core.fv_adjoint.DiffusionDesignMixin designs the xx / yy coefficient arrays."""

    name = "currents"
    _probe_field = 'V'
    _probe_label = 'potential probe'
    objective_unit = 'V'   # adjoint objectives: mean V or the p-norm |V|
    conformal_locator = None   # model.boundary_locator.GeometryLocator of set_conformal_boundaries (cut-cell held edges)
    mirror_faces = frozenset()   # model mirror faces on the window edge (set_mirror_faces): held fluxes join images
    motional = None   # mhd.MotionalCurrents of enable_motional_emf (the MHD couplings), None without
    _infinite = None   # fem.infinite_elements.TensorInfiniteLayer of set_infinite_elements (planar Cartesian only)

    def set_conformal_boundaries(self, locator):
        """solver_defaults.conformal_boundaries: held features pass locator.inside(entities) (model.boundary_locator,
        duck-typed) to add_fixed_potential, perimeter current_density / surface_charge take the drawn outline,
        non-conducting walls become cut cells at the first assembly (re-located when the conducting cells change);
        None = staircased. Not beside an infinite-element layer (cut cells read L / 2 half cells)."""
        if locator is not None and self._infinite is not None:
            raise NotImplementedError(f"{self.spec.label} '{self.name}': conformal boundaries (cut cells) cannot be "
                                      'combined with an infinite-element layer on rectangular cells: turn '
                                      'conformal_boundaries off or use a triangle mesh')
        self.conformal_locator = locator
        self._set_insulated_wall_locator(locator)

    def set_mirror_faces(self, faces):
        """Mirror planes of the model (core.mirror.mirror_faces: an EM mirror face or a symmetry feature face on the
        window edge, where this physics' face is the even, insulated mirror): held_flux of a region touching one counts
        its image too (x 2 per face)."""
        self.mirror_faces = frozenset(faces)

    def __init__(self, domain, kind: str = 'currents', tol: float = 1e-8, max_iter: int = 5000,
                 compute_residual: bool = False, precision: str = 'float64', axisymmetric: bool = False,
                 nonlinear_tolerance: float = 1e-6, nonlinear_max_iterations: int = 100,
                 nonlinear_relaxation: float = 1.0, linear_solver=None, azimuthal_order: int = 0):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {list(KINDS)}, got {kind!r}")
        self.kind = kind
        self.spec = KINDS[kind]
        self.material_schema = dict(self.spec.schema)
        system = DiffusionSystem(   # linear_solver (the build's pcg) replaces precision / tol / max_iter
            domain, precision, tol, max_iter, label=lambda: f"{self.spec.label} '{self.name}'",
            unknown_name='potential', anchor_text=self.spec.anchor_text, remedy_text=REMEDY_TEXT,
            compute_residual=compute_residual, axisymmetric=axisymmetric, linear_solver=linear_solver,
            azimuthal_order=azimuthal_order)
        self._init_diffusion(domain, ScalarBoundaryConfig(), system)
        self._source_dirty = True
        self.held_regions = []   # HeldRegions of add_held_region, reported by scalars()
        self.electrolytes = []   # ElectrolyteRegions of add_electrolyte_region, reported by scalars()
        self.ionic_media = []    # IonicMedium of every add_electrolyte: the assembly writes the ionic diagonal from them
        self._ion_mask = None    # union of their window masks
        self.runtime_warnings = []   # append-only (unconverged nonlinear electrolyte solves); the studies log new ones
        # drive units (superposition): a TerminalWaveform or a non-voltage HeldRegion; None = the undriven rest. Every
        # held potential in order (unit, window mask, values), the unit-owned outer faces {face: (unit, its BCSide)},
        # with waveforms the stored basis solutions {unit or None: (5, window) float32 V, E_x, E_y, flux_x, flux_y},
        # their held-region fluxes (host, drawn half) and the amplitudes of the current fields {unit: value}
        self._cell_holds = []
        self._driven_faces = {}
        self._bases = None
        self._basis_fluxes = None
        self._basis_exterior = {}   # waveforms with an infinite-element layer: {unit: drawn-half flux to infinity}
        self._units = ()
        self._amplitudes = {}
        self._face_scales = {}   # face -> unit scale its value has in the live assembly (absent: 1, the declared BC)
        self._zero_sources = None
        self._unit_sources = None    # source density of the unit solves (0-d zero, or minus a linear electrolyte drive)
        self._unit_solve = None      # terminal_network.UnitSolve of the non-voltage regions' unit response
        self._drive_response = None  # (m, m) drawn-half flux of drive region i per 1 V on region j (no waveforms)
        self._drive_factors = None   # mirror factors of the drive regions
        self._drive_indices = ()     # their held_regions indices
        self._drive_fluxes = None    # drawn-half drive-region fluxes of the live solve (no waveforms)
        self._drive_amplitudes = None   # their potentials in the live solve (no waveforms)
        self._drive_dirty = False    # a target changed (set_drive_target): re-solve
        self._drive_time = 0.0
        self._n_superpositions = 0
        self.newton = DampedIteration(
            DampingSettings(nonlinear_tolerance, nonlinear_max_iterations, nonlinear_relaxation, NEWTON_MAX_STEP),
            label=lambda: f"{self.spec.label} '{self.name}' nonlinear electrolyte", physics=lambda: self.name,
            method='damped Newton iteration', task='solving the nonlinear electrolyte (Poisson-Boltzmann) equation',
            quantity='largest potential update (thermal voltages)')
        self._init_design()

        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the coefficient arrays, prepare the window system and allocate the fields; assembly is deferred."""
        self.domain = domain
        self.xp = domain.xp   # numpy (cpu backend) or cupy
        domain.materials.add_properties(self.material_schema)
        self.system.prepare(domain)

        nx, ny = domain.grid.nx, domain.grid.ny
        if self.fields is None or (self.fields.nx, self.fields.ny) != (nx, ny):
            self.fields = PotentialFields2D(nx, ny, self.spec.with_joule, self.spec.with_ions, xp=self.xp)
        window = self.system.window
        self._V_window = self.fields.V[window]
        self._source_window = self.fields.source[window]
        self._applied_source_window = self.fields.source_ext[window]
        x_range, y_range = self._bind_window(self.fields.V)
        derived_arrays = [self.fields.E_x, self.fields.E_y, self.fields.flux_x, self.fields.flux_y]
        derived_arrays.extend(array for array in (self.fields.q_joule, self.fields.rho_ion) if array is not None)
        self._derived_pml_copies = [pair for array in derived_arrays
                                    for pair in edge_extension_views(array, x_range, y_range)]
        if self.motional is not None:
            self.motional.allocate(self)
        if self._infinite is not None:   # system.prepare dropped the stretch
            self._infinite.bind(self.system)
        self._source_dirty = True

    def finalize(self) -> None:
        """Assemble once (fails early on a conducting region without a held potential)."""
        self.rebuild_operator()

    def materials_changed(self, names) -> None:
        if set(self.spec.coefficient_arrays) & set(names):
            # values only (sigma(T)): the re-assembly tests the c > 0 pattern instead of the full anchor check
            self.system.mark_coefficients_changed()
        if self.spec.coefficient_arrays[2] in names:   # the xy array: kxy_active re-decided at the next assembly
            self.system.cross_term_dirty = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the operator, a source or a drive target changed (always at the first call); probes
        sample after a re-solve and at every dt = inf call (stationary iteration, end-of-run flush), never on unchanged
        time steps. With driven terminals (waveforms): the superposition at t + dt (t when dt is inf) every call
        (_step_superposed)."""
        system = self.system
        if self._infinite is not None and (system.operator_dirty or self._source_dirty or system.n_solves == 0):
            self._check_infinite_layer()
        if self.waveforms:
            self._step_superposed(0.0 if t is None else float(t), dt)
            return
        quasi_static_step(t, dt, system.operator_dirty or self._source_dirty or self._drive_dirty
                          or system.n_solves == 0, self._re_solve, self._record_probes)

    def _re_solve(self):
        """The electrolyte Newton loop, else (non-voltage drives) the held-drive solves of _solve_drives, else assembly
        (when dirty) and one solve; then V, its PML extension and the derived fields."""
        system = self.system
        if self.motional is not None and self.drive_regions:
            raise ValueError(f"{self.spec.label} '{self.name}': a motional EMF (MHD coupling) runs with voltage "
                             'features only, not with floating / current-driven terminals')
        if self.nonlinear:
            if self.drive_regions:
                raise ValueError(self._nonlinear_drive_text())
            self._solve_nonlinear()
        elif self.drive_regions:
            self._solve_drives()
        else:
            # held values alone changed (set_held_voltage): re-eliminated on the last assembly, no factorisation
            if system.operator_dirty and not system.refresh_held_values():
                self._assemble()
            system.build_rhs(self._source_window, self._applied_source_window)
            if self.motional is not None:
                self.motional.add_rhs(system)   # -div(sigma u x B) of the in-plane EMF
            system.solve()
        self.xp.copyto(self._V_window, system.unknown2d)
        self._extend_into_pml()
        self._update_derived_fields()
        self._source_dirty = False
        self._drive_dirty = False

    def solve_coupled_source(self, time: float) -> None:
        """Re-solve within a tick after a coupled source change (two-way piezoelectric coupling): the fields at `time`
        (driven terminals: their superposition there), probes sampled at that time."""
        self.step(float(time), math.inf)

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next run re-solves when an input changed."""
        for probe in self.probes:
            probe.clear()

    def dt_limit(self) -> float:
        return math.inf

    # --- steps taken back (PhysicsSolver.repeat_refusal): the solution follows from the inputs alone ---
    def repeat_refusal(self) -> str:
        return ''

    def step_state(self):
        return probe_counts(self.probes)

    def restore_step(self, state) -> None:
        rewind_probes(self.probes, state)

    def state(self) -> dict:
        fields = self.fields
        spec = self.spec
        materials = self.domain.materials
        state = {
            'V': fields.V, 'E_x': fields.E_x, 'E_y': fields.E_y,
            spec.flux_names[0]: fields.flux_x, spec.flux_names[1]: fields.flux_y,
            spec.source_field: fields.source, f'{spec.source_field}_ext': fields.source_ext,
        }
        for array_name in spec.coefficient_arrays:
            state[array_name] = getattr(materials, array_name)
        if fields.q_joule is not None:
            state['q_joule'] = fields.q_joule
        if fields.rho_ion is not None:
            state['rho_ion'] = fields.rho_ion
        if self.motional is not None:
            state.update(self.motional.state())
        return LazyState(state, E_abs=self._field_magnitude)

    def _field_magnitude(self):
        """|E| per cell (a new array)."""
        return self.xp.hypot(self.fields.E_x, self.fields.E_y)

    def inject_source(self, name: str, array) -> None:
        if name == MOTIONAL_DRIVE_SLOT and self.motional is not None:
            self.motional.inject(array)
            self._source_dirty = True
            return
        if name != self.spec.slot:
            accepted = (self.spec.slot,) + ((MOTIONAL_DRIVE_SLOT,) if self.motional is not None else ())
            raise ValueError(f"{self.spec.label} '{self.name}' accepts sources {list(accepted)}; got '{name}'")
        self.xp.copyto(self.fields.source, self.xp.asarray(array, dtype=DTYPE))
        self._source_dirty = True

    def renderer(self):
        return RENDERERS[self.kind](self)

    def enable_motional_emf(self, circuit: str = 'open', length_scale: float = 0.0, velocity=()) -> MotionalCurrents:
        """Accept the 'motional_drive' slot (u x B, B; the MHD coupling flow_currents_motional_emf, before the first
        solve): the in-plane EMF drives the potential, J_z = sigma_dc_zz ((u x B)_z + E_z) with E_z of the z circuit
        ('open': zero net J_z, 'shorted': 0), state / renderer fields J_z, lorentz_force_x / _y (J x B), q_joule =
        |J|^2 / sigma, scalars joule_loss, hartmann_number (length_scale, 0 = half the smaller window side),
        magnetic_reynolds_number (velocity: the flow's (u_x, u_y) full-grid arrays). Planar Cartesian electric
        currents only, one drive per physics."""
        if self.kind != 'currents':
            raise ValueError(f"{self.spec.label} '{self.name}': a motional EMF needs electric currents")
        if self._infinite is not None:
            raise NotImplementedError(f"electric currents '{self.name}': a motional EMF beside an infinite-element "
                                      'layer on rectangular cells is not built')
        if self.motional is not None:
            raise ValueError(f"electric currents '{self.name}' already has a motional drive (one MHD coupling per "
                             'physics)')
        coordinates = getattr(self.domain, 'coordinates', None)
        if self.axisymmetric or self.azimuthal_order or (coordinates is not None and coordinates.polar):
            raise ValueError(f"electric currents '{self.name}': a motional EMF needs planar Cartesian geometry (the "
                             'MHD couplings are planar: laminar_flow has no axisymmetric (r, z) or polar form)')
        if len(velocity) != 2:
            raise ValueError('enable_motional_emf: velocity must be the (u_x, u_y) arrays of the flow')
        self.motional = MotionalCurrents(self, circuit, length_scale, velocity)
        self._source_dirty = True
        return self.motional

    # --- optimization study (core.fv_adjoint.DiffusionDesignMixin hooks) ---

    def _design_arrays(self):
        return self.spec.coefficient_arrays[:2]   # xx, yy; the xy array stays the material's

    @property
    def _design_coefficient_scale(self):
        return self.spec.coefficient_scale   # electrostatics: c = eps0 eps_dc

    def _design_refusal(self):
        if self.nonlinear:
            return 'a nonlinear electrolyte makes the solve nonlinear, which the adjoint does not cover'
        if self.waveforms:
            return 'driven terminals solve a superposition of bases, which the adjoint does not cover'
        if self.drive_regions:
            return ('floating / charge / current-driven regions solve a superposition of unit solves, which the '
                    'adjoint does not cover')
        return None

    # --- potential-specific API (shared settings, set_face_bc, add_boundary_flux, probes: DiffusionPhysicsBase) ---

    def add_fixed_potential(self, mask, V, waveform=None, inside=None) -> int:
        """Hold V [V] (scalar or full-grid array) on window cells under mask, times a TerminalWaveform s(t) when given
        (driven); also writes V. inside(x, y) -> bool (host, the drawn held region; 2D): held edge at its drawn
        position (core.cut_cells cut cells). Returns the hold index for set_held_voltage."""
        if waveform is not None and not isinstance(waveform, TerminalWaveform):
            raise TypeError(f'waveform must be a TerminalWaveform or None, got {type(waveform).__name__}')
        return self._hold_cells(mask, V, waveform, inside)

    def _hold_cells(self, mask, V, unit, inside):
        """add_fixed_potential of a drive unit (a TerminalWaveform, a non-voltage HeldRegion at V = 1, or None)."""
        system = self.system
        mask_window = system.window_mask(mask, 'fixed potential').copy()
        potential = system.window_values(V, 'fixed potential', system.dtype)
        system.set_fixed(mask_window, potential)
        if inside is not None:
            locate_held_edges(system, mask_window, inside)
        self._cell_holds.append((unit, mask_window, potential))
        self.xp.copyto(self._V_window, potential, where=mask_window)
        self._extend_into_pml()
        return len(self._cell_holds) - 1

    def add_drive_region(self, region: HeldRegion, mask=None, inside=None) -> HeldRegion:
        """Keep and hold a floating / charge / current-driven region (region.drive of HELD_DRIVES[kind], mask_window
        None): its outer faces region.faces and its window cells under the full-grid `mask` (inside as
        add_fixed_potential; sets region.mask_window) become one ideal conductor, a drive unit at the potential whose
        flux is region.target (floating: 0). Without waveforms each change costs one unit solve per region after an
        operator change plus two held solves (_solve_drives: fields, q_joule, rho_ion and fluxes of a real solve);
        with waveforms the region is one more stored basis of the superposition. Needs a voltage reference
        (_check_voltage_reference) and a linear operator (no nonlinear electrolyte). Returns region."""
        label = f"{self.spec.label} '{self.name}'"
        if region.drive not in HELD_DRIVES[self.kind][1:]:
            raise ValueError(f"{label}: region '{region.name}' needs a drive of {HELD_DRIVES[self.kind][1:]} here, "
                             f'got {region.drive!r} (voltage regions: add_held_region)')
        if region.mask_window is not None:
            raise ValueError(f"{label}: region '{region.name}': pass its cells as mask (add_drive_region sets "
                             'mask_window)')
        if not region.faces and mask is None:
            raise ValueError(f"{label}: region '{region.name}' holds no face and no cell")
        if any(kept is region for kept in self.held_regions):
            raise ValueError(f"{label}: region '{region.name}' was already added")
        if self.nonlinear:
            raise ValueError(self._nonlinear_drive_text())
        unit_bc = held_face_bc(1.0)   # the region's own unit basis value; superposition states scale it
        for face in region.faces:
            self.set_face_bc(face, unit_bc)
            self._driven_faces[face] = (region, unit_bc)
        if mask is not None:
            region.mask_window = self._cell_holds[self._hold_cells(mask, 1.0, region, inside)][1]
        self.held_regions.append(region)
        self._unit_solve = self._bases = None
        return region

    def set_drive_target(self, region: HeldRegion, target) -> None:
        """New target [flux_unit, unfolded total] of a charge / current-driven region (a reused sweep build): only the
        small Schur solve and one held solve change (waveforms: the next superposition), no unit solve."""
        if region.drive not in ('charge', 'current'):
            raise ValueError(f"region '{region.name}' (drive {region.drive}) has no target to set")
        target = float(target)
        if not math.isfinite(target):
            raise ValueError(f"region '{region.name}': target must be finite, got {target!r}")
        region.target = target
        self._drive_dirty = True

    def _nonlinear_drive_text(self):
        names = ', '.join(region.name for region in self.drive_regions) or 'a non-voltage drive'
        return (f"{self.spec.label} '{self.name}': floating / charge / current-driven regions ({names}) cannot be "
                'combined with a nonlinear electrolyte (their potentials come from superposed linear solves)')

    @property
    def drive_regions(self) -> tuple:
        """Held regions with a non-voltage drive (floating / charge / current), in add order: one unit each."""
        return tuple(region for region in self.held_regions if region.drive != 'voltage')

    def voltage(self, region: HeldRegion) -> float:
        """Potential [V] of a held region in the current fields: a non-voltage drive its solved potential, a voltage
        region its voltage (x its waveform at the time of the fields when driven)."""
        if region.drive == 'voltage':
            return region.voltage * (1.0 if region.waveform is None else region.waveform(self._drive_time))
        if region not in self._amplitudes:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the voltage of '{region.name}' needs a solve after "
                               'the last change')
        return float(self._amplitudes[region])

    # terminal matrices (terminal_matrix.py; imported per call: that module imports this one)
    def terminal_matrix(self) -> tuple:
        """(names, Maxwell matrix [flux_unit / V]) of every held region at the operator of the last solve:
        terminal_matrix.tensor_terminal_matrix (one unit solve per region, the live solve restored)."""
        from .terminal_matrix import tensor_terminal_matrix
        return tensor_terminal_matrix(self)

    def capacitance_matrix(self) -> tuple:
        """terminal_matrix of electrostatics [F/m; (r, z) F]; ValueError for electric currents."""
        from .terminal_matrix import kind_matrix
        return kind_matrix(self, 'electrostatics')

    def conductance_matrix(self) -> tuple:
        """terminal_matrix of electric currents [S/m; (r, z) S]; ValueError for electrostatics."""
        from .terminal_matrix import kind_matrix
        return kind_matrix(self, 'currents')

    def set_face_bc(self, face: str, bc: BCSide) -> None:
        """DiffusionPhysicsBase.set_face_bc; a face the infinite-element layer reaches stays at V = 0 (only an
        insulated or grounded condition is accepted there)."""
        super().set_face_bc(face, self._layer_face_bc(face, bc))

    def set_face_value(self, face: str, bc: BCSide) -> None:
        """DiffusionPhysicsBase.set_face_value; the face's value in the live assembly is the declared one again."""
        super().set_face_value(face, self._layer_face_bc(face, bc))
        self._face_scales.pop(face, None)

    def _layer_face_bc(self, face, bc):
        if self._infinite is None:
            return bc
        self._check_face_bc(face, bc)
        return self._infinite.checked_face_bc(face, bc, BCSide('dirichlet', value=0.0))

    def set_infinite_elements(self, mask, kind: str, center, axis: str = 'z', pole_distance: float = 0.0):
        """Cartesian infinite-element layer on the masked window cells (fem.infinite_elements.TensorInfiniteLayer):
        the window minus one inner box of cells, each reached side stretched by s -> s P / (P - s) (P = pole_distance,
        0 = the side's thickness) through half-cell ratios and transverse face areas, its outer faces held at V = 0
        (ground at infinity: a voltage reference). center / axis are unused (a frame has none). Planar Cartesian
        only; one per physics, after set_mirror_faces (a mirror face cannot be stretched); no conformal boundaries
        or motional EMF beside it. Any diagonal sigma_dc / eps_dc works in the layer; held cells, sources and
        electrolytes there raise before the solve. E, J / D and q_joule read 0 in the layer, V is the
        stretched-coordinate value; held fluxes and terminal matrices count the layer. Returns the
        TensorLayerStretch."""
        label = f"{self.spec.label} '{self.name}'"
        if kind != 'cartesian':
            raise ValueError(f"{label}: rectangular cells take a 'cartesian' infinite-element layer (a frame of cells "
                             f'around an inner box) only, got {kind!r}: a ring / shell layer needs a triangle mesh')
        coordinates = getattr(self.domain, 'coordinates', None)
        if self.axisymmetric or (coordinates is not None and coordinates.polar):
            raise NotImplementedError(f'{label}: an infinite-element layer on rectangular cells is built for the '
                                      'planar (x, y) grid only (the ring / polar metrics are not stretched): use a '
                                      'triangle mesh')
        if self._infinite is not None:
            raise ValueError(f'{label}: one infinite-element layer per physics (select every part of the frame in '
                             'one feature)')
        if self.conformal_locator is not None or self.motional is not None:
            raise NotImplementedError(f'{label}: an infinite-element layer on rectangular cells cannot be combined '
                                      'with conformal boundaries (cut cells) or a motional EMF')
        from ...fem.infinite_elements import TensorInfiniteLayer
        system = self.system
        layer = TensorInfiniteLayer(system, system.window_mask(mask, 'infinite-element layer'), pole_distance, label)
        mirrored = sorted(set(layer.faces) & set(self.mirror_faces))
        if mirrored:
            raise ValueError(f"{label}: the infinite-element layer reaches {', '.join(mirrored)}, a model mirror plane "
                             '(it cannot be stretched): leave the mirror sides out of the layer')
        for face in layer.faces:
            if face in self._driven_faces:
                raise ValueError(f'{label}: {face} is driven by a terminal but reached by the infinite-element layer')
            setattr(self.bcs, face, layer.checked_face_bc(face, getattr(self.bcs, face),
                                                          BCSide('dirichlet', value=0.0)))
        layer.bind(system)
        self._infinite = layer
        self._unit_solve = self._bases = None
        return layer.stretch

    def _check_infinite_layer(self):
        """ValueError when a held cell (voltage / terminal / electrode), a source (applied or coupled) or an
        electrolyte lies in the infinite-element layer (one host read)."""
        layer = self._infinite.mask
        xp = self.xp
        checks = {'a held potential (voltage, terminal or electrode)': self.system.fixed_user,
                  'a source (volume or perimeter, applied or coupled)':
                      (self._applied_source_window != 0) | (self._source_window != 0)}
        if self._ion_mask is not None:
            checks['an electrolyte'] = self._ion_mask
        found = to_host(xp.stack([xp.any(layer & value) for value in checks.values()]))
        bad = [name for name, hit in zip(checks, found) if hit]
        if bad:
            raise ValueError(f"{self.spec.label} '{self.name}': the infinite-element layer is source-free open space "
                             f"at the far-field value, but it holds {', '.join(bad)}: keep electrodes, sources and "
                             'electrolytes inside the modelled region')

    def set_held_voltage(self, region: HeldRegion, voltage, hold=None, outline=None) -> None:
        """New voltage [V] of a voltage / terminal region (a reused sweep build): its faces still holding its BC take
        it in place (update_face_value), then its held cells (hold: add_fixed_potential's index; later holds are set
        again over shared cells); the next step re-eliminates them on the last assembly (refresh_held_values) or
        assembles. Driven: every basis is re-solved. outline: unused (element meshes' outline handle). Non-voltage
        drives raise (set_drive_target)."""
        if region.drive != 'voltage':
            raise ValueError(f"region '{region.name}' (drive {region.drive}) has no voltage to set: its potential is "
                             'solved')
        voltage = float(voltage)
        for face in region.faces:
            bc = getattr(self.bcs, face)
            if not self._holds_face(region, face, bc):
                continue   # a later feature took the face
            driven = self._driven_faces.get(face)
            if driven is not None and driven[1] is bc:
                self.set_driven_face_voltage(face, voltage, driven[0], region.stern_capacitance)
            else:
                self.set_face_value(face, held_face_bc(voltage, region.stern_capacitance))
        if hold is not None:
            system = self.system
            waveform, mask_window, _ = self._cell_holds[hold]
            self._cell_holds[hold] = (waveform, mask_window,
                                      system.window_values(voltage, 'fixed potential', system.dtype))
            for _, later_mask, later_potential in self._cell_holds[hold:]:   # later holds win shared cells
                system.set_fixed(later_mask, later_potential)
                self.xp.copyto(self._V_window, later_potential, where=later_mask)
            self._extend_into_pml()
        region.voltage = voltage
        if self.waveforms:
            self._bases = None
            self._amplitudes = {}

    def set_driven_face_voltage(self, face: str, voltage: float, waveform, stern_capacitance: float = 0.0) -> None:
        """V = voltage s(t) on an outer face (a TerminalWaveform s; behind a Stern layer of C_S [F/m^2] when > 0; a
        later BC on the face replaces it)."""
        bc = held_face_bc(voltage, stern_capacitance)
        self.set_face_bc(face, bc)
        self._driven_faces[face] = (waveform, bc)

    @property
    def waveforms(self) -> tuple:
        """Distinct TerminalWaveforms of the driven held cells and of the driven faces still holding their BC."""
        found = [unit for unit, _, _ in self._cell_holds if isinstance(unit, TerminalWaveform)]
        found += [unit for face, (unit, bc) in self._driven_faces.items()
                  if isinstance(unit, TerminalWaveform) and getattr(self.bcs, face) is bc]
        return tuple(dict.fromkeys(found))

    @property
    def state_revision(self) -> int:
        """Counter of produced states (solves + driven superpositions): coupling transfers skip while unchanged."""
        return self.system.n_solves + self._n_superpositions

    def add_source(self, mask, density) -> None:
        """Add a volumetric source density (scalar or full-grid array) to source_ext on window cells under mask."""
        system = self.system
        system.add_masked(self._applied_source_window, system.window_mask(mask, f'{self.spec.slot} source'), density,
                          f'{self.spec.slot} source density')
        self._source_dirty = True

    def add_electrolyte(self, mask, concentrations, valences, temperature: float = 298.15,
                        bulk_potential: float = 0.0, model: str = 'linear') -> IonicMedium:
        """Ion species (concentrations [mol/L], valences) on window cells under mask (electrostatics only; held cells
        carry none; overlapping electrolytes add): model 'linear' (Debye-Hueckel) or 'nonlinear' (Boltzmann)."""
        if not self.spec.with_ions:
            raise ValueError(f"{self.spec.label} '{self.name}' has no electrolytes (electrostatics only)")
        if model not in ELECTROLYTE_MODELS:
            raise ValueError(f"electrolyte model must be one of {ELECTROLYTE_MODELS}, got {model!r}")
        if model == 'nonlinear' and self.azimuthal_order:
            raise ValueError(f"{self.spec.label} '{self.name}': a nonlinear electrolyte needs azimuthal_order 0 (the "
                             f"Boltzmann charge of an order-{self.azimuthal_order} potential is no single order)")
        if model == 'nonlinear' and self.drive_regions:
            raise ValueError(self._nonlinear_drive_text())
        mask_window = self.system.window_mask(mask, 'electrolyte').copy()
        medium = ionic_medium(mask_window, model, concentrations, valences, temperature, bulk_potential)
        self.ionic_media.append(medium)
        self._ion_mask = mask_window.copy() if self._ion_mask is None else self._ion_mask | mask_window
        self.system.operator_dirty = True
        return medium

    @property
    def nonlinear(self) -> bool:
        """True when an electrolyte uses the nonlinear (Boltzmann) model: step runs the damped Newton loop."""
        return any(medium.model == 'nonlinear' for medium in self.ionic_media)

    @property
    def ion_species_count(self) -> int:
        """Longest species list of the electrolytes (0 without one): the renderer lists c_ion_1 .. up to it."""
        return max((len(medium.valences) for medium in self.ionic_media), default=0)

    def ion_concentration(self, species_index: int):
        """Window float32 concentration [mol/L] of species `species_index` (0-based list entry) of every electrolyte at
        the current V (electrolyte.species_concentration; overlapping media add), 0 on held cells and without ions.
        Renderer only (c_ion_k are output fields, not state): computed on demand, its float64 temporaries stay below
        the electrolyte's ionic-diagonal memory item."""
        xp = self.xp
        potential = self._V_window.astype(np.float64)
        total = xp.zeros(potential.shape, dtype=np.float64)
        for medium in self.ionic_media:
            if species_index < len(medium.valences):
                concentration = species_concentration(
                    potential, medium.bulk_potential, medium.concentrations[species_index],
                    medium.valences[species_index], medium.temperature, medium.model, xp)
                total += xp.where(medium.mask_window, concentration, 0.0)
        return xp.where(self.system.fixed_user, 0.0, total).astype(DTYPE)

    def work_counters(self) -> dict:
        """The Newton loop's counters with a nonlinear electrolyte, else {} (the CG counters are the linear solver's,
        summary 'solvers' roles)."""
        if not self.nonlinear:
            return {}
        return {**self.newton.work_counters(), 'diagonal_refreshes': self.system.n_diagonal_refreshes}

    def add_electrolyte_region(self, region: ElectrolyteRegion) -> ElectrolyteRegion:
        """Keep an electrolyte feature's region for scalars(); returns it."""
        self.electrolytes.append(region)
        return region

    def mean_relative_permittivity(self, mask) -> float:
        """Mean of (eps_dc_xx + eps_dc_yy) / 2 over the window cells under mask (build-time syncs; NaN for an empty
        mask)."""
        materials = self.domain.materials
        mask_window = self.system.window_mask(mask, 'permittivity mean')
        window = self.system.window
        permittivity = 0.5 * (materials.eps_dc_xx[window].astype(np.float64) + materials.eps_dc_yy[window])
        n_cells = int(self.xp.count_nonzero(mask_window))
        return float(self.xp.where(mask_window, permittivity, 0.0).sum()) / n_cells if n_cells else math.nan

    def rebuild_operator(self) -> None:
        """Re-assemble the operator, held-cell elimination, anchor check and Jacobi preconditioner (the declared BCs and
        holds: superposition bases and unit responses are solved again at the next step)."""
        self._assemble()
        self._bases = self._unit_solve = self._drive_fluxes = None

    def warm_start_fields(self) -> dict:
        """Host copies of the window V and coupled source, to seed a build on the same mesh (sweep warm start)."""
        return {'V': np.array(to_host(self.system.unknown2d)), 'source': np.array(to_host(self._source_window))}

    def seed_warm_start(self, fields) -> tuple:
        """Write warm_start_fields() of another build (V on free cells, source); returns the state slots now seeded
        (the derived E, flux and q_joule wait for the next solve)."""
        self.system.seed_unknown(fields['V'])
        self.xp.copyto(self._V_window, self.system.unknown2d)
        self._extend_into_pml()
        self.xp.copyto(self._source_window, self.xp.asarray(fields['source'], dtype=DTYPE))
        self._source_dirty = True
        return ('V', self.spec.source_field)

    # --- snapshot solutions (FieldSnapshots): the full-grid fields the renderer reads (V, E, flux, sources, q_joule /
    # rho_ion; ion concentrations follow V), materials: the rendered xx / yy coefficient arrays ---
    def _solution_arrays(self) -> dict:
        fields = self.fields
        arrays = {name: getattr(fields, name) for name in ('V', 'E_x', 'E_y', 'flux_x', 'flux_y', 'source',
                                                            'source_ext', 'q_joule', 'rho_ion')}
        if self.motional is not None:
            arrays.update(self.motional.solution_arrays())
        return {name: array for name, array in arrays.items() if array is not None}

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in self.spec.coefficient_arrays[:2]}

    def solution_state(self, materials=False) -> dict:
        """FieldSnapshots.solution_state plus the drive-unit amplitudes of the fields, their time and (waveforms) the
        host basis fluxes (and fluxes to infinity): voltage() and the superposed held_flux / exterior flux read them
        (host scalars; the stored bases are not copied). Without waveforms held_flux reads the live system, as every
        FieldSnapshots solver."""
        fluxes = self._basis_fluxes
        return {**super().solution_state(materials), 'amplitudes': dict(self._amplitudes),
                'drive_time': self._drive_time,
                'basis_fluxes': None if fluxes is None else {unit: list(values) for unit, values in fluxes.items()},
                'basis_exterior': dict(self._basis_exterior)}

    def restore_solution(self, state) -> None:
        super().restore_solution(state)
        self._amplitudes = dict(state['amplitudes'])   # reassigned per superposition / drive solve, never mutated
        self._drive_time = state['drive_time']
        fluxes = state['basis_fluxes']
        self._basis_fluxes = None if fluxes is None else {unit: list(values) for unit, values in fluxes.items()}
        self._basis_exterior = dict(state['basis_exterior'])

    def add_held_region(self, region: HeldRegion) -> HeldRegion:
        """Keep a voltage / terminal region for scalars(); returns it. Non-voltage drives go through add_drive_region."""
        if region.drive != 'voltage':
            raise ValueError(f"held region '{region.name}' (drive {region.drive}): use add_drive_region")
        self.held_regions.append(region)
        return region

    @property
    def flux_unit(self) -> str:
        """Unit of held_flux: per unit z length (A/m, C/m), whole rings when axisymmetric (A, C), per unit area on a 1D
        slab (A/m^2, C/m^2: its one cell across is 1 m wide)."""
        if self.axisymmetric:
            return self.spec.ring_flux_unit
        coordinates = self.system.domain.coordinates
        return f'{self.spec.flux_unit}^2' if coordinates.line and not coordinates.polar else self.spec.flux_unit

    def scalars(self) -> dict:
        """current_<feature> or charge_<feature> [flux_unit] = held_flux of every kept region, voltage_<feature> [V] of
        every non-voltage drive (DRIVE_VOLTAGE_PREFIX), ionic_strength_<feature> [mol/L] / debye_length_<feature> [m]
        of every electrolyte; {} before a solve."""
        if self.system.n_solves == 0:
            return {}
        prefix = HELD_SCALAR_PREFIXES[self.kind]
        scalars = {f'{prefix}{region.name}': self.held_flux(region) for region in self.held_regions}
        scalars.update({f'{DRIVE_VOLTAGE_PREFIX}{region.name}': self.voltage(region) for region in self.drive_regions})
        if self.motional is not None:
            scalars.update(self.motional.scalars(self))
        if self._infinite is not None:
            scalars[EXTERIOR_SCALAR_NAMES[self.kind]] = self._exterior_flux()
        return {**scalars, **electrolyte_scalars(self.electrolytes)}

    def _exterior_flux(self) -> float:
        """exterior_current / exterior_charge [flux_unit] with an infinite-element layer: the flux leaving through the
        outer faces it reaches (held at 0: to infinity), > 0 out, x 2 per model mirror plane (the images share the
        exterior); waveforms: the basis fluxes at the amplitudes of the current fields."""
        if self.waveforms:
            if self._bases is None or not self._amplitudes:
                raise RuntimeError(f"{self.spec.label} '{self.name}': the flux to infinity needs a step after the "
                                   'last change')
            flux = sum(self._amplitudes[unit] * value for unit, value in self._basis_exterior.items())
        else:
            flux = self._live_exterior_flux()
        mirror = touch_factor(self.mirror_faces, self.mirror_faces) if self.mirror_faces else 1.0
        return float(flux) * mirror

    def _live_exterior_flux(self) -> float:
        """Drawn-half flux leaving through the layer's outer faces in the last solve (> 0 out)."""
        return -sum(self.system.face_inward_flux(face) for face in self._infinite.faces)

    def held_flux(self, region: HeldRegion) -> float:
        """Flux [flux_unit: A/m, C/m; axisymmetric A, C] leaving the held faces / cells of `region` (> 0 out);
        faces a later feature re-set (no longer its held BC) are skipped; held cells: sum of A V - b; x
        mirror_factor(region) (its images under the model's mirror planes), applied here once: _region_flux and the
        basis fluxes stay drawn-half values. Waveforms: the basis fluxes x the amplitudes of the current fields; a
        charge / current drive returns its target (to the solve tolerance)."""
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the flux of '{region.name}' needs a solve first")
        if self.waveforms:   # superposed: the basis fluxes at the amplitudes of the current fields
            if self._bases is None or not self._amplitudes:
                raise RuntimeError(f"{self.spec.label} '{self.name}': the flux of '{region.name}' needs a step after "
                                   'the last change')
            index = self._held_index(region)
            flux = sum(self._amplitudes[unit] * fluxes[index] for unit, fluxes in self._basis_fluxes.items())
        else:
            flux = self._region_flux(region, {face: getattr(self.bcs, face) for face in region.faces})
        return float(flux) * self.mirror_factor(region)

    def _held_index(self, region) -> int:
        index = next((position for position, kept in enumerate(self.held_regions) if kept is region), None)
        if index is None:
            raise ValueError(f"held region '{region.name}' was not added with add_held_region / add_drive_region")
        return index

    def mirror_factor(self, region: HeldRegion) -> float:
        """core.mirror.touch_factor of the mirror faces `region` touches: a held outer face on the plane or meeting it
        (any face but the opposite one), held cells reaching the window edge layer there."""
        touched = set()
        for mirror in self.mirror_faces:
            if faces_touch_mirror(mirror, region.faces):
                touched.add(mirror)
            elif region.mask_window is not None:
                axis = 'xyz'.index(mirror[0])
                layer = [slice(None)] * region.mask_window.ndim
                layer[axis] = 0 if mirror.endswith('lo') else -1
                if bool(region.mask_window[tuple(layer)].any()):
                    touched.add(mirror)
        return touch_factor(self.mirror_faces, touched)

    def _region_flux(self, region, face_bcs) -> float:
        """held_flux of the last assembly (drawn half); a face counts while face_bcs[face] (the declared BCs) is still
        the region's BC (_holds_face)."""
        still_held_faces = [face for face in region.faces if self._holds_face(region, face, face_bcs[face])]
        flux = sum(self.system.face_inward_flux(face) for face in still_held_faces)
        if region.mask_window is not None:
            flux += self.system.fixed_region_outflow(region.mask_window)
        return float(flux)

    # --- internals ------------------------------------------------------------

    def _coefficients(self):
        """(c_xx, c_yy, c_xy) float32 window coefficients scaled by the kind's coefficient scale, for
        DiffusionSystem.assemble, which makes its own solve-dtype copies: the MaterialGrid window views at scale 1
        (sigma_dc), else float32 scaled temporaries (eps0 eps_dc: one more float32 rounding of the float32 material
        values, ~6e-8 relative). Never solve-dtype copies: the caller's references live through the whole assemble,
        so float64 ones would sit beside assemble's own through the factorisation / multigrid setup (the build peak)."""
        materials = self.domain.materials
        window = self.system.window
        views = tuple(getattr(materials, array_name)[window] for array_name in self.spec.coefficient_arrays)
        scale = self.spec.coefficient_scale
        return views if scale == 1.0 else tuple(values * DTYPE(scale) for values in views)

    def _assemble(self, potential=None, diagonal_only=False):
        """Assemble with the ionic diagonal linearised at `potential` (float64 window; None = the current V; exact for
        linear electrolytes); diagonal_only: DiffusionSystem.refresh_diagonal when only that diagonal changed."""
        system = self.system
        if self.ionic_media:
            self._write_ionic_diagonal(system.unknown2d if potential is None else potential)
            # held cells are ideal conductors without ions (cleared here: cells held later too)
            system.set_diagonal_loss(system.fixed_user, 0.0, 0.0, 0.0)
        if diagonal_only and system.refresh_diagonal():
            return
        self._assemble_coefficients()
        self._face_scales = {}   # the faces of self.bcs (a superposition state overwrites this after its assembly)

    def _assemble_coefficients(self):
        """DiffusionSystem.assemble of the scaled coefficient windows and the declared BCs."""
        c_xx, c_yy, c_xy = self._coefficients()
        self.system.assemble(c_xx, c_yy, c_xy, self.bcs, 0.0)

    def _ionic_terms(self, potential):
        """(rho_ion [C/m^3], screening -d rho_ion / dV [F/m^3]) of every electrolyte at a window potential (float64)."""
        xp = self.xp
        potential = potential.astype(np.float64, copy=False)
        charge = xp.zeros(potential.shape, dtype=np.float64)
        screening = xp.zeros(potential.shape, dtype=np.float64)
        for medium in self.ionic_media:
            if medium.model == 'nonlinear':
                medium_charge, medium_screening = boltzmann_terms(
                    potential, medium.bulk_potential, medium.densities, medium.valences, medium.temperature, xp)
            else:
                medium_charge = -medium.coefficient * (potential - medium.bulk_potential)
                medium_screening = medium.coefficient
            charge += xp.where(medium.mask_window, medium_charge, 0.0)
            screening += xp.where(medium.mask_window, medium_screening, 0.0)
        return charge, screening

    def _write_ionic_diagonal(self, potential):
        """Replace the diagonal on the electrolyte cells by the tangent of rho_ion at `potential`: rho_ion(V) ~
        -k0 (V - V_ext), k0 the screening, V_ext = V0 + rho_ion(V0) / k0 (linear: the k-weighted bulk potential).
        set_diagonal_loss, never add_diagonal_loss: every assembly / Newton iteration rewrites the whole ionic term."""
        xp = self.xp
        potential = potential.astype(np.float64, copy=False)
        charge, screening = self._ionic_terms(potential)
        screens = screening > 0.0
        external = xp.where(screens, potential + charge / xp.where(screens, screening, 1.0), 0.0)
        self.system.set_diagonal_loss(self._ion_mask, screening, external, 0.0)

    def _solve_nonlinear(self):
        """Damped Newton on V (core.damped_iteration): each iteration refreshes the ionic tangent at the current V (a
        full assembly only when more changed), warm-starts the CG there and solves; converged on max |dV| / (min V_T /
        max |z|) of the nonlinear electrolytes."""
        system = self.system
        scale = min(thermal_voltage(medium.temperature) / max(abs(valence) for valence in medium.valences)
                    for medium in self.ionic_media if medium.model == 'nonlinear')
        potential = system.unknown2d.astype(np.float64)

        def propose(current):
            self._assemble(current, diagonal_only=True)
            system.seed_unknown(current)
            system.build_rhs(self._source_window, self._applied_source_window)
            system.solve()
            return system.unknown2d.astype(np.float64)

        if not self.newton.run(potential, propose, scale):
            self.runtime_warnings.append(self.newton.last_warning)
        system.seed_unknown(potential)   # unconverged: the damped state (converged: the last solution already)
        clipped = self._boltzmann_clip_reach(potential)
        if clipped >= MAX_BOLTZMANN_EXPONENT:
            self.runtime_warnings.append(
                f"electrostatics '{self.name}': |z (V - V_bulk)| / V_T reaches {clipped:.3g} in a nonlinear "
                f'electrolyte; the Boltzmann factor is clipped at exp({MAX_BOLTZMANN_EXPONENT:g}) there, so rho_ion '
                'and the ion concentrations are capped (point ions are unphysical far below this)')

    def _boltzmann_clip_reach(self, potential) -> float:
        """Largest |z (V - V_bulk)| / V_T over the nonlinear electrolyte cells of a window potential (one sync per
        medium)."""
        xp = self.xp
        reach = 0.0
        for medium in self.ionic_media:
            if medium.model != 'nonlinear':
                continue
            reduced = xp.abs(potential - medium.bulk_potential) / thermal_voltage(medium.temperature)
            peak = float(xp.max(xp.where(medium.mask_window, reduced, 0.0)))
            reach = max(reach, peak * max(abs(valence) for valence in medium.valences))
        return reach

    # --- superposition of drive units (TerminalWaveforms, non-voltage HeldRegions; None = the undriven rest) -----

    def _holds_face(self, region, face, bc) -> bool:
        """True while the declared BC `bc` of `face` is still `region`'s: a non-voltage drive's own unit BC, else
        _face_held_by (dirichlet at region.voltage, Stern layer robin) unless a drive region's unit BC took the face."""
        unit = self._face_unit(face, bc)
        if region.drive != 'voltage':
            return unit is region
        return _face_held_by(bc, region) and not isinstance(unit, HeldRegion)

    def _face_unit(self, face, bc):
        """Drive unit owning outer face `face` whose declared BC is `bc` (the waveform or non-voltage region that set
        it, while it still holds it), else None (undriven)."""
        driven = self._driven_faces.get(face)
        return driven[0] if driven is not None and driven[1] is bc else None

    def _hold_state(self, scales, saved_bcs):
        """Put the live assembly in one superposition state: every outer face and held cell at its declared value x the
        scale of its unit (scales: unit -> factor, a unit not listed 0, None = the undriven faces and holds; saved_bcs
        the declared BCs). Values only change: update_face_value on the faces whose scale in the live assembly
        (_face_scales) differs, set_fixed + refresh_held_values; anything else assembles with the scaled BCs swapped
        onto self.bcs, restored before returning (set_face_bc would dirty the operator)."""
        system = self.system
        face_scales = {face: scales.get(self._face_unit(face, bc), 0.0) for face, bc in saved_bcs.items()}
        refreshed = True
        for face, bc in saved_bcs.items():
            scale = face_scales[face]
            # a zero value (insulated face) is the same at any scale: no update (wrap faces would refuse one)
            if refreshed and scale != self._face_scales.get(face, 1.0) and _bc_value(bc) != 0.0:
                refreshed = system.update_face_value(face, bc, _scaled_bc(bc, scale))
                if refreshed:
                    self._face_scales[face] = scale
        zero = None
        for unit, mask_window, potential in self._cell_holds:
            scale = scales.get(unit, 0.0)
            if scale == 0.0:
                if zero is None:
                    zero = self.xp.zeros((), dtype=system.dtype)
                value = zero
            else:
                value = potential if scale == 1.0 else potential * scale
            system.set_fixed(mask_window, value)
        if refreshed and (system.refresh_held_values() or not system.operator_dirty):
            return
        try:
            for face, bc in saved_bcs.items():
                setattr(self.bcs, face, _scaled_bc(bc, face_scales[face]))
            self._assemble()
        finally:
            for face, bc in saved_bcs.items():
                setattr(self.bcs, face, bc)
        self._face_scales = {face: scale for face, scale in face_scales.items() if scale != 1.0}

    def _check_voltage_reference(self, regions, saved_bcs):
        """ValueError unless something besides the non-voltage regions fixes the potential level: a voltage hold
        (held cells, or a dirichlet / robin h > 0 outer face no drive region owns), an electrolyte, azimuthal order
        != 0 or an antiperiodic angle wrap. Without one a floating region's potential is undetermined."""
        if self.ionic_media or self.azimuthal_order or self.system.wrap_sign < 0:
            return
        if any(not isinstance(unit, HeldRegion) for unit, _, _ in self._cell_holds):
            return
        if any((bc.kind == 'dirichlet' or (bc.kind == 'robin' and bc.h > 0.0))
               and not isinstance(self._face_unit(face, bc), HeldRegion) for face, bc in saved_bcs.items()):
            return
        raise ValueError(f"{self.spec.label} '{self.name}': the floating / charge / current-driven regions "
                         f"{', '.join(region.name for region in regions)} need a voltage reference: a voltage / "
                         'terminal feature with drive voltage, a held (voltage) outer face or an electrolyte; without '
                         'one their potentials are undetermined')

    def _drive_unit_solve(self, regions, response):
        """terminal_network.UnitSolve of the drawn-half response (rows: the non-voltage regions; columns: the known
        units, then one per region); keeps their held_regions indices and mirror factors (build-time syncs)."""
        self._drive_indices = tuple(self._held_index(region) for region in regions)
        self._drive_factors = np.array([self.mirror_factor(region) for region in regions], dtype=np.float64)
        try:
            return UnitSolve(np.asarray(response, dtype=np.float64))
        except ValueError as error:
            raise ValueError(f"{self.spec.label} '{self.name}': the floating / charge / current-driven regions "
                             f"{', '.join(region.name for region in regions)}: {error}") from error

    def _drawn_targets(self, regions):
        """Flux targets of the non-voltage regions as drawn-half values (floating: 0)."""
        return mirror_drawn([region.target for region in regions], self._drive_factors)

    def _unit_source_density(self):
        """Source density of the unit solves: 0 (0-d), or with a linear electrolyte of non-zero bulk potential minus
        its bulk drive (the ionic diagonal puts k V_bulk = rho_ion(V = 0) into the rhs; none on held cells), so a unit
        solve stays source-free (float32: ~1e-7 relative of that drive)."""
        xp = self.xp
        if self._zero_sources is None:
            self._zero_sources = xp.zeros((), dtype=DTYPE)   # 0-d: the source kernels broadcast it
        if not any(medium.bulk_potential != 0.0 for medium in self.ionic_media):
            return self._zero_sources
        system = self.system
        charge, _ = self._ionic_terms(xp.zeros(system.window_shape, dtype=np.float64))
        return xp.where(system.fixed_user, 0.0, -charge).astype(DTYPE)

    def _solve_drives(self):
        """Non-voltage regions without waveforms (no stored bases; the live solve is a real one, so E, J / D, q_joule,
        rho_ion and every held flux are exact): after an operator change one unit solve per region (its faces and cells
        at 1 V, every other hold, BC value and source 0) gives the drawn-half response R; then a held solve with the
        regions at their last potentials a (0 at first) and every source gives their fluxes f, a <- a + R^-1
        (targets - f) (UnitSolve), and when a moved a last held solve at a. Held values alone changing
        (set_held_voltage) keep R; a target change alone (set_drive_target) skips the first held solve."""
        system = self.system
        regions = self.drive_regions
        saved_bcs = {face: getattr(self.bcs, face) for face in system.faces}
        stale = system.operator_dirty or self._drive_fluxes is None
        if self._unit_solve is None or (system.operator_dirty and not system.refresh_held_values()):
            self._check_voltage_reference(regions, saved_bcs)
            self._unit_sources = self._unit_source_density()
            response = np.empty((len(regions), len(regions)))
            # an iterative solve that starts at a 1 V unit solution leaves its rounding in one of 1 nV: start put back
            start = system.unknown2d.copy()
            for column, region in enumerate(regions):
                self._hold_state({region: 1.0}, saved_bcs)
                system.build_rhs(self._unit_sources, self._zero_sources)
                system.solve()
                response[:, column] = [self._region_flux(kept, saved_bcs) for kept in regions]
                system.seed_unknown(start)
            self._drive_response = response
            self._unit_solve = self._drive_unit_solve(regions, response)
            stale = True
        if self._drive_amplitudes is None or self._drive_amplitudes.shape != (len(regions),):
            self._drive_amplitudes = np.zeros(len(regions))
        amplitudes = self._drive_amplitudes
        if stale or self._source_dirty:
            self._solve_held_drives(regions, amplitudes, saved_bcs)
        solved = self._unit_solve(self._drive_fluxes - self._drive_response @ amplitudes,
                                  self._drawn_targets(regions), np.zeros(0))
        if not np.array_equal(solved, amplitudes):
            self._solve_held_drives(regions, solved, saved_bcs)
        self._drive_amplitudes = solved
        self._amplitudes = dict(zip(regions, solved.tolist()))

    def _solve_held_drives(self, regions, amplitudes, saved_bcs):
        """Solve with every source and undriven hold, the non-voltage regions held at `amplitudes` [V]; keeps their
        drawn-half fluxes (host)."""
        system = self.system
        self._hold_state({None: 1.0, **dict(zip(regions, amplitudes.tolist()))}, saved_bcs)
        system.build_rhs(self._source_window, self._applied_source_window)
        system.solve()
        self._drive_fluxes = np.array([self._region_flux(region, saved_bcs) for region in regions])

    def _step_superposed(self, t, dt):
        """Waveforms: (re)solve the stored bases when stale (all after an operator change, the base one after a source
        change), then write V, E, D = base + sum_u a_u basis_u at time = t + dt (t for dt inf) and sample the probes
        there: a waveform's amplitude is s(time), a non-voltage region's comes from the UnitSolve of its target (host
        values: no device sync per step)."""
        system = self.system
        if self._bases is None or system.operator_dirty or system.n_solves == 0:
            self._solve_bases()
        elif self._source_dirty:   # the live assembly is the base one (solved last)
            self._solve_basis(None, {face: getattr(self.bcs, face) for face in system.faces})
        self._source_dirty = False
        self._drive_dirty = False
        time = t + dt if dt is not None and math.isfinite(dt) else t
        self._superpose(time)
        self._record_probes(time, time > 0.0)   # as quasi_static_step: a sample at the same time > 0 is replaced

    def _solve_bases(self):
        """Waveforms: one stored basis per drive unit (each distinct waveform: its holds at their voltage; each
        non-voltage region: its faces and cells at 1 V; every other hold, BC value and source 0), then the base solve
        (undriven holds, BCs and sources; every unit 0), which stays the live assembly; then the UnitSolve of the
        non-voltage regions from their fluxes per basis."""
        if self.ionic_media:
            raise ValueError(f"{self.spec.label} '{self.name}': driven terminals (waveform) cannot be combined with an "
                             'electrolyte (the superposition needs a source-free linear operator)')
        system = self.system
        saved_bcs = {face: getattr(self.bcs, face) for face in system.faces}
        regions = self.drive_regions
        if regions:
            self._check_voltage_reference(regions, saved_bcs)
        if self._zero_sources is None:
            self._zero_sources = self.xp.zeros((), dtype=DTYPE)   # 0-d: the source kernels broadcast it
        self._units = (*self.waveforms, *regions)
        # the stale bases go before the new ones are solved (one set alive; the base-only re-solve reuses its buffer)
        self._bases, self._basis_fluxes, self._amplitudes, self._unit_solve = {}, {}, {}, None
        self._basis_exterior = {}
        start = system.unknown2d.copy()
        for unit in (*self._units, None):
            # the bases differ only in held / face values: an assembled operator is re-eliminated, not rebuilt
            self._hold_state({unit: 1.0}, saved_bcs)
            system.seed_unknown(start)   # not the last basis: _solve_drives
            self._solve_basis(unit, saved_bcs)
        if regions:
            indices = [self._held_index(region) for region in regions]
            self._unit_solve = self._drive_unit_solve(
                regions, [[self._basis_fluxes[unit][index] for unit in self._units] for index in indices])

    def _solve_basis(self, unit, saved_bcs):
        """Solve the assembled basis of `unit` (sources only in the base one, unit None), keep V, E, D (into its kept
        buffer when it has one: the base-only re-solve after a source change) and the held-region fluxes."""
        system = self.system
        if unit is None:
            system.build_rhs(self._source_window, self._applied_source_window)
        else:
            system.build_rhs(self._zero_sources, self._zero_sources)
        system.solve()
        xp = self.xp
        xp.copyto(self._V_window, system.unknown2d)
        self._update_derived_fields()
        fields, window = self.fields, system.window
        basis = self._bases.get(unit)
        if basis is None:
            basis = self._bases[unit] = xp.empty((_DRIVEN_QUANTITIES, *system.window_shape), dtype=DTYPE)
        for plane, array in zip(basis, (fields.V, fields.E_x, fields.E_y, fields.flux_x, fields.flux_y)):
            xp.copyto(plane, array[window])
        self._basis_fluxes[unit] = [self._region_flux(region, saved_bcs) for region in self.held_regions]
        if self._infinite is not None:
            self._basis_exterior[unit] = self._live_exterior_flux()

    def _superposition_amplitudes(self, time) -> dict:
        """{unit: amplitude} at `time` (None: 1): s(time) of each waveform, the UnitSolve potentials of the non-voltage
        regions (their drawn-half targets against the base flux and the waveform terms)."""
        waveforms = [unit for unit in self._units if isinstance(unit, TerminalWaveform)]
        known = np.array([waveform(time) for waveform in waveforms], dtype=np.float64)
        amplitudes = {None: 1.0, **dict(zip(waveforms, known.tolist()))}
        if self._unit_solve is not None:
            regions = [unit for unit in self._units if isinstance(unit, HeldRegion)]
            base = np.array([self._basis_fluxes[None][index] for index in self._drive_indices])
            solved = self._unit_solve(base, self._drawn_targets(regions), known)
            amplitudes.update(zip(regions, solved[len(waveforms):].tolist()))
        return amplitudes

    def _superpose(self, time):
        """V, E, D of the window = base + sum_u a_u basis_u (float32, in place on the fields' window views; a_u of
        _superposition_amplitudes), edge-extended into the PML ring."""
        xp = self.xp
        amplitudes = self._superposition_amplitudes(time)
        fields, window = self.fields, self.system.window
        views = tuple(array[window] for array in (fields.V, fields.E_x, fields.E_y, fields.flux_x, fields.flux_y))
        base = self._bases[None]
        written = False
        for unit in self._units:
            value = amplitudes[unit]
            if value != 0.0:
                if written:
                    _add_basis(*self._bases[unit], DTYPE(value), *views)
                else:
                    _superpose_basis(*base, *self._bases[unit], DTYPE(value), *views)
                    written = True
        if not written:   # every amplitude 0 (e.g. waveforms at t = 0): the base alone
            for plane, view in zip(base, views):
                xp.copyto(view, plane)
        self._extend_into_pml()
        for destination, source in self._derived_pml_copies:
            xp.copyto(destination, source)
        self._amplitudes = amplitudes
        self._drive_time = float(time)
        self._n_superpositions += 1

    def _update_derived_fields(self):
        """E (-grad V from the axis face fluxes), flux (J or D, + the xy cross part) and q_joule, rho_ion on the window
        (E and flux 0 in held cells, E 0 in non-conducting cells), edge-extended into the PML ring like V."""
        system = self.system
        window = system.window
        fields = self.fields
        c_xx, c_yy = system.assembled_c_xx, system.assembled_c_yy
        flux_x, flux_y = system.axis_flux_at_centres()   # fresh solve-dtype arrays: updated in place below
        xp = self.xp
        fields.E_x[window] = xp.where(c_xx > 0, flux_x / xp.where(c_xx > 0, c_xx, 1.0), 0.0)
        fields.E_y[window] = xp.where(c_yy > 0, flux_y / xp.where(c_yy > 0, c_yy, 1.0), 0.0)
        cross_flux = system.cross_flux_at_centres()
        if cross_flux is not None:   # sigma_dc_xy / eps_dc_xy: -c_xy (dV/dy, dV/dx)
            flux_x += cross_flux[0]
            flux_y += cross_flux[1]
            del cross_flux
        if self.motional is not None:   # J = sigma (E + u x B): E stays -grad V
            self.motional.add_centre_flux(system, flux_x, flux_y)
        fields.flux_x[window] = flux_x
        fields.flux_y[window] = flux_y
        del flux_x, flux_y   # gone before the dissipation / ionic temporaries (the flux post-processing phase peak)
        if self.motional is not None:   # J_z, J x B and q_joule = |J|^2 / sigma at the centres (+ the checks)
            self.motional.publish(self)
        elif fields.q_joule is not None:
            fields.q_joule[window] = system.dissipation_density()
        if self.ionic_media:   # exact at the solved V (the solve used the tangent at the previous Newton iterate)
            charge, _ = self._ionic_terms(system.unknown2d)
            fields.rho_ion[window] = xp.where(system.fixed_user, 0.0, charge)
        if self._infinite is not None:   # stretched-coordinate values in the layer: read 0 (as on element meshes)
            q_joule = None if fields.q_joule is None else fields.q_joule[window]
            self._infinite.zero_fields(fields.E_x[window], fields.E_y[window], fields.flux_x[window],
                                       fields.flux_y[window], q_joule)
        for destination, source in self._derived_pml_copies:
            xp.copyto(destination, source)

    def _applied_source_changed(self):
        self._source_dirty = True

    def _indicator_flux(self):
        """error_indicator's flux: the superposed J / D fields with driven terminals (the live assembly holds the DC
        basis), else None (the system's solve-precision flux)."""
        if not self.waveforms:
            return None
        window = self.system.window
        return self.fields.flux_x[window], self.fields.flux_y[window]
