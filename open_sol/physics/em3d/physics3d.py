"""EMPhysics3D: the PhysicsSolver of em_fdtd_3d (engine3d on a Domain3D) with dipole / plane-wave / mode / beam
sources, point probes, flux planes / boxes, DFT layers, mode monitors, far fields, PEC (conformal: conformal_pec3d),
poles and the harmonic FDTD hooks."""
import math
from collections.abc import Mapping

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import DTYPE, EPS0, FACES_3D, MU0
from ...core.cut_cells import union_test
from ...core.mirror import MIRROR_SIGNS, plane_wave_mirror_issue
from ...core.model_check import model_check_of
from ...core.solver_base import PhysicsSolver
from ...solvers.explicit_kernels import SPECTRUM_PRECISIONS
from ..em import _make_temporal, _pole_label, _pole_step_term, _resolve_frequencies, _resolve_frequency
from ..em.materials import POLE_AXES, AxisPole, material_state
from ..em.monitors import NONLINEAR_HARMONIC_ORDER, dft_sample_interval
from .boundaries3d import AXES, solver_boundary_config_3d
from .conformal_pec3d import STABILITY_BAND_CELLS, build_conformal_pec_3d
from .engine3d import COMPONENT_AXES, MAX_MATERIAL_IDS, FDTDEngine3D
from .fem_tensor3d import SHEAR_ARRAYS, SHEAR_SHIFT_SLOTS
from .gain3d import GainRegion3D
from .gaussian_beam3d import (BEAM_PROFILES, MIRROR_BEAM_CONSEQUENCE, PERIODIC_BEAM_CONSEQUENCE, BeamSource3D,
                              beam_frame, mirror_issue)
from .harmonic3d import HarmonicAccumulator3D
from .layered_far_field3d import exterior_face_problems
from .layered_near_to_far3d import LayeredNearToFar3D
from .interface_tensor3d import calibrated_boxes
from .mode_ports3d import (MODE_DIRECTIONS, ModeMonitor3D, ModeSource3D, axis_permittivity, port_axes, port_span)
from .monitors3d import DFTPlane3D, FluxBox3D, PlaneFlux3D, point_probe
from .near_to_far3d import NearToFar3D
from .nonlinear3d import NonlinearMedia3D
from .renderer3d import EMRenderer3D
from .sources3d import DIPOLE_ORIENTATIONS, DipoleSource3D, nearest_face
from .subpixel_smoothing3d import SubpixelSmoothing3D
from .tensor_update3d import refuse_tensor_faces, uncoupled_cells
from .tfsf3d import PLANE_WAVE_DIRECTIONS, PlaneWaveSource3D

# MaterialGrid arrays the engine may read: eps_r, sigma_e, mu_r always (material_schema), eps_xx / eps_yy / sigma_m when
# the model allocated them (optional_material_schema)
MATERIAL_ARRAYS = ('eps_r', 'eps_xx', 'eps_yy', 'sigma_e', 'mu_r', 'sigma_m')
PERMITTIVITY_SLOT = 'eps_r_update'
PERMITTIVITY_SLOTS = {PERMITTIVITY_SLOT: 'eps_r', 'eps_xx_update': 'eps_xx', 'eps_yy_update': 'eps_yy'}
HALF_STORAGE_PEAK = 16.0   # stored units of the estimated peak field: ~4000x headroom below the fp16 max
_YEE_COMPONENTS = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')   # Fields3D arrays (the real set; Bloch's imag set is not shown)


class EM3DSlots:
    """permittivity_arrays and inject_source of the 3D EM physics (em_fdtd_3d, em_fdfd_3d on tensor grids and
    tetrahedra); type_label names the type in messages."""

    type_label = ''

    @property
    def permittivity_arrays(self) -> tuple:
        """Permittivity arrays the solver reads: eps_r (E_z, and E_x / E_y unless eps_xx / eps_yy are allocated)."""
        allocated = self.domain.materials.property_names()
        return tuple(array for array in PERMITTIVITY_SLOTS.values() if array in allocated)

    def inject_source(self, name, array):
        """Copy a coupling's array into the permittivity array of slot `name` (eps_r_update, eps_xx_update /
        eps_yy_update when allocated), then materials_changed."""
        array_name = PERMITTIVITY_SLOTS.get(name)
        if array_name not in self.permittivity_arrays:
            valid = [slot for slot, array in PERMITTIVITY_SLOTS.items() if array in self.permittivity_arrays]
            raise ValueError(f"{self.type_label} accepts the source slots of its allocated permittivity arrays "
                             f"({', '.join(valid)}), got {name!r}")
        materials = self.domain.materials
        target = getattr(materials, array_name)
        if array_name in materials.parked:   # host array (MaterialGrid.park): one transfer
            np.copyto(target, np.asarray(to_host(array), dtype=target.dtype))
        else:
            xp = self.domain.xp
            xp.copyto(target, xp.asarray(array, dtype=target.dtype))
        self.materials_changed((array_name,))


class StaticEM3DContract(EM3DSlots):
    """The quasi-static contract of the eigen-solved 3D EM physics (em_fdfd_3d: tensor grids and tetrahedra): no time
    stepping, state = the permittivity arrays, sigma_e and 'q_accum': None."""

    def prepare(self, domain):
        return

    def step(self, t=None, dt=None):
        """Nothing: the eigenfrequency study drives this physics (solve_eigenfrequencies)."""
        return

    def dt_limit(self) -> float:
        return math.inf

    def state(self):
        """The permittivity arrays, sigma_e and 'q_accum': None (loss-protocol key, never a field); parked arrays
        (em_fdfd_3d definition _parked_material_arrays) read as device copies (em.materials.material_state)."""
        materials = self.domain.materials
        state = {name: getattr(materials, name) for name in self.permittivity_arrays}
        state['sigma_e'] = materials.sigma_e
        state['q_accum'] = None
        return material_state(state, materials)


def complex_cell_materials(materials, omega, pole_regions) -> tuple:
    """([eps_x, eps_y, eps_z] host complex128 = background - j sigma_e / (omega eps0) + chi of each pole on its region,
    the host float64 backgrounds (axis_permittivity: eps_r where eps_xx / eps_yy are not allocated), host complex128 mu
    - j sigma_m / (omega mu0)) of em_fdfd_3d cells or elements; pole_regions = [(pole, index of its region (window
    slices or Ellipsis), its mask)], an AxisPole joining its own component alone."""
    allocated = materials.property_names()

    def host(name):
        return np.asarray(to_host(getattr(materials, name)), dtype=np.float64)

    common = -1j * host('sigma_e') / (omega * EPS0)   # common to the three components
    along = {}   # component -> chi of the poles acting along its axis only
    for pole, index, mask in pole_regions:
        if isinstance(pole, AxisPole):
            own = along.setdefault(POLE_AXES.index(pole.axis), np.zeros_like(common))
            own[index] += complex(pole.pole.susceptibility(omega)) * np.asarray(to_host(mask), dtype=np.float64)
            continue
        common[index] += complex(pole.susceptibility(omega)) * np.asarray(to_host(mask), dtype=np.float64)
    backgrounds = [np.asarray(to_host(axis_permittivity(materials, axis)), dtype=np.float64) for axis in range(3)]
    mu = host('mu_r').astype(np.complex128)
    if 'sigma_m' in allocated:
        mu -= 1j * host('sigma_m') / (omega * MU0)
    cell_eps = [background + common for background in backgrounds]
    for axis, own in along.items():
        cell_eps[axis] += own
    return cell_eps, backgrounds, mu


class _EngineState(Mapping):
    """state() of EMPhysics3D, values made on access only: 'q_accum' a full-grid float32 copy of the engine's loss-box
    accumulator (0 outside it; None before accumulation), 'eps_r' the device array (a device copy when parked), under
    half_storage the six components float32 copies in V/m / A/m; the rest as stored."""

    def __init__(self, state, engine):
        self._state = state
        self._engine = engine

    def __getitem__(self, name):
        value = self._state[name]
        if name == 'q_accum':
            return self._engine.q_grid(self._engine.q_accum)
        if name == 'eps_r':   # a device copy when parked (MaterialGrid.device_array)
            return self._engine.domain.materials.device_array('eps_r')
        if name not in COMPONENT_AXES or self._engine.precision == 'single':
            return value
        return value.astype(DTYPE) * DTYPE(self._engine.field_scale(name))

    def __contains__(self, name):
        return name in self._state

    def __iter__(self):
        return iter(self._state)

    def __len__(self):
        return len(self._state)


class EMPhysics3D(EM3DSlots, PhysicsSolver):
    """3D FDTD on a Domain3D: engine, sources, monitors; materials_changed marks the material index dirty (rebuilt
    with the source calibrations before the next step). EM loss protocol: take_absorbed_power / state()['q_accum']."""

    name = 'em'
    type_label = 'em_fdtd_3d'
    # cylindrical (r, phi, z) sectors (symmetry 2.21, scripts only: the em_fdtd_3d PhysicsType stays Cartesian until
    # the model path exists; engine3d header): dipoles, probes, DFT layers, PEC, poles, losses and harmonic FDTD; the
    # items whose placement or weights read Cartesian widths refuse a sector (_require_cartesian)
    coordinate_grids = ('cartesian', 'polar')

    def __init__(self, domain, precision='single', park_arrays=(), spectrum_precision='double'):
        if getattr(domain, 'dimensions', 2) != 3:
            raise ValueError('EMPhysics3D needs a Domain3D (a model with domain size_z)')
        if spectrum_precision not in SPECTRUM_PRECISIONS:
            raise ValueError(f"spectrum_precision must be one of {', '.join(SPECTRUM_PRECISIONS)}, got "
                             f'{spectrum_precision!r}')
        self.domain = domain
        # flux plane / box, far-field and mode-monitor spectra (monitors3d.SpectrumStore): the stepper's
        # spectrum_precision
        self.spectrum_precision = spectrum_precision
        self.boundary_config = solver_boundary_config_3d(domain)
        # park_arrays: MaterialGrid arrays parked on the host at finalize (FDTDEngine3D; readers here take them through
        # device_array or the engine tables)
        self.engine = FDTDEngine3D(domain, self.boundary_config, precision, park_arrays=park_arrays)
        self.fields = self.engine.fields
        self.sources = []
        self.monitors = []
        self.design = None             # fdtd_adjoint3d.DesignAdjoint3D once a design region or an objective is added
        self.port_sweep = None         # port_sweep3d.PortSweep3D of an sparameters feature (its sources join `sources`)
        self._flux_boxes = {}          # (edge bounds, frequencies, face normals) -> FluxBox3D shared by flux boxes and
        #                                far fields
        self._layered_far_fields = []  # layered_near_to_far3d.LayeredNearToFar3D (they read the layers at finalize)
        self.far_field_surfaces = []   # [(FluxBox3D, {(axis, edge)} of its mirror planes)] of every far field
        self.dispersive_regions = []   # [(pole, window slices, cropped bool mask)]
        self.finalize_warnings = []
        self.finalize_notes = []       # the build log: which interface cells the full average takes
        self.runtime_warnings = []
        self.harmonic = None
        self._materials_dirty = True
        self._quantised_arrays = set()   # arrays whose re-quantisation was already reported
        self._reported_warnings = set()  # source / monitor calibration warnings already reported
        self.port_mode_solves = None     # mode_ports3d solves shared by the ports of one _refresh_materials round
        # Conformal PEC (solver_defaults.conformal_boundaries): the model's 3D geometry locator, the regions of
        # add_conformal_pec_region [(window, cropped mask, inside(x, y, z))], their ConformalPEC3D once finalized
        self.conformal_locator = None
        self.conformal_pec = None
        self._conformal_regions = []

    # ---- PhysicsSolver contract (+ EM3DSlots) ----
    def prepare(self, domain):
        pass

    def step(self, t=None, dt=None):
        if self._materials_dirty:   # a recalibration's new source / monitor notes too (e.g. a lossy TFSF background)
            self.runtime_warnings.extend(self._refresh_materials() + self._item_warnings(only_new=True))
        if self.design is not None:
            self.design.fields_empty = False
        self.engine.advance(self.sources, self.monitors)

    def dt_limit(self) -> float:
        return float(self.engine.dt)

    def state(self):
        fields = self.fields
        self.engine.deposit_pole_work()
        state = {'ex': fields.ex, 'ey': fields.ey, 'ez': fields.ez, 'hx': fields.hx, 'hy': fields.hy, 'hz': fields.hz,
                 'eps_r': None, 'q_accum': None}   # eps_r, q_accum: made on access (_EngineState)
        return _EngineState(state, self.engine)

    def work_counters(self) -> dict:
        """{'spectrum_folds': complex64 blocks folded into the host totals by every monitor SpectrumStore} with
        spectrum_precision 'mixed' (summary.json solvers counters); {} with 'double'."""
        if self.spectrum_precision == 'double':
            return {}
        return {'spectrum_folds': sum(store.folds for monitor in self.monitors
                                      for store in getattr(monitor, 'spectrum_stores', ()))}

    def take_absorbed_power(self, merge_previous: bool = False):
        """EM loss protocol: mean absorbed power density [W/m^3] since the last call (None for an empty window);
        merge_previous also averages over the last completed window (end-of-run flush)."""
        return self.engine.take_absorbed_power(merge_previous)

    def finalize(self):
        """Material index, stability check (ValueError naming the stable courant_factor), source calibration, DFT
        sample interval and the half_storage field scale (before the first step only); a port sweep's sources join
        `sources` first."""
        if self.port_sweep is not None:
            self.port_sweep.bind()
        if self.design is not None:   # the objectives' mode monitors, before the port modes are solved
            self.design.bind()
        if self.engine.n_step == 0:
            self._set_field_scale()
        # plus the plane-wave outline / port mode notes of this calibration
        self.finalize_warnings = self._refresh_materials() + self._item_warnings(only_new=False)
        if self._conformal_regions and self.conformal_pec is None:
            self._apply_conformal_pec()
        conformal_note = self._conformal_pec_note()
        if conformal_note is not None:
            self.finalize_warnings.append(conformal_note)
        averaging = self.engine.interface_averaging
        if averaging is not None:
            self.finalize_notes = [averaging.summary()] if averaging.n_active else []
            if not averaging.n_active:
                self.finalize_warnings.append(f'interface_tensor is on but changes nothing: {averaging.summary()}; '
                                              'switch it off, the result and the run time are those without it')
        nonlinear = self.engine.nonlinear
        if nonlinear is not None and nonlinear.lowers_index and self._conformal_regions:
            model_check_of(self.domain).refuse(
                'em_fdtd_3d: a nonlinear medium that lowers its index (n2 < 0, free-carrier index change) with '
                'conformal conductors: the time-step floor of the cut faces is set for the linear permittivity; '
                'switch conformal_boundaries off',
                'the run is stable only while no strong field meets the conductor inside the medium',
                key='nonlinear conformal')
        issue = self.engine.stability_issue(self._pole_terms()
                                            + [(gain.region, gain.pole_term) for gain in self.engine.gain_media])
        if issue is not None:
            labels = ', '.join(_pole_label(pole) for pole, _, _ in self.dispersive_regions)
            raise ValueError(issue + (f' (poles: {labels})' if labels else ''))
        if self.engine.n_step == 0:
            spectral = [monitor for monitor in self.monitors if hasattr(monitor, 'update')]
            interval = dft_sample_interval(self.engine.dt, self.sources, [monitor.frequencies for monitor in spectral],
                                           1 if nonlinear is None else NONLINEAR_HARMONIC_ORDER)
            for monitor in spectral:
                monitor.sample_interval = interval

    def _pole_terms(self):
        """[(engine pole region, summed leap-frog pole term of its poles: one number, or a triple per component with an
        AxisPole)] of the dispersive regions."""
        pole_terms = {}   # id(region) -> (region, summed term)
        for pole, _, mask in self.dispersive_regions:
            region = self.engine.region_by_mask[id(mask)]
            previous = pole_terms.get(id(region), (region, 0.0))[1]
            if isinstance(pole, AxisPole) or isinstance(previous, tuple):
                before = previous if isinstance(previous, tuple) else (previous,) * 3
                plain, axes = (pole.pole, (pole.axis,)) if isinstance(pole, AxisPole) else (pole, POLE_AXES)
                term = _pole_step_term(plain, self.engine.dt)
                pole_terms[id(region)] = (region, tuple(value + (term if axis in axes else 0.0)
                                                        for axis, value in zip(POLE_AXES, before)))
                continue
            pole_terms[id(region)] = (region, previous + _pole_step_term(pole, self.engine.dt))
        return list(pole_terms.values())

    def _set_field_scale(self):
        """half_storage: a power of two placing the sources' largest field near HALF_STORAGE_PEAK stored units (fp16
        max 65504, normal down to 6e-5), then every monitor reads back in physical units."""
        engine = self.engine
        if engine.precision == 'single':
            return
        peaks = [source.peak_field() for source in self.sources if hasattr(source, 'peak_field')]
        peak = max((value for value in peaks if value > 0.0), default=HALF_STORAGE_PEAK)
        engine.set_field_scale(2.0 ** round(math.log2(peak / HALF_STORAGE_PEAK)))
        for monitor in self.monitors:
            if hasattr(monitor, 'set_field_scales'):
                monitor.set_field_scales(engine.e_scale, engine.h_scale)
            elif hasattr(monitor, 'value_scale'):   # FieldProbe
                monitor.value_scale = engine.field_scale(monitor.field_component)

    def _require_single(self, what):
        if self.engine.precision != 'single':
            raise ValueError(f'{what} needs single precision fields (stepper precision {self.engine.precision}): '
                             'its kernels read and write float32 fields in physical units')

    def _require_cartesian(self, what):
        if self.engine.polar:
            raise NotImplementedError(f'em_fdtd_3d: {what} is not available on a cylindrical (r, phi, z) sector yet '
                                      '(its placement or weights use Cartesian cell widths); sectors take dipoles, '
                                      'probes, DFT layers, PEC, dispersive / lossy media and harmonic FDTD')

    def materials_changed(self, names):
        if not set(MATERIAL_ARRAYS + SHEAR_ARRAYS).isdisjoint(names):   # eps_xy / _xz / _yz: tensor_update3d
            self._materials_dirty = True
            if self.design is not None:
                self.design.changed_arrays.update(name for name in names if name in MATERIAL_ARRAYS)

    def inject_source(self, name, array):
        """The permittivity slots of EM3DSlots.inject_source and the shear slots (SHEAR_SHIFT_SLOTS: eps_xy_shift, ..):
        the change of a symmetric off-diagonal entry per cell, kept by reference (the coupling's persistent buffer),
        stepped beside the diagonal update (tensor_update3d, "Coupled entries")."""
        shear = SHEAR_SHIFT_SLOTS.get(name)
        if shear is None:
            super().inject_source(name, array)
            return
        obstacle = self.coupled_shear_obstacle()
        if obstacle:
            raise ValueError(f"em_fdtd_3d: slot '{name}' (off-diagonal permittivity) is not available with {obstacle}")
        values = self.domain.xp.asarray(array, dtype=DTYPE)
        if values.shape != tuple(self.engine.shape):
            raise ValueError(f"em_fdtd_3d: slot '{name}' needs one value per cell {tuple(self.engine.shape)}, got "
                             f'shape {values.shape}')
        self.engine.coupled_shear[shear] = values
        self.materials_changed((shear,))

    def coupled_shear(self) -> dict:
        """{'eps_xy' | 'eps_xz' | 'eps_yz': float32 (nx, ny, nz)} changes the shear slots hold (read-only by
        convention; {} without a coupling into them)."""
        return dict(self.engine.coupled_shear)

    def coupled_shear_obstacle(self) -> str:
        """What of this model keeps the shear slots from being stepped ('' : nothing)."""
        if self.engine.precision != 'single':
            return 'half_storage fields (fp16)'
        if self.engine.polar:
            return 'a cylindrical (r, phi, z) sector'
        if self.design is not None:
            return 'a design region'
        if self._conformal_regions:
            return 'conformal conductors (conformal_boundaries)'
        return ''

    def uncoupled_shear_cells(self):
        """Full-grid bool array of the cells where the shear slots count as 0 (tensor_update3d.uncoupled_cells: loss,
        poles, nonlinear and gain media and the cells beside them), None without any."""
        return uncoupled_cells(self.engine)

    def renderer(self):
        return EMRenderer3D(self)

    def set_subpixel_smoothing(self, geometry):
        """Average the current eps on the 3D interface geometry (igor 1.5, model.subpixel_geometry) at every material
        rebuild: face overrides the E coefficients, pole / dipole cb and mode ports read; None switches it off. A
        geometry with interface cells also gives them their full averaged tensor (interface_tensor3d; before the first
        index build only)."""
        if geometry is not None:
            self._require_cartesian('subpixel smoothing')
        self.engine.subpixel_smoothing = (None if geometry is None
                                          else SubpixelSmoothing3D(geometry, self.engine.shape))
        self.engine.interface_averaging = self.engine.interface_update = None
        if geometry is not None and geometry.cells is not None:
            self.engine.set_interface_cells(geometry.cells, lambda: calibrated_boxes(self))
        self._materials_dirty = True

    def _refresh_materials(self):
        """Rebuild the material index and recalibrate the sources; returns a note per array newly re-quantised."""
        engine = self.engine
        if engine.nonlinear is not None:
            engine.nonlinear.pole_term = max((np.max(term) for _, term in self._pole_terms()), default=0.0)
        engine.rebuild_materials()
        refuse_tensor_faces(self)
        if engine.coupled_shear and engine.tensor_update is not None:   # arrives after finalize judged the time step
            issue = engine.stability_issue(self._pole_terms()
                                           + [(gain.region, gain.pole_term) for gain in engine.gain_media])
            if issue is not None:
                raise ValueError(f'em_fdtd_3d after a strain-optic change: {issue}')
        self.port_mode_solves = {}   # ports on equal layers share a mode solve per omega (this round only)
        try:
            for source in self.sources:
                source.calibrate(engine)
            for monitor in self.monitors:   # mode monitors solve their modes until the first step
                if hasattr(monitor, 'calibrate'):
                    monitor.calibrate(engine)
            for monitor in self._layered_far_fields:   # read / check the layers around the surface until then too
                monitor.calibrate(engine)
        finally:
            self.port_mode_solves = None
        self._materials_dirty = False
        if self.design is not None:
            self.design.changed_arrays.clear()
        notes = []
        for name, error in engine.quantisation_errors.items():
            if name not in self._quantised_arrays:
                self._quantised_arrays.add(name)
                notes.append(f'{name} has more distinct values (alone or combined with the other arrays) than the '
                             f'uint16 material index holds ({MAX_MATERIAL_IDS - 1} combinations): re-quantised, max '
                             f'deviation {error:.3g} (refreshed at every material change)')
        return notes

    def _item_warnings(self, only_new):
        """Warnings of the sources' and monitors' last calibration (only_new: those not reported before)."""
        warnings = []
        for item in self.sources + self.monitors:
            for warning in getattr(item, 'warnings', ()):
                if not (only_new and warning in self._reported_warnings):
                    warnings.append(warning)
                self._reported_warnings.add(warning)
        return warnings

    # ---- snapshot solutions (solver_hooks.SolutionStateSolver) ----
    def solution_state(self, materials=False):
        """Host copies of what the renderer reads outside the harmonic phasors: the six Yee components as stored (fp16
        stored units under half_storage, full grid: centring reads the lo rows), the absorbed-power windows on their
        loss box (pole work deposited first), the carrier densities and level populations of the media and the engine
        time; materials: eps_r too."""
        engine = self.engine
        engine.deposit_pole_work()
        # after an optimization evaluation the fields are 0: None instead of six zero grids per snapshot
        empty = self.design is not None and self.design.fields_empty
        state = {name: None if empty else host_copy(getattr(self.fields, name)) for name in _YEE_COMPONENTS}
        if self.design is not None:
            state['design'] = [(region.density.copy(), region.map.projection_beta) for region in self.design.regions]
            state['sensitivity'] = self.design.sensitivity
        state['media'] = [host_copy(array) for array in self._rendered_media_arrays()]
        state['time'] = float(engine.time)
        state['q_box'] = engine.q_box
        state['q_accum'] = None if engine.q_accum is None else host_copy(engine.q_accum)
        state['q_accum_time'] = float(engine.q_accum_time)
        last = engine.host_last_q_accum()
        state['last_q_accum'] = None if last is None else last.copy()
        state['last_q_accum_time'] = float(engine.last_q_accum_time)
        if materials:
            state['eps_r'] = host_copy(self.domain.materials.eps_r)
            if self.design is not None:   # a design writes every permittivity array
                state['design_eps'] = {name: host_copy(getattr(self.domain.materials, name))
                                       for name in self.permittivity_arrays if name != 'eps_r'}
        return state

    def restore_solution(self, state):
        """Write a solution_state back in place (graph-captured arrays keep their pointers); the field scale is fixed
        for the engine's life, so stored units need no conversion."""
        engine = self.engine
        for name in _YEE_COMPONENTS:
            if state[name] is None:
                getattr(self.fields, name).fill(0)
            else:
                write_host_into(getattr(self.fields, name), state[name])
        if self.design is not None:
            self.design.fields_empty = state['ex'] is None
            self.design.sensitivity = state['sensitivity']
            for region, (density, beta) in zip(self.design.regions, state['design']):
                region.density = density.copy()
                region.map.projection_beta = beta
        for array, values in zip(self._rendered_media_arrays(), state['media'], strict=True):
            write_host_into(array, values)
        engine.time = state['time']
        if (state['q_accum'] is None) != (engine.q_accum is None):
            raise RuntimeError('em_fdtd_3d restore_solution: absorbed-power accumulation was switched on or off '
                               'since this state was taken')
        last = state['last_q_accum']
        engine.host_last_q_accum()   # no copy in flight into the buffer written or dropped here
        if last is None:
            engine.last_q_accum = None
        elif engine.last_q_accum is None or engine.last_q_accum.shape != last.shape:   # host (engine3d reset_q_accum)
            engine.last_q_accum = engine._host_buffer(last.shape)

        def fill():
            write_host_into(engine.q_accum, state['q_accum'])
            if last is not None:
                write_host_into(engine.host_last_q_accum(), last)
        if engine.q_accum is not None:   # on the stored loss box, then grown to the current loss cells
            engine.set_q_box(state['q_box'], fill)
        engine.q_accum_time = state['q_accum_time']
        engine.last_q_accum_time = state['last_q_accum_time']
        if 'eps_r' in state:
            write_host_into(self.domain.materials.eps_r, state['eps_r'])
            for name, values in state.get('design_eps', {}).items():
                write_host_into(getattr(self.domain.materials, name), values)

    def _rendered_media_arrays(self):
        """The state arrays behind carrier_density and population_inversion."""
        nonlinear = self.engine.nonlinear
        densities = [nonlinear.density] if nonlinear is not None and nonlinear.carriers else []
        return densities + [level for gain in self.engine.gain_media for level in gain.populations[1:3]]

    # ---- frequency_domain study (harmonic FDTD) ----
    def attach_harmonic(self, frequencies):
        self._require_single('harmonic FDTD (frequency_domain study)')
        self.harmonic = HarmonicAccumulator3D(self, frequencies)
        self.monitors.append(self.harmonic)
        return self.harmonic

    def select_harmonic_frequency(self, index):
        self.harmonic.select(index)

    # ---- port_sweep study (model.study_port_sweep.PortSweepSolver): one pulse per port of port_sweep3d ----
    def _swept_ports(self):
        if self.port_sweep is None:
            raise ValueError("em_fdtd_3d: a port_sweep study needs an enabled 'sparameters' feature naming the ports")
        return self.port_sweep

    def begin_port_sweep(self):
        return self._swept_ports().begin()

    def start_port_excitation(self, index):
        return self._swept_ports().start(index)

    def port_field_energy(self):
        return self._swept_ports().field_energy()

    def finish_port_excitation(self, index, record):
        self._swept_ports().finish(index, record)

    def end_port_sweep(self):
        return self._swept_ports().end()

    # ---- optimization study (solver_hooks.PulsedDesignSolver): density design regions, fdtd_adjoint3d ----
    objective_unit = '1'

    @property
    def design_regions(self) -> list:
        return [] if self.design is None else self.design.regions

    def _design_adjoint(self):
        if self.design is None:
            from .fdtd_adjoint3d import DesignAdjoint3D
            self.design = DesignAdjoint3D(self)
        return self.design

    def add_design_region(self, parts, eps_min, eps_max, initial_density=0.5, filter_radius=0.0, projection_beta=0.0,
                          projection_eta=0.5, extruded=False):
        """Density design region on the window cells of parts [(window slices, bool mask cropped to them)]: eps =
        eps_min + rho_bar (eps_max - eps_min) in every allocated permittivity array (isotropic); extruded: one density
        per column along z. ValueError for lossy, magnetic or dispersive design cells, cells of another region and with
        subpixel smoothing (its face values would hide the design)."""
        from ...core.design_density import TensorDesignRegion3D
        self._check_design_model()
        return self._add_region(TensorDesignRegion3D(
            self.domain, parts, self.permittivity_arrays, eps_min, eps_max, initial_density, filter_radius,
            projection_beta, projection_eta, objective_unit=self.objective_unit, extruded=extruded))

    def add_shape_region(self, parts, outline, eps_min, eps_max):
        """Design region as add_design_region whose variables are the parameters of a core.shape_map.ShapeOutline in the
        xy plane: every cell of a column gets eps_min + s (eps_max - eps_min), s = its area share inside the outline."""
        from ...core.shape_map import ShapeRegion3D
        self._check_design_model()
        return self._add_region(ShapeRegion3D(self.domain, parts, self.permittivity_arrays, outline, eps_min, eps_max,
                                              objective_unit=self.objective_unit))

    def _check_design_model(self):
        """ValueError for a model no design region can follow."""
        self._require_single('a design region')
        self._require_cartesian('a design region')
        if self.engine.nonlinear is not None or self.engine.gain_media:
            raise ValueError('em_fdtd_3d: a design region cannot be combined with a nonlinear or gain medium: the '
                             'adjoint gradient knows linear media only')
        if self.engine.park_arrays:
            raise ValueError('a design region needs its material arrays on the device (park_arrays: none)')
        if self.engine.subpixel_smoothing is not None:
            raise ValueError('a design region of em_fdtd_3d needs subpixel_smoothing off: the averaged face values '
                             'would not follow the design')

    def _add_region(self, region):
        """Check, keep and write a new design region."""
        from .design_index3d import check_design_cells
        check_design_cells(self.domain.materials, region, self.engine.dt)
        for _, window, mask in self.dispersive_regions:
            overlap = [slice(max(mine.start, cells.indices(count)[0]), min(mine.stop, cells.indices(count)[1]))
                       for mine, cells, count in zip(region.box, window, self.engine.shape)]
            if any(part.stop <= part.start for part in overlap):
                continue
            own = region.box_mask[tuple(slice(part.start - mine.start, part.stop - mine.start)
                                        for part, mine in zip(overlap, region.box))]
            if bool((own & mask[tuple(slice(part.start - (cells.start or 0), part.stop - (cells.start or 0))
                                      for part, cells in zip(overlap, window))]).any()):
                raise ValueError('a design region covers a dispersive material: its poles would stay in the design '
                                 'cells; draw it on a material without dispersion')
        design = self._design_adjoint()
        design.add_region(region)
        region.write()
        self.engine.set_design_regions(design.regions)
        self.materials_changed(self.permittivity_arrays)
        return region

    def add_objective(self, objective):
        """Attach a fdtd_adjoint3d.ModePowerObjective3D (its mode monitor is found at finalize) -> the objective."""
        self._design_adjoint().add_objective(objective)
        return objective

    def configure_design_pulses(self, auto_shutoff, max_duration, checkpoint=None):
        """End of each pulse of solve_design (field energy / its peak; the longest simulated time [s] or None) and
        checkpoint(text), called between chunks of steps (it may raise to stop)."""
        design = self._design_adjoint()
        design.auto_shutoff, design.max_duration = float(auto_shutoff), max_duration
        design.checkpoint = checkpoint

    def solve_design(self):
        """solver_hooks.DesignAdjointSolver: a forward pulse and an adjoint pulse per objective port at the regions'
        densities (fdtd_adjoint3d.DesignAdjoint3D.solve) -> EpsSensitivity (also eps_sensitivity())."""
        if self.design is None:
            raise ValueError('solve_design: no design region on this physics')
        return self.design.solve()

    def eps_sensitivity(self):
        if self.design is None or self.design.sensitivity is None:
            raise ValueError('eps_sensitivity: no design solve yet (only the optimization study computes the adjoint '
                             'gradient of em_fdtd_3d)')
        return self.design.sensitivity

    def solve_summary(self):
        return None if self.design is None else self.design.summary() or None

    # ---- materials ----
    def add_dispersive(self, pole, window, mask):
        """Drude / Lorentz pole (AxisPole: of one component) on the cropped bool mask of window (the permittivity
        arrays are its background)."""
        self.engine.add_pole(pole, window, mask)
        self.dispersive_regions.append((pole, window, mask))

    def add_nonlinear(self, mask, **parameters):
        """Kerr / two-photon / free-carrier medium on a full-grid bool cell mask (nonlinear3d; later ones win where they
        overlap); parameters n2, tpa_beta, carrier_lifetime, fca_cross_section, fcd_coefficient, pump_wavelength (SI,
        as the 2D engines)."""
        engine = self.engine
        medium = engine.nonlinear if engine.nonlinear is not None else NonlinearMedia3D(engine)
        medium.add(engine, mask, **parameters)
        if medium.regions:   # an empty selection adds nothing
            medium.dispersive_regions = self.dispersive_regions
            engine.nonlinear = medium
            self._materials_dirty = True

    def add_gain(self, mask, **parameters):
        """Four-level gain medium on a full-grid bool cell mask (gain3d; overlapping ones are two species); parameters
        of GainRegion3D (SI, as the 2D engines)."""
        gain = GainRegion3D(self.engine, mask, **parameters)
        if gain.region is not None:
            self.engine.gain_media.append(gain)
            self._materials_dirty = True

    def add_pec(self, window, mask):
        """PEC cells on a cropped bool mask (faces between two PEC cells are pinned)."""
        self.engine.add_pec(window, mask)
        self._materials_dirty = True

    def set_conformal_boundaries(self, locator):
        """solver_defaults.conformal_boundaries: pec_domain features call add_conformal_pec_region with
        locator.inside([object]) (model.boundary_locator.GeometryLocator in 3D, duck-typed); None = staircased PEC."""
        self.conformal_locator = locator

    def add_conformal_pec_region(self, window, mask, inside):
        """PEC cells on a cropped bool mask whose drawn outline is inside(x, y, z) -> bool (host): the staircase cells
        at once (sources, ports, poles read them), the Dey-Mittra H faces of conformal_pec3d at finalize."""
        self._require_cartesian('conformal PEC')
        self.add_pec(window, mask)
        if 0 not in mask.shape:
            self._conformal_regions.append((window, mask, inside))

    def _apply_conformal_pec(self):
        """ConformalPEC3D of the conformal regions on their bounding box grown by the stability check's band (host: one
        transfer of the box's material ids and masks), handed to the engine."""
        engine = self.engine
        if engine.tensor_update is not None:
            raise ValueError('em_fdtd_3d: conformal conductors (solver_defaults.conformal_boundaries with a '
                             'pec_domain) cannot be combined with off-diagonal permittivity (eps_xy, eps_xz, eps_yz): '
                             'the stability floor of their cut faces knows diagonal media only; switch '
                             'conformal_boundaries off (staircased conductors may touch the crystal)')
        windows = [window for window, _, _ in self._conformal_regions]
        margin = STABILITY_BAND_CELLS + 3
        box = tuple(slice(max(min(window[axis].start for window in windows) - margin, 0),
                          min(max(window[axis].stop for window in windows) + margin, count))
                    for axis, count in enumerate(engine.shape))
        origin = tuple(cells.start for cells in box)
        pec = np.asarray(to_host(engine.material_id[box] == engine.pec_id), dtype=bool)
        conformal = np.zeros(pec.shape, dtype=bool)
        for window, mask, _ in self._conformal_regions:
            local = tuple(slice(cells.start - start, cells.stop - start) for cells, start in zip(window, origin))
            conformal[local] |= np.asarray(to_host(mask), dtype=bool)
        centres = tuple(np.asarray(axis_centres, dtype=np.float64) for axis_centres in self.domain.cell_centers())
        self.conformal_pec = build_conformal_pec_3d(
            engine.widths, centres, self.domain.physical_window(), origin, pec, conformal,
            union_test([inside for _, _, inside in self._conformal_regions]), engine.dt,
            stability_cells=self._conformal_stability_cells(box))
        engine.set_conformal_faces(self.conformal_pec.face_cell, self.conformal_pec.face_axis,
                                   self.conformal_pec.face_extra)

    def _conformal_stability_cells(self, box):
        """(eps margin, mu_r) host float64 arrays of the grid box: min(eps_xx, eps_yy, eps_zz) minus the pole term on
        the cells a pole region covers (engine.stability_issue's rule; the largest of a per-component term) and mu_r;
        scale the conformal floor's limit."""
        engine = self.engine
        xp = engine.xp
        ids = engine.material_id[box]
        table_eps = xp.minimum(xp.minimum(engine.table_eps_x, engine.table_eps_y), engine.table_eps_z)
        eps_margin = np.asarray(to_host(table_eps[ids]), dtype=np.float64)
        mu_cells = np.asarray(to_host(engine.table_mu[ids]), dtype=np.float64)
        for region, pole_term in self._pole_terms():
            overlap = tuple(slice(max(cells.start, region_cells.start), min(cells.stop, region_cells.stop))
                            for cells, region_cells in zip(box, region.box))
            if any(cells.stop <= cells.start for cells in overlap):
                continue
            in_region = tuple(slice(cells.start - region_cells.start, cells.stop - region_cells.start)
                              for cells, region_cells in zip(overlap, region.box))
            region_weight = sum(weight[in_region] for weight in engine.pole_weights(region))
            covered = np.asarray(to_host(region_weight > 0), dtype=bool)
            in_box = tuple(slice(cells.start - box_cells.start, cells.stop - box_cells.start)
                           for cells, box_cells in zip(overlap, box))
            eps_margin[in_box] -= np.where(covered, np.max(pole_term), 0.0)
        return eps_margin, mu_cells

    def _conformal_pec_note(self):
        """Warning (the ConformalPEC3D summary) when the stability floor limited most cut faces or row_scale fell to 0,
        i.e. near staircase accuracy; None otherwise or without conformal PEC."""
        conformal = self.conformal_pec
        if conformal is None or conformal.face_cell.size == 0:
            return None
        if conformal.row_scale > 0.0 and 2 * int(np.count_nonzero(conformal.floored)) <= conformal.face_cell.size:
            return None
        return (f'{conformal.summary()}: the stability floor keeps most cut faces near staircase accuracy; a lower '
                'courant_factor leaves more of the conformal correction')

    # ---- sources ----
    def add_dipole(self, x, y, z, orientation='z', dipole_moment=1e-12, wavelength=None, frequency=None,
                   bandwidth=0.5, waveform='gaussian'):
        """Electric point dipole of moment I l [A m] along x / y / z on the E face nearest (x, y, z): the face along
        the dipole axis nearest the coordinate, the containing cell on the other two axes."""
        if orientation not in DIPOLE_ORIENTATIONS:
            raise ValueError(f"dipole orientation must be one of {DIPOLE_ORIENTATIONS}, got {orientation!r}")
        domain = self.domain
        domain.validate_physical_pos(x, y, z, 'Dipole')
        temporal = _make_temporal(waveform, _resolve_frequency(wavelength, frequency), bandwidth)
        axis = AXES.index(orientation)
        cell = list(domain.pos_to_cell(x, y, z))
        cell[axis] = nearest_face(domain.cell_edges()[axis], (x, y, z)[axis], domain.physical_window()[axis])
        if self.engine.pec_wall_cell(cell, tuple(other for other in range(3) if other != axis)):
            raise ValueError(f'dipole at ({x:.4g}, {y:.4g}, {z:.4g}) m lies in the outermost cell layer of a pec face '
                             f'parallel to it, where its tangential E is pinned to 0; move it inside')
        source = DipoleSource3D('e' + orientation, cell, temporal, dipole_moment,
                                self.engine.face_dual_volume(axis, cell))
        self.sources.append(source)
        self._materials_dirty = True
        return source

    # ---- monitors ----
    def add_field_probe(self, x, y, z, component='ez'):
        """Raw Yee samples of one component at the cell containing (x, y, z)."""
        if component not in COMPONENT_AXES:
            raise ValueError(f'probe component must be one of {list(COMPONENT_AXES)}, got {component!r}')
        self.domain.validate_physical_pos(x, y, z, 'Field probe')
        probe = point_probe(self.domain.pos_to_cell(x, y, z), component)
        self.monitors.append(probe)
        return probe

    def add_flux_plane(self, normal, position, wavelengths=None, frequencies=None):
        """Flux through the cell-edge plane nearest `position` [m] along `normal` ('x' / 'y' / 'z') across the whole
        physical window; > 0 toward +normal."""
        self._require_cartesian('a flux plane')
        axis = AXES.index(normal)
        bounds = list(self._window_edges())
        bounds[axis] = (self._nearest_edge(axis, position),) * 2
        monitor = PlaneFlux3D(axis, bounds[axis][0], bounds, _resolve_frequencies(wavelengths, frequencies),
                              self.engine.dt, self.engine.widths, self.engine.shape, self.engine.periodic,
                              xp=self.engine.xp, spectrum_precision=self.spectrum_precision)
        self.monitors.append(monitor)
        return monitor

    def add_flux_box(self, lo, hi, wavelengths=None, frequencies=None):
        """Net outward flux through the box between the cell edges nearest the corners lo, hi [m]."""
        self._require_cartesian('a flux box')
        return self._shared_flux_box(self._box_edges(lo, hi, 'flux box'), _resolve_frequencies(wavelengths,
                                                                                               frequencies))

    def _shared_flux_box(self, edge_bounds, frequencies, normals=(0, 1, 2)):
        """The stepped FluxBox3D of these edge bounds, frequencies and face normals, created once: flux boxes and far
        fields on one surface share its DFT accumulation."""
        key = (tuple(tuple(int(edge) for edge in bounds) for bounds in edge_bounds),
               tuple(np.atleast_1d(np.asarray(frequencies, dtype=np.float64)).tolist()), tuple(normals))
        box = self._flux_boxes.get(key)
        if box is None:
            box = FluxBox3D(edge_bounds, frequencies, self.engine.dt, self.engine.widths, self.engine.shape,
                            self.engine.periodic, xp=self.engine.xp, spectrum_precision=self.spectrum_precision,
                            normals=normals)
            self._flux_boxes[key] = box
            self.monitors.append(box)
        return box

    def _box_edges(self, lo, hi, label):
        """Per axis (first, last) window cell edges nearest the corners lo, hi [m]; ValueError for an empty span."""
        bounds = []
        for axis in range(3):
            first, last = self._nearest_edge(axis, min(lo[axis], hi[axis])), self._nearest_edge(axis, max(lo[axis],
                                                                                                         hi[axis]))
            if last <= first:
                raise ValueError(f'{label} spans no cell along {AXES[axis]}: corners {lo[axis]:.4g} and '
                                 f'{hi[axis]:.4g} m snap to the same cell edge')
            bounds.append((first, last))
        return bounds

    def add_dft_plane(self, z, wavelengths=None, frequencies=None):
        """DFT of E (cell centres) over the window layer containing height z [m]."""
        domain = self.domain
        domain.validate_physical_pos(0.0, 0.0, z, 'DFT plane')
        monitor = DFTPlane3D(domain.physical_window(), domain.pos_to_cell_z(z),
                             _resolve_frequencies(wavelengths, frequencies), self.engine.dt, self.engine.periodic,
                             self.engine.nz, xp=self.engine.xp, wrap_angles=self.engine.bloch_angles)
        self.monitors.append(monitor)
        return monitor

    def _window_edges(self):
        """Per axis (first, last) cell-edge index of the physical window."""
        return tuple((cells.start, cells.stop) for cells in self.domain.physical_window())

    def _nearest_edge(self, axis, coordinate):
        """Grid edge index nearest `coordinate` [m] among the physical window's edges."""
        first, last = self._window_edges()[axis]
        edges = self.domain.cell_edges()[axis]
        return first + int(np.argmin(np.abs(edges[first:last + 1] - float(coordinate))))

    # ---- plane wave, mode ports, far field (tfsf3d, mode_ports3d, near_to_far3d) ----
    def add_plane_wave(self, lo, hi, direction='+z', polarization='x', amplitude=1.0, wavelength=None,
                       frequency=None, bandwidth=0.5, waveform='gaussian'):
        """TFSF plane wave (incident E along `polarization`, peak `amplitude` V/m) along `direction` on the total-field
        box between the window cell edges nearest lo, hi [m]; a periodic axis spans its period, and with both
        transverse axes periodic a downstream face on the window edge opens the box into the CPML (one-sided)."""
        self._require_single('a plane wave source')
        self._require_cartesian('a plane wave source')
        if self.boundary_config.has_bloch_phase:
            raise ValueError('a TFSF plane wave needs Bloch k = 0: its incident field is a normal-incidence wave, '
                             'which a Bloch lattice with k != 0 does not hold (no oblique 3D plane wave yet)')
        if direction not in PLANE_WAVE_DIRECTIONS:
            raise ValueError(f'plane wave direction must be one of {PLANE_WAVE_DIRECTIONS}, got {direction!r}')
        if polarization not in AXES or polarization == direction[1]:
            raise ValueError(f'plane wave polarization must be an axis other than the propagation axis '
                             f'{direction[1]}, got {polarization!r}')
        axis_d, sign = AXES.index(direction[1]), (1 if direction[0] == '+' else -1)
        periodic = self.engine.periodic
        if periodic[axis_d]:
            raise ValueError(f'a plane wave cannot travel along the periodic axis {direction[1]}')
        temporal = _make_temporal(waveform, _resolve_frequency(wavelength, frequency), bandwidth)
        one_sided = all(periodic[axis] for axis in range(3) if axis != axis_d)
        mirrors = self.boundary_config.ghost_faces
        bounds = []
        for axis, (start, stop) in enumerate(self._window_edges()):
            if periodic[axis]:
                bounds.append((None, None))
                continue
            first = self._nearest_edge(axis, min(lo[axis], hi[axis]))
            last = self._nearest_edge(axis, max(lo[axis], hi[axis]))
            if last <= first:
                raise ValueError(f'plane wave box spans no cell along {AXES[axis]}')
            if axis == axis_d and one_sided:
                first = None if sign < 0 and first == start else first
                last = None if sign > 0 and last == stop else last
            # a face on a mirror plane of the wave's parity opens (None: the box runs through the ghost, its image
            # completes it); core.mirror.plane_wave_mirror_issue refuses the other parity and the propagation axis
            for side, edge, window_edge in (('lo', first, start), ('hi', last, stop)):
                face = f'{AXES[axis]}_{side}'
                if edge is not None and edge == window_edge and face in mirrors:
                    problem = plane_wave_mirror_issue(face, MIRROR_SIGNS[getattr(self.boundary_config, face)],
                                                      AXES[axis_d], polarization)
                    if problem is not None:
                        raise ValueError(f'plane wave box {problem}')
                    first, last = (None, last) if side == 'lo' else (first, None)
            if (first is not None and first < start + 1) or (last is not None and last > stop - 1):
                raise ValueError(f'plane wave box face along {AXES[axis]} lies on the domain edge: keep one '
                                 f'scattered-field cell outside every box face (a downstream face may reach the edge '
                                 f'only with both transverse axes periodic, a transverse face a mirror plane of the '
                                 f"wave's parity)")
            bounds.append((first, last))
        source = PlaneWaveSource3D(self.engine, bounds, axis_d, sign, AXES.index(polarization), temporal, amplitude)
        self.sources.append(source)
        self._materials_dirty = True
        return source

    def add_mode_source(self, normal, position, direction='positive', mode_number=1, power=1.0, wavelength=None,
                        frequency=None, bandwidth=0.3, waveform='gaussian', transverse_ranges=None):
        """Guided mode of `power` W launched along +-normal from the cell layer containing `position` [m] (total field
        from it downstream), solved on the whole grid cross-section of that layer at the carrier wavelength, or on its
        part transverse_ranges = {'x' | 'y' | 'z': (start, stop) [m] or None}."""
        self._require_single('a mode source')
        self._require_cartesian('a mode source')
        if normal not in AXES:
            raise ValueError(f'mode source normal must be one of {AXES}, got {normal!r}')
        if direction not in MODE_DIRECTIONS:
            raise ValueError(f'mode source direction must be one of {MODE_DIRECTIONS}, got {direction!r}')
        if waveform not in ('gaussian', 'cw'):
            raise ValueError(f"mode source waveform must be 'gaussian' or 'cw', got {waveform!r}")
        axis = AXES.index(normal)
        if self.engine.periodic[axis]:
            raise ValueError(f'a mode source cannot launch along the periodic axis {normal}')
        start, stop = self._window_edges()[axis]
        cell = getattr(self.domain, f'pos_to_cell_{normal}')(position)
        if (direction == 'positive' and cell < start + 1) or (direction == 'negative' and cell > stop - 2):
            raise ValueError(f'mode source at {normal} = {position:.4g} m: its interface face lies on the window edge '
                             f'(inside a CPML layer or on the wall); move it at least one cell inside')
        temporal = _make_temporal(waveform, _resolve_frequency(wavelength, frequency), bandwidth)
        _, span = self.port_ranges(axis, transverse_ranges)
        source = ModeSource3D(self, axis, cell, direction, mode_number, temporal, power,
                              f'mode source ({normal} = {position:.4g} m)', span)
        self.sources.append(source)
        self._materials_dirty = True
        return source

    def add_beam_source(self, direction, position, focus, profile='gaussian', waist_radius=None,
                        numerical_aperture=None, fill_factor=1.0, tilt_angle=0.0, tilt_azimuth=0.0,
                        polarization_angle=0.0, power=1.0, wavelength=None, frequency=None, bandwidth=0.3,
                        waveform='gaussian', model_check=None):
        """Gaussian (paraxial, waist_radius [m]) or focused (Debye, numerical_aperture, fill_factor) beam of `power` W
        launched toward `direction` ('+x' ... '-z') from the cell layer containing `position` [m] along that axis (a
        one-sided TFSF plane over the physical window: total field from it downstream), focused at focus (x, y, z)
        [m], its axis tilted by tilt_angle [deg] from the plane normal toward the in-plane azimuth tilt_azimuth [deg]
        (from the first transverse axis toward the second), E at polarization_angle [deg] from the tilt plane
        (gaussian_beam3d header); evaluated at the carrier wavelength in the medium where its axis crosses the plane.
        Periodic axes, a mirror the beam is not centred on and too oblique rays go through model_check (None: the
        domain's)."""
        check = model_check_of(self.domain) if model_check is None else model_check
        self._require_single('a beam source')
        self._require_cartesian('a beam source')
        if direction not in PLANE_WAVE_DIRECTIONS:
            raise ValueError(f'beam source direction must be one of {PLANE_WAVE_DIRECTIONS}, got {direction!r}')
        if profile not in BEAM_PROFILES:
            raise ValueError(f"beam source profile must be one of {', '.join(BEAM_PROFILES)}, got {profile!r}")
        if waveform not in ('gaussian', 'cw'):
            raise ValueError(f"beam source waveform must be 'gaussian' or 'cw', got {waveform!r}")
        periodic = [axis for index, axis in enumerate(AXES) if self.engine.periodic[index]]
        if periodic:
            check.refuse(f"a beam source needs open (non-periodic) faces, but axis {', '.join(periodic)} is periodic: "
                         'the period images would make an array of beams', PERIODIC_BEAM_CONSEQUENCE)
        axis, sign = AXES.index(direction[1]), (1 if direction[0] == '+' else -1)
        start, stop = self._window_edges()[axis]
        cell = getattr(self.domain, f'pos_to_cell_{direction[1]}')(position)
        if (sign > 0 and cell < start + 1) or (sign < 0 and cell > stop - 2):
            raise ValueError(f'beam source at {direction[1]} = {position:.4g} m: its interface face lies on the window '
                             f'edge (inside a CPML layer or on the wall); move it at least one cell inside')
        label = f'beam source ({direction[1]} = {position:.4g} m)'
        frame = beam_frame(axis, sign, focus, tilt_angle, tilt_azimuth, polarization_angle)
        edges, widths = self.domain.cell_edges(), self.engine.widths
        mirrors = {}
        for local, transverse in zip(('u', 'v'), port_axes(axis)):
            window = self.domain.physical_window()[transverse]
            for side, edge, cell_index in (('lo', window.start, window.start), ('hi', window.stop, window.stop - 1)):
                face = f'{AXES[transverse]}_{side}'
                if face not in self.boundary_config.ghost_faces:
                    continue
                problem = mirror_issue(frame, face, MIRROR_SIGNS[getattr(self.boundary_config, face)],
                                       float(edges[transverse][edge]), float(widths[transverse][cell_index]))
                if problem is not None:
                    check.refuse(f'{label} {problem}', MIRROR_BEAM_CONSEQUENCE)
                mirrors[f'{local}_{side}'] = MIRROR_SIGNS[getattr(self.boundary_config, face)]
        beam = {'kind': profile, 'frame': frame, 'waist': waist_radius, 'numerical_aperture': numerical_aperture,
                'fill_factor': fill_factor}
        temporal = _make_temporal(waveform, _resolve_frequency(wavelength, frequency), bandwidth)
        source = BeamSource3D(self, axis, cell, sign, beam, temporal, power, label, mirrors, model_check)
        self.sources.append(source)
        self._materials_dirty = True
        return source

    def port_ranges(self, normal_axis, transverse_ranges):
        """({grid axis: (first, last) cell edge}, mode_ports3d.port_span) of a mode port's transverse_ranges = {'x' |
        'y' | 'z': (start, stop) [m] or None} (None: the whole plane), each end at its nearest window edge."""
        edges = {}
        for name, limits in (transverse_ranges or {}).items():
            axis = AXES.index(name)
            if limits is None:
                continue
            if axis == normal_axis:
                raise ValueError(f'a mode port normal to {name} takes no transverse range along {name}')
            if len(limits) != 2 or not float(limits[0]) < float(limits[1]):
                raise ValueError(f'the transverse range along {name} must be (start, stop) [m] with start < stop, got '
                                 f'{limits!r}')
            edges[axis] = tuple(self._nearest_edge(axis, limit) for limit in limits)
        return edges, port_span(edges, normal_axis, self.engine.shape, self._window_edges())

    def add_mode_monitor(self, normal, position, mode_number=1, wavelengths=None, frequencies=None,
                         transverse_ranges=None):
        """Forward / backward power of mode `mode_number` through the cell-edge plane nearest `position` [m] along
        `normal` across the physical window, or its part transverse_ranges = {'x' | 'y' | 'z': (start, stop) [m] or
        None} (modes solved per frequency at finalize)."""
        self._require_single('a mode monitor')
        self._require_cartesian('a mode monitor')
        if normal not in AXES:
            raise ValueError(f'mode monitor normal must be one of {AXES}, got {normal!r}')
        axis = AXES.index(normal)
        edge = self._nearest_edge(axis, position)
        bounds = list(self._window_edges())
        bounds[axis] = (edge, edge)
        edge_ranges, span = self.port_ranges(axis, transverse_ranges)
        for transverse, edge_range in edge_ranges.items():
            bounds[transverse] = edge_range
        monitor = ModeMonitor3D(self, axis, edge, bounds, _resolve_frequencies(wavelengths, frequencies), mode_number,
                                f'mode monitor ({normal} = {position:.4g} m)', span)
        self.monitors.append(monitor)
        self._materials_dirty = True
        return monitor

    def add_near_to_far(self, lo, hi, wavelengths=None, frequencies=None, exterior=None):
        """Near-to-far transform over the closed box between the window cell edges nearest lo, hi [m] (vacuum
        outside it), unfolded over the mirror faces (their images; ValueError for mirrors on both faces of an axis or
        a periodic axis). Not in self.monitors: its FluxBox3D (shared with a flux box of the same surface and
        frequencies) is. exterior (layered_far_field3d.FarFieldExterior): a layer stack outside instead of vacuum, the
        two z faces instead of the closed box, a collecting cone (layered_near_to_far3d)."""
        self._require_cartesian('a far-field box')
        periodic = [axis for axis in AXES if self.boundary_config.periodic(axis)]
        if periodic:
            raise ValueError(f"a far-field box needs free space around it, but axis {', '.join(periodic)} is periodic: "
                             'the box currents would include the neighbour cells (no array factor, no Floquet orders)')
        domain = self.domain
        window = self._window_edges()
        mirrors = [(AXES.index(face[0]), window[AXES.index(face[0])][0 if face.endswith('lo') else 1],
                    1 if getattr(self.boundary_config, face) == 'symmetric' else -1)
                   for face in self.boundary_config.ghost_faces]
        bounds, frequencies = self._box_edges(lo, hi, 'far-field box'), _resolve_frequencies(wavelengths, frequencies)
        mirror_edges = {(axis, edge) for axis, edge, _ in mirrors}
        if self.engine.tensor_update is not None:   # added late: judged by the next refuse_tensor_faces
            self._materials_dirty = True
        if exterior is None or not exterior.extended:
            box = self._shared_flux_box(bounds, frequencies)
            self.far_field_surfaces.append((box, mirror_edges))
            return NearToFar3D(box, domain.cell_edges(), domain.cell_centers(), mirrors=mirrors)
        for face, kind, text in exterior_face_problems({face: getattr(self.boundary_config, face)
                                                        for face in FACES_3D}, exterior):
            raise ValueError(f'far field: the {face} face is {kind}: {text}')
        box = self._shared_flux_box(bounds, frequencies, (0, 1, 2) if exterior.surface == 'box' else (2,))
        monitor = LayeredNearToFar3D(box, domain.cell_edges(), domain.cell_centers(), exterior, mirrors=mirrors,
                                     physics=self)
        self._layered_far_fields.append(monitor)
        self.far_field_surfaces.append((box, mirror_edges))
        return monitor

