"""_YeeEngine2DBase: shared part of the 2D FDTD Yee engines (curl spacings, field sets, solver contract, J.E window)
plus PEC-mask and dispersive-region helpers."""
import ctypes
import math

import numpy as np
from ....core.backend import check_backend_array, host_copy, to_host, write_host_into

from ....core.constants import DTYPE, MU0
from ....core.monitors import FieldProbe, FieldProbeRows
from ....core.run_times import step_part
from ....core.solver_base import PhysicsSolver
from ....core.sources import LineSource, PointSource
from ....core.step_graphs import StepGraphCache
from ....core.step_tables import StepTable
from ..materials import loss_is_stepped, register_em_arrays
from ..placement import PERMITTIVITY_SLOTS
from ..sources import ElectricDipoleSource, MagneticLineCurrentSource
from ..yee_grid import grid_cell_widths, yee_inverse_spacings
from . import fdtd_ez_2d_kernels as _kernels

# gpu: the fixed-argument launches of a step replay as CUDA graphs (as em3d engine3d). H: one Yee + H CPML launch over
# every field set, then per set the conformal faces and fused H rows; E: the nonlinear E^n store, every set's pole
# updates, one Yee + E CPML launch over every set + fused E rows, the pole corrections and the nonlinear correction
# (without gain media and with fused rows), the FieldProbes' record (core.monitors.FieldProbeRows) at its end. A quiet
# step (_quiet_step: every source has StepTable launches, no source array, gain medium or row copies) appends its tails:
# the tabled magnetic injections and H re-pins to the H graph; per set the tabled electric injections, E re-pins and
# PEC keep, after the last set the line monitors' DFT launches and the table's step count to the E graph
# (_StepSchedule). advance_ticks replays runs of quiet steps as one graph each (_advance_block). Otherwise the
# injections, re-pins, PEC keep, the probe re-sample and the monitors run eager after the graphs (and the row copies of
# a grid too small for the fused rows: a column-row copy overlaps its source in cupy's bounds check, which copies the
# input: an allocation inside a capture). The loss passes after the step stay eager.
STEP_GRAPHS = True
_MAX_STEP_GRAPHS = 16   # graph keys kept (H, E, the advance_steps blocks of 32 .. 2 steps; stale: replaced tables)
_MEDIA, _SOURCES, _WALLS, _MONITORS = 'media', 'sources', 'walls', 'monitors'   # phases of the split run times
STEP_BLOCK_STEPS = 32   # steps per advance_steps graph at most (as acoustics STEP_GRAPH_TICKS)


def _bounding_box(weight):
    """(slice, slice) bounding the entries where `weight` > 0, None when there are none (host sync: build time only)."""
    positive = weight > 0
    rows = np.flatnonzero(to_host(positive.any(axis=1)))
    if rows.size == 0:
        return None
    columns = np.flatnonzero(to_host(positive.any(axis=0)))
    return (slice(int(rows[0]), int(rows[-1]) + 1), slice(int(columns[0]), int(columns[-1]) + 1))


def record_dispersive_region(regions, pole, mask):
    """Append (pole, bounding box, mask cropped to it) to `regions`; mask None = everywhere, an empty mask adds nothing
    (one host sync)."""
    if mask is None:
        regions.append((pole, None, None))
        return
    box = _bounding_box(mask)
    if box is not None:
        regions.append((pole, box, mask[box].copy()))


def add_pec_cells(pec_cells, mask):
    """Union PEC cell mask: a copy of `mask` when `pec_cells` is None, else `pec_cells` |= mask in place."""
    if pec_cells is None:
        return mask.copy()
    pec_cells |= mask
    return pec_cells


def _box_overlap(box, other):
    """(slices relative to `box`, slices relative to `other`) of the intersection of two boxes, None when disjoint."""
    inner, outer = [], []
    for along, across in zip(box, other):
        low, high = max(along.start, across.start), min(along.stop, across.stop)
        if low >= high:
            return None
        inner.append(slice(low - along.start, high - along.start))
        outer.append(slice(low - across.start, high - across.start))
    return tuple(inner), tuple(outer)


def _single_value(*arrays) -> bool:
    """Whether every array holds one value throughout (min == max per array; NaN counts as varying): two reductions per
    array, no full-size temporary, one host sync for the device arrays (build / materials_changed time only); host
    numpy arrays (MaterialGrid.park) reduce on the host."""
    uniform, device = True, None
    for array in arrays:
        flag = array.min() == array.max()
        if isinstance(array, np.ndarray):
            uniform = uniform and bool(flag)
        else:
            device = flag if device is None else device & flag
    return uniform and (device is None or bool(device))


def _all_zero(array) -> bool:
    """Whether every entry of `array` is 0 (two reductions, one host sync; a host array reduces on the host)."""
    return bool((array.min() == 0) & (array.max() == 0))


# cells per block of the parked-material reads (MaterialGrid.park: the coefficient rebuilds upload x-row blocks, so a
# rebuild never holds a whole parked array on the device; 16 MB float32)
PARKED_BLOCK_CELLS = 1 << 22


def material_row_blocks(materials, names, nx, ny) -> list:
    """x-row slices covering the grid for a rebuild reading the MaterialGrid arrays `names` elementwise: one slice of
    every row when none is parked, else blocks of about PARKED_BLOCK_CELLS cells (each parked array uploaded per
    block through MaterialGrid.device_array)."""
    if materials.parked.isdisjoint(names):
        return [slice(0, nx)]
    per_block = max(1, PARKED_BLOCK_CELLS // ny)
    return [slice(start, min(start + per_block, nx)) for start in range(0, nx, per_block)]


def material_values(materials, name):
    """MaterialGrid property `name` for one elementwise device read: the run-backend array, or for a parked one its
    single value as a DTYPE scalar when uniform (host min / max), else a device copy (a transient full-grid upload)."""
    array = getattr(materials, name)
    if name not in materials.parked:
        return array
    if _single_value(array):
        return DTYPE(array.flat[0])
    return materials.device_array(name)


def _coefficient_view(storage, shape, xp):
    """Full-grid read view of a coefficient storage: the (nx, ny) storage itself, or the zero-stride broadcast of a
    uniform (1,) one (read-only by contract: numpy refuses writes, cupy does not; never ravel() it to write)."""
    return storage if storage.shape == shape else xp.broadcast_to(storage.reshape(1, 1), shape)


def _union_box(box_a, box_b):
    """Smallest (slice, slice) covering both boxes (either may be None)."""
    if box_a is None or box_b is None:
        return box_a if box_b is None else box_b
    return tuple(slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(box_a, box_b))


def _point_source_cells(source):
    """(i, j) cells / faces a point-like source writes (exactly PointSource, MagneticLineCurrentSource or
    ElectricDipoleSource), None for any other source (lines, TFSF boxes, mode ports, Bloch lines, subclasses)."""
    source_type = type(source)
    if source_type is ElectricDipoleSource:
        return [(i, j) for _, i, j, _ in source.faces]
    if source_type is PointSource or source_type is MagneticLineCurrentSource:
        return [(source.ix, source.iy)]
    return None


def _curl_spacings(cell_dx, cell_dy, cpml, xp, dtype=DTYPE):
    """Run-backend (inv_dx_e, inv_dx_h, inv_dy_e, inv_dy_h) of yee_inverse_spacings in the field `dtype`, CPML kappa
    folded in (cpml None: bulk only); *_e at cell centres, *_h at hi faces (last entry = periodic wrap)."""
    spacings = yee_inverse_spacings(cell_dx, cell_dy)
    bulk = tuple(array.astype(dtype) for array in (spacings.inv_dx_e, spacings.inv_dx_h, spacings.inv_dy_e,
                                                    spacings.inv_dy_h))
    if cpml is None:
        return tuple(xp.asarray(array, dtype=dtype) for array in bulk)
    return (cpml.build_inv_dx_e(bulk[0]), cpml.build_inv_dx_h(bulk[1]), cpml.build_inv_dy_e(bulk[2]),
            cpml.build_inv_dy_h(bulk[3]))


class _FieldSet:
    """One real field set the Yee kernels step: index (0 real part, 1 imaginary part), its fields, the engine's
    BoundaryManager (outer-face rows; the CPML psi of every set live in its CPMLSided), the partner set's fields read at
    Bloch wraps and the signed wrap sines (+sin(k L) real set, -sin(k L) imaginary set; 0 and partner = itself in a
    real-only engine), in the field dtype."""

    __slots__ = ('index', 'fields', 'boundary_mgr', 'partner_fields', 'wrap_sin_x', 'wrap_sin_y')

    def __init__(self, index, fields, boundary_mgr, partner_fields, wrap_sin_x, wrap_sin_y):
        self.index = index
        self.fields = fields
        self.boundary_mgr = boundary_mgr
        self.partner_fields = partner_fields
        real = fields.dtype.type
        self.wrap_sin_x = real(wrap_sin_x)
        self.wrap_sin_y = real(wrap_sin_y)


class _StepSchedule:
    """Per-step launches of one source and monitor list on its own StepTable: per source (magnetic, electric,
    imaginary electric) zero-argument launches with fixed arguments, or None (injected eagerly); the line monitors'
    DFT launches (gpu); the table's count launch (None without rows). key = (source id, step_launch_version) and
    (monitor id, sample_interval) per entry; the schedule keeps its sources and monitors alive (their ids stay unique)."""

    __slots__ = ('key', 'monitors', 'table', 'entries', 'tabled', 'magnetic', 'electric_by_set', 'monitor_launches',
                 'scheduled_monitors', 'count')

    def __init__(self, engine, sources, monitors, key):
        self.key = key
        self.monitors = tuple(monitors)
        self.table = table = StepTable(engine.xp, engine.dt)
        self.entries = [(source, engine._source_step_launches(source, table)) for source in sources]
        self.tabled = all(launches is not None for _, launches in self.entries)
        launched = [launches for _, launches in self.entries if launches is not None]
        self.magnetic = [launch for launches in launched for launch in launches[0]]
        self.electric_by_set = ([launch for launches in launched for launch in launches[1]],
                                [launch for launches in launched for launch in launches[2]])
        self.monitor_launches, scheduled = [], []
        for monitor in monitors:
            step_launch = getattr(monitor, 'step_launch', None) if hasattr(monitor, 'update') else None
            launch = None if step_launch is None else step_launch(engine.fields, table)
            if launch is not None:
                self.monitor_launches.append(launch)
                scheduled.append(monitor)
        self.scheduled_monitors = frozenset(id(monitor) for monitor in scheduled)
        self.count = None if table.empty else table.count_launch()


class _YeeEngine2DBase(PhysicsSolver):
    """Shared part of the 2D FDTD engines: curl spacings, launch scalars, field sets (Bloch), da / db, solver contract,
    J.E window. Subclasses set polarization, _E_COEFFICIENT_MATERIALS / _E_COMPONENTS, _rebuild_e_coefficients,
    _e_yee_launch, _e_media_before / _after and _accumulate_e_new_half, plus the hooks _permittivity_written / _nonlinear_added / _sigma_e_changed
    where they differ (never a copy of the shared code). Field dtype (stepper precision) = the fields' (float32 single,
    float64 double): every field-side array (coefficients, spacings, CPML, poles) and kernel scalar is in it;
    materials and q_accum stay float32, PEC keep masks bool on the PEC box (_pec_box).

    Coefficient storage: da / db hold ONE value ((1,) arrays) while mu_r and sigma_m are uniform, ca (ez; hz ca_x /
    ca_y) the value 1 while sigma_e is 0 everywhere, or at single precision too small to change ca (loss_is_stepped at
    eps 1; PEC cells then need no ca = 0: cb = 0 and the per-step keep hold them at 0); otherwise (nx, ny) arrays, for
    good once a rebuild found varying values (_rebuild_h_coefficients, _ca_layout: one host sync per check, after each
    mu_r / sigma_m / sigma_e change). The Yee / conformal kernels take the storage and an int flag; self.da / db /
    ca(_x / _y) are full-grid READ views (a zero-stride broadcast when
    uniform: ufuncs, ElementwiseKernels and numpy read them; RawKernels take the storage + flag, writers go through
    the rebuilds). cb (and hz cb_x / cb_y) is always per cell and never reallocated (pole, media and port views)."""

    name = "em"
    polarization = None
    # MaterialGrid arrays the E / H update coefficients depend on (materials_changed).
    _E_COEFFICIENT_MATERIALS = frozenset()
    # names of the full-grid ca read views (_ca_layout)
    _CA_NAMES = ()
    _H_COEFFICIENT_MATERIALS = frozenset({'mu_r', 'sigma_m'})
    # field components the E half of a step writes (the eager work after the E graph may change them: probe re-sample)
    _E_COMPONENTS = frozenset()

    def __init__(self, grid, fields, materials, boundary_manager):
        # CPML psi signs are polarisation-specific: a manager of the other polarisation would amplify in the PML
        if boundary_manager.polarization != self.polarization:
            raise ValueError(f'{type(self).__name__} needs a BoundaryManager built with polarization='
                             f'{self.polarization!r}, got {boundary_manager.polarization!r}')
        # Run backend = the MaterialGrid's (core sub file "Backends"): fields and CPML must live on it too; every kernel
        # is a core.kernels twin, so the same calls run cupy or numpy.
        self.xp = materials.backend.xp
        if fields.xp is not self.xp or boundary_manager.xp is not self.xp:
            raise ValueError(f'{type(self).__name__}: fields ({fields.xp.__name__}), BoundaryManager '
                             f'({boundary_manager.xp.__name__}) and materials ({self.xp.__name__}) must share one '
                             f'backend')
        # Stepper precision = the field dtype; the CPML psi recursion must run in it too.
        self.dtype = fields.dtype
        self._real = self.dtype.type
        if boundary_manager.dtype != self.dtype:
            raise ValueError(f'{type(self).__name__}: fields ({self.dtype.name}) and BoundaryManager '
                             f'({boundary_manager.dtype.name}) need one dtype')
        self.grid = grid
        self.fields = fields
        self.materials = materials
        self.boundary_mgr = boundary_manager
        # Arrays the model build already registered are kept (hz: new eps_xx / eps_yy start from eps_r when it exists).
        register_em_arrays(materials, self.polarization)

        self.nx = grid.nx
        self.ny = grid.ny
        self.dt = grid.dt
        # kernel scalars in the field dtype (a float32 dt in a float64 kernel would round the time step)
        self._dt_real = self._real(self.dt)
        self._inv_dt_real = self._real(1.0 / float(self.dt))

        # Host float64 Yee cell widths (yee_grid); non-uniform spacing and CPML kappa live entirely in the 1D curl
        # arrays, so the same kernels serve every grid.
        self._cell_dx, self._cell_dy = grid_cell_widths(grid)
        (self._inv_dx_e_1d, self._inv_dx_h_1d,
         self._inv_dy_e_1d, self._inv_dy_h_1d) = _curl_spacings(self._cell_dx, self._cell_dy, boundary_manager.cpml,
                                                                 self.xp, self.dtype)

        # Fused-kernel launch config; RawKernel scalars are numpy scalars of the declared C type. Periodic / k = 0
        # Bloch axes wrap inside the Yee kernels (period nx / ny cells).
        self._k_grid, self._k_block = _kernels.launch(self.nx, self.ny)
        self._nx_i32 = np.int32(self.nx)
        self._ny_i32 = np.int32(self.ny)
        self._periodic_x = bool(boundary_manager.config.periodic_x)
        self._periodic_y = bool(boundary_manager.config.periodic_y)
        self._periodic_x_i32 = np.int32(self._periodic_x)
        self._periodic_y_i32 = np.int32(self._periodic_y)

        # Bloch k != 0 (A6): F = F_re + j F_im with F(x + L) = F(x) e^{-j k L}, L = the meshed period (sum of the grid
        # widths: a periodic axis has no PML). The update is real and linear, so each part steps with the real
        # kernels; only the wraps mix them (kernel headers). The imaginary set (fields.imag, own CPML psi via
        # BoundaryManager.partner) exists only then; sources drive the real set (Bloch line sources both, with
        # e^{-j k s}), monitors with update() add j F_im, everything else reads the real set.
        config = boundary_manager.config
        phase_x, phase_y = config.bloch_phase_angles(float(np.sum(self._cell_dx)), float(np.sum(self._cell_dy)))
        self._wrap_cos_x, self._wrap_cos_y = self._real(math.cos(phase_x)), self._real(math.cos(phase_y))
        if config.has_bloch_phase:
            imaginary = type(fields)(self.nx, self.ny, xp=self.xp, dtype=self.dtype)
            fields.imag = imaginary
            sin_x, sin_y = math.sin(phase_x), math.sin(phase_y)
            self._field_sets = (_FieldSet(0, fields, boundary_manager, imaginary, sin_x, sin_y),
                                _FieldSet(1, imaginary, boundary_manager, fields, -sin_x, -sin_y))
        else:
            fields.imag = None
            self._field_sets = (_FieldSet(0, fields, boundary_manager, fields, 0.0, 0.0),)
        # One Yee launch steps every set (gridDim.z = n_sets; kernel headers): set 0 / set 1 fields (set 1 = set 0 in a
        # real-only engine), the real set's wrap sines, the CPML rows of the H and E kernels (psi of every set).
        n_sets = len(self._field_sets)
        cpml = boundary_manager.cpml
        if cpml is not None and cpml.n_sets != n_sets:
            raise ValueError(f'{type(self).__name__}: the CPML holds psi of {cpml.n_sets} field set(s), the engine steps '
                             f'{n_sets}')
        self._k_grid_sets = _kernels.launch(self.nx, self.ny, n_sets)[0]
        self._n_sets_i32 = np.int32(n_sets)
        self._set_fields = (fields, self._field_sets[-1].fields)
        self._wrap_sin_x, self._wrap_sin_y = self._field_sets[0].wrap_sin_x, self._field_sets[0].wrap_sin_y
        h_kind, e_kind = ('h', 'e') if self.polarization == 'ez' else ('e', 'h')
        self._cpml_h_arguments = boundary_manager.cpml_arguments(h_kind)
        self._cpml_e_arguments = boundary_manager.cpml_arguments(e_kind)

        # Coefficient storage (class docstring): (da, db, int32 uniform flag) of _rebuild_h_coefficients and (ca...,
        # int32 uniform flag) of _ca_layout, rewritten in place within a layout (the tuples' ids are in the step graph
        # keys); _h_cells / _ca_cells: per-cell layout for good; _ca_checked: sigma_e checked since its last change.
        self._h_coefficients = None
        self._h_cells = False
        self.da = self.db = None
        self._ca_coefficients = None
        self._ca_cells = False
        self._ca_checked = False

        self.n_step = 0
        # Host float64 clock: float32 accumulation quantizes CW source phase (omega ~ 1e15) once t reaches tens of ps.
        self.time = 0.0

        # J.E accumulator for heat coupling: integral of the absorbed power density over the current window [J/m^3]
        # (divide by q_accum_time, host float64), allocated at the first enable so pure-EM runs skip the loss passes.
        self._enable_q_accum = False
        self.q_accum = None
        self.q_accum_time = 0.0
        # Last completed accumulation window, saved by reset_q_accum (buffer allocated at the first non-empty reset): a
        # HOST float32 array on both backends (read only by the renderer, the end-of-run merge and snapshots). gpu: a
        # pinned buffer filled by an async device-to-host copy on the current stream (no host sync; the zero fill of
        # q_accum after it waits on the stream); readers go through host_last_q_accum (waits on _last_q_accum_event).
        self.last_q_accum = None
        self.last_q_accum_time = 0.0
        self._last_q_accum_event = None

        # C5 Kerr / TPA / free-carrier media (fdtd_nonlinear.NonlinearMedia), created by the first add_nonlinear, and
        # four-level gain regions (fdtd_gain.GainRegion, add_gain); the subclass supplies _nonlinear_components (its E
        # component sets) / _nonlinear_loss_target and calls both around its E update.
        self.nonlinear = None
        self.gain_media = []

        # phase key -> CUDA graph of its fixed launches (_fixed_block; gpu only)
        self._step_graphs = StepGraphCache(self.xp, _MAX_STEP_GRAPHS, f'em_fdtd_{self.polarization}',
                                           enabled=STEP_GRAPHS)
        self.n_block_steps = 0   # steps run inside advance_steps graphs (_advance_block; selftest em_fdtd_step_blocks)
        # (source tuple, whether its injections can reach a wall row) of the last source list (_walls_need_repin)
        self._repin_check = None
        # _StepSchedule of the last source / monitor list (_step_schedule)
        self._schedule = None
        # gpu: the FieldProbes among the monitors, sampled by one launch per step at the end of the real set's E graph
        # (taken over at their first step; (id, length) of the monitor list last scanned); _step_probes = this step's
        # launch until the E graph takes it, _probes_recorded = taken this step (stamp in _finish_step)
        self._probe_rows = None
        self._probe_scan = None
        self._step_probes = None
        self._probes_recorded = False

    # --- PhysicsSolver contract -----------------------------------------------

    def prepare(self, domain):
        # The engine is fully constructed at __init__; nothing to do.
        return

    def dt_limit(self) -> float:
        return float(self.dt)

    def step(self, t: float = None, dt: float = None) -> None:
        """One Yee iteration without sources or monitors (dt is advisory: the engine keeps its Courant dt)."""
        self.advance()

    def refresh_coefficients(self) -> None:
        """Rebuild coefficients left stale by a lazy slot write (no host sync); nothing pending by default."""
        return

    def inject_source(self, name: str, array) -> None:
        """'<out-of-plane>_source' (ez_source / hz_source): run-backend float32 (nx, ny) array kept by reference and
        added to the out-of-plane field every step (None clears it); a permittivity slot: copied into its array, then
        _permittivity_written() (ez rebuilds the E coefficients at once, hz at the next step)."""
        slots = PERMITTIVITY_SLOTS[self.polarization]
        source_slot = f'{self.polarization}_source'
        if name == source_slot:
            if array is not None:
                check_backend_array(array, (self.nx, self.ny), DTYPE, f"inject_source('{source_slot}', ...) array",
                                    xp=self.xp)
            self._out_of_plane_source = array
        elif name in slots:
            if getattr(array, 'shape', None) != (self.nx, self.ny):
                raise ValueError(f"inject_source({name!r}, ...) array must have shape {(self.nx, self.ny)}, got "
                                 f"{getattr(array, 'shape', None)}")
            self.materials.assign(slots[name], None, array)   # a parked (host) array: one transfer
            self._permittivity_written()
        else:
            accepted = ', '.join(repr(slot) for slot in (source_slot, *slots))
            raise ValueError(f"{type(self).__name__} accepts sources {accepted}; got '{name}'")

    def _permittivity_written(self) -> None:
        """A permittivity slot was written: rebuild the E coefficients (a lazy engine marks them dirty instead)."""
        self._rebuild_e_coefficients()

    def finalize(self) -> None:
        self._sigma_e_written()
        self._rebuild_e_coefficients()
        self._rebuild_h_coefficients()

    def materials_changed(self, names) -> None:
        """Rebuild the E and/or H update coefficients after in-place writes of the arrays they depend on (a sigma_e
        write first refreshes the loss boxes and marks the ca layout for a re-check at the E rebuild)."""
        if 'sigma_e' in names:
            self._sigma_e_written()
        if not self._E_COEFFICIENT_MATERIALS.isdisjoint(names):
            self._rebuild_e_coefficients()
        if not self._H_COEFFICIENT_MATERIALS.isdisjoint(names):
            self._rebuild_h_coefficients()

    def _sigma_e_written(self) -> None:
        """finalize / a sigma_e write, before the E rebuild: the next one re-checks sigma_e == 0 (_ca_layout), then
        the _sigma_e_changed hook."""
        self._ca_checked = False
        self._sigma_e_changed()

    def _sigma_e_changed(self) -> None:
        """Hook after finalize and a sigma_e write: refresh what depends on the sigma_e > 0 cells (loss boxes)."""
        return

    @property
    def uniform_ca(self) -> bool:
        """Whether ca (hz: ca_x / ca_y) is the uniform 1 of a sigma_e without effect everywhere ((1,) storage)."""
        return bool(self._ca_coefficients[-1])

    def _ca_layout(self, count):
        """Storage tuple (`count` ca arrays, int32 uniform flag) for this E rebuild: per cell for good once sigma_e
        acts somewhere (checked once after each sigma_e change: two host syncs at most), else (1,) arrays holding 1;
        (re)allocated on a layout change, with the read views _CA_NAMES. The caller writes ca only when per cell."""
        if not self._ca_cells and not self._ca_checked:
            self._ca_checked = True
            sigma_e = self.materials.sigma_e
            if self.dtype == np.float64:
                self._ca_cells = not _all_zero(sigma_e)
            else:
                largest = max(abs(float(sigma_e.max())), abs(float(sigma_e.min())))
                self._ca_cells = not math.isfinite(largest) or bool(loss_is_stepped(largest, 1.0, self.dt))
        shape = (self.nx, self.ny)
        stored = self._ca_coefficients
        if stored is None or (stored[0].shape == shape) != self._ca_cells:
            xp = self.xp
            arrays = tuple(xp.empty(shape, dtype=self.dtype) if self._ca_cells else xp.ones(1, dtype=self.dtype)
                           for _ in range(count))
            self._ca_coefficients = arrays + (np.int32(not self._ca_cells),)
            for name, array in zip(self._CA_NAMES, arrays):
                setattr(self, name, _coefficient_view(array, shape, xp))
        return self._ca_coefficients

    def use_cell_coefficients(self) -> None:
        """Per-cell da / db / ca arrays from now on, as after varying materials (the storage parity self-test compares
        them with the uniform storage); rebuilds both."""
        self._h_cells = self._ca_cells = True
        self._rebuild_h_coefficients()
        self._rebuild_e_coefficients()

    def _rebuild_e_coefficients(self):
        raise NotImplementedError

    def _accumulate_e_new_half(self):
        raise NotImplementedError

    def _rebuild_h_coefficients(self):
        """da / db from mu_r / sigma_m: one value while both are uniform (checked per rebuild: one host sync), per cell
        for good once they vary (class docstring "Coefficient storage"); parked arrays (MaterialGrid.park) are read in
        uploaded x-row blocks (material_row_blocks)."""
        materials = self.materials
        if not self._h_cells:
            self._h_cells = not _single_value(materials.mu_r, materials.sigma_m)
        shape = (self.nx, self.ny)
        stored = self._h_coefficients
        if stored is None or (stored[0].shape == shape) != self._h_cells:
            xp = self.xp
            size = shape if self._h_cells else (1,)
            da, db = (xp.empty(size, dtype=self.dtype) for _ in range(2))
            self._h_coefficients = (da, db, np.int32(not self._h_cells))
            self.da, self.db = (_coefficient_view(array, shape, xp) for array in (da, db))
        da, db, uniform = self._h_coefficients
        dt, mu0 = self._dt_real, self._real(MU0)
        if uniform:   # the same kernel on one cell: bit for bit the per-cell values
            corner = (slice(0, 1), slice(0, 1))
            _kernels.h_coefficients(materials.device_array('sigma_m', corner).reshape(1),
                                    materials.device_array('mu_r', corner).reshape(1), dt, mu0, da, db)
            return
        for rows in material_row_blocks(materials, self._H_COEFFICIENT_MATERIALS, self.nx, self.ny):
            _kernels.h_coefficients(materials.device_array('sigma_m', rows), materials.device_array('mu_r', rows),
                                    dt, mu0, da[rows], db[rows])

    @property
    def precision(self) -> str:
        """Stepper precision of the fields: 'single' (float32) or 'double' (float64)."""
        return 'double' if self.dtype == np.float64 else 'single'

    def _require_single(self, what):
        """ValueError naming `what` on a double engine (C5 media keep float32 state and kernels)."""
        if self.dtype != DTYPE:
            raise ValueError(f'{what} runs with the single-precision stepper only (this engine steps float64 '
                             f'fields: stepper precision double)')

    @property
    def complex_fields(self) -> bool:
        """Whether a Bloch phase k != 0 made the engine step an imaginary field set (fields.imag)."""
        return len(self._field_sets) > 1

    def update_e(self, tails=None):
        """E half of a step: media before the Yee E step (_e_media_before), one Yee E + CPML launch over every set and
        the fused E rows, the corrections (_e_media_after), then a quiet step's tails (tails[k] of _e_tail per set):
        one step graph without gain media and with fused rows, else the media run eager around the Yee graph (gain
        between them); the E^{n+1} loss half follows in advance()."""
        if not self.gain_media and self.boundary_mgr.fused_walls:
            self._fixed_block(*self._e_graph_parts(tails))
            return
        if tails is not None:
            raise RuntimeError(f'em_fdtd_{self.polarization}: a quiet-step tail with gain media or eager wall rows '
                               f'(_quiet_step)')
        # Gain media (eager polarisation / population updates around the E step) or eager wall rows: only the Yee E
        # step is a graph; the gain populations see the final E^{n+1} of the update.
        accumulate = self._enable_q_accum
        with step_part(_MEDIA):
            self._e_media_before(accumulate)
            for gain in self.gain_media:   # four-level gain: a Lorentz pole driven by N1 - N2 (fdtd_gain)
                gain.update_polarization()
        self._fixed_block(*self._probe_recorded_parts(('e_yee',), (), self._e_yee_block))
        if not self.boundary_mgr.fused_walls:
            with step_part(_WALLS):
                for field_set in self._field_sets:   # the outer-face rows as row copies (eager)
                    self._repin_e_walls(field_set)
        with step_part(_MEDIA):
            self._e_media_after(accumulate, before_nonlinear=self._gain_correct_fields)
            for gain in self.gain_media:
                gain.update_populations()

    def _e_yee_block(self) -> None:
        """Yee E + E CPML of every set (one launch) + the fused E rows: fixed arguments only."""
        with step_part('E update + PML'):
            self._e_yee_launch()
            if self.boundary_mgr.fused_walls:
                for field_set in self._field_sets:
                    self._repin_e_walls(field_set)

    def _e_graph_parts(self, tails=None):
        """(key, kept, block) of the E graph without gain media and with fused rows (the probe record taken: see
        _probe_recorded_parts)."""
        # The media before (nonlinear E^n store, pole updates from E^n with their fused dissipation while accumulating),
        # the Yee step, the media after (pole corrections, the Kerr / TPA / free-carrier correction implicit in E^{n+1}
        # on top of every linear correction: fdtd_nonlinear) and a quiet step's tails, in this order (fixed arrays
        # rewritten in place). Gain and nonlinear media refuse Bloch k != 0, so with two sets only the per-set poles run
        # around the shared Yee launch: each set's media read and write that set alone, and every set's tail follows
        # every Yee step, as in the eager path.
        accumulate = self._enable_q_accum   # never with two field sets (enable_q_accum refuses Bloch k != 0)
        tails = tails or ()
        with_media = bool(self.drude_poles or self.lorentz_poles or self.nonlinear is not None)

        def media_block():
            if with_media:
                with step_part(_MEDIA):
                    self._e_media_before(accumulate)
            self._e_yee_block()
            if with_media:
                with step_part(_MEDIA):
                    self._e_media_after(accumulate)
            for tail in tails:
                tail[0]()
        media_key, media_kept = self._media_key(accumulate)
        tail_key = tuple(part for tail in tails for part in tail[1])
        return self._probe_recorded_parts(('e',) + media_key + tail_key,
                                          (media_kept, tuple(tail[2] for tail in tails)), media_block)

    def update_h(self, tail=None):
        """Yee H update + CPML of every field set (one launch), then per set the conformal table and the fused
        outer-face rows as one step graph on the gpu (row copies after it), then a quiet step's tail (_h_tail: fused
        rows only) in the same graph."""
        self._fixed_block(*self._h_graph_parts(tail))
        if not self.boundary_mgr.fused_walls:
            with step_part(_WALLS):
                for field_set in self._field_sets:
                    self._repin_h_walls(field_set)

    def _h_yee_block(self) -> None:
        with step_part('H update + PML'):
            self._h_block()

    def _h_graph_parts(self, tail=None):
        """(key, kept, block) of the H graph: _h_block, then a quiet step's tail (block, key part, kept)."""
        conformal, coefficients = getattr(self, self._CONFORMAL_TABLE), self._h_coefficients
        key, kept = ('h', id(conformal), id(coefficients)), (conformal, coefficients)
        if tail is None:
            return key, kept, self._h_yee_block
        tail_block, tail_key, tail_kept = tail

        def block():
            self._h_yee_block()
            tail_block()
        return key + tail_key, kept + (tail_kept,), block

    def _h_block(self) -> None:
        """H Yee + H CPML of every set (one launch), then per set the conformal table and the fused H rows (engine)."""
        raise NotImplementedError

    def _gain_correct_fields(self) -> None:
        """Gain media's E corrections (between the pole and the nonlinear corrections; eager path only)."""
        for gain in self.gain_media:
            gain.correct_field()

    def _e_yee_launch(self) -> None:
        """The Yee E + E CPML launch over every field set (engine kernel)."""
        raise NotImplementedError

    def _e_media_before(self, accumulate) -> None:
        """Media before the Yee E step: the nonlinear E^n store, then the pole updates of every set (engine)."""
        raise NotImplementedError

    def _e_media_after(self, accumulate, before_nonlinear=None) -> None:
        """Media after the Yee E step: the pole corrections of every set, before_nonlinear() (gain, eager path), then
        the nonlinear correction (engine)."""
        raise NotImplementedError

    def add_nonlinear(self, mask, **params):
        """chi2 / Kerr / TPA / free-carrier medium on the run-backend bool (nx, ny) cell `mask` (fdtd_nonlinear.
        add_nonlinear_region: n2, tpa_beta, carrier_lifetime, fca_cross_section, fcd_coefficient, pump_wavelength,
        d_eff, poling; SI), on the E component sets of _nonlinear_components; single-precision stepper only."""
        from .fdtd_nonlinear import add_nonlinear_region   # it imports this module
        self._require_single('nonlinear_medium')
        add_nonlinear_region(self, mask, **params)
        self._nonlinear_added(mask)

    def _nonlinear_added(self, mask) -> None:
        """Hook after add_nonlinear (hz: loss-split boxes and cells)."""
        return

    def add_gain(self, mask, **params):
        """Four-level gain medium on the run-backend bool (nx, ny) cell `mask` (fdtd_gain.add_gain_region; SI), per E
        component set; single-precision stepper only."""
        from .fdtd_gain import add_gain_region   # it imports this module
        self._require_single('gain_medium')
        add_gain_region(self, mask, **params)

    def _walls_need_repin(self, sources) -> bool:
        """Whether the wall re-pin after injection can change a field: False only with no source array, pole, gain or
        nonlinear medium (their writes after the fused rows may reach a row) and every source a point cell clear of the
        pinned rows (BoundaryManager.clear_of_walls); the source check is kept per source list."""
        if (self._out_of_plane_source is not None or self.drude_poles or self.lorentz_poles or self.gain_media
                or self.nonlinear is not None):
            return True
        checked = self._repin_check
        if (checked is None or len(checked[0]) != len(sources)
                or any(kept is not source for kept, source in zip(checked[0], sources))):
            needed = not all(self._source_clear_of_walls(source) for source in sources)
            checked = self._repin_check = (tuple(sources), needed)
        return checked[1]

    def _source_clear_of_walls(self, source) -> bool:
        """True for a point-like source whose every cell is clear of every field set's wall rows."""
        cells = _point_source_cells(source)
        return cells is not None and all(field_set.boundary_mgr.clear_of_walls(i, j)
                                         for field_set in self._field_sets for i, j in cells)

    def _inject_imaginary_sources(self, schedule, t_half) -> None:
        """Electric injection of the imaginary set (Bloch line sources: their tabled launches, else
        inject_electric_imaginary at t_half), in source order."""
        if len(self._field_sets) > 1:
            imaginary = self._field_sets[1].fields
            for source, launches in schedule.entries:
                if launches is not None:
                    for launch in launches[2]:
                        launch()
                elif hasattr(source, 'inject_electric_imaginary'):
                    source.inject_electric_imaginary(imaginary, t_half)

    # --- StepTable schedule ---------------------------------------------------

    def _step_schedule(self, sources, monitors):
        """The _StepSchedule of this source / monitor list (rebuilt when an entry, a step_launch_version or a
        sample_interval changed), its table prepared for the step from (n_step, time)."""
        key = (tuple((id(source), getattr(source, 'step_launch_version', 0)) for source in sources),
               tuple((id(monitor), getattr(monitor, 'sample_interval', 0)) for monitor in monitors))
        schedule = self._schedule
        if schedule is None or schedule.key != key:
            schedule = self._schedule = _StepSchedule(self, sources, monitors, key)
        if schedule.count is not None:
            with step_part(_SOURCES):
                schedule.table.prepare(self.n_step, float(self.time))
        return schedule

    def _source_step_launches(self, source, table):
        """(magnetic, electric, imaginary electric) fixed launches of a source on `table` (its step_launches; an exact
        core PointSource / LineSource of the ez engine onto E_z), None for one injected eagerly."""
        step_launches = getattr(source, 'step_launches', None)
        if step_launches is not None:
            return step_launches(self, table)
        if self.polarization == 'ez' and type(source) in (PointSource, LineSource):
            return [], [source.table_launch(table, self.fields.ez, True)], []
        return None

    def _quiet_step(self, schedule) -> bool:
        """Whether the step's injections, re-pins, PEC keeps and line DFTs join the step graphs: every source tabled,
        no source array, no gain medium (eager between the E step and the corrections), every set's rows fused."""
        return (schedule.tabled and self._out_of_plane_source is None and not self.gain_media
                and all(field_set.boundary_mgr.fused_walls for field_set in self._field_sets))

    def _h_tail(self, schedule, repin_walls):
        """(block, key part, kept) of a quiet step's H graph tail: the tabled magnetic injections, then the H re-pins
        of every set."""
        launches, field_sets = schedule.magnetic, self._field_sets

        def block():
            with step_part(_SOURCES):
                for launch in launches:
                    launch()
            if repin_walls:
                with step_part(_WALLS):
                    for field_set in field_sets:
                        self._repin_h_walls(field_set)
        return block, ('quiet', id(schedule), repin_walls), schedule

    def _e_tail(self, schedule, repin_walls, field_set):
        """(block, key part, kept) of a quiet step's E graph tail of one field set: its tabled electric injections,
        E re-pins and PEC keep; the last set adds the line monitors' DFT launches and the table's step count."""
        launches = schedule.electric_by_set[field_set.index]
        last = field_set.index == len(self._field_sets) - 1
        monitor_launches = schedule.monitor_launches if last else ()
        count = schedule.count if last else None
        keeps = self._pec_keeps()

        def block():
            with step_part(_SOURCES):
                for launch in launches:
                    launch()
            with step_part(_WALLS):
                if repin_walls:
                    self._repin_e_walls(field_set)
                self._apply_pec_keeps(field_set)
            with step_part(_MONITORS):
                for launch in monitor_launches:
                    launch()
            if count is not None:
                count()
        return block, ('quiet', id(schedule), repin_walls) + tuple(id(keep) for keep in keeps), (schedule, keeps)

    def _repin_h_walls(self, field_set) -> None:
        """Outer-face re-pin of the set's H components after the magnetic injections."""
        raise NotImplementedError

    def _repin_e_walls(self, field_set) -> None:
        """Outer-face re-pin of the set's E components after the electric injections."""
        raise NotImplementedError

    def _pec_keeps(self) -> tuple:
        """The PEC keep masks (on _pec_box) the E components are multiplied by after injection; () without PEC."""
        raise NotImplementedError

    def _apply_pec_keeps(self, field_set) -> None:
        """E components of the set *= their PEC keeps on _pec_box (pec_keep kernel: capturable); nothing without PEC."""
        raise NotImplementedError

    # --- loss accounting ------------------------------------------------------

    @property
    def enable_q_accum(self) -> bool:
        """Whether ohmic and pole losses accumulate into q_accum (allocated at the first enable)."""
        return self._enable_q_accum

    @enable_q_accum.setter
    def enable_q_accum(self, enabled) -> None:
        if enabled and self.complex_fields:
            raise NotImplementedError('absorbed power (track_absorption, em_heat_joule, q_accum) is not available with '
                                      'a Bloch phase k != 0: the complex field mixes the +k and -k responses')
        self._enable_q_accum = bool(enabled)
        if self._enable_q_accum:
            if self.q_accum is None:
                self.q_accum = self.xp.zeros((self.nx, self.ny), dtype=DTYPE)
            self._q_accum_enabled()

    def _q_accum_enabled(self) -> None:
        """Hook after every enable: allocate engine-specific loss buffers."""
        return

    def reset_q_accum(self) -> None:
        """Start a new accumulation window; a non-empty one is parked on the host as last_q_accum / last_q_accum_time
        (gpu: async copy into the pinned buffer, no host sync)."""
        if self.q_accum_time > 0.0:
            buffer = self._last_q_accum_buffer()   # copies into it queue on one stream: no wait for the last one
            if self.xp is np:
                np.copyto(buffer, self.q_accum)
            else:
                stream = self.xp.cuda.get_current_stream()
                self.q_accum.data.copy_to_host_async(ctypes.c_void_p(buffer.ctypes.data), self.q_accum.nbytes, stream)
                self._last_q_accum_event = stream.record()
            self.last_q_accum_time = self.q_accum_time
        if self.q_accum is not None:
            self.q_accum.fill(DTYPE(0.0))
        self.q_accum_time = 0.0

    def _last_q_accum_buffer(self, wait=False):
        """The host last_q_accum buffer (allocated at the first call: pinned on the gpu), after its pending copy when
        wait (a later async copy into it does not wait: only host reads and writes do)."""
        if self.last_q_accum is None:
            shape, dtype = (self.nx, self.ny), np.dtype(DTYPE)
            if self.xp is np:
                self.last_q_accum = np.empty(shape, dtype=dtype)
            else:
                memory = self.xp.cuda.alloc_pinned_memory(self.nx * self.ny * dtype.itemsize)
                self.last_q_accum = np.frombuffer(memory, dtype=dtype, count=self.nx * self.ny).reshape(shape)
        elif wait and self._last_q_accum_event is not None:
            self._last_q_accum_event.synchronize()
            self._last_q_accum_event = None
        return self.last_q_accum

    def host_last_q_accum(self):
        """The last completed window's energy density [J/m^3] as a host float32 array (None before the first one),
        after its device-to-host copy finished (one event wait on the gpu)."""
        return None if self.last_q_accum is None else self._last_q_accum_buffer(wait=True)

    def take_absorbed_power(self, merge_previous: bool = False):
        """Mean absorbed power density [W/m^3] since the last call (new array), then a window reset; None for an empty
        window or before accumulation was enabled. merge_previous (end-of-run flush) first folds in the last window
        (one upload of the host copy)."""
        window = float(self.q_accum_time)
        if self.q_accum is None or window <= 0.0:
            return None
        if merge_previous and self.last_q_accum is not None:
            self.q_accum += self.xp.asarray(self.host_last_q_accum())
            window += float(self.last_q_accum_time)
            self.q_accum_time = window
        power_density = self.q_accum * DTYPE(1.0 / window)
        self.reset_q_accum()
        return power_density

    # --- snapshot solutions (EMPhysics.solution_state) ------------------------

    def solution_state(self) -> dict:
        """Host copies of the renderer inputs stepping changes: the real field set as stored (field dtype; the
        imaginary Bloch set is never rendered), the clock, both absorbed-power windows, the nonlinear carrier densities
        and the gain populations N1 / N2."""
        state = {name: host_copy(getattr(self.fields, name)) for name in self.fields.components}
        state['time'] = float(self.time)
        state['q_accum'] = None if self.q_accum is None else host_copy(self.q_accum)
        state['q_accum_time'] = float(self.q_accum_time)
        last = self.host_last_q_accum()
        state['last_q_accum'] = None if last is None else last.copy()
        state['last_q_accum_time'] = float(self.last_q_accum_time)
        state['media'] = [host_copy(values) for values in self._rendered_media_arrays()]
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back in place (graph-captured fields, q_accum and media boxes keep their pointers)."""
        for name in self.fields.components:
            write_host_into(getattr(self.fields, name), state[name])
        self.time = state['time']
        if (state['q_accum'] is None) != (self.q_accum is None):
            raise RuntimeError(f'em_fdtd_{self.polarization} restore_solution: absorbed-power accumulation was switched '
                               'on or off since this state was taken')
        if self.q_accum is not None:
            write_host_into(self.q_accum, state['q_accum'])
        self.q_accum_time = state['q_accum_time']
        last = state['last_q_accum']
        if last is None:
            self.host_last_q_accum()   # no copy in flight into a buffer that is dropped
            self.last_q_accum = None
        else:
            write_host_into(self._last_q_accum_buffer(wait=True), last)
        self.last_q_accum_time = state['last_q_accum_time']
        media = self._rendered_media_arrays()
        if len(media) != len(state['media']):
            raise RuntimeError(f"em_fdtd_{self.polarization} restore_solution: {len(state['media'])} medium arrays in "
                               f'the state, {len(media)} in the engine (a state of another build?)')
        for target, values in zip(media, state['media']):
            write_host_into(target, values)

    def reset_state(self) -> None:
        """The state of a just built engine, zeroed in place (the step graphs hold the arrays): both field sets, CPML
        psi, pole currents, absorption windows, clock; materials, coefficients and step graphs stay. ValueError with a
        nonlinear or gain medium (their carriers and populations are no zero state)."""
        if self.nonlinear is not None or self.gain_media:
            raise ValueError(f'em_fdtd_{self.polarization}: the state of a nonlinear or gain medium cannot be reset '
                             'in place')
        self.fields.reset()
        cpml = self.boundary_mgr.cpml
        arrays = [] if cpml is None else [rows.psi for rows in cpml._rows.values() if rows is not None]
        for array in (*arrays, *self._pole_state_arrays()):
            array.fill(0)
        self.host_last_q_accum()   # nothing in flight into the window dropped next
        self.last_q_accum, self.last_q_accum_time = None, 0.0
        if self.q_accum is not None:
            self.q_accum.fill(0)
        self.q_accum_time = 0.0
        self.time, self.n_step = 0.0, 0

    def _pole_state_arrays(self) -> list:
        """Every array the pole updates step or total into (reset_state)."""
        raise NotImplementedError

    def _rendered_media_arrays(self) -> list:
        """Run-backend box arrays the renderer reads from the C5 media: carrier densities (float64) of the nonlinear
        components, then N1 and N2 (float64) of every gain component."""
        arrays = [] if self.nonlinear is None else [component['density'] for component in self.nonlinear.components
                                                    if 'density' in component]
        for gain in self.gain_media:
            for component in gain.components:
                arrays.extend(component['populations'][level] for level in (1, 2))
        return arrays

    # --- time stepping --------------------------------------------------------

    def _finish_step(self, t_full, monitors, resample_probes, schedule, quiet) -> None:
        """End of advance: E^{n+1} loss half while accumulating, clock to t_full, then the monitors at t_full (the
        FieldProbeRows row recorded in the E graph: re-sampled first when resample_probes, then stamped); the
        schedule's line DFTs and step count ran in the E graph of a quiet step, else they run here."""
        if self._enable_q_accum:
            with step_part('absorbed power'):
                self._accumulate_e_new_half()
        self.n_step += 1
        self.time = t_full
        with step_part(_MONITORS):
            self._sample_monitors(t_full, monitors, resample_probes, schedule, quiet)

    def _sample_monitors(self, t_full, monitors, resample_probes, schedule, quiet) -> None:
        if self._probes_recorded:
            self._probes_recorded = False
            if resample_probes:
                self._probe_rows.rewrite_last_row()
            self._probe_rows.stamp(t_full)
        fields, scheduled = self.fields, schedule.scheduled_monitors
        for monitor in monitors:
            if not hasattr(monitor, 'update'):
                if not getattr(monitor, 'recorded_by_rows', False):
                    monitor.record(fields, t_full)
            elif id(monitor) not in scheduled and self.n_step % monitor.sample_interval == 0:
                monitor.update(fields, t_full)   # DFT monitors sample every sample_interval steps
        if schedule.count is not None:
            if not quiet:   # the tabled DFTs skip the steps between samples on the device (NaN sample times)
                for launch in schedule.monitor_launches:
                    launch()
                schedule.count()
            schedule.table.advance_host()

    def advance_steps(self, n_steps, sources=(), monitors=()) -> None:
        """n_steps advance()s (EMPhysics.advance_ticks: the runner's hand-off); on the gpu runs of quiet steps
        (_block_steps) replay as one graph each (_advance_block), the same launches in the same order."""
        done = 0
        while done < n_steps:
            self._begin_step(sources)
            schedule = self._step_schedule(sources, monitors)
            block = self._block_steps(n_steps - done, schedule, monitors)
            if block > 1:
                self._advance_block(block, sources, monitors, schedule)
            else:
                self.advance(sources, monitors)
            done += block

    def _begin_step(self, sources) -> None:
        """Hook at the start of advance (hz: the lazy E rebuild and the source protocol check)."""
        return

    def _block_steps(self, remaining, schedule, monitors) -> int:
        """Steps from now (a power of two up to STEP_BLOCK_STEPS and `remaining`) that run as one graph: gpu step
        graphs, a quiet step (_quiet_step), no loss accumulation (its host window clock), no monitor recording eagerly
        within them (a FieldProbe the probe rows did not take, a box DFT sample due); 1 otherwise."""
        if remaining < 2 or not self.use_step_graphs or self._enable_q_accum or not self._quiet_step(schedule):
            return 1
        limit = min(remaining, STEP_BLOCK_STEPS)
        for monitor in monitors:
            if not hasattr(monitor, 'update'):
                if not getattr(monitor, 'recorded_by_rows', False):
                    return 1
            elif id(monitor) not in schedule.scheduled_monitors:
                # _finish_step samples it after the step with (n_step + 1 + offset) % sample_interval == 0
                limit = min(limit, (-(self.n_step + 1)) % int(monitor.sample_interval))
        return 1 if limit < 2 else 1 << (limit.bit_length() - 1)

    def _advance_block(self, n_block, sources, monitors, schedule) -> None:
        """n_block quiet steps as one step graph of the raw H and E blocks repeated (a nested graph cannot be
        captured), the StepTable prepared for all of them first; then per step the host clock, step count, probe stamp
        and table mirror (_finish_step), as advance's quiet path."""
        repin_walls = self._walls_need_repin(sources)
        if schedule.count is not None:
            schedule.table.prepare(self.n_step, float(self.time), steps_ahead=n_block)
        self._take_probe_launch(monitors, rows=n_block)
        h_key, h_kept, h_block = self._h_graph_parts(self._h_tail(schedule, repin_walls))
        e_key, e_kept, e_block = self._e_graph_parts(
            [self._e_tail(schedule, repin_walls, field_set) for field_set in self._field_sets])

        def block():
            for _ in range(n_block):
                h_block()
                e_block()
        self._fixed_block(('steps', n_block, h_key, e_key), (h_kept, e_kept), block)
        self.n_block_steps += n_block
        recorded = self._probes_recorded
        for _ in range(n_block):   # the clock sums of advance: t_full = t_start + dt per step
            self._probes_recorded = recorded
            self._finish_step(float(self.time) + float(self.dt), monitors, False, schedule, True)

    def _take_probe_launch(self, monitors, rows=1) -> None:
        """Start of advance (gpu): this step's probe_rows launch over the FieldProbes among monitors (taken over at
        their first step: float32 / float64 cupy fields of this engine; room for `rows` steps), None without."""
        self._step_probes = None
        if self.xp is np:
            return
        scan = (id(monitors), len(monitors))
        if scan != self._probe_scan:
            self._probe_scan = scan
            for monitor in monitors:
                if isinstance(monitor, FieldProbe) and not monitor.recorded_by_rows:
                    if self._probe_rows is None:
                        self._probe_rows = FieldProbeRows(self.fields, self.dtype)
                    if self._probe_rows.accepts(monitor):
                        self._probe_rows.add(monitor)
        if self._probe_rows is not None:
            self._step_probes = self._probe_rows.next_launch(rows=rows)

    def _probe_recorded_parts(self, key, kept, block):
        """(key, kept, block) of the step's E launches for _fixed_block: the ca storage tuple's id in the key (`kept`:
        further objects whose ids the key holds), ending with this step's probe record when one was taken (its launch
        id in the key, the launch kept with the entry; the probes read the real set; _probes_recorded set)."""
        ca_coefficients = self._ca_coefficients
        key = key + (id(ca_coefficients),)
        launch = self._step_probes
        if launch is None:
            return key, (ca_coefficients, kept), block
        self._step_probes = None
        self._probes_recorded = True
        kernel, grid, threads, args = launch

        def recorded_block():
            block()
            kernel(grid, threads, args)
        return key + (id(launch),), (launch, ca_coefficients, kept), recorded_block

    def _media_key(self, accumulate):
        """(key part, kept) of the media launches in an E graph: pole counts (poles are only appended, their arrays
        rewritten in place), accumulate, the nonlinear component list (reassigned by every medium added) and carriers."""
        nonlinear = self.nonlinear
        components = None if nonlinear is None else nonlinear.components
        key = (len(self.drude_poles), len(self.lorentz_poles), bool(accumulate), id(components),
               None if nonlinear is None else nonlinear.has_carriers)
        return key, components

    def _probes_need_resample(self, sources, t_half, repin_walls, source_array_writes_e) -> bool:
        """Whether this step's probe record (inside the E graph) may be stale after an eager (not quiet) tail: a probe
        reads an E component and an eager write after the graph may have changed one (wall re-pin, PEC keep, non-fused
        rows (media then correct after the graph too), gain media, a source array, or a source injection; an exact
        point source only while its float32 value at t_half is non-zero, the value its injection adds)."""
        if not self._probes_recorded or self._probe_rows.components.isdisjoint(self._E_COMPONENTS):
            return False
        if (repin_walls or source_array_writes_e or self._pec_box is not None or self.gain_media
                or not self._field_sets[0].boundary_mgr.fused_walls):
            return True
        return not all(self._e_injection_skipped(source, t_half) for source in sources)

    def _e_injection_skipped(self, source, t) -> bool:
        """True when the source's E-side injection at t writes nothing: no E-side injection (hz: no inject_electric),
        or an exact PointSource (ez) / ElectricDipoleSource (hz) whose DTYPE(amplitude temporal(t)) is 0."""
        source_type = type(source)
        if self.polarization == 'hz':
            if not hasattr(source, 'inject_electric'):
                return True
            if source_type is not ElectricDipoleSource:
                return False
        elif source_type is not PointSource:
            return False
        return DTYPE(source.amplitude * source.temporal(t)) == 0

    def _fixed_block(self, key, kept, block):
        """Run block() (launches with fixed arguments) through the step-graph cache (core.step_graphs): key holds the
        ids of the replaceable inputs, kept alive with the entry; fields, CPML psi, coefficients and the 1D spacings
        are rewritten in place, never reassigned (physics/em sub file "FDTD step graphs"), except the
        coefficient storage tuples on a layout change (their ids are in the keys)."""
        self._step_graphs.run(key, kept, block)

    @property
    def use_step_graphs(self) -> bool:
        """Whether blocks replay as CUDA graphs (gpu, STEP_GRAPHS, no failed capture)."""
        return self._step_graphs.enabled

    @property
    def n_step_graphs(self) -> int:
        """CUDA graph captures made."""
        return self._step_graphs.n_captured

    # --- masks ----------------------------------------------------------------

    def _apply_pec_keep(self, keep, box, *arrays) -> None:
        """arrays (each on `box`) *= the bool keep mask `keep` (on _pec_box) where the boxes overlap (build time)."""
        overlap = None if self._pec_box is None else _box_overlap(box, self._pec_box)
        if overlap is None:
            return
        inside, keep_part = overlap
        for array in arrays:
            target = array[inside]
            self.xp.multiply(target, keep[keep_part], out=target)

    def _set_buffers(self, shape):
        """One zeroed pole buffer of `shape` in the field dtype per field set."""
        return [self.xp.zeros(shape, dtype=self.dtype) for _ in self._field_sets]

    def _check_cell_mask(self, mask, what):
        """TypeError unless `mask` is a run-backend bool (nx, ny) cell mask."""
        check_backend_array(mask, (self.nx, self.ny), np.bool_, what, xp=self.xp)

    def _check_weight_shape(self, weight, what):
        """ValueError unless the host weight array has the (nx, ny) cell shape and lies in [0, 1]."""
        if weight.shape != (self.nx, self.ny) or not (np.all(weight >= 0.0) and np.all(weight <= 1.0)):
            raise ValueError(f"{what} must be a host (nx, ny) = ({self.nx}, {self.ny}) array in [0, 1], got shape "
                             f"{weight.shape}")

    def _pole_cell_mask(self, mask):
        """Checked run-backend bool cell mask of a pole; None = all cells."""
        if mask is None:
            return self.xp.ones((self.nx, self.ny), dtype=np.bool_)
        self._check_cell_mask(mask, 'Pole mask')
        return mask
