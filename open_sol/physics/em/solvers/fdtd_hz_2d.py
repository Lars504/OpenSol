"""FDTDEngine2D_Hz: the 2D Yee engine of H_z polarisation (H_z at cell centres, E_x / E_y on the faces) with
face-averaged eps / sigma, Drude / Lorentz poles and PEC masks."""
import numpy as np

from ....core.constants import EPS0
from ..placement import PERMITTIVITY_ARRAYS
from ..yee_grid import face_average, face_pec, face_shares
from . import fdtd_hz_2d_kernels as _kernels
from ..materials import material_state
from .fdtd_2d_base import _YeeEngine2DBase, _box_overlap, _bounding_box, _union_box
from .fdtd_conformal_kernels import conformal_hz, sparse_launch


class FDTDEngine2D_Hz(_YeeEngine2DBase):
    """2D Yee engine, H_z polarisation: H_z at cell centres, E_x / E_y on the hi-y / hi-x faces, H_z stepped before E.
    Face eps / sigma / pole weights are yee_grid.face_average of the cell arrays; subpixel_smoothing replaces eps (eps_x
    / eps_y, ca, cb) on the interface faces."""
    # Direct MaterialGrid writes must target eps_xx / eps_yy (eps_r is not read), followed by materials_changed.

    polarization = 'hz'
    _E_COEFFICIENT_MATERIALS = frozenset({*PERMITTIVITY_ARRAYS['hz'], 'sigma_e'})
    _E_COMPONENTS = frozenset({'ex', 'ey'})
    _CA_NAMES = ('ca_x', 'ca_y')
    subpixel_smoothing = None   # physics/em/subpixel_smoothing.SubpixelSmoothing (EMPhysics.set_subpixel_smoothing)
    _conformal_cells = None     # (cell, extra device arrays, launch) of set_conformal_cells, None = off

    def __init__(self, grid, fields, materials, boundary_manager):
        # Base: polarization check of the BoundaryManager, eps_xx / eps_yy registered (what E_x / E_y see), curl
        # spacings (*_e at cell centres for H_z, *_h at hi faces for E_x / E_y), launch scalars, da / db, clock and the
        # J.E window (q_accum allocated at the first enable).
        super().__init__(grid, fields, materials, boundary_manager)

        # Run-backend cell widths in the field dtype for the loss split (q_accum_hz); the host float64 ones weight the
        # face averages.
        xp = self.xp
        self._cell_dx_real = xp.asarray(self._cell_dx, dtype=self.dtype)
        self._cell_dy_real = xp.asarray(self._cell_dy, dtype=self.dtype)
        self._unit_scale_real = self._real(1.0)
        # face_average weights (field dtype) of the fused E-coefficient rebuild: *_y along y (E_x faces), *_x along x
        # (E_y).
        lower_share_y, upper_share_y = face_shares(self._cell_dy, self._periodic_y, self.dtype)
        lower_share_x, upper_share_x = face_shares(self._cell_dx, self._periodic_x, self.dtype)
        self._lower_share_y, self._upper_share_y = xp.asarray(lower_share_y), xp.asarray(upper_share_y)
        self._lower_share_x, self._upper_share_x = xp.asarray(lower_share_x), xp.asarray(upper_share_x)

        # cb per E face set (also corrects E for the Drude current, the Lorentz polarisation step and the CPML psi term)
        # and ca (per face, or the uniform 1 while sigma_e is 0 everywhere: base "Coefficient storage"), rewritten in
        # place by one fused kernel. The absolute face eps [F/m] eps_x / eps_y is read only by the C5 nonlinear medium:
        # allocated by face_permittivities (None before; the sheet calibration recomputes from eps_xx / eps_yy).
        shape = (self.nx, self.ny)
        self.ca_x = self.ca_y = None
        self.cb_x = xp.empty(shape, dtype=self.dtype)
        self.cb_y = xp.empty(shape, dtype=self.dtype)
        self.eps_x = self.eps_y = None
        self._no_face_eps = xp.zeros(1, dtype=self.dtype)   # unwritten stand-in of the rebuild kernel (write_eps 0)
        # bool face keep masks on _pec_box (bounding box of both components' PEC faces): False on faces touching a PEC
        # cell, None until a PEC region exists. Every E-coefficient rebuild folds them into cb (and a per-face ca; Yee
        # update, CPML psi and pole corrections leave PEC faces at 0); advance re-zeroes only _pec_box after injection.
        self._keep_x = None
        self._keep_y = None
        self._pec_box = None
        # Set by eps_*_update (lazy rebuild in refresh_coefficients), cleared by every E-coefficient rebuild.
        self._e_coefficients_dirty = False
        self._rebuild_e_coefficients()
        self._rebuild_h_coefficients()

        # Dispersive poles: per E component, auxiliary arrays on the bounding box of its face weights; the Drude and
        # Lorentz damping / restoring / drive are scalars. Pole regions: one face list ({'component', 'box', 'weight'}, PEC keep
        # folded into weight) per distinct cell mask, shared by every pole on it (a Drude + 3 Lorentz metal stores 1).
        self.drude_poles = []
        self.lorentz_poles = []
        self._pole_regions = []
        # 'ex' / 'ey' -> union of that component's pole face boxes, the only part of the pole power totals ever written.
        self._pole_power_boxes = {}
        # Union cell mask of every pole (run-backend bool), allocated with the first pole; used only by the loss split.
        self._pole_cell = None
        # The same three for the C5 nonlinear medium's TPA / FCA power (its own totals and membership, so a pole |
        # nonlinear face gives each power to its own cell): face boxes, cell mask (with the first add_nonlinear).
        self._nonlinear_power_boxes = {}
        self._nonlinear_cell = None

        # Coupling-injected H_z source (inject_source('hz_source', ...)), added every step.
        self._out_of_plane_source = None
        # len(sources) of the last source-protocol check (host-only, redone when the list length changes).
        self._checked_source_count = -1

        # _pole_power_x / _pole_power_y hold the step's pole dissipation density [W/m^3] on the E_x / E_y faces while
        # accumulating with poles (full-grid for q_accum_hz, zeroed per step only on _pole_power_boxes); the
        # _nonlinear_power_x / _y the step's time-centred TPA / FCA power the same way (on _nonlinear_power_boxes).
        self._pole_power_x = None
        self._pole_power_y = None
        self._nonlinear_power_x = None
        self._nonlinear_power_y = None
        # 1-element stand-ins for the power totals / membership masks when q_accum_hz runs without poles / medium.
        self._no_pole_power = None
        self._no_pole_cell = None
        # (grid, block, box ints, loss-box sigma_e copy or None) of q_accum_hz on the cells that can receive loss, grid
        # None for none; None = stale (refreshed at the next accumulation after finalize, a sigma_e change or a new pole
        # / nonlinear region). The copy (C-contiguous float32 on the loss box) exists only for a parked sigma_e
        # (MaterialGrid.park); else the kernel reads the full-grid MaterialGrid array.
        self._loss_box_args = None

    # --- PhysicsSolver contract -----------------------------------------------

    def state(self):
        """Public fields: hz, eps_xx, eps_yy, sigma_e, q_accum (None before accumulation), q_accum_time; the staggered
        ex / ey are not state (the renderer gives them collocated); parked material arrays read as device copies
        (materials.material_state)."""
        return material_state({
            'hz': self.fields.hz,
            'eps_xx': self.materials.eps_xx,
            'eps_yy': self.materials.eps_yy,
            'sigma_e': self.materials.sigma_e,
            'q_accum': self.q_accum,
            'q_accum_time': self.q_accum_time,
        }, self.materials)

    def _permittivity_written(self) -> None:
        """eps_xx_update / eps_yy_update (inject_source): E face coefficients rebuilt at the next step."""
        self._e_coefficients_dirty = True

    def refresh_coefficients(self) -> None:
        """Rebuild the E face coefficients when an eps_*_update left them stale (no host sync)."""
        if self._e_coefficients_dirty:
            self._rebuild_e_coefficients()

    # --- loss accounting ------------------------------------------------------

    def _q_accum_enabled(self) -> None:
        """1-element stand-ins for q_accum_hz, then the pole / nonlinear power totals when a pole / medium exists."""
        if self._no_pole_power is None:
            self._no_pole_power = self.xp.zeros(1, dtype=self.dtype)
            self._no_pole_cell = self.xp.zeros(1, dtype=np.bool_)
        self._ensure_pole_power_totals()
        self._ensure_nonlinear_power_totals()

    def _ensure_pole_power_totals(self) -> None:
        """Allocate the full-grid face pole power totals (field dtype) once accumulation is on and a pole exists."""
        if self._enable_q_accum and self._pole_cell is not None and self._pole_power_x is None:
            self._pole_power_x = self.xp.zeros((self.nx, self.ny), dtype=self.dtype)
            self._pole_power_y = self.xp.zeros((self.nx, self.ny), dtype=self.dtype)
            for pole in self.drude_poles + self.lorentz_poles:
                for face in pole['faces']:
                    self._attach_face_views(face)

    def _ensure_nonlinear_power_totals(self) -> None:
        """Allocate the full-grid face nonlinear power totals (field dtype) once accumulation is on and a nonlinear
        medium exists."""
        if self._enable_q_accum and self._nonlinear_cell is not None and self._nonlinear_power_x is None:
            self._nonlinear_power_x = self.xp.zeros((self.nx, self.ny), dtype=self.dtype)
            self._nonlinear_power_y = self.xp.zeros((self.nx, self.ny), dtype=self.dtype)

    def _attach_face_views(self, face) -> None:
        """Cache the box views 'e' (one per field set), 'cb', 'pole_power' (None before the totals exist) on a pole
        face: the field, coefficient and total arrays are only ever rewritten in place, so the views stay valid."""
        _, cb_face, pole_power, _ = self._component_arrays(face['component'])
        box = face['box']
        face['e'] = [getattr(field_set.fields, face['component'])[box] for field_set in self._field_sets]
        face['cb'] = cb_face[box]
        face['pole_power'] = None if pole_power is None else pole_power[box]

    # --- time stepping ------------------------------------------------------------

    def advance(self, sources=(), monitors=()) -> None:
        """One iteration: H_z update, magnetic sources at t, hz_source, H_z walls, E update, electric sources at
        t+dt/2 (each source at the centre time of its update), E walls, PEC, E^{n+1} loss half, then monitors at
        t+dt. Sources drive the real field set (Bloch line sources also the imaginary one); walls and PEC act on every
        set."""
        self.refresh_coefficients()
        if len(sources) != self._checked_source_count:
            self._check_source_protocol(sources)

        fields = self.fields
        t_start = float(self.time)
        t_half = t_start + 0.5 * float(self.dt)
        t_full = t_start + float(self.dt)
        # point sources clear of the pinned rows, no poles / media: the re-pins below would rewrite equal values
        repin_walls = self._walls_need_repin(sources)
        self._take_probe_launch(monitors)   # recorded at the end of the real set's E graph

        self.update_h()
        for source in sources:
            if hasattr(source, 'inject_magnetic'):
                source.inject_magnetic(fields, t_start)
        if self._out_of_plane_source is not None:   # inject_source('hz_source', ...)
            fields.hz += self._out_of_plane_source
        # The outer-face BCs pin their rows / faces again after injection, so a current on a pec / pmc wall or a
        # mirror plane radiates nothing and a mirror image follows a source next to its plane.
        if repin_walls:
            for field_set in self._field_sets:
                field_set.boundary_mgr.apply_hz_walls(field_set.fields.hz)

        self.update_e()
        for source in sources:
            if hasattr(source, 'inject_electric'):
                source.inject_electric(fields, t_half)
        self._inject_imaginary_sources(sources, t_half)
        # ca = cb = 0 already pins the PEC faces through the update; the keep catches injections and wall re-pins there.
        pec_box = self._pec_box
        for field_set in self._field_sets:
            set_fields = field_set.fields
            if repin_walls:
                field_set.boundary_mgr.apply_exy_walls(set_fields.ex, set_fields.ey)
            if pec_box is not None:   # in place on the views (no setitem copy back); bool keeps cast in the kernel
                for field, keep in ((set_fields.ex, self._keep_x), (set_fields.ey, self._keep_y)):
                    pinned = field[pec_box]
                    self.xp.multiply(pinned, keep, out=pinned)
        # hz_source and the magnetic injections write H_z before the E graph: only E-side writes can stale the record
        self._finish_step(t_full, monitors, self._probes_need_resample(sources, t_half, repin_walls, False))

    def _check_source_protocol(self, sources) -> None:
        """TypeError for a source with neither inject_magnetic nor inject_electric (host-only)."""
        for source in sources:
            if not (hasattr(source, 'inject_magnetic') or hasattr(source, 'inject_electric')):
                raise TypeError(f"{type(source).__name__} does not implement the H_z source protocol "
                                f"inject_magnetic(fields, t) / inject_electric(fields, t)")
        self._checked_source_count = len(sources)

    def update_h(self):
        """Yee H_z update + CPML / BC post of every field set (each reads only E, so the order of the sets is free):
        Yee, conformal cells, CPML and the fused outer-face rows as one step graph on the gpu (row copies after it)."""
        conformal, coefficients = self._conformal_cells, self._h_coefficients
        self._fixed_block(('h', id(conformal), id(coefficients)), (conformal, coefficients), self._h_block)
        for field_set in self._field_sets:
            if not field_set.boundary_mgr.fused_walls:
                field_set.boundary_mgr.apply_hz_walls(field_set.fields.hz)

    def _h_block(self):
        """H_z Yee (+ the conformal cells), the H_z CPML and the fused H_z rows of every field set: fixed arguments
        only (_fixed_block)."""
        da, db, h_uniform = self._h_coefficients   # storage + flag (self.db: the full-grid view the CPML reads)
        for field_set in self._field_sets:
            fields, partner = field_set.fields, field_set.partner_fields
            _kernels.update_hz_kernel(
                self._k_grid, self._k_block,
                (fields.hz, fields.ex, fields.ey, da, db,
                 self._inv_dx_e_1d, self._inv_dy_e_1d,
                 self._nx_i32, self._ny_i32, self._periodic_x_i32, self._periodic_y_i32, h_uniform,
                 partner.ex, partner.ey, self._wrap_cos_x, field_set.wrap_sin_x, self._wrap_cos_y,
                 field_set.wrap_sin_y))
            if self._conformal_cells is not None:
                cell, cell_extra, (grid, block, count) = self._conformal_cells
                conformal_hz(grid, block, (fields.hz, fields.ex, fields.ey, db, self._inv_dx_e_1d,
                                           self._inv_dy_e_1d, cell, cell_extra, count, self._ny_i32, h_uniform))
            self._cpml_post(field_set, 'hz', fields.ex, fields.ey, fields.hz, self.db)
            if field_set.boundary_mgr.fused_walls:   # one launch, no temporary: capturable
                field_set.boundary_mgr.apply_hz_walls(fields.hz)

    def _update_e_set(self, field_set):
        """update_e of one field set (the E kernel reads only H_z, so the sets may follow each other)."""
        fields, k = field_set.fields, field_set.index
        ex, ey, hz = fields.ex, fields.ey, fields.hz
        partner = field_set.partner_fields
        accumulate = self._enable_q_accum   # never with two field sets (enable_q_accum refuses Bloch k != 0)
        with_pole_power = accumulate and self._pole_power_x is not None
        # Outside the union pole / medium boxes the totals are never written, so they stay 0 from allocation.
        if with_pole_power:
            for component, box in self._pole_power_boxes.items():
                self._component_arrays(component)[2][box].fill(0)
        if accumulate and self._nonlinear_power_x is not None:
            for component, box in self._nonlinear_power_boxes.items():
                self._nonlinear_totals(component)[box].fill(0)
        nonlinear = self.nonlinear   # never with two field sets (add_nonlinear refuses Bloch k != 0)
        boundary_mgr = field_set.boundary_mgr
        # Poles alone (no gain, nonlinear media or eager row copies between them and the Yee E step): the pole updates
        # (with their fused dissipation into the face power totals while accumulating: fixed arrays rewritten in
        # place), the E step and the pole corrections replay as one step graph, in the same order.
        poles_in_graph = (bool(self.drude_poles or self.lorentz_poles) and nonlinear is None
                          and not self.gain_media and boundary_mgr.fused_walls)
        if nonlinear is not None:
            nonlinear.store_previous()
        if not poles_in_graph:
            self._pole_updates(k, with_pole_power)
            for gain in self.gain_media:   # four-level gain: a Lorentz pole driven by N1 - N2 per face set (fdtd_gain)
                gain.update_polarization()

        ca_x, ca_y, ca_uniform = self._ca_coefficients   # storage + flag; its id joins the E graph key (_e_graph)

        def e_block():   # Yee E_x / E_y + their CPML (+ the fused E rows): fixed arguments only (_fixed_block)
            _kernels.update_exy_kernel(
                self._k_grid, self._k_block,
                (ex, ey, hz, ca_x, self.cb_x, ca_y, self.cb_y,
                 self._inv_dx_h_1d, self._inv_dy_h_1d,
                 self._nx_i32, self._ny_i32, self._periodic_x_i32, self._periodic_y_i32, ca_uniform,
                 partner.hz, self._wrap_cos_x, field_set.wrap_sin_x, self._wrap_cos_y, field_set.wrap_sin_y))
            self._cpml_post(field_set, 'exy', hz, ex, ey, self.cb_x, self.cb_y)
            if boundary_mgr.fused_walls:
                boundary_mgr.apply_exy_walls(ex, ey)

        if poles_in_graph:
            def pole_block():   # pole updates from E^n, Yee E (+ CPML, fused rows), pole corrections (_fixed_block)
                self._pole_updates(k, with_pole_power)
                e_block()
                self._pole_corrections(k)

            # poles are only appended (face arrays and cached views rewritten in place): the counts name the launch
            # set; the power totals are allocated once (their views cached on the faces)
            self._e_graph(k, ('e', k, len(self.drude_poles), len(self.lorentz_poles), with_pole_power), pole_block)
            return
        self._e_graph(k, ('e', k), e_block)
        if not boundary_mgr.fused_walls:
            boundary_mgr.apply_exy_walls(ex, ey)   # apply_exy_post's outer-face rows (eager without fused walls)
        self._pole_corrections(k)
        for gain in self.gain_media:
            gain.correct_field()

        # Kerr / TPA / free carriers last, per E face set: implicit in E^{n+1} on top of every linear correction; the
        # TPA / FCA power goes to the face nonlinear power totals (fdtd_nonlinear). Then the gain populations see
        # E^{n+1}.
        if nonlinear is not None:
            nonlinear.correct(accumulate)
        for gain in self.gain_media:
            gain.update_populations()

    def _pole_updates(self, k, with_pole_power):
        """Drude J / Lorentz P of field set k from the pre-update E^n on each face box (+ each pole's dissipation density
        into the face pole power totals while accumulating, fused into its update launch)."""
        # Kernel notes in fdtd_hz_2d_kernels: Drude leap-frog J^{n+1/2} = J^{n-1/2} + damping J^{n-1/2} + drive weight
        # E^n (the region weight carries the PEC keep, so faces outside the metal keep J = 0); Lorentz in velocity form,
        # dp = P^{n+1} - P^n from (dp, p, E^n), then p = P^{n+1}. While accumulating, each pole adds its dissipation
        # (-d / D_f) xbar^2 / dt of this update (the stored polarisation energy never counts as heat; no E^{n+1} half).
        # Faces carry cached box views 'e', 'cb', 'pole_power' (_attach_face_views).
        for drude in self.drude_poles:
            for face in drude['faces']:
                if with_pole_power:
                    _kernels.drude_j_update_power(drude['damping'], drude['drive'], face['weight'],
                                                  drude['power_factor'], face['e'][k], face['j'][k],
                                                  face['pole_power'])
                else:
                    _kernels.drude_j_update(drude['damping'], drude['drive'], face['weight'], face['e'][k],
                                            face['j'][k])
        for lorentz in self.lorentz_poles:
            for face in lorentz['faces']:
                if with_pole_power:
                    _kernels.lorentz_p_update_power(lorentz['damping'], lorentz['restoring'], lorentz['drive'],
                                                    face['weight'], lorentz['power_factor'], face['e'][k],
                                                    face['p'][k], face['dp'][k], face['pole_power'])
                else:
                    _kernels.lorentz_p_update(lorentz['damping'], lorentz['restoring'], lorentz['drive'],
                                              face['weight'], face['e'][k], face['p'][k], face['dp'][k])

    def _pole_corrections(self, k):
        """Drude and Lorentz E corrections of field set k on each face box after the Yee E step (and its rows)."""
        # Drude E^{n+1} = E_pred - cb J^{n+1/2} (cb carries the semi-implicit conduction factor of the Yee update, so
        # sigma_e and a Drude pole on one face stay consistent).
        for drude in self.drude_poles:
            for face in drude['faces']:
                _kernels.drude_e_correction(face['j'][k], face['cb'], face['e'][k])
        # Lorentz (cb / dt) (P^{n+1} - P^n) (D = eps0 eps_inf E + P bookkeeping; cb carries the sigma_e factor as for
        # Drude); P^{n+1} - P^n is the dp buffer.
        for lorentz in self.lorentz_poles:
            for face in lorentz['faces']:
                _kernels.lorentz_e_correction(face['dp'][k], face['cb'], self._inv_dt_real, face['e'][k])

    def _nonlinear_added(self, mask) -> None:
        """add_nonlinear acts per E_x / E_y face set (face_average of the cell coefficients): its cells join the
        nonlinear membership mask of the loss split and its face boxes the nonlinear power boxes."""
        for component in self.nonlinear.components:
            name = component['name']
            self._nonlinear_power_boxes[name] = _union_box(self._nonlinear_power_boxes.get(name), component['box'])
        if self._nonlinear_cell is None:
            self._nonlinear_cell = mask.copy()
        else:
            self._nonlinear_cell |= mask
        self._loss_box_args = None   # the nonlinear power boxes grew
        self._ensure_nonlinear_power_totals()

    def _nonlinear_totals(self, component):
        """Face nonlinear power total of 'ex' / 'ey' (None before allocation)."""
        return self._nonlinear_power_x if component == 'ex' else self._nonlinear_power_y

    def _nonlinear_components(self, with_eps=False):
        """The E face sets the C5 media (nonlinear, gain) act on: E_x (hi-y faces, face_average along y) and E_y (hi-x
        faces, along x); n0^2 = the absolute face permittivity eps_x / eps_y over eps0 ('eps' None unless with_eps:
        face_permittivities allocates them)."""
        eps_x, eps_y = self.face_permittivities() if with_eps else (None, None)
        return [{'name': 'ex', 'axis': 1, 'periodic': self._periodic_y, 'widths': self._cell_dy, 'field': self.fields.ex,
                 'cb': self.cb_x, 'eps': eps_x, 'eps_scale': 1.0 / EPS0},
                {'name': 'ey', 'axis': 0, 'periodic': self._periodic_x, 'widths': self._cell_dx, 'field': self.fields.ey,
                 'cb': self.cb_y, 'eps': eps_y, 'eps_scale': 1.0 / EPS0}]

    def face_permittivities(self):
        """(eps_x, eps_y): absolute face permittivities [F/m] in the field dtype, rewritten in place by every E rebuild;
        allocated (and filled) at the first call: only the nonlinear medium reads them."""
        if self.eps_x is None:
            shape = (self.nx, self.ny)
            self.eps_x = self.xp.empty(shape, dtype=self.dtype)
            self.eps_y = self.xp.empty(shape, dtype=self.dtype)
            self._rebuild_e_coefficients()
        return self.eps_x, self.eps_y

    def _nonlinear_loss_target(self, name, box):
        """(face nonlinear power total box view, 1): the TPA / FCA power [W/m^3] is split to the medium's cells by
        q_accum_hz; None while the totals do not exist."""
        totals = self._nonlinear_totals(name)
        return None if totals is None else (totals[box], self._unit_scale_real)

    def _accumulate_e_new_half(self):
        """q_accum_hz with the final E^{n+1} (after injection, walls, PEC): ohmic + the step's face pole dissipation
        and nonlinear power per cell (real field set only: accumulation refuses Bloch k != 0)."""
        fields = self.fields
        if self._loss_box_args is None:
            self._loss_box_args = self._loss_box_launch()
        grid, block, box_ints, box_sigma_e = self._loss_box_args
        if grid is not None:
            self._launch_q_accum_hz(grid, block, box_ints, box_sigma_e, fields.ex, fields.ey)
        self.q_accum_time += float(self.dt)

    def _launch_q_accum_hz(self, grid, block, box_ints, box_sigma_e, ex, ey):
        """q_accum_hz (ohmic + pole and nonlinear power per cell) on the loss box (sigma_e: the loss-box copy of a
        parked one, else the full-grid MaterialGrid array)."""
        with_pole_power = self._pole_power_x is not None
        with_nonlinear_power = self._nonlinear_power_x is not None
        no_power, no_cell = self._no_pole_power, self._no_pole_cell
        _kernels.q_accum_hz(
            grid, block,
            (self.q_accum, ex, ey,
             self._pole_power_x if with_pole_power else no_power,
             self._pole_power_y if with_pole_power else no_power,
             self.materials.sigma_e if box_sigma_e is None else box_sigma_e,
             self._pole_cell if with_pole_power else no_cell,
             self._nonlinear_power_x if with_nonlinear_power else no_power,
             self._nonlinear_power_y if with_nonlinear_power else no_power,
             self._nonlinear_cell if with_nonlinear_power else no_cell,
             self._cell_dx_real, self._cell_dy_real,
             self._nx_i32, self._ny_i32, self._periodic_x_i32, self._periodic_y_i32,
             np.int32(with_pole_power), np.int32(with_nonlinear_power), self._dt_real, *box_ints,
             np.int32(box_sigma_e is not None)))

    def _loss_box_launch(self):
        """(grid, block, int32 (i0, j0, box_nx, box_ny), sigma_e box copy) of the cells q_accum_hz can give loss: the
        sigma_e > 0 cells and the pole / nonlinear power face boxes grown one cell along the face normal (the cell past
        a face takes a share; a periodic last face wraps: the whole axis); the copy (one upload of the box) only for a
        parked sigma_e, else None; (None, None, None, None) when there are no such cells. One host sync."""
        box = _bounding_box(self.materials.sigma_e)
        face_boxes = [*self._pole_power_boxes.items(), *self._nonlinear_power_boxes.items()]
        for component, face_box in face_boxes:
            axis = 1 if component == 'ex' else 0
            n_cells = self.ny if axis == 1 else self.nx
            periodic = self._periodic_y if axis == 1 else self._periodic_x
            cells = face_box[axis]
            grown = list(face_box)
            grown[axis] = (slice(0, n_cells) if periodic and cells.stop >= n_cells
                           else slice(cells.start, min(cells.stop + 1, n_cells)))
            box = _union_box(box, tuple(grown))
        if box is None:
            return None, None, None, None
        box_nx, box_ny = box[0].stop - box[0].start, box[1].stop - box[1].start
        grid, block = _kernels.launch(box_nx, box_ny)
        box_sigma_e = (self.xp.ascontiguousarray(self.materials.device_array('sigma_e', box))
                       if 'sigma_e' in self.materials.parked else None)
        return (grid, block, tuple(np.int32(value) for value in (box[0].start, box[1].start, box_nx, box_ny)),
                box_sigma_e)

    def _sigma_e_changed(self) -> None:
        self._loss_box_args = None   # refreshed (with a parked sigma_e's box copy) at the next accumulation

    def _component_arrays(self, component):
        """(E field, face cb, face pole power total or None, keep mask or None) of 'ex' / 'ey'."""
        if component == 'ex':
            return self.fields.ex, self.cb_x, self._pole_power_x, self._keep_x
        return self.fields.ey, self.cb_y, self._pole_power_y, self._keep_y

    # --- coefficients -------------------------------------------------------------

    def _rebuild_e_coefficients(self):
        """cb (+ a per-face ca, + eps_x / eps_y once allocated) of both E face sets from the face-averaged eps_xx /
        eps_yy / sigma_e (one fused launch; the face means read neighbour cells, so parked arrays (MaterialGrid.park)
        are uploaded whole for the launch: transient full-grid copies)."""
        materials = self.materials
        ca_x, ca_y, ca_uniform = self._ca_layout(2)
        with_eps = self.eps_x is not None
        eps_x, eps_y = (self.eps_x, self.eps_y) if with_eps else (self._no_face_eps, self._no_face_eps)
        _kernels.e_face_coefficients(
            self._k_grid, self._k_block,
            (ca_x, self.cb_x, eps_x, ca_y, self.cb_y, eps_y,
             *(materials.device_array(name) for name in ('eps_xx', 'eps_yy', 'sigma_e')),
             self._lower_share_y, self._upper_share_y, self._lower_share_x, self._upper_share_x,
             self._nx_i32, self._ny_i32, self._periodic_x_i32, self._periodic_y_i32,
             np.int32(not ca_uniform), np.int32(with_eps), self._dt_real, self._real(EPS0)))
        if self.subpixel_smoothing is not None:   # averaged eps on the interface faces, before the PEC fold
            self.subpixel_smoothing.correct_fdtd(self)
        self._fold_pec_keep()
        self._e_coefficients_dirty = False

    def _fold_pec_keep(self):
        """cb = 0 (and a per-face ca = 0) on PEC faces (on _pec_box; eps_x / eps_y stay the material values for the
        nonlinear media)."""
        pec_box = self._pec_box
        if pec_box is None:
            return
        ca_x, ca_y, ca_uniform = self._ca_coefficients
        for keep, ca, cb in ((self._keep_x, ca_x, self.cb_x), (self._keep_y, ca_y, self.cb_y)):
            for coefficient in ((cb,) if ca_uniform else (ca, cb)):
                folded = coefficient[pec_box]
                self.xp.multiply(folded, keep, out=folded)

    # --- EM-specific API ------------------------------------------------------

    def add_drude(self, drude_pole, mask=None, set_background=True, weight=None):
        """Drude pole on the run-backend bool (nx, ny) cell `mask` (None = all cells); set_background writes eps_xx = eps_yy =
        eps_inf under the mask; weight = host (E_x, E_y) float (nx, ny) face weights instead of the mask's face_average
        (conformal_poles)."""
        cell_mask = self._pole_cell_mask(mask)
        damping, drive = drude_pole.ade_coefficients(float(self.dt))
        faces = [{**region_face, 'j': self._set_buffers(region_face['weight'].shape)}
                 for region_face in self._pole_region_faces(cell_mask, weight)]
        for face in faces:
            self._attach_face_views(face)
        # power_factor = -damping: the dissipation density (-d / D_f) Jbar^2 [W/m^3] (fdtd_hz_2d_kernels)
        self.drude_poles.append({'pole': drude_pole, 'damping': self._real(damping), 'drive': self._real(drive),
                                 'power_factor': -self._real(damping), 'faces': faces})
        self._add_pole_cells(cell_mask)

        if set_background:
            for array in PERMITTIVITY_ARRAYS['hz']:
                self.materials.assign(array, cell_mask, drude_pole.eps_inf)
            self._rebuild_e_coefficients()

    def add_lorentz(self, lorentz_pole, mask=None, weight=None):
        """Lorentz pole on the run-backend bool (nx, ny) cell `mask` (None = all cells); eps_xx / eps_yy act as eps_inf;
        weight = host (E_x, E_y) face weights as add_drude."""
        cell_mask = self._pole_cell_mask(mask)
        damping, restoring, drive = lorentz_pole.ade_coefficients(float(self.dt))
        faces = [{**region_face, 'p': self._set_buffers(region_face['weight'].shape),
                  'dp': self._set_buffers(region_face['weight'].shape)}
                 for region_face in self._pole_region_faces(cell_mask, weight)]
        for face in faces:
            self._attach_face_views(face)
        real = self._real
        # power_factor = -damping / dt: the dissipation density (-d / D_f) dpbar^2 / dt [W/m^3] (fdtd_hz_2d_kernels)
        self.lorentz_poles.append({'pole': lorentz_pole, 'damping': real(damping), 'restoring': real(restoring),
                                   'drive': real(drive), 'power_factor': real(-float(real(damping)) / float(self.dt)),
                                   'faces': faces})
        self._add_pole_cells(cell_mask)

    def add_pec_mask(self, mask, keep=None):
        """Perfect electric conductor on the run-backend bool (nx, ny) cell `mask`: every E face touching it is pinned to 0;
        keep = (keep_x, keep_y) (nx, ny) face keep masks instead, 0 = PEC face (conformal PEC: only the faces wholly
        inside the metal)."""
        self._check_cell_mask(mask, 'PEC mask')
        xp = self.xp
        if keep is None:
            pec_x = face_pec(mask, 1, self._periodic_y, xp=xp)
            pec_y = face_pec(mask, 0, self._periodic_x, xp=xp)
        else:
            pec_x, pec_y = (xp.asarray(array) == 0 for array in keep)
        new_pec_box = _union_box(_bounding_box(pec_x), _bounding_box(pec_y))
        if new_pec_box is None:   # no PEC face: nothing changes
            return
        box = _union_box(self._pec_box, new_pec_box)
        keep_x, keep_y = ~pec_x[box], ~pec_y[box]   # bool on the grown PEC box (new arrays), earlier keeps folded in
        if self._keep_x is not None:
            inside, earlier = _box_overlap(box, self._pec_box)
            keep_x[inside] &= self._keep_x[earlier]
            keep_y[inside] &= self._keep_y[earlier]
        self._pec_box, self._keep_x, self._keep_y = box, keep_x, keep_y
        self._fold_pec_keep()
        for field_set in self._field_sets:
            for field, keep_face in ((field_set.fields.ex, keep_x), (field_set.fields.ey, keep_y)):
                pinned = field[box]
                xp.multiply(pinned, keep_face, out=pinned)
        face_keep = {'ex': keep_x, 'ey': keep_y}
        # Shared region weights once per region, pole state once per pole and field set.
        for region_faces in self._pole_regions:
            for region_face in region_faces:
                self._apply_pec_keep(face_keep[region_face['component']], region_face['box'], region_face['weight'])
        for drude in self.drude_poles:
            for face in drude['faces']:
                self._apply_pec_keep(face_keep[face['component']], face['box'], *face['j'])
        for lorentz in self.lorentz_poles:
            for face in lorentz['faces']:
                self._apply_pec_keep(face_keep[face['component']], face['box'], *face['p'], *face['dp'])

    def set_conformal_cells(self, cell, cell_extra):
        """Conformal PEC (physics/em/conformal_pec): each listed H_z cell (host int32 flat, off the grid edge) adds db x
        the curl of cell_extra (float32 (n, 4): weight - 1 of E_x hi / lo, E_y hi / lo) every step; empty = off."""
        if len(cell) == 0:
            self._conformal_cells = None
            return
        xp = self.xp
        self._conformal_cells = (xp.asarray(cell, dtype=np.int32),
                                 xp.ascontiguousarray(xp.asarray(cell_extra, dtype=self.dtype)),
                                 sparse_launch(len(cell)))

    def _pole_region_faces(self, cell_mask, face_weights=None):
        """Region face list of `cell_mask` (or of the host face_weights): an existing region with equal boxes and
        weights is reused (host sync: build time only), else a new one is registered and its boxes join
        _pole_power_boxes."""
        faces = self._pole_faces(cell_mask, face_weights)
        for region_faces in self._pole_regions:
            if len(region_faces) == len(faces) and all(
                    old['component'] == new['component'] and old['box'] == new['box']
                    and bool(self.xp.array_equal(old['weight'], new['weight']))
                    for old, new in zip(region_faces, faces)):
                return region_faces
        self._pole_regions.append(faces)
        for face in faces:
            self._pole_power_boxes[face['component']] = _union_box(self._pole_power_boxes.get(face['component']),
                                                                   face['box'])
        return faces

    def _pole_faces(self, cell_mask, face_weights=None):
        """{'component', 'box', 'weight': face weight on the box times the PEC keep} for 'ex' / 'ey' faces with any
        weight > 0; weights = face_average of the cell mask (0, the dual-cell share of the pole cell, or 1) in the field
        dtype, or the host face_weights (E_x, E_y) of conformal_poles."""
        cell_weight = cell_mask.astype(self.dtype) if face_weights is None else None
        faces = []
        for index, (component, axis, periodic, widths) in enumerate((('ex', 1, self._periodic_y, self._cell_dy),
                                                                     ('ey', 0, self._periodic_x, self._cell_dx))):
            if face_weights is None:
                weight = face_average(cell_weight, axis, periodic, widths, xp=self.xp)
            else:
                weight = np.asarray(face_weights[index], dtype=np.float64)
                self._check_weight_shape(weight, f'{component} pole face weight')
            box = _bounding_box(weight)
            if box is None:
                continue
            weight_box = (weight[box].copy() if face_weights is None   # copy: a view keeps the full-grid temporary
                          else self.xp.asarray(weight[box], dtype=self.dtype))
            keep = self._component_arrays(component)[3]
            if keep is not None:
                self._apply_pec_keep(keep, box, weight_box)
            faces.append({'component': component, 'box': box, 'weight': weight_box})
        return faces

    def _add_pole_cells(self, cell_mask):
        """OR the pole's cells into the union mask (allocated with the first pole), then allocate pole power totals."""
        if self._pole_cell is None:
            self._pole_cell = cell_mask.copy()
        else:
            self._pole_cell |= cell_mask
        self._loss_box_args = None   # the pole power boxes grew
        self._ensure_pole_power_totals()
