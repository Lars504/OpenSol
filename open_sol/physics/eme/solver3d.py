"""EMEPhysics3D: bidirectional eigenmode expansion of a Domain3D along z: one slice per z cell
layer, full-vector cross-section modes per section (cross_section_modes, PML modes kept), the shared EMEBase cascade and
port results, and the E phasor reconstructed at the cell centres of the whole grid."""
# The xy plane of every z layer is the cross-section: its x / y faces are the EM transverse boundaries (a 2D
# BoundaryConfig view of the BoundaryConfig3D), the z faces are the semi-infinite ports at the window planes (their bc
# and padding are not read; periodic and mirrors refused). Materials: eps_xx / eps_yy / eps_r (= eps_zz), sigma_e, mu_r,
# sigma_m of the layer, complex at omega with the Drude / Lorentz poles of their 3D boxes; PEC cells of the pec boxes
# (cross_section_modes PEC: E_z = 0 at their centres, E_x / E_y = 0 on faces between two of them). Bends: the
# cross_section_modes bend map about x = reference ('exact' model). A new wavelength starts each section's
# shift-invert from the summed physical modes of its last solve (tracks_modes; the start shell keeps H_x, H_y only).
# Factor: the 'eigen' node's factorize_host per section (host SuperLU, cuDSS LU or a MUMPS / PARDISO LU on the host;
# the transverse-H operator is not complex symmetric, so no LDL^T, and no _mixed factorization is offered: ARPACK at
# machine precision needs refined solves).
# Adjoint: eps_sensitivity = dJ/d eps_xx, eps_yy, eps_r per cell from the kept cascade. Without design regions, on every
# window layer by reciprocity (adjoint.cross_section_gradient: exact for a complete mode basis, no solve). With design
# regions (add_design_region, add_shape_region, or those of another physics: follow_design), on their z layers only and
# as the exact derivative of the truncated scheme (truncated_adjoint: one factorisation and some tens of block solves
# per design section). An extruded density or an outline is constant along y: the chip plane, layout axes (z, x).
import time
from dataclasses import replace

import numpy as np
from ...core.backend import to_host

from ...core.constants import DTYPE, EPS0, MU0
from ...core.design_density import TensorDesignRegion3D, paint_regions
from ...core.shape_map import ShapeRegion3D
from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver
from ..em.adjoint import EpsSensitivity
from ..em.boundaries import BoundaryConfig
from ..em.cross_section_modes import (CrossSectionMaterials, factor_operator, mode_point_materials,
                                      prepare_cross_section_modes, solve_cross_section_modes)
from ..em.materials import (PERMITTIVITY_ARRAY_AXES, POLE_AXES, AxisPole, check_pole, poles_along,
                            register_em_arrays)
from .adjoint import (PeriodicAdjointFields, amplitude_pairs, cross_section_gradient, objective_cotangents,
                      point_products_to_cells, section_amplitude_pairs)
from .mode_sets import (_PML_MODE_FRACTION, cross_section_fields, cross_section_mode_set, gauss_mean, gauss_positions,
                        stretched_areas)
from .renderer3d import EME_3D_COMPONENTS, EME_3D_MATERIAL_FIELDS, EMERenderer3D
from .sections import find_sections
from .solver import INPUT_POWER_FLOOR, EME_PERMITTIVITY_ARRAYS, MODE_CACHE_BYTES, EMEBase, slice_positions
from .truncated_adjoint import end_products, end_terms, transposed_amplitudes

_READ_ARRAYS_3D = ('eps_xx', 'eps_yy', 'eps_r', 'sigma_e', 'mu_r', 'sigma_m')
_REFUSED_PORT_FACES = ('periodic', 'symmetric', 'antisymmetric')
BEND_MODEL = 'exact'      # cross_section_modes bend model of the 3D bends
# smallest section tolerance once a coupling wrote an index slot: n0 + dn squared in float32 (and the last digits of an
# iterative static solve) differ by up to ~3 ulp between layers of one z-uniform index change, which would otherwise
# split a uniform guide into one mode solve per layer
INJECTED_INDEX_ROUND_OFF = 4.0 * float(np.finfo(np.float32).eps)
DESIGN_PLANE = (2, 0)     # grid axes (z, x) of an extruded design: one density per column along y
FIELD_BLOCK_SLICES = 64   # z rows reconstructed per host block (n x 3 x nx ny complex128; lossy: 3 Gauss rows per layer)


def cross_section_boundary(config):
    """2D BoundaryConfig of the x / y faces and the CPML settings of a BoundaryConfig3D (the cross-section of every z
    layer)."""
    boundary = BoundaryConfig(config.x_lo, config.x_hi, config.y_lo, config.y_hi)
    boundary.cpml_npml = int(config.cpml_npml)
    boundary.cpml_order = int(config.cpml_order)
    boundary.cpml_sigma_factor = float(config.cpml_sigma_factor)
    boundary.cpml_kappa_max = float(config.cpml_kappa_max)
    boundary.cpml_alpha_max = float(config.cpml_alpha_max)
    boundary._validate()
    return boundary


def _check_box_mask(window, mask, what, xp):
    """window as 3 slices with integer starts; ValueError unless mask is an xp (run backend) bool array of the box
    shape."""
    window = tuple(slice(cells.start or 0, cells.stop) for cells in window)
    if (not isinstance(mask, xp.ndarray) or tuple(mask.shape) != tuple(cells.stop - cells.start for cells in window)
            or mask.dtype != np.bool_):
        raise ValueError(f'{what} mask {type(mask).__name__} shape {tuple(getattr(mask, "shape", ()))} / dtype '
                         f'{getattr(mask, "dtype", "")} does not match its box {window} ({xp.__name__} bool)')
    return window


class EMEPhysics3D(EMEBase):
    """3D eigenmode expansion at omega along z: n_modes cross-section modes per section near (k0 n_eff_guess)^2, the
    S-matrix cascade and the excitation's E over the grid; ports = the z_lo / z_hi window planes."""

    tracks_modes = True
    rendered_materials = tuple(EME_3D_MATERIAL_FIELDS)
    _index_injected = False   # a coupling wrote a permittivity slot (INJECTED_INDEX_ROUND_OFF)

    def __init__(self, domain, boundary_config=None, wavelength=1.55e-6, n_modes=20, n_eff_guess=None,
                 section_tolerance=0.0, eigen_solver=None):
        if getattr(domain, 'dimensions', 2) != 3:
            raise ValueError('EMEPhysics3D needs a Domain3D (size_z set)')
        if int(n_modes) != n_modes or int(n_modes) < 1:
            raise ValueError(f'EMEPhysics3D n_modes must be an integer >= 1, got {n_modes!r}')
        super().__init__(domain, wavelength, n_modes, section_tolerance, _READ_ARRAYS_3D, 'EMEPhysics3D')
        config = domain.boundary_config if boundary_config is None else boundary_config
        if config.npml_sides != domain.npml_sides:
            raise ValueError(f'EMEPhysics3D: boundary padding {config.npml_sides} does not match the domain padding '
                             f'{domain.npml_sides}')
        for side in ('lo', 'hi'):
            if getattr(config, f'z_{side}') in _REFUSED_PORT_FACES:
                raise ValueError(f'EMEPhysics3D: the z_{side} face is a semi-infinite port; '
                                 f'{getattr(config, f"z_{side}")} is not supported there')
        if config.has_bloch_phase:   # the 2D cross-section view carries no k (as EMEPhysics' check_zero_bloch)
            raise NotImplementedError(f'EMEPhysics3D: Bloch k != 0 is not supported (bloch_k = {config.bloch_k}); use '
                                      'k = 0 (periodic)')
        self.boundary_config = config
        self.cross_section_config = cross_section_boundary(config)
        self.polarization = 'modes'
        self.propagation_axis = 'z'
        self.n_eff_guess = None if n_eff_guess is None else float(n_eff_guess)
        self._owns_eigen_solver = eigen_solver is None
        self.eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
        self.pec_regions = []               # (3D cell box, run-backend bool mask) of the PEC boxes
        self.design_regions = []            # core.design_density.TensorDesignRegion3D / core.shape_map.ShapeRegion3D
        self._followed_regions = ()         # design regions of other physics on the same mesh (follow_design)
        self._design_gradient = None        # {sections, block_solves, seconds, correction} of the last exact gradient
        grid = domain.grid
        # the kernel (float32 grid) widths of the cross-section operator, as em_modes / the em3d mode ports
        self._cell_widths = tuple(np.asarray(axis_widths, dtype=np.float64) for axis_widths in (grid.dx_arr,
                                                                                                 grid.dy_arr))
        self._dz_cells = np.asarray(domain.cell_widths()[2], dtype=np.float64)   # section lengths, as the 2D EME
        self._positions = slice_positions(self._dz_cells, domain.physical_window()[2])
        self._pml_dx = max(float(max(axis_widths[0], axis_widths[-1])) for axis_widths in self._cell_widths)
        self._periodic = (bool(self.cross_section_config.periodic_x), bool(self.cross_section_config.periodic_y))
        self._area_stretch = (None, None)   # (omega, stretched_areas) of the last solve
        self.host_factor_bytes = None       # largest host factor (SuperLU, MUMPS / PARDISO) of the last solve
        # cross-section factorisation / ARPACK host wall time and the largest cuDSS factor (cudss eigen node; 0 else)
        self._counters.update({'operator_applications': 0, 'mode_factor_seconds': 0.0, 'mode_eigen_seconds': 0.0,
                               'max_factor_device_bytes': 0, 'gradient_sections': 0, 'gradient_block_solves': 0,
                               'gradient_seconds': 0.0})
        register_em_arrays(domain.materials, 'modes')
        shape = (grid.nx, grid.ny, grid.nz)
        # complex64 full-grid E at the cell centres of the last solve (zeros before) on the HOST on either backend: it
        # is written on the host (_reconstruct) and read only by the renderer (one window or plane per read, uploaded
        # as float32) and solution_state, so the device keeps no 24 B per cell for it (a large 3D EME grid holds far
        # more cells than its 2D section solves need). float32 q_abs [W/m^3] stays on domain.xp: state() feeds it to
        # the loss couplings
        self.field_arrays = {name: np.zeros(shape, dtype=np.complex64) for name in EME_3D_COMPONENTS}
        self.q_abs = domain.xp.zeros(shape, dtype=DTYPE)

    def state(self) -> dict:
        """The permittivity arrays, sigma_e, q_abs [W/m^3] and 'q_accum': None (loss-protocol key, never a field)."""
        materials = self.domain.materials
        state = {name: getattr(materials, name) for name in EME_PERMITTIVITY_ARRAYS}
        state['sigma_e'] = materials.sigma_e
        state['q_abs'] = self.q_abs
        state['q_accum'] = None
        return state

    def renderer(self):
        return EMERenderer3D(self)

    def work_counters(self):
        counters = dict(self._counters)
        if self._owns_eigen_solver:
            counters.update(self.eigen_solver.work_counters())
        return counters

    def add_dispersive(self, pole, window, mask):
        """Record a Drude / Lorentz pole on a run-backend bool mask cropped to the 3D cell box `window` (3 slices)."""
        check_pole(pole)
        self.dispersive_regions.append((pole, _check_box_mask(window, mask, 'pole', self.domain.xp), mask))
        self._dirty = True

    def add_pec(self, window, mask):
        """Perfect electric conductor cells on a run-backend bool mask cropped to the 3D cell box `window` (3
        slices)."""
        self.pec_regions.append((_check_box_mask(window, mask, 'PEC', self.domain.xp), mask))
        self._dirty = True

    def solve_summary(self):
        """EMEBase's line, with the exact design gradient of the last solve when it was taken."""
        text, gradient = super().solve_summary(), self._design_gradient
        if text is None or gradient is None:
            return text
        return (f"{text}; design gradient of {gradient['sections']} sections: {gradient['block_solves']} block solves, "
                f"{gradient['seconds']:.3g} s, {100.0 * gradient['correction']:.2g} % of it from the truncated mode "
                'sets at the section ends (small: enough modes)')

    # --- design regions (optimization study) ---

    def add_design_region(self, parts, eps_min, eps_max, initial_density=0.5, filter_radius=0.0, projection_beta=0.0,
                          projection_eta=0.5, extruded=False):
        """Density design region on the window cells of parts [(window slices, bool mask cropped to them)]: eps =
        eps_min + rho_bar (eps_max - eps_min) in every permittivity array (isotropic); extruded: one density per column
        along y (DESIGN_PLANE). ValueError on the port layers, on cells of another region, a pole or PEC."""
        return self._add_region(TensorDesignRegion3D(
            self.domain, parts, EME_PERMITTIVITY_ARRAYS, eps_min, eps_max, initial_density, filter_radius,
            projection_beta, projection_eta, objective_unit=self.objective_unit, extruded=extruded, plane=DESIGN_PLANE))

    def add_shape_region(self, parts, outline, eps_min, eps_max):
        """Design region as add_design_region whose variables are the parameters of a core.shape_map.ShapeOutline with
        columns (z, x): every cell of a column along y gets eps_min + s (eps_max - eps_min), s = its area share."""
        return self._add_region(ShapeRegion3D(self.domain, parts, EME_PERMITTIVITY_ARRAYS, outline, eps_min, eps_max,
                                              objective_unit=self.objective_unit, plane=DESIGN_PLANE))

    def _add_region(self, region):
        """Check, keep and write a new design region."""
        self._check_design_layers(region)
        if any(region.overlaps(other) for other in self.design_regions):
            raise ValueError('design regions of one physics must not share cells')
        for index, (window, mask) in enumerate(self._boxes()):
            cells = [slice(max(mine.start, other.start), min(mine.stop, other.stop))
                     for mine, other in zip(region.box, window)]
            if any(part.stop <= part.start for part in cells):
                continue
            own, other = (part_mask[tuple(slice(part.start - origin.start, part.stop - origin.start)
                                          for part, origin in zip(cells, box))]
                          for part_mask, box in ((region.box_mask, region.box), (mask, window)))
            if bool((own & other).any()):
                what = 'a dispersive material' if index < len(self.dispersive_regions) else 'a perfect conductor'
                raise ValueError(f'a design region covers {what}, which would stay in its cells whatever the design: '
                                 'draw the region on another material')
        self.design_regions.append(region)
        region.write()
        self.materials_changed(EME_PERMITTIVITY_ARRAYS)
        return region

    def _check_design_layers(self, region):
        window, along = self.domain.physical_window()[2], region.box[2]
        if along.start <= window.start or along.stop >= window.stop:
            raise ValueError('em_eme_3d: a design region touches the first or last cell layer along z (the port '
                             'sections, held fixed by the adjoint): keep it inside the window')

    def follow_design(self, regions):
        """Take dJ/d eps on the layers of these design regions of other physics too (they write this physics' material
        arrays); the next step re-solves."""
        for region in regions:
            self._check_design_layers(region)
        self._followed_regions = tuple(regions)
        self._sensitivity, self._dirty = None, True

    def design_density(self):
        """float32 (nx, ny, nz) projected density rho_bar of every design region, 0 elsewhere (fresh array)."""
        return paint_regions(self.design_regions, self.q_abs.shape, self.domain.xp)

    def _design_layers(self):
        """(nz,) bool: the z layers of every design region written or followed; None without one."""
        regions = (*self.design_regions, *self._followed_regions)
        if not regions:
            return None
        layers = np.zeros(self._dz_cells.size, dtype=bool)
        for region in regions:
            layers[region.box[2]] = True
        return layers

    def _adjoint_reads_interfaces(self):
        return bool(self._objectives()) and self._design_layers() is not None

    # --- solve ---

    def _boxes(self):
        """(3D box, run-backend bool mask) of every pole region, then every PEC region."""
        return [(window, mask) for _pole, window, mask in self.dispersive_regions] + list(self.pec_regions)

    @staticmethod
    def _box_layer(window, mask, layer):
        """(xy slices, run-backend bool (sx, sy) mask) of a 3D box at z layer `layer`, None when the box misses it."""
        if not window[2].start <= layer < window[2].stop:
            return None
        return window[:2], mask[:, :, layer - window[2].start]

    def _layer_rows(self, layer):
        """Host float64 (n_rows, nx ny) material rows of z layer `layer`: the read arrays, one row per pole and PEC box
        (one float32 device-to-host transfer, widened on the host: exact), then one bend label row per bend."""
        materials = self.domain.materials
        xp = self.domain.xp
        rows = [getattr(materials, name)[:, :, layer] for name in self._read_arrays]
        for window, mask in self._boxes():
            region = xp.zeros(rows[0].shape, dtype=DTYPE)   # 0 / 1: exact in float32
            cut = self._box_layer(window, mask, layer)
            if cut is not None:
                region[cut[0]] = cut[1]
            rows.append(region)
        host = to_host(xp.stack(rows)).astype(np.float64).reshape(len(rows), -1)
        labels = self._bend_labels(self._positions[layer:layer + 1])
        return np.vstack([host] + [np.full((1, host.shape[1]), value) for value in labels[:, 0]])

    def inject_source(self, name, array):
        super().inject_source(name, array)
        self._index_injected = True

    def _find_sections(self):
        window = self.domain.physical_window()
        materials = self.domain.materials
        xp = self.domain.xp
        scales = []
        for name in self._read_arrays:   # max |value| by two reductions: no window-sized temporary
            values = getattr(materials, name)[window]
            scales.append(max(float(xp.max(values)), -float(xp.min(values))))
        scales += [1.0] * (len(self._boxes()) + len(self.bends))
        tolerance = max(self.section_tolerance, INJECTED_INDEX_ROUND_OFF if self._index_injected else 0.0)
        return find_sections(self._layer_rows, self._dz_cells, window[2], scales, tolerance)

    def _layer_pec(self, layer):
        """Host bool (nx, ny) PEC cells of z layer `layer`."""
        pec = np.zeros((self._cell_widths[0].size, self._cell_widths[1].size), dtype=bool)
        for window, mask in self.pec_regions:
            cut = self._box_layer(window, mask, layer)
            if cut is not None:
                pec[cut[0]] |= to_host(cut[1])
        return pec

    def _layer_poles(self, layer, omega, axis):
        """[(chi(omega), xy slices, host bool mask)] of the pole regions crossing z layer `layer` whose pole acts on E
        along `axis`."""
        poles = []
        for pole, window, mask in poles_along(self.dispersive_regions, axis):
            cut = self._box_layer(window, mask, layer)
            if cut is not None:
                poles.append((complex(pole.susceptibility(float(omega))), cut[0], to_host(cut[1])))
        return poles

    def _host_layer(self, name, layer):
        return to_host(getattr(self.domain.materials, name)[:, :, layer]).astype(np.float64)

    def _layer_materials(self, layer, omega):
        """CrossSectionMaterials of z layer `layer` at omega: eps_xx / eps_yy / eps_zz - j sigma_e / (omega eps0) plus
        the pole chi(omega) on their masks, mu_r - j sigma_m / (omega mu0), the PEC cells."""
        omega = float(omega)
        loss = self._host_layer('sigma_e', layer) / (omega * EPS0)
        by_axis = any(isinstance(region[0], AxisPole) for region in self.dispersive_regions)
        poles = None if by_axis else self._layer_poles(layer, omega, 'z')   # the same for every component
        permittivities = {}
        for name in ('eps_xx', 'eps_yy', 'eps_r'):
            permittivity = self._host_layer(name, layer).astype(np.complex128) - 1j * loss
            for chi, cells, mask in (self._layer_poles(layer, omega, PERMITTIVITY_ARRAY_AXES[name]) if by_axis
                                     else poles):
                permittivity[cells] += chi * mask
            permittivities[name] = permittivity
        mu = self._host_layer('mu_r', layer).astype(np.complex128) - 1j * self._host_layer('sigma_m', layer) / (
            omega * MU0)
        return CrossSectionMaterials(eps_xx=permittivities['eps_xx'], eps_yy=permittivities['eps_yy'],
                                     eps_zz=permittivities['eps_r'], mu=mu, pec=self._layer_pec(layer))

    def _layer_loss(self, layer, omega):
        """Host float64 (c, nx * ny) -Im eps_c(omega) of z layer `layer` (sigma_e and poles; 0 on PEC cells): one row
        for every component of E, or with an AxisPole the three of x, y, z."""
        by_axis = any(isinstance(region[0], AxisPole) for region in self.dispersive_regions)
        rows = []
        for axis in POLE_AXES if by_axis else ('z',):
            loss = self._host_layer('sigma_e', layer) / (float(omega) * EPS0)
            for chi, cells, mask in self._layer_poles(layer, omega, axis):
                loss[cells] -= chi.imag * mask
            loss[self._layer_pec(layer)] = 0.0
            rows.append(loss.ravel())
        return np.stack(rows)

    def _stretched_areas(self, omega):
        if self._area_stretch[0] != omega:
            self._area_stretch = (omega, stretched_areas(self._cell_widths, self.cross_section_config, self._pml_dx,
                                                         omega))
        return self._area_stretch[1]

    def _entry_bytes(self, entry):
        start = entry[0]
        return entry[-1].nbytes + (0 if start is None else start.hx.nbytes + start.hy.nbytes)

    def _bend_map(self, section):
        """cross_section_modes bend tuple of a bent section, None when straight."""
        bend = self._bend_index(self._positions[section.first_slice])
        if bend is None:
            return None
        _, _, radius, reference = self.bends[bend]
        return radius, reference, self.domain.cell_edges()[0], BEND_MODEL

    def _solve_section(self, section, omega, previous_entry):
        """(start shell or None, ModeSet) of the cross-section of the section's first z layer; previous_entry's shell
        (the summed physical H_x, H_y of the last wavelength) starts the shift-invert."""
        solve = solve_cross_section_modes(self._cell_widths, self.cross_section_config, self._pml_dx,
                                          self._layer_materials(section.first_slice, omega), omega, self.n_modes,
                                          n_eff_guess=self.n_eff_guess, bend=self._bend_map(section),
                                          start_vector=None if previous_entry is None else previous_entry[0],
                                          eigen_solver=self.eigen_solver, drop_pml_modes=False)
        info = solve.info
        self._counters['operator_applications'] += int(info['operator_applications'])
        self._counters['mode_factor_seconds'] += float(info['factor_seconds'])
        self._counters['mode_eigen_seconds'] += float(info['eigen_seconds'])
        self._counters['max_factor_device_bytes'] = max(self._counters['max_factor_device_bytes'],
                                                        int(getattr(self.eigen_solver, 'device_bytes', 0) or 0))
        self.host_factor_bytes = max(self.host_factor_bytes or 0, int(info['factor_host_bytes']))
        for warning in info['warnings']:
            text = f'EME section at z cell {section.first_slice}: {warning}'
            if text not in self.runtime_warnings:
                self.runtime_warnings.append(text)
        if not solve.modes:
            raise ValueError(f'EME section at z cell {section.first_slice}: the cross-section solve found no mode '
                             f'(set n_eff_guess near the wanted modes)')
        physical = [mode for mode in solve.modes if mode.pml_fraction <= _PML_MODE_FRACTION]
        shell = None
        if physical:   # start vector of the next wavelength: the sum of the physical modes' H_x, H_y
            shell = replace(physical[0], hx=sum(mode.hx for mode in physical), hy=sum(mode.hy for mode in physical),
                            ex=None, ey=None, ez=None, hz=None)
        return shell, cross_section_mode_set(solve.modes, self._stretched_areas(omega), self._periodic)

    def _reconstruct(self, cascade, omega, previous_cache, cache, counts):
        """E of the excitation at the cell centres of every window z layer into the complex64 field arrays; on lossy
        sections q_abs from the 3-point Gauss z mean of |E|^2 in each cell (Gauss centre = the stored E)."""
        face = self.excitation[0]
        incident, _ = self.input_amplitude()
        nx, ny = self._cell_widths[0].size, self._cell_widths[1].size
        xp = self.domain.xp
        for array in (*self.field_arrays.values(), self.q_abs):
            array.fill(0)
        self._design_gradient = None   # not taken for this solve yet
        for index, section in enumerate(self.sections):
            modes = self._section_modes(section, omega, previous_cache, cache, counts, for_field=True)[-1]
            forward, backward = cascade.section_amplitudes(index, face, incident)
            widths = self._dz_cells[section.first_slice:section.first_slice + section.n_slices]
            offsets = np.concatenate(([0.0], np.cumsum(widths)))
            loss = self._layer_loss(section.first_slice, omega)
            lossy = bool(np.any(loss != 0.0))
            block_size = FIELD_BLOCK_SLICES // 3 if lossy else FIELD_BLOCK_SLICES
            for block in range(0, section.n_slices, block_size):
                stop = min(block + block_size, section.n_slices)
                n_block = stop - block
                positions, _ = gauss_positions(widths[block:stop])
                if not lossy:
                    positions = positions[n_block:2 * n_block]
                fields = cross_section_fields(modes, forward, backward, offsets[block] + positions, section.length)
                centre = fields[n_block:2 * n_block] if lossy else fields
                layers = slice(section.first_slice + block, section.first_slice + stop)
                for component, name in enumerate(EME_3D_COMPONENTS):   # host arrays: cast on assignment
                    self.field_arrays[name][:, :, layers] = centre[:, component, :].reshape(n_block, nx, ny).transpose(
                        1, 2, 0)
                if lossy:
                    squared = np.abs(fields) ** 2
                    if len(loss) == 1:
                        power = (0.5 * float(omega) * EPS0) * loss * gauss_mean(np.sum(squared, axis=1))
                    else:
                        power = (0.5 * float(omega) * EPS0) * sum(
                            row * gauss_mean(squared[:, component, :]) for component, row in enumerate(loss))
                    self.q_abs[:, :, layers] = xp.asarray(np.ascontiguousarray(
                        power.reshape(n_block, nx, ny).transpose(1, 2, 0), dtype=np.float32))

    # --- adjoint sensitivity (adjoint.cross_section_gradient, truncated_adjoint) ---

    def _cascade_sensitivity(self, objectives):
        """EpsSensitivity (host float64 dJ/d eps_xx, eps_yy, eps_r per cell; density = their sum per cell volume
        [1/m^3], host float32) of the last solve by the cascade adjoint: on every window z layer (a periodic cell sums
        its periods), with design regions the exact derivative on their z layers and 0 elsewhere."""
        omega = self.solved_omega
        face, number, _ = self.excitation
        _, unit_power = self.input_amplitude()
        if unit_power is None or unit_power <= INPUT_POWER_FLOOR:
            raise ValueError(f'em_eme_3d adjoint sensitivity: input mode {number} of the {face} port is missing or '
                             'carries no power')
        total, cotangents = objective_cotangents(objectives, face, self.port_blocks(), number - 1, unit_power)
        host = {name: np.zeros(self.q_abs.shape) for name in EME_PERMITTIVITY_ARRAYS}
        design_layers = self._design_layers()
        self._design_gradient = None
        if cotangents and design_layers is not None:
            self._add_design_gradients(host, omega, face, number, cotangents, design_layers)
        elif cotangents:
            self._add_section_gradients(host, omega, face, number, cotangents)
        density = host['eps_xx'] + host['eps_yy']
        density += host['eps_r']
        for axis, widths in enumerate(self.domain.cell_widths()):
            shape = [1, 1, 1]
            shape[axis] = -1
            density /= widths.reshape(shape)
        # host numpy on either backend, the float64 cell gradients and the float32 density (design regions gather and
        # scripts read the gradients on the host, the renderer uploads the read window / plane of the density): 28 B
        # per cell off the device, which the eps_sensitivity cache would else hold through the next solve's
        # cross-section peak
        return EpsSensitivity(total, float(omega), host, density.astype(DTYPE))

    def _add_section_gradients(self, host, omega, face, number, cotangents):
        """Add dJ/d eps of every section's z layers into the host (nx, ny, nz) arrays (FIELD_BLOCK_SLICES layers per
        block; uncached sections re-solved, counted as mode_resolves)."""
        incident = np.zeros(self.port_modes[face].n_modes, dtype=np.complex128)
        incident[number - 1] = 1.0
        periodic = None
        if self.periodic_adjoint is not None:
            block, n_periods, cell, exit_interface = self.periodic_adjoint
            periodic = PeriodicAdjointFields(self.cascade, block, cell, exit_interface, n_periods, face, incident,
                                             cotangents)
        area_stretch = self._stretched_areas(omega)
        counts = {'cache_hits': 0, 'mode_resolves': 0, 'tracked_solves': 0, 'cache_bytes': MODE_CACHE_BYTES}
        for index, section in enumerate(self.sections):
            modes = self._section_modes(section, omega, self._mode_cache, {}, counts, for_field=True)[-1]
            points = mode_point_materials(self._cell_widths, self.cross_section_config, self._pml_dx,
                                          self._layer_materials(section.first_slice, omega), self._bend_map(section),
                                          omega=omega)
            widths = self._dz_cells[section.first_slice:section.first_slice + section.n_slices]
            offsets = np.concatenate(([0.0], np.cumsum(widths)))
            pairs = section_amplitude_pairs(self.cascade, index, modes.n_modes, face, incident, cotangents, periodic)
            for first in range(0, section.n_slices, FIELD_BLOCK_SLICES):
                stop = min(first + FIELD_BLOCK_SLICES, section.n_slices)
                rows = cross_section_gradient(self.cascade, index, modes, points, area_stretch, widths[first:stop],
                                              section.length, omega, face, incident, cotangents, periodic,
                                              offsets[first], pairs=pairs)
                layers = slice(section.first_slice + first, section.first_slice + stop)
                for name, values in rows.items():
                    host[name][:, :, layers] += values.transpose(1, 2, 0)
        self._counters['mode_resolves'] += counts['mode_resolves']

    def _add_design_gradients(self, host, omega, face, number, cotangents, design_layers):
        """Add the exact dJ/d eps of the truncated scheme (truncated_adjoint) on the design layers into the host (nx,
        ny, nz) arrays: the reciprocity integrals of the transposed amplitudes, and at a section end in the design the
        terms of its interface."""
        if self.periodic_adjoint is not None:
            raise ValueError('em_eme_3d: no exact design gradient through an eme_periodic block of n_periods > 1; draw '
                             'the periods (equal cross-sections are solved once)')
        if self.sweep_data is None:
            raise RuntimeError('em_eme_3d design gradient: the last solve kept no interfaces; solve again')
        started = time.perf_counter()
        incident = np.zeros(self.port_modes[face].n_modes, dtype=np.complex128)
        incident[number - 1] = 1.0
        cascade, interfaces = self.cascade, self.sweep_data[1]
        transposed = transposed_amplitudes(cascade, interfaces, cotangents)
        area_stretch = self._stretched_areas(omega)
        counts = {'cache_hits': 0, 'mode_resolves': 0, 'tracked_solves': 0, 'cache_bytes': MODE_CACHE_BYTES}
        held = {}   # section index -> ModeSet of the present section and its neighbours

        def modes_of(index):
            if index not in held:
                held[index] = self._section_modes(self.sections[index], omega, self._mode_cache, {}, counts,
                                                  for_field=True)[-1]
            return held[index]

        def end_of(index, other):
            """EndTerms of the end of section `index` at its neighbour `other` = index -+ 1: the amplitudes that reach
            the interface from both sides."""
            above = other > index
            link = interfaces[min(index, other)]
            fields = [(cascade.section_amplitudes(section, face, incident), transposed[section])
                      for section in (index, other)]
            reflection, transmission = (link.s11, link.s21) if above else (link.s22, link.s12)
            own, neighbour = (0, 1) if above else (1, 0)   # forward (0) / backward (1) amplitudes
            return end_terms(modes_of(index), modes_of(other), reflection, transmission,
                             *(cascade.phases[index] * pair[own] for pair in fields[0]),
                             *(cascade.phases[other] * pair[neighbour] for pair in fields[1]))

        def add(rows, layers, wanted):
            total = 0.0
            for name, values in rows.items():
                values[~wanted] = 0.0
                host[name][:, :, layers] += values.transpose(1, 2, 0)
                total += float(np.sum(np.abs(values)))
            return total

        n_sections = n_solves = 0
        correction = 0.0
        for index, section in enumerate(self.sections):
            layers = np.arange(section.first_slice, section.first_slice + section.n_slices)
            if not design_layers[layers].any():
                continue
            n_sections += 1
            for passed in [other for other in held if other < index - 1]:
                del held[passed]
            modes = modes_of(index)
            materials, bend = self._layer_materials(section.first_slice, omega), self._bend_map(section)
            points = mode_point_materials(self._cell_widths, self.cross_section_config, self._pml_dx, materials, bend,
                                          omega=omega)
            widths = self._dz_cells[layers]
            offsets = np.concatenate(([0.0], np.cumsum(widths)))
            pairs = amplitude_pairs([(*cascade.section_amplitudes(index, face, incident), *transposed[index])])
            for first in range(0, section.n_slices, FIELD_BLOCK_SLICES):
                block = slice(first, min(first + FIELD_BLOCK_SLICES, section.n_slices))
                if design_layers[layers[block]].any():
                    add(cross_section_gradient(cascade, index, modes, points, area_stretch, widths[block],
                                               section.length, omega, face, incident, cotangents,
                                               start_offset=offsets[first], pairs=pairs),
                        layers[block], design_layers[layers[block]])
            ends = {}   # z layer -> EndTerms of the section ends it holds
            if index > 0 and design_layers[layers[0]]:
                ends.setdefault(int(layers[0]), []).append(end_of(index, index - 1))
            if index < len(self.sections) - 1 and design_layers[layers[-1]]:
                ends.setdefault(int(layers[-1]), []).append(end_of(index, index + 1))
            if not ends:
                continue
            problem = prepare_cross_section_modes(self._cell_widths, self.cross_section_config, self._pml_dx, materials,
                                                  omega, n_eff_guess=self.n_eff_guess, bend=bend)
            operator, real_operator = factor_operator(problem)   # a faint loss moves the gradient by its tangent
            factor = self.eigen_solver.factorize_host(operator, real=real_operator)
            self.host_factor_bytes = max(self.host_factor_bytes or 0, int(factor.host_bytes or 0))
            products, solves = end_products(modes, problem, factor, list(ends.values()))
            del factor, problem   # before the next section's
            n_solves += solves
            rows = point_products_to_cells(np.stack([transverse for transverse, _ in products]),
                                           np.stack([longitudinal for _, longitudinal in products]), points,
                                           area_stretch, omega)
            correction += add(rows, np.array(list(ends)), np.ones(len(ends), dtype=bool))
        total = sum(float(np.sum(np.abs(values[:, :, design_layers]))) for values in host.values())
        seconds = time.perf_counter() - started
        self._design_gradient = {'sections': n_sections, 'block_solves': n_solves, 'seconds': seconds,
                                 'correction': correction / total if total > 0.0 else 0.0}
        self._counters['mode_resolves'] += counts['mode_resolves']
        self._counters['gradient_sections'] += n_sections
        self._counters['gradient_block_solves'] += n_solves
        self._counters['gradient_seconds'] += seconds
