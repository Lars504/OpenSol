"""Phasor sources of the FDFD physics: add_to_rhs(rhs, physics, system) adds one feature's current at system.omega to
the complex128 (nx, ny) right-hand side of the run backend; glyph attributes as the FDTD sources (the Visualizer draws
them)."""
# Signs (derivation in harmonic.py): an FDTD current J_F / M_F is minus the textbook impressed current, so the FDFD
# keeps the FDTD amplitude meanings with Ampere j omega eps0 eps E = curl H + J_F, Faraday -j omega mu0 mu H = curl E
# - M_F:
#   ez rhs += -j omega mu0 J_F at the cells; hz rhs += dx_e (J_yF / eps_yface) - dy_e (J_xF / eps_xface)
#   (harmonic.face_current_rhs) - j omega eps0 M_F.
# H_z face sources also expose face_currents(physics, system) -> (J_x on hi-y, J_y on hi-x faces), which
# FDFDPhysics.face_fields adds to the curl (on a sheet face the curl alone is ~2/(k w_perp) times the field).
# A phasor P e^{j phase} is the real signal Re(P e^{j (omega t + phase)}): phase 0 = cos carrier (the FDTD sin carrier
# is phase -90). Total-field / scattered-field sources (PlaneWavePhasor, FocusedBeamPhasor, the mode source phasor) add
# only to the rhs, through system.operator; they have no face currents, so monitors must stay off their interface.
import cmath
import math

import numpy as np
from ...core.backend import array_module_of, to_host

from ...core.constants import C0, EPS0, ETA0, MU0
from ...core.mesh import has_uniform_spacing
from ...core.model_check import STRICT, model_check_of
from .focused_beam import (FOCUS_TOLERANCE, NORMAL_RANGE, beam_rows, discrete_waves, interface_power, line_medium)
from .harmonic import face_current_rhs
from .operators import axis_difference_weights, csr_row_entries, operator_reach_rows
from .yee_grid import cpml_grading_cell_size, grid_cell_widths, sheet_launch_factor


def _on_backend(cached, host_value, xp):
    """`cached` when it already lives on xp's backend, else xp.asarray(host_value) (one transfer per source, at its
    first solve: sources are built before they know the run backend)."""
    if cached is not None and array_module_of(cached) is xp:
        return cached
    return xp.asarray(host_value)


def phase_factor(phase, label):
    """e^{j phase} of a finite phase [deg]; ValueError naming `label` otherwise."""
    phase = float(phase)
    if not math.isfinite(phase):
        raise ValueError(f"{label} phase must be a finite angle [deg], got {phase!r}")
    return cmath.exp(1j * math.radians(phase))


def _require_polarization(system, polarization, label):
    """ValueError when a source of one polarisation is solved in a system of the other."""
    if system.polarization != polarization:
        raise ValueError(f"{label} is an {polarization!r} source, but the system is {system.polarization!r}")


def one_sided_tfsf_rhs(rhs, system, normal_axis, line_cell, upstream_cell, along, line_values, upstream_values,
                       reach=None):
    """Add the one-sided TFSF right-hand side of a line (the one writer of ModeSourcePhasor and FocusedBeamPhasor; 2D
    twin of bor_ports.slice_tfsf_rhs) to the complex128 (nx, ny) rhs of the run backend: incident values u_inc
    (complex128 of that backend, one per cell of `along`) on the cells `along` (slice) of the line row line_cell (the
    first total-field row) and of its upstream neighbour upstream_cell, rows across normal_axis (0: rhs[c, :], 1:
    rhs[:, c]); b = (1 - Q) A (Q u_inc) - Q A ((1 - Q) u_inc) = A (Q u_inc) - Q (A u_inc), Q = the total-field side,
    summed from the stored entries of system.operator on the rows the two lines reach (line-sized: no full-grid u_inc
    or operator products). Returns the reach (key, xp int64 rows) to pass as `reach` at the caller's next call (reused
    while grid, periodicity, line and backend are unchanged); ValueError for fewer than 4 rows along a periodic normal
    axis."""
    # The operator couples adjacent rows only (operators.operator_reach_rows: 5 points; 9 with eps_xy / gyration_z,
    # which also reach one cell beyond the span ends), so the reach holds the rows c' - 1, c', c and the downstream
    # row c'' = 2 c - c' (wrapped on a periodic normal axis, where Q is the half period downstream of c: it holds c
    # and c'' but neither upstream row only with >= 4 rows). Q u_inc = u_c (the line row is the incident row inside
    # Q), so a scattered-field row (c' - 1, c') sums its entries on u_c and a total-field row (c, c'') minus those on
    # u_c': b[c'] = A[c', c] u_c, b[c] = -A[c, c'] u_c', and nothing on c' - 1 and c'' (no entry two rows away).
    xp = array_module_of(rhs)
    nx, ny = (int(size) for size in rhs.shape)
    periodic = (bool(system.periodic_x), bool(system.periodic_y))
    line_cell, upstream_cell = int(line_cell), int(upstream_cell)
    start, stop = int(along.start), int(along.stop)
    n_normal = (nx, ny)[normal_axis]
    downstream_cell = 2 * line_cell - upstream_cell
    if periodic[normal_axis]:
        if n_normal < 4:
            raise ValueError(f'one-sided TFSF line: needs at least 4 cells along its periodic normal axis, got '
                             f'{n_normal}')
        downstream_cell %= n_normal
    key = (nx, ny, periodic, normal_axis, line_cell, upstream_cell, start, stop, xp)
    if reach is None or reach[0] != key:
        along_cells = np.arange(start, stop)
        if normal_axis == 0:   # flat i * ny + j of the line and upstream cells
            cells = [cell * ny + along_cells for cell in (line_cell, upstream_cell)]
        else:
            cells = [along_cells * ny + cell for cell in (line_cell, upstream_cell)]
        reach = (key, xp.asarray(operator_reach_rows(np.concatenate(cells), (nx, ny), periodic)))
    rows = reach[1]
    columns, values = csr_row_entries(system.operator, rows)
    column_x, column_y = xp.divmod(columns, ny)
    normal, along_index = (column_x, column_y) if normal_axis == 0 else (column_y, column_x)
    del columns, column_x, column_y
    on_span = (along_index >= start) & (along_index < stop)
    offset = xp.clip(along_index - start, 0, stop - start - 1)
    del along_index
    row_x, row_y = xp.divmod(rows, ny)
    row_normal = row_x if normal_axis == 0 else row_y
    row_inside = ((row_normal == line_cell) | (row_normal == downstream_cell))[:, None]
    line_part = xp.where(on_span & (normal == line_cell), line_values[offset], 0)
    upstream_part = xp.where(on_span & (normal == upstream_cell), upstream_values[offset], 0)
    del on_span, offset, normal
    values *= xp.where(row_inside, -upstream_part, line_part)
    del line_part, upstream_part
    rhs[row_x, row_y] += values.sum(axis=1)   # unique rows
    return reach


class PointCurrentPhasor:
    """E_z filament current I [A] in cell (ix, iy) (ez): rhs += -j omega mu0 I e^{j phase} / (dx_i dy_j), the cell
    area from yee_grid.grid_cell_widths."""
    amplitude_params = ('current', 'phase')   # feature values of set_amplitude, in its argument order (sweep reuse)

    def __init__(self, ix, iy, current, phase, cell_area):
        self.ix = int(ix)
        self.iy = int(iy)
        self._cell_area = float(cell_area)
        self.set_amplitude(current, phase)

    def set_amplitude(self, current, phase):
        """New current [A] and phase [deg] in place (a reused sweep build)."""
        self.current = float(current)
        self.phase = float(phase)
        self._current_density = self.current * phase_factor(phase, 'Point source') / self._cell_area   # J [A/m^2]

    def add_to_rhs(self, rhs, physics, system):
        _require_polarization(system, 'ez', 'PointCurrentPhasor')
        rhs[self.ix, self.iy] += -1j * system.omega * MU0 * self._current_density


class MagneticCurrentPhasor:
    """H_z magnetic line current K_m [V] in cell (ix, iy) (hz): rhs += -j omega eps0 K_m e^{j phase} / (dx_i dy_j), the
    cell area from yee_grid.grid_cell_widths."""
    amplitude_params = ('magnetic_current', 'phase')   # as PointCurrentPhasor

    def __init__(self, ix, iy, magnetic_current, phase, cell_area):
        self.ix = int(ix)
        self.iy = int(iy)
        self._cell_area = float(cell_area)
        self.set_amplitude(magnetic_current, phase)

    def set_amplitude(self, magnetic_current, phase):
        """New magnetic current [V] and phase [deg] in place (a reused sweep build)."""
        self.magnetic_current = float(magnetic_current)
        self.phase = float(phase)
        # M [V/m^2]
        self._current_density = (self.magnetic_current * phase_factor(phase, 'Magnetic line current')
                                 / self._cell_area)

    def add_to_rhs(self, rhs, physics, system):
        _require_polarization(system, 'hz', 'MagneticCurrentPhasor')
        rhs[self.ix, self.iy] += -1j * system.omega * EPS0 * self._current_density


class ElectricDipolePhasor:
    """In-plane electric dipole of cell (ix, iy) (hz): `faces` = placement.electric_dipole_faces (('ex' | 'ey', i, j,
    J [A/m^2], complex on a Bloch-wrapped face), ...) times e^{j phase}, through harmonic.face_current_rhs; dipole_moment
    [A] = the moment the faces were placed for (the faces scale linearly with it: set_amplitude)."""
    amplitude_params = ('dipole_moment', 'phase')   # as PointCurrentPhasor

    def __init__(self, ix, iy, faces, phase, dipole_moment=1.0):
        faces = tuple((component, int(i), int(j), complex(current_density))
                      for component, i, j, current_density in faces)
        if not faces or any(face[0] not in ('ex', 'ey') for face in faces):
            raise ValueError(f"ElectricDipolePhasor needs at least one ('ex' | 'ey', i, j, J) face, got {faces}")
        self.ix = int(ix)
        self.iy = int(iy)
        self._placed_faces = faces
        self._placed_moment = float(dipole_moment)
        if not (math.isfinite(self._placed_moment) and self._placed_moment != 0.0):
            raise ValueError(f"ElectricDipolePhasor dipole_moment must be finite and non-zero [A], got {dipole_moment!r}")
        self.set_amplitude(dipole_moment, phase)

    def set_amplitude(self, dipole_moment, phase):
        """New dipole moment [A] and phase [deg] in place (a reused sweep build); the next solve uploads the currents."""
        self.dipole_moment = float(dipole_moment)
        self.phase = float(phase)
        scale = self.dipole_moment / self._placed_moment
        self.faces = tuple((component, i, j, current_density * scale)
                           for component, i, j, current_density in self._placed_faces)
        phasor = phase_factor(phase, 'Electric dipole')
        # component -> (face i, face j, complex J) host arrays, moved to the run backend at the first solve
        # (_device_currents): one scatter per component and solve.
        self._host_face_currents = {}
        for component in ('ex', 'ey'):
            selected = [face for face in self.faces if face[0] == component]
            if selected:
                self._host_face_currents[component] = (
                    np.asarray([face[1] for face in selected], dtype=np.int64),
                    np.asarray([face[2] for face in selected], dtype=np.int64),
                    np.asarray([face[3] * phasor for face in selected], dtype=np.complex128))
        self._device_currents = {}

    def _face_array(self, component, shape, xp):
        """complex128 (nx, ny) face currents of one component (E_x: hi-y faces, E_y: hi-x faces), None without any."""
        if component not in self._host_face_currents:
            return None
        self._device_currents[component] = tuple(
            _on_backend(cached, host, xp) for cached, host in zip(self._device_currents.get(component, (None,) * 3),
                                                                   self._host_face_currents[component]))
        face_i, face_j, currents = self._device_currents[component]
        face_currents = xp.zeros(shape, dtype=xp.complex128)
        face_currents[face_i, face_j] = currents   # distinct faces per component
        return face_currents

    def face_currents(self, physics, system):
        """(J_x on hi-y faces, J_y on hi-x faces) complex128 (nx, ny) FDTD-sign currents [A/m^2], None = none."""
        _require_polarization(system, 'hz', 'ElectricDipolePhasor')
        shape = (system.ops.nx, system.ops.ny)
        xp = array_module_of(system.weight_hi_x_faces)   # the run backend (cell_mu is a host array)
        return self._face_array('ex', shape, xp), self._face_array('ey', shape, xp)

    def add_to_rhs(self, rhs, physics, system):
        rhs += face_current_rhs(system, *self.face_currents(physics, system))


class SheetCurrentPhasor:
    """Sheet current radiating `amplitude` [V/m] to each side in the local medium (line source / gaussian beam): ez J_z
    through the line-cell centres, hz J_x (axis 'x') / J_y (axis 'y') on their hi faces (hi_face True); line_phase =
    host k.r [rad] per line cell under Bloch k != 0 (current times e^{-j k.r}: an oblique wave), None = 0."""
    amplitude_params = ('amplitude', 'phase')   # as PointCurrentPhasor

    def __init__(self, axis, sheet_line, amplitude, phase, polarization, line_phase=None, label='Sheet current'):
        if axis not in ('x', 'y'):
            raise ValueError(f"SheetCurrentPhasor axis must be 'x' or 'y', got {axis!r}")
        if polarization not in ('ez', 'hz'):
            raise ValueError(f"SheetCurrentPhasor polarization must be 'ez' or 'hz', got {polarization!r}")
        self.axis = axis
        self.label = label   # warnings (FDFDPhysics.finalize)
        self.position = int(sheet_line.line_cell)
        self.span = sheet_line.span_cells                              # None: the whole grid line
        self.cells = (sheet_line.along.start, sheet_line.along.stop)   # the same, half-open, never None
        self.line = ((sheet_line.along, self.position) if axis == 'x' else (self.position, sheet_line.along))
        self.hi_face = polarization == 'hz'
        self.polarization = polarization
        # 2 amplitude shape e^{j phase} / (eta0 w_perp); times the complex sqrt(eps / mu) of the system at omega
        # (sigma_e, sigma_m and poles included) and the discrete cos(kappa/2) (yee_grid.sheet_launch_factor): eta(omega)
        # K / (2 cos(kappa/2)) = amplitude exactly; the FDTD calibrations use its modulus at the centre frequency.
        self.normal_spacing = float(sheet_line.normal_width)
        unit_weight = 2.0 * sheet_line.transverse_shape / (float(ETA0) * self.normal_spacing)
        if line_phase is not None:
            line_phase = np.asarray(line_phase, dtype=np.float64)
            if line_phase.shape != unit_weight.shape:
                raise ValueError(f"SheetCurrentPhasor line_phase has {line_phase.size} cells, the line "
                                 f"{unit_weight.size}")
            unit_weight = unit_weight * np.exp(-1j * line_phase)
        self._unit_line_weight = np.asarray(unit_weight, dtype=np.complex128)   # per unit amplitude at phase 0
        self.solved_line = None   # (omega, eps, mu of the line cells) of the last right-hand side (launched_power)
        self.set_amplitude(amplitude, phase)

    def set_amplitude(self, amplitude, phase):
        """New amplitude [V/m] and phase [deg] in place (a reused sweep build)."""
        self.amplitude = float(amplitude)
        self.phase = float(phase)
        self._host_line_weight = self._unit_line_weight * (self.amplitude * phase_factor(phase, 'Sheet current'))

    def cell_amplitudes(self):
        """Amplitude [V/m] of the wave sent from every line cell, its Bloch phase included (complex128)."""
        return self._host_line_weight * (0.5 * float(ETA0) * self.normal_spacing)

    def _line_currents(self, line_eps, line_mu, omega):
        """Host complex128 sheet current densities [A/m^2] of the line cells / faces with host complex eps and mu at
        omega (a line of the host system arrays: no device work per line)."""
        self.solved_line = float(omega), np.array(line_eps), np.array(line_mu)
        launch_factor = sheet_launch_factor(line_eps * line_mu, omega, self.normal_spacing, xp=np)
        return self._host_line_weight * np.sqrt(line_eps / line_mu) * launch_factor

    def face_currents(self, physics, system):
        """hz: (J_x, None) for axis 'x' or (None, J_y) for axis 'y', complex128 (nx, ny) FDTD-sign face currents
        [A/m^2] of the run backend from the system's complex face eps and the line cells' complex mu (host arrays)."""
        _require_polarization(system, 'hz', 'SheetCurrentPhasor face_currents')
        line = self.line
        face_eps = system.eps_hi_y_faces if self.axis == 'x' else system.eps_hi_x_faces   # at E_x / at E_y
        xp = array_module_of(system.weight_hi_x_faces)
        currents = xp.zeros((system.ops.nx, system.ops.ny), dtype=xp.complex128)
        currents[line] = xp.asarray(self._line_currents(face_eps[line], system.cell_mu[line], system.omega))
        return (currents, None) if self.axis == 'x' else (None, currents)

    def add_to_rhs(self, rhs, physics, system):
        _require_polarization(system, self.polarization, 'SheetCurrentPhasor')
        if self.polarization == 'hz':
            rhs += face_current_rhs(system, *self.face_currents(physics, system))
            return
        line = self.line
        line_eps = np.asarray(system.cell_eps[line])   # a line of the host cell eps
        sheet_current = self._line_currents(line_eps, system.cell_mu[line], system.omega)
        rhs[line] += array_module_of(rhs).asarray((-1j * system.omega * MU0) * sheet_current)


GRADED_OBLIQUE_CONSEQUENCE = ('the incident wave takes the smallest y cell for its tilt. It does not solve the wider '
                              'rows exactly, so incident light leaks into the scattered field (relative amplitude of '
                              'the order (ky dy)^2 of the widest y cell)')


class PlaneWavePhasor:
    """+x plane wave on the total-field cell box [x0, x1) x [y0, y1) (uniform or graded grids, box edges in one uniform
    medium, that of outline cell (x0 - 1, y0)): incident E_z (ez) or in-plane |E| (hz, H_z = sqrt(eps / mu) |E| /
    eta0) = amplitude e^{j phase} [V/m] at the centre of column x0 and y = 0 (grid lo edge); cell_widths = host
    (dx_cells, dy_cells) of the operator (yee_grid.grid_cell_widths); full_period_y = every y cell of a periodic y axis
    (no y edges); bloch_ky [rad/m] != 0 tilts it to the oblique wave e^{-j (k_x x + ky y)} (exact on uniform y cells,
    model_check decides on graded ones).
    open_faces: y sides opening onto an even mirror plane (no outline there; the pinned ghost row and the zero
    plane-face weight already leave them uncorrected)."""
    amplitude_params = ('amplitude', 'phase')   # as PointCurrentPhasor
    # TFSF (spec section 0): the unknown u is the total field u_tot on the box Q and the scattered field u_tot - u_inc
    # outside. Substituting u = u_tot - (1 - Q) u_inc into A u_tot = b gives A u = b - A u_inc + A (Q u_inc).
    # A u_inc is kept on the total-field rows and dropped on the scattered-field rows:
    #   b += A (Q u_inc) - Q (A u_inc) = (1 - Q) A (Q u_inc) - Q A ((1 - Q) u_inc),
    # evaluated in the second form (no cancellation inside the box); non-zero only on the rows along the box edge (a
    # full-period box has no y edges: the operator wraps along y). The scattered field u - Q u_inc then solves A u_s =
    # b - Q A u_inc, exact whenever u_inc is a homogeneous solution of the background rows of Q; it reads u_inc only on
    # columns x0 - 1 .. x1 and rows y0 - 1 .. y1, so u_inc = f(x_i) g(y_j) with g = 1 (ky = 0: a y-constant column
    # cancels the y couplings on any widths) or e^{-j ky y_j} (Bloch ky: the eigenvector of the uniform periodic y line,
    # lambda_y = (2 / dy)^2 sin^2(ky dy / 2)) and f the x line of the solved operator (w_e, w_h of
    # operators.axis_difference_weights, background face weight w_x and cell term c):
    #   w_x w_e_i [w_h_i (f_{i+1} - f_i) - w_h_{i-1} (f_i - f_{i-1})] + (c - w_y lambda_y) f_i = 0.
    # Uniform columns x0 - 1 .. x1: the closed form f = e^{-j k_x (x_i - x_c0)}, (2 / dx)^2 sin^2(k_x dx / 2) = (c -
    # w_y lambda_y) / w_x. Graded: f(x0) = 1 and f(x0 - 1) = e^{j k_x h} (k_x of the uniform wave on their centre spacing
    # h: exactly right-going when the upstream cells are uniform, else a small backward part, still exact), then f_{i+1}
    # from row i up to x1 (the closed form avoids the march's growth of round-off in a lossy background).

    def __init__(self, x0, x1, y0, y1, amplitude, phase, polarization, cell_widths, full_period_y=False,
                 bloch_ky=0.0, open_faces=(), model_check=STRICT):
        self.open_faces = frozenset(open_faces)
        x0, x1, y0, y1 = int(x0), int(x1), int(y0), int(y1)
        y_lo_ok = y0 == 0 if full_period_y else y0 >= 1
        if not (1 <= x0 < x1 and y_lo_ok and y0 < y1):
            raise ValueError(f"TFSF box [{x0}, {x1}) x [{y0}, {y1}) must be non-empty and keep one scattered-field "
                             f"cell on the lo sides (x0 >= 1, y0 >= 1; y0 = 0 with full_period_y)")
        if polarization not in ('ez', 'hz'):
            raise ValueError(f"PlaneWavePhasor polarization must be 'ez' or 'hz', got {polarization!r}")
        dx_cells, dy_cells = (np.asarray(widths, dtype=np.float64) for widths in cell_widths)
        if not (dx_cells.ndim == dy_cells.ndim == 1 and x1 < dx_cells.size and np.all(np.isfinite(dx_cells))
                and np.all(dx_cells > 0.0) and np.all(np.isfinite(dy_cells)) and np.all(dy_cells > 0.0)):
            raise ValueError(f"PlaneWavePhasor cell_widths must be finite positive (nx,) / (ny,) widths [m] reaching "
                             f"column x1 = {x1}, got shapes {dx_cells.shape} / {dy_cells.shape}")
        self.bloch_ky = float(bloch_ky)
        if not math.isfinite(self.bloch_ky):
            raise ValueError(f"PlaneWavePhasor bloch_ky must be finite [rad/m], got {bloch_ky!r}")
        self.row_spacing = float(dy_cells[0])   # lambda_y of an oblique wave (uniform y then)
        if self.bloch_ky != 0.0 and not has_uniform_spacing(dy_cells):
            model_check.refuse(
                f'Plane wave: an oblique TFSF wave (Bloch ky = {self.bloch_ky:.6g} rad/m) needs uniform y cells (got '
                f'{dy_cells.min():.4g} .. {dy_cells.max():.4g} m): e^(-j ky y) is no Bloch wave of a graded periodic y '
                'line; refine along x only, or set bloch_ky = 0', GRADED_OBLIQUE_CONSEQUENCE)
            self.row_spacing = float(dy_cells.min())   # nearest to the continuum's lambda_y = ky^2
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        self.full_period_y = bool(full_period_y)
        self.polarization = polarization
        self._line_widths = dx_cells[x0 - 1:x1 + 1].copy()   # columns x0 - 1 .. x1 (the ones u_inc is read on)
        self._uniform_line = has_uniform_spacing(self._line_widths)
        self._row_centres = np.cumsum(dy_cells) - 0.5 * dy_cells   # from the grid lo edge, as sources.bloch_line_phase
        self._line_weights = None   # (omega, w_e, w_h) of columns x0 - 1 .. x1 (axis_difference_weights)
        self._outline_rows = None   # ((nx, ny, periodic, xp), xp int64 rows the correction can reach) of add_to_rhs
        self.set_amplitude(amplitude, phase)

    def set_amplitude(self, amplitude, phase):
        """New incident amplitude [V/m] and phase [deg] in place (a reused sweep build)."""
        self.amplitude = float(amplitude)
        self.phase = float(phase)
        self._incident_field = self.amplitude * phase_factor(phase, 'Plane wave')   # E_z (ez) / |E| (hz) [V/m]

    def _normal_wavenumber(self, normal_squared, spacing, background_wavenumber):
        """Complex k_x [rad/m] of (2 / h)^2 sin^2(k_x h / 2) = normal_squared on spacing h; ValueError for an evanescent
        oblique wave or at pi or fewer cells of the largest line width per wavelength along x."""
        if self.bloch_ky != 0.0 and normal_squared.real <= 0.0:
            raise ValueError(f"Plane wave: Bloch ky = {self.bloch_ky:.6g} rad/m reaches or exceeds the wavenumber "
                             f"{background_wavenumber:.6g} rad/m of the background, so the incident wave is evanescent "
                             f"(no real incidence angle); lower bloch_ky or the wavelength")
        root = cmath.sqrt(normal_squared)   # principal branch: Re > 0, Im <= 0 when lossy
        largest = float(self._line_widths.max())
        if 0.5 * largest * root.real >= 1.0:
            wavelength = 2.0 * math.pi / root.real
            raise ValueError(f"Plane wave: {math.pi / (0.5 * largest * root.real):.3g} cells per wavelength along x "
                             f"(largest cell {largest:.4g} m on the box columns, wavelength along x in the background "
                             f"{wavelength:.4g} m) is at most pi, where the FDFD grid carries no propagating wave; "
                             f"refine the mesh (>= 10 cells per wavelength)")
        return 2.0 / spacing * cmath.asin(0.5 * spacing * root)

    def _incident_line(self, physics, omega, face_weight, normal_squared, background_wavenumber):
        """Host complex128 f on columns x0 - 1 .. x1, f(x0) = 1: the closed form on uniform columns, else marched on the
        solved operator's x line (class comment)."""
        widths = self._line_widths
        if self._uniform_line:
            spacing = float(widths[1])
            wavenumber = self._normal_wavenumber(normal_squared, spacing, background_wavenumber)
            return np.exp(-1j * wavenumber * spacing * (np.arange(widths.size) - 1.0))
        if self._line_weights is None or self._line_weights[0] != omega:
            weights_e, weights_h = axis_difference_weights(grid_cell_widths(physics.domain.grid),
                                                           physics.boundary_config,
                                                           cpml_grading_cell_size(physics.domain), 'x', omega)
            line = slice(self.x0 - 1, self.x1 + 1)
            self._line_weights = (omega, weights_e[line].copy(), weights_h[line].copy())
        _, weights_e, weights_h = self._line_weights
        spacing = 0.5 * float(widths[0] + widths[1])   # centre spacing of the start pair x0 - 1, x0
        wavenumber = self._normal_wavenumber(normal_squared, spacing, background_wavenumber)
        cell_term = normal_squared * face_weight   # c - w_y lambda_y
        line = np.empty(widths.size, dtype=np.complex128)
        line[0], line[1] = cmath.exp(1j * wavenumber * spacing), 1.0
        for k in range(1, widths.size - 1):   # row of column x0 - 1 + k gives column x0 + k
            step = (weights_h[k - 1] * (line[k] - line[k - 1])
                    - cell_term * line[k] / (face_weight * weights_e[k])) / weights_h[k]
            line[k + 1] = line[k] + step
        return line

    def add_to_rhs(self, rhs, physics, system):
        _require_polarization(system, self.polarization, 'PlaneWavePhasor')
        nx, ny = system.ops.nx, system.ops.ny
        if self.full_period_y and not (system.periodic_y and self.y1 == ny):
            raise ValueError(f"TFSF box [{self.x0}, {self.x1}) x [{self.y0}, {self.y1}) spans the y period, which needs "
                             f"a periodic y axis of {self.y1} cells (got {ny}, periodic_y={system.periodic_y})")
        if self.x1 >= nx or (self.y1 >= ny and not self.full_period_y):
            raise ValueError(f"TFSF box [{self.x0}, {self.x1}) x [{self.y0}, {self.y1}) needs a scattered-field cell on "
                             f"the hi sides of a {nx} x {ny} grid")
        # Background = the complex eps and mu of outline cell (x0 - 1, y0) at omega: ez eps_r with face weights 1 / mu
        # and cell term k0^2 eps; hz eps_yy (E_y, x faces) / eps_xx (E_x, y faces) weights and cell term k0^2 mu.
        reference_cell = (self.x0 - 1, self.y0)
        mu_background = complex(system.cell_mu[reference_cell])
        if self.polarization == 'ez':
            eps_background = complex(system.cell_eps[reference_cell])
            x_weight = y_weight = 1.0 / mu_background
            cell_term = (system.omega / C0) ** 2 * eps_background
        else:
            eps_background = complex(system.cell_eps_yy[reference_cell])
            x_weight, y_weight = 1.0 / eps_background, 1.0 / complex(system.cell_eps_xx[reference_cell])
            cell_term = (system.omega / C0) ** 2 * mu_background
        transverse = (2.0 / self.row_spacing * math.sin(0.5 * self.bloch_ky * self.row_spacing)) ** 2
        normal_squared = (cell_term - y_weight * transverse) / x_weight   # (2 / dx)^2 sin^2(k_x dx / 2) when uniform
        background_wavenumber = (system.omega / C0 * cmath.sqrt(eps_background * mu_background)).real
        line = self._incident_line(physics, system.omega, x_weight, normal_squared, background_wavenumber)
        # The unknown at the centre of column x0: E_z (ez) or H_z = sqrt(eps / mu) |E| / eta0 (hz; exact for the
        # discrete wave, oblique too: |E| = (|K| / (omega eps0 eps)) |H_z| with |K|^2 = eps mu k0^2) [A/m].
        reference_phasor = (self._incident_field if self.polarization == 'ez' else
                            self._incident_field * cmath.sqrt(eps_background / mu_background) / float(ETA0))
        # u_inc[i, j] = reference f(x_i) e^{-j ky y_j} on columns x0 - 1 .. x1 (0 elsewhere: never read)
        xp = array_module_of(rhs)
        incident_columns = xp.zeros(nx, dtype=xp.complex128)
        incident_columns[self.x0 - 1:self.x1 + 1] = xp.asarray(reference_phasor * line)
        row_phases = xp.asarray(np.exp(-1j * self.bloch_ky * self._row_centres))
        # (1 - Q) A (Q u_inc) - Q A ((1 - Q) u_inc) on the rows the box outline reaches, from their stored entries
        # (outline-sized: no full-grid u_inc or products): a scattered-field row sums its entries in the box, a
        # total-field row minus those outside it
        rows = self._reach_rows(nx, ny, system, xp)
        columns, values = csr_row_entries(system.operator, rows)
        column_x, column_y = xp.divmod(columns, ny)
        row_x, row_y = xp.divmod(rows, ny)
        row_inside = self._in_box(row_x, row_y)
        values = xp.where(self._in_box(column_x, column_y) != row_inside[:, None], values, 0)
        values *= incident_columns[column_x]
        values *= row_phases[column_y]
        del columns, column_x, column_y
        correction = values.sum(axis=1)
        correction[row_inside] *= -1.0
        rhs[row_x, row_y] += correction   # unique rows

    def _in_box(self, i_cells, j_cells):
        """Bool of the cells (i, j) inside the total-field box Q."""
        return (i_cells >= self.x0) & (i_cells < self.x1) & (j_cells >= self.y0) & (j_cells < self.y1)

    def _reach_rows(self, nx, ny, system, xp):
        """xp int64 rows of operators.operator_reach_rows of the box outline cells (the cells with a neighbour across
        Q's edge: all a non-zero correction row reaches), cached per grid, periodicity and backend."""
        key = (nx, ny, bool(system.periodic_x), bool(system.periodic_y), xp)
        if self._outline_rows is None or self._outline_rows[0] != key:
            columns, rows = np.arange(self.x0, self.x1), np.arange(self.y0, self.y1)
            edges = [np.add.outer(np.array([self.x0, self.x1 - 1]) * ny, rows).ravel()]   # x edges, every box row
            if not self.full_period_y:   # a full-period box has no y edges
                edges.append(np.add.outer(columns * ny, np.array([self.y0, self.y1 - 1])).ravel())
            reach = operator_reach_rows(np.concatenate(edges), (nx, ny), key[2:4])
            self._outline_rows = (key, xp.asarray(reach))
        return self._outline_rows[1]


MEDIUM_RTOL = 1e-9   # largest relative spread of a medium value over the cells a focused beam reads (2D and BOR)


def uniform_value(values, reference):
    """(spread, uniform) of an array of medium values around `reference` (a focused beam's line medium): spread = max
    |values - reference|, uniform = reference != 0, every value finite and spread <= MEDIUM_RTOL |reference|."""
    spread = float(np.max(np.abs(values - reference)))
    return spread, bool(reference != 0.0 and np.all(np.isfinite(values)) and spread <= MEDIUM_RTOL * abs(reference))


class FocusedBeamSource:
    """Shared frame of the focused-beam sources (FocusedBeamPhasor, bor_focused_beam.BORFocusedBeam): power
    [power_unit] and phase [deg], the vacuum wavelength of the last right-hand side (solved_omega) and the offset check
    of `moved`; a subclass sets label and solved_omega, power_unit and offset_names when they differ."""
    amplitude_params = ('power', 'phase')   # as PointCurrentPhasor
    power_unit = 'W/m'
    offset_names = ('dx', 'dy')

    @property
    def incident_power(self) -> float:
        """Incident power [power_unit] of the beam: the scale of the injected incident field (2D: in the unfolded
        structure; BOR: the standing wave)."""
        return self.power

    @property
    def wavelength(self) -> float:
        """Vacuum wavelength [m] of the last right-hand side; ValueError before the first solve."""
        if self.solved_omega is None:
            raise ValueError(f'{self.label}: not solved yet (no wavelength)')
        return 2.0 * math.pi * float(C0) / self.solved_omega

    def set_amplitude(self, power, phase):
        """New power [power_unit] (finite, > 0: ValueError otherwise) and phase [deg] in place (a reused sweep build);
        the next right-hand side rescales the kept unit incident field."""
        power = float(power)
        if not (math.isfinite(power) and power > 0.0):
            raise ValueError(f"{self.label} power must be finite and > 0 [{self.power_unit}], got {power!r}")
        self.power = power
        self.phase = float(phase)
        self._phasor = phase_factor(phase, self.label)

    def _focus_offset(self, offset):
        """The two float components of a focus offset [m]; ValueError unless both are finite."""
        first, second = (float(value) for value in offset)
        if not (math.isfinite(first) and math.isfinite(second)):
            raise ValueError(f"{self.label}: a focus offset must be finite ({', '.join(self.offset_names)}) [m], got "
                             f"{offset!r}")
        return first, second


_LEAKY_BEAM = ('where the model differs from it the beam is no solution, so light leaks upstream and both the power '
               'entering the model and the focus are approximate')


class FocusedBeamPhasor(FocusedBeamSource):
    """One-sided focused beam on a line (focused_beam.py: a Gaussian spectrum of the discrete plane waves of the line
    medium, all in phase at `focus` = drawing-frame (x, y) [m]): `power` [W/m] in the unfolded structure toward its
    direction, incident out-of-plane field (ez E_z, hz H_z) at the focus = |u| e^{j phase}; `line` = its
    focused_beam.FocusedBeamLine (TFSF rows: the line cells, total field, and their upstream neighbours). The incident
    rows are computed per solved omega and line medium (read from the assembled operator on the rows line_cell +-
    NORMAL_RANGE: one uniform medium, no conducting sheet, eps_xy, gyration or conformal cut cells there, an overridable
    refusal otherwise; no PEC) and kept on the run backend and written by one_sided_tfsf_rhs (as the mode source:
    line-sized, from the stored operator entries). Attributes the Brillouin drive
    (physics/mechanics/brillouin_drive) reads: name, incident_power, wavelength; axis / position / span are the line
    glyph (as the mode source)."""

    def __init__(self, line, power, waist, focus, numerical_aperture, phase, polarization, name):
        label = line.label
        self.line = line
        self.label = label
        self.name = str(name)
        self.polarization = polarization
        self.direction = line.direction
        self.axis, self.position, self.span = line.axis, line.line_cell, line.span
        waist = float(waist)
        if not (math.isfinite(waist) and waist > 0.0):
            raise ValueError(f"{label} waist must be finite and > 0 [m], got {waist!r}")
        self.waist = waist
        if numerical_aperture is not None:
            numerical_aperture = float(numerical_aperture)
            if not (math.isfinite(numerical_aperture) and numerical_aperture > 0.0):
                raise ValueError(f"{label} numerical_aperture must be finite and > 0 (or None), got "
                                 f"{numerical_aperture!r}")
        self.numerical_aperture = numerical_aperture
        focus = tuple(float(value) for value in focus)
        if len(focus) != 2 or not all(math.isfinite(value) for value in focus):
            raise ValueError(f"{label} focus must be finite (x, y) [m], got {focus!r}")
        self.focus = focus
        along_focus = line.along_focus(focus)
        for plane in line.mirror_planes:
            if abs(along_focus - plane) > FOCUS_TOLERANCE * line.along_spacing:
                raise ValueError(f"{label}: its line ends on the mirror plane at {line.axis} = {plane:.6g} m, so the "
                                 f"focus must lie on it (focus {line.axis} = {along_focus:.6g} m): the image completes "
                                 'the beam only when both halves meet there')
        self.solved_omega = None   # rad/s of the last right-hand side
        self._unit = None          # (omega, LineMedium, unit line row, unit upstream row, unit power) on the host
        self._device_rows = None   # (line values, upstream values) of the run backend at power / phase
        self._reach = None         # one_sided_tfsf_rhs's (key, rows the two TFSF rows reach), shared with moved beams
        self.set_amplitude(power, phase)

    def set_amplitude(self, power, phase):
        """FocusedBeamSource.set_amplitude (power [W/m]); the run-backend rows are rebuilt at the next right-hand
        side."""
        super().set_amplitude(power, phase)
        self._device_rows = None

    def moved(self, offset):
        """New FocusedBeamPhasor on the same line with the focus moved by offset = (dx, dy) [m] (no snapping: only the
        wave phases change); ValueError for an along-line offset when the line ends on a mirror plane."""
        dx, dy = self._focus_offset(offset)
        along_shift = dx if self.axis == 'x' else dy
        if self.line.mirror_planes and along_shift != 0.0:
            raise ValueError(f"{self.label}: an offset along the line ({self.axis} {along_shift:.6g} m) moves the focus "
                             'off the mirror plane the line ends on; scan across the line only, or model the whole '
                             'structure')
        moved = FocusedBeamPhasor(self.line, self.power, self.waist, (self.focus[0] + dx, self.focus[1] + dy),
                                  self.numerical_aperture, self.phase, self.polarization, self.name)
        moved._reach = self._reach   # the same line: the same operator rows
        return moved

    def _medium(self, physics, system):
        """LineMedium of the assembled operator on the rows the beam reads: its uniform values; a refusal of the
        domain's model_check otherwise (then the values at the middle of the line), ValueError for PEC there."""
        line = self.line
        check = model_check_of(physics.domain)
        c = line.line_cell
        rows = slice(c - NORMAL_RANGE, c + NORMAL_RANGE + 1)
        inner_rows = slice(c - NORMAL_RANGE, c + NORMAL_RANGE)     # the hi faces between those rows
        span = slice(*line.span)
        inner_span = slice(line.span[0], line.span[1] - 1)         # the hi faces between the span cells

        def cells(along, normal):
            return (along, normal) if line.axis == 'x' else (normal, along)

        hi_normal, hi_along = ((system.weight_hi_y_faces, system.weight_hi_x_faces) if line.normal == 'y'
                               else (system.weight_hi_x_faces, system.weight_hi_y_faces))
        cell_material = system.cell_eps if system.polarization == 'ez' else system.cell_mu
        blocks = {'face weight across the line': hi_normal[cells(span, inner_rows)],
                  'face weight along the line': hi_along[cells(inner_span, rows)],
                  'eps_r' if system.polarization == 'ez' else 'mu_r': cell_material[cells(span, rows)]}
        fractions = []   # hz conformal PEC: the operator scales weights and mass by them
        if system.face_fractions is not None:
            fraction_x, fraction_y = system.face_fractions
            normal_fraction, along_fraction = ((fraction_y, fraction_x) if line.normal == 'y'
                                               else (fraction_x, fraction_y))
            fractions += [normal_fraction[cells(span, inner_rows)], along_fraction[cells(inner_span, rows)]]
        if system.cell_area_fractions is not None:
            fractions.append(system.cell_area_fractions[cells(span, rows)])
        where = (f'on the cells {line.axis} [{line.span[0]}, {line.span[1]}) x {line.normal} [{rows.start}, '
                 f'{rows.stop}) around the line')
        if physics.pec_cells is not None and bool(physics.xp.any(physics.pec_cells[cells(span, rows)])):
            raise ValueError(f'{self.label}: PEC cells {where}; keep the line in one dielectric medium')
        for name, values in (('eps_xy', system.cell_eps_xy), ('gyration_z', system.cell_gyration)):
            if values is not None and bool(physics.xp.any(values[cells(span, rows)] != 0.0)):
                check.refuse(f'{self.label}: a non-zero {name} {where}: the beam is a sum of plane waves of a diagonal '
                             'medium; keep the line in an isotropic, unrotated medium',
                             f'the launched beam leaves {name} out, so light leaks upstream and the power entering the '
                             f'model is approximate (relative error of the order of {name} / eps)',
                             key=(self.name, 'beam medium', name))
        for sheet in getattr(physics, 'conducting_sheets', ()):
            if _slices_overlap(sheet.line, cells(span, rows), line.shape):
                check.refuse(f'{self.label}: a conducting sheet crosses the cells {where}; move the line off it',
                             f'the launched beam leaves the sheet out: {_LEAKY_BEAM}',
                             key=(self.name, 'beam medium', 'sheet'))
                break
        if any(bool(physics.xp.any(fraction != 1.0)) for fraction in fractions):
            check.refuse(f'{self.label}: conformal PEC cut cells {where}; keep the line away from the metal',
                         f'the launched beam takes the cut cells as whole ones: {_LEAKY_BEAM}',
                         key=(self.name, 'beam medium', 'cut cells'))
        values = {}
        for name, block in blocks.items():
            host = np.asarray(to_host(block), dtype=np.complex128)
            reference = host.flat[0]
            spread, uniform = uniform_value(host, reference)
            if not uniform:
                message = (f'{self.label}: the line medium is not uniform {where} ({name} varies by {spread:.3g} '
                           f'around {complex(reference):.6g}): the launch is exact only in one homogeneous medium '
                           'there (interfaces, poles of another material, subpixel smoothing of a nearby interface, '
                           'wall rows); move the line into a uniform region')
                reference = host[tuple(size // 2 for size in host.shape)]
                if reference == 0.0 or not np.all(np.isfinite(host)):
                    raise ValueError(message)
                check.refuse(message, f'the line launches the beam of the medium at its middle: {_LEAKY_BEAM}',
                             key=(self.name, 'beam medium', 'varies'))
            values[name] = complex(reference)
        weights = list(values.values())   # across, along, cell material (insertion order)
        return line_medium(system.polarization, system.omega, weights[0], weights[1], weights[2])

    def _unit_rows(self, physics, system):
        """(LineMedium, unit line row, unit upstream row, unit power [W/m]) of the system's omega and line medium
        (recomputed when either changed)."""
        medium = self._medium(physics, system)
        unit = self._unit
        if unit is not None and unit[0] == system.omega and unit[1] == medium:
            return unit[1:]
        line = self.line
        waves = discrete_waves(line.span[1] - line.span[0], line.along_spacing, line.normal_spacing, medium,
                               self.waist, self.numerical_aperture, self.label)
        line_row, upstream_row = beam_rows(waves, line.along_centres, (line.line_coordinate, line.upstream_coordinate),
                                           line.along_focus(self.focus), line.normal_focus(self.focus), line.sign)
        unit_power = interface_power(line, medium, line_row, upstream_row)
        if not (math.isfinite(unit_power) and unit_power > 0.0):
            raise ValueError(f'{self.label}: the incident beam carries no power toward {self.direction} '
                             f'({unit_power:.3g} W/m per unit spectrum); check the line medium (lossless, eps > 0)')
        self._unit = (float(system.omega), medium, line_row, upstream_row, unit_power)
        self._device_rows = None
        return self._unit[1:]

    def _scale(self, unit_power):
        """Complex amplitude of the unit spectrum: sqrt(power / unit power) e^{j phase}."""
        return math.sqrt(self.power / unit_power) * self._phasor

    def incident_rows(self, physics, system, normal_cells):
        """Host complex128 (len(normal_cells), n) incident field u_inc at power / phase on the span cells of the given
        full-grid normal cells (the discrete waves continued off the TFSF rows: self-tests, references)."""
        _require_polarization(system, self.polarization, 'FocusedBeamPhasor')
        medium, _, _, unit_power = self._unit_rows(physics, system)
        line = self.line
        waves = discrete_waves(line.span[1] - line.span[0], line.along_spacing, line.normal_spacing, medium,
                               self.waist, self.numerical_aperture, self.label)
        return self._scale(unit_power) * beam_rows(waves, line.along_centres, line.normal_coordinates(normal_cells),
                                                   line.along_focus(self.focus), line.normal_focus(self.focus),
                                                   line.sign)

    def add_to_rhs(self, rhs, physics, system):
        _require_polarization(system, self.polarization, 'FocusedBeamPhasor')
        line = self.line
        if tuple(rhs.shape) != line.shape:
            raise ValueError(f'{self.label}: rhs must be an array of the grid {line.shape} of its line, got shape '
                             f'{tuple(rhs.shape)}')
        _, line_row, upstream_row, unit_power = self._unit_rows(physics, system)
        xp = array_module_of(rhs)
        if self._device_rows is None or array_module_of(self._device_rows[0]) is not xp:
            scale = self._scale(unit_power)
            self._device_rows = (xp.asarray(scale * line_row), xp.asarray(scale * upstream_row))
        self._reach = one_sided_tfsf_rhs(rhs, system, 'xy'.index(line.normal), line.line_cell, line.upstream_cell,
                                         slice(*line.span), *self._device_rows, reach=self._reach)
        self.solved_omega = float(system.omega)


def _slices_overlap(first, second, shape):
    """Whether two (index | slice, index | slice) cell selections of an (nx, ny) grid share a cell."""
    for part_a, part_b, size in zip(first, second, shape):
        lo_a, hi_a = _index_range(part_a, size)
        lo_b, hi_b = _index_range(part_b, size)
        if hi_a <= lo_b or hi_b <= lo_a:
            return False
    return True


def _index_range(part, size):
    """Half-open (lo, hi) of an int or step-1 slice along an axis of `size` cells."""
    if isinstance(part, slice):
        lo, hi, _ = part.indices(size)
        return lo, hi
    index = int(part)
    return index, index + 1
