"""FDFD adjoint sensitivity: objective terms (weighted flux / mode-power monitors) and dJ/d eps per cell from one
transposed solve A^T lam = dJ/du on the forward factorisation (FDFDPhysics.solve_adjoint / eps_sensitivity)."""
# Derivation (exp(+j omega t); A u = b = the solved, pinned operator of fdfd_2d). A real J(u) changes by dJ = 2 Re(g^T
# du) with g = dJ/du the Wirtinger derivative (conj(u) held fixed), and du = -A^-1 (dA) u, so dJ/dp = -2 Re(lam^T
# (dA/dp) u) with A^T lam = g (unconjugated transpose: SuperLU trans='T'). Objectives read the filled solution (outer
# wall rows = sign x inner row, then PEC re-zeroed: fdfd_2d._fill_wall_rows), so g is first folded back through the
# transpose of that fill; lam and u then vanish on every pinned cell.
# ez: A = ... + diag(k0^2 eps), so dJ/d eps_r = -2 Re(k0^2 lam u) per cell.
# hz: A = pin(dx_e diag(V_x) dx_h + dy_e diag(V_y) dy_h + diag(k0^2 mu)), pin(M) = D (M + diag(M s)) D + (I - D) with
# the image signs s of the outer wall rows (operators.pin_image_cells), V = 1 / eps_face, eps_face = face_average of the
# cells: per face lam^T dA u = [(D_e^T lam)(D_h u) + (D_e^T (lam u))(D_h s)] dV, dV = -V^2 d eps_face, and the
# transposed face mean spreads d eps_face onto its two cells (faces forced to V = 0, PEC or even walls, drop out).
# Subpixel smoothing: an interface face (hz) / cell (ez) holds the averaged eps of its two materials' cells (design
# densities write those arrays), so its cotangent goes through the averaging formula (SubpixelSmoothing.delta_transpose).
# Conformal PEC: the operator holds V f (f = HarmonicSystem.face_fractions, l / L), the face fields V: dA carries f too.
# hz with eps_xy (harmonic.py header): A also holds -(dx_e X_xy dy_h + dy_e X_yx dx_h), X = keep F diag(eta_xy) C keep
# (operators.off_diagonal_face_couplings), so p^T dX q = sum_c d eta_c (F^T keep p)_c (C keep q)_c per cell; V_y / V_x
# are 1 / face means of eps_xx - eps_xy^2 / eps_yy and eps_yy - eps_xy^2 / eps_xx and eta_xy = -eps_xy / (eps_xx eps_yy
# - eps_xy^2): the cell cotangents of these three chain onto d eps_xx, d eps_yy (eps_xy held: the design arrays) and d
# eps_xy (off_diagonal_density; 0 where the assembly zeroes eps_xy). The image-sign fold sees no X change (eps_xy is 0
# on the outer two wall rows), and face fields t = scale (V c - X c') make the adjoint source carry -scale X^T too.
# Gyrotropic hz (gyration_z g, harmonic.py header): eta_xy = -(eps_xy + j g) / det and eta_yx = -(eps_xy - j g) / det
# differ, so each map has its own cotangent and the chain rule runs on q = eps_xy^2 + g^2 (g held fixed). A^T is the
# operator of -g: the transposed solve A^T lam = g is the non-reciprocal adjoint (the solve with the magnetisation
# reversed), on the same factor (SuperLU trans='T') or a factor of the transpose (cuDSS LU, _transposed_solve).
# Held fixed (not differentiated): source currents and calibrations, TFSF / port incident fields, the port modes (line
# cells) and the objective's own face weights (hz: E on its faces is W (D u + J)), so the gradient is exact only off
# every source / port / objective line and the cells beyond their hi faces.
# An artificial loss tangent (FDFDPhysics.set_loss_tangent) multiplies every permittivity by 1 - j tan, and with it the
# cotangents.
# Backends: every array is on the physics' run backend (`physics.domain.xp`: cupy + cupyx CSR or numpy + scipy CSR).
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import array_module_of, to_host
from ...core.constants import C0, DTYPE, EPS0, MU0
from ...core.design_density import MIXTURE_GRADIENT
from ...core.mirror import touch_factor
from .design_mixture import mixture_gradient
from .fdfd_monitors import HarmonicFluxMonitor
from .fdfd_ports import HarmonicModeMonitor
from .harmonic import off_diagonal_entries
from .operators import active_coupling_faces, off_diagonal_mean_maps
from .slab_modes import mode_amplitude_weights
from .yee_grid import cell_row, face_shares, grid_cell_widths

OBJECTIVE_QUANTITIES = ('flux', 'mode_power_positive', 'mode_power_negative')
_MODE_POWER_PREFIX = 'mode_power_'


def _finite_weight(weight):
    """float weight; ValueError unless finite."""
    weight = float(weight)
    if not math.isfinite(weight):
        raise ValueError(f"objective weight must be finite, got {weight!r}")
    return weight


class FluxObjective(HarmonicFluxMonitor):
    """HarmonicFluxMonitor whose power [W/m] (> 0 toward +x / +y) enters the adjoint objective times `weight`;
    mirror_factor (placement.line_mirror_factor) unfolds it as harmonic_flux_result does."""

    quantity, unit = 'flux', 'W/m'

    def __init__(self, normal, position, span, along_widths, polarization, weight, mirror_factor=1.0):
        super().__init__(normal, position, span, along_widths, polarization)
        self.weight = _finite_weight(weight)
        self.mirror_factor = float(mirror_factor)

    def recorded_objective(self):
        """(omega float64 in ascending wavelength order, unfolded flux [W/m] float64); ValueError before the first
        solve."""
        omegas, powers = self.recorded()
        return omegas, self.mirror_factor * powers

    def adjoint_terms(self, physics, system):
        """(value, (index, dJ/du) of the cells or None, ((face index, index, dJ/dt), ...)) of the last solve (complex128
        of the run backend; index: into a full-grid array); here J = mirror_factor f sum w Re(u conj(t)) on the line
        cells and their hi faces."""
        out_of_plane = physics.solution[self._line]
        transverse = physics.face_fields()[self._face_index][self._line]
        flux_factor = self.mirror_factor * self._flux_factor
        value = flux_factor * float(((out_of_plane * transverse.conj()).real * self._along_widths).sum())
        half_weights = (0.5 * flux_factor) * self._along_widths
        return (value, (self._line, half_weights * transverse.conj()),
                ((self._face_index, self._line, half_weights * out_of_plane.conj()),))


class ModePowerObjective(HarmonicModeMonitor):
    """HarmonicModeMonitor whose mode power |a|^2 [W/m] toward `direction` enters the adjoint objective times
    `weight`."""

    unit = 'W/m'

    def __init__(self, physics, axis, line_cell, span_cells, mode_number, label, direction, weight):
        if direction not in ('positive', 'negative'):
            raise ValueError(f"{label} direction must be 'positive' or 'negative', got {direction!r}")
        super().__init__(physics, axis, line_cell, span_cells, mode_number, label)
        self.direction = direction
        self.quantity = f'{_MODE_POWER_PREFIX}{direction}'
        self.weight = _finite_weight(weight)

    def recorded_objective(self):
        """(omega float64 in ascending wavelength order, |a|^2 [W/m] float64 of `direction`); ValueError before the
        first solve."""
        omegas, a_positive, a_negative, _ = self.recorded()
        amplitudes = a_positive if self.direction == 'positive' else a_negative
        return omegas, np.abs(amplitudes) ** 2

    def adjoint_terms(self, physics, system):
        """As FluxObjective.adjoint_terms for J = |a|^2, a = W_u U + W_t T' (slab_modes.mode_amplitude_weights) with
        the mode of the last record held fixed."""
        if self.mode is None or self.solved_omega != float(system.omega):
            raise ValueError(f"{self.port.label}: no mode recorded at the last solve (omega {system.omega:.6g} rad/s)")
        row = 0 if self.direction == 'positive' else 1
        u_weights, t_weights = mode_amplitude_weights(self.line, self.mode, 0.5 * self._normal_spacing)
        xp = physics.domain.xp
        u_weights = xp.asarray(u_weights[row])
        t_weights = xp.asarray(t_weights[row] / self.port.normal_sign)   # T' = t / sign_n
        out_of_plane = physics.solution[self._line]
        transverse = physics.face_fields()[self._face_field_index][self._line]
        amplitude = complex((u_weights * out_of_plane).sum() + (t_weights * transverse).sum())
        conjugate = amplitude.conjugate()
        return (abs(amplitude) ** 2, (self._line, conjugate * u_weights),
                ((self._face_field_index, self._line, conjugate * t_weights),))


class IntensityObjective:
    """Integral of |E|^2 dA [V^2] over the selected window cells times `weight`: E_z at the cell centres (ez), or E_x
    and E_y as the mean square of the two faces of each cell they lie on (hz). Cells touching a mirror plane count with
    their image (touch_factor, as the flux through a line)."""

    quantity, unit = 'intensity', 'V^2'

    def __init__(self, physics, cells, weight, label='Intensity objective'):
        shape = physics.domain.materials.shape
        cells = np.asarray(to_host(cells), dtype=bool)
        if cells.shape != shape:
            raise ValueError(f'{label}: selection cells {cells.shape} do not match the grid {shape}')
        window = np.zeros(shape, dtype=bool)
        window[physics.domain.physical_window()] = True
        cells = cells & window
        if not cells.any():
            raise ValueError(f'{label}: no selected cell lies inside the physical window (PML cells are not counted)')
        self.weight, self.label = _finite_weight(weight), label
        touched = set()
        for axis, letter in enumerate('xy'):
            along = np.flatnonzero(cells.any(axis=1 - axis))
            part = physics.domain.physical_window()[axis]
            touched |= {f'{letter}_lo'} if along[0] <= part.start else set()
            touched |= {f'{letter}_hi'} if along[-1] + 1 >= part.stop else set()
        areas = np.outer(*physics.domain.cell_widths()) * cells
        areas *= touch_factor(physics.boundary_config.ghost_faces, touched)
        xp = physics.domain.xp
        self._cells = self._faces = None
        if physics.polarization == 'ez':
            self._cells = self._on(areas, xp)
        else:   # half of each face's square to either cell: E_x on the hi-y, E_y on the hi-x faces
            periodic = physics.boundary_config.periodic_x, physics.boundary_config.periodic_y
            self._faces = []
            for index, axis in ((0, 1), (1, 0)):
                following = np.roll(areas, -1, axis=axis)
                if not periodic[axis]:
                    following[(slice(None), -1) if axis else (-1, slice(None))] = 0.0
                self._faces.append((index, *self._on(0.5 * (areas + following), xp)))
        self._records = {}   # omega [rad/s] -> value

    @staticmethod
    def _on(weights, xp):
        """(index, weights) of the non-zero entries on the run backend."""
        index = np.nonzero(weights)
        return tuple(xp.asarray(part) for part in index), xp.asarray(weights[index])

    def record(self, physics, system):
        self._records[float(system.omega)] = self.adjoint_terms(physics, system)[0]

    def recorded_objective(self):
        """(omega float64 in ascending wavelength order, value [V^2]); ValueError before the first solve."""
        if not self._records:
            raise ValueError(f'{self.label}: not solved yet')
        omegas = sorted(self._records, reverse=True)
        return np.array(omegas), np.array([self._records[omega] for omega in omegas])

    def adjoint_terms(self, physics, system):
        """As FluxObjective.adjoint_terms for J = sum w |u|^2 (ez) or sum w |t|^2 over both face sets (hz)."""
        total, cell_terms, face_terms = 0.0, None, []
        if self._cells is not None:
            index, weights = self._cells
            values = physics.solution[index]
            cell_terms = (index, weights * values.conj())
            total = float((weights * (values.real ** 2 + values.imag ** 2)).sum())
        for face_index, index, weights in self._faces or ():
            values = physics.face_fields()[face_index][index]
            face_terms.append((face_index, index, weights * values.conj()))
            total += float((weights * (values.real ** 2 + values.imag ** 2)).sum())
        return total, cell_terms, tuple(face_terms)


FIELD_NAMES = {'ez': ('ez', 'hx', 'hy'), 'hz': ('hz', 'ex', 'ey')}   # cell field, hi-y and hi-x face fields


class FieldFunctionObjective:
    """A function of the fields as an objective: function(fields) -> (J float, {field name: derivative}), fields =
    {name: complex128 host array over the cells of the physical window} (FIELD_NAMES; the in-plane ones on the hi-y /
    hi-x face of each cell), derivative of the same shape with dJ = Re sum(derivative dfield), e.g. 2 conj(field) for
    |field|^2; a field without an entry does not change J. Called once per solve."""

    quantity, weight = 'field_function', 1.0

    def __init__(self, physics, function, unit='', label='Field objective'):
        if not callable(function):
            raise TypeError(f'{label}: function must be callable, got {type(function).__name__}')
        self.function, self.unit, self.label = function, unit, label
        self._window = physics.domain.physical_window()
        self._names = FIELD_NAMES[physics.polarization]
        self._terms = None     # (solution, adjoint_terms) of the last solve
        self._records = {}     # omega [rad/s] -> value

    def fields(self, physics) -> dict:
        """{field name: complex128 host array over the physical window} of the last solve."""
        arrays = (physics.solution, *physics.face_fields())
        return {name: np.array(to_host(array[self._window])) for name, array in zip(self._names, arrays)}

    def record(self, physics, system):
        self._terms = None
        self._records[float(system.omega)] = self.adjoint_terms(physics, system)[0]

    def recorded_objective(self):
        """(omega float64 in ascending wavelength order, value); ValueError before the first solve."""
        if not self._records:
            raise ValueError(f'{self.label}: not solved yet')
        omegas = sorted(self._records, reverse=True)
        return np.array(omegas), np.array([self._records[omega] for omega in omegas])

    def adjoint_terms(self, physics, system):
        """As FluxObjective.adjoint_terms, of the function at the last solve."""
        key = physics.solution
        if self._terms is not None and self._terms[0] is key:
            return self._terms[1]
        fields = self.fields(physics)
        value, derivatives = self.function(fields)
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f'{self.label}: the function returned J = {value}')
        unknown = set(derivatives) - set(self._names)
        if unknown:
            raise ValueError(f"{self.label}: derivative for unknown field(s) {', '.join(sorted(unknown))}; this "
                             f"channel has {', '.join(self._names)}")
        xp, halves = physics.domain.xp, {}
        for name, derivative in derivatives.items():
            derivative = np.asarray(derivative, dtype=np.complex128)
            if derivative.shape != fields[name].shape or not np.isfinite(derivative).all():
                raise ValueError(f'{self.label}: the derivative for {name} must be finite and of shape '
                                 f'{fields[name].shape}, got {derivative.shape}')
            halves[name] = xp.asarray(0.5 * derivative)   # dJ = 2 Re(c du)
        cell, *faces = self._names
        terms = (value, (self._window, halves[cell]) if cell in halves else None,
                 tuple((index, self._window, halves[name]) for index, name in enumerate(faces) if name in halves))
        self._terms = (key, terms)
        return terms


def is_objective(monitor) -> bool:
    """True for an adjoint objective monitor (FluxObjective, ModePowerObjective, IntensityObjective,
    FieldFunctionObjective)."""
    return isinstance(monitor, (FluxObjective, ModePowerObjective, IntensityObjective, FieldFunctionObjective))


def objectives_unit(monitors) -> str:
    """Unit of J, the weighted sum of the objectives among the monitors: theirs, '' when they differ, W/m without."""
    units = {monitor.unit for monitor in monitors if is_objective(monitor) and monitor.weight != 0.0}
    return 'W/m' if not units else units.pop() if len(units) == 1 else ''


def objective_result(objective) -> dict:
    """'xy' result of an objective vs ascending wavelength: series value (the monitor quantity [objective.unit]) and
    weighted (weight * value); extras frequency, wavelength, quantity, weight."""
    omegas, values = objective.recorded_objective()
    frequency = omegas / (2.0 * math.pi)
    wavelength = C0 / frequency
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Objective term',
            'series': {'value': values, 'weighted': objective.weight * values},
            'series_units': {'value': objective.unit, 'weighted': objective.unit}, 'frequency': frequency,
            'wavelength': wavelength.copy(), 'quantity': objective.quantity, 'weight': objective.weight}


@dataclass(frozen=True, eq=False)
class EpsSensitivity:
    """Adjoint gradient of J = sum weight * value over the objectives at one solve (zeros without one)."""
    objective: float         # J [W/m] (V^2: intensity objectives)
    omega: float | None      # rad/s of the solve; None = no objective or no solve
    # ez eps_r / hz eps_xx, eps_yy -> float64 (nx, ny) dJ/d eps per cell [W/m] (run backend). Kept float64 on purpose:
    # L-BFGS-B builds its curvature pairs from differences of successive gradients (nearly equal late in a run), where
    # float32 rounding is noise rather than the adjoint's smooth model error; and the cache is not at the device peak
    # (alive in the adjoint phase beside its complex128 temporaries, dropped before the next factorisation)
    # with a design region between two materials also MIXTURE_GRADIENT -> dJ/d share per cell (design_mixture)
    cell_gradients: dict
    density: object          # float32 (nx, ny) dJ/d eps_r per cell area [W/m^3] (hz: eps_xx + eps_yy terms)
    off_diagonal_density: object = None   # hz: float32 (nx, ny) dJ/d eps_xy per cell area [W/m^3]; else None


def _face_operator(system, face_index):
    """(D_h, scale, weights) of face set face_index (0 hi-y, 1 hi-x faces): its in-plane field is scale * weights *
    (D_h u + face currents), as FDFDPhysics.face_fields."""
    ops = system.ops
    if system.polarization == 'ez':
        curl_scale = 1.0 / (1j * system.omega * MU0)
        scales = (-curl_scale, curl_scale)
    else:
        curl_scale = 1.0 / (1j * system.omega * EPS0)
        scales = (curl_scale, -curl_scale)
    if face_index == 0:
        return ops.dy_h, scales[0], system.weight_hi_y_faces
    return ops.dx_h, scales[1], system.weight_hi_x_faces


def _fold_filled_rows(source, wall_rows, pec_cells):
    """In place: transpose of the wall-row fill and PEC re-zero of fdfd_2d (rows in reverse order: inner += sign x
    outer, outer = 0), so the adjoint source lives on the solved unknowns."""
    if pec_cells is not None:
        array_module_of(source).copyto(source, source.dtype.type(0), where=pec_cells)
    for axis, outer, inner, _, sign in reversed(wall_rows):
        if sign != 0.0:
            cell_row(source, axis, inner)[...] += sign * cell_row(source, axis, outer)
        cell_row(source, axis, outer)[...] = 0


def _face_average_transpose(face_values, axis, periodic, cell_widths):
    """Transpose of yee_grid.face_average along `axis`: each hi-face value onto its lower cell (share w_k / (w_k +
    w_(k+1))) and its partner cell (periodic wrap; the last face of a non-periodic axis onto its own cell)."""
    xp = array_module_of(face_values)
    lower_share, upper_share = face_shares(cell_widths, periodic, np.float64)
    broadcast_shape = [1, 1]
    broadcast_shape[axis] = lower_share.size
    cell_values = face_values * xp.asarray(lower_share.reshape(broadcast_shape))
    upper_part = face_values * xp.asarray(upper_share.reshape(broadcast_shape))
    if periodic:
        cell_values += xp.roll(upper_part, 1, axis=axis)
        return cell_values
    following, preceding, last = [slice(None)] * 2, [slice(None)] * 2, [slice(None)] * 2
    following[axis], preceding[axis], last[axis] = slice(1, None), slice(None, -1), -1
    cell_values[tuple(following)] += upper_part[tuple(preceding)]
    cell_values[tuple(last)] += upper_part[tuple(last)]
    return cell_values


def objective_cotangents(physics):
    """(J, cell cotangent, [hi-y, hi-x face cotangents], any weight != 0) of an FDFDPhysics' objectives at its last
    solve: dJ = 2 Re(c du + f dt) on the filled solution u / face fields t (None where no objective acts)."""
    shape = physics.solution.shape
    xp = physics.domain.xp
    cell_part, face_parts, total, weighted = None, [None, None], 0.0, False
    for objective in (monitor for monitor in physics.monitors if is_objective(monitor)):
        value, cell_terms, face_terms = objective.adjoint_terms(physics, physics.system)
        total += objective.weight * value
        if objective.weight == 0.0:
            continue
        weighted = True
        if cell_terms is not None:
            if cell_part is None:
                cell_part = xp.zeros(shape, dtype=xp.complex128)
            cell_part[cell_terms[0]] += objective.weight * cell_terms[1]
        for face_index, index, face_values in face_terms:
            if face_parts[face_index] is None:
                face_parts[face_index] = xp.zeros(shape, dtype=xp.complex128)
            face_parts[face_index][index] += objective.weight * face_values
    return total, cell_part, face_parts, weighted


def adjoint_source(physics, cell_part, face_parts, wall_rows):
    """Flat complex128 adjoint source g = c + D_h^T (scale W f) (hz eps_xy: - D_h'^T X^T (scale f)) of a filled-solution
    cotangent (None parts = 0), folded through the wall-row fill onto the solved unknowns."""
    system = physics.system
    shape = physics.solution.shape
    xp = physics.domain.xp
    source = xp.zeros(shape, dtype=xp.complex128) if cell_part is None else cell_part.astype(xp.complex128, copy=True)
    for face_index, face_part in enumerate(face_parts):
        if face_part is not None:   # g += D_h^T (scale W dJ/dt): the face field is linear in u
            difference, scale, weights = _face_operator(system, face_index)
            scaled_part = face_part * scale
            source += (difference.T @ (scaled_part * weights).ravel()).reshape(shape)
            if system.off_diagonal is not None:   # E_x -= scale X_yx dx_h u (hi-y), E_y -= scale X_xy dy_h u (hi-x)
                other_difference = system.ops.dx_h if face_index == 0 else system.ops.dy_h
                coupling = system.off_diagonal[face_index]
                source -= (other_difference.T @ (coupling.T @ scaled_part.ravel())).reshape(shape)
            del scaled_part
    _fold_filled_rows(source, wall_rows, system.pec_cells)   # the fixed unknowns (hz conformal: not the live cut cells)
    return source.ravel()


def _eta_cotangents(physics, system, x_from_y_pairs, y_from_x_pairs):
    """complex128 (nx, ny) (h_xy, h_yx) with dJ = 2 Re(h_xy d eta_xy + h_yx d eta_yx) per cell: sums of p^T dX q over
    the (p, q) face pairs of the map onto the hi-y faces (E_x from D_y, eta_xy: p hi-y, q hi-x faces) and onto the hi-x
    faces (E_y from D_x, eta_yx: p hi-x, q hi-y), X = keep F diag(eta) C keep (operators)."""
    grid = physics.domain.grid
    xp = physics.domain.xp
    shape = (grid.nx, grid.ny)
    periodic = (system.periodic_x, system.periodic_y)
    centre_x, centre_y, face_x, face_y = off_diagonal_mean_maps(grid_cell_widths(grid), periodic,
                                                                physics.lower_wrap_factors, xp=xp)
    keep_x, keep_y = active_coupling_faces(system.weight_hi_x_faces, system.weight_hi_y_faces, *periodic)
    cotangents = []
    for pairs, p_keep, q_keep, face_map, centre_map in ((y_from_x_pairs, keep_y, keep_x, face_y, centre_x),
                                                        (x_from_y_pairs, keep_x, keep_y, face_x, centre_y)):
        eta_cotangent = xp.zeros(shape, dtype=xp.complex128)
        for p_faces, q_faces in pairs:
            eta_cotangent += ((face_map.T @ (p_faces * p_keep).ravel())
                              * (centre_map @ (q_faces * q_keep).ravel())).reshape(shape)
        cotangents.append(eta_cotangent)
    return tuple(cotangents)


def _assembled_xy_cells(physics, wall_rows, shape):
    """float64 (nx, ny) 1 where the assembly keeps eps_xy, 0 in PEC cells and the outer two rows of wall / mirror faces
    (FDFDPhysics.assembly_eps_xy)."""
    xp = physics.domain.xp
    kept = xp.ones(shape, dtype=xp.float64)
    if physics.pec_cells is not None:
        xp.copyto(kept, 0.0, where=physics.pec_cells)
    for axis, outer, inner, _, _ in wall_rows:
        cell_row(kept, axis, outer)[...] = 0.0
        cell_row(kept, axis, inner)[...] = 0.0
    return kept


def permittivity_gradients(physics, adjoint, wall_rows, face_currents=None, face_cotangents=None,
                           off_diagonal=False):
    """{array: float64 (nx, ny) dJ/d eps} = -2 Re(lam^T dA u) for the adjoint lam (nx, ny); hz options: face_currents
    whose rhs W J is differentiated, face_cotangents of face fields (dt at fixed u), off_diagonal adds 'eps_xy'; design
    regions between two materials on the grid add MIXTURE_GRADIENT (design_mixture)."""
    system = physics.system
    grid = physics.domain.grid
    shape = (grid.nx, grid.ny)
    forward = physics.solution.copy()   # the solved unknowns: outer wall rows back to 0
    for axis, outer, _, _, _ in wall_rows:
        cell_row(forward, axis, outer)[...] = 0
    smoothing = physics.subpixel_smoothing
    materials = physics.domain.materials
    if system.polarization == 'ez':
        cotangent = (-(system.omega / C0) ** 2) * (adjoint * forward)
        if physics.loss_tangent != 0.0:   # the operator holds (1 - j tan) eps
            cotangent *= 1.0 - 1j * physics.loss_tangent
        gradient, smoothing_part = 2.0 * cotangent.real, {}
        if smoothing is not None:   # the interface cells hold the averaged eps of their two materials' cells
            smoothing_part['eps_r'] = smoothing.delta_transpose('cells', cotangent, materials, system.omega)
            gradient += 2.0 * smoothing_part['eps_r'].real
        return _with_mixtures({'eps_r': gradient}, materials, {'eps_r': cotangent}, smoothing_part, system.omega)
    image_signs = physics.domain.xp.zeros(shape, dtype=np.complex128)
    for axis, outer, _, _, sign in wall_rows:
        cell_row(image_signs, axis, outer)[...] = sign
    flat_adjoint, flat_forward = adjoint.ravel(), forward.ravel()
    flat_product, flat_signs = (adjoint * forward).ravel(), image_signs.ravel()
    ops = system.ops
    cell_dx, cell_dy = grid_cell_widths(grid)
    currents = (None, None) if face_currents is None else face_currents
    cotangents = (None, None) if face_cotangents is None else face_cotangents
    # t = scale (W c - X c') of the filled solution's face curls c (incl. every source's face currents)
    full_curls = physics.face_curls() if any(part is not None for part in cotangents) else (None, None)
    coupled = off_diagonal or system.off_diagonal is not None
    along_cotangents = []   # complex cell cotangents of eps_xx - eps_xy^2 / eps_yy (E_x), eps_yy - eps_xy^2 / eps_xx
    residual_pieces, cotangent_pieces = [], []   # per face set: (D_e^T lam, curl), (-scale f or None, full curl)
    smoothing_parts = []   # per face set: cell cotangent of eps_xx / eps_yy through the subpixel deltas
    # (D_e, D_h, face weights V, axis, periodic, widths, face current (sign as in face_curls), face index): eps_xx
    # sets the hi-y (E_x) faces, eps_yy the hi-x
    fractions = (None, None) if system.face_fractions is None else system.face_fractions   # (hi-x, hi-y)
    for d_e, d_h, weights, axis, periodic, widths, current, index, fraction in (
            (ops.dy_e, ops.dy_h, system.weight_hi_y_faces, 1, system.periodic_y, cell_dy, currents[0], 0, fractions[1]),
            (ops.dx_e, ops.dx_h, system.weight_hi_x_faces, 0, system.periodic_x, cell_dx,
             None if currents[1] is None else -currents[1], 1, fractions[0])):
        d_e_transposed = d_e.T
        curl = d_h @ flat_forward
        if current is not None:   # A u - b holds D_e W (D_h u +- J): the rhs face currents see W (and X) as well
            curl = curl + current.ravel()
        adjoint_curl = d_e_transposed @ flat_adjoint
        face_term = adjoint_curl * curl
        if wall_rows:   # the image-sign fold of the wall rows (s = 0 without walls: two SpMVs saved)
            face_term += (d_e_transposed @ flat_product) * (d_h @ flat_signs)
        face_term = face_term.reshape(shape) * weights * weights   # dJ/d eps_face = 2 Re(face_term) per face
        if fraction is not None:   # conformal PEC: the operator (not the face fields) holds W l / L
            face_term *= fraction
        scaled_cotangent = None
        if cotangents[index] is not None:   # dJ = 2 Re(f scale c dW), dW = -W^2 d eps_face
            scaled_cotangent = cotangents[index] * _face_operator(system, index)[1]
            face_term -= scaled_cotangent * full_curls[index] * weights * weights
        if physics.loss_tangent != 0.0:   # the faces hold (1 - j tan) eps_face
            face_term *= 1.0 - 1j * physics.loss_tangent
        along_cotangents.append(_face_average_transpose(face_term, axis, periodic, widths))
        if smoothing is not None:   # interface faces: averaged eps_xx / eps_yy of their two materials' cells
            smoothing_parts.append(smoothing.delta_transpose('faces_y' if index == 0 else 'faces_x', face_term,
                                                             materials, system.omega))
        del face_term
        if coupled:
            residual_pieces.append((adjoint_curl.reshape(shape), curl.reshape(shape)))
            cotangent_pieces.append((None if scaled_cotangent is None else -scaled_cotangent, full_curls[index]))
    along_xx, along_yy = along_cotangents
    if not coupled:
        gradients = _with_smoothing({'eps_xx': 2.0 * along_xx.real, 'eps_yy': 2.0 * along_yy.real}, smoothing_parts)
        return _with_mixtures(gradients, materials, {'eps_xx': along_xx, 'eps_yy': along_yy},
                              dict(zip(('eps_xx', 'eps_yy'), smoothing_parts)), system.omega)
    # dJ = -2 Re(lam^T dA u) holds +2 Re((D_e^T lam)^T dX curl); t holds -scale dX c': pair p and q of each X
    x_from_y_pairs = [(residual_pieces[1][0], residual_pieces[0][1])]
    y_from_x_pairs = [(residual_pieces[0][0], residual_pieces[1][1])]
    if cotangent_pieces[1][0] is not None:
        x_from_y_pairs.append((cotangent_pieces[1][0], cotangent_pieces[0][1]))
    if cotangent_pieces[0][0] is not None:
        y_from_x_pairs.append((cotangent_pieces[0][0], cotangent_pieces[1][1]))
    del residual_pieces, cotangent_pieces
    cotangent_xy, cotangent_yx = _eta_cotangents(physics, system, x_from_y_pairs, y_from_x_pairs)
    del x_from_y_pairs, y_from_x_pairs
    # the cell eps live on the host (HarmonicSystem): one upload of 2 x 16 B per cell per gradient, coupled systems only
    xp = physics.domain.xp
    eps_xx, eps_yy, eps_xy = xp.asarray(system.cell_eps_xx), xp.asarray(system.cell_eps_yy), system.cell_eps_xy
    gyration = system.cell_gyration
    if eps_xy is None and gyration is None:
        # eps_xy = g = 0: the diagonal terms decouple, d eta_xy / d eps_xy = d eta_yx / d eps_xy = -1 / (eps_xx eps_yy)
        cotangent_xx, cotangent_yy = along_xx, along_yy
        xy_cotangent = -(cotangent_xy + cotangent_yx) / (eps_xx * eps_yy)
    else:
        # entries c+ = eps_xy + j g (eta_xy = -c+ / det), c- = eps_xy - j g, q = c+ c- = eps_xy^2 + g^2, det = eps_xx
        # eps_yy - q; along_x = eps_xx - q / eps_yy, along_y = eps_yy - q / eps_xx; g held fixed
        xy_entry, yx_entry = off_diagonal_entries(eps_xy, gyration, xp=physics.domain.xp)
        product = xy_entry * yx_entry
        determinant = eps_xx * eps_yy - product
        determinant_squared = determinant * determinant
        # d eta_xy / d eps_xx = c+ eps_yy / det^2 (eta_yx alike with c-)
        eta_share = (cotangent_xy * xy_entry + cotangent_yx * yx_entry) / determinant_squared
        cotangent_xx = along_xx + along_yy * product / (eps_xx * eps_xx) + eta_share * eps_yy
        cotangent_yy = along_yy + along_xx * product / (eps_yy * eps_yy) + eta_share * eps_xx
        real_xy = 0.0 if eps_xy is None else eps_xy   # dq / d eps_xy = 2 eps_xy
        xy_cotangent = (-2.0 * real_xy * (along_xx / eps_yy + along_yy / eps_xx)
                        - (cotangent_xy * (determinant + 2.0 * real_xy * xy_entry)
                           + cotangent_yx * (determinant + 2.0 * real_xy * yx_entry)) / determinant_squared)
        del xy_entry, yx_entry, product, determinant, determinant_squared, eta_share
    gradients = {'eps_xx': 2.0 * cotangent_xx.real, 'eps_yy': 2.0 * cotangent_yy.real}
    if off_diagonal:
        gradients['eps_xy'] = 2.0 * xy_cotangent.real * _assembled_xy_cells(physics, wall_rows, shape)
    return _with_mixtures(_with_smoothing(gradients, smoothing_parts), materials,
                          {'eps_xx': cotangent_xx, 'eps_yy': cotangent_yy},
                          dict(zip(('eps_xx', 'eps_yy'), smoothing_parts)), system.omega)


def _with_smoothing(gradients, smoothing_parts):
    """gradients with 2 Re of the subpixel-delta cotangents (eps_xx, eps_yy order; none without smoothing) added."""
    for name, part in zip(('eps_xx', 'eps_yy'), smoothing_parts):
        gradients[name] = gradients[name] + 2.0 * part.real
    return gradients


def _with_mixtures(gradients, materials, cotangents, smoothing_parts, omega):
    """gradients, with dJ/d share when a design region on the grid mixes two materials."""
    if materials.design_mixtures:
        gradients[MIXTURE_GRADIENT] = mixture_gradient(materials, cotangents, smoothing_parts, omega)
    return gradients


def sensitivity_density(domain, gradients):
    """float32 (nx, ny) sum of the cell permittivity gradients per cell area [W/m^3] (the eps_sensitivity field)."""
    widths_x, widths_y = domain.cell_widths()
    cell_areas = domain.xp.asarray(np.outer(widths_x, widths_y))
    return (sum(values for name, values in gradients.items() if name != MIXTURE_GRADIENT) / cell_areas).astype(DTYPE)


def _summed_face_currents(physics):
    """(J_x on hi-y, J_y on hi-x faces) summed over the sources with face currents (as FDFDPhysics.face_curls adds
    them; a None part = none), None without any."""
    totals = [None, None]
    for source in physics.sources:
        if not hasattr(source, 'face_currents'):
            continue
        for index, part in enumerate(source.face_currents(physics, physics.system)):
            if part is not None:
                totals[index] = part if totals[index] is None else totals[index] + part
    return None if all(part is None for part in totals) else tuple(totals)


def gradient_arrays(physics) -> tuple:
    """Names of the cell_gradients of a 2D FDFD sensitivity (an FDFDPhysics or NLFD physics)."""
    return (*physics.permittivity_arrays, *((MIXTURE_GRADIENT,) if physics.domain.materials.design_mixtures else ()))


def eps_sensitivity(physics, wall_rows) -> EpsSensitivity:
    """EpsSensitivity of the objective monitors of an FDFDPhysics at its last solve (wall_rows = its outer wall rows; hz
    also dJ/d eps_xy); one physics.solve_adjoint unless every weight is 0."""
    grid = physics.domain.grid
    xp = physics.domain.xp
    shape = (grid.nx, grid.ny)
    objectives = [monitor for monitor in physics.monitors if is_objective(monitor)]
    system = physics.system
    hz = physics.polarization == 'hz'
    if not objectives or physics.solution is None or system is None:
        return EpsSensitivity(0.0, None, {}, xp.zeros(shape, dtype=DTYPE))
    total, cell_part, face_parts, weighted = objective_cotangents(physics)
    if not weighted:
        return EpsSensitivity(total, float(system.omega), {name: xp.zeros(shape, dtype=xp.float64)
                                                           for name in gradient_arrays(physics)},
                              xp.zeros(shape, dtype=DTYPE), xp.zeros(shape, dtype=DTYPE) if hz else None)
    source = adjoint_source(physics, cell_part, face_parts, wall_rows)
    del cell_part
    adjoint = physics.solve_adjoint(source).reshape(shape)
    del source
    # hz: the objective face fields t = scale V (D u + J) and the rhs D_e V J of face-current sources depend on eps
    # through V as well (ez face fields read mu only)
    gradients = permittivity_gradients(physics, adjoint, wall_rows,
                                       face_currents=_summed_face_currents(physics) if hz else None,
                                       face_cotangents=face_parts if hz else None, off_diagonal=hz)
    del face_parts
    off_diagonal_gradient = gradients.pop('eps_xy', None)
    off_diagonal_density = (None if off_diagonal_gradient is None
                            else sensitivity_density(physics.domain, {'eps_xy': off_diagonal_gradient}))
    del off_diagonal_gradient
    return EpsSensitivity(total, float(system.omega), gradients, sensitivity_density(physics.domain, gradients),
                          off_diagonal_density)
