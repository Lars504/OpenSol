"""Vector line-mode ports of the body-of-revolution FDFD (em_fdfd_bor, symmetry 2.3): guided modes ~ exp(-j beta z) of a
z = const line (from the axis or annular), the one-sided mode source, the mode monitor and results; host numpy / scipy."""
# Slices: slice s = E_r (edge k, row s), u (cell i, row s), E_z (cell i, z-edge s = the lo edge of row s), so the BOR
# operator of a z-invariant section on uniform rows (width h) is block tridiagonal over slices, A_- X_{s-1} + A_0 X_s +
# A_+ X_{s+1} = 0 with A_+ = A_-^T (complex symmetric operator). The blocks are slice 1 of assemble_bor on a three-row
# strip of the line cells (pec z ends; the line's own r end), so a mode is an exact discrete solution of the 2D operator
# of a straight guide. Modes X_s = psi^s X, psi = exp(-j beta h): (A_- + psi A_0 + psi^2 A_+) X = 0, linearised and
# solved by shift-invert ARPACK near psi of the largest line index. Mirror z -> -z: the backward partner of X is
# (E_r, u, -psi E_z) at 1 / psi. Power toward +z between slices s, s+1: pi / (omega mu0) Im(X_s^H A_+ X_{s+1})
# (body_of_revolution.box_flux, exact); modes carry 1 W. Reciprocity form W(G, F) = G_s^T A_+ F_{s+1} - G_{s+1}^T A_-
# F_s: independent of s for source-free solutions, 0 between modes unless partners, so a_+ = W(F_-, F) / W(F_-, F_+)
# and a_- = W(F_+, F) / W(F_+, F_-) from the field on slices q, q+1. Source (one-sided TFSF as fdfd_ports): b = A (Q u)
# - Q (A u), Q = slices >= q (positive) or <= q (negative), u = the incident field on the two slices across the
# interface (slice_tfsf_rhs: the one TFSF writer of the BOR sources, mode_source_rhs and bor_focused_beam); its power
# toward the launch direction is pi / (omega mu0) Im(u_up^H (A u_q)_up) (slice_interface_power: the X_s^H A_+ X_{s+1}
# form toward +z, its transpose toward -z; exact while the coupling blocks are real: lossless mu, no PML stretch).
# Port lines start on the axis or at an inner cell edge (annular: the strip cells below it are PEC, so the
# start is a pec wall there and the line keys of those cells drop out); an end on the last window cell continues
# through the r_hi cpml (or ends on its pec / pmc wall), an end inside the domain is a pec wall on that cell edge. A
# metal end is exact when the model's cells beyond it are PEC too (e.g. the inner conductor of a coaxial guide).
# Vertical (r = const) ports are not possible this way: the operator is not invariant along r (the metric), so there
# is no psi^s ansatz; they would need per-radius block recurrences (discrete Hankel waves of the z slab modes).
import cmath
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, MU0
from ...solvers.arpack_shift_invert import (MAX_RESTARTS, ArpackShiftInvertSolver, arnoldi_basis_size, arpack_start,
                                            device_arnoldi_fits, guarded_start_vector, host_blas_limit)
from ...solvers.sparse_direct import factorize_host
from .body_of_revolution import _WALL_KINDS, BORMaterials, _full_offsets, assemble_bor
from .boundaries import BCType, BoundaryConfig
from .results import _DIRECTIONS, _MODE_TABLE_COLUMNS, _MODE_TABLE_UNITS, mode_power_series

_STRIP_ROWS = 3
_TARGET_INDEX_MARGIN = 1e-4     # shift at (1 + this) x the largest line index: never exactly on a mode
_PML_MODE_FRACTION = 0.5        # modes with more of their |X|^2 V on PML-stretched line points are dropped
_EDGE_FIELD_WARN = 1e-2         # mode |field| at a metal (truncated) line end above this share of its peak: warning
_THETA_FLOOR = 1e-12
# a search that stops before every pair is at machine precision (_line_eigenpairs): a pair is a mode up to the first
# relative residual, its power and PML share are judged up to the second
_SETTLED_RESIDUAL = 1e-10
_JUDGED_RESIDUAL = 1e-3
_NAMED_WAVES = 5                # unsettled waves a warning lists
_START_VECTOR_SEED = 11
_UNIFORM_TOLERANCE = 1e-2       # relative row-width change around a port line before the warning
_MATERIAL_TOLERANCE = 1e-9      # relative eps / mu change between the port rows before the warning
_GROUP_RELATIVE_STEP = 1e-4     # omega (1 -+ this): eps of the material dispersion in n_group
_DB_PER_CM = 0.2 / math.log(10.0)   # loss_db_per_cm = -_DB_PER_CM x Im beta [1/m] (power ~ exp(2 Im beta z))
_CPML_ATTRIBUTES = ('cpml_npml', 'cpml_order', 'cpml_sigma_factor', 'cpml_kappa_max', 'cpml_alpha_max')
_COMPONENT_CODES = {'E_r': 0, 'u': 1, 'E_z': 2}


@dataclass(frozen=True, eq=False)
class PortMode:
    """One guided mode: psi = exp(-j beta h) per row, beta [1/m], n_eff, complex slice vector carrying 1 W toward +z,
    its backward partner (1 W toward -z), share of |X|^2 V in PML points, |X| at a metal line end / peak, n_group."""
    psi: complex
    beta: complex
    n_eff: complex
    vector: np.ndarray
    backward: np.ndarray
    pml_fraction: float
    edge_field: float
    n_group: float


@dataclass(frozen=True, eq=False)
class PortModes:
    """Guided modes of one port line at one omega (descending Re n_eff): slice keys (component codes 0 E_r / 1 u / 2
    E_z, radial index), strip blocks A_- (lower), A_+ (upper), row width h [m], line end cell n_line, first line cell
    start (> 0: annular, metal inner end), truncated (metal outer end), the three-row strip BORSystem, unsettled
    ((n_eff, relative residual) of forward waves the search left inaccurate: unsettled_warning)."""
    omega: float
    azimuthal_order: int
    row_width: float
    n_line: int
    start: int
    truncated: bool
    codes: np.ndarray
    indices: np.ndarray
    lower: object
    upper: object
    modes: list
    strip: object = None
    unsettled: tuple = ()


def _full_indices(shape, codes, indices, slice_index):
    """Full E-vector indices of the slice keys at slice `slice_index` on an (nr, nz) grid."""
    nr, nz = shape
    n_er, n_u, _ = _full_offsets(shape)
    return np.where(codes == 0, indices * nz + slice_index,
                    np.where(codes == 1, n_er + indices * nz + slice_index,
                             n_er + n_u + indices * (nz + 1) + slice_index))


def full_slice_indices(shape, port_modes, slice_index):
    """Full E-vector indices on an (nr, nz) grid of the port's slice keys at slice `slice_index`."""
    return _full_indices(shape, port_modes.codes, port_modes.indices, slice_index)


def _inverse_index(system):
    """int (full_size,) active position of every full E-vector point, -1 when inactive."""
    inverse = np.full(system.full_size, -1, dtype=np.int64)
    inverse[system.unknown_index] = np.arange(system.n_unknowns)
    return inverse


def line_keys(n_line):
    """(codes, indices) int64 slice keys of a line over the r cells [0, n_line) from the axis: E_r on the edges 0 ..
    n_line (code 0), then u (code 1) and E_z (code 2) of the cells 0 .. n_line - 1."""
    n_line = int(n_line)
    codes = np.concatenate((np.zeros(n_line + 1, dtype=np.int64), np.ones(n_line, dtype=np.int64),
                            np.full(n_line, 2, dtype=np.int64)))
    indices = np.concatenate((np.arange(n_line + 1), np.arange(n_line), np.arange(n_line)))
    return codes, indices


def key_positions(system, codes, indices, slice_index):
    """int (n_s,) active positions in `system` of slice keys (codes, indices) at slice `slice_index` (-1: inactive
    there, e.g. the axis E_r at |m| >= 1 or a PEC point); ValueError for a slice or key outside the grid."""
    if not 0 <= slice_index < system.shape[1]:
        raise ValueError(f'slice {slice_index} is outside the {system.shape[1]} z rows')
    if np.any(indices[codes == 0] > system.shape[0]) or np.any(indices[codes != 0] >= system.shape[0]):
        raise ValueError(f'slice keys reach beyond the {system.shape[0]} r cells of the grid')
    return _inverse_index(system)[_full_indices(system.shape, codes, indices, slice_index)]


def slice_positions(system, port_modes, slice_index):
    """int (n_s,) active positions in `system` of the port's slice keys at slice `slice_index` (-1: inactive there)."""
    if not 0 <= slice_index < system.shape[1]:
        raise ValueError(f'port slice {slice_index} is outside the {system.shape[1]} z rows')
    if port_modes.n_line > system.shape[0]:
        raise ValueError(f'port line of {port_modes.n_line} r cells exceeds the {system.shape[0]} grid cells')
    return key_positions(system, port_modes.codes, port_modes.indices, slice_index)


def unknown_slices(system):
    """int (n,) slice of every active unknown (row of E_r / u, z-edge of E_z)."""
    nr, nz = system.shape
    n_er, n_u, _ = _full_offsets(system.shape)
    full = system.unknown_index
    return np.where(full < n_er, full % nz, np.where(full < n_er + n_u, (full - n_er) % nz,
                                                      (full - n_er - n_u) % (nz + 1)))


def _target_index(line_materials, n_window):
    """Largest Re sqrt(eps_c mu) over the components of the non-PEC window cells of the line."""
    keep = ~np.asarray(line_materials.pec[:n_window, 0], dtype=bool)
    if not np.any(keep):
        raise ValueError('port line: every window cell of the line is PEC, so it guides no mode')
    mu = line_materials.mu[:n_window, 0][keep]
    return max(float(np.max(np.sqrt(line_materials.component(name)[:n_window, 0][keep] * mu).real))
               for name in ('r', 'phi', 'z'))


def _line_eigenpairs(linear_operator, n_wanted, start_vector):
    """(theta, vectors, relative residuals) of the n_wanted largest-|theta| pairs of the line's map. Residuals 0: every
    pair met ARPACK's test at machine precision. When ARPACK stops at MAX_RESTARTS, a Krylov-Schur search with twice the
    basis (small lines: the dense matrix) starts afresh; where that stops too, all n_wanted Ritz pairs come back with
    their residuals, so that the caller can name what is missing (ARPACK drops those pairs without a word)."""
    import scipy.sparse.linalg
    size = int(start_vector.size)
    try:
        with host_blas_limit(size):   # E6 (a SuperLU factor: factorize_host)
            theta, vectors = scipy.sparse.linalg.eigs(linear_operator, k=n_wanted, which='LM', maxiter=MAX_RESTARTS,
                                                      **arpack_start(size, start_vector, np.complex128))
        return np.asarray(theta, dtype=np.complex128), vectors, np.zeros(np.size(theta))
    except scipy.sparse.linalg.ArpackNoConvergence:
        pass
    basis_size = 2 * arnoldi_basis_size(n_wanted, size)
    if not device_arnoldi_fits(size, basis_size):
        basis_size = size
    theta, vectors, _, converged, state = ArpackShiftInvertSolver().eigs_host(
        linear_operator.matvec, size, n_wanted, start_vector, default_basis=basis_size)
    if converged:
        return np.asarray(theta, dtype=np.complex128), vectors, np.zeros(np.size(theta))
    basis, hessenberg = state
    basis_size = hessenberg.shape[1]
    theta, ritz = np.linalg.eig(hessenberg[:basis_size])
    nearest = np.argsort(-np.abs(theta), kind='stable')[:n_wanted]
    theta, ritz = theta[nearest], ritz[:, nearest]
    residuals = np.abs(hessenberg[basis_size] @ ritz) / np.maximum(np.abs(theta), np.finfo(np.float64).tiny)
    return theta, basis[:basis_size].T @ ritz, residuals


def solve_port_modes(dr_cells, row_width, end_kind, boundary_config, pml_dx, line_materials, omega, azimuthal_order,
                     n_modes, n_window, truncated=False, start=0, previous=None, dispersion=None):
    """PortModes of a line over r cells [start, len(dr_cells)) (dr_cells from the axis; start > 0: annular, the
    cells below are PEC) with materials BORMaterials (n, 1) (the line row from the axis), end 'cpml' (boundary_config's
    grading) | 'pec' | 'pmc', rows of width row_width [m]; up to n_modes modes, the PML share over the first n_window
    cells; previous: an earlier PortModes of the line whose modes ([X; psi X] summed, a random share added) start
    ARPACK when their slice keys fit (E5), else a seeded random start; dispersion: (relative step, line materials at
    omega (1 - step), at omega (1 + step)) puts the material dispersion of eps into n_group."""
    import scipy.sparse
    import scipy.sparse.linalg
    dr_cells = np.asarray(dr_cells, dtype=np.float64)
    n_line, row_width, omega, start = dr_cells.size, float(row_width), float(omega), int(start)
    if end_kind not in ('cpml', 'pec', 'pmc'):
        raise ValueError(f"port line end must be 'cpml', 'pec' or 'pmc', got {end_kind!r}")
    if not 0 <= start < n_line:
        raise ValueError(f'port line start cell {start} must lie inside its {n_line} r cells')
    inner_backed = bool(np.all(np.asarray(line_materials.pec, dtype=bool)[:start]))   # PEC in the model below start
    if start > 0:   # the annular line's inner end: a pec wall on the edge of cell `start`
        inner_pec = np.asarray(line_materials.pec, dtype=bool).copy()
        inner_pec[:start] = True
        line_materials = BORMaterials(eps=line_materials.eps, mu=line_materials.mu, pec=inner_pec,
                                      eps_rr=line_materials.eps_rr, eps_zz=line_materials.eps_zz)
    strip_config = BoundaryConfig(x_lo='pmc', x_hi=end_kind, y_lo='pec', y_hi='pec')
    if end_kind == 'cpml':
        for name in _CPML_ATTRIBUTES:
            setattr(strip_config, name, getattr(boundary_config, name))

    def rows(values):
        return None if values is None else np.repeat(np.asarray(values)[:, :1], _STRIP_ROWS, axis=1)

    def strip_of(materials):   # the PML stretch and PEC cells always those at omega
        strip_materials = BORMaterials(eps=rows(materials.eps), mu=rows(materials.mu), pec=rows(line_materials.pec),
                                       eps_rr=rows(materials.eps_rr), eps_zz=rows(materials.eps_zz))
        return assemble_bor((dr_cells, np.full(_STRIP_ROWS, row_width)), strip_config, pml_dx, strip_materials,
                            omega, azimuthal_order, window=(slice(0, int(n_window)), slice(0, _STRIP_ROWS)))

    strip = strip_of(line_materials)
    codes, indices = line_keys(n_line)
    inverse = _inverse_index(strip)
    positions = [inverse[_full_indices(strip.shape, codes, indices, s)] for s in range(_STRIP_ROWS)]
    keep = positions[1] >= 0
    if np.any(positions[0][keep] < 0) or np.any(positions[2][keep] < 0):
        raise ValueError('port strip: the active unknowns differ between rows (internal layout error)')
    codes, indices = codes[keep], indices[keep]
    lower_cols, centre, upper_cols = (position[keep] for position in positions)
    operator_rows = strip.operator.tocsr()[centre]
    lower = operator_rows[:, lower_cols].tocsr()
    middle = operator_rows[:, centre].tocsr()
    upper = operator_rows[:, upper_cols].tocsr()
    n_slice = int(centre.size)
    if n_slice < 2:
        raise ValueError(f'port line: only {n_slice} unknowns per row remain outside PEC and the axis rules')

    k0 = omega / C0
    shift = cmath.exp(-1j * k0 * _target_index(line_materials, int(n_window)) * (1.0 + _TARGET_INDEX_MARGIN)
                      * row_width)
    identity = scipy.sparse.identity(n_slice, dtype=np.complex128, format='csr')
    pencil_a = scipy.sparse.bmat([[None, identity], [-lower, -middle]], format='csc')
    pencil_b = scipy.sparse.bmat([[identity, None], [None, upper]], format='csc')
    factor = factorize_host(pencil_a - shift * pencil_b)
    linear_operator = scipy.sparse.linalg.LinearOperator(
        (2 * n_slice, 2 * n_slice), matvec=lambda vector: factor.solve_host(pencil_b @ vector), dtype=np.complex128)
    n_wanted = max(1, min(2 * int(n_modes) + 8, 2 * n_slice - 2))
    start_vector = None
    if previous is not None and previous.modes and np.array_equal(previous.codes, codes) and np.array_equal(
            previous.indices, indices):   # linearised eigenvectors [X; psi X] of the earlier solve's modes
        start_vector = guarded_start_vector(sum(np.concatenate((mode.vector, mode.psi * mode.vector))
                                                for mode in previous.modes), _START_VECTOR_SEED)
    if start_vector is None:
        random = np.random.default_rng(_START_VECTOR_SEED)
        start_vector = random.standard_normal(2 * n_slice) + 1j * random.standard_normal(2 * n_slice)
    theta, vectors, residuals = _line_eigenpairs(linear_operator, n_wanted, start_vector)
    usable = np.isfinite(theta) & (np.abs(theta) > _THETA_FLOOR * float(np.max(np.abs(theta), initial=0.0)))

    # d(omega^2 mass)/d omega of the pencil term -psi (omega / C0)^2 mass: 2 omega mass, or with dispersion the central
    # difference of omega^2 mass(eps(omega)) (mu and the PML stretch held at omega)
    mass_slope = 2.0 * omega * strip.mass[centre]
    if dispersion is not None:
        relative_step, below, above = dispersion
        relative_step = float(relative_step)
        if not 0.0 < relative_step < 1.0:
            raise ValueError(f'dispersion relative step must be in (0, 1), got {relative_step!r}')
        omega_below, omega_above = omega * (1.0 - relative_step), omega * (1.0 + relative_step)
        mass_below, mass_above = (strip_of(materials).mass[centre] for materials in (below, above))
        mass_slope = ((omega_above ** 2 * mass_above - omega_below ** 2 * mass_below)
                      / (omega_above - omega_below))
    weights = strip.energy_weights[centre]
    outside = ~strip.in_window[centre]
    end_points = indices >= n_line - 1   # next to the outer end; and next to an inner metal end the model lacks
    if not inner_backed:
        end_points |= indices <= start
    power_scale = math.pi / (omega * MU0)
    modes, unsettled = [], []
    for column in np.flatnonzero(usable):
        psi, residual = complex(shift + 1.0 / theta[column]), float(residuals[column])
        if not (cmath.phase(psi) < 0.0 and abs(psi) <= 1.0 + 1e-9 + residual):   # forward, not growing
            continue
        beta = complex(-cmath.phase(psi), math.log(abs(psi))) / row_width
        if residual > _JUDGED_RESIDUAL:   # its vector says nothing about power and PML share
            unsettled.append((beta / k0, residual))
            continue
        vector = np.asarray(vectors[:n_slice, column], dtype=np.complex128)
        power = power_scale * float((psi * np.vdot(vector, upper @ vector)).imag)
        if not power > 0.0:
            continue
        vector = vector / math.sqrt(power)
        peak = int(np.argmax(np.abs(vector)))
        vector = vector * (abs(vector[peak]) / vector[peak])
        backward = vector.copy()
        backward[codes == 2] *= -psi
        energy = np.abs(vector) ** 2 * weights
        fraction = float(np.sum(energy[outside]) / np.sum(energy)) if np.sum(energy) > 0.0 else 1.0
        if fraction > _PML_MODE_FRACTION:
            continue
        if residual > _SETTLED_RESIDUAL:
            unsettled.append((beta / k0, residual))
            continue
        # n_group: Hellmann-Feynman on the pencil, left vector = the backward partner; only the mass term depends on
        # omega here (mass_slope: material dispersion when given; the PML stretch held at omega)
        d_pencil_d_psi = middle @ vector + 2.0 * psi * (upper @ vector)
        d_pencil_d_omega = -psi / C0 ** 2 * mass_slope * vector
        d_psi = -(backward @ d_pencil_d_omega) / (backward @ d_pencil_d_psi)
        n_group = float((C0 * 1j * d_psi / (row_width * psi)).real)
        edge_field = float(np.max(np.abs(vector[end_points])) / np.max(np.abs(vector)))
        modes.append(PortMode(psi=psi, beta=beta, n_eff=beta / k0, vector=vector, backward=backward,
                              pml_fraction=fraction, edge_field=edge_field, n_group=n_group))
    modes.sort(key=lambda mode: -mode.n_eff.real)
    return PortModes(omega=omega, azimuthal_order=int(azimuthal_order), row_width=row_width, n_line=n_line,
                     start=start, truncated=bool(truncated) or not inner_backed, codes=codes, indices=indices,
                     lower=lower, upper=upper, modes=modes[:max(int(n_modes), 1)], strip=strip,
                     unsettled=tuple(sorted(unsettled, key=lambda entry: -entry[0].real)))


def mode_source_rhs(system, port_modes, mode, row, direction, amplitude):
    """Active rhs (complex128 (n,)) launching `amplitude` x the 1 W mode from line row `row` toward +z ('positive':
    total field on slices >= row) or -z ('negative': slices <= row); one-sided TFSF of the module header."""
    if direction not in _DIRECTIONS:
        raise ValueError(f'mode source direction must be one of {_DIRECTIONS}, got {direction!r}')
    positive = direction == 'positive'
    upstream = row - 1 if positive else row + 1
    vector = mode.vector if positive else mode.backward
    return slice_tfsf_rhs(system, row, direction, slice_positions(system, port_modes, row), amplitude * vector,
                          slice_positions(system, port_modes, upstream),
                          amplitude * vector / mode.psi)   # one slice upstream: 1 / psi


def slice_tfsf_rhs(system, row, direction, line_positions, line_values, upstream_positions, upstream_values):
    """Active rhs (complex128 (n,)) of a one-sided TFSF interface between z slices (module header): incident values on
    the slice keys of slice `row` (the first total-field slice) and of its upstream neighbour (row - 1 'positive', row
    + 1 'negative'), keys at position -1 (inactive) skipped; b = A (Q u) - Q (A u), Q = the slices >= row ('positive')
    or <= row. Two operator products; nonzero on the two slices only (the operator is block tridiagonal in slices)."""
    if direction not in _DIRECTIONS:
        raise ValueError(f'TFSF direction must be one of {_DIRECTIONS}, got {direction!r}')
    incident = np.zeros(system.n_unknowns, dtype=np.complex128)
    keep = line_positions >= 0
    incident[line_positions[keep]] = line_values[keep]
    inside_product = system.operator @ incident
    keep = upstream_positions >= 0
    incident[upstream_positions[keep]] = upstream_values[keep]
    slices = unknown_slices(system)
    total_field = slices >= row if direction == 'positive' else slices <= row
    return inside_product - total_field * (system.operator @ incident)


def slice_interface_power(system, line_positions, line_values, upstream_positions, upstream_values) -> float:
    """Power [W] toward the launch direction of incident slice values (slice_tfsf_rhs arguments) through the interface
    face between the upstream and the line slice, with the 2 pi ring weight of the travelling exp(-j m phi) wave (the
    flux_monitor convention): pi / (omega mu0) Im(u_up^H (A u_line)_up) (module header; one operator product)."""
    incident = np.zeros(system.n_unknowns, dtype=np.complex128)
    keep = line_positions >= 0
    incident[line_positions[keep]] = line_values[keep]
    product = system.operator @ incident
    keep = upstream_positions >= 0
    return math.pi / (system.omega * MU0) * float(np.vdot(upstream_values[keep],
                                                          product[upstream_positions[keep]]).imag)


def mode_amplitudes(system, port_modes, mode, solution, row):
    """(a_positive, a_negative) of the 1 W mode at slice `row` from the solution on slices row and row + 1 (the
    reciprocity form of the module header; other modes and the backward wave drop out)."""
    def sampled(slice_index):
        positions = slice_positions(system, port_modes, slice_index)
        values = np.zeros(positions.size, dtype=np.complex128)
        values[positions >= 0] = np.asarray(solution)[positions[positions >= 0]]
        return values

    return slice_amplitudes(port_modes, mode, sampled(row), sampled(row + 1))


def slice_amplitudes(port_modes, mode, here, beyond):
    """(a_positive, a_negative) of the 1 W mode from a field's slice-key values on a slice and the next one (the
    reciprocity form of the module header)."""
    lower, upper = port_modes.lower, port_modes.upper
    forward, backward, psi = mode.vector, mode.backward, mode.psi

    def reciprocity(g_here, g_beyond, f_here, f_beyond):
        return complex(g_here @ (upper @ f_beyond) - g_beyond @ (lower @ f_here))

    a_positive = (reciprocity(backward, backward / psi, here, beyond)
                  / reciprocity(backward, backward / psi, forward, psi * forward))
    a_negative = (reciprocity(forward, psi * forward, here, beyond)
                  / reciprocity(forward, psi * forward, backward, backward / psi))
    return a_positive, a_negative


def track_mode(previous, port_modes):
    """Index of the mode of port_modes overlapping `previous` (PortMode on the same keys) most, None when the keys
    changed or no mode is left."""
    if not port_modes.modes or previous.vector.size != port_modes.codes.size:
        return None
    overlaps = [abs(np.vdot(previous.vector, mode.vector)) / (np.linalg.norm(previous.vector)
                                                               * np.linalg.norm(mode.vector))
                for mode in port_modes.modes]
    return int(np.argmax(overlaps))


def unsettled_warning(port_modes, label, mode_number, mode=None, previous=None) -> str:
    """'' for a complete mode search, else the warning that names the unsettled waves of port_modes. ValueError when one
    of them may be the wanted mode: no mode found (mode None), one of higher index than `mode` (mode_number counts from
    the highest) or, following `previous`, one nearer its index than `mode`."""
    if not port_modes.unsettled:
        return ''
    waves = ', '.join(f'n_eff = {n_eff.real:.6g}{n_eff.imag:+.2g}j (relative residual {residual:.1e})'
                      for n_eff, residual in port_modes.unsettled[:_NAMED_WAVES])
    if len(port_modes.unsettled) > _NAMED_WAVES:
        waves += f' and {len(port_modes.unsettled) - _NAMED_WAVES} more of lower index'
    text = (f'{label}: the mode search on the port line did not converge at lambda = '
            f'{2.0 * math.pi * C0 / port_modes.omega * 1e9:.6g} nm (azimuthal order {port_modes.azimuthal_order}). '
            f'Left out as inaccurate: {waves}')
    if mode is None:
        doubtful = True
    elif previous is None:
        doubtful = any(n_eff.real >= mode.n_eff.real for n_eff, _ in port_modes.unsettled)
    else:
        doubtful = any(abs(n_eff - previous.n_eff) <= abs(mode.n_eff - previous.n_eff)
                       for n_eff, _ in port_modes.unsettled)
    if doubtful:
        raise ValueError(f'{text}. Mode {mode_number} may be one of them: change the wavelength or the mesh of the '
                         'line slightly')
    return f'{text}. The mode used, n_eff = {mode.n_eff.real:.6g}, is accurate; the mode table lacks these'


def aligned_mode(mode, previous):
    """`mode` with its phase turned so that previous^H mode is real positive (both directions)."""
    overlap = np.vdot(previous.vector, mode.vector)
    if abs(overlap) == 0.0:
        return mode
    turn = abs(overlap) / overlap
    return PortMode(psi=mode.psi, beta=mode.beta, n_eff=mode.n_eff, vector=mode.vector * turn,
                    backward=mode.backward * turn, pml_fraction=mode.pml_fraction, edge_field=mode.edge_field,
                    n_group=mode.n_group)


def mode_table_rows(port_modes, selected_index):
    """Rows [mode number, Re n_eff, Im n_eff, loss dB/cm, n_group, edge field, selected] of a PortModes."""
    return [[number, float(mode.n_eff.real), float(mode.n_eff.imag), -_DB_PER_CM * float(mode.beta.imag),
             mode.n_group, mode.edge_field, number - 1 == selected_index]
            for number, mode in enumerate(port_modes.modes, start=1)]


# ---- runtime ports of BORPhysics (solvers/fdfd_bor; fdtd_bor_ports for em_fdtd_bor) ----
def port_geometry(physics, row, span_cells, label):
    """(start cell, n_line, end kind, window cells on the line, truncated) of a port line in row `row` over r cells
    span_cells = [start, end) (start > 0: annular); ValueError unless it leaves the rows its slices need."""
    start, end = int(span_cells[0]), int(span_cells[1])
    nr, nz = physics.domain.grid.nx, physics.domain.grid.ny
    window_r = physics.domain.physical_window()[0]
    if not 1 <= row <= nz - 2:
        raise ValueError(f'{label}: row {row} needs a z row on both sides inside the {nz} grid rows')
    if not 0 <= start < end:
        raise ValueError(f'{label}: the line covers no r cell (cells [{start}, {end}))')
    config = physics.boundary_config
    if end >= window_r.stop:
        end_kind = 'cpml' if config.x_hi == BCType.CPML else _WALL_KINDS[config.x_hi]
        return start, nr, end_kind, window_r.stop, False
    return start, end, 'pec', end, True


def _port_warnings(physics, row, rows, n_line, label):
    """Warnings for a non-uniform row width or z-varying line materials over `rows` around port row `row`."""
    warnings = []
    widths = physics.domain.cell_widths()[1]
    if any(abs(widths[other] / widths[row] - 1.0) > _UNIFORM_TOLERANCE for other in rows):
        warnings.append(f'{label}: the row widths around the line differ by more than {_UNIFORM_TOLERANCE:.0%}; the '
                        'port mode is exact only on uniform rows (make the mesh uniform there)')
    materials = physics.last_materials
    reference = [materials.component(name)[:n_line, row] for name in ('r', 'phi', 'z')] + [materials.mu[:n_line, row]]
    for other in rows:
        values = [materials.component(name)[:n_line, other] for name in ('r', 'phi', 'z')] + [materials.mu[:n_line,
                                                                                                         other]]
        changed = any(np.any(np.abs(value - ref) > _MATERIAL_TOLERANCE * np.abs(ref)) for value, ref in
                      zip(values, reference))
        if changed or np.any(materials.pec[:n_line, other] != materials.pec[:n_line, row]):
            warnings.append(f'{label}: the materials of row {other} differ from the line row: keep the guide straight '
                            '(invariant along z) for a cell on each side of the line, else the launch / '
                            'decomposition is not exact')
            break
    return warnings


class _BORPort:
    """Shared mode solve of BORModeSource / BORModeMonitor: re-solved per omega and per assembly of the physics."""

    def __init__(self, physics, row, span_cells, mode_number, label, rows):
        if isinstance(mode_number, bool) or int(mode_number) != mode_number or mode_number < 1:
            raise ValueError(f'{label}: mode_number must be an integer >= 1, got {mode_number!r}')
        self.label = label
        self.row = int(row)
        self.mode_number = int(mode_number)
        self.start, self.n_line, self.end_kind, self.n_window, self.truncated = port_geometry(
            physics, self.row, span_cells, label)
        self.axis, self.position, self.span = 'x', self.row, (self.start, self.n_line)   # line glyph (Visualizer)
        self._rows = rows
        self.port_modes = None
        self.mode = None
        self.selected_index = None
        self.warnings = []
        self._solved_key = None   # (omega, azimuthal order, systems built) of the last mode solve

    def ensure_modes(self, physics, system):
        """Solve the line modes when omega, the order or the system changed; the first solve selects mode_number, later
        ones track the previous mode by overlap (phase aligned; a new order selects mode_number afresh)."""
        key = (float(system.omega), system.azimuthal_order, physics.assembly_count)
        if key == self._solved_key:
            return
        if self.port_modes is not None and self.port_modes.azimuthal_order != system.azimuthal_order:
            self.mode = None   # another order: the previous mode is no reference
        dr_cells = physics.domain.cell_widths()[0][:self.n_line]
        row_width = float(physics.domain.cell_widths()[1][self.row])
        materials = physics.last_materials

        def line(values):
            return None if values is None else np.asarray(values)[:self.n_line, self.row:self.row + 1]

        line_materials = BORMaterials(eps=line(materials.eps), mu=line(materials.mu), pec=line(materials.pec),
                                      eps_rr=line(materials.eps_rr), eps_zz=line(materials.eps_zz))
        n_modes = max(self.mode_number + 2, 4)
        # ports on identical lines (span, row width, line materials, mode count) share one solve per key: PortModes /
        # PortMode are read-only, each port tracks and phase-aligns its own copy (aligned_mode)
        line_key = (self.start, self.n_line, self.end_kind, self.n_window, self.truncated, n_modes, row_width) + tuple(
            None if values is None else (values.dtype.str, np.ascontiguousarray(values).tobytes())
            for values in (line_materials.eps, line_materials.mu, line_materials.pec, line_materials.eps_rr,
                           line_materials.eps_zz))
        solved_key, solved_lines = physics.port_mode_solves
        if solved_key != key:
            solved_lines = {}
            physics.port_mode_solves = (key, solved_lines)
        port_modes = solved_lines.get(line_key)
        if port_modes is None:   # E5: an earlier solve of this line at the same order starts ARPACK (omega scans)
            previous = (self.port_modes if self.port_modes is not None
                        and self.port_modes.azimuthal_order == system.azimuthal_order else None)
            shifted = []   # n_group's material dispersion (poles, sigma_e / omega): the line at omega (1 -+ step)
            for factor in (1.0 - _GROUP_RELATIVE_STEP, 1.0 + _GROUP_RELATIVE_STEP):
                around = physics._bor_materials(system.omega * factor)
                shifted.append(BORMaterials(eps=line(around.eps), mu=line(around.mu), pec=line(around.pec),
                                            eps_rr=line(around.eps_rr), eps_zz=line(around.eps_zz)))
            port_modes = solve_port_modes(dr_cells, row_width, self.end_kind, physics.boundary_config, physics.pml_dx,
                                          line_materials, system.omega, system.azimuthal_order, n_modes,
                                          self.n_window, truncated=self.truncated, start=self.start, previous=previous,
                                          dispersion=(_GROUP_RELATIVE_STEP, *shifted))
            solved_lines[line_key] = port_modes
        index = None if self.mode is None else track_mode(self.mode, port_modes)
        if index is None:
            if len(port_modes.modes) < self.mode_number:
                unsettled_warning(port_modes, self.label, self.mode_number)
                raise ValueError(f'{self.label}: {len(port_modes.modes)} guided mode(s) found at lambda = '
                                 f'{2.0 * math.pi * C0 / system.omega * 1e9:.6g} nm, mode_number '
                                 f'{self.mode_number} does not exist (azimuthal order {system.azimuthal_order})')
            index = self.mode_number - 1
            mode = port_modes.modes[index]
            unsettled = unsettled_warning(port_modes, self.label, self.mode_number, mode)
        else:
            mode = aligned_mode(port_modes.modes[index], self.mode)
            unsettled = unsettled_warning(port_modes, self.label, self.mode_number, mode, previous=self.mode)
        self.selected_index = index
        warnings = _port_warnings(physics, self.row, self._rows, self.n_line, self.label)
        if unsettled:
            warnings.append(unsettled)
        if port_modes.truncated and mode.edge_field > _EDGE_FIELD_WARN:
            warnings.append(f'{self.label}: the mode still has {mode.edge_field:.2g} of its peak field at a metal '
                            'end of the line: extend the line into the cladding (or toward the axis), or make the '
                            'cells beyond an inner end pec')
        self.warnings = warnings
        for warning in warnings:
            if warning not in physics.runtime_warnings:
                physics.runtime_warnings.append(warning)
        self.port_modes, self.mode, self._solved_key = port_modes, mode, key

    def mode_table(self):
        """Rows [mode number, Re n_eff, Im n_eff, loss dB/cm, n_group, edge field, selected] of the last solve."""
        if self.port_modes is None:
            raise ValueError(f'mode not solved yet: {self.label} (run a stationary or frequency_domain study)')
        return mode_table_rows(self.port_modes, self.selected_index)


class BORModeSource(_BORPort):
    """One-sided port source on a z = const line (from the axis or annular): `power` [W] of mode `mode_number` toward
    +z ('positive') or -z ('negative') at `phase` [deg], amplitude referred to the line row."""

    def __init__(self, physics, row, span_cells, power, mode_number, direction, phase, label):
        if direction not in _DIRECTIONS:
            raise ValueError(f'{label} direction must be one of {_DIRECTIONS}, got {direction!r}')
        if not (math.isfinite(float(power)) and float(power) >= 0.0):
            raise ValueError(f'{label} power must be finite and >= 0 [W], got {power!r}')
        super().__init__(physics, row, span_cells, mode_number, label,
                         (row - 1, row + 1) if direction == 'positive' else (row + 1, row - 1))
        self.power = float(power)
        self.direction = direction
        self.phase = float(phase)
        self.incident_amplitude = math.sqrt(self.power) * cmath.exp(1j * math.radians(self.phase))

    def rhs(self, physics, system):
        self.ensure_modes(physics, system)
        return mode_source_rhs(system, self.port_modes, self.mode, self.row, self.direction, self.incident_amplitude)


class BORModeMonitor(_BORPort):
    """Port monitor on a z = const line (from the axis or annular): amplitudes (a_positive, a_negative) of mode
    `mode_number` toward +z / -z per driven solve (|a|^2 in W) from the solution on the line row and the row above."""

    def __init__(self, physics, row, span_cells, mode_number, label):
        super().__init__(physics, row, span_cells, mode_number, label, (row + 1,))
        self._records = {}   # omega -> (a_positive, a_negative, n_eff)

    def record(self, physics):
        system = physics.system
        self.ensure_modes(physics, system)
        a_positive, a_negative = mode_amplitudes(system, self.port_modes, self.mode, physics.solution, self.row)
        self._records[float(system.omega)] = (a_positive, a_negative, complex(self.mode.n_eff))

    def recorded(self):
        """(omega float64 in ascending wavelength order, a_positive, a_negative, n_eff complex128); ValueError before
        the first solve."""
        if not self._records:
            raise ValueError(f'not solved yet: {self.label} has no driven solve (stationary or frequency_domain study)')
        omegas = sorted(self._records, reverse=True)
        values = np.array([self._records[omega] for omega in omegas], dtype=np.complex128)
        return np.array(omegas, dtype=np.float64), values[:, 0], values[:, 1], values[:, 2]


def bor_mode_source_result(source) -> dict:
    """'table' of a BORModeSource at its last solved wavelength: one row per mode found; extras wavelength [m], power
    [W], direction, mode_number, phase [deg]; ValueError before the solve."""
    rows = source.mode_table()
    return {'kind': 'table', 'columns': list(_MODE_TABLE_COLUMNS), 'units': list(_MODE_TABLE_UNITS), 'rows': rows,
            'wavelength': float(2.0 * math.pi * C0 / source.port_modes.omega), 'power': source.power,
            'direction': source.direction, 'mode_number': source.mode_number, 'phase': source.phase}


def bor_mode_monitor_result(monitor, physics) -> dict:
    """'xy' mode powers |a|^2 [W] per direction vs ascending wavelength; with exactly one BORModeSource in `physics`
    also fraction_* / phase_* of a / (sqrt(P) e^{j phase}); extras n_eff (real part) / n_eff_imag, mode_number, normalized."""
    omegas, a_positive, a_negative, n_eff = monitor.recorded()
    frequency = omegas / (2.0 * math.pi)
    wavelength = C0 / frequency
    mode_sources = [source for source in physics.sources if isinstance(source, BORModeSource)]
    normalized = len(mode_sources) == 1
    series, series_units = mode_power_series(dict(zip(_DIRECTIONS, (a_positive, a_negative))), 1.0, 'W',
                                             incident=mode_sources[0].incident_amplitude if normalized else None)
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Mode power',
            'series': series, 'series_units': series_units, 'frequency': frequency, 'wavelength': wavelength.copy(),
            'n_eff': n_eff.real.copy(), 'n_eff_imag': n_eff.imag.copy(), 'mode_number': monitor.mode_number,
            'normalized': normalized}
