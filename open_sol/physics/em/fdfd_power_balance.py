"""Power balance of the driven 2D FDFD solves (em_fdfd_ez / _hz, tensor grids): source power from the right-hand
side = Poynting flux out of the window + absorbed and magnetic loss, by the discrete Yee Poynting theorem."""
# harmonic.py header conventions: exp(+j omega t), FDTD current signs, A u = b with b = -j omega mu0 J_eq (ez) or
# -j omega eps0 M_eq (hz). Any rhs (cell / face currents, TFSF, mode sources, focused beams) is such an equivalent
# current, so the source power is taken from b itself:
#   ez  P_src = 1/(2 omega mu0)  sum dA Im(E_z conj(b))      hz  P_src = 1/(2 omega eps0) sum dA Im(H_z conj(b))
# Summing Ampere (ez: times conj(E_z) dA) or Faraday (hz: times conj(H_z) dA) over the window cells by parts gives,
# real parts, P_src = P_abs + P_mag + P_out exactly up to the solve residual, with
#   ez: P_abs = sum q_abs dA (cell eps, conducting sheets); P_mag = 1/2 Re sum conj(dE_x) H_y dy - 1/2 Re sum
#       conj(dE_y) H_x dx over the faces between window cells (0 for real mu); P_out over the edge faces, pairing the
#       edge cell's E_z with H on the face beyond it: x hi -1/2 Re(conj(E[i1-1]) H_y[i1-1]) dy, x lo +1/2 Re(conj(E[i0])
#       H_y[i0-1]) dy, y hi +1/2 Re(conj(E[:, j1-1]) H_x[:, j1-1]) dx, y lo -1/2 Re(conj(E[:, j0]) H_x[:, j0-1]) dx.
#   hz: P_abs = -1/2 omega eps0 sum Im(eps_face) |E_face|^2 x dual area over the faces between window cells, eps_face
#       = the operator's eps_hi_x / _y_faces (subpixel deltas included), plus the conducting sheets (inside the face
#       weights, not eps_hi_*: q_abs minus its sheet-free absorbed_power_hz part); P_mag = -1/2 omega mu0 sum Im(mu)
#       |H_z|^2 dA; P_out x hi +1/2 Re(conj(H[i1-1]) E_y[i1-1]) dy, x lo -1/2 Re(conj(H[i0]) E_y[i0-1]) dy, y hi -1/2
#       Re(conj(H) E_x) dx, y lo +1/2. Face-current sources (line sources, dipoles) enter the physical E on their
#       faces; the rhs form counts them as their equivalent M, whose E is the weighted curl without them, so loss and
#       flux take that E.
# A periodic axis has no edge (the wrapped terms telescope; its wrap face is a face between window cells); a
# non-periodic window touching the grid edge has no face below index 0 (term 0), while the hi face of the last cell is
# the one the operator uses. Pinned outermost wall / mirror rows inside the window (walls without padding) are left
# out: their faces carry no real flux. Mirror planes carry no real flux for real eps / mu at the plane. Not judged (skipped):
# polar grids, hz conformal PEC (face / area fractions), hz with eps_xy / gyration (eta couplings).
import math

import numpy as np

from ...core.constants import C0, EPS0, MU0
from .harmonic import absorbed_power_hz
from .yee_grid import grid_cell_widths

CHECK = 'em_power_balance'


def power_balance_skip_reason(physics, system):
    """Why the balance of this solve is not judged (text), else None."""
    if physics.metric is not None:
        return 'polar grid (metric operators)'
    if system.face_fractions is not None or system.cell_area_fractions is not None:
        return 'conformal PEC face fractions'
    if system.polarization == 'hz' and system.off_diagonal is not None:
        return 'hz with eps_xy / gyration (eta face couplings)'
    return None


class _Window:
    """Balanced cells: the physical window without the pinned outermost wall / mirror rows inside it (a pec / pmc wall
    without padding: E_z pinned 0, or H_z the filled image, no solved row), and the operator's float64 cell widths
    (grid_cell_widths) on the backend: full axes and window."""

    def __init__(self, physics):
        xp = physics.xp
        slices = list(physics.domain.physical_window())
        shape = physics.solution.shape
        for axis, outer, *_ in physics._wall_rows:   # FDFDPhysics wall rows: (axis, outermost index, ...)
            start, stop = slices[axis].start, slices[axis].stop
            index = outer % shape[axis]
            if index == start:
                start += 1
            elif index == stop - 1:
                stop -= 1
            slices[axis] = slice(start, stop)
        self.sx, self.sy = slices
        dx_cells, dy_cells = grid_cell_widths(physics.domain.grid)
        self.dx_full, self.dy_full = xp.asarray(dx_cells), xp.asarray(dy_cells)
        self.dx, self.dy = self.dx_full[self.sx], self.dy_full[self.sy]
        self.area = self.dx[:, None] * self.dy[None, :]

    @property
    def slices(self):
        return self.sx, self.sy


def harmonic_source_power(physics, system, rhs):
    """Device 0-d float64 (P_src [W/m], its gross sum |per-cell power|) of the solve A u = rhs just written to
    physics.solution; rhs (complex128 (nx, ny), fixed rows zeroed) is overwritten (its last use)."""
    xp = physics.xp
    window = _Window(physics)
    xp.conjugate(rhs, out=rhs)
    rhs *= physics.solution
    scale = 1.0 / (2.0 * float(system.omega) * (MU0 if system.polarization == 'ez' else EPS0))
    cell_power = rhs[window.slices].imag * window.area
    return xp.sum(cell_power) * scale, xp.sum(xp.abs(cell_power)) * scale


def harmonic_power_balance(physics, system, source_power, q_abs, face_fields, plain_face_fields=None):
    """Record {check, residual, label, terms, note} (or {check, skipped}) of the solve in physics.solution whose
    (P_src, gross) is source_power (harmonic_source_power), absorbed density q_abs (float32 (nx, ny) [W/m^3],
    conducting sheets included) and face fields face_fields ((hi-y, hi-x): ez H_x, H_y; hz E_x, E_y with the face
    currents); hz plain_face_fields: those without the face currents when a source has some (else None). The residual
    is |imbalance| / the gross of every term (sum |per-cell / per-face piece|): TFSF without a scatterer or a flux
    crossing the window has net terms that cancel to roundoff."""
    xp = physics.xp
    window = _Window(physics)
    sx, sy = window.slices
    nx, ny = physics.solution.shape
    i0, i1, j0, j1 = sx.start, sx.stop, sy.start, sy.stop
    periodic_x, periodic_y = bool(system.periodic_x), bool(system.periodic_y)
    omega = float(system.omega)
    field = physics.solution
    y_faces, x_faces = face_fields
    source, source_gross = source_power
    out = out_gross = 0.0
    if system.polarization == 'ez':
        cell_absorbed = q_abs[window.slices].astype(xp.float64) * window.area
        absorbed, absorbed_gross = xp.sum(cell_absorbed), xp.sum(xp.abs(cell_absorbed))
        del cell_absorbed
        magnetic, magnetic_gross = _ez_interior_magnetic_loss(xp, field, y_faces, x_faces, window)
        x_edge = _edge_terms(xp, field, x_faces, 0, (i0, i1), sy, window.dy, nx, periodic_x,
                             physics.lower_wrap_factors[0], -0.5)
        y_edge = _edge_terms(xp, field, y_faces, 1, (j0, j1), sx, window.dx, ny, periodic_y,
                             physics.lower_wrap_factors[1], 0.5)
        for (edge, edge_gross), periodic in ((x_edge, periodic_x), (y_edge, periodic_y)):
            if periodic:   # the wrap face lies between window cells: its (flux-form) term is magnetic loss
                magnetic, magnetic_gross = magnetic + edge, magnetic_gross + edge_gross
            else:
                out, out_gross = out + edge, out_gross + edge_gross
    else:
        absorbed = absorbed_gross = 0.0
        if physics.conducting_sheets:   # their loss: q_abs minus its sheet-free part (both with the physical E)
            absorbed = (xp.sum(q_abs[window.slices].astype(xp.float64) * window.area)
                        - _absorbed_total(system, y_faces, x_faces, window))
            absorbed_gross = xp.abs(absorbed)
        if plain_face_fields is not None:   # the equivalent-M form: its E (no face currents)
            y_faces, x_faces = plain_face_fields
        face_loss, face_loss_gross = _hz_interior_face_loss(xp, system, y_faces, x_faces, window, periodic_x,
                                                            periodic_y, omega)
        absorbed, absorbed_gross = absorbed + face_loss, absorbed_gross + face_loss_gross
        mu_imag = xp.asarray(system.cell_mu)[window.slices].imag
        cell_magnetic = (-0.5 * omega * MU0) * mu_imag * xp.abs(field[window.slices]) ** 2 * window.area
        magnetic, magnetic_gross = xp.sum(cell_magnetic), xp.sum(xp.abs(cell_magnetic))
        del cell_magnetic
        for edge_axis, periodic, faces, span, other, widths, n_axis, sign in (
                (0, periodic_x, x_faces, (i0, i1), sy, window.dy, nx, 0.5),
                (1, periodic_y, y_faces, (j0, j1), sx, window.dx, ny, -0.5)):
            if not periodic:
                edge, edge_gross = _edge_terms(xp, field, faces, edge_axis, span, other, widths, n_axis, False, 1.0,
                                               sign)
                out, out_gross = out + edge, out_gross + edge_gross
    source, absorbed, magnetic, out = (float(value) for value in (source, absorbed, magnetic, out))
    gross = sum(float(value) for value in (source_gross, absorbed_gross, magnetic_gross, out_gross))
    imbalance = source - absorbed - magnetic - out
    wavelength = 2.0 * math.pi * C0 / omega
    if gross == 0.0:
        return {'check': CHECK, 'skipped': f'no power in the solve at wavelength {wavelength:.6g} m'}
    return {'check': CHECK, 'residual': abs(imbalance) / gross, 'label': f'wavelength {wavelength:.6g} m',
            'terms': {'source_power': source, 'absorbed_power': absorbed, 'magnetic_loss': magnetic,
                      'power_out': out, 'imbalance': imbalance, 'gross_power': gross, 'wavelength': wavelength},
            'note': 'W/m (2D); power_out = flux through the inner edge of the absorbing layers; gross_power = sum of '
                    'the per-cell / per-face magnitudes (the residual scale)'}


def _edge_terms(xp, field, faces, axis, span, other, other_widths, n_axis, periodic, wrap_factor, sign):
    """Device 0-d float64 (sum, gross sum |per-face term|) of the two edge terms of one axis: sign Re(conj(field[hi
    cell]) faces[hi cell]) w - sign Re(conj(field[lo cell]) faces[lo cell - 1]) w over the other axis' window cells
    (widths w); the lo face of cell 0 is the wrapped last face times wrap_factor on a periodic axis, else absent (0)."""
    lo, hi = span

    def line(array, index):
        return array[index, other] if axis == 0 else array[other, index]

    upper = (xp.conj(line(field, hi - 1)) * line(faces, hi - 1)).real * other_widths
    total, gross = sign * xp.sum(upper), abs(sign) * xp.sum(xp.abs(upper))
    if lo > 0:
        lower = line(faces, lo - 1)
    elif periodic:
        lower = line(faces, n_axis - 1) * wrap_factor
    else:
        return total, gross
    lower = (xp.conj(line(field, lo)) * lower).real * other_widths
    return total - sign * xp.sum(lower), gross + abs(sign) * xp.sum(xp.abs(lower))


def _ez_interior_magnetic_loss(xp, field, y_faces, x_faces, window):
    """ez: (sum, gross sum |per-face term|) of 1/2 Re sum conj(dE_x) H_y dy - 1/2 Re sum conj(dE_y) H_x dx over the
    faces between window cells (the wrap face of a periodic axis: _edge_terms)."""
    sx, sy = window.slices
    i0, i1, j0, j1 = sx.start, sx.stop, sy.start, sy.stop
    total = gross = 0.0
    if i1 - i0 > 1:
        difference = field[i0 + 1:i1, sy] - field[i0:i1 - 1, sy]
        face_terms = 0.5 * (xp.conj(difference) * x_faces[i0:i1 - 1, sy]).real * window.dy[None, :]
        total, gross = total + xp.sum(face_terms), gross + xp.sum(xp.abs(face_terms))
    if j1 - j0 > 1:
        difference = field[sx, j0 + 1:j1] - field[sx, j0:j1 - 1]
        face_terms = -0.5 * (xp.conj(difference) * y_faces[sx, j0:j1 - 1]).real * window.dx[:, None]
        total, gross = total + xp.sum(face_terms), gross + xp.sum(xp.abs(face_terms))
    return total, gross


def _hz_interior_face_loss(xp, system, ex_faces, ey_faces, window, periodic_x, periodic_y, omega):
    """hz: device 0-d [W/m] (sum, gross sum |per-face term|) of -1/2 omega eps0 Im(eps_face) |E_face|^2 x dual area
    over the faces between window cells (a periodic axis: every face, its wrap face included), operator face eps."""
    sx, sy = window.slices
    total = gross = 0.0
    for faces, eps_faces, widths, axis, periodic in ((ey_faces, system.eps_hi_x_faces, window.dx_full, 0, periodic_x),
                                                     (ex_faces, system.eps_hi_y_faces, window.dy_full, 1, periodic_y)):
        lo, hi = (sx.start, sx.stop) if axis == 0 else (sy.start, sy.stop)
        stop = hi if periodic else hi - 1   # faces lo .. stop - 1 (a periodic window is the whole axis)
        if stop <= lo:
            continue
        dual = 0.5 * (widths + xp.roll(widths, -1))[lo:stop]
        if axis == 0:
            selected = (slice(lo, stop), sy)
            weights = dual[:, None] * window.dy[None, :]
        else:
            selected = (sx, slice(lo, stop))
            weights = window.dx[:, None] * dual[None, :]
        eps_imag = xp.asarray(eps_faces)[selected].imag
        face_terms = eps_imag * xp.abs(faces[selected]) ** 2 * weights
        total, gross = total + xp.sum(face_terms), gross + xp.sum(xp.abs(face_terms))
    factor = -0.5 * omega * EPS0
    return factor * total, abs(factor) * gross


def _absorbed_total(system, ex_faces, ey_faces, window):
    """Window total [W/m] of absorbed_power_hz of these face fields (no conducting sheets), from the same float32
    Im(eps) as q_abs (HarmonicSystem.loss_eps_imag), so q_abs minus it is the sheet loss alone."""
    density = absorbed_power_hz(system.omega, *system.loss_eps_imag, ex_faces, ey_faces,
                                system.periodic_x, system.periodic_y)
    return (density[window.slices].astype(np.float64) * window.area).sum()
