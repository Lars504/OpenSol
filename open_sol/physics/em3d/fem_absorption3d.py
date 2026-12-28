"""Absorbed power of the driven tetrahedral Nedelec EM solve (em_fdfd_3d on tetrahedra, frequency_domain):
element-exact electric, magnetic and surface-impedance losses per element and column (ElementLosses3D,
element_losses), the absorbed power density the heat / photogeneration couplings read, and the em_power_balance
record of a driven solve (power_balance_record)."""
# Losses (time average of peak phasors, exp(+j omega t)) of the column solutions e (full Nedelec numbering,
# fem_driven3d), per element K with its local coefficients e_K:
#   electric  P_e = (omega eps0 / 2) int (-Im eps_r) |E|^2 dV = (omega eps0 / 2) e_K^H M_K(-Im eps_r) e_K
#             (sigma_e and the Drude / Lorentz poles are in Im eps_r: physics3d.complex_cell_materials)
#   magnetic  P_m = 1 / (2 omega mu0) int Im(1 / mu_r) |curl E|^2 dV = e_K^H K_K(Im(1 / mu_r)) e_K / (2 omega mu0)
#             (mu_r - j sigma_m / (omega mu0): Im(1 / mu_r) = mu'' / |mu_r|^2 >= 0)
#   surface   P_s = 1/2 Re(1 / Z_s) e_f^H T_f e_f per impedance face (fem_surface_terms3d header), booked on the
#             element behind the face (DrivenBoundaryTerm3D.element_losses: the conductor element of a member surface,
#             the owner of an outer face, half to each side of a sheet)
# M_K / K_K are the blocks of fem.assembly3d.nedelec_blocks_3d with the real coefficients -Im eps_r (n_elements, 3) and
# Im(1 / mu_r) (+ complex off-diagonal eps entries, scripts only: TensorMaterials3D.absorbed; a real one or a real
# gyration absorbs nothing and costs nothing) at the assembly's rule degree (2 x order; curved elements as there), so
# the electric + magnetic sum equals Im(e^H (K - k0^2 M) e) / (2 omega mu0) of the assembled window part to round-off
# (power_balance_record checks it without a PML shell). Counted: active window elements (not PEC; with a PML shell only
# mesh.window_elements(): the shell's loss is the power leaving the model). Gain (Im eps_r > 0) gives negative
# values: kept, never clipped.
# Density: q = P_K / V_K with the affine element volume (mesh.volumes()), so a per-element source Q integrated over the
# affine elements (the tetrahedral heat FEM) returns sum P exactly. Blocks are built ABSORPTION_CHUNK_ELEMENTS at a
# time (bounded (m, n, n) float64 temporaries); quadratic forms by a real / imaginary split of e_K (real symmetric
# blocks: Re(a^H B a) = x^T B x + y^T B y for a = x + j y).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0, MU0
from ...fem.assembly3d import nedelec_blocks_3d
from ...fem.fixed_pattern import scatter_rows

ABSORPTION_CHUNK_ELEMENTS = 16_384   # lossy elements per block batch: order 2 (20 x 20 float64) ~52 MB of blocks
POWER_BALANCE_CHECK = 'em_power_balance'   # model.conservation.CHECKS name


@dataclass(frozen=True, eq=False)
class ElementLosses3D:
    """Losses of every column of one driven solve: omega [rad/s], column labels (n_c,), power float64 (n_elements, n_c)
    [W] per element (electric + magnetic + surface, module header), the column totals electric / magnetic / surface
    float64 (n_c,) [W], the labels of the boundary terms that booked surface losses."""
    omega: float
    labels: tuple
    power: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    surface: np.ndarray
    booked: tuple = ()   # labels of the boundary terms whose losses are in `surface`

    def column(self, column) -> int:
        """Index of a column given by index or label."""
        if isinstance(column, str):
            if column not in self.labels:
                raise ValueError(f'absorbed power: column {column!r} is not one of {self.labels}')
            return self.labels.index(column)
        column = int(column)
        if not 0 <= column < len(self.labels):
            raise ValueError(f'absorbed power: column {column} out of range (0..{len(self.labels) - 1})')
        return column

    def density(self, column, volumes) -> np.ndarray:
        """Float64 (n_elements,) absorbed power density [W/m^3] of a column: power / affine volume (module header)."""
        return self.power[:, self.column(column)] / volumes

    def totals(self, mask=None) -> np.ndarray:
        """Float64 (n_c,) absorbed power [W] per column over the elements of a host bool (n_elements,) mask (None:
        all)."""
        if mask is None:
            return self.power.sum(axis=0)
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.power.shape[0],):
            raise ValueError(f'absorbed power: element mask {mask.shape} does not match the {self.power.shape[0]} '
                             'elements')
        return self.power[mask].sum(axis=0)


def quadratic_forms(blocks, local) -> np.ndarray:
    """Float64 (m, c) Re(a^H B a) of real symmetric blocks (m, n, n) and complex local coefficients a (m, n, c)."""
    blocks = np.asarray(blocks)
    if np.iscomplexobj(blocks):   # a real coefficient gives real blocks; a complex dtype carries zero imaginary parts
        blocks = blocks.real
    real = np.ascontiguousarray(local.real)
    imag = np.ascontiguousarray(local.imag)
    return np.einsum('mnc,mnc->mc', real, np.matmul(blocks, real)) + np.einsum('mnc,mnc->mc', imag,
                                                                                 np.matmul(blocks, imag))


def _volume_losses(fem, solutions, counted, coefficient, kind) -> tuple:
    """(elements (k,) int64, float64 (k, n_c) quadratic forms) of the elements of `counted` with a nonzero coefficient
    (the mass ('mass': (n_elements, 3)) or curl ('curl': (n_elements,)) coefficient), ABSORPTION_CHUNK_ELEMENTS at a
    time."""
    nonzero = np.any(coefficient != 0.0, axis=1) if coefficient.ndim == 2 else coefficient != 0.0
    elements = np.flatnonzero(counted & nonzero)
    values = np.empty((elements.size, solutions.shape[1]))
    degree = 2 * fem.dofs.order
    for start in range(0, elements.size, ABSORPTION_CHUNK_ELEMENTS):
        chunk = elements[start:start + ABSORPTION_CHUNK_ELEMENTS]
        if kind == 'mass':
            ordered, _, blocks = nedelec_blocks_3d(fem.dofs, None, coefficient, elements=chunk, degree=degree)
        else:
            ordered, blocks, _ = nedelec_blocks_3d(fem.dofs, coefficient, None, elements=chunk, degree=degree)
        if not np.array_equal(ordered, chunk):   # flatnonzero is ascending and unique: the blocks keep its order
            raise RuntimeError('absorbed power: element blocks came back in another order')
        local = solutions[fem.dofs.element_dofs[chunk]]   # (m, n, c) complex
        values[start:start + chunk.size] = quadratic_forms(blocks, local)
        del blocks, local
    return elements, values


def element_losses(fem, solutions, omega, labels, terms=(), envelope=False) -> ElementLosses3D:
    """ElementLosses3D of the column solutions (n_dofs, n_c) complex (full numbering; one column (n_dofs,) allowed) at
    omega [rad/s] with the materials of fem at omega (fem3d.FEMPhysics3D.element_materials) and the surface losses of
    the boundary terms that book them (DrivenBoundaryTerm3D.element_losses); module header. envelope: the solutions are
    beam-envelope coefficients A of E = A e^{-j k.x} (fem_envelope3d): |E| = |A| keeps the electric and surface losses
    exact, the magnetic loss would need the envelope curl (not built: ValueError when a counted element has one)."""
    omega = float(omega)
    if not (math.isfinite(omega) and omega > 0.0):
        raise ValueError(f'absorbed power: omega must be finite and > 0 [rad/s], got {omega!r}')
    solutions = np.asarray(solutions)
    if solutions.ndim == 1:
        solutions = solutions[:, None]
    labels = tuple(labels)
    n_elements, n_dofs = fem.mesh.n_elements, fem.dofs.n_dofs
    if solutions.shape != (n_dofs, len(labels)):
        raise ValueError(f'absorbed power: solutions {solutions.shape} do not match ({n_dofs}, {len(labels)} labels)')
    eps, inverse_mu, pec = fem.element_materials(omega)
    eps = np.asarray(eps)
    inverse_mu = np.asarray(inverse_mu)
    counted = ~np.asarray(pec, dtype=bool)
    if fem.pml.active:
        counted &= fem.mesh.window_elements()
    n_columns = len(labels)
    power = np.zeros((n_elements, n_columns))
    totals = []
    if envelope and np.any(counted & (np.imag(inverse_mu) != 0.0)):
        raise ValueError('absorbed power under a beam envelope: the magnetic loss (sigma_m, complex mu_r) needs the '
                         'envelope curl, which is not built; drop the magnetic loss or the beam_envelope')
    for kind, coefficient, scale in (
            ('mass', np.ascontiguousarray(-np.imag(eps), dtype=np.float64), 0.5 * omega * EPS0),
            ('curl', np.ascontiguousarray(np.imag(inverse_mu), dtype=np.float64), 0.5 / (omega * MU0))):
        elements, values = _volume_losses(fem, solutions, counted, coefficient, kind)
        values *= scale
        power[elements] += values
        totals.append(values.sum(axis=0) if elements.size else np.zeros(n_columns))
    tensors = fem.element_tensors(omega)
    if tensors is not None and not tensors.lossless:   # complex off-diagonal entries: -(omega eps0 / 2) Im(e^H M e)
        chosen = np.flatnonzero(counted[tensors.elements])
        for start in range(0, chosen.size, ABSORPTION_CHUNK_ELEMENTS):
            rows = chosen[start:start + ABSORPTION_CHUNK_ELEMENTS]
            values = tensors.absorbed(fem.dofs, rows, solutions[fem.dofs.element_dofs[tensors.elements[rows]]], omega)
            power[tensors.elements[rows]] += values
            totals[0] = totals[0] + values.sum(axis=0)
    surface, booked_labels = np.zeros(n_columns), []
    for term in terms:
        booked = term.element_losses(fem, solutions, omega)
        if booked is None:
            continue
        elements, values = booked
        elements = np.asarray(elements, dtype=np.int64).reshape(-1)
        values = np.asarray(values, dtype=np.float64).reshape(elements.size, n_columns)
        if elements.size and (elements.min() < 0 or elements.max() >= n_elements):
            raise ValueError(f"boundary term '{term.label}': element_losses names elements outside the mesh")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"boundary term '{term.label}': element_losses are not finite")
        power += scatter_rows(n_elements, elements, values)
        surface = surface + values.sum(axis=0)
        booked_labels.append(term.label)
    if not np.all(np.isfinite(power)):
        raise ValueError('absorbed power: non-finite element losses (a non-finite field or material)')
    return ElementLosses3D(omega=omega, labels=labels, power=power, electric=totals[0], magnetic=totals[1],
                           surface=surface, booked=tuple(booked_labels))


def element_electric_energy(fem, coefficients) -> tuple:
    """(stored, absorbed) float64 (n_elements,) [V^2 m] of the coefficients (n_dofs,) of a resonance at fem.omega:
    int Re(eps) |E|^2 dV and the losses of element_losses, those of passive boundary terms included, in the unit int
    -Im(eps) |E|^2 dV: resonance_budget.element_budget takes their sums. 0 outside the window and in PEC."""
    omega = fem.omega
    if fem.element_tensors(omega) is not None:
        raise ValueError('electric energy per element: a material with off-diagonal permittivity or a gyration is not '
                         'covered: give its diagonal alone')
    passive = [term for term in fem.boundary_terms if int(term.n_excitations) == 0]
    losses = element_losses(fem, coefficients, omega, ('resonance',), passive)
    eps, _, pec = fem.element_materials(omega)
    counted = ~np.asarray(pec, dtype=bool) & fem.mesh.window_elements()
    elements, values = _volume_losses(fem, np.asarray(coefficients)[:, None], counted,
                                      np.ascontiguousarray(np.real(eps), dtype=np.float64), 'mass')
    stored = np.zeros(fem.mesh.n_elements)
    stored[elements] = values[:, 0]
    return stored, losses.power[:, 0] / (0.5 * omega * EPS0)


def power_balance_record(losses, solve, pml_active) -> dict:
    """em_power_balance record (model.conservation) of the sources column of a fem_driven3d.DrivenSolve3D and its
    ElementLosses3D: source power (sum of the source powers, 1/2 Re e . conj(g)) = electric + magnetic + surface losses
    + power out + the other boundary terms' power (ports: Im(e^H B e) / (2 omega mu0) of their matrices / low-rank
    parts). Power out (into the PML shell) = the assembled volume power Im(e^H (K - k0^2 M) e) / (2 omega mu0) minus the
    window losses with a PML shell; without one it is 0, so the record also checks the element integrals against the
    assembled operator. A skip record without volume sources (port excitations only)."""
    balance = solve.sources_balance
    if balance is None or not solve.labels or solve.labels[0] != 'sources':
        return {'check': POWER_BALANCE_CHECK, 'skipped': 'port excitations only (no volume source column)'}
    column = losses.column('sources')
    source = float(sum(solve.source_powers.values()))
    electric = float(losses.electric[column])
    magnetic = float(losses.magnetic[column])
    surface = float(losses.surface[column])
    out = float(balance['volume']) - electric - magnetic if pml_active else 0.0
    others = {label: float(value) for label, value in balance['terms'].items() if label not in losses.booked}
    boundary = float(sum(others.values()))
    imbalance = source - electric - magnetic - surface - out - boundary
    gross = (abs(source) + abs(electric) + abs(magnetic) + abs(surface) + abs(out)
             + sum(abs(value) for value in others.values()))
    residual = abs(imbalance) / gross if gross > 0.0 else 0.0
    wavelength = 2.0 * math.pi * C0 / float(solve.omega)
    return {'check': POWER_BALANCE_CHECK, 'residual': float(residual), 'label': f'wavelength {wavelength:.6g} m',
            'terms': {'source_power': source, 'absorbed_power': electric, 'magnetic_loss': magnetic,
                      'surface_loss': surface, 'power_out': out, 'boundary_power': boundary, 'imbalance': imbalance,
                      'gross_power': gross, 'wavelength': wavelength},
            'note': ('sources column: source power = window losses (element integrals) + PML out-flow (assembled '
                     'volume power minus the window losses) + boundary terms' if pml_active else
                     'sources column without a PML shell: source power = window losses (element integrals) + '
                     'boundary terms; the volume part is checked against the assembled operator')}
