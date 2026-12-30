"""Open-cavity (quasi-normal-mode) side of the optomechanical overlaps (host numpy): the unconjugated field products,
the norm x^T M x of an optical resonance over its whole computation domain with the absorbing layers, when that form
exists, and the extra table columns (dissipative coupling, closed-cavity g0) with their notes."""
# Derivation (exp(+j omega t): a decaying resonance has Im omega > 0, energy rate kappa = 2 Im omega, Q = Re omega /
# kappa). A resonance solves S x = lambda M x, lambda = (omega / C0)^2, S and M complex symmetric (after the row scaling
# D of a finite-difference grid: D S, D M) for reciprocal media, absorbing layers and losses included. The left
# eigenvector of a complex symmetric pencil is x itself, not conj(x), so with S -> S + dS, M -> M + dM
#   d lambda = x^T (dS - lambda dM) x / (x^T M x),
#   d omega = -(omega / 2) I / U,   U = eps0 x^T M x,   I = I_mb + I_pe                                         (1)
# with the integrals of the optomechanics.py header in which every conj(E_a) E_b becomes E_a E_b:
#   I_mb = sum Q_n [eps0 Delta eps E_par . E_par - Delta(1 / eps_nn) D_n^2 / eps0] dA,  I_pe = sum eps0 E . Delta eps E,
# all quantities complex, omega the complex frequency. Then for the displacement alpha Q
#   g_om = d Re omega / d alpha = Re (1),   d kappa / d alpha = 2 Im (1),
#   g0 = g_om x_zpf,   g_kappa = (d kappa / d alpha) x_zpf  (in rad/s; the table divides both by 2 pi).
# U runs over every cell / element, the absorbing layers with their complex stretch: x^T M x does not depend on where
# the layer starts or how it is graded (the stretch only changes the integration contour), while the |E|^2 energy of an
# open mode grows with the window. For non-dispersive media U equals half of int (eps0 eps E.E - mu0 mu H.H) dV, the
# quasi-normal-mode norm; its layer terms d(omega s) / d omega vanish for the same reason. Material dispersion and the
# stretch are frozen at the target wavelength as in the eigen-solve, so (1) is the exact first-order change of the
# frequency that solve reports, not of a dispersive one (that divides by the group factor: also left out before).
# Closed lossless cavity: S and M real, so x can be taken real, E . E = |E|^2 and D_n^2 = |D_n|^2 (H_z problems: E is
# imaginary for a real H_z, both I and U change sign), (1) is the old -(omega / 2) I / sum eps0 eps |E|^2, d kappa = 0.
# H_z grids solve for H: U = -mu0 x^T M x with M = mu (E . E and H . H have opposite signs), E = curl H / (j omega eps0
# eps) taken at the COMPLEX omega. Body of revolution: the resonance ~ exp(-j m phi) pairs with its twin ~ exp(+j m phi)
# = (E_r, -E_phi, E_z), so E_phi^2 enters with a minus sign, the phi-z and r-phi products cancel, and U = 2 pi eps0
# x^T M x in the solver's unknowns (E_r, E_z, r E_phi / j).
# What the difference means: the closed formula is off by O(1 / Q) in g_om and knows no d kappa. A uniform scaling of a
# body in open space, for instance, has d omega = -omega d L / L with the full complex omega.
# Only the TOTAL d kappa / d alpha follows. Splitting it into absorption, radiation and a waveguide port needs the
# change of the field itself (each partial rate is a quadratic form of the field, not an eigenvalue): not reported.
# Refused (OpenNormError): media without a reciprocal pencil (gyration, Bloch phase, eps_xy on H_z grids), a degenerate
# partner (the solver's vectors are an arbitrary mixture; travelling pairs even have x^T M x = 0) and a norm that
# cancels (|x^T M x| << |x|^T |M| |x|: near an exceptional point). Cross-section modes (em_modes) keep the power norm.
# Accuracy: the eigenvectors are converged to ~1e-6, so d kappa / d alpha has an error of ~1e-6 x 2 |g_om|: it means
# something only while the relative change of kappa is above ~1e-6 Q of that of omega.
import math

import numpy as np

from ...core.constants import C0, EPS0
from ..em.eigenfrequency import PML_WARN_FRACTION, q_is_bound
from ..em.resonance_shape import choice_messages

OPTICAL_NORMALISATIONS = ('automatic', 'open', 'closed')
DISSIPATIVE_COLUMNS = ('dkappa_dx', 'g_kappa', 'g0_closed')   # the last OPTOMECHANICS_TABLE_COLUMNS
DISSIPATIVE_UNITS = ('rad/s/m', 'Hz', 'Hz')
DEGENERATE_RELATIVE = 1e-6      # |omega_a / omega_b - 1| below which two resonances of one solve count as degenerate
RIGIDITY_FLOOR = 1e-3           # |x^T M x| / (|x|^T |M| |x|) below which the open norm counts as cancelled
DISSIPATIVE_SHARE = 0.05        # |g_kappa| / (2 |g0|) above which the dispersive quantum formulas are no longer enough
_DIFFERENCE = 0.01              # relative |g0_closed - g0| above which a note says so
_COUPLED_SHARE = 0.01           # rows with |g0| (or |g_kappa| / 2) below this share of the largest are not compared
LOW_Q = 1e3                     # an unavailable open form is worth a warning below this Q (error ~1 / Q)


class OpenNormError(ValueError):
    """The open-cavity (unconjugated) normalisation does not exist for this resonance; the text says why."""


def squared(values, conjugate=True):
    """|v|^2 of the closed-cavity form (conjugate) or v^2 of the open-cavity one."""
    return np.abs(values) ** 2 if conjugate else np.asarray(values) ** 2


def doubled_product(first, second, conjugate=True):
    """2 Re(conj(a) b) of the closed-cavity form (conjugate) or 2 a b of the open-cavity one."""
    return 2.0 * (np.conj(first) * second).real if conjugate else 2.0 * np.asarray(first) * second


# ---- the open norm of a solved resonance ----
def _check_partner(solve, number, name):
    """OpenNormError when another resonance of the solve (of the same azimuthal order) has the same frequency."""
    resonance = solve.resonances[number - 1]
    omega = complex(resonance.omega)
    order = getattr(resonance, 'azimuthal_order', None)
    for other_number, other in enumerate(solve.resonances, start=1):
        if other_number == number or getattr(other, 'azimuthal_order', None) != order:
            continue
        if abs(complex(other.omega) - omega) <= DEGENERATE_RELATIVE * abs(omega):
            raise OpenNormError(f"optical resonances {number} and {other_number} of '{name}' are degenerate: the "
                                'solver returns an arbitrary mixture of the two, and the vibration may couple them '
                                '(use the symmetry planes of the model to select one)')


def _guarded(norm, magnitude, name, number):
    """The complex norm; OpenNormError when it cancels against the sum of its magnitudes."""
    norm, magnitude = complex(norm), float(magnitude)
    if not (magnitude > 0.0 and math.isfinite(magnitude)):
        raise ValueError(f"optical resonance {number} of '{name}' vanishes: no perturbation formula")
    if abs(norm) < RIGIDITY_FLOOR * magnitude:
        raise OpenNormError(f"the unconjugated norm of optical resonance {number} of '{name}' cancels "
                            f'({abs(norm) / magnitude:.2g} of its magnitude): a travelling wave or an exceptional '
                            'point, where first-order perturbation theory does not hold')
    return norm


def _diagonal_norm(field, weights, name, number):
    products = np.asarray(weights) * np.asarray(field) ** 2
    return _guarded(np.sum(products), np.sum(np.abs(products)), name, number)


def _sparse_norm(vector, mass, name, number):
    vector = np.asarray(vector, dtype=np.complex128)
    magnitude = np.abs(vector)
    return _guarded(vector @ (mass @ vector), magnitude @ (abs(mass) @ magnitude), name, number)


def _pinned_2d(optical):
    """Host bool full-grid mask of the cells the 2D solve pins: PEC cells and the image cells of walls and mirrors."""
    from ...core.backend import to_host
    return np.asarray(to_host(optical._pinned_cells(optical.system.pec_cells)), dtype=bool)


def without_image_cells(optical, field):
    """E_z cells of an em_fdfd_ez resonance with the pinned cells set to 0: a pmc wall's image cells inside the window
    copy the field, and the open norm leaves them out."""
    return np.where(_pinned_2d(optical), 0.0, field)


def without_image_faces(optical, ex_faces, ey_faces) -> tuple:
    """(E_x on the hi-y faces, E_y on the hi-x faces) of an em_fdfd_hz resonance with the faces between two pinned
    cells set to 0: a pec wall's image cells copy H_z along the wall, and the open norm leaves those cells out."""
    pinned = _pinned_2d(optical)
    return (np.where(pinned & np.roll(pinned, -1, axis=1), 0.0, ex_faces),
            np.where(pinned & np.roll(pinned, -1, axis=0), 0.0, ey_faces))


def yee_2d_energy(optical, number) -> complex:
    """U of eq. (1) [V^2 F/m^2 m^2] of resonance `number` of a solved em_fdfd_ez / em_fdfd_hz physics (hz: -mu0 x^T M x)
    over the full grid; OpenNormError when the form does not exist."""
    from ...core.backend import to_host
    solve, system = optical.eigen_solve, optical.system
    _check_partner(solve, number, optical.name)
    if system.off_diagonal is not None:
        raise OpenNormError(f"optical physics '{optical.name}' has cells with eps_xy or a gyration: its grid operator "
                            'is not symmetric, so the open-cavity form does not hold')
    areas = optical._adjoint_symmetrizer()
    if areas is None:
        raise OpenNormError(f"optical physics '{optical.name}' has a Bloch phase or a medium without reciprocity: the "
                            'open-cavity form needs a symmetric operator')
    is_ez = system.polarization == 'ez'
    mass = np.asarray(to_host(system.cell_eps if is_ez else system.cell_mu), dtype=np.complex128)
    if system.cell_area_fractions is not None:
        mass = mass * np.asarray(to_host(system.cell_area_fractions))
    mass = np.where(_pinned_2d(optical), 0.0, mass)
    weights = np.asarray(to_host(areas), dtype=np.complex128).reshape(mass.shape) * mass
    norm = _diagonal_norm(solve.resonances[number - 1].field, weights, optical.name, number)
    return EPS0 * norm if is_ez else -norm / (EPS0 * C0 ** 2)


def yee_3d_energy(optical, number) -> complex:
    """U of eq. (1) of resonance `number` of a solved em_fdfd_3d physics on a tensor grid (live unknowns, stretched
    dual volumes)."""
    solve, system = optical.eigen_solve, optical.system
    _check_partner(solve, number, optical.name)
    if system.symmetrizer is None:
        raise OpenNormError(f"optical physics '{optical.name}' has a Bloch phase: the open-cavity form needs a "
                            'symmetric operator')
    return EPS0 * _diagonal_norm(solve.resonances[number - 1].field,
                                 np.asarray(system.symmetrizer) * np.asarray(system.mass), optical.name, number)


def nedelec_energy(optical, number) -> complex:
    """U of eq. (1) of resonance `number` of a solved em_fdfd_3d physics on tetrahedra (free unknowns, complex
    symmetric mass matrix with the absorbing shell)."""
    solve, system = optical.eigen_solve, optical.fem.system
    _check_partner(solve, number, optical.name)
    if not system.symmetric:
        raise OpenNormError(f"optical physics '{optical.name}' has a Bloch phase or a gyration: the open-cavity form "
                            'needs a symmetric operator')
    return EPS0 * _sparse_norm(solve.resonances[number - 1].field, system.mass, optical.name, number)


def body_of_revolution_energy(optical, number, coefficients) -> complex:
    """U of eq. (1) of resonance `number` of a solved em_fdfd_bor physics on triangles: 2 pi eps0 x^T M x of its stacked
    coefficients (fem_bor.resonance_coefficients), the pairing of the orders m and -m."""
    _check_partner(optical.eigen_solve, number, optical.name)
    return 2.0 * math.pi * EPS0 * _sparse_norm(coefficients, optical.assembly.mass, optical.name, number)


def open_energy(choice, q_factor, compute) -> tuple:
    """(U or None, reason): compute() -> U when the coupling is to use the open form: choice 'open', or 'automatic' for
    a resonance with a finite Q. None with '' = the closed form is wanted (or exact: Q = inf); None with a reason = the
    open form does not exist ('automatic'; 'open' raises ValueError)."""
    if choice not in OPTICAL_NORMALISATIONS:
        raise ValueError(f"optical normalisation must be one of {', '.join(OPTICAL_NORMALISATIONS)}, got {choice!r}")
    if choice == 'closed' or (choice == 'automatic' and not math.isfinite(q_factor)):
        return None, ''
    try:
        return compute(), ''
    except OpenNormError as exc:
        if choice == 'open':
            raise ValueError(f"{exc}; optical_normalisation 'closed' uses the closed-cavity formula") from exc
        return None, str(exc)


# ---- table rows ----
def coupling_rates(closed, opened, lossless) -> tuple:
    """(g_om moving boundary, g_om photoelastic, d kappa / dx, closed g_om) [rad/s/m] of the complex frequency changes
    (moving boundary, photoelastic) per displacement of the closed form and of the open one (None: not used; d kappa /
    dx is then 0 for a lossless resonance, else NaN)."""
    closed_total = complex(closed[0]).real + complex(closed[1]).real
    if opened is None:
        return complex(closed[0]).real, complex(closed[1]).real, 0.0 if lossless else math.nan, closed_total
    moving, photo = complex(opened[0]), complex(opened[1])
    return moving.real, photo.real, 2.0 * (moving + photo).imag, closed_total


def coupling_notes(table, choice, reason, q_factor) -> list:
    """[(log level, text)] of a filled coupling table: why the open form is missing, how far the closed formula is off,
    a dissipative part that is not small."""
    columns = list(table['columns'])
    rows = table['rows']
    label = f"optical mode {table['optical_mode']} of '{table['optical_physics']}'"
    notes = []
    lossy = q_factor is not None and math.isfinite(q_factor)
    if reason:
        notes.append(('warning' if abs(q_factor) < LOW_Q else 'info',
                      f'{reason}. The closed-cavity formula is used for {label} (Q = {q_factor:.4g}, error of order '
                      '1 / Q); dkappa_dx is not known'))
    elif choice == 'closed' and lossy and abs(q_factor) < LOW_Q:
        notes.append(('warning', f"{label} has Q = {q_factor:.4g}: the closed-cavity formula (optical_normalisation "
                                 "'closed') is off by about 1 / Q and knows no dissipative coupling"))
    if not rows:
        return notes

    def column(name):
        return np.array([float(row[columns.index(name)]) for row in rows])

    dispersive, dissipative, closed = column('g0'), column('g_kappa'), column('g0_closed')
    if not np.all(np.isfinite(dissipative)):
        return notes
    size = np.maximum(np.abs(dispersive), 0.5 * np.abs(dissipative))   # |d omega| of the complex frequency, per part
    compared = np.flatnonzero(size > _COUPLED_SHARE * float(np.max(size))) if np.max(size) > 0.0 else []
    if len(compared) == 0:
        return notes
    difference = np.abs(closed - dispersive)[compared] / size[compared]
    worst = int(compared[int(np.argmax(difference))])
    if float(np.max(difference)) > _DIFFERENCE:
        notes.append(('info', f'{label} is open or lossy (Q = {q_factor:.4g}): the closed-cavity formula would give '
                              f'g0 / 2 pi = {closed[worst]:.4g} Hz for vibration mode {int(rows[worst][0])} instead of '
                              f'{dispersive[worst]:.4g} Hz (columns g0_closed and g0)'))
    share = 0.5 * np.abs(dissipative)[compared] / np.maximum(np.abs(dispersive)[compared], 1e-300)
    strongest = int(compared[int(np.argmax(share))])
    if float(np.max(share)) > DISSIPATIVE_SHARE:
        notes.append(('info', f'vibration mode {int(rows[strongest][0])} also changes the linewidth of {label}: '
                              f'g_kappa / 2 pi = {dissipative[strongest]:.4g} Hz against g0 / 2 pi = '
                              f'{dispersive[strongest]:.4g} Hz (dissipative coupling, column g_kappa)'))
    return notes


def absorbed_messages(optical, number) -> list:
    """[(level, text)]: a warning where optical resonance `number` has much of its energy in the absorbing layer, with a
    better one of the same azimuthal order: the first (nearest the target) that has little, else the one with least. The
    text is the same for every coupling to that resonance. [] for cross-section modes (em_modes: no eigen_solve)."""
    solve = getattr(optical, 'eigen_solve', None)
    if solve is None:
        return []
    resonances = solve.resonances
    chosen = resonances[number - 1]
    if not chosen.pml_fraction > PML_WARN_FRACTION:
        return []
    order = getattr(chosen, 'azimuthal_order', None)
    best = min((index for index, other in enumerate(resonances) if getattr(other, 'azimuthal_order', None) == order),
               key=lambda index: max(resonances[index].pml_fraction, PML_WARN_FRACTION))
    if resonances[best].pml_fraction > 0.5 * chosen.pml_fraction:       # the first with little has hardly less
        best = min(range(len(resonances)), key=lambda index: (
            getattr(resonances[index], 'azimuthal_order', None) != order, resonances[index].pml_fraction))
    other = resonances[best]
    if other.pml_fraction > 0.5 * chosen.pml_fraction:
        remedy = ('No other one found has much less: move wavelength to the resonance you mean, raise '
                  'n_optical_resonances, or move the absorbing layer further away')
    else:
        remedy = (f'Resonance {best + 1} ({other.text()}) has {other.pml_fraction:.2g}: if you mean it, set '
                  f'optical_mode {best + 1}')
    return [('warning', f"optical resonance {number} of '{optical.name}' ({chosen.text()}) has a share of "
                        f'{chosen.pml_fraction:.2g} of its energy in the absorbing layer (pml_fraction, above '
                        f'{PML_WARN_FRACTION:g}): a mode of that layer, whose coupling means nothing, or one that '
                        f'radiates strongly. {remedy}')]


def resonance_messages(optical, number) -> list:
    """absorbed_messages, else em.resonance_shape.choice_messages (walls instead of the body, not the fundamental
    mode); else a decay rate lost in the error of the solve."""
    messages = absorbed_messages(optical, number) or choice_messages(optical, number)
    solve = getattr(optical, 'eigen_solve', None)
    if messages or solve is None or not q_is_bound(solve.resonances[number - 1]):
        return messages
    return [('info', f"optical resonance {number} of '{optical.name}' ({solve.resonances[number - 1].text()}) decays "
                     'more slowly than the solve can resolve: the coupling treats it as lossless (optical_q_factor = '
                     'inf). A loss of the materials in the model gives it a linewidth')]


def finish_table(table, coupling, overlap, optical) -> dict:
    """Add the normalisation extras to a filled coupling table (optical_normalisation 'open' / 'closed',
    optical_q_factor, notes) and keep the (level, text) messages on the coupling for the study log: mode_messages, about
    the resonance of `optical` itself (the study logs them once for all couplings to it), and messages."""
    table['optical_normalisation'] = 'closed' if overlap.open is None else 'open'
    table['optical_q_factor'] = overlap.q_factor
    coupling.messages = coupling_notes(table, coupling.optical_normalisation, overlap.open_reason, overlap.q_factor)
    coupling.mode_messages = resonance_messages(optical, coupling.optical_mode)
    table['notes'] = [text for _, text in (*coupling.mode_messages, *coupling.messages)]
    return table
