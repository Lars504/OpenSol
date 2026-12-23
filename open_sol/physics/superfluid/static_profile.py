"""Equilibrium thickness of a film at rest: Newton solve of the static film equation at a given chemical potential (film
connected with a reservoir) or a held helium volume. Host numpy, scipy inside functions."""
# Equation (v_s = 0): U'(h) - (sigma / rho) lap h + V = mu_0, dh/dn = 0; V [m^2/s^2] = every other potential per mass at
# the quadrature points: g z, the optical mu_opt, the thermal -s (T - T0). It is the minimum of the strictly convex
#   E(h) = int rho [U(h) + (V - mu_0) h] + (sigma / 2) |grad h|^2 dA   (U'' = f > 0 for every h > 0),
# so the solution is unique and a damped Newton iteration finds it from any positive start:
#   A(h) delta = -F(h),   F = load(rho (U'(h) + V - mu_0)) + sigma S h,   A = mass(rho f(h)) + sigma S   (S = stiffness(1)).
# Safeguards: a step takes at most the fraction BOUNDARY_FRACTION of any local thickness (h > 0 at every dof and
# quadrature point), then halves until E falls (Armijo). The energy change is summed without cancellation,
#   dE(t) = -t delta^T A delta + (t^2 / 2) sigma delta^T S delta + int rho [U(h + t delta) - U(h) - U'(h) t delta] dA.
# From far too thin h grows by 4/3 per step, from far too thick it falls to 1/10, near the solution it converges
# quadratically.
# Held volume: c^T h = volume (c = load(1), on one part or all) with the multiplier rho mu_0. Every step solves
#   A delta = rho mu_0 c - F_0,   c^T delta = 0   (F_0 = F at mu_0 = 0),
# with one factor of A and two right-hand sides; A has no coupling between separate parts, so A^-1 c of all parts comes
# from one solve. volume as one number: the parts exchange helium through the vapour (one mu_0); one number per part:
# each keeps its own.
# Integrating the equation over a part gives int alpha / h^3 dA = int (V - mu_0) dA: no film where that is <= 0.
from dataclasses import dataclass

import numpy as np

from .laws import healing_length

RELATIVE_TOLERANCE = 1e-9       # largest |delta / h| of the last full step (the next one would be ~ its square)
MAX_ITERATIONS = 80
BOUNDARY_FRACTION = 0.9
ARMIJO_FRACTION = 1e-4
MAX_HALVINGS = 40
START_DEFICIT_FRACTION = 1e-3   # start: V - mu_0 at least this x its mean (points held up by surface tension only)


@dataclass(frozen=True, eq=False)
class StaticProfile:
    """Static thickness of a film."""
    thickness: np.ndarray            # (n_dofs,) h [m] on the space's dofs
    chemical_potential: np.ndarray   # (n_components,) mu_0 [m^2/s^2] of each part
    volume: np.ndarray               # (n_components,) [m^3] of each part
    minimum: float                   # [m] over dofs and quadrature points
    maximum: float
    healing_length: float            # [m] sqrt(sigma / (rho f)), the shortest over the film: resolve it with the mesh
    iterations: int
    last_change: float               # largest |delta h / h| of the last step


def solve_static_profile(space, law, density, surface_tension, potential=0.0, *, chemical_potential=None, volume=None,
                         start=None, solver=None, name='superfluid film', tolerance=RELATIVE_TOLERANCE) -> StaticProfile:
    """StaticProfile on a FilmSpace of azimuthal order 0. law: laws.VanDerWaals (arrays per element: (m, 1)); density rho
    [kg/m^3] and surface_tension sigma [N/m] >= 0: numbers; potential: V [m^2/s^2], a coefficient; exactly one of
    chemical_potential (mu_0 [m^2/s^2], a number or (n_components,)) and volume ([m^3], see the header; a line:
    cross-section x depth); start: (n_dofs,) thickness to begin with (e.g. the last step of a sweep); solver: a
    SparseDirectSolver (None: a host one); name: for messages and the iteration log."""
    from ...solvers.cudss_factor import release_factor
    from ...solvers.sparse_direct import SparseDirectSolver
    if space.azimuthal_order or space.held.any():
        raise ValueError(f'{name}: the static thickness is even about the axis and every mirror plane; solve it on a '
                         'film space of azimuthal order 0 without held dofs')
    if (chemical_potential is None) == (volume is None):
        raise ValueError(f'{name}: give either the chemical potential (reservoir) or the held volume of the film')
    density, surface_tension = float(density), float(surface_tension)
    if not (density > 0.0 and surface_tension >= 0.0):
        raise ValueError(f'{name}: need a density > 0 and a surface tension >= 0, got {density!r}, {surface_tension!r}')
    solver = SparseDirectSolver(backend='cpu') if solver is None else solver
    potential = space.at_quadrature(potential)
    if np.iscomplexobj(potential):
        raise ValueError(f'{name}: the static potential must be real (a phasor drives LinearFilm, not the film at rest)')
    potential = potential.astype(np.float64)
    measure = space.load(1.0)                                              # c: c^T h = volume
    held = volume is not None
    shared = held and np.ndim(volume) == 0                                 # one mu_0 for every part
    if held:
        target = np.asarray(volume, dtype=np.float64)
        if not ((target > 0.0).all() and target.shape in ((), (space.n_components,))):
            raise ValueError(f'{name}: the held volume must be > 0, one number or one per film part '
                             f'({space.n_components})')
        mu_0 = np.zeros(space.n_components)
    else:
        mu_0 = np.broadcast_to(np.asarray(chemical_potential, dtype=np.float64), (space.n_components,)).copy()
        _require_film(space, potential, mu_0, name)
    h = _start(space, law, potential, mu_0, measure, target if held else None, start, name)

    tension = space.stiffness(surface_tension)
    labels = space.component_of_dof
    stream, record = _iteration_stream(name, tolerance)
    factor, change = None, np.inf
    try:
        for iteration in range(1, MAX_ITERATIONS + 1):
            local = space.values_at_quadrature(h)
            tangent = space.combine((1.0, space.mass(density * law.restoring(local))), (1.0, tension))
            try:
                factor = solver.factorize_host(tangent, real=True, symmetric=True, positive_definite=True,
                                               previous=factor)
            except RuntimeError as error:
                raise RuntimeError(f'{name}: the static film equation could not be factorised ({error})') from error
            force = space.load(density * (law.chemical_potential(local) + potential)) + tension @ h        # F_0
            if held:
                free, lifted = factor.solve_host(-force), factor.solve_host(measure)
                # c^T (free + rho mu_0 lifted) = 0 per part, or over all parts
                falling = space.component_sums(measure * free)
                rising = space.component_sums(measure * lifted)
                if shared:
                    falling, rising = falling.sum(), rising.sum()
                mu_0 = np.broadcast_to(-falling / (density * rising), (space.n_components,)).copy()
                step = free + density * mu_0[labels] * lifted
            else:
                step = factor.solve_host(density * mu_0[labels] * measure - force)
            local_step = space.values_at_quadrature(step)
            change = float(max(np.abs(step / h).max(), np.abs(local_step / local).max()))
            if not np.isfinite(change):
                raise RuntimeError(f'{name}: the static thickness diverged in Newton iteration {iteration}')
            if record is not None:
                record(stream, iteration, change)
            deepest = float(max((-step / h).max(), (-local_step / local).max()))
            length = 1.0 if deepest <= BOUNDARY_FRACTION else BOUNDARY_FRACTION / deepest
            curvature, bending = float(step @ (tangent @ step)), float(step @ (tension @ step))
            for _ in range(MAX_HALVINGS):
                gain = (-length * curvature + 0.5 * length ** 2 * bending
                        + density * float(space.integral(law.energy_remainder(local, length * local_step))))
                if gain <= -ARMIJO_FRACTION * length * curvature:
                    break
                length *= 0.5
            else:
                raise RuntimeError(f'{name}: no step lowers the film energy in Newton iteration {iteration} (largest '
                                   f'relative change {change:.3g})')
            h = h + length * step
            if change <= tolerance and length == 1.0:
                break
        else:
            raise RuntimeError(f'{name}: the static thickness did not converge in {MAX_ITERATIONS} Newton iterations '
                               f'(relative change {change:.3g}): check the potentials and the thickness range')
    finally:
        release_factor(factor)
    local = space.values_at_quadrature(h)
    lengths = healing_length(local, law, surface_tension, density)
    return StaticProfile(thickness=h, chemical_potential=mu_0, volume=space.component_sums(measure * h),
                         minimum=float(min(h.min(), local.min())), maximum=float(max(h.max(), local.max())),
                         healing_length=float(np.min(lengths)), iterations=iteration, last_change=change)


def _require_film(space, potential, mu_0, name) -> None:
    """ValueError for a part without a finite equilibrium film (module header, last line)."""
    pull = space.component_sums(space.load(potential)) - mu_0 * space.component_sums(space.load(1.0))
    if not (pull > 0.0).all():
        part = int(np.argmin(pull))
        raise ValueError(f'{name}: film part {part + 1} of {space.n_components} has no finite equilibrium thickness: its '
                         'mean potential does not lie above the chemical potential (raise the film above the reservoir '
                         'level, lower the pressure ratio, or hold the volume instead)')


def _start(space, law, potential, mu_0, measure, volume, start, name) -> np.ndarray:
    """Positive starting thickness (n_dofs,), of the held volume(s) if given."""
    labels = space.component_of_dof
    if start is not None:
        h = np.array(start, dtype=np.float64)
        if h.shape != (space.n_dofs,) or not ((h > 0.0).all() and (space.values_at_quadrature(h) > 0.0).all()):
            raise ValueError(f'{name}: the starting thickness must be > 0 on all {space.n_dofs} dofs of the film')
        if volume is None:
            return h
        parts = space.component_sums(measure * h)
        return h * ((volume / parts.sum()) if np.ndim(volume) == 0 else (volume / parts)[labels])
    if volume is not None:
        areas = space.component_sums(measure)
        return np.broadcast_to(volume / areas.sum() if np.ndim(volume) == 0 else (volume / areas)[labels],
                               (space.n_dofs,)).copy()
    deficit = potential - mu_0[space.component_of_element][:, None]
    parts = space.component_sums(space.load(deficit)) / space.component_sums(measure)        # > 0: _require_film
    floor = START_DEFICIT_FRACTION * parts[space.component_of_element][:, None]
    h = space.nodal_average(law.equilibrium_thickness(np.maximum(deficit, floor)))
    if (space.values_at_quadrature(h) <= 0.0).any():     # a quadratic interpolant of positive values may undershoot
        h = np.full(space.n_dofs, float(h.min()))
    return h


def _iteration_stream(name, tolerance) -> tuple:
    from ...core import iteration_log
    if iteration_log.active_log() is None:
        return None, None
    stream = iteration_log.IterationStream(
        f'{name}/static_film', name, 'finding the static film thickness', 'damped Newton iteration',
        'largest relative change of the thickness |dh / h|', tolerance=float(tolerance), solve_label='static profile')
    return stream, iteration_log.record
