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
#
# Bent walls (law = laws.SurfaceLaw: U + s C, s = sigma / rho). E is no longer convex: on a wall concave by kappa it
# falls without limit as the film closes over the axis (h -> 1 / kappa), and the film is a local minimum that ends where
# A stops being positive definite (Cole-Saam: 3 alpha / h^4 = s / (R - h)^2 in a long hole; the bending stiffness holds
# thicker films in a short one). mu(h) is concave below that limit, so Newton from a start below the solution (the flat
# film without the help of concave walls) rises to it without passing. Every iterate is checked: kappa h >
# MAX_BEND_FRACTION, or A not positive definite (Sylvester: the signs of its pivots, counted only where some f <= 0,
# else A is positive by construction) raises WallFills with the place. That holds for held volumes too, where a fixed
# amount of helium could stop one such mode. A given start that fails is dropped and the own one tried: a neighbouring
# solution beyond the limit never decides. A step takes at most BOUNDARY_FRACTION of the distance to the axis.
# Convex walls: s C' <= support = s sum max(-kappa, 0) carries a film up to V - mu_0 > -support.
# Free surfaces of filled volumes (FilmSpace.free_surface; the law must know them): there U = 0 and h is a height of
# either sign, -(sigma / rho) lap h + V = mu_0. Thickness limits, start values and healing length are those of the film
# elements; A stays positive because every free surface hangs on film elements at its rim.
# Convex edges (edges = convex_edges.EdgeForce): the points p on them add rho sum w g(h, mu_0 - V) v to F and rho
# sum w g' u v to A. g is linear in mu_0 with the slope -h: where c multiplies mu_0 stands c + sum w h v, in A the mu_0
# of the last step, and the energy of a step is taken at its own mu_0. The held volume stays c^T h: the helium in the
# wedge of an edge is not counted. An edge with g' < 0 (thick film on a tiny body) goes into A
# as 0; in the solution A with the true g' must be positive definite. A thin strip along an edge would set
# healing_length: the film counts there as thick as on half of its area.
from dataclasses import dataclass

import numpy as np

from .convex_edges import typical_thickness
from .laws import NoFiniteFilm, WallFills, healing_length

RELATIVE_TOLERANCE = 1e-9       # largest |delta / h| of the last full step (the next one would be ~ its square)
MAX_ITERATIONS = 80
BOUNDARY_FRACTION = 0.9
ARMIJO_FRACTION = 1e-4
MAX_HALVINGS = 40
START_DEFICIT_FRACTION = 1e-3   # start: V - mu_0 at least this x its mean (points held up by surface tension only)
MAX_BEND_FRACTION = 0.5         # kappa h: beyond it the film is no thin layer on its wall
_POINT_NAMES = {'line': 'x', 'planar': '(x, y)', 'outline': '(r, z)', 'surface': '(x, y, z)'}


@dataclass(frozen=True, eq=False)
class StaticProfile:
    """Static thickness of a film."""
    thickness: np.ndarray            # (n_dofs,) h [m] on the space's dofs; heights inside free surfaces
    chemical_potential: np.ndarray   # (n_components,) mu_0 [m^2/s^2] of each part
    volume: np.ndarray               # (n_components,) [m^3] of each part: film + free surfaces against their planes
    minimum: float                   # [m] over dofs and quadrature points of the film elements
    maximum: float
    healing_length: float            # [m] sqrt(sigma / (rho f)), the shortest over the film: resolve it with the mesh
    iterations: int
    last_change: float               # largest |delta h / h| of the last step


def solve_static_profile(space, law, density, surface_tension, potential=0.0, *, chemical_potential=None, volume=None,
                         start=None, solver=None, name='superfluid film', tolerance=RELATIVE_TOLERANCE,
                         wall_name=None, edges=None) -> StaticProfile:
    """StaticProfile on a FilmSpace of azimuthal order 0. law: laws.VanDerWaals (arrays per element: (m, 1)) or
    laws.SurfaceLaw (needed with free surfaces); density rho [kg/m^3] and surface_tension sigma [N/m] >= 0: numbers;
    potential: V [m^2/s^2], a coefficient; exactly one of chemical_potential (mu_0 [m^2/s^2], a number or
    (n_components,)) and volume ([m^3], see the header; a line: cross-section x depth; the volume inside filled volumes
    is not part of it); start: (n_dofs,) thickness to begin with (e.g. the last step of a sweep); solver: a
    SparseDirectSolver (None: a host one); name: for messages and the iteration log; wall_name: f(film element) -> text
    that names the wall under it in the message of WallFills (a ValueError); edges: convex_edges.EdgeForce of the space
    and the law, None without convex edges. A WallFills or RuntimeError of the iteration
    carries the iterate it stopped at, thickness and chemical_potential; WallFills also film_element, its place."""
    from ...solvers.sparse_direct import SparseDirectSolver
    if space.azimuthal_order or space.held.any():
        raise ValueError(f'{name}: the static thickness is even about the axis and every mirror plane; solve it on a '
                         'film space of azimuthal order 0 without held dofs')
    if (chemical_potential is None) == (volume is None):
        raise ValueError(f'{name}: give either the chemical potential (reservoir) or the held volume of the film')
    density, surface_tension = float(density), float(surface_tension)
    if not (density > 0.0 and surface_tension >= 0.0):
        raise ValueError(f'{name}: need a density > 0 and a surface tension >= 0, got {density!r}, {surface_tension!r}')
    _check_law(space, law, density, surface_tension, name)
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
        _require_film(space, law, potential, mu_0, name, edges)
    tension = space.stiffness(surface_tension)
    log = _iteration_stream(name, tolerance)

    def descend(guess):
        h = _start(space, law, potential, mu_0, measure, target if held else None, guess, name)
        return _newton(space, law, density, potential, measure, tension, mu_0, h, held, shared, solver, tolerance, name,
                       log, wall_name, edges)
    try:
        h, mu_0, iteration, change = descend(start)
    except WallFills:
        if start is None:
            raise
        h, mu_0, iteration, change = descend(None)
    local = space.values_at_quadrature(h)
    lengths = healing_length(local if edges is None else np.maximum(local, typical_thickness(space, local)), law,
                             surface_tension, density)
    coated, coated_dofs = _film_part(space)
    return StaticProfile(thickness=h, chemical_potential=mu_0, volume=space.component_sums(measure * h),
                         minimum=float(min(h[coated_dofs].min(), local[coated].min())),
                         maximum=float(max(h[coated_dofs].max(), local[coated].max())),
                         healing_length=float(np.min(lengths)), iterations=iteration, last_change=change)


def _newton(space, law, density, potential, measure, tension, mu_0, h, held, shared, solver, tolerance, name, log,
            wall_name, edges) -> tuple:
    """(h, mu_0, iterations, last change) of the damped Newton iteration from h (module header); WallFills."""
    from ...solvers.cudss_factor import release_factor
    labels = space.component_of_dof
    stream, record = log
    coated, coated_dofs = _film_part(space)
    inside = None if coated is Ellipsis else ~coated_dofs                  # dofs inside free surfaces
    raised, bent_edges = measure, 0.0                                      # what mu_0 lifts, energy at convex edges
    if edges is not None and held:                                         # a first mu_0 for A
        local = space.values_at_quadrature(h)
        mean, areas = (space.component_sums(space.load(values))
                       for values in (law.chemical_potential(local) + potential, 1.0))
        mu_0 = np.broadcast_to(mean.sum() / areas.sum() if shared else mean / areas, mean.shape)
    factor, change = None, np.inf
    try:
        for iteration in range(1, MAX_ITERATIONS + 1):
            local = space.values_at_quadrature(h)
            if law.bends:
                _check_bend(space, law, local, name, wall_name)
            restoring = law.restoring(local)
            tangent = space.combine((1.0, space.mass(density * restoring)), (1.0, tension))
            if law.bends:
                _check_stable(space, law, local, restoring, tangent, name, wall_name)
            if edges is not None:
                there = edges.values(h)
                slopes = edges.slope(there, edges.pull(mu_0, potential))
                smooth, tangent = tangent, space.combine(
                    (1.0, tangent), (1.0, edges.matrix(density * np.maximum(slopes, 0.0))))
            try:
                factor = solver.factorize_host(tangent, real=True, symmetric=True, positive_definite=True,
                                               previous=factor)
            except RuntimeError as error:
                raise RuntimeError(f'{name}: the static film equation could not be factorised ({error})') from error
            force = space.load(density * (law.chemical_potential(local) + potential)) + tension @ h        # F_0
            if edges is not None:
                force = force + edges.load(density * edges.force(there, edges.pull(np.zeros_like(mu_0), potential)))
                raised = measure + edges.load(there)
            if held:
                free, lifted = factor.solve_host(-force), factor.solve_host(raised)
                # c^T (free + rho mu_0 lifted) = 0 per part, or over all parts
                falling = space.component_sums(measure * free)
                rising = space.component_sums(measure * lifted)
                if shared:
                    falling, rising = falling.sum(), rising.sum()
                mu_0 = np.broadcast_to(-falling / (density * rising), (space.n_components,)).copy()
                step = free + density * mu_0[labels] * lifted
            else:
                step = factor.solve_host(density * mu_0[labels] * raised - force)
            local_step = space.values_at_quadrature(step)
            relative, local_relative = step[coated_dofs] / h[coated_dofs], local_step[coated] / local[coated]
            change = float(max(np.abs(relative).max(), np.abs(local_relative).max()))
            if inside is not None and inside.any():
                change = max(change, float(np.abs(step[inside]).max() / h[coated_dofs].max()))
            if not np.isfinite(change):
                raise RuntimeError(f'{name}: the static thickness diverged in Newton iteration {iteration}')
            if record is not None:
                record(stream, iteration, change)
            deepest = float(max((-relative).max(), (-local_relative).max()))
            if law.bends:
                deepest = max(deepest, law.closing_fraction(local, local_step))
            length = 1.0 if deepest <= BOUNDARY_FRACTION else BOUNDARY_FRACTION / deepest
            curvature, bending = float(step @ (tangent @ step)), float(step @ (tension @ step))
            for _ in range(MAX_HALVINGS):
                if edges is not None:
                    bent_edges = density * edges.integral(edges.energy_remainder(
                        there, edges.pull(mu_0, potential), length * edges.values(step)))
                gain = (bent_edges - length * curvature + 0.5 * length ** 2 * bending
                        + density * float(space.integral(law.energy_remainder(local, length * local_step))))
                if gain <= -ARMIJO_FRACTION * length * curvature:
                    break
                length *= 0.5
            else:
                raise RuntimeError(f'{name}: no step lowers the film energy in Newton iteration {iteration} (largest '
                                   f'relative change {change:.3g})')
            h = h + length * step
            if change <= tolerance and length == 1.0:
                if edges is not None and slopes.min() < 0.0:
                    _check_edges(space, edges, smooth, density * slopes, there, name)
                break
        else:
            raise RuntimeError(f'{name}: the static thickness did not converge in {MAX_ITERATIONS} Newton iterations '
                               f'(relative change {change:.3g}): check the potentials and the thickness range')
    except (WallFills, RuntimeError) as error:
        error.thickness, error.chemical_potential = h, mu_0
        raise
    finally:
        release_factor(factor)
    return h, mu_0, iteration, change


def _film_part(space) -> tuple:
    """(index of the film elements, index of their dofs): everything without free surfaces."""
    return (~space.free_surface, space.film_dofs) if space.free_surface.any() else (Ellipsis, Ellipsis)


def _check_law(space, law, density, surface_tension, name) -> None:
    """ValueError where law and space do not belong together."""
    free = np.zeros(space.n_elements, dtype=bool) if law.free is None else law.free[:, 0]
    if free.shape != space.free_surface.shape or (free != space.free_surface).any():
        raise ValueError(f'{name}: the film law and the film space differ in the free surfaces of filled volumes '
                         '(build the law with laws.SurfaceLaw.on_space)')
    if law.bends and not (law.density == density and law.surface_tension == surface_tension):
        raise ValueError(f'{name}: the film law holds the surface tension {law.surface_tension!r} N/m and the density '
                         f'{law.density!r} kg/m^3, the static equation {surface_tension!r} and {density!r}')
    if free.any():
        count, pieces = space._pieces
        if len(np.unique(pieces[space.film_dofs])) < count:
            raise ValueError(f'{name}: a free surface of a filled volume touches no film at its rim: nothing sets its '
                             'height. Coat a face beside the mouth')
        if not surface_tension > 0.0:
            raise ValueError(f'{name}: the free surface of a filled volume needs a surface tension > 0')


def _check_bend(space, law, local, name, wall_name) -> None:
    """WallFills where the film is no thin layer on a concave wall."""
    fraction = law.bend_fraction(local)
    worst = np.unravel_index(int(np.argmax(fraction)), fraction.shape)
    if fraction[worst] > MAX_BEND_FRACTION:
        raise _wall_fills(space, law, local, worst, name, wall_name,
                          f'more than {MAX_BEND_FRACTION:g} of the radius of its bend')


def _check_stable(space, law, local, restoring, tangent, name, wall_name) -> None:
    """WallFills where the film is no minimum of its energy: the tangent matrix is not positive definite."""
    from ...solvers.sparse_direct import superlu_counting_inertia
    weakest = np.where(space.free_surface[:, None], np.inf, restoring)
    worst = np.unravel_index(int(np.argmin(weakest)), weakest.shape)
    if weakest[worst] > 0.0:
        return
    try:
        inertia = superlu_counting_inertia(tangent)
    except RuntimeError:                                 # singular: at the limit
        inertia = None
    if inertia is None or inertia[0] < space.n_dofs:
        raise _wall_fills(space, law, local, worst, name, wall_name,
                          'and surface tension pulls it together faster than the wall holds it')


def _check_edges(space, edges, smooth, stiffness, thickness, name) -> None:
    """ValueError where the liquid at a convex edge is no minimum of the energy; smooth: A without the edges."""
    from ...solvers.sparse_direct import superlu_counting_inertia
    try:
        inertia = superlu_counting_inertia(space.combine((1.0, smooth), (1.0, edges.matrix(stiffness))))
    except RuntimeError:                                 # singular: at the limit
        inertia = None
    if inertia is None or inertia[0] < space.n_dofs:
        worst = int(np.argmin(stiffness))
        at = ', '.join(f'{float(value):.6g}' for value in space.points.reshape(-1, space.points.shape[-1])[
            edges.sample[worst]])
        raise ValueError(f'{name}: the film is not stable at the convex edge near {_POINT_NAMES[space.kind]} = '
                         f'({at}) m, where it is {float(thickness[worst]):.3g} m thick: the body is so small that '
                         'the helium gathers to a drop. Take less helium')


def _wall_fills(space, law, local, place, name, wall_name, reason) -> WallFills:
    at = ', '.join(f'{float(value):.6g}' for value in space.points[place])
    wall = '' if wall_name is None else f' of {wall_name(int(place[0]))}'
    bent = float(law.bend_fraction(local)[place])
    cause = ('The wall fills: treat the helium inside as a filled volume' if bent > 0.0
             else 'A film this thick does not stay on a body this small')
    error = WallFills(f'{name}: no thin film stays on the wall{wall} near {_POINT_NAMES[space.kind]} = ({at}) m. {cause}, or '
                      f'take less helium. There the film was {float(local[place]):.3g} m thick (kappa h = {bent:.2g}), {reason}')
    error.film_element = int(place[0])
    return error


def _require_film(space, law, potential, mu_0, name, edges=None) -> None:
    """ValueError for a part without a finite equilibrium film (module header: V - mu_0 + support > 0 on average)."""
    pull = space.component_sums(space.load(potential)) - mu_0 * space.component_sums(space.load(1.0))
    if law.bends:
        pull = pull + space.component_sums(space.load(law.support))
    if edges is not None:                                # g <= line + h (support - m)
        pull = pull + space.component_sums(edges.load(edges.line))
    if not (pull > 0.0).all():
        part = int(np.argmin(pull))
        raise NoFiniteFilm(
            f'{name}: film part {part + 1} of {space.n_components} has no finite equilibrium thickness: its mean '
            'potential does not lie above the chemical potential (raise the film above the reservoir level, lower the '
            'pressure ratio, or hold the volume instead)')


def _start(space, law, potential, mu_0, measure, volume, start, name) -> np.ndarray:
    """Starting thickness (n_dofs,), positive on the film, of the held volume(s) if given."""
    labels = space.component_of_dof
    coated, coated_dofs = _film_part(space)

    def scaled(h):
        """h x the ratio to the held volume, None if that is no positive number (heights < 0 on free surfaces)."""
        parts = space.component_sums(measure * h)
        ratio = volume / (parts.sum() if np.ndim(volume) == 0 else parts)
        if not (ratio > 0.0).all():
            return None
        return h * (ratio if np.ndim(volume) == 0 else ratio[labels])
    if start is not None:
        h = np.array(start, dtype=np.float64)
        if h.shape != (space.n_dofs,) or not ((h[coated_dofs] > 0.0).all()
                                              and (space.values_at_quadrature(h)[coated] > 0.0).all()):
            raise ValueError(f'{name}: the starting thickness must be > 0 on all {space.n_dofs} dofs of the film')
        if volume is None:
            return h
        h = scaled(h)
        if h is not None:
            return h
    if volume is not None:
        areas = space.component_sums(measure)
        h = np.broadcast_to(volume / areas.sum() if np.ndim(volume) == 0 else (volume / areas)[labels],
                            (space.n_dofs,)).copy()
        if not np.any(law.support):
            return h
        # convex walls hold less than the mean thickness: the flat film at one chemical potential with their support
        flat = -law.vdw.chemical_potential(space.values_at_quadrature(h))
        return scaled(_film_average(space, law.vdw.equilibrium_thickness(flat + law.support)))
    deficit = potential - mu_0[space.component_of_element][:, None]
    if law.bends:
        deficit = deficit + law.support
    parts = space.component_sums(space.load(deficit)) / space.component_sums(measure)        # > 0: _require_film
    floor = START_DEFICIT_FRACTION * parts[space.component_of_element][:, None]
    h = _film_average(space, law.vdw.equilibrium_thickness(np.maximum(deficit, floor)))
    if (space.values_at_quadrature(h)[coated] <= 0.0).any():     # a quadratic interpolant of values > 0 may undershoot
        h = np.full(space.n_dofs, float(h.min()))
    return h


def _film_average(space, thickness) -> np.ndarray:
    """nodal_average over the film elements; inside free surfaces the mean of the film part around them."""
    if not space.free_surface.any():
        return space.nodal_average(thickness)
    coated = np.broadcast_to(~space.free_surface[:, None], thickness.shape).astype(np.float64)
    inside, labels = ~space.film_dofs, space.component_of_dof
    share = space.nodal_average(coated)
    means = space.component_sums(space.load(thickness * coated)) / space.component_sums(space.load(coated))
    return np.where(inside, means[labels], space.nodal_average(thickness * coated) / np.where(inside, 1.0, share))


def _iteration_stream(name, tolerance) -> tuple:
    from ...core import iteration_log
    if iteration_log.active_log() is None:
        return None, None
    stream = iteration_log.IterationStream(
        f'{name}/static_film', name, 'finding the static film thickness', 'damped Newton iteration',
        'largest relative change of the thickness |dh / h|', tolerance=float(tolerance), solve_label='static profile')
    return stream, iteration_log.record
