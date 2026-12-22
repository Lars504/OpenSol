"""Anhysteretic B-H curves of magnetostatics stage 4 (array-module agnostic, no cupy import): the Frohlich-Kennelly
curve B = mu0 H + J_s a H / (1 + a H), a = mu0 (mu_dc - 1) / J_s, with its closed-form secant reluctivity nu(|B|) (and
the secant permeability of |H| for magnetostatics_3d), and the tabulated piecewise-linear bh_curve with its secant
reluctivity |H| / B(|H|) (forward interpolation). Stage 5 (triangles, Newton): both curves B-indexed with the secant nu,
differential nu_d = d|H| / d|B| and energy density w(|B|) = int_0^B H dB (*_curve_terms); the table's magnetisation B -
mu0 H optionally scaled per point (scale=: the Curie law of curie.py). The H formulations: both curves H-indexed with
the secant mu, differential mu_d = d|B| / d|H| and co-energy W(|H|) = int_0^H B dH (*_coenergy_terms). The Anderson /
Picard loops' nonlinear set (nonlinear_set) and driver (run_saturation_loop) shared by the tensor 2D / 3D and tetrahedra
solvers."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import MU0

# setting nonlinear_method: 'auto' = 'anderson' on tensor meshes, 'newton' on triangles; Anderson-mixed or damped
# Picard on ln nu (tensor meshes), exact-tangent Newton with an energy line search (triangles)
NONLINEAR_METHODS = ('auto', 'anderson', 'picard', 'newton')
TENSOR_NONLINEAR_METHODS = ('anderson', 'picard')
TRIANGLE_NONLINEAR_METHODS = ('newton',)
ANDERSON_DEPTH = 5                           # iterates mixed by 'anderson'
_LOG_SERIES_LIMIT = 1e-3                     # x below which x - ln(1 + x) is summed as its series (no cancellation)
# float32 tensor loop: proposals in a row that do not halve the smallest change so far before the loop ends unconverged
FLOAT32_STALL_ITERATIONS = 20
# |B| within this fraction of a bh_curve node takes the stiffer adjacent slope as nu_d: round-off would put points of
# one uniform field on both sides of the kink, and a tangent mixing the sides is no descent direction (Newton stalls)
KINK_BAND = 1e-11


class Float32StallWatch:
    """Ends a single-precision saturation loop whose change stopped falling: the float32 CG stalls near a relative
    residual of ~1e-6, which leaves |B| of high-permeability cells jumping by ~1e-2 per solve (bh example)."""

    def __init__(self):
        self.smallest_change = math.inf
        self.iterations_since = 0
        self.last_change = math.nan
        self.stalled = False

    def check(self, proposal, state) -> bool:
        """True once FLOAT32_STALL_ITERATIONS proposals in a row missed half the smallest change (one sync)."""
        change = float(abs(proposal - state).max())
        self.last_change = change
        if change <= 0.5 * self.smallest_change:
            self.smallest_change, self.iterations_since = change, 0
        else:
            self.iterations_since += 1
        self.stalled = self.iterations_since >= FLOAT32_STALL_ITERATIONS
        return self.stalled

    def record_stop(self, picard) -> None:
        """Count the stopped loop as unconverged on picard (its run returned converged on the repeated state)."""
        picard.n_unconverged += 1
        picard.last_converged = False
        picard.last_warning = (
            f'{picard.label()}: stopped after {picard.last_iterations} iterations at single precision: the change '
            f'({self.last_change:.2e}, tolerance {picard.settings.tolerance:.1e}) did not halve in '
            f'{FLOAT32_STALL_ITERATIONS} iterations; the float32 CG stalls near a relative residual of ~1e-6, which '
            'leaves B in high-permeability cells off by up to percents: use a double or mixed linear solver')


def saturation_reluctivity(flux_density, relative_permeability, saturation_polarization, xp):
    """nu = H / B [m/H] at |B| = flux_density (>= 0) of the curve with initial mu_dc and J_s [T]; the linear 1 / (mu0
    mu_dc) where J_s <= 0 or mu_dc <= 1 (rationalised root: no cancellation at small B, exact limit at B = 0)."""
    saturating = (saturation_polarization > 0.0) & (relative_permeability > 1.0)
    polarization = xp.where(saturating, saturation_polarization, 1.0)
    # a [m/A]; 0 off the curve so the discarded branch stays finite (mu_dc < 1 would give a negative sqrt argument)
    slope = xp.where(saturating, MU0 * (relative_permeability - 1.0) / polarization, 0.0)
    linear_term = MU0 + slope * (polarization - flux_density)       # b of mu0 a H^2 + b H - B = 0
    root = xp.sqrt(linear_term * linear_term + 4.0 * MU0 * slope * flux_density)
    # b < 0 (B > J_s + mu0 / a, deep saturation): b + root cancels, so the plain root (root - b) / (2 mu0 a B) there
    negative = linear_term < 0.0
    secant = xp.where(negative, (root - linear_term) / (2.0 * MU0 * xp.where(negative, slope * flux_density, 1.0)),
                      2.0 / xp.where(negative, 1.0, linear_term + root))
    return xp.where(saturating, secant, 1.0 / (MU0 * relative_permeability))


def saturation_permeability(field_strength, relative_permeability, saturation_polarization, xp):
    """Secant relative permeability B / (mu0 H) = 1 + (mu_dc - 1) / (1 + a H) at |H| = field_strength (>= 0) of the
    same curve (H-based, magnetostatics_3d); mu_dc where J_s <= 0 or mu_dc <= 1."""
    saturating = (saturation_polarization > 0.0) & (relative_permeability > 1.0)
    polarization = xp.where(saturating, saturation_polarization, 1.0)
    slope = xp.where(saturating, MU0 * (relative_permeability - 1.0) / polarization, 0.0)   # a [m/A]
    return xp.where(saturating, 1.0 + (relative_permeability - 1.0) / (1.0 + slope * field_strength),
                    relative_permeability)


def _x_minus_log1p(x, xp):
    """x - ln(1 + x) for x >= 0 without cancellation at small x (series below _LOG_SERIES_LIMIT)."""
    series = x * x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)))
    return xp.where(x < _LOG_SERIES_LIMIT, series, x - xp.log1p(xp.where(x < _LOG_SERIES_LIMIT, 0.0, x)))


def saturation_curve_terms(flux_density, relative_permeability, saturation_polarization, xp):
    """(secant nu = H / B, differential nu_d = dH / dB [m/H], energy density w = int_0^B H dB [J/m^3]) at |B| =
    flux_density (>= 0) of the J_s curve (initial mu_dc); linear 1 / (mu0 mu_dc) and nu B^2 / 2 where J_s <= 0 or
    mu_dc <= 1. w = B H - mu0 H^2 / 2 - J_s (a H - ln(1 + a H)) / a at H = nu B."""
    secant = saturation_reluctivity(flux_density, relative_permeability, saturation_polarization, xp)
    saturating = (saturation_polarization > 0.0) & (relative_permeability > 1.0)
    polarization = xp.where(saturating, saturation_polarization, 1.0)
    slope = xp.where(saturating, MU0 * (relative_permeability - 1.0) / polarization, 1.0)   # a [m/A]
    field = secant * flux_density
    scaled = slope * field                                                                  # a H >= 0
    differential = xp.where(saturating, 1.0 / (MU0 + polarization * slope / (1.0 + scaled) ** 2), secant)
    energy = xp.where(saturating,
                      flux_density * field - 0.5 * MU0 * field * field
                      - polarization * _x_minus_log1p(scaled, xp) / slope,
                      0.5 * secant * flux_density * flux_density)
    return secant, differential, energy


def saturation_coenergy_terms(field_strength, relative_permeability, saturation_polarization, xp):
    """(secant mu = B / H, differential mu_d = dB / dH [H/m], co-energy W = int_0^H B dH [J/m^3]) at |H| =
    field_strength (>= 0) of the J_s curve B = mu0 H + J_s a H / (1 + a H), H-indexed (the H formulations: the same
    curve as saturation_curve_terms, in closed form both ways); linear mu0 mu_dc and mu H^2 / 2 where J_s <= 0 or mu_dc
    <= 1. W = mu0 H^2 / 2 + J_s (a H - ln(1 + a H)) / a: convex (mu_d > 0), the stored energy is H B - W."""
    saturating = (saturation_polarization > 0.0) & (relative_permeability > 1.0)
    polarization = xp.where(saturating, saturation_polarization, 1.0)
    slope = xp.where(saturating, MU0 * (relative_permeability - 1.0) / polarization, 1.0)   # a [m/A]
    scaled = slope * field_strength                                                         # a H >= 0
    knee = 1.0 / (1.0 + scaled)
    secant = xp.where(saturating, MU0 + polarization * slope * knee, MU0 * relative_permeability)
    differential = xp.where(saturating, MU0 + polarization * slope * knee * knee, secant)
    coenergy = xp.where(saturating,
                        0.5 * MU0 * field_strength * field_strength + polarization * _x_minus_log1p(scaled, xp) / slope,
                        0.5 * secant * field_strength * field_strength)
    return secant, differential, coenergy


def tabulated_coenergy_terms(field_strength, curve, xp, scale=None):
    """(secant mu = B / H, differential mu_d = dB / dH [H/m], co-energy W = int_0^H B dH [J/m^3]) at |H| =
    field_strength (>= 0, float64) of a BHCurve, H-indexed (the H formulations: the table's own direction, no
    inversion): B linear between the nodes, beyond the last node B_n + mu0 (H - H_n); W quadratic per segment from the
    node co-energies H_k B_k - w_k (the Legendre partners of node_energies: exact for the piecewise-linear table). mu_d
    is the segment slope; within KINK_BAND of a node above H = 0 the larger adjacent slope (as tabulated_curve_terms:
    the points of one uniform field must not straddle the kink with different tangents); at H = 0 the secant is the
    first segment's B_1 / H_1. scale (broadcast to field_strength; None = 1: the H types, which take no
    heat_magnetic_curie coupling): the Curie law's magnetisation scale at the same H, B = mu0 H + s (B_table - mu0 H)
    (the curve of scaled_tabulated_curve_terms)."""
    nodes_h, nodes_b = curve.field_strength, curve.flux_density
    count = nodes_h.shape[0]
    slopes = 1.0 / curve.segment_slopes                                       # dB / dH per segment
    node_slopes = xp.maximum(xp.concatenate((slopes[:1], slopes)), xp.concatenate((slopes, xp.full(1, MU0))))
    node_coenergy = nodes_h * nodes_b - curve.node_energies
    segment = xp.clip(xp.searchsorted(nodes_h, field_strength, side='right') - 1, 0, count - 2)
    step = field_strength - nodes_h[segment]
    slope = slopes[segment]
    flux = nodes_b[segment] + slope * step
    coenergy = node_coenergy[segment] + step * (nodes_b[segment] + 0.5 * slope * step)
    beyond = field_strength > curve.last_field_strength
    excess = field_strength - curve.last_field_strength
    flux = xp.where(beyond, curve.last_flux_density + MU0 * excess, flux)
    coenergy = xp.where(beyond, node_coenergy[-1] + excess * (curve.last_flux_density + 0.5 * MU0 * excess), coenergy)
    nearest = xp.where(step <= nodes_h[segment + 1] - field_strength, segment, segment + 1)
    at_node = (nearest > 0) & (xp.abs(field_strength - nodes_h[nearest]) <= KINK_BAND * nodes_h[nearest])
    differential = xp.where(at_node, node_slopes[nearest], xp.where(beyond, MU0, slope))
    positive = field_strength > 0.0
    secant = xp.where(positive, flux / xp.where(positive, field_strength, 1.0), 1.0 / curve.initial_reluctivity)
    if scale is not None:
        vacuum = 0.5 * MU0 * field_strength * field_strength
        secant = MU0 + scale * (secant - MU0)
        differential = MU0 + scale * (differential - MU0)
        coenergy = vacuum + scale * (coenergy - vacuum)
    return secant, differential, coenergy


def curve_energy_density(flux_magnitude, permeabilities, saturation, compact_curves, scale, xp, shares=None):
    """w_mag = int_0^B H dB [J/m^3] (k,) of the saturating items of the tensor 2D / 3D and tetrahedra loops at float64
    |B| = flux_magnitude (k,): the J_s curve of initial mu_dc per entry of permeabilities (k,) each (saturation None:
    linear nu B^2 / 2), the entries weighted by shares (per axis B_c^2 / |B|^2: the 2D tensor's per-axis J_s curves,
    exact for isotropic mu_dc; None: one entry, weight 1), then each B-H table (compact mask, curve) on its items,
    B-indexed (the curve the H-indexed loops propose from; scale: the Curie-law table scale (k,) or None)."""
    if shares is None:
        shares = (1.0,) * len(permeabilities)
    energy = 0.0
    for permeability, share in zip(permeabilities, shares):
        if saturation is None:
            density = 0.5 * flux_magnitude * flux_magnitude / (MU0 * permeability)
        else:
            density = saturation_curve_terms(flux_magnitude, permeability, saturation, xp)[2]
        energy = energy + share * density
    for mask, curve in compact_curves:
        energy = xp.where(mask, tabulated_curve_terms(flux_magnitude, curve, xp, scale)[2], energy)
    return energy


@dataclass(frozen=True, eq=False)
class BHCurve:
    """Piecewise-linear anhysteretic B-H table from the origin: strictly increasing float64 H [A/m] / B [T] nodes (xp
    arrays, origin first), the last node and the first segment's secant H_1 / B_1 [m/H] (the |B| -> 0 limit); per
    segment the slope dH / dB [m/H], per node the energy int_0^B_k H dB [J/m^3] and the stiffer adjacent slope (the
    last node beside the 1 / mu0 extension; B-indexed terms)."""
    field_strength: object
    flux_density: object
    last_field_strength: float
    last_flux_density: float
    initial_reluctivity: float
    segment_slopes: object
    node_energies: object
    node_slopes: object


def bh_curve(rows, xp=np):
    """BHCurve of resolved bh_curve rows [(H, B), ...]: an optional origin row (0, 0) first, then finite H, B > 0,
    both strictly increasing (the origin is prepended); ValueError naming the first offending row otherwise."""
    rows = [(float(row[0]), float(row[1])) for row in rows]
    first = 1 if rows and rows[0] == (0.0, 0.0) else 0
    if len(rows) <= first:
        raise ValueError('bh_curve needs at least one row (H, B) besides the origin (0, 0)')
    previous = (0.0, 0.0)
    for index in range(first, len(rows)):
        field_strength, flux_density = rows[index]
        if not (math.isfinite(field_strength) and math.isfinite(flux_density)):
            raise ValueError(f'bh_curve row {index + 1}: H and B must be finite, got {rows[index]}')
        if not (field_strength > previous[0] and flux_density > previous[1]):
            raise ValueError(f'bh_curve row {index + 1} {rows[index]}: H and B must both increase strictly from '
                             f'{previous} (the curve starts at the origin; only a first row may be (0, 0))')
        previous = rows[index]
    nodes = np.array([(0.0, 0.0)] + rows[first:], dtype=np.float64)
    field_steps, flux_steps = np.diff(nodes[:, 0]), np.diff(nodes[:, 1])
    node_energies = np.concatenate(([0.0], np.cumsum(0.5 * (nodes[:-1, 0] + nodes[1:, 0]) * flux_steps)))
    slopes = field_steps / flux_steps
    node_slopes = np.maximum(np.concatenate((slopes[:1], slopes)), np.concatenate((slopes, [1.0 / MU0])))
    return BHCurve(xp.asarray(nodes[:, 0]), xp.asarray(nodes[:, 1]), float(nodes[-1, 0]), float(nodes[-1, 1]),
                   float(nodes[1, 0] / nodes[1, 1]), xp.asarray(slopes), xp.asarray(node_energies),
                   xp.asarray(node_slopes))


def tabulated_reluctivity(field_strength, curve, xp, scale=None):
    """nu = |H| / B(|H|) [m/H] at |H| = field_strength (>= 0, float64) of a BHCurve (its arrays in xp): B interpolated
    linearly between the nodes, beyond the last node B_n + mu0 (H - H_n), at H = 0 the first segment's secant. scale
    (broadcast to field_strength; None = 1): the Curie law's magnetisation scale, B = mu0 H + scale (B_table(H) - mu0
    H) at the same H (curie.py)."""
    flux_density = xp.interp(field_strength, curve.field_strength, curve.flux_density)
    beyond = field_strength > curve.last_field_strength
    flux_density = xp.where(beyond, curve.last_flux_density + MU0 * (field_strength - curve.last_field_strength),
                            flux_density)
    initial = curve.initial_reluctivity
    if scale is not None:
        flux_density = MU0 * field_strength + scale * (flux_density - MU0 * field_strength)
        initial = 1.0 / (MU0 + scale * (1.0 / curve.initial_reluctivity - MU0))
    positive = field_strength > 0.0
    return xp.where(positive, field_strength / xp.where(positive, flux_density, 1.0), initial)


def tabulated_curve_terms(flux_density, curve, xp, scale=None):
    """(secant nu, differential nu_d [m/H], energy density w [J/m^3]) at |B| = flux_density (>= 0, float64) of a
    BHCurve, B-indexed: H(B) linear between the nodes (nu_d = the segment slope, w quadratic per segment), beyond the
    last node H_n + (B - B_n) / mu0; at B = 0 nu = the first segment's secant. The slope jumps at the nodes (w is C1):
    within KINK_BAND of a node above B = 0 nu_d is the stiffer adjacent slope. scale (broadcast to flux_density; None =
    1): the Curie law's magnetisation scale (scaled_tabulated_curve_terms)."""
    if scale is not None:
        return scaled_tabulated_curve_terms(flux_density, curve, scale, xp)
    nodes_b, nodes_h = curve.flux_density, curve.field_strength
    beyond = flux_density > curve.last_flux_density
    segment = xp.clip(xp.searchsorted(nodes_b, flux_density, side='right') - 1, 0, nodes_b.shape[0] - 2)
    nearest = xp.where(flux_density - nodes_b[segment] <= nodes_b[segment + 1] - flux_density, segment, segment + 1)
    at_node = (nearest > 0) & (xp.abs(flux_density - nodes_b[nearest]) <= KINK_BAND * nodes_b[nearest])
    step = flux_density - nodes_b[segment]
    slope = curve.segment_slopes[segment]
    field = nodes_h[segment] + slope * step
    energy = curve.node_energies[segment] + step * (nodes_h[segment] + 0.5 * slope * step)
    excess = flux_density - curve.last_flux_density
    field = xp.where(beyond, curve.last_field_strength + excess / MU0, field)
    energy = xp.where(beyond, curve.node_energies[-1] + excess * (curve.last_field_strength + 0.5 * excess / MU0),
                      energy)
    differential = xp.where(at_node, curve.node_slopes[nearest], xp.where(beyond, 1.0 / MU0, slope))
    positive = flux_density > 0.0
    secant = xp.where(positive, field / xp.where(positive, flux_density, 1.0), curve.initial_reluctivity)
    return secant, differential, energy


def scaled_tabulated_curve_terms(flux_density, curve, scale, xp):
    """tabulated_curve_terms of the table whose magnetisation B - mu0 H is scaled by `scale` (>= 0, per point,
    broadcast with flux_density) at the same H (the Curie law, curie.py): the nodes keep their H_k and move to b_k =
    mu0 H_k + s (B_k - mu0 H_k) (strictly increasing for any s >= 0), the node energies to mu0 H_k^2 / 2 + s (w_k - mu0
    H_k^2 / 2) (exact: both parts are piecewise linear in H). O(points) memory: the segment is counted node by node
    (the tables hold 10-25 rows), never a points x nodes array."""
    flux_density, scale = xp.broadcast_arrays(xp.asarray(flux_density, dtype=np.float64),
                                              xp.asarray(scale, dtype=np.float64))
    nodes_h, nodes_b, node_energies = curve.field_strength, curve.flux_density, curve.node_energies
    host_h = np.asarray(nodes_h.get() if hasattr(nodes_h, 'get') else nodes_h, dtype=np.float64)
    host_b = np.asarray(nodes_b.get() if hasattr(nodes_b, 'get') else nodes_b, dtype=np.float64)
    count = host_h.size
    segment = xp.zeros(flux_density.shape, dtype=np.int64)
    for node in range(1, count - 1):   # the origin lies below every |B| >= 0; the last node closes the last segment
        free = MU0 * host_h[node]
        segment += (free + scale * (host_b[node] - free) <= flux_density).astype(np.int64)

    def scaled_flux(index):
        field = nodes_h[index]
        return field, MU0 * field + scale * (nodes_b[index] - MU0 * field)

    def scaled_slope(index):   # dH / dB of segment index (index + 1 <= count - 1)
        low_h, low_b = scaled_flux(index)
        high_h, high_b = scaled_flux(index + 1)
        return (high_h - low_h) / (high_b - low_b)

    low_h, low_b = scaled_flux(segment)
    high_h, high_b = scaled_flux(segment + 1)
    slope = (high_h - low_h) / (high_b - low_b)
    step = flux_density - low_b
    field = low_h + slope * step
    free_energy = 0.5 * MU0 * low_h * low_h
    energy = free_energy + scale * (node_energies[segment] - free_energy) + step * (low_h + 0.5 * slope * step)
    last_h = curve.last_field_strength
    last_b = MU0 * last_h + scale * (curve.last_flux_density - MU0 * last_h)
    beyond = flux_density > last_b
    excess = flux_density - last_b
    last_free = 0.5 * MU0 * last_h * last_h
    field = xp.where(beyond, last_h + excess / MU0, field)
    energy = xp.where(beyond, last_free + scale * (float(node_energies[-1]) - last_free)
                      + excess * (last_h + 0.5 * excess / MU0), energy)
    nearest = xp.where(step <= high_b - flux_density, segment, segment + 1)
    nearest_b = xp.where(nearest == segment, low_b, high_b)
    at_node = (nearest > 0) & (xp.abs(flux_density - nearest_b) <= KINK_BAND * nearest_b)
    left = scaled_slope(xp.clip(nearest - 1, 0, count - 2))
    right = xp.where(nearest >= count - 1, 1.0 / MU0, scaled_slope(xp.minimum(nearest, count - 2)))
    differential = xp.where(at_node, xp.maximum(left, right), xp.where(beyond, 1.0 / MU0, slope))
    first_h, first_b = scaled_flux(1)
    positive = flux_density > 0.0
    secant = xp.where(positive, field / xp.where(positive, flux_density, 1.0), first_h / first_b)
    return secant, differential, energy


def refuse_curve_conflicts(label, item, curve_and_polarization=False, saturating_remanence=False) -> None:
    """The saturation refusals shared by every magnetostatics solver (label: the physics, item: 'cell' / 'element'):
    ValueError for a B-H curve and saturation_polarization > 0 in one item, NotImplementedError for a saturating item
    with a remanence."""
    article = 'an' if item[0] in 'aeiou' else 'a'
    if curve_and_polarization:
        raise ValueError(f'{label}: {article} {item} has both a B-H curve and saturation_polarization > 0 (give one '
                         'curve per material)')
    if saturating_remanence:
        raise NotImplementedError(f'{label}: {article} {item} sets both a saturation (saturation_polarization or '
                                  'bh_curve) and a remanence, which only the nonlinear magnet law combines: give the '
                                  'magnet magnet_coercivity and magnet_saturation instead (triangle and tetrahedron '
                                  'meshes)')


def nonlinear_set(xp, saturating, curve_masks, remanent, label, item, previous=None):
    """(cells, flat, reset, compact_curve_masks) of the Anderson / Picard saturation loops (tensor 2D / 3D,
    tetrahedra): the bool items (window cells / elements) with J_s > 0 (`saturating`, None when none) or under a B-H
    curve (`curve_masks`: the add_bh_curve masks, each non-empty, same shape), their flat indices (k,: the compact loop
    state's items), each curve mask compacted to them, and reset (the loop state must restart: the set changed or
    emptied). previous: the last call's (cells, flat), None when there was no loop; cells / flat None: no loop.
    Refuses (refuse_curve_conflicts) a curve item with J_s > 0 and a nonlinear item with a remanence (remanent():
    bool mask or None, called only for a non-empty set). One sync per check and per set comparison; compactions index
    by flat, never by a bool mask (a cupy host sync)."""
    if saturating is None and not curve_masks:
        return None, None, True, []
    cells = saturating
    if curve_masks:
        tabulated = curve_masks[0].copy()
        for mask in curve_masks[1:]:
            tabulated |= mask
        refuse_curve_conflicts(label, item, curve_and_polarization=(
            saturating is not None and bool(xp.any(tabulated & saturating))))
        cells = tabulated if saturating is None else saturating | tabulated
    remanence = remanent()
    refuse_curve_conflicts(label, item, saturating_remanence=(
        remanence is not None and bool(xp.any(cells & remanence))))
    reset = previous is None or not bool(xp.array_equal(cells, previous[0]))
    flat = xp.flatnonzero(cells.ravel()) if reset else previous[1]
    return cells, flat, reset, [mask.reshape(-1)[flat] for mask in curve_masks]


def run_saturation_loop(solver, state, propose_core, kept=None, stall=False) -> bool:
    """One saturation loop on solver.picard (core.damped_iteration; scale 1: the state is ln of the coefficients, its
    change their relative change): propose_core(state, full) assembles with the state (full: the loop's first assembly,
    which also checks), solves without fields and returns the proposal (a new array); kept: the
    KeptPreconditionerSolver offered each state before its assembly (None: none); stall: a Float32StallWatch ends the
    loop (float32 linear solves; counted unconverged). Then solver._update_fields() once: the fields are the last
    iterate's solve, not the final proposal; the state stays the warm start of the next loop. An unconverged loop
    appends picard.last_warning to solver.runtime_warnings. Returns converged."""
    first = [True]
    watch = Float32StallWatch() if stall else None

    def propose(current):
        full = first[0]
        first[0] = False
        if kept is not None:   # later iterations may keep its build
            kept.offer_state(current, fresh=full)
        proposal = propose_core(current, full)
        if watch is not None and watch.check(proposal, current):
            return current.copy()   # ends the run; counted unconverged below
        return proposal

    picard = solver.picard
    converged = picard.run(state, propose, 1.0)
    solver._update_fields()
    if watch is not None and watch.stalled:
        watch.record_stop(picard)
        converged = False
    if not converged:
        solver.runtime_warnings.append(picard.last_warning)
    return converged
