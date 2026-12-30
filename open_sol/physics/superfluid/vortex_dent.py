"""The whole dent of single vortices in a film at rest: what the velocity at the quadrature points misses of the pressure
of their flow, as a smooth load on the elements around each. Host numpy, scipy inside functions."""
# The film at rest feels (w / rho) v0^2 / 2 (vortices.py). Around a vortex of n quanta v0 = kappa n / (2 pi r), so
#   S = int v0^2 / 2 dA = kappa^2 n^2 / (4 pi) ln(l / a0):
# every decade of r down to the core a0 (hollow, vortices.CORE_RADIUS) has the same share, and half of it or more
# lies within the core r_c that the waves see, or within one element. Its answer of the film is as wide as the
# healing length xi (55 nm at 10 nm), and light, volume and waves see its volume S / c3^2, so only the strength S and
# its place matter, not the shape: what the quadrature points miss is spread over the elements around the vortex. It
# is the smallest density there that is right for every load that is quadratic in the place: with v_q the flow at the
# points q,
#   sum_q w_q m_q p_k(x_q) = int v0^2 p_k dA - sum_q w_q v_q^2 p_k(x_q),   p = 1, x, y, x^2, x y, y^2 about the vortex.
# It is < 0 in places, a suction: let it be more than DRAWN of the film law, and helium runs there without limit. It
# has no peak that the film law would flatten: elements of 4 xi already have the light shift to 1 %, 7 xi to 2 %. The
# thickness shown is too smooth within the larger of xi and two elements; elements of xi / 2 show the real one.
#
# Films seen as a plane and faces of solids. The integrals of the own flow, 1 / r^2, over the elements around are
# taken along their outline (int dA / r^2 = int ln(r / a0) d(angle)). The rest of the strength (image, other
# vortices, slope of the film) is that of the energy: E outside the cores (vortex_flow, vortex_flow_surface) less
# that of the points is shared out by n^2, at the vortices.
#
# Outlines. The waves of one order see the mean flow around the axis only, the film at rest the mean of v0^2. With u
# = int ds / r the orders m >= 1 of the flow of a vortex at u_i are, on a film that is even around it,
#   v_s, v_phi = kappa n / (2 pi r) (sin, cos m (phi - phi_i)) (P_m, -P_m' / m),
#   P_m = exp(-m |u - u_i|) (1 - exp(-2 m (u_< - u_a))) (1 - exp(-2 m (u_b - u_>))) / (1 - exp(-2 m (u_b - u_a))),
# u_a, u_b the end lines (a pole: the brackets with it are 1), u_< and u_> the smaller and the larger of u and u_i,
# so
#   <v0^2> - <v0>^2 = (kappa / (2 pi r))^2 sum_m |sum_i n_i (P_m, P_m' / m) exp(-j m phi_i)|^2 / 2,
#   S = (kappa^2 / (4 pi)) sum_(i, j) n_i n_j sum_m P_m(u_j) cos(m (phi_i - phi_j)) / m,   ln(r / a0) for sum_m 1 / m.
# At the points |u - u_i| is not taken below an element; what that leaves of S is a ring of load at the vortex. |n|
# vortices spread at one radius count as evenly spaced: orders m |n| only, no terms with others. Spread over a ring
# of the area A each has a cell of the radius R = (A / (pi |n|))^(1/2) in which its flow falls to that of the mean: S
# = kappa^2 / (4 pi) (ln(R / a0) - 3/4). The mean flow itself goes down to a0 at a pole that holds quanta.
#
# Deep dents. The film answers S in proportion only while the dent is shallow. Lengths in xi, u = h / d, a van der
# Waals law of the local stiffness (rho f = 3 alpha rho / d^4 = rho c3^2 / (mobile d)): the dent of one vortex in a
# wide film is
#   -lap u + (1 - u^-3) / 3 + p = 0,   p = G / r^2 outside a0 / xi,   G = rho_s kappa^2 n^2 / (8 pi^2 sigma d).
# Its integral over the area, less that of the film that answers in proportion, is that of a larger core:
#   ln(a / a0) = (1 / G) int ((u - 1) - (1 - u^-3) / 3) r dr   (`_growth`, two numbers in, 2 ms),
# on 10 nm of helium a = 1.25, 2.4, 30 and 370 x a0 for 1, 2, 4 and 10 quanta: with a0 the volume of the dent, and
# the shift of light, comes out 1.03, 1.12, 1.7 and 3.5 times too large (radial solutions of a whole disk say the
# same). The film on the elements flattens part of that itself, all of it where they resolve the dent: the same
# equation with p even over PATCH elements around the vortex tells how much (right to 2 % for 1 to 10 quanta, elements
# of 0.5 to 4 xi), and only the rest goes into the core.
# Vortices nearer than xi to each other share one dent: not counted. The flow v0 itself is that on the film without
# dents. Beside the axis of an outline the mean around it is shallow on any mesh: the whole of ln(a / a0) there.
# Where the waves see a core r_c wider than the elements tell apart, the points get the flow of the smaller core
# (`_missing_square`). Without surface tension the film follows the pressure at every place, thinner than c3^2 / v0^2
# allows it nowhere: exactly as a = TENSIONLESS x kappa |n| / (2 pi c3).
import functools
import math

import numpy as np

from .laws import CIRCULATION_QUANTUM

TENSIONLESS = 0.928            # core of a film without surface tension x kappa |n| / (2 pi c3)
PATCH = 0.6                    # x the element size: radius of the load that _smooth puts around a vortex
DRAWN = 0.1                    # largest suction by the load around a vortex x rho f d
UPRIGHT = 0.8                  # n . n_i below this: another face, which the load around a vortex leaves out
AT_POLE = 1e-9                 # x the largest radius: a vortex this close to the axis is the flow around a pole
BLUR = 0.01                    # least distance in u that the points of an outline tell apart
_FADED = 12.0                  # orders beyond this / (least distance in u) are left out
_STRENGTH = CIRCULATION_QUANTUM ** 2 / (4.0 * math.pi)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)
_GRAIN, _RINGS = 0.01, 500     # steps of the logarithms that _growth keeps apart, rings of its radial equation
_DEGREES = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 2.0])


def _powers(x, y) -> np.ndarray:
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def core_growth(core_radius, quanta, thickness, speeds, mobile, density, surface_tension, sizes=None) -> np.ndarray:
    """(n,) ln(a / a0) of the core a from where the flow of vortices dents a film that answers in proportion (header "Deep
    dents"). thickness h, speeds c3, mobile rho_s / rho at the vortices; sizes [m] of the elements that carry the
    load: what they flatten themselves is left out, None: nothing."""
    quanta, speeds = np.abs(np.asarray(quanta, dtype=np.float64)), np.asarray(speeds, dtype=np.float64)
    if not surface_tension > 0.0:
        return np.log(np.maximum(TENSIONLESS * CIRCULATION_QUANTUM * quanta * mobile / (2.0 * math.pi * speeds),
                                 core_radius) / core_radius)
    found = np.zeros(len(quanta))
    stiff = np.flatnonzero((speeds > 0.0) & (quanta > 0.0))                      # c3 = 0: tension alone holds the film
    healing = np.sqrt(surface_tension * (mobile * thickness)[stiff] / density) / speeds[stiff]
    strength = density * (mobile / thickness)[stiff] * (CIRCULATION_QUANTUM * quanta[stiff]) ** 2 / (
        8.0 * math.pi ** 2 * surface_tension)
    wide = np.full(len(stiff), np.inf) if sizes is None else PATCH * np.asarray(sizes)[stiff] / healing
    cases, which = np.unique(np.round(np.log(np.stack([strength, core_radius / healing, wide], axis=1)) / _GRAIN),
                             axis=0, return_inverse=True)
    found[stiff] = np.array([_growth(*map(float, case)) for case in cases])[which.reshape(-1)] if len(stiff) else 0.0
    return found


@functools.lru_cache(maxsize=4096)
def _growth(strength, core, patch) -> float:
    """ln(a / a0) for ln G, ln(a0 / xi) and ln(radius of the load / xi) (inf: none), in _GRAIN."""
    strength, core, patch = (math.exp(_GRAIN * value) for value in (strength, core, patch))
    whole = _flattening(strength, core, None, 0.0)
    if math.isinf(patch):
        return whole

    def beyond(growth):
        return growth + _flattening(strength, core, max(patch, core), growth) - whole
    if beyond(0.0) >= 0.0:
        return 0.0
    from scipy.optimize import brentq
    return float(brentq(beyond, 0.0, whole, xtol=_GRAIN))


def _flattening(strength, core, patch, growth) -> float:
    """(1 / G) int ((u - 1) - (1 - u^-3) / 3) r dr of the header. patch: p even within this radius, with the strength down
    to the core a0 exp(growth)."""
    from scipy.linalg import solve_banded
    inner = core if patch is None else patch
    ends = np.concatenate([[0.0], np.geomspace(0.2 * core if patch is None else 1e-2 * min(patch, 1.0),
                                               40.0 * max(inner, 1.0), _RINGS)])
    areas = 0.5 * np.diff(ends ** 2)
    load = strength * np.log(np.maximum(ends[1:], inner) / np.maximum(ends[:-1], inner))
    if patch is not None:
        load += strength * (math.log(patch / core) - growth) * np.diff(np.minimum(ends, patch) ** 2) / patch ** 2
    bond = ends[1:-1] / np.diff(0.5 * (ends[1:] + ends[:-1]))
    u, bands = np.ones(_RINGS), np.zeros((3, _RINGS))
    bands[0, 1:] = bands[2, :-1] = -bond
    for part in np.linspace(0.1, 1.0, 10) ** 2 if strength > 0.02 else (1.0,):
        for _ in range(60):
            flux = bond * np.diff(u)
            rest = areas * (1.0 - u ** -3) / 3.0 + part * load
            rest[:-1] -= flux
            rest[1:] += flux
            bands[1] = areas * u ** -4
            bands[1, :-1] += bond
            bands[1, 1:] += bond
            step = solve_banded((1, 1), bands, -rest)
            largest = float(np.abs(step / u).max())
            u += min(1.0, 0.5 / max(largest, 1e-300)) * step
            if largest < 1e-7:
                break
        else:
            raise RuntimeError(f'the dent of a vortex was not found: G = {strength:.4g}, a0 / xi = {core:.4g}')
    return float(areas @ ((u - 1.0) - (1.0 - u ** -3) / 3.0)) / strength


def _outline_moments(starts, ends, core) -> np.ndarray:
    """(6,) int p_k / r^2 dA outside r = core of the area with the edges starts -> ends (k, 2), 0 inside it."""
    way = ends - starts
    length = np.hypot(*way.T)
    along = way / length[:, None]
    first = (starts * along).sum(axis=1)
    height = starts[:, 0] * along[:, 1] - starts[:, 1] * along[:, 0]            # > 0: this edge runs around 0
    away = np.maximum(np.abs(height), 1e-6 * length)
    low, high = np.arcsinh(first / away), np.arcsinh((first + length) / away)
    t = 0.5 * (low + high)[:, None] + 0.5 * (high - low)[:, None] * _NODES      # place along the edge = away sinh t
    reach, place = away[:, None] * np.cosh(t), (away[:, None] * np.sinh(t))[..., None] * along[:, None]
    x, y = np.moveaxis((starts - first[:, None] * along)[:, None] + place, -1, 0)
    turn = height[:, None] / reach * (0.5 * (high - low))[:, None] * _WEIGHTS
    shapes = np.stack([np.log(np.maximum(reach / core, 1.0)), x, y, 0.5 * x * x, 0.5 * x * y, 0.5 * y * y])
    return (shapes * turn).sum(axis=(1, 2))


def _smooth(places, weights, moments, drawn) -> np.ndarray:
    """(n,) the smallest density at places (2, n) with the weights (n,) that has these moments (6,). It is < 0 in places;
    where that is below -drawn, as much of a bump with the first three moments as keeps it above."""
    squares = (places ** 2).sum(axis=0)
    size = float(np.sqrt(squares.max()))
    root, powers, scaled = np.sqrt(weights), _powers(*(places / size)), moments / size ** _DEGREES
    found = np.linalg.lstsq(powers * root, scaled, rcond=1e-8)[0] / root
    if found.min() >= -drawn:
        return found
    bump = np.sqrt(weights) * (1.0 - squares / (1.1 * size) ** 2)
    even = np.linalg.lstsq(powers[:3] * bump, scaled[:3], rcond=1e-8)[0] * bump / weights
    low = found < -drawn
    share = np.clip((even[low] + drawn) / np.maximum(even[low] - found[low], 1e-300), 0.0, 1.0).min()
    return share * found + (1.0 - share) * even


def around(space, elements) -> list:
    """Per film element (n,) those that share a dof with it, itself included."""
    import scipy.sparse
    count = space.element_dofs.shape[1]
    touched = scipy.sparse.csr_matrix((np.ones(space.element_dofs.size), space.element_dofs.ravel(),
                                       count * np.arange(space.n_elements + 1)), shape=(space.n_elements, space.n_dofs))
    found = (touched[elements] @ touched.T).tocsr()
    return np.split(found.indices, found.indptr[1:-1])


def missing_on_faces(space, positions, elements, quanta, seen_cores, cores, mass, missing_energy, drawn) -> np.ndarray:
    """(m, q) [m^2/s^2] what v0^2 at the points of a planar or surface film lacks. Vortices (n,): positions, film
    elements, quanta, solid-body cores [m] of the flow at the points, cores of the pressure, D [kg/m^2];
    missing_energy [J]: of the flow outside them, less that at the points; drawn (n,) [m^2/s^2]: of `_smooth`."""
    result, loads, own = np.zeros(space.weights.shape), [], np.empty(len(quanta))
    for index, (place, element, near) in enumerate(zip(positions, elements, around(space, elements))):
        points, corners = space.points[near] - place, space.dof_points[space.element_dofs[near, :3]] - place
        if points.shape[-1] == 3:
            normal = space.normals[element].mean(axis=0)
            upright = space.normals[near].mean(axis=1) @ normal > UPRIGHT * np.linalg.norm(normal) ** 2
            across = np.linalg.svd(normal[None])[2][1:]
            near, points, corners = near[upright], points[upright] @ across.T, corners[upright] @ across.T
        one, two = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        nodes = space.element_dofs[near, :3]
        turned = one[:, 0] * two[:, 1] < one[:, 1] * two[:, 0]
        corners[turned], nodes[turned] = corners[turned, ::-1], nodes[turned, ::-1]         # counter-clockwise
        sides = np.sort(np.stack([nodes, np.roll(nodes, -1, axis=1)], axis=-1).reshape(-1, 2), axis=1)
        _, which, count = np.unique(sides, axis=0, return_inverse=True, return_counts=True)
        outer = count[which.reshape(-1)] == 1
        places, weights = points.reshape(-1, 2).T, space.weights[near].ravel()
        squares = (places ** 2).sum(axis=0)
        found = squares / np.maximum(squares, seen_cores[index] ** 2) ** 2
        moments = _STRENGTH / math.pi * quanta[index] ** 2 * (
            _outline_moments(corners.reshape(-1, 2)[outer], np.roll(corners, -1, axis=1).reshape(-1, 2)[outer],
                             cores[index]) - (_powers(*places) * (weights * found)).sum(axis=1))
        loads.append((near, places, weights, moments))
        own[index] = moments[0]
    squares = np.asarray(quanta, dtype=np.float64) ** 2
    rest = (2.0 * missing_energy - float(mass @ own)) / float(mass @ squares) * squares
    for (near, places, weights, moments), more, least in zip(loads, rest, drawn):
        moments[0] += more
        result[near] += _smooth(places, weights, moments, least).reshape(len(near), -1)
    return result


class _Strip:
    """One open film part of an outline as a strip (u, phi) (module header). rings: the RingFlow, part: 0-based."""

    def __init__(self, rings, part, drawn_of):
        self.drawn_of = drawn_of
        space, self.chain = rings.space, rings._chains[part]
        self.elements, first, last = self.chain.elements, *(own[self.chain.elements] for own in rings._ends())
        self.lengths, self.first, self.last = space.edge_lengths[self.elements], first, last
        self.starts = np.cumsum(self.lengths) - self.lengths                                             # s [m]
        self.reach = AT_POLE * float(space.radius.max())
        self.poles = bool(first[0] <= self.reach), bool(last[-1] <= self.reach)
        safe = np.maximum(first, self.reach), np.maximum(last, self.reach)
        ratio = np.log(safe[1] / safe[0])
        self.rate = np.where(np.abs(ratio) > 1e-9, ratio / np.where(ratio == 0.0, 1.0, safe[1] - safe[0]), 1.0 / safe[0])
        self.u = np.concatenate([[0.0], np.cumsum(self.rate * self.lengths)])       # with poles cut off at `reach`
        share = space.reference_points[None]
        self.share = np.where(space.forward[self.elements, None], share, 1.0 - share)                    # (k, q)
        self.points = self.places(np.arange(len(first))[:, None], self.share)[1]
        self.radius, self.weights = space.radius[self.elements], space.weights[self.elements]
        upright = (space.normals[self.elements[1:]].mean(axis=1) * space.normals[self.elements[:-1]].mean(axis=1)).sum(axis=1)
        self.sharp = np.concatenate([[True], upright < UPRIGHT, [True]])            # at the start of element k, and the end

    def places(self, k, share) -> tuple:
        """(r [m], u) in the elements k of the chain at shares of their length."""
        radius = np.maximum(self.first[k] + (self.last[k] - self.first[k]) * share, self.reach)
        across = self.last[k] - self.first[k]
        flat = np.abs(across) <= 1e-9 * radius
        way = np.where(flat, share * self.lengths[k] / radius, self.lengths[k] / np.where(flat, 1.0, across) * np.log(
            radius / np.maximum(self.first[k], self.reach)))
        return radius, self.u[k] + way

    def find(self, arc) -> tuple:
        """(element of the chain, share of its length) at the distance arc [m]."""
        k = int(np.clip(np.searchsorted(self.starts, arc, side='right') - 1, 0, len(self.starts) - 1))
        return k, min(max((arc - self.starts[k]) / self.lengths[k], 0.0), 1.0)

    def orders(self, own, orders, points, blur) -> tuple:
        """(P_m, -P_m' / m) (orders, points) of a vortex at u = own; blur: least |u - own|."""
        m, apart = orders[:, None], points - own
        near = np.exp(-m * np.sqrt(apart ** 2 + blur ** 2))
        low, high = np.minimum(points, own) - self.u[0], self.u[-1] - np.maximum(points, own)
        below = 0.0 if self.poles[0] else np.exp(-2.0 * m * low)
        above = 0.0 if self.poles[1] else np.exp(-2.0 * m * high)
        if not any(self.poles):
            near = near / -np.expm1(-2.0 * m * (self.u[-1] - self.u[0]))
        slope = np.where(apart > 0.0, (1.0 - below) * (1.0 + above), -(1.0 + below) * (1.0 - above))
        return near * (1.0 - below) * (1.0 - above), near * slope

    def strength(self, own, other, turn, core) -> float:
        """sum_m P_m cos(m turn) / m of two vortices at u = own, other; core: a0 / r of a vortex with itself, else None."""
        apart = abs(own - other)

        def closed(distance):
            return -0.5 * math.log(max((1.0 - math.exp(-distance)) ** 2
                                       + 2.0 * math.exp(-distance) * (1.0 - math.cos(turn)), 1e-300))
        total = closed(apart) if core is None else -math.log(core)
        whole = self.u[-1] - self.u[0]
        if not self.poles[0]:
            total -= closed(own + other - 2.0 * self.u[0])
        if not self.poles[1]:
            total -= closed(2.0 * self.u[-1] - own - other)
        if not any(self.poles):                                                      # further images
            total += closed(2.0 * whole - apart)
            m = np.arange(1, int(20.0 / whole) + 2, dtype=np.float64)
            low, high = min(own, other) - self.u[0], self.u[-1] - max(own, other)
            total += float((np.expm1(-2.0 * m * low) * np.expm1(-2.0 * m * high) * np.exp(-m * (2.0 * whole + apart))
                            / -np.expm1(-2.0 * m * whole) * np.cos(m * turn) / m).sum())
        return total

    def add_load(self, result, k, share, moment) -> None:
        """A ring of load of the strength `moment` [m^4/s^2] at a place, over the elements beside it."""
        chosen = [k]
        if k and (not self.sharp[k] or share < 1e-3):
            chosen.insert(0, k - 1)
        if k + 1 < len(self.elements) and (not self.sharp[k + 1] or share > 1.0 - 1e-3):
            chosen.append(k + 1)
        arcs = (self.starts[chosen, None] + self.share[chosen] * self.lengths[chosen, None]
                - self.starts[k] - share * self.lengths[k]).ravel()
        found = _smooth(np.stack([arcs, np.zeros(len(arcs))]), self.weights[chosen].ravel(),
                        moment * np.eye(6)[0], self.drawn_of(self.elements[k]))
        result[chosen] += found.reshape(len(chosen), -1)


def missing_on_outline(rings, singles, spread, circulation, velocity, axis_cores, core_of, drawn_of) -> np.ndarray:
    """(m, q) [m^2/s^2] what the square of the mean flow around the axis lacks of the mean square of the flow. singles
    [(part, quanta, distance s [m], angle)], spread [(part, quanta, distance s or None, elements or None)] at one
    radius or evenly over film elements; circulation, velocity (m, q, 2): of RingFlow at the points, with its cores
    axis_cores (m, 1) [m]; core_of(element, quanta, on_axis=False) -> core [m] of the pressure;
    drawn_of(element) -> `drawn` of `_smooth`."""
    space, result = rings.space, np.zeros(rings.space.weights.shape)
    for part, chain in rings._chains.items():
        if chain.closed:
            continue
        strip, own = _Strip(rings, part, drawn_of), [single[1:] for single in singles if single[0] == part]
        missing, lone = np.zeros(strip.weights.shape), []
        steps = {}                                                    # element: [(share, quanta)] of every ring at a radius
        for quanta, arc, angle in own:
            k, share = strip.find(arc)
            steps.setdefault(k, []).append((share, quanta))
            radius, u = (float(value) for value in strip.places(k, share))
            if radius > max(strip.reach, core_of(strip.elements[k], quanta)):         # else on the axis: _mean_flow
                lone.append((quanta, k, share, radius, u, angle, max(strip.rate[k] * strip.lengths[k], BLUR)))
        _single_vortices(strip, lone, missing, core_of)
        for ring_part, quanta, arc, elements in spread:
            if ring_part != part or not quanta:
                continue
            count, core = abs(quanta), core_of(elements[0] if arc is None else strip.elements[strip.find(arc)[0]], 1)
            if arc is None:
                area = float(space.weights[elements].sum())
                each = max(math.log(math.sqrt(area / (math.pi * count)) / core) - 0.75, 0.0)
                result[elements] += 2.0 * _STRENGTH * count * each / area
                continue
            k, share = strip.find(arc)
            steps.setdefault(k, []).append((share, quanta))
            radius, u = (float(value) for value in strip.places(k, share))
            if radius > strip.reach:
                _even_ring(strip, count, k, share, radius, u, core, missing)
        _mean_flow(strip, steps, circulation, velocity, axis_cores, core_of, missing)
        result[strip.elements] += missing
    return result


def _single_vortices(strip, lone, missing, core_of) -> None:
    """Adds what the flow of single vortices has beyond its mean around the axis."""
    if not lone:
        return
    orders, points = np.arange(1, int(_FADED / min(own[-1] for own in lone)) + 2, dtype=np.float64), strip.points.ravel()
    scale = (CIRCULATION_QUANTUM / (2.0 * math.pi * strip.radius.ravel())) ** 2
    weights, square = strip.weights.ravel() * scale, np.zeros(len(points))
    parts = np.zeros(len(lone))
    for start in range(0, len(orders), 256):
        m = orders[start:start + 256]
        each = []
        for quanta, *_, u, angle, blur in lone:
            waves = quanta * np.exp(-1j * m * angle)[:, None]
            each.append([waves * own for own in strip.orders(u, m, points, blur)])
        total = [sum(own[side] for own in each) for side in (0, 1)]
        square += 0.5 * sum((np.abs(own) ** 2).sum(axis=0) for own in total)
        parts += [0.5 * sum((np.conj(own[side]) * total[side]).real.sum(axis=0) for side in (0, 1)) @ weights
                  for own in each]
    missing += (scale * square).reshape(missing.shape)
    for index, (quanta, k, share, radius, u, angle, _) in enumerate(lone):
        whole = quanta ** 2 * strip.strength(u, u, 0.0, core_of(strip.elements[k], quanta) / radius)
        whole += sum(quanta * other[0] * strip.strength(u, other[4], angle - other[5], None)
                     for place, other in enumerate(lone) if place != index)
        strip.add_load(missing, k, share, 2.0 * _STRENGTH * whole - parts[index])


def _even_ring(strip, count, k, share, radius, u, core, missing) -> None:
    """The same of `count` vortices evenly spaced at one radius."""
    blur = max(float(strip.rate[k] * strip.lengths[k]), BLUR)
    orders = count * np.arange(1, int(_FADED / (blur * count)) + 2, dtype=np.float64)
    scale = (CIRCULATION_QUANTUM * count / (2.0 * math.pi * strip.radius)) ** 2
    square = 0.5 * scale * sum((own ** 2).sum(axis=0) for own in strip.orders(
        u, orders, strip.points.ravel(), blur)).reshape(scale.shape)
    missing += square
    # sum over m = count k of P_m / m: the strength at count-fold distances
    low, high = (0.0 if pole else math.exp(-2.0 * count * gap) for pole, gap in zip(
        strip.poles, (u - strip.u[0], strip.u[-1] - u)))
    whole = max(math.log(radius / (count * core)) + math.log1p(-low) + math.log1p(-high), 0.0)
    strip.add_load(missing, k, share, 2.0 * _STRENGTH * count * whole - float((strip.weights * square).sum()))


def _mean_flow(strip, steps, circulation, velocity, axis_cores, core_of, missing) -> None:
    """Adds what the mean flow has within its core at a pole and in the elements where it jumps."""
    circulation, seen = circulation[strip.elements], velocity[strip.elements, :, 1] ** 2
    inside = (strip.radius < axis_cores[strip.elements]).any(axis=1)
    for k in sorted(set(steps) | set(np.flatnonzero(inside).tolist())):
        if np.ptp(circulation[k]) > 1e-9 * np.abs(circulation[k]).max():             # vortices spread over the element
            continue
        jumps = sorted(steps.get(k, ()))
        now = float(circulation[k].mean()) + CIRCULATION_QUANTUM * sum(quanta * (1.0 - share) for share, quanta in jumps)
        ends, whole = [0.0, *(share for share, _ in jumps), 1.0], 0.0
        for number, (first, last) in enumerate(zip(ends[:-1], ends[1:])):
            radii = [float(strip.first[k] + (strip.last[k] - strip.first[k]) * share) for share in (first, last)]
            quanta = abs(now) / CIRCULATION_QUANTUM
            if quanta > 1e-9 and last > first:
                low, high = (max(radius, core_of(strip.elements[k], quanta, True)) for radius in radii)
                across = high - low
                whole += now ** 2 / (2.0 * math.pi) * (last - first) * strip.lengths[k] * (
                    math.log(high / low) / (radii[1] - radii[0]) if abs(across) > 1e-9 * high else 1.0 / high)
            if number < len(jumps):
                now -= CIRCULATION_QUANTUM * jumps[number][1]
        near = k <= len(strip.elements) // 2 if all(strip.poles) else strip.poles[0]
        if inside[k]:
            place = (0, 0.0) if near else (len(strip.elements) - 1, 1.0)
        else:
            place = k, jumps[0][0]
        strip.add_load(missing, *place, whole - float(strip.weights[k] @ seen[k]))
