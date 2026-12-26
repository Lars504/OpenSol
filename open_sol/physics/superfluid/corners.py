"""Helium that gathers in the inner corners of a coated solid: the fillet at rest (radius, cross-section and its change
with the chemical potential), the corner lines of a film space, and their terms in the film waves. Host numpy, scipy
inside functions."""
# Fillet at rest. Two coated faces meet at the opening angle psi < pi on the helium side; m = mu_0 - V < 0 there, D =
# -m, s = sigma / rho, U(h) the film law (laws.VanDerWaals: U' = mu). The liquid surface obeys U'(h) - s kappa = m,
# kappa > 0 where it is hollow. Away from the walls an arc of radius
#   r = s / D,   on flat walls the film h with U'(h) = m.
# Join. Over one flat wall (theta = slope angle) the equation has the first integral U(h) + D h + s cos(theta) = const,
# so out of reach of the wall (U -> 0) height = h* + r (1 - cos theta): the arc continued touches the plane at
#   h* = h + U(h) / D   (= 3 h / 2 for U = alpha / (2 h^2)),   dh/dm = 1 / U''(h),   dr/dm = r / D,   dh*/dm = U(h) /
# D^2. The transition from arc to film (length ~ sqrt(r h)) could add an area ~ h^(3/2) r^(1/2): for 1 / h^3 its
# integral is zero, with retardation a small rest remains. Against the equation integrated numerically (90 deg) A is off
# by 10 % at r = 3 h, 1 % at 10 h, 4e-5 at 100 h, its derivative by less than half of that; r / h = 3 (h / 1.8 nm)^2 on
# glass.
#
# Cross-section. Walls 1, 2 (they may be of different solids), H_i = r + h_i*, the feet of the arc lie at
#   L_1 = (H_2 + H_1 cos psi) / sin psi from the corner, L_2 alike;  beta = (pi - psi) / 2
#   total = (H_1 L_1 + H_2 L_2) / 2 - beta r^2            (H^2 cot(psi/2) - beta r^2 between equal walls).
# The film space holds h_i on the faces right to the corner; what counts everywhere is the EXCESS over that,
#   A = total - h_1 L_1 - h_2 L_2,   to leading order G r^2, G = cot(psi/2) - beta  (90 deg: 0.215),
# and the compliance dA/dm, its derivative with the rules above. Both walls equal: A = c (r + h*) (r + h* - 2 h) - beta
# r^2, c = cot(psi/2).
#
# Bent corner line, first order in r / R (R = radius of the line). The surface has kappa_1 + kappa_2 = D / s, and the
# area is weighted with the distance from the axis. The energy Omega is stationary in the shape, so its first-order
# change comes from the unbent shape, and the volume is -dOmega/dmu. With u = unit bisector from the corner into the
# helium, K = curvature vector of the line (towards its centre, 1 / R), S = sin(psi/2), C = cos(psi/2):
#   A: + 2 g (u . K) r^3,   g = beta / S - 4 C / 3 - c^2 C + c (c C + 1 / S) / 3,   dA/dm: + 6 g (u . K) r^3 / D.
# These straight lines in r / R are 12 % off in dA/dm at r / R = 0.2 and give dA/dm < 0 at 0.6. Used is, with the same
# first order and A, dA/dm still consistent, X = -3 g (u . K) r / G:
#   A: + G r^2 (F - 1),   F = 2 (X - ln(1 + X)) / X^2 = 1 - 2 X / 3 + X^2 / 2 ..,   dA/dm: - 2 G (r^2 / D) X / (1 + X).
# A fit, not derived. Against rings of constant mean curvature integrated numerically dA/dm is, where the feet reach a
# quarter of R, within 0.1 % at 90 deg and 7 % at 60 and 120 deg; at half of R within 8 % around a post, but a third or
# more off in a well, where the fillets meet on the axis.
# r stays s / D. A ring around the axis has K = -e_r / R: less helium at the outer foot of a post (90 deg: A x (1 - 1.11
# r / R)), more at the rim of the floor of a well.
#
# Waves. Phi and mu are continuous from the films into the corner, whose surface follows at once (validity below).
# Unknown a = change of A [m^2] along the line, phi the trace of the film's potential:
#   rho a_t = -d/ds (rho_s A d phi/ds) + inflow of the two films,   phi_t = -a / (dA/dm).
# Weak form (test functions of the film on the line): L += int rho_s A phi' psi' ds, the field 'eta' grows by a,
#   rate of 'eta':  C a_t with C = int rho a psi ds;   K_aa = int rho a b / (dA/dm) ds, rows of a: C^T phi_t = -K_aa a.
# Real symmetric as before; a constant phi stays a null vector and conserves the helium of film + corners. The rows of a
# have no rate of a: they tie a to the pressure of the film, which gives as many infinite frequencies, no slow ones.
# Ring in (r, z): one dof, ds -> 2 pi R, d/ds -> -j m / R. Mirror plane: a face that meets it at psi / 2 < 90 deg forms
# a corner with its image: half of every integral. On the axis a corner has no length.
#
# Friction Gamma (add_flow_damping): the rows of a get -Gamma C^T phi like those of eta, Q = omega / Gamma stays exact.
# Temperature (thermal.py): the corner is as warm as the film beside it, its entropy stays behind like that of the film
# (capacity rho c A, rows of a: + s C^T theta, the entropy term with the grown L); it does not evaporate and gives no
# heat to the wall of its own. The sum of squares there stays exact, with (1/2) a K_aa a in the energy.
#
# Flow at rest along a ring (vortices, currents: v_phi = Gamma / (2 pi R), which no thickness changes). The energy per
# length is rho_s (A + a) (v + phi')^2 / 2 + rho a^2 / (2 dA/dm), so
#   rho a_t += -d/ds (rho_s a v),   rho phi_t += -rho_s v phi' (rows of a),   N_c(b, psi) = int rho_s v b psi' ds:
# N gains the rows N_c (linear.py); this mass leaves its heat behind too. v^2 / 2 is part of V, so of D: the fillet at
# rest knows the flow. Check: v = W r on film and corner gives N, N_c = -j m W (rho_s / rho) [M, C]: every frequency
# moves by m W rho_s / rho.
# Waves along the corner alone run at c^2 = (rho_s / rho) A / (dA/dm), about c3^2 / 6 for r >> h: a faster flow is not
# stable there. In 3D the mass rho_s A v along a line is a jump of the stream function of vortex_flow_surface, which has
# none; A / h is some 17 um at 10 nm of film, no small correction: refused.
#
# Left out: r^3 pieces where lines meet or end; surface tension along the line (relative (r q)^2 for the wavenumber q
# along it); order r / R in the line flow; the way through the fillet (path error ~ L); helium at convex edges; corners
# between a coated and an uncoated face, which carries no film here.
#
# Validity. (a) Quasi-static fillet. The softest motion of the arc at 90 deg sloshes from wall to wall: half a wave on
# the arc length pi r / 2, k = 2 / r, over a depth ~ 0.4 r: omega_f^2 = s k^3 tanh(0.8) ~ 5 s / r^3. The relative error
# of the compliance is ~ omega^2 / omega_f^2, so omega^2 r^3 / s = 0.3 is some 6 %, 3 is close to the resonance of the
# fillet. (b) The feet L of the two corners of one face meet at half its width; there round gas of the largest circle in
# a long hole is left. hole_states.py lets such a hole fill at cole_saam_limit of that circle, R: r + h* = 0.9 R at R =
# 100 nm on glass, a little earlier than the feet would meet. Corners in an open hole count, a full one has none (its
# free surface is no wall).
#
# Vibrating solid (CornerTerms.wall_terms, into linear.MovingWall). U_j the displacement of mode j on the line, t its
# tangent, u_s = t . U. The line stretches by t . dU/ds, a is measured on the moving line, the flux is that against it:
#   rho a_t + rho A t . du_t/ds = -d/ds [rho_s A (phi' - u_s,t)] + inflow of the two films,
#   B_j(psi) += int [rho A psi t . dU_j/ds + rho_s A psi' U_j,s] ds      (B_f: the second term),
#   Ma_ij    += int [rho A U_i . U_j - rho_s A U_i,s U_j,s] ds           (across the line all of it follows the wall),
#   rows of a:  K_aa a + C^c a_solid = -C^T phi_t,   C^c_j(b) = int rho b g e_up . U_j ds   (gravity, as for the film).
# Checks: u = V const gives phi = V . x, a = eta = 0 and the mass rho int A ds; psi = 1: rho int (a + A t . du/ds) ds +
# that of the film is conserved. Ring of order m, amplitudes (U_r, U_z, U_phi) of wall_motion.py: stretch (U_r + m
# U_phi) / R, psi' U_s -> -m psi U_phi / R, U . U = U_r^2 + U_z^2 + U_phi^2.
# Left out: the strain that opens or closes the corner by d psi (a relative change of A of the order of the strain; the
# strain of a solid is singular at such an edge, so its value on the line would follow the mesh), the change of the
# curvature of the line; phi at the arc instead of on the line (relative r / size of the body).
#
# Light (optomechanics.py). To first order in eps_h - eps_a helium at a point x shifts the light by the pull density
# p(x) of the solved field there (optics.py, with the normal of the arc) per volume. The arc point at the angle f from
# the bisector is r / S + .. - r cos(f) away from the corner along it; when r grows by dr the arc moves by w dr along
# its normal, w = cos(f) / S - 1 (0 at the feet), and the area below it is filled by smaller arcs of the same shape.
# With x = the corner + t (point of the arc), 0 < t < 1, the shifts by the helium at rest and by a change of it are
#   int A p_in ds,   p_in = int 2 t <p(t x)> dt;     int a p_arc ds,   p_arc = <p(x)>,     < >: mean over f, weight w,
# d(r^2 p_in) = 2 r p_arc dr: one energy. The push is its derivative: N photons add V = N hbar p_arc / rho to D, the
# dual of the pull. p_arc in V is taken on the arc without the light (relative error V / D, a warning above
# THIN_FILM_ERROR).
# How the light falls off is not a matter of the height alone: at 1.55 um on silica, 90 deg, p_arc / p at the corner is
# 0.69 at 5 nm and 0.20 at 10 nm of film (r = 0.12, 0.93 um) for light that leaves one face, 0.58 and 0.02 for light
# that leaves both: only the solved field knows. It must resolve the decay in front of the corner. Left out: that a
# moves in part at the feet (relative h / r: 20 % of the difference between p at the arc and at the wall at 5 nm, 5 % at
# 10 nm), the turn of the distance from the axis (r / R), the change of the field by this helium (exponent of the decay
# x (eps_h - 1) / (2 (n^2 - 1)), 3 % on silica).
import math
from dataclasses import dataclass

import numpy as np

from .filling import FACET_TURN, LARGEST_SLOPE, _neighbours, _patches, _turn, corner_ridges, place_text
from .laws import VanDerWaals

SMALL_FOOT, LARGEST_FOOT = 0.25, 0.5       # foot L / extent of its face (or radius of the line): a warning, an error
SLOW, FASTEST = 0.3, 3.0                   # omega^2 r^3 / s: a warning, an error
COUNTED_SHARE = 0.01                       # energy in a corner / total below which its speed does not matter
ARC_POINTS = 4                             # Gauss points of each half of an arc
MISSED_COMPLIANCE = 0.05                   # corners / film without the feature above which a warning follows
VOLUME_TOLERANCE = 1e-10                   # of the helium held together with the corners
_ROUNDS = 60
_CHUNK = 2_000_000                         # pairs of corner edge and side of a face compared at once
_NM = 1e-9


# ---- the fillet ----
@dataclass(frozen=True, eq=False)
class Fillet:
    """Fillets at rest (module header), arrays of any shape: radius r, thickness h and foot L (.., 2) of both walls [m],
    height H (.., 2) of the centre of the arc above both faces [m], area A [m^2] (excess), compliance dA/dm [s^2],
    film_compliance 1 / U'' [s^2/m] of the film beside it (mean of both walls)."""
    radius: np.ndarray
    thickness: np.ndarray
    foot: np.ndarray
    height: np.ndarray
    area: np.ndarray
    compliance: np.ndarray
    film_compliance: np.ndarray


def bend_factor(opening):
    """g of the module header at psi [rad]."""
    sine, cosine, beta = np.sin(0.5 * opening), np.cos(0.5 * opening), 0.5 * (np.pi - opening)
    c = cosine / sine
    return beta / sine - 4.0 / 3.0 * cosine - c ** 2 * cosine + c * (c * cosine + 1.0 / sine) / 3.0


def fillet(deficit, opening, alpha, tension, retardation_length=None, bend=0.0) -> Fillet:
    """Fillet at D = deficit [m^2/s^2] > 0, psi = opening [rad], alpha (.., 2) [m^5/s^2] of the walls, s = tension
    [m^3/s^2], bend = u . K [1/m] (X is kept above -0.9: LARGEST_FOOT refuses what lies beyond)."""
    deficit, opening = np.asarray(deficit, dtype=np.float64), np.asarray(opening, dtype=np.float64)
    law = VanDerWaals(np.broadcast_to(alpha, deficit.shape + (2,)), retardation_length)
    both = deficit[..., None]
    h = law.equilibrium_thickness(both)
    energy, h_rate = law.potential_energy(h), 1.0 / law.restoring(h)
    r, r_rate = tension / deficit, tension / deficit ** 2
    height, height_rate = r[..., None] + h + energy / both, r_rate[..., None] + energy / both ** 2       # H_i, dH_i/dm
    cosine, sine = np.cos(opening)[..., None], np.sin(opening)[..., None]
    foot = (height[..., ::-1] + height * cosine) / sine
    foot_rate = (height_rate[..., ::-1] + height_rate * cosine) / sine
    beta = 0.5 * (np.pi - opening)
    flat = 1.0 / np.tan(0.5 * opening) - beta                                                             # G
    bent = np.maximum(-3.0 * bend_factor(opening) * bend * r / flat, -0.9)                                # X
    safe = np.where(np.abs(bent) < 1e-3, 1.0, bent)
    share = np.where(np.abs(bent) < 1e-3, bent * (-2.0 / 3.0 + bent * (0.5 - 0.4 * bent)),                 # F - 1
                     2.0 * (safe - np.log1p(safe)) / safe ** 2 - 1.0)
    area = ((0.5 * height - h) * foot).sum(axis=-1) + (flat * share - beta) * r ** 2
    rate = (((0.5 * height_rate - h_rate) * foot + (0.5 * height - h) * foot_rate).sum(axis=-1)
            - 2.0 * (flat * bent / (1.0 + bent) + beta) * r * r_rate)
    return Fillet(r, h, foot, height, area, rate, h_rate.mean(axis=-1))


# ---- the corner lines of a film space ----
class CornerLines:
    """Inner corners of a film space as line elements (e): dofs (k,) film dofs on them, local (e, n) indices into dofs,
    basis (q, n), slopes (e, q, n) [1/m], weights (e, q) [m] (half at a mirror plane, 2 pi R of a ring), radius (e,) [m]
    of rings or None, opening (e,) [rad], faces (e, 2) film elements, bend (e,) u . K and curvature (e,) |K| [1/m],
    extents (e, 2) [m] of the faces away from the corner, middles (e, d), lengths (e,) [m] drawn, line (e,) number of
    the smooth line, parts (e,), tangents (e, q, 3) unit vectors (None: rings), points (e, q, d), normals (e, 2, d) of
    both faces out of the solid, mirrored (e,) bool: the second face is the image of the first."""

    def __init__(self, space, *, local_dofs, basis, slopes, weights, radius, opening, faces, bend, curvature, extents,
                 middles, lengths, line, points, normals, mirrored, tangents=None):
        self.dofs, local = np.unique(local_dofs, return_inverse=True)
        self.local = np.asarray(local).reshape(local_dofs.shape)
        self.basis, self.slopes, self.weights, self.radius = basis, slopes, weights, radius
        self.opening, self.faces, self.bend, self.curvature = opening, faces, bend, curvature
        self.extents, self.middles, self.lengths, self.line = extents, middles, lengths, line
        self.tangents, self.points, self.normals, self.mirrored = tangents, points, normals, mirrored
        self.parts = space.component_of_element[faces[:, 0]]
        self.dof_parts = space.component_of_dof[self.dofs]
        self.n_parts, self.n_dofs, self.count = space.n_components, space.n_dofs, int(line.max()) + 1

    def matrix(self, coefficient, slopes=False, order=0):
        """CSR (k, k) of int coefficient (e, q) u v ds, or of u' v' (d/ds -> m / R on a ring of azimuthal order m)."""
        import scipy.sparse
        weights = self.weights * coefficient
        if not slopes:
            blocks = np.einsum('eq,qi,qj->eij', weights, self.basis, self.basis)
        elif self.radius is not None:
            blocks = np.einsum('eq,qi,qj->eij', weights * (order / self.radius[:, None]) ** 2, self.basis, self.basis)
        else:
            blocks = np.einsum('eq,eqi,eqj->eij', weights, self.slopes, self.slopes)
        rows = np.broadcast_to(self.local[:, :, None], blocks.shape)
        columns = np.broadcast_to(self.local[:, None, :], blocks.shape)
        return scipy.sparse.csr_matrix((blocks.ravel(), (rows.ravel(), columns.ravel())), shape=(len(self.dofs),) * 2)

    def on_film(self, matrix, columns=False):
        """The (k, k) matrix with its rows, and its columns too, on the film's dofs."""
        import scipy.sparse
        count = len(self.dofs)
        spread = scipy.sparse.csr_matrix((np.ones(count), (self.dofs, np.arange(count))), shape=(self.n_dofs, count))
        return (spread @ matrix @ spread.T if columns else spread @ matrix).tocsr()

    def values(self, corner_field) -> np.ndarray:
        """(e, q) of values (k,) on the lines."""
        return corner_field[self.local] @ self.basis.T

    def integral(self, density, labels, count) -> np.ndarray:
        """(count,) int density (e, q) ds by a label per line element (parts, line)."""
        return np.bincount(labels, weights=(self.weights * density).sum(axis=1), minlength=count)

    def deficit(self, space, chemical_potential, potential) -> np.ndarray:
        """(e, q) D = V - mu_0 [m^2/s^2]; chemical_potential (parts,), potential (m, q) of the static equation."""
        nodal = space.nodal_average(potential, ~space.free_surface)[self.dofs]
        return self.values(nodal) - chemical_potential[self.parts][:, None]

    def at_rest(self, space, law, chemical_potential, potential, tension, pushed=None):
        """CornerHelium, None where the film is not below saturation at a corner; law: that of space, tension: s, pushed
        (e, q) [m^2/s^2]: potential of light at the arcs, which `potential` then lacks (module header "Light")."""
        deficit = self.deficit(space, chemical_potential, potential) + (0.0 if pushed is None else pushed)
        if not (deficit > 0.0).all():
            return None
        return CornerHelium(self, fillet(deficit, self.opening[:, None], law.alpha[self.faces, 0][:, None, :], tension,
                                         law.retardation_length, self.bend[:, None]), pushed)

    def nearest_points(self, space) -> np.ndarray:
        """(e,) index into the flat (m, q) quadrature points of the space: the coated one nearest to a line element."""
        from scipy.spatial import cKDTree
        coated = np.flatnonzero(np.repeat(~space.free_surface, space.n_points))
        points = np.asarray(space.points).reshape(-1, self.middles.shape[1])
        return coated[cKDTree(points[coated]).query(self.middles)[1]]

    def along(self, space, velocity) -> np.ndarray:
        """(e, q) [m/s] of a flow v0 (m, q, 2) of a film on an outline along its rings: r v_phi / R, r v_phi
        continued to the corner on both faces (vortices in a face change it along the way)."""
        if self.radius is None:
            raise ValueError('superfluid film: the flow along inner corners is known on outlines only')
        distance = np.linalg.norm(space.points[self.faces] - self.middles[:, None, None], axis=3)      # (e, 2, q)
        near = np.argsort(distance, axis=2)[..., :2]
        (d0, d1), (g0, g1) = (np.moveaxis(np.take_along_axis(values, near, axis=2), 2, 0)
                              for values in (distance, (space.radius * velocity[..., 1])[self.faces]))
        return ((g0 + (g0 - g1) * d0 / (d1 - d0)).mean(axis=1) / self.radius)[:, None]

    def place(self, element) -> str:
        return place_text(self.middles[element])


@dataclass(frozen=True, eq=False)
class CornerHelium:
    """The helium of CornerLines at rest; fillet: arrays (e, q); pushed: as CornerLines.at_rest."""
    lines: CornerLines
    fillet: Fillet
    pushed: np.ndarray = None

    @property
    def volumes(self) -> np.ndarray:
        """(film parts,) [m^3] beyond the film, drawn part."""
        return self.lines.integral(self.fillet.area, self.lines.parts, self.lines.n_parts)

    @property
    def compliances(self) -> np.ndarray:
        """(film parts,) d volume / d mu [m s^2]."""
        return self.lines.integral(self.fillet.compliance, self.lines.parts, self.lines.n_parts)

    def foot_shares(self) -> np.ndarray:
        """(e,) largest foot / extent of its face, or foot and arc radius / radius of the line."""
        reach = self.fillet.foot.max(axis=1)                                                      # (e, 2)
        bent = np.maximum(reach.max(axis=1), self.fillet.radius.max(axis=1)) * self.lines.curvature
        return np.maximum((reach / self.lines.extents).max(axis=1), bent)

    def arcs(self) -> tuple:
        """(x (e, q, a, d) [m] points of the arcs from the corner line, normals (e, a, d) towards the corner, shares
        (e, a) of the mean < >, sum 1): module header "Light". Of a corner at a mirror plane the drawn half, twice."""
        lines, section = self.lines, self.fillet
        half = 0.5 * (np.pi - lines.opening)[:, None]
        nodes, weights = np.polynomial.legendre.leggauss(ARC_POINTS)
        angles = half * np.concatenate([0.5 * (nodes - 1.0), 0.5 * (nodes + 1.0)])              # > 0: at the first face
        angles = np.where(lines.mirrored[:, None], np.abs(angles), angles)
        shares = np.tile(weights, 2) * (np.cos(angles) / np.cos(half) - 1.0)
        first, second = lines.normals[:, 0], lines.normals[:, 1]
        middle, across, along = first + second, first - second, second - (first * second).sum(axis=1)[:, None] * first
        middle, across, along = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (middle, across, along))
        normals = np.cos(angles)[..., None] * middle[:, None] + np.sin(angles)[..., None] * across[:, None]
        centres = section.foot[..., :1] * along[:, None] + section.height[..., :1] * first[:, None]
        points = centres[:, :, None] - section.radius[..., None, None] * normals[:, None]
        return points, normals, shares / shares.sum(axis=1, keepdims=True)

    def terms(self, density, superfluid_density, order):
        """CornerTerms for LinearFilm.add_corners."""
        lines, section = self.lines, self.fillet
        inertia = lines.matrix(np.full(section.area.shape, density))
        return CornerTerms(
            lines=lines, inertia=lines.on_film(inertia), restoring=lines.matrix(density / section.compliance),
            flow=lines.on_film(lines.matrix(superfluid_density * section.area, True, order), columns=True),
            contents=lines.on_film(lines.matrix(section.area), columns=True), dof_parts=lines.dof_parts,
            density=density, mass=density * section.area, flowing=superfluid_density * section.area, order=order)

    def energy_densities(self, change, phi, density, superfluid_density, order) -> tuple:
        """(e, q) surface and flow energy [J/m], peak amplitudes (modes.FilmMode: surface_energy, kinetic_energy), of a
        (k,) and phi^ on the film's dofs."""
        lines, section = self.lines, self.fillet
        local = phi[lines.dofs][lines.local]
        slope = (np.einsum('en,eqn->eq', local, lines.slopes) if lines.radius is None
                 else local @ lines.basis.T * order / lines.radius[:, None])
        return (0.5 * density / section.compliance * np.abs(lines.values(change)) ** 2,
                0.5 * superfluid_density * section.area * np.abs(slope) ** 2)

    def energies(self, change, phi, density, superfluid_density, order) -> np.ndarray:
        """(lines,) [J] sum of both energy_densities."""
        total = sum(self.energy_densities(change, phi, density, superfluid_density, order))
        return self.lines.integral(total, self.lines.line, self.lines.count)

    def flow_ratio(self, speed, superfluid_share) -> np.ndarray:
        """(e,) largest |v0| / speed of the waves along the corner alone (module header), v0 (e, q) along the lines."""
        section = self.fillet
        return np.abs(speed * np.sqrt(section.compliance / (superfluid_share * section.area))).max(axis=1)

    def table(self) -> list:
        """One dict per smooth line: centre (a point on it), length, opening [deg], radius, cross_section, volume,
        equivalent_width (strip of the film beside it that takes up as much helium), foot_share; means along the
        line."""
        lines, section, rows = self.lines, self.fillet, []
        shares = self.foot_shares()
        for number in range(lines.count):
            own = np.flatnonzero(lines.line == number)
            weights = lines.weights[own]
            middles = lines.middles[own]
            centre = middles[np.argmin(((middles - np.average(middles, axis=0,
                                                              weights=lines.lengths[own])) ** 2).sum(axis=1))]

            def mean(values):
                return float((weights * values[own]).sum() / weights.sum())
            rows.append({'centre': centre, 'length': float(lines.lengths[own].sum()),
                         'opening': math.degrees(float(np.average(lines.opening[own], weights=lines.lengths[own]))),
                         'radius': mean(section.radius), 'cross_section': mean(section.area),
                         'volume': float((weights * section.area[own]).sum()),
                         'equivalent_width': mean(section.compliance / section.film_compliance),
                         'foot_share': float(shares[own].max())})
        return rows


@dataclass(frozen=True, eq=False)
class CornerTerms:
    """What corners add to a LinearFilm (module header): inertia C (n, k), restoring K_aa (k, k), flow (n, n), contents
    int A u v ds (n, n) [m^2], dof_parts (k,); for a moving wall density rho, mass rho A and flowing rho_s A (e, q)
    [kg/m] and the azimuthal order of rings."""
    lines: CornerLines
    inertia: object
    restoring: object
    flow: object
    contents: object
    dof_parts: np.ndarray
    density: float
    mass: np.ndarray
    flowing: np.ndarray
    order: int

    def wall_terms(self, shapes, gravity=None) -> tuple:
        """(B_f (n, j), B (n, j), rows of a in C (k, j), share of Ma (j, j)) of a wall that moves in j modes (module
        header): shapes (n, components, j) at the film's dofs, gravity (components,) [m/s^2] against the weight."""
        lines, order = self.lines, self.order
        local = shapes[lines.dofs][lines.local]                                                   # (e, n, c, j)
        moved = np.einsum('qn,encj->eqcj', lines.basis, local)
        if lines.radius is None:
            stretch = np.einsum('eqc,eqn,encj->eqj', lines.tangents, lines.slopes, local, optimize=True)
            along = np.einsum('eqc,eqcj->eqj', lines.tangents, moved)
            flowed = np.einsum('eq,eqn,eqj->enj', lines.weights * self.flowing, lines.slopes, along, optimize=True)
        else:
            along, radius = moved[:, :, 2], lines.radius[:, None, None]
            stretch = (moved[:, :, 0] + order * along) / radius
            flowed = self._loads(self.flowing, -order * along / radius)
        flowed = self._summed(flowed)
        result = [np.zeros((lines.n_dofs, flowed.shape[1])) for _ in range(2)]
        result[0][lines.dofs] = flowed
        result[1][lines.dofs] = flowed + self._summed(self._loads(self.mass, stretch))
        lifted = np.zeros_like(flowed)
        if gravity is not None and np.any(gravity):
            up = np.einsum('c,eqcj->eqj', np.asarray(gravity, dtype=np.float64), moved[:, :, :len(gravity)])
            lifted = self._summed(self._loads(np.broadcast_to(self.density, self.mass.shape), up))
        weighted = (lines.weights * self.mass)[..., None, None] * moved
        added = (np.einsum('eqci,eqcj->ij', weighted, moved)
                 - np.einsum('eqi,eqj->ij', (lines.weights * self.flowing)[..., None] * along, along))
        return *result, lifted, 0.5 * (added + added.T)

    def carried(self, speed):
        """N_c (k, n) of the module header for a flow v0 (e, q) [m/s] along rings."""
        lines, mobile = self.lines, self.density * self.flowing / self.mass
        return (-1j * lines.on_film(lines.matrix(mobile * speed * self.order / lines.radius[:, None])).T).tocsr()

    def _loads(self, coefficient, values) -> np.ndarray:
        """(e, n, j) int coefficient (e, q) values (e, q, j) psi ds."""
        return np.einsum('eq,qn,eqj->enj', self.lines.weights * coefficient, self.lines.basis, values, optimize=True)

    def _summed(self, local) -> np.ndarray:
        """(k, j) sums over the elements of (e, n, j)."""
        result = np.zeros((len(self.lines.dofs), local.shape[2]))
        np.add.at(result, self.lines.local, local)
        return result


# ---- finding them ----
def corner_lines(space, mirror_axes=(), smallest_turn=FACET_TURN):
    """CornerLines of an outline or surface film space where faces meet inwards at smallest_turn [deg] or more, None
    without one. ValueError where more than two film faces meet along an edge."""
    return (_rings if space.kind == 'outline' else _edges)(space, tuple(sorted(set(mirror_axes))), float(smallest_turn))


def _rings(space, _, smallest_turn):
    from .space_curve import chain_pairs, end_tangents, signed_turn
    mesh, forward = space.mesh, space.forward
    tail, head, leaving, arriving = end_tangents(space, space.order == 2)
    walls, axis_x, limit = ~space.free_surface, float(mesh.window[0]), smallest_turn * (1.0 - 1e-9)
    first, second = chain_pairs(space)
    turn, both = signed_turn(arriving[first], leaving[second]), walls[first] & walls[second]
    sharp = np.zeros(space.n_elements, dtype=bool)                                    # the face ends at the head
    sharp[first] = (np.abs(turn) >= limit) | ~both
    inner = both & (turn <= -limit) & (head[first, 0] - axis_x > 1e-9 * np.ptp(mesh.points[:, 0]))
    first, second = first[inner], second[inner]
    if not first.size:
        return None
    a, b = (values / np.linalg.norm(values, axis=1, keepdims=True) for values in (arriving[first], leaving[second]))
    opening = np.pi - np.arccos(np.clip((a * b).sum(axis=1), -1.0, 1.0))
    normals = np.stack([np.stack([t[:, 1], -t[:, 0]], axis=1) for t in (a, b)], axis=1)
    bisector = normals.sum(axis=1)
    bisector /= np.linalg.norm(bisector, axis=1, keepdims=True)
    places, count = head[first], len(first)
    radius = places[:, 0] - axis_x
    dofs = space.element_dofs[first, np.where(forward[first], 1, 0)]
    widths = _face_lengths(space, sharp, tail, head)
    return CornerLines(
        space, local_dofs=dofs[:, None], basis=np.ones((1, 1)), slopes=np.zeros((count, 1, 1)),
        weights=2.0 * np.pi * radius[:, None], radius=radius, opening=opening, faces=np.stack([first, second], axis=1),
        bend=-bisector[:, 0] / radius, curvature=1.0 / radius,
        extents=np.stack([widths[first], widths[second]], axis=1), middles=places,
        lengths=2.0 * np.pi * radius, line=np.arange(count), points=places[:, None], normals=normals,
        mirrored=np.zeros(count, dtype=bool))


def _face_lengths(space, sharp, tail, head) -> np.ndarray:
    """(m,) [m] along the smooth face each element belongs to. A face that ends at a side of the drawing (axis, mirror
    plane) goes on as its image: twice its length."""
    window = np.array(space.mesh.window, dtype=np.float64)
    near = 1e-9 * np.ptp(space.mesh.points, axis=0).max()

    def outside(point):
        return (np.abs(np.concatenate([point, point]) - window) < near).any()
    result = np.zeros(space.n_elements)
    for chain in space.chains:
        elements, lengths = chain.elements, space.edge_lengths[chain.elements]
        ends = np.flatnonzero(sharp[elements])
        if chain.closed and ends.size:                                                   # start behind a sharp end
            elements, lengths = np.roll(elements, -ends[0] - 1), np.roll(lengths, -ends[0] - 1)
            ends = np.flatnonzero(sharp[elements])
        starts = np.concatenate([[0], ends + 1])
        for start, stop in zip(starts, np.append(starts[1:], len(elements))):
            own = elements[start:stop]
            if not own.size:
                continue
            total = lengths[start:stop].sum()
            doubled = not chain.closed and ((start == 0 and outside(tail[own[0]]))
                                            or (stop == len(elements) and outside(head[own[-1]])))
            result[own] = total * (2.0 if doubled else 1.0)
    return result


def _edges(space, mirror_axes, smallest_turn):
    from ...fem.quadrature import gauss_line
    from .space_curve import curve_basis, curve_basis_slopes
    mesh = space.mesh
    pairs = corner_ridges(space, mirror_axes, smallest_turn * (1.0 - 1e-9))
    if not pairs.first.size:
        return None
    if (np.bincount(pairs.edge)[pairs.edge] > 1).any() or pairs.crowded.any():
        worst = int(np.argmax(pairs.crowded | (np.bincount(pairs.edge)[pairs.edge] > 1)))
        raise ValueError('superfluid film: more than two film faces meet along the edge near '
                         f'{place_text(mesh.points[mesh.edges[pairs.edge[worst]]].mean(axis=0))}: which of them '
                         'form an inner corner is open. Separate or merge the solids that touch there')
    edges = pairs.edge
    ends = mesh.points[mesh.edges[edges]]                                                         # (e, 2, 3)
    curved = space.order == 2 and mesh.curved
    nodes = np.concatenate([ends, mesh.edge_midpoints[edges][:, None]], axis=1) if curved else ends
    t, rule = gauss_line(5)
    tangents = np.einsum('qn,enc->eqc', curve_basis_slopes(2 if curved else 1, t), nodes)
    speed = np.linalg.norm(tangents, axis=-1)
    entities = np.concatenate([mesh.edges[edges], mesh.n_points + edges[:, None]], axis=1)[:, :space.order + 1]
    normals = pairs.first_normal, pairs.second_normal
    bisector = normals[0] + normals[1]
    bisector /= np.linalg.norm(bisector, axis=1, keepdims=True)
    bending, line = _line_curvature(mesh.edges[edges], ends, smallest_turn)
    lengths = speed @ rule
    return CornerLines(
        space, local_dofs=np.searchsorted(space.dof_entities, entities), basis=curve_basis(space.order, t),
        slopes=curve_basis_slopes(space.order, t) / speed[..., None],
        weights=speed * rule * np.where(pairs.mirrored, 0.5, 1.0)[:, None], radius=None,
        opening=np.pi - np.radians(_turn(*normals)), faces=np.stack([pairs.first, pairs.second], axis=1),
        bend=(bisector * bending).sum(axis=1), curvature=np.linalg.norm(bending, axis=1),
        extents=_face_extents(space, pairs, ends, normals, smallest_turn),
        middles=nodes[:, -1] if curved else ends.mean(axis=1), lengths=lengths, line=line,
        points=np.einsum('qn,enc->eqc', curve_basis(2 if curved else 1, t), nodes), normals=np.stack(normals, axis=1),
        mirrored=pairs.mirrored, tangents=tangents / speed[..., None])


def _line_curvature(nodes, ends, smallest_turn) -> tuple:
    """(curvature vector (e, 3) [1/m], number of the smooth line (e,)) of corner edges: two edges that share a node no
    third one reaches and turn there by less than smallest_turn form one line; K = 2 (t_2 - t_1) / (l_1 + l_2) at the
    node."""
    count = len(nodes)
    order = np.argsort(nodes.ravel(), kind='stable')
    ids, owner, side = nodes.ravel()[order], order // 2, order % 2
    _, starts, sizes = np.unique(ids, return_index=True, return_counts=True)
    starts = starts[sizes == 2]
    one, two, at_one, at_two = owner[starts], owner[starts + 1], side[starts], side[starts + 1]
    before = ends[one, at_one] - ends[one, 1 - at_one]
    after = ends[two, 1 - at_two] - ends[two, at_two]
    sizes = np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1)
    directions = before / sizes[0][:, None], after / sizes[1][:, None]
    smooth = _turn(*directions) < smallest_turn
    one, two = one[smooth], two[smooth]
    bend = (2.0 * (directions[1] - directions[0]) / (sizes[0] + sizes[1])[:, None])[smooth]
    total, known = np.zeros((count, 3)), np.zeros(count)
    for own in (one, two):
        np.add.at(total, own, bend)
        np.add.at(known, own, 1.0)
    return total / np.maximum(known, 1.0)[:, None], _patches(count, one, two)


def _face_extents(space, pairs, ends, normals, smallest_turn) -> np.ndarray:
    """(e, 2) [m] from the middle of a corner edge straight across each of its faces to the next sharp or open side of
    that face; twice that where the face goes on behind a side of the model (its image)."""
    from ...fem.dofs3d import face_entities
    from .filling import _element_normals
    mesh, own_normals = space.mesh, _element_normals(space)
    edges = face_entities(mesh, 2, space.element_entities)[:, 3:] - mesh.n_points
    _, ridges = np.unique(edges, return_inverse=True)
    ridges = np.asarray(ridges).reshape(edges.shape)
    first, second, shared = _neighbours(ridges)
    walls = ~space.free_surface
    smooth = walls[first] & walls[second] & (_turn(own_normals[first], own_normals[second]) < smallest_turn)
    labels = _patches(space.n_elements, first[smooth], second[smooth])
    open_ridge = np.ones(int(ridges.max()) + 1, dtype=bool)
    open_ridge[shared[smooth]] = False
    element, side = np.nonzero(open_ridge[ridges] & walls[:, None])
    sides = mesh.points[mesh.edges[edges[element, side]]]                                         # (b, 2, 3)
    factor, near = np.ones(len(element)), 1e-9 * np.ptp(mesh.points, axis=0).max()
    for axis in range(3):
        for plane in (mesh.points[:, axis].min(), mesh.points[:, axis].max()):
            on_side = (np.abs(sides[:, :, axis] - plane) < near).all(axis=1)
            goes_on = 2.0 * np.degrees(np.arcsin(np.minimum(np.abs(own_normals[element, axis]), 1.0))) < smallest_turn
            factor[on_side & goes_on] = 2.0
    middles, along = ends.mean(axis=1), ends[:, 1] - ends[:, 0]
    result = np.full((len(ends), 2), np.inf)
    for k, faces in enumerate((pairs.first, pairs.second)):
        away = normals[1 - k] - (normals[0] * normals[1]).sum(axis=1)[:, None] * normals[k]
        away /= np.linalg.norm(away, axis=1, keepdims=True)
        for patch in np.unique(labels[faces]):
            corner, border = np.flatnonzero(labels[faces] == patch), np.flatnonzero(labels[element] == patch)
            step = max(1, _CHUNK // max(len(border), 1))
            for part in (corner[start:start + step] for start in range(0, len(corner), step)):
                start, stop = (np.einsum('ebc,ec->eb', sides[border, end] - middles[part][:, None], along[part])
                               for end in (0, 1))
                crossed = (start * stop <= 0.0) & (start != stop)
                share = np.divide(start, start - stop, out=np.zeros_like(start), where=crossed)[..., None]
                points = sides[border, 0] + share * (sides[border, 1] - sides[border, 0])
                reach = np.einsum('ebc,ec->eb', points - middles[part][:, None], away[part])
                reach = np.where(crossed & (reach > near), reach * factor[border], np.inf)
                result[part, k] = reach.min(axis=1, initial=np.inf)
    return result


# ---- checks and the held volume, for a film solver ----
def missed_text(space, law, lines, helium, profile, potential) -> str:
    """A warning for a film without its corners where they would take up more than MISSED_COMPLIANCE of what the film
    does or where nothing holds them (a film above saturation), '' else. How much: only of fillets that fit on their
    faces. A wider one ends at the edges of its faces and takes up far less than the formula says (radius 0.9 um against
    a step of 0.22 um around r = 1 um: 270 % told, 44 % integrated)."""
    if not helium.surface_tension > 0.0:
        return ''
    deficit = lines.deficit(space, profile.chemical_potential, potential).min(axis=1)
    if not (deficit > 0.0).all():
        return (f'helium gathers in the inner corners of the solid, near {lines.place(int(deficit.argmin()))} without '
                'end: this film is above saturation (surface tension on a strongly bent body, or light, does that), so '
                'the corners draw helium from it and none of them comes to rest. That is left out here: the real film '
                'is thinner by an unknown amount and has other waves, and corner_helium does not hold it either. Take '
                'less helium, or fill the space with a filled_volume')
    held = lines.at_rest(space, law, profile.chemical_potential, potential, helium.surface_tension / helium.density)
    films = np.where(space.free_surface[:, None], 0.0, 1.0 / law.vdw.restoring(
        np.where(space.free_surface[:, None], 1.0, space.values_at_quadrature(profile.thickness))))
    count = len(lines.parts)
    films = space.component_sums(space.load(films))
    compliance = lines.integral(held.fillet.compliance, np.arange(count), count)
    fits = held.foot_shares() <= LARGEST_FOOT
    for own in (fits, ~fits):
        counted = np.where(own, compliance, 0.0)
        shares = np.bincount(lines.parts, weights=counted, minlength=lines.n_parts) / films
        part = int(np.argmax(shares))
        if shares[part] > MISSED_COMPLIANCE:
            break
    else:
        return ''
    worst = int(np.argmax(np.where(lines.parts == part, counted, -1.0)))
    start = f'helium gathers in the inner corners of the solid, near {lines.place(worst)} '
    if not fits[worst]:
        return (f'{start}so much that it does not fit between the faces, and is left out here: it changes thickness '
                'and waves by an unknown amount, and corner_helium does not hold it either. Take less helium, or fill '
                'the space with a filled_volume')
    percent = float(f'{100.0 * shares[part]:.2g}')
    return (f'{start}a rounded filling of radius {held.fillet.radius[worst].mean():.3g} m, and is left out here: under '
            f'a wave the corners would take up {percent:g} % of what the film does'
            f"{'' if fits.all() else ' (without those whose filling does not fit between the faces)'}, which lowers "
            'resonance frequencies. The feature corner_helium includes it (not in 3D with vortices or currents, not '
            'in runs in time)')


def check_feet(lines, held, helium, label) -> str:
    """ValueError where a fillet does not fit on its faces, the text of a warning where it nearly does not, '' else."""
    shares = held.foot_shares()
    worst = int(np.argmax(shares))
    if not shares[worst] > SMALL_FOOT:
        return ''
    section = held.fillet
    text = (f'the helium in the inner corner near {lines.place(worst)} (radius {section.radius[worst].max():.3g} m, '
            f'film {section.thickness[worst].max() / _NM:.3g} nm) reaches {section.foot[worst].max():.3g} m along its '
            f'faces, {shares[worst]:.2g} x the smallest of their width and the radius of the corner line')
    remedy = 'Take less helium, or fill the space with a filled_volume'
    if lines.bend[worst] > 0.0:                                 # r = R / 2: the feet meet; meniscus slope R / (2 r)
        remedy += ('. In a round blind hole this helium closes over the middle near a radius of half that of the hole, '
                   f'and the hole can be full from {0.5 / LARGEST_SLOPE:.2f} x its radius on (below, its surface is '
                   'too steep): between the two the model has no shape for it')
    if shares[worst] > LARGEST_FOOT:
        raise ValueError(f'{label}: {text}: it would meet the helium of the next corner. {remedy}')
    return f'{text}: the film between the corners is short and the shape of the helium rough. {remedy}'


def check_speed(lines, held, helium, omega, energies, total, label) -> str:
    """Quasi-static fillet (module header): ValueError or the text of a warning for a wave at omega [rad/s] with the
    energies (lines,) and total [J], '' else."""
    counted = energies > COUNTED_SHARE * total
    if not counted.any():
        return ''
    radii = np.where(counted[lines.line], held.fillet.radius.max(axis=1), 0.0)
    worst = int(np.argmax(radii))
    speed = float(omega) ** 2 * radii[worst] ** 3 * helium.density / helium.surface_tension
    if not speed > SLOW:
        return ''
    text = (f'at {float(omega) / (2.0 * math.pi):.6g} Hz the helium in the inner corner near {lines.place(worst)} '
            f'(radius {radii[worst]:.3g} m) does not keep its rounded shape: omega^2 r^3 rho / sigma = {speed:.2g}')
    if speed > FASTEST:
        raise ValueError(f'{label}: {text}, close to or above the resonance of the corner itself (about 5), which this '
                         'model does not hold. Take less helium, a lower frequency or fewer resonances')
    return f'{text}; the error of the corner is about {100.0 * speed / 5.0:.0f} % of its effect'


def volume_with_corners(lines, space, law, tension, target, potential, solve, fillets):
    """StaticProfile that holds `target` [m^3] in film (and menisci) and corners together, one mu_0 for all parts:
    solve(film volume, start) -> StaticProfile, fillets(mu_0 (parts,), potential) -> CornerHelium or None. Secant steps
    in the film's own volume v on v + corners(mu_0(v)) = target, inside a bracket."""
    areas = np.where(space.free_surface, 0.0, space.element_areas)
    alpha = law.alpha[:, 0]
    level = float(areas @ space.element_average(potential)) / areas.sum()

    def flat(deficit):                                          # estimate: flat films, corners at the mean potential
        film = float(areas @ VanDerWaals(alpha, law.retardation_length).equilibrium_thickness(deficit))
        held = lines.at_rest(space, law, np.full(space.n_components, level - deficit), np.broadcast_to(
            level, potential.shape), tension)
        return film, film + float(held.volumes.sum()) - target
    low = float(-VanDerWaals(alpha.max(), law.retardation_length).chemical_potential(target / areas.sum()))
    while flat(low)[1] < 0.0:
        low *= 0.5
    high = 2.0 * low
    while flat(high)[1] > 0.0:
        low, high = high, 2.0 * high
    for _ in range(30):
        middle = math.sqrt(low * high)
        low, high = (middle, high) if flat(middle)[1] > 0.0 else (low, middle)
    volume, slope = flat(high)[0], None
    bracket, before, profile = [0.0, target], None, None
    for _ in range(_ROUNDS):
        profile = solve(volume, None if profile is None else profile.thickness)
        held = fillets(profile.chemical_potential, potential)
        if held is None:
            raise ValueError('superfluid film: at an inner corner the film is not below saturation: with this much '
                             'helium the corner has no rounded filling of its own. Take less helium')
        excess = volume + float(held.volumes.sum()) - target
        if abs(excess) <= VOLUME_TOLERANCE * target:
            return profile
        bracket[0 if excess < 0.0 else 1] = volume
        if before is None:
            film = float(space.load(np.where(space.free_surface[:, None], 0.0, 1.0 / law.vdw.restoring(np.where(
                space.free_surface[:, None], 1.0, space.values_at_quadrature(profile.thickness))))).sum())
            slope = 1.0 + float(held.compliances.sum()) / film
        elif volume != before[0]:
            slope = (excess - before[1]) / (volume - before[0])
        before = volume, excess
        volume = volume - excess / slope if slope > 0.0 else -1.0
        if not bracket[0] < volume < bracket[1]:
            volume = 0.5 * (bracket[0] + bracket[1])
    raise RuntimeError('superfluid film: the helium held by film and corners together did not converge')
