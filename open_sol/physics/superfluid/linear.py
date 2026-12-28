"""LinearFilm: small waves of a superfluid film about its static thickness as one system K x = omega B x that later
topics extend (background flow, damping, further fields), with the driven response at a frequency and the static
response. Host numpy, scipy inside functions."""
# Linearised about h = d(x) at rest, eta = h - d, v_s = grad phi, normal fluid clamped:
#   rho eta_t = -div(rho_s d grad phi) + F_eta,   rho phi_t = -(rho f eta - sigma lap eta) + F_phi.
# Tested with v* and integrated by parts, no flux and d eta / dn = 0 at every edge:
#   rho M eta_t = L phi + F_eta,   rho M phi_t = -A eta + F_phi,
#   M = mass(1),  L = stiffness(rho_s d),  A = mass(rho f) + stiffness(sigma)   (all symmetric, L >= 0, A > 0).
# rho_s is a coefficient like d: it may vary with the place, the temperature and the thickness.
#
# General form. Every field y_e has one rate equation C_e dy_e/dt = sum_f G_ef y_f + F_e; the fields are 'phi', 'eta'
# (C = rho M) and those of add_field (e.g. a film temperature); the equations are named after the field whose rate they
# give. add_rate_term(e, f, G) adds to the right-hand side: a topic states its time-domain equation, no phases.
# Phase convention: exp(+j omega t) and phi = j phi^ (eta = eta0 cos wt goes with phi = -phi^ sin wt). With y = (j phi^,
# eta, T, ..) and the row factors r = -j ('eta' and added fields), -1 ('phi'), equation 'eta' placed first:
#   K x = omega B x,  x = (phi^, eta, T, ..),   K_ef = r_e G_ef c_f,  c_phi = j, c = 1 else;   B = [[0, rho M, 0],
#   [rho M, 0, 0], [0, 0, C]].   At rest K = diag(L, A): real symmetric, spectrum +-omega.   Driven: (K - omega B) x =
#   -r_e F_e, i.e. +j F_eta, +F_phi, +j F_T.
# Im omega > 0 is damping, Q = Re omega / (2 Im omega). At rest (1/2) x^H K x = (phi^H L phi + eta^H A eta) / 2.
#
# Background flow v0 (tangent, rho_s d v0 divergence-free), w = d(rho_s h)/dh (rho_s when it does not depend on h):
#   rho eta_t += -div(w eta v0),   rho phi_t += -w v0 . grad phi;   N = advection(w v0): G_eta,eta += N^H, G_phi,phi += -N
#   -> K = [[L, -j N^H], [j N, A]], Hermitian: frequencies stay real while K is positive (flow slower than the waves).
#
# Constants. phi = const on a film part is a null vector of K (omega = 0): right_null finds the parts for which that
# holds. If int rho eta over the part is conserved too, the same constant is a left null vector (volume_conserved); a
# reservoir or evaporation breaks this. Neither is a mode (modes.py takes them out).
# Scaling: K entries of phi and eta differ by many orders; x = s z with s_phi = diag(L)^-1/2, s_eta = diag(A)^-1/2 (means),
# added fields by their capacity at the same frequency scale. One number per field keeps every symmetry.
# Rows of an added field (_combine_rows, _pivot_rows), K and B alike: the modes stay as they are. Entropy stays where
# superfluid leaves, C dT/dt = -T0 s L phi + ..: up to 1e4 x the diagonal of phi, or, scaled down to it, a diagonal of T
# far below the fountain term rho s M in its column. Either way a factorisation takes pivots off the diagonal and loses
# its order (20 x the fill, 200 x the time; hidden only where evaporation or conduction makes the diagonal of T large).
# T0 s x the mass balance added to that row takes the flow out: C dT/dt + T0 s rho d eta/dt = .. couples T to eta alone,
# at the same place. One factor for all added rows then makes the diagonal of T as large as the fountain term even at
# the slowest wave, and no larger: at 1.9 K rows of T in front of those of eta fill the factor up again.
# Fields of azimuthal order m >= 1 or on held dofs are 0 there; their rows and columns are left out (free masks).
#
# Filled volumes (extend_potential, volume.py). On the free surface of helium that fills a hole (space.free_surface) no
# wall acts: f = 0 (or the weight of the surface) in A, eta is the normal displacement. The field 'phi' grows by the
# potential Phi_i at the interior dofs of the volume, x = ((phi^, Phi^_i), eta, ..), Phi_i = j Phi^_i:
#   K_phiphi = [[L + V_ss, V_si], [V_si^T, V_ii]],   B rows and columns of Phi_i = 0 (lap Phi = 0 holds at any omega).
# Still real symmetric; the constant of a part covers its volumes; every other term acts on the film's dofs only (padded
# with 0). One scale for the whole grown field keeps constants constant: diag(V_ii) / diag(L) ~ element size / d.
# d on the free surface is the helium between the plane of the mouth, where the volume ends, and the surface (the static
# height, 0 where it lies below): L holds its flow with rho_s of the bulk. It is small but needed: a film ends at the
# rim in a line, and a line source into a volume has a kinetic energy ~ (2 / pi) ln(1 / element size) that grows without
# end as the mesh is refined; the layer spreads the source over a length ~ d, as in truth.
#
# Moving wall (add_wall_motion, wall_motion.py). The solid vibrates in k modes of amplitude a, rate v = a_t: 'phi' grows by v
# = j v^ behind its other dofs, 'eta' (then measured from the moving wall along its normal) by a, phi is the potential of the
# velocity in space:
#   L phi = rho M eta_t + B a_t,  A eta + C a = -rho M phi_t,  C^T eta + Ka a = -Ma v_t - B^T phi_t,  Ma v = Ma a_t
#   K_phiphi = diag(L, Ma),  K_etaeta = [[A, C], [C^T, Ka]],  capacity [[rho M, B], [0, Ma]] (rows phi, v; columns eta, a).
# Real symmetric, (1/4) x^H K x the energy of helium and solid; a constant phi has v = 0 and conserves c^T (rho M eta + B a).
# a and v have scales of their own.
# Further terms (add_wall_term) use the names of the solid's own pair: equation 'solid_rate' (that of Ma v_t + B^T phi_t, r =
# -1), fields 'solid_rate' (v, c = j) and 'solid' (a, c = 1). They need B split, B = B_f + B_s: B_f (flowing) = load of grad psi
# . rho_s d u_t, the only part that a superflow phi can undo (L phi - B_f v: the superflow relative to the wall); B_s
# (stretched): thinning by stretching and the turn of the wall, no superflow against the normal fluid.
#   Friction at the rate Gamma acts on the superflow relative to the wall: with L P = B_f and chi = phi - P v
#     rho M phi_t = .. - Gamma rho M chi,   Ma v_t + B^T phi_t = .. - Gamma B_s^T chi:   dE/dt = -Gamma chi^T L chi <= 0
#   (the second term is the pressure of the first on the stretching wall; a constant in chi changes nothing). A solid that
#   carries its film along, P v = phi, is not damped by it.
# Driven (DrivenFilm): a force on mode k is the source 'solid_rate'; a mode whose amplitude is given (`shaken`, a
# support that is moved) loses its two rows and goes to the right-hand side.
# A film temperature: thermal.py. A background flow (wall_flow.py: G, E, W) adds +G^H a to the equation 'eta' and -G
# phi to 'solid_rate', and rates: -E a_t on the left of 'phi', E^H eta_t + W a_t on that of 'solid_rate'
# (_wall_rates). They enter the capacity as jE, -jE^H, -jW: Hermitian, no damping; not with a film temperature or
# filled volumes.
#
# Inner corners (add_corners, corners.py). The helium in them flows and takes up helium along the edge: 'eta' grows by
# a, the change of its cross-section at the k dofs of the corner lines, phi is the film's own there:
#   L += line flow,   A -> diag(A, K_aa),   capacity [rho M, C] (rows phi; columns eta, a),   equation 'phi' has k more
# rows. Terms of the equation 'phi' need these rows too (grown_inertia, potential_source give them). a has a scale of
# its own. On a moving wall (add_corners first) B and Ma hold the share of the corners and C has a block of rows for a
# (MovingWall.lifted_corners): K_etaeta = [[A, 0, C], [0, K_aa, C^c], [C^T, C^cT, Ka]]; the friction and heat terms
# above hold with rho M chi -> [rho M, C]^T chi. A background flow along the corners has N_c (k, n) below N
# (corners.py): G_phi,phi += -[N, N_c]^T, G_eta,(eta a) += [N^H, N_c^H]; not on a moving wall.
import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

SYMMETRY_TOLERANCE = 1e-12     # x the largest entry of a pair of blocks (_mirrored)
_CANCELLED = 1e-14             # what is left of an entry that the mass balance takes out of an added row (round-off)
NULL_TOLERANCE = 1e-10         # row sums of K against those of |K|, row by row, for a constant to be a null vector
                               # (their roundoff grows as the squared aspect ratio of an element: 1e-12 at 100)
_ROW_FACTORS = {'phi': -1.0, 'solid_rate': -1.0}   # r_e of the module header (every other equation: -j)


@dataclass(frozen=True, eq=False)
class MovingWall:
    """The k modes of a vibrating solid under a film (module header "Moving wall"; n_phi: film dofs, then interior dofs of
    filled volumes)."""
    carried: np.ndarray        # B (n_phi, k), real
    lifted: np.ndarray         # C (n_dofs, k), real
    solid_mass: np.ndarray     # (k, k) of the bare solid [kg for amplitudes in m]
    added_mass: np.ndarray     # (k, k) helium that must follow the wall: Ma = solid_mass + added_mass
    stiffness: np.ndarray      # Ka (k, k), complex symmetric with a loss factor
    shapes: np.ndarray         # (n_dofs, components, k) displacement of the wall at the film's dofs
    flowing: np.ndarray        # B_f (n_dofs, k), real
    lifted_corners: np.ndarray = None   # C^c (dofs of the corner lines, k), real; None without corners

    @property
    def count(self) -> int:
        return len(self.solid_mass)

    @property
    def mass(self) -> np.ndarray:
        return self.solid_mass + self.added_mass

    @property
    def stretched(self) -> np.ndarray:
        """B_s (n_dofs, k)."""
        return self.carried[:len(self.flowing)] - self.flowing


class LinearFilm:
    """The linear film system (module header) on a FilmSpace. thickness d [m], restoring f [m/s^2] and
    superfluid_density rho_s [kg/m^3] are coefficients of the space (number, per element or per quadrature point);
    density rho [kg/m^3] and surface_tension [N/m] numbers. add_* calls come before the first solve or between solves
    (the assembled system is then rebuilt)."""

    def __init__(self, space, *, thickness, restoring, superfluid_density, density, surface_tension, name='superfluid film'):
        self.space, self.name = space, str(name)
        self.density, self.surface_tension = float(density), float(surface_tension)
        self.thickness = space.at_quadrature(thickness)
        self.superfluid_density = space.at_quadrature(superfluid_density)
        restoring = space.at_quadrature(restoring)
        mouths = space.free_surface[:, None]                  # free surface of a filled volume: no film (header)
        if not (self.density > 0.0 and self.surface_tension >= 0.0):
            raise ValueError(f'{self.name}: need a density > 0 and a surface tension >= 0, got {density!r}, '
                             f'{surface_tension!r}')
        # on a concave wall (laws.SurfaceLaw) f = U'' - (sigma / rho) sum k_i^2 may be < 0 in a stable film: judge U''
        wall = restoring
        if space.curvatures.any():
            bends = space.curvatures / (1.0 - space.curvatures * self.thickness[..., None])
            wall = restoring + self.surface_tension / self.density * (bends ** 2).sum(axis=-1)
        for values, what, valid in ((self.thickness, 'thickness', np.where(mouths, self.thickness >= 0.0,
                                                                           self.thickness > 0.0)),
                                    (restoring, 'restoring coefficient U',
                                     np.where(mouths, restoring >= 0.0, wall > 0.0)),
                                    (self.superfluid_density, 'superfluid density', self.superfluid_density > 0.0)):
            if np.iscomplexobj(values) or not valid.all():
                raise ValueError(f'{self.name}: the {what} must be real and > 0 on the whole film (no superfluid '
                                 'there: leave that part out of the film)'
                                 + (' (thickness and restoring force on the free surface of a filled volume: >= 0)'
                                    if mouths.any() else ''))
        if (self.superfluid_density > self.density * (1.0 + 1e-9)).any():
            raise ValueError(f'{self.name}: the superfluid density exceeds the total density {self.density:g} kg/m^3')
        self.inertia = space.mass(self.density)                                                    # rho M
        self.potential_stiffness = space.stiffness(self.superfluid_density * self.thickness)       # L, grown: K_phiphi
        self.bulk_parts, self.bulk_held = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)     # interior dofs
        self.extended = False         # extend_potential was called
        self.restoring_matrix = space.combine((1.0, space.mass(self.density * restoring)),
                                              (1.0, space.stiffness(self.surface_tension)))        # A
        self.capacities = {'phi': self.inertia, 'eta': self.inertia}
        self.per_mass = {}                     # added field -> per_mass of add_field
        self._held = {'phi': space.held, 'eta': space.held}
        self.wall = None              # MovingWall of add_wall_motion
        self.corners = None           # corners.CornerTerms of add_corners
        self.flow = None              # N of add_background_flow (header), None at rest: further fields read it
        self.corner_flow = None       # N_c (k, n) of that flow, with corners
        self.wall_flow = None         # wall_flow.WallFlow of that flow over a moving wall
        self.friction = None          # (Gamma, P) of add_flow_damping over a moving wall
        self._terms = []                                                                           # (equation, field, G)
        self._wall_terms = []         # the same with 'solid_rate' or 'solid' in them, dense (add_wall_term)
        self._wall_rates = []         # (equation, field, C): C d(field)/dt on the left-hand side, dense (header)

    # ---- extensions ----
    @property
    def fields(self) -> tuple:
        """Field names in the order of x: 'phi', 'eta', then the added ones."""
        return tuple(self.capacities)

    @property
    def flux_stiffness(self):
        """L (n_dofs, n_dofs) of a film without filled volumes; ValueError with them (their flow is not in it:
        potential_stiffness acts on the grown potential (phi, bulk))."""
        if self.wall is not None:
            raise ValueError(f'{self.name}: this analysis knows a film on a solid at rest only, not one that vibrates')
        return self.film_flux()

    def film_flux(self):
        """flux_stiffness for a caller that knows a moving wall."""
        if self.extended or self.space.free_surface.any():
            raise ValueError(f'{self.name}: this analysis knows the flow of the film only, not that of the helium in '
                             'filled volumes; leave filled_volume or the analysis out')
        return self.potential_stiffness

    def extend_potential(self, stiffness_ss, stiffness_si, stiffness_ii, parts, held=None) -> None:
        """Grow the field 'phi' by the n_i interior dofs of helium volumes (module header "Filled volumes";
        volume.BulkPotential.coupling returns the arguments): real stiffness blocks, symmetric as a whole, over film
        dofs s and interior dofs i; parts (n_i,): film part (space.component_of_dof) each interior dof belongs to; held
        (n_i,) bool: fixed at 0. Solutions then carry the interior values as 'bulk'. Once per film."""
        import scipy.sparse
        n_film, parts = self.space.n_dofs, np.asarray(parts, dtype=np.int64)
        held = np.zeros(len(parts), dtype=bool) if held is None else np.asarray(held, dtype=bool)
        blocks = [block.tocsr() for block in (stiffness_ss, stiffness_si, stiffness_ii)]
        shapes = [(n_film, n_film), (n_film, len(parts)), (len(parts), len(parts))]
        if self.extended or self.wall is not None:
            raise ValueError(f'{self.name}: the potential was extended before; give all filled volumes at once, before '
                             'the motion of the wall')
        if [block.shape for block in blocks] != shapes or held.shape != parts.shape:
            raise ValueError(f'{self.name}: stiffness blocks of filled volumes of the shapes '
                             f'{[block.shape for block in blocks]} and {held.shape} held dofs, expected {shapes}')
        if any(np.iscomplexobj(block.data) or not np.isfinite(block.data).all() for block in blocks):
            raise ValueError(f'{self.name}: the stiffness of filled volumes must be real and finite')
        if parts.size and not 0 <= parts.min() <= parts.max() < self.space.n_components:
            raise ValueError(f'{self.name}: part numbers of filled volumes outside 0 to {self.space.n_components - 1}')
        labels = self.space.component_of_dof, parts
        for block, rows, columns in zip(blocks, (labels[0], labels[0], parts), (labels[0], parts, parts)):
            entries = block.tocoo()
            if (rows[entries.row] != columns[entries.col]).any():
                raise ValueError(f'{self.name}: a filled volume joins films that the film space holds for separate '
                                 'parts (build it with filled_elements)')
        corner, side, inner = blocks
        self.potential_stiffness = scipy.sparse.bmat([[self.potential_stiffness + corner, side], [side.T, inner]],
                                                     format='csr')
        self.bulk_parts, self.bulk_held, self.extended = parts, held, True
        self._forget()

    def add_corners(self, corners) -> None:
        """Helium in inner corners (corners.CornerTerms; module header), before every term and field. Solutions then
        carry the change of its cross-section 'corner' (k,) [m^2]."""
        if self._terms or len(self.fields) > 2 or self.wall is not None or self.corners is not None:
            raise ValueError(f'{self.name}: the helium in corners comes once, before the motion of the wall, damping '
                             'and further fields')
        count = len(corners.dof_parts)
        for matrix, shape in ((corners.inertia, (self.space.n_dofs, count)), (corners.restoring, (count, count)),
                              (corners.flow, (self.space.n_dofs,) * 2), (corners.contents, (self.space.n_dofs,) * 2)):
            if matrix.shape != shape or not np.isfinite(matrix.data).all():
                raise ValueError(f'{self.name}: a matrix of the corners is not finite or of the shape {matrix.shape}, '
                                 f'expected {shape}')
        if not (corners.restoring.diagonal() > 0.0).all():
            raise ValueError(f'{self.name}: the helium in a corner must grow with its chemical potential')
        self.corners = corners
        self.potential_stiffness = (self.potential_stiffness + _padded(corners.flow,
                                                                       self.potential_stiffness.shape)).tocsr()
        self._forget()

    @property
    def grown_inertia(self):
        """Rows of the equation 'phi' x film dofs: rho M, with corners [rho M, C]^T below each other."""
        if self.corners is None:
            return self.inertia
        import scipy.sparse
        return scipy.sparse.vstack([self.inertia, self.corners.inertia.T], format='csr')

    def add_wall_motion(self, wall) -> None:
        """The film on a vibrating solid: a MovingWall (wall_motion.moving_wall makes it), after add_corners and
        extend_potential, before every term and field. Solutions then carry the amplitudes 'solid' (a) and 'solid_rate'
        (v^)."""
        if (wall.lifted_corners is None) != (self.corners is None):
            raise ValueError(f'{self.name}: the moving wall and the film must both know the helium in inner corners')
        if self._terms or len(self.fields) > 2:
            raise ValueError(f'{self.name}: the motion of the wall comes before damping, further fields and a flow, which must '
                             'know it')
        n_film, count = self.space.n_dofs, wall.count
        expected = {'carried': (n_film + len(self.bulk_parts), count), 'lifted': (n_film, count), 'solid_mass': (count,) * 2,
                    'added_mass': (count,) * 2, 'stiffness': (count,) * 2, 'flowing': (n_film, count),
                    'shapes': (n_film, wall.shapes.shape[1], count)}
        if self.corners is not None:
            expected['lifted_corners'] = (len(self.corners.dof_parts), count)
        for name, shape in expected.items():
            values = getattr(wall, name)
            if values.shape != shape or not np.isfinite(values).all() or (np.iscomplexobj(values) and name != 'stiffness'):
                raise ValueError(f'{self.name}: {name} of the moving wall must be finite{", real" * (name != "stiffness")} '
                                 f'and of shape {shape}, got {values.shape}')
        for values, what in ((wall.mass, 'mass'), (wall.stiffness, 'stiffness')):
            if not count or np.abs(values - values.T).max() > SYMMETRY_TOLERANCE * np.abs(values).max():
                raise ValueError(f'{self.name}: the {what} matrix of the moving wall must be symmetric')
        if not (np.linalg.eigvalsh(wall.mass)[0] > 0.0 and (wall.stiffness.diagonal().real > 0.0).all()):
            raise ValueError(f'{self.name}: the moving wall needs a positive mass and modes of frequency > 0')
        if self.wall is not None:
            raise ValueError(f'{self.name}: the wall moves already; give all modes of the solid at once')
        self.wall = wall
        self._forget()

    def add_field(self, name, capacity, held=None, per_mass=0.0) -> None:
        """A further field with the rate equation capacity dy/dt = 0 (terms by add_rate_term); capacity: invertible
        square sparse matrix (n, n), n free to differ from the film's n_dofs; held (n,) bool: dofs fixed at 0 (None:
        the space's held dofs when the size is n_dofs, else none). per_mass: its terms hold -per_mass x those of the
        mass balance 'eta' (T0 s of a temperature); the solver takes them out."""
        if self.wall_flow is not None:
            raise ValueError(f'{self.name}: over a vibrating solid a flow is not known together with a film '
                             'temperature')
        if name in self.capacities or name in ('bulk', 'solid', 'solid_rate', 'corner'):       # values to_fields adds
            raise ValueError(f'{self.name}: the linear film already has a field {name!r}')
        if capacity.shape[0] != capacity.shape[1]:
            raise ValueError(f'{self.name}: the capacity matrix of {name!r} must be square, got {capacity.shape}')
        if held is None:
            held = self.space.held if capacity.shape[0] == self.space.n_dofs else np.zeros(capacity.shape[0], dtype=bool)
        held = np.asarray(held, dtype=bool)
        if held.shape != (capacity.shape[0],):
            raise ValueError(f'{self.name}: the held mask of {name!r} has shape {held.shape}, its field '
                             f'{capacity.shape[0]} dofs')
        self.capacities[name] = capacity.tocsr()
        self.per_mass[name] = float(per_mass)
        self._held[name] = held
        self._forget()

    def add_rate_term(self, equation, field_name, matrix) -> None:
        """Add matrix @ field to the right-hand side of the rate equation of `equation` (time-domain signs, module
        header); sparse (dofs of equation, dofs of field), real or complex; 'phi' and 'eta' count the film's dofs,
        whether or not filled volumes extend the potential; with corners the equation 'phi' has their rows below, and
        'eta' may have their columns behind."""
        for name in (equation, field_name):
            if name not in self.capacities:
                raise ValueError(f"{self.name}: no field {name!r} in the linear film (it has {', '.join(self.fields)}; "
                                 'add_field first)')
        shape = (self._rows_of(equation), self.capacities[field_name].shape[0])
        if matrix.shape != shape and not (field_name == 'eta' and matrix.shape == (shape[0], self._rows_of('phi'))):
            raise ValueError(f'{self.name}: the term of {field_name!r} in the rate of {equation!r} must have the shape '
                             f'{shape}, got {matrix.shape}')
        self._terms.append((equation, field_name, matrix.tocsr()))
        self._forget()

    def _rows_of(self, equation) -> int:
        """Test functions of a rate equation: those of eta (and a) for 'phi', of phi for 'eta'."""
        more = 0 if self.corners is None or equation != 'phi' else len(self.corners.dof_parts)
        return self.capacities[equation].shape[0] + more

    def add_wall_term(self, equation, field_name, matrix) -> None:
        """add_rate_term with 'solid_rate' as the equation (the force on the modes of the solid) or 'solid_rate' / 'solid' as
        the field (their rates v and amplitudes a; module header): a dense (dofs or k, dofs or k) array. Without filled
        volumes; the equation 'phi' with the rows of corners."""
        if self.wall is None or self.extended:
            raise ValueError(f"{self.name}: {'no wall moves' if self.wall is None else 'terms of a moving wall are not known '}"
                             f"{'' if self.wall is None else 'with the helium in filled volumes'}")
        rows = {**self.capacities, 'solid_rate': None}
        columns = {**rows, 'solid': None}
        if equation not in rows or field_name not in columns or (rows[equation] is not None
                                                                 and columns[field_name] is not None):
            raise ValueError(f'{self.name}: no term of {field_name!r} in the rate of {equation!r} on a moving wall')
        shape = (self.wall.count if rows[equation] is None else self._rows_of(equation),
                 self.wall.count if columns[field_name] is None else columns[field_name].shape[0])
        matrix = np.asarray(matrix)
        if matrix.shape != shape or not np.isfinite(matrix).all():
            raise ValueError(f'{self.name}: the term of {field_name!r} in the rate of {equation!r} must be finite and of the '
                             f'shape {shape}, got {matrix.shape}')
        self._wall_terms.append((equation, field_name, matrix))
        self._forget()

    def add_flow_damping(self, rate) -> None:
        """Friction of the superflow against the wall at the rate Gamma [1/s] (module header "Moving wall"; Q = omega / Gamma
        of a wave on a wall at rest)."""
        self.add_rate_term('phi', 'phi', -rate * self.grown_inertia)
        if self.wall is None:
            return
        carried, stretched = self._carried_potential(), self.wall.stretched
        self.friction = float(rate) + (0.0 if self.friction is None else self.friction[0]), carried
        self.add_wall_term('phi', 'solid_rate', rate * (self.grown_inertia @ carried))
        self.add_wall_term('solid_rate', 'phi', -rate * stretched.T)
        self.add_wall_term('solid_rate', 'solid_rate', rate * (stretched.T @ carried))

    def _carried_potential(self) -> np.ndarray:
        """P (n_dofs, k) with L P = B_f: the potential of the flow nearest to a film that goes along with the wall."""
        from ...solvers.sparse_direct import factorize_host
        space, stiffness = self.space, self.film_flux()
        free = ~space.held
        if not space.azimuthal_order:                     # one constant per part is open: fix it at a dof
            labels = space.component_of_dof
            open_parts = np.setdiff1d(labels, labels[space.held])
            free[[int(np.argmax(labels == part)) for part in open_parts]] = False
        factor = factorize_host(stiffness[free][:, free], real=True)
        return _expanded(np.column_stack([factor.solve_host(column) for column in self.wall.flowing[free].T]), free)

    def add_background_flow(self, velocity, mobile_density=None, corner_speed=None) -> None:
        """Waves on a film that flows at v0 = velocity [m/s] ((m, q, c), components space.gradient_names, or one vector
        (c,)): real, tangent to the surface, rho_s d v0 divergence-free with no flux across the edge. mobile_density:
        d(rho_s h)/dh [kg/m^3] (None: rho_s, a superfluid fraction that does not depend on the thickness; if it does, the
        energy (rho_s h)'' v0^2 / 2 belongs into add_restoring as well); corner_speed: with corners, v0 along them [m/s]
        (e, q)."""
        velocity = np.asarray(velocity)
        if self.wall is not None and (self.extended or len(self.fields) > 2 or self.flow is not None):
            raise ValueError(f'{self.name}: over a vibrating solid the flow is given once and as a whole, without '
                             'filled volumes and a film temperature')
        if self.corners is not None and (self.wall is not None or self.corners.lines.radius is None):
            raise ValueError(f'{self.name}: with helium in inner corners a background flow is known on outlines at '
                             'rest only')
        if (corner_speed is None) != (self.corners is None):
            raise ValueError(f'{self.name}: the background flow and the film must both know the helium in corners')
        if np.iscomplexobj(velocity):
            raise ValueError(f'{self.name}: the background flow must be a real velocity')
        mobile = self.superfluid_density if mobile_density is None else self.space.at_quadrature(mobile_density)
        velocity = np.broadcast_to(velocity, mobile.shape + velocity.shape[-1:])
        flux = mobile[..., None] * velocity
        carried = self.space.advection(flux)
        self.flow = carried if self.flow is None else self.space.combine((1.0, self.flow), (1.0, carried))
        if self.corners is not None:
            import scipy.sparse
            along = self.corners.carried(corner_speed)
            self.corner_flow = along if self.corner_flow is None else self.corner_flow + along
            carried = scipy.sparse.vstack([carried, along], format='csr')
        self.add_rate_term('eta', 'eta', carried.conj().T.tocsr())
        self.add_rate_term('phi', 'phi', -carried)
        if self.wall is not None:
            from .wall_flow import wall_flow
            self.wall_flow = own = wall_flow(self, velocity, flux)
            self.add_wall_term('eta', 'solid', own.stretched.conj().T)
            self.add_wall_term('solid_rate', 'phi', -own.stretched)
            self._wall_rates += [('phi', 'solid', -own.carried), ('solid_rate', 'eta', own.carried.conj().T),
                                 ('solid_rate', 'solid', own.turning)]

    @property
    def grown_flow(self):
        """N, with corners [N, N_c] below each other: rows eta, a."""
        if self.corner_flow is None:
            return self.flow
        import scipy.sparse
        return scipy.sparse.vstack([self.flow, self.corner_flow], format='csr')

    def add_restoring(self, coef) -> None:
        """Add rho dmu/dh [kg/(m^2 s^2)], a coefficient, to the restoring force A (e.g. the gradient of an optical
        potential across the film); may be negative, or complex for a delayed force at one frequency."""
        self.restoring_matrix = self.space.combine((1.0, self.restoring_matrix), (1.0, self.space.mass(coef)))
        self._forget()

    def add_restoring_matrix(self, matrix) -> None:
        """Add a real symmetric matrix on the pattern of the space to A: the second derivative of an energy that lies on
        lines (convex_edges.EdgesAtRest)."""
        self.restoring_matrix = self.space.combine((1.0, self.restoring_matrix), (1.0, matrix))
        self._forget()

    def _forget(self) -> None:
        self.__dict__.pop('system', None)

    # ---- sources (right-hand sides F_e, dof vectors) ----
    def potential_source(self, potential) -> np.ndarray:
        """F_phi of an oscillating potential per mass [m^2/s^2] (coefficient, complex amplitude): -load(rho potential); a
        pressure p [Pa] pushing the film onto the solid is the potential p / rho. With corners their rows follow."""
        load = -self.space.load(self.density * self.space.at_quadrature(potential))
        if self.corners is None:
            return load
        nodal = self.space.nodal_average(potential, ~self.space.free_surface)[self.corners.lines.dofs]
        return np.concatenate([load, -self.corners.inertia[self.corners.lines.dofs] @ nodal])

    def mass_source(self, flux) -> np.ndarray:
        """F_eta of an oscillating mass flux [kg/(m^2 s)] INTO the film (condensation; evaporation < 0)."""
        return self.space.load(flux)

    # ---- the assembled pencil ----
    @cached_property
    def system(self):
        """FilmSystem of the present terms."""
        return FilmSystem(self)

    def static_response(self, source, hold_volume=True, solver=None) -> tuple:
        """(eta (n_dofs,) [m], potential shift (n_components,) [m^2/s^2]) under a constant small source F_phi
        (potential_source): A eta = F_phi + rho M c dmu; hold_volume: dmu keeps int eta = 0 on every film part, else 0 (a
        film at a fixed chemical potential). The omega -> 0 limit of a drive is the held one. Film fields at rest only."""
        from ...solvers.cudss_factor import release_factor
        from ...solvers.sparse_direct import SparseDirectSolver
        if len(self.fields) > 2 or self._terms or self.wall is not None or self.corners is not None:
            raise ValueError(f'{self.name}: the static response is that of a film at rest without further fields and '
                             'corners on a wall at rest')
        space, free = self.space, ~self.space.held
        matrix = self.restoring_matrix[free][:, free]
        real = not np.iscomplexobj(matrix.data)
        solver = SparseDirectSolver(backend='cpu') if solver is None else solver
        factor = solver.factorize_host(matrix, real=real, symmetric=True)
        shift = np.zeros(space.n_components, dtype=np.result_type(np.asarray(source).dtype, matrix.dtype))
        try:
            eta = _expanded(factor.solve_host(np.asarray(source)[free]), free)
            if hold_volume and not space.azimuthal_order:
                weights = self.inertia @ np.ones(space.n_dofs)
                lifted = _expanded(factor.solve_host(weights[free]), free)
                shift = -space.component_sums(weights * eta) / space.component_sums(weights * lifted)
                shift[space.component_of_dof[space.held]] = 0.0      # odd about a held line: no net volume anyway
                eta = eta + shift[space.component_of_dof] * lifted
        finally:
            release_factor(factor)
        return eta, shift


def film_about(space, thickness, law, *, density, superfluid_density, surface_tension, name='superfluid film') -> LinearFilm:
    """LinearFilm about a static thickness: a number [m] or a film field (n_dofs,) (StaticProfile.thickness), with the
    restoring coefficient of law (laws.VanDerWaals); on the free surface of filled volumes the static height
    (>= 0, header), no restoring force whatever the law, and superfluid_density that of the bulk (extend_potential
    follows)."""
    thickness = np.asarray(thickness, dtype=np.float64)
    if thickness.shape == (space.n_dofs,):
        thickness = space.values_at_quadrature(thickness)
    elif thickness.ndim:
        raise ValueError(f'{name}: the static thickness must be a number or {space.n_dofs} dof values, got shape '
                         f'{thickness.shape}')
    mouths = space.free_surface[:, None]
    thickness = np.where(mouths, np.maximum(space.at_quadrature(thickness), 0.0), space.at_quadrature(thickness))
    films = thickness[~space.free_surface]
    if not (films > 0.0).all():
        raise ValueError(f'{name}: the film thickness must be > 0 everywhere')
    restoring = np.where(mouths, 0.0, law.restoring(np.where(mouths, films.min() if films.size else 1.0, thickness)))
    return LinearFilm(space, thickness=thickness, restoring=restoring, density=density,
                      superfluid_density=superfluid_density, surface_tension=surface_tension, name=name)


def _expanded(values, free) -> np.ndarray:
    result = np.zeros(free.shape + values.shape[1:], dtype=values.dtype)
    result[free] = values
    return result


def _padded(matrix, shape):
    """The sparse matrix with zero rows and columns appended up to shape; itself when it has that shape."""
    if matrix.shape == shape:
        return matrix
    import scipy.sparse
    matrix = matrix.tocsr()
    empty = np.full(shape[0] - matrix.shape[0], matrix.indptr[-1], dtype=matrix.indptr.dtype)
    indptr = np.concatenate([matrix.indptr, empty])
    return scipy.sparse.csr_matrix((matrix.data, matrix.indices, indptr), shape=shape)


def _real_if_it_can(matrix):
    """The CSR matrix, real when no entry has an imaginary part (e.g. a flow at order m)."""
    if not np.iscomplexobj(matrix.data) or matrix.data.imag.any():
        return matrix
    import scipy.sparse
    return scipy.sparse.csr_matrix((matrix.data.real.copy(), matrix.indices, matrix.indptr), shape=matrix.shape)


def _largest(matrix) -> float:
    return float(np.abs(matrix.data).max()) if matrix.nnz else 0.0


def _mirrored(blocks, conjugate) -> bool:
    """Whether a table of blocks (None: zero) equals its transpose (conjugate: its adjoint). Each pair of blocks is judged
    against its own size: damping, however weak beside the stiffness, fills a block whose partner is empty or unlike."""
    for row in range(len(blocks)):
        for column in range(row, len(blocks)):
            block, partner = blocks[row][column], blocks[column][row]
            size = max(0.0 if part is None else _largest(part) for part in (block, partner))
            if size == 0.0:
                continue
            if block is None or partner is None:
                return False
            partner = partner.conj().T if conjugate else partner.T
            if _largest(block - partner) > SYMMETRY_TOLERANCE * size:
                return False
    return True


class FilmSystem:
    """Scaled pencil (K, B) of a LinearFilm on its free dofs, x = scale z: K, B CSR (n, n) (K real when it can be);
    symmetric (K = K^T: one-triangle factors), hermitian (real frequencies while K is positive); right_null,
    volume_conserved: bool per film part (module header "Constants"). slices: field -> its unknowns, 'eta' with the
    cross-sections of corners behind the film's dofs, 'phi' and 'eta' without the amplitudes of a moving wall, which
    follow them: solid_slices ('solid_rate', 'solid'); own_size: unknowns before those of added fields."""

    def __init__(self, film):
        import scipy.sparse
        from ...solvers.arpack_shift_invert import pattern_combination
        self.film = film
        names = film.fields
        free = [~film._held[name] for name in names]
        if film.extended:
            free[0] = np.concatenate([free[0], ~film.bulk_held])        # the grown 'phi': film dofs, then interior ones
        elif film.space.free_surface.any():
            raise ValueError(f'{film.name}: the film has the free surface of a filled volume, but no volume below it '
                             'was added (extend_potential)')
        corners = film.corners
        if corners is not None:                                         # the grown 'eta': film dofs, then a
            free[1] = np.concatenate([free[1], ~film.space.held[corners.lines.dofs]])
        restoring = (film.restoring_matrix if corners is None else
                     scipy.sparse.block_diag([film.restoring_matrix, corners.restoring], format='csr'))
        inertia = film.inertia if corners is None else film.grown_inertia.T.tocsr()
        counts = [len(mask) for mask in free]
        self.free = dict(zip(names, free))
        used = np.array([int(mask.sum()) for mask in free])
        moving = 0 if film.wall is None else film.wall.count
        lengths = dict(zip(names, used))
        if moving:                                                             # phi, v, eta, a, added fields
            lengths = {'phi': used[0], 'solid_rate': moving, 'eta': used[1], 'solid': moving, **dict(zip(names[2:], used[2:]))}
        stops = np.cumsum(list(lengths.values()))
        slices = {name: slice(int(stop - lengths[name]), int(stop)) for name, stop in zip(lengths, stops)}
        self.size, self.own_size = int(stops[-1]), slices['solid' if moving else 'eta'].stop
        self.slices = {name: slices[name] for name in names}
        self.solid_slices = {name: slices[name] for name in ('solid_rate', 'solid')} if moving else {}
        if not (used[0] > 0 and used[1] > 0):
            raise ValueError(f'{film.name}: no free dof is left on the film')

        # row k of the block system: equation 'eta' first, then 'phi', then the added fields; its test functions are
        # those of the field in column k
        equations = ('eta', 'phi') + names[2:]
        blocks = {(row, column): [] for row in range(len(names)) for column in range(len(names))}
        for equation, column_name, matrix in [('eta', 'phi', film.potential_stiffness),
                                              ('phi', 'eta', -restoring)] + film._terms:
            row, column = equations.index(equation), names.index(column_name)
            factor = _ROW_FACTORS.get(equation, -1j) * (1j if column_name == 'phi' else 1.0)
            factor = factor.real if complex(factor).imag == 0.0 else factor
            matrix = _padded(matrix, (counts[row], counts[column]))
            blocks[row, column].append((factor, matrix[free[row]][:, free[column]]))
        stiffness = [[None] * len(names) for _ in names]
        capacity = [[None] * len(names) for _ in names]
        for (row, column), terms in blocks.items():
            if terms:
                stiffness[row][column] = pattern_combination([matrix for _, matrix in terms],
                                                             [factor for factor, _ in terms])
            elif row == column:                                    # an added field without a term of its own
                stiffness[row][column] = scipy.sparse.csr_matrix((int(free[row].sum()),) * 2)
        capacity[0][1] = _padded(inertia, (counts[0], counts[1]))[free[0]][:, free[1]]
        capacity[1][0] = _padded(film.grown_inertia, (counts[1], counts[0]))[free[1]][:, free[0]]
        for k in range(2, len(names)):
            capacity[k][k] = film.capacities[names[k]][free[k]][:, free[k]]

        if film.extended and not (stiffness[0][0].diagonal() > 0.0).all():
            raise ValueError(f'{film.name}: a point of the free surface has no filled volume below it')
        own = int((~film._held['eta']).sum())                           # of the film in 'eta'
        flux, level = (float(np.abs(part).mean()) for part in (stiffness[0][0].diagonal(),
                                                               stiffness[1][1].diagonal()[:own]))
        rate = math.sqrt(flux * level) / float(film.inertia.diagonal().mean())       # the mesh's own frequency scale
        sizes = np.array([flux, level] + [rate * float(np.abs(capacity[k][k].diagonal()).mean())
                                              for k in range(2, len(names))])
        if not (np.isfinite(sizes).all() and (sizes > 0.0).all()):
            raise ValueError(f'{film.name}: a capacity or stiffness matrix of the linear film has no diagonal')
        scales = sizes ** -0.5
        for row in range(len(names)):
            for column in range(len(names)):
                for table in (stiffness, capacity):
                    if table[row][column] is not None:
                        table[row][column] = table[row][column] * (scales[row] * scales[column])
        scale = [np.full(size, number) for size, number in zip(used, scales)]
        if corners is not None and used[1] > own:                       # a [m^2] against eta [m]: a scale of its own
            ratio = float(np.abs(stiffness[1][1].diagonal()[own:]).mean()) ** -0.5
            factors = np.concatenate([np.ones(own), np.full(used[1] - own, ratio)])
            scale[1], turn = scale[1] * factors, scipy.sparse.diags(factors)
            for table in (stiffness, capacity):
                for k in range(len(names)):
                    if table[1][k] is not None:
                        table[1][k] = (turn @ table[1][k]).tocsr()
                    if table[k][1] is not None:
                        table[k][1] = (table[k][1] @ turn).tocsr()
        if moving:
            stiffness, capacity, scale = self._with_wall(stiffness, capacity, scale, free)
        self.scale = np.concatenate(scale)
        self.stiffness = scipy.sparse.bmat(stiffness, format='csr')
        self.capacity = scipy.sparse.bmat(capacity, format='csr')
        self.symmetric = _mirrored(stiffness, False) and _mirrored(capacity, False)
        self.hermitian = _mirrored(stiffness, True) and _mirrored(capacity, True)
        self._row_scale, self._combined = self.scale, None
        if len(names) > 2 and not (self.symmetric or self.hermitian):
            self._combine_rows()
            rows = self._pivot_rows(rate / used[1])
            for matrix in (self.stiffness, self.capacity):
                matrix.data *= np.repeat(rows, np.diff(matrix.indptr))
            self._row_scale = rows * self.scale
        self.stiffness, self.capacity = (_real_if_it_can(matrix) for matrix in (self.stiffness, self.capacity))
        self.stiffness.sort_indices()
        self.capacity.sort_indices()
        self.real = not (np.iscomplexobj(self.stiffness.data) or np.iscomplexobj(self.capacity.data))
        self._constants(scipy.sparse)

    def _combine_rows(self) -> None:
        """Add per_mass x the mass balance (the rows 'phi') to the rows of the added fields (module header)."""
        import scipy.sparse
        from ...solvers.arpack_shift_invert import pattern_combination
        rows, columns, shares = [], [], []
        for name, share in self.film.per_mass.items():
            if share:                                                         # as many dofs as the film
                free, flow = self.free[name], self.free['phi'][:len(self.free[name])]
                rows.append(self.slices[name].start + (np.cumsum(free) - 1)[free & flow])
                columns.append(self.slices['phi'].start + (np.cumsum(flow) - 1)[free & flow])
                shares.append(share * self.scale[rows[-1]] / self.scale[columns[-1]])
        if not rows:
            return
        self._combined = scipy.sparse.csr_matrix(
            (np.concatenate(shares), (np.concatenate(rows), np.concatenate(columns))), shape=(self.size,) * 2)
        for name in ('stiffness', 'capacity'):
            parts = getattr(self, name), self._combined @ getattr(self, name)
            total, size = pattern_combination(parts, (1.0, 1.0)), pattern_combination([abs(part) for part in parts],
                                                                                      (1.0, 1.0))
            total.data[np.abs(total.data) <= _CANCELLED * size.data] = 0.0       # stays stored: the order stays good
            setattr(self, name, total)

    def _pivot_rows(self, slowest) -> np.ndarray:
        """(n,) factors of the equations: one for those of all added fields (module header) that serves from the
        frequency `slowest` [rad/s] on, 1 for the others."""
        rows, stiffness = np.ones(self.size), abs(self.stiffness)
        own, largest = stiffness.diagonal() + slowest * abs(self.capacity).diagonal(), 0.0
        for name in self.film.fields[2:]:
            for beside in (self.slices['phi'], self.slices['eta']):
                column = stiffness[beside][:, self.slices[name]].max(axis=0).toarray().ravel()
                largest = max(largest, float((column / own[self.slices[name]]).max()))
        for name in self.film.fields[2:]:
            rows[self.slices[name]] = largest if largest > 0.0 else 1.0
        return rows

    def _with_wall(self, stiffness, capacity, scale, free) -> tuple:
        """The scaled tables with the modes of the solid in them (module header "Moving wall"; order phi, v, eta, a, added
        fields; rows: equations 'eta', a_t = v, 'phi', 'solid_rate', added) -> (K, B, scale per block)."""
        import scipy.sparse
        film, wall = self.film, self.film.wall
        scale = [scale[0], wall.mass.diagonal() ** -0.5, scale[1], np.abs(wall.stiffness.diagonal()) ** -0.5, *scale[2:]]
        added = film.fields[2:]
        columns = {name: k for k, name in enumerate(('phi', 'solid_rate', 'eta', 'solid') + added)}
        rows = {name: k for k, name in enumerate(('eta', None, 'phi', 'solid_rate') + added)}
        own = {columns[name]: self.free[name] for name in film.fields}           # free masks of the film's blocks
        tables = []
        for table in (stiffness, capacity):
            grown = [[None] * len(columns) for _ in columns]
            for row, entries in enumerate(table):
                for column, block in enumerate(entries):
                    grown[row + min(row, 1) + (row > 1)][column + min(column, 1) + (column > 1)] = block
            tables.append(grown)
        lifted = wall.lifted if film.corners is None else np.concatenate([wall.lifted, wall.lifted_corners])
        dense = {(1, 1): wall.mass, (2, 3): lifted, (3, 2): lifted.T, (3, 3): wall.stiffness}
        for equation, name, matrix in film._wall_terms:
            place = rows[equation], columns[name]
            factor = _ROW_FACTORS.get(equation, -1j) * (1j if name in ('phi', 'solid_rate') else 1.0)
            factor = factor.real if complex(factor).imag == 0.0 else factor
            dense[place] = dense.get(place, 0.0) + factor * matrix
        carried = {(0, 3): wall.carried, (3, 0): wall.carried.T, (1, 3): wall.mass, (3, 1): wall.mass}
        for equation, name, matrix in film._wall_rates:                          # r_e j c_f = -j
            carried[rows[equation], columns[name]] = -1j * matrix
        for grown, entries in zip(tables, (dense, carried)):
            for (row, column), matrix in entries.items():
                if row in own:
                    matrix = matrix[own[row]]
                if column in own:
                    matrix = matrix[:, own[column]]
                block = scipy.sparse.csr_matrix(matrix * scale[row][:, None] * scale[column])
                present = grown[row][column]
                grown[row][column] = block if present is None else (present + block).tocsr()
        return *tables, scale

    def _constants(self, sparse) -> None:
        """Null vectors of constant potential: their dofs, weights and flags per film part."""
        space = self.film.space
        phi, eta = self.slices['phi'], self.slices['eta']
        labels = space.component_of_dof
        if self.film.extended:
            labels = np.concatenate([labels, self.film.bulk_parts])
        parts = labels[self.free['phi']]
        behind = [] if self.film.corners is None else [self.film.corners.dof_parts]
        self.phi_parts = parts
        self.eta_parts = np.concatenate([space.component_of_dof, *behind])[self.free['eta']]
        count = len(parts)
        constants = sparse.csr_matrix((np.ones(count), (np.arange(phi.start, phi.stop), parts)),
                                      shape=(self.size, space.n_components))
        whole = np.full(space.n_components, space.azimuthal_order == 0)
        whole[labels[~self.free['phi']]] = False       # a held potential fixes the constant

        def vanishes(matrix):
            excess = abs(matrix @ constants) - NULL_TOLERANCE * (abs(matrix) @ constants)
            return excess.tocsc().max(axis=0).toarray().ravel() <= 0.0

        self.right_null = whole & vanishes(self.stiffness)
        self.volume_conserved = self.right_null & vanishes(self.stiffness.T.tocsr())
        # c^T rho M per dof (up to one scale): the weights of the means of phi^ and eta; c^T B (parts, k) those of a
        self.phi_weights = np.asarray(self.capacity[eta][:, phi].sum(axis=0)).ravel().real
        self.eta_weights = np.asarray(self.capacity[phi][:, eta].sum(axis=0)).ravel().real
        self.solid_weights = ((constants.T @ self.capacity[:, self.solid_slices['solid']]).toarray().real
                              if self.solid_slices else None)
        # parts whose level nothing restores (A 1 = 0: only a free surface without gravity): K is singular at omega = 0
        force = self.film.restoring_matrix
        level = np.abs(force.sum(axis=1)) > NULL_TOLERANCE * abs(force).sum(axis=1)
        self.unrestored = self.right_null & (space.component_sums(np.asarray(level, dtype=np.float64).ravel()) == 0.0)

    # ---- conversions ----
    def to_fields(self, vector) -> dict:
        """Dof arrays per field of a scaled solution z (n,): x = scale z, 0 on held dofs; 'phi' at the film's dofs,
        'bulk' (only with filled volumes) at the interior dofs of extend_potential, 'corner' (k,) with corners, 'solid'
        and 'solid_rate' (k,) with a moving wall."""
        solution = self.scale * vector
        values = {name: _expanded(solution[part], self.free[name]) for name, part in self.slices.items()}
        values.update((name, solution[part]) for name, part in self.solid_slices.items())
        if self.film.extended:
            count = self.film.space.n_dofs
            values['phi'], values['bulk'] = values['phi'][:count], values['phi'][count:]
        if self.film.corners is not None:
            count = self.film.space.n_dofs
            values['eta'], values['corner'] = values['eta'][:count], values['eta'][count:]
        return values

    def right_hand_side(self, sources) -> np.ndarray:
        """Scaled complex (n,) right-hand side of (K - omega B) z of time-domain sources {equation: (dofs,)};
        'solid_rate': (k,) forces on the modes of a moving wall."""
        equations = dict(zip(('eta', 'phi') + self.film.fields[2:], self.film.fields))    # equation -> its row's field
        result = np.zeros(self.size, dtype=np.complex128)
        for equation, values in sources.items():
            if equation == 'solid_rate' and self.solid_slices:             # its row stands where the field 'solid' does
                result[self.solid_slices['solid']] = values
                continue
            if equation not in equations:
                raise ValueError(f"{self.film.name}: no equation {equation!r} to drive (there are "
                                 f"{', '.join(equations)})")
            row = equations[equation]
            values = np.asarray(values)
            expected = (self.film._rows_of(equation),)
            if values.shape != expected:
                raise ValueError(f'{self.film.name}: the source of {equation!r} has shape {values.shape}, expected '
                                 f'{expected}')
            if row == 'phi' and self.film.extended:                     # nothing drives the interior of a volume
                values = np.concatenate([values, np.zeros(len(self.film.bulk_held), dtype=values.dtype)])
            result[self.slices[row]] = -_ROW_FACTORS.get(equation, -1j) * values[self.free[row]]
        if self._combined is not None:         # result: the rows as they are assembled, scaled as x
            result = result + self._combined @ (self.scale * result) / self.scale
        return self._row_scale * result


# ---- driven response ----
@dataclass(frozen=True, eq=False)
class FilmResponse:
    """Peak phasors (exp(+j omega t)) of a driven film: eta [m], velocity_potential = j phi_amplitude [m^2/s] (n_dofs,);
    extra: the added fields, 'bulk' (phi^ at the interior dofs of filled volumes), 'corner' (change of the cross-section
    of the helium in inner corners [m^2])."""
    omega: float
    eta: np.ndarray
    phi_amplitude: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def velocity_potential(self) -> np.ndarray:
        return 1j * self.phi_amplitude


class DrivenFilm:
    """Driven solves of a LinearFilm, one factorisation per frequency (kept for further sources at that frequency, its
    analysis reused for the next); solver: a SparseDirectSolver (None: a host one). shaken: numbers of the modes of a
    moving wall whose amplitude is given, not solved for. release() frees the factor."""

    def __init__(self, film, solver=None, shaken=()):
        from ...solvers.sparse_direct import SparseDirectSolver
        self.film, self.system = film, film.system
        self.solver = SparseDirectSolver(backend='cpu') if solver is None else solver
        self._factor, self._omega = None, None
        self._given = np.asarray(shaken, dtype=np.int64)
        self._shaken = np.concatenate([self.system.solid_slices[name].start + self._given
                                       for name in ('solid_rate', 'solid')]) if len(self._given) else None
        self._columns = None                   # of the unknowns that are given

    def solve(self, omega, sources, amplitudes=None) -> FilmResponse:
        """FilmResponse at omega [rad/s] > 0 to sources {equation: complex (dofs,)} (LinearFilm.potential_source for
        'phi', mass_source for 'eta', forces on the modes of a moving wall for 'solid_rate'); amplitudes: those of the
        shaken modes [their unit]."""
        omega = float(omega)
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f'{self.film.name}: the drive frequency must be > 0, got {omega / (2.0 * math.pi)!r} Hz (a '
                             'constant force: LinearFilm.static_response or the static thickness)')
        if self.film.system is not self.system:
            raise ValueError(f'{self.film.name}: terms were added to the linear film after this DrivenFilm was made')
        if omega != self._omega:
            self._factorize(omega)
        rhs = self.system.right_hand_side(sources)
        if self._shaken is None:
            solution = self._factor.solve_host(rhs)
        else:
            given = np.asarray(amplitudes, dtype=np.complex128)
            solution = np.zeros(self.system.size, dtype=np.complex128)
            solution[self._shaken] = np.concatenate([omega * given, given]) / self.system.scale[self._shaken]
            free = self._free_unknowns()
            solution[free] = self._factor.solve_host(rhs[free] - self._columns @ solution[self._shaken])
        values = self.system.to_fields(solution)
        if not np.isfinite(values['eta']).all():
            raise ValueError(self._singular(omega))
        return FilmResponse(omega=omega, eta=values.pop('eta'), phi_amplitude=values.pop('phi'), extra=values)

    def _factorize(self, omega) -> None:
        from ...solvers.arpack_shift_invert import pattern_combination
        self._omega = None
        matrix = pattern_combination((self.system.stiffness, self.system.capacity), (1.0, -omega))
        if self._shaken is not None:
            matrix = matrix[self._free_unknowns()]
            self._columns, matrix = matrix[:, self._shaken], matrix[:, self._free_unknowns()].tocsr()
        try:
            self._factor = self.solver.factorize_host(matrix, real=self.system.real, symmetric=self.system.symmetric,
                                                      previous=self._factor)
        except RuntimeError as error:
            self.release()
            raise ValueError(f'{self._singular(omega)} ({error})') from error
        self._omega = omega

    def _free_unknowns(self) -> np.ndarray:
        return np.setdiff1d(np.arange(self.system.size), self._shaken)

    def _singular(self, omega) -> str:
        return (f'{self.film.name}: the film cannot be driven at {omega / (2.0 * math.pi):.6g} Hz, a resonance without '
                'damping lies there: add damping or move the frequency')

    def release(self) -> None:
        from ...solvers.cudss_factor import release_factor
        release_factor(self._factor)
        self._factor, self._omega = None, None
