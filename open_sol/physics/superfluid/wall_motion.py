"""WallMotion: the vibrations of the solid that carries a superfluid film, as terms of the film's linear system (the
moving wall of linear.LinearFilm.add_wall_motion), from the modes a mechanics solver found. Host numpy, scipy inside
functions."""
# u = sum_j a_j(t) U_j(x), U_j modes of the bare solid with int rho_s U_i . U_j dV = delta_ij (a in m sqrt(kg)), eigenvalues
# W_j^2. n out of the solid, w = n . u, u_t tangent. eta: thickness change along n measured from the moving wall. phi:
# potential of the superfluid velocity in space, taken at the free surface; the normal fluid moves with the wall.
#
# Mass per area of the wall (h = d + eta; the flux is the one relative to the wall, which stretches by div_s u_t):
#   rho eta_t + rho d div_s u_t = -div[ rho_s d (grad phi - u_t) - (1/2) rho d^2 beta_t ],   div_s u = tr(P grad u)
#   beta = (grad_s u)^T . n: the tilt of the wall, grad_s w on a flat one, 0 for a body that moves as a whole along a line.
# The last term: the velocity in the film is grad phi - (d - z) grad w_t of the superfluid (phi is that of the surface z = d)
# and u_t - z grad w_t of the normal fluid (the wall turns), rho_s d^2 / 2 + rho_n d^2 / 2 = rho d^2 / 2.
# Force at the free surface, which the wall displaces by w: rho phi_t = -(rho f eta - sigma lap eta) - [rho g u_up + terms of
# the bent surface]. Weak forms (test functions psi, chi; gradients element by element: a jump of w at an edge carries
# nothing, as eta is continuous there), S = grad_s n the curvature of the wall, H = trace S:
#   B_j(psi) = int [ rho d psi div_s U_j + rho_s d grad psi . U_j + (1/2) rho d^2 grad psi . beta_j ] dA
#   C_j(chi) = int [ sigma (grad chi . beta_j - chi S : grad_s U_j) + rho g chi e_up . U_j ] dA
#   (B_f, the part that is superflow relative to the normal fluid: int rho_s d grad psi . U_j dA; linear.py, thermal.py)
#   Ma_ij    = delta_ij + int [ rho d w_i w_j + (rho - rho_s) d U_t,i . U_t,j ] dA,       Ka = diag(W_j^2).
# C: the area of the displaced surface to second order, (sigma / 2)(|grad(w + eta)|^2 - tr(S^2)(w + eta)^2) for a motion
# along n; the form above also holds for one along the wall, and is 0 where the solid moves as a whole.
# Checks: u = V const gives phi = V . x, eta = 0 and the mass of all helium; psi = 1 the volume: int rho (eta + d div_s u) dA
# is conserved. Left out: (1/2) a^T a terms of sigma, gravity and film pressure on the solid (against W^2), d / R, the change of
# the van der Waals force by bending, sound in the gas.
#
# Filled volumes. The potential Phi in the volume of helium takes B_j(psi) = closed integral of rho psi N . U_j over walls and
# mouths, N out of the liquid; its inertia is in the stiffness V of volume.py, nothing joins Ma. On a mouth U is the smooth
# continuation (harmonic) from the rim, eta the height over the moved plane: another continuation by dw changes eta by -dw
# and nothing else, exact without the thin layer d of helium above the mouth (linear.py), of order d / (depth) with it.
# The layer has the film formulas. The normal fluid in a volume is not described: rho_s / rho of the bulk near 1.
#
# Outline of order m. The solid's mode is u_r = U_r cos(m phi), u_z = U_z cos(m phi), u_phi = U_phi sin(m phi); the film's
# waves ~ exp(-j m phi), so the solid turns with them: amplitudes (U_r, U_z, j U_phi), the sum of the mode and of its
# partner turned by a quarter wave, with twice its modal mass. All terms are real:
#   div_s U = t . dU/ds + (U_r + m U_phi) / r,   grad psi* . U = psi_s U_s - m psi U_phi / r,
#   grad psi* . beta = psi_s n . dU/ds + (m / r^2) psi [n_r (m U_r + U_phi) + m n_z U_z],
#   S : grad_s U = S_ss t . dU/ds + S_phiphi (U_r + m U_phi) / r.
#
# Helium in inner corners adds its share to B, B_f, Ma and rows of its own to C (corners.py "Vibrating solid").
#
# The helium is incompressible: with l the thickness or the size of a volume its error is (omega l / c1)^2 (compression).
import math
from dataclasses import dataclass

import numpy as np

from .linear import MovingWall
from .space import on_wall

REAL_SHAPE = 1e-3              # largest imaginary part of a damped mode's shape (against its real part) taken as real
ORTHOGONAL = 2.0 * REAL_SHAPE  # largest overlap of two modes of different frequency
_SAME_FREQUENCY = 1e-6         # relative difference of W^2 below which two modes may overlap (degenerate pairs)
SOLID_SHARE = 0.01             # energy of the solid / total above which a mode is one of the solid too
WARN_COMPRESSION = 0.3         # omega l / c1 of its helium (header) above which a warning follows
MIRROR_TOLERANCE = 1e-4        # motion across a mirror plane against the largest one: more is no even mode


@dataclass(frozen=True, eq=False)
class SolidModes:
    """k modes U_j of a bare solid (module header), at the mesh entities (node, or number of nodes + edge) it touches."""
    label: str
    numbers: np.ndarray        # (k,) resonance numbers of the solid
    squares: np.ndarray        # (k,) W^2 [1/s^2], complex with damping
    largest: np.ndarray        # (k,) largest |U_j| [1 / sqrt(kg)]: a_j x it = amplitude of the solid's own (peak 1 m) shape
    overlap: np.ndarray        # (k, k) int rho_s U_i . U_j dV, 1 but for degenerate pairs
    entities: np.ndarray       # (n,) ascending
    shapes: np.ndarray         # (n, components, k), real; outline: (U_r, U_z, U_phi)
    order: int                 # element order of the solid
    elements: np.ndarray = None   # (n_elements,) bool, mesh elements of the solid (None: unknown, not checked)
    stiffness: np.ndarray = None  # (k, k) of motions that are no modes (driven_wall.py); None: overlap x squares

    @property
    def frequencies(self) -> np.ndarray:
        """(k,) [Hz], real part."""
        return np.sqrt(self.squares.astype(np.complex128)).real / (2.0 * math.pi)

    def largest_displacement(self, amplitudes) -> float:
        """Largest |u| [m] anywhere in the solid at amplitudes a."""
        return float(np.linalg.norm(self.shapes @ amplitudes, axis=1).max())

    def at_entities(self, mesh, entities) -> tuple:
        """((n, components, k) displacement at mesh entities, (n,) bool: they belong to the solid); 0 off it. A linear
        solid has its edges move as the mean of their ends."""
        entities = np.asarray(entities, dtype=np.int64)
        values, found = self._read(entities)
        middles = np.flatnonzero(entities >= mesh.n_points)
        if self.order == 1 and middles.size:
            first, second = (self._read(ends) for ends in mesh.edges[entities[middles] - mesh.n_points].astype(np.int64).T)
            found[middles] = first[1] & second[1]
            values[middles] = np.where(found[middles, None, None], 0.5 * (first[0] + second[0]), 0.0)
        return values, found

    def _read(self, entities) -> tuple:
        places = np.minimum(np.searchsorted(self.entities, entities), len(self.entities) - 1)
        found = self.entities[places] == entities
        return np.where(found[:, None, None], self.shapes[places], 0.0), found


def solid_modes(solver, label) -> SolidModes:
    """The modes of the last eigen solve of a solid_mechanics (axisymmetric) or solid_mechanics_3d solver on an element
    mesh (label: the name of that physics); ValueError without one, and for modes that no real standing vibration
    describes."""
    if getattr(solver, 'eigen_solve', None) is None or not solver.eigen_solve.resonances:
        raise ValueError(f"superfluid film: the solid '{label}' has no vibration modes: they are solved in an "
                         'eigenfrequency study that solves the solid too')
    if getattr(solver, 'pml_faces', None) or getattr(solver.system, 'pml', None) is not None:
        raise ValueError(f"superfluid film: the solid '{label}' has absorbing layers (PML): its modes have no finite mass")
    data = solver.modal_overlap_data()
    dofs, components, mass = data['dofs'], data['components'], data['mass'].tocsr()
    if dofs.copy_origin is not None:
        raise ValueError(f"superfluid film: the solid '{label}' has interfaces that open: its motion has two values there")
    order = int(data.get('azimuthal_order') or 0)
    resonances = solver.eigen_solve.resonances
    shapes = np.empty((dofs.n_dofs, max(components, 3), len(resonances)))
    squares, largest = np.empty(len(resonances), dtype=np.complex128), np.empty(len(resonances))
    products = np.empty((dofs.n_dofs * components, len(resonances)))
    for k, resonance in enumerate(resonances):
        shape = _real_shape(np.asarray(resonance.displacement).reshape(-1), f"mode {k + 1} of the solid '{label}'")
        # the wave that travels around an axis is two standing ones (module header)
        scale = (float(shape @ (mass @ shape)) * (2.0 if order else 1.0)) ** -0.5
        products[:, k] = scale * shape
        shape = products[:, k].reshape(-1, components)
        shapes[:, components:, k], shapes[:, :components, k] = 0.0, shape
        largest[k] = float(np.linalg.norm(shape, axis=1).max())
        squares[k] = (resonance.omega + 2j * math.pi * resonance.frequency_imag) ** 2
    overlap = _overlap(products.T @ (mass @ products) * (2.0 if order else 1.0), squares, label)
    solid = np.asarray(data['solid'], dtype=bool)
    used, entities = solid_dofs(dofs, solid)
    return SolidModes(label, np.arange(1, len(resonances) + 1), squares if squares.imag.any() else squares.real, largest,
                      overlap, entities, shapes[used], dofs.order, solid)


def solid_dofs(dofs, solid) -> tuple:
    """(dofs of the elements `solid` (n_elements,) bool, their mesh entities), both ascending (a map without copies)."""
    if hasattr(dofs, 'elements'):                          # a map of triangles may cover a part of the mesh
        solid = solid[dofs.elements]
    used = np.unique(dofs.element_dofs[solid])
    return used, np.asarray(dofs.entity_ids())[used]


def _real_shape(shape, what) -> np.ndarray:
    """The shape turned to its most real phase, real part, the sign that of its largest entry (as a solid with loss factors
    states its own shapes: peak_amplitudes, light); ValueError when more than REAL_SHAPE is left."""
    if not np.iscomplexobj(shape):
        return shape
    turned = shape * np.exp(-0.5j * np.angle((shape ** 2).sum()))
    left = float(np.linalg.norm(turned.imag) / np.linalg.norm(turned.real))
    if left > REAL_SHAPE:
        raise ValueError(f'superfluid film: {what} is no standing vibration (its phase varies over the solid, {left:.2g} of '
                         'it): too much or too uneven damping. Give the materials smaller or equal loss factors')
    return turned.real * math.copysign(1.0, turned.real[int(np.argmax(np.abs(shape)))])


def _overlap(overlap, squares, label) -> np.ndarray:
    """The modal mass matrix: symmetric, off its diagonal only what degenerate modes share."""
    apart = np.abs(squares[:, None] - squares) > _SAME_FREQUENCY * np.abs(squares)
    worst = float(np.abs(np.where(apart, overlap, 0.0)).max())
    if worst > ORTHOGONAL:
        raise ValueError(f"superfluid film: modes of the solid '{label}' are not orthogonal ({worst:.2g}): they do not "
                         'belong to one set of undamped vibrations')
    overlap = np.where(apart, 0.0, overlap)
    return 0.5 * (overlap + overlap.T)


# ---- the motion of the wall ----
class WallMotion:
    """SolidModes at the dofs of a film space (its solid on the same mesh) and of a volume.BulkPotential. shapes (n_dofs,
    components, k): on mouths continued from the rim; moving (n_dofs,) bool: dofs on the solid. mirror_axes: axes across a
    mirror plane of the model, where only even motion is allowed."""

    def __init__(self, space, modes, bulk=None, mirror_axes=()):
        self.space, self.modes, self.bulk = space, modes, bulk
        shapes, self.moving = modes.at_entities(space.mesh, space.dof_entities)
        if not self.moving[space.film_dofs].any():
            raise ValueError(f"superfluid film: no film lies on the solid '{modes.label}': coat an object it contains")
        if bulk is not None and modes.elements is not None and modes.elements[bulk.elements].any():
            raise ValueError(f"superfluid film: a filled volume lies inside the solid '{modes.label}': the helium there would "
                             'move twice. Leave its region without a material, or take it out of the solid')
        self._check_mirrors(shapes, mirror_axes)
        self.shapes = continued(space, shapes, self.moving, mirror_axes)
        self.bulk_shapes = None
        if bulk is not None:
            closed = bulk.boundary_space(space)
            values, found = modes.at_entities(space.mesh, closed.dof_entities)
            places = np.minimum(np.searchsorted(space.dof_entities, closed.dof_entities), space.n_dofs - 1)
            mouth = (space.dof_entities[places] == closed.dof_entities) & ~found
            values[mouth] = self.shapes[places[mouth]]
            self.bulk_shapes = closed, values

    def _check_mirrors(self, shapes, axes) -> None:
        for axis in sorted(set(axes)):
            across = np.abs(shapes[_on_sides(self.space, axis), axis]).max(axis=0, initial=0.0)
            wrong = across > MIRROR_TOLERANCE * self.modes.largest
            if wrong.any():
                raise ValueError(f"superfluid film: mode {self.modes.numbers[np.argmax(wrong)]} of the solid "
                                 f"'{self.modes.label}' moves across the mirror plane normal to {'xyz'[axis]}: the film "
                                 'knows only waves that are even about it. Give the solid the symmetric condition there')

    def wall(self, film, gravity=None) -> MovingWall:
        """MovingWall of a LinearFilm on the space; gravity [m/s^2]: (components,) vector against the weight, None: 0."""
        stiffness = self.modes.stiffness
        if stiffness is None:
            stiffness = 0.5 * (self.modes.overlap * self.modes.squares + (self.modes.overlap * self.modes.squares).T)
        return moving_wall(film, self.shapes, self.modes.overlap, stiffness, gravity=gravity,
                           bulk=None if self.bulk is None else (self.bulk, *self.bulk_shapes))

    def strongest(self, mode) -> int:
        """Column of the bare mode with the most energy in a modes.FilmMode."""
        share = (np.abs(mode.extra['solid_rate']) ** 2 + np.abs(self.modes.squares) * np.abs(mode.extra['solid']) ** 2)
        return int(np.argmax(share))

    def peak_amplitudes(self, mode) -> np.ndarray:
        """(k,) amplitudes [m] of the solid's own shapes (peak 1 m, their sign) in a FilmMode."""
        return mode.extra['solid'] * self.modes.largest

    def largest_displacement(self, mode) -> float:
        """Largest |u| [m] anywhere in the solid in a FilmMode, also away from the film."""
        return self.modes.largest_displacement(mode.extra['solid'])

    def normal_displacement(self, mode) -> np.ndarray:
        """(m, q) displacement w [m] of the wall along its normal in a FilmMode."""
        moved = self.shapes @ mode.extra['solid']
        return sum(self.space.values_at_quadrature(moved[:, c]) * self.space.normals[..., c]
                   for c in range(self.space.normals.shape[-1]))


def _on_sides(space, axis) -> np.ndarray:
    """(n_dofs,) bool: dofs on the two outer sides of the mesh across an axis."""
    low, high = space.mesh.points[:, axis].min(), space.mesh.points[:, axis].max()
    places = space.dof_points[:, axis]
    return np.minimum(np.abs(places - low), np.abs(places - high)) <= 1e-9 * (high - low)


def continued(space, shapes, moving, mirror_axes=()) -> np.ndarray:
    """shapes with the dofs inside mouths replaced by the harmonic continuation from the rim (module header), without motion
    across mirror planes. A rim that lies on a solid at rest stays at rest."""
    inside = ~space.film_dofs & ~moving
    if not inside.any():
        return shapes
    from ...solvers.sparse_direct import factorize_host
    shapes, mask = shapes.copy(), space.free_surface.astype(np.float64)
    mouth = np.zeros(space.n_dofs, dtype=bool)
    mouth[space.element_dofs[space.free_surface]] = True
    stiffness = space.stiffness(mask)
    if space.kind == 'surface':
        parts = [(c, None, 0) for c in range(3)]
    else:                                                  # the Cartesian components of the motion have orders m, m +- 1
        m = space.azimuthal_order
        rate = space.mass(mask[:, None] / space.radius ** 2)
        parts = [((0, 2), 1.0, m + 1), ((0, 2), -1.0, abs(m - 1)), (1, None, m)]
        on_axis = space.dof_points[:, 0] - (space.points[0, 0, 0] - space.radius[0, 0]) <= 1e-9 * space.radius.max()
    solved = []
    for component, sign, order in parts:
        values = shapes[:, component] if sign is None else shapes[:, 0] + sign * shapes[:, 2]
        free, matrix = inside.copy(), stiffness
        values = np.where(inside[:, None], 0.0, values)
        if space.kind == 'outline':
            matrix = space.combine((1.0, stiffness), (float(order ** 2 - space.azimuthal_order ** 2), rate))
            if order:
                free &= ~on_axis
        elif component in mirror_axes:
            free &= ~_on_sides(space, component)
        if free.any():
            fixed = matrix[free][:, mouth & ~free]
            factor = factorize_host(matrix[free][:, free], real=True)
            values[free] = factor.solve_host_block(-(fixed @ values[mouth & ~free]))
        solved.append(values)
    if space.kind == 'surface':
        shapes[inside] = np.stack(solved, axis=1)[inside]
    else:
        shapes[inside, 0], shapes[inside, 2] = (0.5 * (solved[0] + sign * solved[1])[inside] for sign in (1.0, -1.0))
        shapes[inside, 1] = solved[2][inside]
    return shapes


def _outline_terms(space, shape) -> tuple:
    """(div_s U, U_s, beta_s, w, S : grad_s U, squares of U_t, phi part of grad psi* . U and of grad psi* . beta per psi)
    of one shape (n_dofs, 3) on an outline, (m, q) each; vectors as (m, q, 2) with phi component 0 (module header)."""
    m, radius = space.azimuthal_order, space.radius
    normal_r, normal_z = space.normals[..., 0], space.normals[..., 1]
    tangent_r, tangent_z = -normal_z, normal_r                                     # n = (t_z, -t_r)
    u_r, u_z, u_phi = (space.values_at_quadrature(shape[:, c]) for c in range(3))
    slope_r, slope_z = (space.gradients_at_quadrature(shape[:, c])[..., 0].real for c in range(2))
    along, hoop = tangent_r * slope_r + tangent_z * slope_z, (u_r + m * u_phi) / radius
    tangential = tangent_r * u_r + tangent_z * u_z
    tilt = normal_r * slope_r + normal_z * slope_z
    around = (m / radius ** 2) * (normal_r * (m * u_r + u_phi) + m * normal_z * u_z)
    bend = -(space.curvatures[..., 0] * along + space.curvatures[..., 1] * hoop)
    zero = np.zeros_like(tangential)
    return (along + hoop, np.stack([tangential, zero], -1), np.stack([tilt, zero], -1), normal_r * u_r + normal_z * u_z,
            bend, (tangential, u_phi), -m * u_phi / radius, around)


def surface_motion(space, shape) -> tuple:
    """(U (m, q, 3), its surface gradient dU_c / dx_d (m, q, 3, 3)) of one shape (n_dofs, 3) on faces in 3D."""
    return (np.stack([space.values_at_quadrature(shape[:, c]) for c in range(3)], axis=-1),
            np.stack([space.gradients_at_quadrature(shape[:, c]) for c in range(3)], axis=-2))


def _surface_terms(space, shape) -> tuple:
    """_outline_terms on faces in 3D: Cartesian tangent vectors, no phi parts."""
    values, slopes = surface_motion(space, shape)
    normal = np.einsum('mqc,mqc->mq', values, space.normals)
    tangent = values - normal[..., None] * space.normals
    bend = (np.einsum('mqcd,mqcd->mq', space.normal_gradient(), slopes) if space.curvatures.any() else 0.0)
    return (np.trace(slopes, axis1=-2, axis2=-1), tangent, np.einsum('mqcd,mqc->mqd', slopes, space.normals), normal, bend,
            tuple(np.moveaxis(tangent, -1, 0)), 0.0, 0.0)


def moving_wall(film, shapes, solid_mass, stiffness, gravity=None, bulk=None) -> MovingWall:
    """MovingWall of the module header for a LinearFilm: shapes (n_dofs, components, k) of the wall at the film's dofs, (x, y,
    z) or (r, z, phi), solid_mass and stiffness (k, k) of the modes; gravity (components,) [m/s^2] against the weight; bulk:
    (BulkPotential, its boundary_space(), shapes (n, components, k) at the dofs of that space) of filled volumes."""
    space, density = on_wall(film.space)[0], film.density
    count, shapes = np.shape(solid_mass)[0], np.asarray(shapes, dtype=np.float64)
    depth, flowing, sigma = film.thickness, film.superfluid_density * film.thickness, film.surface_tension
    lean = 0.5 * density * depth ** 2
    carried, lifted, flowed = (np.zeros((size, count))
                               for size in (space.n_dofs + len(film.bulk_parts), space.n_dofs, space.n_dofs))
    normals, tangents = [], []
    terms = _outline_terms if space.kind == 'outline' else _surface_terms
    for k in range(count):
        div, along, tilt, normal, bend, squares, turn, turned = terms(space, shapes[:, :, k])
        flowed[:, k] = space.load(flowing * turn) + space.gradient_load(flowing[..., None] * along)
        carried[:space.n_dofs, k] = (flowed[:, k] + space.load(density * depth * div + lean * turned)
                                     + space.gradient_load(lean[..., None] * tilt))
        lifted[:, k] = space.load(sigma * (turned - bend)) + space.gradient_load(sigma * tilt)
        if gravity is not None and np.any(gravity):
            lifted[:, k] += density * space.load(sum(
                rate * space.values_at_quadrature(shapes[:, c, k]) for c, rate in enumerate(gravity) if rate))
        normals.append((np.sqrt(space.weights * density * depth) * normal).ravel())
        still = np.sqrt(space.weights * np.maximum(density * depth - flowing, 0.0))
        tangents.append(np.concatenate([(still * part).ravel() for part in squares]))
    if bulk is not None:
        volume, closed, sides = bulk
        places = volume.grown_dofs(space)[np.searchsorted(volume.entities, closed.dof_entities)]
        for k in range(count):
            normal = sum(closed.values_at_quadrature(sides[:, c, k]) * closed.normals[..., c]
                         for c in range(closed.normals.shape[-1]))
            np.add.at(carried[:, k], places, closed.load(density * normal))
    normals, tangents = np.array(normals), np.array(tangents)
    added, lifted_corners = normals @ normals.T + tangents @ tangents.T, None
    if film.corners is not None:
        flowing_corners, carried_corners, lifted_corners, mass = film.corners.wall_terms(shapes, gravity)
        flowed += flowing_corners
        carried[:space.n_dofs] += carried_corners
        added = added + mass
    return MovingWall(carried, lifted, np.array(solid_mass, dtype=np.float64), added, np.array(stiffness), shapes,
                      flowed, lifted_corners)


def compression_texts(solver, modes, sound_speed) -> list:
    """Warnings for the resonances (FilmMode, in their order) that shake the helium faster than sound crosses it (module
    header): omega l / c1 above WARN_COMPRESSION, l = largest thickness, radius in a corner or size of a filled volume;
    ValueError above 1.
    Waves of the film alone (less than SOLID_SHARE of the energy in the solid) are not judged here."""
    places = [('the film', solver.profile.maximum, 'less helium')]
    if solver.filled is not None:
        places += [(f"the helium in '{name}'", extent, 'smaller holes')
                   for name, extent in zip(solver.filled.names, solver.filled.extents)]
    held = solver.corner_helium()
    if held is not None:
        places.append(('the helium in the inner corners', float(held.fillet.radius.max()), 'less helium'))
    place, size, remedy = max(places, key=lambda entry: entry[1])
    texts = []
    for number, mode in enumerate(modes, 1):
        ratio = mode.omega.real * size / sound_speed
        if mode.solid_share <= SOLID_SHARE or ratio <= WARN_COMPRESSION:
            continue
        text = (f'resonance {number} at {mode.frequency:.6g} Hz moves with the solid, but {place} ({size:.3g} m) is not '
                f'incompressible then: omega l / c1 = {ratio:.2g} (c1 = {sound_speed:g} m/s)')
        if ratio > 1.0:
            raise ValueError(f'{solver.label}: {text}. The model does not hold above 1: move target_frequency to slower '
                             f'modes, use {remedy} or pressure_acoustics for the helium')
        texts.append(f'{text}, relative error of its helium mass about {ratio ** 2:.1g}')
    return texts
