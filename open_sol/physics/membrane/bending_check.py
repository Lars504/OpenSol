"""How much of a mode's bending loss is false, judged from the solution itself on triangles: the bending that a uniform
tilt of the film already causes, and the curvature that the elements do not resolve. Host numpy, scipy matrices."""
# The loss is a small part of the energy (Q far above 1 / eta_b), so it can be wrong by orders of magnitude while the
# frequency is right. Two measures, both shares of the loss of the mode:
#  * tilt. A film at rest is in equilibrium (div T = 0, T n = 0 at its free edges), so w = a + b . x needs no force and does
#    not bend. In the discrete film the force r_c = int T_cd d_d v dA of a unit tilt along c remains where the tension field is
#    not in equilibrium on these elements. The mode has the slope dw/dx_c, so the force -sum_c (dw/dx_c) r_c bends it for
#    nothing: delta = (K + omega^2 M)^-1 of it (the mass keeps the response local and the matrix definite), and the loss of
#    delta against that of the mode is the false share. Conjugate gradients: the response dies out within few elements, so a
#    hundred products do, no factor. A tension from a quadratic solid on the same mesh gives r = 0 up to round-off
#    (tension_field.py). Measured with one smoothed value per element instead, film of one element across a slanted edge:
#    share 0.99 where Q was 200 x too low.
#  * roughness. P2 elements have one curvature each; against the piecewise linear field of its averages at the nodes (per
#    material) the difference measures what the elements leave unresolved. Elements at held edges are left out: the edge
#    layer there has a check of its own (bending_loss.layer_text), or its closed form.
import numpy as np

from ...fem.assembly import nodal_average
from ...fem.elasticity import local_dof_points
from ...fem.elements import element_geometry, lagrange_basis, physical_gradients
from ...fem.quadrature import triangle_rule
from .bending_fem import CHUNK_ITEMS, _volume_groups, _volume_terms

TILT_ITERATIONS = 200
TILT_TOLERANCE = 1e-3      # of the energy of delta: relative gain per iteration that ends the loop
FIRST_LOOK = 10            # iterations, after which an energy FIRST_MARGIN x too small to matter ends it as well
FIRST_MARGIN = 100.0
FALSE_WARN = 0.05          # false share of the bending loss
FALSE_REFUSE = 0.5
# rough share against the measured error of Q (cells with a square hole, plates): 0.023: 5 %, 0.06: 9 %, 0.11: 30 %
ROUGH_WARN = 0.1
ROUGH_GOAL = 0.03


def tilt_forces(dofs, tensor) -> np.ndarray:
    """(n_dofs, 2) the forces r_c of the unit tilts along x and y on the P2 dofs of a film with the tension tensor f(points
    (m, q, 2), elements (m,))."""
    forces = np.zeros((dofs.n_dofs, 2))
    for selected, degree, _, _ in _volume_groups(dofs.mesh, dofs.elements, None):
        rule = triangle_rule(degree)
        gradients = lagrange_basis(2, rule.points)[1]
        for start in range(0, len(selected), CHUNK_ITEMS):
            chunk = selected[start:start + CHUNK_ITEMS]
            geometry = element_geometry(dofs.mesh, chunk, rule.points, dofs.geometry_order)
            slopes = physical_gradients(gradients, geometry.inverse)                      # (m, q, 6, 2)
            pulls = tensor(geometry.points, chunk) * (rule.weights * geometry.determinant)[..., None, None]
            local = dofs.element_dofs[dofs.element_position[chunk]].ravel()
            for axis in range(2):
                blocks = np.einsum('mqd,mqnd->mn', pulls[:, :, axis], slopes)
                forces[:, axis] += np.bincount(local, blocks.ravel(), dofs.n_dofs)
    return forces


def nodal_slopes(dofs, values) -> np.ndarray:
    """(n_dofs, 2, k) slopes along x and y at the P2 dofs of the real values (n_dofs, k), averaged over the elements."""
    points, gradients = local_dof_points(2), lagrange_basis(2, local_dof_points(2))[1]
    slopes = np.empty((len(dofs.elements), 6, 2, values.shape[1]))
    for start in range(0, len(dofs.elements), CHUNK_ITEMS):
        chunk = slice(start, start + CHUNK_ITEMS)
        inverse = element_geometry(dofs.mesh, dofs.elements[chunk], points, dofs.geometry_order).inverse
        slopes[chunk] = np.einsum('mqnd,mnk->mqdk', physical_gradients(gradients, inverse),
                                  values[dofs.element_dofs[chunk]])
    return nodal_average(dofs, slopes)


def tilt_response(stiffness, mass, omega, forces, matters) -> np.ndarray:
    """(n, k) (K + omega^2 M)^-1 f of the real forces (n, k) by conjugate gradients (module header); matters: energy
    f . delta below which nobody reads delta."""
    diagonal = np.maximum(stiffness.diagonal(), 0.0)[:, None] + omega ** 2 * mass.diagonal()[:, None]
    diagonal[diagonal <= 0.0] = np.inf
    solution, residual = np.zeros_like(forces), np.array(forces)
    search = residual / diagonal
    strength = np.einsum('nk,nk->k', residual, search)
    energy = np.zeros(forces.shape[1])
    for iteration in range(1, TILT_ITERATIONS + 1):
        product = stiffness @ search + omega ** 2 * (mass @ search)
        curvature = np.einsum('nk,nk->k', search, product)
        step = np.where(curvature > 0.0, strength / np.where(curvature > 0.0, curvature, 1.0), 0.0)
        solution += step * search
        residual -= step * product
        gain = step * strength
        energy += gain
        small = (iteration >= FIRST_LOOK) & (FIRST_MARGIN * energy < matters)
        if ((gain <= TILT_TOLERANCE * energy) | small).all():
            break
        preconditioned = residual / diagonal
        renewed = np.einsum('nk,nk->k', residual, preconditioned)
        search = preconditioned + np.where(strength > 0.0, renewed / np.where(strength > 0.0, strength, 1.0), 0.0) * search
        strength = renewed
    return solution


class Curvatures:
    """Mean curvatures of P2 fields per film element (bool set of the mesh) and the loss D eta_b |w''|^2 they make."""

    def __init__(self, dofs, film, strength, poisson):
        self.mesh = dofs.mesh
        self.elements = np.flatnonzero(film)
        self.local = dofs.element_dofs[dofs.element_position[self.elements]]
        self.strength, self.poisson = strength[self.elements], poisson[self.elements]
        self.areas = np.zeros(len(self.elements))
        self.hessians = np.empty((len(self.elements), 6, 3))
        for selected, _, curved, _ in _volume_groups(self.mesh, self.elements, None):
            for start in range(0, len(selected), CHUNK_ITEMS):
                chunk = selected[start:start + CHUNK_ITEMS]
                rows = np.searchsorted(self.elements, chunk)
                hessians, weights = _volume_terms(self.mesh, chunk, triangle_rule(1), curved, None)
                self.hessians[rows] = hessians[:, 0][..., (0, 1, 0), (0, 1, 1)]
                self.areas[rows] = weights[:, 0]

    def of(self, values) -> np.ndarray:
        """(elements, 3, k) w_xx, w_yy, w_xy of the real dof values (n_dofs, k)."""
        return np.einsum('mnc,mnk->mck', self.hessians, values[self.local])

    def density(self, curvature) -> np.ndarray:
        """(..., k) |w''|^2 of plate theory of the curvatures (m, ..., 3, k)."""
        xx, yy, xy = np.moveaxis(curvature, -2, 0)
        nu = self.poisson.reshape(-1, *[1] * (xx.ndim - 1))
        return (1.0 - nu) * (xx ** 2 + yy ** 2 + 2.0 * xy ** 2) + nu * (xx + yy) ** 2

    def losses(self, curvature) -> np.ndarray:
        """(elements, k) loss of each element."""
        return (self.strength * self.areas)[:, None] * self.density(curvature)

    def rough_losses(self, curvature, regions) -> np.ndarray:
        """(elements, k) loss of the difference to the field through the averages at the corners, per region (int per
        element of the mesh)."""
        corners = self.mesh.triangles[self.elements].astype(np.int64)
        keys = regions[self.elements].astype(np.int64)[:, None] * len(self.mesh.points) + corners
        _, nodes = np.unique(keys, return_inverse=True)
        nodes = nodes.reshape(-1)
        weights = np.repeat(self.areas, 3)
        total = np.bincount(nodes, weights)
        shape = curvature.shape
        flat = np.repeat(curvature.reshape(shape[0], -1), 3, axis=0) * weights[:, None]
        means = np.stack([np.bincount(nodes, column) for column in flat.T], axis=1) / total[:, None]
        gaps = (means[nodes].reshape(shape[0], 3, -1) - curvature.reshape(shape[0], 1, -1)).reshape(shape[0], 3, *shape[1:])
        # mean square of a linear field of corner values g: (sum g_i^2 + (sum g_i)^2) / 12
        mean = (self.density(gaps).sum(axis=1) + self.density(gaps.sum(axis=1))) / 12.0
        return (self.strength * self.areas)[:, None] * mean


def _real_columns(free, size, values) -> np.ndarray:
    """(size, 2) real and imaginary part of a state at the free dofs, its phase 0 at the largest value."""
    values = np.asarray(values, dtype=np.complex128)
    peak = values[np.argmax(np.abs(values))] if values.size else 0.0
    if peak != 0.0:
        values = values * (abs(peak) / peak)
    columns = np.zeros((size, 2))
    columns[free, 0], columns[free, 1] = values.real, values.imag
    return columns


class BendingJudge:
    """Both shares of the module header for the states of one assembled system. curvatures: Curvatures of the film with the
    bending loss; layers: matrix on the free dofs of the loss beyond that inside the elements (edge layers of a film) or
    None; regions int and held bool per mesh element; loss: the largest eta_b; tensor: the tension at rest
    (tilt_forces), None: no tilt judged; cut_dofs: dofs where the film goes on beyond the mesh (left out of the tilt)."""

    def __init__(self, system, curvatures, layers, regions, held, loss, tensor=None, cut_dofs=None):
        self.dofs, self.free = system.dofs, system.film_free   # a stretched rest shape has unknowns behind those of w
        layers = None if layers is None else layers[:self.free.size][:, :self.free.size]
        self.curvatures, self.layers, self.regions, self.loss = curvatures, layers, regions, loss
        self.inner = ~held[curvatures.elements]
        self.tilt = None
        if tensor is not None:
            self.stiffness = system.pencil.part('stiffness').real
            self.mass = abs(system.pencil.part('mass'))
            self.tilt = tilt_forces(self.dofs, tensor)
            if cut_dofs is not None:
                self.tilt[cut_dofs] = 0.0

    def shares(self, omega, values) -> tuple:
        """(false share, its worst element, rough share, its worst element) of the free-dof values of a state at omega
        [rad/s]."""
        values = values[:self.free.size]
        columns = _real_columns(self.free, self.dofs.n_dofs, values)
        bent = self.curvatures.of(columns)
        total = float(self.curvatures.losses(bent).sum())
        if self.layers is not None:
            total += float(np.real(np.vdot(values, self.layers @ values)))
        if not total > 0.0:
            return 0.0, -1, 0.0, -1
        rough = self.curvatures.rough_losses(bent, self.regions).sum(axis=1) * self.inner
        false = np.zeros_like(rough)
        if self.tilt is not None:
            forces = -np.einsum('nc,nck->nk', self.tilt, nodal_slopes(self.dofs, columns))[self.free]
            # the bending of delta is a part of its energy: loss below eta_b x f . delta
            response = np.zeros_like(columns)
            response[self.free] = tilt_response(self.stiffness, self.mass, omega, forces, 0.1 * FALSE_WARN * total / self.loss)
            false = self.curvatures.losses(self.curvatures.of(response)).sum(axis=1)
        elements = self.curvatures.elements
        return (float(false.sum()) / total, int(elements[np.argmax(false)]),
                float(rough.sum()) / total, int(elements[np.argmax(rough)]))


def judge_bytes(dofs, entries, elements) -> int:
    """Host bytes of a BendingJudge with a tilt (Curvatures: hessians, dofs, four numbers per element; K and M of the free
    dofs, the forces) and of one state in it (slopes per element; two columns of state, forces, mean slopes and five
    vectors of the conjugate gradients)."""
    return ((6 * 3 + 6 + 4) * 8 + 6 * 2 * 2 * 8) * elements + 2 * 12 * entries + (2 + 2 * (1 + 1 + 2 + 5)) * 8 * dofs
