"""Beam stiffeners of the shell type (shell.py, feature rib): two-node beam elements along lines of mesh edges on the
dofs of the shell's nodes, set off along the shell normal by a rigid eccentricity; stiffness, consistent mass, geometric
stiffness, section forces and stresses. Host numpy / scipy."""
# Element matrices and section forces are those of the frame type (frame.local_blocks with Timoshenko shear and rotary
# inertia, frame.section_forces, frame.frame_section), used on the local axes e1 along the edge, e3 = the shell normal
# at the edge (mean of the facets beside it, made perpendicular to e1), e2 = e3 x e1 in the surface: I_y is the bending
# out of the surface (second_moment), I_z the bending in it (second_moment_lateral).
# Eccentricity e (centroid of the rib above the shell surface along the normal): the rib is welded to the shell, u_rib =
# u + theta x e e3 = (u_1 + e theta_2, u_2 - e theta_1, u_3), theta_rib = theta at each node, so K = T^T K_rib T, the
# same for the mass and the geometric stiffness; the parallel-axis terms E A e^2 and the coupling of bending and
# membrane force come from T.
# Compatibility: along an edge the shell's u and theta are linear and its MITC3 transverse shear is tied at the edge
# midpoint. The rib element agrees with that at its nodes and has the exact solution of an end-loaded beam in between,
# i.e. the linear Timoshenko element with one shear point plus the residual bending flexibility h^2 / (12 E I). Rib and
# shell therefore agree exactly in every state of constant curvature and membrane strain (no locking: the shear strain
# is one value per element, the rib's axial strain matches the shell's constant one); where the bending moment varies,
# their deflections differ between the nodes by O(h^2), an error of the same order as the facets' own.
# Curved lines: every element is a straight chord of the length of the shell's edge, a ring at height e on radius R thus
# counts with the length of R instead of R + e (error e / R).
# Stress at height z above the rib's centroid: sigma = N / A + M_y z / I_y; the lateral moment adds |M_z| b / I_z at
# half the width b. N, M in the sense of the frame (tension > 0, M_y = E I_y dtheta_2 / ds).
# Not here: large_deflection (refused by the shell), thermal strains and prestress of the rib itself, warping, ribs that
# are joined at some points only.
from dataclasses import dataclass

import numpy as np

from .frame import frame_section, local_blocks, section_forces

_COMPONENTS = 6
_TURN = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])   # theta x e3 in local components
FORCE_COLUMNS = ('axial_force', 'shear_force', 'bending_moment', 'torsion_moment', 'shear_force_lateral',
                 'bending_moment_lateral', 'stress_above', 'stress_below', 'stress_largest')
FORCE_UNITS = ('N', 'N', 'N*m', 'N*m', 'N', 'N*m', 'Pa', 'Pa', 'Pa')


def rectangle_torsion_constant(first, second) -> float:
    """St Venant constant of a rectangle a x b (a >= b): a b^3 (1/3 - 0.21 (b / a) (1 - b^4 / (12 a^4)))."""
    long, short = max(first, second), min(first, second)
    ratio = short / long
    return long * short ** 3 * (1.0 / 3.0 - 0.21 * ratio * (1.0 - ratio ** 4 / 12.0))


@dataclass(frozen=True, eq=False)
class RibSection:
    """Cross section of a rib: frame.FrameSection (y: in the shell surface, z: along its normal), eccentricity of the
    centroid along the normal, distances of the outer fibres above / below the centroid, half the width [m]."""
    constants: object
    eccentricity: float
    above: float
    below: float
    half_width: float


def rectangle_section(width, height, eccentricity) -> RibSection:
    """Rectangle, width in the shell surface, height along the normal."""
    constants = frame_section(width * height, width * height ** 3 / 12.0, height * width ** 3 / 12.0,
                              rectangle_torsion_constant(width, height))
    return RibSection(constants, float(eccentricity), 0.5 * height, 0.5 * height, 0.5 * width)


@dataclass(frozen=True, eq=False)
class RibMaterial:
    """Isotropic constants of a rib: E [Pa], nu, rho [kg/m^3], loss factor."""
    youngs: float
    poisson: float
    rho: float
    loss: float = 0.0


def _ordered(pairs, points) -> tuple:
    """(node pairs reordered and turned so that they run along their lines, line number of each): walks from an open
    end where there is one, of two ends the drawn one with the smaller x (then y); a node with more than two edges ends
    the line there."""
    def place(node):
        return tuple(points[node])
    beside = {}
    for edge, (a, b) in enumerate(pairs.tolist()):
        beside.setdefault(a, []).append(edge)
        beside.setdefault(b, []).append(edge)
    left = set(range(len(pairs)))
    order, lines = [], []
    ends = [node for node, edges in beside.items() if len(edges) != 2]
    line = 0
    for start in sorted(ends, key=place) + sorted(beside, key=place):
        for edge in beside[start]:
            if edge not in left:
                continue
            node = start
            while edge is not None:
                left.discard(edge)
                a, b = pairs[edge]
                other = int(b) if a == node else int(a)
                order.append((node, other))
                lines.append(line)
                node = other
                following = [entry for entry in beside[node] if entry in left]
                edge = following[0] if len(beside[node]) == 2 and following else None
            line += 1
    return np.array(order, dtype=np.int64), np.array(lines, dtype=np.int64)


class ShellRib:
    """One rib feature: name, section (RibSection), material (RibMaterial, None: that of the shell beside the edge) and
    mesh edges (k,); bind builds its elements on the assembled shell."""

    def __init__(self, name, edge_ids, section, material=None):
        self.name, self.section, self.material = name, section, material
        self.edge_ids = np.unique(np.asarray(edge_ids, dtype=np.int64))
        if not self.edge_ids.size:
            raise ValueError(f"rib '{name}' lies on no mesh edge")

    def bind(self, label, mesh, xyz, node_map, elements, facet_normals, shell_material):
        """The elements on the shell elements (m,) with the facet normals (m, 3): local axes, blocks and global element
        matrices; shell_material: (E, nu, rho, loss) arrays (m,) of the shell facets."""
        what = f"{label}: rib '{self.name}'"
        row_of = np.full(mesh.n_elements, -1, dtype=np.int64)
        row_of[elements] = np.arange(len(elements))
        beside = mesh.edge_elements[self.edge_ids]
        rows = np.where(beside >= 0, row_of[np.maximum(beside, 0)], -1)
        if np.any(rows.max(axis=1) < 0):
            edge = self.edge_ids[int(np.flatnonzero(rows.max(axis=1) < 0)[0])]
            x, y = mesh.points[mesh.edges[edge]].mean(axis=0)
            raise ValueError(f'{what} leaves the shell at ({x:.6g}, {y:.6g}) m of the drawing: a rib is carried by '
                             'the shell, draw its line on it')
        weight = (rows >= 0).astype(np.float64)
        weight /= weight.sum(axis=1)[:, None]
        edges = np.sort(mesh.edges[self.edge_ids].astype(np.int64), axis=1)
        drawn = np.asarray(mesh.points, dtype=np.float64)
        self.pairs, self.lines = _ordered(edges, np.round(drawn / np.abs(drawn).max(), 9))
        keys = {(a, b): index for index, (a, b) in enumerate(edges.tolist())}
        taken = np.array([keys[min(a, b), max(a, b)] for a, b in self.pairs.tolist()])
        rows, weight = rows[taken], weight[taken]
        delta = xyz[self.pairs[:, 1]] - xyz[self.pairs[:, 0]]
        self.lengths = np.linalg.norm(delta, axis=1)
        e1 = delta / self.lengths[:, None]
        normal = np.einsum('ks,ksi->ki', weight, facet_normals[rows])
        normal -= np.einsum('ki,ki->k', normal, e1)[:, None] * e1
        size = np.linalg.norm(normal, axis=1)
        if np.any(size < 1e-3):
            raise ValueError(f'{what}: the shell folds back on itself along the line, so it has no normal there')
        e3 = normal / size[:, None]
        self.axes = np.stack([e1, np.cross(e3, e1), e3], axis=1)
        count = len(self.pairs)
        if self.material is None:
            youngs, poisson, self.rho, self.loss = (np.einsum('ks,ks->k', weight, values[rows])
                                                    for values in shell_material)
            if np.any(~(youngs > 0.0)):
                raise ValueError(f"{what}: the drawn material has no youngs_modulus there (a layered shell?): set the "
                                 "rib's material to 'own'")
        else:
            youngs, poisson, self.rho, self.loss = (np.full(count, float(value)) for value in (
                self.material.youngs, self.material.poisson, self.material.rho, self.material.loss))
        constants = self.section.constants
        sections = {name: np.full(count, getattr(constants, name)) for name in type(constants).__dataclass_fields__}
        self.local_stiffness, mass, geometric = local_blocks(
            self.lengths, youngs, youngs / (2.0 * (1.0 + poisson)), self.rho, sections, np.zeros(count, dtype=bool),
            True, True)
        # rows: local rib dofs (u_1, u_2, u_3, theta_1, theta_2, theta_3) x 2 from the global dofs of the two nodes
        node = np.zeros((count, 6, 6))
        node[:, :3, :3] = node[:, 3:, 3:] = self.axes
        node[:, :3, 3:] = self.section.eccentricity * np.einsum('ij,kjl->kil', _TURN, self.axes)
        self.transform = np.zeros((count, 12, 12))
        self.transform[:, :6, :6] = self.transform[:, 6:, 6:] = node
        self.stiffness, self.mass, self.geometric = (
            np.einsum('kai,kab,kbj->kij', self.transform, blocks, self.transform, optimize=True)
            for blocks in (self.local_stiffness, mass, geometric))
        self.dofs = (_COMPONENTS * node_map[self.pairs][:, :, None] + np.arange(_COMPONENTS)).reshape(count, 12)
        starts = np.concatenate([[0.0], np.cumsum(self.lengths)[:-1]])
        first = np.concatenate([[True], np.diff(self.lines) != 0])
        self.start = starts - starts[first][np.cumsum(first) - 1]   # distance from the start of its line [m]
        self.positions = xyz[self.pairs]

    def local_ends(self, displacement) -> np.ndarray:
        """(k, 12) local u, theta of the rib's centroid at both ends for the nodal dofs of every node."""
        return np.einsum('kai,ki->ka', self.transform, displacement[self._shown_dofs()])

    def forces(self, displacement) -> np.ndarray:
        """(k, 2, 6) N, V_y, V_z, T, M_y, M_z at the two ends of every element for the nodal dofs of every node."""
        ends = np.einsum('kab,kb->ka', self.local_stiffness, self.local_ends(displacement))
        none = np.zeros((len(ends), 3))
        return np.stack([section_forces(ends, none, 0.0 * self.lengths), section_forces(ends, none, self.lengths)],
                        axis=1)

    def _shown_dofs(self) -> np.ndarray:
        return (_COMPONENTS * self.pairs[:, :, None] + np.arange(_COMPONENTS)).reshape(-1, 12)

    def rows(self, displacement) -> list:
        """[[line, element, distance along the line, X, Y, Z, FORCE_COLUMNS ...]] at both ends of every element."""
        forces, section = self.forces(displacement), self.section
        axial, across, normal, torsion, bending, lateral = np.moveaxis(forces, 2, 0)
        constants = section.constants
        mean = axial / constants.area
        above = mean + bending * section.above / constants.second_moment_y
        below = mean - bending * section.below / constants.second_moment_y
        largest = (np.maximum(np.abs(above), np.abs(below))
                   + np.abs(lateral) * section.half_width / constants.second_moment_z)
        columns = np.stack([axial, normal, bending, torsion, across, lateral, above, below, largest], axis=2)
        table = []
        for element in range(len(forces)):
            for end in (0, 1):
                table.append([int(self.lines[element]) + 1, element + 1,
                              float(self.start[element] + end * self.lengths[element]),
                              *self.positions[element, end].tolist(), *columns[element, end].tolist()])
        return table


class ShellRibs:
    """The ribs of an assembled shell: sums of their matrices over every dof (before the elimination of ties)."""

    def __init__(self, ribs, n_dofs):
        self.ribs, self.n_dofs = tuple(ribs), int(n_dofs)
        dofs = np.concatenate([rib.dofs for rib in self.ribs])
        self._rows, self._columns = np.repeat(dofs, 12, axis=1).ravel(), np.tile(dofs, (1, 12)).ravel()

    def _global(self, blocks):
        import scipy.sparse
        return scipy.sparse.csr_matrix((np.concatenate(blocks).ravel(), (self._rows, self._columns)),
                                       shape=(self.n_dofs, self.n_dofs))

    def stiffness(self):
        return self._global([rib.stiffness for rib in self.ribs])

    def mass(self):
        return self._global([rib.mass for rib in self.ribs])

    def geometric(self, displacement):
        """K_sigma of the axial forces of a displacement over every node (ties expanded)."""
        return self._global([rib.forces(displacement)[:, :, 0].mean(axis=1)[:, None, None] * rib.geometric
                             for rib in self.ribs])

    def loss_stiffness(self):
        """sum of loss factor x K_rib, None without a loss factor."""
        if not any(np.any(rib.loss) for rib in self.ribs):
            return None
        return self._global([rib.loss[:, None, None] * rib.stiffness for rib in self.ribs])

    def owner_pairs(self) -> np.ndarray:
        """(k, 2) dof-owning node pairs of the edges with a rib."""
        return np.concatenate([rib.dofs[:, ::_COMPONENTS] // _COMPONENTS for rib in self.ribs])
