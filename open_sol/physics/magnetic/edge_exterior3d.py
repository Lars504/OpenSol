"""Unbounded air beyond window faces of the edge-element A formulation (magnetic_fields_ac_3d and
magnetic_fields_transient_3d, feature bem_exterior): EdgeExterior3D holds the dense Laplace block of fem.bem_coupling on
the scalar trace unknowns of those faces, its real coupling to the Nedelec dofs (fem.bem_coupling.edge_flux_matrix), the
symmetric border it adds to the eliminated operator, the applied field's right-hand side and the energy outside (complex
peak phasors, or real instantaneous values: dtype). Host numpy; scipy inside the functions."""
# Derivation (n out of the window, Gamma = the exterior faces, peak phasors). Outside there is no current:
#     mu0 H = B0 - grad u,   u -> 0 at infinity (u = mu0 phi [T m]; B0 the uniform applied field), harmonic,
# tangential H and normal B continuous on Gamma. The weak form of curl(nu curl A) = J keeps + int_Gamma (n x H) . v;
# with int_Gamma (n x grad u) . v = -int_Gamma u n . curl v (Stokes; the rims vanish, below) it reads
#     a(A, v) + (1 / mu0) int_Gamma u n . curl v = load(v) - (1 / mu0) int_Gamma (n x B0) . v.
# Continuity of n . curl A = n . B0 - du/dn, tested with the trace functions w, and the exterior Dirichlet-to-Neumann
# map -du/dn = D u (fem.bem_coupling, unit coefficient, symmetric positive definite):
#     C A - D u = int_Gamma w n . B0,   C_ij = int_Gamma w_i n . curl W_j.
# Border: u is kept as unknowns, u = s x, the second row times s / mu0:
#     [[a, (s / mu0) C^T], [(s / mu0) C, -(s^2 / mu0) D]] [A, x] = [load, (s / mu0) int w n . B0],
# complex symmetric as a is, so the same LDL^T factor, frequency sums, factor recycling and circuit rows apply, and
# dense on the trace dofs only (eliminating u would fill a dense block on the 3 to 10 times as many edge dofs of
# Gamma). Testing with (A, -u) adds D's energy to a's: no compatibility condition between the two spaces. s = 1 /
# sqrt(mean mesh face area of Gamma) balances the rows (all ~ 1 / (mu0 h)).
#
# Exact identities: C grad(psi) = 0 and 1^T C = 0 on a closed Gamma, so the gauge term keeps its role and the exterior
# takes no net flux (no monopole) by itself. The second right-hand side is C A0 with curl A0 = B0 (A0 in Nedelec
# degree 1), so a homogeneous window reproduces B0 exactly with u = 0.
#
# Window sides outside Gamma are infinite planes by images, one per axis at most: insulation / antisymmetry (n x A =
# 0, B along the plane) is du/dn = 0, image sign +1; a perfect magnetic conductor / symmetry (n x H = 0) is u = 0,
# sign -1, its trace dofs dropped. The rim integrals u v . dl above vanish: v . dl = 0 on the first, u = 0 on the
# second. Gamma with its images is the closed surface of a box: always simply connected, so a single-valued u exists
# (a hole carrying a net current cannot occur).
#
# Energy outside (time average) of the field that decays there (without an applied field: all of it): (1 / (4 mu0))
# Re(u^H D u); with it Re/Im of V I* / 2 of the drives = losses + 2 j omega (magnetic energy) holds as in a closed
# model (first row tested with A, second with u).
#
# Time domain (dtype float64): the same border, constant in time, holds at every step end; u is algebraic (no history).
# The block is indefinite: LDL^T, never Cholesky or CG. Energy outside W = u . D u / (2 mu0). First row dotted with dA =
# A_n+1 - A_n: the border term (1 / mu0) u_n+1 . C dA = (1 / mu0) u_n+1 . D (u_n+1 - u_n) + (f_n+1 - f_n) (1 / mu0)
# u_n+1 . C A0 by the second rows of both steps (f the waveform of A0): the right-point work outside (dW + the scheme's
# dissipation (1 / (2 mu0)) du . D du) and the work of the changing applied field (step_work).
# Along a Newton search the step's functional Phi(A, x) with these rows is a saddle, but where the second row holds at
# the start it holds along the whole search (linear) and Phi equals the reduced convex energy max_x Phi(A, x), so the
# Armijo rule on Phi applies: applied_shift moves the start x along with an applied field.
#
# Harmonic balance (periodic_fem3d): u has no history and the rows no frequency, so they hold for each harmonic alike.
# Its residual eliminates u: x_k = (mu0 / s^2) D^-1 r_k with r_k = (s / mu0) C A_k - load_k (eliminate) adds the force
# (s / mu0) C^T x_k (edge_force) to the rows of A_k, symmetric positive semidefinite in A; its factors take the border
# (extend). As (s^2 / mu0) D x = r, u . D u / (2 mu0) = x . r / 2.
import math

import numpy as np

from ...core.constants import FACES_3D, MU0
from ...fem.bem_coupling import (MAX_BOUNDARY_DOFS, edge_flux_matrix, exterior_block, exterior_surface,
                                 incident_plane_problems)
from ...fem.nedelec_faces3d import region_faces

COIL_TOLERANCE = 1e-9       # |T| on the exterior faces, relative to its largest edge value: "no part there"
MOTION_TOLERANCE = 1e-9     # |v . n| at the exterior faces, relative to the region's largest speed there


def _csr_with_width(matrix, width):
    """The CSR matrix with more (empty) columns (index arrays shared)."""
    from scipy.sparse import csr_matrix
    return csr_matrix((matrix.data, matrix.indices, matrix.indptr), shape=(matrix.shape[0], int(width)))


class EdgeExterior3D:
    """BEM exterior on the window sides `faces` (FACES_3D names) of a TetrahedronMesh, Nedelec degree `order`:
    mesh_faces int64 mesh faces of them, limit the largest number of trace dofs. bind() per host build, then n_rows
    border rows (extend, rows appended last), load() their right-hand side, store() their solution: potential, the
    trace u = mu0 phi [T m] on block.full_ids of the last solve (0 before one), dtype complex128 (peak phasors) or
    float64 (instantaneous values)."""

    def __init__(self, label, mesh, order, faces, side_faces, max_boundary_dofs=None, dtype=np.complex128):
        requested = set(faces)
        unknown = sorted(requested - set(FACES_3D))
        if unknown or not requested:
            raise ValueError(f'{label}: the BEM exterior needs window faces of {FACES_3D}, got '
                             f"{', '.join(unknown) or 'none'}")
        limit = MAX_BOUNDARY_DOFS if max_boundary_dofs is None else int(max_boundary_dofs)
        if limit < 1:
            raise ValueError(f'{label}: max_boundary_dofs must be >= 1, got {max_boundary_dofs!r}')
        self.label, self.mesh, self.order, self.limit = f'{label} BEM exterior', mesh, int(order), limit
        self.faces = tuple(face for face in FACES_3D if face in requested)
        self._sides = {face: np.asarray(side_faces[face], dtype=np.int64) for face in self.faces}
        self.mesh_faces = np.unique(np.concatenate(list(self._sides.values())))
        self.owners = None          # window element of each mesh face (bind)
        self.block = None           # fem.bem_coupling.ExteriorBlock (unit coefficient) of the current planes
        self.keep = None            # block dofs solved for: off the grounded (sign -1) planes
        self.scale = math.nan       # s of the header [1/m]
        self.dtype = np.dtype(dtype)
        self.potential = None
        self._dofs = None           # the Nedelec map the coupling was built on
        self._coupling = None       # C (kept block dofs, n_dofs) real CSR
        self._border = None         # (free, border size, coupling rows CSR, their transpose) of _borders
        self._rows = None           # the real rows CSR (coupling and dense block) of extend for that border
        self._shifts = []           # (load, applied_shift(load)) on the current block and coupling
        self._cholesky = None       # Cholesky factor of the current D on the kept dofs (eliminate)

    @property
    def n_rows(self) -> int:
        return 0 if self.keep is None else int(self.keep.size)

    def bind(self, planes, dofs, solved) -> None:
        """The dense block for the image planes ((face, sign), ...) and the coupling to the Nedelec map dofs, each kept
        while it still holds (neither depends on frequency or materials). solved: host bool elements of the solve; every
        exterior face needs one (ValueError)."""
        owners = self.mesh.face_elements[self.mesh_faces]
        covered = ((owners >= 0) & solved[np.maximum(owners, 0)]).any(axis=1)
        if not covered.all():
            raise ValueError(f'{self.label}: {int((~covered).sum())} of its {covered.size} mesh faces lie on elements '
                             'out of the solve (an impedance-boundary conductor): keep one element layer of air '
                             'between such a conductor and the face')
        planes = tuple(planes)
        if self.block is None or self.block.planes != planes:
            surface = exterior_surface(self.mesh, self.order, self._sides, planes, label=self.label)
            self.block = exterior_block(surface, 1.0, max_boundary_dofs=self.limit, label=self.label)
            self.keep = self._kept(planes)
            self._cholesky = None
            self.reset()
            self._dofs = None
        if self._dofs is not dofs:
            faces = region_faces(self.mesh, solved, self.mesh_faces)
            self.scale = 1.0 / math.sqrt(float(faces.areas.mean()))
            self.owners = faces.elements   # rows as mesh_faces (both ascending)
            self._coupling = edge_flux_matrix(faces, dofs, self.block.full_ids)[self.keep]
            self._dofs = dofs
            self._border = self._rows = None
            self._shifts = []

    def reset(self) -> None:
        """The potential of a field at rest (0)."""
        self.potential = np.zeros(self.block.n_dofs, dtype=self.dtype)

    def coupled_potential(self) -> np.ndarray:
        """(n_rows,) border unknowns x = u / s of the stored potential."""
        return self.potential[self.keep] / self.scale

    def _kept(self, planes) -> np.ndarray:
        """Positions in block.full_ids off the grounded planes (u = 0 on them)."""
        points, ids = self.mesh.points, self.block.full_ids
        ends = np.stack([ids, ids], axis=1)
        middle = ids >= self.mesh.n_points   # P2: the edge midpoints follow the nodes
        ends[middle] = self.mesh.edges[ids[middle] - self.mesh.n_points]
        kept = np.ones(ids.size, dtype=bool)
        window = np.asarray(self.mesh.window, dtype=np.float64)
        for face, sign in planes:
            if sign < 0.0:
                axis = 'xyz'.index(face[0])
                position = window[axis + (3 if face.endswith('hi') else 0)]
                slack = 1e-9 * float(np.max(window[3:] - window[:3]))
                kept &= ~(np.abs(points[ends, axis] - position) <= slack).all(axis=1)
        if not kept.any():
            raise ValueError(f'{self.label}: every node of its faces lies on a symmetry plane: refine the mesh there')
        return np.flatnonzero(kept)

    def _borders(self, free, size) -> tuple:
        """((s / mu0) C on the `size` unknowns of the eliminated operator (the free Nedelec dofs `free` first), its
        transpose), CSR, kept while free and size repeat."""
        cached = self._border
        if cached is None or cached[1] != size or not np.array_equal(cached[0], free):
            left = _csr_with_width((self.scale / MU0) * self._coupling[:, free].tocsr(), size)
            left.sum_duplicates()
            cached = self._border = (free.copy(), size, left, left.T.tocsr())
            self._rows = None
        return cached[2:]

    def extend(self, matrix, free) -> object:
        """CSR of the eliminated operator `matrix` (the free Nedelec dofs `free`, then other border rows) with the
        exterior's rows and columns appended (header; real, the same at every frequency and time)."""
        from scipy.sparse import csr_matrix, hstack, vstack
        left, columns = self._borders(free, matrix.shape[0])
        if self._rows is None:
            n = self.n_rows
            data = (-self.scale ** 2 / MU0 * self.block.unit[np.ix_(self.keep, self.keep)]).ravel()
            dense = csr_matrix((data, np.tile(np.arange(n), n), np.arange(n + 1) * n), shape=(n, n))
            self._rows = hstack([left, dense], format='csr')
        bordered = vstack([hstack([matrix, columns], format='csr'), self._rows], format='csr')
        bordered.sum_duplicates()   # canonical; keeps explicit zeros
        return bordered

    def product(self, matrix, vector, free) -> np.ndarray:
        """extend(matrix, free) @ vector without forming it (one product with the kept dense block)."""
        size = matrix.shape[0]
        left, columns = self._borders(free, size)
        field, unknowns = vector[:size], vector[size:]
        potential = np.zeros(self.block.n_dofs, dtype=unknowns.dtype)
        potential[self.keep] = unknowns
        return np.concatenate((matrix @ field + columns @ unknowns,
                               left @ field - (self.scale ** 2 / MU0) * (self.block.unit @ potential)[self.keep]))

    def load(self, incident_potential) -> np.ndarray:
        """(n_rows,) right-hand side of the applied field: incident_potential the Nedelec dofs of its A0 (curl A0 = B0),
        None without one."""
        if incident_potential is None:
            return np.zeros(self.n_rows, dtype=self.dtype)
        return ((self.scale / MU0) * (self._coupling @ incident_potential)).astype(self.dtype)

    def applied_shift(self, load) -> np.ndarray:
        """(n_rows,) change of the border unknowns x that keeps their rows at a fixed A when their right-hand side
        grows by `load`: -(mu0 / s^2) D^-1 load (one dense Cholesky per new load, kept until bind changes the rows)."""
        from scipy.linalg import solve
        for known, shift in self._shifts:
            if np.array_equal(known, load):
                return shift
        shift = solve(self.block.unit[np.ix_(self.keep, self.keep)], (-MU0 / self.scale ** 2) * load, assume_a='pos',
                      overwrite_a=True)
        self._shifts.append((load, shift))
        return shift

    def eliminate(self, values, loads=None) -> tuple:
        """(x, r), both (k, n_rows): the border unknowns that solve their own rows at the edge values `values` (k,
        n_dofs) and right-hand sides `loads` (k, n_rows; None: 0), and the residuals r = (s / mu0) C A - load they
        balance (header). Two triangular solves per real vector with one Cholesky factor of D (n^2 float64), kept while
        the block is."""
        from scipy.linalg import cho_factor, cho_solve
        if self._cholesky is None:
            self._cholesky = cho_factor(self.block.unit[np.ix_(self.keep, self.keep)], lower=True, overwrite_a=True)
        residuals = (self.scale / MU0) * (self._coupling @ values.T).T
        if loads is not None:
            residuals = residuals - loads
        count, factor = residuals.shape[0], MU0 / self.scale ** 2
        parts = [residuals.real, residuals.imag] if np.iscomplexobj(residuals) else [residuals]
        solved = factor * cho_solve(self._cholesky, np.concatenate(parts).T).T   # real: D's factor is not cast
        return (solved if len(parts) == 1 else solved[:count] + 1j * solved[count:]), residuals

    def edge_force(self, solutions) -> np.ndarray:
        """(k, n_dofs) (s / mu0) C^T x of border unknowns (k, n_rows): their terms in the rows of the edge dofs."""
        return (self.scale / MU0) * (self._coupling.T @ solutions.T).T

    def check_applied(self, field) -> None:
        """ValueError unless the applied B0 (3,) [T] fits the image planes: along an insulating one, normal to a
        symmetry plane."""
        from .mirror_fields import reference_point
        window = tuple(float(value) for value in self.mesh.window)
        centre = reference_point({face: int(sign) for face, sign in self.block.planes},
                                 tuple(zip(window[:3], window[3:])), window[:3])
        problems = incident_plane_problems(field, float(np.dot(field, centre)), self.block.planes, window)
        if problems:
            raise ValueError(f'{self.label}: the external field does not fit the infinite planes outside its faces '
                             f"(grounded = perfect magnetic conductor / symmetry): {'; '.join(problems)}")

    def check_coils(self, coils, edge_map) -> None:
        """ValueError unless every coil's T (Nedelec-1 dofs per ampere on edge_map) has no part along the exterior
        faces: its load int T . curl W is complete only where n x T = 0 (T and the current end there)."""
        edges = edge_map.face_dofs(self.mesh_faces)
        for coil in coils:
            if coil.terminal is not None and coil.terminal[0] in self.faces:
                raise ValueError(f"{self.label}: coil '{coil.name}' has its terminals on the exterior face "
                                 f'{coil.terminal[0]}: leave that side out of the exterior (an insulating plane), or '
                                 'close the winding inside the model')
            largest = np.abs(coil.per_ampere).max(initial=0.0)
            if (np.abs(coil.per_ampere[edges]) > COIL_TOLERANCE * largest).any():
                raise ValueError(f"{self.label}: coil '{coil.name}' has its field T along an exterior face (the side "
                                 'of its winding or its hole reaches the face), but there is no source outside: move '
                                 'the face out, or keep the winding at least one element layer inside it')

    def check_sheets(self, terms, edge_map) -> None:
        """ValueError when an interior thin layer (SurfaceTerm3D) reaches the exterior faces with an edge."""
        edges = edge_map.face_dofs(self.mesh_faces)
        for term in terms:
            if term.interior is not None and np.intersect1d(edges, edge_map.face_dofs(term.interior)).size:
                raise ValueError(f"{self.label}: the thin layer '{term.name}' reaches an exterior face, where the flux "
                                 'inside the sheet has no continuation: end the sheet at least one element inside the '
                                 'window')

    def check_motion(self, regions) -> None:
        """ValueError when a moving conductor carries its material through an exterior face (v . n != 0 there)."""
        for region in regions:
            if region.still:
                continue
            member = np.zeros(self.mesh.n_elements, dtype=bool)
            member[region.elements] = True
            faces = self.mesh_faces[member[self.owners]]
            if not faces.size:
                continue
            corners = self.mesh.points[self.mesh.faces[faces]]
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            velocity = region.velocity_at(corners)
            speed = float(np.linalg.norm(velocity, axis=2).max())
            if (np.abs(np.einsum('kpc,kc->kp', velocity, normals)) > MOTION_TOLERANCE * speed).any():
                raise ValueError(f"{self.label}: moving conductor '{region.name}' moves through an exterior face, but "
                                 'no conductor continues in the open air beyond it: take that side out of the '
                                 'exterior, or keep the conductor inside (its motion may run along the face)')

    def store(self, solution) -> None:
        """Keep the border unknowns of a solve as the potential u."""
        self.reset()   # a new array: published copies stay
        self.potential[self.keep] = self.scale * np.asarray(solution)

    def step_work(self, solution) -> tuple:
        """store(solution) of an accepted time step (dtype float64), then (energy [J] outside, u . D u / (2 mu0), the
        step's right-point work there (1 / mu0) u . D (u - u_old)); header, one dense product."""
        previous = self.potential
        self.store(solution)
        flux = self.block.unit @ self.potential
        stored = float(self.potential @ flux) / MU0
        return 0.5 * stored, stored - float(previous @ flux) / MU0

    def energy(self) -> float:
        """Time-averaged magnetic energy [J] outside the drawn exterior faces of a phasor solve (header; with an applied
        field: of the field its presence scatters)."""
        if self.dtype.kind != 'c':
            raise ValueError(f'{self.label}: energy() averages phasors; a time step takes step_work')
        real, imaginary = self.potential.real, self.potential.imag
        unit = self.block.unit
        return 0.25 / MU0 * float(real @ (unit @ real) + imaginary @ (unit @ imaginary))


__all__ = ('EdgeExterior3D',)
