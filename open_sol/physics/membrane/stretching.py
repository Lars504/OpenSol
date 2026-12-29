"""Geometric nonlinearity of the membrane (tension from stretching): the in-plane displacement relaxed at once for a given
deflection w, the tension increase N at the quadrature points, the transverse force, the energy and the transverse
stiffness of a given N; FilmStretching on triangles (in-plane finite elements), LineStretching in 1D models."""
# Von Karman membrane: strain e = sym grad u + 1/2 grad w x grad w, N = A : e with the plane-stress stiffness A of the
# sheet Young modulus Y = E h [N/m] and nu (A11 = Y / (1 - nu^2), A12 = nu A11, A33 = Y / (2 (1 + nu)) on the row g =
# 2 e_xy). No in-plane inertia: the in-plane displacement u solves div N = 0 for the w of the moment (in-plane waves are
# faster than transverse ones by ~ sqrt(E / stress)). With Y or nu varying in space nothing changes.
#
# Real w: N = R(eps), eps = 1/2 grad w x grad w, R = the relaxation (linear and symmetric in the energy product: int
# N : sym grad v = 0 for every free in-plane v), so U4 = 1/2 int e : A : e = 1/2 int N : eps, force F(v) = dU4 = int N :
# (grad w x grad v), w . F = 4 U4. Duffing coefficient of a real mode phi at 1 m peak: U4(a phi) = k3 a^4 / 4, k3 = 4
# U4(phi).
#
# One harmonic, w = Re(W exp(j omega t)), W complex: 1/2 grad w x grad w = eps0 + Re(eps2 exp(2 j omega t)), eps0 = 1/4
# Re(grad W x conj grad W), eps2 = 1/4 grad W x grad W; each relaxes alone: N0 = R(eps0) real, N2 = R(eps2) complex.
# Cycle average <U4> = 1/2 int e0 : A : e0 + 1/4 int e2 : A : conj e2 = 1/2 int N0 : eps0 + 1/4 Re int N2 : conj eps2. The
# part of N grad w at exp(j omega t) is N0 grad W + 1/2 N2 conj(grad W): the complex force (first_harmonic). For the
# Duffing oscillator q = Re(Q exp(j omega t)), <k3 q^4 / 4> = 3 / 32 k3 |Q|^4, so k3 = 32 / 3 <U4>(W at 1 m peak); a real
# W has e0 = e2 = e / 2, <U4> = 3 / 8 U4 and k3 = 4 U4 again. Harmonics above the first in w are left out.
#
# Quadrature: grad w of a P2 film is linear on a straight element, eps quadratic, so rules of degree 4 are exact for
# N : eps and for the force. Arrays at the points are (rows, points): rows xx, yy, xy of N and of the strain (g = 2
# e_xy), x, y of gradients; a line has one row. The gradient operator works on the free dofs of the solved system in
# system units, so vectors are those of the harmonic pencil. The in-plane matrix is factored once at the first use
# (release() frees it, the next use factors again); place(xp) moves the operators to the device of the time stepper.
import numpy as np

STRETCHING_DEGREE = 4              # triangle rule: N : eps and N : (grad w x grad v) of P2 fields
_LINE_DEGREE = 4                   # Gauss rule per cell: w'^2 of a Hermite cubic
_RESIDUAL_LIMIT = 1e-6             # relative residual of the first in-plane solve above this: a mechanism, refused
_RANK_TOLERANCE = 1e-9             # singular values of the holds below this x the largest: a free rigid motion


class StretchingBase:
    """The parts both dimensions share (module header). A subclass sets gradient_operator (host CSR (rows x points, free
    dofs)), weights (points,) [m^2; a line: m x 1 m], source (points,) 1 where w stretches the film and 0 where the film
    only carries the tension on, and gives _relaxed(strain) -> N for a real or complex strain (rows, points)."""

    gradient_rows = 1

    def __init__(self, gradient_operator, weights):
        self.xp = np
        self._gradient_host = gradient_operator.tocsr()
        self._weights_host = np.asarray(weights, dtype=np.float64)
        self._gradient, self._gradient_t = self._gradient_host, self._gradient_host.T.tocsr()
        self.weights = self._weights_host
        self.n_evaluations = 0             # relaxations, one in-plane solve each (complex: up to three)

    # ---- where it runs ----
    def place(self, xp) -> None:
        """Move the operators to the run backend xp of the vectors (numpy or cupy)."""
        self.xp = xp
        if xp is np:
            self._gradient, self._gradient_t = self._gradient_host, self._gradient_host.T.tocsr()
        else:
            self._gradient, self._gradient_t = (_device_csr(matrix) for matrix in (self._gradient_host,
                                                                                    self._gradient_host.T))
        self.weights = xp.asarray(self._weights_host)

    def release(self) -> None:
        """Free the in-plane factor (kept on the device or the host until then); the next use factors again."""

    # ---- fields at the quadrature points ----
    def gradient(self, vector):
        """grad w (rows, points) of free-dof system values, real or complex."""
        return _product(self._gradient, vector).reshape(self.gradient_rows, -1)

    def _products(self, first, second):
        """Rows of the symmetric product first x second in strain rows: (xx, yy, 2 xy), a line: (xx,)."""
        if self.gradient_rows == 1:
            return first * second
        return self.xp.stack((first[0] * second[0], first[1] * second[1],
                              first[0] * second[1] + first[1] * second[0]))

    def _flux(self, tension, gradient):
        """N . grad w (gradient rows, points)."""
        if self.gradient_rows == 1:
            return tension * gradient
        return self.xp.stack((tension[0] * gradient[0] + tension[2] * gradient[1],
                              tension[2] * gradient[0] + tension[1] * gradient[1]))

    def _integrated(self, flux):
        """Free-dof load int flux . grad v."""
        return _product(self._gradient_t, (flux * self.weights).reshape(-1))

    def _paired(self, tension, strain):
        """int N : eps (0-d array)."""
        return ((tension * strain).sum(axis=0) * self.weights).sum()

    # ---- real deflection ----
    def evaluate(self, w) -> tuple:
        """(force (free dofs) [N], U4 [J] (0-d array, no host sync), N (rows, points) [N/m]) of a real deflection w in
        system units."""
        gradient = self.gradient(w)
        strain = 0.5 * self._products(gradient, gradient)
        tension = self._relaxed(strain)
        return self._integrated(self._flux(tension, gradient)), 0.5 * self._paired(tension, strain), tension

    def force(self, w):
        """Free-dof force of a real deflection (evaluate)."""
        return self.evaluate(w)[0]

    # ---- one harmonic ----
    def harmonic_tension(self, vector) -> tuple:
        """(N0 real, N2 complex) of the complex amplitude W: tension increase N0 + Re(N2 exp(2 j omega t))."""
        gradient = self.gradient(vector)
        return self._relaxed(0.25 * self._products(gradient, gradient.conj()).real), \
            self._relaxed(0.25 * self._products(gradient, gradient))

    def first_harmonic(self, vector) -> tuple:
        """(complex force at exp(j omega t) on the free dofs, cycle average <U4> [J], (N0, N2)) of the complex amplitude
        W (module header)."""
        gradient = self.gradient(vector)
        steady = 0.25 * self._products(gradient, gradient.conj()).real
        double = 0.25 * self._products(gradient, gradient)
        n0, n2 = self._relaxed(steady), self._relaxed(double)
        energy = 0.5 * self._paired(n0, steady) + 0.25 * self._paired(n2, double.conj()).real
        flux = self._flux(n0, gradient) + 0.5 * self._flux(n2, gradient.conj())
        return self._integrated(flux), energy, (n0, n2)

    def duffing_k3(self, shape) -> float:
        """k3 [N/m^3] of a mode shape scaled to 1 m peak (free-dof system values; real or complex)."""
        shape = self.xp.asarray(shape)
        if self.xp.iscomplexobj(shape) and bool(self.xp.any(shape.imag != 0.0)):
            return 32.0 / 3.0 * float(self.first_harmonic(shape)[1])
        return 4.0 * float(self.evaluate(shape.real)[1])

    # ---- operators ----
    def tension_stiffness(self, tension):
        """Host CSR (free x free) of int N : (grad u x grad v) of a tension increase N at the points (rows, points), real
        or complex: the change of the film's stiffness matrix under a frozen N."""
        import scipy.sparse
        tension = np.asarray(tension.get() if hasattr(tension, 'get') else tension) * self._weights_host
        if self.gradient_rows == 1:
            inner = scipy.sparse.diags(tension[0])
        else:
            inner = scipy.sparse.bmat([[scipy.sparse.diags(tension[0]), scipy.sparse.diags(tension[2])],
                                       [scipy.sparse.diags(tension[2]), scipy.sparse.diags(tension[1])]])
        return (self._gradient_host.T @ (inner.tocsr() @ self._gradient_host)).tocsr()


class FilmStretching(StretchingBase):
    """The stretching film on triangles: P1 / P2 in-plane elements (as w) on `elements` (mesh elements of the solved film
    with a sheet Young modulus > 0), modulus Y [N/m] and poisson per mesh element, `source` (bool per mesh element):
    where grad w stretches it (the window; the absorbing ring only carries the tension on). dofs: the system's w map,
    free: its free dofs. held: mesh edges with u = v = 0; mirrors: mesh edges with the normal component 0 alone. Every
    other edge is free of traction. factorize(matrix) -> a real symmetric positive definite factor with solve_host (and
    solve on the device)."""

    gradient_rows = 2

    def __init__(self, dofs, free, elements, modulus, poisson, source, held, mirrors, factorize, label='membrane'):
        from ...fem.dofs import lagrange_dofs
        from ...fem.elasticity import assemble_elastic_stiffness
        self.label = label
        self._factorize = factorize
        self._factor = None
        self._checked = False
        self.n_factorizations = 0
        film = np.flatnonzero(elements)
        in_plane = lagrange_dofs(dofs.mesh, dofs.order, elements=film, geometry_order=dofs.geometry_order)
        gradients, strains, weights, order = _point_operators(dofs, in_plane, source)
        super().__init__(gradients[:, free], weights)
        rigidity = modulus[order] / (1.0 - poisson[order] ** 2)
        self._material_host = np.stack((rigidity, poisson[order] * rigidity,
                                        0.5 * modulus[order] / (1.0 + poisson[order])))
        self._material = self._material_host
        c11 = np.zeros(dofs.mesh.n_elements)
        c11[film] = modulus[film] / (1.0 - poisson[film] ** 2)
        shear = np.zeros(dofs.mesh.n_elements)
        shear[film] = 0.5 * modulus[film] / (1.0 + poisson[film])
        stiffness = assemble_elastic_stiffness(in_plane, {'c11': c11, 'c22': c11, 'c12': poisson * c11, 'c66': shear})
        basis = _in_plane_basis(in_plane, held, mirrors)
        self._strain_host = (strains @ basis).tocsr()
        self._stiffness = (basis.T @ stiffness @ basis).tocsr()
        self.n_in_plane = int(self._stiffness.shape[0])
        self._strain, self._strain_t = self._strain_host, self._strain_host.T.tocsr()

    def place(self, xp) -> None:
        super().place(xp)
        self._material = xp.asarray(self._material_host)
        if xp is np:
            self._strain, self._strain_t = self._strain_host, self._strain_host.T.tocsr()
        else:
            self._strain, self._strain_t = _device_csr(self._strain_host), _device_csr(self._strain_host.T)

    def release(self) -> None:
        factor, self._factor = self._factor, None
        getattr(factor, 'release', lambda: None)()

    def _stress(self, strain):
        """A : e of strain rows (xx, yy, g)."""
        c11, c12, c33 = self._material
        return self.xp.stack((c11 * strain[0] + c12 * strain[1], c12 * strain[0] + c11 * strain[1], c33 * strain[2]))

    def _relaxed(self, strain):
        """N of a strain whose in-plane displacement has relaxed: e = strain + sym grad u with int N : sym grad v = 0."""
        if self.xp.iscomplexobj(strain):   # the operators are real
            return self._relaxed(strain.real) + 1j * self._relaxed(strain.imag)
        self.n_evaluations += 1
        stress = self._stress(strain)
        if not self.n_in_plane:            # every in-plane dof held
            return stress
        load = self._strain_t @ (stress * self.weights).reshape(-1)
        displacement = self._solve(load)
        return stress - self._stress((self._strain @ displacement).reshape(3, -1))

    def _solve(self, load):
        if self._factor is None:
            self._factor = self._factorize(self._stiffness)
            self.n_factorizations += 1
        if self.xp is np:
            solution = self._factor.solve_host(np.ascontiguousarray(load))
            solution = solution.real if np.iscomplexobj(solution) else solution
        elif getattr(self._factor, 'host_arrays', True):   # a host factor beside device vectors
            solution = self.xp.asarray(np.real(self._factor.solve_host(load.get())))
        else:
            solution = self._factor.solve(load)
        if not self._checked:              # once: parts of the film that hang on single points have no unique solution
            host = np.asarray(solution.get() if hasattr(solution, 'get') else solution)
            rhs = np.asarray(load.get() if hasattr(load, 'get') else load)
            size = float(np.linalg.norm(rhs))
            residual = float(np.linalg.norm(self._stiffness @ host - rhs))
            if not residual <= _RESIDUAL_LIMIT * size:
                raise ValueError(f'{self.label}: the in-plane equilibrium of the stretched film has no unique solution '
                                 f'(relative residual {residual / max(size, 1e-300):.2g}): a part of the film hangs on '
                                 'the rest or on a hold by single points only; join it along an edge or hold it')
            self._checked = size > 0.0
        return solution


class LineStretching(StretchingBase):
    """The stretching string / strip of a 1D model (per 1 m along y): the tension increase N is constant along each piece of
    film, N = c int 1/2 w'^2 dx with c = 1 / int dx / C (the compliances of the cells in series), C = Y / (1 - nu^2) per
    cell (no strain along y); 0 in a piece with a free end. pieces: [(first cell, last cell + 1, held at both ends)];
    scale: physical = system x scale per line dof; free_full: line dof of each free system dof."""

    def __init__(self, dofs, free_full, scale, modulus, poisson, pieces):
        import scipy.sparse
        from ...fem.line_fem import line_evaluation_matrix
        from ...fem.quadrature import gauss_line
        cells = np.concatenate([np.arange(first, last) for first, last, _ in pieces])
        nodes, line_weights = gauss_line(_LINE_DEGREE)
        widths = np.asarray(dofs.widths, dtype=np.float64)[cells]
        points = (np.asarray(dofs.edges)[cells][:, None] + widths[:, None] * nodes[None, :]).ravel()
        operator = line_evaluation_matrix(dofs, points, derivative=1).tocsr() @ scipy.sparse.diags(scale)
        super().__init__(operator.tocsr()[:, free_full], (widths[:, None] * line_weights[None, :]).ravel())
        piece = np.concatenate([np.full(last - first, index) for index, (first, last, _) in enumerate(pieces)])
        with np.errstate(divide='ignore'):
            compliance = np.bincount(piece, weights=widths * (1.0 - poisson[cells] ** 2) / modulus[cells])
        stiffness = np.where([held for _, _, held in pieces], 1.0 / compliance, 0.0)
        self._piece_host = np.repeat(piece, len(nodes))
        self._stiffness_host = stiffness
        # (pieces, points) sums and their spread back over the points, each c_s weights
        rows = np.arange(self._piece_host.size)
        self._sum_host = scipy.sparse.csr_matrix((self._weights_host, (self._piece_host, rows)),
                                                 shape=(len(pieces), rows.size))
        self._sum = self._sum_host
        self._piece, self._piece_stiffness = self._piece_host, stiffness

    def place(self, xp) -> None:
        super().place(xp)
        self._piece, self._piece_stiffness = xp.asarray(self._piece_host), xp.asarray(self._stiffness_host)
        self._sum = self._sum_host if xp is np else _device_csr(self._sum_host)

    def _relaxed(self, strain):
        self.n_evaluations += 1
        return (self._piece_stiffness * _product(self._sum, strain[0]))[self._piece][None]


# ---- assembly ----
def _point_operators(dofs, in_plane, source) -> tuple:
    """(gradient CSR (2 points, w dofs), 0 on elements without source; strain CSR (3 points, 2 in-plane dofs, interleaved
    as fem.elasticity); weights (points,); mesh element of each point) on the elements of the in-plane map."""
    import scipy.sparse
    from ...fem.assembly import _element_groups, _lagrange_at, _weights
    from ...fem.elements import element_geometry
    degree = STRETCHING_DEGREE if dofs.order == 2 else 2
    slopes, w_columns, u_columns, weights, elements, sources = [], [], [], [], [], []
    for positions, rule in _element_groups(in_plane, degree):
        members = in_plane.elements[positions]
        geometry = element_geometry(in_plane.mesh, members, rule.points, in_plane.geometry_order)
        _, gradients = _lagrange_at(in_plane, geometry, rule)      # (m, q, n, 2); w has the same basis there
        count, n_points = gradients.shape[:2]
        slopes.append(gradients.reshape(count * n_points, -1, 2))
        w_columns.append(np.repeat(dofs.element_dofs[dofs.element_position[members]], n_points, axis=0))
        u_columns.append(np.repeat(in_plane.element_dofs[positions], n_points, axis=0))
        weights.append(_weights(geometry, rule, False).ravel())
        elements.append(np.repeat(members, n_points))
        sources.append(np.repeat(source[members], n_points))
    slopes, w_columns, u_columns = (np.concatenate(parts) for parts in (slopes, w_columns, u_columns))
    n_points, n_local = w_columns.shape
    driven = np.where(np.concatenate(sources), 1.0, 0.0)[:, None]

    def csr(columns, values, n_columns):
        """One row per line of columns / values (rows, entries)."""
        indptr = np.arange(0, columns.size + 1, columns.shape[1])
        matrix = scipy.sparse.csr_matrix((values.ravel(), columns.ravel(), indptr), shape=(len(columns), n_columns))
        matrix.sort_indices()
        return matrix
    along_x, along_y = slopes[..., 0], slopes[..., 1]
    gradient = csr(np.concatenate((w_columns, w_columns)), np.concatenate((along_x * driven, along_y * driven)),
                   dofs.n_dofs)
    gradient.eliminate_zeros()
    size = 2 * in_plane.n_dofs
    strain = scipy.sparse.vstack((csr(2 * u_columns, along_x, size), csr(2 * u_columns + 1, along_y, size),
                                  csr(np.concatenate((2 * u_columns, 2 * u_columns + 1), axis=1),
                                      np.concatenate((along_y, along_x), axis=1), size))).tocsr()
    return gradient, strain, np.concatenate(weights), np.concatenate(elements)


def _in_plane_basis(in_plane, held, mirrors):
    """CSR (2 in-plane dofs, unknowns) of the admissible in-plane displacements: held edges drop both components, a mirror
    edge its normal one (its tangent stays; two mirror directions at one dof hold it), and rigid motions that no hold
    stops are pinned (they carry no tension, so any pin gives the same N)."""
    import scipy.sparse
    n_dofs, points = in_plane.n_dofs, in_plane.dof_points()
    fixed = np.zeros(n_dofs, dtype=bool)
    fixed[_dofs_on(in_plane, held)] = True
    normals = np.zeros((n_dofs, 2))                 # 0: no mirror
    mesh = in_plane.mesh
    for edge_set in mirrors:
        edge_set = np.asarray(edge_set, dtype=np.int64)
        ends = mesh.points[mesh.edges[edge_set]]
        along = ends[:, 1] - ends[:, 0]
        along /= np.linalg.norm(along, axis=1)[:, None]
        across = np.stack((-along[:, 1], along[:, 0]), axis=1)
        for direction in _directions(across):
            dofs = _dofs_on(in_plane, edge_set[np.abs(across @ direction) > 1.0 - 1e-9])
            seen = np.linalg.norm(normals[dofs], axis=1) > 0.0
            other = seen & (np.abs(normals[dofs] @ direction) < 1.0 - 1e-9)
            fixed[dofs[other]] = True
            normals[dofs[~seen]] = direction
    mirrored = np.linalg.norm(normals, axis=1) > 0.0
    fixed_x, fixed_y = _pinned(in_plane, points, fixed, normals, mirrored)
    free = ~fixed & ~mirrored
    keep_x, keep_y = np.flatnonzero(free & ~fixed_x), np.flatnonzero(free & ~fixed_y)
    slide = np.flatnonzero(mirrored & ~fixed & ~fixed_x)      # a pin on a mirrored dof holds its tangent
    rows = np.concatenate((2 * keep_x, 2 * keep_y + 1, 2 * slide, 2 * slide + 1))
    count = np.cumsum([0, keep_x.size, keep_y.size, slide.size])
    columns = np.concatenate((np.arange(count[2]), *(2 * (np.arange(count[2], count[3]),))))
    values = np.concatenate((np.ones(count[2]), -normals[slide, 1], normals[slide, 0]))
    # unknowns ordered by their dof: the in-plane matrix keeps the locality of the mesh numbering
    place = np.argsort(np.argsort(np.concatenate((2 * keep_x, 2 * keep_y + 1, 2 * slide)), kind='stable'),
                       kind='stable')
    basis = scipy.sparse.csr_matrix((values, (rows, place[columns])), shape=(2 * n_dofs, count[3]))
    basis.eliminate_zeros()
    return basis


def _dofs_on(in_plane, edges) -> np.ndarray:
    """Dofs of the in-plane map on mesh edges (edges off the stretching film give none)."""
    edges = np.asarray(edges, dtype=np.int64)
    mesh = in_plane.mesh
    ids = np.unique(mesh.edges[edges])
    if in_plane.order == 2:
        ids = np.concatenate((ids, mesh.n_points + np.unique(edges)))
    found = np.minimum(np.searchsorted(in_plane.global_ids, ids), in_plane.n_dofs - 1)
    return found[in_plane.global_ids[found] == ids]


def _directions(vectors) -> list:
    """Distinct unit vectors (sign ignored) of (n, 2) unit vectors."""
    found = []
    rest = np.asarray(vectors, dtype=np.float64)
    while len(rest):
        found.append(rest[0])
        rest = rest[np.abs(rest @ rest[0]) <= 1.0 - 1e-9]
    return found


def _pinned(in_plane, points, fixed, normals, mirrored) -> tuple:
    """(x pinned, y pinned) bool per dof: per connected part of the film the fewest single components that stop the rigid
    motions its holds leave (a pin on a mirrored dof is one on its tangent, given in 'x pinned')."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n_dofs = in_plane.n_dofs
    element_dofs = in_plane.element_dofs
    first = np.repeat(element_dofs[:, 0], element_dofs.shape[1])
    graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, element_dofs.ravel())), shape=(n_dofs, n_dofs))
    n_parts, part = connected_components(graph, directed=False)
    pinned_x, pinned_y = np.zeros(n_dofs, dtype=bool), np.zeros(n_dofs, dtype=bool)
    by_part = np.split(np.argsort(part, kind='stable'), np.cumsum(np.bincount(part, minlength=n_parts))[:-1])
    for members in by_part:
        centre = points[members].mean(axis=0)
        size = float(np.ptp(points[members], axis=0).max())
        x, y = ((points[members] - centre) / size).T
        stops_x, stops_y = np.stack((np.ones_like(x), 0.0 * x, -y), 1), np.stack((0.0 * x, np.ones_like(x), x), 1)
        slides = mirrored[members] & ~fixed[members]
        normal = normals[members]
        rows = np.concatenate((stops_x[fixed[members]], stops_y[fixed[members]],
                               (normal[:, :1] * stops_x + normal[:, 1:] * stops_y)[slides]))
        gram = rows.T @ rows / max(len(rows), 1)

        def rank(matrix):
            values = np.linalg.eigvalsh(matrix)
            return int(np.sum(values > _RANK_TOLERANCE * max(values[-1], 1e-300))) if values[-1] > 0.0 else 0
        reached = rank(gram)
        if reached == 3:
            continue
        far = int(np.argmax(x * x + y * y))
        other = int(np.argmax((x - x[far]) ** 2 + (y - y[far]) ** 2))
        for index in (far, other):
            dof = members[index]
            tangent = normal[index][1] * stops_x[index] * -1.0 + normal[index][0] * stops_y[index]
            candidates = (((tangent, pinned_x),) if slides[index]
                          else ((stops_x[index], pinned_x), (stops_y[index], pinned_y)))
            for row, pins in candidates:
                trial = gram + np.outer(row, row)
                if reached < 3 and not fixed[dof] and rank(trial) > reached:
                    gram, reached = trial, rank(trial)
                    pins[dof] = True
        if reached < 3:
            raise RuntimeError('stretching: the free in-plane motion of a part of the film could not be pinned')
    return pinned_x, pinned_y


# ---- products ----
def _product(matrix, vector):
    """Real CSR x real or complex vector (cupy: the parts apart, else cupyx casts the matrix to complex per product)."""
    if isinstance(vector, np.ndarray) or vector.dtype.kind != 'c':
        return matrix @ vector
    return matrix @ vector.real.copy() + 1j * (matrix @ vector.imag.copy())


def _device_csr(matrix):
    """cupyx CSR of a host sparse matrix, float64, int32 indices, canonical."""
    import cupy as cp
    import cupyx.scipy.sparse
    host = matrix.tocsr()
    host.sum_duplicates()
    device = cupyx.scipy.sparse.csr_matrix((cp.asarray(host.data), cp.asarray(host.indices.astype(np.int32)),
                                            cp.asarray(host.indptr.astype(np.int32))), shape=host.shape)
    device.has_canonical_format = True
    return device
