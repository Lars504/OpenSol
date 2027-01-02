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
# Loss of the stretching (stretching_loss_factor eta_s): the strain at 2 omega sees A (1 + j eta_s), the steady one A. To first
# order in eta_s N2 gains j N'', N'' = eta_s N2 relaxed once more (loss_tension; eta_s N2 itself where eta_s is uniform: it
# is in equilibrium). Lost per cycle of w: 2 pi int eta_s e2 : A : conj e2 = 2 pi Re int N'' : conj eps2, so 1 / Q = 2 Re int
# N'' : conj eps2 / k at 1 m peak x a^2; uniform eta_s and a real mode: eta_s k3 / (4 k) = (2 / 3) eta_s kappa.
# In-plane inertia, left out: with the density the in-plane matrix is K - 4 omega^2 M at 2 omega, which to first order takes
# 4 omega^2 int rho_s |u2|^2 off int N2 : conj eps2, so omega^2 int rho_s |u2|^2 off <U4> (harmonic_terms: how much is missed).
#
# Quadrature: grad w of a P2 film is linear on a straight element, eps quadratic, so rules of degree 4 are exact for
# N : eps and for the force. Arrays at the points are (rows, points): rows xx, yy, xy of N and of the strain (g = 2
# e_xy), x, y of gradients; a line has one row. The points lie on the elements whose w stretches the film; the rest of
# the film (the absorbing ring) is in the in-plane matrix only. Vectors are free dofs of the solved system in system
# units, those of the harmonic pencil. The in-plane matrix is factored once at the first use (release() frees it, the
# next use factors again); place(xp) moves the operators to the device of the time stepper.
#
# Products on triangles (_Triangles): no assembled operators. Local values are gathered per element, one small matrix
# shared by all straight elements gives their reference gradient, which is linear, at the three corners, the constant
# inverse Jacobian turns it, a second shared matrix takes it to the points; loads run the same way back and are summed
# by one entry per local dof. A tenth of the memory of the CSR gradient and strain operators and several times faster,
# as the entries of those are read from memory at every product. Curved elements keep a gradient matrix each.
# force_energy (the time stepper) leaves N out and takes U4 = w . F / 4. (Blocks of elements that stay in the cache: no
# gain, 2e3 to 2e4 elements.)
#
# Film without source carries no in-plane load, and its displacement enters no N at the points: its unknowns are
# eliminated once (_condensed: the exact Schur complement on the rest), which leaves the in-plane solve, the largest
# part of a force, to the film that stretches (half the time with a wide absorbing ring). Not where the dense block it
# leaves on the shared unknowns is larger than the factor entries it saves (_CONDENSED_FILL per unknown, on the low side):
# a thin ring around the whole film.
import numpy as np

STRETCHING_DEGREE = 4              # triangle rule: N : eps and N : (grad w x grad v) of P2 fields
_LINE_DEGREE = 4                   # Gauss rule per cell: w'^2 of a Hermite cubic
_CONDENSED_FILL = 40               # L + U entries per eliminated in-plane unknown (SuperLU: 80 to 140 at 1e4 to 6e4)
_RESIDUAL_LIMIT = 1e-6             # relative residual of the first in-plane solve above this: a mechanism, refused
INERTIA_WARN = 0.05                # share of <U4> that the in-plane inertia would take (harmonic_terms) above which to warn
INERTIA_CONSEQUENCE = ('the frequency shift and the loss of large motion are wrong by about this much, by far more next to an '
                       'in-plane resonance; frequencies and Q factors of small motion are not touched')
_RANK_TOLERANCE = 1e-9             # singular values of the holds below this x the largest: a free rigid motion


def inertia_text(modes) -> str:
    """The warning about in-plane motion that is not slow: modes with their shares (solver_common._modes_text)."""
    return ('the film is stretched at twice the frequency of the vibration, too fast for it to slide along itself at once, as '
            f'the stretching assumes: twice the frequency is not far below its in-plane resonances. To first order the '
            f'share in brackets is missing from the stretching of {modes}')


class StretchingBase:
    """The parts both dimensions share (module header). A subclass gives weights (points,) [m^2; a line: m x 1 m],
    gradient(vector), _integrated(flux), _relax(strain) -> (N, in-plane displacement) for a real or complex strain (rows,
    points), loss_tension(N), _in_plane_mass(strain, N, displacement) and _gradient_matrix() (host CSR (rows x points, free
    dofs)). lossy: the stretching has a loss."""

    gradient_rows = 1
    lossy = False

    def __init__(self, weights):
        self.xp = np
        self._weights_host = np.asarray(weights, dtype=np.float64)
        self.weights = self._weights_host
        self.n_evaluations = 0             # relaxations, one in-plane solve each (complex: up to three)

    # ---- where it runs ----
    def place(self, xp) -> None:
        """Move the operators to the run backend xp of the vectors (numpy or cupy)."""
        self.xp = xp
        self.weights = xp.asarray(self._weights_host)

    def release(self) -> None:
        """Free the in-plane factor (kept on the device or the host until then); the next use factors again."""

    # ---- fields at the quadrature points ----
    def gradient(self, vector):
        """grad w (rows, points) of free-dof system values, real or complex."""
        raise NotImplementedError

    def _integrated(self, flux):
        """Free-dof load int flux . grad v, real or complex."""
        raise NotImplementedError

    def _gradient_matrix(self):
        raise NotImplementedError

    def _relaxed(self, strain):
        """N of a strain whose in-plane displacement has relaxed."""
        return self._relax(strain)[0]

    def loss_tension(self, tension):
        """The part of N2 in quadrature, N'' (module header), of N2 at the points."""
        raise NotImplementedError

    def _in_plane_mass(self, strain, tension, displacement) -> float:
        """int rho_s |u|^2 [kg m^2 per the strain's unit squared] of a relaxed in-plane displacement."""
        raise NotImplementedError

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

    def force_energy(self, w) -> tuple:
        """(force, U4) of evaluate, the fast way where N is not wanted."""
        return self.evaluate(w)[:2]

    def force(self, w):
        """Free-dof force of a real deflection (evaluate)."""
        return self.force_energy(w)[0]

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
        if self.lossy:
            n2 = n2 + 1j * self.loss_tension(n2)
        flux = self._flux(n0, gradient) + 0.5 * self._flux(n2, gradient.conj())
        return self._integrated(flux), energy, (n0, n2)

    def harmonic_terms(self, vector) -> tuple:
        """(<U4> [J], Re int N'' : conj eps2 [J], int rho_s |u2|^2 [kg m^2]) of the complex or real amplitude W [m]: for a
        mode of stiffness k at 1 m peak k3 = 32 / 3 <U4>, 1 / Q of the stretching = 2 x the second / k x a^2, and the
        in-plane inertia would take omega^2 x the third off <U4>."""
        vector = self.xp.asarray(vector)
        real = not self.xp.iscomplexobj(vector) or not bool(self.xp.any(vector.imag != 0.0))
        gradient = self.gradient(vector.real if real else vector)
        double = 0.25 * self._products(gradient, gradient)
        n2, displacement = self._relax(double)
        pair = float(self._paired(n2, double.conj()).real)
        if real:                                   # eps0 = eps2
            energy = 0.75 * pair
        else:
            steady = 0.25 * self._products(gradient, gradient.conj()).real
            energy = 0.5 * float(self._paired(self._relaxed(steady), steady)) + 0.25 * pair
        lost = float(self._paired(self.loss_tension(n2), double.conj()).real) if self.lossy else 0.0
        return energy, lost, self._in_plane_mass(double, n2, displacement)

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
        gradient = self._gradient_matrix()
        return (gradient.T @ (inner.tocsr() @ gradient)).tocsr()


class FilmStretching(StretchingBase):
    """The stretching film on triangles: P1 / P2 in-plane elements (as w) on `elements` (mesh elements of the solved film
    with a sheet Young modulus > 0), modulus Y [N/m] and poisson per mesh element, `source` (bool per mesh element):
    where grad w stretches it (the window; the absorbing ring only carries the tension on). dofs: the system's w map,
    free: its free dofs. held: mesh edges with u = v = 0; mirrors: mesh edges with the normal component 0 alone. Every
    other edge is free of traction. factorize(matrix) -> a real symmetric positive definite factor with solve_host (and
    solve on the device). density [kg/m^2] and loss (loss factor of the stretching) per mesh element."""

    gradient_rows = 2

    def __init__(self, dofs, free, elements, modulus, poisson, source, held, mirrors, factorize, density, loss,
                 label='membrane', condense=True):
        """condense False: the in-plane unknowns of film without source are kept (node_tension, deflected)."""
        from ...fem.dofs import lagrange_dofs
        from ...fem.elasticity import assemble_elastic_stiffness
        self.label = label
        self._factorize = factorize
        self._factor = None
        self._checked = False
        self.n_factorizations = 0
        film = np.flatnonzero(elements)
        in_plane = lagrange_dofs(dofs.mesh, dofs.order, elements=film, geometry_order=dofs.geometry_order)
        c11 = np.zeros(dofs.mesh.n_elements)
        c11[film] = modulus[film] / (1.0 - poisson[film] ** 2)
        shear = np.zeros(dofs.mesh.n_elements)
        shear[film] = 0.5 * modulus[film] / (1.0 + poisson[film])
        stiffness = assemble_elastic_stiffness(in_plane, {'c11': c11, 'c22': c11, 'c12': poisson * c11, 'c66': shear})
        basis = _in_plane_basis(in_plane, held, mirrors)
        stiffness = (basis.T @ stiffness @ basis).tocsr()
        # the unknowns of the elements with source; the others are eliminated (_condensed)
        loaded = np.zeros(2 * in_plane.n_dofs, dtype=bool)
        nodes = in_plane.element_dofs[source[in_plane.elements]]
        loaded[2 * nodes] = loaded[2 * nodes + 1] = True
        loaded = np.asarray(abs(basis).T @ loaded.astype(np.float64)).ravel() > 0.0
        border = np.count_nonzero(np.diff(stiffness[~loaded][:, loaded].tocsc().indptr))
        if not condense or border ** 2 > _CONDENSED_FILL * np.count_nonzero(~loaded):
            loaded[:] = True
        self._whole = None if loaded.all() else (stiffness, loaded)
        self._stiffness = stiffness if loaded.all() else None
        self._elements = _Triangles(dofs, free, in_plane, basis[:, loaded], source,
                                    np.stack((c11, poisson * c11, shear)))
        self.n_in_plane = int(np.count_nonzero(loaded))
        self._in_plane = (in_plane, basis, c11, poisson * c11, shear, bool(np.all(source[film]))) if loaded.all() else None
        super().__init__(self._elements.weights())
        self._material_host = self._elements.material()
        self._material = self._material_host
        self._gradient_host = None
        self._density = density
        values = np.unique(loss[elements & source])
        self.lossy = bool(np.any(values != 0.0))
        # one number where it is uniform (N'' needs no solve then), else per point
        self._loss_host = float(values[0]) if values.size == 1 else self._elements.at_points(loss)
        self._loss = self._loss_host

    def place(self, xp) -> None:
        super().place(xp)
        self._material = xp.asarray(self._material_host)
        self._loss = self._loss_host if isinstance(self._loss_host, float) else xp.asarray(self._loss_host)
        self._elements.place(xp)

    def gradient(self, vector):
        return _by_parts(self._elements.gradient, vector)

    def _integrated(self, flux):
        return _by_parts(self._elements.load, flux)

    def _gradient_matrix(self):
        if self._gradient_host is None:
            self._gradient_host = self._elements.gradient_matrix()
        return self._gradient_host

    def point_elements(self) -> np.ndarray:
        """Mesh element of every quadrature point."""
        return np.concatenate([np.tile(group.elements, group.n_points) for group in self._elements.groups])

    def deflected(self, w, scale) -> 'DeflectedFilm':
        """The small-motion terms about the deflection w (DeflectedFilm): extra unknowns = the in-plane ones over
        `scale` [1]."""
        if self._in_plane is None:
            raise RuntimeError(f'{self.label}: deflected needs condense=False')
        return DeflectedFilm(self, np.asarray(self.gradient(w)), scale)

    def node_tension(self, w) -> np.ndarray:
        """(mesh elements, 7, 3) tension increase xx, yy, xy [N/m] of the deflection w at the P2 nodes of every film
        element (the absorbing ring too) and at its centroid, 0 off the film."""
        from ...fem.elasticity import local_dof_points
        from ...fem.elements import element_geometry, lagrange_basis, physical_gradients
        in_plane, basis, c11, c12, shear, _ = self._in_plane
        load, _ = self._elements.stretch(np.asarray(w))
        moved = -(basis @ np.asarray(self._solve(load))) if self.n_in_plane else np.zeros(basis.shape[0])
        ids = in_plane.elements
        places = np.vstack((local_dof_points(2), [[1.0 / 3.0, 1.0 / 3.0]]))
        geometry = element_geometry(in_plane.mesh, ids, places, in_plane.geometry_order)
        slopes = physical_gradients(lagrange_basis(in_plane.order, places)[1], geometry.inverse)       # (m, 7, n, 2)
        nodes = in_plane.element_dofs
        along, across = (np.einsum('mqnd,mn->mqd', slopes, moved[2 * nodes + row]) for row in (0, 1))
        tilt = np.einsum('mqnd,mn->mqd', slopes, self._elements.film_values(w, ids))
        xx = along[..., 0] + 0.5 * tilt[..., 0] ** 2
        yy = across[..., 1] + 0.5 * tilt[..., 1] ** 2
        xy = along[..., 1] + across[..., 0] + tilt[..., 0] * tilt[..., 1]
        c11, c12, shear = (values[ids][:, None] for values in (c11, c12, shear))
        tension = np.zeros((in_plane.mesh.n_elements, len(places), 3))
        tension[ids] = np.stack((c11 * xx + c12 * yy, c12 * xx + c11 * yy, shear * xy), axis=-1)
        return tension

    def force_energy(self, w) -> tuple:
        self.n_evaluations += 1
        load, kept = self._elements.stretch(w)
        displacement = self._solve(load) if self.n_in_plane else load
        force = self._elements.relaxed_force(displacement, kept)
        return force, 0.25 * (w @ force)

    def release(self) -> None:
        factor, self._factor = self._factor, None
        getattr(factor, 'release', lambda: None)()

    def _stress(self, strain):
        """A : e of strain rows (xx, yy, g)."""
        c11, c12, c33 = self._material
        return self.xp.stack((c11 * strain[0] + c12 * strain[1], c12 * strain[0] + c11 * strain[1], c33 * strain[2]))

    def _relax(self, strain) -> tuple:
        """(N, -u) of a strain whose in-plane displacement u has relaxed: e = strain + sym grad u with int N : sym grad v = 0."""
        if self.xp.iscomplexobj(strain):   # the operators are real
            (real, moved), (imaginary, moved_too) = self._relax(strain.real), self._relax(strain.imag)
            return real + 1j * imaginary, moved + 1j * moved_too
        return self._balanced(self._stress(strain))

    def _balanced(self, stress) -> tuple:
        """(stress - A : sym grad v, v) in equilibrium."""
        self.n_evaluations += 1
        displacement = self._elements.in_plane_load(stress)
        if not self.n_in_plane:            # every in-plane dof held
            return stress, displacement
        displacement = self._solve(displacement)
        return stress - self._stress(self._elements.in_plane_strain(displacement)), displacement

    def loss_tension(self, tension):
        if isinstance(self._loss, float):
            return self._loss * tension
        return _by_parts(lambda part: self._balanced(self._loss * part)[0], tension)

    def _in_plane_mass(self, strain, tension, displacement) -> float:
        return self._elements.in_plane_mass(displacement, self._density)

    def _condensed(self):
        """In-plane matrix of the unknowns of the film with source, the rest eliminated."""
        import scipy.sparse
        stiffness, loaded = self._whole
        inner, outer = np.flatnonzero(~loaded), np.flatnonzero(loaded)
        rows = stiffness[inner]
        coupling = rows[:, outer].tocsc()
        border = np.flatnonzero(np.diff(coupling.indptr))
        if not border.size:
            return stiffness[outer][:, outer].tocsr()
        coupling = coupling[:, border]
        factor = self._factorize(rows[:, inner].tocsr())
        try:
            columns = coupling.toarray(order='F')
            answers = np.stack([np.real(factor.solve_host(columns[:, index])) for index in range(border.size)], axis=1)
        finally:
            getattr(factor, 'release', lambda: None)()
        self.n_factorizations += 1
        change = coupling.T @ answers
        change = 0.5 * (change + change.T)
        first, second = np.meshgrid(border, border, indexing='ij')
        change = scipy.sparse.csr_matrix((change.ravel(), (first.ravel(), second.ravel())), shape=(outer.size,) * 2)
        return (stiffness[outer][:, outer] - change).tocsr()

    def _solve(self, load):
        if self._factor is None:
            if self._stiffness is None:
                self._stiffness, self._whole = self._condensed(), None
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
    scale: physical = system x scale per line dof; free_full: line dof of each free system dof; density [kg/m^2] and loss (loss
    factor of the stretching) per cell."""

    def __init__(self, dofs, free_full, scale, modulus, poisson, pieces, density, loss):
        import scipy.sparse
        from ...fem.line_fem import line_evaluation_matrix
        from ...fem.quadrature import gauss_line
        cells = np.concatenate([np.arange(first, last) for first, last, _ in pieces])
        nodes, line_weights = gauss_line(_LINE_DEGREE)
        widths = np.asarray(dofs.widths, dtype=np.float64)[cells]
        points = (np.asarray(dofs.edges)[cells][:, None] + widths[:, None] * nodes[None, :]).ravel()
        operator = (line_evaluation_matrix(dofs, points, derivative=1).tocsr() @ scipy.sparse.diags(scale)).tocsr()
        self._operator, self.cells = operator, cells        # on every line dof; the cells of film
        super().__init__((widths[:, None] * line_weights[None, :]).ravel())
        self._gradient_host = operator[:, free_full].tocsr()
        self._gradient, self._gradient_t = self._gradient_host, self._gradient_host.T.tocsr()
        piece = np.concatenate([np.full(last - first, index) for index, (first, last, _) in enumerate(pieces)])
        with np.errstate(divide='ignore'):
            compliances = (1.0 - poisson[cells] ** 2) / modulus[cells]
            compliance = np.bincount(piece, weights=widths * compliances)
        stiffness = np.where([held for _, _, held in pieces], 1.0 / compliance, 0.0)
        self._piece_host = np.repeat(piece, len(nodes))
        self._stiffness_host = stiffness
        # the cells in series share N: the loss of a piece is the mean weighted by their compliance
        self._loss_host = (stiffness * np.bincount(piece, weights=widths * compliances * loss[cells]))[self._piece_host]
        self.lossy = bool(np.any(self._loss_host != 0.0))
        self._loss = self._loss_host
        self._cells = (piece, widths, compliances, density[cells], stiffness > 0.0)
        # (pieces, points) sums and their spread back over the points, each c_s weights
        rows = np.arange(self._piece_host.size)
        self._sum_host = scipy.sparse.csr_matrix((self._weights_host, (self._piece_host, rows)),
                                                 shape=(len(pieces), rows.size))
        self._sum = self._sum_host
        self._piece, self._piece_stiffness = self._piece_host, stiffness

    def place(self, xp) -> None:
        super().place(xp)
        self._piece, self._piece_stiffness = xp.asarray(self._piece_host), xp.asarray(self._stiffness_host)
        self._loss = xp.asarray(self._loss_host)
        operators = (self._sum_host, self._gradient_host, self._gradient_host.T.tocsr())
        self._sum, self._gradient, self._gradient_t = (operators if xp is np
                                                       else [_device_csr(matrix) for matrix in operators])

    def gradient(self, vector):
        return _product(self._gradient, vector).reshape(1, -1)

    def _integrated(self, flux):
        return _product(self._gradient_t, (flux * self.weights).reshape(-1))

    def _gradient_matrix(self):
        return self._gradient_host

    def point_elements(self) -> np.ndarray:
        """Cell of every quadrature point."""
        return np.repeat(self.cells, self._piece_host.size // self.cells.size)

    def deflected(self, w, scale) -> 'DeflectedLine':
        """The small-motion terms about the deflection w (DeflectedLine): an extra unknown per held piece = its tension
        change x `scale` [m / N]."""
        return DeflectedLine(self, np.asarray(self.gradient(w))[0], scale)

    def _relax(self, strain) -> tuple:
        self.n_evaluations += 1
        return (self._piece_stiffness * _product(self._sum, strain[0]))[self._piece][None], None

    def loss_tension(self, tension):
        return self._loss * tension

    def _in_plane_mass(self, strain, tension, displacement) -> float:
        """From u' = N / C - strain, u linear in a cell; pieces that are not held carry no N: left out."""
        piece, widths, compliances, density, held = self._cells
        extra = self.xp.asarray(np.repeat(compliances, len(strain[0]) // len(piece))) * tension[0] - strain[0]
        extra = extra * self.weights
        extra = np.asarray(extra.get() if hasattr(extra, 'get') else extra).reshape(len(piece), -1).sum(axis=1)
        upper = np.cumsum(extra)                                      # u at the upper end of each cell, 0 at the piece's start
        first = np.searchsorted(piece, np.arange(len(held)))
        upper -= (upper - extra)[first][piece]
        lower = upper - extra
        squares = (np.abs(lower) ** 2 + np.abs(upper) ** 2 + np.real(lower * np.conj(upper))) / 3.0
        return float(np.sum(squares * density * widths * held[piece]))


# ---- small motion about a deflected film ----
# Film at rest with the deflection w0 (slope a) and the tension increase N0: a small motion w stretches it in first order,
# strain e = sym grad u + a x grad w, and the in-plane displacement u follows at once. The extra force is int N : (a x grad
# v) with N = A : e in equilibrium; the other part, N0 in place of the tension, belongs to the coefficients of the film.
# The relaxation makes it nonlocal. So that the pencil stays sparse, u (a line: the tension change n of a held piece, n = c int
# w0' w' dx) is carried as extra unknowns behind those of w, without a mass. They follow from w, so the quadratic form
# of a whole vector is the elastic energy of the motion with everything that the in-plane motion stores.
class DeflectedFilm:
    """Terms of a film on triangles: matrix() on the dofs of w (every one of the system's map) and the extra unknowns."""

    negative = 0                       # negative eigenvalues of the block of the extra unknowns

    def __init__(self, stretch, slope, scale):
        import scipy.sparse
        in_plane, _, _, _, _, self._everywhere = stretch._in_plane
        along_x, along_y = stretch._elements.every_gradient()
        x, y = (scipy.sparse.diags(row) for row in slope)
        film = scipy.sparse.vstack((x @ along_x, y @ along_y, y @ along_x + x @ along_y))
        self.count, self.n_film = stretch.n_in_plane, film.shape[1]
        self._strain = scipy.sparse.hstack((film, stretch._elements.strain_matrix() * scale)).tocsr()
        self._material, self._weights = stretch._material_host, stretch._weights_host
        self._loss = stretch._loss_host if stretch.lossy else None
        self._stiffness, self._scale = stretch._stiffness, scale
        self.elements = stretch.point_elements()

    def _form(self, factor):
        import scipy.sparse
        c11, c12, c33 = (scipy.sparse.diags(values * factor) for values in self._material)
        material = scipy.sparse.bmat([[c11, c12, None], [c12, c11, None], [None, None, c33]]).tocsr()
        return (self._strain.T @ (material @ self._strain)).tocsr()

    def matrix(self, weight=None):
        """Host CSR (w dofs + extras), complex with a loss of the stretching; weight (per mesh element): the real energy
        form of film in the window alone."""
        import scipy.sparse
        factor = self._weights if weight is None else self._weights * weight[self.elements]
        form = self._form(factor)
        if weight is not None:
            return form
        if not self._everywhere:       # the ring that only carries the tension on
            extra = slice(self.n_film, None)
            ring = self._stiffness * self._scale ** 2 - form[extra][:, extra]
            form = form + scipy.sparse.block_diag((scipy.sparse.csr_matrix((self.n_film,) * 2), ring)).tocsr()
        return form if self._loss is None else form + 1j * self._form(factor * self._loss)


class DeflectedLine:
    """DeflectedFilm of a line: one extra unknown per held piece. Its block is negative, -1 / c."""

    def __init__(self, stretch, slope, scale):
        import scipy.sparse
        piece, widths, compliances, _, _ = stretch._cells
        stiffness = stretch._stiffness_host
        held = np.flatnonzero(stiffness > 0.0)
        self.count, self.negative, self.n_film = held.size, held.size, stretch._operator.shape[1]
        slopes = scipy.sparse.diags(slope) @ stretch._operator
        self._coupling = (stretch._sum_host[held] @ slopes).tocsr() / scale                     # n scale, int w0' w'
        loss = stretch._loss_host[np.searchsorted(stretch._piece_host, held)] if stretch.lossy else 0.0
        self._compliance = 1.0 / (stiffness[held] * scale ** 2 * (1.0 + 1j * loss if stretch.lossy else 1.0))
        place = np.full(stiffness.size, -1)
        place[held] = np.arange(held.size)
        self._cells = (stretch.cells, place[piece], widths * compliances / scale ** 2)
        self.elements = stretch.point_elements()

    def matrix(self, weight=None):
        import scipy.sparse
        if weight is None:
            return scipy.sparse.bmat([[None, self._coupling.T], [self._coupling, scipy.sparse.diags(-self._compliance)]],
                                     format='csr') if self.count else scipy.sparse.csr_matrix((self.n_film,) * 2)
        cells, place, compliance = self._cells
        kept = place >= 0
        energy = np.bincount(place[kept], (compliance * weight[cells])[kept], self.count)
        return scipy.sparse.diags(np.concatenate((np.zeros(self.n_film), energy))).tocsr()


# ---- products on triangles ----
class _Triangles:
    """The element products of FilmStretching (module header) on the elements of the in-plane map with source: w values
    are free dofs, in-plane values the unknowns of basis; arrays at the points (rows, points), all points of the straight
    elements first, point by point. material (3, mesh elements): c11, c12, c33."""

    def __init__(self, dofs, free, in_plane, basis, source, material):
        import scipy.sparse
        from ...fem.assembly import _element_groups_by_kind
        degree = STRETCHING_DEGREE if dofs.order == 2 else 2
        members = {}
        for positions, rule, curved in _element_groups_by_kind(in_plane, degree, subset=source[in_plane.elements]):
            members.setdefault(curved, ([], rule))[0].append(positions)
        self.n_free, self.n_unknowns = len(free), int(basis.shape[1])
        place = np.full(dofs.n_dofs, self.n_free, dtype=np.int64)        # held dofs read the zero after the vector
        place[free] = np.arange(self.n_free)
        self.groups, w_rows, u_rows, u_values = [], [], [], []
        # one entry at most per local in-plane dof: its unknown and the component of the unknown's direction
        entries = basis.tocsr()
        filled = np.diff(entries.indptr) == 1
        unknown, share = np.full(2 * in_plane.n_dofs, self.n_unknowns, dtype=np.int64), np.zeros(2 * in_plane.n_dofs)
        unknown[filled], share[filled] = entries.indices, entries.data
        for parts, rule in members.values():
            positions = np.concatenate(parts)
            ids = in_plane.elements[positions]
            nodes = in_plane.element_dofs[positions].T                                       # (n, m)
            w_index = place[dofs.element_dofs[dofs.element_position[ids]].T]
            u_index = np.stack((unknown[2 * nodes], unknown[2 * nodes + 1]))                 # (2, n, m)
            u_share = np.stack((share[2 * nodes], share[2 * nodes + 1]))
            self.groups.append(_TriangleGroup(in_plane, ids, rule, material[:, ids], w_index, u_index,
                                              None if np.all(u_share[u_index < self.n_unknowns] == 1.0) else u_share))
            w_rows.append(w_index.ravel())
            u_rows.append(u_index.ravel())
            u_values.append(u_share.ravel())
        w_rows, u_rows, u_values = (np.concatenate(parts) for parts in (w_rows, u_rows, u_values))

        def summed(rows, values, n_rows):
            """CSR (n_rows, local dofs) that adds local loads up."""
            kept = np.flatnonzero(rows < n_rows)
            return scipy.sparse.csr_matrix((values[kept], (rows[kept], kept)), shape=(n_rows, rows.size))
        self._sums_host = (summed(w_rows, np.ones(w_rows.size), self.n_free), summed(u_rows, u_values, self.n_unknowns))
        self._film = (dofs, place)
        self.place(np)

    def place(self, xp) -> None:
        self.xp = xp
        self._sum_w, self._sum_u = (self._sums_host if xp is np else [_device_csr(matrix) for matrix in self._sums_host])
        for group in self.groups:
            group.place(xp)

    # ---- host arrays of the points ----
    def weights(self) -> np.ndarray:
        return np.concatenate([group.point_weights().ravel() for group in self.groups])

    def material(self) -> np.ndarray:
        return np.concatenate([np.tile(group.material, group.n_points) for group in self.groups], axis=1)

    def at_points(self, values) -> np.ndarray:
        """Values per mesh element at the points."""
        return np.concatenate([np.tile(values[group.elements], group.n_points) for group in self.groups])

    def film_values(self, w, elements) -> np.ndarray:
        """(mesh elements, nodes) values of free-dof values w on some elements (held dofs 0)."""
        dofs, place = self._film
        return np.append(w, 0.0)[place[dofs.element_dofs[dofs.element_position[elements]]]]

    def every_gradient(self) -> list:
        """Two host CSR (points, dofs of the system's w map, held ones too): d / dx and d / dy at the points."""
        import scipy.sparse
        dofs, _ = self._film
        slopes = [group.point_slopes() for group in self.groups]                    # (2, q, m, n)
        columns = [np.broadcast_to(dofs.element_dofs[dofs.element_position[group.elements]], slope.shape[1:]).ravel()
                   for group, slope in zip(self.groups, slopes)]
        columns, size = np.concatenate(columns), slopes[0].shape[-1]
        rows = np.arange(0, columns.size + 1, size)
        return [scipy.sparse.csr_matrix((np.concatenate([slope[row].ravel() for slope in slopes]), columns, rows),
                                        shape=(rows.size - 1, dofs.n_dofs)) for row in range(2)]

    def strain_matrix(self):
        """Host CSR (3 points, in-plane unknowns) of in_plane_strain()."""
        import scipy.sparse
        points = sum(group.n_points * group.n_elements for group in self.groups)
        rows, columns, values, start = [], [], [], 0
        for group in self.groups:
            slopes, count = group.point_slopes(), group.n_points * group.n_elements        # (2, q, m, n)
            unknown, share = group._host['u_at'], group._host['u_share']                   # (2, n, m)
            row = np.broadcast_to((start + np.arange(count)).reshape(*slopes.shape[1:3], 1), slopes.shape[1:])
            # strain row, component of u, direction of its derivative
            for strain, component, direction in ((0, 0, 0), (1, 1, 1), (2, 0, 1), (2, 1, 0)):
                column = np.broadcast_to(unknown[component].T, slopes.shape[1:])
                value = slopes[direction] if share is None else slopes[direction] * share[component].T
                kept = column < self.n_unknowns
                rows.append((row + strain * points)[kept])
                columns.append(column[kept])
                values.append(value[kept])
            start += count
        return scipy.sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                                       shape=(3 * points, self.n_unknowns))

    def gradient_matrix(self):
        """Host CSR (2 points, free dofs) of gradient()."""
        import scipy.sparse
        slopes = [group.point_slopes() for group in self.groups]                    # (2, q, m, n)
        columns = np.concatenate([np.broadcast_to(group.w_index.T, slope.shape[1:]).reshape(-1, slope.shape[-1])
                                  for group, slope in zip(self.groups, slopes)])
        values = np.concatenate([slope[row].reshape(-1, slope.shape[-1]) for row in range(2)
                                 for slope in slopes])
        columns = np.concatenate((columns, columns))
        rows = np.arange(0, columns.size + 1, columns.shape[1])
        matrix = scipy.sparse.csr_matrix((values.ravel(), columns.ravel(), rows), shape=(len(columns), self.n_free + 1))
        return matrix[:, :self.n_free].tocsr()

    # ---- whole-film products (real) ----
    def _extended(self, vector):
        return self.xp.concatenate((vector, self.xp.zeros(1)))

    def _split(self, values):
        """(rows, points) as [(rows, q, m)] per group."""
        start, parts = 0, []
        for group in self.groups:
            size = group.n_points * group.n_elements
            parts.append(values[:, start:start + size].reshape(len(values), group.n_points, group.n_elements))
            start += size
        return parts

    def _joined(self, parts):
        return self.xp.concatenate([part.reshape(len(part), -1) for part in parts], axis=1)

    def gradient(self, vector):
        vector = self._extended(vector)
        return self._joined([group.to_points(group.slopes(vector[group.w_at])) for group in self.groups])

    def load(self, flux):
        loads = [group.slopes_t(group.to_corners(part * group.scale)).reshape(-1)
                 for group, part in zip(self.groups, self._split(flux))]
        return self._sum_w @ self.xp.concatenate(loads)

    def in_plane_strain(self, unknowns):
        unknowns = self._extended(unknowns)
        return self._joined([group.to_points(group.in_plane_strain(unknowns)) for group in self.groups])

    def in_plane_load(self, stress):
        loads = [group.in_plane_load(part * group.scale).reshape(-1)
                 for group, part in zip(self.groups, self._split(stress))]
        return self._sum_u @ self.xp.concatenate(loads)

    def in_plane_mass(self, unknowns, density) -> float:
        """int density |u|^2 over the elements with source."""
        unknowns = self._extended(unknowns)
        return sum(group.in_plane_mass(unknowns, density) for group in self.groups)

    # ---- the two halves of a force ----
    def stretch(self, w) -> tuple:
        """(in-plane load of A : eps, what relaxed_force needs again) of a real deflection."""
        w, kept, loads = self._extended(w), [], []
        for group in self.groups:
            slope_x, slope_y = group.to_points(group.slopes(w[group.w_at]))
            stress = group.stress(0.5 * slope_x * slope_x, 0.5 * slope_y * slope_y, slope_x * slope_y)
            loads.append(group.in_plane_load(stress).reshape(-1))
            kept.append((slope_x, slope_y, stress))
        return self._sum_u @ self.xp.concatenate(loads), kept

    def relaxed_force(self, unknowns, kept):
        """Free-dof force of N = A : (eps - sym grad u), u the solution of the load of stretch."""
        unknowns, loads = self._extended(unknowns), []
        for group, (slope_x, slope_y, stress) in zip(self.groups, kept):
            stress -= group.to_points(group.stress(*group.in_plane_strain(unknowns)))
            flux = self.xp.stack((stress[0] * slope_x + stress[2] * slope_y,
                                  stress[2] * slope_x + stress[1] * slope_y))
            loads.append(group.slopes_t(group.to_corners(flux)).reshape(-1))
        return self._sum_w @ self.xp.concatenate(loads)


class _TriangleGroup:
    """Straight or curved elements of _Triangles. Straight: fields linear in the element (gradients, in-plane strains and
    their loads) as values at its three corners (k = 3), shared small matrices. Curved: the points themselves (k = q), a
    gradient matrix per element. Arrays end with (k or q, m elements)."""

    def __init__(self, in_plane, elements, rule, material, w_index, u_index, u_share):
        from ...fem.elements import barycentric, curved_elements, element_geometry, lagrange_basis, physical_gradients
        geometry = element_geometry(in_plane.mesh, elements, rule.points, in_plane.geometry_order)
        self.n_points, self.n_elements, self.n_nodes = len(rule.weights), len(elements), len(w_index)
        self.material, self.elements = material, elements
        self.w_index = w_index
        self._basis = lagrange_basis(in_plane.order, rule.points)[0]                        # (q, n)
        self.curved = bool(in_plane.geometry_order == 2 and curved_elements(in_plane.mesh, elements[:1])[0])
        if self.curved:
            gradients = physical_gradients(lagrange_basis(in_plane.order, rule.points)[1], geometry.inverse)
            scale = (rule.weights[None, :] * geometry.determinant).T                        # (q, m)
            tables = {'local': gradients.transpose(0, 3, 1, 2).reshape(self.n_elements, 2 * self.n_points, -1)}
        else:
            corners = lagrange_basis(in_plane.order, np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))[1]   # (3, n, 2)
            spread = barycentric(rule.points)                                               # (q, 3)
            scale = geometry.determinant[:, 0]                                              # (m,)
            inverse = geometry.inverse[:, 0]                                                # rows xi, eta; columns x, y
            tables = {'local': corners.transpose(2, 0, 1).reshape(6, -1), 'spread': spread,
                      'collect': spread.T * rule.weights, 'inverse': inverse.transpose(1, 2, 0)}
        self._rule = rule.weights
        self._host = {'w_at': w_index, 'u_at': u_index, 'u_share': u_share, 'scale': scale,
                      'scaled': material[:, None, :] * scale, **tables}

    def place(self, xp) -> None:
        self.xp = xp
        for name, value in self._host.items():
            setattr(self, name, None if value is None else xp.asarray(value))

    def point_weights(self) -> np.ndarray:
        scale = self._host['scale']
        return scale if self.curved else self._rule[:, None] * scale

    def point_slopes(self) -> np.ndarray:
        """(2, q, m, n) physical basis gradients at the points (host)."""
        local, count = self._host['local'], (2, -1, self.n_nodes)
        if self.curved:
            return local.reshape(self.n_elements, *count).transpose(1, 2, 0, 3)
        reference = np.einsum('qk,dkn->dqn', self._host['spread'], local.reshape(count))
        return np.einsum('dqn,dcm->cqmn', reference, self._host['inverse'])

    # ---- products ----
    def slopes(self, local):
        """Physical gradient (2, ..., k, m) of local values (..., n, m)."""
        if self.curved:
            values = self.xp.matmul(self.local, self.xp.moveaxis(local, -1, -2)[..., None])[..., 0]
            values = self.xp.moveaxis(values, -1, -2)                                       # (..., 2 q, m)
            return self.xp.stack((values[..., :self.n_points, :], values[..., self.n_points:, :]))
        reference = self.local @ local                                                      # (..., 6, m)
        along_xi, along_eta = reference[..., :3, :], reference[..., 3:, :]
        inverse = self.inverse
        return self.xp.stack((along_xi * inverse[0, 0] + along_eta * inverse[1, 0],
                              along_xi * inverse[0, 1] + along_eta * inverse[1, 1]))

    def slopes_t(self, flux):
        """Transpose of slopes: local loads (..., n, m) of flux (2, ..., k, m)."""
        if self.curved:
            stacked = self.xp.moveaxis(self.xp.concatenate((flux[0], flux[1]), axis=-2), -1, -2)[..., None, :]
            return self.xp.moveaxis(self.xp.matmul(stacked, self.local)[..., 0, :], -1, -2)
        inverse = self.inverse
        reference = self.xp.concatenate((flux[0] * inverse[0, 0] + flux[1] * inverse[0, 1],
                                         flux[0] * inverse[1, 0] + flux[1] * inverse[1, 1]), axis=-2)
        return self.local.T @ reference

    def to_points(self, values):
        return values if self.curved else self.spread @ values

    def to_corners(self, values):
        """Transpose of to_points with the weights of the rule (the Jacobian is in scale / scaled)."""
        return values if self.curved else self.collect @ values

    def stress(self, along_x, along_y, shear):
        """A : e x scale of strain rows at the corners or points."""
        c11, c12, c33 = self.scaled
        return self.xp.stack((c11 * along_x + c12 * along_y, c12 * along_x + c11 * along_y, c33 * shear))

    def in_plane_strain(self, unknowns):
        """(3, k, m) strain rows of the in-plane unknowns (with the zero behind them)."""
        local = unknowns[self.u_at]
        if self.u_share is not None:
            local = local * self.u_share
        slopes = self.slopes(local)                                                   # (d / dx or dy, u or v, k, m)
        return self.xp.stack((slopes[0, 0], slopes[1, 1], slopes[1, 0] + slopes[0, 1]))

    def in_plane_mass(self, unknowns, density) -> float:
        local = unknowns[self.u_at]
        if self.u_share is not None:
            local = local * self.u_share
        values = self.xp.asarray(self._basis) @ local                                 # (u or v, q, m)
        weights = self.xp.asarray(self.point_weights() * density[self.elements])
        return float(((self.xp.abs(values) ** 2).sum(axis=0) * weights).sum())

    def in_plane_load(self, stress):
        """(2, n, m) local loads of a stress x scale (3, q, m)."""
        along_x, along_y, shear = self.to_corners(stress)
        return self.slopes_t(self.xp.stack((self.xp.stack((along_x, shear)), self.xp.stack((shear, along_y)))))


# ---- in-plane dofs ----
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
def _by_parts(function, values):
    """A real linear function of real or complex values."""
    if values.dtype.kind != 'c':
        return function(values)
    return function(values.real.copy()) + 1j * function(values.imag.copy())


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
