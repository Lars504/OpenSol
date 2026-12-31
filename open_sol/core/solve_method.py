r"""Solve methods: the steps a physics' solve runs through in a study (MethodStep), the memory items each step creates
with how long they are held (HeldObject), and the glossary of method names the step texts use (TERMS). Declared by a
memory estimator next to the items it books (MemoryEstimate.methods) and drawn by the solve flow. Pure Python.

Teaching fields (the browser's solve flow shows them; the reader is an undergraduate who knows the equations but not
the names of the methods):
- `equation`: one display equation in the TeX subset below; several lines are separated by `\\` and aligned at `&`.
- `symbols`: ((symbol TeX, meaning), ...): every symbol the equation uses, in words ('k', 'thermal conductivity').
- `diagram`: a small picture, 'name' or 'name:key=value,key=value' (app_state.flow_diagrams.DIAGRAMS lists them).
TeX subset (app_state.math_markup renders exactly this; anything else is refused, loudly): letters, digits,
`+ - = < > ( ) [ ] | , . / ' !`, `^{..}` `_{..}` (or one character), `\frac{a}{b}`, `\sqrt{x}`, `\mathbf{..}`,
`\mathrm{..}`, `\mathcal{..}`, `\text{..}`, `\hat{x}` `\tilde{x}` `\bar{x}` `\dot{x}` `\ddot{x}` `\vec{x}`,
`\left( \right)` (also `[ ] | .`), greek letters (`\alpha` .. `\omega`, `\Gamma \Delta \Theta \Lambda \Xi \Pi
\Sigma \Phi \Psi \Omega`, `\varepsilon \vartheta \varphi`), `\partial \nabla \cdot \times \sum \prod \int \oint
\infty \approx \neq \le \ge \ll \gg \pm \mp \to \leftarrow \Rightarrow \in \propto \cdots \ldots \quad
\qquad \, \;`, `\\` (new line) and `&` (alignment point)."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Term:
    """A method name as the literature writes it and what it means, in one or two short sentences for a user who
    has not met it; equation: optionally the idea as one equation (module docstring: the TeX subset)."""
    name: str
    text: str
    equation: str = ''


# key -> Term: one explanation per name, shared by every step text (a step lists the keys it uses). Keep them short:
# what it does to the model's matrix or fields, never how the code does it
TERMS = {
    'curl_curl': Term('Curl-curl operator',
                      "Maxwell's two curl equations combined into one equation for the electric field alone, "
                      'H eliminated. Its matrix links each number of the field to its neighbours.',
                      r'\nabla \times \left( \frac{1}{\mu} \nabla \times \mathbf{E} \right) - k_{0}^{2} \varepsilon '
                      r'\mathbf{E} = -j \omega \mu_{0} \mathbf{J}'),
    'eigenvector': Term('Eigenvector, eigenvalue',
                        'A field x the matrix A only rescales, and the factor λ it is rescaled by '
                        '(the eigenvalue). Here: a resonance and its frequency.',
                        r'\mathbf{A}\mathbf{x} = \lambda\,\mathbf{x}'),
    'shift_invert': Term('Shift-invert',
                         'The solver works with the inverse of the matrix shifted to the target σ. '
                         'The eigenvalues λ nearest the target become the largest ones, which '
                         'iterative solvers find first.',
                         r'(\mathbf{A} - \sigma\mathbf{I})^{-1}\,\mathbf{x} = \frac{1}{\lambda - '
                         r'\sigma}\,\mathbf{x}'),
    'squared_cayley': Term('Squared Cayley map',
                           'A variant of shift-invert with two solves per round. It sends the static (zero-frequency) '
                           'solutions to zero, so they do not compete with the resonances near the target k_t.',
                           r'\theta = \frac{k_{t}^{2} k^{2}}{\left( k^{2} - k_{t}^{2} \right)^{2}}'),
    'nested_dissection': Term('Nested dissection',
                              'An ordering of the unknowns that cuts the mesh into pieces by thin layers, again and '
                              'again. It keeps the factors small.'),
    'lu': Term('LU factorisation',
               'The matrix A written as a lower (L) times an upper (U) triangular matrix. A solve is '
               'then two quick substitutions, row by row.',
               r'\mathbf{A} = \mathbf{L}\mathbf{U} \quad\Rightarrow\quad \mathbf{L}\mathbf{y} = '
               r'\mathbf{b}, \quad \mathbf{U}\mathbf{x} = \mathbf{y}'),
    'ldlt': Term('LDL^T factorisation',
                 'For a symmetric matrix: a lower triangular matrix L, a diagonal D and L transposed.'
                 ' Only one triangle is stored instead of two. A solve is then two quick '
                 'substitutions.',
                 r'\mathbf{A} = \mathbf{L}\mathbf{D}\mathbf{L}^{T}'),
    'mixed_precision': Term('Mixed precision',
                            'The factors (Ã, the approximate inverse) are stored in single precision,'
                            ' half the memory. Each solve is corrected with the double-precision '
                            'matrix A until it has double accuracy.',
                            r'\mathbf{x} \leftarrow \mathbf{x} + \tilde{\mathbf{A}}^{-1}(\mathbf{b} - '
                            r'\mathbf{A}\mathbf{x})'),
    'krylov_schur': Term('Krylov-Schur iteration',
                         'The standard iteration for a few eigenvalues of a large matrix. It builds a'
                         ' set of fields V (the basis) from repeated solves and finds the best '
                         'eigenvector candidates in it; when the basis is full it keeps the best '
                         'candidates and continues.',
                         r'\mathbf{V} = [\mathbf{v}, \mathbf{A}\mathbf{v}, \mathbf{A}^{2}\mathbf{v}, '
                         r'\ldots]'),
    'arnoldi': Term('Arnoldi iteration (ARPACK)',
                    'The standard iteration for a few eigenvalues of a large matrix, from the ARPACK '
                    'library. It builds a set of fields V (the basis) from repeated solves, finds the'
                    ' best candidates in it and restarts when the basis is full.',
                    r'\mathbf{V} = [\mathbf{v}, \mathbf{A}\mathbf{v}, \mathbf{A}^{2}\mathbf{v}, '
                    r'\ldots]'),
    'rayleigh_quotient': Term('Rayleigh quotient',
                              'The eigenvalue λ computed from a field x and the two matrices of the problem A x = λ B x'
                              ' (for vibrations the stiffness K and the mass M, λ = ω²; B = I for a plain A x = λ x). '
                              'It is far more accurate than the field it is computed from.',
                              r'\lambda \approx '
                              r'\frac{\mathbf{x}^{T}\mathbf{A}\mathbf{x}}{\mathbf{x}^{T}\mathbf{B}\mathbf{x}}, \qquad '
                              r'\omega^{2} \approx '
                              r'\frac{\mathbf{x}^{T}\mathbf{K}\mathbf{x}}{\mathbf{x}^{T}\mathbf{M}\mathbf{x}}'),
    'pml': Term('Perfectly matched layer',
                'The absorbing layer around the model. Inside it the coordinate across the layer is stretched by a '
                'complex factor, so outgoing waves die away there without reflecting at its edge. The textbook layer '
                'has kappa = 1 and alpha = 0, s = 1 + sigma / (j omega eps0); the electromagnetic solvers add the '
                'real stretch kappa and the shift alpha (which damps slow, nearly static fields less), the acoustic '
                'layers use the textbook form with a damping rate in place of sigma / eps0.',
                r'\frac{\partial}{\partial x} \to \frac{1}{s(x)} \frac{\partial}{\partial x}, \qquad s(x) = \kappa(x) '
                r'+ \frac{\sigma(x)}{\alpha(x) + j \omega \varepsilon_{0}}'),
    'qr': Term('QR factorisation',
               'The matrix A written as an orthogonal matrix Q (its columns at right angles, Qᵀ is '
               'its inverse) times an upper triangular R. A solve is then one product and one '
               'substitution.',
               r'\mathbf{A} = \mathbf{Q}\mathbf{R} \quad\Rightarrow\quad \mathbf{R}\mathbf{x} = '
               r'\mathbf{Q}^{T}\mathbf{b}'),
    'yee': Term('Yee grid, leap-frog',
                'The electric and magnetic field components sit half a cell apart and are updated in turn, half a '
                'time step apart. Each update reads only neighbouring values: no matrix is solved.',
                r'\varepsilon \frac{\mathbf{E}^{n+1} - \mathbf{E}^{n}}{\Delta t} = \nabla_{h} \times '
                r'\mathbf{H}^{n+1/2}, \qquad \mu \frac{\mathbf{H}^{n+1/2} - \mathbf{H}^{n-1/2}}{\Delta t} = '
                r'-\nabla_{h} \times \mathbf{E}^{n}'),
    'courant': Term('Courant limit',
                    'The longest time step an explicit update stays stable with, set by the fastest wave and the '
                    'smallest cells. It is shorter than the time the wave takes to cross one cell: on square cells '
                    'the wave moves at most 1/√2 of a cell per step (1/√3 on cubes). The solvers take the fraction S '
                    'of it (the courant setting).',
                    r'\Delta t = \frac{S}{c \sqrt{1 / \Delta x^{2} + 1 / \Delta y^{2}}}, \qquad S \le 1'),
    'drude_lorentz': Term('Drude and Lorentz poles',
                          'The permittivity of metals (Drude) and of resonant materials (Lorentz) as a sum of simple '
                          'frequency responses. In time, each one is a current that follows the field.',
                          r'\varepsilon(\omega) = \varepsilon_{\infty} - \frac{\omega_{p}^{2}}{\omega^{2} - j '
                          r'\gamma \omega} + \sum \frac{\Delta\varepsilon \, \omega_{0}^{2}}{\omega_{0}^{2} - '
                          r'\omega^{2} + j \gamma \omega}'),
    'dft': Term('Running Fourier transform',
                'Each new field value is multiplied by a rotating phase of one frequency and added up over the run. '
                'This gives the field at that frequency without storing the time series.',
                r'\tilde{F}(\omega) = \sum_{n} F^{n} e^{-j \omega t_{n}} \Delta t'),
    'harmonic_inversion': Term('Harmonic inversion',
                               'A fit of a recorded signal by a few decaying oscillations: their frequencies and decay '
                               'rates give the resonances and their Q factors.',
                               r's(t) \approx \sum_{k} \mathrm{Re}\left( c_{k} e^{(j \omega_{k} - \gamma_{k}) t} '
                               r'\right), \qquad Q_{k} = \frac{\omega_{k}}{2 \gamma_{k}}'),
    'bloch': Term('Bloch phase',
                  'A periodic face that shifts the phase of the field from one period to the next: a wave crossing a '
                  'periodic structure at an angle, or one point of a band diagram (fields as e^(+j omega t)).',
                  r'u(\mathbf{r} + \mathbf{a}) = u(\mathbf{r}) \, e^{-j \mathbf{k} \cdot \mathbf{a}}'),
    'reduced_basis': Term('Reduced basis',
                          'The field at a new wavelength is tried as the best mix of the fields already solved. A '
                          'mix that meets the tolerance replaces a full solve.',
                          r'\mathbf{u} \approx V \mathbf{y}, \qquad \mathbf{y} \text{ makes } | A V \mathbf{y} - '
                          r'\mathbf{b} | \text{ smallest}'),
    'bloch_mode_expansion': Term('Reduced Bloch mode expansion',
                                 'Once their Bloch phase is taken out, the modes of a periodic structure change slowly '
                                 'with the wave vector k. So the modes u found at a few wave vectors k_i, each moved '
                                 'by its phase, are mixed (weights y) into the modes at any k between them.',
                                 r'\mathbf{u}(\mathbf{k}) \approx \sum_{i,n} y_{i,n} \, e^{-j (\mathbf{k} - '
                                 r'\mathbf{k}_{i}) \cdot \mathbf{r}} \, \mathbf{u}_{i,n}'),
    'adjoint': Term('Adjoint method',
                    'One extra solve, with the transposed matrix, gives how the result changes with the material of '
                    'every cell at once, instead of one solve per cell.',
                    r'A^{T} \lambda = \frac{\partial F}{\partial \mathbf{u}}, \qquad \frac{dF}{dp} = -2 \, '
                    r'\mathrm{Re}\left( \lambda^{T} \frac{\partial A}{\partial p} \mathbf{u} \right)'),
    'azimuthal_order': Term('Azimuthal order',
                            'How often the field repeats around the axis of the rotationally symmetric model. Each '
                            'order m is solved on the drawn (r, z) half-plane alone: as a wave turning around the '
                            'axis (frequency-domain EM), or as a standing wave whose parts vary as cos and sin of m '
                            'phi (time-domain EM, solids).',
                            r'\mathbf{F} = \mathbf{F}_{m}(r, z) \, e^{-j m \varphi} \quad \text{or} \quad '
                            r'\mathbf{F} = \left( A_{r} \, \mathrm{cos} \, m \varphi, \; A_{\varphi} \, \mathrm{sin} '
                            r'\, m \varphi, \; A_{z} \, \mathrm{cos} \, m \varphi \right)'),
    'multipole': Term('Multipole terms',
                      'The field of a sphere is a sum of terms, one per order l (dipole, quadrupole, ...) and kind '
                      '(electric, magnetic). Each term is one function y of the radius (r times the field along the '
                      'sphere) with an equation of its own. Shown: the magnetic kind; the electric kind has H in place '
                      'of E, with epsilon and mu swapped.',
                      r'\mathbf{E} = \sum_{l} \frac{y_{l}(r)}{r} \hat{\mathbf{\Phi}}_{l}, \qquad -\frac{d}{dr} '
                      r'\left( \frac{1}{\mu} \frac{d y_{l}}{dr} \right) + \frac{l (l + 1)}{\mu r^{2}} y_{l} = '
                      r'k_{0}^{2} \varepsilon \, y_{l}'),
    'cg': Term('Conjugate gradients (CG)',
               'The standard iteration for a symmetric matrix with positive energy, such as '
               'conduction. Each round k takes one product with the matrix (A p) and improves every '
               'unknown x at once along a search direction p; r is the remaining error (residual) b −'
               ' A x, z the residual after the preconditioner C⁻¹ (Jacobi or a multigrid cycle; p₀ = z₀).'
               ' It never stores factors.',
               r'\alpha_k &= '
               r'\frac{\mathbf{r}_k^{T}\mathbf{z}_k}{\mathbf{p}_k^{T}\mathbf{A}\mathbf{p}_k} \\ '
               r'\mathbf{x}_{k+1} &= \mathbf{x}_k + \alpha_k\,\mathbf{p}_k \\ \mathbf{r}_{k+1} &= '
               r'\mathbf{r}_k - \alpha_k\,\mathbf{A}\mathbf{p}_k \\ \mathbf{z}_{k+1} &= '
               r'\mathbf{C}^{-1}\mathbf{r}_{k+1} \\ \beta_k &= '
               r'\frac{\mathbf{r}_{k+1}^{T}\mathbf{z}_{k+1}}{\mathbf{r}_k^{T}\mathbf{z}_k} \\ '
               r'\mathbf{p}_{k+1} &= \mathbf{z}_{k+1} + \beta_k\,\mathbf{p}_k'),
    'jacobi': Term('Jacobi preconditioner',
                   'The residual r of each unknown is divided by its own diagonal entry of the '
                   'matrix, so cells of very different size or material weigh alike. Cheap, but a '
                   'fine mesh needs many rounds.',
                   r'\mathbf{z} = \mathbf{D}^{-1}\mathbf{r}, \quad \mathbf{D} = \text{the diagonal of '
                   r'} \mathbf{A}'),
    'multigrid': Term('Multigrid (smoothed aggregation)',
                      'Neighbouring unknowns are grouped into coarser and coarser copies of the '
                      'problem (P maps a coarse field to the fine one, A_c is the coarse matrix). '
                      'One V-cycle smooths the error on the fine mesh (a weighted Jacobi sweep W, '
                      "each row divided by the sum of its entries' sizes), removes what spreads slowly on the"
                      ' coarse copy (itself by the same cycle, down to the coarsest), and smooths '
                      'again, so the rounds needed hardly grow with the mesh.',
                      r'\mathbf{x} &\leftarrow \mathbf{x} + \mathbf{W}(\mathbf{b} - \mathbf{A}\mathbf{x})'
                      r' \quad \text{(smooth)} \\ '
                      r'\mathbf{x} &\leftarrow \mathbf{x} + '
                      r'\mathbf{P}\,\mathbf{A}_{c}^{-1}\,\mathbf{P}^{T}(\mathbf{b} - '
                      r'\mathbf{A}\mathbf{x}) \quad \text{(coarse correction)} \\ '
                      r'\mathbf{x} &\leftarrow \mathbf{x} + \mathbf{W}(\mathbf{b} - \mathbf{A}\mathbf{x})'
                      r' \quad \text{(smooth)} \\ '
                      r'\mathbf{A}_{c} &= \mathbf{P}^{T}\mathbf{A}\mathbf{P}, \quad W_{ii} = '
                      r'\frac{4/3}{\sum_{j} |a_{ij}|}'),
    'mixed_precision_cg': Term('Mixed-precision CG',
                               'The rounds run in single precision on a copy of the matrix, half the '
                               'memory traffic. Now and then the remaining error r is recomputed in '
                               'double precision, so the result keeps double accuracy.',
                               r'\mathbf{r} &= \mathbf{b} - \mathbf{A}\mathbf{x} \quad \text{(double '
                               r'precision)} \\ \mathbf{A}\,\delta\mathbf{x} &\approx \mathbf{r} \quad'
                               r' \text{(CG rounds, single precision)} \\ \mathbf{x} &\leftarrow '
                               r'\mathbf{x} + \delta\mathbf{x}'),
    'cholesky': Term('Cholesky factorisation',
                     'The matrix written as a lower triangular matrix L times its own transpose, for '
                     'a symmetric matrix with positive energy such as conduction: half the storage of'
                     ' an LU. A solve is then two quick substitutions.',
                     r'\mathbf{A} = \mathbf{L}\mathbf{L}^{T}'),
    'banded_cholesky': Term('Banded Cholesky factorisation',
                            'A Cholesky factorisation of a matrix whose entries lie on a few '
                            'diagonals (b of them on each side), as on a line of cells: the factors '
                            'stay as narrow as the matrix, so it is very fast.',
                            r'\mathbf{A} = \mathbf{L}\mathbf{L}^{T}, \quad L_{ij} = 0 \text{ when } i '
                            r'- j > b'),
    'implicit_euler': Term('Implicit Euler step',
                           'Each time step Δt solves for the new field u at the end of the step, with'
                           ' the spatial operator (stiffness K: conduction, diffusion, ...) evaluated there too; M '
                           'holds what multiplies the rate of change (heat capacity, charge, ...), f the sources. It '
                           'stays stable for any step length; accuracy needs short steps.',
                           r'\mathbf{M}\,\frac{\mathbf{u}^{n+1} - \mathbf{u}^{n}}{\Delta t} &= '
                           r'-\mathbf{K}\,\mathbf{u}^{n+1} + \mathbf{f} \\ \Rightarrow\quad '
                           r'(\mathbf{M} + \Delta t\,\mathbf{K})\,\mathbf{u}^{n+1} &= '
                           r'\mathbf{M}\,\mathbf{u}^{n} + \Delta t\,\mathbf{f}'),
    'line_block': Term('Line-block solver',
                       'The cells are taken line by line: each line i is one small dense block A_ii '
                       'coupled only to its two neighbour lines, and many frequencies are solved '
                       'together on the graphics card.',
                       r'\mathbf{A}_{i,i-1}\mathbf{u}_{i-1} + \mathbf{A}_{i,i}\mathbf{u}_{i} + '
                       r'\mathbf{A}_{i,i+1}\mathbf{u}_{i+1} = \mathbf{b}_{i}'),
    'lanczos': Term('Lanczos iteration (ARPACK)',
                    'The standard iteration for a few eigenvalues of a large symmetric matrix, from '
                    'the ARPACK library. It builds a set of fields V (the basis) from repeated '
                    'solves, finds the best candidates in it and restarts when the basis is full.',
                    r'\mathbf{V} = [\mathbf{v}, \mathbf{A}\mathbf{v}, \mathbf{A}^{2}\mathbf{v}, '
                    r'\ldots]'),
    'block_jacobi': Term('Block-Jacobi preconditioner',
                         'The displacements of each node n are scaled together by the inverse of '
                         'their own small block A_nn of the matrix, so stiff and soft materials weigh'
                         ' alike. Cheap, but a fine mesh needs many rounds.',
                         r'\mathbf{z}_{n} = \mathbf{A}_{nn}^{-1}\,\mathbf{r}_{n}'),
    'geometric_multigrid': Term('Geometric multigrid',
                                'The mesh is coarsened by merging neighbouring cells, again and again'
                                ' (P maps a coarse field to the fine one). Errors that spread slowly '
                                'over the fine mesh are removed on the coarse meshes, so the rounds '
                                'needed hardly grow with the mesh.',
                                r'\mathbf{x} \leftarrow \mathbf{x} + '
                                r'\mathbf{P}\,\mathbf{A}_{c}^{-1}\,\mathbf{P}^{T}(\mathbf{b} - '
                                r'\mathbf{A}\mathbf{x})'),
    'bdf2': Term('Second-order backward difference (BDF2)',
                 'Like the implicit Euler step, but the rate of change is taken from the new value and the two '
                 'before it, which makes it second-order accurate while staying stable for long steps; the first '
                 'step (and a restart) is an implicit Euler step.',
                 r'\frac{3\,\mathbf{u}^{n+1} - 4\,\mathbf{u}^{n} + \mathbf{u}^{n-1}}{2\,\Delta t} = '
                 r'\mathbf{F}\left( \mathbf{u}^{n+1} \right)'),
    'generalized_alpha': Term('Generalised-alpha time stepping',
                              'An implicit step for structures (mass M, damping C, stiffness K): the new '
                              'displacement, velocity and acceleration are found together from one linear solve '
                              'with the effective matrix, and a parameter damps the highest, unresolved frequencies '
                              'while keeping second-order accuracy (Newmark is a special case).',
                              r'\mathbf{M}\,\mathbf{a}^{n+1-\alpha_{m}} + \mathbf{C}\,\mathbf{v}^{n+1-\alpha_{f}} '
                              r'+ \mathbf{K}\,\mathbf{u}^{n+1-\alpha_{f}} = \mathbf{f}^{n+1-\alpha_{f}}'),
    'newton': Term('Newton iteration',
                   'For equations F(u) = 0 that are not linear: each round solves the linear '
                   'equations of the latest solution (J, the matrix of derivatives of F) for a '
                   'correction δu, until the correction is small. Close to the solution each round '
                   'about doubles the correct digits.',
                   r'\mathbf{J}(\mathbf{u}_k)\,\delta\mathbf{u} = -\mathbf{F}(\mathbf{u}_k), \quad '
                   r'\mathbf{u}_{k+1} = \mathbf{u}_k + \delta\mathbf{u}'),
    'reduced_model': Term('Reduced model of a sweep',
                          'A few full solves (or vibration modes) are the columns of V; every '
                          'frequency ω of the sweep is then solved for the few weights y alone, and '
                          'checked against the full equations.',
                          r'\mathbf{u}(\omega) \approx \mathbf{V}\mathbf{y}(\omega), \quad '
                          r'(\mathbf{V}^{T}\mathbf{A}(\omega)\mathbf{V})\,\mathbf{y} = '
                          r'\mathbf{V}^{T}\mathbf{b}'),
    'velocity_stress': Term('Staggered velocity-stress grid, leap-frog',
                            'Velocities sit on the cell faces and stresses at the cell centres; they are updated in '
                            'turn, half a time step apart. Each update reads only neighbouring values: no matrix is '
                            'solved.',
                            r'\rho \frac{\mathbf{v}^{n+1/2} - \mathbf{v}^{n-1/2}}{\Delta t} = \nabla_{h} \cdot '
                            r'\sigma^{n}, \qquad \frac{\sigma^{n+1} - \sigma^{n}}{\Delta t} = C \, \nabla_{h} '
                            r'\mathbf{v}^{n+1/2}'),
    'scattering_matrix': Term('Scattering matrix',
                              'For each mode arriving at a piece of the device, how much leaves it in each mode, '
                              'forward and backward.',
                              r'b_{1} = S_{11} a_{1} + S_{12} a_{2}, \qquad b_{2} = S_{21} a_{1} + '
                              r'S_{22} a_{2}'),
    'star_product': Term('Redheffer star product',
                         'Combines the scattering matrices of two pieces into that of both together, adding up all '
                         'the bounces between them. It stays accurate when modes fade along the device.',
                         r'S_{21} = B_{21} \left( I - A_{22} B_{11} \right)^{-1} A_{21}'),
    'lattice_boltzmann': Term('Lattice Boltzmann method',
                              'The fluid is held as a few populations per cell (9 in 2D, 19 in 3D) moving in fixed '
                              'directions. Each step they '
                              'move to the neighbouring cells and relax towards the local flow: no matrix is solved.',
                              r'f_{q}\left( \mathbf{x} + \mathbf{c}_{q} \Delta t, t + \Delta t \right) = f_{q}\left( '
                              r'\mathbf{x}, t \right) + \Omega_{q}'),
    'chord_step': Term('Chord step',
                       'A Newton step that reuses the matrix J factorised at an earlier solution u₀ '
                       'instead of a new one: cheaper, and good enough once the corrections are '
                       'small.',
                       r'\mathbf{J}(\mathbf{u}_0)\,\delta\mathbf{u} = -\mathbf{F}(\mathbf{u}_k)'),
    'continuation': Term('Continuation',
                         'The applied voltages V are raised in small steps, each solved from the one '
                         'before, because Newton converges only from a nearby start.',
                         r'V_{1} < V_{2} < \cdots < V, \quad \text{the solution at } V_{m} \text{ '
                         r'starts } V_{m+1}'),
    'gmres': Term('GMRES',
                  'An iterative solver for any matrix: after k rounds it takes the best mix of k '
                  'directions, the one with the smallest remaining error. Here the old factors guide '
                  'it, so a matrix that changed a little is solved in a few rounds without a new '
                  'factorisation.',
                  r'\mathbf{x}_k = \mathbf{x}_0 + \text{the mix of } \mathbf{r}_0, '
                  r'\mathbf{A}\mathbf{r}_0, \ldots, \mathbf{A}^{k-1}\mathbf{r}_0 \text{ with the '
                  r'smallest } |\mathbf{b} - \mathbf{A}\mathbf{x}_k|'),
    'anderson': Term('Anderson mixing',
                     'A repeated update G that combines its last few proposals, with weights c chosen'
                     ' to make the remaining error smallest, into a better next guess. It converges '
                     'where simply taking each proposal would overshoot.',
                     r'\mathbf{u}_{k+1} = \sum_{j=0}^{m} c_j\, G(\mathbf{u}_{k-j}), \quad \sum_{j} c_j'
                     r' = 1'),
    'damped_fixed_point': Term('Damped fixed point',
                               'Each round moves the permeabilities μ only a part θ of the way to the'
                               ' proposed values G(μ), so the iteration does not overshoot.',
                               r'\mu_{k+1} = \mu_k + \theta\,(G(\mu_k) - \mu_k), \quad 0 < \theta \le '
                               r'1'),
    'damped_newton': Term('Damped Newton iteration',
                          'A nonlinear equation F(u) = 0 solved as a series of linear ones: each '
                          'round linearises it at the last result (J) and solves for δu; a round that'
                          ' would overshoot is shortened (s < 1).',
                          r'\mathbf{J}(\mathbf{u}_k)\,\delta\mathbf{u} = -\mathbf{F}(\mathbf{u}_k), '
                          r'\quad \mathbf{u}_{k+1} = \mathbf{u}_k + s\,\delta\mathbf{u}, \quad 0 < s '
                          r'\le 1'),
    'p_multigrid': Term('p-multigrid',
                        'The same problem on linear elements, one number per edge (A₁), is much '
                        'smaller and is factorised. Each round of the iteration corrects the error '
                        'with it, so the rounds stay few.',
                        r'\mathbf{x} \leftarrow \mathbf{x} + '
                        r'\mathbf{P}\,\mathbf{A}_{1}^{-1}\,\mathbf{P}^{T}(\mathbf{b} - '
                        r'\mathbf{A}\mathbf{x})'),
    'flexible_gmres': Term('Flexible GMRES',
                           'An iterative solver for any matrix: each round adds one direction z and '
                           'takes the best mix of all directions so far. Flexible: the correction '
                           'step M may differ from round to round.',
                           r'\mathbf{z}_j = \mathbf{M}_j^{-1}\mathbf{v}_j, \quad \mathbf{x}_k = '
                           r'\mathbf{x}_0 + \sum_{j} y_j\,\mathbf{z}_j \text{ with the smallest } '
                           r'|\mathbf{b} - \mathbf{A}\mathbf{x}_k|'),
    'newton_krylov': Term('Newton-Krylov',
                          'A Newton iteration whose linear equations are solved by GMRES, which needs'
                          ' only products J v with the matrix. Here each product solves the channels '
                          'once more on their own factors.',
                          r'\mathbf{J}\,\delta\mathbf{u} = -\mathbf{F}(\mathbf{u}) \text{ by GMRES, '
                          r'from products } \mathbf{J}\mathbf{v}'),
    # continuum family (heat, potential, magnetic, semiconductor, mechanics, membrane, fluid)
    'finite_volume_balance': Term('Finite volumes',
                                  'The model is cut into cells and the balance of each cell is kept exactly: what '
                                  'flows out through its faces equals what its sources add (minus what it stores). The '
                                  'flow through a face is set by the two cell values beside it.',
                                  r'\sum_{f} \Phi_{f} = s_{P} V_{P}'),
    'galerkin_elements': Term('Finite elements (Galerkin)',
                              'The field is a sum of simple shape functions, one per node, each 1 at its node and 0 '
                              'at the others. Each equation is the governing equation averaged with one shape '
                              'function, so a node is linked only to the nodes of its own elements.',
                              r'u\left( \mathbf{x} \right) \approx \sum_{j} u_{j} \varphi_{j}\left( \mathbf{x} '
                              r'\right)'),
    'scharfetter_gummel': Term('Scharfetter-Gummel fluxes',
                               'The carrier flow through a face, solved exactly for a constant field along it: pure '
                               'diffusion when the field is weak, flow carried by the field from the upstream cell '
                               'when it is strong. It keeps steep junctions free of wiggles.',
                               r'B(x) = \frac{x}{\mathrm{e}^{x} - 1}'),
    'stress_stiffening': Term('Stress stiffening',
                              'A stretched solid is stiffer against bending (a tight string sounds higher). The '
                              'stress of a static state adds a geometric stiffness to the matrix.',
                              r'\left( \mathbf{K} + \mathbf{K}_{\sigma} \right) \mathbf{u} = \omega^{2} \mathbf{M} '
                              r'\mathbf{u}'),
    'generalized_plane_strain': Term('Generalized plane strain',
                                     'A long body solved on its cross-section, whose length may stretch and bend: the '
                                     'strain along it is a plane, fixed by the axial force and the bending moments.',
                                     r'\varepsilon_{zz} = e_{0} + e_{1} x + e_{2} y'),
    'interior_penalty': Term('C0 interior penalty',
                             'Bending needs a slope that is continuous from element to element; ordinary elements '
                             'only keep the displacement continuous. Extra terms on every edge penalise a jump of the '
                             'slope instead.'),
    'lobpcg': Term('LOBPCG (locally optimal block preconditioned conjugate gradient)',
                   'An eigen solver without a factorisation: a block of trial shapes is corrected by the preconditioned '
                   'imbalance each round, and the best combination of shapes, corrections and previous steps is kept.',
                   r'\lambda = \frac{\mathbf{x}^{T} \mathbf{K} \mathbf{x}}{\mathbf{x}^{T} \mathbf{M} \mathbf{x}}'),
}


def _symbol_pairs(symbols, what) -> tuple:
    """symbols as ((TeX, meaning), ...); ValueError for any other shape."""
    pairs = tuple(tuple(pair) for pair in symbols)
    bad = [pair for pair in pairs if len(pair) != 2 or not all(isinstance(part, str) and part for part in pair)]
    if bad:
        raise ValueError(f'{what}: symbols must be (TeX, meaning) pairs of non-empty texts, got {bad!r}')
    return pairs


@dataclass(frozen=True)
class HeldObject:
    """A memory item a step creates: its label as the memory estimator books it (before the owner prefixes of
    MemoryEstimate.labelled, a solver_item tag included), the key of the last step it is held through ('' = beyond
    the last step) and, when the code allocates it earlier than the step that uses it, the key of that earlier step."""
    label: str
    until: str = ''
    since: str = ''


@dataclass(frozen=True)
class MethodStep:
    """One step of a solve: key (unique in its method), title (what happens, in the user's words; a method's name in
    brackets), text (one or two short sentences on what happens to the model, with its numbers: no theory, the names
    are explained by terms), the solver job doing it (role; '' = the physics itself), the TERMS keys of the names it
    uses, the memory items it creates (HeldObject, or a bare label held beyond the last step) and the labels of the
    run-time items that price its work (as the recipe names them, without prefixes; also_work: those the recipe
    prices only in some runs, e.g. a transfer of the gpu backend, so a missing one is no fault). again: labels of
    items of earlier steps, freed since, whose memory this step takes once more (a repeated solve)."""
    key: str
    title: str
    text: str
    role: str = ''
    terms: tuple = ()
    creates: tuple = ()
    work: tuple = ()
    also_work: tuple = ()
    again: tuple = ()
    equation: str = ''       # teaching fields: the module docstring
    symbols: tuple = ()
    diagram: str = ''

    def __post_init__(self):
        object.__setattr__(self, 'terms', tuple(self.terms))
        object.__setattr__(self, 'symbols', _symbol_pairs(self.symbols, f"method step '{self.key}'"))
        object.__setattr__(self, 'work', tuple(str(label) for label in self.work))
        object.__setattr__(self, 'also_work', tuple(str(label) for label in self.also_work))
        object.__setattr__(self, 'again', tuple(str(label) for label in self.again))
        object.__setattr__(self, 'creates', tuple(held if isinstance(held, HeldObject) else HeldObject(str(held))
                                                  for held in self.creates))
        unknown = [name for name in self.terms if name not in TERMS]
        if unknown:
            raise ValueError(f"method step '{self.key}': unknown term(s) {', '.join(unknown)} (core.solve_method.TERMS)")


@dataclass(frozen=True)
class WidestSearch:
    """An eigen search that repeats itself with twice the eigenvalues while too few usable ones are found: passes at
    most, eigenvalues of the last, and the host / device bytes that its peak takes on top of the first pass (the memory
    estimate books the first one)."""
    passes: int
    eigenvalues: int
    host_bytes: int
    device_bytes: int


@dataclass(frozen=True)
class SolveMethod:
    """The steps of one physics' solve in the study, in run order. owner: the label prefix of the memory items its
    steps name (set by MemoryEstimate.labelled; '' as the estimator returns it). resolved ((role, setting name, text)):
    what a solver setting left on automatic becomes in this model, shown beside the setting. set_up: one or two
    short sentences on what the build already fixes or computes for this solve (shown in the physics' set-up box)."""
    steps: tuple
    owner: str = ''
    resolved: tuple = ()
    set_up: str = ''
    equation: str = ''       # teaching fields (module docstring): the equations this physics solves, as the
    symbols: tuple = ()      # model states them (before any mesh), shown in its set-up box
    diagram: str = ''
    widest: WidestSearch = None   # an eigen search that may repeat itself: what its last pass takes

    def __post_init__(self):
        object.__setattr__(self, 'steps', tuple(self.steps))
        object.__setattr__(self, 'symbols', _symbol_pairs(self.symbols, 'solve method'))
        object.__setattr__(self, 'resolved', tuple(tuple(entry) for entry in self.resolved))
        keys = [step.key for step in self.steps]
        if len(set(keys)) != len(keys):
            raise ValueError(f'solve method: duplicate step keys in {keys}')
        seen = set()
        for index, step in enumerate(self.steps):
            unknown = [label for label in step.again if label not in seen]
            if unknown:
                raise ValueError(f"solve method: step '{step.key}' takes the memory of {', '.join(map(repr, unknown))} "
                                 'again, which no earlier step creates')
            for held in step.creates:
                if held.label in seen:
                    raise ValueError(f"solve method: memory item '{held.label}' is created by two steps")
                seen.add(held.label)
                if held.until and (held.until not in keys or keys.index(held.until) < index):
                    raise ValueError(f"solve method: step '{step.key}' holds '{held.label}' until '{held.until}', "
                                     'which is no step at or after it')
                if held.since and (held.since not in keys or keys.index(held.since) > index):
                    raise ValueError(f"solve method: step '{step.key}' holds '{held.label}' since '{held.since}', "
                                     'which is no step at or before it')

    def labels(self) -> tuple:
        """Labels of every memory item its steps create."""
        return tuple(held.label for step in self.steps for held in step.creates)

    def labelled(self, prefix):
        """Copy whose owner carries '<prefix>' in front (as MemoryEstimate.labelled prefixes the item labels)."""
        return replace(self, owner=f'{prefix}: {self.owner}' if self.owner else str(prefix))

    def with_texts(self, text):
        """Copy with text(label) for every item label of its steps (MemoryEstimate.with_bounded_fill)."""
        return replace(self, steps=tuple(replace(
            step, creates=tuple(replace(held, label=text(held.label)) for held in step.creates),
            again=tuple(map(text, step.again))) for step in self.steps))

    def with_items(self, labels):
        """Copy without the created items whose label is not in `labels` (zero-byte items an estimate drops)."""
        labels = set(labels)
        return replace(self, steps=tuple(replace(step, creates=tuple(held for held in step.creates
                                                                     if held.label in labels),
                                                 again=tuple(label for label in step.again if label in labels))
                                         for step in self.steps))
