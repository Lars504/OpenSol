# open_sol/rcwa — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Gotchas of the RCWA package only; the formulas live
in each module's header (fourier: coefficients and factorisation rules; smatrix: mode fields, S-matrix recursion;
stack: geometry, angles, batching; workers: threads, BLAS limit; results: axes, s / p basis, amplitude reference
planes).

## Scope
- A scripting API on plain numbers (like `circuit` / `quantum`): no physics type, no study, no model geometry. A
  Stack is built in Python (`add_layer` / `add_pattern` / `add_raster` / `append`); a model-geometry importer would be a
  seam module of its own (model layer), never an import of model from rcwa (contracts `rcwa_pure`,
  `rcwa_module_level`).
- Host numpy / dense LAPACK only. No cupy path: cupy has no general (non-Hermitian) eig, and the per-layer problems are
  small and dense (2 nh <~ 2000). The cost is O((2 nh)^3) per patterned layer and angle (eig + two inverses + the star
  products); uniform layers and the half spaces are analytic.
- Rectangular lattices only (no oblique lattice); isotropic layers only (anisotropic library entries raise); no
  normal-vector factorisation (curved walls are staircased by the raster and get Li's aligned-wall rules).

## Conventions
- API in the package exp(+j omega t) convention (lossy Im eps < 0; returned amplitudes, Jones matrices, fields, kz
  with Im <= 0). The solver works in exp(-i omega t): every permittivity enters through
  `media.internal_permittivity` (conjugate; gain refused) and every returned complex number is conjugated once, in
  `Stack.solve` / `Stack.fields`. Efficiencies, k_x / k_y and directions are the same in both. A new output conjugates
  at that one place, never inside smatrix / fourier.
- Angles in degrees at the API (`theta_deg` in [0, 90), `phi_deg`); order (m, n) has k_x = k_x0 + 2 pi m / Px,
  k_y = k_y0 + 2 pi n / Py. The unit cell is centred on the origin: raster cell i covers [-P/2 + i P/N, -P/2 + (i+1)
  P/N); field coordinates use the same origin.
- The s / p basis of every wave is s = z x k / |z x k| (the incident s for an order at |k_par| = 0), p = s x k / (k0 n):
  r_p of a bare interface = (n2 cos1 - n1 cos2) / (n2 cos1 + n1 cos2), r_p = -r_s at normal incidence.
- Reflected amplitudes refer to z = 0, transmitted ones to z = total thickness (a metasurface phase is therefore the
  phase at the stack's bottom face).

## Numerics
- Convolution coefficients are the exact Fourier coefficients of the piecewise-constant raster (DFT x phase x sinc),
  so the raster size and the harmonic count are independent (no aliasing); a raster rectangle aligned with cell edges
  is exact. Sub-cell averaging is arithmetic in eps (Li's inverse rule then acts on the averaged cells).
- Truncation by count keeps every order tied with the last one (symmetric sets, possibly more than the count);
  tuples are maximum orders. Li's 2D rules need the full m range of the set: `Harmonics.max_m / max_n`.
- Forward root: Im q > 0, or q > 0 when Im q is round-off (`smatrix.forward_root`). An order with |k_z| / k0 or
  |q| < 1e-10 (Rayleigh / Wood anomaly; e.g. wavelength = period at normal incidence) raises: nudge the wavelength.
- Forward amplitudes refer to each layer's top and backward ones to its bottom, so no propagation factor exceeds 1
  and evanescent orders underflow to 0 harmlessly; nothing divides by a propagation factor (keep it so).
- A patterned layer whose raster is exactly uniform at a wavelength is solved analytically; a 1D grating at k_y = 0
  splits into TE / TM eigenproblems (`planar`). Repeated Layer objects share their modes within an angle batch.
- The superstrate must be lossless (the incident flux is defined there); a lossy substrate is fine (efficiencies are
  z-fluxes of the tangential fields just below the stack).

## Worker threads
- `Stack.solve` is the only entry point that loops wavelengths (`fields` / `point_solution` take one); its `workers=`
  runs them through `workers.run_in_order` (choice, memory bound, BLAS limit, error order: header and docstrings
  there). Angles are not a task of their own: one wavelength with many angles runs serially, batched.
- `solve_wavelength` (inside `Stack.solve`) writes only row iw of the output arrays, and nothing it calls may keep
  state between wavelengths: no module cache, no in-place write into a `Convolution`, raster or Layer (constant layers
  share theirs between threads), no `warnings.catch_warnings`, no nested parallel loop (it would wait for itself).
- User callables run in `_MediaTable`, before the loop, in the calling thread: code in the loop reads permittivities
  through the `permittivity(medium, wavelength)` it is handed, never `Medium.permittivity`. Work done ahead of the
  loop keeps its exception (`_Attempt`) and raises it where the value is read, so the error of the first failing
  wavelength is the same for every worker count.
- The angle batches are the same for every worker count (`planar` is decided per batch, so another split could change
  round-off): the memory bound lowers the number of workers, never the batch.
- workers > 1 against 1: equal to round-off, since the serial loop keeps the library's BLAS threads; the same bits only
  where one BLAS thread was set anyway and the BLAS does not depend on array alignment (MKL may).
- `_wavelength_cost` counts the matrices and flops of `_solve_batch`: change both together.

## Self-tests
- `rcwa.selftests` holds `check_rcwa_*(add)`; the SelfTestCases (rcwa_thin_film / gratings / factorization / fields /
  workers) live in `model.selftests_rcwa` (rcwa imports no model outside its selftests module). Tolerances and their
  reasons:
  constants at the top of `selftests.py`. The Airy reference there is written independently of `smatrix` (its own
  Fresnel recursion); keep it so.
