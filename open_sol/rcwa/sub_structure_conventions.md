# open_sol/rcwa — conventions & gotchas

Read all of it. Root rules: `structure_conventions.md`. The formulas are in the module headers: fourier (coefficients,
factorisation rules), smatrix (modes, recursion), stack (geometry, angles, batching), results (axes, s / p basis,
reference planes).

## Scope
- A scripting API on plain numbers. An importer of model geometry would be a module of the model layer, never an import
  of model here (contracts `rcwa_pure`, `rcwa_module_level`).
- Host numpy only: cupy has no general (non-Hermitian) eig, and the problems per layer are small and dense (2 nh up to
  about 2000). The cost is O((2 nh)^3) per patterned layer and angle.
- Not built: oblique lattices, anisotropic layers (the eps_xy of a `Convolution` comes from the normal-vector rule
  only).

## Rules
- The API speaks exp(+j omega t) (lossy Im eps < 0, Im kz <= 0), the solver exp(-i omega t). Every permittivity enters
  through `media.internal_permittivity`; every returned complex number is conjugated once, in `Stack.solve` or
  `Stack.fields`. A new output conjugates there, never inside smatrix or fourier.
- r_p has the H-continuity sign: r_p = -r_s at normal incidence. Transmitted amplitudes refer to the bottom of the
  stack, so a metasurface phase is the phase at that face.
- Forward amplitudes refer to the top of a layer, backward ones to its bottom, so evanescent orders underflow to 0.
  Never divide by a propagation factor.
- Li's 2D rules need the full range of m and n in the set, so spans come from `Harmonics.max_m` / `max_n`.
- factorization 'normal' (2D): the normal field comes from the raster of each wavelength alone (`normal_products`), so
  shapes and `add_raster` layers behave alike. n_a n_b must stay real and eps_ab symmetrised, or a lossless layer loses
  its energy balance. A 2D grating uniform along y agrees with the 1D one only in the limit of many orders (n fades out
  between the walls), unlike 'li'. Slits much narrower than the blur beside other walls fade to Laurent's rule.
- The raster size and the number of harmonics are independent (exact coefficients of the staircase). Sub-cell averaging
  is arithmetic in eps; Li's inverse rule then acts on the averaged cells.
- The superstrate counts as lossless everywhere, because the incident flux is defined there: with an accepted or
  overridden loss or gain its real permittivity is used.
- `Medium.absorption_gap` says what the absorption of a medium lacks; a solve warns once per medium. `constant` takes a
  real number as "not given" and a complex one (2.1 + 0j) as meant: convert with complex() only after that test.
- Repeated Layer objects share their modes within an angle batch: append the same object, not a copy.

## Self-tests
- `selftests._airy` is written independently of `smatrix` (own Fresnel recursion): keep it so.
