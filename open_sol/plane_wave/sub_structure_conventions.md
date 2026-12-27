# open_sol/plane_wave — conventions & gotchas

Read all of it. Root rules: `structure_conventions.md`. The formulas are in the module headers: operator (waves,
unknowns, masks, shift), crystal (units, tolerance, tensor averaging), gap_design (derivatives, window, metric, steps).

## Scope
- A scripting API on plain numbers. An importer of model geometry would be a module of the model layer, never an import
  of model here (contracts `plane_wave_pure`, `plane_wave_module_level`).
- Lossless, constant permittivity only: everything rests on a Hermitian positive operator. Loss, gain, metals and
  dispersion are refused with a pointer to em_fdfd_3d.
- `operator` imports the backend at module level, so the other modules import it inside functions.

## Rules
- The phase step is exp(-j k . R), so values from coefficients are the forward FFT. A conjugate too many leaves every
  band unchanged (bands of k and -k are equal) and shows only in vectors: test it against an independent matrix.
- Both FFTs are unscaled; the 1 / N sits in the tensor on the device. A new product reads `_tensor`, never the host one.
- Amplitudes belong to the basis e1, e2 of their k. Between two k they go through h_G (`carried`); at k = 0 the first
  two bands are the constant fields along x and y.
- `PlaneWaveOperator` works in units of 1 / L^2 and adds the shift; `crystal` takes both out again. Everything public is
  in SI units.
- The launch buffer is shared: `_curl_values` is valid until the next product.
- k_points are coordinates along b1, b2, b3. An axis of one cell has no G, so its k does not fold back.
- A new array on the device changes `operator.memory_bytes` in the same edit.

## Gap design (`gap_design`)
- Derivatives come from `operator.curl_values` with the factor -j (units of 1 / L), never from `curl_fields` per k: that
  builds an operator and its FFT plans each time. The model works on omega L / c0, so its matrix is
  dK_ij / (w_i + w_j), not dK_ij.
- `bands(start_vectors=...)` is for the same lattice, grid and k_points only (same basis e1, e2). A band of another
  symmetry can be missed by carried vectors: a result ends with a solve from scratch.
- The irreducible k_points are enough only for a design tied to that symmetry (`symmetry_map`, whose origin is the
  centre of cell (0, 0, 0), as in `operator`; `averaged_inverse_eps` counts from the corner of that cell).
- On a coarse grid the plane waves are not symmetric about a k on the zone boundary (m runs to the same limits as at k =
  0), so bands degenerate by symmetry split a little there. A test of an exact degeneracy uses k = 0.
