# open_sol/plane_wave — conventions & gotchas

Read all of it. Root rules: `structure_conventions.md`. The formulas are in the module headers: operator (waves,
unknowns, masks, shift), crystal (units, tolerance, tensor averaging).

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
