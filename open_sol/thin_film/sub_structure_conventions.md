# open_sol/thin_film — conventions & gotchas

Read all of it. Root rules: `structure_conventions.md`. The transfer-matrix solver on plain numbers; formulas and the
rules of `model_check` are in the headers and docstrings, allowed imports in `model/import_contracts.py` (thin_film_*).

## Layout and imports
- `analytic` (closed forms) imports neither `stack` nor `tmm`, so the self-tests compare two independent codes: keep it
  that way. `tmm.normal_wavenumber` and `analytic.normal_index` are deliberate twins.
- Inside the package only selftests modules import thin_film, e.g. an EM self-test with `solve` as reference of a slab.

## Conventions (tmm.py header)
- exp(+j omega t), absorbing N = n - j k. An index with Im > 0 is refused, because gain and the exp(-i omega t) typo n +
  i k look the same; `nk(n, k)` is the safe spelling.
- r_p is the H_y ratio (r_p = -r_s at normal incidence), but t_s and t_p are E ratios. Planes: z = 0 for r, the last
  interface for t.
- R + T + sum(A) = 1 is an identity of the recursion: a change that breaks it is a bug, not round-off.

## Numerics
- Never multiply transfer matrices: the sweeps carry bounded ratios, so thick absorbing or evanescent layers underflow
  to 0 and never overflow. Profiles evaluate the backward wave from the bottom of the layer for the same reason.
- Loops run over layers only, arrays are (n_media, n_wavelengths, n_angles): a new output stays vectorised.

## Incoherent layers
- A group lit from a lossy incoherent layer reports R = |r|^2 - 2 Im(Y) Im(r) / Re(Y): the cross term at the interface
  belongs to R. Plain |r|^2 breaks the energy balance.
- An incoherent layer is taken as thick: tunnelling across an evanescent one is dropped.
- Light from both sides adds as intensities, in the incoherent layers and in the coherent layers between them.
- Gain in an incoherent layer raises, also when overridden: the intensity recursion would lose the light crossing it.

## Library materials (`stack.library_index`)
- It always runs `effective_material_data`, also for 'table'. Keep that call: it executes materials code, so selftest
  reuse sees the library folder as a dependency (`model.selftest_cache._DATA_FOLDER_READERS`).
- Media without an absorption that holds warn: a real number, a library entry without one or off its wavelength. A
  complex number, as `nk(n, 0)` gives, is quiet. Of the ambient only the real part counts, so it never warns of that.
- Overridden outside a table: n, k of its nearest end, never a switch of the source inside a sweep.
- Self-tests of library indices name the source: a table added later would change 'auto'.
