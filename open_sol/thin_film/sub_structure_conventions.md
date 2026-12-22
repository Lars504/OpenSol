# open_sol/thin_film — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Gotchas of the thin-film (transfer-matrix) package
only; the formulas live in each module's header and docstrings.

## Layout and imports
- `stack` (Layer, Stack, media indices, design helpers) <- `tmm` (solver, results, profiles, group delay);
  `analytic` (closed forms) imports neither, so the self-tests compare two independent codes: keep it that way.
- Plain-number package like quantum / circuit: no PhysicsType, study or GUI node; scripts use `open_sol.thin_film`
  (the root `__init__` does not import it). Module level: core.constants, core.model_check and itself only;
  `open_sol.materials` inside functions (contracts `thin_film_pure` / `thin_film_module_level`). Inside the package only
  selftests modules import it (`thin_film_importers`; e.g. an EM self-test using `solve` as the analytic reference of a
  1D em_fdfd slab).

## Conventions
- exp(+j omega t) as the rest of the package: absorbing N = n - j k, Im eps <= 0. An index with Im > 0 is refused
  (gain and the exp(-i omega t) typo n + i k look the same); `nk(n, k)` is the safe spelling.
- Overrides: `solve`, `field_profile`, `group_delay`, `Stack.indices`, `medium_index`, `library_index` and `nk` take
  `model_check` (default SCRIPT_STRICT; pass ModelCheck('warning')). Overridden gain: a coherent layer's result does not
  depend on the sign of its k_z; the substrate takes the outgoing wave (Re k_z > 0, growing: `tmm._solve`); gain in an
  incoherent layer always raises (the intensity recursion would drop the light crossing it).
- k_z branch: Im k_z <= 0, Re k_z >= 0 when real (`tmm.normal_wavenumber`, `analytic.normal_index` are deliberate
  twins). beta = n_ambient sin(angle) is conserved, so the ambient must be lossless (k / n <= SMALL_AMBIENT_LOSS:
  its real index with a warning; refused above and for gain, overridden: also the real index).
- psi = E_y (s) / eta0 H_y (p). r_p is the H_y ratio: r_p = -r_s at normal incidence and Delta = pi for a bare
  transparent substrate below Brewster (ellipsometry convention). t_s / t_p are E ratios (t_p = t_H n_a / n_s with the
  complex substrate index). Reference planes: z = 0 for r, the last interface for t.
- Powers: z fluxes Re(Y)(|A|^2 - |B|^2) + 2 Im(Y) Im(B conj A), Y = k_z (s) or k_z / eps (p), normalised to the
  incident flux. R + T + sum(A) = 1 is an identity of the recursion: a change that breaks it is a bug, not round-off.
  A single decaying wave in a passive medium always has Re(Y) >= 0; Re(Y) = 0 (lossless evanescent) marks a medium
  that carries no power.

## Numerics
- Never multiply transfer matrices: the backward sweep carries Gamma = B / A and the forward sweep A, each layer factor
  exp(-j k_z d) with |.| <= 1, so thick lossy / evanescent layers underflow to 0 (T = 0 exactly), never overflow.
  Profiles evaluate the backward wave from the layer's bottom for the same reason.
- Loops run over layers only; every array is (n_media, n_wavelengths, n_angles). A new output stays vectorised.
- `group_delay` solves 3 x n_wavelengths in one call; the relative step must resolve the narrowest feature, and a
  library material with source 'auto' near its table edge can switch source between the three points (it is refused).

## Incoherent layers
- Incoherent layers split the stack into coherent groups (each solved lit from above and, unless it ends on the
  substrate, from below on the reversed media) and an intensity recursion of the same bounded form. Light from both
  sides adds as intensities in coherent layers of a middle group, and up / down intensities in incoherent layers.
- A group lit from a lossy incoherent layer reports R = |r|^2 - 2 Im(Y) Im(r) / Re(Y) (the interface cross term is
  booked into R) so energy stays exactly conserved; for k << n it equals |r|^2 to O((k / n)^2). Incoherent layers are
  assumed thick: tunnelling across an evanescent one is dropped (attenuation 0 masks the groups it would light).
- Amplitudes (r, t), psi / Delta and group delay need a fully coherent stack (None / raise otherwise).

## Library materials
- `library_index` sources: 'table' (nk_table, linear in wavelength), 'model' (the EM model data: eps_r or Drude eps_inf,
  sigma_e, Drude / Lorentz poles; constant without poles), 'auto' (table if it covers every wavelength, model if it
  covers none, refused when partial). Overridden outside the table: n, k of the nearest table end, never a switch of
  source inside a sweep. An unknown pole model, anisotropy, mu_r != 1 or gyration raises.
- It always runs `effective_material_data` (also for 'table'): that executes materials code, so selftest reuse sees
  the library folder as a dependency (model sub file `_DATA_FOLDER_READERS`). Keep that call.

## Self-tests
- `thin_film.selftests` holds `check_thin_film_*(add)`; the SelfTestCases (thin_film_coherent / incoherent) live in
  `model.selftests_analytic` (thin_film imports no model). Tolerances and their reasons: constants at the top of
  `selftests.py`. Library checks use explicit sources where a future table would change 'auto'.
