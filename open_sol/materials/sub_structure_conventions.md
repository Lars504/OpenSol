# open_sol/materials — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Library material data.

- `description` holds provenance, validity range and caveats, never values held in the property dicts / poles
  (describe prints those), so a data fix needs no prose edit. Complex permittivities in descriptions use the
  exp(+j omega t) sign (lossy: Im < 0). Values marked unverified there (or in `crystal_tensors.CRYSTALS`) are checked
  against the cited source before anyone relies on their digits.
- Library `optical` dicts hold 1.55 um values: a model at another wavelength overrides eps_r / sigma_e (or uses an
  `nk_fit` entry where the material has an `nk_table`). Library Drude poles are optical (near-IR) fits, never far-IR /
  DC ones (those underestimate the near-IR loss 2-3x; sigma_dc stays separate).
- The one exception: an entry named for its wavelength (`water_532nm`, `germanium_4um`: germanium absorbs at 1.55 um)
  holds its optical data at that wavelength. Data for another wavelength or regime (GHz moduli of water) goes into such
  a new entry, never into the plain one (`water`): existing models and examples read the plain entry's values.
  Absorbing entries of this kind (`indium_phosphide_633nm`, `rutile_extraordinary_350nm`, `in89_ga11_as24_p76_980nm`)
  take their optical dict from `NkTable.optical_at(wavelength)`, never typed values; their tables hold only rows where
  the source's k is physical (cut at the gap or where the source sets k = 0), so an nk_fit or table read outside
  raises.
- Formula-backed entries (`index_formulas.IndexFormula`: Sellmeier / custom n^2 with source and validity range,
  ValueError outside it): the optical value is `formula.permittivity(wavelength)` evaluated at import, never a typed
  copy, and the entry joins `INDEX_FORMULAS` (materials `__init__`), which the self-test em_library_index_formulas
  (physics/em/selftests_material_fit) checks against the entry and its table; a new coefficient set also gets an
  independent reference index in `_INDEX_REFERENCES` there (catches transcription typos). Its `nk_table()` spans
  exactly the validity range, so nk_fit refuses a fit range outside it. Coefficients not checked against the primary
  source say so in the description (AlN, PMMA).
- Uniaxial entries (optic axis along z: `*_z_cut`, eps_r = n_o^2, eps_zz = n_e^2) carry no nk_table: nk_fit drops the
  whole library optical dict, eps_zz included, so a table would silently make them isotropic.
- A thermal dict always holds k, rho and cp_ together (or there is none): a material without k does not conduct in
  heat, which a partial dict would hide. Mechanical: youngs_modulus with poisson_ratio. Leave a property out rather
  than guess it (the description says what is missing).
- A library material carries data for every physics in one merged dict (`model_properties`; crystal and nk_fit
  entries expanded by `effective_material_data`, precedence library < crystal < user properties): the builder ignores
  names no physics of the model reads, and validation warns only for user-set ones, never library-merged or
  crystal-expanded ones. Definition code reading the merged data goes through `definition_helpers.merged_materials`
  (validate callbacks, kept on the context) / `spec_merged_materials` (estimators) / `selected_material_data` /
  `selected_material_sets` (the builder's merge; one except policy, `MATERIAL_MERGE_ERRORS`: an unresolved material
  is listed with None, reported at the material, and each caller decides what it may be), never its own
  `effective_material_data` loop.
- Crystal entries: conventions (Voigt, Nye optics, SAW Euler angles, model axes per plane) in the `crystal_tensors`
  header comment; a 3D model needs `'plane': 'full'` written out, 2D defaults to 'sagittal' (validation
  `_check_crystal_entries`). `materials/__init__` detects crystal entries itself and imports crystal_tensors only to
  expand one, so a crystal_tensors edit reruns only crystal-model selftests (root "Selftest reuse and shared code").
