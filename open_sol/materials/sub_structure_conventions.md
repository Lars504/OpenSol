# open_sol/materials — conventions & gotchas

Read the first two sections always, then the section of your kind of data (`grep '^#'`). Root rules:
`structure_conventions.md`. The library is data: one file per entry (its variants with it), `REGISTRY` in
`__init__`, the record types and the rules they enforce in `_base`.

## Every entry
- `description` holds provenance, validity range and caveats, never values that stand in the dicts or poles, so that a
  corrected value needs no edit of the text. Permittivities in it use exp(+j omega t) (lossy: Im < 0).
- Values marked as unverified (in a description or in `crystal_tensors.CRYSTALS`) are checked against the cited source
  before anyone relies on their digits. An assumed value or one quoted from memory is marked as such.
- Leave a property out rather than guess it, and say in the description what is missing. No mean over a class: package
  polymers and solders are one named product or data set at one stated condition.
- Existing models read the plain entry. Data for another wavelength, frequency range or temperature goes into an entry
  of its own (`water_532nm`, `water_microwave`, `germanium_4um`), never into the plain one.
- A thermal dict holds k, rho and cp_ together or does not exist: without k a material does not conduct in heat, and a
  partial dict would hide that. Where k or cp has no source, rho and alpha stand in the mechanical dict.
- youngs_modulus stands with poisson_ratio. The self-test library_elastic_data checks both rules for every entry.
- A law of temperature is a `heat_T` expression in the description for the user to write (conductivity, E(T)), not a
  property. Exceptions with properties of their own: the laws of drift_diffusion, the Curie data of magnets and the
  `resistivity_temperature_coefficient` of metals (at 20 C), which only heat's current_heating feature reads.
- Room-temperature k and cp are wrong by orders of magnitude near 1 K. Low-temperature laws are functions with a range
  in `cryogenic_solids.py`, never in the plain entries; the description of the entry shows them as `heat_T` expressions
  made from the same coefficients (`polynomial_text`).

## Variants (sub-materials: another process, product, doping, wavelength range)
- A variant is an entry with a plain name of its own, `<parent>_<what it is>`: library names become material names,
  which are identifiers, so no `/`. `variant_of` names the parent, `variant` holds the few words that lists show after
  the name. One level only, checked at import. Name it by what it is (`_annealed`), never by `_lossy`.
- To add one: `variant(PARENT, name, difference, description, summary, optical=dict(...))` below the parent in its file,
  then `REGISTRY` and `__all__`. Give only what differs, the rest comes from the parent at import. The description says
  what differs, at which condition, from which source, with uncertainty and validity. An entry whose data are its own
  (`water_532nm`, the dispersive ones) sets the two fields by hand.
- Absorption is `sigma_e`, computed at import from the number of the source (`absorption_conductivity` with
  `decibel_per_metre`, `extinction_absorption` or `quality_factor_absorption`). The plain entry holds the lowest
  absorption found measured in good material (the text says bulk or film, and "at most" for a limit), worse processes
  are variants. No source opened: leave it unset, never 0 and never the value of a similar material. Measured on a
  device: say what surfaces, cladding or scattering add, or leave it out. Add its alpha to `_VARIANT_ABSORPTION` or
  `_PLAIN_ABSORPTION` in `selftests`.
- It holds at `Material.absorption_wavelength` (default 1.55 um) within `ABSORPTION_WAVELENGTH_TOLERANCE`; a solver used
  elsewhere warns (`absorption_range_text`). A solver that takes library names asks `absorption_gap_text`.
- A formula table (k = 0 throughout) says nothing about loss: whoever reads it adds the sigma_e of the entry
  (`table_without_absorption`). A table with k replaces it. A variant with absorption has `nk_table=None`: an nk_fit
  refuses and names the parent and sigma_e.
- Code that compares a library name with a fixed string ('air', 'helium_4') asks `base_entry(name)`, so that a variant
  counts as its parent. Lists use `library_order()`. `variants_with(name, property)` finds the relatives that set one.

## How the data reach a model (`effective_material_data`)
- One merged dict holds the data for every physics, precedence library < crystal < properties of the user. The builder
  ignores names that no physics of the model reads, and validation warns only for those set by the user.
- Definition code never loops over `effective_material_data` itself. It takes `definition_helpers.merged_materials`
  (validate callbacks), `spec_merged_materials` (estimators), `selected_material_data` or `selected_material_sets`: they
  list a material that does not resolve as None, and each caller decides what it may be.
- Merged properties hold tables (lists of rows) beside floats: a new reader handles both.
- Properties that only a coupling reads (`seebeck`, `curie_temperature`, `pi_11` / `pi_12` / `pi_44`, `gauge_factor`)
  allocate their arrays there, so adding one to an entry changes no other model.
- `nonlinear` and `strength` are never model properties: only a feature that asks for 'material' reads them.

## Optical data (index_formulas.py, nk_data.py, dispersive.py)
- An `optical` dict holds the values at 1.55 um, or at the wavelength in the name of the entry. `ingaasp_gap_1100nm` and
  `_1300nm` name the wavelength of the gap, their data hold at 1.55 um. A model at another wavelength sets eps_r /
  sigma_e itself or uses an `nk_fit`.
- Library Drude poles are near-infrared fits, never far-infrared or DC ones, which underestimate the near-infrared loss
  2 to 3 times. sigma_dc stays separate.
- An optical value is computed at import from its formula (`formula.permittivity`) or table (`NkTable.optical`), never
  typed. The entry joins `INDEX_FORMULAS`, and a new set of coefficients gets an independent reference index in
  `_INDEX_REFERENCES` of physics/em/selftests_material_fit, which catches a wrong digit.
- A table holds the rows of its source unchanged. Rows known to be unphysical are left out, with the reason at the
  table.
- Uniaxial entries (`*_z_cut`, eps_zz = n_e^2) carry no nk_table: nk_fit drops the whole optical dict, so a table would
  make them isotropic without a word. Their dispersive entry has one set of poles per axis (`AxisPole`).
- A cut is named for a top view: the optic axis of a `*_z_cut` entry is model z, which in a cross-section (em_modes)
  runs along the guide. A `*_z_cut_cross_section` entry holds the same film with the axis along y; `*_x_cut`
  serves both.
- Never a second entry of a crystal at another wavelength: one dispersive entry serves pump and harmonic, from one
  source (4e-4 between two sources already move a poling period by 0.2 %).
- An undamped pole has gamma exactly 0: only then do the frequency-domain solvers count it as permittivity in subpixel
  smoothing and index couplings (`physics/em/undamped_poles.py`).
- A dispersive entry stands beside the plain one, joins `DISPERSIVE_FORMULAS` (not `INDEX_FORMULAS`: its eps_r is only
  the part under the poles; `{axis: formula}` for a crystal), and gets bounds and reference numbers in
  `materials.selftests`. `dispersive_entry` finds it by its name, `<plain entry>_dispersive` (without an ending such as
  `_1064nm`), for the one-wavelength index warning (`definition_common._index_elsewhere`), which reads any entry's
  source through `permittivity_source`. The rules for its poles are in the header of `dispersive.py`.

## Nonlinear data and strengths
- Each record holds one source at one wavelength or condition, with uncertainty and reference, never a mean of sources.
- `optic_axis` is set exactly when the optical dict is uniaxial, `half_gap_wavelength` when it is a direct-gap
  semiconductor: data from one side of the two-photon edge are then refused on the other.
- Signs of d follow the class form of `physics.nlfd.tensors.CRYSTAL_CLASSES`. A sign the source did not measure is said
  in `uncertainty`. nlfd_library_data checks every entry.
- The tensile strength of a brittle film is its mean fracture stress in one test. Creep and viscoplasticity do not
  belong in `StrengthData`.

## Crystals (crystal_tensors.py: conventions in its header)
- A 3D model needs `'plane': 'full'` written out, the default is 'sagittal' (2D).
- 'full' sets the Pockels rows by field group and the optical off-diagonals only when they are non-zero, because a set
  property allocates the arrays of its group.
- `materials/__init__` detects crystal entries itself and imports crystal_tensors only to expand one, so that an edit
  there reruns only the self-tests of crystal models. Keep it so.
- A new class needs its names in the four `_*_NAMES` dicts, its branches in the `*_voigt` functions and its generators
  in `coupling.selftests_piezo._CLASS_OPERATIONS`. A new crystal needs a label in
  `app_state.material_form.CRYSTAL_LABELS`.
- Crystals without piezoelectricity use class 'm-3m'. Cubic wafers with x along <110>: euler_deg (45, 0, 0) for (100),
  (45, 54.7356, 0) for (111).
- An entry whose isotropic constants are the Hill average of a crystal joins `_AVERAGED` in `materials.selftests`.
- Orthotropic laminates hold the c_ij of one orientation, derived in code from the engineering constants (`fr4._board`),
  one entry per thickness axis.

## Electrical data
- eps_dc and sigma_dc are the static values: every potential type but electric_currents_ac reads them so. Dispersion at
  low frequency (relaxation_*, drude_tau ...) stands beside them in a regime entry, never in the optical `poles`; the
  transient type refuses it.
- Ferroelectric data (ferro_*) go into an entry of their own: every electric type but electric_currents_transient
  refuses a material with ferro_ps. Its eps_dc is the background beside the hysteresis.
- Semiconductors on InP take electron_affinity from `ingaasp.lattice_matched_affinity`, so that band_edges gets the
  measured offsets, never a tabulated affinity. Ge, GaAs and Si hold vacuum-level values: a junction across families has
  Anderson-rule offsets, a rough estimate only.
- drift_diffusion reads Auger coefficients, saturation velocities and doping mobilities from features: an entry states
  them in its description. Lifetimes stay unset (specific to a device).
- The InGaAs(P) entries have no coefficients of the temperature laws (`varshni_*`, `mobility_*_exponent`), because no
  source was found, and the run refuses them: never fill in those of another alloy.
- The plain `silicon` has no piezoresistive coefficients, because they depend on the doping: `silicon_p_doped` /
  `silicon_n_doped` hold them.

## Films and helium
- `alpha_vdw` [m^5/s^2]: mu = -alpha_vdw / h^3 per mass. Papers use other conventions (K layers^3, K Angstrom^3, Hamaker
  constant): convert first, as in `silica.py`. An entry derived from another passes its film dict on.
- `helium_4` is the liquid at 1 K, without a thermal dict because no conductivity exists. Its temperature laws are in
  `physics/superfluid/helium_data.py`: a change there keeps the entry in step (case library_film_data).

## Tables and their opt-outs (`_base.TABLE_KINDS`)
- A kind fixes axes, units, the rule of its consumer and the model property its rows feed. A new interpolation or
  extrapolation joins `TABLE_INTERPOLATIONS` / `TABLE_EXTRAPOLATIONS` only when the consumer implements it.
- A type that reads the material but ignores the curve warns or refuses.
- Two names are literals here and in `physics.magnetic.materials`, because this package does not import that one:
  `bh_curve` (`BH_CURVE_PROPERTY`) and `use_library_curve` (`USE_LIBRARY_CURVE_PROPERTY`). A rename edits both.
- An opt-out set to False drops the rows in the merge and never reaches merged properties: no consumer tests the flag,
  it only sees the table missing. Code that takes a Material past `effective_material_data` uses `library_properties`.
- The opt-out is a 'bool' Param without expands_to, declared by every type that reads or warns about the curve. The
  schema allows that for such opt-outs only.

## Magnetic entries
- An entry with a B-H table keeps its mu_dc, about the secant of the first table row (within 2 %): the linear types and
  AC without a curve use it. It has no saturation_polarization, because validation refuses both in one material.
- B-H tables start at (0, 0), have 10 to 25 rows, rise with a slope of at least mu0 and end at 1.5 mu0 or less, because
  the solver goes on with mu0 beyond the last row. The reference says 'typical datasheet values, representative' and
  'saturation polarisation ~<J> T' in these words: magnetic_library_bh_curves parses the number and checks every entry
  with a table, without registration.
- Permanent magnets hold no remanence. remanence_x / _y carry the direction of the model, so a library value would add
  silently to the other component of the user: B_r stands in the description.
- They do hold magnet_coercivity, so a model without a remanence fails the check of the magnet law on purpose. Types
  without that law refuse or warn (`definition_magnets.library_magnet_note`); magnet_coercivity 0 is the opt-out.
- The sigma_dc of a magnet makes it an eddy-current region in the AC and transient types.
- `curie_temperature` 0 on the material is the opt-out of the Curie law; the values of steels and ferrites are typical
  and unverified.
