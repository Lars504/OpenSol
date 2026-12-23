# open_sol/materials — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Library material data.

- `description` holds provenance, validity range and caveats, never values held in the property dicts / poles
  (describe prints those), so a data fix needs no prose edit. Complex permittivities in descriptions use the
  exp(+j omega t) sign (lossy: Im < 0). Values marked unverified there (or in `crystal_tensors.CRYSTALS`) are checked
  against the cited source before anyone relies on their digits.
- Library `optical` dicts hold 1.55 um values: a model at another wavelength overrides eps_r / sigma_e (or uses an
  `nk_fit` entry where the material has an `nk_table`). Library Drude poles are optical (near-IR) fits, never far-IR /
  DC ones (those underestimate the near-IR loss 2-3x; sigma_dc stays separate).
- The one exception: an entry named for its wavelength (`water_532nm`, `germanium_4um`, `kdp_z_cut_1064nm`,
  `zinc_germanium_phosphide_z_cut_4um`; the plain `germanium` holds the
  absorbing 1.55 um data) holds its optical data at that wavelength (`ingaasp_gap_1100nm` / `_1300nm` name the GAP
  wavelength of the alloy, not this: optical data at 1.55 um). Data for another wavelength or regime (GHz moduli of
  water) goes into such a new entry, never into the plain one (`water`): existing models and examples read the plain
  entry's values.
- Low-frequency dielectric dispersion (electric_currents_ac only) is electrical-dict data: eps_dc / sigma_dc stay the
  static values and the relaxation_* / drude_tau / eps_dc_loss / pole-table properties sit beside them (never the
  em `poles`, which are optical fits). It goes into a regime entry (`water_microwave`), never the plain one: every
  other potential type reads eps_dc as the static value and the transient type refuses the dispersion properties.
- Ferroelectric hysteresis data (ferro_* in the electrical dict, `pzt_ferroelectric`) goes into its own entry, never
  a plain dielectric one: every electric type but electric_currents_transient refuses a selected material with
  ferro_ps, and eps_dc there is the background permittivity beside the hysteresis.
- Formula-backed entries (`index_formulas.IndexFormula`: Sellmeier / custom n^2 with source and validity range,
  refused outside it unless `index(wavelength, model_check)` overrides it): the optical value is `formula.permittivity(wavelength)` evaluated at import, never a typed
  copy, and the entry joins `INDEX_FORMULAS` (materials `__init__`), which the self-test em_library_index_formulas
  (physics/em/selftests_material_fit) checks against the entry and its table; a new coefficient set also gets an
  independent reference index in `_INDEX_REFERENCES` there (catches transcription typos). Its `nk_table()` spans
  exactly the validity range, so nk_fit refuses a fit range outside it. Coefficients not checked against the primary
  source say so in the description (AlN, PMMA).
- An undamped pole must have gamma exactly 0 (not a small one): only then do the frequency-domain solvers count it as
  permittivity in subpixel smoothing and index couplings (`physics/em/undamped_poles.py`).
- Dispersive entries (`dispersive.py`: `silicon_dispersive`, `silica_dispersive`, `silicon_nitride_dispersive`) stand
  beside the plain ones, which keep their single 1.55 um index (existing models read it). Their poles are undamped
  (Im eps exactly 0) and follow from the formula coefficients in closed form at import, never from a fit or typed
  copies; the formula joins `DISPERSIVE_FORMULAS` (not `INDEX_FORMULAS`: eps_r is only the part under the poles) and
  its `nk_table()` is the entry's table. `materials.selftests.check_dispersive_materials` (case
  library_dispersive_materials) needs bounds and independent reference numbers for a new entry; its keys are the names
  in `DISPERSIVE_FORMULAS`. Rules for the poles: eps_inf >= 1, every strength >= 0, no resonance in or next to the
  transparent range (an undamped one rings in a broadband FDTD pulse), as few and as slow ultraviolet resonances as the
  accuracy allows (they set the FDTD step limit), a term resonant far above the wavelengths as a Drude pole (as a
  Lorentz pole its delta_eps enters the static index of the mesh checks).
- Poles are isotropic, so a uniaxial material (lithium niobate, AlN, sapphire, ...) cannot get a dispersive entry:
  n_o and n_e disperse differently. Its models set the index of their wavelength.
- Absorbing table entries (`germanium`, `in53_ga47_as`): the optical dict is `NkTable.optical(REFERENCE_WAVELENGTH)`
  evaluated at import (eps_r = n^2 - k^2, sigma_e = 2 n k omega eps0, linear between rows), never a typed copy; a table
  holds the source's rows unchanged (rows known to be unphysical are left out, with the reason at the table).
- Semiconductors on InP (`indium_phosphide`, `in53_ga47_as`, `ingaasp_*`): every electron_affinity comes from
  `ingaasp.lattice_matched_affinity` (InP's plus 0.39 of the gap difference, Forrest 1984), so band_edges gets the
  measured offsets; never a tabulated affinity of the alloy. The affinities of other families (Ge, GaAs, Si) are
  vacuum-level values: a junction across families has Anderson-rule offsets, a rough estimate only.
- drift_diffusion reads Auger coefficients, saturation velocities and doping-mobility parameters from features, not
  from materials: an entry states them in its description. Lifetimes stay unset (device-specific).
- Temperature-law coefficients (`varshni_a` / `_b`, `mobility_n_exponent` / `_p_exponent`; drift_diffusion
  temperature_laws) sit in the electrical dict of Si, Ge, GaAs and InP. The InGaAs(P) entries have none (no source
  found): the run refuses them until the user sets all four; never fill them with another alloy's.
- Uniaxial entries (optic axis along z: `*_z_cut`, eps_r = n_o^2, eps_zz = n_e^2) carry no nk_table: nk_fit drops the
  whole library optical dict, eps_zz included, so a table would silently make them isotropic.
- A thermal dict always holds k, rho and cp_ together (or there is none): a material without k does not conduct in
  heat, which a partial dict would hide. Mechanical: youngs_modulus with poisson_ratio. Leave a property out rather
  than guess it (the description says what is missing). Where k or cp has no source, alpha and rho stand in the
  mechanical dict (`underfill_capillary`, `polysilicon`, `fr4_board_*`): all dicts merge into one.
- `film` dict: `alpha_vdw` [m^5/s^2] of a solid (helium-4 film on it: mu = -alpha_vdw / h^3 per mass) and
  `surface_tension` [N/m] of a liquid. Conventions differ between papers (K layers^3, K Angstrom^3, Hamaker constant):
  the conversions stand in `silica.py`; convert before entering a number. An entry derived from another passes the
  dict on (dispersive, doped). Solids without a sourced value (gold, sapphire, MgF2, nitride) have none.
- `helium_4` holds the bulk liquid at 1 K and no thermal dict (no conductivity exists): its temperature-dependent data
  are the functions of `physics/superfluid/helium_data.py` (0-2.17 K); a change there must keep the entry in step (case
  library_film_data, `materials.selftests.check_film_data`, which imports that module inside the function).
- Thermal data of the solids are room-temperature values: near 1 K k and cp are wrong by orders of magnitude. Laws for
  low temperature go into `cryogenic_solids.py` as functions with a range (used through a `heat_T` expression or a
  number of the user), never into the plain entries.
- Package polymers and solders scatter by product and process: an entry is one named product or data set at one stated
  condition, never a mean of a class, and its description says so. E(T) is a `heat_T` expression in the description
  for the user to write, not a property. An assumed value (a typical Poisson ratio) or one quoted from memory is
  marked as such in the description.
- Strengths (`Material.strength`: `StrengthData` = yield / tensile / compressive [Pa] of one source with condition,
  uncertainty and reference, all required) are never a model property: only a safety_factor feature with strength
  'material' reads them, so an entry can gain them without changing a model. Tensile of a brittle film = its mean
  fracture stress in one test. Laws beyond the strengths (creep, viscoplasticity) do not belong in this record.
- Orthotropic laminates hold the c_ij of one orientation, derived in code from the engineering constants (`fr4._board`),
  one entry per thickness axis (`fr4_board_z` / `_y`).
- `library_elastic_data` (`materials.selftests.check_elastic_and_strength_data`) checks every crystal and entry; a new
  entry with the Hill average of a crystal joins `_AVERAGED`.
- A library material carries data for every physics in one merged dict (`model_properties`; crystal and nk_fit
  entries expanded by `effective_material_data`, precedence library < crystal < user properties): the builder ignores
  names no physics of the model reads, and validation warns only for user-set ones, never library-merged or
  crystal-expanded ones. Definition code reading the merged data goes through `definition_helpers.merged_materials`
  (validate callbacks, kept on the context) / `spec_merged_materials` (estimators) / `selected_material_data` /
  `selected_material_sets` (the builder's merge; one except policy, `MATERIAL_MERGE_ERRORS`: an unresolved material
  is listed with None, reported at the material, and each caller decides what it may be), never its own
  `effective_material_data` loop.
- Nonlinear optical data (`Material.nonlinear`: `NonlinearData` of `SecondOrderData` = class and d_il, `ThirdOrderData`
  = n2, tpa_beta, `RamanData` = a glass's fraction and times or a crystal's gain and line) are never a
  model property: only a medium that asks for 'material' reads them
  (`physics/em/library_nonlinear`), so an entry can gain them without changing a model. Each holds one source at one
  wavelength with its uncertainty and reference (required), never a mean of sources; no data rather than a guess. An
  entry gets `optic_axis` exactly when its optical dict is uniaxial, `half_gap_wavelength` when it is a direct-gap
  semiconductor (data on one side of the two-photon edge are refused on the other). d signs follow the class form of
  `physics.nlfd.tensors.CRYSTAL_CLASSES`; a sign the source did not measure is said in `uncertainty`. nlfd_library_data
  checks every entry (class, sizes, index, optic axis): no registration.
- Crystal entries: conventions (Voigt, Nye optics, SAW Euler angles, model axes per plane) in the `crystal_tensors`
  header comment; a 3D model needs `'plane': 'full'` written out, 2D defaults to 'sagittal' (validation
  `_check_crystal_entries`). 'full' sets the Pockels rows 1-3 by field column group (`FULL_POCKELS_PROPERTIES`: x / y,
  z), each only when non-zero, since a set property allocates its group's arrays; likewise the optical off-diagonals
  of the optional key `refractive_index` (user-given principal indices at the model wavelength; without it an entry
  sets no optical index). `materials/__init__` detects crystal
  entries itself and imports crystal_tensors only to expand one, so a crystal_tensors edit reruns only crystal-model
  selftests (root "Selftest reuse and shared code").
- Crystal entries serve non-piezoelectric crystals too (class 'm-3m': silicon, germanium; piezo entries written as 0).
  A new class needs its names in the four `_*_NAMES` dicts, its branches in the `*_voigt` functions and its generators
  in `coupling.selftests_piezo._CLASS_OPERATIONS`; a new crystal a label in `app_state.material_form.CRYSTAL_LABELS`.
  Cubic wafers with x along <110>: euler_deg (45, 0, 0) for (100), (45, 54.7356, 0) for (111).
- Tabulated curves (`Material.tables`, {`TABLE_KINDS` key: `MaterialTable`}, built with `MaterialTable.of_kind`):
  a kind fixes the axes, units, interpolation / extrapolation (what its consumer implements: a table cannot declare
  another) and the model property its rows feed; `model_properties()` puts the rows there ('B-H' -> `bh_curve`
  [[H, B], ...]), so the library merge carries them to every physics like a user-set table (a set property replaces
  the library rows; None keeps them). Consumers of `model_properties()` / merged properties meet lists beside
  floats (placeholders, describe, finite checks). The kind's property name is a literal in `_base` (materials imports
  no physics.magnetic): a rename of `BH_CURVE_PROPERTY` edits both. A new kind adds its TABLE_KINDS entry, its rules to
  `TABLE_INTERPOLATIONS` / `TABLE_EXTRAPOLATIONS` only when its consumer implements them, and the consumer's warning
  or refusal for types that read the material but ignore the curve.
- Table opt-outs: each kind names a bool `opt_out_property` (B-H: `use_library_curve`, a literal both here and in
  `physics.magnetic.materials.USE_LIBRARY_CURVE_PROPERTY`); False drops the library rows in the merge
  (`TABLE_OPT_OUTS`, `dropped_library_tables`, `library_properties`), and the directive itself never reaches merged
  properties, so consumers only see the table missing (no consumer tests the flag). It is a 'bool' material Param
  without expands_to (the schema allows exactly 'table' and 'bool' without one) declared by every type that reads or
  warns about the curve; the model layer may not import materials in schema, so a new bool material property must be
  such an opt-out. Merge sites that bypass `effective_material_data` (`Simulation.add_material` with a Material
  object, GUI placeholders) go through `library_properties`. Validation warns for an opt-out without that library
  table; the magnetic messages point at it through `definition_magnets.library_curve_note`.
- A library entry with a B-H table keeps its mu_dc (initial permeability, in the `magnetic` dict: within 2 % of the
  secant of the first table row; the linear types and AC 'none' use it) and no saturation_polarization (validation
  refuses both curves in one material); magnetostatics warns about mu_dc beside a bh_curve only when the user set it.
  B-H tables of library entries start at (0, 0), stay 10-25 rows, rise with every segment slope >= mu0 (magnetisation
  never decreasing) and end where the slope is <= 1.5 mu0 (the solver extrapolates with mu0 beyond the last row);
  their reference says 'typical datasheet values, representative' (no measured product curves) and states the
  saturation polarisation as 'saturation polarisation ~<J> T', within 2 % of B_n - mu0 H_n of the last row. The
  self-test magnetic_library_bh_curves (`physics/magnetic/selftests_library_curves.py`, no run) checks every entry
  with a 'B-H' table against these rules, the model's bh_curve rules and the solvers' curve / energy functions: a new
  entry needs no registration. The GUI property forms (both) show a library table as
  'N-row table  (library)' before the columns (`app_state.material_form.table_placeholder`) and a bool directive as a
  check box showing its default when unset (`bool_property_value`).
- `seebeck` (electrical dict, V/K) is read only with heat_currents_seebeck (its array is allocated by the coupling),
  so adding it to an entry changes no other model.
- The library has no temperature coefficient of conductivity: conductor entries state theirs in the description as a
  sigma_dc(heat_T) expression for the user to write (the magnets' remanence / coercivity coefficients are Curie-law
  properties, below).
- `curie_temperature` (magnetic dict, K) of the soft steels / ferrites is read only with heat_magnetic_curie (its
  arrays are allocated by the coupling); the values are typical, unverified (the description says so). The
  H-formulation types and magnetostrictive_vibration warn for it (no Curie law there); curie_temperature 0 on the
  material is the opt-out.
- Permanent magnets (`ndfeb_n42`, `smco_2_17`) hold no remanence: remanence_x / _y carry the model's direction, so a
  library value would add silently to a user's other component; B_r stands in the description and the model sets
  both components. They do hold magnet_coercivity (the nonlinear magnet law), so a model selecting one without a
  remanence fails the magnet-law check (loudly, by design), and tensor-mesh magnetostatics / the periodic steady state
  refuse it: their messages name the library value and its opt-out, magnet_coercivity 0 on the material
  (`definition_magnets.library_magnet_note`). The magnetic types without the law warn instead (the magnet runs
  linear there; `PhysicsType.ignored_material_properties`, model validate `check_materials`). Their sigma_dc makes the magnet an eddy-current region in the AC /
  transient types. The Curie data (curie_temperature, remanence_ / coercivity_temperature_coefficient) sit in the
  magnetic dict like the soft magnets'.
- `pi_11` / `pi_12` / `pi_44` (cube axes, 1/Pa) and `gauge_factor` (electrical dict) are read only with
  solid_currents_piezoresistive (arrays allocated by the coupling): `silicon_p_doped` / `silicon_n_doped` carry them;
  the plain `silicon` entry (intrinsic, no sigma_dc) does not, since the coefficients depend on the doping type.
