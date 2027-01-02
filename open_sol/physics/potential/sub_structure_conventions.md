# open_sol/physics/potential — conventions & gotchas

Read the first section always, then those of the files you touch (`grep '^#'`). Methods, equations and signs are in the
module headers and docstrings, what a feature or setting does in its help text; here is only what spans files.
Elsewhere: core sub file "DiffusionSystem", "Coordinate metric", "Damped iteration" (Newton loop of rectangular cells),
"Time stepping"; fem sub file "Scalar diffusion", "Scalar diffusion on tetrahedra".

## Solvers
Who is who:
- electrostatics / electric_currents: `PotentialPhysics` (2D rectangular cells), its subclass `PotentialPhysics3D` (3D
  boxes, electrostatics only), `FEMPotentialPhysics` and `FEMPotentialPhysics3D` on `solver_fem.FEMPotentialMixin`. They
  share `solver.KINDS` and the feature API; apply callbacks branch on `ctx.domain.grid_kind`.
- `PotentialACFEMPhysics` and `PotentialTransientFEMPhysics` are own solvers on element meshes, not on DiffusionSystem;
  `ElectrostaticsBEMPhysics` works on conductor surfaces.

Rules for both mesh kinds:
- What both follow is a function of `solver.py` (`_face_held_by`, `held_face_bc`, `ionic_medium`, `electrolyte_scalars`,
  `faces_touch_mirror`, `HELD_SCALAR_PREFIXES`). Call it, never copy it.
- What the AC and transient solvers share is a function or host class of `solver_ac_fem.py` (`claim_boundary`,
  `terminal_ties`, `finalize_checks`, `held_reduction`, `MirrorHost`, `OpenBoundaryHost`, `DispersionHost`). Change
  terminal, set-up and mirror rules there.
- Code of `PotentialPhysics` stays dimension-free, because `PotentialPhysics3D` inherits it: masks by `ndim`,
  `mirror_factor`, `math.prod(mesh.window_axis_cells)` in estimates. `window_cell_count` is the xy plane only.
- A new 2D-only entry point (as cut cells, waveforms, infinite elements, designs) must raise in `PotentialPhysics3D`.
- `PotentialPhysics3D` exists so that the 3D EM types read E on their own cells. Electric currents stay on tetrahedra.
- 3D reads a diagonal eps_dc only. A non-zero xy, yz or xz is an error (`_off_diagonal_text`), never dropped.
- Material names carry `_dc` (sigma_dc, eps_dc), never the optical sigma_e / eps_r. The charge field is `rho_free`,
  because `rho` is heat's density.
- eps_dc comes from `definition_helpers.static_permittivity_param` in every folder. A value below 1 needs no refusal of
  its own, in time neither: C stays positive definite and the steps are implicit.
- Heat acts on the currents through a sigma_dc expression of `heat_T`, not through a coupling.
- Texts are shared by both kinds (`_KIND_NAMES`, `_COMMON_DESCRIPTION`, `_XY_HELP_TEXTS`): an edit must read right for
  both. electrostatics has no q_joule, and every cell conducts.
- A scalar is declared by dimensions, not by mesh kind (`scalar_outputs` does not see the mesh). `stored_energy` is
  therefore reported by both 3D electrostatics solvers and by no 2D one.
- Declared scalar names must match `solver.scalars()`.
- `with_force_scalars` is the outermost wrapper of `scalar_outputs`: a new wrapper passes `dimensions=` through to it.
- Pockels: `POCKELS_Z_ARRAYS` are a trigger group of their own. 2D never reads them, and the check for r given twice
  counts them in 3D only.
- Fields go on past the window edge into the PML ring, so that a material of the field or an eps transfer sees no step.
- Rectangular cells: `_coefficients` hands float32 arrays to `system.assemble`, never copies in the solve precision.
  They live through the solver set-up, and the estimate books them.
- A change of the branches in `_re_solve` / `_step_superposed` changes the text of `definition._with_potential_method`.

One Newton term per system:
- `extra_operator` of a FEM system has one user: ions, field laws or electrode reactions, never two.
- With any of them the kept matrix is the last tangent. Nothing may superpose on it or solve other loads with it:
  waveforms, terminal matrices and designs refuse it (`solver.nonlinear`, `_linear_operator_only`).

Mirror planes:
- `set_mirror_faces` runs at create, before every feature (the AC and transient solvers raise after).
- `held_flux` alone scales by `mirror_factor(region)`. Region fluxes, unit responses and basis fluxes stay values of the
  drawn half, so no other place multiplies.
- AC / transient: every current of an electrode on a plane is the unfolded one (`_unfolded_scale`); loads and circuit
  ports are divided by it, a port voltage stays the potential. Balances are judged on drawn values.
- A new total takes `total_scale`, a new source its element or facet factor.
- A `symmetry` feature applies nothing: the unset face is already the insulated mirror.
- The plane tests on elements are one class, `solver.ElementMirrorPlanes`.
- AC / transient: terminal powers add up to joule_loss only when every terminal reaches every plane. The image of
  another terminal is not reported.

Held regions on element meshes:
- A new held region passes its handle to `_held_reaction`, which counts a shared corner dof once, for the later
  condition. Otherwise the currents no longer sum to zero. Tied electrodes use `_drawn_flux` instead.
- Assemble only through the mixin's `_assemble`, never `system.assemble`: it places the electrode loads and couplings.
- Tetrahedra: a voltage on an object also holds the object's faces on the window planes. Draw a coax outer conductor as
  'window minus cylinder'.

Has it a voltage reference:
- `definition_terminals.anchors(feature)` says whether a feature fixes the level (drive 'voltage' only). Never decide by
  the feature type.
- `_has_anchor` (definition.py) and `definition_ac._has_reference` mirror the solvers' own checks
  (`has_voltage_reference`, `_check_voltage_reference`). Change them together.
- An electrolyte, an electrode reaction with drive 'voltage', an infinite-element layer, an antiperiodic cut and a 3D or
  axisymmetric BEM exterior also count.

## Drives and tied electrodes (solver.py, electrodes.py)
- Every region that is not at a set voltage goes in by `add_drive_region`, never `add_held_region`, and follows a sweep
  by `set_drive_target`, never `set_held_voltage`.

Rectangular cells:
- Waveforms and driven regions are units. A unit owns its faces (`_driven_faces`, by BCSide identity) and cells.
- Changed boundary values never stay on `self.bcs`: who owns a flux is decided by the declared ones.
- `_face_scales` tracks the face values of the live assembly. Code that sets a face value resets its entry.
- With waveforms (`_step_superposed`) held fluxes are superposed from the host float64 `_basis_fluxes`, never read from
  the float32 fields. Electrolytes are refused there: rho_ion is not among the superposed fields.
- Driven regions without waveforms end with a real solve, never a superposition: q_joule is quadratic, and rho_ion and
  the fields stay exact.
- `solution_state` carries `_amplitudes`, `_drive_time` and `_basis_fluxes`. Leave out `_drive_amplitudes` and
  `_drive_fluxes`: they are where the next drive solve starts.
- Probes sample after a re-solve or at dt = inf only; one sample per finite dt would store one copy per EM step.

Element meshes:
- A driven region is one tie class of `add_periodic_pairs`, so one solve is exact and a new target is a new load on the
  same factor.
- Its root must be a surface dof: in 3D an inactive root raises.
- Its elements count as held for electrolytes (`_held_elements`): no ions inside a conductor.
- Each tie costs memory (root arrays of the full numbering, reduction, slot map); `terminal_memory_estimate` books it.
- Part of an outer face (`surface_kinds`, `SURFACE_TEXT`): a line / sheet is an outline like that of an object
  (`FEMHeldRegion.edges` / `surfaces`, its reaction as flux), so drives, matrices, mirror factors and the BEM exterior need
  nothing more. A surface charge on the whole face also counts under the part (its charge is the D flux less that).
  `surface_gap_issues` judges parts without a gap to another voltage.

## Terminal matrices (terminal_network.py, terminal_matrix.py, definition_terminals.py, definition_matrices.py)
- All terminal algebra goes through `terminal_network.py`, also for complex values. No local copy.
- Pivots and Schur solves run on fluxes of the drawn half; scale the rows last (`mirror_rows`), and bring targets in by
  `mirror_drawn`. Unequal mirror factors make the Maxwell matrix unsymmetric by convention.
- `UnitSolve` wants the known bases first, then one free basis per target row.
- Several matrices in one result go through `definition_matrices.matrix_tables`, each key named after its quantity,
  never 'matrix'. Rows and keys must match the magnetic inductance and impedance tables.
- A SPICE export goes through `node_subckt_export`. It uses `definition_helpers.subckt_export`, which magnetic shares.
- Derived values read a matrix by row index, in the order of the voltage or terminal features. Reordering those features
  moves the references of the examples.
- A terminal matrix must leave no trace. Whatever a solve newly writes joins `DiffusionSystem.value_state` (rectangular
  cells) or `solve_state` (elements); otherwise it stays at the values of the last column.
- An iterative solve that starts at a 1 V unit solution leaves its rounding in one of 1 nV: after unit solves put the
  start back (`seed_unknown`, `_solution`).
- Rectangular cells: a refused value-only refresh raises. Do not fall back to an assembly, it would leave a trace.
- Elements: with an iterative 'linear' solver the difference columns are only as good as its tolerance against the full
  right-hand side. Prefer a direct one.
- A change of `_solve_drives` or electrodes.py also changes `terminal_memory_estimate`, `terminal_time_estimate`,
  `drive_solve_text` and the basis count in `_make_memory_estimate`.

## Electrolytes (electrolyte.py, electrolyte_fem.py)
- Elements: `_set_ionic_loss` writes `loss_coefficient` and `loss_drive` whole. Nothing else may write them in an
  electrostatic system with ions.
- rho_ion is the linearised charge of the last round; that is what balances the held charges. Do not replace it by the
  Boltzmann charge of the published V, nor by exp() of an element mean.
- A term that rescales elements or the operator must reach the ion term too. Infinite elements therefore refuse
  nonlinear ions (3D: any electrolyte). A BEM exterior is a linear block and goes with them.
- `solution_state` carries V only; `seed` relinearises there.

## Electrode reactions (electrode_reactions.py, definition_electrode_reactions.py)
- The faces carry a Robin marker (h = 1e-200) that only makes their region count as anchored. A reader of the system's
  conditions that needs the flux goes through `_linearised_reactions`.
- The marker also anchors electrodes with a given current, so the system does not notice a missing reference:
  `ElectrodeNewton._check_solvable` and `_check_response` do.
- `prepare` zeroes the electrode bodies in the operator, so `_tensor` is not sigma_dc there.
- Report the linearised currents of the last round, not i(eta) of the published V: only they balance to round-off.
- The activation loss is a scalar and not in q_joule. `model.conservation` counts the electrode currents as terminals.

## Field laws (field_law*.py; rule: model/field_laws.py)
sigma_dc(|E|) of the three currents types, eps_dc(|E|) of electrostatics and electric_currents_transient, on elements.
- `model.field_laws` alone decides what the solver takes over; the rest (in AC every eps_dc(|E|)) stays in the study
  loop with a warning.
- A new drive, factor or tensor on the coefficient is refused in the solver (`FieldLawNewton._refresh_base`,
  `ACFieldLaws.linear_part`, `TransientFieldLaws.split` or `_seebeck_drive`) and gets its reason in `_loop_reason` or
  `_relaxation_reason`. Without the reason, validation passes what the build refuses.
- `FieldLawIteration` is the base of the static, AC and transient iteration: a change acts on all three.
- `FieldLaw` / `FieldLaws` know no mesh and no solver. Keep it so.
- Static: one coefficient per element at its rms |E|. A new per-element quantity reads `operator_tensor()`, not the
  float32 material arrays (a placeholder 1 before the first solve).
- Static: every operator change goes through `FieldLawNewton.solve`. What solves on the kept factor calls
  `_linear_operator_only` first.
- AC: `_build_host` builds the system without the laws (sigma 0 there), `_re_solve` swaps in the one with the solved
  sigma. A new drive term goes into `_right_hand_side`, which both solves use.
- AC: the coefficient solved, stored in the sigma_dc arrays and used for losses is the describing function sigma_eff,
  not sigma(E_abs).
- AC: the energy line search of the base class needs a symmetric operator, so `ACFieldLaws` uses the residual norm.
- Transient: `conduction` / `capacitance` of the host hold 0 for a law's coefficient, `sigma` / `permittivity` the last
  accepted value. A new term with G or C adds the share of `_Step.law`; one with the host arrays must not.
- Transient: an eps_dc law keeps its history as charge (`LawPoint`), taken from the linearised flux, not from eps(E) E.
  That keeps the terminal currents summing to zero and the charge free of drift.

## Forces (forces.py; bodies and totals: core sub file "Forces")
- electric_currents has no permittivity, hence no D and no force feature (`definition._force_refusal`).
- D is that of the solver's own charge balance: AC with Re eps(omega), transient with every polarisation. A new
  polarisation joins `displacement_fields`.
- Electrolytes are refused (the osmotic pressure is missing), and so is a moving mesh: the surface is that of the
  reference mesh, and ALE has its own electrostatic force.
- The transient recorder runs once per step(), after `_publish`, not per sub-step.

## Motional EMF (mhd.py, coupling/definitions_mhd.py)
- Rectangular cells: the divergence on the right-hand side and the published J use the same face terms
  (`core.fv_diffusion_3d.face_drive_terms_3d`). Changing one alone breaks div J = 0 at the walls.
- 'open' weights by all conducting cells: walls with sigma_dc carry return current. That is intended.
- Triangles: `_publish_fields` adds `joule_terms` whenever it is not None, not only with an in-plane flux. J_z exists
  alone.
- Elements: motional and Seebeck drive on one physics raise (one extra load).

## Breakdown integral (breakdown.py, breakdown_time.py; lines: core sub file "Field lines")
- `LineCriterion` serves electrostatics, AC and transient and knows no solver. A new shared Param goes into
  BREAKDOWN_PARAMS, from which AC_PARAMS and TRANSIENT_PARAMS derive. definition.py only wires it.
- Start points lie on the P2 geometry (`element_surface`), never on the chord midpoint: inside a convex conductor that
  is in the field-free body.
- Lines end in material denser than gas (eps_dc above gas_permittivity_max), so a gap behind a barrier needs start
  points of its own.
- reference_voltage 0 reads `solver.voltage`, never `region.voltage`, which is the amplitude of a waveform.
- The inception scale is exact only while the field is proportional to all sources. The nonlinear electrolyte is not
  refused; AC with field laws or a nonlinear circuit gives NaN.
- Transient: it sees the end of each step(), not the sub-steps or the initial state. It has no inception voltage by
  design, because the field also depends on the charge history. Its records are part of `solution_state`.

## Moving mesh (moving_geometry.py, electrode_field.py; fem sub file "Scalar diffusion", its moving-mesh part)
- electrostatics / electric_currents re-assemble on the deformed view; held fluxes and charges belong to it.
  `operator_tensor()` (sigma or eps0 eps_dc of the last assembly) feeds electrostatic_solid_force.
- `ElectrodeField` (read by the solids' electrostatic_transducer) needs a potential linear in the voltages. A new
  nonlinear or charge-carrying feature joins its `_refuse` list.
- AC / transient (`MovingMeshHost`): `set_mesh_displacement` only stores; the next host build replaces `self.dofs`. So
  results read after a run belong to the geometry they were solved on.
- What is cached per geometry is keyed by the `self.dofs` object or reset in `_set_geometry`. Display reads
  `reference_dofs`.

## Seebeck, piezoresistivity, Hall effect (piezoresistive.py, hall.py, definition_hall.py)
- Every assembly path of the static solvers passes its tensor through `FEMPotentialMixin._coupled_tensor`. Then J,
  q_joule, matrices and `operator_tensor()` see the coupled one.
- `_tensor` is unsymmetric with a Hall region: nothing behind it may symmetrise it or read one triangle
  (`set_unsymmetric`, general LU, no pcg).
- Axisymmetric B is (r, z, phi), and the third axis of the drawn plane is -phi: the last component flips sign, once,
  inside `tensor()`.
- A new feature that uses symmetry goes through `hall.check_boundaries`: the image half would carry the opposite field.
- AC / transient: with strain `piezoresistive.strained_conductivity` gives an (n, d, d) tensor instead of (n, d). A new
  per-axis formula must branch on it.
- Renderer material fields still show the unstrained sigma_dc.
- `seebeck` has no trigger property (`OPTIONAL_SEEBECK_SCHEMA`): only the coupling allocates it. A change of S marks the
  source dirty, not the operator.
- Terminal matrices leave the Seebeck, motional and pyroelectric loads out; the columns are the operator's.

## Free charge rho = div D (space_charge.py, definition_space_charge.py)
- Which charge: everything that is not a polarisation written into D. A new polarisation joins `displacement_fields`
  (transient) or the mean D of `_space_charge_state` (static), or its bound charge is read as free charge.
- Charge is the weak residual of D, never a derivative of an element-wise D: only so electrodes, interfaces and
  volumes sum to zero to rounding. The element mean of D is enough on straight elements.
- A host supplies the `_space_charge_*` hooks; `SpaceChargeMap` knows no solver. What changes the mesh, the parts or the
  joined corners calls `_drop_space_charge`.
- A new surface that carries charge (film, shell, plate) joins `_space_charge_parts`, before the facets it lies on.
- Insulated walls next to a strong gradient show a charge of second order in the element size. It is a share of the
  volume charge beside them, not physics.

## Impressed currents, photovoltaic current, photoconductivity (photovoltaic.py, definition_photovoltaic.py)
- `ImpressedCurrents` serves the static and the transient currents and knows no solver. A new drive is a `CurrentDrive`;
  a new light source writes through `LIGHT_SLOT`, which overwrites (one source per physics).
- J and terminal currents are the total sigma E + J_i; q_joule stays sigma E^2, and the work of J_i on E is an input of
  the energy balance. A new consumer of the current reads the published J, never sigma E.
- s I changes the operator: the transient keeps a host per light level (`_lit_host`, `LIT_HOSTS`) and G of s I once per
  light. Code that caches by host keys on `host.revision`, and reads the conductivity of the host, not of the materials.
- Light switches are breakpoints like voltage steps: a new waveform of a drive joins `_sources` of the definition.
- I is the intensity inside the material, n eps0 c |E|^2 / 2 (absorbed power density = alpha I), because photovoltaic
  and absorption coefficients are measured with plane waves.

## Charge traps, surface compensation (charge_traps.py, definition_charge_traps.py)
- Crystals whose free carriers live much shorter than the space charge: the carriers are eliminated. Traps with real
  carriers (semiconductors) belong to drift_diffusion.
- The unknown stays phi. The trap charge of a corner is what the charge rows leave over (`ChargeTraps.relation`), so a
  term missing in the operator matrix or the right-hand side of a step is booked as trapped charge: every new current
  of the transient joins them before `_trap_solve`.
- All material values are those at neutral filling; only ratios of fillings enter. sigma_dc is the conductivity of other
  carriers and fills no trap. No defaults and no library values: they differ by orders of magnitude between crystals.
- In trap elements the light coefficients of `ImpressedCurrents` read 0 (`_light_material`); the traps take them.
- The Newton matrix is unsymmetric and reaches two elements wide: its own LU factor, never a kept-factor re-solve (an
  error of 1e-7 in phi is 10 % in the trapped charge of a fine mesh, its second difference).
- Edge fluxes are exponentially fitted per corner (`_corner_rate`). Averages over an element give negative fillings.
- Linear elements suffice: the trapped charge is linear per element at any order.
- Surface compensation is rows of C over its time constant in G: whatever leaves G for a conduction current subtracts
  `host.leak` (`_finish`). It makes every factor of the host unsymmetric.

## Pyroelectric effect and electrostriction (pyroelectric.py, electrostriction.py)
- The temperature change is host float64: float32 T cannot resolve mK.
- The field `P` stays the ferroelectric part. Held charges and terminal currents include p dT.
- In time a new scheme or history slot carries the PolarisationPoint of each past step.
- BDF2 overshoots the first step after a temperature transfer (its history straddles the kink); the total charge stays
  exact.
- The electric physics solve no strain and take the constant-stress coefficient, piezoelectric solids the
  constant-strain one. One Param text says both (`definition_helpers.pyroelectric_params`).
- Any new field-induced stress of a dielectric solid balances the TOTAL stress (header of electrostriction.py).
  Otherwise the force couplings count the electrode pull twice.

## Open boundaries (open_boundaries.py: infinite_elements, periodic_condition)
- Texts, validation and memory items of a feature live in its one factory for all kinds; the definitions only list it.
- Order at create: mirror faces, periodic conditions, contact layers, then every face and electrode feature.
- `set_infinite_elements` gets `axis=` and `pole_distance=` by keyword. The shared 2D apply of
  model/definition_infinite.py passes pole_distance by position, which is `axis` here.
- The layer is ground at infinity. Nothing held, fed or ionic may reach into it: `_infinite_issues` in validation,
  `check_layer_contents` and `_check_layer_boundaries` at the build.
- Element fields read 0 in the layer, but the AC and transient totals include it. A new total needs the layer's share:
  AC adds `_HostSystem.layer_terms`, transient takes quadratic forms of the full G and C.
- A radial layer needs its inner nodes on one circle or sphere. Builtin tetrahedra make a staircase of it, so only a
  'cartesian' layer works there; a spherical one needs gmsh.
- Planar 2D with pole_distance 0 has no solution for a net charge or current (ln r). Validation says so; scripts that
  call `set_infinite_elements` are not checked.
- Rectangular cells: the stretch is dropped by every `prepare` of the system and must be bound again. With waveforms the
  exterior flux is superposed from `_basis_exterior`.
- Periodic ties and electrodes are one set of classes. A stretch must repeat across every cut
  (`check_stretch_periodic`), whichever of the two is added first.

## Contact layers (contact_layers.py, definition_contact_layers.py; fem sub file "Interface layers")
- A film splits the dofs, so it is applied after the periodic conditions and before every other feature, and before the
  first assembly.
- Films under an electrode find it in the feature list, before those features are applied. A new electrode feature type
  must join `_BOUNDARY_ELECTRODES`.
- The electrode holds its own copies of the dofs. Drives, reactions, circuits and matrices need nothing of their own.
- Film and shell losses are already in q_joule and in the transient loss window. A heat coupling adds no surface term,
  or it counts them twice.
- The film mass and the element measure both carry the weight r; the ring and mirror factors belong to the scalars only.
- A heated element without measure raises; heat is never dropped.
- The solved side of a film is fixed at create. A material that stops conducting later is not checked again (DC).
- Wrap a new coefficient by `checked_coefficient`: a callable is checked at every evaluation.

## Current shells (shells.py, definition_shells.py; fem sub file "Shells")
- Shells do not renumber dofs, but `ShellHost` keeps its matrices per dof-map object: a later contact layer rebuilds
  them.
- A shell on a contact layer is one film whose potential is linear across it. That is consistent, so it is not refused
  between two regions. On an outer face under an electrode it is.
- The 1/3 : 1/6 split of the two traces is checked only as a sum; no exactly representable field tells it apart.
- DC in 2D over an insulator: the centroid V of the carrier elements mixes in held values (cosmetic).

## electric_currents_ac (definition_ac.py, solver_ac_fem.py, fields_ac.py)
Structure:
- Material Params are definition.py's own objects. definition_ac imports definition at module level, and
  `definition.register` imports definition_ac inside the function.
- This package may import magnetic, never the reverse (import contract).
- All ties go through one union-find (`add_periodic_pairs`, `electrode_pairs`). Never build a second P.
- The column of a terminal is `host.columns`, not an index after the free dofs.
- Two grounds or terminals that share a dof raise at add time; it would be a silent short.
- Ask for "tied" by `drive != 'voltage'`, "fed by a current" by `== 'current'`, "circuit port" by `== 'circuit'`. A
  'floating' terminal is tied with 0 A and is no port.
- What carries current joins `conservation_records` (AC and transient), else the reported balance is wrong. That
  includes prescribed sources and the current to infinity.

Matrices:
- Columns of `admittance_matrix` are unit responses, not differences. A new source term of `_solve` stays out of
  `_hybrid_matrix`.
- Z is the `principal_pivot` of the Y already there. `impedance_matrix()` would solve the block again.
- Planar matrices are of the whole slab (x thickness); the result names its `thickness` for readers that need it per
  length.

line_parameters.py:
- The electric and the magnetic part share the outer boundary: a perfect ground is V = 0 and A = 0, every other edge is
  natural. Never hold one alone.
- Read another frequency by `admittivity_at(omega)`, which keeps no state; `_admittivity` belongs to the live solve.
- A new feature that changes the operator goes into `LineProblem._refuse_model` and into `_REFUSED` of
  definition_line_parameters.py.

Frequency and dispersion:
- At 0 Hz it is DC conduction: magnitudes are not halved (`_mean_square`), sigma_dc > 0 is required everywhere.
- eps_dc and sigma_dc stay the static values, with dispersion too: eps_inf = eps_dc - the sum of strengths.
- An active medium (negative loss or strength) can be overridden here, never in the transient type.
- `debye_poles` and `lorentz_poles` are read at create per region, so a sweep inside them rebuilds.
- A kept factor is never exact for another frequency; it is only a preconditioner there.
- q_joule includes the dielectric loss; `dielectric_loss` is that part alone. The Drude Im sigma is in neither loss nor
  energy.

## Prescribed currents, AC and transient (definition_boundary_currents.py, boundary_currents.py)
- A right-hand side only: a value change never dirties the host.
- The density is the TOTAL current. The solvers subtract the load's share from every reaction; a new reader of reactions
  does so too.
- Boundaries already claimed are compared by facet, not by dof: touching along an edge is sound.
- Object outlines lose their facets on mirror planes and periodic faces, a named face keeps its load.
- They are no voltage reference.

## electric_currents_transient (definition_transient.py, solver_transient_fem.py)
Steps and history:
- An attempt stores nothing. A failure raises FieldNotConverged, which shortens the sub-step.
- The history of a step is the charge, not the potential. What newly joins C or replaces the host must leave
  `_charge_state` complete, or an isolated electrode loses charge when the permittivity or the mesh changes.
- A polarisation kept in another form is refused in `_check_deformed_materials` or learns to follow the strain.
- What a term remembers goes into `_past`, beside phi, on the same points, and into `solution_state` and the restore.
  The adaptive error judges phi, the pole states and P.
- Every path back to "not started" re-enters `_start`. Otherwise the circuit steps on from its IC= state.
- `_start` with a circuit uses the sources' values at t0 (`start_operating_point`), never their DC values.
- A new initial state also reads `_seebeck_drive`: the slot is filled before the first step.
- A new cause of a jump in phi must be a restart point: two backward-Euler steps follow, the first is not error-judged.
- `FieldCircuit.step_error` gets flux_atol = ERROR_VOLTAGE_ATOL, because the port's "flux linkage" is the terminal
  potential here.
- The current balance of the last step is judged against `_peak_gross_current`: after a pulse the last step's own
  currents are round-off.

Fields:
- `_publish` runs at the first read. A new reader of `_element_values` or `_state` calls it first, or reads a stale
  step.
- `numerical_dissipation` is the remainder of the energy balance, not a check. A new loss or storage must be taken out
  of it.
- The loss and the Peltier window have one reader each and are part of `solution_state`. The share of the
  infinite-element layer is not transferred to heat.
- Other state-dependent materials lag one study step (`_judge_lag` warns above LAG_LIMIT). Smaller sub-steps cannot cure
  it: the value changes once per study step.

Factors:
- Whatever changes the operator calls `circuit.operator_changed`: with a new key per Newton tangent, without a key after
  a change of material or geometry. Otherwise the circuit steps on cached port responses of the old operator.
- Every landing on a corner is a new factorisation. Adaptive steps stay on the ladder time_step / 2^k so that their
  factors recur.
- Changes of allocations, factor cache or restart rules change `kept_factor_count`, `transient_memory_items`,
  `transient_solve_counts`, and in the definition `_breakpoint_count` and `_field_read_rate`.

Dispersion (dispersion_transient.py, dispersion_fit.py):
- A relaxation_tau or drude_tau that varies over elements or with the state breaks its term into dofs per element: much
  memory.
- Drude elements leave G, their conduction is a pole term. `dc_sigma` keeps the static value for the DC start.
- A constant loss changes the meaning of eps_dc: it is the permittivity at the reference frequency here, at every
  frequency in the AC type.
- The automatic band of a fit follows time_step and duration, so another duration is another fit and a restore refuses
  it.

Ferroelectrics (ferroelectric.py, ferroelectric_vector.py):
- Each model has its sub-increment loop twice, numpy and numba. Change both.
- The Langevin function and the sub-increment scheme are copies of magnetic.hysteresis. Fix both.
- Parameter rules live only in `fields_transient.ferro_parameter_problems`. The bound feedback < 1 keeps the tangent
  positive, which the real LDL^T needs.
- `evaluate(state, E)` returns a trial. Never write the state in place.
- The first tangent of a step is the upper slope: too stiff a tangent never overshoots a reversal.
- The tangent's factor is reused across iterations: magnetic sub file, bullet "Real kept-factor reuse".
- `hysteresis_energy` is not in q_joule but in the heat window.

## electrostatics_bem (definition_bem.py, solver_bem.py, forces_bem.py; fem sub file "Laplace boundary elements")
- `density` is the EQUIVALENT charge: only for field sums and forces. `free_density` is the free one: charges, sigma_s
  and C. Never mix them.
- `solver.capacitance` and the solve are of the drawn part; results take the conductor's mirror factor. The ground plane
  is no mirror plane and gives no factor.
- The matrix is one lower triangle, factored in place (one n x n float64). Do not copy or symmetrise it.
- `resolve_method` and `fast_field` decide for the solver and for the estimators. Never decide a second time.
- `materials_changed` must mark the panels stale: regions and matrices are rebuilt before the next solve.
- Forces: the self force is left out, never summed; sigma^2 converges badly at edges. What a body holds must be selected
  with it.
- The `BodySurface`s belong to one panel set and travel with `_charged` through `solution_state`.
- All compute is on the host, on every backend. The type is not in `core.mirror.AXIS_UNFOLD_TYPES` (no unfolded
  display).

## BEM exterior (definition_bem_exterior.py, `FEMPotentialMixin.set_bem_exterior`; fem sub file "FEM-BEM exterior")
- Rules, estimates and texts shared with magnetostatics live in model/definition_bem_exterior.py.
- The block is built in `_before_assembly`, BEFORE the voltage-reference check, because a 3D or axisymmetric one
  anchors. A planar 2D one holds the net flux at 0 and does not.
- Values on image planes are checked in every `_re_solve`, since a value change skips the assembly.
- It excludes infinite elements and periodic conditions, whichever comes first, and a moving mesh.
- A grounded image plane counts only its window part in `held_flux`; the matrix fills its row and column by balance
  (`_plane_balance`).
- `exterior_current` / `exterior_charge` take 2 per mirror plane, touched or not: the whole window is imaged.
- `exterior_flux` subtracts the incident load of the last solve (`_incident_total`, part of `solution_state`).
  Terminal-matrix columns leave that load out.
- Planar 2D: an applied_potential without a grounded plane acts on nothing (validation warns).

## Optimization study (core.fv_adjoint.DiffusionDesignMixin)
- The designs are the xx and yy arrays; `coefficient_scale` makes dJ/d eps_dc = EPS0 dJ/dc. The xy array stays the
  material's.
- `design_density` is a renderer field but not a `state()` field.

## Self-tests and open items
Writing a test:
- A matrix cannot check itself: its symmetry does not show a transposed or relabelled one. Compare with runs that drive
  one conductor at a time (`potential_matrix_reciprocity`).
- Read held fluxes as reactions. Then reciprocity and balances hold to round-off (1e-9); a boundary integral of the
  field would leave discretisation error.
- Re Y = G and Im Y = omega C hold only when every medium has the same eps0 eps_dc / sigma_dc.
- With C = tau G everywhere the first backward-Euler step lands on the DC state, which shows a term missing in C or G.
  Keep the material values float32-exact, else it holds only to 1e-7.

Not covered by a self-test:
- Moving mesh, AC / transient: axisymmetric, films, shells, sources, periodic cuts, circuits, restore on another
  geometry.
- Films under electrodes: P2 or AC / transient tetrahedra, floating and circuit electrodes, axisymmetric.
- Forces: the AC and transient readers of the field.
- Breakdown: tetrahedra, field laws, a turning field of a solved model, non-uniform gaps in AC and in time.
- Electrode reactions: refusals, sweeps on one build, moving mesh, sigma_dc(T), beside a voltage face, source, film or
  BEM exterior, line search, adaptive refinement.
- Field laws, static: curved elements, films or BEM exterior beside a law, a law that also reads another physics.
- Field laws in time: adaptive steps, restarts, 2D fields, axisymmetric, tetrahedra, films, shells, Debye poles,
  nonlinear circuits.
- Field laws in AC: the error by harmonics or elliptical fields, current drives, tetrahedra, axisymmetric, films,
  shells, dispersion, symmetry planes, sweeps, cuDSS.
- Tetrahedra: currents_heat_joule to heat, Pockels and piezo couplings, the gpu backend.

Not built:
- Nonlinear electrolytes beside infinite elements (the ion weights need the stretch) or beside a field law.
- Waveforms on elements (would be cheap: one factor, each basis a lift), azimuthal_order != 0 on triangles.
- A Stern layer on terminals or on the outline of a voltage object of rectangular cells (needs a conductance factor per
  face).
- 3D boxes: breakdown_integral, cylindrical sectors, cut-cell electrodes (staircase).
- Electrocaloric heat; the pyroelectric effect in AC; Seebeck in AC (a static drive has no phasor).
