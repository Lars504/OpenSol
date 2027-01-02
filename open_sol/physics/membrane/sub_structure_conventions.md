# open_sol/physics/membrane — conventions & gotchas

Read the first two sections always, then those of the files you touch (`grep '^#'`). Root rules:
structure_conventions.md. Equation, studies, feature behaviour: the texts in `definition.py`. Numerics: the module
headers. Couplings live outside: coupling/definitions_membrane.py (coupled_tension_* slots) and
coupling/definitions_magnetic_structures.py (coupled_pressure).

## Layout
- Solvers are host numpy (scipy in fem), the state arrays are on the Domain's xp. The package imports no other physics
  package.
- `definition_transient.py` holds the model layer of the time domain, `definition_steady_states.py` that of the
  nonlinear_vibration study, `definition_electrode.py` that of electrodes and static pressures; `definition.py` wires them in.

## Systems (`solver_common.py`, `solver_fem.py`, `solver_line.py`)
- Plate switch = the PRESENCE of the bending_stiffness array: any material sets it, 0 included. Three places test it
  and must agree: `MembraneBase.prepare`, validation (`_materials_setting`) and the estimates (`_plate`). Accepted
  exception: the estimates take a literal 0 as unset.
- Real stays real by dtype, never by a flag: lossless coefficients are float64, and the solvers downstream branch on
  that. A new complex term also enters both estimates, `_complex_pencil` and `_response_term_bytes`.
- Two losses: `loss_factor` on T and D (1 / Q of the film), `bending_loss_factor` on D alone (loss of the material). A film
  without plate elements takes the second from the closed forms of `bending_loss.py` (film_bending_stiffness: for 1D and films
  pulled in every direction; a 2D ribbon has T = 0 across it, its film modes are degenerate and mix, so no check or mesh
  saves it: texts send there to bending_stiffness, `_plate_advice`). A new hold, load or border that
  kinks the film must enter there, as a clamp or as a kink (`_apply_bending_loss`), else its loss is missing without a sign.
- A new condition, load or port on an edge also joins `_free_sides`, else a typed tension there gives a false warning.
- The tension arrays hold one value per element, at its centre. A term that integrates or samples the tension (stiffness,
  loss, cuts, seams, indicators) takes `MembraneCoefficients.tension_at` / `tension_tensor_at`; the arrays alone are for
  pictures, summaries and tests of sign. A coupling that has the stress at the P2 nodes of its elements hands it over too
  (`set_coupled_tension_points`, after the slots): only a tension in equilibrium on the mesh leaves a tilted film
  unbent, and smoothing element values is not in equilibrium at slanted free edges (Q 200 x too low).
  `tension_field` is None where every material holds one tension: that path must
  stay free of callables (speed, bit-identical results).
- `_ready_system` judges the resting tension before every study (`_check_slack_film`): a film compressed over a
  large area is refused. A model that needs such a film sets bending_stiffness. After every solve with a bending loss
  `_judge_low_tension` and `_judge_bending` (`bending_check.py`) judge the loss itself: resonances are refused, driven
  motion only warned about. A new driven solve path calls both, a new eigen path `_judge_resonances`, which also warns how
  much the bending left out would raise the frequencies (`_judge_frequencies`: the loss form with `stored=True`).
- `lossy` means loss_factor alone (the dtype of T and of film port guides); a test for "K is complex" also asks
  `bending_lossy`, in the estimates `_complex_stiffness`.
- A new method that adds a condition, load or port calls `_discard_system`: the next solve rebuilds. A changed
  coefficient only sets `_coefficients_dirty`: the next solve re-applies it on the kept system.
- coupled_pressure is a load, not a coefficient. The time stepper keeps it as its own term, outside the time functions
  of the features.
- Masked copy systems (`_region_operators`) keep the free numbering. What is derived from a system (they, and the
  stretching operators) goes through `_drop_derived_operators` wherever the coefficients are read again or the system is
  discarded, else energies come from the old film and the in-plane factor leaks.
- The line plate (`solver_line`, k_y != 0) and `plate_ports.PlateStrip` hold the same strip energy, Poisson terms
  included: a change to one changes the other. Free-edge flexural modes depend on it.
- A new damping-type form goes into `_damping_coefficients` (FEM), `_stiffness_forms` (line) and `_viscous` (estimates).
- A ribbon (`ribbon_width`, 1D): `_read_coefficients` returns tension, density, bending and film bending times the width
  (`_ribbon`), the stretching modulus follows in `_stretching_moduli`. A new coefficient of the line joins them, a new
  load is multiplied by `_load_width`, and what is shown as a film value is divided again (`_display_values`).
- Stretching is not a linear coefficient: only `MembraneBase.stretching` reads sheet_youngs_modulus, for the Duffing
  columns, the time-domain fixed point, the nonlinear_vibration study and the rest shape under an electrode. Without
  one frequency_response does not read it. All of it goes through the interface of
  `stretching.py` (free-dof system vectors, N at the quadrature points): `evaluate` for a real deflection,
  `first_harmonic` for a complex amplitude, `tension_stiffness` for the matrix of a given N. Its loss
  (`stretching_loss_factor`) is a tension in quadrature (`loss_tension`, `loss_tensor` in the reduction), not part of N:
  a new user of N adds it, and its power to the power balance. One mean strain for the
  whole film is no substitute: separate drums would share it, and no constant fits two shapes.
- A new hold or mirror condition on w also needs its in-plane counterpart in `MembraneFEMPhysics._new_stretching` (held,
  or normal component only); without one the edge is free of traction, which is quiet and wrong for a hold. An
  antisymmetry outline is a hold in `_edge_conditions` and must be marked (`support_edges(odd_mirror=True)`).
- Port powers, modal_mass and duffing_k3 are those of the whole film (x 2 per mirror plane), scalars and domain energies
  those of the drawn part: a new column of the resonance_table follows the first rule (`_mirror_images`).
- `resonance_rows.py` makes the columns that need no term of the equation (forces on clamps with a mobility, extent of the
  modes). The mobility is first order in the table only: no solve sees it, `q_factor` does not hold it, `total_q_factor`
  does.
- The time stepper has two steps: the clock's dt (loads, records, extrapolation) and the scheme's own `inner_step(dt)`
  (kinematics, effective matrix). A new term of the scheme takes the inner one; work is force x displacement, without a
  dt, else the energy balance opens.
- `scalars()` reports the fixed names `transient.MEMBRANE_SCALARS` in every study, NaN where undefined: the type's
  `scalar_outputs` cannot see the study.

## Film at rest deflected (`rest_shape.py`, `electrode.py`, `biased_film.py`)
- Only electrodes and static_pressure deflect the film for the linear studies; `_bring_to_rest` solves the shape before a
  harmonic system is used and keeps it until coefficients, conditions or loads change. A pressure_load is a drive.
- The raised tension T + N0 goes into the coefficients (`_read_coefficients`), the rest into the matrices as a
  `RestExtension`, with massless in-plane unknowns behind those of w. So system vectors are longer than `_n_full()`: a new
  reader of a solution takes `film_values` (or cuts at `n_dofs`), and a new per-element energy form takes
  `RestExtension.masked`.
- The guide beyond a port stays flat: ports and mode projections take `_flat_coefficients`, never the raised tension.
- At a given deflection (pull-in) the tangent carries `control_spring`, which keeps it regular at the fold; the slope dV / dq is
  corrected for it. A Newton in voltage alone cannot pass or reach the fold.
- The field has no loss: an electrode lowers Q by taking stiffness only. loss_factor turns T + N0, stretching_loss_factor the
  nonlocal part.
- `RestShape.duffing` holds the quadratic terms (static part and second harmonic). Anything that takes k3 from
  `stretching.harmonic_terms` alone is wrong about a deflected film, by sign even.
- Electrical values count the mirror images (whole film), deflection and energies as everywhere.
- Time runs: the pull belongs to the fixed point (`MembraneStepper._film_force`), its work to work_done. source_work = int V dQ
  = change of 1/2 C V^2 + that work, to O(dt^2).
- A small wave that looks wrong beside a pumped electrode is the ringing from the start of the voltages (dies out with the drums'
  Q), not STRETCH_TOLERANCE: 1e-9 and 1e-13 give the same. Compare with the run at amplitude 0 before touching the tolerance.
- An eigen solve with ports can return modes with Re omega <= 0 (`oscillates`): nothing per mode may put them into
  `frequency_terms`.
- A film on triangles that stretches and rests deflected has 9 x the matrix entries: `_discretisation` counts them,
  `_film_discretisation` is the film alone.

## Ports and mode projections (`ports.py`, `plate_ports.py`, `guide_modes.py`, `port_resonances.py`)
- A port lives as long as its system. Its strip is built at the first assembly, everything else at every assembly from
  the medium that `_apply_coefficients` has set before: `set_coefficients` must always dirty the operator.
- Keep the sign and the norm of the strip modes: int |phi|^2 = W / 2 and first lobe positive (film), peak |w| = 1
  (plate). The mirror-sector signs (`unfolded_modes`) and the self-tests compare with the analytic `strip_profiles`.
- `linear_output` caches per key and plan, so `ModeProjector.samples` must not depend on the frequency. The plate
  profiles (`set_frequency`) are applied after it.
- In an eigenfrequency study the seed pencil holds Z frozen at the target, so `_complex_pencil` counts ports there; the
  modal pencil of frequency_response has no Z.
- Loss rates per port (`port_resonances.port_loss_rates`) are taken from the quadratic form of the drawn part; the
  factor 2 per mirror wall of the port powers does not enter there. The S matrix (`port_sparameters`) is of the whole
  device: in a half model the unit wave has the watts of the unfolded guide.
- A held port is a dead port (all comes back, Q too high) and closes every power balance, so it is refused on its own:
  `_validate_port` for face features, `_refuse_held_port` for outlines and lines. A new feature that holds w joins
  `_edge_conditions` or the face sets, else that check does not see it.
- `StripPortTerms.power_flow` (check `driven_power_balance`) needs every strip mode and the interference of in- and
  outgoing waves: in a lossy guide, or below cut-off, the sum of the port powers does not close without it.
- A new port kind gives its trace map (`StripPortTerms.trace_map`): S reads the guided modes and the outgoing waves
  through it, one solve per mode on the factor of the frequency (`HarmonicSystemBase.solve_loads`).

## Time domain (`transient.py`, `MembraneStepper`)
- Loads are recorded twice: in the frequency-domain system and in `_load_groups` by `_record_load`. A new load method
  does both, and `_group_load` of FEM and of line must assemble its kind.
- The stepper takes K, C, M of the current system at the first step and refuses a later change of coefficients or
  conditions.
- No host sync per step: probes, ports and energies go into `SeriesBuffer`s on the run backend, and `_sync_shown` copies
  the state only when somebody reads.
- PML faces are damping rings there, not a PML: they need a width of 1-3 wavelengths, since a strong ring reflects.

## Nonlinear steady states (`steady_states.py`, `solution_curves.py`, `harmonic_reduction.py`, `steady_state_report.py`)
- The curve is followed on a small basis, never on the mesh; every reported state is then checked in the full equation.
  A new term of the driven film (load, port, damping) enters `DrivenOperator` (T, dT/domega, load): the check of the
  mesh residual does not see a term missing there, since both sides use the operator.
- Frequencies enter the reduction, the follower and `DrivenOperator.apply` as detunings from `DrivenOperator.reference` (on the
  resonance), never as omega: at Q = 1e9 the rounding of omega^2 M is felt. `SteadyState.omega` is for output and ports.
- Two error measures, both needed: at high Q a relative error of W of 1e-4 can still be a linewidth of frequency.
- Growth rates come from the eigenvalues, a fold from the turning of the curve. The number of growing real eigenvalues
  must change at a fold and nowhere else; the follower halves its step until it does, or reports a crossing. Do not
  replace one by the other.
- Eigenvalues with |lambda| > `SLOW` omega are modes far from the drive with the port terms of the drive frequency: they
  mean nothing and can look unstable. Filter with `slow_rates` before judging.
- Shapes are added for states inside the range asked for (and folds) only. States of the way beyond it reach many
  resonances, and the force tensor costs m^4.
- One harmonic: with drive levels as incident power over a frequency sweep the factor sits in the load
  (`drive_scale`), and `port.outputs` takes the incident waves off at factor 1, so scale the solution before.
- `SteadyStateReport` keeps every column; only `table()` drops the port modes without power. Fold numbers from beyond the
  range (`SteadyStates.beyond`) are not checked on the mesh: they go into notes, never into the table or its extras.

- About a rest shape (`biased_vibration.py`, `_BiasedRun`; only with a deflection or a bias, `vibration_rest`): the basis holds w
  alone, the in-plane unknowns are eliminated in `BiasedOperator` and come back in `SteadyStates.solutions`. The motion at 0 and
  2 w is slaved to W, on the mesh (`BiasedForce.first_harmonic`) and in the two tensors (`BiasedReduction`): a new quadratic or
  cubic force enters both, and their agreement does not show one missing in both. Checks that do: the `duffing` of the same mode
  at small amplitude, and a harmonic balance or time run of a strip.
- Each pair of shapes costs three solves and two complex vectors there: keep `most_modes` small.

## beam_spot_coupling (`beam_spot.py`, triangles only)
- Its membrane_thickness only feeds the slab reflectivity: the type has no thickness, and nothing checks it against
  areal_density.
- Validation judges the spot resolution by the smallest element of the mesh estimate, which knows no refinement at the
  spot. The final word is the table note of the run.
- With less than WARN_SPOT_FRACTION of the power on the film the numbers describe the part that hits, without the
  clipping loss.

## Reused sweep builds (`SweepSpec.reuse_build`)
- `set_bloch_k` follows bloch_k<axis> and assembles nothing, except the loss of a film that kinks at a periodic side: it
  carries the phase and sits in the kept K. Anything new that depends on k is made per solve or renewed there.
- `reset_records` drops what belongs to one run. A warning judged per solve needs `_reruns` in its key, or a later k
  stays silent.
- An operator equal at every k (`_bent`) is kept with the system and dropped in `_drop_derived_operators`.

## Estimates and solve methods (`definition.py`, `definition_transient.py`)
- Validate a SuperLU estimate on a square area, never on a strip only: thin strips hide the fill. It is a main reason why
  both factor roles resolve 'auto' to cuDSS on triangles.
- Count the unknowns by `_film_fraction`, never by all triangles of the mesh: walls inside the window are meshed, not
  solved, and the count also decides which library 'auto' is priced as.
- The time of a plate port grows with n^3 of its own face length (`_plate_port_pencils`): no shared size for all ports.
- `_memory_estimate` fills the dict `names` beside each item for `_response_method` / `_eigen_method`: a new item goes
  into it, or it shows as "in no step". Job items carry `solver_item(role, ...)`: role 'linear' in frequency_response,
  'eigen' in eigenfrequency.
- `_build_items` reads `context.physics_spec.name`, not `context.name`: the memory estimator calls it too.
- The time domain returns its own complete estimate (`transient_memory`, `transient_time`): the items of the frequency
  domain (complex factor, eigen basis) do not apply.

## Not built
- nonlinear_vibration: the third harmonic of w (only estimated), a start from a given field or a time-domain end state
  (the search over sums of known states and random mixtures stands in for it), Bloch cells, parity_sectors.
- Plate modes in time-domain ports and periodic vents of a squeeze film in a Bloch cell. When model_check overrides the
  refusal they run as a film port and a film that ends at the cell edge.
- nonlinear_vibration about a rest shape: terms beyond the third order and V_ac beyond V_dc V_ac (both only estimated), a mode at
  2 w that vibrates by itself (1:2 resonance; judged by `crowding`), rayleigh_beta.
- Electrodes: contact after the snap, charge control or a series capacitor, an electrode in Bloch cells, in
  antisymmetry / parity_sectors, a squeeze film that follows the deflected gap, a dielectric film
  without metal.
- The error indicator on plates.
