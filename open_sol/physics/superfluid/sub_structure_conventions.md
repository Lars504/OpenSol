# open_sol/physics/superfluid — conventions & gotchas

Helium-4 films (third sound) on solid surfaces, normal fluid clamped. Read the first two sections always, then those
of the files you touch (`grep '^#'`). Weak forms, signs and derivations are in the module headers; the chain of solved
objects and every registration point are in the header of `solver.py`. Here is only what spans files.

## Read always
- Everything is host numpy, scipy inside functions. The mesh carries the film, which is never meshed as a layer.
- Topic code uses the `FilmSpace` interface only, never the family (planar, line, outline, surface).
- A film coefficient lives at the quadrature points: a number, (m,) per film element or (m, q). Values per mesh
  element come through `from_mesh_elements(values, 'solid' | 'outer')`.
- Whatever changes an input of the static thickness or of the waves calls `solver.invalidate()`. Contributors run
  again at every rebuild, so they read coupled values when called, never at registration.
- Topics keep no array per film element, dof or quadrature point across `invalidate()`: a hole that fills exchanges
  the film spaces.
- At the free surfaces of filled volumes ("mouths", `space.free_surface`) `profile.thickness` is the HEIGHT of the
  liquid, of either sign; law, alpha and c3 mean nothing there. Never take minima, means, speeds or logarithms over
  them: use `solver.film_elements`, `space.film_dofs`, `_local()`.
- Every change of the shown fields must raise `solver.state_revision` (static solve, `show`, `show_later` and restore
  do): readers cache fields by it.
- Modes and responses store phi_amplitude, the potential's phasor is j phi_amplitude. At order m energies and masses
  are those of the TRAVELLING wave, the standing one has half; `optics.counter_propagating_vacuum_rate` relies on it.
- Mirror planes: the drawn film is 1 / `solver.mirror_factor` of the whole. Masses take the factor once, where a
  mode's `effective_mass` is read; areas, volumes and the optical pull stay those of the drawn part. Only
  `optical_chemical_potential` uses `SurfaceOpticalSamples.mirror_factor` (photons of the whole body).
- `solution_state` copies vortices, pins, history and what a static solve leaves beside `profile` (`mouth_slopes`).
  New state of that kind must join it, else a run resumed from a snapshot differs silently.
- Self-tests type the liquid and the van der Waals coefficient as settings (float64): material arrays are float32.

## Extending the types (`definition_topics`, `definition_common`, `solver`)
- A topic is a runtime module plus `definition_<topic>.py` in `definition_topics.TOPICS` (attributes: its header). Its
  apply callbacks register on the solver, each name once.
- A study that solves modes joins `definition_common.EIGEN_STUDIES` (role, estimates, checks and first shown field
  follow it), a drive feature `DRIVE_FEATURES`, one with which waves decay `DAMPING_FEATURES` (target > 0, complex
  sizes in the estimates). A further wave field also counts in `definition_common.film_fields`.
- A new filling kind enters `solver.FILLINGS`, `_held_amount`, `definition_common.filling` / `_amount_issues` /
  `_expected_film` and `scalar_names`. `_held_amount` takes a kind it does not know for a reservoir_height.
- Film beside a material that is no known solid: the validation tells it from the drawing (`contacts.py`), the build
  only what that did not find (`substrate_masks` leaves the told materials out of `others`).
- A topic with a term on the film must say whether it works with each of these, and lift or extend the refusal:
  - helium in corners: `definition_corners.validate` and `solver.refuse_corners`, both
  - filled volumes: `solver.refuse_volumes`
  - a vibrating solid: `STILL_FEATURES` in `coupling/definitions_superfluid_motion.py` lists what is allowed,
    `_NOT_DRIVEN` what a driven response does not know
  - runs in time: `time_stepper.include(name)` for a linear term that has a counterpart there, else the run refuses it
- A solver attribute built from a film space goes into the class attribute `space_parts` of its family, or is made
  again when `solver.static_space` is another object.
- A new source of flow or body of helium is invisible in pictures until `film_view.film_scene` fills it.
- Turns of a vortex in a run in time are those round the middle of its way (`_round_trips`): a wave shakes it, so the
  bends of its path count nothing.
- `film_view._round_bodies` turns the section under a flat film around its axis; the film lies at z = 0. The motion of
  a solid is drawn from its modes (`FaceModes.body`), not in a driven response or with a displacement of the foot.

## Thickness at rest (`static_profile`, `laws`, `helium_cell`)
- The filling fixes the volume of each connected part (mean_thickness), one volume over all parts, or mu (the others).
  The waves conserve the volume of each part in every case.
- rho_s may depend on temperature AND thickness: a term that needs d(rho_s h) / dh gets it as an argument
  (`add_background_flow(mobile_density=)`; without it rho_s is assumed).
- Elements whose final material is in `definition_common.EMPTY_MATERIALS` are taken out of the coated objects of
  outlines and 3D solids, not of flat films: there cut holes out of the coated object (a difference).

## Waves (`linear`, `modes`)
- Solve modes with `solve_film_modes` only. A plain shift-invert of `FilmSystem` meets a Jordan block at omega = 0,
  and with a further field ARPACK never resolves the relaxations nearest the target (header of `modes.py`).
- `FilmSystem` changes the rows of a further field: `_combine_rows` adds T0 s x the mass balance
  (`add_field(per_mass=)`), `_pivot_rows` scales them. Without both SuperLU pivots off the diagonal and the factors fill
  up (20 x the entries, 200 x the time), first in films without evaporation or conduction. Right-hand sides:
  `right_hand_side` only.
- Crests around the film in tables come from the solved shape (`crests`), never from a frequency or a Bessel zero.
- Matrices of a space share the index arrays of one pattern: never sort, prune or eliminate zeros in place.
- Degenerate modes (x / y pairs of a disk, equal separate films) come arbitrarily rotated: a test compares their span
  or their sums, not single modes.
- Areas, volumes, masses and energies of a 1D model are per metre across: a result that lists them changes the unit
  there.

## Runs in time (`nonlinear`)
- Never subtract two total energies, waves of 1e-13 m would drown. Energies are measured from the film at rest by
  differences (`energy_remainder`, `mean_potential_change` in `laws.py`).
- Without surface tension every wave steepens until it breaks.
- The pressure (w / rho) v0^2 / 2 of a steady flow belongs to `static_potential` alone. The stepper adds v0 . grad phi
  and |grad phi|^2 / 2, never v0^2 / 2 again.
- A source in time gives `add_drive` a `SignalPattern` (field x signal, still or moving), not its own closure.
- Typed temperatures of several `heat_signal`s make ONE drive (`warming.FilmWarming`): they add up before the entropy
  is integrated. What such a run leaves out is told by `warming.verdict`, used by `check` and by the first step.
- `heating` is the heat side of a step (`FilmTimeStepper.set_heat`): `TypedHeat`, or `SolvedHeat` for absorbed power,
  theta at the quadrature points, eliminated inside every Newton iterate. It balances only as a whole: V_T, the mean
  temperature and the entropy of a step belong together (header), never replace one of them by -int s dT.
- The superfluid share rho_s(T) / rho_s(T0) is constant within a step; the kinetic energy it frees between two steps is
  `converted` (energy balance) and heats the film. Friction of vortices follows T by a typed `friction_law` only,
  release and pair speeds never (`FilmVortices._film_now` warns).
- Evaporation in time (`evaporation.GasExchange`) needs a `heat_signal` or light that heats; the gas is a
  reservoir at the pressure of the film at rest. mu' of the film counts everything but pressure signals and damping. Work,
  loss and what the gas took are each booked with J: change one and the energy balance (kept to 1e-9) breaks.
- Splitting the heat exchange off a time step is wrong while the step is longer than the exchange (ns above 0.6 K): Q of
  small waves came out 20 times too low.
- Light (`light_in_time`) and the solid it warms are solved inside the Newton iterates of a step, with the mean of the
  Lorentzian along the step: photons or solid temperatures of the last step instead feed or damp waves by omega a / 2 of
  the optical spring, more than the real heat does. All parts stay midpoint rules, so compare a run with linear theory
  at (2 / a) tan(omega a / 2): the two agree to 1e-3 of the light's part, whatever the step.
  A light that rises or falls bounds the steps of the whole run (`LaserPower.longest_step`), not only of the pulse.
- Vortices in time: what the film of the moment adds to v0 is in grad phi already, down to the core. A flow solved anew
  on that film (`FilmFlow` with the present thickness) would count it twice. Never read grad phi or the slope of the
  film at a vortex itself: the error there grows on a finer mesh; `vortex_drift.FilmNow` fits over some elements.
  What it gives must be continuous in the place (no size or index of the element the vortex is in): each jump costs the
  mover dozens of tries. Nearer to an edge than an element only the image in closed form is right, no fit is.
- To check that drift against an energy integral over the film of a run, take the smooth part of the film: the dipole
  that the drift itself makes at the core travels with the vortex and does not pull at it.
- Light shift along a path without a solve per place: `vortex_light_path.shift_along` (over a film at rest, absolute, with
  the second order of the dent). `light_in_time.FlowShift` counts from the start of a run and is linear about the film
  with its dents: its absolute value is 3 to 5 % off.
- The dent of moving vortices is in `resonance_shift` (`light_in_time.FlowShift`), not in the film shown nor in the wave
  equations. Never add it to the film as a pressure without taking it out there.
- A jump of `substrate_conductance` inside a film: run and linear film differ by O(cell), not O(cell^2) (4 % of the
  growth by light at 20 cells per wavelength). Self-tests take one conductance and a pattern in the light.

## Temperature and evaporation (`thermal`, `evaporation`; couplings: `coupling/definitions_superfluid.py`)
- The heat capacity per area is rho d c + `helium_data.surface_heat_capacity`, in `thermal` as in `heating`: change both.
  A specific heat the user types is all of it (surface 0).
- The thermal energy rho d c theta^2 / T0 is not in `total_energy` or m_eff. With the losses of `FilmHeat.losses`, 2
  Im omega x (film + thermal energy) = their sum.
- Read the heat terms of a mode through `heat_of(mode)`, not `film.heat`: with a `SolidImpedance` each mode has its
  own film at its own complex omega.
- A second film with contributors overwrites what `film_heat` keeps for the loss table: build it inside
  `film_heat.aside()` and pass its modes through `own_frequencies` (as `FilmVortices.reversed_modes`).
  `solver.new_film(terms=False)` is the film without contributors.
- A warm film has ONE temperature for its waves, the area mean, whoever warms it (coupled heat physics or light):
  `FilmHeatModel.rest_on` is the only way there. `start` stays the setting (gas, source of the helium, G); a law at T0
  must keep its numbers when it is built (`FilmEvaporation.vapour`), since `film_heat` follows the waves.
- `temperature_law` cubic: G is typed at the setting, flux G (T^4 - T_s^4) / (4 T0^3) as in every run in time. The waves
  take the slope at the film on both sides, so the film and its solid stay a symmetric pair.
- What the log should say about the waves shown goes through `solver.runtime_notes` (info), warnings through the solve.
- Steady evaporation, runs in time and the waves share one law: `evaporation.gas_law` must keep the small-signal limit of
  `thermal.vapour_exchange` (same K and L*). Change both.
- Only the thickness at rest follows a coupled temperature; the waves use helium at the setting `temperature`.

## Light (`optics*`, `optomechanics`, `sharp_edges`, `typed_light`, `absorbed_light`)
- Study order: background, optical solve, `apply_optical_loads`, film waves. The optical model never contains the film
  (`thickness_error` estimates what that costs, nothing is corrected) and shares its mesh.
- The helium of filled volumes is the opposite: a material (helium_4) of the optical model, never film.
- `helium_optical_shift` is against the solid without helium, however the holes are painted: never add its hole part
  to a resonance that was solved with helium_4 there.
- Counter-propagating light fills its own rate column and the table says 'dispersive' False. Never fill g0 with that
  rate: it is no frequency shift, and `cavity_drive` relies on the mark.
- Light of order M and the film wave of order 2 M that is solved run around the axis the same way (both
  exp(-j m phi)). Its partner of order -2 M has no number: `opposite_waves` finds it in the reversed flow, by its shape.
- With a vibrating solid the rate of counter-propagating light is film + solid (`_SolidPart`, G of
  `mechanics.optomechanics_fem.TurningRates`), for the partner wave (`opposite_waves`) too: a term added to one of
  the two places alone breaks sum g^2 (with) = sum g^2 (against). With a flow amplitudes are complex: never take a sign.
- The film order is a setting, because mesh, held axis and matrices exist before the light. It is checked against 2
  |M| in validation and again by `axial_wavenumber` between the two solves.
- The pull converges slowly at sharp edges and the frequencies do not show it: a new result made of the pull at the
  walls takes `EdgeErrors.messages` too. It only warns, because within one film thickness of an edge no film is thin.
- `sharp_edges` does not cover: the moving-boundary coupling of the solid itself (`mechanics`, so `g0_solid` of joint
  modes), the arcs of `_CornerLight`, metals, corners where edges meet in 3D.
- A sweep of the helium solves the light again at every value: `SweepSpec.reuse_build` needs `RerunSolver`, which
  neither film nor cavity light is.
- Typed light has no field: its `SurfaceOpticalSamples` hold squares and an energy chosen so that `pull_density` gives
  the typed shift. Whatever reads more than that density or the spread along the film (field in the solid, normal part,
  energy, open form) asks `samples.is_typed` and refuses. Studies take the light of a coupling from
  `study_optomechanics.coupled_light`, never from `physics[coupling.optical_physics]`.
- `light_coupling` (automatic result, eigenfrequency studies with light; `definition_light_coupling.sees_light`): made
  of copies of the couplings, or of default ones, by the same `FilmOptomechanicalCoupling.evaluate`, when it is read.
  A coupling found by `is` does not know its copy: compare names (`light_heating`). A new part of the pull must go into
  `evaluate`, then both tables have it.
- Why light does not see a wave is found in `FilmOptomechanicalCoupling._sight`: a new way to be dark needs its
  words there. `ValueError`s about light and film end as 'not known' plus a warning in `light_coupling`, never stop it.
- A vibrating solid under typed light: `_TypedSolidPart` (shift_per_displacement a_x, sign of `wall_in_time.mode_signs`,
  x partner only). Not typed is nan, not 0; the runs in time refuse instead.
- In 1D with typed light `samples.mirror_factor` carries the width of the strip, `solver.mirror_factor` does not: with
  samples at hand take theirs.
- `absorbed_light` adds surface share, typed light and mirror planes to `em3d.absorbed_light.element_heat` (rate, place
  in the elements, per 1 W of the DRAWN part), which the solids use directly. It is per 1 W of the whole body, so its
  sums over the drawn part are 1 / mirror_factor; volume and surface part are one watt together. The
  pattern of counter-propagating light keeps the forward norm and has a sign.

## Heat of the absorbed light (`light_heating`)
- The solid is a wave field (`thermal.SOLID_TEMPERATURE`) on its own nodes, not on film dofs: whatever loops over
  `extra` and expects film dofs must leave it out. A film gets it by `WarmSolid.take_solid`, before the solve.
- `solver.warm_solid` (`warm_solid.WarmSolid`) is the one solid that warms: made by `heat_physics` of
  `substrate_conductance` (no light needed), or the `light_heating` itself (a subclass) when it heats. Never two.
- A coupling table without `light_heating` says how large the force left out can be (`heat_left_out`): all heat handed
  straight to the film, exact for that case, 3 to 20 times too much for heat that comes through the solid. A coupling
  that said so has `tells_heat`: the cavity_drive of a quantum study then does not say it again.
- Waves are found with the solid at T0 and then solved again (`FilmHeatModel.settled`, after `own_frequencies`): a
  search on the larger pencil finds the relaxations of the solid instead of waves.
- On a film that is warm at rest a flow has rho_s of each place (`vortex_light.local_helium`), the waves that of the
  mean temperature. Their flow terms stay energy-conserving for any v0; a splitting is off by less than the spread of
  rho_s (`_splitting_heat_notes`): 0.3 % at a spread of 0.9 % (1 to 1.16 K), 1e-5 at 0.5 to 0.66 K.
- The left vector of a wave is the wave itself (no conjugate) while the film equations are symmetric, also in a flow
  around the axis of an outline at fixed order m. In a flow on a plane or in 3D it is the wave of the reversed flow
  (`thermal.left_vectors`, `_needs_left_vectors`); the wave itself then gives, almost exactly, the force for -v0. A
  new term that breaks the symmetry otherwise must be refused, or `_needs_left_vectors` must know it.
- `LightHeating.refuse(solver)` says what is not known in any study, validation the same.
- A run in time starts from a film at rest of one temperature (`nonlinear._build` refuses another), so `solver.helium`
  is the helium of every place there. A start from a warmed film needs `local_helium` in `_Mobile`, `FilmNow` and
  `FlowShift`.
- Heat can leave the film at rest without a finite thickness (fountain effect): whoever calls `solve_static_profile`
  adds `solver.heat_to_blame(error, amount)` to its message.
- `reversed_modes` must treat the partner waves like `solve_eigenfrequencies` does the waves (own frequency, warm
  solid), else splitting and heat of the pair differ by what was left out.
- Factor K - omega B with a film temperature as it is and solve it transposed: its transpose fills up ten times more.
- Radiation pressure is a potential, so it also drives evaporation (`FilmHeat.potential_sources`). A load on phi alone
  is wrong by about 1 / Q.
- zeta is a ratio to the pressure in the closed form; g0 is the open form. `evaluate` rescales the pull, else the force
  of the heat is off by g0 / g0_closed.
- `_Light` divides by `samples.mirror_factor` what is per watt or photon of the whole body. A half drawing by a wall of
  em_fdfd_bor is no mirror plane to the library: g0 and heating are those of the drawn half, zeta is right.
  `mechanics.definition_common.half_drawing_issues` warns, for films and solids.
- Counter-propagating light: pull and heat have one pattern, 2 Re(conj(a_+) a_- ..), without a factor 1/2, while the
  coupling G of `_amplitudes` is half the pull. Rows therefore hand `2 G` to `LightHeating.rows`. The solid is then
  `HarmonicHeat(heat, m)` on the order-0 heat physics, for waves of order >= 1 in general.
- On a vibrating solid the strain couples to the same temperature field (`FilmHeat.add_solid`, expansion): ONE feature,
  that of the film, holds the heat of both, and thermoelastic damping is in Q. The solid's own `light_heating` is
  refused there. Its modes are found without heat, only the modes of the list feel it.
- Columns, the limit of a steady heating worth a warning and its text are shared with vibrating solids
  (`definition_quantum.LIGHT_HEATING_COLUMNS`, `noticed_heating`, `onset_heating`): change them there.
- `steady_photons` (`light_rest.py`) moves the working point: `rest_state` runs before each solve, `forget_rest` brings
  the cold film back. `FilmHeatModel.take_rest` then holds the warm state, and only its `laws` / `helium_at` may be
  asked for helium numbers: a feature that keeps those of the start temperature mixes two films.
- Two films at rest under light, chosen by `helium_supply`: `film` is fed along itself from a cold place (mu + int s dT
  that of the filling: thicker where warm), `gas` is isolated and dries until no more evaporates than condenses
  (thinner, very fast in T). There is no third: a warm film over cold gas without a supply has no steady state.
- The fed film leaves evaporation unbalanced in `heating_per_photon` (`steady_rise(fed=True)`); without steady_photons
  the gas is closed, so even heating is not cooled by it. The two numbers differ by far where evaporation cools.
- The rest state is of order 0 for waves of any order (`static_space`, `new_film(even=True)`, `solid(even=True)`). It
  solves the heat physics again, so every `HarmonicHeat` is built after it: `LightHeating.solid` checks `is_current`,
  keep none elsewhere. The modes, stiffness and alpha of a vibrating solid are older than it (its stage runs before).
- The light is not solved again on the warm solid: `steady_resonance_shift` is first order in dn/dT (`index_per_kelvin`,
  else the terms of a `heat_em_thermo_optic` coupling); no detuning contains it.
- Pull (`optical_deformation`, on flat films `light_pattern`), heat (`steady_photons`) and drive have photon numbers of
  their own. Nothing equates them; `pull_without_heat`, `held_light_notes` and `steady_photon_notes` tell both numbers
  where they differ.
- A heat physics warms the film only through `heat_superfluid_temperature` or `steady_photons`. Of one that does neither
  (`solver.other_solids`) `warm_solid.apart_solids` tells every wave study when it is warmer than the setting.
- The table of `optical_deformation` counts from the warm film without pull (`DarkFilm.keep`), so heat and pull are not
  counted twice.
- `absorption_rate` 0.0 is the statement "no heat" and must never become a default; empty means "from the losses of the
  materials". `HEAT_STATED` goes into the table for both.
- A solid of one temperature under an evenly coated closed film gets no net heat from a wave: zeta is 0 there.

## Vortices, pins, traps (`vortex_*`, `vortices`, `light_pattern`)
- All sources make one flow, registered once as 'vortex flow'. Read v0 again whenever vortices may have moved.
- Three core sizes, never mix them: a0 (`CORE_RADIUS`) for energy, drift and the pressure on the film at rest, r_c
  (`_cores`) for what the waves see, the capture distance for the motion.
- Whatever reads the film at rest over an area has the whole dent: the static potential of the flow carries what the
  quadrature points miss of it (`vortex_dent`, `_missing_square`). Never add a dent to such a result again; its places
  come from `_sources`, so a new kind of vortex needs an entry there. A film that answers in proportion to the pressure
  takes the core of `vortex_dent.core_growth` instead of a0, or deep dents come out up to 3 times too large.
- c3 (`_speeds`) is 0 where a sharply bent wall has f <= 0: never take its minimum over the
  film, nor divide by it. Whether a flow is too fast there: `FilmVortices._mach`.
- Whether vortices move decides what a run solves: ask `definition_vortices.moves_vortices`; a vortex_motion feature
  alone does not mean it.
- Over a `duration` vortices move on the film at rest, and the waves of that study are solved with the drawn places;
  splittings elsewhere come from `vortex_signal.SplittingResponse`, never from a flow per place. In a run in time the
  film at rest keeps the dent of the first arrangement.
- `SplittingResponse` needs real waves at rest. Those of a lossy solid are not quite real (`most_real`); beyond 3 %
  there is no response and `vortex_splitting` says so, its own rows do not need it.
- The velocity of a vortex from one solve scatters by about 1 % from place to place: read its derivatives from a fit
  over two elements or more (`vortex_orbits.StillFlow`), never from close differences. Long orbits need a velocity
  that comes from one energy, else they open or shrink.
- States of vortices change between accepted steps, never inside one. Their number can grow: histories are padded with
  NaN, `numbers` never repeat. Whatever changes one writes an event by `VortexArray.event`, before the change; whether
  pins, edges or pairs act: `VortexMotion.tracked`.
- Pairs inside the film (`vortex_pairs`): what makes one is the flow without the most that any one vortex adds, never
  the whole flow, else each pair makes the next. They come one by one at one instant until no place is left: adding
  one per step makes the number a matter of the steps. In a run in time only the ends of the film's steps are seen.
- What a run leaves for the next one (`vortex_start`): numbers of holes, edges and sites depend on mesh and feature
  order, so a file compares places. A new state of a vortex that the motion needs belongs into that file.
- On a round or 3D body `earlier_vortices` lays that flat state onto one level face (`_lay_start` of `vortices_outline`,
  `vortices_surface`), then the ways of drawn vortices go on: no flow of its own. The flat film ends at its rim, the
  body's goes on: every current of the flat run needs an edge or bore here that it runs around, else it is refused, never
  dropped. `axis_position` is a point of the flat drawing: on the axis, in 3D at x = y = 0.
- A thickness step narrower than an element makes the drift within about two elements of it wrong (20 % seen): keep
  vortices and sites four elements away, or refine there.
- Pairs of the splitting table on a plane come from the coupling of a rigid turn, never from frequencies alone: high
  orders crowd. Its rows count the modes at rest; the numbers of the waves with flow, which every other table uses,
  are `solved_pairs`.
- Rows of single sources, the field `vortex_signal` and the signals of `vortex_count` are those of the pair alone; source
  total, `splitting_<n>` along the way, `swing` and solved_splitting have the other waves in them. New output of the
  first kind must warn as `_mixing_text` does. Near a crossing the share of other waves in a pair does not bound the
  error of the splitting. First-order rows are only as good as the waves at rest in hand: every table with a solved
  number beside compares the two (`_differ`). The sign of a splitting comes from the mixed states (`pair_sizes` is signed), never from the flow in the pair.
- `eigen_solve.beyond` holds waves that the search with flow met behind those asked for (`solver.partner_modes`): only
  for finding partners, in no table, without a number and not settled by heat (`_own_frequencies` does that). Waves of a
  pair come from `vortices.solved_waves`, not from `solved_pairs`, which has numbered ones only.
- A feature for vortices that works alike on a plane and on an outline belongs into `_ALIKE_ON_ROUND`
  (definition_vortices_outline), else the hint about the faster type goes away with it.
- `vortex_splitting` and `vortex_count` share one `solver.splitting_record` (`_apply_splitting`): a condition on the first
  asks for `SPLITTING_FEATURES`.
- Counting vortices (`vortex_count`): their places are unknown but the same for all waves, and scatter grows with the
  vortices of both senses. Never average waves with independent errors, nor give a sign to a splitting that was typed
  without one.
- Outlines: vortices alone carry nothing around the axis at a pole (an end of the film on the axis). What a pole carries
  is a vortex there, a `persistent_current` (`RingFlow`).
- Single vortices on outlines (`vortices_outline`) are two things at once: for the waves a ring in `RingFlow` (their mean
  flow, all of the first order of a splitting), for energy, speed, traps and motion the whole flow (`vortex_outline.
  RoundFilm`, no mesh of its own: u = int ds / r along the outline). Traps of an outline come from its curve W(u),
  never from the searches of `vortex_traps`.
- D between the knots of a `RoundFilm` must follow its slope (exponential in u): steps of constant D converge in the
  energy but leave speeds 20 % wrong.
- A sharp rim is a kink of W: the speed jumps there and a vortex is held by both sides. Never step over it or take a
  slope on it (`RoundMotion` ends a step on it). Alone it comes to rest there: it has no orbit frequency.
- Pinning sites act on vortices by their energy and by holding them only; film and flow stay as they are, also with a
  `thickness_change`, which is a way to give the depth. That is why round bodies have them (`RoundSites`): they are the
  only thing there that is not round. What changes D beside the axis (a spot of light) has no place in a `RoundFilm`.
- Distance to a site: `PinSites._offset` alone knows the geometry, on outlines (s, phi) with the chord that is exact
  where the face unrolls into a plane. Across a sharp bend there is none: such a site is refused, never cut off.
  Points are rows of `RoundFilm.marks` there, vectors (around, along the outline).
- Next to a sharp rim the orders of the pair energy fall as 1 / m only. Broken off they leave a ripple in the force that is
  wrong by 20 % and makes the steps 100 x too short: they fade out (`_faded`). Slopes of the pair tables at a bend come
  from the line equation, never from a spline's guess: a force that jumps where two vortices swap their order traps the
  solver of the motion there for ever.
- A `RoundMotion` ends a step where a vortex enters the radius of a site and feels its force from then on only
  (`inside`): energies of sites far from it are 0, and the balance of energy needs the entry exactly.
- A post on an outline lets vortices go by the rules of the plane. Vortices alone make the circulation around the first
  edge line, so a new one takes its quanta by itself; at the last line without a pole at the start `current` pays.
- Recorded places of a vortex may lie many turns apart: never join them by lines, nor sum their distances, without the
  `turned` of the history (and the summed angle on outlines). `film_view` draws gaps, on outlines the slow drift.
- Traps on 3D faces: `vortex_traps_surface.SurfaceTraps`, the search of `vortex_traps` with the methods of `_Search` under
  "the plane" and the map overridden: a new step of the search that knows places of the plane only belongs into such a
  method. Within 2 elements of a sharp edge its energies are off by up to e0 D / 2 (table in the header of the module).
- What a film refuses by its shape (closed, through a hole) is found on the mesh, not by `check`: refuse it in
  `SurfaceFilmPhysics.finalize`, before a light of minutes is solved, never first when a table or picture is read.
- Steady light and heat under moving vortices are a matter of studies that are not time_dependent, with a `duration`
  in the vortex_motion: a text that refuses them in time names that way (`_STEADY_INSTEAD`), not light_drive.
- A ring of light with 2 M spots has 2 M waves along its trap: rays around a ring take their number from
  `vortex_traps._Waves`, a fixed one (24, 32) samples the bright spots only and reads far too deep a trap.
- Waves at rest that nearly coincide are any mixture of what the flow tells apart: never read the diagonal of their
  coupling (`FilmVortices._ring_waves`).
- 3D films have their own features of the same names (`definition_vortices_3d`), flow (`vortex_flow_surface`) and
  lines (`surface_loops`); the splitting is shared. v0 is tangent to the mesh faces, not to the ideal surface.
- The current around a handle is counted along one line. Vortices between two lines around the same handle make them
  differ, so never compare quanta of lines from two meshes; the flow does not depend on the choice.
- On symmetric solids a list of modes that ends inside a group of equal waves gives a wrong first-order splitting
  without a sign of it: take whole groups (`SurfaceVortices._modes_at_rest`).
- The drift of a vortex on a 3D film comes from an integral over a wide test function (`SurfaceFlow.slope_reads`): the
  slope in one triangle keeps an error that no mesh of the film removes, as elements there follow the nearest edge.
- Film on `MeshSpec.film_only` (`fem.film_skin`): the elements beside a face are loose and fill nothing. Take from them
  masks, sides and materials, never volumes, fields between the faces or neighbours of neighbours. A new physics type
  that runs there sets `PhysicsType.film_solids`; anything that needs the volume refuses in `_film_mesh_issues`.
- Vortices that move on a 3D film: `vortex_flow_charts.ChartFlow` (one factor, any place), on patches laid flat
  (`film_charts`). Read a vortex only through its chart, two or more elements inside its border: closer, or in a map that
  folds, the numbers are wrong by any factor without a sign (`_new_chart` refuses). So they are where a patch meets an
  edge line in one corner only: it does not know that the stream function is constant there (`FilmFaces.off_lines`, which
  gives up with `NoChart` after `OFF_LINES` rounds: call it where that is caught).
- `ChartFlow` on an uneven film (`_Around`): the drift is the slope of the energy of the mesh by construction. Whoever changes
  how D is read, the rule of an integral or a term of the energy changes the matrix, the load, `reading` and `slopes`
  together: sqrt(D) is one quadratic per element everywhere, and an element has one rule (`rules`) in all of them.
  Check with differences of `energy` a few nm apart. Coarse elements at a sharp edge then cost accuracy, no longer the sign.
- At a sharp edge the slope of D jumps by [D'], so that of the energy goes as [D'] ln(2 d / a0) with the distance d to
  it: two places 1 nm and 10 nm from an edge differ much, and no difference across an edge means anything.
- Along a sharp edge under an uneven film the energy of a vortex goes up and down once per mesh edge, nearly all of it its own
  energy, a function of its place. Neither elements half as long, nor thin rows, nor a smoothed film there help enough
  (header of `vortex_motion_surface`). For a vortex held there `vortex_crease.CreaseRipple` takes it out of force
  AND energy (from friction SLIDES on): use `_Look.energy`, never `solution.energy`, wherever a `SurfaceMotion` compares energies. Free ones beside the edge still have
  it, so capture and release ask both (`_loose`), else a vortex goes to and fro over the edge without end.
- Read twice at one place, the energy of a vortex is the same to 1e-3 e0 D only if both reads use the same chart.
- A patch is measured in metres first, then in elements of their own size (`FilmFaces.steps`): `film_only` meshes double their
  size from row to row, and a disk of 5 small elements ends within 2 large ones.
- `ChartFlow.step` returns what crossed the handle loops: whoever moves vortices adds it to the quanta of the loops, or the
  flow jumps. Charts change only in `settle`, between whole steps; places w of two charts cannot be compared.
- Moving vortices in 3D (`vortex_motion_surface`; pairs born: `vortex_pairs_surface`) stay on their own smooth face: a
  step ends on a sharp edge, where the speeds of both faces hold a vortex or let it pass, as on an outline. Rounded rims
  are ordinary film: a vortex at rest there is not `pinned`. What a wrong chart or a coarse mesh spoils is
  in `mesh_work_sum` / `turnover` (`vortex_energy_balance`), no longer in `energy_balance`: look there first.
- Speeds read from a mesh are off across the way too, always to one side: 1e-4 of the speed on 3D faces (on an uneven film
  only where the chart changes: the energy jumps by up to 5e-5 kappa^2 D / (4 pi) there), 1e-5 on flat films
  (0 on a plain disk, whose images are exact). That adds up like friction. The energy read from the mesh does not add up
  (0.1 to 1 nm of way), so both movers step back to it (`vortex_energy`, `_correct`; only over a film at rest). Whoever adds
  a force or a loss to a mover adds its energy too, or `_correct` works against it.
- So a single vortex can be trusted once friction moved it by more than about 1 nm (friction x way), however small friction
  is. One energy does not say how several vortices share it: there friction has to be larger than some 1e-5 to 1e-4.
- A run in time of a 3D film with moving vortices has no waves: `still_film.StillFilm` replaces the `FilmTimeStepper`,
  steps from record to record and refuses all that moves or heats the film. The flow in tables and picture is that of
  the start; vortices that moved are in the history only.
- Quanta of edge lines in the mover are counted with the film on the left; `SurfaceVortices.drawn_quanta` turns them into
  the lines and signs of the `vortex_table`.
- Corners of flat facets on a round shape are tips of cones and drive a vortex as 1 / distance (150 mm/s 1 nm from a
  rim's corner instead of 0.4): `SurfaceFlow.corner_speeds`, in velocity_error, with a warning, never taken off. Finer
  elements of the flow do not help, bent faces (geometry_order 2) do. Tests near a rim need those.
- On a plane the outer edge is a wall for vortices: every result about their place, energy or drift carries
  `definition_vortices.rim_notes`, which `film_ends_at_edge` silences.
- The stream function uses the thickness without the dent of its own flow (one extra static solve).
- D = rho_s d of a vortex (flow, energy, pins) is `vortex_light.film_mass`, rho_s at the temperature of each place;
  waves take `solver.helium` of one temperature. `LightShares` solves the film at rest again without the pull of
  light or without heat: every new static potential made by light belongs into `pulling_light`.
- The field `vortex_energy` is an estimate, corrected at some places by a SMOOTH surface: a membrane through them has
  a dent at every place, deeper than a trap. The numbers of `trap_table` come from exact solves.
- One standing ring of light holds nothing on its dark spots, they are saddles towards the rim. Traps lie just inside
  a bright ring whose contrast leaves the fence closed. Under an even ring the trap is a closed valley: the mesh splits
  its bottom into chance minima, so a ring trap is recognised by the hill it goes around, never by one minimum.

## Filled volumes (`volume`, `filling`)
- `mean_thickness` x `part_areas` (coated area without mouths) is all that a part holds outside its holes, menisci
  included: in small parts with steep menisci the film is thicker than the number typed. `bulk_volume` counts in the
  filling `volume` only.
- With a mirror plane `Mouth` areas and rims are of the drawn part; `FilledVolumes.extents` and `goes_through` know
  the image.
- 3D round walls need geometry order 2: flat facets have no `wall_curvature`, and the solver then only compares with
  the limit of a long hole.
- (r, z) polygons and splines have no kappa_s: a warning, not a curvature from the turns, because a mesh cannot tell a
  coarse arc from a chamfered solid (`space_curve.drawn_bends`). Tests on round walls draw circles.
- The flow gathers at the rim: frequencies converge from above, elements of a fifth of the radius give 0.5 %.

## Convex edges (`convex_edges`)
- The film has energy on lines too: what builds an energy, a force or a stiffness of the film from `solver.law` at the
  quadrature points adds that of `solver.edges_at_rest()` (None without edges). `film_about` does not have it,
  `solver.new_film` does.
- A sharp edge thins the film to 2 nm over one healing length: `profile.minimum` and local c3 are those of the edge.
  Scales of the film (step size, resolution) take `convex_edges.typical_thickness`.
- Elements longer than the healing length there (both ways, across the edge and along it) also give a ridge that is not
  real one element from the edge: 10 % too thick at 1.5 healing lengths, 24 % at 5. It turns vortices back. Waves and
  thickness need them short across the edge only, moving vortices along it too.
- `film_only` meshes get such elements by themselves (`definition_3d._film_edges`, `fem.film_edges`) from the thickness
  the settings promise. Where the film gathers in holes the faces hold less than that, so the healing length of the run
  is shorter: `solver._check_edges` measures it and has the last word.
- Self-tests against formulas for even films on bodies with sharp edges set `wall_curvature` off.

## Helium in inner corners (`corners`)
- The film space holds the film right to the corner; everything about corners is the EXCESS over it. `film_volume`,
  `mean_thickness` and the shown thickness stay those of the film.
- Terms and sources of the equation 'phi' need the rows of the corners and holes: `film.grown_inertia` and
  `film.potential_source`, not `film.inertia`. Energies need `extra['corner']` (`modes._mode`, `thermal.energy`).
- `rest_state` must not ask for `corner_helium()`: it needs the profile that is being solved.
- Light on corners is one weight used three times in `optomechanics._CornerLight` (pull, its dual push
  `corner_potential`, shift by the helium at rest): change them together.
- The push enters `solver._fillets`, not `_rest_potential`: whoever wants a corner at rest calls `_fillets`, not
  `CornerLines.at_rest`.
- In a blind round hole a corner closes at r = R / 2, but the full hole needs r > 0.56 R: in between there is no
  state, and the error of `check_feet` is right.
- With a background flow the rows of `eta` in N are `film.grown_flow` (corners below), `film.flow` those of the film.
- Heat of a corner enters the film on a line: `thermal.corner_mesh_shift` tells what the elements beside it make of that
  and warns. A term that takes heat from the film near a corner must go into its X as well.
- Without film_temperature a corner needs no fine mesh: 1e-5 from the closed forms with elements of 1 um at 100 kHz.

## Holes that fill by themselves (`hole_states`)
- The state follows from `helium_history` and the helium of this solve alone, never from an earlier solve or sweep
  value: no `start` for `rest_state` from another solve.
- Stored fields and layouts of element fields are the same in every state; `HoleStates.surroundings` marks what may
  change.
- `static_potential` may be asked on the space of a pass that fails later, with holes still open: terms work on each.
- The film law knows no corners, so a 3D hole with inner corners or flat facets fills at the limit of the largest
  circle in its mouth (`filling.largest_circle`). Without that rule a square hole stays open until films meet in its
  middle.
- Light does not follow the state. A full hole that was empty to the light is the normal case of a sweep (info,
  warning above `optomechanics.FACE_ERROR`); an open hole painted helium_4 raises.

## Vibrating solid (`wall_motion`, `linear.MovingWall`; `coupling/definitions_superfluid_motion.py`)
- eta is measured from the moving wall, phi is the potential in the frame at rest, so grad phi - u_t flows.
- `add_wall_motion` comes before every other term (`new_film`). A term then sees `film.wall` and adds its part on the
  solid with `add_wall_term`.
- The load of the motion splits into B_f (`MovingWall.flowing`, superflow through the moving wall) and B_s
  (`stretched`). Friction, entropy and heat take L phi - B_f v. `flux_stiffness` raises with a wall, `film_flux` does
  not: it gives L phi alone.
- `FilmSystem.slices` hold the unknowns of the film only, `solid_slices` the others. Energies and m_eff include the
  solid.
- The stretching term is (1/2) rho d^2 of (grad_s u)^T n, not rho_s d^2 grad_s w: only so does a body that moves or
  turns as a whole leave eta = 0 on curved walls.
- The light sees eta alone, not eta + w, because the jumps at the two faces of the film telescope. Only at the mouth
  of a full hole eta + w counts (`_mouth_motion`).
- A flow (`wall_flow.py`) is known at fixed points of the wall. Four terms, and the sum over the two joint modes hides
  a missing one: test each mode by itself. Its rates (`LinearFilm._wall_rates`) go into the capacity matrix, never as a
  term with v or a force, else false damping appears. An energy of a mode with a flow needs the parts of N and G
  (`modes._mode`).
- Film temperature over that flow (`thermal` header "Flow over a moving wall"): evaporation goes by the potential seen
  from the wall (H_eta - E v), entropy by the superflow against it (G^H a). Test: power of the drive = sum of the losses
  on a wall of any motion; every missing term breaks it. A flow is added before the temperature.
- On faces in 3D the same matrices are real and the pencil complex. `velocity` must be tangent to the mesh elements, not
  to the ideal surface (else refused), as n x grad_s psi is.
- Pairs of joint modes in 3D (`vortices_surface`): the sense comes from a pattern that turns with film and solid
  (`_solid_turns`), never from a rigid turn put into `wall_flow` (that is helium that turns over a solid at rest).
  Near a crossing the flow couples the two groups of joint modes as strongly as the partners within one.
- Joint splittings near a crossing follow the detuning: 0.5 pm of a 6.4 nm film change them by 0.2 %. Between two meshes
  or types compare them at one solid_share, tuned with the film thickness.
- A dark joint mode is a difference of two numbers (film, solid) and has the errors of both.
- Driven response (`driven_wall`): a new term that joins the wall and the film also needs its density in
  `WallForce._density`; without it every driven solve stops with "disagree". `turns` = 2 for m >= 1: the film counts a
  travelling wave, the solid's solver one standing wave.
- An uneven body has chi_xy = chi_yx without a flow only where the motion is read with the weights of the force. Else
  the flow must be turned around (`FilmVortices.reversed`) to find its part.
- Modes near the band belong in the basis of the solid, given motions are kept orthogonal to it. What is left out is
  judged after its projection on the basis, else roundoff near a mode looks like a missing part.

- Film seen from above on the face of an axisymmetric solid (`face_motion`): both drawings lie in one mesh, joined
  by radius and angle, never by element or node. A mode of order m >= 1 is two standing partners, cos and sin, with
  shapes sqrt(2) x those of the travelling wave; the fields and probes of the solid show the first (cos, along +x). The
  plane is lifted (`space.LiftedPlane`, `on_wall`), so the formulas of 3D faces serve. The film has no material of its
  own: its law waits for `follow_solid` (`beside_solid`).
- The same pair in time (`wall_in_time`): one transport term int m(h) V . u_t dA, whose linear part is B_f and G's
  partner; never add those as well. `WallInTime` keeps energy only with the photons, the gain of speed and the given
  motion of the SAME round (`FilmTimeStepper._pushing`, `take`), not with ones evaluated again after the last correction.
- Vortices hand the wall their momentum Q through jumps of v0 (`follow_flow`): whatever changes them (motion, birth,
  removal, holes) is covered. Q comes from adjoint fields read at the vortices (`_read_swirl`), never from v0 at
  quadrature points: that error jumps from element to element and shakes the solid more than a swing of 1 pm. A source
  of flow beside vortices and hole currents would have to join there. Vortices and rims see the flow against the wall
  (`FilmNow(wall=...)`). The wall answers one step later than the vortices moved: compare sums with that lag.
- Heat over that wall (`heating` header, `WallInTime.gathered`, `feel`): the helium that a stretching wall takes up
  brings no entropy, and V_T works on it as a force on the wall. Both belong together: one alone breaks the heat
  balance. A new coefficient of a `Reaction` needs its place in `WallInTime._warm_border` too (else only more rounds).
  Superfluid that turns normal hands the wall its momentum (`slow_down`), at the start of the step that takes it.
- A loss factor in time is a spring with a dashpot tuned to the bare mode, not a friction: a friction is wrong by the
  distance of a joint line from the bare mode (6 % of a line width at 6 %).
- In time the solid moves in its modes only. Its record for others is `wall.history` (`SolidHistory`), a_x and a_y at the
  place of largest motion; `swing` reads it.
- Swing of that solid (`swing`): m x its direction is half the phase between the counter-clockwise and the clockwise
  wave, turned by pi x splitting x time. A steady drive holds it at an angle instead: no splitting is read there.
  Amplitudes are those of one standing partner at its largest place; `effective_mass` of a solved mode counts the
  largest displacement of a wave that runs around, both partners at once: another mass where the solid moves along r
  and phi.
- In a run in time every line of the solid is read through a window as long as 4 / the distance to the next joint line:
  whatever it is compared with goes through the same window and the same straight line (`SwingRecord.averaged`,
  `slope`). Frequencies of the run are those of the implicit midpoint (`in_run`, `exact`), never those of a resonance
  search.

## Pictures (`film_view`; print and page: viz sub file)
- The scene is made when the result is asked for; during a run only `FilmStates` records.
- Making it must not change the solver: flows come from `FilmFlow.solve` with the factor at hand, and `n_solves` is
  put back.
- `notes` name what the solver does not know and every cut by `MAX_BYTES` / `MOVING_BYTES`, never how something is
  drawn.

## Not built (seams)
- Vibrating solid, driven: a heat physics under the film, full holes, corners, light, `heat_drive`, potentials per
  mass, reduced sweeps, a free body, viscoelastic or mixed solids and PML, a force on a face or along another axis
  than two of the drawing.
- Vibrating solid in time: films of (r, z) and 3D, a heat physics of its section and its expansion by heat (a solid of
  one temperature warms and stays in shape), the entropy of the surface that a stretch adds, `held_edge`,
  `time_tolerance`, cos(m phi) loads at m >= 1, what a load bends beyond the modes, light shifted by given
  displacements or by the y partner.
- Vibrating solid: a flow with heat of light (but for a flat film in time), full holes, corners or mirror planes,
  vortices that move against the wall but for a flat film in time, light that travels around a 3D solid, damping or
  temperature of the film with full holes, normal or compressible helium in holes, change of the attraction by
  bending, joint modes at 0 Hz, bath temperature from a heat physics, a solid deformed by the light under the film, 1D
  films.
- Film seen from above on a solid: helium on rim and underside, light (features, optomechanics,
  quantum_noise; in time typed light with `shift_per_displacement`), solids that are not
  axisymmetric, faces that are not flat.
- Vortices that move on 3D films: waves, light or heat that change in time or a vibrating solid beside them, corners
  where three sharp edges meet (the run stops there), splittings along the way, the flow at later times in the
  picture, vortices handed on to a next run.
- Light, heat and vibration on a mesh of the faces alone (`MeshSpec.film_only`): they couple within one mesh only.
  `space_surface.carry_matrix` reads film values from the volume mesh; nothing uses it yet. (`light_pattern` is no field
  of the mesh and works on either.)
- `swing`: vortices that feel the swing (over the film at rest they do not), pairs driven off resonance together
  (`response_tensor` adds them), frequency that depends on the height (only told), several drives.
- Inner corners: vortices and currents in 3D (the corner's current is a jump of the stream function) and over a
  vibrating solid, runs in time, `mode_nonlinearity`; own evaporation and heat to the wall; a strain that
  opens the corner; light solved again with this helium; corners between a coated and a bare face; planar and 1D
  films; the way of the flow through the fillet, r^3 pieces where lines meet.
- Filled volumes: helium in the ends of an oval hole that is otherwise open, light that follows the state of holes,
  menisci steeper than a graph, compressible helium, odd waves through a hole that a mirror plane cuts lengthwise;
  vortices, film temperature, runs in time and `mode_nonlinearity` with full holes.
- Films of a few layers near the Kosterlitz-Thouless transition (rho_s(T, h) enters as one function,
  `helium_data.superfluid_fraction`), helium-3. Bulk helium as an acoustic medium is the job of pressure_acoustics.
- Film fields across different meshes, mode search in a band (one target at a time), GPU assembly, reduced frequency
  sweeps (`ReducedSweepSolver`), expressions of coupled fields in the pressures of a feature.
- Heat of absorbed light: in time a light model that is solved (typed light only), light that lags (linewidth below 20
  x the wave), a 3D heat physics, light from both sides, a start from the film warmed by `steady_photons`; with
  vortices or a flow a vibrating solid (in time a flat film has it), in time also vortices that move on outlines
  (still ones thin the film at rest), any flow on 3D films, and waves that the moving dent of a vortex makes; in
  general corners, full holes, a driven response with a vibrating solid, a solid of one temperature that vibrates,
  ballistic phonons (only a warning), light that heats in planar films with a heat physics. At rest under steady
  light: helium of the local instead of the mean temperature in the waves, a photon number that follows the drive,
  heat along the film, light solved again on the warm solid (its shift is told), a pattern at rest of light from both
  sides, a vibrating solid that expands and softens (its modes and alpha are those before the light).
- Typed light: field in the solid, turning around an axis, a `cavity_drive`, `optical_deformation`, dkappa / dx.
- Periodic (Bloch) cells in 3D: the film space has no phase between opposite faces.
- Mirror parity: odd waves in 3D. A planar half drawing works with a free (even) or `held_edge` (odd) cut line, but
  its effective mass is that of the drawn half; parity sectors of a study do not know the film.
- Film temperature: gas in a small closed cell (its pressure couples all points: a dense row), waves in the gas and
  its drift, a solid thinner than the depth its heat reaches or with ballistic phonons, helium properties that vary
  along the film or change with the wave (rho_s(T) in a flow), viscous flow of the normal fluid, entropy that a
  growing surface draws in (curved or stretching walls). Holes full of helium: heat in the bulk liquid (its own
  temperature field and counterflow, ballistic phonons below about 0.6 K, wall conductance, fountain pressure s T in
  the bulk potential and at the mouth). In time: conduction along the film, a solid that warms without light, a gas
  other than a reservoir, heat from `linear_damping`, release and pair speeds of vortices that follow T.
- Steady evaporation: flow resistance and conduction of the gas, a dry spot above the critical velocity, use in a
  study of waves (stationary only).
- Light: one solve kept for a sweep of the helium, the film as a layer, light solved again on the deformed film, a
  drive that sets the photon number of `optical_deformation`, with counter-propagating light in the noise study a
  standing film wave, waves that shift the same resonance, the coupling of an uneven rim computed from its shape
  (`wave_splitting` is a number that the user gives) or together with light from both sides, a noisy laser, quadratures, anything above the threshold,
  `feedback_cooling` of film waves, `quantum_noise` in 3D (em_fdfd_3d has no cavity_drive), an optical solve for
  planar films, the pull per photon against the radius as a table from the axisymmetric type.
- Light that holds vortices: light that changes in time in a `trap_table` (a run in time has it), heat of a
  `light_pattern` without a heat physics or `steady_photons` (its table says so), light solved again on the
  dented film, the superflow that feeds evaporation in the energy of a vortex and in the ways of vortices on 3D films (it
  has sources; only told), traps of several vortices together, random paths by heat (the times are rates).
- Traps on 3D faces: films without an edge or with handles (refused), minima on sharp edges (only named), the picture of
  the traps in `film_view`, a map from fewer solves than one per mesh corner (14 ms each).
- Convex edges: corners where three creases meet, walls that change the angle of an edge as they vibrate, 45 degree
  chamfers on 3D meshes of flat facets (`convex_edges`).
- Vortices: 1D films, clusters on 3D faces, there also a flow with mirror planes;
  on outlines pairs born in the film (they need the flow all over the surface at every step, `RoundMotion` knows it at
  vortices and edges), `corner_helium` beside single ones, closed rings of film, motion in time;
  pairs and creep by heat, a rate of new pairs, waves that lose what a new vortex takes, vortices of an earlier run
  beside drawn ones, damping of waves by held vortices (`shaking_loss` reports it),
  sound of a moving vortex (`capture_loss` stands for it at a site), a generator of random sites, the 1 / r^2 tail of
  a thick disk smaller than the mesh.
- `vortex_count`: outlines and 3D films, vortices whose places depend on each other (pairs born together), quanta around
  holes as further unknowns.
- Finite heights: order m >= 1 in time (use the planar type), odd symmetry at a `held_edge` (it acts as a reservoir),
  shifts between two waves (cross-Kerr) or with damping or flow, a dry spot that opens and closes, moving contact
  lines.
