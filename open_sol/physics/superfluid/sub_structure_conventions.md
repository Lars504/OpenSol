# open_sol/physics/superfluid — conventions & gotchas

Sub file of the root `structure_conventions.md`. Helium-4 films (third sound) on solid surfaces, normal fluid clamped
(v_n = 0). The weak forms and sign conventions are derived in the module headers; this file holds what crosses modules.

## Layout
- `laws.py` plain formulas (`VanDerWaals`: U and its derivatives, optional retardation; `SurfaceLaw`: the same on bent walls and
  0 on the free surface of filled volumes); `helium_data.py` bulk helium against temperature;
  `helium_cell.py` a dose of gas shared by a whole cell (films on all walls, gas, pool); `selftests_cell.py`,
  `selftests_dose.py` (the dose with light, evaporation, time and vortices).
- `space.py` `FilmSpace` (integrals, reads, point sampling, film parts) and the planar family, `space_curve.py` 1D cells and
  (r, z) outlines, `space_surface.py` faces of a tetrahedron mesh. `exposed_facets` picks the coated edges / faces.
- `static_profile.py` thickness at rest; `linear.py` `LinearFilm` (the extensible wave system), driven and static response;
  `modes.py` eigen solve and mode data.
- `nonlinear.py` the full film energy in time (implicit, keeps energy and volume; scheme and reasons in its header), its
  records; `mode_nonlinearity.py` frequency shift of a wave with its height (static and 2 omega responses, closed form of a
  strip); `definition_nonlinear.py` their settings, features, study.
- `thermal.py` temperature of the film: `FilmHeat` (third field of a `LinearFilm`, losses by channel), `FilmHeatModel`
  (`solver.film_heat`: what features and the heat coupling give), `SolidImpedance` (the solid that warms with the wave);
  `definition_thermal.py`, `selftests_thermal.py`; `evaporation.py` `FilmEvaporation` (`solver.evaporation`: steady
  evaporation as a surface law of a heat physics, return flow); couplings: `coupling/definitions_superfluid.py`.
- `vortex_flow.py` stream function of vortices and hole currents on a planar film (`FilmEdges`, `FilmFlow`), closed form
  around an axis (`RingFlow`); `vortex_motion.py` point-vortex dynamics, release from holes and edges; `vortex_pinning.py`
  pins without any mesh (sites, rough surface, the rules of capture and release); `vortices.py` `FilmVortices`
  (`solver.vortices`: sources, pins on the film at rest, coupling to the film, totals, splitting, snapshots);
  `definition_vortices.py`, `selftests_vortices.py`, `selftests_pinning.py`.
- Light that holds vortices, planar films only: `light_pattern.py` `LightPattern` (steady light as a pattern g(x, y), a static
  potential), `vortex_traps.py` `VortexTraps` (`solver.vortex_traps`: energy of one vortex over the film, minima, passes,
  escape by heat; motion law and rates in its header), `definition_light.py` (features `light_pattern`, `trap_table`),
  `selftests_traps.py`.
- Holes full of helium: `volume.py` `BulkPotential` (flow inside, eliminated onto the mouths by `LinearFilm.extend_potential`),
  `filling.py` (`FilledVolumes` = `solver.filled`, mouths, when holes fill and empty), `definition_filling.py` (feature
  `filled_volume`, setting `wall_curvature`); `hole_states.py` (`HoleStates` = `solver.holes`, None unless `hole_filling` is
  'automatic': holes that fill and empty by themselves); `selftests_volume.py`, `selftests_filling.py` (static film),
  `selftests_filled.py` (models), `selftests_auto_filling.py`.
- `corners.py` helium in inner corners of outlines and 3D faces: `corner_lines` -> `CornerLines` (`solver.corners`,
  always found), `CornerHelium` (`solver.corner_helium()`, None without the feature), its terms in the waves
  (`LinearFilm.add_corners`) and of a moving wall (`CornerTerms.wall_terms`), derivation in its header;
  `definition_corners.py`, `selftests_corners.py`, `selftests_corners_coupled.py` (moving wall, light, evaporation).
- `wall_motion.py` the film on a vibrating solid: `SolidModes` (taken from `modal_overlap_data` of the solid's solver),
  `WallMotion` (`solver.wall_motion`), `moving_wall` -> `linear.MovingWall`; derivation in its header;
  `selftests_wall_motion.py`; coupling type in `coupling/definitions_superfluid_motion.py`.
- `optics.py`, `optics_bor.py`, `optics_3d.py`: surface samples of an optical resonance, pull, coupling, optical potential.
- `sharp_edges.py` what the mesh misses of the pull at sharp edges of the solid (`edge_errors` -> `EdgeErrors`),
  derivation in its header; `optics.element_permittivity` gives it the light's materials.
- `optomechanics.py` where light meets the waves (`FilmOptomechanicalCoupling`, `OpticalDeformation`, `film_mode_weights`);
  `definition_optomechanics.py`, `selftests_optomechanics.py`.
- Pictures: `film_view.py` makes a `core.film_scene.FilmScene` of any solved film (its lists of arrays: places, lift
  directions, waves, states in time, flow, vortices, corners, bodies); `definition_film_view.py` gives it as the automatic
  result `film_view`; `selftests_view.py`. Print figures and the page are in `viz` (`film_figure.py`, `film_viewer.py`).
- `solver.py` `SuperfluidFilmBase` (static thickness, resonances, driven response, shown fields, registration points),
  `solver_flat.py` planar and 1D films, `solver_outline.py` (r, z) outlines and `solver_surface.py` faces of 3D solids (which
  faces are free, closed gaps; 3D also point reads, surface triangles, VTK text),
  `renderer.py` the field names.
- `definition.py` type `superfluid_film` and the registration of every film type; `definition_axisymmetric.py`,
  `definition_3d.py` (with `film_surface`, `mode_shapes`);
  `definition_common.py` settings, features and validation all share; `definition_estimates.py` memory, time, solve
  methods; `definition_topics.py` the list of topic modules; `selftests.py`, `selftests_surface.py` (3D) closed forms and
  templates.
- Everything is host numpy, scipy inside functions; the mesh carries the film, the film is never meshed as a layer.

## Conventions
- eta and phi share one Lagrange space (P2 by default). Topic code uses the `FilmSpace` interface only, never the family.
- Coefficients live at the film's quadrature points: a number, (m,) per film element or (m, q). A coefficient of a mesh
  element comes through `from_mesh_elements(values, 'solid' | 'outer')`; `parent_elements` of a planar or line film are
  the film's own elements.
- exp(+j omega t), peak phasors. Modes and responses store phi_amplitude = phi^; the potential's phasor is j phi^. A
  topic never handles this: `LinearFilm.add_rate_term` / `add_field` take real time-domain equations.
- Outline of order m: fields ~ exp(-j m phi) and dA = 2 pi r ds, so quadratic forms (energies, m_eff) are those of the
  TRAVELLING wave; the pattern cos(m phi) at rest has half. This is what `optics.counter_propagating_vacuum_rate` expects.
- Outline arc direction s: the solid on the left, n = (t_z, -t_r) outward. Reference coordinate of an edge: 0 at its lower
  mesh node, whatever the arc direction (`forward`).
- A film field at points of another module's facets: `space.sampling_matrix(entities, reference)` on the SAME mesh (edge
  parameter or face barycentrics, as `SurfaceOpticalSamples.reference`); its transpose times (weights x force density) is
  the exactly dual load. No transfer between different meshes.
- rho_s is a coefficient that may depend on temperature AND thickness: terms that need d(rho_s h) / dh take it as an own
  argument (`add_background_flow(mobile_density=)`), never assume rho_s.
- `static_space` (order 0, nothing held) and `space` (order m, held dofs) have the same dofs, elements and quadrature points:
  a dof or element array of one is valid on the other.
- Filling: a mean thickness is held per connected part, a volume over all parts together (one chemical potential), bath, gas
  and dose set the chemical potential. The waves conserve the volume of each part in every case.
- `helium_dose`: the drawn film is a test body, never part of the balance of the cell (a warning above 1 %); mu = 0 is the
  surface of the pool, or the bottom of the cell without one, so V holds g x (sample_height - level). `helium_amounts` holds
  the scalars of the last static solve.
- A new filling kind enters `solver.FILLINGS`, `_held_amount`, `definition_common.filling` / `_amount_issues` /
  `_expected_film` (raises for an unknown one) and `scalar_names`.
- Shown fields are per grid element: a planar or line film on itself, an outline on the elements at both sides of each film
  edge. Values along the film come from `film_profile` / `solver.arc_profile`. Resonances are scaled to a largest eta of 1 m.
- Default shown field: `film_eta_re` where the run solves waves (`renderer.WAVE_STUDIES`), else `film_thickness`. The built
  renderer decides; the type's `output_fields` cannot know the study and lead with `film_thickness`.
- `solver.state_revision` rises with every change of the shown state (static solve, `show`, `show_later`, restore): readers
  that cache fields compare it. A new way to change the shown fields must raise it.
- Views unfolded over the axis (`core.mirror`): scalars and `s` / `phi` components take the factor (-1)^m on the other side
  (`TURNING_FRAME_TYPES`). The one-choice setting `geometry` exists for views and couplings that ask for an axisymmetric partner.
- `alpha_vdw` typed in a film feature wins over the material array; a film without either is an error, never 0.
- On an outline or a 3D solid a face is free unless the element beside it belongs to a film object, a material with solid
  data (`definition_common.is_solid`), an `uncoated_solid` object or the ring outside the window. Elements whose final material
  is in `definition_common.EMPTY_MATERIALS` (a hole painted as vacuum) are taken out of film and uncoated objects, so hole
  walls are coated. Faces on the window sides never carry film; a film ends there, free. A flat film (planar, 1D) follows
  the selected objects only: an empty material on them does not cut it and gives one warning (`FlatFilmPhysics._warn_empty`);
  cut its holes out of the coated object (a difference).
- Mirror planes (`core.mirror`, 3D type): the free edge on the plane is the even wave, the only one found. The drawn film is
  1 / `solver.mirror_factor` (2 per plane) of the whole: masses are of the whole film (multiply by it, once, where a mode's
  `effective_mass` is read), areas, volumes and the optical pull per amplitude of the drawn part.
- `solver.surface_geometry()` gives the 3D film as flat triangles between its dofs (a P2 face in 4), row i = dof i;
  `solver.film_point(position, what)` the dofs and weights that read a film field there.
- In a time-dependent run `solver.shown` is the real state now (eta = h - film at rest, phi^ = -j phi), `film_thickness` is h,
  and the element fields are computed when `state()` is read (`show_later`). The rest state stays the reference: it may move
  (couplings, vortices), the energy it brings counts as work.
- Energies of a run in time are measured from the film at rest and differences only enter (`energy_remainder`,
  `mean_potential_change` of `laws.py`): never subtract two total energies, waves of 1e-13 m would drown.
- Self-tests type the liquid and the coefficient (float64 settings): material arrays are float32.
- Temperature (field, equation, source slot and `extra` entry all named 'temperature'): theta = T - T0 [K], T0 the setting
  `temperature`. Superflow carries no entropy, the gas stays at p0, T0. Its energy rho d c theta^2 / T0 is NOT in
  `total_energy` or m_eff: with the losses of `FilmHeat.losses`, 2 Im omega x (film + thermal energy) = their sum.
- The injected temperature has one value per mesh node, then per mesh edge; a film reads it at its own `dof_entities`
  (the trace on its edges or faces). Only the thickness at rest follows it, the waves use the helium at T0.
- A solid with a `SolidImpedance` makes the film operator depend on omega (`FilmHeatModel.at_frequency`): the eigen solve
  uses Re omega of the target, then `own_frequencies` solves every mode again at its own complex omega; driven solves
  rebuild the film per frequency. Read the heat terms of a mode through `heat_of(mode)`, not `film.heat`.
- Steady evaporation: helium leaves with the latent heat at fixed mu_0, L_f(T) + T s(T) = L_f(T0) + T0 s(T0) + 5/2 R (T - T0),
  not with L_bulk(T). The law must keep the small-signal limit of `vapour_exchange` (same K, L*). A closed gas balances
  each film part (int J dA = 0), and the heat physics solves its x together with the temperature. The return flow has
  stiffness(rho_s d) chi = +load(J).
- Light: the study order is background, optical solve, `apply_optical_loads`, film waves. The optical model never contains the
  film (thin film; `thickness_error` estimates, nothing is corrected) and shares its mesh. A film without an enabled
  `optomechanical_coupling` is a background physics: solved before the light, so `optical_deformation` refuses it.
- The pull converges slowly at sharp edges, the frequencies do not show it: whoever adds a result made of the pull at
  the walls takes `EdgeErrors.messages` too. It only warns: within one film thickness of an edge the thin film itself is
  wrong.
  Not covered: the solid's own moving-boundary coupling (`mechanics`, so `g0_solid` of joint modes), the arcs of
  `_CornerLight`, metals, corners where edges meet in 3D.
- `helium_optical_shift` (pull x `profile.thickness`, the height of the dip on mouths, plus `filling_shift`) is against the
  solid without helium, however the holes are painted: never add its hole part to a resonance solved with helium_4 there.
- A sweep of the helium solves the light again at every value: `SweepSpec.reuse_build` needs `RerunSolver`, which neither film
  nor cavity light is.
- Scattering forward (film order 0; 3D any wave) is a frequency shift: g_om, g0. Counter-propagating light needs film order
  2 |M|; the film order is a setting, because mesh, held axis and matrices exist before the optics, and is checked in
  validation and again by `axial_wavenumber` between both solves. Its rate has an own column, the dispersive columns are NaN
  and the table says 'dispersive' False: `cavity_drive` refuses it. Never fill g0 with it.
- `film_wave` 'standing' needs waves of order +-m at one frequency: with a flow around the axis it is refused, in
  validation (several coated objects: a warning) and per wave in `evaluate` (`relative_splitting`).
- Mass and zero-point motion take `mirror_factor` once, the pull never; the axisymmetric type gets its factor from the topic's
  `set_up`. Only `optical_chemical_potential` uses `SurfaceOpticalSamples.mirror_factor` (photons of the whole body).
- `OpticalDeformation.potential` returns values at the film's own quadrature points: `bind` picks the optical rule that has
  them and raises if a changed film rule no longer matches one.
- Bath of a film wave: temperature points lie 1e-3 of an element inside the solid, where the heat physics has its elements.

### Vortices and persistent currents
- All sources of a film make one flow, registered once as 'vortex flow' (background velocity, static potential, linear
  term). n > 0 turns counter-clockwise; on an outline seen from +z. v0 lives at the quadrature points, the same on
  `static_space` and `space`; read it again whenever vortices may have moved.
- The pressure (w / rho) v0^2 / 2 of the flow belongs to `static_potential` alone: a time stepper adds v0 . grad phi and
  |grad phi|^2 / 2, never v0^2 / 2 again. The stream function uses the thickness WITHOUT that dent (one extra static solve).
- Three core sizes: a0 (`CORE_RADIUS`, energy and drift only), r_c (`_cores`: the waves see solid-body rotation inside), the
  capture distance of the motion. |v0| >= c3 is refused, a single vortex never exceeds c3 / 2 outside r_c.
- One factor of the stream function serves every arrangement: moving vortices changes right-hand sides only. A planar flow
  makes the pencil complex Hermitian (booked as `_damped` in the estimates), a ring flow leaves it real.
- `solver.new_film(terms=False)` is the film without contributors (waves at rest of the splitting table).
- A second film with contributors (`FilmVortices._reversed_modes`) overwrites what `film_heat` keeps for the loss table:
  build it inside `film_heat.aside()`, and pass its modes through `own_frequencies` like those of the film itself.
- Pairs of the splitting table on a plane come from the coupling of a rigid turn, never from frequencies alone: high
  orders crowd.
- Film edges, a `held_edge` too, and the cut line of a half drawing are walls for the steady flow.
- Vortices move through `vortex_motion` only: as time participant of a film stepped in time (the film at rest keeps the dent
  of the first arrangement), or over a `duration` on the film at rest; the waves of the study then still see the drawn places.
- A thin or thick region that the mesh resolves needs no pin: the flow energy depends on the local thickness. `pin_site` is for
  places far smaller than an element. A hole filled with helium is thick film, it pushes vortices out and holds no
  `hole_quanta`; only a hole of the film does.
- A thickness step narrower than an element makes the drift of a vortex within about two elements of it wrong (20 % seen): keep
  vortices and sites four elements away or refine there.
- Pins: `VortexArray.held` is `FREE`, the number of a site or `SURFACE`; a held vortex sits at the centre of its site and is an
  ordinary source for flow, splitting and energy. State changes happen between accepted steps, never inside one.
  `FilmVortices._sites` holds the pins as given, `_pin_sites` with depths [J] from the film at rest (made again with the film).
- One `Pinning` per moving `VortexArray`: it keeps the ledger of energies and the random generator. `motion.reset()`
  starts both anew (every `trajectories`, a run in time that begins again). A new film at rest only changes its `sites`.
- The number of vortices can grow (release from holes, nucleation): histories are padded with NaN, `numbers` never repeat.
- `solution_state` of the film copies the vortices, pins and history: the mover works in place. New state of a mover or pin
  must join it, else a run resumed from a snapshot differs silently. The same holds for what a static solve leaves
  beside `profile` (`mouth_slopes`).
- Whether vortices move decides what a run solves: ask `definition_vortices.moves_vortices` (a vortex_motion alone does not).
- A vortex in a minimum of its energy W circles AGAINST its own sense (x' = -M grad W, `vortex_traps.mobility`), and it is
  drawn to thin film with the logarithm of the length of the dent, not of the film: a ripple k has ln(2 / (k a0)) - 0.577.
- `trap_table` reads the whole static thickness (light, substrate, fountain pressure of a coupled heat physics) and describes one
  vortex alone. Its numbers come from exact solves; the field `vortex_energy` is an estimate
  corrected at some places by a smooth surface (a membrane has a dent at every place, deeper than a trap).
- Escape by heat: Langer's rate alone is far too fast at small friction (loss per orbit << k_B T): `time_held` has the factor
  P Y(loss / (P k_B T)) for P passes about as low (they share the loss), `held_at_least` has P only. A round trap has a ring of
  passes, not a saddle: own formula, by friction only. Low walls between the passes: a time at small friction only.
- The pass of a trap is where the vortex really gets away (a trap as deep, an edge): `_Basins` merges hollows below 1 k_B T (at
  0 K 5 % of the host) into the deeper one. Minima and passes with the wrong curvatures get no numbers.
- `trap_table` uses the local temperature: that of the solid below with a coupled heat physics, else the typed one.
- `light_pattern`: the peak is the largest value ON the film, not that of the formula. Heat is not in it and usually wins.
- One standing ring of light alone holds nothing on its dark spots (they are saddles towards the rim). Traps lie just inside
  a bright ring whose contrast leaves the fence closed.
- Holes of an array cannot be selected one by one: `persistent_current` takes positions, one point per hole.

### Filled volumes and bent walls
- With `hole_filling` 'drawn' a hole is full because a `filled_volume` feature says so (painting helium_4 only warns); the run
  checks that the state is possible. Between the two limits of `filling.py` open and full are both stable. Its elements are never part of the solid.
- `space.free_surface` marks the mouths: film elements of both spaces, whatever the film features coat. There `profile.thickness`
  is the HEIGHT of the liquid over the faces around, of either sign; the law, alpha and c3 mean nothing. Never take
  minima, means, speeds or logarithms over them: use `solver.film_elements`, `space.film_dofs`, `_local()`.
- Films around the mouths of one volume are one part with one chemical potential, joined by `space.links`.
- `mean_thickness` x `part_areas` (coated area without mouths) is what a part holds, its menisci included: in small parts with
  steep menisci the film is thicker than the number typed. The helium inside (`bulk_volume`) counts in the filling `volume` only.
- `wall_curvature`: kappa > 0 hollow. Flat mesh facets have none: 3D round walls need geometry order 2, else the solver only
  compares with the limit of a long hole (`filling.faceted_bends`).
- The meniscus is a graph over a flat mouth: error about the slope squared (`solver.mouth_slopes`, mean around each
  rim), 0.9 and more is refused.
- A mirror plane that cuts a volume hides a part of it: `Mouth` areas and rims are of the drawn part (no rim on the
  plane), `FilledVolumes.extents` and `goes_through` know the image (`solver.mirror_axes`).
- The flow gathers at the rim of a hole: frequencies converge from above, elements of about a fifth of the radius give 0.5 %.
- Vortices, currents, film temperature, runs in time and `mode_nonlinearity` refuse filled volumes: `vortices.py` divides by the
  thickness, the others know the layer only.
- The optical model holds the helium of filled volumes as material (helium_4), never as film: `thickness_error` is 0 on mouths.

### Helium in inner corners
- The film space holds the film right to the corner; everything about corners is the EXCESS over that (A, its
  derivative, flow, heat capacity). `film_volume`, `mean_thickness` and shown thickness stay those of the film.
- The field 'eta' grows by a, the change of A at the dofs of the lines, like 'phi' by the interior of holes; both at
  once work. Terms and sources of the equation 'phi' need its rows: `film.grown_inertia`, `film.potential_source`, never
  `film.inertia` alone (wrong shapes raise). Energies need `extra['corner']`: `modes._mode`, `thermal.energy`.
- The rows of a have no rate of a: infinite frequencies only, never a slow one.
- Vibrating solid: `moving_wall` adds the corner shares to B, B_f and Ma; the rows of a in C are a field of their own,
  `MovingWall.lifted_corners` (needed exactly when the film has corners).
- Light: `optomechanics._CornerLight` samples the solved field on the arcs of `CornerHelium.arcs` (pull on a, and its
  dual, the push `corner_potential`) and below them (shift by the helium at rest): three uses of one weight, change them
  together. The push enters `solver._fillets`, not `_rest_potential`, which holds V of the light at the walls: whoever
  wants a corner at rest calls `_fillets`, not `CornerLines.at_rest`. Points in another material than the ambient do not
  count, `hidden` is their share.
- A corner on a wall that bends into a blind round hole closes at r = R / 2, but the full hole needs r > 0.56 R (slope
  R / (2 r) < LARGEST_SLOPE): in between there is no state, `check_feet` says so.
- Evaporation: the faces under a fillet exchange as if bare (its round surface is smaller than they are, by 2 G r per
  length); the return flow does run along the corner.
- Without the feature the corners only serve a warning. What does not know them is refused in
  `definition_corners.validate` and again in `solver.refuse_corners`: a new topic with a term on the film lifts or
  extends both.
- `rest_state` must not ask for `corner_helium()` (it needs the profile that is being solved).
- A corner line is judged by reach (`check_feet`) at rest and by speed (`check_speed`) per wave; both raise far outside.
- Mesh: the effect needs no fine mesh at the corner; the closed forms are met to 1e-5 with elements of 1 um at 100 kHz.

### Holes that fill by themselves
- Candidates come from the drawing (`definition_filling.hole_places`): what differences cut away and objects painted empty or
  helium_4, cut into connected pieces by `HoleStates.find`. A piece is a hole when it passes every check of a filled volume.
  The outline must be in the mesh: always with gmsh, elsewhere only where grid planes follow it (error or warning).
- The state follows from `helium_history` and the amount of helium of the solve alone, never from an earlier solve or sweep
  value. Keep it so: no `start` for `rest_state` from another solve.
- A state change exchanges `static_space`, `space` and all that depends on them: a solver attribute that is built from a film
  space goes into the class attribute `space_parts` of its family, or is recomputed when `solver.static_space` is another
  object. Topics must not keep film element, dof or quadrature arrays across `solver.invalidate()`.
- The film law knows no corners (flat walls have no bend; corner_helium does not enter it): a 3D hole with inner corners
  or on flat mesh facets fills at the limit of the largest circle in its mouth (`filling.largest_circle`), once its
  meniscus holds. Without that rule a square hole would stay open until films meet in its middle.
- A narrow oval hole has films at which it is neither open (its ends fill) nor full (its middle retreats): an error with the
  range (`HoleStates._impossible`), in a sweep a noted value. Helium in the ends alone is the state that is missing.
- A coarse rim matters little: gmsh elements of 25 to 60 nm (order 2) at a film bend of 10 nm find the filling film of holes of
  70 and 100 nm to 0.5 %; badly shaped curved elements shift it by up to 3 %.
- Stored fields and layouts of element fields are the same in every state (`HoleStates.surroundings` marks what may change).
- `static_potential` may be asked for on the space of a pass that fails later (holes still open): terms must work on each.
- What filled volumes refuse is refused when the first hole fills (`HoleStates._refuse`), with 'removing' at once.
- Light does not follow the state. A full hole that was empty space to the light is the normal case of a sweep: an info, and
  a warning only when the mouths carry so much of g0 or of the push that it is off by more than `optomechanics.FACE_ERROR`.
  An open hole painted helium_4 raises (the film faces no surface there).

- Vibrating solid (`solver.follow_solid`, `join_modes`, `LinearFilm.add_wall_motion`): eta is measured from the moving wall and
  phi is the potential in the frame at rest, so grad phi - u_t flows. Pencil unknowns: phi (film, interior of the holes),
  solid_rate v, eta, solid a; a = amplitudes [sqrt(kg) m] of solid modes of unit modal mass (order m >= 1: of the travelling
  wave, twice the standing one); `WallMotion.peak_amplitudes` turns them into metres of the solid's own shapes. Conserved
  per part: rho int eta dA + c^T B a. `FilmSystem.slices` hold the film's unknowns only (`solid_slices` the others). Joint modes
  are scaled to 1 m of the larger of |eta| and the wall's |u|; energies and m_eff include the solid.
- The added stretching term is (1/2) rho d^2 of beta = (grad_s u)^T n, not rho_s d^2 grad_s w: only so does a body that moves
  or turns as a whole leave eta = 0 on curved walls. Edges of a coated box need no terms (those of the two faces cancel).
- `add_wall_motion` comes before every other term (`new_film`): terms then see `film.wall` and add their part on the solid with
  `add_wall_term`. The load of the motion splits, B = B_f (`MovingWall.flowing`: superflow through the moving wall) + B_s
  (`stretched`): friction, entropy and heat take L phi - B_f v. `flux_stiffness` raises with a wall, `film_flux` does not.
- Light on joint modes (`optomechanics._SolidPart`): pull of eta + a_j x the rates of the solid's own coupling, whose table the
  same stage filled just before. eta alone, not eta + w: the jumps at the two faces of the film telescope. At the mouth of a
  full hole there is no solid, eta + w counts (`_mouth_motion`). A dark joint mode is a difference of two such numbers.
  The solid may have only one enabled coupling to that light (two would leave open which part belongs to g0).
- What the basis of solid modes lacks is silent in the numbers: `join_modes` warns when the target of the film lies
  outside the band the solid was solved in, and notes free rigid motions (the solid's solve drops them: no recoil).
  Damping the solid computes after its solve (thermoelastic, gas films) is not in the joint Q (`OUTSIDE_DAMPING`, a
  validation warning).

## Extending the types (topics)
A topic is a runtime module plus `definition_<topic>.py`, added to `definition_topics.TOPICS` (its header lists the optional
attributes: FEATURES, FLAT_FEATURES, AXISYMMETRIC_FEATURES, SURFACE_FEATURES, NOT_ON_SURFACES, SETTINGS, STUDIES, SCALARS
(these also per type), SOURCE_SLOTS, validate, set_up). Its apply callbacks register on the solver, each name once; every callable
gets the solver first:
- `add_static_potential(name, f)`: `f(solver, space) -> V` [m^2/s^2] (real; number, (m,) or (m, q)), on the space of order 0.
- `add_linear_term(name, f)`: `f(solver, film)` calls the `add_*` methods of the `LinearFilm`.
  With `f.runs_last = True` it comes after the others: evaporation needs the complete restoring matrix and `film.flow`.
- `add_drive(name, f)`: `f(solver, film, omega) -> {equation: load (n_dofs,)}`; loads on one equation add up.
- `add_mode_observer(name, f)`: `f(solver, eigen_solve)` after each resonance solve, before resonance 1 is shown;
  `eigen_solve.modes` nearest first. `add_response_observer(name, f)`: `f(solver, response)` per driven frequency.
- `add_source_slot(name, f)`: `f(solver, array)` takes what a coupling injects; the slot also goes into SOURCE_SLOTS.
- `set_time_stepper(stepper)` (one): installed by `definition_nonlinear.set_up` in a time_dependent study only; elsewhere
  `solver.time_stepper` is None and its features register nothing.
- `add_time_participant(name, participant)`: `advance(solver, state, t, dt)` after every accepted (sub)step with a read-only
  `nonlinear.FilmState` (thickness, phi, eta at t + dt), and `dt_limit()`.
- `solver.time_stepper.add_drive` (potential per mass at a time, on the quadrature points), `add_initial`, `add_record`.
  The run refuses every linear term it has no counterpart for: a topic that adds one calls `time_stepper.include(name)`.
- `add_record(record)`: `reset()`, `sample(solver, response)`; `show(ShownWave)` displays any (eta, phi_amplitude).
Whatever changes an input of the static thickness or of the linear film calls `solver.invalidate()`: the chain law ->
profile -> film -> eigen_solve / response is rebuilt lazily. Contributors run again at every rebuild, so they read coupled
values when called, never at registration.
- A study that solves modes joins `definition_common.EIGEN_STUDIES` (role 'eigen', estimates, checks and the first shown
  field follow it), a drive feature `DRIVE_FEATURES`, and one with which waves decay `DAMPING_FEATURES` (target > 0, complex
  sizes in the estimates). A further wave field also counts in `definition_common.film_fields`.
- `solver.optomechanical_couplings` is the list the optomechanics and quantum studies read; the feature of that name
  fills it.
- A further family subclasses `SuperfluidFilmBase` with `_new_space`, `_held_dofs`, `_film_ready` (sets
  `element_sizes`, `display`), `_height`, `n_grid_elements`, `renderer`, and is registered in `definition.register`.

## Gotchas
- phi = const on a film part is an omega = 0 null vector of the pencil, and with int eta conserved it sits in a 2 x 2 Jordan
  block: use `solve_film_modes`, never a plain shift-invert of `FilmSystem`.
- m_eff = eta^H A eta / omega^2, not int rho d eta^2 (the helium moves along the surface).
- Degenerate modes (disk x / y pairs, equal separate films) are complete and energy-orthogonal but arbitrarily rotated;
  `cut_multiplet` says that a partner was left out.
- A held volume is int h dA: on a line it is a cross-section times the depth. Areas, volumes, masses and energies of a 1D model are
  per metre across: results that list them change the unit there.
- The static thickness is stiff in h: start from `solve_static_profile`'s own guess or a neighbouring solution, never from 0.
- Matrices of a space share the index arrays of its pattern: never sort, prune or eliminate zeros in place.
- `FilmSystem` is rebuilt after add_*: an older `DrivenFilm` refuses to go on.
- A further field adds as many relaxations (Re omega = 0) as it has dofs, at a distance >= the target from it, in cold helium
  a cluster of one rate that ARPACK never resolves: never ask it for the pairs nearest the target, `modes._Search` searches an
  operator in which waves come first (header "Further fields"). Where relaxations are as near as the farthest wave wanted
  (`FilmModes.crowded`, a run warning) only waves near 0 Hz or damped within a period can be missing. A wave needs
  Q > 0.005 to be listed.
- Long waves of a strip have the exact resonance omega(2 k) = 2 omega(k) without surface tension: they steepen, and no
  amplitude-dependent frequency exists (`mode_nonlinearity`: nan with a warning).
- Steps in time are stable at any length, but a front steeper than the elements makes the film undershoot (rupture error):
  finer mesh, not only shorter steps. Without surface tension every wave breaks in the end.
- `helium_data` holds bulk entropy and heat capacity: films of a few nm have more below about 1 K (surface excitations).

## Not built (seams)
- On a vibrating solid (coupling solid_superfluid_motion; its `STILL_FEATURES` lists what is allowed): drives and driven
  responses, flow and vortices, counter-propagating light, damping or a temperature of the film with full holes, normal helium
  in holes, compressible helium, the change of the attraction when the wall bends, joint modes at 0 Hz, a bath temperature from
  a heat physics, the solid deformed by light under the film; planar and 1D films.
- Helium in inner corners: with vortices, in time, in `mode_nonlinearity`; its own evaporation and heat to the wall; a
  strain of the solid that opens the corner; the light solved again with this helium; corners
  between a coated and a bare face, planar and 1D films; the way of the flow through the fillet, r^3 pieces where lines
  meet.
- Helium in the ends of an oval hole that is otherwise open; an optical model that
  follows the state of holes; menisci steeper than a graph; compressible helium in filled volumes; odd waves through a hole that a mirror plane cuts lengthwise.
- Few-layer films near the Kosterlitz-Thouless transition: rho_s(T, h) enters as one function
  (`helium_data.superfluid_fraction`).
- Bulk helium as an acoustic medium is pressure_acoustics' job; helium-3 films.
- Film fields across different meshes; mode search in a frequency band (one target at a time); GPU assembly.
- Periodic (Bloch) cells in 3D: refused in validation; the film space has no phase between opposite faces.
- Mirror planes with their parity (core.mirror): odd waves in 3D (`held_edge` on a mirror plane is refused); in a planar
  model a half drawing works with a free (even) or `held_edge` (odd) cut line, but its effective mass is that of the drawn
  half; study parity sectors do not know the film.
- Film temperature: in the waves, gas in a small closed cell (its pressure would couple all points: a dense row), waves in
  the gas and the drift near the surface, a solid thinner than the depth its heat reaches or with ballistic phonons,
  helium properties that vary along the film, viscous flow of the normal fluid; a temperature in time-dependent runs.
- Steady evaporation: flow resistance and conduction of the gas, what happens above the critical velocity (a dry spot),
  use in a study of waves (a coupling out of a film those studies solve is refused; stationary study only).
- Light: one solve kept for a whole sweep of the helium; the film as a layer of the optical model and light solved
  again on the deformed film; a drive that sets the photon number of `optical_deformation`; cooling and readout with
  two counter-propagating light waves; `feedback_cooling` of film waves; `quantum_noise` in 3D (em_fdfd_3d has no
  cavity_drive); an optical solve for planar films (`light_pattern` takes the pattern and the pull as given); the pull per photon
  against the radius as a table from the axisymmetric type.
- Light that holds vortices: light switched or moved in time, its heat from the light itself (only through a coupled heat
  physics), the light solved again on the dented film, traps of several vortices together, traps on outlines and faces of 3D
  solids, motion shaken by heat (the times are rates, no random path).
- Vortices on faces of 3D solids (the stream function is written for the drawing plane and for outlines; the features are in
  `NOT_ON_SURFACES`) and on 1D films; single vortices off the axis of an outline (only their mean flow around it: no motion,
  no mixing of azimuthal orders); pins on outlines and faces.
- Vortices: pairs that appear inside the film, creep of held vortices by heat (the pin table shows depth and barrier over
  k_B T), damping of waves by held vortices (`shaking_loss` reports it), the sound a moving vortex sends out (`capture_loss`
  stands for it at a site), a generator of random sites, the 1 / r^2 tail of a thick disk smaller than the mesh.
- Finite heights: azimuthal order >= 1 in time (planar type instead), odd symmetry at a `held_edge` (it acts as a reservoir),
  shifts between two different waves (cross-Kerr), shifts with damping or flow, a dry spot that opens and closes, moving
  contact lines.
- Reduced frequency sweeps (`ReducedSweepSolver`); expressions of coupled fields in the pressures of a feature.

## Pictures (film_view)
- The scene is made when the result is asked for, never during a run; only `FilmStates` (heights and velocities of a run in
  time) records along the way. Nothing it does may change the solver: it solves flows with `FilmFlow.solve`, the factor at
  hand, and puts `n_solves` back.
- What a film gains in future (a new source of flow, a new body of helium) is invisible until `film_scene` fills the matching
  part of the scene. Leave out what the solver does not know and say so in `notes`; how something is drawn is for the
  picture to say, not for `notes`.
- `film_traps` reads what `VortexTraps.analyses` keeps; the search never runs a second time for a picture. Traps of its
  map that the exact solves did not find are left out.
- Moving vortices: `moving_flow` holds the flow at up to 32 recorded moments (`_flow_moments`: equal steps of the way,
  and both sides of every catch, release, loss). The history names vortices by number (row number - 1), the scene lists only
  those that ever show. `VortexHistory.quanta_of` has the first quanta of each; `_quanta_at` replays unequal pairs.
- Bounds: `MAX_BYTES` for waves and for states in time, `MOVING_BYTES` for the flow of moving vortices; every cut leaves a
  note in the scene.
