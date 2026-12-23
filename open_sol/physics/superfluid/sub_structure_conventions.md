# open_sol/physics/superfluid — conventions & gotchas

Sub file of the root `structure_conventions.md`. Helium-4 films (third sound) on solid surfaces, normal fluid clamped
(v_n = 0). The weak forms and sign conventions are derived in the module headers; this file holds what crosses modules.

## Layout
- `laws.py` plain formulas (`VanDerWaals`: U and its derivatives, optional retardation); `helium_data.py` bulk helium
  against temperature.
- `space.py` `FilmSpace` (integrals, reads, point sampling, film parts) and the planar family, `space_curve.py` 1D cells and
  (r, z) outlines, `space_surface.py` faces of a tetrahedron mesh. `exposed_facets` picks the coated edges / faces.
- `static_profile.py` thickness at rest; `linear.py` `LinearFilm` (the extensible wave system), driven and static response;
  `modes.py` eigen solve and mode data.
- `optics.py`, `optics_bor.py`, `optics_3d.py`: surface samples of an optical resonance, pull, coupling, optical potential.
- `solver.py` `SuperfluidFilmBase` (static thickness, resonances, driven response, shown fields, registration points),
  `solver_flat.py` planar and 1D films, `solver_outline.py` (r, z) outlines (which faces are free, closed gaps),
  `renderer.py` the field names.
- `definition.py` type `superfluid_film` and the registration of every film type; `definition_axisymmetric.py`;
  `definition_common.py` settings, features and validation both share; `definition_estimates.py` memory, time, solve
  methods; `definition_topics.py` the list of topic modules; `selftests.py` closed forms and templates.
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
- Filling: a mean thickness is held per connected part, a volume over all parts together (one chemical potential), bath and
  gas set the chemical potential. The waves conserve the volume of each part in every case.
- Shown fields are per grid element: a planar or line film on itself, an outline on the elements at both sides of each film
  edge. Values along the film come from `film_profile` / `solver.arc_profile`. Resonances are scaled to a largest eta of 1 m.
- `alpha_vdw` typed in a film feature wins over the material array; a film without either is an error, never 0.
- On an outline a face is free unless the element beside it belongs to a film object, a material with solid data
  (`definition_common.is_solid`), an `uncoated_solid` object or the ring outside the window.
- Self-tests type the liquid and the coefficient (float64 settings): material arrays are float32.

## Extending the types (topics)
A topic is a runtime module plus `definition_<topic>.py`, added to `definition_topics.TOPICS` (its header lists the optional
attributes: FEATURES, FLAT_FEATURES, AXISYMMETRIC_FEATURES, SETTINGS, STUDIES, SOURCE_SLOTS, SCALARS, validate, set_up). Its
apply callbacks register on the solver, each name once; every callable gets the solver first:
- `add_static_potential(name, f)`: `f(solver, space) -> V` [m^2/s^2] (real; number, (m,) or (m, q)), on the space of order 0.
- `add_linear_term(name, f)`: `f(solver, film)` calls the `add_*` methods of the `LinearFilm`.
- `add_drive(name, f)`: `f(solver, film, omega) -> {equation: load (n_dofs,)}`; loads on one equation add up.
- `add_mode_observer(name, f)`: `f(solver, eigen_solve)` after each resonance solve, before resonance 1 is shown;
  `eigen_solve.modes` nearest first. `add_response_observer(name, f)`: `f(solver, response)` per driven frequency.
- `add_source_slot(name, f)`: `f(solver, array)` takes what a coupling injects; the slot also goes into SOURCE_SLOTS.
- `set_time_stepper(stepper)` (one): `step(solver, t, dt)`, `dt_limit()`, `scalars(solver)`; the types then need
  `steps_in_time`.
- `add_record(record)`: `reset()`, `sample(solver, response)`; `show(ShownWave)` displays any (eta, phi_amplitude).
Whatever changes an input of the static thickness or of the linear film calls `solver.invalidate()`: the chain law ->
profile -> film -> eigen_solve / response is rebuilt lazily. Contributors run again at every rebuild, so they read coupled
values when called, never at registration.
- A study that solves modes joins `definition_common.EIGEN_STUDIES` (role 'eigen', estimates, checks and the first shown
  field follow it) and a drive feature `DRIVE_FEATURES`.
- `solver.optomechanical_couplings` is the list the optomechanics and quantum studies read; the feature of that name
  fills it.
- A further family (3D faces) subclasses `SuperfluidFilmBase` with `_new_space`, `_held_dofs`, `_film_ready` (sets
  `element_sizes`, `display`), `_height`, `n_grid_elements`, `renderer`, and is registered in `definition.register`.

## Gotchas
- phi = const on a film part is an omega = 0 null vector of the pencil, and with int eta conserved it sits in a 2 x 2 Jordan
  block: use `solve_film_modes`, never a plain shift-invert of `FilmSystem`.
- m_eff = eta^H A eta / omega^2, not int rho d eta^2 (the helium moves along the surface).
- Degenerate modes (disk x / y pairs, equal separate films) are complete and energy-orthogonal but arbitrarily rotated;
  `cut_multiplet` says that a partner was left out.
- A held volume is int h dA: on a line it is a cross-section times the depth.
- The static thickness is stiff in h: start from `solve_static_profile`'s own guess or a neighbouring solution, never from 0.
- Matrices of a space share the index arrays of its pattern: never sort, prune or eliminate zeros in place.
- `FilmSystem` is rebuilt after add_*: an older `DrivenFilm` refuses to go on.

## Not built (seams)
- Helium that fills slots and gaps between solids; capillary condensation at inner corners; the film's curvature energy on
  a bent substrate.
- Few-layer films near the Kosterlitz-Thouless transition: rho_s(T, h) enters as one function
  (`helium_data.superfluid_fraction`).
- Bulk helium as an acoustic medium is pressure_acoustics' job; helium-3 films.
- Film fields across different meshes; mode search in a frequency band (one target at a time); GPU assembly.
- Mirror planes with their parity (core.mirror): a half drawing works with a free (even) or `held_edge` (odd) cut line, but
  its effective mass is that of the drawn half and study parity sectors do not know the film.
- Reduced frequency sweeps (`ReducedSweepSolver`); expressions of coupled fields in the pressures of a feature.
