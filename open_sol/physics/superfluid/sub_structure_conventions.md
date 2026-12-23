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
