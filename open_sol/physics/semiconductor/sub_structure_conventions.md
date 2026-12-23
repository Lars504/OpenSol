# open_sol/physics/semiconductor — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Drift-diffusion gotchas. Module roles: their
docstrings (`structure_index.md`); the Newton / continuation / chord / pattern rules: `drift_diffusion.py` comments and
docstrings; back ends, fallbacks and estimates: `_linear_solve` / `_factor_solve` and `definition.py`.

## Numerics
- Geometry enters only through `face_length` (ring face area when axisymmetric) and `cell_area` (ring volume), so a new
  term built from them needs no axisymmetric branch; triangles carry 2 pi in their P1 weights.
- SG face terms come only from `drift_diffusion.sg_bernoulli` of `_sg_arguments` (B(d) and B(-d) each evaluated, never
  B(d) + d, which cancels at large -d). The arguments carry the band offsets `face_offset_n` / `_p` (differences of
  `CarrierStatistics.offset_n` / `_p` = theta + ln N; None when uniform) and, under Fermi-Dirac, the degeneracy logs g:
  a new transport term reads them there, never ln(n_i ratio) itself (the carrier_models header holds the conventions).
- Carrier models (`carrier_models.py`, settings statistics / incomplete_ionization / band_model): Boltzmann with full
  ionisation and the intrinsic_density model is `CarrierStatistics.trivial`, where `_carrier_terms` returns None and
  every term must reduce to the classic one (no per-iteration statistics work). Their material arrays are
  `optional_material_schema` (allocated only when a material sets them): read them through
  `DriftDiffusionPhysics._material_names`, and `band_parameters` raises for a required one that is missing or invalid;
  validation (`_carrier_model_issues`) requires every semiconductor material to set them. On triangles the band data
  are node means like n_i (a heterojunction node mixes both materials).
- 3D (`drift_diffusion_3d.DriftDiffusionSystem3D`, tensor Domain3D, Cartesian only; tetrahedra: next item): faces are the
  x, then y, then z blocks, each in C order of the window with one cell fewer along its axis (`face_axis`);
  `_face_average` and the per-face eps read that order, so a new tensor face family keeps it. face_length is the face
  area and cell_area the voxel volume, so every core term (and the edge-based generation) is unchanged. Feature values
  reach the physics as (nx, ny, nz) masks and scalars, full-grid arrays, (nx, ny, 1) layers or BoxValues: read them
  through `_device_window_values` / `_host_window_values`, never `value[self.window]`.
- Tetrahedra (`drift_diffusion_tet.TetDriftDiffusionSystem`, `solver_tet`): the FEM system with class data
  (`_corners`, `_local_edge_nodes`, `_axes`) and the `_window_corners` / `_build_geometry` / `_poisson_weights` hooks;
  a change to the triangle system's element loops must stay corner-count generic (never a literal 3 for nodes; the
  component axis stays 3). Weights are the circumcentric dual (`fem.voronoi3d`), not the P1 cotangent stiffness:
  signed facet area / length x the element's eps or mobility, signed node shares as control volumes (generation,
  recombination, charge, node means and the element-field weights all read them). Sign policy, no clipping: a node
  with dual volume <= 0, or a semiconductor share <= 0 at a semiconductor element, is a ValueError in set_inputs;
  negative summed edge coefficients count in `negative_faces` (one run warning). The builtin Kuhn split is exactly the
  node-centred tensor FV scheme (diagonals 0, no negative piece; the pn self-test's twin relies on it); swept prisms
  are fine on a per-material Delaunay footprint; gmsh meshes may be obtuse (refused nodes or the warning). Kuhn
  diagonals stay faces with ~0 coefficient: `_ELEMENT_FIELD_BLOCKS` needs every node pair of an element to be a face.
  Anisotropic eps: t . diag(eps) . t per edge, refused when an element with unequal components has a weighted
  off-axis edge (overridable: `system.model_check`, handed over by the physics' prepare). Not on
  tetrahedra: trap-assisted tunnelling, thermionic emission, schottky_contact and nonlocal_band_to_band_tunneling
  (tensor face / grid-line geometry; feature grids), transient_probe (no point node on tetrahedra:
  `definition_transient._PROBE_GRIDS`), couplings (`_three_d_issues`); no GPU twin, host float64 only. The transient
  (time_term, carrier_storage, `site_generation`,
  `_set_system_inputs` / `_write_outputs` of FEMDriftDiffusionPhysics) is mesh-generic and runs there, with
  transient_current; only its Jacobian term is self-tested on tetrahedra (no model transient run).
- Stress effects (`stress_effects.py`; slots of the coupling solid_semiconductor_stress, planar triangles only, None
  until written): the band edge shifts enter in `_set_bands` alone (theta_n, theta_p and n_i of the node means), so
  every consumer of the bands and the zero current at equilibrium follow: never shift n_i or a contact potential on its
  own. A mobility tensor replaces the scalar edge weights in `_carrier_weights`; a term that needs one mobility per
  element or edge must be refused there. The polarisation is a constant charge of the Poisson rows (`bound_charge`: no
  Jacobian, small-signal or displacement term, so a strain that moves in a running transient is refused); a new sum of
  Poisson fluxes that stands for a free charge subtracts it (`gate_charge` does), `charge_density` leaves it out.
- Magnetic field (`magnetic_transport.HallTransport`, feature hall_effect, element meshes; law, signs and discrete form
  in its header): 1 / (1 + b^2) enters the edge weights in `_carrier_weights`; the rest is a flux per face from the
  current vector of each element, added in `_coupled_system` and `_carrier_fluxes` alike, so contact currents, heat and
  small-signal reactions follow without an own term. A face flux then depends on every node of the elements at the face:
  a new consumer of flux derivatives must not assume (lo, hi) alone. Its Jacobian adds to the `_COUPLED_LAYOUT` blocks
  (no new pattern entry). It reads one low-field mobility per element: features that scale a face coefficient
  (field_dependent_mobility, surface_mobility), impact_ionization and the mobility tensor of a stress are refused.
  A Hall voltage is a difference of quasi-Fermi potentials (what a contact reads): V alone bends within a few Debye
  lengths of the edge, where the charge of the Hall field sits.
- Face coefficients: a flux reads `_face_coefficients(u)` (carrier_n / _p times the field_dependent_mobility factor
  and its du derivative), never carrier_n / _p directly; `face_mobility_factors` gives the factors to per-element
  outputs (triangles). doping_dependent_mobility is applied in set_inputs (`_mobility_overrides`, of N_D + N_A) before
  carrier_n is formed, so it needs no Newton term.
- Field-driven generation (impact_ionization, band_to_band_tunneling) is edge-based on tensor meshes (2D and 3D): per
  face between two free semiconductor sites, the field along the face and the edge volume face distance x face area,
  half to each site, so it needs every face family to tile the window once (`supports_field_generation`). Triangles
  override `_prepare_field_generation` with an element-based form (`drift_diffusion_fem._element_field_terms`: P1 field,
  element current vector from `_unit_fluxes`, lumped to the corner nodes; its Jacobian goes through
  `_ELEMENT_FIELD_BLOCKS`). `_unit_fluxes` recomputes the SG terms per unit base coefficient because a triangle face's
  base coefficient can be 0 (right angles): never divide a face term by carrier_n / _p. Faces touching a contact
  (triangles: contact nodes) carry none, which keeps `contact_currents` exact face sums; a new term that does put a source into a held site must add it there. Each adds
  its own blocks to `newton_layout` (only when a face has it: impact ionisation widens the carrier rows by the
  neighbour's other carrier, +8 CSR entries per cell, `definition._coupled_entries`); the blocks of `_coupled_system`
  are appended in the layout's order.
- Surfaces (`surface_states.py`: interface_charge, surface_recombination, interface_traps) are flat (site, area, level)
  entries rebuilt by every `_finish_inputs` from `_surface_facets` (one per mesh kind; tensor meshes split a sheet
  charge over the two half cells of its face, traps and rates sit at the first semiconductor cell). Held sites, faces to
  a gate and mirror planes carry none, which keeps `contact_currents` and `gate_charge` exact face sums.
  - Fixed charge joins `_bound_density` (every Poisson residual must subtract it, the density-gradient equilibrium has
    its own); surface recombination joins `_recombination` per control volume only (a caller with its own `weight` gets
    the bulk rate).
  - A trap occupation is eliminated, never an unknown: `InterfaceTraps.captures` with (c, h) serves the steady state
    (0, 0), a transient stage (`core.trap_time`, set and cleared beside `time_term`) and the AC (j omega, -j omega f_0:
    `SmallSignalAnalysis._trap_blocks` replaces the stationary site blocks per frequency). An analysis that uses J at
    another frequency must do the same. Electron and hole capture differ while the traps fill: use
    `core.state_trap_time` for the last state (heat, scalars), never the steady rate.
  - `trap_occupation` / `trap_rate` belong to the last state; a transient restart keeps them, a stationary solve resets.
  - A trap `depth` in the insulator tiles the levels into depth slices (`depth_factors`: capture x exp(-z / lambda),
    density / slices): more levels per site, no new physics. The charge stays at the interface, so the depth changes the
    times, not the static charge; slices are `_DEPTH_SPACING` attenuation lengths apart, the coarsest that keeps the sum
    of Lorentzians smooth.
- doping_profile (`doping_profiles.py`, equations in its header; `definition_doping_profiles.py`): host closed forms at
  cell centres / centroids, added through the same `add_doping` handles as doping. Dose rule: a window is cut to the
  region and mirrored at its faces (`window_share`), so the integral is dose x window area at every spread; a new
  profile or window kind has to keep that. The follower re-evaluates the whole profile (`set_doping_profile`) with the
  window and surface of the build. A name that a live parameter may change goes into `FOLLOWED`, which
  `_doping_follows_live` reads too.
- surface_mobility (Lombardi) is lagged, not in Newton: `solve` wraps `_solve_state` in a re-solve loop that applies
  the normal field of each converged state (`_update_surface_mobility`) until the factors settle; carrier_n / _p then
  hold bulk x factor and `bulk_carrier_n / _p` the material values. Anything that needs a mobility relative to the
  bulk (per-element currents, `_unit_fluxes`, `face_mobility_factors`) multiplies `surface_factor_n / _p` in. The
  normal field needs diagonal neighbours (not in the site graph), which is why it is not a Newton term; the AC
  analysis therefore misses d mu / d E_perp.
- trap_assisted_tunneling is a site term, not edge-based: the site field is the per-axis mean of its face fields
  (`face_axis`, counts of faces per axis per site from `_prepare_trap_tunneling`), so its u derivatives reach the
  neighbours through face blocks (`_TRAP_TUNNELING_BLOCKS`, existing pattern entries) and its n / p derivatives are
  added into the recombination site blocks. Kane band-to-band tunnelling is the Hurkx path with converted (A, B, P)
  (`kane_tunneling_parameters`, applied in the definition): the core knows one local BTBT form.
- thermionic_emission (`_prepare_thermionic`, tensor only, band_edges only) replaces the SG flux and its Jacobian on
  the faces of a band edge step (per carrier, faces touching a contact excluded): `_coupled_system` overwrites the
  flux and derivative arrays of those faces after the SG / lam blocks, and `_carrier_fluxes` does the same for
  `_scaled_fluxes` / `_face_fluxes`. A new consumer of the face currents must go through `_carrier_fluxes`, never the
  bare SG expression, or it disagrees with the Newton residual on interface faces.
- Lagged terms (no Jacobian) share one re-solve loop in `solve`: `_lagged_terms` lists (name, update) in a fixed order
  (surface_mobility, Schottky factors, non-local band-to-band sources); every update returns its change over its own
  tolerance, all are updated after each converged state, Anderson-mixed per term (`_mixed`), and a cold start resets
  them (`_reset_lagged`). A new lagged term appends there instead of adding a loop. The transient and
  `SmallSignalAnalysis` (so the noise too) refuse them; only surface_mobility is let through in the latter.
- schottky_contact holds its cells at the metal equilibrium (`_schottky_equilibrium`, after the equilibrium densities)
  and appends its faces (held, free) to the `_thermionic` parts behind the heterointerface faces
  (`_schottky_offset`): the override, `_carrier_fluxes` and the Jacobian then treat them like any thermionic face; the
  lagged image-force / thermionic-field factors only rescale those coefficients (`_apply_schottky_factor`), and
  `contact_current_gross` adds the two thermionic flux directions of those faces.
- Thermionic faces at a local temperature: each flux direction takes A* T^2, N(T) and kT of the site it leaves (the
  coefficients get a (2, faces) shape), so detailed balance holds only at equal T; the barrier Phi_B is a constant
  energy, the barrier factors take kT of the held cell in both directions. Which faces are heterointerfaces is decided
  by the 300 K edges (`_material_edges`): at a local T the edges of any two cells differ. The energy a carrier drops at
  the barrier is already in `heat_power` (the quasi-Fermi step of that face); adding a barrier heat counts it twice.
- The tunnelling kernels (tunneling.py) write h as 2 pi HBAR: `constants.HBAR` is the rounded CODATA value, 6e-10 off
  PLANCK / 2 pi, so a rate mixing both misses its closed form (kane_limit, in HBAR) by that.
- Non-local band-to-band tunnelling enters `_coupled_system` as lagged per-site sources (`_lagged_sources`, (n, 2)
  scaled area-integrated, subtracted from the n and p rows); paths are tensor-grid lines from `shape`, `dx/dy/dz` and
  `site_permittivity` (set in `set_inputs`), so nonlocal_tunneling.py does not run on triangles. Electrons landing in a
  held cell are not in the free residual: `contact_currents` subtracts the held-site sources, and `field_generation`
  reports the mean of the electron and hole sources. Heterobarrier (intraband) tunnelling links between distant sites
  and the interface-spike tunnelling delta are not implemented (they would need pattern entries beyond face
  neighbours).
- Any new Jacobian term: extend `selftests_statistics._check_jacobian` (central differences of the residual on a small
  tensor system, no model run) with a case enabling it; it is the only check of the Jacobian blocks. Its error is on
  the column-scaled Jacobian (carrier columns times the carrier value): unscaled, round-off of the O(1) Poisson /
  majority terms resolves a minority-carrier column (scaled p ~1e-7) only to ~1e-3, which reads as a Jacobian bug.
- Temperature: V_T (`core.vt`) is one uniform scaling voltage; a coupled lattice temperature (slot
  `lattice_temperature`, no state field, None until written) gives `statistics.tau` = T / T_ref per site, None = uniform,
  where every term must reduce to the classic one at no cost. A new term takes kT as vt x tau, the SG densities from
  `_face_carriers` (n tau) and the arguments from `_sg_arguments` (`face_slope` = 1 / log-mean tau); a feature that only
  knows one temperature is refused in `_checked_lattice_temperature` and `definition._UNIFORM_TEMPERATURE_FEATURES`.
  Equal quasi-Fermi levels no longer mean zero current: a temperature difference drives one (Seebeck, S_n,p =
  -+(k / q)(5/2 - eta)).
- temperature_laws (`thermal_models.py`) scale the 300 K material values in `_set_bands` / `_law_mobilities`, once: a model
  with its own temperature dependence (arora, masetti) never takes the power law too. Coefficients have 'unset' defaults
  that raise; no silicon fallback. The coupled temperature requires the laws. The library semiconductors do not hold the
  coefficients: a model sets them in `properties`.
- Heat (`heat_power`): formed from the same face fluxes and site sources as the continuity rows, so its sum is sum(I V)
  exactly. Any new flux or carrier source must join it, or `heat_density`'s balance warning fires.
- Heat in a transient: per accepted step sum(heat) = sum(V I_conduction) - `storage_power` (-q sum(phi_n dS_n - phi_p
  dS_p), exact by summation by parts; the displacement power is the field's, reversible). `solver._after_transient_step`
  integrates the heat (trapezoid; rectangle after a restart, where the power jumps) and `heat_density` hands out the
  mean since its last call and empties it: one reader per transfer window (`enable_heat_source` counts them, validation
  refuses a second coupling and an `every` below the heat's). With Peltier heat `storage_heat` belongs to it.
- Small-signal AC (`small_signal.py`, frequency_response study): J is `_coupled_system` of the converged state in
  `newton_layout` (a new Newton term reaches AC for free; extend `_check_jacobian`, the AC is only as right as J), M is
  the carrier storage area * charge_fraction * (1 - dN_D+ / dn) on free carrier rows (Poisson quasi-static). Terminal
  currents are the reactions J x of the held rows on an unpinned pattern (conduction) plus j omega x the Poisson
  reaction (displacement): Kirchhoff then holds algebraically, the residual is reported. The conduction reactions are
  differences of SG terms of size ~ gross x V_ac / V_T, so at low frequency a contact's AC current hits a round-off
  floor (~1e-10 A/m at 1e23 1/m^3, 2.5 nm) as the DC currents do; a gate's displacement current has none. On triangles
  a gate also holds its semiconductor interface nodes, whose carrier charge is subtracted from the AC gate current
  (Gauss on the held nodes) while the DC gate_charge is the D flux alone.
- Transient (`transient.py`, setting time_stepping 'transient'; quasi_static, the default, keeps the steady re-solves):
  one Newton core for every mesh kind. `TransientIntegrator._stage` sets `core.time_term = (c, h)`, which adds c S(x) +
  h to the carrier rows of `_coupled_system` and c dS/dx to their own-carrier diagonal (S = `carrier_storage`, the
  small-signal M integrated, ionised dopants included); it must be None outside a stage (stationary solves, the
  small-signal J, `_reactions`), so every stage resets it in a finally. A new storage term (traps, ...) goes into
  `carrier_storage` only, so the transient, its Jacobian and M stay one definition. Poisson stays algebraic: the local
  error is measured on the free carriers only (the potential jumps with a voltage step), and the first step after a
  start or a waveform breakpoint is BDF1 with no history (a kink makes the old derivative wrong).
- Transient terminal currents are the held-row reactions of the residual without the time term: conduction = carrier
  rows of the contact sites, displacement = the SAME discrete time derivative (the stage's c and history weights)
  applied to the area x Poisson reaction of each terminal's held sites. Any other derivative (a finite difference of
  `gate_charge`) breaks Kirchhoff by the time error; the sum over terminals is zero to the Newton tolerance because
  it equals D of the free charge from both sides. Contact cells hold equilibrium, so they store nothing while T is
  constant; with a local temperature their densities follow T and D(S) of them joins the conduction current
  (`_held_storage`; `_record` and `_close_circuit` alike). The residual
  (`TransientRecord.kirchhoff`, current_sum) divides by the largest current part of the run, never per step: near a
  zero crossing, or where a terminal's conduction and displacement cancel (dielectric relaxation), a step's currents
  are at the contact currents' round-off floor.
- External circuit (`circuit_drive.CircuitDrive` as `core.circuit_drive`, `definition_circuit.py`): the driven
  contacts / gates enter the netlist as I = Y V + I0 (`FieldCircuit.solve_ports`, port_form 'admittance'), Y from one
  factor of J with one solve per terminal; `DriftDiffusionCore._ramp` (operating point, replaces `_continue`),
  `TransientIntegrator._stage` (closed inside every stage, never one step behind) and `SmallSignalAnalysis` go through
  it. `contact_voltages` / `gate_voltages` of driven terminals are results (`publish`), never inputs. Y and the
  stage currents are held-row reactions like the terminal currents above, so a term that reaches a held row must be in J
  (else Y is wrong and the loop only slows down). `drive.time` selects the sources' DC (None) or transient values
  and is set by the physics before each solve. Amperes = the drawn current x thickness (planar 2D) x mirror factor, set
  after `set_inputs` (`_set_circuit_scale`); results stay per metre. The device and circuit histories commit, drop and
  restart together: a new place that shortens `TransientIntegrator.history` must leave the circuit's dt_previous None.
- The slot 'generation' has one overwriting writer: em_semiconductor_generation (one pair per photon) or
  em_semiconductor_two_photon_generation (one per two); light absorbed both ways needs a writer that sums them.
- AC drives: ac_voltage, generation (`generation_ac`: ac_factor x rate, ac_generation_factor x the coupled slot; +V dG
  on both free carrier rows) and the netlist's AC sources; `small_signal_admittance` takes the first alone,
  `small_signal_response` reports all together.
- Noise (`noise.TerminalNoise`, equations in its header; features device_noise, dopant_spread) lives inside the
  small-signal frequency loop: one solve with A^T per terminal and frequency gives the current of the terminal per
  injected carrier or charge, each source adds |sensitivity|^2 x spectrum. A noise feature needs no AC drive
  (`definition_small_signal._driven`): without one the direct factor and the drive solve are skipped.
  - Every source is 2 x (forward + backward event rate) of the discrete rates themselves, never 4 q n D V: only so
    S = 4 k T Re Y holds to round-off in equilibrium on every mesh. A new recombination, tunnelling or transport term
    therefore needs its gross rates here (`_prepare_pairs`, `_prepare_motion`) and a line in the self-test, or a
    `model_check` refusal; a term left out makes the noise too low without any other sign (refused:
    hall_effect, whose diffusion depends on the direction, and geiger_mode, whose state holds no avalanche).
  - Sums over edges are signed: a negative box-method edge weight subtracts, abs() breaks the equality above.
  - Traps are the two-step process of their eliminated occupation (capture events weighted by both carriers' and the
    charge's sensitivity), SRH the same without charge; both must follow the (c, h) form of `captures`.
  - The transposed solve reuses the direct factor where the backend can (`transposes`), else a factor of A^T of its own:
    `small_signal_factors` books it.
- Geiger mode (`geiger.GeigerMode` as `core.geiger`, equations in its header): evaluated by `core.solve` on the
  converged state, a state above breakdown solved without impact_ionization; only its own coefficients ionise.
  - `_Balance` splits every recombination term into gross generation (dark counts) and the loss per carrier, as the
    noise does: a new recombination, tunnelling or transport term needs both, or a refusal in `GeigerMode.start` and
    `definition_geiger._REFUSED`. The self-test (converged densities balance with these rates) sees a term left out.
  - Dark counts are pairs generated at free sites. Carriers a contact supplies are not in them, so a contact that emits
    (schottky_contact) is refused, overridable: only the count rate is then too low.
  - Per-element shares of a face step divide by `bulk_carrier_n / _p`, never carrier_n / _p (surface_mobility factor).
  - The probability system has 2 unknowns per site; its factor is kept beside the Newton one during the voltage ramp
    (`watch`, with a terminal only) and released in `finish`.
  - Newton must start from P = 1: from below it can fall to the solution P = 0.
  - The ionisation integral needs Arnoldi: with one weak carrier the leading eigenvalues lie close together and a power
    iteration stalls.
  - Fields trigger_* exist only with the feature (`TRIGGER_FIELD_INFOS`, `_add_trigger_fields` per mesh kind).
- Light emission (`light_emission.LightEmission` as `core.light`; its `prepare` runs in every `set_inputs` and zeroes
  `core.radiative` at its sites): its rates are part of `_recombination`, so currents, Jacobian, fields and heat hold
  them, and every caller of `_newton` must leave `light.photons` with the state it accepts (`_newton` puts them back
  when it fails; `_converged['photons']` for a warm start). A laser's photon balance is a bordered row, not an unknown
  of `newton_layout`: whoever solves with J itself (`CircuitDrive.linearise`, `SmallSignalAnalysis`) corrects its
  solutions with the light's `border` (`_photon_border`), or the light stands still in that response. It is a steady
  state: `TransientIntegrator.restart` refuses a laser.
- Light in volumes (3D, (r, z)): `LightEmission.set_volumes(path)` sets depth 1 and `span` = `length` = the light path
  of the whole device (mirror images included); the photon unknown stays per metre of path and the profile is path x the
  normalised distribution [1/m^3], so a device uniform along the light gives the planar numbers x length. A new mode sum
  over cell sizes divides by `span`. A resonator has a `quality_factor` and no `reflectivities` (None): no facet powers.
- Light along a 3D device (`travelling_light.TravellingLight`, `light.travelling`): `photons` is an array (plane means,
  then both waves on the faces), replaced and never written into, because `_newton` puts a reference back; several
  bordered rows (`WaveBorder`). `light.solved` is then true for an amplifier too. The profile is normalised in every
  plane, and `lengthwise` = 2 separates the mirror image along the light from those across it (`images`). No transient
  and no small signal: a new analysis must refuse `light.travelling` or carry its rows.
- Light powers and rates of `LightEmission.report` are the whole device's (x length, x mirror images; also
  `SmallSignalPoint.output_power`), contact currents stay per metre. `heat_power` subtracts photon energy x photons that
  leave, so with light dissipated_power = terminal_power - light; `radiative_escape` acts outside the active cells.
- The gain law reads N = sqrt(n p) of the bulk carriers: with Boltzmann statistics that is the quasi-Fermi separation
  alone, and transparency lies at the photon energy only when the well material fits (`_check_transparency` warns,
  `quantum_well.well_material` gives such a material).
- Quantum wells (`quantum_well_layer.QuantumWellLayer` as `core.well`, equations in its header): `_set_bands` replaces
  the band data of its cells after the temperature laws and binds the laws of `core.light`, so `well` and `light` are
  set before `set_inputs`; `_check_wells` does the same once at `finalize`. A layer may be drawn thicker than its wells:
  densities, gain and N_c, N_v of the cells are the share f times those of the wells. Reports say 'per volume of the
  wells' where they divide by f; a new rate ~ n^m in these cells needs its own power of f. Tables are cached per
  WellRecipe, doping and wavelength (module-level lru_cache): what they depend on must be in the key. They hold for one
  lattice temperature: a coupled one is refused.
- Density gradient (`density_gradient.DensityGradient` as `core.quantum`, setting quantum_correction; equations, signs
  and the convergence argument: its header). The quantum potentials lambda = Lambda / kT are unknowns of the Newton
  system, never of the state: `_state` stays (N, 3) and lambda(n) is recomputed from it. So a solve with J has
  `core.components` columns and `core.pinned_unknowns` (3 and `core.pinned` without the correction); `COMPONENTS` and
  `core.pinned` describe the state, and a slice of a residual's or solution's carriers is `[:, 1:COMPONENTS]`, never
  `[:, 1:]`. The lambda columns hold n dlambda.
- lambda enters every term through the degeneracy logs (`CarrierTerms.g_n` / `g_p` hold g - lambda): a new term that
  reads g, `degeneracy_product` or `quasi_fermi` has it, one that reads `eta_n` / `eta_p` or n_i alone sees the
  classical edges. A term of the latter kind joins `DensityGradient.REFUSED_TERMS` (the validation reads the same
  table); a new source with the equilibrium product needs its derivative by lambda (`_equilibrium_pair_rate`). A lagged
  lambda does not converge on 0.1 nm cells: do not take it out of the Newton system.
- One direct solve with the lambda rows has a backward error of ~1e-3 in rows of small terms: Newton corrects it, a
  single linear solve whose currents are read must refine once (`SmallSignalAnalysis.solve`).
- The equilibrium with quantum potentials is its own solver (`DensityGradient.equilibrium_state`, after the classical
  one); the voltage ramp then starts from it. Tensor meshes only: a node on an element interface has no wall face.
  Fields Lambda_n / Lambda_p exist only with the setting (`QUANTUM_FIELD_INFOS`), its estimate counts live in
  `definition_density_gradient.py`.
- Waveforms (contact / gate voltage, generation time_factor) are evaluated by the physics at every stage, not by
  BuildContext.follow_time (implicit stages need values at any t); the generation waveforms keep their rates on the
  host and rewrite generation_ext only when a factor changed. `site_generation` of the system maps a window /
  element array to the per-site generation exactly as `set_inputs` does: a new mesh kind needs it for the transient.
- An input change outside the waveforms during a transient (materials, the coupled generation slot) re-reads
  `set_inputs` and restarts the history from the current state (`_advance_transient`); `reset_records` starts the
  transient again from a stationary solve at the next step time.
- The coupled lattice temperature does not restart it: a new T is reached linearly over the last coupling interval
  (`TemperatureRamp`, inputs re-set per stage by the `before_stage` hook), so carriers never see a jump. This is sound
  because S is the conserved quantity: D(S) across two temperatures contains dS/dT. It needs a fixed density scale
  (`core.held_scale`): the history is stored in it. Anything else that moves in time may use the hook only if it is
  continuous and leaves the scale and the pinned set alone.
- The transient stages call `_newton` directly, never `solve`, so the lagged terms (`_lagged_terms`: surface_mobility,
  Schottky image-force / thermionic-field factors, non-local band-to-band sources) are not re-solved per stage:
  `TransientIntegrator.restart` raises and `definition._transient_lagged_issues` refuses them with time_stepping
  'transient'. Lifting it needs a per-stage lagged update inside `_stage` (and its Kirchhoff / error-control effect).
  A plain schottky_contact (no image force, no tunnelling mass) is not lagged and runs in a transient (voltage
  waveform as ohmic_contact).
- frequency_response makes drift_diffusion a solved physics (FrequencyResponseSolver): it is not stepped by the
  background stage, so `reset_frequency_response` solves DC itself; couplings reading it are refused there, keep it a
  background physics with StudySpec.solved_physics. A new DC solve (`_solve`) frees the analysis (its state is gone).
- Newton carrier error is |dn| / (n + min(n_i, neutral density)) (`carrier_error_floor`): the minority carriers
  converge too, at the cost of a few iterations where they are tiny.
- Chord steps count in `newton_iterations` (and `chord_steps`): factorisations < iterations, so a self-test or time
  check counting factorisations per Newton iteration must allow for them.
- Newton stall in strong inversion (gated stacks, no current): a near-null Jacobian mode (surface electrons tied to the
  body only by SRH generation) stalls updates near psi_s = 0.8 V with tau 1e-6 s; the MOS examples use tau 1e-10 s. A
  solver-side fix (equilibrium shortcut or quasi-Fermi variables) is open.
- Analytic models of uniform bars: semiconductor regions a few Debye lengths apart couple electrostatically, and an
  insulator cell between held contact cells bends the potential at the contact edge; use two physics on one region or
  keep insulators off the contact columns.
- A contact current is a difference of majority-carrier SG terms, so it has a float64 round-off floor ~1e-16 of q D N /
  h, independent of the Newton tolerance (~1e-12 A/m at N_D 1e24, 2 nm cells; shockley_diode_iv: 3 % at ~2e-11 A/m).
  The contact result's `current_gross` (`contact_current_gross`: summed SG term magnitudes) is that floor's scale, the
  terminal_current_sum check divides by it (a reverse-biased junction's ~1e-13 A/m sits at the floor).
- Mirror planes: `set_mirror_faces(mirror_faces(spec))` at create; `contact_currents` / `gate_charge` (so table
  results and scalars) multiply by `mirror_factor` of the region's held sites (tensor: the window edge cell layer;
  triangles: a held node on the window line), the core stays drawn-half. The `symmetry` feature has no apply: every
  outer face is already insulating, the exact even mirror of the FV cells and of the box method. Covered by
  examples/semiconductor/analytic_photoconductor_gain.
- Solve method (`definition._newton_method`, built by `_newton_estimate` for both mesh kinds): its steps mirror
  `DriftDiffusionCore.solve` (equilibrium Poisson Newton, voltage ramp, coupled assemble / factorise / solve with chord
  steps, outputs); the run-time labels are `_time_estimate`'s part prefixes (`_EQUILIBRIUM_NEWTON`, `_NEWTON`,
  `_NEWTON_RAMP`, `_NEWTON_RE_SOLVE`) and item constants: a renamed or new Newton part changes both. The equilibrium
  work is `also_work` (a continued sweep value skips it); cusolver_qr names no run-time items (not estimated).
  frequency_response appends `definition_small_signal.small_signal_steps` (linearise, complex assembly, factorise /
  solve per frequency, admittance) with `small_signal_memory_items`' step labels and `small_signal_time`'s labels
  (back end: `small_signal_back_end`); the Newton factor items end at 'fields' there, and the small-signal LU item
  books only its bytes beyond them (freed before it), so the total peak counts the larger of the two once.
  `transient_method_step` writes the equation of each time_scheme (a new scheme raises there).
- Estimates on every mesh kind read the system's counts from `definition._newton_system` (COO = assembly traffic, CSR =
  the factorised operator: never one for the other). The role's counters add up the Newton and the small-signal
  factors: a new factor on the `linear` role changes `_planned_systems` and may not claim the role's count alone.

## Memory and precision
- The Newton state, Jacobian and SG / Bernoulli terms stay float64 on the host (scaled carriers span the 1e-150
  floor to ~1, contact currents are differences of SG terms); the device holds only the float32 output fields (read by
  couplings and state-dependent materials) and a cuDSS factor. The kept coupled factor lives across solves (plan reuse); a cold
  start frees it before the equilibrium Poisson LU, so the estimate's Poisson phase before the coupled one holds.
  Parking the output fields would save ~70 B per full-grid cell beside a factor of a few kB per window cell: kept.

## Self-tests
- Tensor-mesh physics is checked by the examples (examples/semiconductor, examples/multiphysics); cases cover only what
  no example does. Self-tests needing SuperLU pin a scipy_splu node (Automatic is cuDSS on the gpu). Solve cost grows
  with the y extent (flat index i * wy + j: band ~3 wy): keep self-test windows short in y.
- Library semiconductor data (`selftests_library_materials.py`): a new library semiconductor with band data joins its
  data case (n_i against N_c, N_v and the gap; completeness for band_edges and incomplete ionisation).
- Transient cases (`selftests_transient.py`) drive TransientIntegrator on host systems with `fixed_step` (no error
  control) where they compare with closed forms; a perturbed start state is not a solved one (free Poisson rows
  unsatisfied), so its record and the first two steps (BDF1, BDF2: their derivatives reach it) are excluded from the
  Kirchhoff check.
- Moving temperature (`selftests_self_heating_transient.py`): host systems plus one coupled tensor bar; not covered:
  triangles, a driving circuit, TR-BDF2, radiative escape and Peltier heat with a temperature that moves, mirror planes.
- Not covered: gates on triangles, and the EM couplings on triangles (sized per element by `materials.shape`) in a model
  run. Tetrahedra: gates only on the host system (selftests_tetrahedra MOS), no model run with gates, field generation
  or surface mobility, and no gmsh / swept-prism mesh (the self-tests use Kuhn splits).
- Hall effect (`selftests_hall.py`: Jacobian, zero-bias junction, power balance): not covered in a run: the carrier
  transient, frequency_response, a local temperature and mesh convergence of a biased junction in a field.
- External circuit (`selftests_circuit.py`): 1D host systems and one tensor-mesh model (photodiode with its load); not
  covered: triangles, tetrahedra, mirror planes, schottky_contact, nonlinear netlist elements or transmission lines
  beside a device.
- Light emission (`selftests_light_emission.py`): a 1D diode with Boltzmann statistics, whose uniform N makes current,
  threshold and slope closed forms; not covered: mirror planes, axisymmetric and 3D LEDs, the frequency at which the
  response of a laser falls, coupled heat, a mode_intensity expression.
- Quantum wells (`selftests_quantum_well.py`): tables, a 1D layer and one amplifier model; not covered: a laser or LED
  model with the feature, several drawn wells in a device, mirror planes in a model run, 3D and axisymmetric meshes,
  layer_data in a run, a temperature other than 300 K.
- Light in 3D (`selftests_light_emission_3d.py`): that diode extruded along the light, and a layer pumped by a uniform
  generation with N-linear recombination (gain and saturation in closed form); not covered: a mode_intensity expression,
  mirror planes across the uniform light, light along x or y, a resonator solved in (r, z) or 3D, an external circuit
  with travelling light.
- Noise (`selftests_noise.py`): S = 4 k T Re Y in equilibrium for every source on every mesh kind, on scipy_splu; the
  examples analytic_avalanche_photodiode_noise, analytic_mosfet_trap_noise_dopant_spread and (into the detection limit)
  analytic_photodiode_noise_equivalent_power cover it out of equilibrium. Not covered: the separate A^T factor (cuDSS),
  mirror planes, noise beside an external circuit.
- Geiger mode (`selftests_geiger.py`: gross rates on every mesh kind; example analytic_single_photon_avalanche_diode:
  constant field, cells and triangles). Not covered: probabilities on tetrahedra, fields across the grid axes, surface
  and tunnelling counts against a closed form, mirror planes, local temperature, cuDSS.
- Density gradient (`selftests_density_gradient.py`): 1D host systems on scipy_splu; not covered: ramps between two
  contacts with a current, penetration in the Jacobian case, axisymmetric meshes, masses fitted to a
  Schroedinger-Poisson solution, the cuDSS / MUMPS / PARDISO factors with 4 or 5 unknowns per cell.
