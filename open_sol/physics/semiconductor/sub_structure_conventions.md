# open_sol/physics/semiconductor: conventions & gotchas

Read the first two sections always, then those of the files you touch (`grep '^#'`). Equations, signs and discrete forms
are in the comment block at the top of each module (bands and statistics: `carrier_models.py`); here is only what spans
files. `core` is the `DriftDiffusionCore`.

## Adding a flux, source or Jacobian term
A term left out of one of these places gives a wrong result or a broken balance, mostly without an error.
- Geometry enters only through `face_length` and `cell_area` (ring area and volume when axisymmetric, voxel face and
  volume in 3D), so a term built from them needs no branch per geometry.
- Take the Scharfetter-Gummel (SG) arguments from `_sg_arguments` and the Bernoulli values from `sg_bernoulli`. Never
  use ln(n_i ratio) or B(d) + d.
- Take kT as `vt` x tau, never `vt` alone: `vt` is one scaling voltage, tau (`statistics.tau`, None: uniform) the local
  lattice temperature. SG densities come from `_face_carriers`. Equal quasi-Fermi levels then no longer mean zero
  current. A term that knows one temperature only is refused in `_checked_lattice_temperature` and in
  `definition._UNIFORM_TEMPERATURE_FEATURES`.
- With Boltzmann statistics and full ionisation (`_carrier_terms` gives None) and with uniform temperature (tau None) a
  term must reduce to the classic one, at no cost per iteration.
- Read face currents through `_carrier_fluxes`, never from the bare SG expression: thermionic and Schottky faces and a
  magnetic field are only in there. A face coefficient is `_face_coefficients(u)`, never `carrier_n` / `carrier_p`.
- Never divide a face term by its coefficient: on triangles it is 0 at right angles. Use `_unit_fluxes`.
- `carrier_n` / `_p` hold the `surface_mobility` factor already, `bulk_carrier_n` / `_p` do not. A share per element
  divides by the bulk value and multiplies `surface_factor_n` / `_p` in.
- Contact currents come from `terminal_currents.py`: face fluxes over the whole device under Ramo-Shockley weights, never
  the faces at the contact (their majority carrier is round-off at low current). It reads `_carrier_fluxes` and
  `_gross_fluxes`, so a new flux belongs in both, and the electron and hole rows of a site must get the same source: one
  that puts electrons and holes at different sites needs a site term there, as the non-local tunnelling has. The same
  three ways exist for a steady state, a transient step and a small signal (`LinearCurrents`: the face blocks of J, listed
  by `flux_blocks`; a face block of a pair source must not be in them).
- The weights add up to 1, so the terminal currents add up to 0 by construction (without gates). The check is
  `TerminalCurrents.error`, never the sum.
- Field-driven generation, surfaces and traps put nothing into held sites: the minority current at a contact
  (`contact_sums`) and `gate_charge` are exact sums over faces because of it.
- `core` holds the drawn part of a mirrored device. A new result that sums over a contact or gate multiplies by
  `mirror_factor` of its held sites, as `contact_currents` and `gate_charge` of the physics do.
- Every flux and carrier source joins `heat_power`, else the balance warning of `heat_density` fires. The energy a
  carrier drops at a barrier is in there already (the quasi-Fermi step of the face): a barrier heat counts it twice.
- Every recombination, tunnelling or transport term gives its gross forward and backward rates to the noise
  (`TerminalNoise._prepare_pairs`, `_prepare_motion`, a line in `selftests_noise.py`) and to geiger_mode (`_Balance`:
  generation and loss per carrier), or is refused there. A term missing in the noise makes it too low, without a sign.
- A Jacobian term is a block of the layout (comment at `_COUPLED_LAYOUT`) and a case in
  `selftests_statistics._jacobian_cases` or the Jacobian check of its feature: nothing else tests the blocks. AC, noise
  and circuit are only as right as J.
- That check scales the carrier columns by the carrier. Unscaled, round-off resolves a minority column only to about
  1e-3, which looks like a Jacobian bug.
- A term without a Jacobian joins `_lagged_terms`, no loop of its own. The transient and the small signal refuse lagged
  terms, because both skip `solve`; the small signal lets `surface_mobility` through without d mu / d E_perp.
- Stored charge goes into `carrier_storage` only, so that the transient, its Jacobian and the small-signal M stay one
  definition.

## State, precision and memory
- State, Jacobian and SG terms stay float64 on the host: the scaled carriers span 1e-280 to 1, and contact currents are
  differences of SG terms. The device holds only float32 output fields and a cuDSS factor.
- Wide gaps: with a minority carrier below `_RELATIVE_CARRIERS` the coupled systems are solved for dn / n and dp / p
  (`unknown_scale`, columns scaled), else the LU round-off of the potential column swamps it. Every `_linear_solve` of a
  coupled system passes `unknown_scale`, and a kept chord factor is used with the scale it was made with.
- n_intrinsic is a float32 material array: below 1.2e-38 only band_edges (n_i computed in float64) works.
- `_state` is (N, 3) always, but a solve with J has `core.components` columns (3, plus the quantum potentials) and
  `core.pinned_unknowns`. Slice carriers as `[:, 1:COMPONENTS]`, never `[:, 1:]`.
- Read material arrays through `DriftDiffusionPhysics._material_names`: the carrier-model arrays exist only when a
  material sets them.
- Read feature values through `_device_window_values` / `_host_window_values`, never `value[self.window]`: in 3D they
  may be layers or BoxValues.
- `set_inputs` rebuilds statistics, surfaces, light and wells: `core.well` and `core.light` are set before it.
- Whoever calls `_newton` leaves `light.photons` at the state it accepts (`_newton` restores them only when it fails).
- Parking the output fields on the host would save about 70 B per cell beside a factor of a few kB per cell: not done.

## Mesh kinds (`drift_diffusion_3d.py`, `drift_diffusion_fem.py`, `drift_diffusion_tet.py`)
- Tensor faces are the x, then y, then z blocks, each in C order of the window. `_face_average` and the permittivity per
  face rely on this order.
- A new mesh kind needs `site_generation`, which maps a rate array to the sites exactly as `set_inputs` does: transients
  and AC generation read it.
- The element loops of the triangle system also serve tetrahedra: take the number of nodes from the class data, never a
  literal 3 (the component axis stays 3).
- On tetrahedra the Kuhn diagonals stay faces with a coefficient of about 0. Do not drop them: `_ELEMENT_FIELD_BLOCKS`
  and `HallTransport` need a face for every node pair of an element.
- The Kuhn split gives exactly the tensor finite-volume scheme on the nodes; the pn self-test on tetrahedra compares
  with its tensor twin on that basis.
- Edge-based field generation needs face families that each tile the window once (`supports_field_generation`); element
  meshes integrate per element instead.
- On triangles a gate also holds the semiconductor nodes at the interface. Their carrier charge is subtracted from its
  AC current, but not from the DC `gate_charge`, which is the D flux alone.

## Features inside the core
- Stress (`stress_effects.py`): band edge shifts enter in `_set_bands` alone. Never shift n_i or a contact potential on
  its own, or a current flows at zero bias.
- A mobility tensor (stress) or a magnetic field leaves no single mobility per element or edge: a feature that needs one
  joins `_refuse_scalar_mobility_features`.
- The output `space_charge` is the whole free charge of the volume (carriers, dopants, bulk traps; not the polarisation),
  as in the electric types: a new volume charge joins it in `outputs` of both core classes. Interface charge and
  interface traps are charge per area and stay out (scalar `trapped_charge_<feature>`). `core.scale` leaves the trap
  density out: the error control of the transient adds it, else an undoped insulator with traps takes tiny steps.
- Field of a site (`site_field_faces`, `site_field`, `site_field_slopes`): grids take the face gradient, triangles and
  tetrahedra the volume mean of the semiconductor elements; its derivatives fit blocks per face, no new matrix entry.
- Field release acts on a trap that the carrier leaves charged (electrons from donors, holes from acceptors);
  geiger_mode, noise and AC refuse it.
- Schottky contacts: the image force and the field emission are exact functions of the field at the contact face
  (`SchottkyBarriers.field_factors`), each thermionic direction with its own factor: the image force on both (no current in
  equilibrium), field emission on the flux that leaves the metal alone. Only tunneling_mass is lagged.
- Pyroelectric polarisation is a function of the lattice temperature inside `set_inputs`, so a transient ramps it with the
  other temperature dependences: no slot of its own, which would arrive at another time.
- The polarisation charge `bound_charge` is not free charge: a new sum of Poisson fluxes that stands for free charge
  subtracts it, as `gate_charge` does.
- Every Poisson residual subtracts `_bound_density` (polarisation and interface charge), also that of the
  density-gradient equilibrium.
- Hall effect (`magnetic_transport.py`): a face flux depends on every node of the elements at the face, so its
  derivatives by the two sites (lo, hi) alone are incomplete.
- `_recombination` includes `surface_recombination` only with the default weight; with a weight of your own you get the
  bulk rate.
- Traps: `surface_states.Traps` is the one implementation for interfaces and the volume (`bulk_traps.py`: levels, light,
  field release); an entry's weight is area / volume or 1. The occupation is eliminated, so J depends on the time
  derivative. An analysis that uses J at a frequency replaces the trap blocks, as `SmallSignalAnalysis._trap_blocks`
  does. Take the captures of the last state with `state_trap_time`, never the steady rate: electrons and holes differ
  while the traps fill.
- `surface_mobility` is lagged and not in Newton, because the normal field needs diagonal neighbours, which the matrix
  pattern does not have.
- doping_profile: the dose of a profile is dose x window area at every spread, since the window is mirrored at the faces
  of the region. A new profile or window kind keeps that. A name that a live parameter may change goes into
  `definition_doping_profiles.FOLLOWED`, else a reused build keeps the old profile.
- `temperature_laws` scale the material values once: a model with a temperature dependence of its own (arora, masetti)
  never takes the power law too.
- Slot 'generation' has one overwriting writer. Light absorbed by one and by two photons together needs a new coupling
  that writes the sum.

## Transient and external circuit (`transient.py`, `circuit_drive.py`)
- `core.time_term` and `core.trap_time` are None outside a stage: whoever sets them resets them in a finally.
- The displacement current takes the stage's own discrete time derivative D(y) = c y + h, of the held Poisson reactions at
  a terminal and of the potential inside (`_Point.potential_rate`). A finite difference of `gate_charge` instead breaks
  Kirchhoff by the time error.
- A term that reaches a held row must be in J too, else the terminal conductance Y of a circuit is wrong and its loop
  slows down.
- `contact_voltages` / `gate_voltages` of circuit-driven terminals are results (`publish`), never inputs.
- The input waveforms are evaluated by the physics at every stage, not by `BuildContext.follow_time`: implicit stages
  need values at any time.
- `before_stage` may move only what is continuous in time and leaves the density scale and the pinned set alone (now:
  the lattice temperature). Everything else restarts the history.
- Whatever shortens `TransientIntegrator.history` must also leave the circuit without a previous step (`dt_previous`
  None).
- The heat of a transient has one reader per transfer window: reading it empties the sum.
- Lagged terms in a transient would need an update inside `_stage`, with its effect on Kirchhoff and the error control.

## Small signal and noise (`small_signal.py`, `noise.py`)
- frequency_response makes drift_diffusion a solved physics, which the background stage does not step: it solves its own
  DC state, and couplings that read it are refused. To couple it, leave it out of `StudySpec.solved_physics`.
- With quantum potentials a single linear solve has a backward error of about 1e-3 in rows of small terms. Newton
  corrects it; a solve whose currents are read refines once.
- Noise sources are 2 x (forward + backward event rate) of the discrete rates, never 4 q n D V: only so S = 4 k T Re Y
  holds to round-off in equilibrium. Edge weights stay signed there: abs() breaks the equality.
- Traps and Shockley-Read-Hall recombination in the noise follow the (c, h) form of `surface_states.Traps.captures`: change
  both.

## Geiger mode (`geiger.py`)
- Newton starts from P = 1. From below it can fall to the solution P = 0.
- The state is solved without impact_ionization; only the coefficients of the feature ionise.

## Contact velocities and sunlight (`contact_recombination.py`, `illumination.py`, `solar_spectrum.py`)
- An ohmic contact with a recombination velocity lives in `_face_coefficients` alone. A term that reads
  `_mobility_coefficients` or `carrier_n` / `_p` at a contact face sees an ideal contact.
- On elements a held node owns a share of the free elements beside it. Pairs made there go to the free neighbours of a
  slow contact (`free_generation`, used by `set_inputs` and `site_generation`), else the contact takes them whatever
  its velocity is. A new per-element carrier source must pass through it too.
- `illumination` refuses what straight light cannot do (a front that is not flat, an absorbing material in the way, a
  mirror plane behind): keep it so, a wrong depth gives a believable photocurrent.
- `solar_spectrum.py` holds published rows as text, with the licence of its source: never edit, thin or refit them.

## Light and quantum wells (`light_emission.py`, `travelling_light.py`, `quantum_well_layer.py`)
- The photon balance is a bordered row, not an unknown of `newton_layout`. Whoever solves with J itself corrects its
  solution with the border (`_photon_border`, `PhotonBorder`), or the light stands still in that response.
- `TravellingLight.photons` is an array: replace it, never write into it, because `_newton` puts a reference back.
- A new analysis carries the photon rows or refuses `light.solved` / `light.travelling`.
- Powers and rates of `LightEmission.report` are those of the whole device; contact currents stay per metre. A new mode
  sum over cell sizes divides by `span`.
- Densities, gain, N_c and N_v of well cells are the share f times those of the wells: a new rate ~ n^m there needs its
  own power of f.
- The well tables are cached per recipe, doping and wavelength for the whole process: whatever else they depend on must
  join the key.

## Density gradient (`density_gradient.py`)
- The quantum potentials enter through the degeneracy logs. A term that reads g, `degeneracy_product` or `quasi_fermi`
  has them; one that reads `eta_n` / `eta_p` or n_i alone sees the classical band edges and joins
  `DensityGradient.REFUSED_TERMS`.
- A source with the equilibrium product n_i^2 needs its derivative by lambda (`_equilibrium_pair_rate`).
- Do not take lambda out of the Newton system: lagged, it does not converge on 0.1 nm cells.

## Solver, solve method and estimates (`definition.py`, `definition_small_signal.py`)
- Chord steps count in `newton_iterations`, so there are fewer factorisations than iterations.
- A renamed or new part of `DriftDiffusionCore.solve` changes `_newton_method` (steps), `_time_estimate` (part labels
  `_EQUILIBRIUM_NEWTON`, `_NEWTON`, `_NEWTON_RAMP`, `_NEWTON_RE_SOLVE`) and the memory labels together: they find each
  other by label. A new time scheme joins `transient_method_step`, which raises on unknown ones.
- Counts of every mesh kind come from `_newton_system`: COO entries are assembly traffic, CSR entries the factorised
  matrix. Never use one for the other.
- The counters of role 'linear' add up Newton and small-signal factors: a new factor on it changes `_planned_systems`
  and may not claim the count of the role alone.
- The small-signal factor books only its bytes beyond the Newton factor, which is freed before it.

## Traps of test models
- Face sums at a contact (the reactions of its held rows, `heat_power` against sum(I V)) have a round-off floor of about
  1e-16 of q D N / h, whatever the Newton tolerance: 1e-12 A/m at N_D 1e24 and 2 nm cells; scale them by
  `contact_current_gross`. `contact_currents` has not: judge it by `TerminalCurrents.error`.
- Gated stacks in strong inversion without current: with a lifetime of 1e-6 s Newton stalls near psi_s = 0.8 V, because
  only that generation ties the surface electrons to the body. Use 1e-10 s, which does not change the equilibrium. A fix
  in the solver (an equilibrium shortcut, quasi-Fermi variables) is open.
- Uniform bars a few Debye lengths apart couple electrostatically, and an insulator cell between held contact cells
  bends the potential at the contact edge. Use two physics on one region and keep insulators off the contact columns.
- V alone gives a wrong Hall voltage at an edge: compare quasi-Fermi potentials.
- A perturbed start state is not a solved one: leave its record and the first two steps out of a Kirchhoff check.
- Solve cost grows with the y extent (band about 3 wy): keep test windows short in y.
- Self-tests that need SuperLU pin a scipy_splu node: Automatic is cuDSS on the gpu.
- A new library semiconductor with band data joins the data case of `selftests_library_materials.py`.

## Not covered by any self-test or example
- Triangles: gates; EM couplings in a model run. Tetrahedra: a model run with gates, field generation, surface mobility
  or a transient; gmsh and swept-prism meshes.
- Hall effect: transient, frequency_response, local temperature, mesh convergence of a biased junction.
- Moving temperature: triangles, a driving circuit, TR-BDF2, radiative escape, Peltier heat, mirror planes.
- External circuit: triangles, tetrahedra, mirror planes, schottky_contact, nonlinear elements or transmission lines
  beside a device.
- Light: mode_intensity as an expression, coupled heat, the roll-off frequency of a laser, axisymmetric LEDs, light
  along x or y, mirror planes across uniform light, a resonator solved in 3D or (r, z), travelling light with a circuit.
- Quantum wells: a laser or LED model, several drawn wells, mirror planes, 3D and axisymmetric models, layer_data in a
  run, temperatures other than 300 K.
- Noise: the separate factor of A^T (cuDSS), mirror planes, noise beside a circuit.
- Geiger mode: probabilities on tetrahedra, fields across the grid axes, surface and tunnelling counts, mirror planes,
  local temperature, cuDSS.
- Density gradient: ramps with a current, penetration in the Jacobian case, axisymmetric meshes, masses fitted to
  Schroedinger-Poisson, other back ends than SuperLU.

## Not built
- Tunnelling through a heterobarrier between distant sites, and the interface-spike correction: they need pattern
  entries beyond the neighbours of a face.
- On tetrahedra: trap-assisted and non-local tunnelling, thermionic emission, schottky_contact, transient_probe,
  couplings, a gpu twin.
