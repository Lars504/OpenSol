"""Heat conduction on a triangle mesh: FEMHeatPhysics, P1 / P2 Lagrange on the conducting
window elements (fem.diffusion), steady or implicit-Euler transient, planar or axisymmetric (r, z); the HeatPhysics
field names, slots and feature API where they apply. State arrays are per element (D12: T at the element centroid);
FEMHeatMixin is the heat physics shared with FEMHeatPhysics3D."""
import math

import numpy as np

from ...core.backend import to_host, write_host_into
from ...core.constants import DTYPE, STEFAN_BOLTZMANN
from ...core.fv_diffusion import BCSide, host_copies, write_host_copies
from ...core.iteration_log import active_log
from ...core.monitors import probe_counts, rewind_probes
from ...fem.diffusion import (EdgeCondition, FEMDiffusionPhysicsBase, coefficient_tensor, element_means,
                              no_conduction_axis)
from ...fem.indicators import CarriedFlux, diffusion_indicator
from ...fem.renderer import FEMFieldRenderer
from ..em.index_reference import record_reference_index
from .contact_layers import (CONTACT_TOLERANCE, ContactLaw, InterfaceTemperatures, constant_conductance,
                             contact_stream, contact_unconverged)
from .fields import heat_state
from .materials import THERMAL_SCHEMA
from .renderer import FEM_FIELD_INFOS
from .solver import (ANCHOR_TEXT, CAPACITY_MATERIALS, PHASE_MAX_ITERATIONS, PHASE_MIN_STEP_SCALE, PHASE_TOLERANCE,
                     RADIATION_MAX_ITERATIONS, RADIATION_TOLERANCE, REMEDY_TEXT, SteadyStart, check_phase_change,
                     check_radiating_temperature, check_radiation, check_time_settings, invert_phase_enthalpy,
                     phase_fraction, phase_unconverged, radiation_linearisation, radiation_stream,
                     radiation_unconverged)
from .surface_law import SURFACE_LAW_SLOT, SurfaceLawTerm, surface_law_stream, surface_law_unconverged

# Thermoelectric heat flux slot (currents_heat_peltier): S J [W/(m^2 K)] on the heat mesh, one float32 array: element
# means (d, n_elements), or from quadratic currents, whose J is linear in an element, its values at the element corners
# (d + 1, d, n_elements); the Peltier heat flux is S T J with T of the last solve (lagged).
THERMOELECTRIC_SLOT = 'thermoelectric_flux'
RANGE_ERROR_SHARE = 5e-3   # of the temperature span: a transient step further out of its range is told in the run log
PELTIER_COUPLING = 'currents_heat_peltier'   # the coupling type that fills it (coupling.definitions_thermoelectric)


class FEMHeatMixin(SteadyStart):
    """Heat physics over a FEMDiffusionPhysicsBase[3D] (FEMHeatPhysics, FEMHeatPhysics3D): T0 handling, steps, state,
    sources, radiation and per-element fields; a subclass gives _operator_materials, _coefficient_tensor(materials) and
    the boundary-entity hooks of radiation (_entity_count, _add_entity_condition, _set_entity_condition,
    _entity_rise) and of the contact layers (_facet_elements, _contact_trace_map, _contact_traces)."""

    name = 'heat'
    material_schema = THERMAL_SCHEMA
    solves_every_step = True   # no dirty check (as HeatPhysics)
    slot_names = ('volumetric_power', THERMOELECTRIC_SLOT, SURFACE_LAW_SLOT)
    _probe_field = 'T'
    _operator_materials = frozenset()

    def _init_heat(self, T0, time_mode, time_step) -> None:
        """Checked time settings and the reference temperature (before _init_fem)."""
        check_time_settings(time_mode, time_step)
        self.T0 = float(T0)
        self.reference_value = self.T0
        self.time_mode = time_mode
        self.time_step = float(time_step)
        self.time = 0.0
        self._assembled_time_step = None
        self._capacity_stale = False
        self._tensor = None        # host (n_elements, d, d) k of the last assembly
        self._flux_stale = False   # heat_flux_abs is computed on read (_refresh_flux), not after every step
        self._flux_tensor = None
        # radiation terms: [boundary entities, condition handle, eps sigma, T_amb, T of the last linearisation]
        self._radiation = []
        self.radiation_iterations = 0   # steady re-linearisations solved (work counter)
        self.runtime_warnings = []      # append-only study log (an unconverged radiation loop)
        self.runtime_notes = []         # the largest temperature error of a step that leaves the range (_check_range)
        self._range_error = RANGE_ERROR_SHARE
        self._axis_warned = False
        # surface-to-surface radiation (as HeatPhysics): per feature (host element bool union, eps, T_amb), the shared
        # (side, enclosure, shadowing), the built {'term', 'entities', 'handle'}
        self._s2s_sets = []
        self._s2s_settings = None
        self._s2s = None
        self.s2s_patches = 0
        # phase change (add_phase_change; transient steps, linear elements): {'elements' bool, 'latent' L per element,
        # 'centre' T_pc / 'width' dT per full dof (NaN off the phase nodes)}; None = none
        self._phase = None
        self._phase_capacity = None   # full-numbering latent diagonal L m d alpha / dT / dt of the last iterate
        self.phase_iterations = 0     # enthalpy Newton solves beyond the first of each step (work counter)
        # contact layers (add_contact_layer; fem.interface_layers): per layer {'facets', 'inside', 'outside' (mesh
        # elements per facet), 'h', 'version', 'handle' (system interface handle, None until finalize registers it),
        # 'traces' (the cached traces of _layer_traces), 'law' (a contact_layers.ContactLaw h(T), else None) and
        # 'facet_h' (its value per facet at the last evaluation, read by the 'h' callable)}
        self._contact_layers = []
        self._interface = InterfaceTemperatures()   # where the laws were last evaluated
        self.contact_iterations = 0     # steady R(T) rounds of the contact layers solved (work counter)
        # S J of the THERMOELECTRIC_SLOT (float32, run backend), None until a currents_heat_peltier transfer: the
        # Peltier load int S T J . grad w, T of the values before the solve (lagged one solve)
        self._thermoelectric_flux = None
        self._surface_law = None            # surface_law.SurfaceLawTerm of a coupling (attach_surface_law)
        self.awaits_surface_law = False     # a coupling will attach one: the first step assembles, not finalize

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the thermal schema, record the thermo-optic reference indices, allocate the per-element state."""
        self.domain = domain
        self.system.defined_outside = True   # where nothing conducts the temperature stands or follows its heat
        materials = domain.materials
        materials.add_properties(self.material_schema)
        record_reference_index(materials)
        xp = self.xp
        count = domain.mesh.n_elements
        self.T = xp.full(count, self.T0, dtype=DTYPE)
        self.Q = xp.zeros(count, dtype=DTYPE)
        self.Q_ext = xp.zeros(count, dtype=DTYPE)
        self._heat_flux = xp.zeros(count, dtype=DTYPE)
        self._T0_device = xp.asarray(self.T0, dtype=DTYPE)

    def finalize(self) -> None:
        """Re-record the thermo-optic reference indices, register the contact layers (their dof copies), build and
        linearise a surface-to-surface enclosure and assemble (fails early on unanchored regions)."""
        record_reference_index(self.domain.materials)
        self._register_contact_layers()
        if self._s2s_sets and self._s2s is None:
            self._linearise_radiation()
        self.rebuild_operator()

    def materials_changed(self, names) -> None:
        names = set(names)
        if self._operator_materials & names:
            self.system.operator_dirty = True
        if CAPACITY_MATERIALS & names:
            self._capacity_stale = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Steady solve, or (transient mode, finite dt) one implicit-Euler step over [t, t + dt] (T, `time` and probe
        samples then belong to t + dt)."""
        t = 0.0 if t is None else float(t)
        if self.start_is_solved(t, dt):
            return
        transient = self.time_mode == 'transient' and dt is not None and math.isfinite(dt)
        time_step = float(dt) if transient else math.inf
        if not time_step > 0.0:
            raise ValueError(f"heat '{self.name}': transient step needs dt > 0, got {dt}")
        self._begin_step(t, transient)
        # radiation: Newton-linearised at the current T (transient: lagged one step); steady: re-linearised and
        # re-solved until the radiating entities' T settles (each re-linearisation re-assembles: h changes)
        radiating = bool(self._radiation or self._s2s_sets)
        # contact layers with R(T): the temperatures of the step start (transient), iterated with the radiation (steady)
        contacts_follow = any(layer['law'] is not None for layer in self._contact_layers)
        contact_loop = contacts_follow and not transient
        if contacts_follow and transient:
            self._update_contacts()
        law = self._checked_surface_law(transient)
        iterations = (RADIATION_MAX_ITERATIONS if ((radiating or contact_loop or law is not None) and not transient)
                      else 1)
        log = active_log() if iterations > 1 else None
        previous = (self.system.values.min(), self.system.values.max()) if transient else None
        change = contact_change = law_change = 0.0
        for iteration in range(iterations):
            if contact_loop:
                contact_change = self._update_contacts(keep_settled=iteration > 0, accelerate=True)
                if log is not None and iteration:
                    log.add(contact_stream(self.name), iteration, contact_change)
            if radiating:
                change, coldest = self._linearise_radiation(keep_settled=iteration > 0, accelerate=not transient)
                if log is not None and iteration:
                    log.add(radiation_stream(self.name), iteration, change)
            if law is not None:
                law_change = law.linearise(keep_settled=iteration > 0 and change <= RADIATION_TOLERANCE
                                           and contact_change <= CONTACT_TOLERANCE)
                if log is not None and iteration:
                    log.add(surface_law_stream(self.name), iteration, law_change)
            if radiating or contact_loop or law is not None:
                settled = (iteration > 0 and change <= RADIATION_TOLERANCE and contact_change <= CONTACT_TOLERANCE
                           and law_change <= RADIATION_TOLERANCE)
                if radiating and (transient or settled):   # the T of the last step / the settled solve
                    check_radiating_temperature(self.name, coldest, 'boundaries')
                if settled:
                    break
                if iteration:
                    self.radiation_iterations += int(radiating)
                    self.contact_iterations += int(contact_loop)
            if transient and self._phase is not None:
                self._solve_phase_change(time_step)   # assembles per Newton iterate
            else:
                if (self.system.operator_dirty or time_step != self._assembled_time_step
                        or (transient and self._capacity_stale)):
                    self._assemble(time_step)
                if law is None:
                    self.system.solve(self._source(), self._thermoelectric_load())
                else:
                    law.solve(self._source(), self._thermoelectric_load())
        else:
            if iterations > 1 and radiating and not change <= RADIATION_TOLERANCE:
                self.runtime_warnings.append(radiation_unconverged(self.name, iterations, 'boundaries'))
            if iterations > 1 and contact_loop and not contact_change <= CONTACT_TOLERANCE:
                self.runtime_warnings.append(contact_unconverged(self.name, iterations, self._interface))
            if law is not None and not law_change <= RADIATION_TOLERANCE:
                self.runtime_warnings.append(surface_law_unconverged(self.name, law_change))
                law.law.settle(law.temperature())
        if transient:
            self._check_range(previous, t + time_step, time_step)
        self._publish()
        record_time = t + time_step if transient else t
        if transient:
            self.time = record_time
        self._record_probes(record_time)

    def _check_range(self, previous, time, time_step) -> None:
        """A note on the largest distance by which a transient step left the range of the temperatures before it and of
        what it is driven by: elements too large for the step beside an abrupt change of the temperature."""
        if self._thermoelectric_flux is not None:
            return
        values = self.system.values
        low, high = self.system.drive_range(self._source())
        span = values.max() - values.min()
        below, above = min(previous[0], low) - values.min(), values.max() - max(previous[1], high)
        error = max(below, above)
        if not error > self._range_error * span:
            return
        self._range_error = error / span
        materials = self.domain.materials
        capacity = (np.asarray(to_host(materials.rho), dtype=np.float64)
                    * np.asarray(to_host(materials.cp), dtype=np.float64))
        conductivity = np.einsum('mii->m', self._tensor) / self._tensor.shape[1]
        stores = (capacity > 0.0) & (conductivity > 0.0) & self.system.window_elements
        text = (f'the step to t = {time:.4g} s left the range of temperatures it can have by {error:.3g} K '
                f'({error / span:.1%} of the temperature span, {"below" if below >= above else "above"} it). ')
        if no_conduction_axis(self._tensor[stores]).any():
            if not self._axis_warned:
                self._axis_warned = True
                self.runtime_warnings.append(
                    text + 'A material here conducts along some axes only, and the elements still exchange heat across '
                    'them: use a tensor mesh, whose cells do not')
            return
        reach = math.sqrt(time_step * float((conductivity[stores] / capacity[stores]).min())) if stores.any() else 0.0
        self.runtime_notes = [
            text + 'An abrupt change of the temperature beside elements that are large for the time step does this; it '
            'fades where heat spreads over the elements. In one step heat spreads over sqrt(k dt / (rho cp)) = '
            f'{reach:.3g} m in the material that conducts it slowest: refine the elements there toward this size, or '
            'take longer steps']

    def _before_mesh_motion(self) -> None:
        """A moving mesh (set_mesh_displacement): a steady solve re-assembles on the deformed elements; a transient
        run takes no mesh-velocity term, so a displacement change after its first step is refused (the nodal T would
        be carried with the moving nodes)."""
        if self.time_mode == 'transient' and self.time > 0.0:
            raise RuntimeError(f"heat '{self.name}': the mesh moved at t = {self.time:.6g} s during a transient run; "
                               'transient heat has no mesh-velocity (ALE convection) term, so it follows a moving '
                               'mesh only before its first step (use a stationary study, or coefficient_form_pde '
                               'with d_a = rho cp, c = k, which carries the mesh velocity)')

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next run re-solves from the last field."""
        self._clear_probes()
        self._start_solved = False
        self.runtime_notes = []
        self._range_error = RANGE_ERROR_SHARE
        self._axis_warned = False

    def _clear_probes(self) -> None:
        for probe, *_ in self.probes:
            probe.clear()

    variable_time_step = True

    def dt_limit(self) -> float:
        return self.time_step if self.time_mode == 'transient' else math.inf

    # --- steps taken back (PhysicsSolver.repeat_refusal) ---
    def repeat_refusal(self) -> str:
        return ''

    def step_state(self):
        """(nodal rise, T, time, probe sample counts): radiation, contact layers and phase change restart from it."""
        return self.system.values.copy(), self.T.copy(), self.time, probe_counts(self.probes)

    def restore_step(self, state) -> None:
        values, temperature, self.time, samples = state
        self.system.values[...] = values
        self.xp.copyto(self.T, temperature)
        self._flux_stale = True
        rewind_probes(self.probes, samples)

    def state(self) -> dict:
        return heat_state(self.T, self._T0_device, self.Q, self.Q_ext, self.domain.materials)

    def inject_source(self, name: str, array) -> None:
        if name == THERMOELECTRIC_SLOT:
            self._inject_thermoelectric_flux(array)
            return
        if name == SURFACE_LAW_SLOT and self._surface_law is not None:
            self._surface_law.law.inject(array)
            return
        if name != 'volumetric_power':
            raise ValueError(f"heat '{self.name}' accepts sources 'volumetric_power', '{THERMOELECTRIC_SLOT}'; got "
                             f"'{name}'")
        self.xp.copyto(self.Q, self.xp.asarray(array, dtype=DTYPE))

    # --- surface law of a coupled physics (surface_law.py) ---------------------
    def attach_surface_law(self, law) -> None:
        """The heat [W/m^2] another physics draws from a surface as a law q(T) (surface_law.SurfaceLawTerm), once."""
        if self._surface_law is not None:
            raise ValueError(f"heat '{self.name}': a second coupling gives a surface heat law; one per heat physics")
        self._surface_law = SurfaceLawTerm(self, law)
        self.system.operator_dirty = True

    def detach_surface_law(self) -> None:
        """Take the law away again: the temperature stays as solved with it, the operator is that of the solid alone."""
        self._surface_law.detach()
        self._surface_law = None

    def _checked_surface_law(self, transient):
        """The SurfaceLawTerm of this step, None without one."""
        if self._surface_law is None:
            if self.awaits_surface_law:
                raise RuntimeError(f"heat '{self.name}': the coupling that takes heat from its surface is "
                                   'not there yet')
            return None
        if transient:
            raise RuntimeError(f"heat '{self.name}': a coupled surface heat law holds for a steady state only, not in "
                               'a time-dependent run')
        return self._surface_law

    def read_sources(self) -> None:
        """solver_hooks.SourceReadingSolver: the final word of a coupled surface law on the solved state."""
        if self._surface_law is not None:
            self._surface_law.law.report()

    def scalars(self) -> dict:
        """target_scalar_outputs of the coupling that gives a surface law; {} without one."""
        return {} if self._surface_law is None else self._surface_law.law.scalars()

    # --- thermoelectric terms (currents_heat_peltier, heat_currents_seebeck) ----
    def _axis_count(self) -> int:
        return int(self.domain.mesh.points.shape[1])

    def _inject_thermoelectric_flux(self, array) -> None:
        """THERMOELECTRIC_SLOT: S J [W/(m^2 K)] per axis and element (d, n_elements), or per element corner (d + 1, d,
        n_elements), on this mesh."""
        xp = self.xp
        shape = (self._axis_count(), self.domain.mesh.n_elements)
        if tuple(array.shape) not in (shape, (shape[0] + 1, *shape)):
            raise ValueError(f"heat '{self.name}': source '{THERMOELECTRIC_SLOT}' of shape {tuple(array.shape)}, "
                             f'expected {shape} (S J per axis and element, same mesh) or {(shape[0] + 1, *shape)} '
                             '(per element corner)')
        if self._thermoelectric_flux is None or self._thermoelectric_flux.shape != array.shape:
            self._thermoelectric_flux = xp.zeros(tuple(array.shape), dtype=DTYPE)
        xp.copyto(self._thermoelectric_flux, xp.asarray(array, dtype=DTYPE), casting='same_kind')

    def _thermoelectric_host(self):
        """Host float64 S J of the slot, (n_elements, d) or per corner (n_elements, d + 1, d); None without one or when
        it is 0 everywhere. ValueError on non-finite values; NotImplementedError when it reaches an infinite-element
        layer."""
        if self._thermoelectric_flux is None:
            return None
        flux = np.moveaxis(np.asarray(to_host(self._thermoelectric_flux), dtype=np.float64), -1, 0)
        if not np.isfinite(flux).all():
            raise ValueError(f"heat '{self.name}': the thermoelectric flux S J is not finite (a diverging "
                             'thermoelectric loop)')
        if not flux.any():
            return None
        stretch = self.system.stretch
        if stretch is not None and flux[stretch.layer].any():
            raise NotImplementedError(f"heat '{self.name}': a Peltier heat flux inside the infinite-element layer is "
                                      'not mapped (keep thermoelectric materials in the modelled region)')
        return flux

    def _thermoelectric_load(self):
        """Full-numbering Peltier load int S T J . grad w (T the absolute T of the current values) on the last assembly;
        None without a thermoelectric flux. Linear elements and S J per element: with the element mean of T, exact.
        Else system.carried_load, which needs J only as its own solve balances it: S T J with one S then leaves T
        alone, as in the equations."""
        flux = self._thermoelectric_host()
        if flux is None:
            return None
        if self.system.order > 1 or flux.ndim == 3:
            return self.system.carried_load(flux, self.T0)
        mean_rise, _ = element_means(self.system.element_integrals())
        return self.system.gradient_load(flux * (self.T0 + mean_rise)[:, None])

    def temperature_gradient(self, out=None, reader_order=None):
        """grad T [K/m] of the last solution, float32 on the run backend (0 off the solved elements): element means (d,
        n_elements); for a potential of `reader_order` that follows S grad T (heat_currents_seebeck) and quadratic T
        its values at the element corners (d + 1, d, n_elements), or, for a linear one, of the linear interpolant of T.
        Written into `out` when given."""
        if reader_order is not None and self.system.order > 1:
            gradient = (self.system.linear_gradients().T if reader_order == 1
                        else np.moveaxis(self.system.corner_gradients(), 0, -1))
        else:
            gradient = element_means(self.system.element_integrals())[1].T
        xp = self.xp
        value = xp.asarray(gradient, dtype=DTYPE)
        if out is None:
            return value.copy()
        xp.copyto(out, value)
        return out

    def thermoelectric_junction_totals(self, entities) -> tuple:
        """(heat flow, Peltier heat) at the dofs of mesh facets `entities` (triangles: edges, tetrahedra: faces) of
        the last solve [W; planar triangles W/m; (r, z) the whole ring]: the heat flow is the reaction of their held
        (temperature) dofs, the heat entering the domain there (Peltier flux included; free dofs add ~0); the Peltier
        heat is the sum over their dofs of int S T J . grad w + int S J . grad T w, the heat the thermoelectric
        terms release there (> 0 released, < 0 absorbed: (S_1 - S_2) T J . n at a junction, exact for a uniform J).
        Mirror images are the caller's."""
        system = self.system
        reaction_ids, full_ids = self._junction_dofs(np.asarray(entities, dtype=np.int64))
        flow = system.reaction(reaction_ids) if reaction_ids.size else 0.0
        peltier = 0.0
        flux = self._thermoelectric_host()
        if flux is not None and full_ids.size:
            if system.order > 1 or flux.ndim == 3:
                load = system.carried_load(flux, self.T0, released=True)
            else:
                mean_rise, gradient = element_means(system.element_integrals())
                load = system.gradient_load(flux * (self.T0 + mean_rise)[:, None],
                                            np.einsum('mc,mc->m', flux, gradient))
            peltier = float(load[full_ids].sum())
        scale = self.ring_angle if getattr(self, 'axisymmetric', False) else 1.0
        return float(flow) * scale, peltier * scale

    def _junction_dofs(self, entities) -> tuple:
        """(dof indices of system.reaction, full-numbering ids) of the facets' dofs."""
        raise NotImplementedError

    # --- heat API (the definition callbacks) ----------------------------------
    def add_fixed_temperature(self, mask, T, inside=None) -> None:
        """Hold T [K] (a number) on every dof of the masked elements (inside: unused, the mesh conforms)."""
        self.add_fixed_value(mask, T)

    def add_heat_source(self, mask, Q) -> None:
        """Add Q [W/m^3] (number or per-element array) to Q_ext on the masked elements."""
        self._add_masked(self.Q_ext, mask, Q)

    def set_initial_temperature(self, mask, T) -> None:
        """Write T [K] (a number) on the dofs of the masked elements."""
        self.set_initial_value(mask, T)

    def add_phase_change(self, mask, T_pc, dT, L) -> None:
        """Latent heat L [J/kg] over T_pc -/+ dT / 2 [K] (solver.phase_fraction) on the masked window elements, as a
        per-node enthalpy: their capacity is row-sum lumped (linear elements only), so a node's energy is its lumped
        heat capacity x T plus its lumped latent mass x alpha(T_node); transient steps solve the enthalpy form
        (_solve_phase_change), a steady solve ignores it. ValueError on elements another phase change covers, or on
        nodes shared with one of another T_pc / dT (a node has one transition)."""
        check_phase_change(self.name, T_pc, dT, L)
        system = self.system
        if system.order != 1:
            raise ValueError(f"heat '{self.name}': phase change on triangles / tetrahedra needs linear elements "
                             "(discretization 'linear'): its per-node enthalpy takes the row-sum lumped capacity, "
                             'and quadratic vertex rows sum to zero or below')
        elements = self.element_mask(mask) & system.window_elements
        if not elements.any():
            raise ValueError(f"heat '{self.name}': the phase change selects no window element")
        full = system.full
        if self._phase is None:
            self._phase = {'elements': np.zeros(elements.shape, dtype=bool), 'latent': np.zeros(elements.shape),
                           'centre': np.full(full.n_dofs, np.nan), 'width': np.full(full.n_dofs, np.nan)}
        phase = self._phase
        if (phase['elements'] & elements).any():
            raise ValueError(f"heat '{self.name}': two phase_change features cover the same elements; one material "
                             'has one transition per element: make their selections disjoint')
        nodes = np.unique(full.element_dofs[elements])
        shared = nodes[~np.isnan(phase['centre'][nodes])]
        if shared.size and not (np.all(phase['centre'][shared] == float(T_pc))
                                and np.all(phase['width'][shared] == float(dT))):
            raise ValueError(f"heat '{self.name}': two phase_change features of different T_pc / dT touch at mesh "
                             'nodes, but a node carries one transition: separate them by a layer without phase '
                             'change, or give them equal T_pc and dT')
        phase['elements'] |= elements
        phase['latent'][elements] = float(L)
        phase['centre'][nodes] = float(T_pc)
        phase['width'][nodes] = float(dT)
        self._phase_capacity = None
        system.operator_dirty = True   # the transient capacity of these elements becomes lumped

    def phase_indicator(self):
        """Liquid fraction per element (float32 run backend): on phase_change elements the mean of alpha(T) at their
        nodes (the element mean of the nodal fraction on linear elements), 0 elsewhere."""
        indicator = np.zeros(self.domain.mesh.n_elements)
        phase = self._phase
        if phase is not None:
            elements = phase['elements']
            dofs = self.system.full.element_dofs[elements]
            fraction, _ = phase_fraction(self.T0 + self.system.values[dofs], phase['centre'][dofs],
                                         phase['width'][dofs], np)
            indicator[elements] = fraction.mean(axis=1)
        return self.xp.asarray(indicator, dtype=DTYPE)

    def rebuild_operator(self) -> None:
        """Re-assemble at the last step length (before any step: time_step when transient); left to the first step while
        a coupling has not attached its surface law (it may be the only anchor)."""
        if self.awaits_surface_law and self._surface_law is None:
            return
        time_step = self._assembled_time_step
        if time_step is None:
            time_step = self.time_step if self.time_mode == 'transient' else math.inf
        self._assemble(time_step)

    def temperature_rise(self):
        """T - T0 [K] per element (centroid), float32 run backend."""
        return (self.T - self._T0_device).astype(DTYPE)

    def heat_flux_magnitude(self):
        """|k grad T| [W/m^2] per element (element mean of the flux vector), float32 run backend."""
        self._refresh_flux()
        return self._heat_flux

    def _field(self, component) -> tuple:
        """(DofMap, host coefficients) of a renderer component: T / T_rise nodal, the rest per element (fem_field on
        triangles, lagrange_field on tetrahedra)."""
        if component == 'T':
            return self.nodal_field(self.T0)
        if component == 'T_rise':
            return self.nodal_field()
        if component in ('Q', 'Q_ext'):
            return self.element_field(getattr(self, component))
        if component == 'heat_flux_abs':
            return self.element_field(self.heat_flux_magnitude())
        if component == 'phase_indicator':
            return self.element_field(self.phase_indicator())
        raise KeyError(f"heat '{self.name}' has no field '{component}'")

    def warm_start_fields(self) -> dict:
        """Host copies of the unknown and the coupled Q, to seed a build on the same mesh (sweep warm start)."""
        return {'values': self.system.values.copy(), 'Q': np.array(to_host(self.Q))}

    def seed_warm_start(self, fields) -> tuple:
        self.system.values[...] = fields['values']
        self.xp.copyto(self.Q, self.xp.asarray(fields['Q'], dtype=DTYPE))
        self._publish()
        return ('T', 'Q')

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---
    def solution_state(self, materials=False) -> dict:
        """Host copies of what the renderer reads: the unknown (T / T_rise nodal, heat_flux_abs on read), T, Q, Q_ext
        per element and time; materials: the k tensor of that solve (replaced, never written, per assembly)."""
        state = {'values': self.system.values.copy(), 'arrays': host_copies(self._solution_arrays()),
                 'time': self.time}
        laws = [layer['facet_h'] for layer in self._contact_layers]   # replaced, never written in place
        if any(values is not None for values in laws):
            state['contacts'] = (laws, self._interface.point)
        if self._surface_law is not None:
            state['surface_law'] = self._surface_law.solution_state()
        if materials:
            state['flux_tensor'] = self._flux_tensor
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back in place (the unknown is also the next transient step's start); heat_flux_abs
        is recomputed from it on read."""
        write_host_into(self.system.values, state['values'])
        write_host_copies(self._solution_arrays(), state['arrays'])
        self.time = state['time']
        if 'contacts' in state:
            laws, self._interface.point = state['contacts']
            for layer, values in zip(self._contact_layers, laws):
                if values is not None and not np.array_equal(values, layer['facet_h']):
                    self._set_facet_conductance(layer, values)   # the operator the live solution has re-assembles
        if 'surface_law' in state:
            self._surface_law.restore_solution(state['surface_law'])
        if 'flux_tensor' in state:
            self._flux_tensor = state['flux_tensor']
        self._flux_stale = True

    def _solution_arrays(self) -> dict:
        return {'T': self.T, 'Q': self.Q, 'Q_ext': self.Q_ext}

    # --- radiation (feature radiation on triangles / tetrahedra) ------------------
    def add_face_radiation(self, face, emissivity, ambient_temperature) -> None:
        """Surface-to-ambient radiation eps sigma (T^4 - T_amb^4) on an outer face (its window edges / faces)."""
        if face not in self._faces:
            raise ValueError(f'unknown face {face!r}; expected one of {self._faces}')
        self._add_radiation_term(self._face_entities(face), emissivity, ambient_temperature)

    def _add_radiation_term(self, entities, emissivity, ambient_temperature) -> None:
        """Register one radiation term on mesh edges (2D) / faces (3D): a Robin condition whose per-entity h and
        external are the Newton linearisation at the entity's T, re-linearised by every step."""
        check_radiation(self.name, emissivity, ambient_temperature)
        entities = np.unique(np.asarray(entities, dtype=np.int64))
        if not entities.size or emissivity == 0.0:
            return
        handle = self._add_entity_condition(entities, EdgeCondition('robin'))
        self._radiation.append([entities, handle, float(emissivity) * STEFAN_BOLTZMANN, float(ambient_temperature),
                                None])
        self._linearise_radiation()

    def _linearise_radiation(self, keep_settled: bool = False, accelerate: bool = False) -> tuple:
        """Every radiation term's Robin condition at the current T: loss c (T^4 - T_amb^4) ~ q_k + g (T - T_k)
        (radiation_linearisation), h = g, external = T_k - q_k / g (per entity, in the rise), and the same for the
        surface-to-surface patches (their self slope; accelerate: Anderson on the patch T); returns (largest change
        of a radiating entity's T since its previous linearisation over max(largest T, T_amb), inf at the first;
        coldest radiating T [K]). keep_settled: nothing written when the change is within RADIATION_TOLERANCE."""
        change, coldest, temperatures = 0.0, math.inf, []
        patch_temperature = None
        if self._s2s_sets:
            if self._s2s is None:
                self._build_s2s()
            patch_temperature = self.T0 + self._entity_rise(self._s2s['entities'])
            coldest = float(np.min(patch_temperature))
            change = self._s2s['term'].change(patch_temperature)
        for entities, _, _, ambient, linearised_at in self._radiation:
            temperature = self.T0 + self._entity_rise(entities)
            temperatures.append(temperature)
            coldest = min(coldest, float(np.min(temperature)))
            change = (math.inf if linearised_at is None else
                      max(change, float(np.max(np.abs(temperature - linearised_at)))
                          / max(float(np.max(temperature)), ambient)))
        if keep_settled and change <= RADIATION_TOLERANCE:
            return change, coldest
        count = self._entity_count()
        for term, temperature in zip(self._radiation, temperatures):
            entities, handle, coefficient, ambient, _ = term
            slope, loss = radiation_linearisation(temperature, coefficient, ambient)
            h, external = np.zeros(count), np.zeros(count)
            h[entities] = slope
            external[entities] = np.where(slope > 0.0, temperature - loss / np.where(slope > 0.0, slope, 1.0)
                                          - self.T0, 0.0)
            self._set_entity_condition(handle, EdgeCondition('robin', h=h, external=external))
            term[4] = temperature
        if patch_temperature is not None:
            s2s = self._s2s
            point, slope, loss = s2s['term'].linearise(patch_temperature, accelerate, restart=not keep_settled)
            h, external = np.zeros(count), np.zeros(count)
            h[s2s['entities']] = slope
            external[s2s['entities']] = np.where(slope > 0.0, point - loss / np.where(slope > 0.0, slope, 1.0)
                                                 - self.T0, 0.0)
            self._set_entity_condition(s2s['handle'], EdgeCondition('robin', h=h, external=external))
        self._rhs_changed()
        return change, coldest

    def add_surface_to_surface(self, mask, emissivity, ambient_temperature, side='outside', enclosure='open',
                               shadowing=True) -> None:
        """HeatPhysics.add_surface_to_surface on the mesh: mask = per-element bool union of the feature's objects; the
        patches are the edges (triangles) / faces (tetrahedra) between owner and medium elements
        (surface_radiation.mesh_patches), each a Robin condition of its self slope. Planar only."""
        check_radiation(self.name, emissivity, ambient_temperature)
        if getattr(self.system, 'axisymmetric', False):
            raise ValueError(f"heat '{self.name}': surface-to-surface radiation needs a planar model (no axisymmetric "
                             'view factors)')
        if side not in ('outside', 'inside') or enclosure not in ('open', 'closed'):
            raise ValueError(f"heat '{self.name}': side must be 'outside' / 'inside' and enclosure 'open' / 'closed', "
                             f'got {side!r}, {enclosure!r}')
        settings = (side, enclosure, bool(shadowing))
        if self._s2s_settings is not None and settings != self._s2s_settings:
            raise ValueError(f"heat '{self.name}': every surface_to_surface_radiation feature of one physics forms one "
                             f'enclosure and needs the same side, enclosure and shadowing ({self._s2s_settings} vs '
                             f'{settings})')
        if self._s2s is not None:
            raise ValueError(f"heat '{self.name}': surface_to_surface_radiation features must all apply before the "
                             'first solve')
        self._s2s_settings = settings
        union = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        self._s2s_sets.append((union, float(emissivity), float(ambient_temperature)))

    def _build_s2s(self) -> None:
        """Patches, view factors and radiosity of the registered surfaces (host, once), their Robin condition."""
        from .surface_radiation import Enclosure, SurfaceRadiation, mesh_patches
        side, enclosure, shadowing = self._s2s_settings
        unions, emissivity, ambient = zip(*self._s2s_sets)
        conducting = np.asarray(to_host(self.domain.materials.k_xx), dtype=np.float64).reshape(-1) > 0.0
        patches, entities = mesh_patches(self.domain.mesh, list(unions), conducting, side, emissivity, ambient)
        label = f"heat '{self.name}' surface_to_surface_radiation"
        term = SurfaceRadiation(Enclosure(patches, enclosure == 'closed', shadowing, label), entities)
        handle = self._add_entity_condition(entities, EdgeCondition('robin'))
        self._s2s = {'term': term, 'entities': entities, 'handle': handle}
        self.s2s_patches = patches.count

    # --- contact layers (feature contact_layer; fem.interface_layers) ------------
    def add_contact_layer(self, facets, h, inside=None) -> int:
        """Thin layer of conductance h [W/(m^2 K)] (a film's k_film / d, or 1 / R_c of a contact resistance; > 0: a
        number, a callable f(points (k, q, d), facets (k,)) checked at every assembly, or a contact_layers.ContactLaw
        h(T) evaluated per facet at the temperatures of its two traces, _update_contacts) on interior mesh facets
        (triangles: edges, tetrahedra: faces) across which T jumps: the flux h (T_in - T_out) crosses it, no heat is
        stored in it. inside: (k,) the mesh element on the 'in' side of each facet (heat flow > 0 leaves it; default
        the first of edge_elements / face_elements). Registered at finalize (system.add_interface_layer, sides grouped
        on the window elements that conduct then): facets on the window edge or beside an element of k = 0 are dropped
        there (no heat crosses them), none left raises. Before finalize only; returns the handle of
        set_contact_coefficient / contact_layer_totals."""
        if self._assembled_time_step is not None:   # finalize assembled: the numbering is fixed
            raise RuntimeError(f"heat '{self.name}': contact layers are added before finalize (they split the dof "
                               'numbering)')
        facets = np.asarray(facets, dtype=np.int64).reshape(-1)
        pairs = self._facet_elements()[facets]
        inside = pairs[:, 0].astype(np.int64) if inside is None else np.asarray(inside, dtype=np.int64).reshape(-1)
        if inside.shape != facets.shape or not ((pairs == inside[:, None]) & (inside[:, None] >= 0)).any(axis=1).all():
            raise ValueError(f"heat '{self.name}': contact layer 'inside' must name one of the two elements of each "
                             'facet')
        facets, first = np.unique(facets, return_index=True)   # each facet once (the traces sum over them)
        inside = inside[first]
        layer = {'facets': facets, 'inside': inside, 'outside': None, 'version': 0, 'handle': None, 'traces': None}
        self._set_layer_conductance(layer, h)
        self._contact_layers.append(layer)
        return len(self._contact_layers) - 1

    def _set_layer_conductance(self, layer, h) -> None:
        """The layer's 'h' for the assembly, 'law' and 'facet_h' of a conductance h of any accepted form."""
        law = h if isinstance(h, ContactLaw) else None
        # read on the traces of the coefficient still in place
        temperature = self._facet_temperature(layer, law) if law is not None and layer['handle'] is not None else None
        layer['law'], layer['facet_h'] = law, None
        if law is None:
            layer['h'] = _contact_coefficient(self.name, h)
            return

        def facet_conductance(points, facets):   # 'facets' stays sorted and unique; the assembly asks for its own
            return layer['facet_h'][np.searchsorted(layer['facets'], facets)][:, None]
        layer['h'] = facet_conductance
        if temperature is not None:
            layer['facet_h'] = law(temperature)
            self._interface = InterfaceTemperatures()

    def _set_facet_conductance(self, layer, values) -> None:
        """New per-facet values of a layer with a law; its term is re-assembled."""
        layer['facet_h'] = values
        layer['version'] += 1
        self.system.set_interface_coefficient(layer['handle'], layer['h'])

    def _facet_temperature(self, layer, law) -> np.ndarray:
        """The temperatures [K] `law` depends on (ContactLaw.points: T_m = (T_in + T_out) / 2 per facet, or both), the
        facet averages of the two traces; before the first assembly from the two elements' T."""
        if self._contact_trace_map() is None or self._assembled_time_step is None:
            return self._facet_element_temperature(layer, law)
        inner, outer, unit, _ = self._layer_traces(layer)
        values = self.system.values
        if not law.logarithmic:
            return self.T0 + 0.5 * np.sum(unit * (values[inner] + values[outer]), axis=1) / np.sum(unit, axis=1)
        return law.points(*(self.T0 + np.sum(unit * values[side], axis=1) / np.sum(unit, axis=1)
                            for side in (inner, outer)))

    def _facet_element_temperature(self, layer, law) -> np.ndarray:
        """ContactLaw.points of the T [K] of the two elements beside each facet of a layer."""
        element = np.asarray(to_host(self.T), dtype=np.float64)
        return law.points(element[layer['inside']], element[layer['outside']])

    def _update_contacts(self, keep_settled=False, accelerate=False) -> float:
        """ContactDiffusionSystem.update_contacts on the mesh facets: every law at the interface temperatures of the
        current solution (or their Anderson point); returns their largest relative change."""
        layers = [layer for layer in self._contact_layers if layer['law'] is not None]
        change, conductances = self._interface.evaluate(
            [layer['law'] for layer in layers], [self._facet_temperature(layer, layer['law']) for layer in layers],
            keep_settled, accelerate)
        for layer, values in zip(layers, conductances or ()):
            if not np.array_equal(values, layer['facet_h']):
                self._set_facet_conductance(layer, values)
        return change

    def set_contact_coefficient(self, handle, h) -> None:
        """New conductance h [W/(m^2 K)] (> 0) of an add_contact_layer handle (same facets): re-assembled at the next
        step (a reused sweep build of a contact_layer feature)."""
        layer = self._contact_layers[handle]
        self._set_layer_conductance(layer, h)
        layer['version'] += 1
        if layer['handle'] is not None:
            self.system.set_interface_coefficient(layer['handle'], layer['h'])

    def contact_layer_facets(self, handle) -> np.ndarray:
        """Int64 mesh facets of a registered contact layer (after finalize: the kept interior ones)."""
        layer = self._contact_layers[handle]
        if layer['handle'] is None:
            raise RuntimeError(f"heat '{self.name}': contact layer {handle} is registered at finalize")
        return layer['facets']

    def contact_layer_totals(self, handle) -> tuple:
        """(heat flow [W; planar triangles: W/m of depth; (r, z): the whole ring] from the 'in' side to the 'out' side,
        area-weighted mean jump T_in - T_out [K]) of a contact layer at the current solution, from the traces of both
        sides (cached per assembly map and coefficient). Mirror images are the caller's (touch_factor)."""
        layer = self._contact_layers[handle]
        if layer['handle'] is None:
            raise RuntimeError(f"heat '{self.name}': contact layer {handle} is registered at finalize")
        inner, outer, unit, weighted = self._layer_traces(layer)
        values = self.system.values
        jump = values[inner] - values[outer]
        scale = self.ring_angle if getattr(self, 'axisymmetric', False) else 1.0
        return float(np.sum(weighted * jump)) * scale, float(np.sum(unit * jump)) / float(np.sum(unit))

    def _layer_traces(self, layer) -> tuple:
        """_contact_traces of a registered layer, cached per assembly map and coefficient version."""
        trace_map = self._contact_trace_map()
        cached = layer['traces']
        if cached is None or cached[0] is not trace_map or cached[1] != layer['version']:
            cached = (trace_map, layer['version'], self._contact_traces(trace_map, layer))
            layer['traces'] = cached
        return cached[2]

    def _register_contact_layers(self) -> None:
        """system.add_interface_layer of every contact layer not yet registered, sides grouped on the window elements
        that conduct (any diagonal k > 0) now; drops facets with a side outside them; ValueError when a layer keeps no
        facet or two layers share one. The phase-change node arrays follow the copies."""
        pending = [layer for layer in self._contact_layers if layer['handle'] is None]
        if not pending:
            return
        system = self.system
        tensor = self._coefficient_tensor(self.domain.materials)
        elements = system.window_elements & (np.einsum('mii->mi', tensor) > 0.0).any(axis=1)
        table = self._facet_elements()
        claimed = np.zeros(table.shape[0], dtype=bool)
        for layer in pending:
            pairs = table[layer['facets']].astype(np.int64)
            keep = (pairs >= 0).all(axis=1) & elements[np.maximum(pairs, 0)].all(axis=1)
            if not keep.any():
                raise ValueError(f"heat '{self.name}': a contact layer selects no interior boundary between two "
                                 'conducting parts (its outline lies on the domain edge or beside a material of k = '
                                 '0, where no heat crosses): select an object that touches another conducting one')
            facets, pairs, inside = layer['facets'][keep], pairs[keep], layer['inside'][keep]
            if claimed[facets].any():
                raise ValueError(f"heat '{self.name}': two contact layers share {int(claimed[facets].sum())} mesh "
                                 'facet(s) (e.g. the common boundary of two selected objects): one layer per boundary')
            claimed[facets] = True
            layer['facets'], layer['inside'] = facets, inside
            layer['outside'] = np.where(pairs[:, 0] == inside, pairs[:, 1], pairs[:, 0])
            if layer['law'] is not None:
                layer['facet_h'] = layer['law'](self._facet_element_temperature(layer, layer['law']))   # no copies yet
            layer['handle'] = system.add_interface_layer(facets, layer['h'], elements=elements)
        split = system.interface_split
        if self._phase is not None and split is not None:   # a copy carries its original node's transition
            for key in ('centre', 'width'):
                original = self._phase[key][:split.n_entities]
                self._phase[key] = np.concatenate([original, original[split.origin]])

    def _facet_elements(self) -> np.ndarray:
        """(n_facets, 2) elements beside each mesh facet (-1: outer boundary)."""
        raise NotImplementedError

    def _contact_trace_map(self):
        """The Lagrange map the contact traces are read on (identity marks a new assembly map)."""
        raise NotImplementedError

    def _contact_traces(self, trace_map, layer) -> tuple:
        """(inner, outer (k, n) full-numbering dofs of the facet traces of the in / out elements, unit, weighted (k, n)
        float64 int phi_i dS without / with h; (r, z): x r, per radian)."""
        raise NotImplementedError

    # --- internals ------------------------------------------------------------
    def _source(self):
        """Host float64 Q_ext + Q per element."""
        return np.asarray(to_host(self.Q_ext), dtype=np.float64) + np.asarray(to_host(self.Q), dtype=np.float64)

    def _assemble(self, time_step):
        materials = self.domain.materials
        tensor = self._coefficient_tensor(materials)
        capacity = lumped = None
        if math.isfinite(time_step):
            capacity = (np.asarray(to_host(materials.rho), dtype=np.float64)
                        * np.asarray(to_host(materials.cp), dtype=np.float64) / time_step)
            if self._phase is not None:   # per-node enthalpy: the phase elements' capacity lumped, + latent part
                lumped = self._phase['elements']
        self.system.assemble(tensor, capacity, lumped=lumped,
                             nodal_capacity=self._phase_capacity if lumped is not None else None)
        self._tensor = tensor
        self._assembled_time_step = time_step
        self._capacity_stale = False

    def _solve_phase_change(self, time_step) -> None:
        """One implicit-Euler step with latent heat on the per-node enthalpy E_i(T) = C_i T + L_i alpha_i(T) (C_i, L_i:
        row sums of rho cp and rho L over the node's phase elements, whose capacity is lumped), HeatPhysics.
        _solve_phase_change on the nodes: iteration k assembles the latent slope L_i alpha'_i(T_k) / dt on the
        diagonal and solves from the step start u^n with the drive L_i (alpha'_k (T_k - T_n) - (alpha_k - alpha_n)) /
        dt, then steps along the Newton direction (E of the free phase nodes, u of the other free dofs) with
        backtracking on |F| (F = the reduced residual + L_i (alpha(T) - alpha_k - alpha'_k (T - T_k)) / dt), each
        phase node at the T whose E equals the stepped energy (invert_phase_enthalpy). Stops when a full step moves no
        phase node by more than PHASE_TOLERANCE dT (else a run warning, the last iterate kept). Every iteration
        re-assembles and refactorises (the diagonal changes; the kept terms and slot maps make that a value scatter)."""
        system = self.system
        if system.operator_dirty or time_step != self._assembled_time_step or self._capacity_stale:
            self._assemble(time_step)   # the free set of this step
        phase = self._phase
        materials = self.domain.materials
        density = np.asarray(to_host(materials.rho), dtype=np.float64)
        heat = np.asarray(to_host(materials.cp), dtype=np.float64)
        elements = phase['elements']
        if not bool(np.all((density[elements] > 0.0) & (heat[elements] > 0.0))):
            raise ValueError(f"heat '{self.name}': phase change needs rho > 0 and cp > 0 in every phase-change element "
                             'of a transient step: set them on the selected materials')
        # J/K and J per node (planar 2D: per m of depth; (r, z): per radian, like every assembled term)
        capacity_full = system.storage_masses(density * heat, elements)
        latent_full = system.storage_masses(density * phase['latent'], elements)
        free = system.free_ids()
        positions = np.flatnonzero(capacity_full[free] > 0.0)   # the free phase nodes, in the reduced order
        source = self._source()
        peltier = self._thermoelectric_load()   # at the step start (lagged), on the free set of this step
        if not positions.size:   # every phase node held: a plain step on the lumped capacity
            if self._phase_capacity is not None:
                self._phase_capacity = None
                self._assemble(time_step)
            system.solve(source, extra_load=peltier)
            return
        nodes = free[positions]
        heat_capacity, latent = capacity_full[nodes], latent_full[nodes]
        centre, width = phase['centre'][nodes], phase['width'][nodes]
        values = system.values
        start = values[free].copy()   # u^n of the free dofs: the capacity terms of every iteration read it
        iterate = start.copy()        # the Newton iterate (phase nodes: T_k - T0)
        work = values.copy()          # full-numbering trial values of the residual (its free part)
        count = values.size
        start_temperature = start[positions] + self.T0
        start_fraction, _ = phase_fraction(start_temperature, centre, width, np)
        temperature = start_temperature
        change = math.inf
        for iteration in range(PHASE_MAX_ITERATIONS):
            fraction, slope = phase_fraction(temperature, centre, width, np)
            enthalpy = heat_capacity * (temperature - start_temperature) + latent * (fraction - start_fraction)
            enthalpy_slope = heat_capacity + latent * slope
            latent_capacity = np.zeros(count)
            latent_capacity[nodes] = latent * slope / time_step
            self._phase_capacity = latent_capacity
            drive = np.zeros(count)
            drive[nodes] = (latent * (slope * (temperature - start_temperature) - (fraction - start_fraction))
                            / time_step)
            values[free] = iterate   # an iterative solve starts from the iterate (seeded at the factorisation)
            self._assemble(time_step)
            values[free] = start
            system.solve(source, extra_load=drive if peltier is None else drive + peltier)
            direction = values[free] - iterate
            enthalpy_step = enthalpy_slope * (values[nodes] + self.T0 - temperature)   # Newton direction of E
            # |F(T_k)| = the linear residual at the iterate (E_lin = E there)
            work[free] = iterate
            start_norm = float(np.linalg.norm(system.reduced_residual(work)))
            step_scale = 1.0
            while True:
                trial = iterate + step_scale * direction
                target = enthalpy + step_scale * enthalpy_step
                recovered = invert_phase_enthalpy(target, start_temperature, start_fraction, heat_capacity, latent,
                                                  centre, width, trial[positions] + self.T0, np)
                trial[positions] = recovered - self.T0
                change = float(np.max(np.abs(recovered - temperature) / width))
                if step_scale == 1.0 and change <= PHASE_TOLERANCE:   # converged: the full step barely moves
                    break
                work[free] = trial
                residual = system.reduced_residual(work)
                recovered_fraction, _ = phase_fraction(recovered, centre, width, np)
                residual[positions] += latent * (recovered_fraction - fraction
                                                 - slope * (recovered - temperature)) / time_step
                if float(np.linalg.norm(residual)) < start_norm or step_scale <= PHASE_MIN_STEP_SCALE:
                    break
                step_scale *= 0.5
            iterate = trial
            temperature = recovered
            if iteration:
                self.phase_iterations += 1
            if step_scale == 1.0 and change <= PHASE_TOLERANCE:
                break
        else:
            self.runtime_warnings.append(phase_unconverged(self.name, self.time, change))
        system.set_free_values(iterate)

    def _publish(self):
        """Per-element state from the solution: T at the centroids; |k grad T| only marked stale (computed on read)."""
        self._values_changed()
        self._flux_stale = True
        self._flux_tensor = self._tensor   # k of this solve (a re-assembly before the read must not change it)

    def _refresh_flux(self):
        """|k grad T| element means of the last solution into _heat_flux when a solve made them stale."""
        if not self._flux_stale:
            return
        self._flux_stale = False
        if self._flux_tensor is not None:
            _, gradient = element_means(self.system.element_integrals())
            flux = np.einsum('mcd,md->mc', self._flux_tensor, gradient)
            self._heat_flux[...] = self.xp.asarray(np.linalg.norm(flux, axis=1), dtype=DTYPE)

    def _values_changed(self):
        self.T[...] = self.xp.asarray(self.T0 + self.system.centroid_values(), dtype=DTYPE)

    def _time_label(self):
        return f't = {self.time:.6g} s' if self.time_mode == 'transient' else f'solve {self.n_solves}'

    def error_indicator(self):
        """eta^2 per element (float64 (n_elements,)) of the last solve for mesh refinement (S7.7):
        fem.indicators.diffusion_indicator with the heat sources Q_ext + Q and the Peltier flux (steady residual)."""
        return diffusion_indicator(self.system, self._tensor, self._source(), carried=self._carried_heat(),
                                   convection=self._convection_vector())

    def _carried_heat(self):
        """The Peltier flux S T J of the last solve as a fem.indicators.CarriedFlux; None without one."""
        flux = self._thermoelectric_host()
        if flux is None:
            return None
        seebeck, conductivity = (np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64)
                                 for name in ('seebeck', 'sigma_dc_xx'))   # arrays of the currents that fill the slot
        return CarriedFlux(flux, seebeck, conductivity > 0.0, self.T0)

    def _convection_vector(self):
        """Host (n_elements, d) rho cp u of a flowing medium; None without one (heat_fluid gives it)."""
        return None


class FEMHeatPhysics(FEMHeatMixin, FEMDiffusionPhysicsBase):
    """Heat on a fem.domain.TriangleDomain: the rise T - T0 by Lagrange elements of `order` (2 quadratic, 1 linear),
    steady or implicit-Euler transient; T, Q, Q_ext and heat_flux_abs per element (state), T nodal (fem_field)."""

    _operator_materials = frozenset({'k_xx', 'k_yy', 'k_xy'})

    def __init__(self, domain, T0: float = 293.15, order: int = 2, time_mode: str = 'stationary',
                 time_step: float = math.inf, axisymmetric: bool = False, linear_solver=None,
                 require_anchor: bool = True):
        self._init_heat(T0, time_mode, time_step)
        self._init_fem(domain, order, linear_solver, axisymmetric, lambda: f"heat '{self.name}'", 'temperature',
                       ANCHOR_TEXT.format(boundary='boundary', held='domain'), REMEDY_TEXT,
                       require_anchors=require_anchor)
        self.prepare(domain)

    def renderer(self):
        return FEMFieldRenderer(self, 'heat', FEM_FIELD_INFOS, self._time_label)

    fem_field = FEMHeatMixin._field

    # --- outline API (the definition callbacks on triangles) -------------------
    def add_edge_temperature(self, edges, T) -> int:
        """Dirichlet T [K] on mesh edges (an object outline); handle for set_edge_condition."""
        return self.add_edge_condition(edges, BCSide('dirichlet', value=T))

    def add_edge_convection(self, edges, h, T_ext) -> None:
        """Convective loss h (T - T_ext) per unit outline length on mesh edges."""
        self.add_edge_condition(edges, BCSide('robin', h=h, external=T_ext))

    def add_edge_flux(self, edges, flux) -> int:
        """Inward heat flux [W/m^2] on mesh edges (an outline: a line source, both sides take heat); handle for
        set_edge_flux."""
        return self.add_edge_condition(edges, BCSide('neumann', value=flux))

    def set_edge_flux(self, handle, flux) -> None:
        self.set_edge_condition(handle, BCSide('neumann', value=flux))

    def add_edge_radiation(self, edges, emissivity, ambient_temperature) -> None:
        """Surface-to-ambient radiation on mesh edges (an object outline: both sides radiate where both conduct)."""
        self._add_radiation_term(edges, emissivity, ambient_temperature)

    def _face_entities(self, face):
        return self.system.face_edges(face)

    def _entity_count(self) -> int:
        return self.domain.mesh.n_edges

    def _add_entity_condition(self, edges, condition) -> int:
        return self.system.add_edge_condition(edges, condition)

    def _set_entity_condition(self, handle, condition) -> None:
        self.system.set_edge_condition(handle, condition)

    def _entity_rise(self, edges) -> np.ndarray:
        """Rise at the edge midpoints (P2: the midside dof, never split off a contact layer; P1: the mean of the end
        nodes, beside a contact layer from the conducting element's side)."""
        mesh, system = self.domain.mesh, self.system
        values, split = system.values, system.interface_split
        if system.order == 2:
            return values[mesh.n_points + edges]
        if split is None:
            return values[mesh.edges[edges]].mean(axis=1)
        from ...fem.interface_layers import facet_trace_dofs, split_side_elements
        full = system.full
        traces = facet_trace_dofs(full, edges, split_side_elements(split, mesh, edges))
        return values[full.global_ids[traces]].mean(axis=1)

    def _facet_elements(self) -> np.ndarray:
        return self.domain.mesh.edge_elements

    def _junction_dofs(self, entities) -> tuple:
        dofs = self.system.dofs
        if dofs is None or not entities.size:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        active = dofs.edge_dofs(entities)
        return active, dofs.global_ids[active]

    def _contact_trace_map(self):
        return self.system.dofs   # the active map of the last assembly, with the copies (system.values via global_ids)

    def _contact_traces(self, trace_map, layer) -> tuple:
        from ...fem.interface_layers import facet_trace_dofs, facet_trace_weights
        facets, axisymmetric = layer['facets'], self.system.axisymmetric
        inner = trace_map.global_ids[facet_trace_dofs(trace_map, facets, layer['inside'])]
        outer = trace_map.global_ids[facet_trace_dofs(trace_map, facets, layer['outside'])]
        return (inner, outer, facet_trace_weights(trace_map, facets, axisymmetric=axisymmetric),
                facet_trace_weights(trace_map, facets, layer['h'], axisymmetric=axisymmetric))

    def add_point_heat_source_node(self, node: int, line_power: float) -> None:
        """Point heat source at a mesh node: P [W/m] planar, the ring's total power [W] axisymmetric."""
        self.add_point_source_node(node, line_power)

    def _coefficient_tensor(self, materials):
        return coefficient_tensor(materials.k_xx, materials.k_yy, materials.k_xy)


def _contact_coefficient(name, h):
    """A contact layer conductance h [W/(m^2 K)]: a finite number > 0, or a callable wrapped to raise on values that
    are not real, finite and > 0 (checked where the assembly or a result evaluates it)."""
    if callable(h):
        def checked(points, facets):
            values = np.asarray(h(points, facets))
            if np.iscomplexobj(values) or not (np.isfinite(values).all() and (values > 0.0).all()):
                raise ValueError(f"heat '{name}': a contact layer conductance h evaluated to a value that is not real, "
                                 'finite and > 0 (thickness, k_film, R_c and A_K must stay > 0)')
            return values.astype(np.float64, copy=False)
        return checked
    return constant_conductance(name, h)
