"""Electric currents / electrostatics on a triangle mesh: FEMPotentialPhysics, P1 / P2
Lagrange V on the window (fem.diffusion), planar or axisymmetric (r, z); the PotentialPhysics field names, slots, held
regions (floating / charge / current drives as tied electrodes: electrodes.py), scalar outputs and electrolytes
(electrolyte_fem.py) where they apply (no driven terminals or azimuthal orders); the planar MHD motional drive
(enable_motional_emf: mhd.MotionalCurrentsFEM2D). State arrays are per element (V at the element centroid, E / J / D
element means, q_joule the element dissipation density, rho_ion the element mean); FEMPotentialMixin is the
physics shared with FEMPotentialPhysics3D: a change to steps, sources, held reactions or publishing goes there, for
both."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host, write_host_into
from ...core.constants import DTYPE
from ...core.fv_diffusion import BCSide, host_copies, write_host_copies
from ...core.monitors import probe_counts, rewind_probes
from ...core.solver_base import quasi_static_step
from ...fem.diffusion import FEMDiffusionPhysicsBase, coefficient_tensor, element_means
from ...fem.indicators import diffusion_indicator
from ...fem.interface_layers import held_region_dofs
from ...fem.mesh import one_sided
from ...fem.mesher import MERGE_TOLERANCE
from ...fem.renderer import FEMFieldRenderer
from .contact_layers import (DC_FILM_SCALAR_PREFIXES, check_dc_contact_layers, checked_coefficient,
                             contact_layer_notes, contact_layer_warnings, film_element_power,
                             film_facet_power, film_flux, film_heat_density, film_jump, film_quadratic,
                             film_trace_terms, make_contact_layer)
from .electrode_reactions import ElectrodeReactionMixin
from .electrodes import ElectrodeTies, check_drive_region, has_voltage_reference
from .electrolyte import ION_CONCENTRATION_FIELDS
from .electrolyte_fem import ElectrolyteMixin
from .hall import FLUX_DENSITY_SLOT, GalvanomagneticMaterials, check_boundaries
from .mhd import CURRENT_Z_FIELD, FORCE_FIELDS, MOTIONAL_DRIVE_SLOT, MotionalCurrentsFEM2D
from .photovoltaic import LIGHT_ARRAYS, LIGHT_INTENSITY_SLOT, PHOTOCONDUCTIVITY_ARRAY, ImpressedCurrents
from .piezoresistive import RESISTIVITY_CHANGE_SLOT, piezoresistive_tensor
from .pyroelectric import (PYROELECTRIC_ARRAYS, TEMPERATURE_RISE_SLOT, checked_polarisation, checked_rise,
                           pyroelectric_vector)
from .renderer import MHD_FIELD_INFOS, SPACE_CHARGE_FIELD_INFOS, THREE_D_FIELD_INFOS
from .shells import DCShellMixin
from .space_charge import (ELECTRODE_KIND, INTERFACE_KIND, OPEN_KIND, SPACE_CHARGE_FIELDS, Displacement,
                           SpaceChargeHost, SpaceChargeParts, facet_pairs)
from .solver import (DRIVE_VOLTAGE_PREFIX, EXTERIOR_SCALAR_NAMES, HELD_SCALAR_PREFIXES, KINDS, REMEDY_TEXT,
                     RENDERERS, SEEBECK_ARRAY, SEEBECK_SLOT, ElementMirrorPlanes, LazyState, _face_held_by,
                     electrolyte_scalars, held_face_bc)
from .terminal_matrix import fem_terminal_matrix, kind_matrix


class FEMPotentialMixin(ElementMirrorPlanes, DCShellMixin, ElectrolyteMixin, ElectrodeReactionMixin, SpaceChargeHost):
    """Potential physics over a FEMDiffusionPhysicsBase[3D] (FEMPotentialPhysics, FEMPotentialPhysics3D): kind, fields,
    steps, sources, held regions and their reactions, tied (floating / charge / current) electrodes; a subclass gives
    _axes, _operator_arrays (after _init_potential), _held_dofs(region), _electrode_dofs(region), the open-boundary
    reads _face_dofs(face), _element_nodes(), _entity_nodes(entities), _region_outline(region) and assembles
    through _assemble(tensor) (never system.assemble directly: the electrode / layer checks and placement); periodic
    conditions (add_periodic_condition) and an infinite-element layer (set_infinite_elements: ground at infinity)
    per open_boundaries.py; contact layers (add_contact_layer: fem interface layers, contact_layers.py) and their
    _film_map(); current shells (add_current_shell: fem.diffusion add_shell, shells.DCShellMixin); coefficients that
    depend on |E| (add_field_law: solved here by field_law_newton.FieldLawNewton, no coupling loop); electrolytes
    (ElectrolyteMixin); electrode reactions (ElectrodeReactionMixin); a subclass gives _operator_tensor()
    (which sets the ionic loss: _set_ionic_loss)."""

    name = 'currents'
    _probe_field = 'V'
    _axes = 'xy'   # E / flux components of the per-element fields
    _plane_tolerance = MERGE_TOLERANCE   # x the longest window side: a node this close to a window plane lies on it
    field_law_newton = None   # field_law_newton.FieldLawNewton of add_field_law, None without
    motional = None   # mhd.MotionalCurrentsFEM2D / _FEM3D of enable_motional_emf (MHD couplings), None without

    def _init_potential(self, kind) -> None:
        """kind 'currents' / 'electrostatics' and its schema (before _init_fem)."""
        if kind not in KINDS:
            raise ValueError(f'kind must be one of {list(KINDS)}, got {kind!r}')
        self.kind = kind
        self.spec = KINDS[kind]
        self.material_schema = dict(self.spec.schema)
        self.slot_names = ((self.spec.slot, SEEBECK_SLOT, RESISTIVITY_CHANGE_SLOT, FLUX_DENSITY_SLOT,
                            LIGHT_INTENSITY_SLOT)
                           if kind == 'currents' else (self.spec.slot, TEMPERATURE_RISE_SLOT))
        # Seebeck (currents): grad T of the SEEBECK_SLOT (float32, run backend: element means (d, n_elements), or
        # corner values (d + 1, d, n_elements); None until a heat_currents_seebeck transfer) and the host float64 sigma
        # S grad T of the last solve, (n_elements, d) or (n_elements, d + 1, d) (None: no Seebeck current), subtracted
        # from sigma E in J and q_joule
        self._temperature_gradient = None
        self._seebeck_flux = None
        # piezoresistivity (currents, coupling solid_currents_piezoresistive): Delta rho / rho0 of the
        # RESISTIVITY_CHANGE_SLOT, float32 (6, n_elements) run backend, None until the first transfer; folded into the
        # operator tensor at each assembly (_coupled_tensor)
        self._resistivity_change = None
        # Hall effect / anisotropic magnetoresistance (currents, hall.GalvanomagneticMaterials: features hall_effect and
        # anisotropic_magnetoresistance, FLUX_DENSITY_SLOT), None without; folded in there too
        self._galvanomagnetic = None
        # pyroelectricity (electrostatics, pyroelectric.py): host float64 dT per element of the TEMPERATURE_RISE_SLOT
        # and of the temperature_change features (None: none), and P = p dT (n_elements, d) of the last solve (None: 0),
        # added to eps E in D
        self._temperature_rise = None
        self._applied_rise = None
        self._pyroelectric_polarisation = None
        # impressed currents and light (currents, photovoltaic.py: impressed_current and light_intensity features,
        # LIGHT_INTENSITY_SLOT), None without; its J_i (n_elements, d) of the last solve (None: 0), added to sigma E
        self._impressed = None
        self._impressed_flux = None
        self.held_regions = []
        self._electrodes = ElectrodeTies(lambda: f"{self.spec.label} '{self.name}'")   # non-voltage drives
        self._source_dirty = True
        self._tensor = None   # host (n_elements, d, d) coefficient of the last assembly
        # open boundaries (open_boundaries.py): periodic conditions as (PeriodicCondition, destination, source) dof
        # pairs, their faces, the nodes inside an infinite-element layer (set_infinite_elements)
        self._periodic = []
        self.periodic_faces = frozenset()
        self._layer_nodes = np.zeros(0, dtype=np.int64)
        # BEM exterior (set_bem_exterior; fem.bem_coupling): its window faces, and (faces, coefficient [c units],
        # max boundary dofs) of the block built at assembly onto system.exterior (None: no exterior)
        self.bem_faces = frozenset()
        self._exterior_setup = None
        # its applied uniform field (set_exterior_applied_field): (field tuple [V/m], potential at the origin [V]) or
        # None; (block, applied, full-numbering load) of the last incident load; the load's sum in the last solve
        # (exterior_flux subtracts it)
        self._applied_field = None
        self._incident = None
        self._incident_total = 0.0
        # contact layers (add_contact_layer; contact_layers.py) and the elements their sides are grouped on
        self.contact_layers = []
        self._contact_solved = None
        self.current_shells = []   # add_current_shell (shells.py)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the coefficient arrays and allocate the per-element fields; assembly is deferred."""
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        xp = self.xp
        count = domain.mesh.n_elements
        vectors = [f'{kind}_{axis}' for kind in ('E', 'flux') for axis in self._axes]
        self.fields = {name: xp.zeros(count, dtype=DTYPE) for name in ('V', *vectors, 'source', 'source_ext')}
        if self.spec.with_joule:
            self.fields['q_joule'] = xp.zeros(count, dtype=DTYPE)
        if self.spec.with_ions:
            self.fields['rho_ion'] = xp.zeros(count, dtype=DTYPE)
        if self.motional is not None:
            self.motional.allocate(self)
        self._source_dirty = True

    def materials_changed(self, names) -> None:
        if set(self._operator_arrays) & set(names):
            self.system.operator_dirty = True
        if SEEBECK_ARRAY in names:   # S(T) of a stationary loop: a new Seebeck load
            self._source_dirty = True
        if self.kind == 'electrostatics' and set(PYROELECTRIC_ARRAYS) & set(names):   # a new polarisation load
            self._source_dirty = True
        if self._impressed is not None and set(LIGHT_ARRAYS) & set(names):
            self._light_changed(PHOTOCONDUCTIVITY_ARRAY in names)

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the operator or a source changed (always at the first call); probes sample after a
        re-solve and at every dt = inf call (as PotentialPhysics)."""
        system = self.system
        quasi_static_step(t, dt, system.operator_dirty or self._source_dirty or system.n_solves == 0, self._re_solve,
                          self._record_probes)

    def _re_solve(self):
        """Assembly when dirty, one solve (field laws, nonlinear electrolytes, electrode reactions: their Newton
        solve) and the published fields."""
        if self.field_law_newton is not None:
            self.field_law_newton.solve()
        elif self.electrolyte_newton is not None:
            self.electrolyte_newton.solve()
        elif self.electrode_newton is not None:
            self.electrode_newton.solve()
        else:
            if self.system.operator_dirty:
                self.rebuild_operator()
            self._linear_solve()
        self._publish()
        self._source_dirty = False

    def _linear_solve(self, law_load=None) -> None:
        """One solve on the current assembly with every drive (+ law_load, full numbering: the linearisation of the
        field laws, the nonlinear electrolytes or the electrode reactions)."""
        if self._exterior_setup is not None:   # value-only changes skip the assembly: the planes' values here
            self._exterior_planes()
        extra = self._electrodes.load(self.system, self._ring_scale()) if self._electrodes else None
        seebeck = self._seebeck_load()
        if seebeck is not None:
            extra = seebeck if extra is None else extra + seebeck
        if self.motional is not None:   # int sigma (u x B) . grad v (MHD couplings)
            motional = self.motional.load(self)
            if motional is not None:
                if seebeck is not None:   # q_joule would miss their cross term
                    raise NotImplementedError(f"{self.spec.label} '{self.name}': a motional EMF (MHD) together with "
                                              'a Seebeck current is not supported')
                extra = motional if extra is None else extra + motional
        pyroelectric = self._pyroelectric_load()
        if pyroelectric is not None:
            extra = pyroelectric if extra is None else extra + pyroelectric
        self._impressed_flux = None if self._impressed is None else self._impressed.current()
        if self._impressed_flux is not None:   # int (J_0 + b I) . grad v
            impressed = self.system.gradient_load(self._impressed_flux)
            extra = impressed if extra is None else extra + impressed
        incident = self._incident_load()
        if incident is not None:
            extra = incident if extra is None else extra + incident
        if law_load is not None:
            extra = law_load if extra is None else extra + law_load
        self.system.solve(self._source(), extra)
        self._incident_total = 0.0 if incident is None else float(incident.sum())

    def rebuild_operator(self) -> None:
        """Assemble the coefficient tensor (sigma_dc or eps0 eps_dc; with field laws the start of their Newton solve),
        eliminate the held dofs, reduce the tied electrodes, factorise."""
        self._tensor = (self._operator_tensor() if self.field_law_newton is None
                        else self.field_law_newton.start_tensor())
        if self.electrode_newton is not None:   # solid electrodes leave the conduction; facets, points, weights
            self.electrode_newton.prepare(self._tensor)
        self._assemble(self._tensor)
        self._source_dirty = True

    # --- field-dependent coefficients (field_law.py, field_law_newton.py) -------
    def add_field_law(self, law) -> None:
        """Solve the coefficient (sigma_dc / eps_dc) of law.elements from the law c(|E|) (field_law.FieldLaw) inside
        this physics; its elements disjoint from the other laws'. Not with a motional EMF, Seebeck current,
        piezoresistive change or infinite elements (raises at the next solve), nor a terminal matrix, a nonlinear
        electrolyte or an electrode reaction."""
        if self.electrolyte_newton is not None:
            raise NotImplementedError(f"{self.spec.label} '{self.name}': a material whose coefficient depends on the "
                                      'field beside a nonlinear electrolyte is not supported (two nested nonlinear '
                                      'solves)')
        if self.electrode_newton is not None:
            raise NotImplementedError(f"{self.spec.label} '{self.name}': a material whose coefficient depends on the "
                                      'field beside an electrode reaction is not supported (two nested nonlinear '
                                      'solves)')
        if self.field_law_newton is None:
            from .field_law_newton import FieldLawNewton
            self.field_law_newton = FieldLawNewton(self)
        self.field_law_newton.add(law)
        self._source_dirty = True

    def field_law_arrays(self, property_name) -> tuple:
        """The material arrays a field law of property_name must set (one per axis of the run)."""
        return tuple(name for name in self._operator_arrays if not name.endswith('_xy'))

    @property
    def field_law_window(self):
        """(n_elements,) bool host: where a field law may sit."""
        return self.system.window_elements

    def field_law_inputs_changed(self) -> None:
        """The other quantities a field law reads were re-set (FieldLaw.set_inputs): solve again at the next step."""
        self._source_dirty = True

    @property
    def _newton(self):
        """The nonlinear solve of this physics (field laws, nonlinear electrolytes or electrode reactions, never two),
        None without."""
        return next((newton for newton in (self.field_law_newton, self.electrolyte_newton, self.electrode_newton)
                     if newton is not None), None)

    @property
    def last_converged(self) -> bool:
        newton = self._newton
        return super().last_converged and (newton is None or newton.last_converged)

    @property
    def last_warning(self):
        newton = self._newton
        if newton is not None and not newton.last_converged:
            return newton.last_warning
        return super().last_warning

    @property
    def n_unconverged(self) -> int:
        newton = self._newton
        return super().n_unconverged + (0 if newton is None else newton.n_unconverged)

    def work_counters(self) -> dict:
        """The counters of the Newton solve (_newton; {} without): the linear role reports its own."""
        return {} if self._newton is None else self._newton.work_counters()

    def _linear_operator_only(self, what) -> None:
        if self.field_law_newton is not None:
            names = ', '.join(law.name for law in self.field_law_newton.laws.laws)
            raise ValueError(f"{self.spec.label} '{self.name}': a {what} needs materials that do not depend on the "
                             f'field ({names} does): flux and voltage are not proportional')
        if self.electrode_newton is not None:
            names = ', '.join(reaction.name for reaction in self.electrode_newton.reactions)
            raise ValueError(f"{self.spec.label} '{self.name}': a {what} needs electrodes without a reaction ({names} "
                             'has one): current and voltage are not proportional')

    def solve_coupled_source(self, time: float) -> None:
        self.step(float(time), math.inf)

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next run re-solves when an input changed."""
        for probe, *_ in self.probes:
            probe.clear()

    def dt_limit(self) -> float:
        return math.inf

    # --- steps taken back (PhysicsSolver.repeat_refusal): the solution follows from the inputs alone ---
    def repeat_refusal(self) -> str:
        return ''

    def step_state(self):
        return probe_counts(self.probes)

    def restore_step(self, state) -> None:
        rewind_probes(self.probes, state)

    def inject_source(self, name: str, array) -> None:
        if name == MOTIONAL_DRIVE_SLOT and self.motional is not None:
            self.motional.inject(array)
            self._source_dirty = True
            return
        if name == SEEBECK_SLOT and SEEBECK_SLOT in self.slot_names:
            self._inject_temperature_gradient(array)
            return
        if name == RESISTIVITY_CHANGE_SLOT and RESISTIVITY_CHANGE_SLOT in self.slot_names:
            self._inject_resistivity_change(array)
            return
        if name == FLUX_DENSITY_SLOT and FLUX_DENSITY_SLOT in self.slot_names:
            self.galvanomagnetic().inject_flux_density(array)
            self.system.operator_dirty = True
            return
        if name == TEMPERATURE_RISE_SLOT and TEMPERATURE_RISE_SLOT in self.slot_names:
            self._temperature_rise = checked_rise(array, self.domain.mesh.n_elements,
                                                  f"{self.spec.label} '{self.name}'")
            self._source_dirty = True
            return
        if name == LIGHT_INTENSITY_SLOT and LIGHT_INTENSITY_SLOT in self.slot_names:
            if self.impressed_currents().inject(array):
                self._light_changed(PHOTOCONDUCTIVITY_ARRAY in self.domain.materials.property_names())
            return
        if name != self.spec.slot:
            raise ValueError(f"{self.spec.label} '{self.name}' accepts sources {', '.join(self.slot_names)}; got "
                             f"'{name}'")
        self.xp.copyto(self.fields['source'], self.xp.asarray(array, dtype=DTYPE))
        self._source_dirty = True

    # --- piezoresistivity (solid_currents_piezoresistive) ----------------------
    def _inject_resistivity_change(self, array) -> None:
        """RESISTIVITY_CHANGE_SLOT: Delta rho / rho0 per element, (6, n_elements) Voigt xx, yy, zz, yz, xz, xy on this
        mesh; kept in a float32 buffer, re-assembled (and re-factorised) at the next step."""
        xp = self.xp
        shape = (6, self.domain.mesh.n_elements)
        if tuple(array.shape) != shape:
            raise ValueError(f"{self.spec.label} '{self.name}': source '{RESISTIVITY_CHANGE_SLOT}' of shape "
                             f'{tuple(array.shape)}, expected {shape} (Voigt Delta per element, same mesh)')
        if self._resistivity_change is None:
            self._resistivity_change = xp.zeros(shape, dtype=DTYPE)
        xp.copyto(self._resistivity_change, xp.asarray(array, dtype=DTYPE), casting='same_kind')
        self.system.operator_dirty = True

    def _coupled_tensor(self, tensor):
        """The assembly tensor with the photoconductivity, the piezoresistive change, the Hall effect and the
        anisotropic magnetoresistance folded in (piezoresistive.piezoresistive_tensor,
        hall.GalvanomagneticMaterials.tensor; the base tensor itself
        without any); an unsymmetric one switches the system to general factors."""
        change = None if self._resistivity_change is None else to_host(self._resistivity_change)
        label = f"{self.spec.label} '{self.name}'"
        photo = None
        if self._impressed is not None:
            photo = self._impressed.photoconductivity(self._impressed.photo_levels())
        if photo is not None:   # sigma_dc + s I, the same carriers' mobility tensor
            if self.motional is not None:
                raise NotImplementedError(f'{label}: a photoconductivity beside a motional EMF (MHD) is not supported')
            if self.field_law_newton is not None and photo[self.field_law_newton.laws.elements].any():
                raise NotImplementedError(f'{label}: light raises the conductivity of a material whose conductivity '
                                          'depends on the field, which is not solved for')
            tensor = tensor + photo[:, None, None] * np.eye(tensor.shape[1])
        if self._galvanomagnetic is None:
            return tensor if change is None else piezoresistive_tensor(tensor, change, label)
        elements = self._galvanomagnetic.elements
        if self.motional is not None:   # its load, J_z and loss take one isotropic conductivity
            raise NotImplementedError(f'{label}: a motional EMF (MHD) beside the Hall effect or an anisotropic '
                                      'magnetoresistance is not supported')
        if self.infinite is not None and (self.infinite.layer | self.infinite.outside)[elements].any():
            raise NotImplementedError(f'{label}: the Hall effect / anisotropic magnetoresistance inside the '
                                      'infinite-element layer is not mapped (keep it in the modelled region)')
        tensor, unsymmetric = self._galvanomagnetic.tensor(tensor, change)
        check_boundaries(tensor, elements, self.mirror_faces,
                         [(condition.name, condition.symmetry) for condition, _, _ in self._periodic
                          if condition.symmetry.kind == 'rotation'], label)
        self.system.set_unsymmetric(unsymmetric)
        return tensor

    # --- Hall effect, anisotropic magnetoresistance (hall.py) -------------------
    def galvanomagnetic(self) -> GalvanomagneticMaterials:
        """The regions of the Hall effect and the anisotropic magnetoresistance, made at the first call; a caller that
        changes them sets operator_dirty (galvanomagnetic_changed). Electric currents only."""
        if self.kind != 'currents':
            raise ValueError(f"{self.spec.label} '{self.name}': the Hall effect and magnetoresistance need electric "
                             'currents')
        if self._galvanomagnetic is None:
            axisymmetric = bool(self.axisymmetric)
            self._galvanomagnetic = GalvanomagneticMaterials(
                self.domain.mesh.n_elements, len(self._axes) == 2 and not axisymmetric, axisymmetric,
                lambda: f"{self.spec.label} '{self.name}'")
        return self._galvanomagnetic

    def galvanomagnetic_changed(self) -> None:
        """Re-assemble (and re-factorise) at the next step: a region of galvanomagnetic() was added or re-set."""
        self.system.operator_dirty = True

    # --- Seebeck current (heat_currents_seebeck) ------------------------------
    def _inject_temperature_gradient(self, array) -> None:
        """SEEBECK_SLOT: grad T [K/m] on this mesh, element means (d, n_elements) (d = len(_axes)) or its values at the
        element corners (d + 1, d, n_elements); kept in a float32 buffer, re-solved at the next step."""
        xp = self.xp
        shape = (len(self._axes), self.domain.mesh.n_elements)
        if tuple(array.shape) not in (shape, (shape[0] + 1, *shape)):
            raise ValueError(f"{self.spec.label} '{self.name}': source '{SEEBECK_SLOT}' of shape {tuple(array.shape)}, "
                             f'expected {shape} (grad T per axis and element, same mesh) or {(shape[0] + 1, *shape)} '
                             '(per element corner)')
        if self._temperature_gradient is None or self._temperature_gradient.shape != array.shape:
            self._temperature_gradient = xp.zeros(tuple(array.shape), dtype=DTYPE)
        xp.copyto(self._temperature_gradient, xp.asarray(array, dtype=DTYPE), casting='same_kind')
        self._source_dirty = True

    def _seebeck_load(self):
        """Full-numbering load -int sigma S grad T . grad v of the Seebeck current (sets _seebeck_flux = sigma S grad
        T, host float64, per element or per corner as the slot); None without a temperature gradient or a seebeck
        array, or when S grad T is 0 everywhere. ValueError on non-finite values; NotImplementedError when it reaches
        an infinite-element layer."""
        self._seebeck_flux = None
        materials = self.domain.materials
        if self._temperature_gradient is None or SEEBECK_ARRAY not in materials.property_names():
            return None
        seebeck = np.asarray(to_host(getattr(materials, SEEBECK_ARRAY)), dtype=np.float64).reshape(-1)
        gradient = np.moveaxis(np.asarray(to_host(self._temperature_gradient), dtype=np.float64), -1, 0)
        drive = seebeck.reshape(-1, *(1,) * (gradient.ndim - 1)) * gradient   # (n, d) or (n, d + 1, d)
        if not np.isfinite(drive).all():
            raise ValueError(f"{self.spec.label} '{self.name}': the Seebeck drive S grad T is not finite (a diverging "
                             'thermoelectric loop or a non-finite seebeck / temperature)')
        if not drive.any():
            return None
        flux = np.einsum('mcd,m...d->m...c', self._tensor, drive)
        if self.infinite is not None and flux[self.infinite.layer | self.infinite.outside].any():
            raise NotImplementedError(f"{self.spec.label} '{self.name}': a Seebeck current inside the infinite-element "
                                      'layer is not mapped (keep thermoelectric materials in the modelled region)')
        self._seebeck_flux = flux
        return -self.system.gradient_load(flux)

    def seebeck_heat_flux(self, out=None, corners=False):
        """S J [W/(m^2 K)] of the last solve (J = sigma (E - S grad T), the Peltier heat flux over T), float32 on the
        run backend: element means (d, n_elements), or with corners the values at the element corners (d + 1, d,
        n_elements); written into `out` when given; 0 without a seebeck array."""
        xp = self.xp
        shape = (len(self._axes), self.domain.mesh.n_elements)
        shape = (shape[0] + 1, *shape) if corners else shape
        if out is None:
            out = xp.zeros(shape, dtype=DTYPE)
        materials = self.domain.materials
        if SEEBECK_ARRAY not in materials.property_names():
            out[...] = 0.0
            return out
        if corners:
            seebeck = np.asarray(to_host(getattr(materials, SEEBECK_ARRAY)), dtype=np.float64).reshape(-1)
            out[...] = xp.asarray(np.moveaxis(seebeck[:, None, None] * self._corner_flux(), 0, -1), dtype=DTYPE)
            return out
        seebeck = xp.asarray(getattr(materials, SEEBECK_ARRAY))
        for axis_index, axis in enumerate(self._axes):
            xp.multiply(seebeck, self.fields[f'flux_{axis}'], out=out[axis_index])
        return out

    def _corner_flux(self) -> np.ndarray:
        """Host (n_elements, d + 1, d) J of the last solve at the element corners, 0 as the published flux where an
        infinite-element layer has no physical field."""
        flux = -np.einsum('mcd,mkd->mkc', self._tensor, self.system.corner_gradients())
        for part, sign in ((self._seebeck_flux, -1.0), (None if self.motional is None else self.motional.flux, 1.0),
                           (self._impressed_flux, 1.0)):
            if part is not None:
                flux += sign * (part if part.ndim == 3 else part[:, None])
        if self.infinite is not None:
            flux[self.infinite.layer | self.infinite.outside] = 0.0
        return flux

    # --- pyroelectricity (pyroelectric.py) -------------------------------------
    def add_temperature_change(self, mask, delta_T) -> None:
        """Add dT = T - T_ref [K] (number or per-element array) on the masked elements: P = p dT of electrostatics
        (added to a transferred temperature_rise)."""
        if self.kind != 'electrostatics':
            raise ValueError(f"{self.spec.label} '{self.name}': a temperature change (pyroelectric polarisation) needs "
                             'electrostatics')
        rise = np.zeros(self.domain.mesh.n_elements, dtype=np.float64)
        inside = self.element_mask(mask)
        values = np.asarray(to_host(delta_T), dtype=np.float64)
        rise[inside] = values if values.ndim == 0 else values.reshape(-1)[inside]
        rise = checked_rise(rise, rise.size, f"{self.spec.label} '{self.name}'")
        self._applied_rise = rise if self._applied_rise is None else self._applied_rise + rise
        self._source_dirty = True

    def _pyroelectric_load(self):
        """Full-numbering load +int P . grad v of the pyroelectric polarisation P = p dT (sets
        _pyroelectric_polarisation); None without a temperature change or a pyroelectric array, or where P is 0
        everywhere (checked_polarisation: raises on non-finite values and inside an infinite-element layer)."""
        self._pyroelectric_polarisation = None
        rises = [rise for rise in (self._temperature_rise, self._applied_rise) if rise is not None]
        if not rises:
            return None
        label = f"{self.spec.label} '{self.name}'"
        vector = pyroelectric_vector(self.domain.materials, len(self._axes), label, self.system.window_elements)
        if vector is None:
            return None
        unmapped = None if self.infinite is None else self.infinite.layer | self.infinite.outside
        polarisation = checked_polarisation(vector, sum(rises), label, unmapped)
        if polarisation is None:
            return None
        self._pyroelectric_polarisation = polarisation
        return self.system.gradient_load(polarisation)

    # --- impressed currents and light (photovoltaic.py) -------------------------
    def impressed_currents(self) -> ImpressedCurrents:
        """The impressed currents and lights, made at the first call; electric currents only."""
        if self.kind != 'currents':
            raise ValueError(f"{self.spec.label} '{self.name}': impressed currents and light need electric currents")
        if self._impressed is None:
            materials = self.domain.materials

            def material(name):
                if name not in materials.property_names():
                    return None
                return np.asarray(to_host(getattr(materials, name)), dtype=np.float64).reshape(-1)
            self._impressed = ImpressedCurrents(
                self.domain.mesh.n_elements, len(self._axes), lambda: f"{self.spec.label} '{self.name}'", material,
                lambda: None if self.infinite is None else self.infinite.layer | self.infinite.outside,
                self.system.window_elements)
        return self._impressed

    def add_impressed_current(self, name, mask, components) -> None:
        """Impressed current density J_0 [A/m^2] (number or per-element array per model axis) in the masked elements:
        J = sigma E + J_0 (float64 host load int J_0 . grad v); q_joule stays sigma E^2."""
        self.impressed_currents().add_current(name, self.element_mask(mask), components)
        self._source_dirty = True

    def add_light(self, name, mask, intensity) -> None:
        """Light of intensity I [W/m^2] (number or per-element array) in the masked elements, beside a transferred
        light_intensity: the photovoltaic current b I and the conductivity s I."""
        self.impressed_currents().add_light(name, self.element_mask(mask), intensity)
        self._light_changed(True)

    def _light_changed(self, conductivity) -> None:
        self._impressed.changed()
        self._source_dirty = True
        if conductivity:
            self.system.operator_dirty = True

    # --- potential API (the definition callbacks) -----------------------------
    @property
    def state_revision(self) -> int:
        return self.system.n_solves

    def add_fixed_potential(self, mask, V, waveform=None, inside=None) -> int:
        """Hold V [V] (a number) on every dof of the masked elements (a terminal); no waveforms on element meshes.
        Returns the hold index for set_held_voltage."""
        if waveform is not None:
            raise ValueError(f"{self.spec.label} '{self.name}': driven terminals (waveform) need a 2D tensor mesh")
        return self.add_fixed_value(mask, V)

    def set_held_voltage(self, region, voltage, hold=None, outline=None) -> None:
        """New voltage [V] of a voltage / terminal region (a reused sweep build): its outer faces still holding its BC,
        its outline / interface condition (outline: the add_edge_potential / add_surface_potential handle) and its
        held elements (hold: add_fixed_potential's index) take it; values only, the factor is kept."""
        if region.drive != 'voltage':
            raise ValueError(f"region '{region.name}' (drive {region.drive}) has no voltage to set (set_drive_target)")
        voltage = float(voltage)
        for face in region.faces:
            if _face_held_by(self.bcs[face], region):
                self.set_face_value(face, held_face_bc(voltage, region.stern_capacitance))
        if outline is not None:
            self._set_outline_potential(outline, voltage)
        if hold is not None:
            self.set_fixed_value(hold, voltage)
        region.voltage = voltage

    def add_source(self, mask, density) -> None:
        """Add a volumetric source density (number or per-element array) to source_ext on the masked elements."""
        self._add_masked(self.fields['source_ext'], mask, density)
        self._source_dirty = True

    def add_held_region(self, region):
        """Keep a voltage / terminal region for scalars(); returns it. Non-voltage drives go through add_drive_region."""
        if region.drive != 'voltage':
            raise ValueError(f"held region '{region.name}' (drive {region.drive}): use add_drive_region")
        self.held_regions.append(region)
        return region

    def add_drive_region(self, region, mask=None, inside=None):
        """Keep and tie a floating / charge / current-driven region (region.drive of HELD_DRIVES[kind]; voltage
        unused): its outer faces region.faces (set insulated: the electrode takes their flux), outline edges /
        interface faces and held elements (region.elements, or the element `mask`, which sets them; `inside` is moot
        on element meshes) become one equipotential electrode: every dof tied to one unknown (electrodes.py), its
        target (floating: 0; unfolded total, flux_unit) a load on it. One solve per change, exact: no unit solves, a
        target change keeps the factor. Needs a voltage reference (_before_assembly); a dof shared with another
        electrode raises here, one shared with a held condition or on an antiperiodic cut at assembly. Returns
        region."""
        label = f"{self.spec.label} '{self.name}'"
        check_drive_region(region, self.kind, label)
        if any(kept is region for kept in self.held_regions):
            raise ValueError(f"{label}: region '{region.name}' was already added")
        if mask is not None:
            if region.elements is not None:
                raise ValueError(f"{label}: region '{region.name}': pass its elements as region.elements or as mask, "
                                 'not both')
            region.elements = self.element_mask(mask).copy()
        insulated = BCSide('neumann')
        for face in region.faces:
            self.set_face_bc(face, insulated)
        conditions = {face: self.system.face_conditions[face][0] for face in region.faces}
        dofs, surface = self._electrode_dofs(region)
        if not dofs.size:
            raise ValueError(f"{label}: region '{region.name}' holds no face, outline or element dof")
        self._electrodes.add(self.system, region, dofs, surface, conditions)
        self.held_regions.append(region)
        self._source_dirty = True
        return region

    def set_drive_target(self, region, target) -> None:
        """New target [flux_unit, unfolded total] of a charge / current-driven region (a reused sweep build): a new load
        at the next solve, the factor is kept."""
        if region.drive not in ('charge', 'current'):
            raise ValueError(f"region '{region.name}' (drive {region.drive}) has no target to set")
        target = float(target)
        if not math.isfinite(target):
            raise ValueError(f"region '{region.name}': target must be finite, got {target!r}")
        self._electrodes.entry(region)   # raises for a region that was not added
        region.target = target
        self._source_dirty = True

    @property
    def drive_regions(self) -> tuple:
        """Held regions with a non-voltage drive (floating / charge / current), in add order: one electrode each."""
        return tuple(region for region in self.held_regions if region.drive != 'voltage')

    def voltage(self, region) -> float:
        """Potential [V] of a held region: a non-voltage drive its solved potential of the last solve, a voltage region
        its voltage."""
        if region.drive == 'voltage':
            return float(region.voltage)
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the voltage of '{region.name}' needs a solve first")
        return self.reference_value + self._electrodes.potential(self.system, region)

    def terminal_matrix(self) -> tuple:
        """(names, Maxwell matrix [flux_unit / V]) of every held region at the operator of the last solve:
        terminal_matrix.fem_terminal_matrix (difference columns on the kept factor, the last solve restored);
        ValueError with field laws."""
        self._linear_operator_only('terminal matrix')
        return fem_terminal_matrix(self)

    def capacitance_matrix(self) -> tuple:
        """terminal_matrix of electrostatics [F/m; (r, z) and 3D F]; ValueError for electric currents."""
        return kind_matrix(self, 'electrostatics')

    def conductance_matrix(self) -> tuple:
        """terminal_matrix of electric currents [S/m; (r, z) and 3D S]; ValueError for electrostatics."""
        return kind_matrix(self, 'currents')

    def electrode_field(self, electrode):
        """electrode_field.ElectrodeField of the voltage / terminal region named `electrode` on this mesh as it moves:
        the solids' electrostatic_transducer feature reads it."""
        from .electrode_field import ElectrodeField
        return ElectrodeField(self, electrode)

    # --- open boundaries (open_boundaries.py) --------------------------------
    def set_face_bc(self, face, bc, keep_sequence=False) -> None:
        """FEMDiffusionPhysicsBase[3D].set_face_bc; a face of a periodic condition or of the BEM exterior takes no
        other condition."""
        if face in self.periodic_faces:
            raise ValueError(f"{self.spec.label} '{self.name}': {face} is a face of a periodic condition; no other "
                             'face condition applies there')
        if face in self.bem_faces:
            raise ValueError(f"{self.spec.label} '{self.name}': {face} is a face of the BEM exterior (open space "
                             'beyond it); no other face condition applies there')
        super().set_face_bc(face, bc, keep_sequence=keep_sequence)

    def add_periodic_condition(self, condition) -> None:
        """Periodic / sector condition (model.definition_periodic.PeriodicCondition): every V dof on the source face's
        window edge / faces ties to the dof at its image on the destination face, V_dst = sign V_src
        (system.add_periodic_pairs; open_boundaries.periodic_face_pairs, unmatched points raise). The faces keep
        insulation (no other face condition: set_face_bc raises); results stay those of the drawn window. At create
        (apply_periodic_conditions), before the features; axisymmetric: a translation along z only; beside an
        infinite-element layer its stretch must repeat across the cut (check_stretch_periodic)."""
        from .open_boundaries import check_stretch_periodic, periodic_face_pairs
        label = f"{self.spec.label} '{self.name}'"
        faces = tuple(condition.faces)
        if self._exterior_setup is not None:
            raise ValueError(f'{label}: periodic condition {condition.name!r} beside a BEM exterior: the exterior '
                             'boundary images its other window faces as infinite planes; a periodic structure has no '
                             'such exterior')
        if self.axisymmetric and (condition.symmetry.kind == 'rotation' or {'x_lo', 'x_hi'} & set(faces)):
            raise ValueError(f'{label}: an axisymmetric model takes a periodic condition only as a translation along '
                             f'z (y_lo -> y_hi); {condition.name!r} is a {condition.symmetry.kind} on '
                             f"{', '.join(faces)}")
        if getattr(self.system.full, 'electrode_sides', None) is not None:
            raise RuntimeError(f'{label}: periodic condition {condition.name!r}: periodic conditions are added before '
                               'the contact layers on electrodes (they renumber the face dofs)')
        set_faces = [face for face in faces if face in self.bcs
                     and not (self.bcs[face].kind == 'neumann' and not (self.bcs[face].value or 0.0))]
        if set_faces:
            raise ValueError(f"{label}: periodic condition {condition.name!r} sits on {', '.join(set_faces)}, which "
                             'already carries a face condition')
        points = self.system.full.dof_points()
        window = tuple(float(value) for value in self.domain.mesh.window)
        destination, source = periodic_face_pairs(condition, points, self._face_dofs, window, label)
        check_stretch_periodic(self.infinite, points, [(condition, destination, source)], window, label)
        self.system.add_periodic_pairs(destination, source, condition.sign)
        self._periodic.append((condition, destination, source))
        self.periodic_faces = self.periodic_faces | frozenset(faces)
        self._source_dirty = True

    def set_infinite_elements(self, mask, kind: str, center, axis: str = 'z', pole_distance: float = 0.0):
        """Refused beside a BEM exterior (set_bem_exterior); FEMDiffusionPhysicsCommon.set_infinite_elements (ground
        at infinity: the outer surface and the elements beyond it held at 0 V, a voltage reference), then the layer's
        inside nodes for check_layer_contents (at every assembly: no held region, electrode or outline condition
        there) and the stretch against the periodic conditions (check_stretch_periodic); returns the map."""
        from .open_boundaries import check_stretch_periodic, layer_only
        if self._exterior_setup is not None:
            raise ValueError(f"{self.spec.label} '{self.name}': a BEM exterior and infinite elements are two open "
                             'boundaries; keep one')
        mapping = super().set_infinite_elements(mask, kind, center, axis=axis, pole_distance=pole_distance)
        window = tuple(float(value) for value in self.domain.mesh.window)
        check_stretch_periodic(mapping, self.system.full.dof_points(), self._periodic, window,
                               f"{self.spec.label} '{self.name}'")
        self._layer_nodes = layer_only(self._element_nodes(), mapping.layer, mapping.inner)
        self.system.operator_dirty = True
        return mapping

    # --- BEM exterior (fem.bem_coupling; definition_bem_exterior.py) ----------
    def set_bem_exterior(self, faces, coefficient, max_boundary_dofs=None) -> None:
        """Exact open space beyond the outer faces `faces` (window faces): a homogeneous exterior of `coefficient`
        (sigma [S/m] / eps_r, x spec.coefficient_scale) joins the operator as the dense symmetric Steklov block of
        fem.bem_coupling on their trace dofs, built at the next assembly (refused above max_boundary_dofs trace dofs,
        None: bem_coupling.MAX_BOUNDARY_DOFS, or the free host memory) and rebuilt when a plane changes kind. The other
        window faces are infinite planes by images, one per axis at most: insulating / mirror (Neumann 0) or grounded
        (0 V; a voltage region holding one counts its window part in held fluxes, the terminal matrix balances it).
        The faces keep insulation in the FEM (the block carries their flux) and take no other condition (set_face_bc
        raises). 3D and axisymmetric (r, z): ground at infinity (a voltage reference); planar 2D: zero net flux into
        the exterior, a free potential at infinity (no reference unless a plane is grounded). Axisymmetric: ring
        panels (fem.bem_coupling header), x_lo on the axis is no face (refused here, and not imaged), planes z = const
        only. Not beside infinite elements or periodic conditions, on a moving mesh; once per physics, before the first
        assembly."""
        from ...fem.bem_coupling import MAX_BOUNDARY_DOFS, checked_coefficient
        label = f"{self.spec.label} '{self.name}'"
        faces = tuple(faces)
        axis = self._exterior_axis_face()
        if axis is not None and axis in faces:
            raise ValueError(f'{label}: {axis} is the axis r = 0 of the axisymmetric model, no exterior face (the '
                             'faces z = const close the exterior boundary there)')
        if self._exterior_setup is not None:
            raise ValueError(f'{label}: one BEM exterior per physics (select all of its faces in one feature)')
        if self.infinite is not None:
            raise ValueError(f'{label}: a BEM exterior and infinite elements are two open boundaries; keep one')
        if self.periodic_faces:
            raise ValueError(f'{label}: a BEM exterior beside periodic conditions (faces '
                             f'{", ".join(sorted(self.periodic_faces))}): the exterior images the other window '
                             'faces as infinite planes; a periodic structure has no such exterior')
        requested = set(faces)
        unknown = sorted(requested - set(self._faces))
        faces = tuple(face for face in self._faces if face in requested)
        if unknown or not faces:
            raise ValueError(f'{label}: the BEM exterior needs window faces of {self._faces}, got '
                             f"{', '.join(unknown) or 'none'}")
        set_faces = [face for face in faces if not (self.bcs[face].kind == 'neumann' and not (self.bcs[face].value
                                                                                               or 0.0))]
        if set_faces:
            raise ValueError(f"{label}: the BEM exterior faces {', '.join(set_faces)} already carry a face condition "
                             '(open space lies beyond them)')
        held = [region.name for region in self.held_regions if set(region.faces) & set(faces)]
        if held:
            raise ValueError(f"{label}: held regions {', '.join(held)} hold faces of the BEM exterior")
        limit = MAX_BOUNDARY_DOFS if max_boundary_dofs is None else int(max_boundary_dofs)
        if limit < 1:
            raise ValueError(f'{label}: max_boundary_dofs must be >= 1, got {max_boundary_dofs!r}')
        coefficient = checked_coefficient(coefficient) * self.spec.coefficient_scale
        self._exterior_setup = (faces, coefficient, limit)
        self.bem_faces = frozenset(faces)
        self.system.operator_dirty = True

    def set_exterior_coefficient(self, coefficient) -> None:
        """New exterior sigma / eps_r of set_bem_exterior (a reused sweep build): the unit block is kept, the operator
        re-assembled and factorised."""
        from ...fem.bem_coupling import checked_coefficient
        if self._exterior_setup is None:
            raise ValueError(f"{self.spec.label} '{self.name}': no BEM exterior (set_bem_exterior)")
        faces, _, limit = self._exterior_setup
        self._exterior_setup = (faces, checked_coefficient(coefficient) * self.spec.coefficient_scale, limit)
        self.system.operator_dirty = True

    def set_exterior_applied_field(self, field, potential=0.0) -> None:
        """Uniform applied field of the BEM exterior (set_bem_exterior first): field E0 [V/m], one component per mesh
        axis, potential [V] its potential at the coordinate origin; far away V -> potential - E0 . x (x the mesh
        coordinates [m]) and the exterior carries the scattered rest (fem.bem_coupling header; the load
        FEMDiffusionSystemCommon.exterior_incident_load: no re-assembly, also a reused sweep build's setter). All zero:
        none. The window faces outside the exterior must fit it (bem_coupling.incident_plane_problems, checked at the
        next solve): an insulating plane parallel to E0, a grounded one normal to it with the applied potential 0 V on
        it. Planar 2D without a grounded plane leaves the potential level free (a voltage reference is still needed).
        Axisymmetric: (0, E_z) only."""
        label = f"{self.spec.label} '{self.name}'"
        if self._exterior_setup is None:
            raise ValueError(f'{label}: an applied field needs a BEM exterior (set_bem_exterior)')
        dimensions = len(self._faces) // 2
        values = tuple(float(value) for value in np.ravel(field))
        if len(values) != dimensions or not all(math.isfinite(value) for value in values + (float(potential),)):
            raise ValueError(f'{label}: the applied field needs {dimensions} finite components and a finite potential, '
                             f'got {field!r}, {potential!r}')
        if self.axisymmetric and values[0]:
            raise ValueError(f'{label}: an axisymmetric applied field lies along the axis (z, the y component): its r '
                             f'(x) component must be 0, got {values[0]!r}')
        applied = (values, float(potential))
        self._applied_field = None if not any(values) and applied[1] == 0.0 else applied
        self._source_dirty = True

    def _incident_load(self):
        """Full-numbering load of the applied field on the current exterior block (None: no applied field), kept while
        the block and the field repeat; ValueError when it does not fit the image planes."""
        applied, block = self._applied_field, self.system.exterior
        if applied is None:
            return None
        if block is None:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the applied field needs the exterior block (assemble "
                               'first)')
        cached = self._incident
        if cached is not None and cached[0] is block and cached[1] == applied:
            return cached[2]
        from ...fem.bem_coupling import incident_plane_problems
        field, potential = applied
        offset = potential - self.reference_value
        window = tuple(float(value) for value in self.system.mesh.window)
        problems = incident_plane_problems(field, offset, block.planes, window)
        if problems:
            raise ValueError(f"{self.spec.label} '{self.name}': the applied field of the BEM exterior does not fit the "
                             f"infinite planes outside it: {'; '.join(problems)}")
        load = self.system.exterior_incident_load(field, offset)
        self._incident = (block, applied, load)
        return load

    def _exterior_axis_face(self):
        """'x_lo' when an axisymmetric window starts on the axis r = 0 (no surface: neither a BEM exterior face nor an
        image plane; bem_coupling.on_axis), else None."""
        from ...fem.bem_coupling import on_axis
        if not self.axisymmetric or not on_axis(self.domain.mesh.window):
            return None
        return 'x_lo'

    def _exterior_planes(self) -> tuple:
        """((face, sign), ...) of the window faces outside the BEM exterior (the axis of an axisymmetric window left
        out): +1 insulating (Neumann 0), -1 grounded (Dirichlet at the reference); ValueError for any other condition or
        a tied (floating / charge / current) electrode on one (an infinite plane carries neither)."""
        label = f"{self.spec.label} '{self.name}'"
        planes = []
        axis = self._exterior_axis_face()
        for face in self._faces:
            if face in self.bem_faces or face == axis:
                continue
            bc = self.bcs[face]
            if bc.kind == 'neumann' and not (bc.value or 0.0):
                planes.append((face, 1.0))
            elif bc.kind == 'dirichlet' and float(bc.value) == self.reference_value:
                planes.append((face, -1.0))
            else:
                value = bc.value if bc.kind != 'robin' else bc.external
                raise ValueError(f'{label}: face {face} lies outside the BEM exterior boundary, so it is an infinite '
                                 f'plane (images): it must be insulating (Neumann 0) or grounded (0 V), not {bc.kind} '
                                 f'{value!r}; put it in the exterior boundary or change its condition')
        tied = [region.name for region in self.drive_regions if set(region.faces) - self.bem_faces - {axis}]
        if tied:
            raise ValueError(f"{label}: the floating / charge / current-driven regions {', '.join(tied)} hold window "
                             'faces outside the BEM exterior, which are infinite planes there (no tied electrode)')
        return tuple(planes)

    def _update_exterior(self) -> None:
        """Build the exterior block on system.exterior for the current planes (fem.bem_coupling), or re-scale it to
        the current coefficient; kept while the planes repeat."""
        if self._exterior_setup is None:
            return
        from ...fem.bem_coupling import exterior_block, exterior_surface
        label = f"{self.spec.label} '{self.name}'"
        system = self.system
        if system.geometry is not system.mesh:
            raise NotImplementedError(f'{label}: a BEM exterior on a moving mesh is not supported')
        faces, coefficient, limit = self._exterior_setup
        planes = self._exterior_planes()
        block = system.exterior
        if block is None or block.planes != planes:
            surface = exterior_surface(system.mesh, system.order, {face: system._window_side(face) for face in faces},
                                       planes, label=f'{label} BEM exterior', axisymmetric=self.axisymmetric)
            system.set_exterior_block(exterior_block(surface, coefficient, max_boundary_dofs=limit,
                                                     label=f'{label} BEM exterior'))
        elif block.coefficient != coefficient:
            system.set_exterior_block(block.with_coefficient(coefficient))

    def exterior_flux(self) -> float:
        """Flux [flux_unit; planar 2D per metre, axisymmetric per radian] leaving the window through the BEM exterior
        faces into the exterior at the last solve (> 0 out; the drawn window, no mirror factor; planar 2D without a
        grounded plane ~0, the gauge; with an applied field the total field's flux: the block's minus the incident
        load's sum); 0.0 without an exterior."""
        block = self.system.exterior
        if block is None:
            return 0.0
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the exterior flux needs a solve first")
        return block.outward_flux(self.system.values) - self._incident_total

    def exterior_plane_region(self):
        """The voltage region holding the grounded planes of the BEM exterior (None: no exterior, no grounded plane
        or no region holds one): its terminal-matrix row and column come from the balance (terminal_matrix).
        ValueError when several regions hold them, or another reference (an electrolyte, a Robin / Stern condition)
        breaks the balance."""
        block = self.system.exterior
        if block is None:
            return None
        grounded = {face for face, sign in block.planes if sign < 0.0}
        holders = [region for region in self.held_regions if region.drive == 'voltage' and any(
            face in grounded and _face_held_by(self.bcs[face], region) for face in region.faces)]
        if not holders:
            return None
        label = f"{self.spec.label} '{self.name}'"
        if len(holders) > 1:
            names = ', '.join(region.name for region in holders)
            raise ValueError(f'{label}: the grounded planes of the BEM exterior are held by {names}: they meet'
                             ' at infinity (one terminal); select them in one voltage feature')
        conditions = [condition for condition, _ in self.system.face_conditions.values()]
        conditions += [entry[1] for entry in self._outline_conditions()]
        if self.system.loss_coefficient.any() or any(condition.kind == 'robin' for condition in conditions):
            raise ValueError(f'{label}: a terminal matrix with a grounded BEM-exterior plane needs the plane as the '
                             'only reference beside the terminals (no electrolyte or Robin / Stern condition)')
        return holders[0]

    def mirror_factor(self, region) -> float:
        """core.mirror.touch_factor of the mirror faces `region` touches: a held outer face on the plane or meeting it
        (any face but the opposite one), held outline / interface / element nodes (_held_points) on the window plane
        (solver.ElementMirrorPlanes)."""
        return self._mirror_factor_of(self._held_points(region), region.faces)

    # --- contact layers (contact_layers.py) -----------------------------------
    def add_contact_layer(self, name, facets, inner, conductance=0.0, capacitance=0.0, electrodes=None):
        """A thin film / contact resistance on mesh facets (2D edges, 3D faces) oriented out of the `inner`
        elements (one per facet; contact_layers.oriented_facets): the jump term h (V_in - V_out) with h = conductance
        G [S/m^2] (electric_currents, > 0) or capacitance C [F/m^2] (electrostatics, > 0) per area (a number, one per
        mesh facet or a callable f(points, facets), checked real >= 0 at every evaluation); the other one must be 0.
        electrodes (int per facet, -1 / None: none): a facet with one solved element under the electrode of that number
        (an outer face: inner -1; an unsolved held body), which must hold or tie it: the film then lies between the
        two (contact_layers header "Electrode sides"). Other facets on the outer surface or beside an unsolved
        element (no conductivity / outside the window) are dropped (counted: finalize_notes / finalize_warnings; all
        dropped: ValueError).
        fem.diffusion add_interface_layer on the elements solved at this call (the coefficient diagonal > 0 in the
        window): before the first assembly, the periodic ties and tied electrodes on split dofs raise there. Returns
        the ContactLayer (its film flux / loss: contact_layer_values)."""
        label = f"{self.spec.label} '{self.name}' contact layer '{name}'"
        if any(layer.name == name for layer in self.contact_layers):
            raise ValueError(f'{label}: a contact layer of that name exists')
        used, unused, unused_name = ((conductance, capacitance, 'capacitance') if self.kind == 'currents'
                                     else (capacitance, conductance, 'conductance'))
        if callable(unused) or np.asarray(unused).any():
            raise ValueError(f'{label}: {self.spec.label} reads one coefficient; the {unused_name} must be 0')
        coefficient = used if callable(used) else checked_coefficient(used, label, positive=True)
        if self._contact_solved is None:
            materials = self.domain.materials
            solved = np.zeros(self.system.mesh.n_elements, dtype=bool)
            for array_name in self._rendered_material_names:   # the diagonal coefficient arrays (xx, yy (, zz))
                solved |= np.asarray(to_host(getattr(materials, array_name)), dtype=np.float64).reshape(-1) > 0.0
            self._contact_solved = solved & self.system.window_elements
        layer = make_contact_layer(self.domain.mesh, name, facets, inner, self._contact_solved,
                                   coefficient if self.kind == 'currents' else 0.0,
                                   coefficient if self.kind != 'currents' else 0.0, label, electrodes)
        layer.handle = self.system.add_interface_layer(layer.facets, self._film_coefficient(layer),
                                                       elements=self._contact_solved, electrodes=layer.electrodes)
        self.contact_layers.append(layer)
        self._source_dirty = True
        return layer

    def contact_layer(self, name):
        for layer in self.contact_layers:
            if layer.name == name:
                return layer
        raise KeyError(f"{self.spec.label} '{self.name}' has no contact layer '{name}'")

    def _film_coefficient(self, layer):
        """The checked coefficient h of a film for this kind: conductance (currents) or capacitance
        (electrostatics)."""
        return layer.conductance if self.kind == 'currents' else layer.capacitance

    def contact_layer_values(self, layer) -> tuple:
        """(flux, power) of a film at the last solve: currents (current [flux_unit] from the inner to the outer side,
        loss int G (V_in - V_out)^2 dS [W/m planar, W axisymmetric / 3D]); electrostatics (charge int C (V_in - V_out)
        dS [flux_unit], stored energy int C (V_in - V_out)^2 / 2 dS [J/m | J]); whole rings when axisymmetric, x the
        mirror factor of its nodes (the unfolded film)."""
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.spec.label} '{self.name}': contact layer '{layer.name}' needs a solve first")
        dofs, values = self._film_map()
        first, second, (mass,) = film_trace_terms(dofs, layer, (self._film_coefficient(layer),),
                                                  self.axisymmetric)
        jump = film_jump(values, first, second)
        factor = self._ring_scale() * self._facet_mirror_factor(layer.facets)
        quadratic = film_quadratic(jump, mass) * (1.0 if self.kind == 'currents' else 0.5)
        return factor * float(film_flux(jump, mass)), factor * quadratic

    def _film_heat(self, measure) -> np.ndarray | None:
        """(n_elements,) loss density [W/m^3] of the films at the last solve, half of each facet's G (V_in - V_out)^2
        in the inner and half in the outer element, whole in the one element under an electrode (contact_layers header
        "Heat"), measure the element measures of q_joule (element_integrals; x r axisymmetric, as the film mass); None
        without films or for electrostatics."""
        if self.kind != 'currents' or not self.contact_layers:
            return None
        dofs, values = self._film_map()
        n_elements = self.domain.mesh.n_elements
        power = np.zeros(n_elements)
        for layer in self.contact_layers:
            first, second, (mass,) = film_trace_terms(dofs, layer, (self._film_coefficient(layer),),
                                                      self.axisymmetric)
            if mass is not None:
                power += film_element_power(layer, film_facet_power(film_jump(values, first, second), mass),
                                            n_elements)
        return film_heat_density(power, measure, f"{self.spec.label} '{self.name}'")

    def _film_scalars(self) -> dict:
        """<prefix><feature> of every contact layer (contact_layers.DC_FILM_SCALAR_PREFIXES: flux, loss / energy)."""
        flux_prefix, power_prefix = DC_FILM_SCALAR_PREFIXES[self.kind]
        scalars = {}
        for layer in self.contact_layers:
            flux, power = self.contact_layer_values(layer)
            scalars[f'{flux_prefix}{layer.name}'] = flux
            scalars[f'{power_prefix}{layer.name}'] = power
        return scalars

    def _held_scalars(self) -> dict:
        """current_<feature> or charge_<feature> [flux_unit] of every kept region, voltage_<feature> [V] of every
        non-voltage drive (DRIVE_VOLTAGE_PREFIX), the contact layers' film scalars (_film_scalars), the current
        shells' loss / energy (_shell_scalars), the electrode reactions' scalars (_electrode_scalars)."""
        prefix = HELD_SCALAR_PREFIXES[self.kind]
        scalars = {f'{prefix}{region.name}': self.held_flux(region) for region in self.held_regions}
        scalars.update({f'{DRIVE_VOLTAGE_PREFIX}{region.name}': self.voltage(region) for region in self.drive_regions})
        scalars.update(self._film_scalars())
        scalars.update(self._shell_scalars())
        scalars.update(self._electrode_scalars())
        scalars.update(self._exterior_scalars())
        return scalars

    def _exterior_scalars(self) -> dict:
        """{exterior_current | exterior_charge (EXTERIOR_SCALAR_NAMES): flux_unit} with an open boundary: the flux
        leaving into the BEM exterior (exterior_flux) or to infinity through an infinite-element layer (minus
        system.infinity_reaction), > 0 out; whole rings on (r, z), x 2 per model mirror plane (the window's images
        share the exterior); {} without either."""
        if self.system.exterior is not None:
            flux = self.exterior_flux()
        elif self.infinite is not None:
            flux = -self.system.infinity_reaction()
        else:
            return {}
        return {EXTERIOR_SCALAR_NAMES[self.kind]: flux * self._ring_scale() * self.window_mirror_factor}

    def _ring_scale(self) -> float:
        """ring_angle on (r, z) (system loads and reactions are per radian), else 1."""
        return self.ring_angle if self.axisymmetric else 1.0

    def _drawn_flux(self, region) -> float:
        """Drawn-half flux of `region` into the domain (per radian on (r, z)): a voltage region's _held_reaction, a
        tied electrode's applied target + class residual (electrodes.ElectrodeTies.flux)."""
        if region.drive == 'voltage':
            return self._held_reaction(region)
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the flux of '{region.name}' needs a solve first")
        return self._electrodes.flux(self.system, region)

    def _before_assembly(self) -> None:
        """With an infinite-element layer: nothing held or set on an outline inside it (open_boundaries.
        check_layer_contents). With a BEM exterior: its block for the current planes (_update_exterior). With contact
        layers: no voltage outline on a film, no film beside an unsolved held
        electrode (contact_layers.check_dc_contact_layers). With tied electrodes: ValueError unless a voltage reference
        exists (has_voltage_reference): without one the potential level of the electrodes is undetermined (a singular
        operator)."""
        if self.infinite is not None:
            from .open_boundaries import check_layer_contents
            check_layer_contents(self)
        self._update_exterior()   # before the reference check: a 3D exterior / grounded plane is one
        if self.contact_layers:
            check_dc_contact_layers(self)
        if self._electrodes and not has_voltage_reference(self.system, self._outline_conditions()):
            names = ', '.join(region.name for region in self.drive_regions)
            raise ValueError(f"{self.spec.label} '{self.name}': the floating / charge / current-driven regions {names} "
                             'need a voltage reference: a voltage / terminal feature with drive voltage, a held '
                             '(voltage) outer face or an electrolyte; without one their potentials are undetermined')

    def _assemble(self, tensor) -> None:
        """system.assemble between _before_assembly and the electrode placement (ElectrodeTies.place); an assembly
        error with tied electrodes names them (a shared dof with a held condition can surface there as a tie clash)."""
        self._before_assembly()
        try:
            self.system.assemble(tensor)
        except ValueError as error:
            if not self._electrodes:
                raise
            names = ', '.join(region.name for region in self.drive_regions)
            raise ValueError(f'{error} (the floating / charge / current-driven regions {names} are one tied unknown '
                             'each: a region sharing a mesh dof with held conditions of different voltages shorts '
                             'them, one whose lowest surface dof lies in no conducting element cannot be tied)'
                             ) from error
        if self._electrodes:
            self._electrodes.place(self.system, self.mirror_factor)

    def _held_reaction(self, region) -> float:
        """Flux leaving the held faces / outline or interface / elements of `region` into the domain (> 0 out): outer
        faces still holding its voltage BC (their face_flux, owner-filtered) plus the reaction of the _held_dofs its
        own outline / hold conditions own (a dof shared with a face or another region counts once, where its owning
        condition is: the currents of all regions add up, KCL; members of a tie class fixed through it are owned by
        no condition and skipped); per radian on (r, z). Voltage regions only (a tied electrode: _drawn_flux)."""
        system = self.system
        if system.n_solves == 0:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the flux of '{region.name}' needs a solve first")
        if region.drive != 'voltage':
            raise ValueError(f"region '{region.name}' (drive {region.drive}) is a tied electrode, not held")
        flux = 0.0
        for face in region.faces:
            if _face_held_by(self.bcs[face], region):
                flux += system.face_flux(face)
        dofs = self._held_dofs(region)
        if dofs:
            sequences = []
            if region.outline is not None:
                sequences.append(self._outline_conditions()[region.outline][2])
            if region.hold is not None:
                sequences.append(system.held[region.hold][2])
            if not sequences:
                raise RuntimeError(f"{self.spec.label} '{self.name}': held region '{region.name}' has outline / "
                                   'element dofs but no outline / hold handle (set them where the region is made)')
            dofs = np.unique(np.concatenate(dofs))
            flux += system.reaction(dofs[np.isin(system._dof_owner[dofs], sequences)])
        return float(flux)

    def _tied_region_dofs(self, elements) -> tuple:
        """(full-mesh dofs of a tied element region, those on its surface: shared with the other window elements or, on
        films, the electrode's own copies: fem.interface_layers.held_region_dofs)."""
        full = self.system.full
        elements = np.asarray(elements, dtype=bool)
        others = full.element_dofs[~elements & self.system.window_elements]
        sides = getattr(full, 'electrode_sides', None)
        if sides is None:
            inside = np.unique(full.element_dofs[elements])
            return inside, np.intersect1d(inside, others)
        inside = held_region_dofs(full, elements)
        return inside, np.union1d(np.intersect1d(inside, others), inside[inside >= full.entity_count + sides.first])

    def _outline_conditions(self) -> list:
        """[mesh entities, condition, sequence] of the outline conditions (2D object edges)."""
        return self.system.edge_conditions

    def operator_tensor(self):
        """Host float64 (n_elements, d, d) coefficient of the last assembly (sigma_dc, or eps0 eps_dc for
        electrostatics), None before it: the Maxwell stress of electrostatic_solid_force (physics/ale) reads it."""
        return self._tensor

    def warm_start_fields(self) -> dict:
        fields = {'values': self.system.values.copy(), 'source': np.array(to_host(self.fields['source']))}
        if self.electrode_newton is not None:
            fields.update(self.electrode_newton.warm_state())
        return fields

    def seed_warm_start(self, fields) -> tuple:
        self.system.values[...] = fields['values']
        self.xp.copyto(self.fields['source'], self.xp.asarray(fields['source'], dtype=DTYPE))
        self._source_dirty = True
        if self.field_law_newton is not None:
            self.field_law_newton.warm = True
        if self.electrolyte_newton is not None:
            self.electrolyte_newton.seed()
        if self.electrode_newton is not None:
            self.electrode_newton.seed(fields)
        self._values_changed()
        return ('V', self.spec.source_field)

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---
    def solution_state(self, materials=False) -> dict:
        """Host copies of what the renderer reads: the unknown (V nodal), the per-element fields; materials: the
        rendered coefficient arrays (_rendered_material_names; always with field laws, which rewrite them)."""
        state = {'values': self.system.values.copy(), 'fields': host_copies(self.fields),
                 'incident_total': self._incident_total}
        if self._mean_potential is not None:   # the ion concentrations of linear electrolytes
            state['mean_potential'] = self._mean_potential.copy()
        if self.motional is not None:   # the Lorentz force fields (and J_z on triangles: renderer)
            state['motional'] = host_copies(self.motional.solution_arrays())
        if self.electrode_newton is not None:
            state['electrodes'] = self.electrode_newton.solution_state()
        if materials or self.field_law_newton is not None:
            state['materials'] = host_copies(self._rendered_materials())
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back in place (no solve or assembly state changes)."""
        self._drop_space_charge()
        write_host_into(self.system.values, state['values'])
        write_host_copies(self.fields, state['fields'])
        self._incident_total = state['incident_total']
        if 'mean_potential' in state:
            self._mean_potential = state['mean_potential'].copy()   # replaced per solve, never written in place
        if 'motional' in state:
            write_host_copies(self.motional.solution_arrays(), state['motional'])
        if 'electrodes' in state:
            self.electrode_newton.restore_solution(state['electrodes'])
        if 'materials' in state:
            write_host_copies(self._rendered_materials(), state['materials'])

    def _rendered_materials(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in self._rendered_material_names}

    # --- internals ------------------------------------------------------------
    def _source(self):
        """Host float64 source_ext + source per element."""
        return (np.asarray(to_host(self.fields['source_ext']), dtype=np.float64)
                + np.asarray(to_host(self.fields['source']), dtype=np.float64))

    def error_indicator(self):
        """eta^2 per element (float64 (n_elements,)) of the last solve for mesh refinement (S7.7):
        fem.indicators.diffusion_indicator with the sources source_ext + source (+ the mean charge of nonlinear
        electrolytes; linear ones are the system's loss) and the flux of _driven_flux."""
        source = self._source()
        if self.electrolyte_newton is not None:
            self.electrolyte_newton.add_charge_density(source, self.system.element_integrals()['measure'])
        with self._linearised_reactions():   # an electrode's current density as the Robin flux of its facets
            return diffusion_indicator(self.system, self._tensor, source, load_flux=self._driven_flux())

    def _driven_flux(self):
        """The part of J / D of the last solve that is not c E and entered it as int flux . grad v: -sigma S grad T,
        sigma u x B, p dT, J_0 + b I; host (n_elements, d), or (n_elements, d + 1, d) at the element corners (a
        grad T given there); None without any."""
        parts = [-self._seebeck_flux] if self._seebeck_flux is not None else []   # never beside the other two
        if self.motional is not None and self.motional.flux is not None:
            parts.append(self.motional.flux)
        if self._pyroelectric_polarisation is not None:
            parts.append(self._pyroelectric_polarisation)
        if self._impressed_flux is not None:
            corners = any(part.ndim == 3 for part in parts)
            parts.append(self._impressed_flux[:, None] if corners else self._impressed_flux)
        return sum(parts) if parts else None

    def _publish_fields(self, integrals, gradient):
        """V at the centroids, E = -grad V and flux = c E (+ P = p dT, pyroelectric; + impressed currents, whose work is
        not in q_joule; element means), q_joule = the
        element dissipation density (its integral = the stiffness energy, so V I balances exactly; + the current shells'
        loss in the elements beside them: shells.DCShellMixin._shell_heat, and the contact layers' film loss half in
        each element beside a film facet: _film_heat). With a motional drive (MHD): J = sigma (E + u x B), q_joule =
        |J|^2 / sigma (triangles: + J_z^2 / sigma_zz), then the drive's force J x B and checks
        (mhd.MotionalCurrentsFEM3D / _FEM2D.publish)."""
        xp = self.xp
        fields = self.fields
        self._drop_space_charge()
        electric = -gradient
        flux = np.einsum('mcd,md->mc', self._tensor, electric)
        seebeck = self._seebeck_flux   # J = sigma E - sigma S grad T; J . E = the dissipation - sigma S grad T . E
        seebeck_power = None           # sigma S grad T . E
        if seebeck is not None and seebeck.ndim == 3:   # per corner: means of the drive as the load integrates it
            seebeck, power = self.system.flux_integrals(seebeck)
            safe = np.where(integrals['measure'] > 0.0, integrals['measure'], 1.0)
            seebeck, seebeck_power = seebeck / safe[:, None], -power / safe
        elif seebeck is not None:
            seebeck_power = np.einsum('mc,mc->m', seebeck, electric)
        if seebeck is not None:
            flux = flux - seebeck
        motional = None if self.motional is None else self.motional.flux   # J = sigma (E + u x B)
        if motional is not None:
            flux = flux + motional
        if self._pyroelectric_polarisation is not None:   # D = eps0 eps E + p dT
            flux = flux + self._pyroelectric_polarisation
        if self._impressed_flux is not None:   # J = sigma E + J_0 + b I
            flux = flux + self._impressed_flux
        self._values_changed()
        for axis_index, axis in enumerate(self._axes):
            fields[f'E_{axis}'][...] = xp.asarray(electric[:, axis_index], dtype=DTYPE)
            fields[f'flux_{axis}'][...] = xp.asarray(flux[:, axis_index], dtype=DTYPE)
        if 'q_joule' in fields:
            measure = integrals['measure']
            density = np.where(measure > 0.0, integrals['dissipation'] / np.where(measure > 0.0, measure, 1.0), 0.0)
            if seebeck is not None:
                density = density - np.where(measure > 0.0, seebeck_power, 0.0)
            terms = None if self.motional is None else self.motional.joule_terms(electric)
            if terms is not None:   # |J|^2 / sigma (J_z on triangles even without an in-plane motional current)
                density = density + np.where(measure > 0.0, terms, 0.0)
            shell_heat = self._shell_heat(measure)
            if shell_heat is not None:
                density = density + shell_heat
            film_heat = self._film_heat(measure)
            if film_heat is not None:
                density = density + film_heat
            fields['q_joule'][...] = xp.asarray(density, dtype=DTYPE)
        if self.infinite is not None:   # stretched coordinates: no physical field in the layer and beyond it
            off = xp.asarray(self.infinite.layer | self.infinite.outside)
            for name in ('q_joule', *(f'{kind}_{axis}' for kind in ('E', 'flux') for axis in self._axes)):
                if name in fields:
                    fields[name][off] = 0.0
        if self.motional is not None:   # J x B, joule_loss and the MHD checks
            joule = density if 'q_joule' in fields else None
            if joule is not None and self.infinite is not None:
                joule = np.where(self.infinite.layer | self.infinite.outside, 0.0, joule)
            self.motional.publish(self, flux, joule, integrals['measure'])

    # --- free charge (space_charge.py) ------------------------------------------
    def _space_charge_state(self) -> Displacement:
        """D (n_elements, d) of the last solve: the operator's flux + the pyroelectric P (electrostatics), eps0 eps_dc
        E (electric currents: the charge of the steady state)."""
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the space charge needs a solve first")
        electric = -element_means(self.system.element_integrals())[1]
        tensor = self._tensor if self.kind == 'electrostatics' else self._permittivity_tensor()
        displacement = np.einsum('mcd,md->mc', tensor, electric)
        if self._pyroelectric_polarisation is not None:
            displacement += self._pyroelectric_polarisation
        values = self.system.values if len(self._axes) == 3 else self.system.values[self.system.dofs.global_ids]
        return Displacement(displacement, values, tensor)

    def _space_charge_dofs(self):
        """The Lagrange map of the last assembly (moved mesh included)."""
        return self.system.dofs if len(self._axes) == 2 else self.system.full

    def _space_charge_face(self, face) -> np.ndarray:
        return self.system._window_side(face)

    def _space_charge_key(self) -> tuple:
        return self._space_charge_dofs(), self.system.solved_elements.tobytes(), len(self.held_regions)

    def _space_charge_scale(self) -> float:
        return self._ring_scale() * self.window_mirror_factor

    def _space_charge_per_depth(self) -> bool:
        return len(self._axes) == 2 and not self.axisymmetric

    def _space_charge_parts(self, parts, names) -> SpaceChargeParts:
        """Held bodies are parts of their own (D = 0 inside); electrodes, films, shells and the outlines with a
        prescribed flux are surfaces."""
        mesh, parts, names, surfaces = self.domain.mesh, parts.copy(), dict(names), []
        elements = self.system.solved_elements & self.system.window_elements
        for region in self.held_regions:
            facets = [self.system._window_side(face) for face in region.faces]
            outline = self._region_outline(region)
            if outline is not None:
                facets.append(outline)
            if region.elements is not None:
                body = np.asarray(region.elements, dtype=bool)
                number = max(names) + 1
                names[number] = region.name
                parts[body] = number
                facets.append(np.flatnonzero(one_sided(facet_pairs(mesh), body)))
            surfaces.append((ELECTRODE_KIND, region.name, np.concatenate(facets).astype(np.int64)))
        if self.infinite is not None:
            off = self.infinite.layer | self.infinite.outside
            surfaces.append((OPEN_KIND, 'infinite elements', np.flatnonzero(one_sided(facet_pairs(mesh), off))))
            elements = elements & ~off
        surfaces += [(OPEN_KIND, f'{face}, open space beyond', self.system._window_side(face))
                     for face in sorted(self.bem_faces)]
        surfaces += [(INTERFACE_KIND, f"contact layer '{layer.name}'", layer.facets) for layer in self.contact_layers]
        surfaces += [(INTERFACE_KIND, f"shell '{shell.name}'", shell.facets) for shell in self.current_shells]
        conditions = self.system.edge_conditions if len(self._axes) == 2 else self.system.surface_conditions
        joined, ties = self._joined_faces()
        return SpaceChargeParts(self._space_charge_dofs(), elements, parts, names, tuple(surfaces),
                                tuple(np.asarray(entry[0], dtype=np.int64) for entry in conditions),
                                self._outer_names(), joined, ties, self.axisymmetric)

    def _field_magnitude(self):
        """|E| of the element mean field per element (float32 run backend; a new array)."""
        xp = self.xp
        total = xp.zeros(self.domain.mesh.n_elements, dtype=np.float64)
        for axis in self._axes:
            total += self.fields[f'E_{axis}'].astype(np.float64) ** 2
        return xp.sqrt(total).astype(DTYPE)

    def _rhs_changed(self):
        self._source_dirty = True

    def _values_changed(self):
        self.fields['V'][...] = self.xp.asarray(self.system.centroid_values(), dtype=DTYPE)
        if self.electrode_newton is not None:
            self.electrode_newton.write_bodies(self.fields['V'], self.xp)


@dataclass(eq=False)
class FEMHeldRegion:
    """Runtime object of a voltage / terminal feature on triangles: held outer faces, outline edges (int64) and / or
    held elements (host bool mask) at one voltage; faces behind a Stern layer when stern_capacitance > 0; not frozen:
    set_held_voltage re-sets voltage."""
    name: str
    voltage: float
    faces: tuple
    edges: object = None          # int64 mesh edges of held object outlines, or None
    elements: object = None       # host bool per element of a terminal, or None
    stern_capacitance: float = 0.0
    outline: object = None        # add_edge_potential handle of the outline condition, or None
    hold: object = None           # add_fixed_potential index of the held elements, or None
    drive: str = 'voltage'        # solver.HELD_DRIVES entry (non-voltage: add_drive_region, a tied electrode)
    target: float = 0.0           # charge / current drive: unfolded flux target [flux_unit]


class FEMPotentialPhysics(FEMPotentialMixin, FEMDiffusionPhysicsBase):
    """2D quasi-static potential V on a fem.domain.TriangleDomain (`kind` 'currents' / 'electrostatics'): one solve per
    change of operator or sources; held fluxes from the reactions of the un-eliminated system."""

    def __init__(self, domain, kind: str = 'currents', order: int = 2, axisymmetric: bool = False,
                 linear_solver=None, **nonlinear):
        """nonlinear: nonlinear_tolerance / _max_iterations / _relaxation of nonlinear electrolytes."""
        self._init_potential(kind)
        self._init_electrolytes(**nonlinear)
        self._operator_arrays = self.spec.coefficient_arrays
        self._rendered_material_names = self.spec.coefficient_arrays[:2]   # the xx / yy renderer fields
        self._init_fem(domain, order, linear_solver, axisymmetric, lambda: f"{self.spec.label} '{self.name}'",
                       'potential', self.spec.anchor_text, REMEDY_TEXT)
        self.runtime_warnings = []
        self.finalize_warnings = []
        self.prepare(domain)

    def finalize(self) -> None:
        """Assemble (fails early on unanchored regions); warnings and notes on contact layers that lost selected
        facets."""
        self.rebuild_operator()
        label = f"{self.spec.label} '{self.name}'"
        self.finalize_warnings = contact_layer_warnings(self.contact_layers, label)
        self.finalize_notes = contact_layer_notes(self.contact_layers, label)

    def state(self) -> dict:
        fields, spec = self.fields, self.spec
        materials = self.domain.materials
        state = {'V': fields['V'], 'E_x': fields['E_x'], 'E_y': fields['E_y'],
                 spec.flux_names[0]: fields['flux_x'], spec.flux_names[1]: fields['flux_y'],
                 spec.source_field: fields['source'], f'{spec.source_field}_ext': fields['source_ext']}
        for array_name in spec.coefficient_arrays:
            state[array_name] = getattr(materials, array_name)
        for name in ('q_joule', 'rho_ion'):
            if name in fields:
                state[name] = fields[name]
        if self.motional is not None:   # J_z, lorentz_force_x / _y
            state.update(self.motional.state())
        return LazyState(state, E_abs=self._field_magnitude)

    def renderer(self):
        """FEMFieldRenderer listing c_ion_1 .. up to ion_species_count (made after the build, as PotentialPhysics'),
        and J_z with the Lorentz force fields of a motional drive."""
        infos = {name: info for name, info in RENDERERS[self.kind].field_infos.items()
                 if name not in ION_CONCENTRATION_FIELDS[self.ion_species_count:]}
        if self.space_charge_on:
            infos.update(SPACE_CHARGE_FIELD_INFOS)
        if self.motional is not None:
            infos.update({CURRENT_Z_FIELD: THREE_D_FIELD_INFOS['currents'][CURRENT_Z_FIELD], **MHD_FIELD_INFOS})
        return FEMFieldRenderer(self, RENDERERS[self.kind].name, infos, lambda: f'solve {self.n_solves}')

    def enable_motional_emf(self, circuit: str = 'open', length_scale: float = 0.0,
                            velocity=()) -> MotionalCurrentsFEM2D:
        """Accept the 'motional_drive' slot ((6, n_elements): u x B, B per element; the MHD coupling
        flow_currents_motional_emf, before the first solve): the in-plane EMF through the load int sigma (u x B) . grad
        v, J = sigma_dc (E + u x B), J_z = sigma_dc_zz ((u x B)_z + E_z) with E_z of the z circuit ('open': zero net
        J_z, 'shorted': 0), state / renderer fields J_z, lorentz_force_x / _y (J x B per element), q_joule = |J|^2 /
        sigma, scalars joule_loss [W/m], hartmann_number (length_scale, 0 = half the smaller window side) and
        magnetic_reynolds_number (velocity: the flow's (u_x, u_y) state arrays). Planar electric currents only (the
        flow is planar: no axisymmetric (r, z) model), one drive per physics, no model mirror plane (the drive's
        parity is not mapped)."""
        label = f"{self.spec.label} '{self.name}'"
        if self.kind != 'currents':
            raise ValueError(f'{label}: a motional EMF needs electric currents')
        if self.motional is not None:
            raise ValueError(f'{label} already has a motional drive (one MHD coupling per physics)')
        if self.axisymmetric:
            raise ValueError(f'{label}: a motional EMF needs planar geometry (the MHD couplings are planar: '
                             'laminar_flow has no axisymmetric (r, z) form)')
        if self.mirror_faces:
            raise ValueError(f"{label}: a motional EMF beside the model's mirror planes "
                             f"({', '.join(sorted(self.mirror_faces))}) is not supported on triangles: model the whole "
                             'section')
        self.motional = MotionalCurrentsFEM2D(self, circuit, length_scale, velocity)
        self.slot_names = (*self.slot_names, MOTIONAL_DRIVE_SLOT)
        self._source_dirty = True
        return self.motional

    # --- potential API (the definition callbacks on triangles) ---------------
    @property
    def waveforms(self) -> tuple:
        return ()

    def add_edge_potential(self, edges, V, stern_capacitance: float = 0.0) -> int:
        """V [V] on mesh edges (an object outline: Dirichlet; no Stern layer on outlines); handle for
        set_held_voltage."""
        if stern_capacitance > 0.0:
            raise ValueError('a Stern layer applies to outer faces only')
        return self.add_edge_condition(edges, BCSide('dirichlet', value=V))

    def _set_outline_potential(self, handle, V) -> None:
        self.set_edge_condition(handle, BCSide('dirichlet', value=V))

    def add_edge_flux(self, edges, value) -> int:
        """Inward current density / surface charge on mesh edges (a line source on an outline); handle for
        set_edge_flux."""
        return self.add_edge_condition(edges, BCSide('neumann', value=value))

    def set_edge_flux(self, handle, value) -> None:
        self.set_edge_condition(handle, BCSide('neumann', value=value))

    def mean_relative_permittivity(self, mask) -> float:
        """Area-weighted mean of (eps_dc_xx + eps_dc_yy) / 2 over the masked elements (NaN for an empty mask)."""
        mask = self.element_mask(mask)
        materials = self.domain.materials
        permittivity = 0.5 * (np.asarray(to_host(materials.eps_dc_xx), dtype=np.float64)
                              + np.asarray(to_host(materials.eps_dc_yy), dtype=np.float64))
        areas = self.domain.element_areas(self.system.geometry_order)
        total = float(areas[mask].sum())
        return float((areas * permittivity)[mask].sum()) / total if total > 0.0 else math.nan

    def _solved_elements(self) -> np.ndarray:
        """Host bool per element of the last assembly's active elements."""
        solved = np.zeros(self.system.mesh.n_elements, dtype=bool)
        if self.system.dofs is not None:
            solved[self.system.dofs.elements] = True
        return solved

    @property
    def flux_unit(self) -> str:
        """Unit of held_flux: per unit z length (A/m, C/m), whole rings when axisymmetric (A, C)."""
        return self.spec.ring_flux_unit if self.axisymmetric else self.spec.flux_unit

    def scalars(self) -> dict:
        """current_<feature> or charge_<feature> [flux_unit] of every kept region, ionic_strength_<feature> [mol/L] /
        debye_length_<feature> [m] of every electrolyte (+ the MHD scalars of a motional drive:
        MotionalCurrentsFEM2D.scalars); {} before a solve."""
        if self.system.n_solves == 0:
            return {}
        scalars = {**self._held_scalars(), **electrolyte_scalars(self.electrolytes)}
        if self.motional is not None:   # joule_loss [W/m], hartmann_number, magnetic_reynolds_number
            scalars.update(self.motional.scalars())
        return scalars

    def held_flux(self, region: FEMHeldRegion) -> float:
        """Flux [flux_unit] leaving the held faces / outline / elements of `region` into the domain (> 0 out): faces
        still holding its voltage BC (Dirichlet reaction or the Stern-layer Robin flux), plus the reactions of its
        outline and element dofs; a charge / current drive its target (to the solve tolerance: the class residual),
        floating ~0; whole rings when axisymmetric; x mirror_factor(region)."""
        return self._drawn_flux(region) * self._ring_scale() * self.mirror_factor(region)

    def _held_dofs(self, region) -> list:
        system = self.system
        dofs = []
        if region.edges is not None:
            dofs.append(system.dofs.edge_dofs(region.edges))
        if region.elements is not None:
            dofs.append(system.region_dofs(region.elements))
        return dofs

    def _electrode_dofs(self, region) -> tuple:
        """(full-mesh dofs of a tied region: its outer faces' window edges, outline edges and elements; its surface
        dofs: faces and outlines, else the element set's boundary with the other window elements)."""
        system, full = self.system, self.system.full
        surface = [full.edge_dofs(system.face_edges(face)) for face in region.faces]
        if region.edges is not None:
            surface.append(full.edge_dofs(region.edges))
        parts = list(surface)
        if region.elements is not None:
            inside, shared = self._tied_region_dofs(region.elements)
            parts.append(inside)
            if not surface:   # the dofs the set shares with the other window elements
                surface.append(shared)
        empty = np.zeros(0, dtype=np.int64)
        return (np.unique(np.concatenate(parts)) if parts else empty,
                np.unique(np.concatenate(surface)) if surface else empty)

    def _face_dofs(self, face) -> np.ndarray:
        """Full-mesh dofs on the window edge of an outer face (periodic pairs)."""
        return self.system.full.edge_dofs(self.system.face_edges(face))

    def _film_map(self) -> tuple:
        """(the last assembly's active map, V - reference on it): the contact layers' traces."""
        dofs = self.system.dofs
        return dofs, self.system.values[dofs.global_ids]

    def _element_nodes(self) -> np.ndarray:
        return self.domain.mesh.triangles

    def _entity_nodes(self, entities) -> np.ndarray:
        """Corner nodes of mesh edges (outlines)."""
        return self.domain.mesh.edges[np.asarray(entities, dtype=np.int64)]

    @staticmethod
    def _region_outline(region):
        """Outline mesh edges of a held region (None: none)."""
        return region.edges

    def _held_points(self, region: FEMHeldRegion):
        """(n, 2) node coordinates of the held outline edges and elements of `region` (mirror_factor)."""
        mesh = self.domain.mesh
        nodes = []
        if region.edges is not None:
            nodes.append(mesh.edges[region.edges].ravel())
        if region.elements is not None:
            nodes.append(mesh.triangles[region.elements].ravel())
        return mesh.points[np.concatenate(nodes)] if nodes else np.zeros((0, 2))

    def _permittivity_tensor(self) -> np.ndarray:
        """eps0 eps_dc (n_elements, 2, 2) of the materials (electric currents: read by the space charge only)."""
        spec, materials = KINDS['electrostatics'], self.domain.materials
        return spec.coefficient_scale * coefficient_tensor(
            *(getattr(materials, name) for name in spec.coefficient_arrays))

    def _operator_tensor(self) -> np.ndarray:
        """Coefficient tensor (sigma_dc or eps0 eps_dc; a full one with a piezoresistive change) of the materials; the
        ionic loss is set on the system."""
        materials = self.domain.materials
        names = self.spec.coefficient_arrays
        tensor = self._coupled_tensor(
            self.spec.coefficient_scale * coefficient_tensor(*(getattr(materials, name) for name in names)))
        self._set_ionic_loss()
        return tensor

    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients) of a renderer component: V nodal, the rest per element."""
        if component == 'V':
            return self.nodal_field()
        spec = self.spec
        attributes = {'E_x': 'E_x', 'E_y': 'E_y', spec.flux_names[0]: 'flux_x', spec.flux_names[1]: 'flux_y',
                      spec.source_field: 'source', f'{spec.source_field}_ext': 'source_ext',
                      'q_joule': 'q_joule', 'rho_ion': 'rho_ion'}
        attribute = attributes.get(component)
        if attribute is not None and attribute in self.fields:
            return self.element_field(self.fields[attribute])
        if component == 'E_abs':
            return self.element_field(self._field_magnitude())
        if component in spec.coefficient_arrays:
            return self.element_field(getattr(self.domain.materials, component))
        if component in ION_CONCENTRATION_FIELDS[:self.ion_species_count]:
            return self.element_field(self.ion_concentration(ION_CONCENTRATION_FIELDS.index(component)))
        if component in SPACE_CHARGE_FIELDS and self.space_charge_on:
            return self.element_field(self.space_charge_field(component) if self.system.n_solves
                                      else np.zeros(self.domain.mesh.n_elements))
        if self.motional is not None and component in (CURRENT_Z_FIELD, *FORCE_FIELDS):
            return self.element_field(self.motional.state()[component])
        raise KeyError(f"{spec.label} '{self.name}' has no field '{component}'")

    # --- internals ------------------------------------------------------------
    def _publish(self):
        """Per-element state (_publish_ions, _publish_fields)."""
        integrals = self.system.element_integrals(self._tensor)
        mean_potential, gradient = element_means(integrals)
        self._publish_ions(integrals['measure'], mean_potential)
        self._publish_fields(integrals, gradient)
