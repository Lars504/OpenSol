"""Electric currents / electrostatics on a tetrahedron mesh (the 3D analogue of solver_fem.py):
FEMPotentialPhysics3D, P1 / P2 Lagrange V on the window elements (fem.diffusion3d), diagonal sigma_dc / eps_dc tensors;
the PotentialPhysics field names, slot, held regions (floating / charge / current drives as tied electrodes:
electrodes.py), electrolytes (electrolyte_fem.py) and scalar outputs where they apply (no driven terminals; held totals
of the unfolded structure under mirror planes). State arrays are per element (D12: V at the centroid, E / J / D element
means, q_joule the element dissipation density); the renderer samples V at points (fem.renderer3d)."""
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.fv_diffusion import BCSide
from ...fem.diffusion import element_means
from ...fem.diffusion3d import FEMDiffusionPhysicsBase3D, coefficient_tensor_3d
from ...fem.elements3d import tetrahedron_geometry
from ...fem.interface_layers import held_region_dofs
from ...fem.mesh3d import PLANE_TOLERANCE, sliver_warnings
from ...fem.renderer3d import LagrangeSampleRenderer
from .contact_layers import contact_layer_notes, contact_layer_warnings, film_heat_density
from .electrolyte import ION_CONCENTRATION_FIELDS
from .mhd import FORCE_FIELDS_3D, MOTIONAL_DRIVE_SLOT, MotionalCurrentsFEM3D
from .renderer import MHD_FIELD_INFOS_3D, SPACE_CHARGE_FIELD_INFOS, THREE_D_FIELD_INFOS
from .solver import KINDS, REMEDY_TEXT, RENDERERS, STORED_ENERGY_SCALAR, LazyState, electrolyte_scalars
from .solver_fem import FEMPotentialMixin
from .space_charge import SPACE_CHARGE_FIELDS

# diagonal coefficient arrays (xx, yy, zz) of the operator and the z flux name per kind
DIAGONAL_ARRAYS = {'currents': ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'),
                   'electrostatics': ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz')}
_FLUX_Z_NAMES = {'currents': 'J_z', 'electrostatics': 'D_z'}
# target_scalar_outputs of the contact conductance coupling (mechanics.contact_conduction)
CURRENT_LINK_SCALARS = ('solid_contact_current', 'solid_contact_loss', 'solid_contact_conductance')


@dataclass(eq=False)
class FEMHeldRegion3D:
    """Runtime object of a voltage / terminal feature on tetrahedra: held outer faces (behind a Stern layer when
    stern_capacitance > 0), object interface faces (int64 mesh faces) and / or held elements (host bool mask) at one
    voltage; not frozen: set_held_voltage re-sets voltage."""
    name: str
    voltage: float
    faces: tuple
    surfaces: object = None       # int64 mesh faces of held object interfaces, or None
    elements: object = None       # host bool per element of a terminal, or None
    stern_capacitance: float = 0.0   # [F/m^2], outer faces only (solver._face_held_by)
    outline: object = None        # add_surface_potential handle of the interface condition, or None
    hold: object = None           # add_fixed_potential index of the held elements, or None
    drive: str = 'voltage'        # solver.HELD_DRIVES entry (non-voltage: add_drive_region, a tied electrode)
    target: float = 0.0           # charge / current drive: unfolded flux target [flux_unit]


class FEMPotentialPhysics3D(FEMPotentialMixin, FEMDiffusionPhysicsBase3D):
    """3D quasi-static potential V on a fem.domain3d.TetrahedronDomain (`kind` 'currents' / 'electrostatics'): one solve
    per change of operator or sources; held fluxes from the reactions of the un-eliminated system."""

    _axes = 'xyz'
    _energy = None    # 1/2 int E . C E dV of the last solve's window elements (_publish)
    _plane_tolerance = PLANE_TOLERANCE   # fem.mesh3d: nodes this close (x the longest side) to a window plane lie on it

    def __init__(self, domain, kind: str = 'currents', order: int = 2, linear_solver=None, **nonlinear):
        """nonlinear: nonlinear_tolerance / _max_iterations / _relaxation of nonlinear electrolytes."""
        self._init_potential(kind)
        self._init_electrolytes(**nonlinear)
        self.diagonal_arrays = self._operator_arrays = self._rendered_material_names = DIAGONAL_ARRAYS[kind]
        self.flux_names = (*self.spec.flux_names, _FLUX_Z_NAMES[kind])
        self.finalize_warnings = []
        self.runtime_warnings = []   # append-only (electrolyte and MHD checks); the studies log new ones
        self._init_fem(domain, order, linear_solver, lambda: f"{self.spec.label} '{self.name}'", 'potential',
                       self.spec.anchor_text, REMEDY_TEXT)
        self.prepare(domain)

    def finalize(self) -> None:
        """Assemble (fails early on unanchored regions); warnings on sliver elements and on contact layers that lost
        selected facets, notes on the outer-surface facets of their outlines. The assembly is left to the first solve
        while a contact conductance has not arrived (system.awaits_links)."""
        if not self.system.awaits_links:
            self.rebuild_operator()
        label = f"{self.spec.label} '{self.name}'"
        self.finalize_warnings = sliver_warnings(self.domain.mesh) + contact_layer_warnings(self.contact_layers, label)
        self.finalize_notes = contact_layer_notes(self.contact_layers, label)

    def state(self) -> dict:
        """The 2D state names (V, E_x / E_y, the x / y fluxes, sources, coefficients, q_joule / rho_ion) plus E_z, the z
        flux and the zz coefficient."""
        fields, spec = self.fields, self.spec
        materials = self.domain.materials
        state = {'V': fields['V'], spec.source_field: fields['source'],
                 f'{spec.source_field}_ext': fields['source_ext']}
        state.update({name: fields[name] for name in ('E_x', 'E_y', 'E_z')})
        state.update({flux_name: fields[f'flux_{axis}'] for flux_name, axis in zip(self.flux_names, 'xyz')})
        for array_name in self.diagonal_arrays:
            state[array_name] = getattr(materials, array_name)
        for name in ('q_joule', 'rho_ion'):
            if name in fields:
                state[name] = fields[name]
        if self.motional is not None:   # lorentz_force_x / _y / _z
            state.update(self.motional.state())
        return LazyState(state, E_abs=self._field_magnitude)

    def renderer(self):
        """LagrangeSampleRenderer of the 2D field vocabulary (c_ion_1 .. up to ion_species_count) plus the z components
        (and the Lorentz force fields with a motional drive)."""
        infos = {name: info for name, info in RENDERERS[self.kind].field_infos.items()
                 if name not in ION_CONCENTRATION_FIELDS[self.ion_species_count:]}
        infos.update(THREE_D_FIELD_INFOS[self.kind])
        if self.space_charge_on:
            infos.update(SPACE_CHARGE_FIELD_INFOS)
        if self.motional is not None:
            infos.update(MHD_FIELD_INFOS_3D)
        return LagrangeSampleRenderer(self, RENDERERS[self.kind].name, infos, lambda: f'solve {self.n_solves}')

    def enable_motional_emf(self, circuit: str = 'open', length_scale: float = 0.0,
                            velocity=()) -> MotionalCurrentsFEM3D:
        """Accept the 'motional_drive' slot ((6, n_elements): u x B, B per element; the MHD coupling
        flow_currents_motional_emf, before the first solve): J = sigma_dc (E + u x B) through the load int sigma (u x B)
        . grad v, state / renderer fields lorentz_force_x / _y / _z (J x B per element), q_joule = |J|^2 / sigma,
        scalars joule_loss [W], hartmann_number (length_scale, 0 = half the smallest window side) and
        magnetic_reynolds_number (velocity: the flow's (u_x, u_y, u_z) state arrays). circuit: only 'open' (the 2D z
        circuit; in 3D the current closes in the modelled volume). Electric currents only, one drive per physics,
        no model mirror plane (the drive's parity is not mapped)."""
        label = f"{self.spec.label} '{self.name}'"
        if self.kind != 'currents':
            raise ValueError(f'{label}: a motional EMF needs electric currents')
        if self.motional is not None:
            raise ValueError(f'{label} already has a motional drive (one MHD coupling per physics)')
        if circuit != 'open':
            raise ValueError(f"{label}: out_of_plane_circuit {circuit!r} is the 2D z circuit; on tetrahedra the "
                             "current closes in the modelled volume (only 'open'; draw end plates as voltage "
                             'features or conducting materials)')
        if self.mirror_faces:
            raise ValueError(f"{label}: a motional EMF beside the model's mirror planes "
                             f"({', '.join(sorted(self.mirror_faces))}) is not supported: model the whole volume")
        self.motional = MotionalCurrentsFEM3D(self, length_scale, velocity)
        self.slot_names = (*self.slot_names, MOTIONAL_DRIVE_SLOT)
        self._source_dirty = True
        return self.motional

    # --- potential API (the definition callbacks on tetrahedra) --------------
    @property
    def flux_unit(self) -> str:
        """Unit of held_flux: whole totals in 3D (A, C)."""
        return self.spec.ring_flux_unit

    def add_surface_potential(self, faces, V) -> int:
        """V [V] on mesh faces (an object interface: Dirichlet); handle for set_held_voltage."""
        return self.add_surface_condition(faces, BCSide('dirichlet', value=V))

    def _set_outline_potential(self, handle, V) -> None:
        self.set_surface_condition(handle, BCSide('dirichlet', value=V))

    def _outline_conditions(self) -> list:
        """[mesh faces, condition, sequence] of the interface conditions (3D object faces)."""
        return self.system.surface_conditions

    def add_surface_flux(self, faces, value) -> int:
        """Inward current density / surface charge on mesh faces (an interface: a sheet source feeding both sides);
        handle for set_surface_flux."""
        return self.add_surface_condition(faces, BCSide('neumann', value=value))

    def set_surface_flux(self, handle, value) -> None:
        self.set_surface_condition(handle, BCSide('neumann', value=value))

    def scalars(self) -> dict:
        """current_<feature> [A] or charge_<feature> [C] of every kept region, ionic_strength_ / debye_length_<feature>
        of every electrolyte (+ the MHD scalars of a motional drive: MotionalCurrentsFEM3D.scalars), electrostatics:
        stored_energy [J]; with contact conductances CURRENT_LINK_SCALARS [A, W, S]: the current from the slave to the
        master side, its loss and int h dA, summed over them; {} before a solve."""
        if not self.system.n_solves:
            return {}
        scalars = {**self._held_scalars(), **electrolyte_scalars(self.electrolytes)}
        if self.motional is not None:
            scalars.update(self.motional.scalars())
        if self.kind == 'electrostatics':
            scalars[STORED_ENERGY_SCALAR] = self.stored_energy()
        if self.system.assembled_links:
            scalars.update(zip(CURRENT_LINK_SCALARS, self.system.link_totals()))
        return scalars

    def _film_heat(self, measure):
        """The films' loss density plus that of the contact conductances, h [V]^2 half in the element on each side, so
        the integral of q_joule stays V I."""
        density = super()._film_heat(measure)
        for link in self.system.assembled_links.values():
            heat = film_heat_density(link.element_loss(self.system.values, self.domain.mesh.n_elements), measure,
                                     f"{self.spec.label} '{self.name}'")
            density = heat if density is None else density + heat
        return density

    def solution_state(self, materials=False) -> dict:
        state = super().solution_state(materials)
        if self.system.assembled_links:
            state['links'] = dict(self.system.assembled_links)   # immutable: kept by reference
        return state

    def restore_solution(self, state) -> None:
        super().restore_solution(state)
        if 'links' in state:
            self.system.restore_links(state['links'])

    def stored_energy(self) -> float:
        """1/2 int E . C E dV [J] of the last solve over the window's elements (_publish; without an infinite-element
        layer, whose coordinates are stretched; thin layers and shells report their own), x 2 per model mirror
        plane."""
        if self._energy is None:
            raise RuntimeError(f"{self.spec.label} '{self.name}': the stored energy needs a solve first")
        return self._energy * self.window_mirror_factor

    def held_flux(self, region: FEMHeldRegion3D) -> float:
        """Flux [A | C] leaving the held faces / interface faces / elements of `region` into the domain (> 0 out): outer
        faces still holding its voltage (their Dirichlet reaction), plus the reactions of its interface and element
        dofs; a charge / current drive its target (to the solve tolerance: the class residual), floating ~0; x
        mirror_factor(region) (its images under the model's mirror planes)."""
        return self._drawn_flux(region) * self.mirror_factor(region)

    def _face_dofs(self, face) -> np.ndarray:
        """Full-mesh dofs on the window faces of an outer face (periodic pairs)."""
        return self.system.full.face_dofs(self.system.face_faces(face))

    def _film_map(self) -> tuple:
        """(the full map, V - reference on it): the contact layers' traces."""
        return self.system.full, self.system.values

    def _element_nodes(self) -> np.ndarray:
        return self.domain.mesh.tets

    def _entity_nodes(self, entities) -> np.ndarray:
        """Corner nodes of mesh faces (interfaces)."""
        return self.domain.mesh.faces[np.asarray(entities, dtype=np.int64)]

    @staticmethod
    def _region_outline(region):
        """Interface mesh faces of a held region (None: none)."""
        return region.surfaces

    def _held_points(self, region: FEMHeldRegion3D):
        """(n, 3) node coordinates of the held interface faces and elements of `region` (mirror_factor)."""
        mesh = self.domain.mesh
        nodes = []
        if region.surfaces is not None:
            nodes.append(mesh.faces[region.surfaces].ravel())
        if region.elements is not None:
            nodes.append(mesh.tets[region.elements].ravel())
        return mesh.points[np.concatenate(nodes)] if nodes else np.zeros((0, 3))

    def _held_dofs(self, region) -> list:
        full = self.system.full
        dofs = []
        if region.surfaces is not None:
            dofs.append(full.face_dofs(region.surfaces))
        if region.elements is not None:
            dofs.append(full.element_dofs_of(region.elements) if getattr(full, 'electrode_sides', None) is None
                        else held_region_dofs(full, region.elements))
        return dofs

    def _electrode_dofs(self, region) -> tuple:
        """(full-mesh dofs of a tied region: its outer faces' window faces, interface faces and elements; its surface
        dofs: faces and interfaces, else the element set's boundary with the other window elements; a surface root
        keeps the class root active, which the full-numbering 3D reduction needs)."""
        system, full = self.system, self.system.full
        surface = [full.face_dofs(system.face_faces(face)) for face in region.faces]
        if region.surfaces is not None:
            surface.append(full.face_dofs(region.surfaces))
        parts = list(surface)
        if region.elements is not None:
            inside, shared = self._tied_region_dofs(region.elements)
            parts.append(inside)
            if not surface:   # the dofs the set shares with the other window elements
                surface.append(shared)
        empty = np.zeros(0, dtype=np.int64)
        return (np.unique(np.concatenate(parts)) if parts else empty,
                np.unique(np.concatenate(surface)) if surface else empty)

    def _permittivity_tensor(self) -> np.ndarray:
        """Diagonal eps0 eps_dc (n_elements, 3, 3) of the materials (electric currents: read by the space charge)."""
        materials = self.domain.materials
        return KINDS['electrostatics'].coefficient_scale * coefficient_tensor_3d(
            *(getattr(materials, name) for name in DIAGONAL_ARRAYS['electrostatics']))

    def _operator_tensor(self) -> np.ndarray:
        """Diagonal coefficient tensor (sigma_dc or eps0 eps_dc; a full one with a piezoresistive change); the ionic
        loss is set on the system."""
        self._set_ionic_loss()
        materials = self.domain.materials
        return self._coupled_tensor(self.spec.coefficient_scale * coefficient_tensor_3d(
            *(getattr(materials, name) for name in self.diagonal_arrays)))

    def lagrange_field(self, component) -> tuple:
        """(DofMap3D, host coefficients) of a renderer component: V nodal, the rest per element."""
        if component == 'V':
            return self.nodal_field()
        spec = self.spec
        attributes = {'E_x': 'E_x', 'E_y': 'E_y', 'E_z': 'E_z', spec.source_field: 'source',
                      f'{spec.source_field}_ext': 'source_ext', 'q_joule': 'q_joule', 'rho_ion': 'rho_ion',
                      **{flux_name: f'flux_{axis}' for flux_name, axis in zip(self.flux_names, 'xyz')}}
        attribute = attributes.get(component)
        if attribute is not None and attribute in self.fields:
            return self.element_field(self.fields[attribute])
        if component == 'E_abs':
            return self.element_field(self._field_magnitude())
        if component in self.diagonal_arrays:
            return self.element_field(getattr(self.domain.materials, component))
        if component in ION_CONCENTRATION_FIELDS[:self.ion_species_count]:
            return self.element_field(self.ion_concentration(ION_CONCENTRATION_FIELDS.index(component)))
        if component in SPACE_CHARGE_FIELDS and self.space_charge_on:
            return self.element_field(self.space_charge_field(component) if self.system.n_solves
                                      else np.zeros(self.domain.mesh.n_elements))
        if self.motional is not None and component in FORCE_FIELDS_3D:
            return self.element_field(self.motional.force[FORCE_FIELDS_3D.index(component)])
        raise KeyError(f"{spec.label} '{self.name}' has no field '{component}'")

    def mean_relative_permittivity(self, mask) -> float:
        """Volume-weighted mean of (eps_dc_xx + eps_dc_yy + eps_dc_zz) / 3 over the masked elements (NaN for an empty
        mask)."""
        mesh, elements = self.domain.mesh, np.flatnonzero(self.element_mask(mask))
        if not elements.size:
            return float('nan')
        materials = self.domain.materials
        permittivity = sum(np.asarray(to_host(getattr(materials, name)), dtype=np.float64)[elements]
                           for name in self.diagonal_arrays) / 3.0
        volumes = np.abs(tetrahedron_geometry(mesh, elements).determinant)
        return float(volumes @ permittivity / volumes.sum())

    def _solved_elements(self) -> np.ndarray:
        """Host bool per element of the last assembly's active elements."""
        active = self.system.active
        return np.zeros(self.system.mesh.n_elements, dtype=bool) if active is None else active

    # --- internals ------------------------------------------------------------
    def _publish(self):
        """Per-element state (_publish_ions, _publish_fields: V, E, flux, q_joule)."""
        integrals = self.system.element_integrals(self._tensor)
        mean_potential, gradient = element_means(integrals)
        self._publish_ions(integrals['measure'], mean_potential)
        self._publish_fields(integrals, gradient)
        density = integrals['dissipation']
        if self.infinite is not None:
            density = density[~(self.infinite.layer | self.infinite.outside)]
        self._energy = 0.5 * float(density.sum())   # electrostatics: J (stored_energy)
