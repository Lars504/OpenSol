"""One-sided reads of the FEM solids (triangles and tetrahedra) at the outlines between bodies (fem.outline_fields):
what separates two bodies, which outputs jump there, probes on an outline (SolidProbes), the own values of the linear
solids in the elements at the outlines (SolidOutlines). The outputs of a nonlinear solid (NonlinearSolidOutlines) are
per element but for the displacement and velocity."""
import numpy as np

from ...core.backend import to_host
from ...fem.outline_fields import OutlineFieldsMixin, node_place
from .fields import AZIMUTHAL_IMAG_FIELDS, HARMONIC_IMAG_FIELDS
from .fatigue import FATIGUE_FIELDS
from .fields3d import HARMONIC_IMAG_FIELDS_3D
from .modal_superposition import MODAL_FIELD_INFOS, modal_own_rows
from .safety import SAFETY_FIELDS
from .stress_measures import PRINCIPAL_DIRECTIONS, STRESS_MEASURES_2D, STRESS_MEASURES_3D, measure_field

# names of outline_materials: 'body' stiffness and what else is fixed per material, 'inputs' heating, swelling and
# initial stress, 'density', 'dielectric' permittivity; 'electric' is the region of the potential (it may hold elements
# without stiffness)
_BODY, _INPUTS, _DENSITY, _DIELECTRIC, _ELECTRIC = 'body', 'inputs', 'density', 'dielectric', 'electric'
_CONTINUOUS = ('u_x', 'u_y', 'u_z', 'u_abs')


def _host(array) -> np.ndarray:
    return np.array(to_host(array), dtype=np.float64)


class SolidProbes(OutlineFieldsMixin):
    """Probes of a solid on an outline. A physics clears _node_places when its mesh changes."""

    outline_smooth = {_BODY: 'element', _INPUTS: 'mesh', _DENSITY: 'element', _DIELECTRIC: 'element'}
    _node_places = None   # probe node -> node_place

    def probe_side_value(self, component, key, element, reference, read=None):
        """outline_point_value of a probe at a located point; None off the outlines."""
        return self.outline_point_value(component, key, element, reference,
                                        f"{self._label()}: the probe of '{component}'", read)

    def node_side_value(self, component, node, read=None):
        """probe_side_value at a mesh node."""
        if node not in self._node_places:
            self._node_places[node] = node_place(self.domain.mesh, node)
        return self.probe_side_value(component, node, *self._node_places[node], read)


class SolidOutlines(SolidProbes):
    """Mixin of FEMSolidCommon. The own values are taken when an output group is computed (_keep_own_values), so they
    belong to the inputs of that solve. Hooks: _outline_stiffness, _outline_expansion, _potential_region."""

    outline_own_walls = False   # the node means leave out the empty elements
    _own_dtype = np.float64     # of the own values (3D: float32, they are as large as the node fields)
    _outline_names = None       # outline_jumps, built once
    _kept_stiffness = None      # (_stiffness, _outline_stiffness() of it)

    # --- what jumps ---
    @property
    def outline_jumps(self) -> dict:
        if self._outline_names is None:
            dimensions = 3 if hasattr(self.domain.mesh, 'tets') else 2
            axes = 'xyz'[:dimensions]
            continuous = (*_CONTINUOUS, *HARMONIC_IMAG_FIELDS, *AZIMUTHAL_IMAG_FIELDS, *HARMONIC_IMAG_FIELDS_3D,
                          *(f'{rate}_{axis}' for rate in 'va' for axis in (*axes, 'abs')))
            jumps = dict.fromkeys(continuous, ())
            strained = [name for name in self.output_arrays
                        if name.startswith(('strain_', 'elastic_strain_', 'stress_'))]
            measures = STRESS_MEASURES_3D if dimensions == 3 else STRESS_MEASURES_2D
            jumps.update(dict.fromkeys((*strained, 'von_mises', 'strain_energy_density', 'pressure', 'pressure_im',
                                        *measures), (_BODY, _INPUTS)))
            jumps['kinetic_energy_density'] = (_DENSITY,)
            for name in MODAL_FIELD_INFOS[dimensions]:   # vibration modes: no input acts on them
                jumps[name] = () if '_u_' in name else (_BODY,)
            if self.piezoelectric:
                jumps.update({name: (_ELECTRIC, _BODY, _DIELECTRIC) for name in self.output_arrays
                              if name.startswith(('electric_field_', 'electric_displacement_'))})
                jumps['electric_potential'] = (_ELECTRIC,)
            self._outline_names = jumps
        return self._outline_names

    def outline_shown(self):
        return self._nodal if self._nodal or self._pending_outputs else None

    def outline_materials(self) -> tuple:
        n_elements = self.domain.n_elements
        thermal = self._output_thermal
        body, inputs = [self._stiffness_columns()], []
        if self._moduli is not None:
            body += self._host_input('outline moduli', self._modulus_columns)
        if thermal:
            # the coupled and the applied part apart: one is smooth, the other often one number per body
            heating = [change for change in self._host_input('outline heating', lambda: (
                _host(self.fields.temperature_rise), _host(self.fields.temperature_rise_ext))) if change.any()]
            if heating:
                body.append(self._host_input('outline expansion', self._outline_expansion))
            inputs += heating
            if self._swelling() is not None:
                inputs.append(self._swelling())
            if self.process_steps is not None:
                body.append(self._host_input('outline births', self.process_steps.birth_steps))
        if self._output_prestress and self._initial_stress() is not None:
            inputs.append(self._initial_stress())
        materials = {_BODY: tuple(body), _INPUTS: tuple(inputs),
                     _DENSITY: self._host_input('outline density', lambda: _host(self.domain.materials.rho))}
        voids = {'': ~np.asarray(self._solid, dtype=bool)}
        if self.piezoelectric and self._piezo_tensor is not None:
            materials[_BODY] += (self._piezo_tensor.reshape(n_elements, -1),)
            materials[_DIELECTRIC] = self._permittivity.reshape(n_elements, -1)
            voids[_ELECTRIC] = ~np.asarray(self._potential_region(), dtype=bool)
        return materials, voids

    def _stiffness_columns(self) -> np.ndarray:
        """_outline_stiffness, one array per assembly (compared by identity)."""
        if self._kept_stiffness is None or self._kept_stiffness[0] is not self._stiffness:
            columns = self._outline_stiffness()
            columns.flags.writeable = False
            self._kept_stiffness = self._stiffness, columns
        return self._kept_stiffness[1]

    def _modulus_columns(self) -> tuple:
        """The frequency-dependent and loss moduli, one array per kind."""
        moduli = self._moduli
        arrays = (moduli.loss, moduli.viscosity, moduli.bulk_viscosity, np.where(np.isfinite(moduli.bulk), moduli.bulk,
                                                                                 0.0),
                  moduli.shear_branches.reshape(len(moduli.loss), -1),
                  moduli.bulk_branches.reshape(len(moduli.loss), -1))
        return tuple(array for array in arrays if array.any())

    # --- own values ---
    def _outline_elements(self, sides) -> tuple:
        return sides.held(set(self.outline_jumps.values())), ()   # _keep_own_values gives the values

    def _keep_own_values(self, local, elements) -> None:
        """Keep the values {name: (m, n_local)} at the nodes of `elements` (sorted) for the elements at an outline."""
        _, _, values, held = self._shown_outlines()
        if not held.size:
            return
        rows = np.minimum(np.searchsorted(elements, held), len(elements) - 1)
        known = elements[rows] == held
        for name, array in local.items():
            values[name] = np.zeros((len(held), array.shape[1]), dtype=self._own_dtype)
            values[name][known] = array[rows[known]]

    def _own_rows(self, component, values) -> np.ndarray:
        if component not in values:
            if component in STRESS_MEASURES_3D:
                dimensions = 3 if hasattr(self.domain.mesh, 'tets') else 2
                values[component] = measure_field(component, dimensions, lambda name: self._own_rows(name, values))
            else:
                self._ensure_outputs((component,))
        return super()._own_rows(component, values)

    def own_values(self, component):
        if component not in MODAL_FIELD_INFOS[2] and component not in MODAL_FIELD_INFOS[3]:
            return super().own_values(component)
        sides, elements, rows = modal_own_rows(self, component)
        names = self.outline_jumps[component]
        return (sides, sides.places(names, elements), rows) if sides.own(names).any() else None

    def surface_outlines(self) -> np.ndarray:
        """Int64 solid elements at the outlines of the materials that a mode shape sees (stress, density)."""
        return self._current_sides().held({(_BODY,), (_DENSITY,)})

    def modal_outlines(self) -> tuple:
        """(OutlineSides, names) of the stresses of a superposition of modes: the bodies alone, whatever is shown."""
        return self._current_sides(), (_BODY,)


class NonlinearSolidOutlines(SolidProbes):
    """Mixin of the nonlinear solids (element_outputs: their per-element outputs, nodal_outputs)."""

    _outline_names = None

    @property
    def _outline_nodal(self) -> tuple:
        return self.nodal_outputs

    @property
    def outline_jumps(self) -> dict:
        if self._outline_names is None:
            stresses = (*self.element_outputs, *SAFETY_FIELDS, *FATIGUE_FIELDS)
            self._outline_names = {
                **dict.fromkeys(self.nodal_outputs, ()),
                **{name: (_BODY, _INPUTS) for name in stresses if name not in PRINCIPAL_DIRECTIONS}}
        return self._outline_names

    def outline_shown(self):
        return None if self._assembler is None else self._u   # replaced by every increment and restore

    def outline_materials(self) -> tuple:
        inputs = [values for values in (self._rise, self._swollen) if values is not None and values.any()]
        body = [*self._elasticity.columns(), self._law_of]
        if self._rise is not None:
            body.append(self._expansion_coefficients())
        return {_BODY: tuple(body), _INPUTS: tuple(inputs)}, ~self._solid
