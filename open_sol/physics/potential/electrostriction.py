"""Electrostriction of a FEM solid in the field of an electrostatics physics on the same mesh (coupling
electrostatics_solid_electrostriction): the strain quadratic in E and, on request, the Maxwell stress inside the
dielectric, written as the solid's initial stress; numpy, no cupy.

Law (model axes x, y, z; axisymmetric r, z, hoop), E the element-centroid field of the last electrostatics solve:
    S_ii = M11 E_i^2 + M12 (E_j^2 + E_k^2),   S_ij = M44 E_i E_j  (tensor shear strain; isotropic M44 = M11 - M12).
The solid balances the TOTAL stress sigma = C : (strain - S) + T_in: electrostatic_solid_force and
pde_solid_electrostatic_force load its surface with the field-side Maxwell stress T_out . n alone, never with a jump
T_out - T_in, so
- coefficient 'free_sample': M is the strain of a sample free of loads between its electrodes (sigma = 0), as
  dilatometers and interferometers give it. It contains the strain -C^-1 : T_in of the electrodes' attraction, T_in is
  not added again (initial stress -C : S) and the surface force couplings count nothing twice.
- coefficient 'without_maxwell_stress': M is the material effect alone (from d eps / d stress, or computed); the initial
  stress is -C : S + T_in, T_in = E D - (E . D) / 2 I, D = eps0 eps_dc E. With M = 0 this is the dielectric elastomer
  actuator: thickness strain -eps E^2 (1 + 2 nu) / (2 Y), transverse eps E^2 / (2 Y).
Plane stress: sigma_zz = 0 is condensed out (sigma0_xx - c13 / c33 sigma0_zz, likewise yy). One-way: the permittivity
does not follow the strain."""
import numpy as np

from ..magnetic.magnetoelastic import _host, _MaterialWriter

FREE_SAMPLE, WITHOUT_MAXWELL = 'free_sample', 'without_maxwell_stress'
COEFFICIENT_MEANINGS = (FREE_SAMPLE, WITHOUT_MAXWELL)
_VOIGT_3D = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))   # = physics.mechanics.materials.PRESTRESS_ARRAYS_3D
_ANISOTROPY = 1e-6   # |E x D| above this share of max |E . D|: the dielectric torque has no symmetric stress


def electrostrictive_strain(field, m11, m12, m44) -> np.ndarray:
    """(n, 6) Voigt strain (xx, yy, zz, yz, xz, xy; engineering shear 2 S_ij) of the field (n, 3) [V/m]."""
    squares = field * field
    total = squares.sum(axis=1, keepdims=True)
    strain = np.empty((field.shape[0], 6))
    strain[:, :3] = (m11 - m12) * squares + m12 * total
    for column, (i, j) in enumerate(_VOIGT_3D[3:], start=3):
        strain[:, column] = 2.0 * m44 * field[:, i] * field[:, j]
    return strain


def maxwell_stress(field, flux, label) -> np.ndarray:
    """(n, 6) Voigt T = E D - (E . D) / 2 I [Pa] of (n, 3) E and D; ValueError where D is not parallel to E."""
    energy = np.einsum('ni,ni->n', field, flux)
    torque = np.abs(np.cross(field, flux)).max(initial=0.0)
    if torque > _ANISOTROPY * np.abs(energy).max(initial=0.0):
        raise ValueError(f"{label}: coefficient '{WITHOUT_MAXWELL}' needs an isotropic permittivity (D parallel to E; "
                         f"an anisotropic one also twists the material): use the measured coefficient '{FREE_SAMPLE}'")
    stress = np.stack([field[:, i] * flux[:, j] for i, j in _VOIGT_3D], axis=1)
    stress[:, :3] -= 0.5 * energy[:, None]
    return stress


class ElectrostrictionStress(_MaterialWriter):
    """Electrostatics -> FEM solid: the initial stress of the module header plus the material's own one, under the
    mask. Transfer value: host float64 (n_properties, n_masked), which a stationary loop can relax and mix."""

    def __init__(self, name, materials, mask, source, target, coefficients, meaning, dims, every, after_source_step):
        from ..mechanics.materials import PRESTRESS_ARRAYS, PRESTRESS_ARRAYS_3D

        if meaning not in COEFFICIENT_MEANINGS:
            raise ValueError(f"coupling '{name}': coefficient must be one of {COEFFICIENT_MEANINGS}, got {meaning!r}")
        properties = PRESTRESS_ARRAYS_3D if dims == 3 else PRESTRESS_ARRAYS
        super().__init__(name, materials, mask, properties, target,
                         {(source, axis) for axis in ('E_x', 'E_y', 'E_z')[:dims]}, every, after_source_step)
        self.initial_transfer = True   # runner.start: a solid with inertia feels the stress from its first step on
        self.source = source
        self.coefficients = tuple(float(value) for value in coefficients)   # M11, M12, M44 [m^2/V^2]
        self.meaning = meaning
        self.dims = int(dims)
        if not np.isfinite(self.coefficients).all():
            raise ValueError(f'{self._label()}: the coefficients must be finite, got {self.coefficients}')

    def _label(self):
        return f"coupling '{self.name}'"

    def _masked(self, prop):
        return _host(self.materials.device_array(prop)).reshape(-1)[self._host_mask].astype(np.float64)

    def stiffness(self):
        """(n_masked, 6, 6) model-axes stiffness: youngs_modulus / poisson_ratio, in 3D with the c_ij entries over them
        (0 on void elements); ValueError for moduli this coupling cannot read."""
        from ..mechanics.materials import MODULUS_ARRAYS
        from ..mechanics.stiffness3d import element_stiffness_3d

        names = self.materials.property_names()
        entries = {name: self._masked(name) for name in names
                   if len(name) == 3 and name[0] == 'c' and name[1:].isdigit()}
        entries = {name: values for name, values in entries.items() if np.isfinite(values).any()}
        if self.dims == 2 and any((values[np.isfinite(values)] != 0.0).any() for values in entries.values()):
            raise ValueError(f'{self._label()}: a material under it sets a stiffness tensor (c_ij), which lacks the '
                             'out-of-plane entries in 2D: give youngs_modulus / poisson_ratio, or use the 3D solid')
        for name in MODULUS_ARRAYS:
            if name in names and (np.nan_to_num(self._masked(name)) != 0.0).any():
                raise ValueError(f'{self._label()}: a material under it sets {name}; give its stiffness as '
                                 'youngs_modulus / poisson_ratio')
        young, poisson = self._masked('youngs_modulus'), self._masked('poisson_ratio')
        solid = young > 0.0
        lame = np.zeros_like(young)
        lame[solid] = (young * poisson)[solid] / ((1.0 + poisson) * (1.0 - 2.0 * poisson))[solid]
        shear = np.where(solid, young / (2.0 * (1.0 + poisson)), 0.0)
        return element_stiffness_3d(lame, shear, entries if self.dims == 3 else {}).matrix

    def _check_solid(self, electric, solid):
        from ..mechanics.solver import GENERALIZED_PLANE_STRAIN

        if getattr(electric, 'kind', None) != 'electrostatics':
            raise ValueError(f'{self._label()}: the source must be an electrostatics physics')
        if getattr(solid, 'piezoelectric', False):
            raise ValueError(f'{self._label()}: the piezoelectric solid solves its own potential; the electrostriction '
                             'of another physics\' field is not added to it')
        if self.dims == 2:
            if bool(electric.axisymmetric) != bool(getattr(solid, 'axisymmetric', False)):
                raise ValueError(f'{self._label()}: both physics must be planar or both axisymmetric')
            if getattr(solid, 'out_of_plane', None) == GENERALIZED_PLANE_STRAIN and not electric.axisymmetric:
                raise ValueError(f'{self._label()}: generalized plane strain takes no initial stress (use '
                                 'plane_strain, plane_stress or axisymmetric)')

    def initial_stress(self, electric, stiffness) -> np.ndarray:
        """(n_masked, 6) Voigt sigma0 [Pa] of the last electrostatics solve, before a plane-stress condensation."""
        state = electric.state()
        field = np.zeros((int(self._host_mask.sum()), 3))
        for axis, name in enumerate(('E_x', 'E_y', 'E_z')[:self.dims]):
            field[:, axis] = _host(state[name]).reshape(-1)[self._host_mask]
        if not np.isfinite(field).all():
            raise FloatingPointError(f'{self._label()}: the electric field is not finite')
        stress = -np.einsum('nij,nj->ni', stiffness, electrostrictive_strain(field, *self.coefficients))
        if self.meaning == WITHOUT_MAXWELL:
            tensor = electric.operator_tensor()   # eps0 eps_dc (n_elements, d, d)
            if tensor is None:
                return stress   # not solved yet: E = 0
            flux = np.zeros_like(field)
            flux[:, :self.dims] = np.einsum('nij,nj->ni', np.asarray(tensor)[self._host_mask], field[:, :self.dims])
            solid = stiffness[:, 0, 0] > 0.0
            stress[solid] += maxwell_stress(field[solid], flux[solid], self._label())
        return stress

    def transfer_value(self, physics_by_name):
        from ..mechanics.solver import PLANE_STRESS

        electric, solid = physics_by_name[self.source], physics_by_name[self.target]
        self._check_solid(electric, solid)
        stiffness = self.stiffness()   # every transfer: the moduli may follow a temperature
        stress = self.initial_stress(electric, stiffness)
        columns = dict(zip(('xx', 'yy', 'zz', 'yz', 'xz', 'xy'), stress.T))
        if self.dims == 2 and not electric.axisymmetric and solid.out_of_plane == PLANE_STRESS:
            c33 = stiffness[:, 2, 2]
            ratio = np.divide(stiffness[:, 0, 2], c33, out=np.zeros_like(c33), where=c33 > 0.0)
            for name in ('xx', 'yy'):
                columns[name] = columns[name] - ratio * columns['zz']
            columns['zz'] = np.zeros_like(c33)
        base = self.base()
        return np.stack([base[prop] + columns[prop[-2:]] for prop in self.properties])

    def write(self, physics_by_name, value):
        super().write(physics_by_name, dict(zip(self.properties, np.asarray(_host(value), dtype=np.float64))))
