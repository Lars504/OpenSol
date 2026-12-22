"""Two-way static magneto-elastic coupling through one MagnetoelasticLaw (magnetoelastic_law.py): same-mesh material
writers of coupling/definitions_magnetoelastic_law.py, magnetic -> solid (the law's stress at zero strain, -C eps_m(B),
as the solid's initial stress) and solid -> magnetic (the law's field at the solid's strain, written as a per-axis
permeability and remanence whose fixed point is H = dpsi/dB exactly).

Rules:
- The law is built at the first transfer from the coupling values and the solid's stiffness under the mask (isotropic
  youngs_modulus / poisson_ratio; 3D also the c_ij entries); one uniform stiffness per coupling (a mixed mask is
  refused, core.model_check; overridden the plain mean over its elements: one material per coupling, through
  entities). 2D solids: isotropic stiffness only (their c_ij arrays lack the anti-plane entries the law needs);
  axisymmetric: an isotropic law (a cubic one overridable: axes turning with phi).
- Both writers read per-element B (state B_x .. of magnetostatics on triangles / magnetostatics_3d on tetrahedra;
  2D: B_z = 0) and strains (state elastic_strain_xx .. and strain_xy ..; 2D plane stress: eps_zz, eps_yz, eps_xz from
  sigma_zz = sigma_yz = sigma_xz = 0 of the law, `magnetoelastic_law.expand_2d`).
- Solid -> magnetic is a chord step in B: with H* = H(eps, B_k) and the tangent N(eps, B_k) (2D: the reduced block,
  plane stress condensed) the magnetic solver gets the linear law H = nu_d (B - B_r), nu_d = diag(N) (raised by the
  factor g / CHORD_LIMIT where the Gershgorin bound g of the Jacobi-scaled N exceeds CHORD_LIMIT, so the step
  contracts), B_r = B_k - H* / nu_d: if the next solve returns B_k, its H is H* (the law exactly, shear and
  off-diagonal terms included); a flux-held field is exact after one sweep, a current-held one converges like
  Newton while N is near diagonal. An element whose N block is not positive definite (stress driving the material
  magnetically unstable) is refused, overridable while the diagonal of N is positive (the chord step needs no more).
- Transfer values are host float64 arrays (n_properties, n_masked) so the stationary loop's relaxation and Anderson
  mixing act on them."""
import numpy as np

from ...core.backend import to_host
from ...core.constants import MU0
from ...core.model_check import STRICT, model_check_of
from .magnetoelastic import _MaterialWriter
from .magnetoelastic_law import (AXISYMMETRIC, PLANE_STRAIN, PLANE_STRESS, expand_2d, isotropic_stiffness,
                                 law_from_params, pad_2d, reduce_2d)
from .materials import REMANENCE_3D_ARRAYS, SATURATION_ARRAY

CHORD_LIMIT = 1.9                 # largest eigenvalue of the Jacobi-scaled N the chord step allows (contraction < 2)
UNIFORM_TOLERANCE = 1e-6          # relative spread of the stiffness under one coupling's mask
_AXES = 'xyz'
ISOTROPIC, CUBIC = 'isotropic', 'cubic'
SYMMETRIES = (ISOTROPIC, CUBIC)


def _host(array) -> np.ndarray:
    return np.asarray(to_host(array))


def law_from_values(values, stiffness):
    """MagnetoelasticLaw of the coupling values (symmetry, magnetostriction or lambda_100 / lambda_111, euler_phi /
    _theta / _psi [deg], saturation_polarization, relative_permeability, magnetization_curve) with a (6, 6) model-axes
    stiffness."""
    symmetry = values.get('symmetry', ISOTROPIC)
    if symmetry not in SYMMETRIES:
        raise ValueError(f'magneto-elastic law: symmetry must be one of {SYMMETRIES}, got {symmetry!r}')
    common = dict(saturation_polarization=values['saturation_polarization'],
                  relative_permeability=values['relative_permeability'], stiffness=stiffness,
                  curve=values.get('magnetization_curve', 'tanh'))
    if symmetry == ISOTROPIC:
        return law_from_params(magnetostriction=values['magnetostriction'], **common)
    return law_from_params(lambda_100=values['lambda_100'], lambda_111=values['lambda_111'],
                           euler_deg=(values['euler_phi'], values['euler_theta'], values['euler_psi']), **common)


def masked_stiffness(materials, host_mask, dims, label, check=STRICT) -> np.ndarray:
    """(6, 6) model-axes stiffness of the solid material under the mask: the Lame pair of youngs_modulus /
    poisson_ratio, 3D with the c_ij entries over it (the solid's own rule). It must be uniform: refused through the
    ModelCheck `check`, overridden the plain mean over the elements (2D: of E and nu)."""
    names = set(materials.property_names())

    def masked(name):
        return _host(materials.device_array(name)).reshape(-1)[host_mask].astype(np.float64)

    young = masked('youngs_modulus') if 'youngs_modulus' in names else np.zeros(int(host_mask.sum()))
    poisson = masked('poisson_ratio') if 'poisson_ratio' in names else np.zeros_like(young)
    if not young.size:
        raise ValueError(f'{label}: its entities hold no element')
    tensor_names = [name for name in names if name[:1] == 'c' and name[1:].isdigit() and len(name) == 3]
    tensor = {name: masked(name) for name in tensor_names}
    set_entries = {name: values for name, values in tensor.items() if np.any(np.isfinite(values))}
    if dims == 2:
        if set_entries:
            raise ValueError(f'{label}: a material under it sets a stiffness tensor (c_ij); in 2D the magneto-elastic '
                             'law takes an isotropic youngs_modulus / poisson_ratio (use the 3D solid for a crystal)')
        if not (young.min() > 0.0):
            raise ValueError(f'{label}: void solid elements (youngs_modulus 0) lie under it; give its entities the '
                             'magnetostrictive material only')
        if all(_uniform(values) for values in (young, poisson)):
            return isotropic_stiffness(young[0], poisson[0])
        _refuse_mixed_stiffness(label, check)
        return isotropic_stiffness(young.mean(), poisson.mean())
    from ..mechanics.stiffness3d import element_stiffness_3d
    lame = np.where(young > 0.0, young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)), 0.0)
    shear = np.where(young > 0.0, young / (2.0 * (1.0 + poisson)), 0.0)
    matrix = element_stiffness_3d(lame, shear, set_entries).matrix
    if not matrix[:, 0, 0].min() > 0.0:
        raise ValueError(f'{label}: void solid elements lie under it; give its entities the magnetostrictive material '
                         'only')
    scale = float(np.abs(matrix).max())
    if float(np.abs(matrix - matrix[0]).max()) > UNIFORM_TOLERANCE * scale:
        _refuse_mixed_stiffness(label, check)
        return matrix.mean(axis=0)
    return matrix[0].copy()


def _uniform(values) -> bool:
    spread = float(values.max() - values.min())
    return spread <= UNIFORM_TOLERANCE * max(abs(float(values.max())), abs(float(values.min())), 1e-300)


def _refuse_mixed_stiffness(label, check):
    check.refuse(f'{label}: the solid stiffness differs between the elements under it; give each material its own '
                 'coupling (entities)',
                 'the magneto-elastic law takes the mean stiffness of those elements while the solid keeps its own: '
                 'the magnetostrictive stress and the effect of stress on the field are off by the ratio of the two')


def solid_reduction(solid, label):
    """magnetoelastic_law reduction kind of a 2D FEM solid (ValueError for generalized plane strain)."""
    if bool(getattr(solid, 'axisymmetric', False)):
        return AXISYMMETRIC
    kind = getattr(solid, 'out_of_plane', PLANE_STRAIN)
    if kind not in (PLANE_STRAIN, PLANE_STRESS):
        raise ValueError(f'{label}: the solid runs {kind}; the magneto-elastic law couples plane_strain, plane_stress '
                         'or axisymmetric solids')
    return kind


def element_flux(magnetic, host_mask, label) -> np.ndarray:
    """Host float64 (n_masked, 3) element B of a magnetostatic solver's state (2D: B_z = 0)."""
    state = magnetic.state()
    names = [name for name in ('B_x', 'B_y', 'B_z') if name in state]
    if names[:2] != ['B_x', 'B_y']:
        raise TypeError(f"{label}: magnetic physics '{magnetic.name}' has no element B_x / B_y state")
    flux = np.zeros((int(host_mask.sum()), 3))
    for axis, name in enumerate(names):
        flux[:, axis] = _host(state[name]).reshape(-1)[host_mask]
    return flux


def element_strain(solid, host_mask, dims, law, flux, label):
    """(host float64 (n_masked, 6) elastic strain with engineering shear, reduction kind or None in 3D) of a FEM solid's
    state; 2D plane stress completes eps_zz, eps_yz, eps_xz from the law (sigma_o = 0 at B)."""
    state = solid.state()

    def masked(name):
        return _host(state[name]).reshape(-1)[host_mask].astype(np.float64)

    if dims == 3:
        strain = np.stack([masked('elastic_strain_xx'), masked('elastic_strain_yy'), masked('elastic_strain_zz'),
                           2.0 * masked('strain_yz'), 2.0 * masked('strain_xz'), 2.0 * masked('strain_xy')], axis=1)
        return strain, None
    kind = solid_reduction(solid, label)
    reduced = np.stack([masked('elastic_strain_xx'), masked('elastic_strain_yy'),
                        np.zeros(flux.shape[0]) if kind == PLANE_STRESS else masked('elastic_strain_zz'),
                        2.0 * masked('strain_xy')], axis=1)
    if kind != PLANE_STRESS:
        return pad_2d(reduced, flux[:, :2])[0], kind
    padded, _ = pad_2d(reduced, flux[:, :2])
    return expand_2d(kind, reduced, flux[:, :2], law.stiffness, law.stress(padded, flux))[0], kind


_CUBIC_RING_CONSEQUENCE = (
    'the crystal axes follow r, z and phi around the ring (a radial texture, not one crystal), and the twisting shear '
    'stress of a rotated crystal is left out')


class _LawWriter(_MaterialWriter):
    """_MaterialWriter whose transfer value is one host float64 (n_properties, n_masked) array (relaxation / Anderson
    of the stationary loop act on arrays) and whose law is built at the first transfer."""

    def __init__(self, name, materials, mask, properties, target, source_fields, values, dims, every,
                 after_source_step):
        super().__init__(name, materials, mask, properties, target, source_fields, every, after_source_step)
        self.values = dict(values)
        self.dims = int(dims)
        self._law = None

    def label(self):
        return f"coupling '{self.name}'"

    def law(self, solid_materials, check=STRICT):
        if self._law is None:
            stiffness = masked_stiffness(solid_materials, self._host_mask, self.dims, self.label(), check)
            law = law_from_values(self.values, stiffness)
            self._law = law
        return self._law

    def check_geometry(self, magnetic, solid):
        if self.dims == 2 and bool(getattr(magnetic, 'axisymmetric', False)) != bool(getattr(solid, 'axisymmetric',
                                                                                              False)):
            raise ValueError(f'{self.label()}: the magnetic and solid physics must both be planar or both axisymmetric')
        if self.dims == 2 and bool(getattr(solid, 'axisymmetric', False)) and not self._law.isotropic:
            model_check_of(magnetic.domain).refuse(
                f'{self.label()}: an axisymmetric model needs an isotropic law (symmetry isotropic and an isotropic '
                'solid)', _CUBIC_RING_CONSEQUENCE)

    def write(self, physics_by_name, value):
        rows = np.asarray(to_host(value), dtype=np.float64).reshape(len(self.properties), -1)
        super().write(physics_by_name, dict(zip(self.properties, rows)))


class MagnetoelasticStress(_LawWriter):
    """Magnetic -> FEM solid: initial stress sigma(0, B) = -C eps_m(B) of the law (2D: reduced; plane stress
    condensed) plus the material's own initial stress, under the mask."""

    def __init__(self, name, materials, mask, source, target, values, dims, every, after_source_step):
        from ..mechanics.materials import PRESTRESS_ARRAYS, PRESTRESS_ARRAYS_3D
        properties = PRESTRESS_ARRAYS_3D if dims == 3 else PRESTRESS_ARRAYS
        super().__init__(name, materials, mask, properties, target, {(source, 'B_abs')}, values, dims, every,
                         after_source_step)
        self.source = source

    def transfer_value(self, physics_by_name):
        magnetic, solid = physics_by_name[self.source], physics_by_name[self.target]
        law = self.law(self.materials, model_check_of(magnetic.domain))
        self.check_geometry(magnetic, solid)
        flux = element_flux(magnetic, self._host_mask, self.label())
        stress = law.stress(np.zeros((flux.shape[0], 6)), flux)
        base = self.base()
        if self.dims == 3:   # PRESTRESS_ARRAYS_3D = the Voigt order
            return np.stack([base[prop] + stress[:, k] for k, prop in enumerate(self.properties)])
        kind = solid_reduction(solid, self.label())
        reduced = reduce_2d(kind, law.stiffness, stress=stress)[3]   # (xx, yy, zz, xy)
        columns = {'initial_stress_xx': 0, 'initial_stress_yy': 1, 'initial_stress_zz': 2, 'initial_stress_xy': 3}
        return np.stack([base[prop] + reduced[:, columns[prop]] for prop in self.properties])


class MagnetoelasticPermeability(_LawWriter):
    """FEM solid -> magnetostatics: per-axis mu_dc and remanence of the chord step about the law's field (module
    header) under the mask; reads the magnetic physics' own B (a loop-back the stationary study iterates)."""

    def __init__(self, name, materials, mask, source, target, values, dims, every, after_source_step):
        permeability = tuple(f'mu_dc_{axis}{axis}' for axis in _AXES[:dims])
        remanence = REMANENCE_3D_ARRAYS[:dims]
        super().__init__(name, materials, mask, permeability + remanence, target,
                         {(source, 'strain_xx'), (target, 'B_abs')}, values, dims, every, after_source_step)
        for prop in materials.property_names():
            if prop == SATURATION_ARRAY or prop.startswith('ja_'):
                found = _host(materials.device_array(prop)).reshape(-1)[self._host_mask]
                if np.any(np.isfinite(found) & (found != 0.0)):
                    raise ValueError(f'{self.label()}: a saturating or hysteretic material ({prop}) lies under it; '
                                     'the magneto-elastic law carries its own saturation (saturation_polarization of '
                                     'the coupling)')
        self.source = source

    def transfer_value(self, physics_by_name):
        solid, magnetic = physics_by_name[self.source], physics_by_name[self.target]
        check = model_check_of(magnetic.domain)
        law = self.law(self.materials, check)
        self.check_geometry(magnetic, solid)
        dims = self.dims
        flux = element_flux(magnetic, self._host_mask, self.label())
        strain, kind = element_strain(solid, self._host_mask, dims, law, flux, self.label())
        field = law.field(strain, flux)[:, :dims]
        C, G, N = law.tangents(strain, flux)
        if dims == 2:
            N = reduce_2d(kind, C, coupling=G, reluctivity=N)[2]
        diagonal = np.einsum('nii->ni', N).copy()
        unstable = ~(diagonal > 0.0).all(axis=1)
        if dims == 2:
            unstable |= N[:, 0, 0] * N[:, 1, 1] - N[:, 0, 1] * N[:, 1, 0] <= 0.0
        else:
            unstable |= law.unstable_items(strain, flux)
        if unstable.any():
            message = (f'{self.label()}: in {int(unstable.sum())} element(s) the stress makes the magnetic response '
                       'unstable (dH/dB not positive definite: the magnetisation would turn across the stress); lower '
                       'the load or the magnetostriction')
            if not (diagonal > 0.0).all():
                raise ValueError(f'{message} (a negative slope along an axis: no permeability to write)')
            check.refuse(message, 'the iteration goes on with the positive slopes along the axes: it may not converge, '
                                  'and a state it finds can be an unstable equilibrium the real magnetisation leaves',
                         key=f'{self.label()}: unstable magnetic response')
        root = np.sqrt(diagonal)
        scaled = np.abs(N) / (root[:, :, None] * root[:, None, :])
        bound = scaled.sum(axis=2).max(axis=1)   # 1 + the largest off-diagonal row sum (Gershgorin)
        reluctivity = diagonal * np.maximum(1.0, bound / CHORD_LIMIT)[:, None]
        permeability = 1.0 / (MU0 * reluctivity)
        remanence = flux[:, :dims] - field / reluctivity
        return np.concatenate([permeability.T, remanence.T], axis=0)
