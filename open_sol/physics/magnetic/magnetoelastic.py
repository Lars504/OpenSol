"""Magneto-elastic transforms of coupling/definitions_magnetoelastic.py: the total magnetic force density as the
divergence of the Maxwell stress (J x B and the magnetisation force on permeable and magnetised material in one),
the magnetostrictive strain as an initial stress of a FEM solid, and the stress-dependent permeability (inverse
magnetostriction, Villari effect) of a linear magnetic material.

Rules:
- Force density: the face scheme of core.maxwell_stress with (F, G) = (H, B) and vacuum constant mu0 (stress tensor
  T_ij = H_i B_j - 1/2 delta_ij H . B, time-harmonic peak phasors time-averaged; face value from the more vacuum-like
  side, |B - mu0 H| / |B| smaller; axisymmetric hoop term), so the force summed over a body surrounded by vacuum is
  exactly the vacuum Maxwell stress integrated over its outer faces. On a thin_gap (parts drawn touching) each side
  gets the gap's own stress (StressFaces.set_gaps), so the pull across it loads both parts.
- B and H come from the model.solver_hooks.MagneticStressSolver hook when the solver has it (2 in-plane / (r, z)
  components: magnetic_fields_ac on both meshes, magnetic_fields_transient; 3: magnetic_fields_ac_3d,
  magnetic_fields_transient_3d, magnetostatics_3d on tetrahedra), else from the solver's `fields` B_x .. / H_x ..
  (magnetostatics on both meshes, magnetostatics_3d on the tensor grid); else TypeError. H is the solver's own constitutive H of that state (saturation curves, Jiles-Atherton,
  remanence, effective_curve nu_eff, the small-signal tensor, mu_dc_loss), never rebuilt from mu_dc here.
- Magnetostriction: isotropic quadratic law eps = 3/2 lambda_s / Ms^2 (M M - |M|^2 / 3 I), M = B / mu0 - H, |M|
  clamped to Ms = J_s / mu0 (time-harmonic: M M -> 1/2 Re(M M*), the static part of the 2 omega strain). Written as
  the initial stress sigma0 = -C eps of an isotropic solid (2 G eps; plane stress the reduced in-plane stiffness),
  added to the initial stress the material itself sets (read once at the first write).
- Villari: effective field H_sigma,i = 3 lambda_s sigma'_ii M_i / (mu0 Ms^2) (sigma' the deviatoric stress), the
  derivative of the same magneto-elastic energy, so chi_ii = chi0_ii / (1 - 3 chi0_ii lambda_s sigma'_ii mu0 / J_s^2)
  per axis of the diagonal permeability (shear stress has no diagonal image and is not represented); chi0 = the
  material's mu_dc - 1 (read once at the first write). A denominator below VILLARI_MIN_DENOMINATOR is refused
  (core.model_check; overridden down to 0: mu grows without bound), at or below 0 (mu infinite or negative) always."""
import numpy as np

from ...core.backend import array_module_of, to_host
from ...core.constants import DTYPE, MU0
from ...core.maxwell_stress import StressFaces, grid_force, mesh_force
from ...core.model_check import model_check_of
from ...model.solver_hooks import MagneticStressSolver
from .materials import SATURATION_ARRAY

VILLARI_MIN_DENOMINATOR = 0.05   # 1 - 3 chi0 lambda_s sigma' mu0 / J_s^2 below this: the linearised model breaks down
_AXES = 'xyz'


# ---- B and H of a magnetic solver ----
def stress_fields(magnetic):
    """(B, H, dims): tuples of per-item arrays (the field shape: full grid or (n_elements,)) of the latest solve,
    real instantaneous or complex peak phasors, and the number of in-plane / spatial components (2 or 3)."""
    if isinstance(magnetic, MagneticStressSolver):
        B, H = magnetic.magnetic_stress_fields()
        if len(B) != len(H) or len(B) not in (2, 3):
            raise ValueError(f"magnetic physics '{magnetic.name}': magnetic_stress_fields() must return two or three B "
                             f'and as many H components, got {len(B)} and {len(H)}')
        return tuple(B), tuple(H), len(B)
    fields = getattr(magnetic, 'fields', None)
    if fields is not None and getattr(fields, 'H_x', None) is not None and getattr(fields, 'B_x', None) is not None:
        names = ('x', 'y', 'z') if getattr(fields, 'B_z', None) is not None else ('x', 'y')
        return (tuple(getattr(fields, f'B_{axis}') for axis in names),
                tuple(getattr(fields, f'H_{axis}') for axis in names), len(names))
    raise TypeError(f"magnetic physics '{magnetic.name}' ({type(magnetic).__name__}) exposes no B / H components "
                    '(magnetic_stress_fields() or fields B_x / H_x): it cannot drive a magneto-elastic coupling')


class MaxwellForceDensity:
    """The (f_x, f_y[, f_z]) of the last magnetic solve as float32 arrays of the field shape (recomputed when
    magnetic.n_solves, else (n_steps, time), moved; every call when the solver has neither)."""

    def __init__(self, dims):
        self.dims = int(dims)
        self.values = None
        self._revision = None
        self._geometry = None

    def update(self, magnetic):
        revision = getattr(magnetic, 'n_solves', None)
        if revision is None and getattr(magnetic, 'n_steps', None) is not None:   # time steppers: step count and time
            revision = (magnetic.n_steps, getattr(magnetic, 'time', None))
        if self.values is not None and revision is not None and revision == self._revision:
            return
        B, H, d = stress_fields(magnetic)
        if d < self.dims:
            raise ValueError(f"magnetic physics '{magnetic.name}' gives {d} field components, the coupling needs "
                             f'{self.dims}')
        B, H = B[:self.dims], H[:self.dims]
        axisymmetric = bool(getattr(magnetic, 'axisymmetric', False))
        mesh = getattr(magnetic.domain, 'mesh', None)
        if mesh is None:
            force = grid_force(magnetic.domain, B, H, self.dims, axisymmetric, vacuum=MU0)
        else:
            if self._geometry is None:
                from .thin_layers import gap_stress_faces
                geometry = StressFaces(mesh, axisymmetric)
                gaps = gap_stress_faces(magnetic)
                if gaps is not None:
                    geometry.set_gaps(*gaps)
                refuse_bodies = getattr(magnetic, 'refuse_exterior_bodies', None)   # beside a BEM exterior
                if refuse_bodies is not None:
                    refuse_bodies()
                self._geometry = geometry
            force = mesh_force(self._geometry, B, H, self.dims, vacuum=MU0)
        xp = array_module_of(B[0])
        self.values = tuple(xp.asarray(component, dtype=DTYPE).reshape(B[0].shape) for component in force)
        self._revision = revision


def make_maxwell_force_transforms(dims):
    """(transform per axis) of the 'sum' body-force terms, sharing one MaxwellForceDensity."""
    density = MaxwellForceDensity(dims)

    def component(axis):
        def force(B_abs, magnetic, solid):
            density.update(magnetic)
            return density.values[axis]
        return force
    return tuple(component(axis) for axis in range(dims))


# ---- magnetostriction and the Villari effect (same-mesh material writers) ----
def _host(array) -> np.ndarray:
    return np.asarray(to_host(array))


def magnetisation_tensor(B, H, saturation_polarization):
    """Host float64 (3, 3, n) M M (time-harmonic: 1/2 Re(M M*)) of M = B / mu0 - H, scaled so that its trace stays
    <= Ms^2 (Ms = J_s / mu0); 2D fields: the out-of-plane / hoop component is 0."""
    M = [_host(b) / MU0 - _host(h) for b, h in zip(B, H)]
    n = M[0].size
    M = [component.reshape(-1) for component in M] + [np.zeros(n)] * (3 - len(M))
    Q = np.empty((3, 3, n))
    for i in range(3):
        for j in range(3):
            Q[i, j] = (0.5 * (M[i] * np.conj(M[j])).real if np.iscomplexobj(M[i]) or np.iscomplexobj(M[j])
                       else M[i] * M[j])
    ms2 = (float(saturation_polarization) / MU0) ** 2
    trace = Q[0, 0] + Q[1, 1] + Q[2, 2]
    Q *= np.where(trace > ms2, ms2 / np.maximum(trace, 1e-300), 1.0)
    return Q, ms2


def magnetostrictive_strain(B, H, magnetostriction, saturation_polarization):
    """Host float64 (3, 3, n) eps = 3/2 lambda_s / Ms^2 (M M - tr / 3 I) (tensor shear components, not engineering)."""
    Q, ms2 = magnetisation_tensor(B, H, saturation_polarization)
    trace = Q[0, 0] + Q[1, 1] + Q[2, 2]
    for i in range(3):
        Q[i, i] -= trace / 3.0
    return 1.5 * float(magnetostriction) / ms2 * Q


class _MaterialWriter:
    """Coupling-protocol base of a same-mesh writer of MaterialGrid arrays under a mask (base values read once, at the
    first write; the target's materials_changed told the written names)."""

    def __init__(self, name, materials, mask, properties, target, source_fields, every, after_source_step):
        missing = [prop for prop in properties if prop not in materials.property_names()]
        if missing:
            raise ValueError(f"coupling '{name}': the mesh holds no material arrays {missing} (allocated for the "
                             'coupling target type only)')
        self.name = name
        self.materials = materials
        self.mask = mask
        self.properties = tuple(properties)
        self.target = target
        self.source_fields = frozenset(source_fields)
        self.every = int(every)
        self.after_source_step = bool(after_source_step)
        self._host_mask = _host(mask).reshape(-1).astype(bool)
        self._base = None
        self._source_physics = tuple(sorted({physics for physics, _ in self.source_fields}))
        self._applied_revision = None

    def base(self):
        """{property: host float64 values under the mask} of the material before the first write."""
        if self._base is None:
            self._base = {prop: _host(self.materials.device_array(prop)).reshape(-1)[self._host_mask]
                          .astype(np.float64) for prop in self.properties}
        return self._base

    def apply(self, physics_by_name):
        from ...coupling.coupling_term import state_revisions

        revision = state_revisions(physics_by_name, self._source_physics)
        if revision is None or revision != self._applied_revision:
            self.apply_now(physics_by_name)

    def apply_now(self, physics_by_name):
        from ...coupling.coupling_term import state_revisions

        self._applied_revision = state_revisions(physics_by_name, self._source_physics)
        value = self.transfer_value(physics_by_name)
        if value is not None:
            self.write(physics_by_name, value)

    def flush(self, physics_by_name):
        self.apply_now(physics_by_name)

    def write(self, physics_by_name, value):
        """value: {property: host values under the mask}."""
        xp = self.materials.backend.xp
        for prop in self.properties:
            full = np.array(_host(self.materials.device_array(prop)), dtype=np.float64).reshape(-1)
            full[self._host_mask] = value[prop]
            self.materials.assign(prop, None, xp.asarray(full.reshape(self.materials.shape), dtype=DTYPE))
        hook = getattr(physics_by_name[self.target], 'materials_changed', None)
        if hook is not None:
            hook(frozenset(self.properties))


class MagnetostrictionStress(_MaterialWriter):
    """Magnetic -> FEM solid: the initial stress -C eps_ms (+ the material's own initial stress) under the mask."""

    def __init__(self, name, materials, mask, source, target, magnetostriction, saturation_polarization, dims,
                 every, after_source_step):
        from ..mechanics.materials import PRESTRESS_ARRAYS, PRESTRESS_ARRAYS_3D

        properties = PRESTRESS_ARRAYS_3D if dims == 3 else PRESTRESS_ARRAYS
        super().__init__(name, materials, mask, properties, target, {(source, 'B_abs')}, every, after_source_step)
        self.initial_transfer = True   # runner.start: a solid with inertia feels the stress from its first step on
        self.source = source
        self.dims = int(dims)
        self.magnetostriction = float(magnetostriction)
        self.saturation_polarization = float(saturation_polarization)
        anisotropic = [prop for prop in materials.property_names() if prop[:1] == 'c' and prop[1:].isdigit()]
        if anisotropic:
            values = np.concatenate([_host(materials.device_array(prop)).reshape(-1)[self._host_mask]
                                     for prop in anisotropic])
            if np.any(np.isfinite(values) & (values != 0.0)):
                raise ValueError(f"coupling '{name}': a material under it sets a stiffness tensor (c_ij); the "
                                 'magnetostrictive stress needs isotropic youngs_modulus / poisson_ratio')

    def transfer_value(self, physics_by_name):
        from ..mechanics.solver import GENERALIZED_PLANE_STRAIN, PLANE_STRESS

        magnetic, solid = physics_by_name[self.source], physics_by_name[self.target]
        B, H, _ = stress_fields(magnetic)
        if self.dims == 2 and bool(getattr(magnetic, 'axisymmetric', False)) != bool(getattr(solid, 'axisymmetric',
                                                                                              False)):
            raise ValueError(f"coupling '{self.name}': the magnetic and solid physics must both be planar or both "
                             'axisymmetric')
        eps = magnetostrictive_strain(B, H, self.magnetostriction, self.saturation_polarization)[:, :, self._host_mask]
        young = _host(self.materials.device_array('youngs_modulus')).reshape(-1)[self._host_mask].astype(np.float64)
        poisson = _host(self.materials.device_array('poisson_ratio')).reshape(-1)[self._host_mask].astype(np.float64)
        shear = young / (2.0 * (1.0 + poisson))
        base = self.base()
        if self.dims == 3:
            pairs = {'initial_stress_xx': (0, 0), 'initial_stress_yy': (1, 1), 'initial_stress_zz': (2, 2),
                     'initial_stress_yz': (1, 2), 'initial_stress_xz': (0, 2), 'initial_stress_xy': (0, 1)}
            return {prop: base[prop] - 2.0 * shear * eps[i, j] for prop, (i, j) in pairs.items()}
        out_of_plane = getattr(solid, 'out_of_plane', None)
        if out_of_plane == GENERALIZED_PLANE_STRAIN:
            raise ValueError(f"coupling '{self.name}': generalized plane strain takes no initial stress (use "
                             'plane_strain, plane_stress or axisymmetric)')
        if out_of_plane == PLANE_STRESS and not getattr(solid, 'axisymmetric', False):
            plane = young / (1.0 - poisson ** 2)
            return {'initial_stress_xx': base['initial_stress_xx'] - plane * (eps[0, 0] + poisson * eps[1, 1]),
                    'initial_stress_yy': base['initial_stress_yy'] - plane * (eps[1, 1] + poisson * eps[0, 0]),
                    'initial_stress_xy': base['initial_stress_xy'] - 2.0 * shear * eps[0, 1],
                    'initial_stress_zz': base['initial_stress_zz']}
        # plane strain / axisymmetric (zz = the out-of-plane / hoop component; M has none: eps_zz = -tr / 3 part)
        return {'initial_stress_xx': base['initial_stress_xx'] - 2.0 * shear * eps[0, 0],
                'initial_stress_yy': base['initial_stress_yy'] - 2.0 * shear * eps[1, 1],
                'initial_stress_xy': base['initial_stress_xy'] - 2.0 * shear * eps[0, 1],
                'initial_stress_zz': base['initial_stress_zz'] - 2.0 * shear * eps[2, 2]}


class VillariPermeability(_MaterialWriter):
    """FEM solid -> magnetic: mu_dc_ii = 1 + chi0_ii / (1 - 3 chi0_ii lambda_s sigma'_ii mu0 / J_s^2) under the mask."""

    def __init__(self, name, materials, mask, source, target, magnetostriction, saturation_polarization, dims,
                 every, after_source_step):
        properties = tuple(f'mu_dc_{axis}{axis}' for axis in _AXES[:dims])
        stresses = ('stress_xx', 'stress_yy', 'stress_zz')
        super().__init__(name, materials, mask, properties, target, {(source, field) for field in stresses}, every,
                         after_source_step)
        for prop in materials.property_names():
            if prop == SATURATION_ARRAY or prop.startswith('ja_'):
                values = _host(materials.device_array(prop)).reshape(-1)[self._host_mask]
                if np.any(np.isfinite(values) & (values != 0.0)):
                    raise ValueError(f"coupling '{name}': a saturating or hysteretic material ({prop}) lies under it; "
                                     'the stress-dependent permeability is a model of linear materials')
        self.source = source
        self.dims = int(dims)
        self.factor = 3.0 * float(magnetostriction) * MU0 / float(saturation_polarization) ** 2

    def transfer_value(self, physics_by_name):
        state = physics_by_name[self.source].state()
        sigma = [_host(state[f'stress_{axis}{axis}']).reshape(-1)[self._host_mask].astype(np.float64)
                 for axis in 'xyz']
        mean = (sigma[0] + sigma[1] + sigma[2]) / 3.0
        base = self.base()
        value = {}
        for axis, prop in zip(range(self.dims), self.properties):
            chi0 = base[prop] - 1.0
            denominator = 1.0 - chi0 * self.factor * (sigma[axis] - mean)
            worst = float(denominator.min()) if denominator.size else 1.0
            if not worst >= VILLARI_MIN_DENOMINATOR:
                message = (f"coupling '{self.name}': the stress drives the linearised permeability model past its "
                           f"range (1 - 3 chi0 lambda_s sigma' mu0 / J_s^2 = {worst:.3g} along {_AXES[axis]}); the "
                           'material would saturate')
                if not worst > 0.0:
                    raise ValueError(f'{message} (at or below 0 the model has no permeability)')
                model_check_of(physics_by_name[self.target].domain).refuse(
                    message, 'the linearised law gives a very large mu_dc there, which a real material does not reach: '
                             'the field and flux in and around those elements are too large',
                    key=f"coupling '{self.name}': permeability range along {_AXES[axis]}")
            value[prop] = 1.0 + chi0 / denominator
        return value
