"""Magneto-elastic transforms of coupling/definitions_magnetoelastic.py: the total magnetic force density as the
divergence of the Maxwell stress (J x B and the magnetisation force on permeable and magnetised material in one),
the magnetostrictive strain as an initial stress of a FEM solid, and the stress-dependent permeability (inverse
magnetostriction, Villari effect) of a linear magnetic material.

Rules:
- Stress tensor T_ij = H_i B_j - 1/2 delta_ij H . B per cell / element (time-harmonic peak phasors: the time average
  1/2 Re(H_i B_j* - 1/2 delta_ij H . B*)); the force of an item is the sum of T . S over its faces / its volume, with
  the face value taken from the more vacuum-like side (|B - mu0 H| / |B| smaller; equal within FACE_TIE: the mean).
  So the force summed over a body surrounded by vacuum is exactly the vacuum Maxwell stress integrated over its outer
  faces (the discrete total), wherever the interface force lands inside it. Axisymmetric: ring-weighted faces and
  volumes plus the hoop term f_r += 1/2 H . B / r (T_phiphi = -1/2 H . B).
- B and H come from the solver's `fields` (B_x .. / H_x ..: magnetostatics on every mesh, magnetic_fields_transient),
  from B phasors and H = B / (mu0 (mu_dc - j mu_dc_loss)) per axis (magnetic_fields_ac), or from the
  model.solver_hooks.MagneticStressSolver hook (3D solvers without component fields); else TypeError.
- Magnetostriction: isotropic quadratic law eps = 3/2 lambda_s / Ms^2 (M M - |M|^2 / 3 I), M = B / mu0 - H, |M|
  clamped to Ms = J_s / mu0 (time-harmonic: M M -> 1/2 Re(M M*), the static part of the 2 omega strain). Written as
  the initial stress sigma0 = -C eps of an isotropic solid (2 G eps; plane stress the reduced in-plane stiffness),
  added to the initial stress the material itself sets (read once at the first write).
- Villari: effective field H_sigma,i = 3 lambda_s sigma'_ii M_i / (mu0 Ms^2) (sigma' the deviatoric stress), the
  derivative of the same magneto-elastic energy, so chi_ii = chi0_ii / (1 - 3 chi0_ii lambda_s sigma'_ii mu0 / J_s^2)
  per axis of the diagonal permeability (shear stress has no diagonal image and is not represented); chi0 = the
  material's mu_dc - 1 (read once at the first write). A denominator below VILLARI_MIN_DENOMINATOR raises."""
import numpy as np

from ...core.backend import array_module_of, to_host
from ...core.constants import DTYPE, MU0
from ...model.solver_hooks import MagneticStressSolver
from .materials import SATURATION_ARRAY

FACE_TIE = 1e-3                  # relative difference of the vacuum measure below which a face takes the mean
VILLARI_MIN_DENOMINATOR = 0.05   # 1 - 3 chi0 lambda_s sigma' mu0 / J_s^2 below this: the linearised model breaks down
_AXES = 'xyz'


# ---- B and H of a magnetic solver ----
def stress_fields(magnetic):
    """(B, H, dims): tuples of per-item arrays (the field shape: full grid or (n_elements,)) of the latest solve,
    real instantaneous or complex peak phasors, and the number of in-plane / spatial components (2 or 3)."""
    fields = getattr(magnetic, 'fields', None)
    names = ('x', 'y', 'z') if fields is not None and getattr(fields, 'B_z', None) is not None else ('x', 'y')
    if fields is not None and getattr(fields, 'H_x', None) is not None and getattr(fields, 'B_x', None) is not None:
        return (tuple(getattr(fields, f'B_{axis}') for axis in names),
                tuple(getattr(fields, f'H_{axis}') for axis in names), len(names))
    if fields is not None and getattr(fields, 'B_x_re', None) is not None:   # magnetic_fields_ac (2D)
        materials = magnetic.domain.materials
        present = materials.property_names()
        loss = materials.device_array('mu_dc_loss') if 'mu_dc_loss' in present else 0.0
        B, H = [], []
        for axis in ('x', 'y'):
            b = getattr(fields, f'B_{axis}_re').astype(np.complex128) + 1j * getattr(fields, f'B_{axis}_im')
            mu = materials.device_array(f'mu_dc_{axis}{axis}') - 1j * loss
            B.append(b)
            H.append(b / (MU0 * mu))
        return tuple(B), tuple(H), 2
    if isinstance(magnetic, MagneticStressSolver):
        B, H = magnetic.magnetic_stress_fields()
        if len(B) != 3 or len(H) != 3:
            raise ValueError(f"magnetic physics '{magnetic.name}': magnetic_stress_fields() must return three B and "
                             'three H components')
        return tuple(B), tuple(H), 3
    raise TypeError(f"magnetic physics '{magnetic.name}' ({type(magnetic).__name__}) exposes no B / H components "
                    '(fields B_x / H_x or magnetic_stress_fields()): it cannot drive a magneto-elastic coupling')


def _product(a, b):
    """a b (real) or the time average 1/2 Re(a b*) (complex peak phasors)."""
    xp = array_module_of(a)
    if xp.iscomplexobj(a) or xp.iscomplexobj(b):
        return 0.5 * (a * xp.conj(b)).real
    return a * b


def _vacuum_measure(B, H):
    """|B - mu0 H| / |B| per item (0 in vacuum, large in permeable or magnetised material; 0 where B = 0)."""
    xp = array_module_of(B[0])
    deviation = sum(xp.abs(b - MU0 * h) ** 2 for b, h in zip(B, H))
    magnitude = sum(xp.abs(b) ** 2 for b in B)
    return xp.sqrt(deviation / xp.maximum(magnitude, 1e-300))


def _face_weight(xp, d_a, d_b):
    """Weight of side a's traction on a face: 1 where a is more vacuum-like, 0 where b is, 1/2 on a tie."""
    scale = FACE_TIE * xp.maximum(xp.maximum(d_a, d_b), 1e-12)
    return xp.where(d_a < d_b - scale, 1.0, xp.where(d_b < d_a - scale, 0.0, 0.5))


# ---- geometry of the source mesh ----
class _FaceGeometry:
    """Faces of a triangle / tetrahedron mesh (host numpy, moved to the field backend on first use): owner a, neighbour
    b (-1 outer boundary), area vectors S (d, n_faces) pointing from a to b (axisymmetric: x 2 pi r at the face
    midpoint, 2 pi dropped), item volumes (axisymmetric: area x r_centroid) and r_centroid."""

    def __init__(self, mesh, axisymmetric):
        points = mesh.points
        if points.shape[1] == 2:
            items = mesh.triangles
            pairs, owners = mesh.edges, mesh.edge_elements
            p, q = points[pairs[:, 0]], points[pairs[:, 1]]
            normal = np.stack([q[:, 1] - p[:, 1], p[:, 0] - q[:, 0]], axis=1)
            middle = 0.5 * (p + q)
            volume = mesh.areas()
        else:
            items = mesh.tets
            pairs, owners = mesh.faces, mesh.face_elements
            p0, p1, p2 = (points[pairs[:, k]] for k in range(3))
            normal = 0.5 * np.cross(p1 - p0, p2 - p0)
            middle = (p0 + p1 + p2) / 3.0
            volume = mesh.volumes()
        centroids = points[items].mean(axis=1)
        a = owners[:, 0].astype(np.int64)
        b = owners[:, 1].astype(np.int64)
        flip = np.einsum('fd,fd->f', normal, middle - centroids[a]) < 0.0
        normal[flip] *= -1.0
        self.r = None
        if axisymmetric:
            normal = normal * middle[:, :1]
            self.r = centroids[:, 0].copy()
            volume = volume * self.r
        self.a, self.b, self.S, self.volume = a, b, normal.T.copy(), np.asarray(volume, dtype=np.float64)
        self._device = {}

    def on(self, xp):
        """(a, b, S, volume, r) on the array module xp (cached)."""
        if xp not in self._device:
            convert = (lambda value: None if value is None else xp.asarray(value))
            self._device[xp] = tuple(convert(value) for value in (self.a, self.b, self.S, self.volume, self.r))
        return self._device[xp]


def _mesh_force(geometry, B, H, d):
    """(d,) per-element force densities [N/m^3] of the face scheme on a triangle / tetrahedron mesh."""
    xp = array_module_of(B[0])
    a, b, S, volume, r = geometry.on(xp)
    interior = b >= 0
    b_safe = xp.where(interior, b, 0)
    measure = _vacuum_measure(B, H)
    weight = xp.where(interior, _face_weight(xp, measure[a], measure[b_safe]), 1.0)
    n = volume.shape[0]
    hb = sum(_product(h, bb) for h, bb in zip(H, B))
    force = []
    for i in range(d):
        def traction(items):
            flux = sum(_product(H[i][items], B[j][items]) * S[j] for j in range(d))
            return flux - 0.5 * hb[items] * S[i]
        t = weight * traction(a) + (1.0 - weight) * xp.where(interior, traction(b_safe), 0.0)
        total = xp.bincount(a, weights=t, minlength=n) - xp.bincount(b_safe, weights=xp.where(interior, t, 0.0),
                                                                     minlength=n)
        force.append(total / volume)
    if r is not None:
        force[0] = force[0] + 0.5 * hb / r
    return force


def _grid_force(domain, B, H, d, axisymmetric):
    """(d,) full-grid force densities [N/m^3] of the face scheme on a tensor grid (faces by slicing)."""
    xp = array_module_of(B[0])
    widths = [xp.asarray(width) for width in domain.cell_widths()[:d]]
    shape = B[0].shape

    def along(vector, axis):
        view = [1] * d
        view[axis] = -1
        return vector.reshape(view)

    volume = 1.0
    for axis in range(d):
        volume = volume * along(widths[axis], axis)
    r_faces = r_centres = None
    if axisymmetric:
        edges = np.asarray(domain.cell_edges()[0], dtype=np.float64)
        if edges[0] < -1e-12 * max(abs(edges[-1]), 1.0):
            raise ValueError('axisymmetric magnetic stress: the grid reaches r < 0')
        r_faces = xp.asarray(np.maximum(edges, 0.0))
        r_centres = along(0.5 * (r_faces[1:] + r_faces[:-1]), 0)
        volume = volume * r_centres
    measure = _vacuum_measure(B, H)
    hb = sum(_product(h, b) for h, b in zip(H, B))
    force = [xp.zeros(shape, dtype=np.float64) for _ in range(d)]
    for k in range(d):   # faces normal to axis k
        other = 1.0
        for axis in range(d):
            if axis != k:
                other = other * along(widths[axis], axis)

        def face_area(part):
            """Area of the faces normal to k at the face positions `part` (a slice of the n + 1 faces)."""
            if not axisymmetric:
                return other
            return other * (along(r_faces[part], 0) if k == 0 else r_centres)

        lo = tuple(slice(None, -1) if axis == k else slice(None) for axis in range(d))
        hi = tuple(slice(1, None) if axis == k else slice(None) for axis in range(d))
        first = tuple(slice(0, 1) if axis == k else slice(None) for axis in range(d))
        last = tuple(slice(-1, None) if axis == k else slice(None) for axis in range(d))
        area_inner, area_first, area_last = face_area(slice(1, -1)), face_area(slice(0, 1)), face_area(slice(-1, None))
        weight = _face_weight(xp, measure[lo], measure[hi])
        for i in range(d):
            T = _product(H[i], B[k]) - (0.5 * hb if i == k else 0.0)
            flux = (weight * T[lo] + (1.0 - weight) * T[hi]) * area_inner
            force[i][lo] += flux
            force[i][hi] -= flux
            force[i][first] -= T[first] * area_first
            force[i][last] += T[last] * area_last
    force = [component / volume for component in force]
    if axisymmetric:
        force[0] = force[0] + 0.5 * hb / r_centres
    return force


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
            force = _grid_force(magnetic.domain, B, H, self.dims, axisymmetric)
        else:
            if self._geometry is None:
                self._geometry = _FaceGeometry(mesh, axisymmetric)
            force = _mesh_force(self._geometry, B, H, self.dims)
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
            if worst < VILLARI_MIN_DENOMINATOR:
                raise ValueError(f"coupling '{self.name}': the stress drives the linearised permeability model past its "
                                 f'range (1 - 3 chi0 lambda_s sigma\' mu0 / J_s^2 = {worst:.3g} along {_AXES[axis]}); '
                                 'the material would saturate')
            value[prop] = 1.0 + chi0 / denominator
        return value
