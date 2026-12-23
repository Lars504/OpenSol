"""Piezoresistivity of electric_currents on element meshes: the relative resistivity change tensor Delta of a solid's
stress / strain (the transform of coupling solid_currents_piezoresistive) and the conductivity it leaves.

Constitutive law (small strain; the undeformed geometry is kept, so shape changes are not represented):
    rho_ij = rho0 (delta_ij + Delta_ij),   Delta_ij = pi_ijkl sigma_kl + m_ijkl eps_kl,   sigma_dc = rho^-1.
- Stress-based, cubic crystal (pi_11, pi_12, pi_44 [1/Pa], Smith's Voigt convention: Delta_xx = pi_11 sigma_xx +
  pi_12 (sigma_yy + sigma_zz), Delta_yz = pi_44 sigma_yz, i.e. pi_2323 = pi_44 / 2) in crystal axes, turned into model
  axes by the coupling's Euler angles (materials.crystal_tensors.substrate_rotation, the SAW convention: rows of a =
  model x, y, z in crystal axes; (0, 0, 0) cube axes along x, y, z; (45, 0, 0) model x along [110]). Longitudinal
  coefficients: [100] pi_11; [110] (pi_11 + pi_12 + pi_44) / 2; transverse [100]: pi_12, [110]: (pi_11 + pi_12 -
  pi_44) / 2.
- Strain-based, isotropic (gauge_factor GF): m_ijkl = GF (delta_ik delta_jl + delta_il delta_jk) / 2, so Delta = GF
  eps (tensor shear strains): a bar strained along its current changes R by GF eps_l. GF is an effective resistivity
  factor: the geometric part of a metal gauge (1 + 2 nu) is folded in, since the solve keeps the undeformed shape.
- sigma_dc of the material must be isotropic where Delta != 0 (rho0 one number); the result sigma = s (I + Delta)^-1
  is a full anisotropic tensor per element. Planar 2D (fields independent of z, E_z = 0) and axisymmetric (E_phi = 0)
  take the in-plane block of the 3 x 3 inverse; axisymmetric needs a rotation-invariant law (gauge_factor or
  pi_44 = pi_11 - pi_12): a cubic crystal is not axisymmetric.
Delta travels as one float32 (6, n_elements) slot in Voigt order xx, yy, zz, yz, xz, xy (tensor components). Targets:
electric_currents (FEMPotentialMixin._coupled_tensor), electric_currents_ac and electric_currents_transient
(strained_conductivity: their per-axis sigma_dc becomes this full tensor where Delta != 0)."""
import numpy as np

from ...core.backend import array_module_of
from ...core.constants import DTYPE
from ...core.model_check import model_check_of

PIEZORESISTIVE_COUPLING = 'solid_currents_piezoresistive'   # = coupling.definitions_piezoresistive type name
RESISTIVITY_CHANGE_SLOT = 'resistivity_change'
PI_ARRAYS = ('pi_11', 'pi_12', 'pi_44')
GAUGE_FACTOR_ARRAY = 'gauge_factor'
PIEZORESISTIVE_ARRAYS = (*PI_ARRAYS, GAUGE_FACTOR_ARRAY)
# electric_currents optional MaterialGrid arrays allocated only by the coupling (no trigger property: a library
# material's coefficients alone allocate nothing)
OPTIONAL_PIEZORESISTIVE_SCHEMA = {name: (0.0, ()) for name in PIEZORESISTIVE_ARRAYS}


def piezoresistive_coupled(context) -> bool:
    """Whether an enabled solid_currents_piezoresistive coupling writes this physics' resistivity_change slot
    (context: a definition estimate / build context with spec and physics_spec)."""
    return any(coupling.enabled and coupling.type == PIEZORESISTIVE_COUPLING
               and coupling.target == context.physics_spec.name for coupling in context.spec.couplings)

VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
VOIGT_NAMES = ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')
# solid state fields per Voigt row: 2D solids carry no anti-plane shear (0) and no total strain_zz (only read by the
# gauge factor, whose Delta_zz never reaches the in-plane block: Delta_xz = Delta_yz = 0 there)
STRESS_FIELDS = {2: ('stress_xx', 'stress_yy', 'stress_zz', None, None, 'stress_xy'),
                 3: tuple(f'stress_{name}' for name in VOIGT_NAMES)}
STRAIN_FIELDS = {2: ('strain_xx', 'strain_yy', None, None, None, 'strain_xy'),
                 3: tuple(f'strain_{name}' for name in VOIGT_NAMES)}
# |Delta_ij| at or above this is refused (model_check): the linear law is far outside its range (silicon:
# ~1e-2 at 100 MPa)
MAX_RESISTIVITY_CHANGE = 0.5
# relative spread of the base conductivity tensor's diagonal (and size of its off-diagonal) accepted as isotropic
ISOTROPY_TOLERANCE = 1e-6
# relative |pi_44 - (pi_11 - pi_12)| accepted as an isotropic (axisymmetric) piezoresistive tensor
ISOTROPIC_PI_TOLERANCE = 1e-6


def crystal_rotation(phi, theta, psi) -> np.ndarray:
    """(3, 3) rows = model x, y, z in crystal axes of Euler angles [deg] (crystal_tensors.substrate_rotation)."""
    from ...materials.crystal_tensors import substrate_rotation   # lazy: materials imports physics.em
    return np.asarray(substrate_rotation(float(phi), float(theta), float(psi)), dtype=np.float64)


def axis_aligned(rotation) -> bool:
    """True when the rotation maps the cube axes onto the model axes (entries 0 / +-1): mirror planes stay planes of
    the conductivity."""
    rotation = np.asarray(rotation, dtype=np.float64)
    return bool(np.all(np.minimum(np.abs(rotation), np.abs(np.abs(rotation) - 1.0)) < 1e-9))


def _cubic_basis() -> np.ndarray:
    """(3, 3, 3, 3, 3) pi_ijkl of pi_11, pi_12, pi_44 = 1 each (crystal axes, Smith's convention)."""
    delta = np.eye(3)
    same = np.zeros((3, 3, 3, 3))
    for axis in range(3):
        same[axis, axis, axis, axis] = 1.0
    pairs = np.einsum('ij,kl->ijkl', delta, delta)
    symmetric = 0.5 * (np.einsum('ik,jl->ijkl', delta, delta) + np.einsum('il,jk->ijkl', delta, delta))
    return np.stack((same, pairs - same, symmetric - same))


def cubic_voigt_matrices(rotation) -> np.ndarray:
    """(3, 6, 6) float64 M_k with Delta_I = sum_k pi_k (M_k sigma)_I (k = pi_11, pi_12, pi_44) in model axes; sigma and
    Delta Voigt vectors of tensor components (shear columns carry the factor 2 of the symmetric pair)."""
    rotation = np.asarray(rotation, dtype=np.float64)
    rotated = np.einsum('ia,jb,kc,ld,nabcd->nijkl', rotation, rotation, rotation, rotation, _cubic_basis())
    matrices = np.zeros((3, 6, 6))
    for row, (i, j) in enumerate(VOIGT_PAIRS):
        for column, (k, l) in enumerate(VOIGT_PAIRS):
            matrices[:, row, column] = rotated[:, i, j, k, l] * (1.0 if k == l else 2.0)
    return matrices


class PiezoresistiveChange:
    """CouplingTerm transform (stress_xx, solid, electric_currents) -> Delta, float32 (6, n_elements) on the run
    backend (kept buffer), from the solid's stress / strain of its last solve and the target's pi_11 / pi_12 / pi_44 /
    gauge_factor arrays. Raises on another mesh (element count), a planar / axisymmetric mismatch, a material setting
    both laws and non-finite values; an anisotropic law on an axisymmetric pair (run as a texture: the cube axes,
    turned by the Euler angles, along r, z and phi) and |Delta| >= MAX_RESISTIVITY_CHANGE (I + Delta must then still be
    positive definite: piezoresistive_tensor) are refused unless model_check is 'warning'."""

    def __init__(self, name, rotation):
        self.name = name
        self.matrices = cubic_voigt_matrices(rotation)
        self.buffer = None
        self._device_matrices = None   # (xp, matrices on xp)

    def _fail(self, message):
        raise ValueError(f"coupling '{self.name}': {message}")

    def __call__(self, stress_xx, solid, currents):
        domain = currents.domain
        materials = domain.materials
        n_elements = int(domain.mesh.n_elements)
        missing = [name for name in PIEZORESISTIVE_ARRAYS if name not in materials.property_names()]
        if missing:
            self._fail(f'electric_currents \'{currents.name}\' holds no arrays {missing} (an element-mesh '
                       'electric_currents target allocates them)')
        if tuple(stress_xx.shape) != (n_elements,):
            self._fail(f"solid '{solid.name}' stress has shape {tuple(stress_xx.shape)}, expected ({n_elements},): "
                       'both physics must share one triangle / tetrahedron mesh')
        axisymmetric = bool(getattr(currents, 'axisymmetric', False))
        if bool(getattr(solid, 'axisymmetric', False)) != axisymmetric:
            self._fail('the solid and electric_currents must both be planar or both axisymmetric')
        xp = currents.xp
        dims = int(domain.mesh.points.shape[1])   # 2: triangles (planar / axisymmetric), 3: tetrahedra
        coefficients = [xp.asarray(getattr(materials, name), dtype=xp.float64).reshape(-1)
                        for name in PIEZORESISTIVE_ARRAYS]
        pi_11, pi_12, pi_44, gauge = coefficients
        crystal = (pi_11 != 0.0) | (pi_12 != 0.0) | (pi_44 != 0.0)
        strained = gauge != 0.0
        any_crystal, any_gauge = bool(crystal.any()), bool(strained.any())
        if any_crystal and any_gauge and bool((crystal & strained).any()):
            self._fail('a material sets both pi_11 / pi_12 / pi_44 and gauge_factor: keep one law per material')
        if axisymmetric and any_crystal:
            scale = xp.maximum(xp.maximum(xp.abs(pi_11), xp.abs(pi_12)), xp.abs(pi_44))
            if bool((xp.abs(pi_44 - (pi_11 - pi_12)) > ISOTROPIC_PI_TOLERANCE * scale).any()):
                model_check_of(domain).refuse(
                    f"coupling '{self.name}': a cubic piezoresistive tensor (pi_44 != pi_11 - pi_12) is not "
                    'axisymmetric: use a planar or 3D model, or the isotropic gauge_factor',
                    'the crystal axes are taken to turn with the angle around the axis (a texture along r, z and phi, '
                    'not one crystal), so the resistance of a real single crystal is met only roughly',
                    key=(self.name, 'cubic crystal in an axisymmetric model'))
        state = solid.state()
        change = xp.zeros((6, n_elements), dtype=xp.float64)
        if any_crystal:
            stress = _voigt(state, STRESS_FIELDS[dims], xp, n_elements)
            if self._device_matrices is None or self._device_matrices[0] is not xp:
                self._device_matrices = (xp, xp.asarray(self.matrices))
            matrices = self._device_matrices[1]
            for index, coefficient in enumerate((pi_11, pi_12, pi_44)):
                change += coefficient * (matrices[index] @ stress)
        if any_gauge:
            change += gauge * _voigt(state, STRAIN_FIELDS[dims], xp, n_elements)
        if not bool(xp.isfinite(change).all()):
            self._fail('the resistivity change is not finite (a non-finite stress, strain or coefficient)')
        largest = float(xp.abs(change).max()) if n_elements else 0.0
        if largest >= MAX_RESISTIVITY_CHANGE:
            model_check_of(domain).refuse(
                f"coupling '{self.name}': |Delta rho / rho0| reaches {largest:.3g}: the linear piezoresistive law is "
                f'far outside its range of {MAX_RESISTIVITY_CHANGE:g} (check the coefficients [1/Pa] and the stress)',
                'the linear law is applied unchanged, so the resistivity and the currents in the elements beyond the '
                'range are unreliable; the solve stops where a resistivity would turn negative',
                key=(self.name, 'piezoresistive range'))
        if self.buffer is None or self.buffer.shape != change.shape or array_module_of(self.buffer) is not xp:
            self.buffer = xp.zeros(change.shape, dtype=DTYPE)
        self.buffer[...] = change
        return self.buffer


def _voigt(state, names, xp, n_elements):
    """float64 (6, n_elements) of the solid's state fields per Voigt row (None rows 0)."""
    values = xp.zeros((6, n_elements), dtype=xp.float64)
    for row, name in enumerate(names):
        if name is not None:
            values[row] = xp.asarray(state[name], dtype=xp.float64).reshape(-1)
    return values


def isotropic_conductivity(tensor, elements, label):
    """(m,) base conductivity of `elements` of the host (n, d, d) tensor; ValueError naming `label` unless it is
    isotropic there."""
    base = tensor[elements]
    conductivity = base[:, 0, 0]
    spread = np.abs(base - conductivity[:, None, None] * np.eye(tensor.shape[1])).max(axis=(1, 2), initial=0.0)
    if np.any(spread > ISOTROPY_TOLERANCE * np.abs(conductivity)):
        raise ValueError(f'{label}: a resistivity change by stress, strain, a magnetisation or a magnetic field needs '
                         'an isotropic sigma_dc where it acts (Delta rho_ij / rho0 with one rho0); set sigma_dc, not '
                         'differing components')
    return conductivity


def piezoresistive_tensor(tensor, change, label):
    """Host float64 (n, d, d) conductivity s (I + Delta)^-1 (in-plane d x d block of the 3 x 3 inverse for d = 2) where
    the host (6, n) `change` is non-zero; `tensor` (the base sigma_dc, unchanged elsewhere) must be isotropic there
    (ValueError naming `label`), I + Delta positive definite (ValueError)."""
    change = np.asarray(change, dtype=np.float64)
    elements = np.flatnonzero(np.any(change != 0.0, axis=0))
    if elements.size == 0:
        return tensor
    dims = tensor.shape[1]
    conductivity = isotropic_conductivity(tensor, elements, label)
    values = change[:, elements]
    a00, a11, a22 = 1.0 + values[0], 1.0 + values[1], 1.0 + values[2]
    a12, a02, a01 = values[3], values[4], values[5]
    c00 = a11 * a22 - a12 * a12
    c11 = a00 * a22 - a02 * a02
    c22 = a00 * a11 - a01 * a01
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c12 = a01 * a02 - a00 * a12
    det = a00 * c00 + a01 * c01 + a02 * c02
    if not np.all((a00 > 0.0) & (c22 > 0.0) & (det > 0.0)):
        raise ValueError(f'{label}: I + Delta rho / rho0 is not positive definite (a resistivity change beyond the '
                         'linear piezoresistive range)')
    scale = conductivity / det
    result = np.array(tensor, dtype=np.float64, copy=True)
    result[elements, 0, 0] = scale * c00
    result[elements, 1, 1] = scale * c11
    result[elements, 0, 1] = result[elements, 1, 0] = scale * c01
    if dims == 3:
        result[elements, 2, 2] = scale * c22
        result[elements, 0, 2] = result[elements, 2, 0] = scale * c02
        result[elements, 1, 2] = result[elements, 2, 1] = scale * c12
    return result


def strained_conductivity(sigma, change, label, frozen=None):
    """Host float64 (n, d, d) conductivity sigma (I + Delta)^-1 (piezoresistive_tensor) of the per-axis conductivity
    sigma (n, d) (host float64, the diagonal of electric_currents_ac / _transient) and the host (6, n) Delta of the
    resistivity_change slot; None when change is None or 0 everywhere (the diagonal sigma stands, no tensor is kept).
    frozen: (n,) bool elements where a change is refused (ValueError naming `label`: the transient's Drude conductors,
    whose conduction is a pole term)."""
    if change is None:
        return None
    change = np.asarray(change, dtype=np.float64)
    if change.shape != (6, sigma.shape[0]):
        raise ValueError(f'{label}: resistivity change of shape {change.shape}, expected (6, {sigma.shape[0]})')
    strained = np.any(change != 0.0, axis=0)
    if not strained.any():
        return None
    if frozen is not None and (strained & frozen).any():
        raise ValueError(f'{label}: a piezoresistive change in a Drude conductor (drude_tau set): its conduction is the '
                         'carriers\' relaxation term, which has no strained tensor form; drop drude_tau there or the '
                         'piezoresistive coefficients')
    count, dims = sigma.shape
    tensor = np.zeros((count, dims, dims))
    tensor[:, np.arange(dims), np.arange(dims)] = sigma
    return piezoresistive_tensor(tensor, change, label)
