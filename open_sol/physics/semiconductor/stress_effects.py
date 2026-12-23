"""Stress effects in transistors: the shifts of the band edges, the mobility tensor and the polarisation that a solid's
stress state gives drift_diffusion on the same triangle mesh (laws and the transforms of coupling
solid_semiconductor_stress; the system terms: drift_diffusion_fem). Host numpy float64."""
# Strain: the elastic strain eps = C^-1 sigma of the solid's total stress sigma (elements as laid down, tensor shear
# strains; no anti-plane shear in 2D). sigma holds the initial stress, so a misfit strain given as initial_stress_*
# is in eps, and the free expansion alpha dT is not (what a free crystal does with temperature is in the Varshni law
# already).
# Crystal axes: R (rows = model x, y, z in crystal axes, potential.piezoresistive.crystal_rotation), eps_c = R^T eps R.
#
# Band edges [eV, electron energies], added to E_c and E_v per element (node means in the system):
#   valley pair along the cube axis a (<100> valleys):   dE_a = Xi_d tr eps + Xi_u eps_aa
#   heavy / light hole edge at k = 0 (Bir and Pikus):    dE_+- = a_v tr eps +- sqrt(b^2 / 2 ((e_xx - e_yy)^2 + (e_yy -
#                                                        e_zz)^2 + (e_zz - e_xx)^2) + d^2 (e_xy^2 + e_yz^2 + e_zx^2))
#   effective shifts, Boltzmann carriers spread over the split edges with equal densities of states:
#       dE_c = -kT ln mean_a exp(-dE_a / kT),   dE_v = +kT ln mean_+- exp(+dE_+- / kT)
# so n ~ exp(-dE_c / kT), p ~ exp(dE_v / kT) and n_i^2 ~ exp((dE_v - dE_c) / kT). The shifts enter
# theta_n = -E_c / kT and theta_p = E_v / kT of the carrier statistics, from which Poisson, the Scharfetter-Gummel
# offsets, n_i, recombination and the contacts all follow: no current flows at zero bias.
# Mobility, linear piezoresistance of a cubic crystal per carrier:  mu = mu0 (I + pi : sigma)^-1, the in-plane block.
# Polarisation of a wurtzite crystal, c axis = crystal axis 3 = [0001] (out of the metal face):
#   P_1 = 2 e15 e_13,  P_2 = 2 e15 e_23,  P_3 = P_sp + e31 (e_11 + e_22) + e33 e_33;   D = eps E + P, div D = rho
import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...core.model_check import model_check_of

STRESS_COUPLING = 'solid_semiconductor_stress'   # = coupling.definitions_semiconductor_stress type name
BAND_EDGE_SHIFT_SLOT = 'band_edge_shift'         # (2, n_elements) dE_c, dE_v [eV]
MOBILITY_CHANGE_SLOT = 'mobility_change'         # (6, n_elements) mu / mu0: electrons xx, yy, xy, then holes
POLARIZATION_SLOT = 'polarization'               # (2, n_elements) P_x, P_y [C/m^2]
STRESS_SLOT_ROWS = {BAND_EDGE_SHIFT_SLOT: 2, MOBILITY_CHANGE_SLOT: 6, POLARIZATION_SLOT: 2}

DEFORMATION_ARRAYS = ('deformation_xi_d', 'deformation_xi_u', 'deformation_a_v', 'deformation_b', 'deformation_d')
MOBILITY_PI_ARRAYS = tuple(f'{name}_{carrier}' for carrier in 'np' for name in ('pi_11', 'pi_12', 'pi_44'))
POLARIZATION_ARRAYS = ('polarization_spontaneous', 'polarization_e31', 'polarization_e33', 'polarization_e15')
STRESS_ARRAYS = DEFORMATION_ARRAYS + MOBILITY_PI_ARRAYS + POLARIZATION_ARRAYS
# drift_diffusion optional MaterialGrid arrays allocated only by the coupling (no trigger property); NaN = unset
OPTIONAL_STRESS_SCHEMA = {name: (float('nan'), ()) for name in STRESS_ARRAYS}

STRAIN_WARNING, STRAIN_LIMIT = 0.01, 0.05               # largest |strain component|: warned about, refused
RESISTIVITY_WARNING, RESISTIVITY_LIMIT = 0.2, 0.5       # largest |Delta rho / rho0|: warned about, refused
_VOIGT = '1236'                                         # xx, yy, zz, xy of the solid's ElementStiffness
_STRESS_FIELDS = ('stress_xx', 'stress_yy', 'stress_zz', 'stress_xy')


# ---- laws (arrays per element, model axes xx, yy, zz, xy of tensor components) ----
def crystal_strain(strain, rotation):
    """(n, 3, 3) strain in crystal axes of the (4, n) model strain."""
    tensor = np.zeros((strain.shape[1], 3, 3))
    tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2] = strain[0], strain[1], strain[2]
    tensor[:, 0, 1] = tensor[:, 1, 0] = strain[3]
    return rotation.T @ tensor @ rotation


def band_edge_shifts(strain, potentials, rotation, thermal_energy):
    """(2, n) effective shifts dE_c, dE_v [eV] of the (4, n) strain; potentials (5, n) Xi_d, Xi_u, a_v, b, d [eV];
    thermal_energy kT [eV]."""
    xi_d, xi_u, a_v, b, d = potentials
    crystal = crystal_strain(strain, rotation)
    normal = np.einsum('naa->na', crystal)
    trace = normal.sum(axis=1)
    valleys = (xi_d * trace)[:, None] + xi_u[:, None] * normal
    lowest = valleys.min(axis=1)
    conduction = lowest - thermal_energy * np.log(
        np.mean(np.exp(-(valleys - lowest[:, None]) / thermal_energy), axis=1))
    differences = normal - np.roll(normal, 1, axis=1)
    shears = crystal[:, 0, 1] ** 2 + crystal[:, 1, 2] ** 2 + crystal[:, 2, 0] ** 2
    split = np.sqrt(0.5 * b ** 2 * (differences ** 2).sum(axis=1) + d ** 2 * shears)
    valence = a_v * trace + split + thermal_energy * np.log(0.5 * (1.0 + np.exp(-2.0 * split / thermal_energy)))
    return np.stack([conduction, valence])


def resistivity_change(stress, coefficients, matrices):
    """(6, n) Delta rho / rho0 (xx, yy, zz, yz, xz, xy) of the (4, n) stress [Pa]; coefficients (3, n) pi_11, pi_12,
    pi_44 [1/Pa]; matrices piezoresistive.cubic_voigt_matrices of the rotation."""
    voigt = np.zeros((6, stress.shape[1]))
    voigt[[0, 1, 2, 5]] = stress
    return sum(coefficient * (matrix @ voigt) for coefficient, matrix in zip(coefficients, matrices))


def polarization_vector(strain, constants, rotation):
    """(2, n) in-plane polarisation [C/m^2] of the (4, n) strain; constants (4, n) P_sp, e31, e33, e15 [C/m^2]."""
    spontaneous, e31, e33, e15 = constants
    crystal = crystal_strain(strain, rotation)
    vector = np.stack([2.0 * e15 * crystal[:, 0, 2], 2.0 * e15 * crystal[:, 1, 2],
                       spontaneous + e31 * (crystal[:, 0, 0] + crystal[:, 1, 1]) + e33 * crystal[:, 2, 2]])
    return rotation[:2] @ vector


def cubic_mirror(rotation, axis) -> bool:
    """Whether the plane normal to model `axis` is a mirror plane of a cubic crystal ({100} and {110} planes: the
    reflection permutes the cube axes up to signs)."""
    flip = np.eye(3)
    flip[axis, axis] = -1.0
    reflection = np.abs(rotation.T @ flip @ rotation)
    return bool(np.all(np.minimum(reflection, np.abs(reflection - 1.0)) < 1e-9))


def polar_mirror(rotation, axis) -> bool:
    """Whether the plane normal to model `axis` is a mirror plane of the 6mm polarisation law (it holds the c axis)."""
    return bool(abs(rotation[axis, 2]) < 1e-9)


# ---- transforms (stress_xx, solid, drift_diffusion) -> slot array, float32 on the run backend ----
class _StressTransform:
    """Shared part: the checked pair of physics, the solid's stress / elastic strain and the material constants on the
    window elements. Raises on another mesh or element count, an axisymmetric pair, a solid without the needed state, a
    missing or non-finite constant."""

    arrays = ()

    def __init__(self, name, rotation):
        self.name = name
        self.rotation = np.asarray(rotation, dtype=np.float64)

    def _fail(self, message):
        raise ValueError(f"coupling '{self.name}': {message}")

    def __call__(self, stress_xx, solid, semiconductor):
        system, domain = semiconductor.system, semiconductor.domain
        mesh = getattr(domain, 'mesh', None)
        if mesh is None or getattr(mesh, 'triangles', None) is None or mesh.points.shape[1] != 2:
            self._fail('stress effects need a triangle mesh')
        if getattr(solid, 'axisymmetric', False) or semiconductor.axisymmetric:
            self._fail('stress effects are planar: the crystal axes do not turn with the angle around an axis')
        count = int(mesh.n_elements)
        if tuple(stress_xx.shape) != (count,):
            self._fail(f"solid '{solid.name}' has a stress of shape {tuple(stress_xx.shape)}, expected ({count},): "
                       'both physics must share one triangle mesh')
        allocated = set(domain.materials.property_names())
        absent = [name for name in self.arrays if name not in allocated]
        if absent:
            self._fail(f"drift_diffusion '{semiconductor.name}' holds no material arrays {absent}")
        elements = system.elements
        constants = np.stack([_host(getattr(domain.materials, name))[elements] for name in self.arrays])
        chosen = self._elements(constants, _host(domain.materials.n_intrinsic)[elements] > 0.0)
        values = self._neutral(count)
        if chosen.size:
            selected = constants[:, chosen]
            if not np.all(np.isfinite(selected)):
                missing = [name for name, row in zip(self.arrays, selected) if not np.all(np.isfinite(row))]
                self._fail(f"{', '.join(missing)} missing (or not finite) in {self._where}: set every one of "
                           f"{', '.join(self.arrays)} there (0 leaves a term out)")
            state = solid.state()
            stress = np.stack([_host(state[name])[elements[chosen]] for name in _STRESS_FIELDS])
            if not np.all(np.isfinite(stress)):
                self._fail(f"the stress of solid '{solid.name}' is not finite")
            values[:, elements[chosen]] = self._values(stress, selected, solid, semiconductor, elements[chosen])
        return semiconductor.xp.asarray(values, dtype=DTYPE)

    def _solid_stiffness(self, solid, elements):
        """The solid's ElementStiffness; ValueError without one (stress = C : strain) and for elements outside the solid
        (their stress reads 0)."""
        # the per-element stiffness of the solid's last assembly (no output field holds it)
        stiffness = getattr(solid, '_stiffness', None)
        if stiffness is None or getattr(solid, 'piezoelectric', False):
            self._fail(f"solid '{solid.name}' gives no elastic stiffness to take the strain from (a linear, not "
                       'piezoelectric solid_mechanics on triangles is needed)')
        solid_elements = np.asarray(to_host(stiffness.solid), dtype=bool)[elements]
        if not solid_elements.all():
            self._fail(f'{int(np.count_nonzero(~solid_elements))} element(s) with stress constants are not part of '
                       f"solid '{solid.name}': set the elastic constants of these materials, or drop the stress "
                       'constants')
        return stiffness

    def _elastic_strain(self, solid, stress, elements, check):
        """(4, m) elastic strain xx, yy, zz, xy = C^-1 sigma of the solid's elements; strains beyond the linear laws are
        warned about / refused."""
        stiffness = self._solid_stiffness(solid, elements)
        block = np.empty((elements.size, len(_VOIGT), len(_VOIGT)))
        for row, first in enumerate(_VOIGT):
            for column, second in enumerate(_VOIGT):
                block[:, row, column] = _host(stiffness.entry(first, second))[elements]
        try:
            strain = np.linalg.solve(block, stress.T[..., None])[..., 0].T
        except np.linalg.LinAlgError:
            self._fail(f"the stiffness of solid '{solid.name}' is singular (c13, c23, c33 are read too: give "
                       'youngs_modulus and poisson_ratio or the full c_ij set)')
        strain[3] *= 0.5   # engineering shear -> tensor component
        largest = float(np.abs(strain).max())
        message = f"coupling '{self.name}': the elastic strain reaches {largest:.3g}"
        if largest > STRAIN_LIMIT:
            check.refuse(f'{message}, far beyond the linear laws (limit {STRAIN_LIMIT:g}); check the stress and the '
                         'initial stress', 'the linear laws are applied unchanged: band edges and polarisation there '
                         'are unreliable', key=(self.name, 'strain limit'))
        elif largest > STRAIN_WARNING:
            check.warn(f'{message}, above {STRAIN_WARNING:g}', 'the deformation potentials and piezoelectric constants '
                       'are linear laws; terms of second order may be noticeable there',
                       key=(self.name, 'strain range'))
        return strain


class BandEdgeShift(_StressTransform):
    """(2, n_elements) dE_c, dE_v [eV] on the semiconductor elements, 0 elsewhere; kT of the setting temperature."""

    arrays = DEFORMATION_ARRAYS
    _where = 'a semiconductor material'

    def _elements(self, constants, semiconductor):
        return np.flatnonzero(semiconductor)

    @staticmethod
    def _neutral(count):
        return np.zeros((2, count))

    def _values(self, stress, constants, solid, semiconductor, elements):
        strain = self._elastic_strain(solid, stress, elements, model_check_of(semiconductor.domain))
        return band_edge_shifts(strain, constants, self.rotation, semiconductor.thermal_voltage)


class MobilityChange(_StressTransform):
    """(6, n_elements) mu / mu0 (electrons xx, yy, xy, holes xx, yy, xy) on the semiconductor elements, the unit tensor
    elsewhere."""

    arrays = MOBILITY_PI_ARRAYS
    _where = 'a semiconductor material'

    def __init__(self, name, rotation):
        from ..potential.piezoresistive import cubic_voigt_matrices
        super().__init__(name, rotation)
        self.matrices = cubic_voigt_matrices(self.rotation)

    def _elements(self, constants, semiconductor):
        return np.flatnonzero(semiconductor)

    @staticmethod
    def _neutral(count):
        values = np.zeros((6, count))
        values[[0, 1, 3, 4]] = 1.0
        return values

    def _values(self, stress, constants, solid, semiconductor, elements):
        from ..potential.piezoresistive import piezoresistive_tensor
        self._solid_stiffness(solid, elements)
        rows = []
        for carrier, coefficients in (('electron', constants[:3]), ('hole', constants[3:])):
            change = resistivity_change(stress, coefficients, self.matrices)
            self._check_change(change, carrier, model_check_of(semiconductor.domain))
            unit = np.broadcast_to(np.eye(2), (elements.size, 2, 2))
            tensor = piezoresistive_tensor(unit, change, f"coupling '{self.name}' ({carrier} mobility)")
            rows += [tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 0, 1]]
        return np.stack(rows)

    def _check_change(self, change, carrier, check):
        largest = float(np.abs(change).max())
        message = f"coupling '{self.name}': the {carrier} resistivity change |Delta rho / rho0| reaches {largest:.3g}"
        if largest >= RESISTIVITY_LIMIT:
            check.refuse(f'{message}, far beyond the linear piezoresistive law (limit {RESISTIVITY_LIMIT:g}); check '
                         'the '
                         'pi coefficients [1/Pa] and the stress', 'the linear law is applied unchanged: the mobility '
                         'there is unreliable; the run stops where it would turn negative',
                         key=(self.name, carrier, 'piezoresistive limit'))
        elif largest > RESISTIVITY_WARNING:
            check.warn(f'{message}, above {RESISTIVITY_WARNING:g}', 'the piezoresistive law is linear in the stress '
                                                                    '(up '
                       'to a few 100 MPa in silicon); the mobility there is only approximate',
                       key=(self.name, carrier, 'piezoresistive range'))


class Polarization(_StressTransform):
    """(2, n_elements) P_x, P_y [C/m^2] of the polar materials (any of the polarization_* constants set), 0
    elsewhere."""

    arrays = POLARIZATION_ARRAYS
    _where = 'a polar material'

    def _elements(self, constants, semiconductor):
        return np.flatnonzero(np.any(~np.isnan(constants), axis=0))

    @staticmethod
    def _neutral(count):
        return np.zeros((2, count))

    def _values(self, stress, constants, solid, semiconductor, elements):
        strain = self._elastic_strain(solid, stress, elements, model_check_of(semiconductor.domain))
        return polarization_vector(strain, constants, self.rotation)


def _host(array):
    return np.asarray(to_host(array), dtype=np.float64)
