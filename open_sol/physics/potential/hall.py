"""Galvanomagnetic conduction of electric_currents on element meshes: the Hall effect with the orbital
magnetoresistance of one carrier type, and anisotropic magnetoresistance (AMR), as a conductivity tensor per element.

Law (one carrier type in a flux density B; mu_s = signed Hall mobility, > 0 holes, < 0 electrons, b = mu_s B):
    J = sigma0 E + mu_s J x B    <=>    J = sigma0 / (1 + b^2) (E + E x b + (b . E) b)    <=>    E = rho0 J - R_H J x B
- R_H = mu_s / sigma0 [m^3/C]: +1 / (p e) for holes, -1 / (n e) for electrons (Hall factor 1). Drift of electrons:
  v = -mu (E + v x B), J = -n e v, hence the minus sign.
- Hall field: J along +x, B along +z gives E_y = +R_H J_x B_z, so a p-type bar has the higher potential at its lower
  edge: V(y = 0) - V(y = w) = R_H J_x B_z w = I B_z R_H / t.
- J . E = rho0 J^2: the magnetic term does no work, so the heat uses the symmetric part only. With the Hall current
  shorted (Corbino disc) the current along E falls by 1 + (mu B)^2; in a long bar the resistance does not change.
- AMR: rho = rho_perp I + (rho_par - rho_perp) m m^T, m the unit magnetisation, rho_perp = 1 / sigma0: a relative
  change ratio m m^T with ratio = rho_par / rho_perp - 1. Symmetric, even in m.
All in one tensor, in resistivity form (Delta: piezoresistive + AMR changes, symmetric):
    sigma = sigma0 (I + Delta + N)^-1,   N J = -J x b,   N_xy = -b_z, N_yx = +b_z, N_xz = +b_y, N_zx = -b_y,
    N_yz = -b_x, N_zy = +b_x.
It is unsymmetric as soon as b != 0 (Onsager: sigma_ij(B) = sigma_ji(-B)): FEMDiffusionSystemCommon.set_unsymmetric.

Spaces: 3D the full tensor. Planar 2D only without coupling to z (B along z, m in the plane or along z): the in-plane
block then holds for E_z = 0 and J_z = 0 alike. An in-plane B would need the choice between the two, so it is refused.
Axisymmetric, drawn as (x, y) = (r, z): the right-handed third axis is -phi, so components are taken as (r, z, phi) and
the last one changes sign. E_phi = 0 by symmetry, so the in-plane block is exact for any B (r, z); the ring current
J_phi it drives closes on itself (no output, no loss of its own missing: J . E holds the whole heat).
Not included: the field of the currents themselves, two carrier types, the quantum Hall effect, a planar Hall effect
beyond AMR."""
import numpy as np

from ...core.backend import to_host
from .piezoresistive import isotropic_conductivity, piezoresistive_tensor

HALL_FEATURE = 'hall_effect'
AMR_FEATURE = 'anisotropic_magnetoresistance'
HALL_COUPLING = 'magnetic_currents_hall'   # = coupling.definitions_hall type name
FLUX_DENSITY_SLOT = 'flux_density'
CARRIER_SIGNS = {'electrons': -1.0, 'holes': 1.0}
# relative size of a tensor entry that counts as a coupling across a mirror plane / a broken rotation symmetry
_SYMMETRY_TOLERANCE = 1e-9


class GalvanomagneticMaterials:
    """The hall_effect and anisotropic_magnetoresistance regions of one electric_currents solver and the flux density a
    magnetic physics transferred; tensor() folds them into the operator tensor at each assembly. Host float64."""

    def __init__(self, n_elements, planar, axisymmetric, label):
        self.n_elements = int(n_elements)
        self.planar = bool(planar)               # planar 2D: no coupling to z allowed
        self.axisymmetric = bool(axisymmetric)
        self._label = label                      # callable: the physics is named after its creation
        self._hall = []          # [name, element ids, 'mobility' | 'coefficient', value, (3, m) applied B]
        self._anisotropy = []    # [name, element ids, (6, m) Voigt change]
        self._coupled = None     # (3, n_elements) flux density of the slot, model axes

    @property
    def label(self) -> str:
        return self._label()

    # --- regions ----------------------------------------------------------------
    def _new_elements(self, name, mask, regions):
        elements = np.flatnonzero(np.asarray(to_host(mask), dtype=bool))
        for other in regions:
            if np.intersect1d(elements, other[1], assume_unique=True).size:
                raise ValueError(f"{self.label}: features '{other[0]}' and '{name}' cover the same elements: one per "
                                 'domain')
        return elements

    def _values(self, name, value, elements, what):
        """(m,) float64 of a number or a per-element array on `elements`; ValueError unless finite."""
        array = np.asarray(to_host(value), dtype=np.float64)
        array = np.broadcast_to(array if array.ndim == 0 else array.reshape(-1)[elements], elements.shape)
        if not np.isfinite(array).all():
            raise ValueError(f"{self.label}: {what} of '{name}' is not finite")
        return array

    def add_hall(self, name, mask, kind, value, flux_density) -> int:
        """A Hall region: kind 'mobility' (value the signed mu_s [m^2/(V s)]) or 'coefficient' (value R_H [m^3/C]) and
        the applied B [T] in model axes (x, y, z; axisymmetric r, z, phi); returns its handle for set_hall."""
        if kind not in ('mobility', 'coefficient'):
            raise ValueError(f"{self.label}: Hall region kind must be 'mobility' or 'coefficient', got {kind!r}")
        self._hall.append([name, self._new_elements(name, mask, self._hall), kind, None, None])
        self.set_hall(len(self._hall) - 1, value, flux_density)
        return len(self._hall) - 1

    def set_hall(self, handle, value, flux_density) -> None:
        region = self._hall[handle]
        name, elements = region[:2]
        applied = np.stack([self._values(name, component, elements, f'flux density component {axis}')
                            for axis, component in enumerate(flux_density)])
        self._check_plane(name, applied)
        region[3:] = [self._values(name, value, elements, f'Hall {region[2]}'), applied]

    def _check_plane(self, name, flux_density) -> None:
        if self.planar and flux_density[:2].any():
            raise ValueError(f"{self.label}: '{name}' has a flux density in the plane of a planar 2D model: its Hall "
                             'field points out of the plane, and whether a current or a voltage builds up there is not '
                             'defined; give B_z only or use a 3D model')

    def add_anisotropy(self, name, mask, ratio, angle, tilt) -> int:
        """An AMR region: ratio = rho_par / rho_perp - 1 (> -1), the magnetisation at `angle` from x in the x-y plane
        (axisymmetric: from r in the r-z plane) and `tilt` out of it [deg]; returns its handle for set_anisotropy."""
        self._anisotropy.append([name, self._new_elements(name, mask, self._anisotropy), None])
        self.set_anisotropy(len(self._anisotropy) - 1, ratio, angle, tilt)
        return len(self._anisotropy) - 1

    def set_anisotropy(self, handle, ratio, angle, tilt) -> None:
        region = self._anisotropy[handle]
        name, elements = region[:2]
        ratio = self._values(name, ratio, elements, 'the resistivity ratio')
        angle, tilt = (np.deg2rad(self._values(name, value, elements, what))
                       for value, what in ((angle, 'the angle'), (tilt, 'the tilt')))
        if np.any(ratio <= -1.0):
            raise ValueError(f"{self.label}: '{name}' needs rho_par / rho_perp - 1 > -1 (a positive resistivity)")
        m_x, m_y, m_z = np.cos(tilt) * np.cos(angle), np.cos(tilt) * np.sin(angle), np.sin(tilt)
        if self.axisymmetric:
            m_z = -m_z
        if self.planar and np.any(np.abs(ratio * np.cos(tilt) * m_z) > _SYMMETRY_TOLERANCE):
            raise ValueError(f"{self.label}: '{name}' has a magnetisation tilted out of the plane of a planar 2D "
                             'model: the current and field along z are not defined there; use tilt 0 or 90 degrees or '
                             'a 3D model')
        region[2] = ratio * np.stack((m_x * m_x, m_y * m_y, m_z * m_z, m_y * m_z, m_x * m_z, m_x * m_y))

    def inject_flux_density(self, array) -> None:
        """FLUX_DENSITY_SLOT: (3, n_elements) B [T] in model axes, added to the applied B of the Hall regions."""
        if tuple(array.shape) != (3, self.n_elements):
            raise ValueError(f"{self.label}: source '{FLUX_DENSITY_SLOT}' of shape {tuple(array.shape)}, expected "
                             f'{(3, self.n_elements)} (B per element, same mesh)')
        flux_density = np.array(to_host(array), dtype=np.float64)
        if not np.isfinite(flux_density).all():
            raise ValueError(f"{self.label}: the transferred flux density is not finite")
        self._check_plane(FLUX_DENSITY_SLOT, flux_density)
        self._coupled = flux_density

    @property
    def elements(self) -> np.ndarray:
        """Element ids of every region (sorted, unique)."""
        parts = [region[1] for region in (*self._hall, *self._anisotropy)]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)

    # --- tensor -----------------------------------------------------------------
    def tensor(self, base, change=None) -> tuple:
        """(host float64 (n, d, d) conductivity, whether it is unsymmetric) from the isotropic base sigma_dc and the
        (6, n) piezoresistive change (None: none)."""
        if self._anisotropy:
            change = (np.zeros((6, self.n_elements)) if change is None
                      else np.array(change, dtype=np.float64))
            for _, elements, values in self._anisotropy:
                change[:, elements] += values
        product = np.zeros((3, self.n_elements))   # b = mu_s B
        for _, elements, kind, value, applied in self._hall:
            flux_density = applied if self._coupled is None else applied + self._coupled[:, elements]
            mobility = value
            if kind == 'coefficient' and np.any(flux_density) and np.any(value):
                mobility = value * isotropic_conductivity(base, elements, self.label)
            product[:, elements] = mobility * flux_density
        magnetic = np.any(product != 0.0, axis=0)
        if not magnetic.any():
            return (base if change is None else piezoresistive_tensor(base, change, self.label)), False
        if self.axisymmetric:
            product[2] = -product[2]
        # elements without b keep the closed symmetric inverse; the others take the general one
        if change is not None:
            quiet = np.where(magnetic, 0.0, change)
            result = np.array(piezoresistive_tensor(base, quiet, self.label), dtype=np.float64, copy=True)
        else:
            result = np.array(base, dtype=np.float64, copy=True)
        elements = np.flatnonzero(magnetic)
        dims = base.shape[1]
        conductivity = isotropic_conductivity(base, elements, self.label)
        b_x, b_y, b_z = product[:, elements]
        resistivity = np.zeros((elements.size, 3, 3))
        resistivity[:, np.arange(3), np.arange(3)] = 1.0
        if change is not None:
            xx, yy, zz, yz, xz, xy = change[:, elements]
            for (row, column), values in (((0, 0), xx), ((1, 1), yy), ((2, 2), zz), ((1, 2), yz), ((2, 1), yz),
                                          ((0, 2), xz), ((2, 0), xz), ((0, 1), xy), ((1, 0), xy)):
                resistivity[:, row, column] += values
            if float(np.linalg.eigvalsh(resistivity)[:, 0].min()) <= 0.0:   # so sigma has a positive symmetric part
                raise ValueError(f'{self.label}: I + Delta rho / rho0 is not positive definite (a resistivity change '
                                 'beyond the range of the linear law)')
        for (row, column), values in (((0, 1), -b_z), ((1, 0), b_z), ((0, 2), b_y), ((2, 0), -b_y),
                                      ((1, 2), -b_x), ((2, 1), b_x)):
            resistivity[:, row, column] += values
        result[elements] = conductivity[:, None, None] * np.linalg.inv(resistivity)[:, :dims, :dims]
        return result, True


def check_boundaries(tensor, elements, mirror_faces, rotations, label) -> None:
    """ValueError when the tensor of `elements` does not fit the model's boundaries: a mirror plane needs no coupling
    between its normal and the directions in it (the image half would have the opposite field), a rotation-sector
    condition (rotations: (name, SymmetryMap), ...) a tensor that its turn leaves as it is."""
    if not elements.size:
        return
    values = tensor[elements]
    limit = _SYMMETRY_TOLERANCE * np.abs(values).max(initial=0.0)
    dims = values.shape[1]
    for face in sorted(mirror_faces):
        axis = 'xyz'.index(face[0])
        others = [other for other in range(dims) if other != axis]
        if max(np.abs(values[:, axis, others]).max(), np.abs(values[:, others, axis]).max()) > limit:
            raise ValueError(f'{label}: the conductivity with the Hall effect / magnetoresistance couples the currents '
                             f'along and across the mirror plane {face}: the mirrored half would have the opposite '
                             'magnetic field, not the same one; model the whole structure (remove the symmetry)')
    for name, symmetry in rotations:
        turn = symmetry.matrix()
        if np.abs(np.einsum('ij,mjk,lk->mil', turn, values, turn) - values).max() > limit:
            raise ValueError(f"{label}: the conductivity with the Hall effect / magnetoresistance changes under the "
                             f"turn of the periodic condition '{name}': only a flux density (or a magnetisation) along "
                             'the rotation axis repeats from sector to sector; model the whole structure')
