"""Off-diagonal permittivity of the tetrahedral Nedelec EM solves (em_fdfd_3d on tetrahedra): crystals at any angle
(symmetric eps_xy / eps_xz / eps_yz) and gyrotropic, magneto-optic media (gyration vector) as TensorMaterials3D, held
beside the diagonal element materials only for the elements that have them; the rules of what a tensor medium may touch
(mirror planes, port and far-field faces)."""
# Convention (exp(+j omega t), the one of em_fdfd_hz and em_modes: model.schema GYRATION_PROPERTY_NAMES): relative
#   D = eps E + j E x g,   eps_ij = eps_ji (symmetric part) + j e_ijk g_k:
#   eps_xy = s_xy + j g_z, eps_yx = s_xy - j g_z;  eps_yz = s_yz + j g_x, eps_zy = s_yz - j g_x;
#   eps_zx = s_xz + j g_y, eps_xz = s_xz - j g_y.
# g is parallel to the magnetisation (its sign is the material's) and flips with it; real g: a Hermitian tensor, no
# loss. Along g the eigenwaves are E ~ (1, +j) with n^2 = eps - g and (1, -j) with n^2 = eps + g (g along +z), so a
# linear polarisation turns about +g (right hand) by -k0 d (sqrt(eps + g) - sqrt(eps - g)) / 2 ~ -pi g d / (lambda n)
# whichever way the wave runs: the rotation adds up on a return trip (non-reciprocal).
# Assembly (fem3d._assemble): the element's diagonal mass block (unchanged) plus fem.assembly3d
# nedelec_off_diagonal_blocks_3d. In the PML shell S = diag(s_x, s_y, s_z): eps' = det S S^-1 eps S^-1 (xy by s_z, xz
# by s_y, yz by s_x; g by s_x, s_y, s_z per component), consistent with the diagonal Lambda. Limit of any such layer:
# in a crystal tilted against the shell normal, waves near grazing whose phase and group velocity along the normal have
# opposite signs are amplified, not absorbed (a window of angles that grows with the birefringence; negligible for the
# few percent of optical crystals).
# Consequences: the symmetric part keeps M complex symmetric (LDL^T, Rayleigh polish, adjoint on the forward factor).
# A gyration makes M nonsymmetric (Hermitian without loss): FEMSystem3D.symmetric False, so every factor is a general
# LU, no polish, no adjoint (refused), S_ij(g) = S_ji(-g) instead of S = S^T. Port and impedance terms stay symmetric
# matrices of their own; the border U^T of low-rank ports is the port's mode test, not a transpose of A.
# Conjugated uses take both parts: loss = -(omega eps0 / 2) Im(x^H M x) and w_e = eps0 / 4 Re(E^H eps E), where a real
# g adds -2 g . (Re E x Im E) to E^H eps E.
# Mirror planes (symmetric / antisymmetric faces, normal a): the image of a tensor is R eps R, so entries holding a
# once (xy, xz for a = x) must vanish; g is an axial vector: its component along a keeps its sign, the others flip, so
# only g parallel to a is the drawn structure's own image.
# Coupled entries (TensorMaterials3D.coupled: the shear strain of solid_em_strain_optic_3d) are no part of a drawn
# crystal: across a mirror plane of the model the strain is mirrored too, so they change sign as the image needs and the
# plane stays exact. They are small (|s_ij| / eps ~ 1e-3 at a strain of 1e-3), so a port or far-field face, whose waves
# know a diagonal medium, reports them and refuses only above COUPLED_FACE_LIMIT.
# Wave ports (normal d) take the symmetric entry between their two in-plane axes, drawn or coupled (in_plane_shear):
# their modes stay even in beta. Entries between d and an in-plane axis make the mode problem linear in beta with a
# backward mode that is no mirror image of the forward one, and a gyration (also along d) makes S non-reciprocal and the
# modes orthogonal to those of the reversed field only: both refused there (refuse_tensor_face normal_axis).
from dataclasses import dataclass

import numpy as np

from ...core.constants import EPS0
from ...fem.assembly3d import nedelec_off_diagonal_blocks_3d
from ...model.schema import GYRATION_PROPERTY_NAMES
from .boundaries3d import AXES, MIRROR_TYPES_3D

SHEAR_ARRAYS = ('eps_xy', 'eps_xz', 'eps_yz')        # symmetric entries, fem.assembly3d pair order
GYRATION_ARRAYS_3D = tuple(GYRATION_PROPERTY_NAMES)   # g_x, g_y, g_z
TENSOR_ARRAYS = SHEAR_ARRAYS + GYRATION_ARRAYS_3D     # MaterialGrid arrays, allocated when a material sets them
_SHEAR_PAIRS = ((0, 1), (0, 2), (1, 2))
# source slots of FEMResonancePhysics3D that add a coupled change to a symmetric entry (not in the type's source_slots:
# only a coupling that computes them knows them)
SHEAR_SHIFT_SLOTS = {f'{name}_shift': name for name in SHEAR_ARRAYS}
COUPLED_FACE_LIMIT = 0.01   # |s_ij| / sqrt(eps_ii eps_jj): polarisation mixing left out at a face, amplitude ~ this
_TENSOR_CONSEQUENCE = ('the diagonal of the permittivity tensor is used there and the off-diagonal terms and the '
                       'gyration are left out')


@dataclass(frozen=True, eq=False)
class TensorMaterials3D:
    """Off-diagonal relative permittivity of some mesh elements (module header): elements (k,) int64 ascending, shear
    (k, 3) = (s_xy, s_xz, s_yz) or None, gyration (k, 3) = (g_x, g_y, g_z) or None (both real or complex); coupled:
    (k, 3) the part of shear a coupling added (None: all of it is the materials' own; module header)."""
    elements: np.ndarray
    shear: object = None
    gyration: object = None
    coupled: object = None

    @property
    def gyrotropic(self) -> bool:
        """Some element has a gyration (the assembled mass matrix is then not symmetric)."""
        return self.gyration is not None

    @property
    def lossless(self) -> bool:
        """The off-diagonal terms absorb nothing (real shear and real gyration)."""
        return not any(values is not None and np.iscomplexobj(values) and np.any(values.imag != 0.0)
                       for values in (self.shear, self.gyration))

    def positions(self, elements) -> tuple:
        """(positions in `elements` (int (m,)) of those with off-diagonal terms, their rows here)."""
        elements = np.asarray(elements, dtype=np.int64)
        rows = np.minimum(np.searchsorted(self.elements, elements), len(self.elements) - 1)
        found = np.flatnonzero(self.elements[rows] == elements)
        return found, rows[found]

    def matrices(self, elements):
        """(m, 3, 3) complex off-diagonal tensors T of `elements` (0 where an element has none; T E: matmul), None when
        no listed element has any."""
        found, rows = self.positions(elements)
        if not found.size:
            return None
        tensors = np.zeros((len(elements), 3, 3), dtype=np.complex128)
        if self.shear is not None:
            for column, (i, j) in enumerate(_SHEAR_PAIRS):
                tensors[found, i, j] = tensors[found, j, i] = self.shear[rows, column]
        if self.gyration is not None:   # j e_ijk g_k: yz + j g_x, zx + j g_y, xy + j g_z
            for k, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
                tensors[found, i, j] += 1j * self.gyration[rows, k]
                tensors[found, j, i] -= 1j * self.gyration[rows, k]
        return tensors

    def blocks(self, dofs, rows, stretches=None, degree=None) -> np.ndarray:
        """(r, n, n) mass blocks of the off-diagonal terms of the elements at `rows` (nedelec_off_diagonal_blocks_3d;
        stretches: the PML shell's points -> (..., 3) complex (s_x, s_y, s_z))."""
        parts = [None if values is None or not np.any(values[rows]) else values[rows]
                 for values in (self.shear, self.gyration)]
        if parts[0] is None and parts[1] is None:   # not reached from from_values (it lists non-zero elements only)
            return np.zeros((len(rows), dofs.n_local, dofs.n_local))
        return nedelec_off_diagonal_blocks_3d(dofs, self.elements[rows], *parts, stretches=stretches, degree=degree)

    def added(self, mass, dofs, chunk, stretches=None, degree=None) -> np.ndarray:
        """The mass blocks (m, n, n) of the elements `chunk` with their off-diagonal terms: `mass` itself when no listed
        element has any, else a new array (the caller's energy blocks may view the old one)."""
        found, rows = self.positions(chunk)
        if not found.size:
            return mass
        extra = self.blocks(dofs, rows, stretches, degree)
        mass = np.array(mass, dtype=np.result_type(mass, extra))
        mass[found] += extra
        return mass

    def positive_definite(self, eps) -> bool:
        """Whether the real symmetric tensors Re(diag(eps) + shear) of the elements are positive definite (eps
        (n_elements, 3) complex): False with a gyration, whose matrix is complex Hermitian (the real-spectrum rule of
        the eigen search does not apply)."""
        if self.gyrotropic:
            return False
        tensors = self.matrices(self.elements).real
        axis = np.arange(3)
        tensors[:, axis, axis] += eps[self.elements].real
        return bool(np.linalg.eigvalsh(tensors)[:, 0].min() > 0.0)

    def absorbed(self, dofs, rows, local, omega, degree=None) -> np.ndarray:
        """float64 (r, c) loss [W] of the off-diagonal terms, -(omega eps0 / 2) Im(x^H M x) of the local coefficients
        (r, n, c) of the elements at `rows`."""
        products = np.matmul(self.blocks(dofs, rows, degree=degree), local)
        return -0.5 * float(omega) * EPS0 * np.einsum('rnc,rnc->rc', np.conj(local), products).imag

    def quadratic(self, elements, field):
        """float64 (p,) Re(E^H T E) of fields (p, 3) in their elements (p,) (>= 0), 0 without any."""
        tensors = self.matrices(elements)
        if tensors is None:
            return np.zeros(len(field))
        return np.einsum('pi,pij,pj->p', np.conj(field), tensors, field).real

    def same_as(self, other) -> bool:
        """Equal elements and values (a kept assembly's snapshot against the current materials)."""
        if other is None or not np.array_equal(self.elements, other.elements):
            return False
        return all((mine is None) == (theirs is None) and (mine is None or np.array_equal(mine, theirs))
                   for mine, theirs in ((self.shear, other.shear), (self.gyration, other.gyration)))

    def set_names(self) -> tuple:
        """TENSOR_ARRAYS names with a non-zero value."""
        return self._names(self.shear)

    def drawn_names(self) -> tuple:
        """TENSOR_ARRAYS names with a non-zero value of the materials' own (without the coupled part)."""
        return self._names(self._drawn_shear())

    def _drawn_shear(self):
        """(k, 3) shear of the materials alone (coupled float64 as it was added: exact zeros where they have none)."""
        if self.shear is None or self.coupled is None:
            return self.shear
        return np.where(self.shear == self.coupled, 0.0, self.shear - self.coupled)

    def drawn(self, rows, normal_axis=None) -> np.ndarray:
        """Bool per row of `rows`: the materials themselves have off-diagonal terms there (normal_axis: without the
        symmetric entry between the two other axes)."""
        found = np.zeros(len(rows), dtype=bool)
        for values, columns in ((self._drawn_shear(), shear_columns(normal_axis)), (self.gyration, [0, 1, 2])):
            if values is not None:
                found |= np.any(values[rows][:, columns] != 0.0, axis=1)
        return found

    def in_plane_shear(self, elements, normal_axis):
        """(m,) symmetric entry (coupled part included) between the two axes other than normal_axis of `elements`, None
        when it is 0 in all."""
        if self.shear is None:
            return None
        found, rows = self.positions(elements)
        column = next(column for column, pair in enumerate(_SHEAR_PAIRS) if normal_axis not in pair)
        values = np.zeros(len(elements), dtype=self.shear.dtype)
        values[found] = self.shear[rows, column]
        return values if np.any(values != 0.0) else None

    def _names(self, shear) -> tuple:
        names = []
        for arrays, values in ((SHEAR_ARRAYS, shear), (GYRATION_ARRAYS_3D, self.gyration)):
            if values is not None:
                names += [name for column, name in enumerate(arrays) if np.any(values[:, column] != 0.0)]
        return tuple(names)


def shear_columns(normal_axis=None) -> list:
    """Columns of the shear entries a face cannot take: all, or those holding normal_axis (a wave port's)."""
    return [column for column, pair in enumerate(_SHEAR_PAIRS) if normal_axis is None or normal_axis in pair]


def tensor_materials(shear, gyration, pec, coupled=None):
    """TensorMaterials3D of per-element values over the whole mesh (shear / gyration (n_elements, 3) or None; coupled:
    (n_elements, 3) added to shear by a coupling), None when every value outside the PEC elements (bool (n_elements,))
    is 0; ValueError for a non-finite value."""
    if coupled is not None:
        coupled = np.asarray(coupled, dtype=np.float64)
        shear = coupled if shear is None else np.asarray(shear) + coupled
    live = ~np.asarray(pec, dtype=bool)
    used = np.zeros(live.size, dtype=bool)
    parts = []
    for name, values in (('off-diagonal permittivity', shear), ('gyration', gyration)):
        if values is None:
            parts.append(None)
            continue
        values = np.asarray(values)
        if values.shape != (live.size, 3):
            raise ValueError(f'{name}: per-element values of shape {values.shape}, expected ({live.size}, 3)')
        if not np.all(np.isfinite(values[live])):
            raise ValueError(f'{name}: non-finite values')
        nonzero = live & np.any(values != 0.0, axis=1)
        used |= nonzero
        parts.append(values if nonzero.any() else None)
    elements = np.flatnonzero(used)
    if not elements.size:
        return None
    return TensorMaterials3D(elements, *(None if values is None else values[elements] for values in parts),
                             coupled=None if coupled is None or parts[0] is None else coupled[elements])


def broken_mirrors(names, face_types) -> dict:
    """{face: names of TENSOR_ARRAYS that its mirror plane does not keep (module header)} of the mirror faces among
    face_types {face: boundary type}, for the non-zero arrays `names`."""
    broken = {}
    for face, kind in face_types.items():
        if kind not in MIRROR_TYPES_3D:
            continue
        axis = face[0]
        wrong = [name for name in names
                 if (name in SHEAR_ARRAYS and axis in name[-2:]) or (name in GYRATION_ARRAYS_3D and name[-1] != axis)]
        if wrong:
            broken[face] = tuple(wrong)
    return broken


def mirror_refusal(names, face_types):
    """(message, consequence) of a mirror plane that the off-diagonal terms do not keep, None when all do."""
    broken = broken_mirrors(names, face_types)
    if not broken:
        return None
    listed = '; '.join(f"{face}: {', '.join(wrong)}" for face, wrong in broken.items())
    return (f'a mirror face needs a permittivity tensor that is its own mirror image, which these terms are not '
            f'({listed}). Allowed at a mirror face normal to an axis: off-diagonal terms between the two other axes, '
            'and a gyration along that axis (magnetisation is an axial vector: the image reverses the components in '
            'the mirror plane); model that side whole instead',
            'the image half then holds the mirrored crystal (those off-diagonal terms with the opposite sign) and the '
            'reversed magnetisation, not a uniform continuation of the drawn material')


def face_types_of(boundary_config) -> dict:
    """{face: boundary type} of a BoundaryConfig3D."""
    return {f'{axis}_{side}': getattr(boundary_config, f'{axis}_{side}') for axis in AXES for side in ('lo', 'hi')}


def tensor_face_problem(fem, elements, omega, normal_axis=None) -> str:
    """'' when none of `elements` (the live owners of a port or far-field face) is of a material with off-diagonal terms
    at omega (a coupled part apart), else a text for the refusal of that face (its modes / plane waves know diagonal
    media only; normal_axis: a wave port, which takes the entry between its in-plane axes)."""
    tensors = fem.element_tensors(omega)
    if tensors is None or not len(elements):
        return ''
    found, rows = tensors.positions(elements)
    drawn = int(np.count_nonzero(tensors.drawn(rows, normal_axis)))
    if not drawn:
        return ''
    taken = () if normal_axis is None else tuple(name for column, name in enumerate(SHEAR_ARRAYS)
                                                 if column not in shear_columns(normal_axis))
    names = [name for name in tensors.drawn_names() if name not in taken]
    return (f'{drawn / len(elements):.0%} of its triangles touch a medium with off-diagonal permittivity or a '
            f"gyration ({', '.join(names)})")


def coupled_shear_ratio(fem, elements, omega, normal_axis=None) -> float:
    """Largest |s_ij| / sqrt(|eps_ii eps_jj|) of the coupled off-diagonal changes of `elements` at omega, 0.0 without
    any (normal_axis: of the entries holding that axis)."""
    tensors = fem.element_tensors(omega)
    if tensors is None or tensors.coupled is None or not len(elements):
        return 0.0
    found, rows = tensors.positions(elements)
    if not found.size:
        return 0.0
    eps = np.abs(np.asarray(fem.element_materials(omega)[0])[np.asarray(elements, dtype=np.int64)[found]])
    scale = np.stack([np.sqrt(np.maximum(eps[:, i] * eps[:, j], 1e-30)) for i, j in _SHEAR_PAIRS], axis=1)
    return float((np.abs(tensors.coupled[rows]) / scale)[:, shear_columns(normal_axis)].max())


def refuse_tensor_face(check, fem, elements, omega, what, key, normal_axis=None) -> None:
    """model_check refusal of a face (what: its text) on a medium with off-diagonal terms (tensor_face_problem) or
    large coupled ones; small coupled ones are a warning (module header). normal_axis (0..2): a wave port's normal,
    whose modes take the symmetric entry between the two other axes."""
    problem = tensor_face_problem(fem, elements, omega, normal_axis)
    if problem:
        turn = ('turn the crystal so that its axes follow the face' if normal_axis is None else
                f'turn the crystal so that one of its principal axes is {AXES[normal_axis]}, the normal of the port '
                '(any angle of the two others in the port plane works)')
        check.refuse(f'{what}: {problem}; end that material at least one element before the face (a layer of the same '
                     f'diagonal permittivity without those entries), or {turn}',
                     f'{_TENSOR_CONSEQUENCE}, so the waves there are not the medium\'s own: part of every '
                     'wave is reflected and converted at the face, and amplitudes are off by about that share',
                     key=key)
    ratio = coupled_shear_ratio(fem, elements, omega, normal_axis)
    if ratio <= 0.0:
        return
    message = (f'{what}: a coupled strain gives its medium off-diagonal permittivity changes up to {ratio:.2g} of the '
               'diagonal')
    consequence = ('the waves of the face are those of the diagonal permittivity, so about that share of an amplitude '
                   'is reflected or converted there')
    if ratio > COUPLED_FACE_LIMIT:
        check.refuse(f'{message}; move the face away from the stressed region', consequence, key=(key, 'coupled'))
    else:
        check.warn(message, consequence, key=(key, 'coupled'))
