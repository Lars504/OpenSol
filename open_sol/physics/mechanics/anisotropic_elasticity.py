"""Elastic constants of the nonlinear solids per mesh element: ElementElasticity (youngs_modulus / poisson_ratio or the
c_ij entries, the solid mask, the modulus their length scales and penalties use) with the coefficients of the linear
system, and PointStiffness, the anisotropic C of a linear_elastic group of points. Host numpy float64."""
# The c_ij entries, their Voigt order and the fallback per component are those of the linear solids (stiffness.py,
# stiffness3d.py): an element counts as anisotropic when a material sets one of its entries (an isotropic-pattern entry
# at any value, a coupling entry when != 0); all others keep E and nu, so solids of both kinds share one mesh.
# sigma_ij = C_ijkl H_kl of the index pairs of the F layout: C_ab = C_V[v(a), v(b)], v = the Voigt row of a pair; the
# engineering shear of the Voigt strain is the sum H_kl + H_lk, so no factor enters. 2D: C is the block (1, 2, 3, 6) and
# strains S_4 = S_5 = 0; the stresses T_4, T_5 of a crystal with c_I4 / c_I5 are not carried (as solid_mechanics).
import numpy as np

from ...core.backend import to_host
from ...fem.elasticity3d import isotropic_matrix_3d
from .materials import ISOTROPIC_PATTERN_3D, STIFFNESS_TENSOR_ARRAYS, STIFFNESS_TENSOR_ARRAYS_3D
from .stiffness import (HOOP_NAMES, OPERATOR_NAMES, check_plane_stiffness, check_positive_definite, element_stiffness,
                        operator_coefficients)
from .stiffness3d import check_positive_definite_3d, element_stiffness_3d

_PLANE_VOIGT = '1236'
_PLANE_ROWS = np.array([0, 3, 3, 1, 2])                    # (xx, xy, yx, yy, zz) in the order 1236
_FULL_ROWS = np.array([0, 5, 4, 5, 1, 3, 4, 3, 2])         # (i, j) at 3 i + j in the order 123456
_MATERIAL_PRODUCTS = 16      # up to this many distinct stiffnesses the stress is one matrix product per material
_DEFINITE_TOLERANCE = 1e-9   # as stiffness.py: smallest / largest eigenvalue of a positive definite matrix


class PointStiffness:
    """Anisotropic C of a group of points: matrices (m, k, k) at the index pairs of the F layout (k = 5 or 9), row (N,)
    = the matrix of each point, scale: a factor per point (temperature) or None."""

    def __init__(self, matrices, row, scale=None):
        self.matrices, self.row, self.scale = matrices, row, scale

    def scaled(self, factor):
        return PointStiffness(self.matrices, self.row, np.broadcast_to(factor, self.row.shape))

    def tangent(self) -> np.ndarray:
        """(N, k, k) C per point (a fresh array)."""
        tangent = self.matrices[self.row]
        if self.scale is not None:
            tangent *= self.scale[:, None, None]
        return tangent

    def stress(self, deformation, layout) -> np.ndarray:
        """(N, 3, 3) sigma = C : (F - I) at F rows of the layout the matrices belong to."""
        if deformation.shape[1] != self.matrices.shape[1]:
            raise ValueError(f'the stiffness belongs to rows of {self.matrices.shape[1]} deformation components, got '
                             f'{deformation.shape[1]}')
        gradient = deformation - layout.identity
        pairs = np.empty_like(gradient)
        if len(self.matrices) > _MATERIAL_PRODUCTS:   # a graded crystal: a matrix per element
            pairs = np.einsum('nab,nb->na', self.matrices[self.row], gradient)
        else:
            for index, matrix in enumerate(self.matrices):
                rows = self.row == index
                pairs[rows] = gradient[rows] @ matrix   # C is symmetric
        if self.scale is not None:
            pairs *= self.scale[:, None]
        stress = np.zeros((len(pairs), 3, 3))
        stress[:, layout.rows, layout.columns] = pairs
        return stress


class ElementElasticity:
    """Elastic constants of the mesh elements: youngs, poisson (n_elements,) as painted, solid (bool), modulus
    (n_elements,) [Pa]: youngs_modulus, on c_ij elements the largest Young's modulus 1 / (C^-1)_II along a model axis
    (contact penalties, cohesive zones), tensor (bool: a c_ij element) or None without any, indefinite: an accepted
    (model_check) stiffness that is not positive definite."""

    def __init__(self, youngs, poisson, solid):
        self.youngs, self.poisson, self.solid = youngs, poisson, solid
        self.modulus = youngs
        self.tensor = None
        self.indefinite = False
        self._matrices = self._row = None

    def set_tensor(self, tensor, matrices, pair_rows) -> None:
        """The Voigt matrices (m, v, v) of the `tensor` elements (bool mask, in element order)."""
        self.tensor = tensor
        distinct, inverse = np.unique(matrices.reshape(len(matrices), -1), axis=0, return_inverse=True)
        distinct = distinct.reshape(-1, *matrices.shape[1:])
        inverse = np.asarray(inverse).reshape(-1)
        self._matrices = distinct[:, pair_rows[:, None], pair_rows[None, :]]
        self._row = np.full(tensor.size, -1, dtype=np.int64)
        self._row[tensor] = inverse
        eigenvalues = np.linalg.eigvalsh(distinct)
        definite = eigenvalues[:, 0] > _DEFINITE_TOLERANCE * eigenvalues[:, -1]
        self.indefinite = not definite.all()   # accepted through model_check
        moduli = np.diagonal(distinct, axis1=1, axis2=2)[:, :3].max(axis=1)
        compliance = np.linalg.inv(distinct[definite])
        moduli[definite] = 1.0 / np.diagonal(compliance, axis1=1, axis2=2)[:, :3].min(axis=1)
        self.modulus = self.youngs.copy()
        self.modulus[tensor] = moduli[inverse]

    def largest_modulus(self) -> float:
        return float(self.modulus[self.solid].max())

    def columns(self) -> tuple:
        """Per-element arrays (n_elements(, components)) in which two materials differ (0 off the solid)."""
        columns = tuple(np.where(self.solid, values, 0.0) for values in (self.modulus, self.poisson))
        if self.tensor is None:
            return columns
        matrices = np.zeros((self.solid.size, self._matrices[0].size))
        matrices[self.tensor] = self._matrices[self._row[self.tensor]].reshape(-1, matrices.shape[1])
        return (*columns, matrices)

    def tensor_points(self, elements) -> np.ndarray:
        """Bool per point: its element (index per point) has c_ij entries."""
        return np.zeros(len(elements), dtype=bool) if self.tensor is None else self.tensor[elements]

    def point_stiffness(self, elements) -> PointStiffness:
        return PointStiffness(self._matrices, self._row[elements])


def _painted(materials, names, window) -> dict:
    """{c_ij: host values per element (NaN = unset, off the window too)} of the allocated arrays."""
    allocated = set(materials.property_names())
    return {name: np.where(window, np.asarray(to_host(getattr(materials, name)), dtype=np.float64).reshape(-1), np.nan)
            for name in names if name in allocated}


def _tensor_elements(tensor) -> np.ndarray:
    """Bool per element: a c_ij entry is set (couplings: != 0)."""
    marks = [np.isfinite(values) if name in ISOTROPIC_PATTERN_3D else np.isfinite(values) & (values != 0.0)
             for name, values in tensor.items()]
    return np.any(marks, axis=0)


def _isotropic_elasticity(materials, window, label) -> ElementElasticity:
    """The constants of E and nu, before a c_ij entry counts; ValueError for a poisson_ratio out of range."""
    youngs = np.asarray(to_host(materials.youngs_modulus), dtype=np.float64)
    poisson = np.asarray(to_host(materials.poisson_ratio), dtype=np.float64)
    solid = window & (youngs > 0.0)
    if np.any((poisson[solid] <= -1.0) | (poisson[solid] >= 0.5)):
        raise ValueError(f'{label()}: poisson_ratio must lie in (-1, 0.5) on every solid element')
    return ElementElasticity(youngs, poisson, solid)


def _require_solid(elasticity, label) -> None:
    if not elasticity.solid.any():
        raise ValueError(f'{label()}: no window element has youngs_modulus > 0 (or c_ij entries with c11 > 0)')


def _add_tensor(elasticity, stiffness, tensor, voigt, pair_rows, window) -> None:
    """Fold the c_ij elements into elasticity: solid mask of the filled stiffness and their matrices."""
    elasticity.solid = window & np.asarray(stiffness.solid, dtype=bool)
    members = _tensor_elements(tensor) & elasticity.solid
    if members.any():
        elasticity.set_tensor(members, voigt(members), pair_rows)


def plane_elasticity(materials, window, axisymmetric, label, model_check) -> tuple:
    """(ElementElasticity, {coefficient name: (n_elements,)} of ElasticFEMSystem.assemble) of a 2D solid (plane strain
    or axisymmetric: x r, y z, z hoop). ValueError: no solid element, poisson_ratio out of range, c16 / c26 / c36 in an
    axisymmetric solid; model_check.refuse: a c_ij block (1, 2, 3, 6; the zz row gives stress_zz) not positive
    definite."""
    elasticity = _isotropic_elasticity(materials, window, label)
    tensor = _painted(materials, STIFFNESS_TENSOR_ARRAYS, window)
    if not tensor or not _tensor_elements(tensor).any():
        _require_solid(elasticity, label)
        solid, youngs, poisson = elasticity.solid, elasticity.youngs, elasticity.poisson
        shear = youngs / (2.0 * (1.0 + poisson))
        lame = np.where(solid, youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * np.where(solid, poisson, 0.0))), 0.0)
        coefficients = {'c11': lame + 2.0 * shear, 'c12': lame, 'c22': lame + 2.0 * shear, 'c66': shear}
        if axisymmetric:
            coefficients.update(c13=lame, c23=lame, c33=lame + 2.0 * shear)
        return elasticity, coefficients
    stiffness = element_stiffness(*_lame(elasticity, window), tensor, np.float64)
    if axisymmetric:
        check_plane_stiffness(stiffness, label, True, True, 'axisymmetric', model_check)
    else:
        check_positive_definite(stiffness, _PLANE_VOIGT, label, 'plane strain: in-plane block and the zz row of '
                                'stress_zz', model_check)

    def voigt(members):
        return np.stack([np.stack([stiffness.entry(row, column)[members] for column in _PLANE_VOIGT], axis=1)
                         for row in _PLANE_VOIGT], axis=1)
    _add_tensor(elasticity, stiffness, tensor, voigt, _PLANE_ROWS, window)
    _require_solid(elasticity, label)
    coefficients = dict(zip(OPERATOR_NAMES, operator_coefficients(stiffness, False)))
    if axisymmetric:
        coefficients.update({name: stiffness[name] for name in HOOP_NAMES})
    return elasticity, coefficients


def solid_elasticity_3d(materials, window, label, model_check) -> tuple:
    """(ElementElasticity, (n_elements, 6, 6) Voigt matrices of ElasticSystem3D.assemble) of a 3D solid; refusals as
    plane_elasticity, for the full 6 x 6 matrix."""
    elasticity = _isotropic_elasticity(materials, window, label)
    tensor = _painted(materials, STIFFNESS_TENSOR_ARRAYS_3D, window)
    if not tensor or not _tensor_elements(tensor).any():
        _require_solid(elasticity, label)
        return elasticity, isotropic_matrix_3d(*_lame(elasticity, window))
    stiffness = element_stiffness_3d(*_lame(elasticity, window), tensor)
    check_positive_definite_3d(stiffness, label, model_check)
    _add_tensor(elasticity, stiffness, tensor, lambda members: stiffness.matrix[members], _FULL_ROWS, window)
    _require_solid(elasticity, label)
    return elasticity, stiffness.matrix


def _lame(elasticity, elements) -> tuple:
    """(lambda, mu) per element of E and nu on `elements` with E > 0, 0 elsewhere."""
    solid = elements & (elasticity.youngs > 0.0)
    poisson = np.where(solid, elasticity.poisson, 0.0)
    shear = np.where(solid, elasticity.youngs / (2.0 * (1.0 + poisson)), 0.0)
    return np.where(solid, elasticity.youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)), 0.0), shear
