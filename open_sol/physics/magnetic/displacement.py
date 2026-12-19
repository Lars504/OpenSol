"""Displacement current of the frequency-domain magnetic types (setting displacement_current of magnetic_fields_ac and
magnetic_fields_ac_3d): the setting name, the validation limits and the solvers' permittivity reads; the complex
admittivity sigma_dc + j omega eps0 eps_dc then replaces sigma_dc in the eddy term. numpy only (no backend, no model
imports): the definitions and the solvers share it."""
import numpy as np

from ...core.constants import EPS0

DISPLACEMENT_SETTING = 'displacement_current'
# omega eps0 eps_dc / sigma_dc of every conductor (2D also (k L)^2 of the insulators, k the wavenumber, L the window
# diagonal) below this: the setting changes nothing visible (validation warning)
NO_EFFECT_RATIO = 1e-6
# window diagonal over the wavelength in an insulator above this: full-wave regime (validation warning)
ELECTRICALLY_SMALL = 1.0 / 20.0


def permittivity_columns(materials, names, read, label):
    """(n, len(names)) host float64 eps_dc of the arrays `names` (read(name) -> host float64 (n,) values of the
    solver's items), None when no material set eps_dc (no array allocated: vacuum, 1 everywhere); an unallocated
    component reads 1. ValueError unless every value is finite and > 0."""
    present = set(materials.property_names())
    if present.isdisjoint(names):
        return None
    columns = [read(name) if name in present else None for name in names]
    size = next(column.size for column in columns if column is not None)
    values = np.stack([np.ones(size) if column is None else column for column in columns], axis=1)
    if not (np.isfinite(values).all() and (values > 0.0).all()):
        raise ValueError(f'{label}: eps_dc must be finite and > 0 wherever the displacement current is read')
    return values


def out_of_plane_permittivity(values, label) -> np.ndarray:
    """(n,) eps_dc seen by the out-of-plane field of a 2D type from (n, 2) xx / yy columns; NotImplementedError when
    they differ (an anisotropic eps_dc has no defined out-of-plane value here)."""
    if not np.array_equal(values[:, 0], values[:, 1]):
        raise NotImplementedError(f'{label}: the displacement current flows out of the plane, so it needs eps_dc_xx = '
                                  'eps_dc_yy (an anisotropic eps_dc has no defined out-of-plane value here): use the '
                                  'isotropic eps_dc')
    return values[:, 0]


def absolute_permittivity(relative) -> np.ndarray:
    """eps0 eps_dc [F/m] of relative values (any shape)."""
    return EPS0 * np.asarray(relative, dtype=np.float64)
