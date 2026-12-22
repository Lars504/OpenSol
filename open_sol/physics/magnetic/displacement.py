"""Displacement current of the magnetic A types (setting displacement_current of magnetic_fields_ac, _ac_3d,
magnetic_fields_transient and _transient_3d): the setting name, the validation limits, the solvers' permittivity reads
and the time-domain rate state. Frequency domain: the complex admittivity sigma_dc + j omega eps0 eps_dc replaces
sigma_dc in the eddy term. Time domain: the eddy term sigma dA/dt gains eps d2A/dt2 (E = -dA/dt), stepped as the
first-order system A' = R, eps R' + sigma R + curl nu curl A = J with the field's own scheme (backward Euler / variable
BDF2, core.time_stepping.bdf_coefficients) on both A and the rate R; R is eliminated, so the step matrix is K +
(c0 / dt) M_sigma + (c0 / dt)^2 M_eps (symmetric positive definite) and the state carries R_n (BDF2 also R_n-1)
beside A_n (A_n-1): rate_history, displacement_load, acceleration, electric_energy. numpy only (no backend, no model
imports): the definitions and the solvers share it."""
import numpy as np

from ...core.constants import EPS0

DISPLACEMENT_SETTING = 'displacement_current'
# omega eps0 eps_dc / sigma_dc of every conductor (2D also (k L)^2 of the insulators, k the wavenumber, L the window
# diagonal) below this: the setting changes nothing visible (validation warning)
NO_EFFECT_RATIO = 1e-6
# window diagonal over the wavelength in an insulator above this: full-wave regime (validation warning)
ELECTRICALLY_SMALL = 1.0 / 20.0
# magnetic_fields_ac_3d: where the displacement current flows (setting displacement_region, with displacement_current)
DISPLACEMENT_REGION_SETTING = 'displacement_region'
CONDUCTORS_ONLY = 'conductors'   # element axes with sigma_dc > 0; the insulators stay quasi-static (gauge term)
EVERYWHERE = 'everywhere'        # every element, insulators included: the full wave equation in the closed window
DISPLACEMENT_REGIONS = (CONDUCTORS_ONLY, EVERYWHERE)
# 'everywhere': estimated relative round-off of the electric (gradient) part of A (breakdown_error): warning / refusal
BREAKDOWN_WARNING = 1e-4
BREAKDOWN_LIMIT = 1e-2
# curl-curl over mass diagonal of the degree-1 edge elements of a regular tetrahedron of edge h: 8 / 0.35 = 23 / h^2 (by
# hand); degree 2 about 4 x (uncalibrated): the validation's guess of breakdown_error from the mean element size
DIAGONAL_RATIO = {1: 23.0, 2: 92.0}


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


def displaced_everywhere(settings_values) -> bool:
    """displacement_current on with displacement_region 'everywhere' (resolved setting values of
    magnetic_fields_ac_3d)."""
    return bool(settings_values.get(DISPLACEMENT_SETTING)) and (
        settings_values.get(DISPLACEMENT_REGION_SETTING) == EVERYWHERE)


def breakdown_error(stiffness, mass) -> float:
    """Low-frequency breakdown of curl nu curl + j omega (sigma + j omega eps): the estimated relative round-off of the
    gradient part of A (the electric field of the charges). The curl-curl part vanishes on gradients only by
    cancellation, which leaves about machine epsilon x its entries beside omega^2 eps, the term that fixes them:
    epsilon x max |K_ii| / |M_ii| over the rows (stiffness: diagonal of K; mass: of the j omega sigma - omega^2 eps
    part), ~ 5e-15 / (k h)^2 in an insulator of element size h; inf where a row has no mass."""
    stiffness, mass = np.abs(stiffness), np.abs(mass)
    if not stiffness.size:
        return 0.0
    if not (mass > 0.0).all():
        return float('inf')
    return float(np.finfo(np.float64).eps * (stiffness / mass).max())


def absolute_permittivity(relative) -> np.ndarray:
    """eps0 eps_dc [F/m] of relative values (any shape)."""
    return EPS0 * np.asarray(relative, dtype=np.float64)


# ---- time domain: the rate state R = dA/dt (both transient types) ----
def rate_history(weight, weight_previous, rate, previous_rate, label) -> np.ndarray:
    """w_n R_n + w_previous R_n-1 of the step (the scheme's weights of A applied to the rate state; backward Euler and
    a restart need R_n only). RuntimeError when the weights need R_n-1 and none is kept."""
    history = weight * rate
    if weight_previous:
        if previous_rate is None:
            raise RuntimeError(f'{label}: a BDF2 step needs the rate one step back (displacement current), but none is '
                               'kept')
        history = history + weight_previous * previous_rate
    return history


def displacement_load(mass, scale, dt, history, rates) -> np.ndarray:
    """M_eps (scale history + rates) / dt: the step's right-hand side of the displacement term (history = w_n A_n +
    w_previous A_n-1, rates = rate_history, scale = c0 / dt), so that M_eps acceleration = scale^2 M_eps A_n+1 -
    this."""
    return mass @ ((scale * history + rates) / dt)


def acceleration(rate, scale, dt, rates) -> np.ndarray:
    """d2A/dt2 of the step: (c0 R_n+1 - rate_history) / dt with R_n+1 = rate (c0 / dt = scale)."""
    return scale * rate - rates / dt


def electric_energy(mass, rate) -> float:
    """(1/2) R . M_eps R: the stored electric energy eps |E|^2 / 2 of the rate state (E = -R)."""
    return 0.5 * float(rate @ (mass @ rate))
