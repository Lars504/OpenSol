"""Stress measures derived from the stress components of a solid: the three principal stresses, the in-plane / space
direction of the largest one, the maximum shear and the hydrostatic pressure (display fields, probes, derived values),
and the criterion functions of the safety factor (equivalent stress f with f <= strength). Closed forms on numpy or
cupy arrays of any shape; nothing is stored."""
# Signs: tension > 0; principal_stress_1 >= principal_stress_2 >= principal_stress_3 (signed, not by magnitude);
# max_shear_stress = (s1 - s3) / 2 (the Tresca equivalent stress is twice that); hydrostatic_pressure = -(s1 + s2 + s3)
# / 3 (> 0 in compression).
# 2D solids: sigma_zz (plane strain / generalized plane strain: the constraint stress, plane stress: 0, axisymmetric:
# the hoop stress) is always principal; the in-plane pair is c +- r, c = (sxx + syy) / 2, r = hypot((sxx - syy) / 2,
# sxy), and the three are sorted. A solid with xz / yz shears (azimuthal order m >= 1, guided k_z modes) has no such
# form and its outputs do not hold them: shear_refusal.
# 3D: the trigonometric form: q = tr / 3, p = sqrt(|A - q I|^2 / 6), r = det((A - q I) / p) / 2, phi = acos(r) / 3,
# s1 = q + 2 p cos phi, s3 = q + 2 p cos(phi + 2 pi / 3), s2 = 3 q - s1 - s3, in float64: near a double value acos loses
# half the digits, an error of 1e-8 p there (float32 would lose 3e-4 p).
# The direction is the unit eigenvector n of s1, an axis without a sense: its sign is fixed by n . (4, 2, 1) >= 0 (2D
# (2, 1)), a cut away from the coordinate axes, so a tension along x, y or z shows as +1. It is 0 where s1 is (nearly)
# double, and in 2D where s1 is the out-of-plane stress (n = z).
import math
from functools import partial

import numpy as np

from ...core.backend import array_module_of
from ...core.constants import DTYPE
from ...core.renderer import FieldInfo

PRINCIPAL_STRESSES = ('principal_stress_1', 'principal_stress_2', 'principal_stress_3')
PRINCIPAL_DIRECTIONS = ('principal_direction_x', 'principal_direction_y', 'principal_direction_z')
STRESS_MEASURES_2D = (*PRINCIPAL_STRESSES, *PRINCIPAL_DIRECTIONS[:2], 'max_shear_stress', 'hydrostatic_pressure')
STRESS_MEASURES_3D = (*PRINCIPAL_STRESSES, *PRINCIPAL_DIRECTIONS, 'max_shear_stress', 'hydrostatic_pressure')
# argument order of plane_measure / solid_measure (Voigt in 3D)
STRESS_COMPONENTS_2D = ('stress_xx', 'stress_yy', 'stress_zz', 'stress_xy')
STRESS_COMPONENTS_3D = ('stress_xx', 'stress_yy', 'stress_zz', 'stress_yz', 'stress_xz', 'stress_xy')

CRITERIA = ('von_mises', 'tresca', 'max_principal', 'mohr_coulomb')
_SLICE_CELLS = 1 << 20           # cells per float64 pass of in_slices (~25 temporaries of 8 MB)
_SINGLE_AXIS = 1e-6              # |cross product| / p^2 below which s1 counts as double (no direction)
_ISOTROPIC = 1e-6                # deviator / mean stress below which float32 noise would pick the direction (none)
_SIGN_WEIGHTS = (4.0, 2.0, 1.0)  # n . weights >= 0


def measure_field_infos(dimensions, pressure=True) -> dict:
    """{name: FieldInfo} of the measures of a 2D / 3D solid, all on_request; pressure False: without
    hydrostatic_pressure (the nonlinear solids list their own `pressure`)."""
    def signed(name, label, unit='Pa', parity='even'):
        return FieldInfo(name, label, unit=unit, signed=True, cmap='RdBu_r', parity=parity, on_request=True)
    infos = [signed('principal_stress_1', 'Principal stress 1 (largest)'),
             signed('principal_stress_2', 'Principal stress 2 (middle)'),
             signed('principal_stress_3', 'Principal stress 3 (smallest)')]
    infos += [signed(name, f'Direction of principal stress 1, {name[-1]} component', '1', f'polar_{name[-1]}')
              for name in PRINCIPAL_DIRECTIONS[:dimensions]]
    infos.append(FieldInfo('max_shear_stress', 'Maximum shear stress (Tresca)', unit='Pa', cmap='inferno',
                           parity='even', on_request=True))
    if pressure:
        infos.append(signed('hydrostatic_pressure', 'Hydrostatic pressure (compression > 0)'))
    return {info.name: info for info in infos}


def shear_refusal(physics) -> str:
    """'' or why a 2D solid has no stress measures: its stress outputs leave out the xz / yz shears."""
    order = getattr(physics, 'azimuthal_order', 0)
    if order:
        what = f'azimuthal order {order}'
    elif getattr(physics, 'guided', False):
        what = 'guided (2.5D) modes'
    else:
        return ''
    return (f'principal stresses, maximum shear and hydrostatic pressure are not available for {what}: the stress '
            'outputs do not hold the out-of-plane shears of such a solution')


def refuse_missing_shear(physics, name) -> None:
    """ValueError when a 2D solid cannot give stress measure `name` (shear_refusal)."""
    reason = shear_refusal(physics)
    if reason:
        raise ValueError(f"field '{name}': {reason}")


def principal_stresses_2d(stress_xx, stress_yy, stress_zz, stress_xy) -> tuple:
    """(s1, s2, s3) sorted, tension > 0, of a stress state whose z axis is principal."""
    xp = array_module_of(stress_xx)
    centre = 0.5 * (stress_xx + stress_yy)
    radius = xp.hypot(0.5 * (stress_xx - stress_yy), stress_xy)
    high, low = centre + radius, centre - radius
    return xp.maximum(high, stress_zz), xp.maximum(low, xp.minimum(high, stress_zz)), xp.minimum(low, stress_zz)


def principal_stresses_3d(stress_xx, stress_yy, stress_zz, stress_yz, stress_xz, stress_xy) -> tuple:
    """(s1, s2, s3) sorted, tension > 0, float64 (closed form of the header)."""
    return _principal_parts(*_double((stress_xx, stress_yy, stress_zz, stress_yz, stress_xz, stress_xy)))[0]


def _double(components) -> tuple:
    xp = array_module_of(components[0])
    return tuple(xp.asarray(values, dtype=np.float64) for values in components)


def _principal_parts(xx, yy, zz, yz, xz, xy) -> tuple:
    """((s1, s2, s3), p) of float64 components: p the deviator scale sqrt(|dev|^2 / 6)."""
    xp = array_module_of(xx)
    mean = (xx + yy + zz) / 3.0
    a, b, c = xx - mean, yy - mean, zz - mean
    scale = xp.sqrt((a * a + b * b + c * c + 2.0 * (yz * yz + xz * xz + xy * xy)) / 6.0)
    safe = xp.where(scale > 0.0, scale, 1.0)
    a, b, c, d, e, f = a / safe, b / safe, c / safe, yz / safe, xz / safe, xy / safe   # scaled: no cubed pascals
    half_determinant = 0.5 * (a * (b * c - d * d) - f * (f * c - d * e) + e * (f * d - b * e))
    angle = xp.arccos(xp.clip(half_determinant, -1.0, 1.0)) / 3.0
    first = mean + 2.0 * scale * xp.cos(angle)
    third = mean + 2.0 * scale * xp.cos(angle + 2.0 * math.pi / 3.0)
    return (first, 3.0 * mean - first - third, third), scale


def _principal_direction_2d(axis, xx, yy, zz, xy):
    """Component `axis` (0, 1) of the unit direction of s1: angle atan2(sxy, (sxx - syy) / 2) / 2; 0 where s1 is the
    out-of-plane stress or the in-plane state is isotropic."""
    xp = array_module_of(xx)
    half_difference = 0.5 * (xx - yy)
    radius = xp.hypot(half_difference, xy)
    angle = 0.5 * xp.arctan2(xy, half_difference)
    x, y = xp.cos(angle), xp.sin(angle)
    sign = xp.where(_SIGN_WEIGHTS[1] * x + _SIGN_WEIGHTS[2] * y >= 0.0, 1.0, -1.0)
    centre = 0.5 * (xx + yy)
    in_plane = (radius > _ISOTROPIC * abs(centre)) & (centre + radius >= zz)
    return xp.where(in_plane, sign * (x if axis == 0 else y), 0.0)


def _principal_direction_3d(axis, xx, yy, zz, yz, xz, xy):
    """Component `axis` of the unit eigenvector of s1: the largest cross product of two rows of A - s1 I; 0 where s1 is
    double."""
    xp = array_module_of(xx)
    (first, _, _), scale = _principal_parts(xx, yy, zz, yz, xz, xy)
    safe = xp.where(scale > 0.0, scale, 1.0)
    a, b, c = (xx - first) / safe, (yy - first) / safe, (zz - first) / safe
    d, e, f = yz / safe, xz / safe, xy / safe
    # rows (a, f, e), (f, b, d), (e, d, c)
    candidates = ((f * d - e * b, e * f - a * d, a * b - f * f),    # row 1 x row 2
                  (f * c - e * d, e * e - a * c, a * d - f * e),    # row 1 x row 3
                  (b * c - d * d, d * e - f * c, f * d - b * e))    # row 2 x row 3
    lengths = [xp.sqrt(sum(part * part for part in candidate)) for candidate in candidates]
    x, y, z = candidates[0]
    length = lengths[0]
    for candidate, other in zip(candidates[1:], lengths[1:]):
        better = other > length
        x, y, z = (xp.where(better, new, old) for new, old in zip(candidate, (x, y, z)))
        length = xp.where(better, other, length)
    sign = xp.where(_SIGN_WEIGHTS[0] * x + _SIGN_WEIGHTS[1] * y + _SIGN_WEIGHTS[2] * z >= 0.0, 1.0, -1.0)
    distinct = (length > _SINGLE_AXIS) & (scale > _ISOTROPIC * abs(xx + yy + zz) / 3.0)
    return xp.where(distinct, sign * (x, y, z)[axis] / xp.where(distinct, length, 1.0), 0.0)


def plane_measure(name, stress_xx, stress_yy, stress_zz, stress_xy):
    """STRESS_MEASURES_2D `name` of the stress components (arrays or 0-d values of one module) of a 2D solid."""
    if name == 'hydrostatic_pressure':
        return -(stress_xx + stress_yy + stress_zz) / 3.0
    if name in PRINCIPAL_DIRECTIONS[:2]:
        return _principal_direction_2d(PRINCIPAL_DIRECTIONS.index(name), stress_xx, stress_yy, stress_zz, stress_xy)
    if name not in STRESS_MEASURES_2D:
        raise ValueError(f"unknown 2D stress measure {name!r}; valid: {', '.join(STRESS_MEASURES_2D)}")
    principal = principal_stresses_2d(stress_xx, stress_yy, stress_zz, stress_xy)
    if name == 'max_shear_stress':
        return 0.5 * (principal[0] - principal[2])
    return principal[PRINCIPAL_STRESSES.index(name)]


def solid_measure(name, stress_xx, stress_yy, stress_zz, stress_yz, stress_xz, stress_xy):
    """STRESS_MEASURES_3D `name` of the stress components (Voigt order) of a 3D solid, float64."""
    components = _double((stress_xx, stress_yy, stress_zz, stress_yz, stress_xz, stress_xy))
    if name == 'hydrostatic_pressure':
        return -(components[0] + components[1] + components[2]) / 3.0
    if name in PRINCIPAL_DIRECTIONS:
        return _principal_direction_3d(PRINCIPAL_DIRECTIONS.index(name), *components)
    if name not in STRESS_MEASURES_3D:
        raise ValueError(f"unknown 3D stress measure {name!r}; valid: {', '.join(STRESS_MEASURES_3D)}")
    principal = _principal_parts(*components)[0]
    if name == 'max_shear_stress':
        return 0.5 * (principal[0] - principal[2])
    return principal[PRINCIPAL_STRESSES.index(name)]


def stress_components(dimensions) -> tuple:
    """Names of the stress components a measure of a 2D / 3D solid reads."""
    return STRESS_COMPONENTS_3D if dimensions == 3 else STRESS_COMPONENTS_2D


def in_slices(function, arrays, dtype=np.float64):
    """function(*arrays) (elementwise) as dtype, over slices of the first axis: its float64 temporaries stay small
    beside a device volume."""
    xp = array_module_of(arrays[0])
    shape = arrays[0].shape
    result = xp.empty(shape, dtype=dtype)
    if not result.size:
        return result
    rows = max(1, _SLICE_CELLS * shape[0] // result.size)
    for start in range(0, shape[0], rows):
        part = slice(start, start + rows)
        result[part] = function(*(values[part] for values in arrays))
    return result


def measure_field(name, dimensions, read, dtype=np.float64):
    """Measure `name` over the arrays read(component) gives (equal shapes, one module), as dtype."""
    measure = solid_measure if dimensions == 3 else plane_measure
    return in_slices(partial(measure, name), [read(component) for component in stress_components(dimensions)], dtype)


def display_measure(name, dimensions, read):
    """measure_field as the float32 of a renderer window."""
    return measure_field(name, dimensions, read, DTYPE)


def equivalent_stress(criterion, components, tensile=None, compressive=None):
    """Equivalent stress f [Pa] of a CRITERIA name on the stress components of a 2D (4) / 3D (6) solid; the material is
    within its limit while f <= the tensile (yield) strength. von_mises sqrt(3 J2); tresca s1 - s3; max_principal
    max(s1, 0) (Rankine: compression does not count); mohr_coulomb max(s1, 0) + (St / Sc) max(-s3, 0) of the
    strengths `tensile` St and `compressive` Sc (> 0): the Coulomb line s1 / St - s3 / Sc = 1 for s1 > 0 > s3, s1 = St
    in pure tension and s3 = -Sc in pure compression (confining pressure earns no extra strength: brittle
    Coulomb-Mohr)."""
    planar = len(components) == 4
    xp = array_module_of(components[0])
    if criterion == 'von_mises':
        components = _double(components)
        xx, yy, zz = components[:3]
        shears = components[3:]
        return xp.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * sum(s * s for s in shears))
    if criterion not in CRITERIA:
        raise ValueError(f"unknown strength criterion {criterion!r}; valid: {', '.join(CRITERIA)}")
    components = _double(components)
    first, _, third = principal_stresses_2d(*components) if planar else _principal_parts(*components)[0]
    if criterion == 'tresca':
        return first - third
    if criterion == 'max_principal':
        return xp.maximum(first, 0.0)
    ratio = tensile / compressive
    return xp.maximum(first, 0.0) + ratio * xp.maximum(-third, 0.0)
