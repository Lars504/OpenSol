"""Applied uniform fields beside model mirror planes, shared by every magnetic type: which applied-field components a
mirror plane admits (external_field_mirror_problems, check_external_field) and the reference point of the applied
potential (reference_point), so the held boundary values and the solution keep the parity of every plane; plain numpy,
no model imports.

The rule. A model mirror plane of a magnetic physics (core.mirror.mirror_faces(spec, physics): {face: sign}, the sign
of THIS physics' potential there) is of one of two kinds:
- B normal to the plane (field lines cross it at right angles): the even plane of a vector potential (2D A_z
  symmetry, dA/dn = 0; 3D A: symmetry / perfect magnetic conductor, n x H = 0) and the odd plane of the 3D scalar
  potential (magnetostatics_3d symmetry, phi_m = 0). An applied field B0 must then be normal to the plane: its
  components along the plane must be 0.
- B along the plane (no flux crosses it): the odd plane of a vector potential (2D insulation A_z = 0, 3D
  antisymmetry / insulation n x A = 0) and the even plane of the scalar potential (magnetostatics_3d insulation,
  B . n = 0). B0 must then lie in the plane: its normal component must be 0.
The image of a uniform field across a plane is the same uniform field exactly when it fits the plane this way, so
the unfolded model is the full model in that applied field.

The reference point. Each type holds an applied potential linear in r: 2D A0 = B_x (y - c_y) - B_y (x - c_x)
(axisymmetric psi = B_z r^2 / 2 needs none), 3D A0 = B0 x (r - c) / 2 (the symmetric gauge, exact in Nedelec degree 1),
3D phi_m0 = -B0 . (r - c) / mu0. Where the potential is ODD (sign -1 on every kind: 2D insulation, 3D antisymmetry,
3D phi_m symmetry) it must vanish on the plane, so the reference point c lies ON every odd plane (per axis: its
coordinate there). On an even plane a fitting field leaves the potential independent of that axis, so c does not
matter there; reference_point still puts it on a lone plane of an axis (tidy, harmless). Two odd planes on one axis
(x_lo and x_hi) admit no applied field the potential varies along (a reference point cannot lie on both): refused,
and so is any field that misfits a plane. Other axes keep the type's own default reference (2D and magnetostatics_3d:
the window's lower corner; the 3D vector-potential types: the window centre).

Potentials (the `potential` argument): 'vector_2d' (2D A_z / A_phi), 'vector_3d' (3D A), 'scalar_3d' (3D phi_m)."""
import numpy as np

POTENTIALS = ('vector_2d', 'vector_3d', 'scalar_3d')
_AXES = 'xyz'
_ROUNDING = 1e-12   # components below this share of |B0| count as 0 (expression round-off)


def _check_potential(potential) -> None:
    if potential not in POTENTIALS:
        raise ValueError(f'mirror_fields: potential must be one of {POTENTIALS}, got {potential!r}')


def field_is_normal(sign, potential) -> bool:
    """True when B crosses a mirror plane of this sign (+1 even / -1 odd potential) at right angles: the even plane
    of a vector potential, the odd plane of the scalar potential."""
    _check_potential(potential)
    return (int(sign) > 0) == (potential != 'scalar_3d')


def plane_kind_text(sign, potential) -> str:
    """'B normal to it' / 'B along it' of a mirror plane (messages)."""
    return 'B normal to it' if field_is_normal(sign, potential) else 'B along it'


def _varies_along(axis, field, potential) -> bool:
    """True when the applied potential of `field` changes along axis index `axis`: the scalar potential with B_axis !=
    0, a vector potential with any other component != 0."""
    if potential == 'scalar_3d':
        return field[axis] != 0.0
    return any(value != 0.0 for index, value in enumerate(field) if index != axis)


def _cleaned(field) -> np.ndarray:
    """float64 copy of the field with components below _ROUNDING |B0| set to 0."""
    field = np.asarray(field, dtype=np.float64).reshape(-1)
    if not np.isfinite(field).all():
        raise ValueError(f'mirror_fields: the applied field must be finite, got {field}')
    scale = float(np.max(np.abs(field), initial=0.0))
    return np.where(np.abs(field) <= _ROUNDING * scale, 0.0, field)


def external_field_mirror_problems(faces, field, potential) -> list:
    """Problem texts (empty: the applied field fits every plane) of a uniform applied flux density `field` ((B_x,
    B_y) in 2D, (B_x, B_y, B_z) in 3D [T]) beside the mirror planes `faces` ({face: sign of this physics' potential},
    core.mirror.mirror_faces(spec, physics)): per plane the components that break its parity, then per axis two odd
    planes the potential varies between. Faces beyond the field's dimension (z faces of a 2D field) are ignored."""
    _check_potential(potential)
    field = _cleaned(field)
    names = _AXES[:field.size]
    problems = []
    odd_planes = {}
    for face, sign in sorted(dict(faces).items()):
        axis = _AXES.index(face[0])
        if axis >= field.size:
            continue
        if int(sign) < 0:
            odd_planes.setdefault(axis, []).append(face)
        if field_is_normal(sign, potential):
            wrong = [f'B_{names[index]} = {field[index]:g} T' for index in range(field.size)
                     if index != axis and field[index] != 0.0]
            need = f'normal to it (only B_{names[axis]})'
        else:
            wrong = [f'B_{names[axis]} = {field[axis]:g} T'] if field[axis] != 0.0 else []
            need = f'along it (B_{names[axis]} = 0)'
        if wrong:
            problems.append(f"{face} is a mirror plane with {plane_kind_text(sign, potential)}, so the applied field "
                            f"must be {need}, but it has {', '.join(wrong)}")
    for axis, planes in sorted(odd_planes.items()):
        if len(planes) > 1 and _varies_along(axis, field, potential):
            problems.append(f"{' and '.join(planes)} are both mirror planes where the applied potential must vanish, "
                            f'but it changes along {names[axis]} between them (no reference point lies on both): '
                            'model one side of the window in full')
    return problems


def check_external_field(faces, field, potential, label) -> None:
    """ValueError naming every problem of external_field_mirror_problems (the build-time twin of the validation)."""
    problems = external_field_mirror_problems(faces, field, potential)
    if problems:
        raise ValueError(f'{label}: the external field does not fit the model mirror planes: ' + '; '.join(problems)
                         + '. Turn the applied field to fit, or model the full window')


def reference_point(faces, bounds, default) -> np.ndarray:
    """Reference point c (float64, len(default)) of the applied potential: per axis the coordinate of its odd mirror
    plane (sign -1; the first of two, which check_external_field refuses unless the potential is constant along that
    axis), else of its single even plane, else default[axis]. bounds: ((lo, hi), ...) per axis of the window in the
    frame of default (the planes' coordinates)."""
    point = np.array(default, dtype=np.float64).reshape(-1)
    for axis in range(point.size):
        name = _AXES[axis]
        on_axis = {side: int(faces[f'{name}_{side}']) for side in ('lo', 'hi') if f'{name}_{side}' in faces}
        odd = [side for side in ('lo', 'hi') if on_axis.get(side, 1) < 0]
        if odd:
            point[axis] = bounds[axis][0 if odd[0] == 'lo' else 1]
        elif len(on_axis) == 1:
            point[axis] = bounds[axis][0 if 'lo' in on_axis else 1]
    return point
