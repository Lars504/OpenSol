"""Layered exterior of the far field on tetrahedra (fem_far_field3d.FarField3D): the radiating window faces of a closed
or open surface, the background stack read from or checked against the elements that touch them, and the far field and
powers of one solution column. Method, signs and limits: layered_far_field3d."""
# The side faces of the window show the layers that the PML shell extrudes: every triangle there covers a height range,
# and the medium covering the largest area share at each height gives the stack (its changes: the interfaces). Triangles
# of another medium, or across an interface, are the mismatch: a guide through a side wall, an object at the border. The
# top and bottom faces must show the first and the last layer. Open planes read only the medium of each z face.
# A pec face at z_lo / z_hi is a ground plane: the half space behind it is a perfect conductor, on which J . e and M . h
# of the test wave vanish, so the wall itself needs no currents.
import math

import numpy as np

from ...core.constants import C0
from ...core.mirror import MIRROR_SIGNS
from ...core.model_check import model_check_of
from ...fem.mesh3d import OUTER_FACES_3D, plane_slack, window_faces
from ...fem.nedelec_faces3d import region_faces
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .fem_tensor3d import refuse_tensor_face
from .layered_far_field3d import (LAYER_RTOL, PEC_PERMITTIVITY, LayerStack, SurfaceSamples, check_stack_mirrors,
                                  direction_impedances, exterior_face_problems, grid_issue, layer_stack,
                                  pattern_powers, rim_level, rim_warning, stack_far_field)

STRADDLE = 0.05   # a side triangle reaching over an interface by more than this share of its height does not fit it


def layered_surface(fem, exterior) -> tuple:
    """(FaceSet of the radiating window faces, mirrors ((axis, plane [m], parity), ...)): every cpml face, or only the
    z ones (surface 'planes'); ValueError for faces the exterior cannot radiate through."""
    mesh, config = fem.mesh, fem.boundary_config
    kinds = {face: getattr(config, face) for face in OUTER_FACES_3D}
    closed = exterior.surface == 'box'
    for face, kind, text in exterior_face_problems(kinds, exterior, closed_walls=closed):
        raise ValueError(f'far field: the {face} face is {kind}: {text}')
    mirrors = tuple((AXES.index(face[0]), float(mesh.window[AXES.index(face[0]) + (0 if face.endswith('lo') else 3)]),
                     MIRROR_SIGNS[kind]) for face, kind in kinds.items() if kind in MIRROR_TYPES_3D)
    check_stack_mirrors(mirrors, exterior.background == 'homogeneous')
    radiating = [face for face, kind in kinds.items() if kind == 'cpml' and (closed or face[0] == 'z')]
    if not radiating:
        raise ValueError(f"far field: no cpml face{'' if closed else ' normal to z'}, so no radiating surface")
    faces = np.unique(np.concatenate([window_faces(mesh, face) for face in radiating]))
    return region_faces(mesh, mesh.window_elements(), faces), mirrors


def fem_layer_stack(fem, faces, omega, exterior) -> LayerStack:
    """The LayerStack around the surface at omega [rad/s] (module header), background 'materials' or 'layers'; a
    material that does not fit it is refused (overridable)."""
    check, mesh, config = model_check_of(fem), fem.mesh, fem.boundary_config
    eps, inverse_mu, pec = fem.element_materials(omega)
    owners = np.asarray(faces.elements, dtype=np.int64)
    metal = np.asarray(pec, dtype=bool)[owners]
    refuse_tensor_face(check, fem, owners[~metal], omega, 'far field (the PML window faces)',
                       key='far field tensor permittivity')
    media = np.column_stack([np.asarray(eps, dtype=np.complex128)[owners],
                             1.0 / np.asarray(inverse_mu, dtype=np.complex128)[owners]])
    conductor = np.array([PEC_PERMITTIVITY] * 3 + [1.0])
    media[metal] = conductor
    heights = mesh.points[mesh.faces[faces.faces]][:, :, 2]
    low, high = heights.min(axis=1), heights.max(axis=1)
    normal_z = np.asarray(faces.normals)[:, 2]
    side = np.abs(normal_z) < 0.5
    areas = np.asarray(faces.areas, dtype=np.float64)
    bottom, top = float(mesh.window[2]), float(mesh.window[5])
    planes = None if exterior.surface == 'box' else (bottom, top)
    if exterior.background == 'layers':
        interfaces, given = exterior.explicit()
        layers = np.column_stack([given, given, given, np.ones(given.size)])
    else:
        slack = plane_slack(mesh.window)
        if planes is None:
            interfaces, layers = _side_layers(media[side], low[side], high[side], areas[side], slack)
        else:   # what lies between the planes does not matter (LayerStack.side)
            ends = [_largest(media[rows], areas[rows]) if rows.any() else None
                    for rows in (~side & (normal_z < 0.0), ~side & (normal_z > 0.0))]
            interfaces = np.array([0.5 * (bottom + top)])
            layers = np.stack([conductor if end is None else end for end in ends])
        if planes is None and config.z_lo == 'pec':
            interfaces, layers = np.concatenate(([bottom], interfaces)), np.vstack([conductor, layers])
        if planes is None and config.z_hi == 'pec':
            interfaces, layers = np.concatenate((interfaces, [top])), np.vstack([layers, conductor])
        mean = np.mean(layers[:, :3], axis=1, keepdims=True)
        if np.any(np.abs(layers[:, :3] - mean) > LAYER_RTOL * np.abs(mean)):
            check.refuse('far field: a layer at the PML window faces has an anisotropic permittivity; the layered far '
                         'field knows isotropic layers only', 'the mean of its three permittivities is used, so waves '
                         'crossing it are off by about the relative difference', key='far field layer anisotropy')
        layers = np.column_stack([mean, mean, mean, layers[:, 3]])
    problem = _mismatch(media, low, high, side, normal_z, areas, interfaces, layers, 1e-6 * (top - bottom))
    if problem:
        advice = ('the layers at the side faces must fill everything outside the window' if exterior.background ==
                  'materials' else 'the given layers must be the ones of the model')
        if planes is None:
            advice += "; a guide that leaves through a side face needs surface 'planes'"
        check.refuse(f'far field: {problem}; {advice}', 'the currents radiate through the assumed stack all the same: '
                     'what differs from it outside the surface is ignored, so the pattern and the powers are '
                     'unreliable', key='far field exterior')
    return layer_stack(interfaces, layers[:, 0], layers[:, 3], check, 'far field', planes)


def _largest(media, areas) -> np.ndarray:
    """The medium row (eps x, y, z, mu) covering the largest area."""
    rows, group = np.unique(media, axis=0, return_inverse=True)
    return rows[int(np.argmax(np.bincount(np.ravel(group), weights=areas)))]


def _side_layers(media, low, high, areas, slack) -> tuple:
    """(interfaces (m,), layers (m + 1, 4)) of side triangles: per height the medium of the largest area share."""
    if not len(media):
        raise ValueError('far field: a layered exterior needs at least one cpml face normal to x or y')
    rows, group = np.unique(media, axis=0, return_inverse=True)
    group = np.ravel(group)
    levels = np.unique(np.concatenate([low, high]))
    levels = levels[np.concatenate(([True], np.diff(levels) > slack))]
    first, last = (np.searchsorted(levels, values + slack, side='right') - 1 for values in (low, high))
    density = areas / np.maximum(high - low, slack)
    share = np.zeros((len(rows), len(levels)))
    np.add.at(share, (group, first), density)
    np.add.at(share, (group, last), -density)
    winner = np.argmax(np.cumsum(share, axis=1)[:, :-1], axis=0)
    change = np.flatnonzero(np.diff(winner)) + 1
    return levels[change], rows[winner[np.concatenate(([0], change))]]


def _mismatch(media, low, high, side, normal_z, areas, interfaces, layers, inward) -> str:
    """'' or which share of the surface shows another medium than its layer (inward [m]: the z faces are judged by the
    layer just inside the window)."""
    middle = np.where(side, 0.5 * (low + high), 0.5 * (low + high) - np.sign(normal_z) * inward)
    expected = layers[np.searchsorted(interfaces, middle, side='right')]
    scale = np.column_stack([np.abs(expected[:, :1])] * 3 + [np.abs(expected[:, 3:])])
    wrong = np.any(np.abs(media - expected) > LAYER_RTOL * scale, axis=1)
    height = high - low
    for index, interface in enumerate(interfaces):
        if np.all(np.abs(layers[index] - layers[index + 1]) <= LAYER_RTOL * np.abs(layers[index])):
            continue
        wrong |= side & (low + STRADDLE * height < interface) & (interface < high - STRADDLE * height)
    if not wrong.any():
        return ''
    worst = int(np.flatnonzero(wrong)[np.argmax(areas[wrong])])
    return (f'{np.sum(areas[wrong]) / np.sum(areas):.2%} of the radiating surface does not show the medium of its '
            f'layer, e.g. at z = {middle[worst]:.4g} m eps_r {np.mean(media[worst, :3]):.4g} instead of '
            f'{expected[worst, 0]:.4g}')


def layered_far_field(fem, monitor, mirrors, stack, samples, omega) -> tuple:
    """(r E_far (n, 3) [V] toward monitor.all_directions, their impedances (n,), record entries) of surface samples
    (points, normals, weights, E, H) of one column: half-space powers of the pattern grid, the cone, warnings through
    the fem's model_check."""
    exterior, check = monitor.exterior, model_check_of(fem)
    points, normals, weights, e_field, h_field = samples
    parts = [(None, slice(None))] if exterior.surface == 'box' else [(up, (normals[:, 2] > 0.0) == up)
                                                                     for up in (False, True)]
    parts = [(side, rows) for side, rows in parts if side is None or np.any(rows)]
    surface = [SurfaceSamples(points[rows], normals[rows], weights[rows], e_field[rows], h_field[rows], side)
               for side, rows in parts]

    def field(directions):
        return stack_far_field(surface, stack, omega, directions, mirrors)

    def intensity(directions):
        return np.sum(np.abs(field(directions)) ** 2, axis=1) / (2.0 * direction_impedances(stack, directions))
    directions = monitor.all_directions
    values, impedances = field(directions), direction_impedances(stack, directions)
    grid = monitor.grid_directions
    count = grid.shape[0] * grid.shape[1]
    pattern = (np.sum(np.abs(values[:count]) ** 2, axis=1) / (2.0 * impedances[:count])).reshape(grid.shape[:2])
    entries = pattern_powers(pattern, stack, grid, monitor.grid_weights)
    bounds = _open_bounds(fem, mirrors)
    extent = math.hypot(*(2.0 * (high - low) if low_open != high_open else high - low
                          for low, high, low_open, high_open in bounds))
    wavelength = 2.0 * math.pi * C0 / float(omega)
    texts = {'grid': grid_issue(extent, wavelength, stack, *grid.shape[:2])}
    if exterior.cone_na > 0.0:
        entries['cone_power'], entries['cone_half_angle'], texts['cone'] = exterior.cone_power(stack, omega, extent,
                                                                                               intensity)
    if exterior.surface != 'box':
        for side, rows in parts:
            name = 'upper' if side else 'lower'
            level = rim_level((points[rows, 0], points[rows, 1]), np.linalg.norm(e_field[rows], axis=1), bounds)
            texts[name] = rim_warning(name, level)
    for topic, text in texts.items():
        if text:
            check.warn(f"far field '{monitor.label}': {text}", key=(monitor.label, 'far field', topic))
    return values, impedances, entries


def _open_bounds(fem, mirrors) -> tuple:
    """((lo, hi, lo open, hi open), ...) of the window's x and y extent; a mirror plane is not open."""
    window = fem.mesh.window
    slack = plane_slack(window)
    bounds = []
    for axis in (0, 1):
        low, high = float(window[axis]), float(window[axis + 3])
        planes = [plane for mirror_axis, plane, _ in mirrors if mirror_axis == axis]
        bounds.append((low, high, *(all(abs(plane - edge) > slack for plane in planes) for edge in (low, high))))
    return tuple(bounds)
