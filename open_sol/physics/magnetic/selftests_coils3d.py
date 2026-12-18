"""Self-tests of the computed coil path (coils_general3d) and the 3D coil matrices on builtin Kuhn tetrahedra (cpu
backend, no gmsh): a CPU check of the current-flow drive (cut and window-face terminals), and two square rings around
x with the axis ramp against the computed path in magnetostatics_3d (self and mutual inductance, the inductance_matrix
feature's symmetry and its agreement with the coil results) plus the impedance_matrix of magnetic_fields_ac_3d on the
same rings. Registered by definition3d."""
import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_3d import _box

_MAGNETIC = 'magnetic'
_STATIC_TYPE = 'magnetostatics_3d'
_AC_TYPE = 'magnetic_fields_ac_3d'

# ---- magnet3d_fem_computed_coil_drive (CPU) ----
_DRIVE_CELL = 1e-4                       # m, Kuhn cubes
_DRIVE_CELLS = (10, 10, 12)
_DRIVE_OUTER = ((2, 2, 3), (8, 8, 9))    # cells: square ring around z (outer minus inner box), legs 2 cells wide
_DRIVE_INNER = ((4, 4, 3), (6, 6, 9))
_DRIVE_CENTRE = 5                        # cells: hole centre in x and y
_DRIVE_TURNS = 30
_DRIVE_TOLERANCE = 1e-9                  # div-free RT0 / exact discrete curl: round-off of the SuperLU solves


def _drive_mesh(x_cells):
    from ...fem.mesh3d import structured_box_mesh
    return structured_box_mesh(np.arange(x_cells[0], x_cells[1] + 1) * _DRIVE_CELL,
                               *(np.arange(count + 1) * _DRIVE_CELL for count in _DRIVE_CELLS[1:]))


def _ring_winding(mesh):
    centroids = mesh.centroids() / _DRIVE_CELL

    def inside(box):
        low, high = (np.asarray(corner, dtype=np.float64) for corner in box)
        return np.all((centroids > low) & (centroids < high), axis=1)

    return inside(_DRIVE_OUTER) & ~inside(_DRIVE_INNER), centroids


def _leg_currents(mesh, per_ampere, centroids):
    """(net current through each straight leg [A per ampere], max |J| off the winding / max |J|): int J_along dV over
    the leg's straight part divided by its length (exact for a div-free J that vanishes off the winding)."""
    from ...fem.assembly3d import rule_values_3d
    from ...fem.dofs3d import nedelec_dofs_3d
    _, curls, weights = rule_values_3d(nedelec_dofs_3d(mesh, 1), per_ampere, None, 1)
    density, volume = curls[:, 0, :], weights.sum(axis=1)   # curl T is constant per element
    x, y = centroids[:, 0], centroids[:, 1]
    straight = (np.abs(x - _DRIVE_CENTRE) < 1.0, np.abs(y - _DRIVE_CENTRE) < 1.0)   # the hole's span (2 cells)
    length = 2.0 * _DRIVE_CELL
    legs = {'right': (straight[1] & (x > _DRIVE_CENTRE), 1, 1.0), 'top': (straight[0] & (y > _DRIVE_CENTRE), 0, -1.0),
            'left': (straight[1] & (x < _DRIVE_CENTRE), 1, -1.0), 'bottom': (straight[0] & (y < _DRIVE_CENTRE), 0, 1.0)}
    currents = {name: sign * float(np.sum(density[mask, axis] * volume[mask])) / length
                for name, (mask, axis, sign) in legs.items()}
    return currents, density


def _check_computed_drive(results_by_name):
    """Square ring around z, 'cut' (plane y = centre, the crossing at +x) with 'uniform' and 'resistive'
    distributions, and its half x >= centre ('window_face' on x_lo, input at -y): the net current counter-clockwise
    about +z through every straight leg (the half: the right leg) = turns, J = 0 off the winding."""
    from .coils_general3d import CoilPath, computed_coil_per_ampere
    errors, currents = {}, {}
    mesh = _drive_mesh((0, _DRIVE_CELLS[0]))
    winding, centroids = _ring_winding(mesh)
    for distribution in ('uniform', 'resistive'):
        path = CoilPath('cut', 'y', _DRIVE_CENTRE * _DRIVE_CELL, '+x', 'x_lo', distribution)
        per_ampere = computed_coil_per_ampere(mesh, winding, _DRIVE_TURNS, path, f'coil ({distribution})')
        legs, density = _leg_currents(mesh, per_ampere, centroids)
        currents[distribution] = legs
        for name, value in legs.items():
            errors[f'{distribution}_{name}'] = abs(value / _DRIVE_TURNS - 1.0)
        scale = np.abs(density).max()
        errors[f'{distribution}_off_winding'] = float(np.abs(density[~winding]).max(initial=0.0)) / scale
    half = _drive_mesh((_DRIVE_CENTRE, _DRIVE_CELLS[0]))
    winding, centroids = _ring_winding(half)
    path = CoilPath('window_face', 'z', 0.0, '-y', 'x_lo', 'uniform')
    per_ampere = computed_coil_per_ampere(half, winding, _DRIVE_TURNS, path, 'half coil')
    legs, density = _leg_currents(half, per_ampere, centroids)
    currents['half'] = legs['right']
    errors['half_right'] = abs(legs['right'] / _DRIVE_TURNS - 1.0)
    errors['half_off_winding'] = float(np.abs(density[~winding]).max(initial=0.0)) / np.abs(density).max()
    return scaled_worst_result(errors, dict.fromkeys(errors, _DRIVE_TOLERANCE), currents=currents)


# ---- magnet3d_fem_computed_coil_rings ----
_RING_CELL = 1e-4                                   # m, Kuhn cubes
_RING_CELLS = (16, 10, 10)
_RINGS = {'a': (3, 6), 'b': (9, 12)}                # cells along x of the two square rings around x
_RING_OUTER, _RING_INNER = ((2, 2), (8, 8)), ((4, 4), (6, 6))   # cells in y, z
_RING_TURNS = 20
_RING_FREQUENCY = 1e3                               # Hz (no conductor: the AC field is the static one)
# axis ramp vs computed uniform path: two definitions of the current in the ring corners, not a mesh error. The ramp's
# distance ratio pulls the mid-winding contour in there (s = 0.41 at the corner's centre), a uniform |J| turns it square
# (0.5): about 2 % of the enclosed area on this ring, more with the few elements of a corner.
_PATH_TOLERANCE = 5e-2
_MATRIX_TOLERANCE = 1e-8    # symmetry and coil-result identity (one factor, double solves)
_AC_TOLERANCE = 2e-2        # Nedelec A vs reduced scalar potential on equal cells (+ gauge term ~1e-4)


def _ring_geometry():
    geometry = []
    for name, (x0, x1) in _RINGS.items():
        geometry.append(_box(f'{name}_outer', *(tuple(value * _RING_CELL for value in corner) for corner in
                                                ((x0, *_RING_OUTER[0]), (x1, *_RING_OUTER[1])))))
        geometry.append(_box(f'{name}_inner', *(tuple(value * _RING_CELL for value in corner) for corner in
                                                ((x0, *_RING_INNER[0]), (x1, *_RING_INNER[1])))))
        geometry.append(GeometrySpec(f'{name}_ring', 'difference', {'base': f'{name}_outer',
                                                                    'subtract': [f'{name}_inner']}))
    return geometry


def _ring_spec(path, type_name):
    """Two square rings around x, ring a at 1 A, b at 0 A, both on `path`, and the matrix feature of the type."""
    centre = 0.5 * (_RING_INNER[0][1] + _RING_INNER[1][1]) * _RING_CELL
    computed = {'path': 'computed', 'terminal': 'cut', 'cut_axis': 'z', 'cut_position': centre, 'cut_side': '+y'}
    features = []
    for name, current in (('a', 1.0), ('b', 0.0)):
        values = {'axis': 'x', 'turns': _RING_TURNS, 'current': current}
        if path == 'computed':
            values.update(computed)
        features.append(FeatureSpec(name, 'coil', [f'{name}_ring'], values))
    matrix = 'inductance_matrix' if type_name == _STATIC_TYPE else 'impedance_matrix'
    features.append(FeatureSpec('matrix', matrix, []))
    settings = {'discretization': 'quadratic'}
    if type_name == _AC_TYPE:
        settings['frequency'] = _RING_FREQUENCY
    return ModelSpec(
        title=f'Self-test: two square rings, {path} current path ({type_name})',
        domain=DomainSpec(**dict(zip(('size_x', 'size_y', 'size_z'), (count * _RING_CELL for count in _RING_CELLS)))),
        geometry=_ring_geometry(),
        physics=[PhysicsSpec(_MAGNETIC, type_name, settings=settings, features=features)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_RING_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _ring_specs():
    return {'axis': _ring_spec('axis', _STATIC_TYPE), 'computed': _ring_spec('computed', _STATIC_TYPE),
            'ac_computed': _ring_spec('computed', _AC_TYPE)}


def _matrix(results, column):
    result = results.result(_MAGNETIC, 'matrix')
    return np.asarray(result[column], dtype=np.float64), result['names']


def _check_rings(results_by_name):
    """Axis vs computed path: L_aa, M_ab (relative _PATH_TOLERANCE); per static run the matrix symmetry and L_aa =
    coil a's inductance (b at 0 A); the AC impedance matrix's inductance against the static computed one, its
    resistance 0 (no conducting winding)."""
    errors, tolerances, matrices = {}, {}, {}
    for run in ('axis', 'computed'):
        matrix, names = _matrix(results_by_name[run], 'matrix')
        matrices[run] = matrix.tolist()
        if list(names) != ['a', 'b']:
            raise ValueError(f'inductance_matrix names {names}, expected [a, b]')
        coil = results_by_name[run].result(_MAGNETIC, 'a')
        errors[f'{run}_symmetry'] = abs(matrix[0, 1] - matrix[1, 0]) / abs(matrix[0, 0])
        errors[f'{run}_coil_identity'] = abs(matrix[0, 0] / float(coil['inductance']) - 1.0)
        tolerances[f'{run}_symmetry'] = tolerances[f'{run}_coil_identity'] = _MATRIX_TOLERANCE
    axis, computed = (np.asarray(matrices[run]) for run in ('axis', 'computed'))
    errors['self_axis_vs_computed'] = abs(computed[0, 0] / axis[0, 0] - 1.0)
    errors['mutual_axis_vs_computed'] = abs(computed[0, 1] / axis[0, 1] - 1.0)
    tolerances['self_axis_vs_computed'] = tolerances['mutual_axis_vs_computed'] = _PATH_TOLERANCE
    inductance, _ = _matrix(results_by_name['ac_computed'], 'inductance')
    resistance, _ = _matrix(results_by_name['ac_computed'], 'resistance')
    errors['ac_self'] = abs(inductance[0, 0] / computed[0, 0] - 1.0)
    errors['ac_mutual'] = abs(inductance[0, 1] / computed[0, 1] - 1.0)
    errors['ac_symmetry'] = abs(inductance[0, 1] - inductance[1, 0]) / abs(inductance[0, 0])
    errors['ac_resistance'] = float(np.abs(resistance).max()) / (2.0 * np.pi * _RING_FREQUENCY * abs(inductance[0, 0]))
    tolerances.update(ac_self=_AC_TOLERANCE, ac_mutual=_AC_TOLERANCE, ac_symmetry=_MATRIX_TOLERANCE,
                      ac_resistance=_MATRIX_TOLERANCE)
    return scaled_worst_result(errors, tolerances, inductance_matrices=matrices,
                               ac_inductance=inductance.tolist())


COILS_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnet3d_fem_computed_coil_drive',
        label='Coils of any shape on tetrahedra: computed current path',
        description=(f'CPU check of coils_general3d.computed_coil_per_ampere on a Kuhn mesh of {_DRIVE_CELLS[0]} x '
                     f'{_DRIVE_CELLS[1]} x {_DRIVE_CELLS[2]} cubes of {_DRIVE_CELL * 1e3:g} mm: a square ring around '
                     f'z ({_DRIVE_TURNS} turns, legs 2 cells wide) fed across the cut plane y = centre at +x, with the '
                     "'uniform' and 'resistive' distributions, and its half x >= centre fed through the window side "
                     "x_lo ('window_face', input at -y). Per straight leg int J dV / length (J = curl T per element, "
                     'the Nedelec-1 curls) = turns counter-clockwise about +z (exact for a div-free J vanishing off '
                     'the '
                     'winding: it checks the flux constraint, divergence and the discrete curl solve together), and '
                     f'|J| off the winding = 0. error = the largest error over {_DRIVE_TOLERANCE:g}; tolerance 1.'),
        specs=lambda: {}, check=_check_computed_drive),
    SelfTestCase(
        name='magnet3d_fem_computed_coil_rings',
        label='Coils of any shape on tetrahedra: inductance and impedance matrices',
        description=(f'Two square rings around x ({_RING_TURNS} turns, sections {_RING_OUTER} - {_RING_INNER} cells '
                     f'in y-z, at x cells {_RINGS["a"]} and {_RINGS["b"]}) in air on Kuhn cubes of '
                     f'{_RING_CELL * 1e3:g} mm, P2, cpu, every face insulation. magnetostatics_3d with the axis ramp '
                     "(coils3d) and with the computed path ('cut' at the ring's z centre, crossing at +y, 'uniform'), "
                     'ring a at 1 A, b at 0 A, plus the inductance_matrix feature: L_aa and M_ab agree between the two '
                     f'paths to {_PATH_TOLERANCE:g} relative (the two J distributions differ in the corners); per run '
                     f'the matrix is symmetric and L_aa = coil a\'s inductance to {_MATRIX_TOLERANCE:g}. '
                     f'magnetic_fields_ac_3d at {_RING_FREQUENCY:g} Hz on the computed rings with impedance_matrix: '
                     f'Im Z / omega against the static matrix to {_AC_TOLERANCE:g} (Nedelec A vs scalar potential '
                     f'on equal cells), symmetric to {_MATRIX_TOLERANCE:g}, Re Z = 0 (no sigma_dc). error = the '
                     'largest error over its tolerance; tolerance 1.'),
        specs=_ring_specs, check=_check_rings),
)
