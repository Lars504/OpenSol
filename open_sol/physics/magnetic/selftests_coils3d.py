"""Self-tests of the computed coil path (coils_general3d) and the 3D coil matrices on builtin Kuhn tetrahedra (cpu
backend, no gmsh): a CPU check of the current-flow drive (cut and window-face terminals), and two square rings around
x with the axis ramp against the computed path in magnetostatics_3d (self and mutual inductance, the inductance_matrix
feature's symmetry and its agreement with the coil results) plus the impedance_matrix of magnetic_fields_ac_3d on the
same rings, and the refusals of a 'window_face' coil terminal side (validation of both 3D families and the tensor
grid, plus the per-face build backstop on a tiny unsolved build). Registered by definition3d."""
import numpy as np

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, scaled_worst_result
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


# ---- magnet3d_fem_coil_terminal_refusals (CPU: validation and unsolved builds) ----
# The half ring of the drive check as a model: x from the hole centre, the U open towards x_lo (cells).
_HALF_CELLS = (_DRIVE_CELLS[0] - _DRIVE_CENTRE, *_DRIVE_CELLS[1:])
_HALF_OUTER = ((0, 2, 3), (3, 8, 9))
_HALF_INNER = ((0, 4, 3), (1, 6, 9))
_HALF_PATH = {'path': 'computed', 'terminal': 'window_face', 'cut_side': '-y', 'distribution': 'uniform'}
_TERMINAL_TEXT = "terminal 'window_face'"                 # computed_coil_terminal_issues
_BUILD_TEXT = 'has its terminals on the window side'      # both solvers' _check_coil_terminals
_TENSOR_TEXT = 'needs a tetrahedron mesh'                 # definition3d._validate_coil_path
_PARTIAL_FACES = ((2.0, 3.0), (3.0, 9.0))                 # cells: x_lo faces under half of one winding end (y, z)


def _half_ring_spec(type_name, face_features=(), terminal_face='x_lo', mesh_kind=TETRAHEDRON_MESH):
    """The half ring on the window side x_lo with a 'window_face' computed path on terminal_face; face_features:
    (feature type, ...) each set on all of x_lo, before the coil."""
    cell = _DRIVE_CELL
    geometry = [_box('outer', *(tuple(value * cell for value in corner) for corner in _HALF_OUTER)),
                _box('inner', *(tuple(value * cell for value in corner) for corner in _HALF_INNER)),
                GeometrySpec('ring', 'difference', {'base': 'outer', 'subtract': ['inner']})]
    features = [FeatureSpec(f'face_{index}', feature_type, ['x_lo'])
                for index, feature_type in enumerate(face_features)]
    features.append(FeatureSpec('coil', 'coil', ['ring'], {'axis': 'z', 'turns': _DRIVE_TURNS, 'current': 1.0,
                                                           'terminal_face': terminal_face, **_HALF_PATH}))
    settings = {'discretization': 'quadratic'}
    if type_name == _AC_TYPE:
        settings['frequency'] = _RING_FREQUENCY
    mesh = (MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')
            if mesh_kind == TETRAHEDRON_MESH else MeshSpec(name='grid', kind=TENSOR_MESH, mode='uniform', dx=cell))
    return ModelSpec(
        title=f'Self-test: half ring with window-face terminals ({type_name})',
        domain=DomainSpec(**dict(zip(('size_x', 'size_y', 'size_z'), (count * cell for count in _HALF_CELLS)))),
        geometry=geometry, physics=[PhysicsSpec(_MAGNETIC, type_name, settings=settings, features=features)],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _validation_checks(add):
    """Validation of the half ring: passes (no error at all) on insulation, the antisymmetry plane of the A type
    has no terminal error; a symmetry / perfect magnetic conductor / impedance face, a side no winding object
    reaches and the tensor grid are refused on the coil."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    registry = get_registry()

    def coil_errors(spec):
        issues = validate(spec, registry)
        return ([issue.message for issue in issues if issue.level == 'error'],
                [issue.message for issue in issues if issue.level == 'error' and issue.path[-1:] == ('coil',)])

    def passes(name, spec):
        errors, _ = coil_errors(spec)
        add(name, not errors, errors=errors)

    def refused(name, spec, *texts):
        _, errors = coil_errors(spec)
        add(name, any(all(text in message for text in texts) for message in errors), errors=errors)

    passes('static_insulation_passes', _half_ring_spec(_STATIC_TYPE))
    refused('static_symmetry_refused', _half_ring_spec(_STATIC_TYPE, ('symmetry',)), _TERMINAL_TEXT,
            'the symmetry feature')
    refused('static_side_not_reached_refused', _half_ring_spec(_STATIC_TYPE, terminal_face='x_hi'), _TERMINAL_TEXT,
            'no selected winding object reaches')
    refused('tensor_computed_refused', _half_ring_spec(_STATIC_TYPE, mesh_kind=TENSOR_MESH), _TENSOR_TEXT)
    passes('ac_insulation_passes', _half_ring_spec(_AC_TYPE, ('magnetic_insulation',)))
    _, errors = coil_errors(_half_ring_spec(_AC_TYPE, ('antisymmetry',)))
    add('ac_antisymmetry_no_terminal_error', not any(_TERMINAL_TEXT in message for message in errors),
        errors=errors)
    for feature_type in ('perfect_magnetic_conductor', 'symmetry', 'impedance_boundary'):
        refused(f'ac_{feature_type}_refused', _half_ring_spec(_AC_TYPE, (feature_type,)), _TERMINAL_TEXT,
                f'the {feature_type} feature')


def _build_checks(add):
    """The build backstop on the half-ring mesh (unsolved): magnetostatics_3d's finalize refuses a symmetry x_lo;
    magnetic_fields_ac_3d's refuses a perfect magnetic conductor on only the x_lo faces under half of one winding end
    (a partial selection validation cannot see) and accepts the all-insulation side (its terminal faces non-empty)."""
    from ...core.fv_diffusion import BCSide
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import window_faces
    from .coils_general3d import CoilPath
    from .solver_ac_fem3d import MagneticACFEMPhysics3D
    from .solver_fem3d import MagneticFEMPhysics3D
    mesh = _drive_mesh((_DRIVE_CENTRE, _DRIVE_CELLS[0]))
    winding, _ = _ring_winding(mesh)
    path = CoilPath('window_face', 'z', 0.0, '-y', 'x_lo', 'uniform')

    def refused(name, physics):
        try:
            physics.finalize()
        except ValueError as error:
            add(name, _BUILD_TEXT in str(error), message=str(error))
            return
        add(name, False, message='nothing raised')

    static = MagneticFEMPhysics3D(TetrahedronDomain(mesh, backend='cpu'), order=1)
    static.set_face_bc('x_lo', BCSide('dirichlet', value=0.0))
    static.add_coil('coil', winding, 'z', _DRIVE_TURNS, 1.0, path=path)
    refused('static_symmetry_build_refused', static)

    side = window_faces(mesh, 'x_lo')
    centres = mesh.points[mesh.faces[side]].mean(axis=1) / _DRIVE_CELL
    (y0, y1), (z0, z1) = _PARTIAL_FACES
    partial = side[(centres[:, 1] > y0) & (centres[:, 1] < y1) & (centres[:, 2] > z0) & (centres[:, 2] < z1)]
    ac = MagneticACFEMPhysics3D(TetrahedronDomain(mesh, backend='cpu'), _RING_FREQUENCY, discretization='linear')
    ac.set_boundary(partial, 'perfect_magnetic_conductor')
    ac.add_coil('coil', winding, 'z', _DRIVE_TURNS, 1.0, path=path)
    refused('ac_partial_pmc_build_refused', ac)

    plain = MagneticACFEMPhysics3D(TetrahedronDomain(mesh, backend='cpu'), _RING_FREQUENCY, discretization='linear')
    coil = plain.add_coil('coil', winding, 'z', _DRIVE_TURNS, 1.0, path=path)
    try:
        plain._check_coil_terminals()
        message = ''
    except ValueError as error:
        message = str(error)
    add('ac_insulation_build_passes', not message and coil.terminal is not None and coil.terminal[1].size > 0,
        message=message, terminal_faces=0 if coil.terminal is None else int(coil.terminal[1].size),
        partial_faces=int(partial.size))


def _check_terminal_refusals(_):
    checks = SubChecks()
    _validation_checks(checks.add)
    _build_checks(checks.add)
    return checks.result()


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
    SelfTestCase(
        name='magnet3d_fem_coil_terminal_refusals',
        label="Coils of any shape on tetrahedra: refused 'window_face' terminal sides",
        description=("No solve. The half ring of magnet3d_fem_computed_coil_drive as a model (U open towards x_lo, "
                     "computed path, terminal 'window_face' on x_lo, input at -y), validated: magnetostatics_3d with "
                     'insulation and magnetic_fields_ac_3d with magnetic_insulation on x_lo pass without error, an '
                     'antisymmetry x_lo gives no terminal error; refused on the coil: magnetostatics_3d with symmetry '
                     'on x_lo, terminal side x_hi (no winding object reaches it), the tensor grid (computed path on '
                     'tetrahedra only); magnetic_fields_ac_3d with perfect_magnetic_conductor, symmetry or an '
                     'impedance_boundary on x_lo. Build backstop on the same Kuhn mesh (finalize, cpu, nothing '
                     'solved): magnetostatics_3d with a symmetry x_lo and magnetic_fields_ac_3d with a perfect '
                     'magnetic conductor on only the x_lo faces under half of one winding end (a partial selection) '
                     "raise their _check_coil_terminals error; magnetic_fields_ac_3d's check passes on the all-"
                     'insulation side, whose open terminal faces are non-empty. error = the number of failed '
                     'sub-checks; tolerance 0.'),
        specs=lambda: {}, check=_check_terminal_refusals),
)
