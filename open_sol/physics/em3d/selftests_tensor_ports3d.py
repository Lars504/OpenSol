"""Self-tests of ports in crystals turned about the port normal (CPU): the layer matrix of the em_fdtd_3d port modes
against the stepped operator, index, launch and crossed polarisation in a filled column and a post array, the 4 x 4 S
matrix of two crystals against Fresnel, and the em_fdfd_3d wave port (turned mesh, filled metal guide)."""
import cmath
import math
from dataclasses import replace

import numpy as np

from ...core.constants import C0
from ...core.model_check import STRICT
from ...model.schema import PORT_SWEEP_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_EM = 'em'
_INDICES = (2.0, 1.5)             # slow, fast axis in the port plane: illustrative, not a material's
_ANGLE = math.radians(30.0)       # slow axis from the first port axis u
_WAVELENGTH = 1.0e-6
_SEED = 5

# ---- layer matrix ----
_GRADED = ([50e-9, 60e-9, 45e-9, 55e-9], [40e-9, 50e-9, 60e-9, 50e-9], [55e-9, 45e-9, 50e-9])   # u, v, normal [m]
_BLOCH_ANGLE = 0.7                # k_u L_u [rad]
_MATRIX_TOLERANCE = 5e-6          # float32 kernels against float64 sums, entries below 1

# ---- launch ----
_CELL, _PML, _WINDOW = 50e-9, 16, 40     # window cells along the normal; 8 layer cells reflect 1e-3 of the power
_COLUMN, _ARRAY = 4, 8                   # transverse cells: filled column, post array (0.4 um period < wavelength)
_POST = slice(2, 6)                      # post cells of the array
_SOURCE_CELL, _BEHIND_EDGE, _AHEAD_EDGE = 10, 5, 28
_DURATION = 120e-15                      # s: pulse (~40 fs) + several transits of 13 fs
_INDEX_TOLERANCE = 2e-6                  # float32 permittivity tables
_POWER_TOLERANCE = 3e-3                  # |transmitted fraction - 1|
_LEAK_BOUND = 1e-4                       # power fraction reflected or behind the source: float32 + the 16-cell layer
_CROSS_BOUND = 1e-5                      # power fraction in the other polarisation
_SYMMETRY_TOLERANCE = 1e-6               # beta of equivalent orientations (float32 tables)

# ---- two crystals, four ports ----
_JOINT_CELL, _JOINT_CELLS = 40e-9, 40
_JOINT_ANGLES = (math.radians(30.0), math.radians(75.0))
_JOINT_TOLERANCE = 0.02                  # |S| vs Fresnel: grid error of the interface ~ (k d)^2 / 24 = 1 %
_SYMMETRIC_TOLERANCE = 5e-3              # |S - S^T|
_UNITARY_TOLERANCE = 1e-2                # |S^H S - 1|: layer reflection, pulse end

# ---- tetrahedra ----
_GUIDE_A, _GUIDE_B, _GUIDE_LENGTH, _GUIDE_CELLS = 0.02, 0.01, 0.03, (8, 4, 2)   # as em3d_fem_wave_port_guide
_GUIDE_INDICES = (1.4, 1.1)              # one propagating mode at k0 = 1.2 pi / a
_GUIDE_K0 = 1.2 * math.pi / _GUIDE_A
_TURNED_MESH_TOLERANCE = 1e-8            # the same discrete problem in turned coordinates (ARPACK, round-off)
_LOSSLESS_TOLERANCE = 1e-8               # power balance and reciprocity of the finite element solve
_GUIDE_MATCH, _GUIDE_PHASE = 2e-2, 3e-2  # 2D against 3D element dispersion, as in em3d_fem_wave_port_guide


def _turned(angle, indices=_INDICES, along=None):
    """3 x 3 tensor in the port frame (u, v, normal): slow axis at `angle` from u, `along` the permittivity along the
    normal (None: the fast one)."""
    cosine, sine = math.cos(angle), math.sin(angle)
    axes = np.array([[cosine, -sine], [sine, cosine]])
    tensor = np.zeros((3, 3))
    tensor[:2, :2] = axes @ np.diag(np.square(indices)) @ axes.T
    tensor[2, 2] = indices[1] ** 2 if along is None else along
    return tensor


def _model_axes(tensors, normal):
    """(nx, ny, nz, 3, 3) of a field (n_u, n_v, n_normal, 3, 3) given in the port frame."""
    order = [((normal + 1) % 3, (normal + 2) % 3, normal).index(axis) for axis in range(3)]
    return np.transpose(tensors, (*order, 3, 4))[..., order, :][..., order]


# ---- em3d_tensor_port_operator ----
def _check_operator(_results):
    """TensorUpdate3D.layer_coupling = the off-diagonal part of the stepped E update in that layer, every normal, with
    and without a Bloch phase; None for an unturned crystal."""
    from .selftests_tensor3d import _all_faces, _engine, _operator
    checks = SubChecks()
    rng = np.random.default_rng(_SEED)
    counts = tuple(len(widths) for widths in _GRADED)
    plane = np.array([[_turned(rng.uniform(0.0, math.pi), rng.uniform(1.2, 2.2, 2), rng.uniform(1.5, 5.0))
                       for _ in range(counts[1])] for _ in range(counts[0])])
    plane[1, 2] = plane[3, 0] = np.eye(3)            # vacuum cells beside the crystals
    tensors = np.repeat(plane[:, :, None], counts[2], axis=2)
    size = counts[0] * counts[1]
    for normal in range(3):
        u, v = (normal + 1) % 3, (normal + 2) % 3
        widths = [None, None, None]
        widths[u], widths[v], widths[normal] = _GRADED
        faces = {**_all_faces('pmc'), **{f'{"xyz"[u]}_{side}': 'periodic' for side in ('lo', 'hi')}}
        for name, angle in (('', 0.0), ('_bloch', _BLOCH_ANGLE)):
            bloch_k = [0.0, 0.0, 0.0]
            bloch_k[u] = angle / float(np.sum(_GRADED[0]))
            engine = _engine(widths, faces, _model_axes(tensors, normal), bloch_k=tuple(bloch_k))
            matrix, diagonal, _ = _operator(engine)
            index = np.empty(2 * size, dtype=np.int64)
            for number, axis in enumerate((u, v)):
                for place, (first, second) in enumerate(np.ndindex(*counts[:2])):
                    cell = [0, 0, 0]
                    cell[u], cell[v], cell[normal] = first, second, 1
                    index[number * size + place] = axis * matrix.shape[0] // 3 + np.ravel_multi_index(cell,
                                                                                                      engine.shape)
            expected = (matrix - np.diag(diagonal))[np.ix_(index, index)]
            coupling, largest = engine.tensor_update.layer_coupling(engine, normal, 1)
            checks.add_error(f'layer_matrix_{"xyz"[normal]}{name}', np.abs(coupling.toarray() - expected).max(),
                             _MATRIX_TOLERANCE, largest_entry=float(np.abs(expected).max()))
            principal = float(np.linalg.eigvalsh(plane).max())
            checks.add_error(f'largest_{"xyz"[normal]}{name}', abs(largest / principal - 1.0), 1e-6)
    return checks.result()


# ---- em3d_tensor_port_launch ----
def _physics(plane, normal=2):
    """EMPhysics3D periodic across the port of the (n_u, n_v, 3, 3) port-frame tensors `plane`, uniform along the axis
    `normal` with absorbing ends."""
    from .physics3d import EMPhysics3D
    from .selftests_tensor3d import _all_faces, _domain
    count = _WINDOW + 2 * _PML
    tensors = _model_axes(np.repeat(plane[:, :, None], count, axis=2), normal)
    faces = {**_all_faces('periodic'), **{f'{"xyz"[normal]}_{side}': 'cpml' for side in ('lo', 'hi')}}
    widths = tuple(np.full(cells, _CELL) for cells in tensors.shape[:3])
    return EMPhysics3D(_domain(widths, faces, tensors, npml=_PML))


def _filled_plane(tensor, count=_COLUMN):
    return np.broadcast_to(tensor, (count, count, 3, 3)).copy()


def _post_plane(angle):
    plane = _filled_plane(np.eye(3), _ARRAY)
    plane[_POST, _POST] = _turned(angle)
    return plane


def _launch(physics, normal, mode_number):
    """({name: (positive, negative) power fractions at the carrier}, source, first monitor ahead) of a run with mode
    `mode_number` launched along +normal."""
    from .mode_ports3d import mode_monitor_result_3d
    axis = 'xyz'[normal]
    source = physics.add_mode_source(axis, (_SOURCE_CELL + 0.5) * _CELL, 'positive', mode_number=mode_number,
                                     wavelength=_WAVELENGTH, bandwidth=0.3)
    monitors = {name: physics.add_mode_monitor(axis, edge * _CELL, mode_number=number, wavelengths=[_WAVELENGTH])
                for name, edge, number in (('behind', _BEHIND_EDGE, mode_number), ('ahead', _AHEAD_EDGE, mode_number),
                                           ('other', _AHEAD_EDGE, 3 - mode_number))}
    physics.finalize()
    for _ in range(int(_DURATION / physics.engine.dt)):
        physics.step()
    fractions = {}
    for name, monitor in monitors.items():
        series = mode_monitor_result_3d(monitor, physics)['series']
        fractions[name] = tuple(float(series[f'fraction_{direction}'][0]) for direction in ('positive', 'negative'))
    return fractions, source, monitors['ahead']


def _grid_index(index, dt):
    """beta_d / k0 of a plane wave of refractive index `index` along an axis of the grid (mode_ports3d header)."""
    omega = 2.0 * math.pi * C0 / _WAVELENGTH
    k0 = 2.0 * math.sin(0.5 * omega * dt) / (dt * C0)
    return 2.0 / _CELL * math.asin(0.5 * index * k0 * _CELL) * C0 / omega


def _check_launch(_results):
    from .mode_ports3d import solve_port_modes
    checks = SubChecks()
    omega = 2.0 * math.pi * C0 / _WAVELENGTH
    layer = _PML + _SOURCE_CELL

    def judge(name, fractions):
        checks.add_error(f'{name}_transmitted', abs(fractions['ahead'][0] - 1.0), _POWER_TOLERANCE)
        checks.add_bound(f'{name}_reflected', abs(fractions['ahead'][1]), _LEAK_BOUND)
        checks.add_bound(f'{name}_behind_the_source', max(map(abs, fractions['behind'])), _LEAK_BOUND)
        checks.add_bound(f'{name}_other_polarisation', max(map(abs, fractions['other'])), _CROSS_BOUND)

    # filled column: plane waves along the normal, polarised along the turned axes
    for name, normal, number in (('slow_z', 2, 1), ('fast_y', 1, 2)):
        physics = _physics(_filled_plane(_turned(_ANGLE)), normal)
        fractions, source, monitor = _launch(physics, normal, number)
        expected = _grid_index(_INDICES[number - 1], physics.engine.dt)
        checks.add_error(f'{name}_index', abs(complex(monitor.n_eff()[0]) / expected - 1.0), _INDEX_TOLERANCE)
        direction = np.array([np.mean(source.mode.ex), np.mean(source.mode.ey)])
        axis = np.array([math.cos(_ANGLE), math.sin(_ANGLE)]) if number == 1 else np.array([-math.sin(_ANGLE),
                                                                                           math.cos(_ANGLE)])
        checks.add_error(f'{name}_polarisation', 1.0 - abs(direction @ axis) / np.linalg.norm(direction), 1e-8)
        judge(name, fractions)

    # array of posts in vacuum: a guided mode of an inhomogeneous cross-section
    fractions, _, _ = _launch(_physics(_post_plane(_ANGLE)), 2, 1)
    judge('post', fractions)

    def betas(plane, normal=2):
        physics = _physics(plane, normal)
        physics.finalize()
        modes = solve_port_modes(physics, normal, layer, omega, 4).modes
        return np.array([complex(mode.beta) for mode in modes[:2]]), physics.engine
    reference, _ = betas(_post_plane(_ANGLE))
    for name, angle, normal in (('mirrored', -_ANGLE, 2), ('axes_swapped', 0.5 * math.pi - _ANGLE, 2),
                                ('normal_x', _ANGLE, 0), ('normal_y', _ANGLE, 1)):
        other, _ = betas(_post_plane(angle), normal)
        checks.add_error(f'post_{name}', np.abs(other / reference - 1.0).max(), _SYMMETRY_TOLERANCE)

    # a quarter turn is no turned crystal: the diagonal operator, the same modes bit by bit
    quarter, engine = betas(_post_plane(0.5 * math.pi))
    swapped = _filled_plane(np.eye(3), _ARRAY)
    swapped[_POST, _POST] = np.diag([_INDICES[1] ** 2, _INDICES[0] ** 2, _INDICES[1] ** 2])
    plain, _ = betas(swapped)
    checks.add('quarter_turn_is_diagonal', engine.tensor_update is None and bool(np.array_equal(quarter, plain)),
               [repr(value) for value in quarter - plain])

    # a crystal tilted against the normal is refused by source and monitor
    tilted = _turned(0.0)
    tilted[0, 2] = tilted[2, 0] = 0.2

    def port(kind):
        physics = _physics(_filled_plane(tilted))
        if kind == 'source':
            physics.add_mode_source('z', (_SOURCE_CELL + 0.5) * _CELL, wavelength=_WAVELENGTH)
        else:
            physics.add_mode_monitor('z', _AHEAD_EDGE * _CELL, wavelengths=[_WAVELENGTH])
        try:
            physics.finalize()
        except ValueError as exc:
            checks.add(f'tilted_{kind}_refused', 'tilted' in str(exc), str(exc))
        else:
            checks.add(f'tilted_{kind}_refused', False, 'nothing raised')
    port('source')
    port('monitor')
    return checks.result(post_n_eff=[str(value * C0 / omega) for value in reference])


# ---- em3d_tensor_port_joint ----
def _joint_spec():
    """Column (periodic across) of two crystals turned by _JOINT_ANGLES about z, both polarisations of both ends as
    ports of a port_sweep."""
    cell, size, length = _JOINT_CELL, 4 * _JOINT_CELL, _JOINT_CELLS * _JOINT_CELL
    materials, geometry = [], []
    for name, angle, start in (('left', _JOINT_ANGLES[0], 0.0), ('right', _JOINT_ANGLES[1], 0.5 * length)):
        tensor = _turned(angle)
        geometry.append(GeometrySpec(name, 'box', {'x0': 0.0, 'x1': size, 'y0': 0.0, 'y1': size, 'z0': start,
                                                   'z1': start + 0.5 * length}))
        materials.append(MaterialSpec(f'{name}_crystal', selection=[name], properties={
            'eps_r': float(tensor[2, 2]), 'eps_xx': float(tensor[0, 0]), 'eps_yy': float(tensor[1, 1]),
            'eps_xy': float(tensor[0, 1])}))
    band = {'wavelength_start': 0.98 * _WAVELENGTH, 'wavelength_stop': 1.02 * _WAVELENGTH, 'n_wavelengths': 2}
    ports = [FeatureSpec(f'{side}{number}', 'mode_monitor', [], {'normal': 'z', 'position': edge * cell,
                                                                 'mode_number': number, **band})
             for side, edge in (('a', 8), ('b', _JOINT_CELLS - 8)) for number in (1, 2)]
    sweep = FeatureSpec('smatrix', 'sparameters', [], {
        'ports': 'a1:negative, a2:negative, b1:positive, b2:positive', 'wavelength': _WAVELENGTH, 'bandwidth': 0.3})
    settings = {f'bc_{axis}_{side}': 'periodic' for axis in 'xy' for side in ('lo', 'hi')}
    return ModelSpec(
        title='Self-test: S matrix of two turned crystals',
        domain=DomainSpec(size_x=size, size_y=size, size_z=length), geometry=geometry, materials=materials,
        physics=[PhysicsSpec(_EM, 'em_fdtd_3d', settings={**settings, 'pml_cells': _PML}, features=[sweep, *ports])],
        mesh=MeshSpec(mode='uniform', dx=cell), solver_defaults=cpu_defaults(),
        study=StudySpec(type=PORT_SWEEP_STUDY, settings={'auto_shutoff': 1e-7, 'max_duration': 2e-13}))


def _fresnel():
    """|S| (a1, a2, b1, b2) of the plane interface at normal incidence: E_t continuous, N (E_in - E_out) continuous with
    the index matrices N = R diag(n) R^T of the two sides; power waves sqrt(n) E along the principal axes."""
    n_slow_fast = np.array(_INDICES)
    axes = [np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
            for angle in _JOINT_ANGLES]
    matrices = [frame @ np.diag(n_slow_fast) @ frame.T for frame in axes]
    s = np.empty((4, 4))
    for side in (0, 1):
        incident = axes[side] / np.sqrt(n_slow_fast)               # columns: unit power per mode
        total = np.linalg.solve(matrices[0] + matrices[1], 2.0 * matrices[side] @ incident)
        for out, field in ((side, total - incident), (1 - side, total)):
            s[2 * out:2 * out + 2, 2 * side:2 * side + 2] = np.sqrt(n_slow_fast)[:, None] * (axes[out].T @ field)
    return np.abs(s)


def _check_joint(results_by_name):
    checks = SubChecks()
    expected = _fresnel()
    checks.add_error('fresnel_lossless', np.abs(np.sum(expected ** 2, axis=0) - 1.0).max(), 1e-12)
    sp = results_by_name['run'].sparameters(_EM, 'smatrix')
    checks.add('complete', sp.complete and sp.ports == ('a1', 'a2', 'b1', 'b2'), list(sp.ports))
    checks.add_error('fresnel', np.abs(np.abs(sp.s) - expected).max(), _JOINT_TOLERANCE, expected=expected.tolist(),
                     found=np.abs(sp.s[0]).tolist())
    checks.add_error('symmetric', np.abs(sp.s - np.swapaxes(sp.s, 1, 2)).max(), _SYMMETRIC_TOLERANCE)
    products = np.einsum('fki,fkj->fij', np.conj(sp.s), sp.s)
    checks.add_error('unitary', np.abs(products - np.eye(4)).max(), _UNITARY_TOLERANCE)
    return checks.result()


# ---- em3d_tensor_port_fem ----
def _check_fem(_results):
    from ...model.triangle_meshing import triangulate
    from ..em.boundaries import BoundaryConfig
    from ..em.fem_modes import FEMModeMaterials, fem_mode_layout, solve_fem_modes
    from ..em.selftests_modes_fem import _sizing
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    from .fem_ports3d import WavePort3D
    from .fem_tensor3d import refuse_tensor_face, tensor_materials
    from .selftests_fem_ports3d import _guide_mesh
    checks = SubChecks()
    omega = _GUIDE_K0 * C0

    # the mode solver: a metal guide full of a turned crystal = the turned mesh with the crystal along the axes
    spec = ModelSpec(title='Self-test: turned crystal in a metal guide',
                     domain=DomainSpec(size_x=_GUIDE_A, size_y=_GUIDE_B))
    mesh = triangulate(spec, {}, sizing=_sizing(_GUIDE_B / 3.0))
    cosine, sine = math.cos(_ANGLE), math.sin(_ANGLE)
    back = np.array([[cosine, -sine], [sine, cosine]])   # points @ back: coordinates along the crystal axes
    turned_mesh = replace(mesh, points=mesh.points @ back, midside_points=mesh.midside_points @ back)
    config = BoundaryConfig(x_lo='pec', x_hi='pec', y_lo='pec', y_hi='pec')
    count = mesh.n_elements

    def modes(on, tensor):
        full = [np.full(count, value, dtype=np.complex128) for value in (*np.diag(tensor), 1.0)]
        shear = None if tensor[0, 1] == 0.0 else np.full(count, tensor[0, 1], dtype=np.complex128)
        materials = FEMModeMaterials(*full, pec=np.zeros(count, dtype=bool), eps_xy=shear)
        found = solve_fem_modes(fem_mode_layout(on, 2, config), materials, omega, 3).modes
        return np.array([complex(mode.beta) ** 2 for mode in found]) / _GUIDE_K0 ** 2
    tensor = _turned(_ANGLE, _GUIDE_INDICES)
    aligned = _turned(0.0, _GUIDE_INDICES)
    found, expected = modes(mesh, tensor), modes(turned_mesh, aligned)
    checks.add_error('turned_mesh', np.abs(found - expected).max(), _TURNED_MESH_TOLERANCE,
                     n_eff_squared=[str(value) for value in found])
    checks.add_bound('turning_counts', np.abs(found - modes(mesh, aligned)).max(), 1e-2, at_least=True)

    # two wave ports normal to x on the filled guide
    solid = _guide_mesh(_GUIDE_CELLS, _GUIDE_LENGTH, _GUIDE_B)
    n = solid.n_elements
    pec = np.zeros(n, dtype=bool)
    model = _model_axes(tensor[None, None, None], 0)[0, 0, 0]
    diagonal = np.tile(np.diag(model).astype(np.complex128), (n, 1))

    def physics(shear, gyration=(0.0, 0.0, 0.0)):
        tensors = tensor_materials(np.tile(np.asarray(shear, dtype=np.float64), (n, 1)), np.tile(gyration, (n, 1)), pec)
        walls = {'x_lo': 'pmc', 'x_hi': 'pmc', 'y_lo': 'pec', 'y_hi': 'pec', 'z_lo': 'pec', 'z_hi': 'pec'}
        return FEMPhysics3D(solid, BoundaryConfig3D(walls), element_order=2,
                            materials=lambda _omega: (diagonal, np.ones(n, dtype=np.complex128), pec),
                            tensor_materials=lambda _omega: tensors)
    fem = physics((0.0, 0.0, model[1, 2]))
    ports = [fem.add_boundary_term(WavePort3D(f'port{number}', face)) for number, face in ((1, 'x_lo'), (2, 'x_hi'))]
    s = np.asarray(fem.solve_driven(omega).scattering.s)
    beta = complex(ports[0].modes[0].beta)
    checks.add_error('single_mode', abs(beta.imag / beta.real) if beta.real > 0.0 else math.inf, 1e-9, beta=str(beta))
    checks.add_error('port_index', abs((beta / _GUIDE_K0) ** 2 - found[0]), 1e-2)   # another, coarser triangle mesh
    checks.add_bound('reflection', max(abs(s[0, 0]), abs(s[1, 1])), _GUIDE_MATCH)
    checks.add_error('phase', abs(cmath.phase((s[1, 0] / cmath.exp(-1j * beta * _GUIDE_LENGTH)) ** 2)) / 2.0,
                     _GUIDE_PHASE)   # modulo pi: the sign of a mode is free
    checks.add_error('power', np.abs(np.sum(np.abs(s) ** 2, axis=0) - 1.0).max(), _LOSSLESS_TOLERANCE)
    checks.add_error('reciprocity', abs(s[0, 1] - s[1, 0]), _LOSSLESS_TOLERANCE)

    # what a wave port does not take
    owners = np.arange(3)
    for name, shear, gyration in (('eps_xy', (0.1, 0.0, 0.0), (0.0, 0.0, 0.0)),
                                  ('eps_xz', (0.0, 0.1, 0.0), (0.0, 0.0, 0.0)),
                                  ('gyration', (0.0, 0.0, 0.0), (0.1, 0.0, 0.0))):
        medium = physics(shear, gyration)
        checks.add_raises(f'{name}_refused', lambda medium=medium: refuse_tensor_face(
            STRICT, medium, owners, omega, 'port', key='port', normal_axis=0))
    refuse_tensor_face(STRICT, fem, owners, omega, 'port', key='port', normal_axis=0)   # raises when it should not
    checks.add_raises('other_faces_refuse', lambda: refuse_tensor_face(STRICT, fem, owners, omega, 'far field',
                                                                       key='far field'))
    return checks.result(s=[[str(value) for value in row] for row in s])


TENSOR_PORTS_3D_CASES = (
    SelfTestCase(
        name='em3d_tensor_port_operator',
        label='EM 3D ports in turned crystals: layer matrix of the port modes',
        description='em_fdtd_3d, graded 4 x 4 x 3 grid of random crystals turned about the port normal beside vacuum '
                    'cells, for each normal, with and without a Bloch phase: the matrix the port mode solver gets for '
                    'a layer is the off-diagonal part of the stepped E update in that layer. Tolerance: float32 '
                    'round-off, uncalibrated.',
        specs=lambda: {}, check=_check_operator, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_tensor_port_launch',
        label='EM 3D ports in turned crystals: index, launch, polarisation',
        description='em_fdtd_3d, a periodic column filled with a crystal (indices 2.0 / 1.5) turned by 30 degrees in '
                    'the port plane: the port index is that of the principal axis on the grid, the launched mode is '
                    'transmitted whole, nothing goes back or into the other polarisation; the same for a mode of an '
                    'array of turned posts, whose index does not depend on mirror images, axis order or port normal. '
                    'A quarter turn gives the diagonal modes bit by bit; a crystal tilted against the normal is '
                    'refused. Tolerances estimated, uncalibrated.',
        specs=lambda: {}, check=_check_launch, max_wall_time=90.0),
    SelfTestCase(
        name='em3d_tensor_port_joint',
        label='EM 3D ports in turned crystals: S matrix of two crystals',
        description='One port_sweep study of em_fdtd_3d: two crystals turned by 30 and 75 degrees meet in a periodic '
                    'column, both polarisations of both ends are ports. |S| (4 x 4) against the Fresnel formulas of '
                    f'the index matrices ({_JOINT_TOLERANCE:g}: grid error of 40 nm cells), S symmetric and unitary. '
                    'Tolerances estimated, uncalibrated.',
        specs=lambda: {'run': _joint_spec()}, check=_check_joint, max_wall_time=120.0),
    SelfTestCase(
        name='em3d_tensor_port_fem',
        label='EM 3D ports in turned crystals: wave ports on tetrahedra',
        description='The triangle mode solver of the em_fdfd_3d wave ports with an in-plane off-diagonal permittivity '
                    'gives the modes of the same mesh turned onto the crystal axes; two ports on a metal guide full '
                    'of that crystal: matched, lossless and reciprocal; entries along the port normal and a gyration '
                    'are refused. Tolerances estimated, uncalibrated.',
        specs=lambda: {}, check=_check_fem, max_wall_time=60.0),
)
