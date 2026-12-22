"""Self-tests of magnetostatics_3d on tetrahedron meshes (MagneticFEMPhysics3D; builtin Kuhn meshes on the cpu backend,
no gmsh unless noted): the coil edge drive (CPU check), layered and saturating slabs against the continuous 1D
solutions (exact for P1 / P2 on aligned elements), a permeable sphere on gmsh tetrahedra (skipped without gmsh), an
empty box in a uniform field and the coil energy identity on cpu and gpu, a cube magnet and an applied field under the
BEM exterior. Specs built fresh; registered by
definition3d."""
import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import last_value, max_relative_error, scaled_worst_result, worst_error
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, ParameterSpec,
                           PhysicsSpec, RefinementSpec, SolverDefaultsSpec, StudySpec, SweepSpec)
from .selftests import _NONLINEAR_SETTINGS as _SATURATION_SETTINGS, _energy_value, _nonlinear_iterations
from .selftests_3d import (_HELD_POTENTIAL, _SATURATING_CURVES, _SATURATING_MATERIALS, _SATURATING_POTENTIAL,
                           _SATURATING_RUNS, _SLAB_CELL, _SLAB_PERMEABILITY, _SLAB_RANGE, _UNIFORM_FIELD, BISECTIONS,
                           MAGNETOSTATICS_3D_TYPE_NAME, _box, _derived, _inverse_curve, _report, _slab_errors,
                           _slab_parts, _volume)

_MAGNETIC = 'magnetic'
_TOLERANCE = 1e-6   # exact FEM solutions, float32 sample storage
_AXES = 'xyz'


# ---- shared helpers ----
def _tetrahedra_mesh(cell):
    return MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')


def _fem_spec(title, size, features, materials=(), geometry=(), cell=_SLAB_CELL, discretization='quadratic',
              settings=None, backend='cpu', mesh=None):
    """Stationary magnetostatics_3d-only model on a builtin tetrahedra mesh (Automatic linear solver: host SuperLU)."""
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]),
        geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_3D_TYPE_NAME,
                             settings={'discretization': discretization, **(settings or {})},
                             features=list(features))],
        meshes=[mesh if mesh is not None else _tetrahedra_mesh(cell)],
        solver_defaults=SolverDefaultsSpec(backend=backend),
        study=StudySpec(type=STATIONARY_STUDY))


# ---- magnet3d_fem_coil_drive (CPU) ----
_DRIVE_CELL = 1e-4                                      # m, Kuhn cubes
_DRIVE_CELLS = (10, 10, 12)
_DRIVE_OUTER = ((2, 2, 3), (8, 8, 9))                   # cells: square winding around z (outer minus inner box)
_DRIVE_INNER = ((4, 4, 3), (6, 6, 9))
_DRIVE_TURNS = 50
_DRIVE_TOLERANCE = 1e-10                                # float64 sums of edge integrals


def _line_circulation(mesh, per_ampere, x, y):
    """Sum of the edge integrals along the node line (x, y) parallel to z, oriented toward +z."""
    tolerance = 1e-6 * _DRIVE_CELL
    on_line = (np.abs(mesh.points[:, 0] - x) < tolerance) & (np.abs(mesh.points[:, 1] - y) < tolerance)
    edges = np.flatnonzero(on_line[mesh.edges[:, 0]] & on_line[mesh.edges[:, 1]])
    rise = mesh.points[mesh.edges[edges, 1], 2] - mesh.points[mesh.edges[edges, 0], 2]
    return float(np.sum(np.sign(rise) * per_ampere[edges]))


def _check_coil_drive(results_by_name):
    """Edge drive of a square winding on a Kuhn mesh: axial length, circulation along the axis = turns, 0 outside the
    winding, the ramp s in [0, 1] on the z edges within the winding's axial extent; error = largest error over its
    tolerance (failed sub-checks)."""
    from ...fem.mesh3d import structured_box_mesh
    from ...fem.sampling3d import PointLocator3D
    from .coils3d import coil_edge_drive_per_ampere
    mesh = structured_box_mesh(*(np.arange(count + 1) * _DRIVE_CELL for count in _DRIVE_CELLS))
    centroids = mesh.centroids()

    def inside(box):
        low, high = (np.asarray(corner, dtype=np.float64) * _DRIVE_CELL for corner in box)
        return np.all((centroids > low) & (centroids < high), axis=1)

    winding = inside(_DRIVE_OUTER) & ~inside(_DRIVE_INNER)
    per_ampere, length = coil_edge_drive_per_ampere(mesh, winding, 'z', _DRIVE_TURNS, 'coil',
                                                    PointLocator3D(mesh).locate)
    expected_length = (_DRIVE_OUTER[1][2] - _DRIVE_OUTER[0][2]) * _DRIVE_CELL
    centre = 0.5 * (_DRIVE_INNER[0][0] + _DRIVE_INNER[1][0]) * _DRIVE_CELL
    axis_circulation = _line_circulation(mesh, per_ampere, centre, centre)
    outside_circulation = _line_circulation(mesh, per_ampere, _DRIVE_CELL, _DRIVE_CELL)
    start, end = mesh.points[mesh.edges[:, 0]], mesh.points[mesh.edges[:, 1]]
    axial = (np.all(np.abs(end[:, :2] - start[:, :2]) < 1e-6 * _DRIVE_CELL, axis=1)
             & (np.minimum(start[:, 2], end[:, 2]) >= _DRIVE_OUTER[0][2] * _DRIVE_CELL - 1e-6 * _DRIVE_CELL)
             & (np.maximum(start[:, 2], end[:, 2]) <= _DRIVE_OUTER[1][2] * _DRIVE_CELL + 1e-6 * _DRIVE_CELL))
    ramp = per_ampere[axial] / ((_DRIVE_TURNS / length) * (end[axial, 2] - start[axial, 2]))
    # off the winding (closed hole box, outer box faces and beyond) s is exactly 1 / 0: no curl T leaks there
    tolerance = 1e-6 * _DRIVE_CELL
    transverse = start[axial, :2]
    inner_low, inner_high = (np.asarray(corner[:2], dtype=np.float64) * _DRIVE_CELL for corner in _DRIVE_INNER)
    outer_low, outer_high = (np.asarray(corner[:2], dtype=np.float64) * _DRIVE_CELL for corner in _DRIVE_OUTER)
    in_hole = np.all((transverse >= inner_low - tolerance) & (transverse <= inner_high + tolerance), axis=1)
    outside = np.any((transverse <= outer_low + tolerance) | (transverse >= outer_high - tolerance), axis=1)
    errors = {'axial_length': abs(length - expected_length) / expected_length,
              'axis_circulation': abs(axis_circulation - _DRIVE_TURNS) / _DRIVE_TURNS,
              'outside_circulation': abs(outside_circulation) / _DRIVE_TURNS,
              'ramp_bounds': max(0.0, float(ramp.max()) - 1.0, -float(ramp.min())),
              'hole_ramp': float(np.abs(ramp[in_hole] - 1.0).max()),
              'outside_ramp': float(np.abs(ramp[outside]).max())}
    return scaled_worst_result(errors, {name: _DRIVE_TOLERANCE for name in errors}, axis_circulation=axis_circulation,
                               axial_length=length, n_axial_edges=int(axial.sum()))


# ---- uniform field (magnet3d_fem_cpu_gpu) ----
# 12 x 3 x 2 cubes: slender, because the volume reads sample 96 points along the longest side and the same spacing
# across (fem.domain3d)
_FEM_UNIFORM_CELL = 5e-5                                # m
_FEM_UNIFORM_BOX = (6e-4, 1.5e-4, 1e-4)                 # m


def _uniform_spec(order, backend='cpu'):
    """Empty box in the oblique applied field on Kuhn tetrahedra, a B_abs probe at the box centre."""
    centre = dict(zip(_AXES, (0.5 * size for size in _FEM_UNIFORM_BOX)))
    field = dict(zip(('B_x', 'B_y', 'B_z'), _UNIFORM_FIELD))
    return _fem_spec(
        f'3D empty box in a uniform field on tetrahedra ({order})', _FEM_UNIFORM_BOX,
        [FeatureSpec('applied', 'external_field', ['all'], field),
         FeatureSpec('probe', 'probe', ['probe_point'], {'component': 'B_abs'})],
        geometry=[GeometrySpec('probe_point', 'point', centre)], cell=_FEM_UNIFORM_CELL, discretization=order,
        backend=backend)


def _uniform_errors(results):
    """Deviations of B, mu0 H (relative to |B_ext|) and phi_m (relative to max |phi_m|) from the uniform field on the
    sample lattice, and of the centre probe."""
    applied = np.asarray(_UNIFORM_FIELD, dtype=np.float64)
    scale = float(np.linalg.norm(applied))
    errors = {}
    centres = None
    for index, axis in enumerate(_AXES):
        flux_density, centres = _volume(results, f'B_{axis}')
        field_strength, _ = _volume(results, f'H_{axis}')
        errors[f'B_{axis}'] = float(np.max(np.abs(flux_density - applied[index]))) / scale
        errors[f'H_{axis}'] = float(np.max(np.abs(MU0 * field_strength - applied[index]))) / scale
    potential, _ = _volume(results, 'phi_m')
    grids = np.meshgrid(*centres, indexing='ij')
    expected = -(applied[0] * grids[0] + applied[1] * grids[1] + applied[2] * grids[2]) / MU0
    errors['phi_m'] = max_relative_error(potential, expected)
    errors['probe_B_abs'] = abs(last_value(results, _MAGNETIC, 'probe') - scale) / scale
    return errors


# ---- magnet3d_fem_layered_slab / magnet3d_fem_saturating_slab ----
# One long side only (the sample lattice, see above); counts are multiples of 5, so the slab faces fall on cell faces
_LAYERED_BOX = tuple(count * _SLAB_CELL for count in (5, 5, 20))
# the drive along x needs the 15 free air cells of selftests_3d (the series reluctance that sets B ~ 0.59 T)
_SATURATING_BOX = tuple(count * _SLAB_CELL for count in (20, 5, 5))
# run: (slab normal axis, drive axis, order); tangential pins mu along each axis, normal the series B
_LAYERED_RUNS = {'tangential_x': (0, 1, 'quadratic'), 'tangential_y': (1, 2, 'quadratic'),
                 'tangential_z': (2, 0, 'quadratic'), 'normal_z': (2, 2, 'quadratic'), 'normal_x': (0, 0, 'linear')}


def _slab_spec(slab_axis, drive_axis, order, box, slab_properties=None, potential=_HELD_POTENTIAL, settings=None,
               kind='permeable'):
    """The magnet3d_layered_slab layout (selftests_3d._slab_parts) in `box` on Kuhn tetrahedra of the same cell."""
    features, materials, geometry = _slab_parts(slab_axis, drive_axis, slab_properties, potential, box)
    return _fem_spec(f'3D {kind} slab on tetrahedra normal to {_AXES[slab_axis]}, driven along {_AXES[drive_axis]} '
                     f'({order})', box, features, materials=materials, geometry=geometry, discretization=order,
                     settings=settings)


def _slab_layout(slab_axis, drive_axis, centres, box):
    """(iron mask, held mask, drive coordinate, (slab low, high)) on the sample lattice."""
    grids = np.meshgrid(*centres, indexing='ij')
    low, high = (fraction * box[slab_axis] for fraction in _SLAB_RANGE)
    iron = (grids[slab_axis] >= low) & (grids[slab_axis] < high)   # sample centres never lie on the slab faces
    position = grids[drive_axis]
    return iron, position < _SLAB_CELL, position, (low, high)


def _series_potential(position, field_air, field_iron, bounds, potential):
    """Omega [A] along the drive axis from the held layer face (Omega_0) through air, the iron band, air."""
    low, high = bounds
    drop = (field_air * (np.clip(position, _SLAB_CELL, low) - _SLAB_CELL)
            + field_iron * (np.clip(position, low, high) - low) + field_air * (np.clip(position, high, None) - high))
    return potential - drop


def _slab_expected(slab_axis, drive_axis, centres, box, iron_field_of_flux=None, iron_flux_of_field=None,
                   potential=_HELD_POTENTIAL):
    """Continuous (B_d, H_d, phi_m, iron mask) on the sample lattice: normal (slab axis = drive axis) one B through the
    series air / iron / air with Omega_0 = sum of length H; tangential H = Omega_0 / (L - layer) everywhere; B, H = 0
    and phi_m = Omega_0 in the held layer. Iron: mu_dc 1e5, or the curve (H(B) / B(H) callables)."""
    iron, held, position, (low, high) = _slab_layout(slab_axis, drive_axis, centres, box)
    free_length = box[drive_axis] - _SLAB_CELL
    if iron_field_of_flux is None:
        iron_field_of_flux = lambda flux: flux / (MU0 * _SLAB_PERMEABILITY)   # noqa: E731
        iron_flux_of_field = lambda field: MU0 * _SLAB_PERMEABILITY * field   # noqa: E731
    if slab_axis == drive_axis:
        air_length, iron_length = free_length - (high - low), high - low

        def magnetomotive_force(flux):
            return air_length * flux / MU0 + iron_length * iron_field_of_flux(flux)

        lower, upper = 0.0, MU0 * potential / air_length   # the air alone bounds B
        for _ in range(BISECTIONS):
            middle = 0.5 * (lower + upper)
            lower, upper = (middle, upper) if magnetomotive_force(middle) < potential else (lower, middle)
        flux = 0.5 * (lower + upper)
        field_air, field_iron = flux / MU0, iron_field_of_flux(flux)
        flux_density = np.full(position.shape, flux)
        field_strength = np.where(iron, field_iron, field_air)
        omega = _series_potential(position, field_air, field_iron, (low, high), potential)
    else:
        field = potential / free_length
        field_strength = np.full(position.shape, field)
        flux_density = np.where(iron, iron_flux_of_field(field), MU0 * field)
        omega = potential * (box[drive_axis] - position) / free_length
    return (np.where(held, 0.0, flux_density), np.where(held, 0.0, field_strength), np.where(held, potential, omega),
            iron & ~held)


def _layered_runs():
    return {run: _slab_spec(*settings, _LAYERED_BOX) for run, settings in _LAYERED_RUNS.items()}


def _check_layered(results_by_name):
    errors = {}
    for run, (slab_axis, drive_axis, _) in _LAYERED_RUNS.items():
        results = results_by_name[run]
        centres = _volume(results, 'phi_m')[1]
        expected = _slab_expected(slab_axis, drive_axis, centres, _LAYERED_BOX)
        for key, value in _slab_errors(results, drive_axis, expected, _HELD_POTENTIAL, shape=None).items():
            errors[f'{run}_{key}'] = value
    return _report(errors)


# ---- magnet3d_fem_anisotropic_slab ----
# The layered slab normal to z with mu_dc_xx / _yy / _zz all different, driven along each axis in turn: drive z is the
# normal series (B uniform, H_iron = B / (mu0 mu_zz)), drives x and y are tangential (H uniform, B_iron = mu0 mu_ii
# H): each run sees exactly one component, exact on the aligned linear elements. Any permutation of the components
# (or one axis read for all) puts another value in some run: B_iron or H_iron off by >= 20 % of the run's maximum
# (the least: mu_xx read in the normal run) against the exact 1e-6.
_ANISOTROPIC_PERMEABILITY = (4.0, 20.0, 2.0)            # mu_dc_xx, _yy, _zz of the slab
_ANISOTROPIC_RUNS = {f'drive_{axis}': (2, index) for index, axis in enumerate(_AXES)}   # run: (slab axis, drive axis)


def _anisotropic_runs():
    properties = {f'mu_dc_{axis}{axis}': value for axis, value in zip(_AXES, _ANISOTROPIC_PERMEABILITY)}
    return {run: _slab_spec(*axes, 'linear', _LAYERED_BOX, slab_properties=properties, kind='anisotropic')
            for run, axes in _ANISOTROPIC_RUNS.items()}


def _check_anisotropic(results_by_name):
    errors = {}
    for run, (slab_axis, drive_axis) in _ANISOTROPIC_RUNS.items():
        results = results_by_name[run]
        centres = _volume(results, 'phi_m')[1]
        permeability = _ANISOTROPIC_PERMEABILITY[drive_axis]
        expected = _slab_expected(slab_axis, drive_axis, centres, _LAYERED_BOX,
                                  iron_field_of_flux=lambda flux, mu=permeability: flux / (MU0 * mu),
                                  iron_flux_of_field=lambda field, mu=permeability: MU0 * mu * field)
        for key, value in _slab_errors(results, drive_axis, expected, _HELD_POTENTIAL, shape=None).items():
            errors[f'{run}_{key}'] = value
    return _report(errors, permeability=dict(zip(_AXES, _ANISOTROPIC_PERMEABILITY)))


def _saturating_runs():
    return {run: _slab_spec(*axes, 'linear', _SATURATING_BOX, slab_properties=_SATURATING_MATERIALS[material](),
                            potential=_SATURATING_POTENTIAL, settings=_SATURATION_SETTINGS,
                            kind=f'saturating ({material})')
            for run, (material, axes) in _SATURATING_RUNS.items()}


def _check_saturating(results_by_name):
    """B, H, phi_m per run against the continuous series / imposed-H solution on the iron curve, and mu_eff = B / (mu0
    H) in the free iron."""
    errors, iterations = {}, {}
    for run, (material, axes) in _SATURATING_RUNS.items():
        curve = _SATURATING_CURVES[material]
        results = results_by_name[run]
        centres = _volume(results, 'phi_m')[1]
        expected = _slab_expected(*axes, centres, _SATURATING_BOX,
                                  iron_field_of_flux=lambda flux, curve=curve: _inverse_curve(curve, flux),
                                  iron_flux_of_field=curve, potential=_SATURATING_POTENTIAL)
        for key, value in _slab_errors(results, axes[1], expected, _SATURATING_POTENTIAL, shape=None).items():
            errors[f'{run}_{key}'] = value
        permeability, _ = _volume(results, 'mu_eff')
        free_iron = expected[3]
        expected_permeability = expected[0][free_iron] / (MU0 * expected[1][free_iron])
        errors[f'{run}_mu_eff'] = float(np.max(np.abs(permeability[free_iron] / expected_permeability - 1.0)))
        iterations[run] = _nonlinear_iterations(results)
    return _report(errors, nonlinear_iterations=iterations)


# ---- coil energy identity (magnet3d_fem_cpu_gpu) ----
_IDENTITY_CELL = 4e-5                                   # m, Kuhn cubes
_IDENTITY_CELLS = (12, 10, 10)
_IDENTITY_BOXES = {   # name: ((low cells), (high cells))
    'coil_outer': ((4, 2, 2), (8, 8, 8)),               # square winding around x: outer minus inner
    'coil_inner': ((4, 4, 4), (8, 6, 6)),
    'core': ((2, 4, 4), (10, 6, 6)),                    # fills the hole, beyond both coil ends
    'block': ((1, 7, 1), (3, 9, 3)),                    # off-axis permeable block: no symmetry
}
_IDENTITY_PERMEABILITY = {'core': 50.0, 'block': 5.0}
_IDENTITY_TURNS, _IDENTITY_CURRENT = 50, 0.2            # -, A
_IDENTITY_TOLERANCE = 1e-9                              # float64 quadrature of one direct solve
_IDENTITY_SWEEP = [_IDENTITY_CURRENT, -0.5 * _IDENTITY_CURRENT]   # A: the linear run's reused sweep (reuse_build)


def _identity_spec(order, backend='cpu', sweep=False):
    """Square coil around x with a permeable core and an off-axis block, every face insulation (the corner anchor);
    sweep: its current I_coil over _IDENTITY_SWEEP on one reused build (the coil follows, the factor is kept)."""
    geometry = [_box(name, *(tuple(index * _IDENTITY_CELL for index in corner) for corner in corners))
                for name, corners in _IDENTITY_BOXES.items()]
    geometry.append(GeometrySpec('winding', 'difference', {'base': 'coil_outer', 'subtract': ['coil_inner']}))
    spec = _fem_spec(
        f'3D coil energy identity on tetrahedra ({order})', tuple(count * _IDENTITY_CELL for count in _IDENTITY_CELLS),
        [FeatureSpec('coil', 'coil', ['winding'], {'axis': 'x', 'turns': _IDENTITY_TURNS,
                                                   'current': 'I_coil' if sweep else _IDENTITY_CURRENT})],
        materials=[MaterialSpec(name, properties={'mu_dc': value}, selection=[name])
                   for name, value in _IDENTITY_PERMEABILITY.items()],
        geometry=geometry, cell=_IDENTITY_CELL, discretization=order, backend=backend)
    if sweep:
        spec.parameters = [ParameterSpec('I_coil', _IDENTITY_CURRENT, 'coil current per turn [A]')]
        spec.study.sweep = SweepSpec('I_coil', list(_IDENTITY_SWEEP), keep_fields=False, reuse_build=True)
    return spec


def _coil_identity(result, current):
    """Relative errors of W = Lambda I / 2 and L = Lambda / I of one coil table result at current I."""
    energy, linkage, inductance = (float(result[name]) for name in ('energy', 'flux_linkage', 'inductance'))
    return {'identity': abs(energy - 0.5 * linkage * current) / energy,
            'inductance': abs(inductance - linkage / current) / abs(inductance)}


def _identity_errors(results):
    """_coil_identity of the coil table result at _IDENTITY_CURRENT."""
    return _coil_identity(results.result(_MAGNETIC, 'coil'), _IDENTITY_CURRENT)


def _reused_sweep_errors(results):
    """The reused coil sweep: per value the identity at the swept current and the reported current itself (a coil
    that did not follow keeps the first value's drive), L equal across the values (one linear operator), one build."""
    sweep = results.summary()['sweep']
    if sweep.get('builds') != 1 or sweep.get('failed'):
        raise AssertionError(f"reused coil sweep: {sweep.get('builds')} builds (expected 1), failed values "
                             f"{sweep.get('failed')}")
    rows = results.sweep_result(_MAGNETIC, 'coil')
    errors = {}
    for index, (row, current) in enumerate(zip(rows, _IDENTITY_SWEEP)):
        for name, error in _coil_identity(row, current).items():
            errors[f'{name}_{index}'] = error
        errors[f'current_{index}'] = abs(float(row['current']) - current) / abs(current)
    inductances = [float(row['inductance']) for row in rows]
    errors['inductance_follow'] = abs(inductances[1] - inductances[0]) / abs(inductances[0])
    return errors


# ---- magnet3d_fem_permeable_sphere (heavy, gmsh) ----
_SPHERE_RADIUS = 1e-4                                   # m
_SPHERE_BOX = 12.0 * _SPHERE_RADIUS                     # m: far-boundary error ~ (1/6)^3
_SPHERE_PERMEABILITY = 1000.0
_SPHERE_FIELD = 1e-3                                    # T, applied B_z
_SPHERE_SIZES = (2.0 * _SPHERE_RADIUS, _SPHERE_RADIUS / 3.0)   # m: maximum element size, on the sphere
_SPHERE_TOLERANCE = 0.03                                # faceted sphere, far boundary, P2


def _sphere_runs():
    """The quadratic sphere run on gmsh tetrahedra; {} without gmsh (the check then passes as skipped)."""
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    centre = 0.5 * _SPHERE_BOX
    mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=_SPHERE_SIZES[0], max_ratio=1.3,
                    mesher='gmsh', refinements=[RefinementSpec('sphere', _SPHERE_SIZES[1])])
    probes = {'probe_centre': centre, 'probe_inner': centre + 0.5 * _SPHERE_RADIUS}
    return {'quadratic': _fem_spec(
        '3D permeable sphere in a uniform field on gmsh tetrahedra', (_SPHERE_BOX,) * 3,
        [FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': 0.0, 'B_z': _SPHERE_FIELD}),
         *(FeatureSpec(name, 'probe', [f'{name}_point'], {'component': 'B_abs'}) for name in probes)],
        materials=[MaterialSpec('air', properties={'mu_dc': 1.0}, selection=['all']),
                   MaterialSpec('sphere_material', properties={'mu_dc': _SPHERE_PERMEABILITY}, selection=['sphere'])],
        geometry=[GeometrySpec('sphere', 'sphere', {'cx': centre, 'cy': centre, 'cz': centre, 'r': _SPHERE_RADIUS}),
                  *(GeometrySpec(f'{name}_point', 'point', {'x': centre, 'y': centre, 'z': z})
                    for name, z in probes.items())],
        mesh=mesh)}


def _check_sphere(results_by_name):
    """B_abs at the centre and at z = a / 2 against B_in = 3 mu_r / (mu_r + 2) B_0; skipped without gmsh."""
    if not results_by_name:
        return {'measured': 0.0, 'expected': 0.0, 'error': 0.0, 'tolerance': _SPHERE_TOLERANCE,
                'details': {'skipped': 'gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)'}}
    expected = 3.0 * _SPHERE_PERMEABILITY / (_SPHERE_PERMEABILITY + 2.0) * _SPHERE_FIELD
    results = results_by_name['quadratic']
    errors = {name: abs(last_value(results, _MAGNETIC, name) - expected) / expected
              for name in ('probe_centre', 'probe_inner')}
    return _report(errors, _SPHERE_TOLERANCE, expected_B_in=expected)


# ---- magnet3d_fem_cpu_gpu ----
def _backend_runs():
    """The uniform-field box and the coil on the cpu (host SuperLU; quadratic, and linear as <case>_linear) and the
    quadratic ones on the gpu (Automatic: cuDSS with nvmath-python, else host SuperLU)."""
    return {'uniform_cpu': _uniform_spec('quadratic'), 'uniform_linear': _uniform_spec('linear'),
            'coil_cpu': _identity_spec('quadratic'), 'coil_linear': _identity_spec('linear', sweep=True),
            'uniform_gpu': _uniform_spec('quadratic', 'gpu'), 'coil_gpu': _identity_spec('quadratic', 'gpu')}


def _check_backends(results_by_name):
    """Exact errors of the cpu runs, and (gpu runs present) max |B_abs,cpu - B_abs,gpu| / max |B_abs|; error = the
    largest one over its tolerance."""
    errors = {run: worst_error(_uniform_errors(results_by_name[run])) for run in ('uniform_cpu', 'uniform_linear')}
    tolerances = {run: _TOLERANCE for run in errors}
    errors['coil_cpu'] = worst_error(_identity_errors(results_by_name['coil_cpu']))
    errors['coil_linear'] = worst_error(_reused_sweep_errors(results_by_name['coil_linear']))
    tolerances.update(coil_cpu=_IDENTITY_TOLERANCE, coil_linear=_IDENTITY_TOLERANCE)
    gpu_runs = [case for case in ('uniform', 'coil') if f'{case}_gpu' in results_by_name]
    for case in gpu_runs:
        magnitudes = [_volume(results_by_name[f'{case}_{backend}'], 'B_abs')[0] for backend in ('cpu', 'gpu')]
        errors[f'{case}_B_abs_cpu_gpu'] = max_relative_error(magnitudes[0], magnitudes[1])
        tolerances[f'{case}_B_abs_cpu_gpu'] = _TOLERANCE
    return scaled_worst_result(errors, tolerances, gpu_runs=gpu_runs)


# ---- magnet3d_fem_bem_exterior ----
# A cube of edge 2 a, mu_dc 1, uniform remanence B_r along z, in open space. By the cubic symmetry its demagnetising
# factor is exactly 1/3 at the centre and in the volume mean, so B = 2/3 B_r at the centre; and int B . H dV = 0 over
# all space makes the energy int B^2 / (2 mu0) = B_r . int_cube B dV / (2 mu0) = B_r^2 (2 a)^3 / (3 mu0). Drawn: one
# eighth, no air at all: the exterior lies on the magnet's own faces, x_lo and y_lo insulation planes, z_lo a symmetry
# plane (all three as images; only z_lo is a model mirror plane, so the energy scalar is that of a quarter cube).
_CUBE_CELL = 1e-4                                       # m, Kuhn cubes
_CUBE_CELLS = 4                                         # a / cell: 384 quadratic tetrahedra
_CUBE_REMANENCE = 1.2                                   # T
_CUBE_PROBE = 1e-2 * _CUBE_CELL                         # m, off the centre (the window corner) along x, y and z
# H varies as 0.24 (z / a)^2 B_r / mu0 about the centre: a P2 gradient there is off by ~0.5 % at a / 4; the energy
# error is quadratic, set by the logarithmic field at the cube's edges (uncalibrated)
_CUBE_TOLERANCE = 2e-2


def _exterior_runs():
    edge = _CUBE_CELLS * _CUBE_CELL
    cube = _fem_spec(
        '3D eighth of a cube magnet in open space (BEM exterior on its faces)', (edge,) * 3,
        [FeatureSpec('walls', 'magnetic_insulation', ['x_lo', 'y_lo']), FeatureSpec('mirror', 'symmetry', ['z_lo']),
         FeatureSpec('open', 'bem_exterior', []),
         FeatureSpec('probe', 'probe', ['probe_point'], {'component': 'B_abs'})],
        materials=[MaterialSpec('magnet', properties={'mu_dc': 1.0, 'remanence_z': _CUBE_REMANENCE},
                                selection=['all'])],
        geometry=[GeometrySpec('probe_point', 'point', dict.fromkeys(_AXES, _CUBE_PROBE))], cell=_CUBE_CELL)
    cube.derived_values = [_energy_value()]
    applied = _uniform_spec('linear')
    applied.title = '3D empty box in a uniform field applied at infinity (BEM exterior)'
    applied.physics[0].features.append(FeatureSpec('open', 'bem_exterior', []))
    return {'cube': cube, 'applied': applied}


def _check_exterior(results_by_name):
    """The cube magnet's centre field and energy against the closed forms, and the applied field in the empty box
    (exact on linear elements); error = the largest error over its tolerance."""
    cube = results_by_name['cube']
    flux_density = 2.0 / 3.0 * _CUBE_REMANENCE
    energy = _CUBE_REMANENCE ** 2 * 2.0 * (_CUBE_CELLS * _CUBE_CELL) ** 3 / (3.0 * MU0)   # drawn eighth + z image
    errors = {'cube_centre': abs(last_value(cube, _MAGNETIC, 'probe') - flux_density) / flux_density,
              'cube_energy': abs(_derived(cube, 'W') - energy) / energy,
              'applied': worst_error(_uniform_errors(results_by_name['applied']))}
    return scaled_worst_result(errors, {'cube_centre': _CUBE_TOLERANCE, 'cube_energy': _CUBE_TOLERANCE,
                                        'applied': _TOLERANCE}, expected_B=flux_density, expected_energy=energy)


FEM_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnet3d_fem_coil_drive',
        label='Magnetostatics 3D on tetrahedra: coil edge drive',
        description=(f'CPU check of coils3d.coil_edge_drive_per_ampere on a Kuhn mesh of {_DRIVE_CELLS[0]} x '
                     f'{_DRIVE_CELLS[1]} x {_DRIVE_CELLS[2]} cubes of {_DRIVE_CELL * 1e3:g} mm: a square winding around '
                     f'z (box difference, {_DRIVE_TURNS} turns). The axial length is the winding extent; the edge '
                     'integrals of T per ampere summed along the node line through the hole centre give turns (the '
                     'Ampere circulation, exact for s = 1 in the hole and the axial clipping), along a line outside '
                     'the winding 0, and s = integral / (turns / h * dz) lies in [0, 1] on the z edges within the '
                     'winding extent, exactly 1 on the closed hole box and 0 on and beyond the outer box (no curl T '
                     f'off the winding). error = the largest error over {_DRIVE_TOLERANCE:g}; tolerance 1.'),
        specs=lambda: {}, check=_check_coil_drive),
    SelfTestCase(
        name='magnet3d_fem_layered_slab',
        label='Magnetostatics 3D on tetrahedra: permeable slab normal and tangential to the field',
        description=('The magnet3d_layered_slab layout (mu_dc 1e5 slab, ideal-iron first layer at Omega_0, symmetry '
                     f'face) in a 5 x 5 x 20 cell box of Kuhn tetrahedra of {_SLAB_CELL * 1e6:g} um (quadratic for '
                     'tangential_x, y, z and normal_z; linear for normal_x). The slab faces and the held layer lie on element faces, so the FEM '
                     'holds the continuous solution exactly: normal B = mu0 Omega_0 / sum of length / mu over the free '
                     'length, tangential H = Omega_0 / (L - layer); phi_m piecewise linear, B, H = 0 and phi_m = '
                     'Omega_0 in the held layer. measured = largest deviation of B, H per component (relative to their '
                     f'maxima) and phi_m (relative to Omega_0) on the sample lattice, tolerance {_TOLERANCE:g}.'),
        specs=_layered_runs, check=_check_layered),
    SelfTestCase(
        name='magnet3d_fem_anisotropic_slab',
        label='Magnetostatics 3D on tetrahedra: anisotropic permeable slab driven along x, y, z',
        description=('The magnet3d_fem_layered_slab layout (box and Kuhn tetrahedra, ideal-iron first layer at '
                     f'Omega_0 = {_HELD_POTENTIAL:g} A, symmetry face) with the slab normal to z of mu_dc_xx '
                     f'{_ANISOTROPIC_PERMEABILITY[0]:g}, mu_dc_yy {_ANISOTROPIC_PERMEABILITY[1]:g}, mu_dc_zz '
                     f'{_ANISOTROPIC_PERMEABILITY[2]:g}, linear elements, driven along x, y (tangential: H = Omega_0 '
                     '/ (L - layer), B = mu0 mu_ii H in the slab) and z (normal: B = mu0 Omega_0 / (air length + slab '
                     'length / mu_zz), H = B / (mu0 mu_zz) in the slab): each run sees one component, exact on the '
                     'aligned elements. measured = largest deviation of B, H per component (relative to their maxima) '
                     f'and phi_m (relative to Omega_0) on the sample lattice, tolerance {_TOLERANCE:g}. Any '
                     'permutation of mu_dc_xx / _yy / _zz (or one read for all) moves B or H in the slab of some run '
                     'by >= 20 % of its maximum.'),
        specs=_anisotropic_runs, check=_check_anisotropic),
    SelfTestCase(
        name='magnet3d_fem_saturating_slab',
        label='Magnetostatics 3D on tetrahedra: saturating slab (J_s curve and B-H table)',
        description=('The magnet3d_saturating_slab layout and iron (J_s curve or its bh_curve table; ideal-iron layer '
                     f'at Omega = {_SATURATING_POTENTIAL:g} A) in a 20 x 5 x 5 cell box of Kuhn tetrahedra, linear '
                     'elements: normal (drive along '
                     'the slab normal x: one B with air length B / mu0 + iron length H(B) = Omega_0, by bisection) and '
                     'tangential (drive along y: H = Omega_0 / (L - layer), iron on its curve). The FEM holds these '
                     'continuous solutions exactly once the per-element secant loop converged (loop tolerance '
                     f'{_SATURATION_SETTINGS["nonlinear_tolerance"]:g}, Anderson). measured = largest deviation of B, '
                     'H, phi_m (as magnet3d_fem_layered_slab) and of mu_eff / (B / (mu0 H)) - 1 in the free iron, '
                     f'tolerance {_TOLERANCE:g}.'),
        specs=_saturating_runs, check=_check_saturating),
    SelfTestCase(
        name='magnet3d_fem_permeable_sphere',
        label='Magnetostatics 3D on tetrahedra: permeable sphere on gmsh tetrahedra',
        description=(f'Heavy, needs gmsh (else skipped and noted): a sphere of radius {_SPHERE_RADIUS * 1e3:g} mm and '
                     f'mu_dc {_SPHERE_PERMEABILITY:g} at the centre of a {_SPHERE_BOX * 1e3:g} mm cube in B_z = '
                     f'{_SPHERE_FIELD:g} T (external field on the window faces), quadratic elements on gmsh tetrahedra '
                     f'({_SPHERE_SIZES[0] * 1e3:g} mm maximum, {_SPHERE_SIZES[1] * 1e3:.3g} mm on the sphere, growth '
                     '1.3): B_abs probes at the centre and at z = a / 2 against B_in = 3 mu_r / (mu_r + 2) B_0. '
                     f'Tolerance {_SPHERE_TOLERANCE:g} (faceted sphere, far boundary ~(1/6)^3).'),
        specs=_sphere_runs, check=_check_sphere),
    SelfTestCase(
        name='magnet3d_fem_bem_exterior',
        label='Magnetostatics 3D on tetrahedra: open space by boundary elements (cube magnet, applied field)',
        description=(f'CPU, no air mesh. Cube magnet (mu_dc 1, remanence {_CUBE_REMANENCE:g} T along z): one eighth on '
                     f'{_CUBE_CELLS} x {_CUBE_CELLS} x {_CUBE_CELLS} Kuhn cubes (quadratic), bem_exterior directly on '
                     'its three outer faces, x_lo and y_lo insulation planes and z_lo a symmetry plane by images: '
                     'B_abs at the centre against 2/3 of the remanence (demagnetising factor 1/3 by symmetry) and the '
                     'energy scalar over all space against B_r^2 V / (3 mu0), both to '
                     f'{_CUBE_TOLERANCE:g} (a coefficient, sign or image error moves them by tens of percent). '
                     'Applied: the empty linear-element box of magnet3d_fem_cpu_gpu with its oblique external_field '
                     f'applied at infinity through bem_exterior on all six faces: exact, {_TOLERANCE:g}. error = the '
                     'largest error over its tolerance; tolerance 1.'),
        specs=_exterior_runs, check=_check_exterior),
    SelfTestCase(
        name='magnet3d_fem_cpu_gpu',
        label='Magnetostatics 3D on tetrahedra: uniform field and coil energy identity, CPU vs GPU',
        description=('Two exact models on solver_defaults.backend cpu (Automatic host SuperLU; quadratic and linear) '
                     'and gpu (quadratic; Automatic sparse_direct: a double cuDSS Cholesky with nvmath-python, else '
                     'SuperLU; the gpu run keeps the state on the device). Uniform: an empty '
                     f'{_FEM_UNIFORM_BOX[0] * 1e3:g} x {_FEM_UNIFORM_BOX[1] * 1e3:g} x {_FEM_UNIFORM_BOX[2] * 1e3:g} mm '
                     f'box of {_FEM_UNIFORM_CELL * 1e6:g} um Kuhn cubes in an oblique external_field {_UNIFORM_FIELD} '
                     'T: phi_m = -B . r / mu0 on the window-face dofs is in the element space, so B, mu0 H (element '
                     'means) and phi_m on the sample lattice and the B_abs probe at the centre are exact '
                     f'({_TOLERANCE:g}, float32 samples). Coil: {_IDENTITY_CELLS[0]} x {_IDENTITY_CELLS[1]} x '
                     f'{_IDENTITY_CELLS[2]} cubes of {_IDENTITY_CELL * 1e6:g} um, a square coil around x '
                     f'({_IDENTITY_TURNS} turns x {_IDENTITY_CURRENT:g} A, edge drive) with a core of mu_dc '
                     f"{_IDENTITY_PERMEABILITY['core']:g} filling its hole and an off-axis block of mu_dc "
                     f"{_IDENTITY_PERMEABILITY['block']:g}, every face insulation (the corner anchor dof, no held "
                     'boundary term): Galerkin orthogonality with exact quadrature makes the energy int B^2 / (2 mu0 '
                     'mu) equal Lambda I / 2 of the linkage int T . B / I, L = Lambda / I '
                     f'({_IDENTITY_TOLERANCE:g}); the linear coil run sweeps its current over {_IDENTITY_SWEEP} A '
                     'on one reused build (reuse_build: the coil follows, the factor is kept), the identity per value '
                     'at the swept current, the reported current and L equal across the values. cpu against gpu: max |B_abs| difference relative to the gpu maximum '
                     f'({_TOLERANCE:g}; without a usable GPU the gpu runs are skipped). error = the largest error over '
                     'its tolerance; tolerance 1.'),
        specs=_backend_runs, check=_check_backends, backends=('cpu', 'gpu')),
)
