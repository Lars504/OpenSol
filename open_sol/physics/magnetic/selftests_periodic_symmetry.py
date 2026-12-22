"""Self-tests of the periodic / sector conditions of the magnetic element-mesh types (periodic.py, the solvers'
add_periodic_condition, MirrorTotals' copy factors). Sector vs full model: the full mesh is built as rotated /
translated copies of the sector mesh (shared nodes merged, copy 0's nodes first, element k m + e = copy k of element e)
with the materials and coil currents copied with the symmetry's sign, so both discretise one problem and agree to the
solver round-off (linear) or the Newton tolerance (saturating): a 4-pole PM machine pole (90 deg antiperiodic) in
magnetostatics (saturating stator, air-gap field, Arkkio torque, coil linkage), magnetic_fields_ac and
magnetic_fields_transient; a half model (180 deg periodic) with a coil crossing the cut; one antiperiodic cell of a
row vs two periodic cells; a magnetostatics_3d quarter of a tetrahedron box. Plus the PeriodicCondition / MirrorTotals
rules and a model-pipeline case (the feature on a current sheet). Scripted cases build on the CPU (specs() empty);
registered by definition_magnetostatics."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec

_MM = 1e-3
_LINEAR_TOLERANCE = 1e-9       # sector vs full of a linear model: two direct solves of one discrete problem
_NEWTON_TOLERANCE = 1e-10      # Newton stop of the saturating machine (both models)
_NEWTON_ITERATIONS = 60
_SATURATING_TOLERANCE = 1e-6   # sector vs full of the saturating machine: each Newton run stops at its own residual

# ---- 4-pole machine, one pole in the quarter [0, side]^2 (rotation centre = the window's lower corner) ----
_Q_SIDE = 40 * _MM
_Q_CELLS = 20                                   # square cells per side (2 mm: the radii below lie on cell edges)
_RADII = (8 * _MM, 12 * _MM, 14 * _MM, 20 * _MM, 28 * _MM)   # rotor, magnet ring, bore, slot bottom, stator yoke
# coil sides: (angles [deg], current sign) per pole; equal signs, as +/- about the pole axis (45 deg) gives no torque
_SLOTS = {'a': (20.0, 35.0, 1.0), 'b': (55.0, 70.0, 1.0)}
_LEAST_TORQUE = 1e-2                            # |torque| / energy (full machine, per m) the machine must exceed
_REMANENCE = 1.1                                # T, radial (out of the rotor) on the pole of the sector
_MAGNET_MU, _ROTOR_MU, _STATOR_MU = 1.05, 1000.0, 2000.0
_STATOR_POLARIZATION = 1.5                      # T: the teeth saturate (magnetostatics)
_TURNS, _CURRENT = 20, 30.0                     # A per turn
_AC_FREQUENCY = 200.0                           # Hz
_AC_ROTOR_MU, _AC_ROTOR_SIGMA, _AC_MAGNET_SIGMA = 100.0, 1e6, 6e5   # S/m
_T_STEP, _T_STEPS, _T_FREQUENCY = 5e-4, 2, 50.0  # s, steps (the second carries the first's eddy history), Hz

# ---- half model (180 deg about the y_lo midpoint), translation cell ----
_HALF_SIZE, _HALF_CELLS = (40 * _MM, 20 * _MM), (16, 8)     # 2.5 mm cells: every block edge on a cell edge
_HALF_COIL = (17.5 * _MM, 22.5 * _MM, 5 * _MM)     # x range symmetric about the centre, height: crosses the cut
_HALF_TURNS, _HALF_CURRENT = 10, 40.0
_CELL_SIZE, _CELL_CELLS = (20 * _MM, 10 * _MM), (16, 8)

# ---- 3D quarter of a Kuhn box about z ----
_BOX_SIDE, _BOX_HEIGHT, _BOX_CELLS = 16 * _MM, 8 * _MM, (4, 2)   # 4 mm cubes: the blocks below are whole cubes
_BOX_REMANENCE = (0.3, -0.2, 0.9)                 # T in the magnet block
_BOX_IRON_MU = 300.0

# ---- model pipeline: periodic cells of the planar current sheet ----
_PIPELINE_CELLS = 3


# ---- meshes: a structured sector and its merged copies ----
def _grid(x0, y0, x1, y1, nx, ny):
    """(points, triangles) of nx x ny rectangles on [x0, x1] x [y0, y1], two triangles each."""
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    points = np.column_stack([np.repeat(xs, ny + 1), np.tile(ys, nx + 1)])
    i, j = (index.ravel() for index in np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'))
    a, b = i * (ny + 1) + j, (i + 1) * (ny + 1) + j
    return points, np.concatenate([np.column_stack([a, b, b + 1]), np.column_stack([a, b + 1, a + 1])])


def _merged(points, cells, maps, step):
    """(points, cells) of the copies maps[k] (SymmetryMap, None = identity) of a mesh, nodes merged on the lattice of
    `step` [m]; copy 0 keeps its node numbers, cell k * m + e is copy k of cell e."""
    stacked = np.concatenate([points if symmetry is None else symmetry.points(points) for symmetry in maps])
    keys = np.rint(stacked / step).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first, kind='stable')
    rank = np.empty(order.size, dtype=np.int64)
    rank[order] = np.arange(order.size)
    node = rank[np.asarray(inverse).reshape(-1)]
    count = len(points)
    return stacked[first[order]], np.concatenate([node[index * count + cells] for index in range(len(maps))])


def _triangle_mesh(points, triangles):
    from ...fem.mesh import build_triangle_mesh
    low, high = points.min(axis=0), points.max(axis=0)
    return build_triangle_mesh(points, triangles, window=tuple(float(value) for value in (*low, *high)))


def _rotations(angle, copies, centre):
    from ...fem.periodic_constraints import SymmetryMap
    symmetry = SymmetryMap('rotation', angle=math.radians(angle), centre=centre)
    return [None] + [symmetry.power(index) for index in range(1, copies)]


def _copy_mask(mask, index, copies):
    parts = [np.zeros_like(mask)] * copies
    parts[index] = mask
    return np.concatenate(parts)


def _tiled(properties, maps, signs):
    """Full-model material arrays: every array repeated per copy; the remanence vectors turned by the copy's map and
    times its sign (float32 in and out: quarter / half turns and signs are exact)."""
    tiled = {name: np.concatenate([values] * len(maps)) for name, values in properties.items()
             if not name.startswith('remanence_')}
    names = [name for name in ('remanence_x', 'remanence_y', 'remanence_z') if name in properties]
    if names:
        vectors = np.stack([properties[name] for name in names], axis=1).astype(np.float64)
        turned = np.concatenate([sign * (vectors if symmetry is None else symmetry.vectors(vectors))
                                 for symmetry, sign in zip(maps, signs)]).astype(np.float32)
        tiled.update({name: turned[:, axis] for axis, name in enumerate(names)})
    return tiled


def _assign(domain, properties):
    materials = domain.materials
    materials.add_properties(dict.fromkeys(properties, 0.0))
    for name, values in properties.items():
        materials.assign(name, None, values)


# ---- physics builders: (mesh, material arrays, coils [(name, mask, turns, signed current)], condition or None) ----
def _static(mesh, properties, coils, condition):
    from ...fem.domain import TriangleDomain
    from .solver_fem import MagneticFEMPhysics
    domain = TriangleDomain(mesh, backend='cpu')
    physics = MagneticFEMPhysics(domain, discretization='quadratic', nonlinear_tolerance=_NEWTON_TOLERANCE,
                                 nonlinear_max_iterations=_NEWTON_ITERATIONS)
    _assign(domain, properties)
    if condition is not None:
        physics.add_periodic_condition(condition)
    for name, mask, turns, current in coils:
        physics.add_coil(name, mask, turns, current)
    physics.finalize()
    physics.step()
    return physics


def _ac(mesh, properties, coils, condition):
    from ...fem.domain import TriangleDomain
    from .solver_ac_fem import MagneticACFEMPhysics
    domain = TriangleDomain(mesh, backend='cpu')
    physics = MagneticACFEMPhysics(domain, _AC_FREQUENCY, discretization='quadratic')
    _assign(domain, properties)
    if condition is not None:
        physics.add_periodic_condition(condition)
    for name, mask, turns, current in coils:
        physics.add_coil(name, mask, current=current, turns=turns)
    physics.finalize()
    physics.step()
    return physics


def _transient(mesh, properties, coils, condition):
    from ...fem.domain import TriangleDomain
    from .solver_transient_fem import MagneticTransientFEMPhysics
    domain = TriangleDomain(mesh, backend='cpu')
    physics = MagneticTransientFEMPhysics(domain, _T_STEP)
    _assign(domain, properties)
    if condition is not None:
        physics.add_periodic_condition(condition)
    for name, mask, turns, current in coils:
        physics.add_coil(name, mask, turns=turns, direction='+z' if current > 0.0 else '-z', current=abs(current),
                         waveform='sine', frequency=_T_FREQUENCY)
    physics.finalize()
    for step in range(_T_STEPS):
        physics.step(step * _T_STEP, _T_STEP)
    return physics


# ---- comparisons ----
def _error(values, expected) -> float:
    values, expected = np.asarray(values), np.asarray(expected)
    scale = float(np.abs(expected).max())
    return float(np.abs(values - expected).max() / scale) if scale > 0.0 else math.inf


def _local_error(sector_values, sector_dofs, full_values, full_dofs, signs) -> float:
    """Element-local dof values (A, or its phasor) of every full copy k against sign_k x the sector's."""
    sector = sector_values[sector_dofs]
    full = full_values[full_dofs].reshape(len(signs), *sector.shape)
    return _error(full, np.stack([sign * sector for sign in signs]))


def _flux_error(sector_flux, full_flux, maps, signs, elements=None) -> float:
    """Per-element (n, d) flux densities of every full copy k against sign_k x the sector's turned by the copy map."""
    expected = np.stack([sign * (sector_flux if symmetry is None else symmetry.vectors(sector_flux))
                         for symmetry, sign in zip(maps, signs)])
    full = full_flux.reshape(expected.shape)
    if elements is not None:
        expected, full = expected[:, elements], full[:, elements]
    return _error(full, expected)


def _gap_torque(mesh, flux, inner, outer) -> float:
    """Arkkio torque [N m per m] of the window elements whose centroid lies in the ring (inner, outer): int r B_r
    B_theta dA / (mu0 (outer - inner))."""
    centroids = mesh.centroids()
    radius = np.hypot(centroids[:, 0], centroids[:, 1])
    gap = (radius > inner) & (radius < outer)
    cosine, sine = centroids[gap, 0] / radius[gap], centroids[gap, 1] / radius[gap]
    radial = flux[gap, 0] * cosine + flux[gap, 1] * sine
    tangential = -flux[gap, 0] * sine + flux[gap, 1] * cosine
    return float(np.sum(mesh.areas()[gap] * radius[gap] * radial * tangential) / (MU0 * (outer - inner)))


def _raises(checks, name, function, fragment):
    """Pass when function() raises ValueError whose message holds `fragment` (the intended refusal)."""
    try:
        function()
    except ValueError as exc:
        checks.add(name, fragment in str(exc), str(exc))
        return
    checks.add(name, False, 'nothing raised')


def _overridable(checks, name, build, fragment):
    """_raises of build(ModelCheck()) as '<name>_refused', and that build(check) with an overriding check passes with
    one report holding `fragment`; returns what the overridden build returns."""
    from ...core.model_check import ModelCheck
    _raises(checks, f'{name}_refused', lambda: build(ModelCheck()), fragment)
    reports = []
    built = build(ModelCheck('warning', reports.append))
    checks.add(f'{name}_overridden', len(reports) == 1 and fragment in reports[0], reports)
    return built


# ---- the 4-pole machine ----
def _machine(centroids, variant):
    """(float32 material arrays, {coil: (mask, sign)}) of one pole in the quarter: rotor iron, a radially magnetised
    magnet ring (static / transient; a conducting ring in AC), the air gap, a stator with two slots (coil sides a / b
    off the cuts) and air beyond; variant 'static' (saturating stator), 'ac' (conducting rotor and ring) or
    'transient' (conducting rotor)."""
    radius = np.hypot(centroids[:, 0], centroids[:, 1])
    angle = np.degrees(np.arctan2(centroids[:, 1], centroids[:, 0]))
    rotor_r, magnet_r, bore_r, slot_r, yoke_r = _RADII
    rotor = radius < rotor_r
    magnet = (radius >= rotor_r) & (radius < magnet_r)
    stator = (radius >= bore_r) & (radius < yoke_r)
    coils = {name: (stator & (radius < slot_r) & (angle > low) & (angle < high), sign)
             for name, (low, high, sign) in _SLOTS.items()}
    iron = stator & ~np.logical_or.reduce([mask for mask, _ in coils.values()])
    mu = np.ones(radius.size)
    mu[rotor] = _ROTOR_MU if variant == 'static' else _AC_ROTOR_MU
    mu[magnet] = _MAGNET_MU
    mu[iron] = _STATOR_MU
    properties = {'mu_dc_xx': mu, 'mu_dc_yy': mu}
    if variant in ('static', 'transient'):
        properties['remanence_x'] = np.where(magnet, _REMANENCE * np.cos(np.radians(angle)), 0.0)
        properties['remanence_y'] = np.where(magnet, _REMANENCE * np.sin(np.radians(angle)), 0.0)
    if variant == 'static':
        properties['saturation_polarization'] = np.where(iron, _STATOR_POLARIZATION, 0.0)
    if variant in ('ac', 'transient'):
        sigma = np.where(rotor, _AC_ROTOR_SIGMA, 0.0) + np.where(magnet & (variant == 'ac'), _AC_MAGNET_SIGMA, 0.0)
        properties['sigma_dc_xx'] = properties['sigma_dc_yy'] = sigma
    return {name: np.asarray(values, dtype=np.float32) for name, values in properties.items()}, coils


def _quarter_models(variant, build):
    """(sector physics, full physics, sector mesh, full mesh, maps, signs, coil names) of the machine pole: 90 deg
    antiperiodic about the window's lower corner vs four copies with alternating signs."""
    from .periodic import periodic_condition
    points, triangles = _grid(0.0, 0.0, _Q_SIDE, _Q_SIDE, _Q_CELLS, _Q_CELLS)
    sector_mesh = _triangle_mesh(points, triangles)
    maps = _rotations(90.0, 4, (0.0, 0.0))
    signs = [(-1.0) ** index for index in range(4)]
    full_mesh = _triangle_mesh(*_merged(points, triangles, maps, _Q_SIDE / _Q_CELLS))
    properties, coils = _machine(sector_mesh.centroids(), variant)
    condition = periodic_condition('pole', ['x_lo'], {'source_face': 'y_lo', 'periodicity': 'antiperiodic',
                                                      'transform': 'rotation', 'sector_angle': 90.0},
                                   sector_mesh.window)
    sector = build(sector_mesh, properties,
                   [(name, mask, _TURNS, sign * _CURRENT) for name, (mask, sign) in coils.items()], condition)
    full_coils = [(f'{name}{index}', _copy_mask(mask, index, 4), _TURNS, sign * signs[index] * _CURRENT)
                  for index in range(4) for name, (mask, sign) in coils.items()]
    full = build(full_mesh, _tiled(properties, maps, signs), full_coils, None)
    return sector, full, sector_mesh, full_mesh, maps, signs, tuple(coils)


def _copy_factors(checks, sector, factor):
    checks.add('sector_factor', sector.window_mirror_factor == factor, sector.window_mirror_factor)
    checks.add('coil_factors', all(coil.mirror_factor == 1.0 for coil in sector.coils),
               [coil.mirror_factor for coil in sector.coils])


def _check_static_quarter(_):
    """Saturating magnetostatics: B per element (rotated, sign per pole), element A, the air-gap B, energy, Arkkio
    torque, coil linkage per copy; refusals on the sector: a coil on the antiperiodic cut, an external field, a mesh
    whose cut faces are sampled differently."""
    from ...fem.domain import TriangleDomain
    from .periodic import periodic_condition
    from .solver_fem import MagneticFEMPhysics
    sector, full, sector_mesh, full_mesh, maps, signs, coils = _quarter_models('static', _static)
    checks = SubChecks()
    _copy_factors(checks, sector, 4.0)
    tolerance = _SATURATING_TOLERANCE
    sector_flux = sector.system.element_means()['B']
    full_flux = full.system.element_means()['B']
    checks.add_error('B_elements', _flux_error(sector_flux, full_flux, maps, signs), tolerance)
    radius = np.hypot(*sector_mesh.centroids().T)
    gap = np.flatnonzero((radius > _RADII[1]) & (radius < _RADII[2]))
    checks.add_error('B_air_gap', _flux_error(sector_flux, full_flux, maps, signs, gap), tolerance)
    checks.add_error('A_element_dofs', _local_error(sector.system.values, sector.system.full.element_dofs,
                                                    full.system.values, full.system.full.element_dofs, signs),
                     tolerance)
    checks.add_relative('energy', sector.field_energy(), full.field_energy(), tolerance)
    torque = sector.window_mirror_factor * _gap_torque(sector_mesh, sector_flux, _RADII[1], _RADII[2])
    checks.add_relative('torque', torque, _gap_torque(full_mesh, full_flux, _RADII[1], _RADII[2]), tolerance)
    checks.add('torque_nonzero', abs(torque) > _LEAST_TORQUE * full.field_energy(), torque)
    linkages = {}
    for name in coils:
        linkage = sector.coil_results(next(coil for coil in sector.coils if coil.name == name))['flux_linkage']
        copies = [signs[index] * full.coil_results(next(coil for coil in full.coils if coil.name == f'{name}{index}'))
                  ['flux_linkage'] for index in range(4)]
        checks.add_error(f'linkage_{name}', _error(copies, [linkage] * 4), tolerance)
        linkages[name] = linkage
    checks.add('newton_converged', not sector.runtime_warnings and not full.runtime_warnings,
               [*sector.runtime_warnings, *full.runtime_warnings])
    condition = periodic_condition('pole', ['x_lo'], {'source_face': 'y_lo', 'periodicity': 'antiperiodic',
                                                      'transform': 'rotation', 'sector_angle': 90.0},
                                   sector_mesh.window)

    def fresh(mesh=sector_mesh):
        physics = MagneticFEMPhysics(TriangleDomain(mesh, backend='cpu'))
        physics.add_periodic_condition(condition)
        return physics

    on_cut = (sector_mesh.centroids()[:, 1] < _Q_SIDE / _Q_CELLS) & (sector_mesh.centroids()[:, 0] > _RADII[4])
    _raises(checks, 'coil_on_antiperiodic_cut_refused', lambda: fresh().add_coil('cut', on_cut, 1, 1.0),
            'antiperiodic cut')
    _raises(checks, 'external_field_refused', lambda: fresh().set_external_field(0.1, 0.0), 'external field')
    uneven = _triangle_mesh(*_grid(0.0, 0.0, _Q_SIDE, _Q_SIDE, _Q_CELLS, _Q_CELLS - 2))
    _raises(checks, 'nonconforming_cut_refused', lambda: fresh(uneven), 'no destination point')
    return checks.result(energy=full.field_energy(), torque=torque, linkages=linkages,
                         newton_iterations=[sector.system.total_iterations, full.system.total_iterations])


def _check_ac_quarter(_):
    """magnetic_fields_ac (conducting rotor and magnet ring, stranded slot coils): element A phasors, energy, eddy
    loss, coil voltage / current per copy (sign per pole), inductance, resistance and power equal."""
    sector, full, _, _, _, signs, coils = _quarter_models('ac', _ac)
    checks = SubChecks()
    _copy_factors(checks, sector, 4.0)
    checks.add_error('A_element_dofs', _local_error(sector.values, sector.system.full.element_dofs, full.values,
                                                    full.system.full.element_dofs, signs), _LINEAR_TOLERANCE)
    sector_scalars, full_scalars = sector.scalars(), full.scalars()
    for key in ('energy', 'eddy_loss'):
        checks.add_relative(key, sector_scalars[key], full_scalars[key], _LINEAR_TOLERANCE)
    checks.add('eddy_loss_positive', sector_scalars['eddy_loss'] > 0.0, sector_scalars['eddy_loss'])
    for name in coils:
        expected = complex(sector_scalars[f'{name}_voltage_re'], sector_scalars[f'{name}_voltage_im'])
        voltages = [signs[index] * complex(full_scalars[f'{name}{index}_voltage_re'],
                                           full_scalars[f'{name}{index}_voltage_im']) for index in range(4)]
        checks.add_error(f'voltage_{name}', _error(voltages, [expected] * 4), _LINEAR_TOLERANCE)
        impedance = math.hypot(sector_scalars[f'{name}_resistance'], 2.0 * math.pi * _AC_FREQUENCY
                               * sector_scalars[f'{name}_inductance'])
        for key in ('resistance', 'inductance'):
            scale = impedance if key == 'resistance' else impedance / (2.0 * math.pi * _AC_FREQUENCY)
            worst = max(abs(full_scalars[f'{name}{index}_{key}'] - sector_scalars[f'{name}_{key}'])
                        for index in range(4)) / scale
            checks.add_error(f'{key}_{name}', worst, _LINEAR_TOLERANCE)
        worst = max(abs(full_scalars[f'{name}{index}_power'] - sector_scalars[f'{name}_power']) for index in range(4))
        checks.add_error(f'power_{name}', worst / (0.5 * abs(expected) * _CURRENT), _LINEAR_TOLERANCE)   # / |V I| / 2
    return checks.result(energy=full_scalars['energy'], eddy_loss=full_scalars['eddy_loss'])


def _check_transient_quarter(_):
    """magnetic_fields_transient (magnets, conducting rotor, sine slot coils), _T_STEPS backward-Euler steps: nodal A
    per element, magnetic / eddy / input energy, the coil flux linkages (each copy in its own winding sense)."""
    sector, full, _, _, _, signs, coils = _quarter_models('transient', _transient)
    checks = SubChecks()
    _copy_factors(checks, sector, 4.0)
    checks.add_error('A_element_dofs', _local_error(sector.values, sector.dofs.element_dofs, full.values,
                                                    full.dofs.element_dofs, signs), _LINEAR_TOLERANCE)
    sector_scalars, full_scalars = sector.scalars(), full.scalars()
    for key in ('magnetic_energy', 'eddy_energy', 'input_energy'):
        checks.add_relative(key, sector_scalars[key], full_scalars[key], _LINEAR_TOLERANCE)
    checks.add('eddy_energy_positive', sector_scalars['eddy_energy'] > 0.0, sector_scalars['eddy_energy'])
    for name in coils:
        key = f'{name}_flux_linkage'
        checks.add_error(f'linkage_{name}', _error([full_scalars[f'{name}{index}_flux_linkage'] for index in range(4)],
                                                   [sector_scalars[key]] * 4), _LINEAR_TOLERANCE)
    return checks.result(magnetic_energy=full_scalars['magnetic_energy'], eddy_energy=full_scalars['eddy_energy'])


def _check_half_turn(_):
    """180 deg periodic about the y_lo midpoint (y_lo onto itself) with a coil crossing the cut (its copy joins it:
    factor 2) vs the full model (both halves, the coil drawn whole with twice the turns): B per element, element A,
    energy, coil linkage."""
    from .periodic import periodic_condition
    width, height = _HALF_SIZE
    points, triangles = _grid(0.0, 0.0, width, height, *_HALF_CELLS)
    sector_mesh = _triangle_mesh(points, triangles)
    maps = _rotations(180.0, 2, (0.5 * width, 0.0))
    signs = [1.0, 1.0]
    full_mesh = _triangle_mesh(*_merged(points, triangles, maps, width / _HALF_CELLS[0]))
    x, y = sector_mesh.centroids().T
    iron = (x > 5 * _MM) & (x < 15 * _MM) & (y > 5 * _MM) & (y < 12.5 * _MM)
    magnet = (x > 25 * _MM) & (x < 32.5 * _MM) & (y > 2.5 * _MM) & (y < 7.5 * _MM)
    coil = (x > _HALF_COIL[0]) & (x < _HALF_COIL[1]) & (y < _HALF_COIL[2])
    mu = np.where(iron, 500.0, np.where(magnet, _MAGNET_MU, 1.0))
    properties = {name: np.asarray(values, dtype=np.float32) for name, values in (
        ('mu_dc_xx', mu), ('mu_dc_yy', mu), ('remanence_x', np.where(magnet, 0.3, 0.0)),
        ('remanence_y', np.where(magnet, 0.8, 0.0)))}
    condition = periodic_condition('half', ['y_lo'], {'source_face': 'y_lo', 'periodicity': 'periodic',
                                                      'transform': 'rotation', 'sector_angle': 180.0,
                                                      'centre_x': 0.5 * width, 'centre_y': 0.0}, sector_mesh.window)
    sector = _static(sector_mesh, properties, [('coil', coil, _HALF_TURNS, _HALF_CURRENT)], condition)
    full = _static(full_mesh, _tiled(properties, maps, signs), [('coil', np.concatenate([coil, coil]),
                                                                 2 * _HALF_TURNS, _HALF_CURRENT)], None)
    checks = SubChecks()
    checks.add('sector_factor', sector.window_mirror_factor == 2.0, sector.window_mirror_factor)
    checks.add('coil_factor', sector.coils[0].mirror_factor == 2.0, sector.coils[0].mirror_factor)
    checks.add_error('B_elements', _flux_error(sector.system.element_means()['B'], full.system.element_means()['B'],
                                               maps, signs), _LINEAR_TOLERANCE)
    checks.add_error('A_element_dofs', _local_error(sector.system.values, sector.system.full.element_dofs,
                                                    full.system.values, full.system.full.element_dofs, signs),
                     _LINEAR_TOLERANCE)
    checks.add_relative('energy', sector.field_energy(), full.field_energy(), _LINEAR_TOLERANCE)
    linkage = sector.coil_results(sector.coils[0])['flux_linkage']
    checks.add_relative('linkage', linkage, full.coil_results(full.coils[0])['flux_linkage'], _LINEAR_TOLERANCE)
    return checks.result(energy=full.field_energy(), linkage=linkage)


def _check_translation(_):
    """One antiperiodic cell (x_lo onto x_hi, cells 2) vs two periodic cells (cells 1), the second with the magnet
    and coil currents reversed: B, element A, energy, coil linkages per copy."""
    from ...fem.periodic_constraints import SymmetryMap
    from .periodic import periodic_condition
    width, height = _CELL_SIZE
    points, triangles = _grid(0.0, 0.0, width, height, *_CELL_CELLS)
    sector_mesh = _triangle_mesh(points, triangles)
    maps = [None, SymmetryMap('translation', shift=(width, 0.0))]
    signs = [1.0, -1.0]
    full_mesh = _triangle_mesh(*_merged(points, triangles, maps, width / _CELL_CELLS[0]))
    x, y = sector_mesh.centroids().T
    yoke = y < 2.5 * _MM
    magnet = (x > 5 * _MM) & (x < 15 * _MM) & (y > 2.5 * _MM) & (y < 5 * _MM)
    winding = (y > 6.25 * _MM) & (y < 8.75 * _MM)
    coils = {'go': ((x > 1.25 * _MM) & (x < 5 * _MM) & winding, 1.0),
             'back': ((x > 15 * _MM) & (x < 18.75 * _MM) & winding, -1.0)}
    mu = np.where(yoke, 1000.0, np.where(magnet, _MAGNET_MU, 1.0))
    properties = {name: np.asarray(values, dtype=np.float32) for name, values in (
        ('mu_dc_xx', mu), ('mu_dc_yy', mu), ('remanence_x', np.zeros(x.size)),
        ('remanence_y', np.where(magnet, 1.0, 0.0)))}

    def condition(window, periodicity, cells):
        return periodic_condition('row', ['x_hi'], {'source_face': 'x_lo', 'periodicity': periodicity,
                                                    'transform': 'translation', 'cells': cells}, window)

    sector = _static(sector_mesh, properties,
                     [(name, mask, _TURNS, sign * _CURRENT) for name, (mask, sign) in coils.items()],
                     condition(sector_mesh.window, 'antiperiodic', 2))
    full = _static(full_mesh, _tiled(properties, maps, signs),
                   [(f'{name}{index}', _copy_mask(mask, index, 2), _TURNS, sign * signs[index] * _CURRENT)
                    for index in range(2) for name, (mask, sign) in coils.items()],
                   condition(full_mesh.window, 'periodic', 1))
    checks = SubChecks()
    _copy_factors(checks, sector, 2.0)
    checks.add('full_factor', full.window_mirror_factor == 1.0, full.window_mirror_factor)
    checks.add_error('B_elements', _flux_error(sector.system.element_means()['B'], full.system.element_means()['B'],
                                               maps, signs), _LINEAR_TOLERANCE)
    checks.add_error('A_element_dofs', _local_error(sector.system.values, sector.system.full.element_dofs,
                                                    full.system.values, full.system.full.element_dofs, signs),
                     _LINEAR_TOLERANCE)
    checks.add_relative('energy', sector.field_energy(), full.field_energy(), _LINEAR_TOLERANCE)
    for name in coils:
        linkage = sector.coil_results(next(coil for coil in sector.coils if coil.name == name))['flux_linkage']
        copies = [signs[index] * full.coil_results(next(coil for coil in full.coils if coil.name == f'{name}{index}'))
                  ['flux_linkage'] for index in range(2)]
        checks.add_error(f'linkage_{name}', _error(copies, [linkage] * 2), _LINEAR_TOLERANCE)
    return checks.result(energy=full.field_energy())


def _check_quarter_3d(_):
    """magnetostatics_3d (P2 phi_m) on a Kuhn box quarter [0, L]^2 x [0, H], 90 deg antiperiodic about z through the
    origin (no anchor: the ties fix the constant), a magnet block (oblique remanence) and an iron block, natural outer
    faces, vs four rotated copies with alternating signs: B per element, energy."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    from ...fem.periodic_constraints import SymmetryMap
    from .periodic import periodic_condition
    from .solver_fem3d import MagneticFEMPhysics3D
    side_edges = np.linspace(0.0, _BOX_SIDE, _BOX_CELLS[0] + 1)
    sector_mesh = structured_box_mesh(side_edges, side_edges, np.linspace(0.0, _BOX_HEIGHT, _BOX_CELLS[1] + 1))
    symmetry = SymmetryMap('rotation', angle=0.5 * math.pi, centre=(0.0, 0.0, 0.0), axis=2)
    maps = [None] + [symmetry.power(index) for index in range(1, 4)]
    signs = [(-1.0) ** index for index in range(4)]
    points, tets = _merged(sector_mesh.points, sector_mesh.tets.astype(np.int64), maps, _BOX_SIDE / _BOX_CELLS[0])
    full_mesh = build_tetrahedron_mesh(points, tets, window=(-_BOX_SIDE, -_BOX_SIDE, 0.0, _BOX_SIDE, _BOX_SIDE,
                                                            _BOX_HEIGHT))
    x, y, z = sector_mesh.centroids().T
    magnet = (x > 4 * _MM) & (x < 8 * _MM) & (y > 4 * _MM) & (y < 8 * _MM) & (z < 4 * _MM)
    iron = (x > 8 * _MM) & (y > 8 * _MM) & (y < 12 * _MM)
    mu = np.where(iron, _BOX_IRON_MU, 1.0)
    properties = {name: np.asarray(values, dtype=np.float32) for name, values in (
        ('mu_dc_xx', mu), ('mu_dc_yy', mu), ('mu_dc_zz', mu),
        *((f'remanence_{axis}', np.where(magnet, value, 0.0)) for axis, value in zip('xyz', _BOX_REMANENCE)))}
    condition = periodic_condition('pole', ['x_lo'], {'source_face': 'y_lo', 'periodicity': 'antiperiodic',
                                                      'transform': 'rotation', 'sector_angle': 90.0, 'axis': 'z'},
                                   sector_mesh.window)

    def solve(mesh, arrays, periodic):
        domain = TetrahedronDomain(mesh, backend='cpu')
        physics = MagneticFEMPhysics3D(domain, order=2)
        _assign(domain, arrays)
        if periodic is not None:
            physics.add_periodic_condition(periodic)
        physics.finalize()
        physics.step()
        return physics

    sector = solve(sector_mesh, properties, condition)
    full = solve(full_mesh, _tiled(properties, maps, signs), None)

    def flux(physics):
        return np.stack([physics._values[f'B_{axis}'] for axis in 'xyz'], axis=1)

    checks = SubChecks()
    checks.add('sector_factor', sector.window_mirror_factor == 4.0, sector.window_mirror_factor)
    checks.add_error('B_elements', _flux_error(flux(sector), flux(full), maps, signs), _LINEAR_TOLERANCE)
    checks.add_relative('energy', sector.field_energy(), full.field_energy(), _LINEAR_TOLERANCE)
    return checks.result(energy=full.field_energy(), elements=[sector_mesh.n_elements, full_mesh.n_elements])


def _cut_contacts(checks, translation):
    """Contact of drawn shapes with a cut (model.definition_periodic) on the unit window, x_lo tied to x_hi, and the
    build's own check of impedance conductors (nedelec_common3d) on a unit Kuhn box of 2 x 2 x 2 cells; no solve."""
    from types import SimpleNamespace
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import structured_box_mesh
    from ...model.definition_periodic import image_mismatch, object_contact
    from ...model.geometry import ResolvedShape
    from .periodic import periodic_condition
    from .solver_ac_fem3d import MagneticACFEMPhysics3D
    plane, cube = (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)

    def box(x0, x1, y0=0.2, y1=0.4):
        return 'box', {'x0': x0, 'x1': x1, 'y0': y0, 'y1': y1, 'z0': 0.2, 'z1': 0.4}

    def polygon(*points):
        return 'polygon', {'points': list(points)}

    drawn = {'left': box(0.0, 0.3), 'right': box(0.8, 1.0), 'shifted': box(0.8, 1.0, 0.3, 0.5), 'bar': box(0.0, 1.0),
             'inside': box(0.1, 0.9), 'notch': box(0.0, 0.1),
             'cylinder': ('cylinder_z', {'cx': 0.25, 'cy': 0.5, 'r': 0.25, 'z0': 0.2, 'z1': 0.4}),
             'sphere': ('sphere', {'cx': 0.1, 'cy': 0.5, 'cz': 0.5, 'r': 0.25}),
             'open_prism': ('rectangle', {'x0': 0.2, 'x1': 0.4, 'y0': 0.2, 'y1': 0.4, 'z0': None, 'z1': None}),
             'cut_away': ('difference', {'base': 'left', 'subtract': ['notch']}),
             'imported': ('cad_solid', dict(box(0.0, 0.3)[1])),
             'disc': ('circle', {'cx': 0.25, 'cy': 0.5, 'r': 0.25}),
             'diamond': polygon((0.0, 0.5), (0.3, 0.2), (0.6, 0.5), (0.3, 0.8)),
             'blunt_diamond': polygon((0.0, 0.5), (0.3, 0.2), (0.6, 0.5), (0.3, 0.8), (0.0, 0.5005))}
    shapes = {name: ResolvedShape(name, kind, values) for name, (kind, values) in drawn.items()}
    for name, face, window, expected in (
            ('left', 'x_lo', cube, True), ('left', 'x_hi', cube, False), ('inside', 'x_lo', cube, False),
            ('cylinder', 'x_lo', cube, False), ('sphere', 'x_lo', cube, True), ('open_prism', 'z_lo', cube, True),
            ('cut_away', 'x_lo', cube, None), ('imported', 'x_lo', cube, None), ('disc', 'x_lo', plane, False),
            ('diamond', 'x_lo', plane, False), ('blunt_diamond', 'x_lo', plane, True)):
        found = object_contact(name, shapes, face, window)
        checks.add(f'contact_{name}_{face}', found is expected, found)
    condition = periodic_condition('t', ['x_hi'], translation, cube)
    for names, expected in ((('bar',), False), (('left', 'right'), False), (('inside', 'cylinder'), False),
                            (('left',), True), (('right',), True), (('left', 'shifted'), True), (('imported',), None)):
        found = image_mismatch(SimpleNamespace(shapes=shapes), names, condition, cube)
        checks.add(f"image_{'_'.join(names)}", found is expected, found)

    edges = np.linspace(0.0, 1.0, 3)
    mesh = structured_box_mesh(edges, edges, edges)
    x, y, z = mesh.centroids().T
    bar = (y < 0.5) & (z < 0.5)
    physics = MagneticACFEMPhysics3D(TetrahedronDomain(mesh, backend='cpu'), 50.0, discretization='linear')
    physics.add_periodic_condition(condition)
    physics._check_excluded_periodic(bar)   # raises when it takes the bar for one-sided
    physics.add_impedance_boundary('wall', conductor_mask=bar & (x < 0.5))
    _raises(checks, 'one_sided_impedance_refused', physics._surface_parts, 'one side only')


def _check_rules(_):
    """PeriodicCondition of feature values (copies, sign, map) and its refusals; MirrorTotals copy factors (window and
    coils) and refusals (coil on an antiperiodic cut, closed winding on a cut, conditions after coils, mirror planes
    after conditions, a rotation beside a mirror plane or another condition, a shared face); _cut_contacts."""
    from .mirror_totals import MirrorTotals
    from .periodic import periodic_condition
    square, wide = (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 2.0, 1.0)

    class _RulesStub(MirrorTotals):
        """A MirrorTotals user without fields: the copy factors and refusals alone."""
        type_label = 'periodic rules'
        name = 'stub'

        def __init__(self, mirror_faces=None):
            self.coils = []
            if mirror_faces:
                self.set_mirror_faces(mirror_faces)

    def values(**changes):
        return {'source_face': 'y_lo', 'periodicity': 'antiperiodic', 'transform': 'rotation', 'sector_angle': 90.0,
                'cells': 1, **changes}

    def translation(cells=3, periodicity='periodic'):
        return {'source_face': 'x_lo', 'periodicity': periodicity, 'transform': 'translation', 'cells': cells}

    checks = SubChecks()
    quarter = periodic_condition('q', ['x_lo'], values(), square)
    checks.add('quarter', (quarter.copies, quarter.sign, quarter.faces) == (4, -1.0, ('y_lo', 'x_lo')),
               [quarter.copies, quarter.sign, list(quarter.faces)])
    half = periodic_condition('h', ['y_lo'], values(periodicity='periodic', sector_angle=180.0, centre_x=1.0,
                                                    centre_y=0.0), wide)
    checks.add('half_turn', (half.copies, half.sign, half.faces) == (2, 1.0, ('y_lo',)), [half.copies, half.sign])
    rows = periodic_condition('t', ['x_hi'], translation(), square)
    checks.add('translation', rows.copies == 3 and rows.symmetry.shift == (1.0, 0.0), [rows.copies,
                                                                                       list(rows.symmetry.shift)])
    _raises(checks, 'angle_not_dividing_refused', lambda: periodic_condition('q', ['x_lo'], values(sector_angle=70.0),
                                                                            square), 'does not divide')
    _raises(checks, 'odd_antiperiodic_refused', lambda: periodic_condition('q', ['x_lo'], values(sector_angle=120.0),
                                                                          square), 'even count')
    _raises(checks, 'non_square_quarter_refused', lambda: periodic_condition('q', ['x_lo'], values(), wide),
            'does not map')
    _raises(checks, 'translation_not_opposite_refused', lambda: periodic_condition('t', ['y_hi'], translation(),
                                                                                  square), 'opposite face')
    _raises(checks, 'two_destinations_refused', lambda: periodic_condition('t', ['x_hi', 'y_hi'], translation(),
                                                                          square), 'one destination')
    _raises(checks, 'axis_normal_to_faces_refused', lambda: periodic_condition(
        'q', ['x_lo'], values(axis='x'), (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)), 'parallel to that axis')

    sector = _RulesStub()
    sector._register_periodic(quarter)
    checks.add('quarter_window_factor', sector.window_mirror_factor == 4.0, sector.window_mirror_factor)
    checks.add('coil_off_cuts_factor', sector._coil_mirror_factor('c', set()) == 1.0)
    _raises(checks, 'coil_on_antiperiodic_cut_refused', lambda: sector._coil_mirror_factor('c', {'y_lo'}),
            'antiperiodic cut')
    _raises(checks, 'mirror_after_condition_refused', lambda: sector.set_mirror_faces({'y_hi': 1}),
            'before the periodic')
    row = _RulesStub()
    row._register_periodic(rows)
    checks.add('row_window_factor', row.window_mirror_factor == 3.0, row.window_mirror_factor)
    checks.add('coil_on_periodic_cut_factor', row._coil_mirror_factor('c', {'x_lo'}) == 3.0)
    _raises(checks, 'closed_winding_on_cut_refused',
            lambda: row._coil_mirror_factor('c', {'x_hi'}, closed_winding=True), 'closed winding')
    _raises(checks, 'rotation_beside_condition_refused', lambda: row._register_periodic(half), 'rotational sector')
    _raises(checks, 'shared_face_refused', lambda: row._register_periodic(rows), 'already a mirror plane')
    mirrored = _RulesStub({'y_hi': 1})
    mirrored._register_periodic(periodic_condition('t', ['x_hi'], translation(cells=2), square))
    checks.add('mirror_times_cells', mirrored.window_mirror_factor == 4.0, mirrored.window_mirror_factor)
    _raises(checks, 'rotation_beside_mirror_refused', lambda: _RulesStub({'y_hi': 1})._register_periodic(quarter),
            'rotational sector')
    _cut_contacts(checks, translation())
    late = _RulesStub()
    late.coils = ['drawn']
    _raises(checks, 'condition_after_coils_refused', lambda: late._register_periodic(rows), 'before the coils')
    return checks.result()


# ---- model pipeline: the feature on the planar current sheet of selftests ----
def _pipeline_specs():
    """'run': the 1 x 0.1 mm current sheet between insulation x faces, periodic y (cells _PIPELINE_CELLS) on a mesh
    the feature asks for (matching y sides), P2."""
    from .periodic import PERIODIC_FEATURE
    from .selftests import _BAND, _CURRENT_DENSITY, _RUN, _band_rectangle, _energy_value
    from .selftests_fem import _fem_model
    cells = FeatureSpec('cells', PERIODIC_FEATURE, ['y_hi'], {'source_face': 'y_lo', 'periodicity': 'periodic',
                                                              'transform': 'translation', 'cells': _PIPELINE_CELLS})
    return {_RUN: _fem_model(
        'Self-test: periodic cells of a planar current sheet (magnetostatics)',
        [FeatureSpec('walls', 'magnetic_insulation', ['x_lo', 'x_hi']), cells,
         FeatureSpec('sheet', 'current_source', ['band'], {'density': _CURRENT_DENSITY})],
        geometry=[_band_rectangle('band', *_BAND)], derived_values=[_energy_value()])}


def _check_pipeline(results_by_name):
    """Energy = cells x the continuous 1D energy per m of y width x the window height (P2 holds the quadratic A)."""
    from .selftests import _BAND, _CURRENT_DENSITY, _RUN, _WIDTH, _derived_value
    from .selftests_fem import _EXACT, _line_solution
    _, _, energy_per_width = _line_solution([(*_BAND, _CURRENT_DENSITY)])
    checks = SubChecks()
    checks.add_relative('energy', _derived_value(results_by_name[_RUN], 'W'),
                        _PIPELINE_CELLS * energy_per_width * _WIDTH, _EXACT)
    return checks.result()


_SECTOR_NOTE = ('The full mesh is the sector mesh copied by the symmetry (nodes merged, copy 0 first) with the '
                'materials and currents copied with its sign, so both discretise one problem. error = number of failed '
                'sub-checks, tolerance 0.')

PERIODIC_SYMMETRY_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_periodic_machine_pole',
        label='Periodic: 4-pole PM machine, one antiperiodic pole vs the full machine (magnetostatics)',
        description=(
            f'CPU, scripted: one pole of a 4-pole machine in a 40 mm square quarter ({_Q_CELLS} x {_Q_CELLS} cells, '
            'P2): rotor iron, a '
            f'radially magnetised ring ({_REMANENCE:g} T), air gap, a stator (mu {_STATOR_MU:g}, J_s '
            f'{_STATOR_POLARIZATION:g} T: Newton) with two coil sides of one current direction off the cuts (torque '
            f'above {_LEAST_TORQUE:g} of the energy); periodic_condition 90 deg '
            'antiperiodic about the window corner vs four rotated copies with alternating signs. B per element '
            '(rotated, signed), the air-gap B, element A dofs, energy (x 4), the Arkkio air-gap torque (x 4) and each '
            f"copy's coil linkage within {_SATURATING_TOLERANCE:g} (each Newton run stops at {_NEWTON_TOLERANCE:g}); "
            'window factor 4, coil factors 1; refused: a coil on the antiperiodic cut, an external field, cut faces '
            f'sampled differently. {_SECTOR_NOTE}'),
        specs=lambda: {},
        check=_check_static_quarter,
        max_wall_time=300.0),
    SelfTestCase(
        name='magnetic_periodic_ac_pole',
        label='Periodic: machine pole vs full machine (magnetic_fields_ac)',
        description=(
            f'CPU, scripted: the machine pole at {_AC_FREQUENCY:g} Hz with a conducting rotor and magnet ring, '
            'stranded slot coils; 90 deg antiperiodic vs four copies. Element A phasors, energy and eddy loss (x 4), '
            'each copy\'s coil voltage (signed), resistance, inductance and power within '
            f'{_LINEAR_TOLERANCE:g} (direct solves). {_SECTOR_NOTE}'),
        specs=lambda: {},
        check=_check_ac_quarter,
        max_wall_time=300.0),
    SelfTestCase(
        name='magnetic_periodic_transient_pole',
        label='Periodic: machine pole vs full machine (magnetic_fields_transient)',
        description=(
            f'CPU, scripted: the machine pole (magnets, conducting rotor, {_T_FREQUENCY:g} Hz sine slot coils), '
            f'{_T_STEPS} backward-Euler steps of {_T_STEP:g} s; 90 deg antiperiodic vs four copies. Element A, '
            'magnetic / eddy / input energy (x 4) and each copy\'s coil flux linkage (its own winding sense) within '
            f'{_LINEAR_TOLERANCE:g}. {_SECTOR_NOTE}'),
        specs=lambda: {},
        check=_check_transient_quarter,
        max_wall_time=300.0),
    SelfTestCase(
        name='magnetic_periodic_half_turn',
        label='Periodic: half model with a coil across the cut (magnetostatics)',
        description=(
            f'CPU, scripted: a 40 x 20 mm window ({_HALF_CELLS[0]} x {_HALF_CELLS[1]} cells, P2, linear) with an iron '
            'block, a magnet and a coil crossing y_lo '
            'symmetrically about its midpoint; periodic_condition 180 deg periodic about the y_lo midpoint (y_lo onto '
            'itself) vs the full 40 x 40 mm model with the coil drawn whole (twice the turns). B per element (turned), '
            f'element A, energy (x 2) and the coil linkage (coil factor 2) within {_LINEAR_TOLERANCE:g}. '
            f'{_SECTOR_NOTE}'),
        specs=lambda: {},
        check=_check_half_turn,
        max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_periodic_translation',
        label='Periodic: one antiperiodic cell vs two periodic cells (magnetostatics)',
        description=(
            'CPU, scripted: a 20 x 10 mm cell (P2, linear: yoke, magnet, go / return coil) with x_lo -> x_hi '
            'antiperiodic (cells 2) vs two cells with x periodic (cells 1), the second cell reversed. B per element, '
            f'element A, energy (x 2) and every coil linkage within {_LINEAR_TOLERANCE:g}. {_SECTOR_NOTE}'),
        specs=lambda: {},
        check=_check_translation,
        max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_periodic_quarter_3d',
        label='Periodic: magnetostatics_3d quarter vs the full box',
        description=(
            f'CPU, scripted: a 16 x 16 x 8 mm Kuhn box quarter ({_BOX_CELLS[0]} x {_BOX_CELLS[0]} x {_BOX_CELLS[1]} '
            'cells, P2 phi_m) with an obliquely '
            'magnetised block and an iron block, natural outer faces; periodic_condition 90 deg antiperiodic about z '
            'through the origin (no anchor) vs four rotated copies with alternating signs. B per element (turned, '
            f'signed) and energy (x 4) within {_LINEAR_TOLERANCE:g}. {_SECTOR_NOTE}'),
        specs=lambda: {},
        check=_check_quarter_3d,
        max_wall_time=300.0),
    SelfTestCase(
        name='magnetic_periodic_rules',
        label='Periodic: condition rules and copy factors',
        description=(
            'CPU, no solve: periodic_condition of feature values (quarter turn 4 copies antiperiodic, half turn '
            'about a face midpoint, translation cells 3) and its refusals (70 deg, antiperiodic 120, a quarter turn '
            'of a non-square window, a translation onto a non-opposite face, two destinations, a 3D axis normal to the '
            'faces); MirrorTotals: window factors 4 / 3 / mirror x cells 4, coil factors 1 off the cuts and cells on '
            'a periodic cut; refused: a coil on an antiperiodic cut, a closed winding on a cut, a condition after '
            'coils, mirror planes after a condition, a rotation beside a mirror plane or another condition, a shared '
            'face. Contact of drawn shapes with a cut (tangent cylinder, disc and corner: none; flush, crossing and '
            'open-ended: contact; imported or cut away: undecided), impedance conductors against their periodic image '
            'in validation and, on a 2 x 2 x 2 cell Kuhn box, in the build of magnetic_fields_ac_3d. error = number '
            'of failed sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_rules,
        max_wall_time=30.0),
    SelfTestCase(
        name='magnetic_periodic_feature_pipeline',
        label='Periodic: the periodic_condition feature on a model (current sheet cells)',
        description=(
            'Model pipeline (triangles, P2): the planar current sheet of the magnetostatics self-tests between '
            f'insulation x faces with a periodic_condition y_lo -> y_hi (translation, cells {_PIPELINE_CELLS}): the '
            'mesh gets matching y sides from the feature, the energy scalar counts every cell: cells x the continuous '
            '1D energy per width x height, 1e-9 (P2 holds the quadratic A exactly).'),
        specs=_pipeline_specs,
        check=_check_pipeline,
        max_wall_time=300.0),
)
