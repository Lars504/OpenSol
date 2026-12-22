"""Self-tests of the linear sliding interface of magnetic_fields_transient_3d (linear_sliding3d,
add_linear_sliding_interface): Kuhn boxes with equal cells along the travel x, backward Euler, insulation on the lateral
faces.
- Two magnet layers, one cell deep in y (A = A_y y: a 2D field): the mover's remanence B1 cos(k x) z in z = a1 .. b1,
  the stator's B2 cos(k x) z in a2 .. b2, insulation (A_y = 0) at z = 0 and H. With A_y = a(z) sin(k x), -a'' + k^2 a =
  k B_r, the force on the mover displaced by u is
      F = -F0 sin(k u),  F0 = B1 B2 W lambda C1 C2 / (2 mu0 sinh(k H)),
      C1 = cosh(k b1) - cosh(k a1),  C2 = cosh(k (H - a2)) - cosh(k (H - b2)).
  The Maxwell-stress force and the tie work against it, and the balance; the field after a whole number of cells is one
  solve of the un-split mesh with the mover's magnetisation rolled on (round-off: every tie, the wrap included); half a
  period with an antiperiodic condition gives the same; quadratic elements alike on a coarser mesh.
- Coupling 'interpolated' on the same magnets with the nodes shifted at random along x, a quarter cell per step: force
  against the closed form and against the tie work.
- The rows of coupling 'interpolated' on a tube that slides along its axis (no solve): at a mesh position the matching
  ties hold them, degree 1 and 2, periodic and antiperiodic; off it constants and gradients stay such.
- The frame of reference: a conducting block in a box channel moving past magnets, and the same block at rest while the
  magnets and all around the channel move the other way, are one problem: the same B, losses and work, the opposite
  force.
- A coil around the channel: a mover of air alone changes neither its flux linkage nor B, at any position, periodic and
  antiperiodic; drive_off_side alone (the uniform field left in the channel, every circulation kept).
- The feature in a model (block magnets, prescribed and free), against the sum of the harmonics.
- The equation of motion: the first step under the field's own force in closed form, the mover pulled onto a stop
  between two mesh positions and held there, a restored state, the reported scalars; the refusals.
Scripted CPU cases (specs() empty); registered by definition_transient3d."""
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_transient3d_sliding import (_assign, _diagonal, _HEIGHT, _irregular, _match, _polar, _QUADRATIC_RADII,
                                            _SLIDING, _run)

_MM = 1e-3
_STEP = 1e-3                                # s (that of _run)
_CELL = 1.0 * _MM
_CELLS = 24                                 # per period of the magnet layers: 15 deg of the wave each
_LAYER_Z = tuple(value * _MM for value in range(11))
_MOVER_LAYER, _STATOR_LAYER = (1.0 * _MM, 4.0 * _MM), (6.0 * _MM, 9.0 * _MM)
_SURFACE = 5.0 * _MM
_REMANENCES = (1.0, 0.8)                    # T: mover, stator
_START, _JUMP, _STEPS = 4, 5, 3             # cells: positions 9, 14, 19 (135, 210, 285 deg; beyond half a period)
_QUADRATIC_CELLS = 12
_QUADRATIC_Z = tuple(value * _MM for value in (0.0, 1.0, 4.0, 5.0, 6.0, 9.0, 10.0))
_FORCE_TOLERANCE = 0.15                     # x F0: the face stress of constant-B elements, 15 deg of the wave per cell
_WORK_TOLERANCE = 0.1                       # tie work against the integral of the closed form
_ROUND_OFF = 1e-7                           # one discrete problem, two direct solves
_BALANCE_TOLERANCE = 1e-7                   # |energy_balance_error| / energy
_FINE = 4                                   # interpolated: positions per cell
_SHIFT = 0.2                                # x the cell: random node shifts along the travel
_WORK_RATE_TOLERANCE = 0.05                 # x F0: the force kinks where nodes cross edges
_TIE_TOLERANCE = 1e-8                       # exact integrals; clipping slack 1e-12, dropped weights 1e-10
_BLOCK_CELL, _BLOCK_STEP = 2.0 * _MM, 1e-4  # m, s: one cell per step (20 m/s; diffusion time of the block ~3e-5 s)
_SIGMA = 5.8e7                              # S/m
_TURNS, _CURRENT = 50, 2.0
_STOP = 3.4                                 # cells: between two positions
_EXACT = 1e-9                               # constant force over the flight: closed-form motion
_MODEL_FORCE_TOLERANCE = 0.1                # x the peak force: magnet corners on this mesh (error ~ cell^2)
_MODEL_LOAD = 0.05                          # x the peak force: a constant load on the free mover
_HARMONICS = range(1, 40, 2)


def _box(cells, size, z_edges=None):
    from ...fem.mesh3d import structured_box_mesh
    axes = [np.arange(count + 1) * size for count in cells]
    return structured_box_mesh(axes[0], axes[1], axes[2] if z_edges is None else np.asarray(z_edges))


def _periodic(mesh, sign, axis='x', cells=1):
    from .periodic import periodic_condition
    return periodic_condition(
        'period', [f'{axis}_hi'], {'source_face': f'{axis}_lo', 'transform': 'translation', 'cells': cells,
                                   'periodicity': 'periodic' if sign > 0 else 'antiperiodic'}, mesh.window)


def _physics(mesh, properties, mover, segments, sign=1, cells=1, step=_STEP, order=1, gauge_window=None, coil=None,
             axis='x', **motion):
    """An unfinalised MagneticTransientFEMPhysics3D with one periodic (sign -1: antiperiodic) condition along `axis`,
    the mover (element mask; None: no interface) and a coil (winding mask) around `axis`. gauge_window: the mesh whose
    window diagonal sets the gauge mass (a half model against the full one)."""
    from ...fem.domain3d import TetrahedronDomain
    from .solver_transient_fem3d import DEFAULT_GAUGE, MagneticTransientFEMPhysics3D
    domain = TetrahedronDomain(mesh, backend='cpu')
    gauge = DEFAULT_GAUGE * (1.0 if gauge_window is None else (_diagonal(mesh) / _diagonal(gauge_window)) ** 2)
    physics = MagneticTransientFEMPhysics3D(domain, step, discretization='linear' if order == 1 else 'quadratic',
                                            time_scheme='backward_euler', gauge_regularization=gauge)
    _assign(domain, properties)
    if sign:
        physics.add_periodic_condition(_periodic(mesh, sign, axis, cells))
    if coil is not None:
        physics.add_coil('coil', coil, axis, _TURNS, amplitude=_CURRENT)
    if mover is not None:
        physics.add_linear_sliding_interface('mover', mover, axis, segments, **motion)
    return physics


def _air(mesh):
    return {name: np.ones(mesh.n_elements, dtype=np.float32) for name in ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')}


def _layers(mesh, period):
    """(properties of the two magnet layers, mover mask)."""
    x, _, z = mesh.centroids().T
    wave = np.cos(2.0 * math.pi * x / period)
    remanence = np.zeros(mesh.n_elements)
    for (low, high), amplitude in zip((_MOVER_LAYER, _STATOR_LAYER), _REMANENCES):
        inside = (z > low) & (z < high)
        remanence[inside] = amplitude * wave[inside]
    return dict(_air(mesh), remanence_z=remanence.astype(np.float32)), z < _SURFACE


def _force_amplitude(width) -> float:
    """F0 [N] of the module header for one period _CELLS x _CELL."""
    period, height = _CELLS * _CELL, _LAYER_Z[-1]
    k = 2.0 * math.pi / period
    mover = math.cosh(k * _MOVER_LAYER[1]) - math.cosh(k * _MOVER_LAYER[0])
    stator = math.cosh(k * (height - _STATOR_LAYER[0])) - math.cosh(k * (height - _STATOR_LAYER[1]))
    return (_REMANENCES[0] * _REMANENCES[1] * width * period * mover * stator
            / (2.0 * MU0 * math.sinh(k * height)))


def _rolled(mesh, mover, shift, period):
    """Per mover element the element at its place after a displacement `shift` along x (periodic)."""
    places = mesh.centroids()[mover].copy()
    places[:, 0] = np.mod(places[:, 0] + shift, period)
    return _match(places, mesh.centroids())


def _unsplit_misfit(mesh, properties, mover, flux, shift, period, order) -> float:
    """Largest |B - B of one solve of the un-split mesh with the mover's magnets rolled on by `shift`| / max |B|."""
    image = _rolled(mesh, mover, shift, period)
    remanence = properties['remanence_z'].copy()
    remanence[image] = properties['remanence_z'][mover]
    [(reference, _)] = _run(_physics(mesh, dict(properties, remanence_z=remanence), None, 0, order=order), steps=1)
    worst = max(float(np.abs(flux[~mover] - reference[~mover]).max()),
                float(np.abs(flux[mover] - reference[image]).max()))
    return worst / float(np.abs(reference).max())


def _half_misfit(half_mesh, half_flux, mesh, flux) -> float:
    image = _match(half_mesh.centroids(), mesh.centroids())
    return float(np.abs(half_flux - flux[image]).max()) / float(np.abs(flux).max())


def _check_magnets(_):
    """Matching ties: force, work, balance, the un-split mesh, the antiperiodic half; quadratic elements."""
    checks = SubChecks()
    period = _CELLS * _CELL
    motion = {'speed': _JUMP * _CELL / _STEP, 'initial_position': _START * _CELL}
    mesh = _box((_CELLS, 1, 0), _CELL, _LAYER_Z)
    properties, mover = _layers(mesh, period)
    records = _run(_physics(mesh, properties, mover, _CELLS, **motion), steps=_STEPS)
    amplitude = _force_amplitude(_CELL)
    phases = [2.0 * math.pi * (_START + step * _JUMP) / _CELLS for step in range(1, _STEPS + 1)]
    forces = [scalars['mover_force'] for _, scalars in records]
    checks.add_error('force', max(abs(force + amplitude * math.sin(phase)) / amplitude
                                  for force, phase in zip(forces, phases)), _FORCE_TOLERANCE)
    last = records[-1][1]
    work = last['mechanical_energy'] - records[0][1]['mechanical_energy']
    expected = amplitude * period / (2.0 * math.pi) * (math.cos(phases[-1]) - math.cos(phases[0]))   # int F du
    checks.add_error('tie_work', abs(work - expected) / abs(expected), _WORK_TOLERANCE, work=work, expected=expected)
    checks.add_error('balance', abs(last['energy_balance_error']) / abs(last['energy']), _BALANCE_TOLERANCE)
    checks.add_relative('position', last['mover_position'], (_START + _STEPS * _JUMP) * _CELL, 1e-12)
    checks.add_relative('speed', last['mover_speed'], motion['speed'], 1e-12)
    checks.add_error('unsplit_field', _unsplit_misfit(mesh, properties, mover, records[1][0],
                                                      (_START + 2 * _JUMP) * _CELL, period, 1), _ROUND_OFF)
    half_mesh = _box((_CELLS // 2, 1, 0), _CELL, _LAYER_Z)
    half_properties, half_mover = _layers(half_mesh, period)
    half = _run(_physics(half_mesh, half_properties, half_mover, _CELLS // 2, sign=-1, cells=2, gauge_window=mesh,
                         **motion), steps=_STEPS)
    checks.add_error('half_model_field', max(_half_misfit(half_mesh, half_flux, mesh, flux)
                                             for (half_flux, _), (flux, _) in zip(half, records)), _ROUND_OFF)
    checks.add_relative('half_model_energy', half[-1][1]['energy'], last['energy'], _ROUND_OFF)
    checks.add_error('half_model_force', abs(half[-1][1]['mover_force'] - forces[-1]) / amplitude, _ROUND_OFF)
    checks.add_relative('half_model_work', half[-1][1]['mechanical_energy'], last['mechanical_energy'], 1e-6)

    # quadratic elements: 9 of 12 cells of twice the length in one step
    size = 2.0 * _CELL
    coarse = _box((_QUADRATIC_CELLS, 1, 0), size, _QUADRATIC_Z)
    properties, mover = _layers(coarse, period)
    motion = {'speed': _JUMP * size / _STEP, 'initial_position': _START * size}
    [(flux, _)] = _run(_physics(coarse, properties, mover, _QUADRATIC_CELLS, order=2, **motion), steps=1)
    checks.add_error('quadratic_unsplit_field', _unsplit_misfit(coarse, properties, mover, flux,
                                                                (_START + _JUMP) * size, period, 2), _ROUND_OFF)
    half_mesh = _box((_QUADRATIC_CELLS // 2, 1, 0), size, _QUADRATIC_Z)
    half_properties, half_mover = _layers(half_mesh, period)
    [(half_flux, _)] = _run(_physics(half_mesh, half_properties, half_mover, _QUADRATIC_CELLS // 2, sign=-1, cells=2,
                                     order=2, gauge_window=coarse, **motion), steps=1)
    checks.add_error('quadratic_half_model_field', _half_misfit(half_mesh, half_flux, coarse, flux), _ROUND_OFF)
    return checks.result(force_amplitude=amplitude, forces=forces, elements=int(mesh.n_elements))


def _check_interpolated(_):
    """The magnet layers across a flat surface whose nodes repeat nowhere, a quarter cell per step from 90 deg."""
    from ...fem.mesh3d import build_tetrahedron_mesh
    regular = _box((_CELLS, 1, 0), _CELL, _LAYER_Z)
    period = _CELLS * _CELL
    points = regular.points.copy()
    inside = (points[:, 0] > 0.5 * _CELL) & (points[:, 0] < period - 0.5 * _CELL)
    points[inside, 0] += _SHIFT * _CELL * np.random.default_rng(11).uniform(-1.0, 1.0, int(inside.sum()))
    mesh = build_tetrahedron_mesh(points, regular.tets, window=regular.window)
    properties, mover = _layers(mesh, period)
    segments, pitch = _FINE * _CELLS, _CELL / _FINE
    physics = _physics(mesh, properties, mover, segments, coupling='interpolated', speed=pitch / _STEP,
                       initial_position=_CELLS // 4 * _CELL)
    records = _run(physics, steps=_STEPS)
    amplitude = _force_amplitude(_CELL)
    forces = [scalars['mover_force'] for _, scalars in records]
    work = [scalars['mechanical_energy'] for _, scalars in records]
    checks = SubChecks()
    checks.add_error('force', max(abs(force + amplitude * math.cos(2.0 * math.pi * step / segments)) / amplitude
                                  for step, force in enumerate(forces, start=1)), _FORCE_TOLERANCE)
    checks.add_error('force_is_work_rate', max(
        abs((work[step] - work[step - 1]) / pitch - 0.5 * (forces[step] + forces[step - 1])) / amplitude
        for step in range(1, _STEPS)), _WORK_RATE_TOLERANCE)
    last = records[-1][1]
    checks.add_error('balance', abs(last['energy_balance_error']) / abs(last['energy']), _BALANCE_TOLERANCE)
    return checks.result(force_amplitude=amplitude, forces=forces,
                         stress_force=physics._sliding.torque_at(physics.values))


def _bound_tube(mesh, segments, coupling, sign=1, order=1):
    # by corners: beside flat facets a centroid outside the surface may lie within its radius
    inside = (_polar(mesh.points)[0][mesh.tets] < _SLIDING * (1.0 + 1e-6)).all(axis=1)
    physics = _physics(mesh, _air(mesh), inside, segments, sign=sign, order=order, axis='z', coupling=coupling)
    physics._bind_sliding()
    return physics


def _check_tube_ties(_):
    """A tube sliding along z: the interpolated rows against the matching ties and on constants and gradients."""
    from ...fem.prism_layers import polar_prism_mesh
    checks, random = SubChecks(), np.random.default_rng(5)
    layers = 4
    mesh = polar_prism_mesh(_QUADRATIC_RADII, 8, np.linspace(0.0, _HEIGHT, layers + 1))
    for order, sign, slot in ((1, 1, 3), (1, -1, 5), (2, -1, 3), (2, 1, 1)):
        matching = _bound_tube(mesh, layers, 'matching', sign, order)
        free = np.arange(matching.dofs.n_dofs)
        reduction = matching._slide_base.attached(*matching._sliding.pairs(slot, 'sliding self-test')).reduction(free)
        values = reduction.prolong(random.standard_normal(reduction.n_reduced))
        sliding = _bound_tube(mesh, layers, 'interpolated', sign, order)._sliding
        rows = sliding._trace.interpolation(slot * sliding.pitch * sliding.trace_scale)
        checks.add_error(f'matching_degree_{order}_slot_{slot}',
                         float(np.abs(rows @ values[sliding.origins] - values[sliding.copies]).max()),
                         _TIE_TOLERANCE, closed=bool(sliding._closed_profile()))
    # uneven layers, irregular columns, a position off every node
    uneven = polar_prism_mesh(_QUADRATIC_RADII, 8, tuple(share * _HEIGHT for share in (0.0, 0.3, 0.55, 1.0)))
    sliding = _bound_tube(_irregular(uneven, uneven.n_points // 4), 97, 'interpolated')._sliding
    trace = sliding._trace
    along, around = (np.diff(values, axis=1)[:, 0] for values in (trace._edge_angles, trace._edge_heights))
    points, edge_nodes = sliding._points[sliding._nodes], np.searchsorted(sliding._nodes, sliding._edge_nodes)
    potential = random.standard_normal(len(points))
    top = np.flatnonzero(np.abs(points[:, 2] - _HEIGHT) < 1e-9)
    bottom = _match(points[top] - [0.0, 0.0, _HEIGHT], points)
    potential[top] = potential[bottom]   # one period on: the same potential
    gradient = potential[edge_nodes[:, 1]] - potential[edge_nodes[:, 0]]
    rows = trace.interpolation(50 * sliding.pitch * sliding.trace_scale)
    for name, values in (('along', along), ('around', around)):
        checks.add_error(f'constant_{name}', float(np.abs(rows @ values - values).max() / np.abs(values).max()),
                         _TIE_TOLERANCE)
    first, across, second = (rows @ gradient)[trace._face_edges].T
    checks.add_error('gradient', float(np.abs(first + second - across).max() / np.abs(gradient).max()),
                     _TIE_TOLERANCE)
    return checks.result(edges=int(sliding.edges.size), entries=int(rows.nnz))


def _channel(mesh, size, across):
    """Elements of the cells low_y .. high_y - 1, low_z .. high_z - 1 (across = (low_y, high_y, low_z, high_z))."""
    _, y, z = mesh.centroids().T / size
    return (y > across[0]) & (y < across[1]) & (z > across[2]) & (z < across[3])


def _check_frames(_):
    """The block's channel moving at +v against everything around it moving at -v."""
    size, cells = _BLOCK_CELL, 8
    mesh = _box((cells, 5, 7), size)
    x, _, z = mesh.centroids().T / size
    channel = _channel(mesh, size, (1, 4, 2, 5))
    block = _channel(mesh, size, (2, 3, 3, 4)) & (x > 2.0) & (x < 5.0)
    properties = dict(_air(mesh), remanence_z=np.where(z < 1.0, np.cos(2.0 * math.pi * x / cells), 0.0)
                      .astype(np.float32),
                      **{f'sigma_dc_{axis}': np.where(block, _SIGMA, 0.0).astype(np.float32)
                         for axis in ('xx', 'yy', 'zz')})
    results = []
    for mover, sense in ((channel, 1.0), (~channel, -1.0)):
        physics = _physics(mesh, properties, mover, cells, step=_BLOCK_STEP, speed=sense * size / _BLOCK_STEP)
        physics.finalize()
        rows = []
        for index in range(4):
            physics.step(index * _BLOCK_STEP, _BLOCK_STEP)
            rows.append(physics.scalars())
        flux = np.stack([physics._element_values[f'B_{axis}'] for axis in 'xyz'], axis=1)
        results.append((flux.copy(), rows))
    (flux, rows), (other_flux, other_rows) = results
    checks = SubChecks()
    checks.add_error('field', float(np.abs(flux - other_flux).max() / np.abs(flux).max()), _ROUND_OFF)
    last, other = rows[-1], other_rows[-1]
    for name in ('energy', 'eddy_loss', 'eddy_energy', 'mechanical_energy'):
        checks.add_relative(name, other[name], last[name], _ROUND_OFF * 10.0)
    scale = max(abs(values['mover_force']) for values in rows)
    checks.add_error('opposite_force', max(abs(values['mover_force'] + others['mover_force'])
                                           for values, others in zip(rows, other_rows)) / scale, _ROUND_OFF * 10.0)
    checks.add('losses_present', last['eddy_loss'] > 0.0 and scale > 0.0, last['eddy_loss'])
    checks.add_error('balance', abs(last['energy_balance_error']) / abs(last['energy']), _BALANCE_TOLERANCE)
    return checks.result(forces=[values['mover_force'] for values in rows], elements=int(mesh.n_elements))


def _check_channel_coil(_):
    """A coil around an air channel that moves; drive_off_side alone."""
    from .sliding3d import drive_off_side
    size, cells = _BLOCK_CELL, 6
    mesh = _box((cells, 7, 7), size)
    x, y, z = mesh.centroids().T / size
    ring = np.maximum(np.abs(np.floor(y) - 3.0), np.abs(np.floor(z) - 3.0))
    winding, channel = (ring == 2.0) & (x > 2.0) & (x < 4.0), ring == 0.0
    checks = SubChecks()
    for name, sign in (('periodic', 1), ('antiperiodic', -1)):
        [(reference, still)] = _run(_physics(mesh, _air(mesh), None, 0, sign=sign, coil=winding), steps=1)
        records = _run(_physics(mesh, _air(mesh), channel, cells, sign=sign, coil=winding, speed=size / _STEP,
                                initial_position=3.0 * size), steps=2)
        scale = float(np.abs(reference).max())
        checks.add_error(f'{name}_field', max(float(np.abs(flux[~channel] - reference[~channel]).max())
                                              for flux, _ in records) / scale, _ROUND_OFF)
        checks.add_error(f'{name}_linkage', max(abs(scalars['coil_flux_linkage'] / still['coil_flux_linkage'] - 1.0)
                                                for _, scalars in records), _ROUND_OFF,
                         linkage=still['coil_flux_linkage'])
        checks.add_error(f'{name}_no_work', abs(records[-1][1]['mechanical_energy']) / still['energy'], 1e-6)
    # a drive field that rises in cells 2 .. 3 of the channel, with currents off it
    length = cells * size
    potential = np.clip(mesh.points[:, 0] / size - 2.0, 0.0, 2.0)
    edges = mesh.edges.astype(np.int64)
    values = potential[edges[:, 1]] - potential[edges[:, 0]]
    reached = np.zeros(mesh.n_points, dtype=bool)
    reached[mesh.tets[channel]] = True
    natural = np.minimum(mesh.points[:, 0], length - mesh.points[:, 0]) < 1e-9
    apart = ~(reached | natural)[edges].any(axis=1)
    values[apart] += np.random.default_rng(7).standard_normal(int(apart.sum()))
    faces = np.sort(mesh.faces.astype(np.int64), axis=1)
    keys = edges[:, 0] * np.int64(mesh.n_points) + edges[:, 1]

    def circulation(edge_values):
        first, second, across = (edge_values[np.searchsorted(keys, faces[:, a] * np.int64(mesh.n_points) + faces[:, b])]
                                 for a, b in ((0, 1), (1, 2), (0, 2)))
        return first + second - across

    channel_edges = np.unique(mesh.element_edges[channel])
    rise = np.diff(mesh.points[edges[channel_edges], 0], axis=1)[:, 0]
    for name, sign, left in (('periodic', 1.0, 2.0 / length), ('antiperiodic', -1.0, 0.0)):
        moved = drive_off_side(mesh, values, channel, natural, 'sliding self-test', (0, 0.0, length, sign))
        checks.add_error(f'{name}_uniform_in_channel', float(np.abs(moved[channel_edges] - left * rise).max()), 1e-12)
        checks.add_error(f'{name}_circulations_kept', float(np.abs(circulation(moved) - circulation(values)).max()),
                         1e-10)
    checks.add_raises('refused_without_the_cut', lambda: drive_off_side(mesh, values, channel, natural, 'self-test'))
    return checks.result(elements=int(mesh.n_elements))


def _check_dynamic(_):
    """The magnet layers' mover released at 90 deg, its lower stop between two positions; the refusals."""
    from .definition_sliding3d import LINEAR_SLIDING_FEATURE, sliding_scalar_suffixes
    mesh = _box((_CELLS, 1, 0), _CELL, _LAYER_Z)
    properties, mover = _layers(mesh, _CELLS * _CELL)
    start, stop = _CELLS // 4 * _CELL, _STOP * _CELL
    mass = _force_amplitude(_CELL) * _STEP ** 2 / (2.0 * _CELL)   # about one cell in the first step
    motion = {'motion': 'dynamic', 'mass': mass, 'initial_position': start, 'travel': {'lower_stop': stop}}
    physics = _physics(mesh, properties, mover, _CELLS, **motion)
    physics.finalize()
    sliding, checks, offset, saved = physics._sliding, SubChecks(), 0.0, None
    for index in range(4):
        physics.step(index * _STEP, _STEP)
        offset = max(offset, abs(sliding.field_angle - sliding.theta) / _CELL)
        if index == 0:
            saved = physics.solution_state()
            force = sliding.torque
            checks.add_relative('first_position', sliding.theta, start + 0.5 * force * _STEP ** 2 / mass, _EXACT)
            checks.add_relative('first_speed', sliding.omega, force * _STEP / mass, _EXACT)
    scalars = physics.scalars()
    checks.add_bound('field_within_half_a_cell', offset, 0.5 + 1e-9)
    checks.add_relative('held_position', scalars['mover_position'], stop, 1e-12)
    checks.add('held_at_rest', scalars['mover_speed'] == 0.0 and scalars['mover_impacts'] == 1.0,
               scalars['mover_speed'])
    checks.add_relative('contact_force', scalars['mover_contact_force'], -scalars['mover_force'], _EXACT)
    checks.add('pressed_down', scalars['mover_force'] < 0.0, scalars['mover_force'])
    checks.add_error('balance', abs(scalars['energy_balance_error']) / abs(scalars['energy']), _BALANCE_TOLERANCE)
    feature = FeatureSpec('mover', LINEAR_SLIDING_FEATURE, [], {'motion': 'dynamic', 'lower_stop': stop})
    checks.add('scalar_names', all(f'mover_{name}' in scalars for name in sliding_scalar_suffixes(feature)))
    end = sliding.state()
    physics.restore_solution(saved)
    for index in range(1, 4):
        physics.step(index * _STEP, _STEP)
    again = sliding.state()
    checks.add('restored', np.allclose(again[:-1], end[:-1], rtol=_EXACT, atol=0.0)
               and np.allclose(again[-1], end[-1], rtol=_EXACT, atol=0.0) and len(sliding.times) == 4,
               len(sliding.times))

    x = mesh.centroids()[:, 0]
    speed = _CELL / _STEP
    for name, build in (
            ('no_periodic_condition', lambda: _physics(mesh, properties, mover, _CELLS, sign=0, speed=speed)),
            ('other_segments', lambda: _physics(mesh, properties, mover, 7, speed=_CELLS * speed / 7.0)),
            ('ends_inside', lambda: _physics(mesh, properties, mover & (x < 10.0 * _CELL), _CELLS, speed=speed)),
            ('magnet_at_the_surface', lambda: _physics(
                mesh, dict(properties, remanence_z=np.ones(mesh.n_elements, dtype=np.float32)), mover, _CELLS,
                speed=speed))):
        checks.add_raises(f'refused_{name}', lambda build=build: build().finalize())
    checks.add_raises('refused_off_the_positions', lambda: _physics(mesh, properties, mover, _CELLS,
                                                                    speed=0.5 * speed))
    checks.add('mirror_planes', bool(sliding.mirror_misfit({'x_lo': 1})) and not sliding.mirror_misfit({'y_lo': 1}))
    return checks.result(positions=list(sliding.angles), forces=list(sliding.torques))


def _block_force(place) -> float:
    """Force [N] on the model's mover displaced by `place` [m]: layers of alternating blocks +-B_r, half a period each,
    are the odd harmonics 4 B_r / (pi n) cos(n k x) with alternating signs, each _force_amplitude's formula with n k."""
    period, height = _CELLS * _CELL, _LAYER_Z[-1]
    total = 0.0
    for n in _HARMONICS:
        k = 2.0 * math.pi * n / period
        mover = math.cosh(k * _MOVER_LAYER[1]) - math.cosh(k * _MOVER_LAYER[0])
        stator = math.cosh(k * (height - _STATOR_LAYER[0])) - math.cosh(k * (height - _STATOR_LAYER[1]))
        blocks = float32_value(_REMANENCES[0]) * float32_value(_REMANENCES[1]) * (4.0 / (math.pi * n)) ** 2
        total -= (blocks * _CELL * period * mover * stator / (2.0 * MU0 * math.sinh(k * height))
                  * math.sin(k * place))
    return total


def _model_spec(run):
    """The two layers as block magnets of a model: 'prescribed' _JUMP cells per step from _START, 'dynamic' released
    from 90 deg against a constant load."""
    period, height, start = _CELLS * _CELL, _LAYER_Z[-1], _CELLS // 4 * _CELL
    peak = abs(_block_force(start))
    params = {'direction': 'x', 'segments': _CELLS}
    if run == 'dynamic':
        params.update(motion='dynamic', mass=peak * _STEP ** 2 / (2.0 * _CELL), initial_position=start,
                      load_force=repr(_MODEL_LOAD * peak))
    else:
        params.update(speed=_JUMP * _CELL / _STEP, initial_position=_START * _CELL)

    def box(name, x, z):
        return GeometrySpec(name, 'box', {'x0': x[0], 'x1': x[1], 'y0': 0.0, 'y1': _CELL, 'z0': z[0], 'z1': z[1]})

    geometry, materials = [box('channel', (0.0, period), (0.0, _SURFACE))], []
    for part, layer, remanence in zip(('mover', 'stator'), (_MOVER_LAYER, _STATOR_LAYER), _REMANENCES):
        names = [f'{part}_{place}' for place in ('first', 'middle', 'last')]
        ends = (0.0, 0.25 * period, 0.75 * period, period)
        geometry += [box(name, ends[index:index + 2], layer) for index, name in enumerate(names)]
        materials += [MaterialSpec(f'{part}_north', properties={'remanence_z': remanence}, selection=names[::2]),
                      MaterialSpec(f'{part}_south', properties={'remanence_z': -remanence}, selection=names[1:2])]
    features = [FeatureSpec('period', 'periodic_condition', ['x_hi'], {
                    'source_face': 'x_lo', 'periodicity': 'periodic', 'transform': 'translation', 'cells': 1}),
                FeatureSpec('mover', 'linear_sliding_interface', ['channel'], params)]
    return ModelSpec(
        title=f'Self-test: block magnets on a linear sliding interface ({run})',
        domain=DomainSpec(size_x=period, size_y=_CELL, size_z=height), geometry=geometry, materials=materials,
        physics=[PhysicsSpec('magnetic', 'magnetic_fields_transient_3d', settings={
            'time_step': _STEP, 'time_scheme': 'backward_euler', 'discretization': 'linear'}, features=features)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL, mesher='builtin')],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _STEPS * _STEP}))


def _check_model(results_by_name):
    """The mover's series: prescribed positions, the force at them, the free mover's first (backward Euler) step."""
    checks = SubChecks()
    start = _CELLS // 4 * _CELL
    peak = abs(_block_force(start))
    series = {}
    for run, results in results_by_name.items():
        result = results.result('magnetic', 'mover')
        after = np.asarray(result['x'], dtype=np.float64) > 0.0
        series[run] = {name: np.asarray(values, dtype=np.float64)[after] for name, values in result['series'].items()}
        checks.add(f'{run}_steps', int(after.sum()) == _STEPS, value=int(after.sum()))
        checks.add(f'{run}_units', result['series_units'] == {'force': 'N', 'position': 'm', 'speed': 'm/s'},
                   value=str(result['series_units']))
    places = (_START + _JUMP * np.arange(1, _STEPS + 1)) * _CELL
    prescribed = series['prescribed']
    checks.add_error('prescribed_position', float(np.abs(prescribed['position'] - places).max()) / _CELL, _EXACT)
    checks.add_error('prescribed_force', max(abs(force - _block_force(place)) for force, place in
                                             zip(prescribed['force'], places)) / peak, _MODEL_FORCE_TOLERANCE)
    free = {name: float(values[0]) for name, values in series['dynamic'].items()}
    mass = peak * _STEP ** 2 / (2.0 * _CELL)
    speed = (free['force'] - _MODEL_LOAD * peak) * _STEP / mass
    checks.add_relative('dynamic_speed', free['speed'], speed, _EXACT)
    checks.add_relative('dynamic_position', free['position'], start + speed * _STEP, _EXACT)
    return checks.result(peak_force=peak, forces=prescribed['force'].tolist(),
                         expected=[_block_force(place) for place in places])


_NOTE = ('Tolerances uncalibrated. error = number of failed sub-checks, tolerance 0.')

TRANSIENT_3D_LINEAR_SLIDING_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_linear_sliding_magnets',
        label='Magnetic fields transient 3D: magnet layer sliding past another across a linear sliding interface',
        description=(
            f'CPU, scripted: two layers with remanence B cos(k x) along z, {_CELLS} cells per period, one sliding '
            f'{_JUMP} cells per step from {_START}: the force against -F0 sin(k u) ({_FORCE_TOLERANCE:g} F0), the tie '
            f'work against its integral ({_WORK_TOLERANCE:g}), the balance ({_BALANCE_TOLERANCE:g}); B equals one '
            f'solve without an interface and with the magnetisation moved on ({_ROUND_OFF:g} of max |B|, linear and '
            'quadratic elements), and that of half a period with an antiperiodic condition. ' + _NOTE),
        specs=lambda: {}, check=_check_magnets, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_linear_sliding_interpolated',
        label='Magnetic fields transient 3D: linear sliding interface on a non-matching flat surface',
        description=(
            f'CPU, scripted: the magnet layers with the nodes shifted at random along the travel, {_FINE} positions '
            f"per cell, coupling 'interpolated': the force (derivative of the discrete energy) against -F0 sin(k u) "
            f'({_FORCE_TOLERANCE:g} F0) and against the tie work ({_WORK_RATE_TOLERANCE:g} F0), the balance. '
            + _NOTE),
        specs=lambda: {}, check=_check_interpolated, max_wall_time=60.0),
    SelfTestCase(
        name='magnetic_transient_3d_linear_sliding_tube_ties',
        label='Magnetic fields transient 3D: ties of a tube sliding along its axis',
        description=(
            "CPU, no solve: the rows of coupling 'interpolated' on a closed tube moved along z hold for every field "
            'that satisfies the matching ties (degrees 1 and 2, periodic and antiperiodic, across the cut); at a '
            'position off the nodes of an irregular tube constants along and around it are reproduced and gradients '
            f'stay curl-free ({_TIE_TOLERANCE:g}). ' + _NOTE),
        specs=lambda: {}, check=_check_tube_ties, max_wall_time=60.0),
    SelfTestCase(
        name='magnetic_transient_3d_linear_sliding_frames',
        label='Magnetic fields transient 3D: moving block and moving surroundings are one problem',
        description=(
            'CPU, scripted: a copper block in a box channel sliding past magnets at 20 m/s, against the block at rest '
            'and all around the channel sliding the other way: the same B, field energy, ohmic loss and work of the '
            f'field, the opposite force ({_ROUND_OFF:g} of max |B|, ten times that for the totals), the balance. '
            + _NOTE),
        specs=lambda: {}, check=_check_frames, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_linear_sliding_coil',
        label='Magnetic fields transient 3D: coil around the channel of a sliding mover',
        description=(
            'CPU, scripted: a coil around a channel of air that moves: B outside it and the flux linkage stay those '
            f'of the model without an interface ({_ROUND_OFF:g}), no work, periodic and antiperiodic; its drive field '
            'moved off the channel leaves the uniform N I / L (antiperiodic: nothing) and keeps every circulation. '
            + _NOTE),
        specs=lambda: {}, check=_check_channel_coil, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_linear_sliding_dynamic',
        label='Magnetic fields transient 3D: mover driven by its force onto an end stop',
        description=(
            f'CPU, scripted: the magnet layer released at 90 deg: position and speed after the first step under the '
            f'force of the field ({_EXACT:g}), the mover held on a stop between two mesh positions by that force '
            f'(reaction = -force, {_EXACT:g}), the balance, a run from a restored state, the scalar names; refusals: '
            'no periodic condition, segments that are no cells, a mover that ends inside, a magnet at the surface, a '
            'speed off the positions, mirror planes normal to the travel. ' + _NOTE),
        specs=lambda: {}, check=_check_dynamic, max_wall_time=120.0),
    SelfTestCase(
        name='magnetic_transient_3d_linear_sliding_model',
        label='Magnetic fields transient 3D: linear_sliding_interface feature of a model',
        description=(
            'CPU: the feature in two models of block magnets +-B_r, half a period each: at a prescribed speed the '
            'positions and the force against the sum of the odd harmonics of the closed form '
            f'({_MODEL_FORCE_TOLERANCE:g} of its peak); by the equation of motion the first step under the field\'s '
            f'force and a constant load ({_EXACT:g}). ' + _NOTE),
        specs=lambda: {run: _model_spec(run) for run in ('prescribed', 'dynamic')}, check=_check_model,
        max_wall_time=60.0),
)
