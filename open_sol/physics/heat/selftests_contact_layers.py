"""Contact layers of heat (thin films, contact resistances): layered bodies with a constant and a temperature-dependent
resistance against closed forms on every mesh kind, the finite-volume layer on uneven Cartesian, polar, cylindrical and
axisymmetric cells, the decay rate of two slabs across a layer, the assembled operator entry by entry, multigrid against
a direct solve, and the refusals. Cpu backend, registered by definition.register."""
import math

import numpy as np

from ...core.constants import FACES, FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs, with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_coordinates import _geometric_widths
from .selftests_fem3d import _tetrahedra_mesh

HEAT_TYPE_NAME = 'heat'            # = definition.PHYSICS_TYPE_NAME (definition imports this module)
PHYSICS_NAME = 'heat'
# two slabs in series: r = L / k = 1e-3 and 6e-3 m^2 K/W (k exact in float32)
LENGTHS = (2e-3, 3e-3)             # m
CONDUCTIVITIES = (2.0, 0.5)        # W/(m K)
HOT, COLD = 400.0, 300.0           # K, the ends; T0 = COLD
HEIGHT, DEPTH = 1e-3, 0.5e-3       # m, cross-section
CELL = 0.25e-3                     # m, model runs: cell faces on the interface
RESISTANCE = 5e-3                  # m^2 K/W
SLOPE = 1e-2                       # 1/K: R(T) = RESISTANCE (1 + SLOPE (T - COLD)), 1.6 x RESISTANCE at the solution
STEEP_R = (1e-5, 1e-2, 370.0)      # m^2 K/W, K: R rises from the first to the sum within a few K around the third
# float64 solves; R(T) settles to 1e-7 of T (3e-5 K, damped by SLOPE x its share of the chain): uncalibrated
MODEL_TOLERANCE = 1e-6
SCRIPT_TOLERANCE = 1e-6            # exact finite-volume identities; the grids keep float32 widths (6e-8): uncalibrated
MULTIGRID_TOLERANCE = 1e-7         # CG to 1e-12 x a condition number of ~1e4: uncalibrated
# radial runs, 120 uniform cells: midpoint rule of dr / r, half cells at the walls (dr / 2 a)^2 / 2 ~ 1e-4 (computed
# by hand, not measured)
RADIAL_CELLS = 120
RADIAL_TOLERANCE = 5e-4
RADII = (1e-3, 2e-3, 3e-3)         # m: inner wall, interface, outer wall
SECTOR = 0.8                       # rad
CAPACITIES = (1e6, 5e5)            # rho cp [J/(m^3 K)]
DECAY_CELLS = (40, 60)             # of 50 um: (beta h)^2 / 12 ~ 2e-4 of the rate
DECAY_STEP, DECAY_STEPS = 0.5, 12  # s
DECAY_TOLERANCE = 1e-3
PHONON_COEFFICIENT = 100.0         # W/(m^2 K^4)
PHONON_ENDS = (2.0, 0.1)           # K, T0 = the cold one: T_in^4 >> T_out^4, far from 4 A_K T^3
MULTIGRID_SHAPE = (72, 64)         # above pcg.MULTIGRID_MIN_UNKNOWNS: the hierarchy is built, not a Jacobi bind
STAIRCASE_TOLERANCE = 0.03         # the smoothed outline length is good to ~2 %


def _series_flux(resistance, slope=0.0):
    """q [W/m^2] between HOT and COLD through L1 / k1 + R + L2 / k2, R = resistance (1 + slope (T_m - COLD)) at T_m =
    (HOT + COLD) / 2 + q (r2 - r1) / 2: the positive root of a q^2 + b q = HOT - COLD."""
    r1, r2 = (length / conductivity for length, conductivity in zip(LENGTHS, CONDUCTIVITIES))
    a = resistance * slope * 0.5 * (r2 - r1)
    b = r1 + r2 + resistance * (1.0 + slope * 0.5 * (HOT - COLD))
    return 2.0 * (HOT - COLD) / (b + math.sqrt(b * b + 4.0 * a * (HOT - COLD)))


def _phonon_law(inner, outer):
    return PHONON_COEFFICIENT * (inner ** 4 - outer ** 4)


def _steep_law(inner, outer):
    low, rise, centre = STEEP_R
    return (inner - outer) / (low + rise / (1.0 + math.exp(centre - 0.5 * (inner + outer))))


def _balanced_flux(ends, law):
    """q between `ends` through L1 / k1, a layer that carries law(T_in, T_out) and L2 / k2, by bisection."""
    r1, r2 = (length / conductivity for length, conductivity in zip(LENGTHS, CONDUCTIVITIES))
    hot, cold = ends
    low, high = 0.0, (hot - cold) / (r1 + r2)
    for _ in range(100):
        flux = 0.5 * (low + high)
        over = law(hot - flux * r1, cold + flux * r2) < flux
        low, high = (low, flux) if over else (flux, high)
    return 0.5 * (low + high)


def _law_text(coefficient=RESISTANCE):
    return f'{coefficient!r}*(1 + {SLOPE!r}*(T - {COLD!r}))'


# ---- heat_contact_layer_slabs: the feature on every mesh kind ----
def _slab_spec(kind, params, geometry=None, defaults=None, ends=(HOT, COLD)) -> ModelSpec:
    """slab_a (0 < x < L1, k1) on slab_b (k2) with a contact_layer of `params` on slab_a's outline, ends held; kind
    'box_2d' / 'box_3d' (tensor meshes) or an element mesh kind; geometry replaces slab_a."""
    three_d = kind in ('box_3d', TETRAHEDRON_MESH)
    tensor = kind in ('box_2d', 'box_3d')

    def slab(name, x0, x1):
        bounds = {'x0': x0, 'x1': x1, 'y0': 0.0, 'y1': HEIGHT}
        if three_d:
            bounds.update(z0=0.0, z1=DEPTH)
        return GeometrySpec(name, 'box' if three_d else 'rectangle', bounds)

    size = {'size_x': sum(LENGTHS), 'size_y': HEIGHT}
    if three_d:
        size['size_z'] = DEPTH
    meshes = (_tetrahedra_mesh(CELL) if kind == TETRAHEDRON_MESH
              else [MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=CELL)] if kind == TRIANGLE_MESH
              else [MeshSpec(name='boxes', mode='uniform', dx=CELL)])
    hot, cold = ends
    settings = {'T0': cold} if tensor else {'T0': cold, 'discretization': 'linear'}
    spec = ModelSpec(
        title=f'Self-test: two slabs across a contact layer ({kind})',
        domain=DomainSpec(**size),
        geometry=[geometry or slab('slab_a', 0.0, LENGTHS[0]), slab('slab_b', LENGTHS[0], sum(LENGTHS))],
        materials=[MaterialSpec(f'material_{name}', properties={'k': conductivity}, selection=[f'slab_{name}'])
                   for name, conductivity in zip('ab', CONDUCTIVITIES)],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings=settings, features=[
            FeatureSpec('hot_end', 'temperature', ['x_lo'], {'temperature': hot}),
            FeatureSpec('cold_end', 'temperature', ['x_hi'], {'temperature': cold}),
            FeatureSpec('contact', 'contact_layer', ['slab_a'], params)])],
        meshes=meshes,
        derived_values=[DerivedValueSpec('flow', 'heat_contact_heat_flow', operation='expression'),
                        DerivedValueSpec('jump', 'heat_contact_temperature_jump', operation='expression')],
        solver_defaults=defaults or SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY))
    return with_exact_cg(spec) if tensor else spec


_CONSTANT = {'specify': 'contact_resistance', 'R_c': RESISTANCE}
_FOLLOWING = {'specify': 'contact_resistance', 'R_c': _law_text()}
_PHONONS = {'specify': 'phonon_radiation', 'A_K': PHONON_COEFFICIENT}
_STEEP = {'specify': 'contact_resistance', 'R_c': '{!r} + {!r}/(1 + exp({!r} - T))'.format(*STEEP_R)}
_FILM = {'specify': 'film', 'thickness': 1e-5, 'k_film': f'1e-5/({_law_text()})'}
_SLAB_RUNS = {'box_2d': ('box_2d', _CONSTANT), 'box_2d_of_T': ('box_2d', _FOLLOWING), 'box_3d_film': ('box_3d', _FILM),
              'triangles_of_T': (TRIANGLE_MESH, _FOLLOWING), 'tetrahedra_of_T': (TETRAHEDRON_MESH, _FOLLOWING),
              'box_2d_phonons': ('box_2d', _PHONONS), 'triangles_phonons': (TRIANGLE_MESH, _PHONONS),
              'box_2d_steep': ('box_2d', _STEEP)}


def _check_slabs(results_by_name):
    """Heat flow and temperature jump of every run against the series resistance, the quadratic root or the root of the
    balance at the layer."""
    checks = SubChecks()
    for run, (kind, params) in _SLAB_RUNS.items():
        hot, cold = PHONON_ENDS if params is _PHONONS else (HOT, COLD)
        flux = (_balanced_flux(PHONON_ENDS, _phonon_law) if params is _PHONONS
                else _balanced_flux((HOT, COLD), _steep_law) if params is _STEEP
                else _series_flux(RESISTANCE, 0.0 if params is _CONSTANT else SLOPE))
        area = HEIGHT * (DEPTH if kind in ('box_3d', TETRAHEDRON_MESH) else 1.0)
        jump = hot - cold - flux * sum(length / k for length, k in zip(LENGTHS, CONDUCTIVITIES))
        derived = results_by_name[run].summary()['derived']
        checks.add_relative(f'{run}_flow', derived['flow'], flux * area, MODEL_TOLERANCE)
        checks.add_relative(f'{run}_jump', derived['jump'], jump, MODEL_TOLERANCE)
    return checks.result()


# ---- scripted solvers ----
def _heat(widths, conductivities, coordinates=None, linear_solver=None, **options):
    """HeatPhysics (T0 = COLD, float64, cpu) on padding-free cells of the given per-axis widths; conductivities: per
    axis a float or an array broadcasting to the grid."""
    from ...core.domain import Domain
    from ...core.domain3d import Domain3D
    from ...core.material_grid import MaterialGrid
    from ...core.mesh import NonUniformGrid2D
    from ...core.metric import CARTESIAN
    from .solver import HeatPhysics
    coordinates = coordinates or CARTESIAN
    if len(widths) == 3:
        domain = Domain3D.from_widths(*widths, {face: 0 for face in FACES_3D}, size_x=float(np.sum(widths[0])),
                                      size_y=float(np.sum(widths[1])), size_z=float(np.sum(widths[2])),
                                      coordinates=coordinates, backend='cpu')
    else:
        grid = NonUniformGrid2D(*widths, verbose=False)
        domain = Domain(grid, MaterialGrid(grid.nx, grid.ny, backend='cpu'), size_x=grid.size_x, size_y=grid.size_y,
                        non_uniform=True, npml_sides={face: 0 for face in FACES}, coordinates=coordinates,
                        backend='cpu')
    heat = HeatPhysics(domain, T0=COLD, tol=1e-13, max_iter=20000, linear_solver=linear_solver, **options)
    names = ('k_xx', 'k_yy', 'k_zz')[:len(widths)]
    for name, value in zip(names, conductivities):
        getattr(domain.materials, name)[...] = value
    heat.materials_changed(names)
    return heat


def _along(values, axis, ndim):
    return np.reshape(values, [-1 if other == axis else 1 for other in range(ndim)])


def _hold(heat, faces):
    from .boundaries import BCSide
    for face, value in faces.items():
        heat.set_face_bc(face, BCSide('dirichlet', value=value))


def _following_law():
    from .contact_layers import ContactLaw
    return ContactLaw(lambda temperature: 1.0 / (RESISTANCE * (1.0 + SLOPE * (temperature - COLD))), 'self-test law')


def _layered_heat(axis, cross_widths, along_widths=None, **options):
    """(heat, slab_a mask, cell centres along `axis`) of the two slabs stacked along `axis` on uneven cells."""
    ndim = len(cross_widths) + 1
    if along_widths is None:
        along_widths = np.concatenate((_geometric_widths(LENGTHS[0], 7, 1.2), _geometric_widths(LENGTHS[1], 9, 0.8)))
    widths = list(cross_widths)
    widths.insert(axis, along_widths)
    edges = np.concatenate(([0.0], np.cumsum(along_widths)))
    centres = 0.5 * (edges[:-1] + edges[1:])
    inside = _along(centres < LENGTHS[0], axis, ndim)
    heat = _heat(widths, (np.where(inside, *CONDUCTIVITIES),) * ndim, **options)
    return heat, np.broadcast_to(inside, tuple(len(values) for values in widths)).copy(), centres


def _check_volumes(_results):
    """Finite-volume layers: every cell temperature, the flow, jump and heat balance of slabs on uneven cells along x
    (2D) and z (3D); radial layers in a polar sector, a cylindrical sector and on a held axisymmetric core."""
    from ...core.metric import Coordinates
    checks = SubChecks()
    uneven = _geometric_widths(HEIGHT, 3, 1.4), _geometric_widths(DEPTH, 2, 0.7)
    flux = _series_flux(RESISTANCE)
    for label, axis, cross, area, faces in (
            ('x_2d', 0, uneven[:1], HEIGHT, ('x_lo', 'x_hi')),
            ('z_3d', 2, uneven, HEIGHT * DEPTH, ('z_lo', 'z_hi'))):
        heat, mask, centres = _layered_heat(axis, cross)
        _hold(heat, dict(zip(faces, (HOT, COLD))))
        handle = heat.add_contact_layer([mask], 1.0 / RESISTANCE)
        heat.step(0.0, math.inf)
        rise = np.where(centres < LENGTHS[0], HOT - COLD - flux * centres / CONDUCTIVITIES[0],
                        flux * (sum(LENGTHS) - centres) / CONDUCTIVITIES[1])
        error = np.max(np.abs(heat.system.unknown2d - _along(rise, axis, mask.ndim))) / (HOT - COLD)
        checks.add_error(f'{label}_temperature', error, SCRIPT_TOLERANCE)
        flow, jump = heat.contact_layer_totals(handle)
        checks.add_relative(f'{label}_flow', flow, flux * area, SCRIPT_TOLERANCE)
        checks.add_relative(f'{label}_jump', jump, flux * RESISTANCE, SCRIPT_TOLERANCE)
        balance = heat.conservation_records()[0]
        checks.add_error(f'{label}_balance', balance.get('residual', math.nan), SCRIPT_TOLERANCE)
        rim = {f"{'xyz'[other]}_{end}" for other in range(mask.ndim) if other != axis for end in ('lo', 'hi')}
        checks.add(f'{label}_reached_faces', heat.contact_layer_reached_faces(handle) == rim)
    inner, middle, outer = RADII
    radial = np.full(RADIAL_CELLS, (outer - inner) / RADIAL_CELLS)
    radius = inner + (np.arange(RADIAL_CELLS) + 0.5) * radial[0]
    sector = Coordinates('polar', radius_min=inner, angle_min=0.1)
    chain = (math.log(middle / inner) / CONDUCTIVITIES[0] + RESISTANCE / middle
             + math.log(outer / middle) / CONDUCTIVITIES[1])
    for label, cross, length in (('polar_2d', [np.full(2, 0.5 * SECTOR)], 1.0),
                                 ('cylindrical_3d', [np.full(2, 0.5 * SECTOR), uneven[1]], DEPTH)):
        ndim = 1 + len(cross)
        inside = _along(radius < middle, 0, ndim)
        heat = _heat([radial, *cross], (np.where(inside, *CONDUCTIVITIES),) * ndim, sector)
        _hold(heat, {'x_lo': HOT, 'x_hi': COLD})
        handle = heat.add_contact_layer([np.broadcast_to(inside, heat.system.window_shape).copy()], 1.0 / RESISTANCE)
        heat.step(0.0, math.inf)
        flow, jump = heat.contact_layer_totals(handle)
        checks.add_relative(f'{label}_flow', flow, (HOT - COLD) * SECTOR * length / chain, RADIAL_TOLERANCE)
        checks.add_relative(f'{label}_jump', jump, flow * RESISTANCE / (SECTOR * middle * length), SCRIPT_TOLERANCE)
    radial = np.full(RADIAL_CELLS, outer / RADIAL_CELLS)
    core = np.zeros((RADIAL_CELLS, 2), dtype=bool)
    core[(np.arange(RADIAL_CELLS) + 0.5) * radial[0] < inner] = True
    heat = _heat([radial, np.full(2, 0.5 * HEIGHT)], (CONDUCTIVITIES[0],) * 2, axisymmetric=True)
    heat.add_fixed_temperature(core, HOT)
    _hold(heat, {'x_hi': COLD})
    handle = heat.add_contact_layer([core], 1.0 / RESISTANCE)
    heat.step(0.0, math.inf)
    flow, jump = heat.contact_layer_totals(handle)
    chain = RESISTANCE / inner + math.log(outer / inner) / CONDUCTIVITIES[0]
    expected = 2.0 * math.pi * HEIGHT * (HOT - COLD) / chain
    checks.add_relative('held_core_flow', flow, expected, RADIAL_TOLERANCE)
    checks.add_relative('held_core_jump', jump, flow * RESISTANCE / (2.0 * math.pi * inner * HEIGHT), SCRIPT_TOLERANCE)
    return checks.result()


# ---- heat_contact_layer_decay ----
def _slowest_rate():
    """Slowest non-zero decay rate [1/s] of the insulated pair: T_1 = cos(b1 x), T_2 ~ cos(b2 (L - x)), b_i = sqrt(rate
    C_i / k_i); equal flux and jump q R give 1 / (k1 b1 tan b1 L1) + 1 / (k2 b2 tan b2 L2) = R, falling from +inf at
    0 to -inf at the first pole."""
    def excess(rate):
        total = -RESISTANCE
        for length, conductivity, capacity in zip(LENGTHS, CONDUCTIVITIES, CAPACITIES):
            wavenumber = math.sqrt(rate * capacity / conductivity)
            total += 1.0 / (conductivity * wavenumber * math.tan(wavenumber * length))
        return total
    low, high = 0.0, min((math.pi / length) ** 2 * conductivity / capacity
                         for length, conductivity, capacity in zip(LENGTHS, CONDUCTIVITIES, CAPACITIES))
    for _ in range(100):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if excess(middle) > 0.0 else (low, middle)
    return 0.5 * (low + high)


def _transient_slabs(time_step):
    along = np.concatenate([np.full(count, length / count) for count, length in zip(DECAY_CELLS, LENGTHS)])
    heat, mask, centres = _layered_heat(0, [np.full(2, 0.5 * HEIGHT)], along, time_mode='transient',
                                        time_step=time_step)
    heat.domain.materials.rho[...] = 1000.0
    heat.domain.materials.cp[...] = np.where(mask, *(capacity / 1000.0 for capacity in CAPACITIES))
    heat.materials_changed(('rho', 'cp'))
    return heat, mask, centres


def _check_decay(_results):
    """The implicit-Euler ratio of the slowest mode over the last step -> its rate (ratio = 1 / (1 + rate dt) exactly);
    long steps with R(T) lagged at the step start reach the steady closed form; phonon radiation across the layer keeps
    the heat content."""
    from ...core.backend import to_host
    from .contact_layers import PhononRadiationLaw
    checks = SubChecks()
    heat, mask, centres = _transient_slabs(DECAY_STEP)
    heat.add_contact_layer([mask], 1.0 / RESISTANCE)
    rate = _slowest_rate()
    first, second = (math.sqrt(rate * capacity / conductivity)
                     for capacity, conductivity in zip(CAPACITIES, CONDUCTIVITIES))
    amplitude = -(CONDUCTIVITIES[0] * first * math.sin(first * LENGTHS[0])
                  / (CONDUCTIVITIES[1] * second * math.sin(second * LENGTHS[1])))
    mode = np.where(centres < LENGTHS[0], np.cos(first * centres),
                    amplitude * np.cos(second * (sum(LENGTHS) - centres)))
    heat.set_initial_temperature(np.ones_like(mask), COLD + 50.0 * np.broadcast_to(mode[:, None], mask.shape))
    spans = []
    for step in range(DECAY_STEPS):
        heat.step(step * DECAY_STEP, DECAY_STEP)
        rise = heat.system.unknown2d
        spans.append(float(rise[0, 0] - rise[-1, 0]))   # the uniform mode (heat content) drops out
    checks.add_relative('decay_rate', (spans[-2] / spans[-1] - 1.0) / DECAY_STEP, rate, DECAY_TOLERANCE)

    heat, mask, _ = _transient_slabs(1e4)
    _hold(heat, {'x_lo': HOT, 'x_hi': COLD})
    handle = heat.add_contact_layer([mask], _following_law())
    for step in range(15):
        heat.step(step * 1e4, 1e4)
    checks.add_relative('lagged_law_limit', heat.contact_layer_totals(handle)[0],
                        _series_flux(RESISTANCE, SLOPE) * HEIGHT, MODEL_TOLERANCE)

    heat, mask, _ = _transient_slabs(1.0)   # insulated, phonon radiation: h lags, the heat content does not change
    heat.add_contact_layer([mask], PhononRadiationLaw(1e-6, 'self-test law'))
    heat.set_initial_temperature(np.ones_like(mask), np.where(mask, HOT, COLD))
    content = np.where(mask, *CAPACITIES) * to_host(heat.system.cell_area)
    stored, steps = (HOT - COLD) * np.sum(content[mask]), []
    for step in range(4):
        heat.step(step, 1.0)
        steps.append(np.sum(content * heat.system.unknown2d))
    warmed = np.sum(np.where(mask, 0.0, content * heat.system.unknown2d))
    checks.add_bound('phonons_cross', warmed, 0.1 * stored, at_least=True)
    checks.add_error('phonon_heat_content', max(abs(value / stored - 1.0) for value in steps), MODEL_TOLERANCE)
    return checks.result()


# ---- heat_contact_layer_operator ----
def _blocks(shape):
    """An L of two touching blocks, one bool mask each."""
    masks = np.zeros((2, *shape), dtype=bool)
    masks[(0, slice(1, 4), slice(1, 3))] = True
    masks[(1, slice(1, 2), slice(3, 5))] = True
    if len(shape) == 3:
        masks[..., -2:] = False
    return list(masks)


def _expected_operator(widths, conductivity, members, resistance):
    """Dense operator: per interior face A / (d_l / (2 k_l) + R + d_u / (2 k_u)), R on faces a member has one side of;
    x_lo held through its half cells."""
    shape = tuple(len(values) for values in widths)
    ndim, index = len(shape), np.arange(math.prod(shape)).reshape(shape)
    matrix = np.zeros((index.size, index.size))
    for axis in range(ndim):
        area = np.ones(shape)
        for other in range(ndim):
            if other != axis:
                area = area * _along(widths[other], other, ndim)
        half = np.broadcast_to(_along(widths[axis], axis, ndim), shape) / (2.0 * conductivity[axis])
        lower, upper = (tuple(part if other == axis else slice(None) for other in range(ndim))
                        for part in (slice(0, -1), slice(1, None)))
        layer = np.any([member[lower] != member[upper] for member in members], axis=0)
        conductance = (area[lower] / (half[lower] + half[upper] + resistance * layer)).ravel()
        i, j = index[lower].ravel(), index[upper].ravel()
        for row, column, sign in ((i, j, -1.0), (j, i, -1.0), (i, i, 1.0), (j, j, 1.0)):
            np.add.at(matrix, (row, column), sign * conductance)
        if axis == 0:
            matrix[index[0].ravel(), index[0].ravel()] += (area[0] / half[0]).ravel()
    return matrix


def _check_operator(_results):
    """Assembled entries and symmetry on random widths and orthotropic conductivities; multigrid-PCG against a direct
    solve of the same system."""
    import scipy.sparse.linalg
    from ...solvers.pcg import PCGSolver
    checks = SubChecks()
    rng = np.random.default_rng(5)
    for shape in ((7, 6), (5, 6, 4)):
        label = f'{len(shape)}d'
        widths = [rng.uniform(0.5, 2.0, size=count) for count in shape]
        heat = _heat(widths, [rng.uniform(0.2, 5.0, size=shape) for _ in shape])
        _hold(heat, {'x_lo': COLD})
        members = _blocks(shape)
        heat.add_contact_layer(members, 0.5)
        heat.rebuild_operator()
        matrix = heat.system.A_solve.toarray()
        conductivity = [np.asarray(getattr(heat.domain.materials, name), dtype=np.float64)
                        for name in ('k_xx', 'k_yy', 'k_zz')[:len(shape)]]
        used_widths = [np.asarray(values, dtype=np.float64) for values in heat.domain.cell_widths()]
        expected = _expected_operator(used_widths, conductivity, members, 2.0)
        scale = np.max(np.abs(expected))
        checks.add_error(f'{label}_entries', np.max(np.abs(matrix - expected)) / scale, SCRIPT_TOLERANCE)
        checks.add_error(f'{label}_symmetry', np.max(np.abs(matrix - matrix.T)) / scale, 1e-14)
    solver = PCGSolver(tolerance=1e-12, max_iterations=2000, backend='cpu', preconditioner='multigrid')
    heat = _heat([np.ones(count) for count in MULTIGRID_SHAPE], (rng.uniform(0.5, 2.0, size=MULTIGRID_SHAPE),) * 2,
                 linear_solver=solver)
    _hold(heat, {'x_lo': HOT, 'x_hi': COLD})
    block = np.zeros(MULTIGRID_SHAPE, dtype=bool)
    block[13:46, 9:40] = True   # odd sizes: the layer cannot follow the aggregates
    heat.add_contact_layer([block], 0.02)   # 50 cells of k = 1
    heat.step(0.0, math.inf)
    system = heat.system
    reference = scipy.sparse.linalg.spsolve(system.A_solve.tocsc(), np.asarray(system.rhs_offset).ravel())
    error = np.max(np.abs(np.asarray(system.unknown2d).ravel() - reference)) / (HOT - COLD)
    checks.add_error('multigrid_field', error, MULTIGRID_TOLERANCE, iterations=int(solver.last_iters))
    hierarchy = solver._multigrid
    checks.add('multigrid_levels', hierarchy is not None and hierarchy.n_levels >= 2)
    return checks.result()


# ---- heat_contact_layer_refusals ----
def _check_refusals(_results):
    """Run errors of the scripted solver, the staircase factor, and the validation errors of the feature."""
    from ...core.metric import Coordinates
    from ...model.schema import get_registry
    from ...model.validate import validate
    from .contact_layers import ContactLaw, PhononRadiationLaw
    from .definition_contact_layers import staircase_factor
    checks = SubChecks()
    shape = (6, 6)
    cells = [np.ones(count) for count in shape]
    first, second = _blocks(shape)

    def assembled(conductivity=1.0, h=1.0, k_xy=None):
        heat = _heat(cells, (conductivity,) * 2)
        _hold(heat, {'x_lo': COLD})
        heat.add_contact_layer([first], h)
        if k_xy is not None:
            heat.domain.materials.k_xy[...] = k_xy
            heat.materials_changed(('k_xy',))
        heat.rebuild_operator()

    def twice():
        heat = _heat(cells, (1.0, 1.0))
        heat.add_contact_layer([first], 1.0)
        heat.add_contact_layer([second], 1.0)

    def seam():
        ring = Coordinates('polar', radius_min=1.0, angle_wrap='periodic')
        heat = _heat([np.ones(3), np.full(8, 0.25 * math.pi)], (1.0, 1.0), ring)
        half = np.zeros((3, 8), dtype=bool)
        half[:, :4] = True
        heat.add_contact_layer([half], 1.0)

    def drained():   # more heat drawn out of the block than radiates into it: no steady state with T > 0
        heat = _heat(cells, (1.0, 1.0))
        _hold(heat, {'x_lo': COLD})
        heat.add_contact_layer([first], PhononRadiationLaw(1e-12, 'drained'))
        heat.add_heat_source(first, -1.0)
        heat.step(0.0, math.inf)

    def jumping(solved_again):   # the good contact warms the interface past the jump, the bad one cools it below
        heat, mask, _ = _layered_heat(0, (np.full(1, HEIGHT),))
        _hold(heat, {'x_lo': HOT, 'x_hi': COLD})
        heat.add_contact_layer([mask], ContactLaw(lambda temperature: np.where(temperature > STEEP_R[2], 100.0, 1e5),
                                                  'jumping'))
        heat.solved_again = solved_again
        heat.step(0.0, math.inf)
        return heat

    def rising():   # R = exp(T - T0): every kelvin of the heated block takes e times the jump
        heat = _heat(cells, (1.0, 1.0))
        _hold(heat, {'x_lo': COLD})
        heat.add_contact_layer([second], ContactLaw(lambda temperature: np.exp(COLD - temperature), 'rising'))
        heat.add_heat_source(second, 3.0)
        heat.step(0.0, math.inf)

    def ring_order():
        _heat(cells, (1.0, 1.0), axisymmetric=True, azimuthal_order=1).add_contact_layer([first], _following_law())

    for label, h in (('zero', 0.0), ('negative', -1.0), ('infinite', math.inf)):   # infinite h: R = 0
        checks.add_raises(f'conductance_{label}', lambda h=h: assembled(h=h))
    checks.add_raises('no_interface', lambda: _heat(cells, (1.0, 1.0)).add_contact_layer([np.ones(shape, bool)], 1.0))
    checks.add_raises('not_conducting', lambda: assembled(np.where(first, 1.0, 0.0)))
    checks.add_raises('shared_faces', twice)
    checks.add_raises('cross_term', lambda: assembled(k_xy=0.1), NotImplementedError)
    checks.add_raises('wrap_seam', seam, NotImplementedError)
    checks.add_raises('law_at_an_order', ring_order)
    vanishing = ContactLaw(lambda temperature: temperature - COLD, 'zero at T0')
    checks.add_raises('phonons_without_steady_state', drained, RuntimeError)
    checks.add_raises('jump_without_steady_state', lambda: jumping(False), RuntimeError)
    checks.add_raises('unsettled_told_later', jumping(True).check_settled, RuntimeError)
    checks.add_raises('resistance_runs_away', rising, RuntimeError)
    checks.add_raises('law_leaves_range', lambda: assembled(h=vanishing), RuntimeError)

    uneven = [_geometric_widths(1.0, 40, 1.05), _geometric_widths(1.0, 30, 0.95)]
    box = np.zeros((40, 30), dtype=bool)
    box[5:20, 7:21] = True
    checks.add_relative('box_factor', staircase_factor(box, uneven, np), 1.0, 1e-6)
    x, y = np.ogrid[-32:32, -32:32]
    disc = (x + 0.5) ** 2 + (y + 0.5) ** 2 < 24.0 ** 2
    checks.add_relative('disc_factor', staircase_factor(disc, [np.ones(64)] * 2, np), 4.0 / math.pi,
                        STAIRCASE_TOLERANCE)

    registry = get_registry()
    circle = GeometrySpec('slab_a', 'circle', {'cx': 1e-3, 'cy': 0.5 * HEIGHT, 'r': 0.4e-3})
    specs = {
        'clean': (_slab_spec('box_2d', _FOLLOWING), None),
        'staircase': (_slab_spec('box_2d', _CONSTANT, geometry=circle), 'staircase'),
        'circle_on_triangles': (_slab_spec(TRIANGLE_MESH, _CONSTANT, geometry=circle), None),
        'time': (_slab_spec('box_2d', {'R_c': f'{RESISTANCE!r}*(1 + t)'}), 'interface temperature'),
        'not_positive': (_slab_spec('box_2d', {'R_c': f'{RESISTANCE!r}*(T - {COLD!r})'}), 'finite and > 0'),
        'conformal': (_slab_spec('box_2d', _CONSTANT, defaults=SolverDefaultsSpec(
            backend='cpu', conformal_boundaries=True)), 'conformal_boundaries')}
    for label, (spec, text) in specs.items():
        messages = [issue.message for issue in validate(spec, registry)
                    if issue.level == 'error' and tuple(issue.path) == ('feature', PHYSICS_NAME, 'contact')]
        checks.add(f'validation_{label}', any(text in message for message in messages) if text else not messages,
                   messages)
    return checks.result()


CONTACT_LAYER_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_contact_layer_slabs', label='Heat: two slabs across a contact layer, constant and R(T), every mesh',
        description=('Two slabs in series (L / k = 1e-3 and 6e-3 m^2 K/W, ends at '
                     f'{HOT:g} and {COLD:g} K) across a contact_layer: R = {RESISTANCE:g} m^2 K/W constant (boxes 2D: '
                     f'q = dT / (L1 / k1 + R + L2 / k2)) and R (1 + {SLOPE:g} (T - {COLD:g})) of the mean interface '
                     'temperature (boxes 2D, as a film k(T) in 3D, linear triangles and tetrahedra), where q is the '
                     f'root of a quadratic; phonon radiation A_K = {PHONON_COEFFICIENT:g} W/(m^2 K^4) between ends at '
                     f'{PHONON_ENDS[0]:g} and {PHONON_ENDS[1]:g} K (boxes, triangles) and a resistance that rises '
                     f'from {STEEP_R[0]:g} to {STEEP_R[1]:g} m^2 K/W within a few K (boxes) against the root of the '
                     'balance at the layer. Heat flow and jump are exact on every mesh; the Newton rounds stop at 1e-7 '
                     f'of T. Tolerance {MODEL_TOLERANCE:g} (relative).'),
        specs=lambda: {run: _slab_spec(*settings, ends=PHONON_ENDS if settings[1] is _PHONONS else (HOT, COLD))
                       for run, settings in _SLAB_RUNS.items()}, check=_check_slabs),
    SelfTestCase(
        name='heat_contact_layer_volumes', label='Heat: contact layers on uneven and curvilinear box cells',
        description=('Scripted steady HeatPhysics on the cpu: the two slabs along x (2D) and z (3D) on geometrically '
                     'graded cells, every cell temperature, the flow, the jump and the heat balance (exact, tolerance '
                     f'{SCRIPT_TOLERANCE:g}); a layer between two rings of a polar and of a cylindrical sector and on '
                     'a held axisymmetric core against Q = dT / (sum ln(b / a) / k + R / r) x angle ('
                     f'{RADIAL_CELLS} cells, second order, tolerance {RADIAL_TOLERANCE:g}).'),
        specs=no_runs, check=_check_volumes),
    SelfTestCase(
        name='heat_contact_layer_decay', label='Heat: decay rate of two slabs across a contact layer',
        description=('Insulated two-slab strip on the cpu, implicit Euler from the slowest mode: the ratio of the last '
                     'two steps gives its rate exactly for any step, against the root of 1 / (k1 b1 tan b1 L1) + 1 / '
                     f'(k2 b2 tan b2 L2) = R (tolerance {DECAY_TOLERANCE:g}, second order in the cell). Long steps '
                     'with held ends and R(T) taken at the step start end at the steady closed form ('
                     f'{MODEL_TOLERANCE:g}). Phonon radiation across the insulated pair keeps the heat content ('
                     f'{MODEL_TOLERANCE:g}).'),
        specs=no_runs, check=_check_decay),
    SelfTestCase(
        name='heat_contact_layer_operator', label='Heat: assembled contact-layer operator and multigrid',
        description=('Random cell widths and orthotropic conductivities in 2D and 3D with a layer around two touching '
                     'blocks: every entry of the assembled matrix against A / (d1 / (2 k1) + R + d2 / (2 k2)) built '
                     'independently, and its symmetry; then a multigrid-preconditioned solve on '
                     f'{MULTIGRID_SHAPE[0]} x {MULTIGRID_SHAPE[1]} cells around a strongly resisting block against '
                     f'SuperLU of the same matrix. Tolerances {SCRIPT_TOLERANCE:g} and {MULTIGRID_TOLERANCE:g}.'),
        specs=no_runs, check=_check_operator),
    SelfTestCase(
        name='heat_contact_layer_refusals', label='Heat: refused contact layers',
        description=('No model run: errors of R <= 0 and R = 0, a selection without an interface or beside k = 0, two '
                     'layers on one face, k_xy, the seam of an angle wrap, R(T) at an azimuthal order or leaving '
                     'R > 0, a block that phonon radiation cannot keep above 0 K, a resistance that jumps or runs away '
                     '(no steady state; where a loop solves again, told at its end); the staircase factor of a box (1) '
                     f'and a disc (4 / pi within {STAIRCASE_TOLERANCE:g}); the validation errors of a circle, of R(t), '
                     'of R(T0) = 0 and of conformal_boundaries on box grids, and none on clean models.'),
        specs=no_runs, check=_check_refusals),
)
