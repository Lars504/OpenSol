"""Self-tests of filled_volume through the models: a plate with one hole full of helium as an outline and in 3D, the open and
the filled state of one hole against their limits, refusals, and light that feels the helium in a hole."""
# Plate of radius b and thickness H with a hole of radius a in the middle, films on both faces but not on the rim: they meet
# only through the hole. Limits of the hole (filling.py): a film d on flat faces fills it for -alpha / d^3 > mu_c, a filled
# one empties for rho alpha a / (2 sigma d^3) > 0.9.
# Light: d omega = -(omega / 2) (eps_h - eps_a) int_hole eps0 |E|^2 dV / U; N photons push wave k by 2 N g_k x_k / Omega_k and
# shift the light by -2 N sum g_k^2 / Omega_k, on the free surfaces of the hole as on the film.
import math

import numpy as np

from ...core.constants import K_B, TETRAHEDRON_MESH
from ...model.schema import OPTOMECHANICS_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, PhysicsSpec,
                           RefinementSpec, StudySpec)
from .selftests import (_ALPHA, _FLAT, _FRACTION, _OUTLINE, _PHYSICS, _RHO, _SIGMA, _TABLE, _add_equipartition, _column,
                        _film, _modes_study, _spec, _triangles)

_SURFACE = 'superfluid_film_3d'            # = definition_common.SURFACE_TYPE_NAME (selftests never import definitions)
_NM = 1e-9
_HOLE, _PLATE, _HEIGHT, _FILM = 100e-9, 300e-9, 150e-9, 8e-9


def _fill(*selection):
    return FeatureSpec('full', 'filled_volume', list(selection))


def _rest():
    return FeatureSpec('rest', 'film_table')


# ---- superfluid_film_filled_plate: outline of order 0 and 2 against a quarter in 3D (even about both cuts: orders 0, 2). The
# flow gathers at the rim of the hole: frequencies fall towards the same limit on both meshes, on these to 0.1 and 0.4 %
_PLATE_TOLERANCE = 5e-3


def _plate_outline(order, count):
    size = 1.2 * _PLATE
    low = 0.5 * (size - _HEIGHT)
    return _spec(
        f'plate with a filled hole (r, z), order {order}', DomainSpec(size_x=size, size_y=size), _triangles(10 * _NM), _OUTLINE,
        {'azimuthal_order': order, 'mean_thickness': _FILM},
        [_film('plate', coat_side=False), _fill('column'), FeatureSpec(_TABLE, 'resonance_table'), _rest()],
        _modes_study(count),
        [GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': low, 'x1': _PLATE, 'y1': low + _HEIGHT}),
         GeometrySpec('column', 'rectangle', {'x0': 0.0, 'y0': low, 'x1': _HOLE, 'y1': low + _HEIGHT})],
        [MaterialSpec('vacuum', selection=['column'])])


def _plate_solid(count):
    size, height = 1.2 * _PLATE, 2.0 * _HEIGHT
    low = 0.5 * _HEIGHT
    ends = {'z0': low, 'z1': low + _HEIGHT}
    mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=70 * _NM, max_ratio=1.5, mesher='gmsh',
                    geometry_order=2, refinements=[RefinementSpec('plate', 35 * _NM), RefinementSpec('column', 20 * _NM)])
    faces = {'coated_faces': 'direction', 'direction_angle': 10.0}
    under = _film('plate', direction_z=-1.0, **faces)
    under.name = 'underside'
    return _spec(
        'quarter of a plate with a filled hole (3D)', DomainSpec(size_x=size, size_y=size, size_z=height), mesh, _SURFACE,
        {'mean_thickness': _FILM},
        [_film('plate', direction_z=1.0, **faces), under, _fill('column'), FeatureSpec(_TABLE, 'resonance_table'), _rest(),
         FeatureSpec('surface', 'film_surface')],
        _modes_study(count),
        [GeometrySpec('plate', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': _PLATE, **ends}),
         GeometrySpec('column', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': _HOLE, **ends})],
        [MaterialSpec('vacuum', selection=['column'])])


def _plate_specs():
    from ...fem.gmsh_io import find_gmsh
    specs = {'m0': _plate_outline(0, 2), 'm2': _plate_outline(2, 2)}
    if find_gmsh() is not None:
        specs['quarter'] = _plate_solid(4)
    for spec in specs.values():
        spec.derived_values = [DerivedValueSpec(name, f'{_PHYSICS}_{name}') for name in ('bulk_volume', 'mouth_slope')]
    return specs


def _check_plate(results_by_name):
    checks = SubChecks()
    column, coated = math.pi * _HOLE ** 2 * _HEIGHT, 2.0 * math.pi * (_PLATE ** 2 - _HOLE ** 2)
    expected = np.sort(np.concatenate([_column(results_by_name[name], 'frequency') for name in ('m0', 'm2')]))
    for name, share, tolerance in (('m0', 1.0, 1e-9), ('m2', 1.0, 1e-9), ('quarter', 0.25, 2e-3)):
        if name not in results_by_name:
            checks.add('quarter_skipped', True, 'gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)')
            continue
        results = results_by_name[name]
        derived = results.summary()['derived']
        checks.add(f'{name}_one_film', len(_column(results, 'part', 'rest')) == 1)
        checks.add_relative(f'{name}_area', _column(results, 'area', 'rest')[0], share * coated, tolerance)
        checks.add_relative(f'{name}_bulk_volume', float(derived['bulk_volume']), share * column, tolerance)
        slope = -_RHO * _column(results, 'chemical_potential', 'rest')[0] * _HOLE / (2.0 * _SIGMA)
        checks.add_relative(f'{name}_mouth_slope', float(derived['mouth_slope']), slope, max(tolerance, 1e-6))
        _add_equipartition(checks, name, results)
    if 'quarter' in results_by_name:
        found = np.sort(_column(results_by_name['quarter'], 'frequency'))
        checks.add_error('frequency', float(np.abs(found / expected - 1.0).max()), _PLATE_TOLERANCE, found=found.tolist(),
                         expected=expected.tolist())
        surface = results_by_name['quarter'].result(_PHYSICS, 'surface')['series']
        below = surface['thickness'] - _FILM
        free = surface['free_surface'] > 0.0
        checks.add_bound('meniscus_sinks', float(below[free].max()) / _NM, 0.0)
    return checks.result()


# ---- superfluid_film_filled_states (no runs): one drawing, open or filled, thin or thick film; refusals
_TEMPERATURE, _FACETS = 0.5, 8
_STATE_HEIGHT = 1e-6                       # long: an open hole then fills at the limit of an endless one


def _pressure(thickness):
    """Filling of the gas pressure that gives a flat face `thickness` [m]: mu_0 = (k T / m) ln(p / p_sat) = -alpha / d^3."""
    from .laws import HELIUM_4_MASS
    from .solver import PRESSURE_RATIO, Filling
    return Filling(PRESSURE_RATIO, math.exp(-_ALPHA / thickness ** 3 * HELIUM_4_MASS / (K_B * _TEMPERATURE)))


def _hole_film(thickness, *, filled=True, top=0.0, column_solid=False, helium=False, volume=None,
               branch=False, setting=None):
    """The solver of a plate (r < 3 a) with a hole, at the gas pressure that gives a flat face `thickness` [m], or with a
    total volume [m^3]; top: [m] the helium ends above the plate; branch: a level channel joins the hole to a ring slot
    (2 a < r < 2.25 a) that opens on the upper face; setting: f(solver) before finalize."""
    from ...fem.domain import TriangleDomain
    from .selftests_filling import _rectangles
    from .solver import ALPHA_ARRAY, VOLUME, Filling, HeliumState
    from .solver_outline import AxisymmetricFilmPhysics
    amount = _pressure(thickness) if volume is None else Filling(VOLUME, volume)
    step = _HOLE / 4.0
    levels = np.concatenate([[-0.2e-6], np.linspace(0.0, _STATE_HEIGHT, 21), [_STATE_HEIGHT + step, _STATE_HEIGHT + 0.2e-6]])
    mesh = _rectangles(np.linspace(0.0, _PLATE, 13), levels)
    r, z = mesh.points[mesh.triangles].mean(axis=1).T
    inside = (z > 0.0) & (z < _STATE_HEIGHT)
    column = (r < _HOLE) & (z > 0.0) & (z < _STATE_HEIGHT + top)
    if branch:
        column |= (np.abs(z - 0.5 * _STATE_HEIGHT) < 0.1e-6) & (r < 2.25 * _HOLE)
        column |= (r > 2.0 * _HOLE) & (r < 2.25 * _HOLE) & (z > 0.5 * _STATE_HEIGHT) & (z < _STATE_HEIGHT)
    domain = TriangleDomain(mesh, backend='cpu')
    domain.materials.add_property(ALPHA_ARRAY)
    film = AxisymmetricFilmPhysics(
        domain, filling=amount, helium=HeliumState(_TEMPERATURE, _RHO, _SIGMA,
                                                   lambda local: np.full(np.shape(local), _FRACTION)))
    film.add_region('coating', inside if column_solid else inside & ~column if filled else inside & (r > _HOLE), _ALPHA)
    if helium:
        film.helium_regions = [('helium_4', column)]
    if filled:
        film.add_filled('full', column)
    if setting is not None:
        setting(film)
    film.finalize()
    film.step()
    return film


def _round_hole_on_facets(thickness):
    """The 3D solver of a quarter ring (hole radius a, 8 flat facets) with films on both faces and in the open hole."""
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    from .solver import ALPHA_ARRAY, MEAN_THICKNESS, Filling, HeliumState
    from .solver_surface import SurfaceFilmPhysics
    grid = structured_box_mesh(np.array([0.5, 1.0, 1.5, 2.0]) * _HOLE, np.linspace(0.0, 0.5 * math.pi, _FACETS + 1),
                               np.linspace(-1.0, 5.0, 7) * _HOLE)
    radius, angle, z = grid.points.T
    mesh = build_tetrahedron_mesh(np.stack([radius * np.cos(angle), radius * np.sin(angle), z], axis=1), grid.tets)
    r, _, height = grid.points[grid.tets].mean(axis=1).T
    domain = TetrahedronDomain(mesh, backend='cpu')
    domain.materials.add_property(ALPHA_ARRAY)
    film = SurfaceFilmPhysics(domain, filling=Filling(MEAN_THICKNESS, thickness),
                              helium=HeliumState(_TEMPERATURE, _RHO, _SIGMA, lambda local: np.full(np.shape(local), _FRACTION)))
    film.add_region('coating', (r > _HOLE) & (height > 0.0) & (height < 4.0 * _HOLE), _ALPHA)
    film.finalize()
    film.step()
    return film


def _refused(checks, name, text, call) -> None:
    """call raises an error whose message holds `text`."""
    try:
        call()
    except (ValueError, RuntimeError) as error:
        checks.add(name, text in str(error), str(error))
        return
    checks.add(name, False, 'no error')


def _check_states(results_by_name):
    from ...model.validate import validate
    from .filling import faceted_bends
    from .optomechanics import film_mode_weights
    checks = SubChecks()
    warned = {}
    for name, filled in (('open', False), ('full', True)):              # 4.2 nm: between the limits 3.9 and 4.5 nm
        film = _hole_film(4.2 * _NM, filled=filled)
        warned[name] = ' | '.join(film.runtime_warnings)
        checks.add(f'{name}_two_states', 'both states' in warned[name], warned[name])
    checks.add('steep_meniscus', 'slope of 0.' in warned['full'], warned['full'])
    checks.add_relative('bulk_volume', film.bulk_volume, math.pi * _HOLE ** 2 * _STATE_HEIGHT, 1e-9)
    thick = _hole_film(10.0 * _NM)
    checks.add('thick_quiet', not thick.runtime_warnings, list(thick.runtime_warnings))
    held = float(thick.profile.volume.sum())
    same = _hole_film(None, volume=held + thick.bulk_volume)
    checks.add_error('total_volume', float(np.abs(same.profile.thickness - thick.profile.thickness).max()) / _NM, 1e-6)
    thick.solve_eigenfrequencies(1)                                     # energies: equal shares, helium in the hole included
    sums = [float(film_mode_weights(thick, 1, weighting)[1].sum()) for weighting in ('kinetic', 'strain')]
    checks.add_relative('bath_weights', sums[0], sums[1], 1e-7)
    inside = thick.filled_mask
    speed, potential = thick.grid_field('film_velocity_abs'), thick.grid_field('film_potential_im')
    checks.add('flow_shown_inside', bool((speed[inside] > 0.0).all() and np.abs(potential[inside]).max() > 0.0))
    forked = _hole_film(10.0 * _NM, branch=True)     # one volume with three mouths: A / P = a / 2, a / 2, a / 8
    pull = _RHO * _ALPHA / (_SIGMA * (10.0 * _NM) ** 3)
    slopes = np.sort(forked.mouth_slopes) / (pull * _HOLE * np.array([0.125, 0.5, 0.5]))
    checks.add_error('three_mouths', float(np.abs(slopes - 1.0).max()), 1e-9)
    forked.solve_eigenfrequencies(3)
    checks.add('three_mouths_one_part', len(forked.filled.volumes) == 1 and forked.static_space.n_components == 1)
    checks.add_error('three_mouths_energy', max(mode.equipartition_error for mode in forked.eigen_solve.modes), 1e-7)
    facets = _round_hole_on_facets(4.0 * _NM)
    labels, bends = faceted_bends(facets.static_space)                  # n facets of a quarter meet at n - 1 edges
    chord = 2.0 * _HOLE * math.sin(0.25 * math.pi / _FACETS)
    checks.add_relative('curvature_of_facets', bends.max(), 0.5 * math.pi * (1.0 - 1.0 / _FACETS) / (_FACETS * chord), 1e-6,
                        patches=len(bends))          # arccos of nearly equal normals: 1e-8 each
    checks.add('facets_warn', any('geometry_order' in text for text in facets.runtime_warnings), list(facets.runtime_warnings))
    _refused(checks, 'facets_fill', 'geometry_order', lambda: _round_hole_on_facets(8.0 * _NM))
    _refused(checks, 'open_hole_fills', 'filled_volume', lambda: _hole_film(5.5 * _NM, filled=False))
    _refused(checks, 'filled_hole_empties', 'empties below a film of 3.91', lambda: _hole_film(3.6 * _NM))
    _refused(checks, 'too_little_helium', 'filled volumes alone hold',
             lambda: _hole_film(None, volume=0.9 * thick.bulk_volume))
    _refused(checks, 'not_flush', 'flush', lambda: _hole_film(10.0 * _NM, top=_HOLE / 4.0))
    _refused(checks, 'solid', 'solid', lambda: _hole_film(10.0 * _NM, column_solid=True))
    painted = _hole_film(4.2 * _NM, filled=False, helium=True)
    checks.add('painted_only', any('filled_volume' in text for text in painted.finalize_warnings),
               list(painted.finalize_warnings))

    def errors(model):
        return ' | '.join(issue.message for issue in validate(model) if issue.level == 'error')
    checks.add('accepted', not errors(_plate_outline(0, 2)), errors(_plate_outline(0, 2)))
    for name, text, feature in (
            ('temperature', 'heat in a filled volume', FeatureSpec('heat', 'film_temperature')),
            ('current', 'steady flow', FeatureSpec('current', 'persistent_current', params={'quanta': 1})),
            ('nonlinearity', 'without filled volumes', FeatureSpec('shift', 'mode_nonlinearity')),
            ('coated_too', 'a solid or full of helium', _film('column'))):
        model = _plate_outline(0, 2)
        feature.name = 'other'
        model.physics[0].features.append(feature)
        checks.add(f'refuses_{name}', text in errors(model), errors(model))
    model = _plate_outline(0, 2)
    model.study = StudySpec(type=TIME_DEPENDENT_STUDY)
    checks.add('refuses_time', 'thin film only' in errors(model), errors(model))
    flat = _spec('a flat film', DomainSpec(size_x=1e-6, size_y=1e-6), _triangles(1e-7), _FLAT, {},
                 [_film('plate'), _fill('plate')],
                 StudySpec(type=STATIONARY_STUDY),
                 [GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 1e-6, 'y1': 1e-6})])
    checks.add('refuses_flat', 'superfluid_film_3d' in errors(flat), errors(flat))
    return checks.result()


# ---- superfluid_film_filled_light: a disk with a hole in a closed box, light of order 1, the hole with and without helium
_LIGHT, _COUPLING, _PUSH = 'em', 'g0', 'push'
_CAVITY, _DISK, _WAIST, _THICK, _LIGHT_CELL = 0.8e-6, 0.55e-6, 0.15e-6, 0.2e-6, 40e-9
_EPS, _PHOTONS, _WAVES = 4.0, 100.0, 8


def _light_model(material, waist=_WAIST):
    low = 0.5 * (_CAVITY - _THICK)
    spec = _spec(
        'light on a disk with a filled hole', DomainSpec(size_x=_CAVITY, size_y=_CAVITY), _triangles(_LIGHT_CELL), _OUTLINE, {},
        [_film('disk'), _fill('column'),
         FeatureSpec(_COUPLING, 'optomechanical_coupling', params={'optical_physics': _LIGHT, 'optical_mode': 1}),
         FeatureSpec(_PUSH, 'optical_deformation', params={'optical_physics': _LIGHT, 'optical_mode': 1,
                                                           'drive': 'photon_number', 'photon_number': _PHOTONS})],
        StudySpec(type=OPTOMECHANICS_STUDY, settings={'n_mechanical_modes': _WAVES, 'n_optical_resonances': 1}),
        [GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': low, 'x1': _DISK, 'y1': low + _THICK}),
         GeometrySpec('column', 'rectangle', {'x0': 0.0, 'y0': low, 'x1': waist, 'y1': low + _THICK})],
        [MaterialSpec('glass', properties={'eps_r': _EPS}, selection=['disk']),
         MaterialSpec(material, library=None if material == 'vacuum' else material, selection=['column'])])
    spec.physics.insert(0, PhysicsSpec(_LIGHT, 'em_fdfd_bor', settings={
        'azimuthal_order': 1, 'wavelength': 1.4e-6, 'discretization': 'quadratic', 'bc_x_hi': 'pec', 'bc_y_lo': 'pec',
        'bc_y_hi': 'pec'}))
    return spec


def _solid_light_model(material, half=True):
    """The slab of superfluid_film_light_3d, half (one mirror plane) or whole, with a square hole in each half and films
    on both faces."""
    from .selftests_optomechanics import _slab_model
    spec = _slab_model(half)
    film = spec.physics[1]
    film.features[-1].params.pop('helium_permittivity')
    under = _film('slab', coated_faces='direction', direction_z=-1.0, direction_angle=10.0)
    under.name = 'underside'
    push = {'optical_physics': _LIGHT, 'optical_mode': 1, 'drive': 'photon_number', 'photon_number': _PHOTONS}
    film.features += [under, FeatureSpec(_PUSH, 'optical_deformation', params=push)]
    slab, columns = spec.geometry[0].params, ('column',) if half else ('column', 'image')
    for name, x0 in zip(columns, (0.2e-6, 0.6e-6)):
        spec.geometry.append(GeometrySpec(name, 'box', {**slab, 'x0': x0, 'x1': x0 + 0.2e-6, 'y0': 0.1e-6,
                                                        'y1': 0.3e-6}))
    film.features.append(_fill(*columns))
    spec.materials.append(MaterialSpec(material, library=None if material == 'vacuum' else material,
                                       selection=list(columns)))
    spec.study.settings['n_mechanical_modes'] = 2 if half else 4        # up to the bright wave, even everywhere
    return spec


def _light_specs():
    return {f'{material}{name}': model(material) for name, model in (('', _light_model), ('_3d', _solid_light_model))
            for material in ('vacuum', 'helium_4')} | {'whole': _solid_light_model('helium_4', half=False)}


def _check_light(results_by_name):
    checks = SubChecks()
    for name in ('', '_3d'):
        tables = {material: results_by_name[material + name].result(_PHYSICS, _COUPLING) for material in ('vacuum', 'helium_4')}
        solved = tables['helium_4']['optical_frequency'] - tables['vacuum']['optical_frequency']
        for material, table in tables.items():
            checks.add_relative(f'{material}{name}_shift', table['filling_optical_shift'], solved, 0.03,
                                optical=table['optical_frequency'])
        checks.add_relative(f'mean{name}_shift', 0.5 * sum(table['filling_optical_shift'] for table in tables.values()), solved,
                            5e-3)
    results = results_by_name['helium_4']
    g0, frequency = _column(results, 'g0', _COUPLING), _column(results, 'frequency', _COUPLING)
    checks.add_relative('light_on_the_film_at_rest', _column(results, 'optical_shift', _PUSH)[0],
                        -2.0 * _PHOTONS * float(np.sum(g0 ** 2 / frequency)), 2e-2)
    # the mirror model against the whole slab with both holes, the wave with the largest g0 of each
    half, whole = results_by_name['helium_4_3d'], results_by_name['whole']
    for name in ('filling_optical_shift', 'uniform_g_om'):
        value, expected = (results.result(_PHYSICS, _COUPLING)[name] for results in (whole, half))
        checks.add_relative(f'whole_{name}', value, expected, 1e-3)
    pushed = [_column(results, 'optical_shift', _PUSH)[0] for results in (whole, half)]
    checks.add_relative('whole_pushed', *pushed, 2e-3)
    for name in ('g0', 'frequency', 'effective_mass'):
        bright = [abs(_column(results, name, _COUPLING)[np.abs(_column(results, 'g0', _COUPLING)).argmax()])
                  for results in (whole, half)]
        checks.add_relative(f'whole_{name}', *bright, 5e-3)
    return checks.result()


# ---- superfluid_film_filled_symmetry (no runs): one eighth of a plate (|x| < A, |y| < B, |z| < T / 2, films on both
# faces) with an elliptic or a rectangular through hole of half axes a, b, and the mesh mirrored about its planes: the
# waves of a declared mirror model are the even ones of the mirrored mesh to round-off, for one hole and for two in one
# plate. The mesh is a tensor grid in (u, v, w); u, v: max(|u|, |v|) = 1 is the rim of the hole.
_SIDES, _AXES, _THICKNESS_3D = np.array([260e-9, 220e-9]), np.array([110e-9, 70e-9]), 120e-9
_EDGES = np.array([0.0, 0.4, 0.75, 1.0, 1.25, 1.6, 2.0])
_LEVELS = np.array([0.0, 0.25, 0.5, 0.8]) * _THICKNESS_3D


def _placed(points, shape, axes=_AXES):
    """(n, 3) [m] of grid points (u, v, w), u about the nearest hole (their spacing is 4)."""
    centre = 4.0 * np.round(points[:, :1] / 4.0) * [1.0, 0.0]
    local = points[:, :2] - centre
    size = np.abs(local).max(axis=1, keepdims=True)
    rim = local / np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-300) if shape == 'ellipse' else (
        local / np.maximum(size, 1e-300))
    share = np.maximum(size - 1.0, 0.0)                                   # 0 on the rim, 1 on the side of the plate
    plane = np.minimum(size, 1.0) * rim * axes * (1.0 - share) + share * local / 2.0 * _SIDES
    return np.column_stack([plane + 0.5 * centre * _SIDES, points[:, 2]])


def _mirrored_plate(planes, shape='ellipse', count=3, thickness=_FILM, filled='hole', filling=None,
                    gravity=0.0, setting=None, finer=1, axes=_AXES):
    """The 3D solver of the eighth plate mirrored about `planes` ((axis, grid coordinate) ..), the other planes through
    its middle declared; filled: 'hole', 'blind' (the outer half of its depth) or None (open, its wall coated); solved
    modes: count."""
    from dataclasses import replace

    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    from .solver import ALPHA_ARRAY, MEAN_THICKNESS, Filling, HeliumState
    from .solver_surface import SurfaceFilmPhysics
    edges = np.interp(np.arange(6 * finer + 1) / finer, np.arange(7), _EDGES)
    grid = structured_box_mesh(edges, edges, _LEVELS)
    points, tets = grid.points, grid.tets.astype(np.int64)
    for axis, place in planes:
        image = points.copy()
        image[:, axis] = 2.0 * place - image[:, axis]
        new = points[:, axis] != place
        number = np.where(new, len(points) + np.cumsum(new) - 1, np.arange(len(points)))
        points, tets = np.concatenate([points, image[new]]), np.concatenate([tets, number[tets]])
    mesh = build_tetrahedron_mesh(_placed(points, shape, axes), tets)
    ends, middles = mesh.points[mesh.edges], points[mesh.edges].mean(axis=1)

    def distance(places):
        return np.abs(places[..., :2] - 4.0 * np.round(places[..., :1] / 4.0) * [1.0, 0.0]).max(axis=-1)
    round_wall = (distance(points[mesh.edges]) == 1.0).all(axis=1) & (distance(middles) == 1.0)
    mesh = replace(mesh, edge_midpoints=np.where(round_wall[:, None], _placed(middles, shape, axes), ends.mean(axis=1)))
    centres = points[mesh.tets].mean(axis=1)
    inside, column = np.abs(centres[:, 2]) < 0.5 * _THICKNESS_3D, distance(centres) < 1.0
    hole = inside & column & (np.abs(centres[:, 2]) > (0.25 * _THICKNESS_3D if filled == 'blind' else 0.0))
    domain = TetrahedronDomain(mesh, backend='cpu')
    domain.materials.add_property(ALPHA_ARRAY)
    film = SurfaceFilmPhysics(
        domain, filling=filling or Filling(MEAN_THICKNESS, thickness), gravity=gravity, up_direction='x',
        helium=HeliumState(_TEMPERATURE, _RHO, _SIGMA, lambda local: np.full(np.shape(local), _FRACTION)),
        mirror_axes=[axis for axis in range(3) if (axis, 0.0) not in planes])
    film.add_region('coating', inside & ~hole, _ALPHA)
    if filled:
        film.add_filled('full', hole)
    if setting is not None:
        setting(film)
    film.finalize()
    film.step()
    if count:
        film.solve_eigenfrequencies(count)
    return film


def _mode_numbers(film):
    """(frequency, effective mass of the whole film) of the solved waves."""
    modes = film.eigen_solve.modes
    return (np.array([mode.frequency for mode in modes]),
            np.array([mode.effective_mass() * film.mirror_factor for mode in modes]))


def _check_symmetry(results_by_name):
    from .laws import HELIUM_4_MASS
    from .optomechanics import film_mode_weights
    from .solver import MEAN_THICKNESS, PRESSURE_RATIO, RESERVOIR_HEIGHT, VOLUME, Filling
    checks = SubChecks()
    everything = ((0, 0.0), (1, 0.0), (2, 0.0))
    part = _mirrored_plate(())
    models = {'whole': (part, _mirrored_plate(everything, count=16), 1.0),
              'pair': (part, _mirrored_plate((everything[0], (0, 2.0)), count=10), 2.0),
              'blind': (_mirrored_plate((), filled='blind'),
                        _mirrored_plate(everything[2:], count=6, filled='blind'), 1.0)}
    for name, (drawn, film, copies) in models.items():
        (frequency, mass), (found, masses) = _mode_numbers(drawn), _mode_numbers(film)
        same = np.abs(found / frequency[:, None] - 1.0).argmin(axis=1)
        checks.add_error(f'{name}_frequencies', np.abs(found[same] / frequency - 1.0).max(), 1e-9,
                         part=frequency.tolist(), found=found.tolist())
        if name != 'blind':                                    # there each wave comes twice, in any mixture
            checks.add_error(f'{name}_masses', np.abs(masses[same] / (copies * mass) - 1.0).max(), 1e-7)
            for weighting in ('kinetic', 'strain'):         # bath weights per effective mass: those of the drawn part
                energy = [film_mode_weights(solver, number, weighting)[1].sum() * solver.mirror_factor
                          for solver, number in ((drawn, 1), (film, int(same[0]) + 1))]
                checks.add_relative(f'{name}_{weighting}', energy[1], copies * energy[0], 1e-7)
        share = copies * drawn.mirror_factor / film.mirror_factor
        checks.add_error(f'{name}_scalars', max(
            abs(film.scalars()[scalar] / (factor * drawn.scalars()[scalar]) - 1.0) for scalar, factor in (
                ('bulk_volume', share), ('film_area', share), ('film_volume', share), ('mouth_slope', 1.0),
                ('max_thickness', 1.0), ('min_thickness', 1.0), ('third_sound_speed', 1.0))), 1e-9)
    counts = [(film.static_space.n_components, len(film.filled.volumes), len(film.filled.mouths))
              for film in (part, *(entry[1] for entry in models.values()))]
    checks.add('parts_volumes_mouths', counts == [(1, 1, 1), (1, 1, 2), (1, 2, 2), (2, 2, 2)], counts)

    # restored: what a snapshot of another film held
    checks.add_relative('mirrored_length', part.filled.extents[0], models['whole'][1].filled.extents[0], 1e-9)
    restored = _mirrored_plate((), count=0, thickness=0.9 * _FILM)
    restored.restore_solution(part.solution_state())
    checks.add('restored', restored.scalars() == part.scalars()
               and np.array_equal(restored.element_field('film_potential_im'), part.element_field('film_potential_im')))

    # too little helium empties the hole (refused); with the old amount it is full again
    rest = restored.profile.thickness
    for thickness in (1.0 * _NM, _FILM):           # the dips of the mouths count in it: the film itself is thicker
        restored.filling = Filling(MEAN_THICKNESS, thickness)
        restored.invalidate()
        if thickness < _FILM:
            _refused(checks, 'emptied', 'empties below a film of', restored.step)
    restored.step()
    checks.add_error('filled_again', float(np.abs(restored.profile.thickness - rest).max()) / _FILM, 1e-9)

    # one amount of helium told in four ways
    level, rest = float(part.profile.chemical_potential[0]), part.profile.thickness
    amounts = {VOLUME: float(part.profile.volume.sum()) + part.bulk_volume,
               PRESSURE_RATIO: math.exp(level * HELIUM_4_MASS / (K_B * _TEMPERATURE)), RESERVOIR_HEIGHT: -level / 10.0}
    for kind, value in amounts.items():
        film = _mirrored_plate((), count=0, filling=Filling(kind, value),
                               gravity=10.0 if kind == RESERVOIR_HEIGHT else 0.0)
        checks.add_error(kind, float(np.abs(film.profile.thickness - rest).max()) / _FILM, 1e-6)      # the weight: 1e-7

    # driven, on the mouth too: eta = sum_k eta_k (eta_k . F) / (m_k (omega_k^2 - omega^2 + j omega Gamma))
    eigen = _mirrored_plate((), count=40).eigen_solve.modes
    omega, rate = eigen[0].omega.real, 1e-3 * eigen[0].omega.real

    def push(space):
        return 1e-3 * np.cos(math.pi * space.points[..., 0] / _SIDES[0])

    def drive(solver):
        solver.add_linear_term('damping', lambda _, film: film.add_rate_term('phi', 'phi', -rate * film.inertia))
        solver.add_drive('push', lambda _, film, at: {'phi': film.potential_source(push(film.space))})
    driven = _mirrored_plate((), count=0, setting=drive)
    force = driven.film.potential_source(push(driven.space))
    for name, at in (('peak', omega), ('between', 0.5 * (omega + eigen[1].omega.real))):
        driven.solve_frequency_response(at / (2.0 * math.pi))
        expected = sum(mode.eta * (mode.eta @ force) / (mode.effective_mass() * (
            mode.omega.real ** 2 - at ** 2 + 1j * at * rate)) for mode in eigen)
        miss = np.abs(driven.response.eta - expected).max() / np.abs(expected).max()
        checks.add_error(f'driven_{name}', miss, 1e-3)

    # when a filled hole empties, |mu| A = 0.9 s P, and the walls of an open one
    a, b = _AXES
    ratio = ((a - b) / (a + b)) ** 2
    for shape, area, rim in (('ellipse', 0.25 * math.pi * a * b,                             # Ramanujan's perimeter
                              0.25 * math.pi * (a + b) * (1.0 + 3.0 * ratio / (10.0 + math.sqrt(4.0 - 3.0 * ratio)))),
                             ('slot', a * b, a + b)):
        limit = (_ALPHA * _RHO * area / (0.9 * _SIGMA * rim)) ** (1.0 / 3.0)

        def thin(share, filled='hole'):
            ratio = math.exp(-_ALPHA / (share * limit) ** 3 * HELIUM_4_MASS / (K_B * _TEMPERATURE))
            return _mirrored_plate((), shape, count=0, filled=filled, filling=Filling(PRESSURE_RATIO, ratio))
        film, tolerance = thin(1.005), 1e-9 if shape == 'slot' else 2e-3
        mouth, = film.filled.mouths
        checks.add_relative(f'{shape}_area', mouth.area, area, tolerance)
        checks.add_relative(f'{shape}_rim', mouth.perimeter, rim, tolerance)
        checks.add_relative(f'{shape}_slope', film.mouth_slopes[0], 0.9 / 1.005 ** 3, 3.0 * tolerance)
        _refused(checks, f'{shape}_empties', f'below a film of {limit / _NM:.3g} nm', lambda: thin(0.995))
        # up to a film of 4.2 nm it may as well be open, if it goes through the plate (behind the plane across it)
        noted = [any('could as well be open' in text for text in thin(1.05, filled).runtime_warnings)
                 for filled in ('hole', 'blind')]
        checks.add(f'{shape}_two_states', noted == [True, False], noted)
    errors = []
    for finer in (1, 2):                                       # second derivatives of quadratic edges: first order
        wall = _mirrored_plate((), count=0, thickness=3.0 * _NM, filled=None, finer=finer).static_space
        bent = np.flatnonzero(np.abs(wall.normals[:, 0, 2]) < 0.5)
        x, y = (wall.points[bent][..., :2] / _AXES).transpose(2, 0, 1)
        weights, turns = wall.weights[bent], wall.curvatures[bent].sum(axis=-1)
        expected = 1.0 / ((a * b) ** 2 * (x ** 2 / a ** 2 + y ** 2 / b ** 2) ** 1.5)
        errors.append(float(np.abs((weights * turns).sum(axis=1) / (weights * expected).sum(axis=1) - 1.0).max()))
    checks.add_bound('ellipse_curvature_converges', errors[1] / errors[0], 0.55, errors=errors)
    checks.add_relative('ellipse_turn', (weights * turns).sum(), 0.5 * math.pi * 0.5 * _THICKNESS_3D, 1e-3)
    return checks.result()


FILLED_CASES = (
    SelfTestCase(
        'superfluid_film_filled_symmetry', 'Superfluid film: filled holes cut by mirror planes (3D)',
        'An eighth of a plate with an elliptic hole, full of helium, on a mirrored mesh: waves, masses, energies, '
        'volumes and slopes of the whole plate, of two holes in one plate and of blind holes to round-off; four ways '
        'to give the amount of helium; the driven film against the sum over its waves; the thinnest film of an '
        'elliptic and a rectangular hole by area / perimeter, the note where it could be open too; a restored '
        'snapshot, a hole that empties and is filled again; curvature of the elliptic wall.',
        no_runs, _check_symmetry),
    SelfTestCase(
        'superfluid_film_filled_plate', 'Superfluid film: a plate with a hole full of helium',
        'Films on both faces of a plate that meet only through a filled hole of 100 nm radius: area, helium volume and slope '
        'of the meniscus against formulas; the lowest waves of orders 0 and 2 (outline) against a quarter in 3D (gmsh, curved '
        f'faces) to {_PLATE_TOLERANCE:g}. The 3D part is skipped without gmsh.',
        _plate_specs, _check_plate),
    SelfTestCase(
        'superfluid_film_filled_states', 'Superfluid film: open and filled holes, refusals',
        'A long hole of 100 nm radius: under 4.2 nm of film both the open and the filled drawing run and say so; an open one '
        'is refused at 5.5 nm, a filled one at 3.6 nm; the total volume counts the helium inside; helium that sticks out, '
        'lies in a solid or is only painted; features that do not go with filled volumes; energies for a '
        'heat bath; one volume with three mouths; round walls on flat facets in 3D.',
        no_runs, _check_states),
    SelfTestCase(
        'superfluid_film_filled_light', 'Superfluid film: light on a disk with a filled hole',
        'Optical resonance of a disk (r, z) and of half a slab (3D) in closed boxes with and without helium in the hole: the '
        'difference against the first '
        'order formula from either field (3 %) and from their mean (0.5 %); the shift by the film that the light pushes, '
        'free surfaces included, against the sum over its waves; the half slab (mirror plane) against the whole one.',
        _light_specs, _check_light, heavy=True, backends=('cpu',)),
)
