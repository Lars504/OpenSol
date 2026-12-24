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


def _hole_film(thickness, *, filled=True, top=0.0, column_solid=False, helium=False, volume=None):
    """The solver of a plate (r < 3 a) with a hole, at the gas pressure that gives a flat face `thickness` [m], or with a
    total volume [m^3]; top: [m] the helium ends above the plate."""
    from ...fem.domain import TriangleDomain
    from .laws import HELIUM_4_MASS
    from .selftests_filling import _rectangles
    from .solver import ALPHA_ARRAY, PRESSURE_RATIO, VOLUME, Filling, HeliumState
    from .solver_outline import AxisymmetricFilmPhysics
    if volume is None:                     # mu_0 = (k T / m) ln(p / p_sat) = -alpha / d^3
        ratio = math.exp(-_ALPHA / thickness ** 3 * HELIUM_4_MASS / (K_B * _TEMPERATURE))
    amount = Filling(PRESSURE_RATIO, ratio) if volume is None else Filling(VOLUME, volume)
    step = _HOLE / 4.0
    levels = np.concatenate([[-0.2e-6], np.linspace(0.0, _STATE_HEIGHT, 21), [_STATE_HEIGHT + step, _STATE_HEIGHT + 0.2e-6]])
    mesh = _rectangles(np.linspace(0.0, _PLATE, 13), levels)
    r, z = mesh.points[mesh.triangles].mean(axis=1).T
    inside = (z > 0.0) & (z < _STATE_HEIGHT)
    column = (r < _HOLE) & (z > 0.0) & (z < _STATE_HEIGHT + top)
    domain = TriangleDomain(mesh, backend='cpu')
    domain.materials.add_property(ALPHA_ARRAY)
    film = AxisymmetricFilmPhysics(
        domain, filling=amount, helium=HeliumState(_TEMPERATURE, _RHO, _SIGMA,
                                                   lambda local: np.full(np.shape(local), _FRACTION)))
    film.add_region('coating', inside if column_solid else inside & (r > _HOLE), _ALPHA)
    if helium:
        film.helium_regions = [('helium_4', column)]
    if filled:
        film.add_filled('full', column)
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


def _light_model(material):
    low = 0.5 * (_CAVITY - _THICK)
    spec = _spec(
        'light on a disk with a filled hole', DomainSpec(size_x=_CAVITY, size_y=_CAVITY), _triangles(_LIGHT_CELL), _OUTLINE, {},
        [_film('disk'), _fill('column'),
         FeatureSpec(_COUPLING, 'optomechanical_coupling', params={'optical_physics': _LIGHT, 'optical_mode': 1}),
         FeatureSpec(_PUSH, 'optical_deformation', params={'optical_physics': _LIGHT, 'optical_mode': 1,
                                                           'drive': 'photon_number', 'photon_number': _PHOTONS})],
        StudySpec(type=OPTOMECHANICS_STUDY, settings={'n_mechanical_modes': _WAVES, 'n_optical_resonances': 1}),
        [GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': low, 'x1': _DISK, 'y1': low + _THICK}),
         GeometrySpec('column', 'rectangle', {'x0': 0.0, 'y0': low, 'x1': _WAIST, 'y1': low + _THICK})],
        [MaterialSpec('glass', properties={'eps_r': _EPS}, selection=['disk']),
         MaterialSpec(material, library=None if material == 'vacuum' else material, selection=['column'])])
    spec.physics.insert(0, PhysicsSpec(_LIGHT, 'em_fdfd_bor', settings={
        'azimuthal_order': 1, 'wavelength': 1.4e-6, 'discretization': 'quadratic', 'bc_x_hi': 'pec', 'bc_y_lo': 'pec',
        'bc_y_hi': 'pec'}))
    return spec


def _solid_light_model(material):
    """The half slab of superfluid_film_light_3d (one mirror plane) with a square hole and films on both faces."""
    from .selftests_optomechanics import _slab_model
    spec = _slab_model(True)
    film = spec.physics[1]
    film.features[-1].params.pop('helium_permittivity')
    under = _film('slab', coated_faces='direction', direction_z=-1.0, direction_angle=10.0)
    under.name = 'underside'
    film.features += [under, _fill('column')]
    slab = spec.geometry[0].params
    spec.geometry.append(GeometrySpec('column', 'box', {**slab, 'x0': 0.2e-6, 'x1': 0.4e-6, 'y0': 0.1e-6, 'y1': 0.3e-6}))
    spec.materials.append(MaterialSpec(material, library=None if material == 'vacuum' else material, selection=['column']))
    return spec


def _light_specs():
    return {f'{material}{name}': model(material) for name, model in (('', _light_model), ('_3d', _solid_light_model))
            for material in ('vacuum', 'helium_4')}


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
    return checks.result()


FILLED_CASES = (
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
        'heat bath; round walls on flat facets in 3D.',
        no_runs, _check_states),
    SelfTestCase(
        'superfluid_film_filled_light', 'Superfluid film: light on a disk with a filled hole',
        'Optical resonance of a disk (r, z) and of half a slab (3D) in closed boxes with and without helium in the hole: the '
        'difference against the first '
        'order formula from either field (3 %) and from their mean (0.5 %); the shift by the film that the light pushes, '
        'free surfaces included, against the sum over its waves.',
        _light_specs, _check_light, heavy=True, backends=('cpu',)),
)
