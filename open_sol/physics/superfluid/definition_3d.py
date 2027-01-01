"""The physics type 'superfluid_film_3d': a superfluid film on the free faces of solid objects in a 3D model on a
tetrahedron mesh (solver_surface), with its surface results (export, moving surface)."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.mirror import mirror_faces
from ...core.solver_base import ResultNotSolved
from ...fem.film_edges import MOST
from ...model.definition_helpers import (EXPORT_CLASH_NOTE, element_order, enabled_feature_entities, on_tetrahedra,
                                         selected_material_data)
from ...model.definition_periodic import enabled_periodic
from ...model.geometry import expand_entities
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, FeatureType, Issue, Param,
                             PhysicsType, feature_path)
from .definition_axisymmetric import UNCOATED_SOLID
from .definition_common import (COMMON_SETTINGS, EIGEN_STUDIES, EMPTY_MATERIALS, FILM_FEATURE, FILM_SEARCHES,
                                HELD_EDGE_FEATURE, LOAD_FEATURES, MATERIAL_PROPERTIES, RESULT_FEATURES, SOLVER_ROLES,
                                SURFACE_TYPE_NAME, coated_area, contact_issues, enabled, expected_healing_length,
                                factor_size_issues, film_feature, film_validation, held_edge_feature, is_solid,
                                scalar_names, scalars_help, solver_settings, substrate_masks, typed_alpha)
from .definition_estimates import memory_estimate, surface_counts, time_estimate
from .definition_filling import AUTOMATIC, FILLED_FEATURE
from .definition_topics import (AUTOMATIC_RESULTS, set_up_topics, topic_features, topic_issues, topic_scalars,
                                topic_settings, topic_slots, topic_studies)
from .definition_vortices import moves_vortices
from .renderer import STATE_FIELD_NAMES, film_field_infos
from .solver import ALPHA_ARRAY, RESOLVED_EDGE

_GRIDS = (TETRAHEDRON_MESH,)
SURFACE_FEATURE, MODE_SHAPES_FEATURE = 'film_surface', 'mode_shapes'
VTK_EXTENSION = '.vtk'
ALL_FACES, BY_DIRECTION = 'all', 'direction'
# kinds of objects without sharp edges, or of which only the mesh knows them
_NO_SHARP_EDGE = ('sphere', 'cad_solid', 'sheet', 'union', 'intersection', 'difference', 'array')
_FACING = (('coated_faces', (BY_DIRECTION,)),)

_UP_DIRECTION = Param(
    'up_direction', 'choice', 'z', label='Up direction', choices=('z', 'y', 'x'),
    choice_labels=(('z', 'z'), ('y', 'y'), ('x', 'x')),
    help='Axis gravity points against. The height of a film above a bath is reservoir_height plus this coordinate.',
    tip='Which way is up. It matters for a film above a bath and over heights of millimetres.')
_FILM_PARAMS = (
    Param('coated_faces', 'choice', ALL_FACES, label='Coated faces', choices=(ALL_FACES, BY_DIRECTION),
          choice_labels=((ALL_FACES, 'All free faces'), (BY_DIRECTION, 'Faces that point one way')),
          help='all: every free face of the selected objects, around edges and corners. direction: only free faces whose '
               'outward normal lies within direction_angle of (direction_x, direction_y, direction_z), e.g. the top of a '
               'slab. The film then ends at the edge of these faces and no helium crosses there.',
          tip='Whether the film covers the whole free surface of the objects, or only faces that point in one direction, '
              'such as the top.'),
    *(Param(f'direction_{axis}', 'float', default, label=f'Direction, {axis}', unit='1', visible_if=_FACING,
            help=f'{axis} component of the direction the coated faces point to (any length).',
            tip=f'{axis} part of the direction the coated faces point to. (0, 0, 1) is the top.')
      for axis, default in (('x', 0.0), ('y', 0.0), ('z', 1.0))),
    Param('direction_angle', 'float', 45.0, label='Largest angle to the direction', unit='deg', min=0.0,
          min_exclusive=True, max=180.0, visible_if=_FACING,
          help='A face is coated when its outward normal is at most this far from the direction. Each mesh face is judged '
               'by itself, so on a round object the film ends along a ragged line of mesh faces.',
          tip='How far a face may point away from the direction and still be coated.'))


def _apply_film(ctx, solver, feature_spec, values, selection):
    facing = {}
    if values['coated_faces'] == BY_DIRECTION:
        facing = {'direction': tuple(values[f'direction_{axis}'] for axis in 'xyz'), 'angle': values['direction_angle']}
    mask = ctx.domain_mask(selection.entities)
    solver.add_region(feature_spec.name, mask, typed_alpha(ctx, values['alpha_vdw'], mask), **facing)
    return None


def _validate_held_edge(vctx, physics_spec, feature_spec, values):
    """An odd film beside an optical mirror plane, whose tables count even images."""
    entities = next((set(entities) for feature, entities in enabled_feature_entities(vctx, physics_spec,
                                                                                     (HELD_EDGE_FEATURE,))
                     if feature.name == feature_spec.name), set())
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f'{face} is a mirror plane of the model: the film there is taken as even (free), and masses and optical '
                  'coupling count its image. Waves that are odd about it need the whole object: remove the mirror plane, or '
                  'this selection')
            for face in mirror_faces(vctx.spec) if face in entities]


# ---- results on the surface ----
def _shown_eta(solver, feature_spec, number):
    """(eta (n_dofs,) or None, text) of resonance `number` after an eigenfrequency study, else of the shown wave."""
    if solver.eigen_solve is None:
        return (None if solver.shown is None else np.asarray(solver.shown.eta)), solver.shown_label()
    resonances = solver.eigen_solve.resonances
    if number > len(resonances):
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}': resonance {number} does not exist, the study found "
                         f'{len(resonances)}')
    return np.asarray(resonances[number - 1].mode.eta), f'resonance {number}: {resonances[number - 1].text()}'


def _apply_film_surface(ctx, solver, feature_spec, values, selection):
    return {'resonance': int(values['resonance']), 'export': bool(values['export'])}


def _film_surface_result(session, solver, chosen, feature_spec, options):
    from .solver_surface import vtk_surface_text
    if not solver.scalars():
        raise ResultNotSolved(f"{SURFACE_FEATURE} '{feature_spec.name}': not solved yet")
    geometry = solver.surface_geometry()
    points, normals, triangles = geometry['points'], geometry['normals'], geometry['triangles']
    eta, label = _shown_eta(solver, feature_spec, chosen['resonance'])
    fields = {'thickness': solver.profile.thickness.copy()}
    if eta is not None:
        fields.update(eta_re=np.real(eta).copy(), eta_im=np.imag(eta).copy(), eta_abs=np.abs(eta))
    series = {'x': points[:, 0].copy(), 'y': points[:, 1].copy(), 'z': points[:, 2].copy(), **fields,
              **{f'normal_{axis}': normals[:, index].copy() for index, axis in enumerate('xyz')},
              'area': geometry['areas'].copy()}
    units = {name: 'm' for name in series}
    if solver.filled is not None:              # there `thickness` is the height of the liquid over the face around
        series['free_surface'] = (~solver.static_space.film_dofs).astype(np.float64)
        units['free_surface'] = '1'
    units.update(area='m^2', **{f'normal_{axis}': '1' for axis in 'xyz'})
    result = {'kind': 'xy', 'x': np.arange(1, len(points) + 1, dtype=np.float64), 'x_label': 'Point number', 'x_unit': '1',
              'y_label': f'film surface ({label})', 'series': series, 'series_units': units,
              'triangles': triangles.copy()}
    if chosen['export']:
        result['export_file'] = feature_spec.name + VTK_EXTENSION
        result['export_text'] = vtk_surface_text(
            f'{session.spec.title}, {feature_spec.name}, {label}, lengths in m', points, triangles,
            {f'film_{name}': values for name, values in fields.items()},
            {'normal': normals} | ({} if eta is None else {'displacement_re': np.real(eta)[:, None] * normals}))
    return result


def _mode_shapes_result(session, solver, runtime, feature_spec, options):
    """The film's free surface moving along the normal, in the layout of the solid's mode_shapes."""
    from ..mechanics.mode_shapes import MODE_SHAPES_KIND, PHASE_CONVENTION
    if solver.eigen_solve is None:
        raise ResultNotSolved(f"{MODE_SHAPES_FEATURE} '{feature_spec.name}': not solved yet (run an eigenfrequency study)")
    geometry, mesh = solver.surface_geometry(), solver.mesh
    points, normals, resonances = geometry['points'], geometry['normals'], solver.eigen_solve.resonances
    real = np.zeros((len(resonances), len(points), 3), dtype=np.float32)
    imaginary = np.zeros_like(real)
    for index, resonance in enumerate(resonances):
        eta = np.asarray(resonance.mode.eta)
        real[index] = np.real(eta)[:, None] * normals
        imaginary[index] = np.imag(eta)[:, None] * normals
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    return {'kind': MODE_SHAPES_KIND, 'nodes': points.copy(), 'triangles': geometry['triangles'].copy(),
            'resonance_number': np.array([resonance.number for resonance in resonances], dtype=np.int32),
            'frequency': np.array([resonance.frequency for resonance in resonances], dtype=np.float64),
            'q_factor': np.array([resonance.q_factor if np.isfinite(resonance.q_factor) else np.nan
                                  for resonance in resonances], dtype=np.float64),
            'displacement_re': real, 'displacement_im': imaginary, 'bloch_k': np.zeros(3),
            'periodic': np.zeros(3, dtype=np.int8), 'period': bounds[3:] - bounds[:3],
            'window': np.array(mesh.window, dtype=np.float64), 'phase_convention': PHASE_CONVENTION, 'unit': 'm',
            'density': np.full(len(points), solver.helium.density)}


def _validate_mode_shapes(vctx, physics_spec, feature_spec, values):
    if vctx.study_type in EIGEN_STUDIES:
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f"filled only by {' and '.join(EIGEN_STUDIES)} studies (this model runs {vctx.study_type}): its result "
                  'will be missing')]


def _on_tetrahedra(feature_type, **changes):
    return replace(feature_type, grids=_GRIDS, **changes)


FEATURES = (
    *(_on_tetrahedra(feature_type) for feature_type in (
        film_feature(
            _FILM_PARAMS, _apply_film,
            summary='Coats the selected solid objects with a helium film, on all their free faces or on those that point one '
                    'way.',
            description='The film lies on the faces of the selected objects where the other side is empty: not against '
                        'another selected object, an object whose material is a solid (it has elastic data or a van der '
                        'Waals coefficient) or one named by an uncoated_solid feature, and not on the sides of the model. '
                        'Where an object with the material vacuum, air or helium_4 cuts into a selected object (a hole), '
                        'the wall of the hole is coated too. Objects of one feature or of several join into one film where '
                        'they touch.'),
        UNCOATED_SOLID)),
    _on_tetrahedra(
        held_edge_feature(allow_interior=True), validate=_validate_held_edge,
        description='Waves only: eta = 0 and phi = 0 on the film points of the selected faces: a side of the model that the '
                    'film reaches (an odd wave about it), or an uncoated object the film ends at (e.g. a large reservoir). '
                    'The film at rest is not changed. Without it an edge is free: no flux and d eta / dn = 0, the right '
                    'condition where a film ends or on the mirror plane of an even wave.'),
    *(_on_tetrahedra(feature_type) for feature_type in (*LOAD_FEATURES, *RESULT_FEATURES)),
    FeatureType(
        SURFACE_FEATURE, 'Film surface data', 'monitor', None, result_kind='xy',
        params=(Param('resonance', 'int', 1, label='Resonance', min=1,
                      help='Eigenfrequency study: the resonance whose thickness change is listed (1 = nearest the target); '
                           'other studies: the shown wave.',
                      tip="Which wave of an 'Eigenfrequency' study is written, 1 is the first."),
                Param('export', 'bool', True, label='Write a VTK file',
                      help='Adds the surface as a legacy ASCII VTK file (PolyData), about 200 bytes per point, for '
                           'ParaView and similar programs.',
                      tip='Saves the film surface to a file that 3D viewers such as ParaView open.')),
        summary='The film on the surface of the objects, point by point: position, thickness and wave amplitude, also as a '
                'file for 3D viewers.',
        description='Exact nodal values against the point number: x, y, z, thickness [m], of the wave eta_re, eta_im, '
                    'eta_abs [m] (a resonance: largest value 1 m), the unit normal out of the solid normal_x / _y / _z '
                    '(mean of the faces around the point) and area [m^2] that belongs to the point. Array triangles (k, 3): '
                    'point indices from 0, counter-clockwise seen from outside. With filled volumes also free_surface (1 on '
                    'their mouths, where the thickness is the height of the liquid over the faces around). With export '
                    f"on: export_file / export_text ('<feature>{VTK_EXTENSION}', {EXPORT_CLASH_NOTE}) with the scalars "
                    'film_thickness, film_eta_re / _im / _abs and the vectors normal and displacement_re.',
        apply=_apply_film_surface, result=_film_surface_result, grids=_GRIDS),
    FeatureType(
        MODE_SHAPES_FEATURE, 'Moving film surface', 'monitor', None, result_kind='mode_shapes',
        summary='The surface of the film for every wave found, to watch it move in the browser.',
        description='Points and triangles of the film and, per resonance, the complex thickness change times the outward '
                    'normal [m] (largest value 1 m), drawn and animated by the web page of mode shapes.',
        result=_mode_shapes_result, validate=_validate_mode_shapes, grids=_GRIDS, gui_run_studies=EIGEN_STUDIES),
    *(_on_tetrahedra(feature_type) for feature_type in topic_features(SURFACE_TYPE_NAME)))


def _create(ctx, physics_spec, values):
    from .solver_surface import SurfaceFilmPhysics
    if ctx.domain.grid_kind != TETRAHEDRON_MESH:
        raise ValueError(f"{SURFACE_TYPE_NAME} '{physics_spec.name}' needs a tetrahedra mesh")
    solids, empty, others = substrate_masks(ctx, physics_spec)
    solver = SurfaceFilmPhysics(
        ctx.domain, up_direction=values['up_direction'], solids=solids, empty=empty, others=others,
        mirror_axes=tuple('xyz'.index(face[0]) for face in mirror_faces(ctx.spec)),
        drawn=ctx.drawn_holders(), **solver_settings(ctx, physics_spec, values))
    return set_up_topics(ctx, solver, physics_spec, values)


def _film_solids(spec, physics_spec) -> list:
    """PhysicsType.film_solids: the coated objects, then what the materials say (vacuum and gas: empty)."""
    from ...materials import base_entry   # inside the function: the library imports physics.em
    painted = [(expand_entities(spec, feature.selection), True) for feature in enabled(physics_spec, FILM_FEATURE)]
    for material, properties, _ in selected_material_data(spec):
        empty = not is_solid(properties) and (base_entry(material.library) or material.name.lower()) in EMPTY_MATERIALS
        painted.append((expand_entities(spec, material.selection), not empty))
    return [([name for name in names if name != 'all'], solid) for names, solid in painted]


def _film_edges(spec, physics_spec, values, parameters):
    """PhysicsType.film_edges: one healing length, in steps of 2^(1/4) so that a sweep does not give each point a mesh
    of its own; even elements where vortices move."""
    films = enabled(physics_spec, FILM_FEATURE)
    if all(feature.params.get('coated_faces', ALL_FACES) != ALL_FACES for feature in films):
        return None                                        # films that end at the edges of their faces
    try:
        length = expected_healing_length(spec, physics_spec, values, parameters)
    except (ValueError, KeyError, TypeError):              # reported by validate
        return None
    if length is None:
        return None
    return 2.0 ** (math.floor(4.0 * math.log2(length)) / 4.0), moves_vortices(physics_spec)


def _periodic_text(spec) -> str:
    """The first periodic boundary of any physics of the model ('' without one)."""
    for physics_spec in spec.physics:
        settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
        faces = [face for face in FACES_3D if settings.get(f'bc_{face}') == 'periodic']
        if faces:
            return f"the periodic faces {', '.join(faces)} of '{physics_spec.name}'"
        features = enabled_periodic(physics_spec)
        if features:
            return f"the periodic faces of '{physics_spec.name}' (feature '{features[0].name}')"
    return ''


def _coarse_edges(vctx, physics_spec, values, path) -> list:
    """Info where a volume mesh is too coarse for the film at sharp edges; the run measures it."""
    edges, sizing = _film_edges(vctx.spec, physics_spec, values, vctx.parameters), vctx.mesh.sizing
    if edges is None:
        return []
    length = expected_healing_length(vctx.spec, physics_spec, values, vctx.parameters)
    names = {name for _, entities in enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,)) for name in entities
             if name in vctx.shapes and vctx.shapes[name].kind not in _NO_SHARP_EDGE}
    # as solver._check_edges: it measures how wide the triangles beside an edge are, 0.87 x the size where they are even
    coarse = sorted(name for name in names if RESOLVED_EDGE * length < math.sqrt(0.75) * min(
        sizes.get(name, sizing.h_max) for sizes in (sizing.object_sizes, sizing.surface_sizes, sizing.edge_sizes)))
    return [Issue('info', path, (
        f"surface tension thins the film within about {length:.2g} m of sharp edges (wall_curvature), and the elements "
        f"of {', '.join(map(repr, coarse))} are larger: thickness and waves near the edges will be off, the run says by "
        f"how much. Remedies: a refinement along the edges (where 'edges', {length:.2g} m, mesher gmsh), film_only when "
        'nothing but the film is on this mesh, or wall_curvature off if the edges do not matter'))] if coarse else []


def _film_mesh_issues(vctx, physics_spec, values, path) -> list:
    """What a mesh of the faces alone (MeshSpec.film_only) holds, and what cannot run on it; where it would do."""
    mesh, spec = vctx.mesh, vctx.spec
    if not mesh.film_triangles:
        needed = (values['hole_filling'] == AUTOMATIC or enabled(physics_spec, FILLED_FEATURE) or mesh.sizing.sweep_axis
                  or len(spec.physics_on(mesh.name)) > 1 or any(shape.kind == 'sheet' for shape in vctx.shapes.values())
                  or any(physics_spec.name in (coupling.source, coupling.target) for coupling in spec.couplings))
        issues = _coarse_edges(vctx, physics_spec, values, path)
        return issues if needed or mesh.sizing.mesher != 'gmsh' else [*issues, Issue('info', path, (
            f"nothing here needs the tetrahedra of mesh '{mesh.name}': with film_only it is made of triangles on the "
            'faces of the solids alone, which follows round faces exactly and costs little at thin rounded rims'))]
    issues = [Issue('info', path, f"mesh '{mesh.name}' has {mesh.film_triangles:,} triangles on the faces of the "
                                  'solids and no tetrahedra (film_only)')]
    if mesh.sizing.film_edges is not None:
        size, even = mesh.sizing.film_edges
        issues.append(Issue('info', path, (
            f'elements beside sharp edges of the coated solids are {size:.2g} m wide, about the length over which '
            'surface tension thins the film there (wall_curvature)' + (
                f", and as long, as moving vortices need them (longer where that takes more than {MOST:,} triangles)"
                if even else ', and long along the edge')
            + ". A refinement with where 'edges' (mesher gmsh) sets another size")))
    if values['hole_filling'] == AUTOMATIC or enabled(physics_spec, FILLED_FEATURE):
        issues.append(Issue('error', path, 'helium that fills holes needs tetrahedra in the holes: switch film_only of '
                                           f"mesh '{mesh.name}' off, or let no hole fill (hole_filling 'drawn', no "
                                           f'{FILLED_FEATURE})'))
    return issues


def _validate(vctx, physics_spec, values):
    path = ('physics', physics_spec.name)
    if not on_tetrahedra(vctx, physics_spec):
        return [Issue('error', path, 'a superfluid film in 3D runs on a tetrahedron mesh (MeshSpec kind tetrahedra), whose '
                                     'faces follow the coated surface')]
    issues = film_validation(vctx, physics_spec, values)
    periodic = _periodic_text(vctx.spec)
    if periodic:
        issues.append(Issue('error', path, f'the model has {periodic}: a film in a periodic (Bloch) cell is not built, it '
                                           'would end at the cell faces. Close the cell (pec, pmc, cpml or a mirror) and '
                                           'draw the resonator with enough cells around it'))
    for feature, entities in enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,)):
        feature_at = feature_path(physics_spec, feature)
        if 'all' in entities:
            issues.append(Issue('error', feature_at,
                                "selects 'all', which leaves no free face: select the coated objects"))
        if (feature.params.get('coated_faces') == BY_DIRECTION
                and all(feature.params.get(f'direction_{axis}', default) in (0, '0')
                        for axis, default in (('x', 0.0), ('y', 0.0), ('z', 1.0)))):
            issues.append(Issue('error', feature_at, 'the direction of the coated faces is (0, 0, 0): give it a component'))
    if vctx.mesh is not None and vctx.mesh.kind == TETRAHEDRON_MESH:
        area = coated_area(vctx.spec, physics_spec, vctx.parameters)
        _, points = surface_counts(vctx.mesh, area, element_order(values))
        issues += factor_size_issues(vctx, physics_spec, values, path, points,
                                     f'film area about {area:.3g} m^2 at the smallest element size')
        issues += _film_mesh_issues(vctx, physics_spec, values, path)
    issues += contact_issues(vctx, physics_spec)
    return issues + topic_issues(vctx, physics_spec, values)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind != TETRAHEDRON_MESH:
        return ('Rectangular cells are not supported.', ['A superfluid film in 3D needs a tetrahedron mesh.'])
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    if spec.mesh_of(physics_spec).film_only is True:
        return (f'Finite elements ({order}) on second-order triangles that follow the faces of the solids (mesh of the '
                'faces alone). Refine it until a wavelength holds at least 4 quadratic elements.', [])
    curved = ('Round objects need a mesh of geometry order 2 (Gmsh mesher or swept layers): with order 1 the film lies on '
              'flat facets.')
    return (f'Finite elements ({order}) on the mesh faces of the coated surface: only the element size on that surface '
            'counts, the tetrahedra behind it just carry the picture. Refine the mesh on the coated objects until a '
            f'wavelength holds at least 4 quadratic elements. {curved}', [])


_FIELDS = film_field_infos(('x', 'y', 'z'))
SURFACE_FILM = PhysicsType(
    name=SURFACE_TYPE_NAME,
    label='Superfluid film (3D)',
    default_instance_name='film',
    description='A film of superfluid helium-4 on the free faces of solid objects in 3D (spheres, disks, beams with holes), '
                'on a tetrahedron mesh. Unknowns on the surface: thickness h at rest from -alpha / h^3 + g x height + V - '
                '(sigma / rho) lap h = mu_0, and waves with rho eta_t = -div(rho_s h grad phi), phi_t = -(3 alpha / h^4) '
                'eta + (sigma / rho) lap eta (gradients along the surface); film and flow go on around edges. Edges where '
                'the film ends let no helium through. The normal fluid stands still. The waves keep their temperature '
                'unless a film_temperature feature is added (evaporation, heat into the solid). Fields are shown on the '
                'elements beside the surface; film_surface gives exact values there and a file, mode_shapes the moving one. '
                'Mirror planes of the model (symmetric or antisymmetric optical faces) halve the drawing: waves even about '
                'them, effective masses of the whole film. With em_fdfd_3d light: vacuum coupling of the '
                'waves, deformation by light (optomechanics). '
                'A time_dependent study solves the full film with waves of any height; mode_nonlinearity gives the frequency '
                'shift with the height. Holes, slots and gaps full of helium are drawn and selected in a filled_volume feature, '
                "or found by the run (hole_filling 'automatic': they fill and empty with the amount of helium); otherwise "
                'one that closes by itself is refused with that hint. The curvature energy of the liquid on a bent '
                'solid is included (wall_curvature). Helium that gathers in inner corners: corner_helium. '
                'Vortices and persistent currents (vortex, persistent_current) split waves in the eigenfrequency study; with '
                'vortex_motion the vortices drift over all faces, edges and through holes, in a time_dependent study too, over '
                'a film that is at rest then. Not modelled: periodic (Bloch) cells.',
    summary='A superfluid helium film a few nanometres thick on the surface of 3D objects: its thickness, and its waves '
            '(third sound) with their frequencies, effective masses and response to a pressure. Draw the objects on a '
            'tetrahedron mesh.',
    group='fluid',
    settings=(_UP_DIRECTION, *COMMON_SETTINGS, *topic_settings(SURFACE_TYPE_NAME)),
    features=FEATURES,
    automatic_results=AUTOMATIC_RESULTS,
    material_properties=MATERIAL_PROPERTIES,
    material_schema={ALPHA_ARRAY: 0.0},
    state_fields=tuple(_FIELDS[name] for name in STATE_FIELD_NAMES),
    output_fields=tuple(_FIELDS.values()),
    source_slots=topic_slots(),
    eigen_searches=FILM_SEARCHES,
    supported_studies=(EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY,
                       *topic_studies(SURFACE_TYPE_NAME)),
    default_study={'type': EIGENFREQUENCY_STUDY},
    create=_create,
    validate=_validate,
    steps_in_time=lambda settings_values: True,
    fixed_time_step='its step follows the fastest waves of the film',
    memory_estimate=memory_estimate,
    time_estimate=time_estimate,
    dimensions=(3,),
    scalar_outputs=lambda settings_values, physics_spec: scalar_names(topic_scalars(SURFACE_TYPE_NAME),
                                                                       settings_values),
    scalar_outputs_help=scalars_help(topic_scalars(SURFACE_TYPE_NAME)),
    solver_roles=SOLVER_ROLES,
    backends=('gpu', 'cpu'),               # host solves either way; the element fields on the Domain's backend
    grids=_GRIDS,
    resonance_window_grids=_GRIDS,
    mesh_method=_mesh_method,
    film_solids=_film_solids,
    film_edges=_film_edges,
)
