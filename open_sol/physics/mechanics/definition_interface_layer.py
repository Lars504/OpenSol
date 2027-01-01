"""Features of the element-mesh solids (solid_mechanics, solid_mechanics_3d, nonlinear_solid, nonlinear_solid_3d) on
surfaces and interfaces: spring_support (springs and dampers per area to ground), elastic_layer (a thin layer between
two touching bodies) and, in the nonlinear solids, cohesive_interface (a layer that debonds): params, apply, results,
validation, and with_interface_layers, the wrapper of the types' create that doubles the interface dofs before any
feature is applied. The runtime: interface_solids.py, interface_terms.py, cohesive.py."""
import functools

import numpy as np

from ...core.backend import to_host
from ...core.constants import TETRAHEDRON_MESH
from ...fem.object_surfaces import selected_facets
from ...model.definition_helpers import merged_materials
from ...model.expressions import ExpressionError, compile_expression
from ...model.geometry import CAD_KIND, expand_entities, material_selections, point_z
from ...model.schema import (FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue,
                             Param, feature_path)
from .cohesive import MIXED_LAWS, ZONE_ELEMENTS, CohesiveLaw
from .definition_common import (_solid_settings, background_context, harmonic_support_result, plain_value,
                                stiff_material_names)
from .definition_object_surfaces import CUT_TEXT

SPRING_FEATURE = 'spring_support'
LAYER_FEATURE = 'elastic_layer'
COHESIVE_FEATURE = 'cohesive_interface'
INTERFACE_FEATURES = (LAYER_FEATURE, COHESIVE_FEATURE)
_THERMAL_COUPLING = 'heat_solid_thermal_strain'   # the one coupling a solid with doubled interface nodes takes
_STRUCTURE_COUPLING = 'structure_coupling'         # the acoustics' feature
_MODAL_ONLY = ('duffing_coefficients', 'duffing_response', 'kerr_coefficients', 'electrostatic_transducer')
_LOCAL, _AXES_MODE = 'normal_tangential', 'axes'
_FILM, _TYPED = 'film', 'stiffness'
FRONTS = 'crack_fronts'   # report: the energy release rate at the ends of initial_crack (crack_fronts.py)

_SPRING_RESULT = (
    "Result 'table' [feature, F_x, F_y{z}, area, u_max, energy] of the last static or time step: F the force of the "
    'springs (dynamics: and dampers) on the solid, area of the sprung surface, its largest displacement, the stored '
    'energy (planar: per m of depth or x thickness; axisymmetric: whole rings); after a frequency response the complex '
    'F per frequency.')


_FRONTS_TEXT = (
    'report crack_fronts: time, load_factor, x, y(, z) of the front, G_I (opening), G_II (slip in the direction the '
    'crack runs), (3D: G_III, slip along the front,) their sum G [J/m^2] and G_to_critical per front and converged '
    'step (3D: per mesh edge of the front); every report has front_x .., G_I .. of the front with the largest G now as '
    'extras. '
    "Refine at the front to a quarter of Young's modulus / layer stiffness (a warning names a mesh that is "
    'too coarse). ')


# ---- selections ----
def _facets(ctx, entities):
    return ctx.boundary_faces(entities) if ctx.domain.grid_kind == TETRAHEDRON_MESH else ctx.boundary_edges(entities)


def _facet_elements(mesh) -> np.ndarray:
    return mesh.face_elements if mesh.points.shape[1] == 3 else mesh.edge_elements


def _interface_facets(ctx, solver, feature_spec) -> tuple:
    """(facets, side-0 elements) of an interface feature: the outline facets of the selected objects between two solid
    elements (`against` set: whose other element lies in those objects); side 0 is the element inside the first
    selected object that holds one side only. ValueError without any."""
    from .interface_solids import stiff_elements
    mesh = ctx.domain.mesh
    selection = ctx.selection(feature_spec.selection, 'boundary')
    label = f"{feature_spec.type} '{feature_spec.name}'"
    facets = np.asarray(_facets(ctx, selection.objects), dtype=np.int64)
    pairs = _facet_elements(mesh)[facets].astype(np.int64)
    solid = stiff_elements(ctx.domain, solver._stiffness_arrays)
    kept = (pairs >= 0).all(axis=1) & solid[np.maximum(pairs, 0)].all(axis=1)
    facets, pairs = facets[kept], pairs[kept]

    def members(names):
        return np.asarray(to_host(ctx.domain_mask(names)), dtype=bool).reshape(-1)

    inside = np.full(len(facets), -1, dtype=np.int64)
    for name in selection.objects:
        first, second = members([name])[pairs].T
        decided = (inside < 0) & (first != second)
        inside[decided] = np.where(first, pairs[:, 0], pairs[:, 1])[decided]
    decided = inside >= 0
    against = list((feature_spec.params or {}).get('against') or ())
    if against:
        other = np.where(pairs[:, 0] == inside, pairs[:, 1], pairs[:, 0])
        decided &= members(against)[other]
    if not decided.any():
        raise ValueError(f"{label}: no mesh facet of the selected outlines lies between two solid elements"
                         f"{' of the two bodies' if against else ''}: the bodies must touch along a drawn outline and "
                         'both need a stiffness')
    return facets[decided], inside[decided]


def with_interface_layers(create, facets_of=None):
    """The physics type's create(ctx, physics_spec, values) whose solver has the dofs along the outlines of its enabled
    interface features doubled (the materials are applied before create, the features after it); facets_of {feature
    type: function(ctx, solver, feature_spec) -> facets}: further features that split the solid (cracks)."""
    facets_of = dict(facets_of or {})

    def facets(ctx, solver, feature):
        if feature.type in facets_of:
            return facets_of[feature.type](ctx, solver, feature)
        return _interface_facets(ctx, solver, feature)[0]

    @functools.wraps(create)
    def created(ctx, physics_spec, values):
        solver = create(ctx, physics_spec, values)
        features = [feature for feature in physics_spec.features
                    if feature.enabled and (feature.type in INTERFACE_FEATURES or feature.type in facets_of)]
        if features:
            solver.split_interfaces(np.unique(np.concatenate([facets(ctx, solver, feature) for feature in features])))
        return solver
    return created


# ---- points on a split, told from the drawing ----
_AROUND = 1e-6        # radius of the circle (3D: sphere) looked at around a point / smallest side of the domain
_ANGLES, _HEIGHTS = 720, 36   # directions around a point (an even number: half a step off the axes); 3D: latitudes
SPLIT_POINT_TEXT = 'lies on an interface or crack of the solid, which has two displacements there, one on each side'


def _directions(three_d) -> tuple:
    """(unit vectors (n, d), pairs (m, 2) of neighbours) that cover the circle or the sphere, none along an axis."""
    count = _ANGLES // 10 if three_d else _ANGLES
    angles = (np.arange(count) + 0.5) * 2.0 * np.pi / count
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    index = np.arange(count)
    if not three_d:
        return ring, np.column_stack([index, np.roll(index, -1)])
    heights = (np.arange(_HEIGHTS) + 0.5) * np.pi / _HEIGHTS
    vectors = np.concatenate([np.column_stack([np.sin(theta) * ring, np.full(count, np.cos(theta))])
                              for theta in heights])
    grid = np.arange(_HEIGHTS * count).reshape(_HEIGHTS, count)
    return vectors, np.concatenate([np.stack([grid, np.roll(grid, -1, axis=1)], axis=-1).reshape(-1, 2),
                                    np.stack([grid[:-1], grid[1:]], axis=-1).reshape(-1, 2)])


def _line_cuts(values, point, radius, vectors, pairs) -> np.ndarray:
    """Bool per pair of directions: a drawn line leaves the point between them (2D)."""
    cut = np.zeros(len(pairs), dtype=bool)
    ends = np.array([[values['x0'], values['y0']], [values['x1'], values['y1']]], dtype=np.float64) - point
    chord = ends[1] - ends[0]
    share = np.clip(-(ends[0] @ chord) / max(float(chord @ chord), 1e-300), 0.0, 1.0)
    if np.linalg.norm(ends[0] + share * chord) > 1e-3 * radius:
        return cut
    for end in ends[np.linalg.norm(ends, axis=1) > radius]:
        side = vectors[:, 0] * end[1] - vectors[:, 1] * end[0]
        cut |= (side[pairs[:, 0]] * side[pairs[:, 1]] < 0.0) & (vectors[pairs[:, 0]] @ end > 0.0)
    return cut


def points_on_split(vctx, physics_spec, names) -> list:
    """The point objects of `names` at which the enabled interface and crack features of this solid give it more than
    one displacement, told from the drawing as the mesh splits it (fem.interface_layers): around the point the solid
    falls into several parts once the interfaces are cut. A point where an interface ends inside the solid keeps one."""
    from ...model.boundary_locator import GeometryLocator
    from .definition_fracture import CRACK_FEATURE
    features = [feature for feature in physics_spec.features
                if feature.enabled and feature.type in (*INTERFACE_FEATURES, CRACK_FEATURE)]
    points = {name: vctx.shapes[name].values for name in names
              if name in vctx.shapes and vctx.shapes[name].kind == 'point'}
    if (not features or not points or vctx.domain_size is None
            or any(shape.kind == CAD_KIND for shape in vctx.shapes.values())):   # no test of points: left to the build
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    sides = np.array([side for side in (*vctx.domain_size, vctx.size_z) if side is not None], dtype=np.float64)
    locator = GeometryLocator(vctx.shapes, material_selections(vctx.spec, failed=()), dimensions=sides.size)
    stiff = set(stiff_material_names(vctx.spec, _solid_settings(vctx, physics_spec)))
    stiff = np.array([False, *(material.name in stiff for material in vctx.spec.materials)])
    vectors, pairs = _directions(sides.size == 3)
    radius, found = _AROUND * float(sides.min()), []
    for name, values in points.items():
        point = np.array([values['x'], values['y'], *([point_z(values, vctx.size_z)] if sides.size == 3 else [])],
                         dtype=np.float64)
        around = point + radius * vectors
        solid = ((around >= 0.0) & (around <= sides)).all(axis=1) & stiff[locator.material_index(*around.T)]
        joined = solid[pairs].all(axis=1)
        cut = np.zeros(len(pairs), dtype=bool)
        for feature in features:
            objects = vctx.objects(feature.selection)
            if feature.type == CRACK_FEATURE:
                for line in objects:
                    if line in vctx.shapes and vctx.shapes[line].kind == 'line':
                        cut |= _line_cuts(vctx.shapes[line].values, point, radius, vectors, pairs)
                continue
            against = vctx.objects((feature.params or {}).get('against') or ())
            beside = locator.inside(against)(*around.T) if against else np.ones(len(around), dtype=bool)
            for name_inside in objects:
                inside = locator.inside([name_inside])(*around.T)[pairs]
                other = np.where(inside[:, 0], pairs[:, 1], pairs[:, 0])
                cut |= (inside[:, 0] != inside[:, 1]) & beside[other]
        cut &= joined
        if not cut.any():
            continue
        links = pairs[joined & ~cut]
        _, labels = connected_components(coo_matrix((np.ones(len(links)), links.T), shape=(len(around),) * 2),
                                         directed=False)
        if np.unique(labels[solid]).size > 1:
            found.append(name)
    return found


def split_probe_issues(vctx, physics_spec, feature_spec) -> list:
    """Warning for a probe at a point where the solid has two displacements."""
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f"{feature_spec.type}: point '{name}' {SPLIT_POINT_TEXT}; the probe reads one of them, and which one "
                  'depends on the mesh. Move the point a little into the body you mean, or read opening and slip from '
                  "the result table of the interface (report 'points')")
            for name in points_on_split(vctx, physics_spec, vctx.objects(feature_spec.selection))]


# ---- params ----
def _per_area(name, default, label, unit, help_text, tip, visible) -> Param:
    return Param(name, 'float', default, label=label, unit=unit, min=0.0, help=help_text, tip=tip, visible_if=visible)


def _spring_params(axes) -> tuple:
    local, axis_wise = (('directions', (_LOCAL,)),), (('directions', (_AXES_MODE,)),)
    stiffness, damping = 'Pa/m', 'Pa s/m'
    return (
        Param('directions', 'choice', _LOCAL, label='Directions', choices=(_LOCAL, _AXES_MODE),
              choice_labels=((_LOCAL, 'Normal and tangential'), (_AXES_MODE, 'Along the axes')),
              help='normal_tangential: along the outward normal of the undeformed surface and in the surface; axes: '
                   'along the model axes.',
              tip='Whether the springs act along the surface normal and in the surface, or along x, y (and z).'),
        _per_area('k_normal', 1e12, 'Normal stiffness', stiffness, 'Force per area and displacement along the normal '
                  '(both ways: it also pulls). The default is a placeholder.',
                  'How hard the support resists motion into and out of the surface, per area.', local),
        _per_area('k_tangential', 0.0, 'Tangential stiffness', stiffness, 'Force per area and displacement in the '
                  'surface.', 'How hard the support resists sliding along the surface, per area.', local),
        *(_per_area(f'k_{axis}', 0.0, f'Stiffness {axis}', stiffness, f'Force per area and displacement along {axis}.',
                    f'How hard the support resists motion along {axis}, per area.', axis_wise) for axis in axes),
        _per_area('c_normal', 0.0, 'Normal damping', damping, 'Force per area and velocity along the normal (frequency '
                  'response and time integration with inertia).', 'Viscous damping of motion into and out of the '
                  'surface, per area.', local),
        _per_area('c_tangential', 0.0, 'Tangential damping', damping, 'Force per area and velocity in the surface.',
                  'Viscous damping of sliding along the surface, per area.', local),
        *(_per_area(f'c_{axis}', 0.0, f'Damping {axis}', damping, f'Force per area and velocity along {axis}.',
                    f'Viscous damping of motion along {axis}, per area.', axis_wise) for axis in axes))


_AGAINST_PARAM = Param(
    'against', 'names', (), label='Other body', ref_kind='geometry',
    help='Domain objects on the other side: only the part of the selected outlines that touches them. Empty: every '
         'part of the outlines that touches another solid element.',
    tip='The body the layer connects to. Leave empty to use every place where the selected objects touch another '
        'solid.')

_FILM_VISIBLE, _TYPED_VISIBLE = (('specify', (_FILM,)),), (('specify', (_TYPED,)),)
_STIFFNESS_PARAMS = (
    Param('specify', 'choice', _FILM, label='Stiffness from', choices=(_FILM, _TYPED),
          choice_labels=((_FILM, 'Thickness and elastic constants'), (_TYPED, 'Typed in')),
          help='film: k_n = E (1 - nu) / ((1 + nu) (1 - 2 nu)) / t and k_t = G / t of a layer much thinner than wide '
               'and much softer than the bodies, which stop its in-plane strain (constrained film: near nu = 0.5 '
               'k_n is very large, while a narrow joint could still bulge at its edges). stiffness: k_normal and '
               'k_tangential typed in.',
          tip='Take the stiffness of the layer from its thickness and material, or type it in per area.'),
    Param('thickness', 'float', 10e-6, label='Layer thickness', unit='m', min=0.0, min_exclusive=True,
          visible_if=_FILM_VISIBLE, help='Thickness t of the layer. It is not drawn: the two bodies touch.',
          tip='Thickness of the adhesive or bond layer. Draw the two bodies touching each other, without a gap.'),
    Param('film_youngs_modulus', 'float', 3e9, label="Layer Young's modulus", unit='Pa', min=0.0, min_exclusive=True,
          visible_if=_FILM_VISIBLE, help='E of the layer material. The default is a placeholder.',
          tip='Stiffness of the layer material.'),
    Param('film_poisson_ratio', 'float', 0.35, label="Layer Poisson's ratio", unit='1', min=-0.99, max=0.4999,
          visible_if=_FILM_VISIBLE, help='nu of the layer material; k_n grows without bound towards 0.5.',
          tip="Poisson's ratio of the layer material. Close to 0.5 (rubber) a thin film is very stiff in tension."),
    _per_area('k_normal', 1e14, 'Normal stiffness', 'Pa/m', 'Normal traction per opening. The default is a '
              'placeholder.', 'Force per area for each metre the layer opens.', _TYPED_VISIBLE),
    _per_area('k_tangential', 1e14, 'Tangential stiffness', 'Pa/m', 'Shear traction per slip. The default is a '
              'placeholder.', 'Force per area for each metre the layer is sheared.', _TYPED_VISIBLE),
)


def _report_param(choices) -> Param:
    labels = {'summary': 'Summary', 'points': 'Along the interface', 'history': 'History (peel curve)',
              FRONTS: 'Crack fronts (energy release rate)'}
    return Param('report', 'choice', 'summary', label='Result table', choices=choices,
                 choice_labels=tuple((name, labels[name]) for name in choices),
                 help='summary: one row; points: one row per integration point with its position, opening, slip and '
                      'tractions' + ('; history: one row per converged increment' if 'history' in choices else '') +
                      '; crack_fronts: the energy release rate at every end of initial_crack inside the interface, one '
                      'row per front and converged step.',
                 tip='What the result table lists.')


_INITIAL_CRACK_PARAM = Param(
    'initial_crack', 'float', None, label='Initial crack where > 0', unit='1', optional=True,
    field_dependent=True,
    help='Expression of x, y (z in 3D) at the middle of each interface edge / face: debonded from the start '
         'where it is > 0 (e.g. a0 - x: up to x = a0). Empty: fully bonded. The crack ends at the nearest mesh '
         'edge.',
    tip='Marks the part that is already separated: the expression is above 0 there, for example a0 - x for a '
        'crack from the left end to x = a0.')

_COHESIVE_PARAMS = (
    Param('normal_strength', 'float', 30e6, label='Normal strength', unit='Pa', min=0.0, min_exclusive=True,
          help='Largest tensile traction S_n of the interface (mode I). The default is a placeholder.',
          tip='Pull per area at which the bond starts to fail.'),
    Param('shear_strength', 'float', 30e6, label='Shear strength', unit='Pa', min=0.0, min_exclusive=True,
          help='Largest shear traction S_t of the interface (mode II). The default is a placeholder.',
          tip='Shear per area at which the bond starts to fail.'),
    Param('toughness_normal', 'float', 300.0, label='Fracture energy, opening (G_Ic)', unit='J/m^2', min=0.0,
          min_exclusive=True, help='Energy per area G_Ic to separate the interface by opening. The default is a '
                                   'placeholder.', tip='Energy per area needed to peel the bond apart.'),
    Param('toughness_shear', 'float', 600.0, label='Fracture energy, shear (G_IIc)', unit='J/m^2', min=0.0,
          min_exclusive=True, help='Energy per area G_IIc to separate the interface by shear. The default is a '
                                   'placeholder.', tip='Energy per area needed to shear the bond apart.'),
    Param('mixed_mode', 'choice', MIXED_LAWS[0], label='Mixed-mode law', choices=MIXED_LAWS,
          choice_labels=((MIXED_LAWS[0], 'Benzeggagh-Kenane'), (MIXED_LAWS[1], 'Power law')),
          help='G_c at the mode ratio B = G_II / (G_I + G_II). benzeggagh_kenane: G_Ic + (G_IIc - G_Ic) B^eta; '
               'power_law: ((1 - B) / G_Ic)^a + (B / G_IIc)^a = 1 / G_c^a.',
          tip='How the fracture energies for opening and shear combine when both act.'),
    Param('mixed_mode_exponent', 'float', 1.75, label='Mixed-mode exponent', unit='1', min=0.0, min_exclusive=True,
          help='eta or a of mixed_mode, fitted to mixed-mode tests. The default is a placeholder.',
          tip='Exponent of the mixed-mode law, from a fit to tests.'),
    _INITIAL_CRACK_PARAM,
    Param('viscosity', 'float', 0.0, label='Viscous regularisation', unit='s', min=0.0,
          help='Relaxation time tau of the damage in a time_dependent study: tau dD_v / dt = D - D_v. 0: none. It '
               'steadies Newton through sudden failure and dissipates extra energy, so keep tau well below the loading '
               'time and check dissipated_energy / crack_area against the fracture energy.',
          tip='Small time constant that smooths sudden failure in time-dependent studies; 0 switches it off.'),
    _report_param(('summary', 'points', 'history', FRONTS)),
)


# ---- apply and results ----
def _spring_values(values, prefix, axes) -> tuple:
    if values['directions'] == _LOCAL:
        return 'normal', (values[f'{prefix}_normal'], values[f'{prefix}_tangential'])
    return 'axes', tuple(values[f'{prefix}_{axis}'] for axis in axes)


def _apply_spring(axes):
    def apply(ctx, solver, feature_spec, values, selection):
        damping = _spring_values(values, 'c', axes)
        return solver.add_spring_support(feature_spec.name, selected_facets(ctx, solver, selection),
                                         _spring_values(values, 'k', axes), damping if any(damping[1]) else None), \
            'summary'
    return apply


def _layer_stiffness(values) -> tuple:
    """(k_n, k_t) [Pa/m] of the values."""
    from .interface_terms import film_stiffness
    if values['specify'] == _FILM:
        return film_stiffness(values['thickness'], values['film_youngs_modulus'], values['film_poisson_ratio'])
    return values['k_normal'], values['k_tangential']


def _apply_layer(ctx, solver, feature_spec, values, selection):
    from .interface_terms import film_expansion
    opening = 0.0
    if values['specify'] == _FILM:
        opening = film_expansion(values['thickness'], values['film_expansion'], values['film_poisson_ratio'])
    facets, elements = _interface_facets(ctx, solver, feature_spec)
    return (solver.add_interface_layer(feature_spec.name, facets, elements, ('normal', _layer_stiffness(values)),
                                       opening=opening, debonded=_initial_crack(ctx, values['initial_crack'], facets),
                                       critical=values['critical_energy']), values['report'])


def _cohesive_law(values) -> CohesiveLaw:
    return CohesiveLaw(_layer_stiffness(values), (values['normal_strength'], values['shear_strength']),
                       (values['toughness_normal'], values['toughness_shear']), mixed=values['mixed_mode'],
                       exponent=values['mixed_mode_exponent'])


def _initial_crack(ctx, value, facets):
    """Bool per facet: the expression is > 0 at the facet's corner mean; None without one."""
    if value is None:
        return None
    mesh = ctx.domain.mesh
    nodes = mesh.faces if mesh.points.shape[1] == 3 else mesh.edges
    centres = mesh.points[nodes[facets]].mean(axis=1)
    namespace = {**ctx.parameters, **dict(zip(('x', 'y', 'z'), centres.T))}
    found = np.broadcast_to(np.asarray(compile_expression(str(value) if isinstance(value, (int, float)) else value)
                                       .evaluate(namespace), dtype=np.float64), (len(facets),))
    if not np.all(np.isfinite(found)):
        raise ValueError('initial_crack is not finite at some interface edge / face')
    return found > 0.0


def _apply_cohesive(ctx, solver, feature_spec, values, selection):
    facets, elements = _interface_facets(ctx, solver, feature_spec)
    return (solver.add_cohesive_interface(feature_spec.name, facets, elements, _cohesive_law(values),
                                          debonded=_initial_crack(ctx, values['initial_crack'], facets),
                                          viscosity=values['viscosity']), values['report'])


def _result(session, solver, runtime, feature_spec, options):
    term, report = runtime
    table = harmonic_support_result(solver, term)
    return solver.surface_table(term, report) if table is None else table


# ---- validation ----
def spring_held(vctx, physics_type, feature, axes) -> list:
    """[('domain', axis)] the enabled spring_support holds against rigid motion (support_holders' keys): the axes with
    a stiffness, every axis for normal / tangential springs (the build counts the motions left free)."""
    values = vctx.values(physics_type.feature_type(SPRING_FEATURE).params, feature.params)
    if values is None:
        return []
    if values['directions'] == _LOCAL:
        return [('domain', axis) for axis in axes] if values['k_normal'] or values['k_tangential'] else []
    return [('domain', axis) for axis in axes if values.get(f'k_{axis}')]


def _refused_settings(vctx, physics_spec) -> list:
    """What keeps springs and interface layers out of a linear solid."""
    settings = _solid_settings(vctx, physics_spec)
    named = (('geometric_nonlinearity', 'geometric_nonlinearity (use a nonlinear_solid type)'),
             ('piezoelectric', 'piezoelectric'), ('axial_wavenumber', 'axial_wavenumber (guided modes)'),
             ('azimuthal_order', 'azimuthal_order > 0'))
    refused = [text for name, text in named if settings.get(name)]
    if settings.get('formulation') == 'mixed':
        refused.append('formulation mixed')
    if any(settings.get(f'periodic_{axis}') for axis in 'xyz'):
        refused.append('periodic axes')
    if any(name.startswith('pml_') and value is True for name, value in settings.items()):
        refused.append('an elastic PML')
    refused.extend(sorted({feature.type for feature in physics_spec.features
                           if feature.enabled and feature.type in _MODAL_ONLY}))
    return refused


def _common_issues(vctx, physics_spec, feature_spec) -> list:
    refused = _refused_settings(vctx, physics_spec)
    path = feature_path(physics_spec, feature_spec)
    return [Issue('error', path, f"{feature_spec.type} is not available with {', '.join(refused)}")] if refused else []


def _validate_spring(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _common_issues(vctx, physics_spec, feature_spec)
    local = values['directions'] == _LOCAL
    names = [name for name in values if name[:2] in ('k_', 'c_')
             and name.endswith(('_normal', '_tangential')) == local]
    set_names = [name for name in names if values[name] != 0.0]
    if not set_names:
        issues.append(Issue('error', path, 'every stiffness and damping is 0: the spring support does nothing'))
    study = background_context(vctx, physics_spec).study_type
    dampers = [name for name in set_names if name.startswith('c_')]
    if dampers and study not in (FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY):
        issues.append(Issue('info', path, f"{', '.join(dampers)}: damping acts in a frequency response and in time "
                                          f'integration with inertia only; this {study} study ignores it'))
    return issues


def two_displacement_issues(vctx, physics_spec, feature_spec, where, allowed=(_THERMAL_COUPLING,)) -> list:
    """Error naming the couplings and features of other physics that read one displacement `where` the solid has two."""
    fluids = [physics.name for physics in vctx.spec.physics for feature in physics.features
              if feature.enabled and feature.type == _STRUCTURE_COUPLING
              and (feature.params or {}).get('solid_physics') == physics_spec.name]
    others = fluids + [coupling.name for coupling in vctx.spec.couplings
                       if coupling.enabled and physics_spec.name in (coupling.source, coupling.target)
                       and coupling.type not in allowed]
    if not others:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f'{feature_spec.type}: the solid has two displacements {where}, which {", ".join(others)} cannot '
                  f'read; only {" and ".join(allowed)} work{"" if len(allowed) > 1 else "s"} with it')]


def _interface_issues(vctx, physics_spec, feature_spec, values) -> list:
    path = feature_path(physics_spec, feature_spec)
    issues = _common_issues(vctx, physics_spec, feature_spec)
    try:
        selected = set(expand_entities(vctx.spec, feature_spec.selection))
    except (ValueError, TypeError):   # reported at the selection
        selected = set()
    shared = sorted(selected & set(values.get('against') or ()))
    if shared:
        issues.append(Issue('error', path, f"{', '.join(shared)} is both selected and in against: name the two bodies "
                                           'separately'))
    issues += two_displacement_issues(vctx, physics_spec, feature_spec, 'on the interface')
    if values['specify'] == _TYPED and not (values['k_normal'] or values['k_tangential']):
        issues.append(Issue('error', path, 'k_normal and k_tangential are both 0: the bodies are not connected (leave '
                                           'a gap between them instead)'))
    return issues + _crack_issues(vctx, path, values)


def _crack_issues(vctx, path, values) -> list:
    """The names of initial_crack, and what is set for a crack that is not there."""
    crack, issues = values['initial_crack'], []
    if crack is None:
        wanted = [name for name, set_ in (("report 'crack_fronts'", values['report'] == FRONTS),
                                          ('critical_energy', values.get('critical_energy') is not None)) if set_]
        return [Issue('error', path, f"{' and '.join(wanted)}: needs initial_crack, the part of the interface that is "
                                     'open from the start')] if wanted else []
    if not isinstance(crack, (int, float)):
        try:
            unknown = sorted(compile_expression(crack).names - set(vctx.parameters) - {'x', 'y', 'z'})
        except ExpressionError as exc:
            unknown = [str(exc)]
        if unknown:
            issues.append(Issue('error', path, f"initial_crack: {', '.join(unknown)} is not known here (parameters, x, "
                                               'y and z only)'))
    return issues


def _validate_cohesive(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _interface_issues(vctx, physics_spec, feature_spec, values)
    try:
        law = _cohesive_law(values)
    except ValueError as exc:
        return issues + [Issue('error', path, str(exc))]
    study = background_context(vctx, physics_spec).study_type
    if values['viscosity'] and study != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, f'viscosity acts in a {TIME_DEPENDENT_STUDY} study only'))
    if study == STATIONARY_STUDY and _solid_settings(vctx, physics_spec).get('load_steps') == 1:
        issues.append(Issue('warning', path, 'load_steps 1: damage follows the path of the load, so ramp it in several '
                                             'load_steps, by a prescribed displacement rather than a force'))
    moduli = [value for _, properties, _ in merged_materials(vctx) if properties is not None
              for value in (plain_value(properties.get('youngs_modulus'), vctx.parameters)
                            or plain_value(properties.get('c11'), vctx.parameters),)   # a crystal: E is close to c11
              if value is not None and value > 0.0]
    if moduli:
        zone = min(moduli) * law.g_1 / law.strength_n ** 2
        issues.append(Issue('info', path, f'the zone in which the bond softens is of the order of E G_Ic / '
                                          f'normal_strength^2 = {zone:.3g} m (for the softest material): the mesh '
                                          f'needs {ZONE_ELEMENTS} or more elements along it at the crack front (thin '
                                          'peeling layers have a shorter zone). A lower strength with the same '
                                          'fracture energies lengthens it and leaves the peel force nearly unchanged'))
    return issues


# ---- feature types ----
def spring_support_feature(grid, axes) -> FeatureType:
    """The spring_support FeatureType on mesh kind `grid` of a solid with the displacement `axes`."""
    return FeatureType(
        SPRING_FEATURE, 'Spring support', 'boundary_condition', 'boundary', params=_spring_params(axes),
        result_kind='table', grids=(grid,),
        summary='Rests the selected surfaces on springs (and dampers) per area, such as an elastic foundation or a '
                'soft mount.',
        description='Traction -(K u + C du/dt) per undeformed area on the solid facets of the selection (outer faces, '
                    'object outlines; parts between two solid elements are no surface and are skipped), K and C '
                    'constant along the undeformed normal / surface or the axes: springs pull as well as push. '
                    f'{CUT_TEXT} Counts as a support in the check for rigid motions. Statics, modes, buckling, '
                    'frequency response, time integration and the nonlinear solids. Rayleigh damping of the linear '
                    'solids also acts on the springs (K of the whole solid) and is not part of the reported force. ' +
                    _SPRING_RESULT.format(z=', F_z' if len(axes) == 3 else ''),
        apply=_apply_spring(axes), result=_result, validate=_validate_spring)


def elastic_layer_feature(grid) -> FeatureType:
    """The elastic_layer FeatureType on mesh kind `grid`."""
    return FeatureType(
        LAYER_FEATURE, 'Thin elastic layer', 'boundary_condition', 'boundary', allow_outer_faces=False,
        params=(_AGAINST_PARAM, *_STIFFNESS_PARAMS,
                Param('film_expansion', 'float', 0.0, label='Layer thermal expansion', unit='1/K',
                      visible_if=_FILM_VISIBLE,
                      help='Linear expansion alpha of the layer: heated by dT (the mean of the elements on both sides) '
                           'it opens freely by t alpha dT (1 + nu) / (1 - nu).',
                      tip='Thermal expansion of the layer material; heating then pushes the bodies apart.'),
                _report_param(('summary', 'points', FRONTS)), _INITIAL_CRACK_PARAM,
                Param('critical_energy', 'float', None, label='Critical energy release rate (G_c)', unit='J/m^2',
                      optional=True, min=0.0, min_exclusive=True,
                      help='Measured fracture energy of the bond at the mode of loading of its crack (it grows with '
                           'the share of shear); adds G_to_critical = G / G_c at the fronts of initial_crack. The '
                           'layer itself never breaks: a cohesive_interface does.',
                      tip='Energy per area it takes to open the bond further. The table then shows how close the crack '
                          'is to growing: at 1 it grows.')),
        result_kind='table', grids=(grid,),
        summary='Puts a thin glue, solder or oxide layer between two touching bodies without meshing it.',
        description='The displacement may jump across the interface of touching bodies (one doubled node per side; the '
                    'fields show the side of the first body at such a node), with the traction k_n [u_n] n + k_t [u_t] '
                    'per undeformed area: a layer much thinner than wide whose in-plane strain, membrane stiffness, '
                    'mass and edge zone are neglected. It carries tension and closes through itself in compression '
                    'only as far as k_n allows. Linear in the nonlinear solids too (small rotations of the interface). '
                    'A layer that ends inside the solid stays joined at its end. Draw the bodies touching: the later '
                    "object wins where they overlap. Result 'table' summary: F the force of the layer on the selected "
                    'object, area, opening_min / opening_max / slip_max, the largest normal and shear traction, the '
                    'stored energy; points: x, y(, z), opening, slip, traction_n, traction_t per integration point. No '
                    'result while a mode is shown. ' + _FRONTS_TEXT + 'G is half of traction times jump of the layer '
                    "at the front, each part with its own components (G_I: opening only), which is the model's exact "
                    'energy release rate. For a thin stiff layer it is that of a crack between bodies joined '
                    'directly. The open part carries no traction; in the nonlinear solids its faces press on each '
                    'other where they close, in the linear ones they pass through each other (warned).',
        apply=_apply_layer, result=_result, validate=_interface_issues)


def cohesive_interface_feature(grid) -> FeatureType:
    """The cohesive_interface FeatureType on mesh kind `grid` (nonlinear solids)."""
    return FeatureType(
        COHESIVE_FEATURE, 'Cohesive interface (delamination)', 'boundary_condition', 'boundary',
        allow_outer_faces=False, params=(_AGAINST_PARAM, *_STIFFNESS_PARAMS, *_COHESIVE_PARAMS), result_kind='table',
        grids=(grid,),
        summary='Bonds two touching bodies with an interface that softens and separates under load: delamination, '
                'peeling, debonding from an existing crack.',
        description='Thin layer (as elastic_layer, without thermal expansion) with a bilinear traction-separation law: '
                    'elastic up to the strengths (quadratic interaction of normal and shear traction), then linear '
                    'softening until the fracture energy of the mixed mode is spent. Damage never heals and does not '
                    'act in compression: the closed crack transmits pressure through k_n, without friction. '
                    'Load by a prescribed displacement in small steps: under a dead load, or where the crack jumps, no '
                    'equilibrium path may exist and the increment is halved until it fails (use inertia or viscosity '
                    "then). Result 'table' summary: F the force of the interface on the selected object, "
                    'interface_area, crack_area (fully debonded) and damaged_area (partly), in 2D lengths in m, '
                    'dissipated_energy, stored energy, opening_max, slip_max, the largest tractions, force_n (the '
                    'normal force summed along the interface); points adds the damage; history: time, load_factor, '
                    'force_n, crack_area, damaged_area, dissipated_energy, energy per converged increment. ' +
                    _FRONTS_TEXT + 'G is the energy per area the bond at the front of the initial crack has taken up, '
                    'stored and dissipated (the J integral around its softening zone); G_to_critical = G / G_c at its '
                    'mix of modes reaches 1 when the crack runs on from there and then stays (crack_area tells how '
                    'far).',
        apply=_apply_cohesive, result=_result, validate=_validate_cohesive)
