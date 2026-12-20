"""The 'bem_exterior' feature of electrostatics and electric_currents on triangles (planar 2D or axisymmetric (r, z))
and tetrahedra: exact open space beyond the selected window faces by a FEM-BEM coupling (fem.bem_coupling; solver side
FEMPotentialMixin.set_bem_exterior, set_exterior_applied_field), optionally in a uniform applied field: Params, texts,
application, validation, memory and build-time estimates and the solve-method sentence. Rectangular cells take
none."""
import math

from ...core import time_estimate as te
from ...core.constants import FACES, FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...fem.bem_coupling import (MAX_BOUNDARY_DOFS, exterior_bytes, exterior_flops, exterior_pair_bytes,
                                 exterior_ring_functions, factor_fill_bytes)
from ...model.definition_helpers import element_order, is_axisymmetric, numpy_calls
from ...model.definition_infinite import INFINITE_ELEMENTS_FEATURE
from ...model.definition_periodic import PERIODIC_FEATURE
from ...model.geometry import expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path

BEM_EXTERIOR_FEATURE = 'bem_exterior'
GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
KINDS = ('currents', 'electrostatics')
_COEFFICIENT = {'currents': 'sigma_exterior', 'electrostatics': 'eps_r_exterior'}
_DOF_LIMIT = 50_000
_FACE_AREA = math.sqrt(3.0) / 4.0   # x h^2: an equilateral face of edge h
_SYMMETRY_FEATURE = 'symmetry'
_AXIS_FACE = 'x_lo'   # axisymmetric (r, z): the axis r = 0, no surface (neither an exterior face nor an image plane)


# ---- params ----
def _params(kind):
    if kind == 'currents':
        coefficient = Param(
            'sigma_exterior', 'float', 1.0, label='Exterior conductivity', unit='S/m', min=0.0, min_exclusive=True,
            follows_parameters=True,
            help='Conductivity of the homogeneous medium filling all space beyond the exterior faces (e.g. soil '
                 'around a grounding electrode). Follows reuse_build (the unit block is kept, the operator '
                 're-factorised).',
            tip='Electrical conductivity of the unbounded medium outside the drawn window.')
    else:
        coefficient = Param(
            'eps_r_exterior', 'float', 1.0, label='Exterior relative permittivity', unit='1', min=0.0,
            min_exclusive=True, follows_parameters=True,
            help='Relative permittivity of the homogeneous dielectric filling all space beyond the exterior faces '
                 '(vacuum / air 1). Follows reuse_build (the unit block is kept, the operator re-factorised).',
            tip='Permittivity, relative to vacuum, of the unbounded medium outside the drawn window.')
    limit = Param(
        'max_boundary_dofs', 'int', MAX_BOUNDARY_DOFS, label='Boundary dof limit', min=1, max=_DOF_LIMIT,
        help='Refuse a build with more FEM dofs on the exterior faces (the block is dense: 8 n^2 bytes, 72 MB at '
             '3,000, plus its fill in the factorisation, ~n^3 / 3 flops; the boundary elements under it ~2 n panels '
             'with a dense n_p x n_p Cholesky). Raise it knowingly; the build also refuses a block larger than the '
             'free host memory.',
        tip='Largest number of mesh values on the exterior faces the build accepts.')
    return (coefficient, limit, *_APPLIED_PARAMS)


_APPLIED_HELP = (
    'Uniform applied field far away (E0 [V/m], the field of distant electrodes), {axis} component: the potential '
    'tends to applied_potential - E0 . x at infinity (x the model coordinates) and the exterior carries only what the '
    'structure adds (the incident potential enters the boundary-element right-hand side). The window faces outside '
    'the exterior must fit it: E0 parallel to an insulating plane (no condition, symmetry), normal to a grounded one '
    '(0 V voltage) with applied_potential - E0 . x = 0 on it (a grounded x_lo at x = 0: applied_potential 0). Planar '
    '2D: x / y only, and without a grounded plane the potential level stays free (a voltage reference is still '
    'needed). Axisymmetric (r, z): applied_field_y only (along the axis z; a grounded plane z = const needs it, an '
    'insulating one cannot take it). Follows reuse_build (a new right-hand side, no re-assembly).')
_APPLIED_PARAMS = tuple(
    Param(f'applied_field_{axis}', 'float', 0.0, label=f'Applied field, {axis} component', unit='V/m',
          follows_parameters=True, help=_APPLIED_HELP.format(axis=axis),
          tip=f'Strength along {axis} of a uniform field imposed from far away; 0 for none.')
    for axis in 'xyz') + (
    Param('applied_potential', 'float', 0.0, label='Applied potential at the origin', unit='V',
          follows_parameters=True,
          help='Potential of the applied field at the coordinate origin (x = y = z = 0): far away the potential tends '
               'to applied_potential - E0 . x. With the field 0 and this value set, 3D and axisymmetric: the potential '
               'at infinity (planar 2D: no effect without a grounded plane, where the level is free; validation '
               'warns). A grounded plane outside the exterior needs the applied potential 0 V on it.',
          tip='Potential of the imposed far field at the coordinate origin.'),)
_APPLIED_NAMES = tuple(param.name for param in _APPLIED_PARAMS)


# ---- application ----
def _apply(kind):
    name = _COEFFICIENT[kind]

    def apply(ctx, solver, feature_spec, values, selection):
        """solver.set_bem_exterior on the selected outer faces (none selected: every window face), its coefficient
        following a reused sweep build (set_exterior_coefficient)."""
        setter = getattr(solver, 'set_bem_exterior', None)
        if setter is None or ctx.domain.grid_kind not in GRIDS:
            raise ValueError(f"{BEM_EXTERIOR_FEATURE} '{feature_spec.name}' needs a triangle or tetrahedron mesh")
        faces = tuple(selection.outer_faces) if selection is not None and selection.outer_faces else None
        if faces is None:
            faces = _window_faces(ctx.domain.grid_kind == TETRAHEDRON_MESH, getattr(solver, 'axisymmetric', False))
        setter(faces, values[name], max_boundary_dofs=values['max_boundary_dofs'])
        ctx.follow_parameters(feature_spec.params, values, (name,), solver.set_exterior_coefficient, solver,
                              f"feature '{feature_spec.name}'")
        dimensions = 3 if ctx.domain.grid_kind == TETRAHEDRON_MESH else 2

        def applied(field_x, field_y, field_z, potential):
            if dimensions == 2 and field_z:
                raise ValueError(f"{BEM_EXTERIOR_FEATURE} '{feature_spec.name}': applied_field_z needs a 3D model, "
                                 f'got {field_z!r}')
            solver.set_exterior_applied_field((field_x, field_y, field_z)[:dimensions], potential)
        applied(*(values[key] for key in _APPLIED_NAMES))
        ctx.follow_parameters(feature_spec.params, values, _APPLIED_NAMES, applied, solver,
                              f"feature '{feature_spec.name}'")
        return None
    return apply


# ---- validation ----
def _entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


def _window_faces(three_d, axisymmetric) -> tuple:
    """The window faces that are surfaces: FACES_3D / FACES, axisymmetric without the axis x_lo."""
    window = FACES_3D if three_d else FACES
    return tuple(face for face in window if not (axisymmetric and face == _AXIS_FACE))


def exterior_faces(spec, feature, axisymmetric=False) -> tuple:
    """(exterior faces, plane faces) of a bem_exterior feature: its selected outer faces (none: every window face) and
    the other window faces (infinite planes by images); axisymmetric: the axis x_lo is neither."""
    window = _window_faces(spec.is_3d, axisymmetric)
    selected = _entities(spec, feature.selection) & set(window)
    faces = tuple(face for face in window if face in selected) or window
    return faces, tuple(face for face in window if face not in faces)


def enabled_exterior(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == BEM_EXTERIOR_FEATURE]


def _plane_problem(vctx, physics_type, feature) -> str | None:
    """Why `feature` cannot hold an infinite plane (None: it can: a symmetry face, a 0 V voltage without a Stern
    layer)."""
    if feature.type == _SYMMETRY_FEATURE:
        return None
    if feature.type != 'voltage':
        return f'{feature.type} (an infinite plane is insulating or grounded only)'
    values = vctx.values(physics_type.feature_type(feature.type).params, feature.params) or {}
    if (values.get('drive') or 'voltage') != 'voltage':
        return 'a floating / charge / current drive (an infinite plane carries no tied electrode)'
    if float(values.get('stern_thickness') or 0.0) > 0.0:
        return 'a Stern layer (an infinite plane is insulating or grounded only)'
    if (values.get('waveform') or 'none') != 'none':
        return 'a driven waveform (an infinite plane is grounded at 0 V)'
    if float(values.get('voltage') or 0.0) != 0.0:
        return f"voltage {values.get('voltage')!r} (a plane is grounded at 0 V: its images fix it there)"
    return None


def _issues(kind):
    """validate hook: one per physics; no infinite elements or periodic conditions; no other feature on an exterior
    face; plane faces (the window faces it leaves out) one per axis, insulating (nothing, symmetry) or grounded (a 0 V
    voltage); axisymmetric: not the axis x_lo, planes z = const only; a warning for an applied_potential that cannot
    act (planar 2D without a grounded plane)."""
    def issues_of(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        issues = []
        features = enabled_exterior(physics_spec)
        if features and features[0] is not feature_spec:
            issues.append(Issue('error', path, f"one {BEM_EXTERIOR_FEATURE} per physics: '{features[0].name}' "
                                               'already sets it (select all its faces in one feature)'))
        physics_type = vctx.registry.physics_type(physics_spec.type)
        settings = vctx.values(physics_type.settings, physics_spec.settings) or {}
        axisymmetric = is_axisymmetric(settings)
        for feature in physics_spec.features:
            if feature.enabled and feature.type in (INFINITE_ELEMENTS_FEATURE, PERIODIC_FEATURE):
                issues.append(Issue('error', path, f"{feature.type} '{feature.name}' beside a BEM exterior: keep one "
                                                   'open boundary (the exterior images the other window faces as '
                                                   'infinite planes, which a periodic cell has not)'))
        faces, planes = exterior_faces(vctx.spec, feature_spec, axisymmetric)
        if axisymmetric:
            if _AXIS_FACE in _entities(vctx.spec, feature_spec.selection):
                issues.append(Issue('error', path, f'{_AXIS_FACE} is the axis r = 0 in axisymmetric geometry, no '
                                                   'surface: leave it out (the faces z = const close the exterior '
                                                   'boundary there)'))
            radial = [face for face in planes if face[0] == 'x']
            if radial:
                issues.append(Issue('error', path, f"{', '.join(radial)} (r = const) lies outside the exterior "
                                                   'faces: an axisymmetric exterior takes infinite planes z = const '
                                                   'only (y_lo / y_hi; a mirror in r is no surface of revolution): '
                                                   'select it'))
        axes = [face[0] for face in planes]
        doubled = sorted({axis for axis in axes if axes.count(axis) > 1})
        if doubled:
            issues.append(Issue('error', path, f"both {', '.join(doubled)} faces lie outside the exterior faces: two "
                                               'opposite infinite planes would need infinitely many images; put one '
                                               'of each pair in the exterior'))
        for feature in physics_spec.features:
            if not feature.enabled or feature is feature_spec:
                continue
            selected = _entities(vctx.spec, feature.selection)
            on_exterior = sorted(selected & set(faces))
            if on_exterior:
                issues.append(Issue('error', path, f"{feature.type} '{feature.name}' sits on the exterior faces "
                                                   f"{', '.join(on_exterior)}: open space lies beyond them (no other "
                                                   'face condition)'))
            on_plane = sorted(selected & set(planes))
            if on_plane:
                problem = _plane_problem(vctx, physics_type, feature)
                if problem is not None:
                    issues.append(Issue('error', path, f"{feature.type} '{feature.name}' on {', '.join(on_plane)}: "
                                                       'a window face outside the exterior is an infinite plane; it '
                                                       f'takes no {problem}'))
        grounded = _grounded_faces(vctx, physics_spec)
        issues.extend(Issue('error', path, text)
                      for text in _applied_problems(vctx, planes, grounded, values, axisymmetric))
        potential = float((values or {}).get('applied_potential') or 0.0)
        if potential and not vctx.spec.is_3d and not axisymmetric and not grounded & set(planes):
            issues.append(Issue('warning', path, f'applied_potential {potential:g} V has no effect in planar 2D '
                                                 'without a grounded plane: the net flux into the exterior is held '
                                                 'at 0 and the potential at infinity is free, so the voltage '
                                                 'reference sets the level and only applied_field_x / _y act (the '
                                                 'solution is that of applied_potential 0). It counts in 3D, '
                                                 'axisymmetric, or beside a grounded plane (where it must vanish on '
                                                 'the plane); set it to 0 here.'))
        return issues
    return issues_of


def _grounded_faces(vctx, physics_spec) -> set:
    """Entities of the enabled voltage features (on a plane face: a grounded plane; _plane_problem checks it is
    0 V)."""
    grounded = set()
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'voltage':
            grounded |= _entities(vctx.spec, feature.selection)
    return grounded


def _applied_problems(vctx, planes, grounded, values, axisymmetric=False) -> list:
    """The applied field against the planes (set_exterior_applied_field checks the potential level at the solve): no
    z component in 2D, no r (x) component axisymmetric, parallel to an insulating plane, normal to a grounded one (a
    plane face in `grounded`: _grounded_faces)."""
    field = {axis: float((values or {}).get(f'applied_field_{axis}') or 0.0) for axis in 'xyz'}
    problems = []
    if not vctx.spec.is_3d and field['z']:
        problems.append('applied_field_z needs a 3D model (planar 2D: x / y only)')
    if axisymmetric and field['x']:
        problems.append('an axisymmetric applied field lies along the axis: applied_field_x (radial) must be 0, '
                        'applied_field_y is the z component')
    for face in planes:
        axis = face[0]
        if face in grounded:
            others = [other for other in 'xyz' if other != axis and field[other]]
            if others:
                problems.append(f"the grounded plane {face} needs the applied field normal to it (applied_field_"
                                f"{', applied_field_'.join(others)} must be 0)")
        elif field[axis]:
            problems.append(f'the insulating plane {face} needs the applied field parallel to it (applied_field_{axis} '
                            'must be 0)')
    return problems


# ---- estimates ----
def _surface(faces, extent, three_d) -> float:
    """Area (3D) / length (2D) of the window faces `faces` of a mesh extent (x0, x1, y0, y1[, z0, z1])."""
    axes = 'xyz' if three_d else 'xy'
    sizes = {axis: float(extent[2 * index + 1] - extent[2 * index]) for index, axis in enumerate(axes)}
    total = 0.0
    for face in faces:
        others = [size for axis, size in sizes.items() if axis != face[0]]
        total += math.prod(others)
    return total


def _sizes(faces, planes, mesh, order) -> tuple:
    """(panels, trace dofs, image sets) guessed for exterior faces on a mesh estimate: facets at the largest element
    size (meshes coarsen outward), P2 split 2x (2D, rings too) / 4x (3D); trace dofs ~ panels (2D) / panels / 2 (3D);
    2^planes sets."""
    three_d = getattr(mesh, 'kind', TRIANGLE_MESH) == TETRAHEDRON_MESH
    extent = getattr(mesh, 'extent', None)
    spacing = float(getattr(mesh, 'dx_max', 0.0) or 0.0)
    if not extent or not spacing > 0.0:
        return 0.0, 0.0, 1
    size = _surface(faces, extent, three_d)
    n_sets = 2 ** len(planes)
    if three_d:
        panels = size / (_FACE_AREA * spacing * spacing) * (4.0 if order == 2 else 1.0)
        return panels, 0.5 * panels, n_sets
    panels = size / spacing * (2.0 if order == 2 else 1.0)
    return panels, panels, n_sets


def _memory(values, n_selected_cells, mesh, context):
    """Host: the build peak (dense single layer, double layer / Schur rows, the hypersingular block, its transient
    Z^T Z), the kept unit block, and the block in the FEM operator (CSR terms, slot maps, factor fill); sizes guessed
    at P2 from the window extent and the largest element size (_sizes)."""
    features = enabled_exterior(context.physics_spec)
    if not features or getattr(mesh, 'kind', None) not in GRIDS:
        return MemoryEstimate()
    faces, planes = exterior_faces(context.spec, features[0], is_axisymmetric(context.physics_spec.settings))
    panels, dofs, _ = _sizes(faces, planes, mesh, 2)
    return MemoryEstimate.from_items(host_items=(
        ('BEM exterior build peak (single layer, Schur rows, hypersingular block; float64)',
         exterior_bytes(panels, dofs)),
        ('BEM exterior unit Steklov block (float64 n^2)', int(FLOAT64_BYTES * dofs * dofs)),
        ('BEM exterior block in the operator (CSR terms, slot maps, factor fill)', factor_fill_bytes(dofs))))


def exterior_build_time(settings_values, mesh, context, shapes):
    """build_time_estimate part: the pair integrals (single / double layer, curl products over every image set), the
    dense Cholesky and Schur products, and the block's fill in the first factorisation (n^3 / 3); sizes guessed from
    the window extent and the largest element size (_sizes); axisymmetric: ring panels, their complete elliptic
    integrals (bem_coupling.exterior_ring_functions, priced as electrostatics_bem's ring entries:
    definition_bem.elliptic_parts) and the cosine Galerkin pass."""
    from .definition_bem import elliptic_parts
    features = enabled_exterior(context.physics_spec)
    if not features or mesh.kind not in GRIDS:
        return te.TimeEstimate()
    ring = is_axisymmetric(settings_values)
    faces, planes = exterior_faces(context.spec, features[0], ring)
    panels, dofs, n_sets = _sizes(faces, planes, mesh, element_order(settings_values))
    if not panels:
        return te.TimeEstimate(not_estimated=('BEM exterior (no window extent or element size)',))
    flops = exterior_flops(panels, dofs, n_sets) + dofs ** 3 / 3.0
    elliptic = elliptic_parts(exterior_ring_functions(panels, n_sets)) if ring else ()
    return te.TimeEstimate((te.TimeItem('BEM exterior: pair integrals, dense Cholesky and Schur block', 'build', 1.0,
                                        'exact', (te.HostStream(exterior_pair_bytes(panels, n_sets, ring)),
                                                  te.DenseFlops(flops, host=True),
                                                  numpy_calls((120 if ring else 80) * n_sets), *elliptic)),))


def with_exterior_build_time(build_time):
    """A build_time_estimate summing `build_time` and exterior_build_time."""
    def estimate(settings_values, mesh, context, shapes):
        return te.combine((build_time(settings_values, mesh, context, shapes),
                           exterior_build_time(settings_values, mesh, context, shapes)))
    return estimate


def exterior_solve_text(physics_spec) -> str:
    """The solve-method sentence of an enabled bem_exterior ('' without)."""
    if not enabled_exterior(physics_spec):
        return ''
    return (' Boundary elements on the exterior faces replace the open space beyond them by one dense block on '
            'their mesh values (the exact far field of a homogeneous medium), added to the matrix before it is '
            'factorised.')


# ---- texts and the feature ----
_SUMMARY = ('Makes the selected outer faces open to an unbounded homogeneous medium, exactly, by boundary elements: '
            'the field leaves the drawn window as if the space continued forever.')
_MEDIUM = {'currents': 'conductivity sigma_exterior (soil around a grounding electrode, a bath)',
           'electrostatics': 'permittivity eps0 eps_r_exterior (air around electrodes)'}
_FLUX = {'currents': 'current', 'electrostatics': 'charge'}
_MATRIX = {'currents': 'conductance_matrix', 'electrostatics': 'capacitance_matrix'}


def _description(kind) -> str:
    flux, matrix = _FLUX[kind], _MATRIX[kind]
    return (
        'FEM-BEM coupling (fem.bem_coupling): beyond the selected outer faces (none selected: every window face) lies '
        f'a homogeneous unbounded medium of {_MEDIUM[kind]}; its Laplace exterior is solved exactly by boundary '
        'elements on those faces (symmetric Costabel coupling: single layer, double layer and hypersingular operators '
        'of P1 traces on flat or ring panels, P2 faces split at their midpoints) and enters the FEM matrix as one '
        'dense symmetric block on the face dofs (no extra unknowns; 8 n^2 bytes, refused beyond max_boundary_dofs or '
        'the free host memory). An alternative to infinite elements without a layer to mesh: the window can hug the '
        'structure. The other window faces are infinite planes by images, at most one per axis: insulating (no '
        'condition, or a symmetry face) or grounded (a voltage feature at 0 V: the reference; its '
        f'{flux} result counts the window part of the plane only, {matrix} balances the whole plane). 3D and '
        f'axisymmetric: the potential is 0 at infinity (a voltage reference: the {flux} to infinity leaves the '
        'terminal balance there). Axisymmetric (r, z): ring panels (the 3D exterior of the bodies of revolution: the '
        'single layer, double layer and hypersingular operators averaged over the rings, complete elliptic '
        'integrals); x_lo is the axis (no face: the faces z = const close the boundary there), so the exterior holds '
        'x_hi and the y faces it is given, the planes are z = const only, the applied field is axial '
        f'(applied_field_y), and the {flux} is that of the whole rings. Planar 2D: the net {flux} into the exterior '
        f'is held at 0 (a net line {flux} has a potential growing like ln r) and the potential at infinity is free, '
        'so a voltage reference is needed (a voltage feature, or a grounded plane). applied_field_x / _y / _z and '
        'applied_potential impose a uniform field from far away (V -> applied_potential - E0 . x at infinity: a '
        'dielectric or a conductor in a uniform field); the exterior carries only the scattered part, the incident '
        'potential enters the right-hand side, and it must fit the planes (parallel to an insulating one, normal to a '
        'grounded one and 0 V on it). The elements beside the exterior faces must be solved (conducting / '
        'dielectric). Not with infinite elements, periodic conditions, other conditions on the exterior faces, moving '
        'meshes or rectangular cells; one per physics.')


def bem_exterior_feature(kind) -> FeatureType:
    """The 'bem_exterior' FeatureType of electrostatics / electric_currents ('electrostatics' / 'currents') on
    triangles and tetrahedra."""
    if kind not in KINDS:
        raise ValueError(f'bem_exterior kind must be one of {KINDS}, got {kind!r}')
    return FeatureType(BEM_EXTERIOR_FEATURE, 'Open exterior (boundary elements)', 'boundary_condition', 'boundary',
                       params=_params(kind), allow_interior=False, min_entities=0,   # none: every window face
                       summary=_SUMMARY, description=_description(kind),
                       apply=_apply(kind), validate=_issues(kind), memory_estimate=_memory,
                       memory_estimate_context=True, grids=GRIDS)


__all__ = ('BEM_EXTERIOR_FEATURE', 'bem_exterior_feature', 'enabled_exterior', 'exterior_build_time',
           'exterior_faces', 'exterior_solve_text', 'with_exterior_build_time')
