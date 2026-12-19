"""Physics-neutral 'force_calculation' feature: the force and torque on a selected body from the Maxwell stress of the
fields just outside it (core.maxwell_stress SurfaceFaces / surface_totals), unfolded over the model mirror planes the
body reaches, joined with its sector copies when it reaches a rotational sector cut (core.body_totals), about a
reference point. A type passes its stress-field reader (solver -> (flux, intensity): (D, E) or (B, H)) and texts to
force_feature_type and wraps its scalar_outputs with with_force_scalars; the runtime ForceTotal reports
<feature>_force_x .. _torque_z itself (model.solver_hooks.ScalarFeature, merged by the Session). Imports like
model.definition_helpers."""
# Rules (validation errors, build errors where geometry decides): 1D models and polar / spherical grids have no body
# surface here; 'all' is no body; azimuthal orders m != 0 are refused (the stress of cos(m phi) fields has no ring
# total of this form); two mirror planes normal to one axis (an endless row of images), a translational periodic cut
# (the body continues into the next cell) and an infinite-element layer under the body are refused. A body reaching a
# rotational sector cut joins all copies: only the axial force and the torque about the sector axis survive.
from functools import partial

import numpy as np

from ..core.backend import to_host
from ..core.body_totals import (FORCE_SUFFIXES, FORCE_SUFFIXES_2D, FORCE_SUFFIXES_AXISYMMETRIC, moment_about,
                                reached_planes, sector_totals, totals_scalars, unfold_totals)
from ..core.constants import TENSOR_MESH
from ..core.maxwell_stress import grid_surface, mesh_surface, surface_totals
from ..core.memory_estimate import BOOL_BYTES, FLOAT64_BYTES, INT64_BYTES, MemoryEstimate
from ..core.metric import ring_angle as metric_ring_angle
from ..core.mirror import mirror_faces
from .definition_helpers import azimuthal_order_of, is_axisymmetric
from .definition_infinite import INFINITE_ELEMENTS_FEATURE
from .definition_periodic import (PERIODIC_FEATURE, enabled_periodic, periodic_condition, periodic_conditions,
                                  periodic_faces)
from .expressions import is_identifier
from .geometry import bounding_box, expand_entities, z_extent
from .schema import FeatureType, Issue, Param, feature_path, resolve_values

FORCE_FEATURE = 'force_calculation'
_REACH_RTOL = 1e-9   # x the longest window side: a bounding box this close to a window face reaches it


def declared_force_suffixes(dims, axisymmetric) -> tuple:
    """core.body_totals suffixes of a run in `dims` (2 or 3; the model's dimensions for a type running in both):
    axisymmetric FORCE_SUFFIXES_AXISYMMETRIC, planar 2D FORCE_SUFFIXES_2D, 3D all six. ValueError for another dims."""
    if dims == 3:
        return FORCE_SUFFIXES
    if dims != 2:
        raise ValueError(f'{FORCE_FEATURE}: force suffixes need the model dimensions 2 or 3, got {dims!r}')
    return FORCE_SUFFIXES_AXISYMMETRIC if axisymmetric else FORCE_SUFFIXES_2D


def force_scalar_names(settings_values, physics_spec, dims) -> tuple:
    """<feature>_<suffix> per enabled force_calculation with an identifier name (declared_force_suffixes of the run's
    dims)."""
    features = [feature for feature in physics_spec.features
                if feature.enabled and feature.type == FORCE_FEATURE and is_identifier(feature.name)]
    if not features or dims == 1:   # a 1D model has no body surface: the feature's validation errors
        return ()
    suffixes = declared_force_suffixes(dims, is_axisymmetric(settings_values))
    return tuple(f'{feature.name}_{suffix}' for feature in features for suffix in suffixes)


def with_force_scalars(scalar_outputs, dims=None):
    """PhysicsType.scalar_outputs of scalar_outputs (None: none of its own; called without dimensions) plus
    force_scalar_names; a clash with a name of its own is listed twice (validation reports it). dims None (a type
    running in 2D and 3D): the type sets scalar_outputs_dimensions=True, so the model's dimensions arrive as
    dimensions= (a missing one raises: the planar 2D names differ)."""
    def outputs(settings_values, physics_spec, dimensions=None):
        own = () if scalar_outputs is None else tuple(scalar_outputs(settings_values, physics_spec))
        run_dims = dims
        if run_dims is None:
            if dimensions is None:
                raise ValueError(f'{FORCE_FEATURE} scalar names of a type running in 2D and 3D need the model '
                                 'dimensions: set PhysicsType.scalar_outputs_dimensions=True')
            run_dims = dimensions
        return own + force_scalar_names(settings_values, physics_spec, run_dims)
    return outputs


def force_scalars_help(dims, unit_note='') -> str:
    """scalar_outputs_help text of the force scalars (appended to a type's own); unit_note: e.g. how a 2D depth
    scales them."""
    planar = ('<feature>_force_x / _y [N/m] and <feature>_torque_z [N] per unit depth' if dims == 2 else
              '<feature>_force_x / _y / _z [N] and <feature>_torque_x / _y / _z [N m] (planar 2D: '
              '<feature>_force_x / _y [N/m] and <feature>_torque_z [N] per unit depth only)')
    return (f' Per enabled force_calculation: {planar}; axisymmetric <feature>_force_z [N] (the whole ring) only. '
            'Force and torque about the reference point of the body (its images over the mirror planes it reaches '
            f'included; a body on a rotational sector cut joins all copies).{unit_note}')


# ---- runtime ----
def _solved(solver) -> bool:
    """True after the solver's first solve (its n_solves, else its system's)."""
    count = getattr(solver, 'n_solves', None)
    if count is None:
        count = getattr(getattr(solver, 'system', None), 'n_solves', None)
    if count is None:
        raise TypeError(f"{FORCE_FEATURE}: solver {type(solver).__name__} exposes no n_solves (nor system.n_solves)")
    return int(count) > 0


class ForceTotal:
    """Runtime object of a force_calculation feature (solver_hooks.ScalarFeature): the body's SurfaceFaces, the mirror
    planes it reaches, its sector copies (centre, axis, copies) or None, the reference point (3,), the reported
    suffixes and the stress-field reader solver -> (flux, intensity)."""

    def __init__(self, name, surface, stress_fields, planes, rotation, point, suffixes, axisymmetric, ring_angle):
        self.name = name
        self.surface = surface
        self.stress_fields = stress_fields
        self.planes = list(planes)
        self.rotation = rotation
        self.point = np.asarray(point, dtype=np.float64)
        self.suffixes = tuple(suffixes)
        self.axisymmetric = bool(axisymmetric)
        self.ring_angle = ring_angle

    def totals(self, solver) -> tuple:
        """(F, M) (3,) host float64 of the latest solve: the whole body, M about the reference point."""
        if getattr(solver, 'mesh_displacement', None) is not None:
            raise ValueError(f"{FORCE_FEATURE} '{self.name}': the physics lives on a moving mesh; the body surface is "
                             'that of the reference mesh (use the moving_mesh electrostatic force instead)')
        flux, intensity = self.stress_fields(solver)
        force, moment = surface_totals(self.surface, flux, intensity, self.axisymmetric, self.ring_angle)
        force, moment = unfold_totals(force, moment, self.planes)
        if self.rotation is not None:
            force, moment = sector_totals(force, moment, *self.rotation)
        return force, moment_about(force, moment, self.point)

    def feature_scalars(self, solver) -> dict:
        """{<feature>_<suffix>: value}; {} before the first solve."""
        if not _solved(solver):
            return {}
        return totals_scalars(self.name, *self.totals(solver), suffixes=self.suffixes)


def _owner(spec, feature_spec):
    for physics_spec in spec.physics:
        if any(feature is feature_spec for feature in physics_spec.features):
            return physics_spec
    raise ValueError(f"{FORCE_FEATURE} '{feature_spec.name}': no physics of the model holds it")


def _host_mask(mask) -> np.ndarray:
    return np.asarray(to_host(mask), dtype=bool)


def _window_elements(mesh) -> np.ndarray:
    """Host bool per element outside any PML ring / shell."""
    if hasattr(mesh, 'window_elements'):
        return np.array(mesh.window_elements(), dtype=bool)
    return np.asarray(mesh.pml_faces == 0, dtype=bool)


def _apply(ctx, solver, feature_spec, values, selection, *, stress_fields, dims):
    """ForceTotal of the selected body (surface built once on the host)."""
    label = f"{FORCE_FEATURE} '{feature_spec.name}'"
    physics_spec = _owner(ctx.spec, feature_spec)
    axisymmetric = bool(getattr(solver, 'axisymmetric', False))
    if int(getattr(solver, 'azimuthal_order', 0) or 0) != 0:
        raise ValueError(f'{label}: azimuthal_order != 0 has no ring force total of this form')
    body = _host_mask(ctx.domain_mask(selection.entities))
    if ctx.domain.grid_kind == TENSOR_MESH:
        surface = grid_surface(ctx.domain, body, axisymmetric)
    else:
        if not body.any():
            raise ValueError(f'{label}: the selection holds no element')
        mesh = ctx.domain.mesh
        valid = _window_elements(mesh)
        for feature in physics_spec.features:
            if feature.enabled and feature.type == INFINITE_ELEMENTS_FEATURE:
                layer = _host_mask(ctx.domain_mask(feature.selection))
                if bool((layer & body).any()):
                    raise ValueError(f"{label}: the body overlaps the infinite-element layer '{feature.name}' "
                                     '(stretched coordinates there carry no physical stress)')
                valid &= ~layer
        surface = mesh_surface(mesh, body, valid, axisymmetric)
    try:
        planes = reached_planes(mirror_faces(ctx.spec), surface.touched, surface.window, axisymmetric)
    except ValueError as exc:
        raise ValueError(f'{label}: {exc}') from exc
    rotation = None
    if ctx.domain.grid_kind != TENSOR_MESH:
        for condition in periodic_conditions(ctx, physics_spec):
            cut = sorted(set(condition.faces) & surface.touched)
            if not cut:
                continue
            if condition.symmetry.kind != 'rotation':
                raise ValueError(f"{label}: the body reaches the periodic cut {', '.join(cut)} of the translation "
                                 f"'{condition.name}' and continues into the next cell; keep it inside the cell")
            centre = np.zeros(3)
            centre[:len(condition.symmetry.centre)] = condition.symmetry.centre
            axis = np.zeros(3)
            axis[condition.symmetry.axis if len(condition.symmetry.centre) == 3 else 2] = 1.0
            rotation = (centre, axis, condition.copies)
    point = (values['reference_x'], values['reference_y'], values.get('reference_z', 0.0))
    ring = getattr(solver, 'ring_angle', None)
    ring = metric_ring_angle(0) if ring is None else float(ring)
    return ForceTotal(feature_spec.name, surface, stress_fields, planes, rotation, point,
                      declared_force_suffixes(ctx.spec.dimensions if dims is None else dims, axisymmetric),
                      axisymmetric, ring)


# ---- validation (CPU) ----
def _boxes(vctx, names):
    """[(name, (x0, y0, z0, x1, y1, z1))] of the resolvable objects (2D: z 0..0)."""
    boxes = []
    for name in names:
        try:
            x0, y0, x1, y1 = bounding_box(name, vctx.shapes)
            z0, z1 = z_extent(name, vctx.shapes) if vctx.spec.dimensions == 3 else (0.0, 0.0)
        except (KeyError, ValueError):   # failed objects: reported by the geometry checks
            continue
        boxes.append((name, (x0, y0, z0, x1, y1, z1)))
    return boxes


def _reached_faces(vctx, boxes) -> set:
    """Outer faces a bounding box of the body reaches (or passes)."""
    size = vctx.domain_size
    if size is None:
        return set()
    window = (0.0, 0.0, 0.0, size[0], size[1], vctx.size_z or 0.0)
    tolerance = _REACH_RTOL * max(window[3:])
    reached = set()
    for _, box in boxes:
        for axis in range(vctx.spec.dimensions):
            if box[axis] <= window[axis] + tolerance:
                reached.add(f"{'xyz'[axis]}_lo")
            if box[3 + axis] >= window[3 + axis] - tolerance:
                reached.add(f"{'xyz'[axis]}_hi")
    return reached


def _validate(vctx, physics_spec, feature_spec, values, extra=None):
    """Shared rules (module header), then extra(vctx, physics_spec, feature_spec, values, path) -> [Issue]."""
    path = feature_path(physics_spec, feature_spec)
    spec = vctx.spec
    issues = []
    if spec.dimensions == 1:
        issues.append(Issue('error', path, 'a 1D model has no body surface: force_calculation needs a 2D or 3D model'))
        return issues
    if spec.domain.coordinates != 'cartesian':
        issues.append(Issue('error', path, f"force_calculation needs Cartesian domain coordinates, got "
                                           f"'{spec.domain.coordinates}'"))
    try:
        entities = expand_entities(spec, feature_spec.selection)
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        entities = []
    if 'all' in entities:
        issues.append(Issue('error', path, "force_calculation selects 'all': select the objects of the body (its "
                                           'surroundings carry the stress)'))
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    if azimuthal_order_of(settings) != 0:
        issues.append(Issue('error', path, 'force_calculation needs azimuthal_order 0 (the force of a cos(m phi) '
                                           'field pattern is not a ring total)'))
    names = [name for name in entities if name in vctx.shapes]
    reached = _reached_faces(vctx, _boxes(vctx, names))
    planes = set(mirror_faces(spec)) & reached
    for axis in 'xyz':
        if {f'{axis}_lo', f'{axis}_hi'} <= planes:
            issues.append(Issue('error', path, f'the body reaches both mirror planes {axis}_lo and {axis}_hi (an '
                                               'endless row of images has no total); keep one of them a plain '
                                               'boundary or shrink the body'))
    issues.extend(_periodic_issues(vctx, physics_spec, reached, path))
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type == INFINITE_ELEMENTS_FEATURE):
            continue
        try:
            layer = set(expand_entities(spec, feature.selection))
        except (ValueError, KeyError, TypeError):
            continue
        shared = sorted(layer & set(entities))
        if shared:
            issues.append(Issue('error', path, f"the body shares {', '.join(shared)} with the infinite-element "
                                               f"layer '{feature.name}' (no physical stress there)"))
    if extra is not None:
        issues.extend(extra(vctx, physics_spec, feature_spec, values, path))
    return issues


def _periodic_issues(vctx, physics_spec, reached, path) -> list:
    """A body reaching a translational periodic cut is refused; one reaching a rotational sector cut is told what
    survives."""
    cut_faces = set(periodic_faces(vctx, physics_spec)) & reached
    if not cut_faces:
        return []
    params = vctx.registry.physics_type(physics_spec.type).feature_type(PERIODIC_FEATURE).params
    size = vctx.domain_size
    window = ((0.0, 0.0, 0.0, size[0], size[1], vctx.size_z) if vctx.spec.dimensions == 3
              else (0.0, 0.0, size[0], size[1]))
    issues = []
    for feature in enabled_periodic(physics_spec):
        try:
            values = resolve_values(params, feature.params, vctx.parameters)
            condition = periodic_condition(feature.name, expand_entities(vctx.spec, feature.selection), values,
                                           window)
        except (ValueError, KeyError, TypeError):   # reported at the periodic feature
            continue
        cut = sorted(set(condition.faces) & cut_faces)
        if not cut:
            continue
        if condition.symmetry.kind == 'rotation':
            issues.append(Issue('info', path, f"the body reaches the sector cut {', '.join(cut)}: it is joined with "
                                              f'its {condition.copies - 1} copies, so only the force along the '
                                              'rotation axis and the torque about it remain (x copies)'))
        else:
            issues.append(Issue('error', path, f"the body reaches the periodic cut {', '.join(cut)} of "
                                               f"'{feature.name}' and continues into the next cell (no total of one "
                                               'body); keep it inside the cell'))
    return issues


# ---- memory (CPU) ----
def _memory_estimate(values, n_selected_cells, mesh):
    """Host surface arrays of the body (per face: stress item int64, area and centre vectors float64; at most the
    faces of the selection's bounding box), built once from a fresh device body mask (build extra)."""
    dims = 3 if getattr(mesh, 'dz_cells', None) is not None or getattr(mesh, 'n_faces', 0) else 2
    cells = max(int(n_selected_cells), 1)
    faces = 2 * dims * int(np.ceil(cells ** ((dims - 1) / dims)))
    return MemoryEstimate.from_items(
        build_extra=BOOL_BYTES * int(mesh.n_cells),
        host_items=((f'{FORCE_FEATURE} body surface (host)', (INT64_BYTES + 2 * dims * FLOAT64_BYTES) * faces),))


# ---- feature type ----
def _point_params(dims) -> tuple:
    axes = 'xy' if dims == 2 else 'xyz'
    return tuple(Param(f'reference_{axis}', 'float', 0.0, label=f'Torque reference {axis}', unit='m',
                       help=(f'{axis} of the point the torque is taken about'
                             + (' (3D models only; ignored in 2D)' if axis == 'z' and dims is None else '')
                             + '; axisymmetric models report no torque.'),
                       tip=f'Position along {axis} of the point the torque turns about.')
                 for axis in axes)


def force_feature_type(dims=None, *, grids, stress_fields, summary, description, validate=None) -> FeatureType:
    """The 'force_calculation' monitor FeatureType (domain selection = the body) of a type running in 2D (dims 2), 3D
    (3) or both (None): params reference_x / _y (/ _z), apply -> ForceTotal over stress_fields(solver) -> (flux,
    intensity) tuples of per-item arrays (the solver's field shape); validation: the shared rules, then
    validate(vctx, physics_spec, feature_spec, values, path) -> [Issue]. The type's scalar_outputs must go through
    with_force_scalars(own, dims) (dims None: the type sets scalar_outputs_dimensions=True) and its help append
    force_scalars_help(dims)."""
    return FeatureType(
        FORCE_FEATURE, 'Force and torque', 'monitor', 'domain', params=_point_params(dims), summary=summary,
        description=description, apply=partial(_apply, stress_fields=stress_fields, dims=dims),
        validate=partial(_validate, extra=validate), memory_estimate=_memory_estimate, grids=tuple(grids))
