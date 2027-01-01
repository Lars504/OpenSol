"""Physics-neutral 'force_calculation' feature: the force and torque on a selected body from the Maxwell stress of the
fields just outside it (core.maxwell_stress SurfaceFaces / surface_totals), unfolded over the model mirror planes the
body reaches, joined with its sector copies when it reaches a rotational sector cut (core.body_totals), about a
reference point. A type passes its stress-field reader (solver -> (flux, intensity): (D, E) or (B, H)), its reader of
unmeshed thin gaps when it has any (stress_gaps) and texts to force_feature_type and wraps its scalar_outputs with
with_force_scalars; the runtime ForceTotal reports <feature>_force_x .. _torque_z itself
(model.solver_hooks.ScalarFeature, merged by the Session). Time-stepped types
(force_feature_type(transient=True)) get a ForceSeries: a step recorder of the solver (add_step_recorder; record(solver)
per accepted step, clear() on reset_records) taking one stress evaluation every every_n_steps-th step into a time
series ('xy' result), its latest totals the scalars. A body inside a turning rotor (solver.rotor_frame(): the moving
band / sliding interface) is evaluated in the rotor frame and turned to the lab. Imports like
model.definition_helpers."""
# Rules (validation errors, build errors where geometry decides): 1D models and polar / spherical grids have no body
# surface here; 'all' is no body; azimuthal orders m != 0 are refused (the stress of cos(m phi) fields has no ring
# total of this form); two mirror planes normal to one axis (an endless row of images) and an infinite-element layer
# under the body are refused. A body reaching a translational periodic cut continues into the next cell: refused; one
# reaching both cuts may be overridden (core.model_check): the force of one period (the tractions on the two cuts
# cancel, so those faces are left out), no torque (NaN: it depends on where the cell is cut). A body reaching a
# rotational sector cut joins all copies: only the axial force and the torque about the sector axis survive.
import math
from functools import partial

import numpy as np

from ..core import time_estimate as te
from ..core.backend import to_host
from ..core.body_totals import (FORCE_SUFFIXES, FORCE_SUFFIXES_2D, FORCE_SUFFIXES_AXISYMMETRIC, moment_about,
                                reached_planes, sector_totals, totals_scalars, unfold_totals)
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH
from ..core.maxwell_stress import grid_surface, mesh_surface, surface_totals
from ..core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, INT64_BYTES, MemoryEstimate
from ..core.metric import ring_angle as metric_ring_angle
from ..core.mirror import mirror_faces
from ..core.model_check import model_check_of
from .definition_helpers import (azimuthal_order_of, build_refusal_issues, is_axisymmetric, numpy_calls,
                                 plain_number)
from .definition_infinite import INFINITE_ELEMENTS_FEATURE
from .definition_periodic import (PERIODIC_FEATURE, cut_contact, enabled_periodic, periodic_condition,
                                  periodic_conditions, periodic_faces)
from .expressions import is_identifier
from .geometry import bounding_box, expand_entities, z_extent
from .schema import FeatureType, Issue, Param, feature_path, resolve_values
from .time_stages import step_duration

FORCE_FEATURE = 'force_calculation'
EVERY_PARAM = 'every_n_steps'
_CUT_AREA_RTOL = 1e-6   # largest relative difference of a body's areas on the two faces of a periodic translation
_PERIOD_CONSEQUENCE = ('the force is that of one period of the endless body (one cell, not times cells); the torque '
                       'depends on where the cell is cut and is reported as NaN')
_REACH_RTOL = 1e-9   # x the longest window side: a bounding box this close to a window face reaches it
_ROW_COLUMNS = 7     # ForceSeries rows: t, F (3), M (3) about the reference point
_UNKNOWN_STEPS = 100000   # steps booked when the study duration or time_step is no plain number
_RECORDS_ITEM = f'{FORCE_FEATURE}: per-step records (growing buffer)'
_STRESS_NUMPY_CALLS = 40  # surface_totals: gather, stack, the traction sums, the moment; unfold / sector / reference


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
            'included; a body on a rotational sector cut joins all copies; one crossing a periodic translation, '
            f"allowed with model_check 'warning', gives the force of one period and a torque NaN).{unit_note}")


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
    suffixes, the stress-field reader solver -> (flux, intensity) and the thin-gap reader solver -> None or (mesh
    faces, constants) (read at the first evaluation: a gap feature may be applied after this one). per_period: the
    body crosses a periodic translation (surface without its cut faces): the torque is NaN."""

    def __init__(self, name, surface, stress_fields, planes, rotation, point, suffixes, axisymmetric, ring_angle,
                 stress_gaps=None, per_period=False):
        self.name = name
        self.surface = surface
        self.stress_fields = stress_fields
        self.planes = list(planes)
        self.rotation = rotation
        self.point = np.asarray(point, dtype=np.float64)
        self.suffixes = tuple(suffixes)
        self.axisymmetric = bool(axisymmetric)
        self.ring_angle = ring_angle
        self.stress_gaps = stress_gaps
        self.per_period = bool(per_period)
        self._gap_solver = None   # id(solver) whose thin gaps the surface holds
        self._frame = None   # (id(solver), to_lab or None) of _to_lab

    def _bind_gaps(self, solver) -> None:
        """Hand the solver's unmeshed thin gaps to the surface, once per solver."""
        if self.stress_gaps is None or self._gap_solver == id(solver):
            return
        try:
            gaps = self.stress_gaps(solver)
            if gaps is not None:
                self.surface.set_gaps(*gaps)
        except ValueError as exc:
            raise ValueError(f"{FORCE_FEATURE} '{self.name}': {exc}") from exc
        self._gap_solver = id(solver)

    def _to_lab(self, solver):
        """None (the stress items are in the lab frame) or the to_lab(force, moment) of the turning rotor every
        stress item of the body lies in (solver.rotor_frame() -> None or (host bool rotor mask per item, to_lab, rotor
        name)); decided once per solver. ValueError when the items lie partly in the rotor: two frames."""
        if self._frame is not None and self._frame[0] == id(solver):
            return self._frame[1]
        frame = getattr(solver, 'rotor_frame', None)
        rotor = None if frame is None else frame()
        to_lab = None
        if rotor is not None:
            mask, to_lab, rotor_name = rotor
            inside = np.asarray(mask, dtype=bool).reshape(-1)[self.surface.read_items]
            if not inside.all():
                if inside.any():
                    raise ValueError(
                        f"{FORCE_FEATURE} '{self.name}': the fields beside the body lie partly in the turning rotor "
                        f"of '{rotor_name}' (rotor frame) and partly outside it (lab frame): select a body wholly "
                        'inside the rotor and away from the moving band / sliding interface, or wholly in the stator '
                        "(the whole rotor's torque: the rotor feature's torque scalar or machine_outputs)")
                to_lab = None
        self._frame = (id(solver), to_lab)
        return to_lab

    def totals(self, solver) -> tuple:
        """(F, M) (3,) host float64 of the latest solve: the whole body, M about the reference point."""
        if getattr(solver, 'mesh_displacement', None) is not None:
            model_check_of(getattr(solver, 'domain', None)).refuse(
                f"{FORCE_FEATURE} '{self.name}': the physics lives on a moving mesh; the body surface is that of the "
                'reference mesh (use the moving_mesh electrostatic force instead)',
                'the stress of the moved fields is summed over the surface areas, normals and points of the undeformed '
                'body: good for a small motion, wrong for a large one',
                key=(self.name, 'force on a moving mesh'))
        self._bind_gaps(solver)
        flux, intensity = self.stress_fields(solver)
        force, moment = surface_totals(self.surface, flux, intensity, self.axisymmetric, self.ring_angle)
        force, moment = unfold_totals(force, moment, self.planes)
        if self.rotation is not None:
            force, moment = sector_totals(force, moment, *self.rotation)
        to_lab = self._to_lab(solver)
        if to_lab is not None:   # about the origin: before moment_about
            force, moment = to_lab(force, moment)
        if self.per_period:
            return force, np.full(3, np.nan)
        return force, moment_about(force, moment, self.point)

    def feature_scalars(self, solver) -> dict:
        """{<feature>_<suffix>: value}; {} before the first solve."""
        if not _solved(solver):
            return {}
        return totals_scalars(self.name, *self.totals(solver), suffixes=self.suffixes)


class ForceSeries(ForceTotal):
    """ForceTotal of a time-stepped physics, a step recorder of its solver: record(solver) after every accepted step
    takes the totals of every `every`-th one (one stress evaluation) into a row (t, F, M about the reference point);
    clear() drops the rows (reset_records). units {suffix: unit} of the series. The scalars are the latest step's
    totals: the recorded row, or (a step the thinning skipped, or the initial state) evaluated on read, cached per
    (n_steps, time)."""

    def __init__(self, *args, every=1, units=None, stress_gaps=None, per_period=False):
        super().__init__(*args, stress_gaps=stress_gaps, per_period=per_period)
        if int(every) < 1:
            raise ValueError(f"{FORCE_FEATURE} '{self.name}': {EVERY_PARAM} must be >= 1, got {every}")
        self.every = int(every)
        self.units = dict(units or {})
        self.clear()

    def clear(self) -> None:
        """No records (back to rest)."""
        self._rows = np.empty((64, _ROW_COLUMNS))
        self._count = 0
        self._steps = 0
        self._latest = None   # ((n_steps, time), F, M)

    @staticmethod
    def _key(solver) -> tuple:
        return int(solver.n_steps), float(solver.time)

    def record(self, solver) -> None:
        """One row at the solver's latest accepted step when it is an every-th one (rows at or after its time are
        dropped first: a run continued from a restored earlier state)."""
        self._steps += 1
        if self._steps % self.every:
            return
        force, moment = self.totals(solver)
        self._latest = (self._key(solver), force, moment)
        time = float(solver.time)
        count = self._count
        while count and self._rows[count - 1, 0] >= time - 1e-12 * abs(time):
            count -= 1
        if count == self._rows.shape[0]:
            grown = np.empty((2 * count, _ROW_COLUMNS))
            grown[:count] = self._rows[:count]
            self._rows = grown
        row = self._rows[count]
        row[0] = time
        row[1:4] = force
        row[4:7] = moment
        self._count = count + 1

    def feature_scalars(self, solver) -> dict:
        """{<feature>_<suffix>: value} of the latest step; {} before the first solve."""
        if not _solved(solver):
            return {}
        key = self._key(solver)
        if self._latest is None or self._latest[0] != key:
            self._latest = (key, *self.totals(solver))
        return totals_scalars(self.name, self._latest[1], self._latest[2], suffixes=self.suffixes)

    def result(self) -> dict:
        """'xy': x = t [s] of the recorded steps, a series per reported suffix (force_x .. torque_z, units)."""
        rows = self._rows[:self._count]
        return {'kind': 'xy', 'x': rows[:, 0].tolist(), 'x_label': 'Time', 'x_unit': 's',
                'y_label': 'Force / torque',
                'series': {suffix: rows[:, 1 + FORCE_SUFFIXES.index(suffix)].tolist() for suffix in self.suffixes},
                'series_units': {suffix: self.units[suffix] for suffix in self.suffixes}}


def _series_result(session, solver, series, feature_spec, options):
    """ForceSeries.result of the run's records."""
    return series.result()


def force_units(suffixes, per_depth) -> dict:
    """{suffix: unit}: forces N (per_depth: planar 2D per unit depth N/m), torques N m (per_depth N)."""
    return {suffix: ('N/m' if per_depth else 'N') if suffix.startswith('force') else ('N' if per_depth else 'N m')
            for suffix in suffixes}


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


def _translation_text(cut, name) -> str:
    return (f"the body reaches the periodic cut {', '.join(cut)} of the translation '{name}' and continues into the "
            'next cell (no total of one body); keep it inside the cell')


def _leave_out_cut(surface, mesh, condition, label) -> None:
    """Zero the area vectors of the body's faces on both cuts of a translation: the stress is the same on both, so
    their tractions cancel in the force of one period. ValueError when the body's areas there differ (what enters one
    cut does not leave the other)."""
    tags = mesh.edge_tags if mesh.points.shape[1] == 2 else mesh.face_tags
    rows = [np.isin(surface.faces, np.asarray(tags[face], dtype=np.int64)) for face in condition.faces]
    first, second = (float(np.linalg.norm(surface.area[:, on_face], axis=0).sum()) for on_face in rows)
    if abs(first - second) > _CUT_AREA_RTOL * max(first, second):
        raise ValueError(f"{label}: the body meets the two faces of the translation '{condition.name}' with different "
                         f'areas ({first:.6g} and {second:.6g}): it does not continue into the next cell, so it has '
                         'no force per period; keep it inside the cell')
    for on_face in rows:
        surface.area[:, on_face] = 0.0


def _apply(ctx, solver, feature_spec, values, selection, *, stress_fields, dims, transient=False,
           whole_device=False, stress_gaps=None):
    """ForceTotal of the selected body (surface built once on the host); transient: a ForceSeries registered as the
    solver's step recorder (TypeError for a solver without add_step_recorder)."""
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
    rotation, per_period = None, False
    if ctx.domain.grid_kind != TENSOR_MESH:
        for condition in periodic_conditions(ctx, physics_spec):
            cut = sorted(set(condition.faces) & surface.touched)
            if not cut:
                continue
            if condition.symmetry.kind != 'rotation':
                text = f'{label}: {_translation_text(cut, condition.name)}'
                if len(cut) < len(condition.faces):
                    raise ValueError(text)
                _leave_out_cut(surface, mesh, condition, label)
                model_check_of(ctx.domain).refuse(text, _PERIOD_CONSEQUENCE)
                per_period = True
                continue
            centre = np.zeros(3)
            centre[:len(condition.symmetry.centre)] = condition.symmetry.centre
            axis = np.zeros(3)
            axis[condition.symmetry.axis if len(condition.symmetry.centre) == 3 else 2] = 1.0
            rotation = (centre, axis, condition.copies)
    point = (values['reference_x'], values['reference_y'], values.get('reference_z', 0.0))
    ring = getattr(solver, 'ring_angle', None)
    ring = metric_ring_angle(0) if ring is None else float(ring)
    run_dims = ctx.spec.dimensions if dims is None else dims
    suffixes = declared_force_suffixes(run_dims, axisymmetric)
    args = (feature_spec.name, surface, stress_fields, planes, rotation, point, suffixes, axisymmetric, ring)
    if not transient:
        return ForceTotal(*args, stress_gaps=stress_gaps, per_period=per_period)
    add = getattr(solver, 'add_step_recorder', None)
    if add is None:
        raise TypeError(f'{label}: solver {type(solver).__name__} has no add_step_recorder (a time-stepped force '
                        'series needs its per-step hook)')
    units = force_units(suffixes, run_dims == 2 and not axisymmetric and not whole_device)
    return add(ForceSeries(*args, every=values[EVERY_PARAM], units=units, stress_gaps=stress_gaps,
                           per_period=per_period))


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
    issues.extend(_periodic_issues(vctx, physics_spec, names, reached, path))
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


def _periodic_issues(vctx, physics_spec, names, reached, path) -> list:
    """A body reaching a translational periodic cut is refused (overridable when it reaches both, then the build
    reports it); one reaching a rotational sector cut is told what survives. reached: the faces its boxes reach, each
    cut among them then judged by the shapes (cut_contact, as the build by mesh faces); undecided ones: a warning."""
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
        contacts = {face: cut_contact(vctx, names, face, window) for face in sorted(set(condition.faces) & cut_faces)}
        cut = [face for face, contact in contacts.items() if contact]
        if not cut:
            undecided = [face for face, contact in contacts.items() if contact is None]
            if undecided:
                issues.append(Issue('warning', path, f"the body may reach the periodic / sector cut "
                                                     f"{', '.join(undecided)} of '{feature.name}' (its shape does not "
                                                     'decide it; the mesh does): the build then refuses it at a '
                                                     'translation and joins it with its copies at a sector'))
            continue
        if condition.symmetry.kind == 'rotation':
            issues.append(Issue('info', path, f"the body reaches the sector cut {', '.join(cut)}: it is joined with "
                                              f'its {condition.copies - 1} copies, so only the force along the '
                                              'rotation axis and the torque about it remain (x copies)'))
        else:
            text = _translation_text(cut, feature.name)
            if len(cut) < len(condition.faces):
                issues.append(Issue('error', path, text))
            else:
                issues.extend(build_refusal_issues(vctx.spec, path, text))
    return issues


# ---- memory and run time (CPU) ----
def _surface_faces(n_selected_cells, mesh) -> tuple:
    """(dims, faces): the body's surface faces, at most those of the selection's bounding box."""
    dims = 3 if getattr(mesh, 'dz_cells', None) is not None or getattr(mesh, 'n_faces', 0) else 2
    cells = max(int(n_selected_cells), 1)
    return dims, 2 * dims * int(np.ceil(cells ** ((dims - 1) / dims)))


def _memory_estimate(values, n_selected_cells, mesh, context=None):
    """Host surface arrays of the body (per face: stress item, mesh face and body element int64, area and centre
    vectors float64; at most the faces of the selection's bounding box), built once from a fresh device body mask
    (build extra); with a context (a
    time-stepped type's ForceSeries) also the per-step rows (at most twice the rows: the growing buffer, the study's
    step_duration / time_step / every_n_steps rows, _UNKNOWN_STEPS when either is no plain number)."""
    dims, faces = _surface_faces(n_selected_cells, mesh)
    host_items = ((f'{FORCE_FEATURE} body surface (host)', (3 * INT64_BYTES + 2 * dims * FLOAT64_BYTES) * faces),)
    if context is not None:
        host_items += ((_RECORDS_ITEM, 2 * _ROW_COLUMNS * FLOAT64_BYTES * _recorded_steps(
            values, step_duration(context.spec, context.registry, context.parameters),
            context.physics_spec.settings.get('time_step'), context.parameters)),)
    return MemoryEstimate.from_items(build_extra=BOOL_BYTES * int(mesh.n_cells), host_items=host_items)


def _recorded_steps(values, duration, time_step, parameters) -> int:
    """Rows a ForceSeries records: ceil(duration / time_step / every_n_steps) (_UNKNOWN_STEPS steps when either is no
    plain number)."""
    duration, time_step = plain_number(duration, parameters), plain_number(time_step, parameters)
    steps = (math.ceil(duration / time_step) if duration and time_step and duration > 0.0 and time_step > 0.0
             else _UNKNOWN_STEPS)
    every = values.get(EVERY_PARAM, 1) if isinstance(values, dict) else 1
    return math.ceil(steps / max(int(every) if isinstance(every, int) else 1, 1))


def force_time_items(physics_spec, mesh) -> list:
    """Per time step and enabled force_calculation of a time-stepped type: 1 / every_n_steps stress evaluations (the
    gather of 2 d components at the body's surface items, one device-to-host copy, the traction and moment sums on the
    host: core.maxwell_stress.surface_totals). The body is unknown here: its faces are guessed as those of a cube /
    square of the whole mesh's elements (an upper bound for a body much smaller than the model)."""
    features = [feature for feature in physics_spec.features if feature.enabled and feature.type == FORCE_FEATURE]
    if not features:
        return []
    dims = 3 if getattr(mesh, 'kind', None) == TETRAHEDRON_MESH else 2
    faces = 2 * dims * float(max(int(mesh.n_elements), 1)) ** ((dims - 1) / dims)
    rate = 0.0
    for feature in features:
        every = feature.params.get(EVERY_PARAM, 1) if isinstance(feature.params, dict) else 1
        rate += 1.0 / max(int(every) if isinstance(every, int) else 1, 1)
    return [te.TimeItem(f'{FORCE_FEATURE}: surface stress', 'step', rate, 'guess',
                        (te.HostStream(faces * (2 * dims * (FLOAT32_BYTES + 2 * FLOAT64_BYTES)
                                                + (3 * dims + 6) * FLOAT64_BYTES)),
                         numpy_calls(_STRESS_NUMPY_CALLS), te.Transfer(2 * dims * FLOAT32_BYTES * faces)),
                        per_step=True)]


# ---- feature type ----
def _point_params(dims) -> tuple:
    axes = 'xy' if dims == 2 else 'xyz'
    return tuple(Param(f'reference_{axis}', 'float', 0.0, label=f'Torque reference {axis}', unit='m',
                       help=(f'{axis} of the point the torque is taken about'
                             + (' (3D models only; ignored in 2D)' if axis == 'z' and dims is None else '')
                             + '; axisymmetric models report no torque.'),
                       tip=f'Position along {axis} of the point the torque turns about.')
                 for axis in axes)


_EVERY = Param(EVERY_PARAM, 'int', 1, label='Every n steps', unit='1', min=1,
               help='Record the force and torque at every n-th accepted time step (sub-steps included): one '
                    'Maxwell-stress evaluation each; the scalars always give the latest step (a skipped step is '
                    'evaluated when read).',
               tip='Thin the force time series: 1 records every step.')
_SERIES_TEXT = (" Time-stepped: the instantaneous force of each step's fields, recorded at every every_n_steps-th "
                "accepted step (result 'xy': x = t [s], a series per force / torque scalar suffix); the scalars are "
                'the latest step\'s. A body inside a turning rotor (moving band / sliding interface) is evaluated in '
                'the rotor frame and turned to the lab; one whose neighbouring fields lie partly in the rotor and '
                'partly outside it is refused at the first evaluation (the whole rotor: the rotor feature\'s torque).')


def force_feature_type(dims=None, *, grids, stress_fields, summary, description, validate=None, transient=False,
                       whole_device=False, stress_gaps=None) -> FeatureType:
    """The 'force_calculation' monitor FeatureType (domain selection = the body) of a type running in 2D (dims 2), 3D
    (3) or both (None): params reference_x / _y (/ _z), apply -> ForceTotal over stress_fields(solver) -> (flux,
    intensity) tuples of per-item arrays (the solver's field shape); validation: the shared rules, then
    validate(vctx, physics_spec, feature_spec, values, path) -> [Issue]. The type's scalar_outputs must go through
    with_force_scalars(own, dims) (dims None: the type sets scalar_outputs_dimensions=True) and its help append
    force_scalars_help(dims). transient (a time-stepped type, its solver with add_step_recorder): also param
    every_n_steps, apply -> ForceSeries, result 'xy' (the time series), the per-step rows in the memory estimate; the
    type adds force_time_items to its time estimate. whole_device: planar 2D totals are the whole device's (the reader
    scales by the thickness; series units N, N m). stress_gaps: solver -> None or (mesh faces, constants) of the
    unmeshed thin gaps whose own stress acts on a body face lying on them (core.maxwell_stress set_gaps)."""
    params = _point_params(dims) + ((_EVERY,) if transient else ())
    return FeatureType(
        FORCE_FEATURE, 'Force and torque', 'monitor', 'domain', params=params, summary=summary,
        description=description + (_SERIES_TEXT if transient else ''),
        apply=partial(_apply, stress_fields=stress_fields, dims=dims, transient=transient, whole_device=whole_device,
                      stress_gaps=stress_gaps),
        validate=partial(_validate, extra=validate), memory_estimate=_memory_estimate,
        memory_estimate_context=transient, result_kind='xy' if transient else None,
        result=_series_result if transient else None, grids=tuple(grids))
