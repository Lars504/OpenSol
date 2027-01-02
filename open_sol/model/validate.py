"""CPU-only model validation: every problem of a ModelSpec becomes an Issue at its GUI node path.
validate() never raises for model errors; physics / feature / coupling rules come from the types' validate callbacks."""
import math
import re
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.gpu_memory import format_bytes
from ..core.memory_shortage import gpu_shortage, host_shortage
from ..core.metric import ring_angle
from ..core.model_check import ERROR, STRICT, reported_elsewhere
from ..fem.domain3d import SAMPLES_PER_LONGEST_SIDE
from ..materials import REGISTRY as MATERIAL_LIBRARY, TABLE_KINDS, crystal_axis_conflict, crystal_entries
from .across_sweep import ORDERLESS_OPERATIONS
from .analytic import (COMPLEX_FIT_OPERATIONS, CURVE_FUNCTION_ARITY, CURVE_RESULT_KINDS, CURVE_VARIABLES,
                       DERIVED_CURVE_VARIABLES, DERIVED_RESULT_KINDS, FFT_SERIES, FIT_QUANTITIES, FOLLOWED_ROW,
                       PASSAGES, RATIO_SERIES, RESULT_SAMPLE_NAMES, ROW_DERIVED_OPERATIONS, SEGMENT_SAMPLINGS,
                       complex_fit_series,
                       curve_variables, field_on_elements, fit_problem, is_curve_source, is_segment_3d,
                       split_curve_input, split_key)
from .braced_text import text_names
from .expressions import (COORDINATE_NAMES, RESERVED_NAMES, SWEEP_SOURCE, THREE_D_COORDINATE_NAMES, ExpressionError,
                          compile_expression, error_message, evaluate_scalar, is_identifier,
                          is_reserved_name, referenced_names)
from .definition_helpers import (RING_WEIGHTED_OPERATIONS, azimuthal_order_of, evaluates_to, frequency_response_values,
                                 holds_azimuthal_order, is_axisymmetric, merged_materials, mesh_kind_of,
                                 ring_angle_conflict, study_frequencies)
from .definition_sensor import needed_derived_values
from .derived_units import UNIT_LENGTH
from .interface_sampling import interface_selection, partner_component
from .geometry import (CAD_KIND, DOMAIN_COORDINATES, GEOMETRY_KINDS, POLAR_CURVE_KIND, POLAR_CURVE_MOST, PRINTED_KIND,
                       SAMPLED_KINDS, SHEET_KIND, SPLINE_MAX_VERTICES, VARIED_KIND,
                       boundary_entities, bounding_box, box_window, composite_inputs, is_array_copy,
                       consumed_objects, domain_entities, domain_map, domain_object_rasterizer, expand_entities,
                       interface_entities, line_entities, mask_objects, material_paint_order, object_parts,
                       outside_window, paint_material_index, point_entities, surface_entities,
                       preview_pixel_centers, rasterize, rasterize_box, rasterize_window, resolve_geometry,
                       Z_PARAM_NAMES, uses_copy_index, value_parameters, varied_members,
                       z_param_set)
from .estimates import estimate_model, internal_error_text
from .app import app_issues
from .mesh_objects import loose_faces
from .shape_contact import array_overlap, varied_overlap
from .meshing import (MESH_ESTIMATE_ERRORS, PHYSICS_BASE_DIVISOR, PHYSICS_OBJECT_DIVISOR,
                      backend_memory, boundary_config_difference_text, element_mesh_bytes, estimate_meshes,
                      awaits_built_mesh, fitted_memory_estimate, has_estimated_counts, largest_adjacent_ratio,
                      memory_by_owner, memory_owner_text, mesh_memory_problem, plain_roles_text, size_point_values,
                      with_smallest_counts)
from .schema import (ADAPTATION_METHODS, BACKENDS, DERIVED_OPERATIONS, EIGENFREQUENCY_STUDY, FIELD_DERIVED_OPERATIONS,
                     GLOBAL_DERIVED_OPERATION, INTERFACE_OPERATIONS, NONLINEAR_STUDY, OPTOMECHANICAL_STUDIES,
                     SOURCE_FREE_DERIVED_OPERATIONS, INTERFACE_PROJECTIONS, INTERFACE_SIDES, INTERFACE_VARIABLES,
                     FREE_MESH_KINDS, MESH_KIND_DEFAULTS, MEMORY_CHECKS, MESH_KINDS, MESH_PARAMS, MODEL_CHECKS,
                     GYRATION_PROPERTY_NAMES, OVER_TIME, PERMITTIVITY_PROPERTY_NAMES, PRECISIONS, SELECTION_KINDS,
                     SOURCE_DERIVED_OPERATIONS, SOLVER_BACKENDS, SOLVER_DEFAULT_PRECISIONS, SOLVER_ROLES,
                     SURFACE_KINDS, THERMAL_NOISE_STUDY, TIME_DEPENDENT_STUDY, Issue, ValidationContext, check_value,
                     conformal_boundaries_physics,
                     coupling_role_text, coupling_type_accepts, coupling_writes, default_precision_ignored,
                     effective_coupling_every, with_default_precision, with_node_precision, feature_precision_misfit,
                     fill_defaults, get_registry, known_physics, memory_check_level, model_check_level, node_label,
                     output_field_names, param_visible, physics_scalar_outputs, reference_names, refusal_issue,
                     resolve_values, restricted_feature_precisions, short_repr,
                     soft_range_problem, solver_backend, solver_grid, solver_misfit, state_field_names,
                     subpixel_smoothing_physics, valid_every)
from .spec import (OUTER_FACES, OUTER_FACES_3D, PART_SEPARATOR, REFINEMENT_PLACES, RESERVED_ENTITY_NAMES, SWEEP_SPACINGS,
                   outer_faces, reads_sweep)
from .periodic_sides import periodic_side_issues
from .reference_parameters import model_parameters, unavailable_texts
from .switches import with_switches
from .symmetry_check import symmetry_issues
from .unset_values import unset_value_issues
from .triangle_meshing import mirror_mismatch

MEMORY_WARN_FRACTION = 0.8      # warn when the estimated GPU peak / host memory exceeds this share of its budget
LARGE_HOST_BYTES = 8 * 2 ** 30  # without a host budget: warn above this estimated host memory (CPU factorisations)
MAX_COVERAGE_TEST_CELLS = 1e6   # empty-object / override checks: more bounding-box cells to rasterise are skipped
_CHORD_SHIFT = 1e-4             # relative shift of a resonance by the chords of a sampled curve that gets a warning
_AREA_PIXELS = 256              # per side: area of the object cut from such a curve
_COUPLING_EXPRESSION_NAMES = frozenset({'value', 't'})   # of a coupling's 'expression' param: transferred field, time
_EXPRESSION_KINDS = frozenset({'float', 'int', 'expression'})   # Param kinds whose string values are expressions
_ENTITY_KIND_TEXT = {'domain': "a domain object or 'all'", 'boundary': 'an outer face or a domain object perimeter',
                     'point': 'a point object', 'line': 'a line object', 'interface': 'a domain object outline'}
_ENTITY_LISTINGS = {'domain': domain_entities, 'boundary': boundary_entities, 'point': point_entities,
                    'line': line_entities, 'interface': interface_entities}   # selection kind -> entity listing
# studies whose physics share one mesh (S7.2 1.2: they combine the physics' solutions on one grid)
_ONE_MESH_STUDIES = (THERMAL_NOISE_STUDY, *OPTOMECHANICAL_STUDIES, NONLINEAR_STUDY)
# physics types that honour geometry_order 2 (TetrahedronMesh.edge_midpoints): the Nedelec path of fem.assembly3d, the
# quadratic solid on tetrahedra (DofMap3D.isoparametric), and the boundary panels / ray walls of fem.surface_triangles
# (sub-triangles on the P2 faces); every other Lagrange physics (heat, potential, magnetostatics, ...) stays affine
_CURVED_SOLID_TYPE = 'solid_mechanics_3d'   # discretization 'linear' stays affine too
_CURVED_GEOMETRY_TYPES = ('em_fdfd_3d', _CURVED_SOLID_TYPE, 'pressure_acoustics_bem_3d', 'ray_acoustics_3d',
                          'superfluid_film_3d')


def validate(spec, registry=None, mesh_estimate=None, mesh_error=None, memory_budget=None, host_budget=None,
             estimates=None):
    """Issues of the model in GUI tree order (errors block building); CPU only, never raises for model errors.
    memory_budget: GPU pool budget [bytes] (None: no GPU memory check); host_budget: available host RAM [bytes]
    (core.host_memory.available_bytes; None: only the fixed LARGE_HOST_BYTES warning); estimates: the caller's
    estimates.estimate_model of spec (its inputs, meshes, memory estimate, parts and plain roles; fitted to its own
    budgets, which may differ from the two checked here), else estimate_model here against these budgets, on
    mesh_estimate / mesh_error (cached estimates {mesh name: estimate} / failure texts {mesh name: text}, or one of the
    default mesh; the missing used meshes are estimated)."""
    registry = get_registry() if registry is None else registry
    if estimates is None:
        estimates = estimate_model(spec, registry, memory_budget, host_budget, meshes=mesh_estimate,
                                   mesh_errors=mesh_error)
    elif mesh_estimate is not None or mesh_error is not None:
        raise TypeError('validate: pass mesh_estimate / mesh_error inside estimates, not beside them')
    return _Validator(spec, registry, estimates, memory_budget, host_budget).run()


class KeptBuildChecks:
    """What the checks of the physics, their features and material data say at the later values of a reused sweep build,
    which is validated at its first value only: cells per wavelength, skin depths, library data that hold at another
    wavelength and the like at the wavelengths that the live parameters reach."""

    def __init__(self, spec, registry, live):
        """spec: the model at the first value, live: sweep_reuse.live_parameter_names. Nothing is estimated unless the
        live parameters reach a following setting of a physics or the study settings it solves by."""
        from .sweep_reuse import value_names
        study_reached = not value_names(spec.study.settings).isdisjoint(live)
        self._entries = [
            (physics, physics_type) for physics, physics_type in known_physics(spec, registry)
            if physics_type.validate is not None and (
                study_reached
                or any(not value_names(physics.settings.get(param.name)).isdisjoint(live)
                       for param in physics_type.settings if param.follows_parameters)
                or any(not value_names(feature.params.get('wavelength')).isdisjoint(live)   # a harmonic_channel
                       for feature in physics.features if feature.enabled))]
        self._seen = {}        # level, _issue_key -> (whether a later value than the first had it first, texts)
        self._later = False
        if self._entries:
            self._validator = _Validator(spec, registry, estimate_model(spec, registry), None, None)
            self._validator.check_materials()   # finds the painted_materials; the build has logged what it says
            self.warnings(self._validator.vctx.parameters)

    def warnings(self, parameters) -> list:
        """[(text, whether the first value had none like it)] of the warnings at these parameters that differ from those
        of the values before, if only in their numbers; ValueError with the first error."""
        texts, reported = [], {}
        for physics, physics_type in self._entries:
            context = replace(self._validator.vctx, parameters=parameters)
            settings = resolve_values(physics_type.settings, physics.settings, parameters)
            with context.on_mesh(self._validator._physics_mesh(physics, physics_type)):
                issues = list(physics_type.validate(context, physics, settings) or ())
                issues += unset_value_issues(context, physics, physics_type, settings,
                                             self._validator.painted_materials, reported)
                for feature in physics.features:
                    feature_type = physics_type.feature_type(feature.type)
                    if feature.enabled and feature_type.validate is not None:
                        values = resolve_values(feature_type.params, feature.params, parameters)
                        issues += feature_type.validate(context, physics, feature, values) or ()
            for issue in issues:
                key = issue.level, *_issue_key(issue)
                if issue.level == 'info':
                    continue
                text = f'{node_label(issue.path)}: {issue.message}'
                if issue.level == 'error' and self._later and key not in self._seen:
                    raise ValueError(text)   # one at the first value is of the estimated mesh: the build took it
                later, told = self._seen.setdefault(key, (self._later, set()))
                if text not in told and issue.level == 'warning':
                    told.add(text)
                    texts.append((text, later))
        self._later = True
        return texts


@dataclass(frozen=True)
class MemoryVerdict:
    """Budget judgement of a memory estimate: the used mesh its issues are reported at (the largest part), the budgets
    it exceeds, and the used element meshes not yet counted on their built mesh (pending, meshing.awaits_built_mesh:
    a build meshes them first and judges on the built counts and factor fills)."""
    mesh: str
    gpu_over: bool
    host_over: bool
    pending: tuple

    @property
    def over(self) -> bool:
        return self.gpu_over or self.host_over


def memory_verdict(spec, mesh_estimates, estimate, memory_budget=None, host_budget=None, parts=None) -> MemoryVerdict:
    """MemoryVerdict of a meshing.estimate_memory result of the used meshes {name: estimate} against the GPU budget
    (gpu backend) and the available host RAM (None: not judged); parts: its by_mesh ({} / None: the first mesh)."""
    held = backend_memory(spec, estimate)
    budget = None if solver_backend(spec) == 'cpu' else memory_budget
    gpu_over = bool(budget) and held.device_peak > budget
    host_over = host_budget is not None and held.host > host_budget
    by_device = bool(budget) and (gpu_over or not host_over)
    part_bytes = {}
    for name, part in (parts or {}).items():
        if name in mesh_estimates:
            held_part = backend_memory(spec, part)
            part_bytes[name] = held_part.device_peak if by_device else held_part.host
    mesh = max(part_bytes, key=part_bytes.get) if part_bytes else next(iter(mesh_estimates), '')
    pending = tuple(name for name, mesh_estimate in mesh_estimates.items() if awaits_built_mesh(mesh_estimate))
    return MemoryVerdict(mesh, gpu_over, host_over, pending)


def over_on_estimated_counts(spec, mesh_estimates, estimate, memory_budget=None, host_budget=None) -> bool:
    """True when a memory estimate that decides something (memory_check 'error') exceeds a budget on meshes not built
    yet: the caller builds them (meshing.built_mesh_estimates) and judges on their counts."""
    if (not mesh_estimates or estimate is None or memory_check_level(spec) != 'error'
            or any(mesh is None for mesh in mesh_estimates.values())):
        return False
    verdict = memory_verdict(spec, mesh_estimates, estimate, memory_budget, host_budget)
    return verdict.over and bool(verdict.pending)


MANY_FREQUENCIES = 40   # direct solves of a frequency response above which the adaptive sweep is suggested


def _issue_key(issue) -> tuple:
    """(path, message without its numbers): the same finding on other element counts."""
    return tuple(issue.path), re.sub(r'\d[\d.,e+-]*', '#', issue.message)


class _Validator:
    """One validation pass: partial evaluation (parameters, geometry, mesh) in __init__, the checks in run()."""

    def __init__(self, spec, registry, estimates, memory_budget=None, host_budget=None):
        self.spec = spec
        self.registry = registry
        self.memory_budget = memory_budget
        self.host_budget = host_budget
        self.estimates = estimates
        self.issues = []
        self.n_errors = 0
        self.reported_gaps = {}   # unset material values named so far (unset_values: told once per model)
        inputs = estimates.inputs
        self.unavailable = inputs.unavailable   # parameters without a value that references alone read
        self.unavailable_at = {}   # {name: [texts of the sweep values or parameter sets that leave it without one]}
        meshes, mesh_errors = dict(estimates.meshes), dict(estimates.mesh_errors)
        default_name = next(iter(meshes), '')
        self.vctx = ValidationContext(spec=spec, registry=registry, parameters=inputs.parameters,
                                      parameter_errors=inputs.parameter_errors, shapes=inputs.shapes,
                                      geometry_errors=inputs.geometry_errors, mesh=meshes.get(default_name),
                                      mesh_error=mesh_errors.get(default_name), study_type=spec.study.type,
                                      state_names=state_field_names(spec, registry), meshes=meshes,
                                      mesh_errors=mesh_errors, mesh_name=default_name)
        self.vctx.plain_roles = estimates.plain_roles
        self.state_names = frozenset(self.vctx.state_names)
        self.output_names = output_field_names(spec, registry)   # {field name: (physics, field)}, read-only
        self.objects = _first_by_name(spec.geometry)
        self.varied = varied_members(spec)
        self.selections = _first_by_name(spec.selections)
        self.physics_by_name = _first_by_name(spec.physics)
        self.consumed = consumed_objects(spec)
        self.parts = object_parts(spec)   # '<composite>.<part>' -> chain of objects
        self.physics_entries = []   # (PhysicsSpec, PhysicsType, settings values or None) of registered physics
        self.scalar_names = set()   # '<physics>_<scalar>' of scalar outputs (check_physics, target_scalar_outputs)
        self.mesh_inputs_ok = True  # False when physics settings / boundary providers (mesh estimate inputs) fail
        self.painted_materials = set()   # names of the materials that fill cells (_check_material_overrides)
        self._base_errors = {}   # physics name, or node path of a text -> _issue_key of its errors at the base values
        self.empty_object_messages = {}   # (mesh name, domain object) -> warning when it selects no cell, else None

    def run(self):
        self.check_names()
        self.check_parameters()
        domain_ok = self.check_domain()
        self.check_geometry()
        self.check_selections()
        self.check_materials()
        self.check_physics()
        self.check_symmetry()
        self.check_periodic_sides()
        self.check_features()
        self.check_couplings()
        self.check_meshes(domain_ok)
        self.check_memory()
        self.check_solvers()
        self.check_study()
        self.check_derived_values()
        self.check_analytic_curves()
        self.check_derived_curves()
        self._delegate_issues(('app',), 'the app check', app_issues, self.spec, self.registry, self.vctx.parameters)
        self.check_estimated()
        if not self.n_errors:
            self._call(('study',), 'the sweep method suggestion', self._suggest_adaptive_sweep)
        return self.issues

    # ---- issue collection ----
    def append(self, issue):
        self.issues.append(issue)
        if issue.level == 'error':
            self.n_errors += 1

    def add(self, level, path, message):
        self.append(Issue(level, tuple(path), message))

    def error(self, path, message):
        self.add('error', path, message)

    def warning(self, path, message):
        self.add('warning', path, message)

    def info(self, path, message):
        self.add('info', path, message)

    def _call(self, path, owner, callback, *args):
        """(callback(*args), True); an exception becomes an error Issue at path and gives (None, False)."""
        try:
            return callback(*args), True
        except Exception as exc:   # a crashing definition callback must not take down validation (GUI, build)
            self.error(path, internal_error_text(owner, exc))
            return None, False

    def _known_type(self, path, lookup, name):
        """lookup(name) (a registry or PhysicsType.feature_type lookup), or None after an error at path naming the
        registered names."""
        try:
            return lookup(name)
        except KeyError as exc:
            self.error(path, error_message(exc))
            return None

    def _delegate_issues(self, path, owner, callback, *args):
        """Append the Issues returned by a type's validate callback (iterated inside the exception guard); its size
        refusals on estimated element counts await the built mesh (_awaiting_mesh)."""
        result, ok = self._call(path, owner, lambda: list(callback(*args) or ()))
        if not ok:
            return
        for issue in self._awaiting_mesh(result, callback, args):
            if isinstance(issue, Issue):
                self.append(issue)
            else:
                self.error(path, f'internal error in {owner}: returned {issue!r} instead of an Issue')

    def _awaiting_mesh(self, issues, callback, args):
        """issues with the errors that come from an estimated element count alone (gone when the callback sees the
        smallest mesh: direct-solver size limits) as awaits_mesh warnings: the build meshes, then validates on the
        built counts."""
        meshes = self.vctx.meshes
        estimated = [name for name, mesh in meshes.items() if has_estimated_counts(mesh)]
        if not estimated or not any(isinstance(issue, Issue) and issue.level == 'error' for issue in issues):
            return issues
        smallest = {name: with_smallest_counts(mesh) if name in estimated else mesh for name, mesh in meshes.items()}
        try:
            with self.vctx.on_estimates(smallest):
                kept = {_issue_key(issue) for issue in callback(*args) or () if issue.level == 'error'}
        except Exception:   # the counts cannot be told apart from the other causes: every error stands
            return issues
        mesh_names = ', '.join(repr(name) for name in estimated)
        return [replace(issue, level='warning', awaits_mesh=True,
                        message=f'{issue.message}. Not refused yet: the element count of mesh {mesh_names} is '
                                'estimated; Compute makes the mesh first and then decides on its real size')
                if isinstance(issue, Issue) and issue.level == 'error' and _issue_key(issue) not in kept else issue
                for issue in issues]

    def check_symmetry(self):
        """Symmetry 2.7: geometry drawn beyond a mirror plane / the (r, z) axis vs its mirror image (warnings); none on a
        polar / spherical domain (no mirror plane, its axis is a coordinate line)."""
        if self.vctx.domain_map is not None and self.vctx.domain_map.mapped:
            return
        self._delegate_issues(('model',), 'the symmetry check', symmetry_issues, self.vctx)

    def check_periodic_sides(self):
        """What lies along one side of a periodic pair must continue on the other (model.periodic_sides)."""
        self._delegate_issues(('model',), 'the periodic side check', periodic_side_issues, self.vctx)

    # ---- names (rules of brief 6.3) ----
    def check_names(self):
        spec = self.spec
        entity_names = set()   # geometry objects and selections share one namespace
        for head, category, items in (('geometry', 'geometry object', spec.geometry),
                                      ('selection', 'selection', spec.selections)):
            for item in items:
                path = (head, item.name)
                problem = _name_problem(item.name, category)
                if problem is None and item.name in RESERVED_ENTITY_NAMES:
                    problem = f"'{item.name}' is reserved (outer faces {', '.join(OUTER_FACES_3D)} and 'all')"
                if problem is None and item.name in entity_names:
                    problem = f"duplicate name '{item.name}' (geometry objects and selections share one namespace)"
                if problem is not None:
                    self.error(path, problem)
                entity_names.add(item.name)
        for head, category, items in (('material', 'material', spec.materials), ('physics', 'physics', spec.physics),
                                      ('coupling', 'coupling', spec.couplings), ('solver', 'solver', spec.solvers),
                                      ('derived', 'derived value', spec.derived_values),
                                      ('curve', 'analytic curve', spec.analytic_curves),
                                      ('derived_curve', 'derived curve', spec.derived_curves)):
            self._check_unique_names(items, (head,), category)
        for physics in spec.physics:
            self._check_unique_names(physics.features, ('feature', physics.name), 'feature')

    def _check_unique_names(self, items, path_head, category):
        seen = set()
        for item in items:
            problem = _name_problem(item.name, category)
            if problem is None and item.name in seen:
                problem = f"duplicate {category} name '{item.name}'"
            if problem is not None:
                self.error(path_head + (item.name,), problem)
            seen.add(item.name)

    # ---- parameters and domain ----
    def check_parameters(self):
        path = ('parameters',)
        parameter_errors = self.vctx.parameter_errors
        order = {}
        for index, parameter in enumerate(self.spec.parameters):
            order.setdefault(parameter.name if isinstance(parameter.name, str) else repr(parameter.name), index)
        for name, message in sorted(parameter_errors.items(), key=lambda item: order.get(item[0], len(order))):
            self.error(path, f"parameter '{name}': {message}")
        for text in unavailable_texts(self.spec, self.unavailable):
            self.warning(path, text)
        field_names = self.state_names | frozenset(self.output_names)
        for parameter in self.spec.parameters:
            if parameter.name in field_names and parameter.name not in parameter_errors:
                self.error(path, f"parameter '{parameter.name}' has the name of a physics field; rename it")

    def check_domain(self):
        """Domain size > 0 (size_y null: a 1D model); True when the sizes are valid."""
        domain_ok = True
        for axis in ('size_x', 'size_y'):
            if axis == 'size_y' and self.spec.domain.size_y is None:
                continue   # a 1D model (symmetry 2.20): geometry.domain_map checks the rest
            if self._check_number(('geometry',), f'domain {axis}', getattr(self.spec.domain, axis)) is None:
                domain_ok = False
        if self.spec.domain.size_z is not None:   # spec v2: a 3D model
            if self._check_number(('geometry',), 'domain size_z', self.spec.domain.size_z,
                                  extra=' (or null for a 2D model)') is None:
                domain_ok = False
        return self._check_coordinates() and domain_ok

    def _check_coordinates(self):
        """DomainSpec coordinates: a known grid, its radius_min / angle_min, the angle range (geometry.domain_map);
        a warning for radius_min / angle_min set on a Cartesian grid. True when they are valid."""
        domain = self.spec.domain
        if domain.coordinates not in DOMAIN_COORDINATES:
            self.error(('geometry',), f"domain coordinates {short_repr(domain.coordinates)} is not one of "
                                      f"{', '.join(DOMAIN_COORDINATES)}")
            return False
        if domain.angle_wrap != 'none' and domain.coordinates != 'polar':
            self.error(('geometry',), f"domain angle_wrap {short_repr(domain.angle_wrap)} joins the angle faces of a "
                                      f"polar domain; the {domain.coordinates} grid has none: set it to 'none'")
            return False
        # 1D (size_y None): geometry.domain_map refuses size_z, wraps, angle_min and a slab radius_min below
        if domain.coordinates == 'cartesian' and domain.size_y is not None:
            unused = [name for name in ('radius_min', 'angle_min') if getattr(domain, name) not in (0, 0.0)]
            if unused:
                self.warning(('geometry',), f"domain {' / '.join(unused)} only apply to polar / spherical "
                                            'coordinates; they are ignored on the Cartesian grid')
            return True
        for name in ('radius_min', 'angle_min'):
            _, message = self._scalar(getattr(domain, name))
            if message is not None:
                self.error(('geometry',), f'domain {name}: {message}')
                return False
        try:
            window_map = domain_map(self.spec, self.vctx.parameters)
        except ValueError as exc:
            if self.vctx.domain_size is not None:   # else reported above
                self.error(('geometry',), error_message(exc))
            return False
        return self._check_angle_wrap(window_map)

    def _check_angle_wrap(self, window_map):
        """A phi wrap repeats the sector 2 pi / size_y times: a warning when that is no whole number, an error for an
        antiperiodic wrap unless it is even (the angular Bloch phase pi of a C_N sector). True unless an error."""
        if window_map.angle_wrap == 'none':
            return True
        sectors = 2.0 * math.pi / window_map.size_y
        whole = round(sectors)
        is_whole = abs(sectors - whole) <= 1e-6 * sectors
        if window_map.angle_wrap == 'antiperiodic' and not (is_whole and whole % 2 == 0):
            self.error(('geometry',), f"domain angle_wrap 'antiperiodic' (u changes sign across the wrap: the angular "
                                      f'Bloch phase pi of a C_N sector) needs an even number N = 2 pi / size_y of '
                                      f'sectors, got {sectors:.6g}')
            return False
        if not is_whole:
            self.warning(('geometry',), f"domain angle_wrap {window_map.angle_wrap!r}: 2 pi / size_y = {sectors:.6g} "
                                        'is no whole number of sectors, so the wrapped solution belongs to no full '
                                        'circle (a C_N sector spans 2 pi / N)')
        return True

    # ---- geometry and selections ----
    def check_geometry(self):
        name_counts = Counter(obj.name for obj in self.spec.geometry)
        composite_users = {}   # input object -> composites reading it, in order
        sampled = []           # (path, resolved shape) of the curves followed by chords
        for obj in self.spec.geometry:
            path = ('geometry', obj.name)
            kind = GEOMETRY_KINDS.get(obj.kind)
            own_problem = False
            if kind is not None and isinstance(obj.params, dict):
                own_problem = not self._check_values(path, kind.params, obj.params, 'parameter', frozenset(),
                                                     check_refs=False, parameters=self._object_parameters(obj))
                if own_problem and obj.name not in self.varied and uses_copy_index(obj, self.vctx.parameters):
                    self.info(path, "i, j and k number the copies only under an array of varying copies (kind "
                                    f"'{VARIED_KIND}'), not under a plain array")
                if kind.composite:
                    for input_name in composite_inputs(kind, obj.params):
                        composite_users.setdefault(input_name, []).append(obj.name)
            if not own_problem and name_counts[obj.name] == 1 and obj.name in self.vctx.geometry_errors:
                self.error(path, self.vctx.geometry_errors[obj.name])
            if kind is not None and isinstance(obj.params, dict):
                self._check_object_dimensions(path, obj, kind)
            if kind is not None and kind.name in (CAD_KIND, SHEET_KIND):
                self._check_gmsh_only_object(path, kind)
            shape = self.vctx.shapes.get(obj.name)
            if shape is not None and shape.kind == 'array' and name_counts[obj.name] == 1:
                overlap = array_overlap(obj.name, self.vctx.shapes)
                if overlap is not None:
                    self.warning(path, overlap)
            if shape is not None and obj.kind == VARIED_KIND and name_counts[obj.name] == 1:
                overlap = varied_overlap(obj.name, self.vctx.shapes)
                if overlap is not None:
                    self.warning(path, overlap)
                left_out = shape.values['n_drawn'] - len(shape.values['inputs'])
                self.info(path, f"{len(shape.values['inputs'])} copies" + (f', {left_out} left out' if left_out else ''))
            if shape is not None and shape.kind in SAMPLED_KINDS and name_counts[obj.name] == 1:
                sampled.append((path, shape))
            if shape is not None and obj.kind == PRINTED_KIND and name_counts[obj.name] == 1:
                self._check_mask_edge(path, shape.values)
        for input_name, users in composite_users.items():
            for user in users[1:]:
                if user == users[0]:
                    self.error(('geometry', user), f"lists '{input_name}' more than once")
                else:
                    self.error(('geometry', user), f"'{input_name}' is already an input of '{users[0]}'; "
                                                   f"an object can feed one composite only")
        for path, shape in sampled:
            self._check_chords(path, shape, composite_users)

    def _object_parameters(self, obj):
        """What the settings of a geometry object may use: the parameters, under an array of varying copies also the
        copy indices and its definitions."""
        if obj.kind != VARIED_KIND and obj.name not in self.varied:
            return None
        return value_parameters(self.spec, obj.name, self.vctx.parameters)

    def _check_chords(self, path, shape, composite_users):
        """How closely the chords of a sampled curve follow it; a warning in a resonance study where the area they miss
        moves a resonance noticeably (d lambda / lambda = half the relative change of the area that holds the field)."""
        values, count = shape.values, len(shape.values['points'])
        shortest, longest = values['chord_lengths']
        repeats = (f" in {values['equal_parts']} equal parts" if values.get('equal_parts', 0) > 1 else '')
        self.info(path, f"{'r(phi)' if shape.kind == POLAR_CURVE_KIND else 'the curve'} is followed by {count} chords "
                        f"of {shortest:.3g} to {longest:.3g} m{repeats}, which leave it by up to "
                        f"{values['chord_error']:.2g} m (settings: segments, tolerance)")
        if self.spec.study.type not in (EIGENFREQUENCY_STUDY, *OPTOMECHANICAL_STUDIES):
            return
        body = shape.name   # what is left of the shape when the others are cut from it
        while composite_users.get(body) and getattr(self.vctx.shapes.get(composite_users[body][0]), 'kind', '') in (
                'difference', 'intersection'):
            body = composite_users[body][0]
        if body == shape.name or (values.get('axis') or 'z') != 'z':
            body, (x, y) = shape.name, np.transpose(values['points'])
            area = 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))
        else:
            x0, y0, x1, y1 = bounding_box(body, self.vctx.shapes)
            steps = (np.arange(_AREA_PIXELS) + 0.5) / _AREA_PIXELS
            mask = rasterize(body, self.vctx.shapes, *np.meshgrid(x0 + steps * (x1 - x0), y0 + steps * (y1 - y0)), np)
            area = float(np.mean(mask)) * (x1 - x0) * (y1 - y0)
        shift = 0.5 * values['chord_area'] / area if area > 0.0 else 0.0
        if not shift > _CHORD_SHIFT:
            return
        # the shift falls with the square of the number of chords, to about a fifth: some more of them
        factor, left = math.sqrt(1.25 * shift / _CHORD_SHIFT), _CHORD_SHIFT
        if values.get('tolerance') is not None:
            remedy = f"tolerance {values['chord_error'] / factor ** 2:.2g} m"
        else:
            parts = values.get('equal_parts') or 1
            most = POLAR_CURVE_MOST if shape.kind == POLAR_CURVE_KIND else (
                SPLINE_MAX_VERTICES // len(values['control_points']))
            segments = max(min(math.ceil(values['segments'] * factor / parts) * parts, most), values['segments'])
            remedy, left = f'segments {segments}', max(left, shift * (values['segments'] / segments) ** 2)
            remedy += f' (at most {most})' if segments >= most else ''
        self.warning(path, f"the chords of the curve miss {2.0 * shift:.2g} of the area of '{body}': a resonance moves "
                           f'by up to about half of that, {shift:.2g} of its wavelength or frequency '
                           f'({shift * 1550.0:.2g} nm at 1550 nm). {remedy} brings it to {left:.1g}')

    def _check_mask_edge(self, path, values):
        """A mask that ends on a face of the domain, or shortly past it, prints a rounded end there although the device
        goes on (a mirror face, a guide running out): a warning."""
        size = self.vctx.domain_size
        if size is None or self.spec.domain.coordinates in ('polar', 'spherical'):
            return
        x0, y0, x1, y1 = values['mask_box']
        reach = 3.0 * values['blur']
        faces = [face for face, past in (('x_lo', -x0), ('x_hi', x1 - size[0]), ('y_lo', -y0), ('y_hi', y1 - size[1]))
                 if -1e-9 * max(size) <= past < reach]
        if faces:
            self.warning(path, f"its mask shapes end on or just past {', '.join(faces)}, so the printed shape is "
                               f'rounded and pulled back there as at a real end. Where the device goes on, draw them '
                               f'at least {reach:g} m (3 blur lengths) past the edge, with their mirror image at a '
                               'mirror plane')

    def _check_object_dimensions(self, path, obj, kind):
        """3D-only kinds and set z params in a 2D model are errors; in 3D a point / line z must lie in [0, size_z]."""
        if not self.spec.is_3d:
            if 2 not in kind.dimensions:
                kinds_2d = ', '.join(name for name, other in GEOMETRY_KINDS.items() if 2 in other.dimensions)
                self.error(path, f'a {kind.name} exists only in 3D models; set the domain size_z (3D) or use a '
                                 f'2D kind ({kinds_2d})')
                return
            set_z = [name for name in Z_PARAM_NAMES if z_param_set(name, obj.params.get(name))]
            if set_z:
                self.error(path, f"{', '.join(set_z)} {'is' if len(set_z) == 1 else 'are'} only used in 3D models; "
                                 f"clear {'it' if len(set_z) == 1 else 'them'} or set the domain size_z")
            return
        size_z = self.vctx.size_z
        height, message = (self._scalar(obj.params['z'])
                           if obj.params.get('z') is not None and kind.entity_kind in ('point', 'line')
                           else (None, None))
        if size_z is not None and message is None and height is not None:
            tolerance = 1e-9 * size_z
            if not -tolerance <= height <= size_z + tolerance:
                self.error(path, f'z = {height:g} m lies outside the domain height 0 .. {size_z:g} m')

    def _check_gmsh_only_object(self, path, kind):
        """cad_solid objects: every used mesh 'tetrahedra' with mesher 'gmsh' and no sweep_axis; sheets: 'tetrahedra'
        without sweep_axis (mesher builtin: a rectilinear polygon whose plane and vertex lines become node planes);
        tetrahedral_meshing.tetrahedralize refuses the same."""
        builtin_ok = kind.name == SHEET_KIND
        unfit = [mesh.name for mesh in self.spec.used_meshes()
                 if not (mesh.kind == TETRAHEDRON_MESH and mesh.sweep_axis != 'z'
                         and (mesh.mesher == 'gmsh' or builtin_ok))]
        if unfit:
            meshes = ', '.join(repr(name) for name in unfit)
            mesher = "mesher 'gmsh' or 'builtin'" if builtin_ok else "mesher 'gmsh'"
            self.error(path, f"a {kind.name} needs tetrahedron meshes that conform to it: every mesh a physics uses "
                             f"must have kind 'tetrahedra', {mesher} and sweep_axis 'none', not so: {meshes}")
            return
        shape = self.vctx.shapes.get(path[-1])
        builtin = [mesh.name for mesh in self.spec.used_meshes() if mesh.mesher == 'builtin']
        if builtin_ok and builtin and shape is not None:
            polygon = np.asarray(shape.values['polygon'], dtype=np.float64)
            edges = np.roll(polygon, -1, axis=0) - polygon
            if not np.all((np.abs(edges[:, 0]) <= 1e-12 * np.abs(polygon).max())
                          | (np.abs(edges[:, 1]) <= 1e-12 * np.abs(polygon).max())):
                self.error(path, f"a sheet with slanted edges does not conform to the builtin Kuhn mesh (mesh "
                                 f"{', '.join(repr(name) for name in builtin)}): give it edges along the axes or use "
                                 "mesher 'gmsh'")

    def check_selections(self):
        for selection in self.spec.selections:
            path = ('selection', selection.name)
            if selection.kind not in SELECTION_KINDS:
                self.error(path, f"unknown selection kind {selection.kind!r}; valid: {', '.join(SELECTION_KINDS)}")
                continue
            problems, _ = self._entity_problems(selection.entities, selection.kind)
            for problem in problems:
                self.error(path, problem)
            if selection.kind == 'interface':
                if selection.side not in INTERFACE_SIDES:
                    self.error(path, f"side: an interface selection reads one side of the outline: "
                                     f"{' or '.join(INTERFACE_SIDES)}, got {short_repr(selection.side)}")
                if self.spec.dimensions != 2:
                    self.error(path, f'interface selections need a 2D model ({self.spec.dimensions}D: not yet)')
            elif selection.side != '':
                self.error(path, "side applies to 'interface' selections only; clear it")

    def _materials_named_by_features(self) -> frozenset:
        """Names of the materials a feature refers to by a 'ref' Param (a design region's materials, a laminate's
        layers)."""
        named = set()
        for physics_spec, physics_type in known_physics(self.spec, self.registry):
            for feature_type in physics_type.features:
                keys = [param.name for param in feature_type.params if param.ref_kind == 'material']
                if keys:
                    named.update(feature.params.get(key) for feature in physics_spec.features for key in keys
                                 if feature.enabled and feature.type == feature_type.name
                                 and isinstance(feature.params, dict))
        return frozenset(name for name in named if isinstance(name, str))

    def _check_selection(self, path, selection, kind, *entity_rules, outside_quiet=False, point_advice=''):
        """'selection: ...' errors at path for an entity list (_entity_problems; entity_rules: object_kinds,
        allow_outer_faces, allow_interior, surface_kinds), then the empty-object warnings of its domain / boundary objects
        and the errors of its lines / sheets (_check_surfaces); returns
        (problems, expanded entity list or None). outside_quiet: objects wholly outside the domain are not warned about
        (materials: a layout larger than the simulated region; the canvas notes it once). point_advice:
        FeatureType.point_advice."""
        problems, expanded = self._entity_problems(selection, kind, *entity_rules)
        advice = f'. {point_advice}' if point_advice and problems and self._names_point(selection) else ''
        for problem in problems:
            self.error(path, f'selection: {problem}{advice}')
        if expanded and not problems and kind in ('domain', 'boundary'):
            self._check_object_cells(path, expanded, outside_quiet)
            self._check_surfaces(path, expanded)
        return problems, expanded

    def _check_surfaces(self, path, entities):
        """Errors for the lines / sheets of a boundary selection (FeatureType.surface_kinds): on rectangular cells, and
        outside the window."""
        surfaces = [name for name in entities if name in self.vctx.shapes
                    and self.vctx.shapes[name].kind in SURFACE_KINDS]
        for name in surfaces:
            kind = self.vctx.shapes[name].kind
            if self.vctx.mesh is not None and self.vctx.mesh.kind == TENSOR_MESH:
                self.error(path, f"the {kind} '{name}' needs a mesh that follows it: set the mesh kind to "
                                 f"'{TRIANGLE_MESH if kind == 'line' else TETRAHEDRON_MESH}', or draw the part as an "
                                 'object one cell thick along the face and select that')
            elif self.vctx.domain_size is not None and outside_window(name, self.vctx.shapes, self.vctx.domain_size,
                                                                      self.vctx.size_z):
                self.error(path, f"the {kind} '{name}' has no part inside the domain: move it onto the outer face or "
                                 'into the domain')

    def _names_point(self, entities) -> bool:
        """Whether a list names a point: a point object or a selection of points."""
        for name in entities if isinstance(entities, (list, tuple)) else ():
            if not isinstance(name, str):
                continue
            if name in self.selections:
                kind = self.selections[name].kind
            else:
                geometry_kind = GEOMETRY_KINDS.get(self.objects[name].kind) if name in self.objects else None
                kind = None if geometry_kind is None else geometry_kind.entity_kind
            if kind == 'point':
                return True
        return False

    def _entity_problems(self, entities, kind, object_kinds=(), allow_outer_faces=True, allow_interior=True,
                         surface_kinds=()):
        """(messages, expanded entity list or None) for an entity list that must hold `kind` entities."""
        if not isinstance(entities, (list, tuple)):
            return [f'expected a list of entity names, got {short_repr(entities)}'], None
        wrong_kind = [name for name in entities
                      if isinstance(name, str) and name in self.selections and self.selections[name].kind != kind]
        if wrong_kind:
            valid = self._valid_entities_text(kind, object_kinds, allow_outer_faces, allow_interior, surface_kinds)
            return [f"selection '{name}' is a {self.selections[name].kind} selection; {kind} entities are needed; "
                    f"{valid}" for name in wrong_kind], None
        problems = []
        try:
            expanded = expand_entities(self.spec, entities)
        except ValueError as exc:   # selection cycle or a non-text entity
            return [str(exc)], None
        for name in expanded:
            problem = self._entity_problem(name, kind, object_kinds, allow_outer_faces, allow_interior, surface_kinds)
            if problem is not None:
                problems.append(problem)
        return problems, expanded

    def _entity_problem(self, name, kind, object_kinds, allow_outer_faces, allow_interior, surface_kinds):
        """Message when one expanded entity does not fit a `kind` selection (ending in the valid names), else None."""
        def with_valid_names(message):
            valid = self._valid_entities_text(kind, object_kinds, allow_outer_faces, allow_interior, surface_kinds)
            return f'{message}; {valid}'

        if name == 'all':
            if kind != 'domain':
                return with_valid_names(f"'all' (the whole domain) is not {_ENTITY_KIND_TEXT[kind]}")
            if object_kinds:
                return with_valid_names(f"'all' is not allowed here; select a {' or '.join(object_kinds)} object")
            return None
        if name in outer_faces(self.spec):
            if kind != 'boundary':
                return with_valid_names(f"outer face '{name}' is not {_ENTITY_KIND_TEXT[kind]}")
            if not allow_outer_faces:
                return with_valid_names(f"outer face '{name}' is not allowed here; select a domain object perimeter")
            return None
        if PART_SEPARATOR in name:
            problem = self._part_problem(name, kind, object_kinds, allow_interior)
            return None if problem is None else with_valid_names(problem)
        obj = self.objects.get(name)
        if obj is None:
            return with_valid_names(f"unknown entity '{name}'")
        if kind == 'boundary' and obj.kind in surface_kinds:
            if name not in surface_entities(self.spec, surface_kinds):
                return with_valid_names(f"'{name}' is a {obj.kind}, which has no area in a 3D model: draw a sheet")
            return None
        geometry_kind = GEOMETRY_KINDS.get(obj.kind)
        if geometry_kind is None:
            return None   # unknown geometry kind: reported at the geometry object
        needed_entity_kind = 'domain' if kind in ('domain', 'boundary', 'interface') else kind
        if geometry_kind.entity_kind != needed_entity_kind:
            return with_valid_names(f"'{name}' is a {obj.kind}, not {_ENTITY_KIND_TEXT[kind]}")
        if kind == 'boundary' and not allow_interior:
            return with_valid_names(f"'{name}': object perimeters are not allowed here; select an outer face")
        if name in self.consumed:
            part = next((part for part, chain in self.parts.items() if chain[-1] == name), None)
            return with_valid_names(
                f"'{name}' is an input of a composite object, so its name alone cannot be selected" + (
                    '; it is a drawing on a mask and no part of the device' if name in mask_objects(self.spec)
                    else '' if part is None else
                    f"; '{part}' selects its whole drawn shape, also where the composite cuts it away" + (
                        ', in every copy of the array' if any(
                            self.objects[item].kind in ('array', VARIED_KIND) for item in self.parts[part][:-1]) else '')))
        if object_kinds and obj.kind not in object_kinds:
            return with_valid_names(f"'{name}' is a {obj.kind}; allowed here: {', '.join(object_kinds)}")
        return None

    def _part_problem(self, name, kind, object_kinds, allow_interior):
        """Message when '<composite>.<part>' does not fit a `kind` selection, else None."""
        top, _, part = name.partition(PART_SEPARATOR)
        chain = self.parts.get(name)
        if chain is None:
            right = next((other for other, objects in self.parts.items() if objects[-1] == part), None)
            if right is not None:
                return (f"'{name}': '{part}' is a part of '{right.partition(PART_SEPARATOR)[0]}' "
                        f"(the composite that is no input itself): write '{right}'")
            if part in mask_objects(self.spec):
                return f"'{name}': '{part}' is a drawing on a mask and no part of the device: select the printed shape"
            return f"'{name}': no object '{part}' in a composite '{top}'"
        if kind not in ('domain', 'boundary', 'interface'):
            return f"'{name}' is a {self.objects[part].kind}, not {_ENTITY_KIND_TEXT[kind]}"
        if kind == 'boundary' and not allow_interior:
            return f"'{name}': object perimeters are not allowed here; select an outer face"
        if object_kinds:
            return (f"'{name}' is part of a composite; here the object itself is needed "
                    f"({', '.join(object_kinds)}): draw one that is no input of a composite")
        return None

    def _valid_entities_text(self, kind, object_kinds, allow_outer_faces, allow_interior, surface_kinds):
        """'valid <kind> entities: a, b' (or 'none') for the end of a selection message."""
        valid = self._valid_entity_names(kind, object_kinds, allow_outer_faces, allow_interior, surface_kinds)
        parts = (list(self.parts) if kind in ('domain', 'boundary', 'interface') and not object_kinds
                 and (kind != 'boundary' or allow_interior) else [])
        shown = f"; parts of composites: {', '.join(parts[:5])}{', ...' if len(parts) > 5 else ''}" if parts else ''
        return f"valid {kind} entities: {', '.join(valid) or 'none'}{shown}"

    def _valid_entity_names(self, kind, object_kinds, allow_outer_faces, allow_interior, surface_kinds):
        """Sorted names a `kind` entity list accepts here: 'all', outer faces and objects that fit, plus the
        selections of that kind."""
        valid = set()
        for name in _ENTITY_LISTINGS[kind](self.spec):
            if name == 'all':
                accepted = not object_kinds
            elif name in OUTER_FACES_3D:
                accepted = allow_outer_faces
            else:   # a geometry object of the right entity kind (composite inputs already left out)
                accepted = ((kind != 'boundary' or allow_interior)
                            and (not object_kinds or self.objects[name].kind in object_kinds))
            if accepted and isinstance(name, str):
                valid.add(name)
        if kind == 'boundary':
            valid.update(name for name in surface_entities(self.spec, surface_kinds) if isinstance(name, str))
        valid.update(selection.name for selection in self.spec.selections
                     if selection.kind == kind and isinstance(selection.name, str))
        return sorted(valid)

    # ---- materials ----
    def check_materials(self):
        property_params = {param.name: param for _, param in self.registry.material_property_params()}
        removed = {name: text for physics_type in self.registry.physics_types()
                   for name, text in physics_type.removed_material_properties.items()}
        present_reads = self._present_material_reads()
        ignored = self._ignored_material_properties()
        merged = merged_materials(self.vctx) if ignored else None
        expanded_selections = []
        for index, material in enumerate(self.spec.materials):
            path = ('material', material.name)
            library = material.library   # None or '' = no library (as materials.effective_material_data)
            if library not in (None, '') and (not isinstance(library, str) or library not in MATERIAL_LIBRARY):
                self.error(path, f"unknown library material {library!r}; available: {', '.join(MATERIAL_LIBRARY)}")
            properties = material.properties if isinstance(material.properties, dict) else {}
            if properties is not material.properties:
                self.error(path, f'properties must be a mapping of name -> value, got '
                                 f'{short_repr(material.properties)}')
            if material.dispersion is not None and not isinstance(material.dispersion, (list, tuple)):
                self.error(path, f'dispersion must be a list of pole dicts or None, got '
                                 f'{short_repr(material.dispersion)}')
            elif crystal_entries(material.dispersion):
                self._check_crystal_entries(path, crystal_entries(material.dispersion))
                if crystal_axis_conflict(material.dispersion):
                    self.error(path, crystal_axis_conflict(material.dispersion))
            for key, raw in properties.items():
                param = property_params.get(key)
                if param is None:
                    if key in removed:
                        self.error(path, f'material property {key!r} no longer exists: {removed[key]}')
                        continue
                    known = ', '.join(property_params) or 'none (no physics type registered)'
                    self.error(path, f"unknown material property {key!r}; known: {known}")
                    continue
                if raw is None:
                    continue   # unset: the library value (if any) applies
                message = self._value_message(param, raw, self.state_names)
                if message is not None:
                    self.error(path, f"property '{key}': {message}")
                else:
                    self._check_soft_range(path, f"property '{key}'", param, raw)
            if present_reads is not None:
                self._check_unread_properties(path, properties, property_params, *present_reads, ignored)
            self._check_table_opt_outs(path, material.library, properties)
            problems, expanded = self._check_selection(path, material.selection, 'domain', outside_quiet=True)
            if expanded == [] and not problems and material.name not in self._materials_named_by_features():
                self.warning(path, 'not assigned to any domain; it has no effect')
            if ignored and expanded and not problems:
                self._check_ignored_properties(path, material, properties, merged[index][1], ignored,
                                               () if present_reads is None else present_reads[1])
            expanded_selections.append(None if problems else expanded)
        self._check_material_overrides(expanded_selections)

    def _check_table_opt_outs(self, path, library, properties):
        """Warn for a library table opt-out (TABLE_KINDS opt_out_property = false) without that table in the
        material's library entry: it drops nothing."""
        entry = MATERIAL_LIBRARY.get(library) if isinstance(library, str) else None
        for kind, spec in TABLE_KINDS.items():
            if properties.get(spec.opt_out_property) is False and kind not in ((entry and entry.tables) or {}):
                source = f"library material '{library}'" if entry is not None else 'no library material'
                self.warning(path, f'{spec.opt_out_property} = false has no effect: {source} has no {kind!r} table '
                                   f'({spec.model_property})')

    def _check_crystal_entries(self, path, entries):
        """Errors for more than one crystal entry, a malformed one, and a plane that does not fit the model: 'sagittal'
        (the default) in 2D, 'full' (written out) in 3D. Called only with entries: the import is local so the selftest
        cache ties crystal_tensors to crystal models only."""
        from ..materials.crystal_tensors import FULL_PLANE, SAGITTAL_PLANE, entry_settings
        if len(entries) > 1:
            self.error(path, f'only one crystal entry per material, got {len(entries)}')
        for entry in entries:
            try:
                _, _, plane = entry_settings(entry)
            except (ValueError, TypeError) as exc:   # TypeError: an unhashable value from a hand-edited file
                self.error(path, str(exc))
                continue
            if self.spec.is_3d and entry.get('plane') != FULL_PLANE:
                self.error(path, f"crystal entry: a 3D model expands the crystal in all three axes: set 'plane': "
                                 f"'{FULL_PLANE}' (model x, y, z = the rotated X1', X2', X3'; got "
                                 f"{entry.get('plane', SAGITTAL_PLANE)!r})")
            elif not self.spec.is_3d and plane != SAGITTAL_PLANE:
                self.error(path, f"crystal entry: plane '{plane}' is for 3D models; a 2D model takes 'plane': "
                                 f"'{SAGITTAL_PLANE}' (model x, y, z = X1', X3', -X2')")

    def _present_material_reads(self):
        """(present physics type names, material property names they read), or None when the model has no physics or
        an unregistered physics type (then nothing is known to be unread)."""
        present_types, by_features, feature_only = {}, [], set()
        for physics in self.spec.physics:
            try:
                physics_type = present_types.setdefault(physics.type, self.registry.physics_type(physics.type))
            except (KeyError, TypeError):   # unknown type: reported by check_physics
                return None
            for feature_type in physics_type.features:
                if feature_type.reads_material_properties:
                    feature_only.update(feature_type.reads_material_properties)
                    if any(feature.enabled and feature.type == feature_type.name for feature in physics.features):
                        by_features.extend(feature_type.reads_material_properties)
        if not present_types:
            return None
        own = [param.name for physics_type in present_types.values() for param in physics_type.material_properties
               if param.expands_to or param.name not in feature_only]
        read_names = list(dict.fromkeys(own + by_features))
        return list(present_types), read_names

    def _ignored_material_properties(self):
        """{material property name: [(present physics type name, consequence)]} over the
        PhysicsType.ignored_material_properties of the registered present types (unknown types: check_physics)."""
        ignored, seen = {}, set()
        for physics in self.spec.physics:
            try:
                physics_type = self.registry.physics_type(physics.type)
            except (KeyError, TypeError):
                continue
            if physics_type.name in seen:
                continue
            seen.add(physics_type.name)
            for name, consequence in physics_type.ignored_material_properties.items():
                ignored.setdefault(name, []).append((physics_type.name, consequence))
        return ignored

    def _check_ignored_properties(self, path, material, properties, merged, ignored, read_names=()):
        """For a selected material, per present type that ignores a property it carries non-zero
        (PhysicsType.ignored_material_properties): a warning saying what the type computes instead, whether another
        present type reads it (read_names), and naming the library material when the merge brought it in (merged None:
        the merge failed, reported above)."""
        for name, readers in ignored.items():
            raw = properties.get(name)
            from_library = raw is None and merged is not None and material.library not in (None, '')
            value = raw if raw is not None else (merged.get(name) if from_library else None)
            if not evaluates_to(value, self.vctx.parameters, lambda number: number != 0.0):
                continue   # unset or 0: the opt-out
            for type_name, consequence in readers:
                if raw is not None and name in read_names:   # another present physics reads it: intended there
                    self.warning(path, f"material '{material.name}' sets {name}, which {type_name} does not use "
                                       f'(another physics of the model does): {consequence} in {type_name}')
                elif raw is not None:
                    self.warning(path, f"material '{material.name}' sets {name}, which {type_name} does not use: "
                                       f'{consequence}. Remove it (or set it 0) to silence this')
                else:
                    self.warning(path, f"material '{material.name}': {name} = {short_repr(value)} comes from library "
                                       f"material '{material.library}', which {type_name} does not use: "
                                       f'{consequence}. Set {name} 0 on the material to silence this')

    def _check_unread_properties(self, path, properties, property_params, type_names, read_names, ignored):
        """Warn for user-set properties no present physics type declares (the builder ignores them); permittivity
        and gyration names are left to the EM types' own checks when any present type reads permittivity, the
        ignored_material_properties of present types to _check_ignored_properties."""
        reads_permittivity = any(name in PERMITTIVITY_PROPERTY_NAMES for name in read_names)
        unread = [key for key, raw in properties.items()
                  if raw is not None and key in property_params and key not in read_names and key not in ignored
                  and not (reads_permittivity and key in PERMITTIVITY_PROPERTY_NAMES + GYRATION_PROPERTY_NAMES)]
        if unread:
            self.warning(path, f"{', '.join(unread)} {'is' if len(unread) == 1 else 'are'} not read by the present "
                               f"physics ({', '.join(type_names)}) and ignored; they read: "
                               f"{', '.join(read_names) or 'no material property'}")

    def _check_material_overrides(self, expanded_selections):
        """Warn for materials whose cells are all taken by winning materials (geometry.material_paint_order); the others
        that select a cell are kept in painted_materials."""
        materials = self.spec.materials
        for index, (material, entities) in enumerate(zip(materials, expanded_selections)):
            if not entities:
                continue
            path = ('material', material.name)
            is_background = 'all' in entities
            if is_background:
                later_background = next((later.name for later, later_entities
                                         in zip(materials[index + 1:], expanded_selections[index + 1:])
                                         if later_entities and 'all' in later_entities), None)
                if later_background is not None:
                    self.warning(path, f"fully overridden by the later background material '{later_background}' "
                                       f"(both select 'all'; the later one wins)")
                    continue
            preview = self.vctx.material_map()
            if preview is not None and np.any(preview[0] == index + 1):
                self.painted_materials.add(material.name)
                continue   # wins a preview pixel
            overridden, ok = self._call(path, 'the material override check', self._overridden_on_mesh, index,
                                        expanded_selections)
            if not ok:
                continue
            reason = ("fully covered by geometry materials (a material selecting 'all' fills only the cells no other "
                      "material covers)" if is_background else
                      'fully covered by later materials (later materials win where selections overlap)')
            if overridden is not None:
                if overridden:
                    self.warning(path, f'{reason}; it has no effect')
                    continue
                objects = self._domain_objects(entities)   # none: a frame's material on its member lines
                if is_background or not objects or not all(map(self._selects_no_cell, objects)):
                    self.painted_materials.add(material.name)
                continue
            self.painted_materials.add(material.name)
            if preview is None or self.spec.dimensions == 3:   # the preview is an xy footprint: no z ends
                continue
            index_image, _, extent = preview   # too many mesh cells to test: judge on the coarse preview
            if self._preview_coverage(entities, index_image.shape, extent).any():
                pixel_width = (extent[1] - extent[0]) / index_image.shape[0]
                self.painted_materials.discard(material.name)
                self.warning(path, f'{reason} on the validation preview (pixels ~{pixel_width:.2g} m, coarser than '
                                   f'the mesh); it probably has no effect')

    def _overridden_on_mesh(self, index, expanded_selections):
        """True when the materials painted after material index take every window cell centre of the mesh estimate it
        selects (the build's rule), False when it keeps one or selects none, None without a mesh estimate or above
        MAX_COVERAGE_TEST_CELLS rasterised cells."""
        mesh = self._coverage_mesh()
        if mesh is None:
            return None
        shapes = self.vctx.shapes
        x_edges, y_edges = mesh.window_edges('x'), mesh.window_edges('y')
        x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])
        own_entities = expanded_selections[index]
        order = material_paint_order(expanded_selections)
        winner_entities = [entity for later in order[order.index(index) + 1:] for entity in expanded_selections[later]]
        if 'all' in winner_entities:
            return True
        own_objects = [] if 'all' in own_entities else self._domain_objects(own_entities)
        winner_objects = list(dict.fromkeys(self._domain_objects(winner_entities)))
        if mesh.domain_map is not None:   # polar / spherical: every window cell at its drawing-plane centre
            if 'all' not in own_entities and not own_objects:
                return False
            x_mapped, y_mapped = _mapped_window_centres(mesh)
            if x_mapped.size * (1 + len(own_objects) + len(winner_objects)) > MAX_COVERAGE_TEST_CELLS:
                return None
            kept = np.ones(x_mapped.shape, dtype=bool)
            if own_objects:
                kept = np.any([rasterize(name, shapes, x_mapped, y_mapped, np) for name in own_objects], axis=0)
            if not kept.any():
                return False
            for name in winner_objects:
                kept &= ~rasterize(name, shapes, x_mapped, y_mapped, np)
            return not kept.any()
        if mesh.z_edges is not None:   # 3D: objects end in z, so a full footprint need not cover every layer
            return self._overridden_in_3d(mesh, x_centres, y_centres, own_entities, own_objects, winner_objects)
        if 'all' not in own_entities:
            if not own_objects:
                return False   # no resolved domain object: reported by the selection / geometry checks
            boxes = [bounding_box(name, shapes) for name in own_objects]   # crop to the material's bounding box
            x_centres = x_centres[np.searchsorted(x_centres, min(box[0] for box in boxes), side='left'):
                                  np.searchsorted(x_centres, max(box[2] for box in boxes), side='right')]
            y_centres = y_centres[np.searchsorted(y_centres, min(box[1] for box in boxes), side='left'):
                                  np.searchsorted(y_centres, max(box[3] for box in boxes), side='right')]
            if len(x_centres) == 0 or len(y_centres) == 0:
                return False   # outside the domain: the empty-object check reports it
        tested_cells = len(x_centres) * len(y_centres) + sum(
            _rasterised_cell_count(name, shapes, x_centres, y_centres) for name in own_objects + winner_objects)
        if tested_cells > MAX_COVERAGE_TEST_CELLS:
            return None
        return _covered_by_winners((len(x_centres), len(y_centres)), own_objects, winner_objects,
                                   lambda name: rasterize_window(name, shapes, x_centres, y_centres, np))

    def _overridden_in_3d(self, mesh, x_centres, y_centres, own_entities, own_objects, winner_objects):
        """_overridden_on_mesh on a 3D tensor window: the same test on the (x, y, z) window cell centres, one
        rasterize_box per object; None above MAX_COVERAGE_TEST_CELLS."""
        if 'all' not in own_entities and not own_objects:
            return False   # no resolved domain object: reported by the selection / geometry checks
        shapes = self.vctx.shapes
        sides = mesh.npml_sides
        z_edges = mesh.z_edges[sides['z_lo']:mesh.nz - sides['z_hi'] + 1]
        centres = (x_centres.astype(np.float32), y_centres.astype(np.float32),
                   (0.5 * (z_edges[:-1] + z_edges[1:])).astype(np.float32))
        window_shape = tuple(len(axis) for axis in centres)
        object_cells = sum(int(np.prod([axis.stop - axis.start for axis in box_window(name, shapes, *centres)]))
                           for name in own_objects + winner_objects)
        if int(np.prod(window_shape)) + object_cells > MAX_COVERAGE_TEST_CELLS:
            return None
        return _covered_by_winners(window_shape, own_objects, winner_objects,
                                   lambda name: rasterize_box(name, shapes, *centres, np))

    def _domain_objects(self, entities):
        """Resolved domain-object names among expanded entities ('all', outer faces and failed objects dropped)."""
        shapes = self.vctx.shapes
        return [name for name in entities
                if name in shapes and GEOMETRY_KINDS[shapes[name].kind].entity_kind == 'domain']

    def _preview_coverage(self, entities, shape, extent):
        """Bool raster (material_preview grid) of the cells the expanded entities cover."""
        x_centres, y_centres = preview_pixel_centers(extent, shape)
        object_mask = domain_object_rasterizer(self.vctx.shapes, x_centres, y_centres, np)
        return paint_material_index([entities], object_mask, shape, np) > 0

    def _selects_no_cell(self, name) -> bool:
        """True when domain object name lies outside the window or between its cell centres (_check_object_cells)."""
        return (self._coverage_mesh() is not None and self._outside_window(name)
                or self.empty_object_messages.get((self.vctx.mesh_name, name)) is not None)

    # ---- objects that select no mesh cell ----
    def _coverage_mesh(self):
        """The tensor estimate of vctx.mesh (the default mesh, or the current physics' inside on_mesh) the coverage
        checks rasterise on; None without one (failed estimate, a triangle mesh)."""
        mesh = self.vctx.mesh
        return mesh if mesh is not None and mesh.kind == TENSOR_MESH else None

    def _check_object_cells(self, path, entities, outside_quiet=False):
        """Warn at path for each selected domain object that contains no window cell centre of the mesh estimate
        (outside_quiet: not for an object wholly outside a Cartesian window)."""
        if self._coverage_mesh() is None:
            return
        for name in entities:
            shape = self.vctx.shapes.get(name)
            if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
                continue   # 'all', outer faces, failed objects: reported elsewhere or always non-empty
            if outside_quiet and self._outside_window(name):
                continue
            key = (self.vctx.mesh_name, name)
            if key not in self.empty_object_messages:
                message, _ = self._call(path, 'the empty-object check', self._empty_object_message, name)
                self.empty_object_messages[key] = message
            if self.empty_object_messages[key] is not None:
                self.warning(path, self.empty_object_messages[key])

    def _outside_window(self, name) -> bool:
        """True when domain object name lies wholly outside the Cartesian window of the mesh estimate (its bounding box
        misses it; polar / spherical windows: False)."""
        mesh = self.vctx.mesh
        if mesh.domain_map is not None:
            return False
        size_x, size_y = float(mesh.window_edges('x')[-1]), float(mesh.window_edges('y')[-1])
        x0, y0, x1, y1 = bounding_box(name, self.vctx.shapes)
        return x1 < 0.0 or y1 < 0.0 or x0 > size_x or y0 > size_y

    def _empty_object_message(self, name):
        """Warning text when domain object name lies outside the domain or contains no window cell centre (float64
        centres of the mesh estimate), else None; None also above MAX_COVERAGE_TEST_CELLS rasterised cells."""
        if self.vctx.mesh.domain_map is not None:
            return self._empty_mapped_object_message(name)
        x_edges, y_edges = self.vctx.mesh.window_edges('x'), self.vctx.mesh.window_edges('y')
        size_x, size_y = float(x_edges[-1]), float(y_edges[-1])
        x0, y0, x1, y1 = bounding_box(name, self.vctx.shapes)
        if x1 < 0.0 or y1 < 0.0 or x0 > size_x or y0 > size_y:
            return (f"'{name}' lies outside the domain (x 0 to {size_x:.4g} m, y 0 to {size_y:.4g} m), so it "
                    f"selects no cells; move it inside")
        x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])
        if _rasterised_cell_count(name, self.vctx.shapes, x_centres, y_centres) > MAX_COVERAGE_TEST_CELLS:
            return None   # far too many cells to be empty in practice; not worth the CPU time
        _, mask = rasterize_window(name, self.vctx.shapes, x_centres, y_centres, np)
        if mask.any():
            return None
        column = int(np.clip(np.searchsorted(x_edges, 0.5 * (x0 + x1), side='right') - 1, 0, len(x_centres) - 1))
        row = int(np.clip(np.searchsorted(y_edges, 0.5 * (y0 + y1), side='right') - 1, 0, len(y_centres) - 1))
        cell_width = float(x_edges[column + 1] - x_edges[column])
        cell_height = float(y_edges[row + 1] - y_edges[row])
        cell_text = (f'{cell_width:.2g} m' if math.isclose(cell_width, cell_height, rel_tol=1e-6)
                     else f'{cell_width:.2g} x {cell_height:.2g} m')
        return (f"'{name}' contains no cell centre (cells there ~{cell_text}), so it selects no cells; enlarge it "
                f"or refine the mesh around it (a mesh refinement on '{name}', nonuniform / auto mode)")

    def _empty_mapped_object_message(self, name):
        """_empty_object_message on a polar / spherical estimate (drawing-plane cell centres of the whole window)."""
        mesh = self.vctx.mesh
        x_mapped, y_mapped = _mapped_window_centres(mesh)
        if x_mapped.size > MAX_COVERAGE_TEST_CELLS:
            return None
        if rasterize(name, self.vctx.shapes, x_mapped, y_mapped, np).any():
            return None
        x0, y0, x1, y1 = bounding_box(name, self.vctx.shapes)
        corners_x, corners_y = np.array([x0, x1, x0, x1, 0.5 * (x0 + x1)]), np.array([y0, y0, y1, y1, 0.5 * (y0 + y1)])
        if not mesh.domain_map.contains(corners_x, corners_y).any():
            return (f"'{name}' lies outside the {mesh.domain_map.kind} domain (r {mesh.domain_map.radius_min:.4g} to "
                    f'{mesh.domain_map.radius_max:.4g} m), so it selects no cells; move it inside')
        return (f"'{name}' contains no cell centre (cells ~{mesh.dx_min:.2g} to {mesh.dx_max:.2g} m), so it selects "
                'no cells; enlarge it or refine the mesh (smaller dx, or a mesh axis x band)')

    # ---- physics and features ----
    def _physics_mesh(self, physics, physics_type=None):
        """Mesh name of the physics (the one its checks see), or None: an unknown mesh name (reported at the physics)
        or, with physics_type, a mesh kind the type does not run on (so no estimate)."""
        mesh_spec = self.spec.find_mesh(physics)
        if mesh_spec is None:
            return None
        if physics_type is not None and mesh_spec.kind not in physics_type.grids:
            return None
        return mesh_spec.name

    def check_physics(self):
        boundary_providers = {}   # mesh name -> [(physics name, boundary config)] of the physics defining one
        for physics in self.spec.physics:
            path = ('physics', physics.name)
            physics_type = self._known_type(path, self.registry.physics_type, physics.type)
            if physics_type is None:
                continue
            model_dimensions = self.spec.dimensions
            if model_dimensions not in physics_type.dimensions:
                self.mesh_inputs_ok = False
                remedy = {3: 'clear the domain size_z (2D model)', 1: 'set the domain size_y (2D model)'}.get(
                    model_dimensions, 'set the domain size_z (3D model)' if 3 in physics_type.dimensions
                    else 'clear the domain size_y (1D model)')
                self.error(path, f"physics type '{physics_type.name}' runs only in "
                                 f"{' / '.join(f'{n}D' for n in physics_type.dimensions)} models, this model is "
                                 f'{model_dimensions}D; {remedy} or use a {model_dimensions}D type')
                continue
            self._check_every(path, physics.every, allow_none=False)
            mesh_name = self._check_physics_mesh(path, physics, physics_type)
            values = None
            if self._check_values(path, physics_type.settings, physics.settings, 'setting', self.state_names):
                values = self.vctx.values(physics_type.settings, physics.settings)
            self.physics_entries.append((physics, physics_type, values))
            if values is None:
                self.mesh_inputs_ok = False
                continue
            self._check_coordinate_grid(path, physics_type, values)
            if physics_type.scalar_outputs is not None:
                self._check_scalar_outputs(path, physics, physics_type, values)
            boundary_problem = None
            if physics_type.domain_requirements is not None:
                boundary_config, boundary_problem = self._boundary_config_status(path, physics_type, values)
                if boundary_config is not None:
                    boundary_providers.setdefault(mesh_name, []).append((physics.name, boundary_config))
            first_new_issue = len(self.issues)
            if physics_type.validate is not None:
                with self.vctx.on_mesh(self._physics_mesh(physics, physics_type)):
                    self._delegate_issues(path, f"physics type '{physics_type.name}' validate",
                                          physics_type.validate, self.vctx, physics, values)
            if physics_type.unset_values:
                self._delegate_issues(path, 'the check for unset material values', unset_value_issues, self.vctx,
                                      physics, physics_type, values, self.painted_materials, self.reported_gaps)
            if boundary_problem is not None:
                self.mesh_inputs_ok = False   # the mesh estimate fails on the same problem: report it here only
                if not any(issue.level == 'error' and issue.path == path
                           for issue in self.issues[first_new_issue:]):   # the type's validate did not explain it
                    self.error(path, f'invalid boundary configuration: {boundary_problem}')
        for providers in boundary_providers.values():   # per mesh: its physics merge into one boundary config
            first_name, first_config = providers[0]
            for name, boundary_config in providers[1:]:
                path = ('physics', name)
                difference_text, ok = self._call(path, 'the boundary configuration comparison',
                                                 boundary_config_difference_text, first_config, boundary_config)
                if not ok:
                    self.mesh_inputs_ok = False   # the mesh estimate hits the same exception
                elif difference_text:
                    self.mesh_inputs_ok = False
                    self.error(path, f"its boundary configuration differs from that of '{first_name}' in "
                                     f"{difference_text}; physics sharing a mesh must use equal boundaries "
                                     f"and PML settings (bc_* and pml_* settings)")

    def _check_physics_mesh(self, path, physics, physics_type):
        """PhysicsSpec.mesh names a mesh (error otherwise) of a kind the type runs on (PhysicsType.grids); returns the
        mesh name (None for an unknown one)."""
        if not isinstance(physics.mesh, str):
            self.error(path, f'mesh must be a mesh name (text), got {short_repr(physics.mesh)}')
            return None
        try:
            mesh_spec = self.spec.mesh_of(physics)
        except KeyError:
            self.error(path, f"mesh {physics.mesh!r} does not exist; meshes: "
                             f"{_name_list(mesh_spec.name for mesh_spec in self.spec.meshes)} ('' = the first)")
            return None
        if mesh_spec.kind in MESH_KINDS and mesh_spec.kind not in physics_type.grids:
            self.error(path, f"{physics_type.label} does not run on a {mesh_spec.kind} mesh (mesh "
                             f"'{mesh_spec.name}'); it runs on {' or '.join(physics_type.grids)} meshes: assign it "
                             'another mesh (physics mesh) or change the mesh kind')
        return mesh_spec.name

    def _check_coordinate_grid(self, path, physics_type, values):
        """A polar / spherical domain needs a type whose coordinate_grids hold 'polar', set axisymmetric exactly on a
        spherical one (the space fixes the drawing's map)."""
        window_map = self.vctx.domain_map
        if window_map is None or not window_map.mapped:
            return
        kind = window_map.kind
        if window_map.kind == 'cartesian':   # a 1D slab: Cartesian cells, planar
            if is_axisymmetric(values):
                self.error(path, "a 1D slab (coordinates cartesian) needs geometry 'planar' in every physics; a 1D "
                                 'cylinder is coordinates polar')
            return
        if 'polar' not in physics_type.coordinate_grids:
            polar_types = ('heat (a 3D cylindrical (r, phi, z) sector)' if self.spec.is_3d
                           else 'heat, electric_currents, electrostatics; polar only: em_fdfd_ez, em_fdfd_hz')
            self.error(path, f"physics type '{physics_type.name}' solves on Cartesian grids only; this domain has "
                             f"coordinates '{kind}': set the domain coordinates to cartesian or use a type that "
                             f'supports polar grids ({polar_types})')
        elif is_axisymmetric(values) != window_map.axisymmetric:
            wanted = "'axisymmetric' (spherical (r, theta))" if window_map.axisymmetric else "'planar' (polar (r, phi))"
            self.error(path, f"a domain with coordinates '{kind}' needs geometry {wanted} in every physics: the "
                             'coordinates fix how the drawing extends into 3D')

    def _boundary_config_status(self, path, physics_type, values):
        """(boundary_config of the domain_requirements or None, ValueError message of an invalid one or None)."""
        try:
            requirements = physics_type.domain_requirements(values)
        except ValueError as exc:
            return None, str(exc)
        except Exception as exc:
            self.mesh_inputs_ok = False   # the mesh estimate hits the same exception
            self.error(path, internal_error_text(f"physics type '{physics_type.name}' domain_requirements", exc))
            return None, None
        return getattr(requirements, 'boundary_config', None), None

    def _check_scalar_outputs(self, path, physics, physics_type, values):
        """Scalar output names (E5): identifiers, unique, not a field of the same type, no parameter named
        '<physics>_<scalar>'; valid ones join self.scalar_names."""
        owner = f"physics type '{physics_type.name}' scalar_outputs"
        scalars, ok = self._call(path, owner, lambda: list(physics_scalar_outputs(physics_type, values, physics,
                                                                                  self.spec.dimensions)))
        if not ok:
            return
        field_names = {info.name for info in physics_type.state_fields + physics_type.output_fields}
        parameter_names = {parameter.name for parameter in self.spec.parameters}
        seen = set()
        for scalar in scalars:
            if not is_identifier(scalar) or scalar in seen or scalar in field_names:
                problem = ('not an identifier' if not is_identifier(scalar) else
                           'listed twice' if scalar in seen else 'also a field of this physics type')
                self.error(path, f'internal error in {owner}: scalar {short_repr(scalar)} is {problem}')
                continue
            seen.add(scalar)
            qualified = f'{physics.name}_{scalar}'
            if qualified in parameter_names:
                self.error(('parameters',), f"parameter '{qualified}' has the name of a scalar output of physics "
                                            f"'{physics.name}'; rename it")
            self.scalar_names.add(qualified)

    def check_features(self):
        for physics, physics_type, _ in self.physics_entries:
            field_names = {info.name for info in physics_type.output_fields}
            mesh_name = self._physics_mesh(physics, physics_type)
            for feature in physics.features:
                if not feature.enabled:
                    continue
                path = ('feature', physics.name, feature.name)
                feature_type = self._known_type(path, physics_type.feature_type, feature.type)
                if feature_type is None:
                    continue
                if feature_type.result_kind is not None and feature.name in field_names:
                    self.error(path, f"a result feature named like the output field '{physics.name}."
                                     f"{feature.name}' (one key for figures/{physics.name}.{feature.name}.png and "
                                     f"Results.figure); rename the feature")
                errors_before = self.n_errors
                kind = self.spec.mesh_by_name(mesh_name).kind if mesh_name is not None else None
                if kind is not None and kind not in feature_type.grids:
                    self.error(path, f"{feature_type.label} does not work on a {kind} mesh (mesh '{mesh_name}' of "
                                     f"'{physics.name}'); it works on {' or '.join(feature_type.grids)} meshes")
                with self.vctx.on_mesh(mesh_name if kind is None or kind in feature_type.grids else None):
                    self._check_values(path, feature_type.params, feature.params, 'parameter', self.state_names)
                    self._check_feature_selection(path, feature_type, feature.selection)
                    self._check_physics_refs(path, physics, feature_type, feature.params)
                    if (feature_type.requires_uniform_mesh and self.vctx.mesh is not None
                            and not self.vctx.mesh_uniform):
                        self.error(path, f"{feature_type.label} needs a uniform mesh; set the mode of mesh "
                                         f"'{mesh_name}' to uniform")
                    if self.n_errors == errors_before and feature_type.validate is not None:
                        values = self.vctx.values(feature_type.params, feature.params)
                        if values is not None:
                            self._delegate_issues(path, f"feature type '{feature_type.name}' validate",
                                                  feature_type.validate, self.vctx, physics, feature, values)
                    if not feature_type.result_applies(self.spec.study, physics.name):
                        effect = (feature_type.effect_text(self.spec.study.type)
                                  if self.spec.study.solves(physics.name) else '')
                        self.info(path, (f'{effect} Its own result' if effect else f"the result of '{feature.name}'")
                                  + f' is filled only by study types {feature_type.studies_text()} solving '
                                    f'{physics.name}: not applicable in this {self.spec.study.type} study')

    def _check_physics_refs(self, path, physics, feature_type, raw_values):
        """S7.2: a feature Param naming another physics (ref_kind 'physics') reads it on its own grid, so both physics
        must share one mesh."""
        if not isinstance(raw_values, dict):
            return
        own_mesh = self._physics_mesh(physics)
        located = dict(feature_type.located_refs)
        for param in feature_type.params:
            if param.ref_kind != 'physics' or param.name not in raw_values:
                continue
            value = raw_values[param.name]
            for other_name in value if isinstance(value, (list, tuple)) else (value,):
                if not isinstance(other_name, str):   # a malformed value: reported by _check_values
                    continue
                other = self.physics_by_name.get(other_name)
                if other is not None and other.type in located.get(param.name, ()):
                    continue   # read by point location (FeatureType.located_refs): any mesh
                other_mesh = self._physics_mesh(other) if other is not None else None
                if own_mesh is not None and other_mesh is not None and other_mesh != own_mesh:
                    self.error(path, f"{param.name} '{other_name}' runs on mesh '{other_mesh}', '{physics.name}' on "
                                     f"'{own_mesh}': a feature reading another physics needs both on one mesh "
                                     f"(set the mesh of '{other_name}' to '{own_mesh}' or the reverse)")

    def _check_feature_selection(self, path, feature_type, selection):
        kind = feature_type.selection_kind
        if kind is None:
            if selection:
                self.warning(path, f'{feature_type.label} takes no selection; the selection is ignored')
            return
        _, expanded = self._check_selection(path, selection, kind, feature_type.object_kinds,
                                            feature_type.allow_outer_faces, feature_type.allow_interior,
                                            feature_type.surface_kinds, point_advice=feature_type.point_advice)
        if expanded is None:
            return
        count = len(expanded)
        wanted = (' or '.join(feature_type.object_kinds) + ' object') if feature_type.object_kinds \
            else _ENTITY_KIND_TEXT[kind]
        if count == 0 and feature_type.min_entities > 0:
            valid = self._valid_entities_text(kind, feature_type.object_kinds, feature_type.allow_outer_faces,
                                              feature_type.allow_interior, feature_type.surface_kinds)
            self.error(path, f'selection is empty; select {wanted} ({valid})')
        elif count < feature_type.min_entities:
            self.error(path, f'selection needs at least {feature_type.min_entities} entities, has {count}')
        if feature_type.max_entities is not None and count > feature_type.max_entities:
            self.error(path, f'selection allows at most {feature_type.max_entities} '
                             f"entit{'y' if feature_type.max_entities == 1 else 'ies'} ({wanted}), has {count}")

    # ---- couplings ----
    def check_couplings(self):
        slot_writers = {}   # (target, slot) -> [(coupling spec, contribution)] of the couplings that pass their checks
        for coupling in self.spec.couplings:
            if not coupling.enabled:
                continue
            path = ('coupling', coupling.name)
            coupling_type = self._known_type(path, self.registry.coupling_type, coupling.type)
            if coupling_type is None:
                continue
            errors_before = self.n_errors
            for role, physics_name in (('source', coupling.source), ('target', coupling.target)):
                physics = self.physics_by_name.get(physics_name)
                if physics is None:
                    problem = (f'no {role} physics chosen' if physics_name is None
                               else f"{role} physics '{physics_name}' does not exist")
                    self.error(path, f'{problem}; {self._physics_choices(role, coupling_type)}')
                    continue
                if not coupling_type_accepts(coupling_type, role, physics.type):
                    self.error(path, f"the {role} must be a {coupling_role_text(coupling_type, role)} physics; "
                                     f"'{physics_name}' is '{physics.type}'; "
                                     f"{self._physics_choices(role, coupling_type)}")
            if coupling.target in self.physics_by_name:   # reported by its target's scalars()
                self.scalar_names.update(f'{coupling.target}_{scalar}'   # (schema.scalar_output_names)
                                         for scalar in coupling_type.target_scalar_outputs)
            self._check_every(path, coupling.every, allow_none=True)
            self._check_values(path, coupling_type.params, coupling.params, 'parameter', _COUPLING_EXPRESSION_NAMES)
            if self.n_errors == errors_before:
                self._check_coupling_meshes(path, coupling, coupling_type)
            if self.n_errors == errors_before and coupling_type.validate is not None:
                values = self.vctx.values(coupling_type.params, coupling.params)
                if values is not None:
                    source = self.physics_by_name[coupling.source]
                    with self.vctx.on_mesh(self._physics_mesh(source, self._registered_type(source))):
                        self._delegate_issues(path, f"coupling type '{coupling_type.name}' validate",
                                              coupling_type.validate, self.vctx, coupling, values)
            if self.n_errors == errors_before:
                written, ok = self._call(path, f"coupling type '{coupling_type.name}' writes", coupling_writes,
                                         self.vctx, coupling)
                for slot, contribution in (written or {}).items() if ok else ():
                    slot_writers.setdefault((coupling.target, slot), []).append((coupling, contribution))
        self._check_slot_writers(slot_writers)

    def _registered_type(self, physics):
        """PhysicsType of a physics spec, None for an unknown type (reported at the physics)."""
        try:
            return self.registry.physics_type(physics.type)
        except KeyError:
            return None

    def _check_coupling_meshes(self, path, coupling, coupling_type):
        """S7.2: source and target on different meshes need a CouplingType.mesh_transfer (error naming both physics and
        the fix); with one, an info names the transfer the build makes."""
        source_mesh = self._physics_mesh(self.physics_by_name[coupling.source])
        target_mesh = self._physics_mesh(self.physics_by_name[coupling.target])
        if source_mesh is None or target_mesh is None or source_mesh == target_mesh:
            return
        if coupling_type.mesh_transfer is None:
            self.error(path, f"source '{coupling.source}' runs on mesh '{source_mesh}', target '{coupling.target}' on "
                             f"'{target_mesh}': a {coupling_type.label} coupling works within one mesh only; put both "
                             'physics on one mesh (physics mesh)')
            return
        kinds = {name: self.spec.mesh_by_name(name).kind for name in (source_mesh, target_mesh)}
        tetrahedra = [name for name, kind in kinds.items() if kind == TETRAHEDRON_MESH]
        if tetrahedra:   # model.mesh_transfer.TetrahedronTransfer: opt-in per coupling type
            if not coupling_type.tetrahedron_transfer:
                self.error(path, f"mesh '{tetrahedra[0]}' is a tetrahedron mesh: a {coupling_type.label} coupling "
                                 'transfers between tensor and triangle meshes only; put both physics on one mesh '
                                 '(physics mesh)')
                return
            others = [name for name, kind in kinds.items() if kind == TRIANGLE_MESH]
            if others or self.spec.domain.coordinates != 'cartesian':
                where = f"mesh '{others[0]}' is a triangle mesh" if others else 'the domain is not Cartesian'
                self.error(path, f"mesh '{tetrahedra[0]}' is a tetrahedron mesh and {where}: transfers with "
                                 'tetrahedra join a 3D Cartesian tensor grid or another tetrahedron mesh only; put '
                                 'both physics on one mesh (physics mesh)')
                return
        how = ('the source field is interpolated onto the target mesh' if coupling_type.mesh_transfer == 'field'
               else 'its result moves conservatively (totals kept)' if coupling_type.value_kind == 'conservative'
               else 'its result is interpolated onto the target mesh')
        self.info(path, f"transfers from mesh '{source_mesh}' to mesh '{target_mesh}': {how}")

    def _check_slot_writers(self, slot_writers):
        """Writer rule (E13): a slot takes one overwriting coupling, or any number of contributors of one kind ('sum' /
        'index') sharing one every; errors at each coupling involved."""
        for (target, slot), writers in slot_writers.items():
            if len(writers) < 2:
                continue
            names = _name_list(coupling.name for coupling, _ in writers)
            where = f"slot '{slot}' of '{target}' (written by {names})"
            kinds = {contribution for _, contribution in writers}
            if '' in kinds:
                message = (f'{where}: an overwriting coupling replaces the slot at every transfer, so it cannot share '
                           'it; keep one coupling per slot, or only couplings that add up (e.g. em_heat_joule with '
                           'currents_heat_joule, heat_em_thermo_optic with another index coupling)')
            elif len(kinds) > 1:
                message = f"{where}: contributions of different kinds ({', '.join(sorted(kinds))}) cannot be combined"
            else:
                everies = {coupling.name: effective_coupling_every(coupling, self.physics_by_name[coupling.source],
                                                                   self.physics_by_name[target])
                           for coupling, _ in writers}
                if len(set(everies.values())) <= 1:
                    continue
                message = (f"{where}: contributors to one slot share one every, got "
                           f"{', '.join(f'{name} {every}' for name, every in everies.items())} (leave every blank on "
                           'all or set the same value)')
            for coupling, _ in writers:
                self.error(('coupling', coupling.name), message)
        self._note_unchanged_waves(slot_writers)

    def _note_unchanged_waves(self, slot_writers):
        """Info where an index coupling reaches one wave physics of a mesh and not its neighbour: the neighbour keeps
        the permittivity of its materials (own_permittivity.own_permittivity_arrays)."""
        from ..coupling.index_terms import index_slots
        from .own_permittivity import wave_neighbours
        changed = {}   # target -> names of the couplings that change its permittivity
        for (target, slot), writers in slot_writers.items():
            if slot in index_slots(self._registered_type(self.physics_by_name[target])):
                changed.setdefault(target, {}).update((coupling.name, None) for coupling, _ in writers)
        for target, names in changed.items():
            unchanged = [name for name in wave_neighbours(self.vctx, self.physics_by_name[target])
                         if name not in changed]
            if unchanged:
                self.info(('coupling', next(iter(names))),
                          f"the index change reaches '{target}' only; the other wave physics on its mesh keep the "
                          f'permittivity of their materials: {_name_list(unchanged)} (give them such a coupling too '
                          'where they should see the change)')

    def _physics_choices(self, role, coupling_type):
        """'valid <role> physics [of type ...]: names' over the model's physics the coupling type accepts in role."""
        names = _name_list(physics.name for physics in self.spec.physics
                           if coupling_type_accepts(coupling_type, role, physics.type))
        any_type = getattr(coupling_type, f'{role}_type') is None
        type_text = '' if any_type else f' of type {coupling_role_text(coupling_type, role)}'
        return f'valid {role} physics{type_text}: {names}'

    # ---- meshes ----
    def check_meshes(self, domain_ok):
        """ModelSpec.meshes (S7.2): names, each mesh's settings, refinements, axes and kind rules, its estimate
        (failure, notes, auto rule) at ('mesh', name), unused meshes (warning) and the one-mesh rules."""
        spec = self.spec
        if not spec.meshes:
            self.error(('meshes',), 'the model has no mesh: add one (meshes)')
            return
        self._check_unique_names(spec.meshes, ('mesh',), 'mesh')
        used = {mesh_spec.name for mesh_spec in spec.used_meshes()}
        checked = set()
        for mesh_spec in spec.meshes:
            if isinstance(mesh_spec.name, str) and mesh_spec.name not in checked:   # a repeated name: reported above
                checked.add(mesh_spec.name)
                self._check_mesh(('mesh', mesh_spec.name), mesh_spec, domain_ok, mesh_spec.name in used)
        self._check_one_mesh_rules(used)

    def _check_mesh(self, path, mesh_spec, domain_ok, used):
        errors_before = self.n_errors
        raw_values = {param.name: getattr(mesh_spec, param.name) for param in MESH_PARAMS}
        self._check_values(path, MESH_PARAMS, raw_values, 'mesh setting', frozenset(), check_refs=False)
        if mesh_spec.dx is None and mesh_spec.mode != 'auto':
            self.error(path, f"the cell size (dx) is required in mode {mesh_spec.mode} (empty only in auto mode, where "
                             'the automatic rule alone then sizes the cells)')
        triangles = mesh_spec.kind == TRIANGLE_MESH
        element_kind = mesh_spec.kind if mesh_spec.kind in FREE_MESH_KINDS else None
        # builtin tetrahedra are graded by the tensor planner (meshing.graded_window_edges): tensor refinement rules
        # (swept prism layers too, along z: meshing.swept_meshing refuses dx_x / dx_y unlike dx)
        sized_kind = None if mesh_spec.kind == TETRAHEDRON_MESH and (mesh_spec.mesher == 'builtin'
                                                                 or mesh_spec.sweep_axis == 'z') else element_kind
        if mesh_spec.refinements:
            typed = any(not refinement.automatic for refinement in mesh_spec.refinements)
            if mesh_spec.mode == 'uniform' and not (typed and mesh_spec.film_only is True):
                (self.warning if typed else self.info)(
                    path, "refinements are ignored in uniform mode: choose mode 'nonuniform', or remove them")
            else:   # meshing applies explicit refinements in nonuniform and auto mode, and on film_only meshes
                for index, refinement in enumerate(mesh_spec.refinements):
                    self._check_refinement(path, index, refinement, sized_kind)
        if mesh_spec.axes and mesh_spec.mode == 'uniform' and sized_kind is None:   # meshing checks axis entries
            self.info(path, 'mesh axes options are ignored in uniform mode (used in nonuniform and auto modes)')
        if mesh_spec.size_points:
            if element_kind is None:
                self.error(path, 'size_points apply to triangle ([x, y, h]) and tetrahedron ([x, y, z, h]) meshes '
                                 f'only (adaptive refinement writes them on triangles); remove them for kind '
                                 f'{mesh_spec.kind}')
            else:
                try:
                    size_point_values(mesh_spec.size_points, self.vctx.parameters,
                                      3 if mesh_spec.kind == TETRAHEDRON_MESH else 2)
                except ValueError as exc:
                    failed = self._failed_parameter_message(mesh_spec.size_points)
                    self.error(path, f'size_points: {failed}' if failed else str(exc))
        mirrors = [f'mirror_{axis}' for axis in ('x', 'y') if getattr(mesh_spec, f'mirror_{axis}') is True]
        if mirrors and not triangles:
            self.error(path, f"{' / '.join(mirrors)} apply to triangle meshes only; set them false for kind "
                             f'{mesh_spec.kind}')
        if mesh_spec.sweep_axis not in ('none', None) and mesh_spec.kind != TETRAHEDRON_MESH:
            self.error(path, f"sweep_axis applies to tetrahedron meshes only; set it to 'none' for kind "
                             f'{mesh_spec.kind}')
        if not (mesh_spec.kind == TETRAHEDRON_MESH and mesh_spec.sweep_axis == 'z') and self._scalar(
                mesh_spec.polar_segments)[0]:
            self.warning(path, "polar_segments act only on kind 'tetrahedra' with sweep_axis 'z' and are ignored "
                               'here; set them to 0 (or set sweep_axis z for the polar footprint)')
        if mesh_spec.geometry_order not in (1, None) and not (mesh_spec.kind == TETRAHEDRON_MESH
                                                              and (mesh_spec.mesher == 'gmsh'
                                                                   or mesh_spec.sweep_axis == 'z')):
            self.error(path, "geometry_order 2 (curved elements) needs kind 'tetrahedra' with mesher 'gmsh' or "
                             "sweep_axis 'z'; set it to 1")
        elif mesh_spec.geometry_order not in (1, None):
            affine = [physics.name for physics in self.spec.physics_on(mesh_spec.name)
                      if physics.type not in _CURVED_GEOMETRY_TYPES
                      or (physics.type == _CURVED_SOLID_TYPE and physics.settings.get('discretization') == 'linear')]
            if affine:
                self.warning(path, f"geometry_order 2: only {' / '.join(_CURVED_GEOMETRY_TYPES)} (a solid: quadratic "
                                   f"discretization) use the curved elements; "
                                   f"{', '.join(map(repr, affine))} on this mesh run on the straight "
                                   'elements (the node polyhedron) and pay for the curved mesh for nothing')
        if mesh_spec.face_sizes:
            if mesh_spec.kind != TETRAHEDRON_MESH:
                self.error(path, f'face_sizes apply to tetrahedron meshes only; remove them for kind {mesh_spec.kind} '
                                 '(use refinements)')
            else:
                for index, face_size in enumerate(mesh_spec.face_sizes):
                    self._check_face_size(path, index, face_size)
        if mesh_spec.boundary_layers:
            swept = mesh_spec.kind == TETRAHEDRON_MESH and mesh_spec.sweep_axis == 'z'
            if not (triangles or swept):
                self.error(path, f"boundary_layers apply to triangle meshes and tetrahedra with sweep_axis 'z' only; "
                                 f'remove them for kind {mesh_spec.kind}')
            elif mesh_spec.mesher != 'builtin':
                self.error(path, "boundary_layers need mesher 'builtin'")
            for index, layer in enumerate(mesh_spec.boundary_layers):
                self._check_boundary_layer(path, index, layer)
        if triangles:
            self._check_triangle_mesh(path, mesh_spec)
        elif mesh_spec.kind == TETRAHEDRON_MESH:
            self._check_tetrahedron_mesh(path, mesh_spec)
        if not used:
            self.warning(path, 'no physics uses this mesh, so it is not built: assign it to a physics (physics mesh) '
                               'or delete it')
            return
        # the estimate also fails on bad domain size / physics settings, which are reported at their own nodes
        mesh_error = self.vctx.mesh_errors.get(mesh_spec.name)
        if mesh_error is not None and domain_ok and self.mesh_inputs_ok and self.n_errors == errors_before:
            self.error(path, f'mesh estimate failed: {mesh_error}')
        mesh = self.vctx.meshes.get(mesh_spec.name)
        if mesh is None:
            return
        mesh_problem = mesh_memory_problem(mesh, self.host_budget)
        if mesh_problem:   # no mesh, no real counts: the one size refusal that stands on the estimated counts
            self.append(Issue(memory_check_level(self.spec), tuple(path), mesh_problem,
                              memory=host_shortage(element_mesh_bytes(mesh), self.host_budget)))
        if mesh.note:   # meshing: why the grid differs from the requested mode
            self.info(path, mesh.note)
        self._check_element_floor(path, mesh_spec, mesh)
        if (mesh.kind == TETRAHEDRON_MESH and mesh.sizing.mesher == 'builtin' and not mesh.sizing.sweep_axis
                and mesh.sizing.edge_sizes):
            self.warning(path, f"mesher 'builtin' ignores the edge sizes the physics ask for along "
                               f"{', '.join(repr(name) for name in sorted(mesh.sizing.edge_sizes))} (e.g. electrode "
                               "edges): refine those objects (per-axis sizes) or use mesher 'gmsh'")
        if mesh.kind == TETRAHEDRON_MESH and mesh.sizing.axis_edges:
            self._check_loose_faces(path, mesh_spec, mesh.sizing)
        for axis in mesh.custom_axes:   # custom edges / segments are not graded by max_ratio
            axis_spec = next(entry for entry in mesh_spec.axes if entry.axis == axis)
            raw_limit = next(value for value in (axis_spec.max_ratio, mesh_spec.max_ratio,
                                                 MESH_KIND_DEFAULTS[TENSOR_MESH]['max_ratio']) if value is not None)
            limit, _ = self._scalar(raw_limit)
            ratio = largest_adjacent_ratio(mesh, axis)
            if limit is not None and ratio > limit * (1.0 + 1e-6):
                self.warning(path, f'custom {axis} cells: neighbouring cells differ by up to {ratio:.3g}x, above the '
                                   f'maximum growth ratio {limit:g} (wave physics reflect at such jumps)')
        if mesh.wavelength_source not in ('', 'mesh'):
            self.info(path, f"auto mesh resolves wavelength_min = {mesh.wavelength_min:.4g} m, the shortest "
                            f"wavelength of physics '{mesh.wavelength_source}' (set wavelength_min to override)")
        if mesh.auto_rule == 'physics':
            base_dx = mesh.auto_dx if mesh.auto_dx is not None else mesh.dx_max   # dx_max: the outer cell with outer_dx
            self.info(path, f'auto mesh without a wave physics on it: base size ~{base_dx:.4g} m (longest domain '
                            f'side / {PHYSICS_BASE_DIVISOR:g}), the objects its physics use refined to their smallest '
                            f'side / {PHYSICS_OBJECT_DIVISOR:g} (set wavelength_min for the wavelength rule)')

    def _check_loose_faces(self, path, mesh_spec, sizing):
        """Warning per mesh naming the objects whose faces the planes of builtin tetrahedra miss
        (mesh_objects.loose_faces)."""
        sizes = (*(self.vctx.domain_size or ()), self.vctx.size_z)
        if len(sizes) != 3 or any(size is None for size in sizes):
            return
        features = [feature.selection for physics in self.spec.physics_on(mesh_spec.name)
                    for feature in physics.features
                    if feature.enabled and isinstance(feature.selection, (list, tuple))]
        found = loose_faces(self.spec, self.vctx.shapes, sizing.axis_edges, (0.0, 0.0, 0.0, *map(float, sizes)),
                            features)
        if not found:
            return
        listed = []
        for name, axis, position, shift, cells, error in sorted(found, key=lambda entry: -entry[4])[:4]:
            volume = '' if error is None else f', volume {100.0 * error:+.1f} %'
            listed.append(f"'{name}' (its face {axis} = {position:.4g} m "
                          f'moves by {shift:.3g} m = {cells:.2g} cells{volume})')
        more = f' and {len(found) - 4} more objects' if len(found) > 4 else ''
        self.warning(path, f"mesher 'builtin': {', '.join(listed)}{more}: no element faces there, the run has the "
                           "object at the shifted size (faces closer than dx / 4 share a plane"
                           f"{', and the periodic_shift needs equal cells along x' if sizing.periodic_shift else ''}"
                           "). Use a refinement on the object in mode 'nonuniform', a smaller dx, or mesher 'gmsh'")

    def _check_element_floor(self, path, mesh_spec, mesh):
        """Warning when an automatic element size of an object is below h_min (a typed one lowers an unset h_min, and is
        an error below a set one: meshing._smallest_size): the triangle mesher, gmsh and the swept in-plane
        mesher floor sizes at h_min silently (builtin tetrahedra do not use h_min)."""
        if mesh.kind not in FREE_MESH_KINDS:
            return
        sizing = mesh.sizing
        if mesh.kind == TETRAHEDRON_MESH and sizing.mesher == 'builtin' and not sizing.sweep_axis:
            return
        sizes = dict(sizing.object_sizes)
        for name, size in sizing.surface_sizes.items():
            sizes[name] = min(sizes.get(name, math.inf), size)
        below = {name: size for name, size in sizes.items() if size < sizing.h_min * (1.0 - 1e-9)}
        if not below:
            return
        base = 'the auto base size' if sizing.auto_dx is not None else 'dx'
        rule = ('set' if mesh_spec.h_min is not None
                else f'unset: the maximum element size ({base}, {sizing.h_max:.4g} m) / 100')
        self.warning(path, f"element size of {', '.join(repr(name) for name in sorted(below))} "
                           f'({min(below.values()):.4g} m, automatic) is below the minimum element '
                           f'size h_min = {sizing.h_min:.4g} m ({rule}): the elements there stay at h_min and an '
                           f'object smaller than it may get no element at all; set h_min to at most '
                           f'{min(below.values()):.4g} m')

    def _check_triangle_mesh(self, path, mesh_spec):
        """Kind 'triangles': a 2D Cartesian model, no tensor-only options (axes error, outer grading warning), the
        gmsh program when chosen; subpixel smoothing / conformal boundaries do not apply (info)."""
        self._check_element_mesh_space(path, TRIANGLE_MESH, 2)
        if mesh_spec.axes:
            self.error(path, 'mesh axes options apply to tensor meshes only; remove them for triangles')
        outer = [name for name in ('outer_dx', 'outer_ratio') if getattr(mesh_spec, name) is not None]
        if outer and mesh_spec.mode != 'uniform':
            self.warning(path, f"{' / '.join(outer)} grade tensor meshes only and are ignored on triangles (the "
                               'element sizes grow by max_ratio up to dx)')
        self._check_gmsh_found(path, mesh_spec, '')
        self._model_wide_flags_info(path, TRIANGLE_MESH, 'the elements follow material boundaries and curved walls')
        sizes = self.vctx.domain_size
        if sizes is None or self.spec.dimensions != 2:
            return
        for axis in ('x', 'y'):
            if getattr(mesh_spec, f'mirror_{axis}') is not True:
                continue
            mismatch = mirror_mismatch(self.spec, self.vctx.shapes, sizes, 'xy'.index(axis))
            if mismatch is not None:
                objects, fraction = mismatch
                self.warning(path, f'mirror_{axis}: the mesh is mirror symmetric about {axis} = size_{axis} / 2, but '
                                   f"the materials drawn are not ({', '.join(repr(name) for name in objects)} differ "
                                   f'from their mirror image on {100.0 * fraction:.0f} % of the checked samples); '
                                   'the mesh conforms to them and their images, but the solution is not symmetric: '
                                   'draw the structure symmetric or switch the mirror off')

    def _check_tetrahedron_mesh(self, path, mesh_spec):
        """Kind 'tetrahedra': a 3D Cartesian model; gmsh: no tensor-only options (axes error, outer grading warning)
        and the gmsh program; builtin (tensor-graded bricks): no size_points, an info; subpixel smoothing / conformal
        boundaries do not apply (info)."""
        self._check_element_mesh_space(path, TETRAHEDRON_MESH, 3)
        swept = mesh_spec.sweep_axis == 'z'   # prism layers: meshing refuses their other rules
        builtin = mesh_spec.mesher == 'builtin' and not swept
        if swept:
            self._check_swept_mesh(path, mesh_spec)
        if mesh_spec.axes and not (builtin or swept):
            self.error(path, "mesh axes options apply to tensor meshes and builtin tetrahedra only; remove them or use "
                             "mesher 'builtin'")
        outer = [name for name in ('outer_dx', 'outer_ratio') if getattr(mesh_spec, name) is not None]
        if outer and mesh_spec.mode != 'uniform' and not (builtin or swept):
            self.warning(path, f"{' / '.join(outer)} grade tensor meshes and builtin tetrahedra only and are ignored "
                               'by gmsh (the element sizes grow by max_ratio up to dx)')
        if builtin and mesh_spec.size_points:
            self.error(path, "size_points need mesher 'gmsh' (builtin tetrahedra are graded along whole axes by "
                             'refinements, face_sizes and the per-axis options); remove them or use mesher gmsh')
        if mesh_spec.mesher == 'gmsh' and not swept and not mesh_spec.film_only:   # that refuses them (film_mesh)
            self._check_unconformed_primitives(path)
        note = (' (film_only: cylinders and spheres on one axis)' if mesh_spec.film_only else
                ' (bricks split into tetrahedra)')
        if not self._check_gmsh_found(path, mesh_spec, note) and builtin and not mesh_spec.film_only:
            self.info(path, "mesher 'builtin': rectilinear bricks split into 6 tetrahedra each (no slivers at any "
                            'aspect ratio), graded like a tensor mesh along whole axes (refinements with per-axis '
                            'sizes, face_sizes, per-axis options), flat object faces on element faces; curved objects '
                            "are tagged per element (a staircase; h_min unused); mesher 'gmsh' follows curved and "
                            'slanted walls, sheets and CAD solids')
        self._model_wide_flags_info(path, TETRAHEDRON_MESH, 'gmsh elements follow the object surfaces')

    def _check_unconformed_primitives(self, path):
        """Warning naming the domain primitives a gmsh tetrahedron mesh gets no solid of (tagged per element centroid:
        a staircase; tetrahedral_meshing._solids)."""
        from .tetrahedral_meshing import primitives_without_solids
        shapes = self.vctx.shapes
        missing = sorted({primitive for name in interface_entities(self.spec) if name in shapes
                          for primitive in primitives_without_solids(name, shapes)
                          if shapes[primitive].kind != CAD_KIND and not is_array_copy(primitive)})
        if missing:
            self.warning(path, f"mesher 'gmsh' gets no solid of {', '.join(repr(name) for name in missing)} "
                               '(self-crossing polygons; rounded rectangles whose taper closes the corner radius '
                               'before the far end): their elements are tagged per element centroid (a staircase of '
                               'element size), and no refinement of them acts; use face_sizes or a smaller cell size, '
                               'or draw a simple polygon / a smaller taper')

    def _check_element_mesh_space(self, path, kind, dimensions):
        """Error unless the model is a dimensions-D Cartesian one (kind 'triangles' 2D / 'tetrahedra' 3D), naming the
        kind that fits."""
        if self.spec.dimensions == dimensions and self.spec.domain.coordinates == 'cartesian':
            return
        fitting = {2: TRIANGLE_MESH, 3: TETRAHEDRON_MESH}.get(self.spec.dimensions, TENSOR_MESH)
        noun = 'triangle' if kind == TRIANGLE_MESH else 'tetrahedron'
        self.error(path, f'{noun} meshes need a {dimensions}D Cartesian domain (this model: {self.spec.dimensions}D, '
                         f"coordinates '{self.spec.domain.coordinates}'); use kind "
                         f"{fitting if fitting != kind else TENSOR_MESH}")

    def _check_gmsh_found(self, path, mesh_spec, builtin_note) -> bool:
        """Error (True) when mesher 'gmsh' is chosen and the gmsh program is not found or does not start (started once
        per process: gmsh_io.gmsh_start_problem); builtin_note follows the 'use mesher builtin' remedy."""
        if mesh_spec.mesher != 'gmsh':
            return False
        from ..fem.gmsh_io import GMSH_ENVIRONMENT, find_gmsh, gmsh_start_problem
        if find_gmsh() is None:
            text = (f"the gmsh program was not found (set {GMSH_ENVIRONMENT} to its path or put it on the PATH), or "
                    f"use mesher 'builtin'{builtin_note}")
        else:
            problem = gmsh_start_problem()
            if not problem:
                return False
            text = f"gmsh found but does not start: {problem}. Or use mesher 'builtin'{builtin_note}"
        self.append(Issue('error', tuple(path), f"mesher 'gmsh': {text}", missing_package='gmsh'))
        return True

    def _model_wide_flags_info(self, path, kind, reason):
        """Info that subpixel_smoothing / conformal_boundaries (when on) do not apply on an element mesh kind."""
        flags = [name for name in ('subpixel_smoothing', 'conformal_boundaries')
                 if getattr(self.spec.solver_defaults, name, False) is True]
        if flags:
            self.info(path, f"{' and '.join(flags)} do not apply on {kind}: {reason}")

    def _check_swept_mesh(self, path, mesh_spec):
        """sweep_axis 'z' (swept prism layers): the meshing rules (swept_mesh_problem) as an error, an info,
        a warning naming the primitives tagged per element (no vertical side walls)."""
        from .geometry import is_array_copy
        from .swept_meshing import footprint_shapes, polar_fold_problem, swept_mesh_problem
        problem = swept_mesh_problem(mesh_spec, self.spec.dimensions == 3)
        if problem:
            self.error(path, problem)
            return
        estimate = self.vctx.meshes.get(mesh_spec.name)
        sizing = getattr(estimate, 'sizing', None)
        if getattr(sizing, 'polar_segments', 0):   # its refusals are mesh estimate errors (swept_meshing.polar_sizing)
            centre = ', '.join(f'{value:.4g}' for value in sizing.polar_centre)
            self.info(path, f'polar_segments {sizing.polar_segments}: a structured polar grid about the z axis through '
                            f'the window centre ({centre}) m, {len(sizing.polar_radii) - 1} rings (one at every '
                            'circle, ellipse and z cylinder centred there) and a ring out to the window sides, '
                            'stacked in z layers; between circles it repeats under a turn by one angular cell (a '
                            'sliding interface at a round ring)')
            loose = [name for name in sizing.polar_unfollowed if not is_array_copy(name)]
            if loose:
                self.warning(path, f"polar_segments: {', '.join(repr(name) for name in loose)} are not circles, "
                                   'ellipses or z cylinders centred on the polar axis (inside 0.99 x the inscribed '
                                   'radius) nor boxes filling the window, so they are tagged per element (a staircase '
                                   'of the polar cells). polar_segments 0 follows every shape with vertical walls')
            if sizing.geometry_order == 2:
                overridden = model_check_level(self.spec) != ERROR
                problem = polar_fold_problem(self.vctx.shapes, sizing, reported_elsewhere() if overridden else STRICT)
                if problem:
                    self.error(path, problem)
            return
        self.info(path, f"sweep_axis 'z': {mesh_spec.mesher} triangles in the x-y plane stacked in z layers, each "
                        'prism split into 3 tetrahedra; layers from the z grading (refinement dx_z / dx, z axis '
                        'options, z face sizes), object top / bottom faces are layer planes')
        unswept = [name for name in footprint_shapes(self.vctx.shapes).unswept if not is_array_copy(name)]
        if unswept:
            self.warning(path, f"sweep_axis 'z': {', '.join(repr(name) for name in unswept)} have no vertical side "
                               'walls (spheres, tapers, x / y extruded shapes other than rectangles) and are tagged '
                               "per element (a staircase); use sweep_axis 'none' with mesher gmsh to follow them")

    def _check_one_mesh_rules(self, used):
        """S7.2 1.2: physics that must share one mesh (every family 'em' physics, every physics of a study in
        _ONE_MESH_STUDIES; couplings and feature refs: check_couplings / check_features)."""
        if len(used) < 2:
            return
        meshes = {}   # physics name -> mesh name (known meshes only)
        for physics in self.spec.physics:
            name = self._physics_mesh(physics)
            if name is not None:
                meshes[physics.name] = name
        em_physics = [physics.name for physics, physics_type, _ in self.physics_entries
                      if physics_type.family == 'em' and physics.name in meshes]
        for name in em_physics[1:]:
            first = em_physics[0]
            if meshes[name] != meshes[first]:
                self.error(('physics', name), f"EM physics share one mesh (common boundaries, PML and absorbed-power "
                                              f"windows): '{name}' runs on mesh '{meshes[name]}', '{first}' on "
                                              f"'{meshes[first]}'; set the mesh of '{name}' to '{meshes[first]}'")
        if self.spec.study.type in _ONE_MESH_STUDIES:
            located = self._located_physics()
            combined = {mesh for name, mesh in meshes.items() if name not in located}
            if len(combined) > 1:
                self.error(('study',), f"the {self.spec.study.type} study combines its physics on one grid: put every "
                                       f"physics on one mesh (now: {', '.join(sorted(combined))})")

    def _located_physics(self) -> set:
        """Names of the physics that an enabled feature reads only through a FeatureType.located_refs param (point
        location: its mesh is free in the one-mesh studies); a physics also named by any other feature ref is left
        out."""
        located, other = set(), set()
        for physics, physics_type, _ in self.physics_entries:
            for feature in physics.features:
                if not feature.enabled or not isinstance(feature.params, dict):
                    continue
                try:
                    feature_type = physics_type.feature_type(feature.type)
                except KeyError:   # reported by the feature checks
                    continue
                types = dict(feature_type.located_refs)
                for param in feature_type.params:
                    value = feature.params.get(param.name)
                    if param.ref_kind != 'physics' or value is None:
                        continue
                    for name in value if isinstance(value, (list, tuple)) else (value,):
                        target = self.physics_by_name.get(name) if isinstance(name, str) else None
                        if target is None:
                            continue
                        (located if target.type in types.get(param.name, ()) else other).add(name)
        return located - other

    def check_estimated(self):
        """A memory estimate that failed on a value no check found wrong is a fault of the estimator, not of the model:
        said as a warning, else the model ran without its memory check and its run-time estimate went missing."""
        failed = self.estimates.memory_error
        if failed is not None and not failed.internal and not self.n_errors:
            self.warning(('meshes',), f'the memory and the run time are not estimated, so nothing checks whether the '
                                      f'model fits: {failed}')

    def check_memory(self):
        """The memory estimate of every used mesh (estimates.memory, fitted) against memory_budget and host_budget
        (above: an issue at memory_check_level, error by default; warning above MEMORY_WARN_FRACTION; no GPU budget: no
        GPU check; no host budget: LARGE_HOST_BYTES warning), at the ('mesh', name) of memory_verdict (the largest
        part); on the cpu backend the device estimate counts against host_budget too. While element meshes await
        their build an error is an awaits_mesh warning: build and api.check mesh first and refuse on the built counts.
        Roles the fit guard resolved without their study default get an info line at their physics. An estimate or
        fit that crashed is an error at ('meshes',); a model error in them is reported at its own node, else by
        check_estimated."""
        for physics_name in dict.fromkeys(physics for physics, _ in sorted(self.vctx.plain_roles)):
            self.info(('physics', physics_name), plain_roles_text(
                [entry for entry in self.vctx.plain_roles if entry[0] == physics_name]))
        for stage_error in (self.estimates.memory_error, self.estimates.fit_error):
            if stage_error is not None and stage_error.internal:
                self.error(('meshes',), str(stage_error))
        whole_estimate = self.estimates.memory
        if whole_estimate is None:
            return
        estimate = backend_memory(self.spec, whole_estimate)   # cpu: the device arrays live in RAM, one host budget
        budget = None if solver_backend(self.spec) == 'cpu' else self.memory_budget
        host_budget = self.host_budget
        gpu_close = bool(budget) and estimate.device_peak > MEMORY_WARN_FRACTION * budget
        host_close = host_budget is not None and estimate.host > MEMORY_WARN_FRACTION * host_budget
        host_large = host_budget is None and estimate.host > LARGE_HOST_BYTES
        if not (gpu_close or host_close or host_large):
            return
        verdict = memory_verdict(self.spec, self.vctx.meshes, whole_estimate, self.memory_budget, host_budget,
                                 self.estimates.memory_parts)
        path = ('mesh', verdict.mesh)
        refuses = memory_check_level(self.spec) == 'error'
        awaits = refuses and bool(verdict.pending)

        def over_issue(issue_path, message, shortage):
            self.append(Issue('error' if refuses and not awaits else 'warning', issue_path, message,
                              awaits_mesh=awaits, memory=shortage))

        if not refuses:
            override = " (Solvers memory_check 'warning': running anyway)"
        elif awaits:   # not final yet: element counts from the sizes or factor fills without the mesh
            pending_names = ', '.join(f"'{name}'" for name in verdict.pending)
            sized = any(has_estimated_counts(self.vctx.meshes[name]) for name in verdict.pending)
            what = ('element count' if sized else 'direct-solver factor size')
            override = (f'. Not refused yet: the {what} of mesh {pending_names} is estimated without the built mesh; '
                        'Compute makes the mesh first and then decides on its real size (GUI: Build mesh on the mesh '
                        'node shows it beforehand)')
        else:
            override = ''
        if gpu_close:
            over = verdict.gpu_over
            external = (f', cuDSS factors outside the pool {format_bytes(estimate.external_peak)}'
                        if estimate.external_peak else '')
            text = (f'estimated GPU memory {format_bytes(estimate.device_peak)} at the peak (build peak '
                    f'{format_bytes(estimate.gpu_build_peak)}, {format_bytes(estimate.gpu_steady + estimate.gpu_run)} '
                    f'while running{external}) '
                    f"{'exceeds' if over else 'is close to'} the GPU budget {format_bytes(budget)} "
                    f'({_count_basis(self.vctx.meshes.values())}); held at the peak '
                    f'by {_memory_steps_text(estimate.peak_items(), 3)} ({_SOLVE_FLOW_HINT}). '
                    f'Reduce the cell count (mesh cell size, domain size), DFT / far-field boxes or their '
                    f'n_wavelengths, close other GPU programs, or set the Solvers memory_check to warning (GUI: '
                    f'Override memory warning, on this mesh node) when the estimate is known to be high')
            if over:
                over_issue(path, text + override, gpu_shortage(estimate.device_peak, budget))
            else:
                self.warning(path, text)
        if host_close:
            text = _host_memory_text(estimate, host_budget, self.spec, self.vctx.meshes.values())
            if verdict.host_over:
                over_issue(path, text + override, host_shortage(estimate.host, host_budget))
            else:
                self.warning(path, text)
        elif host_large:
            self.warning(path, _host_memory_text(estimate, None, self.spec, self.vctx.meshes.values()))

    def _check_refinement(self, path, index, refinement, element_kind=None):
        """One mesh refinement; element_kind 'triangles' / 'tetrahedra': a maximum element size (no per-axis sizes,
        margin unused)."""
        where = f'refinement {index + 1}'
        if refinement.object not in self.objects and refinement.object not in self.parts:
            self.error(path, f'{where}: unknown geometry object {refinement.object!r}; valid geometry objects: '
                             f'{_name_list(self.objects)}')
        if element_kind is not None:   # a maximum element size in / along / at the object
            per_axis = [f'dx_{axis}' for axis in 'xyz' if getattr(refinement, f'dx_{axis}') is not None]
            if per_axis:
                self.error(path, f"{where}: {' / '.join(per_axis)} apply to tensor meshes only; give dx (the maximum "
                                 'element size of the object)')
            if refinement.margin is not None:
                self.info(path, f'{where}: margin is unused on {element_kind} (sizes grow by max_ratio from the '
                                'object)')
        place = getattr(refinement, 'where', 'inside')
        if place not in REFINEMENT_PLACES:
            self.error(path, f"{where}: where must be one of {', '.join(REFINEMENT_PLACES)}, got {place!r}")
        elif place != 'inside':
            self._check_refinement_place(path, where, refinement, element_kind)
        self._check_number(path, f'{where} cell size', refinement.dx)
        if refinement.margin is not None:
            self._check_number(path, f'{where} margin', refinement.margin, strict=False)

    def _check_refinement_place(self, path, label, refinement, element_kind):
        """RefinementSpec.where 'edges' / 'surface': gmsh tetrahedra only (error); a warning when gmsh gets nothing to
        size: no domain object, spheres and prisms for 'edges' (schema.GMSH_SIZES_TEXT)."""
        place = refinement.where
        if element_kind != TETRAHEDRON_MESH:   # _check_mesh passes None for tensor meshes and builtin tetrahedra
            self.error(path, f"{label}: where '{place}' applies to tetrahedron meshes with mesher 'gmsh' only (a size "
                             "field along the object's edges / at its surface); use 'inside'")
            return
        shape = self.vctx.shapes.get(refinement.object) if isinstance(refinement.object, str) else None
        if shape is None:
            return
        if shape.kind == SHEET_KIND and place == 'surface':   # a sheet is its surface: sized like 'inside'
            return
        if GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            self.warning(path, f"{label}: where '{place}' sizes the edges / surface of domain objects; "
                               f"{refinement.object!r} is a {shape.kind}, so nothing is refined (use 'inside')")
            return
        from .tetrahedral_meshing import primitives_without_solids
        missing = primitives_without_solids(refinement.object, self.vctx.shapes, edges=place == 'edges')
        if missing:
            loose = primitives_without_solids(refinement.object, self.vctx.shapes)   # CAD solids among them
            followed = [name for name in missing if name not in loose or self.vctx.shapes[name].kind == CAD_KIND]
            kinds = ('spheres, polygons, ellipses, slanted walls and CAD solids have no sized edges' if place == 'edges'
                     else 'CAD solids have no sized surface')
            if followed:
                self.warning(path, f"{label}: where '{place}': gmsh sizes nothing along "
                                   f"{', '.join(repr(name) for name in followed)} ({kinds}); refine them with where "
                                   "'inside' or face_sizes")

    def _check_face_size(self, path, index, face_size):
        """One MeshFaceSizeSpec of a tetrahedron mesh: an outer face (face '') or a domain object (face '' or one of
        its bounding-box faces), size > 0, distance >= 0."""
        where = f'face size {index + 1}'
        entity, face = face_size.entity, face_size.face
        shape = self.vctx.shapes.get(entity) if isinstance(entity, str) else None
        if entity in OUTER_FACES_3D:
            if face:
                self.error(path, f"{where}: face applies to geometry objects only; leave it '' for the outer face "
                                 f'{entity}')
        elif entity not in self.objects and entity not in self.parts:
            self.error(path, f'{where}: unknown entity {entity!r}; give an outer face ({", ".join(OUTER_FACES_3D)}) '
                             f'or a domain object ({_name_list(self.objects)})')
        elif shape is not None and GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            self.error(path, f'{where}: {entity!r} is a {shape.kind} object; face sizes refine outer faces or the '
                             'bounding-box faces of domain objects')
        if entity not in OUTER_FACES_3D and face not in ('', *OUTER_FACES_3D):
            self.error(path, f"{where}: face must be '' (all six bounding-box faces) or one of "
                             f"{', '.join(OUTER_FACES_3D)}, got {short_repr(face)}")
        self._check_number(path, f'{where} size', face_size.size)
        self._check_number(path, f'{where} distance', face_size.distance, strict=False)

    def _check_boundary_layer(self, path, index, layer):
        """One MeshBoundaryLayerSpec: an x / y outer face (face '', side 'inside') or a domain object (face '' or a
        bounding-box face x_lo .. y_hi, side inside / outside), first > 0, growth and layers numbers (their ranges
        are the sizing's)."""
        where = f'boundary layer {index + 1}'
        entity, face = layer.entity, layer.face
        shape = self.vctx.shapes.get(entity) if isinstance(entity, str) else None
        if entity in OUTER_FACES_3D:
            if entity in ('z_lo', 'z_hi'):
                self.error(path, f'{where}: z faces take face_sizes on swept meshes; layers go on x / y faces and '
                                 'objects')
            if face or layer.side != 'inside':
                self.error(path, f"{where}: an outer face takes face '' and side 'inside' (into the window)")
        elif entity not in self.objects and entity not in self.parts:
            self.error(path, f'{where}: unknown entity {entity!r}; give an outer face ({", ".join(OUTER_FACES)}) or a '
                             f'domain object ({_name_list(self.objects)})')
        elif shape is not None and GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            self.error(path, f'{where}: {entity!r} is a {shape.kind} object; layers go along domain objects or outer '
                             'faces')
        if entity not in OUTER_FACES_3D and face not in ('', *OUTER_FACES):
            self.error(path, f"{where}: face must be '' (every side) or one of {', '.join(OUTER_FACES)}, got "
                             f'{short_repr(face)}')
        if layer.side not in ('inside', 'outside'):
            self.error(path, f"{where}: side must be 'inside' or 'outside', got {short_repr(layer.side)}")
        self._check_number(path, f'{where} first', layer.first)
        self._check_number(path, f'{where} growth', layer.growth)
        self._check_number(path, f'{where} layers', layer.layers)

    # ---- solvers ----
    def check_solvers(self):
        """Solver defaults, solver nodes (type, settings, unused) and the physics' role assignments."""
        spec = self.spec
        if spec.solver_defaults.backend not in SOLVER_BACKENDS:
            self.error(('solvers',), f'backend {short_repr(spec.solver_defaults.backend)} is not one of '
                                     f"{', '.join(SOLVER_BACKENDS)}")
            return
        backend = solver_backend(spec)
        if spec.solver_defaults.memory_check not in MEMORY_CHECKS:
            self.error(('solvers',), f'memory_check {short_repr(spec.solver_defaults.memory_check)} is not one of '
                                     f"{', '.join(MEMORY_CHECKS)}")
        if spec.solver_defaults.model_check not in MODEL_CHECKS:
            self.error(('solvers',), f'model_check {short_repr(spec.solver_defaults.model_check)} is not one of '
                                     f"{', '.join(MODEL_CHECKS)}")
        self._check_default_precision()
        self._check_subpixel_smoothing()
        self._check_conformal_boundaries()
        node_values = {}   # solver node name -> (SolverType, resolved values) of the nodes without errors
        for node in spec.solvers:
            path = ('solver', node.name)
            solver_type = self._known_type(path, self.registry.solver_type, node.type)
            if solver_type is None:
                continue
            if not self._check_values(path, solver_type.params, node.settings, 'setting', frozenset()):
                continue
            values = self.vctx.values(solver_type.params, with_default_precision(spec, solver_type, node.settings))
            if values is None:
                continue
            node_values[node.name] = (solver_type, values)
            if solver_type.validate is not None:
                self._delegate_issues(path, f"solver type '{solver_type.name}' validate", solver_type.validate,
                                      self.vctx, values, path)
        for physics, physics_type, _settings_values in self.physics_entries:
            if backend not in physics_type.backends:   # the physics' own arrays and kernels
                self.error(('physics', physics.name),
                           f'{physics_type.label} runs on the {BACKENDS[physics_type.backends[0]]} only so far (its '
                           f'fields, materials and kernels have no {BACKENDS[backend]} path yet): set the Solvers '
                           "backend to 'auto' or " + ' or '.join(f"'{name}'" for name in physics_type.backends))
                continue
            errors_before = self.n_errors
            self._check_physics_solvers(physics, physics_type, node_values, backend)
            if self.n_errors == errors_before:
                self._check_automatic_solvers(physics, physics_type, backend)
            if self.n_errors == errors_before:
                self._check_feature_precisions(physics, physics_type)
        assigned = {name for physics in spec.physics if isinstance(physics.solvers, dict)
                    for name in physics.solvers.values()}
        for node in spec.solvers:
            if node.name not in assigned:
                self.warning(('solver', node.name), 'no physics uses this solver: assign it to a physics role (physics '
                                                    'solvers {role: name}) or delete it')

    def _check_default_precision(self):
        """solver_defaults.precision: 'auto' or a precision; when set, an info naming the (physics, role) solvers that
        keep their own precision and why."""
        value = self.spec.solver_defaults.precision
        if value not in SOLVER_DEFAULT_PRECISIONS:
            self.error(('solvers',), f'precision {short_repr(value)} is not one of '
                                     f"{', '.join(SOLVER_DEFAULT_PRECISIONS)}")
            return
        ignored = default_precision_ignored(self.spec, self.registry, self.vctx.study_type)
        if ignored:
            reasons = '; '.join(f"'{physics}' {role}: {reason}" for physics, role, reason in ignored)
            self.info(('solvers',), f'the default {PRECISIONS[value]} is not used by {reasons}')

    def _check_subpixel_smoothing(self):
        self._check_model_wide_flag('subpixel_smoothing', subpixel_smoothing_physics,
                                    'smoothing of material interfaces is ignored by',
                                    'em_fdtd_ez / _hz, em_modes and em_fdtd_3d on Cartesian grids and em_fdfd_ez / _hz '
                                    'on Cartesian or polar grids, outside an optimization study')

    def _check_conformal_boundaries(self):
        self._check_model_wide_flag('conformal_boundaries', conformal_boundaries_physics,
                                    'conformal boundaries are ignored by',
                                    'em_fdtd_ez / _hz and em_modes (pec_domain), laminar_flow (solid walls), heat and '
                                    'the potential types (held regions, insulated walls, perimeter fluxes) in 2D '
                                    'Cartesian models and em_fdtd_3d (pec_domain) in 3D models')

    def _check_model_wide_flag(self, name, honouring_physics, ignored_text, honoured_by):
        """solver_defaults.<name>: a bool; when on, an info '<ignored_text> <physics and why>', a warning when none
        honours it (only honoured_by do)."""
        value = getattr(self.spec.solver_defaults, name)
        if not isinstance(value, bool):
            self.error(('solvers',), f'{name} must be true or false, got {short_repr(value)}')
            return
        honouring, ignoring = honouring_physics(self.spec, self.registry)
        if ignoring:
            reasons = '; '.join(f"'{physics}': {reason}" for physics, reason in ignoring.items())
            self.info(('solvers',), f'{ignored_text} {reasons}')
        if value and not honouring:
            self.warning(('solvers',), f'{name} is on but no physics of this model honours it (only {honoured_by} '
                                       'do): switch it off')

    def _check_physics_solvers(self, physics, physics_type, node_values, backend):
        """PhysicsSpec.solvers: known role and node, the role used in this study (else a warning) and solver_misfit (an
        error naming the fitting choices)."""
        path = ('physics', physics.name)
        if not isinstance(physics.solvers, dict):
            self.error(path, 'solvers must be a mapping of solver role -> solver name, got '
                             f'{short_repr(physics.solvers)}')
            return
        node_names = [node.name for node in self.spec.solvers]
        study = self.vctx.study_type
        for role, node_name in physics.solvers.items():
            if role not in SOLVER_ROLES:
                self.error(path, f"solvers: unknown solver role {short_repr(role)}; valid: {', '.join(SOLVER_ROLES)}")
                continue
            if node_name not in node_names:
                self.error(path, f'{role} solver: unknown solver {short_repr(node_name)}; valid: '
                                 f'{_name_list(node_names)} (or leave the role out for Automatic)')
                continue
            if node_name not in node_values:
                continue   # reported at the solver node
            solver_type, values = node_values[node_name]
            solver_role = physics_type.solver_roles.get(role)
            if solver_role is not None and not solver_role.used_in(study):
                self.warning(path, f"{role} solver '{node_name}': {physics_type.label} does not use a {role} solver in "
                                   f'a {study} study; the assignment is ignored')
                continue
            if solver_role is not None:   # the default precision applies per role (schema.resolved_solvers)
                settings = self.spec.solver(node_name).settings
                role_values = self.vctx.values(solver_type.params, with_node_precision(
                    self.spec, solver_type, settings, solver_role, backend, solver_grid(self.spec, physics), study))
                values = values if role_values is None else role_values
            misfit = solver_misfit(solver_type, values, physics_type, role, study, backend,
                                   solver_grid(self.spec, physics))
            if misfit:
                self.error(path, f"{role} solver '{node_name}': {misfit}; "
                                 + self._fitting_solvers_text(physics, physics_type, role, node_values, study, backend))

    def _check_automatic_solvers(self, physics, physics_type, backend):
        """The Automatic roles (no node assigned) against solver_misfit on the run backend (explicit_kernels on the
        cpu): error at the physics."""
        resolved = self.vctx.solvers(physics)
        for role, entry in (resolved or {}).items():
            if entry.node is not None:
                continue
            misfit = solver_misfit(entry.solver_type, entry.values, physics_type, role, self.vctx.study_type, backend,
                                   solver_grid(self.spec, physics))
            if misfit:
                self.error(('physics', physics.name), f"Automatic {role} solver '{entry.solver_type.name}': {misfit}; "
                                                      'assign a solver node that fits')

    def _fitting_solvers_text(self, physics, physics_type, role, node_values, study, backend):
        """'fitting: ...' (Automatic and the solver nodes that fit), or the remedy when the type has no such role."""
        solver_role = physics_type.solver_roles.get(role)
        if solver_role is None:
            return f'remove the {role} entry from the physics solvers'
        grid = solver_grid(self.spec, physics)
        fitting = [f"'{name}'" for name, (solver_type, values) in node_values.items()
                   if not solver_misfit(solver_type, values, physics_type, role, study, backend, grid)]
        automatic_type = solver_role.automatic(backend, grid, study)[0]
        return 'fitting: ' + ', '.join([f"Automatic ('{automatic_type}': leave the role out)"] + fitting)

    def _check_feature_precisions(self, physics, physics_type):
        """Enabled features declaring FeatureType.precisions against the resolved stepper precision (S3.3): error at
        the feature."""
        if 'stepper' not in physics_type.solver_roles:
            return
        restricted = []   # (feature spec, FeatureType) of enabled features that do not take every precision
        for feature in physics.features:
            try:
                feature_type = physics_type.feature_type(feature.type)
            except KeyError:   # reported by check_features
                continue
            if feature.enabled and restricted_feature_precisions(feature_type):
                restricted.append((feature, feature_type))
        if not restricted:
            return
        resolved = self.vctx.solvers(physics)
        if resolved is None:   # reported at the physics / solver node
            return
        for feature, feature_type in restricted:
            misfit = feature_precision_misfit(feature_type, resolved)
            if misfit:
                self.error(('feature', physics.name, feature.name),
                           f'{misfit}: choose a stepper solver of that precision or disable the feature')

    # ---- study ----
    def check_study(self):
        study = self.spec.study
        path = ('study',)
        if not self.spec.physics:
            self.error(path, 'the model has no physics; add one to compute anything')
        study_type = self._known_type(path, self.registry.study_type, study.type)
        if study_type is not None:
            background = study_type.background_study
            for physics, physics_type, _ in self.physics_entries:
                supported_studies = (*physics_type.supported_studies, *physics_type.solved_once_studies)
                if study.type in supported_studies or (background and background in supported_studies):
                    continue
                supported = ', '.join(supported_studies) or 'none'
                problem = (f'supports neither the {study_type.label} study nor, as a background physics, the '
                           f'{background} study' if background else f'does not support the {study_type.label} study')
                self.error(path, f"physics '{physics.name}' ({physics_type.label}) {problem} (supported: {supported})")
            if self._check_values(path, study_type.params, study.settings, 'study setting', frozenset()):
                self._check_study_values(path, study_type, study.settings)
            if study_type.requires_time_stepping:
                self._check_time_stepping(path, study_type)
            self._check_solved_physics(path, study.solved_physics, study_type)
            if background:
                self._check_background_study(path, study_type)
        self._check_stored_fields(path, study.stored_fields)
        self._check_stored_cuts(path, study.stored_cuts)
        self._check_cut_samples(path, study.cut_samples)
        self._check_sweep(path, study.sweep)
        if study.parameter_study is not None:
            self._check_parameter_study(path, study.parameter_study)
        self._check_adaptation(path, study.adaptation, study_type)
        if study.estimation is not None:
            self._check_estimation(path, study.estimation)

    def _check_estimation(self, path, estimation):
        """StudySpec.estimation: no sweep or adaptation, scipy installed, and model.estimation's checks of the
        parameters, targets, curves and settings."""
        import importlib.util

        from .estimation import resolve_estimation   # only models with an estimation load it (selftest cache)
        from .spec import EstimationSpec
        if not isinstance(estimation, EstimationSpec):
            self.error(path, f'estimation must be an EstimationSpec object, got {short_repr(estimation)}')
            return
        if self.spec.study.sweep is not None:
            self.error(path, 'estimation: a parameter estimation within a parameter sweep is not supported, nor are '
                             'targets across a sweep; remove the sweep or the estimation')
        if self.spec.study.adaptation is not None:
            self.error(path, 'estimation: a parameter estimation with mesh refinement levels is not supported; clear '
                             'adaptation (refine the mesh first, then estimate on it) or the estimation')
        if importlib.util.find_spec('scipy') is None:
            self.error(path, 'estimation needs scipy (least_squares / Nelder-Mead), which is not installed: pip install '
                             'scipy')
        _, errors, warnings = resolve_estimation(self.spec, self.vctx.parameters)
        for message in errors:
            self.error(path, f'estimation: {message}')
        for message in warnings:
            self.warning(path, f'estimation: {message}')

    def _check_parameter_study(self, path, parameter_study):
        """StudySpec.parameter_study: model.parameter_study's checks (what it cannot run with, parameters, sets,
        limits), reuse_build, and the model problems its parameter sets bring (checked_runs): errors of sets the
        user listed, warnings of random samples (such a run is listed as failed)."""
        from .kept_fields import KEPT_RUNS
        from .parameter_study import checked_runs, resolve_parameter_study   # only models with one load it
        from .spec import ParameterStudySpec
        if not isinstance(parameter_study, ParameterStudySpec):
            self.error(path, f'parameter study: must be a ParameterStudySpec object, got {short_repr(parameter_study)}')
            return
        answer, ok = self._call(path, 'the parameter study check', resolve_parameter_study, self.spec,
                                self.vctx.parameters)
        if not ok:
            return
        resolved, errors, warnings, refusals = answer
        for message in errors:
            self.error(path, f'parameter study: {message}')
        for message in warnings:
            self.warning(path, f'parameter study: {message}')
        for message, consequence in refusals:
            self.append(refusal_issue(self.spec, path, f'parameter study: {message}', consequence))
        if resolved is None:
            return
        within = self.spec.study.sweep
        points = 0 if within is None else len(within.point_values())
        self.info(path, f'parameter study: {len(resolved.labels):,} runs of the study'
                        + ('' if within is None else f', each a sweep of {points} values: {len(resolved.labels) * points:,} '
                                                     'solves')
                        + ('' if parameter_study.reuse_build or within is not None else ', each with its own build')
                        + (f', {KEPT_RUNS} evenly chosen ones keep their fields'
                           if parameter_study.keep_fields and len(resolved.labels) > KEPT_RUNS else ''))
        if within is None:   # else of the sweep within the runs: _check_sweep
            self._check_reuse(path, parameter_study)
        else:
            judged = [item.name for item in (*self.spec.run_values(), *self.spec.derived_curves, *self.spec.analytic_curves)
                      if item.tolerance is not None]
            if judged:
                self.warning(path, f"parameter study: the tolerances of {', '.join(judged)} are not compared: every run is a "
                                   "sweep, of which the study keeps the values with the source 'sweep'; give one of these a "
                                   'reference and a tolerance, or leave the study out to compare the points')
        if not self._sweep_base_ok():
            return
        for index in checked_runs(resolved):
            problem, ok = self._call(path, 'the parameter set check', self._sweep_value_problem,
                                     resolved.run_values(index))
            if ok and problem is not None:
                text, level, shortage = problem
                values = ', '.join(f'{name} = {value:g}' for name, value in resolved.run_values(index).items())
                self.append(Issue(level if not resolved.sampled else 'warning', tuple(path),
                                  f'parameter study: {resolved.labels[index]} ({values}): {text}', memory=shortage))
        self._tell_unavailable(path)

    def _sweep_base_ok(self) -> bool:
        """Whether the base model evaluates, so that the problems of other parameter values are theirs."""
        return (not self.vctx.parameter_errors and not self.vctx.geometry_errors and bool(self.vctx.meshes)
                and all(mesh is not None for mesh in self.vctx.meshes.values()))

    def _check_adaptation(self, path, adaptation, study_type):
        """StudySpec.adaptation (S7.7): a study type with supports_adaptation, no sweep or parity sectors (v1), a known
        method, target = a derived value, tolerance > 0, max_levels >= 1, growth > 1, meshes = used mesh names,
        max_cells null or >= 1, bool switches."""
        if adaptation is None:
            return
        if study_type is not None and not study_type.supports_adaptation:
            supported = _name_list(other.name for other in self.registry.study_types() if other.supports_adaptation)
            self.error(path, f'adaptation: the {study_type.label} study does not refine meshes (studies that do: '
                             f'{supported}); clear adaptation')
        if self.spec.study.sweep is not None:
            self.error(path, 'adaptation: mesh refinement levels within a parameter sweep are not supported yet; '
                             'remove the sweep or the adaptation')
        if isinstance(self.spec.study.settings, dict) and self.spec.study.settings.get('parity_sectors') is True:
            self.error(path, 'adaptation: mesh refinement levels with parity sectors are not supported yet; switch '
                             'parity_sectors off or clear adaptation')
        if adaptation.method not in ADAPTATION_METHODS:
            self.error(path, f"adaptation method {short_repr(adaptation.method)} is not one of "
                             f"{', '.join(ADAPTATION_METHODS)}")
        elif adaptation.method == 'adaptive':   # mesh_refinement.adaptive_mesh_problem (also study_adaptation._setup)
            from .mesh_refinement import adaptive_mesh_problem
            names = adaptation.meshes if isinstance(adaptation.meshes, list) and adaptation.meshes else [
                mesh_spec.name for mesh_spec in self.spec.used_meshes()]
            for name in names:
                try:
                    problem = adaptive_mesh_problem(self.spec, self.spec.mesh_by_name(name), self.vctx.parameters)
                except (KeyError, ValueError):   # unknown mesh / bad mesh values: reported at the meshes
                    continue
                if problem:
                    self.error(path, f'adaptation: {problem}')
        delta_s = adaptation.delta_s
        if delta_s is not None and (isinstance(delta_s, bool) or not isinstance(delta_s, (int, float))
                                    or not math.isfinite(delta_s) or delta_s <= 0.0):
            self.error(path, f'adaptation delta_s must be null or a number > 0, got {short_repr(delta_s)}')
        derived_names = [derived.name for derived in self.spec.run_values()]
        if adaptation.target == '' and delta_s is not None:
            pass   # delta_s alone stops the refinement
        elif adaptation.target not in derived_names:
            self.error(path, f'adaptation target {short_repr(adaptation.target)} is not a derived value; derived '
                             f'values: {_name_list(derived_names)} (the refinement stops when it converges; \'\' only '
                             'with delta_s)')
        for name, lower, inclusive, integer in (('tolerance', 0.0, False, False), ('max_levels', 1, True, True),
                                                ('growth', 1.0, False, False)):
            value = getattr(adaptation, name)
            number_ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            if not number_ok or (integer and not isinstance(value, int)) or not (
                    value >= lower if inclusive else value > lower):
                bound = f"{'>=' if inclusive else '>'} {lower:g}"
                self.error(path, f"adaptation {name} must be {'an integer' if integer else 'a number'} {bound}, got "
                                 f'{short_repr(value)}')
        max_cells = adaptation.max_cells
        if max_cells is not None and (isinstance(max_cells, bool) or not isinstance(max_cells, int) or max_cells < 1):
            self.error(path, f'adaptation max_cells must be null or an integer >= 1, got {short_repr(max_cells)}')
        for name in ('anisotropic', 'keep_levels'):
            if not isinstance(getattr(adaptation, name), bool):
                self.error(path, f'adaptation {name} must be true or false, got {short_repr(getattr(adaptation, name))}')
        used = [mesh_spec.name for mesh_spec in self.spec.used_meshes()]
        if not isinstance(adaptation.meshes, list):
            self.error(path, f'adaptation meshes must be a list of mesh names, got {short_repr(adaptation.meshes)}')
            return
        for name in adaptation.meshes:
            if name not in used:
                self.error(path, f'adaptation mesh {short_repr(name)} is not a mesh the physics use; used meshes: '
                                 f'{_name_list(used)} ([] = all of them)')

    def _check_study_values(self, path, study_type, settings):
        """The study type's own validate callback over the resolved settings."""
        if study_type.validate is None:
            return
        values = self.vctx.values(study_type.params, settings)
        if values is not None:
            self._delegate_issues(path, f"study type '{study_type.name}' validate", study_type.validate, self.vctx,
                                  values)

    def _suggest_adaptive_sweep(self):
        """An info for a frequency_response of more than MANY_FREQUENCIES direct solves that the reduced sweep takes:
        every solved physics' type lists it, and no check of the model finds an error more with it."""
        values = frequency_response_values(self.spec, self.registry, self.vctx.parameters)
        if values is None or values['sweep_method'] != 'direct':
            return
        count = len(set(study_frequencies(values)))
        if count <= MANY_FREQUENCIES:
            return
        study = self.spec.study
        solved = [physics_type for physics, physics_type, _ in self.physics_entries
                  if study.type in physics_type.supported_studies
                  and (not study.solved_physics or physics.name in study.solved_physics)]
        if not solved or any('adaptive' not in physics_type.frequency_sweep_methods for physics_type in solved):
            return
        settings = {**(study.settings or {}), 'sweep_method': 'adaptive'}
        adaptive = replace(self.vctx, spec=replace(self.spec, study=replace(study, settings=settings)))
        study_type = self.registry.study_type(study.type)
        # (validate, leading arguments, params, values at direct, values at adaptive, mesh)
        checks = [(study_type.validate, (), study_type.params, study.settings or {}, settings, None)]
        checks += [(physics_type.validate, (physics,), physics_type.settings, physics.settings, physics.settings,
                    self._physics_mesh(physics, physics_type)) for physics, physics_type, _ in self.physics_entries]
        checks += [(entry_type.validate, (*arguments, owner), entry_type.params, owner.params, owner.params, mesh)
                   for owner, entry_type, arguments, mesh, _ in self._typed_entries()]

        def errors(context, check, arguments, params, raw, mesh):
            with context.on_mesh(mesh):
                found = check(context, *arguments, resolve_values(params, raw, context.parameters)) or ()
            return {_issue_key(issue) for issue in found if issue.level == 'error'}
        for check, arguments, params, now, then, mesh in checks:
            if check is None:
                continue
            refused = errors(adaptive, check, arguments, params, then, mesh)
            if refused and refused - errors(self.vctx, check, arguments, params, now, mesh):
                return
        self.info(('study',), f"{count} frequencies are solved one by one: sweep_method 'adaptive' gives the same "
                              'curves from fewer full solves, often 5 to 10 (more with many sharp resonances in the '
                              'band)')

    def _check_solved_physics(self, path, solved_physics, study_type):
        """StudySpec.solved_physics: a list of distinct physics names, only in a study with supports_solved_physics,
        each physics supporting the study itself; every physics left out must support its background study."""
        if isinstance(solved_physics, list) and not solved_physics:
            return
        if not isinstance(solved_physics, list) or not all(isinstance(name, str) for name in solved_physics):
            self.error(path, f'solved_physics must be a list of physics names, got {short_repr(solved_physics)}')
            return
        if not study_type.supports_solved_physics:
            supported = _name_list(other.name for other in self.registry.study_types() if other.supports_solved_physics)
            self.error(path, f'solved_physics applies to the {supported} studies (the physics it leaves out run as '
                             f'stationary background physics); the {study_type.label} study solves every physics '
                             'itself: clear solved_physics')
            return
        duplicates = sorted(name for name, count in Counter(solved_physics).items() if count > 1)
        if duplicates:
            self.error(path, f"solved_physics lists {', '.join(duplicates)} more than once")
        entries = {physics.name: physics_type for physics, physics_type, _ in self.physics_entries}
        for name in dict.fromkeys(solved_physics):
            if name not in self.physics_by_name:
                self.error(path, f"solved_physics names '{name}', which is no physics of the model; physics: "
                                 f"{_name_list(physics.name for physics in self.spec.physics)}")
            elif name in entries and study_type.name not in entries[name].supported_studies:
                self.error(path, f"solved_physics names '{name}' ({entries[name].label}), which the {study_type.label} "
                                 'study cannot solve (its type does not list the study): leave it out, it then runs as '
                                 f'a {study_type.background_study} background physics')
        background = study_type.background_study
        for name, physics_type in entries.items():
            if name in solved_physics or background in physics_type.supported_studies:
                continue
            if study_type.name in physics_type.supported_studies:   # else reported by check_study
                self.error(path, f"physics '{name}' ({physics_type.label}) is not in solved_physics, so it would run as "
                                 f'a {background} background physics, which its type does not support: add it to '
                                 'solved_physics')

    def _solved_by_study(self, study_type):
        """Names of the physics the study solves itself: those listed in StudySpec.solved_physics (when set and a list),
        else every physics whose type lists the study."""
        selection = self.spec.study.solved_physics
        listed = selection if isinstance(selection, list) and selection else None
        return [physics.name for physics, physics_type, _ in self.physics_entries
                if study_type.name in physics_type.supported_studies
                and (listed is None or physics.name in listed)]

    def _check_background_study(self, path, study_type):
        """A study with background physics: >= 1 physics supporting the study itself (harmonic / mode physics); nothing
        may read such a physics (enabled couplings: their source and with CouplingType.reads_target their target;
        material properties), except with StudyType.solution_feedback a coupling writing a background physics (info:
        the run alternates background and study solves) and with StudyType.coupled_points any reader when every physics
        supports the background study or joins it on its mesh kind (PhysicsType.coupled_wavelength_grids; info: coupled
        points).
        With StudySpec.solved_physics only the listed physics count as solved by the study."""
        if not self.physics_entries or len(self.physics_entries) != len(self.spec.physics):
            return   # no physics, or an unknown type: reported at ('study',) / the physics
        harmonic = self._solved_by_study(study_type)
        if not harmonic:
            capable = _name_list(physics_type.name for physics_type in self.registry.physics_types()
                                 if study_type.name in physics_type.supported_studies)
            self.error(path, f'the {study_type.label} study needs at least one physics that supports it (types: '
                             f'{capable}); every physics here would only run as a background physics (use a '
                             f'{study_type.background_study} study)')
            return
        alternative = f'; {study_type.feedback_alternative}' if study_type.feedback_alternative else ''
        # coupled points: physics that cannot join the stationary fixed point of every physics at each point
        unsteady = [physics.name for physics, physics_type, _ in self.physics_entries
                    if study_type.background_study not in physics_type.supported_studies
                    and mesh_kind_of(self.vctx, physics) not in physics_type.coupled_wavelength_grids]
        coupled_problem = (f': a coupled {study_type.label} run solves every point as a {study_type.background_study} '
                           f"fixed point of every physics, which {', '.join(unsteady)} cannot join"
                           if study_type.coupled_points and unsteady else '')
        feedback, readers = [], []
        for coupling in self.spec.couplings:
            from_source = coupling.source in harmonic
            reads_solved = from_source or (coupling.target in harmonic
                                           and self._coupling_flag(coupling, 'reads_target'))
            if not (coupling.enabled and reads_solved) or self._coupling_flag(coupling, 'joint_modes'):
                continue
            if study_type.solution_feedback and from_source and coupling.target not in harmonic:
                feedback.append(coupling.name)
            elif study_type.solution_feedback and from_source:
                self.error(('coupling', coupling.name),
                           f"source '{coupling.source}' and target '{coupling.target}' are both solved by the "
                           f'{study_type.label} study itself: its solutions are fed back only into background physics '
                           f'(those solved by the {study_type.background_study} background step)')
            elif study_type.coupled_points and not unsteady:
                readers.append(coupling.name)
            else:
                read = (f"source '{coupling.source}'" if from_source
                        else f"target '{coupling.target}', whose solution it also reads,")
                self.error(('coupling', coupling.name),
                           f'{read} is solved by the {study_type.label} study itself (not as a '
                           f'background physics), whose solutions are not fed back into other physics'
                           f'{coupled_problem}{alternative}')
        if feedback:
            self.info(path, f"coupling(s) {', '.join(feedback)} feed the {study_type.label} solution back into "
                            'background physics: the run alternates background and study solves until every primary '
                            'field changes by at most the tolerance between rounds (study setting feedback_rounds)')
        harmonic_fields = {name: physics for name, (physics, _) in self.vctx.state_names.items()
                           if physics in harmonic}
        for material in self.spec.materials:
            for what, raw in _material_property_values(material):
                read = sorted(_referenced_or_empty(raw).intersection(harmonic_fields))
                if not read:
                    continue
                if study_type.coupled_points and not unsteady:
                    readers.append(f'material {material.name}')
                    continue
                self.error(('material', material.name),
                           f"{what} {short_repr(raw)} uses {', '.join(read)} of the physics "
                           f"'{harmonic_fields[read[0]]}', which the {study_type.label} study solves itself and "
                           f'does not feed back into materials{coupled_problem}{alternative}')
        if readers:
            self.info(path, f"coupled {study_type.label} run: {', '.join(dict.fromkeys(readers))} read physics the "
                            f'study solves, so each point (wavelength) is a {study_type.background_study} fixed point '
                            'of every physics (max_iterations, tolerance, relaxation), warm-started from the previous '
                            'point in list order')

    def _coupling_flag(self, coupling, name) -> bool:
        """A bool of the coupling's CouplingType (joint_modes: its own validate says in which study and between which
        physics; reads_target); False for an unknown type."""
        try:
            return getattr(self.registry.coupling_type(coupling.type), name)
        except KeyError:
            return False

    def _check_time_stepping(self, path, study_type):
        """Error when no physics steps in time (skipped while any physics settings are invalid)."""
        entries = self.physics_entries
        if not entries or any(values is None for _, _, values in entries):
            return
        for physics, physics_type, values in entries:
            if physics_type.steps_in_time is None:
                continue
            steps, ok = self._call(('physics', physics.name), f"physics type '{physics_type.name}' steps_in_time",
                                   physics_type.steps_in_time, values)
            if ok and steps:
                return
        self.error(path, f'the {study_type.label} study needs at least one physics that steps in time; none does '
                         f'(use a stationary study, with a sweep for a series of steady states, or switch a physics to a '
                         f'time-stepping mode)')

    def _check_stored_fields(self, path, stored_fields):
        for entry in stored_fields:
            if not isinstance(entry, str) or entry.count('.') != 1:
                self.error(path, f"stored field {entry!r}: expected 'physics.component'")
                continue
            physics_name, component = entry.split('.')
            physics = self.physics_by_name.get(physics_name)
            if physics is None:
                self.error(path, f"stored field '{entry}': no physics named '{physics_name}'; valid physics: "
                                 f"{_name_list(other.name for other in self.spec.physics)}")
                continue
            physics_type = self._registered_type(physics)
            if physics_type is None:
                continue   # reported at the physics
            components = [info.name for info in physics_type.output_fields]
            if component not in components:
                self.error(path, f"stored field '{entry}': physics '{physics_name}' has no output field "
                                 f"'{component}'; available: {', '.join(components)}")
                continue
            info = physics_type.output_fields[components.index(component)]
            if not info.available_in(self.spec.study.type):
                self.error(path, f"stored field '{entry}' exists only in a {' / '.join(info.required_studies)} study "
                                 '(this study: '
                                 f'{self.spec.study.type}); remove it or change the study type')

    def _check_stored_cuts(self, path, stored_cuts):
        """Errors at path for stored cut planes outside a 3D model, not [axis, position] or off the domain."""
        if stored_cuts and not self.spec.is_3d:
            self.error(path, 'stored_cuts: cut planes apply to 3D models only (a 2D model stores its whole plane); '
                             'clear them')
            return
        sizes = {'x': self.spec.domain.size_x, 'y': self.spec.domain.size_y, 'z': self.spec.domain.size_z}
        for entry in stored_cuts:
            if not (isinstance(entry, (list, tuple)) and len(entry) == 2 and entry[0] in sizes
                    and isinstance(entry[1], (int, float, str)) and not isinstance(entry[1], bool)):
                self.error(path, f"stored cut {short_repr(entry)}: expected ['x' | 'y' | 'z', position in m] (the "
                                 'plane normal to that axis through the window cell containing the position)')
                continue
            axis, raw = entry
            if axis != 'z' and self.spec.domain.coordinates == 'polar':
                self.error(path, f"stored cut {axis}: a cylindrical (r, phi, z) sector (coordinates polar) is cut at "
                                 "constant z only; use ['z', height]")
                continue
            position, message = self._scalar(raw)
            if message is not None:
                self.error(path, f'stored cut {axis}: {message}')
                continue
            size = self._scalar(sizes[axis])[0]
            if size is not None and not -1e-9 * size <= position <= size * (1.0 + 1e-9):
                self.error(path, f'stored cut {axis} = {position:.6g} m lies outside the domain (0 .. {size:.6g} m '
                                 f'along {axis})')

    def _check_cut_samples(self, path, samples):
        if samples is None:
            return
        if not isinstance(samples, int) or isinstance(samples, bool) or samples <= SAMPLES_PER_LONGEST_SIDE:
            self.error(path, f'cut_samples: a whole number above {SAMPLES_PER_LONGEST_SIDE} (what every cut plane has '
                             f'without it), or null, got {short_repr(samples)}')
        elif not any(mesh.kind == TETRAHEDRON_MESH for mesh in self.spec.used_meshes()):
            self.warning(path, f'cut_samples {samples} changes nothing: it applies to the cut planes of 3D tetrahedron '
                               'meshes; elsewhere a picture shows the cells or nodes of the mesh')

    def _check_sweep(self, path, sweep):
        if sweep is None:
            return
        parameter_names = [parameter.name for parameter in self.spec.parameters]
        if sweep.parameter not in parameter_names:
            self.error(path, f'sweep parameter {sweep.parameter!r} is not a model parameter; valid parameters: '
                             f'{_name_list(parameter_names)}')
        if not isinstance(sweep.keep_fields, bool):
            self.error(path, f'sweep keep_fields must be true or false, got {short_repr(sweep.keep_fields)}')
        if not isinstance(sweep.reuse_build, bool):
            self.error(path, f'sweep reuse_build must be true or false, got {short_repr(sweep.reuse_build)}')
        else:
            self._check_reuse(path, sweep)
        if not isinstance(sweep.continue_previous, bool):
            self.error(path, 'sweep continue_previous must be true or false, got '
                             f'{short_repr(sweep.continue_previous)}')
        elif sweep.continue_previous:
            from .sweep_continue import continue_issues
            issues, ok = self._call(path, 'the continue_previous check', continue_issues, self.spec, self.registry)
            for issue in (issues if ok else ()):
                self.append(issue)
        if not isinstance(sweep.values, list):
            self.error(path, f'the sweep values must be a list of numbers, got {short_repr(sweep.values)}')
            return
        if sweep.spacing not in SWEEP_SPACINGS:
            self.error(path, f'sweep spacing {short_repr(sweep.spacing)} is not one of {_name_list(SWEEP_SPACINGS)}')
            return
        if sweep.spacing != 'list' and not self._sweep_range_ok(path, sweep):
            return
        sweep_points = sweep.point_values()
        if not sweep_points:
            self.error(path, 'the sweep needs at least one value')
            return
        self._check_sweep_peak(path, sweep, sweep_points)
        base_ok = sweep.parameter in parameter_names and self._sweep_base_ok()
        for index, raw in enumerate(sweep_points):
            value, message = self._scalar(raw)
            if message is not None:
                self.error(path, f'sweep value {index + 1}: {message}')
            elif base_ok and value != self.vctx.parameters.get(sweep.parameter):
                problem, ok = self._call(path, 'the sweep value check', self._sweep_value_problem,
                                         {sweep.parameter: value})
                if ok and problem is not None:
                    text, level, shortage = problem
                    self.append(Issue(level, tuple(path), f'sweep value {index + 1} ({sweep.parameter} = {value:g}): '
                                                          f'{text}', memory=shortage))
        self._tell_unavailable(path)

    def _tell_unavailable(self, path):
        """Warnings of the parameters that only references read and that some varied values leave without a value."""
        reasons = {name: f"no value at {'; '.join(places[:3])}{' ...' if len(places) > 3 else ''}"
                   for name, places in self.unavailable_at.items()}
        for text in unavailable_texts(self.spec, reasons):
            self.warning(path, text)

    def _check_sweep_peak(self, path, sweep, sweep_points):
        """The peak search of a sweep (SweepSpec.peak_value): its settings, its derived value and its start values."""
        from .peak_search import PEAK_START_VALUES, peak_settings_problem
        if not isinstance(sweep.peak_value, str):
            self.error(path, f'sweep peak_value must be the name of a derived value, got {short_repr(sweep.peak_value)}')
            return
        problem = peak_settings_problem(sweep.peak_kind, sweep.peak_shape, sweep.peak_tolerance, sweep.peak_runs)
        if problem is not None:
            self.error(path, f'sweep: {problem}')
        if not sweep.peak_value:
            return
        names = [derived.name for derived in self.spec.run_values()]
        if sweep.peak_value not in names:
            self.error(path, f'sweep peak_value {sweep.peak_value!r} is not a derived value; valid: {_name_list(names)}')
        if sweep.continue_previous is True:
            self.error(path, 'a peak search (sweep peak_value) picks its values in no order: it cannot run with '
                             'continue_previous')
        if isinstance(self.spec.study.settings, dict) and self.spec.study.settings.get('parity_sectors'):
            self.error(path, 'a peak search (sweep peak_value) is not available with parity_sectors: run one sector')
        numbers_found = {value for value, message in map(self._scalar, sweep_points) if message is None}
        needed = PEAK_START_VALUES.get(sweep.peak_shape, 1)
        if len(numbers_found) < needed and None not in numbers_found:
            self.error(path, f'a peak search with the shape {sweep.peak_shape!r} needs at least {needed} different sweep '
                             f'values to start from, got {len(numbers_found)}')

    def _sweep_range_ok(self, path, sweep):
        """Report a bad linear / log sweep range (count, lower / upper, a log range through or at zero); True when ok."""
        if isinstance(sweep.count, bool) or not isinstance(sweep.count, int) or sweep.count < 1:
            self.error(path, f'sweep count must be a whole number of at least 1, got {short_repr(sweep.count)}')
            return False
        bounds = {}
        for name in ('lower', 'upper'):
            raw = getattr(sweep, name)
            if raw is None:
                self.error(path, f'the {sweep.spacing} sweep needs a {name} value')
                return False
            bounds[name], message = self._scalar(raw)
            if message is not None:
                self.error(path, f'sweep {name}: {message}')
                return False
        if sweep.spacing == 'log' and bounds['lower'] is not None and bounds['upper'] is not None \
                and not bounds['lower'] * bounds['upper'] > 0.0:
            self.error(path, f"a log sweep needs lower and upper of the same sign and non-zero, got "
                             f"{bounds['lower']:g} .. {bounds['upper']:g}")
            return False
        return True

    def _sweep_value_problem(self, values):
        """(text, issue level, MemoryShortage or None) of the first model problem the swept parameters' values {name:
        value} bring to a valid base model (parameters, geometry, domain size, mesh estimate: 'error'; memory
        estimate over memory_budget / host_budget: memory_check_level, a warning while the value's element
        meshes await their build, which decides on the built counts), as the study builds it (expressions replaced
        by the values); None without one."""
        parameter_errors, geometry_errors, unavailable = {}, {}, {}
        parameters = model_parameters(self.spec, parameter_errors, unavailable, changed=values)
        for name in unavailable.keys() - self.unavailable.keys():
            self.unavailable_at.setdefault(name, []).append(
                ', '.join(f'{varied} = {value:g}' for varied, value in values.items()))
        if parameter_errors:
            name, message = next(iter(parameter_errors.items()))
            return f"parameter '{name}': {message}", 'error', None
        parameters = with_switches(self.spec, parameters)
        problem = (self._followed_setting_problem(values, parameters)
                   or self._parameter_text_problem(values, parameters))
        if problem is not None:
            return problem, 'error', None
        reach = getattr(self, '_sweep_reach', None)   # (parameters, reach the build): one answer per validation
        if reach is None or reach[0] != tuple(values):
            from .sweep_reuse import reaches_build
            reach = self._sweep_reach = (tuple(values), reaches_build(self.spec, self.registry, *values))
        if not reach[1]:   # geometry, meshes and memory estimate as the base model's (checked already)
            return None
        shapes = resolve_geometry(self.spec, parameters, errors=geometry_errors)
        if geometry_errors:
            name, message = next(iter(geometry_errors.items()))
            return f"geometry object '{name}': {message}", 'error', None
        try:
            domain_map(self.spec, parameters)   # the size, and a polar / spherical angle range
        except ValueError as exc:   # ExpressionError included
            return error_message(exc), 'error', None
        try:
            meshes = estimate_meshes(self.spec, parameters, self.registry, shapes)
        except MESH_ESTIMATE_ERRORS as exc:
            return f'mesh estimate failed: {error_message(exc)}', 'error', None
        level = memory_check_level(self.spec)
        for name, mesh in meshes.items():
            mesh_problem = mesh_memory_problem(mesh, self.host_budget)
            if mesh_problem:
                return (f"mesh '{name}': {mesh_problem}", level,
                        host_shortage(element_mesh_bytes(mesh), self.host_budget))
        gpu_budget = None if solver_backend(self.spec) == 'cpu' else self.memory_budget   # check_memory's rule
        if not gpu_budget and self.host_budget is None:
            return None
        try:
            estimate = backend_memory(self.spec, fitted_memory_estimate(self.spec, parameters, self.registry, meshes,
                                                                        gpu_budget, shapes=shapes,
                                                                        host_budget=self.host_budget)[0])
        except MESH_ESTIMATE_ERRORS as exc:
            return f'memory estimate failed: {error_message(exc)}', 'error', None
        pending = ''
        if level == 'error' and any(awaits_built_mesh(mesh) for mesh in meshes.values()):
            level, pending = 'warning', ('. Not refused yet: estimated without the built mesh; the sweep makes the mesh '
                                         'of this value first and skips the value only when its real size does not fit')
        if gpu_budget and estimate.device_peak > gpu_budget:
            return (f'estimated GPU memory {format_bytes(estimate.device_peak)} at the peak exceeds the GPU budget '
                    f'{format_bytes(self.memory_budget)} (held at the peak by '
                    f'{_memory_steps_text(estimate.peak_items())}); narrow the sweep range or reduce the cell '
                    f'count{pending}'), level, gpu_shortage(estimate.device_peak, gpu_budget)
        if self.host_budget is not None and estimate.host > self.host_budget:
            text = _host_memory_text(estimate, self.host_budget, self.spec, meshes.values())
            return (f'{text}; or narrow the sweep range{pending}', level,
                    host_shortage(estimate.host, self.host_budget))
        return None

    def _check_reuse(self, path, varied):
        """reuse_build of a sweep or parameter study: what refuses it, or without it an info where it would serve."""
        from .sweep_reuse import reuse_issues, reuse_suggestion
        if varied.reuse_build:
            issues, ok = self._call(path, 'the reuse_build check', reuse_issues, self.spec, self.registry)
            for issue in (issues if ok else ()):
                self.append(issue)
            return
        suggestion, ok = self._call(path, 'the reuse_build check', reuse_suggestion, self.spec, self.registry)
        if ok and suggestion:
            self.info(path, suggestion)

    def _parameter_text_problem(self, values, parameters):
        """The first error at these parameters and not at the base ones in a text with expressions in braces that the
        swept parameters reach (Param.parameter_text: the times of a PWL waveform must still increase): the value does
        not resolve, or the validate of its feature or coupling refuses it; None without one."""
        from .sweep_reuse import live_parameter_names
        live = live_parameter_names(self.spec, *values)
        context = replace(self.vctx, parameters=parameters)
        for owner, entry_type, arguments, mesh, path in self._typed_entries():
            texts = [param for param in entry_type.params if param.parameter_text
                     and not text_names(owner.params.get(param.name), param.parameter_text).isdisjoint(live)]
            if not texts:
                continue

            def errors(at, owner=owner, entry_type=entry_type, arguments=arguments, mesh=mesh):
                resolved = resolve_values(entry_type.params, owner.params, at.parameters)
                if entry_type.validate is None:
                    return []
                with at.on_mesh(mesh):
                    return [issue for issue in entry_type.validate(at, *arguments, owner, resolved) or ()
                            if issue.level == 'error']
            if path not in self._base_errors:
                try:
                    self._base_errors[path] = {_issue_key(issue) for issue in errors(self.vctx)}
                except ValueError:   # the model itself is wrong: reported at the node
                    self._base_errors[path] = None
            if self._base_errors[path] is None:
                continue
            try:
                found = errors(context)
            except ValueError as exc:
                return f'{node_label(path)}: {error_message(exc)}'
            for issue in found:
                if _issue_key(issue) not in self._base_errors[path]:
                    return f'{node_label(issue.path)}: {issue.message}'
        return None

    def _typed_entries(self):
        """(spec node, its type, leading arguments of its validate, mesh, node path) of the enabled features and
        couplings of known types whose params are a dict."""
        for physics, physics_type, _ in self.physics_entries:
            for feature in physics.features:
                if feature.enabled and isinstance(feature.params, dict):
                    try:
                        feature_type = physics_type.feature_type(feature.type)
                    except KeyError:   # reported at the node
                        continue
                    yield (feature, feature_type, (physics,), self._physics_mesh(physics, physics_type),
                           ('feature', physics.name, feature.name))
        for coupling in self.spec.couplings:
            if coupling.enabled and isinstance(coupling.params, dict):
                try:
                    coupling_type = self.registry.coupling_type(coupling.type)
                except KeyError:
                    continue
                yield coupling, coupling_type, (), None, ('coupling', coupling.name)

    def _followed_setting_problem(self, values, parameters):
        """Reused builds: the first error a physics' validate has at these parameters and not at the base ones, of the
        physics with a setting that follows the swept parameters (a kept build is validated at the first value only);
        None without one."""
        from .sweep_reuse import live_parameter_names, value_names, varied_study
        if getattr(varied_study(self.spec)[0], 'reuse_build', None) is not True:
            return None
        live = live_parameter_names(self.spec, *values)
        for physics, physics_type, base_values in self.physics_entries:
            if (base_values is None or physics_type.validate is None
                    or all(value_names(physics.settings.get(param.name)).isdisjoint(live)
                           for param in physics_type.settings if param.follows_parameters)):
                continue

            def errors(context, settings, physics=physics, physics_type=physics_type):
                with context.on_mesh(self._physics_mesh(physics, physics_type)):
                    return [issue for issue in physics_type.validate(context, physics, settings) or ()
                            if issue.level == 'error']
            if physics.name not in self._base_errors:
                self._base_errors[physics.name] = {_issue_key(issue) for issue in errors(self.vctx, base_values)}
            for issue in errors(replace(self.vctx, parameters=parameters),
                                resolve_values(physics_type.settings, physics.settings, parameters)):
                if _issue_key(issue) not in self._base_errors[physics.name]:
                    return f'{node_label(issue.path)}: {issue.message}'
        return None

    # ---- derived values and analytic curves ----
    def check_derived_values(self):
        parameter_names = frozenset(self.vctx.parameters)
        field_names = (parameter_names | COORDINATE_NAMES   # x, y, z (3D only, checked below), t (Session.evaluate)
                       | frozenset(self.output_names) | frozenset(self.scalar_names))
        curve_names = [curve.name for curve in self.spec.derived_curves]
        derived_names = [derived.name for derived in self.spec.derived_values]
        across = {derived.name for derived in self.spec.across_values()}   # one number per sweep, of no run
        across_curves = {curve.name for curve in self.spec.across_curves()}
        for index, derived in enumerate(self.spec.derived_values):
            path = ('derived', derived.name)
            earlier_names = frozenset(name for name in derived_names[:index] if isinstance(name, str))
            self._check_derived_references(path, derived, earlier_names, frozenset(derived_names[index + 1:]),
                                           parameter_names if derived.name in across else field_names)
            self._check_across_value(path, derived, across, earlier_names, across_curves)
            global_value = derived.source is None and derived.operation == GLOBAL_DERIVED_OPERATION
            interface = (interface_selection(self.spec, derived.selection)
                         if derived.source is None and not global_value else None)
            available_names = field_names | (frozenset(INTERFACE_VARIABLES) if interface is not None else frozenset())
            if global_value:   # fields, coordinates and itself: _check_global_expression says why
                available_names = available_names | {derived.name}
            source_kind = None   # result kind of the source ('xy' for a derived curve), None: none or unresolved
            if derived.source == SWEEP_SOURCE:
                available_names, source_kind = parameter_names | {'x'}, 'xy'
            elif is_curve_source(derived.source):
                if derived.source in curve_names:
                    available_names, source_kind = parameter_names | {derived.source, 'x'}, 'xy'
                else:
                    available_names = None
                    self.error(path, f"source: no derived curve named {derived.source!r} (a feature result is "
                                     f"'physics.feature'); derived curves: {_name_list(curve_names)}")
            elif derived.source is not None:
                feature_type = self._result_feature(path, 'source', derived.source, DERIVED_RESULT_KINDS)
                source_kind = None if feature_type is None else feature_type.result_kind
                sample_names = None if feature_type is None else RESULT_SAMPLE_NAMES[source_kind][1]
                # xy series / table columns are known only at run time (a missing name gives NaN + a warning)
                available_names = None if sample_names is None else parameter_names | frozenset(sample_names)
            if available_names is not None:
                available_names = available_names | earlier_names
            if derived.operation not in DERIVED_OPERATIONS:
                self.error(path, f"unknown operation {derived.operation!r}; valid: {', '.join(DERIVED_OPERATIONS)}")
            elif derived.source is None and derived.operation not in SOURCE_FREE_DERIVED_OPERATIONS:
                self.error(path, f"operation '{derived.operation}' needs a source (feature result or derived curve); "
                                 f"over fields: {', '.join(FIELD_DERIVED_OPERATIONS)}; without fields: "
                                 f"'{GLOBAL_DERIVED_OPERATION}'"
                                 + (f'. The time a value over fields reaches a level: over_time {derived.operation}'
                                    if derived.operation in PASSAGES else ''))
            elif derived.source is not None and derived.operation == GLOBAL_DERIVED_OPERATION:
                self.error(path, f"operation '{GLOBAL_DERIVED_OPERATION}' evaluates one number of parameters, scalar "
                                 'outputs, t and the derived values listed above, not a source: clear the source')
            elif derived.source is not None and derived.operation not in SOURCE_DERIVED_OPERATIONS:
                self.error(path, f"operation '{derived.operation}' reduces fields (source null); over a source: "
                                 f"{', '.join(SOURCE_DERIVED_OPERATIONS)}")
            elif interface is not None and derived.operation not in INTERFACE_OPERATIONS:
                self.error(path, f"operation '{derived.operation}' over the interface selection '{interface.name}'; "
                                 f"valid: {', '.join(INTERFACE_OPERATIONS)}")
            self._check_derived_reduction(path, derived, source_kind)
            self._check_expression_text(path, 'expression', derived.expression, available_names)
            self._check_derived_by(path, derived, available_names)
            if global_value:
                self._check_global_expression(path, derived, field_names, earlier_names)
            elif derived.source is None:
                self._check_height_in_2d(path, 'expression', derived.expression)
                self._check_derived_meshes(path, derived)
                self._check_derived_ring_angle(path, derived)
            if global_value:
                if derived.selection:
                    self.error(path, f"selection: operation '{GLOBAL_DERIVED_OPERATION}' reads no fields; clear the "
                                     'selection')
            elif derived.source is None and interface is None:   # an interface: checked at its selection node
                self._check_selection(path, derived.selection, 'domain')
            elif derived.source is not None and derived.selection:
                self.error(path, 'selection: a derived value of a feature result reduces over its samples; '
                                 'clear the selection')
            self._check_derived_point(path, derived)
            self._check_derived_over_time(path, derived)
            self._check_derived_level(path, derived)
            self._check_exceeded_part(path, derived)
            if derived.source is not None and derived.operation == 'at' and derived.at is None:
                self.error(path, "at: operation 'at' needs the abscissa value at (m for wavelength, s for t, the x "
                                 'unit of an xy result, the 0-based row of a table)')
            elif derived.at is not None and (derived.operation != 'at' or derived.source is None):
                self.warning(path, "at is used only by operation 'at' over a source (over fields: point)")
            message = None if derived.at is None else self._scalar(derived.at)[1]
            if derived.at == FOLLOWED_ROW:   # of a resonance_table (model.resonance_follow)
                message = (None if (self.spec.study.settings or {}).get('follow_resonance') else
                           f'{FOLLOWED_ROW} needs follow_resonance of an eigenfrequency study')
            if message is not None:
                self.error(path, f'at: {message}')
            if derived.reference is not None:
                self._check_reference_value(path, derived.reference)
            self._check_tolerance(path, derived.tolerance)
            if not isinstance(derived.unit, str) or len(derived.unit) > UNIT_LENGTH or not derived.unit.isprintable():
                self.error(path, f"unit: a text of at most {UNIT_LENGTH} characters, e.g. 'W/m', got "
                                 f'{short_repr(derived.unit)}')
            if derived.tolerance is not None and derived.reference is None:
                self.warning(path, 'tolerance: applies to derived_error, which needs a reference; set one or clear '
                                   'the tolerance')

    def _check_across_value(self, path, derived, across, earlier_names, across_curves):
        """Issues at path for a derived value across the sweep (ModelSpec.across_values) and, of the others, for one that
        reads such a value."""
        names = _referenced_or_empty(derived.expression)
        if derived.operation in ROW_DERIVED_OPERATIONS:
            names |= _referenced_or_empty(derived.by)
        if derived.name not in across:
            for name in sorted(names & earlier_names & across):
                self.error(path, f"expression: '{name}' is one number of the whole sweep, computed after it from the "
                                 'values of its points, so a value of one point cannot read it')
            return
        sweep = self.spec.study.sweep
        if sweep is None:
            self.warning(path, 'across a sweep: the study has no parameter sweep, so it has no value')
            return
        if derived.source != SWEEP_SOURCE:
            for name in sorted(names & earlier_names - across):
                self.error(path, f"expression: '{name}' has a value at every point of the sweep, this is one number of "
                                 f"the whole sweep; read it in a value with the source '{SWEEP_SOURCE}' (operation at, "
                                 'last, max ...) listed above and name that value here')
            if derived.source is None:
                for name in sorted(names & ({'t'} | frozenset(self.scalar_names)) - earlier_names):
                    self.error(path, f"expression: '{name}' belongs to one run; a value across the sweep reads other "
                                     'values across the sweep and parameters')
        self._check_sweep_order(path, derived.source in across_curves or (
            derived.source == SWEEP_SOURCE and derived.operation not in ORDERLESS_OPERATIONS))
        from .sweep_reuse import live_parameter_names
        live = live_parameter_names(self.spec, sweep.parameter)
        fixed = {'reference': derived.reference, 'at': derived.at, 'level': derived.level,
                 'window': derived.window if isinstance(derived.window, list) else None,
                 'expression': derived.expression if derived.source is None else None}
        for setting, raw in fixed.items():
            read = frozenset().union(*(_referenced_or_empty(item) for item in (raw if isinstance(raw, list) else [raw])
                                       if item is not None)) & live
            if read:
                self.error(path, f"{setting}: {_name_list(sorted(read))} changes along the sweep, this is one number of "
                                 'the whole sweep; only the expression of a value with a source reads it per point')

    def _check_sweep_order(self, path, needs_order):
        """Error at path for a curve over, or a value that reads along, a continued sweep that turns back."""
        sweep = self.spec.study.sweep
        if not needs_order or sweep is None or sweep.continue_previous is not True:
            return
        points = [value for value, message in map(self._scalar, sweep.point_values()) if message is None]
        if len({math.copysign(1.0, b - a) if b != a else 0.0 for a, b in zip(points, points[1:])}) > 1:
            self.error(path, f'the sweep turns back on its way, so over {sweep.parameter} it is no single curve; across '
                             f"it only the operations {', '.join(ORDERLESS_OPERATIONS)} have a meaning")

    def _check_reference_value(self, path, raw):
        """The reference of a derived value: one that cannot be read is an error, one without a finite value at these
        parameters a warning (the run leaves it out)."""
        names = _referenced_or_empty(raw)
        if not names.isdisjoint(self.unavailable) and names <= self.vctx.parameters.keys() | self.unavailable.keys():
            return   # the warning of the parameter names it (check_parameters)
        message = self._scalar(raw)[1]
        if message is None:
            return
        if isinstance(raw, str) and names and names <= self.vctx.parameters.keys():
            self.warning(path, f'reference: {message}; it is not available at these parameters, so the value is not '
                               'compared')
        else:
            self.error(path, f'reference: {message}')

    def _check_derived_by(self, path, derived, available_names):
        """Issues at path for DerivedValueSpec.by, the expression that chooses the sample of 'at_max' / 'at_min'."""
        given = not isinstance(derived.by, str) or bool(derived.by.strip())
        if derived.operation in ROW_DERIVED_OPERATIONS:
            if not given:
                self.error(path, f"by: operation '{derived.operation}' reads the expression in the row (or sample) "
                                 f"where by is {'largest' if derived.operation == 'at_max' else 'smallest'}; give a "
                                 'column of the table or an expression of them, e.g. abs(g0)')
            else:
                self._check_expression_text(path, 'by', derived.by, available_names)
        elif given:
            self.warning(path, f"by is used only by the operations {', '.join(ROW_DERIVED_OPERATIONS)}; operation "
                               f"'{derived.operation}' ignores it")

    def _check_derived_meshes(self, path, derived):
        """S7.2 D3: an expression naming fields of physics on several meshes is evaluated on the mesh of the first of
        those physics in model order, the others interpolated onto it (info)."""
        names = _referenced_or_empty(derived.expression)
        field_physics = self.output_names
        physics_order = [physics.name for physics in self.spec.physics]
        named = sorted({field_physics[name][0] for name in names if name in field_physics},
                       key=lambda name: physics_order.index(name) if name in physics_order else len(physics_order))
        meshes = {name: self._physics_mesh(self.physics_by_name[name]) for name in named
                  if name in self.physics_by_name}
        if len({mesh for mesh in meshes.values() if mesh is not None}) < 2:
            return
        first = next(name for name in named if meshes.get(name) is not None)
        others = ', '.join(f"{name} (mesh '{mesh}')" for name, mesh in meshes.items()
                           if mesh is not None and mesh != meshes[first])
        self.info(path, f"evaluated on mesh '{meshes[first]}' of '{first}' (the first of its physics in model order); "
                        f'the fields of {others} are interpolated onto it')

    def _check_derived_ring_angle(self, path, derived):
        """Error at path for a ring-weighted field derived value (RING_WEIGHTED_OPERATIONS) whose axisymmetric physics
        with the azimuthal_order setting weigh the (r, z) rings differently: those whose fields it reads, or with none
        read those on the first used mesh (Session evaluates such an expression there); the rule and text of
        Session._ring_angle (definition_helpers.ring_angle_conflict), possible only for an ORDER_SPLIT_READERS pair."""
        if derived.operation not in RING_WEIGHTED_OPERATIONS or self.spec.dimensions == 3:
            return
        names = _referenced_or_empty(derived.expression)
        read = {self.output_names[name][0] for name in names if name in self.output_names}
        used = self.spec.used_meshes()
        mesh_name = used[0].name if used else ''
        weighed = read or {physics.name for physics in self.spec.physics_on(mesh_name)}
        ordered = {physics.name: ring_angle(azimuthal_order_of(values))
                   for physics, physics_type, values in self.physics_entries
                   if physics.name in weighed and holds_azimuthal_order(physics_type) and is_axisymmetric(values)}
        problem = ring_angle_conflict(ordered, bool(read), mesh_name)
        if problem:
            self.error(path, f'expression (operation {derived.operation!r}): {problem}')

    def _check_derived_references(self, path, derived, earlier_names, later_names, field_names):
        """Errors at path for derived values its expression names that are listed after it, or that it could not
        read because a parameter / field / scalar / reserved name shadows them."""
        try:
            names = referenced_names(derived.expression)
        except ExpressionError:
            return   # reported by _check_expression_text
        if derived.operation in ROW_DERIVED_OPERATIONS:
            names |= _referenced_or_empty(derived.by)
        for name in sorted(names & later_names - earlier_names):
            self.error(path, f"expression: derived value '{name}' is listed after this one; move it above to use "
                             'its value here')
        for name in sorted(names & earlier_names):
            if name in field_names or name in RESERVED_NAMES or name in INTERFACE_VARIABLES:
                self.error(path, f"expression: '{name}' names both a derived value and a parameter, field, scalar "
                                 'output or reserved name; rename the derived value to use it here')

    def _check_global_expression(self, path, derived, field_names, earlier_names):
        """Errors at path for an operation 'expression' value naming fields / coordinates (nothing reduces them) or
        itself; forward and unknown names are reported by _check_derived_references / _check_expression_text."""
        names = _referenced_or_empty(derived.expression)
        plain_names = frozenset(self.vctx.parameters) | frozenset(self.scalar_names) | {'t'} | earlier_names
        for name in sorted(names & field_names - plain_names):
            self.error(path, f"expression: '{name}' is a field or coordinate, and operation "
                             f"'{GLOBAL_DERIVED_OPERATION}' reduces no fields; reduce it in a derived value listed "
                             'above (e.g. operation integral) and name that value here')
        if derived.name in names and derived.name not in plain_names | field_names:
            self.error(path, f"expression: names '{derived.name}' itself; a derived value reads only the values "
                             'listed above it')

    def _check_derived_point(self, path, derived):
        """Errors at path for DerivedValueSpec.point: a point object, only for field operations 'at' (required) and
        'mode_volume'."""
        uses_point = derived.source is None and derived.operation in ('at', 'mode_volume')
        if derived.point in ('', None):
            if derived.source is None and derived.operation == 'at':
                self.error(path, "point: operation 'at' over fields reads the cell holding a point object; set "
                                 f"point (point objects: {_name_list(point_entities(self.spec))})")
            return
        if not uses_point:
            self.error(path, "point applies to the field operations 'at' and 'mode_volume' only; clear it")
            return
        obj = self.objects.get(derived.point)
        if obj is None or obj.kind != 'point':
            self.error(path, f"point: {short_repr(derived.point)} is no point object; point objects: "
                             f"{_name_list(point_entities(self.spec))}")

    def _check_derived_over_time(self, path, derived):
        """Errors at path for DerivedValueSpec.over_time: a value without a source in a time_dependent study, which
        reads no value with a source (those are computed once, after the run)."""
        if derived.over_time == '':
            return
        if derived.over_time not in OVER_TIME:
            self.error(path, f"over_time: {short_repr(derived.over_time)}; valid: '' (the final state), "
                             f"{', '.join(OVER_TIME)}")
            return
        if derived.source is not None:
            self.error(path, 'over_time: a result with a source already holds the whole run; take operation '
                             f"{', '.join(OVER_TIME)} over its samples and clear over_time")
            return
        if self.spec.study.type != TIME_DEPENDENT_STUDY:
            self.error(path, f"over_time follows the steps of a time_dependent study; this study is "
                             f"{self.spec.study.type}: clear it")
        reads = needed_derived_values(self.spec, derived.name)
        late = [needed.name for needed in reads if needed is not derived and needed.over_time in PASSAGES]
        if late:
            self.error(path, f"over_time: it reads {_name_list(late)}, a time that is known only once the level is "
                             'reached; read it in a value without over_time')
        sourced = [needed.name for needed in reads
                   if needed.source is not None]
        if sourced:
            self.error(path, f"over_time: it reads {_name_list(sourced)}, computed from a result after the run and not "
                             'at every step; read the fields or computed numbers themselves')

    def _check_derived_level(self, path, derived):
        """Errors at path for DerivedValueSpec.level of the operations and the over_time values PASSAGES."""
        setting = ('over_time' if derived.over_time in PASSAGES else
                   'operation' if derived.operation in PASSAGES else None)
        if setting is None:
            if derived.level is not None:
                self.error(path, f"level applies to operation or over_time {' / '.join(PASSAGES)} only; clear it")
        elif derived.level is None:
            self.error(path, f"level: {setting} '{getattr(derived, setting)}' needs the value to reach")
        else:
            message = self._scalar(derived.level)[1]
            if message is not None:
                self.error(path, f'level: {message}')

    def _check_exceeded_part(self, path, derived):
        """Errors at path for exceeded_size / exceeded_fraction of operation 'exceeded_level'."""
        given = {name: raw for name, raw in (('exceeded_size', derived.exceeded_size),
                                             ('exceeded_fraction', derived.exceeded_fraction)) if raw is not None}
        if derived.operation != 'exceeded_level':
            for name in given:
                self.error(path, f"{name} applies to operation 'exceeded_level' only; clear it")
            return
        if len(given) != 1:
            self.error(path, "operation 'exceeded_level' needs the part of the selection that may lie above the level: "
                             'exceeded_size (m^2; 3D and axisymmetric m^3) or exceeded_fraction (0 .. 1), one of them')
        for name, raw in given.items():
            value, message = self._scalar(raw)
            if message is not None:
                self.error(path, f'{name}: {message}')
            elif not (value > 0.0 and (name == 'exceeded_size' or value < 1.0)):
                self.error(path, f"{name}: must be {'> 0' if name == 'exceeded_size' else 'between 0 and 1'}, got "
                                 f'{value:g}')

    def _check_derived_reduction(self, path, derived, source_kind):
        """Errors / warnings at path for window, wavelength, fit and degree of a derived value (source_kind: the
        source's result kind, None when there is none or it is unresolved)."""
        operation = derived.operation
        if derived.window != []:
            if not isinstance(derived.window, list) or len(derived.window) != 2:
                self.error(path, f'window: expected [lo, hi] in the abscissa unit or [], got '
                                 f'{short_repr(derived.window)}')
            elif derived.source is None:
                self.error(path, 'window: applies to a source result or derived curve only; clear it')
            else:
                bounds = [self._scalar(raw) for raw in derived.window]
                for (value, message), side in zip(bounds, ('lo', 'hi')):
                    if message is not None:
                        self.error(path, f'window {side}: {message}')
                if all(message is None for _value, message in bounds) and bounds[0][0] == bounds[1][0]:
                    self.error(path, f'window: lo and hi are equal ({bounds[0][0]:g}): the window is empty')
                if operation in ('last', 'at'):
                    self.warning(path, f"window is not used by operation '{operation}'")
        if derived.wavelength is not None:
            value, message = self._scalar(derived.wavelength)
            if message is not None:
                self.error(path, f'wavelength: {message}')
            elif not value > 0.0:
                self.error(path, f'wavelength: must be > 0 m, got {value:g}')
            if source_kind is not None and source_kind != 'far_field':
                self.error(path, f'wavelength: applies to far_field sources only ({derived.source} is a '
                                 f'{source_kind} result); clear it')
        if operation in FIT_QUANTITIES:
            problem = fit_problem(operation, derived.fit, derived.degree)
            if problem is not None:
                self.error(path, problem)
        elif operation in DERIVED_OPERATIONS and (derived.fit or derived.degree != 1):
            self.warning(path, f"fit and degree are used only by the fit operations "
                               f"({', '.join(FIT_QUANTITIES)}); operation '{operation}' ignores them")
        if operation in COMPLEX_FIT_OPERATIONS and derived.source is not None:
            # the '<name>_im' sibling and its x samples are known only at run time (xy series): result_value checks them
            if is_curve_source(derived.source):
                self.error(path, f"operation '{operation}' pairs the '<name>_re' and '<name>_im' series of one "
                                 "feature result; a derived curve has a single series (use a 'physics.feature' xy "
                                 "source)")
            elif source_kind is not None and source_kind != 'xy':
                self.error(path, f"operation '{operation}' needs an xy source with '<name>_re' / '<name>_im' series "
                                 f'({derived.source} is a {source_kind} result)')
            try:
                complex_fit_series(derived.expression, operation)
            except ValueError as exc:
                self.error(path, f'expression: {exc}')

    def check_analytic_curves(self):
        parameter_names = frozenset(self.vctx.parameters) | self.unavailable.keys()
        for curve in self.spec.analytic_curves:
            path = ('curve', curve.name)
            variables = None   # None: target unresolved, its variables unknown
            target_kind = None
            if curve.target == 'sweep':
                variables = CURVE_VARIABLES['sweep']
                if self.spec.study.sweep is None:
                    self.warning(path, 'target sweep: the study has no parameter sweep, so the curve is not drawn')
            elif curve.target == 'line':
                variables = CURVE_VARIABLES['line']
                self._check_curve_line(path, curve)
                self._check_curve_cut(path, curve)
                self._check_height_in_2d(path, 'expression', curve.expression)
            else:
                feature_type = self._result_feature(path, 'target', curve.target, CURVE_RESULT_KINDS,
                                                    alternatives="'sweep', 'line' or ")
                if feature_type is not None:
                    target_kind = feature_type.result_kind
                    variables = curve_variables(target_kind, curve.series)
            if curve.target != 'line' and (curve.line or curve.field or curve.plane is not None
                                           or curve.snapshot is not None):
                self.error(path, "line, field, plane and snapshot apply to target 'line' only; clear them")
            if curve.target != 'line' and curve.sampling != 'nearest':
                self.error(path, "sampling applies to target 'line' only; set it to 'nearest'")
            if curve.interface != '':
                self._check_curve_interface(path, curve)
            if curve.projection != '':
                self._check_curve_projection(path, curve)
            if curve.x_column and target_kind != 'table' and (target_kind is not None
                                                               or curve.target in ('sweep', 'line')):
                self.error(path, f"x_column applies to 'table' targets only; {curve.target} is not one: clear it")
            self._check_expression_text(path, 'expression', curve.expression,
                                        None if variables is None else parameter_names | frozenset(variables))
            self._check_tolerance(path, curve.tolerance)
            if curve.tolerance is not None and curve.series in (FFT_SERIES, RATIO_SERIES):
                self.warning(path, f"tolerance: a curve with series '{curve.series}' is never compared (curve_error "
                                   f'note), so a tolerance judges nothing and selftest --examples fails it; clear it')

    def _check_curve_interface(self, path, curve):
        """Errors at path for an analytic curve interface: target 'line' of a 2D model only, naming an 'interface'
        selection."""
        interfaces = [selection.name for selection in self.spec.selections if selection.kind == 'interface']
        if curve.target != 'line' or self.spec.is_3d:
            self.error(path, "interface applies to target 'line' in 2D models only; clear it")
        elif curve.interface not in interfaces:
            self.error(path, f'interface: {short_repr(curve.interface)} is no interface selection; interface '
                             f'selections: {_name_list(interfaces)}')

    def _check_curve_projection(self, path, curve):
        """Errors at path for an analytic curve projection: one of INTERFACE_PROJECTIONS, with an interface, on an x
        component whose y partner (partner_component) is an output field of the same physics; a warning when a
        snapshot curve's partner is not among explicit stored fields."""
        if curve.projection not in INTERFACE_PROJECTIONS:
            self.error(path, f"projection: expected '' or one of {', '.join(INTERFACE_PROJECTIONS)}, got "
                             f'{short_repr(curve.projection)}')
            return
        if curve.interface == '':
            self.error(path, 'projection: needs an interface (the outline giving the normal); set interface or '
                             'clear projection')
            return
        try:
            physics_name, component = split_key(curve.field, 'physics.component')
            physics = self.physics_by_name[physics_name]
            components = [info.name for info in self.registry.physics_type(physics.type).output_fields]
        except (ValueError, KeyError):   # reported by _check_curve_line / at the physics
            return
        partner = partner_component(component)
        if partner not in components:
            x_components = [name for name in components if partner_component(name) in components]
            self.error(path, f"projection: field '{curve.field}' is no x component of an in-plane vector whose y "
                             f"component is a field of '{physics_name}' too ('ex_re' -> 'ey_re', 'E_x' -> 'E_y'); x "
                             f"components: {', '.join(f'{physics_name}.{name}' for name in x_components) or 'none'}")
            return
        stored = self.spec.study.stored_fields
        if (curve.snapshot is not None and stored and f'{physics_name}.{partner}' not in stored
                and not field_on_elements(self.spec, physics_name)):
            self.warning(path, f"projection: the y component '{physics_name}.{partner}' is not a stored field of the "
                               'study, so the snapshot profile fails')

    def check_derived_curves(self):
        parameter_names = frozenset(self.vctx.parameters) | self.unavailable.keys()
        plots = {}   # plot name -> whether its first curve is one across the sweep
        for curve in self.spec.derived_curves:
            path = ('derived_curve', curve.name)
            aliases = []
            across = reads_sweep(curve)
            if across:
                self._check_across_curve(path, curve, parameter_names)
            if curve.name == SWEEP_SOURCE:
                self.error(path, f"name: '{SWEEP_SOURCE}' as a source means the points of the parameter sweep; choose "
                                 'another name')
            if plots.setdefault(curve.plot or curve.name, across) != across:
                self.error(path, f"plot: '{curve.plot or curve.name}' also holds a curve "
                                 + ('of one run, this is one across the sweep' if across else
                                    'across the sweep, this is one of a run') + '; give it a plot of its own')
            if not isinstance(curve.inputs, dict) or not curve.inputs:
                self.error(path, "inputs: give at least one alias -> 'physics.feature:sample' entry")
            else:
                for alias, reference in curve.inputs.items():
                    if not is_identifier(alias) or is_reserved_name(alias):
                        self.error(path, f'inputs: alias {alias!r} must be an identifier and not a reserved name')
                        continue
                    aliases.append(alias)
                    try:
                        key, _sample = split_curve_input(reference)
                    except ValueError as exc:
                        self.error(path, f'inputs {alias}: {exc}')
                        continue
                    if key == SWEEP_SOURCE:
                        continue
                    # the sample names of xy / table results are known only at run time (an error text then)
                    self._result_feature(path, f'inputs {alias}', key, DERIVED_RESULT_KINDS)
            self._check_expression_text(path, 'expression', curve.expression,
                                        parameter_names | frozenset(aliases) | frozenset(DERIVED_CURVE_VARIABLES),
                                        functions=CURVE_FUNCTION_ARITY)
            if curve.plot and not is_identifier(curve.plot):
                self.error(path, f'plot: {curve.plot!r} must be an identifier (it names figures/derived_<plot>.png)')
            if curve.reference is not None and not isinstance(curve.reference, (int, float)):
                self._check_expression_text(path, 'reference', curve.reference,
                                            parameter_names | frozenset(DERIVED_CURVE_VARIABLES))
            elif isinstance(curve.reference, bool):
                self.error(path, f'reference: expected a number or an expression of x and parameters, got '
                                 f'{curve.reference!r}')
            self._check_tolerance(path, curve.tolerance)
            if curve.tolerance is not None and curve.reference is None:
                self.warning(path, 'tolerance: applies to the curve_error against a reference; set one or clear '
                                   'the tolerance')

    def _check_across_curve(self, path, curve, parameter_names):
        """Issues at path for the inputs of a derived curve over the points of the sweep."""
        from .across_sweep import sweep_sample_names
        if any(isinstance(reference, str) and reference.partition(':')[0] != SWEEP_SOURCE
               for reference in curve.inputs.values()):
            self.error(path, f"inputs: a curve across the sweep reads '{SWEEP_SOURCE}:<name>' only, the results of one "
                             'run make another curve; reduce the result to a derived value and read that')
        sweep, known = self.spec.study.sweep, sweep_sample_names(self.spec)
        if sweep is None:
            self.warning(path, 'across a sweep: the study has no parameter sweep, so the curve is not drawn')
            known |= parameter_names
        for alias, reference in curve.inputs.items():
            key, _, name = reference.partition(':') if isinstance(reference, str) else ('', '', '')
            if key == SWEEP_SOURCE and name and name not in known:
                self.error(path, f'inputs {alias}: {name!r} is no derived value of the points of the sweep and no '
                                 f'parameter that follows it; valid: {_name_list(sorted(known))}')
        self._check_sweep_order(path, True)

    def _check_tolerance(self, path, tolerance):
        """Error at path unless tolerance is None or a finite number >= 0."""
        if tolerance is None:
            return
        if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
                or not math.isfinite(tolerance) or tolerance < 0):
            self.error(path, f'tolerance: expected a finite number >= 0 (relative error) or null, got '
                             f'{short_repr(tolerance)}')

    def _check_curve_line(self, path, curve):
        """Errors at path for an analytic curve line that is not 4 finite coordinates of two distinct points or a
        field that is no output field 'physics.component' of the model."""
        try:
            physics_name, component = split_key(curve.field, 'physics.component')
        except ValueError as exc:
            self.error(path, f'field: {exc}')
        else:
            physics = self.physics_by_name.get(physics_name)
            try:
                components = ([] if physics is None else
                              [info.name for info in self.registry.physics_type(physics.type).output_fields])
            except KeyError:   # unknown physics type: reported at the physics
                components = None
            if components is not None and component not in components:
                self.error(path, f"field: no output field '{curve.field}'; fields: "
                                 f"{', '.join(f'{physics_name}.{name}' for name in components) or 'none'}")
        segment = is_segment_3d(curve.line)
        if not isinstance(curve.line, list) or not (len(curve.line) == 4 or segment):
            self.error(path, f'line: expected [x0, y0, x1, y1] (3D models also the segment [x0, y0, z0, x1, y1, z1]) '
                             f'in m, got {short_repr(curve.line)}')
            return
        if segment and not self.spec.is_3d:
            self.error(path, 'line: the 3D segment form [x0, y0, z0, x1, y1, z1] needs a 3D model (domain size_z); '
                             'use [x0, y0, x1, y1]')
            return
        if segment and self.spec.domain.coordinates == 'polar':
            self.error(path, 'line: the 3D segment form samples Cartesian 3D models; on a cylindrical (r, phi, z) '
                             'sector give [x0, y0, x1, y1] with plane = the cut height')
            return
        labels = ('x0', 'y0', 'z0', 'x1', 'y1', 'z1') if segment else ('x0', 'y0', 'x1', 'y1')
        coordinates = []
        for label, raw in zip(labels, curve.line):
            value, message = self._scalar(raw)
            if message is not None:
                self.error(path, f'line {label}: {message}')
            coordinates.append(value)
        half = len(coordinates) // 2
        if None not in coordinates and coordinates[:half] == coordinates[half:]:
            self.error(path, 'line: the start and end point coincide')

    def _check_curve_cut(self, path, curve):
        """Errors at path for a line curve plane (3D models only, a number, not with a 3D segment, with a snapshot only
        on tetrahedra) or snapshot (an int or a label); a warning when the snapshot field of a 2D-form line is not
        among explicit stored fields (the profile of a 3D segment and of a line on an element mesh is stored with every
        snapshot); an error for a sampling other than
        SEGMENT_SAMPLINGS or trilinear without a 3D segment."""
        if curve.sampling not in SEGMENT_SAMPLINGS:
            self.error(path, f"sampling: expected one of {', '.join(SEGMENT_SAMPLINGS)}, got "
                             f'{short_repr(curve.sampling)}')
        elif curve.sampling != 'nearest' and not is_segment_3d(curve.line):
            self.error(path, f"sampling '{curve.sampling}' applies to a 3D segment line [x0, y0, z0, x1, y1, z1] "
                             "only (other lines read the solution or its cells); set sampling 'nearest'")
        segment = is_segment_3d(curve.line)
        profile_stored = segment or field_on_elements(self.spec, str(curve.field).partition('.')[0])
        if segment and curve.plane is not None:
            self.error(path, 'plane: a 3D segment line gives its own z; clear plane')
        if curve.plane is not None:
            if not self.spec.is_3d:
                self.error(path, 'plane: a cut height applies to 3D models only; clear it')
            message = self._scalar(curve.plane)[1]
            if message is not None:
                self.error(path, f'plane: {message}')
            if curve.snapshot is not None and not profile_stored:
                self.error(path, 'plane: snapshots hold the mid-height cut only; clear plane or snapshot, or give a 3D '
                                 'segment [x0, y0, z0, x1, y1, z1]: its profile is stored with every snapshot')
        snapshot = curve.snapshot
        if snapshot is None:
            return
        if isinstance(snapshot, bool) or not isinstance(snapshot, (int, str)) or snapshot == '':
            self.error(path, f'snapshot: expected an index (int, negative from the end) or a snapshot label such as '
                             f"'mode 1' or 'resonance 2', got {short_repr(snapshot)}")
        stored = self.spec.study.stored_fields
        if stored and curve.field not in stored and not profile_stored:
            self.warning(path, f"snapshot: field '{curve.field}' is not a stored field of the study (stored: "
                               f"{', '.join(map(str, stored))}), so the profile fails")

    def _result_feature(self, path, what, key, kinds, alternatives=''):
        """FeatureType of the feature named by the result key 'physics.feature' when its result kind is in kinds,
        else None after an error at path (a disabled feature only warns: it has no result)."""
        try:
            physics_name, feature_name = split_key(key)
        except ValueError:
            self.error(path, f"{what}: expected {alternatives}'physics.feature', got {short_repr(key)}")
            return None
        physics = self.physics_by_name.get(physics_name)
        if physics is None:
            known = ', '.join(self.physics_by_name) or 'none'
            self.error(path, f"{what}: no physics '{physics_name}'; physics: {known}")
            return None
        feature = next((item for item in physics.features if item.name == feature_name), None)
        if feature is None:
            names = ', '.join(item.name for item in physics.features) or 'none'
            self.error(path, f"{what}: physics '{physics_name}' has no feature '{feature_name}'; features: {names}")
            return None
        try:
            feature_type = self.registry.physics_type(physics.type).feature_type(feature.type)
        except KeyError:   # unknown types are reported at the physics / feature
            return None
        if feature_type.result_kind not in kinds:
            self.error(path, f"{what}: '{key}' ({feature_type.name}) gives {feature_type.result_kind or 'no'} result; "
                             f"valid result kinds: {', '.join(kinds)}")
            return None
        if not feature.enabled:
            self.warning(path, f"{what}: feature '{key}' is disabled, so it has no result")
        return feature_type

    def _check_expression_text(self, path, what, raw, available_names, functions=None):
        """Error at path when raw is no expression text or (available_names not None) uses other names; functions:
        extra call names {name: (min, max)} it may use."""
        message = None
        if not isinstance(raw, str):
            message = f'must be text, got {short_repr(raw)}'
        else:
            try:
                expression = compile_expression(raw, functions)
                if available_names is not None:
                    expression.check_names(available_names)
            except ExpressionError as exc:
                message = self._failed_parameter_message(raw) or str(exc)
        if message is not None:
            self.error(path, f'{what}: {message}')

    def _check_height_in_2d(self, path, what, raw):
        """Error at path when the expression text raw uses z in a 2D model."""
        message = self._height_in_2d_message(raw)
        if message is not None:
            self.error(path, f'{what}: {message}')

    # ---- value helpers ----
    def _check_values(self, path, params, raw_values, what, allowed_names, check_refs=True, parameters=None):
        """Report unknown keys and problems of every visible param; True when there are none (a value outside its soft
        range is reported but can be computed: True). parameters: those of the model if None."""
        if not isinstance(raw_values, dict):
            self.error(path, f'{what}s must be a mapping of name -> value, got {short_repr(raw_values)}')
            return False
        known = [param.name for param in params]
        unknown = sorted(str(key) for key in raw_values if key not in known)
        values_ok = True
        if unknown:
            self.error(path, f"unknown {what}{'s' if len(unknown) > 1 else ''} {', '.join(unknown)}; "
                             f"valid: {', '.join(known) or 'none'}")
            values_ok = False
        filled = fill_defaults(params, raw_values)
        for param in params:
            if not param_visible(param, filled):
                continue
            raw = filled[param.name]
            where = f'{param.label} [{param.name}]' if param.label and param.label != param.name else param.name
            message = self._value_message(param, raw, allowed_names, parameters)
            if message is None and check_refs:
                message = self._reference_problem(param, raw)
            if message is not None:
                self.error(path, f'{where}: {message}')
                values_ok = False
            else:
                self._check_soft_range(path, where, param, raw)
        return values_ok

    def _check_soft_range(self, path, where, param, raw):
        """The overridable refusal of a valid value outside param's soft range (Param.soft_min / soft_max)."""
        problem = soft_range_problem(param, raw, self.vctx.parameters)
        if problem is not None:
            self.append(refusal_issue(self.spec, path, f'{where}: {problem}', param.soft_consequence))

    def _value_message(self, param, raw, allowed_names, parameters=None):
        """check_value message, replaced by a pointer to the failed parameter the value depends on; z in a 2D model
        (expression kinds only: a choice / text value such as axis 'z' is no coordinate)."""
        message = check_value(param, raw, self.vctx.parameters if parameters is None else parameters, allowed_names)
        if message is None:
            return self._height_in_2d_message(raw) if param.kind in _EXPRESSION_KINDS else None
        return self._failed_parameter_message(raw, param) or message

    def _height_in_2d_message(self, raw):
        """Error text when the expression text raw uses z (THREE_D_COORDINATE_NAMES) in a 2D model, else None."""
        if self.spec.is_3d or not isinstance(raw, str):
            return None
        try:
            used = sorted(referenced_names(raw) & THREE_D_COORDINATE_NAMES)
        except ExpressionError:
            return None   # reported by the value check
        if not used:
            return None
        return (f"uses {', '.join(used)}, the height of 3D models; this model is 2D (no domain size_z): use x, y "
                f'only, or set size_z')

    def _check_number(self, path, label, raw, strict=True, extra=''):
        """The scalar of raw when it is > 0 (strict) or >= 0, else None with the error '<label>: <problem>' at path
        (extra: text after the bound in the message)."""
        value, message = self._scalar(raw)
        if message is None and not (value > 0 if strict else value >= 0):
            message = f"must be {'>' if strict else '>='} 0{extra}, got {value:g}"
        if message is not None:
            self.error(path, f'{label}: {message}')
            return None
        return value

    def _scalar(self, raw):
        """(float, None) for a valid number / parameter expression, else (None, message)."""
        try:
            return evaluate_scalar(raw, self.vctx.parameters), None
        except ValueError as exc:   # ExpressionError
            return None, self._failed_parameter_message(raw) or str(exc)

    def _failed_parameter_message(self, raw, param=None):
        """'depends on parameter p, which has an error' when raw (of param, None: an expression) references a failed
        parameter, else None."""
        parameter_errors = self.vctx.parameter_errors
        if not parameter_errors:
            return None
        form = '' if param is None else param.parameter_text
        failed, pending = set(text_names(raw, form).intersection(parameter_errors)), [] if form else [raw]
        while pending:
            item = pending.pop()
            if isinstance(item, str):
                try:
                    failed.update(referenced_names(item).intersection(parameter_errors))
                except ExpressionError:
                    pass
            elif isinstance(item, (list, tuple)):
                pending.extend(item)
        return f"depends on parameter '{min(failed)}', which has an error" if failed else None

    def _reference_problem(self, param, raw):
        """Message when a 'ref' / 'names' value names an item of its ref_kind that does not exist."""
        if not param.ref_kind or param.kind not in ('ref', 'names') or raw is None or raw == '':
            return None
        known_names = reference_names(self.spec, param.ref_kind)
        missing = [name for name in ([raw] if param.kind == 'ref' else raw) if name not in known_names]
        if missing:
            return (f"unknown {param.ref_kind.replace('_', ' ')} {', '.join(repr(name) for name in missing)}; "
                    f"valid: {_name_list(known_names)}")
        return None

    def _check_every(self, path, every, allow_none):
        if every is None and allow_none:
            return
        if not valid_every(every):
            self.error(path, f'every must be an integer >= 1, got {every!r}')


# ---- module helpers ----
# where a memory issue's per-step figures can be read item by item
_SOLVE_FLOW_HINT = 'GUI: Solvers > Show solve flow lists the items of each step'


def _memory_steps_text(items, count=2):
    """'<step> <bytes> (largest: <item> <bytes>); ...' of the `count` largest meshing.memory_by_owner sums of (label,
    bytes) items: the solve flow's per-step figures (model.solve_flow books an item at its owner's step)."""
    parts = []
    for owner, size, held in memory_by_owner(items)[:count]:
        item_label, item_bytes = held[0]
        if len(held) > 1:
            detail = f' (largest: {item_label} {format_bytes(item_bytes)})'
        else:
            detail = '' if item_label == owner else f' ({item_label})'
        parts.append(f'{memory_owner_text(owner)} {format_bytes(size)}{detail}')
    return '; '.join(parts)


def _memory_override_text(spec):
    """How to run a model that the host memory check refuses; '' where memory_check is 'warning' already."""
    if memory_check_level(spec) != 'error':
        return ''
    text = (", or, when the estimate is known to be high, set memory_check 'warning' in the solver settings "
            '(solver_defaults; GUI: Override memory warning, on the mesh node)')
    if model_check_level(spec) == 'warning':
        return text + ". model_check 'warning' is set, but it does not cover the memory check"
    return text + '; model_check does not cover it'


def _count_basis(meshes) -> str:
    """What the memory numbers of the used mesh estimates are counted on, for a memory text."""
    if any(awaits_built_mesh(mesh) for mesh in meshes):
        return 'estimated before the mesh is built'
    if any(getattr(mesh, 'counts_built', False) for mesh in meshes):
        return 'counted on the real mesh'
    return 'counted on the grid'


def _host_memory_text(estimate, host_budget, spec, meshes):
    """Issue text of a large host estimate of the used mesh estimates `meshes`, judged against the available RAM
    host_budget (None: unknown)."""
    largest = f'held by {_memory_steps_text(estimate.host_items)}'
    over = host_budget is not None and estimate.host > host_budget
    if host_budget is None:
        judged = ': the CPU factorisation may fill the RAM and swap to disk'
    else:
        verb = 'exceeds' if over else 'is close to'
        judged = (f' {verb} the available RAM {format_bytes(host_budget)} (swap space is not counted): the CPU '
                  'factorisation may fail or swap to disk')
    library = ''
    if any('SuperLU' in item_label for _owner, _size, held in memory_by_owner(estimate.host_items)
           for item_label, _bytes in held):
        from ..solvers.host_direct import host_library_remedy   # numpy only at module level
        library = f' take {host_library_remedy()} where the solver offers it,'
    return (f'estimated host memory {format_bytes(estimate.host)} ({largest}; {_count_basis(meshes)})'
            f'{judged}; reduce the cell count,{library} use a GPU linear solver where offered or close other programs'
            f"{_memory_override_text(spec) if over else ''}")


def _name_list(names):
    """', '-joined text names in the given order (non-text names skipped), or 'none'."""
    return ', '.join(name for name in names if isinstance(name, str)) or 'none'


def _material_property_values(material):
    """[(description, raw value)] of a material's property values ([] for a malformed properties dict: reported at
    the material); dispersion pole values take parameters only, so they never read a field."""
    if not isinstance(material.properties, dict):
        return []
    return [(f"property '{key}'", raw) for key, raw in material.properties.items()]


def _referenced_or_empty(raw):
    """Names an expression value references; empty for numbers, None and malformed values."""
    try:
        return referenced_names(raw)
    except ExpressionError:
        return frozenset()


def _mapped_window_centres(mesh):
    """(x, y) float64 (nx, ny) drawing-plane cell centres [m] of a polar / spherical MeshEstimate."""
    x_edges, y_edges = mesh.window_edges('x'), mesh.window_edges('y')
    return mesh.domain_map.to_physical(0.5 * (x_edges[:-1] + x_edges[1:])[:, None],
                                       0.5 * (y_edges[:-1] + y_edges[1:])[None, :])


def _covered_by_winners(shape, own_objects, winner_objects, rasterize_object):
    """_overridden_on_mesh on a tensor window of `shape` cell centres: False when the own objects (none: every cell)
    select no cell, else whether the winner objects take every selected one (rasterize_object(name) -> window, mask)."""
    kept = np.zeros(shape, dtype=bool) if own_objects else np.ones(shape, dtype=bool)
    for name in own_objects:
        window, mask = rasterize_object(name)
        kept[window] |= mask
    if not kept.any():
        return False   # selects no cell centre: the empty-object check reports it
    for name in winner_objects:
        window, mask = rasterize_object(name)
        kept[window] &= ~mask
    return not kept.any()


def _rasterised_cell_count(name, shapes, x_centres, y_centres):
    """Cells rasterize_window tests for domain object name: the bounding-box sub-grids of its primitives, summed."""
    shape = shapes[name]
    kind = GEOMETRY_KINDS[shape.kind]
    if kind.composite:
        return sum(_rasterised_cell_count(item, shapes, x_centres, y_centres)
                   for item in composite_inputs(kind, shape.values))
    x0, y0, x1, y1 = bounding_box(name, shapes)
    n_columns = int(np.searchsorted(x_centres, x1, side='right') - np.searchsorted(x_centres, x0, side='left'))
    n_rows = int(np.searchsorted(y_centres, y1, side='right') - np.searchsorted(y_centres, y0, side='left'))
    return max(n_columns, 0) * max(n_rows, 0)


def _first_by_name(items):
    """name -> first item with that name."""
    table = {}
    for item in items:
        table.setdefault(item.name, item)
    return table


def _name_problem(name, category):
    """Message when `name` is not a valid node name, else None."""
    if name is None or name == '':
        return f'the {category} has no name'
    if not is_identifier(name):
        return f'{name!r} is not a valid {category} name (letters, digits and _, not starting with a digit)'
    return None
